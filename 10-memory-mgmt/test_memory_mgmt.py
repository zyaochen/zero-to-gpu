"""单元测试：PyTorch 缓存分配器边界、训练显存预算（ZeRO + Korthikanti）与 OOM 重试链。

对齐 GPU-10 正文及参考文献：
  [1] DeVito (2022) CUDA Caching Allocator: 严格 < 1 MiB 进 small 池（2 MiB 段），
      >= 1 MiB 进 large 池（1..10 MiB 申请 20 MiB 段，> 10 MiB 按 2 MiB 倍数取整）。
  [2] ZeRO (Rajbhandari et al. 2020): 混合精度 Adam 每参数 16 字节（2P+2P+12P），
      1.5B GPT-2 = 24 GB，7B = 112 GB，7.5B DP=64 ZeRO-1/2/3 = 31.4 / 16.6 / 1.88 GB。
  [3] Korthikanti et al. (2022): 每层激活 sbh(34 + 5as/h) 字节；
      32 层 s=2048 b=1 h=4096 a=32 -> 无重算 ~30.60 GB，选择性重算 ~9.13 GB，全量重算 ~0.54 GB。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sim_alloc import (
    BLOCK_LO,
    LARGE_BUFFER_SIZE,
    SMALL_BUFFER_SIZE,
    SMALL_POOL_THRESHOLD,
    CachingAllocator,
    round_up,
    segment_size_for,
)
from sim_oom_retry import (
    estimate_activation_per_layer,
    estimate_activation_total,
    estimate_model_params,
    estimate_model_states,
    estimate_oom_retry_sequence,
    parse_oom_message,
)


def test_round_up():
    """512 字节块对齐边界检查。"""
    assert round_up(1, BLOCK_LO) == 512
    assert round_up(100, BLOCK_LO) == 512
    assert round_up(512, BLOCK_LO) == 512
    assert round_up(513, BLOCK_LO) == 1024
    assert round_up(SMALL_POOL_THRESHOLD, BLOCK_LO) == SMALL_POOL_THRESHOLD


def test_pool_selection_strict_boundary():
    """关键边界：严格 < 1 MiB 进 small 池；正好 1 MiB (1,048,576 B) 进 large 池。"""
    alloc = CachingAllocator()

    assert alloc.choose_pool(512) == 'small'
    assert alloc.choose_pool(SMALL_POOL_THRESHOLD - 512) == 'small'
    assert alloc.choose_pool(SMALL_POOL_THRESHOLD - 1) == 'small'
    # 正好 1 MiB 必须进 large 池！
    assert alloc.choose_pool(SMALL_POOL_THRESHOLD) == 'large', '正好 1 MiB 应进 large 池'
    assert alloc.choose_pool(SMALL_POOL_THRESHOLD + 512) == 'large'

    # 实际分配 1 MiB 时应从 large 池申请 20 MiB 段
    _, pool, _ = alloc.allocate(SMALL_POOL_THRESHOLD)
    stats = alloc.get_stats()
    assert pool == 'large'
    assert stats['large_pool_segments'] == 1
    assert stats['small_pool_segments'] == 0
    assert stats['reserved'] == LARGE_BUFFER_SIZE


def test_segment_sizing_rules():
    """段大小规则：<1 MiB -> 2 MiB；1..10 MiB -> 20 MiB；>10 MiB -> 2 MiB 倍数。"""
    mb = 1024 * 1024
    assert segment_size_for(512) == 2 * mb
    assert segment_size_for(mb - 512) == 2 * mb
    assert segment_size_for(mb) == 20 * mb
    assert segment_size_for(10 * mb) == 20 * mb
    assert segment_size_for(10 * mb + 512) == 12 * mb
    assert segment_size_for(25 * mb) == 26 * mb


def test_single_byte_allocation():
    """1 字节张量对齐到 512 B，从 small 池 2 MiB 段切分。"""
    alloc = CachingAllocator()
    alloc_id, pool, _ = alloc.allocate(1)
    assert alloc_id == 1
    assert pool == 'small'
    stats = alloc.get_stats()
    assert stats['allocated'] == 512
    assert stats['reserved'] == SMALL_BUFFER_SIZE


def test_allocation_splitting_and_reuse():
    """大池内切分复用同一段，不重复向 CUDA 申请。"""
    alloc = CachingAllocator()
    _, pool1, seg1 = alloc.allocate(5 * 1024 * 1024)
    _, pool2, seg2 = alloc.allocate(3 * 1024 * 1024)
    assert pool1 == 'large' and pool2 == 'large'
    assert seg1 == seg2
    stats = alloc.get_stats()
    assert stats['reserved'] == LARGE_BUFFER_SIZE
    assert stats['allocated'] == 8 * 1024 * 1024
    assert stats['free'] == 12 * 1024 * 1024


def test_coalescing_and_inactive_split():
    """相邻空闲块合并为单一空闲块；段内仍有活跃块时记入 inactive_split_bytes。"""
    alloc = CachingAllocator()
    id1, _, _ = alloc.allocate(512 * 1024)
    id2, _, _ = alloc.allocate(512 * 1024)
    id3, _, _ = alloc.allocate(512 * 1024)

    # 释放中间块，段内仍有活跃块 -> inactive_split_bytes > 0
    alloc.free(id2)
    stats_mid = alloc.get_stats()
    assert stats_mid['inactive_split_bytes'] == 1024 * 1024  # 512K freed + 512K tail

    # 全部释放后合并为唯一空闲块，inactive_split 归零
    alloc.free(id1)
    alloc.free(id3)
    stats_after = alloc.get_stats()
    assert stats_after['allocated'] == 0
    assert stats_after['inactive_split_bytes'] == 0
    seg = next(iter(alloc.segments.values()))
    assert len(seg.blocks) == 1 and seg.blocks[0].size == SMALL_BUFFER_SIZE


def test_zero_model_states_16p():
    """ZeRO 论文混合精度 AdamW 16*P 口径：1.5B -> 24 GB，7B -> 112 GB，7.5B DP=64 四档复现。"""
    p15, g15, o15 = estimate_model_states(1.5, 'bf16', 'adamw')
    assert (p15 + g15 + o15) == int(24e9), f'1.5B 模型状态应为 24 GB，得 {(p15+g15+o15)/1e9:.2f} GB'

    p7, g7, o7 = estimate_model_states(7.0, 'bf16', 'adamw')
    assert p7 == int(14e9)
    assert g7 == int(14e9)
    assert o7 == int(84e9), f'7B 优化器状态应为 84 GB (12P)，得 {o7/1e9:.2f} GB'
    assert (p7 + g7 + o7) == int(112e9), '7B 模型状态合计应为 112 GB (16P)'

    # 复现 GPU-10 第 7 章表：7.5B 参数、DP=64
    s0 = sum(estimate_model_states(7.5, 'bf16', 'adamw', dp=64, zero_stage=0)) / 1e9
    s1 = sum(estimate_model_states(7.5, 'bf16', 'adamw', dp=64, zero_stage=1)) / 1e9
    s2 = sum(estimate_model_states(7.5, 'bf16', 'adamw', dp=64, zero_stage=2)) / 1e9
    s3 = sum(estimate_model_states(7.5, 'bf16', 'adamw', dp=64, zero_stage=3)) / 1e9
    assert abs(s0 - 120.0) < 0.05
    assert abs(s1 - 31.40625) < 0.1
    assert abs(s2 - 16.640625) < 0.1
    assert abs(s3 - 1.875) < 0.05
    assert s0 > s1 > s2 > s3


def test_korthikanti_activations():
    """Korthikanti et al. 公式：L=32, s=2048, b=1, h=4096, a=32 -> 30.60 GB / 9.13 GB / 0.54 GB。"""
    per_layer = estimate_activation_per_layer(seq_len=2048, hidden_size=4096, num_heads=32, batch_size=1, recompute='none')
    expected_layer = 2048 * 1 * 4096 * (34 + 80)  # 956,301,312 B ≈ 0.956 GB
    assert per_layer == expected_layer

    total_none = estimate_activation_total(32, 2048, 4096, num_heads=32, recompute='none')
    total_sel = estimate_activation_total(32, 2048, 4096, num_heads=32, recompute='selective')
    total_full = estimate_activation_total(32, 2048, 4096, num_heads=32, recompute='full')

    assert 30.5e9 < total_none < 30.7e9, f'无重算应约 30.60 GB，得 {total_none/1e9:.2f} GB'
    assert 9.1e9 < total_sel < 9.2e9, f'选择性重算应约 9.13 GB，得 {total_sel/1e9:.2f} GB'
    assert 0.53e9 < total_full < 0.54e9, f'全量重算应约 0.537 GB，得 {total_full/1e9:.3f} GB'
    assert total_none > total_sel > total_full

    # 选择性重算节省 80 / 114 ≈ 70.18%
    saving = 1.0 - total_sel / total_none
    assert abs(saving - 80 / 114) < 1e-4

    # 张量+序列并行度 t=4 将非全量激活缩小 4 倍
    total_tp4 = estimate_activation_total(32, 2048, 4096, num_heads=32, recompute='none', tp=4)
    assert abs(total_tp4 / total_none - 0.25) < 1e-6


def test_7b_single_gpu_exceeds_80gb():
    """方向性检验：7B 混合精度 AdamW 单卡（不切分）模型状态 112 GB + 激活 30.6 GB = 142.6 GB，远超 80 GB 卡。"""
    ms = sum(estimate_model_states(7.0, 'bf16', 'adamw'))
    act = estimate_activation_total(32, 2048, 4096, num_heads=32, recompute='none')
    total = ms + act
    assert total > 140e9, f'7B 单卡训练显存应 > 140 GB，得 {total/1e9:.2f} GB'
    assert ms > 80e9, '单卡 80 GB 连 7B 模型状态（112 GB）都装不下'


def test_oom_retry_direct_retry_and_inactive_split():
    """验证 OOM 重试三条路径：0 次重试、同步回收后 1 次重试成功、inactive_split 碎片导致 OOM。"""
    # 1. 直接复用缓存成功（0 次重试）
    r0, msg0 = estimate_oom_retry_sequence(
        total_reserved_gb=40, request_gb=5, capacity_gb=80, allocated_gb=30, max_free_block_gb=10
    )
    assert r0 == 0 and '直接复用' in msg0

    # 2. 缓存无大块且未预留不够，但 cudaFree 可归还缓存后满足 -> 1 次重试成功
    r1, msg1 = estimate_oom_retry_sequence(
        total_reserved_gb=76, request_gb=12, capacity_gb=80, allocated_gb=60,
        inactive_split_gb=4, max_free_block_gb=3
    )
    assert r1 == 1 and '重试成功' in msg1

    # 3. 总空闲足够（80 - 60 = 20 GB >= 15 GB），但 inactive_split 占了 12 GB -> 重试后只剩 4+4=8 GB -> 碎片 OOM！
    r_frag, msg_frag = estimate_oom_retry_sequence(
        total_reserved_gb=76, request_gb=15, capacity_gb=80, allocated_gb=60,
        inactive_split_gb=12, max_free_block_gb=2
    )
    assert r_frag == -1 and 'inactive_split' in msg_frag

    # 4. 真实容量不足（allocated 72 + request 15 > 80）
    r_cap, msg_cap = estimate_oom_retry_sequence(
        total_reserved_gb=78, request_gb=15, capacity_gb=80, allocated_gb=72,
        inactive_split_gb=0, max_free_block_gb=2
    )
    assert r_cap == -1 and '容量不足' in msg_cap


def test_oom_retry_monotonicity():
    """单调性：同等碎片状态下，请求越大越不会比小请求更容易成功。"""
    small_r, _ = estimate_oom_retry_sequence(76, 3, capacity_gb=80, allocated_gb=60, inactive_split_gb=8, max_free_block_gb=4)
    med_r, _ = estimate_oom_retry_sequence(76, 10, capacity_gb=80, allocated_gb=60, inactive_split_gb=8, max_free_block_gb=4)
    big_r, _ = estimate_oom_retry_sequence(76, 18, capacity_gb=80, allocated_gb=60, inactive_split_gb=8, max_free_block_gb=4)
    assert small_r == 0
    assert med_r == 1
    assert big_r == -1


def test_oom_message_parser():
    """解析 PyTorch OOM 报错字符串，正确提取容量、已分配与预留未用字段。"""
    msg = (
        'RuntimeError: CUDA out of memory. Tried to allocate 5.00 GiB '
        '(GPU 0; 79.99 GiB total capacity; 60.50 GiB already allocated; '
        '2.10 GiB free; 11.20 GiB reserved but unallocated; 0 GiB unaccounted for)'
    )
    ext = parse_oom_message(msg)
    assert abs(ext['requested_gib'] - 5.0) < 1e-6
    assert abs(ext['total_capacity_gib'] - 79.99) < 1e-6
    assert abs(ext['allocated_gib'] - 60.50) < 1e-6
    assert abs(ext['reserved_unallocated_gib'] - 11.20) < 1e-6


def test_model_params_helper():
    assert estimate_model_params(7, dtype_bytes=2) == int(14e9)
    assert estimate_model_params(13, dtype_bytes=4) == int(52e9)


def run_all():
    tests = [
        test_round_up,
        test_pool_selection_strict_boundary,
        test_segment_sizing_rules,
        test_single_byte_allocation,
        test_allocation_splitting_and_reuse,
        test_coalescing_and_inactive_split,
        test_zero_model_states_16p,
        test_korthikanti_activations,
        test_7b_single_gpu_exceeds_80gb,
        test_oom_retry_direct_retry_and_inactive_split,
        test_oom_retry_monotonicity,
        test_oom_message_parser,
        test_model_params_helper,
    ]
    print('运行 GPU-10 显存管理测试套件...\n')
    for fn in tests:
        fn()
        print(f'✓ {fn.__name__}')
    print()
    print('=' * 50)
    print(f'全部 {len(tests)} 条测试通过 ✓')
    print('=' * 50)


if __name__ == '__main__':
    run_all()
