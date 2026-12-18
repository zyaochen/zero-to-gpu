"""单元测试：MIG 80GB profile 与硬件放置规则、MPS 架构 chunk 分区与 Roofline 争用模型。对应 GPU-12。

验证要点：
  1. A100-80GB / H100-80GB 官方 profile 名（1g.10gb..7g.80gb，不含 A100-40GB 名字与虚构 6g.40gb）。
  2. 硬件槽位放置规则：3g.40gb 占 {0}:4 或 {4}:4，两个 3g.40gb 已占满 8 槽位，放不下第 3 个 1g.10gb！
  3. 位置碎片与创建顺序：槽位 2、5 被占时 3g.40gb 放不下；3g.40gb + 4g.40gb 顺序敏感，4g.40gb 先放则成功。
  4. MPS chunk 大小由架构固定：Hopper = 8 SM（H100 132 SM -> 16 chunk 余 4 SM），Ampere v2=4 / v3=2。
  5. MPS 静态分区强制不超额（超额返回 valid=False），v2/v3 余数规则正确。
  6. 解析 Roofline 模型：高 AI 小任务下 MPS 随并发数提速；低 AI 访存受限任务受共享 HBM 争用制约。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sim_mig_plan import MIG_PROFILES_80GB, sort_largest_first, try_placement
from sim_mps_calc import (
    active_thread_pct_plan,
    calculate_chunk_layout,
    estimate_throughput,
    partition_sm,
)


def test_mig_80gb_profiles():
    """H100/A100 80GB profile 规格完整，绝不含 A100-40GB 命名或虚构 6g.40gb。"""
    expected = {'1g.10gb', '1g.10gb+me', '1g.20gb', '2g.20gb', '3g.40gb', '4g.40gb', '7g.80gb'}
    assert set(MIG_PROFILES_80GB.keys()) == expected
    assert '1g.5gb' not in MIG_PROFILES_80GB
    assert '6g.40gb' not in MIG_PROFILES_80GB

    # 关键易错点：3g.40gb 显存是 4/8（40GB），不是 2/8
    p3 = MIG_PROFILES_80GB['3g.40gb']
    assert p3.compute_slices == 3 and p3.mem_slices == 4 and p3.memory_gb == 40
    assert p3.valid_starts == (0, 4) and p3.span == 4 and p3.max_instances == 2

    # 1g.20gb 算力 1/7，显存 2/8（20GB），最多 4 个
    p1_20 = MIG_PROFILES_80GB['1g.20gb']
    assert p1_20.compute_slices == 1 and p1_20.mem_slices == 2 and p1_20.max_instances == 4


def test_mig_placement_two_3g_cannot_fit_1g():
    """关键修正：两个 3g.40gb 占满 {0}:4 和 {4}:4（共 8 槽位），再放 1g.10gb 必须失败。"""
    ok2, p2, _ = try_placement(['3g.40gb', '3g.40gb'])
    assert ok2 and len(p2) == 2
    assert p2[0][1] == (0, 4) and p2[1][1] == (4, 8)

    ok3, _, reason = try_placement(['3g.40gb', '3g.40gb', '1g.10gb'])
    assert ok3 is False, f'两个 3g.40gb 已占满 8 槽位，不应再放下 1g.10gb：{reason}'


def test_mig_placement_max_instances_and_bounds():
    """单卡最多 7 个 1g.10gb、4 个 1g.20gb、3 个 2g.20gb、1 个 1g.10gb+me。"""
    assert try_placement(['1g.10gb'] * 7)[0] is True
    assert try_placement(['1g.10gb'] * 8)[0] is False
    assert try_placement(['1g.20gb'] * 4)[0] is True
    assert try_placement(['1g.20gb'] * 5)[0] is False
    assert try_placement(['2g.20gb'] * 3)[0] is True
    assert try_placement(['2g.20gb'] * 4)[0] is False
    assert try_placement(['1g.10gb+me', '1g.10gb+me'])[0] is False


def test_mig_placement_order_and_fragmentation():
    """4g.40gb 只能从 0 开始，先放 3g.40gb 再放 4g.40gb 失败，改序后成功；槽位 2,5 碎片导致 3g.40gb 放不下。"""
    ok_bad, _, _ = try_placement(['3g.40gb', '4g.40gb'])
    assert ok_bad is False, '3g.40gb 占了 {0}:4 后，只能从 0 开始的 4g.40gb 应放不下'

    reordered = sort_largest_first(['3g.40gb', '4g.40gb'])
    assert reordered == ['4g.40gb', '3g.40gb']
    ok_good, placement, _ = try_placement(reordered)
    assert ok_good is True
    assert placement == [('4g.40gb', (0, 4)), ('3g.40gb', (4, 8))]

    # GPU-12 第 3 章碎片反例：槽位 2 和 5 被占 -> 剩余 6 槽仍放不下 3g.40gb
    ok_frag, _, _ = try_placement(['3g.40gb'], initial_occupied_slots=[2, 5])
    assert ok_frag is False


def test_mps_chunk_architecture_fixed():
    """Hopper 每 chunk 固定 8 SM（H100 132 SM -> 16 chunks 余 4 SM）；Ampere v2=4, v3=2。"""
    h100 = calculate_chunk_layout(132, arch='Hopper', mps_version='v3')
    assert h100['chunk_sm'] == 8
    assert h100['num_chunks'] == 16
    assert h100['remainder_sm'] == 4

    a100_v2 = calculate_chunk_layout(108, arch='Ampere', mps_version='v2')
    assert a100_v2['chunk_sm'] == 4 and a100_v2['num_chunks'] == 27 and a100_v2['remainder_sm'] == 0

    a100_v3 = calculate_chunk_layout(108, arch='Ampere', mps_version='v3')
    assert a100_v3['chunk_sm'] == 2 and a100_v3['num_chunks'] == 54 and a100_v3['remainder_sm'] == 0


def test_mps_static_partition_capacity_and_remainder():
    """静态 SM 分区严格拒绝超额（不允许出现 198/132 SM）；余数按 v2/v3 规则处理。"""
    # H100 (16 chunks = 128 SM + 4 rem): 40/30/20/10 -> ceil(52.8/8)=7, ceil(39.6/8)=5, ceil(26.4/8)=4, ceil(13.2/8)=2 -> 18 > 16 必须拒绝！
    over = partition_sm(132, [40, 30, 20, 10], arch='Hopper', mps_version='v3')
    assert over['valid'] is False
    assert over['total_chunks_requested'] == 18
    assert over['total_chunks_available'] == 16

    # 合法划分：4 个各 24% -> 每份 ceil(31.68/8)=4 chunk -> 16 chunks = 128 SM，v3 不自动给余数
    ok_v3 = partition_sm(132, [24, 24, 24, 24], arch='Hopper', mps_version='v3')
    assert ok_v3['valid'] is True
    assert ok_v3['total_assigned_sm'] == 128
    assert ok_v3['unallocated_sm'] == 4

    # v3 显式认领余数给客户端 2（index=1）
    ok_v3_rem = partition_sm(132, [24, 24, 24, 24], arch='Hopper', mps_version='v3', include_remainder_idx=1)
    assert ok_v3_rem['valid'] is True
    assert ok_v3_rem['allocations'][1]['assigned_sm'] == 36
    assert ok_v3_rem['total_assigned_sm'] == 132

    # v2 在全部分完 16 chunks 后自动把 4 SM 余数给最早创建的客户端 1（index=0）
    ok_v2 = partition_sm(132, [24, 24, 24, 24], arch='Hopper', mps_version='v2')
    assert ok_v2['valid'] is True
    assert ok_v2['allocations'][0]['assigned_sm'] == 36
    assert ok_v2['total_assigned_sm'] == 132


def test_mps_active_thread_percentage_strategies():
    """活跃线程比例支持均分（100%/n）、重叠负载均衡（100%/0.5n）与加权。"""
    u = active_thread_pct_plan(132, 4, strategy='uniform')
    assert abs(u['sum_pct'] - 100.0) < 1e-6 and not u['oversubscribed']

    ov = active_thread_pct_plan(132, 4, strategy='overlap')
    assert abs(ov['clients'][0]['active_thread_pct'] - 50.0) < 1e-6
    assert abs(ov['sum_pct'] - 200.0) < 1e-6 and ov['oversubscribed']

    w = active_thread_pct_plan(132, 2, strategy='weighted', weights=[30, 70])
    assert abs(w['clients'][0]['active_thread_pct'] - 30.0) < 1e-6
    assert abs(w['clients'][1]['active_thread_pct'] - 70.0) < 1e-6


def test_mps_roofline_contention_model():
    """解析 Roofline 吞吐模型：高 AI 小任务并发提速；低 AI 访存受限任务受共享 HBM 争用封顶。"""
    # 算力受限（AI=400 > 脊点 295）、单进程仅用 25% SM：4 进程 MPS 相对时间片应近 4x 加速
    r1 = estimate_throughput(1, single_client_sm_frac=0.25, arithmetic_intensity=400.0, gpu_name='h100-sxm')
    r4 = estimate_throughput(4, single_client_sm_frac=0.25, arithmetic_intensity=400.0, gpu_name='h100-sxm')
    assert abs(r1['mps_speedup_vs_timeslice'] - 1.0) < 1e-9
    assert abs(r4['mps_speedup_vs_timeslice'] - 4.0) < 1e-9
    assert abs(r4['mps_total_tflops'] - 989.0) < 1e-6

    # 访存受限（AI=20 << 脊点 295，HBM 屋顶 = 3.35 * 20 = 67 TFLOPS < 单进程算力 247 TFLOPS）：
    # 4 进程并发仍被共享 HBM 封顶在 67 TFLOPS（加速比 1.0x，体现 MPS 无显存带宽 QoS）
    r_mem = estimate_throughput(4, single_client_sm_frac=0.25, arithmetic_intensity=20.0, gpu_name='h100-sxm')
    assert abs(r_mem['mps_total_tflops'] - 67.0) < 1e-6
    assert abs(r_mem['mps_speedup_vs_timeslice'] - 1.0) < 1e-9
    assert 'shared-HBM-contention' in r_mem['bottleneck']

    # 单调性：满载后继续增加进程，单进程吞吐严格递减
    r8 = estimate_throughput(8, single_client_sm_frac=0.25, arithmetic_intensity=400.0, gpu_name='h100-sxm')
    assert r8['mps_per_client_tflops'] < r4['mps_per_client_tflops']


def run_all():
    tests = [
        test_mig_80gb_profiles,
        test_mig_placement_two_3g_cannot_fit_1g,
        test_mig_placement_max_instances_and_bounds,
        test_mig_placement_order_and_fragmentation,
        test_mps_chunk_architecture_fixed,
        test_mps_static_partition_capacity_and_remainder,
        test_mps_active_thread_percentage_strategies,
        test_mps_roofline_contention_model,
    ]
    print('运行 GPU-12 MIG 与 MPS 测试套件...\n')
    for fn in tests:
        fn()
        print(f'✓ {fn.__name__}')
    print()
    print('=' * 50)
    print(f'全部 {len(tests)} 条测试通过 ✓')
    print('=' * 50)


if __name__ == '__main__':
    run_all()
