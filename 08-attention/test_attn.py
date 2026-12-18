"""注意力流量、算力账本、在线 softmax 与 MUFU exp 单元测试。

运行：python3 test_attn.py  或  pytest test_attn.py
"""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from specs import get as get_gpu
from sim_attn import blocked_attn_hbm, naive_attn_hbm
from sim_online_softmax import (
    exp_cost_estimate,
    get_mufu_spec,
    io_lower_analysis,
    max_block_size_for_sram,
    online_softmax_stats,
)


def test_naive_attn_exact_reads_and_writes():
    """标准三段式 (N=8192, d=128, 32 heads, BF16)：读 (3Nd+2N²)*2*32=8.79 GB，写 (Nd+2N²)*2*32=8.66 GB，总 17.45 GB。"""
    n, d, heads = 8192, 128, 32
    acc = naive_attn_hbm(seq_len=n, head_dim=d, num_heads=heads)

    exp_reads = (3 * n * d + 2 * n * n) * 2 * heads / 1e9
    exp_writes = (n * d + 2 * n * n) * 2 * heads / 1e9
    assert abs(acc.hbm_reads_gb - exp_reads) < 1e-6
    assert abs(acc.hbm_writes_gb - exp_writes) < 1e-6
    assert abs(acc.hbm_total_gb - (exp_reads + exp_writes)) < 1e-6
    assert 17.4 < acc.hbm_total_gb < 17.5
    print('✓ test_naive_attn_exact_reads_and_writes')


def test_compute_flops_includes_two_gemms_and_heads():
    """全注意力 FLOPs = 4*N²*d*heads（Q@K^T 与 P@V 两个 GEMM）；H100 (989 TFLOPS) 下 N=8192,d=128,32头 = 1111.7 μs (~1.11 ms)。"""
    n, d, heads = 8192, 128, 32
    acc = naive_attn_hbm(n, d, heads, causal=False)
    assert acc.total_flops() == 4 * n * n * d * heads
    t_h100_us = acc.ops_if_compute(989.0)
    expected_us = (4 * n * n * d * heads) / (989.0 * 1e12) * 1e6
    assert abs(t_h100_us - expected_us) < 1e-4
    assert 1100.0 < t_h100_us < 1125.0  # ~1.11 ms，绝非 17.4 μs

    # 因果掩码减半
    acc_causal = naive_attn_hbm(n, d, heads, causal=True)
    assert acc_causal.total_flops() == acc.total_flops() // 2
    assert abs(acc_causal.ops_if_compute(989.0) - t_h100_us / 2.0) < 1e-4
    print('✓ test_compute_flops_includes_two_gemms_and_heads')


def test_blocked_fa2_traffic_and_causal():
    """FA2 外扫 Q (B=256, N=8192, d=128, 32 heads)：读 4.36 GB + 写 0.067 GB = 4.43 GB，相对标准削减 ~3.94x。"""
    n, d, heads, bs = 8192, 128, 32, 256
    naive = naive_attn_hbm(n, d, heads)
    blocked = blocked_attn_hbm(n, d, heads, block_size=bs)

    num_q = math.ceil(n / bs)  # 32
    exp_reads = (1 + 2 * num_q) * n * d * 2 * heads / 1e9
    exp_writes = n * d * 2 * heads / 1e9
    assert abs(blocked.hbm_reads_gb - exp_reads) < 1e-6
    assert abs(blocked.hbm_writes_gb - exp_writes) < 1e-6
    assert abs(blocked.hbm_total_gb - (exp_reads + exp_writes)) < 1e-6

    ratio = naive.hbm_total_gb / blocked.hbm_total_gb
    assert 3.9 < ratio < 4.0

    # 因果掩码使 K/V 读次近似减半
    blocked_c = blocked_attn_hbm(n, d, heads, block_size=bs, causal=True)
    assert blocked_c.hbm_total_gb < blocked.hbm_total_gb * 0.55
    print('✓ test_blocked_fa2_traffic_and_causal')


def test_online_softmax_numerical_equivalence():
    """数值验证在线 softmax 与标准 two-pass softmax 在双精度下完全等价（误差 < 1e-12）。"""
    scores = [float((i * 37 % 101) - 50) / 10.0 for i in range(512)]
    values = [float((i * 19 % 73) - 36) / 10.0 for i in range(512)]

    # 标准 two-pass softmax 加权和
    m_all = max(scores)
    exps_all = [math.exp(s - m_all) for s in scores]
    l_all = sum(exps_all)
    ref_out = sum(e * v for e, v in zip(exps_all, values)) / l_all

    # 分块在线 softmax（block_size = 64）
    m = -float('inf')
    l = 0.0
    o = 0.0
    for start in range(0, len(scores), 64):
        s_blk = scores[start:start + 64]
        v_blk = values[start:start + 64]
        m_new = max(m, max(s_blk))
        alpha = math.exp(m - m_new) if m > -float('inf') else 0.0
        l *= alpha
        o *= alpha
        for s, v in zip(s_blk, v_blk):
            e = math.exp(s - m_new)
            l += e
            o += e * v
        m = m_new
    online_out = o / l

    assert abs(online_out - ref_out) < 1e-12, f'online={online_out} vs ref={ref_out}'
    print('✓ test_online_softmax_numerical_equivalence')


def test_mufu_exp_cost_real_h100_and_b200():
    """H100 MUFU (132 SM × 16 exp/cyc × 1.83 GHz = 3865 GExp/s) 执行 N=8192, 32 heads 全部 N² exp 约 557.7 μs。"""
    spec_h100 = get_mufu_spec('h100-sxm')
    assert spec_h100['smem_kb'] == 227
    assert spec_h100['sm'] == 132
    assert abs(spec_h100['clock_ghz'] - 1.83) < 0.01

    n, bs, heads = 8192, 256, 32
    stats = online_softmax_stats(n, 128, bs, heads)
    assert stats['num_blocks'] == 32
    assert stats['rescales_per_token'] == 31
    assert stats['softmax_exps'] == n * n * heads
    assert stats['total_exps'] == (n * n + n * 31) * heads

    exp_us = exp_cost_estimate(n, stats['num_blocks'], heads, 'h100-sxm')
    expected_us = ((n * n + n * 31) * heads) / (132 * 16 * 1.83e9) * 1e6
    assert abs(exp_us - expected_us) < 1e-4
    # MUFU exp ~558 μs 约占 H100 Tensor Core 矩阵乘下限 (1112 μs) 的 50%，是真实瓶颈
    assert 500.0 < exp_us < 600.0

    # B200 (148 SM, 1.85 GHz) MUFU 吞吐略高于 H100，但 Tensor Core 算力翻倍导致 exp/GEMM 占比更高
    exp_b200 = exp_cost_estimate(n, stats['num_blocks'], heads, 'b200')
    assert exp_b200 < exp_us
    print('✓ test_mufu_exp_cost_real_h100_and_b200')


def test_io_lower_bound_and_sram_defaults():
    """H100 默认 SRAM 227 KiB（非 96 KB）；绝对下限 4Nd = 0.268 GB，满足 4Nd < FA2 < 标准三段式。"""
    res = io_lower_analysis(8192, 128, 32, 'h100-sxm')
    assert res['sram_kb'] == 227
    exp_4nd_gb = 4 * 8192 * 128 * 2 * 32 / 1e9  # 0.268435456 GB
    assert abs(res['io_4nd_gb'] - exp_4nd_gb) < 1e-6
    assert res['io_4nd_gb'] < res['blocked_gb'] < res['naive_gb']

    # H100 (227 KiB) 能装下的最大块大小严格大于 A100 (163 KiB)
    b_h100 = max_block_size_for_sram(227, 128)
    b_a100 = max_block_size_for_sram(163, 128)
    assert b_h100 > b_a100 > 128
    print('✓ test_io_lower_bound_and_sram_defaults')


def test_scaling_and_monotonicity():
    """序列长度加倍：标准三段式流量近似 ×4；分块大小增大：FA2 HBM 流量严格递减。"""
    h100 = get_gpu('h100-sxm')
    t8 = naive_attn_hbm(8192, 128, 32).time_us(h100.hbm_tbs)
    t16 = naive_attn_hbm(16384, 128, 32).time_us(h100.hbm_tbs)
    assert 3.9 < t16 / t8 < 4.05

    prev_gb = float('inf')
    for bs in [64, 128, 256, 512]:
        gb = blocked_attn_hbm(8192, 128, 32, bs).hbm_total_gb
        assert gb < prev_gb, f'B={bs} ({gb:.2f} GB) 应严格小于前档 ({prev_gb:.2f} GB)'
        prev_gb = gb
    print('✓ test_scaling_and_monotonicity')


def run_all_tests():
    tests = [
        test_naive_attn_exact_reads_and_writes,
        test_compute_flops_includes_two_gemms_and_heads,
        test_blocked_fa2_traffic_and_causal,
        test_online_softmax_numerical_equivalence,
        test_mufu_exp_cost_real_h100_and_b200,
        test_io_lower_bound_and_sram_defaults,
        test_scaling_and_monotonicity,
    ]
    passed = 0
    failed = 0
    for test in tests:
        try:
            test()
            passed += 1
        except AssertionError as e:
            print(f'✗ {test.__name__}: {e}')
            failed += 1
        except Exception as e:
            print(f'✗ {test.__name__}: {type(e).__name__}: {e}')
            failed += 1
    print(f'\n结果：{passed} 通过，{failed} 失败')
    return failed == 0


if __name__ == '__main__':
    sys.exit(0 if run_all_tests() else 1)
