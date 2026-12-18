"""GEMM 与占用率模拟器单元测试：严格验证公式、数值精度、单调性与硬件边界。

运行：python3 test_gemm.py  或  pytest test_gemm.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from specs import get as get_gpu
import sim_gemm
import sim_occupancy


def test_flops_and_min_gbytes():
    """验证 4096^3 FP32 的 FLOP (137.44 GFLOP) 和访存下限 (201.33 MB)。"""
    state = sim_gemm.GEMMState(m=4096, n=4096, k=4096, dtype_bytes=4)
    assert state.flops() == 2 * 4096**3
    min_mb, _ = state.min_gbytes()
    expected_mb = 3 * 4096 * 4096 * 4 / 1e6  # 201.326592 MB
    assert abs(min_mb - expected_mb) < 1e-6
    print('✓ test_flops_and_min_gbytes')


def test_naive_gbytes_and_intensity():
    """朴素 4096^3 FP32：访存 549,822.9 MB，算术强度 ~0.25 FLOP/B。"""
    state = sim_gemm.GEMMState(m=4096, n=4096, k=4096, dtype_bytes=4)
    naive_mb, _ = state.naive_gbytes()
    expected_mb = (2 * 4096**3 + 4096**2) * 4 / 1e6
    assert abs(naive_mb - expected_mb) < 1e-3
    ai = state.flops() / (naive_mb * 1e6)
    assert abs(ai - 0.25) < 0.001
    print('✓ test_naive_gbytes_and_intensity')


def test_blocked_actual_traffic_not_lower_bound():
    """128×128 分块 4096^3 FP32 实际访存应为 ~4,362.1 MB（A+B ~4.29 GB + C 67.1 MB），绝非 201.3 MB 下限。"""
    state = sim_gemm.GEMMState(m=4096, n=4096, k=4096, dtype_bytes=4)
    min_mb, _ = state.min_gbytes()
    naive_mb, _ = state.naive_gbytes()
    blocked_mb, _ = state.blocked_gbytes(128, 128, 8)

    # A 读 32 遍 + B 读 32 遍 + C 写 1 遍 = 65 * 4096^2 * 4 B = 4362.07616 MB
    expected_mb = (32 * 4096 * 4096 + 32 * 4096 * 4096 + 4096 * 4096) * 4 / 1e6
    assert abs(blocked_mb - expected_mb) < 1e-4
    assert min_mb < blocked_mb < naive_mb

    # 强度约 31.51 FLOP/B（忽略 C 时精确为 32.0），跨过 H100 FP32 拐点 20
    ai = state.flops() / (blocked_mb * 1e6)
    assert 31.4 < ai < 31.6
    print('✓ test_blocked_actual_traffic_not_lower_bound')


def test_blocked_monotonicity_with_tile_size():
    """分块尺寸增大 -> 实际 HBM 流量严格递减、算术强度严格递增。"""
    state = sim_gemm.GEMMState(m=4096, n=4096, k=4096, dtype_bytes=4)
    tiles = [(1, 1), (32, 32), (64, 64), (128, 128), (256, 128)]
    prev_mb = float('inf')
    prev_ai = 0.0
    for bm, bn in tiles:
        mb, _ = state.blocked_gbytes(bm, bn, 8)
        ai = state.flops() / (mb * 1e6)
        assert mb < prev_mb, f'{bm}×{bn} 访存 {mb} 应严格小于前档 {prev_mb}'
        assert ai > prev_ai, f'{bm}×{bn} 强度 {ai} 应严格大于前档 {prev_ai}'
        prev_mb = mb
        prev_ai = ai
    print('✓ test_blocked_monotonicity_with_tile_size')


def test_fp32_vs_bf16_ridge_point():
    """区分执行路径峰值：H100 FP32 = 67 TFLOPS (拐点 20.0)，BF16 Tensor Core = 989 TFLOPS (拐点 295.2)。"""
    h100 = get_gpu('h100-sxm')
    fp32_peak, _ = sim_gemm.peak_tflops_for_dtype('h100-sxm', 4)
    bf16_peak, _ = sim_gemm.peak_tflops_for_dtype('h100-sxm', 2)

    assert fp32_peak == 67.0
    assert bf16_peak == 989.0
    assert abs(fp32_peak / h100.hbm_tbs - 20.0) < 0.01
    assert abs(bf16_peak / h100.hbm_tbs - 295.22) < 0.1
    assert bf16_peak > fp32_peak * 10
    print('✓ test_fp32_vs_bf16_ridge_point')


def test_thread_tile_smem_reuse_exact():
    """线程分块 8×8 相对 1×1 将每乘加 SMEM 读次数降为 1/8（片上强度严格 8 倍）。"""
    state = sim_gemm.GEMMState(m=4096, n=4096, k=4096, dtype_bytes=4)
    ai_1x1, _ = state.thread_tile_reduction(1, 1, block_k=8)
    ai_4x4, _ = state.thread_tile_reduction(4, 4, block_k=8)
    ai_8x8, _ = state.thread_tile_reduction(8, 8, block_k=8)

    assert abs(ai_1x1 - 0.25) < 1e-6
    assert abs(ai_4x4 - 1.00) < 1e-6
    assert abs(ai_8x8 - 2.00) < 1e-6
    assert abs(ai_8x8 / ai_1x1 - 8.0) < 1e-6

    # 16×16 = 256 累加器 > 255 每线程硬上限 -> 拒绝并返回 0
    ai_spill, desc_spill = state.thread_tile_reduction(16, 16, block_k=8)
    assert ai_spill == 0.0 and '255' in desc_spill
    print('✓ test_thread_tile_smem_reuse_exact')


def test_h100_occupancy_multi_block_exact():
    """复现 GPU-05 第 5 章表：H100 (64 warp/SM, 64K regs)，block=256 (8 warp)，按多块驻留算占用率。"""
    analyzer = sim_occupancy.GEMMRegisterAnalysis()
    assert analyzer.max_warps_per_sm == 64

    # (regs_per_thread, expected_blocks, expected_warps, expected_occ_pct)
    cases = [
        (32, 8, 64, 100.0),
        (64, 4, 32, 50.0),
        (128, 2, 16, 25.0),
        (192, 1, 8, 12.5),
    ]
    for regs, exp_blocks, exp_warps, exp_occ in cases:
        res = analyzer.occupancy_from_resources(block_size=256, regs_per_thread=regs, smem_per_block=0)
        assert res['resident_blocks'] == exp_blocks, f'regs={regs}: {res}'
        assert res['active_warps'] == exp_warps, f'regs={regs}: {res}'
        assert abs(res['occupancy_pct'] - exp_occ) < 1e-6, f'regs={regs}: {res}'

    # 复现 GPU-03 第 2.4 节：block=256, regs=32, smem=48 KiB (+1 KiB 保留 = 49 KiB -> 228//49 = 4 块 = 50%)
    res_smem = analyzer.occupancy_from_resources(block_size=256, regs_per_thread=32, smem_per_block=48 * 1024)
    assert res_smem['resident_blocks'] == 4
    assert res_smem['active_warps'] == 32
    assert abs(res_smem['occupancy_pct'] - 50.0) < 1e-6
    print('✓ test_h100_occupancy_multi_block_exact')


def test_occupancy_register_monotonicity_and_spill():
    """线程分块越大 -> 寄存器严格增加、占用率单调非递增；16×16 触发寄存器溢出标记。"""
    analyzer = sim_occupancy.GEMMRegisterAnalysis()
    prev_regs = 0
    prev_occ = 101.0
    for tm in [1, 2, 4, 8]:
        regs = analyzer.regs_per_thread_for_tile(tm, tm, dtype_bytes=4)
        _, _, occ, _ = analyzer.occupancy_analysis(block_size=256, thread_m=tm, thread_n=tm)
        assert regs > prev_regs
        assert 0.0 <= occ <= prev_occ
        prev_regs = regs
        prev_occ = occ

    # 1×1 应能达到 100%，8×8 应显著低于 1×1（~25%）
    _, _, occ_1x1, _ = analyzer.occupancy_analysis(256, 1, 1)
    _, _, occ_8x8, _ = analyzer.occupancy_analysis(256, 8, 8)
    assert occ_1x1 == 100.0
    assert occ_8x8 == 25.0

    # 16×16 超过 255 寄存器硬上限
    res_spill = analyzer.occupancy_from_resources(256, analyzer.regs_per_thread_for_tile(16, 16))
    assert res_spill['spilled'] is True
    print('✓ test_occupancy_register_monotonicity_and_spill')


def test_shared_memory_h100_limits():
    """验证 H100 共享内存常量（228 KiB/SM, 227 KiB/block opt-in, 48 KiB default）及超限判定。"""
    assert sim_gemm.SMEM_PER_SM == 228 * 1024
    assert sim_gemm.SMEM_PER_BLOCK_OPTIN == 227 * 1024
    assert sim_gemm.SMEM_PER_BLOCK_DEFAULT == 48 * 1024

    analyzer = sim_occupancy.GEMMRegisterAnalysis()
    # 超过 227 KiB opt-in -> 无法驻留任何 block
    res_over = analyzer.occupancy_from_resources(256, 32, smem_per_block=228 * 1024)
    assert res_over['resident_blocks'] == 0
    assert res_over['occupancy_pct'] == 0.0

    # 128×128×8 FP32 单缓冲 8 KiB，低于 48 KiB 默认限制
    state = sim_gemm.GEMMState(4096, 4096, 4096, dtype_bytes=4)
    ai_def, _ = state.thread_tile_reduction(8, 8, block_k=8, use_optin=False)
    assert ai_def > 0

    # BK=64 时 128×128×64 FP32 单缓冲 = 64 KiB > 48 KiB 默认限制，但 <= 227 KiB opt-in
    ai_no_opt, _ = state.thread_tile_reduction(8, 8, block_k=64, use_optin=False)
    ai_opt, _ = state.thread_tile_reduction(8, 8, block_k=64, use_optin=True)
    assert ai_no_opt == 0.0
    assert ai_opt > 0.0
    print('✓ test_shared_memory_h100_limits')


def test_small_and_non_divisible_matrices():
    """小矩阵与非整除尺寸的 ceil 边界正确。"""
    state = sim_gemm.GEMMState(m=1, n=1, k=1, dtype_bytes=4)
    assert state.flops() == 2
    min_mb, _ = state.min_gbytes()
    blocked_mb, _ = state.blocked_gbytes(128, 128, 8)
    assert abs(blocked_mb - min_mb) < 1e-12

    state2 = sim_gemm.GEMMState(m=300, n=300, k=300, dtype_bytes=4)
    mb2, _ = state2.blocked_gbytes(128, 128, 8)
    # ceil(300/128) = 3 -> A 读 3 遍 + B 读 3 遍 + C 写 1 遍 = 7 * 300^2 * 4 B
    assert abs(mb2 - 7 * 300 * 300 * 4 / 1e6) < 1e-9
    print('✓ test_small_and_non_divisible_matrices')


def run_all_tests():
    tests = [
        test_flops_and_min_gbytes,
        test_naive_gbytes_and_intensity,
        test_blocked_actual_traffic_not_lower_bound,
        test_blocked_monotonicity_with_tile_size,
        test_fp32_vs_bf16_ridge_point,
        test_thread_tile_smem_reuse_exact,
        test_h100_occupancy_multi_block_exact,
        test_occupancy_register_monotonicity_and_spill,
        test_shared_memory_h100_limits,
        test_small_and_non_divisible_matrices,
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
