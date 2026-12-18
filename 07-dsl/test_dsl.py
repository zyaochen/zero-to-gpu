"""DSL 性能模型单元测试：严格验证 Triton 块分组、CuTe 布局代数、Swizzle 位级冲突与真实 SMEM 过滤。

运行：python3 test_dsl.py  或  pytest test_dsl.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim_dsl import (
    Layout,
    block_order_sim,
    config_search,
    gpu_smem_optin_kb,
    layout_algebra_demo,
    swizzle_analysis,
)
from sim_autotune import (
    autotune_sweep,
    persistent_grid,
    reset_to_zero_cost,
    smem_usage,
)


def test_block_order_triton_tutorial_exact():
    """精确复现 Triton 教程 03-matrix-multiplication：9×9×9 块网格，GROUP_SIZE_M=3 将前 9 块 A/B 唯一加载从 90 降到 54 (-40%)。"""
    r = block_order_sim(
        m=1152, n=1152, k=1152,
        group_size_m=3,
        block_size_m=128, block_size_n=128, block_size_k=128,
        window=9,
    )
    assert r['num_blocks_m'] == 9 and r['num_blocks_n'] == 9 and r['num_blocks_k'] == 9
    assert r['naive_a_rows'] == 1 and r['naive_b_cols'] == 9
    assert r['naive_unique_ab_blocks'] == 90
    assert r['grouped_a_rows'] == 3 and r['grouped_b_cols'] == 3
    assert r['grouped_unique_ab_blocks'] == 54
    assert abs(r['l2_reduction_pct'] - 40.0) < 1e-6

    # GROUP_SIZE_M=1 退化为朴素行主序（0% 缩减）
    r_g1 = block_order_sim(1152, 1152, 1152, group_size_m=1, block_size_m=128, block_size_n=128, block_size_k=128, window=9)
    assert r_g1['grouped_unique_ab_blocks'] == 90
    assert abs(r_g1['l2_reduction_pct']) < 1e-6
    print('✓ test_block_order_triton_tutorial_exact')


def test_layout_algebra_row_and_col_coalesce():
    """CuTe Layout.coalesce 同时支持行主序和列主序连续合并，非连续布局保持不变。"""
    # 行主序 256×128 -> 合并为 [32768]:[1]
    r_row = layout_algebra_demo('256:128,128:1', do_coalesce=True)
    assert r_row['volume'] == 256 * 128
    assert r_row['is_contiguous'] is True
    assert r_row['coalesced_shape'] == [32768]
    assert r_row['coalesced_stride'] == [1]

    # 列主序 128×256 -> 合并为 [32768]:[1]
    r_col = layout_algebra_demo('128:1,256:128', do_coalesce=True)
    assert r_col['is_contiguous'] is True
    assert r_col['coalesced_shape'] == [32768]
    assert r_col['coalesced_stride'] == [1]

    # 非连续布局（跨度不匹配）不能合并成 1D 连续
    r_nc = layout_algebra_demo('256:256,128:1', do_coalesce=True)
    assert r_nc['is_contiguous'] is False
    assert r_nc['coalesced_shape'] == [256, 128]
    assert r_nc['coalesced_stride'] == [256, 1]
    print('✓ test_layout_algebra_row_and_col_coalesce')


def test_swizzle_bit_exact_conflict_ways():
    """32×32 FP32 共享内存上，CuTe Swizzle<B, 0, 5> 将列冲突路数精确从 32→16→8→4→2→1 逐级减半，行访问恒为 1-way。"""
    expected_col_ways = {0: 32, 1: 16, 2: 8, 3: 4, 4: 2, 5: 1}
    for b, exp_ways in expected_col_ways.items():
        r = swizzle_analysis(dtype='f32', swizzle_bits=b, tile_dim=32)
        assert r['shared_memory_banks'] == 32
        assert r['bytes_per_bank'] == 4
        assert r['baseline_row_ways'] == 1
        assert r['baseline_col_ways'] == 32
        assert r['swizzled_row_ways'] == 1, f'B={b} 行访问应保持 1-way，实际 {r["swizzled_row_ways"]}'
        assert r['swizzled_col_ways'] == exp_ways, f'B={b} 列访问应为 {exp_ways}-way，实际 {r["swizzled_col_ways"]}'
    print('✓ test_swizzle_bit_exact_conflict_ways')


def test_config_search_real_kb_not_mb():
    """配置空间过滤必须用 KiB（H100=227 KiB, A100=163 KiB），且不同 GPU SMEM 上限单调过滤。"""
    assert gpu_smem_optin_kb('h100-sxm') == 227
    assert gpu_smem_optin_kb('a100-sxm') == 163
    assert gpu_smem_optin_kb('rtx-4090') == 99

    r_h100 = config_search('h100-sxm', m=4096, n=4096, k=4096, dtype='f32')
    r_a100 = config_search('a100-sxm', m=4096, n=4096, k=4096, dtype='f32')
    r_48k = config_search('h100-sxm', m=4096, n=4096, k=4096, max_smem_kb=48, dtype='f32')

    assert r_h100['max_smem_kb'] == 227
    assert r_a100['max_smem_kb'] == 163
    # 绝不可能所有 64 个 FP32 大块配置都塞进 227 KiB（例如 256×256×128 双缓冲 = 512 KiB）
    assert 0 < r_48k['valid_configs'] < r_a100['valid_configs'] < r_h100['valid_configs'] < r_h100['theoretical_configs']
    print('✓ test_config_search_real_kb_not_mb')


def test_smem_usage_real_hardware_thresholds():
    """128×128×32 FP32 双缓冲 = 64 KiB + 1 KiB 保留 = 65 KiB：超 48 KiB 静态默认，满足 RTX 4090/A100/H100 opt-in。"""
    r = smem_usage(block_m=128, block_n=128, block_k=32, dtype='f32', num_stages=2)
    assert r['smem_subtotal'] == 2 * (128 * 32 + 32 * 128) * 4  # 65536 B = 64 KiB
    assert abs(r['total_kb'] - 65.0) < 1e-6
    assert r['fits_static_48kb'] is False
    assert r['fits_rtx4090_99kb'] is True
    assert r['fits_a100_163kb'] is True
    assert r['fits_h100_227kb'] is True

    # 256×256×64 BF16 5 级缓冲 = 320 KiB + 1 KiB = 321 KiB -> 超出 H100 227 KiB opt-in
    r_big = smem_usage(block_m=256, block_n=256, block_k=64, dtype='bf16', num_stages=5)
    assert abs(r_big['total_kb'] - 321.0) < 1e-6
    assert r_big['fits_h100_227kb'] is False
    print('✓ test_smem_usage_real_hardware_thresholds')


def test_persistent_grid_min_sm_tiles():
    """持久化网格启动块数 = min(SM, tiles_m × tiles_n)：H100 132 SM 处理 4096 瓦片 -> 132 块，缩减 31.03x。"""
    r = persistent_grid(m=4096, n=4096, k=4096, block_m=64, block_n=64, gpu_name='h100-sxm')
    assert r['num_sms'] == 132
    assert r['traditional_grid_blocks'] == 4096
    assert r['persistent_grid_blocks'] == 132
    assert r['tiles_per_sm_max'] == 32  # ceil(4096 / 132)
    assert abs(r['grid_reduction_ratio'] - 4096 / 132) < 1e-6

    # 小矩阵瓦片数 < SM 数时，只启动瓦片数个块（不空转多余 SM）
    r_small = persistent_grid(m=256, n=256, k=256, block_m=64, block_n=64, gpu_name='h100-sxm')
    assert r_small['traditional_grid_blocks'] == 16
    assert r_small['persistent_grid_blocks'] == 16
    assert abs(r_small['grid_reduction_ratio'] - 1.0) < 1e-6
    print('✓ test_persistent_grid_min_sm_tiles')


def test_autotune_sweep_gpu_monotonicity():
    """Autotune 真实 SMEM 过滤（不人为截断）：RTX 4090 (99 KiB) < A100 (163 KiB) < H100 (227 KiB) < 全部 54 个。"""
    r_4090 = autotune_sweep('rtx-4090', 4096, 4096, 4096, block_k=64, dtype='bf16')
    r_a100 = autotune_sweep('a100-sxm', 4096, 4096, 4096, block_k=64, dtype='bf16')
    r_h100 = autotune_sweep('h100-sxm', 4096, 4096, 4096, block_k=64, dtype='bf16')

    assert r_4090['all_candidate_configs'] == 54
    assert 0 < r_4090['valid_configs_count'] < r_a100['valid_configs_count'] < r_h100['valid_configs_count'] < 54
    assert r_h100['max_candidate_smem_kb'] > 227
    print('✓ test_autotune_sweep_gpu_monotonicity')


def test_reset_to_zero_cost():
    """4096×4096 FP32 矩阵 = 67.11 MB，H100 (3.35 TB/s) 清零耗时约 20.03 μs。"""
    r = reset_to_zero_cost(4096, 4096, 'h100-sxm')
    assert r['total_bytes'] == 4096 * 4096 * 4
    expected_us = (4096 * 4096 * 4) / (3.35e12) * 1e6
    assert abs(r['time_us'] - expected_us) < 1e-6
    print('✓ test_reset_to_zero_cost')


def run_all_tests():
    tests = [
        test_block_order_triton_tutorial_exact,
        test_layout_algebra_row_and_col_coalesce,
        test_swizzle_bit_exact_conflict_ways,
        test_config_search_real_kb_not_mb,
        test_smem_usage_real_hardware_thresholds,
        test_persistent_grid_min_sm_tiles,
        test_autotune_sweep_gpu_monotonicity,
        test_reset_to_zero_cost,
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
