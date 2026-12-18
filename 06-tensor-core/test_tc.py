"""Tensor Core 与低精度格式模拟器单元测试：严格验证硬件规格、片段寄存器、流水线与格式边界。

运行：python3 test_tc.py  或  pytest test_tc.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from specs import get as get_gpu
import sim_tc
import sim_quantize


def test_architecture_warps_per_sm():
    """Ampere / Hopper / Blackwell 每 SM 最大驻留 warp 数均为 64（2048 线程），绝非 32。"""
    for arch in ('Ampere', 'Hopper', 'Blackwell', 'Blackwell Ultra', 'Rubin'):
        assert sim_tc.ARCHITECTURES[arch]['max_warp_per_sm'] == 64, f'{arch} 应为 64 warps/SM'
    assert sim_tc.ARCHITECTURES['Hopper']['fp16_flop_per_sm_cycle'] == 4096
    assert sim_tc.ARCHITECTURES['Hopper']['smem_bytes_per_cycle'] == 128
    print('✓ test_architecture_warps_per_sm')


def test_mma_sync_fragment_registers_vs_elements():
    """mma.sync m16n8k16 (f16 输入, f32 累加)：每线程 16 个元素，打包后占 10 个 32-bit 寄存器 (40 B)。"""
    frag = sim_tc.get_fragment_info('mma.sync', 16, 8, 16)
    assert frag['threads'] == 32
    assert frag['a_elems'] == 8 and frag['b_elems'] == 4 and frag['c_elems'] == 4
    assert frag['a_elems'] + frag['b_elems'] + frag['c_elems'] == 16
    assert frag['a_regs'] == 4 and frag['b_regs'] == 2 and frag['c_regs'] == 4
    assert frag['a_regs'] + frag['b_regs'] + frag['c_regs'] == 10

    wgmma = sim_tc.get_fragment_info('wgmma', 64, 256, 16)
    assert wgmma['threads'] == 128
    assert wgmma['acc_regs_per_thread'] == 128
    assert wgmma['smem_a_bytes'] == 64 * 16 * 2
    assert wgmma['smem_b_bytes'] == 16 * 256 * 2

    tc05 = sim_tc.get_fragment_info('tcgen05', 128, 256, 16)
    assert tc05['tmem_bytes'] == 128 * 256 * 4
    assert tc05['tmem_total_bytes'] == 256 * 1024
    assert tc05['acc_regs_per_thread'] == 0
    print('✓ test_mma_sync_fragment_registers_vs_elements')


def test_strength_and_smem_feeding_threshold():
    """H100 SMEM 喂数门槛 32 FLOP/B（64×64 恰好 32，128×128 = 64 满足，32×32 = 16 不足）。"""
    r_big = sim_tc.strength_analysis(4096, 4096, 4096, 128, 128, 'h100-sxm')
    assert abs(r_big['smem_ridge'] - 32.0) < 1e-6
    assert abs(r_big['strength_smem'] - 64.0) < 1e-6
    assert r_big['smem_fed'] is True
    assert r_big['bound'] == '算力'

    r_exact = sim_tc.strength_analysis(4096, 4096, 4096, 64, 64, 'h100-sxm')
    assert abs(r_exact['strength_smem'] - 32.0) < 1e-6
    assert r_exact['smem_fed'] is True

    r_small = sim_tc.strength_analysis(4096, 4096, 4096, 32, 32, 'h100-sxm')
    assert abs(r_small['strength_smem'] - 16.0) < 1e-6
    assert r_small['smem_fed'] is False
    print('✓ test_strength_and_smem_feeding_threshold')


def test_pipeline_monotonicity_and_luo2024_latency():
    """流水线周期严格单调：sync > double-buffer > multistage(4)，默认延迟为 Luo et al. 2024 478.8 cycles。"""
    assert abs(sim_tc.HOPPER_GMEM_LATENCY_CYCLES - 478.8) < 1e-6

    r_sync = sim_tc.pipeline_model('h100-sxm', 128, 128, 64, mode='sync')
    r_db = sim_tc.pipeline_model('h100-sxm', 128, 128, 64, mode='double-buffer')
    r_ms4 = sim_tc.pipeline_model('h100-sxm', 128, 128, 64, mode='multistage', stages=4)

    assert abs(r_sync['compute_cycles'] - 512.0) < 1e-6
    assert abs(r_sync['load_bw_cycles'] - 256.0) < 1e-6
    assert abs(r_sync['total_cycles'] - (512.0 + 478.8 + 256.0)) < 1e-6
    assert abs(r_db['total_cycles'] - (478.8 + 256.0)) < 1e-6
    assert abs(r_ms4['total_cycles'] - 512.0) < 1e-6
    assert abs(r_ms4['utilization_pct'] - 100.0) < 1e-6

    assert r_sync['utilization_pct'] < r_db['utilization_pct'] < r_ms4['utilization_pct']
    assert r_sync['achieved_tflops'] < r_db['achieved_tflops'] < r_ms4['achieved_tflops']
    print('✓ test_pipeline_monotonicity_and_luo2024_latency')


def test_fp8_and_fp4_exact_format_ranges():
    """精确校核 FP8 E4M3/E5M2 (Micikevicius et al. 2022)、FP16、BF16 与 FP4 E2M1 边界。"""
    e4m3 = sim_quantize.FORMATS['fp8-e4m3']
    assert e4m3['max'] == 448.0
    assert abs(e4m3['min_normal'] - 2.0**-6) < 1e-12
    assert abs(e4m3['min_subnormal'] - 2.0**-9) < 1e-12

    e5m2 = sim_quantize.FORMATS['fp8-e5m2']
    assert e5m2['max'] == 57344.0
    assert abs(e5m2['min_normal'] - 2.0**-14) < 1e-12
    assert abs(e5m2['min_subnormal'] - 2.0**-16) < 1e-12

    fp16 = sim_quantize.FORMATS['fp16']
    assert fp16['max'] == 65504.0
    assert abs(fp16['min_normal'] - 2.0**-14) < 1e-12
    assert abs(fp16['min_subnormal'] - 2.0**-24) < 1e-15

    fp4 = sim_quantize.FORMATS['fp4-e2m1']
    assert fp4['max'] == 6.0
    assert fp4['min_normal'] == 1.0
    assert fp4['min_subnormal'] == 0.5

    assert fp4['max'] < e4m3['max'] < e5m2['max'] < fp16['max'] < sim_quantize.FORMATS['bf16']['max']
    print('✓ test_fp8_and_fp4_exact_format_ranges')


def test_scale_overhead_effective_bits():
    """验证 MXFP4 = 4.25 bits/elem、NVFP4 = 4.5 bits/elem、128×128 权重块缩放开销 < 0.03%。"""
    mxfp4 = sim_quantize.scale_overhead(1000.0, 'mxfp4')
    nvfp4 = sim_quantize.scale_overhead(1000.0, 'nvfp4')
    block = sim_quantize.scale_overhead(671000.0, 'block')
    vec = sim_quantize.scale_overhead(1000.0, 'vector')

    assert abs(mxfp4['effective_bits'] - 4.25) < 1e-9
    assert abs(nvfp4['effective_bits'] - 4.50) < 1e-9
    assert abs(vec['effective_bits'] - 8.25) < 1e-9
    assert 0.02 < block['overhead_pct'] < 0.03
    print('✓ test_scale_overhead_effective_bits')


def test_quantization_noise_monotonicity():
    """尾数位越少，相对量化噪声严格越大：FP32 < FP16 < BF16 < E4M3 < E5M2 < FP4。"""
    order = ['fp32', 'fp16', 'bf16', 'fp8-e4m3', 'fp8-e5m2', 'fp4-e2m1']
    sigmas = [sim_quantize.quantization_noise(sim_quantize.FORMATS[f]['mant_bits']) for f in order]
    for i in range(len(sigmas) - 1):
        assert sigmas[i] < sigmas[i + 1], f'{order[i]} ({sigmas[i]}) 应严格小于 {order[i+1]} ({sigmas[i+1]})'
    print('✓ test_quantization_noise_monotonicity')


def test_deadzone_range_checks():
    """检查梯度缩放下溢与过流判定逻辑。"""
    c_safe = sim_quantize.check_value_range('fp8-e5m2', 1e-5 * 256, 1e-1 * 256)
    assert not c_safe['underflow'] and not c_safe['overflow'] and c_safe['fits_normal']

    c_over = sim_quantize.check_value_range('fp8-e5m2', 1e-5 * 1e7, 1e-1 * 1e7)
    assert c_over['overflow'] and not c_over['underflow']

    c_under = sim_quantize.check_value_range('fp8-e4m3', 1e-5, 1e-1)
    assert c_under['underflow'] and not c_under['overflow']
    print('✓ test_deadzone_range_checks')


def test_deepseek_v3_recipe_specs():
    """校核 DeepSeek-V3 关键规格：671B 总参、37B 激活、61 层、hidden=7168、N_C=128。"""
    res = sim_quantize.deepseek_v3_recipe()
    assert res['params_b'] == 671.0
    assert res['active_params_b'] == 37.0
    assert res['num_layers'] == 61
    assert res['hidden_dim'] == 7168
    assert res['accum_promotion_interval'] == 128
    assert abs(res['weight_savings_vs_bf16_pct'] - 50.0) < 0.1
    assert abs(res['weight_savings_vs_fp32_pct'] - 75.0) < 0.1
    assert res['ds_train_state_gb'] < res['fp32_train_state_gb']
    print('✓ test_deepseek_v3_recipe_specs')


def test_specs_dense_peaks():
    """验证 specs.py 中 H100 / A100 / B200 稠密峰值一致。"""
    h100 = get_gpu('h100-sxm')
    a100 = get_gpu('a100-sxm')
    b200 = get_gpu('b200')
    assert h100.bf16_tflops == 989.0
    assert h100.fp8_tflops == 1979.0
    assert a100.bf16_tflops == 312.0
    assert b200.bf16_tflops == 2250.0
    assert abs(h100.fp8_tflops / h100.bf16_tflops - 2.0) < 0.01
    print('✓ test_specs_dense_peaks')


def run_all_tests():
    tests = [
        test_architecture_warps_per_sm,
        test_mma_sync_fragment_registers_vs_elements,
        test_strength_and_smem_feeding_threshold,
        test_pipeline_monotonicity_and_luo2024_latency,
        test_fp8_and_fp4_exact_format_ranges,
        test_scale_overhead_effective_bits,
        test_quantization_noise_monotonicity,
        test_deadzone_range_checks,
        test_deepseek_v3_recipe_specs,
        test_specs_dense_peaks,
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
