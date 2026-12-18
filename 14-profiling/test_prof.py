"""14-profiling CPU 测试（无需 GPU）。

覆盖：
  1. nsys cuda_gpu_trace 的区间并集、真实空隙（next_start - prev_end）与重叠流处理
  2. ncu 五分类（LAUNCH / MEM / TENSOR / COMPUTE / LATENCY）及与 Roofline 一致性
  3. 按精度选 Roofline 脊点（H100 SXM：BF16 ~295.2、FP8 ~590.7、FP32 = 20.0 FLOP/byte；支持多 GPU 型号）
  4. GPU-Util 不被 int() 截断为 0、占空比模型与按墙钟跨度逆推时间线
  5. gpu_workload.py 四段真实 CUDA 负载定义完备

运行方式：python3 test_prof.py  或  pytest test_prof.py
"""
import contextlib
import csv
import io
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import sim_prof_parse as sp
import sim_gpu_util as su
import gpu_workload as gw


def test_nsys_sample_interval_union_and_gaps():
    trace = sp.parse_nsys_kernels(os.path.join(HERE, 'sample_nsys_kernels.csv'))
    # 10_000_000 .. 17_200_000 ns -> 7.200 ms（不是数秒）
    assert trace['timeline_ns'] == 7_200_000.0
    assert trace['busy_ns'] == 6_559_300.0
    assert trace['idle_ns'] == 640_700.0
    # 真实空闲时间与各段 next_start - prev_end 空隙之和精确相等
    assert abs(sum(trace['gaps_ns']) - trace['idle_ns']) < 1e-6
    assert abs(max(trace['gaps_ns']) - 332_200.0) < 1e-6
    large_gaps = [g for g in trace['gaps_ns'] if g > 100_000.0]
    assert len(large_gaps) == 2


def test_nsys_overlapping_streams_interval_union():
    """多 stream 重叠执行时，busy_ns 必须取区间并集，GPU 忙占比不得超过 100%。"""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False, newline='') as f:
        w = csv.DictWriter(f, fieldnames=['Start (ns)', 'Duration (ns)', 'Stream', 'Grid X', 'Name'])
        w.writeheader()
        w.writerow({'Start (ns)': 0, 'Duration (ns)': 1000, 'Stream': 7, 'Grid X': 64, 'Name': 'gemm_a'})
        w.writerow({'Start (ns)': 500, 'Duration (ns)': 1000, 'Stream': 14, 'Grid X': 0, 'Name': 'memcpy_HtoD'})
        w.writerow({'Start (ns)': 2000, 'Duration (ns)': 500, 'Stream': 7, 'Grid X': 64, 'Name': 'gemm_b'})
        path = f.name

    try:
        trace = sp.parse_nsys_kernels(path)
        # [0, 1500] union [2000, 2500] => timeline=2500, busy=2000, idle=500, gap=[500]
        assert trace['timeline_ns'] == 2500.0
        assert trace['busy_ns'] == 2000.0
        assert trace['idle_ns'] == 500.0
        assert trace['gaps_ns'] == [500.0]
        assert trace['busy_ns'] < trace['kernel_sum_ns'] + trace['memcpy_total_ns']
    finally:
        os.unlink(path)


def test_nsys_rejects_missing_start_column():
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False, newline='') as f:
        w = csv.DictWriter(f, fieldnames=['Name', 'Duration (ns)'])
        w.writeheader()
        w.writerow({'Name': 'gemm', 'Duration (ns)': 1000})
        path = f.name

    try:
        raised = False
        try:
            sp.parse_nsys_kernels(path)
        except ValueError:
            raised = True
        assert raised, '缺少 Start (ns) 列应抛出 ValueError'
    finally:
        os.unlink(path)


def test_ncu_five_categories_and_sample_consistency():
    # 验证 sample_ncu_metrics.csv 的四个核各归其类、无分类/Roofline 矛盾
    sample = sp.parse_ncu_metrics(os.path.join(HERE, 'sample_ncu_metrics.csv'))
    cats = {k['name']: sp.classify_kernel(k)[0] for k in sample}
    assert cats['ampere_bf16_s16816gemm_bf16_128x128'] == 'TENSOR'
    assert cats['fp32_sgemm_cublas_kernel'] == 'COMPUTE'
    assert cats['elementwise_scale_bf16_kernel'] == 'MEM'
    assert cats['low_occ_dep_chain_fp32_kernel'] == 'LATENCY'

    # 验证 LAUNCH 类别可达
    tiny_launch = {
        'name': 'tiny_add_kernel', 'precision': 'BF16', 'launch_count': 2000,
        'gpu_time_ns': 1500.0, 'sol_compute': 5.0, 'sol_memory': 8.0,
        'tensor_pipe': 0.0, 'sm_occupancy': 12.0,
    }
    assert sp.classify_kernel(tiny_launch)[0] == 'LAUNCH'


def test_precision_aware_roofline_ridge():
    # H100 SXM：BF16 = 989 / 3.35 ≈ 295.22，FP8 = 1979 / 3.35 ≈ 590.75，FP32 = 67 / 3.35 = 20.0
    _, _, r_bf16 = sp.ridge_flop_per_byte('h100-sxm', 'BF16')
    _, _, r_fp8 = sp.ridge_flop_per_byte('h100-sxm', 'FP8')
    _, _, r_fp32 = sp.ridge_flop_per_byte('h100-sxm', 'FP32')
    _, _, r_a100_bf16 = sp.ridge_flop_per_byte('a100-sxm', 'BF16')

    assert abs(r_bf16 - 989.0 / 3.35) < 0.01
    assert abs(r_fp8 - 1979.0 / 3.35) < 0.01
    assert abs(r_fp32 - 20.0) < 0.01
    assert abs(r_a100_bf16 - 312.0 / 2.039) < 0.01
    assert r_fp8 > r_bf16 > r_a100_bf16 > r_fp32


def test_gpu_util_no_zero_truncation_and_duty_cycle():
    # 1 kernel × 1 SM on H100 -> 100% GPU-Util, ~0.76% SM Activity
    m1 = su.compute_gpu_util_metrics(num_kernels=1, sm_occupancy=1.0 / 132, gpu='h100-sxm', duty_cycle=1.0)
    assert m1['active_sms'] == 1
    assert m1['gpu_util_pct'] == 100.0
    assert abs(m1['sm_activity_pct'] - 100.0 / 132) < 1e-6

    # 极小 sm_occupancy 不能因 int() 截断成 0 SM / 0% GPU-Util
    m2 = su.compute_gpu_util_metrics(num_kernels=2, sm_occupancy=0.001, gpu='h100-sxm', duty_cycle=1.0)
    assert m2['active_sms'] >= 1
    assert m2['gpu_util_pct'] == 100.0

    # 占空比 20%（微核 2 us + 发射间隙 8 us）
    m3 = su.compute_gpu_util_metrics(num_kernels=1, sm_occupancy=1.0, gpu='h100-sxm', duty_cycle=0.20)
    assert abs(m3['gpu_util_pct'] - 20.0) < 1e-6
    assert abs(m3['sm_activity_pct'] - 20.0) < 1e-6


def test_gpu_util_timeline_wall_clock():
    events = [
        {'timestamp_ns': 0, 'duration_ns': 1_000_000, 'sm_count': 1},
        {'timestamp_ns': 2_000_000, 'duration_ns': 1_000_000, 'sm_count': 1},
    ]
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        json.dump(events, f)
        path = f.name

    try:
        with contextlib.redirect_stdout(io.StringIO()):
            r = su.timeline_analysis(path, total_sm=132)
        assert abs(r['wall_ms'] - 3.0) < 1e-6
        assert abs(r['gpu_util_pct'] - 200.0 / 3.0) < 1e-6
        assert abs(r['avg_active_sms'] - 2.0 / 3.0) < 1e-6
    finally:
        os.unlink(path)


def test_gpu_workload_runners_defined():
    assert set(gw.RUNNERS.keys()) == {'1', '2', '3', '4'}
    assert set(gw.WORKLOAD_META.keys()) == {'1', '2', '3', '4'}
    for fn in gw.RUNNERS.values():
        assert callable(fn)


def main():
    tests = [
        test_nsys_sample_interval_union_and_gaps,
        test_nsys_overlapping_streams_interval_union,
        test_nsys_rejects_missing_start_column,
        test_ncu_five_categories_and_sample_consistency,
        test_precision_aware_roofline_ridge,
        test_gpu_util_no_zero_truncation_and_duty_cycle,
        test_gpu_util_timeline_wall_clock,
        test_gpu_workload_runners_defined,
    ]
    for fn in tests:
        fn()
    print(f'PASS ({len(tests)} tests)')


if __name__ == '__main__':
    main()
