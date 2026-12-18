"""Profiling CSV parser: nsys cuda_gpu_trace & ncu metrics analyzer (CPU-only).
对应 GPU-14 第 2、3、5、6 章：时间线间隔并集、真实空隙分析、无矛盾五分类、按精度选脊点的 Roofline 账本。

核心口径：
  1. 时间线与忙闲比（要求逐条事件含 Start (ns) 与 Duration (ns)，对应 nsys stats --report cuda_gpu_trace）：
     - 将所有事件按 [Start, Start + Duration] 合并重叠区间得到真实忙时间 busy_ns；
     - 总墙钟跨度 timeline_ns = max(End) - min(Start)；
     - 真实空闲 idle_ns = timeline_ns - busy_ns = 所有相邻忙区间空隙（next_start - prev_end）之和。
  2. 五分类瓶颈（严格按 SOL -> Tensor 管线 -> 占用率，与 Roofline 结论完全一致，不自相矛盾）：
     - LAUNCH : 小核高频发射（launch_count >= 100 且单次 < 10 us）-> 发射受限，合并或 CUDA Graph
     - MEM    : SOL-Memory >= 60% 且 >= SOL-Compute -> 显存带宽受限（撞 Roofline 斜坡）
     - TENSOR : SOL-Compute >= 60% 且 Tensor Pipe Active >= 40% -> Tensor Core 算力受限（撞对应精度屋顶）
     - COMPUTE: SOL-Compute >= 60% 且 Tensor Pipe Active < 40% -> 非 Tensor 计算受限（如 FP32/INT/SFU）
     - LATENCY: Compute 与 Memory SOL 均 < 60% -> 两侧屋顶皆未触及，受占用率/依赖延迟限制
  3. 按精度选 Roofline 脊点（GPU 规格取自 common/specs.py）：
     - Ridge(precision) = 稠密峰值 TFLOPS(precision) / HBM 带宽(TB/s)
     - 例如 H100 SXM：BF16 = 989 / 3.35 ≈ 295.2 FLOP/byte，FP8 = 1979 / 3.35 ≈ 590.7 FLOP/byte，FP32 = 67 / 3.35 = 20.0 FLOP/byte。

用法：
  python3 sim_prof_parse.py nsys --csv sample_nsys_kernels.csv
  python3 sim_prof_parse.py ncu --csv sample_ncu_metrics.csv --gpu h100-sxm
  python3 sim_prof_parse.py classify --nsys-csv sample_nsys_kernels.csv --ncu-csv sample_ncu_metrics.csv --gpu h100-sxm
"""
import argparse
import csv
import os
import sys
from collections import defaultdict
from typing import Dict, List, Tuple

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))
from specs import GPUS, get  # noqa: E402

# 各型号非 Tensor Core 的 FP32 稠密算力（TFLOPS，来源：各代 NVIDIA 架构白皮书）
FP32_DENSE_TFLOPS: Dict[str, float] = {
    'a100-sxm': 19.5,
    'h100-sxm': 67.0,
    'h100-pcie': 51.0,
    'h200-sxm': 67.0,
    'b200': 80.0,
    'rubin': 120.0,
    'rtx4090': 82.6,
}


def ridge_flop_per_byte(gpu_name: str, precision: str = 'BF16') -> Tuple[float, float, float]:
    """返回 (peak_tflops, hbm_tbs, ridge_flop_per_byte)，按 kernel 实际精度选择算力屋顶。"""
    gpu = get(gpu_name)
    prec = precision.strip().upper()
    if prec == 'BF16' or prec == 'FP16':
        peak = gpu.bf16_tflops
    elif prec == 'FP8':
        peak = gpu.fp8_tflops if gpu.fp8_tflops else gpu.bf16_tflops * 2.0
    elif prec == 'FP32':
        peak = FP32_DENSE_TFLOPS.get(gpu_name, gpu.bf16_tflops / 15.0)
    else:
        peak = gpu.bf16_tflops
    return peak, gpu.hbm_tbs, peak / gpu.hbm_tbs


def merge_intervals(intervals: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """合并重叠的时间区间 [(start, end), ...]，返回按时间升序的不重叠区间列表。"""
    if not intervals:
        return []
    ordered = sorted(intervals, key=lambda x: (x[0], x[1]))
    merged = [ordered[0]]
    for s, e in ordered[1:]:
        prev_s, prev_e = merged[-1]
        if s <= prev_e:
            merged[-1] = (prev_s, max(prev_e, e))
        else:
            merged.append((s, e))
    return merged


def parse_nsys_kernels(csv_path: str) -> Dict[str, object]:
    """解析含 Start (ns) 与 Duration (ns) 的 nsys cuda_gpu_trace CSV。"""
    events: List[Dict[str, object]] = []
    kernels: Dict[str, List[float]] = defaultdict(list)
    memcpy_total_ns = 0.0

    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or 'Start (ns)' not in reader.fieldnames or 'Duration (ns)' not in reader.fieldnames:
            raise ValueError('nsys CSV 必须包含 "Start (ns)" 和 "Duration (ns)" 列（请用 nsys stats --report cuda_gpu_trace 导出）')
        for row in reader:
            name = row.get('Name', '').strip()
            start_ns = float(row['Start (ns)'])
            dur_ns = float(row['Duration (ns)'])
            stream = row.get('Stream', '0').strip()
            is_memcpy = 'memcpy' in name.lower() or 'memset' in name.lower()
            events.append({
                'name': name,
                'start_ns': start_ns,
                'duration_ns': dur_ns,
                'end_ns': start_ns + dur_ns,
                'stream': stream,
                'is_memcpy': is_memcpy,
            })
            if is_memcpy:
                memcpy_total_ns += dur_ns
            else:
                kernels[name].append(dur_ns)

    if not events:
        raise ValueError('nsys CSV 中没有事件行')

    intervals = [(e['start_ns'], e['end_ns']) for e in events]
    merged = merge_intervals(intervals)
    min_start = merged[0][0]
    max_end = merged[-1][1]
    timeline_ns = max_end - min_start
    busy_ns = sum(e - s for s, e in merged)
    gaps_ns = [merged[i + 1][0] - merged[i][1] for i in range(len(merged) - 1)]
    idle_ns = timeline_ns - busy_ns

    return {
        'events': events,
        'kernels': dict(kernels),
        'memcpy_total_ns': memcpy_total_ns,
        'kernel_sum_ns': sum(sum(d) for d in kernels.values()),
        'timeline_ns': timeline_ns,
        'busy_ns': busy_ns,
        'idle_ns': idle_ns,
        'gaps_ns': gaps_ns,
        'merged_intervals': merged,
    }


def analyze_nsys(trace: Dict[str, object], gap_threshold_us: float = 100.0) -> Dict[str, float]:
    """基于区间并集与真实空隙输出 nsys 时间线分析。"""
    timeline_ns = float(trace['timeline_ns'])
    busy_ns = float(trace['busy_ns'])
    idle_ns = float(trace['idle_ns'])
    kernel_sum_ns = float(trace['kernel_sum_ns'])
    memcpy_ns = float(trace['memcpy_total_ns'])
    gaps_ns = list(trace['gaps_ns'])
    kernels: Dict[str, List[float]] = trace['kernels']

    busy_pct = 100.0 * busy_ns / timeline_ns if timeline_ns > 0 else 0.0
    idle_pct = 100.0 * idle_ns / timeline_ns if timeline_ns > 0 else 0.0
    max_gap_us = (max(gaps_ns) / 1e3) if gaps_ns else 0.0
    large_gaps = [g / 1e3 for g in gaps_ns if g / 1e3 > gap_threshold_us]

    print(f'{"设备利用率分析（区间并集口径）":^60}')
    print('-' * 60)
    print(f'总墙钟跨度          : {timeline_ns / 1e6:10.3f} ms')
    print(f'设备真实忙时间(并集): {busy_ns / 1e6:10.3f} ms ({busy_pct:5.1f}%)')
    print(f'  其中 Kernel 累加  : {kernel_sum_ns / 1e6:10.3f} ms')
    print(f'  其中 Memcpy 累加  : {memcpy_ns / 1e6:10.3f} ms')
    print(f'设备真实空闲时间    : {idle_ns / 1e6:10.3f} ms ({idle_pct:5.1f}%)')
    print()

    print(f'{"按 Kernel 名统计":^60}')
    print('-' * 60)
    print(f'{"Kernel 名":<38} {"次数":>5} {"总计(us)":>10} {"均值(us)":>9}')
    print('-' * 66)
    for name, durations in sorted(kernels.items(), key=lambda x: sum(x[1]), reverse=True):
        cnt = len(durations)
        tot_us = sum(durations) / 1e3
        avg_us = tot_us / cnt
        print(f'{name:<38} {cnt:>5} {tot_us:>10.1f} {avg_us:>9.1f}')

    print()
    print(f'{"真实时间线空隙（next_start - prev_end）":^60}')
    print('-' * 60)
    print(f'空隙段数            : {len(gaps_ns)}')
    print(f'空隙总计            : {sum(gaps_ns) / 1e3:10.1f} us（与空闲时间精确相等）')
    print(f'最大空隙            : {max_gap_us:10.1f} us')
    print(f'超过 {gap_threshold_us:g} us 的空隙 : {len(large_gaps)} 段' + (
        f' ({", ".join(f"{g:.1f} us" for g in large_gaps)})' if large_gaps else ''
    ))
    if large_gaps:
        print(f'结论: 存在 > {gap_threshold_us:g} us 的时间线空洞，结合 NVTX / CPU 行排查同步等、发射等或主机开销。')
    elif idle_pct > 5.0:
        print('结论: 存在多段短空隙累积，检查小核发射频率并评估 CUDA Graph 或算子融合。')
    else:
        print('结论: GPU 时间线较饱和，下一步进入 ncu 分析热点核内部瓶颈。')
    print()

    return {
        'timeline_ms': timeline_ns / 1e6,
        'busy_pct': busy_pct,
        'idle_pct': idle_pct,
        'max_gap_us': max_gap_us,
        'gap_sum_us': sum(gaps_ns) / 1e3,
        'large_gap_count': len(large_gaps),
    }


def parse_ncu_metrics(csv_path: str) -> List[Dict[str, object]]:
    """解析 ncu metrics CSV（包含精度与 Tensor Pipe Active 指标）。"""
    kernels_data: List[Dict[str, object]] = []
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            kernels_data.append({
                'name': row.get('Kernel Name', 'unknown').strip(),
                'precision': row.get('Precision', 'BF16').strip().upper(),
                'launch_count': int(float(row.get('Launch Count', '1') or 1)),
                'gpu_time_ns': float(row.get('GPU Time (ns)', '0') or 0),
                'sol_compute': float(row.get('SOL - Compute (%)', '0') or 0),
                'sol_memory': float(row.get('SOL - Memory (%)', '0') or 0),
                'tensor_pipe': float(row.get('Tensor Pipe Active (%)', '0') or 0),
                'mem_throughput': float(row.get('Memory Throughput (GB/s)', '0') or 0),
                'sm_occupancy': float(row.get('Achieved SM Occupancy (%)', '0') or 0),
                'stall_lg': float(row.get('Stall Reason - LG Throttle (%)', '0') or 0),
                'stall_icache': float(row.get('Stall Reason - Instruction Cache Miss (%)', '0') or 0),
                'stall_exec_dep': float(row.get('Stall Reason - Execution Dependency (%)', '0') or 0),
                'stall_mem_dep': float(row.get('Stall Reason - Memory Dependency (%)', '0') or 0),
                'stall_tcache': float(row.get('Stall Reason - Texture Cache Miss (%)', '0') or 0),
            })
    return kernels_data


def classify_kernel(k: Dict[str, object]) -> Tuple[str, str]:
    """五分类瓶颈判定（严格先看发射/SOL，再看 Tensor 管线，最后看低 SOL 延迟受限；与 Roofline 一致）。"""
    sol_c = float(k['sol_compute'])
    sol_m = float(k['sol_memory'])
    tensor = float(k.get('tensor_pipe', 0.0))
    sm_occ = float(k['sm_occupancy'])
    launches = int(k.get('launch_count', 1))
    avg_us = float(k.get('gpu_time_ns', 0.0)) / 1e3

    if launches >= 100 and 0 < avg_us < 10.0:
        return 'LAUNCH', f'{launches} 次微核，均值 {avg_us:.1f} us（发射开销主导）'

    if sol_m >= 60.0 and sol_m >= sol_c:
        return 'MEM', f'SOL-Memory {sol_m:.1f}% >= 60% 且高于 Compute ({sol_c:.1f}%)，显存带宽受限'

    if sol_c >= 60.0:
        if tensor >= 40.0:
            return 'TENSOR', f'SOL-Compute {sol_c:.1f}%，Tensor Pipe Active {tensor:.1f}%，Tensor Core 算力受限'
        return 'COMPUTE', f'SOL-Compute {sol_c:.1f}%，Tensor Pipe {tensor:.1f}%（非 Tensor 算力受限）'

    return 'LATENCY', f'SOL-Compute {sol_c:.1f}% 与 SOL-Memory {sol_m:.1f}% 均 < 60%，Occupancy {sm_occ:.1f}%（延迟/占用率受限）'


def analyze_ncu(kernels_data: List[Dict[str, object]], gpu_name: str = 'h100-sxm') -> List[Tuple[str, str]]:
    """分析 ncu metrics：五分类、Stall 排序、与分类完全一致的按精度 Roofline 账本。"""
    if not kernels_data:
        print('No kernel data found')
        return []

    gpu = get(gpu_name)
    print(f'{"五分类瓶颈分析 (GPU: " + gpu.name + ")":^64}')
    print('-' * 64)

    categories: Dict[str, List[Tuple[str, str, Dict[str, object]]]] = defaultdict(list)
    results: List[Tuple[str, str]] = []
    for k in kernels_data:
        cat, reason = classify_kernel(k)
        categories[cat].append((str(k['name']), reason, k))
        results.append((str(k['name']), cat))

    for cat in ('LAUNCH', 'MEM', 'TENSOR', 'COMPUTE', 'LATENCY'):
        if cat in categories:
            print(f'{cat}:')
            for name, reason, _ in categories[cat]:
                print(f'  {name}: {reason}')
    print()

    print(f'{"Stall Reason 排序（前 3 项）":^64}')
    print('-' * 64)
    for k in kernels_data:
        stalls = sorted([
            ('MemDep', float(k['stall_mem_dep'])),
            ('ExecDep', float(k['stall_exec_dep'])),
            ('LG Throttle', float(k['stall_lg'])),
            ('ICache Miss', float(k['stall_icache'])),
            ('TCache Miss', float(k['stall_tcache'])),
        ], key=lambda x: x[1], reverse=True)
        top3 = ', '.join(f'{n} {p:.1f}%' for n, p in stalls[:3])
        print(f'  {k["name"]}: {top3}')
    print()

    print(f'{"按精度选脊点的 Roofline 账本 (" + gpu.name + ")":^64}')
    print('-' * 64)
    for prec in ('BF16', 'FP8', 'FP32'):
        peak, hbm, ridge = ridge_flop_per_byte(gpu_name, prec)
        print(f'  {prec:<4} 屋顶: {peak:>6.1f} TFLOPS / {hbm:.2f} TB/s -> 脊点 {ridge:5.1f} FLOP/byte')
    print()

    for k in kernels_data:
        cat, _ = classify_kernel(k)
        prec = str(k['precision'])
        peak, hbm, ridge = ridge_flop_per_byte(gpu_name, prec)
        sol_c = float(k['sol_compute'])
        sol_m = float(k['sol_memory'])
        if cat == 'MEM':
            verdict = f'撞显存带宽斜坡（位于 {prec} 脊点 {ridge:.1f} FLOP/byte 左侧）'
        elif cat in ('TENSOR', 'COMPUTE'):
            verdict = f'接近 {prec} 算力屋顶（位于脊点 {ridge:.1f} FLOP/byte 右侧）'
        elif cat == 'LAUNCH':
            verdict = '单核外发射瓶颈（需在 nsys 时间线做算子融合或 CUDA Graph）'
        else:
            verdict = f'未触及 {prec} 算力或带宽屋顶（屋顶下方延迟/占用率受限，先消 stall / 提占用率）'
        print(f'  {k["name"]} [{prec}, 脊点 {ridge:.1f} FLOP/byte]:')
        print(f'    SOL-Compute {sol_c:5.1f}% | SOL-Memory {sol_m:5.1f}% | 分类 {cat} -> {verdict}')
    print()
    return results


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest='cmd', help='子命令')

    nsys_parser = subparsers.add_parser('nsys', help='解析 nsys cuda_gpu_trace CSV')
    nsys_parser.add_argument('--csv', required=True, help='输入 CSV 文件路径')
    nsys_parser.add_argument('--gap-us', type=float, default=100.0, help='判定大空隙阈值（us，默认 100）')

    ncu_parser = subparsers.add_parser('ncu', help='解析 ncu metrics CSV')
    ncu_parser.add_argument('--csv', required=True, help='输入 CSV 文件路径')
    ncu_parser.add_argument('--gpu', default='h100-sxm', help='GPU 型号（默认 h100-sxm）')

    classify_parser = subparsers.add_parser('classify', help='综合分析 nsys + ncu')
    classify_parser.add_argument('--nsys-csv', help='nsys cuda_gpu_trace CSV 路径')
    classify_parser.add_argument('--ncu-csv', help='ncu metrics CSV 路径')
    classify_parser.add_argument('--gpu', default='h100-sxm', help='GPU 型号（默认 h100-sxm）')

    args = parser.parse_args()

    if args.cmd == 'nsys':
        trace = parse_nsys_kernels(args.csv)
        analyze_nsys(trace, gap_threshold_us=args.gap_us)
    elif args.cmd == 'ncu':
        kernels_data = parse_ncu_metrics(args.csv)
        analyze_ncu(kernels_data, args.gpu)
    elif args.cmd == 'classify':
        if args.nsys_csv:
            print('=' * 64)
            print('Nsys Timeline Analysis')
            print('=' * 64)
            trace = parse_nsys_kernels(args.nsys_csv)
            analyze_nsys(trace)
        if args.ncu_csv:
            print('=' * 64)
            print('NCU Kernel Analysis')
            print('=' * 64)
            kernels_data = parse_ncu_metrics(args.ncu_csv)
            analyze_ncu(kernels_data, args.gpu)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
