"""GPU-Util vs SM Activity 分析器（CPU-only）。
对应 GPU-14 第 3、8 章：nvidia-smi GPU-Util 不等于干活。

核心原理：
  - nvidia-smi GPU-Util：采样周期（1 s 到 1/6 s）内“至少有一个 kernel 在 GPU 上执行”的时间占比，按单卡分别报告。
  - DCGM SM Activity (DCGM_FI_PROF_SM_ACTIVE, ID 1002)：所有 SM 上“至少有一个 warp 活跃”的时间比例均值。
    经验线：>= 80% 才可能是用好 GPU 的必要条件（仍需看 Tensor/DRAM Activity），< 50% 多半并行度不足。

子命令：
  scenario   给定并发核数、每核 SM 占用与占空比，算 GPU-Util 与真实 SM Activity
  timeline   从 JSON 事件时间线（含 timestamp_ns, duration_ns, sm_count）按墙钟跨度逆推 GPU-Util 与 SM Activity
  mislead    演示四种常见监控误区（含单卡 1 SM 100%、微核空隙与多卡报表平均失真）

用法：
  python3 sim_gpu_util.py scenario --num-kernel 1 --sm-occupancy 0.01
  python3 sim_gpu_util.py mislead
"""
import argparse
import json
import math
import os
import sys
from typing import Dict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))
from specs import get  # noqa: E402


def compute_gpu_util_metrics(
    num_kernels: int,
    sm_occupancy: float,
    gpu: str = 'h100-sxm',
    duty_cycle: float = 1.0,
) -> Dict[str, float]:
    """计算单卡 GPU-Util（采样期有核跑的时间占比）与真实 SM Activity（活跃 SM 时间占比均值）。

    任何正规模的运行中 kernel 至少占用 1 个 SM（不因 int() 截断成 0）。
    duty_cycle in [0, 1] 表示采样周期内 GPU 上有核在跑的时间占比（考虑发射/同步空隙）。
    """
    gpu_obj = get(gpu)
    total_sm = gpu_obj.sm
    duty = max(0.0, min(1.0, duty_cycle))

    if num_kernels <= 0 or sm_occupancy <= 0.0 or duty <= 0.0:
        active_sms = 0
        gpu_util_pct = 0.0
        sm_activity_pct = 0.0
    else:
        # 只要有 kernel 在跑，至少占 1 个 SM，上限为整卡 total_sm
        raw_sms = num_kernels * sm_occupancy * total_sm
        active_sms = min(total_sm, max(1, int(math.ceil(raw_sms - 1e-9))))
        gpu_util_pct = 100.0 * duty
        sm_activity_pct = (active_sms / total_sm) * 100.0 * duty

    return {
        'gpu': gpu,
        'total_sm': total_sm,
        'active_sms': active_sms,
        'duty_cycle': duty,
        'gpu_util_pct': gpu_util_pct,
        'sm_activity_pct': sm_activity_pct,
    }


def scenario_gpu_util(num_kernels: int, sm_occupancy: float, gpu: str = 'h100-sxm', duty_cycle: float = 1.0) -> Dict[str, float]:
    m = compute_gpu_util_metrics(num_kernels, sm_occupancy, gpu=gpu, duty_cycle=duty_cycle)
    total_sm = int(m['total_sm'])
    active_sms = int(m['active_sms'])
    gpu_util_pct = m['gpu_util_pct']
    sm_activity = m['sm_activity_pct']

    print(f'{"GPU-Util vs SM Activity 场景分析":^60}')
    print('-' * 60)
    print(f'GPU 型号              : {gpu} ({total_sm} SMs)')
    print(f'并发 kernel 数        : {num_kernels}')
    print(f'每个 kernel 占用 SM % : {sm_occupancy * 100:.2f}% | 时间占空比: {duty_cycle * 100:.1f}%')
    print()
    print(f'峰值活跃 SM 数        : {active_sms} / {total_sm}')
    print(f'GPU-Util（nvidia-smi）: {gpu_util_pct:5.1f}%')
    print(f'SM Activity（DCGM）   : {sm_activity:5.1f}%')
    print()

    if sm_activity < 50.0:
        print(f'警告: SM Activity 仅 {sm_activity:.1f}%（< 50%），数据并行度不足或存在大量空隙。')
    elif sm_activity < 80.0:
        print(f'注意: SM Activity {sm_activity:.1f}%（50%–80%），仍有提升空间，结合 Tensor/DRAM Activity 复查。')
    else:
        print(f'正常: SM Activity {sm_activity:.1f}%（>= 80%），满足用好 GPU 的必要条件。')
    print()
    return m


def misleading_cases():
    """演示四种监控误导现象（严格对齐 GPU-14 第 3、8 章）。"""
    print(f'{"GPU-Util 四种监控误区":^60}')
    print('=' * 60)
    print()

    print('误区 1: 1 个常驻 kernel 只占 1 个 SM -> GPU-Util 100%，真实 SM Activity 0.8%')
    print('-' * 60)
    scenario_gpu_util(num_kernels=1, sm_occupancy=1.0 / 132, duty_cycle=1.0)

    print('误区 2: 2 个极小并发核各占 1 个 SM -> GPU-Util 仍 100%，真实 SM Activity 仅 1.5%')
    print('-' * 60)
    scenario_gpu_util(num_kernels=2, sm_occupancy=1.0 / 132, duty_cycle=1.0)

    print('误区 3: 50 个满卡微核（各跑 2 us，核间发射空隙 8 us，占空比 20%）-> GPU-Util 与 SM Activity 同跌至 20%')
    print('-' * 60)
    scenario_gpu_util(num_kernels=1, sm_occupancy=1.0, duty_cycle=0.20)

    print('误区 4: 8 卡节点仅 GPU0 跑满 -> 报表把 8 卡取平均得 12.5%（注：nvidia-smi 按卡分别报 100%/0%）')
    print('-' * 60)
    per_card = [100.0] + [0.0] * 7
    dashboard_avg = sum(per_card) / len(per_card)
    print(f'nvidia-smi 按卡输出   : GPU0={per_card[0]:.0f}%, GPU1..7=0%（工具本身不取节点平均）')
    print(f'监控报表按节点求平均  : {dashboard_avg:.1f}%（把 1 卡满载 + 7 卡空闲混成了“整机 12.5%”）')
    print('正确做法              : 报表按卡与按任务拆分，同时上报 SM Activity 与 Tensor Activity。')
    print()


def timeline_analysis(timeline_file: str, total_sm: int = 132) -> Dict[str, float]:
    """从 JSON 事件列表（[{timestamp_ns, duration_ns, sm_count}, ...]）按真实墙钟跨度逆推利用率。"""
    if not os.path.exists(timeline_file):
        raise FileNotFoundError(f'文件不存在: {timeline_file}')

    with open(timeline_file, 'r', encoding='utf-8') as f:
        events = json.load(f)

    if not events:
        raise ValueError('时间线文件为空')

    min_start = min(float(e['timestamp_ns']) for e in events)
    max_end = max(float(e['timestamp_ns']) + float(e['duration_ns']) for e in events)
    wall_ns = max_end - min_start
    if wall_ns <= 0:
        raise ValueError('墙钟跨度必须大于 0')

    # 计算并集忙时间（GPU-Util）与总活跃 SM-ns（SM Activity）
    intervals = sorted((float(e['timestamp_ns']), float(e['timestamp_ns']) + float(e['duration_ns'])) for e in events)
    merged = [intervals[0]]
    for s, e in intervals[1:]:
        if s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    busy_ns = sum(e - s for s, e in merged)

    total_active_sm_ns = sum(min(total_sm, float(e.get('sm_count', 0))) * float(e['duration_ns']) for e in events)
    avg_active_sms = min(float(total_sm), total_active_sm_ns / wall_ns)
    gpu_util_pct = 100.0 * busy_ns / wall_ns
    sm_activity_pct = 100.0 * avg_active_sms / total_sm

    print(f'{"时间线逆推分析":^60}')
    print('-' * 60)
    print(f'总墙钟跨度            : {wall_ns / 1e6:.3f} ms')
    print(f'GPU-Util（有核忙占比）: {gpu_util_pct:.1f}%')
    print(f'平均活跃 SM 数        : {avg_active_sms:.2f} / {total_sm}')
    print(f'SM Activity           : {sm_activity_pct:.1f}%')
    print()

    return {
        'wall_ms': wall_ns / 1e6,
        'gpu_util_pct': gpu_util_pct,
        'avg_active_sms': avg_active_sms,
        'sm_activity_pct': sm_activity_pct,
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest='cmd', help='子命令')

    scenario_parser = subparsers.add_parser('scenario', help='单卡场景计算')
    scenario_parser.add_argument('--num-kernel', type=int, default=1, help='并发 kernel 数')
    scenario_parser.add_argument('--sm-occupancy', type=float, default=0.01, help='每个 kernel 占用 SM 比例 (0..1]')
    scenario_parser.add_argument('--duty-cycle', type=float, default=1.0, help='有核在跑的时间占空比 (0..1]')
    scenario_parser.add_argument('--gpu', default='h100-sxm', help='GPU 型号（默认 h100-sxm）')

    timeline_parser = subparsers.add_parser('timeline', help='从 JSON 时间线逆推利用率')
    timeline_parser.add_argument('--file', required=True, help='时间线 JSON 文件')
    timeline_parser.add_argument('--total-sm', type=int, default=132, help='总 SM 数（默认 132）')

    subparsers.add_parser('mislead', help='演示四种常见监控误区')

    args = parser.parse_args()

    if args.cmd == 'scenario':
        scenario_gpu_util(args.num_kernel, args.sm_occupancy, gpu=args.gpu, duty_cycle=args.duty_cycle)
    elif args.cmd == 'timeline':
        timeline_analysis(args.file, args.total_sm)
    elif args.cmd == 'mislead':
        misleading_cases()
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
