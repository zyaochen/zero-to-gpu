"""MPS（Multi-Process Service）资源划分与解析 Roofline 吞吐模型（CPU）。对应 GPU-12 第 5-6、8 章。

核心规范（NVIDIA MPS 文档 — When to Use MPS / Static SM Partitioning）：
  1. 静态 SM 分区按架构固定的硬件 chunk 分配（不是“SM 数 / 进程数”）：
     - Hopper 及以后（SM 9.0+，如 H100 SXM5 = 132 SM）：每个 chunk = 8 SM -> 16 个完整 chunk + 余 4 SM。
     - Hopper 之前（如 Ampere A100 = 108 SM）：v2 接口每 chunk = 4 SM（27 chunk）；v3 接口每 chunk = 2 SM（54 chunk）。
     - 余数 SM 处理：v2 自动归最早创建的分区；v3 不自动分配，仅允许一个分区通过 --include-remainder=true 认领。
     - 容量硬上限：所有分区的总 chunk 数不得超过整卡可用 chunk 数，超额直接报错（不会静默超分到 150%）。
  2. 活跃线程比例（CUDA_MPS_ACTIVE_THREAD_PERCENTAGE）：
     - 软上限，控制单个客户端可见的 SM 数（cudaDevAttrMultiProcessorCount），允许各客户端比例之和 > 100%
       以实现负载均衡重叠（如 NVIDIA 建议的 100% / (0.5 * n)）。
  3. 解析吞吐与争用模型（无拍脑袋固定“切换开销”百分比）：
     - 基于 common/specs.py 的单卡峰值算力（TFLOPS）与显存带宽（HBM TB/s），对比时间片（单上下文串行）
       与 MPS（多客户端并发填满 SM，但共享 HBM 带宽且无显存带宽 QoS）。

子命令：
  chunk           按 GPU 架构与 MPS 版本计算硬件 chunk 大小、chunk 总数与余数 SM
  partition       静态 SM 分区校验（强制总 chunk <= 可用 chunk，支持 v2/v3 余数规则）
  active-pct      CUDA_MPS_ACTIVE_THREAD_PERCENTAGE 活跃线程比例策略计算
  utilization     基于 Roofline 与共享 HBM 争用的解析多进程吞吐模型

用法：
  python3 sim_mps_calc.py chunk --gpu h100-sxm --mps-version v3
  python3 sim_mps_calc.py partition --gpu h100-sxm --percentage 40 30 20 10
  python3 sim_mps_calc.py active-pct --gpu h100-sxm --processes 4 --strategy overlap
  python3 sim_mps_calc.py utilization --gpu h100-sxm --processes 4 --sm-frac 0.25 --ai 300
"""
import argparse
import math
import os
import sys
from typing import Dict, List, Optional

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))
from specs import get  # noqa: E402


def get_chunk_size(arch: str, mps_version: str = 'v3') -> int:
    """按 NVIDIA MPS 文档返回架构决定的静态分区 chunk 大小（SM/chunk）。

    - Hopper / Blackwell / Rubin：固定 8 SM/chunk
    - Pre-Hopper（Ampere 等）：v2 为 4 SM/chunk，v3 为 2 SM/chunk
    """
    a = arch.lower()
    if a in ('hopper', 'blackwell', 'blackwell ultra', 'rubin'):
        return 8
    v = mps_version.lower()
    if v == 'v2':
        return 4
    if v == 'v3':
        return 2
    raise ValueError(f'未知 MPS 版本：{mps_version}，可选 v2 / v3')


def calculate_chunk_layout(
    total_sm: int,
    arch: str = 'Hopper',
    mps_version: str = 'v3',
) -> Dict[str, object]:
    """计算指定 GPU 在静态 SM 分区下的 chunk 大小、整块数与余数 SM。"""
    chunk_sm = get_chunk_size(arch, mps_version)
    num_chunks = total_sm // chunk_sm
    remainder_sm = total_sm % chunk_sm
    if remainder_sm == 0:
        rem_rule = '无余数 SM'
    elif mps_version.lower() == 'v2':
        rem_rule = f'v2 接口：全部 chunk 分完后，余下 {remainder_sm} SM 自动归最早创建的分区'
    else:
        rem_rule = f'v3 接口：余下 {remainder_sm} SM 不自动分配，每卡最多 1 个分区可加 --include-remainder=true 认领'

    return {
        'total_sm': total_sm,
        'arch': arch,
        'mps_version': mps_version,
        'chunk_sm': chunk_sm,
        'num_chunks': num_chunks,
        'remainder_sm': remainder_sm,
        'remainder_rule': rem_rule,
    }


def partition_sm(
    total_sm: int,
    percentages: List[float],
    arch: str = 'Hopper',
    mps_version: str = 'v3',
    include_remainder_idx: Optional[int] = None,
) -> Dict[str, object]:
    """计算 MPS 静态 SM 分区（严格按硬件 chunk 对齐并强制执行硬容量上限）。

    每个客户端按 floor 或 nearest-chunk 映射并可显式校验总 chunk <= num_chunks。
    这里采用“满足目标比例所需的最小 chunk 数 = ceil(target_sm / chunk_sm)”（至少 1 chunk），
    若合计 chunk 数超过硬件可用 chunk 总数，直接返回 valid=False 并给出真实超额报错。
    """
    if not percentages:
        raise ValueError('至少需要 1 个客户端分区')
    if any(p <= 0 for p in percentages):
        raise ValueError('每个分区目标比例必须 > 0')

    layout = calculate_chunk_layout(total_sm, arch=arch, mps_version=mps_version)
    chunk_sm = int(layout['chunk_sm'])
    num_chunks = int(layout['num_chunks'])
    remainder_sm = int(layout['remainder_sm'])

    allocations = []
    total_chunks_req = 0
    for idx, pct in enumerate(percentages):
        ideal_sm = (pct / 100.0) * total_sm
        chunks_req = max(1, math.ceil(ideal_sm / chunk_sm))
        total_chunks_req += chunks_req
        allocations.append({
            'client': idx + 1,
            'target_pct': float(pct),
            'ideal_sm': ideal_sm,
            'chunks': chunks_req,
            'assigned_sm': chunks_req * chunk_sm,
            'extra_remainder_sm': 0,
        })

    if total_chunks_req > num_chunks:
        return {
            'valid': False,
            'error': (
                f'静态分区申请超额：共需 {total_chunks_req} 个 chunk（{total_chunks_req * chunk_sm} SM），'
                f'超过整卡可用上限 {num_chunks} 个 chunk（{num_chunks * chunk_sm} SM，余 {remainder_sm} SM）。'
                '真实 MPS 静态分区会直接拒绝超额请求，请调低比例或改用活跃线程比例软上限。'
            ),
            'layout': layout,
            'allocations': allocations,
            'total_chunks_requested': total_chunks_req,
            'total_chunks_available': num_chunks,
            'total_assigned_sm': total_chunks_req * chunk_sm,
        }

    # 余数 SM 归属（严格按 v2 vs v3 文档规则）
    if remainder_sm > 0:
        if mps_version.lower() == 'v2' and total_chunks_req == num_chunks:
            allocations[0]['extra_remainder_sm'] = remainder_sm
            allocations[0]['assigned_sm'] += remainder_sm
        elif mps_version.lower() == 'v3' and include_remainder_idx is not None:
            if not (0 <= include_remainder_idx < len(allocations)):
                raise ValueError(f'include_remainder_idx 越界：{include_remainder_idx}')
            allocations[include_remainder_idx]['extra_remainder_sm'] = remainder_sm
            allocations[include_remainder_idx]['assigned_sm'] += remainder_sm

    for a in allocations:
        a['actual_pct'] = 100.0 * a['assigned_sm'] / total_sm

    total_assigned = sum(a['assigned_sm'] for a in allocations)
    return {
        'valid': True,
        'error': '',
        'layout': layout,
        'allocations': allocations,
        'total_chunks_requested': total_chunks_req,
        'total_chunks_available': num_chunks,
        'total_assigned_sm': total_assigned,
        'unallocated_chunks': num_chunks - total_chunks_req,
        'unallocated_sm': total_sm - total_assigned,
    }


def active_thread_pct_plan(
    total_sm: int,
    num_processes: int,
    strategy: str = 'uniform',
    weights: Optional[List[float]] = None,
) -> Dict[str, object]:
    """按 NVIDIA MPS 文档推荐策略计算 CUDA_MPS_ACTIVE_THREAD_PERCENTAGE 软上限。

    策略（GPU-12 第 6 章）：
      - uniform : 每客户端 100% / n（总和 100%，不能借用别人空闲 SM）
      - overlap : 每客户端 min(100%, 100% / (0.5 * n))（允许重叠负载均衡）
      - weighted: 按负载权重比例分配（归一化至 100%）
    """
    if num_processes < 1:
        raise ValueError('进程数必须 >= 1')

    strat = strategy.lower()
    if strat == 'uniform':
        pcts = [100.0 / num_processes] * num_processes
    elif strat == 'overlap':
        cap = min(100.0, 100.0 / (0.5 * num_processes))
        pcts = [cap] * num_processes
    elif strat == 'weighted':
        if not weights or len(weights) != num_processes or sum(weights) <= 0:
            raise ValueError('weighted 策略需要提供长度等于进程数的正权重列表')
        wsum = sum(weights)
        pcts = [100.0 * w / wsum for w in weights]
    else:
        raise ValueError(f'未知策略：{strategy}，可选 uniform / overlap / weighted')

    clients = []
    for idx, pct in enumerate(pcts):
        # 活跃线程比例向下折算可见 SM 数（至少 1 SM）
        visible_sm = max(1, int(math.floor(total_sm * pct / 100.0)))
        clients.append({
            'client': idx + 1,
            'active_thread_pct': pct,
            'visible_sm': visible_sm,
        })

    return {
        'total_sm': total_sm,
        'strategy': strat,
        'sum_pct': sum(pcts),
        'oversubscribed': sum(pcts) > 100.0 + 1e-6,
        'clients': clients,
    }


def estimate_throughput(
    num_processes: int,
    single_client_sm_frac: float = 0.25,
    arithmetic_intensity: float = 300.0,
    gpu_name: str = 'h100-sxm',
) -> Dict[str, object]:
    """基于 Roofline 与共享 HBM 带宽争用的解析多进程吞吐模型（零拍脑袋常数）。

    原理（对应 GPU-12 第 1、8 章）：
      - 时间片（无 MPS）：不同 CUDA 上下文只能分时上计算引擎，任意时刻仅 1 个进程在跑，
        有效算力上限受限于单个进程的 SM 占有率：min(peak_tflops * sm_frac, hbm_tbs * AI)。
      - MPS 并发执行：N 个进程同时驻留 SM，聚合活跃 SM 占比 = min(1.0, N * sm_frac)；
        但 MPS 不提供显存带宽 QoS，所有并发进程争抢同一张卡的 HBM 带宽（hbm_tbs）。
        因此聚合可达吞吐 = min(peak_tflops * min(1.0, N * sm_frac), hbm_tbs * AI)。
    """
    if num_processes < 1:
        raise ValueError('num_processes 必须 >= 1')
    if not (0.0 < single_client_sm_frac <= 1.0):
        raise ValueError('single_client_sm_frac 必须在 (0, 1] 内')
    if arithmetic_intensity <= 0:
        raise ValueError('arithmetic_intensity 必须 > 0')

    gpu = get(gpu_name)
    peak_tf = gpu.bf16_tflops
    hbm_tbs = gpu.hbm_tbs
    ridge = peak_tf / hbm_tbs  # FLOP/byte

    mem_roof_tf = hbm_tbs * arithmetic_intensity  # TB/s * FLOP/byte = TFLOPS

    # 时间片：同一时刻只有 1 个上下文在跑
    ts_compute_roof = peak_tf * single_client_sm_frac
    ts_total_tf = min(ts_compute_roof, mem_roof_tf)
    ts_per_client_tf = ts_total_tf / num_processes

    # MPS：N 个进程并发填满 SM，但共享整卡 HBM 带宽
    mps_agg_sm_frac = min(1.0, num_processes * single_client_sm_frac)
    mps_compute_roof = peak_tf * mps_agg_sm_frac
    mps_total_tf = min(mps_compute_roof, mem_roof_tf)
    mps_per_client_tf = mps_total_tf / num_processes

    if mps_total_tf >= mem_roof_tf - 1e-9 and mem_roof_tf < mps_compute_roof:
        bottleneck = 'shared-HBM-contention（所有并发客户端争用共享 HBM 带宽，MPS 无显存带宽 QoS）'
    elif mps_agg_sm_frac < 1.0:
        bottleneck = 'underfilled-SM（并发客户端总需求仍未填满整卡 SM）'
    else:
        bottleneck = 'compute-saturated（整卡 SM 已饱和，每进程按 1/N 均分算力）'

    return {
        'gpu': gpu.name,
        'total_sm': gpu.sm,
        'peak_tflops': peak_tf,
        'hbm_tbs': hbm_tbs,
        'ridge_flop_per_byte': ridge,
        'num_processes': num_processes,
        'single_client_sm_frac': single_client_sm_frac,
        'arithmetic_intensity': arithmetic_intensity,
        'timeslice_total_tflops': ts_total_tf,
        'timeslice_per_client_tflops': ts_per_client_tf,
        'mps_agg_sm_frac': mps_agg_sm_frac,
        'mps_total_tflops': mps_total_tf,
        'mps_per_client_tflops': mps_per_client_tf,
        'mps_speedup_vs_timeslice': mps_total_tf / ts_total_tf if ts_total_tf > 0 else 1.0,
        'gpu_compute_util_pct': 100.0 * mps_total_tf / peak_tf,
        'bottleneck': bottleneck,
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest='cmd', help='子命令')

    chunk_p = subparsers.add_parser('chunk', help='按架构计算 MPS 静态分区 chunk 大小与余数 SM')
    chunk_p.add_argument('--gpu', default='h100-sxm', help='GPU 型号（默认 h100-sxm）')
    chunk_p.add_argument('--mps-version', default='v3', choices=['v2', 'v3'], help='MPS 接口版本')

    part_p = subparsers.add_parser('partition', help='MPS 静态 SM 分区（强制硬容量上限）')
    part_p.add_argument('--gpu', default='h100-sxm', help='GPU 型号')
    part_p.add_argument('--mps-version', default='v3', choices=['v2', 'v3'])
    part_p.add_argument('--processes', type=int, default=None, help='进程数（未指定 --percentage 时均分）')
    part_p.add_argument('--percentage', nargs='+', type=float, default=None, help='各客户端目标比例 (%)')
    part_p.add_argument('--include-remainder-client', type=int, default=None, help='v3 下认领余数 SM 的客户端编号（从 1 开始）')

    pct_p = subparsers.add_parser('active-pct', help='CUDA_MPS_ACTIVE_THREAD_PERCENTAGE 软上限规划')
    pct_p.add_argument('--gpu', default='h100-sxm', help='GPU 型号')
    pct_p.add_argument('--processes', type=int, required=True, help='客户端数量')
    pct_p.add_argument('--strategy', default='uniform', choices=['uniform', 'overlap', 'weighted'])
    pct_p.add_argument('--weights', nargs='+', type=float, default=None, help='weighted 策略权重')

    util_p = subparsers.add_parser('utilization', help='Roofline 与共享 HBM 争用解析吞吐模型')
    util_p.add_argument('--gpu', default='h100-sxm', help='GPU 型号')
    util_p.add_argument('--processes', type=int, required=True, help='并发客户端数')
    util_p.add_argument('--sm-frac', type=float, default=0.25, help='单客户端独占卡时能占用的 SM 比例（0..1）')
    util_p.add_argument('--ai', type=float, default=300.0, help='算术强度（FLOP/byte，默认 300）')

    args = parser.parse_args()
    if not args.cmd:
        parser.print_help()
        return

    gpu = get(args.gpu)
    total_sm = gpu.sm if gpu.sm > 0 else 132

    if args.cmd == 'chunk':
        res = calculate_chunk_layout(total_sm, arch=gpu.arch, mps_version=args.mps_version)
        print(f'MPS 静态 SM 分区硬件布局（{gpu.name}，{gpu.arch} 架构，MPS {args.mps_version}）')
        print(f'  总 SM 数      : {res["total_sm"]}')
        print(f'  chunk 大小    : {res["chunk_sm"]} SM/chunk（由 GPU 架构固定，与进程数无关）')
        print(f'  可用 chunk 数 : {res["num_chunks"]} 个（合计 {res["num_chunks"] * res["chunk_sm"]} SM）')
        print(f'  余数 SM       : {res["remainder_sm"]} SM')
        print(f'  余数处理规则  : {res["remainder_rule"]}')

    elif args.cmd == 'partition':
        if args.percentage is not None:
            pcts = args.percentage
        elif args.processes is not None:
            # 均分可用 chunk 对应比例
            pcts = [100.0 / args.processes] * args.processes
        else:
            print('错误：请指定 --percentage 或 --processes', file=sys.stderr)
            sys.exit(1)

        rem_idx = (args.include_remainder_client - 1) if args.include_remainder_client else None
        res = partition_sm(total_sm, pcts, arch=gpu.arch, mps_version=args.mps_version, include_remainder_idx=rem_idx)
        lay = res['layout']
        print(f'MPS 静态 SM 分区（{gpu.name}，{total_sm} SM = {lay["num_chunks"]} chunks × {lay["chunk_sm"]} SM + 余 {lay["remainder_sm"]} SM）')
        if not res['valid']:
            print(f'✗ 分配失败：{res["error"]}')
            return

        print(f'{"客户端":>6} {"目标%":>8} {"理想SM":>8} {"chunk":>6} {"余数SM":>7} {"实得SM":>8} {"实际%":>8}')
        print('-' * 60)
        for a in res['allocations']:
            print(
                f'{a["client"]:>6} {a["target_pct"]:>7.1f}% {a["ideal_sm"]:>8.1f} '
                f'{a["chunks"]:>6} {a["extra_remainder_sm"]:>7} {a["assigned_sm"]:>8} {a["actual_pct"]:>7.1f}%'
            )
        print('-' * 60)
        print(
            f'合计：{res["total_chunks_requested"]}/{res["total_chunks_available"]} chunks，'
            f'{res["total_assigned_sm"]}/{total_sm} SM（未分配 {res["unallocated_sm"]} SM）'
        )

    elif args.cmd == 'active-pct':
        res = active_thread_pct_plan(total_sm, args.processes, strategy=args.strategy, weights=args.weights)
        print(f'CUDA_MPS_ACTIVE_THREAD_PERCENTAGE 规划（{gpu.name} {total_sm} SM，策略={res["strategy"]}）')
        for c in res['clients']:
            print(f'  客户端 {c["client"]}: CUDA_MPS_ACTIVE_THREAD_PERCENTAGE={c["active_thread_pct"]:5.1f}% -> 可见 ~{c["visible_sm"]} SM')
        print(f'比例总和：{res["sum_pct"]:.1f}%（{"允许重叠借用空闲 SM" if res["oversubscribed"] else "无超订"}）')

    elif args.cmd == 'utilization':
        res = estimate_throughput(args.processes, args.sm_frac, args.ai, gpu_name=args.gpu)
        print(f'MPS 解析 Roofline / 争用模型（{res["gpu"]}，峰值 {res["peak_tflops"]:g} TFLOPS，HBM {res["hbm_tbs"]:g} TB/s，脊点 {res["ridge_flop_per_byte"]:.0f} FLOP/B）')
        print(f'负载设定：{res["num_processes"]} 个并发客户端，单客户端占 SM {res["single_client_sm_frac"]*100:.0f}%，AI = {res["arithmetic_intensity"]:g} FLOP/B')
        print('-' * 76)
        print(f'时间片（无 MPS，单上下文轮流） : 整卡 {res["timeslice_total_tflops"]:7.1f} TFLOPS | 每进程 {res["timeslice_per_client_tflops"]:6.1f} TFLOPS')
        print(f'MPS（并发 SM {res["mps_agg_sm_frac"]*100:5.1f}%）         : 整卡 {res["mps_total_tflops"]:7.1f} TFLOPS | 每进程 {res["mps_per_client_tflops"]:6.1f} TFLOPS')
        print(f'MPS 相对时间片加速比           : {res["mps_speedup_vs_timeslice"]:.2f}x（整卡算力占比 {res["gpu_compute_util_pct"]:.1f}%）')
        print(f'当前瓶颈                       : {res["bottleneck"]}')


if __name__ == '__main__':
    main()
