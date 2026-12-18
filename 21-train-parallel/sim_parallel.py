#!/usr/bin/env python3
"""GPU-21 并行方案搜索：给定集群和模型，枚举 TP/PP/DP/ZeRO 组合，计算显存可行性、每步时间与 MFU。

统一物理模型（与 sim_memory.py 共享模型状态、激活显存和 TP/DP 通信函数）：

  令 T = 全局 batch 总 tokens 数，ngpus = tp·pp·dp，H = 隐层维，L = 层数，N = 总参数。

  1. 每步 FLOP = 6·N·T（前向 + 反向，不含优化器）

  2. 计算时间：
     - BF16：T_compute = 6·N·T / (ngpus·peak_bf16) / kernel_eff
     - FP8： 仅 GEMM 部分（占比 gemm_frac，默认 0.8）享受 FP8 峰值，非 GEMM 仍按 BF16 峰值，
             避免按峰值翻倍高估整步加速。

  3. PP 流水气泡（1F1B）：m = 微批数（默认 8·pp），bubble_time = (pp - 1)/m × T_compute

  4. TP AllReduce 通信（Megatron 每层 4 次，按激活张量）：
     调用 sim_memory.calc_tp_comm_bytes，带宽为机内 NVLink 单向带宽（nvlink_gbs / 2）
     若 TP 跨机（tp > gpus_per_node），改按机间 RDMA 带宽（50 GB/s）计入惩罚。

  5. DP AllReduce 通信（环形梯度规约）：
     调用 sim_memory.calc_dp_comm_bytes，按 RDMA 带宽（50 GB/s）× (1 - overlap)

  6. 显存可行性检查（同时计入 16 字节/参数模型状态 + Megatron 激活显存）：
     按 sim_memory.calc_model_state_bytes 与 calc_activation_bytes 计算每卡总显存，
     自动剔除总显存超过单卡预算（默认 85% HBM）的不可行组合。

使用：
  python3 sim_parallel.py search --params 8 --seq 8192 --layers 32 --hidden 4096 --ngpus 64 --tp-max 8 --pp-max 4
  python3 sim_parallel.py scheme --params 8 --seq 8192 --layers 32 --hidden 4096 --ngpus 64 --tp 8 --pp 2 --gpu h100-sxm
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))
from specs import get  # noqa: E402
from sim_memory import (  # noqa: E402
    calc_model_state_bytes,
    calc_activation_bytes,
    calc_tp_comm_bytes,
    calc_dp_comm_bytes,
)


def parse_gbs(s):
    """解析全局 batch token 数（支持 '4M'、'1B' 或纯数字）。"""
    if isinstance(s, (int, float)):
        val = float(s)
        return val * 1e9 if val < 1e4 else val
    s = str(s).upper().strip()
    if s.endswith('M'):
        return float(s[:-1]) * 1e6
    if s.endswith('B'):
        return float(s[:-1]) * 1e9
    return float(s)


def calc_mfu(
    params_b,
    gbs_tokens,
    seq_len,
    num_layers,
    tp_deg,
    pp_deg,
    dp_deg,
    gpu_name,
    kernel_eff=0.8,
    microbatches=None,
    overlap=0.5,
    hidden_dim=None,
    num_heads=None,
    microbatch_size=1,
    recompute='selective',
    sequence_parallel=True,
    dtype='bf16',
    gemm_frac=0.8,
    gpus_per_node=8,
):
    """估计一个并行方案的 MFU、时间分解与显存可行性（含模型状态与激活显存）。"""
    gpu = get(gpu_name)
    params = params_b * 1e9
    gbs_toks = parse_gbs(gbs_tokens)

    if hidden_dim is None:
        # 粗略推导（仅在未指定 --hidden 时）：N ≈ 12·L·H^2
        hidden_dim = int((params / (12.0 * num_layers)) ** 0.5)
    if num_heads is None:
        num_heads = max(1, hidden_dim // 128)

    ngpus = tp_deg * pp_deg * dp_deg

    # 1. 每步总 FLOP（前向 + 反向）
    flop_per_step = 6.0 * params * gbs_toks

    # 2. 计算时间（支持 BF16 与 FP8，FP8 仅加速 GEMM 占比部分）
    bf16_peak = gpu.bf16_tflops * 1e12
    if dtype == 'fp8' and gpu.fp8_tflops > 0:
        fp8_peak = gpu.fp8_tflops * 1e12
        # 有效等效峰值 = 1 / (gemm_frac / fp8_peak + (1 - gemm_frac) / bf16_peak)
        eff_hw_peak = 1.0 / (gemm_frac / fp8_peak + (1.0 - gemm_frac) / bf16_peak)
        mfu_ref_peak = fp8_peak
    else:
        eff_hw_peak = bf16_peak
        mfu_ref_peak = bf16_peak

    compute_time_us = (flop_per_step / ngpus) / eff_hw_peak / kernel_eff * 1e6

    # 3. PP 气泡（1F1B）
    if microbatches is None:
        microbatches = max(8 * pp_deg, 1)
    bubble_ratio = (pp_deg - 1) / float(microbatches) if pp_deg > 1 else 0.0
    bubble_time_us = bubble_ratio * compute_time_us

    # 4. TP AllReduce 通信（与 sim_memory.py 共用同一函数）
    tp_bytes = calc_tp_comm_bytes(gbs_toks, hidden_dim, num_layers, tp_deg, pp_deg, dp_deg)
    if tp_deg > 1:
        # 机内走 NVLink 单向带宽，跨机则受限于 RDMA 50 GB/s
        tp_bw_gbs = (gpu.nvlink_gbs / 2.0) if tp_deg <= gpus_per_node else 50.0
        tp_time_us = tp_bytes / (tp_bw_gbs * 1e9) * 1e6
    else:
        tp_time_us = 0.0

    # 5. DP 梯度 AllReduce 通信（与 sim_memory.py 共用同一函数）
    dp_bytes = calc_dp_comm_bytes(params, tp_deg, pp_deg, dp_deg)
    if dp_deg > 1:
        b_dp = 50e9  # 50 GB/s RDMA
        dp_time_us = dp_bytes / b_dp * 1e6
        dp_exposed_us = dp_time_us * (1.0 - overlap)
    else:
        dp_time_us = 0.0
        dp_exposed_us = 0.0

    # 6. 总时间与 MFU
    total_time_us = compute_time_us + bubble_time_us + tp_time_us + dp_exposed_us
    mfu = (flop_per_step / (ngpus * mfu_ref_peak * total_time_us * 1e-6)) * 100.0
    mfu_bf16 = (flop_per_step / (ngpus * bf16_peak * total_time_us * 1e-6)) * 100.0

    # 7. 显存可行性：模型状态（16B/参数）+ 激活显存（Korthikanti et al. 2022）
    model_state_gb = calc_model_state_bytes(params, dp_deg, tp_deg, pp_deg, 'dp')['total_bytes'] / 1e9
    zero1_gb = calc_model_state_bytes(params, dp_deg, tp_deg, pp_deg, 'zero1')['total_bytes'] / 1e9
    zero2_gb = calc_model_state_bytes(params, dp_deg, tp_deg, pp_deg, 'zero2')['total_bytes'] / 1e9
    zero3_gb = calc_model_state_bytes(params, dp_deg, tp_deg, pp_deg, 'zero3')['total_bytes'] / 1e9

    activation_gb = calc_activation_bytes(
        seq_len=seq_len,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        num_heads=num_heads,
        microbatch=microbatch_size,
        tp_deg=tp_deg,
        recompute=recompute,
        sequence_parallel=sequence_parallel,
    ) / 1e9

    # 预留 15% HBM 给 CUDA 上下文、NCCL 缓冲与分配器碎片
    budget_gb = gpu.hbm_gb * 0.85
    feasible_dp = (model_state_gb + activation_gb) <= budget_gb
    feasible_zero1 = (zero1_gb + activation_gb) <= budget_gb
    feasible_zero2 = (zero2_gb + activation_gb) <= budget_gb
    feasible_zero3 = (zero3_gb + activation_gb) <= budget_gb

    if feasible_dp:
        needs_strategy = "纯DP"
        min_total_mem_gb = model_state_gb + activation_gb
    elif feasible_zero1:
        needs_strategy = "ZeRO-1"
        min_total_mem_gb = zero1_gb + activation_gb
    elif feasible_zero2:
        needs_strategy = "ZeRO-2"
        min_total_mem_gb = zero2_gb + activation_gb
    elif feasible_zero3:
        needs_strategy = "ZeRO-3"
        min_total_mem_gb = zero3_gb + activation_gb
    else:
        needs_strategy = "放不下"
        min_total_mem_gb = zero3_gb + activation_gb

    return {
        'flop': flop_per_step,
        'compute_us': compute_time_us,
        'tp_bytes': tp_bytes,
        'tp_us': tp_time_us,
        'bubble_ratio': bubble_ratio,
        'bubble_time_us': bubble_time_us,
        'dp_bytes': dp_bytes,
        'dp_us': dp_time_us,
        'dp_exposed_us': dp_exposed_us,
        'total_us': total_time_us,
        'mfu': mfu,
        'mfu_bf16': mfu_bf16,
        'dtype': dtype,
        'hidden_dim': hidden_dim,
        'num_heads': num_heads,
        'model_state_gb': model_state_gb,
        'zero1_gb': zero1_gb,
        'zero2_gb': zero2_gb,
        'zero3_gb': zero3_gb,
        'activation_gb': activation_gb,
        'min_total_mem_gb': min_total_mem_gb,
        'budget_gb': budget_gb,
        'feasible_dp': feasible_dp,
        'feasible_zero1': feasible_zero1,
        'feasible_zero2': feasible_zero2,
        'feasible_zero3': feasible_zero3,
        'feasible': needs_strategy != "放不下",
        'needs_strategy': needs_strategy,
        'gpu_hbm_gb': gpu.hbm_gb,
    }


def scheme_detail(
    params_b, gbs_tokens, seq_len, num_layers, num_gpus, tp_deg, pp_deg, gpu_name,
    kernel_eff=0.8, microbatches=None, overlap=0.5, hidden_dim=None,
    num_heads=None, microbatch_size=1, recompute='selective', dtype='bf16', gemm_frac=0.8,
):
    """打印单个并行方案的详细时间账与显存可行性分析。"""
    if num_gpus % (tp_deg * pp_deg) != 0:
        print(f"错误：卡数 {num_gpus} 不能被 TP({tp_deg}) × PP({pp_deg}) = {tp_deg * pp_deg} 整除")
        return

    dp_deg = num_gpus // (tp_deg * pp_deg)
    gpu = get(gpu_name)
    gbs_toks = parse_gbs(gbs_tokens)

    result = calc_mfu(
        params_b, gbs_toks, seq_len, num_layers, tp_deg, pp_deg, dp_deg, gpu_name,
        kernel_eff=kernel_eff, microbatches=microbatches, overlap=overlap,
        hidden_dim=hidden_dim, num_heads=num_heads, microbatch_size=microbatch_size,
        recompute=recompute, dtype=dtype, gemm_frac=gemm_frac,
    )

    print(f"{'GPU':14} {gpu.name} ({dtype.upper()})")
    print(f"{'模型参数':14} {params_b:.1f}B (L={num_layers}, h={result['hidden_dim']}, a={result['num_heads']})")
    print(f"{'全局 tokens':14} {gbs_toks:.2e} (seq={seq_len}, microbatch={microbatch_size})")
    print(f"{'总卡数':14} {num_gpus} (TP={tp_deg}, PP={pp_deg}, DP={dp_deg})")
    print(f"{'激活重算':14} {recompute} (SP=True)")
    print(f"{'核心利用率':14} {kernel_eff:.1%}, 微批数={microbatches if microbatches else max(8 * pp_deg, 1)}, DP重叠={overlap:.1%}")
    print()
    print(f"{'每步 FLOP':14} {result['flop']:.2e}")
    print(f"{'计算时间':14} {result['compute_us']/1000:.2f} ms")
    print(f"{'TP 通信':14} {result['tp_us']/1000:.2f} ms ({result['tp_bytes']/1e9:.2f} GB/GPU)")
    print(f"{'PP 气泡':14} {result['bubble_time_us']/1000:.2f} ms ({result['bubble_ratio']:.1%})")
    print(f"{'DP 通信':14} {result['dp_us']/1000:.2f} ms (暴露 {result['dp_exposed_us']/1000:.2f} ms)")
    print(f"{'总时间 (est)':14} {result['total_us']/1000:.2f} ms")
    print(f"{'MFU':14} {result['mfu']:.1f}% ({dtype.upper()} 峰值口径)")
    print()
    print(f"显存分析（每卡，含激活 {result['activation_gb']:.2f} GB，85% 预算 = {result['budget_gb']:.1f} GB）：")
    for label, state_gb in [
        ('纯 DP  ', result['model_state_gb']),
        ('ZeRO-1 ', result['zero1_gb']),
        ('ZeRO-2 ', result['zero2_gb']),
        ('ZeRO-3 ', result['zero3_gb']),
    ]:
        tot = state_gb + result['activation_gb']
        ok = "OK" if tot <= result['budget_gb'] else "OOM"
        print(f"  {label}: 状态 {state_gb:6.2f} GB + 激活 {result['activation_gb']:6.2f} GB = {tot:6.2f} GB ({tot/result['gpu_hbm_gb']*100:5.1f}% HBM) [{ok}]")
    print(f"  推荐最低分片：{result['needs_strategy']}")
    print()


def search_schemes(
    params_b, gbs_tokens, seq_len, num_layers, num_gpus, tp_max, pp_max, gpu_name,
    kernel_eff=0.8, microbatches=None, overlap=0.5, hidden_dim=None,
    num_heads=None, microbatch_size=1, recompute='selective', dtype='bf16', gemm_frac=0.8,
):
    """枚举并行组合，剔除显存不足的方案（含激活显存），按 MFU 倒序输出可行方案。"""
    all_candidates = []

    for tp_deg in range(1, min(tp_max + 1, num_gpus + 1)):
        for pp_deg in range(1, min(pp_max + 1, num_gpus // tp_deg + 1)):
            if num_gpus % (tp_deg * pp_deg) != 0:
                continue
            dp_deg = num_gpus // (tp_deg * pp_deg)

            result = calc_mfu(
                params_b, gbs_tokens, seq_len, num_layers, tp_deg, pp_deg, dp_deg, gpu_name,
                kernel_eff=kernel_eff, microbatches=microbatches, overlap=overlap,
                hidden_dim=hidden_dim, num_heads=num_heads, microbatch_size=microbatch_size,
                recompute=recompute, dtype=dtype, gemm_frac=gemm_frac,
            )
            all_candidates.append({
                'tp': tp_deg,
                'pp': pp_deg,
                'dp': dp_deg,
                **result,
            })

    feasible = [c for c in all_candidates if c['feasible']]
    infeasible = [c for c in all_candidates if not c['feasible']]
    feasible.sort(key=lambda x: x['mfu'], reverse=True)

    shown = min(10, len(feasible))
    print(f"搜索条件：{params_b:.1f}B, seq={seq_len}, L={num_layers}, ngpus={num_gpus}, "
          f"recompute={recompute}, dtype={dtype.upper()}")
    print(f"{'TP':>3} {'PP':>3} {'DP':>3} {'MFU':>7} {'状态+激活':>10} {'激活':>7} {'策略':>8} {'计算':>9} {'暴露通信':>9} {'气泡%':>7}")
    print("-" * 82)
    for c in feasible[:shown]:
        print(
            f"{c['tp']:3d} {c['pp']:3d} {c['dp']:3d} "
            f"{c['mfu']:6.1f}% {c['min_total_mem_gb']:8.1f}GB "
            f"{c['activation_gb']:6.1f}G {c['needs_strategy']:>8} "
            f"{c['compute_us']/1000:7.1f}ms "
            f"{(c['tp_us'] + c['dp_exposed_us'])/1000:7.1f}ms {c['bubble_ratio']:7.1%}"
        )
    print()
    print(f"共 {len(feasible)} 个可行方案（枚举 {len(all_candidates)} 个，剔除 {len(infeasible)} 个显存不足；显示前 {shown} 个）。")
    if not feasible:
        print("提示：所有组合均超出单卡 85% 显存预算，可尝试 --recompute selective / full 或增大 TP/卡数。")
    return feasible, infeasible


def main():
    parser = argparse.ArgumentParser(description='GPU-21 并行方案搜索')
    subparsers = parser.add_subparsers(dest='cmd', help='子命令')

    def add_common_args(p):
        p.add_argument('--params', type=float, default=8, help='模型参数（十亿）')
        p.add_argument('--gbs-tokens', type=str, default='4M', help='全局 batch tokens（例 4M, 1B）')
        p.add_argument('--seq', type=int, default=8192, help='序列长度')
        p.add_argument('--layers', type=int, default=32, help='层数')
        p.add_argument('--hidden', type=int, default=None, help='隐层维（不填则按 N≈12LH^2 推导）')
        p.add_argument('--heads', type=int, default=None, help='注意力头数（默认 hidden//128）')
        p.add_argument('--microbatch-size', type=int, default=1, help='微批大小 b（用于激活显存）')
        p.add_argument('--recompute', default='selective', choices=['none', 'selective', 'full'],
                       help='激活重算模式（默认 selective）')
        p.add_argument('--dtype', default='bf16', choices=['bf16', 'fp8'], help='计算精度（默认 bf16）')
        p.add_argument('--gemm-frac', type=float, default=0.8, help='FP8 可加速的 GEMM 时间占比')
        p.add_argument('--ngpus', type=int, default=64, help='总 GPU 数')
        p.add_argument('--gpu', default='h100-sxm', help='GPU 规格')
        p.add_argument('--kernel-eff', type=float, default=0.8, help='核心利用率')
        p.add_argument('--microbatches', type=int, default=None, help='微批数 m（默认 8*pp）')
        p.add_argument('--overlap', type=float, default=0.5, help='DP all-reduce 重叠比例')

    p_scheme = subparsers.add_parser('scheme', help='分析单个方案')
    add_common_args(p_scheme)
    p_scheme.add_argument('--tp', type=int, default=8, help='张量并行度')
    p_scheme.add_argument('--pp', type=int, default=2, help='流水线并行度')

    p_search = subparsers.add_parser('search', help='搜索可行并行方案')
    add_common_args(p_search)
    p_search.add_argument('--tp-max', type=int, default=8, help='张量并行最大度')
    p_search.add_argument('--pp-max', type=int, default=4, help='流水线并行最大度')

    args = parser.parse_args()

    if args.cmd == 'scheme':
        gbs = parse_gbs(args.gbs_tokens)
        scheme_detail(
            args.params, gbs, args.seq, args.layers, args.ngpus, args.tp, args.pp, args.gpu,
            kernel_eff=args.kernel_eff, microbatches=args.microbatches, overlap=args.overlap,
            hidden_dim=args.hidden, num_heads=args.heads, microbatch_size=args.microbatch_size,
            recompute=args.recompute, dtype=args.dtype, gemm_frac=args.gemm_frac,
        )
    elif args.cmd == 'search':
        gbs = parse_gbs(args.gbs_tokens)
        search_schemes(
            args.params, gbs, args.seq, args.layers, args.ngpus, args.tp_max, args.pp_max, args.gpu,
            kernel_eff=args.kernel_eff, microbatches=args.microbatches, overlap=args.overlap,
            hidden_dim=args.hidden, num_heads=args.heads, microbatch_size=args.microbatch_size,
            recompute=args.recompute, dtype=args.dtype, gemm_frac=args.gemm_frac,
        )
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
