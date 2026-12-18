#!/usr/bin/env python3
"""GPU-21 显存与通信账本：混合精度 Adam 模型状态、Megatron 激活显存与统一 TP/DP 通信量。

模型状态口径（Rajbhandari et al. 2020, ZeRO, arXiv 1910.02054）：
  - FP16/BF16 参数：2Ψ 字节
  - FP16/BF16 梯度：2Ψ 字节
  - FP32 优化器状态（参数副本 4Ψ + 动量 4Ψ + 方差 4Ψ）：12Ψ 字节
  - 合计模型状态：16Ψ 字节（例如 7.5B = 120 GB，8B = 128 GB）

  不同并行下的每卡模型状态（设分片后参数 Ψ_shard = Ψ / (TP × PP)，数据并行度 DP = N）：
  - 纯 DP：   16 × Ψ_shard
  - ZeRO-1：  (2 + 2 + 12/DP) × Ψ_shard
  - ZeRO-2：  (2 + 14/DP) × Ψ_shard
  - ZeRO-3：  (16/DP) × Ψ_shard

激活显存口径（Korthikanti et al. 2022, Megatron-LM, arXiv 2205.05198）：
  - 不重算（full）：每层 s·b·h·(34 + 5·a·s/h) 字节；开启 TP+SP 时除以 TP
  - 选择性重算（selective，重算注意力分数项 5·a·s/h）：每层 s·b·h·34 / TP（TP+SP）
    或 s·b·h·(10 + 24/TP)（无 SP）
  - 全量重算（full recompute）：每层 2·s·b·h（开启 SP 时除以 TP）

TP / DP 通信口径（Megatron-LM 4 AllReduces/layer，与 sim_parallel.py 共享）：
  - TP：每层前向 2 次 + 反向 2 次 AllReduce，张量为激活 (T_gbs/DP)·h·2 字节，
    每阶段 L/PP 层，乘以环系数 2(TP-1)/TP
  - DP：每步末梯度 AllReduce，每卡梯度 2Ψ/(TP·PP) 字节，乘以环系数 2(DP-1)/DP

使用：
  python3 sim_memory.py model --params 8 --hidden 4096 --layers 32 --seq 8192 --gpu h100-sxm
  python3 sim_memory.py parallel --params 8 --ngpus 64 --strategy dp --gpu h100-sxm
  python3 sim_memory.py parallel --params 8 --ngpus 64 --strategy zero3 --gpu h100-sxm
  python3 sim_memory.py comm --params 8 --ngpus 64 --layers 32 --hidden 4096 --tp 8 --pp 2 --dp 4
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))
from specs import get


def calc_model_state_bytes(params, dp_deg=1, tp_deg=1, pp_deg=1, strategy='dp'):
    """计算每卡模型状态字节数（ZeRO 论文混合精度 Adam 16 字节/参数口径）。

    Args:
        params: 总参数个数（例如 8e9）
        dp_deg: 数据并行度（ZeRO 分片组大小）
        tp_deg: 张量并行度
        pp_deg: 流水线并行度
        strategy: 'dp' | 'zero1' | 'zero2' | 'zero3'

    Returns:
        dict: param_bytes, grad_bytes, optim_bytes, total_bytes（均为每卡字节数）
    """
    shard = params / (tp_deg * pp_deg)
    param_full = shard * 2.0
    grad_full = shard * 2.0
    optim_full = shard * 12.0  # FP32 master (4B) + momentum (4B) + variance (4B)

    if strategy == 'dp':
        p_b, g_b, o_b = param_full, grad_full, optim_full
    elif strategy == 'zero1':
        p_b, g_b, o_b = param_full, grad_full, optim_full / dp_deg
    elif strategy == 'zero2':
        p_b, g_b, o_b = param_full, grad_full / dp_deg, optim_full / dp_deg
    elif strategy == 'zero3':
        p_b, g_b, o_b = param_full / dp_deg, grad_full / dp_deg, optim_full / dp_deg
    else:
        raise ValueError(f"未知策略 {strategy}，可选：dp, zero1, zero2, zero3")

    return {
        'param_bytes': p_b,
        'grad_bytes': g_b,
        'optim_bytes': o_b,
        'total_bytes': p_b + g_b + o_b,
    }


def calc_activation_bytes(
    seq_len,
    hidden_dim,
    num_layers,
    num_heads=None,
    microbatch=1,
    tp_deg=1,
    recompute='none',
    sequence_parallel=True,
):
    """计算一个微批在全部 L 层上的激活显存（Korthikanti et al. 2022, arXiv 2205.05198）。

    注：在 1F1B 流水线调度下，第 0 阶段同时在途最多 pp 个微批、每微批 L/pp 层，
    峰值激活量仍为 pp × (L/pp) = L 层的单微批激活，因此 PP 不降低第 0 阶段峰值激活。

    Args:
        seq_len: 序列长度 s
        hidden_dim: 隐层维度 h
        num_layers: 模型总层数 L
        num_heads: 注意力头数 a（默认 hidden_dim // 128）
        microbatch: 微批大小 b（默认 1）
        tp_deg: 张量并行度 t（默认 1）
        recompute: 'none'（不重算）| 'selective'（选择性重算注意力）| 'full'（全量重算）
        sequence_parallel: TP > 1 时是否开启序列并行（SP）

    Returns:
        每卡激活字节数（float）
    """
    if num_heads is None:
        num_heads = max(1, hidden_dim // 128)
    sbh = float(seq_len) * float(microbatch) * float(hidden_dim)
    attn_term = 5.0 * float(num_heads) * float(seq_len) / float(hidden_dim)
    t = max(1, int(tp_deg))

    if recompute == 'none':
        if sequence_parallel:
            per_layer = sbh * (34.0 + attn_term) / t
        else:
            per_layer = sbh * (10.0 + (24.0 + attn_term) / t)
    elif recompute == 'selective':
        if sequence_parallel:
            per_layer = sbh * 34.0 / t
        else:
            per_layer = sbh * (10.0 + 24.0 / t)
    elif recompute == 'full':
        per_layer = sbh * 2.0 / (t if sequence_parallel else 1.0)
    else:
        raise ValueError(f"未知重算模式 {recompute}，可选：none, selective, full")

    return per_layer * num_layers


def calc_tp_comm_bytes(gbs_tokens, hidden_dim, num_layers, tp_deg, pp_deg=1, dp_deg=1):
    """计算单卡每步 TP AllReduce 通信字节数（Megatron-LM 每层 4 次 AllReduce）。

    每次 AllReduce 张量 = (gbs_tokens / dp_deg) × hidden_dim × 2 字节（BF16/FP16）。
    每卡负责 num_layers / pp_deg 层，环系数 2(tp - 1) / tp。
    """
    if tp_deg <= 1:
        return 0.0
    act_bytes_per_layer = (float(gbs_tokens) / dp_deg) * hidden_dim * 2.0
    ring_factor = 2.0 * (tp_deg - 1) / tp_deg
    return 4.0 * (num_layers / float(pp_deg)) * act_bytes_per_layer * ring_factor


def calc_dp_comm_bytes(params, tp_deg=1, pp_deg=1, dp_deg=1):
    """计算单卡每步 DP 梯度环形 AllReduce 通信字节数。"""
    if dp_deg <= 1:
        return 0.0
    grad_bytes = 2.0 * params / (tp_deg * pp_deg)
    ring_factor = 2.0 * (dp_deg - 1) / dp_deg
    return grad_bytes * ring_factor


def model_memory(params_b, hidden_dim, num_layers, seq_len, gpu_name,
                 num_heads=None, microbatch=1, tp_deg=1, recompute='none'):
    """计算单卡的模型状态与激活显存需求。"""
    gpu = get(gpu_name)
    params = params_b * 1e9
    if num_heads is None:
        num_heads = max(1, hidden_dim // 128)

    state = calc_model_state_bytes(params, dp_deg=1, tp_deg=tp_deg, pp_deg=1, strategy='dp')
    act_none = calc_activation_bytes(
        seq_len, hidden_dim, num_layers, num_heads, microbatch, tp_deg, 'none', sequence_parallel=True
    )
    act_sel = calc_activation_bytes(
        seq_len, hidden_dim, num_layers, num_heads, microbatch, tp_deg, 'selective', sequence_parallel=True
    )
    act_full = calc_activation_bytes(
        seq_len, hidden_dim, num_layers, num_heads, microbatch, tp_deg, 'full', sequence_parallel=True
    )
    act_selected = {'none': act_none, 'selective': act_sel, 'full': act_full}[recompute]

    total_no_act = state['total_bytes']
    total_with_act = total_no_act + act_selected

    print(f"{'GPU':16} {gpu.name}")
    print(f"{'模型参数':16} {params_b:.2f}B (TP={tp_deg})")
    print(f"{'隐层 / 头 / 层':16} h={hidden_dim}, a={num_heads}, L={num_layers}")
    print(f"{'序列 / 微批':16} s={seq_len}, b={microbatch}")
    print(f"{'可用显存':16} {gpu.hbm_gb:.1f} GB")
    print()
    print(f"{'项':22} {'GB':>9} {'% HBM':>8}")
    print("-" * 41)
    print(f"{'参数 (BF16/FP16, 2B)':22} {state['param_bytes']/1e9:9.2f} {state['param_bytes']/gpu.hbm_gb/1e9*100:7.1f}%")
    print(f"{'梯度 (BF16/FP16, 2B)':22} {state['grad_bytes']/1e9:9.2f} {state['grad_bytes']/gpu.hbm_gb/1e9*100:7.1f}%")
    print(f"{'优化器状态 (FP32, 12B)':22} {state['optim_bytes']/1e9:9.2f} {state['optim_bytes']/gpu.hbm_gb/1e9*100:7.1f}%")
    print(f"{'模型状态合计 (16B/参数)':22} {total_no_act/1e9:9.2f} {total_no_act/gpu.hbm_gb/1e9*100:7.1f}%")
    print("-" * 41)
    print(f"{'激活（不重算）':22} {act_none/1e9:9.2f} {act_none/gpu.hbm_gb/1e9*100:7.1f}%")
    print(f"{'激活（选择性重算+SP）':22} {act_sel/1e9:9.2f} {act_sel/gpu.hbm_gb/1e9*100:7.1f}%")
    print(f"{'激活（全量重算+SP）':22} {act_full/1e9:9.2f} {act_full/gpu.hbm_gb/1e9*100:7.1f}%")
    print("-" * 41)
    print(f"{f'总计（含激活:{recompute}）':22} {total_with_act/1e9:9.2f} {total_with_act/gpu.hbm_gb/1e9*100:7.1f}%")
    print()
    print("说明：模型状态按 ZeRO 16 字节/参数（含 FP32 参数副本）；激活按 Korthikanti et al. sbh(34 + 5as/h)。")


def parallel_memory(params_b, num_gpus, strategy, gpu_name):
    """计算 DP / ZeRO-1/2/3 下每卡模型状态显存（16 字节/参数口径）。"""
    gpu = get(gpu_name)
    params = params_b * 1e9

    descs = {
        'dp': "纯数据并行，每卡完整模型状态（16B/参数）",
        'zero1': f"ZeRO-1（Pos），优化器状态分片到 {num_gpus} 卡",
        'zero2': f"ZeRO-2（Pos+g），梯度+优化器分片到 {num_gpus} 卡",
        'zero3': f"ZeRO-3（Pos+g+p），模型状态全部分片到 {num_gpus} 卡",
    }
    if strategy not in descs:
        print(f"未知策略 {strategy}，可选：{', '.join(descs.keys())}")
        return None

    dp_state = calc_model_state_bytes(params, dp_deg=num_gpus, strategy='dp')
    cur = calc_model_state_bytes(params, dp_deg=num_gpus, strategy=strategy)

    print(f"{'方案':14} {strategy.upper()}")
    print(f"{'GPU':14} {gpu.name}")
    print(f"{'总卡数 (DP)':14} {num_gpus}")
    print(f"{'模型大小':14} {params_b:.2f}B")
    print(f"{'可用显存':14} {gpu.hbm_gb:.1f} GB")
    print()
    print("每卡模型状态（混合精度 Adam，16 字节/参数）：")
    print(f"  参数 (BF16, 2B)   {cur['param_bytes']/1e9:7.2f} GB")
    print(f"  梯度 (BF16, 2B)   {cur['grad_bytes']/1e9:7.2f} GB")
    print(f"  优化器 (FP32, 12B){cur['optim_bytes']/1e9:7.2f} GB")
    print()
    print(f"  {descs[strategy]}")
    print(f"  每卡模型状态合计：{cur['total_bytes']/1e9:.2f} GB ({cur['total_bytes']/gpu.hbm_gb/1e9*100:.1f}% HBM)")
    if strategy != 'dp':
        ratio = dp_state['total_bytes'] / cur['total_bytes']
        print(f"  相比纯 DP 的节省：{ratio:.1f}×")
    print()
    return cur


def comm_volume(params_b, num_gpus, num_layers, tp_degree, pp_degree, dp_degree,
                hidden_dim=4096, gbs_tokens=8192, gpu_name='h100-sxm'):
    """计算每卡每步的 TP / DP AllReduce 通信量（与 sim_parallel.py 口径完全统一）。"""
    if tp_degree * pp_degree * dp_degree != num_gpus:
        raise ValueError(
            f"TP({tp_degree}) × PP({pp_degree}) × DP({dp_degree}) = "
            f"{tp_degree * pp_degree * dp_degree} != 总卡数 {num_gpus}"
        )

    gpu = get(gpu_name)
    params = params_b * 1e9
    tp_vol = calc_tp_comm_bytes(gbs_tokens, hidden_dim, num_layers, tp_degree, pp_degree, dp_degree)
    dp_vol = calc_dp_comm_bytes(params, tp_degree, pp_degree, dp_degree)

    nvlink_unidir_gbs = gpu.nvlink_gbs / 2.0
    rdma_gbs = 50.0
    tp_time_ms = tp_vol / (nvlink_unidir_gbs * 1e9) * 1000.0 if tp_vol > 0 else 0.0
    dp_time_ms = dp_vol / (rdma_gbs * 1e9) * 1000.0 if dp_vol > 0 else 0.0

    print(f"{'GPU':14} {gpu.name} (NVLink 单向 {nvlink_unidir_gbs:.0f} GB/s)")
    print(f"{'总卡数':14} {num_gpus} (TP={tp_degree}, PP={pp_degree}, DP={dp_degree})")
    print(f"{'模型':14} {params_b:.2f}B, L={num_layers}, h={hidden_dim}")
    print(f"{'全局 tokens':14} {int(gbs_tokens):,}")
    print()

    if tp_degree > 1:
        layers_per_stage = num_layers / float(pp_degree)
        per_layer_vol = tp_vol / layers_per_stage
        print("TP AllReduce（Megatron 每层 4 次，按激活张量）：")
        print(f"  每层通信（含环系数 {2*(tp_degree-1)/tp_degree:.3f}）：{per_layer_vol/1e9:.3f} GB")
        print(f"  每卡负责 {layers_per_stage:.0f} 层合计：{tp_vol/1e9:.3f} GB（NVLink 下限 {tp_time_ms:.2f} ms）")
        print()

    if pp_degree > 1:
        print("PP 流水线通信与气泡：")
        print(f"  阶段间点对点传递激活/梯度；气泡占比 (p-1)/m，建议微批数 m >= {4 * pp_degree}")
        print()

    if dp_degree > 1:
        print("DP 梯度 AllReduce（每步末，环形规约）：")
        print(f"  每卡通信量：{dp_vol/1e9:.3f} GB（50 GB/s RDMA 暴露下限 {dp_time_ms:.2f} ms）")
        print()

    return {
        'tp_bytes': tp_vol,
        'dp_bytes': dp_vol,
        'tp_time_ms': tp_time_ms,
        'dp_time_ms': dp_time_ms,
    }


def main():
    parser = argparse.ArgumentParser(description='GPU-21 显存与通信账本')
    subparsers = parser.add_subparsers(dest='cmd', help='子命令')

    p_model = subparsers.add_parser('model', help='计算模型状态与激活显存需求')
    p_model.add_argument('--params', type=float, default=8, help='模型参数（B）')
    p_model.add_argument('--hidden', type=int, default=4096, help='隐层维度 h')
    p_model.add_argument('--heads', type=int, default=None, help='注意力头数 a（默认 hidden//128）')
    p_model.add_argument('--layers', type=int, default=32, help='层数 L')
    p_model.add_argument('--seq', type=int, default=8192, help='序列长度 s')
    p_model.add_argument('--microbatch', type=int, default=1, help='微批大小 b')
    p_model.add_argument('--tp', type=int, default=1, help='张量并行度')
    p_model.add_argument('--recompute', default='none', choices=['none', 'selective', 'full'],
                         help='激活重算策略')
    p_model.add_argument('--gpu', default='h100-sxm', help='GPU 型号')

    p_parallel = subparsers.add_parser('parallel', help='计算 DP / ZeRO 方案每卡模型状态显存')
    p_parallel.add_argument('--params', type=float, default=8, help='模型参数（B）')
    p_parallel.add_argument('--ngpus', type=int, default=64, help='总 GPU 卡数')
    p_parallel.add_argument('--strategy', default='zero3', choices=['dp', 'zero1', 'zero2', 'zero3'])
    p_parallel.add_argument('--gpu', default='h100-sxm', help='GPU 型号')

    p_comm = subparsers.add_parser('comm', help='计算统一口径的 TP / DP AllReduce 通信量')
    p_comm.add_argument('--params', type=float, default=8)
    p_comm.add_argument('--ngpus', type=int, default=8)
    p_comm.add_argument('--layers', type=int, default=32)
    p_comm.add_argument('--hidden', type=int, default=4096)
    p_comm.add_argument('--gbs-tokens', type=int, default=8192, help='全局每步 token 数')
    p_comm.add_argument('--tp', type=int, default=8)
    p_comm.add_argument('--pp', type=int, default=1)
    p_comm.add_argument('--dp', type=int, default=1)
    p_comm.add_argument('--gpu', default='h100-sxm')

    args = parser.parse_args()

    if args.cmd == 'model':
        model_memory(args.params, args.hidden, args.layers, args.seq, args.gpu,
                     num_heads=args.heads, microbatch=args.microbatch,
                     tp_deg=args.tp, recompute=args.recompute)
    elif args.cmd == 'parallel':
        parallel_memory(args.params, args.ngpus, args.strategy, args.gpu)
    elif args.cmd == 'comm':
        comm_volume(args.params, args.ngpus, args.layers, args.tp, args.pp, args.dp,
                    hidden_dim=args.hidden, gbs_tokens=args.gbs_tokens, gpu_name=args.gpu)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
