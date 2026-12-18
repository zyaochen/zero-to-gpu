"""Decode 阶段延迟与吞吐分析（CPU 模拟，强制 HBM 容量检查）。对应 GPU-23 第 4 章。

核心公式：
  - 每步 Decode 时间 (TPOT) = (weight/tp + batch * kv_per_req/effective_kv_tp) / HBM_BW + TP_allreduce
  - Token 吞吐 (tok/s) = batch_size / (TPOT_sec)
  - 严格执行 HBM 容量检查：超出单卡可用显存的 batch 一律标为 OOM 或报错拒绝。

子命令：
  latency   扫 batch 和 seq_len，给出每步延迟、吞吐与 HBM 容量状态
  compare   对比不同模型的 TPOT（标记 OOM 组合）
  roofline  给出 decode 的 Roofline 分析与 HBM 容量检查
  scaling   扫 batch（正确应用 --tp），观察吞吐饱和点与 OOM 边界
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))
from specs import GPUS, get  # noqa: E402
from sim_kv import (  # noqa: E402
    compute_weight_bytes,
    kv_bytes_per_request_per_gpu,
    check_hbm_capacity,
    MODEL_CONFIGS,
)


def tp_allreduce_cost_us(batch_size, hidden_size, tp, num_layers=80, nvlink_unidir_gbs=450.0):
    """Tensor Parallel AllReduce 通信成本（微秒）：每层 2 次（Attention + FFN）× num_layers 层。"""
    if tp <= 1:
        return 0.0

    msg_bytes = batch_size * hidden_size * 2  # BF16
    allreduce_latency_us = 8.0
    num_allreduces = 2 * num_layers
    ring_factor = 2.0 * (tp - 1) / tp
    msg_time_us = num_allreduces * ring_factor * msg_bytes / (nvlink_unidir_gbs * 1e9) * 1e6
    latency_time_us = num_allreduces * allreduce_latency_us
    return msg_time_us + latency_time_us


def decode_time_per_token_us(config, batch_size, seq_len, hbm_tbs, tp=1, hbm_gb=None, enforce_hbm=False):
    """Decode 每个 token 的生成时间（微秒），可选强制校验 HBM 容量。"""
    if enforce_hbm:
        if hbm_gb is None:
            raise ValueError("enforce_hbm=True 时必须传入 hbm_gb")
        cap = check_hbm_capacity(config, batch_size, seq_len, hbm_gb, tp=tp)
        if not cap['fits']:
            raise ValueError(
                f"OOM: batch={batch_size}, seq_len={seq_len}, TP={tp} 需每卡 "
                f"{cap['total_used_gb']:.2f} GB > {hbm_gb:.1f} GB (最大并发 {cap['max_batch']})"
            )

    weight_per_gpu = compute_weight_bytes(config) / float(tp)
    kv_bytes_per_gpu = batch_size * kv_bytes_per_request_per_gpu(config, seq_len, tp)
    total_bytes = weight_per_gpu + kv_bytes_per_gpu

    bw_latency_us = total_bytes / (hbm_tbs * 1e12) * 1e6
    comm_latency_us = tp_allreduce_cost_us(batch_size, config['hidden_size'], tp, config['num_layers'])
    return bw_latency_us + comm_latency_us


def tokens_per_second(batch_size, latency_us):
    """根据每步延迟计算实例总吞吐（tokens/s）。"""
    return batch_size / (latency_us / 1e6)


def tpot_ms(latency_us):
    """TPOT：Time Per Output Token（毫秒）。"""
    return latency_us / 1000.0


def cmd_latency(args):
    """扫 batch 和 seq_len，强制检查 HBM 容量，给出延迟与吞吐。"""
    gpu = get(args.gpu)
    if args.model not in MODEL_CONFIGS:
        print(f"未知模型 {args.model}")
        return

    config = MODEL_CONFIGS[args.model]
    tp = args.tp

    print(f"\n{'=' * 96}")
    print(f"Decode 阶段延迟与吞吐分析：{args.model} on {args.gpu} (TP={tp}, HBM={gpu.hbm_gb} GB)")
    print(f"{'=' * 96}")

    for seq_len in [2048, 4096, 8192, 16384]:
        cap_ref = check_hbm_capacity(config, 1, seq_len, gpu.hbm_gb, tp=tp)
        print(f"\n--- seq_len = {seq_len} (单卡最大并发 = {cap_ref['max_batch']}) ---")
        print(f"{'batch':>8} {'TPOT (ms)':>13} {'吞吐 (tok/s)':>14} {'每卡显存(GB)':>14} {'容量状态':>16}")
        print(f"{'-' * 70}")

        for batch in [1, 4, 16, 64, 88, 256]:
            cap = check_hbm_capacity(config, batch, seq_len, gpu.hbm_gb, tp=tp)
            if not cap['fits']:
                oom_lbl = f"OOM(max={cap['max_batch']})"
                print(f"{batch:>8} {'OOM':>13} {'OOM':>14} {cap['total_used_gb']:>14.2f} {oom_lbl:>16}")
                continue
            latency_us = decode_time_per_token_us(config, batch, seq_len, gpu.hbm_tbs, tp=tp)
            tps = tokens_per_second(batch, latency_us)
            tpot = tpot_ms(latency_us)
            print(f"{batch:>8} {tpot:>13.3f} {tps:>14.1f} {cap['total_used_gb']:>14.2f} {'OK':>16}")


def cmd_compare(args):
    """对比不同模型的 TPOT 与 HBM 可行性。"""
    gpu = get(args.gpu)
    batch = args.batch
    seq_len = args.seq_len

    print(f"\n{'=' * 95}")
    print(f"模型对比：TPOT 与容量检查 (batch={batch}, seq_len={seq_len}, {gpu.name})")
    print(f"{'=' * 95}")
    print(f"{'模型':20} {'TP':>4} {'TPOT (ms)':>13} {'吞吐 (tok/s)':>14} {'每卡显存(GB)':>14} {'容量状态':>16}")
    print(f"{'-' * 85}")

    model_tp_configs = [
        ('llama-8b-bf16', 1),
        ('llama-70b-bf16', 8),
        ('qwen-14b-bf16', 1),
    ]

    for model_name, tp in model_tp_configs:
        if model_name not in MODEL_CONFIGS:
            continue
        config = MODEL_CONFIGS[model_name]
        cap = check_hbm_capacity(config, batch, seq_len, gpu.hbm_gb, tp=tp)
        if not cap['fits']:
            oom_lbl = f"OOM(max={cap['max_batch']})"
            print(f"{model_name:20} {tp:>4} {'OOM':>13} {'OOM':>14} {cap['total_used_gb']:>14.2f} {oom_lbl:>16}")
            continue
        latency_us = decode_time_per_token_us(config, batch, seq_len, gpu.hbm_tbs, tp=tp)
        tpot = tpot_ms(latency_us)
        tps = tokens_per_second(batch, latency_us)
        print(f"{model_name:20} {tp:>4} {tpot:>13.3f} {tps:>14.1f} {cap['total_used_gb']:>14.2f} {'OK':>16}")


def cmd_roofline(args):
    """给出 decode 的 Roofline 分析，强制检查单卡 HBM 容量。"""
    gpu = get(args.gpu)
    if args.model not in MODEL_CONFIGS:
        print(f"未知模型 {args.model}")
        return

    config = MODEL_CONFIGS[args.model]
    batch = args.batch
    seq_len = args.seq_len
    tp = args.tp

    cap = check_hbm_capacity(config, batch, seq_len, gpu.hbm_gb, tp=tp)
    weight = compute_weight_bytes(config) / float(tp)
    kv_bytes = batch * kv_bytes_per_request_per_gpu(config, seq_len, tp)
    num_layers = config['num_layers']

    # 每个 token：线性层 2*N FLOP；注意力 QK^T 与 PV 每层 4*seq_len*hidden FLOP
    flops_per_gpu = batch * (config['params_b'] * 1e9 * 2.0 + 4.0 * num_layers * seq_len * config['hidden_size']) / float(tp)
    intensity = flops_per_gpu / (weight + kv_bytes)
    hw_peak_us = (weight + kv_bytes) / (gpu.hbm_tbs * 1e12) * 1e6
    ridge_point = gpu.ridge('bf16')

    print(f"\n{'=' * 80}")
    print(f"Decode Roofline（{args.model}, batch={batch}, seq_len={seq_len}, TP={tp}）")
    print(f"{'=' * 80}")
    print(f"{'权重（每卡）':30} {weight / 1e9:>10.2f} GB")
    print(f"{'KV cache（每卡）':30} {kv_bytes / 1e9:>10.2f} GB")
    print(f"{'显存总需求（含激活估）':30} {cap['total_used_gb']:>10.2f} GB / {gpu.hbm_gb:.1f} GB")
    print(f"{'单卡最大并发上限':30} {cap['max_batch']:>10} 请求")
    if not cap['fits']:
        print(f"\n[OOM 警告] batch={batch} 超出单卡 HBM 容量上限 (max_batch={cap['max_batch']})！以下仅为理论带宽估算。")
    print(f"{'算术强度':30} {intensity:>10.2f} FLOP/B")
    print(f"{'Roofline 拐点':30} {ridge_point:>10.2f} FLOP/B")
    print(f"{'HBM 带宽下限（每步）':30} {hw_peak_us / 1000:>10.2f} ms")

    if intensity < ridge_point:
        print(f"\n>>> 该配置处于带宽约束（算术强度 {intensity:.2f} < 拐点 {ridge_point:.2f}）")
    else:
        print(f"\n>>> 该配置处于算力约束（算术强度 {intensity:.2f} >= 拐点 {ridge_point:.2f}）")


def cmd_scaling(args):
    """扫 batch（正确应用 TP 并做 HBM 容量校验），观察吞吐饱和与 OOM 边界。"""
    gpu = get(args.gpu)
    if args.model not in MODEL_CONFIGS:
        print(f"未知模型 {args.model}")
        return

    config = MODEL_CONFIGS[args.model]
    seq_len = args.seq_len
    tp = args.tp
    cap_ref = check_hbm_capacity(config, 1, seq_len, gpu.hbm_gb, tp=tp)

    print(f"\n{'=' * 92}")
    print(f"Decode 吞吐扫描：{args.model} on {args.gpu} (seq_len={seq_len}, TP={tp}, 最大并发={cap_ref['max_batch']})")
    print(f"{'=' * 92}")
    print(f"{'batch':>8} {'TPOT (ms)':>13} {'吞吐 (tok/s)':>14} {'每卡显存(GB)':>14} {'KV占可用%':>11} {'容量状态':>15}")
    print(f"{'-' * 80}")

    for batch in [1, 2, 4, 8, 16, 32, 64, 88, 128, 256]:
        cap = check_hbm_capacity(config, batch, seq_len, gpu.hbm_gb, tp=tp)
        kv_pct = (cap['kv_used_gb'] / cap['avail_kv_gb'] * 100.0) if cap['avail_kv_gb'] > 0 else float('inf')
        if not cap['fits']:
            oom_lbl = f"OOM(max={cap['max_batch']})"
            print(f"{batch:>8} {'OOM':>13} {'OOM':>14} {cap['total_used_gb']:>14.2f} {kv_pct:>10.1f}% {oom_lbl:>15}")
            continue
        latency_us = decode_time_per_token_us(config, batch, seq_len, gpu.hbm_tbs, tp=tp)
        tps = tokens_per_second(batch, latency_us)
        tpot = tpot_ms(latency_us)
        print(f"{batch:>8} {tpot:>13.3f} {tps:>14.1f} {cap['total_used_gb']:>14.2f} {kv_pct:>10.1f}% {'OK':>15}")


def decode_time_per_request_ms(config, batch_size, seq_len, output_tokens, hbm_tbs, tp=1):
    """一个请求解码 output_tokens 的耗时（毫秒）。"""
    return decode_time_per_token_us(config, batch_size, seq_len, hbm_tbs, tp=tp) * output_tokens / 1000.0


def main():
    parser = argparse.ArgumentParser(
        description='Decode 阶段延迟与吞吐分析（含 HBM 容量校验）',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest='cmd', help='子命令')

    p_latency = subparsers.add_parser('latency', help='扫 batch 和 seq_len')
    p_latency.add_argument('--model', default='llama-70b-bf16', help='模型名')
    p_latency.add_argument('--gpu', default='h100-sxm', help='GPU 型号')
    p_latency.add_argument('--tp', type=int, default=8, help='Tensor Parallel 度数')
    p_latency.set_defaults(func=cmd_latency)

    p_compare = subparsers.add_parser('compare', help='对比不同模型 TPOT')
    p_compare.add_argument('--gpu', default='h100-sxm', help='GPU 型号')
    p_compare.add_argument('--batch', type=int, default=64, help='batch size')
    p_compare.add_argument('--seq-len', type=int, default=16384, help='序列长度')
    p_compare.set_defaults(func=cmd_compare)

    p_roofline = subparsers.add_parser('roofline', help='Decode Roofline 分析')
    p_roofline.add_argument('--model', default='llama-70b-bf16', help='模型名')
    p_roofline.add_argument('--gpu', default='h100-sxm', help='GPU 型号')
    p_roofline.add_argument('--batch', type=int, default=64, help='batch size')
    p_roofline.add_argument('--seq-len', type=int, default=16384, help='序列长度')
    p_roofline.add_argument('--tp', type=int, default=8, help='Tensor Parallel 度数')
    p_roofline.set_defaults(func=cmd_roofline)

    p_scaling = subparsers.add_parser('scaling', help='扫 batch 看吞吐与容量边界')
    p_scaling.add_argument('--model', default='llama-70b-bf16', help='模型名')
    p_scaling.add_argument('--gpu', default='h100-sxm', help='GPU 型号')
    p_scaling.add_argument('--seq-len', type=int, default=16384, help='序列长度')
    p_scaling.add_argument('--tp', type=int, default=8, help='Tensor Parallel 度数')
    p_scaling.set_defaults(func=cmd_scaling)

    args = parser.parse_args()
    if args.cmd is None:
        parser.print_help()
        return

    args.func(args)


if __name__ == '__main__':
    main()
