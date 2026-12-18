"""KV cache 显存账本与并发估算（CPU）。对应 GPU-23 第 2 至 3 章。

核心公式：
  - 每个 token 的 KV 字节数（整模型）= 2 * num_layers * num_kv_heads * head_dim * dtype_bytes
    其中 head_dim = hidden_size // num_heads（按 Q 头数除）
  - 张量并行（TP）下每卡 KV 字节 = total_kv / min(tp, num_kv_heads)
    （当 tp <= num_kv_heads 时 KV 按头均分；tp > num_kv_heads 时 KV 头需在卡间复制）
  - 最大并发（单卡）= floor((HBM - weight/tp - act/tp) / (KV_per_req / effective_kv_tp))

子命令：
  config    解析模型配置，给出整模型与每卡 KV 字节/token/请求
  capacity  给定显存和 TP，估算最大并发（正确除以 TP 度数）
  compare   对比 MHA（含层数 L）、GQA、MLA 与 INT4 的 KV 压缩效果
  scaling   扫 batch，按 TP 与 HBM 容量检查观察延迟、吞吐与 OOM 边界
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))
from specs import GPUS, get  # noqa: E402


MODEL_CONFIGS = {
    # Llama 3.1 8B (HF config.json): 8.03B, 32 layers, h=4096, Q=32, KV=8 (GQA 4x), BF16
    'llama-8b-bf16': {
        'params_b': 8.03,
        'num_layers': 32,
        'hidden_size': 4096,
        'num_heads': 32,
        'num_kv_heads': 8,
        'vocab': 128256,
        'dtype_bytes': 2,
    },
    'llama-7b-bf16': {
        'params_b': 8.03,
        'num_layers': 32,
        'hidden_size': 4096,
        'num_heads': 32,
        'num_kv_heads': 8,
        'vocab': 128256,
        'dtype_bytes': 2,
    },
    # Llama 3.1 70B (HF config.json): 70.6B, 80 layers, h=8192, Q=64, KV=8 (GQA 8x), BF16
    'llama-70b-bf16': {
        'params_b': 70.6,
        'num_layers': 80,
        'hidden_size': 8192,
        'num_heads': 64,
        'num_kv_heads': 8,
        'vocab': 128256,
        'dtype_bytes': 2,
    },
    # Qwen2.5 14B (HF config.json): 14.7B, 48 layers, h=5120, Q=40, KV=8, BF16
    'qwen-14b-bf16': {
        'params_b': 14.7,
        'num_layers': 48,
        'hidden_size': 5120,
        'num_heads': 40,
        'num_kv_heads': 8,
        'vocab': 152064,
        'dtype_bytes': 2,
    },
    # OPT-13B FP16 (vLLM paper, Kwon et al. SOSP 2023):
    # 40 layers, h=5120, Q=KV=40 (MHA), FP16 -> 2 * 40 * 5120 * 2 = 819,200 B/token (~800 KiB)
    'opt-13b-fp16': {
        'params_b': 13.0,
        'num_layers': 40,
        'hidden_size': 5120,
        'num_heads': 40,
        'num_kv_heads': 40,
        'vocab': 50272,
        'dtype_bytes': 2,
    },
    'opt-13b-fp32': {
        'params_b': 13.0,
        'num_layers': 40,
        'hidden_size': 5120,
        'num_heads': 40,
        'num_kv_heads': 40,
        'vocab': 50272,
        'dtype_bytes': 4,
    },
    # DeepSeek-V3 (arXiv 2412.19437): 671B total / 37B active, 61 layers, h=7168, 128 heads, MLA
    'deepseek-v3-bf16': {
        'params_b': 671.0,
        'num_layers': 61,
        'hidden_size': 7168,
        'num_heads': 128,
        'num_kv_heads': 128,
        'kv_lora_rank': 512,
        'qk_rope_head_dim': 64,
        'vocab': 129280,
        'dtype_bytes': 2,
        'note': 'MLA: 每层每 token 仅存 kv_lora_rank(512) + qk_rope_head_dim(64) = 576 元素',
    },
}


def compute_weight_bytes(model_name_or_config, config=None):
    """计算模型权重总字节数（参数量 × dtype_bytes）。"""
    cfg = config if config is not None else model_name_or_config
    return int(round(cfg['params_b'] * 1e9 * cfg['dtype_bytes']))


def effective_kv_tp(config, tp=1):
    """有效 KV 切分度数：若 TP > num_kv_heads，则 KV 头需复制，每卡至少存 1 个 KV 头。"""
    tp = max(1, int(tp))
    return min(tp, config['num_kv_heads'])


def kv_bytes_per_token(config):
    """整个模型单个 token 的 KV cache 字节数。

    公式：2 (K + V) * num_layers * num_kv_heads * head_dim * dtype_bytes
    例：Llama 3 70B (BF16)：2 * 80 * 8 * 128 * 2 = 327,680 B/token (320 KiB)
    例：OPT-13B (FP16)：    2 * 40 * 40 * 128 * 2 = 819,200 B/token (800 KiB)
    """
    head_dim = config['hidden_size'] // config['num_heads']
    return 2 * config['num_layers'] * config['num_kv_heads'] * head_dim * config['dtype_bytes']


def kv_bytes_per_token_per_gpu(config, tp=1):
    """张量并行 TP 下单卡每个 token 的 KV cache 字节数。"""
    return kv_bytes_per_token(config) / float(effective_kv_tp(config, tp))


def kv_bytes_per_request(config, seq_len):
    """整个模型单个请求的 KV cache 字节数。"""
    return seq_len * kv_bytes_per_token(config)


def kv_bytes_per_request_per_gpu(config, seq_len, tp=1):
    """张量并行 TP 下单卡单个请求的 KV cache 字节数。"""
    return seq_len * kv_bytes_per_token_per_gpu(config, tp)


def mha_kv_bytes_per_request(config, seq_len):
    """等价 MHA 基准（num_kv_heads == num_heads，乘全部 num_layers 层）单请求 KV 字节数。"""
    head_dim = config['hidden_size'] // config['num_heads']
    return 2 * config['num_layers'] * config['num_heads'] * head_dim * config['dtype_bytes'] * seq_len


def check_hbm_capacity(config, batch_size, seq_len, hbm_gb, tp=1, act_ratio=0.15):
    """检查给定 (batch_size, seq_len, tp) 是否装得下单卡 HBM。

    每卡已用 = weight/tp + act_ratio*(weight/tp) + batch_size * kv_per_req_per_gpu。
    返回字典：fits, weight_per_gpu_gb, act_per_gpu_gb, avail_kv_gb, kv_used_gb, total_used_gb, max_batch。
    """
    hbm_bytes = hbm_gb * 1e9
    weight_per_gpu = compute_weight_bytes(config) / float(tp)
    act_per_gpu = weight_per_gpu * act_ratio
    avail_kv = hbm_bytes - weight_per_gpu - act_per_gpu

    kv_per_req_gpu = kv_bytes_per_request_per_gpu(config, seq_len, tp)
    kv_used = batch_size * kv_per_req_gpu
    total_used = weight_per_gpu + act_per_gpu + kv_used

    if avail_kv <= 0 or kv_per_req_gpu <= 0:
        max_batch = 0
        fits = False
    else:
        max_batch = int(avail_kv // kv_per_req_gpu)
        fits = batch_size <= max_batch

    return {
        'fits': fits,
        'weight_per_gpu_gb': weight_per_gpu / 1e9,
        'act_per_gpu_gb': act_per_gpu / 1e9,
        'avail_kv_gb': max(0.0, avail_kv) / 1e9,
        'kv_used_gb': kv_used / 1e9,
        'total_used_gb': total_used / 1e9,
        'max_batch': max_batch,
    }


def max_concurrent_requests(hbm_gb, batch_size, config, seq_len, tp=1, act_ratio=0.15):
    """给定单卡 HBM、TP 度数与序列长度，返回 (最大并发请求数, 单卡可用 KV 字节数)。"""
    cap = check_hbm_capacity(config, batch_size, seq_len, hbm_gb, tp=tp, act_ratio=act_ratio)
    avail_bytes = (hbm_gb - cap['weight_per_gpu_gb'] - cap['act_per_gpu_gb']) * 1e9
    return cap['max_batch'], avail_bytes


def decode_latency_us(config, batch_size, seq_len, hbm_bw_tbs, tp=1):
    """Decode 单步 HBM 带宽下限延迟（微秒）：(weight/tp + batch * kv_per_req/tp) / HBM_BW。"""
    weight_per_gpu = compute_weight_bytes(config) / float(tp)
    kv_per_gpu = batch_size * kv_bytes_per_request_per_gpu(config, seq_len, tp)
    total_bytes = weight_per_gpu + kv_per_gpu
    return total_bytes / (hbm_bw_tbs * 1e12) * 1e6


def print_config_summary(name, config, tp=1):
    """打印模型配置摘要。"""
    weight = compute_weight_bytes(config)
    weight_per_gpu = weight / float(tp)
    kv_per_token = kv_bytes_per_token(config)
    kv_per_token_gpu = kv_bytes_per_token_per_gpu(config, tp)

    print(f"\n{'=' * 70}")
    print(f"模型: {name} (TP={tp})")
    print(f"{'=' * 70}")
    print(f"{'参数量':20} {config['params_b']:>8.2f} B")
    print(f"{'层数 / 隐层维度':20} {config['num_layers']:>4} / {config['hidden_size']}")
    print(f"{'Query / KV heads':20} {config['num_heads']:>4} / {config['num_kv_heads']} (GQA {config['num_heads']/config['num_kv_heads']:.1f}x)")
    print(f"{'权重总计':20} {weight / 1e9:>8.2f} GB")
    print(f"{'权重 / GPU':20} {weight_per_gpu / 1e9:>8.2f} GB")
    print(f"{'KV / token (整模型)':20} {kv_per_token:>8} bytes ({kv_per_token / 1024:.1f} KiB)")
    print(f"{'KV / token / GPU':20} {kv_per_token_gpu:>8.0f} bytes ({kv_per_token_gpu / 1024:.1f} KiB)")


def cmd_config(args):
    """打印模型配置和 KV 账本。"""
    if args.model not in MODEL_CONFIGS:
        print(f"未知模型 {args.model}，可选：{', '.join(MODEL_CONFIGS)}")
        return

    config = MODEL_CONFIGS[args.model]
    tp = args.tp
    print_config_summary(args.model, config, tp=tp)

    print(f"\n{'=' * 70}")
    print(f"KV Cache 按上下文长度的占用（整模型 vs 单卡 TP={tp}）:")
    print(f"{'=' * 70}")
    print(f"{'seq_len':>10} {'整模型 (MB)':>14} {'每卡 (MB)':>14} {'1K请求整模型(GB)':>18}")
    print(f"{'-' * 60}")

    for seq_len in [2048, 4096, 8192, 16384, 32768]:
        kv_req = kv_bytes_per_request(config, seq_len)
        kv_req_gpu = kv_bytes_per_request_per_gpu(config, seq_len, tp)
        kv_1k = kv_req * 1000 / 1e9
        print(f"{seq_len:>10} {kv_req / 1e6:>14.1f} {kv_req_gpu / 1e6:>14.1f} {kv_1k:>18.1f}")


def cmd_capacity(args):
    """估算给定单卡显存和 TP 下的最大并发请求数（KV 正确除以 TP）。"""
    gpu = get(args.gpu)
    if args.model not in MODEL_CONFIGS:
        print(f"未知模型 {args.model}")
        return

    config = MODEL_CONFIGS[args.model]
    tp = args.tp
    print_config_summary(args.model, config, tp=tp)

    cap0 = check_hbm_capacity(config, 1, 2048, gpu.hbm_gb, tp=tp)
    used_per_gpu = cap0['weight_per_gpu_gb'] + cap0['act_per_gpu_gb']
    available_per_gpu = gpu.hbm_gb - used_per_gpu

    print(f"\n{'=' * 70}")
    print(f"可用显存分析（单 GPU，TP={tp}，有效 KV 切分={effective_kv_tp(config, tp)}）")
    print(f"{'=' * 70}")
    print(f"{'总 HBM':20} {gpu.hbm_gb:>8.2f} GB")
    print(f"{'权重 (per GPU)':20} {cap0['weight_per_gpu_gb']:>8.2f} GB")
    print(f"{'激活值 (估 15%)':20} {cap0['act_per_gpu_gb']:>8.2f} GB")
    print(f"{'已用 (权重+激活)':20} {used_per_gpu:>8.2f} GB")
    print(f"{'可用 (KV缓存)':20} {available_per_gpu:>8.2f} GB")

    if available_per_gpu <= 0:
        print("\n警告：权重和激活已超出单卡 HBM，需增大 TP。")
        return

    print(f"\n{'=' * 70}")
    print(f"最大并发（TP={tp}，目标 batch={args.batch}）:")
    print(f"{'=' * 70}")
    print(f"{'seq_len':>10} {'KV/req/GPU(MB)':>16} {'最大并发':>10} {'每卡KV用量(GB)':>15} {'batch可行?':>12}")
    print(f"{'-' * 68}")

    for seq_len in [2048, 4096, 8192, 16384]:
        kv_req_gpu = kv_bytes_per_request_per_gpu(config, seq_len, tp)
        cap = check_hbm_capacity(config, args.batch, seq_len, gpu.hbm_gb, tp=tp)
        max_req = cap['max_batch']
        kv_used_max = max_req * kv_req_gpu / 1e9
        status = "OK" if cap['fits'] else f"OOM(>{max_req})"
        print(f"{seq_len:>10} {kv_req_gpu / 1e6:>16.1f} {max_req:>10} {kv_used_max:>15.2f} {status:>12}")


def cmd_compare(args):
    """对比不同 KV 压缩方法（MHA 含全部层数 L vs GQA vs MLA vs INT4）。"""
    if args.model not in MODEL_CONFIGS:
        print(f"未知模型 {args.model}")
        return

    config = MODEL_CONFIGS[args.model]
    base_kv = kv_bytes_per_request(config, args.seq_len)
    mha_kv = mha_kv_bytes_per_request(config, args.seq_len)

    print(f"\n{'=' * 70}")
    print(f"KV Cache 压缩效果对比 ({args.model}, L={config['num_layers']}, seq_len={args.seq_len})")
    print(f"{'=' * 70}")
    print(f"{'方法':20} {'KV/请求 (MB)':>15} {'压缩比':>10} {'显存节省':>12}")
    print(f"{'-' * 60}")

    print(f"{'MHA (基准)':20} {mha_kv / 1e6:>15.1f} {'1.0x':>10} {'0.0%':>12}")
    print(f"{'GQA (当前配置)':20} {base_kv / 1e6:>15.1f} {mha_kv / base_kv:>9.1f}x {100.0 * (1.0 - base_kv / mha_kv):>11.1f}%")

    if 'kv_lora_rank' in config:
        mla_dim = config['kv_lora_rank'] + config.get('qk_rope_head_dim', 64)
        mla_kv = mla_dim * config['num_layers'] * config['dtype_bytes'] * args.seq_len
        print(f"{'MLA (低秩压缩)':20} {mla_kv / 1e6:>15.1f} {mha_kv / mla_kv:>9.1f}x {100.0 * (1.0 - mla_kv / mha_kv):>11.1f}%")

    int4_kv = base_kv / 4.0
    print(f"{'GQA + INT4':20} {int4_kv / 1e6:>15.1f} {mha_kv / int4_kv:>9.1f}x {100.0 * (1.0 - int4_kv / mha_kv):>11.1f}%")


def cmd_scaling(args):
    """扫 batch size，按 TP 与 HBM 容量检查观察 HBM 带宽下限延迟与吞吐。"""
    gpu = get(args.gpu)
    model_name = args.model
    if model_name not in MODEL_CONFIGS:
        print(f"未知模型 {model_name}")
        return
    config = MODEL_CONFIGS[model_name]
    tp = args.tp
    seq_len = args.seq_len
    print_config_summary(model_name, config, tp=tp)

    print(f"\n{'=' * 84}")
    print(f"Decode 阶段 HBM 下限延迟与容量检查 (seq_len={seq_len}, TP={tp}, {gpu.name})")
    print(f"{'=' * 84}")
    print(f"{'batch':>8} {'HBM下限(ms)':>13} {'吞吐(tok/s)':>13} {'每卡KV(GB)':>12} {'KV占可用%':>11} {'容量':>12}")
    print(f"{'-' * 74}")

    for batch in [1, 4, 16, 64, 88, 256]:
        cap = check_hbm_capacity(config, batch, seq_len, gpu.hbm_gb, tp=tp)
        latency_us = decode_latency_us(config, batch, seq_len, gpu.hbm_tbs, tp=tp)
        latency_ms = latency_us / 1000.0
        tps = batch / (latency_us / 1e6)
        kv_pct = (cap['kv_used_gb'] / cap['avail_kv_gb'] * 100.0) if cap['avail_kv_gb'] > 0 else float('inf')
        if cap['fits']:
            print(f"{batch:>8} {latency_ms:>13.2f} {tps:>13.1f} {cap['kv_used_gb']:>12.2f} {kv_pct:>10.1f}% {'OK':>12}")
        else:
            oom_lbl = f"OOM(max={cap['max_batch']})"
            print(f"{batch:>8} {'OOM':>13} {'OOM':>13} {cap['kv_used_gb']:>12.2f} {kv_pct:>10.1f}% {oom_lbl:>12}")


def main():
    parser = argparse.ArgumentParser(
        description='KV cache 显存账本与并发估算',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest='cmd', help='子命令')

    p_config = subparsers.add_parser('config', help='打印模型配置和 KV 账本')
    p_config.add_argument('--model', default='llama-70b-bf16',
                          help=f'模型名，可选：{", ".join(MODEL_CONFIGS.keys())}')
    p_config.add_argument('--tp', type=int, default=8, help='Tensor Parallel 度数')
    p_config.set_defaults(func=cmd_config)

    p_capacity = subparsers.add_parser('capacity', help='估算单卡最大并发（应用 TP）')
    p_capacity.add_argument('--gpu', default='h100-sxm', help='GPU 型号')
    p_capacity.add_argument('--model', default='llama-70b-bf16', help='模型名')
    p_capacity.add_argument('--batch', type=int, default=64, help='目标 batch size')
    p_capacity.add_argument('--tp', type=int, default=8, help='Tensor Parallel 度数')
    p_capacity.set_defaults(func=cmd_capacity)

    p_compare = subparsers.add_parser('compare', help='对比 KV 压缩方法')
    p_compare.add_argument('--model', default='llama-70b-bf16', help='模型名')
    p_compare.add_argument('--seq-len', type=int, default=16384, help='序列长度')
    p_compare.add_argument('--tp', type=int, default=8, help='Tensor Parallel 度数')
    p_compare.set_defaults(func=cmd_compare)

    p_scaling = subparsers.add_parser('scaling', help='扫 batch 看延迟与 HBM 容量边界')
    p_scaling.add_argument('--gpu', default='h100-sxm', help='GPU 型号')
    p_scaling.add_argument('--model', default='llama-70b-bf16', help='模型名')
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
