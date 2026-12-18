"""Prefill/Decode 分离：Roofline 预填充、单次 KV 传输与 DistServe Goodput（CPU 模拟）。对应 GPU-23 第 1、7、9 章。

核心物理口径：
  1. Prefill Roofline：T_prefill = max(FLOPs_per_gpu / (Peak_BF16 * compute_eff), Bytes_per_gpu / HBM_BW)
     其中 FLOPs_total = 2 * params * batch * seq_len（线性投影）。
     例：Llama 3 70B (70.6B), batch=1, seq=4096, TP=8, H100 (989 TFLOPS 稠密):
       FLOPs = 578.4 TFLOPs -> 峰值下限 73.1 ms（算力约束，绝非带宽时间）。
  2. KV 跨卡传输：只在预填充结束后单次传输（与 TPOT 无关）。
     例：Llama 3 70B, seq=4096, TP=8 -> 每卡 167.8 MB：
       - 400 Gb/s ConnectX-7 RDMA (50 GB/s): 3.36 ms（约为 73.1 ms 预填充的 4.6%）
       - H100 NVLink 单向 (450 GB/s):         0.37 ms
  3. DistServe Goodput (Zhong et al., OSDI 2024, arXiv 2401.09670)：
     TTFT 与 TPOT 分别设上限，且 batch 须满足 HBM 容量；只有同时满足
     TTFT <= ttft_slo_ms AND TPOT <= tpot_slo_ms 才计入有效吞吐（req/s 及 req/s/GPU），
     否则 goodput = 0。

子命令：
  prefill_roofline  Prefill Roofline 分析（同时算 T_compute 与 T_mem 取 max）
  pd_split          给定总卡数与 TP，按实例扫描 PD 分离配比
  kv_transfer       单次 KV 传输延迟（RDMA / NVLink）与稳态到达率带宽需求
  goodput           按 DistServe 定义在 (TTFT SLO, TPOT SLO) 下求最大 goodput
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))
from specs import GPUS, get  # noqa: E402
from sim_kv import (  # noqa: E402
    compute_weight_bytes,
    kv_bytes_per_token,
    kv_bytes_per_request,
    kv_bytes_per_request_per_gpu,
    check_hbm_capacity,
    MODEL_CONFIGS,
)
from sim_decode import decode_time_per_token_us  # noqa: E402


def prefill_roofline_details(config, batch_size, seq_len, gpu, tp=1, compute_eff=1.0):
    """Prefill Roofline 分解：T_prefill = max(T_compute, T_mem)。

    返回 dict: flops_total, flops_per_gpu, weight_per_gpu_b, kv_write_per_gpu_b,
              bytes_per_gpu, intensity, ridge, t_compute_ms, t_mem_ms, time_ms, bound.
    """
    weight_per_gpu = compute_weight_bytes(config) / float(tp)
    kv_write_per_gpu = batch_size * kv_bytes_per_request_per_gpu(config, seq_len, tp)
    bytes_per_gpu = weight_per_gpu + kv_write_per_gpu

    flops_total = 2.0 * config['params_b'] * 1e9 * batch_size * seq_len
    flops_per_gpu = flops_total / float(tp)

    t_compute_ms = flops_per_gpu / (gpu.bf16_tflops * 1e12 * compute_eff) * 1000.0
    t_mem_ms = bytes_per_gpu / (gpu.hbm_tbs * 1e12) * 1000.0
    time_ms = max(t_compute_ms, t_mem_ms)

    intensity = flops_per_gpu / bytes_per_gpu if bytes_per_gpu > 0 else 0.0
    ridge = gpu.ridge('bf16') * compute_eff
    bound = 'compute' if t_compute_ms >= t_mem_ms else 'memory'

    return {
        'flops_total': flops_total,
        'flops_per_gpu': flops_per_gpu,
        'weight_per_gpu_b': weight_per_gpu,
        'kv_write_per_gpu_b': kv_write_per_gpu,
        'bytes_per_gpu': bytes_per_gpu,
        'intensity': intensity,
        'ridge': ridge,
        't_compute_ms': t_compute_ms,
        't_mem_ms': t_mem_ms,
        'time_ms': time_ms,
        'bound': bound,
    }


def prefill_time_per_batch_ms(config, batch_size, seq_len, gpu_or_hbm_tbs, tp=1,
                              peak_tflops=None, compute_eff=1.0):
    """Prefill 一个 batch 的时间（毫秒），按 Roofline max(FLOPs/Peak, Bytes/BW) 计算。"""
    if hasattr(gpu_or_hbm_tbs, 'bf16_tflops'):
        return prefill_roofline_details(config, batch_size, seq_len, gpu_or_hbm_tbs, tp=tp, compute_eff=compute_eff)['time_ms']

    hbm_tbs = float(gpu_or_hbm_tbs)
    weight_per_gpu = compute_weight_bytes(config) / float(tp)
    kv_write_per_gpu = batch_size * kv_bytes_per_request_per_gpu(config, seq_len, tp)
    t_mem_ms = (weight_per_gpu + kv_write_per_gpu) / (hbm_tbs * 1e12) * 1000.0
    if peak_tflops is None:
        peak_tflops = get('h100-sxm').bf16_tflops
    flops_per_gpu = 2.0 * config['params_b'] * 1e9 * batch_size * seq_len / float(tp)
    t_compute_ms = flops_per_gpu / (peak_tflops * 1e12 * compute_eff) * 1000.0
    return max(t_compute_ms, t_mem_ms)


def kv_transfer_time_ms(config, seq_len, tp=1, link_bw_gbs=50.0):
    """单个请求在预填充完成后单次传 KV 的延迟（毫秒）。

    默认 link_bw_gbs=50.0 GB/s（单卡 400 Gb/s ConnectX-7 RDMA 网卡）。
    机内 NVLink 单向可传 link_bw_gbs=450.0 GB/s。
    """
    kv_req_gpu = kv_bytes_per_request_per_gpu(config, seq_len, tp)
    return kv_req_gpu / (link_bw_gbs * 1e9) * 1000.0


def pd_split_analysis(config, gpu, total_gpus, prefill_seq_len, decode_output_len,
                      tp=8, decode_batch=None, compute_eff=0.4):
    """按实例（每实例占 tp 张卡）扫描 PD 分离配比，计算真实预填充 req/s 与解码 req/s。"""
    total_instances = total_gpus // tp
    if total_instances < 1:
        return []

    total_seq = prefill_seq_len + decode_output_len
    cap = check_hbm_capacity(config, 1, total_seq, gpu.hbm_gb, tp=tp)
    max_b = cap['max_batch']
    if max_b <= 0:
        return []

    eff_batch = max_b if decode_batch is None else min(decode_batch, max_b)

    # 单个 Prefill 实例（tp 卡）：按单个请求 TTFT 算持续 req/s（compute_eff 默认 0.4，对应 GPU-24 第 7 章）
    ttft_ms = prefill_time_per_batch_ms(config, 1, prefill_seq_len, gpu, tp=tp, compute_eff=compute_eff)
    pfill_rps_per_inst = 1000.0 / ttft_ms if ttft_ms > 0 else 0.0

    # 单个 Decode 实例（tp 卡）：在 eff_batch 下的输出 token/s 及等价 req/s
    tpot_us = decode_time_per_token_us(config, eff_batch, total_seq, gpu.hbm_tbs, tp=tp)
    tpot_ms = tpot_us / 1000.0
    decode_tps_per_inst = eff_batch / (tpot_us / 1e6)
    decode_rps_per_inst = decode_tps_per_inst / float(decode_output_len)

    if total_instances == 1:
        return [{
            'num_pfill_inst': 1,
            'num_decode_inst': 0,
            'pfill_gpus': tp,
            'decode_gpus': 0,
            'pfill_rps': pfill_rps_per_inst,
            'decode_rps': decode_rps_per_inst,
            'system_rps': min(pfill_rps_per_inst, decode_rps_per_inst),
            'ttft_ms': ttft_ms,
            'tpot_ms': tpot_ms,
            'eff_batch': eff_batch,
            'bottleneck': 'Colocated(1 inst)',
        }]

    results = []
    for n_p in range(1, total_instances):
        n_d = total_instances - n_p
        p_rps = pfill_rps_per_inst * n_p
        d_rps = decode_rps_per_inst * n_d
        sys_rps = min(p_rps, d_rps)
        bottleneck = 'Prefill' if p_rps < d_rps else 'Decode'
        results.append({
            'num_pfill_inst': n_p,
            'num_decode_inst': n_d,
            'pfill_gpus': n_p * tp,
            'decode_gpus': n_d * tp,
            'pfill_rps': p_rps,
            'decode_rps': d_rps,
            'system_rps': sys_rps,
            'ttft_ms': ttft_ms,
            'tpot_ms': tpot_ms,
            'eff_batch': eff_batch,
            'bottleneck': bottleneck,
        })
    return results


def goodput_with_slo(config, gpu, batch_size, seq_len, ttft_slo_ms, tpot_slo_ms,
                     decode_output_len=128, tp=8, compute_eff=0.4):
    """按 DistServe (OSDI 2024) 定义计算 Goodput：同时满足 TTFT SLO、TPOT SLO 与 HBM 容量。

    只要任一约束不满足（OOM / TTFT > ttft_slo_ms / TPOT > tpot_slo_ms），goodput 严格为 0。
    满足全部约束时，返回单实例及每卡的可持续有效请求率（req/s）和有效输出吞吐（tok/s）。
    """
    total_seq = seq_len + decode_output_len
    cap = check_hbm_capacity(config, batch_size, total_seq, gpu.hbm_gb, tp=tp)

    # 单请求预填充 TTFT（不与 decode 互相阻塞的分离/分块下限）
    ttft_ms = prefill_time_per_batch_ms(config, 1, seq_len, gpu, tp=tp, compute_eff=compute_eff)
    tpot_us = decode_time_per_token_us(config, batch_size, total_seq, gpu.hbm_tbs, tp=tp)
    tpot_ms = tpot_us / 1000.0

    meets_hbm = cap['fits']
    meets_ttft = ttft_ms <= ttft_slo_ms
    meets_tpot = tpot_ms <= tpot_slo_ms
    meets_slo = meets_hbm and meets_ttft and meets_tpot

    decode_tps = batch_size / (tpot_us / 1e6)
    decode_rps = decode_tps / float(decode_output_len)
    prefill_rps = 1000.0 / ttft_ms if ttft_ms > 0 else 0.0
    sustainable_rps = min(prefill_rps, decode_rps)

    goodput_rps = sustainable_rps if meets_slo else 0.0
    goodput_rps_per_gpu = goodput_rps / float(tp)
    goodput_tps = (goodput_rps * decode_output_len) if meets_slo else 0.0

    return {
        'batch': batch_size,
        'fits_hbm': meets_hbm,
        'max_batch': cap['max_batch'],
        'ttft_ms': ttft_ms,
        'tpot_ms': tpot_ms,
        'ttft_slo_ms': ttft_slo_ms,
        'tpot_slo_ms': tpot_slo_ms,
        'meets_ttft': meets_ttft,
        'meets_tpot': meets_tpot,
        'meets_slo': meets_slo,
        'goodput_rps': goodput_rps,
        'goodput_rps_per_gpu': goodput_rps_per_gpu,
        'goodput_tps': goodput_tps,
    }


def cmd_prefill_roofline(args):
    """Prefill 阶段的 Roofline 分析（正确取 max(T_compute, T_mem)）。"""
    gpu = get(args.gpu)
    if args.model not in MODEL_CONFIGS:
        print(f"未知模型 {args.model}")
        return

    config = MODEL_CONFIGS[args.model]
    d = prefill_roofline_details(config, args.batch, args.seq_len, gpu, tp=args.tp, compute_eff=args.compute_eff)

    print(f"\n{'=' * 80}")
    print(f"Prefill Roofline（{args.model}, batch={args.batch}, seq_len={args.seq_len}, TP={args.tp}, eff={args.compute_eff:.0%}）")
    print(f"{'=' * 80}")
    print(f"{'权重 (per GPU)':30} {d['weight_per_gpu_b'] / 1e9:>10.2f} GB")
    print(f"{'KV 写入 (per GPU)':30} {d['kv_write_per_gpu_b'] / 1e9:>10.2f} GB")
    print(f"{'总搬运 (per GPU)':30} {d['bytes_per_gpu'] / 1e9:>10.2f} GB")
    print(f"{'总 FLOP (2*N*B*S)':30} {d['flops_total'] / 1e12:>10.1f} TFLOP")
    print(f"{'算术强度':30} {d['intensity']:>10.2f} FLOP/B")
    print(f"{'有效 Roofline 拐点':30} {d['ridge']:>10.1f} FLOP/B")
    print(f"{'算力下限 T_compute':30} {d['t_compute_ms']:>10.2f} ms")
    print(f"{'带宽下限 T_mem':30} {d['t_mem_ms']:>10.2f} ms")
    print(f"{'Roofline 预填充时间 max()':30} {d['time_ms']:>10.2f} ms ({args.batch * args.seq_len / (d['time_ms'] / 1000):.0f} tok/s)")

    if d['bound'] == 'compute':
        print(f"\n>>> Prefill 处于算力约束（T_compute {d['t_compute_ms']:.2f} ms >= T_mem {d['t_mem_ms']:.2f} ms）")
    else:
        print(f"\n>>> Prefill 处于带宽约束（T_mem {d['t_mem_ms']:.2f} ms > T_compute {d['t_compute_ms']:.2f} ms）")


def cmd_pd_split(args):
    """按实例扫描 PD 分离比例。"""
    gpu = get(args.gpu)
    if args.model not in MODEL_CONFIGS:
        print(f"未知模型 {args.model}")
        return

    config = MODEL_CONFIGS[args.model]
    results = pd_split_analysis(
        config, gpu, args.total_gpus, args.prefill_seq, args.decode_output,
        tp=args.tp, decode_batch=args.batch, compute_eff=args.compute_eff,
    )
    if not results:
        print(f"错误：total_gpus={args.total_gpus} 不足 1 个 TP={args.tp} 实例或模型显存装不下。")
        return

    print(f"\n{'=' * 106}")
    print(f"PD 分离实例配比（{args.model} on {args.gpu}，总卡={args.total_gpus}，TP={args.tp}，"
          f"in={args.prefill_seq}, out={args.decode_output}, eff_batch={results[0]['eff_batch']}）")
    print(f"{'=' * 106}")
    if args.total_gpus < 2 * args.tp:
        print(f"提示：PD 分离至少需要 2 个实例（>= {2 * args.tp} 卡），以下为单实例共置基线：")
    print(f"{'P实例(卡)':>10} {'D实例(卡)':>10} {'Prefill(req/s)':>16} {'Decode(req/s)':>16} {'系统(req/s)':>13} {'TTFT(ms)':>10} {'TPOT(ms)':>10} {'瓶颈':>12}")
    print(f"{'-' * 106}")
    for r in results:
        p_lbl = f"{r['num_pfill_inst']}({r['pfill_gpus']})"
        d_lbl = f"{r['num_decode_inst']}({r['decode_gpus']})"
        print(f"{p_lbl:>10} {d_lbl:>10} {r['pfill_rps']:>16.2f} {r['decode_rps']:>16.2f} "
              f"{r['system_rps']:>13.2f} {r['ttft_ms']:>10.1f} {r['tpot_ms']:>10.2f} {r['bottleneck']:>12}")


def cmd_kv_transfer(args):
    """计算预填充完成后单次 KV 跨卡传输延迟与稳态到达率带宽需求（非按 TPOT 算）。"""
    gpu = get(args.gpu)
    if args.model not in MODEL_CONFIGS:
        print(f"未知模型 {args.model}")
        return

    config = MODEL_CONFIGS[args.model]
    seq_len = args.seq_len
    tp = args.tp

    kv_tok = kv_bytes_per_token(config)
    kv_req_total = kv_bytes_per_request(config, seq_len)
    kv_req_gpu = kv_bytes_per_request_per_gpu(config, seq_len, tp)

    t_rdma_ms = kv_transfer_time_ms(config, seq_len, tp=tp, link_bw_gbs=50.0)
    t_nvlink_ms = kv_transfer_time_ms(config, seq_len, tp=tp, link_bw_gbs=gpu.nvlink_gbs / 2.0)
    t_prefill_peak_ms = prefill_time_per_batch_ms(config, 1, seq_len, gpu, tp=tp, compute_eff=1.0)
    sustained_bw_gbs = args.rps * kv_req_gpu / 1e9

    print(f"\n{'=' * 80}")
    print(f"KV Cache 单次跨卡传输（{args.model}, seq_len={seq_len}, TP={tp}）")
    print(f"{'=' * 80}")
    print(f"{'KV / token (整模型)':34} {kv_tok:>10} bytes")
    print(f"{'KV / 请求 (整模型)':34} {kv_req_total / 1e6:>10.2f} MB")
    print(f"{'KV / 请求 (per GPU)':34} {kv_req_gpu / 1e6:>10.2f} MB")
    print(f"{'预填充峰值时间 (B=1)':34} {t_prefill_peak_ms:>10.2f} ms")
    print(f"{'RDMA 单次传输 (50 GB/s)':34} {t_rdma_ms:>10.2f} ms ({t_rdma_ms / t_prefill_peak_ms * 100:.1f}% of prefill)")
    print(f"{f'NVLink 单次传输 ({gpu.nvlink_gbs/2:.0f} GB/s)':34} {t_nvlink_ms:>10.2f} ms ({t_nvlink_ms / t_prefill_peak_ms * 100:.1f}% of prefill)")
    print(f"{f'稳态带宽需求 (@ {args.rps:.1f} req/s)':34} {sustained_bw_gbs:>10.2f} GB/s per GPU")
    print("\n说明：每个请求只在预填充完成后传输一次 KV（可按层流水隐藏），与解码 TPOT 无关。")


def cmd_goodput(args):
    """按 DistServe 定义在 (TTFT SLO, TPOT SLO) 下扫 batch 求最大 goodput。"""
    gpu = get(args.gpu)
    if args.model not in MODEL_CONFIGS:
        print(f"未知模型 {args.model}")
        return

    config = MODEL_CONFIGS[args.model]
    tp = args.tp

    print(f"\n{'=' * 104}")
    print(f"DistServe Goodput 分析（{args.model} on {args.gpu}, TP={tp}, in={args.seq_len}, out={args.decode_output_tokens}）")
    print(f"SLO 约束：TTFT <= {args.ttft_slo_ms:.0f} ms 且 TPOT <= {args.tpot_slo_ms:.1f} ms（两者全满足才计入）")
    print(f"{'=' * 104}")
    print(f"{'batch':>6} {'HBM':>6} {'TTFT(ms)':>10} {'TPOT(ms)':>10} {'达标?':>6} {'Goodput(req/s)':>16} {'req/s/GPU':>11} {'Goodput(tok/s)':>16}")
    print(f"{'-' * 94}")

    best = None
    for b in [1, 4, 8, 16, 32, 64, 88, 128, 256]:
        r = goodput_with_slo(
            config, gpu, b, args.seq_len, args.ttft_slo_ms, args.tpot_slo_ms,
            decode_output_len=args.decode_output_tokens, tp=tp, compute_eff=args.compute_eff
        )
        hbm_str = "OK" if r['fits_hbm'] else "OOM"
        ok_str = "YES" if r['meets_slo'] else "NO"
        print(f"{b:>6} {hbm_str:>6} {r['ttft_ms']:>10.1f} {r['tpot_ms']:>10.2f} {ok_str:>6} "
              f"{r['goodput_rps']:>16.2f} {r['goodput_rps_per_gpu']:>11.3f} {r['goodput_tps']:>16.1f}")
        if best is None or r['goodput_rps'] > best['goodput_rps']:
            best = r

    if best and best['goodput_rps'] > 0:
        print(f"\n最优 batch = {best['batch']}：Goodput = {best['goodput_rps']:.2f} req/s "
              f"({best['goodput_rps_per_gpu']:.3f} req/s/GPU, {best['goodput_tps']:.1f} tok/s)")
    else:
        print("\n所有扫描 batch 均未同时满足 TTFT 与 TPOT SLO（Goodput = 0）。")


def main():
    parser = argparse.ArgumentParser(
        description='Prefill/Decode 分离：Roofline、KV 传输与 DistServe Goodput',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest='cmd', help='子命令')

    p_pfill = subparsers.add_parser('prefill_roofline', help='Prefill Roofline 分析')
    p_pfill.add_argument('--model', default='llama-70b-bf16', help='模型名')
    p_pfill.add_argument('--gpu', default='h100-sxm', help='GPU 型号')
    p_pfill.add_argument('--batch', type=int, default=1, help='batch size')
    p_pfill.add_argument('--seq-len', type=int, default=4096, help='提示词长度')
    p_pfill.add_argument('--tp', type=int, default=8, help='Tensor Parallel 度数')
    p_pfill.add_argument('--compute-eff', type=float, default=1.0, help='算力利用率（1.0=峰值下限，0.4=典型实测）')
    p_pfill.set_defaults(func=cmd_prefill_roofline)

    p_split = subparsers.add_parser('pd_split', help='按实例扫 PD 分离配比')
    p_split.add_argument('--model', default='llama-70b-bf16', help='模型名')
    p_split.add_argument('--gpu', default='h100-sxm', help='GPU 型号')
    p_split.add_argument('--total-gpus', type=int, default=32, help='总 GPU 数（须 >= 2*TP 才能分离）')
    p_split.add_argument('--batch', type=int, default=None, help='Decode 实例 batch size（默认用 HBM 上限）')
    p_split.add_argument('--prefill-seq', type=int, default=4096, help='预填充输入长度')
    p_split.add_argument('--decode-output', type=int, default=256, help='解码输出 token 数')
    p_split.add_argument('--tp', type=int, default=8, help='每实例 TP 度数')
    p_split.add_argument('--compute-eff', type=float, default=0.4, help='预填充实际算力利用率')
    p_split.set_defaults(func=cmd_pd_split)

    p_kv = subparsers.add_parser('kv_transfer', help='KV 单次跨卡传输延迟与稳态带宽')
    p_kv.add_argument('--model', default='llama-70b-bf16', help='模型名')
    p_kv.add_argument('--gpu', default='h100-sxm', help='GPU 型号')
    p_kv.add_argument('--seq-len', type=int, default=4096, help='输入序列长度')
    p_kv.add_argument('--rps', type=float, default=10.0, help='稳态请求到达率（req/s）')
    p_kv.add_argument('--tp', type=int, default=8, help='Tensor Parallel 度数')
    p_kv.set_defaults(func=cmd_kv_transfer)

    p_goodput = subparsers.add_parser('goodput', help='DistServe Goodput 分析（TTFT 与 TPOT 双 SLO）')
    p_goodput.add_argument('--model', default='llama-70b-bf16', help='模型名')
    p_goodput.add_argument('--gpu', default='h100-sxm', help='GPU 型号')
    p_goodput.add_argument('--seq-len', type=int, default=4096, help='输入序列长度')
    p_goodput.add_argument('--decode-output-tokens', type=int, default=256, help='解码输出 token 数')
    p_goodput.add_argument('--ttft-slo-ms', type=float, default=500.0, help='TTFT SLO 上限（ms）')
    p_goodput.add_argument('--tpot-slo-ms', type=float, default=30.0, help='TPOT SLO 上限（ms）')
    p_goodput.add_argument('--compute-eff', type=float, default=0.4, help='预填充实际算力利用率')
    p_goodput.add_argument('--tp', type=int, default=8, help='Tensor Parallel 度数')
    p_goodput.set_defaults(func=cmd_goodput)

    args = parser.parse_args()
    if args.cmd is None:
        parser.print_help()
        return

    args.func(args)


if __name__ == '__main__':
    main()
