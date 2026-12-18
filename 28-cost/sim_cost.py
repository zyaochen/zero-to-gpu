#!/usr/bin/env python3
"""Simulate LLM inference unit economics: $/1M tokens, batch-size scaling, DeepSeek 24h ledger & node-sec reconciliation, and caller bills.

Corresponds to GPU-28 (Inference Cost Economics: $ per Token and Single-GPU Cluster Economics).
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
from specs import get as get_gpu  # noqa: E402


def cost_per_million_tokens(
    gpu_hour_usd: float,
    tps_per_gpu: float,
    utilization: float = 1.0,
) -> float:
    """Core formula: $/1M tok = (gpu_hour_usd / 3600) / (tps_per_gpu * utilization) * 1e6."""
    if tps_per_gpu <= 0.0 or utilization <= 0.0:
        raise ValueError("tps_per_gpu and utilization must be positive")
    return (gpu_hour_usd / 3600.0) / (tps_per_gpu * utilization) * 1e6


def required_tps_for_price(
    target_usd_per_1m: float,
    gpu_hour_usd: float,
    utilization: float = 1.0,
) -> float:
    """Inverse formula: minimum per-GPU tok/s needed to break even at target $/1M price."""
    if target_usd_per_1m <= 0.0 or utilization <= 0.0:
        raise ValueError("target_usd_per_1m and utilization must be positive")
    return (gpu_hour_usd / 3600.0) * 1e6 / (target_usd_per_1m * utilization)


def llama70b_batch_cost(
    batch: int,
    ctx: int = 4096,
    gpu_hour_usd: float = 2.0,
    utilization: float = 1.0,
    gpu_key: str = "h100-sxm",
    tp: int = 8,
    weight_gb_per_gpu: float = 17.65,
    kv_bytes_per_tok_per_gpu: int = 40960,
) -> dict:
    """Memory-read lower bound for Llama 3 70B decode on 8x H100 across batch sizes."""
    g = get_gpu(gpu_key)
    kv_gb_per_gpu = (batch * ctx * kv_bytes_per_tok_per_gpu) / 1e9
    total_hbm_gb = weight_gb_per_gpu + kv_gb_per_gpu
    fits_hbm = total_hbm_gb <= g.hbm_gb

    bytes_read = (weight_gb_per_gpu + kv_gb_per_gpu) * 1e9
    step_s = bytes_read / (g.hbm_tbs * 1e12)
    tps_per_gpu = (batch / step_s) / tp
    usd_per_1m = cost_per_million_tokens(gpu_hour_usd, tps_per_gpu, utilization)
    return {
        "batch": batch,
        "ctx": ctx,
        "kv_gb_per_gpu": kv_gb_per_gpu,
        "total_hbm_gb": total_hbm_gb,
        "fits_hbm": fits_hbm,
        "step_ms": step_s * 1000.0,
        "tps_per_gpu": tps_per_gpu,
        "usd_per_1m": usd_per_1m,
    }


@dataclass(frozen=True)
class DeepSeekDayLedger:
    avg_nodes: float = 226.75
    peak_nodes: float = 278.0
    gpus_per_node: int = 8
    gpu_hour_usd: float = 2.0
    input_total_b: float = 608.0
    input_hit_b: float = 342.0
    output_total_b: float = 168.0
    prefill_node_tps: float = 73_700.0
    decode_node_tps: float = 14_800.0
    r1_hit_usd_per_1m: float = 0.14
    r1_miss_usd_per_1m: float = 0.55
    r1_out_usd_per_1m: float = 2.19


def reconcile_deepseek_ledger(ld: DeepSeekDayLedger = DeepSeekDayLedger()) -> dict:
    """Recompute DeepSeek's 24h cost, theoretical R1 revenue, node-seconds, and input/output unit costs."""
    daily_cost = ld.avg_nodes * ld.gpus_per_node * 24.0 * ld.gpu_hour_usd
    peak_daily_cost = ld.peak_nodes * ld.gpus_per_node * 24.0 * ld.gpu_hour_usd

    input_miss_b = ld.input_total_b - ld.input_hit_b
    rev_hit = ld.input_hit_b * 1000.0 * ld.r1_hit_usd_per_1m
    rev_miss = input_miss_b * 1000.0 * ld.r1_miss_usd_per_1m
    rev_out = ld.output_total_b * 1000.0 * ld.r1_out_usd_per_1m
    total_rev = rev_hit + rev_miss + rev_out
    profit_margin_pct = ((total_rev - daily_cost) / daily_cost) * 100.0
    blended_cost_1m = daily_cost / ((ld.input_total_b + ld.output_total_b) * 1000.0)

    prefill_node_sec = (ld.input_total_b * 1e9) / ld.prefill_node_tps
    decode_node_sec = (ld.output_total_b * 1e9) / ld.decode_node_tps
    total_node_sec = prefill_node_sec + decode_node_sec
    implied_avg_nodes = total_node_sec / 86400.0

    prefill_gpu_tps = ld.prefill_node_tps / ld.gpus_per_node
    decode_gpu_tps = ld.decode_node_tps / ld.gpus_per_node
    in_cost_1m = cost_per_million_tokens(ld.gpu_hour_usd, prefill_gpu_tps, 1.0)
    out_cost_1m = cost_per_million_tokens(ld.gpu_hour_usd, decode_gpu_tps, 1.0)

    return {
        "daily_cost_usd": daily_cost,
        "peak_daily_cost_usd": peak_daily_cost,
        "peak_overspend_pct": ((peak_daily_cost / daily_cost) - 1.0) * 100.0,
        "avg_to_peak_ratio": ld.avg_nodes / ld.peak_nodes,
        "cache_hit_ratio": ld.input_hit_b / ld.input_total_b,
        "rev_hit_usd": rev_hit,
        "rev_miss_usd": rev_miss,
        "rev_out_usd": rev_out,
        "total_rev_usd": total_rev,
        "output_rev_share": rev_out / total_rev,
        "profit_margin_pct": profit_margin_pct,
        "blended_cost_1m": blended_cost_1m,
        "prefill_node_sec": prefill_node_sec,
        "decode_node_sec": decode_node_sec,
        "total_node_sec": total_node_sec,
        "prefill_node_share": prefill_node_sec / total_node_sec,
        "decode_node_share": decode_node_sec / total_node_sec,
        "implied_avg_nodes": implied_avg_nodes,
        "input_cost_1m": in_cost_1m,
        "output_cost_1m": out_cost_1m,
        "out_to_in_cost_ratio": out_cost_1m / in_cost_1m,
        "out_to_in_price_ratio": ld.r1_out_usd_per_1m / ld.r1_miss_usd_per_1m,
    }


def power_share_of_gpu_hour(tdp_w: float, kwh_usd: float, gpu_hour_usd: float) -> dict:
    """Compute GPU-only electricity cost per hour and its share of gpu_hour_usd."""
    power_usd = (tdp_w / 1000.0) * kwh_usd
    return {
        "kwh_per_hr": tdp_w / 1000.0,
        "power_usd_per_hr": power_usd,
        "share_pct": (power_usd / gpu_hour_usd) * 100.0,
    }


def app_bill_per_1k_requests(
    input_tokens: int,
    cache_hit_rate: float,
    output_tokens: int,
    hit_usd_per_1m: float = 0.044,
    miss_usd_per_1m: float = 1.32,
    out_usd_per_1m: float = 3.96,
) -> dict:
    """Compute caller bill per 1,000 requests with and without prompt caching."""
    hit_in = input_tokens * cache_hit_rate
    miss_in = input_tokens * (1.0 - cache_hit_rate)
    in_cost_1k = (hit_in * hit_usd_per_1m + miss_in * miss_usd_per_1m) / 1000.0
    out_cost_1k = (output_tokens * out_usd_per_1m) / 1000.0
    total_cached_1k = in_cost_1k + out_cost_1k
    total_uncached_1k = (input_tokens * miss_usd_per_1m + output_tokens * out_usd_per_1m) / 1000.0
    return {
        "cached_usd_per_1k": total_cached_1k,
        "uncached_usd_per_1k": total_uncached_1k,
        "input_share_pct": (in_cost_1k / total_cached_1k) * 100.0,
        "cache_savings_pct": ((total_uncached_1k - total_cached_1k) / total_uncached_1k) * 100.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="GPU-28 Inference Cost Economics Simulator")
    parser.add_argument("--gpu-hr", type=float, default=2.0, help="GPU rental/amortized price ($/GPU-hr)")
    parser.add_argument("--ctx", type=int, default=4096, help="Context length for Llama-3-70B batch sweep")
    parser.add_argument("--util", type=float, default=1.0, help="Cluster utilization for batch sweep")
    args = parser.parse_args()

    print(f"=== 1. Llama-3-70B Batch-Size Cost Curve (8x H100, ctx={args.ctx}, ${args.gpu_hr:.2f}/hr, util={args.util:.2f}) ===")
    print(f"{'Batch':>5} {'KV/GPU(GB)':>10} {'Fits':>5} {'Step(ms)':>9} {'tps/GPU':>9} {'$/1M out':>10}")
    for b in (1, 8, 32, 64, 128):
        r = llama70b_batch_cost(b, ctx=args.ctx, gpu_hour_usd=args.gpu_hr, utilization=args.util)
        print(
            f"{b:5d} {r['kv_gb_per_gpu']:10.2f} {str(r['fits_hbm']):>5} {r['step_ms']:9.2f} "
            f"{r['tps_per_gpu']:9.1f} {r['usd_per_1m']:10.3f}"
        )
    r64_80 = llama70b_batch_cost(64, ctx=args.ctx, gpu_hour_usd=args.gpu_hr, utilization=0.8)
    r64_50 = llama70b_batch_cost(64, ctx=args.ctx, gpu_hour_usd=args.gpu_hr, utilization=0.5)
    print(f"Utilization impact at B=64 : util=0.8 -> ${r64_80['usd_per_1m']:.3f}/1M, util=0.5 -> ${r64_50['usd_per_1m']:.3f}/1M")

    print("\n=== 2. DeepSeek 24h Ledger & Node-Second Reconciliation ===")
    ds = reconcile_deepseek_ledger()
    print(f"Daily cost (avg 226.75 nodes) : ${ds['daily_cost_usd']:,.0f} (peak 278 nodes: ${ds['peak_daily_cost_usd']:,.0f}, +{ds['peak_overspend_pct']:.1f}%)")
    print(f"Avg/Peak node ratio           : {ds['avg_to_peak_ratio'] * 100:.1f}%, Cache hit ratio: {ds['cache_hit_ratio'] * 100:.1f}%")
    print(f"Theoretical R1 revenue        : ${ds['total_rev_usd']:,.0f} (margin {ds['profit_margin_pct']:.1f}%, output share {ds['output_rev_share'] * 100:.1f}%)")
    print(
        f"Node-sec reconciliation       : prefill {ds['prefill_node_sec']:.3e} ({ds['prefill_node_share'] * 100:.1f}%) + "
        f"decode {ds['decode_node_sec']:.3e} ({ds['decode_node_share'] * 100:.1f}%) -> {ds['implied_avg_nodes']:.1f} nodes"
    )
    print(
        f"Unit cost ($2/hr)             : input ${ds['input_cost_1m']:.4f}/1M, output ${ds['output_cost_1m']:.4f}/1M "
        f"(ratio {ds['out_to_in_cost_ratio']:.2f}x vs R1 price {ds['out_to_in_price_ratio']:.2f}x)"
    )
    lmsys_out = cost_per_million_tokens(2.0, 22300.0 / 8.0, 1.0)
    print(f"LMSYS H100 repro (22.3k/node) : output ${lmsys_out:.3f}/1M")

    h100 = get_gpu("h100-sxm")
    p10 = power_share_of_gpu_hour(h100.tdp_w, 0.10, args.gpu_hr)
    p20 = power_share_of_gpu_hour(h100.tdp_w, 0.20, args.gpu_hr)
    print(
        f"H100 GPU power ({h100.tdp_w:.0f}W)         : "
        f"$0.10/kWh -> ${p10['power_usd_per_hr']:.2f}/hr ({p10['share_pct']:.1f}%), "
        f"$0.20/kWh -> ${p20['power_usd_per_hr']:.2f}/hr ({p20['share_pct']:.1f}%)"
    )

    print("\n=== 3. Caller Application Bills per 1k Requests (V4-Pro Peak Pricing) ===")
    print(f"{'App':10} {'In':>6} {'Hit%':>5} {'Out':>5} {'Cached($)':>10} {'NoCache($)':>11} {'InShare':>8}")
    for name, tin, hit, tout in (
        ("Chat", 2000, 0.50, 500),
        ("RAG", 20000, 0.20, 500),
        ("Agent", 30000, 0.80, 1000),
    ):
        b = app_bill_per_1k_requests(tin, hit, tout)
        print(
            f"{name:10} {tin:6d} {hit * 100:5.0f} {tout:5d} "
            f"{b['cached_usd_per_1k']:10.3f} {b['uncached_usd_per_1k']:11.3f} {b['input_share_pct']:7.1f}%"
        )


if __name__ == "__main__":
    main()
