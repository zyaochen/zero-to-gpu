#!/usr/bin/env python3
"""Simulate CXL Type-3 memory as a KV-cache parking tier: capacity, latency/BW chain, reload vs recompute, write-back.

Corresponds to GPU-26 (CXL: Coherent Interconnect and KV Offload Engineering).
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from dataclasses import dataclass
from typing import Sequence

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
from specs import get as get_gpu  # noqa: E402


@dataclass(frozen=True)
class ModelKVSpec:
    name: str
    params_b: float
    layers: int
    kv_heads: int
    head_dim: int
    dtype_bytes: int = 2  # BF16


MODELS = {
    "llama3-8b": ModelKVSpec("Llama-3-8B", 8.03, 32, 8, 128),
    "llama3-70b": ModelKVSpec("Llama-3-70B", 70.6, 80, 8, 128),
    "llama3-405b": ModelKVSpec("Llama-3-405B", 405.0, 126, 8, 128),
}


def kv_bytes_per_token(spec: ModelKVSpec) -> int:
    """Total KV bytes per token across all layers: layers * kv_heads * head_dim * 2(K,V) * dtype_bytes."""
    return spec.layers * spec.kv_heads * spec.head_dim * 2 * spec.dtype_bytes


def request_kv_bytes(spec: ModelKVSpec, ctx: int, tp: int = 1) -> float:
    """KV size in bytes for one request of length ctx (total if tp=1, per-GPU if tp>1)."""
    return (kv_bytes_per_token(spec) * ctx) / tp


def tier_request_capacity(tier_gb: float, spec: ModelKVSpec, ctx: int) -> float:
    """How many requests of context length ctx fit in tier_gb (decimal GB = 1e9 B)."""
    return (tier_gb * 1e9) / request_kv_bytes(spec, ctx, tp=1)


def link_bw_gbs(gt_s: float, lanes: int) -> float:
    """Linux CXL Access Coordinates link bandwidth per direction: (GT/s / 8) * lanes GB/s."""
    return (gt_s / 8.0) * lanes


def access_coordinates(
    segment_latencies_ns: Sequence[float],
    segment_bws_gbs: Sequence[float],
) -> dict:
    """Linux CXL rule: end-to-end latency = sum(segments), end-to-end bandwidth = min(segments)."""
    if not segment_latencies_ns or not segment_bws_gbs:
        raise ValueError("segments must be non-empty")
    return {
        "total_latency_ns": sum(segment_latencies_ns),
        "bottleneck_bw_gbs": min(segment_bws_gbs),
    }


def cxl_card_effective_bw_gbs(
    ddr_channel_peak_gbs: float = 38.4,
    efficiency: float = 0.46,
    cards_interleaved: int = 1,
    upstream_cap_gbs: float = float("inf"),
) -> float:
    """Effective read bandwidth of N interleaved CXL Type-3 cards capped by switch/root upstream BW."""
    return min(upstream_cap_gbs, ddr_channel_peak_gbs * efficiency * cards_interleaved)


def reload_vs_recompute(
    spec: ModelKVSpec,
    ctx: int,
    tp: int = 8,
    gpu_key: str = "h100-sxm",
    mfu: float = 0.5,
    pcie_unidir_gbs: float = 64.0,
    cxl_card_bw_gbs: float = 38.4 * 0.46,
) -> dict:
    """Compare streaming decode from host, full reload (8x PCIe vs 1x CXL card), and prefill recompute."""
    g = get_gpu(gpu_key)
    req_gb_total = request_kv_bytes(spec, ctx, tp=1) / 1e9
    req_gb_per_gpu = req_gb_total / tp

    # Streaming one decode step from HBM vs PCIe
    t_hbm_ms = (req_gb_per_gpu / (g.hbm_tbs * 1000.0)) * 1000.0
    t_pcie_ms = (req_gb_per_gpu / pcie_unidir_gbs) * 1000.0
    stream_slowdown = (g.hbm_tbs * 1000.0) / pcie_unidir_gbs

    # Reload via single CXL card (serial bottleneck for whole request)
    t_single_cxl_ms = (req_gb_total / cxl_card_bw_gbs) * 1000.0

    # Prefill recompute: 2 * N * ctx FLOPs across tp GPUs at dense BF16 * MFU
    prefill_tflop = (2.0 * spec.params_b * 1e9 * ctx) / 1e12
    eff_tflops = tp * g.bf16_tflops * mfu
    t_recompute_ms = (prefill_tflop / eff_tflops) * 1000.0

    return {
        "ctx": ctx,
        "req_gb_total": req_gb_total,
        "req_gb_per_gpu": req_gb_per_gpu,
        "t_hbm_ms": t_hbm_ms,
        "t_pcie_reload_ms": t_pcie_ms,
        "stream_slowdown": stream_slowdown,
        "t_single_cxl_ms": t_single_cxl_ms,
        "prefill_tflop": prefill_tflop,
        "t_recompute_ms": t_recompute_ms,
        "pcie_faster_than_recompute": t_pcie_ms < t_recompute_ms,
        "cxl_faster_than_recompute": t_single_cxl_ms < t_recompute_ms,
    }


def writeback_policy_traffic_gbs(
    spec: ModelKVSpec,
    ctx: int,
    arrival_rate_rps: float,
    turns_per_session: int = 4,
    eviction_rate: float = 0.25,
    selective_hit_frac: float = 0.40,
) -> dict:
    """Estimate host/CXL write traffic (GB/s) for write_through, write_through_selective, and write_back."""
    req_gb = request_kv_bytes(spec, ctx, tp=1) / 1e9
    return {
        "write_through_gbs": arrival_rate_rps * turns_per_session * req_gb,
        "write_through_selective_gbs": arrival_rate_rps * turns_per_session * selective_hit_frac * req_gb,
        "write_back_gbs": arrival_rate_rps * eviction_rate * req_gb,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="GPU-26 CXL KV Offload Simulator")
    parser.add_argument("--model", default="llama3-70b", choices=sorted(MODELS), help="Model preset")
    parser.add_argument("--ctx", type=int, default=16384, help="Context length in tokens")
    parser.add_argument("--tp", type=int, default=8, help="Tensor parallelism degree")
    parser.add_argument("--mfu", type=float, default=0.5, help="Assumed prefill MFU for recompute")
    args = parser.parse_args()

    spec = MODELS[args.model]
    b_tok = kv_bytes_per_token(spec)
    print(f"=== 1. KV Tier Capacity Ledger ({spec.name}, ctx={args.ctx}, TP={args.tp}) ===")
    print(f"KV per token : {b_tok} B total ({b_tok // args.tp} B/GPU)")
    for c in (4096, 16384):
        print(
            f"ctx={c:5d}    : {request_kv_bytes(spec, c) / 1e9:.3f} GB total "
            f"({request_kv_bytes(spec, c, args.tp) / 1e9:.4f} GB/GPU)"
        )
    print(f"8x H100 HBM KV (477.6 GB) : {tier_request_capacity(477.6, spec, args.ctx):6.2f} requests")
    print(f"Host DRAM 50% (1000 GB)   : {tier_request_capacity(1000.0, spec, args.ctx):6.2f} requests")
    print(f"1x CXL card (128 GB)      : {tier_request_capacity(128.0, spec, args.ctx):6.2f} requests")

    print("\n=== 2. CXL Access Coordinates (Latency Sum & Bandwidth Min) ===")
    block_16_gpu_b = 16 * (b_tok // args.tp)
    pcie5_bw = link_bw_gbs(32.0, 16)
    cxl3_bw = link_bw_gbs(64.0, 16)
    cxl4_bw = link_bw_gbs(128.0, 16)
    t_blk_pcie_us = (block_16_gpu_b / (pcie5_bw * 1e9)) * 1e6
    t_blk_nic_us = (block_16_gpu_b / (50.0 * 1e9)) * 1e6
    cxl_a_bw = cxl_card_effective_bw_gbs(38.4, 0.46, 1)
    cards_for_8gpu = (args.tp * pcie5_bw) / cxl_a_bw
    print(f"Link BW/dir  : PCIe 5.0 x16 = {pcie5_bw:.0f} GB/s, CXL 3.0 x16 = {cxl3_bw:.0f} GB/s, CXL 4.0 x16 = {cxl4_bw:.0f} GB/s")
    print(f"16-tok block : {block_16_gpu_b} B ({block_16_gpu_b // 1024} KiB) -> PCIe {t_blk_pcie_us:.2f} us, 400Gb NIC {t_blk_nic_us:.2f} us")
    print(f"Pond +90 ns  : {90e-3 / t_blk_pcie_us * 100:.2f}% of one 16-tok PCIe block copy (BW dominates)")
    print(
        f"Real CXL-A   : {cxl_a_bw:.2f} GB/s (46% of 38.4 GB/s DDR5-4800) -> "
        f"{math.ceil(cards_for_8gpu)} cards ({cards_for_8gpu:.1f}) needed to feed {args.tp}x PCIe ({args.tp * pcie5_bw:.0f} GB/s)"
    )

    print(f"\n=== 3. Streaming vs Reload vs Recompute (8x H100, MFU={args.mfu:.2f}) ===")
    print(f"{'Ctx':>6} {'KV(GB)':>7} {'HBM(ms)':>8} {'8xPCIe(ms)':>11} {'1xCXL(ms)':>10} {'Recomp(ms)':>11} {'Slowdown':>9}")
    for c in (4096, 16384):
        r = reload_vs_recompute(spec, ctx=c, tp=args.tp, mfu=args.mfu)
        print(
            f"{c:6d} {r['req_gb_total']:7.3f} {r['t_hbm_ms']:8.3f} {r['t_pcie_reload_ms']:11.2f} "
            f"{r['t_single_cxl_ms']:10.1f} {r['t_recompute_ms']:11.1f} {r['stream_slowdown']:8.1f}x"
        )

    print(f"\n=== 4. Write-Back Policy Traffic vs 1x CXL-A ({cxl_a_bw:.2f} GB/s, 1.0 req/s) ===")
    wb = writeback_policy_traffic_gbs(spec, ctx=args.ctx, arrival_rate_rps=1.0)
    for k, v in wb.items():
        status = "SATURATED" if v > cxl_a_bw else "OK"
        print(f"  {k:30s}: {v:6.2f} GB/s [{status}]")


if __name__ == "__main__":
    main()
