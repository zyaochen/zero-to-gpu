#!/usr/bin/env python3
"""Simulate Rubin-era hardware normalization, NVFP4 byte savings, and DeepSeek-V3 decode step breakdown (GB300 vs Rubin).

Corresponds to GPU-32 (Rubin Era and Dynamo Inference: Time Ledger After Blackwell).
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
from specs import get as get_gpu  # noqa: E402


DTYPE_BITS = {
    "bf16": 16.0,
    "fp16": 16.0,
    "fp8": 8.0,
    "nvfp4": 4.5,  # 4-bit payload + 8-bit E4M3 scale per 16 elements
}


def nvfp4_effective_bits(block_size: int = 16, scale_bits: int = 8) -> float:
    """Average bits per value for micro-block FP4: 4 + scale_bits / block_size."""
    return 4.0 + scale_bits / block_size


def normalize_rack_spec(
    rack_tflops_or_pflops: float,
    num_gpus: int,
    is_sparse: bool,
) -> float:
    """Normalize vendor rack/superchip spec to per-GPU dense compute."""
    per_gpu = rack_tflops_or_pflops / num_gpus
    return per_gpu / 2.0 if is_sparse else per_gpu


def gpu_ridge_table(gpu_keys: tuple[str, ...] = ("h100-sxm", "gb300", "rubin")) -> list[dict]:
    """Return normalized per-GPU dense compute, HBM, unidirectional NVLink, and ridge points."""
    rows = []
    for k in gpu_keys:
        g = get_gpu(k)
        rows.append(
            {
                "key": k,
                "name": g.name,
                "hbm_gb": g.hbm_gb,
                "hbm_tbs": g.hbm_tbs,
                "nvlink_unidir_tbs": (g.nvlink_gbs / 2.0) / 1000.0,
                "bf16_tflops": g.bf16_tflops,
                "fp8_tflops": g.fp8_tflops,
                "fp4_tflops": g.fp4_tflops,
                "ridge_bf16": g.ridge("bf16"),
                "ridge_fp8": g.ridge("fp8"),
                "ridge_fp4": g.ridge("fp4"),
            }
        )
    return rows


@dataclass(frozen=True)
class DeepSeekV3Config:
    total_params_b: float = 671.0
    active_params_b: float = 37.0
    total_layers: int = 61
    dense_layers: int = 3
    moe_layers: int = 58
    hidden_size: int = 7168
    routed_experts: int = 256
    top_k: int = 8
    mla_kv_elements: int = 576  # kv_lora_rank(512) + qk_rope_head_dim(64)


def mla_kv_bytes_per_token(cfg: DeepSeekV3Config, kv_dtype: str = "bf16") -> float:
    """MLA KV cache bytes per token across all layers."""
    return cfg.total_layers * cfg.mla_kv_elements * (DTYPE_BITS[kv_dtype] / 8.0)


def decode_step_ledger(
    gpu_key: str,
    cfg: DeepSeekV3Config = DeepSeekV3Config(),
    rack_gpus: int = 72,
    reqs_per_gpu: int = 64,
    ctx: int = 4096,
    weight_dtype: str = "fp8",
    kv_dtype: str = "bf16",
    dispatch_bytes: int = 1,  # FP8
    combine_bytes: int = 2,   # BF16
) -> dict:
    """DeepSeek-V3 decode step breakdown on an NVL72 rack: W_mem (weight + KV), W_comm (all-to-all), T_compute."""
    g = get_gpu(gpu_key)
    w_bytes_per_param = DTYPE_BITS[weight_dtype] / 8.0
    weight_gb_per_gpu = (cfg.total_params_b * 1e9 * w_bytes_per_param / rack_gpus) / 1e9

    kv_b_per_tok = mla_kv_bytes_per_token(cfg, kv_dtype)
    kv_gb_per_gpu = (reqs_per_gpu * ctx * kv_b_per_tok) / 1e9
    total_mem_gb = weight_gb_per_gpu + kv_gb_per_gpu
    kv_share_pct = (kv_gb_per_gpu / total_mem_gb) * 100.0

    # All-to-all worst-case (all remote): moe_layers * reqs * top_k * hidden * (dispatch + combine)
    a2a_bytes = cfg.moe_layers * reqs_per_gpu * cfg.top_k * cfg.hidden_size * (dispatch_bytes + combine_bytes)
    a2a_mb = a2a_bytes / 1e6

    # Active compute: reqs_per_gpu * 2 * active_params
    compute_tflop = (reqs_per_gpu * 2.0 * cfg.active_params_b * 1e9) / 1e12
    peak_tflops = g.fp4_tflops if (weight_dtype == "nvfp4" and g.fp4_tflops > 0) else g.fp8_tflops
    unidir_nvlink_gbs = g.nvlink_gbs / 2.0

    t_mem_ms = (total_mem_gb / (g.hbm_tbs * 1000.0)) * 1000.0
    t_weight_ms = (weight_gb_per_gpu / (g.hbm_tbs * 1000.0)) * 1000.0
    t_kv_ms = (kv_gb_per_gpu / (g.hbm_tbs * 1000.0)) * 1000.0
    t_comm_ms = (a2a_bytes / (unidir_nvlink_gbs * 1e9)) * 1000.0
    t_comp_ms = (compute_tflop / peak_tflops) * 1000.0

    return {
        "gpu": g.name,
        "weight_dtype": weight_dtype,
        "kv_dtype": kv_dtype,
        "weight_gb_per_gpu": weight_gb_per_gpu,
        "kv_gb_per_gpu": kv_gb_per_gpu,
        "kv_share_pct": kv_share_pct,
        "a2a_mb": a2a_mb,
        "t_weight_ms": t_weight_ms,
        "t_kv_ms": t_kv_ms,
        "t_mem_ms": t_mem_ms,
        "t_comm_ms": t_comm_ms,
        "t_comp_ms": t_comp_ms,
        "comm_to_mem_pct": (t_comm_ms / t_mem_ms) * 100.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="GPU-32 Rubin & Dynamo Time-Ledger Simulator")
    parser.add_argument("--reqs", type=int, default=64, help="Active decode requests per GPU")
    parser.add_argument("--ctx", type=int, default=4096, help="Average context length in tokens")
    args = parser.parse_args()

    print("=== 1. Normalized Per-GPU Dense Specs & Ridge Points (FLOP/B) ===")
    print(f"{'GPU':10} {'HBM(GB)':>7} {'BW(TB/s)':>8} {'NVL_uni':>8} {'BF16_R':>7} {'FP8_R':>7} {'FP4_R':>7}")
    rows = gpu_ridge_table()
    for r in rows:
        fp4_r = f"{r['ridge_fp4']:7.0f}" if r["fp4_tflops"] else "    N/A"
        print(
            f"{r['key']:10} {r['hbm_gb']:7.0f} {r['hbm_tbs']:8.2f} {r['nvlink_unidir_tbs']:7.2f}T "
            f"{r['ridge_bf16']:7.0f} {r['ridge_fp8']:7.0f} {fp4_r}"
        )
    gb300, rubin = rows[1], rows[2]
    print(
        f"Rubin vs GB300 ratios: HBM BW {rubin['hbm_tbs'] / gb300['hbm_tbs']:.2f}x, "
        f"FP8 dense {rubin['fp8_tflops'] / gb300['fp8_tflops']:.2f}x, "
        f"BF16 dense {rubin['bf16_tflops'] / gb300['bf16_tflops']:.2f}x"
    )

    bits_nvfp4 = nvfp4_effective_bits()
    print(
        f"\n=== 2. NVFP4 Byte Accounting ===\n"
        f"Effective width = {bits_nvfp4:.1f} bits/val (+{(bits_nvfp4 / 4.0 - 1) * 100:.1f}% vs naive 4b); "
        f"savings = {16.0 / bits_nvfp4:.2f}x vs FP16, {8.0 / bits_nvfp4:.2f}x vs FP8"
    )

    print(f"\n=== 3. DeepSeek-V3 Decode Step Breakdown (72 GPUs, {args.reqs} req/GPU, ctx={args.ctx}) ===")
    print(f"{'Scenario':28} {'W(GB)':>6} {'KV(GB)':>7} {'KV%':>5} {'Mem(ms)':>8} {'Comm(ms)':>9} {'Comp(ms)':>9} {'Comm/Mem':>9}")
    scenarios = (
        ("GB300  FP8-W + BF16-KV", "gb300", "fp8", "bf16"),
        ("GB300  NVFP4-W + FP8-KV", "gb300", "nvfp4", "fp8"),
        ("Rubin  FP8-W + BF16-KV", "rubin", "fp8", "bf16"),
        ("Rubin  NVFP4-W + BF16-KV", "rubin", "nvfp4", "bf16"),
        ("Rubin  FP8-W + FP8-KV", "rubin", "fp8", "fp8"),
        ("Rubin  NVFP4-W + FP8-KV", "rubin", "nvfp4", "fp8"),
    )
    for label, gk, wd, kvd in scenarios:
        res = decode_step_ledger(gk, reqs_per_gpu=args.reqs, ctx=args.ctx, weight_dtype=wd, kv_dtype=kvd)
        print(
            f"{label:28} {res['weight_gb_per_gpu']:6.2f} {res['kv_gb_per_gpu']:7.2f} {res['kv_share_pct']:4.0f}% "
            f"{res['t_mem_ms']:8.2f} {res['t_comm_ms']:9.2f} {res['t_comp_ms']:9.2f} {res['comm_to_mem_pct']:8.0f}%"
        )

    print("\n=== 4. Context Length Sweep on Rubin (NVFP4-W + FP8-KV, 64 req/GPU) ===")
    for c in (1024, 4096, 16384, 65536):
        res = decode_step_ledger("rubin", reqs_per_gpu=args.reqs, ctx=c, weight_dtype="nvfp4", kv_dtype="fp8")
        print(
            f"  ctx={c:6d}: KV={res['kv_gb_per_gpu']:6.2f} GB ({res['kv_share_pct']:4.1f}% of mem), "
            f"t_mem={res['t_mem_ms']:6.2f} ms, t_comm={res['t_comm_ms']:.2f} ms ({res['comm_to_mem_pct']:4.1f}%)"
        )


if __name__ == "__main__":
    main()
