#!/usr/bin/env python3
"""Simulate hybrid linear-attention serving (Qwen3-Next GDN & Kimi Linear KDA): memory crossover, dual pools, checkpoints, and recurrence.

Corresponds to GPU-30 (Linear Attention and KDA: Serving After KV Shrinks).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class HybridAttentionModel:
    name: str
    full_attn_layers: int
    linear_layers: int
    kv_bytes_per_tok_per_full_layer: int
    linear_heads: int
    head_dim: int
    full_baseline_layers: int  # total layers if all layers used full attention


QWEN3_NEXT = HybridAttentionModel(
    name="Qwen3-Next-80B-A3B",
    full_attn_layers=12,
    linear_layers=36,
    # 2 kv_heads * 2 (K,V) * 256 head_dim * 2 (BF16) = 2048 B/tok/layer -> 12 * 2048 = 24576 B/tok
    kv_bytes_per_tok_per_full_layer=2 * 2 * 256 * 2,
    linear_heads=32,  # 32 value heads
    head_dim=128,
    full_baseline_layers=48,
)

KIMI_LINEAR = HybridAttentionModel(
    name="Kimi-Linear-48B-A3B",
    full_attn_layers=7,
    linear_layers=20,
    # MLA: (kv_lora_rank=512 + qk_rope_head_dim=64) * 2 (BF16) = 1152 B/tok/layer -> 7 * 1152 = 8064 B/tok
    kv_bytes_per_tok_per_full_layer=576 * 2,
    linear_heads=32,
    head_dim=128,
    full_baseline_layers=27,
)


def kv_bytes_per_token(model: HybridAttentionModel) -> int:
    """Hybrid model KV cache bytes per token (only full-attention layers store KV)."""
    return model.full_attn_layers * model.kv_bytes_per_tok_per_full_layer


def baseline_full_kv_bytes_per_token(model: HybridAttentionModel) -> int:
    """KV bytes per token if every layer used the model's full-attention mechanism."""
    return model.full_baseline_layers * model.kv_bytes_per_tok_per_full_layer


def state_bytes_per_request(model: HybridAttentionModel, state_dtype_bytes: int = 4) -> int:
    """Fixed recurrent state size per request: linear_layers * linear_heads * d * d * state_dtype_bytes."""
    return model.linear_layers * model.linear_heads * model.head_dim * model.head_dim * state_dtype_bytes


def crossover_context_tokens(model: HybridAttentionModel, state_dtype_bytes: int = 4) -> float:
    """Context length L* where full-attention KV equals fixed recurrent state size."""
    return state_bytes_per_request(model, state_dtype_bytes) / kv_bytes_per_token(model)


def request_memory_comparison(
    model: HybridAttentionModel,
    ctx: int,
    state_dtype_bytes: int = 4,
) -> dict:
    """Compare hybrid (KV + fixed state) against all-full-attention baseline at context length ctx."""
    kv_b = kv_bytes_per_token(model) * ctx
    st_b = state_bytes_per_request(model, state_dtype_bytes)
    total_b = kv_b + st_b
    full_b = baseline_full_kv_bytes_per_token(model) * ctx
    savings_pct = ((full_b - total_b) / full_b) * 100.0
    return {
        "ctx": ctx,
        "kv_gb": kv_b / 1e9,
        "state_mb": st_b / 1e6,
        "total_gb": total_b / 1e9,
        "full_baseline_gb": full_b / 1e9,
        "savings_pct": savings_pct,
        "state_dominant": st_b > kv_b,
    }


def checkpoint_memory_gb(
    model: HybridAttentionModel,
    ctx: int,
    track_interval: int,
    state_dtype_bytes: int = 4,
) -> dict:
    """Compute state checkpoint memory when saving snapshots every track_interval tokens vs KV size."""
    if track_interval <= 0:
        raise ValueError("track_interval must be positive")
    num_ckpts = ctx // track_interval
    ckpt_gb = (num_ckpts * state_bytes_per_request(model, state_dtype_bytes)) / 1e9
    kv_gb = (kv_bytes_per_token(model) * ctx) / 1e9
    return {
        "track_interval": track_interval,
        "num_checkpoints": num_ckpts,
        "checkpoint_gb": ckpt_gb,
        "kv_gb": kv_gb,
        "ckpt_to_kv_ratio": ckpt_gb / kv_gb if kv_gb > 0 else 0.0,
    }


def dual_pool_capacity(
    model: HybridAttentionModel,
    cache_budget_gb: float = 40.0,
    mamba_full_memory_ratio: float = 0.9,
    state_dtype_bytes: int = 4,
    extra_buffer_mult: float = 1.0,
) -> dict:
    """SGLang dual-pool allocation: state_pool / kv_pool = mamba_full_memory_ratio."""
    if mamba_full_memory_ratio <= 0.0 or extra_buffer_mult <= 0.0:
        raise ValueError("ratios must be positive")
    state_pool_gb = cache_budget_gb * (mamba_full_memory_ratio / (1.0 + mamba_full_memory_ratio))
    kv_pool_gb = cache_budget_gb - state_pool_gb

    eff_state_b = state_bytes_per_request(model, state_dtype_bytes) * extra_buffer_mult
    max_reqs_state = int((state_pool_gb * 1e9) // eff_state_b)
    max_tokens_kv = int((kv_pool_gb * 1e9) // kv_bytes_per_token(model))
    balanced_ctx = max_tokens_kv / max_reqs_state if max_reqs_state > 0 else float("inf")
    return {
        "state_pool_gb": state_pool_gb,
        "kv_pool_gb": kv_pool_gb,
        "max_reqs_state": max_reqs_state,
        "max_tokens_kv": max_tokens_kv,
        "balanced_avg_ctx": balanced_ctx,
    }


def optimal_pool_ratio_for_ctx(
    model: HybridAttentionModel,
    avg_ctx: float,
    state_dtype_bytes: int = 4,
    extra_buffer_mult: float = 1.0,
) -> float:
    """Ratio state_pool / kv_pool that saturates both pools simultaneously at avg_ctx."""
    eff_state_b = state_bytes_per_request(model, state_dtype_bytes) * extra_buffer_mult
    return eff_state_b / (avg_ctx * kv_bytes_per_token(model))


def gated_delta_recurrence_step(
    state: list[list[float]],
    k: Sequence[float],
    v: Sequence[float],
    alpha: float | Sequence[float],
    beta: float,
) -> list[list[float]]:
    """Single-head Gated DeltaNet (scalar alpha) or KDA (per-channel alpha vector) state update.

    GDN: S_t = S_{t-1} @ (alpha * (I - beta * k k^T)) + beta * v k^T
    KDA: S_t = S_{t-1} @ (Diag(alpha) @ (I - beta * k k^T)) + beta * v k^T
    """
    d = len(state)
    if isinstance(alpha, (int, float)):
        alpha_vec = [float(alpha)] * d
    else:
        alpha_vec = [float(a) for a in alpha]
    # Compute S_{t-1} @ k (length d)
    sk = [sum(state[r][c] * k[c] for c in range(d)) for r in range(d)]
    # Update: new_S[r][c] = (state[r][c] - beta * sk[r] * k[c]) * alpha_vec[c] + beta * v[r] * k[c]
    # Note: for right-multiplication by Diag(alpha) @ (I - beta k k^T), apply Diag(alpha) then Householder:
    # Let M = S_{t-1} @ Diag(alpha), then M_k = M @ k, new_S = M - beta * M_k k^T + beta * v k^T
    m_mat = [[state[r][c] * alpha_vec[c] for c in range(d)] for r in range(d)]
    mk = [sum(m_mat[r][c] * k[c] for c in range(d)) for r in range(d)]
    return [
        [m_mat[r][c] + beta * (v[r] - mk[r]) * k[c] for c in range(d)]
        for r in range(d)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="GPU-30 Hybrid Linear Attention Serving Simulator")
    parser.add_argument("--cache-gb", type=float, default=40.0, help="GPU cache budget (GB) for dual-pool model")
    parser.add_argument("--pool-ratio", type=float, default=0.9, help="SGLang mamba-full-memory-ratio")
    args = parser.parse_args()

    print("=== 1. Full Attention vs Hybrid Linear Attention Memory Ledger ===")
    llama70b_1m_gb = (327680 * 1048576) / 1e9
    print(f"Llama-3-70B full GQA @ 1M ctx : {llama70b_1m_gb:.2f} GB/req (327680 B/tok)")

    for m, ctxs in (
        (QWEN3_NEXT, (4096, 32768, 262144)),
        (KIMI_LINEAR, (4096, 131072, 1048576)),
    ):
        kv_tok = kv_bytes_per_token(m)
        st_fp32 = state_bytes_per_request(m, 4) / 1e6
        st_bf16 = state_bytes_per_request(m, 2) / 1e6
        xover_fp32 = crossover_context_tokens(m, 4)
        xover_bf16 = crossover_context_tokens(m, 2)
        print(
            f"\n{m.name} ({m.linear_layers} linear + {m.full_attn_layers} full): "
            f"KV={kv_tok} B/tok ({kv_tok / baseline_full_kv_bytes_per_token(m) * 100:.1f}% of full)"
        )
        print(f"  State/req: FP32={st_fp32:.1f} MB (KV=State @ {xover_fp32:.0f} tok), BF16={st_bf16:.1f} MB (@ {xover_bf16:.0f} tok)")
        print(f"  {'Ctx':>8} {'KV(GB)':>8} {'Total(GB)':>10} {'FullBase(GB)':>13} {'Savings':>9} {'Dominant'}")
        for ctx in ctxs:
            r = request_memory_comparison(m, ctx, state_dtype_bytes=4)
            dom = "state" if r["state_dominant"] else "kv"
            print(
                f"  {ctx:8d} {r['kv_gb']:8.3f} {r['total_gb']:10.3f} "
                f"{r['full_baseline_gb']:13.3f} {r['savings_pct']:8.1f}% {dom}"
            )

    print("\n=== 2. State Checkpoint Overhead (Qwen3-Next FP32, ctx=32768) ===")
    for interval in (256, 1024, 4096, 32768):
        ck = checkpoint_memory_gb(QWEN3_NEXT, 32768, interval, state_dtype_bytes=4)
        print(
            f"  interval={interval:5d} -> {ck['num_checkpoints']:3d} ckpts, "
            f"{ck['checkpoint_gb']:6.2f} GB ({ck['ckpt_to_kv_ratio']:5.1f}x KV)"
        )

    print(f"\n=== 3. Dual-Pool Concurrency (Qwen3-Next FP32, budget={args.cache_gb:.0f} GB, ratio={args.pool_ratio:.2f}) ===")
    for label, mult in (
        ("no_buffer (1.00x)", 1.0),
        ("spec 4-tok extra_buffer (1.16x)", 1.16),
        ("non-spec extra_buffer (2.00x)", 2.0),
    ):
        dp = dual_pool_capacity(QWEN3_NEXT, args.cache_gb, args.pool_ratio, 4, extra_buffer_mult=mult)
        print(
            f"  {label:32s}: state={dp['state_pool_gb']:.2f} GB ({dp['max_reqs_state']:3d} reqs), "
            f"kv={dp['kv_pool_gb']:.2f} GB ({dp['max_tokens_kv']:,} tok) -> balanced @ {dp['balanced_avg_ctx']:.0f} tok/req"
        )
    print(f"  Optimal pool ratio for avg_ctx=16384 : {optimal_pool_ratio_for_ctx(QWEN3_NEXT, 16384):.3f}")


if __name__ == "__main__":
    main()
