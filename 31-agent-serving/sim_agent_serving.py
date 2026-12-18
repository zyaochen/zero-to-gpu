#!/usr/bin/env python3
"""Simulate Agent workload serving: session KV keep-vs-drop break-even, host offload, TTL eviction cost, and compaction.

Corresponds to GPU-31 (Agent Workload Serving: Session Primitives and Constrained Decoding).
"""

from __future__ import annotations

import argparse
import math
import os
import random
import sys
from dataclasses import dataclass

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
from specs import get as get_gpu  # noqa: E402


@dataclass(frozen=True)
class AgentModelSpec:
    name: str
    params_b: float
    layers: int
    d_model: int
    kv_heads: int
    head_dim: int = 128
    dtype_bytes: int = 2  # BF16


MODELS = {
    "llama3-8b": AgentModelSpec("Llama-3-8B", 8.03, 32, 4096, 8),
    "llama3-70b": AgentModelSpec("Llama-3-70B", 70.6, 80, 8192, 8),
}


def session_kv_gb(spec: AgentModelSpec, ctx: int) -> float:
    """Total KV cache size (decimal GB) for a session at context length ctx."""
    b_per_tok = spec.layers * spec.kv_heads * spec.head_dim * 2 * spec.dtype_bytes
    return (b_per_tok * ctx) / 1e9


def prefill_recompute_sec(
    spec: AgentModelSpec,
    ctx: int,
    num_gpus: int = 8,
    gpu_bf16_tflops: float = 989.5,
    mfu: float = 0.5,
) -> dict:
    """Full-context prefill recompute FLOPs (linear + causal attention) and wall time on num_gpus."""
    linear_flops = 2.0 * (spec.params_b * 1e9) * ctx
    causal_attn_flops = 2.0 * spec.layers * spec.d_model * (ctx ** 2)
    total_flops = linear_flops + causal_attn_flops
    eff_flops_s = num_gpus * gpu_bf16_tflops * 1e12 * mfu
    return {
        "linear_pflop": linear_flops / 1e15,
        "attn_pflop": causal_attn_flops / 1e15,
        "total_pflop": total_flops / 1e15,
        "recompute_s": total_flops / eff_flops_s,
    }


def keep_vs_drop_breakeven(
    spec: AgentModelSpec,
    ctx: int,
    num_gpus: int = 8,
    gpu_key: str = "h100-sxm",
    gpu_bf16_tflops: float = 989.5,
    mfu: float = 0.5,
    pcie_unidir_gbs: float = 64.0,
) -> dict:
    """Compute keep-vs-drop idle break-even time and host-RAM reload speedup vs recompute."""
    g = get_gpu(gpu_key)
    kv_gb = session_kv_gb(spec, ctx)
    total_hbm_gb = num_gpus * g.hbm_gb
    hbm_share = kv_gb / total_hbm_gb
    recomp = prefill_recompute_sec(spec, ctx, num_gpus=num_gpus, gpu_bf16_tflops=gpu_bf16_tflops, mfu=mfu)
    breakeven_s = recomp["recompute_s"] / hbm_share
    reload_s = kv_gb / (num_gpus * pcie_unidir_gbs)
    return {
        "ctx": ctx,
        "kv_gb": kv_gb,
        "hbm_share_pct": hbm_share * 100.0,
        "total_pflop": recomp["total_pflop"],
        "recompute_s": recomp["recompute_s"],
        "breakeven_s": breakeven_s,
        "breakeven_min": breakeven_s / 60.0,
        "reload_s": reload_s,
        "reload_speedup": recomp["recompute_s"] / reload_s,
    }


def step_cache_pricing(
    ctx_tokens: int,
    out_tokens: int,
    read_usd_1m: float = 0.5,
    write_5m_usd_1m: float = 6.25,
    out_usd_1m: float = 25.0,
) -> dict:
    """Compare one agent step cost on prompt-cache hit vs post-eviction full rewrite (Opus 4.6 pricing)."""
    hit_usd = (ctx_tokens * read_usd_1m + out_tokens * out_usd_1m) / 1e6
    evict_usd = (ctx_tokens * write_5m_usd_1m + out_tokens * out_usd_1m) / 1e6
    return {
        "hit_usd": hit_usd,
        "evict_usd": evict_usd,
        "evict_to_hit_ratio": evict_usd / hit_usd,
    }


def ttl_upgrade_breakeven_evictions(
    write_short_mult: float = 1.25,
    write_long_mult: float = 2.0,
    read_mult: float = 0.10,
) -> float:
    """Minimum expected avoided evictions per prefix write for 1h TTL to beat 5m TTL."""
    extra_write = write_long_mult - write_short_mult
    saved_per_eviction = write_short_mult - read_mult
    return extra_write / saved_per_eviction


def simulate_trajectory_ttl_cost(
    num_sessions: int = 200,
    turns: int = 20,
    initial_prompt_tokens: int = 20_000,
    delta_tokens_per_turn: int = 2_000,
    output_tokens_per_turn: int = 200,
    ttl_sec: float = 300.0,
    write_mult: float = 1.25,
    read_mult: float = 0.10,
    base_in_usd_1m: float = 5.0,
    out_usd_1m: float = 25.0,
    long_gap_prob: float = 0.15,
    seed: int = 42,
) -> dict:
    """Deterministic multi-turn trajectory replay comparing fixed-TTL eviction rate and rewrite cost share."""
    rng = random.Random(seed)
    evicted_sessions = 0
    total_evictions = 0
    cost_rewrite = 0.0
    cost_normal_write = 0.0
    cost_read = 0.0
    cost_out = 0.0

    for _ in range(num_sessions):
        ctx = initial_prompt_tokens
        had_eviction = False
        # Turn 0: initial prefix write + output
        cost_normal_write += (ctx * base_in_usd_1m * write_mult) / 1e6
        cost_out += (output_tokens_per_turn * out_usd_1m) / 1e6

        for _ in range(1, turns):
            # Mix of quick tool calls (15-90s) and human/long-tool pauses (180-900s)
            if rng.random() < long_gap_prob:
                gap_s = rng.uniform(180.0, 900.0)
            else:
                gap_s = rng.uniform(15.0, 90.0)

            if gap_s > ttl_sec:
                had_eviction = True
                total_evictions += 1
                # Full existing prefix must be rewritten; new delta also written
                cost_rewrite += (ctx * base_in_usd_1m * write_mult) / 1e6
                cost_normal_write += (delta_tokens_per_turn * base_in_usd_1m * write_mult) / 1e6
            else:
                cost_read += (ctx * base_in_usd_1m * read_mult) / 1e6
                cost_normal_write += (delta_tokens_per_turn * base_in_usd_1m * write_mult) / 1e6

            cost_out += (output_tokens_per_turn * out_usd_1m) / 1e6
            ctx += delta_tokens_per_turn

        if had_eviction:
            evicted_sessions += 1

    total_cost = cost_rewrite + cost_normal_write + cost_read + cost_out
    return {
        "ttl_sec": ttl_sec,
        "evicted_session_pct": (evicted_sessions / num_sessions) * 100.0,
        "total_evictions": total_evictions,
        "rewrite_cost_usd": cost_rewrite,
        "total_cost_usd": total_cost,
        "rewrite_share_pct": (cost_rewrite / total_cost) * 100.0,
    }


def prompt_cache_keys_needed(rpm: float, max_rpm_per_key: float = 15.0) -> int:
    """OpenAI prompt-caching sharding rule (~15 req/min per prompt_cache_key)."""
    return max(1, math.ceil(rpm / max_rpm_per_key))


def compaction_summary(
    spec: AgentModelSpec,
    ctx_before: int = 166_721,
    reduction_frac: float = 0.70,
    compaction_latency_s: float = 156.0,
    compaction_out_tokens: int = 5_000,
) -> dict:
    """Quantify KV reduction and per-output-token latency of an Agent context compaction step."""
    ctx_after = int(round(ctx_before * (1.0 - reduction_frac)))
    kv_before = session_kv_gb(spec, ctx_before)
    kv_after = session_kv_gb(spec, ctx_after)
    return {
        "ctx_before": ctx_before,
        "ctx_after": ctx_after,
        "kv_before_gb": kv_before,
        "kv_after_gb": kv_after,
        "ms_per_compaction_out_tok": (compaction_latency_s / compaction_out_tokens) * 1000.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="GPU-31 Agent Workload Serving Simulator")
    parser.add_argument("--ctx", type=int, default=166721, help="Agent context length (default: AgentSysBench step 261)")
    parser.add_argument("--out", type=int, default=151, help="Agent output tokens at this step")
    parser.add_argument("--mfu", type=float, default=0.5, help="Assumed prefill MFU")
    args = parser.parse_args()

    m70 = MODELS["llama3-70b"]
    m8 = MODELS["llama3-8b"]
    print(f"=== 1. Agent Session KV, Keep-vs-Drop Break-Even & Host Offload (8x H100, MFU={args.mfu:.2f}) ===")
    print(f"Input/Output ratio @ step 261 : {args.ctx}/{args.out} = {args.ctx / args.out:.1f}x")
    print(f"{'Model':12} {'Ctx':>7} {'KV(GB)':>7} {'HBM%':>6} {'Recomp(s)':>10} {'BreakEven':>11} {'Reload(s)':>10} {'Speedup':>8}")
    for spec, ctx in ((m8, args.ctx), (m70, 32768), (m70, 65536), (m70, args.ctx)):
        r = keep_vs_drop_breakeven(spec, ctx, mfu=args.mfu)
        print(
            f"{spec.name:12} {ctx:7d} {r['kv_gb']:7.1f} {r['hbm_share_pct']:5.1f}% "
            f"{r['recompute_s']:10.2f} {r['breakeven_s']:6.0f}s ({r['breakeven_min']:3.1f}m) "
            f"{r['reload_s']:9.3f}s {r['reload_speedup']:7.0f}x"
        )

    print("\n=== 2. Prompt Cache Eviction Economics & TTL Replay ===")
    sc = step_cache_pricing(args.ctx, args.out)
    be_evict = ttl_upgrade_breakeven_evictions()
    print(
        f"Step 261 (Opus 4.6 pricing)   : hit ${sc['hit_usd']:.3f} vs evicted ${sc['evict_usd']:.2f} "
        f"({sc['evict_to_hit_ratio']:.1f}x); 1h TTL break-even = {be_evict:.2f} avoided evictions"
    )
    sim_5m = simulate_trajectory_ttl_cost(ttl_sec=300.0, write_mult=1.25)
    sim_1h = simulate_trajectory_ttl_cost(ttl_sec=3600.0, write_mult=2.0)
    print(
        f"Replay 5-min TTL (1.25x wr)   : {sim_5m['evicted_session_pct']:.1f}% sessions evicted, "
        f"rewrite share {sim_5m['rewrite_share_pct']:.1f}%, total ${sim_5m['total_cost_usd']:.2f}"
    )
    print(
        f"Replay 1-hr  TTL (2.00x wr)   : {sim_1h['evicted_session_pct']:.1f}% sessions evicted, "
        f"rewrite share {sim_1h['rewrite_share_pct']:.1f}%, total ${sim_1h['total_cost_usd']:.2f}"
    )

    print("\n=== 3. Routing Key Sharding & Context Compaction ===")
    print(f"OpenAI prompt_cache_key rule  : 600 req/min -> {prompt_cache_keys_needed(600)} keys (15 req/min/key)")
    comp = compaction_summary(m70, args.ctx)
    print(
        f"70% compaction (step 261)     : {comp['ctx_before']:,} -> {comp['ctx_after']:,} tok, "
        f"KV {comp['kv_before_gb']:.1f} -> {comp['kv_after_gb']:.1f} GB "
        f"(156s / 5K out = {comp['ms_per_compaction_out_tok']:.1f} ms/out tok)"
    )


if __name__ == "__main__":
    main()
