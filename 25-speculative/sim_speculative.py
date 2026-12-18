#!/usr/bin/env python3
"""Simulate speculative decoding: roofline headroom, lossless rejection sampling, alpha-K speedup, and batch collapse.

Corresponds to GPU-25 (Speculative Decoding: alpha-K and the MTP / EAGLE lineage).
"""

from __future__ import annotations

import argparse
import math
import os
import random
import sys
from dataclasses import dataclass
from typing import Sequence

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
from specs import get as get_gpu  # noqa: E402


@dataclass(frozen=True)
class DecodeModel:
    name: str = "Llama-3-70B"
    params_b: float = 70.6
    tp: int = 8
    w_bytes: float = 2.0  # BF16
    kv_bytes_per_tok_per_gpu: int = 40960  # 80L * 8 kv_heads * 128 * 2 * 2 / 8


def decode_verify_intensity(
    model: DecodeModel,
    batch: int,
    k_draft: int = 0,
    ctx: int = 4096,
    gpu_key: str = "h100-sxm",
) -> dict:
    """Compute weight-read lower bound and arithmetic intensity for verifying (K + 1) tokens per request."""
    g = get_gpu(gpu_key)
    tokens = batch * (k_draft + 1)
    params_per_gpu = (model.params_b * 1e9) / model.tp
    weight_bytes = params_per_gpu * model.w_bytes
    kv_bytes = batch * ctx * model.kv_bytes_per_tok_per_gpu
    flops = 2.0 * params_per_gpu * tokens
    weight_only_intensity = flops / weight_bytes
    total_intensity = flops / (weight_bytes + kv_bytes)
    t_weight_ms = (weight_bytes / (g.hbm_tbs * 1e12)) * 1000.0
    t_mem_ms = ((weight_bytes + kv_bytes) / (g.hbm_tbs * 1e12)) * 1000.0
    t_compute_ms = (flops / (g.bf16_tflops * 1e12)) * 1000.0
    return {
        "gpu": g.name,
        "batch": batch,
        "k_draft": k_draft,
        "tokens_verified": tokens,
        "weight_gb_per_gpu": weight_bytes / 1e9,
        "t_weight_ms": t_weight_ms,
        "t_mem_ms": t_mem_ms,
        "t_compute_ms": t_compute_ms,
        "weight_intensity": weight_only_intensity,
        "total_intensity": total_intensity,
        "ridge": g.ridge("bf16"),
    }


def analytical_acceptance_rate(p: Sequence[float], q: Sequence[float]) -> float:
    """Expected acceptance probability alpha = sum_x min(p(x), q(x)) (Leviathan et al., 2023)."""
    if len(p) != len(q):
        raise ValueError("p and q must have the same length")
    return sum(min(px, qx) for px, qx in zip(p, q))


def analytical_output_distribution(p: Sequence[float], q: Sequence[float]) -> list[float]:
    """Exact output distribution of modified rejection sampling; analytically equals p."""
    alpha = analytical_acceptance_rate(p, q)
    residual = [max(0.0, px - qx) for px, qx in zip(p, q)]
    res_sum = sum(residual)
    out = []
    for px, qx, rx in zip(p, q, residual):
        # P(draft=x and accepted) = q(x) * min(1, p(x)/q(x)) = min(p(x), q(x))
        p_accept = min(px, qx)
        # P(rejected and resampled=x) = (1 - alpha) * rx / res_sum
        p_resample = (1.0 - alpha) * (rx / res_sum) if res_sum > 0.0 else 0.0
        out.append(p_accept + p_resample)
    return out


def _sample_categorical(probs: Sequence[float], rng: random.Random) -> int:
    u = rng.random()
    acc = 0.0
    for idx, prob in enumerate(probs):
        acc += prob
        if u <= acc:
            return idx
    return len(probs) - 1


def simulate_rejection_sampling(
    p: Sequence[float],
    q: Sequence[float],
    trials: int = 200_000,
    seed: int = 42,
) -> dict:
    """Monte Carlo verification that modified rejection sampling recovers target distribution p."""
    rng = random.Random(seed)
    residual = [max(0.0, px - qx) for px, qx in zip(p, q)]
    res_sum = sum(residual)
    p_prime = [rx / res_sum for rx in residual] if res_sum > 0.0 else list(p)

    counts = [0] * len(p)
    accepted = 0
    for _ in range(trials):
        x = _sample_categorical(q, rng)
        accept_prob = 1.0 if q[x] <= p[x] else p[x] / q[x]
        if rng.random() < accept_prob:
            counts[x] += 1
            accepted += 1
        else:
            y = _sample_categorical(p_prime, rng)
            counts[y] += 1

    emp = [c / trials for c in counts]
    tv_distance = 0.5 * sum(abs(e - px) for e, px in zip(emp, p))
    return {
        "trials": trials,
        "empirical_alpha": accepted / trials,
        "analytical_alpha": analytical_acceptance_rate(p, q),
        "empirical_dist": emp,
        "target_dist": list(p),
        "tv_distance": tv_distance,
    }


def expected_tokens_const_alpha(alpha: float, k: int) -> float:
    """E[accepted + bonus] = (1 - alpha^(K+1)) / (1 - alpha) for constant per-position alpha."""
    if k < 0:
        raise ValueError("k must be non-negative")
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("alpha must lie in [0, 1]")
    if math.isclose(alpha, 1.0, rel_tol=0.0, abs_tol=1e-12):
        return float(k + 1)
    return (1.0 - alpha ** (k + 1)) / (1.0 - alpha)


def expected_tokens_positional(alphas: Sequence[float]) -> float:
    """E[tokens] = 1 + sum_{j=1..K} prod_{i=0..j-1} alpha_i for position-dependent alpha_i."""
    total = 1.0
    prefix_prob = 1.0
    for a in alphas:
        if not (0.0 <= a <= 1.0):
            raise ValueError("each alpha_i must lie in [0, 1]")
        prefix_prob *= a
        total += prefix_prob
    return total


def speculative_speedup(alpha: float, k: int, c: float) -> float:
    """Leviathan et al. Theorem 3.8 wall-time speedup: E[tokens] / (K * c + 1)."""
    if c < 0.0:
        raise ValueError("c must be non-negative")
    return expected_tokens_const_alpha(alpha, k) / (k * c + 1.0)


def optimal_k_const_alpha(alpha: float, c: float, k_max: int = 16) -> tuple[int, float]:
    """Find K in [1, k_max] maximizing speculative_speedup(alpha, K, c)."""
    best_k = 1
    best_s = speculative_speedup(alpha, 1, c)
    for k in range(2, k_max + 1):
        s = speculative_speedup(alpha, k, c)
        if s > best_s:
            best_k, best_s = k, s
    return best_k, best_s


def batch_speculative_speedup(
    model: DecodeModel,
    batch: int,
    k: int,
    alpha: float,
    c: float,
    ctx: int = 4096,
    gpu_key: str = "h100-sxm",
    draft_batch_scale: float = 1.0,
) -> dict:
    """Roofline batch-size model showing speedup collapse as verification turns compute-bound.

    Baseline step:  t_base = max(t_mem(B, 1), t_comp(B, 1))
    Speculative step:
      t_verify = max(t_mem(B, K+1), t_comp(B, K+1))
      t_draft  = K * c * t_base * (1 + draft_batch_scale * (B / ridge_tokens))
      speedup  = E[tokens] * t_base / (t_verify + t_draft)
    """
    g = get_gpu(gpu_key)
    base = decode_verify_intensity(model, batch=batch, k_draft=0, ctx=ctx, gpu_key=gpu_key)
    ver = decode_verify_intensity(model, batch=batch, k_draft=k, ctx=ctx, gpu_key=gpu_key)

    t_base_ms = max(base["t_mem_ms"], base["t_compute_ms"])
    t_verify_ms = max(ver["t_mem_ms"], ver["t_compute_ms"])
    # Draft steps also experience compute/KV overhead growth as batch approaches the ridge point
    ridge_tokens = g.ridge("bf16") * model.w_bytes / 2.0
    t_draft_ms = k * c * t_base_ms * (1.0 + draft_batch_scale * (batch / ridge_tokens))
    t_spec_ms = t_verify_ms + t_draft_ms

    e_tok = expected_tokens_const_alpha(alpha, k)
    speedup = (e_tok * t_base_ms) / t_spec_ms
    verify_bound = "compute" if ver["t_compute_ms"] >= ver["t_mem_ms"] else "memory"
    return {
        "batch": batch,
        "k": k,
        "e_tokens": e_tok,
        "t_base_ms": t_base_ms,
        "t_verify_ms": t_verify_ms,
        "t_draft_ms": t_draft_ms,
        "t_spec_ms": t_spec_ms,
        "speedup": speedup,
        "verify_intensity": ver["total_intensity"],
        "verify_bound": verify_bound,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="GPU-25 Speculative Decoding Simulator")
    parser.add_argument("--gpu", default="h100-sxm", help="GPU key in common/specs.py")
    parser.add_argument("--alpha", type=float, default=0.85, help="Per-position acceptance rate")
    parser.add_argument("--c", type=float, default=0.05, help="Draft-to-target step time ratio")
    parser.add_argument("--k-max", type=int, default=8, help="Max draft length K to sweep")
    parser.add_argument("--ctx", type=int, default=512, help="Context length for batch sweep (default: 512, MT-Bench)")
    parser.add_argument("--decay", type=float, default=0.90, help="Positional alpha decay factor")
    args = parser.parse_args()

    model = DecodeModel()
    print(f"=== 1. Decode Roofline Headroom ({model.name}, TP={model.tp}, {args.gpu}) ===")
    print(f"{'Batch':>5} {'K':>3} {'Tokens':>6} {'t_W(ms)':>8} {'I_W(F/B)':>9} {'Ridge':>7}")
    for b, k in ((1, 0), (1, 3), (1, 7), (64, 0), (64, 5)):
        r = decode_verify_intensity(model, batch=b, k_draft=k, ctx=args.ctx, gpu_key=args.gpu)
        print(
            f"{b:5d} {k:3d} {r['tokens_verified']:6d} {r['t_weight_ms']:8.2f} "
            f"{r['weight_intensity']:9.1f} {r['ridge']:7.1f}"
        )

    print("\n=== 2. Lossless Rejection Sampling Verification (200k trials, seed=42) ===")
    p = [0.40, 0.30, 0.15, 0.10, 0.05]
    q = [0.25, 0.35, 0.20, 0.10, 0.10]
    mc = simulate_rejection_sampling(p, q, trials=200_000, seed=42)
    print(f"Analytical alpha = {mc['analytical_alpha']:.4f}, Empirical alpha = {mc['empirical_alpha']:.4f}")
    print(f"Target p         = {[round(x, 4) for x in mc['target_dist']]}")
    print(f"Empirical output = {[round(x, 4) for x in mc['empirical_dist']]}")
    print(f"Total variation distance = {mc['tv_distance']:.5f}")

    print(f"\n=== 3. alpha-K Speedup Ledger (c = {args.c:.2f}) ===")
    print(f"{'K':>3} {'E[tok](0.85)':>13} {'S(0.85)':>9} {'E[tok](0.90)':>13} {'S(0.90)':>9} {'S(decay)':>9}")
    for k in range(1, args.k_max + 1):
        e85 = expected_tokens_const_alpha(0.85, k)
        s85 = speculative_speedup(0.85, k, args.c)
        e90 = expected_tokens_const_alpha(0.90, k)
        s90 = speculative_speedup(0.90, k, args.c)
        alphas_dec = [args.alpha * (args.decay ** i) for i in range(k)]
        s_dec = expected_tokens_positional(alphas_dec) / (k * args.c + 1.0)
        print(f"{k:3d} {e85:13.2f} {s85:8.2f}x {e90:13.2f} {s90:8.2f}x {s_dec:8.2f}x")
    k_opt, s_opt = optimal_k_const_alpha(args.alpha, args.c, k_max=16)
    print(
        f"Asymptote 1/(1-0.85) = {1 / 0.15:.2f}, 1/(1-0.90) = {1 / 0.10:.2f}; "
        f"DeepSeek-V3 MTP (K=1, alpha=0.85..0.90) -> {expected_tokens_const_alpha(0.85, 1):.2f}..{expected_tokens_const_alpha(0.90, 1):.2f} tok/step"
    )
    print(f"Optimal K* at alpha={args.alpha:.2f}, c={args.c:.2f} -> K*={k_opt} ({s_opt:.2f}x)")

    print(f"\n=== 4. Batch-Size Collapse Sweep (K=5, alpha={args.alpha:.2f}, c={args.c:.2f}, ctx={args.ctx}) ===")
    print(f"{'Batch':>5} {'t_base(ms)':>10} {'t_spec(ms)':>10} {'I_ver':>7} {'Bound':>8} {'Speedup':>8}")
    for b in (1, 8, 32, 64, 128, 256, 512):
        r = batch_speculative_speedup(model, batch=b, k=5, alpha=args.alpha, c=args.c, ctx=args.ctx, gpu_key=args.gpu)
        print(
            f"{b:5d} {r['t_base_ms']:10.2f} {r['t_spec_ms']:10.2f} "
            f"{r['verify_intensity']:7.1f} {r['verify_bound']:>8} {r['speedup']:7.2f}x"
        )


if __name__ == "__main__":
    main()
