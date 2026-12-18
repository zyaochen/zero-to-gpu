#!/usr/bin/env python3
"""Simulate SGLang vs vLLM architectural tradeoffs: prefix granularity, chunked prefill TTFT/ITL, CPU overlap, and routing.

Corresponds to GPU-29 (Inference Engine Selection: SGLang vs vLLM).
"""

from __future__ import annotations

import argparse
import math
import os
import random
import sys
from collections import OrderedDict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
from specs import get as get_gpu  # noqa: E402


def prefix_reuse(prefix_len: int, block_size: int) -> dict:
    """Compute reusable tokens and reuse ratio for fixed block-size hashing vs token-level radix (block_size=1)."""
    if prefix_len <= 0 or block_size <= 0:
        raise ValueError("prefix_len and block_size must be positive")
    reused = (prefix_len // block_size) * block_size
    return {
        "prefix_len": prefix_len,
        "block_size": block_size,
        "reused_tokens": reused,
        "wasted_tokens": prefix_len - reused,
        "reuse_ratio": reused / prefix_len,
    }


def chunked_prefill_tradeoff(
    prompt_len: int,
    token_budget: int,
    active_decode_reqs: int = 64,
    decode_step_ms: float = 8.47,
    params_b: float = 70.6,
    tp: int = 8,
    gpu_bf16_tflops: float = 989.5,
    mfu: float = 0.5,
) -> dict:
    """Model mixed chunked-prefill steps on 8x H100 (Llama 3 70B): TTFT vs ITL upper bound."""
    if token_budget <= active_decode_reqs:
        raise ValueError("token_budget must exceed active_decode_reqs")
    prefill_per_step = token_budget - active_decode_reqs
    eff_tflops = tp * gpu_bf16_tflops * mfu
    ms_per_prefill_tok = (2.0 * params_b * 1e9) / (eff_tflops * 1e12) * 1000.0

    full_steps = prompt_len // prefill_per_step
    rem_tokens = prompt_len % prefill_per_step
    total_steps = full_steps + (1 if rem_tokens > 0 else 0)

    full_prefill_ms = prefill_per_step * ms_per_prefill_tok
    full_step_itl_ms = full_prefill_ms + decode_step_ms

    if rem_tokens > 0:
        last_step_ms = rem_tokens * ms_per_prefill_tok + decode_step_ms
        ttft_ms = full_steps * full_step_itl_ms + last_step_ms
    else:
        ttft_ms = full_steps * full_step_itl_ms

    unchunked_prefill_ms = prompt_len * ms_per_prefill_tok
    return {
        "prompt_len": prompt_len,
        "token_budget": token_budget,
        "prefill_per_step": prefill_per_step,
        "steps": total_steps,
        "prefill_chunk_ms": full_prefill_ms,
        "itl_ms": full_step_itl_ms,
        "ttft_ms": ttft_ms,
        "ttft_s": ttft_ms / 1000.0,
        "unchunked_prefill_ms": unchunked_prefill_ms,
    }


def max_budget_for_itl_slo(
    itl_slo_ms: float,
    active_decode_reqs: int = 64,
    decode_step_ms: float = 8.47,
    params_b: float = 70.6,
    tp: int = 8,
    gpu_bf16_tflops: float = 989.5,
    mfu: float = 0.5,
) -> int:
    """Invert the chunked-prefill model to find the largest token budget meeting an ITL SLO."""
    if itl_slo_ms <= decode_step_ms:
        return active_decode_reqs
    eff_tflops = tp * gpu_bf16_tflops * mfu
    ms_per_prefill_tok = (2.0 * params_b * 1e9) / (eff_tflops * 1e12) * 1000.0
    max_prefill_toks = int((itl_slo_ms - decode_step_ms) / ms_per_prefill_tok)
    return active_decode_reqs + max(0, max_prefill_toks)


def cpu_overlap_analysis(t_gpu_ms: float, t_cpu_ms: float) -> dict:
    """Compare serial CPU+GPU scheduling vs overlapped scheduling (SGLang zero-overhead / vLLM V1)."""
    if t_gpu_ms <= 0.0 or t_cpu_ms < 0.0:
        raise ValueError("t_gpu_ms must be positive and t_cpu_ms non-negative")
    t_serial = t_gpu_ms + t_cpu_ms
    t_overlap = max(t_gpu_ms, t_cpu_ms)
    return {
        "t_gpu_ms": t_gpu_ms,
        "t_cpu_ms": t_cpu_ms,
        "t_serial_ms": t_serial,
        "t_overlap_ms": t_overlap,
        "speedup": t_serial / t_overlap,
        "serial_gpu_wait_pct": (t_cpu_ms / t_serial) * 100.0,
    }


def simulate_multi_instance_routing(
    policy: str,
    num_workers: int = 4,
    num_groups: int = 8,
    cache_capacity_groups: int = 2,
    num_requests: int = 800,
    skew_exponent: float = 0.0,
    max_imbalance_ratio: float = 1.5,
    seed: int = 42,
) -> dict:
    """Simulate cluster prefix cache hit rate and worker load balance across routing policies.

    Policies:
      - 'round_robin': cyclic dispatch ignoring prefix affinity
      - 'sticky': deterministic hash(group) % num_workers (pure affinity, risks hotspots under skew)
      - 'cache_aware': route to worker caching the prefix unless worker load exceeds cap, else least-loaded
    """
    if policy not in ("round_robin", "sticky", "cache_aware"):
        raise ValueError(f"unknown policy: {policy}")
    rng = random.Random(seed)
    weights = [(1.0 / ((i + 1) ** skew_exponent)) for i in range(num_groups)]
    total_w = sum(weights)
    cdf = []
    acc = 0.0
    for w in weights:
        acc += w / total_w
        cdf.append(acc)

    def sample_group() -> int:
        u = rng.random()
        for idx, c in enumerate(cdf):
            if u <= c:
                return idx
        return num_groups - 1

    caches: list[OrderedDict[int, bool]] = [OrderedDict() for _ in range(num_workers)]
    loads = [0] * num_workers
    hits = 0

    for req_idx in range(num_requests):
        grp = sample_group()
        if policy == "round_robin":
            w_idx = req_idx % num_workers
        elif policy == "sticky":
            w_idx = grp % num_workers
        else:
            mean_load = (req_idx / num_workers) if req_idx > 0 else 1.0
            cap = max(2.0, mean_load * max_imbalance_ratio)
            candidates = [i for i in range(num_workers) if grp in caches[i] and loads[i] <= cap]
            if candidates:
                w_idx = min(candidates, key=lambda i: loads[i])
            else:
                w_idx = min(range(num_workers), key=lambda i: loads[i])

        loads[w_idx] += 1
        cache = caches[w_idx]
        if grp in cache:
            hits += 1
            cache.move_to_end(grp)
        else:
            cache[grp] = True
            if len(cache) > cache_capacity_groups:
                cache.popitem(last=False)

    mean_l = sum(loads) / num_workers
    std_l = math.sqrt(sum((x - mean_l) ** 2 for x in loads) / num_workers)
    return {
        "policy": policy,
        "hit_rate": hits / num_requests,
        "loads": loads,
        "load_cv": std_l / mean_l if mean_l > 0 else 0.0,
        "max_to_mean_load": max(loads) / mean_l if mean_l > 0 else 1.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="GPU-29 SGLang vs vLLM Tradeoff Simulator")
    parser.add_argument("--prompt", type=int, default=32768, help="New prompt length for chunked prefill")
    parser.add_argument("--itl-slo", type=float, default=100.0, help="Target ITL SLO in ms")
    parser.add_argument("--skew", type=float, default=1.0, help="Zipf skew exponent for routing simulation")
    args = parser.parse_args()

    print("=== 1. Prefix Cache Granularity (vLLM Block-16 vs Radix Token-1) ===")
    print(f"{'Prefix':>7} {'Blk=16 Reused':>14} {'Blk=16%':>8} {'Blk=32%':>8} {'Blk=64%':>8}")
    for plen in (30, 100, 1000, 4096):
        r16 = prefix_reuse(plen, 16)
        r32 = prefix_reuse(plen, 32)
        r64 = prefix_reuse(plen, 64)
        print(
            f"{plen:7d} {r16['reused_tokens']:14d} {r16['reuse_ratio'] * 100:7.1f}% "
            f"{r32['reuse_ratio'] * 100:7.1f}% {r64['reuse_ratio'] * 100:7.1f}%"
        )

    h100 = get_gpu("h100-sxm")
    print(f"\n=== 2. Chunked Prefill Budget Sweep (Llama-3-70B, 8x {h100.name}, prompt={args.prompt}) ===")
    print(f"{'Budget':>7} {'Prefill/Step':>12} {'Steps':>6} {'Chunk(ms)':>10} {'ITL(ms)':>9} {'TTFT(s)':>8}")
    for budget in (1024, 2048, 4096, 8192, 16384):
        r = chunked_prefill_tradeoff(prompt_len=args.prompt, token_budget=budget)
        print(
            f"{budget:7d} {r['prefill_per_step']:12d} {r['steps']:6d} "
            f"{r['prefill_chunk_ms']:10.1f} {r['itl_ms']:9.1f} {r['ttft_s']:8.2f}"
        )
    r_ref = chunked_prefill_tradeoff(prompt_len=args.prompt, token_budget=2048)
    b_max = max_budget_for_itl_slo(args.itl_slo)
    print(
        f"Unchunked prefill stall = {r_ref['unchunked_prefill_ms']:.0f} ms; "
        f"Max budget for ITL <= {args.itl_slo:.0f} ms -> {b_max} tokens"
    )

    print("\n=== 3. CPU-GPU Overlap Model (t_GPU = 5.0 ms) ===")
    print(f"{'t_CPU(ms)':>9} {'Serial(ms)':>11} {'Overlap(ms)':>12} {'Speedup':>8} {'Serial GPU Wait':>16}")
    for t_cpu in (0.5, 1.0, 2.5, 5.0):
        c = cpu_overlap_analysis(5.0, t_cpu)
        print(
            f"{t_cpu:9.1f} {c['t_serial_ms']:11.1f} {c['t_overlap_ms']:12.1f} "
            f"{c['speedup']:7.2f}x {c['serial_gpu_wait_pct']:15.1f}%"
        )

    print(f"\n=== 4. Multi-Instance Routing (4 workers, 8 groups, cap=2/worker, skew={args.skew:.1f}) ===")
    print(f"{'Policy':14} {'Hit Rate':>9} {'Load CV':>9} {'Max/Mean':>9}  Worker Loads")
    for pol in ("round_robin", "sticky", "cache_aware"):
        res = simulate_multi_instance_routing(pol, skew_exponent=args.skew)
        print(
            f"{pol:14} {res['hit_rate'] * 100:8.1f}% {res['load_cv']:9.3f} "
            f"{res['max_to_mean_load']:9.2f}  {res['loads']}"
        )


if __name__ == "__main__":
    main()
