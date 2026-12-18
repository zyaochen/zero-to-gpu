#!/usr/bin/env python3
"""
GPU-17 RDMA Network: ECMP Hash Collision & Hash Polarization Simulation

Simulate N parallel elephant flows (large messages) competing on M uplinks
in a RoCE fabric using ECMP (Equal-Cost Multi-Path) 5-tuple hashing.
Models:
  - Balls-into-bins hash collisions and exact binomial expectation
  - Effective per-flow bandwidth under fixed per-uplink port rate (default 50 GB/s = 400 Gb/s)
  - Hash polarization (active_uplinks < num_uplinks) vs full ECMP vs Adaptive Routing (ideal)
  - Multi-QP flow splitting (NCCL_IB_QPS_PER_CONNECTION > 1) reducing hash imbalance

Reference:
  [1] Meta RoCE for Distributed AI Training (SIGCOMM 2024):
      engineering.fb.com/2024/08/05/data-center-engineering/roce-network-distributed-ai-training-at-scale/
  [2] DCQCN (SIGCOMM 2015): conferences.sigcomm.org/sigcomm/2015/pdf/papers/p523.pdf
  [3] Alibaba HPN (SIGCOMM 2024): ennanzhai.github.io/pub/sigcomm24-hpn.pdf
"""

import argparse
import random
from collections import defaultdict
from typing import Optional


def simulate_ecmp_collisions(
    num_flows: int,
    num_uplinks: int,
    random_seed: int = 42,
    num_samples: int = 10000,
) -> dict:
    """
    Simulate ECMP hash collisions for num_flows independently hashed over num_uplinks.

    Return collision statistics:
      - collision_count_avg: average number of uplinks receiving >1 flow
      - max_flows_on_uplink_avg: average bottleneck uplink load across trials
      - max_flows_on_uplink_max: worst-case bottleneck load observed across trials
      - theoretical_expected_collisions: exact binomial E[#{uplinks with >1 flow}]
    """
    if num_flows <= 0 or num_uplinks <= 0:
        raise ValueError("num_flows and num_uplinks must be positive")

    rng = random.Random(random_seed)

    collisions_per_sample = []
    max_on_uplink_per_sample = []

    for _ in range(num_samples):
        uplink_assignments = defaultdict(int)
        for _ in range(num_flows):
            uplink = rng.randint(0, num_uplinks - 1)
            uplink_assignments[uplink] += 1

        collision_count = sum(1 for count in uplink_assignments.values() if count > 1)
        max_flows = max(uplink_assignments.values()) if uplink_assignments else 0

        collisions_per_sample.append(collision_count)
        max_on_uplink_per_sample.append(max_flows)

    avg_collisions = sum(collisions_per_sample) / len(collisions_per_sample)
    max_collision = max(max_on_uplink_per_sample)
    avg_max_on_uplink = sum(max_on_uplink_per_sample) / len(max_on_uplink_per_sample)

    lam = num_flows / num_uplinks
    # Exact binomial expectation of uplinks with >1 flow:
    # P(count == 0) = (1 - 1/M)^N
    # P(count == 1) = N * (1/M) * (1 - 1/M)^(N-1)
    p0 = (1.0 - 1.0 / num_uplinks) ** num_flows
    p1 = (num_flows / num_uplinks) * ((1.0 - 1.0 / num_uplinks) ** (num_flows - 1))
    theoretical_collided = num_uplinks * max(0.0, 1.0 - p0 - p1)

    return {
        "num_flows": num_flows,
        "num_uplinks": num_uplinks,
        "collision_count_avg": avg_collisions,
        "collision_count_max": max(collisions_per_sample),
        "max_flows_on_uplink_avg": avg_max_on_uplink,
        "max_flows_on_uplink_max": max_collision,
        "lambda": lam,
        "theoretical_expected_collisions": theoretical_collided,
        "samples": num_samples,
    }


def estimate_effective_bandwidth(
    num_flows: int,
    num_uplinks: int,
    total_uplink_bandwidth_gb_s: Optional[float] = None,
    random_seed: int = 42,
    num_samples: int = 10000,
    uplink_bw_gb_s: float = 50.0,
    active_uplinks: Optional[int] = None,
    qps_per_flow: int = 1,
) -> dict:
    """
    Estimate effective per-flow bandwidth under ECMP vs Adaptive Routing (ideal).

    Physical model:
      - Each physical uplink has a fixed port rate `uplink_bw_gb_s` (default 50 GB/s = 400 Gb/s).
        If `total_uplink_bandwidth_gb_s` is explicitly passed, `bw_per_uplink = total_bw / num_uplinks`.
        Otherwise `total_bw = num_uplinks * uplink_bw_gb_s`.
      - Under Adaptive Routing / packet spraying (ideal): traffic spreads evenly across all
        `num_uplinks`, so each flow gets `total_bw / num_flows`.
      - Under ECMP with optional hash polarization (`active_uplinks <= num_uplinks`):
        `num_flows * qps_per_flow` sub-flows hash randomly across `active_uplinks`.
        The bottleneck uplink carries `max_subflows` sub-flows, limiting each sub-flow on that
        uplink to `bw_per_uplink / max_subflows`, and each flow (with `qps_per_flow` equal
        sub-flows) to `qps_per_flow * bw_per_uplink / max_subflows` (capped at `ideal_bw`).
    """
    if qps_per_flow <= 0:
        raise ValueError("qps_per_flow must be positive")
    eff_uplinks = num_uplinks if active_uplinks is None else active_uplinks
    if eff_uplinks <= 0 or eff_uplinks > num_uplinks:
        raise ValueError("active_uplinks must be in [1, num_uplinks]")

    if total_uplink_bandwidth_gb_s is None:
        bw_per_uplink = uplink_bw_gb_s
        total_bw = num_uplinks * bw_per_uplink
    else:
        total_bw = total_uplink_bandwidth_gb_s
        bw_per_uplink = total_bw / num_uplinks

    total_subflows = num_flows * qps_per_flow
    collision_stats = simulate_ecmp_collisions(
        total_subflows, eff_uplinks, random_seed=random_seed, num_samples=num_samples
    )

    # Ideal / Adaptive Routing (packet spraying across all physical uplinks, no collision)
    ideal_bw_per_flow = total_bw / num_flows

    # Typical ECMP bottleneck (fluid model, no congestion control)
    max_subflows_expected = collision_stats["max_flows_on_uplink_avg"]
    typical_bw_per_flow = (
        min(ideal_bw_per_flow, qps_per_flow * bw_per_uplink / max_subflows_expected)
        if max_subflows_expected > 0
        else 0.0
    )

    # Worst-case ECMP bottleneck observed across samples
    max_subflows_worst = collision_stats["max_flows_on_uplink_max"]
    worst_bw_per_flow = (
        min(ideal_bw_per_flow, qps_per_flow * bw_per_uplink / max_subflows_worst)
        if max_subflows_worst > 0
        else 0.0
    )

    efficiency = typical_bw_per_flow / ideal_bw_per_flow if ideal_bw_per_flow > 0 else 0.0

    return {
        "num_flows": num_flows,
        "num_uplinks": num_uplinks,
        "active_uplinks": eff_uplinks,
        "qps_per_flow": qps_per_flow,
        "uplink_bw_gb_s": bw_per_uplink,
        "total_bandwidth_gb_s": total_bw,
        "ideal_bw_per_flow_gb_s": ideal_bw_per_flow,
        "adaptive_routing_bw_per_flow_gb_s": ideal_bw_per_flow,
        "typical_bw_per_flow_gb_s": typical_bw_per_flow,
        "worst_case_bw_per_flow_gb_s": worst_bw_per_flow,
        "efficiency": efficiency,
        "ideal_all_reduce_latency_1gb_ms": 1000.0 / ideal_bw_per_flow if ideal_bw_per_flow > 0 else float("inf"),
        "typical_all_reduce_latency_1gb_ms": 1000.0 / typical_bw_per_flow if typical_bw_per_flow > 0 else float("inf"),
        "worst_case_all_reduce_latency_1gb_ms": 1000.0 / worst_bw_per_flow if worst_bw_per_flow > 0 else float("inf"),
        "collision_stats": collision_stats,
    }


def main():
    parser = argparse.ArgumentParser(
        description="ECMP hash collision, polarization, and effective bandwidth simulation"
    )
    parser.add_argument("--flows", type=int, default=16,
                        help="Number of parallel elephant flows (default: 16)")
    parser.add_argument("--uplinks", type=int, default=8,
                        help="Number of physical uplinks (default: 8)")
    parser.add_argument("--uplink-bw", type=float, default=50.0,
                        help="Per-uplink unidirectional bandwidth in GB/s (default: 50.0 = 400 Gb/s)")
    parser.add_argument("--total-bw", type=float, default=None,
                        help="Optional override for total bisection bandwidth (GB/s)")
    parser.add_argument("--active-uplinks", type=int, default=None,
                        help="Effective uplinks reachable under hash polarization (default: all uplinks)")
    parser.add_argument("--qps-per-flow", type=int, default=1,
                        help="Number of QPs (sub-flows) per flow (default: 1)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for simulation (default: 42)")
    parser.add_argument("--samples", type=int, default=10000,
                        help="Number of Monte Carlo samples (default: 10000)")

    args = parser.parse_args()

    bw_result = estimate_effective_bandwidth(
        args.flows,
        args.uplinks,
        total_uplink_bandwidth_gb_s=args.total_bw,
        random_seed=args.seed,
        num_samples=args.samples,
        uplink_bw_gb_s=args.uplink_bw,
        active_uplinks=args.active_uplinks,
        qps_per_flow=args.qps_per_flow,
    )

    print("=== ECMP Hash Collision & Effective Bandwidth ===\n")
    print("Configuration:")
    print(f"  Parallel flows:      {args.flows} (QPs/flow: {args.qps_per_flow})")
    print(f"  Physical uplinks:    {args.uplinks} × {bw_result['uplink_bw_gb_s']:.1f} GB/s")
    if bw_result["active_uplinks"] < args.uplinks:
        print(f"  Active uplinks:      {bw_result['active_uplinks']} (hash polarization)")
    print(f"  Total bandwidth:     {bw_result['total_bandwidth_gb_s']:.1f} GB/s")
    print(f"  Random seed:         {args.seed}\n")

    print("Collision Analysis:")
    cs = bw_result["collision_stats"]
    print(f"  Avg collided uplinks: {cs['collision_count_avg']:.1f} / {bw_result['active_uplinks']} "
          f"(exact E={cs['theoretical_expected_collisions']:.1f})")
    print(f"  Max flows on uplink (avg):   {cs['max_flows_on_uplink_avg']:.2f}")
    print(f"  Max flows on uplink (worst): {cs['max_flows_on_uplink_max']}")
    print(f"  Lambda (subflows/uplink):    {cs['lambda']:.2f}\n")

    print("Effective Bandwidth per Flow:")
    print(f"  Ideal / Adaptive Routing: {bw_result['ideal_bw_per_flow_gb_s']:.2f} GB/s")
    print(f"  Typical ECMP (avg max):   {bw_result['typical_bw_per_flow_gb_s']:.2f} GB/s")
    print(f"  Worst ECMP (sample max):  {bw_result['worst_case_bw_per_flow_gb_s']:.2f} GB/s\n")

    print("Time to send 1 GB per flow:")
    print(f"  Ideal:   {bw_result['ideal_all_reduce_latency_1gb_ms']:.1f} ms")
    print(f"  Typical: {bw_result['typical_all_reduce_latency_1gb_ms']:.2f} ms")
    print(f"  Worst:   {bw_result['worst_case_all_reduce_latency_1gb_ms']:.2f} ms\n")

    print(f"ECMP Efficiency vs Adaptive Routing: {bw_result['efficiency']:.1%}\n")


if __name__ == "__main__":
    main()
