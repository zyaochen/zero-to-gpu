#!/usr/bin/env python3
"""
Test suite for ECMP hash collision & hash polarization simulation.

Validates binomial collision expectation, fixed-port-rate uplink scaling,
ECMP hash polarization vs Adaptive Routing, and multi-QP flow splitting.

Run:
  python3 test_ecmp.py
  pytest test_ecmp.py
"""

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim_ecmp import simulate_ecmp_collisions, estimate_effective_bandwidth


def test_ecmp_uniform_distribution():
    """ECMP collision count matches exact binomial expectation for N=16, M=16."""
    result = simulate_ecmp_collisions(16, 16, random_seed=42, num_samples=10000)

    assert result["lambda"] == 1.0
    assert result["num_flows"] == 16
    assert result["num_uplinks"] == 16

    # Exact binomial E[uplinks with >1 flow] = 16 * (1 - (15/16)^16 - (15/16)^15) ≈ 4.19
    expected = 16 * (1.0 - (15 / 16) ** 16 - (15 / 16) ** 15)
    assert math.isclose(result["theoretical_expected_collisions"], expected, rel_tol=1e-6)
    assert abs(result["collision_count_avg"] - expected) < 0.15, (
        f"Simulated collisions {result['collision_count_avg']:.2f} diverged from exact {expected:.2f}"
    )


def test_ecmp_oversubscribed():
    """32 flows on 8 uplinks (lambda=4.0): bottleneck uplink load strictly exceeds mean."""
    result = simulate_ecmp_collisions(32, 8, random_seed=42, num_samples=5000)

    assert result["lambda"] == 4.0
    assert 6.0 < result["max_flows_on_uplink_avg"] < 8.0, (
        f"Expected avg max load in (6, 8) for lambda=4, got {result['max_flows_on_uplink_avg']:.2f}"
    )
    assert result["max_flows_on_uplink_max"] > result["max_flows_on_uplink_avg"]


def test_effective_bandwidth_default_16_on_8():
    """16 flows on 8 × 50 GB/s uplinks: ideal 25 GB/s, typical ECMP ~11.96 GB/s (~47.8%)."""
    result = estimate_effective_bandwidth(16, 8, uplink_bw_gb_s=50.0, random_seed=42)

    assert math.isclose(result["total_bandwidth_gb_s"], 400.0, rel_tol=1e-6)
    assert math.isclose(result["ideal_bw_per_flow_gb_s"], 25.0, rel_tol=1e-6)
    assert 11.5 < result["typical_bw_per_flow_gb_s"] < 12.5
    assert 0.45 < result["efficiency"] < 0.51
    assert result["worst_case_bw_per_flow_gb_s"] < result["typical_bw_per_flow_gb_s"] < result["ideal_bw_per_flow_gb_s"]


def test_more_uplinks_reduces_allreduce_latency():
    """With fixed 400G (50 GB/s) uplink ports, more uplinks strictly increases BW and lowers latency."""
    # Baseline: 16 flows on 16 × 50 GB/s uplinks (800 GB/s fabric)
    baseline = estimate_effective_bandwidth(16, 16, uplink_bw_gb_s=50.0, random_seed=42)
    # Constrained: 16 flows on 8 × 50 GB/s uplinks (400 GB/s fabric)
    constrained = estimate_effective_bandwidth(16, 8, uplink_bw_gb_s=50.0, random_seed=42)

    assert constrained["typical_bw_per_flow_gb_s"] < baseline["typical_bw_per_flow_gb_s"], (
        f"Fewer 50 GB/s uplinks must yield lower BW: "
        f"{constrained['typical_bw_per_flow_gb_s']:.2f} vs {baseline['typical_bw_per_flow_gb_s']:.2f}"
    )
    assert constrained["typical_all_reduce_latency_1gb_ms"] > baseline["typical_all_reduce_latency_1gb_ms"], (
        f"Fewer uplinks must increase all-reduce latency: "
        f"{constrained['typical_all_reduce_latency_1gb_ms']:.2f} vs {baseline['typical_all_reduce_latency_1gb_ms']:.2f}"
    )


def test_meta_roce_hash_polarization_vs_adaptive_routing():
    """Meta SIGCOMM 2024 scenario: Adaptive Routing > Full ECMP > Hash-Polarized ECMP.

    On a 32-uplink × 50 GB/s (1600 GB/s) fabric carrying 32 elephant flows:
      - Adaptive Routing (packet spraying): ideal 50.0 GB/s per flow
      - Full ECMP (32 active uplinks): ~14.2 GB/s per flow
      - Hash Polarization (only 4 of 32 uplinks active): ~4.5 GB/s per flow
    """
    full_ecmp = estimate_effective_bandwidth(
        32, 32, uplink_bw_gb_s=50.0, active_uplinks=32, random_seed=42
    )
    polarized_ecmp = estimate_effective_bandwidth(
        32, 32, uplink_bw_gb_s=50.0, active_uplinks=4, random_seed=42
    )

    # Same physical fabric -> same ideal / adaptive routing capacity
    assert math.isclose(full_ecmp["total_bandwidth_gb_s"], 1600.0, rel_tol=1e-6)
    assert math.isclose(full_ecmp["adaptive_routing_bw_per_flow_gb_s"], 50.0, rel_tol=1e-6)
    assert math.isclose(
        full_ecmp["adaptive_routing_bw_per_flow_gb_s"],
        polarized_ecmp["adaptive_routing_bw_per_flow_gb_s"],
        rel_tol=1e-6,
    )

    # Strict physical ordering: Adaptive Routing > Full ECMP > Polarized ECMP
    assert (
        full_ecmp["adaptive_routing_bw_per_flow_gb_s"]
        > full_ecmp["typical_bw_per_flow_gb_s"]
        > polarized_ecmp["typical_bw_per_flow_gb_s"]
        > 0
    ), (
        f"Expected Adaptive ({full_ecmp['adaptive_routing_bw_per_flow_gb_s']:.1f}) "
        f"> Full ECMP ({full_ecmp['typical_bw_per_flow_gb_s']:.1f}) "
        f"> Polarized ECMP ({polarized_ecmp['typical_bw_per_flow_gb_s']:.1f})"
    )

    # Polarization severely hurts latency (>2.5x slower than full ECMP)
    assert polarized_ecmp["typical_all_reduce_latency_1gb_ms"] > 2.5 * full_ecmp["typical_all_reduce_latency_1gb_ms"]


def test_multi_qp_reduces_ecmp_imbalance():
    """Splitting each flow across multiple QPs (e.g. NCCL_IB_QPS_PER_CONNECTION=4) improves ECMP efficiency."""
    qp1 = estimate_effective_bandwidth(16, 8, uplink_bw_gb_s=50.0, qps_per_flow=1, random_seed=42)
    qp4 = estimate_effective_bandwidth(16, 8, uplink_bw_gb_s=50.0, qps_per_flow=4, random_seed=42)
    qp8 = estimate_effective_bandwidth(16, 8, uplink_bw_gb_s=50.0, qps_per_flow=8, random_seed=42)

    assert qp1["efficiency"] < qp4["efficiency"] < qp8["efficiency"] < 1.0, (
        f"Expected strictly rising efficiency with more QPs/flow: "
        f"1QP={qp1['efficiency']:.3f}, 4QP={qp4['efficiency']:.3f}, 8QP={qp8['efficiency']:.3f}"
    )


if __name__ == "__main__":
    tests = [
        test_ecmp_uniform_distribution,
        test_ecmp_oversubscribed,
        test_effective_bandwidth_default_16_on_8,
        test_more_uplinks_reduces_allreduce_latency,
        test_meta_roce_hash_polarization_vs_adaptive_routing,
        test_multi_qp_reduces_ecmp_imbalance,
    ]
    passed = 0
    for fn in tests:
        try:
            fn()
            print(f"PASS  {fn.__name__}")
            passed += 1
        except AssertionError as e:
            print(f"FAIL  {fn.__name__}: {e}")
        except Exception as e:
            print(f"ERROR {fn.__name__}: {type(e).__name__}: {e}")
    print(f"\n{passed}/{len(tests)} tests passed")
    sys.exit(0 if passed == len(tests) else 1)
