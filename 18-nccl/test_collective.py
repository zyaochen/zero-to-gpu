#!/usr/bin/env python3
"""
Unit tests for NCCL collective timing (sim_collective.py) and
compute-communication overlap (sim_overlap.py).

References:
  - NVIDIA nccl-tests PERFORMANCE.md
  - Hu et al., "Demystifying NCCL", arXiv 2507.04786 (2025)
  - Li et al., "PyTorch Distributed", VLDB 2020

Run:
  python3 test_collective.py
  pytest test_collective.py
"""

import math
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, '..', 'common'))

from sim_collective import compute_ring_timing, compute_tree_timing, CollectiveArgs, PROTOCOLS
from sim_overlap import OverlapScenario, compute_overlap_timeline


def test_ring_all_reduce_formula():
    """Exact verification of alpha-beta ring timing and nccl-tests busbw formula."""
    args = CollectiveArgs(
        algorithm='ring',
        protocol='Simple',
        num_ranks=8,
        msg_bytes=1024 * 1024,
        link_bw=50.0,
        alpha_us=1.0,
    )
    result = compute_ring_timing(args)

    assert result['num_steps'] == 14
    assert math.isclose(result['chunk_bytes'], 1024 * 1024 / 8, rel_tol=1e-9)

    # Exact time: 14 * (1e-6 + (1048576 / 8) / 50e9) seconds = 0.050700 ms
    expected_time_ms = 14 * (1e-6 + (1048576 / 8) / 50e9) * 1000.0
    assert math.isclose(result['time_ms'], expected_time_ms, rel_tol=1e-6)

    # nccl-tests PERFORMANCE.md: busbw = algbw * 2*(n-1)/n, strictly <= link_bw
    expected_busbw = result['algbw_gb_s'] * 2 * 7 / 8
    assert math.isclose(result['busbw_gb_s'], expected_busbw, rel_tol=1e-6)
    assert result['busbw_gb_s'] <= args.link_bw

    # NVLink 450 GB/s, 8 ranks, 1 MB Simple -> ~0.01808 ms, busbw ~101.51 GB/s (never > 450!)
    nv_args = CollectiveArgs(
        algorithm='ring',
        protocol='Simple',
        num_ranks=8,
        msg_bytes=1024 * 1024,
        link_bw=450.0,
        alpha_us=1.0,
    )
    nv_res = compute_ring_timing(nv_args)
    assert math.isclose(nv_res['time_ms'], 0.018078, rel_tol=1e-3)
    assert math.isclose(nv_res['busbw_gb_s'], 101.51, rel_tol=1e-2)
    assert nv_res['busbw_gb_s'] <= 450.0
    assert math.isclose(nv_res['efficiency'], nv_res['busbw_gb_s'] / 450.0, rel_tol=1e-6)


def test_tree_depth():
    """Binary tree depth is ceil(log2(n)) and total steps = 2 * depth."""
    for n, expected_depth in [(2, 1), (4, 2), (8, 3), (16, 4), (64, 6)]:
        args = CollectiveArgs(
            algorithm='tree', protocol='Simple', num_ranks=n,
            msg_bytes=1024 * 1024, link_bw=50.0, alpha_us=1.0,
        )
        res = compute_tree_timing(args)
        assert res['tree_depth'] == expected_depth
        assert res['num_steps'] == 2 * expected_depth
        assert res['busbw_gb_s'] <= args.link_bw


def test_ring_vs_tree_crossover():
    """Tree strictly beats Ring on small messages (latency); Ring beats Tree on large messages (2(n-1)/n vs 2)."""
    args_small = CollectiveArgs(
        algorithm='ring', protocol='Simple', num_ranks=8,
        msg_bytes=1024, link_bw=50.0, alpha_us=1.0,
    )
    ring_small = compute_ring_timing(args_small)
    tree_small = compute_tree_timing(args_small)

    assert tree_small['num_steps'] < ring_small['num_steps']
    assert tree_small['time_ms'] < ring_small['time_ms'], (
        f"Tree ({tree_small['time_ms']:.4f} ms) must be strictly faster than "
        f"Ring ({ring_small['time_ms']:.4f} ms) for 1 KB message"
    )
    # 6 hops vs 14 hops -> tree should be > 2x faster at 1 KB
    assert ring_small['time_ms'] / tree_small['time_ms'] > 2.0

    args_large = CollectiveArgs(
        algorithm='ring', protocol='Simple', num_ranks=8,
        msg_bytes=256 * 1024 * 1024, link_bw=50.0, alpha_us=1.0,
    )
    ring_large = compute_ring_timing(args_large)
    tree_large = compute_tree_timing(args_large)

    # Ring bandwidth term is 2*(n-1)/n = 1.75 * S/B vs double-binary-tree 2.0 * S/B
    assert ring_large['time_ms'] < tree_large['time_ms'], (
        f"Ring ({ring_large['time_ms']:.2f} ms) should beat Tree ({tree_large['time_ms']:.2f} ms) at 256 MB"
    )


def test_protocol_efficiency_and_ordering():
    """Verify protocol efficiencies (Simple=1.0, LL128=120/128, LL=0.5) and latency/BW crossover."""
    assert PROTOCOLS['Simple'][0] == 1.0
    assert math.isclose(PROTOCOLS['LL128'][0], 120 / 128, rel_tol=1e-9)
    assert PROTOCOLS['LL'][0] == 0.5

    def t(proto, size):
        a = CollectiveArgs(
            algorithm='ring', protocol=proto, num_ranks=8,
            msg_bytes=size, link_bw=50.0, alpha_us=5.0,
        )
        return compute_ring_timing(a)['time_ms']

    small, large = 8 * 1024, 256 * 1024 * 1024
    assert t('LL', small) < t('LL128', small) < t('Simple', small)
    assert t('Simple', large) < t('LL128', large) < t('LL', large)

    ratio = t('LL', large) / t('Simple', large)
    assert 1.95 < ratio < 2.05, f"Expected LL/Simple ~2.0 at 256 MB, got {ratio:.3f}"


def test_scaling_with_ranks():
    """Ring latency grows linearly with ranks, lowering small/medium-message algbw."""
    results = {}
    for n in [2, 4, 8, 16, 64]:
        args = CollectiveArgs(
            algorithm='ring', protocol='Simple', num_ranks=n,
            msg_bytes=1024 * 1024, link_bw=50.0, alpha_us=1.0,
        )
        results[n] = compute_ring_timing(args)

    for a, b in [(2, 4), (4, 8), (8, 16), (16, 64)]:
        assert results[a]['algbw_gb_s'] > results[b]['algbw_gb_s']
        assert results[a]['time_ms'] < results[b]['time_ms']


def test_nvlink_vs_cross_node():
    """NVLink (450 GB/s) is strictly faster than 400G cross-node (50 GB/s) at 1 MB and 1 GB."""
    for size, min_speedup in [(1024 * 1024, 2.5), (1024 * 1024 * 1024, 8.5)]:
        nv = compute_ring_timing(CollectiveArgs('ring', 'LL128', 8, size, link_bw=450.0, alpha_us=1.0))
        xn = compute_ring_timing(CollectiveArgs('ring', 'LL128', 8, size, link_bw=50.0, alpha_us=1.0))
        speedup = xn['time_ms'] / nv['time_ms']
        assert speedup > min_speedup, f"Size {size}: expected speedup > {min_speedup}x, got {speedup:.2f}x"


def test_overlap_book_worked_example():
    """GPU-18 Ch 6 example: 160 ms backward + 80 ms total comm + 8 buckets -> 170 ms (87.5% hidden)."""
    sc = OverlapScenario(num_layers=32, compute_time_ms=5.0, comm_time_ms=80.0, num_buckets=8)
    res = compute_overlap_timeline(sc)

    assert math.isclose(res['total_compute_ms'], 160.0, rel_tol=1e-9)
    assert math.isclose(res['total_comm_ms'], 80.0, rel_tol=1e-9)
    assert math.isclose(res['total_no_overlap_ms'], 240.0, rel_tol=1e-9)
    assert math.isclose(res['best_overlap_ms'], 170.0, rel_tol=1e-9)
    assert math.isclose(res['exposed_comm_ms'], 10.0, rel_tol=1e-9)
    assert math.isclose(res['hidden_comm_pct'], 87.5, rel_tol=1e-9)
    assert math.isclose(res['speedup'], 240.0 / 170.0, rel_tol=1e-9)


def test_overlap_physical_bounds_and_monotonicity():
    """For all regimes (compute-bound, balanced, comm-bound), max(Tc,Tk) <= T_total <= Tc + Tk."""
    regimes = [
        (32, 5.0, 80.0),   # compute-bound: T_comp=160, T_comm=80
        (20, 5.0, 100.0),  # balanced:      T_comp=100, T_comm=100
        (16, 5.0, 160.0),  # comm-bound:    T_comp=80,  T_comm=160
    ]
    for layers, comp_per_layer, total_comm in regimes:
        t_comp = layers * comp_per_layer
        prev_time = float('inf')
        for b in [1, 2, 4, 8, 16, 32]:
            res = compute_overlap_timeline(
                OverlapScenario(num_layers=layers, compute_time_ms=comp_per_layer,
                                comm_time_ms=total_comm, num_buckets=b)
            )
            t_tot = res['best_overlap_ms']
            assert math.isclose(res['total_comm_ms'], total_comm, rel_tol=1e-9), \
                "Total comm must NOT multiply by num_buckets!"
            assert max(t_comp, total_comm) <= t_tot <= t_comp + total_comm + 1e-9, (
                f"Physical bound violated: T_comp={t_comp}, T_comm={total_comm}, B={b}, T_total={t_tot}"
            )
            expected = max(t_comp, total_comm) + min(t_comp, total_comm) / b
            assert math.isclose(t_tot, expected, rel_tol=1e-9)
            assert 1.0 <= res['speedup'] <= 2.0
            if b == 1:
                assert math.isclose(t_tot, t_comp + total_comm, rel_tol=1e-9)
                assert math.isclose(res['hidden_comm_pct'], 0.0, abs_tol=1e-9)
            assert t_tot < prev_time, "More buckets (with 0 launch overhead) must strictly reduce total time"
            prev_time = t_tot


def test_overlap_launch_overhead_tradeoff():
    """With non-zero per-bucket startup latency, excessive bucketing degrades step time."""
    t_b1 = compute_overlap_timeline(OverlapScenario(32, 5.0, 80.0, 1, launch_overhead_ms=1.5))['best_overlap_ms']
    t_b8 = compute_overlap_timeline(OverlapScenario(32, 5.0, 80.0, 8, launch_overhead_ms=1.5))['best_overlap_ms']
    t_b64 = compute_overlap_timeline(OverlapScenario(32, 5.0, 80.0, 64, launch_overhead_ms=1.5))['best_overlap_ms']

    assert t_b8 < t_b1, "Moderate bucketing should beat single bucket"
    assert t_b64 > t_b8, "Excessive tiny buckets should suffer accumulated launch latency"


def main():
    tests = [
        test_ring_all_reduce_formula,
        test_tree_depth,
        test_ring_vs_tree_crossover,
        test_protocol_efficiency_and_ordering,
        test_scaling_with_ranks,
        test_nvlink_vs_cross_node,
        test_overlap_book_worked_example,
        test_overlap_physical_bounds_and_monotonicity,
        test_overlap_launch_overhead_tradeoff,
    ]
    print("Running NCCL collective & overlap simulation tests...\n")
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
    return 0 if passed == len(tests) else 1


if __name__ == '__main__':
    sys.exit(main())
