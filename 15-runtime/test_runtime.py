"""Comprehensive tests for PyTorch runtime simulators.

Tests coverage:
  - Launch bubble timing assertions (eager vs CUDA Graph vs fusion)
  - torch.compile HBM memory transfer + launch overhead time accounting
  - Three-stream pipeline fill/drain overhead and SM utilization
  - Physics sanity checks (monotonicity, bounds, conservation)

Published references:
  [1] Ansel et al., "PyTorch 2: Faster Machine Learning Through Dynamic Python
      Bytecode Transformation and Graph Compilation", ASPLOS 2024
      https://pytorch.org/assets/pytorch2-2.pdf
  [2] NVIDIA Technical Blog, "Getting Started with CUDA Graphs" (2019)
      https://developer.nvidia.com/blog/cuda-graphs/
  [3] NVIDIA CUDA C++ Programming Guide, "Asynchronous Concurrent Execution"
      https://docs.nvidia.com/cuda/cuda-c-programming-guide/
  [4] NVIDIA H100 Tensor Core GPU Datasheet (3.35 TB/s nominal HBM3 bandwidth)
      https://www.nvidia.com/en-us/data-center/h100/

Run:
  python3 test_runtime.py
  pytest test_runtime.py
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim_launch import eager_timeline, graph_replay_cost, fused_kernel_time
from sim_compile import TypicalBlock, hbm_transfer_us, block_time_accounting
from sim_streams import serial_timeline, parallel_timeline, identify_bottleneck


def test_eager_launch_bubbles():
    """Small kernels with launch_us > kernel_us suffer high launch bubbles."""
    res = eager_timeline(2000, 1, 5)
    expected_wall = 2000 * 1 + (2000 - 1) * (5 - 1)  # 9996 us
    assert math.isclose(res['wall_clock'], expected_wall, rel_tol=1e-6)
    assert math.isclose(res['compute'], 2000.0, rel_tol=1e-6)
    assert math.isclose(res['bubbles'], 7996.0, rel_tol=1e-6)
    assert math.isclose(res['bubble_pct'], 7996.0 / 9996.0 * 100, rel_tol=1e-6)

    # Large kernels (kernel_us >> launch_us): subsequent launches hidden behind compute
    res_large = eager_timeline(100, 100, 5)
    assert math.isclose(res_large['wall_clock'], 100 * 100 + 5, rel_tol=1e-6)
    assert res_large['bubble_pct'] < 0.1


def test_graph_replay_amortization():
    """CUDA Graph amortizes recording cost across replays (Ansel et al., ASPLOS 2024; NVIDIA 2019)."""
    res_100 = graph_replay_cost(2000, 1, 5, num_replays=100)
    expected_record = 9996.0
    expected_replay = 2001.0
    expected_total = expected_record + 100 * expected_replay
    expected_speedup = (101 * expected_record) / expected_total  # ~4.81x
    assert math.isclose(res_100['record'], expected_record, rel_tol=1e-6)
    assert math.isclose(res_100['replay_cost'], expected_replay, rel_tol=1e-6)
    assert math.isclose(res_100['total'], expected_total, rel_tol=1e-6)
    assert math.isclose(res_100['speedup'], expected_speedup, rel_tol=1e-6)
    assert 4.7 < res_100['speedup'] < 4.9

    # Single replay: total (record + 1 replay) is ~1.2x one eager pass, speedup < 2x
    res_1 = graph_replay_cost(2000, 1, 5, num_replays=1)
    assert 1.5 < res_1['speedup'] < 1.8

    # More replays strictly improves amortization toward asymptotic 9996 / 2001 ≈ 4.996x
    res_1k = graph_replay_cost(2000, 1, 5, num_replays=1000)
    assert res_1k['speedup'] > res_100['speedup'] > res_1['speedup']
    assert res_1k['speedup'] < expected_record / expected_replay


def test_compile_fusion_hbm_and_time_accounting():
    """sim_compile.py must include HBM transfer time (bytes / hbm_bw), not 0.0 us."""
    blk = TypicalBlock(batch=128, seq=1024, d=4096, ff=14336)
    acct = block_time_accounting(blk, hbm_bw_tbs=2.68, launch_interval_us=5.0, guard_us=2.0)

    assert acct['eager_launches'] == 8
    assert acct['compiled_launches'] == 3
    assert acct['compiled_launches'] < acct['eager_launches']

    # HBM bytes reduction (~2.96x)
    hbm_ratio = acct['eager_bytes'] / acct['compiled_bytes']
    assert 2.8 < hbm_ratio < 3.1

    # Memory transfer time MUST be in thousands of us (milliseconds), NOT 0.0 us!
    # At 2.68 TB/s (80% of H100 3.35 TB/s):
    #   eager ~17.88 GB / 2.68 TB/s ≈ 6670 us
    #   compiled ~6.01 GB / 2.68 TB/s ≈ 2244 us
    expected_eager_mem = (acct['eager_bytes'] / 2.68e12) * 1e6
    expected_comp_mem = (acct['compiled_bytes'] / 2.68e12) * 1e6
    assert math.isclose(acct['eager_mem_us'], expected_eager_mem, rel_tol=1e-6)
    assert math.isclose(acct['compiled_mem_us'], expected_comp_mem, rel_tol=1e-6)
    assert acct['eager_mem_us'] > 5000.0, f"Eager HBM time missing or wrong unit: {acct['eager_mem_us']}"
    assert acct['compiled_mem_us'] > 1500.0, f"Compiled HBM time missing or wrong unit: {acct['compiled_mem_us']}"

    # At nominal 3.35 TB/s, ~6013 MB takes ~1.79 ms (1795 us)
    nominal_us = hbm_transfer_us(acct['compiled_bytes'], hbm_bw_tbs=3.35)
    assert 1780.0 < nominal_us < 1810.0

    # Guard overhead applies to compiled mode, not eager
    assert acct['eager_guard_us'] == 0.0
    assert acct['compiled_guard_us'] == 2.0

    # Total time includes HBM transfer time + launch + guard
    assert math.isclose(
        acct['eager_total_us'],
        acct['eager_mem_us'] + acct['eager_launch_us'],
        rel_tol=1e-6,
    )
    assert math.isclose(
        acct['compiled_total_us'],
        acct['compiled_mem_us'] + acct['compiled_launch_us'] + acct['compiled_guard_us'],
        rel_tol=1e-6,
    )
    # Speedup reflects both HBM reduction and launch reduction (~2.96x)
    assert 2.8 < acct['speedup'] < 3.1


def test_multistream_pipeline_fill_and_drain():
    """Three-stage pipeline must include (stages - 1) * t_stage fill/drain overhead."""
    serial = serial_timeline(200, 200, 200, 10)
    assert math.isclose(serial['total'], 6000.0, rel_tol=1e-6)

    # 10 batches, 3 balanced stages of 200 us -> (10 + 2) * 200 = 2400 us, speedup = 2.50x
    parallel = parallel_timeline(200, 200, 200, 10)
    assert math.isclose(parallel['total'], 2400.0, rel_tol=1e-6), \
        f"Expected 2400 us with fill/drain, got {parallel['total']}"
    assert math.isclose(parallel['fill_drain_overhead'], 400.0, rel_tol=1e-6)
    speedup_10 = serial['total'] / parallel['total']
    assert math.isclose(speedup_10, 2.5, rel_tol=1e-6)

    # Single batch (N=1): pipelining cannot beat serial
    p1 = parallel_timeline(100, 200, 150, 1)
    s1 = serial_timeline(100, 200, 150, 1)
    assert math.isclose(p1['total'], s1['total'], rel_tol=1e-6)

    # Large batch count (N=100): approaches 3.0x asymptotically, strictly < 3.0x
    p100 = parallel_timeline(200, 200, 200, 100)
    s100 = serial_timeline(200, 200, 200, 100)
    speedup_100 = s100['total'] / p100['total']
    assert math.isclose(p100['total'], 102 * 200.0, rel_tol=1e-6)
    assert 2.9 < speedup_100 < 3.0

    # Bottleneck identification handles ties properly
    assert "Balanced" in identify_bottleneck(200, 200, 200)
    assert identify_bottleneck(100, 300, 100).startswith("Compute")
    assert "Tied" in identify_bottleneck(300, 100, 300)


def test_sm_utilization():
    """SM utilization reflects compute fraction across full pipelined wall clock."""
    # Compute-dominant: (100, 200, 100), N=100 -> total = 400 + 99*200 = 20200 us
    p_comp = parallel_timeline(100, 200, 100, 100)
    expected_sm = (100 * 200.0) / (400.0 + 99 * 200.0) * 100.0  # 99.01%
    assert math.isclose(p_comp['sm_busy_pct'], expected_sm, rel_tol=1e-6)
    assert 98.0 < p_comp['sm_busy_pct'] < 100.0

    # Copy-dominant: (500, 50, 500), N=100 -> total = 1050 + 99*500 = 50550 us
    p_copy = parallel_timeline(500, 50, 500, 100)
    expected_copy_sm = (100 * 50.0) / (1050.0 + 99 * 500.0) * 100.0  # 9.89%
    assert math.isclose(p_copy['sm_busy_pct'], expected_copy_sm, rel_tol=1e-6)
    assert p_copy['sm_busy_pct'] < 11.0


def test_physics_monotonicity():
    """Physical monotonicity and conservation checks across all three simulators."""
    # More kernels -> strictly more wall-clock time
    assert eager_timeline(1000, 1, 5)['wall_clock'] > eager_timeline(100, 1, 5)['wall_clock']

    # Larger launch interval -> higher bubble percentage
    assert eager_timeline(1000, 1, 10)['bubble_pct'] > eager_timeline(1000, 1, 5)['bubble_pct']

    # Fused kernel strictly faster than eager for launch-bound chains
    assert fused_kernel_time(2000, 1) < eager_timeline(2000, 1, 5)['wall_clock']

    # Larger batch -> strictly higher HBM transfer time in sim_compile
    a64 = block_time_accounting(TypicalBlock(batch=64))
    a256 = block_time_accounting(TypicalBlock(batch=256))
    assert a256['eager_mem_us'] > a64['eager_mem_us']
    assert a256['compiled_mem_us'] > a64['compiled_mem_us']

    # Higher HBM bandwidth -> strictly lower memory time
    a_slow = block_time_accounting(TypicalBlock(batch=128), hbm_bw_tbs=2.0)
    a_fast = block_time_accounting(TypicalBlock(batch=128), hbm_bw_tbs=3.35)
    assert a_fast['compiled_mem_us'] < a_slow['compiled_mem_us']

    # Pipeline makespan is always bounded: max_seg * N <= parallel <= serial
    for h2d, comp, d2h, n in [(200, 200, 200, 10), (500, 100, 50, 5), (50, 400, 100, 20)]:
        s = serial_timeline(h2d, comp, d2h, n)['total']
        p = parallel_timeline(h2d, comp, d2h, n)['total']
        assert n * max(h2d, comp, d2h) <= p <= s


def test_published_reference_anchors():
    """Verify anchor calculations against cited public sources."""
    # [1] Ansel et al., ASPLOS 2024 (PyTorch 2) & [2] NVIDIA CUDA Graphs Blog (2019):
    #     Eliminating per-kernel launch overhead on small-kernel chains yields multi-fold speedup
    res = graph_replay_cost(2000, 1, 5, num_replays=100)
    assert 3.0 < res['speedup'] < 5.0

    # [3] CUDA C++ Programming Guide (Asynchronous Concurrent Execution):
    #     3-stage H2D/Compute/D2H pipeline approaches 3x speedup as batch count grows
    p = parallel_timeline(200, 200, 200, 100)
    s = serial_timeline(200, 200, 200, 100)
    assert 2.9 < s['total'] / p['total'] < 3.0

    # [4] NVIDIA H100 SXM Datasheet: 3.35 TB/s nominal, 80% effective = 2.68 TB/s
    #     128 MB transfer = 128e6 / 2.68e12 * 1e6 ≈ 47.76 us
    t_us = hbm_transfer_us(128e6, hbm_bw_tbs=3.35 * 0.80)
    assert math.isclose(t_us, 128e6 / (2.68e12) * 1e6, rel_tol=1e-6)
    assert 47.0 < t_us < 48.5


def main():
    tests = [
        test_eager_launch_bubbles,
        test_graph_replay_amortization,
        test_compile_fusion_hbm_and_time_accounting,
        test_multistream_pipeline_fill_and_drain,
        test_sm_utilization,
        test_physics_monotonicity,
        test_published_reference_anchors,
    ]
    print("\n" + "=" * 70)
    print("PyTorch Runtime Simulator Test Suite")
    print("=" * 70)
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
    print("=" * 70)
    print(f"Test Results: {passed}/{len(tests)} passed")
    print("=" * 70 + "\n")
    sys.exit(0 if passed == len(tests) else 1)


if __name__ == '__main__':
    main()
