"""Test suite for GPU-03: CUDA launch overhead, grid configuration, PCIe transfers, and overlap.

Validates exact quantitative values, monotonicity, and boundary conditions against:
  - NVIDIA CUDA Programming Guide & Hopper Tuning Guide (grid/wave math)
  - Harris (2012) pinned vs pageable transfer measurements (NVS 4200M, PCIe Gen2)
  - PCI-SIG PCIe Gen3/Gen4/Gen5 x16 unidirectional bandwidths (128b/130b)
  - Harris (2012) stream overlap scenarios (C1060, C2050, Kepler Hyper-Q)
  - Gray (2019) V100 CUDA Graph launch overhead benchmark

Run: python3 test_launch.py  (or pytest test_launch.py)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sim_launch import (
    HARRIS_PAGEABLE_GBS,
    HARRIS_PINNED_GBS,
    PCIE_X16_UNIDIR_GBS,
    grid_config,
    launch_overhead_analysis,
    sim_overlap,
    xfer_estimate,
    xfer_time_ms,
)


def test_h100_1m_wave_quantization():
    """H100 (132 SM, 8 resident/SM = 1056 slots/wave) with n=1M, block=256."""
    cfg = grid_config(1_000_000, 256, 132, 8)
    assert cfg['grid_blocks'] == 3907
    assert cfg['slots_per_wave'] == 1056
    assert cfg['num_waves'] == 4
    assert cfg['last_wave_blocks'] == 739
    assert cfg['empty_slots'] == 317
    assert abs(cfg['last_wave_util'] - 739 / 1056) < 1e-6
    assert abs(cfg['tail_waste_pct'] - 317 / 4224 * 100) < 1e-6
    print("✓ test_h100_1m_wave_quantization: 3907 blocks, 4 waves, 70.0% last wave, 7.5% waste")


def test_grid_ceil_and_boundaries():
    """Grid block count = ceil(n / block_size) including boundary n=0 and exact multiples."""
    cases = [
        (0, 256, 0, 0),
        (1, 256, 1, 1),
        (1000, 256, 4, 1),
        (1024, 256, 4, 1),
        (1025, 256, 5, 1),
        (100000, 512, 196, 1),
    ]
    for n, block_sz, expected_blocks, expected_waves in cases:
        cfg = grid_config(n, block_sz, 132, 8)
        assert cfg['grid_blocks'] == expected_blocks, f"n={n}, block={block_sz}"
        assert cfg['num_waves'] == expected_waves, f"n={n}, block={block_sz}"
        assert 0.0 <= cfg['last_wave_util'] <= 1.0
    print("✓ test_grid_ceil_and_boundaries: ceil math and n=0 boundary exact")


def test_wave_efficiency_full_and_partial():
    """Perfect multiples of wave slots give 100% util and 0 empty slots; partial gives exact remainder."""
    sm, resident = 132, 8
    slots = sm * resident  # 1056
    for mult in [1, 2, 3]:
        cfg = grid_config(mult * slots * 256, 256, sm, resident)
        assert cfg['num_waves'] == mult
        assert cfg['empty_slots'] == 0
        assert cfg['last_wave_util'] == 1.0
        assert cfg['tail_waste_pct'] == 0.0

    # Partial wave: 1000 blocks -> 56 empty slots
    cfg = grid_config(1000 * 128, 128, sm, resident)
    assert cfg['grid_blocks'] == 1000
    assert cfg['num_waves'] == 1
    assert cfg['empty_slots'] == 56
    assert abs(cfg['last_wave_util'] - 1000 / 1056) < 1e-6
    print("✓ test_wave_efficiency_full_and_partial: full (100%) and partial (56 empty) exact")


def test_harris_pinned_transfer_units():
    """256 MiB transfer at Harris (2012) bandwidths must be ~46.52 ms (pinned) and ~116.21 ms (pageable)."""
    est = xfer_estimate(256)
    bytes_256mib = 256 * 1024 * 1024

    expected_pinned = bytes_256mib / (HARRIS_PINNED_GBS * 1e9) * 1e3      # 46.5226 ms
    expected_pageable = bytes_256mib / (HARRIS_PAGEABLE_GBS * 1e9) * 1e3  # 116.2059 ms

    assert abs(est['pinned_ms'] - expected_pinned) < 1e-6
    assert abs(est['pageable_ms'] - expected_pageable) < 1e-6
    assert 46.0 < est['pinned_ms'] < 47.0, f"Unit error! Got {est['pinned_ms']} ms"
    assert 115.5 < est['pageable_ms'] < 117.0, f"Unit error! Got {est['pageable_ms']} ms"
    assert abs(est['ratio'] - (5.77 / 2.31)) < 1e-6

    # Linearity with transfer size
    est_512 = xfer_estimate(512)
    assert abs(est_512['pinned_ms'] - 2 * est['pinned_ms']) < 1e-6
    print(f"✓ test_harris_pinned_transfer_units: pinned {est['pinned_ms']:.2f} ms, "
          f"pageable {est['pageable_ms']:.2f} ms ({est['ratio']:.2f}x)")


def test_pcie_x16_unidirectional_bandwidth():
    """PCIe Gen3/4/5 x16 unidirectional theoretical bandwidths (128b/130b) and doubling per gen."""
    est = xfer_estimate(256)
    bw3 = est['pcie'][3]['bw_gbs']
    bw4 = est['pcie'][4]['bw_gbs']
    bw5 = est['pcie'][5]['bw_gbs']

    assert abs(bw3 - 15.753846) < 0.01, f"Gen3 x16 unidir should be ~15.75 GB/s, got {bw3}"
    assert abs(bw4 - 31.507692) < 0.01, f"Gen4 x16 unidir should be ~31.51 GB/s, got {bw4}"
    assert abs(bw5 - 63.015385) < 0.01, f"Gen5 x16 unidir should be ~63.02 GB/s, got {bw5}"
    assert abs(bw4 / bw3 - 2.0) < 1e-6
    assert abs(bw5 / bw4 - 2.0) < 1e-6

    # Transfer time must halve each generation
    t3 = est['pcie'][3]['time_ms']
    t4 = est['pcie'][4]['time_ms']
    t5 = est['pcie'][5]['time_ms']
    assert abs(t3 / t4 - 2.0) < 1e-6
    assert abs(t4 / t5 - 2.0) < 1e-6
    assert 4.2 < t5 < 4.35, f"256 MiB over PCIe 5.0 x16 should be ~4.26 ms, got {t5}"
    print(f"✓ test_pcie_x16_unidirectional_bandwidth: Gen3={bw3:.2f}, Gen4={bw4:.2f}, Gen5={bw5:.2f} GB/s")


def test_overlap_harris_c1060_and_c2050():
    """Verify Harris (2012) overlap scenarios: C1060 V2 < V1, C2050 V1 < V2, Hyper-Q V1 == V2 == 1.50."""
    n_chunks = 4
    h, k, d = 0.25, 0.25, 0.25
    v1 = [op for i in range(n_chunks) for op in (('h2d', i), ('kern', i), ('d2h', i))]
    v2 = (
        [('h2d', i) for i in range(n_chunks)]
        + [('kern', i) for i in range(n_chunks)]
        + [('d2h', i) for i in range(n_chunks)]
    )

    # C1060: 1 copy engine, single queue -> V1 has no overlap (3.00), V2 is 8/12 of serial (2.00)
    c1060 = {'copy_engines': 1, 'hyper_q': False, 'kernel_wait_signal': False}
    t_c1060_v1 = sim_overlap(v1, c1060, h, k, d)
    t_c1060_v2 = sim_overlap(v2, c1060, h, k, d)
    assert abs(t_c1060_v1 - 3.00) < 1e-9, f"C1060 V1 expected 3.00, got {t_c1060_v1}"
    assert abs(t_c1060_v2 - 2.00) < 1e-9, f"C1060 V2 expected 2.00 (8/12), got {t_c1060_v2}"
    assert t_c1060_v2 < t_c1060_v1

    # C2050 (Fermi): 2 copy engines, single work queue -> V1 optimal (1.50 = 6/12), V2 stalled (2.25 = 9/12)
    c2050 = {'copy_engines': 2, 'hyper_q': False, 'kernel_wait_signal': True}
    t_c2050_v1 = sim_overlap(v1, c2050, h, k, d)
    t_c2050_v2 = sim_overlap(v2, c2050, h, k, d)
    assert abs(t_c2050_v1 - 1.50) < 1e-9, f"C2050 V1 expected 1.50 (6/12), got {t_c2050_v1}"
    assert abs(t_c2050_v2 - 2.25) < 1e-9, f"C2050 V2 expected 2.25 (9/12), got {t_c2050_v2}"
    assert t_c2050_v1 < t_c2050_v2

    # K20c+ (Hyper-Q, 2 copy engines): both V1 and V2 achieve optimal 1.50
    hyperq_2 = {'copy_engines': 2, 'hyper_q': True, 'kernel_wait_signal': False}
    t_hq2_v1 = sim_overlap(v1, hyperq_2, h, k, d)
    t_hq2_v2 = sim_overlap(v2, hyperq_2, h, k, d)
    assert abs(t_hq2_v1 - 1.50) < 1e-9
    assert abs(t_hq2_v2 - 1.50) < 1e-9

    # 1 copy engine + Hyper-Q: both V1 and V2 achieve copy-engine lower bound 2.00
    hyperq_1 = {'copy_engines': 1, 'hyper_q': True, 'kernel_wait_signal': False}
    assert abs(sim_overlap(v1, hyperq_1, h, k, d) - 2.00) < 1e-9
    assert abs(sim_overlap(v2, hyperq_1, h, k, d) - 2.00) < 1e-9

    print("✓ test_overlap_harris_c1060_and_c2050: C1060 (3.00/2.00), C2050 (1.50/2.25), Hyper-Q (1.50/1.50)")


def test_overlap_monotonicity_and_bounds():
    """More copy engines / Hyper-Q / more chunks cannot worsen optimal pipeline time, and respect physics bounds."""
    for n_chunks in [1, 2, 4, 8]:
        h, k, d = 1.0 / n_chunks, 1.0 / n_chunks, 1.0 / n_chunks
        v1 = [op for i in range(n_chunks) for op in (('h2d', i), ('kern', i), ('d2h', i))]

        t_1eng_hq = sim_overlap(v1, {'copy_engines': 1, 'hyper_q': True, 'kernel_wait_signal': False}, h, k, d)
        t_2eng_hq = sim_overlap(v1, {'copy_engines': 2, 'hyper_q': True, 'kernel_wait_signal': False}, h, k, d)

        # Ideal 2-engine pipeline lower bound for equal stages: 1.0 + 2 * (1.0 / n_chunks)
        expected_2eng = 1.0 + 2.0 / n_chunks
        assert abs(t_2eng_hq - expected_2eng) < 1e-9, f"n={n_chunks}: got {t_2eng_hq}, expected {expected_2eng}"
        assert t_2eng_hq <= t_1eng_hq <= 3.0 + 1e-9

    print("✓ test_overlap_monotonicity_and_bounds: 2-engine pipeline matches 1 + 2/N exact bound")


def test_gray_launch_overhead_exact():
    """Verify Gray (2019) V100 CUDA Graph overhead percentages and 50-step breakeven."""
    res = launch_overhead_analysis()
    assert abs(res['sync_each']['overhead_pct'] - 69.791667) < 0.05
    assert abs(res['sync_step']['overhead_pct'] - 23.684211) < 0.05
    assert abs(res['graph']['overhead_pct'] - 14.705882) < 0.05
    assert abs(res['sync_each']['total_ms'] - 192.0) < 1e-6
    assert abs(res['sync_step']['total_ms'] - 76.0) < 1e-6
    assert abs(res['graph']['total_ms'] - 68.0) < 1e-6
    assert abs(res['savings_per_step_us'] - 8.0) < 1e-6
    assert abs(res['breakeven_steps'] - 50.0) < 1e-6
    assert res['sync_each']['total_ms'] > res['sync_step']['total_ms'] > res['graph']['total_ms']
    print("✓ test_gray_launch_overhead_exact: 69.8% → 23.7% → 14.7%, 50 steps breakeven")


def main():
    tests = [
        test_h100_1m_wave_quantization,
        test_grid_ceil_and_boundaries,
        test_wave_efficiency_full_and_partial,
        test_harris_pinned_transfer_units,
        test_pcie_x16_unidirectional_bandwidth,
        test_overlap_harris_c1060_and_c2050,
        test_overlap_monotonicity_and_bounds,
        test_gray_launch_overhead_exact,
    ]

    failed = 0
    for test in tests:
        try:
            test()
        except AssertionError as e:
            print(f"✗ {test.__name__}: {e}")
            failed += 1
        except Exception as e:
            print(f"✗ {test.__name__}: {type(e).__name__}: {e}")
            failed += 1

    total = len(tests)
    print(f"\n{total - failed}/{total} tests passed")
    return 0 if failed == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
