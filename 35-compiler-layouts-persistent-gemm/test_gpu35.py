#!/usr/bin/env python3
"""Unit tests for GPU-35 compiler layouts, 9-step GEMM, and parallel scan simulator."""

import unittest

from sim_layout_gemm_scan import (
    BlockedLayoutSpec,
    analyze_gemm_evolution,
    block_scaled_k_offsets,
    check_persistent_phase_parity,
    grid_inclusive_scan,
    rle_compress,
    rle_decompress_output_centric,
    scan_workspace_bytes,
    simulate_grouped_gemm_dispatch,
    smem_bank_conflicts,
    warp_inclusive_scan,
)


class TestGPU35(unittest.TestCase):
    def test_gemm_9_step_monotonic_and_peak(self):
        rows = analyze_gemm_evolution(4096, 4096, 4096)
        self.assertEqual(len(rows), 9)
        times = [r["time_ms"] for r in rows]
        self.assertEqual(times, sorted(times, reverse=True))
        # Step 4 TMA jump > 100x over baseline
        self.assertGreater(rows[3]["speedup"], 100.0)
        # Step 9 reaches ~744x and >1.4 PFLOPS
        self.assertGreater(rows[8]["speedup"], 700.0)
        self.assertGreater(rows[8]["tflops"], 1400.0)
        # Macro tile AI increases from 128x128 (64 F/B) to 256x256 (128) to 512x256 (170.7)
        self.assertAlmostEqual(rows[0]["tile_ai"], 64.0, places=2)
        self.assertAlmostEqual(rows[7]["tile_ai"], 128.0, places=2)
        self.assertGreater(rows[8]["tile_ai"], rows[7]["tile_ai"])

    def test_persistent_barrier_phase_parity(self):
        ok_4096, k_tiles = check_persistent_phase_parity(4096, 64, 4)
        self.assertTrue(ok_4096)
        self.assertEqual(k_tiles, 64)
        # K_TILES = 6 is not divisible by 2*PIPE_DEPTH = 8 -> parity leak
        ok_bad, _ = check_persistent_phase_parity(384, 64, 4)
        self.assertFalse(ok_bad)

    def test_swizzle_eliminates_32_way_bank_conflict(self):
        self.assertEqual(smem_bank_conflicts(32, 32, swizzle=False), 32)
        self.assertEqual(smem_bank_conflicts(32, 32, swizzle=True), 1)

    def test_gluon_blocked_layout_tiling_and_broadcast(self):
        layout = BlockedLayoutSpec(
            size_per_thread=(2, 4), threads_per_warp=(16, 2), warps_per_cta=(2, 2)
        )
        self.assertEqual(layout.block_shape, (64, 16))
        big = layout.analyze_tensor((128, 128))
        self.assertEqual(big["mode"], "tiling")
        self.assertEqual(big["regs_per_thread"], 128)
        small = layout.analyze_tensor((32, 8))
        self.assertEqual(small["mode"], "broadcast")
        self.assertEqual(small["broadcast_factor"], 4)
        self.assertEqual(small["physical_slots"], 1024)

    def test_block_scaled_packing_offsets(self):
        nv = block_scaled_k_offsets("nvfp4", 256)
        self.assertEqual(nv["offs_k_a_bytes"], 128)
        self.assertEqual(nv["offs_k_b_bytes"], 128)
        self.assertEqual(nv["scale_cols_per_step"], 16)
        mixed = block_scaled_k_offsets("mixed_fp8_fp4", 128)
        self.assertEqual(mixed["offs_k_a_bytes"], 128)
        self.assertEqual(mixed["offs_k_b_bytes"], 64)
        self.assertEqual(mixed["scale_cols_per_step"], 4)

    def test_grouped_gemm_dispatch_balance(self):
        uni = simulate_grouped_gemm_dispatch([(1024, 1024, 4096)] * 8, 128, 128, 128)
        self.assertAlmostEqual(uni["imbalance_ratio"], 1.0, places=5)
        skew = simulate_grouped_gemm_dispatch(
            [(2048, 2048, 8192), (128, 128, 4096)], 128, 128, 128
        )
        self.assertGreater(skew["imbalance_ratio"], 1.0)

    def test_warp_and_grid_scan_exactness(self):
        self.assertEqual(warp_inclusive_scan([1, 2, 3, 4, 5, 6, 7, 8]), [1, 3, 6, 10, 15, 21, 28, 36])
        data = [(i * 7 + 3) % 19 for i in range(2500)]
        got = grid_inclusive_scan(data, block_size=64)
        expected = []
        acc = 0
        for v in data:
            acc += v
            expected.append(acc)
        self.assertEqual(got, expected)

    def test_rle_compress_and_output_centric_decompress(self):
        sample = list("AAABBCCCCA")
        syms, starts, lens = rle_compress(sample, block_size=4)
        self.assertEqual(syms, ["A", "B", "C", "A"])
        self.assertEqual(starts, [0, 3, 5, 9])
        self.assertEqual(lens, [3, 2, 4, 1])
        self.assertEqual(rle_decompress_output_centric(syms, lens, block_size=4), sample)

        # Skewed run lengths (1000 + 1 + 500)
        long_sample = ["X"] * 1000 + ["Y"] + ["Z"] * 500
        s2, _, l2 = rle_compress(long_sample, block_size=64)
        self.assertEqual(l2, [1000, 1, 500])
        self.assertEqual(rle_decompress_output_centric(s2, l2, block_size=64), long_sample)

    def test_scan_workspace_monotonic(self):
        w1 = scan_workspace_bytes(1024)
        w2 = scan_workspace_bytes(1_048_576)
        self.assertGreater(w2, w1)
        self.assertEqual(w1, 1024 * 4 + 2 * 1 * 4 + 4096)


if __name__ == "__main__":
    unittest.main()
