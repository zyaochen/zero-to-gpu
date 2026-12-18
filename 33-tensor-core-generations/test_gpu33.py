#!/usr/bin/env python3
"""Unit tests for GPU-33 Tensor Core generational scaling simulator."""

import unittest

from sim_tc_generations import (
    GENERATIONS,
    fa3_ablation_summary,
    fma_per_sm_clk,
    inferred_clock_ghz,
    issue_interval_cycles,
    overlap_pipeline_ms,
    ridge_flop_per_byte,
    smem_bytes_per_sm_clk,
    verified_peak_tflops,
)


class TestGPU33TensorCoreGenerations(unittest.TestCase):
    def test_four_generations_specs_and_peak_identity(self) -> None:
        by_key = {g.key: g for g in GENERATIONS}
        self.assertEqual(fma_per_sm_clk(by_key["v100"]), 512)
        self.assertEqual(fma_per_sm_clk(by_key["t4"]), 512)
        self.assertEqual(fma_per_sm_clk(by_key["a100-40g"]), 1024)
        self.assertEqual(fma_per_sm_clk(by_key["h100-sxm"]), 2048)

        # Peak verification formula matches published dense specs
        self.assertAlmostEqual(verified_peak_tflops(by_key["v100"]), 125.3, places=1)
        self.assertAlmostEqual(verified_peak_tflops(by_key["a100-40g"]), 311.9, places=1)
        self.assertAlmostEqual(inferred_clock_ghz(40, 512, 65.0), 1.59, places=2)
        self.assertAlmostEqual(inferred_clock_ghz(132, 2048, 989.5), 1.83, places=2)

        # Ridge points match chapter numbers (T4 > V100 despite half peak!)
        self.assertAlmostEqual(ridge_flop_per_byte(by_key["v100"]), 138.9, places=1)
        self.assertAlmostEqual(ridge_flop_per_byte(by_key["t4"]), 203.1, places=1)
        self.assertAlmostEqual(ridge_flop_per_byte(by_key["a100-40g"]), 200.6, places=1)
        self.assertAlmostEqual(ridge_flop_per_byte(by_key["h100-sxm"]), 295.4, places=1)
        self.assertGreater(ridge_flop_per_byte(by_key["t4"]), ridge_flop_per_byte(by_key["v100"]))

        # sm_90a is architecture-accelerated and not forward-compatible
        self.assertFalse(by_key["h100-sxm"].forward_compat)
        self.assertTrue(by_key["a100-40g"].forward_compat)

    def test_issue_cadence_and_smem_pressure_ledgers(self) -> None:
        self.assertAlmostEqual(issue_interval_cycles(512, 16, 16, 16), 8.0, places=6)
        self.assertAlmostEqual(issue_interval_cycles(1024, 16, 8, 16), 2.0, places=6)
        self.assertAlmostEqual(issue_interval_cycles(2048, 16, 8, 16), 1.0, places=6)
        self.assertAlmostEqual(issue_interval_cycles(2048, 64, 256, 16), 128.0, places=6)
        # wgmma m64n256k16 does 128x the FMAs of mma.sync m16n8k16
        self.assertEqual((64 * 256 * 16) // (16 * 8 * 16), 128)

        # 64x64 FP16 tile: SMEM bytes/SM/clk doubles each generation (32 -> 64 -> 128)
        self.assertAlmostEqual(smem_bytes_per_sm_clk(512, 64, 64), 32.0, places=6)
        self.assertAlmostEqual(smem_bytes_per_sm_clk(1024, 64, 64), 64.0, places=6)
        self.assertAlmostEqual(smem_bytes_per_sm_clk(2048, 64, 64), 128.0, places=6)
        # Larger tile reduces SMEM bandwidth pressure monotonically
        self.assertLess(smem_bytes_per_sm_clk(2048, 64, 256), smem_bytes_per_sm_clk(2048, 64, 64))

    def test_fa3_ablation_and_overlap_model(self) -> None:
        fa = fa3_ablation_summary()
        self.assertAlmostEqual(fa["tc_to_sfu_ratio"], 989.0 / 3.9, places=2)
        self.assertAlmostEqual(fa["ablation_tflops_gain_pct"], 16.0, places=1)
        self.assertAlmostEqual(fa["ablation_time_drop_pct"], 13.8, places=1)

        ov = overlap_pipeline_ms(t_gemm=2.0, t_mem=1.5, t_sfu=1.2)
        self.assertAlmostEqual(ov["serial_ms"], 4.7, places=6)
        self.assertAlmostEqual(ov["full_overlap_ms"], 2.0, places=6)
        self.assertLess(ov["full_overlap_ms"], ov["mem_overlap_only_ms"])
        self.assertLess(ov["full_overlap_ms"], ov["sfu_overlap_only_ms"])


if __name__ == "__main__":
    unittest.main()
