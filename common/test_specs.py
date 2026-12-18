"""Unit tests for common/specs.py hardware specifications and ridge points."""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.specs import GPUS, get


class TestSpecs(unittest.TestCase):
    def test_required_gpus_present(self):
        for key in ("a100-sxm", "h100-sxm", "h800", "b200", "gb200", "gb300", "rubin"):
            self.assertIn(key, GPUS)
            self.assertEqual(get(key), GPUS[key])

    def test_rubin_dense_official_specs(self):
        rubin = get("rubin")
        self.assertEqual(rubin.bf16_tflops, 4000)
        self.assertEqual(rubin.fp8_tflops, 17500)
        self.assertEqual(rubin.fp4_tflops, 35000)
        self.assertAlmostEqual(rubin.hbm_tbs, 19.2, places=3)
        self.assertEqual(rubin.nvlink_gbs, 3000)
        # BF16 ridge ~208.3 FLOP/B, FP8 ~911.5, FP4 ~1822.9
        self.assertAlmostEqual(rubin.ridge("bf16"), 4000 / 19.2, places=2)
        self.assertAlmostEqual(rubin.ridge("fp8"), 17500 / 19.2, places=2)
        self.assertAlmostEqual(rubin.ridge("fp4"), 35000 / 19.2, places=2)

    def test_monotonic_dtype_peaks_and_positive_memory(self):
        for key, gpu in GPUS.items():
            self.assertGreater(gpu.hbm_gb, 0, key)
            self.assertGreater(gpu.hbm_tbs, 0, key)
            self.assertGreater(gpu.bf16_tflops, 0, key)
            self.assertGreater(gpu.nvlink_gbs, 0, key)
            self.assertGreater(gpu.tdp_w, 0, key)
            if gpu.fp8_tflops:
                self.assertGreaterEqual(gpu.fp8_tflops, gpu.bf16_tflops, key)
            if gpu.fp4_tflops:
                self.assertGreaterEqual(gpu.fp4_tflops, gpu.fp8_tflops, key)

    def test_h100_ridge_matches_book(self):
        h100 = get("h100-sxm")
        self.assertAlmostEqual(h100.ridge("bf16"), 989 / 3.35, places=2)
        self.assertAlmostEqual(h100.ridge("fp8"), 1979 / 3.35, places=2)
        self.assertTrue(math.isnan(h100.ridge("fp4")))

    def test_gb300_matches_chapter32(self):
        gb300 = get("gb300")
        self.assertEqual(gb300.bf16_tflops, 2500)
        self.assertEqual(gb300.fp8_tflops, 5000)
        self.assertEqual(gb300.fp4_tflops, 15000)
        self.assertAlmostEqual(gb300.hbm_tbs, 8.0, places=2)


if __name__ == "__main__":
    unittest.main()
