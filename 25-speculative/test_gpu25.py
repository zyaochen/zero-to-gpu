#!/usr/bin/env python3
"""Unit tests for GPU-25 speculative decoding simulator."""

import unittest

from sim_speculative import (
    DecodeModel,
    analytical_acceptance_rate,
    analytical_output_distribution,
    batch_speculative_speedup,
    decode_verify_intensity,
    expected_tokens_const_alpha,
    expected_tokens_positional,
    optimal_k_const_alpha,
    simulate_rejection_sampling,
    speculative_speedup,
)


class TestGPU25Speculative(unittest.TestCase):
    def test_decode_headroom_matches_chapter_numbers(self) -> None:
        m = DecodeModel()
        r0 = decode_verify_intensity(m, batch=1, k_draft=0, gpu_key="h100-sxm")
        r3 = decode_verify_intensity(m, batch=1, k_draft=3, gpu_key="h100-sxm")
        r7 = decode_verify_intensity(m, batch=1, k_draft=7, gpu_key="h100-sxm")
        self.assertAlmostEqual(r0["weight_gb_per_gpu"], 17.65, places=2)
        self.assertAlmostEqual(r0["t_weight_ms"], 5.27, places=2)
        self.assertAlmostEqual(r0["weight_intensity"], 1.0, places=6)
        self.assertAlmostEqual(r3["weight_intensity"], 4.0, places=6)
        self.assertAlmostEqual(r7["weight_intensity"], 8.0, places=6)
        self.assertAlmostEqual(r0["ridge"], 989.0 / 3.35, places=2)

    def test_rejection_sampling_is_exact_and_lossless(self) -> None:
        p = [0.40, 0.30, 0.15, 0.10, 0.05]
        q = [0.25, 0.35, 0.20, 0.10, 0.10]
        # Analytical identity: output distribution equals p identically
        exact = analytical_output_distribution(p, q)
        for ex, px in zip(exact, p):
            self.assertAlmostEqual(ex, px, places=12)
        self.assertAlmostEqual(analytical_acceptance_rate(p, p), 1.0, places=12)
        self.assertAlmostEqual(analytical_acceptance_rate([1.0, 0.0], [0.0, 1.0]), 0.0, places=12)

        mc = simulate_rejection_sampling(p, q, trials=100_000, seed=7)
        self.assertLess(mc["tv_distance"], 0.005)
        self.assertAlmostEqual(mc["empirical_alpha"], mc["analytical_alpha"], delta=0.005)

    def test_alpha_k_formula_and_chapter_cross_checks(self) -> None:
        # Boundary conditions
        self.assertEqual(expected_tokens_const_alpha(0.0, 5), 1.0)
        self.assertEqual(expected_tokens_const_alpha(1.0, 5), 6.0)
        self.assertEqual(expected_tokens_const_alpha(0.85, 0), 1.0)

        # DeepSeek-V3 MTP K=1
        self.assertAlmostEqual(expected_tokens_const_alpha(0.85, 1), 1.85, places=6)
        self.assertAlmostEqual(expected_tokens_const_alpha(0.90, 1), 1.90, places=6)

        # Chapter 3 worked examples
        self.assertAlmostEqual(expected_tokens_const_alpha(0.85, 3), 3.19, places=2)
        self.assertAlmostEqual(expected_tokens_const_alpha(0.85, 7), 4.85, places=2)
        self.assertAlmostEqual(expected_tokens_const_alpha(0.90, 3), 3.44, places=2)
        self.assertAlmostEqual(expected_tokens_const_alpha(0.90, 7), 5.70, places=2)

        self.assertAlmostEqual(speculative_speedup(0.85, 3, 0.05), 2.77, places=2)
        self.assertAlmostEqual(speculative_speedup(0.85, 7, 0.05), 3.59, places=2)
        self.assertAlmostEqual(speculative_speedup(0.90, 3, 0.05), 2.99, places=2)
        self.assertAlmostEqual(speculative_speedup(0.90, 7, 0.05), 4.22, places=2)

        # Positional formula reduces to constant-alpha formula when all alpha_i equal
        self.assertAlmostEqual(
            expected_tokens_positional([0.85] * 5),
            expected_tokens_const_alpha(0.85, 5),
            places=12,
        )
        # Higher draft cost c reduces optimal K*
        k_cheap, s_cheap = optimal_k_const_alpha(0.85, 0.05)
        k_costly, s_costly = optimal_k_const_alpha(0.85, 0.20)
        self.assertGreater(s_cheap, s_costly)
        self.assertGreaterEqual(k_cheap, k_costly)

    def test_batch_size_speedup_monotonically_collapses(self) -> None:
        m = DecodeModel()
        batches = (1, 16, 64, 128, 256, 512)
        speedups = [
            batch_speculative_speedup(m, batch=b, k=5, alpha=0.80, c=0.05, ctx=512)["speedup"]
            for b in batches
        ]
        for s_prev, s_next in zip(speedups, speedups[1:]):
            self.assertGreater(s_prev, s_next)
        # At small batch speedup > 2x; once compute-bound at large batch speedup drops below 1x
        self.assertGreater(speedups[0], 2.0)
        self.assertLess(speedups[-1], 1.0)


if __name__ == "__main__":
    unittest.main()
