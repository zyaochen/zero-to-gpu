#!/usr/bin/env python3
"""Unit tests for GPU-29 SGLang vs vLLM tradeoff simulator."""

import unittest

from sim_engine_tradeoff import (
    chunked_prefill_tradeoff,
    cpu_overlap_analysis,
    max_budget_for_itl_slo,
    prefix_reuse,
    simulate_multi_instance_routing,
)


class TestGPU29EngineTradeoff(unittest.TestCase):
    def test_prefix_cache_granularity_matches_chapter(self) -> None:
        self.assertEqual(prefix_reuse(30, 16)["reused_tokens"], 16)
        self.assertAlmostEqual(prefix_reuse(30, 16)["reuse_ratio"], 16 / 30, places=6)
        self.assertEqual(prefix_reuse(100, 16)["reused_tokens"], 96)
        self.assertAlmostEqual(prefix_reuse(100, 16)["reuse_ratio"], 0.96, places=6)
        self.assertEqual(prefix_reuse(1000, 16)["reused_tokens"], 992)
        self.assertAlmostEqual(prefix_reuse(1000, 16)["reuse_ratio"], 0.992, places=6)
        self.assertAlmostEqual(prefix_reuse(4096, 16)["reuse_ratio"], 1.0, places=6)
        # Token-level radix (block_size=1) always reuses 100%
        self.assertAlmostEqual(prefix_reuse(30, 1)["reuse_ratio"], 1.0, places=6)

    def test_chunked_prefill_budget_matches_chapter(self) -> None:
        r2k = chunked_prefill_tradeoff(32768, 2048)
        r8k = chunked_prefill_tradeoff(32768, 8192)

        self.assertEqual(r2k["prefill_per_step"], 1984)
        self.assertEqual(r2k["steps"], 17)
        self.assertAlmostEqual(r2k["prefill_chunk_ms"], 70.8, places=1)
        self.assertAlmostEqual(r2k["itl_ms"], 79.2, places=1)
        self.assertAlmostEqual(r2k["ttft_s"], 1.31, places=2)

        self.assertEqual(r8k["prefill_per_step"], 8128)
        self.assertEqual(r8k["steps"], 5)
        self.assertAlmostEqual(r8k["prefill_chunk_ms"], 290.0, places=1)
        self.assertAlmostEqual(r8k["itl_ms"], 298.4, places=1)
        self.assertAlmostEqual(r8k["ttft_s"], 1.21, places=2)
        self.assertAlmostEqual(r8k["unchunked_prefill_ms"], 1169.0, places=0)

        # Max budget inverted from ITL SLO satisfies the SLO
        b_slo = max_budget_for_itl_slo(100.0)
        self.assertLessEqual(chunked_prefill_tradeoff(32768, b_slo)["itl_ms"], 100.0)
        self.assertGreater(chunked_prefill_tradeoff(32768, b_slo + 1)["itl_ms"], 100.0)

    def test_cpu_overlap_identities(self) -> None:
        c05 = cpu_overlap_analysis(5.0, 0.5)
        c10 = cpu_overlap_analysis(5.0, 1.0)
        c50 = cpu_overlap_analysis(5.0, 5.0)

        self.assertAlmostEqual(c05["speedup"], 1.10, places=6)
        self.assertAlmostEqual(c05["serial_gpu_wait_pct"], 0.5 / 5.5 * 100.0, places=4)
        self.assertAlmostEqual(c10["speedup"], 1.20, places=6)
        self.assertAlmostEqual(c10["serial_gpu_wait_pct"], 1.0 / 6.0 * 100.0, places=4)
        self.assertAlmostEqual(c50["speedup"], 2.00, places=6)
        self.assertAlmostEqual(c50["serial_gpu_wait_pct"], 50.0, places=4)

    def test_routing_cache_aware_beats_round_robin_and_balances_skew(self) -> None:
        rr = simulate_multi_instance_routing("round_robin", skew_exponent=0.0)
        ca = simulate_multi_instance_routing("cache_aware", skew_exponent=0.0)
        self.assertGreater(ca["hit_rate"], rr["hit_rate"] + 0.3)

        # Under heavy Zipf skew, cache_aware keeps max/mean load much tighter than pure sticky
        st_skew = simulate_multi_instance_routing("sticky", skew_exponent=1.5)
        ca_skew = simulate_multi_instance_routing("cache_aware", skew_exponent=1.5, max_imbalance_ratio=1.2)
        self.assertLess(ca_skew["max_to_mean_load"], st_skew["max_to_mean_load"])


if __name__ == "__main__":
    unittest.main()
