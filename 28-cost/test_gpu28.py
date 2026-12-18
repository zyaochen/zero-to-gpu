#!/usr/bin/env python3
"""Unit tests for GPU-28 inference cost economics simulator."""

import unittest

from sim_cost import (
    app_bill_per_1k_requests,
    cost_per_million_tokens,
    llama70b_batch_cost,
    power_share_of_gpu_hour,
    reconcile_deepseek_ledger,
    required_tps_for_price,
)


class TestGPU28Cost(unittest.TestCase):
    def test_core_formula_and_inverse_identity(self) -> None:
        c = cost_per_million_tokens(2.0, 1850.0, 1.0)
        self.assertAlmostEqual(c, 0.3003, places=4)
        self.assertAlmostEqual(required_tps_for_price(c, 2.0, 1.0), 1850.0, places=6)
        # Halving utilization doubles cost exactly
        self.assertAlmostEqual(cost_per_million_tokens(2.0, 1850.0, 0.5), 2.0 * c, places=9)
        # LMSYS H100 reproduction
        self.assertAlmostEqual(cost_per_million_tokens(2.0, 22300.0 / 8.0, 1.0), 0.199, places=3)

    def test_llama70b_batch_curve_matches_chapter(self) -> None:
        r1 = llama70b_batch_cost(1)
        r8 = llama70b_batch_cost(8)
        r64 = llama70b_batch_cost(64)

        self.assertAlmostEqual(r1["step_ms"], 5.32, places=2)
        self.assertAlmostEqual(r1["tps_per_gpu"], 23.5, places=1)
        self.assertAlmostEqual(r1["usd_per_1m"], 23.639, places=3)

        self.assertAlmostEqual(r8["step_ms"], 5.67, places=2)
        self.assertAlmostEqual(r8["tps_per_gpu"], 176.4, places=1)
        self.assertAlmostEqual(r8["usd_per_1m"], 3.150, places=3)

        self.assertAlmostEqual(r64["step_ms"], 8.47, places=2)
        self.assertAlmostEqual(r64["tps_per_gpu"], 944.1, places=1)
        self.assertAlmostEqual(r64["usd_per_1m"], 0.588, places=3)
        self.assertTrue(r64["fits_hbm"])
        self.assertGreater(r1["usd_per_1m"] / r64["usd_per_1m"], 40.0)

        self.assertAlmostEqual(llama70b_batch_cost(64, utilization=0.8)["usd_per_1m"], 0.736, places=3)
        self.assertAlmostEqual(llama70b_batch_cost(64, utilization=0.5)["usd_per_1m"], 1.177, places=3)

    def test_deepseek_ledger_and_node_second_reconciliation(self) -> None:
        ds = reconcile_deepseek_ledger()
        self.assertAlmostEqual(ds["daily_cost_usd"], 87072.0, places=2)
        self.assertAlmostEqual(ds["peak_daily_cost_usd"], 106752.0, places=2)
        self.assertAlmostEqual(ds["peak_overspend_pct"], 22.6, places=1)
        self.assertAlmostEqual(ds["avg_to_peak_ratio"], 0.8156, places=3)
        self.assertAlmostEqual(ds["total_rev_usd"], 562100.0, places=2)
        self.assertAlmostEqual(ds["output_rev_share"], 0.6545, places=3)
        self.assertAlmostEqual(ds["blended_cost_1m"], 0.1122, places=4)
        self.assertAlmostEqual(ds["implied_avg_nodes"], 226.9, places=1)
        self.assertAlmostEqual(ds["prefill_node_share"], 0.421, places=3)
        self.assertAlmostEqual(ds["input_cost_1m"], 0.0603, places=4)
        self.assertAlmostEqual(ds["output_cost_1m"], 0.3003, places=4)
        self.assertAlmostEqual(ds["out_to_in_cost_ratio"], 4.98, places=2)
        self.assertAlmostEqual(ds["out_to_in_price_ratio"], 3.98, places=2)

    def test_power_share_and_caller_bills(self) -> None:
        p10 = power_share_of_gpu_hour(700.0, 0.10, 2.0)
        p20 = power_share_of_gpu_hour(700.0, 0.20, 2.0)
        self.assertAlmostEqual(p10["share_pct"], 3.5, places=4)
        self.assertAlmostEqual(p20["share_pct"], 7.0, places=4)

        chat = app_bill_per_1k_requests(2000, 0.50, 500)
        rag = app_bill_per_1k_requests(20000, 0.20, 500)
        agent = app_bill_per_1k_requests(30000, 0.80, 1000)

        self.assertAlmostEqual(chat["cached_usd_per_1k"], 3.344, places=3)
        self.assertAlmostEqual(chat["uncached_usd_per_1k"], 4.620, places=3)
        self.assertAlmostEqual(chat["input_share_pct"], 40.8, places=1)

        self.assertAlmostEqual(rag["cached_usd_per_1k"], 23.276, places=3)
        self.assertAlmostEqual(rag["uncached_usd_per_1k"], 28.380, places=3)
        self.assertAlmostEqual(rag["input_share_pct"], 91.5, places=1)

        self.assertAlmostEqual(agent["cached_usd_per_1k"], 12.936, places=3)
        self.assertAlmostEqual(agent["uncached_usd_per_1k"], 43.560, places=3)
        self.assertAlmostEqual(agent["input_share_pct"], 69.4, places=1)


if __name__ == "__main__":
    unittest.main()
