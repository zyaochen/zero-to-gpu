#!/usr/bin/env python3
"""Unit tests for GPU-31 Agent workload serving simulator."""

import unittest

from sim_agent_serving import (
    MODELS,
    compaction_summary,
    keep_vs_drop_breakeven,
    prompt_cache_keys_needed,
    session_kv_gb,
    simulate_trajectory_ttl_cost,
    step_cache_pricing,
    ttl_upgrade_breakeven_evictions,
)


class TestGPU31AgentServing(unittest.TestCase):
    def test_step261_kv_breakeven_and_offload_match_chapter(self) -> None:
        m70 = MODELS["llama3-70b"]
        m8 = MODELS["llama3-8b"]
        ctx = 166_721

        self.assertAlmostEqual(session_kv_gb(m70, ctx), 54.6, places=1)
        self.assertAlmostEqual(session_kv_gb(m8, ctx), 21.9, places=1)

        r = keep_vs_drop_breakeven(m70, ctx, num_gpus=8, mfu=0.5)
        self.assertAlmostEqual(r["total_pflop"], 60.0, places=1)
        self.assertAlmostEqual(r["recompute_s"], 15.2, places=1)
        self.assertAlmostEqual(r["hbm_share_pct"], 8.5, places=1)
        self.assertAlmostEqual(r["breakeven_s"], 177.5, delta=1.5)
        self.assertAlmostEqual(r["reload_s"], 0.107, places=3)
        self.assertAlmostEqual(r["reload_speedup"], 142.0, delta=1.0)

        # Longer context raises break-even pause because attention recompute grows quadratically
        r_short = keep_vs_drop_breakeven(m70, 32_768)
        self.assertGreater(r["breakeven_s"], r_short["breakeven_s"])

    def test_ttl_pricing_and_trajectory_replay(self) -> None:
        sc = step_cache_pricing(166_721, 151)
        self.assertAlmostEqual(sc["hit_usd"], 0.087, places=3)
        self.assertAlmostEqual(sc["evict_usd"], 1.05, places=2)
        self.assertAlmostEqual(sc["evict_to_hit_ratio"], 12.0, places=1)

        self.assertAlmostEqual(ttl_upgrade_breakeven_evictions(), 0.75 / 1.15, places=6)

        # Under frequent 3-15 min gaps, 1h TTL eliminates evictions and beats 5m TTL total cost
        s5 = simulate_trajectory_ttl_cost(ttl_sec=300.0, write_mult=1.25, long_gap_prob=0.20, seed=7)
        s1h = simulate_trajectory_ttl_cost(ttl_sec=3600.0, write_mult=2.0, long_gap_prob=0.20, seed=7)
        self.assertGreater(s5["evicted_session_pct"], 50.0)
        self.assertEqual(s1h["total_evictions"], 0)
        self.assertLess(s1h["total_cost_usd"], s5["total_cost_usd"])

    def test_key_sharding_and_compaction(self) -> None:
        self.assertEqual(prompt_cache_keys_needed(600.0, 15.0), 40)
        comp = compaction_summary(MODELS["llama3-70b"], 166_721, 0.70, 156.0, 5000)
        self.assertEqual(comp["ctx_after"], 50_016)
        self.assertAlmostEqual(comp["kv_after_gb"], 16.4, places=1)
        self.assertAlmostEqual(comp["ms_per_compaction_out_tok"], 31.2, places=1)


if __name__ == "__main__":
    unittest.main()
