#!/usr/bin/env python3
"""Unit tests for GPU-30 hybrid linear-attention serving simulator."""

import unittest

from sim_linear_attn import (
    KIMI_LINEAR,
    QWEN3_NEXT,
    baseline_full_kv_bytes_per_token,
    checkpoint_memory_gb,
    crossover_context_tokens,
    dual_pool_capacity,
    gated_delta_recurrence_step,
    kv_bytes_per_token,
    optimal_pool_ratio_for_ctx,
    request_memory_comparison,
    state_bytes_per_request,
)


class TestGPU30LinearAttention(unittest.TestCase):
    def test_qwen3_next_and_kimi_linear_memory_matches_chapter(self) -> None:
        # Qwen3-Next: 24576 B/tok KV, 37.75 MB BF16 / 75.50 MB FP32 state, crossover at 3072 tok
        self.assertEqual(kv_bytes_per_token(QWEN3_NEXT), 24576)
        self.assertAlmostEqual(state_bytes_per_request(QWEN3_NEXT, 2) / 1e6, 37.75, places=2)
        self.assertAlmostEqual(state_bytes_per_request(QWEN3_NEXT, 4) / 1e6, 75.50, places=2)
        self.assertAlmostEqual(crossover_context_tokens(QWEN3_NEXT, 4), 3072.0, places=4)
        self.assertAlmostEqual(crossover_context_tokens(QWEN3_NEXT, 2), 1536.0, places=4)

        q4k = request_memory_comparison(QWEN3_NEXT, 4096, 4)
        q32k = request_memory_comparison(QWEN3_NEXT, 32768, 4)
        q256k = request_memory_comparison(QWEN3_NEXT, 262144, 4)
        self.assertAlmostEqual(q4k["kv_gb"], 0.101, places=3)
        self.assertAlmostEqual(q4k["total_gb"], 0.176, places=3)
        self.assertAlmostEqual(q32k["kv_gb"], 0.805, places=3)
        self.assertAlmostEqual(q32k["total_gb"], 0.881, places=3)
        self.assertAlmostEqual(q256k["kv_gb"], 6.442, places=3)
        self.assertAlmostEqual(q256k["total_gb"], 6.518, places=3)

        # Kimi Linear: 8064 B/tok vs 31104 full MLA (25.9%), 41.94 MB FP32 state
        self.assertEqual(kv_bytes_per_token(KIMI_LINEAR), 8064)
        self.assertEqual(baseline_full_kv_bytes_per_token(KIMI_LINEAR), 31104)
        self.assertAlmostEqual(kv_bytes_per_token(KIMI_LINEAR) / baseline_full_kv_bytes_per_token(KIMI_LINEAR), 7 / 27, places=6)
        self.assertAlmostEqual(state_bytes_per_request(KIMI_LINEAR, 4) / 1e6, 41.94, places=2)

        self.assertAlmostEqual(request_memory_comparison(KIMI_LINEAR, 4096, 4)["savings_pct"], 41.2, places=1)
        self.assertAlmostEqual(request_memory_comparison(KIMI_LINEAR, 131072, 4)["savings_pct"], 73.0, places=1)
        self.assertAlmostEqual(request_memory_comparison(KIMI_LINEAR, 1048576, 4)["savings_pct"], 73.9, places=1)

    def test_checkpoint_and_dual_pool_allocation(self) -> None:
        ck256 = checkpoint_memory_gb(QWEN3_NEXT, 32768, 256, 4)
        self.assertEqual(ck256["num_checkpoints"], 128)
        self.assertAlmostEqual(ck256["checkpoint_gb"], 9.66, places=2)
        self.assertGreater(ck256["ckpt_to_kv_ratio"], 10.0)

        dp = dual_pool_capacity(QWEN3_NEXT, cache_budget_gb=40.0, mamba_full_memory_ratio=0.9, state_dtype_bytes=4)
        self.assertAlmostEqual(dp["state_pool_gb"], 18.95, places=2)
        self.assertAlmostEqual(dp["kv_pool_gb"], 21.05, places=2)
        self.assertEqual(dp["max_reqs_state"], 250)
        self.assertEqual(dp["max_tokens_kv"], 856633)
        self.assertAlmostEqual(dp["balanced_avg_ctx"], 3426.5, places=0)

        # Extra buffer halves max concurrency at non-spec 2x
        dp2x = dual_pool_capacity(QWEN3_NEXT, 40.0, 0.9, 4, extra_buffer_mult=2.0)
        self.assertEqual(dp2x["max_reqs_state"], 125)

        # Optimal ratio matches balanced context exactly (up to integer floor)
        opt_r = optimal_pool_ratio_for_ctx(QWEN3_NEXT, 16384.0)
        dp_opt = dual_pool_capacity(QWEN3_NEXT, 40.0, opt_r, 4)
        self.assertAlmostEqual(dp_opt["balanced_avg_ctx"], 16384.0, delta=250.0)

    def test_gated_delta_and_kda_recurrence_identities(self) -> None:
        d = 4
        state = [[0.0] * d for _ in range(d)]
        # Unit key vector e_0: exact delta-rule write sets column 0 to v when beta=1, alpha=1
        k = [1.0, 0.0, 0.0, 0.0]
        v1 = [2.0, 3.0, 4.0, 5.0]
        s1 = gated_delta_recurrence_step(state, k, v1, alpha=1.0, beta=1.0)
        self.assertEqual(len(s1), d)
        self.assertEqual(len(s1[0]), d)
        for r in range(d):
            self.assertAlmostEqual(s1[r][0], v1[r], places=12)

        # Alpha = 0 wipes previous state completely
        s_wiped = gated_delta_recurrence_step(s1, [0.0, 1.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0], alpha=0.0, beta=1.0)
        for r in range(d):
            self.assertAlmostEqual(s_wiped[r][0], 0.0, places=12)
            self.assertAlmostEqual(s_wiped[r][1], 1.0, places=12)

        # Per-channel KDA decay decays column 0 by 0.5 while wiping column 1 by 0.0
        s_kda = gated_delta_recurrence_step(s1, [0.0, 0.0, 1.0, 0.0], [0.0] * d, alpha=[0.5, 0.0, 1.0, 1.0], beta=0.0)
        for r in range(d):
            self.assertAlmostEqual(s_kda[r][0], 0.5 * v1[r], places=12)


if __name__ == "__main__":
    unittest.main()
