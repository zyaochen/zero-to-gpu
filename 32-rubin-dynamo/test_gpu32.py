#!/usr/bin/env python3
"""Unit tests for GPU-32 Rubin and Dynamo time-ledger simulator."""

import unittest

from sim_rubin_dynamo import (
    DeepSeekV3Config,
    decode_step_ledger,
    gpu_ridge_table,
    mla_kv_bytes_per_token,
    normalize_rack_spec,
    nvfp4_effective_bits,
)


class TestGPU32RubinDynamo(unittest.TestCase):
    def test_hardware_normalization_and_ridge_points(self) -> None:
        # GB300 NVL72 rack 720 PF sparse FP8 -> 5 PF dense per GPU; 1080 PF dense FP4 -> 15 PF per GPU
        self.assertAlmostEqual(normalize_rack_spec(720.0, 72, is_sparse=True), 5.0, places=6)
        self.assertAlmostEqual(normalize_rack_spec(1080.0, 72, is_sparse=False), 15.0, places=6)

        rows = {r["key"]: r for r in gpu_ridge_table()}
        self.assertAlmostEqual(rows["h100-sxm"]["ridge_bf16"], 295.2, delta=1.0)
        self.assertAlmostEqual(rows["h100-sxm"]["ridge_fp8"], 590.7, delta=1.0)
        self.assertAlmostEqual(rows["gb300"]["ridge_bf16"], 312.5, places=1)
        self.assertAlmostEqual(rows["gb300"]["ridge_fp8"], 625.0, places=1)
        self.assertAlmostEqual(rows["gb300"]["ridge_fp4"], 1875.0, places=1)
        self.assertAlmostEqual(rows["rubin"]["ridge_bf16"], 208.3, places=1)
        self.assertAlmostEqual(rows["rubin"]["ridge_fp8"], 911.5, places=1)
        self.assertAlmostEqual(rows["rubin"]["ridge_fp4"], 1822.9, places=1)

        # Rubin BF16 ridge is LOWER than GB300 because HBM BW grew 2.40x > BF16 1.60x
        self.assertLess(rows["rubin"]["ridge_bf16"], rows["gb300"]["ridge_bf16"])

    def test_nvfp4_and_mla_kv_accounting(self) -> None:
        self.assertAlmostEqual(nvfp4_effective_bits(), 4.5, places=6)
        self.assertAlmostEqual(16.0 / nvfp4_effective_bits(), 3.5556, places=3)
        self.assertAlmostEqual(8.0 / nvfp4_effective_bits(), 1.7778, places=3)

        cfg = DeepSeekV3Config()
        self.assertEqual(mla_kv_bytes_per_token(cfg, "bf16"), 70272)
        self.assertEqual(mla_kv_bytes_per_token(cfg, "fp8"), 35136)

    def test_deepseek_v3_five_step_case_matches_chapter(self) -> None:
        gb_base = decode_step_ledger("gb300", weight_dtype="fp8", kv_dtype="bf16")
        gb_q = decode_step_ledger("gb300", weight_dtype="nvfp4", kv_dtype="fp8")
        rb_base = decode_step_ledger("rubin", weight_dtype="fp8", kv_dtype="bf16")
        rb_q = decode_step_ledger("rubin", weight_dtype="nvfp4", kv_dtype="fp8")

        self.assertAlmostEqual(gb_base["weight_gb_per_gpu"], 9.32, places=2)
        self.assertAlmostEqual(gb_q["weight_gb_per_gpu"], 5.24, places=2)
        self.assertAlmostEqual(gb_base["kv_gb_per_gpu"], 18.42, places=2)
        self.assertAlmostEqual(gb_q["kv_gb_per_gpu"], 9.21, places=2)
        self.assertAlmostEqual(gb_base["kv_share_pct"], 66.4, places=1)
        self.assertAlmostEqual(gb_base["a2a_mb"], 638.58, places=2)

        self.assertAlmostEqual(gb_base["t_mem_ms"], 3.47, places=2)
        self.assertAlmostEqual(gb_base["t_comm_ms"], 0.71, places=2)
        self.assertAlmostEqual(gb_base["t_comp_ms"], 0.95, places=2)

        self.assertAlmostEqual(rb_base["t_mem_ms"], 1.44, places=2)
        self.assertAlmostEqual(rb_base["t_comm_ms"], 0.43, places=2)
        self.assertAlmostEqual(rb_base["t_comp_ms"], 0.27, places=2)
        self.assertAlmostEqual(gb_base["t_mem_ms"] / rb_base["t_mem_ms"], 2.40, places=2)

        self.assertAlmostEqual(gb_q["t_mem_ms"], 1.81, places=2)
        self.assertAlmostEqual(gb_q["comm_to_mem_pct"], 39.1, delta=0.5)
        self.assertAlmostEqual(rb_q["t_mem_ms"], 0.75, places=2)
        self.assertAlmostEqual(rb_q["comm_to_mem_pct"], 56.6, delta=0.5)

        # Quantizing KV saves more than quantizing weights alone at ctx=4096 (KV is 66% of bytes)
        rb_w_only = decode_step_ledger("rubin", weight_dtype="nvfp4", kv_dtype="bf16")
        rb_kv_only = decode_step_ledger("rubin", weight_dtype="fp8", kv_dtype="fp8")
        self.assertLess(rb_kv_only["t_mem_ms"], rb_w_only["t_mem_ms"])


if __name__ == "__main__":
    unittest.main()
