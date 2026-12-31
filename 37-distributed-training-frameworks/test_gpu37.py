#!/usr/bin/env python3
"""Unit tests for GPU-37 simulator (sim_train_frameworks.py)."""

import unittest

from sim_train_frameworks import (
    ClusterRunConfig,
    ModelTrainSpec,
    checkpoint_ettr_ledger,
    decompose_training_mfu,
    per_gpu_memory_gib,
    pipeline_bubble_fraction,
)


class TestGpu37TrainingFrameworks(unittest.TestCase):
    def test_fsdp2_memory_sharding_fits_80gib(self) -> None:
        llama70 = ModelTrainSpec("Llama-70B", 70.0, 80, 8192, 4096, 1)
        m_fsdp = per_gpu_memory_gib(llama70, tp=8, pp=1, dp=8, zero_stage=3, activation_ckpt="selective")
        # 70B * 16B / 64 = 17.5 GB (~16.3 GiB) static state
        static = m_fsdp["weights_gib"] + m_fsdp["grads_gib"] + m_fsdp["optimizer_gib"]
        self.assertAlmostEqual(static, 70e9 * 16 / 64 / (1024**3), places=2)
        self.assertLess(m_fsdp["total_gib"], 80.0)

    def test_selective_vs_full_activation_ckpt(self) -> None:
        llama70 = ModelTrainSpec("Llama-70B", 70.0, 80, 8192, 4096, 1)
        m_none = per_gpu_memory_gib(llama70, tp=8, pp=4, dp=2, zero_stage=1, activation_ckpt="none")
        m_sel = per_gpu_memory_gib(llama70, tp=8, pp=4, dp=2, zero_stage=1, activation_ckpt="selective")
        m_full = per_gpu_memory_gib(llama70, tp=8, pp=4, dp=2, zero_stage=1, activation_ckpt="full")
        self.assertGreater(m_none["activations_gib"], m_sel["activations_gib"])
        self.assertGreater(m_sel["activations_gib"], m_full["activations_gib"])

    def test_interleaved_pipeline_cuts_bubble(self) -> None:
        b1 = pipeline_bubble_fraction(8, 32, virtual_stages=1)
        b4 = pipeline_bubble_fraction(8, 32, virtual_stages=4)
        self.assertAlmostEqual(b1, 7 / 39, places=6)
        self.assertAlmostEqual(b4, 7 / 135, places=6)
        self.assertLess(b4, b1 / 3.0)

    def test_mfu_3d_beats_naive_fsdp_at_1024_gpus(self) -> None:
        fsdp = decompose_training_mfu(
            ClusterRunConfig("fsdp", 1024, 989.0, 70.0, 4_194_304, 1, 1, 1, 0.33, 0.28, 0.08)
        )
        meg = decompose_training_mfu(
            ClusterRunConfig("meg", 1024, 989.0, 70.0, 4_194_304, 8, 4, 4, 0.08, 0.11, 0.04)
        )
        self.assertGreater(meg["mfu_pct"], fsdp["mfu_pct"] + 15.0)
        self.assertGreater(meg["mfu_pct"], 50.0)

    def test_young_daly_async_ckpt_beats_sync_ettr(self) -> None:
        sync = checkpoint_ettr_ledger(cluster_mtbf_hours=4.0, ckpt_stall_s=120.0, recovery_s=300.0, ckpt_interval_min=30.0)
        async_dcp = checkpoint_ettr_ledger(cluster_mtbf_hours=4.0, ckpt_stall_s=1.8, recovery_s=180.0)
        self.assertGreater(async_dcp["ettr_pct"], sync["ettr_pct"] + 10.0)
        self.assertGreater(async_dcp["ettr_pct"], 95.0)
        self.assertLess(async_dcp["optimal_interval_min"], sync["optimal_interval_min"])

    def test_zero_pp_has_zero_bubble(self) -> None:
        self.assertEqual(pipeline_bubble_fraction(1, 32, 1), 0.0)


if __name__ == "__main__":
    unittest.main()
