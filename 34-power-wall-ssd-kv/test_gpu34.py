#!/usr/bin/env python3
"""Unit tests for GPU-34 power-wall, AFD EP crossover, and MSA2/MFlashKV simulators."""

import unittest

from sim_afd_ep import MoEConfig, ffn_arithmetic_intensity, simulate_ep_point
from sim_power_wall import (
    KernelStage,
    abba_delta_ms,
    effective_freq,
    energy_per_op_ratio,
    simulate_layer_power_spillover,
)
from sim_ssd_kv import (
    MSA2Config,
    block_bytes,
    kv_bytes_per_token,
    lookahead_hiding_analysis,
    megakernel_launch_savings,
    q_outer_atomic_ratio,
    read_amplification,
)


class TestGPU34Simulators(unittest.TestCase):
    def test_msa2_geometry_and_4kib_alignment(self) -> None:
        cfg = MSA2Config()
        self.assertEqual(kv_bytes_per_token(cfg), 17408)
        self.assertEqual(block_bytes(cfg), 4096)
        self.assertAlmostEqual(read_amplification(block_bytes(cfg)), 1.0)
        self.assertGreater(read_amplification(10 * cfg.d_k), 1.5)
        self.assertAlmostEqual(q_outer_atomic_ratio(cfg), 256 / 448, places=6)

    def test_lookahead_and_megakernel(self) -> None:
        hidden = lookahead_hiding_analysis(0.18, 2, 0.30)
        self.assertTrue(hidden["fully_hidden"])
        exposed = lookahead_hiding_analysis(0.18, 2, 0.45)
        self.assertFalse(exposed["fully_hidden"])
        self.assertAlmostEqual(exposed["exposed_ms"], 0.09, places=6)

        mk = megakernel_launch_savings()
        self.assertEqual(mk["mega_kernels"], 136)
        self.assertEqual(mk["rank0_mega_kernels"], 137)
        self.assertGreater(mk["saved_ms"], 0.0)

    def test_afd_ep16_sweet_spot(self) -> None:
        cfg = MoEConfig()
        self.assertLess(ffn_arithmetic_intensity(cfg, 4), ffn_arithmetic_intensity(cfg, 256))
        r8 = simulate_ep_point(cfg, ep=8, tokens_per_gpu=256)
        r16 = simulate_ep_point(cfg, ep=16, tokens_per_gpu=256)
        r32 = simulate_ep_point(cfg, ep=32, tokens_per_gpu=256)
        self.assertAlmostEqual(r8["weight_gb_per_gpu"], 2.0 * r16["weight_gb_per_gpu"], places=6)
        self.assertEqual(r8["bottleneck"], "weight_bw")
        self.assertEqual(r32["bottleneck"], "combine")
        self.assertGreater(r16["tps_per_gpu"], r8["tps_per_gpu"])
        self.assertGreater(r16["tps_per_gpu"], r32["tps_per_gpu"])

    def test_power_wall_spillover_and_abba(self) -> None:
        self.assertLess(effective_freq(1.45, kappa=2.5), 1.0)
        self.assertLess(energy_per_op_ratio(0.85, kappa=2.5), 1.0)

        base = [
            KernelStage("gemm", 1.0, 1.45),
            KernelStage("attn", 0.8, 0.85),
            KernelStage("moe", 1.1, 0.92),
        ]
        tuned = [
            KernelStage("gemm", 0.97, 1.12),
            KernelStage("attn", 0.8, 0.85),
            KernelStage("moe", 1.1, 0.92),
        ]
        r_base = simulate_layer_power_spillover(base)
        r_tuned = simulate_layer_power_spillover(tuned)
        self.assertLess(r_tuned["total_ms"], r_base["total_ms"])

        # Linear drift +0.1 per step cancels out exactly in absolute latency delta under ABBA
        delta_ms = abba_delta_ms([10.0], [9.5 + 0.1], [9.5 + 0.2], [10.0 + 0.3])
        self.assertAlmostEqual(delta_ms, 0.5, places=6)


if __name__ == "__main__":
    unittest.main()
