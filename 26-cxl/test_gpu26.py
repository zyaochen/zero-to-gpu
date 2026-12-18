#!/usr/bin/env python3
"""Unit tests for GPU-26 CXL KV offload simulator."""

import unittest

from sim_cxl_kv import (
    MODELS,
    access_coordinates,
    cxl_card_effective_bw_gbs,
    kv_bytes_per_token,
    link_bw_gbs,
    reload_vs_recompute,
    request_kv_bytes,
    tier_request_capacity,
    writeback_policy_traffic_gbs,
)


class TestGPU26CXL(unittest.TestCase):
    def test_llama70b_kv_geometry_and_tier_capacity(self) -> None:
        m70 = MODELS["llama3-70b"]
        self.assertEqual(kv_bytes_per_token(m70), 327680)
        self.assertEqual(request_kv_bytes(m70, 1, tp=8), 40960)
        self.assertAlmostEqual(request_kv_bytes(m70, 4096) / 1e9, 1.342, places=3)
        self.assertAlmostEqual(request_kv_bytes(m70, 16384) / 1e9, 5.369, places=3)
        self.assertAlmostEqual(request_kv_bytes(m70, 16384, tp=8) / 1e9, 0.6711, places=4)
        self.assertAlmostEqual(tier_request_capacity(477.6, m70, 16384), 88.96, places=2)
        self.assertAlmostEqual(tier_request_capacity(128.0, m70, 16384), 23.84, places=2)

    def test_access_coordinates_sum_latency_and_min_bandwidth(self) -> None:
        # Link BW formula: PCIe 5.0 x16 = 64 GB/s, CXL 3.0 x16 = 128 GB/s, CXL 4.0 x16 = 256 GB/s
        self.assertAlmostEqual(link_bw_gbs(32.0, 16), 64.0, places=6)
        self.assertAlmostEqual(link_bw_gbs(64.0, 16), 128.0, places=6)
        self.assertAlmostEqual(link_bw_gbs(128.0, 16), 256.0, places=6)

        cxl_a = cxl_card_effective_bw_gbs(38.4, 0.46, cards_interleaved=1)
        self.assertAlmostEqual(cxl_a, 17.664, places=3)
        coords = access_coordinates([85.0, 25.0, 45.0], [64.0, 32.0, cxl_a])
        self.assertAlmostEqual(coords["total_latency_ns"], 155.0, places=6)
        self.assertAlmostEqual(coords["bottleneck_bw_gbs"], cxl_a, places=6)

        # Interleaving increases effective BW linearly until upstream cap
        bw_2 = cxl_card_effective_bw_gbs(38.4, 0.46, cards_interleaved=2, upstream_cap_gbs=64.0)
        bw_8 = cxl_card_effective_bw_gbs(38.4, 0.46, cards_interleaved=8, upstream_cap_gbs=64.0)
        self.assertAlmostEqual(bw_2, 2.0 * cxl_a, places=6)
        self.assertAlmostEqual(bw_8, 64.0, places=6)

    def test_streaming_slowdown_and_reload_vs_recompute(self) -> None:
        m70 = MODELS["llama3-70b"]
        r4k = reload_vs_recompute(m70, ctx=4096, tp=8, mfu=0.5)
        r16k = reload_vs_recompute(m70, ctx=16384, tp=8, mfu=0.5)

        self.assertAlmostEqual(r16k["stream_slowdown"], 3350.0 / 64.0, places=2)
        self.assertAlmostEqual(r16k["t_hbm_ms"], 0.200, places=3)
        self.assertAlmostEqual(r16k["t_pcie_reload_ms"], 10.49, places=2)
        self.assertAlmostEqual(r4k["t_pcie_reload_ms"], 2.62, places=2)
        self.assertAlmostEqual(r16k["t_single_cxl_ms"], 303.9, places=1)
        self.assertAlmostEqual(r4k["t_single_cxl_ms"], 76.0, places=1)
        self.assertAlmostEqual(r4k["t_recompute_ms"], 146.2, places=1)
        self.assertAlmostEqual(r16k["t_recompute_ms"], 584.8, places=1)
        self.assertTrue(r16k["pcie_faster_than_recompute"])
        self.assertTrue(r16k["cxl_faster_than_recompute"])

    def test_writeback_policy_ordering(self) -> None:
        m70 = MODELS["llama3-70b"]
        wb = writeback_policy_traffic_gbs(m70, ctx=16384, arrival_rate_rps=1.0)
        self.assertGreater(wb["write_through_gbs"], wb["write_through_selective_gbs"])
        self.assertGreater(wb["write_through_selective_gbs"], wb["write_back_gbs"])


if __name__ == "__main__":
    unittest.main()
