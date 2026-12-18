#!/usr/bin/env python3
"""Unit tests for GPU-27 NVL72 and Grace-Blackwell Superchip simulator."""

import unittest

from sim_nvl72 import domain_mtbf_days, ep_all_to_all_ms, tp_decode_step, verify_rack_topology


class TestGPU27NVL72(unittest.TestCase):
    def test_topology_port_conservation_and_ratios(self) -> None:
        t = verify_rack_topology()
        self.assertEqual(t["total_gpus"], 72)
        self.assertEqual(t["total_cpus"], 36)
        self.assertEqual(t["switch_ports"], 1296)
        self.assertEqual(t["gpu_links"], 1296)
        self.assertTrue(t["ports_match"])
        self.assertAlmostEqual(t["per_gpu_nvlink_bidir_gbs"], 1800.0, places=6)
        self.assertAlmostEqual(t["per_gpu_nvlink_unidir_gbs"], 900.0, places=6)
        self.assertAlmostEqual(t["rack_nvlink_tbs"], 129.6, places=2)
        self.assertAlmostEqual(t["tray_fast_mem_gb"], 1704.0, places=2)
        self.assertAlmostEqual(t["c2c_vs_pcie5"], 900.0 / 128.0, places=4)
        self.assertAlmostEqual(t["superchip_hbm_vs_lpddr5x"], 31.25, places=4)
        self.assertAlmostEqual(t["gb200_vs_h100_bf16"], 2500.0 / 989.0, places=3)
        self.assertAlmostEqual(t["gb200_vs_h100_hbm"], 8.0 / 3.35, places=3)

    def test_llama405b_tp_decode_matches_chapter_table(self) -> None:
        h100_tp8 = tp_decode_step(8, 450.0, 3.35, 80.0, batch=64)
        h100_tp16 = tp_decode_step(16, 50.0, 3.35, 80.0, batch=64)
        nvl_tp16 = tp_decode_step(16, 900.0, 8.0, 186.0, batch=64)
        nvl_tp72 = tp_decode_step(72, 900.0, 8.0, 186.0, batch=64)

        self.assertFalse(h100_tp8["fits_hbm"])
        self.assertAlmostEqual(h100_tp8["t_comm_ms"], 2.06, places=2)

        self.assertTrue(h100_tp16["fits_hbm"])
        self.assertAlmostEqual(h100_tp16["t_comm_ms"], 19.82, places=2)
        self.assertAlmostEqual(h100_tp16["t_weight_ms"], 15.11, places=2)
        self.assertGreater(h100_tp16["t_comm_ms"], h100_tp16["t_weight_ms"])

        self.assertAlmostEqual(nvl_tp16["t_comm_ms"], 1.10, places=2)
        self.assertAlmostEqual(nvl_tp16["t_weight_ms"], 6.33, places=2)
        self.assertAlmostEqual(nvl_tp16["comm_to_weight_ratio"], 1.101 / 6.328, places=2)

        self.assertAlmostEqual(nvl_tp72["t_comm_ms"], 1.16, places=2)
        self.assertAlmostEqual(nvl_tp72["t_weight_ms"], 1.41, places=2)
        self.assertGreater(nvl_tp72["comm_to_weight_ratio"], 0.8)

        # With fixed launch latency, per-GPU throughput drops sharply at TP=72 vs TP=16
        nvl_tp16_lat = tp_decode_step(16, 900.0, 8.0, 186.0, batch=64, allreduce_launch_us=10.0)
        nvl_tp72_lat = tp_decode_step(72, 900.0, 8.0, 186.0, batch=64, allreduce_launch_us=10.0)
        self.assertGreater(nvl_tp16_lat["tps_per_gpu"], nvl_tp72_lat["tps_per_gpu"])

    def test_ep_all_to_all_and_fault_domain_mtbf(self) -> None:
        t_nvlink = ep_all_to_all_ms(unidir_bw_gbs=900.0)
        t_nic = ep_all_to_all_ms(unidir_bw_gbs=50.0)
        self.assertAlmostEqual(t_nic / t_nvlink, 18.0, places=6)

        f8 = domain_mtbf_days(8)
        f72 = domain_mtbf_days(72)
        self.assertAlmostEqual(f8["rate_per_gpu_day"], 4.736e-4, places=7)
        self.assertAlmostEqual(f8["mtbf_all_days"], 263.9, places=1)
        self.assertAlmostEqual(f72["mtbf_all_days"], 29.3, places=1)
        self.assertAlmostEqual(f72["mtbf_gpu_only_days"], 50.0, places=1)
        self.assertAlmostEqual(f8["mtbf_all_days"] / f72["mtbf_all_days"], 9.0, places=6)


if __name__ == "__main__":
    unittest.main()
