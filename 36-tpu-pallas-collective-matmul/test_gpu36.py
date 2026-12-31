#!/usr/bin/env python3
"""Unit tests for GPU-36 TPU Pallas, RDMA & Collective Matmul simulator."""

import unittest

from sim_tpu_collective_matmul import (
    cascade_layers_comparison,
    reduce_scatter_bytes_compare,
    ring_all_gather,
    ring_reduce_scatter,
    tp_mlp_collective_timing,
    verify_collective_matmul_equivalence,
)


class TestGPU36(unittest.TestCase):
    def test_reduce_scatter_traffic_ratios(self):
        rows = reduce_scatter_bytes_compare(4, 1024)
        totals = [r["total_send_S"] for r in rows]
        self.assertEqual(totals, [12.0, 3.75, 3.0, 3.0])

    def test_ring_all_gather_exact(self):
        shards = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]
        got = ring_all_gather(shards)
        for d in range(4):
            self.assertEqual(got[d], shards)

    def test_ring_reduce_scatter_exact(self):
        partials = [
            [[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0]],
            [[5.0, 50.0], [6.0, 60.0], [7.0, 70.0], [8.0, 80.0]],
            [[9.0, 90.0], [10.0, 100.0], [11.0, 110.0], [12.0, 120.0]],
            [[13.0, 130.0], [14.0, 140.0], [15.0, 150.0], [16.0, 160.0]],
        ]
        got = ring_reduce_scatter(partials)
        for d in range(4):
            expected = [sum(partials[k][d][j] for k in range(4)) for j in range(2)]
            self.assertEqual(got[d], expected)

    def test_tp_mlp_reference_numbers(self):
        r = tp_mlp_collective_timing(batch_tokens=256, hidden_dim=1024, ffn_dim=4096, n_devices=4)
        self.assertAlmostEqual(r["shard_kib"], 128.0, places=2)
        self.assertAlmostEqual(r["ring_kib"], 384.0, places=2)
        self.assertAlmostEqual(r["t_comp_us"], 9.337, places=2)
        self.assertAlmostEqual(r["t_comm_us"], 4.274, places=2)
        # Because T_comp_step (2.33 us) > T_comm_step (1.42 us), 100% of comm is hidden
        self.assertAlmostEqual(r["t_overlap_one_us"], r["t_comp_us"], places=5)
        self.assertAlmostEqual(r["comm_hidden_pct"], 100.0, places=2)

    def test_collective_matmul_numerical_equivalence(self):
        err = verify_collective_matmul_equivalence()
        self.assertLess(err, 1e-12)

    def test_multilayer_cascade_improves_with_depth(self):
        c4 = cascade_layers_comparison(num_layers=4)
        c32 = cascade_layers_comparison(num_layers=32)
        self.assertLess(c32["cascaded_us"], c32["exposed_ag_us"])
        self.assertLess(c32["cascaded_us"], c32["serial_us"])
        self.assertGreater(c32["efficiency_vs_floor_pct"], c4["efficiency_vs_floor_pct"])
        self.assertGreater(c32["efficiency_vs_floor_pct"], 99.0)


if __name__ == "__main__":
    unittest.main()
