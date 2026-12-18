#!/usr/bin/env python3
"""
GPU-20: Unit tests for reliability calculations.

Verifies:
1. Young (1974) and Daly (2006) checkpoint interval formulas and unit consistency
2. Renewal-reward expected_time_to_result includes wasted rework time so Daly/Young
   strictly beat extreme (too-short or single-checkpoint) intervals
3. Continuous-time Poisson Monte Carlo matches analytical renewal-reward ETTR
   and Llama 3 405B 16,384-GPU MTBF / >90% ETTR calibration
4. Deterministic and stochastic straggler barrier slowdowns
"""

import sys
import os
import unittest
import math

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim_ckpt
import sim_failures
import sim_straggler


class TestCheckpointFormulas(unittest.TestCase):
    """Test Young (1974) and Daly (2006) checkpoint formulas and wall-time model."""

    def test_young_formula_exact(self):
        """Young (1974): tau* = sqrt(2 * delta * M)."""
        delta = 600.0
        mtbf = 5400.0  # 1.5 hours (16 cards, 24h single-card MTBF)
        tau = sim_ckpt.young_interval(delta, mtbf)
        expected = math.sqrt(2.0 * delta * mtbf)  # 2545.58 s
        self.assertAlmostEqual(tau, expected, places=4)
        self.assertAlmostEqual(tau, 2545.5844, places=3)

    def test_daly_formula_exact_and_scaling(self):
        """
        Daly (2006) FGCS 22(3):303-312 Eq. (13):
        - Must depend on checkpoint write time delta (not omit it)
        - Must scale linearly with time units (dimensional consistency)
        - Must converge to sqrt(2 * delta * M) when delta << M
        """
        # Small delta/M limit: async 5s ckpt on 16384-GPU cluster (M=6480s)
        young_small = sim_ckpt.young_interval(5.0, 6480.0)
        daly_small = sim_ckpt.daly_interval(6480.0, 300.0, 5.0)
        self.assertAlmostEqual(daly_small, young_small, delta=5.0)
        self.assertGreater(daly_small, 240.0)

        # Moderate delta/M: C=600s, M=5400s -> Daly ~2161.3s (must be >> C=600s, not 72.5s)
        daly_mod = sim_ckpt.daly_interval(5400.0, 300.0, 600.0)
        self.assertGreater(daly_mod, 600.0)
        self.assertAlmostEqual(daly_mod, 2161.3, delta=1.0)

        # Dimensional consistency: scaling M, R, delta by k must scale tau* by k
        k = 10.0
        daly_scaled = sim_ckpt.daly_interval(5400.0 * k, 300.0 * k, 600.0 * k)
        self.assertAlmostEqual(daly_scaled, daly_mod * k, places=4)

        # Monotonic in delta (for delta < 2*M)
        self.assertLess(
            sim_ckpt.daly_interval(86400.0, 300.0, 10.0),
            sim_ckpt.daly_interval(86400.0, 300.0, 600.0),
        )

    def test_expected_time_includes_rework_and_daly_is_optimal(self):
        """
        expected_time_to_result must include wasted rework time on failures:
        - Total time equals compute + checkpoint + rework + recovery exactly
        - Single checkpoint at end of run must have WORSE ETTR than Daly/Young
          when run time >> MTBF (fixing the bug where longer interval always won)
        - Daly interval maximizes ETTR across the scan
        """
        total_steps = 100000
        step_time = 0.1  # 10,000 s useful compute (~2.78 h)
        ckpt_time = 600.0
        mtbf = 5400.0    # 1.5 h job MTBF
        recovery = 300.0

        daly_steps = int(round(sim_ckpt.daly_interval(mtbf, recovery, ckpt_time) / step_time))
        r_daly = sim_ckpt.expected_time_to_result(
            total_steps, daly_steps, ckpt_time, mtbf, recovery, step_time
        )
        r_too_short = sim_ckpt.expected_time_to_result(
            total_steps, 500, ckpt_time, mtbf, recovery, step_time
        )
        r_single_ckpt = sim_ckpt.expected_time_to_result(
            total_steps, total_steps, ckpt_time, mtbf, recovery, step_time
        )

        # Exact decomposition check
        for r in (r_daly, r_too_short, r_single_ckpt):
            self.assertAlmostEqual(
                r['total_time_sec'],
                r['compute_time_sec'] + r['checkpoint_time_sec'] + r['rework_time_sec'] + r['recovery_time_sec'],
                places=6,
            )
            self.assertGreater(r['rework_time_sec'], 0.0)

        # Daly beats both overly frequent and single-checkpoint extremes
        self.assertGreater(r_daly['ettr'], r_too_short['ettr'])
        self.assertGreater(r_daly['ettr'], r_single_ckpt['ettr'])
        # Single checkpoint over 10,000s with MTBF=5400s must suffer heavy rework (< 35% ETTR)
        self.assertLess(r_single_ckpt['ettr'], 0.35)
        self.assertGreater(r_daly['ettr'], 0.55)

    def test_book_ch9_16384_gpu_ettr_configs(self):
        """
        Verify GPU-20 Ch. 9 ETTR progression on 16,384 GPUs (MTTF = 1.8h = 6480s):
          1. Sync 5 min ckpt + 5 min restart -> ETTR ~65-70%
          2. Async 5 s ckpt + 5 min restart  -> ETTR ~91-92%
          3. Async 5 s ckpt + 1 min restart  -> ETTR ~95%
        """
        mtbf = 6480.0
        total_steps = 1000000
        step_time = 1.0  # long steady-state horizon

        def opt_ettr(ckpt_s, recov_s):
            tau_steps = max(1, int(round(sim_ckpt.daly_interval(mtbf, recov_s, ckpt_s) / step_time)))
            return sim_ckpt.expected_time_to_result(
                total_steps, tau_steps, ckpt_s, mtbf, recov_s, step_time
            )['ettr']

        e1 = opt_ettr(300.0, 300.0)
        e2 = opt_ettr(5.0, 300.0)
        e3 = opt_ettr(5.0, 60.0)

        self.assertTrue(0.64 < e1 < 0.72, f"Sync 5m ETTR={e1:.3f}")
        self.assertTrue(0.90 < e2 < 0.94, f"Async 5s + 5m restart ETTR={e2:.3f}")
        self.assertTrue(0.94 < e3 < 0.97, f"Async 5s + 1m restart ETTR={e3:.3f}")
        self.assertLess(e1, e2)
        self.assertLess(e2, e3)


class TestFailureSimulation(unittest.TestCase):
    """Test MTBF scaling and continuous-time Poisson Monte Carlo."""

    def test_llama3_mtbf(self):
        """
        Llama 3 405B (arXiv 2407.21783): 16,384 H100s, 419 unexpected interruptions in 54 days.
        Job MTBF = (54 * 24) / 419 ≈ 3.093 hours ≈ 11,135 s.
        """
        num_cards = 16384
        failures = 419
        days = 54
        expected_job_mtbf_hours = (days * 24.0) / failures
        expected_job_mtbf_sec = expected_job_mtbf_hours * 3600.0

        card_annual_failures = failures / num_cards / days * 365.0
        computed_job_mtbf = sim_failures.job_mtbf_from_card_failure_rate(
            num_cards, card_annual_failures
        )

        self.assertAlmostEqual(computed_job_mtbf, expected_job_mtbf_sec, delta=1.0)
        self.assertAlmostEqual(expected_job_mtbf_hours, 3.093, delta=0.01)

    def test_mtbf_scales_inversely(self):
        """Doubling cluster size halves job MTBF."""
        rate = 0.5
        mtbf_1 = sim_failures.job_mtbf_from_card_failure_rate(1, rate)
        mtbf_8 = sim_failures.job_mtbf_from_card_failure_rate(8, rate)
        mtbf_16 = sim_failures.job_mtbf_from_card_failure_rate(16, rate)

        self.assertAlmostEqual(mtbf_8, mtbf_1 / 8.0, places=4)
        self.assertAlmostEqual(mtbf_16, mtbf_1 / 16.0, places=4)

    def test_monte_carlo_matches_analytical_ettr_and_llama3_target(self):
        """
        Monte Carlo with continuous-time failure sampling must agree closely with
        analytical renewal-reward ETTR and achieve >90% ETTR under calibrated
        Llama 3 405B parameters.
        """
        mtbf_sec = (54.0 * 24.0 / 419.0) * 3600.0  # 11135.08 s
        step_time = 10.0
        total_steps = 435000  # ~50.35 compute days -> ~54 wall days
        ckpt_time = 10.0
        recovery_time = 300.0
        ckpt_interval = int(round(sim_ckpt.daly_interval(mtbf_sec, recovery_time, ckpt_time) / step_time))

        analytic = sim_ckpt.expected_time_to_result(
            total_steps, ckpt_interval, ckpt_time, mtbf_sec, recovery_time, step_time
        )

        runs = [
            sim_failures.simulate_training_run(
                total_steps, step_time, ckpt_interval, ckpt_time, mtbf_sec, recovery_time, seed=100 + i
            )
            for i in range(20)
        ]
        mc_ettr = sum(r['ettr'] for r in runs) / len(runs)
        mc_failures = sum(r['failures'] for r in runs) / len(runs)

        # Monte Carlo agrees with analytical renewal theory within 1 percentage point
        self.assertAlmostEqual(mc_ettr, analytic['ettr'], delta=0.01)
        # Achieves Llama 3's >90% ETTR target and ~419 interruptions over ~54 days
        self.assertGreater(mc_ettr, 0.90)
        self.assertTrue(370 <= mc_failures <= 470, f"MC failures={mc_failures:.1f}")


class TestStragglerImpact(unittest.TestCase):
    """Test deterministic and stochastic straggler barrier slowdowns."""

    def test_no_stragglers(self):
        """With 0 stragglers, slowdown is 1.0 and loss is 0%."""
        result = sim_straggler.straggler_impact(
            num_nodes=8, nominal_step_time_ms=100.0,
            straggler_slowdown_ratio=1.5, num_stragglers=0, num_steps=100
        )
        self.assertAlmostEqual(result['slowdown'], 1.0, places=6)
        self.assertAlmostEqual(result['goodput_loss_percent'], 0.0, places=6)

    def test_deterministic_barrier_single_straggler(self):
        """Without jitter, one 2.0x straggler causes exact 2.0x slowdown (50% loss)."""
        result = sim_straggler.straggler_impact(
            num_nodes=16, nominal_step_time_ms=100.0,
            straggler_slowdown_ratio=2.0, num_stragglers=1, num_steps=100
        )
        self.assertAlmostEqual(result['max_step_time_ms'], 200.0, places=4)
        self.assertAlmostEqual(result['slowdown'], 2.0, places=4)
        self.assertAlmostEqual(result['goodput_loss_percent'], 50.0, places=4)

    def test_stochastic_jitter_increases_with_straggler_count(self):
        """With per-step jitter, more straggler nodes yield strictly worse barrier slowdown."""
        r1 = sim_straggler.straggler_impact(
            num_nodes=8, nominal_step_time_ms=100.0,
            straggler_slowdown_ratio=1.5, num_stragglers=1,
            num_steps=2000, jitter_cv=0.15, seed=7
        )
        r5 = sim_straggler.straggler_impact(
            num_nodes=8, nominal_step_time_ms=100.0,
            straggler_slowdown_ratio=1.5, num_stragglers=5,
            num_steps=2000, jitter_cv=0.15, seed=7
        )
        self.assertGreater(r5['slowdown'], r1['slowdown'])
        self.assertGreater(r5['goodput_loss_percent'], r1['goodput_loss_percent'])


if __name__ == '__main__':
    unittest.main()
