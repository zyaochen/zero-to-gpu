#!/usr/bin/env python3
"""
GPU-20: Failure simulation and MTBF calculation.

Scenario: N-card synchronous training job with per-card annual failure rate.
Failures follow a Poisson process; any single card failure halts the entire job.

Key insight: Job-level MTBF shrinks inversely with scale:
  lambda_job = N * lambda_card  =>  MTBF_job = MTBF_card / N

Published reference point (Llama 3 Herd of Models, arXiv 2407.21783):
  16,384 H100s experienced 419 unexpected interruptions over a 54-day snapshot,
  corresponding to job MTBF ≈ (54 * 24) / 419 ≈ 3.09 hours (~0.173 failures/card/year)
  while sustaining >90% effective training time ratio (ETTR).

Monte Carlo: samples exact continuous-time exponential inter-failure times so that
a failure mid-interval loses the actual elapsed time since the last checkpoint (on
average ~half an interval when tau << MTBF), not the entire interval.
"""

import sys
import os
import argparse
import random
import math

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))
from sim_ckpt import daly_interval  # noqa: E402


def job_mtbf_from_card_failure_rate(num_cards, annual_card_failures):
    """
    Compute job-level MTBF (seconds) given per-card annual failure rate.
    Assumes independent Poisson failures across all cards.
    """
    job_annual_failures = num_cards * annual_card_failures
    if job_annual_failures <= 0:
        return float('inf')
    job_mtbf_hours = (365.0 * 24.0) / job_annual_failures
    return job_mtbf_hours * 3600.0


def simulate_training_run(
    total_steps,
    step_time_sec,
    checkpoint_interval_steps,
    checkpoint_time_sec,
    mtbf_sec,
    recovery_time_sec,
    seed=42
):
    """
    Continuous-time Monte Carlo simulation of one training run with Poisson failures.

    In each checkpoint interval (compute segment + checkpoint write), draw an
    exponential time-to-failure t_fail ~ Exp(1 / mtbf_sec):
      - If t_fail < segment_time + checkpoint_time_sec:
        a failure interrupts the segment at t_fail; we lose t_fail of rework,
        pay recovery_time_sec, and roll back to the last checkpoint.
      - Otherwise:
        the segment and checkpoint succeed; advance completed_steps and wall clock.

    Returns: dict with failures, total_time_sec, compute_time_sec,
             checkpoint_time_sec, rework_time_sec, recovery_time_sec, ettr.
    """
    rng = random.Random(seed)

    failures = 0
    completed_steps = 0
    total_time = 0.0
    compute_time = 0.0
    checkpoint_time = 0.0
    rework_time = 0.0
    recovery_time = 0.0

    if checkpoint_interval_steps <= 0 or checkpoint_interval_steps > total_steps:
        checkpoint_interval_steps = total_steps

    rate = (1.0 / mtbf_sec) if (mtbf_sec > 0 and not math.isinf(mtbf_sec)) else 0.0

    while completed_steps < total_steps:
        steps_in_seg = min(checkpoint_interval_steps, total_steps - completed_steps)
        segment_compute = steps_in_seg * step_time_sec
        segment_total = segment_compute + checkpoint_time_sec

        if rate > 0.0:
            t_fail = rng.expovariate(rate)
        else:
            t_fail = float('inf')

        if t_fail < segment_total:
            failures += 1
            rework_time += t_fail
            recovery_time += recovery_time_sec
            total_time += t_fail + recovery_time_sec
        else:
            compute_time += segment_compute
            checkpoint_time += checkpoint_time_sec
            total_time += segment_total
            completed_steps += steps_in_seg

    ettr = compute_time / total_time if total_time > 0 else 0.0

    return {
        'failures': failures,
        'total_time_sec': total_time,
        'compute_time_sec': compute_time,
        'checkpoint_time_sec': checkpoint_time,
        'rework_time_sec': rework_time,
        'recovery_time_sec': recovery_time,
        'ettr': ettr,
        'completed_steps': completed_steps,
    }


def main():
    parser = argparse.ArgumentParser(
        description='Failure simulation: job-level MTBF and Poisson training interruptions'
    )
    parser.add_argument('--num-cards', type=int, default=8,
                        help='Number of GPU cards in cluster')
    parser.add_argument('--card-annual-failures', type=float, default=0.5,
                        help='Expected failures per card per year (e.g., 0.5 = 1 per 2 years)')
    parser.add_argument('--total-steps', type=int, default=None,
                        help='Total training steps')
    parser.add_argument('--step-time', type=float, default=None,
                        help='Average wall-clock time per step (seconds)')
    parser.add_argument('--ckpt-interval', type=int, default=None,
                        help='Checkpoint interval (steps); default uses Daly optimum')
    parser.add_argument('--ckpt-time', type=float, default=None,
                        help='Checkpoint write blocking time (seconds)')
    parser.add_argument('--recovery-time', type=float, default=None,
                        help='Recovery time including restart and load (seconds)')
    parser.add_argument('--num-runs', type=int, default=50,
                        help='Number of Monte Carlo runs')
    parser.add_argument('--llama3', action='store_true',
                        help='Calibrate to Llama 3 405B 16,384-GPU MTBF (419 unexpected failures / 54d)')

    args = parser.parse_args()

    if args.llama3:
        # Published Llama 3 405B data point (arXiv 2407.21783):
        #   16,384 H100s, 419 unexpected interruptions in 54 wall-clock days -> MTBF ≈ 3.09 h, ETTR > 90%.
        # Note: Meta does not publish exact checkpoint blocking time or restart time;
        # we calibrate with two-stage async checkpointing (10 s block) and automated restart (300 s)
        # using the Daly-optimal interval over a 50-compute-day (~54 wall-day) horizon.
        num_cards = 16384
        failures_54days = 419
        training_days = 54
        job_mtbf_hours = (training_days * 24.0) / failures_54days
        job_mtbf_sec = job_mtbf_hours * 3600.0
        card_annual_failures = (365.0 * 24.0 / job_mtbf_hours) / num_cards

        step_time = args.step_time if args.step_time is not None else 10.0
        # 50.4 compute days ≈ 4,354,560 s -> ~54 wall-clock days at ~93% ETTR
        total_steps = args.total_steps if args.total_steps is not None else 435000
        ckpt_time = args.ckpt_time if args.ckpt_time is not None else 10.0
        recovery_time = args.recovery_time if args.recovery_time is not None else 300.0
        if args.ckpt_interval is not None:
            ckpt_interval = args.ckpt_interval
        else:
            daly_sec = daly_interval(job_mtbf_sec, recovery_time, ckpt_time)
            ckpt_interval = max(1, int(round(daly_sec / step_time)))

        print("Calibrated 16,384-GPU Scenario (Llama 3 405B MTBF & ETTR target):")
        print(f"  Published anchor: {num_cards:,} H100s, {failures_54days} unexpected interruptions in {training_days} days, ETTR > 90%")
        print(f"  Derived job MTBF: {job_mtbf_hours:.2f} hours ({job_mtbf_sec:.0f} s)")
        print(f"  Derived card annual failure rate: {card_annual_failures:.4f} (~1 per {1 / card_annual_failures:.1f} years)")
        print("  Calibrated assumptions (not published in paper): async ckpt block = "
              f"{ckpt_time:.0f} s, automated recovery = {recovery_time:.0f} s, Daly-optimal interval")
        print()
    else:
        num_cards = args.num_cards
        card_annual_failures = args.card_annual_failures
        job_mtbf_sec = job_mtbf_from_card_failure_rate(num_cards, card_annual_failures)
        job_mtbf_hours = job_mtbf_sec / 3600.0

        step_time = args.step_time if args.step_time is not None else 0.1
        total_steps = args.total_steps if args.total_steps is not None else 100000
        ckpt_time = args.ckpt_time if args.ckpt_time is not None else 60.0
        recovery_time = args.recovery_time if args.recovery_time is not None else 300.0
        if args.ckpt_interval is not None:
            ckpt_interval = args.ckpt_interval
        else:
            daly_sec = daly_interval(job_mtbf_sec, recovery_time, ckpt_time)
            ckpt_interval = max(1, min(total_steps, int(round(daly_sec / step_time))))

    print("Configuration:")
    print(f"  Cluster size: {num_cards:,} cards")
    print(f"  Card annual failure rate: {card_annual_failures:.4f} (1 failure per {1 / card_annual_failures:.1f} years)")
    print(f"  Job MTBF: {job_mtbf_hours:.2f} hours")
    print(f"  Total steps: {total_steps:,}, step time: {step_time} s "
          f"(useful compute: {total_steps * step_time / 86400:.2f} days)")
    print(f"  Checkpoint interval: {ckpt_interval:,} steps ({ckpt_interval * step_time:.1f} s), "
          f"write block time: {ckpt_time} s")
    print(f"  Recovery time: {recovery_time} s")
    print()

    print(f"Running {args.num_runs} Monte Carlo simulations...")
    print()

    failures_list = []
    ettr_list = []
    total_times = []
    rework_times = []

    for run in range(args.num_runs):
        result = simulate_training_run(
            total_steps,
            step_time,
            ckpt_interval,
            ckpt_time,
            job_mtbf_sec,
            recovery_time,
            seed=42 + run,
        )
        failures_list.append(result['failures'])
        ettr_list.append(result['ettr'])
        total_times.append(result['total_time_sec'])
        rework_times.append(result['rework_time_sec'])

    avg_failures = sum(failures_list) / len(failures_list)
    avg_ettr = sum(ettr_list) / len(ettr_list)
    avg_total_time = sum(total_times) / len(total_times)
    avg_rework = sum(rework_times) / len(rework_times)

    print(f"Results over {args.num_runs} runs:")
    print(f"  Average failures per run: {avg_failures:.1f}")
    print(f"  Average ETTR (goodput): {avg_ettr * 100:.1f}%")
    print(f"  Average total wall time: {avg_total_time / 3600:.2f} hours ({avg_total_time / 86400:.2f} days)")
    print(f"  Average rework time: {avg_rework / 3600:.2f} hours")
    print(f"  Min failures: {min(failures_list)}, Max: {max(failures_list)}")
    print(f"  Min ETTR: {min(ettr_list) * 100:.1f}%, Max: {max(ettr_list) * 100:.1f}%")


if __name__ == '__main__':
    main()
