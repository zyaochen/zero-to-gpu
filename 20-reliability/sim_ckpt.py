#!/usr/bin/env python3
"""
GPU-20: Checkpoint interval optimization using Young (1974) and Daly (2006) formulas.

Core formulas:
  Young (1974):
    tau* = sqrt(2 * delta * M)
  Daly (2006), Future Generation Computer Systems 22(3):303-312, Eq. (13):
    tau* = sqrt(2 * delta * M) * [1 + (1/3)*sqrt(delta/(2M)) + (1/9)*(delta/(2M))] - delta
           (for delta < 2*M; M otherwise)
  where:
    delta = checkpoint write blocking time (seconds)
    M     = job Mean Time Between Failures (seconds)
    R     = recovery time including restart and checkpoint read (seconds)

Exact renewal-reward wall-clock time per checkpoint interval (compute tau + write delta)
under Poisson failures with rate 1/M:
  E[T_seg] = (M + R) * (exp((tau + delta) / M) - 1)
which decomposes cleanly into:
  - useful compute:  tau
  - checkpoint write: delta
  - wasted rework:   M * (exp((tau + delta) / M) - 1) - (tau + delta)
  - recovery time:   R * (exp((tau + delta) / M) - 1)

ETTR (Effective Training Time Ratio) = useful_compute_time / total_wall_time.
"""

import sys
import os
import argparse
import math

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))


def young_interval(checkpoint_time, mtbf):
    """Young (1974) first-order optimum checkpoint interval: sqrt(2 * delta * M)."""
    if checkpoint_time <= 0 or mtbf <= 0:
        return 0.0
    return math.sqrt(2.0 * checkpoint_time * mtbf)


def daly_interval(mtbf, recovery_time, checkpoint_time):
    """
    Daly (2006) higher-order optimum compute interval between restart dumps
    (FGCS 22(3):303-312, Eq. 13).

    For delta << M, this reduces to the first-order Young-Daly estimate
    sqrt(2 * delta * M). For larger delta/M, the perturbation expansion
    corrects for the non-negligible probability of failing during an interval
    or during checkpoint dump itself.

    Args:
      mtbf: job Mean Time Between Failures M (seconds)
      recovery_time: recovery/restart overhead R (seconds, non-negative;
        kept for API compatibility; enters only at higher order if failures
        occur during restart)
      checkpoint_time: checkpoint write blocking time delta (seconds)

    Returns:
      Optimal compute interval tau* (seconds).
    """
    if mtbf <= 0 or recovery_time < 0 or checkpoint_time <= 0:
        return 0.0

    delta = checkpoint_time
    if delta >= 2.0 * mtbf:
        return float(mtbf)

    ratio = delta / (2.0 * mtbf)
    first_order = math.sqrt(2.0 * delta * mtbf)
    tau = first_order * (1.0 + (1.0 / 3.0) * math.sqrt(ratio) + (1.0 / 9.0) * ratio) - delta
    return max(0.0, tau)


def _segment_expected_times(compute_sec, checkpoint_time_sec, mtbf_sec, recovery_time_sec):
    """
    Exact renewal-reward expectation for one segment of compute_sec followed by
    checkpoint_time_sec under Poisson failures with mean mtbf_sec.

    Returns (expected_failures, rework_sec, recovery_sec).
    """
    if mtbf_sec <= 0 or math.isinf(mtbf_sec):
        return 0.0, 0.0, 0.0

    seg_len = compute_sec + checkpoint_time_sec
    x = seg_len / mtbf_sec
    # Cap exponent to avoid OverflowError for pathological interval >> MTBF
    if x > 700.0:
        return float('inf'), float('inf'), float('inf')

    exp_m1 = math.expm1(x)  # E[failures before completing segment] = exp(L/M) - 1
    expected_failures = exp_m1
    # E[wasted time per failure] = M - L / (exp(L/M) - 1)
    # Total rework = expected_failures * E[wasted] = M * (exp(L/M) - 1) - L
    rework_sec = max(0.0, mtbf_sec * exp_m1 - seg_len)
    recovery_sec = expected_failures * recovery_time_sec
    return expected_failures, rework_sec, recovery_sec


def expected_time_to_result(
    total_steps,
    checkpoint_interval_steps,
    checkpoint_time_sec,
    mtbf_sec,
    recovery_time_sec,
    step_time_sec=0.1
):
    """
    Calculate ETTR (Effective Training Time Ratio) and expected completion wall-time,
    explicitly including useful compute, checkpoint write, wasted rework, and recovery.

    Args:
      total_steps: training steps to run
      checkpoint_interval_steps: steps between checkpoints
      checkpoint_time_sec: wall-clock blocking time to write a checkpoint (delta)
      mtbf_sec: Mean Time Between Failures for this job (M)
      recovery_time_sec: time to restart and load checkpoint upon failure (R)
      step_time_sec: average wall-clock time per step

    Returns:
      dict with total_time_sec, compute_time_sec, checkpoint_time_sec,
      rework_time_sec, recovery_time_sec, expected_failures, num_checkpoints, ettr.
    """
    if total_steps <= 0 or step_time_sec <= 0:
        return {
            'total_time_sec': 0.0,
            'compute_time_sec': 0.0,
            'checkpoint_time_sec': 0.0,
            'rework_time_sec': 0.0,
            'recovery_time_sec': 0.0,
            'expected_failures': 0.0,
            'num_checkpoints': 0,
            'ettr': 0.0,
            'goodput_ratio': 0.0,
        }

    if checkpoint_interval_steps <= 0 or checkpoint_interval_steps > total_steps:
        checkpoint_interval_steps = total_steps

    full_segments = total_steps // checkpoint_interval_steps
    rem_steps = total_steps % checkpoint_interval_steps
    num_checkpoints = full_segments + (1 if rem_steps > 0 else 0)

    base_compute = total_steps * step_time_sec
    checkpoint_overhead = num_checkpoints * checkpoint_time_sec

    total_failures = 0.0
    total_rework = 0.0
    total_recovery = 0.0

    if full_segments > 0:
        f_full, rw_full, rec_full = _segment_expected_times(
            checkpoint_interval_steps * step_time_sec,
            checkpoint_time_sec,
            mtbf_sec,
            recovery_time_sec,
        )
        total_failures += full_segments * f_full
        total_rework += full_segments * rw_full
        total_recovery += full_segments * rec_full

    if rem_steps > 0:
        f_rem, rw_rem, rec_rem = _segment_expected_times(
            rem_steps * step_time_sec,
            checkpoint_time_sec,
            mtbf_sec,
            recovery_time_sec,
        )
        total_failures += f_rem
        total_rework += rw_rem
        total_recovery += rec_rem

    final_total = base_compute + checkpoint_overhead + total_rework + total_recovery
    ettr = base_compute / final_total if final_total > 0 and not math.isinf(final_total) else 0.0

    return {
        'total_time_sec': final_total,
        'compute_time_sec': base_compute,
        'checkpoint_time_sec': checkpoint_overhead,
        'rework_time_sec': total_rework,
        'recovery_time_sec': total_recovery,
        'expected_failures': total_failures,
        'num_checkpoints': num_checkpoints,
        'ettr': ettr,
        'goodput_ratio': ettr,
    }


def scan_intervals(
    total_steps,
    checkpoint_time_sec,
    mtbf_sec,
    recovery_time_sec,
    step_time_sec=0.1
):
    """Scan checkpoint intervals from small to total_steps plus Young and Daly optima."""
    results = []

    candidates = [100, 500, 1000, 5000, 10000, 50000, total_steps]
    seen = set()
    for interval in candidates:
        if interval > total_steps or interval in seen:
            continue
        seen.add(interval)
        r = expected_time_to_result(
            total_steps,
            interval,
            checkpoint_time_sec,
            mtbf_sec,
            recovery_time_sec,
            step_time_sec,
        )
        results.append((str(interval), r))

    young_tau = young_interval(checkpoint_time_sec, mtbf_sec)
    daly_tau = daly_interval(mtbf_sec, recovery_time_sec, checkpoint_time_sec)

    for tau_name, tau_sec in [('Young', young_tau), ('Daly', daly_tau)]:
        tau_steps = max(1, int(round(tau_sec / step_time_sec)))
        if tau_steps <= total_steps:
            r = expected_time_to_result(
                total_steps,
                tau_steps,
                checkpoint_time_sec,
                mtbf_sec,
                recovery_time_sec,
                step_time_sec,
            )
            results.append((f'{tau_name}({tau_steps})', r))

    return results


def main():
    parser = argparse.ArgumentParser(
        description='Checkpoint interval optimization: Young (1974) and Daly (2006) formulas'
    )
    parser.add_argument('--total-steps', type=int, default=100000,
                        help='Total training steps')
    parser.add_argument('--ckpt-time', type=float, default=600.0,
                        help='Checkpoint write blocking time delta (seconds)')
    parser.add_argument('--mtbf', type=float, default=86400.0,
                        help='Single-card MTBF (seconds); divided by --scale for job MTBF')
    parser.add_argument('--recovery-time', type=float, default=300.0,
                        help='Recovery time including restart and checkpoint read (seconds)')
    parser.add_argument('--step-time', type=float, default=0.1,
                        help='Average wall-clock time per step (seconds)')
    parser.add_argument('--interval', type=int, default=None,
                        help='Fixed checkpoint interval (steps). If omitted, scan to find optimal.')
    parser.add_argument('--scale', type=int, default=1,
                        help='Number of cards; scales job MTBF by 1/scale')

    args = parser.parse_args()

    job_mtbf = args.mtbf / args.scale
    young_tau = young_interval(args.ckpt_time, job_mtbf)
    daly_tau = daly_interval(job_mtbf, args.recovery_time, args.ckpt_time)

    print("Configuration:")
    print(f"  Total steps: {args.total_steps:,}")
    print(f"  Step time: {args.step_time} s (useful compute: {args.total_steps * args.step_time / 3600:.2f} h)")
    print(f"  Checkpoint write time (delta): {args.ckpt_time} s")
    print(f"  MTBF (single card): {args.mtbf:.0f} s ({args.mtbf / 3600:.1f} hours)")
    print(f"  Job MTBF ({args.scale} cards): {job_mtbf:.1f} s ({job_mtbf / 3600:.2f} hours)")
    print(f"  Recovery time (R): {args.recovery_time} s")
    print(f"  Young tau*: {young_tau:.1f} s ({int(round(young_tau / args.step_time)):,} steps)")
    print(f"  Daly  tau*: {daly_tau:.1f} s ({int(round(daly_tau / args.step_time)):,} steps)")
    print()

    if args.interval is not None:
        r = expected_time_to_result(
            args.total_steps,
            args.interval,
            args.ckpt_time,
            job_mtbf,
            args.recovery_time,
            args.step_time,
        )
        print(f"Fixed interval: {args.interval:,} steps ({args.interval * args.step_time:.1f} s)")
        print(f"  Total time: {r['total_time_sec'] / 3600:.2f} hours")
        print(f"  Compute: {r['compute_time_sec'] / 3600:.2f} h, "
              f"Checkpoint: {r['checkpoint_time_sec'] / 3600:.2f} h, "
              f"Rework: {r['rework_time_sec'] / 3600:.2f} h, "
              f"Recovery: {r['recovery_time_sec'] / 3600:.2f} h")
        print(f"  Expected failures: {r['expected_failures']:.2f}")
        print(f"  ETTR (goodput): {r['ettr'] * 100:.1f}%")
    else:
        print("Scanning checkpoint intervals...")
        print()
        results = scan_intervals(
            args.total_steps,
            args.ckpt_time,
            job_mtbf,
            args.recovery_time,
            args.step_time,
        )

        results.sort(key=lambda x: x[1]['ettr'], reverse=True)

        print(f"{'Interval':>14} {'Total(h)':>9} {'Compute':>8} {'Ckpt':>7} {'Rework':>8} {'Recov':>7} {'Fails':>7} {'ETTR':>7}")
        print("-" * 75)
        for interval, r in results:
            print(f"{str(interval):>14} {r['total_time_sec'] / 3600:>9.2f} "
                  f"{r['compute_time_sec'] / 3600:>8.2f} {r['checkpoint_time_sec'] / 3600:>7.2f} "
                  f"{r['rework_time_sec'] / 3600:>8.2f} {r['recovery_time_sec'] / 3600:>7.2f} "
                  f"{r['expected_failures']:>7.2f} {r['ettr'] * 100:>6.1f}%")

        best_interval, best_r = results[0]
        print()
        print(f"Optimal checkpoint interval: {best_interval} steps")
        print(f"  Expected total time: {best_r['total_time_sec'] / 3600:.2f} hours")
        print(f"  ETTR (goodput): {best_r['ettr'] * 100:.1f}%")


if __name__ == '__main__':
    main()
