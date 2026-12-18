#!/usr/bin/env python3
"""
GPU-20: Straggler impact in synchronous training.

In synchronous training (all ranks synchronize at each step barrier), the step time
is determined by the slowest node: T_step = max_i(T_i).

Supports both:
  1. Deterministic worst-case barrier model (jitter_cv = 0.0): any persistent
     straggler at multiplier S immediately sets step time to S * T_nominal.
  2. Stochastic per-step fluctuation model (jitter_cv > 0.0): each node's step
     time fluctuates per step (lognormal around its mean), capturing why adding
     more straggler nodes increases tail-max slowdown even at the same mean ratio.
"""

import sys
import os
import argparse
import math
import random

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))


def straggler_impact(
    num_nodes,
    nominal_step_time_ms,
    straggler_slowdown_ratio,
    num_stragglers,
    num_steps=1000,
    jitter_cv=0.0,
    seed=42,
):
    """
    Simulate synchronous training with stragglers.

    Args:
      num_nodes: total nodes
      nominal_step_time_ms: expected step time on a healthy node (ms)
      straggler_slowdown_ratio: mean slowdown multiplier on straggler nodes (e.g., 1.5)
      num_stragglers: number of straggler nodes
      num_steps: steps to simulate
      jitter_cv: per-step coefficient of variation (0.0 = deterministic barrier)
      seed: RNG seed when jitter_cv > 0

    Returns:
      dict with max_step_time_ms, avg_step_time_ms, slowdown, goodput_loss_percent, etc.
    """
    num_stragglers = max(0, min(num_stragglers, num_nodes))
    good_nodes = num_nodes - num_stragglers
    good_mean = nominal_step_time_ms
    straggler_mean = nominal_step_time_ms * straggler_slowdown_ratio

    if jitter_cv <= 0.0:
        total_time_no_stragglers = num_steps * good_mean
        step_time = straggler_mean if num_stragglers > 0 else good_mean
        total_time_with_stragglers = num_steps * step_time
        avg_max_step = step_time
        avg_node_step = (good_nodes * good_mean + num_stragglers * straggler_mean) / num_nodes
    else:
        rng = random.Random(seed)
        sigma = math.sqrt(math.log(1.0 + jitter_cv * jitter_cv))
        mu_shift = -0.5 * sigma * sigma

        total_time_no_stragglers = 0.0
        total_time_with_stragglers = 0.0
        sum_node_times = 0.0

        for _ in range(num_steps):
            good_times = [
                good_mean * rng.lognormvariate(mu_shift, sigma)
                for _ in range(num_nodes)
            ]
            total_time_no_stragglers += max(good_times)

            # Apply straggler slowdown to the first num_stragglers nodes
            step_times = [
                t * straggler_slowdown_ratio if idx < num_stragglers else t
                for idx, t in enumerate(good_times)
            ]
            total_time_with_stragglers += max(step_times)
            sum_node_times += sum(step_times)

        avg_max_step = total_time_with_stragglers / num_steps
        avg_node_step = sum_node_times / (num_steps * num_nodes)

    throughput_no_straggler = num_steps / (total_time_no_stragglers / 1000.0)
    throughput_with_straggler = num_steps / (total_time_with_stragglers / 1000.0)
    slowdown = (
        total_time_with_stragglers / total_time_no_stragglers
        if total_time_no_stragglers > 0
        else 1.0
    )
    goodput_loss = (1.0 - 1.0 / slowdown) * 100.0 if slowdown > 0 else 0.0

    return {
        'max_step_time_ms': avg_max_step,
        'avg_step_time_ms': avg_node_step,
        'total_time_no_stragglers_ms': total_time_no_stragglers,
        'total_time_with_stragglers_ms': total_time_with_stragglers,
        'slowdown': slowdown,
        'throughput_no_straggler': throughput_no_straggler,
        'throughput_with_straggler': throughput_with_straggler,
        'goodput_loss_percent': goodput_loss,
    }


def main():
    parser = argparse.ArgumentParser(
        description='Straggler impact in synchronous training'
    )
    parser.add_argument('--num-nodes', type=int, default=8,
                        help='Number of training nodes')
    parser.add_argument('--step-time', type=float, default=100.0,
                        help='Nominal step time (milliseconds)')
    parser.add_argument('--stragglers', type=int, default=1,
                        help='Number of straggler nodes')
    parser.add_argument('--straggler-slowdown', type=float, default=1.5,
                        help='Straggler slowdown multiplier (e.g., 1.5 = 50%% slower)')
    parser.add_argument('--num-steps', type=int, default=1000,
                        help='Number of steps to simulate')
    parser.add_argument('--jitter', type=float, default=0.0,
                        help='Per-step lognormal CV (0.0 = deterministic barrier, e.g., 0.15 = 15%% jitter)')
    parser.add_argument('--scan', action='store_true',
                        help='Scan over different numbers of stragglers')

    args = parser.parse_args()

    print("Configuration:")
    print(f"  Total nodes: {args.num_nodes}")
    print(f"  Nominal step time: {args.step_time} ms")
    print(f"  Straggler slowdown: {args.straggler_slowdown}x ({(args.straggler_slowdown - 1) * 100:.0f}% slower)")
    print(f"  Step jitter (CV): {args.jitter:.2f}")
    print()

    if args.scan:
        print(f"Scanning number of stragglers (0 to {min(5, args.num_nodes)}):")
        print()
        print(f"{'Stragglers':>10} {'Max Step (ms)':>14} {'Slowdown':>10} {'Goodput Loss':>13}")
        print("-" * 51)

        for num_stragglers in range(min(6, args.num_nodes + 1)):
            result = straggler_impact(
                args.num_nodes,
                args.step_time,
                args.straggler_slowdown,
                num_stragglers,
                args.num_steps,
                jitter_cv=args.jitter,
            )
            print(f"{num_stragglers:>10} {result['max_step_time_ms']:>14.1f} "
                  f"{result['slowdown']:>10.3f} {result['goodput_loss_percent']:>12.1f}%")
    else:
        result = straggler_impact(
            args.num_nodes,
            args.step_time,
            args.straggler_slowdown,
            args.stragglers,
            args.num_steps,
            jitter_cv=args.jitter,
        )

        print(f"Results ({args.num_steps} steps):")
        print(f"  Mean barrier step time: {result['max_step_time_ms']:.1f} ms (per-node avg: {result['avg_step_time_ms']:.1f} ms)")
        print(f"  Slowdown vs 0-straggler baseline: {result['slowdown']:.3f}x")
        print(f"  Goodput loss: {result['goodput_loss_percent']:.1f}%")
        print(f"  Throughput without stragglers: {result['throughput_no_straggler']:.2f} steps/sec")
        print(f"  Throughput with stragglers: {result['throughput_with_straggler']:.2f} steps/sec")


if __name__ == '__main__':
    main()
