#!/usr/bin/env python3
"""
GPU-18: Compute-Communication Overlap & Gradient Bucketing

Simulates backward-pass gradient computation overlapped with bucketed all-reduce
communication in PyTorch DDP training.

Physical pipeline model (single compute stream + single serialized NCCL stream):
  - Total backward compute: T_comp = num_layers * compute_time_ms
  - Total all-reduce time:  T_comm = comm_time_ms + num_buckets * launch_overhead_ms
  - Split evenly across B = num_buckets buckets:
      bucket_comp = T_comp / B
      bucket_comm = comm_time_ms / B + launch_overhead_ms
  - Bucket i finishes backward at (i + 1) * bucket_comp, and starts all-reduce at
      comm_start[i] = max(compute_end[i], comm_end[i - 1])
      comm_end[i]   = comm_start[i] + bucket_comm
  - Critical path (total step time):
      T_total = max(T_comp, comm_end[B - 1])
              = max(T_comp, T_comm) + min(T_comp, T_comm) / B
    Always satisfies physical bounds: max(T_comp, T_comm) <= T_total <= T_comp + T_comm.

Worked example (GPU-18 Chapter 6):
  T_comp = 160 ms (32 layers × 5 ms), T_comm = 80 ms, B = 8 buckets (launch_overhead = 0):
    No overlap: 240.0 ms
    Overlapped: 160.0 + 10.0 = 170.0 ms (70 ms / 80 ms = 87.5% of communication hidden)

References:
  - Li et al., "PyTorch Distributed: Experiences on Accelerating Data Parallel Training", VLDB 2020
  - PyTorch DDP: https://docs.pytorch.org/docs/main/generated/torch.nn.parallel.DistributedDataParallel.html
  - MegaScale (arXiv 2402.15627): Large-scale training with gradient bucketing
"""

import argparse
from dataclasses import dataclass


@dataclass
class OverlapScenario:
    """Backward pass and bucketed all-reduce scenario."""
    num_layers: int
    compute_time_ms: float      # backward compute time per layer (ms)
    comm_time_ms: float         # TOTAL all-reduce communication time across all gradients (ms)
    num_buckets: int            # number of gradient buckets (>= 1)
    launch_overhead_ms: float = 0.0  # optional per-bucket collective startup latency (ms)


def compute_overlap_timeline(scenario: OverlapScenario) -> dict:
    """
    Simulate bucketed backward compute + serialized all-reduce overlap.

    Returns exact timeline metrics bounded by:
      max(T_comp, T_comm) <= best_overlap_ms <= T_comp + T_comm.
    """
    if scenario.num_layers <= 0:
        raise ValueError("num_layers must be positive")
    if scenario.num_buckets <= 0:
        raise ValueError("num_buckets must be positive")
    if scenario.compute_time_ms < 0 or scenario.comm_time_ms < 0 or scenario.launch_overhead_ms < 0:
        raise ValueError("timing parameters must be non-negative")

    total_compute = scenario.compute_time_ms * scenario.num_layers
    bucket_compute = total_compute / scenario.num_buckets
    bucket_comm = (scenario.comm_time_ms / scenario.num_buckets) + scenario.launch_overhead_ms
    total_comm = bucket_comm * scenario.num_buckets

    # Exact event-by-event timeline on 1 compute stream + 1 serialized comm stream
    last_comm_end = 0.0
    for i in range(scenario.num_buckets):
        compute_end = (i + 1) * bucket_compute
        comm_start = max(compute_end, last_comm_end)
        comm_end = comm_start + bucket_comm
        last_comm_end = comm_end

    # Critical path: max(T_comp, T_comm) + exposed_tail (= min(T_comp, T_comm) / B)
    overlap_time = max(total_compute, last_comm_end)
    exposed_tail = overlap_time - max(total_compute, total_comm)
    no_overlap_time = total_compute + total_comm

    exposed_comm_ms = max(0.0, overlap_time - total_compute)
    hidden_comm_ms = max(0.0, total_comm - exposed_comm_ms)
    exposed_comm_pct = (exposed_comm_ms / total_comm * 100.0) if total_comm > 0 else 0.0
    hidden_comm_pct = (hidden_comm_ms / total_comm * 100.0) if total_comm > 0 else 0.0
    speedup = no_overlap_time / overlap_time if overlap_time > 0 else 1.0

    return {
        'num_layers': scenario.num_layers,
        'num_buckets': scenario.num_buckets,
        'bucket_compute_ms': bucket_compute,
        'bucket_comm_ms': bucket_comm,
        'total_compute_ms': total_compute,
        'total_comm_ms': total_comm,
        'total_no_overlap_ms': no_overlap_time,
        'best_overlap_ms': overlap_time,
        'exposed_tail_ms': exposed_tail,
        'exposed_comm_ms': exposed_comm_ms,
        'hidden_comm_ms': hidden_comm_ms,
        'exposed_comm_pct': exposed_comm_pct,
        'hidden_comm_pct': hidden_comm_pct,
        'speedup': speedup,
    }


def main():
    parser = argparse.ArgumentParser(
        description='Simulate compute-communication overlap in DDP'
    )
    parser.add_argument(
        'command',
        choices=['timeline', 'bucket-sweep', 'example'],
        help='Simulation type',
    )
    parser.add_argument(
        '--num-layers',
        type=int,
        default=24,
        help='Number of transformer layers (default: 24)',
    )
    parser.add_argument(
        '--compute-time-ms',
        type=float,
        default=5.0,
        help='Backward compute time per layer in ms (default: 5.0)',
    )
    parser.add_argument(
        '--comm-time-ms',
        type=float,
        default=50.0,
        help='Total all-reduce time across all gradients in ms (default: 50.0)',
    )
    parser.add_argument(
        '--num-buckets',
        type=int,
        default=4,
        help='Number of gradient buckets (default: 4)',
    )
    parser.add_argument(
        '--launch-overhead-ms',
        type=float,
        default=0.0,
        help='Per-bucket collective launch latency in ms (default: 0.0)',
    )

    args = parser.parse_args()

    scenario = OverlapScenario(
        num_layers=args.num_layers,
        compute_time_ms=args.compute_time_ms,
        comm_time_ms=args.comm_time_ms,
        num_buckets=args.num_buckets,
        launch_overhead_ms=args.launch_overhead_ms,
    )

    if args.command == 'timeline':
        result = compute_overlap_timeline(scenario)
        print("Overlap Timeline (gradient buckets)")
        print(f"Layers:              {result['num_layers']}")
        print(f"Buckets:             {result['num_buckets']}")
        print(f"Compute per layer:   {args.compute_time_ms:.1f} ms")
        print(f"Total compute:       {result['total_compute_ms']:.1f} ms ({result['bucket_compute_ms']:.2f} ms/bucket)")
        print(f"Total comm:          {result['total_comm_ms']:.1f} ms ({result['bucket_comm_ms']:.2f} ms/bucket)")
        print(f"\nNo overlap:          {result['total_no_overlap_ms']:.1f} ms")
        print(f"Overlapped total:    {result['best_overlap_ms']:.1f} ms")
        print(f"Exposed comm:        {result['exposed_comm_ms']:.1f} ms ({result['exposed_comm_pct']:.1f}%)")
        print(f"Hidden comm:         {result['hidden_comm_ms']:.1f} ms ({result['hidden_comm_pct']:.1f}%)")
        print(f"Speedup:             {result['speedup']:.2f}x")

    elif args.command == 'bucket-sweep':
        total_comp = scenario.num_layers * scenario.compute_time_ms
        print(f"Effect of bucket count on critical path "
              f"(compute={total_comp:.1f} ms, total_comm={scenario.comm_time_ms:.1f} ms, "
              f"launch={scenario.launch_overhead_ms:.2f} ms/bucket)")
        print(f"{'Buckets':>8} {'Total (ms)':>12} {'Exposed (ms)':>14} {'Speedup':>10} {'Comm hidden %':>15}")
        print("-" * 64)

        for num_b in [1, 2, 4, 8, 12, 24]:
            scenario.num_buckets = num_b
            result = compute_overlap_timeline(scenario)
            print(f"{num_b:>8} {result['best_overlap_ms']:>12.1f} {result['exposed_comm_ms']:>14.1f} "
                  f"{result['speedup']:>9.2f}x {result['hidden_comm_pct']:>14.1f}%")

    elif args.command == 'example':
        print("Example: DDP training with gradient bucketing (GPU-18 Chapter 6)")
        print("(32 layers × 5.0 ms = 160.0 ms backward compute, 80.0 ms total all-reduce)\n")

        ex = OverlapScenario(
            num_layers=32,
            compute_time_ms=5.0,
            comm_time_ms=80.0,
            num_buckets=8,
            launch_overhead_ms=args.launch_overhead_ms,
        )

        print(f"{'Scenario':16} {'Total (ms)':>12} {'Exposed (ms)':>14} {'Comm hidden %':>15} {'Speedup':>10}")
        print("-" * 72)

        for num_b in [1, 4, 8, 16, 32]:
            ex.num_buckets = num_b
            result = compute_overlap_timeline(ex)
            print(f"Buckets={num_b:<8} {result['best_overlap_ms']:>12.1f} {result['exposed_comm_ms']:>14.1f} "
                  f"{result['hidden_comm_pct']:>14.1f}% {result['speedup']:>9.2f}x")


if __name__ == '__main__':
    main()
