#!/usr/bin/env python3
"""
GPU-19: Gang scheduling vs naive pod-by-pod FIFO deadlock simulator.

Models multi-node distributed GPU training jobs where EVERY pod of a job must be
placed before the job can start executing (and already-placed pods hold their GPUs
without releasing while waiting for sibling pods):
  - Naive pod-level scheduling (sequential): concurrent job controllers submit pods
    into a shared pod queue and the scheduler binds pods one at a time. When partial
    allocations exhaust cluster GPUs with zero complete jobs able to start, the cluster
    enters a permanent partial-allocation DEADLOCK (all GPUs held idle).
  - Gang scheduling (all-or-nothing): a job's pods are bound atomically only when the
    cluster can accommodate the entire gang; otherwise 0 pods are bound and 0 GPUs are
    held idle -> 0 deadlocks.

Minimal textbook example (GPU-19 Chapter 5):
  2 nodes × 4 free GPUs = 8 GPUs; 2 jobs each requiring 2 pods × 4 GPUs/pod (8 GPUs/job).
  - Sequential: Job 0 binds Pod 0 (Node 0, 4 GPUs), Job 1 binds Pod 0 (Node 1, 4 GPUs) -> DEADLOCK!
  - Gang: Job 0 binds both pods (8 GPUs), completes, then Job 1 binds both pods -> 0 deadlocks.

References:
  - Kueue waitForPodsReady / blockAdmission: kueue.sigs.k8s.io/docs/tasks/manage/setup_wait_for_pods_ready/
  - Volcano PodGroup (minMember): volcano.sh/en/docs/podgroup/
  - Kubernetes Gang Scheduling (KEP-3850 / v1.37 Beta)
"""

import argparse
import heapq
import random
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Set, Tuple


class SchedulingMode(Enum):
    """Scheduling modes for multi-pod distributed GPU jobs."""
    GANG = "gang"               # All-or-nothing pod placement (deadlock-free)
    SEQUENTIAL = "sequential"   # Naive pod-by-pod FIFO without gang awareness (can deadlock)


@dataclass
class Pod:
    """Represents a single GPU pod belonging to a distributed job."""
    pod_id: int
    job_id: int
    num_gpus: int
    arrival_time: float
    submitted_time: float = 0.0
    scheduled_time: float = 0.0
    node_assigned: int = -1
    gpus_assigned: List[int] = field(default_factory=list)
    status: str = "pending"  # pending, bound, running, completed


@dataclass
class Job:
    """Represents a multi-pod distributed training job requiring all pods simultaneously."""
    job_id: int
    num_pods: int
    gpus_per_pod: int
    arrival_time: float
    duration: float
    pods: List[Pod] = field(default_factory=list)
    scheduled_time: float = 0.0
    completed_time: float = 0.0
    is_deadlocked: bool = False


def build_nvlink_topology(gpus_per_node: int = 8) -> Dict[int, Set[int]]:
    """Build authentic intra-node NVSwitch all-to-all full-mesh topology."""
    return {
        gpu_id: {other for other in range(gpus_per_node) if other != gpu_id}
        for gpu_id in range(gpus_per_node)
    }


def _generate_jobs(
    num_jobs: int,
    pods_per_job: int,
    gpus_per_pod: int,
    seed: int,
    mean_inter_arrival: float = 1.0,
    simultaneous: bool = False,
    pod_create_jitter: float = 2.0,
) -> List[Job]:
    """Generate deterministic list of multi-pod distributed GPU jobs.

    Each pod's `submitted_time` models asynchronous Kubernetes controller pod
    creation (sequential API calls / admission webhook jitter), so pods from
    concurrently submitted jobs naturally interleave in the pod scheduler queue.
    """
    rng = random.Random(seed)
    jobs: List[Job] = []
    arrival_time = 0.0
    for job_id in range(num_jobs):
        if not simultaneous:
            arrival_time += rng.expovariate(1.0 / mean_inter_arrival)
        job = Job(
            job_id=job_id,
            num_pods=pods_per_job,
            gpus_per_pod=gpus_per_pod,
            arrival_time=arrival_time,
            duration=rng.uniform(5.0, 20.0),
        )
        for pod_idx in range(pods_per_job):
            # Pod 0 created at job arrival; sibling pods experience realistic controller jitter
            jitter = 0.0 if (simultaneous or pod_idx == 0) else rng.uniform(0.5, pod_create_jitter)
            pod_submit = arrival_time + jitter
            job.pods.append(
                Pod(
                    pod_id=pod_idx,
                    job_id=job_id,
                    num_gpus=gpus_per_pod,
                    arrival_time=pod_submit,
                    submitted_time=pod_submit,
                )
            )
        jobs.append(job)
    return jobs


def _try_place_pod(cluster_state: List[List[int]], num_gpus: int) -> Tuple[bool, int, List[int]]:
    """Place a single pod on the fullest node that fits (bin-pack)."""
    candidates = [
        (nid, [g for g, used in enumerate(st) if used == 0])
        for nid, st in enumerate(cluster_state)
    ]
    fitting = [(nid, free) for nid, free in candidates if len(free) >= num_gpus]
    if not fitting:
        return False, -1, []
    fitting.sort(key=lambda x: (len(x[1]), x[0]))
    nid, free = fitting[0]
    return True, nid, free[:num_gpus]


def _try_place_gang(
    cluster_state: List[List[int]],
    num_pods: int,
    gpus_per_pod: int,
) -> Tuple[bool, List[Tuple[int, List[int]]]]:
    """Atomically check whether all `num_pods` pods can be placed on the cluster."""
    scratch = [list(st) for st in cluster_state]
    placements: List[Tuple[int, List[int]]] = []
    for _ in range(num_pods):
        ok, nid, gpus = _try_place_pod(scratch, gpus_per_pod)
        if not ok:
            return False, []
        for g in gpus:
            scratch[nid][g] = 1
        placements.append((nid, gpus))
    return True, placements


def simulate_gang_scheduling(
    num_jobs: int = 50,
    pods_per_job: int = 2,
    gpus_per_pod: int = 4,
    seed: int = 42,
    num_nodes: int = 2,
    gpus_per_node: int = 8,
    mean_inter_arrival: float = 1.0,
    simultaneous: bool = False,
) -> Dict:
    """Simulate all-or-nothing gang scheduling across a multi-node GPU cluster."""
    cluster_state = [[0] * gpus_per_node for _ in range(num_nodes)]
    jobs = _generate_jobs(num_jobs, pods_per_job, gpus_per_pod, seed, mean_inter_arrival, simultaneous)

    pending: List[Job] = []
    running_by_id: Dict[int, Job] = {}
    completed_jobs: List[Job] = []
    finish_heap: List[Tuple[float, int]] = []
    next_idx = 0
    current_time = 0.0

    while next_idx < len(jobs) or pending or finish_heap:
        # 1. Complete finished jobs
        while finish_heap and finish_heap[0][0] <= current_time + 1e-12:
            _, jid = heapq.heappop(finish_heap)
            fj = running_by_id.pop(jid)
            for pod in fj.pods:
                for g in pod.gpus_assigned:
                    cluster_state[pod.node_assigned][g] = 0
                pod.status = "completed"
            fj.completed_time = current_time
            completed_jobs.append(fj)

        # 2. Enqueue arrived jobs
        while next_idx < len(jobs) and jobs[next_idx].arrival_time <= current_time + 1e-12:
            pending.append(jobs[next_idx])
            next_idx += 1

        # 3. Gang-schedule FIFO: admit only if ALL pods fit atomically
        while pending:
            job = pending[0]
            ok, placements = _try_place_gang(cluster_state, job.num_pods, job.gpus_per_pod)
            if not ok:
                break
            pending.pop(0)
            job.scheduled_time = current_time
            for pod, (nid, gpus) in zip(job.pods, placements):
                pod.scheduled_time = current_time
                pod.node_assigned = nid
                pod.gpus_assigned = gpus
                pod.status = "running"
                for g in gpus:
                    cluster_state[nid][g] = 1
            running_by_id[job.job_id] = job
            heapq.heappush(finish_heap, (current_time + job.duration, job.job_id))

        # 4. Advance time
        next_times = []
        if finish_heap:
            next_times.append(finish_heap[0][0])
        if next_idx < len(jobs):
            next_times.append(jobs[next_idx].arrival_time)
        if not next_times:
            break
        current_time = min(next_times)

    deadlocked_jobs = len(pending)
    for j in pending:
        j.is_deadlocked = True

    total_queue_time = sum(max(0.0, j.scheduled_time - j.arrival_time) for j in completed_jobs)
    pod_wait_dist: Dict[int, int] = defaultdict(int)
    for j in completed_jobs:
        for p in j.pods:
            pod_wait_dist[int(max(0.0, p.scheduled_time - p.submitted_time) / 5) * 5] += 1

    num_completed = len(completed_jobs)
    return {
        "mode": "gang",
        "num_nodes": num_nodes,
        "gpus_per_node": gpus_per_node,
        "num_completed": num_completed,
        "num_deadlocked": deadlocked_jobs,
        "deadlock_rate": deadlocked_jobs / num_jobs if num_jobs > 0 else 0.0,
        "wasted_gpus_at_deadlock": 0,
        "avg_queue_time": total_queue_time / num_completed if num_completed > 0 else 0.0,
        "pod_wait_distribution": dict(pod_wait_dist),
    }


def simulate_sequential_scheduling(
    num_jobs: int = 50,
    pods_per_job: int = 2,
    gpus_per_pod: int = 4,
    seed: int = 42,
    num_nodes: int = 2,
    gpus_per_node: int = 8,
    mean_inter_arrival: float = 1.0,
    simultaneous: bool = False,
) -> Dict:
    """Simulate naive pod-by-pod FIFO scheduling WITHOUT gang awareness.

    Models Kubernetes kube-scheduler's activeQ + unschedulable backoff queue:
      - Arriving jobs enqueue their pods into `active_q` (interleaved across jobs
        arriving at the same tick, modeling concurrent Job controllers).
      - The scheduler pops pods from `active_q` one at a time and binds them to any
        node with enough free GPUs. Pods that cannot fit move to `unschedulable_q`
        and are re-enqueued behind newly arrived pods when resources are released.
      - Bound pods HOLD their GPUs without releasing until ALL sibling pods of the
        same job are bound; only then does the distributed job start executing.
      - When no job is running (`finish_heap` empty), no pending pod can fit, and
        partially-bound jobs hold GPUs -> permanent partial-allocation DEADLOCK.
    """
    cluster_state = [[0] * gpus_per_node for _ in range(num_nodes)]
    jobs = _generate_jobs(num_jobs, pods_per_job, gpus_per_pod, seed, mean_inter_arrival, simultaneous)
    jobs_by_id = {j.job_id: j for j in jobs}

    # Build global pod arrival stream ordered by (pod.submitted_time, pod.pod_id, pod.job_id)
    # so sibling pods from concurrent jobs arrive in realistic interleaved FIFO order.
    pod_stream: List[Pod] = sorted(
        (p for j in jobs for p in j.pods),
        key=lambda p: (p.submitted_time, p.pod_id, p.job_id),
    )

    active_q: List[Pod] = []
    unschedulable_q: List[Pod] = []
    waiting_job_ids: Set[int] = set()
    running_by_id: Dict[int, Job] = {}
    completed_jobs: List[Job] = []
    finish_heap: List[Tuple[float, int]] = []
    next_pod_idx = 0
    current_time = 0.0
    deadlock_detected = False
    wasted_gpus_at_deadlock = 0

    while next_pod_idx < len(pod_stream) or waiting_job_ids or finish_heap:
        # 1. Process completions of running jobs (frees GPUs and wakes unschedulable pods)
        freed_any = False
        while finish_heap and finish_heap[0][0] <= current_time + 1e-12:
            _, jid = heapq.heappop(finish_heap)
            fj = running_by_id.pop(jid)
            for pod in fj.pods:
                for g in pod.gpus_assigned:
                    cluster_state[pod.node_assigned][g] = 0
                pod.status = "completed"
            fj.completed_time = current_time
            completed_jobs.append(fj)
            freed_any = True

        # 2. Enqueue arrived pods into active_q
        while next_pod_idx < len(pod_stream) and pod_stream[next_pod_idx].submitted_time <= current_time + 1e-12:
            p = pod_stream[next_pod_idx]
            active_q.append(p)
            waiting_job_ids.add(p.job_id)
            next_pod_idx += 1

        # Re-enqueue backed-off pods in FIFO order when resources free up
        if freed_any and unschedulable_q:
            active_q = unschedulable_q + active_q
            unschedulable_q = []

        # 3. Naive pod-by-pod FIFO scheduling from active_q
        while active_q:
            pod = active_q.pop(0)
            if pod.status != "pending":
                continue
            ok, nid, gpus = _try_place_pod(cluster_state, pod.num_gpus)
            if ok:
                pod.scheduled_time = current_time
                pod.node_assigned = nid
                pod.gpus_assigned = gpus
                pod.status = "bound"
                for g in gpus:
                    cluster_state[nid][g] = 1

                job = jobs_by_id[pod.job_id]
                if all(p.status == "bound" for p in job.pods):
                    job.scheduled_time = current_time
                    for p in job.pods:
                        p.status = "running"
                    waiting_job_ids.discard(job.job_id)
                    running_by_id[job.job_id] = job
                    heapq.heappush(finish_heap, (current_time + job.duration, job.job_id))
            else:
                unschedulable_q.append(pod)

        # 4. Deadlock check: no job is running (nothing will ever release GPUs),
        #    partially-bound jobs hold GPUs, and no pending/future pod of size gpus_per_pod can fit!
        held_gpus = sum(sum(st) for st in cluster_state)
        if not finish_heap and waiting_job_ids and held_gpus > 0:
            if not _try_place_pod(cluster_state, gpus_per_pod)[0]:
                deadlock_detected = True
                wasted_gpus_at_deadlock = held_gpus
                break

        # 5. Advance time to next event
        next_times = []
        if finish_heap:
            next_times.append(finish_heap[0][0])
        if next_pod_idx < len(pod_stream):
            next_times.append(pod_stream[next_pod_idx].submitted_time)
        if not next_times:
            break
        current_time = min(next_times)

    # Mark all uncompleted jobs as deadlocked
    completed_ids = {j.job_id for j in completed_jobs}
    deadlocked_list = [j for j in jobs if j.job_id not in completed_ids]
    for j in deadlocked_list:
        j.is_deadlocked = True
    num_deadlocked = len(deadlocked_list)
    partial_holders = sum(1 for j in deadlocked_list if any(p.status == "bound" for p in j.pods))

    total_queue_time = sum(max(0.0, j.scheduled_time - j.arrival_time) for j in completed_jobs)
    pod_wait_dist: Dict[int, int] = defaultdict(int)
    for j in completed_jobs:
        for p in j.pods:
            pod_wait_dist[int(max(0.0, p.scheduled_time - p.submitted_time) / 5) * 5] += 1

    num_completed = len(completed_jobs)
    return {
        "mode": "sequential",
        "num_nodes": num_nodes,
        "gpus_per_node": gpus_per_node,
        "num_completed": num_completed,
        "num_deadlocked": num_deadlocked,
        "partial_holders_at_deadlock": partial_holders,
        "deadlock_detected": deadlock_detected,
        "deadlock_rate": num_deadlocked / num_jobs if num_jobs > 0 else 0.0,
        "wasted_gpus_at_deadlock": wasted_gpus_at_deadlock,
        "avg_queue_time": total_queue_time / num_completed if num_completed > 0 else 0.0,
        "pod_wait_distribution": dict(pod_wait_dist),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Simulate gang scheduling vs naive pod-by-pod FIFO deadlock"
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["gang", "sequential"],
        default="gang",
        help="Scheduling mode (default: gang)",
    )
    parser.add_argument(
        "--num-nodes",
        type=int,
        default=2,
        help="Number of GPU nodes in cluster (default: 2)",
    )
    parser.add_argument(
        "--gpus-per-node",
        type=int,
        default=8,
        help="GPUs per node (default: 8)",
    )
    parser.add_argument(
        "--num-jobs",
        type=int,
        default=50,
        help="Number of jobs to simulate (default: 50)",
    )
    parser.add_argument(
        "--pods-per-job",
        type=int,
        default=2,
        help="Pods per distributed job (default: 2)",
    )
    parser.add_argument(
        "--gpus-per-pod",
        type=int,
        default=4,
        help="GPUs per pod (default: 4)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )

    args = parser.parse_args()

    if args.mode == "gang":
        metrics = simulate_gang_scheduling(
            num_jobs=args.num_jobs,
            pods_per_job=args.pods_per_job,
            gpus_per_pod=args.gpus_per_pod,
            seed=args.seed,
            num_nodes=args.num_nodes,
            gpus_per_node=args.gpus_per_node,
        )
    else:
        metrics = simulate_sequential_scheduling(
            num_jobs=args.num_jobs,
            pods_per_job=args.pods_per_job,
            gpus_per_pod=args.gpus_per_pod,
            seed=args.seed,
            num_nodes=args.num_nodes,
            gpus_per_node=args.gpus_per_node,
        )

    total_gpus = args.num_nodes * args.gpus_per_node
    print(f"\n{'='*70}")
    print(f"Gang Scheduling Simulation: {args.mode.upper()} "
          f"({args.num_nodes} nodes × {args.gpus_per_node} GPUs = {total_gpus} GPUs)")
    print(f"{'='*70}")
    print(f"Jobs (pods={args.pods_per_job}, gpus/pod={args.gpus_per_pod}):")
    print(f"  Completed:              {metrics['num_completed']}")
    print(f"  Deadlocked:             {metrics['num_deadlocked']}")
    print(f"  Deadlock rate:          {metrics['deadlock_rate']*100:.2f}%")
    if metrics['wasted_gpus_at_deadlock'] > 0:
        print(f"  GPUs held at deadlock:  {metrics['wasted_gpus_at_deadlock']} / {total_gpus} "
              f"({metrics['partial_holders_at_deadlock']} partial jobs)")
    print(f"  Avg queue time (sec):   {metrics['avg_queue_time']:.2f}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
