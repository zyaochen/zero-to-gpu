#!/usr/bin/env python3
"""
GPU-19: Kubernetes GPU cluster scheduling, topology, and fragmentation simulator.

Models a multi-node Kubernetes GPU cluster (default: 4 nodes × 8 GPUs = 32 GPUs):
  - Authentic intra-node topologies (--topology):
      * nvswitch  (default, DGX/HGX H100): 4 NVSwitches, all-to-all 1-hop full mesh;
                  every intra-node GPU pair has identical 450 GB/s unidirectional NVLink BW.
      * pcie-tree (non-NVSwitch dual-socket server): 2 NUMA sockets ({0..3}, {4..7}),
                  each with 2 PCIe switches ({0,1}, {2,3} and {4,5}, {6,7}).
  - Node-selection policies (--strategy):
      * bin-pack       (Kubernetes NodeResourcesFit MostAllocated)
      * spread         (Kubernetes NodeResourcesFit LeastAllocated)
      * first-fit      (lowest node index + lowest GPU indices)
      * topology-aware (bin-pack across nodes + NUMA/PCIe-switch aware within node)
  - Queue policies (--queue-policy):
      * best-effort-fifo (default, Kueue default: smaller jobs may bypass blocked head)
      * strict-fifo      (strict head-of-line FIFO)
  - True time-integrated cluster fragmentation:
      Counts GPU-seconds where total cluster free GPUs >= waiting job's request,
      yet no single node has enough free GPUs to fit it.

References:
  - NVIDIA DGX H100 User Guide (NVSwitch all-to-all topology)
  - Kubernetes Resource Bin Packing (MostAllocated / LeastAllocated)
  - Kueue ClusterQueue (BestEffortFIFO / StrictFIFO)
  - Jeon et al., "Analysis of Large-Scale Multi-Tenant GPU Clusters" (Philly, USENIX ATC 2019)
"""

import argparse
import heapq
import random
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

GPUS_PER_NODE = 8
NVLINK_BW_SINGLE = 450  # GB/s unidirectional per H100 GPU via NVSwitch

# Dual-socket PCIe-tree topology (non-NVSwitch 8-GPU node):
# Socket 0: PCIe switches {0,1} and {2,3}
# Socket 1: PCIe switches {4,5} and {6,7}
PCIE_SWITCH_GROUPS = [(0, 1), (2, 3), (4, 5), (6, 7)]
NUMA_SOCKET_GROUPS = [(0, 1, 2, 3), (4, 5, 6, 7)]


class PlacementStrategy(Enum):
    """Cluster scheduling strategies."""
    BIN_PACK = "bin-pack"
    SPREAD = "spread"
    FIRST_FIT = "first-fit"
    TOPOLOGY_AWARE = "topology-aware"


class IntraNodeTopology(Enum):
    """Intra-node GPU interconnect topology."""
    NVSWITCH = "nvswitch"
    PCIE_TREE = "pcie-tree"


@dataclass
class NVLinkNode:
    """Represents a GPU and its 1-hop high-bandwidth peers within a node."""
    gpu_id: int
    neighbors: List[int]
    numa_socket: int = 0
    pcie_switch: int = 0


@dataclass
class Job:
    """Represents a single-node GPU job (1..8 GPUs)."""
    job_id: int
    num_gpus: int
    arrival_time: float
    duration: float
    submitted_time: float = 0.0
    scheduled_time: float = 0.0
    node_assigned: int = -1
    gpus_assigned: List[int] = field(default_factory=list)


def build_nvlink_topology(
    topology_kind: IntraNodeTopology = IntraNodeTopology.NVSWITCH,
) -> Dict[int, NVLinkNode]:
    """Build authentic 8-GPU intra-node topology (NVSwitch full mesh or dual-socket PCIe tree)."""
    topology: Dict[int, NVLinkNode] = {}
    for gpu_id in range(GPUS_PER_NODE):
        numa = 0 if gpu_id < 4 else 1
        pcie_sw = gpu_id // 2
        if topology_kind == IntraNodeTopology.NVSWITCH:
            # DGX/HGX H100: 4 NVSwitches connect all 8 GPUs all-to-all in 1 hop
            neighbors = [other for other in range(GPUS_PER_NODE) if other != gpu_id]
        else:
            # PCIe tree: 1-hop peer is the sibling GPU under the same PCIe switch
            sibling = gpu_id ^ 1
            neighbors = [sibling]
        topology[gpu_id] = NVLinkNode(
            gpu_id=gpu_id,
            neighbors=neighbors,
            numa_socket=numa,
            pcie_switch=pcie_sw,
        )
    return topology


def is_topology_aware_placement(
    job_gpus: List[int],
    topology: Dict[int, NVLinkNode],
    topology_kind: IntraNodeTopology = IntraNodeTopology.NVSWITCH,
) -> bool:
    """Check whether assigned GPUs within a node satisfy intra-node locality.

    - nvswitch: all 8 GPUs are 1-hop full-mesh via NVSwitch, so any subset is 100% local.
    - pcie-tree:
        * 1 GPU or 8 GPUs -> local
        * 2 GPUs -> must share the same PCIe switch ({0,1}, {2,3}, {4,5}, {6,7})
        * 3..4 GPUs -> must stay within a single NUMA socket ({0..3} or {4..7})
        * 5..7 GPUs -> inevitably spans two NUMA sockets -> False
    """
    k = len(job_gpus)
    if k <= 1 or k == GPUS_PER_NODE:
        return True
    if topology_kind == IntraNodeTopology.NVSWITCH:
        # Every pair is a direct 1-hop NVSwitch peer
        for g in job_gpus:
            for other in job_gpus:
                if g != other and other not in topology[g].neighbors:
                    return False
        return True

    # pcie-tree locality check
    if k == 2:
        return topology[job_gpus[0]].pcie_switch == topology[job_gpus[1]].pcie_switch
    if k <= 4:
        return len({topology[g].numa_socket for g in job_gpus}) == 1
    return False


def _select_gpus_on_node(
    node_state: List[int],
    num_gpus: int,
    topology: Dict[int, NVLinkNode],
    topology_kind: IntraNodeTopology,
    topo_aware: bool,
) -> List[int]:
    """Select `num_gpus` free GPU indices on a node that is guaranteed to have enough."""
    free = [i for i in range(GPUS_PER_NODE) if node_state[i] == 0]
    if not topo_aware or topology_kind == IntraNodeTopology.NVSWITCH or num_gpus == GPUS_PER_NODE:
        return free[:num_gpus]

    # PCIe-tree topology-aware intra-node selection:
    free_set = set(free)
    if num_gpus == 1:
        # Prefer a GPU whose PCIe-switch sibling is already busy, preserving intact pairs
        for g in free:
            if (g ^ 1) not in free_set:
                return [g]
        return [free[0]]

    if num_gpus == 2:
        # Prefer an intact PCIe-switch pair {0,1}, {2,3}, {4,5}, {6,7}
        for pair in PCIE_SWITCH_GROUPS:
            if pair[0] in free_set and pair[1] in free_set:
                return [pair[0], pair[1]]
        # Next best: same NUMA socket
        for sock in NUMA_SOCKET_GROUPS:
            avail = [g for g in sock if g in free_set]
            if len(avail) >= 2:
                return avail[:2]
        return free[:2]

    if num_gpus <= 4:
        # Prefer a single NUMA socket (packing onto the fuller socket that still fits)
        sock_candidates = [
            [g for g in sock if g in free_set]
            for sock in NUMA_SOCKET_GROUPS
        ]
        fitting = [avail for avail in sock_candidates if len(avail) >= num_gpus]
        if fitting:
            fitting.sort(key=len)  # bin-pack within socket to keep the other socket intact
            return fitting[0][:num_gpus]
        return free[:num_gpus]

    return free[:num_gpus]


def schedule_on_cluster(
    cluster_state: List[List[int]],
    job: Job,
    strategy: PlacementStrategy,
    topology: Dict[int, NVLinkNode],
    topology_kind: IntraNodeTopology,
) -> Tuple[bool, int, List[int]]:
    """Select (node_id, gpu_ids) across the multi-node cluster according to `strategy`."""
    candidates = [
        (node_id, sum(1 for s in state if s == 0))
        for node_id, state in enumerate(cluster_state)
        if sum(1 for s in state if s == 0) >= job.num_gpus
    ]
    if not candidates:
        return False, -1, []

    if strategy == PlacementStrategy.BIN_PACK:
        # MostAllocated: fewest free GPUs (highest utilization) first; tie-break by node_id
        candidates.sort(key=lambda x: (x[1], x[0]))
        node_id = candidates[0][0]
        gpus = _select_gpus_on_node(cluster_state[node_id], job.num_gpus, topology, topology_kind, topo_aware=True)
        return True, node_id, gpus

    if strategy == PlacementStrategy.TOPOLOGY_AWARE:
        # MostAllocated + explicit preference for a node offering an intra-node local placement
        def _score(item: Tuple[int, int]) -> Tuple[int, int, int]:
            nid, free_cnt = item
            chosen = _select_gpus_on_node(cluster_state[nid], job.num_gpus, topology, topology_kind, topo_aware=True)
            is_local = 0 if is_topology_aware_placement(chosen, topology, topology_kind) else 1
            return (is_local, free_cnt, nid)

        candidates.sort(key=_score)
        node_id = candidates[0][0]
        gpus = _select_gpus_on_node(cluster_state[node_id], job.num_gpus, topology, topology_kind, topo_aware=True)
        return True, node_id, gpus

    if strategy == PlacementStrategy.SPREAD:
        # LeastAllocated: most free GPUs (lowest utilization) first; tie-break by node_id
        candidates.sort(key=lambda x: (-x[1], x[0]))
        node_id = candidates[0][0]
        gpus = _select_gpus_on_node(cluster_state[node_id], job.num_gpus, topology, topology_kind, topo_aware=False)
        return True, node_id, gpus

    # FIRST_FIT: lowest node index that fits + lowest GPU indices
    node_id = candidates[0][0]
    gpus = _select_gpus_on_node(cluster_state[node_id], job.num_gpus, topology, topology_kind, topo_aware=False)
    return True, node_id, gpus


def simulate(
    strategy: PlacementStrategy,
    num_jobs: int = 120,
    job_size_dist: Optional[List[Tuple[int, float]]] = None,
    seed: int = 42,
    num_nodes: int = 4,
    topology_kind: IntraNodeTopology = IntraNodeTopology.NVSWITCH,
    queue_policy: str = "best-effort-fifo",
    mean_inter_arrival: float = 0.8,
) -> Dict:
    """Simulate GPU job scheduling on a multi-node Kubernetes cluster.

    Args:
        strategy: BIN_PACK, SPREAD, FIRST_FIT, or TOPOLOGY_AWARE
        num_jobs: number of jobs to simulate
        job_size_dist: list of (num_gpus, probability) pairs (each <= 8)
        seed: random seed
        num_nodes: number of 8-GPU nodes in the cluster (default: 4 = 32 GPUs)
        topology_kind: NVSWITCH (DGX H100) or PCIE_TREE (dual-socket PCIe)
        queue_policy: 'best-effort-fifo' (Kueue default) or 'strict-fifo'
        mean_inter_arrival: mean Poisson inter-arrival time in seconds

    Returns:
        metrics dict including true time-integrated fragmentation_rate, avg_queue_time,
        idle_gpu_seconds, fragmented_gpu_seconds, frag_blocked_jobs, topology_aware_ratio.
    """
    if job_size_dist is None:
        # Mix of small (1-2 GPU), medium (4 GPU), and full-node (8 GPU) jobs
        job_size_dist = [(1, 0.30), (2, 0.35), (4, 0.15), (8, 0.20)]

    if queue_policy not in ("best-effort-fifo", "strict-fifo"):
        raise ValueError(f"Unknown queue_policy: {queue_policy}")

    rng = random.Random(seed)
    topology = build_nvlink_topology(topology_kind)

    cluster_state = [[0] * GPUS_PER_NODE for _ in range(num_nodes)]
    total_cluster_gpus = num_nodes * GPUS_PER_NODE

    # Generate Poisson job arrivals
    future_jobs: List[Job] = []
    arrival_time = 0.0
    sizes = [x[0] for x in job_size_dist]
    weights = [x[1] for x in job_size_dist]
    for job_id in range(num_jobs):
        arrival_time += rng.expovariate(1.0 / mean_inter_arrival)
        size = rng.choices(sizes, weights=weights, k=1)[0]
        duration = rng.uniform(8.0, 24.0)
        future_jobs.append(
            Job(
                job_id=job_id,
                num_gpus=size,
                arrival_time=arrival_time,
                duration=duration,
                submitted_time=arrival_time,
            )
        )

    pending: List[Job] = []
    running_by_id: Dict[int, Job] = {}
    completed_jobs: List[Job] = []
    finish_heap: List[Tuple[float, int]] = []
    next_arrival_idx = 0

    current_time = 0.0
    total_idle_gpu_sec = 0.0
    total_cluster_gpu_sec = 0.0
    fragmented_gpu_sec = 0.0
    frag_blocked_job_ids = set()

    def _integrate(dt: float) -> None:
        nonlocal total_idle_gpu_sec, total_cluster_gpu_sec, fragmented_gpu_sec
        if dt <= 0.0:
            return
        free_per_node = [sum(1 for s in st if s == 0) for st in cluster_state]
        total_free = sum(free_per_node)
        max_node_free = max(free_per_node)

        total_idle_gpu_sec += total_free * dt
        total_cluster_gpu_sec += total_cluster_gpus * dt

        # True fragmentation: total cluster free GPUs can cover a pending job,
        # yet no single node has enough contiguous free GPUs to fit it.
        blocked_by_frag = False
        for wj in pending:
            if max_node_free < wj.num_gpus <= total_free:
                blocked_by_frag = True
                frag_blocked_job_ids.add(wj.job_id)
        if blocked_by_frag:
            fragmented_gpu_sec += total_free * dt

    while next_arrival_idx < len(future_jobs) or pending or finish_heap:
        # 1. Process all completions at or before current_time
        while finish_heap and finish_heap[0][0] <= current_time + 1e-12:
            _, jid = heapq.heappop(finish_heap)
            fj = running_by_id.pop(jid)
            for gid in fj.gpus_assigned:
                cluster_state[fj.node_assigned][gid] = 0
            completed_jobs.append(fj)

        # 2. Enqueue all arrivals at or before current_time
        while next_arrival_idx < len(future_jobs) and future_jobs[next_arrival_idx].arrival_time <= current_time + 1e-12:
            pending.append(future_jobs[next_arrival_idx])
            next_arrival_idx += 1

        # 3. Schedule pending jobs according to queue_policy
        if queue_policy == "strict-fifo":
            while pending:
                job = pending[0]
                ok, nid, gpus = schedule_on_cluster(cluster_state, job, strategy, topology, topology_kind)
                if not ok:
                    break
                pending.pop(0)
                job.scheduled_time = current_time
                job.node_assigned = nid
                job.gpus_assigned = gpus
                for gid in gpus:
                    cluster_state[nid][gid] = 1
                running_by_id[job.job_id] = job
                heapq.heappush(finish_heap, (current_time + job.duration, job.job_id))
        else:
            # best-effort-fifo: iterate in arrival order; bypass blocked jobs
            still_pending: List[Job] = []
            for job in pending:
                ok, nid, gpus = schedule_on_cluster(cluster_state, job, strategy, topology, topology_kind)
                if ok:
                    job.scheduled_time = current_time
                    job.node_assigned = nid
                    job.gpus_assigned = gpus
                    for gid in gpus:
                        cluster_state[nid][gid] = 1
                    running_by_id[job.job_id] = job
                    heapq.heappush(finish_heap, (current_time + job.duration, job.job_id))
                else:
                    still_pending.append(job)
            pending = still_pending

        # 4. Determine next event time and integrate cluster state over dt
        next_times = []
        if finish_heap:
            next_times.append(finish_heap[0][0])
        if next_arrival_idx < len(future_jobs):
            next_times.append(future_jobs[next_arrival_idx].arrival_time)

        if not next_times:
            break

        next_t = min(next_times)
        _integrate(next_t - current_time)
        current_time = next_t

    num_completed = len(completed_jobs)
    total_queue_time = sum(max(0.0, j.scheduled_time - j.submitted_time) for j in completed_jobs)
    avg_queue_time = total_queue_time / num_completed if num_completed > 0 else 0.0

    multi_gpu_jobs = [j for j in completed_jobs if j.num_gpus > 1]
    topo_local_all = sum(
        1 for j in completed_jobs if is_topology_aware_placement(j.gpus_assigned, topology, topology_kind)
    )
    topo_local_multi = sum(
        1 for j in multi_gpu_jobs if is_topology_aware_placement(j.gpus_assigned, topology, topology_kind)
    )

    fragmentation_rate = (
        fragmented_gpu_sec / total_idle_gpu_sec if total_idle_gpu_sec > 0 else 0.0
    )
    utilization = (
        (total_cluster_gpu_sec - total_idle_gpu_sec) / total_cluster_gpu_sec
        if total_cluster_gpu_sec > 0
        else 0.0
    )

    return {
        "strategy": strategy.value,
        "topology": topology_kind.value,
        "num_nodes": num_nodes,
        "queue_policy": queue_policy,
        "num_completed": num_completed,
        "makespan_seconds": current_time,
        "utilization": utilization,
        "fragmentation_rate": fragmentation_rate,
        "fragmented_gpu_seconds": fragmented_gpu_sec,
        "frag_blocked_jobs": len(frag_blocked_job_ids),
        "avg_queue_time": avg_queue_time,
        "idle_gpu_seconds": total_idle_gpu_sec,
        "idle_gpu_hours": total_idle_gpu_sec / 3600.0,
        "topology_aware_ratio": topo_local_all / num_completed if num_completed > 0 else 0.0,
        "multi_gpu_local_ratio": topo_local_multi / len(multi_gpu_jobs) if multi_gpu_jobs else 1.0,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Simulate multi-node Kubernetes GPU scheduling (bin-pack vs spread & topology)"
    )
    parser.add_argument(
        "--strategy",
        type=str,
        choices=["bin-pack", "spread", "first-fit", "topology-aware"],
        default="bin-pack",
        help="Scheduling strategy (default: bin-pack = MostAllocated)",
    )
    parser.add_argument(
        "--topology",
        type=str,
        choices=["nvswitch", "pcie-tree"],
        default="nvswitch",
        help="Intra-node topology: nvswitch (DGX H100 all-to-all) or pcie-tree (dual-socket PCIe)",
    )
    parser.add_argument(
        "--num-nodes",
        type=int,
        default=4,
        help="Number of 8-GPU nodes in cluster (default: 4)",
    )
    parser.add_argument(
        "--queue-policy",
        type=str,
        choices=["best-effort-fifo", "strict-fifo"],
        default="best-effort-fifo",
        help="Queue policy (default: best-effort-fifo)",
    )
    parser.add_argument(
        "--num-jobs",
        type=int,
        default=120,
        help="Number of jobs to simulate (default: 120)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )

    args = parser.parse_args()

    strategy = PlacementStrategy(args.strategy)
    topo_kind = IntraNodeTopology(args.topology)
    metrics = simulate(
        strategy,
        num_jobs=args.num_jobs,
        seed=args.seed,
        num_nodes=args.num_nodes,
        topology_kind=topo_kind,
        queue_policy=args.queue_policy,
    )

    print(f"\n{'='*70}")
    print(f"Scheduling Simulation: {strategy.value} "
          f"(nodes={args.num_nodes}×8 GPUs, topo={topo_kind.value}, queue={args.queue_policy})")
    print(f"{'='*70}")
    print(f"Completed jobs:                {metrics['num_completed']}")
    print(f"Cluster utilization:           {metrics['utilization']*100:.2f}%")
    print(f"Fragmentation rate (of idle):  {metrics['fragmentation_rate']*100:.2f}%")
    print(f"Fragmented GPU-seconds:        {metrics['fragmented_gpu_seconds']:.2f}")
    print(f"Jobs blocked by fragmentation: {metrics['frag_blocked_jobs']}")
    print(f"Avg queue time (seconds):      {metrics['avg_queue_time']:.2f}")
    print(f"Total idle GPU-seconds:        {metrics['idle_gpu_seconds']:.2f} ({metrics['idle_gpu_hours']:.2f} GPU-hours)")
    print(f"Intra-node local placements:   {metrics['topology_aware_ratio']*100:.2f}% "
          f"(multi-GPU: {metrics['multi_gpu_local_ratio']*100:.2f}%)")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
