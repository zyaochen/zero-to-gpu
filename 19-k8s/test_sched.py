#!/usr/bin/env python3
"""
Unit tests for GPU-19 Kubernetes scheduling & gang-deadlock simulators.

Verifies:
  1. Authentic intra-node topology: NVSwitch all-to-all (100% intra-node locality)
     vs dual-socket PCIe-tree (topology-aware strictly outperforms first-fit).
  2. Multi-node cluster fragmentation genuinely depends on bin-pack (MostAllocated)
     vs spread (LeastAllocated), with units in GPU-seconds (not mislabeled GPU-hours).
  3. Gang scheduling vs naive pod-by-pod FIFO reproduces real partial-allocation
     deadlock (both minimal 2-node 2-job Chapter 5 example and 50-job stream)
     and proves gang scheduling resolves it with 0 deadlocks.

Run:
  python3 test_sched.py
  pytest test_sched.py
"""

import math
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from sim_sched import (
    simulate,
    PlacementStrategy,
    IntraNodeTopology,
    build_nvlink_topology,
    is_topology_aware_placement,
)
from sim_gang import simulate_gang_scheduling, simulate_sequential_scheduling


def test_nvswitch_all_to_all_topology():
    """DGX H100 has 4 NVSwitches (all-to-all 1-hop full mesh, NOT a double-ring)."""
    topo = build_nvlink_topology(IntraNodeTopology.NVSWITCH)
    for g in range(8):
        assert len(topo[g].neighbors) == 7, f"GPU {g} must connect to all 7 other GPUs via NVSwitch"
        assert g not in topo[g].neighbors

    # Any subset on an NVSwitch node has identical 1-hop locality (e.g. {0,2,5,7} == {0,1,2,3})
    assert is_topology_aware_placement([0, 2, 5, 7], topo, IntraNodeTopology.NVSWITCH)
    assert is_topology_aware_placement([0, 4], topo, IntraNodeTopology.NVSWITCH)

    # Consequently, on nvswitch nodes, all strategies achieve 100% intra-node NVLink locality
    m_ff = simulate(PlacementStrategy.FIRST_FIT, num_jobs=60, seed=42, topology_kind=IntraNodeTopology.NVSWITCH)
    m_ta = simulate(PlacementStrategy.TOPOLOGY_AWARE, num_jobs=60, seed=42, topology_kind=IntraNodeTopology.NVSWITCH)
    assert m_ff['topology_aware_ratio'] == 1.0
    assert m_ta['topology_aware_ratio'] == 1.0


def test_pcie_tree_topology_aware_beats_first_fit():
    """On non-NVSwitch dual-socket PCIe-tree nodes, topology-aware strictly beats first-fit."""
    topo = build_nvlink_topology(IntraNodeTopology.PCIE_TREE)
    assert is_topology_aware_placement([0, 1], topo, IntraNodeTopology.PCIE_TREE)
    assert not is_topology_aware_placement([1, 2], topo, IntraNodeTopology.PCIE_TREE)  # crosses PCIe switch
    assert is_topology_aware_placement([0, 1, 2, 3], topo, IntraNodeTopology.PCIE_TREE)
    assert not is_topology_aware_placement([2, 3, 4, 5], topo, IntraNodeTopology.PCIE_TREE)  # crosses NUMA

    # Mix of 1/2/4-GPU jobs on a single PCIe-tree node forces fragmentation of PCIe switches
    dist = [(1, 0.45), (2, 0.40), (4, 0.15)]
    m_ff = simulate(
        PlacementStrategy.FIRST_FIT, num_jobs=150, job_size_dist=dist, seed=7,
        num_nodes=1, topology_kind=IntraNodeTopology.PCIE_TREE, mean_inter_arrival=1.2,
    )
    m_ta = simulate(
        PlacementStrategy.TOPOLOGY_AWARE, num_jobs=150, job_size_dist=dist, seed=7,
        num_nodes=1, topology_kind=IntraNodeTopology.PCIE_TREE, mean_inter_arrival=1.2,
    )
    assert m_ta['multi_gpu_local_ratio'] > m_ff['multi_gpu_local_ratio'], (
        f"Expected topology-aware ({m_ta['multi_gpu_local_ratio']:.2%}) > "
        f"first-fit ({m_ff['multi_gpu_local_ratio']:.2%}) on PCIe-tree"
    )


def test_bin_pack_reduces_fragmentation_vs_spread():
    """Multi-node fragmentation genuinely depends on policy: bin-pack < spread."""
    m_pack = simulate(PlacementStrategy.BIN_PACK, num_jobs=120, seed=42, num_nodes=4)
    m_spread = simulate(PlacementStrategy.SPREAD, num_jobs=120, seed=42, num_nodes=4)

    assert m_pack['num_completed'] == 120
    assert m_spread['num_completed'] == 120
    assert 0.0 <= m_pack['fragmentation_rate'] <= 1.0
    assert 0.0 <= m_spread['fragmentation_rate'] <= 1.0

    # Spread scatters small jobs across nodes, blocking 8-GPU jobs while >=8 GPUs are free
    assert m_pack['fragmentation_rate'] < m_spread['fragmentation_rate'], (
        f"Expected bin-pack frag ({m_pack['fragmentation_rate']:.3f}) < "
        f"spread frag ({m_spread['fragmentation_rate']:.3f})"
    )
    assert m_spread['fragmented_gpu_seconds'] > 2.0 * m_pack['fragmented_gpu_seconds'], (
        f"Expected spread fragmented GPU-sec ({m_spread['fragmented_gpu_seconds']:.1f}) > "
        f"2x bin-pack ({m_pack['fragmented_gpu_seconds']:.1f})"
    )
    assert m_pack['utilization'] > m_spread['utilization']
    assert m_pack['avg_queue_time'] < m_spread['avg_queue_time'], (
        f"Expected lower avg queue time under bin-pack ({m_pack['avg_queue_time']:.2f}s) "
        f"than spread ({m_spread['avg_queue_time']:.2f}s)"
    )

    # Units check: idle_gpu_hours == idle_gpu_seconds / 3600
    assert math.isclose(m_pack['idle_gpu_hours'], m_pack['idle_gpu_seconds'] / 3600.0, rel_tol=1e-9)


def test_strict_fifo_vs_best_effort_fifo():
    """StrictFIFO has higher head-of-line queue time than BestEffortFIFO."""
    m_be = simulate(PlacementStrategy.SPREAD, num_jobs=100, seed=42, num_nodes=4, queue_policy="best-effort-fifo")
    m_sf = simulate(PlacementStrategy.SPREAD, num_jobs=100, seed=42, num_nodes=4, queue_policy="strict-fifo")
    assert m_sf['avg_queue_time'] > m_be['avg_queue_time']


def test_reproducibility():
    """Identical seeds yield identical scheduling metrics."""
    m1 = simulate(PlacementStrategy.BIN_PACK, num_jobs=50, seed=123, num_nodes=4)
    m2 = simulate(PlacementStrategy.BIN_PACK, num_jobs=50, seed=123, num_nodes=4)
    assert m1 == m2

    g1 = simulate_gang_scheduling(num_jobs=30, pods_per_job=2, gpus_per_pod=4, seed=123)
    g2 = simulate_gang_scheduling(num_jobs=30, pods_per_job=2, gpus_per_pod=4, seed=123)
    assert g1 == g2


def test_gang_minimal_chapter5_deadlock():
    """Reproduce GPU-19 Ch 5 minimal deadlock: 2 nodes × 4 GPUs, 2 jobs × 2 pods × 4 GPUs."""
    seq = simulate_sequential_scheduling(
        num_jobs=2, pods_per_job=2, gpus_per_pod=4, seed=42,
        num_nodes=2, gpus_per_node=4, simultaneous=True,
    )
    gang = simulate_gang_scheduling(
        num_jobs=2, pods_per_job=2, gpus_per_pod=4, seed=42,
        num_nodes=2, gpus_per_node=4, simultaneous=True,
    )

    # Naive sequential MUST deadlock with both jobs holding 1 pod (4 GPUs each = 8 GPUs wasted)
    assert seq['deadlock_detected'] is True
    assert seq['num_completed'] == 0
    assert seq['num_deadlocked'] == 2
    assert seq['wasted_gpus_at_deadlock'] == 8
    assert seq['partial_holders_at_deadlock'] == 2

    # Gang scheduling MUST resolve deadlock completely
    assert gang['num_completed'] == 2
    assert gang['num_deadlocked'] == 0
    assert gang['deadlock_rate'] == 0.0
    assert gang['wasted_gpus_at_deadlock'] == 0


def test_gang_resolves_deadlock_on_job_stream():
    """Default 50-job stream (2 nodes × 8 GPUs, 2 pods × 4 GPUs): sequential deadlocks, gang completes 100%."""
    seq = simulate_sequential_scheduling(
        num_jobs=50, pods_per_job=2, gpus_per_pod=4, seed=42,
        num_nodes=2, gpus_per_node=8,
    )
    gang = simulate_gang_scheduling(
        num_jobs=50, pods_per_job=2, gpus_per_pod=4, seed=42,
        num_nodes=2, gpus_per_node=8,
    )

    assert seq['deadlock_detected'] is True, "Naive sequential FIFO should deadlock under 50-job pressure"
    assert seq['num_deadlocked'] > 0
    assert seq['wasted_gpus_at_deadlock'] == 16  # 4 half-bound jobs holding 4 GPUs each = all 16 GPUs

    assert gang['num_completed'] == 50
    assert gang['num_deadlocked'] == 0
    assert gang['deadlock_rate'] == 0.0


def test_inspect_script_uses_authentic_k8s_labels():
    """inspect_k8s_gpu.sh must use real NFD/GPU-Operator labels and status.allocatable, not nvidia.com/gpu-count."""
    script_path = os.path.join(BASE_DIR, 'inspect_k8s_gpu.sh')
    with open(script_path, 'r') as f:
        content = f.read()

    assert 'nvidia.com/gpu-count' not in content, "Non-existent label nvidia.com/gpu-count must be removed"
    assert 'gpu\\.product' in content or 'nvidia.com/gpu.product' in content
    assert 'topology' in content and 'kubernetes.io/zone' in content
    assert 'status.allocatable' in content


if __name__ == '__main__':
    tests = [
        test_nvswitch_all_to_all_topology,
        test_pcie_tree_topology_aware_beats_first_fit,
        test_bin_pack_reduces_fragmentation_vs_spread,
        test_strict_fifo_vs_best_effort_fifo,
        test_reproducibility,
        test_gang_minimal_chapter5_deadlock,
        test_gang_resolves_deadlock_on_job_stream,
        test_inspect_script_uses_authentic_k8s_labels,
    ]
    passed = 0
    for fn in tests:
        try:
            fn()
            print(f"PASS  {fn.__name__}")
            passed += 1
        except AssertionError as e:
            print(f"FAIL  {fn.__name__}: {e}")
        except Exception as e:
            print(f"ERROR {fn.__name__}: {type(e).__name__}: {e}")

    print(f"\n{passed}/{len(tests)} tests passed")
    sys.exit(0 if passed == len(tests) else 1)
