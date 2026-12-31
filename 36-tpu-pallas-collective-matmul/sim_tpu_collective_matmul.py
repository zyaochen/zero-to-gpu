#!/usr/bin/env python3
"""GPU-36 simulator: TPU v5p hardware & ICI/NVLink bandwidth unification,
Ring All-Gather & Reduce-Scatter byte ledger + bit-exact functional simulation,
TP MLP Collective Matmul pipeline overlap, and multi-layer shard cascading.

Pure Python 3.10+ stdlib; runs on CPU.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass


@dataclass(frozen=True)
class InterconnectSpec:
    name: str
    per_link_unidir_gbs: float
    links_per_chip: int
    agg_bidir_gbs: float
    scale_up_chips: int
    topology: str
    onchip_sram_mib: float


INTERCONNECTS: tuple[InterconnectSpec, ...] = (
    InterconnectSpec("TPU v5p ICI", 92.0, 6, 1200.0, 8960, "3D Torus (±X±Y±Z)", 128.0),
    InterconnectSpec("H100 NVLink 4", 25.0, 18, 900.0, 8, "NVSwitch All-to-All", 30.1),
    InterconnectSpec("Blackwell NVLink 5", 50.0, 18, 1800.0, 72, "NVLink Switch NVL72", 33.8),
)


# ---------------- Reduce-Scatter Byte Ledger ----------------

def reduce_scatter_bytes_compare(n_devices: int, tensor_bytes: int) -> list[dict]:
    """Compare total network traffic across 4 reduce-scatter algorithms for N devices."""
    s = float(tensor_bytes)
    n = n_devices
    return [
        {
            "algorithm": "全张量广播 (Naive Broadcast)",
            "per_node_send_S": (n - 1),
            "total_send_S": n * (n - 1),
            "per_node_bytes": (n - 1) * s,
            "total_bytes": n * (n - 1) * s,
            "note": "发送会被丢弃的非本地切片",
        },
        {
            "algorithm": "中心 Root 规约",
            "per_node_send_S": (n - 1) / 1.0,  # worst node / root bottleneck
            "total_send_S": (n - 1) + (n - 1) / n,
            "per_node_bytes": (n - 1) * s,
            "total_bytes": ((n - 1) + (n - 1) / n) * s,
            "note": "Root 汇聚 (N-1)S 后回发 (N-1)S/N，负载不均",
        },
        {
            "algorithm": "直发 Owner (Direct All-to-All)",
            "per_node_send_S": (n - 1) / n,
            "total_send_S": (n - 1),
            "per_node_bytes": ((n - 1) / n) * s,
            "total_bytes": (n - 1) * s,
            "note": "字节最优但在 Torus 上多跳争用",
        },
        {
            "algorithm": "Ring Reduce-Scatter",
            "per_node_send_S": (n - 1) / n,
            "total_send_S": (n - 1),
            "per_node_bytes": ((n - 1) / n) * s,
            "total_bytes": (n - 1) * s,
            "note": "仅邻接单跳、带宽均衡、天然可与 GEMM 流水",
        },
    ]


# ---------------- Bit-Exact Ring Collective Simulation ----------------

def ring_all_gather(shards: list[list[float]]) -> list[list[list[float]]]:
    """Simulate N-1 step Ring All-Gather across N devices (each holds 1 shard)."""
    n = len(shards)
    out = [[None] * n for _ in range(n)]
    for d in range(n):
        out[d][d] = list(shards[d])

    for step in range(n - 1):
        # All devices start RDMA concurrently before waiting
        in_flight = {}
        for d in range(n):
            nxt = (d + 1) % n
            send_idx = (d + n - step) % n
            in_flight[nxt] = (send_idx, list(out[d][send_idx]))
        # Wait recv & commit
        for d in range(n):
            recv_idx, payload = in_flight[d]
            out[d][recv_idx] = payload
    return out


def ring_reduce_scatter(partials: list[list[list[float]]]) -> list[list[float]]:
    """Simulate N-1 step Ring Reduce-Scatter with separate carry_buf and recv_buf."""
    n = len(partials)
    shard_len = len(partials[0][0])
    carry = [list(partials[d][(d + n - 1) % n]) for d in range(n)]
    out = [[0.0] * shard_len for _ in range(n)]

    for step in range(n - 1):
        in_flight = {}
        for d in range(n):
            nxt = (d + 1) % n
            in_flight[nxt] = list(carry[d])
        # Receive into separate recv_buf, then reduce with local partial
        next_carry = [[0.0] * shard_len for _ in range(n)]
        for d in range(n):
            recv_buf = in_flight[d]
            recv_idx = (d + n - step - 2) % n
            local_chunk = partials[d][recv_idx]
            reduced = [recv_buf[i] + local_chunk[i] for i in range(shard_len)]
            if step == n - 2:
                out[d] = reduced
            else:
                next_carry[d] = reduced
        carry = next_carry
    return out


# ---------------- TP MLP Collective Matmul Overlap ----------------

def tp_mlp_collective_timing(
    batch_tokens: int = 256,
    hidden_dim: int = 1024,
    ffn_dim: int = 4096,
    n_devices: int = 4,
    core_tflops: float = 230.0,
    ici_link_gbs: float = 92.0,
    elem_bytes: int = 2,
    ring_hop_overhead_us: float = 0.0,
) -> dict:
    """Compute single-layer TP MLP compute vs ICI communication lower bounds.

    Each core computes X[B, H] @ W1^i[H, F] (and local1 @ W2^i[F, H]) while
    communicating N-1 ring chunks of shape [B, H/N].
    """
    flops_one_gemm = 2.0 * batch_tokens * hidden_dim * ffn_dim
    t_comp_us = (flops_one_gemm / (core_tflops * 1e12)) * 1e6

    shard_bytes = batch_tokens * (hidden_dim // n_devices) * elem_bytes
    ring_steps = n_devices - 1
    ring_bytes = ring_steps * shard_bytes
    t_comm_step_us = (shard_bytes / (ici_link_gbs * 1e9)) * 1e6 + ring_hop_overhead_us
    t_comm_us = ring_steps * t_comm_step_us

    # Two GEMMs (W1, W2): All-Gather-Matmul + Matmul-Reduce-Scatter
    t_serial_one_us = t_comp_us + t_comm_us
    # Overlapped pipeline: first chunk compute + max(remaining compute, comm)
    t_comp_step_us = t_comp_us / n_devices
    t_overlap_one_us = t_comp_step_us + ring_steps * max(t_comp_step_us, t_comm_step_us)
    comm_hidden_pct = (
        100.0 * (t_serial_one_us - t_overlap_one_us) / t_comm_us if t_comm_us > 0 else 100.0
    )

    return {
        "batch_tokens": batch_tokens,
        "hidden_dim": hidden_dim,
        "ffn_dim": ffn_dim,
        "n_devices": n_devices,
        "shard_kib": shard_bytes / 1024.0,
        "ring_kib": ring_bytes / 1024.0,
        "t_comp_us": t_comp_us,
        "t_comm_us": t_comm_us,
        "t_comm_step_us": t_comm_step_us,
        "t_comp_step_us": t_comp_step_us,
        "t_serial_one_us": t_serial_one_us,
        "t_overlap_one_us": t_overlap_one_us,
        "comm_hidden_pct": comm_hidden_pct,
        "compute_comm_ratio": t_comp_us / t_comm_us if t_comm_us > 0 else float("inf"),
    }


def cascade_layers_comparison(
    num_layers: int = 8,
    batch_tokens: int = 256,
    hidden_dim: int = 1024,
    ffn_dim: int = 4096,
    n_devices: int = 4,
    core_tflops: float = 230.0,
    ici_link_gbs: float = 92.0,
) -> dict:
    """Compare per-layer standalone All-Gather baseline vs shard-cascaded Collective Matmul."""
    t = tp_mlp_collective_timing(
        batch_tokens, hidden_dim, ffn_dim, n_devices, core_tflops, ici_link_gbs
    )
    # Baseline: each layer does W1 (no AG if input full) + W2 + RS + exposed standalone AG
    # Even if RS overlaps W2, the trailing standalone AG is fully exposed between layers.
    t_baseline_serial_us = num_layers * (2.0 * t["t_comp_us"] + 2.0 * t["t_comm_us"])
    t_partial_overlap_us = num_layers * (t["t_comp_us"] + t["t_overlap_one_us"] + t["t_comm_us"])
    # Shard-cascaded: every layer does AG-Matmul + Matmul-RS (both overlapped); optional final AG once
    t_cascaded_us = num_layers * (2.0 * t["t_overlap_one_us"]) + t["t_comm_us"]
    t_compute_floor_us = num_layers * (2.0 * t["t_comp_us"])
    return {
        "num_layers": num_layers,
        "compute_floor_us": t_compute_floor_us,
        "serial_us": t_baseline_serial_us,
        "exposed_ag_us": t_partial_overlap_us,
        "cascaded_us": t_cascaded_us,
        "speedup_vs_serial": t_baseline_serial_us / t_cascaded_us,
        "speedup_vs_exposed_ag": t_partial_overlap_us / t_cascaded_us,
        "efficiency_vs_floor_pct": 100.0 * t_compute_floor_us / t_cascaded_us,
    }


def _matvec(mat: list[list[float]], vec: list[float]) -> list[float]:
    return [sum(row[j] * vec[j] for j in range(len(vec))) for row in mat]


def verify_collective_matmul_equivalence() -> float:
    """Numerically verify chunk-major All-Gather-Matmul + Matmul-Reduce-Scatter vs reference."""
    # N=4 devices, hidden=8 (shard=2), ffn=4
    n = 4
    x_full = [0.5, -1.0, 2.0, 0.25, -0.75, 1.5, 0.1, -0.4]
    w1_shards = [
        [[((d + 1) * (r + 1) - 0.3 * c) * 0.1 for c in range(8)] for r in range(4)]
        for d in range(n)
    ]
    w2_shards = [
        [[((d + 2) * (c + 1) + 0.2 * r) * 0.1 for c in range(4)] for r in range(8)]
        for d in range(n)
    ]

    # Reference: sum over devices of (x @ W1^d^T) @ W2^d^T
    ref_out = [0.0] * 8
    for d in range(n):
        h = _matvec(w1_shards[d], x_full)
        y = _matvec(w2_shards[d], h)
        ref_out = [ref_out[i] + y[i] for i in range(8)]

    # Collective path: start from sharded x, ring All-Gather-Matmul -> local h -> ring Matmul-Reduce-Scatter
    x_shards = [x_full[d * 2 : (d + 1) * 2] for d in range(n)]
    gathered = ring_all_gather(x_shards)
    partials = []
    for d in range(n):
        h_d = [0.0] * 4
        for c_idx in range(n):
            x_chunk = gathered[d][c_idx]
            w1_chunk = [row[c_idx * 2 : (c_idx + 1) * 2] for row in w1_shards[d]]
            contrib = _matvec(w1_chunk, x_chunk)
            h_d = [h_d[i] + contrib[i] for i in range(4)]
        # Compute W2 chunk partials for each destination owner c_idx
        p_d = []
        for c_idx in range(n):
            w2_chunk = w2_shards[d][c_idx * 2 : (c_idx + 1) * 2]
            p_d.append(_matvec(w2_chunk, h_d))
        partials.append(p_d)

    rs_shards = ring_reduce_scatter(partials)
    got_out = [v for shard in rs_shards for v in shard]
    return max(abs(a - b) for a, b in zip(ref_out, got_out))


def print_report(scenario: str) -> None:
    if scenario in ("all", "hw"):
        print("=== TPU v5p ICI vs NVIDIA NVLink Unified Bandwidth Ledger ===")
        print(f"{'Platform':<20} {'LinkUni(GB/s)':>13} {'AggBidir(GB/s)':>14} {'Domain':>7} {'SRAM(MiB)':>10}  Topology")
        for spec in INTERCONNECTS:
            print(
                f"{spec.name:<20} {spec.per_link_unidir_gbs:>13.1f} {spec.agg_bidir_gbs:>14.1f} "
                f"{spec.scale_up_chips:>7} {spec.onchip_sram_mib:>10.1f}  {spec.topology}"
            )
        print()

    if scenario in ("all", "ring"):
        print("=== Reduce-Scatter Network Traffic Comparison (N=4, Full Tensor = S) ===")
        for row in reduce_scatter_bytes_compare(4, 512 * 1024):
            print(
                f"  {row['algorithm']:<30} per_node={row['per_node_send_S']:.2f}S  "
                f"total={row['total_send_S']:.2f}S  ({row['note']})"
            )
        max_err = verify_collective_matmul_equivalence()
        print(f"Bit-exact Collective Matmul (AG-Matmul + Matmul-RS) max abs err: {max_err:.3e}")
        print()

    if scenario in ("all", "overlap"):
        print("=== TP MLP Collective Matmul Overlap (H=1024, F=4096, N=4, 230 TF/core, ICI 92 GB/s) ===")
        print(f"{'B':>5} {'ShardKiB':>9} {'Tcomp(us)':>10} {'Tcomm(us)':>10} {'Serial':>9} {'Overlap':>9} {'Ratio':>7} {'Hidden%':>8}")
        for b in (64, 128, 256, 512):
            r = tp_mlp_collective_timing(batch_tokens=b)
            print(
                f"{b:>5} {r['shard_kib']:>9.1f} {r['t_comp_us']:>10.2f} {r['t_comm_us']:>10.2f} "
                f"{r['t_serial_one_us']:>9.2f} {r['t_overlap_one_us']:>9.2f} "
                f"{r['compute_comm_ratio']:>6.2f}x {r['comm_hidden_pct']:>7.1f}%"
            )
        print()

    if scenario in ("all", "cascade"):
        print("=== Multi-Layer Shard Cascade (Eliminating Inter-Layer All-Gather, B=256) ===")
        for layers in (4, 8, 32):
            c = cascade_layers_comparison(num_layers=layers)
            print(
                f"  L={layers:<2}: compute_floor={c['compute_floor_us']:>6.1f} us | "
                f"serial={c['serial_us']:>6.1f} us | exposed_AG={c['exposed_ag_us']:>6.1f} us | "
                f"cascaded={c['cascaded_us']:>6.1f} us "
                f"(vs serial {c['speedup_vs_serial']:.2f}x, eff={c['efficiency_vs_floor_pct']:.1f}%)"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="GPU-36 TPU Pallas & Collective Matmul simulator")
    parser.add_argument(
        "--scenario",
        choices=("all", "hw", "ring", "overlap", "cascade"),
        default="all",
        help="scenario to print",
    )
    args = parser.parse_args()
    print_report(args.scenario)


if __name__ == "__main__":
    main()
