#!/usr/bin/env python3
"""Simulate GB200/GB300 NVL72 rack topology, C2C ratios, TP all-reduce vs weight-read crossover, EP fit, and fault MTBF.

Corresponds to GPU-27 (NVL72 and Grace-Blackwell Superchip: Breaking Past TP=8).
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
from specs import get as get_gpu  # noqa: E402


@dataclass(frozen=True)
class NVL72Rack:
    compute_trays: int = 18
    cpus_per_tray: int = 2
    gpus_per_tray: int = 4
    switch_trays: int = 9
    ports_per_switch_tray: int = 144
    links_per_gpu: int = 18
    bw_per_link_gbs_bidir: float = 100.0
    hbm_per_gpu_gb: float = 186.0
    lpddr5x_per_cpu_gb: float = 480.0
    c2c_bidir_gbs: float = 900.0
    grace_lpddr5x_bw_gbs: float = 512.0


def verify_rack_topology(rack: NVL72Rack = NVL72Rack()) -> dict:
    """Verify compute/switch port conservation and memory/bandwidth ratios."""
    total_gpus = rack.compute_trays * rack.gpus_per_tray
    total_cpus = rack.compute_trays * rack.cpus_per_tray
    switch_ports = rack.switch_trays * rack.ports_per_switch_tray
    gpu_links = total_gpus * rack.links_per_gpu
    per_gpu_nvlink_bidir_gbs = rack.links_per_gpu * rack.bw_per_link_gbs_bidir
    per_gpu_nvlink_unidir_gbs = per_gpu_nvlink_bidir_gbs / 2.0
    rack_nvlink_tbs = (total_gpus * per_gpu_nvlink_bidir_gbs) / 1000.0
    tray_fast_mem_gb = rack.gpus_per_tray * rack.hbm_per_gpu_gb + rack.cpus_per_tray * rack.lpddr5x_per_cpu_gb
    rack_hbm_tb = (total_gpus * rack.hbm_per_gpu_gb) / 1000.0
    rack_lpddr_tb = (total_cpus * rack.lpddr5x_per_cpu_gb) / 1000.0

    gb200 = get_gpu("gb200")
    h100 = get_gpu("h100-sxm")
    return {
        "total_gpus": total_gpus,
        "total_cpus": total_cpus,
        "switch_ports": switch_ports,
        "gpu_links": gpu_links,
        "ports_match": switch_ports == gpu_links,
        "per_gpu_nvlink_bidir_gbs": per_gpu_nvlink_bidir_gbs,
        "per_gpu_nvlink_unidir_gbs": per_gpu_nvlink_unidir_gbs,
        "rack_nvlink_tbs": rack_nvlink_tbs,
        "tray_fast_mem_gb": tray_fast_mem_gb,
        "rack_hbm_tb": rack_hbm_tb,
        "rack_lpddr_tb": rack_lpddr_tb,
        "c2c_vs_pcie5": rack.c2c_bidir_gbs / h100.pcie_gbs,
        "superchip_hbm_vs_lpddr5x": (2.0 * gb200.hbm_tbs * 1000.0) / rack.grace_lpddr5x_bw_gbs,
        "gb200_vs_h100_bf16": gb200.bf16_tflops / h100.bf16_tflops,
        "gb200_vs_h100_hbm": gb200.hbm_tbs / h100.hbm_tbs,
        "h100_ridge": h100.ridge("bf16"),
        "gb200_ridge": gb200.ridge("bf16"),
    }


def tp_decode_step(
    tp: int,
    unidir_comm_gbs: float,
    hbm_tbs: float,
    hbm_gb_per_gpu: float,
    batch: int = 64,
    layers: int = 126,
    d_model: int = 16384,
    weight_gb: float = 810.0,
    dtype_bytes: int = 2,
    allreduce_launch_us: float = 0.0,
) -> dict:
    """Llama 3 405B TP decode step: ring all-reduce bandwidth (+ optional launch latency) vs weight-read time."""
    allreduces = layers * 2
    msg_bytes = batch * d_model * dtype_bytes
    ring_factor = 2.0 * (tp - 1) / tp
    comm_bytes_per_step = allreduces * ring_factor * msg_bytes
    t_comm_bw_ms = (comm_bytes_per_step / (unidir_comm_gbs * 1e9)) * 1000.0
    t_comm_lat_ms = (allreduces * allreduce_launch_us) / 1000.0
    t_comm_ms = t_comm_bw_ms + t_comm_lat_ms

    weight_per_gpu_gb = weight_gb / tp
    fits_hbm = weight_per_gpu_gb <= hbm_gb_per_gpu
    t_weight_ms = (weight_per_gpu_gb / (hbm_tbs * 1000.0)) * 1000.0
    step_ms = t_weight_ms + t_comm_ms
    tps_per_gpu = (batch / (step_ms / 1000.0)) / tp
    return {
        "tp": tp,
        "fits_hbm": fits_hbm,
        "weight_per_gpu_gb": weight_per_gpu_gb,
        "t_comm_bw_ms": t_comm_bw_ms,
        "t_comm_ms": t_comm_ms,
        "t_weight_ms": t_weight_ms,
        "comm_to_weight_ratio": t_comm_ms / t_weight_ms,
        "step_ms": step_ms,
        "tps_per_gpu": tps_per_gpu,
    }


def ep_all_to_all_ms(
    batch_per_gpu: int = 64,
    moe_layers: int = 58,
    hidden_size: int = 7168,
    top_k: int = 8,
    dispatch_bytes: int = 1,
    combine_bytes: int = 2,
    remote_frac: float = 1.0,
    unidir_bw_gbs: float = 900.0,
) -> float:
    """Estimate per-step MoE all-to-all bandwidth time (ms) on intra-NVL72 vs inter-rack NIC."""
    total_bytes = (
        moe_layers
        * batch_per_gpu
        * top_k
        * remote_frac
        * hidden_size
        * (dispatch_bytes + combine_bytes)
    )
    return (total_bytes / (unidir_bw_gbs * 1e9)) * 1000.0


def domain_mtbf_days(
    domain_gpus: int,
    unexpected_interrupts: int = 419,
    days: float = 54.0,
    cluster_gpus: int = 16384,
    gpu_fault_share: float = 0.587,
) -> dict:
    """Estimate mean days between interruptions for a fault domain of size domain_gpus using Llama 3 data."""
    rate_per_gpu_day = unexpected_interrupts / (days * cluster_gpus)
    all_mtbf = 1.0 / (domain_gpus * rate_per_gpu_day)
    gpu_only_mtbf = all_mtbf / gpu_fault_share
    return {
        "domain_gpus": domain_gpus,
        "rate_per_gpu_day": rate_per_gpu_day,
        "mtbf_all_days": all_mtbf,
        "mtbf_gpu_only_days": gpu_only_mtbf,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="GPU-27 NVL72 & Grace-Blackwell Simulator")
    parser.add_argument("--batch", type=int, default=64, help="Decode batch size for 405B TP sweep")
    parser.add_argument("--launch-us", type=float, default=0.0, help="Fixed launch latency per all-reduce (us)")
    args = parser.parse_args()

    topo = verify_rack_topology()
    print("=== 1. GB200 NVL72 Topology & Superchip Ratios ===")
    print(f"Rack layout      : {topo['total_cpus']} Grace CPUs + {topo['total_gpus']} Blackwell GPUs")
    print(f"Port check       : {topo['switch_ports']} switch ports == {topo['gpu_links']} GPU links (match={topo['ports_match']})")
    print(f"NVLink 5 BW      : {topo['per_gpu_nvlink_bidir_gbs']:.0f} GB/s bidir ({topo['per_gpu_nvlink_unidir_gbs']:.0f} GB/s unidir/GPU), rack {topo['rack_nvlink_tbs']:.1f} TB/s")
    print(f"Tray fast memory : {topo['tray_fast_mem_gb']:.0f} GB; Rack: {topo['rack_hbm_tb']:.2f} TB HBM + {topo['rack_lpddr_tb']:.2f} TB LPDDR5X")
    print(f"C2C vs PCIe Gen5 : {topo['c2c_vs_pcie5']:.2f}x; Superchip HBM vs LPDDR5X: {topo['superchip_hbm_vs_lpddr5x']:.2f}x")
    print(
        f"GB200 vs H100    : BF16 dense {topo['gb200_vs_h100_bf16']:.2f}x, HBM {topo['gb200_vs_h100_hbm']:.2f}x "
        f"(ridge {topo['h100_ridge']:.1f} -> {topo['gb200_ridge']:.1f} FLOP/B)"
    )

    h100 = get_gpu("h100-sxm")
    gb200 = get_gpu("gb200")
    print(f"\n=== 2. Llama-3-405B TP Decode Ledger (batch={args.batch}, launch={args.launch_us:.1f} us) ===")
    cases = [
        ("H100 TP8 (NVLink 450)", 8, 450.0, h100.hbm_tbs, h100.hbm_gb),
        ("H100 TP16 (NIC 50)", 16, 50.0, h100.hbm_tbs, h100.hbm_gb),
        ("NVL72 TP8 (NVLink 900)", 8, 900.0, gb200.hbm_tbs, gb200.hbm_gb),
        ("NVL72 TP16 (NVLink 900)", 16, 900.0, gb200.hbm_tbs, gb200.hbm_gb),
        ("NVL72 TP36 (NVLink 900)", 36, 900.0, gb200.hbm_tbs, gb200.hbm_gb),
        ("NVL72 TP72 (NVLink 900)", 72, 900.0, gb200.hbm_tbs, gb200.hbm_gb),
    ]
    print(f"{'Config':26} {'Fits':>5} {'Comm(ms)':>9} {'Wt(ms)':>8} {'Comm/Wt':>8} {'tps/GPU':>8}")
    for label, tp, bw, hbm_tbs, hbm_gb in cases:
        r = tp_decode_step(tp, bw, hbm_tbs, hbm_gb, batch=args.batch, allreduce_launch_us=args.launch_us)
        wt_str = f"{r['t_weight_ms']:8.2f}" if r["fits_hbm"] else "     OOM"
        rat_str = f"{r['comm_to_weight_ratio']:8.2f}" if r["fits_hbm"] else "     N/A"
        tps_str = f"{r['tps_per_gpu']:8.1f}" if r["fits_hbm"] else "     N/A"
        print(f"{label:26} {str(r['fits_hbm']):>5} {r['t_comm_ms']:9.2f} {wt_str} {rat_str} {tps_str}")

    print("\n=== 3. Deployment Fit & MoE All-to-All ===")
    print(f"DeepSeek-V3 prefill (32 GPU) : {32 / 72:.2f} racks (fits 1 NVL72)")
    print(f"DeepSeek-V3 decode (320 GPU) : {320 / 72:.2f} racks")
    print(f"Llama-3 training (16384 GPU) : {16384 / 72:.1f} racks")
    t_intra = ep_all_to_all_ms(unidir_bw_gbs=900.0)
    t_inter = ep_all_to_all_ms(unidir_bw_gbs=50.0)
    print(f"MoE all-to-all (64 tok/GPU)  : NVL72 intra-domain {t_intra:.2f} ms vs 50 GB/s NIC {t_inter:.2f} ms ({t_inter / t_intra:.0f}x)")

    print("\n=== 4. Fault Domain MTBF (Llama 3: 419 unexpected / 54d / 16384 GPUs) ===")
    print(f"{'Domain GPUs':>11} {'All-Cause MTBF (d)':>19} {'GPU-Only MTBF (d)':>18}")
    for d in (8, 16, 36, 72):
        f = domain_mtbf_days(d)
        print(f"{d:11d} {f['mtbf_all_days']:19.1f} {f['mtbf_gpu_only_days']:18.1f}")


if __name__ == "__main__":
    main()
