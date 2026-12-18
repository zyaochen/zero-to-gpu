#!/usr/bin/env python3
"""Simulate Tensor Core generational scaling (Volta->Turing->Ampere->Hopper): three ledgers and FlashAttention-2/3 ablation.

Corresponds to GPU-33 (Three Generations of Tensor Cores: Why Every Generation Rewrites Kernels).
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
from specs import get as get_gpu  # noqa: E402


@dataclass(frozen=True)
class TCGeneration:
    key: str
    name: str
    sm_target: str
    sms: int
    tc_per_sm: int
    fma_per_tc_clk_fp16: int
    boost_ghz: float       # published or inferred boost clock
    dense_fp16_tflops: float
    hbm_tbs: float
    mma_isa: str
    mma_shape: tuple[int, int, int]  # (m, n, k)
    gmem_to_smem: str
    smem_to_reg: str
    forward_compat: bool


# Published architecture whitepaper / datasheet numbers (GPU-33 Ch.1-5 & Ch.9)
GENERATIONS = (
    TCGeneration(
        "v100", "Tesla V100 SXM2", "sm_70", 80, 8, 64, 1.530, 125.0, 0.900,
        "wmma m16n16k16", (16, 16, 16), "LDG->reg->STS", "wmma.load", True,
    ),
    TCGeneration(
        "t4", "Tesla T4", "sm_75", 40, 8, 64, 1.587, 65.0, 0.320,
        "mma.sync m16n8k8", (16, 8, 8), "LDG->reg->STS", "ldmatrix", True,
    ),
    TCGeneration(
        "a100-40g", "A100 40GB SXM", "sm_80", 108, 4, 256, 1.410, 312.0, 1.555,
        "mma.sync m16n8k16", (16, 8, 16), "cp.async", "ldmatrix", True,
    ),
    TCGeneration(
        "h100-sxm", "H100 SXM5", "sm_90a", 132, 4, 512, 1.830, 989.5, 3.350,
        "wgmma m64n256k16", (64, 256, 16), "TMA bulk", "wgmma direct SMEM", False,
    ),
)


def fma_per_sm_clk(gen: TCGeneration) -> int:
    """FP16 FMAs per SM per clock cycle."""
    return gen.tc_per_sm * gen.fma_per_tc_clk_fp16


def verified_peak_tflops(gen: TCGeneration) -> float:
    """Verify dense peak TFLOPS = SMs * fma_per_sm_clk * 2(FLOP/FMA) * clock_GHz / 1000."""
    return gen.sms * fma_per_sm_clk(gen) * 2.0 * gen.boost_ghz / 1000.0


def inferred_clock_ghz(sms: int, fma_sm_clk: int, dense_fp16_tflops: float) -> float:
    """Invert peak formula to infer effective Tensor Core clock (GHz)."""
    return (dense_fp16_tflops * 1000.0) / (sms * fma_sm_clk * 2.0)


def ridge_flop_per_byte(gen: TCGeneration) -> float:
    """Ledger 1: FP16 dense ridge point (FLOP/B) = peak_TFLOPS / HBM_TB/s."""
    return gen.dense_fp16_tflops / gen.hbm_tbs


def issue_interval_cycles(fma_sm_clk: int, m: int, n: int, k: int) -> float:
    """Ledger 2: cycles between MMA issues per SM to saturate Tensor Cores = (m * n * k) / fma_sm_clk."""
    return (m * n * k) / float(fma_sm_clk)


def smem_bytes_per_sm_clk(
    fma_sm_clk: int,
    tile_m: int = 64,
    tile_n: int = 64,
    elem_bytes: int = 2,
) -> float:
    """Ledger 3: required SMEM read bytes per SM per clock for an (M x N) FP16 tile.

    Per K-step of size bk: FMAs = M * N * bk, SMEM bytes = (M + N) * bk * elem_bytes.
    Reuse = FMAs / byte = (M * N) / ((M + N) * elem_bytes).
    Required SMEM bytes/clk = fma_sm_clk / reuse.
    """
    fmas_per_byte = (tile_m * tile_n) / float((tile_m + tile_n) * elem_bytes)
    return fma_sm_clk / fmas_per_byte


def fa3_ablation_summary(h100_peak_tflops: float = 989.0, sfu_tflops: float = 3.9) -> dict:
    """FlashAttention-2 vs FlashAttention-3 ablation ledger on H100 SXM5 (Shah et al., 2024)."""
    variants = [
        ("FA2 (Ampere sync on H100)", None, 0.35 * h100_peak_tflops),
        ("FA3 pipeline only (no warp-spec)", 4.105, 570.0),
        ("FA3 warp-spec only (no pipeline)", 4.021, 582.0),
        ("FA3 warp-spec + pipeline (B4 S8448)", 3.538, 661.0),
        ("FA3 FP16 peak (best shape)", None, 740.0),
    ]
    rows = []
    for label, ms, tflops in variants:
        rows.append(
            {
                "label": label,
                "time_ms": ms,
                "tflops": tflops,
                "util_pct": (tflops / h100_peak_tflops) * 100.0,
            }
        )
    return {
        "tc_to_sfu_ratio": h100_peak_tflops / sfu_tflops,
        "ablation_tflops_gain_pct": ((661.0 - 570.0) / 570.0) * 100.0,
        "ablation_time_drop_pct": ((4.105 - 3.538) / 4.105) * 100.0,
        "rows": rows,
    }


def overlap_pipeline_ms(t_gemm: float, t_mem: float, t_sfu: float) -> dict:
    """Analytical overlap model comparing Ampere serial vs partial vs Hopper warp-spec + ping-pong."""
    serial = t_gemm + t_mem + t_sfu
    mem_only = max(t_gemm, t_mem) + t_sfu
    sfu_only = max(t_gemm, t_sfu) + t_mem
    full_overlap = max(t_gemm, t_mem, t_sfu)
    return {
        "serial_ms": serial,
        "mem_overlap_only_ms": mem_only,
        "sfu_overlap_only_ms": sfu_only,
        "full_overlap_ms": full_overlap,
        "max_speedup": serial / full_overlap,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="GPU-33 Tensor Core Generations Simulator")
    parser.add_argument("--tile-m", type=int, default=64, help="Tile M dimension for SMEM bandwidth ledger")
    parser.add_argument("--tile-n", type=int, default=64, help="Tile N dimension for SMEM bandwidth ledger")
    args = parser.parse_args()

    print("=== 1. Four-Generation Tensor Core Table (Volta -> Turing -> Ampere -> Hopper) ===")
    print(f"{'GPU':16} {'ISA':>6} {'SM':>4} {'FMA/SM':>7} {'Peak(TF)':>9} {'Calc(TF)':>9} {'BW(TB/s)':>8} {'Ridge':>6}")
    for g in GENERATIONS:
        fma = fma_per_sm_clk(g)
        calc = verified_peak_tflops(g)
        r = ridge_flop_per_byte(g)
        print(
            f"{g.name:16} {g.sm_target:>6} {g.sms:4d} {fma:7d} "
            f"{g.dense_fp16_tflops:9.1f} {calc:9.1f} {g.hbm_tbs:8.3f} {r:6.1f}"
        )
    v100, a100, h100 = GENERATIONS[0], GENERATIONS[2], GENERATIONS[3]
    h100_common = get_gpu("h100-sxm")
    print(
        f"V100 -> H100: peak {h100.dense_fp16_tflops / v100.dense_fp16_tflops:.2f}x, "
        f"BW {h100.hbm_tbs / v100.hbm_tbs:.2f}x, ridge {ridge_flop_per_byte(h100) / ridge_flop_per_byte(v100):.2f}x "
        f"(common/specs H100 BF16={h100_common.bf16_tflops:g} TF)"
    )

    print("\n=== 2. Ledger 2: MMA Issue Interval (Cycles per SM) ===")
    cadence_cases = (
        ("V100  wmma m16n16k16", 512, 16, 16, 16),
        ("A100  mma.sync m16n8k16", 1024, 16, 8, 16),
        ("H100  mma.sync m16n8k16 (legacy)", 2048, 16, 8, 16),
        ("H100  wgmma m64n256k16 (native)", 2048, 64, 256, 16),
    )
    for label, fma, m, n, k in cadence_cases:
        cyc = issue_interval_cycles(fma, m, n, k)
        print(f"  {label:34s}: {m * n * k:6d} FMA/inst -> 1 issue every {cyc:5.1f} cycles/SM")

    print(f"\n=== 3. Ledger 3: SMEM Operand Read Pressure (tile {args.tile_m}x{args.tile_n}, FP16) ===")
    for g in (v100, a100, h100):
        b_clk = smem_bytes_per_sm_clk(fma_per_sm_clk(g), args.tile_m, args.tile_n)
        print(f"  {g.name:16s} ({fma_per_sm_clk(g):4d} FMA/SM/clk) -> {b_clk:6.1f} B/clk from SMEM")
    print("  Tile sweep on H100 (2048 FMA/SM/clk):")
    for tm, tn in ((32, 32), (64, 64), (64, 128), (64, 256), (128, 256)):
        print(f"    tile {tm:3d}x{tn:<3d} -> {smem_bytes_per_sm_clk(2048, tm, tn):6.1f} B/clk")

    print("\n=== 4. Five-Step Case: FlashAttention-2 vs FlashAttention-3 on H100 ===")
    fa = fa3_ablation_summary()
    print(f"H100 Tensor Core (989 TF) vs SFU exp (3.9 TF) = {fa['tc_to_sfu_ratio']:.1f}x")
    for row in fa["rows"]:
        t_str = f"{row['time_ms']:.3f} ms" if row["time_ms"] is not None else "     N/A"
        print(f"  {row['label']:36s}: {t_str:>9}, {row['tflops']:5.1f} TFLOPS ({row['util_pct']:4.1f}%)")
    print(
        f"Combined ablation gain vs pipeline-only: +{fa['ablation_tflops_gain_pct']:.1f}% TFLOPS "
        f"(-{fa['ablation_time_drop_pct']:.1f}% time)"
    )


if __name__ == "__main__":
    main()
