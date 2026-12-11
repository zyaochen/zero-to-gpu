#!/usr/bin/env python3
"""Simulate TDP power-wall frequency spillover (P_dyn ~ f^kappa) and ABBA interleaved benchmarking."""

from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class KernelStage:
    name: str
    base_time_ms: float
    power_ratio_at_f1: float  # >1.0 exceeds TDP at nominal freq f=1.0


def effective_freq(power_ratio: float, kappa: float = 2.5) -> float:
    """Solve P_dyn(f) = power_ratio * f^kappa <= 1.0 for steady-state frequency."""
    if power_ratio <= 1.0:
        return 1.0
    return (1.0 / power_ratio) ** (1.0 / kappa)


def energy_per_op_ratio(freq: float, kappa: float = 2.5) -> float:
    """E_op ~ f^(kappa - 1) relative to nominal f=1.0."""
    return freq ** (kappa - 1.0)


def simulate_layer_power_spillover(
    stages: Sequence[KernelStage],
    kappa: float = 2.5,
    freq_carryover: float = 0.65,
) -> dict:
    """Model shared DVFS state where an upstream power-hungry kernel depresses downstream frequency."""
    current_f = 1.0
    total_ms = 0.0
    breakdown = []
    for st in stages:
        target_f = effective_freq(st.power_ratio_at_f1, kappa=kappa)
        run_f = min(target_f, freq_carryover * current_f + (1.0 - freq_carryover) * target_f)
        if st.power_ratio_at_f1 <= 1.0:
            run_f = freq_carryover * current_f + (1.0 - freq_carryover) * 1.0
        elapsed = st.base_time_ms / run_f
        total_ms += elapsed
        breakdown.append((st.name, run_f, elapsed))
        current_f = run_f
    return {"total_ms": total_ms, "breakdown": breakdown}


def abba_delta_ms(
    samples_a1: Sequence[float],
    samples_b1: Sequence[float],
    samples_b2: Sequence[float],
    samples_a2: Sequence[float],
) -> float:
    """Compute linear-drift-cancelled latency delta (mean_A - mean_B) under ABBA ordering."""
    mean_a = (sum(samples_a1) + sum(samples_a2)) / (len(samples_a1) + len(samples_a2))
    mean_b = (sum(samples_b1) + sum(samples_b2)) / (len(samples_b1) + len(samples_b2))
    return mean_a - mean_b


def abba_delta_percent(
    samples_a1: Sequence[float],
    samples_b1: Sequence[float],
    samples_b2: Sequence[float],
    samples_a2: Sequence[float],
) -> float:
    """Compute drift-cancelled percentage speedup of B over A using an ABBA protocol."""
    mean_a = (sum(samples_a1) + sum(samples_a2)) / (len(samples_a1) + len(samples_a2))
    return (abba_delta_ms(samples_a1, samples_b1, samples_b2, samples_a2) / mean_a) * 100.0


def main() -> None:
    baseline = [
        KernelStage("QKV/O Proj GEMM (high HBM traffic)", base_time_ms=1.00, power_ratio_at_f1=1.45),
        KernelStage("MSA2 Attention", base_time_ms=0.80, power_ratio_at_f1=0.85),
        KernelStage("MoE FFN", base_time_ms=1.10, power_ratio_at_f1=0.92),
    ]
    energy_tuned = [
        KernelStage("QKV/O Proj GEMM (energy-centric)", base_time_ms=0.97, power_ratio_at_f1=1.12),
        KernelStage("MSA2 Attention", base_time_ms=0.80, power_ratio_at_f1=0.85),
        KernelStage("MoE FFN", base_time_ms=1.10, power_ratio_at_f1=0.92),
    ]
    throttled = [
        KernelStage("QKV/O Proj GEMM (explicit throttle)", base_time_ms=1.80, power_ratio_at_f1=0.85),
        KernelStage("MSA2 Attention", base_time_ms=0.80, power_ratio_at_f1=0.85),
        KernelStage("MoE FFN", base_time_ms=1.10, power_ratio_at_f1=0.92),
    ]

    r_base = simulate_layer_power_spillover(baseline)
    r_tuned = simulate_layer_power_spillover(energy_tuned)
    r_throt = simulate_layer_power_spillover(throttled)

    total_gain_ms = r_base["total_ms"] - r_tuned["total_ms"]
    downstream_gain_ms = (
        (r_base["breakdown"][1][2] + r_base["breakdown"][2][2])
        - (r_tuned["breakdown"][1][2] + r_tuned["breakdown"][2][2])
    )
    print("=== Power-Wall Frequency Spillover Simulation (kappa=2.5) ===")
    print(f"Baseline (high-power GEMM) : {r_base['total_ms']:.3f} ms")
    print(f"Energy-centric tuned       : {r_tuned['total_ms']:.3f} ms (saved {total_gain_ms / r_base['total_ms'] * 100:.1f}%)")
    print(f"  of which downstream freq : {downstream_gain_ms / total_gain_ms * 100:.1f}% of total latency gain")
    print(f"Explicit throttling        : {r_throt['total_ms']:.3f} ms ({(r_throt['total_ms'] / r_base['total_ms'] - 1) * 100:+.1f}% regression)")

    drift_a1 = [10.00, 10.05]
    drift_b1 = [9.50, 9.55]
    drift_b2 = [9.60, 9.65]
    drift_a2 = [10.30, 10.35]
    delta_ms = abba_delta_ms(drift_a1, drift_b1, drift_b2, drift_a2)
    print(f"\nABBA drift-cancelled gain  : {delta_ms:.3f} ms ({abba_delta_percent(drift_a1, drift_b1, drift_b2, drift_a2):.2f}%)")


if __name__ == "__main__":
    main()
