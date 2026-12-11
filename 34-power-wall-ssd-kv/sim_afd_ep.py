#!/usr/bin/env python3
"""Simulate Attention-FFN Disaggregation (AFD) FP4 SwiGLU roofline and EP8/EP16/EP32 crossover."""

from dataclasses import dataclass


@dataclass(frozen=True)
class MoEConfig:
    hidden_size: int = 7168
    intermediate_size: int = 5120
    routed_experts: int = 384
    top_k: int = 4
    fp4_effective_bytes: float = 0.5625  # 0.5 B payload + 1D block scale metadata
    act_bytes_per_token: float = 28672.0  # activation read/write per token (4 * h * 1B)


def ffn_arithmetic_intensity(cfg: MoEConfig, tokens_per_expert: float) -> float:
    """MiniMax-M4 Eq: I_FFN(n_e) = 6 * h * f * n_e / (3 * beta_4 * h * f + c * n_e)."""
    hf = cfg.hidden_size * cfg.intermediate_size
    flops = 6.0 * hf * tokens_per_expert
    bytes_moved = 3.0 * cfg.fp4_effective_bytes * hf + cfg.act_bytes_per_token * tokens_per_expert
    return flops / bytes_moved


def simulate_ep_point(
    cfg: MoEConfig,
    ep: int,
    tokens_per_gpu: int = 256,
    hbm_bw_gbs: float = 3200.0,
    fp4_tflops: float = 1200.0,
    interconnect_bw_gbs: float = 120.0,
    combine_bytes_per_token: int = 7168,  # INT8 combine: 1 B * h
) -> dict:
    """Model one AFD decode micro-batch at fixed per-GPU token budget across EP degrees."""
    experts_per_gpu = cfg.routed_experts // ep
    global_batch_tokens = tokens_per_gpu * ep
    tokens_per_expert = (global_batch_tokens * cfg.top_k) / cfg.routed_experts
    intensity = ffn_arithmetic_intensity(cfg, tokens_per_expert)

    weight_bytes_per_expert = 3.0 * cfg.fp4_effective_bytes * cfg.hidden_size * cfg.intermediate_size
    total_weight_gb = (experts_per_gpu * weight_bytes_per_expert) / 1e9
    total_flops_tflop = (experts_per_gpu * 6.0 * cfg.hidden_size * cfg.intermediate_size * tokens_per_expert) / 1e12

    t_weight_ms = (total_weight_gb / hbm_bw_gbs) * 1000.0
    t_compute_ms = (total_flops_tflop / fp4_tflops) * 1000.0

    # Combine traffic + all-to-all tail latency grow with EP fan-out across nodes
    remote_frac = (ep - 1) / ep
    combine_gb = (tokens_per_gpu * cfg.top_k * remote_frac * combine_bytes_per_token) / 1e9
    collective_lat_ms = 0.004 * ep + (0.28 if ep > 16 else 0.0)
    t_combine_ms = (combine_gb / interconnect_bw_gbs) * 1000.0 + collective_lat_ms

    step_ms = max(t_weight_ms, t_compute_ms) + t_combine_ms
    if t_combine_ms > max(t_weight_ms, t_compute_ms):
        bottleneck = "combine"
    elif t_weight_ms > t_compute_ms:
        bottleneck = "weight_bw"
    else:
        bottleneck = "compute"
    return {
        "ep": ep,
        "experts_per_gpu": experts_per_gpu,
        "tokens_per_expert": tokens_per_expert,
        "intensity": intensity,
        "weight_gb_per_gpu": total_weight_gb,
        "t_weight_ms": t_weight_ms,
        "t_compute_ms": t_compute_ms,
        "t_combine_ms": t_combine_ms,
        "step_ms": step_ms,
        "tps_per_gpu": tokens_per_gpu / (step_ms / 1000.0),
        "bottleneck": bottleneck,
    }


def main() -> None:
    cfg = MoEConfig()
    print("=== AFD FP4 SwiGLU Arithmetic Intensity vs n_e ===")
    for ne in (4, 16, 64, 256, 1024):
        print(f"n_e = {ne:4d} -> I_FFN = {ffn_arithmetic_intensity(cfg, ne):6.1f} FLOP/B")

    print("\n=== EP8 vs EP16 vs EP32 Crossover (256 tokens/GPU, INT8 combine) ===")
    print(f"{'EP':>4} {'Exp/GPU':>7} {'n_e':>6} {'W_GB':>6} {'t_W(ms)':>8} {'t_C(ms)':>8} {'t_Comm':>8} {'Step':>8} {'tps/GPU':>9} {'Bound'}")
    for ep in (8, 16, 32):
        r = simulate_ep_point(cfg, ep=ep, tokens_per_gpu=256)
        print(
            f"{r['ep']:4d} {r['experts_per_gpu']:7d} {r['tokens_per_expert']:6.1f} {r['weight_gb_per_gpu']:6.2f} "
            f"{r['t_weight_ms']:8.3f} {r['t_compute_ms']:8.3f} {r['t_combine_ms']:8.3f} "
            f"{r['step_ms']:8.3f} {r['tps_per_gpu']:9.1f} {r['bottleneck']}"
        )


if __name__ == "__main__":
    main()
