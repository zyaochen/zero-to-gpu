#!/usr/bin/env python3
"""Simulate MiniMax-M4 MSA2 4 KiB SSD KV geometry, 2-layer lookahead, and Fast MegaEngine launch ledger."""

from dataclasses import dataclass


@dataclass(frozen=True)
class MSA2Config:
    layers: int = 68
    q_heads: int = 128
    kv_heads: int = 1
    d_k: int = 256
    d_rope: int = 64
    d_v: int = 192
    block_tokens: int = 16
    selected_blocks: int = 128
    fp8_bytes: int = 1
    nvme_page_bytes: int = 4096


def kv_bytes_per_token(cfg: MSA2Config) -> int:
    return cfg.layers * cfg.kv_heads * cfg.d_k * cfg.fp8_bytes


def block_bytes(cfg: MSA2Config) -> int:
    return cfg.block_tokens * cfg.kv_heads * cfg.d_k * cfg.fp8_bytes


def read_amplification(payload_bytes: int, page_bytes: int = 4096) -> float:
    pages = (payload_bytes + page_bytes - 1) // page_bytes
    return (pages * page_bytes) / payload_bytes


def q_outer_atomic_ratio(cfg: MSA2Config) -> float:
    return cfg.d_k / (cfg.d_k + cfg.d_v)


def lookahead_hiding_analysis(
    layer_compute_ms: float,
    lookahead_layers: int,
    ssd_wave_latency_ms: float,
) -> dict:
    window_ms = layer_compute_ms * lookahead_layers
    exposed_ms = max(0.0, ssd_wave_latency_ms - window_ms)
    return {
        "window_ms": window_ms,
        "ssd_wave_latency_ms": ssd_wave_latency_ms,
        "exposed_ms": exposed_ms,
        "fully_hidden": exposed_ms == 0.0,
    }


def megakernel_launch_savings(
    layers: int = 68,
    standard_kernels_per_layer: int = 14,
    mega_kernels_per_layer: int = 2,
    launch_overhead_us: float = 4.0,
    nccl_sync_us_per_layer: float = 12.0,
) -> dict:
    std_kernels = layers * standard_kernels_per_layer
    mega_kernels = layers * mega_kernels_per_layer
    std_w_host_ms = (std_kernels * launch_overhead_us + layers * nccl_sync_us_per_layer) / 1000.0
    mega_w_host_ms = (mega_kernels * (launch_overhead_us * 0.25)) / 1000.0
    return {
        "standard_kernels": std_kernels,
        "mega_kernels": mega_kernels,
        "rank0_mega_kernels": mega_kernels + 1,
        "std_w_host_ms": std_w_host_ms,
        "mega_w_host_ms": mega_w_host_ms,
        "saved_ms": std_w_host_ms - mega_w_host_ms,
    }


def main() -> None:
    cfg = MSA2Config()
    tok_b = kv_bytes_per_token(cfg)
    blk_b = block_bytes(cfg)
    ctx_1m = 1024 * 1024
    total_blocks_1m = ctx_1m // cfg.block_tokens
    per_layer_read_kib = (cfg.selected_blocks * blk_b) / 1024
    all_layers_read_mib = (cfg.layers * cfg.selected_blocks * blk_b) / (1024 * 1024)

    print("=== MSA2 + MFlashKV Storage Ledger ===")
    print(f"KV per token (FP8, 68L) : {tok_b} B ({tok_b / 1024:.1f} KiB/tok)")
    print(f"16-token block size     : {blk_b} B ({blk_b // 1024} KiB) -> NVMe RA = {read_amplification(blk_b):.2f}x")
    print(f"Unaligned 10-tok block  : {10 * cfg.d_k} B -> NVMe RA = {read_amplification(10 * cfg.d_k):.2f}x")
    print(f"1M context block count  : {total_blocks_1m} (fits 16-bit ID: {total_blocks_1m <= 65536})")
    print(f"Selected KV per step    : {cfg.selected_blocks * cfg.block_tokens} tokens, {per_layer_read_kib:.0f} KiB/layer, {all_layers_read_mib:.1f} MiB/step")
    print(f"Q-outer backward atomic : {q_outer_atomic_ratio(cfg) * 100:.1f}% ({cfg.d_k}/{cfg.d_k + cfg.d_v})")

    print("\n=== 2-Layer Lookahead SSD Hiding (layer_compute=0.18 ms) ===")
    for lat in (0.15, 0.30, 0.45):
        res = lookahead_hiding_analysis(0.18, 2, lat)
        print(f"SSD wave {lat:.2f} ms -> window {res['window_ms']:.2f} ms, exposed {res['exposed_ms']:.2f} ms, hidden={res['fully_hidden']}")

    print("\n=== Fast MegaEngine Launch Ledger (68 layers, TP8) ===")
    mk = megakernel_launch_savings()
    print(f"Standard : {mk['standard_kernels']} kernels, W_host+sync = {mk['std_w_host_ms']:.2f} ms")
    print(f"Mega     : {mk['mega_kernels']} kernels (Rank0={mk['rank0_mega_kernels']}), W_host = {mk['mega_w_host_ms']:.2f} ms, saved = {mk['saved_ms']:.2f} ms/step")


if __name__ == "__main__":
    main()
