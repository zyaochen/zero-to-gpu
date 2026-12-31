#!/usr/bin/env python3
"""GPU-35 simulator: compiler layout modeling, 9-step Blackwell GEMM evolution,
Gluon BlockedLayout register/broadcast analysis, Grouped GEMM static dispatch,
and 3-level parallel prefix scan + RLE compression/decompression.

Pure Python 3.10+ stdlib; runs on CPU.
"""

from __future__ import annotations

import argparse
import bisect
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class GemmStep:
    step: int
    name: str
    tile_m: int
    tile_n: int
    tile_k: int
    cta_group: int
    consumers: int
    pipe_depth: int
    time_ms: float
    bottleneck: str


# B200 FP16 reference evolution (M=N=K=4096, locked clock, 148 SMs)
B200_GEMM_STEPS: tuple[GemmStep, ...] = (
    GemmStep(1, "单 Tile 同步基线", 128, 128, 64, 1, 1, 1, 70.000, "单 CTA 串行无并行"),
    GemmStep(2, "K-loop + mbarrier 相位翻转", 128, 128, 64, 1, 1, 1, 68.500, "仅 1 CTA，相位校验"),
    GemmStep(3, "2D 空间 Tiling (32x32)", 128, 128, 64, 1, 1, 1, 53.600, "标量同步搬运受限"),
    GemmStep(4, "TMA 异步块搬运 (tid=0)", 128, 128, 64, 1, 1, 1, 0.490, "搬运与 MMA 仍串行"),
    GemmStep(5, "多 Stage 软件流水 (depth=2)", 128, 128, 64, 1, 1, 2, 0.360, "同组线程抢发射槽"),
    GemmStep(6, "Persistent Kernel (148 CTA)", 128, 128, 64, 1, 1, 2, 0.310, "单角色未解耦"),
    GemmStep(7, "Warp Specialization (2 WG)", 128, 128, 64, 1, 1, 2, 0.230, "单 CTA 片上复用半径"),
    GemmStep(8, "2-CTA Cluster 协同 (256x256)", 256, 256, 64, 2, 1, 4, 0.104, "单消费者 B 复用不足"),
    GemmStep(9, "双 MMA Consumer (512x256)", 512, 256, 64, 2, 2, 4, 0.094, "逼近硬件峰值 (~cuBLAS)"),
)


def gemm_flops(m: int, n: int, k: int) -> float:
    return 2.0 * m * n * k


def check_persistent_phase_parity(k: int, blk_k: int, pipe_depth: int) -> tuple[bool, int]:
    """Persistent barrier reuse requires K_TILES divisible by 2 * PIPE_DEPTH."""
    if k % blk_k != 0:
        return False, 0
    k_tiles = k // blk_k
    return (k_tiles % (2 * pipe_depth) == 0), k_tiles


def tile_hbm_reuse_ratio(tile_m: int, tile_n: int, consumers: int, elem_bytes: int = 2) -> float:
    """Compute arithmetic intensity (FLOP/B) of a macro tile per K-slice (K=1).

    For a macro tile of (tile_m, tile_n), A has tile_m*1 elements and B has tile_n*1 elements
    (shared across consumers along M when consumers=2).
    """
    # Here tile_m is total M covered by all consumers; B is loaded once for all consumers.
    flops_per_k = 2.0 * tile_m * tile_n
    bytes_per_k = (tile_m + tile_n) * elem_bytes
    return flops_per_k / bytes_per_k


def analyze_gemm_evolution(m: int = 4096, n: int = 4096, k: int = 4096) -> list[dict]:
    total_flops = gemm_flops(m, n, k)
    base_ms = B200_GEMM_STEPS[0].time_ms
    rows = []
    for s in B200_GEMM_STEPS:
        tflops = (total_flops / (s.time_ms * 1e-3)) / 1e12
        speedup = base_ms / s.time_ms
        parity_ok, k_tiles = check_persistent_phase_parity(k, s.tile_k, s.pipe_depth)
        ai = tile_hbm_reuse_ratio(s.tile_m, s.tile_n, s.consumers)
        rows.append(
            {
                "step": s.step,
                "name": s.name,
                "macro_tile": f"{s.tile_m}x{s.tile_n}x{s.tile_k}",
                "time_ms": s.time_ms,
                "speedup": speedup,
                "tflops": tflops,
                "tile_ai": ai,
                "parity_ok": parity_ok,
                "k_tiles": k_tiles,
                "bottleneck": s.bottleneck,
            }
        )
    return rows


# ---------------- Layout, Swizzle & Gluon BlockedLayout ----------------

def smem_bank_conflicts(rows: int = 32, cols: int = 32, swizzle: bool = False) -> int:
    """Measure max bank conflict way when a 32-lane warp reads column 0 across 32 rows.

    Each element is 4B (fp32), 32 banks of 4B.
    Without swizzle, row r col c maps to bank (r * cols + c) % 32.
    With XOR swizzle (bank_col = c ^ (r % 8) or c ^ r), column accesses spread across banks.
    """
    counts: dict[int, int] = {}
    for r in range(rows):
        c = 0
        phys_c = (c ^ r) if swizzle else c
        bank = (r * cols + phys_c) % 32
        counts[bank] = counts.get(bank, 0) + 1
    return max(counts.values())


@dataclass(frozen=True)
class BlockedLayoutSpec:
    size_per_thread: tuple[int, int]
    threads_per_warp: tuple[int, int]
    warps_per_cta: tuple[int, int]

    @property
    def block_shape(self) -> tuple[int, int]:
        return (
            self.size_per_thread[0] * self.threads_per_warp[0] * self.warps_per_cta[0],
            self.size_per_thread[1] * self.threads_per_warp[1] * self.warps_per_cta[1],
        )

    @property
    def regs_per_block_per_thread(self) -> int:
        return self.size_per_thread[0] * self.size_per_thread[1]

    @property
    def total_threads(self) -> int:
        return (
            self.threads_per_warp[0]
            * self.threads_per_warp[1]
            * self.warps_per_cta[0]
            * self.warps_per_cta[1]
        )

    def analyze_tensor(self, tensor_shape: tuple[int, int]) -> dict:
        bm, bn = self.block_shape
        tm, tn = tensor_shape
        if tm >= bm and tn >= bn:
            mode = "tiling"
            rep_m = math.ceil(tm / bm)
            rep_n = math.ceil(tn / bn)
            reps = rep_m * rep_n
            regs_per_thread = self.regs_per_block_per_thread * reps
            broadcast_factor = 1
            physical_slots = self.total_threads * regs_per_thread
        else:
            mode = "broadcast"
            rep_m = max(1, bm // tm)
            rep_n = max(1, bn // tn)
            broadcast_factor = rep_m * rep_n
            regs_per_thread = self.regs_per_block_per_thread
            physical_slots = self.total_threads * regs_per_thread
        return {
            "tensor_shape": tensor_shape,
            "block_shape": (bm, bn),
            "mode": mode,
            "regs_per_thread": regs_per_thread,
            "broadcast_factor": broadcast_factor,
            "logical_elems": tm * tn,
            "physical_slots": physical_slots,
        }


def block_scaled_k_offsets(fmt: str, block_k: int) -> dict:
    """Compute physical byte/scale K-offsets for Triton dot_scaled formats."""
    spec_map = {
        "mxfp4": {"vec_size": 32, "elem_per_byte_a": 2, "elem_per_byte_b": 2},
        "nvfp4": {"vec_size": 16, "elem_per_byte_a": 2, "elem_per_byte_b": 2},
        "mxfp8": {"vec_size": 32, "elem_per_byte_a": 1, "elem_per_byte_b": 1},
        "mixed_fp8_fp4": {"vec_size": 32, "elem_per_byte_a": 1, "elem_per_byte_b": 2},
    }
    if fmt not in spec_map:
        raise ValueError(f"unsupported format: {fmt}")
    s = spec_map[fmt]
    return {
        "format": fmt,
        "block_k": block_k,
        "vec_size": s["vec_size"],
        "offs_k_a_bytes": block_k // s["elem_per_byte_a"],
        "offs_k_b_bytes": block_k // s["elem_per_byte_b"],
        "scale_cols_per_step": block_k // s["vec_size"],
    }


# ---------------- Grouped GEMM Static Dispatch ----------------

def simulate_grouped_gemm_dispatch(
    problems: list[tuple[int, int, int]],
    bm: int = 128,
    bn: int = 128,
    num_sms: int = 128,
) -> dict:
    """Simulate static persistent tile assignment across NUM_SM CTAs (stride = num_sms)."""
    problem_tiles = [math.ceil(m / bm) * math.ceil(n / bn) for m, n, _ in problems]
    total_tiles = sum(problem_tiles)
    sm_flops = [0.0] * num_sms
    sm_tiles = [0] * num_sms

    prefix = 0
    for (m, n, k), tcount in zip(problems, problem_tiles):
        tile_flop = 2.0 * bm * bn * k
        for local_t in range(tcount):
            global_t = prefix + local_t
            sm = global_t % num_sms
            sm_flops[sm] += tile_flop
            sm_tiles[sm] += 1
        prefix += tcount

    avg_flops = sum(sm_flops) / num_sms
    max_flops = max(sm_flops)
    min_flops = min(sm_flops)
    imbalance = max_flops / avg_flops if avg_flops > 0 else 1.0
    return {
        "problems": len(problems),
        "total_tiles": total_tiles,
        "num_sms": num_sms,
        "max_tiles_per_sm": max(sm_tiles),
        "min_tiles_per_sm": min(sm_tiles),
        "imbalance_ratio": imbalance,
        "max_gflops_sm": max_flops / 1e9,
        "min_gflops_sm": min_flops / 1e9,
    }


# ---------------- 3-Level Parallel Scan & RLE ----------------

def warp_inclusive_scan(values: list[int], warp_size: int = 32) -> list[int]:
    """Simulate __shfl_up_sync doubling scan (delta = 1, 2, 4, 8, 16)."""
    arr = list(values)
    n = len(arr)
    delta = 1
    while delta < warp_size:
        nxt = list(arr)
        for lane in range(n):
            if lane >= delta:
                nxt[lane] = arr[lane - delta] + arr[lane]
        arr = nxt
        delta *= 2
    return arr


def block_inclusive_scan(values: list[int], block_size: int = 1024, warp_size: int = 32) -> tuple[list[int], int]:
    """Simulate 2-pass shared-memory block inclusive scan + block total."""
    n = len(values)
    eff_warp = min(warp_size, block_size)
    padded = list(values) + [0] * (block_size - n)
    num_warps = max(1, block_size // eff_warp)
    warp_results: list[list[int]] = []
    warp_sums: list[int] = []
    for w in range(num_warps):
        chunk = padded[w * eff_warp : (w + 1) * eff_warp]
        scanned = warp_inclusive_scan(chunk, eff_warp)
        warp_results.append(scanned)
        warp_sums.append(scanned[-1])

    scanned_warp_sums = warp_inclusive_scan(warp_sums, eff_warp)
    out: list[int] = []
    for w in range(num_warps):
        carry = scanned_warp_sums[w - 1] if w > 0 else 0
        out.extend(v + carry for v in warp_results[w])
    return out[:n], scanned_warp_sums[-1]


def grid_inclusive_scan(values: list[int], block_size: int = 1024) -> list[int]:
    """Simulate recursive multi-block GPU inclusive scan with fixup pass."""
    n = len(values)
    if n == 0:
        return []
    num_blocks = math.ceil(n / block_size)
    block_outs: list[list[int]] = []
    block_sums: list[int] = []
    for b in range(num_blocks):
        seg = values[b * block_size : (b + 1) * block_size]
        out, total = block_inclusive_scan(seg, block_size)
        block_outs.append(out)
        block_sums.append(total)

    if num_blocks == 1:
        return block_outs[0]

    scanned_block_sums = grid_inclusive_scan(block_sums, block_size)
    result: list[int] = []
    for b in range(num_blocks):
        carry = scanned_block_sums[b - 1] if b > 0 else 0
        result.extend(v + carry for v in block_outs[b])
    return result


def scan_workspace_bytes(n: int, elem_bytes: int = 4, block_size: int = 1024) -> int:
    """Workspace bytes for recursive grid scan: n*D + sum(2*ceil(n_k/1024)*D) + 4096."""
    total = n * elem_bytes + 4096
    cur = n
    while True:
        blocks = math.ceil(cur / block_size)
        total += 2 * blocks * elem_bytes
        if blocks <= 1:
            break
        cur = blocks
    return total


def rle_compress(data: list[str], block_size: int = 1024) -> tuple[list[str], list[int], list[int]]:
    """4-stage GPU-style RLE compression built on inclusive prefix scan."""
    n = len(data)
    if n == 0:
        return [], [], []
    flags = [1 if (i == 0 or data[i] != data[i - 1]) else 0 for i in range(n)]
    scanned = grid_inclusive_scan(flags, block_size)
    compressed_count = scanned[-1]
    symbols = [""] * compressed_count
    run_starts = [0] * compressed_count
    for i in range(n):
        if flags[i] == 1:
            slot = scanned[i] - 1
            symbols[slot] = data[i]
            run_starts[slot] = i
    lengths = [
        (run_starts[j + 1] if j + 1 < compressed_count else n) - run_starts[j]
        for j in range(compressed_count)
    ]
    return symbols, run_starts, lengths


def rle_decompress_output_centric(
    symbols: list[str], lengths: list[int], block_size: int = 1024
) -> list[str]:
    """Output-centric RLE decompression: 1 thread per output element using upper_bound."""
    if not symbols:
        return []
    scanned = grid_inclusive_scan(lengths, block_size)
    run_starts = [0] + scanned
    total_out = run_starts[-1]
    out = [""] * total_out
    for tid in range(total_out):
        # upper_bound on run_starts[0..compressed_count] minus 1 yields owning run_id
        run_id = bisect.bisect_right(run_starts, tid) - 1
        out[tid] = symbols[run_id]
    return out


def print_report(scenario: str) -> None:
    if scenario in ("all", "gemm"):
        print("=== 9-Step Blackwell FP16 GEMM Evolution (M=N=K=4096, B200 148 SMs) ===")
        print(f"{'Step':>4} {'MacroTile':>11} {'ms':>8} {'Speedup':>8} {'TFLOPS':>9} {'AI(F/B)':>8} {'Parity':>7}  Stage")
        for r in analyze_gemm_evolution():
            print(
                f"{r['step']:>4} {r['macro_tile']:>11} {r['time_ms']:>8.3f} "
                f"{r['speedup']:>7.1f}x {r['tflops']:>9.1f} {r['tile_ai']:>8.1f} "
                f"{str(r['parity_ok']):>7}  {r['name']}"
            )
        print()

    if scenario in ("all", "layout"):
        print("=== Layout, Swizzle & Gluon BlockedLayout Analysis ===")
        print(
            f"SMEM 32x32 column-0 bank conflicts: raw={smem_bank_conflicts(swizzle=False)}-way, "
            f"XOR-swizzled={smem_bank_conflicts(swizzle=True)}-way"
        )
        layout = BlockedLayoutSpec(size_per_thread=(2, 4), threads_per_warp=(16, 2), warps_per_cta=(2, 2))
        for shape in ((128, 128), (32, 8)):
            info = layout.analyze_tensor(shape)
            print(
                f"Tensor {shape} on block {info['block_shape']}: mode={info['mode']}, "
                f"regs/thread={info['regs_per_thread']}, broadcast={info['broadcast_factor']}x, "
                f"logical={info['logical_elems']}, physical_slots={info['physical_slots']}"
            )
        print("--- Block-Scaled Matmul K-Offset Packing ---")
        for fmt, bk in (("mxfp4", 256), ("nvfp4", 256), ("mxfp8", 128), ("mixed_fp8_fp4", 128)):
            kinfo = block_scaled_k_offsets(fmt, bk)
            print(
                f"  {fmt:<14} BLOCK_K={bk:<3} VEC={kinfo['vec_size']:<2} "
                f"offs_k_a={kinfo['offs_k_a_bytes']}B offs_k_b={kinfo['offs_k_b_bytes']}B "
                f"scales/step={kinfo['scale_cols_per_step']}"
            )
        print()

    if scenario in ("all", "grouped"):
        print("=== Grouped GEMM Static Persistent Dispatch (NUM_SM=128) ===")
        uniform = [(1024, 1024, 4096)] * 8
        skewed = [(2048, 2048, 8192), (512, 512, 4096), (256, 256, 4096), (128, 128, 4096)]
        for label, probs in (("Uniform 8x(1024^2)", uniform), ("Skewed MoE-like", skewed)):
            res = simulate_grouped_gemm_dispatch(probs, bm=128, bn=128, num_sms=128)
            print(
                f"  {label:<20} tiles={res['total_tiles']:<4} "
                f"tiles/SM={res['min_tiles_per_sm']}..{res['max_tiles_per_sm']} "
                f"imbalance={res['imbalance_ratio']:.2f}x "
                f"SM_GFLOPS={res['min_gflops_sm']:.1f}..{res['max_gflops_sm']:.1f}"
            )
        print()

    if scenario in ("all", "scan"):
        print("=== 3-Level Parallel Prefix Scan & RLE Compression/Decompression ===")
        sample = list("AAABBCCCCA")
        syms, starts, lens = rle_compress(sample, block_size=4)
        recovered = rle_decompress_output_centric(syms, lens, block_size=4)
        print(f"Input:      {''.join(sample)}")
        print(f"Compressed: symbols={syms}, starts={starts}, lengths={lens}")
        print(f"Recovered:  {''.join(recovered)} (exact_match={recovered == sample})")
        for n in (1024, 1_048_576, 16_777_216):
            ws = scan_workspace_bytes(n, elem_bytes=4, block_size=1024)
            print(f"Scan workspace n={n:>10,} (fp32/i32): {ws / (1024 * 1024):>6.2f} MiB ({ws:,} B)")


def main() -> None:
    parser = argparse.ArgumentParser(description="GPU-35 compiler layouts, GEMM & scan simulator")
    parser.add_argument(
        "--scenario",
        choices=("all", "gemm", "layout", "grouped", "scan"),
        default="all",
        help="scenario to print",
    )
    args = parser.parse_args()
    print_report(args.scenario)


if __name__ == "__main__":
    main()
