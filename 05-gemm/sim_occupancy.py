"""寄存器、共享内存与占用率的权衡：GEMM 中累加器与多块驻留对 SM 占用率的影响。

对应 GPU-05 第 5 章。核心规则（NVIDIA Hopper H100, Compute Capability 9.0）：
  - 每 SM 最多 64 个 warp（2048 个线程）、最多 32 个线程块
  - 每 SM 寄存器文件：65536 个 32-bit 寄存器（256 KB），每线程硬上限 255 个，分配粒度 256 regs/warp（8 regs/thread）
  - 每 SM 共享内存：228 KiB（CUDA 每块保留 1 KiB），单块静态默认 48 KiB，动态 opt-in 最大 227 KiB
  - 每 SM 驻留块数 = min(块数上限, 线程数上限, 寄存器上限, 共享内存上限)
  - 占用率 = (驻留块数 × 每块 warp 数) / 每 SM 最大 warp 数

用法：
  python3 sim_occupancy.py analyze
  python3 sim_occupancy.py sweep
  python3 sim_occupancy.py shared-memory
"""
import argparse
import math
import os
import sys
from dataclasses import dataclass
from typing import Tuple

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))
from specs import GPUS, get  # noqa: E402

# Hopper (H100, CC 9.0) SM 资源常量（NVIDIA Hopper Tuning Guide）
SMEM_PER_SM = 228 * 1024            # 228 KiB / SM
SMEM_PER_BLOCK_DEFAULT = 48 * 1024  # 48 KiB 静态默认上限
SMEM_PER_BLOCK_OPTIN = 227 * 1024   # 227 KiB 单 block opt-in 上限
SMEM_RESERVED_PER_BLOCK = 1024      # CUDA 为每个 block 保留 1 KiB 共享内存
MAX_WARPS_PER_SM = 64               # Hopper: 64 warps / SM (2048 threads)
MAX_BLOCKS_PER_SM = 32              # Hopper: 32 blocks / SM
REGS_PER_SM = 65536                 # 64K × 32-bit 寄存器 / SM (256 KB)
MAX_REGS_PER_THREAD = 255           # 每线程寄存器硬上限
REG_GRANULARITY_PER_THREAD = 8      # 256 regs/warp = 8 regs/thread


@dataclass
class GEMMRegisterAnalysis:
    """GEMM 线程分块与 SM 多块驻留占用率分析（默认 Hopper H100）。"""
    sm_count: int = 132
    regs_per_sm: int = REGS_PER_SM
    max_warps_per_sm: int = MAX_WARPS_PER_SM
    max_blocks_per_sm: int = MAX_BLOCKS_PER_SM
    max_threads_per_block: int = 1024
    smem_per_sm: int = SMEM_PER_SM
    smem_per_block_optin: int = SMEM_PER_BLOCK_OPTIN

    @staticmethod
    def regs_per_thread_for_tile(thread_m: int, thread_n: int, dtype_bytes: int = 4) -> int:
        """估算线程分块 TM×TN 的每线程 32-bit 寄存器用量。

        包含：
          - FP32 累加器：TM × TN 个 32-bit 寄存器（1 个 FP32 = 1 个寄存器）
          - A/B 寄存器操作数双缓冲：ceil(2 × (TM + TN) × dtype_bytes / 4)
          - 循环、地址与指针开销：24 个寄存器（典型 ptxas 估算）
        """
        accumulators = thread_m * thread_n
        operand_regs = math.ceil(2 * (thread_m + thread_n) * dtype_bytes / 4)
        overhead = 24
        return accumulators + operand_regs + overhead

    def occupancy_from_resources(
        self,
        block_size: int,
        regs_per_thread: int,
        smem_per_block: int = 0,
    ) -> dict:
        """按给定每线程寄存器数与每块共享内存计算 SM 驻留块数和占用率。"""
        if block_size <= 0 or block_size > self.max_threads_per_block:
            raise ValueError(f'block_size={block_size} 超出 [1, {self.max_threads_per_block}]')

        warps_per_block = math.ceil(block_size / 32)
        blocks_by_threads = self.max_warps_per_sm // warps_per_block

        spilled = regs_per_thread > MAX_REGS_PER_THREAD
        effective_regs = min(regs_per_thread, MAX_REGS_PER_THREAD)
        # 寄存器按 8 个/线程（256 个/warp）向上取整
        regs_rounded = math.ceil(effective_regs / REG_GRANULARITY_PER_THREAD) * REG_GRANULARITY_PER_THREAD
        regs_per_block = regs_rounded * warps_per_block * 32
        blocks_by_regs = self.regs_per_sm // regs_per_block if regs_per_block > 0 else self.max_blocks_per_sm

        if smem_per_block > self.smem_per_block_optin:
            blocks_by_smem = 0
        else:
            smem_actual = smem_per_block + SMEM_RESERVED_PER_BLOCK
            blocks_by_smem = self.smem_per_sm // smem_actual

        resident_blocks = min(
            self.max_blocks_per_sm,
            blocks_by_threads,
            blocks_by_regs,
            blocks_by_smem,
        )
        active_warps = resident_blocks * warps_per_block
        occupancy_pct = (active_warps / self.max_warps_per_sm) * 100.0

        return {
            'block_size': block_size,
            'warps_per_block': warps_per_block,
            'regs_per_thread': regs_per_thread,
            'regs_rounded': regs_rounded,
            'spilled': spilled,
            'blocks_by_threads': blocks_by_threads,
            'blocks_by_regs': blocks_by_regs,
            'blocks_by_smem': blocks_by_smem,
            'resident_blocks': resident_blocks,
            'active_warps': active_warps,
            'occupancy_pct': occupancy_pct,
        }

    def occupancy_analysis(
        self,
        block_size: int,
        thread_m: int,
        thread_n: int,
        block_k: int = 8,
        dtype_bytes: int = 4,
        smem_per_block: int = 0,
    ) -> Tuple[int, int, float, str]:
        """计算给定线程分块下的 SM 驻留块数、活跃 warp 数与占用率。

        返回：（每 SM 驻留块数，每 SM 活跃 warp 数，占用率 %，描述）
        """
        regs = self.regs_per_thread_for_tile(thread_m, thread_n, dtype_bytes)
        res = self.occupancy_from_resources(block_size, regs, smem_per_block)
        spill_tag = ' [寄存器溢出!]' if res['spilled'] else ''
        desc = (f'TM×TN={thread_m}×{thread_n}，regs {regs}→{res["regs_rounded"]}，'
                f'{res["resident_blocks"]} blocks/SM，{res["active_warps"]}/{self.max_warps_per_sm} warps，'
                f'占用率 {res["occupancy_pct"]:.1f}%{spill_tag}')
        return res['resident_blocks'], res['active_warps'], res['occupancy_pct'], desc

    def compute_capability_impact(self, block_size: int, thread_m: int, thread_n: int) -> str:
        """评估占用率与寄存器溢出对 GEMM 的影响。"""
        regs = self.regs_per_thread_for_tile(thread_m, thread_n)
        if regs > MAX_REGS_PER_THREAD:
            return '寄存器溢出到 local mem（应缩小分块）'
        _, _, occ, _ = self.occupancy_analysis(block_size, thread_m, thread_n)
        if occ >= 75:
            return '高占用率，TLP 充足'
        elif occ >= 50:
            return '中等占用率，ILP + TLP 均衡'
        elif occ >= 25:
            return '低占用率，GEMM 常态（靠 ILP + 双缓冲）'
        else:
            return '极低占用率，需高 ILP 与多级流水'


def cmd_analyze(args):
    """子命令：H100 多块驻留占用率分析（每块 256 线程 = 8 warp）。"""
    analyzer = GEMMRegisterAnalysis()
    block_size = 256

    print(f'GEMM 占用率分析 | GPU: H100 SXM (SM={analyzer.sm_count}, 寄存器/SM=64K, 最大 warp/SM={analyzer.max_warps_per_sm})')
    print('-' * 108)
    print(f'{"TM×TN":<8} {"Block":>6} {"估算Regs":>9} {"对齐Regs":>9} {"块/SM":>7} {"活跃Warp":>9} {"占用率":>8}  {"评估"}')
    print('-' * 108)

    for tm, tn in [(1, 1), (2, 2), (4, 4), (4, 8), (8, 4), (8, 8), (8, 16), (16, 16)]:
        regs = analyzer.regs_per_thread_for_tile(tm, tn)
        res = analyzer.occupancy_from_resources(block_size, regs)
        impact = analyzer.compute_capability_impact(block_size, tm, tn)
        print(f'{f"{tm}×{tn}":<8} {block_size:6d} {regs:9d} {res["regs_rounded"]:9d} '
              f'{res["resident_blocks"]:7d} {res["active_warps"]:9d} {res["occupancy_pct"]:7.1f}%  {impact}')


def cmd_sweep(args):
    """子命令：扫描参数空间（不以占用率 >= 50% 作为硬过滤，同时给出不溢出且复用最高的配置）。"""
    analyzer = GEMMRegisterAnalysis()

    print('参数空间扫描（block_size ∈ {128, 256, 512}，筛选无寄存器溢出的合法配置）')
    print('-' * 98)
    print(f'{"TM×TN":<8} {"Block":>6} {"累加器":>8} {"估算Regs":>9} {"块/SM":>7} {"活跃Warp":>9} {"占用率":>8} {"无溢出":>8}')
    print('-' * 98)

    best_balanced = None
    best_balanced_score = -1.0
    best_high_ilp = None
    best_high_ilp_fmas = -1

    for block_size in [128, 256, 512]:
        for tm, tn in [(1, 1), (2, 2), (4, 4), (8, 8)]:
            regs = analyzer.regs_per_thread_for_tile(tm, tn)
            res = analyzer.occupancy_from_resources(block_size, regs)
            ok = not res['spilled'] and res['resident_blocks'] >= 1
            print(f'{f"{tm}×{tn}":<8} {block_size:6d} {tm*tn:8d} {regs:9d} '
                  f'{res["resident_blocks"]:7d} {res["active_warps"]:9d} {res["occupancy_pct"]:7.1f}% '
                  f'{"✓" if ok else "✗":>8}')

            if ok:
                if res['occupancy_pct'] >= 50.0:
                    score = res['occupancy_pct'] * (tm * tn)
                    if score > best_balanced_score:
                        best_balanced_score = score
                        best_balanced = (block_size, tm, tn, res['occupancy_pct'])
                if tm * tn > best_high_ilp_fmas:
                    best_high_ilp_fmas = tm * tn
                    best_high_ilp = (block_size, tm, tn, res['occupancy_pct'])

    print('\n推荐配置：')
    if best_balanced:
        bs, tm, tn, occ = best_balanced
        print(f'  均衡型（占用率 >= 50%）：Block={bs}，TM×TN={tm}×{tn}，占用率={occ:.1f}%')
    if best_high_ilp:
        bs, tm, tn, occ = best_high_ilp
        print(f'  高 ILP 型（GEMM 常用）：Block={bs}，TM×TN={tm}×{tn}，占用率={occ:.1f}%（需配双缓冲流水）')


def cmd_shared_memory(args):
    """子命令：共享内存（单/双/三级缓冲）与 H100 上限权衡。"""
    print(f'共享内存与缓冲级数权衡 | H100: {SMEM_PER_SM//1024} KiB/SM，'
          f'静态默认 {SMEM_PER_BLOCK_DEFAULT//1024} KiB，动态 opt-in 最大 {SMEM_PER_BLOCK_OPTIN//1024} KiB')
    print('-' * 98)
    print(f'{"分块 BM×BN×BK":<18} {"单缓冲 KiB":>11} {"两级 KiB":>10} {"三级 KiB":>10} {"两级默认48K":>12} {"两级opt-in":>11}')
    print('-' * 98)

    configs = [
        (64, 64, 8),
        (128, 128, 8),
        (256, 128, 8),
        (128, 128, 16),
        (128, 256, 16),
        (128, 256, 32),
    ]

    for bm, bn, bk in configs:
        dtype_bytes = 4  # FP32
        single = (bm + bn) * bk * dtype_bytes
        double = single * 2
        triple = single * 3
        fits_def = '✓' if double <= SMEM_PER_BLOCK_DEFAULT else '需 opt-in'
        fits_opt = '✓' if double <= SMEM_PER_BLOCK_OPTIN else '✗'
        label = f'{bm}×{bn}×{bk}'
        print(f'{label:<18} {single/1024:11.1f} {double/1024:10.1f} {triple/1024:10.1f} {fits_def:>12} {fits_opt:>11}')


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest='cmd', help='子命令')

    subparsers.add_parser('analyze', help='多块驻留占用率分析').set_defaults(func=cmd_analyze)
    subparsers.add_parser('sweep', help='参数空间扫描').set_defaults(func=cmd_sweep)
    subparsers.add_parser('shared-memory', help='共享内存与缓冲级数权衡').set_defaults(func=cmd_shared_memory)

    args = parser.parse_args()
    if hasattr(args, 'func'):
        args.func(args)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
