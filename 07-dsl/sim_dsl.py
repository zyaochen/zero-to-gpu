"""DSL 性能模型：Triton 块分组、CuTe 布局代数、配置空间过滤与 Swizzle 位运算（CPU）。对应 GPU-07。

核心概念与硬件口径：
  1. 块调度（Triton 教程 03-matrix-multiplication）：按 GROUP_SIZE_M 分组重排 pid，
     对 9×9×9 块网格（前 9 个输出块），GROUP_SIZE_M=3 将 A+B 唯一块加载数从 90 降到 54（减少 40.0%）。
  2. 布局代数（CuTe Shape:Stride）：支持行主序与列主序相邻维度的 coalesce 合并与长度 1 维度消去。
  3. 配置空间过滤：按目标 GPU 的真实每块共享内存 opt-in 上限（H100 227 KiB、A100 163 KiB、RTX 4090 99 KiB）过滤。
  4. Swizzle：直接模拟 CuTe Swizzle<B, M, S> 的按位 XOR 映射，在 32 bank × 4 B 共享内存上逐线程统计行/列访问冲突路数。

子命令：
  block-order    Triton 矩阵乘 GROUP_SIZE_M 分组对 L2 块复用与加载量的影响
  layout-algebra CuTe Shape:Stride 的体积、连续性与 coalesce 合并
  config-search  GEMM 自动调优在目标 GPU 真实 SMEM 上限下的可行配置数
  swizzle        CuTe Swizzle<B, M, S> 对 32-bank 共享内存行/列冲突路数的位级模拟

用法：
  python3 sim_dsl.py block-order --m 1152 --n 1152 --k 1152 --group-size-m 3 --block-size-m 128 --block-size-n 128 --block-size-k 128
  python3 sim_dsl.py layout-algebra --shape "256:128,128:1" --coalesce
  python3 sim_dsl.py config-search --gpu h100-sxm --m 4096 --n 4096 --k 4096 --dtype bf16
  python3 sim_dsl.py swizzle --dtype f32 --swizzle-bits 5
"""
import argparse
import os
import sys
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))
from specs import GPUS, get  # noqa: E402

# 各 GPU 单 block 动态 opt-in 共享内存上限（KiB，来源：NVIDIA Compute Capability 表）
# H100 (CC 9.0): 228 KiB/SM -> 227 KiB/block；A100 (CC 8.0): 164 KiB/SM -> 163 KiB/block
# RTX 4090 (CC 8.9): 100 KiB/SM -> 99 KiB/block；静态默认上限均为 48 KiB
SMEM_OPTIN_KB: Dict[str, int] = {
    'h100-sxm': 227,
    'h100-pcie': 227,
    'h200-sxm': 227,
    'b200': 227,
    'gb200': 227,
    'b300': 227,
    'a100-sxm': 163,
    'a100-pcie': 163,
    'l40s': 99,
    'rtx-4090': 99,
}
SMEM_STATIC_DEFAULT_KB = 48

DTYPE_BYTES = {'f32': 4, 'f16': 2, 'bf16': 2, 'f64': 8}


def gpu_smem_optin_kb(gpu_name: str) -> int:
    """查询指定 GPU 的单 block 动态 opt-in 共享内存上限（KiB）。"""
    key = gpu_name.lower()
    if key in SMEM_OPTIN_KB:
        return SMEM_OPTIN_KB[key]
    gpu = get(gpu_name)
    if gpu.arch in ('Hopper', 'Blackwell', 'Blackwell Ultra', 'Rubin'):
        return 227
    if gpu.arch == 'Ampere':
        return 163
    return 99


@dataclass
class Layout:
    """CuTe 布局：(Shape, Stride)。"""
    shape: List[int]
    stride: List[int]

    def volume(self) -> int:
        """布局覆盖的元素总数。"""
        v = 1
        for s in self.shape:
            v *= s
        return v

    def is_contiguous(self) -> bool:
        """判断是否覆盖一段从 0 开始的无空洞连续线性区间。"""
        if not self.shape:
            return True
        if self.volume() == 1:
            return True
        c = self.coalesce()
        return len(c.shape) == 1 and c.stride[0] == 1

    def coalesce(self) -> 'Layout':
        """CuTe coalesce：消去 size==1 的模式，并合并相邻且跨度连续的模式（兼容行主序和列主序）。"""
        pairs = [(s, st) for s, st in zip(self.shape, self.stride) if s > 1]
        if not pairs:
            return Layout([1], [0])

        merged = [pairs[0]]
        for s, st in pairs[1:]:
            prev_s, prev_st = merged[-1]
            # 列主序相邻可合并：stride[i+1] == shape[i] * stride[i]
            if st == prev_s * prev_st:
                merged[-1] = (prev_s * s, prev_st)
            # 行主序相邻可合并：stride[i] == shape[i+1] * stride[i+1]
            elif prev_st == s * st:
                merged[-1] = (prev_s * s, st)
            else:
                merged.append((s, st))

        return Layout([p[0] for p in merged], [p[1] for p in merged])

    def bytes_to_load(self, dtype_bytes: int) -> int:
        """布局覆盖的线性地址跨度字节数（max_offset + 1）× dtype_bytes。"""
        max_offset = sum((s - 1) * st for s, st in zip(self.shape, self.stride))
        return (max_offset + 1) * dtype_bytes


def _triton_grouped_coords(pid: int, num_pid_m: int, num_pid_n: int, group_size_m: int):
    """Triton 官方 03-matrix-multiplication 教程中的 pid -> (pid_m, pid_n) 分组映射。"""
    num_pid_in_group = group_size_m * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * group_size_m
    actual_group_m = min(num_pid_m - first_pid_m, group_size_m)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % actual_group_m)
    pid_n = (pid % num_pid_in_group) // actual_group_m
    return pid_m, pid_n


def block_order_sim(
    m: int,
    n: int,
    k: int,
    group_size_m: int,
    block_size_m: int = 128,
    block_size_n: int = 128,
    block_size_k: int = 128,
    window: Optional[int] = None,
) -> Dict:
    """精确模拟 Triton GROUP_SIZE_M 块分组在首批 `window` 个输出块上的 A/B 唯一块加载数。

    复现 Triton 官方教程（03-matrix-multiplication.html）：
      9×9×9 块网格（例如 1152×1152×1152，block=128），前 window=9 个输出块：
        - 行主序：覆盖 1 行 A (1×9=9 块) + 9 列 B (9×9=81 块) = 90 块
        - GROUP_SIZE_M=3：覆盖 3 行 A (3×9=27 块) + 3 列 B (3×9=27 块) = 54 块
        - 唯一输入块加载量减少 (90 - 54) / 90 = 40.0%
    """
    num_blocks_m = (m + block_size_m - 1) // block_size_m
    num_blocks_n = (n + block_size_n - 1) // block_size_n
    num_blocks_k = (k + block_size_k - 1) // block_size_k
    total_output_blocks = num_blocks_m * num_blocks_n

    if window is None:
        window = min(num_blocks_n, total_output_blocks)
    window = max(1, min(window, total_output_blocks))

    # 1) 朴素行主序：前 window 个输出块覆盖的唯一 A 行与 B 列
    naive_rows = set()
    naive_cols = set()
    for pid in range(window):
        naive_rows.add(pid // num_blocks_n)
        naive_cols.add(pid % num_blocks_n)
    naive_unique_ab = (len(naive_rows) + len(naive_cols)) * num_blocks_k

    # 2) Triton GROUP_SIZE_M 分组：前 window 个输出块覆盖的唯一 A 行与 B 列
    eff_group_m = max(1, group_size_m)
    grouped_rows = set()
    grouped_cols = set()
    for pid in range(window):
        pm, pn = _triton_grouped_coords(pid, num_blocks_m, num_blocks_n, eff_group_m)
        grouped_rows.add(pm)
        grouped_cols.add(pn)
    grouped_unique_ab = (len(grouped_rows) + len(grouped_cols)) * num_blocks_k

    l2_reduction_pct = (1.0 - grouped_unique_ab / naive_unique_ab) * 100.0 if naive_unique_ab > 0 else 0.0
    num_groups = (num_blocks_m + eff_group_m - 1) // eff_group_m

    return {
        'num_blocks_m': num_blocks_m,
        'num_blocks_n': num_blocks_n,
        'num_blocks_k': num_blocks_k,
        'total_output_blocks': total_output_blocks,
        'window': window,
        'group_size_m': eff_group_m,
        'num_groups': num_groups,
        'naive_a_rows': len(naive_rows),
        'naive_b_cols': len(naive_cols),
        'naive_unique_ab_blocks': naive_unique_ab,
        'grouped_a_rows': len(grouped_rows),
        'grouped_b_cols': len(grouped_cols),
        'grouped_unique_ab_blocks': grouped_unique_ab,
        'l2_reduction_pct': l2_reduction_pct,
    }


def layout_algebra_demo(shape_str: str, do_coalesce: bool = False) -> Dict:
    """演示 CuTe 布局代数（Shape:Stride）的体积、跨度、连续性与 coalesce。"""
    shapes = []
    strides = []
    for part in shape_str.split(','):
        s, t = map(int, part.strip().split(':'))
        shapes.append(s)
        strides.append(t)

    layout = Layout(shapes, strides)
    result = {
        'input': shape_str,
        'shape': layout.shape,
        'stride': layout.stride,
        'volume': layout.volume(),
        'bytes_f32': layout.bytes_to_load(4),
        'bytes_f64': layout.bytes_to_load(8),
        'is_contiguous': layout.is_contiguous(),
    }

    if do_coalesce:
        coalesced = layout.coalesce()
        result['coalesced_shape'] = coalesced.shape
        result['coalesced_stride'] = coalesced.stride
        result['was_simplified'] = (coalesced.shape != layout.shape or coalesced.stride != layout.stride)

    return result


def config_search(
    gpu_name: str,
    m: int,
    n: int,
    k: int,
    max_smem_kb: Optional[int] = None,
    dtype: str = 'bf16',
    num_stages: int = 2,
) -> Dict:
    """GEMM 自动调优配置空间过滤（按目标 GPU 真实 KiB 共享内存上限）。

    单 block 多级缓冲 SMEM 用量 = num_stages × (BM × BK + BK × BN) × dtype_bytes + 1 KiB CUDA 保留。
    """
    gpu = get(gpu_name)
    if max_smem_kb is None:
        max_smem_kb = gpu_smem_optin_kb(gpu_name)
    max_smem_bytes = max_smem_kb * 1024
    dtype_bytes = DTYPE_BYTES[dtype]

    block_ms = [32, 64, 128, 256]
    block_ns = [32, 64, 128, 256]
    block_ks = [16, 32, 64, 128]
    valid_configs = []

    for bm in block_ms:
        for bn in block_ns:
            for bk in block_ks:
                smem_needed = num_stages * (bm * bk + bk * bn) * dtype_bytes + 1024
                if smem_needed <= max_smem_bytes and m >= bm and n >= bn and k >= bk:
                    tiles_m = (m + bm - 1) // bm
                    tiles_n = (n + bn - 1) // bn
                    tiles_k = (k + bk - 1) // bk
                    valid_configs.append({
                        'block_m': bm,
                        'block_n': bn,
                        'block_k': bk,
                        'smem_kb': smem_needed / 1024.0,
                        'total_blocks': tiles_m * tiles_n,
                        'k_iterations': tiles_k,
                    })

    theoretical = len(block_ms) * len(block_ns) * len(block_ks)
    valid_count = len(valid_configs)
    return {
        'gpu': gpu.name,
        'm': m, 'n': n, 'k': k,
        'dtype': dtype,
        'num_stages': num_stages,
        'max_smem_kb': max_smem_kb,
        'theoretical_configs': theoretical,
        'valid_configs': valid_count,
        'filter_ratio': valid_count / theoretical if theoretical > 0 else 0.0,
        'sample_configs': valid_configs[:5],
    }


def cute_swizzle(addr: int, b: int, m: int, s: int) -> int:
    """CuTe Swizzle<B, M, S>：取位段 [M+S, M+S+B) 与位段 [M, M+B) 按位异或。"""
    if b <= 0:
        return addr
    mask = ((1 << b) - 1) << (m + s)
    return addr ^ ((addr & mask) >> s)


def swizzle_analysis(dtype: str = 'f32', swizzle_bits: int = 5, tile_dim: int = 32) -> Dict:
    """在 32 bank × 4 B 共享内存上逐线程位级模拟 CuTe Swizzle<B, M, S> 对行/列访问冲突的影响。

    构造 tile_dim × tile_dim（默认 32×32）共享内存块：
      - 无 swizzle（B=0）时，按列访问（32 线程访问同一列的 32 行）：
        FP32 (4B) 下行步长 = 32 × 4B = 128B = 32 banks -> 32 线程全落同一 bank（32-way 冲突）
      - CuTe Swizzle<B, M=0, S=5> 将行号低 B 位 XOR 到列号低 B 位：
        B=0 -> 32-way, B=1 -> 16-way, B=2 -> 8-way, B=3 -> 4-way, B=4 -> 2-way, B=5 -> 1-way（零冲突），
        且行访问始终保持 1-way 无冲突。
    """
    dtype_bytes = DTYPE_BYTES[dtype]
    smem_banks = 32
    bytes_per_bank = 4  # 所有 NVIDIA GPU 共享内存均为 32 banks × 4 B (128 B/周期)
    warp_size = 32

    # 以元素索引编码线性地址 idx = row * tile_dim + col（当 tile_dim=32 时 S=5）
    s_shift = (tile_dim - 1).bit_length()
    m_base = 0
    b_bits = max(0, min(swizzle_bits, s_shift))

    def max_bank_ways(banks: List[int]) -> int:
        return max(Counter(banks).values())

    # 1) 无 swizzle（B=0）下的行访问（row=0, col=0..31）与列访问（row=0..31, col=0）
    no_swiz_row_banks = [((0 * tile_dim + c) * dtype_bytes // bytes_per_bank) % smem_banks for c in range(warp_size)]
    no_swiz_col_banks = [((r * tile_dim + 0) * dtype_bytes // bytes_per_bank) % smem_banks for r in range(warp_size)]

    # 2) 应用 Swizzle<B, M, S> 后的行访问与列访问（检查所有行/列取最坏情况）
    worst_row_ways = 1
    for r in range(tile_dim):
        row_banks = [
            (cute_swizzle(r * tile_dim + c, b_bits, m_base, s_shift) * dtype_bytes // bytes_per_bank) % smem_banks
            for c in range(warp_size)
        ]
        worst_row_ways = max(worst_row_ways, max_bank_ways(row_banks))

    worst_col_ways = 1
    for c in range(tile_dim):
        col_banks = [
            (cute_swizzle(r * tile_dim + c, b_bits, m_base, s_shift) * dtype_bytes // bytes_per_bank) % smem_banks
            for r in range(warp_size)
        ]
        worst_col_ways = max(worst_col_ways, max_bank_ways(col_banks))

    baseline_col_ways = max_bank_ways(no_swiz_col_banks)
    reduction_pct = (1.0 - worst_col_ways / baseline_col_ways) * 100.0 if baseline_col_ways > 0 else 0.0

    return {
        'dtype': dtype,
        'dtype_bytes': dtype_bytes,
        'tile_dim': tile_dim,
        'shared_memory_banks': smem_banks,
        'bytes_per_bank': bytes_per_bank,
        'warp_size': warp_size,
        'swizzle_params': f'Swizzle<{b_bits}, {m_base}, {s_shift}>',
        'swizzle_bits': b_bits,
        'baseline_row_ways': max_bank_ways(no_swiz_row_banks),
        'baseline_col_ways': baseline_col_ways,
        'swizzled_row_ways': worst_row_ways,
        'swizzled_col_ways': worst_col_ways,
        'conflict_reduction_pct': reduction_pct,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest='command', help='子命令')

    p_block = subparsers.add_parser('block-order', help='Triton GROUP_SIZE_M 块分组 L2 复用模拟')
    p_block.add_argument('--m', type=int, default=1152)
    p_block.add_argument('--n', type=int, default=1152)
    p_block.add_argument('--k', type=int, default=1152)
    p_block.add_argument('--group-size-m', type=int, default=3)
    p_block.add_argument('--block-size-m', type=int, default=128)
    p_block.add_argument('--block-size-n', type=int, default=128)
    p_block.add_argument('--block-size-k', type=int, default=128)
    p_block.add_argument('--window', type=int, default=None, help='前 window 个输出块（默认 = num_blocks_n）')

    p_layout = subparsers.add_parser('layout-algebra', help='CuTe 布局代数')
    p_layout.add_argument('--shape', type=str, default='256:128,128:1', help='形式: S1:T1,S2:T2,...')
    p_layout.add_argument('--coalesce', action='store_true')

    p_config = subparsers.add_parser('config-search', help='自动调优配置空间过滤（真实 KiB SMEM 上限）')
    p_config.add_argument('--gpu', type=str, default='h100-sxm')
    p_config.add_argument('--m', type=int, default=4096)
    p_config.add_argument('--n', type=int, default=4096)
    p_config.add_argument('--k', type=int, default=4096)
    p_config.add_argument('--max-smem-kb', type=int, default=None, help='共享内存上限 KiB（默认取目标 GPU opt-in）')
    p_config.add_argument('--num-stages', type=int, default=2)
    p_config.add_argument('--dtype', type=str, default='bf16', choices=['f32', 'f16', 'bf16', 'f64'])

    p_swizzle = subparsers.add_parser('swizzle', help='CuTe Swizzle 32-bank 冲突位级模拟')
    p_swizzle.add_argument('--dtype', type=str, default='f32', choices=['f32', 'f16', 'bf16', 'f64'])
    p_swizzle.add_argument('--swizzle-bits', type=int, default=5)
    p_swizzle.add_argument('--tile-dim', type=int, default=32)

    args = parser.parse_args()

    if args.command == 'block-order':
        r = block_order_sim(
            args.m, args.n, args.k, args.group_size_m,
            args.block_size_m, args.block_size_n, args.block_size_k, args.window,
        )
        print(f'Triton 块调度分析 ({args.m}×{args.n}×{args.k}, block={args.block_size_m}×{args.block_size_n}×{args.block_size_k})')
        print(f'  网格尺寸 (M×N×K 块)       {r["num_blocks_m"]}×{r["num_blocks_n"]}×{r["num_blocks_k"]} (输出 {r["total_output_blocks"]} 块)')
        print(f'  考察窗口 (前 N 个输出块)  {r["window"]}')
        print(f'  行主序唯一 A/B 块加载     {r["naive_unique_ab_blocks"]} 块 ({r["naive_a_rows"]} A行 + {r["naive_b_cols"]} B列)')
        print(f'  GROUP_SIZE_M={r["group_size_m"]} 唯一加载  {r["grouped_unique_ab_blocks"]} 块 ({r["grouped_a_rows"]} A行 + {r["grouped_b_cols"]} B列)')
        print(f'  L2 唯一块加载减少         {r["l2_reduction_pct"]:.1f}%')

    elif args.command == 'layout-algebra':
        r = layout_algebra_demo(args.shape, args.coalesce)
        print('CuTe 布局代数')
        print(f'  input              {r["input"]}')
        print(f'  shape              {r["shape"]}')
        print(f'  stride             {r["stride"]}')
        print(f'  volume             {r["volume"]}')
        print(f'  bytes_f32          {r["bytes_f32"]}')
        print(f'  bytes_f64          {r["bytes_f64"]}')
        print(f'  is_contiguous      {r["is_contiguous"]}')
        if 'coalesced_shape' in r:
            print(f'  coalesced_shape    {r["coalesced_shape"]}')
            print(f'  coalesced_stride   {r["coalesced_stride"]}')

    elif args.command == 'config-search':
        r = config_search(args.gpu, args.m, args.n, args.k, args.max_smem_kb, args.dtype, args.num_stages)
        print(f'GEMM 自动调优配置空间 ({r["gpu"]}, {args.m}×{args.n}×{args.k}, {args.dtype}, stages={r["num_stages"]})')
        print(f'  max_smem_kb           {r["max_smem_kb"]} KiB')
        print(f'  theoretical_configs   {r["theoretical_configs"]}')
        print(f'  valid_configs         {r["valid_configs"]}')
        print(f'  filter_ratio          {r["filter_ratio"]:.1%}')
        if r['sample_configs']:
            print('  sample_configs (前 5 个):')
            for cfg in r['sample_configs']:
                print(f'    block({cfg["block_m"]}x{cfg["block_n"]}x{cfg["block_k"]}) '
                      f'smem={cfg["smem_kb"]:.1f} KiB '
                      f'blocks={cfg["total_blocks"]} '
                      f'k_iter={cfg["k_iterations"]}')

    elif args.command == 'swizzle':
        r = swizzle_analysis(args.dtype, args.swizzle_bits, args.tile_dim)
        print(f'CuTe Swizzle 32-Bank 冲突分析 ({r["tile_dim"]}×{r["tile_dim"]}, {r["dtype"]})')
        print(f'  硬件规格              {r["shared_memory_banks"]} banks × {r["bytes_per_bank"]} B (128 B/周期)')
        print(f'  Swizzle 映射          {r["swizzle_params"]}')
        print(f'  无 Swizzle 冲突路数   行 {r["baseline_row_ways"]}-way / 列 {r["baseline_col_ways"]}-way')
        print(f'  Swizzle 后冲突路数    行 {r["swizzled_row_ways"]}-way / 列 {r["swizzled_col_ways"]}-way')
        print(f'  列访问冲突路数降幅    {r["conflict_reduction_pct"]:.1f}%')

    else:
        parser.print_help()


if __name__ == '__main__':
    main()
