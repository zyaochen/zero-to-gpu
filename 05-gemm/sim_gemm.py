"""GEMM 分块与访存模式模拟器：计算朴素到分块 GEMM 各阶段的访存、强度和瓶颈。

对应 GPU-05 第 1 到 8 章。核心问题：
1. 朴素 GEMM 需要从全局内存读多少次（强度 0.25 FLOP/B）
2. 块分块（BM×BN）怎样把显存读量降到 dtype_bytes × MNK × (1/BN + 1/BM)
3. 线程分块（TM×TN）怎样把每次乘加的共享内存读次数降到 (TM + TN) / (TM × TN)
4. FP32 CUDA core（H100 67 TFLOPS, 拐点 20）与 BF16 Tensor Core（989 TFLOPS, 拐点 295）的天花板区分

公式依据（GPU-05 第 1-3 章）：
  总浮点运算        = 2 × M × N × K
  理论访存下限      = dtype_bytes × (M×K + K×N + M×N)（每元素只读/写一次）
  朴素全局访存      = dtype_bytes × (2×M×N×K + M×N)
  分块全局访存      = dtype_bytes × (ceil(N/BN)×M×K + ceil(M/BM)×K×N + M×N)
  线程分块每乘加读  = (TM + TN) / (TM × TN) 次共享内存读

用法：
  python3 sim_gemm.py naive --m 4096 --n 4096 --k 4096
  python3 sim_gemm.py blocked --m 4096 --n 4096 --k 4096 --bm 128 --bn 128 --bk 8
  python3 sim_gemm.py thread-tile --m 4096 --n 4096 --k 4096
  python3 sim_gemm.py intensity --m 4096 --n 4096 --k 4096 --gpu h100-sxm
"""
import argparse
import math
import os
import sys
from dataclasses import dataclass
from typing import Tuple

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))
from specs import GPUS, get  # noqa: E402

# Hopper (H100) 共享内存上限（NVIDIA Hopper Tuning Guide）
SMEM_PER_SM = 228 * 1024            # 228 KiB / SM
SMEM_PER_BLOCK_DEFAULT = 48 * 1024  # 48 KiB 静态默认上限
SMEM_PER_BLOCK_OPTIN = 227 * 1024   # 227 KiB 单 block 动态 opt-in 上限
MAX_REGS_PER_THREAD = 255           # 每线程寄存器硬上限

# CUDA Core FP32 峰值（TFLOPS），来源 NVIDIA 官方规格页
FP32_PEAK_TFLOPS = {
    'a100-sxm': 19.5,
    'h100-sxm': 67.0,
    'h800': 67.0,
    'b200': 75.0,
    'gb200': 80.0,
}


@dataclass
class GEMMState:
    """单个 GEMM 的计算与访存状态。"""
    m: int
    n: int
    k: int
    dtype_bytes: int = 4  # FP32 默认 4 字节，BF16 为 2 字节

    def flops(self) -> int:
        """GEMM 总浮点运算数 = 2MNK。"""
        return 2 * self.m * self.n * self.k

    def min_gbytes(self) -> Tuple[float, str]:
        """理论访存下限：A、B 各读 1 次，C 写 1 次。返回（MB，描述）。"""
        a_bytes = self.m * self.k * self.dtype_bytes
        b_bytes = self.k * self.n * self.dtype_bytes
        c_bytes = self.m * self.n * self.dtype_bytes
        total = a_bytes + b_bytes + c_bytes
        return total / 1e6, f'A[{self.m}x{self.k}] + B[{self.k}x{self.n}] + C[{self.m}x{self.n}]（每元素只读/写一次）'

    def naive_gbytes(self) -> Tuple[float, str]:
        """朴素 GEMM：每个输出 C[i,j] 沿 K 读一整行 A 和一整列 B（无缓存复用）。返回（MB，描述）。"""
        a_reads = self.m * self.n * self.k * self.dtype_bytes
        b_reads = self.m * self.n * self.k * self.dtype_bytes
        c_writes = self.m * self.n * self.dtype_bytes
        total = a_reads + b_reads + c_writes
        return total / 1e6, '无片上复用，每个 C[i,j] 沿全 K 读 A、B'

    def blocked_gbytes(self, block_m: int, block_n: int, block_k: int) -> Tuple[float, str]:
        """块分块 GEMM 的实际全局内存流量（不计 L2 缓存命中）。

        输出 C 切成 num_tiles_m × num_tiles_n 个 BM×BN 子块：
          - A 的每一行片被同一行上的 num_tiles_n 个子块各读 1 次：num_tiles_n × M × K × dtype_bytes
          - B 的每一列片被同一列上的 num_tiles_m 个子块各读 1 次：num_tiles_m × K × N × dtype_bytes
          - C 写回 1 次：M × N × dtype_bytes
        当 M、N 为 BM、BN 整数倍时，A+B 读量 = dtype_bytes × MNK × (1/BN + 1/BM)。
        """
        num_tiles_m = math.ceil(self.m / block_m)
        num_tiles_n = math.ceil(self.n / block_n)
        num_k_tiles = math.ceil(self.k / block_k)

        a_reads = num_tiles_n * self.m * self.k * self.dtype_bytes
        b_reads = num_tiles_m * self.k * self.n * self.dtype_bytes
        c_writes = self.m * self.n * self.dtype_bytes
        total = a_reads + b_reads + c_writes

        desc = (f'网格 {num_tiles_m}×{num_tiles_n} blocks，沿 K 走 {num_k_tiles} 段 (BK={block_k})；'
                f'A 读 {num_tiles_n} 遍 ({a_reads/1e6:.1f} MB)，'
                f'B 读 {num_tiles_m} 遍 ({b_reads/1e6:.1f} MB)，C 写 {c_writes/1e6:.1f} MB')
        return total / 1e6, desc

    def thread_tile_reduction(
        self,
        thread_m: int,
        thread_n: int,
        block_k: int = 8,
        use_optin: bool = True,
    ) -> Tuple[float, str]:
        """线程分块（TM×TN）的共享内存-到-寄存器复用指标。

        每步沿 K 读 TM 个 A 和 TN 个 B（共 (TM+TN)*dtype_bytes 字节），
        做 TM×TN 次乘加（2*TM*TN FLOP）：
          - 每次乘加对应共享内存读次数 = (TM + TN) / (TM × TN)
          - 片上算术强度 = 2 × TM × TN / ((TM + TN) × dtype_bytes) FLOP/B

        返回：（片上算术强度 FLOP/B，描述）；超共享内存或寄存器上限时返回 0。
        """
        block_m = min(128, self.m)
        block_n = min(128, self.n)

        shmem_limit_bytes = SMEM_PER_BLOCK_OPTIN if use_optin else SMEM_PER_BLOCK_DEFAULT
        shmem_used = (block_m + block_n) * block_k * self.dtype_bytes
        limit_name = 'opt-in 227 KB' if use_optin else 'default 48 KB'

        if shmem_used > shmem_limit_bytes:
            return 0.0, f'超过共享内存 {limit_name}：{shmem_used/1024:.1f} KB > {shmem_limit_bytes/1024:.1f} KB'

        accum_regs = thread_m * thread_n
        if accum_regs > MAX_REGS_PER_THREAD:
            return 0.0, f'累加器寄存器 {accum_regs} 超过每线程硬上限 {MAX_REGS_PER_THREAD}'

        reads_per_fma = (thread_m + thread_n) / (thread_m * thread_n)
        smem_intensity = (2.0 * thread_m * thread_n) / ((thread_m + thread_n) * self.dtype_bytes)

        desc = (f'TM×TN={thread_m}×{thread_n}，每步读 {thread_m + thread_n} 做 {thread_m * thread_n} 次乘加，'
                f'每乘加读 SMEM {reads_per_fma:.3f} 次，单缓冲 SMEM {shmem_used/1024:.1f} KB（{limit_name}）')
        return smem_intensity, desc


def peak_tflops_for_dtype(gpu_name: str, dtype_bytes: int) -> Tuple[float, str]:
    """根据精度返回对应的执行路径峰值（FP32 -> CUDA core；BF16 -> Tensor Core）。"""
    gpu = get(gpu_name)
    if dtype_bytes == 4:
        fp32_peak = FP32_PEAK_TFLOPS.get(gpu_name, 0.0)
        if fp32_peak > 0:
            return fp32_peak, 'FP32 CUDA Core'
        raise SystemExit(f'{gpu_name} 未配置 FP32 CUDA Core 峰值')
    elif dtype_bytes == 2:
        return gpu.bf16_tflops, 'BF16 Tensor Core（稠密）'
    else:
        return gpu.fp8_tflops, 'FP8 Tensor Core（稠密）'


def cmd_naive(args):
    """子命令：朴素 GEMM（无优化）。"""
    state = GEMMState(args.m, args.n, args.k, args.dtype_bytes)
    flops = state.flops()
    min_bytes, min_desc = state.min_gbytes()
    naive_bytes, naive_desc = state.naive_gbytes()

    print(f'{"朴素 GEMM":16} {"M×N×K":>16}  {"浮点运算":>17}  {"理论下限 MB":>12}  {"朴素访存 MB":>12}')
    print('-' * 85)
    shape = f'{state.m}x{state.n}x{state.k}'
    print(f'{"矩阵尺寸":16} {shape:>16}  {flops:17,.0f}  {min_bytes:12.1f}  {naive_bytes:12.1f}')
    print(f'\n理论下限：{min_desc}')
    print(f'朴素访存：{naive_desc}')
    print(f'\n算术强度（理论下限）：{flops / (min_bytes * 1e6):.2f} FLOP/字节')
    print(f'算术强度（朴素实现）：{flops / (naive_bytes * 1e6):.2f} FLOP/字节')


def cmd_blocked(args):
    """子命令：分块 GEMM（block tile 实际 HBM 流量）。"""
    state = GEMMState(args.m, args.n, args.k, args.dtype_bytes)
    flops = state.flops()
    min_bytes, _ = state.min_gbytes()
    naive_bytes, _ = state.naive_gbytes()
    blocked_bytes, desc = state.blocked_gbytes(args.bm, args.bn, args.bk)
    intensity = flops / (blocked_bytes * 1e6)

    print(f'{"分块 GEMM":14} {"M×N×K":>16}  {"BM×BN×BK":>12}  {"实际访存 MB":>12}  {"强度 FLOP/B":>12}')
    print('-' * 76)
    shape = f'{state.m}x{state.n}x{state.k}'
    tile = f'{args.bm}x{args.bn}x{args.bk}'
    print(f'{"分块参数":14} {shape:>16}  {tile:>12}  {blocked_bytes:12.1f}  {intensity:12.2f}')
    print(f'\n分块描述：{desc}')

    num_blocks_m = math.ceil(state.m / args.bm)
    num_blocks_n = math.ceil(state.n / args.bn)
    print(f'Block 布局：{num_blocks_m} × {num_blocks_n} = {num_blocks_m * num_blocks_n} blocks')
    print(f'相对朴素削减：{naive_bytes / blocked_bytes:.1f}x（朴素 {naive_bytes:.1f} MB → 分块 {blocked_bytes:.1f} MB）')
    print(f'相对理论下限：{blocked_bytes / min_bytes:.1f}x（下限 {min_bytes:.1f} MB，L2 缓存可进一步压低）')


def cmd_thread_tile(args):
    """子命令：线程分块对共享内存读次数的影响。"""
    state = GEMMState(args.m, args.n, args.k, args.dtype_bytes)

    print(f'{"TM×TN":>8}  {"每步SMEM读":>10}  {"每步乘加":>8}  {"每次乘加读SMEM":>14}  {"SMEM强度 FLOP/B":>16}  {"累加寄存器":>10}')
    print('-' * 78)

    configs = [(1, 1), (2, 2), (4, 4), (8, 1), (8, 4), (8, 8), (16, 8)]
    for tm, tn in configs:
        smem_intensity, _ = state.thread_tile_reduction(tm, tn, args.bk)
        reads = tm + tn
        fmas = tm * tn
        reads_per_fma = reads / fmas
        print(f'{f"{tm}×{tn}":>8}  {reads:10d}  {fmas:8d}  {reads_per_fma:14.3f}  {smem_intensity:16.2f}  {fmas:10d}')

    print('\n说明：每乘加读共享内存次数 = (TM + TN) / (TM × TN)，8×8 相对 1×1 降为 1/8（2.000 → 0.250）')
    print(f'约束：每线程寄存器硬上限 {MAX_REGS_PER_THREAD} 个 32-bit 寄存器，超限将溢出到 local memory')


def cmd_intensity(args):
    """子命令：不同分块大小下的算术强度与 Roofline 瓶颈分析。"""
    state = GEMMState(args.m, args.n, args.k, args.dtype_bytes)
    gpu = get(args.gpu)
    peak_tflops, path_label = peak_tflops_for_dtype(args.gpu, args.dtype_bytes)
    bw_tbs = gpu.hbm_tbs
    ridge = peak_tflops / bw_tbs
    flops = state.flops()
    compute_floor_ms = flops / (peak_tflops * 1e12) * 1e3

    print(f'算术强度分析 | GPU: {gpu.name} | 路径: {path_label}')
    print(f'  峰值: {peak_tflops:.1f} TFLOPS，HBM 带宽: {bw_tbs:.2f} TB/s，拐点: {ridge:.1f} FLOP/B，计算下限: {compute_floor_ms:.2f} ms')
    print('-' * 90)
    print(f'{"分块配置":<24} {"HBM 访存 MB":>14} {"搬运耗时 ms":>12} {"算术强度":>12} {"瓶颈":>10}')
    print('-' * 90)

    configs = [
        (1, 1, 1, '朴素（无分块）'),
        (32, 32, 8, '块分块 32×32'),
        (64, 64, 8, '块分块 64×64'),
        (128, 128, 8, '块分块 128×128'),
        (256, 128, 8, '块分块 256×128'),
    ]

    for bm, bn, bk, label in configs:
        if bm > state.m or bn > state.n or bk > state.k:
            continue
        bytes_mb, _ = state.blocked_gbytes(bm, bn, bk)
        mem_ms = (bytes_mb * 1e6) / (bw_tbs * 1e12) * 1e3
        intensity = flops / (bytes_mb * 1e6)
        bound = '算力' if intensity >= ridge else '带宽'
        print(f'{label:<24} {bytes_mb:14.1f} {mem_ms:12.2f} {intensity:12.2f} {bound:>10}')

    min_mb, _ = state.min_gbytes()
    min_mem_ms = (min_mb * 1e6) / (bw_tbs * 1e12) * 1e3
    min_intensity = flops / (min_mb * 1e6)
    print(f'{"理论下限（每元素一次）":<24} {min_mb:14.1f} {min_mem_ms:12.3f} {min_intensity:12.2f} {"下限":>10}')


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest='cmd', help='子命令')

    p_naive = subparsers.add_parser('naive', help='朴素 GEMM（无优化）')
    p_naive.add_argument('--m', type=int, default=4096)
    p_naive.add_argument('--n', type=int, default=4096)
    p_naive.add_argument('--k', type=int, default=4096)
    p_naive.add_argument('--dtype-bytes', type=int, default=4, help='数据类型字节数（4=FP32, 2=BF16）')
    p_naive.set_defaults(func=cmd_naive)

    p_blocked = subparsers.add_parser('blocked', help='分块 GEMM（block tile 实际访存）')
    p_blocked.add_argument('--m', type=int, default=4096)
    p_blocked.add_argument('--n', type=int, default=4096)
    p_blocked.add_argument('--k', type=int, default=4096)
    p_blocked.add_argument('--bm', type=int, default=128)
    p_blocked.add_argument('--bn', type=int, default=128)
    p_blocked.add_argument('--bk', type=int, default=8)
    p_blocked.add_argument('--dtype-bytes', type=int, default=4)
    p_blocked.set_defaults(func=cmd_blocked)

    p_thread = subparsers.add_parser('thread-tile', help='线程分块（共享内存读次数分析）')
    p_thread.add_argument('--m', type=int, default=4096)
    p_thread.add_argument('--n', type=int, default=4096)
    p_thread.add_argument('--k', type=int, default=4096)
    p_thread.add_argument('--bk', type=int, default=8)
    p_thread.add_argument('--dtype-bytes', type=int, default=4)
    p_thread.set_defaults(func=cmd_thread_tile)

    p_intensity = subparsers.add_parser('intensity', help='算术强度与 Roofline 瓶颈分析')
    p_intensity.add_argument('--m', type=int, default=4096)
    p_intensity.add_argument('--n', type=int, default=4096)
    p_intensity.add_argument('--k', type=int, default=4096)
    p_intensity.add_argument('--gpu', type=str, default='h100-sxm')
    p_intensity.add_argument('--dtype-bytes', type=int, default=4, help='4=FP32 CUDA Core, 2=BF16 Tensor Core')
    p_intensity.set_defaults(func=cmd_intensity)

    args = parser.parse_args()
    if hasattr(args, 'func'):
        args.func(args)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
