"""Triton Autotune 与持久化 kernel（CPU 估算）。对应 GPU-07 第 3-4 章。

核心指标与真实硬件约束：
  1. 共享内存上限（NVIDIA Compute Capability）：
       - 静态默认：48 KiB/block
       - RTX 4090 (CC 8.9)：99 KiB/block opt-in（100 KiB/SM）
       - A100 (CC 8.0)：163 KiB/block opt-in（164 KiB/SM）
       - H100 (CC 9.0)：227 KiB/block opt-in（228 KiB/SM）
  2. 持久化 kernel 网格：只启动 min(num_sms, tiles_m × tiles_n) 个常驻线程块，
     每个线程块在片上循环领取多个输出瓦片（H100 132 SM 处理 4096 瓦片 -> 网格缩减 31.03x）。
  3. Autotune 过滤：按目标 GPU 真实 opt-in SMEM 上限过滤全部候选配置（不做人为截断）。

子命令：
  smem-usage      瓦片大小与缓冲级数 -> 共享内存用量与各卡适配情况
  persistent-grid 持久化 kernel 网格大小（min(SM, tiles)）与每 SM 领取瓦片数
  autotune-sweep  给定 GPU 真实 SMEM 上限下的候选配置过滤
  reset-to-zero   原地累加矩阵清零的 HBM 带宽耗时估算

用法：
  python3 sim_autotune.py smem-usage --block-m 128 --block-n 128 --block-k 32 --dtype f32
  python3 sim_autotune.py persistent-grid --gpu h100-sxm --m 4096 --n 4096 --k 4096 --block-m 64 --block-n 64
  python3 sim_autotune.py autotune-sweep --gpu h100-sxm --m 4096 --n 4096 --k 4096
  python3 sim_autotune.py reset-to-zero --gpu h100-sxm --m 4096 --n 4096
"""
import argparse
import math
import os
import sys
from typing import Dict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from specs import GPUS, get  # noqa: E402
from sim_dsl import DTYPE_BYTES, SMEM_OPTIN_KB, SMEM_STATIC_DEFAULT_KB, gpu_smem_optin_kb  # noqa: E402

SMEM_RTX4090_OPTIN_KB = 99
SMEM_A100_OPTIN_KB = 163
SMEM_H100_OPTIN_KB = 227
CUDA_SMEM_RESERVED_BYTES = 1024  # CUDA 每 block 保留 1 KiB


def smem_usage(block_m: int, block_n: int, block_k: int, dtype: str, num_stages: int = 2) -> Dict:
    """计算矩阵乘 kernel 多级缓冲共享内存用量（含 1 KiB CUDA 保留），并校验各卡上限。"""
    dtype_bytes = DTYPE_BYTES[dtype]
    smem_a = num_stages * block_m * block_k * dtype_bytes
    smem_b = num_stages * block_k * block_n * dtype_bytes
    subtotal = smem_a + smem_b
    total_bytes = subtotal + CUDA_SMEM_RESERVED_BYTES
    total_kb = total_bytes / 1024.0

    return {
        'block_m': block_m,
        'block_n': block_n,
        'block_k': block_k,
        'dtype': dtype,
        'dtype_bytes': dtype_bytes,
        'num_stages': num_stages,
        'smem_a_bytes': smem_a,
        'smem_b_bytes': smem_b,
        'smem_subtotal': subtotal,
        'reserved_bytes': CUDA_SMEM_RESERVED_BYTES,
        'total_bytes': total_bytes,
        'total_kb': total_kb,
        'fits_static_48kb': total_bytes <= SMEM_STATIC_DEFAULT_KB * 1024,
        'fits_rtx4090_99kb': total_bytes <= SMEM_RTX4090_OPTIN_KB * 1024,
        'fits_a100_163kb': total_bytes <= SMEM_A100_OPTIN_KB * 1024,
        'fits_h100_227kb': total_bytes <= SMEM_H100_OPTIN_KB * 1024,
    }


def persistent_grid(
    m: int,
    n: int,
    k: int,
    block_m: int,
    block_n: int,
    gpu_name: str = 'h100-sxm',
    num_sms: int = None,
) -> Dict:
    """持久化 kernel 网格分析：启动 min(num_sms, tiles_m × tiles_n) 个常驻线程块。"""
    gpu = get(gpu_name)
    if num_sms is None:
        num_sms = gpu.sm if gpu.sm > 0 else 132

    tiles_m = math.ceil(m / block_m)
    tiles_n = math.ceil(n / block_n)
    traditional_blocks = tiles_m * tiles_n
    persistent_blocks = min(num_sms, traditional_blocks)
    tiles_per_sm_max = math.ceil(traditional_blocks / persistent_blocks) if persistent_blocks > 0 else 0
    reduction_ratio = traditional_blocks / persistent_blocks if persistent_blocks > 0 else 1.0

    return {
        'gpu': gpu.name,
        'num_sms': num_sms,
        'm': m, 'n': n, 'k': k,
        'block_m': block_m,
        'block_n': block_n,
        'tiles_m': tiles_m,
        'tiles_n': tiles_n,
        'traditional_grid_blocks': traditional_blocks,
        'persistent_grid_blocks': persistent_blocks,
        'tiles_per_sm_max': tiles_per_sm_max,
        'grid_reduction_ratio': reduction_ratio,
    }


def autotune_sweep(
    gpu_name: str,
    m: int,
    n: int,
    k: int,
    block_k: int = 64,
    dtype: str = 'bf16',
    max_smem_kb: int = None,
) -> Dict:
    """在目标 GPU 的真实 opt-in SMEM 上限下过滤全部 54 个候选配置（BM×BN×stages×warps）。"""
    key = gpu_name.lower()
    if key in GPUS:
        gpu_display = get(key).name
    elif key in SMEM_OPTIN_KB:
        gpu_display = f'{gpu_name} (SMEM {SMEM_OPTIN_KB[key]} KiB)'
    else:
        gpu_display = get(gpu_name).name  # 触发明确报错
    if max_smem_kb is None:
        max_smem_kb = gpu_smem_optin_kb(gpu_name)
    max_smem_bytes = max_smem_kb * 1024
    dtype_bytes = DTYPE_BYTES[dtype]

    block_ms = [64, 128, 256]
    block_ns = [64, 128, 256]
    num_stages_list = [3, 4, 5]
    num_warps_list = [4, 8]

    all_configs = []
    valid_configs = []
    for bm in block_ms:
        for bn in block_ns:
            for stages in num_stages_list:
                for warps in num_warps_list:
                    smem_per_stage = (bm * block_k + block_k * bn) * dtype_bytes
                    total_smem = stages * smem_per_stage + CUDA_SMEM_RESERVED_BYTES
                    cfg = {
                        'block_m': bm,
                        'block_n': bn,
                        'block_k': block_k,
                        'num_stages': stages,
                        'num_warps': warps,
                        'smem_kb': total_smem / 1024.0,
                    }
                    all_configs.append(cfg)
                    if total_smem <= max_smem_bytes:
                        valid_configs.append(cfg)

    max_candidate_kb = max(c['smem_kb'] for c in all_configs)
    return {
        'gpu': gpu_display,
        'm': m, 'n': n, 'k': k,
        'dtype': dtype,
        'block_k': block_k,
        'max_smem_kb': max_smem_kb,
        'max_candidate_smem_kb': max_candidate_kb,
        'all_candidate_configs': len(all_configs),
        'valid_configs_count': len(valid_configs),
        'filter_ratio': len(valid_configs) / len(all_configs) if all_configs else 0.0,
        'sample_valid_configs': valid_configs[:5],
    }


def reset_to_zero_cost(m: int, n: int, gpu_name: str = 'h100-sxm', threads_per_block: int = 128) -> Dict:
    """原地累加输出矩阵清零（reset_to_zero）的 HBM 写带宽耗时估算。"""
    gpu = get(gpu_name)
    dtype_bytes = 4  # FP32 accumulator output
    total_elements = m * n
    total_bytes = total_elements * dtype_bytes
    num_blocks = math.ceil(total_elements / threads_per_block)
    time_us = total_bytes / (gpu.hbm_tbs * 1e12) * 1e6

    return {
        'gpu': gpu.name,
        'm': m, 'n': n,
        'total_elements': total_elements,
        'total_bytes': total_bytes,
        'dtype_bytes': dtype_bytes,
        'num_blocks_needed': num_blocks,
        'time_us': time_us,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest='command')

    p_smem = subparsers.add_parser('smem-usage', help='共享内存用量与各卡上限校验')
    p_smem.add_argument('--block-m', type=int, default=128)
    p_smem.add_argument('--block-n', type=int, default=128)
    p_smem.add_argument('--block-k', type=int, default=32)
    p_smem.add_argument('--num-stages', type=int, default=2)
    p_smem.add_argument('--dtype', type=str, default='f32', choices=list(DTYPE_BYTES))

    p_persist = subparsers.add_parser('persistent-grid', help='持久化 kernel 网格分析')
    p_persist.add_argument('--gpu', type=str, default='h100-sxm')
    p_persist.add_argument('--m', type=int, default=4096)
    p_persist.add_argument('--n', type=int, default=4096)
    p_persist.add_argument('--k', type=int, default=4096)
    p_persist.add_argument('--block-m', type=int, default=64)
    p_persist.add_argument('--block-n', type=int, default=64)

    p_autotune = subparsers.add_parser('autotune-sweep', help='真实 SMEM 上限下的配置过滤')
    p_autotune.add_argument('--gpu', type=str, default='h100-sxm')
    p_autotune.add_argument('--m', type=int, default=4096)
    p_autotune.add_argument('--n', type=int, default=4096)
    p_autotune.add_argument('--k', type=int, default=4096)
    p_autotune.add_argument('--block-k', type=int, default=64)
    p_autotune.add_argument('--dtype', type=str, default='bf16', choices=list(DTYPE_BYTES))
    p_autotune.add_argument('--max-smem-kb', type=int, default=None)

    p_reset = subparsers.add_parser('reset-to-zero', help='原地累加清零成本')
    p_reset.add_argument('--gpu', type=str, default='h100-sxm')
    p_reset.add_argument('--m', type=int, default=4096)
    p_reset.add_argument('--n', type=int, default=4096)

    args = parser.parse_args()

    if args.command == 'smem-usage':
        r = smem_usage(args.block_m, args.block_n, args.block_k, args.dtype, args.num_stages)
        print('共享内存用量分析')
        print(f'  tile (BM×BN×BK)      {r["block_m"]}×{r["block_n"]}×{r["block_k"]} ({r["dtype"]}, stages={r["num_stages"]})')
        print(f'  smem_a_bytes         {r["smem_a_bytes"]} ({r["smem_a_bytes"]/1024:.1f} KiB)')
        print(f'  smem_b_bytes         {r["smem_b_bytes"]} ({r["smem_b_bytes"]/1024:.1f} KiB)')
        print(f'  CUDA reserved        {r["reserved_bytes"]} (1.0 KiB)')
        print(f'  total_kb             {r["total_kb"]:.1f} KiB')
        print(f'  fits_static_48kb     {r["fits_static_48kb"]}')
        print(f'  fits_rtx4090_99kb    {r["fits_rtx4090_99kb"]}')
        print(f'  fits_a100_163kb      {r["fits_a100_163kb"]}')
        print(f'  fits_h100_227kb      {r["fits_h100_227kb"]}')

    elif args.command == 'persistent-grid':
        r = persistent_grid(args.m, args.n, args.k, args.block_m, args.block_n, args.gpu)
        print(f'持久化 Kernel 网格分析 ({r["gpu"]}, SM={r["num_sms"]}, {args.m}×{args.n}×{args.k})')
        print(f'  输出瓦片网格               {r["tiles_m"]}×{r["tiles_n"]} = {r["traditional_grid_blocks"]} blocks')
        print(f'  持久化启动块数             {r["persistent_grid_blocks"]} blocks (min(SM, tiles))')
        print(f'  每 SM 最多处理瓦片数       {r["tiles_per_sm_max"]}')
        print(f'  网格缩减倍数               {r["grid_reduction_ratio"]:.2f}x')

    elif args.command == 'autotune-sweep':
        r = autotune_sweep(args.gpu, args.m, args.n, args.k, args.block_k, args.dtype, args.max_smem_kb)
        print(f'Autotune 配置扫描 ({r["gpu"]}, {args.m}×{args.n}×{args.k}, {r["dtype"]}, BK={r["block_k"]})')
        print(f'  max_smem_kb            {r["max_smem_kb"]} KiB (最大候选 {r["max_candidate_smem_kb"]:.0f} KiB)')
        print(f'  all_candidate_configs  {r["all_candidate_configs"]}')
        print(f'  valid_configs_count    {r["valid_configs_count"]}')
        print(f'  filter_ratio           {r["filter_ratio"]:.1%}')
        if r['sample_valid_configs']:
            print('  sample_valid_configs (前 5 个):')
            for cfg in r['sample_valid_configs']:
                print(f'    BM={cfg["block_m"]:3d} BN={cfg["block_n"]:3d} BK={cfg["block_k"]} '
                      f'stages={cfg["num_stages"]} warps={cfg["num_warps"]} '
                      f'smem={cfg["smem_kb"]:.1f} KiB')

    elif args.command == 'reset-to-zero':
        r = reset_to_zero_cost(args.m, args.n, args.gpu)
        print(f'Reset-to-zero 成本分析 ({r["gpu"]}, {args.m}×{args.n} FP32)')
        print(f'  total_bytes           {r["total_bytes"]} ({r["total_bytes"]/1e6:.2f} MB)')
        print(f'  num_blocks_needed     {r["num_blocks_needed"]}')
        print(f'  time_us               {r["time_us"]:.2f} μs')

    else:
        parser.print_help()


if __name__ == '__main__':
    main()
