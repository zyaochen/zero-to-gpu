"""GPU 内存访问模式模拟器：sector 合并、bank 冲突、转置与归约七步。
对应 GPU-04 第 1 至 7 章。

核心原理：
- 全局内存：按 32 字节 sector 事务搬运；warp 的 32 个线程访问的实际 sector 数等于
  被触及的 32 字节对齐段的去重个数（连续对齐 float 为 4，错位 4B 为 5，步长 2 为 8，步长 >= 8 为 32）。
- 共享内存：32 个 bank，每 bank 每周期 32 位（4 字节），步长为 s 时冲突路数 = gcd(s, 32)。
- 转置：Harris (2013) M2050 / K20c 实测（naive -> coalesced -> no_bank_conflicts，达拷贝的 ~95%）。
- 归约：Harris (2007) G80 4M int 七步实测（2.083 -> 62.671 GB/s，累计 30.04x，达理论 86.4 GB/s 的 72.5%）。

子命令：
  coalesce  矩阵读写模式的 sector 数与利用率
  bank      共享内存 bank 冲突路数（按步长）
  transpose Harris 转置从朴素到消冲突的带宽与耗时
  reduce    Harris 归约七步的带宽、耗时与加速比

用法：
  python3 sim_memory.py coalesce --pattern row --m 128 --n 32 --stride 1
  python3 sim_memory.py coalesce --pattern col --m 128 --n 32 --stride 1
  python3 sim_memory.py bank --stride 32
  python3 sim_memory.py transpose --m 4096 --n 4096
  python3 sim_memory.py reduce --n 4194304 --dtype fp32

数字取自：
  [1] NVIDIA CUDA Programming Guide: Global Memory & Shared Memory
  [2] Harris (2013): An Efficient Matrix Transpose in CUDA C/C++ (M2050 & K20c)
  [3] Harris (2007): Optimizing Parallel Reduction in CUDA (G80, 4M int, 86.4 GB/s)
"""
import argparse
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))
from specs import get  # noqa: E402

WARP_SIZE = 32
WARP_THREADS = 32
SECTOR_SIZE = 32      # 全局内存事务粒度：32 字节
SHARED_BANKS = 32     # 共享内存 bank 数（Fermi 及以后）
SHARED_BANK_WIDTH = 4  # 每 bank 每周期 4 字节（32 位字）

# Harris (2013) 矩阵转置公开实测（GB/s，ECC 开）
HARRIS_TRANSPOSE = {
    'm2050': {
        'label': 'Tesla M2050 (Harris 2013 实测)',
        'copy': 105.2,
        'copy_smem': 104.6,
        'naive': 18.8,
        'coalesced': 51.3,
        'no_bank_conflicts': 99.5,
    },
    'k20c': {
        'label': 'Tesla K20c (Harris 2013 实测)',
        'copy': 136.0,
        'copy_smem': 152.3,
        'naive': 55.3,
        'coalesced': 97.6,
        'no_bank_conflicts': 144.3,
    },
}

# Harris (2007) 并行归约七步公开实测（G80，4M int32，理论带宽 86.4 GB/s）
G80_THEORETICAL_GBS = 86.4
HARRIS_REDUCE_STAGES = [
    ('stage1', '交错寻址 + 分支发散', 2.083),
    ('stage2', '交错寻址 + bank 冲突', 4.854),
    ('stage3', '顺序寻址（消冲突）', 9.741),
    ('stage4', '加载时先加一次', 17.377),
    ('stage5', '展开最后一个 warp', 31.289),
    ('stage6', '完全展开循环', 43.996),
    ('stage7', '每线程累加多个元素', 62.671),
]
HARRIS_REDUCE_BY_KEY = {k: (desc, bw) for k, desc, bw in HARRIS_REDUCE_STAGES}


def coalesce_sectors(addresses, elem_bytes=4):
    """计算 warp 内所有地址触及的独立 32 字节 sector 数。

    每个线程访问 [addr, addr + elem_bytes)，对齐到 32 字节段后去重计数。
    """
    if not addresses:
        return 0
    touched = set()
    for addr in addresses:
        first_sector = addr // SECTOR_SIZE
        last_sector = (addr + elem_bytes - 1) // SECTOR_SIZE
        for sec in range(first_sector, last_sector + 1):
            touched.add(sec)
    return len(touched)


def coalesce_utilization(pattern, m, n, stride=1, offset_bytes=0, elem_bytes=4):
    """计算单个 warp（32 线程）在不同访问模式下的 sector 搬运量与利用率。

    Args:
        pattern: 'row' 按行、'col' 按列、'diagonal' 对角线
        m, n: 矩阵维度（行主序，行宽 n）
        stride: 访存步长（元素数）
        offset_bytes: 基地址偏移（字节，默认 0 表示 32B 对齐）
        elem_bytes: 元素字节数（默认 4，对应 float32）

    Returns:
        (有效字节数, 实际搬运字节数, 利用率 %)
    """
    useful_bytes = WARP_THREADS * elem_bytes

    if pattern == 'row':
        addresses = [offset_bytes + i * stride * elem_bytes for i in range(WARP_THREADS)]
    elif pattern == 'col':
        addresses = [offset_bytes + i * n * stride * elem_bytes for i in range(WARP_THREADS)]
    elif pattern == 'diagonal':
        addresses = [offset_bytes + i * (n + 1) * stride * elem_bytes for i in range(WARP_THREADS)]
    else:
        raise ValueError(f'未知模式 {pattern}')

    sectors = coalesce_sectors(addresses, elem_bytes=elem_bytes)
    transferred_bytes = sectors * SECTOR_SIZE
    utilization = (useful_bytes / transferred_bytes) * 100.0 if transferred_bytes > 0 else 0.0

    return useful_bytes, transferred_bytes, utilization


def bank_conflicts(stride, tile_size=32):
    """共享内存 32 位字访问的 bank 冲突路数 = gcd(步长, 32)。

    步长 1 或 33：1（无冲突）；步长 16：16 路；步长 32：32 路（最坏）。
    """
    if stride == 0:
        # 所有线程读同一字触发广播（broadcast），无冲突
        return 1
    return math.gcd(abs(stride), SHARED_BANKS)


def transpose_bandwidth_estimate(m, n, tile_size=32, optimization='naive', gpu='m2050'):
    """Harris 矩阵转置的有效带宽（GB/s）与耗时（μs）。

    转置总数据量 = 2 * M * N * 4 字节（读输入 + 写输出）。
    optimization 取值：
      - 'copy': 同卡直接拷贝（参照天花板）
      - 'naive': 按行读、按列写（写不合并）
      - 'coalesced': 经共享内存 tile[32][32] 合并读写（32 路 bank 冲突）
      - 'no_bank_conflicts'（别名 'shared_padded' / 'xor_swizzle'）: 补一列 tile[32][33] 或 XOR swizzle 消冲突

    gpu 取值：'m2050' / 'k20c'（Harris 2013 实测），或 common/specs.py 中的型号（按 M2050 相对 copy 比例推算）。
    """
    alias = {
        'shared_padded': 'no_bank_conflicts',
        'xor_swizzle': 'no_bank_conflicts',
    }
    opt = alias.get(optimization, optimization)
    if opt not in ('copy', 'naive', 'coalesced', 'no_bank_conflicts'):
        raise ValueError(f'未知优化 {optimization}')

    elem_bytes = 4
    total_bytes = 2 * m * n * elem_bytes  # 读一遍 + 写一遍

    if gpu in HARRIS_TRANSPOSE:
        bw_gbs = HARRIS_TRANSPOSE[gpu][opt]
    else:
        spec = get(gpu)
        copy_ceiling_gbs = spec.hbm_tbs * 1000.0 * 0.90  # 实测拷贝约为标称 HBM 带宽的九成
        m2050 = HARRIS_TRANSPOSE['m2050']
        ratio = m2050[opt] / m2050['copy']
        bw_gbs = copy_ceiling_gbs * ratio

    time_us = (total_bytes / (bw_gbs * 1e9)) * 1e6
    return bw_gbs, time_us


def reduce_bandwidth_estimate(n, dtype='fp32', level='stage7', gpu='g80'):
    """Harris (2007) 并行归约七步的有效带宽（GB/s）与耗时（μs）。

    Args:
        n: 元素数（讲义原实验为 4M = 4,194,304 个 int32）
        dtype: 'bf16' (2B) 或 'fp32' (4B)
        level: 'stage1' .. 'stage7'
        gpu: 'g80'（Harris 2007 公开实测）或 common/specs.py 中的型号（按占理论带宽比例缩放）
    """
    if dtype not in ('bf16', 'fp32'):
        raise ValueError(f'未知 dtype {dtype}')
    if level not in HARRIS_REDUCE_BY_KEY:
        raise ValueError(f'未知阶段 {level}，可选：{", ".join(HARRIS_REDUCE_BY_KEY)}')

    elem_bytes = {'bf16': 2, 'fp32': 4}[dtype]
    bytes_accessed = n * elem_bytes

    _, g80_bw = HARRIS_REDUCE_BY_KEY[level]
    if gpu == 'g80':
        bw_gbs = g80_bw
    else:
        spec = get(gpu)
        efficiency = g80_bw / G80_THEORETICAL_GBS
        bw_gbs = spec.hbm_tbs * 1000.0 * efficiency

    time_us = (bytes_accessed / (bw_gbs * 1e9)) * 1e6
    return bw_gbs, time_us


def cmd_coalesce(args):
    """coalesce 子命令的处理函数。"""
    useful, transferred, util = coalesce_utilization(
        args.pattern, args.m, args.n, stride=args.stride, offset_bytes=args.offset
    )
    sectors = transferred // SECTOR_SIZE

    print(f'{"模式":<10} {args.pattern}')
    print(f'{"矩阵":<10} {args.m}x{args.n}')
    print(f'{"步长":<10} {args.stride}（偏移 {args.offset} B）')
    print(f'{"有效字节":<10} {useful:>8} B')
    print(f'{"实际搬运":<10} {transferred:>8} B')
    print(f'{"Sector 数":<10} {sectors:>8}')
    print(f'{"利用率":<10} {util:>7.1f}%')


def cmd_bank(args):
    """bank 子命令的处理函数。"""
    conflicts = bank_conflicts(args.stride, args.tile_size)

    print(f'{"步长":<10} {args.stride}')
    print(f'{"Bank 冲突路数":<14} {conflicts:>4}')
    if conflicts == 1:
        print(f'{"状态":<10} 无冲突（gcd({args.stride}, 32) = 1）')
    else:
        print(f'{"状态":<10} {conflicts} 路冲突（gcd({args.stride}, 32) = {conflicts}，串行化 {conflicts}x）')


def cmd_transpose(args):
    """transpose 子命令的处理函数。"""
    gpu = args.gpu
    if gpu in HARRIS_TRANSPOSE:
        header = HARRIS_TRANSPOSE[gpu]['label']
        copy_bw = HARRIS_TRANSPOSE[gpu]['copy']
    else:
        spec = get(gpu)
        copy_bw = spec.hbm_tbs * 1000.0 * 0.90
        header = f'{spec.name}（按 M2050 相对拷贝比例模型估算，拷贝天花板 {copy_bw:.0f} GB/s）'

    total_bytes = 2 * args.m * args.n * 4
    print(f'基准：{header}')
    print(f'矩阵：{args.m} × {args.n} FP32，读写总流量：{total_bytes / 1e6:.2f} MB ({total_bytes / 1e9:.3f} GB)')
    print()
    print(f'{"优化阶段":<22} {"GB/s":>10} {"占拷贝比":>10} {"时间 (ms)":>12}')
    print('-' * 58)

    stages = [
        ('copy', 'copy (参照天花板)'),
        ('naive', 'naive (按列写不合并)'),
        ('coalesced', 'coalesced (32路冲突)'),
        ('no_bank_conflicts', 'no_bank_conflicts'),
    ]
    for opt, label in stages:
        gb_s, time_us = transpose_bandwidth_estimate(args.m, args.n, optimization=opt, gpu=gpu)
        pct = gb_s / copy_bw * 100.0
        print(f'{label:<22} {gb_s:>10.2f} {pct:>9.1f}% {time_us / 1000:>12.3f}')


def cmd_reduce(args):
    """reduce 子命令的处理函数。"""
    gpu = args.gpu
    elem_bytes = {'bf16': 2, 'fp32': 4}[args.dtype]
    total_bytes = args.n * elem_bytes

    if gpu == 'g80':
        peak_gbs = G80_THEORETICAL_GBS
        header = f'NVIDIA G80 (Harris 2007 公开实测，理论带宽 {peak_gbs:.1f} GB/s)'
    else:
        spec = get(gpu)
        peak_gbs = spec.hbm_tbs * 1000.0
        header = f'{spec.name}（按 G80 效率比例缩放估算，标称 HBM {peak_gbs:.0f} GB/s）'

    print(f'基准：{header}')
    print(f'元素数：{args.n}，类型：{args.dtype}（{elem_bytes} B），读总流量：{total_bytes / 1e6:.2f} MB')
    print()
    print(f'{"阶段":<8} {"优化说明":<18} {"GB/s":>10} {"占理论%":>9} {"时间 (ms)":>11} {"累计加速":>9}')
    print('-' * 72)

    base_bw, _ = reduce_bandwidth_estimate(args.n, args.dtype, 'stage1', gpu=gpu)
    for key, desc, _ in HARRIS_REDUCE_STAGES:
        bw, time_us = reduce_bandwidth_estimate(args.n, args.dtype, key, gpu=gpu)
        pct = bw / peak_gbs * 100.0
        speedup = bw / base_bw
        print(f'{key:<8} {desc:<18} {bw:>10.3f} {pct:>8.1f}% {time_us / 1000:>11.3f} {speedup:>8.2f}x')


def main():
    parser = argparse.ArgumentParser(
        description='GPU 内存访问模式模拟器',
        formatter_class=argparse.RawTextHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest='cmd', help='子命令')

    p = subparsers.add_parser('coalesce', help='矩阵读写模式的 sector 合并')
    p.add_argument('--pattern', default='row', choices=['row', 'col', 'diagonal'], help='访问模式')
    p.add_argument('--m', type=int, default=128, help='矩阵行数')
    p.add_argument('--n', type=int, default=32, help='矩阵列数')
    p.add_argument('--stride', type=int, default=1, help='访存步长（元素）')
    p.add_argument('--offset', type=int, default=0, help='起始地址偏移（字节）')
    p.set_defaults(func=cmd_coalesce)

    p = subparsers.add_parser('bank', help='共享内存 bank 冲突路数')
    p.add_argument('--stride', type=int, default=1, help='访存步长（32 位字）')
    p.add_argument('--tile-size', type=int, default=32, help='tile 尺寸')
    p.set_defaults(func=cmd_bank)

    p = subparsers.add_parser('transpose', help='Harris 转置的带宽与耗时')
    p.add_argument('--m', type=int, default=4096, help='矩阵行数')
    p.add_argument('--n', type=int, default=4096, help='矩阵列数')
    p.add_argument('--gpu', default='m2050', help='基准 GPU：m2050 / k20c（实测）或 h100-sxm 等（模型估算）')
    p.set_defaults(func=cmd_transpose)

    p = subparsers.add_parser('reduce', help='Harris 归约七步的带宽与耗时')
    p.add_argument('--n', type=int, default=4194304, help='元素数（默认 4M = 4194304）')
    p.add_argument('--dtype', default='fp32', choices=['bf16', 'fp32'], help='数据类型')
    p.add_argument('--gpu', default='g80', help='基准 GPU：g80（实测）或 h100-sxm 等（模型估算）')
    p.set_defaults(func=cmd_reduce)

    args = parser.parse_args()
    if hasattr(args, 'func'):
        args.func(args)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
