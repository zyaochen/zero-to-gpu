"""在线 softmax 精度、MUFU 指数开销、SRAM 分块与 IO 下界分析（CPU）。对应 GPU-08 第 2、6-8 章。

核心硬件与算法口径：
  1. 在线 softmax（Milakov & Gimelshein 2019；Dao et al. 2022）：
       - 对每条 Q 行，需对全部 N 个分数做 exp(S_ij - m) -> 共 N² × num_heads 次主 exp
       - 另加每跨一个 KV 块做一次重缩放 exp(m_old - m_new) -> 共 N × (num_blocks - 1) × num_heads 次
  2. MUFU（Special Function Unit）吞吐（NVIDIA Hopper / Blackwell 架构）：
       - H100 SXM：132 SM × 16 exp/cycle/SM × 1.83 GHz ≈ 3,865 GExp/s
       - B200：148 SM × 16 exp/cycle/SM × 1.85 GHz ≈ 4,381 GExp/s（Tensor Core 翻倍至 8192 ops/cycle/SM，MUFU 仍为 16 -> 512:1）
       - 对 N=8192, d=128, 32 heads, B=256，H100 MUFU 纯 exp 耗时约 558 μs（占 1.11 ms 矩阵乘下限的 ~50%），
         这正是 FA3 / FA4 必须把 softmax 与 GEMM 异步重叠、并在 FA4 中用多项式逼近替代部分 MUFU exp 的物理根因。
  3. 片上共享内存（SMEM opt-in 上限）：
       - H100 SXM (CC 9.0)：227 KiB/block（228 KiB/SM）；A100 SXM (CC 8.0)：163 KiB/block（164 KiB/SM）
  4. IO 下界：
       - 绝对输入输出下限（读 Q/K/V 各一遍 + 写 O 一遍）= 4 × N × d × dtype_bytes × num_heads
       - FA1 定理 1 渐近下界 = Θ(N² d² / M)（当 M < N×d 时无法一次装下全部 K/V）

子命令：
  scaling    在线 softmax 重缩放次数与 MUFU exp 真实耗时分析
  blocks     目标 GPU 真实 SMEM 容量下的最大块大小与各块大小权衡
  io-lower   绝对 4Nd 下限、FA1 Θ(N²d²/M) 分块流量与标准三段式对比

用法：
  python3 sim_online_softmax.py scaling --seq-len 8192 --head-dim 128 --num-heads 32 --block-size 256 --gpu h100-sxm
  python3 sim_online_softmax.py blocks --seq-len 8192 --head-dim 128 --num-heads 32 --gpu h100-sxm
  python3 sim_online_softmax.py io-lower --seq-len 8192 --head-dim 128 --num-heads 32 --gpu h100-sxm
"""
import argparse
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from specs import get  # noqa: E402
from sim_attn import blocked_attn_hbm, naive_attn_hbm  # noqa: E402

# 各 GPU 片上 SMEM opt-in 上限（KiB）与 MUFU 规格（16 exp/cycle/SM，boost clock GHz）
# 来源：NVIDIA H100/A100 白皮书 & FlashAttention-4 论文 (arXiv:2603.05451)
GPU_MUFU_SPECS = {
    'a100-sxm': {'smem_kb': 163, 'sm': 108, 'clock_ghz': 1.41, 'mufu_exp_per_sm_cycle': 16},
    'h100-sxm': {'smem_kb': 227, 'sm': 132, 'clock_ghz': 1.83, 'mufu_exp_per_sm_cycle': 16},
    'h800':     {'smem_kb': 227, 'sm': 132, 'clock_ghz': 1.83, 'mufu_exp_per_sm_cycle': 16},
    'b200':     {'smem_kb': 227, 'sm': 148, 'clock_ghz': 1.85, 'mufu_exp_per_sm_cycle': 16},
    'gb200':    {'smem_kb': 227, 'sm': 148, 'clock_ghz': 1.85, 'mufu_exp_per_sm_cycle': 16},
}


def get_mufu_spec(gpu_name: str) -> dict:
    """获取指定 GPU 的 SMEM opt-in 上限与 MUFU 指数吞吐参数。"""
    key = gpu_name.lower()
    if key in GPU_MUFU_SPECS:
        return dict(GPU_MUFU_SPECS[key])
    gpu = get(gpu_name)
    sm = gpu.sm if gpu.sm > 0 else 132
    smem_kb = 163 if gpu.arch == 'Ampere' else 227
    clock_ghz = 1.41 if gpu.arch == 'Ampere' else 1.83
    return {'smem_kb': smem_kb, 'sm': sm, 'clock_ghz': clock_ghz, 'mufu_exp_per_sm_cycle': 16}


def online_softmax_stats(seq_len: int, head_dim: int, block_size: int, num_heads: int = 32) -> dict:
    """分析在线 softmax 的块数、重缩放次数与总 exp 计算量。"""
    num_blocks = math.ceil(seq_len / block_size)
    rescales_per_token = max(0, num_blocks - 1)
    rescale_exps_per_head = seq_len * rescales_per_token
    softmax_exps_per_head = seq_len * seq_len  # N×N 分数矩阵每个元素做一次 exp(S_ij - m)
    total_exps = (softmax_exps_per_head + rescale_exps_per_head) * num_heads

    return {
        'seq_len': seq_len,
        'head_dim': head_dim,
        'num_heads': num_heads,
        'block_size': block_size,
        'num_blocks': num_blocks,
        'rescales_per_token': rescales_per_token,
        'total_rescales': rescale_exps_per_head * num_heads,
        'softmax_exps': softmax_exps_per_head * num_heads,
        'total_exps': total_exps,
        'output_elements': seq_len * head_dim * num_heads,
        'm_updates': seq_len * num_blocks * num_heads,
    }


def exp_cost_estimate(
    seq_len: int,
    num_blocks: int,
    num_heads: int = 32,
    gpu_name: str = 'h100-sxm',
) -> float:
    """基于 GPU 真实 SM 数、时钟与 16 exp/cycle/SM 计算 MUFU 执行全部 exp 的理论耗时下限（微秒）。

    全注意力总 exp 次数 = (N² + N × (num_blocks - 1)) × num_heads。
    H100 SXM 峰值 MUFU 吞吐 = 132 × 16 × 1.83 GHz = 3,864.96 GExp/s。
    """
    spec = get_mufu_spec(gpu_name)
    mufu_gexp_per_s = spec['sm'] * spec['mufu_exp_per_sm_cycle'] * spec['clock_ghz']
    total_exps = (seq_len * seq_len + seq_len * max(0, num_blocks - 1)) * num_heads
    time_us = total_exps / (mufu_gexp_per_s * 1e9) * 1e6
    return time_us


def max_block_size_for_sram(sram_kb: int, head_dim: int, dtype_bytes: int = 2) -> int:
    """求解单块 Q, K, V, O (各 B×d) + S (B×B) 装入 sram_kb KiB 共享内存的最大块大小 B。"""
    sram_elems = (sram_kb * 1024) // dtype_bytes
    # B² + 4 d B <= sram_elems
    b = 4 * head_dim
    disc = b * b + 4 * sram_elems
    return int((-b + math.sqrt(disc)) / 2)


def io_lower_analysis(
    seq_len: int,
    head_dim: int,
    num_heads: int = 32,
    gpu_name: str = 'h100-sxm',
    sram_kb: int = None,
    block_size: int = 256,
    dtype_bytes: int = 2,
) -> dict:
    """对比标准三段式、FA2 分块流量、4Nd 绝对下限与 FA1 定理 1 Θ(N²d²/M) 项。"""
    gpu = get(gpu_name)
    spec = get_mufu_spec(gpu_name)
    if sram_kb is None:
        sram_kb = spec['smem_kb']

    sram_bytes = sram_kb * 1024
    m_elems = sram_bytes // dtype_bytes  # SRAM 可容纳 BF16 元素数

    naive = naive_attn_hbm(seq_len, head_dim, num_heads, dtype_bytes)
    blocked = blocked_attn_hbm(seq_len, head_dim, num_heads, block_size, dtype_bytes)

    # 1) 绝对输入输出下限：读 Q, K, V 各一遍 + 写 O 一遍 = 4 × N × d × dtype_bytes × num_heads
    io_4nd_bytes = 4 * seq_len * head_dim * dtype_bytes * num_heads
    # 2) FA1 定理 1 渐近项 Θ(N² d² / M)（元素数 × dtype_bytes × num_heads，给出量级参考）
    fa1_asymptotic_bytes = (seq_len * seq_len * head_dim * head_dim / m_elems) * dtype_bytes * num_heads

    return {
        'gpu': gpu.name,
        'hbm_tbs': gpu.hbm_tbs,
        'sram_kb': sram_kb,
        'm_elems': m_elems,
        'seq_len': seq_len,
        'head_dim': head_dim,
        'num_heads': num_heads,
        'block_size': block_size,
        'naive_gb': naive.hbm_total_gb,
        'blocked_gb': blocked.hbm_total_gb,
        'io_4nd_gb': io_4nd_bytes / 1e9,
        'fa1_asymptotic_gb': fa1_asymptotic_bytes / 1e9,
        'naive_time_ms': naive.time_us(gpu.hbm_tbs) / 1000.0,
        'blocked_time_ms': blocked.time_us(gpu.hbm_tbs) / 1000.0,
        'io_4nd_time_ms': (io_4nd_bytes / (gpu.hbm_tbs * 1e12)) * 1000.0,
    }


def cmd_scaling(args):
    gpu = get(args.gpu)
    spec = get_mufu_spec(args.gpu)
    stats = online_softmax_stats(args.seq_len, args.head_dim, args.block_size, args.num_heads)
    exp_us = exp_cost_estimate(args.seq_len, stats['num_blocks'], args.num_heads, args.gpu)
    mufu_gexp_s = spec['sm'] * spec['mufu_exp_per_sm_cycle'] * spec['clock_ghz']
    matmul_flops = 4 * args.seq_len * args.seq_len * args.head_dim * args.num_heads
    matmul_us = matmul_flops / (gpu.bf16_tflops * 1e12) * 1e6

    print(f'\n在线 softmax 与 MUFU exp 开销分析 ({gpu.name})')
    print(f'  参数：N={stats["seq_len"]}, d={stats["head_dim"]}, heads={stats["num_heads"]}, block_size={stats["block_size"]}')
    print(f'  块数：{stats["num_blocks"]}，每 token 重缩放：{stats["rescales_per_token"]} 次')
    print(f'  总 exp 计算量：{stats["total_exps"] / 1e9:.3f} GExp'
          f'（主 softmax {stats["softmax_exps"] / 1e9:.3f} G + 重缩放 {stats["total_rescales"] / 1e6:.2f} M）')
    print(f'  MUFU 峰值吞吐：{mufu_gexp_s:.1f} GExp/s（{spec["sm"]} SM × {spec["mufu_exp_per_sm_cycle"]} exp/cyc × {spec["clock_ghz"]} GHz）')
    print(f'  MUFU 纯 exp 耗时下限：{exp_us:.1f} μs（{exp_us / 1000:.2f} ms）')
    print(f'  对比 Tensor Core 矩阵乘下限（{gpu.bf16_tflops:.0f} TFLOPS）：{matmul_us:.1f} μs（exp/GEMM = {100 * exp_us / matmul_us:.1f}%）')


def cmd_blocks(args):
    gpu = get(args.gpu)
    spec = get_mufu_spec(args.gpu)
    sram_kb = args.sram_kb if args.sram_kb is not None else spec['smem_kb']
    b_max = max_block_size_for_sram(sram_kb, args.head_dim, dtype_bytes=2)

    print(f'\n推荐块大小 ({gpu.name})')
    print(f'  SRAM 上限：{sram_kb} KiB（默认取 GPU opt-in）')
    print(f'  head_dim：{args.head_dim}，序列长度：{args.seq_len}，头数：{args.num_heads}')
    print(f'  单块 Q/K/V/O+S 同驻最大块大小：{b_max}')

    for block_size in [64, 128, 256]:
        if block_size > b_max:
            continue
        stats = online_softmax_stats(args.seq_len, args.head_dim, block_size, args.num_heads)
        exp_us = exp_cost_estimate(args.seq_len, stats['num_blocks'], args.num_heads, args.gpu)
        acc = blocked_attn_hbm(args.seq_len, args.head_dim, args.num_heads, block_size)
        print(f'  block_size={block_size:3d}: {stats["num_blocks"]:3d} 块，重缩放 {stats["rescales_per_token"]:3d}x/token，'
              f'HBM {acc.hbm_total_gb:.2f} GB，MUFU exp {exp_us:.1f} μs')


def cmd_io_lower(args):
    res = io_lower_analysis(
        args.seq_len, args.head_dim, args.num_heads,
        args.gpu, args.sram_kb, args.block_size,
    )
    print('\nFlashAttention IO 下界分析（Dao et al. 2022 定理 1）')
    print(f'  GPU：{res["gpu"]}, SRAM：{res["sram_kb"]} KiB (M={res["m_elems"]:,} BF16), '
          f'N={res["seq_len"]}, d={res["head_dim"]}, heads={res["num_heads"]}')
    print(f'\n  标准三段式 (4Nd + 4N²)：       {res["naive_gb"]:6.2f} GB  (@ {res["hbm_tbs"]} TB/s: {res["naive_time_ms"]:.2f} ms)')
    print(f'  FA2 分块 (B={res["block_size"]}):             {res["blocked_gb"]:6.2f} GB  (@ {res["hbm_tbs"]} TB/s: {res["blocked_time_ms"]:.2f} ms)')
    print(f'  FA1 渐近下界量级 (N²d²/M)：   {res["fa1_asymptotic_gb"]:6.2f} GB  (Θ(N²d²/M))')
    print(f'  绝对输入输出下限 (4Nd)：       {res["io_4nd_gb"]:6.2f} GB  (@ {res["hbm_tbs"]} TB/s: {res["io_4nd_time_ms"]:.3f} ms)')
    print(f'  FA2 相对标准削减：{res["naive_gb"] / res["blocked_gb"]:.2f}x（距 4Nd 下限仍有 K/V 重读开销）')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest='cmd', help='子命令')

    for name, hlp in [
        ('scaling', '在线 softmax 重缩放与 MUFU exp 耗时分析'),
        ('blocks', '目标 GPU 真实 SMEM 约束下的块大小推荐'),
        ('io-lower', 'IO 下界与分块流量对比'),
    ]:
        sp = subparsers.add_parser(name, help=hlp)
        sp.add_argument('--seq-len', type=int, default=8192, help='序列长度（默认 8192）')
        sp.add_argument('--head-dim', type=int, default=128, help='头维度（默认 128）')
        sp.add_argument('--num-heads', type=int, default=32, help='注意力头数（默认 32）')
        sp.add_argument('--block-size', type=int, default=256, help='块大小（默认 256）')
        sp.add_argument('--sram-kb', type=int, default=None, help='共享内存大小 KiB（默认取目标 GPU opt-in）')
        sp.add_argument('--gpu', type=str, default='h100-sxm', help='GPU 型号（默认 h100-sxm）')

    args = parser.parse_args()
    if args.cmd == 'scaling':
        cmd_scaling(args)
    elif args.cmd == 'blocks':
        cmd_blocks(args)
    elif args.cmd == 'io-lower':
        cmd_io_lower(args)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
