"""注意力内核 HBM 流量、算力账本与 FlashAttention 演进对比（CPU）。对应 GPU-08 第 1-8 章。

核心公式与口径：
  1. 算力（两个 GEMM：Q@K^T 与 P@V）：
       全注意力 FLOPs = 4 × N² × d × num_heads（因果掩码减半为 2 × N² × d × num_heads）
       例：N=8192, d=128, 32 heads -> 1.100 TFLOP；H100 (989 TFLOPS BF16) 计算下限 = 1.11 ms
  2. 标准三段式 HBM 流量（BF16 = 2 B/elem）：
       - Q@K^T：读 Q(Nd)+K(Nd)，写 S(N²)
       - softmax(S)：读 S(N²)，写 P(N²)
       - P@V：读 P(N²)+V(Nd)，写 O(Nd)
       合计：读 (3Nd + 2N²) × 2B × heads，写 (Nd + 2N²) × 2B × heads，总 (4Nd + 4N²) × 2B × heads
       例：N=8192, d=128, 32 heads -> 读 8.79 GB + 写 8.66 GB = 17.45 GB（H100 3.35 TB/s 下 5.21 ms）
  3. 分块融合（FA2 外扫 Q 块 B_r，内扫 K/V 块，寄存器累加 O）：
       - Q 读一遍 (Nd)，O 写一遍 (Nd)，K 和 V 各随每个 Q 块重读一遍 (2 × ceil(N/B_r) × Nd)
       - 因果掩码下每个 Q 块平均只需扫一半 K/V 块
       例：N=8192, d=128, 32 heads, B=256 -> 读 4.36 GB + 写 0.07 GB = 4.43 GB（1.32 ms，削减 74.6%）
  4. 公开实测参考：
       - FA2 (Dao 2023): A100 50%-73%，H100 ~35%
       - FA3 (Shah et al. 2024, arXiv:2407.08608): H100 FP16 740 TFLOPs/s (75%)，FP8 ~1.2 PFLOPs/s
       - FA4 (2026, arXiv:2603.05451): B200 BF16 1613 TFLOPs/s (71%)

子命令：
  naive       标准三段式的 HBM 流量与算力账本
  blocked     分块融合（FA2 外扫 Q 口径）的 HBM 流量与算力账本
  savings     对比标准三段式 vs 分块融合（流量、耗时、算力下限、加速比）
  benchmarks  FA1 / FA2 / FA3 / FA4 公开实测汇总

用法：
  python3 sim_attn.py naive --seq-len 8192 --head-dim 128 --num-heads 32 --gpu h100-sxm
  python3 sim_attn.py blocked --seq-len 8192 --head-dim 128 --num-heads 32 --block-size 256 --gpu h100-sxm
  python3 sim_attn.py savings --seq-len 8192 --head-dim 128 --num-heads 32 --block-size 256 --gpu h100-sxm
  python3 sim_attn.py benchmarks
"""
import argparse
import math
import os
import sys
from dataclasses import dataclass

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))
from specs import get  # noqa: E402

# FlashAttention 各代公开实测基准（来源：对应原论文）
FA_BENCHMARKS = [
    ('FA1', 'Dao et al. 2022 (arXiv:2205.14135)', 'A100', 'FP16/BF16',
     'IO Θ(N²d²/M)，相比标准实现 2-4x 加速'),
    ('FA2', 'Dao 2023 (arXiv:2307.08691)', 'A100 / H100', 'FP16/BF16',
     'A100 达到 50%-73% 峰值，H100 仅 ~35% 峰值'),
    ('FA3', 'Shah et al. 2024 (arXiv:2407.08608)', 'H100 SXM', 'FP16 / FP8',
     'FP16 740 TFLOPs/s (75%)，FP8 ~1.2 PFLOPs/s'),
    ('FA4', 'Shah et al. 2026 (arXiv:2603.05451)', 'B200', 'BF16',
     'BF16 1613 TFLOPs/s (71%)，解决 512:1 TensorCore/MUFU 失衡'),
]


@dataclass
class AttnAccount:
    """注意力算子的 HBM 流量与算力账。"""
    seq_len: int
    head_dim: int
    num_heads: int
    hbm_reads_gb: float
    hbm_writes_gb: float
    hbm_total_gb: float
    causal: bool = False

    def total_flops(self) -> int:
        """总矩阵乘 FLOPs：Q@K^T (2 N² d) + P@V (2 N² d) = 4 N² d × num_heads（因果掩码减半）。"""
        full = 4 * self.seq_len * self.seq_len * self.head_dim * self.num_heads
        return full // 2 if self.causal else full

    def time_us(self, bw_tbs: float) -> float:
        """给定 HBM 带宽（TB/s）下的访存耗时（微秒）。"""
        return (self.hbm_total_gb * 1e9) / (bw_tbs * 1e12) * 1e6

    def ops_if_compute(self, bf16_tflops: float) -> float:
        """算力瓶颈下的计算耗时下限（微秒）。"""
        return self.total_flops() / (bf16_tflops * 1e12) * 1e6

    def arithmetic_intensity(self) -> float:
        """算术强度（FLOP/B）。"""
        return self.total_flops() / (self.hbm_total_gb * 1e9) if self.hbm_total_gb > 0 else 0.0


def naive_attn_hbm(
    seq_len: int,
    head_dim: int,
    num_heads: int,
    dtype_bytes: int = 2,
    causal: bool = False,
) -> AttnAccount:
    """标准三段式注意力的 HBM 流量（读 3Nd + 2N²，写 Nd + 2N²，总 4Nd + 4N²）。

    三个独立 kernel：
      1. Q @ K^T    ：读 Q(Nd) + K(Nd)，写 S(N²)
      2. softmax(S) ：读 S(N²)，写 P(N²)
      3. P @ V      ：读 P(N²) + V(Nd)，写 O(Nd)
    """
    nd = seq_len * head_dim
    n2 = seq_len * seq_len
    reads_bytes = (3 * nd + 2 * n2) * dtype_bytes * num_heads
    writes_bytes = (nd + 2 * n2) * dtype_bytes * num_heads
    total_bytes = reads_bytes + writes_bytes

    return AttnAccount(
        seq_len=seq_len,
        head_dim=head_dim,
        num_heads=num_heads,
        hbm_reads_gb=reads_bytes / 1e9,
        hbm_writes_gb=writes_bytes / 1e9,
        hbm_total_gb=total_bytes / 1e9,
        causal=causal,
    )


def blocked_attn_hbm(
    seq_len: int,
    head_dim: int,
    num_heads: int,
    block_size: int,
    dtype_bytes: int = 2,
    causal: bool = False,
) -> AttnAccount:
    """分块融合注意力（FA2 外扫 Q 块、内扫 K/V 块、O 驻留寄存器只写回一遍）的 HBM 流量。

    每头流量：
      - 读 Q 一遍：Nd
      - 写 O 一遍：Nd（不需中间读写 O）
      - 读 K、V：全注意力下每个 Q 块扫全部 K/V -> 2 × num_q_blocks × Nd；
        因果掩码下第 i 个 Q 块只扫前 i+1 个 K/V 块 -> 平均 (num_q_blocks + 1) / 2 倍
    """
    nd = seq_len * head_dim
    num_q_blocks = math.ceil(seq_len / block_size)
    kv_passes = (num_q_blocks + 1) / 2.0 if causal else float(num_q_blocks)

    reads_bytes = (nd + 2.0 * kv_passes * nd) * dtype_bytes * num_heads
    writes_bytes = nd * dtype_bytes * num_heads
    total_bytes = reads_bytes + writes_bytes

    return AttnAccount(
        seq_len=seq_len,
        head_dim=head_dim,
        num_heads=num_heads,
        hbm_reads_gb=reads_bytes / 1e9,
        hbm_writes_gb=writes_bytes / 1e9,
        hbm_total_gb=total_bytes / 1e9,
        causal=causal,
    )


def print_account(label: str, acc: AttnAccount, bw_tbs: float = None, bf16_tflops: float = None):
    """输出一份注意力账本。"""
    mode = '因果掩码' if acc.causal else '全注意力'
    print(f'\n{label}（{mode}）')
    print(f'  序列长度 N = {acc.seq_len}, 头维度 d = {acc.head_dim}, 头数 = {acc.num_heads}')
    print(f'  总矩阵乘计算量：{acc.total_flops() / 1e12:.3f} TFLOP')
    print(f'  HBM 读 {acc.hbm_reads_gb:.2f} GB, 写 {acc.hbm_writes_gb:.2f} GB, 总 {acc.hbm_total_gb:.2f} GB')
    print(f'  算术强度：{acc.arithmetic_intensity():.1f} FLOP/B')
    if bw_tbs:
        t_mem_us = acc.time_us(bw_tbs)
        print(f'  带宽受限（{bw_tbs} TB/s）：{t_mem_us:.1f} μs（{t_mem_us / 1000:.2f} ms）')
    if bf16_tflops:
        t_math_us = acc.ops_if_compute(bf16_tflops)
        print(f'  算力受限（{bf16_tflops:.0f} TFLOPS BF16）：{t_math_us:.1f} μs（{t_math_us / 1000:.2f} ms）')
    if bw_tbs and bf16_tflops:
        bound = '算力' if acc.ops_if_compute(bf16_tflops) >= acc.time_us(bw_tbs) else '带宽'
        print(f'  瓶颈：{bound}')


def cmd_naive(args):
    acc = naive_attn_hbm(args.seq_len, args.head_dim, args.num_heads, causal=args.causal)
    print_account('标准三段式注意力', acc, args.bw_tbs, args.bf16_tflops)


def cmd_blocked(args):
    acc = blocked_attn_hbm(args.seq_len, args.head_dim, args.num_heads, args.block_size, causal=args.causal)
    print_account(f'分块融合注意力（FA2 外扫 Q, B={args.block_size}）', acc, args.bw_tbs, args.bf16_tflops)


def cmd_savings(args):
    naive = naive_attn_hbm(args.seq_len, args.head_dim, args.num_heads, causal=args.causal)
    blocked = blocked_attn_hbm(args.seq_len, args.head_dim, args.num_heads, args.block_size, causal=args.causal)

    print('\n对比：标准三段式 vs 分块融合（FA2）')
    print(f'  参数：N={args.seq_len}, d={args.head_dim}, heads={args.num_heads}, block_size={args.block_size}, causal={args.causal}')
    print(f'  计算量：{naive.total_flops() / 1e12:.3f} TFLOP（{args.bf16_tflops:.0f} TFLOPS 算力下限 {naive.ops_if_compute(args.bf16_tflops) / 1000:.2f} ms）')
    print(f'\n  标准三段式：{naive.hbm_total_gb:.2f} GB HBM（读 {naive.hbm_reads_gb:.2f} + 写 {naive.hbm_writes_gb:.2f}）')
    print(f'  FA2 分块：  {blocked.hbm_total_gb:.2f} GB HBM（读 {blocked.hbm_reads_gb:.2f} + 写 {blocked.hbm_writes_gb:.2f}）')
    print(f'  削减：      {naive.hbm_total_gb - blocked.hbm_total_gb:.2f} GB ({100 * (1 - blocked.hbm_total_gb / naive.hbm_total_gb):.1f}%)')

    naive_t = naive.time_us(args.bw_tbs)
    blocked_t = blocked.time_us(args.bw_tbs)
    compute_t = naive.ops_if_compute(args.bf16_tflops)
    print(f'\n  @ {args.bw_tbs} TB/s HBM / {args.bf16_tflops:.0f} TFLOPS BF16：')
    print(f'    标准访存耗时：{naive_t:.1f} μs ({naive_t / 1000:.2f} ms)')
    print(f'    FA2 访存耗时：{blocked_t:.1f} μs ({blocked_t / 1000:.2f} ms)')
    print(f'    算力耗时下限：{compute_t:.1f} μs ({compute_t / 1000:.2f} ms)')
    print(f'    访存流量加速：{naive_t / blocked_t:.2f}x')


def cmd_benchmarks(args):
    print(f'{"版本":<6} {"GPU":<13} {"精度":<12} {"公开实测结果"}')
    print('-' * 88)
    for ver, src, gpu, prec, note in FA_BENCHMARKS:
        print(f'{ver:<6} {gpu:<13} {prec:<12} {note}')
        print(f'       出处：{src}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest='cmd', help='子命令')

    for name, hlp in [
        ('naive', '标准三段式流量与算力账'),
        ('blocked', '分块融合（FA2）流量与算力账'),
        ('savings', '对比标准三段式 vs 分块融合'),
    ]:
        sp = subparsers.add_parser(name, help=hlp)
        sp.add_argument('--bw-tbs', type=float, default=3.35, help='HBM 带宽 TB/s（默认 H100 3.35）')
        sp.add_argument('--bf16-tflops', type=float, default=989.0, help='BF16 峰值 TFLOPS（默认 H100 989）')
        sp.add_argument('--seq-len', type=int, default=8192, help='序列长度（默认 8192）')
        sp.add_argument('--head-dim', type=int, default=128, help='头维度（默认 128）')
        sp.add_argument('--num-heads', type=int, default=32, help='注意力头数（默认 32）')
        sp.add_argument('--block-size', type=int, default=256, help='分块大小（默认 256）')
        sp.add_argument('--causal', action='store_true', help='是否启用因果掩码')
        sp.add_argument('--gpu', type=str, help='GPU 型号（覆盖 --bw-tbs 和 --bf16-tflops）')

    subparsers.add_parser('benchmarks', help='FA1-FA4 公开实测汇总')

    args = parser.parse_args()
    if getattr(args, 'gpu', None):
        gpu = get(args.gpu)
        args.bw_tbs = gpu.hbm_tbs
        args.bf16_tflops = gpu.bf16_tflops

    if args.cmd == 'naive':
        cmd_naive(args)
    elif args.cmd == 'blocked':
        cmd_blocked(args)
    elif args.cmd == 'savings':
        cmd_savings(args)
    elif args.cmd == 'benchmarks':
        cmd_benchmarks(args)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
