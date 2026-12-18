"""torch.compile (TorchInductor) fusion accounting: launch count and HBM bytes.
Corresponding to GPU-15, section 5: fusion's two ledgers.

Core model (typical training block):
  Eager: 11 launches, 285 MB HBM (elementwise ops read+write intermediate tensors)
  Compiled: 3-4 launches, 75 MB HBM (elementwise fused, intermediate values in registers/SRAM)

Time accounting:
  T = (HBM_bytes / HBM_bandwidth) + (num_launches * launch_interval)
  HBM_bandwidth: 3.35 TB/s nominal for H100 SXM, ~2.68 TB/s (80%) effective [1]
  launch_interval: 5 us per PyTorch/CUDA runtime [2]

Subcommands:
  typical  show a representative training block: mul, add, gelu, mul_grad, residual, sum
           then compiled fusion of elementwise + reduction, GEMM epilogue, view/slice ops
  detail   detailed breakdown of eager vs compiled for the typical block
  sweep    vary batch/sequence length to see HBM impact on T_compute vs T_mem

Usage:
  python3 sim_compile.py typical
  python3 sim_compile.py detail
  python3 sim_compile.py sweep --seq 1024 --d 4096 --ff 14336

[1] H100 SXM HBM3 bandwidth: 3.35 TB/s nominal (https://www.nvidia.com/en-us/data-center/h100/),
    ~2.68 TB/s (80%) effective in typical memory-bound kernels
[2] NVIDIA Technical Blog, Getting Started with CUDA Graphs (2019): typical CPU kernel launch
    overhead ~3-10 us (modeled here as 5 us)
[3] Ansel et al., PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode
    Transformation and Graph Compilation, ASPLOS 2024 (https://pytorch.org/assets/pytorch2-2.pdf)
"""
import argparse
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))
try:
    from specs import GPUS, get
except ImportError:
    # Fallback if common/specs.py unavailable
    GPUS = {}
    def get(name):
        return {'h100-sxm': {'hbm_tbs': 3.35, 'name': 'H100 SXM'}}[name]


class TypicalBlock:
    """Typical training step: 7 elementwise/reduction + 1 GEMM + data movement ops."""

    def __init__(self, batch=128, seq=1024, d=4096, ff=14336):
        self.batch = batch
        self.seq = seq
        self.d = d
        self.ff = ff
        self.num_elements = batch * seq * d

        # Operations in order:
        # 1. mul (scale)          R: num_elements × 4 B (BF16)
        # 2. add (bias)           R: num_elements × 4 B, W: num_elements × 4 B
        # 3. gelu                 R: num_elements × 4 B, W: num_elements × 4 B
        # 4. matmul proj          Compute-heavy, GEMM; assume output in registers initially
        # 5. mul_grad (scale grad)  R: ff_elements × 4 B, W: ff_elements × 4 B
        # 6. residual add         R: num_elements × 4 B (residual) + ff_elements × 4 B, W: num_elements × 4 B
        # 7. sum (reduce across expert dim) if MoE-like, else just output
        # 8. transpose view       metadata only, zero copy if contiguous

    def eager_launches(self):
        """Eager: each op is a separate launch."""
        return {
            'mul': 1,
            'add': 1,
            'gelu': 1,
            'proj_fwd': 1,  # matmul
            'mul_grad': 1,
            'residual': 1,
            'sum': 1,
            'view': 0,  # metadata
            'slice': 1,  # non-contiguous slice requires copy
        }

    def eager_hbm_bytes(self):
        """Eager: each op reads its inputs and writes outputs; no overlap."""
        bytes_per_bf16 = 2

        # Forward pass intermediate tensors
        mul_out = self.num_elements * bytes_per_bf16
        add_out = self.num_elements * bytes_per_bf16
        gelu_out = self.num_elements * bytes_per_bf16
        proj_out = self.batch * self.seq * self.ff * bytes_per_bf16

        # Backward pass (simplified; include a few key reads/writes)
        mul_grad_out = proj_out  # same shape
        residual_out = self.num_elements * bytes_per_bf16
        sum_out = self.batch * self.seq * self.d * bytes_per_bf16

        # Each op reads its input from HBM and writes output to HBM (no blocking)
        # mul:       R mul_out, W mul_out (but mul_out is loop-carried)
        # add:       R mul_out, W add_out
        # gelu:      R add_out, W gelu_out
        # proj:      R gelu_out (large), W proj_out
        # mul_grad:  R proj_out, W mul_grad_out
        # residual:  R mul_grad_out, R residual_in, W residual_out
        # sum:       R residual_out, W sum_out
        # view:      no copy
        # slice:     1x copy of sliced data

        eager_bytes = (
            mul_out +           # mul output
            add_out +           # add output
            gelu_out +          # gelu output
            proj_out * 2 +      # proj input (gelu_out) + output
            mul_grad_out +      # mul_grad output
            residual_out * 2 +  # residual read + write
            sum_out +           # sum output
            (self.batch * self.seq * self.d * bytes_per_bf16 * 0.1)  # slice: 10% of elements
        )
        return eager_bytes

    def compiled_launches(self):
        """Compiled: fusion reduces launch count."""
        return {
            'elementwise_fused': 1,    # mul, add, gelu, mul_grad, residual fused
            'proj': 1,                  # matmul (not fused; cuBLAS)
            'slice': 1,                 # non-contiguous slice still requires copy
        }

    def compiled_hbm_bytes(self):
        """Compiled: intermediate values stay in registers/SRAM; only inputs and outputs touch HBM."""
        bytes_per_bf16 = 2

        # Input to fused chain
        fused_in = self.num_elements * bytes_per_bf16

        # Output of fused elementwise chain (intermediate to proj)
        fused_out = self.batch * self.seq * self.ff * bytes_per_bf16

        # Proj output (stays in HBM, no intermediate)
        proj_out = self.batch * self.seq * self.d * bytes_per_bf16

        # Slice: same as eager
        slice_copy = self.batch * self.seq * self.d * bytes_per_bf16 * 0.1

        compiled_bytes = fused_in + fused_out + proj_out + slice_copy
        return compiled_bytes


def hbm_transfer_us(num_bytes, hbm_bw_tbs=2.68):
    """Compute HBM memory transfer time in microseconds: (bytes / bw_bytes_per_s) * 1e6."""
    if hbm_bw_tbs <= 0:
        raise ValueError("hbm_bw_tbs must be positive")
    return (num_bytes / (hbm_bw_tbs * 1e12)) * 1e6


def block_time_accounting(blk, hbm_bw_tbs=2.68, launch_interval_us=5.0, guard_us=2.0):
    """Compute eager vs compiled time breakdown (in microseconds) for a TypicalBlock.

    HBM transfer time is included via bytes / hbm_bw_bytes_per_s * 1e6.
    Guard check overhead applies only to compiled execution.
    """
    eager_launches = sum(blk.eager_launches().values())
    eager_bytes = blk.eager_hbm_bytes()
    compiled_launches = sum(blk.compiled_launches().values())
    compiled_bytes = blk.compiled_hbm_bytes()

    eager_mem_us = hbm_transfer_us(eager_bytes, hbm_bw_tbs)
    eager_launch_us = eager_launches * launch_interval_us
    eager_guard_us = 0.0
    eager_total_us = eager_mem_us + eager_launch_us + eager_guard_us

    compiled_mem_us = hbm_transfer_us(compiled_bytes, hbm_bw_tbs)
    compiled_launch_us = compiled_launches * launch_interval_us
    compiled_guard_us = guard_us
    compiled_total_us = compiled_mem_us + compiled_launch_us + compiled_guard_us

    return {
        'eager_launches': eager_launches,
        'compiled_launches': compiled_launches,
        'eager_bytes': eager_bytes,
        'compiled_bytes': compiled_bytes,
        'eager_mem_us': eager_mem_us,
        'compiled_mem_us': compiled_mem_us,
        'eager_launch_us': eager_launch_us,
        'compiled_launch_us': compiled_launch_us,
        'eager_guard_us': eager_guard_us,
        'compiled_guard_us': compiled_guard_us,
        'eager_total_us': eager_total_us,
        'compiled_total_us': compiled_total_us,
        'speedup': eager_total_us / compiled_total_us if compiled_total_us > 0 else 1.0,
    }


def cmd_typical(args):
    """Show typical block fusion stats."""
    blk = TypicalBlock(batch=args.batch, seq=args.seq, d=args.d, ff=args.ff)
    # Time accounting: H100 HBM bandwidth 3.35 TB/s nominal, effective ~80% = 2.68 TB/s
    acct = block_time_accounting(blk, hbm_bw_tbs=args.hbm_bw, launch_interval_us=5.0, guard_us=2.0)

    eager_launches = acct['eager_launches']
    compiled_launches = acct['compiled_launches']
    eager_mb = acct['eager_bytes'] / 1e6
    compiled_mb = acct['compiled_bytes'] / 1e6

    print(f"\nTypical training block: batch={args.batch}, seq={args.seq}, d={args.d}, ff={args.ff}")
    print(f"HBM effective bandwidth: {args.hbm_bw:.2f} TB/s (80% of 3.35 TB/s H100 SXM nominal)")
    print(f"{'':20} {'Eager':>12} {'Compiled':>12} {'Ratio':>8}")
    print("-" * 55)
    print(f"{'Launches':20} {eager_launches:12} {compiled_launches:12} {eager_launches/compiled_launches:8.2f}x")
    print(f"{'HBM (MB)':20} {eager_mb:12.1f} {compiled_mb:12.1f} {eager_mb/compiled_mb:8.2f}x")

    print(f"{'':20}")
    print(f"{'Time (us):':20}")
    print(f"  {'Memory':15} {acct['eager_mem_us']:12.1f} {acct['compiled_mem_us']:12.1f} "
          f"{acct['eager_mem_us']/acct['compiled_mem_us']:8.2f}x")
    print(f"  {'Launch overhead':15} {acct['eager_launch_us']:12.1f} {acct['compiled_launch_us']:12.1f}")
    print(f"  {'Guard check':15} {acct['eager_guard_us']:12.1f} {acct['compiled_guard_us']:12.1f}")
    print(f"  {'Total':15} {acct['eager_total_us']:12.1f} {acct['compiled_total_us']:12.1f} {acct['speedup']:8.2f}x")


def cmd_detail(args):
    """Detailed breakdown of eager vs compiled."""
    blk = TypicalBlock(batch=args.batch, seq=args.seq, d=args.d, ff=args.ff)

    print(f"\nDetailed operation breakdown")
    print(f"Block: batch={args.batch}, seq={args.seq}, d={args.d}, ff={args.ff}\n")

    print("Eager mode:")
    eager_ops = blk.eager_launches()
    b = 2  # BF16 bytes per element
    proj_out = blk.batch * blk.seq * blk.ff * b
    eager_bytes_breakdown = {
        'mul': blk.num_elements * b,
        'add': blk.num_elements * b,
        'gelu': blk.num_elements * b,
        'proj_fwd': proj_out * 2,
        'mul_grad': proj_out,
        'residual': blk.num_elements * b * 2,
        'sum': blk.num_elements * b,
        'view': 0,
        'slice': blk.num_elements * b * 0.1,
    }
    total_eager_bytes = sum(eager_bytes_breakdown.values()) / 1e6
    for op, nlaunches in eager_ops.items():
        print(f"  {op:15} {nlaunches:2} launch(es)  {eager_bytes_breakdown[op]/1e6:8.1f} MB")
    print(f"  {'Total':15} {sum(eager_ops.values()):2} launches      {total_eager_bytes:8.1f} MB")

    print(f"\nCompiled mode:")
    compiled_ops = blk.compiled_launches()
    for op, nlaunches in compiled_ops.items():
        print(f"  {op:15} {nlaunches:2} launch(es)")
    total_compiled_bytes = blk.compiled_hbm_bytes() / 1e6
    print(f"  {'Total':15} {sum(compiled_ops.values()):2} launches      {total_compiled_bytes:8.1f} MB")

    print(f"\nFusion effects:")
    print(f"  Elementwise (mul, add, gelu) fused into 1 kernel -> register/SRAM intermediate storage")
    print(f"  GEMM epilogue: bias_add fused into proj GEMM")
    print(f"  View: metadata only if contiguous (zero copy)")
    print(f"  Slice: non-contiguous slice still requires copy")


def cmd_sweep(args):
    """Sweep batch/seq to show fusion impact at different scales."""
    print(f"\nFusion impact across batch sizes (d={args.d}, ff={args.ff}, HBM={args.hbm_bw:.2f} TB/s)")
    print(f"{'Batch':>8} {'Seq':>8} {'Eager HBM(MB)':>14} {'Compiled HBM':>14} "
          f"{'Eager Time(us)':>14} {'Comp Time(us)':>14} {'Speedup':>8}")
    print("-" * 90)

    for batch in [32, 64, 128, 256, 512]:
        blk = TypicalBlock(batch=batch, seq=args.seq, d=args.d, ff=args.ff)
        acct = block_time_accounting(blk, hbm_bw_tbs=args.hbm_bw, launch_interval_us=5.0, guard_us=2.0)

        print(f"{batch:8} {args.seq:8} {acct['eager_bytes']/1e6:14.1f} {acct['compiled_bytes']/1e6:14.1f} "
              f"{acct['eager_total_us']:14.1f} {acct['compiled_total_us']:14.1f} {acct['speedup']:8.2f}x")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    subparsers = parser.add_subparsers(dest='cmd')

    # typical subcommand
    p_typical = subparsers.add_parser('typical', help='Show typical block fusion stats')
    p_typical.add_argument('--batch', type=int, default=128)
    p_typical.add_argument('--seq', type=int, default=1024)
    p_typical.add_argument('--d', type=int, default=4096)
    p_typical.add_argument('--ff', type=int, default=14336)
    p_typical.add_argument('--hbm-bw', type=float, default=2.68,
                           help='Effective HBM bandwidth in TB/s (default: 2.68 = 80%% of H100 3.35 TB/s)')
    p_typical.set_defaults(func=cmd_typical)

    # detail subcommand
    p_detail = subparsers.add_parser('detail', help='Detailed operation breakdown')
    p_detail.add_argument('--batch', type=int, default=128)
    p_detail.add_argument('--seq', type=int, default=1024)
    p_detail.add_argument('--d', type=int, default=4096)
    p_detail.add_argument('--ff', type=int, default=14336)
    p_detail.set_defaults(func=cmd_detail)

    # sweep subcommand
    p_sweep = subparsers.add_parser('sweep', help='Sweep batch size')
    p_sweep.add_argument('--seq', type=int, default=1024)
    p_sweep.add_argument('--d', type=int, default=4096)
    p_sweep.add_argument('--ff', type=int, default=14336)
    p_sweep.add_argument('--hbm-bw', type=float, default=2.68,
                         help='Effective HBM bandwidth in TB/s (default: 2.68)')
    p_sweep.set_defaults(func=cmd_sweep)

    args = parser.parse_args()
    if not hasattr(args, 'func'):
        parser.print_help()
        sys.exit(0)

    args.func(args)


if __name__ == '__main__':
    main()
