#!/usr/bin/env python3
"""Training plan simulator: model params, token count, GPU type, card count -> days, time ledger & cost.

GPU-24 training track:
  - FLOPs: 6 * N * T (standard dense Transformer accounting)
  - Checkpoint & fault overhead: derived dynamically from Daly (2006) FGCS 22(3):303-312
    and exact Poisson renewal-reward rework/recovery equations (never hardcoded to 50%).
  - Time ledger (T = T_compute + W_mem + W_host + W_comm + W_idle):
    T_compute and W_idle are exact and never rescaled; remaining MFU gap is decomposed
    from collective communication volume (NVLink / RDMA) and non-comm memory/host stalls.

Usage:
  python3 sim_plan_train.py plan --model 70b --tokens 1t --gpu h100-sxm --num-gpu 512
  python3 sim_plan_train.py deficit --model 70b --tokens 1t --gpu h100-sxm --num-gpu 512
  python3 sim_plan_train.py ledger --model 70b --tokens 1t --gpu h100-sxm --num-gpu 512
"""
import argparse
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))
from specs import GPUS, get

# Anchor single-card MTBF from Llama 3 405B published snapshot (arXiv 2407.21783):
# 16,384 H100s had 419 unexpected interruptions in 54 days -> job MTBF = 3.093 h
# -> implied single-card MTBF = 3.093 * 16384 = 50,677 hours (~5.79 years/card).
DEFAULT_CARD_MTBF_HOURS = (54.0 * 24.0 / 419.0) * 16384.0


def parse_size(s):
    """Parse size like '70b', '70.6b', '15.6t' to float numeric value."""
    s = str(s).lower().strip()
    if s.endswith('b'):
        return float(s[:-1]) * 1e9
    if s.endswith('t'):
        return float(s[:-1]) * 1e12
    if s.endswith('m'):
        return float(s[:-1]) * 1e6
    return float(s)


def daly_optimum_seconds(ckpt_write_sec, mtbf_sec):
    """Daly (2006) FGCS 22(3):303-312 Eq. (13) optimum compute interval (seconds)."""
    if ckpt_write_sec <= 0 or mtbf_sec <= 0 or math.isinf(mtbf_sec):
        return float('inf')
    if ckpt_write_sec >= 2.0 * mtbf_sec:
        return float(mtbf_sec)
    ratio = ckpt_write_sec / (2.0 * mtbf_sec)
    first_order = math.sqrt(2.0 * ckpt_write_sec * mtbf_sec)
    return max(1.0, first_order * (1.0 + (1.0 / 3.0) * math.sqrt(ratio) + (1.0 / 9.0) * ratio) - ckpt_write_sec)


class TrainPlan:
    """Training time, reliability (Daly + Poisson renewal), time ledger, and cost calculator."""

    def __init__(
        self,
        model_params,
        tokens,
        gpu_name,
        num_gpu,
        mfu=0.43,
        checkpoint_hours=None,
        ckpt_write_sec=30.0,
        mtbf_hours=None,
        recovery_sec=300.0,
        precision='bf16',
        tp=8,
        pp=None,
        gbs_tokens=4e6,
        host_share=0.15,
    ):
        self.model_params = float(model_params)
        self.tokens = float(tokens)
        self.gpu = get(gpu_name)
        self.num_gpu = int(num_gpu)
        self.mfu = float(mfu)
        self.precision = precision.lower()
        self.ckpt_write_sec = max(0.0, float(ckpt_write_sec))
        self.recovery_sec = max(0.0, float(recovery_sec))
        self.tp = min(int(tp), self.num_gpu)
        self.pp = int(pp) if pp is not None else max(1, min(4, self.num_gpu // max(1, self.tp)))
        self.gbs_tokens = float(gbs_tokens)
        self.host_share = max(0.0, min(1.0, float(host_share)))

        if mtbf_hours is None:
            self.mtbf_hours = DEFAULT_CARD_MTBF_HOURS / float(self.num_gpu)
        else:
            self.mtbf_hours = float(mtbf_hours)
        self.mtbf_sec = self.mtbf_hours * 3600.0 if not math.isinf(self.mtbf_hours) else float('inf')

        # Checkpoint interval: default to Daly optimum if not explicitly provided
        if checkpoint_hours is None:
            opt_sec = daly_optimum_seconds(self.ckpt_write_sec, self.mtbf_sec)
            self.checkpoint_interval_sec = opt_sec
            self.checkpoint_hours = opt_sec / 3600.0 if not math.isinf(opt_sec) else float('inf')
        elif checkpoint_hours <= 0:
            self.checkpoint_interval_sec = 0.0
            self.checkpoint_hours = 0.0
        else:
            self.checkpoint_hours = float(checkpoint_hours)
            self.checkpoint_interval_sec = self.checkpoint_hours * 3600.0

    def peak_tflops_per_gpu(self):
        if self.precision == 'fp8' and self.gpu.fp8_tflops > 0:
            return self.gpu.fp8_tflops
        return self.gpu.bf16_tflops

    def compute_flops(self):
        """Total FLOPs for dense Transformer training: 6 * N * T."""
        return 6.0 * self.model_params * self.tokens

    def peak_flops_per_sec(self):
        """Aggregate dense peak FLOP/s across all GPUs."""
        return self.peak_tflops_per_gpu() * 1e12 * self.num_gpu

    def effective_flops_per_sec(self):
        """Effective sustained compute FLOP/s at steady-state MFU."""
        return self.peak_flops_per_sec() * self.mfu

    def theoretical_min_seconds(self):
        """Ideal compute time at 100% MFU (T_compute = 6NT / peak)."""
        return self.compute_flops() / self.peak_flops_per_sec()

    def training_time_seconds(self):
        """Steady-state training time without checkpointing or fault downtime."""
        return self.compute_flops() / self.effective_flops_per_sec()

    def reliability_breakdown(self):
        """Exact Poisson renewal-reward breakdown of checkpoint write, rework, and recovery."""
        base_sec = self.training_time_seconds()
        if self.checkpoint_interval_sec <= 0 or math.isinf(self.checkpoint_interval_sec):
            # Single run with no periodic checkpoints
            num_ckpts = 0
            ckpt_write_total = 0.0
            if self.mtbf_sec <= 0 or math.isinf(self.mtbf_sec):
                return {
                    'num_checkpoints': 0,
                    'checkpoint_write_sec': 0.0,
                    'rework_sec': 0.0,
                    'recovery_sec': 0.0,
                    'expected_failures': 0.0,
                    'ettr': 1.0,
                }
            # Treat full run as 1 segment
            x = min(700.0, base_sec / self.mtbf_sec)
            exp_m1 = math.expm1(x)
            rework_sec = max(0.0, self.mtbf_sec * exp_m1 - base_sec)
            recovery_total = exp_m1 * self.recovery_sec
            tot = base_sec + rework_sec + recovery_total
            return {
                'num_checkpoints': 0,
                'checkpoint_write_sec': 0.0,
                'rework_sec': rework_sec,
                'recovery_sec': recovery_total,
                'expected_failures': exp_m1,
                'ettr': base_sec / tot if tot > 0 else 0.0,
            }

        tau = min(self.checkpoint_interval_sec, base_sec)
        full_segs = int(base_sec // tau)
        rem_sec = base_sec - full_segs * tau
        num_ckpts = full_segs + (1 if rem_sec > 1e-6 else 0)
        ckpt_write_total = num_ckpts * self.ckpt_write_sec

        if self.mtbf_sec <= 0 or math.isinf(self.mtbf_sec):
            tot = base_sec + ckpt_write_total
            return {
                'num_checkpoints': num_ckpts,
                'checkpoint_write_sec': ckpt_write_total,
                'rework_sec': 0.0,
                'recovery_sec': 0.0,
                'expected_failures': 0.0,
                'ettr': base_sec / tot if tot > 0 else 1.0,
            }

        total_failures = 0.0
        total_rework = 0.0
        total_recovery = 0.0

        def seg_stats(seg_compute):
            seg_len = seg_compute + self.ckpt_write_sec
            x = seg_len / self.mtbf_sec
            if x > 700.0:
                return float('inf'), float('inf'), float('inf')
            em1 = math.expm1(x)
            rw = max(0.0, self.mtbf_sec * em1 - seg_len)
            rec = em1 * self.recovery_sec
            return em1, rw, rec

        if full_segs > 0:
            f, rw, rec = seg_stats(tau)
            total_failures += full_segs * f
            total_rework += full_segs * rw
            total_recovery += full_segs * rec
        if rem_sec > 1e-6:
            f, rw, rec = seg_stats(rem_sec)
            total_failures += f
            total_rework += rw
            total_recovery += rec

        tot = base_sec + ckpt_write_total + total_rework + total_recovery
        ettr = base_sec / tot if (tot > 0 and not math.isinf(tot)) else 0.0
        return {
            'num_checkpoints': num_ckpts,
            'checkpoint_write_sec': ckpt_write_total,
            'rework_sec': total_rework,
            'recovery_sec': total_recovery,
            'expected_failures': total_failures,
            'ettr': ettr,
        }

    def checkpoint_overhead_seconds(self):
        """Checkpoint write blocking time over the run."""
        return self.reliability_breakdown()['checkpoint_write_sec']

    def fault_overhead_seconds(self):
        """Wasted rework + recovery time due to failures."""
        rel = self.reliability_breakdown()
        return rel['rework_sec'] + rel['recovery_sec']

    def total_time_seconds(self):
        """Total wall-clock training time = steady compute + ckpt write + rework + recovery."""
        rel = self.reliability_breakdown()
        return (
            self.training_time_seconds()
            + rel['checkpoint_write_sec']
            + rel['rework_sec']
            + rel['recovery_sec']
        )

    def total_time_days(self):
        return self.total_time_seconds() / 86400.0

    def card_hours(self):
        return (self.total_time_seconds() / 3600.0) * self.num_gpu

    def cost_per_million_tokens(self, cost_per_card_hour=2.0):
        """Cost per million training tokens in USD (default $2/GPU-h per DeepSeek-V3 report)."""
        total_cost = self.card_hours() * cost_per_card_hour
        million_tokens = self.tokens / 1e6
        return total_cost / million_tokens if million_tokens > 0 else 0.0

    def deficit(self):
        """Fractional time excess over 100% MFU ideal minimum: (T_total - T_min) / T_min."""
        optimum_time = self.theoretical_min_seconds()
        actual_time = self.total_time_seconds()
        return (actual_time - optimum_time) / optimum_time if optimum_time > 0 else 0.0

    def time_ledger(self):
        """Exact five-term time ledger T = T_compute + W_mem + W_host + W_comm + W_idle.

        T_compute and W_idle are exact and unscaled.
        W_comm is estimated from TP/DP collective volume over NVLink / RDMA (0 when num_gpu == 1),
        capped at the steady-state MFU gap; the remainder splits into W_host and W_mem via host_share.
        """
        t_compute = self.theoretical_min_seconds()
        base_sec = self.training_time_seconds()
        mfu_gap = max(0.0, base_sec - t_compute)

        rel = self.reliability_breakdown()
        w_idle = rel['checkpoint_write_sec'] + rel['rework_sec'] + rel['recovery_sec']

        # Estimate exposed collective communication per step from model & topology inputs
        tp = max(1, min(self.tp, self.num_gpu))
        pp = max(1, min(self.pp, self.num_gpu // tp))
        dp = max(1, self.num_gpu // (tp * pp))
        num_steps = max(1.0, self.tokens / self.gbs_tokens)

        # Estimate layers & hidden dim from params (N ≈ 12 * L * h^2, L ≈ 80 for 70B)
        layers = max(16, int(round(32 * (self.model_params / 8e9) ** 0.35)))
        hidden = int(math.sqrt(self.model_params / (12.0 * layers)))

        comm_per_step_sec = 0.0
        if tp > 1:
            act_bytes_layer = (self.gbs_tokens / dp) * hidden * 2.0
            tp_vol = 4.0 * (layers / float(pp)) * act_bytes_layer * (2.0 * (tp - 1) / tp)
            tp_bw = (self.gpu.nvlink_gbs / 2.0) * 1e9 if tp <= 8 else 50e9
            # Assume 50% overlap of TP comm with GEMM (e.g. Async TP / SP overlap)
            comm_per_step_sec += 0.5 * (tp_vol / tp_bw)
        if dp > 1:
            grad_bytes = 2.0 * self.model_params / (tp * pp)
            dp_vol = grad_bytes * (2.0 * (dp - 1) / dp)
            # Assume 75% overlap of DP gradient AllReduce with backward pass
            comm_per_step_sec += 0.25 * (dp_vol / 50e9)

        w_comm = min(mfu_gap, comm_per_step_sec * num_steps)
        non_comm_gap = max(0.0, mfu_gap - w_comm)
        w_host = non_comm_gap * self.host_share
        w_mem = non_comm_gap - w_host
        total = t_compute + w_mem + w_host + w_comm + w_idle

        return {
            't_compute_sec': t_compute,
            'w_mem_sec': w_mem,
            'w_host_sec': w_host,
            'w_comm_sec': w_comm,
            'w_idle_sec': w_idle,
            'total_sec': total,
            'reliability': rel,
        }


def _build_plan(args):
    model_params = parse_size(args.model)
    tokens = parse_size(args.tokens)
    return TrainPlan(
        model_params,
        tokens,
        args.gpu,
        args.num_gpu,
        mfu=args.mfu,
        checkpoint_hours=args.checkpoint_hours,
        ckpt_write_sec=args.ckpt_write_sec,
        mtbf_hours=args.mtbf_hours,
        recovery_sec=args.recovery_sec,
        precision=args.precision,
    )


def cmd_plan(args):
    """Show training plan with Daly-derived checkpoint & fault overhead."""
    plan = _build_plan(args)
    rel = plan.reliability_breakdown()
    base_days = plan.training_time_seconds() / 86400.0
    ckpt_days = rel['checkpoint_write_sec'] / 86400.0
    rework_days = rel['rework_sec'] / 86400.0
    recov_days = rel['recovery_sec'] / 86400.0
    total_days = plan.total_time_days()

    print('Training Plan')
    print('=' * 80)
    print(f'Model             {args.model:>20} ({plan.model_params / 1e9:.1f}B params)')
    print(f'Tokens            {args.tokens:>20} ({plan.tokens / 1e12:.2f}T tokens)')
    print(f'GPU               {plan.gpu.name:>20} ({plan.precision.upper()} dense peak {plan.peak_tflops_per_gpu():.0f} TFLOPS)')
    print(f'Count             {args.num_gpu:>20} cards (job MTBF {plan.mtbf_hours:.2f} h)')
    print(f'Peak throughput   {plan.peak_flops_per_sec() / 1e15:>20.2f} PF/s (all GPUs)')
    print(f'MFU target        {args.mfu * 100:>20.1f}%')
    print(f'Effective FP/s    {plan.effective_flops_per_sec() / 1e15:>20.2f} PF/s')
    print()
    print(f'Total FLOPs       {plan.compute_flops() / 1e18:>20.2f} EF')
    print(f'Training time     {base_days:>20.2f} days (steady compute @ MFU)')
    print(f'Ckpt interval     {plan.checkpoint_hours:>20.2f} hours (write block {plan.ckpt_write_sec:.0f} s, {rel["num_checkpoints"]} dumps)')
    print(f'Ckpt write OH     {ckpt_days:>20.3f} days ({ckpt_days / base_days * 100:.2f}%)')
    print(f'Fault rework      {rework_days:>20.3f} days ({rel["expected_failures"]:.1f} expected failures)')
    print(f'Fault recovery    {recov_days:>20.3f} days ({plan.recovery_sec:.0f} s/restart)')
    print(f'Total wall time   {total_days:>20.2f} days (ETTR {rel["ettr"] * 100:.1f}%)')
    print()
    print(f'Card-hours        {plan.card_hours():>20,.0f} GPU-hours')
    print(f'Total cost        ${plan.card_hours() * args.cost_per_hour:>19,.0f} (@ ${args.cost_per_hour:.2f}/GPU-h)')
    print(f'Cost/M tokens     ${plan.cost_per_million_tokens(args.cost_per_hour):>19.2f}')
    print(f'Deficit vs 100%   {plan.deficit() * 100:>19.1f}%')


def cmd_deficit(args):
    """Show exact additive time deficit breakdown vs 100% MFU ideal minimum."""
    plan = _build_plan(args)
    rel = plan.reliability_breakdown()
    opt_d = plan.theoretical_min_seconds() / 86400.0
    base_d = plan.training_time_seconds() / 86400.0
    mfu_gap_d = base_d - opt_d
    ckpt_d = rel['checkpoint_write_sec'] / 86400.0
    rework_d = rel['rework_sec'] / 86400.0
    recov_d = rel['recovery_sec'] / 86400.0
    tot_d = plan.total_time_days()

    print('Time Budget Breakdown (additive)')
    print('=' * 80)
    print(f'Compute (6NT / peak)            {opt_d:>14.3f} days (theoretical min @ 100% MFU)')
    print(f'+ MFU gap ({plan.mfu * 100:.0f}% vs 100%)        {mfu_gap_d:>14.3f} days (subtotal {base_d:.2f} days)')
    print(f'+ Checkpoint writes             {ckpt_d:>14.3f} days ({rel["num_checkpoints"]} × {plan.ckpt_write_sec:.0f} s)')
    print(f'+ Failure rework                {rework_d:>14.3f} days ({rel["expected_failures"]:.1f} failures)')
    print(f'+ Failure recovery              {recov_d:>14.3f} days ({plan.recovery_sec:.0f} s/restart)')
    print('-' * 80)
    print(f'Total wall time                 {tot_d:>14.3f} days (ETTR {rel["ettr"] * 100:.1f}%)')


def cmd_ledger(args):
    """Show exact five-term time ledger without distorting T_compute or W_idle."""
    plan = _build_plan(args)
    lg = plan.time_ledger()
    tot = lg['total_sec']

    print('Full Time Ledger: T = T_compute + W_mem + W_host + W_comm + W_idle')
    print('=' * 80)
    print(f'Model                {args.model:>20} ({plan.model_params / 1e9:.1f}B params)')
    print(f'Tokens               {args.tokens:>20} ({plan.tokens / 1e12:.2f}T tokens)')
    print(f'GPUs                 {args.num_gpu:>20} × {plan.gpu.name} ({plan.precision.upper()})')
    print(f'MFU target / ETTR    {plan.mfu * 100:>13.1f}% / {lg["reliability"]["ettr"] * 100:.1f}%')
    print()
    print(f'{"Category":32} {"Seconds":>14} {"Days":>10} {"% Total":>10}')
    print('-' * 72)
    rows = [
        ('T_compute (6NT / peak, exact)', lg['t_compute_sec']),
        ('W_mem (HBM/stall share of gap)', lg['w_mem_sec']),
        ('W_host (sync/launch share)', lg['w_host_sec']),
        ('W_comm (TP/DP exposed comm)', lg['w_comm_sec']),
        ('W_idle (ckpt+rework+recovery)', lg['w_idle_sec']),
    ]
    for label, sec in rows:
        print(f'{label:32} {sec:>14.0f} {sec / 86400:>10.2f} {sec / tot * 100:>9.1f}%')
    print('-' * 72)
    print(f'{"Total":32} {tot:>14.0f} {tot / 86400:>10.2f} {100.0:>9.1f}%')
    print()
    print(f'End-to-end efficiency (T_compute / T)  {lg["t_compute_sec"] / tot * 100:>10.1f}% (= MFU × ETTR)')
    print(f'Card-hours                             {plan.card_hours():>10,.0f}')
    print(f'Cost/M tokens (@ ${args.cost_per_hour:.2f}/GPU-h)         ${plan.cost_per_million_tokens(args.cost_per_hour):>9.2f}')


def main():
    parser = argparse.ArgumentParser(
        description='Training plan simulator: GPU-24 capstone',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest='cmd', help='command')

    def add_common(p):
        p.add_argument('--model', required=True, help='model size (e.g., 70b, 405b)')
        p.add_argument('--tokens', required=True, help='training tokens (e.g., 1t, 15.6t)')
        p.add_argument('--gpu', default='h100-sxm', help='GPU type in common/specs.py')
        p.add_argument('--num-gpu', type=int, required=True, help='number of GPUs')
        p.add_argument('--mfu', type=float, default=0.43, help='steady-state MFU (default 0.43, Llama 3 range 0.38-0.43)')
        p.add_argument('--precision', default='bf16', choices=['bf16', 'fp8'], help='training GEMM precision')
        p.add_argument('--checkpoint-hours', type=float, default=None,
                       help='checkpoint interval in hours (default: Daly optimum)')
        p.add_argument('--ckpt-write-sec', type=float, default=30.0,
                       help='checkpoint blocking write time in seconds (default 30s two-stage async)')
        p.add_argument('--mtbf-hours', type=float, default=None,
                       help='job MTBF in hours (default: scaled from Llama 3 16384-GPU rate)')
        p.add_argument('--recovery-sec', type=float, default=300.0,
                       help='restart & checkpoint load time per failure in seconds (default 300s)')
        p.add_argument('--cost-per-hour', type=float, default=2.0,
                       help='GPU rental cost per hour in USD (default $2.0 per DeepSeek-V3 report)')

    p_plan = subparsers.add_parser('plan', help='show training plan')
    add_common(p_plan)
    p_plan.set_defaults(func=cmd_plan)

    p_def = subparsers.add_parser('deficit', help='show additive time deficit breakdown')
    add_common(p_def)
    p_def.set_defaults(func=cmd_deficit)

    p_led = subparsers.add_parser('ledger', help='show five-term time ledger')
    add_common(p_led)
    p_led.set_defaults(func=cmd_ledger)

    args = parser.parse_args()
    if args.cmd is None:
        parser.print_help()
        return

    args.func(args)


if __name__ == '__main__':
    main()
