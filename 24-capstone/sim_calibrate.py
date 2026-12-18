#!/usr/bin/env python3
"""Calibration table: estimated vs actual training metrics for published LLM runs.

Authoritative public anchors (GPU-24 Ch. 4):
  - Llama 3.1 405B (Meta, arXiv 2407.21783 & HF model card):
      405B dense, 15.6T tokens, up to 16,384 H100 SXM (BF16 dense 989 TFLOPS),
      30.84M total H100 GPU-hours -> equivalent 78.43 wall days at 16,384 GPUs.
      Back-solved overall MFU from total GPU-hours = 34.5% (paper Table 4 steady-state MFU = 38%–43%).
  - DeepSeek-V3 (DeepSeek-AI, arXiv 2412.19437 Table 1):
      37B active / 671B total MoE, 14.8T pretraining tokens, 2,048 H800 SXM (FP8 training),
      2.664M pretraining H800 GPU-hours -> equivalent 54.20 wall days at 2,048 GPUs.
      Back-solved overall MFU = 17.3% against native FP8 dense peak (1,979 TFLOPS),
      or 34.6% against BF16 dense peak (989 TFLOPS).

Usage:
  python3 sim_calibrate.py list
  python3 sim_calibrate.py verify llama3-405b [--mfu 0.41 --checkpoint-oh 0.05 --fault-factor 1.08]
  python3 sim_calibrate.py verify deepseek-v3 [--mfu 0.20 --precision fp8]
"""
import argparse
import os
import sys
from dataclasses import dataclass

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))
from specs import GPUS, get


@dataclass(frozen=True)
class PublicRun:
    """Published training run baseline."""
    slug: str
    name: str
    model_params_b: float        # Active params in billions (used in 6*N*T)
    total_tokens_t: float        # Trillions of tokens
    gpu_type: str                # Key in common/specs.py
    precision: str               # Native training precision ('bf16' or 'fp8')
    num_gpu: int                 # Max cluster GPUs from paper
    reported_card_hours: float   # Published GPU-hours
    steady_mfu_note: str         # Paper steady-state MFU note
    source: str                  # Citation

    @property
    def reported_days(self):
        """Equivalent wall-clock days at num_gpu = reported_card_hours / (num_gpu * 24)."""
        return self.reported_card_hours / (self.num_gpu * 24.0)


RUNS = [
    PublicRun(
        slug='llama3-405b',
        name='Llama 3.1 405B',
        model_params_b=405.0,
        total_tokens_t=15.6,
        gpu_type='h100-sxm',
        precision='bf16',
        num_gpu=16384,
        reported_card_hours=30.84e6,
        steady_mfu_note='38%–43% (Table 4 steady-state)',
        source='HF Llama-3.1-405B card (30.84M H100-h) & arXiv 2407.21783 (16,384 H100)',
    ),
    PublicRun(
        slug='deepseek-v3',
        name='DeepSeek-V3 (37B/671B MoE)',
        model_params_b=37.0,
        total_tokens_t=14.8,
        gpu_type='h800',
        precision='fp8',
        num_gpu=2048,
        reported_card_hours=2.664e6,
        steady_mfu_note='FP8 training (180K H800-h / 1T tok)',
        source='arXiv 2412.19437 Table 1 (2.664M pretrain H800-h on 2,048 H800)',
    ),
]


def _peak_tflops(gpu, precision):
    p = precision.lower()
    if p == 'fp8' and gpu.fp8_tflops > 0:
        return gpu.fp8_tflops
    return gpu.bf16_tflops


def compute_flops(model_b, tokens_t):
    """Standard 6 * N * T FLOPs (dense params, or active params approx for MoE)."""
    return 6.0 * (model_b * 1e9) * (tokens_t * 1e12)


def estimate_days(model_b, tokens_t, gpu_type, num_gpu, mfu=0.41, checkpoint_oh=0.05,
                  fault_factor=1.08, precision='bf16'):
    """Estimate total wall-clock days from steady-state MFU plus reliability overhead."""
    gpu = get(gpu_type)
    flops = compute_flops(model_b, tokens_t)
    peak_flops = _peak_tflops(gpu, precision) * 1e12 * num_gpu
    base_seconds = flops / (peak_flops * mfu)
    total_seconds = base_seconds * (1.0 + checkpoint_oh) * fault_factor
    return total_seconds / 86400.0


def estimate_mfu(model_b, tokens_t, gpu_type, num_gpu, reported_days, precision='bf16'):
    """Back-solve overall MFU (including downtime/other stages) from reported days & GPU count."""
    gpu = get(gpu_type)
    flops = compute_flops(model_b, tokens_t)
    reported_seconds = reported_days * 86400.0
    peak_flops = _peak_tflops(gpu, precision) * 1e12 * num_gpu
    return (flops / reported_seconds) / peak_flops


def find_run(query):
    """Match a run by slug or name (case-insensitive, ignoring hyphens/spaces)."""
    norm_q = query.lower().replace('-', '').replace(' ', '').replace('_', '')
    for r in RUNS:
        norm_slug = r.slug.lower().replace('-', '')
        norm_name = r.name.lower().replace('-', '').replace(' ', '')
        if norm_q == norm_slug or norm_q in norm_slug or norm_q in norm_name:
            return r
    return None


def cmd_list():
    """List all public calibration runs with explicit precision口径."""
    print('Public Training Runs for Calibration')
    print('=' * 108)
    print(f'{"Slug":14} {"Model":27} {"Active":>7} {"Tokens":>7} {"GPU":>10} {"#GPU":>6} '
          f'{"GPU-h":>8} {"Eq.Days":>8} {"MFU(BF16)":>10} {"MFU(Nat.)":>10}')
    print('-' * 108)
    for run in RUNS:
        mfu_bf16 = estimate_mfu(run.model_params_b, run.total_tokens_t, run.gpu_type,
                                run.num_gpu, run.reported_days, precision='bf16')
        mfu_nat = estimate_mfu(run.model_params_b, run.total_tokens_t, run.gpu_type,
                               run.num_gpu, run.reported_days, precision=run.precision)
        nat_lbl = f'{mfu_nat * 100:.1f}%({run.precision.upper()})'
        print(f'{run.slug:14} {run.name:27} {run.model_params_b:>6.0f}B {run.total_tokens_t:>6.1f}T '
              f'{get(run.gpu_type).name:>10} {run.num_gpu:>6} {run.reported_card_hours / 1e6:>7.3f}M '
              f'{run.reported_days:>8.2f} {mfu_bf16 * 100:>9.1f}% {nat_lbl:>10}')
    print()
    print('Notes:')
    print('  - Eq.Days = reported GPU-hours / (#GPU * 24).')
    print('  - MFU solved backwards from total GPU-hours includes faults, maintenance, and stage transitions.')
    print('  - DeepSeek-V3 trained in FP8: MFU is 17.3% vs FP8 dense peak (1,979 TF), 34.6% vs BF16 peak (989 TF).')


def cmd_verify(name, mfu=None, checkpoint_oh=0.05, fault_factor=1.08, precision=None):
    """Verify estimation against one public run."""
    run = find_run(name)
    if not run:
        print(f'Not found: {name}. Available slugs: {", ".join(r.slug for r in RUNS)}')
        return

    prec = (precision or run.precision).lower()
    gpu = get(run.gpu_type)
    peak_tf = _peak_tflops(gpu, prec)

    actual_mfu_nat = estimate_mfu(run.model_params_b, run.total_tokens_t, run.gpu_type,
                                  run.num_gpu, run.reported_days, precision=prec)
    actual_mfu_bf16 = estimate_mfu(run.model_params_b, run.total_tokens_t, run.gpu_type,
                                   run.num_gpu, run.reported_days, precision='bf16')

    # Default steady-state MFU input when omitted: paper steady-state anchor
    if mfu is None:
        mfu = 0.41 if run.slug == 'llama3-405b' else (0.20 if prec == 'fp8' else 0.40)

    est_days = estimate_days(run.model_params_b, run.total_tokens_t, run.gpu_type,
                             run.num_gpu, mfu=mfu, checkpoint_oh=checkpoint_oh,
                             fault_factor=fault_factor, precision=prec)

    flops = compute_flops(run.model_params_b, run.total_tokens_t)
    peak_flops = peak_tf * 1e12 * run.num_gpu
    base_days_est = (flops / (peak_flops * mfu)) / 86400.0
    est_ckpt_days = base_days_est * checkpoint_oh
    est_fault_days = (base_days_est + est_ckpt_days) * (fault_factor - 1.0)

    card_hours_reported = run.reported_card_hours
    card_hours_est = est_days * 24.0 * run.num_gpu

    print(f'Verification: {run.name} ({run.slug})')
    print('=' * 80)
    print(f'Source: {run.source}')
    print()
    print('Model & Hardware')
    print(f'  Active params             {run.model_params_b:.0f}B')
    print(f'  Total tokens              {run.total_tokens_t:.2f}T')
    print(f'  GPU / Precision           {gpu.name} / {prec.upper()} (dense peak {peak_tf:.0f} TFLOPS)')
    print(f'  Cluster GPUs              {run.num_gpu:,}')
    print()
    print('Time Accounting')
    print(f'  Reported equiv. days      {run.reported_days:.2f} days (from {card_hours_reported / 1e6:.3f}M GPU-h)')
    print(f'  Estimated (MFU={mfu * 100:.1f}%)    {est_days:.2f} days ({(est_days - run.reported_days) / run.reported_days * 100:+.1f}%)')
    print(f'  Error                     {est_days - run.reported_days:+.2f} days')
    print()
    print('MFU Breakdown')
    print(f'  Peak throughput ({prec.upper():4})    {peak_flops / 1e15:.1f} PF/s')
    print(f'  Back-solved ({prec.upper():4})        {actual_mfu_nat * 100:.1f}% (overall GPU-hours basis)')
    if prec != 'bf16':
        print(f'  Back-solved (BF16)        {actual_mfu_bf16 * 100:.1f}% (BF16 peak basis)')
    print(f'  Paper reference           {run.steady_mfu_note}')
    print(f'  Estimate steady-state MFU {mfu * 100:.1f}%')
    print()
    print('Overhead Attribution (estimated)')
    print(f'  Base compute              {base_days_est:.2f} days')
    print(f'  Checkpoint ({checkpoint_oh * 100:.1f}%)          {est_ckpt_days:.2f} days')
    print(f'  Fault recovery ({(fault_factor - 1) * 100:.1f}%)      {est_fault_days:.2f} days')
    print(f'  Total                     {est_days:.2f} days')
    print()
    print('Card-hours')
    print(f'  Reported card-hours       {card_hours_reported:,.0f}')
    print(f'  Estimated card-hours      {card_hours_est:,.0f} ({(card_hours_est - card_hours_reported) / card_hours_reported * 100:+.1f}%)')


def main():
    parser = argparse.ArgumentParser(description='Calibration table for published LLM training runs')
    subparsers = parser.add_subparsers(dest='cmd')

    subparsers.add_parser('list', help='list all published calibration baselines')

    p_v = subparsers.add_parser('verify', help='verify estimator against a published baseline')
    p_v.add_argument('name', help='slug or name (e.g., llama3-405b, deepseek-v3)')
    p_v.add_argument('--mfu', type=float, default=None, help='steady-state MFU input')
    p_v.add_argument('--checkpoint-oh', type=float, default=0.05, help='checkpoint overhead fraction (default 0.05)')
    p_v.add_argument('--fault-factor', type=float, default=1.08, help='fault multiplier (default 1.08)')
    p_v.add_argument('--precision', default=None, choices=['bf16', 'fp8'], help='override precision basis')

    args = parser.parse_args()
    if args.cmd == 'list':
        cmd_list()
    elif args.cmd == 'verify':
        cmd_verify(args.name, mfu=args.mfu, checkpoint_oh=args.checkpoint_oh,
                   fault_factor=args.fault_factor, precision=args.precision)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
