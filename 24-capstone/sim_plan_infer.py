#!/usr/bin/env python3
"""Inference plan simulator: QPS, context/output lengths, SLO -> instance/card count & unit cost.

GPU-24 inference track: built strictly on common/specs.py hardware specs and GPU-23 roofline models:
  - KV cache/token: 2 * L * num_kv_heads * head_dim * dtype_bytes (divided by min(TP, num_kv_heads) per GPU)
  - Decode TPOT:    (weight/TP + batch * kv_per_req/eff_kv_tp) / HBM_BW + TP_allreduce
  - Prefill TTFT:   max(2 * N * input_len / (TP * Peak_BF16 * prefill_eff), (weight/TP + kv_in/eff_kv_tp) / HBM_BW)
  - Instance count: prefill_instances = ceil(QPS / prefill_rps), decode_instances = ceil((QPS * output_len) / decode_tps)

References:
  - Orca: Yu et al., OSDI 2022 (https://www.usenix.org/system/files/osdi22-yu.pdf)
  - Sarathi-Serve: Agrawal et al., OSDI 2024 (arXiv 2403.02310)
  - DistServe: Zhong et al., OSDI 2024 (arXiv 2401.09670)
  - DeepSeek-V3 cost assumption ($2/GPU-h): arXiv 2412.19437 Table 1

Usage:
  python3 sim_plan_infer.py plan --model 70b --qps 100 --length 4096 --gpu h100-sxm
  python3 sim_plan_infer.py calibrate --model 70b --qps 100 --length 4096 --gpu h100-sxm \
    --actual-cards 64 --actual-ttft-ms 210 --actual-tpot-ms 25
"""
import argparse
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))
from specs import GPUS, get

# Published Transformer architecture profiles (BF16 = 2 B/param)
MODEL_PROFILES = {
    '8b':  {'params_b': 8.03,  'layers': 32,  'hidden': 4096,  'q_heads': 32,  'kv_heads': 8, 'dtype_bytes': 2},
    '70b': {'params_b': 70.6,  'layers': 80,  'hidden': 8192,  'q_heads': 64,  'kv_heads': 8, 'dtype_bytes': 2},
    '405b': {'params_b': 405.0, 'layers': 126, 'hidden': 16384, 'q_heads': 128, 'kv_heads': 8, 'dtype_bytes': 2},
}


def parse_size(s):
    """Parse size like '8b', '70b', '70.6b', '1t' to numeric parameter count."""
    s = str(s).lower().strip()
    if s.endswith('b'):
        return float(s[:-1]) * 1e9
    if s.endswith('t'):
        return float(s[:-1]) * 1e12
    return float(s)


def resolve_profile(model_params):
    """Match a known Llama 3 profile or derive a consistent GQA Transformer profile."""
    params_b = model_params / 1e9
    if abs(params_b - 8.0) <= 0.5:
        return dict(MODEL_PROFILES['8b'])
    if abs(params_b - 70.0) <= 2.0:
        return dict(MODEL_PROFILES['70b'])
    if abs(params_b - 405.0) <= 10.0:
        return dict(MODEL_PROFILES['405b'])

    # Consistent fallback scaling from 70B GQA-8 anchor (head_dim=128)
    scale = max(0.05, params_b / 70.6)
    layers = max(16, int(round(80 * (scale ** 0.35))))
    hidden = max(1024, int(round(math.sqrt(model_params / (12.0 * layers)) / 128.0)) * 128)
    q_heads = max(8, hidden // 128)
    kv_heads = min(q_heads, 8)
    return {
        'params_b': params_b,
        'layers': layers,
        'hidden': hidden,
        'q_heads': q_heads,
        'kv_heads': kv_heads,
        'dtype_bytes': 2,
    }


def _choose_min_tp(weight_bytes, hbm_gb):
    """Select smallest power-of-2 TP where weights + 15% activation leave >=25% HBM for KV."""
    hbm_bytes = hbm_gb * 1e9
    for tp in (1, 2, 4, 8, 16, 32):
        if (weight_bytes / tp) * 1.15 <= hbm_bytes * 0.75:
            return tp
    return 32


class InferencePlan:
    """Roofline-based inference capacity, instance count, and unit cost planner."""

    def __init__(
        self,
        model_params,
        qps,
        avg_length,
        gpu_name,
        batch_size=128,
        ttft_ms=500.0,
        tpot_ms=45.0,
        cost_per_card_hour=2.0,
        tp=None,
        input_ratio=0.75,
        prefill_eff=0.40,
        include_allreduce=True,
    ):
        self.model_params = float(model_params)
        self.profile = resolve_profile(self.model_params)
        # Keep exact profile params when matched (e.g., 70.6B for Llama 3 70B)
        self.exact_params = self.profile['params_b'] * 1e9
        self.qps = float(qps)
        self.avg_length = int(avg_length)
        self.gpu = get(gpu_name)
        self.batch_size = int(batch_size)
        self.ttft_ms = float(ttft_ms)
        self.tpot_ms = float(tpot_ms)
        self.cost_per_card_hour = float(cost_per_card_hour)
        self.input_ratio = float(input_ratio)
        self.prefill_eff = float(prefill_eff)
        self.include_allreduce = bool(include_allreduce)

        self.weight_bytes = self.exact_params * self.profile['dtype_bytes']
        if tp is None:
            # Standardize 70B on 80GB GPUs to 8-GPU node (TP=8) when TP>=4 fits tightly, else min power-of-2
            min_tp = _choose_min_tp(self.weight_bytes, self.gpu.hbm_gb)
            self.tp = 8 if (4 <= min_tp <= 8 and self.profile['params_b'] >= 60.0) else min_tp
        else:
            self.tp = max(1, int(tp))

        self.effective_kv_tp = min(self.tp, self.profile['kv_heads'])

    def kv_cache_per_token_bytes(self):
        """Exact full-model KV bytes/token: 2 * L * kv_heads * head_dim * dtype_bytes."""
        head_dim = self.profile['hidden'] // self.profile['q_heads']
        return 2 * self.profile['layers'] * self.profile['kv_heads'] * head_dim * self.profile['dtype_bytes']

    def kv_cache_per_token_mb(self):
        """Full-model KV cache per token in decimal MB (10^6 bytes)."""
        return self.kv_cache_per_token_bytes() / 1e6

    def kv_per_request_per_gpu_bytes(self, seq_len=None):
        s = self.avg_length if seq_len is None else seq_len
        return (self.kv_cache_per_token_bytes() * s) / float(self.effective_kv_tp)

    def max_batch_size(self):
        """HBM-limited max concurrent decode requests per TP instance."""
        weight_per_gpu = self.weight_bytes / float(self.tp)
        act_per_gpu = weight_per_gpu * 0.15
        avail_kv = self.gpu.hbm_gb * 1e9 - weight_per_gpu - act_per_gpu
        kv_req_gpu = self.kv_per_request_per_gpu_bytes(self.avg_length)
        if avail_kv <= 0 or kv_req_gpu <= 0:
            return 0
        return int(avail_kv // kv_req_gpu)

    def _tp_allreduce_ms(self, batch):
        if not self.include_allreduce or self.tp <= 1:
            return 0.0
        nvlink_unidir = (self.gpu.nvlink_gbs / 2.0) * 1e9
        msg_bytes = batch * self.profile['hidden'] * self.profile['dtype_bytes']
        num_ar = 2 * self.profile['layers']
        ring_factor = 2.0 * (self.tp - 1) / self.tp
        msg_ms = (num_ar * ring_factor * msg_bytes / nvlink_unidir) * 1000.0
        lat_ms = num_ar * 0.008  # 8 us per allreduce
        return msg_ms + lat_ms

    def decode_step_tpot_ms(self, batch):
        """Roofline HBM-bounded TPOT (ms) for a TP instance at given decode batch size."""
        weight_per_gpu = self.weight_bytes / float(self.tp)
        kv_per_gpu = batch * self.kv_per_request_per_gpu_bytes(self.avg_length)
        hbm_ms = (weight_per_gpu + kv_per_gpu) / (self.gpu.hbm_tbs * 1e12) * 1000.0
        return hbm_ms + self._tp_allreduce_ms(batch)

    def effective_batch_size(self):
        """Largest batch <= min(requested batch_size, HBM max_batch) meeting TPOT SLO."""
        hbm_cap = self.max_batch_size()
        upper = min(self.batch_size, hbm_cap)
        if upper <= 0:
            return 0
        # Binary search largest batch with decode_step_tpot_ms(b) <= self.tpot_ms
        if self.decode_step_tpot_ms(1) > self.tpot_ms:
            return 1  # Return 1 and flag SLO violation
        lo, hi = 1, upper
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self.decode_step_tpot_ms(mid) <= self.tpot_ms:
                lo = mid
            else:
                hi = mid - 1
        return lo

    def estimated_tpot_ms(self):
        """Roofline-estimated TPOT (ms) at effective batch size."""
        b = self.effective_batch_size()
        return self.decode_step_tpot_ms(max(1, b))

    def decode_tokens_per_second_per_instance(self):
        """Output tokens/sec sustained by one TP-GPU decode instance at effective batch."""
        b = self.effective_batch_size()
        if b <= 0:
            return 0.0
        tpot_sec = self.decode_step_tpot_ms(b) / 1000.0
        return b / tpot_sec

    def decode_tokens_per_second_per_gpu(self):
        """Output tokens/sec per GPU on a decode instance."""
        return self.decode_tokens_per_second_per_instance() / float(self.tp)

    def prefill_duration_ms(self, num_tokens, compute_eff=None):
        """Roofline prefill TTFT (ms): max(FLOPs / (TP * Peak * eff), Bytes / HBM_BW)."""
        eff = self.prefill_eff if compute_eff is None else compute_eff
        flops_per_gpu = (2.0 * self.exact_params * num_tokens) / float(self.tp)
        t_compute_ms = flops_per_gpu / (self.gpu.bf16_tflops * 1e12 * eff) * 1000.0

        weight_per_gpu = self.weight_bytes / float(self.tp)
        kv_write_gpu = self.kv_per_request_per_gpu_bytes(num_tokens)
        t_mem_ms = (weight_per_gpu + kv_write_gpu) / (self.gpu.hbm_tbs * 1e12) * 1000.0
        return max(t_compute_ms, t_mem_ms)

    def instance_breakdown(self):
        """Compute prefill instances, decode instances, total cards, and SLO status."""
        input_len = max(1, int(round(self.avg_length * self.input_ratio)))
        output_len = max(1, self.avg_length - input_len)

        ttft_ms = self.prefill_duration_ms(input_len)
        prefill_rps_per_inst = 1000.0 / ttft_ms if ttft_ms > 0 else 0.0
        prefill_instances = max(1, int(math.ceil(self.qps / prefill_rps_per_inst))) if prefill_rps_per_inst > 0 else 0

        decode_tps_inst = self.decode_tokens_per_second_per_instance()
        needed_output_tps = self.qps * output_len
        decode_instances = max(1, int(math.ceil(needed_output_tps / decode_tps_inst))) if decode_tps_inst > 0 else 0

        total_instances = prefill_instances + decode_instances
        total_cards = total_instances * self.tp
        tpot_est = self.estimated_tpot_ms()

        return {
            'input_len': input_len,
            'output_len': output_len,
            'ttft_ms': ttft_ms,
            'tpot_ms': tpot_est,
            'meets_ttft': ttft_ms <= self.ttft_ms,
            'meets_tpot': tpot_est <= self.tpot_ms,
            'hbm_max_batch': self.max_batch_size(),
            'eff_batch': self.effective_batch_size(),
            'prefill_rps_per_inst': prefill_rps_per_inst,
            'decode_tps_per_inst': decode_tps_inst,
            'prefill_instances': prefill_instances,
            'decode_instances': decode_instances,
            'total_instances': total_instances,
            'total_cards': total_cards,
        }

    def cards_needed_for_qps(self):
        return self.instance_breakdown()['total_cards']

    def decode_unit_cost_per_million_tokens(self):
        """Decode-instance cost per 1M output tokens at full instance decode capacity."""
        inst_tps = self.decode_tokens_per_second_per_instance()
        if inst_tps <= 0:
            return float('inf')
        inst_cost_per_hr = self.tp * self.cost_per_card_hour
        million_tok_per_hr = (inst_tps * 3600.0) / 1e6
        return inst_cost_per_hr / million_tok_per_hr

    def cost_per_million_tokens(self):
        """End-to-end fleet cost (prefill + decode GPUs) per 1M output tokens at target QPS."""
        bd = self.instance_breakdown()
        fleet_cost_per_hr = bd['total_cards'] * self.cost_per_card_hour
        million_out_tok_per_hr = (self.qps * bd['output_len'] * 3600.0) / 1e6
        return fleet_cost_per_hr / million_out_tok_per_hr if million_out_tok_per_hr > 0 else 0.0


def _build_infer_plan(args):
    model_params = parse_size(args.model)
    return InferencePlan(
        model_params,
        args.qps,
        args.length,
        args.gpu,
        batch_size=args.batch,
        ttft_ms=args.ttft_ms,
        tpot_ms=args.tpot_ms,
        cost_per_card_hour=args.cost_per_hour,
        tp=args.tp,
        input_ratio=args.input_ratio,
        prefill_eff=args.prefill_eff,
    )


def cmd_plan(args):
    """Show roofline-based inference plan."""
    plan = _build_infer_plan(args)
    bd = plan.instance_breakdown()

    print('Inference Plan (Roofline + KV Capacity)')
    print('=' * 80)
    print(f'Model                  {args.model:>18} ({plan.profile["params_b"]:.1f}B, L={plan.profile["layers"]}, KV_h={plan.profile["kv_heads"]})')
    print(f'GPU / Instance TP      {plan.gpu.name:>18} (TP={plan.tp}, HBM={plan.gpu.hbm_gb} GB @ {plan.gpu.hbm_tbs} TB/s)')
    print(f'Traffic                {args.qps:>18.1f} QPS (in={bd["input_len"]}, out={bd["output_len"]}, total={args.length} tok)')
    print()
    print(f'KV cache / token       {plan.kv_cache_per_token_mb():>18.4f} MB ({plan.kv_cache_per_token_bytes():,} B)')
    print(f'HBM batch cap / inst   {bd["hbm_max_batch"]:>18} req (requested {args.batch}, effective {bd["eff_batch"]})')
    print(f'Est TTFT vs SLO        {bd["ttft_ms"]:>15.1f} ms (SLO {args.ttft_ms:.0f} ms, {"OK" if bd["meets_ttft"] else "VIOLATED"})')
    print(f'Est TPOT vs SLO        {bd["tpot_ms"]:>15.2f} ms (SLO {args.tpot_ms:.1f} ms, {"OK" if bd["meets_tpot"] else "VIOLATED"})')
    print()
    print(f'Prefill capacity/inst  {bd["prefill_rps_per_inst"]:>18.2f} req/s -> {bd["prefill_instances"]} inst ({bd["prefill_instances"] * plan.tp} GPUs)')
    print(f'Decode capacity/inst   {bd["decode_tps_per_inst"]:>18.1f} tok/s -> {bd["decode_instances"]} inst ({bd["decode_instances"] * plan.tp} GPUs)')
    print(f'Total cards needed     {bd["total_cards"]:>18} GPUs ({bd["total_instances"]} × TP={plan.tp} PD instances)')
    print()
    print(f'Decode unit cost/M tok ${plan.decode_unit_cost_per_million_tokens():>17.3f} (at 100% decode inst util, @ ${args.cost_per_hour:.2f}/GPU-h)')
    print(f'Fleet cost/M out tok   ${plan.cost_per_million_tokens():>17.3f} (incl. prefill + decode GPUs)')


def cmd_calibrate(args):
    """Compare roofline-derived estimates against actual measured metrics."""
    plan = _build_infer_plan(args)
    bd = plan.instance_breakdown()
    est_cards = bd['total_cards']
    est_ttft = bd['ttft_ms']
    est_tpot = bd['tpot_ms']

    implied_prefill_eff = plan.prefill_eff * (est_ttft / args.actual_ttft_ms) if args.actual_ttft_ms > 0 else 0.0
    implied_hbm_eff = (est_tpot / args.actual_tpot_ms) if args.actual_tpot_ms > 0 else 0.0

    print('Inference Calibration: Roofline Estimate vs. Actual')
    print('=' * 80)
    print(f'{"Metric":22} {"Roofline Est":>16} {"Actual":>16} {"Delta":>16}')
    print('-' * 80)
    print(f'{"Cards needed":22} {est_cards:>16} {args.actual_cards:>16} {(args.actual_cards - est_cards) / est_cards * 100:>+15.1f}%')
    print(f'{"TTFT (ms)":22} {est_ttft:>16.1f} {args.actual_ttft_ms:>16.1f} {(args.actual_ttft_ms - est_ttft) / est_ttft * 100:>+15.1f}%')
    print(f'{"TPOT (ms)":22} {est_tpot:>16.2f} {args.actual_tpot_ms:>16.2f} {(args.actual_tpot_ms - est_tpot) / est_tpot * 100:>+15.1f}%')
    print()
    print(f'Implied prefill compute eff: {implied_prefill_eff * 100:.1f}% (assumed {plan.prefill_eff * 100:.1f}%)')
    print(f'Implied decode HBM eff:      {implied_hbm_eff * 100:.1f}% of roofline floor')


def main():
    parser = argparse.ArgumentParser(
        description='Inference plan simulator: GPU-24 capstone',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest='cmd', help='command')

    def add_common(p):
        p.add_argument('--model', required=True, help='model size (e.g., 8b, 70b, 405b)')
        p.add_argument('--qps', type=float, required=True, help='queries per second')
        p.add_argument('--length', type=int, required=True, help='total sequence length (input + output tokens)')
        p.add_argument('--gpu', default='h100-sxm', help='GPU type in common/specs.py')
        p.add_argument('--tp', type=int, default=None, help='TP per instance (default: auto from HBM)')
        p.add_argument('--batch', type=int, default=128, help='target max decode batch per instance')
        p.add_argument('--ttft-ms', type=float, default=500.0, help='TTFT SLO in ms')
        p.add_argument('--tpot-ms', type=float, default=45.0, help='TPOT SLO in ms')
        p.add_argument('--input-ratio', type=float, default=0.75, help='fraction of length that is prompt input')
        p.add_argument('--prefill-eff', type=float, default=0.40, help='prefill compute efficiency vs dense peak')
        p.add_argument('--cost-per-hour', type=float, default=2.0, help='GPU rental cost per hour ($)')

    p_plan = subparsers.add_parser('plan', help='show inference plan')
    add_common(p_plan)
    p_plan.set_defaults(func=cmd_plan)

    p_cal = subparsers.add_parser('calibrate', help='compare roofline estimates vs actuals')
    add_common(p_cal)
    p_cal.add_argument('--actual-cards', type=int, required=True, help='actual cards deployed')
    p_cal.add_argument('--actual-ttft-ms', type=float, required=True, help='actual TTFT in ms')
    p_cal.add_argument('--actual-tpot-ms', type=float, required=True, help='actual TPOT in ms')
    p_cal.set_defaults(func=cmd_calibrate)

    args = parser.parse_args()
    if args.cmd is None:
        parser.print_help()
        return

    args.func(args)


if __name__ == '__main__':
    main()
