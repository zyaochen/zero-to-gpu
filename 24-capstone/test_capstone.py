#!/usr/bin/env python3
"""Unit tests for GPU-24 capstone: training plan, inference plan, and public calibration."""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', 'common'))

from sim_plan_train import TrainPlan, parse_size, daly_optimum_seconds  # noqa: E402
from sim_plan_infer import InferencePlan  # noqa: E402
from sim_calibrate import compute_flops, estimate_mfu, estimate_days, find_run, RUNS  # noqa: E402


def test_parse_size_supports_decimals():
    """parse_size must accept decimal T/B values such as Llama 3's 15.6t and 70.6b."""
    assert parse_size('15.6t') == 15.6e12
    assert parse_size('70.6b') == 70.6e9
    assert parse_size('1t') == 1e12


def test_train_flops_and_daly_dynamic_checkpoint_overhead():
    """Checkpoint & fault overhead must respond dynamically to interval and MTBF (not hardcoded 50%)."""
    plan_opt = TrainPlan(70e9, 1e12, 'h100-sxm', 512, mfu=0.43, ckpt_write_sec=30.0, recovery_sec=300.0)
    assert plan_opt.compute_flops() == 6 * 70e9 * 1e12
    assert abs(plan_opt.peak_flops_per_sec() - 989e12 * 512) < 1e11

    # Pure steady-state compute for 70B, 1T, 512 H100 @ 43% MFU ≈ 22.33 days (GPU-24 Ch. 3)
    assert abs(plan_opt.training_time_seconds() / 86400.0 - 22.33) < 0.05

    # Daly-derived checkpoint write OH at 512 GPUs (MTBF ~99h, 30s write) is small (~0.5–1.5%), NOT 50%
    oh_ratio = plan_opt.checkpoint_overhead_seconds() / plan_opt.training_time_seconds()
    assert 0.001 < oh_ratio < 0.05, f"Daly ckpt write OH should be <5%, got {oh_ratio:.2%}"

    # Changing checkpoint_hours from 1h to 24h must decrease write OH and increase rework OH
    plan_1h = TrainPlan(70e9, 1e12, 'h100-sxm', 512, mfu=0.43, checkpoint_hours=1.0, ckpt_write_sec=60.0)
    plan_24h = TrainPlan(70e9, 1e12, 'h100-sxm', 512, mfu=0.43, checkpoint_hours=24.0, ckpt_write_sec=60.0)
    assert plan_1h.checkpoint_overhead_seconds() > plan_24h.checkpoint_overhead_seconds() * 10.0
    assert plan_24h.fault_overhead_seconds() > plan_1h.fault_overhead_seconds() * 5.0


def test_time_ledger_exact_additive_without_distorting_t_compute():
    """T = T_compute + W_mem + W_host + W_comm + W_idle must hold exactly with unscaled T_compute and W_idle."""
    plan = TrainPlan(70e9, 1e12, 'h100-sxm', 512, mfu=0.43)
    lg = plan.time_ledger()
    exact_t_compute = plan.compute_flops() / plan.peak_flops_per_sec()
    exact_w_idle = plan.checkpoint_overhead_seconds() + plan.fault_overhead_seconds()

    assert abs(lg['t_compute_sec'] - exact_t_compute) < 1e-3, "T_compute must not be distorted by rescaling"
    assert abs(lg['w_idle_sec'] - exact_w_idle) < 1e-3, "W_idle must equal exact ckpt + rework + recovery"
    summed = lg['t_compute_sec'] + lg['w_mem_sec'] + lg['w_host_sec'] + lg['w_comm_sec'] + lg['w_idle_sec']
    assert abs(summed - plan.total_time_seconds()) < 1e-3
    # End-to-end efficiency T_compute / T == MFU * ETTR
    assert abs((lg['t_compute_sec'] / lg['total_sec']) - (plan.mfu * lg['reliability']['ettr'])) < 1e-6


def test_infer_plan_roofline_and_kv_accuracy():
    """InferencePlan must match GPU-23/24 exact Llama 3 70B & 8B KV, batch cap, TPOT, prefill, and cost."""
    # Llama 3 70B on 8x H100, 16384 tok context, $2/GPU-h (GPU-24 Ch. 7 & 8)
    p70_16k = InferencePlan(70e9, qps=10.0, avg_length=16384, gpu_name='h100-sxm',
                            batch_size=88, ttft_ms=500, tpot_ms=45, cost_per_card_hour=2.0,
                            tp=8, include_allreduce=False)
    assert p70_16k.kv_cache_per_token_bytes() == 327680
    assert abs(p70_16k.kv_cache_per_token_mb() - 0.32768) < 1e-5
    assert p70_16k.max_batch_size() == 88
    # HBM floor at B=88, L=16384: 22.90 ms -> ~3843 tok/s -> ~$1.157 / M tokens at $2/GPU-h
    assert abs(p70_16k.decode_step_tpot_ms(88) - 22.90) < 0.05
    assert abs(p70_16k.decode_tokens_per_second_per_instance() - 3843.3) < 10.0
    assert abs(p70_16k.decode_unit_cost_per_million_tokens() - 1.157) < 0.01

    # 2048 tok context -> ~7.47 ms, ~11780 tok/s, ~$0.377 / M tokens (cost ratio ~3.07x)
    p70_2k = InferencePlan(70e9, qps=10.0, avg_length=2048, gpu_name='h100-sxm',
                           batch_size=88, ttft_ms=500, tpot_ms=45, cost_per_card_hour=2.0,
                           tp=8, include_allreduce=False)
    assert abs(p70_2k.decode_step_tpot_ms(88) - 7.47) < 0.05
    assert abs(p70_2k.decode_unit_cost_per_million_tokens() - 0.377) < 0.01

    # Prefill roofline peak (eff=1.0) for 4096 tok on 8x H100 -> 73.1 ms
    assert abs(p70_16k.prefill_duration_ms(4096, compute_eff=1.0) - 73.10) < 0.2

    # 8B vs 70B and batch/TPOT SLO must actually change cards needed
    p8 = InferencePlan(8e9, qps=100.0, avg_length=4096, gpu_name='h100-sxm', batch_size=64, tpot_ms=30)
    p70 = InferencePlan(70e9, qps=100.0, avg_length=4096, gpu_name='h100-sxm', batch_size=64, tpot_ms=30)
    p70_tight = InferencePlan(70e9, qps=100.0, avg_length=4096, gpu_name='h100-sxm', batch_size=64, tpot_ms=8)
    assert p8.kv_cache_per_token_bytes() == 131072
    assert p70.cards_needed_for_qps() > p8.cards_needed_for_qps()
    assert p70_tight.cards_needed_for_qps() > p70.cards_needed_for_qps()


def test_calibration_llama3_and_deepseek_precision_calibers():
    """Verify non-circular calibration against published Llama 3 405B & DeepSeek-V3 runs."""
    # Slug lookup must work for README commands
    llama = find_run('llama3-405b')
    ds = find_run('deepseek-v3')
    assert llama is not None and ds is not None
    assert llama.num_gpu == 16384
    assert abs(llama.reported_days - (30.84e6 / (16384 * 24))) < 1e-6

    # Back-solved overall MFU (GPU-24 Ch. 4):
    # Llama 3.1 405B (BF16) = 34.5%; DeepSeek-V3 = 34.6% (BF16 peak) / 17.3% (native FP8 peak)
    llama_mfu = estimate_mfu(llama.model_params_b, llama.total_tokens_t, llama.gpu_type,
                             llama.num_gpu, llama.reported_days, precision='bf16')
    assert abs(llama_mfu - 0.345) < 0.005, f"Llama 3 overall MFU should be ~34.5%, got {llama_mfu:.3f}"

    ds_mfu_bf16 = estimate_mfu(ds.model_params_b, ds.total_tokens_t, ds.gpu_type,
                               ds.num_gpu, ds.reported_days, precision='bf16')
    ds_mfu_fp8 = estimate_mfu(ds.model_params_b, ds.total_tokens_t, ds.gpu_type,
                              ds.num_gpu, ds.reported_days, precision='fp8')
    assert abs(ds_mfu_bf16 - 0.346) < 0.005, f"DeepSeek-V3 BF16-basis MFU should be ~34.6%, got {ds_mfu_bf16:.3f}"
    assert abs(ds_mfu_fp8 - 0.173) < 0.005, f"DeepSeek-V3 FP8-basis MFU should be ~17.3%, got {ds_mfu_fp8:.3f}"
    assert abs(ds_mfu_bf16 / ds_mfu_fp8 - (1979.0 / 989.0)) < 0.01

    # Non-circular check: Llama 3 paper Table 4 steady-state MFU (41%) + 5% ckpt + 8% fault
    # independently predicts ~74.8 days vs 78.4 days reported (within 10%, not back-solved circularly!)
    est_days = estimate_days(llama.model_params_b, llama.total_tokens_t, llama.gpu_type,
                             llama.num_gpu, mfu=0.41, checkpoint_oh=0.05, fault_factor=1.08, precision='bf16')
    err_pct = abs(est_days - llama.reported_days) / llama.reported_days * 100.0
    assert err_pct < 10.0, f"Independent Llama 3 estimate error {err_pct:.1f}% too high"


def test_flops_formula_dense_transformer():
    """6 * N * T for 175B params and 0.3T tokens = 3.15e23 FLOPs."""
    assert compute_flops(175, 0.3) == 315e21


if __name__ == '__main__':
    fails = 0
    for k, v in list(globals().items()):
        if k.startswith('test_') and callable(v):
            try:
                v()
                print('ok  ', k)
            except AssertionError as e:
                fails += 1
                print('FAIL', k, e)
    sys.exit(fails)
