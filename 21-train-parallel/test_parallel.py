#!/usr/bin/env python3
"""GPU-21 训练并行单元测试：严格核对 ZeRO 模型状态、Megatron 激活、统一 TP/DP 通信、1F1B 气泡与显存可行性。"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))

from sim_memory import (  # noqa: E402
    calc_model_state_bytes,
    calc_activation_bytes,
    calc_tp_comm_bytes,
    calc_dp_comm_bytes,
)
from sim_parallel import calc_mfu, search_schemes  # noqa: E402
from specs import get  # noqa: E402


def test_zero_paper_7p5b_64gpu():
    """复现 Rajbhandari et al. (2020) ZeRO 论文 Table 2：7.5B 模型、64 卡，16 字节/参数口径。

    论文数字：
      - 纯 DP：   120.0 GB
      - ZeRO-1：  31.4 GB
      - ZeRO-2：  16.6 GB
      - ZeRO-3：  1.88 GB (~1.9 GB)
    """
    params = 7.5e9
    dp_gb = calc_model_state_bytes(params, dp_deg=64, strategy='dp')['total_bytes'] / 1e9
    z1_gb = calc_model_state_bytes(params, dp_deg=64, strategy='zero1')['total_bytes'] / 1e9
    z2_gb = calc_model_state_bytes(params, dp_deg=64, strategy='zero2')['total_bytes'] / 1e9
    z3_gb = calc_model_state_bytes(params, dp_deg=64, strategy='zero3')['total_bytes'] / 1e9

    assert abs(dp_gb - 120.0) < 0.01, f"纯 DP 应为 120.0 GB，实际 {dp_gb:.2f}"
    assert abs(z1_gb - 31.41) < 0.05, f"ZeRO-1 应为 31.4 GB，实际 {z1_gb:.2f}"
    assert abs(z2_gb - 16.64) < 0.05, f"ZeRO-2 应为 16.6 GB，实际 {z2_gb:.2f}"
    assert abs(z3_gb - 1.875) < 0.01, f"ZeRO-3 应为 1.88 GB，实际 {z3_gb:.3f}"

    # 8B 模型在 64 卡上应与 sim_parallel.py 口径完全一致
    r_par = calc_mfu(8.0, 1e6, 8192, 32, 1, 1, 64, 'h100-sxm', hidden_dim=4096)
    r_mem_dp = calc_model_state_bytes(8e9, dp_deg=64, strategy='dp')['total_bytes'] / 1e9
    r_mem_z3 = calc_model_state_bytes(8e9, dp_deg=64, strategy='zero3')['total_bytes'] / 1e9
    assert abs(r_par['model_state_gb'] - r_mem_dp) < 1e-6
    assert abs(r_par['zero3_gb'] - r_mem_z3) < 1e-6
    assert abs(r_mem_dp - 128.0) < 1e-6
    assert abs(r_mem_z3 - 2.0) < 1e-6


def test_megatron_activation_memory():
    """验证 Korthikanti et al. (2022) 激活公式：8B 规模 (s=8192, b=1, h=4096, a=32, L=32)。

    - 不重算：32 * 8192 * 4096 * (34 + 320) ≈ 380.10 GB
    - 选择性重算（TP=1）：32 * 8192 * 4096 * 34 ≈ 36.51 GB
    - 选择性重算 + SP（TP=8）：36.51 / 8 ≈ 4.56 GB
    """
    act_none_gb = calc_activation_bytes(8192, 4096, 32, num_heads=32, microbatch=1, tp_deg=1, recompute='none') / 1e9
    act_sel_gb = calc_activation_bytes(8192, 4096, 32, num_heads=32, microbatch=1, tp_deg=1, recompute='selective') / 1e9
    act_sel_tp8_gb = calc_activation_bytes(8192, 4096, 32, num_heads=32, microbatch=1, tp_deg=8, recompute='selective') / 1e9

    assert abs(act_none_gb - 380.1046) < 0.05, f"不重算激活应约 380.1 GB，实际 {act_none_gb:.2f}"
    assert abs(act_sel_gb - 36.5072) < 0.05, f"选择性重算激活应约 36.5 GB，实际 {act_sel_gb:.2f}"
    assert abs(act_sel_tp8_gb - 4.5634) < 0.02, f"选择性重算+SP(TP=8)应约 4.56 GB，实际 {act_sel_tp8_gb:.2f}"
    assert act_none_gb > 10.0 * act_sel_gb


def test_1f1b_bubble_formula_and_threshold():
    """验证 1F1B 气泡公式 (p-1)/m，明确区分可接受配置（m >= 4p，气泡 < 25%）与过高气泡。"""
    assert abs((8 - 1) / 64 - 0.109375) < 1e-6  # p=8, m=64 -> 10.94%
    assert abs((4 - 1) / 16 - 0.1875) < 1e-6    # p=4, m=16 -> 18.75%

    # 合理配置要求 m >= 4p（气泡 < 25%）
    for p, m in [(2, 16), (4, 32), (8, 64)]:
        bubble = (p - 1) / m
        assert m >= 4 * p and bubble < 0.25, f"p={p}, m={m}: 气泡 {bubble:.1%} 应 < 25%"

    # p=4,m=4 (75%) 和 p=8,m=8 (87.5%) 气泡过大，不可判为合理
    for p, m in [(4, 4), (8, 8)]:
        bubble = (p - 1) / m
        assert bubble >= 0.75, f"p={p}, m={m} 气泡应 >= 75%"


def test_unified_tp_and_dp_allreduce():
    """验证 sim_memory.py 与 sim_parallel.py 共享同一套 TP/DP AllReduce 公式。"""
    gpu = get('h100-sxm')
    # 8B, L=32, h=4096, gbs=8192 tokens, TP=8, PP=1, DP=1
    tp_bytes = calc_tp_comm_bytes(8192, 4096, 32, tp_deg=8, pp_deg=1, dp_deg=1)
    expected_tp_bytes = 4 * 32 * (8192 * 4096 * 2) * (2 * 7 / 8)  # 15.032 GB
    assert abs(tp_bytes - expected_tp_bytes) < 1.0
    assert abs(tp_bytes / 1e9 - 15.032) < 0.01

    nvlink_unidir = gpu.nvlink_gbs / 2.0  # 450 GB/s
    tp_ms = tp_bytes / (nvlink_unidir * 1e9) * 1000.0
    assert abs(tp_ms - 33.405) < 0.05

    # 校验 calc_mfu 输出的 tp_bytes/dp_bytes 与 sim_memory 完全相等
    r = calc_mfu(8.0, 1e6, 8192, 32, 8, 2, 4, 'h100-sxm', hidden_dim=4096)
    expected_tp_64 = calc_tp_comm_bytes(1e6, 4096, 32, tp_deg=8, pp_deg=2, dp_deg=4)
    expected_dp_64 = calc_dp_comm_bytes(8e9, tp_deg=8, pp_deg=2, dp_deg=4)
    assert abs(r['tp_bytes'] - expected_tp_64) < 1.0
    assert abs(r['dp_bytes'] - expected_dp_64) < 1.0
    # DP: 2 * 8e9 / 16 = 1 GB shard, ring factor 2*3/4 = 1.5 -> 1.5 GB -> 30.0 ms @ 50 GB/s
    assert abs(expected_dp_64 / 1e9 - 1.5) < 1e-6
    assert abs(r['dp_us'] / 1000.0 - 30.0) < 0.01


def test_mfu_properties_and_fp8_partial_speedup():
    """验证 MFU 单调性及 FP8 按 GEMM 占比加速（整步时间不会天真减半）。"""
    r_base = calc_mfu(8.0, 1e6, 8192, 32, 8, 2, 4, 'h100-sxm', kernel_eff=0.8, overlap=0.5, hidden_dim=4096)
    assert 0 < r_base['mfu'] <= 80.0

    r_less_overlap = calc_mfu(8.0, 1e6, 8192, 32, 8, 2, 4, 'h100-sxm', kernel_eff=0.8, overlap=0.2, hidden_dim=4096)
    assert r_less_overlap['mfu'] < r_base['mfu']

    r_more_pp = calc_mfu(8.0, 1e6, 8192, 32, 8, 4, 2, 'h100-sxm', kernel_eff=0.8, overlap=0.5, hidden_dim=4096)
    assert r_more_pp['mfu'] < r_base['mfu']

    # FP8 仅加速 GEMM 占比 80%，整步计算加速应严格介于 1.0x 与 2.0x 之间
    r_fp8 = calc_mfu(8.0, 1e6, 8192, 32, 8, 2, 4, 'h100-sxm', kernel_eff=0.8, overlap=0.5,
                     hidden_dim=4096, dtype='fp8', gemm_frac=0.8)
    compute_speedup = r_base['compute_us'] / r_fp8['compute_us']
    assert 1.5 < compute_speedup < 1.8, f"gemm_frac=0.8 时计算加速应约 1.67x，实际 {compute_speedup:.2f}x"
    assert r_fp8['total_us'] < r_base['total_us']


def test_search_feasibility_includes_activations():
    """方案搜索必须计入激活显存并剔除 OOM 组合。

    8B, s=8192, L=32, h=4096, 64x H100 (80 GB):
    - recompute='none' 时 TP=1,PP=1,DP=64 仅激活就要 380.1 GB，必须判为不可行并被剔除；
      TP=8 + SP 激活降至 47.5 GB，配合模型并行与分片可行。
    - recompute='selective' 时 TP=1,PP=1,DP=64 激活 36.5 GB，ZeRO-1（33.5+36.5=70.0 GB > 68 GB 预算）不够，
      需要 ZeRO-2（17.8+36.5=54.3 GB）。
    """
    r_no_recomp_tp1 = calc_mfu(8.0, 4e6, 8192, 32, 1, 1, 64, 'h100-sxm', hidden_dim=4096, recompute='none')
    assert not r_no_recomp_tp1['feasible'], "不重算时 TP=1 激活 380 GB 必须判为不可行"
    assert r_no_recomp_tp1['needs_strategy'] == '放不下'

    r_no_recomp_tp8 = calc_mfu(8.0, 4e6, 8192, 32, 8, 2, 4, 'h100-sxm', hidden_dim=4096, recompute='none')
    assert r_no_recomp_tp8['feasible']

    r_sel_tp1 = calc_mfu(8.0, 4e6, 8192, 32, 1, 1, 64, 'h100-sxm', hidden_dim=4096, recompute='selective')
    assert r_sel_tp1['feasible']
    assert r_sel_tp1['needs_strategy'] == 'ZeRO-2', f"应需 ZeRO-2，实际 {r_sel_tp1['needs_strategy']}"

    # search_schemes(recompute='none') 必须过滤掉 TP=1/2/4 的不可行方案
    feasible, infeasible = search_schemes(
        8.0, 4e6, 8192, 32, 64, tp_max=8, pp_max=4, gpu_name='h100-sxm',
        hidden_dim=4096, recompute='none',
    )
    assert len(infeasible) > 0, "不重算时应有被剔除的 OOM 组合"
    assert all(c['feasible'] for c in feasible)
    assert all(c['tp'] >= 8 for c in feasible), "不重算 380 GB 激活时仅 TP>=8 能放下"


def main():
    tests = [
        ("ZeRO 论文 7.5B/64卡 16B 口径", test_zero_paper_7p5b_64gpu),
        ("Megatron 激活显存公式", test_megatron_activation_memory),
        ("1F1B 气泡公式与阈值", test_1f1b_bubble_formula_and_threshold),
        ("统一 TP/DP AllReduce 通信", test_unified_tp_and_dp_allreduce),
        ("MFU 单调性与 FP8 加速", test_mfu_properties_and_fp8_partial_speedup),
        ("方案搜索含激活显存可行性", test_search_feasibility_includes_activations),
    ]

    passed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"✓ {name}")
            passed += 1
        except AssertionError as e:
            print(f"✗ {name}: {e}")

    print(f"\n{passed}/{len(tests)} 通过")
    return 0 if passed == len(tests) else 1


if __name__ == '__main__':
    sys.exit(main())
