"""Test GPU-23 推理系统：严格校验 KV 账本、TP 并发、HBM 容量检查、MHA 基准、Prefill Roofline、KV 传输与 DistServe Goodput。"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', 'common'))

from sim_kv import (  # noqa: E402
    kv_bytes_per_token,
    kv_bytes_per_token_per_gpu,
    kv_bytes_per_request,
    kv_bytes_per_request_per_gpu,
    mha_kv_bytes_per_request,
    compute_weight_bytes,
    check_hbm_capacity,
    max_concurrent_requests,
    decode_latency_us,
    MODEL_CONFIGS,
)
from sim_decode import decode_time_per_token_us  # noqa: E402
from sim_pd import (  # noqa: E402
    prefill_roofline_details,
    prefill_time_per_batch_ms,
    kv_transfer_time_ms,
    goodput_with_slo,
)
from specs import get  # noqa: E402


def test_kv_accounting_and_opt13b_fp16():
    """验证 KV 公式：Llama 3 70B = 327,680 B/tok；vLLM 论文 OPT-13B FP16 = 819,200 B/tok (~800 KiB)。"""
    cfg_70b = MODEL_CONFIGS['llama-70b-bf16']
    assert kv_bytes_per_token(cfg_70b) == 327680
    assert kv_bytes_per_request(cfg_70b, 16384) == 327680 * 16384  # 5368.7 MB

    # vLLM 论文 (Kwon et al., SOSP 2023)：OPT-13B FP16 完整 K+V：
    # 2 (K+V) * 40 layers * 5120 hidden * 2 bytes (FP16) = 819,200 bytes = 800 KiB/token
    cfg_opt = MODEL_CONFIGS['opt-13b-fp16']
    kv_opt = kv_bytes_per_token(cfg_opt)
    assert kv_opt == 819200, f"OPT-13B FP16 应为 819,200 B/tok (~800 KiB)，实际 {kv_opt}"
    assert kv_opt // 1024 == 800
    # 2048 tokens -> 1.678 GB (~1.6 GiB，匹配论文 "up to 1.6 GB per request")
    assert abs(kv_bytes_per_request(cfg_opt, 2048) / (1024 ** 3) - 1.5625) < 0.01


def test_mha_baseline_includes_num_layers_and_gqa_saves_87p5_pct():
    """验证 MHA 基准必须乘层数 L：Llama 3 70B (80层, 64Q/8KV) 下 GQA 压缩 8x、省 87.5%（而非 -900%）。"""
    cfg_70b = MODEL_CONFIGS['llama-70b-bf16']
    gqa_kv = kv_bytes_per_request(cfg_70b, 16384)
    mha_kv = mha_kv_bytes_per_request(cfg_70b, 16384)

    assert abs(mha_kv / 1e6 - 42949.67) < 0.1, f"MHA 基准应为 42949.7 MB，实际 {mha_kv/1e6:.1f}"
    assert abs(gqa_kv / 1e6 - 5368.71) < 0.1
    assert abs(mha_kv / gqa_kv - 8.0) < 1e-6
    saving_pct = (1.0 - gqa_kv / mha_kv) * 100.0
    assert abs(saving_pct - 87.5) < 1e-6, f"GQA 应省 87.5%，实际 {saving_pct:.1f}%"

    # Llama 3 8B: 32Q / 8KV -> 4x (75% saving)
    cfg_8b = MODEL_CONFIGS['llama-8b-bf16']
    assert abs(mha_kv_bytes_per_request(cfg_8b, 4096) / kv_bytes_per_request(cfg_8b, 4096) - 4.0) < 1e-6


def test_concurrency_divides_kv_by_tp():
    """验证并发数正确除以 TP：Llama 3 70B 在 8×H100 (80 GB) 上 16384 tok 最多 88 并发（非 11），2048 tok 为 711。"""
    gpu = get('h100-sxm')
    cfg = MODEL_CONFIGS['llama-70b-bf16']

    max_16k, avail_16k = max_concurrent_requests(gpu.hbm_gb, 88, cfg, 16384, tp=8)
    assert abs(avail_16k / 1e9 - 59.7025) < 0.05, f"每卡可用 KV 应约 59.70 GB，实际 {avail_16k/1e9:.2f}"
    assert max_16k == 88, f"70B TP=8 16K 并发应为 88（而非 11），实际 {max_16k}"

    max_2k, _ = max_concurrent_requests(gpu.hbm_gb, 88, cfg, 2048, tp=8)
    assert max_2k == 711, f"70B TP=8 2K 并发应为 711，实际 {max_2k}"

    # PagedAttention 收益（vLLM SOSP 2023 §2：连续预留仅 20.4%–38.2% 存实际 token，分页约 2-4x 有效并发）
    contiguous_eff_hi = 0.382
    paged_eff = 0.96  # 仅浪费最后一个未满块 (<4%)
    effective_gain = paged_eff / contiguous_eff_hi
    assert 2.0 < effective_gain < 5.0


def test_hbm_capacity_enforcement_rejects_oom():
    """验证 HBM 容量检查：70B TP=8 16K 下 batch=256 超显存被拒，batch=88 合法；TP=1 单卡放不下 70B。"""
    gpu = get('h100-sxm')
    cfg = MODEL_CONFIGS['llama-70b-bf16']

    cap_ok = check_hbm_capacity(cfg, 88, 16384, gpu.hbm_gb, tp=8)
    assert cap_ok['fits'] is True

    cap_oom = check_hbm_capacity(cfg, 256, 16384, gpu.hbm_gb, tp=8)
    assert cap_oom['fits'] is False
    assert cap_oom['max_batch'] == 88

    # enforce_hbm=True 必须对 OOM 抛 ValueError
    raised = False
    try:
        decode_time_per_token_us(cfg, 256, 16384, gpu.hbm_tbs, tp=8, hbm_gb=gpu.hbm_gb, enforce_hbm=True)
    except ValueError:
        raised = True
    assert raised, "enforce_hbm=True 时对 batch=256 (171.8 GB KV/GPU) 必须报错"

    # 70B TP=1 单卡 80GB 权重就 141.2 GB -> 必须 OOM
    cap_tp1 = check_hbm_capacity(cfg, 1, 2048, gpu.hbm_gb, tp=1)
    assert cap_tp1['fits'] is False and cap_tp1['max_batch'] == 0

    # HBM 带宽下限校验：88 × 16384 -> (17.65 + 59.06) / 3.35 ≈ 22.90 ms
    t_hbm_ms = decode_latency_us(cfg, 88, 16384, gpu.hbm_tbs, tp=8) / 1000.0
    assert abs(t_hbm_ms - 22.90) < 0.05, f"88×16K HBM 下限应约 22.90 ms，实际 {t_hbm_ms:.2f}"


def test_prefill_roofline_is_compute_bound():
    """验证 Prefill 按 Roofline max(FLOPs/Peak, Bytes/BW) 计算：
    70B TP=8, H100 峰值下 B=1 S=4096 约 73.1 ms，B=256 S=4096 约 18.7 s（非带宽的 18.1 ms）。
    """
    gpu = get('h100-sxm')
    cfg = MODEL_CONFIGS['llama-70b-bf16']

    d1 = prefill_roofline_details(cfg, 1, 4096, gpu, tp=8, compute_eff=1.0)
    assert d1['bound'] == 'compute'
    assert abs(d1['time_ms'] - 73.10) < 0.2, f"B=1 S=4096 峰值应约 73.1 ms，实际 {d1['time_ms']:.2f}"

    t256_ms = prefill_time_per_batch_ms(cfg, 256, 4096, gpu, tp=8, compute_eff=1.0)
    assert abs(t256_ms / 1000.0 - 18.71) < 0.1, f"B=256 S=4096 峰值应约 18.71 s，实际 {t256_ms/1000:.2f} s"


def test_kv_transfer_single_transfer_after_prefill():
    """验证 KV 传输只发生一次（预填充结束时），与 TPOT 无关：
    70B, S=4096, TP=8 -> 每卡 167.8 MB -> 50 GB/s RDMA 约 3.36 ms，450 GB/s NVLink 约 0.37 ms。
    """
    cfg = MODEL_CONFIGS['llama-70b-bf16']
    t_rdma = kv_transfer_time_ms(cfg, 4096, tp=8, link_bw_gbs=50.0)
    t_nvl = kv_transfer_time_ms(cfg, 4096, tp=8, link_bw_gbs=450.0)
    assert abs(t_rdma - 3.355) < 0.02, f"RDMA 单次传输应约 3.36 ms，实际 {t_rdma:.2f}"
    assert abs(t_nvl - 0.373) < 0.01, f"NVLink 单次传输应约 0.37 ms，实际 {t_nvl:.2f}"


def test_distserve_goodput_requires_both_ttft_and_tpot_slos():
    """验证 DistServe Goodput 定义：TTFT、TPOT 与 HBM 三者全满足才有非零 goodput，任一超标则严格为 0。"""
    gpu = get('h100-sxm')
    cfg = MODEL_CONFIGS['llama-70b-bf16']

    # B=64, S=4096, out=256: TTFT ≈ 182.8 ms (eff=0.4), TPOT ≈ 9.8 ms -> 宽 SLO (500ms / 30ms) 达标
    r_pass = goodput_with_slo(cfg, gpu, 64, 4096, ttft_slo_ms=500.0, tpot_slo_ms=30.0,
                              decode_output_len=256, tp=8, compute_eff=0.4)
    assert r_pass['meets_slo'] is True
    assert r_pass['goodput_rps'] > 0.0

    # 收紧 TTFT SLO 至 100 ms -> TTFT 超标 -> goodput 必须严格为 0
    r_ttft_fail = goodput_with_slo(cfg, gpu, 64, 4096, ttft_slo_ms=100.0, tpot_slo_ms=30.0,
                                   decode_output_len=256, tp=8, compute_eff=0.4)
    assert r_ttft_fail['meets_slo'] is False
    assert r_ttft_fail['goodput_rps'] == 0.0

    # 收紧 TPOT SLO 至 5 ms -> TPOT 超标 -> goodput 必须严格为 0
    r_tpot_fail = goodput_with_slo(cfg, gpu, 64, 4096, ttft_slo_ms=500.0, tpot_slo_ms=5.0,
                                   decode_output_len=256, tp=8, compute_eff=0.4)
    assert r_tpot_fail['meets_slo'] is False
    assert r_tpot_fail['goodput_rps'] == 0.0

    # Batch=256 at S=16384 -> OOM -> goodput 必须严格为 0
    r_oom = goodput_with_slo(cfg, gpu, 256, 16384, ttft_slo_ms=5000.0, tpot_slo_ms=200.0,
                             decode_output_len=256, tp=8, compute_eff=0.4)
    assert r_oom['fits_hbm'] is False
    assert r_oom['goodput_rps'] == 0.0


if __name__ == '__main__':
    tests = [
        test_kv_accounting_and_opt13b_fp16,
        test_mha_baseline_includes_num_layers_and_gqa_saves_87p5_pct,
        test_concurrency_divides_kv_by_tp,
        test_hbm_capacity_enforcement_rejects_oom,
        test_prefill_roofline_is_compute_bound,
        test_kv_transfer_single_transfer_after_prefill,
        test_distserve_goodput_requires_both_ttft_and_tpot_slos,
    ]
    for fn in tests:
        fn()
        print(f"✓ {fn.__name__}")
    print(f"\n{len(tests)}/{len(tests)} 全部测试通过 ✓")
