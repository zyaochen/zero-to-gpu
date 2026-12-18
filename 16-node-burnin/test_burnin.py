"""验收判定引擎测试：覆盖六条合格线边界、Xid 目录对齐、退出码与聚合逻辑。

Run:
  python3 test_burnin.py
  pytest test_burnin.py
"""
import json
import os
import re
import subprocess
import sys
import tempfile

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SIM_SCRIPT = os.path.join(BASE_DIR, 'sim_burnin.py')
SAMPLES_DIR = os.path.join(BASE_DIR, 'samples')

sys.path.insert(0, BASE_DIR)
from sim_burnin import EXIT_CODES, pcie_gen_theory_gbs, evaluate_observations


def h100_base():
    """H100 基础健康观测（合成样本，BF16 >= 890.1 TF，NVLink P2P 单向 >= 360 GB/s）。"""
    return {
        'model': 'H100-SXM',
        'compute': [{'gpu': i, 'bf16_tflops': 915.0, 'fp32_tflops': 56.8} for i in range(8)],
        'memory': [{'gpu': i, 'hbm_bw_tbs': 2.92, 'hbm_gb': 79.5, 'ecc_dbe': 0, 'max_temp_c': 75.0} for i in range(8)],
        'links': [{'gpu': i, 'min_nvlink_gbs': 385.0, 'busbw_gbs': 380.0} for i in range(8)],
        'pcie': [{'gpu': i, 'link_gen': 5, 'link_width': 16, 'bw_gbs': 51.2} for i in range(8)],
        'xids': [],
        'burnin': {'hours': 24.5, 'cards_dropped': 0, 'ecc_dbe_total': 0, 'throttle_events': 0, 'nccl_failures': 0},
    }


def run_judge(data):
    """通过 CLI 运行判定引擎，返回 (returncode, stdout+stderr)。"""
    with tempfile.NamedTemporaryFile('w', suffix='.json', delete=False) as f:
        json.dump(data, f)
        tmp_json = f.name
    try:
        result = subprocess.run(
            [sys.executable, SIM_SCRIPT, 'report', tmp_json],
            capture_output=True, text=True, timeout=10,
        )
        return result.returncode, result.stdout + result.stderr
    finally:
        if os.path.exists(tmp_json):
            os.remove(tmp_json)


def extract_verdict(output):
    """从输出解析 PASS/FAIL/CONDITIONAL。"""
    for line in output.split('\n'):
        if '结论' in line:
            match = re.search(r'结论\s+(\w+)', line)
            if match:
                return match.group(1)
    return None


def test_1_compute_bf16_pass():
    """计算线：BF16 915 TF >= 890.1 TF (0.90 × 989) 合格线 → PASS (exit 0)。"""
    code, output = run_judge(h100_base())
    assert extract_verdict(output) == 'PASS', output
    assert code == 0, f"Expected exit 0 for PASS, got {code}"
    assert 'BF16 TFLOPS 卡间极差' in output


def test_2_compute_bf16_fail():
    """计算线：BF16 850 TF < 890.1 TF → FAIL (exit 1)，要求显示 >= 890。"""
    data = h100_base()
    data['compute'][5]['bf16_tflops'] = 850.0
    code, output = run_judge(data)
    assert extract_verdict(output) == 'FAIL', output
    assert code == 1
    assert '[FAIL' in output and 'GPU5' in output and '>= 890' in output


def test_3_compute_cross_gen_a100():
    """计算线比例口径跨代生效：A100-SXM (312 TF × 0.90 = 280.8 TF)。"""
    data = h100_base()
    data['model'] = 'A100-SXM'
    data['compute'] = [{'gpu': i, 'bf16_tflops': 290.0, 'fp32_tflops': 18.0} for i in range(8)]
    data['memory'] = [{'gpu': i, 'hbm_bw_tbs': 1.80, 'hbm_gb': 79.5, 'ecc_dbe': 0, 'max_temp_c': 75.0} for i in range(8)]
    data['links'] = [{'gpu': i, 'min_nvlink_gbs': 260.0, 'busbw_gbs': 250.0} for i in range(8)]
    verdict, _, exit_code = evaluate_observations(data)
    assert verdict == 'PASS' and exit_code == 0

    data['compute'][0]['bf16_tflops'] = 270.0  # < 280.8
    verdict, _, exit_code = evaluate_observations(data)
    assert verdict == 'FAIL' and exit_code == 1


def test_4_compute_spread_fail():
    """计算线：卡间极差 > 5% → FAIL（即使所有卡均高于 890 TF）。"""
    data = h100_base()
    data['compute'][0]['bf16_tflops'] = 895.0
    data['compute'][1]['bf16_tflops'] = 960.0  # spread > 7% > 5%
    code, output = run_judge(data)
    assert extract_verdict(output) == 'FAIL', output
    assert code == 1
    assert 'BF16 TFLOPS 卡间极差' in output


def test_5_hbm_bw_cap_ecc_temp():
    """显存线：HBM 带宽、容量、ECC 双位零容忍、结温 FAIL 与 WARN 边界。"""
    d = h100_base()
    d['memory'][2]['hbm_bw_tbs'] = 2.40  # < 2.8475
    code, out = run_judge(d)
    assert extract_verdict(out) == 'FAIL' and code == 1 and 'GPU2 HBM 带宽' in out

    d = h100_base()
    d['memory'][4]['hbm_gb'] = 76.8  # < 78.4
    code, out = run_judge(d)
    assert extract_verdict(out) == 'FAIL' and code == 1 and 'GPU4 显存容量' in out

    d = h100_base()
    d['memory'][0]['ecc_dbe'] = 1
    code, out = run_judge(d)
    assert extract_verdict(out) == 'FAIL' and code == 1 and 'ECC 双位错误' in out

    d = h100_base()
    d['memory'][5]['max_temp_c'] = 84.0  # >= 83 FAIL
    code, out = run_judge(d)
    assert extract_verdict(out) == 'FAIL' and code == 1 and 'GPU5 结温' in out

    d = h100_base()
    d['memory'][1]['max_temp_c'] = 81.0  # 78-83 WARN -> CONDITIONAL (exit 2)
    code, out = run_judge(d)
    assert extract_verdict(out) == 'CONDITIONAL' and code == EXIT_CODES['CONDITIONAL'] == 2
    assert '[WARN' in out and '结温' in out


def test_6_interconnect_nvlink_and_busbw():
    """互联线：NVLink P2P 单向与 all-reduce busbw 三区边界（PASS/WARN/FAIL）。"""
    # NVLink FAIL (< 337.5)
    d = h100_base()
    d['links'][2]['min_nvlink_gbs'] = 320.0
    code, out = run_judge(d)
    assert extract_verdict(out) == 'FAIL' and code == 1 and 'GPU2 NVLink P2P 单向' in out

    # NVLink WARN (337.5 <= x < 360)
    d = h100_base()
    d['links'][2]['min_nvlink_gbs'] = 350.0
    code, out = run_judge(d)
    assert extract_verdict(out) == 'CONDITIONAL' and code == 2

    # busbw FAIL (< 315 = 0.70 * 450)
    d = h100_base()
    d['links'][0]['busbw_gbs'] = 300.0
    code, out = run_judge(d)
    assert extract_verdict(out) == 'FAIL' and code == 1 and 'all-reduce busbw' in out

    # busbw WARN (315 <= x < 360)
    d = h100_base()
    d['links'][0]['busbw_gbs'] = 330.0
    code, out = run_judge(d)
    assert extract_verdict(out) == 'CONDITIONAL' and code == 2


def test_7_pcie_gen_and_bandwidth():
    """PCIe 线：Gen5 x16 理论单向 ~63.0 GB/s，80% 合格线 50.4 GB/s，降代或降速均 FAIL。"""
    theory = pcie_gen_theory_gbs(5, 16)
    assert 62.9 < theory < 63.1, f"Gen5 x16 theory should be ~63.0 GB/s, got {theory}"
    assert abs(theory * 0.80 - 50.41) < 0.1

    d = h100_base()
    d['pcie'][6]['link_gen'] = 4
    code, out = run_judge(d)
    assert extract_verdict(out) == 'FAIL' and code == 1 and 'GPU6 PCIe 协商' in out

    # Gen5 x16 但实测 45.0 GB/s < 50.4 GB/s -> 必须 FAIL（旧代码错用 32 GB/s 理论值会漏报）
    d = h100_base()
    d['pcie'][1]['bw_gbs'] = 45.0
    code, out = run_judge(d)
    assert extract_verdict(out) == 'FAIL' and code == 1 and 'GPU1 PCIe 带宽' in out


def test_8_xid_catalog_alignment():
    """Xid 分类与 NVIDIA Xid 目录及 09-driver/sim_xid.py 对齐。"""
    # 硬件致命 Xid：48, 64, 74 (NVLink Error), 79, 95 -> FAIL (exit 1)
    for fatal_code in (48, 64, 74, 79, 95):
        d = h100_base()
        d['xids'] = [{'timestamp': '2026-11-05T10:30:15Z', 'code': fatal_code, 'gpu': 2}]
        code, out = run_judge(d)
        assert extract_verdict(out) == 'FAIL', f"Xid {fatal_code} must be FAIL:\n{out}"
        assert code == 1
        assert '致命 Xid' in out and str(fatal_code) in out

    # Xid 74 处置应包含 CONTACT_SUPPORT / NVLink 提示
    d74 = h100_base()
    d74['xids'] = [{'timestamp': '2026-11-05T10:30:15Z', 'code': 74, 'gpu': 1}]
    _, out74 = run_judge(d74)
    assert 'CONTACT_SUPPORT' in out74

    # Xid 119/120 (GSP RPC/Error)：目录建议 RESET_GPU + INVESTIGATE_SW，归 WARN/CONDITIONAL (exit 2)
    for gsp_code in (119, 120):
        d = h100_base()
        d['xids'] = [{'timestamp': '2026-11-05T10:30:15Z', 'code': gsp_code, 'gpu': 0}]
        code, out = run_judge(d)
        assert extract_verdict(out) == 'CONDITIONAL', f"Xid {gsp_code} should be CONDITIONAL:\n{out}"
        assert code == 2
        assert 'INVESTIGATE_SW' in out

    # 应用/可恢复 Xid：31, 63, 94 -> WARN/CONDITIONAL (exit 2)
    for warn_code in (31, 63, 94):
        d = h100_base()
        d['xids'] = [{'timestamp': '2026-11-05T10:30:15Z', 'code': warn_code, 'gpu': 0}]
        code, out = run_judge(d)
        assert extract_verdict(out) == 'CONDITIONAL', f"Xid {warn_code} should be CONDITIONAL:\n{out}"
        assert code == 2


def test_9_burnin_rules_and_aggregation():
    """burn-in 线与整机聚合：短测 WARN→CONDITIONAL(2)，故障计数>0→FAIL(1)，WARN+FAIL→FAIL(1)。"""
    d = h100_base()
    d['burnin']['hours'] = 12.0
    code, out = run_judge(d)
    assert extract_verdict(out) == 'CONDITIONAL' and code == 2 and 'burn-in 时长' in out

    d = h100_base()
    d['burnin']['cards_dropped'] = 1
    code, out = run_judge(d)
    assert extract_verdict(out) == 'FAIL' and code == 1 and '掉卡' in out

    # 多项 WARN + 单项 FAIL → FAIL (exit 1)
    d = h100_base()
    d['memory'][0]['max_temp_c'] = 80.0
    d['burnin']['hours'] = 12.0
    d['compute'][1]['bf16_tflops'] = 850.0
    code, out = run_judge(d)
    assert extract_verdict(out) == 'FAIL' and code == 1


def test_10_sample_files_verdicts_and_exit_codes():
    """仓库内置 4 份样例 JSON 的结论与退出码必须全部准确。"""
    expected = [
        ('healthy_pass.json', 'PASS', 0),
        ('fail_gpu5_slow.json', 'FAIL', 1),
        ('fail_link_xid.json', 'FAIL', 1),
        ('warn_temp_short_burn.json', 'CONDITIONAL', 2),
    ]
    for fname, exp_verdict, exp_code in expected:
        path = os.path.join(SAMPLES_DIR, fname)
        result = subprocess.run(
            [sys.executable, SIM_SCRIPT, 'report', path],
            capture_output=True, text=True, timeout=10,
        )
        out = result.stdout + result.stderr
        assert extract_verdict(out) == exp_verdict, f"{fname}: expected {exp_verdict}, got:\n{out}"
        assert result.returncode == exp_code, f"{fname}: expected exit {exp_code}, got {result.returncode}"


if __name__ == '__main__':
    tests = [
        test_1_compute_bf16_pass,
        test_2_compute_bf16_fail,
        test_3_compute_cross_gen_a100,
        test_4_compute_spread_fail,
        test_5_hbm_bw_cap_ecc_temp,
        test_6_interconnect_nvlink_and_busbw,
        test_7_pcie_gen_and_bandwidth,
        test_8_xid_catalog_alignment,
        test_9_burnin_rules_and_aggregation,
        test_10_sample_files_verdicts_and_exit_codes,
    ]

    passed = 0
    for fn in tests:
        try:
            fn()
            print(f"PASS  {fn.__name__}")
            passed += 1
        except AssertionError as e:
            print(f"FAIL  {fn.__name__}: {e}")
        except Exception as e:
            print(f"ERROR {fn.__name__}: {type(e).__name__}: {e}")

    print(f"\n{passed}/{len(tests)} tests passed")
    sys.exit(0 if passed == len(tests) else 1)
