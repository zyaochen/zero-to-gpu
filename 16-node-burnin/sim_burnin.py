"""GPU 单机验收判定引擎：计算、显存、NVLink、PCIe、错误、burn-in 六类合格线。
对应 GPU-16 第 2、4、7、9 章。

核心判决逻辑（比例口径，跨代适用）：
  - 计算：BF16 GEMM >= 90% 稠密峰值（H100-SXM: 0.90 × 989 = 890.1 TF）+ 卡间极差 <= 5%
  - 显存：HBM 带宽 >= 85% 标称 + 容量 >= 98% + ECC 双位零容忍 + 温度 < 83°C（WARN 78-83）
  - 互联：NVLink P2P 单向 PASS >= 80% 单向带宽（H100: 360 GB/s）/ WARN 75-80%（337.5-360）/ FAIL < 75%；
          all-reduce busbw PASS >= 80% 单向带宽（360 GB/s）/ WARN 70-80%（315-360）/ FAIL < 70%（< 315）
  - PCIe：Gen5 x16 无降速降宽 + 带宽 >= 80% 编码后理论单向带宽（Gen5 x16: 0.80 × 63.0 = 50.4 GB/s）
  - 错误：按 NVIDIA Xid 目录与 09-driver/sim_xid.py 对齐处置：
          致命硬件 Xid（48/64/74/79/95）零容忍 → FAIL；
          软件/可恢复/GSP 排查类 Xid（13/31/43/45/63/92/94/119/120）→ WARN（119/120 建议重置并排查驱动，非直接 RMA）
  - burn-in：>= 24h（不足给 WARN）+ 掉卡/ECC双位/降频/NCCL失败四个计数全零

整机结论聚合：任一 FAIL → FAIL；无 FAIL 但有 WARN → CONDITIONAL；全 PASS → PASS
退出码：0 = PASS，1 = FAIL（拒收），2 = CONDITIONAL（附条件/待复核）

子命令：
  report  读 JSON 观测数据，输出 PASS/CONDITIONAL/FAIL 判决与逐项实测值

用法：
  python3 sim_burnin.py report samples/healthy_pass.json
  python3 sim_burnin.py report samples/fail_gpu5_slow.json --verbose
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))
from specs import GPUS, get  # noqa: E402

EXIT_CODES = {
    'PASS': 0,
    'FAIL': 1,
    'CONDITIONAL': 2,
}

# NVIDIA Xid 目录处置建议（对齐 https://docs.nvidia.com/deploy/xid-errors/analyzing-xid-catalog.html
# 与 09-driver/sim_xid.py）：
XID_DISPOSAL = {
    # 硬件/显存/NVLink/PCIe 致命 Xid -> FAIL
    48: 'WORKFLOW_XID_48 (DBE ECC, reset GPU / RMA)',
    64: 'RESET_GPU, CONTACT_SUPPORT (row remapper failure)',
    74: 'WORKFLOW_NVLINK_ERR, CONTACT_SUPPORT (check both NVLink ends)',
    79: 'RESTART_BM, CONTACT_SUPPORT (GPU fallen off PCIe bus)',
    95: 'RESET_GPU (uncontained ECC error, check HBM)',
    # 应用/可恢复/GSP 软件排查类 Xid -> WARN (CONDITIONAL)
    13: 'RESTART_APP (graphics engine exception)',
    31: 'RESTART_APP (GPU memory page fault, check app)',
    43: 'IGNORE / RESTART_APP (GPU stopped processing)',
    45: 'CHECK_PRIOR_XID (preemptive cleanup)',
    63: 'IGNORE (ECC row remapping recorded, monitor count)',
    92: 'MONITOR_ECC (high single-bit ECC rate)',
    94: 'RESTART_APP (contained ECC error, monitor)',
    119: 'RESET_GPU, INVESTIGATE_SW (GSP RPC timeout, check driver/fw)',
    120: 'RESET_GPU, INVESTIGATE_SW (GSP error, check driver/fw)',
}

# 合格线参数：比例口径 + 零容忍项（均为仓库验收约定）
THRESHOLDS = {
    'bf16_tflops_ratio': 0.90,      # 计算线：90% 稠密峰值（H100-SXM: 0.90 × 989 = 890.1 TF）
    'fp32_tflops_ratio': 0.90,
    'card_spread_ratio': 0.05,      # 卡间极差线：<= 5%
    'hbm_bw_ratio': 0.85,           # 显存带宽线：85% 标称（H100-SXM: 2.85 TB/s）
    'hbm_cap_ratio': 0.98,          # 显存容量线：98% 标称（H100-SXM: 78.4 GB）
    'hbm_temp_pass_c': 83.0,        # 温度线：>= 83°C FAIL
    'hbm_temp_warn_c': 78.0,        # 温度 WARN 区：78-83°C
    'nvlink_p2p_ratio_pass': 0.80,  # NVLink P2P 单向 PASS：80% 单向带宽（H100: 360 GB/s）
    'nvlink_p2p_ratio_warn': 0.75,  # NVLink P2P WARN 区：75-80%（H100: 337.5-360 GB/s）
    'busbw_ratio_pass': 0.80,       # all-reduce busbw PASS：80% 单向带宽（H100: 360 GB/s）
    'busbw_ratio_warn': 0.70,       # all-reduce busbw WARN 区：70-80%（H100: 315-360 GB/s）
    'pcie_ratio': 0.80,             # PCIe：80% 编码后理论单向带宽（Gen5 x16: 50.4 GB/s）
    'burnin_min_hours': 24.0,       # burn-in：>= 24h
    # 与 NVIDIA Xid Catalog 及 09-driver/sim_xid.py 对齐：
    # 74 (NVLink Error) 归入致命 Xid（CONTACT_SUPPORT）；
    # 119/120 (GSP RPC/Error) 归入告警 Xid（RESET_GPU + INVESTIGATE_SW，先排查软件再决定是否 RMA）
    'fatal_xids': {48, 64, 74, 79, 95},
    'warn_xids': {13, 31, 43, 45, 63, 92, 94, 119, 120},
}


def pcie_gen_theory_gbs(gen, width):
    """PCIe 编码后单向理论带宽（GB/s）。

    各代每 lane 物理速率与编码效率：
      Gen3: 8 GT/s × 128/130
      Gen4: 16 GT/s × 128/130
      Gen5: 32 GT/s × 128/130  -> x16 ≈ 63.02 GB/s 单向（80% 线 = 50.4 GB/s）
      Gen6: 64 GT/s × 236/256  (FLIT payload)
    """
    rates = {
        3: (8.0, 128.0 / 130.0),
        4: (16.0, 128.0 / 130.0),
        5: (32.0, 128.0 / 130.0),
        6: (64.0, 236.0 / 256.0),
    }
    entry = rates.get(gen)
    if not entry:
        return 0.0
    gt_s, eff = entry
    return (gt_s * width / 8.0) * eff


def judge_compute(observations, specs):
    """判：每卡 BF16 TFLOPS（90% 稠密峰值）与卡间极差（<= 5%）。"""
    issues = []
    for precision in ['bf16']:
        field = f'{precision}_tflops'
        values = [obs.get(field, 0) for obs in observations]

        ref = getattr(specs, f'{precision}_tflops', 0)
        if ref == 0:
            continue
        threshold = ref * THRESHOLDS[f'{precision}_tflops_ratio']

        for i, v in enumerate(values):
            if v < threshold:
                issues.append({
                    'level': 'FAIL',
                    'name': f'GPU{i} {precision.upper()} TFLOPS',
                    'actual': v,
                    'requirement': f'>= {threshold:.0f}',
                    'measured': f'{v:.1f}',
                })

        if len(values) > 0 and min(values) > 0:
            avg = sum(values) / len(values)
            spread = (max(values) - min(values)) / avg
            spread_limit = THRESHOLDS['card_spread_ratio']

            level = 'PASS' if spread <= spread_limit else 'FAIL'
            issues.append({
                'level': level,
                'name': f'{precision.upper()} TFLOPS 卡间极差',
                'actual': spread,
                'requirement': f'<= {spread_limit*100:.1f}%',
                'measured': f'{spread*100:.1f}%',
            })

    return issues


def judge_memory(observations, specs):
    """判：HBM 带宽、容量、ECC 双位、温度。"""
    issues = []

    bw_threshold = specs.hbm_tbs * THRESHOLDS['hbm_bw_ratio']
    for i, obs in enumerate(observations):
        bw = obs.get('hbm_bw_tbs', 0)
        if bw < bw_threshold:
            issues.append({
                'level': 'FAIL',
                'name': f'GPU{i} HBM 带宽',
                'actual': bw,
                'requirement': f'>= {bw_threshold:.2f} TB/s',
                'measured': f'{bw:.2f} TB/s',
            })

    cap_threshold = specs.hbm_gb * THRESHOLDS['hbm_cap_ratio']
    for i, obs in enumerate(observations):
        cap = obs.get('hbm_gb', specs.hbm_gb)
        if cap < cap_threshold:
            issues.append({
                'level': 'FAIL',
                'name': f'GPU{i} 显存容量',
                'actual': cap,
                'requirement': f'>= {cap_threshold:.1f} GB',
                'measured': f'{cap:.1f} GB',
            })

    ecc_dbe_total = sum(obs.get('ecc_dbe', 0) for obs in observations)
    if ecc_dbe_total > 0:
        issues.append({
            'level': 'FAIL',
            'name': 'ECC 双位错误',
            'actual': ecc_dbe_total,
            'requirement': '0',
            'measured': str(ecc_dbe_total),
        })

    for i, obs in enumerate(observations):
        temp = obs.get('max_temp_c', 0)
        if temp >= THRESHOLDS['hbm_temp_pass_c']:
            issues.append({
                'level': 'FAIL',
                'name': f'GPU{i} 结温',
                'actual': temp,
                'requirement': f'< {THRESHOLDS["hbm_temp_pass_c"]:.0f}°C',
                'measured': f'{temp:.0f}°C',
            })
        elif temp >= THRESHOLDS['hbm_temp_warn_c']:
            issues.append({
                'level': 'WARN',
                'name': f'GPU{i} 结温',
                'actual': temp,
                'requirement': f'< {THRESHOLDS["hbm_temp_warn_c"]:.0f}°C（余量区）',
                'measured': f'{temp:.0f}°C',
            })

    return issues


def judge_interconnect(observations, specs):
    """判：NVLink P2P 单向 + all-reduce busbw。

    NVLink P2P (per GPU pair through NVSwitch, unidirectional):
      使用 nvlink_gbs / 2 得单向带宽。H100: 900/2 = 450 GB/s
      PASS: >= 0.80 × 450 = 360 GB/s
      WARN: 0.75-0.80 × 450 = 337.5-360 GB/s
      FAIL: < 337.5 GB/s

    all-reduce busbw at large message size:
      PASS: >= 0.80 × per-direction NVLink bandwidth (H100: 360 GB/s)
      WARN: 0.70-0.80 × per-direction (H100: 315-360 GB/s)
      FAIL: < 315 GB/s
      注：NVLS 可推高 busbw，本线作为下界。
    """
    issues = []

    per_dir_bw = specs.nvlink_gbs / 2.0

    for i, obs in enumerate(observations):
        nvlink = obs.get('min_nvlink_gbs', 0)
        pass_threshold = per_dir_bw * THRESHOLDS['nvlink_p2p_ratio_pass']
        warn_threshold = per_dir_bw * THRESHOLDS['nvlink_p2p_ratio_warn']

        if nvlink < warn_threshold:
            issues.append({
                'level': 'FAIL',
                'name': f'GPU{i} NVLink P2P 单向',
                'actual': nvlink,
                'requirement': f'>= {pass_threshold:.0f} GB/s',
                'measured': f'{nvlink:.1f} GB/s',
            })
        elif nvlink < pass_threshold:
            issues.append({
                'level': 'WARN',
                'name': f'GPU{i} NVLink P2P 单向',
                'actual': nvlink,
                'requirement': f'>= {pass_threshold:.0f} GB/s（余量区 {warn_threshold:.1f}-{pass_threshold:.0f}）',
                'measured': f'{nvlink:.1f} GB/s',
            })

    busbw = observations[0].get('busbw_gbs', 0) if observations else 0
    busbw_pass = per_dir_bw * THRESHOLDS['busbw_ratio_pass']
    busbw_warn = per_dir_bw * THRESHOLDS['busbw_ratio_warn']

    if busbw < busbw_warn:
        issues.append({
            'level': 'FAIL',
            'name': 'all-reduce busbw（单向容纳线）',
            'actual': busbw,
            'requirement': f'>= {busbw_pass:.0f} GB/s',
            'measured': f'{busbw:.1f} GB/s',
        })
    elif busbw < busbw_pass:
        issues.append({
            'level': 'WARN',
            'name': 'all-reduce busbw（单向容纳线）',
            'actual': busbw,
            'requirement': f'>= {busbw_pass:.0f} GB/s（余量区 {busbw_warn:.0f}-{busbw_pass:.0f}）',
            'measured': f'{busbw:.1f} GB/s',
        })

    return issues


def judge_pcie(observations, specs):
    """判：PCIe 代际、宽度、带宽（80% 编码后理论单向带宽）。"""
    issues = []

    for i, obs in enumerate(observations):
        gen = obs.get('link_gen', 5)
        width = obs.get('link_width', 16)
        bw = obs.get('bw_gbs', 0)

        theory = pcie_gen_theory_gbs(gen, width)
        expected_gen = 5
        expected_width = 16

        if gen < expected_gen or width < expected_width:
            issues.append({
                'level': 'FAIL',
                'name': f'GPU{i} PCIe 协商',
                'actual': f'Gen{gen} x{width}',
                'requirement': f'Gen{expected_gen} x{expected_width}',
                'measured': f'Gen{gen} x{width}',
            })

        bw_threshold = theory * THRESHOLDS['pcie_ratio']
        if bw < bw_threshold:
            issues.append({
                'level': 'FAIL',
                'name': f'GPU{i} PCIe 带宽',
                'actual': bw,
                'requirement': f'>= {bw_threshold:.1f} GB/s',
                'measured': f'{bw:.1f} GB/s',
            })

    return issues


def judge_errors(xids_list):
    """判：按 NVIDIA Xid 目录与 09-driver 对齐的致命/告警 Xid 分类与处置建议。"""
    issues = []

    fatal = [x for x in xids_list if x.get('code', 0) in THRESHOLDS['fatal_xids']]
    warn = [x for x in xids_list if x.get('code', 0) in THRESHOLDS['warn_xids']]
    unknown = [
        x for x in xids_list
        if x.get('code', 0) not in THRESHOLDS['fatal_xids']
        and x.get('code', 0) not in THRESHOLDS['warn_xids']
    ]

    if fatal:
        fatal_codes = [str(x.get('code')) for x in fatal]
        disposals = sorted({
            f"{x.get('code')}: {XID_DISPOSAL.get(x.get('code'), 'CONTACT_SUPPORT')}"
            for x in fatal
        })
        issues.append({
            'level': 'FAIL',
            'name': '致命 Xid',
            'actual': len(fatal),
            'requirement': f'0（处置: {"; ".join(disposals)}）',
            'measured': f'[{", ".join(fatal_codes)}]',
        })

    if warn:
        warn_codes = [str(x.get('code')) for x in warn]
        disposals = sorted({
            f"{x.get('code')}: {XID_DISPOSAL.get(x.get('code'), 'INVESTIGATE')}"
            for x in warn
        })
        issues.append({
            'level': 'WARN',
            'name': '告警 Xid',
            'actual': len(warn),
            'requirement': f'复查（处置: {"; ".join(disposals)}）',
            'measured': f'[{", ".join(warn_codes)}]',
        })

    if unknown:
        unk_codes = [str(x.get('code')) for x in unknown]
        issues.append({
            'level': 'WARN',
            'name': '未知 Xid',
            'actual': len(unknown),
            'requirement': '查阅 NVIDIA Xid 目录复核',
            'measured': f'[{", ".join(unk_codes)}]',
        })

    return issues


def judge_burnin(burnin_data):
    """判：时长、掉卡、ECC 双位、降频、通信失败。"""
    issues = []

    hours = burnin_data.get('hours', 0)
    if hours < THRESHOLDS['burnin_min_hours']:
        issues.append({
            'level': 'WARN',
            'name': 'burn-in 时长',
            'actual': hours,
            'requirement': f'>= {THRESHOLDS["burnin_min_hours"]:.0f}h',
            'measured': f'{hours:.1f}h',
        })

    for key, display in [
        ('cards_dropped', '掉卡'),
        ('ecc_dbe_total', 'ECC 双位'),
        ('throttle_events', '降频事件'),
        ('nccl_failures', 'NCCL 失败'),
    ]:
        count = burnin_data.get(key, 0)
        if count > 0:
            issues.append({
                'level': 'FAIL',
                'name': f'burn-in {display}',
                'actual': count,
                'requirement': '0',
                'measured': str(count),
            })

    return issues


def aggregate_verdict(all_issues):
    """聚合所有判决：任一 FAIL → FAIL；无 FAIL 但有 WARN → CONDITIONAL；全 PASS → PASS。"""
    has_fail = any(i['level'] == 'FAIL' for i in all_issues)
    has_warn = any(i['level'] == 'WARN' for i in all_issues)

    if has_fail:
        return 'FAIL'
    elif has_warn:
        return 'CONDITIONAL'
    else:
        return 'PASS'


def verdict_exit_code(verdict):
    """返回结论对应的退出码：PASS=0, FAIL=1, CONDITIONAL=2。"""
    return EXIT_CODES[verdict]


def evaluate_observations(data):
    """对一份观测字典做完整六层判决，返回 (verdict, issues, exit_code)。"""
    model_name = data.get('model', 'Unknown')
    normalized = model_name.lower().replace(' ', '').replace('_', '-')
    specs = get(normalized)

    issues = []
    issues.extend(judge_compute(data.get('compute', []), specs))
    issues.extend(judge_memory(data.get('memory', []), specs))
    issues.extend(judge_interconnect(data.get('links', []), specs))
    issues.extend(judge_pcie(data.get('pcie', []), specs))
    issues.extend(judge_errors(data.get('xids', [])))
    issues.extend(judge_burnin(data.get('burnin', {})))

    verdict = aggregate_verdict(issues)
    return verdict, issues, verdict_exit_code(verdict)


def report(args):
    """主入口：读 JSON、判决、打印报告。"""
    try:
        with open(args.observations, 'r') as f:
            data = json.load(f)
    except Exception as e:
        print(f"ERROR: 无法读取 {args.observations}: {e}", file=sys.stderr)
        return 1

    model_name = data.get('model', 'Unknown')
    try:
        verdict, issues, exit_code = evaluate_observations(data)
    except SystemExit:
        print(f"ERROR: 未知模型 {model_name}", file=sys.stderr)
        return 1

    fail_count = sum(1 for i in issues if i['level'] == 'FAIL')
    warn_count = sum(1 for i in issues if i['level'] == 'WARN')

    print(f"机型 {model_name}  结论 {verdict}  FAIL {fail_count}  WARN {warn_count}")
    for issue in issues:
        level_str = f"[{issue['level']:11}]"
        print(f"  {level_str} {issue['name']:20} 实测 {issue['measured']:20} 要求 {issue['requirement']}")

    return exit_code


def main():
    parser = argparse.ArgumentParser(description='GPU 单机验收判定引擎')
    subparsers = parser.add_subparsers(dest='command', help='子命令')

    report_parser = subparsers.add_parser('report', help='读观测 JSON 输出判决')
    report_parser.add_argument('observations', help='观测 JSON 文件路径')
    report_parser.add_argument('--verbose', action='store_true', help='详细输出')
    report_parser.set_defaults(func=report)

    args = parser.parse_args()
    if hasattr(args, 'func'):
        return args.func(args)
    else:
        parser.print_help()
        return 1


if __name__ == '__main__':
    sys.exit(main())
