"""NCCL-tests (all_reduce_perf) 日志解析与单机带宽验收判定器（CPU）。对应 GPU-13 第 6-7 章。

支持真实 nccl-tests `all_reduce_perf` 列格式：
  #       size         count      type   redop    root     time   algbw   busbw #wrong     time   algbw   busbw #wrong
    1073741824     268435456     float     sum      -1   4908.3  218.76  382.83      0   4895.0  219.36  383.88      0

口径说明：
  - algbw = size / time（用于估算一次操作耗时）
  - busbw = algbw × 2(n-1)/n（用于和硬件每方向链路带宽直接对比，与卡数无关）
  - 大消息（>= 256 MB）反映稳态链路带宽，小消息反映固定延迟，验收带宽以大消息行为准。
  - PASS >= 80%、WARN 50%–80%、FAIL < 50% 为仓库约定验收线，上线前应替换为同机型实测基线。

子命令：
  parse      解析单份 all_reduce_perf 日志（标明是否为合成样例）
  batch      批量扫描目录下所有 nccl-tests 日志
  threshold  打印各代 NVLink / PCIe 每方向上限与 PASS/WARN 线

用法：
  python3 sim_nccl_check.py threshold
  python3 sim_nccl_check.py parse nccl_test_h100_8gpu_good.log
  python3 sim_nccl_check.py parse nccl_test_h100_8gpu_pcie_hybrid.log
"""
import argparse
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))
from specs import GPUS  # noqa: E402

# 真实 nccl-tests all_reduce_perf 数据行正则：
# size count type redop root oop_time oop_algbw oop_busbw oop_wrong [ip_time ip_algbw ip_busbw ip_wrong]
ALLREDUCE_ROW_RE = re.compile(
    r'^\s*(\d+)\s+(\d+)\s+(\w+)\s+(\w+)\s+(-?\d+)\s+'
    r'([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+|N/A)'
    r'(?:\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+|N/A))?\s*$'
)
RANK_LINE_RE = re.compile(r'^#\s+Rank\s+(\d+)\s+Group\s+\d+\s+Pid\s+\d+\s+on\s+\S+\s+device\s+\d+')

# 每卡每方向带宽天花板（GB/s），NVLink 3–6 直接取自 common/specs.py
EXPECTED_BUSBW: Dict[Tuple[str, int], float] = {
    ('nvlink3', 8): GPUS['a100-sxm'].nvlink_gbs / 2,  # 300 GB/s
    ('nvlink4', 8): GPUS['h100-sxm'].nvlink_gbs / 2,  # 450 GB/s
    ('nvlink5', 8): GPUS['b200'].nvlink_gbs / 2,      # 900 GB/s
    ('nvlink6', 8): GPUS['rubin'].nvlink_gbs / 2,     # 1500 GB/s (preliminary)
    ('pcie-gen5-x16', 8): 63.015,
}
PASS_RATIO, WARN_RATIO = 0.80, 0.50  # 仓库约定阈值，非厂商官方数字
LARGE_MSG_BYTES = 256 * 1024 * 1024  # >= 256 MiB 视为大消息带宽验收区间


def fmt_bytes(n: int) -> str:
    if n >= 1024 ** 3:
        return f'{n / (1024 ** 3):.1f} GiB'
    if n >= 1024 ** 2:
        return f'{n / (1024 ** 2):.0f} MiB'
    if n >= 1024:
        return f'{n / 1024:.0f} KiB'
    return f'{n} B'


def parse_nccl_log_file(filename: str) -> Tuple[Dict[str, object], List[Dict[str, object]]]:
    """解析真实 nccl-tests all_reduce_perf 日志，返回 (config, rows)。"""
    with open(filename, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    config: Dict[str, object] = {
        'gpu_count': 0,
        'synthetic_fixture': False,
        'avg_busbw': None,
    }
    ranks = set()
    rows: List[Dict[str, object]] = []

    for line in lines:
        s = line.strip()
        if not s:
            continue
        if s.startswith('#'):
            if 'SYNTHETIC FIXTURE' in s.upper():
                config['synthetic_fixture'] = True
            rm = RANK_LINE_RE.match(s)
            if rm:
                ranks.add(int(rm.group(1)))
            am = re.search(r'Avg bus bandwidth\s*:\s*([\d.]+)', s)
            if am:
                config['avg_busbw'] = float(am.group(1))
            continue

        m = ALLREDUCE_ROW_RE.match(s)
        if m:
            row: Dict[str, object] = {
                'size': int(m.group(1)),
                'count': int(m.group(2)),
                'dtype': m.group(3),
                'redop': m.group(4),
                'root': int(m.group(5)),
                'time_us': float(m.group(6)),
                'algbw': float(m.group(7)),
                'busbw': float(m.group(8)),
                'wrong': m.group(9),
            }
            if m.group(10) is not None:
                row['ip_time_us'] = float(m.group(10))
                row['ip_algbw'] = float(m.group(11))
                row['ip_busbw'] = float(m.group(12))
                row['ip_wrong'] = m.group(13)
            rows.append(row)

    if ranks:
        config['gpu_count'] = len(ranks)
    return config, rows


def judge_result(busbw: float, expected_bw: float) -> Tuple[str, float]:
    """判定单条大消息测试结果：PASS >= 80%，WARN 50%..80%，FAIL < 50%。"""
    if expected_bw <= 0:
        return 'UNKNOWN', 0.0
    efficiency = 100.0 * busbw / expected_bw
    if efficiency >= PASS_RATIO * 100:
        return 'PASS', efficiency
    if efficiency >= WARN_RATIO * 100:
        return 'WARN', efficiency
    return 'FAIL', efficiency


def cmd_parse(args):
    try:
        config, rows = parse_nccl_log_file(args.file)
    except Exception as e:
        print(f'错误：{e}', file=sys.stderr)
        sys.exit(1)

    print(f'nccl-tests all_reduce_perf 日志：{os.path.basename(args.file)}')
    if config['synthetic_fixture']:
        print('注：此文件为合成测试样例（SYNTHETIC FIXTURE），用于演示解析与判定逻辑，非真机实测。')
    print(f'检测到 GPU rank 数：{config["gpu_count"]}')

    if not rows:
        print('未解析到 all_reduce_perf 数据行。')
        return

    gpu_count = int(config['gpu_count']) or 8
    expected_bw = args.expected_bw
    if expected_bw is None:
        key = (args.nvlink_gen, gpu_count)
        expected_bw = EXPECTED_BUSBW.get(key, 450.0)
        print(f'对标每方向天花板（{args.nvlink_gen}，{gpu_count} 卡）：{expected_bw:g} GB/s')
    else:
        print(f'指定每方向天花板：{expected_bw:g} GB/s')

    print()
    print(f'{"size":>10} {"time(us)":>10} {"algbw":>9} {"busbw":>9} {"效率":>8} {"判定":>10}')
    print('-' * 64)

    large_statuses = {'PASS': 0, 'WARN': 0, 'FAIL': 0}
    large_busbw: List[float] = []

    for r in rows:
        size = int(r['size'])
        algbw = float(r['algbw'])
        busbw = float(r['busbw'])
        time_us = float(r['time_us'])
        status, eff = judge_result(busbw, expected_bw)
        if size < LARGE_MSG_BYTES:
            label = f'{status}(小消息)'
        else:
            label = status
            large_statuses[status] += 1
            large_busbw.append(busbw)
        print(f'{fmt_bytes(size):>10} {time_us:>10.1f} {algbw:>9.2f} {busbw:>9.2f} {eff:>7.1f}% {label:>10}')

    print()
    print('大消息（>= 256 MiB）验收总结：')
    if large_busbw:
        print(
            f'  结果：{large_statuses["PASS"]} PASS，{large_statuses["WARN"]} WARN，{large_statuses["FAIL"]} FAIL'
            f' | busbw 范围：{min(large_busbw):.2f} - {max(large_busbw):.2f} GB/s'
        )
        if large_statuses['FAIL'] > 0:
            print('  ✗ FAIL：大消息 busbw 低于天花板 50%，检查 topo -m（是否退回 PCIe/SYS）、NCCL_P2P_* 与 Fabric Manager。')
        elif large_statuses['WARN'] > 0:
            print('  ⚠ WARN：大消息 busbw 落在 50%–80%，检查降级链路、NVLS 或并发干扰。')
        else:
            print('  ✓ PASS：大消息 busbw 达到每方向天花板 80% 以上（仓库约定线，生产请替换为同机型基线）。')
    else:
        print('  ⚠ 日志中缺少 >= 256 MiB 的大消息行，小消息仅反映固定延迟，不能用于验收链路带宽。')


def cmd_batch(args):
    log_dir = Path(args.directory)
    if not log_dir.is_dir():
        print(f'目录不存在：{args.directory}', file=sys.stderr)
        sys.exit(1)

    log_files = sorted(log_dir.glob('*.log'))
    if not log_files:
        print(f'未找到 .log 文件：{log_dir}', file=sys.stderr)
        return

    print(f'{"文件":38} {"卡数":>4} {"大消息max busbw":>16} {"判定":>8}')
    print('-' * 72)
    for lf in log_files:
        config, rows = parse_nccl_log_file(str(lf))
        if not rows:
            continue
        gpu_count = int(config['gpu_count']) or 8
        large = [float(r['busbw']) for r in rows if int(r['size']) >= LARGE_MSG_BYTES]
        vals = large if large else [float(r['busbw']) for r in rows]
        peak = max(vals)
        exp = EXPECTED_BUSBW.get(('nvlink4', gpu_count), 450.0)
        status, _ = judge_result(peak, exp)
        print(f'{lf.name[:38]:38} {gpu_count:>4} {peak:>13.2f} GB/s {status:>8}')


def cmd_threshold(args):
    print(f'{"hop":15} {"每方向上限":>12} {"PASS >=":>10} {"WARN >=":>10}')
    print('-' * 52)
    for (gen, _), bw in EXPECTED_BUSBW.items():
        print(f'{gen:15} {bw:>8.1f} GB/s {bw * PASS_RATIO:>10.1f} {bw * WARN_RATIO:>10.1f}')


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest='cmd', help='子命令')

    parse_p = subparsers.add_parser('parse', help='解析单份 nccl-tests all_reduce_perf 日志')
    parse_p.add_argument('file', help='日志文件路径')
    parse_p.add_argument('--expected-bw', type=float, default=None, help='每方向期望 busbw 上限（GB/s）')
    parse_p.add_argument('--nvlink-gen', default='nvlink4', help='NVLink 代数（默认 nvlink4）')

    batch_p = subparsers.add_parser('batch', help='批量扫描日志目录')
    batch_p.add_argument('directory', help='日志目录')

    subparsers.add_parser('threshold', help='显示预期 busbw 阈值表')

    args = parser.parse_args()
    if args.cmd == 'parse':
        cmd_parse(args)
    elif args.cmd == 'batch':
        cmd_batch(args)
    elif args.cmd == 'threshold':
        cmd_threshold(args)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
