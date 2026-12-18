"""NVLink 带宽规格、单机环形 All-Reduce 模型与真实 nvidia-smi topo -m 符号拓扑解析（CPU）。对应 GPU-13。

口径约定（均以每卡、每方向为准，双向合计 = 2 × 每方向）：
  - 厂商宣传的 600 / 900 / 1800 / 3000 GB/s 均为单卡双向合计；
  - 估算通信时间与对标 nccl-tests busbw 一律用每方向带宽（300 / 450 / 900 / 1500 GB/s）；
  - NVLink 3/4/5/6 的单卡总带宽直接从 common/specs.py 读取，避免漂移。

环形 All-Reduce 模型（nccl-tests PERFORMANCE.md 口径）：
  t     = 2(n-1)/n × S / B + 2(n-1) × alpha
  algbw = S / t
  busbw = algbw × 2(n-1)/n   （与环上最慢一跳的每方向带宽 B 直接比较）

子命令：
  specs       NVLink 1–6 代际单链路、链路数与每卡单向/双向带宽
  ring        n 卡环形 all-reduce 的 algbw、busbw 与耗时（支持 --slowest 模拟一跳回退 PCIe）
  topo-parse  解析真实 nvidia-smi topo -m 符号矩阵（NV# / PIX / PXB / PHB / NODE / SYS）

用法：
  python3 sim_nvlink.py specs
  python3 sim_nvlink.py ring --gen nvlink4 --n 8
  python3 sim_nvlink.py ring --gen nvlink4 --n 8 --slowest pcie5 --alpha-us 5 --msg 1e8
  python3 sim_nvlink.py topo-parse topo_sample_8gpu_hybrid.txt
"""
import argparse
import os
import re
import sys
from collections import defaultdict
from typing import Dict, List, Tuple

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))
from specs import GPUS  # noqa: E402

# 各代 NVLink 规格：A100/H100/B200/Rubin 直接读取 common/specs.py 的双向总带宽并除以 2 得每方向带宽。
# NVLink 6 (Vera Rubin): common/specs.py 中 nvlink_gbs = 3000 GB/s（双向），每方向 1500 GB/s，36 条链路（初步规格）。
NVLINK_GENS: Dict[str, Dict[str, object]] = {
    'nvlink1': {'gpu': 'P100', 'link_gbs': 20.0, 'links': 4, 'gpu_dir_gbs': 80.0, 'prelim': False},
    'nvlink2': {'gpu': 'V100', 'link_gbs': 25.0, 'links': 6, 'gpu_dir_gbs': 150.0, 'prelim': False},
    'nvlink3': {'gpu': 'A100', 'link_gbs': 25.0, 'links': 12, 'gpu_dir_gbs': GPUS['a100-sxm'].nvlink_gbs / 2, 'prelim': False},
    'nvlink4': {'gpu': 'H100', 'link_gbs': 25.0, 'links': 18, 'gpu_dir_gbs': GPUS['h100-sxm'].nvlink_gbs / 2, 'prelim': False},
    'nvlink5': {'gpu': 'B200', 'link_gbs': 50.0, 'links': 18, 'gpu_dir_gbs': GPUS['b200'].nvlink_gbs / 2, 'prelim': False},
    'nvlink6': {'gpu': 'Rubin', 'link_gbs': GPUS['rubin'].nvlink_gbs / 2 / 36, 'links': 36,
                'gpu_dir_gbs': GPUS['rubin'].nvlink_gbs / 2, 'prelim': True},
}

# 非 NVLink 慢跳的每方向编码后带宽（GB/s，与 GPU-11 第 1 章表一致）
SLOW_HOPS: Dict[str, float] = {
    'pcie4': 31.508,
    'pcie5': 63.015,
    'pcie6': 118.0,
}

# 真实 nvidia-smi topo -m 符号说明与由近到远排序
SYMBOL_RANK = {'NVL': 0, 'PIX': 1, 'PXB': 2, 'PHB': 3, 'NODE': 4, 'SYS': 5}
SYMBOL_DESC = {
    'NVL': 'NVLink 直连 / NVSwitch（NV#）',
    'PIX': '单个 PCIe switch',
    'PXB': '多个 PCIe switch（不过主桥）',
    'PHB': '经 PCIe Host Bridge（过 CPU）',
    'NODE': '同 NUMA 节点跨主桥',
    'SYS': '跨 NUMA 节点（QPI/UPI/xGMI）',
}
NV_PATTERN = re.compile(r'^NV(\d+)$')
VALID_EXACT_SYMS = {'X', 'PIX', 'PXB', 'PHB', 'NODE', 'SYS'}


def gpu_gbs(gen: str) -> float:
    """单卡每方向 NVLink 带宽（GB/s）。"""
    return float(NVLINK_GENS[gen]['gpu_dir_gbs'])


def ring_allreduce(n: int, bw_gbs: float, msg_size_bytes: float = 1e9, alpha_us: float = 0.0) -> Dict[str, float]:
    """n 卡环形 all-reduce 解析模型（环上最慢一跳每方向带宽为 bw_gbs）。"""
    if n <= 1:
        return {'n': n, 'algbw_gbs': 0.0, 'busbw_gbs': 0.0, 'time_us': 0.0, 'efficiency': 0.0}
    factor = 2.0 * (n - 1) / n
    time_us = factor * msg_size_bytes / (bw_gbs * 1e9) * 1e6 + 2.0 * (n - 1) * alpha_us
    algbw = msg_size_bytes / (time_us * 1e-6) / 1e9
    busbw = algbw * factor
    return {
        'n': n,
        'bw_gbs': bw_gbs,
        'msg_size_bytes': msg_size_bytes,
        'algbw_gbs': algbw,
        'busbw_gbs': busbw,
        'time_us': time_us,
        'efficiency': busbw / bw_gbs,
    }


def cmd_specs(args):
    print(f'{"gen":9} {"GPU":6} {"link/dir":>11} {"links":>6} {"GPU/dir":>11} {"GPU bidir":>11} {"备注"}')
    print('-' * 72)
    for gen, s in NVLINK_GENS.items():
        if args.gen not in ('all', gen):
            continue
        link_val = float(s['link_gbs'])
        link_str = f'{link_val:.1f} GB/s' if link_val % 1 else f'{int(link_val)} GB/s'
        g = gpu_gbs(gen)
        note = '初步规格（取自 common/specs.py）' if s['prelim'] else ''
        print(f'{gen:9} {str(s["gpu"]):6} {link_str:>11} {int(s["links"]):>6} {g:>6.0f} GB/s {2 * g:>6.0f} GB/s  {note}')
    print()
    print('口径：厂商宣传的 600 / 900 / 1800 / 3000 GB/s 为双向合计；算通信时间与对标 busbw 一律用 GPU/dir。')


def cmd_ring(args):
    if args.gen not in NVLINK_GENS:
        sys.exit(f'unknown NVLink generation: {args.gen}')
    bw = SLOW_HOPS[args.slowest] if args.slowest else gpu_gbs(args.gen)
    hop = f'{args.slowest} ({bw:.3f} GB/s per dir)' if args.slowest else f'{args.gen} ({bw:.0f} GB/s per dir per GPU)'
    print(f'ring all-reduce, slowest hop: {hop}, alpha {args.alpha_us} us/step')
    print(f'{"GPUs":>5} {"size":>9} {"algbw":>9} {"busbw":>9} {"time":>11} {"busbw/B":>8}')
    print('-' * 58)
    for n in (2, 4, 8, 16, 32):
        if n > args.n_max:
            break
        r = ring_allreduce(n, bw, args.msg_bytes, args.alpha_us)
        size = f'{args.msg_bytes / 1e9:.1f} GB' if args.msg_bytes >= 1e9 else f'{args.msg_bytes / 1e6:.1f} MB'
        tm = f'{r["time_us"]:.0f} us' if r['time_us'] < 1e6 else f'{r["time_us"] / 1e6:.2f} s'
        print(f'{n:>5} {size:>9} {r["algbw_gbs"]:>9.1f} {r["busbw_gbs"]:>9.1f} {tm:>11} {r["efficiency"]:>7.1%}')


def _is_topo_symbol(tok: str) -> bool:
    u = tok.upper()
    return u in VALID_EXACT_SYMS or bool(NV_PATTERN.match(u))


def canonical_topo_level(sym: str) -> str:
    u = sym.strip().upper()
    if u in VALID_EXACT_SYMS:
        return u
    if NV_PATTERN.match(u):
        return 'NVL'
    raise ValueError(f'无法识别的 topo -m 符号：{sym!r}')


def parse_topo_matrix(filename: str) -> Tuple[List[str], List[List[str]]]:
    """解析真实 nvidia-smi topo -m 符号矩阵文件，返回 (devices, symbol_matrix)。"""
    with open(filename, 'r', encoding='utf-8') as f:
        raw_lines = [line.rstrip('\n') for line in f]

    lines = []
    for line in raw_lines:
        s = line.strip()
        if not s or s.startswith('#'):
            continue
        if s.startswith('Legend:'):
            break
        lines.append(s)

    if not lines:
        raise ValueError('矩阵文件为空')

    header_tokens = lines[0].split()
    devices: List[str] = []
    i = 0
    while i < len(header_tokens):
        tok = header_tokens[i]
        if tok in ('CPU', 'NUMA'):
            break
        if tok in ('GPU', 'NIC') and i + 1 < len(header_tokens) and header_tokens[i + 1].isdigit():
            devices.append(f'{tok}{header_tokens[i + 1]}')
            i += 2
            continue
        if re.match(r'^(GPU|NIC|mlx|eth|ib)\w*$', tok, re.IGNORECASE):
            devices.append(tok)
        i += 1

    if not devices:
        raise ValueError(f'表头未识别到设备列：{lines[0]!r}')

    n = len(devices)
    matrix: List[List[str]] = []
    for line in lines[1:]:
        parts = line.split()
        if not parts:
            continue
        start_idx = 0
        if parts[0] in ('GPU', 'NIC') and len(parts) > 1 and parts[1].isdigit():
            start_idx = 2
        elif not _is_topo_symbol(parts[0]):
            start_idx = 1

        row_syms = []
        for tok in parts[start_idx:]:
            if _is_topo_symbol(tok):
                row_syms.append(tok.upper())
                if len(row_syms) == n:
                    break
            else:
                break
        if len(row_syms) == n:
            matrix.append(row_syms)
            if len(matrix) == n:
                break

    if len(matrix) != n:
        raise ValueError(f'矩阵尺寸不匹配：得到 {len(matrix)} 行，期望 {n} 行')

    return devices, matrix


def cmd_topo_parse(args):
    """解析真实 nvidia-smi topo -m 符号矩阵，统计 NV# 与 PCIe/SYS 链路对数。"""
    try:
        devices, matrix = parse_topo_matrix(args.file)
    except Exception as e:
        print(f'错误：{e}', file=sys.stderr)
        sys.exit(1)

    gpu_indices = [i for i, d in enumerate(devices) if d.upper().startswith('GPU')]
    n_gpu = len(gpu_indices)
    sym_count: Dict[str, int] = defaultdict(int)

    for i in gpu_indices:
        for j in gpu_indices:
            if i != j:
                sym_count[matrix[i][j]] += 1

    total_pairs = n_gpu * max(0, n_gpu - 1)
    print(f'nvidia-smi topo -m 符号矩阵解析：{n_gpu} 个 GPU（共 {total_pairs} 个有向卡对）')
    print()
    print(f'{"符号":8} {"类型":30} {"有向对数":>8} {"占比":>8}')
    print('-' * 60)

    for sym in sorted(sym_count.keys(), key=lambda s: (SYMBOL_RANK[canonical_topo_level(s)], s)):
        lvl = canonical_topo_level(sym)
        cnt = sym_count[sym]
        pct = 100.0 * cnt / total_pairs if total_pairs > 0 else 0.0
        print(f'{sym:8} {SYMBOL_DESC[lvl]:30} {cnt:>8} {pct:>7.1f}%')

    print()
    nvlink_count = sum(cnt for sym, cnt in sym_count.items() if canonical_topo_level(sym) == 'NVL')
    non_nvlink = total_pairs - nvlink_count

    print(f'NVLink 链路对（NV#）  ：{nvlink_count} / {total_pairs}（{100.0 * nvlink_count / total_pairs:.1f}%）')
    print(f'PCIe / SYS 链路对     ：{non_nvlink} / {total_pairs}（{100.0 * non_nvlink / total_pairs:.1f}%）')
    print()
    print('结论：')
    if nvlink_count == total_pairs and total_pairs > 0:
        print('  ✓ 全互联 NVLink：所有 GPU 间均为 NV# 直连，8 卡环形 all-reduce 走满每方向 NVLink 上限。')
    elif nvlink_count > 0:
        print(f'  ⚠ 混合拓扑：{nvlink_count} 对走 NVLink，其余 {non_nvlink} 对经 PCIe/SYS；')
        print('    跨组 8 卡环形 all-reduce 将被最慢一跳拖低到 PCIe/SYS 量级。')
    else:
        print('  ✗ 无 NVLink：所有卡间均走 PCIe/SYS。')


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest='cmd', help='子命令')

    specs_p = subparsers.add_parser('specs', help='NVLink 1–6 代际规格表')
    specs_p.add_argument('--gen', default='all', help='特定代数（如 nvlink4、nvlink6）')

    ring_p = subparsers.add_parser('ring', help='环形 all-reduce 带宽模型')
    ring_p.add_argument('--gen', default='nvlink4', help='NVLink 代数（默认 nvlink4）')
    ring_p.add_argument('--n', type=int, dest='n_max', default=8, help='最大 GPU 数（默认 8）')
    ring_p.add_argument('--msg', type=float, dest='msg_bytes', default=1e9, help='消息大小（字节，默认 1e9）')
    ring_p.add_argument('--alpha-us', type=float, default=0.0, help='每步固定延迟（us，默认 0）')
    ring_p.add_argument('--slowest', choices=sorted(SLOW_HOPS), default=None, help='环上出现的一跳慢链路')

    topo_p = subparsers.add_parser('topo-parse', help='解析真实 nvidia-smi topo -m 符号矩阵')
    topo_p.add_argument('file', help='topo -m 矩阵文件')

    args = parser.parse_args()
    if args.cmd == 'specs':
        cmd_specs(args)
    elif args.cmd == 'ring':
        cmd_ring(args)
    elif args.cmd == 'topo-parse':
        cmd_topo_parse(args)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
