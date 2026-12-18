"""nvidia-smi topo -m 符号拓扑矩阵解析器与 NCCL 路径分类器（CPU）。对应 GPU-11 第 2、5、8 章。

真实 `nvidia-smi topo -m` 矩阵填入的是按经过部件划分的连接符号，而非数字距离：
  X     自身
  NV#   经过 # 条绑定在一起的 NVLink（如 NV12、NV18）
  PIX   最多经过单个 PCIe switch
  PXB   经过多个 PCIe switch，但不经过 PCIe Host Bridge
  PHB   经过 PCIe Host Bridge（通常为 CPU 根复合体）
  NODE  同一 NUMA 节点内跨多个 Host Bridge
  SYS   跨 NUMA 节点（经过 QPI/UPI/xGMI SMP 互连）

NCCL_P2P_LEVEL / NCCL_NET_GDR_LEVEL 使用同一套符号决定 P2P 与 GPUDirect RDMA 的最远距离。

子命令：
  parse   解析真实 nvidia-smi topo -m 符号矩阵，分类 GPU-GPU 与 GPU-NIC 路径
  sample  输出符合真实 nvidia-smi topo -m 格式的样例（dgx-h100 或 pcie-dual-socket）
  stat    按符号统计设备对分布

用法：
  python3 sim_topo.py sample > sample_topo.txt
  python3 sim_topo.py parse sample_topo.txt
  python3 sim_topo.py parse sample_topo.txt --p2p-level PXB --gdr-level PIX
  python3 sim_topo.py stat sample_topo.txt
"""
import argparse
import re
import sys
from collections import defaultdict
from typing import Dict, List, Tuple

# 符号排序（数值仅用于比较由近到远的层级，不作为 topo -m 输出值）
SYMBOL_ORDER: Dict[str, int] = {
    'X': -1,
    'NVL': 0,
    'PIX': 1,
    'PXB': 2,
    'PHB': 3,
    'NODE': 4,
    'SYS': 5,
}

SYMBOL_META: Dict[str, Dict[str, str]] = {
    'NVL': {'desc': 'NVLink 直连 / NVSwitch 互连（NV#）', 'gdr': 'N/A (GPU-GPU)'},
    'PIX': {'desc': '单个 PCIe switch 内（不过 CPU）', 'gdr': '最优（GDR/P2P 直通）'},
    'PXB': {'desc': '多个 PCIe switch，不过 Host Bridge', 'gdr': '良好（P2P/GDR 可用）'},
    'PHB': {'desc': '经过 PCIe Host Bridge（CPU 根复合体）', 'gdr': '一般（流量过 CPU，部分平台读受限）'},
    'NODE': {'desc': '同一 NUMA 节点内跨 Host Bridge', 'gdr': '较差（跨主桥）'},
    'SYS': {'desc': '跨 NUMA 节点（SMP 互连 QPI/UPI/xGMI）', 'gdr': '最慢（默认回退主机内存中转）'},
}

NV_PATTERN = re.compile(r'^NV(\d+)$')
VALID_EXACT_SYMBOLS = {'X', 'PIX', 'PXB', 'PHB', 'NODE', 'SYS'}


def canonical_level(sym: str) -> str:
    """将具体符号（如 NV18）归一为层级名（NVL / PIX / PXB / PHB / NODE / SYS / X）。"""
    s = sym.strip().upper()
    if s in VALID_EXACT_SYMBOLS:
        return s
    if NV_PATTERN.match(s) or s == 'NVL':
        return 'NVL'
    raise ValueError(f'无法识别的 topo -m 符号：{sym!r}（期望 X / NV# / PIX / PXB / PHB / NODE / SYS）')


def symbol_rank(sym: str) -> int:
    """返回符号的由近到远排序序号：NV# (0) < PIX (1) < PXB (2) < PHB (3) < NODE (4) < SYS (5)。"""
    return SYMBOL_ORDER[canonical_level(sym)]


def is_within_level(sym: str, max_level: str) -> bool:
    """判断连接符号 sym 是否落在 NCCL 设定上限 max_level（含）以内。"""
    lvl = max_level.strip().upper()
    if lvl == 'LOC':
        return False
    return symbol_rank(sym) <= SYMBOL_ORDER[canonical_level(lvl)]


def _is_topo_token(tok: str) -> bool:
    u = tok.upper()
    return u in VALID_EXACT_SYMBOLS or bool(NV_PATTERN.match(u))


def parse_topo_matrix(filename: str) -> Tuple[List[str], List[List[str]]]:
    """解析真实 `nvidia-smi topo -m` 符号矩阵文件。

    支持：
      - 列头为 GPU0..GPU7、NIC0..（可含尾部 CPU Affinity / NUMA Affinity / GPU NUMA ID 列）
      - 注释行（# 开头）与尾部 Legend: 说明块自动忽略
    返回：
      (devices, matrix)，其中 matrix[i][j] 为原始符号字符串（如 'X', 'NV18', 'PIX', 'SYS'）。
    """
    with open(filename, 'r', encoding='utf-8') as f:
        raw_lines = [line.rstrip('\n') for line in f]

    lines = []
    for line in raw_lines:
        stripped = line.strip()
        if not stripped or stripped.startswith('#'):
            continue
        if stripped.startswith('Legend:'):
            break
        lines.append(stripped)

    if not lines:
        raise ValueError('矩阵文件为空')

    # 解析表头设备名（仅保留 GPU* / NIC* / mlx* 等设备列，停在 CPU/NUMA 亲和列之前）
    header_tokens = lines[0].split()
    devices: List[str] = []
    i = 0
    while i < len(header_tokens):
        tok = header_tokens[i]
        if tok in ('CPU', 'NUMA') or tok.startswith('CPU_') or tok.startswith('NUMA_'):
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

    n_devs = len(devices)
    matrix: List[List[str]] = []

    for line in lines[1:]:
        parts = line.split()
        if not parts:
            continue
        # 跳过行首设备名（支持 "GPU0 ..." 或 "GPU 0 ..."）
        start_idx = 0
        if parts[0] in ('GPU', 'NIC') and len(parts) > 1 and parts[1].isdigit():
            start_idx = 2
        elif not _is_topo_token(parts[0]):
            start_idx = 1

        row_syms = []
        for tok in parts[start_idx:]:
            if _is_topo_token(tok):
                row_syms.append(tok.upper())
                if len(row_syms) == n_devs:
                    break
            else:
                break

        if len(row_syms) == n_devs:
            matrix.append(row_syms)
            if len(matrix) == n_devs:
                break

    if len(matrix) != n_devs:
        raise ValueError(f'矩阵尺寸不匹配：解析到 {len(matrix)} 行，期望 {n_devs} 行（设备：{devices}）')

    return devices, matrix


def sample_dgx_h100() -> str:
    """生成 DGX H100 风格的真实 nvidia-smi topo -m 符号矩阵（8 卡全 NV18 + 4 块代表 NIC）。"""
    return """# 样例 nvidia-smi topo -m（DGX H100 风格：8 卡全 NVSwitch NV18，每对 GPU 配同 switch NIC）
\tGPU0\tGPU1\tGPU2\tGPU3\tGPU4\tGPU5\tGPU6\tGPU7\tNIC0\tNIC1\tNIC2\tNIC3\tCPU Affinity\tNUMA Affinity
GPU0\tX\tNV18\tNV18\tNV18\tNV18\tNV18\tNV18\tNV18\tPIX\tPHB\tSYS\tSYS\t0-55\t0
GPU1\tNV18\tX\tNV18\tNV18\tNV18\tNV18\tNV18\tNV18\tPIX\tPHB\tSYS\tSYS\t0-55\t0
GPU2\tNV18\tNV18\tX\tNV18\tNV18\tNV18\tNV18\tNV18\tPHB\tPIX\tSYS\tSYS\t0-55\t0
GPU3\tNV18\tNV18\tNV18\tX\tNV18\tNV18\tNV18\tNV18\tPHB\tPIX\tSYS\tSYS\t0-55\t0
GPU4\tNV18\tNV18\tNV18\tNV18\tX\tNV18\tNV18\tNV18\tSYS\tSYS\tPIX\tPHB\t56-111\t1
GPU5\tNV18\tNV18\tNV18\tNV18\tNV18\tX\tNV18\tNV18\tSYS\tSYS\tPIX\tPHB\t56-111\t1
GPU6\tNV18\tNV18\tNV18\tNV18\tNV18\tNV18\tX\tNV18\tSYS\tSYS\tPHB\tPIX\t56-111\t1
GPU7\tNV18\tNV18\tNV18\tNV18\tNV18\tNV18\tNV18\tX\tSYS\tSYS\tPHB\tPIX\t56-111\t1
NIC0\tPIX\tPIX\tPHB\tPHB\tSYS\tSYS\tSYS\tSYS\tX\tPHB\tSYS\tSYS
NIC1\tPHB\tPHB\tPIX\tPIX\tSYS\tSYS\tSYS\tSYS\tPHB\tX\tSYS\tSYS
NIC2\tSYS\tSYS\tSYS\tSYS\tPIX\tPIX\tPHB\tPHB\tSYS\tSYS\tX\tPHB
NIC3\tSYS\tSYS\tSYS\tSYS\tPHB\tPHB\tPIX\tPIX\tSYS\tSYS\tPHB\tX

Legend:
  X    = Self
  SYS  = Connection traversing PCIe as well as the SMP interconnect between NUMA nodes (e.g., QPI/UPI)
  NODE = Connection traversing PCIe as well as the interconnect between PCIe Host Bridges within a NUMA node
  PHB  = Connection traversing PCIe as well as a PCIe Host Bridge (typically the CPU)
  PXB  = Connection traversing multiple PCIe bridges (without traversing the PCIe Host Bridge)
  PIX  = Connection traversing at most a single PCIe bridge
  NV#  = Connection traversing a bonded set of # NVLinks
"""


def sample_pcie_dual_socket() -> str:
    """生成双路 8 卡纯 PCIe 服务器的 nvidia-smi topo -m 符号矩阵（覆盖 PIX/PXB/PHB/NODE/SYS）。"""
    return """# 样例 nvidia-smi topo -m（双路 8 卡纯 PCIe 服务器，含 PIX / PXB / PHB / SYS）
\tGPU0\tGPU1\tGPU2\tGPU3\tGPU4\tGPU5\tGPU6\tGPU7\tCPU Affinity\tNUMA Affinity
GPU0\tX\tPIX\tPXB\tPHB\tSYS\tSYS\tSYS\tSYS\t0-31\t0
GPU1\tPIX\tX\tPXB\tPHB\tSYS\tSYS\tSYS\tSYS\t0-31\t0
GPU2\tPXB\tPXB\tX\tPIX\tSYS\tSYS\tSYS\tSYS\t0-31\t0
GPU3\tPHB\tPHB\tPIX\tX\tSYS\tSYS\tSYS\tSYS\t0-31\t0
GPU4\tSYS\tSYS\tSYS\tSYS\tX\tPIX\tPXB\tPHB\t32-63\t1
GPU5\tSYS\tSYS\tSYS\tSYS\tPIX\tX\tPXB\tPHB\t32-63\t1
GPU6\tSYS\tSYS\tSYS\tSYS\tPXB\tPXB\tX\tPIX\t32-63\t1
GPU7\tSYS\tSYS\tSYS\tSYS\tPHB\tPHB\tPIX\tX\t32-63\t1
"""


def cmd_parse(args):
    """解析并分析 nvidia-smi topo -m 符号矩阵。"""
    try:
        devices, matrix = parse_topo_matrix(args.file)
    except Exception as e:
        print(f'错误：{e}', file=sys.stderr)
        sys.exit(1)

    n = len(devices)
    gpu_indices = [i for i, d in enumerate(devices) if d.upper().startswith('GPU')]
    nic_indices = [i for i, d in enumerate(devices) if not d.upper().startswith('GPU')]

    print(f'解析到 {n} 个设备（{len(gpu_indices)} GPU，{len(nic_indices)} NIC）')
    print()

    # 统计 GPU-GPU 连接分布
    gpu_counts: Dict[str, int] = defaultdict(int)
    p2p_ok = 0
    total_gpu_pairs = len(gpu_indices) * max(0, len(gpu_indices) - 1)
    for i in gpu_indices:
        for j in gpu_indices:
            if i == j:
                continue
            sym = matrix[i][j]
            gpu_counts[sym] += 1
            if is_within_level(sym, args.p2p_level):
                p2p_ok += 1

    print(f'GPU-GPU 连接符号分布（共 {total_gpu_pairs} 个有向对，NCCL_P2P_LEVEL={args.p2p_level}）：')
    print(f'{"符号":8} {"层级":6} {"有向对数":>8} {"说明"}')
    print('-' * 68)
    for sym in sorted(gpu_counts.keys(), key=lambda s: (symbol_rank(s), s)):
        lvl = canonical_level(sym)
        print(f'{sym:8} {lvl:6} {gpu_counts[sym]:>8}  {SYMBOL_META[lvl]["desc"]}')
    print(f'满足 NCCL_P2P_LEVEL={args.p2p_level} 的 GPU 对：{p2p_ok} / {total_gpu_pairs}')
    print()

    # 若存在 NIC，为每张 GPU 找到最近 NIC 并按 GDR_LEVEL 评估
    if nic_indices:
        print(f'GPU -> 最近 NIC 亲和（NCCL_NET_GDR_LEVEL={args.gdr_level}）：')
        for gi in gpu_indices:
            best_ni = min(nic_indices, key=lambda ni: symbol_rank(matrix[gi][ni]))
            best_sym = matrix[gi][best_ni]
            gdr_ok = is_within_level(best_sym, args.gdr_level)
            flag = 'GDR OK' if gdr_ok else '回退主存'
            print(f'  {devices[gi]:6} -> 最近 {devices[best_ni]:6} ({best_sym:4})  [{flag}]')
        print()

    print('核对提示：')
    if total_gpu_pairs > 0 and all(canonical_level(s) == 'NVL' for s in gpu_counts):
        print('  ✓ 所有 GPU 间均为 NVLink/NVSwitch 互连（NV#）。')
    else:
        print('  ⚠ 存在非 NVLink 的 GPU 间连接，注意核对 PCIe P2P、ACS（lspci -vvv）与裸机 IOMMU 模式。')


def cmd_sample(args):
    if args.profile == 'pcie-dual-socket':
        print(sample_pcie_dual_socket(), end='')
    else:
        print(sample_dgx_h100(), end='')


def cmd_stat(args):
    try:
        devices, matrix = parse_topo_matrix(args.file)
    except Exception as e:
        print(f'错误：{e}', file=sys.stderr)
        sys.exit(1)

    n = len(devices)
    counts: Dict[str, int] = defaultdict(int)
    for i in range(n):
        for j in range(n):
            if i != j:
                counts[matrix[i][j]] += 1

    total = n * (n - 1)
    print(f'设备总数：{n}（总有向对 {total}）')
    for sym in sorted(counts.keys(), key=lambda s: (symbol_rank(s), s)):
        print(f'  {sym:6}: {counts[sym]:4d} ({100.0 * counts[sym] / total:5.1f}%)')


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest='cmd', help='子命令')

    parse_p = subparsers.add_parser('parse', help='解析真实 nvidia-smi topo -m 符号矩阵')
    parse_p.add_argument('file', help='topo -m 矩阵文件路径')
    parse_p.add_argument('--p2p-level', default='PXB', help='NCCL_P2P_LEVEL 上限（默认 PXB）')
    parse_p.add_argument('--gdr-level', default='PXB', help='NCCL_NET_GDR_LEVEL 上限（默认 PXB）')

    sample_p = subparsers.add_parser('sample', help='输出真实符号格式的样例矩阵')
    sample_p.add_argument('--profile', default='dgx-h100', choices=['dgx-h100', 'pcie-dual-socket'])

    stat_p = subparsers.add_parser('stat', help='统计矩阵符号分布')
    stat_p.add_argument('file', help='topo -m 矩阵文件路径')

    args = parser.parse_args()
    if args.cmd == 'parse':
        cmd_parse(args)
    elif args.cmd == 'sample':
        cmd_sample(args)
    elif args.cmd == 'stat':
        cmd_stat(args)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
