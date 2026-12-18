"""PCIe 带宽模型：链路编码、TLP 有效载荷效率与拓扑符号说明（CPU）。对应 GPU-11 第 1-4 章。

核心口径（PCI-SIG 规范 & Neugebauer et al. SIGCOMM 2018）：
  1. 规格表里的 PCIe 带宽是“每方向、已扣物理层编码”的吞吐：
     - Gen3 x16：8.0 GT/s × 16 / 8 × (128/130) = 15.754 GB/s（128b/130b 编码）
     - Gen4 x16：16.0 GT/s × 16 / 8 × (128/130) = 31.508 GB/s（128b/130b 编码）
     - Gen5 x16：32.0 GT/s × 16 / 8 × (128/130) = 63.015 GB/s（128b/130b 编码）
     - Gen6 x16：64.0 GT/s (PAM4) × 16 / 8 × (236/256) ≈ 118.000 GB/s TLP 空间
       （256 B FLIT = 236 B TLP + 6 B DLP + 8 B CRC + 6 B FEC，链路有效载荷 242/256 ≈ 121.0 GB/s）
  2. 编码之后的协议开销（解析模型，不拍脑袋写固定折扣）：
     - Gen3/4/5 每个事务层包（TLP）携带 MPS 字节载荷与 24 B 包头/帧开销
       （2 B 物理层帧 + 6 B 数据链路层 seq/LCRC + 16 B 64-bit TLP 头）：
       TLP 有效载荷比 = MPS / (MPS + 24)
     - 数据链路层流控与 ACK 确认（Neugebauer et al. 测得约 8–10%，默认取 9%，可经参数调整）
     - Gen6 FLIT 模式已把 CRC/FEC/DLP 打包进 256 B FLIT，每包仅加 16 B TLP 头：MPS / (MPS + 16)
  3. 实际机器的 H2D/D2H 天花板受芯片组 MPS、MRRS、NUMA 与 IOMMU 影响，最终以 bandwidthTest 实测为准。

子命令：
  peak      各代 PCIe 链路的原始与编码后单向/双向峰值带宽
  h2d       按编码 + TLP 载荷比 + DLLP 流控推导有效载荷天花板
  d2h       对比 Posted Write (D2H) 与 Non-Posted Read (H2D) 的协议路径与上限
  topo      nvidia-smi topo -m 六种连接符号（NV# / PIX / PXB / PHB / NODE / SYS）说明
  pinned    pinned 内存 vs 可分页内存（中转缓冲拷贝）的解析带宽模型

用法：
  python3 sim_pcie_bw.py peak
  python3 sim_pcie_bw.py h2d --gen gen5 --width 16 --mps 256
  python3 sim_pcie_bw.py d2h --gen gen5 --width 16 --mps 256
  python3 sim_pcie_bw.py topo
  python3 sim_pcie_bw.py pinned --gen gen5 --width 16
"""
import argparse
import os
import sys
from typing import Dict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))

# PCIe 各代规范参数（PCI-SIG PCIe 3.0 / 4.0 / 5.0 / 6.0 Base Specification）
# 注意：PCIe 3.0 起已全面采用 128b/130b（非 8b/10b）；PCIe 6.0 改用 PAM4 + 256B FLIT。
PCIE_SPECS: Dict[str, Dict[str, object]] = {
    'gen3': {
        'name': 'Gen3',
        'gt_per_lane': 8.0,
        'encoding': '128b/130b',
        'encoding_eff': 128 / 130,
        'tlp_header_bytes': 24,  # 2B PHY frame + 6B DLL(seq+LCRC) + 16B 64-bit TLP hdr
        'default_dllp_overhead': 0.09,  # Neugebauer et al. SIGCOMM 2018: ~8-10%
    },
    'gen4': {
        'name': 'Gen4',
        'gt_per_lane': 16.0,
        'encoding': '128b/130b',
        'encoding_eff': 128 / 130,
        'tlp_header_bytes': 24,
        'default_dllp_overhead': 0.09,
    },
    'gen5': {
        'name': 'Gen5',
        'gt_per_lane': 32.0,
        'encoding': '128b/130b',
        'encoding_eff': 128 / 130,
        'tlp_header_bytes': 24,
        'default_dllp_overhead': 0.09,
    },
    'gen6': {
        'name': 'Gen6',
        'gt_per_lane': 64.0,
        'encoding': 'PAM4 FLIT (236B TLP / 256B)',
        # 256B FLIT = 236B TLP + 6B DLP + 8B CRC + 6B FEC
        'encoding_eff': 236 / 256,
        'flit_link_eff': 242 / 256,  # 含 6B DLP 的链路层有效字节占比
        'tlp_header_bytes': 16,      # FLIT 模式下无额外 PHY 帧与 LCRC
        'default_dllp_overhead': 0.02,  # FLIT 内已携带 DLP，额外控制流控占比低
    },
}

VALID_WIDTHS = (1, 2, 4, 8, 16)
VALID_MPS = (64, 128, 256, 512, 1024, 2048, 4096)


def _get_spec(gen: str) -> Dict[str, object]:
    key = gen.lower()
    if key not in PCIE_SPECS:
        raise ValueError(f'未知 PCIe 代际 {gen!r}，可选：{list(PCIE_SPECS.keys())}')
    return PCIE_SPECS[key]


def raw_bw_single(gen: str, width: int) -> float:
    """编码前的每方向原始线速（GB/s，十进制 10^9 B/s）。"""
    spec = _get_spec(gen)
    return float(spec['gt_per_lane']) * width / 8.0


def peak_bw_single(gen: str, width: int) -> float:
    """规格表口径：每方向、已扣物理层编码/FLIT 后的链路带宽（GB/s）。

    例如：Gen3 x16 = 15.754，Gen4 x16 = 31.508，Gen5 x16 = 63.015 GB/s。
    """
    spec = _get_spec(gen)
    return raw_bw_single(gen, width) * float(spec['encoding_eff'])


def peak_bw(gen: str, width: int) -> float:
    """双向合计带宽（编码后，2 × peak_bw_single，GB/s）。"""
    return peak_bw_single(gen, width) * 2.0


def tlp_payload_efficiency(gen: str, mps: int = 256) -> float:
    """解析推导 TLP 载荷效率：MPS / (MPS + H_tlp)。"""
    if mps <= 0:
        raise ValueError('mps 必须 > 0')
    spec = _get_spec(gen)
    hdr = int(spec['tlp_header_bytes'])
    return mps / (mps + hdr)


def effective_payload_bw(
    gen: str,
    width: int,
    mps: int = 256,
    dllp_overhead: float = None,
) -> float:
    """解析模型推导单向有效载荷带宽上限（GB/s）。

    公式：
      BW_eff = peak_bw_single(gen, width) × [MPS / (MPS + H_tlp)] × (1 - dllp_overhead)

    参数：
      gen: 'gen3' | 'gen4' | 'gen5' | 'gen6'
      width: lane 数（1, 2, 4, 8, 16）
      mps: Maximum Payload Size（字节，常见 256 或 512）
      dllp_overhead: 数据链路层流控/ACK 开销比例（Gen3-5 默认 0.09，取 Neugebauer et al. 8-10% 中值）
    """
    spec = _get_spec(gen)
    ov = float(spec['default_dllp_overhead']) if dllp_overhead is None else float(dllp_overhead)
    if not (0.0 <= ov < 1.0):
        raise ValueError(f'dllp_overhead 必须在 [0, 1) 内，得 {ov}')
    return peak_bw_single(gen, width) * tlp_payload_efficiency(gen, mps) * (1.0 - ov)


def h2d_effective_bw(gen: str, width: int, mps: int = 256, dllp_overhead: float = None) -> float:
    """H2D（GPU DMA 读主机内存）的解析协议上限（GB/s）。"""
    return effective_payload_bw(gen, width, mps=mps, dllp_overhead=dllp_overhead)


def d2h_effective_bw(gen: str, width: int, mps: int = 256, dllp_overhead: float = None) -> float:
    """D2H（GPU DMA 写主机内存，Posted Write）的解析协议上限（GB/s）。

    注：在物理链路与 TLP 载荷层面，D2H 与 H2D 共享同一单向协议上限（不再叠加无出处的固定扣减）。
    实机上 H2D（Non-Posted Read）与 D2H（Posted Write）的差异取决于芯片组读写缓冲与 MRRS，
    应使用 CUDA bandwidthTest 实测对比。
    """
    return effective_payload_bw(gen, width, mps=mps, dllp_overhead=dllp_overhead)


def pageable_h2d_analytical_bw(pinned_bw_gbs: float, host_memcpy_gbs: float = 40.0, pipelined: bool = True) -> float:
    """可分页内存 H2D 拷贝的解析模型（需先由 CPU 拷贝到驱动的 pinned 中转缓冲）。

    - pipelined=True（大块分片流水）：受限于 min(pinned_bw_gbs, host_memcpy_gbs)
    - pipelined=False（串行先拷后传）：1 / (1/pinned_bw_gbs + 1/host_memcpy_gbs)
    """
    if pinned_bw_gbs <= 0 or host_memcpy_gbs <= 0:
        raise ValueError('带宽必须 > 0')
    if pipelined:
        return min(pinned_bw_gbs, host_memcpy_gbs)
    return 1.0 / (1.0 / pinned_bw_gbs + 1.0 / host_memcpy_gbs)


def cmd_peak(args):
    """输出各代 PCIe 链路规格（原始线速 vs 编码后单向/双向）。"""
    print(f'{"代际 x16":10} {"单通道":>9} {"编码":27} {"单向(编码前)":>12} {"单向(编码后)":>12} {"双向(编码后)":>12}')
    print('-' * 88)
    for gen in ('gen3', 'gen4', 'gen5', 'gen6'):
        spec = PCIE_SPECS[gen]
        raw_u = raw_bw_single(gen, 16)
        enc_u = peak_bw_single(gen, 16)
        enc_b = peak_bw(gen, 16)
        print(
            f'{spec["name"] + " x16":10} {spec["gt_per_lane"]:>5.1f} GT/s '
            f'{str(spec["encoding"]):27} {raw_u:>9.3f} GB/s {enc_u:>9.3f} GB/s {enc_b:>9.3f} GB/s'
        )
    print()
    print('PCIe Gen5 各宽度单向编码后带宽（GB/s）：')
    print('  ' + '  '.join(f'x{w:<2d}={peak_bw_single("gen5", w):6.3f}' for w in VALID_WIDTHS))


def cmd_h2d(args):
    """按编码 + TLP 载荷比 + DLLP 流控分解单向有效载荷带宽上限。"""
    gen = args.gen
    width = args.width
    mps = args.mps
    spec = _get_spec(gen)
    ov = float(spec['default_dllp_overhead']) if args.dllp_overhead is None else args.dllp_overhead

    raw_u = raw_bw_single(gen, width)
    enc_u = peak_bw_single(gen, width)
    tlp_eff = tlp_payload_efficiency(gen, mps)
    after_tlp = enc_u * tlp_eff
    eff = h2d_effective_bw(gen, width, mps=mps, dllp_overhead=ov)
    hdr = int(spec['tlp_header_bytes'])

    print(f'PCIe 单向有效载荷带宽解析分解（{spec["name"]} x{width}, MPS={mps} B）')
    print('=' * 66)
    print(f'原始线速（未编码）                : {raw_u:8.3f} GB/s')
    print(f'物理层编码（{spec["encoding"]}）: {enc_u:8.3f} GB/s（效率 {float(spec["encoding_eff"])*100:.2f}%）')
    print(f'TLP 载荷效率（{mps}/({mps}+{hdr})）     : {after_tlp:8.3f} GB/s（效率 {tlp_eff*100:.2f}%）')
    print(f'DLLP 流控/ACK 扣减（-{ov*100:.1f}%）       : {eff:8.3f} GB/s')
    print()
    print(f'解析协议上限（pinned 大块传输）   : {eff:.2f} GB/s')
    print('注：DLLP 流控开销 8–10% 取自 Neugebauer et al. (SIGCOMM 2018)；')
    print('    最终实机目标须以负载下 LnkSta 与 bandwidthTest 实测为准。')


def cmd_d2h(args):
    """输出 D2H 与 H2D 的协议路径对比及解析上限。"""
    gen = args.gen
    width = args.width
    mps = args.mps
    spec = _get_spec(gen)
    h2d = h2d_effective_bw(gen, width, mps=mps)
    d2h = d2h_effective_bw(gen, width, mps=mps)

    print(f'H2D vs D2H 协议上限（PCIe {spec["name"]} x{width}, MPS={mps} B）')
    print('=' * 66)
    print(f'单向链路编码后带宽 : {peak_bw_single(gen, width):7.3f} GB/s')
    print(f'H2D 解析协议上限   : {h2d:7.2f} GB/s（GPU DMA Non-Posted Read，受 MRRS/远端 NUMA 小块读影响）')
    print(f'D2H 解析协议上限   : {d2h:7.2f} GB/s（GPU DMA Posted Write，无需等待读完成包）')
    print()
    print('说明：两者共享同一物理链路与 TLP 载荷上限，不存在统一的固定百分比差值；')
    print('      实机差异由主板根复合体读写队列深度与 NUMA 亲和决定，用 bandwidthTest 实测。')


def cmd_topo(args):
    """输出 nvidia-smi topo -m 六种连接符号及 NCCL 判定说明。"""
    print('nvidia-smi topo -m 连接符号（按路径经过的硬件部件由近到远）')
    print('=' * 76)
    rows = [
        ('NV#', '经过 # 条绑定在一起的 NVLink', '最快；全 NVSwitch 机内 GPU-GPU 全是 NV#'),
        ('PIX', '仅经过单个 PCIe switch', '流量不进 CPU，GPUDirect RDMA/GDS 最优'),
        ('PXB', '经过多个 PCIe switch，不过 Host Bridge', '流量仍在 PCIe switch 层，适合 P2P/GDR'),
        ('PHB', '经过 PCIe Host Bridge（通常为 CPU 根复合体）', '流量过 CPU，与主机内存争用资源'),
        ('NODE', '同一 NUMA 节点内跨多个 Host Bridge', '同 socket 内跨主桥'),
        ('SYS', '跨 NUMA 节点（经过 QPI/UPI/xGMI SMP 互连）', '跨 CPU socket，最慢，P2P/GDR 通常退回主存'),
    ]
    print(f'{"符号":6} {"路径经过的部件":38} {"对 P2P / GPUDirect 的影响"}')
    print('-' * 76)
    for sym, path, impact in rows:
        print(f'{sym:6} {path:38} {impact}')
    print()
    print('NCCL 对照环境变量：')
    print('  - NCCL_P2P_LEVEL     : 定义 GPU-GPU 启用 P2P 的最远符号（NVL / PIX / PXB / PHB / SYS / LOC）')
    print('  - NCCL_NET_GDR_LEVEL : 定义 GPU-NIC 启用 GPUDirect RDMA 的最远符号')
    print('  - 注意：topo -m 看不出 ACS 改道与裸机 IOMMU 翻译模式，须另用 lspci -vvv 与 dmesg 核对。')


def cmd_pinned(args):
    """用中转缓冲解析模型对比 pinned 与可分页内存的 H2D 带宽。"""
    gen = args.gen
    width = args.width
    mps = args.mps
    host_bw = args.host_memcpy_gbs

    pinned = h2d_effective_bw(gen, width, mps=mps)
    pipe_pageable = pageable_h2d_analytical_bw(pinned, host_bw, pipelined=True)
    serial_pageable = pageable_h2d_analytical_bw(pinned, host_bw, pipelined=False)

    print(f'Pinned vs 可分页内存 H2D 解析模型（PCIe {PCIE_SPECS[gen]["name"]} x{width}, MPS={mps} B）')
    print('=' * 72)
    print(f'假设单线程/驱动 CPU memcpy 中转带宽 : {host_bw:6.1f} GB/s（因 CPU 型号与 NUMA 节点而异）')
    print(f'Pinned 内存 H2D 解析上限            : {pinned:6.2f} GB/s（DMA 直读，无中转拷贝）')
    print(f'可分页内存（分片流水线 min 模型）   : {pipe_pageable:6.2f} GB/s（倍率 {pinned/pipe_pageable:.2f}x）')
    print(f'可分页内存（串行中转 1/(1/a+1/b)）  : {serial_pageable:6.2f} GB/s（倍率 {pinned/serial_pageable:.2f}x）')
    print()
    print('说明：可分页内存加速倍率并非固定常数，而是取决于主机侧 memcpy 带宽与驱动分片流水线；')
    print('      CUDA Best Practices Guide 建议预分配并复用 pinned 缓冲池，避免在热循环中反复锁页。')


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest='cmd', help='子命令')

    subparsers.add_parser('peak', help='各代 PCIe 原始与编码后峰值')

    h2d_p = subparsers.add_parser('h2d', help='H2D 有效载荷带宽解析分解')
    h2d_p.add_argument('--gen', default='gen5', choices=list(PCIE_SPECS.keys()))
    h2d_p.add_argument('--width', type=int, default=16, choices=VALID_WIDTHS)
    h2d_p.add_argument('--mps', type=int, default=256, choices=VALID_MPS)
    h2d_p.add_argument('--dllp-overhead', type=float, default=None, help='DLLP 流控/ACK 占比（0..1）')

    d2h_p = subparsers.add_parser('d2h', help='D2H 与 H2D 协议上限对比')
    d2h_p.add_argument('--gen', default='gen5', choices=list(PCIE_SPECS.keys()))
    d2h_p.add_argument('--width', type=int, default=16, choices=VALID_WIDTHS)
    d2h_p.add_argument('--mps', type=int, default=256, choices=VALID_MPS)

    subparsers.add_parser('topo', help='nvidia-smi topo -m 六种连接符号说明')

    pin_p = subparsers.add_parser('pinned', help='pinned vs 可分页内存解析模型')
    pin_p.add_argument('--gen', default='gen5', choices=list(PCIE_SPECS.keys()))
    pin_p.add_argument('--width', type=int, default=16, choices=VALID_WIDTHS)
    pin_p.add_argument('--mps', type=int, default=256, choices=VALID_MPS)
    pin_p.add_argument('--host-memcpy-gbs', type=float, default=30.0, help='主机侧中转 memcpy 带宽假设（GB/s）')

    args = parser.parse_args()
    if args.cmd == 'peak':
        cmd_peak(args)
    elif args.cmd == 'h2d':
        cmd_h2d(args)
    elif args.cmd == 'd2h':
        cmd_d2h(args)
    elif args.cmd == 'topo':
        cmd_topo(args)
    elif args.cmd == 'pinned':
        cmd_pinned(args)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
