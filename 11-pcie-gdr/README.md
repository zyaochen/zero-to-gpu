# 11-pcie-gdr

[![在 Colab 中打开](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zyaochen/zero-to-gpu/blob/main/colab/11-pcie-gdr.ipynb)　CPU 练习和单元测试可以直接在 Colab 里跑。

GPU-11 PCIe、NUMA 与 GPUDirect 的配套代码：PCIe Gen3–Gen6 编码与 TLP 载荷解析模型，以及真实 `nvidia-smi topo -m` 符号拓扑解析器。

## 文件清单

| 文件 | 环境 | 做什么 | 对应章节 |
|------|------|--------|---------|
| `sim_pcie_bw.py` | CPU，Python 3.9+ 标准库 | PCIe Gen3–Gen6 编码（128b/130b、PAM4 FLIT）与 `MPS/(MPS+H)` 解析载荷带宽分解、`topo -m` 符号说明 | GPU-11 第 1-4 章 |
| `sim_topo.py` | CPU，Python 3.9+ 标准库 | 解析真实 `nvidia-smi topo -m` 符号矩阵（`NV#`/`PIX`/`PXB`/`PHB`/`NODE`/`SYS`）并按 NCCL 级别判定 P2P/GDR | GPU-11 第 2、5、8 章 |
| `test_pcie_gdr.py` | CPU，Python 3.9+ 标准库 | 7 项单元测试：编码口径、规格表峰值、TLP 单调性与真实符号拓扑解析 | 全章 |

## 运行命令

```bash
# PCIe Gen3–Gen6 峰值（编码前与编码后单向/双向）
python3 sim_pcie_bw.py peak

# H2D 解析有效载荷带宽分解（Gen5 x16, MPS 256B）
python3 sim_pcie_bw.py h2d --gen gen5 --width 16 --mps 256

# H2D vs D2H 协议上限对比
python3 sim_pcie_bw.py d2h --gen gen5 --width 16 --mps 256

# nvidia-smi topo -m 六种连接符号说明
python3 sim_pcie_bw.py topo

# pinned vs 可分页内存解析模型
python3 sim_pcie_bw.py pinned --gen gen5 --width 16

# 生成真实符号格式样例并解析（支持 dgx-h100 与 pcie-dual-socket）
python3 sim_topo.py sample --profile dgx-h100 > sample_topo.txt
python3 sim_topo.py parse sample_topo.txt
python3 sim_topo.py stat sample_topo.txt
rm -f sample_topo.txt

# 运行单测
python3 test_pcie_gdr.py
```

## 期望输出示例

### `python3 sim_pcie_bw.py peak`

```
代际 x16           单通道 编码                               单向(编码前)      单向(编码后)      双向(编码后)
----------------------------------------------------------------------------------------
Gen3 x16     8.0 GT/s 128b/130b                      16.000 GB/s    15.754 GB/s    31.508 GB/s
Gen4 x16    16.0 GT/s 128b/130b                      32.000 GB/s    31.508 GB/s    63.015 GB/s
Gen5 x16    32.0 GT/s 128b/130b                      64.000 GB/s    63.015 GB/s   126.031 GB/s
Gen6 x16    64.0 GT/s PAM4 FLIT (236B TLP / 256B)   128.000 GB/s   118.000 GB/s   236.000 GB/s

PCIe Gen5 各宽度单向编码后带宽（GB/s）：
  x1 = 3.938  x2 = 7.877  x4 =15.754  x8 =31.508  x16=63.015
```

### `python3 sim_pcie_bw.py h2d --gen gen5 --width 16 --mps 256`

```
PCIe 单向有效载荷带宽解析分解（Gen5 x16, MPS=256 B）
==================================================================
原始线速（未编码）                :   64.000 GB/s
物理层编码（128b/130b）:   63.015 GB/s（效率 98.46%）
TLP 载荷效率（256/(256+24)）     :   57.614 GB/s（效率 91.43%）
DLLP 流控/ACK 扣减（-9.0%）       :   52.429 GB/s

解析协议上限（pinned 大块传输）   : 52.43 GB/s
注：DLLP 流控开销 8–10% 取自 Neugebauer et al. (SIGCOMM 2018)；
    最终实机目标须以负载下 LnkSta 与 bandwidthTest 实测为准。
```

### `python3 test_pcie_gdr.py`

```
运行 GPU-11 PCIe 与符号拓扑测试...

✓ test_pcie_encoding_schemes
✓ test_pcie_encoded_single_direction_peaks
✓ test_tlp_payload_efficiency_and_effective_bw
✓ test_bandwidth_monotonicity
✓ test_pageable_analytical_model
✓ test_topo_symbol_order_and_nccl_levels
✓ test_topo_parse_dgx_h100_and_pcie_samples

==================================================
全部 7 条测试通过 ✓
==================================================
```

## 核心口径

- **编码**：PCIe Gen3/Gen4/Gen5 均采用 `128b/130b`（98.46%）；Gen6 采用 PAM4 + 256 B FLIT（236 B TLP 空间，92.19%）。
- **每方向编码后峰值（x16）**：Gen3 = 15.754 GB/s，Gen4 = 31.508 GB/s，Gen5 = 63.015 GB/s，Gen6 = 118.000 GB/s（TLP 空间）。
- **协议载荷上限**：`BW_enc × MPS/(MPS + 24) × (1 - dllp_overhead)`（Gen3–5，64-bit TLP 头）；Gen5 x16 MPS=256B、DLLP=9% 时约 52.43 GB/s。
- **拓扑符号顺序**：`NV# < PIX < PXB < PHB < NODE < SYS`；`NCCL_P2P_LEVEL` 与 `NCCL_NET_GDR_LEVEL` 直接使用同一套符号。
