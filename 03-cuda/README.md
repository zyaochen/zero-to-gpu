# GPU-03 CUDA 编程模型与并行执行

[![在 Colab 中打开](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zyaochen/zero-to-gpu/blob/main/colab/03-cuda.ipynb)　CPU 练习和单元测试可以直接在 Colab 里跑。

对应文档《GPU-03｜硬件｜CUDA 编程模型：线程层级、stream 与编译链》。

## 概述

本章代码模型化了主机与设备间的同步点、grid 配置的波次与尾效应、PCIe 与 pinned/pageable 拷贝时间、H2D/compute/D2H 流重叠离散事件模拟，以及 CUDA Graph 的 launch 开销量化。所有脚本仅使用 Python 3.9+ 标准库，无需 GPU。

## 文件清单

| 文件 | 环境 | 做什么 | 对应章节 |
|-----|-----|--------|---------|
| `sim_launch.py` | Python 3.9+ | Grid 配置与波次效率；2D 下标映射；H2D/D2H 带宽与 PCIe 理论对比；流重叠离散事件模拟；CUDA Graph launch 开销基准 | 第 2、4、6、7、8 章 |
| `test_launch.py` | Python 3.9+ | 8 项单元测试：波次与尾效应、Harris 拷贝、PCIe 带宽、C1060/C2050/Hyper-Q 重叠、Gray launch 开销 | 全章 |

## 运行方式

### grid 子命令：block 分配与 wave 效率

```bash
python3 sim_launch.py grid --n 1000000 --block 256 --sms 132
```

**示例输出**：

```
n=1000000, block_size=256, 132 SM, 8 resident/SM (slots/wave=1056)
  → 3907 blocks, 4 waves, last wave 739/1056 (70.0%) utilized
  → 317 empty slots in last wave (7.5% of 4224 total wave slots)

Grid-stride: 4224 blocks (32 × SM), balanced across all SMs regardless of n

Configuration checks:
  grid=(70000, 1, 1) block=(256, 1, 1):   ✓ 合法
  grid=(1, 70000, 1) block=(256, 1, 1):   × gridDim.y=70000超出[1,65535]
  grid=(1, 1, 1) block=(1024, 2, 1):   × 每块线程数2048超过1024
  grid=(1, 1, 1) block=(32, 1, 65):   × blockDim.z=65超出[1,64] ; 每块线程数2080超过1024
```

### index 子命令：线程坐标映射

```bash
python3 sim_launch.py index --bx 4 --by 2 --tx 8 --ty 4
```

**示例输出**（4×2 grid，8×4 block，每 block 32 线程 = 1 个 warp）：

```
gridDim=(4,2), blockDim=(8,4), row_width=32

Examples of thread to global coordinate mapping (行主序):
  blockIdx   threadIdx   (x, y)     global_idx   warp
  (0,0)      (7,0)       (7,0)              7      0
  (0,0)      (0,1)       (0,1)             32      0
  (1,0)      (0,0)       (8,0)              8      0
  (3,1)      (7,3)       (31,7)            255      0
```

### xfer 子命令：pinned/pageable 与 PCIe 理论带宽对比

```bash
python3 sim_launch.py xfer --mib 256
```

**示例输出**（256 MiB 传输）：

```
256 MiB transfer (Harris 2012, PCIe Gen2 NVS 4200M):
  pinned   @ 5.77 GB/s → 46.52 ms
  pageable @ 2.31 GB/s → 116.21 ms (差 2.50 倍)

Theoretical PCIe x16 unidirectional limits (128b/130b encoding):
  PCIe 3.0 x16 单向 15.75 GB/s → 17.04 ms
  PCIe 4.0 x16 单向 31.51 GB/s →  8.52 ms
  PCIe 5.0 x16 单向 63.02 GB/s →  4.26 ms ◀
```

### overlap 子命令：H2D/compute/D2H 重叠离散事件模拟

```bash
python3 sim_launch.py overlap
```

**示例输出**（4 个 stream，各 H2D/kernel/D2H 占 0.25，串行 3.00）：

```
整块 H2D 1.0, kernel 1.0, D2H 1.0, 切成 4 个 stream
  单块：H2D 0.25, kernel 0.25, D2H 0.25

Serial time (all sequential) = 3.00 (h + k + d)

Scenario                                                     V1       V2
------------------------------------------------------------------------
1 copy engine, single queue (C1060)                        3.00     2.00
2 copy engines, single queue + Fermi signal (C2050)        1.50     2.25
2 copy engines, independent queues                         1.50     1.50
2 copy engines, Hyper-Q (K20c+)                            1.50     1.50
1 copy engine, Hyper-Q                                     2.00     2.00
```

### launch 子命令：Gray CUDA Graph 基准复现

```bash
python3 sim_launch.py launch
```

**示例输出**（V100，20 kernel/step × 1000 步，单 kernel 2.9 us）：

```
20 kernels/step, 1000 steps, kernel base 2.9 us (V100, Gray 2019):

1. 每个 kernel 后 sync：
   每 kernel  9.6 us（每步 192.0 us）
   总计      192.0 ms
   开销占比  69.8%

2. 每步 sync 一次：
   每 kernel  3.8 us（每步 76.0 us）
   总计      76.0 ms
   开销占比  23.7%

3. CUDA Graph：
   每 kernel  3.4 us（每步 68.0 us）
   总计      68.0 ms
   开销占比  14.7%

Graph 建图 400 us，每 kernel 省 0.4 us（每步省 8.0 us），50 步回本
```

### 测试运行

```bash
python3 test_launch.py
```

**示例输出**：

```
✓ test_h100_1m_wave_quantization: 3907 blocks, 4 waves, 70.0% last wave, 7.5% waste
✓ test_grid_ceil_and_boundaries: ceil math and n=0 boundary exact
✓ test_wave_efficiency_full_and_partial: full (100%) and partial (56 empty) exact
✓ test_harris_pinned_transfer_units: pinned 46.52 ms, pageable 116.21 ms (2.50x)
✓ test_pcie_x16_unidirectional_bandwidth: Gen3=15.75, Gen4=31.51, Gen5=63.02 GB/s
✓ test_overlap_harris_c1060_and_c2050: C1060 (3.00/2.00), C2050 (1.50/2.25), Hyper-Q (1.50/1.50)
✓ test_overlap_monotonicity_and_bounds: 2-engine pipeline matches 1 + 2/N exact bound
✓ test_gray_launch_overhead_exact: 69.8% → 23.7% → 14.7%, 50 steps breakeven

8/8 tests passed
```

## 核心数字

- **H100 SXM**：132 SM，8 resident blocks/SM（256 线程/块时），3.35 TB/s HBM，900 GB/s NVLink 双向（单向 450 GB/s）
- **Harris（2012）NVS 4200M（PCIe Gen2）**：Pinned 5.77 GB/s，Pageable 2.31 GB/s（2.50×）
- **PCIe x16 单向理论带宽（128b/130b）**：Gen3 15.75 GB/s，Gen4 31.51 GB/s，Gen5 63.02 GB/s
- **Gray（2019）V100 CUDA Graph**：单 kernel 2.9 us，每 kernel 同步 9.6 us（开销 69.8%），每步同步 3.8 us（23.7%），CUDA Graph 3.4 us（14.7%），建图 400 us 约 50 步回本

## 延伸阅读

- NVIDIA CUDA Programming Guide：https://docs.nvidia.com/cuda/cuda-programming-guide/
- Harris, "How to Optimize Data Transfers in CUDA C/C++"（2012）：https://developer.nvidia.com/blog/how-optimize-data-transfers-cuda-cc/
- Harris, "How to Overlap Data Transfers in CUDA C/C++"（2012）：https://developer.nvidia.com/blog/how-overlap-data-transfers-cuda-cc/
- Gray, "Getting Started with CUDA Graphs"（2019）：https://developer.nvidia.com/blog/cuda-graphs/
