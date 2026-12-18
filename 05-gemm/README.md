# GPU-05 GEMM 逐步优化：配套代码

[![在 Colab 中打开](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zyaochen/zero-to-gpu/blob/main/colab/05-gemm.ipynb)　CPU 练习和单元测试可以直接在 Colab 里跑。

GPU-05 对应 GEMM 每一级分块的性能账本和优化效果。配套代码模拟不同分块策略下的实际显存流量、共享内存复用和 SM 多块驻留占用率，回答“为什么分块能加速、线程分块怎样降低共享内存读次数、低占用率在 GEMM 中为何常见”三个问题。

## 文件清单

| 文件 | 环境 | 做什么 | 对应章节 |
|------|------|--------|----------|
| `sim_gemm.py` | Python 3.9+ | 朴素/块分块实际 HBM 访存、线程分块 SMEM 读次数、FP32/BF16 Roofline 瓶颈分析 | 第 1-4、8 章 |
| `sim_occupancy.py` | Python 3.9+ | H100 多块驻留占用率（64 warp/SM、64K 寄存器、228 KiB SMEM）、参数扫描、缓冲级数权衡 | 第 4-5 章 |
| `test_gemm.py` | Python 3.9+ | 10 项单元测试：严格验证访存公式、路径峰值、SMEM 复用与多块占用率 | 全章 |
| `sgemm_naive.cu` | CUDA | 朴素 SGEMM CUDA 示例（需要 GPU） | 第 1-2 章 |
| `benchmark.sh` | CUDA + ncu | GPU 实测与对比脚本（需要 GPU） | 第 8 章 |

## 运行命令与期望输出

### 1. 朴素 GEMM 访存基准（强度 0.25 FLOP/字节）

```bash
python3 sim_gemm.py naive --m 4096 --n 4096 --k 4096
```

```
朴素 GEMM                     M×N×K               浮点运算       理论下限 MB       朴素访存 MB
-------------------------------------------------------------------------------------
矩阵尺寸               4096x4096x4096    137,438,953,472         201.3      549822.9

理论下限：A[4096x4096] + B[4096x4096] + C[4096x4096]（每元素只读/写一次）
朴素访存：无片上复用，每个 C[i,j] 沿全 K 读 A、B

算术强度（理论下限）：682.67 FLOP/字节
算术强度（朴素实现）：0.25 FLOP/字节
```

### 2. 块分块实际 HBM 访存（128×128 将访存从 549.8 GB 压到 4.36 GB）

```bash
python3 sim_gemm.py blocked --m 4096 --n 4096 --k 4096 --bm 128 --bn 128 --bk 8
```

```
分块 GEMM                   M×N×K      BM×BN×BK       实际访存 MB     强度 FLOP/B
----------------------------------------------------------------------------
分块参数             4096x4096x4096     128x128x8        4362.1         31.51

分块描述：网格 32×32 blocks，沿 K 走 512 段 (BK=8)；A 读 32 遍 (2147.5 MB)，B 读 32 遍 (2147.5 MB)，C 写 67.1 MB
Block 布局：32 × 32 = 1024 blocks
相对朴素削减：126.0x（朴素 549822.9 MB → 分块 4362.1 MB）
相对理论下限：21.7x（下限 201.3 MB，L2 缓存可进一步压低）
```

### 3. 线程分块对共享内存读次数的影响（8×8 降为 1/8）

```bash
python3 sim_gemm.py thread-tile --m 4096 --n 4096 --k 4096
```

```
   TM×TN     每步SMEM读      每步乘加       每次乘加读SMEM     SMEM强度 FLOP/B       累加寄存器
------------------------------------------------------------------------------
     1×1           2         1           2.000              0.25           1
     2×2           4         4           1.000              0.50           4
     4×4           8        16           0.500              1.00          16
     8×1           9         8           1.125              0.44           8
     8×4          12        32           0.375              1.33          32
     8×8          16        64           0.250              2.00          64
    16×8          24       128           0.188              2.67         128

说明：每乘加读共享内存次数 = (TM + TN) / (TM × TN)，8×8 相对 1×1 降为 1/8（2.000 → 0.250）
约束：每线程寄存器硬上限 255 个 32-bit 寄存器，超限将溢出到 local memory
```

### 4. 算术强度与 Roofline 瓶颈分析（H100 FP32 峰值 67 TFLOPS，拐点 20 FLOP/B）

```bash
python3 sim_gemm.py intensity --m 4096 --n 4096 --k 4096 --gpu h100-sxm
```

```
算术强度分析 | GPU: H100 SXM | 路径: FP32 CUDA Core
  峰值: 67.0 TFLOPS，HBM 带宽: 3.35 TB/s，拐点: 20.0 FLOP/B，计算下限: 2.05 ms
------------------------------------------------------------------------------------------
分块配置                          HBM 访存 MB      搬运耗时 ms         算术强度         瓶颈
------------------------------------------------------------------------------------------
朴素（无分块）                        549822.9       164.13         0.25         带宽
块分块 32×32                       17247.0         5.15         7.97         带宽
块分块 64×64                        8657.0         2.58        15.88         带宽
块分块 128×128                      4362.1         1.30        31.51         算力
块分块 256×128                      3288.3         0.98        41.80         算力
理论下限（每元素一次）                       201.3        0.060       682.67         下限
```

### 5. H100 多块驻留占用率分析（每 SM 64 warp、64K 寄存器）

```bash
python3 sim_occupancy.py analyze
```

```
GEMM 占用率分析 | GPU: H100 SXM (SM=132, 寄存器/SM=64K, 最大 warp/SM=64)
------------------------------------------------------------------------------------------------------------
TM×TN     Block    估算Regs    对齐Regs    块/SM    活跃Warp      占用率  评估
------------------------------------------------------------------------------------------------------------
1×1         256        29        32       8        64   100.0%  高占用率，TLP 充足
2×2         256        36        40       6        48    75.0%  高占用率，TLP 充足
4×4         256        56        56       4        32    50.0%  中等占用率，ILP + TLP 均衡
4×8         256        80        80       3        24    37.5%  低占用率，GEMM 常态（靠 ILP + 双缓冲）
8×4         256        80        80       3        24    37.5%  低占用率，GEMM 常态（靠 ILP + 双缓冲）
8×8         256       120       120       2        16    25.0%  低占用率，GEMM 常态（靠 ILP + 双缓冲）
8×16        256       200       200       1         8    12.5%  极低占用率，需高 ILP 与多级流水
16×16       256       344       256       1         8    12.5%  寄存器溢出到 local mem（应缩小分块）
```

### 6. 参数空间扫描

```bash
python3 sim_occupancy.py sweep
```

```
推荐配置：
  均衡型（占用率 >= 50%）：Block=128，TM×TN=4×4，占用率=56.2%
  高 ILP 型（GEMM 常用）：Block=128，TM×TN=8×8，占用率=25.0%（需配双缓冲流水）
```

### 7. 共享内存与缓冲级数权衡（H100 228 KiB/SM，opt-in 227 KiB/block）

```bash
python3 sim_occupancy.py shared-memory
```

```
共享内存与缓冲级数权衡 | H100: 228 KiB/SM，静态默认 48 KiB，动态 opt-in 最大 227 KiB
--------------------------------------------------------------------------------------------------
分块 BM×BN×BK            单缓冲 KiB     两级 KiB     三级 KiB      两级默认48K    两级opt-in
--------------------------------------------------------------------------------------------------
64×64×8                    4.0        8.0       12.0            ✓           ✓
128×128×8                  8.0       16.0       24.0            ✓           ✓
256×128×8                 12.0       24.0       36.0            ✓           ✓
128×128×16                16.0       32.0       48.0            ✓           ✓
128×256×16                24.0       48.0       72.0            ✓           ✓
128×256×32                48.0       96.0      144.0     需 opt-in           ✓
```

### 8. 完整测试套件

```bash
python3 test_gemm.py
```

```
✓ test_flops_and_min_gbytes
✓ test_naive_gbytes_and_intensity
✓ test_blocked_actual_traffic_not_lower_bound
✓ test_blocked_monotonicity_with_tile_size
✓ test_fp32_vs_bf16_ridge_point
✓ test_thread_tile_smem_reuse_exact
✓ test_h100_occupancy_multi_block_exact
✓ test_occupancy_register_monotonicity_and_spill
✓ test_shared_memory_h100_limits
✓ test_small_and_non_divisible_matrices

结果：10 通过，0 失败
```

## 参考资料

- NVIDIA H100 Tensor Core GPU 规格页与 Hopper Tuning Guide
- Boehm (2022), "How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance: a Worklog"
- Volkov (2010), "Better Performance at Lower Occupancy" (GTC 2010)
- NVIDIA CUTLASS 文档：Efficient GEMM in CUDA
