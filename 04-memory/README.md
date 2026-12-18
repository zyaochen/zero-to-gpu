# 04-memory：访存与归约

[![在 Colab 中打开](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zyaochen/zero-to-gpu/blob/main/colab/04-memory.ipynb)　CPU 练习和单元测试可以直接在 Colab 里跑。

GPU-04「访存与归约：合并访存、共享内存与 warp 归约」的配套代码。

模拟和分析 GPU 全局内存的 32 字节 sector 合并、共享内存的 32-bank 冲突，以及 Harris 矩阵转置与并行归约七步优化。

## 文件一览

| 文件 | 环境 | 做什么 | 文档章节 |
|------|------|--------|---------|
| `sim_memory.py` | Python 3.9+ | CPU 模拟器：sector 去重计数、bank 冲突、Harris 转置与归约七步 | 第 1-7 章 |
| `test_memory.py` | Python 3.9+ | 单元测试（11 个测试，验证精确数值、单调性与边界条件） | 第 1-7 章 |
| `gpu_launch.py` | Python 3.9+ | GPU 内核启动配置与规格速查 | 第 1-7 章 |
| `coalesce.cu` | CUDA、Volta+ | 全局内存合并访存示例（三种步长模式） | 第 1-2 章 |
| `transpose.cu` | CUDA、Volta+ | Harris 转置三版本（naive、padded、xor_swizzle） | 第 5 章 |
| `reduce.cu` | CUDA、Volta+ | Harris 归约七步优化（从朴素到 warp shuffle） | 第 6-7 章 |
| `ncu_mem.sh` | Nsight Compute | 分析脚本：运行 ncu 采集内存指标 | 第 1-7 章 |

## 快速开始

### 单元测试

```bash
python3 test_memory.py
```

预期输出：11 个 ok

```
ok   test_coalesce_continuous
ok   test_coalesce_misaligned_offset
ok   test_coalesce_stride_2_and_aos_stride_4
ok   test_coalesce_stride_8_and_col
ok   test_coalesce_empty_and_broadcast
ok   test_bank_conflicts_gcd_rule
ok   test_transpose_harris_m2050_and_k20c
ok   test_transpose_h100_units
ok   test_reduce_harris_7_stages_monotonic
ok   test_reduce_dtype_size_and_h100_scaling
ok   test_hardware_constants
```

### Sector 合并分析

```bash
# 连续对齐读：4 个 sector，100.0% 利用率
python3 sim_memory.py coalesce --pattern row --m 128 --n 32 --stride 1
```

预期输出：
```
模式         row
矩阵         128x32
步长         1（偏移 0 B）
有效字节            128 B
实际搬运            128 B
Sector 数          4
利用率          100.0%
```

```bash
# 按列读：32 线程各占一个 32B sector，共 32 个 sector，12.5% 利用率
python3 sim_memory.py coalesce --pattern col --m 128 --n 32 --stride 1
```

预期输出：
```
模式         col
矩阵         128x32
步长         1（偏移 0 B）
有效字节            128 B
实际搬运           1024 B
Sector 数         32
利用率           12.5%
```

### Bank 冲突分析

```bash
# 步长 1：无冲突；步长 16：16 路冲突；步长 32：32 路冲突（最坏）
python3 sim_memory.py bank --stride 1
python3 sim_memory.py bank --stride 16
python3 sim_memory.py bank --stride 32
```

预期输出：
```
步长         1
Bank 冲突路数         1
状态         无冲突（gcd(1, 32) = 1）
步长         16
Bank 冲突路数        16
状态         16 路冲突（gcd(16, 32) = 16，串行化 16x）
步长         32
Bank 冲突路数        32
状态         32 路冲突（gcd(32, 32) = 32，串行化 32x）
```

### Harris 转置带宽与耗时

```bash
python3 sim_memory.py transpose --m 4096 --n 4096
```

预期输出（Harris 2013 M2050 公开实测；加 `--gpu k20c` 或 `--gpu h100-sxm` 可切换基准）：
```
基准：Tesla M2050 (Harris 2013 实测)
矩阵：4096 × 4096 FP32，读写总流量：134.22 MB (0.134 GB)

优化阶段                         GB/s       占拷贝比      时间 (ms)
----------------------------------------------------------
copy (参照天花板)               105.20     100.0%        1.276
naive (按列写不合并)              18.80      17.9%        7.139
coalesced (32路冲突)           51.30      48.8%        2.616
no_bank_conflicts           99.50      94.6%        1.349
```

### Harris 归约七步优化

```bash
python3 sim_memory.py reduce --n 4194304 --dtype fp32
```

预期输出（Harris 2007 G80 4M int32 公开实测；加 `--gpu h100-sxm` 可按占理论带宽比例缩放估算）：
```
基准：NVIDIA G80 (Harris 2007 公开实测，理论带宽 86.4 GB/s)
元素数：4194304，类型：fp32（4 B），读总流量：16.78 MB

阶段       优化说明                     GB/s      占理论%     时间 (ms)      累计加速
------------------------------------------------------------------------
stage1   交错寻址 + 分支发散             2.083      2.4%       8.054     1.00x
stage2   交错寻址 + bank 冲突          4.854      5.6%       3.456     2.33x
stage3   顺序寻址（消冲突）               9.741     11.3%       1.722     4.68x
stage4   加载时先加一次                17.377     20.1%       0.965     8.34x
stage5   展开最后一个 warp            31.289     36.2%       0.536    15.02x
stage6   完全展开循环                 43.996     50.9%       0.381    21.12x
stage7   每线程累加多个元素              62.671     72.5%       0.268    30.09x
```

### GPU 启动配置与规格查询

```bash
python3 gpu_launch.py
```

预期输出：
```
GPU 规格                                                       h100-sxm
--------------------------------------------------------------------------------
架构                             Hopper
SM 数                           132
BF16 峰值                             989 TFLOPS
HBM 带宽                             3.35 TB/s
NVLink 双向带宽                         900 GB/s
PCIe 双向带宽                           128 GB/s

推荐启动配置                                                      
--------------------------------------------------------------------------------
memory          block=256  grid=  3907  shared_mem=     0B
compute         block=128  grid=  7813  shared_mem=     0B
reduce          block=256  grid=  3907  shared_mem=  1024B

带宽利用率目标                                                     
--------------------------------------------------------------------------------
连续访问 (stride=1)                100% (理想)
步长 2                           ~50%
步长 8                           ~12.5%

Bank 冲突目标（共享内存）                                             
--------------------------------------------------------------------------------
无冲突 (stride=1)                 1x 延迟
4 路冲突                          4x 延迟
32 路冲突（最坏）                     32x 延迟（应避免）
```

## GPU 端编译与分析（需要 GPU 机器）

### 编译 CUDA 内核

```bash
nvcc -O3 -std=c++17 -arch=sm_80 coalesce.cu -o coalesce
nvcc -O3 -std=c++17 -arch=sm_80 transpose.cu -o transpose
nvcc -O3 -std=c++17 -arch=sm_80 reduce.cu -o reduce
```

### 用 Nsight Compute 分析

```bash
./ncu_mem.sh ./transpose
./ncu_mem.sh ./reduce
```

关键指标：
- **sectors ÷ requests**：4 字节连续加载理想值为 4；大于 4 表示存在白搬
- **有效带宽 / 拷贝带宽**：以同卡拷贝 kernel 作天花板
- **Bank Conflicts**：共享内存冲突数应接近 0

## 参考文献

1. NVIDIA CUDA Programming Guide: Writing CUDA Kernels（Global Memory & Shared Memory）
2. Harris, M. (2013). "An Efficient Matrix Transpose in CUDA C/C++"
3. Harris, M. (2007). "Optimizing Parallel Reduction in CUDA"
4. NVIDIA Nsight Compute Profiling Guide
