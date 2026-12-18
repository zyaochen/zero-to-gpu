# GPU-06 Tensor Core 与低精度

[![在 Colab 中打开](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zyaochen/zero-to-gpu/blob/main/colab/06-tensor-core.ipynb)　CPU 练习和单元测试可以直接在 Colab 里跑。

配套代码：Tensor Core 稠密峰值、片段寄存器占用、SM 喂数与流水周期模型、FP8/FP4 精确范围及 DeepSeek-V3 FP8 配方的 CPU 模拟器和单元测试。

## 文件清单

| 文件 | 环境 | 做什么 | 对应文档章节 |
|------|------|--------|-------------|
| `sim_tc.py` | Python 3.9+ | Tensor Core 稠密峰值、片段元素与 32-bit 寄存器占用、SMEM 喂数强度、多级流水周期模型 | 第 1-4 章 |
| `sim_quantize.py` | Python 3.9+ | FP32/BF16/FP16/FP8/FP4 精确表示范围、缩放因子开销、量化噪声与 DeepSeek-V3 FP8 配方 | 第 5-7 章 |
| `test_tc.py` | Python 3.9+ | 10 个单元测试：验证硬件峰值、64 warps/SM、片段寄存器、流水线与低精度格式边界 | 全章 |

## 运行方式

### 查看 Tensor Core 峰值

```bash
python3 sim_tc.py peak
python3 sim_tc.py peak --dtype fp8
python3 sim_tc.py peak --gpu b200 --dtype bf16
```

### 查看片段布局与寄存器占用

```bash
python3 sim_tc.py fragment --api mma.sync
python3 sim_tc.py fragment --api wgmma
python3 sim_tc.py fragment --api tcgen05
```

### 计算 GEMM 的全局与片上喂数强度

```bash
python3 sim_tc.py strength
python3 sim_tc.py strength --m 8192 --n 8192 --k 4096 --tile-m 256 --tile-n 256
```

### 对比主循环流水（Luo et al. 2024 全局延迟 478.8 cycles）

```bash
python3 sim_tc.py pipeline --mode sync
python3 sim_tc.py pipeline --mode double-buffer
python3 sim_tc.py pipeline --mode multistage --stages 4
```

### 浮点格式、缩放开销与 DeepSeek-V3 FP8 配方

```bash
python3 sim_quantize.py format
python3 sim_quantize.py format --fmt fp8-e5m2 --check-range 1e-5 1e4
python3 sim_quantize.py overhead --params 671 --granule vector
python3 sim_quantize.py noise
python3 sim_quantize.py deadzone --fmt fp8-e5m2 --grad-scale 256.0
python3 sim_quantize.py deepseekmoe
```

### 运行单元测试

```bash
python3 test_tc.py
```

## 期望输出

### `sim_tc.py peak`

```
GPU                    架构                SM  TC/SM   最大Warp/SM     稠密峰值(TFLOPS)     精度
----------------------------------------------------------------------------------------
H100 SXM               Hopper           132      4          64              989   bf16
```

### `sim_tc.py fragment --api mma.sync`

```
API                      mma.sync
Shape (M×N×K)             16×8×16
参与线程数                          32
A (元素 / 寄存器)           8 / 4 (.f16x2)
B (元素 / 寄存器)           4 / 2 (.f16x2)
C/D (元素 / 寄存器)           4 / 4 (.f32)
总计每线程元素数                       16
总计 32-bit 寄存器                  10
总计寄存器字节                        40
```

### `sim_tc.py pipeline --mode multistage --stages 4`

```
参数                                                     值
----------------------------------------------------------
GPU                                             H100 SXM
Tile (M×N×K)                                  128×128×64
每 k-step 字节 (BF16)                              32.0 KiB
计算周期 (4096 FLOP/cyc)                               512.0
全局内存延迟 (cycles)                                    478.8
SMEM 搬入带宽周期 (128B/c)                               256.0

模式                                      multistage (4 级)
每 k-step 有效周期                                      512.0
峰值 TFLOPS (BF16 稠密)                                  989
流水利用率                                             100.0%
推估吞吐 (TFLOPS)                                      989.0

【出处】全局内存延迟 478.8 cycles 与 SMEM 128 B/cycle 取自 Luo et al. 2024 (arXiv:2402.13499)
```

### `sim_quantize.py format`

```
格式            位宽         最大可表示         最小正规数        最小次正规数       1附近间距
------------------------------------------------------------------------
fp32          32     3.403e+38     1.175e-38     1.401e-45   1.192e-07
  IEEE 754 binary32
bf16          16      3.39e+38     1.175e-38     9.184e-41    0.007812
  指数同 FP32，训练通常无需 loss scaling
fp16          16      6.55e+04     6.104e-05      5.96e-08   0.0009766
  IEEE 754 binary16，绝对值 < 2^-24 下溢为 0
fp8-e4m3       8           448       0.01562      0.001953       0.125
  Hopper+ (Micikevicius et al. 2022)：权重/激活推荐，精度高于 E5M2
fp8-e5m2       8     5.734e+04     6.104e-05     1.526e-05        0.25
  Hopper+ (Micikevicius et al. 2022)：梯度推荐，动态范围同 FP16
fp4-e2m1       4             6             1           0.5         0.5
  Blackwell MXFP4 (4.25 b/elem) / NVFP4 (4.5 b/elem)，必须配细粒度块缩放
```

### `test_tc.py`

```
✓ test_architecture_warps_per_sm
✓ test_mma_sync_fragment_registers_vs_elements
✓ test_strength_and_smem_feeding_threshold
✓ test_pipeline_monotonicity_and_luo2024_latency
✓ test_fp8_and_fp4_exact_format_ranges
✓ test_scale_overhead_effective_bits
✓ test_quantization_noise_monotonicity
✓ test_deadzone_range_checks
✓ test_deepseek_v3_recipe_specs
✓ test_specs_dense_peaks

结果：10 通过，0 失败
```

## 参考资料

- NVIDIA H100 / B200 Tensor Core GPU 官方规格与 PTX ISA 文档
- Luo et al. (2024), "Benchmarking and Dissecting the Nvidia Hopper GPU Architecture" (arXiv:2402.13499)
- Micikevicius et al. (2022), "FP8 Formats for Deep Learning" (arXiv:2209.05433)
- DeepSeek-AI (2024), "DeepSeek-V3 Technical Report" (arXiv:2412.19437)
