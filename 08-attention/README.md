# GPU-08 注意力内核：配套代码

[![在 Colab 中打开](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zyaochen/zero-to-gpu/blob/main/colab/08-attention.ipynb)　CPU 练习和单元测试可以直接在 Colab 里跑。

GPU-08 注意力内核的配套练习：标准三段式 vs 分块融合（FA2）的 HBM 流量与算力账本、在线 softmax 与 MUFU 指数开销分析、目标 GPU 真实 SMEM 容量下的块大小与 IO 下界分析。

## 文件与环境

| 文件 | 环境 | 做什么 | 对应文档章节 |
|-----|-----|--------|-----------|
| `sim_attn.py` | Python 3.9+ | 标准三段式 vs FA2 分块融合的 HBM 流量、算力下限（`4 N² d heads`）与 FA1-FA4 公开实测表 | GPU-08 第 1-8 章 |
| `sim_online_softmax.py` | Python 3.9+ | 在线 softmax 与 MUFU `exp` 真实耗时（H100 132 SM × 16 × 1.83 GHz）、SMEM 分块与 `4Nd` / `Θ(N²d²/M)` IO 下界 | GPU-08 第 2、6-8 章 |
| `test_attn.py` | Python 3.9+ | 7 个单元测试：严格验证读写账、算力下限、在线 softmax 数值等价与 MUFU 耗时 | 全篇 |
| `triton_attn.py` | PyTorch + Triton | FlashAttention-2 Triton 教学框架（需 GPU） | GPU-08 第 3-5 章 |
| `gpu_attn_ref.cu` | CUDA 12+ | FlashAttention CUDA 教学参考框架（需 GPU，112 KiB opt-in SMEM） | GPU-08 第 2-3 章 |

CPU 模拟器无额外依赖，仅使用 Python 3.9+ 标准库与 `common/specs.py`。

## 运行命令与期望输出

### 1. 标准三段式注意力账本（H100，N=8192, d=128, 32 头）

```bash
python3 sim_attn.py naive --seq-len 8192 --head-dim 128 --num-heads 32 --gpu h100-sxm
```

```
标准三段式注意力（全注意力）
  序列长度 N = 8192, 头维度 d = 128, 头数 = 32
  总矩阵乘计算量：1.100 TFLOP
  HBM 读 8.79 GB, 写 8.66 GB, 总 17.45 GB
  算术强度：63.0 FLOP/B
  带宽受限（3.35 TB/s）：5208.4 μs（5.21 ms）
  算力受限（989 TFLOPS BF16）：1111.7 μs（1.11 ms）
  瓶颈：带宽
```

### 2. 分块融合注意力（FA2 外扫 Q，B=256）

```bash
python3 sim_attn.py blocked --seq-len 8192 --head-dim 128 --num-heads 32 --block-size 256 --gpu h100-sxm
```

```
分块融合注意力（FA2 外扫 Q, B=256）（全注意力）
  序列长度 N = 8192, 头维度 d = 128, 头数 = 32
  总矩阵乘计算量：1.100 TFLOP
  HBM 读 4.36 GB, 写 0.07 GB, 总 4.43 GB
  算术强度：248.2 FLOP/B
  带宽受限（3.35 TB/s）：1322.1 μs（1.32 ms）
  算力受限（989 TFLOPS BF16）：1111.7 μs（1.11 ms）
  瓶颈：带宽
```

### 3. 标准 vs FA2 对比视图与 FA1-FA4 公开实测

```bash
python3 sim_attn.py savings --seq-len 8192 --head-dim 128 --num-heads 32 --block-size 256 --gpu h100-sxm
python3 sim_attn.py benchmarks
```

```
对比：标准三段式 vs 分块融合（FA2）
  参数：N=8192, d=128, heads=32, block_size=256, causal=False
  计算量：1.100 TFLOP（989 TFLOPS 算力下限 1.11 ms）

  标准三段式：17.45 GB HBM（读 8.79 + 写 8.66）
  FA2 分块：  4.43 GB HBM（读 4.36 + 写 0.07）
  削减：      13.02 GB (74.6%)

  @ 3.35 TB/s HBM / 989 TFLOPS BF16：
    标准访存耗时：5208.4 μs (5.21 ms)
    FA2 访存耗时：1322.1 μs (1.32 ms)
    算力耗时下限：1111.7 μs (1.11 ms)
    访存流量加速：3.94x
```

### 4. 在线 softmax 与 MUFU `exp` 开销分析（H100 MUFU 为真实瓶颈）

```bash
python3 sim_online_softmax.py scaling --seq-len 8192 --head-dim 128 --num-heads 32 --block-size 256 --gpu h100-sxm
```

```
在线 softmax 与 MUFU exp 开销分析 (H100 SXM)
  参数：N=8192, d=128, heads=32, block_size=256
  块数：32，每 token 重缩放：31 次
  总 exp 计算量：2.156 GExp（主 softmax 2.147 G + 重缩放 8.13 M）
  MUFU 峰值吞吐：3865.0 GExp/s（132 SM × 16 exp/cyc × 1.83 GHz）
  MUFU 纯 exp 耗时下限：557.7 μs（0.56 ms）
  对比 Tensor Core 矩阵乘下限（989 TFLOPS）：1111.7 μs（exp/GEMM = 50.2%）
```

### 5. H100 227 KiB opt-in SMEM 约束下的块大小推荐

```bash
python3 sim_online_softmax.py blocks --seq-len 8192 --head-dim 128 --num-heads 32 --gpu h100-sxm
```

```
推荐块大小 (H100 SXM)
  SRAM 上限：227 KiB（默认取 GPU opt-in）
  head_dim：128，序列长度：8192，头数：32
  单块 Q/K/V/O+S 同驻最大块大小：170
  block_size= 64: 128 块，重缩放 127x/token，HBM 17.31 GB，MUFU exp 564.2 μs
  block_size=128:  64 块，重缩放  63x/token，HBM 8.72 GB，MUFU exp 559.9 μs
```

### 6. IO 下界分析（Dao et al. 2022 定理 1）

```bash
python3 sim_online_softmax.py io-lower --seq-len 8192 --head-dim 128 --num-heads 32 --gpu h100-sxm
```

```
FlashAttention IO 下界分析（Dao et al. 2022 定理 1）
  GPU：H100 SXM, SRAM：227 KiB (M=116,224 BF16), N=8192, d=128, heads=32

  标准三段式 (4Nd + 4N²)：        17.45 GB  (@ 3.35 TB/s: 5.21 ms)
  FA2 分块 (B=256):               4.43 GB  (@ 3.35 TB/s: 1.32 ms)
  FA1 渐近下界量级 (N²d²/M)：     0.61 GB  (Θ(N²d²/M))
  绝对输入输出下限 (4Nd)：         0.27 GB  (@ 3.35 TB/s: 0.080 ms)
  FA2 相对标准削减：3.94x（距 4Nd 下限仍有 K/V 重读开销）
```

### 7. 单元测试

```bash
python3 test_attn.py
```

```
✓ test_naive_attn_exact_reads_and_writes
✓ test_compute_flops_includes_two_gemms_and_heads
✓ test_blocked_fa2_traffic_and_causal
✓ test_online_softmax_numerical_equivalence
✓ test_mufu_exp_cost_real_h100_and_b200
✓ test_io_lower_bound_and_sram_defaults
✓ test_scaling_and_monotonicity

结果：7 通过，0 失败
```

## 参考资料

- Dao et al. (2022), "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness" (arXiv:2205.14135)
- Milakov & Gimelshein (2019), "Online normalizer calculation for softmax" (arXiv:1805.02867)
- Dao (2023), "FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning" (arXiv:2307.08691)
- Shah et al. (2024), "FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision" (arXiv:2407.08608)
- Shah et al. (2026), "FlashAttention-4" (arXiv:2603.05451)
