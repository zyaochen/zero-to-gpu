# GPU-07 Triton、CUTLASS 与 CuTe DSL：配套代码

[![在 Colab 中打开](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zyaochen/zero-to-gpu/blob/main/colab/07-dsl.ipynb)　CPU 练习和单元测试可以直接在 Colab 里跑。

GPU-07 Triton、CUTLASS 与 CuTe DSL 的配套练习：Triton `GROUP_SIZE_M` 块分组、CuTe 布局代数与 `Swizzle<B, M, S>` 位级模拟、持久化 kernel 网格和各 GPU 真实共享内存上限下的 autotune 配置过滤。

## 文件表

| 文件 | 环境 | 做什么 | 对应文档章节 |
|------|------|--------|-----------|
| `sim_dsl.py` | Python 3.9+ stdlib | Triton 块分组模拟、CuTe 布局代数、真实 SMEM 配置过滤、32-bank Swizzle 位级模拟 | GPU-07 第 1-9 章 |
| `sim_autotune.py` | Python 3.9+ stdlib | 共享内存用量校验、持久化 kernel 网格分析（`min(SM, tiles)`）、Autotune 配置扫描 | GPU-07 第 3-4 章 |
| `test_dsl.py` | Python 3.9+ stdlib | 8 个单元测试：验证 90→54 块分组、行列 coalesce、Swizzle 冲突路数与各卡 SMEM 上限 | 全章 |
| `gpu_triton_mm.py` | PyTorch + Triton | Triton 矩阵乘 kernel 框架（需 GPU） | GPU-07 第 2-3 章 |
| `gpu_cute_add.py` | CUTLASS 3.x / CuTe DSL | CuTe DSL 布局和 swizzle 示例（需 GPU） | GPU-07 第 6-8 章 |
| `bench_dsl.sh` | NVIDIA GPU + Triton | Triton 和 CuTe 的 benchmark 脚本（需 GPU） | GPU-07 第 10 章 |

## 运行方式

### CPU 模拟（无需 GPU）

```bash
# 块调度效果（Triton 教程 9×9×9 块网格，GROUP_SIZE_M=3：90 块 → 54 块）
python3 sim_dsl.py block-order --m 1152 --n 1152 --k 1152 --group-size-m 3 --block-size-m 128 --block-size-n 128 --block-size-k 128

# CuTe 布局代数演示（行主序 256×128 连续合并）
python3 sim_dsl.py layout-algebra --shape "256:128,128:1" --coalesce

# GEMM 自动调优配置空间（H100 真实 227 KiB opt-in SMEM）
python3 sim_dsl.py config-search --gpu h100-sxm --m 4096 --n 4096 --k 4096 --dtype f32

# CuTe Swizzle<5, 0, 5> 32-bank 冲突位级模拟（列 32-way → 1-way）
python3 sim_dsl.py swizzle --dtype f32 --swizzle-bits 5

# 共享内存用量与各卡上限校验（48 / 99 / 163 / 227 KiB）
python3 sim_autotune.py smem-usage --block-m 128 --block-n 128 --block-k 32 --dtype f32

# 持久化 kernel 网格分析（H100 132 SM 处理 4096 瓦片）
python3 sim_autotune.py persistent-grid --gpu h100-sxm --m 4096 --n 4096 --k 4096 --block-m 64 --block-n 64

# Autotune 配置过滤对比（H100 227 KiB vs A100 163 KiB vs RTX 4090 99 KiB）
python3 sim_autotune.py autotune-sweep --gpu h100-sxm --m 4096 --n 4096 --k 4096
python3 sim_autotune.py autotune-sweep --gpu a100-sxm --m 4096 --n 4096 --k 4096
python3 sim_autotune.py autotune-sweep --gpu rtx-4090 --m 4096 --n 4096 --k 4096

# 原地累加清零成本
python3 sim_autotune.py reset-to-zero --gpu h100-sxm --m 4096 --n 4096

# 运行所有单元测试
python3 test_dsl.py
```

## 期望输出

### 块调度分析（复现 Triton 官方教程 90 → 54）

```
Triton 块调度分析 (1152×1152×1152, block=128×128×128)
  网格尺寸 (M×N×K 块)       9×9×9 (输出 81 块)
  考察窗口 (前 N 个输出块)  9
  行主序唯一 A/B 块加载     90 块 (1 A行 + 9 B列)
  GROUP_SIZE_M=3 唯一加载  54 块 (3 A行 + 3 B列)
  L2 唯一块加载减少         40.0%
```

### CuTe Swizzle 32-Bank 冲突分析

```
CuTe Swizzle 32-Bank 冲突分析 (32×32, f32)
  硬件规格              32 banks × 4 B (128 B/周期)
  Swizzle 映射          Swizzle<5, 0, 5>
  无 Swizzle 冲突路数   行 1-way / 列 32-way
  Swizzle 后冲突路数    行 1-way / 列 1-way
  列访问冲突路数降幅    96.9%
```

### 配置空间过滤（H100 真实 227 KiB opt-in）

```
GEMM 自动调优配置空间 (H100 SXM, 4096×4096×4096, f32, stages=2)
  max_smem_kb           227 KiB
  theoretical_configs   64
  valid_configs         55
  filter_ratio          85.9%
```

### 持久化 Kernel 网格分析

```
持久化 Kernel 网格分析 (H100 SXM, SM=132, 4096×4096×4096)
  输出瓦片网格               64×64 = 4096 blocks
  持久化启动块数             132 blocks (min(SM, tiles))
  每 SM 最多处理瓦片数       32
  网格缩减倍数               31.03x
```

### Autotune 过滤对比（54 个候选，BF16，BK=64）

```
Autotune 配置扫描 (H100 SXM, 4096×4096×4096, bf16, BK=64)
  max_smem_kb            227 KiB (最大候选 321 KiB)
  all_candidate_configs  54
  valid_configs_count    46
  filter_ratio           85.2%
```

在 A100（163 KiB）下保留 36/54（66.7%），在 RTX 4090（99 KiB）下保留 16/54（29.6%）。

### 测试输出

```
✓ test_block_order_triton_tutorial_exact
✓ test_layout_algebra_row_and_col_coalesce
✓ test_swizzle_bit_exact_conflict_ways
✓ test_config_search_real_kb_not_mb
✓ test_smem_usage_real_hardware_thresholds
✓ test_persistent_grid_min_sm_tiles
✓ test_autotune_sweep_gpu_monotonicity
✓ test_reset_to_zero_cost

结果：8 通过，0 失败
```

## 参考资料

1. Triton 官方矩阵乘教程（块分组、持久化）
   - https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html
   - https://triton-lang.org/main/getting-started/tutorials/09-persistent-matmul.html
2. NVIDIA CUTLASS / CuTe Layout Algebra 与 `Swizzle<B, M, S>` 文档
3. NVIDIA Hopper / Ampere / Ada Compute Capability 共享内存规格表（H100 227 KiB、A100 163 KiB、RTX 4090 99 KiB）
