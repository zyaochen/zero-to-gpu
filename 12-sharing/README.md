# 12-sharing

[![在 Colab 中打开](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zyaochen/zero-to-gpu/blob/main/colab/12-sharing.ipynb)　CPU 练习和单元测试可以直接在 Colab 里跑。

GPU-12 MIG、MPS 与容器的配套代码：A100-80GB / H100-80GB MIG profile 与硬件放置校验、MPS 架构 chunk 静态分区 / 活跃线程比例规划，以及基于 Roofline 与共享 HBM 争用的解析多进程吞吐模型。

## 文件清单

| 文件 | 环境 | 做什么 | 对应文档 |
|------|------|--------|---------|
| `sim_mig_plan.py` | Python 3.9+ 标准库 | A100-80GB / H100-80GB MIG profile 表、`{start}:span` 硬件放置校验、创建顺序对比与碎片反例 | GPU-12 第 2-3 章 |
| `sim_mps_calc.py` | Python 3.9+ 标准库 | 架构固定 chunk（Hopper 8 SM/chunk）静态分区、`CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` 规划、Roofline 争用吞吐模型 | GPU-12 第 5-6、8 章 |
| `test_sharing.py` | Python 3.9+ 标准库 | 8 项单元测试：80GB profile 规格、硬件放置与碎片、chunk 硬上限、Roofline 争用方向检验 | 全章 |

## 运行方式

### MIG 计算器

```bash
# 列出 A100-80GB / H100-80GB 所有支持的 profile 与合法起始槽位
python3 sim_mig_plan.py avail

# 验证两个 3g.40gb 占满 8 槽位后放不下第 3 个 1g.10gb
python3 sim_mig_plan.py check --demand 3g.40gb 3g.40gb 1g.10gb

# 验证合法组合 4g.40gb + 3g.40gb
python3 sim_mig_plan.py check --demand 4g.40gb 3g.40gb

# 对比创建顺序的影响（3g.40gb 先建会占住 {0}:4，导致 4g.40gb 失败）
python3 sim_mig_plan.py order --demand 3g.40gb 4g.40gb

# 查看硬件上限与碎片反例
python3 sim_mig_plan.py ceiling
```

### MPS 计算器

```bash
# 查看 Hopper（H100 SXM 132 SM = 16 chunks × 8 SM + 余 4 SM）硬件 chunk 布局
python3 sim_mps_calc.py chunk --gpu h100-sxm --mps-version v3

# 静态 SM 分区（合法划分 + v3 客户端 1 认领 4 个余数 SM）
python3 sim_mps_calc.py partition --gpu h100-sxm --percentage 24 24 24 24 --include-remainder-client 1

# 静态 SM 分区超额拒绝演示（40/30/20/10 向上对齐后需 18 chunk > 16 chunk）
python3 sim_mps_calc.py partition --gpu h100-sxm --percentage 40 30 20 10

# 活跃线程比例软上限规划（uniform / overlap / weighted）
python3 sim_mps_calc.py active-pct --gpu h100-sxm --processes 4 --strategy overlap

# Roofline 与共享 HBM 争用解析吞吐模型（高 AI 算力并发 vs 低 AI HBM 争用）
python3 sim_mps_calc.py utilization --gpu h100-sxm --processes 4 --sm-frac 0.25 --ai 300
python3 sim_mps_calc.py utilization --gpu h100-sxm --processes 4 --sm-frac 0.25 --ai 20
```

### 单元测试

```bash
python3 test_sharing.py
```

## 期望输出示例

### `python3 sim_mig_plan.py avail`

```
A100-80GB / H100-80GB 支持的 MIG Profile（来源：NVIDIA MIG User Guide）
--------------------------------------------------------------------------------------------
1g.10gb     SM=1/7  Mem=1/8 (10GB)  L2=1/8  max=7  placements={0}:1,{1}:1,{2}:1,{3}:1,{4}:1,{5}:1,{6}:1
1g.10gb+me  SM=1/7  Mem=1/8 (10GB)  L2=1/8  max=1  placements={0}:1,{1}:1,{2}:1,{3}:1,{4}:1,{5}:1,{6}:1
1g.20gb     SM=1/7  Mem=2/8 (20GB)  L2=1/8  max=4  placements={0}:2,{2}:2,{4}:2,{6}:2
2g.20gb     SM=2/7  Mem=2/8 (20GB)  L2=2/8  max=3  placements={0}:2,{2}:2,{4}:2
3g.40gb     SM=3/7  Mem=4/8 (40GB)  L2=4/8  max=2  placements={0}:4,{4}:4
4g.40gb     SM=4/7  Mem=4/8 (40GB)  L2=4/8  max=1  placements={0}:4
7g.80gb     SM=7/7  Mem=8/8 (80GB)  L2=8/8  max=1  placements={0}:8
```

### `python3 sim_mps_calc.py partition --gpu h100-sxm --percentage 24 24 24 24 --include-remainder-client 1`

```
MPS 静态 SM 分区（H100 SXM，132 SM = 16 chunks × 8 SM + 余 4 SM）
   客户端      目标%     理想SM  chunk    余数SM     实得SM      实际%
------------------------------------------------------------
     1    24.0%     31.7      4       4       36    27.3%
     2    24.0%     31.7      4       0       32    24.2%
     3    24.0%     31.7      4       0       32    24.2%
     4    24.0%     31.7      4       0       32    24.2%
------------------------------------------------------------
合计：16/16 chunks，132/132 SM（未分配 0 SM）
```

### `python3 test_sharing.py`

```
运行 GPU-12 MIG 与 MPS 测试套件...

✓ test_mig_80gb_profiles
✓ test_mig_placement_two_3g_cannot_fit_1g
✓ test_mig_placement_max_instances_and_bounds
✓ test_mig_placement_order_and_fragmentation
✓ test_mps_chunk_architecture_fixed
✓ test_mps_static_partition_capacity_and_remainder
✓ test_mps_active_thread_percentage_strategies
✓ test_mps_roofline_contention_model

==================================================
全部 8 条测试通过 ✓
==================================================
```
