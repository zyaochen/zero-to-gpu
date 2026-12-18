# GPU-10 显存管理 — PyTorch 缓存分配器与 OOM

[![在 Colab 中打开](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zyaochen/zero-to-gpu/blob/main/colab/10-memory-mgmt.ipynb)　CPU 练习和单元测试可以直接在 Colab 里跑。

PyTorch CUDA 缓存分配器工作机制模拟（CPU 端），以及按 ZeRO / Korthikanti 论文口径的训练显存预算与 OOM 重试链分析。

## 文件清单

| 文件 | 环境 | 功能 | 对应文档 |
|------|------|------|---------|
| `sim_alloc.py` | Python 3.9+ 标准库 | 模拟 512B 对齐、`< 1 MiB` / `>= 1 MiB` 两池分界、2M/20M/2M 倍数段申请、切分合并与 `inactive_split` | GPU-10 第 2-4 章 |
| `sim_oom_retry.py` | Python 3.9+ 标准库 | 16P 模型状态 + `sbh(34 + 5as/h)` 激活预算（支持 ZeRO 与重算）、OOM 同步回收重试链、OOM 报错解析 | GPU-10 第 3、7-8 章 |
| `test_memory_mgmt.py` | Python 3.9+ 标准库 | 13 项单元测试：严格池边界、ZeRO/Korthikanti 复现、OOM 重试与碎片分支 | 全章 |

## 运行命令与期望输出

### 1. 单条分配请求（边界：正好 1 MiB 进 large 池）

```bash
python3 sim_alloc.py allocate --request-bytes 1
python3 sim_alloc.py allocate --request-bytes 1048576
```

1 MiB（1,048,576 字节）输出：
```
请求                 1,048,576 字节
对齐后                1,048,576 字节（对齐到 512 B）
选择池          large 池（< 1,048,576 B 进 small，>= 1 MiB 进 large）
段大小               20,971,520 字节
分配ID         1
位置           seg1

已分配                1,048,576 字节
已保留               20,971,520 字节
段内空闲              19,922,944 字节
利用率                    5.00%
```

### 2. 分配与释放序列

```bash
python3 sim_alloc.py sequence --pattern "512K,1M,2M,1M"
```

输出：512K 进 `small` 池（2 MiB 段），1M/2M/1M 进 `large` 池（共用 20 MiB 段），顺序释放后 `allocated` 归零而 `reserved` 保持 22 MiB（缓存不主动归还 CUDA）。

### 3. 训练显存预算：7B 模型（混合精度 AdamW + Korthikanti 激活）

```bash
python3 sim_oom_retry.py membudget --params-billion 7 --layers 32 --seq 2048 --dmodel 4096
```

输出：
```
训练显存预算（bf16 + adamw，DP=1，ZeRO-0，TP=1，重算=none）
分项                              每卡显存       占比
------------------------------------------------
参数                          14.00 GB     9.8%
梯度                          14.00 GB     9.8%
优化器状态                       84.00 GB    58.9%
  └─ 模型状态小计                112.00 GB    78.5%
激活（16-bit）                  30.60 GB    21.5%
------------------------------------------------
每卡总计                       142.60 GB   100.0%

模型规格：7.0B 参数，32 层，s=2048，b=1，h=4096，a=32
对照 H100 SXM（80 GB HBM）：超出单卡容量（需 ZeRO/FSDP、张量并行或激活重算）
```

### 4. 启用选择性重算 / 全量重算 / ZeRO 切分

```bash
# 选择性重算（重算注意力 5as/h 项，激活 30.60 GB -> 9.13 GB，省 70.2%）
python3 sim_oom_retry.py membudget --params-billion 7 --layers 32 --seq 2048 --dmodel 4096 --recompute selective

# 全量重算（2sbhL，激活降至 0.54 GB）
python3 sim_oom_retry.py membudget --params-billion 7 --layers 32 --seq 2048 --dmodel 4096 --recompute full

# ZeRO-3 64 路数据并行（复现 ZeRO 论文 7.5B 表）
python3 sim_oom_retry.py membudget --params-billion 7.5 --dp 64 --zero-stage 3 --recompute selective
```

### 5. OOM 重试流程与 OOM 报错解析

```bash
# 同步回收可归还缓存后重试成功（1 次重试）
python3 sim_oom_retry.py retry --capacity-gb 80 --allocated-gb 60 --total-reserved-gb 76 --inactive-split-gb 4 --max-free-block-gb 3 --request-gb 12

# 解析 PyTorch OOM 报错字符串
python3 sim_oom_retry.py oom-pattern
```

### 6. 碎片压力测试与两池统计

```bash
python3 sim_alloc.py fragstress --iterations 100 --seed 42
python3 sim_alloc.py poolstats
python3 sim_oom_retry.py budget-sweep --gpu h100-sxm
```

### 7. 单元测试

```bash
python3 test_memory_mgmt.py
```

输出：
```
运行 GPU-10 显存管理测试套件...

✓ test_round_up
✓ test_pool_selection_strict_boundary
✓ test_segment_sizing_rules
✓ test_single_byte_allocation
✓ test_allocation_splitting_and_reuse
✓ test_coalescing_and_inactive_split
✓ test_zero_model_states_16p
✓ test_korthikanti_activations
✓ test_7b_single_gpu_exceeds_80gb
✓ test_oom_retry_direct_retry_and_inactive_split
✓ test_oom_retry_monotonicity
✓ test_oom_message_parser
✓ test_model_params_helper

==================================================
全部 13 条测试通过 ✓
==================================================
```

## 核心常量与公式

- **BLOCK_LO = 512 B**：请求对齐单位
- **SMALL_POOL_THRESHOLD = 1 MiB**：严格 `< 1 MiB` 进 `small` 池（2 MiB 段），`>= 1 MiB` 进 `large` 池（1..10 MiB 申请 20 MiB 段，`> 10 MiB` 向上取整至 2 MiB 倍数）
- **混合精度 AdamW 模型状态**：`2P（参数）+ 2P（梯度）+ 12P（fp32 master + m + v）= 16P`（7B = 112 GB）
- **Transformer 每层激活（16-bit）**：无重算 `sbh(34 + 5as/h)`，选择性重算 `34sbh`，全量重算 `2sbh`

## 参考文献

1. [PyTorch CUDA semantics](https://docs.pytorch.org/docs/main/notes/cuda.html)
2. [DeVito. A guide to PyTorch's CUDA Caching Allocator (2022)](https://zdevito.github.io/2022/08/04/cuda-caching-allocator.html)
3. [Rajbhandari et al. ZeRO (SC 2020)](https://arxiv.org/pdf/1910.02054)
4. [Korthikanti et al. Reducing Activation Recomputation in Large Transformer Models (2022)](https://arxiv.org/pdf/2205.05198)
