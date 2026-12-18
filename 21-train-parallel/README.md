# 21-train-parallel

[![在 Colab 中打开](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zyaochen/zero-to-gpu/blob/main/colab/21-train-parallel.ipynb)　CPU 练习和单元测试可以直接在 Colab 里跑。

GPU-21 训练并行：TP、PP、DP、ZeRO 与 FP8 的显存账、通信账和气泡。本章回答：给定集群和模型，如何选择并行方案；不同并行的显存和通信特性如何。

| 文件 | 环境 | 做什么 | 对应文档章节 |
|---|---|---|---|
| `sim_memory.py` | CPU (Python 3.9+) | 混合精度 Adam 16 字节/参数模型状态、Megatron 激活公式 `sbh(34 + 5as/h)`、统一 TP/DP AllReduce 通信量 | 第 2、3、4、5 章 |
| `sim_parallel.py` | CPU (Python 3.9+) | 枚举 TP/PP/DP/ZeRO 组合，计入激活显存做可行性过滤，估算每步计算（BF16/FP8）、通信、气泡与 MFU | 第 5、6、8、9 章 |
| `test_parallel.py` | CPU (Python 3.9+) | 严格校验 ZeRO 论文 7.5B/64卡数字、Megatron 激活公式、1F1B 气泡、统一 TP/DP 通信与激活可行性过滤 | 全章 |

## 运行

```bash
cd zero-to-gpu/21-train-parallel

# 测试
python3 test_parallel.py

# 模型显存（8B 模型、H100、序列 8192：模型状态 128 GB + 不重算激活 380.1 GB / 选择性重算 36.5 GB）
python3 sim_memory.py model --params 8 --hidden 4096 --layers 32 --seq 8192 --gpu h100-sxm

# 并行方案比较（DP 128 GB vs ZeRO-3 2.0 GB）
python3 sim_memory.py parallel --params 8 --ngpus 64 --strategy dp --gpu h100-sxm
python3 sim_memory.py parallel --params 8 --ngpus 64 --strategy zero3 --gpu h100-sxm

# 统一口径 TP / DP AllReduce 通信量
python3 sim_memory.py comm --params 8 --ngpus 64 --layers 32 --hidden 4096 --gbs-tokens 8192 --tp 8 --pp 2 --dp 4

# 单个并行方案分析（TP=8, PP=2, DP=4，含激活显存）
python3 sim_parallel.py scheme --params 8 --seq 8192 --layers 32 --hidden 4096 --ngpus 64 --tp 8 --pp 2 --gpu h100-sxm

# 搜索可行并行方案（64 卡，选择性重算 vs 不重算自动剔除 OOM 组合）
python3 sim_parallel.py search --params 8 --seq 8192 --layers 32 --hidden 4096 --ngpus 64 --tp-max 8 --pp-max 4 --gpu h100-sxm
python3 sim_parallel.py search --params 8 --seq 8192 --layers 32 --hidden 4096 --ngpus 64 --tp-max 8 --pp-max 4 --recompute none --gpu h100-sxm
```

## 期望输出

### `test_parallel.py`

```
✓ ZeRO 论文 7.5B/64卡 16B 口径
✓ Megatron 激活显存公式
✓ 1F1B 气泡公式与阈值
✓ 统一 TP/DP AllReduce 通信
✓ MFU 单调性与 FP8 加速
...
✓ 方案搜索含激活显存可行性

6/6 通过
```

### `sim_memory.py model`（8B, h=4096, L=32, s=8192）

```
参数 (BF16/FP16, 2B)         16.00    20.0%
梯度 (BF16/FP16, 2B)         16.00    20.0%
优化器状态 (FP32, 12B)          96.00   120.0%
模型状态合计 (16B/参数)           128.00   160.0%
-----------------------------------------
激活（不重算）                   380.10   475.1%
激活（选择性重算+SP）               36.51    45.6%
激活（全量重算+SP）                 2.15     2.7%
```

### `sim_parallel.py search --recompute none`（8B, s=8192, 64×H100）

```
 TP  PP  DP     MFU      状态+激活      激活       策略        计算      暴露通信     气泡%
----------------------------------------------------------------------------------
  8   1   8   51.7%     63.5GB   47.5G      纯DP  3791.7ms  2073.9ms    0.0%
  8   2   4   49.9%     55.5GB   47.5G      纯DP  3791.7ms  2053.9ms    6.2%
  8   4   2   49.0%     51.5GB   47.5G      纯DP  3791.7ms  2043.9ms    9.4%

共 3 个可行方案（枚举 12 个，剔除 9 个显存不足；显示前 3 个）。
```

## 依赖

- Python 3.9+（仅标准库）
- `common/specs.py`（共用 GPU 规格表）
