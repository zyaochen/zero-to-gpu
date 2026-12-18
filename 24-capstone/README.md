# 24-capstone

[![在 Colab 中打开](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zyaochen/zero-to-gpu/blob/main/colab/24-capstone.ipynb)　CPU 练习和单元测试可以直接在 Colab 里跑。

GPU-24 综合：从选卡到上线的训推方案计算器（基于 `common/specs.py`、Daly 2006 可靠性模型、五项时间账本与 Roofline 推理方程）。

## 文件说明

| 文件 | 环境 | 功能 | 对应章节 |
|---|---|---|---|
| `sim_plan_train.py` | CPU (Python 3.9+) | 训练计划：给定模型参数、总 token 数、GPU 型号与卡数，按 Daly 最优检查点与泊松更新奖励模型估算工期、五项时间账本与每百万 token 成本 | 第 2–3 章 |
| `sim_plan_infer.py` | CPU (Python 3.9+) | 推理计划：基于 `common/specs.py` 与 Roofline 模型，算 KV 显存上限、TPOT/TTFT、PD 实例卡数与单位成本，并与实测对比校准 | 第 6–8 章 |
| `sim_calibrate.py` | CPU (Python 3.9+) | 校准工具：按 BF16/FP8 显式精度口径对比估算值与公开数据（Llama 3.1 405B、DeepSeek-V3） | 第 4 章 |
| `test_capstone.py` | CPU (Python 3.9+) | 单元测试：校验小数参数解析、Daly 动态开销、无失真五项账本、Roofline 推理与双口径公开校准 | 全部 |

## 运行命令

### 训练计划
```bash
# 基础用法：70B 模型，1T token，512 张 H100，默认 MFU 43% 与 Daly 最优检查点
python3 sim_plan_train.py plan --model 70b --tokens 1t --gpu h100-sxm --num-gpu 512

# 可加时间预算拆解（100% 理想计算 + MFU 缺口 + 检查点 + 重算 + 恢复）
python3 sim_plan_train.py deficit --model 70b --tokens 1t --gpu h100-sxm --num-gpu 512

# 五项时间账本（T = T_compute + W_mem + W_host + W_comm + W_idle）
python3 sim_plan_train.py ledger --model 70b --tokens 1t --gpu h100-sxm --num-gpu 512

# 自定义参数：对标 Llama 3.1 405B（15.6T token，16,384 H100，41% MFU，10s 异步写盘）
python3 sim_plan_train.py plan --model 405b --tokens 15.6t --gpu h100-sxm --num-gpu 16384 \
  --mfu 0.41 --ckpt-write-sec 10 --recovery-sec 300 --cost-per-hour 2.0
```

### 推理计划
```bash
# 基础用法：70B 模型，100 QPS，4096 token 平均长度（TP=8 自动选配）
python3 sim_plan_infer.py plan --model 70b --qps 100 --length 4096 --gpu h100-sxm

# 校准实际观测值（计算 Roofline 误差及反推算力/HBM 有效利用率）
python3 sim_plan_infer.py calibrate --model 70b --qps 100 --length 4096 --gpu h100-sxm \
  --actual-cards 64 --actual-ttft-ms 210 --actual-tpot-ms 25
```

### 校准与验证
```bash
# 列出所有公开训练基准（含 BF16 与原生 FP8 双口径反推 MFU）
python3 sim_calibrate.py list

# 验证 Llama 3.1 405B 与 DeepSeek-V3 估算
python3 sim_calibrate.py verify llama3-405b --mfu 0.41 --checkpoint-oh 0.05 --fault-factor 1.08
python3 sim_calibrate.py verify deepseek-v3 --mfu 0.20 --precision fp8
```

### 测试
```bash
python3 test_capstone.py
```

## 期望输出

### `sim_plan_train.py plan` 输出示例
```
Training Plan
================================================================================
Model                              70b (70.0B params)
Tokens                              1t (1.00T tokens)
GPU                           H100 SXM (BF16 dense peak 989 TFLOPS)
Count                              512 cards (job MTBF 98.98 h)
Peak throughput                 506.37 PF/s (all GPUs)
MFU target                        43.0%
Effective FP/s                  217.74 PF/s

Total FLOPs                  420000.00 EF
Training time                    22.33 days (steady compute @ MFU)
Ckpt interval                     1.28 hours (write block 30 s, 419 dumps)
Ckpt write OH                    0.145 days (0.65%)
Fault rework                     0.147 days (5.5 expected failures)
Fault recovery                   0.019 days (300 s/restart)
Total wall time                  22.64 days (ETTR 98.6%)

Card-hours                     278,160 GPU-hours
Total cost        $            556,321 (@ $2.00/GPU-h)
Cost/M tokens     $               0.56
Deficit vs 100%                 135.8%
```

### `sim_plan_infer.py plan` 输出摘要
```
KV cache / token                   0.3277 MB (327,680 B)
HBM batch cap / inst                  355 req (requested 128, effective 128)
Est TTFT vs SLO                  137.1 ms (SLO 500 ms, OK)
Est TPOT vs SLO                  14.26 ms (SLO 45.0 ms, OK)
Prefill capacity/inst                7.30 req/s -> 14 inst (112 GPUs)
Decode capacity/inst               8973.7 tok/s -> 12 inst (96 GPUs)
Total cards needed                    208 GPUs (26 × TP=8 PD instances)
Decode unit cost/M tok $            0.495 (at 100% decode inst util, @ $2.00/GPU-h)
Fleet cost/M out tok   $            1.128 (incl. prefill + decode GPUs)
```

### `sim_calibrate.py verify llama3-405b` 输出摘要
```
Verification: Llama 3.1 405B (llama3-405b)
================================================================================
Source: HF Llama-3.1-405B card (30.84M H100-h) & arXiv 2407.21783 (16,384 H100)

Model & Hardware
  Active params             405B
  Total tokens              15.60T
  GPU / Precision           H100 SXM / BF16 (dense peak 989 TFLOPS)
  Cluster GPUs              16,384

Time Accounting
  Reported equiv. days      78.43 days (from 30.840M GPU-h)
  Estimated (MFU=41.0%)    74.89 days (-4.5%)
  Error                     -3.54 days
```

## 依赖

- Python 3.9+（仅标准库）
- `common/specs.py`（共用 GPU 规格表）

## 文献

1. Llama 3 技术报告（2024-07，arXiv:2407.21783）与 Hugging Face Llama-3.1-405B 模型卡：16,384 H100、30.84M GPU-h、Table 4 MFU 38%–43%
2. DeepSeek-V3 技术报告（2024-12，arXiv:2412.19437 Table 1）：2,048 H800、2.664M 预训练卡时、FP8 训练与 $2/GPU-h 成本基准
3. Daly (2006), FGCS 22(3):303-312：最优检查点间隔公式
4. DistServe（OSDI 2024，arXiv:2401.09670）、Sarathi-Serve（OSDI 2024，arXiv:2403.02310）、Orca（OSDI 2022）：推理 PD 分离与连续批处理
