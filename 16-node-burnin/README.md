# GPU-16 · 单机验收与调优 · 配套代码

[![在 Colab 中打开](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zyaochen/zero-to-gpu/blob/main/colab/16-node-burnin.ipynb)　CPU 练习和单元测试可以直接在 Colab 里跑。

单机验收把 H100/A100/B200 八卡机器从清点、固件、静态体检、微基准、互联通信、长测六层漏斗拆开，每层落盘一份观测 JSON 后汇总给判定引擎，输出 `PASS`（退出码 `0`）、`FAIL`（退出码 `1`）或 `CONDITIONAL`（退出码 `2`）的整机结论。六条合格线用比例口径（九成、八成五、八成、零容忍）跨代稳定，从判定、分析到基线沉淀一体化。

## 文件清单

| 文件 | 环境 | 做什么 | 对应正文 |
|---|---|---|---|
| `sim_burnin.py` | 无 GPU，Python 3.9+ 标准库 | 读观测 JSON（compute/memory/links/pcie/xids/burnin），按六条合格线判决，输出 PASS/CONDITIONAL/FAIL | GPU-16 第 2、4、7、9 章 |
| `make_samples.py` | 无 GPU | 生成四份样例观测 JSON：健康机、单卡故障、链路+Xid、温度+短测 | 第 1 章 |
| `test_burnin.py` | 无 GPU | 10 组单元测试覆盖六条合格线边界、跨代比例口径、卡间极差、Xid 目录对齐、退出码与样例 | 全章 |
| `samples/` | 无 GPU | 四份演示用 JSON 文件 | 第 1 章 |

## 运行命令

### 生成样例
```bash
python3 make_samples.py
# 输出：samples/healthy_pass.json, fail_gpu5_slow.json, fail_link_xid.json, warn_temp_short_burn.json
```

### 判决单份观测
```bash
python3 sim_burnin.py report samples/healthy_pass.json         # exit 0 (PASS)
python3 sim_burnin.py report samples/fail_gpu5_slow.json       # exit 1 (FAIL)
python3 sim_burnin.py report samples/fail_link_xid.json        # exit 1 (FAIL)
python3 sim_burnin.py report samples/warn_temp_short_burn.json # exit 2 (CONDITIONAL)
```

### 运行全部测试
```bash
python3 test_burnin.py
# 或 pytest test_burnin.py
```

## 期望输出

### 健康机
```
$ python3 sim_burnin.py report samples/healthy_pass.json; echo "exit=$?"
机型 H100-SXM  结论 PASS  FAIL 0  WARN 0
  [PASS       ] BF16 TFLOPS 卡间极差     实测 1.1%                 要求 <= 5.0%
exit=0
```

### 单卡故障
```
$ python3 sim_burnin.py report samples/fail_gpu5_slow.json; echo "exit=$?"
机型 H100-SXM  结论 FAIL  FAIL 2  WARN 0
  [FAIL       ] GPU5 BF16 TFLOPS     实测 850.0                要求 >= 890
  [FAIL       ] BF16 TFLOPS 卡间极差     实测 7.7%                 要求 <= 5.0%
exit=1
```

### 互联+致命 Xid
```
$ python3 sim_burnin.py report samples/fail_link_xid.json; echo "exit=$?"
机型 H100-SXM  结论 FAIL  FAIL 3  WARN 0
  [PASS       ] BF16 TFLOPS 卡间极差     实测 1.1%                 要求 <= 5.0%
  [FAIL       ] GPU2 NVLink P2P 单向   实测 320.0 GB/s           要求 >= 360 GB/s
  [FAIL       ] all-reduce busbw（单向容纳线） 实测 300.0 GB/s           要求 >= 360 GB/s
  [FAIL       ] 致命 Xid               实测 [79]                 要求 0（处置: 79: RESTART_BM, CONTACT_SUPPORT (GPU fallen off PCIe bus)）
exit=1
```

### 温度余量区+短测（CONDITIONAL）
```
$ python3 sim_burnin.py report samples/warn_temp_short_burn.json; echo "exit=$?"
机型 H100-SXM  结论 CONDITIONAL  FAIL 0  WARN 2
  [PASS       ] BF16 TFLOPS 卡间极差     实测 1.1%                 要求 <= 5.0%
  [WARN       ] GPU0 结温              实测 80°C                 要求 < 78°C（余量区）
  [WARN       ] burn-in 时长           实测 12.0h                要求 >= 24h
exit=2
```

## 核心合格线（H100-SXM，均为仓库约定）

- **计算**：BF16 GEMM ≥ 890.1 TF（标称稠密峰值 989 TF 的 90%，跨代按 `specs.bf16_tflops × 0.90` 计算）+ 卡间极差 ≤ 5.0%
- **显存**：HBM 带宽 ≥ 2.85 TB/s（标称 3.35 TB/s 的 85%）+ 容量 ≥ 78.4 GB（98%）+ ECC 双位零容忍 + 结温 < 83°C（WARN 78–83°C）
- **互联**：NVLink P2P 单向（`nvbandwidth`）PASS ≥ 360 GB/s（0.80 × 450）/ WARN 337.5–360 / FAIL < 337.5；all-reduce busbw PASS ≥ 360 GB/s / WARN 315–360（0.70–0.80 × 450）/ FAIL < 315（NVLS 可推高作为上界）
- **PCIe**：Gen5 x16 无降速降宽 + 带宽 ≥ 50.4 GB/s（80% × 63.0 GB/s 编码后单向理论值）
- **错误（对齐 NVIDIA Xid 目录与 `09-driver/sim_xid.py`）**：
  - 致命 Xid（`48 / 64 / 74 / 79 / 95`，硬件/ECC/NVLink/PCIe 致命故障，对应 `WORKFLOW_XID_48` / `WORKFLOW_NVLINK_ERR` / `CONTACT_SUPPORT` / `RESET_GPU`）零容忍 → **FAIL**
  - 告警 Xid（`13 / 31 / 43 / 45 / 63 / 92 / 94 / 119 / 120`，应用级、已隔离/重映射及 GSP `RESET_GPU + INVESTIGATE_SW` 软件排查类）→ **WARN**（不直接判 RMA，先按目录重置并复测）
- **burn-in**：≥ 24 小时（不足给 WARN）+ 掉卡 / ECC 双位 / 降频 / NCCL 失败四个计数全零

## 整机聚合与退出码规则

- 任一 FAIL → 整机 `FAIL`（拒收，退出码 `1`）
- 无 FAIL 但有 WARN → `CONDITIONAL`（附条件/待复核，退出码 `2`）
- 全 PASS → `PASS`（放行，退出码 `0`）

## 与系列其他文档的分工

单机到此交付完毕。从 GPU-17 开始进入集群层：GPU-17 讲跨机 RDMA 网络，GPU-18 讲 NCCL 把带宽用满，GPU-19 讲 Kubernetes 调度把任务送对位置，故障与老化的长周期监控见 GPU-20 可靠性与可观测。
