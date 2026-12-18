# 22-moe-ep

[![在 Colab 中打开](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zyaochen/zero-to-gpu/blob/main/colab/22-moe-ep.ipynb)　CPU 练习和单元测试可以直接在 Colab 里跑。

GPU-22 MoE 与专家并行（Expert Parallelism）的配套练习。

## 文件清单

| 文件 | 用途 | 运行环境 | 对应章节 |
|------|------|---------|---------|
| `sim_a2a.py` | All-to-All 单卡出口字节（MiB / MB）、IB/NVLink 延迟、节点受限去重与专家 FFN 计算通信比 | CPU（Python 3.9+） | 第 2–5 章 |
| `sim_imbalance.py` | 参数化偏斜（Zipf α / max-to-mean）、MaxVio 效率上限、DeepSeek-V3 偏置迭代、EPLB 热专家复制与 Switch 容量因子 | CPU（Python 3.9+） | 第 6–8 章 |
| `test_a2a.py` | `sim_a2a.py` 单测（核对 DeepSeek-V3 671B/37B、256+1 专家、top-8 规格与单卡出口模型） | CPU（Python 3.9+） | 验证通信公式 |
| `test_imbalance.py` | `sim_imbalance.py` 单测（核对 top-k 守恒、MaxVio、偏置收敛与 EPLB 复制） | CPU（Python 3.9+） | 验证负载均衡模型 |

## 使用方式

### All-to-All 通信

```bash
# DeepSeek-V3 形状（hidden=7168, top-8, 4096 tokens, EP=64 跨 8 节点）
python3 sim_a2a.py dispatch --hidden 7168 --top-k 8 --batch 4096 --ep-rank 64

# 真实专家 FFN FLOPs 与单卡通信占比扫描
python3 sim_a2a.py overhead --hidden 7168 --ffn-dim 2048 --top-k 8 --ep-rank 64 --batch-min 64 --batch-max 4096

# DeepSeek-V3 节点受限去重路由（M=4, FP8 dispatch / BF16 combine）
python3 sim_a2a.py noderoute --hidden 7168 --top-k 8 --batch 4096 --gpus-per-node 8 --num-nodes 8 --max-nodes-per-token 4

# 延迟与专家计算理想重叠下限 max(T_comp, T_comm)
python3 sim_a2a.py latency --hidden 7168 --ffn-dim 2048 --top-k 8 --batch 4096 --ep-rank 64 --dtype fp8 --overlap
```

### 专家负载不均与均衡

```bash
# 参数化 Zipf 偏斜（top-k 互异专家采样 + MaxVio + 效率上限）
python3 sim_imbalance.py zipf --num-experts 64 --num-tokens 2048 --alpha 0.8 --top-k 2

# 真实均衡策略对比（无辅助损失偏置迭代 / EPLB 热专家复制 / Switch 容量因子）
python3 sim_imbalance.py rebalance --num-experts 64 --num-tokens 1024 --alpha 0.8 --top-k 2

# 指定 max-to-mean 偏斜比统计（1.72 对应 MaxVio=0.72, 效率上限 ~58.1%）
python3 sim_imbalance.py imbalance --distribution skew --max-to-mean 1.72 --num-experts 64 --num-tokens 2048
```

## 期望输出

### `sim_a2a.py dispatch`（DeepSeek-V3 形状，EP=64）

```
dispatch 集群总字节           448.12 MiB (469.89 MB)
combine 集群总字节            448.12 MiB (469.89 MB)
dispatch 单卡出口            6.893 MiB (7.227 MB)
combine 单卡出口             6.893 MiB (7.227 MB)
--------------------------------------------------------
多节点 IB 延迟                256.97 us (单卡 50 GB/s)
多节点 NVLink4 延迟           3.57 us (单卡 450 GB/s)
总延迟（流水并行）                256.97 us
```

### `sim_a2a.py noderoute`（DeepSeek-V3，M=4 去重）

```
无去重单卡 IB 出口                      9.19 MiB (9.64 MB)
去重后单卡 IB 出口                      4.60 MiB (4.82 MB, 省 50.0%)
去重后单卡 NVLink 转发                  10.34 MiB (10.84 MB)
--------------------------------------------------------
无去重总延迟                           192.75 us (IB 192.75 us)
节点受限去重总延迟                        96.37 us (IB 96.37 us, NVLink 24.09 us)
```

### `sim_imbalance.py rebalance`

```
策略                               max/mean     MaxVio       效率上限 说明
------------------------------------------------------------------------------------
无均衡（初始路由）                          18.562     17.562       5.4% 基线
无辅助损失偏置(60步,γ=0.05)                 1.156      0.156      86.5% 不丢 token
EPLB 冗余专家(+8副本)                     4.219      3.219      23.7% 推理复制热专家
Switch 容量因子(CF=1.25)                3.386      2.386      29.5% 丢弃 63.1% token
```

## 单测

```bash
python3 test_a2a.py
python3 test_imbalance.py
```

两个测试都通过后均显示 `✓✓✓ 所有 ... 测试通过 ✓✓✓`。

## 依赖

- Python 3.9+（仅标准库）
- `common/specs.py`（共用 GPU 规格表）
