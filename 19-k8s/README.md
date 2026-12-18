# GPU-19: Kubernetes 上的 GPU 调度

[![在 Colab 中打开](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zyaochen/zero-to-gpu/blob/main/colab/19-k8s.ipynb)　CPU 练习和单元测试可以直接在 Colab 里跑。

## 说明

GPU-19 章节配套代码：Kubernetes GPU 集群的多节点装箱/分散调度、机内拓扑（NVSwitch 全互联 vs 双路 PCIe 树）、Gang 调度防死锁模拟，以及真实集群只读检查脚本。

## 文件清单

| 文件 | 环境 | 功能 | 文档章节 |
|---|---|---|---|
| `sim_sched.py` | Python 3.9+（纯标准库） | 多节点 8 卡集群调度模拟：对比 `bin-pack`（MostAllocated）与 `spread`（LeastAllocated）的真实时间积分碎片率，以及 `nvswitch` 与 `pcie-tree` 拓扑下的局部性 | 第 4、6 章 |
| `sim_gang.py` | Python 3.9+（纯标准库） | 多节点分布式作业模拟：对比 `gang`（all-or-nothing）与朴素逐 Pod FIFO（`sequential`）的部分占卡死锁 | 第 5 章 |
| `test_sched.py` | Python 3.9+（纯标准库） | 8 组单元测试（支持 `python3` 与 `pytest`） | 全章 |
| `inspect_k8s_gpu.sh` | bash + kubectl | 查看节点 `nvidia.com/gpu` capacity/allocatable、真实 GPU Operator/NFD 标签与拓扑标签、GPU Pod 列表 | 第 2–4、8 章 |

## 运行方式

### 1. 多节点装箱 vs 分散与碎片模拟（`sim_sched.py`）

```bash
# 4 × 8 卡 NVSwitch 集群：bin-pack (MostAllocated) vs spread (LeastAllocated)
python3 sim_sched.py --strategy bin-pack --num-jobs 120 --seed 42
python3 sim_sched.py --strategy spread --num-jobs 120 --seed 42

# 双路 PCIe 树机型（无 NVSwitch）：first-fit vs topology-aware
python3 sim_sched.py --strategy first-fit --topology pcie-tree --num-nodes 1 --num-jobs 120 --seed 42
python3 sim_sched.py --strategy topology-aware --topology pcie-tree --num-nodes 1 --num-jobs 120 --seed 42
```

### 2. Gang 调度 vs 朴素逐 Pod FIFO 死锁模拟（`sim_gang.py`）

```bash
# Gang 模式（all-or-nothing，零死锁）
python3 sim_gang.py --mode gang --num-jobs 50 --pods-per-job 2 --gpus-per-pod 4 --seed 42

# 朴素逐 Pod FIFO 模式（部分就位占卡不释放，触发死锁）
python3 sim_gang.py --mode sequential --num-jobs 50 --pods-per-job 2 --gpus-per-pod 4 --seed 42
```

### 3. 单元测试

```bash
python3 test_sched.py
# 或 pytest test_sched.py
```

### 4. 集群检查（需要配置好 `kubectl` 的 Kubernetes 集群）

```bash
./inspect_k8s_gpu.sh <node-name>
```

检查的真实 Kubernetes / NVIDIA GPU Operator / NFD 字段与标签包括：
- 节点资源：`status.capacity["nvidia.com/gpu"]` 与 `status.allocatable["nvidia.com/gpu"]`
- GPU Feature Discovery / NFD 标签：`nvidia.com/gpu.product`、`nvidia.com/gpu.count`、`nvidia.com/gpu.memory`、`nvidia.com/gpu.family`
- Kubernetes 拓扑标签：`topology.kubernetes.io/zone`、`topology.kubernetes.io/region`

## 期望输出

### `sim_sched.py`：4 × 8 卡 NVSwitch 集群（`bin-pack` vs `spread`）

```
======================================================================
Scheduling Simulation: bin-pack (nodes=4×8 GPUs, topo=nvswitch, queue=best-effort-fifo)
======================================================================
Completed jobs:                120
Cluster utilization:           88.08%
Fragmentation rate (of idle):  29.39%
Fragmented GPU-seconds:        241.46
Jobs blocked by fragmentation: 32
Avg queue time (seconds):      14.55
Total idle GPU-seconds:        821.58 (0.23 GPU-hours)
Intra-node local placements:   100.00% (multi-GPU: 100.00%)
======================================================================

======================================================================
Scheduling Simulation: spread (nodes=4×8 GPUs, topo=nvswitch, queue=best-effort-fifo)
======================================================================
Completed jobs:                120
Cluster utilization:           79.49%
Fragmentation rate (of idle):  65.92%
Fragmented GPU-seconds:        1032.08
Jobs blocked by fragmentation: 32
Avg queue time (seconds):      20.89
Total idle GPU-seconds:        1565.54 (0.43 GPU-hours)
Intra-node local placements:   100.00% (multi-GPU: 100.00%)
======================================================================
```

- 在 DGX H100 的 **NVSwitch 全互联**（`--topology nvswitch`）节点上，任意两卡 1 跳相连，机内局部性恒为 100%；决定排队与碎片的是跨节点装箱策略：`spread` 把小作业撒到 4 台机器上，导致 8 卡作业在集群空余 ≥8 卡时仍排不上，碎片占比从 `29.39%` 升至 `65.92%`（碎片卡秒从 `241.46` 升至 `1032.08`）。
- 在无 NVSwitch 的**双路 PCIe 树**（`--topology pcie-tree`）节点上，`first-fit` 的多卡局部性为 `33.33%`，`topology-aware` 优先把 2 卡放同一 PCIe Switch、4 卡放同一 NUMA 节点，多卡局部性提升至 `74.67%`。

### `sim_gang.py`：2 × 8 卡集群（`gang` vs `sequential`）

```
======================================================================
Gang Scheduling Simulation: GANG (2 nodes × 8 GPUs = 16 GPUs)
======================================================================
Jobs (pods=2, gpus/pod=4):
  Completed:              50
  Deadlocked:             0
  Deadlock rate:          0.00%
  Avg queue time (sec):   99.54
======================================================================

======================================================================
Gang Scheduling Simulation: SEQUENTIAL (2 nodes × 8 GPUs = 16 GPUs)
======================================================================
Jobs (pods=2, gpus/pod=4):
  Completed:              2
  Deadlocked:             48
  Deadlock rate:          96.00%
  GPUs held at deadlock:  16 / 16 (4 partial jobs)
  Avg queue time (sec):   1.21
======================================================================
```

- `sequential` 模式下，4 个等待中的分布式作业各抢到 1 个 4 卡 Pod（合计占满 16/16 张卡）并互相等待第 2 个 Pod，且无运行中作业能释放资源，触发永久部分占卡死锁。
- `gang` 模式下，仅当整个 PodGroup 可同时放满才原子绑定，50 个作业全部完成、零死锁。

### `test_sched.py`

```
8/8 tests passed
```

## 参考文献

- NVIDIA DGX H100 User Guide: https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html
- Kubernetes Resource Bin Packing: https://kubernetes.io/docs/concepts/scheduling-eviction/resource-bin-packing/
- Kubernetes Gang Scheduling: https://kubernetes.io/docs/concepts/scheduling-eviction/gang-scheduling/
- Kueue (ClusterQueue & waitForPodsReady): https://kueue.sigs.k8s.io/docs/
- Volcano PodGroup: https://volcano.sh/en/docs/podgroup/
- NVIDIA GPU Operator & k8s-device-plugin: https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/overview.html
- Jeon et al., Philly Cluster Analysis (USENIX ATC 2019): https://www.usenix.org/system/files/atc19-jeon.pdf
