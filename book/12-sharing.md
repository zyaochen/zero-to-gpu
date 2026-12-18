# GPU-12｜系统｜MIG、MPS 与容器

> 🎯 **这篇文档解决什么问题**：小模型推理、开发调试、强扩展下的小进程，单独占一张卡时大部分 SM 在空等。让多个任务共用一张卡有三种办法：Kubernetes 的时间片、MPS 和 MIG，它们的隔离程度差别很大，选错了要么利用率上不去，要么一个任务出错拖垮一张卡。本篇按 NVIDIA 的 MIG 用户指南、MPS 文档和 GPU Operator 文档，讲清 MIG 怎样在硬件上切卡、profile 和放置怎样限制布局、MPS 怎样让进程并发并划分资源、容器和 Kubernetes 里共享的边界，以及按隔离要求选型的顺序。

**使用方式**：第 1 章判断一张卡为什么吃不满。第 2 到 4 章讲 MIG：切片、profile 与放置、开启与枚举。第 5、6 章讲 MPS：结构与错误范围、资源划分。第 7 章讲容器和 Kubernetes，第 8 章选型，第 9 章给上线前清单、代码练习和自测。

**代码**：配套目录 [`../12-sharing/`](../12-sharing/) 包含 [`sim_mig_plan.py`](../12-sharing/sim_mig_plan.py)（A100-80GB / H100-80GB 官方 MIG profile 表、`{start}:span` 硬件放置与碎片模拟）、[`sim_mps_calc.py`](../12-sharing/sim_mps_calc.py)（架构固定 chunk 静态 SM 分区、活跃线程比例规划与基于 Roofline 的共享 HBM 争用吞吐模型）和 [`test_sharing.py`](../12-sharing/test_sharing.py)（8 条单元测试），纯 Python 标准库可跑。

**主线位置**：GPU-00（[GPU-00｜索引｜从 0 开始 GPU 优化：路线、章节与练习](./README.md)）建立了时间账 $`T = T_{\text{compute}} + W_{\text{mem}} + W_{\text{host}} + W_{\text{comm}} + W_{\text{idle}}`$。GPU-11（[GPU-11｜系统｜PCIe、NUMA 与 GPUDirect](./11-pcie-gdr.md)）处理了主机和 GPU 之间的数据搬运。本篇处理 $`W_{\text{idle}}`$ 里最常见的一类：任务太小，单独占卡时 SM 在空等。卡内的共享解决之后，下一个问题是同一台机器上的多张卡怎样高速互连，交给 GPU-13（[GPU-13｜单机｜NVLink 与 NVSwitch](./13-nvlink.md)）。

## 导读 · 先给结论

- **多个进程直接共卡只是轮流用**。不同 CUDA 上下文的工作不能同时在计算引擎上执行，所以小进程直接共卡依然吃不满（第 1 章）[[1]](https://docs.nvidia.com/deploy/mps/architecture.html)。
- **MIG 是硬件切片**。显存 slice 约 1/8、SM slice 约 1/7，一张卡最多七个 GPU 实例，从 crossbar 端口到显存控制器都独占（第 2 章）[[2]](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/concepts.html)[[3]](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/introduction.html)。
- **能切成什么样由 profile 和放置决定**。H100 80GB 是 `1g.10gb` 到 `7g.80gb`，名字随型号变；profile 只能从固定位置开始，零散增删会产生碎片（第 3 章）[[4]](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/supported-mig-profiles.html)[[5]](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/getting-started-with-mig.html)。
- **Hopper 起开 MIG 不用重置，但重启后会关**。R570 起一个进程可跨多个 GI，每个 GI 只看到一个 CI（第 4 章）[[5]](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/getting-started-with-mig.html)[[6]](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/mig-device-names.html)。
- **MPS 让进程并发，但错误不隔离**。一个客户端的致命错误会通知同组 GPU 上的所有客户端；客户端上限两份文档分别写 60 和 48（第 5 章）[[7]](https://docs.nvidia.com/deploy/mps/when-to-use-mps.html)[[2]](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/concepts.html)。
- **MPS 的静态分区按 chunk 分**。Hopper 起每个 chunk 8 个 SM，H100 SXM5 可分 16 个 chunk、余 4 个 SM；显存另设上限（第 6 章）[[7]](https://docs.nvidia.com/deploy/mps/when-to-use-mps.html)[[8]](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)。
- **时间片副本之间不隔离显存和故障**。选型先看隔离要求，再看规格，再看并发（第 7、8 章）[[9]](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-sharing.html)。

![一张卡吃不满：先找空闲来源，再按隔离要求选共享方式](assets/12-sharing/fig-01.svg)

**与系列其他文档的分工**：GPU-09（[GPU-09｜系统｜驱动、CUDA 兼容与 Xid](./09-driver.md)）讲驱动、容器里的版本栈和 Xid，MIG 实例里的 Xid 照那里的流程处理。GPU-10（[GPU-10｜系统｜显存管理](./10-memory-mgmt.md)）讲进程内的显存分配，本篇讲进程之间怎样分一张卡。GPU-16（[GPU-16｜单机｜单机验收与调优](./16-node-burnin.md)）讲单机验收。GPU-19（[GPU-19｜集群｜Kubernetes 上的 GPU：设备插件与拓扑感知调度](./19-k8s.md)）讲 Kubernetes 的设备插件和拓扑感知调度。GPU-23（[GPU-23｜LLM｜推理系统：KV cache、PagedAttention 与 PD 分离](./23-inference.md)）讲推理系统，多模型共卡的取舍会再出现。

## 第 1 章 · 一张卡在等什么：吃不满整卡的任务

GPU-11 讲的是数据在主机和 GPU 之间怎么搬。本篇换一个问题：一张卡上只有一个小任务时，大部分 SM 在空等，这部分时间记在时间账的 $`W_{\text{idle}}`$ 上。小模型推理、交互式开发、强扩展下每个进程分到的工作变少，都会出现这种情况。本章先看清为什么多个进程直接共用一张卡也填不满它，再给出三种共享办法的位置。

### 多个进程直接共卡，为什么还是填不满

每个 CUDA 程序都有自己的上下文。同一个上下文里，不同 stream 的工作可以由 Hyper-Q 的并发调度器同时调度；不同上下文的工作则交给时间片调度器，不能同时在计算引擎上执行[[1]](https://docs.nvidia.com/deploy/mps/architecture.html)。所以两个进程直接共用一张卡，得到的是轮流用整张卡，而不是各用一半。如果单个上下文提交的工作本来就不够占满它分到的资源，GPU 的计算资源就会欠用[[1]](https://docs.nvidia.com/deploy/mps/architecture.html)。

MPS 文档描述的典型对象正是这种程序：每个进程产生的工作不足以填满 GPU，表现为每个 grid 的 block 数很少、占用率低[[7]](https://docs.nvidia.com/deploy/mps/when-to-use-mps.html)。强扩展时问题规模不变、进程数增加，每个进程分到的工作更少，也属于这一类[[7]](https://docs.nvidia.com/deploy/mps/when-to-use-mps.html)。

因此看到 `nvidia-smi` 利用率不高就把几个进程直接堆到同一张卡上，结果往往是总吞吐几乎不涨、单任务尾延迟反而拉长：不同上下文只能分时执行，每个进程轮到自己时依然填不满 SM。要么用 MPS 让它们的 kernel 真正并发，要么用 MIG 把卡切小，让每个任务独占一块与自己需求匹配的硬件切片。

### 三种办法：时间片、MPS、MIG

- **时间片**：不改硬件也不加服务，多个进程或 Kubernetes 里的多个 pod 轮流用整张卡。实现最简单，但显存和故障都不隔离（第 7 章）。
- **MPS**：把多个进程的工作合进一个共享的调度资源，让它们的 kernel 真正同时跑，可以按比例或按 SM 限制每个客户端（第 5、6 章）。
- **MIG**：从 Ampere 架构开始，把一张卡在硬件上切成最多七个 GPU 实例，各自有独立的显存、缓存和计算资源（第 2 到 4 章）[[3]](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/introduction.html)。

![三种共享一张卡的办法：时间片、MPS、MIG](assets/12-sharing/fig-02.svg)

## 第 2 章 · MIG 的硬件切片：显存按八分之一，SM 按七分之一

MIG 的隔离来自硬件分区，而不是软件限额。本章讲 MIG 切的是什么、切出来的实例由哪几部分组成，以及它给出了哪些隔离保证。

### 两种 slice 和 GPU 实例

MIG 用两种最小硬件单位描述一张卡：

- **显存 slice**：大约是整卡显存资源的八分之一，包括容量和带宽，也包括对应的显存控制器和缓存[[2]](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/concepts.html)。
- **SM slice**：大约是 MIG 模式下可用 SM 总数的七分之一[[2]](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/concepts.html)。

一个显存 slice 加一个 SM slice 构成一个 GPU slice。GPU 实例（GI）由若干 GPU slice 和若干引擎（拷贝引擎、视频解码器等）组成[[2]](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/concepts.html)。每个 GPU slice 带着专用的显存资源，限制了容量和带宽，所以 GI 提供显存 QoS[[2]](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/concepts.html)。GI 内部还可以再把 SM slice 分给多个计算实例（CI）：CI 有各自的 SM，但共享所在 GI 的显存和引擎[[2]](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/concepts.html)。

### 隔离到什么程度

MIG 下每个 GI 的处理器在整个存储系统里走独立的物理路径：片上 crossbar 端口、L2 缓存 bank、显存控制器和 DRAM 地址总线都唯一分配给单个实例[[3]](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/introduction.html)。即使相邻实例打满自己的缓存或显存带宽，当前实例的 L2 分配、DRAM 带宽和尾延迟依然可预期；对多租户场景而言，一个租户的负载不会干扰另一个租户的调度与执行[[3]](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/introduction.html)。

需要注意 CI 与 GI 的隔离边界不同：同一 GI 里的多个 CI 只分 SM，共享该 GI 的显存容量、显存带宽和引擎[[2]](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/concepts.html)。把两个互不信任的租户塞进同一个 GI 的两个 CI，其中一个依然能把另一个的显存容量或带宽挤满——跨租户隔离必须切到 GI 一级，CI 只用于同一租户内部的二次切分。

![MIG 的两级：GPU 实例拿显存和 SM，计算实例只分 SM](assets/12-sharing/fig-03.svg)

## 第 3 章 · Profile 与放置：能切成什么样，由放置表决定

GI 不能按任意 slice 数创建，只能从驱动提供的 GPU 实例 profile 里选；同一张卡上可以混用多种 profile，只要剩余的 slice 和合法起始位置满足要求[[2]](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/concepts.html)。本章读 H100 的 profile 表，再看放置规则怎样造成碎片。

### H100 80GB 的 profile

profile 名字的格式是 `Ng.XXgb`：`N` 是 SM slice 数（分母 7），`XX` 是标称显存容量（GB）。H100 80GB（PCIe 与 SXM5）及 A100 80GB 支持的 profile 如下[[4]](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/supported-mig-profiles.html)：

| Profile | 显存比例 | SM 比例 | L2 比例 | 一张卡最多几个 | 合法放置（`{start}:span`） |
|---|---|---|---|---|---|
| `1g.10gb` | 1/8 | 1/7 | 1/8 | 7 | `{0}:1`..`{6}:1` |
| `1g.20gb` | 2/8 | 1/7 | 1/8 | 4 | `{0}:2`, `{2}:2`, `{4}:2`, `{6}:2` |
| `2g.20gb` | 2/8 | 2/7 | 2/8 | 3 | `{0}:2`, `{2}:2`, `{4}:2` |
| `3g.40gb` | 4/8 | 3/7 | 4/8 | 2 | `{0}:4`, `{4}:4` |
| `4g.40gb` | 4/8 | 4/7 | 4/8 | 1 | `{0}:4` |
| `7g.80gb` | 8/8 | 7/7 | 8/8 | 1 | `{0}:8` |

表里有两处最容易看错：
- **`3g.40gb` 与 `4g.40gb`**：两者显存和 L2 都是 4/8（40 GB），差异只在 SM（3/7 对 4/7）；由于 80 GB 卡有 8 个显存 slice（槽位 0..7）却只有 7 个算力 slice（槽位 0..6 含算力与显存，槽位 7 仅含第 8 个显存 slice），所以一张卡最多建 7 个 `1g.10gb`（合计 7/7 SM、70 GB 显存，槽位 7 闲置），或者建 4 个 `1g.20gb`（横跨 `{0}:2`、`{2}:2`、`{4}:2`、`{6}:2`，吃满 80 GB 显存、仅用 4/7 SM），专门服务显存吃重、算力偏轻的推理模型。
- **媒体引擎与机型命名**：带独立硬件媒体引擎的 `1g.10gb+me` 单卡最多只能建 1 个[[4]](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/supported-mig-profiles.html)。此外，profile 名字里的容量数字随机型变化：同样是 1/8 显存，A100-40GB 叫 `1g.5gb`，A100/H100 80GB 叫 `1g.10gb`，B200 叫 `1g.23gb`[[4]](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/supported-mig-profiles.html)，跨机型照抄脚本名会被 `nvidia-smi` 直接拒掉。

### 放置规则、顺序与碎片

每种 profile 只能从硬件固定的几个槽位开始。`nvidia-smi mig -lgipp` 列出合法放置，格式是 `{index}:slice数`[[5]](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/getting-started-with-mig.html)。例如在 80 GB 卡上，`3g.40gb` 只能放在 `{0}:4` 或 `{4}:4`，而 `4g.40gb` 只能放在 `{0}:4`。

这带来两个在运维中常踩的坑：
1. **零散增删产生碎片**：若在槽位 2 和槽位 5 各放一个 `1g.10gb`，表面上还剩 6 个槽位，但 `{0}:4` 和 `{4}:4` 都被占了一角，一个 `3g.40gb` 也建不出来[[2]](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/concepts.html)。
2. **创建顺序决定成败**：R510 之后驱动允许 `4g.40gb` 和 `3g.40gb` 共存[[2]](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/concepts.html)，但如果先建 `3g.40gb`，它会默认落进 `{0}:4`，把 `4g.40gb` 唯一的合法起点 `{0}` 堵死。

用 [`../12-sharing/sim_mig_plan.py`](../12-sharing/sim_mig_plan.py) 验证这个创建顺序反例：

```bash
python3 ../12-sharing/sim_mig_plan.py order --demand 3g.40gb 4g.40gb
```

```text
1) 原始顺序：3g.40gb -> 4g.40gb
   结果：✗ 无法放下（4g.40gb 无可用合法起始位置 (0,)（span=4，当前空闲槽位 [4, 5, 6, 7]））

2) 推荐顺序（大且约束强优先）：4g.40gb -> 3g.40gb
   结果：✓ 可以放下
  4g.40gb     -> {0}:4  slots[0..3]  (SM 4/7, Mem 40GB)
  3g.40gb     -> {4}:4  slots[4..7]  (SM 3/7, Mem 40GB)

对比结论：创建顺序直接决定成败！先建大/位置受限 profile 可避开硬件位置冲突。
```

生产中切忌按“剩余 slice 够不够”做零散热增删，应当先用 `-lgipp` 核对合法位置，大且位置受限的 profile 优先建，换布局时整卡销毁再按固定方案一次性重建。

![放置决定能建什么：两个 1g 放错位置，3g 就建不出来](assets/12-sharing/fig-04.svg)

## 第 4 章 · 打开 MIG、建实例，以及 CUDA 看到什么

规划好布局之后，要在节点上打开 MIG、建出实例，再让程序和容器用上它们。这一步的坑大多不在原理，而在代际差异和运维细节：开 MIG 要不要重置、重启后还在不在、一个进程能枚举几个 MIG 设备。

### 打开 MIG：Ampere 与 Hopper 的持久化差异

MIG 按卡开启，命令为 `nvidia-smi -i <GPU IDs> -mig 1`（省略 `-i` 作用于全部卡）[[5]](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/getting-started-with-mig.html)。开启前必须先停掉所有持有驱动句柄的守护进程（包括 DCGM 等监控进程）[[10]](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/deployment-considerations.html)。两代硬件的行为差异很容易酿成重启事故：

- **A100、A30（Ampere）**：开启 MIG 需要重置 GPU（需 root 权限）[[10]](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/deployment-considerations.html)；开关状态写入 InfoROM，节点重启后自动保留，直到手动关闭[[5]](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/getting-started-with-mig.html)。
- **Hopper 及以后（H100/H200/B200）**：开启 MIG 不再需要重置 GPU[[5]](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/getting-started-with-mig.html)；但 MIG 模式**只在本轮驱动加载期间生效**，节点重启或重新加载内核模块后会退回整卡模式[[5]](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/getting-started-with-mig.html)。

把 A100 的运维脚本直接搬到 H100，节点一旦重启就会出现调度器还按 MIG 实例派活、节点却回到整卡模式或找不到指定 UUID 的故障。Hopper 节点必须把“开启 MIG + 按固定方案建实例 + 核对 `nvidia-smi -L`”固化进开机流程（如 systemd unit 或 GPU Operator MIG Manager），确认无误后再放开节点调度。

### 建删 GI / CI 的常用命令

```bash
# 1. 开启 MIG（先停 DCGM 等持有句柄的监控进程），并查看本卡支持的 profile 与合法起始槽位
sudo nvidia-smi -i 0 -mig 1
nvidia-smi mig -i 0 -lgip
nvidia-smi mig -i 0 -lgipp

# 2. 按大且位置受限优先创建 GI，加 -C 同时为每个 GI 创建占满它的 CI（H100 80GB 示例）
sudo nvidia-smi mig -i 0 -cgi 4g.40gb,3g.40gb -C
nvidia-smi -L   # 核对生成的 MIG UUID（如 MIG-xxxxxxxx-...）

# 3. 整体重建前先删 CI 再删 GI
sudo nvidia-smi mig -i 0 -dci && sudo nvidia-smi mig -i 0 -dgi
```

指南里也支持在 `-cgi` 中混用 profile ID 与短名（如 A100-40GB 上的 `sudo nvidia-smi mig -cgi 9,3g.20gb -C`）[[5]](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/getting-started-with-mig.html)。

### CUDA 和容器看到什么

CUDA 把一个 CI 连同它所属的 GI 暴露为一个逻辑设备。枚举规则随驱动演进：R570 之前，单个 CUDA 进程只能枚举一个 MIG 设备[[6]](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/mig-device-names.html)；从 CUDA 12 配 R570 起，一个进程可以同时跨多个 GI，但每个 GI 内最多枚举一个 CI[[6]](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/mig-device-names.html)。整台机器所有卡加起来，CUDA 最多支持 64 个 MIG 实例，`CUDA_VISIBLE_DEVICES` 应直接写 CI 的 UUID[[6]](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/mig-device-names.html)。

几项应用侧限制需提前核对[[10]](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/deployment-considerations.html)：跨 GI 不支持 CUDA IPC（同一 GI 内跨 CI 支持）；可以在 MIG 实例里叠跑 MPS，但客户端上限按 CI 大小等比例缩小；NCCL 2.31 起对 MIG 提供实验性支持；共享硬件资源的 profiling 不可用。从 R570 起，同卡上的 MIG 实例之间支持 P2P[[4]](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/supported-mig-profiles.html)。

![MIG 上线流程：Hopper 起重启后要重建](assets/12-sharing/fig-05.svg)

## 第 5 章 · MPS：让多个进程的 kernel 同时跑

第 1 章指出，不同上下文的工作只能分时执行。MPS 绕开这一点：多个进程作为客户端共用一个 server 持有的调度资源，让它们的 kernel 同时占用 SM，把 $`W_{\text{idle}}`$ 压下去。代价是隔离显著弱于 MIG。本章讲 MPS 的结构、客户端上限与故障传播边界。

### 三个组件与提交路径

MPS 由三部分组成[[11]](https://docs.nvidia.com/deploy/mps/index.html)：

- **`nvidia-cuda-mps-control`**：控制守护进程，负责启停 server 并协调客户端连接；
- **`nvidia-cuda-mps-server`**：客户端共用的 GPU 连接，持有 GPU 的调度资源；
- **`libcuda.so` 中的客户端运行时**：内置于 CUDA 驱动库，对应用程序代码透明。

从 Volta 架构起，客户端自己管理大部分硬件队列并直接向 GPU 提交工作，不再逐次经 server 转发，同时每个客户端保持独立的 GPU 虚拟地址空间[[1]](https://docs.nvidia.com/deploy/mps/architecture.html)。server 只协调共享调度状态，不在 kernel 发射的关键路径上。

### 单用户模型、常用运维命令与监控归属

控制守护进程同一时刻最多只让一个 server 处于活动状态，并以与客户端相同的用户 ID（UID）拉起该 server[[1]](https://docs.nvidia.com/deploy/mps/architecture.html)。换了另一个用户提交任务，必须等前一个用户的客户端全部退出、server 关闭后才能接管；虽然可以通过 `-multiuser-server` 让不同用户连到 root 启动的同一个 server，但会直接放弃用户级隔离[[7]](https://docs.nvidia.com/deploy/mps/when-to-use-mps.html)。官方文档建议把启用 MPS 的卡设为 `EXCLUSIVE_PROCESS` 计算模式，确保整张卡上只有一个 MPS server 在跑[[7]](https://docs.nvidia.com/deploy/mps/when-to-use-mps.html)。典型宿主机启停与配额操作如下：

```bash
# 1. 将目标卡设为 EXCLUSIVE_PROCESS 并以后台模式拉起 MPS 控制守护进程
sudo nvidia-smi -i 0 -c EXCLUSIVE_PROCESS
export CUDA_VISIBLE_DEVICES=0
nvidia-cuda-mps-control -d

# 2. 为后续新连入的客户端设置默认活跃线程比例上限（例如 50%），并查看活跃 server
echo "set_default_active_thread_percentage 50" | nvidia-cuda-mps-control
echo "get_server_list" | nvidia-cuda-mps-control

# 3. 所有客户端正常同步退出后关闭守护进程
echo quit | nvidia-cuda-mps-control
```

此外，`nvidia-smi` 和 NVML 会把所有客户端的算力与显存活动统一记到 server 进程名下[[7]](https://docs.nvidia.com/deploy/mps/when-to-use-mps.html)，依赖按 PID 计费、排障或做 GPU 账单分摊的平台必须结合客户端日志或应用侧埋点另做归因。

### 客户端上限与故障传播范围

单卡能接多少客户端，NVIDIA 两份官方文档口径不一致：MPS 文档指出在 `CUDA_DEVICE_MAX_CONNECTIONS` 取默认值 2 时，每卡每 server 最多支持 60 个客户端上下文（调大该变量会进一步压低上限）[[7]](https://docs.nvidia.com/deploy/mps/when-to-use-mps.html)；而 MIG 指南的对比表与部署说明写的都是 48[[2]](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/concepts.html)[[10]](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/deployment-considerations.html)。工程规划按偏保守的 48 留足余量，并以目标驱动版本的实测为准。

最容易踩的红线在错误隔离：MPS 只提供有限隔离。任一客户端触发致命 GPU 错误（例如越界访存）后，同一组 GPU 上的**所有客户端都会收到错误通知**，且通知里不会指明肇事者[[7]](https://docs.nvidia.com/deploy/mps/when-to-use-mps.html)。与此同时 server 状态从 `ACTIVE` 切为 `FAULT`，必须等到所有受影响客户端全部退出后，才会重建上下文并恢复接单[[7]](https://docs.nvidia.com/deploy/mps/when-to-use-mps.html)。用 Ctrl-C 或信号强杀客户端同样属于未定义行为，退出前应先同步所有 stream[[7]](https://docs.nvidia.com/deploy/mps/when-to-use-mps.html)。因此千万不要把不同团队、可靠性参差不齐的推理服务塞进同一个 MPS server——MPS 只适合互相信任、同生命周期发布的进程集合；需要故障隔离时必须换 MIG。

![MPS：客户端并发提交，致命错误一起承担](assets/12-sharing/fig-06.svg)

## 第 6 章 · MPS 的资源划分：按比例、按 SM、按显存

MPS 默认不设任何配额，一个大客户端随时可以把全卡 SM 和显存吃满。本章讲三种限制手段：活跃线程比例软上限、静态 SM 硬分区，以及显存上限。

### 活跃线程比例（软上限）

`CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` 限制客户端可使用的线程比例（可在控制守护进程或客户端进程级设置），客户端查询 `cudaDevAttrMultiProcessorCount` 得到的 SM 数会随之按比例缩减[[7]](https://docs.nvidia.com/deploy/mps/when-to-use-mps.html)。官方文档给出四档规划策略[[7]](https://docs.nvidia.com/deploy/mps/when-to-use-mps.html)：

- **均分（$`100\% / n`$）**：各客户端互不超订，但无法借用别人空闲的 SM；
- **重叠均分（$`\min(100\%,\; 100\% / (0.5n))`$）**：允许总和大于 100%，在负载波峰错开时借用空闲 SM 提升吞吐；
- **按负载权重分**：例如 30% 与 70%，把两个客户端的工作引导到尽量不相交的 SM 集合以减少干扰；
- **精确限定 SM 数**：已知各客户端确切需求时，直接按卡上总 SM 数反算比例（如 84 SM 卡上分别给 24 与 60 SM）。

### 静态 SM 分区（按架构 chunk 切分）

活跃线程比例只限上限，不保证客户端固定使用哪几块 SM。从 Ampere 起，MPS 支持静态 SM 分区，明确划出每个客户端可访问的 SM 集合，获得确定的空间隔离[[7]](https://docs.nvidia.com/deploy/mps/when-to-use-mps.html)。分区的最小粒度是**由 GPU 架构固定的硬件 chunk**，而非“总 SM 数除以进程数”[[7]](https://docs.nvidia.com/deploy/mps/when-to-use-mps.html)：

- **Hopper 及以后（H100/H200/B200）**：每个 chunk 固定 8 个 SM；
- **Hopper 之前（如 Ampere A100）**：旧版 v2 接口每 chunk 4 个 SM，v3 接口每 chunk 2 个 SM。

以 H100 SXM5（132 SM[[8]](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)）为例：

$$132\;\text{SM} = 16\;\text{chunks} \times 8\;\text{SM} + 4\;\text{余数 SM}$$

chunk 之外的余数 SM 在两个接口版本下归属不同：v2 在全部 chunk 分完后自动把余数归给最早创建的分区；v3 不自动分配，需在建分区时显式加 `--include-remainder=true`，且每张卡最多一个分区能认领余数[[7]](https://docs.nvidia.com/deploy/mps/when-to-use-mps.html)。此外，静态分区执行严格硬上限——每个客户端建上下文前都必须设置 `CUDA_MPS_SM_PARTITION`，一旦合计申请超过可用 chunk 数，创建请求直接报错[[7]](https://docs.nvidia.com/deploy/mps/when-to-use-mps.html)。按“132 除以客户端数”拍脑袋规划（例如直接配 40/30/20/10，向上对齐后需 18 个 chunk > 16）必然被拒绝或留出空 SM。用 [`../12-sharing/sim_mps_calc.py`](../12-sharing/sim_mps_calc.py) 验证 H100 SXM5 的 4 份合法静态分区：

```bash
python3 ../12-sharing/sim_mps_calc.py partition --gpu h100-sxm --percentage 24 24 24 24 --include-remainder-client 1
```

```text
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

### 显存上限

SM 划清了，显存仍是共用池。用 `CUDA_MPS_PINNED_DEVICE_MEM_LIMIT` 可限制单个客户端通过 CUDA 接口分配的显存，超限直接返回 OOM[[12]](https://docs.nvidia.com/deploy/mps/appendix-environment-variables.html)[[7]](https://docs.nvidia.com/deploy/mps/when-to-use-mps.html)。从 CUDA 13.4 起，MPS v3 还提供基于 Linux cgroup v2 的显存分区（不能用于 MIG 设备）：硬限对应 `dmem.max`，超限直接失败；软限是目标水位，超过后仅在整卡真正出现显存压力时成为优先驱逐候选[[13]](https://docs.nvidia.com/deploy/mps/mpsv3-memory-partitioning.html)。

![MPS 静态 SM 分区按 chunk 切：H100 SXM5 是 16 个 chunk 余 4 个 SM](assets/12-sharing/fig-07.svg)

## 第 7 章 · 容器与 Kubernetes：可见设备不等于隔离

生产环境里，共享一张卡几乎都经由容器和 Kubernetes 完成，很少在宿主机手敲命令。本章讲容器怎样选卡、MIG 设备怎样进容器，以及 Kubernetes 时间片共享的真实边界。

### 容器选卡的默认行为与隔离误区

Docker 通过 `--gpus`（Docker 19.03 起）或环境变量 `NVIDIA_VISIBLE_DEVICES` 决定容器能枚举到哪些设备；取值可以是逗号分隔的序号、UUID 或 `all`，而 `all` 正是 NVIDIA 基础 CUDA 镜像的默认值[[14]](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/docker-specialized.html)。基于官方基础镜像启动容器却忘了覆写该变量，容器就会看到整台宿主机上的所有卡。

必须把“可见设备”和“资源隔离”区分开：两个容器都被注入了同一张整卡，它们之间就是第 1 章的分时共享，显存和故障毫不隔离。要实现硬隔离，必须把不同的 MIG 设备 UUID 分别注入不同容器。如果运维容器本身需要建删或监控 MIG 实例，需通过 `NVIDIA_MIG_CONFIG_DEVICES` 和 `NVIDIA_MIG_MONITOR_DEVICES` 注入对应控制节点[[14]](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/docker-specialized.html)。

### Kubernetes 的时间片共享

MIG 于 2020 年加入 Kubernetes 支持[[9]](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-sharing.html)。对不支持 MIG 的卡型或不想切卡的集群，GPU Operator 提供时间片共享：管理员给一张 GPU 配置若干副本（官方示例 `replicas: 4`），设备插件便把它上报为 4 份可调度资源[[9]](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-sharing.html)。

时间片共享最危险的误用，是把 `replicas: 4` 理解成“四个 pod 各得四分之一张卡”。GPU Operator 文档写得非常明确：**时间片副本之间既没有显存隔离，也没有故障隔离**，GPU 只是把时间平均轮转给所有 pod 里的 GPU 进程[[9]](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-sharing.html)——任一 pod 吃光显存或触发 Xid，同卡其余 pod 会一起 OOM 或挂掉。落地时间片时务必打开两项防护配置[[9]](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-sharing.html)：

- **`renameByDefault: true`**：将共享资源上报为 `nvidia.com/gpu.shared`，强制 pod 显式声明，避免生产作业被误调度到共享节点；
- **`failRequestsGreaterThanOne: true`**：拒绝单 pod 申请多个副本，防止使用者误以为申请 2 份副本就能拿到双倍算力。

![容器和 Kubernetes：看得到不等于隔离](assets/12-sharing/fig-08.svg)

## 第 8 章 · 选型：先定隔离要求，再定利用率

前七章分别拆解了 MIG、MPS 和时间片。本章把它们放到同一张对照表里，并用 Roofline 模型看清 MPS 什么时候真能提速、什么时候会被共享 HBM 带宽卡死。

### 四种卡内共享机制对比

在 MIG 指南的对比表[[2]](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/concepts.html)基础上补入 Kubernetes 时间片[[9]](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-sharing.html)并并列 MPS 两份文档的客户端上限[[7]](https://docs.nvidia.com/deploy/mps/when-to-use-mps.html)：

| 维度 | 时间片 | MPS | MIG | 同进程多 stream |
|---|---|---|---|---|
| 划分方式 | 分时 | 逻辑划分 | 物理划分 | 单进程 |
| 最多几份 | 按副本数 | 48（MIG 指南）；60（MPS 文档） | 7 | 不限 |
| SM 性能隔离 | 无 | 按比例或静态分区 | 有 | 无 |
| 显存保护 | 进程地址空间独立，容量不隔离 | 有，地址空间独立 | 有 | 无 |
| 显存带宽 QoS | 无 | 无 | 有 | 无 |
| 错误隔离 | 无 | 无，致命错误波及同卡客户端 | 有 | 无 |
| 调整方式 | 改副本配置 | 随进程启动 | 实例空闲时重建 | 程序内 |

表的后三行决定了底线：MPS 不提供错误隔离，也不提供显存带宽 QoS，所有并发客户端争抢同一套 L2 和 HBM 带宽[[2]](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/concepts.html)。MIG 是唯一同时给出显存带宽 QoS 和硬件错误隔离的方案。

### Roofline 视角：什么时候 MPS 提速、什么时候撞上共享 HBM

记单卡峰值算力为 $`P_{\text{peak}}`$、HBM 带宽为 $`B_{\text{HBM}}`$，若单个小进程独占卡时只能用满比例 $`f_{\text{SM}}`$ 的 SM、算术强度为 $`\text{AI}`$，则 $`N`$ 个进程在 MPS 并发下的可达聚合算力满足：

$$P_{\text{MPS}}(N) = \min\!\Big(P_{\text{peak}} \cdot \min(1, N f_{\text{SM}}),\; B_{\text{HBM}} \cdot \text{AI}\Big)$$

用 [`../12-sharing/sim_mps_calc.py`](../12-sharing/sim_mps_calc.py) 在 H100 SXM（989 TFLOPS、3.35 TB/s、脊点 295 FLOP/B）上对比 4 个小进程（单进程占 25% SM）在高算术强度（$`\text{AI}=300`$）与访存受限（$`\text{AI}=20`$）两种负载下的表现：

```bash
python3 ../12-sharing/sim_mps_calc.py utilization --gpu h100-sxm --processes 4 --sm-frac 0.25 --ai 300
python3 ../12-sharing/sim_mps_calc.py utilization --gpu h100-sxm --processes 4 --sm-frac 0.25 --ai 20
```

```text
# AI = 300 FLOP/B（计算受限，并发真正填满 SM）
时间片（无 MPS，单上下文轮流） : 整卡   247.2 TFLOPS | 每进程   61.8 TFLOPS
MPS（并发 SM 100.0%）         : 整卡   989.0 TFLOPS | 每进程  247.2 TFLOPS
MPS 相对时间片加速比           : 4.00x（整卡算力占比 100.0%）

# AI = 20 FLOP/B（访存受限，4 个客户端争抢同一套 HBM 带宽）
时间片（无 MPS，单上下文轮流） : 整卡    67.0 TFLOPS | 每进程   16.8 TFLOPS
MPS（并发 SM 100.0%）         : 整卡    67.0 TFLOPS | 每进程   16.8 TFLOPS
MPS 相对时间片加速比           : 1.00x（整卡算力占比 6.8%）
当前瓶颈                       : shared-HBM-contention（所有并发客户端争用共享 HBM 带宽，MPS 无显存带宽 QoS）
```

结果很直观：算术强度接近或高于脊点时，MPS 把空着的 SM 填满，聚合吞吐成倍上涨；但若是低算术强度的访存密集任务（如小 batch LLM Decode），HBM 带宽本来就是瓶口，上 MPS 只会让进程互相争抢带宽而不增总吞吐，此时若要尾延迟可控，必须靠 MIG 切出独立的显存通道。

### 四步选型顺序

切忌倒过来“先追利用率、再补隔离”——全上 MPS 平时利用率好看，一出越界就把整卡所有业务一起带走。正确顺序只有一条：

1. **先定隔离**：多租户、互不信任，或任一任务崩溃不能影响邻居，直接选 **MIG**。
2. **再看规格匹配**：对照本机型 profile 表（第 3 章）核对能否切出合适大小的实例；切不出时评估凑整卡或退到 MPS。
3. **互相信任且需并发**：同一服务的多个工作进程、强扩展 MPI 作业，用 **MPS** 并配合第 6 章的 SM 与显存上限。
4. **只要能共享**：开发调试、短时测试且能容忍互相干扰，用 Kubernetes **时间片**（配合 `.shared` 资源名隔离调度域）。

两层机制也可以组合：在 MIG 实例里叠跑 MPS（客户端上限按 CI 大小等比例缩小）[[10]](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/deployment-considerations.html)，外层用 MIG 隔开租户与带宽，内层用 MPS 吃满单个实例的 SM。

![选型顺序：先隔离，再规格，再并发，最后才是能共享就行](assets/12-sharing/fig-09.svg)

## 第 9 章 · 上线前核对清单、代码练习与自测

### 核对清单

| 检查项 | 怎样查 | 通过的标志 |
|---|---|---|
| 空闲来源已判定 | 单任务独占时的 SM/HBM 占用；多进程直接共卡时是否只是分时（第 1 章） | 确认瓶颈是单进程吃不满或上下文分时，而非已打满 HBM |
| MIG 布局用本型号 profile | 对照本型号 profile 表；`nvidia-smi mig -lgipp`（第 3 章） | profile 名与机型一致，大且位置受限者先建、布局一次建成 |
| MIG 开机可自动重建 | 重启节点后 `nvidia-smi -L` 核对（第 4 章） | Hopper 节点重启后 MIG 模式、实例与 UUID 自动恢复 |
| 容器可见设备显式写 UUID | `CUDA_VISIBLE_DEVICES`、`NVIDIA_VISIBLE_DEVICES`（第 4、7 章） | 容器内仅可见分配给自己的设备，而非默认 `all` |
| MPS 客户端数留有余量 | 按每卡 48 规划；`CUDA_DEVICE_MAX_CONNECTIONS` 未调大（第 5 章） | 满编客户端均可正常建上下文 |
| MPS 资源划清边界 | 活跃线程比例或静态 SM 分区 + 显存上限（第 6 章） | 满载并发时各客户端尾延迟可控、无超额拒建 |
| MPS 故障恢复演练 | 注入出错客户端，观察 server 由 `FAULT` 恢复（第 5 章） | 客户端退出与重建流程自动化，故障域符合预期 |
| 时间片与生产域隔离 | 核对 `renameByDefault`（`.shared`）与 `failRequestsGreaterThanOne`（第 7 章） | 生产推理与训练不落入时间片节点 |

### 代码练习

进入 [`../12-sharing/`](../12-sharing/)，以下练习只需 Python 3.9+ 标准库即可运行：

1. **校验 80 GB 卡 MIG profile、放置冲突与碎片反例**：运行 `python3 sim_mig_plan.py avail` 与 `python3 sim_mig_plan.py ceiling` 查看 8 显存槽位 / 7 算力槽位上限及槽位 2、5 碎片反例；再对比 `python3 sim_mig_plan.py check --demand 3g.40gb 3g.40gb 1g.10gb`（放不下）与 `python3 sim_mig_plan.py order --demand 3g.40gb 4g.40gb`（先大后小才能放下）。
2. **对比 Hopper 与 Ampere 的 MPS 硬件 chunk 布局及超额拒建**：运行 `python3 sim_mps_calc.py chunk --gpu h100-sxm --mps-version v3` 和 `python3 sim_mps_calc.py chunk --gpu a100-sxm --mps-version v2`、`--mps-version v3`，再跑 `python3 sim_mps_calc.py partition --gpu h100-sxm --percentage 40 30 20 10` 观察超额（18 chunk > 16 chunk）如何被直接拒绝，并与 `--percentage 24 24 24 24 --include-remainder-client 1` 对比。
3. **验证 MPS 活跃线程比例策略与 Roofline 共享 HBM 争用**：运行 `python3 sim_mps_calc.py active-pct --gpu h100-sxm --processes 4 --strategy overlap`（以及 `uniform`、`weighted`），再对比 `python3 sim_mps_calc.py utilization --gpu h100-sxm --processes 4 --sm-frac 0.25 --ai 300` 与 `--ai 20`，理解高算术强度与访存受限负载下 MPS 的截然不同收益。
4. **跑通全部单元测试**：执行 `python3 test_sharing.py`，确认全部 8 条测试通过。

### 自测题

**1. 两个推理进程直接共用一张 H100，为什么总吞吐几乎不涨？MPS 改变了哪一点？**

答：不同 CUDA 上下文的工作由时间片调度器轮流送入计算引擎，不能同时执行，每个小进程在自己的时间片里依然填不满 SM[[1]](https://docs.nvidia.com/deploy/mps/architecture.html)。MPS 让多个客户端共用一个 server 持有的调度资源，使它们的 kernel 真正并发占用 SM。

**2. H100 80GB 上，`3g.40gb` 和 `4g.40gb` 的显存一样大，SM 差多少？一张卡最多几个 `1g.20gb`？**

答：两者显存和 L2 都是 4/8（40 GB），SM 分别是 3/7 和 4/7，相差 1/7 的 SM slice；一张卡最多可建 4 个 `1g.20gb`（分别落在 `{0}:2`、`{2}:2`、`{4}:2`、`{6}:2`）[[4]](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/supported-mig-profiles.html)。

**3. 先在位置 2 和位置 5 各建一个 `1g.10gb`（或 A100-40GB 的 `1g.5gb`），为什么再也建不出 `3g.40gb`（或 `3g.20gb`）？应该怎样规划？**

答：`3g` profile 的合法起点只有 `{0}:4` 和 `{4}:4`[[5]](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/getting-started-with-mig.html)，槽位 2 和 5 正好各堵死了其中一段，虽然空着大半张卡也无法放置。应先用 `-lgipp` 查合法放置，按固定方案大且约束强的 profile 先建、整体重建，避免零散增删。

**4. 同样执行 `nvidia-smi -i 0 -mig 1`，A100 和 H100 在重置和重启后的表现有什么不同？对开机流程意味着什么？**

答：A100 开启 MIG 需要重置 GPU，但状态写入 InfoROM、重启后保留；H100（Hopper 及以后）开启无需重置，但仅在当前驱动加载期有效，重启或重载内核模块后会关闭[[5]](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/getting-started-with-mig.html)。因此 H100 节点必须在开机流程里自动重新开启 MIG、重建实例并核对 UUID。

**5. 一个 MPS 客户端触发了致命的 GPU 错误，同卡其他客户端会怎样？server 什么时候恢复接单？**

答：同一组 GPU 上的所有客户端都会收到致命错误通知（且不告知肇事客户端是谁），server 状态从 `ACTIVE` 变为 `FAULT`，直到这些客户端全部退出后才重建上下文并重新接受连接[[7]](https://docs.nvidia.com/deploy/mps/when-to-use-mps.html)。

**6. H100 SXM5 上用 MPS 静态分区，一共能分出几个 chunk？余下的 SM 在 v2 和 v3 接口下分别怎样处理？**

答：Hopper 每 chunk 固定 8 SM，H100 SXM5 有 132 SM，共可分出 16 个完整 chunk（128 SM），余 4 个 SM[[7]](https://docs.nvidia.com/deploy/mps/when-to-use-mps.html)[[8]](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)。v2 在全部分完后把余数自动归给最早创建的分区；v3 不自动分配，需显式加 `--include-remainder=true` 且每卡最多一个分区能认领[[7]](https://docs.nvidia.com/deploy/mps/when-to-use-mps.html)。

### 下一步

一张卡已经切好、分好。下一个问题是多张卡之间怎样交换数据：单机内的 NVLink 和 NVSwitch 给 GPU 之间提供了比 PCIe 宽得多的通道，交给 GPU-13（[GPU-13｜单机｜NVLink 与 NVSwitch](./13-nvlink.md)）。

## 参考文献

按正文首次引用顺序编号，资料截至 2026 年 11 月中。

[1] NVIDIA. Multi-Process Service: Architecture [docs.nvidia.com/deploy/mps/architecture.html](https://docs.nvidia.com/deploy/mps/architecture.html)

[2] NVIDIA. Multi-Instance GPU User Guide: Concepts [docs.nvidia.com/datacenter/tesla/mig-user-guide/concepts.html](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/concepts.html)

[3] NVIDIA. Multi-Instance GPU User Guide: Introduction [docs.nvidia.com/datacenter/tesla/mig-user-guide/introduction.html](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/introduction.html)

[4] NVIDIA. Multi-Instance GPU User Guide: Supported MIG Profiles [docs.nvidia.com/datacenter/tesla/mig-user-guide/supported-mig-profiles.html](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/supported-mig-profiles.html)

[5] NVIDIA. Multi-Instance GPU User Guide: Getting Started with MIG [docs.nvidia.com/datacenter/tesla/mig-user-guide/getting-started-with-mig.html](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/getting-started-with-mig.html)

[6] NVIDIA. Multi-Instance GPU User Guide: MIG Device Names [docs.nvidia.com/datacenter/tesla/mig-user-guide/mig-device-names.html](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/mig-device-names.html)

[7] NVIDIA. Multi-Process Service: When to Use MPS [docs.nvidia.com/deploy/mps/when-to-use-mps.html](https://docs.nvidia.com/deploy/mps/when-to-use-mps.html)

[8] NVIDIA Technical Blog. NVIDIA Hopper Architecture In-Depth (2022) [developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)

[9] NVIDIA GPU Operator. Time-Slicing GPUs in Kubernetes [docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-sharing.html](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-sharing.html)

[10] NVIDIA. Multi-Instance GPU User Guide: Deployment Considerations [docs.nvidia.com/datacenter/tesla/mig-user-guide/deployment-considerations.html](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/deployment-considerations.html)

[11] NVIDIA. Multi-Process Service [docs.nvidia.com/deploy/mps/index.html](https://docs.nvidia.com/deploy/mps/index.html)

[12] NVIDIA. Multi-Process Service: Appendix: Environment Variables [docs.nvidia.com/deploy/mps/appendix-environment-variables.html](https://docs.nvidia.com/deploy/mps/appendix-environment-variables.html)

[13] NVIDIA. Multi-Process Service: MPS v3 Memory Partitioning [docs.nvidia.com/deploy/mps/mpsv3-memory-partitioning.html](https://docs.nvidia.com/deploy/mps/mpsv3-memory-partitioning.html)

[14] NVIDIA Container Toolkit. Specialized Configurations with Docker [docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/docker-specialized.html](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/docker-specialized.html)

---

[在 Colab 里跑本章 CPU 练习](https://colab.research.google.com/github/zyaochen/zero-to-gpu/blob/main/colab/12-sharing.ipynb) · 上一章：[GPU-11｜系统｜PCIe、NUMA 与 GPUDirect](./11-pcie-gdr.md) · [目录](./README.md) · 下一章：[GPU-13｜单机｜NVLink 与 NVSwitch](./13-nvlink.md)
