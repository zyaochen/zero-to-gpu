# GPU-13｜单机｜NVLink 与 NVSwitch

> 🎯 **这篇文档解决什么问题**：一台机器上的 8 块 GPU 做张量并行或数据并行时，每一步都要交换数据。这条路如果走 PCIe，GPU 会花大量时间等别的卡。NVLink 和 NVSwitch 是机内的高速通道，但它们的带宽口径、拓扑、服务和测试方法都有容易踩的坑。本篇按 NVIDIA 的 Hopper 架构博客、NVLink 产品页、Fabric Manager 用户指南、`nvidia-smi` 文档和 `nccl-tests` 的性能说明，讲清带宽上限怎样算、拓扑怎样读、怎样发现退回 PCIe、怎样测和判读带宽，以及 NVSwitch 机器上 Fabric Manager 和 NVLS 的要点。

**使用方式**：第 1 章说明卡等卡从哪里来。第 2、3 章给出 NVLink 各代和 NVSwitch 的带宽上限。第 4、5 章读拓扑、查 PCIe 回退。第 6、7 章测带宽并判读 `algbw` 与 `busbw`。第 8 章讲 Fabric Manager 与 NVLS，第 9 章讲 NVLink 域的边界，第 10 章给上线前清单、代码练习和自测。

**代码**：配套目录 [`../13-nvlink/`](../13-nvlink/) 包含 [`sim_nvlink.py`](../13-nvlink/sim_nvlink.py)（同步自 `common/specs.py` 的 NVLink 1–6 代际规格表、环形 all-reduce 带宽模型与真实 `nvidia-smi topo -m` 符号矩阵解析）、[`sim_nccl_check.py`](../13-nvlink/sim_nccl_check.py)（真实 `nccl-tests` `all_reduce_perf` 列格式日志解析与大消息 `busbw` 验收）、样例文件与 [`test_nvlink.py`](../13-nvlink/test_nvlink.py)（9 条单元测试），纯 Python 标准库可跑。

**主线位置**：GPU-00（[GPU-00｜索引｜从 0 开始 GPU 优化：路线、章节与练习](./README.md)）建立了时间账 $`T = T_{\text{compute}} + W_{\text{mem}} + W_{\text{host}} + W_{\text{comm}} + W_{\text{idle}}`$。GPU-12（[GPU-12｜系统｜MIG、MPS 与容器](./12-sharing.md)）处理了一张卡怎样分给多个任务。本篇处理 $`W_{\text{comm}}`$ 在单机内的部分：卡与卡之间交换数据时的等待。机内互连看清之后，下一个问题是怎样看清时间实际花在哪里，交给 GPU-14（[GPU-14｜单机｜性能分析与 Profiling](./14-profiling.md)）。

## 导读 · 先给结论

- **机内通信走 PCIe 时，卡会等卡**。PCIe Gen5 x16 每方向约 63 GB/s，H100 的 NVLink 总带宽是 PCIe Gen5 的 7 倍（第 1 章）[[1]](https://en.wikipedia.org/wiki/PCI_Express)[[2]](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)。
- **厂商的 NVLink 数是双向合计**。H100 的 900 GB/s 折成每方向 450 GB/s，估算通信时间和对标 `busbw` 一律用每方向的数字（第 2 章）[[2]](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)[[3]](https://www.nvidia.com/en-us/data-center/nvlink/)。
- **NVSwitch 让任意两卡都以全速互通**。DGX H100 配 4 颗 NVSwitch（聚合 7.2 TB/s），DGX B200 配 2 颗第五代交换芯片（聚合 14.4 TB/s）（第 3 章）[[4]](https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html)[[5]](https://docs.nvidia.com/dgx/dgxb200-user-guide/introduction-to-dgxb200.html)。
- **先读拓扑，再查回退**。`topo -m` 里 `NV#` 是 NVLink，`SYS`、`PHB` 都要过 CPU；残留的 `NCCL_P2P_*` 环境变量会让通信悄悄退回 PCIe 或主机内存（第 4、5 章）[[6]](https://docs.nvidia.com/deploy/nvidia-smi/index.html)[[7]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)。
- **和硬件比用 `busbw`，估耗时用 `algbw`**。all-reduce 的 $`\text{busbw} = \text{algbw} \times 2(n - 1)/n`$，8 卡 H100 的 `busbw` 上限是 450 GB/s，`algbw` 上限约 257.1 GB/s（第 6、7 章）[[8]](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md)。
- **NVSwitch 机器先确认 fabric 就绪**。Fabric Manager 未初始化完会报 `cudaErrorSystemNotReady`；H100 起每卡要单独完成 fabric 注册；NVLS 最高带来 2 倍集合通信吞吐（第 8 章）[[9]](https://docs.nvidia.com/datacenter/tesla/fabric-manager-user-guide/index.html)[[2]](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)。
- **NVLink 域决定高频通信能铺多宽**。机内 8 卡、Hopper NVLink Switch System 最多 256 卡、Blackwell NVL72 是 72 卡（第 9 章）[[2]](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)[[3]](https://www.nvidia.com/en-us/data-center/nvlink/)。

![机内卡等卡：先定每方向带宽，再读拓扑、测 busbw、确认 fabric](assets/13-nvlink/fig-01.svg)

**与系列其他文档的分工**：GPU-11（[GPU-11｜系统｜PCIe、NUMA 与 GPUDirect](./11-pcie-gdr.md)）讲 PCIe、NUMA 和 GPUDirect，本篇第 5 章的回退路径在那里有底层细节。GPU-16（[GPU-16｜单机｜单机验收与调优](./16-node-burnin.md)）讲整机验收，本篇的核对清单是它的一部分。GPU-17（[GPU-17｜集群｜RDMA 网络：InfiniBand、RoCE 与拥塞控制](./17-rdma.md)）讲跨机 RDMA，GPU-18（[GPU-18｜集群｜NCCL：算法、协议与挂死排查](./18-nccl.md)）讲 NCCL 的算法、协议与挂死排查。GPU-21（[GPU-21｜LLM｜训练并行：TP、PP、DP、ZeRO 与 FP8](./21-train-parallel.md)）讲并行切分如何贴合 NVLink 域，GPU-27（[GPU-27｜硬件｜NVL72 与 Grace-Blackwell Superchip：打穿 TP=8](./27-nvl72.md)）讲机柜级 NVL72 系统。

## 第 1 章 · 卡等卡：八卡训练的通信在等什么

GPU-12 处理的是一张卡吃不满。本篇换到一台机器里的八张卡：数据并行要在每步反向结束时 all-reduce 梯度，张量并行在每一层前向和反向里都要 all-reduce 或 reduce-scatter / all-gather 激活。这些集合通信期间，计算要么停下来等，要么只能靠异步流水部分重叠，没藏住的等待全记在时间账的 $`W_{\text{comm}}`$ 上。

### 通信时间由环上最慢的一跳决定

大消息下，一次集合通信的耗时近似等于通信数据量除以有效带宽。单机内 GPU 之间既可以走 PCIe，也可以走 NVLink。Hopper 架构技术博客写得很直白：PCIe 带宽有限，在多卡通信中很快成为瓶颈；H100 的 NVLink 总带宽 900 GB/s，是 PCIe Gen5 的 7 倍[[2]](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)（PCIe Gen5 x16 单向编码后约 63.015 GB/s[[1]](https://en.wikipedia.org/wiki/PCI_Express)）。

在多卡环形 all-reduce 中，每张卡在每一步都要同步把数据块发给下游邻居，只要环上出现一跳慢链路，整个环的步调就会被那一跳拖死（第 5 章）。只盯着单卡峰值 TFLOPS 估算多卡训练速度常常失真：换上算力翻倍的新卡后，若张量并行每层的集合通信走的是慢链路或被个别降级端口拖慢，端到端每步耗时几乎不动。拿到八卡机器后，第一步就是把单机 all-reduce 的 `busbw` 测出来、单独算进时间账。

### 全篇脉络

接下来分五段把单机互连理顺：
- **链路与规格**（第 2 章）：一条 NVLink 有多快，厂商双向数字怎么折成每方向预算；
- **全互联交换**（第 3 章）：NVSwitch 如何让八张卡任意两两全速互通，并在芯片内做规约；
- **拓扑与回退**（第 4、5 章）：如何读 `topo -m`、查每条链路状态，以及定位一跳 PCIe 回退；
- **实测与判读**（第 6、7 章）：用 `nvbandwidth` 测点对点、用 `nccl-tests` 测集合通信，分清 `algbw` 与 `busbw`；
- **服务与域边界**（第 8、9 章）：NVSwitch 独有的 Fabric Manager、NVLS 加速，以及 8 卡 / 72 卡 / 256 卡的 NVLink 域边界。

![机内两条路：NVLink 是 PCIe Gen5 的 7 倍](assets/13-nvlink/fig-02.svg)

## 第 2 章 · 一条 NVLink：链路、代际与双向口径

厂商宣传页上的 NVLink 带宽，都是单卡所有链路**发送方向与接收方向加起来的总和**。计算集合通信时间或对标 `nccl-tests` 时，必须改用每卡**每方向**的带宽，否则估算出来的时间会直接乐观一倍，实测 `busbw` 也会被误判成“只跑出一半效率”。

### 单条链路的演进

NVLink 是 GPU 之间的高带宽、低延迟、无损互连，内置链路级检错与重传机制确保数据无损送达[[2]](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)。从第三代（A100）到第四代（H100），每条链路每方向的有效带宽同样是 25 GB/s，但第四代把每方向所需差分线对从 4 对压缩到 2 对[[2]](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)——在封装引脚预算相近的前提下，单卡可以塞进更多条链路。

### 各代每卡总带宽与每方向口径

早期的 P100（NVLink 1，4 条链路）与 V100（NVLink 2，6 条链路）单卡双向总带宽分别为 160 GB/s 与 300 GB/s；A100 扩展到 12 条第三代链路，每条双向 50 GB/s，单卡合计 600 GB/s 双向[[10]](https://docs.nvidia.com/cuda/ampere-tuning-guide/index.html)；H100 进一步增至 18 条第四代链路，合计 900 GB/s 双向，较上一代提升 1.5 倍[[2]](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)。汇总 NVIDIA NVLink 产品页与 `common/specs.py` 对齐的各代规格[[3]](https://www.nvidia.com/en-us/data-center/nvlink/)：

| 代际 | 代表 GPU | 单链路每方向 | 每卡链路数 | 每卡总带宽（双向合计） | 每卡每方向带宽（预算 / `busbw` 对标） | 备注 |
|---|---|---|---|---|---|---|
| NVLink 1 | P100 | 20 GB/s | 4 | 160 GB/s | 80 GB/s | 初代点对点互连 |
| NVLink 2 | V100 | 25 GB/s | 6 | 300 GB/s | 150 GB/s | 8 卡常配 Cube-Mesh 或首代 NVSwitch |
| NVLink 3 | A100 | 25 GB/s | 12 | 600 GB/s | 300 GB/s | 4 差分对/方向/链路 |
| NVLink 4 | H100 | 25 GB/s | 18 | 900 GB/s | 450 GB/s | 2 差分对/方向/链路 |
| NVLink 5 | Blackwell（B200） | 50 GB/s | 18 | 1,800 GB/s | 900 GB/s | 单链路速率翻倍 |
| NVLink 6 | Vera Rubin | 41.7 GB/s | 36 | 3,000 GB/s | 1,500 GB/s | 官网标注为初步规格，可能调整 |

表中“每卡每方向带宽”（双向总带宽除以 2）才是做通信预算和验收的基准：A100 看 300 GB/s，H100 看 450 GB/s，B200 看 900 GB/s。每次在报表、容量评估或性能评审里写带宽，都应显式注明“每方向”还是“双向合计”，避免把 900 GB/s 当单向天花板制造虚假的性能缺口。

![NVLink 各代每卡带宽：厂商数字是双向，预算用每方向](assets/13-nvlink/fig-03.svg)

## 第 3 章 · NVSwitch：让八张卡两两全速互连

一张 H100 有 18 条 NVLink 链路。如果机箱里没有交换芯片、要把 8 张卡两两直接互联，每张卡的 18 条链路分摊给另外 7 张卡时，任意两卡之间最多只分到 2–3 条链路，单对卡间带宽上限仅 50–75 GB/s（还不及整卡 450 GB/s 能力的六分之一）。NVSwitch 把所有 GPU 的 NVLink 链路集中接入交换芯片，构成无阻塞的全互联网络，使任意两张卡之间都能打满各自的全部 NVLink 带宽[[9]](https://docs.nvidia.com/datacenter/tesla/fabric-manager-user-guide/index.html)。

### 交换芯片规格与整机聚合口径

H100 配套的第三代 NVSwitch 单颗拥有 64 个 NVLink 4 端口，总交换吞吐达 13.6 Tbit/s（上一代为 7.2 Tbit/s）[[2]](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)。对照两代 DGX 整机规格书：

- **DGX H100**：配备 4 颗 NVSwitch，每张 H100 的 18 条链路均匀分接到 4 颗交换芯片，提供每卡 900 GB/s 的全互联双向带宽[[4]](https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html)，8 卡聚合为 $`8 \times 900\;\text{GB/s} = 7.2\;\text{TB/s}`$[[3]](https://www.nvidia.com/en-us/data-center/nvlink/)；
- **DGX B200**：配备 2 颗第五代 NVSwitch，8 卡聚合带宽翻倍至 $`8 \times 1800\;\text{GB/s} = 14.4\;\text{TB/s}`$[[5]](https://docs.nvidia.com/dgx/dgxb200-user-guide/introduction-to-dgxb200.html)[[3]](https://www.nvidia.com/en-us/data-center/nvlink/)。

理解交换结构能省去一类常见的无效折腾：在带 NVSwitch 的 HGX/DGX 底座上，所有卡对经过的交换跳数和链路数完全对称，不存在“编号相邻的 GPU0–GPU1 比 GPU0–GPU7 更快”的现象；只有在无交换芯片的桥接卡、双路 4+4 混合底座或纯 PCIe 机器上，张量并行组才必须严格按物理拓扑邻近性划分。判断有没有交换芯片，先看第 4 章的 `topo -m` 矩阵。

### 交换芯片内的组播与网内规约（SHARP）

传统环形 all-reduce 需要把数据经由 GPU 显存和 SM 反复转发与累加，不仅消耗双倍链路流量，还会吃掉一部分 SM 算力周期。第三代 NVSwitch 在转发之外新增了硬件集合通信引擎：支持片上组播与 NVIDIA SHARP 网内规约，直接加速 `all_gather`、`reduce_scatter` 与广播原子操作[[2]](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)。各张 GPU 只需把本卡分片发进交换芯片，规约计算直接在交换芯片内部完成并硬件组播回全部参与卡，官方给出的收益是最高 2 倍集合通信吞吐提升，同时大幅压低中小消息延迟并释放宝贵的 SM 算力[[2]](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)。NCCL 中对应开关叫 NVLS，其启用条件与静默关闭陷阱在第 8 章详述。

![NVSwitch：任意两卡都用满自己的 NVLink](assets/13-nvlink/fig-04.svg)

## 第 4 章 · 读 `topo -m`：先确认每对卡走的是什么路

规格书说的是出厂设计，机器实际连通状态必须上机核对。`nvidia-smi topo -m` 打印全机 GPU 与网卡两两之间的连接符号矩阵，并附带每张 GPU 的 CPU 与 NUMA 亲和性[[6]](https://docs.nvidia.com/deploy/nvidia-smi/index.html)。

### 矩阵里的连接符号

对角线上的 `X` 代表设备自身；其余格子按由快到慢排列为六种连接符号[[6]](https://docs.nvidia.com/deploy/nvidia-smi/index.html)：

| 标记 | `nvidia-smi` 文档的含义 | 对机内卡间通信的影响 |
|---|---|---|
| `NV#` | 经过 `#` 条绑定在一起的 NVLink（如 `NV12`、`NV18`） | 最快；`#` 越大带宽越高 |
| `PIX` | 最多经过一个 PCIe 交换芯片 | 退回 PCIe 带宽，不过 CPU |
| `PXB` | 经过多个 PCIe 交换芯片，不经过 PCIe 主桥 | PCIe 带宽，跳数增加 |
| `PHB` | 经过 PCIe 和一个 PCIe 主桥（通常为 CPU 根复合体） | 流量进入 CPU |
| `NODE` | 经过 PCIe 和同一 NUMA 节点内主桥间互连 | 同一 CPU 内跨主桥 |
| `SYS` | 经过 PCIe 和跨 NUMA 节点的 SMP 互连（QPI/UPI/xGMI） | 跨 CPU，带宽最低且延迟最高 |

在 HGX/DGX 8 卡机上，所有 GPU-GPU 交叉格都应统一是 `NV#`（例如 H100 全互联为 `NV18`）；一旦任何一对 GPU 掉出 `NV#` 变成 `PIX`/`PHB`/`SYS`，或者 `#` 数值比同机其他卡对少，说明已有链路故障、降级或机型本身并非全互联。

### 补查链路在线状态、误码计数与 P2P 权限

`topo -m` 展示的是逻辑连接类型，单条物理链路是否在线、单链路速率是否满血以及是否正在频繁发生链路重传，需要再配合两条 `nvidia-smi` 命令逐卡核对[[6]](https://docs.nvidia.com/deploy/nvidia-smi/index.html)：
- **`nvidia-smi nvlink -s`**：逐条打印每张 GPU 全部 NVLink 通道（例如 H100 为 Link 0..17）的在线状态与当前协商速率，一眼揪出掉线或降速通道；
- **`nvidia-smi nvlink -e`**：检查各条链路的 CRC 误码、重放（Replay）与恢复（Recovery）计数——即使链路名义上仍显示 Active，若重放计数在业务运行期间持续飙升，有效带宽也会显著抖动并最终演变为 Xid 故障。

不能只在新机上架时跑一次 `topo -m` 就收工：运行期个别 NVLink 通道可能因硬件退化掉线，导致 `#` 缩小甚至整卡退回 PCIe，作业只表现为无声变慢。应当把 `topo -m`、`nvlink -s` 与 `nvlink -e` 同基线矩阵比对，纳入节点例行健康巡检。

在应用编程侧，NVLink 对 CUDA 内存访问是透明的：只要两张卡之间存在 NVLink，点对点拷贝与访存会自动走 NVLink 而非 PCIe；但前提是程序先通过 `cudaDeviceCanAccessPeer()` 确认可达并调用 `cudaDeviceEnablePeerAccess()` 开启点对点访问[[10]](https://docs.nvidia.com/cuda/ampere-tuning-guide/index.html)。

![topo -m：GPU 之间应该全是 NV#](assets/13-nvlink/fig-05.svg)

## 第 5 章 · PCIe 回退：环上一跳慢，整个环都慢

一旦机器里只有部分卡对走 NVLink、其余卡对走 PCIe 或跨 NUMA `SYS`，或者被错误的环境变量关掉了 P2P，集合通信性能会呈断崖式下跌。

### 一跳慢链路如何拖垮整个环形 All-Reduce

设环上共有 $`n`$ 张卡、消息大小为 $`S`$、环上**最慢一跳**的每方向带宽为 $`B`$、每步固定延迟为 $`\alpha`$，则 $`n`$ 卡环形 all-reduce 需要经历 $`2(n-1)`$ 步（$`n-1`$ 步 reduce-scatter 加 $`n-1`$ 步 all-gather），总耗时满足：

$$t_{\text{ring}} = \frac{2(n - 1)}{n} \cdot \frac{S}{B} + 2(n - 1)\alpha$$

因为每步所有卡同步推进，整条环只能迁就最慢的那一跳。用 [`../13-nvlink/sim_nvlink.py`](../13-nvlink/sim_nvlink.py) 分别跑一遍全 NVLink 4、混入一跳 PCIe Gen5 的环形模型，再解析混合拓扑样例 [`topo_sample_8gpu_hybrid.txt`](../13-nvlink/topo_sample_8gpu_hybrid.txt)：

```bash
python3 ../13-nvlink/sim_nvlink.py ring --gen nvlink4 --n 8
python3 ../13-nvlink/sim_nvlink.py ring --n 8 --slowest pcie5 --alpha-us 5 --msg 1e8
python3 ../13-nvlink/sim_nvlink.py topo-parse ../13-nvlink/topo_sample_8gpu_hybrid.txt
```

```text
# 1) 全 NVLink 4（450 GB/s 每方向，1 GB 消息，忽略延迟）
 GPUs      size     algbw     busbw        time  busbw/B
    8    1.0 GB     257.1     450.0     3889 us  100.0%

# 2) 环上仅一跳退回 PCIe Gen5 x16（63.015 GB/s，100 MB 消息，alpha=5 us/step）
 GPUs      size     algbw     busbw        time  busbw/B
    8  100.0 MB      35.1      61.5     2847 us   97.5%

# 3) 混合拓扑解析（GPU0..3 与 GPU4..7 各自 NV18，跨组经 SYS）
NV18     NVLink 直连 / NVSwitch（NV#）            24    42.9%
SYS      跨 NUMA 节点（QPI/UPI/xGMI）              32    57.1%
  ⚠ 混合拓扑：24 对走 NVLink，其余 32 对经 PCIe/SYS；
    跨组 8 卡环形 all-reduce 将被最慢一跳拖低到 PCIe/SYS 量级。
```

环上只要混入一跳 PCIe Gen5，8 卡 `busbw` 就从 450 GB/s 暴跌到约 61.5 GB/s（降到约七分之一）。真实 NCCL 会根据拓扑尽量挑选少跨慢链路的环路和树形路径，但只要并非全互联，跨组流量依然会被慢链路卡住——若机器本身是两组 4 卡 NVLink 经 `SYS` 相连，高频张量并行就应控制在 4 卡组内，不要硬跨成 8 卡。

### 别让排查环境变量残留在生产配置里

NCCL 直接在 GPU 间通过 CUDA 做点对点传输（走 NVLink 或 PCIe），由两个常用环境变量控制[[7]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)：

- **`NCCL_P2P_LEVEL`**：规定允许走 P2P 的最大拓扑距离，取值直接对应 `topo -m` 符号——`NVL`（仅 NVLink）、`PIX`、`PXB`、`PHB`、`SYS`，以及 `LOC`（从不使用 P2P）；不设时由 NCCL 自动选择[[7]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)。
- **`NCCL_P2P_DISABLE`**：设为 `1` 时彻底关闭 GPU 间直接通信，强制经主机内存中转[[7]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)。

这两个变量只应用于故障定位对照，绝不能长期留在训练脚本或镜像默认环境里。排障结束后忘了清掉 `NCCL_P2P_DISABLE=1` 或 `NCCL_P2P_LEVEL=LOC`，就会出现“8 卡 NVSwitch 机器全链路正常、all-reduce 却永远只有几十 GB/s”的乌龙；生产作业启动前应检查进程环境并抽查 `NCCL_DEBUG=INFO` 日志确认走的是 P2P/NVLink 通道。

![环上一跳 PCIe：8 卡 busbw 从 450 掉到 61.5 GB/s](assets/13-nvlink/fig-06.svg)

## 第 6 章 · 测带宽：`nvbandwidth` 测链路，`nccl-tests` 测集合通信

`topo -m` 看的是连接关系，实际有效带宽必须靠实测验收。单机卡间验收由两个工具分工协作：`nvbandwidth` 测每对卡之间的原始点对点带宽，`nccl-tests` 测真实集合通信吞吐。

### `nvbandwidth`：逐对排查卡间拷贝

`nvbandwidth` 是 NVIDIA 官方维护的带宽基准工具，提供两类拷贝实现[[11]](https://github.com/NVIDIA/nvbandwidth)：
- **CE 拷贝**：调用 `cudaMemcpy` 接口，由硬件拷贝引擎（Copy Engine）执行，不占用 SM 算力，贴近数据搬运或异步流水中的显存拷贝场景；
- **SM 拷贝**：启动专用拷贝 kernel，由 SM 线程直接读写对端显存（Load/Store 语义），更贴近 NCCL 在 NVLink 上通过 SM 搬运与规约数据的真实路径。

同一对卡上 CE 与 SM 测出的数值常常不同（高代际 NVLink 上 SM 拷贝往往更能打满多条并发链路，而单 CE 引擎可能受单个 DMA 队列上限约束），留档基线时必须同时写明测试名（如 `device_to_device_memcpy_read_ce` 还是 `device_to_device_memcpy_read_sm`）和缓冲区大小。运行 `device_to_device` 套件会直接输出完整的 8×8 卡对带宽矩阵，与 `topo -m` 一一对应——凡是同为 `NV18` 的卡对，带宽应当高度均匀；如果矩阵里某一行、某一列或某一对格子明显偏低，就立刻把排查范围锁死到那张卡或对应的 Access NVLink 通道。

### `nccl-tests`：区分小消息延迟与大消息带宽

实际训练跑的是集合通信，因此上线前必须跑 `nccl-tests`（如 `all_reduce_perf`、`all_gather_perf`、`reduce_scatter_perf`）。它在指数递增的消息大小区间内循环测量，同时输出 out-of-place 与 in-place 的平均耗时、`algbw` 和 `busbw`[[8]](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md)。必须注意消息区间的物理含义[[8]](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md)：
- **小消息（如几 KiB 到 64 MiB 以下）**：耗时由软件发射、同步与每跳固定延迟 $`2(n-1)\alpha`$ 主导，算出的 `busbw` 远低于链路峰值，这一区间只用来观测延迟与 NVLS / Tree 算法对小包的收益，绝不能拿来判定链路降速；
- **大消息（如 256 MiB 至 1 GiB 及以上）**：固定延迟占比退居次席，耗时与消息大小近似成正比，此时看到的 `busbw` 才真正反映链路稳态带宽。

除了把单机 `all_reduce_perf` 日志存成基线，在排查“带宽低了一截但不像退回 PCIe”的问题时，还应把 `NCCL_DEBUG=INFO` 与 `NCCL_DEBUG_SUBSYS=INIT,GRAPH` 打开跑一次单档位（如 `-b 256M -e 256M`），重点核对三行信息：NCCL 选中的通道数（`nChannels`）、每条环路走的是 `P2P/NVLink` 还是 `SHM`（主机共享内存），以及是否启用了 NVLS。

```bash
# 1. 点对点卡间矩阵测试（区分 CE 拷贝引擎与 SM kernel 两种路径）
nvbandwidth -p device_to_device

# 2. 单机 8 卡 all_reduce 扫描（8 MiB 到 1 GiB，记录完整列格式供自动化验收）
./build/all_reduce_perf -b 8M -e 1G -f 2 -g 8 | tee all_reduce_8gpu.log

# 3. 排查回退或 NVLS 状态时附加日志开关（不要在测峰值带宽时长期开 INFO 刷屏）
NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,GRAPH ./build/all_reduce_perf -b 256M -e 256M -g 8
```

![两个工具分工：nvbandwidth 测卡对，nccl-tests 测集合通信](assets/13-nvlink/fig-07.svg)

## 第 7 章 · `algbw` 与 `busbw`：哪个数该和硬件比

`nccl-tests` 每一行同时给出 `algbw` 和 `busbw`。拿错数字对标硬件上限，是单机验收里最高频的误判之一。

### 两个指标的推导与换算

按照 `nccl-tests` 官方性能说明[[8]](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md)：
- **算法带宽（`algbw`）**：直接用消息字节数除以耗时，即 $`\text{algbw} = S / t`$。它用来反推业务里一次大小为 $`S`$ 的集合通信大概要花多久，但它的理论上限会随 rank 数 $`n`$ 变化，不能直接拿去和单卡链路带宽比较。
- **总线带宽（`busbw`）**：在 `algbw` 上乘一个与算法对应的修正因子，消除 rank 数影响，使其直接反映瓶颈硬件的每方向带宽（可能是 NVLink、PCIe、UPI 或跨机网卡）。

以 $`n`$ 卡 all-reduce 为例：每个数据元素需要完成 $`n - 1`$ 次归约加法和 $`n`$ 次结果写回，合计在网络上传输 $`2(n - 1)`$ 份分片；每个 rank 对外每方向带宽为 $`B`$ 时，无延迟下的最短时间为 $`t = \frac{2(n - 1)}{n} \cdot \frac{S}{B}`$，整理即得：

$$\text{algbw} = \frac{S}{t}, \qquad \text{busbw}_{\text{allreduce}} = \text{algbw} \times \frac{2(n - 1)}{n}$$

其他常见集合通信的修正因子同源推导如下[[8]](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md)：
- **`reduce_scatter` / `all_gather` / `all_to_all`**：修正因子为 $`(n - 1) / n`$；
- **`broadcast` / `reduce`**：修正因子为 $`1`$。

### 8 卡 H100 实例与自动化日志验收

在 8 卡 H100（NVSwitch 全互联，每方向上限 $`B = 450\;\text{GB/s}`$）上，all-reduce 修正因子为 $`2 \times 7 / 8 = 1.75`$，因此：
- **`busbw` 理论上限** = $`450\;\text{GB/s}`$；
- **`algbw` 理论上限** = $`450 / 1.75 \approx 257.1\;\text{GB/s}`$。

如果拿 `algbw = 218.8 GB/s` 直接除以 450 GB/s，就会得出“效率只有 48.6%”的荒谬结论，而且卡数越多算出来的效率越低。正确做法是一律拿大消息的 `busbw` 和每方向天花板 450 GB/s 比（同时和同型号健康机型的实测基线比）。用 [`../13-nvlink/sim_nccl_check.py`](../13-nvlink/sim_nccl_check.py) 解析真实列格式的合成样例 [`nccl_test_h100_8gpu_good.log`](../13-nvlink/nccl_test_h100_8gpu_good.log)（注：样例标注为 `SYNTHETIC FIXTURE`，用于演示解析与验收逻辑，非真机实测）：

```bash
python3 ../13-nvlink/sim_nccl_check.py parse ../13-nvlink/nccl_test_h100_8gpu_good.log
```

```text
检测到 GPU rank 数：8
对标每方向天花板（nvlink4，8 卡）：450 GB/s

      size   time(us)     algbw     busbw       效率         判定
----------------------------------------------------------------
     8 MiB       89.5     93.73    164.03    36.5%  FAIL(小消息)
    64 MiB      365.4    183.66    321.40    71.4%  WARN(小消息)
   256 MiB     1289.0    208.25    364.44    81.0%       PASS
   1.0 GiB     4908.3    218.76    382.83    85.1%       PASS

大消息（>= 256 MiB）验收总结：
  结果：2 PASS，0 WARN，0 FAIL | busbw 范围：364.44 - 382.83 GB/s
  ✓ PASS：大消息 busbw 达到每方向天花板 80% 以上（仓库约定线，生产请替换为同机型基线）。
```

可以看到，即便在健康节点上，8 MiB 和 64 MiB 因为固定延迟占比高、效率也只有 36.5% 与 71.4%；真正的带宽验收应看 256 MiB 及以上档位，且仓库默认的 80%/50% 仅作演示约定线，生产上线必须换成同机型的真机实测基线。对照同一目录里的退化合成样例 [`nccl_test_h100_8gpu_pcie_hybrid.log`](../13-nvlink/nccl_test_h100_8gpu_pcie_hybrid.log)，当环上哪怕只有一跳退回 PCIe Gen5 x16 时，1.0 GiB 档位的 `algbw` 从 218.76 GB/s 跌到 29.94 GB/s、`busbw` 从 382.83 GB/s 暴跌至 52.40 GB/s（仅占 450 GB/s 上限的 11.6%），一眼就能判定发生了跨组退回或 P2P 失效，顺着第 4、5、8 章的三步排查顺序即可快速定位根因。

![8 卡 H100 all-reduce：busbw 和 450 比，algbw 上限只有 257](assets/13-nvlink/fig-08.svg)

## 第 8 章 · Fabric Manager 与 NVLS：NVSwitch 机器多出来的两件事

不带交换芯片的 PCIe 直连或 NVLink 桥接机器，装好驱动即可使用 NVLink。带 NVSwitch 的 HGX/DGX 节点额外多了两个必须盯紧的组件：系统守护进程 **Fabric Manager（FM）**，以及硬件网内规约加速 **NVLS**。前者没就绪时作业直接报初始化失败，后者被静默关闭时作业能跑但白丢一截带宽。

### Fabric Manager：服务就绪与单卡 Fabric 注册

Fabric Manager 配合 NVSwitch 驱动完成交换网络的初始化、路由配置与运行期健康管理[[9]](https://docs.nvidia.com/datacenter/tesla/fabric-manager-user-guide/index.html)。它以 `nvidia-fabricmanager` 系统服务运行（B200/B300 起安装包还附带 NVLSM 依赖）[[9]](https://docs.nvidia.com/datacenter/tesla/fabric-manager-user-guide/index.html)。若 FM 尚未完成初始化就启动 CUDA 进程，CUDA 会直接报错 `cudaErrorSystemNotReady`[[9]](https://docs.nvidia.com/datacenter/tesla/fabric-manager-user-guide/index.html)。

从 H100 一代起，物理层 NVLink 链路改由 GPU 与 NVSwitch 硬件自主训练，但**链路训练成功并不等于 GPU 已加入 NVLink fabric**——每张 GPU 仍必须向 fabric 完成注册，注册失败的卡会直接丧失 NVLink 点对点能力[[9]](https://docs.nvidia.com/datacenter/tesla/fabric-manager-user-guide/index.html)。因此只看 `nvidia-smi nvlink -s` 全部 Active 远远不够，节点就绪探针必须同时核对 `Fabric State`：

```bash
# 1. 核对 Fabric Manager 服务状态（切勿在有业务运行时随意重启 FM）
sudo systemctl status nvidia-fabricmanager --no-pager

# 2. 逐卡确认 Fabric 注册完成（须全部为 Completed + Success）
nvidia-smi -q -i 0 | grep -i -A 2 Fabric
# 注册中    Fabric State : In Progress   Status : N/A
# 注册成功  Fabric State : Completed     Status : Success
```

围绕 FM 有三条运维硬约束必须记牢[[9]](https://docs.nvidia.com/datacenter/tesla/fabric-manager-user-guide/index.html)：
1. **驱动与 FM 版本严格匹配**：HGX H100 最低需 R525 系列，HGX B200/B300 最低需 R570 系列，且 FM 安装包的主次版本号必须与宿主机 NVIDIA 驱动严格一致——只升级驱动忘了同步升 FM，节点重启后服务会直接起不来；
2. **严禁在线随手重启 FM**：停止 FM 会清空当前维护的 fabric 路由与状态，重新启动后必须把整个 NVLink fabric 内的全部 GPU 重置一遍才能恢复可用，等价于打断整机所有在跑训练与推理进程；
3. **高可用降级策略与 Access NVLink 故障**：FM 提供多档高可用降级模式，当个别 GPU、NVSwitch 芯片或 GPU 与 NVSwitch 之间的连接（文档称为 Access NVLink 故障）失效时，可按预设策略自动隔离故障域并让剩余健康卡继续工作，或整机下线报修。集群平台侧在发现 `Fabric State` 异常或 Access NVLink 降级事件时，应第一时间将该节点打污点（cordon）移出调度池，避免把 8 卡训练任务派到半残节点上拖垮整组作业。

![NVSwitch 机器：作业之前先确认 fabric 就绪](assets/13-nvlink/fig-09.svg)

### NVLS（NVLink SHARP）：为什么会悄悄关掉

NCCL 通过 `NVLS` 调用第三代及以上 NVSwitch 的硬件组播与 SHARP 网内规约能力（要求 NVLink 4+ 交换系统与 Hopper 及以后 GPU）[[2]](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)[[7]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)。环境变量 `NCCL_NVLS_ENABLE` 默认取值为 `2`（自动检测，不支持时静默回退而不报错）[[7]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)。

最容易踩的一个暗坑是：**同一个 communicator 里如果有多个 rank 共用同一块 GPU，NVLS 会不兼容并在默认值 `2` 下被静默关闭**[[7]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)。一旦发现 H100/B200 节点上的大消息或中小消息集合通信性能比同机型基线低了一大截，除排查物理链路外，务必打开 `NCCL_DEBUG=INFO` 检查日志中是否启用了 NVLS，并确认是否存在同卡多 rank 部署。

## 第 9 章 · NVLink 域的边界：8 卡、72 卡和 256 卡

NVLink 域是指彼此之间能够直接通过 NVLink 寻址和高速互访的 GPU 集合。域内走数百至上千 GB/s 的 NVLink，跨域则要落回挂在 PCIe 上的网卡网络。域的规模直接决定了张量并行、专家并行这类高频通信维度能铺多宽。

### 三种公开架构规模

汇总 NVIDIA 产品页、Hopper 技术博客与 GB300 NVL72 规格书中的三档 NVLink 域规模[[2]](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)[[3]](https://www.nvidia.com/en-us/data-center/nvlink/)[[12]](https://www.nvidia.com/en-us/data-center/gb300-nvl72/)：

| 系统形态 | 域内 GPU 数 | 每卡 NVLink（双向） | 域聚合带宽（厂商峰值口径） |
|---|---|---|---|
| HGX / DGX H100 | 8 | 900 GB/s | 7.2 TB/s |
| H100 + NVLink Switch System | 最多 256（32 节点，2:1 收敛胖树） | 900 GB/s | 57.6 TB/s（all-to-all） |
| NVLink 5 NVL72（如 GB200 / GB300 NVL72） | 72（配 36 颗 Grace CPU） | 1,800 GB/s | 130 TB/s |
| NVLink 6 NVL72（初步规格） | 72 | 3,000 GB/s | 216 TB/s |

使用聚合数字时要格外清醒：NVL72 的 130 TB/s 是整柜 72 张卡双向带宽的加总（$`72 \times 1800\;\text{GB/s} \approx 129.6\;\text{TB/s}`$），不是单张 GPU 能拿到的通信带宽。估算单卡通信时间永远用“每卡每方向”数字（Blackwell 为 900 GB/s），聚合带宽只用于横向对比系统总交换能力。

![NVLink 域：8 卡、72 卡、最多 256 卡](assets/13-nvlink/fig-10.svg)

### 域边界怎样约束并行切分

域内与域外的带宽落差接近一个数量级：8 卡 H100 单卡每方向 NVLink 带宽达 450 GB/s，而 PCIe Gen5 x16 只有约 63 GB/s[[1]](https://en.wikipedia.org/wiki/PCI_Express)，单张 400 Gb/s InfiniBand 网卡有效带宽更是只有约 50 GB/s。拿大语言模型训练里的张量并行（TP）算一笔账就很直观：每一层 Transformer 的前向和反向都要各做两次紧耦合的 all-reduce / reduce-scatter + all-gather，计算几乎无法完全遮盖这段同步通信。把 TP=8 关在一台 8 卡 HGX H100 的 NVLink 域内，每张卡享受 450 GB/s 每方向全互联；一旦强行跨两台 8 卡机器做 TP=16，跨机那一跳立刻掉到网卡带宽量级，通信耗时暴涨近一个数量级，整条流水线随之被跨机同步拖死。

因此设计分布式并行拓扑的铁律非常清晰：**通信频率最高、最难与计算重叠的维度（主要是张量并行 TP，以及 MoE 模型高频全互联的专家并行 EP）必须优先关在一个 NVLink 域内**；跨出 NVLink 域的维度则留给通信粒度大、可与反向计算异步重叠的数据并行（DP/ZeRO）或仅在阶段边界做点对点传递的流水线并行（PP）。这也正是传统 8 卡节点上 TP 通常止步于 8，而机柜级 NVL72 把单域从 8 卡扩到 72 卡、把 TP 和大规模 EP 完整装进同一张 NVLink 交换网的根本驱动力（并行切分详见 [GPU-21](./21-train-parallel.md)，机柜级 NVL72 硬件与调优详见 [GPU-27](./27-nvl72.md)）。

## 第 10 章 · 上线前核对清单、代码练习与自测

### 核对清单

| 检查项 | 怎样查 | 通过的标志 |
|---|---|---|
| 带宽口径统一 | 厂商双向数除以 2 得每卡每方向（第 2 章） | 预算、脚本与验收报表一律标明每方向口径 |
| 拓扑符合机型 | `nvidia-smi topo -m` 对照机型基线（第 4 章） | NVSwitch 节点 GPU 间全为 `NV#`，无 `SYS`/`PHB` |
| 链路全部在线 | `nvidia-smi nvlink -s`（第 4 章） | 每卡在线链路数与单链路速率完整无降级 |
| NCCL 未被变量强制回退 | 检查进程环境及 `NCCL_DEBUG=INFO` 日志（第 5 章） | 无残留 `NCCL_P2P_DISABLE` / `NCCL_P2P_LEVEL=LOC` |
| 点对点卡对均匀 | `nvbandwidth -p device_to_device`（第 6 章） | 同类卡对的 CE/SM 带宽高度一致，无拖尾卡 |
| 集合通信大消息达标 | `all_reduce_perf` >= 256 MiB 档位 `busbw`（第 7 章） | 贴近同机型实测基线（H100 理论天花板 450 GB/s） |
| Fabric Manager 与单卡注册就绪 | `systemctl status nvidia-fabricmanager` + `nvidia-smi -q \| grep -A2 Fabric`（第 8 章） | 服务运行正常，8 张卡全部 `Completed` / `Success` |
| NVLS 正常启用 | `NCCL_DEBUG=INFO` 日志；排查同卡多 rank（第 8 章） | Hopper/Blackwell NVSwitch 节点日志确认 NVLS 开启 |
| 高频并行维度留在域内 | 核对 TP/EP 规模与机器 NVLink 域大小（第 9 章） | 8 卡机 TP <= 8，不把高频同步拉到域外网卡 |

### 代码练习

进入 [`../13-nvlink/`](../13-nvlink/)，以下练习只需 Python 3.9+ 标准库即可直接运行：

1. **核对各代 NVLink 双向与每方向口径**：运行 `python3 sim_nvlink.py specs`，核对 NVLink 3/4/5/6 的每卡每方向上限（300 / 450 / 900 / 1500 GB/s，其中 NVLink 6 与 `common/specs.py` 同步并标注为初步规格）。
2. **模拟一跳 PCIe 对 8 卡环形 All-Reduce 的拖累**：先运行 `python3 sim_nvlink.py ring --gen nvlink4 --n 8` 核对 8 卡 `algbw = 257.1 GB/s`、`busbw = 450.0 GB/s`；再加 `--slowest pcie5 --alpha-us 5 --msg 1e8` 观察 `busbw` 如何断崖跌至 61.5 GB/s，并改变 `--msg`（如 `1e6` vs `1e9`）感受小消息延迟主导与大消息带宽主导的分界。
3. **解析真实 `topo -m` 符号矩阵并判定混合拓扑风险**：依次运行 `python3 sim_nvlink.py topo-parse topo_sample_8gpu_nvswitch.txt` 与 `python3 sim_nvlink.py topo-parse topo_sample_8gpu_hybrid.txt`，对比全 `NV18`（56/56）与混合 `NV18 + SYS`（24/56）的拓扑诊断结果。
4. **用真实列格式日志演练 `nccl-tests` 自动验收并跑通单测**：运行 `python3 sim_nccl_check.py threshold`，再分别解析 `nccl_test_h100_8gpu_good.log` 与 `nccl_test_h100_8gpu_pcie_hybrid.log` 两份合成样例，观察小消息与大消息（>= 256 MiB）的不同判读逻辑；最后执行 `python3 test_nvlink.py` 确认全部 9 条单元测试通过。

### 自测题

**1. NVIDIA 标称 H100 的 NVLink 为 900 GB/s。做通信时间估算和对标 `busbw` 时该用多少？为什么？**

答：用 **450 GB/s**。900 GB/s 是 18 条 NVLink 4 链路两个方向加起来的双向合计（每条双向 50 GB/s），每方向只有一半即 450 GB/s[[2]](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)。环形 all-reduce 中每张卡同时发和收，单方向带宽才是瓶颈上限。

**2. 8 卡 H100 跑 all-reduce，`nccl-tests` 报 `algbw = 218.8 GB/s`、`busbw = 382.8 GB/s`。和硬件天花板比该用哪个数？达到上限的多少？**

答：用 **`busbw`（382.8 GB/s）** 和每方向天花板 450 GB/s 比较，约达到理论上限的 $`382.8 / 450 \approx 85.1\%`$[[8]](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md)。`algbw` 受因子 $`2(n-1)/n = 1.75`$ 影响，8 卡上限只有约 257.1 GB/s，只用来估算单次集合通信耗时。

**3. `nvidia-smi topo -m` 里两块卡之间是 `SYS`，这对 NCCL 意味着什么？`NCCL_P2P_LEVEL` 设成什么值会让它们不走 P2P？**

答：`SYS` 表示两卡之间的流量必须走 PCIe 并跨越 CPU NUMA 互连（QPI/UPI/xGMI）[[6]](https://docs.nvidia.com/deploy/nvidia-smi/index.html)。只要 `NCCL_P2P_LEVEL` 设在比 `SYS` 更近的级别（`LOC`、`NVL`、`PIX`、`PXB`、`PHB` 中任意一个），NCCL 就不会在这两卡间走 P2P，而改经主机内存中转[[7]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)。

**4. 一台 HGX H100 刚开机，作业立刻报 `cudaErrorSystemNotReady`。最可能是什么没就绪？怎样确认？**

答：最可能是 Fabric Manager 未启动或尚未完成 fabric 初始化与单卡注册[[9]](https://docs.nvidia.com/datacenter/tesla/fabric-manager-user-guide/index.html)。用 `systemctl status nvidia-fabricmanager` 检查服务状态，并逐卡执行 `nvidia-smi -q -i <id> | grep -i -A 2 Fabric` 确认全部处于 `Fabric State : Completed` 且 `Status : Success`。

**5. 为什么在线停掉 `nvidia-fabricmanager` 是一件代价很大的事？**

答：停止 FM 会丢失当前维护的 fabric 状态，重新拉起后必须把整个 NVLink fabric 里的所有 GPU 全部重置一遍才能恢复可用[[9]](https://docs.nvidia.com/datacenter/tesla/fabric-manager-user-guide/index.html)，等同于打断整机全部在跑作业。

**6. NVL72 的 130 TB/s 和每卡 1,800 GB/s 是什么关系？估算张量并行的通信时间时该用哪个？**

答：130 TB/s 是整柜 72 张 Blackwell GPU 双向 NVLink 带宽的聚合总和（$`72 \times 1.8\;\text{TB/s} \approx 129.6\;\text{TB/s}`$）[[3]](https://www.nvidia.com/en-us/data-center/nvlink/)。估算单卡张量并行通信时间时必须用每卡每方向带宽 **900 GB/s**（即 1,800 GB/s 除以 2），聚合带宽只用于衡量整柜交换规模。

### 下一步

到这里，单卡、显存、多卡互连的天花板与验收路径都已建立。下一个问题是作业实际跑起来时，时间究竟花在了算力、访存、主机搬运、通信还是空等上：怎样用 Nsight Systems、Nsight Compute 和 PyTorch Profiler 看清真实时间线，交给 GPU-14（[GPU-14｜单机｜性能分析与 Profiling](./14-profiling.md)）。

## 参考文献

按正文首次引用顺序编号，资料截至 2026 年 11 月中。

[1] Wikipedia, PCI Express [en.wikipedia.org/wiki/PCI_Express](https://en.wikipedia.org/wiki/PCI_Express)

[2] NVIDIA Technical Blog, NVIDIA Hopper Architecture In-Depth (2022) [developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)

[3] NVIDIA, NVLink and NVLink Switch [www.nvidia.com/en-us/data-center/nvlink/](https://www.nvidia.com/en-us/data-center/nvlink/)

[4] NVIDIA, DGX H100 User Guide: Introduction to the NVIDIA DGX H100 System [docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html](https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html)

[5] NVIDIA, DGX B200 User Guide: Introduction to the NVIDIA DGX B200 System [docs.nvidia.com/dgx/dgxb200-user-guide/introduction-to-dgxb200.html](https://docs.nvidia.com/dgx/dgxb200-user-guide/introduction-to-dgxb200.html)

[6] NVIDIA, nvidia-smi documentation [docs.nvidia.com/deploy/nvidia-smi/index.html](https://docs.nvidia.com/deploy/nvidia-smi/index.html)

[7] NVIDIA, NCCL User Guide: Environment Variables [docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)

[8] NVIDIA, nccl-tests: Performance reported by NCCL tests (PERFORMANCE.md) [github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md)

[9] NVIDIA, Fabric Manager User Guide [docs.nvidia.com/datacenter/tesla/fabric-manager-user-guide/index.html](https://docs.nvidia.com/datacenter/tesla/fabric-manager-user-guide/index.html)

[10] NVIDIA, NVIDIA Ampere GPU Architecture Tuning Guide [docs.nvidia.com/cuda/ampere-tuning-guide/index.html](https://docs.nvidia.com/cuda/ampere-tuning-guide/index.html)

[11] NVIDIA, nvbandwidth (GitHub) [github.com/NVIDIA/nvbandwidth](https://github.com/NVIDIA/nvbandwidth)

[12] NVIDIA, GB300 NVL72 [www.nvidia.com/en-us/data-center/gb300-nvl72/](https://www.nvidia.com/en-us/data-center/gb300-nvl72/)

---

[在 Colab 里跑本章 CPU 练习](https://colab.research.google.com/github/zyaochen/zero-to-gpu/blob/main/colab/13-nvlink.ipynb) · 上一章：[GPU-12｜系统｜MIG、MPS 与容器](./12-sharing.md) · [目录](./README.md) · 下一章：[GPU-14｜单机｜性能分析与 Profiling](./14-profiling.md)
