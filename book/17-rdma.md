# GPU-17｜集群｜RDMA 网络：InfiniBand、RoCE 与拥塞控制

> **这篇文档解决什么问题**：训练规模跨出单台 8 卡服务器后，集合通信必须穿过网卡与交换机。单卡单向网络带宽骤降为 NVLink 的九分之一，网络拓扑、哈希碰撞与拥塞控制还会把剩余带宽继续折损。本篇结合 DCQCN、微软大规模 RoCE 部署、Meta 与阿里巴巴训练网络实践、Llama 3 论文以及 NCCL 文档，拆解 RDMA 为何要求网络无丢包，逐层定位拓扑收敛比、ECMP 碰撞、PFC 暂停与拥塞控制带来的通信等待，并给出主机侧配置和从点对点到全集群的分层诊断方法。

**使用方式**：第 1、2 章确立跨机通信的硬件天花板，并对比 InfiniBand 与 RoCEv2 的实现机制；第 3 至 7 章逐项剖析网络中的等待来源（轨道拓扑与收敛比、ECMP 哈希、PFC、拥塞控制、自适应路由与 PXN）；第 8 章处理网卡与主机侧配置；第 9 章给出分层诊断顺序；第 10 章汇总核对清单、配套代码实验与自测题。

**代码**：配套模拟器与真机脚本位于 [../17-rdma/](../17-rdma/)，包含 `sim_fabric.py`、`sim_ecmp.py`、`sim_pfc.py` 及对应单元测试（仅需 Python 3.9+ 标准库），以及两台 RDMA 机器上可直接预检与执行的 `gpu_perftest_bw.sh`（基于 `ib_write_bw`，支持 GPUDirect RDMA 与 `DRY_RUN=1`）和 `show_gids.sh`。

**主线位置**：[GPU-00｜索引｜从 0 开始 GPU 优化：路线、章节与练习](./README.md) 建立了时间账 $`T = T_{\text{compute}} + W_{\text{mem}} + W_{\text{host}} + W_{\text{comm}} + W_{\text{idle}}`$。[GPU-13｜单机｜NVLink 与 NVSwitch](./13-nvlink.md) 拆解了机内通信，[GPU-16｜单机｜单机验收与调优](./16-node-burnin.md) 完成了单机交付把关。本篇专门处理跨机 $`W_{\text{comm}}`$ 中由网络织网与拥塞引入的等待；集合通信库如何在这张网上选算法、选协议以及排查挂死，交由下一篇 [GPU-18｜集群｜NCCL：算法、协议与挂死排查](./18-nccl.md)。

## 导读 · 先给结论

- **跨机这一跳窄了一个数量级**：H100 的 NVLink 单向带宽为 450 GB/s，而一块 400 Gb/s 网卡单向仅 50 GB/s，相差 9 倍（第 1 章）。[[1]](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)[[2]](https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html)
- **RDMA 建立在无丢包假设之上**：InfiniBand 依靠链路层逐跳信用流控，RoCEv2 依靠以太网 PFC 暂停帧；Llama 3 团队在两种网络上都调出了同等训练性能（第 2 章）。[[3]](https://conferences.sigcomm.org/sigcomm/2015/pdf/papers/p523.pdf)[[4]](https://arxiv.org/pdf/2407.21783)
- **收敛比只惩罚离开 leaf 的流量**：轨道对齐的 ring 几乎不离开 leaf，在 1:1 到 4:1 下均维持满速；all-to-all 大量跨 leaf，受收敛比打击极重（第 3 章）。[[5]](https://ennanzhai.github.io/pub/sigcomm24-hpn.pdf)[[4]](https://arxiv.org/pdf/2407.21783)
- **训练流量的熵太低，ECMP 天然吃亏**：少量大象流极易撞到同一条上行链路，16 流哈希到 8 上行时平均只剩理想值的 47.8%；Meta 通过多 QP 拆分加按 QP 哈希（E-ECMP）把 AllReduce 性能最多拉高了 40%（第 4 章）。[[6]](https://engineering.fb.com/2024/08/05/data-center-engineering/roce-network-distributed-ai-training-at-scale/)
- **PFC 按端口和优先级暂停，不区分流**：incast 场景下上游端口暂停会连带饿死无关的受害流，大规模集群还会遭遇死锁与暂停风暴（第 5 章）。[[3]](https://conferences.sigcomm.org/sigcomm/2015/pdf/papers/p523.pdf)[[7]](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/11/rdma_sigcomm2016.pdf)
- **拥塞控制没有放之四海皆准的参数**：DCQCN 靠交换机 ECN 标记和接收端 CNP 让发送端提前降速；但 Meta 升至 400G 后因固件差异停用了 DCQCN，改由接收端准入控制在途字节（第 6 章）。[[3]](https://conferences.sigcomm.org/sigcomm/2015/pdf/papers/p523.pdf)[[6]](https://engineering.fb.com/2024/08/05/data-center-engineering/roce-network-distributed-ai-training-at-scale/)
- **PXN 把跨轨道换轨留在机内 NVLink**：数据先经 NVLink 交给同机目标号 GPU，再由本轨道网卡发出，4:1 收敛下可将 all-to-all 每卡带宽从 13.1 GB/s 提至 20.6 GB/s（第 7 章）。[[8]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)

![跨机这一跳：上限由网卡定，等待来自网络和主机](assets/17-rdma/fig-01.svg)

**与系列其他文档的分工**：[GPU-11｜系统｜PCIe、NUMA 与 GPUDirect](./11-pcie-gdr.md) 剖析了 PCIe 拓扑与 GPUDirect RDMA 原理，本篇聚焦 NCCL 的选用条件与配置核对；[GPU-13｜单机｜NVLink 与 NVSwitch](./13-nvlink.md) 覆盖机内互联与 `nccl-tests` 基础；[GPU-18｜集群｜NCCL：算法、协议与挂死排查](./18-nccl.md) 深入集合通信协议与超时排障；对收敛比最敏感的 MoE all-to-all 建模将在 [GPU-22｜LLM｜MoE 与专家并行：all-to-all 与负载均衡](./22-moe-ep.md) 展开。

## 第 1 章 · 跨机这一跳在等什么

GPU-13 摸清了单机内部的 NVLink，GPU-16 把单机硬件验干净了。一旦训练或大推理任务扩展到多台节点，数据必须离开 GPU 机箱、穿过 RDMA 网卡与多级交换机。这一跳的物理带宽上限骤降，且协议本身的无丢包约束会引发一系列全新的网络排队现象。

### 机内与跨机相差 9 倍

以 DGX H100 为基准算一笔硬账：H100 单卡的第四代 NVLink 双向总带宽为 900 GB/s[[1]](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)，即单向 **450 GB/s**；整台 DGX H100 节点为后端计算网络配备了 8 块单口 ConnectX-7 网卡，每块速率最高 400 Gb/s[[2]](https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html)，折合单向 **50 GB/s**。整机口径下，8 张卡机内单向合计 3,600 GB/s，而跨机单向合计只有 400 GB/s——恰好相差 **9 倍**。

这就是为什么不能拿单机 8 卡测出的 `busbw` 去线性外推 16 卡或 64 卡的训练耗时。只要通信环跨出单机，全环最慢的那一跳就从 450 GB/s 的 NVLink 跌成 50 GB/s 的网卡。分布式并行策略必须顺着这个 9 倍断层切分：把通信最密集的张量并行（TP）严格锁在单机 NVLink 域内，跨机维度（DP / PP / EP）既要尽量把 50 GB/s 的网卡跑满，又要千方百计避免网络拥塞继续打折（详见 GPU-21）。在时间账里，凡是没有被计算重叠掉的跨机通信，都会直接写成实打实的 $`W_{\text{comm}}`$。

![跨机这一跳：每卡每方向 50 GB/s，是 NVLink 的九分之一](assets/17-rdma/fig-02.svg)

### RDMA 为什么要求无丢包网络

传统 TCP/IP 把分段、确认、重传和拥塞控制全部做在操作系统内核里，400 Gb/s 下 CPU 光处理中断和内存拷贝就喘不过气。RDMA（远程直接内存访问）把整个传输协议下沉到网卡硬件中，让网卡绕过内核协议栈直接在两端预先注册的内存（或经 GPUDirect 直接在显存）之间搬运字节[[3]](https://conferences.sigcomm.org/sigcomm/2015/pdf/papers/p523.pdf)，换来了极低的延迟与近零 CPU 占用。

但硬件卸载协议的代价是**设计高度简化，默认底层网络不丢包**[[3]](https://conferences.sigcomm.org/sigcomm/2015/pdf/papers/p523.pdf)——一旦丢包，早期 RDMA 网卡的 Go-Back-N 重传机制会让有效吞吐断崖式暴跌。为了满足无丢包假设，InfiniBand 采用链路层逐跳信用流控，以太网上的 RoCEv2 则依赖 PFC 暂停帧。于是，网络拥塞在 RDMA 织网里不再表现为丢包重传，而是转化为**暂停与反压排队**，并沿链路向上游扩散，连带拖慢无关作业。

顺着这条物理因果链，跨机 $`W_{\text{comm}}`$ 的额外等待可以干净地拆成五层：网络拓扑与收敛比（第 3 章）、ECMP 哈希碰撞（第 4 章）、PFC 反压扩散（第 5 章）、拥塞控制调参（第 6 章）以及主机侧网卡/GID/GDR 配置（第 8 章）。

## 第 2 章 · InfiniBand 与 RoCEv2：不丢包的两种做法

InfiniBand（IB）与 RoCEv2（RDMA over Converged Ethernet v2）是大规模 AI 集群最主流的两种 RDMA 承载网络。选型常常牵扯机房已有设施、交换机供应链与运维团队积累，但在性能工程和排障视角下，两者的核心差异集中在**怎么保证不丢包**与**怎么把流量打散到多条路径**。

### 底层机制对照

| 维度 | InfiniBand | RoCEv2 |
|---|---|---|
| 协议封装 | 原生 IB 协议栈与专用交换硬件 | 将 RDMA 传输包封装在以太网 + IPv4 + UDP 头中 |
| 无丢包机制 | 链路层逐跳基于信用的流控（Credit-based Flow Control） | 基于优先级的以太网 PFC（802.1Qbb）暂停帧 |
| 多路径分流 | 子网管理器计算转发表，NCCL 默认启用自适应路由 | 交换机按五元组做 ECMP 哈希（UDP 目的端口固定 4791，源端口按 QP 随机） |
| 公开超大规模案例 | Llama 3 较小规模模型集群（Quantum-2 IB） | Llama 3 405B 24K 卡集群；Meta、阿里巴巴 HPN 训练集群 |

InfiniBand 的链路层信用机制非常直接：只有当下游交换机端口确认本地缓冲区还有空位、向上游发放信用（Credit）时，上游才发送数据包[[3]](https://conferences.sigcomm.org/sigcomm/2015/pdf/papers/p523.pdf)，天然杜绝缓冲区溢出丢包。RoCEv2 则选择复用通用以太网交换芯片，把 RDMA 载荷塞进 UDP 报文里[[7]](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/11/rdma_sigcomm2016.pdf)：UDP 目的端口固定为 4791，而每个 QP（Queue Pair）在建链时随机挑一个 UDP 源端口，以便交换机用标准五元组 ECMP 把不同 QP 散到不同上行链路；同一个 QP 的所有数据包五元组相同，因此始终走同一条固定路径[[7]](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/11/rdma_sigcomm2016.pdf)——这正是第 4 章大象流碰撞的根源。多路径策略上，NCCL 在 IB 上默认开启自适应路由，而在 RoCE 上默认关闭[[8]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)。

![InfiniBand 与 RoCEv2：上限相同，不丢包和分流的做法不同](assets/17-rdma/fig-03.svg)

### 两机跑满不代表大规模跑满

公开工程界已经证明两种路线都能撑起万卡级大模型训练：Meta 在训练 Llama 3 时，405B 旗舰模型跑在 400 Gb/s RoCE 集群上，较小模型跑在 400 Gb/s Quantum-2 InfiniBand 集群上，团队最终把两套网络调到了同等性能[[4]](https://arxiv.org/pdf/2407.21783)。

但两者的运维复杂度分布截然不同。如果在两台机器之间跑点对点测速，同速率的 RoCE 与 IB 带宽几乎一模一样；不少团队据此误判"RoCE 上线也没问题"，结果扩到几百台节点后集合通信吞吐大幅抖动。原因在于两机直连既没有多级 ECMP 哈希碰撞，也没有多对一的 incast 反压。微软与 Meta 的公开部署复盘都记录了 RoCE 在大规模下的真实痛点：PFC 死锁、传输层活锁、网卡暂停帧风暴[[7]](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/11/rdma_sigcomm2016.pdf)、ECMP 低熵偏斜[[6]](https://engineering.fb.com/2024/08/05/data-center-engineering/roce-network-distributed-ai-training-at-scale/)，以及升速到 400G 后拥塞控制参数的全面重调[[6]](https://engineering.fb.com/2024/08/05/data-center-engineering/roce-network-distributed-ai-training-at-scale/)。评估网络能力必须在目标规模与真实集合通信模式下实测，绝不能停留在两机点对点。

## 第 3 章 · 拓扑与收敛比：哪些流量离开 leaf

网卡决定了单口上限，但成百上千台机器连成一张织网后，交换机拓扑决定了每张卡到底能拿走多少有效带宽。现代 AI 训练集群几乎清一色采用**轨道优化（Rail-Optimized）的 leaf-spine 架构**，并视预算与规模在上层引入不同程度的收敛比。

### 轨道优化：让同号卡呆在同一张织网平面里

在传统通用数据中心里，一台服务器的所有网卡通常接在同一个机架顶交换机（ToR / leaf）上。但在 8 卡 GPU 训练集群中，阿里巴巴 HPN 论文清晰总结了**轨道优化**的连线原则：一台主机的 8 块后端计算网卡分属 8 条独立轨道，第 $`i`$ 号网卡统一连到第 $`i`$ 条轨道的 ToR 交换机，不同轨道的网卡连向不同的 ToR[[5]](https://ennanzhai.github.io/pub/sigcomm24-hpn.pdf)。HPN 进一步采用双 ToR 接入（单台主机在后端网络对接 16 台 ToR），专门用来化解单个 ToR 故障导致整片训练停摆的最大单点风险[[5]](https://ennanzhai.github.io/pub/sigcomm24-hpn.pdf)。此外，Meta 等大规模集群还会把前端网络（拉样本、写 checkpoint、管理）与后端训练网络物理隔离，彻底杜绝存储流量冲撞集合通信[[6]](https://engineering.fb.com/2024/08/05/data-center-engineering/roce-network-distributed-ai-training-at-scale/)。

这样布线的妙处在于契合了集合通信的几何规律：当多台机器上的第 $`i`$ 号卡之间做数据并行 AllReduce 时，所有数据包全部停留在第 $`i`$ 条轨道的 leaf 交换机内部，一跳直达，根本不需要翻越 spine 交换机。在 NCCL 中，环境变量 `NCCL_CROSS_NIC` 负责控制同一 ring 或 tree 是否允许跨网卡，轨道优化网络中将其设为 `0` 可以强制通道严守轨道对齐[[8]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)。

![128 台机器：收敛比只影响离开 leaf 的流量](assets/17-rdma/fig-04.svg)

### 收敛比如何差异化打击 ring 与 all-to-all

leaf 交换机的端口一分为二：下行口接服务器网卡，上行口接 spine 交换机。下行总带宽与上行总带宽之比即为**收敛比（Oversubscription Ratio）**。留在同一台 leaf 内部的流量完全不吃上行口，因而对收敛比免疫；所有必须离开本 leaf、经由 spine 去往其他 leaf 的流量则要平分变窄的上行管道。

运行配套流体模型 [../17-rdma/sim_fabric.py](../17-rdma/sim_fabric.py)，直观对比 128 台 8 卡节点（64 口 400G leaf、单卡 50 GB/s）在不同收敛比及 PXN 开关下的每卡有效带宽：

```bash
$ python3 sim_fabric.py sweep --nodes 128
   收敛比   leaf/轨道    二分 TB/s  ring GB/s  a2a GB/s
    1:1         4       25.6       50.0      50.0
    2:1         4       12.8       50.0      36.9
    4:1         3        6.4       50.0      20.6

$ python3 sim_fabric.py sweep --nodes 128 --no-pxn
   收敛比   leaf/轨道    二分 TB/s  ring GB/s  a2a GB/s
    1:1         4       25.6       50.0      50.0
    2:1         4       12.8       50.0      26.1
    4:1         3        6.4       50.0      13.1
```

两组输出揭示了一条极易被忽略的工程规律：

- **轨道对齐的 ring 对收敛比几乎无感**：每台 leaf 只需要两条跨越 leaf 边界的环边（一进一出），即便收敛比压缩到 4:1，每卡依然稳拿 **50.0 GB/s** 满速。32 台机器时单轨道仅需 1 台 leaf，ring 和 all-to-all 均无须上 spine，同为 50.0 GB/s。
- **all-to-all 被收敛比拦腰砍断**：all-to-all 需要向集群里所有其他 leaf 均匀发包，收敛比从 1:1 降到 2:1、4:1 时，开启 PXN 的每卡带宽依次跌至 **36.9 GB/s** 与 **20.6 GB/s**；一旦关掉 PXN 让跨轨道流量也爬上 spine，更是腰斩到 **26.1 GB/s** 与 **13.1 GB/s**。

因此，拿 AllReduce 压测成绩去验收跑 MoE 专家并行的网络会给出严重误导——AllReduce 跑满线速，但 MoE 的 all-to-all 已经堵在 spine 上行口了（详见 GPU-22）。真实超大规模集群正是在成本与收敛比之间做分层权衡：Llama 3 的 24K 卡 RoCE 集群将每 192 个机架（3,072 张卡）编成一个 pod，**pod 内做到 1:1 无收敛全二分带宽**，8 个 pod 之间的聚合层则采用 **1:7 收敛比**，同时通过拓扑感知调度与并行切分把高通信量死死留在 pod 内部[[4]](https://arxiv.org/pdf/2407.21783)；阿里巴巴 HPN 则靠两层双平面结构在单个 pod 内把无收敛规模推到了 15K 张卡[[5]](https://ennanzhai.github.io/pub/sigcomm24-hpn.pdf)。

## 第 4 章 · ECMP 哈希：少量大流挤在同一条链路上

即便网络建成了 1:1 无收敛拓扑，leaf 到 spine 之间往往有多条等价上行路径。通用以太网交换机通过 ECMP（等价多路径路由）对数据包头部五元组（源/目的 IP、源/目的 UDP 端口、协议号）做哈希，决定每条流走哪根上行线[[6]](https://engineering.fb.com/2024/08/05/data-center-engineering/roce-network-distributed-ai-training-at-scale/)。在互联网业务里，成千上万条短小 TCP 流经由哈希自然能按大数定律摊平；但在 AI 训练网络里，这个前提彻底崩塌。

### 为什么训练流量的低熵会引爆碰撞

HPN 与 Meta 的一线观测得出了完全一致的结论：大模型训练在每台节点上同一时刻只产生**极少数长生命周期的周期性大象流（Elephant Flows）**[[5]](https://ennanzhai.github.io/pub/sigcomm24-hpn.pdf)[[6]](https://engineering.fb.com/2024/08/05/data-center-engineering/roce-network-distributed-ai-training-at-scale/)。在 RoCEv2 里，一个 QP 固定对应一个 UDP 源端口，也就是一条不可拆分的流[[7]](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/11/rdma_sigcomm2016.pdf)。当流的数量和上行链路数量在同一量级时，随机哈希就像把 $`N`$ 个球随机扔进 $`M`$ 个桶——几乎必然出现有的桶空着、有的桶挤进四五条大流。更致命的是，同步集合通信的完成时间取决于**最挤的那条上行链路**，即：

$$B_{\text{flow}} = \frac{B_{\text{uplink}}}{\max_{j=1,\dots,M} k_j}$$

其中 $`k_j`$ 是落入第 $`j`$ 条上行链路的并发流数。运行配套蒙特卡洛模拟器 [../17-rdma/sim_ecmp.py](../17-rdma/sim_ecmp.py)，可以看到 16 条大流哈希到 8 条 50 GB/s 上行时的真实折损：

```bash
$ python3 sim_ecmp.py --flows 16 --uplinks 8
=== ECMP Hash Collision & Effective Bandwidth ===

Configuration:
  Parallel flows:      16 (QPs/flow: 1)
  Physical uplinks:    8 × 50.0 GB/s
  Total bandwidth:     400.0 GB/s
  Random seed:         42

Collision Analysis:
  Avg collided uplinks: 4.9 / 8 (exact E=4.9)
  Max flows on uplink (avg):   4.18
  Max flows on uplink (worst): 9
  Lambda (subflows/uplink):    2.00

Effective Bandwidth per Flow:
  Ideal / Adaptive Routing: 25.00 GB/s
  Typical ECMP (avg max):   11.96 GB/s
  Worst ECMP (sample max):  5.56 GB/s

Time to send 1 GB per flow:
  Ideal:   40.0 ms
  Typical: 83.63 ms
  Worst:   180.00 ms

ECMP Efficiency vs Adaptive Routing: 47.8%
```

在总计 400 GB/s 的完美无收敛链路上，16 条流理想情况下每条分得 25.00 GB/s（发送 1 GB 耗时 40.0 ms）；但标准 ECMP 下，最挤的那条上行平均落入 4.18 条流，每条流有效带宽腰斩至 **11.96 GB/s**（仅达理想的 **47.8%**），发送时间拉长到 83.63 ms；最坏抽样下 9 条流撞在同一根线上，直接跌到 5.56 GB/s。这也解释了为什么集群压测时绝不能只跑一次 `nccl-tests` 就下结论：每次重建连接时 QP 随机重选 UDP 源端口，同一组机器这次撞车跑一半、下次手气好跑满速，必须多次建链重复测试并同步盯紧交换机各上行口的利用率均衡度。

![ECMP：16 条大流哈希到 8 条上行，平均只剩理想值的 47.8%](assets/17-rdma/fig-05.svg)

### 工业界破局的三条路

面对低熵哈希碰撞，公开的大规模训练集群走出了三条互补的路径：

1. **多 QP 拆分 + 扩展哈希（E-ECMP）**：人为提高流的熵值。集合通信库把两张卡之间的单个逻辑连接拆成多条并行 QP，交换机不再只哈希外层五元组，而是深入 RoCE 头部按目的 QP 号等额外字段做哈希（Meta 称之为 E-ECMP）[[6]](https://engineering.fb.com/2024/08/05/data-center-engineering/roce-network-distributed-ai-training-at-scale/)。Meta 借此把 AllReduce 性能最多拉高了 **40%**[[6]](https://engineering.fb.com/2024/08/05/data-center-engineering/roce-network-distributed-ai-training-at-scale/)；Llama 3 集群在两卡间默认建立 **16 条流** 配合 E-ECMP 打散流量[[4]](https://arxiv.org/pdf/2407.21783)。在 NCCL 中，可直接通过 `NCCL_IB_QPS_PER_CONNECTION`（范围 1–128，默认 1）调大单连接的 QP 数量[[8]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)。
2. **减少需要哈希的拓扑层级**：阿里巴巴 HPN 用两层双平面拓扑把单 pod 做大，从结构上减少了多级 ECMP 串联引发的哈希极化[[5]](https://ennanzhai.github.io/pub/sigcomm24-hpn.pdf)（如果上下两层交换机采用相关性强的哈希种子，还会把流量进一步集中到少数几条活跃上行——可用 `sim_ecmp.py --active-uplinks` 模拟这种极化劣化）。
3. **固定路径的教训**：Meta 早期曾尝试按目的地址把流静态绑死到指定上行路径，但在机架碎片化分配或单条链路故障时，静态规划立刻失衡，导致训练吞吐暴跌超过 30%，短期甚至不得不靠把 ToR 上行带宽翻倍来硬扛[[6]](https://engineering.fb.com/2024/08/05/data-center-engineering/roce-network-distributed-ai-training-at-scale/)。

正如 Meta 在复盘中指出的，即便多 QP 大幅摊平了方差，只要还是静态哈希，概率性碰撞就永远无法归零[[6]](https://engineering.fb.com/2024/08/05/data-center-engineering/roce-network-distributed-ai-training-at-scale/)——彻底根治还要靠实时拥塞控制与自适应路由兜底（第 6、7 章）。

## 第 5 章 · PFC：不丢包的代价是暂停会扩散

RoCEv2 满足 RDMA 无丢包假设的基石是 **PFC（Priority-based Flow Control，IEEE 802.1Qbb）**[[9]](https://en.wikipedia.org/wiki/Ethernet_flow_control)。当交换机某个入口缓冲区占用越过 $`X_{\text{off}}`$ 水位线时，它立刻向对端上游发送一个 PAUSE 帧，勒令上游暂停发送对应优先级的数据，直到队列消化回落至 $`X_{\text{on}}`$ 水位以下。这个机制看似干净利落，但它的粒度太粗，埋下了大规模 RoCE 网络最棘手的三大隐患。

### 暂停帧时长随链路速率成反比

PFC PAUSE 帧对 8 个以太网优先级分别携带一个 16 位无符号整数字段（取值 $`0\text{–}65535`$），单位是 **quanta**，每个 quanta 等于 512 个比特的线速发送时间[[9]](https://en.wikipedia.org/wiki/Ethernet_flow_control)。因此单个 PAUSE 帧所能表达的最大暂停时长为：

$$T_{\text{pause,max}} = \frac{65535 \times 512\text{ bit}}{R}$$

其中 $`R`$ 为链路速率。代入常见 AI 网络速率（可用 `python3 sim_pfc.py quanta` 直接核验）：100 Gb/s 下最长停 **335.5 µs**，200 Gb/s 下 **167.8 µs**，400 Gb/s 下缩短至 **83.9 µs**，到了 800 Gb/s 更是只有 **41.9 µs**。链路越快，单个 PAUSE 帧撑的时间越短，拥塞持续期间交换机必须以更高频次不断补发暂停帧。

### 队头阻塞、受害流与暂停风暴

PFC 的致命伤在于它**按物理端口和优先级暂停，不区分具体的流**[[3]](https://conferences.sigcomm.org/sigcomm/2015/pdf/papers/p523.pdf)。在分布式训练和参数同步常见的 **incast（多对一汇聚）** 场景中，$`N`$ 个发送端同时往同一个接收端打满速流量，出口队列在几微秒内冲破 $`X_{\text{off}}`$，交换机随即向上游发 PAUSE 帧；此刻，任何与 incast 共用同一上游端口的无关流量——即**受害流（Victim Flow）**——哪怕它的目的地完全空闲，也只能跟着一起原地罚站，造成严重的队头阻塞（HoL Blocking）与带宽不公平[[3]](https://conferences.sigcomm.org/sigcomm/2015/pdf/papers/p523.pdf)。

运行配套模拟器 [../17-rdma/sim_pfc.py](../17-rdma/sim_pfc.py)，可以看到 400 Gb/s 出口、$`X_{\text{off}} = 512\text{ KB}`$ 流体模型下，随着 incast 扇入数 $`N`$ 增长，纯 PFC 与启用 DCQCN 的天壤之别：

```bash
$ python3 sim_pfc.py incast
出口 400 Gb/s（50 GB/s），Xoff 512 KB，DCQCN Kmin 100 KB；受害流与一个 incast 发送端共用上游端口
  N   填满Xoff us     每发送端 GB/s     暂停占比    受害流 PFC    受害流 DCQCN    队列 PFC/DCQCN KB
  2       10.24          25.0      50%       25.0         25.0       512/100
  4        3.41          12.5      75%       12.5         37.5       512/100
  8        1.46           6.2      88%        6.2         43.8       512/100
 16        0.68           3.1      94%        3.1         46.9       512/100
 32        0.33           1.6      97%        1.6         48.4       512/100
```

当 8 个发送端同时冲击一个 50 GB/s 接收口时，仅需 **1.46 µs** 就能塞满 512 KB 缓冲区；每个发送端分得 6.2 GB/s，上游端口高达 **88%** 的时间处于暂停态。在纯 PFC 下，无辜的受害流跟着被压到区区 **6.2 GB/s**；而如果拥塞控制能让发送端提前降速、将队列稳在 100 KB 的 $`K_{\min}`$ 附近不触发暂停，受害流可以拿回 **43.8 GB/s**。

![incast 下的 PFC：受害流跟着 incast 一起被暂停](assets/17-rdma/fig-06.svg)

更可怕的是暂停的反压扩散：上游交换机被暂停后，它自己的入口队列也会迅速堆积，继而向再上一跳发 PAUSE 帧，像多米诺骨牌一样传遍整个织网。微软在大规模部署 RoCEv2 时，完整踩过三大灾难——路由环路与缓冲循环等待导致的 **PFC 死锁**、网卡重传与流控耦合导致的 **RDMA 传输层活锁**，以及故障网卡疯狂发送 PAUSE 帧把整台交换机拖死的 **暂停风暴（PFC Pause Storm）**[[7]](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/11/rdma_sigcomm2016.pdf)。最终工程标配是在**网卡和 ToR 交换机两处同时部署 PFC 看门狗（Watchdog）**[[7]](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/11/rdma_sigcomm2016.pdf)——一旦某端口持续暂停超过阈值，宁可强制切断保护、触发局部丢包，也绝不让整网瘫痪。因此运维监控千万不能看到"零丢包、零重传"就觉得网络健康，必须把每端口的 PFC 暂停帧计数与暂停时长列为一级告警指标。

## 第 6 章 · 拥塞控制：DCQCN、ECN 与接收端准入

既然 PFC 一触发就会误伤受害流甚至引发反压扩散，它就只能当**最后一道安全垫**，绝不该在日常流量里频繁启动。端到端拥塞控制的使命，就是在交换机队列冲到 PFC 的 $`X_{\text{off}}`$ 红线之前，精准通知造成拥塞的那几条发送端自己把速率降下来。

### DCQCN 的三段闭环

RoCEv2 生态应用最广的端到端算法是 **DCQCN（Data Center Quantized Congestion Notification）**，它融合了 QCN 的基于速率调节与 DCTCP 的 ECN 标记思想，核心状态机直接做在网卡硬件里[[3]](https://conferences.sigcomm.org/sigcomm/2015/pdf/papers/p523.pdf)，由三个角色协同完成闭环：

- **交换机（拥塞点，CP）**：当出口队列长度超过下限 $`K_{\min}`$ 时，交换机不丢包，而是按概率在经过的数据包 IP 头上打上 **ECN（显式拥塞通知）** 标记[[3]](https://conferences.sigcomm.org/sigcomm/2015/pdf/papers/p523.pdf)。标记概率在 $`K_{\min}`$ 与 $`K_{\max}`$ 之间随队列深度线性上升，最高达到 $`P_{\max}`$（且整个标记区间严格低于 PFC 的 $`X_{\text{off}}`$ 阈值）。
- **接收端网卡（通知点，NP）**：收到带有 ECN 标记的报文后，立刻向对应流的发送端回送一个 **CNP（拥塞通知报文）**。为避免反馈风暴，每条流每 $`N`$ 微秒最多发一个 CNP，原论文生产部署中取 $`N = 50\ \mu\text{s}`$[[3]](https://conferences.sigcomm.org/sigcomm/2015/pdf/papers/p523.pdf)。
- **发送端网卡（反应点，RP）**：收到 CNP 后按比例立刻降速；随后若在计时器或字节计数器窗口内未再收到 CNP，则分阶段逐步恢复发包速率。

![DCQCN：交换机标记、接收端回 CNP、发送端降速](assets/17-rdma/fig-07.svg)

### 工程现实：没有通用参数，Meta 在 400G 上的转向

理论模型里 DCQCN 效果拔群（如第 5 章模拟中保住了受害流 43.8 GB/s），但真实集群换代升级时，绝不能把上一代调好的 ECN 阈值按链路速率等比例放大直接照搬。Meta 在网络从 200G 升级到 400G 的实践中吃过实打实的亏：他们起初沿用默认 DCQCN 参数并将 ECN 阈值简单翻倍，结果集合通信吞吐不升反降；深挖后发现新一代网卡固件里的 DCQCN 实现做过改动且引入了缺陷，连 CNP 计数器读数都不准[[6]](https://engineering.fb.com/2024/08/05/data-center-engineering/roce-network-distributed-ai-training-at-scale/)。

Meta 最终给出了一个颇具启发性的替代架构：他们在 400G 生产集群上彻底停用了 DCQCN（保留 PFC 兜底，不用传输层速率控制），稳定运行了一年以上[[6]](https://engineering.fb.com/2024/08/05/data-center-engineering/roce-network-distributed-ai-training-at-scale/)，转而在集合通信软件层实施**接收端驱动的流量准入（Receiver-Driven Traffic Admission）**——发送端的 CPU 代理线程必须等接收端发来 `clear-to-send`（CTS）许可报文后，才真正发起 RDMA Write[[6]](https://engineering.fb.com/2024/08/05/data-center-engineering/roce-network-distributed-ai-training-at-scale/)，从而从源头锁死网络上的在途数据总量，根除剧烈 incast。同期 Llama 3 的 RoCE 织网还在 spine 层部署了深缓冲交换机，专门用来吸收集合通信同步爆发造成的瞬时微突发[[4]](https://arxiv.org/pdf/2407.21783)。

这条一线教训非常明确：拥塞控制不存在"一套最优参数打天下"。每次升级链路速率、升级网卡固件或切换交换机芯片，都必须重新跑 incast 基准测试，同时盯紧交换机 ECN 标记数、网卡 CNP 计数与 PFC 暂停计数三组指标。

## 第 7 章 · 多路径与 PXN：把流量分散，并留在轨道内

前几章已经摸清，跨机流量变慢无非两件事：一是多条大流在 spine 上行口撞车，二是跨轨道流量被迫翻越有收敛比的 spine 层。现代网络和 NCCL 分别准备了两件利器来对症下药：**自适应路由（Adaptive Routing）** 与 **PXN（PCIe × NVLink）**。

### 自适应路由：从"盲猜哈希"到"看路况发包"

ECMP 无论拆多少个 QP，本质上都是对包头做静态算术，对每条上行链路的实时队列深度一无所知[[6]](https://engineering.fb.com/2024/08/05/data-center-engineering/roce-network-distributed-ai-training-at-scale/)。自适应路由让交换机依据各个等价出口的实时负载动态选路（甚至做到逐包或逐小突发块分散），彻底抹平哈希碰撞的长尾。

在 NCCL 中，`NCCL_IB_ADAPTIVE_ROUTING` 控制是否启用支持乱序交付的自适应路由传输模式[[8]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)。NCCL 官方文档明确说明，它在 InfiniBand 网络上**默认打开**，而在 RoCE 网络上**默认关闭**[[8]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)——因为 RoCE 侧是否支持硬件乱序重组与逐包喷洒高度依赖特定型号的交换机与网卡，开启前必须确认两端软硬件均已就绪并完成端到端实测。

![PXN：跨轨道的数据先经 NVLink 换到同号卡](assets/17-rdma/fig-08.svg)

### PXN：跨轨道先在机内经 NVLink 换轨

回看第 3 章的轨道优化拓扑：一台 8 卡节点上，GPU 0 的网卡连在 0 号轨道，GPU 3 的网卡连在 3 号轨道。做 all-to-all 时，节点 A 的 GPU 0 要把数据发给节点 B 的 GPU 3。如果不做优化，数据包必须从节点 A 的 0 号网卡出去、爬过有收敛比的 spine 层换轨进入 3 号轨道、再落到节点 B 的 3 号网卡。

**PXN**（自 NCCL 2.12 引入）用极其聪明的方式利用了机内 450 GB/s 与跨机 50 GB/s 之间 9 倍的带宽差：NCCL 先把节点 A 上 GPU 0 要发往 3 号轨道的数据，经机内高速 **NVLink** 交给同机的中间代理 GPU 3，再由 GPU 3 通过它本地直连 3 号轨道的网卡发给节点 B 的 GPU 3[[8]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)。这样一来，**跨轨道动作全部在机内消化，跨机流量完全停留在各自轨道内部**。第 3 章用 `sim_fabric.py` 算出的实证数字已经证明了它的威力：128 节点 2:1 收敛下，PXN 把 all-to-all 每卡带宽从 26.1 GB/s 拉升至 36.9 GB/s；4:1 收敛下从 13.1 GB/s 拉升至 20.6 GB/s（增幅超过 57%）。

日常排障时，工程师有时会临时设 `NCCL_PXN_DISABLE=1` 来隔离 NVLink 与网卡问题。务必把环境变量收进作业模板统一管控并在排障结束后核对 NCCL 启动日志——忘了撤掉这条禁用开关，会让 MoE 作业的 all-to-all 带宽悄无声息地掉一大截。

## 第 8 章 · 网卡与主机配置：让每张卡用上自己的网卡

网络织网和交换机都调到最佳状态，如果主机侧 NCCL 环境变量配岔了——比如把训练流量错发到存储网卡、RoCE 选错了 GID 索引、或者 GPUDirect RDMA 没打通导致数据绕行主机内存——跨机带宽依然会断崖式缩水。

### 物理对齐：一卡一网卡，同挂 PCIe Switch

以 DGX H100 为例，机箱内同时装着两类 ConnectX-7 网卡（单卡接口为 PCIe Gen5 x16 或 x32，最高 400 Gb/s[[10]](https://www.nvidia.com/content/dam/en-zz/Solutions/networking/ethernet-adapters/connectx-7-datasheet-Final.pdf)）：**8 块单口 ConnectX-7** 专供后端计算织网，与 8 张 H100 严格一一对应；另有 **2 块双口 ConnectX-7** 负责前端存储读取与带内管理[[2]](https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html)。每张 GPU 与它配对的后端网卡挂在同一个 PCIe 交换芯片（`PIX`）下，网卡才能借 **GPUDirect RDMA** 直接 DMA 读写显存，完全绕过主机 CPU 和 DDR 内存（底层原理见 GPU-11）。

![主机侧：每张 GPU 用自己的集群网卡，直读显存](assets/17-rdma/fig-09.svg)

### 五个决定跨机带宽的 NCCL 环境变量

集群上线与作业模板验收时，必须显式锁定并核对以下五个环境变量，并在 `NCCL_DEBUG=INFO` 启动日志里逐条确认生效：

| 环境变量 | 作用 | 上线核对标准 |
|---|---|---|
| `NCCL_IB_HCA` | 指定允许 NCCL 使用的 RDMA 网卡名单 | 显式只列 8 块后端计算网卡，剔除存储与管理网卡 |
| `NCCL_IB_GID_INDEX` | RoCE 模式下选用的 GID 索引 | 与 `show_gids.sh` 中对应 VLAN/IPv4 的 RoCEv2 项完全一致 |
| `NCCL_NET_GDR_LEVEL` | GPU 与网卡相距多远内仍启用 GPUDirect RDMA | 确认同 PCIe Switch 下（`PIX`）日志显示已启用 GDR[[8]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html) |
| `NCCL_CROSS_NIC` | 是否允许同一个 ring/tree 跨网卡 | 轨道优化网络设为 `0` 或保持对齐默认 |
| `NCCL_IB_QPS_PER_CONNECTION` | 每个逻辑连接建立的 QP 数量 | 多级 RoCE 网络按需调大（如 4–16）以提升 ECMP 熵值[[8]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html) |

工程里最常见的低级失误，就是不设 `NCCL_IB_HCA` 放任 NCCL 自动探测——由于前端存储网卡同样支持 RDMA，NCCL 往往会把它也拉进通信组，导致部分 rank 的梯度跑去挤占存储网，不仅带宽腰斩，还可能跨到没有配置无损流控的前端交换机引发疯狂丢包。RoCE 环境下若同一网卡端口并存多 VLAN 与 IPv4/IPv6，也要用配套的 `show_gids.sh` 查清精确的 RoCEv2 GID 索引，不能盲信自动选择[[8]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)。

## 第 9 章 · 诊断：从一对网卡测到全集群

直接拿全规模训练任务去判断网络好不好，等于把链路硬件、主机配置、NCCL 策略、交换机收敛比和拥塞控制混成一锅粥，出问题根本无从下手。科学的跨机网络诊断必须**由底向上、由小到大分层排除**，第一层不达标的环节就是根因所在：

| 诊断层级 | 核心工具与命令 | 回答的问题 |
|---|---|---|
| 1. 链路与地址层 | `ibstat`、`ibv_devinfo`、`./show_gids.sh` | 端口是否 `Active`、协商速率是否为 400G、RoCEv2 GID 是否存在 |
| 2. 两机点对点层 | `ib_write_bw`（`-x` GID、`-a` 扫消息、`-D` 时长、`--use_cuda` 显存直通） | 单对网卡经 GPUDirect RDMA 能否跑满 ~50 GB/s 线速[[11]](https://github.com/linux-rdma/perftest) |
| 3. 集合通信层 | `nccl-tests`（两机 → 同 leaf → 跨 leaf → 全规模，多次重复） | 主机配置是否正确、跨 leaf 收敛与 ECMP 抖动有多大 |
| 4. 织网遥测层 | 交换机与网卡的 `PFC`、`ECN`、`CNP`、重传与误码计数 | 拥塞是否转化为反压暂停，还是物理光模块误码导致重传 |

在第二层点对点测试中，使用 `linux-rdma/perftest` 套件里的 `ib_write_bw` 务必加上 `--use_cuda=<dev>`（需带 CUDA 编译支持），数据才真正从 GPU 显存出发走 GPUDirect RDMA 路径；否则测的只是主机内存带宽，查不出 PCIe 拓扑或 GDR 失效的问题[[11]](https://github.com/linux-rdma/perftest)。配套脚本 [../17-rdma/gpu_perftest_bw.sh](../17-rdma/gpu_perftest_bw.sh) 已按 `ib_write_bw` 标准参数封装好 `-s`/`-a`、`-D`、`-x` 与 `CUDA_DEV`，无卡机器也可先加 `DRY_RUN=1` 预检命令：

```bash
# 在无 RDMA 硬件的本机先预检将要执行的 ib_write_bw 命令
DRY_RUN=1 CUDA_DEV=0 ./gpu_perftest_bw.sh client 192.168.1.100 1048576 10

# 真机两节点实测（先拉服务端，再拉客户端走 GPU 0 显存直通）
./gpu_perftest_bw.sh server 1048576 10
CUDA_DEV=0 ./gpu_perftest_bw.sh client 192.168.1.100 1048576 10
```

![分层诊断：从一对网卡测到全规模](assets/17-rdma/fig-10.svg)

读分层结果的判别树极其清晰：

- **两机点对点就不达标** → 问题在底层：查光模块、线缆、PCIe 降速、端口协商速率或 `nvidia-peermem` / GDR 驱动。
- **两机点对点跑满，但两机 `nccl-tests` 偏低** → 问题在主机侧 NCCL 配置：回第 8 章查 `NCCL_IB_HCA`、GID 索引、GDR 级别与 `NCCL_DEBUG=INFO` 日志。
- **两机 `nccl-tests` 跑满，扩到多机/跨 leaf 后掉速或剧烈波动** → 问题在网络织网：按第 3–6 章依次排查收敛比（对比同 leaf 与跨 leaf）、ECMP 碰撞（多次建链观察方差与交换机上行口均衡度）以及 incast 触发的 PFC 暂停和 ECN/CNP 计数。

## 第 10 章 · 上线前核对清单与自测

前九章把跨机通信的 $`W_{\text{comm}}`$ 从网卡单口上限一路拆解到全集群遥测。上线前，用下面的核对清单逐项消账，再通过配套模拟器与单元测试把数量级刻进直觉。

### 核对清单

| 检查项 | 查验方式 | 放行标志 |
|---|---|---|
| 计算与存储网卡隔离 | `NCCL_DEBUG=INFO` 启动日志与 `NCCL_IB_HCA`（第 8 章） | 每张 GPU 仅绑定同 PCIe Switch 的后端计算网卡 |
| RoCE GID 与 GDR 就绪 | `./show_gids.sh`；日志中的 `GDRDMA` 标记（第 8 章） | 精准命中 RoCEv2 GID，显存直通生效 |
| 单对网卡跑满线速 | `./gpu_perftest_bw.sh`（`ib_write_bw --use_cuda`，第 9 章） | 点对点单向接近 50 GB/s（400G 口） |
| 轨道对齐生效 | `NCCL_CROSS_NIC`；同 leaf 与跨 leaf 对比 `all_reduce_perf`（第 3 章） | 跨 leaf 时 ring `busbw` 不随收敛比衰减 |
| ECMP 哈希可控 | 多次重建连接跑跨 leaf `nccl-tests` + 查上行口利用率（第 4 章） | 多次运行最差值接近均值，上行口无明显偏斜 |
| PFC 看门狗与水位正常 | 交换机与网卡 PFC 暂停计数与时长监控（第 5 章） | 无持续暂停与死锁，网卡/ToR 双向看门狗已启用 |
| 拥塞控制经实测验证 | 目标速率下的 incast 测试 + ECN/CNP/PFC 联合读数（第 6 章） | 受害流吞吐不被打垮，CNP 计数与固件行为准确 |
| PXN 保持开启 | 确认未遗留 `NCCL_PXN_DISABLE=1`（第 7 章） | all-to-all 跨轨道流量经机内 NVLink 换轨 |

### 代码练习

进入 [../17-rdma/](../17-rdma/)，全部 CPU 模拟器与单元测试只需 Python 3.9+ 标准库即可直接运行：

```bash
cd 17-rdma
# 1. 运行三套单元测试（拓扑流体模型、PFC/DCQCN、ECMP 碰撞/极化/多 QP）
python3 test_fabric.py && python3 test_pfc.py && python3 test_ecmp.py

# 2. 扫描轨道优化网络收敛比，并对比关闭 PXN 后 all-to-all 的跌落
python3 sim_fabric.py fabric --nodes 32
python3 sim_fabric.py sweep --nodes 128
python3 sim_fabric.py sweep --nodes 128 --no-pxn

# 3. 模拟 ECMP 哈希碰撞、多 QP 拆分（E-ECMP）与哈希极化
python3 sim_ecmp.py --flows 16 --uplinks 8
python3 sim_ecmp.py --flows 16 --uplinks 8 --qps-per-flow 8
python3 sim_ecmp.py --flows 16 --uplinks 8 --active-uplinks 4

# 4. 模拟 incast 下的 PFC 受害流劣化与不同速率的 PAUSE 帧上限
python3 sim_pfc.py incast
python3 sim_pfc.py quanta
```

建议动手完成三个对照实验：

1. **多 QP 拆分的边际收益**：在 `sim_ecmp.py --flows 16 --uplinks 8` 上把 `--qps-per-flow` 依次设为 `1`、`4`、`8`、`16`，记录 ECMP 效率相对理想自适应路由的提升曲线，验证 Llama 3 选择每对卡 16 条流的直觉来源。
2. **哈希极化的破坏力**：固定 16 流、8 条物理上行，对比 `--active-uplinks 8` 与 `--active-uplinks 4`（模拟两级交换机哈希种子相关导致仅半数上行承压），观察最挤链路的并发流数与单流有效带宽变化。
3. **跨规模对比无收敛边界**：用 `sim_fabric.py fabric --nodes N` 把节点数从 `32` 提到 `64` 再到 `128`，观察单轨道 leaf 数量何时突破 1 台、收敛比从哪一规模开始真正惩罚 all-to-all。

### 自测题

1. DGX H100 上单张 GPU 经 NVLink 与经 400 Gb/s 网卡的单向带宽各是多少？相差几倍？
2. RoCEv2 为什么要把 RDMA 封装在 UDP 里？为什么同一条 QP 的流量在标准 ECMP 下只能走同一条路径？
3. 在 4:1 收敛的轨道优化网络里，为什么轨道对齐的 ring 依然能跑满 50 GB/s，而 all-to-all 带宽却大幅缩水？
4. 16 条大流随机哈希到 8 条 50 GB/s 上行，为什么每流平均只能拿到约 11.96 GB/s 而非 25 GB/s？工程上有哪几种改善手段？
5. 400 Gb/s 链路上单个 PFC PAUSE 帧最长能暂停多久？为什么 incast 下的 PFC 会连累发往空闲目的地的受害流？
6. Meta 升级到 400G RoCE 后为什么停用了 DCQCN？他们改用什么机制防止网络在途流量打爆交换机缓冲区？

### 下一步

网卡、织网和拥塞控制理顺之后，真正决定上层训练框架能吃下多少跨机带宽的，是集合通信库 NCCL 本身：它如何在 Ring 与 Tree 算法间切换、如何在 Simple / LL / LL128 三种协议间取舍、怎样把梯度通信藏在反向计算后面，以及一旦分布式任务在通信处挂死该怎么定位。这些内容在 [GPU-18｜集群｜NCCL：算法、协议与挂死排查](./18-nccl.md) 展开。

## 参考文献

按正文首次引用顺序编号，资料截至 2026 年 11 月中。

[1] NVIDIA Technical Blog. NVIDIA Hopper Architecture In-Depth (2022) [developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)

[2] NVIDIA. DGX H100 User Guide: Introduction to the NVIDIA DGX H100 System [docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html](https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html)

[3] Zhu et al. Congestion Control for Large-Scale RDMA Deployments. SIGCOMM 2015 [conferences.sigcomm.org/sigcomm/2015/pdf/papers/p523.pdf](https://conferences.sigcomm.org/sigcomm/2015/pdf/papers/p523.pdf)

[4] Llama Team, AI @ Meta. The Llama 3 Herd of Models. arXiv 2407.21783 (2024) [arxiv.org/pdf/2407.21783](https://arxiv.org/pdf/2407.21783)

[5] Qian et al. Alibaba HPN: A Data Center Network for Large Language Model Training. SIGCOMM 2024 [ennanzhai.github.io/pub/sigcomm24-hpn.pdf](https://ennanzhai.github.io/pub/sigcomm24-hpn.pdf)

[6] Engineering at Meta. RoCE networks for distributed AI training at scale (2024) [engineering.fb.com/2024/08/05/data-center-engineering/roce-network-distributed-ai-training-at-scale/](https://engineering.fb.com/2024/08/05/data-center-engineering/roce-network-distributed-ai-training-at-scale/)

[7] Guo et al. RDMA over Commodity Ethernet at Scale. SIGCOMM 2016 [www.microsoft.com/en-us/research/wp-content/uploads/2016/11/rdma_sigcomm2016.pdf](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/11/rdma_sigcomm2016.pdf)

[8] NVIDIA. NCCL User Guide: Environment Variables [docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)

[9] Wikipedia. Ethernet flow control [en.wikipedia.org/wiki/Ethernet_flow_control](https://en.wikipedia.org/wiki/Ethernet_flow_control)

[10] NVIDIA. ConnectX-7 Datasheet [www.nvidia.com/content/dam/en-zz/Solutions/networking/ethernet-adapters/connectx-7-datasheet-Final.pdf](https://www.nvidia.com/content/dam/en-zz/Solutions/networking/ethernet-adapters/connectx-7-datasheet-Final.pdf)

[11] linux-rdma. perftest 代码仓库 [github.com/linux-rdma/perftest](https://github.com/linux-rdma/perftest)

---

[在 Colab 里跑本章 CPU 练习](https://colab.research.google.com/github/zyaochen/zero-to-gpu/blob/main/colab/17-rdma.ipynb) · 上一章：[GPU-16｜单机｜单机验收与调优](./16-node-burnin.md) · [目录](./README.md) · 下一章：[GPU-18｜集群｜NCCL：算法、协议与挂死排查](./18-nccl.md)
