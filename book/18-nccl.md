# GPU-18｜集群｜NCCL：算法、协议与挂死排查

> **这篇文档解决什么问题**：同样的 GPU 与 RDMA 网络，一次 AllReduce 的耗时可能相差好几倍——背后起决定作用的是 NCCL 在算法、协议与传输三层上的选择，以及上层框架能否把梯度通信藏进反向计算。本篇基于 NCCL 官方文档、ETH/NVIDIA 的 NCCL 深度分析论文、双二叉树技术博客、PyTorch DDP 论文与 Llama 3 工程报告，拆解三层选择的代价、alpha-beta 性能上限、分桶重叠原理、挂死排障工具链，以及安全修改环境变量的顺序。

**使用方式**：第 1、2 章建立三层选择框架与 alpha-beta 上限模型；第 3 至 5 章依次剖析 Ring/Tree、Simple/LL/LL128 协议以及交换机网内规约（NVLS/CollNet）；第 6 章讲 DDP 分桶重叠；第 7 章看千卡以上规模的延迟拐点；第 8 章处理挂死与超时排障；第 9 章给出调参原则；第 10 章汇总核对清单、配套代码练习与自测题。

**代码**：配套模拟器位于 [../18-nccl/](../18-nccl/)，包含 `sim_collective.py`（Ring/Tree 与 Simple/LL/LL128 的 alpha-beta 建模）、`sim_overlap.py`（受物理上下界约束的分桶重叠模型）与 `test_collective.py`（9 组单元测试），仅需 Python 3.9+ 标准库即可在 CPU 上直接运行。

**主线位置**：[GPU-00｜索引｜从 0 开始 GPU 优化：路线、章节与练习](./README.md) 建立了时间账 $`T = T_{\text{compute}} + W_{\text{mem}} + W_{\text{host}} + W_{\text{comm}} + W_{\text{idle}}`$。[GPU-13｜单机｜NVLink 与 NVSwitch](./13-nvlink.md) 与 [GPU-17｜集群｜RDMA 网络：InfiniBand、RoCE 与拥塞控制](./17-rdma.md) 分别确定了机内与跨机的物理带宽上限。本篇聚焦 $`W_{\text{comm}}`$ 中由集合通信库决定的部分，以及如何通过重叠将其从关键路径抹除。集群调度器如何把作业的 Pod 放到拓扑正确的位置，交给 [GPU-19｜集群｜Kubernetes 上的 GPU：设备插件与拓扑感知调度](./19-k8s.md)。

## 导读 · 先给结论

- **NCCL 对每次集合通信做三层选择**：算法决定数据路线和步数，协议决定每一跳的同步代价与有效带宽，传输决定底层物理通道（第 1 章）。[[1]](https://arxiv.org/pdf/2507.04786)[[2]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)
- **busbw 的物理上限是链路单向带宽**：8 卡 H100 机内为 450 GB/s（对应 algbw 上限约 257 GB/s）；1 MB 小消息下启动延迟占大头，busbw 仅能跑出两成多（第 2 章）。[[3]](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md)[[4]](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)
- **Ring 带宽最满，但延迟随卡数线性膨胀**：双二叉树用两棵互补的树兼顾满带宽与对数延迟，在 24k 卡 Summit 上延迟最多改善 180 倍（第 3 章）。[[5]](https://developer.nvidia.com/blog/massively-scale-deep-learning-training-nccl-2-4/)
- **三种协议本质是用带宽换延迟**：Simple 靠栅栏同步吃满带宽，LL 仅用 25%–50% 带宽换取最低延迟，LL128 约达 95% 带宽但强依赖平台 128 字节原子写（第 4 章）。[[1]](https://arxiv.org/pdf/2507.04786)
- **网内规约把加法卸载给交换机**：NVLS 跑在 NVSwitch 上、CollNet 跑在 SHARP 网络交换机上；默认配置下若条件不满足（如同卡多 rank），NVLS 会被静默关闭（第 5 章）。[[2]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)[[1]](https://arxiv.org/pdf/2507.04786)
- **分桶重叠把通信藏进反向传播**：DDP 默认按参数逆序每 25 MiB 切一桶，160 ms 反向 + 80 ms 通信切 8 桶可将步时间从 240 ms 压到 170 ms（第 6 章）。[[6]](https://docs.pytorch.org/docs/main/generated/torch.nn.parallel.DistributedDataParallel.html)[[7]](https://arxiv.org/pdf/2006.15704)
- **挂死排查的核心是揪出落后的 rank**：PyTorch NCCL 默认 10 分钟超时崩溃，别靠调大 timeout 掩盖，应直接用 Flight Recorder 与 NCCL RAS 定位停在第 $`N-1`$ 步的进程（第 8 章）。[[8]](https://docs.pytorch.org/docs/main/distributed.html)[[9]](https://docs.pytorch.org/tutorials/unstable/flight_recorder_tutorial.html)[[10]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/ras.html)

![一次 all-reduce：三层选择定耗时，重叠定暴露多少](assets/18-nccl/fig-01.svg)

**与系列其他文档的分工**：[GPU-13｜单机｜NVLink 与 NVSwitch](./13-nvlink.md) 拆解了 NVSwitch 拓扑与 `nccl-tests` 基础；[GPU-17｜集群｜RDMA 网络：InfiniBand、RoCE 与拥塞控制](./17-rdma.md) 讲清了 RDMA、PXN 与主机侧网卡配置；节点硬件静默错与故障自愈见 [GPU-20｜集群｜可靠性与可观测：故障、静默错误与 checkpoint](./20-reliability.md)；各类并行切分如何把大流量锁在机内见 [GPU-21｜LLM｜训练并行：TP、PP、DP、ZeRO 与 FP8](./21-train-parallel.md)。

## 第 1 章 · NCCL 在一次集合通信里做了哪些选择

当 PyTorch 或 Megatron 发起一次 `all_reduce` 时，底层物理硬件（NVLink 与 RDMA 网卡）只是舞台，真正排兵布阵的是 NCCL。每次调用背后，NCCL 都在三个正交维度上做出组合决策：

| 层级 | 可选项 | 决定什么 |
|---|---|---|
| 算法（Algorithm） | `Ring`、`Tree`、`CollNet`、`NVLS`、`NVLSTree`、`PAT` | 数据在卡间的拓扑路线与通信总步数 |
| 协议（Protocol） | `Simple`、`LL`、`LL128` | 每一跳如何通知对端数据就绪，带宽打几折、延迟多低 |
| 传输（Transport） | `P2P`、`SHM`、`NVLS`、`NET`、`COLLNET` | 底层走 NVLink、PCIe、主机共享内存还是网卡 |

这套武器库随 NCCL 版本持续扩张：`Ring` 与 `Tree` 自 2.5 引入，`CollnetChain`/`CollnetDirect` 始于 2.14，`NVLS` 始于 2.17，`NVLSTree` 始于 2.18，`PAT` 则在 2.23 加入[[2]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)。传输层严格对应物理通道——机内走 `P2P`、`SHM` 或 `NVLS`，跨机走 `NET`（InfiniBand、RoCE 或回退 TCP Socket）以及 `COLLNET`[[1]](https://arxiv.org/pdf/2507.04786)。协议则在运行时由用户环境变量（`NCCL_PROTO`）、选定算法与 NCCL 内部代价模型共同敲定[[1]](https://arxiv.org/pdf/2507.04786)。

![NCCL 的三层选择：算法、协议、传输](assets/18-nccl/fig-02.svg)

三层只要配错一层，同样的硬件就能跑出数倍差距：小消息误用重同步协议会被每跳延迟吞没，大消息误用低延迟协议会被标志位吃掉一半带宽，千卡集群强锁 Ring 会被线性步数拖死。也正因如此，遇到通信变慢时最忌讳一上来就盲目硬编码 `NCCL_ALGO` 或 `NCCL_PROTO`——一次训练里既有几十 KB 的标量/norm 同步，也有数百 MB 的梯度桶规约，全局锁死某组参数往往治好了这一段、拖垮了另一段。正确姿势永远是先看清 NCCL 默认选了什么、再对照物理上限找出偏离发生在哪一层。

## 第 2 章 · 用 alpha-beta 模型定天花板

评估一次集合通信快不快，必须先有一条物理天花板曲线作参照。分布式通信最经典的标尺是 **alpha-beta 模型**：每走一跳都要付出一笔固定的启动与同步延迟 $`\alpha`$，再叠加上按字节数除以有效带宽 $`B_{\text{eff}}`$ 算出的传输时间。

### 环形 AllReduce 的时间与 busbw 上限

在 $`n`$ 张卡的环形 AllReduce 中，算法分为 reduce-scatter 与 all-gather 两阶段（NCCL 实现层面每一轮拆成 $`2k-1`$ 步，$`k`$ 为卡数[[1]](https://arxiv.org/pdf/2507.04786)）。按标准 alpha-beta 近似，每张卡共完成 $`2(n-1)`$ 跳，每跳收发 $`S/n`$ 字节的数据，总耗时为：

$$T_{\text{ring}} = 2(n - 1)\left(\alpha + \frac{S}{n \cdot B_{\text{eff}}}\right)$$

根据 `nccl-tests` 官方性能文档，工具汇报两个核心指标[[3]](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md)：

$$\text{algbw} = \frac{S}{T}, \qquad \text{busbw} = \text{algbw} \times \frac{2(n - 1)}{n}$$

乘上修正系数 $`2(n-1)/n`$ 之后，$`\text{busbw}`$ 抵消了卡数造成的算法总流量倍数，物理意义上**直接对应单条硬件链路的单向有效带宽上限**[[3]](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md)。理解这个因子的直观方式是跟踪一张卡的真实收发字节：在 reduce-scatter 阶段，每张卡发送 $`n-1`$ 块、每块 $`S/n`$ 字节；在 all-gather 阶段，每张卡再把规约好的结果继续接力发送 $`n-1`$ 块，合起来每张卡的单向总发送字节恰好是 $`\frac{2(n-1)}{n} S`$。当卡数 $`n`$ 趋于无穷大时，该系数渐近趋近于 2，说明无论环扩大到多少张卡，大消息的带宽耗时都只趋近于单卡传输两倍消息体量的时间，不会随卡数发散。以 8 卡 H100 为例，NVLink4 双向总带宽 900 GB/s[[4]](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)，即单向 **450 GB/s**；此时 $`2(n-1)/n = 14/8 = 1.75`$，因此 `busbw` 的绝对上限就是 **450 GB/s**，而 `algbw` 的上限约为 $`450 \times 8 / 14 \approx 257.1\text{ GB/s}`$。任何时候 `busbw` 都不可能凭空超过物理链路带宽（除非启用了 NVLS 等交换机内规约卸载）。

进一步将时间公式改写为有效总线带宽的显式表达，就能一眼看清从延迟受限向带宽受限过渡的拐点：

$$\text{busbw}(S) = \frac{B_{\text{eff}}}{1 + \frac{n \cdot \alpha \cdot B_{\text{eff}}}{S}}$$

当消息大小 $`S = n \cdot \alpha \cdot B_{\text{eff}}`$（半峰值消息尺寸）时，有效带宽恰好达到硬件上限的一半。卡数 $`n`$ 越大、链路带宽 $`B_{\text{eff}}`$ 越高、每跳延迟 $`\alpha`$ 越大，需要越大的消息体量才能把管道喂饱。这正是为什么在 450 GB/s 的高速机内 NVLink 上，1 MB 消息远未达到半峰值，而在 50 GB/s 的跨机网卡上，同样的 1 MB 消息却已经跑出了超过七成的链路利用率。

![8 卡环形 all-reduce：1 MB 时 busbw 只有链路的 22.6%](assets/18-nccl/fig-03.svg)

### 小消息看延迟，大消息看带宽

千万不要拿着 1 MB 的 `busbw` 去怀疑 NVLink 硬件坏了。在配套模拟器 [../18-nccl/sim_collective.py](../18-nccl/sim_collective.py) 中，对比 8 卡、1 MB 消息、450 GB/s NVLink 下各种算法与协议组合：

```bash
$ python3 sim_collective.py compare --num-ranks 8 --msg-bytes 1048576 --link-bw 450
Collective comparison at 1024 KB, 8 ranks
 Algorithm   Protocol    Time (ms)   Algbw (GB/s)   Busbw (GB/s)
----------------------------------------------------------------
      ring     Simple       0.0181          58.00         101.51
      ring         LL       0.0106          98.68         172.69
      ring      LL128       0.0122          86.14         150.74
      tree     Simple       0.0107          98.36         172.13
      tree         LL       0.0104         101.02         176.79
      tree      LL128       0.0083         125.97         220.45
```

8 卡 Ring + Simple 跑 1 MB 消息时，数据切成 8 份每块仅 128 KB，走完 14 跳耗时 `0.0181 ms`，算出的 `busbw` 只有 **101.51 GB/s**（链路峰值的 **22.6%**）——链路本身完全没毛病，单纯是因为每跳固定延迟 $`\alpha`$ 压倒了微不足道的传输时间。反过来，把同一条命令切到跨机 50 GB/s 链路（`--link-bw 50`），链路变窄后传输项占比上升，`busbw` 反而占到 50 GB/s 的 72.4%（36.19 GB/s）。等到消息放大到 1 GB（LL128 协议），8 卡 NVLink Ring 的 `algbw` 攀升至 240.65 GB/s，`busbw` 约 421 GB/s（450 GB/s 的 93.6%），精准贴近 LL128 的协议带宽天花板。因此看 `nccl-tests` 曲线必须分两段读：左端小消息验延迟，右端大消息验链路带宽。

## 第 3 章 · Ring 与 Tree：步数和带宽的取舍

Ring 算法把每张卡的两条收发通道同时塞满，在大消息带宽利用率上做到最优，却有一个躲不开的软肋：通信步数 $`2(n-1)`$ 随卡数 $`n`$ 线性增长。NVIDIA 在发布 NCCL 2.4 时直言，线性延迟让纯 Ring 难以扩展到几百张卡以上[[5]](https://developer.nvidia.com/blog/massively-scale-deep-learning-training-nccl-2-4/)。

### 双二叉树怎样同时拿走满带宽与对数延迟

早年大规模集群曾尝试用分层二维环（2D Ring）压低步数，但延迟仍不够低；而普通单二叉树虽然把步数压到了对数级 $`2\lceil \log_2 n \rceil`$，却因为超过一半的叶子节点在向上规约时只发不收、链路闲置了一半，带宽直接腰斩。

NCCL 2.4 给出的经典解法是**双二叉树（Double Binary Trees）**[[5]](https://developer.nvidia.com/blog/massively-scale-deep-learning-training-nccl-2-4/)：同时构造两棵结构互补的二叉树，让数据拆成两半并行在两棵树里流转，满足两条精妙的拓扑不变量——**没有任何节点在两棵树中同时充当内部节点，且至多只有一个节点在两棵树中同时是叶子**[[1]](https://arxiv.org/pdf/2507.04786)。于是，在一棵树里闲着的那一半链路，恰好在另一棵树里满载干活，合起来既保住了满带宽，又保留了对数级延迟。在 Summit 超算 24,576 张 GPU 的实测中，双二叉树相比 Ring 的延迟优势随卡数一路扩大，最高达到 **180 倍**[[5]](https://developer.nvidia.com/blog/massively-scale-deep-learning-training-nccl-2-4/)。

![8 卡模型：1 MB 时 Tree 快，10 MB 起 Ring 快](assets/18-nccl/fig-04.svg)

### 交界点随规模右移

用 `sim_collective.py` 在 8 卡、450 GB/s NVLink、LL128 协议下扫描消息尺寸，可以清楚看到 Ring 与 Tree 的交界点：

| 消息大小 | Ring `algbw`（GB/s） | Tree `algbw`（GB/s） | 胜出算法 |
|---|---|---|---|
| 1 MB | 86.14 | 125.97 | Tree |
| 10 MB | 204.32 | 197.61 | Ring |
| 100 MB | 236.81 | 209.52 | Ring |
| 1 GB | 240.65 | 210.80 | Ring |

在 8 卡尺度上，交界点落在 1 MB 到 10 MB 之间：1 MB 时 Tree 靠步数少反超，10 MB 以上 Ring 凭借更紧致的带宽项领跑。一旦卡数从 8 张涨到几百上千张，Ring 的 $`2(n-1)\alpha`$ 线性暴涨，交界点会大幅向右（更大消息）漂移。千万别在单机 8 卡上测出 Ring 最快，就顺手把 `NCCL_ALGO=Ring` 写进千卡作业脚本——小规模的交界点绝不能外推到大规模，交由 NCCL 按规模自动切换（或在目标卡数上用 `nccl-tests` 实测复核）才是稳妥做法。

## 第 4 章 · 协议：Simple、LL、LL128 的取舍

算法排定了路线图，协议则负责回答每一跳最底层的问题：发送端把一块数据写进接收端缓冲区后，怎样通知接收端"数据已经完整落盘，可以读了"？不同通知手段在延迟与有效载荷占比之间划出了三档选择。

### 三种协议的硬核账本

根据 ETH 与 NVIDIA 研究者合著的 NCCL 深度剖析论文[[1]](https://arxiv.org/pdf/2507.04786)，三种协议的同步机制与实测量级如下：

| 协议 | 同步机制 | 有效带宽占比 | 每跳延迟（论文实测量级） |
|---|---|---|---|
| `Simple` | 数据与标志分离，靠显式内存栅栏（Memory Fence）保序 | 接近 100% 链路峰值 | 约 6 µs |
| `LL`（Low Latency） | 每 8 字节原子写打包 **4 B 数据 + 4 B 标志** | 峰值的 25%–50%（模型取 50%） | 约 1 µs |
| `LL128` | 每 128 字节原子写打包 **120 B 数据 + 8 B 标志** | 约 95%（精确载荷比 $`120/128 = 93.75\%`$） | 约 2 µs |

三者的权衡一目了然：`Simple` 不在数据流里夹带标志位，整条链路几乎 100% 传有效载荷，但每次同步都要过沉重的内存栅栏，适合大消息吞吐；`LL` 把 4 字节数据和 4 字节标志焊在一次 8 字节原子写里，接收端轮询到标志变了就知道数据齐了，省掉栅栏、把延迟压到微秒级，代价是至少一半带宽全用来传标志位；`LL128` 则是二者的精妙折中——将原子写粒度放大到 128 字节，只花 8 字节当标志、保留 120 字节纯数据，拿回约 95% 峰值带宽的同时，把延迟压在约 2 µs[[1]](https://arxiv.org/pdf/2507.04786)。在 `sim_collective.py` 的对照实验里，8 卡 1 MB 时 `LL` 的 `busbw`（172.69 GB/s）大幅领先 `Simple`（101.51 GB/s），而当消息增大到 256 MB 时，`LL` 的耗时拉长至 `Simple` 的 1.99 倍，50% 的带宽税立刻现出原形。

![三种协议：用带宽换延迟](assets/18-nccl/fig-05.svg)

### 强开 LL128 的静默损坏风险

`LL128` 如此诱人，为什么 NCCL 不在所有机器上都默认用它？因为它的正确性建立在一条严格的硬件前提之上：**整条内存与互联路径必须保证 128 字节原子写不会被拆包或乱序重排**[[1]](https://arxiv.org/pdf/2507.04786)。在部分 PCIe 主板或跨 CPU Socket 路径无法满足这一保证的平台上，NCCL 会主动禁用 `LL128`[[1]](https://arxiv.org/pdf/2507.04786)。

NCCL 官方文档对此给出了极严厉的警告：除非怀疑某个协议存在 Bug 需要将其排除，否则不建议手动设置 `NCCL_PROTO`；在不支持 `LL128` 的硬件上强行设 `NCCL_PROTO=LL128`，不会立刻报错退出，而是会导致**静默数据损坏**——表现为莫名其妙的训练 loss 震荡或不同节点算出的梯度不一致[[2]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)。从底层机理看，当 PCIe 根复合体或主板桥芯片把一次 128 字节写拆分成两条 64 字节事务并发生乱序到达时，接收端轮询线程可能先看到了后 64 字节里更新后的 8 字节标志位，误以为整块 128 字节数据全部落盘，于是立刻把前 64 字节里的陈旧垃圾数据拿去做了浮点规约加法。这种硬件级撕裂既不触发 ECC 也不触发 Xid，极难复现，因此工程上只允许用 `NCCL_PROTO=^LL128` 做排障降级，绝不能反过来在异构集群里强制锁死 `LL128`。

## 第 5 章 · NVLS、CollNet 与 PAT：把规约交给交换机

无论是 Ring 还是 Tree，数据规约（加法）都发生在 GPU 的 SM 里，每份数据不得不在 GPU 之间来回接力。如果把加法逻辑直接塞进交换机芯片——所有卡同时把数据发给交换机，交换机在转发瞬间算完总和再一次组播广播回所有卡——通信流量与跳数就能直接减半。这就是**网内计算**（In-Network Reduction / SHARP）的思路。

### 两层交换机卸载与新算法

| 算法 | 起始版本 | 核心机制 | 硬件前提 |
|---|---|---|---|
| `CollnetChain` / `CollnetDirect` | 2.14 | 将规约卸载给支持 SHARP 的网络交换机；Chain 沿链规约再沿链广播 | 网络交换机支持 NVIDIA SHARP |
| `NVLS` | 2.17 | 机内规约卸载给 NVSwitch，跨机经 CollNet 走 SHARP 网络交换机 | 第三代 NVSwitch（NVLink4），Hopper 及以上 GPU |
| `NVLSTree` | 2.18 | 机内用 NVLink SHARP 规约，跨机用树形算法扩散 | 同上 |
| `PAT` | 2.23 | Parallel Aggregated Trees（并行聚合树） | 无特殊交换机硬件要求 |

`NVLS` 与 `CollNet` 主要用于加速 `AllReduce`，其中 `NVLS` 还支持 `ReduceScatter` 与 `AllGather`[[1]](https://arxiv.org/pdf/2507.04786)（各算法版本下界见 `NCCL_ALGO` 文档[[2]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)）。在 Hopper 架构上，第三代 NVSwitch 引入硬件组播与网内规约（NVLink SHARP），NVIDIA 公布的实测收益最高可达 **2 倍吞吐提升**，并显著压低中小消息的集合通信延迟[[4]](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)。

![NVLS 与 CollNet：把规约交给交换机](assets/18-nccl/fig-06.svg)

### 为什么 H100 上 NVLS 会悄悄失效

很多团队升级到 H100 节点和最新 NCCL 后，以为 NVLS 已经自动跑起来了，实测 `all_reduce_perf` 却停留在老水平。问题往往藏在 `NCCL_NVLS_ENABLE` 的默认策略里：其默认值为 `2`，含义是"系统不支持时不报错，仅当支持但资源分配失败时才报错"[[2]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)。更隐蔽的一条规则是：**一旦同一张物理 GPU 上起了多个 rank，NCCL 会在默认设置下静默关闭 NVLS**[[2]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)。此外，据分析论文汇总，NVLS 目前仅支持 `Simple` 协议[[1]](https://arxiv.org/pdf/2507.04786)。因此上线 H100 节点时，不要凭空假设 NVLS 已开启，务必打开 `NCCL_DEBUG=INFO` 检查初始化日志里是否真正分配了 NVLS 通道，并同步排查 Fabric Manager 状态与单卡 rank 数（参见 GPU-13）。

## 第 6 章 · 分桶重叠：把梯度通信藏进反向计算

前面五章把单次 AllReduce 压到了硬件极限，但在数据并行训练里，比"通信更快"更狠的一招是**让通信从关键路径消失**——趁 GPU 还在算前面层的反向传播时，把已经算完的后面层梯度同步送进网卡做 AllReduce。

### DDP 逆序分桶与物理边界

PyTorch DDP（`DistributedDataParallel`）把所有模型参数切分成若干个固定容量上限的**梯度桶（Bucket）**，由 `bucket_cap_mb` 控制，默认值为 **25 MiB**[[6]](https://docs.pytorch.org/docs/main/generated/torch.nn.parallel.DistributedDataParallel.html)。分桶时特意按 `model.parameters()` 的**逆序**装桶[[7]](https://arxiv.org/pdf/2006.15704)：因为模块通常按前向顺序注册，逆序正好贴合反向传播逐层吐出梯度的先后次序。每当一个桶内全部参数的梯度就绪，DDP 立刻在独立通信流上触发该桶的 AllReduce，与其余层的反向矩阵乘并行推进。

桶大小是一个经典的双边权衡[[7]](https://arxiv.org/pdf/2006.15704)：

- **桶太大**：必须苦等大量层算完才能攒满第一桶、启动第一次通信，开头空闲太长，末尾最后一个桶又太大，露出一条长尾巴。
- **桶太小**：通信被剁得支离破碎，每个小桶都要单独付一次集合通信启动延迟 $`\alpha`$，甚至落进第 2 章里 `busbw` 只有两成的小消息低效区，步时间反而越调越慢。

在理想资源不争抢的流水线模型下，设反向总计算时间为 $`T_{\text{comp}}`$、梯度总通信时间为 $`T_{\text{comm}}`$、均匀分为 $`B`$ 个桶，总步时间严格受物理上下界约束：

$$T_{\text{total}} = \max(T_{\text{comp}}, T_{\text{comm}}) + \frac{\min(T_{\text{comp}}, T_{\text{comm}})}{B}$$

显然有 $`\max(T_{\text{comp}}, T_{\text{comm}}) \le T_{\text{total}} \le T_{\text{comp}} + T_{\text{comm}}`$——无论切多少个桶，总时间都不可能短于计算与通信二者的较大值。配置得当时，DDP 在 256 张卡上即可做到接近线性扩展[[7]](https://arxiv.org/pdf/2006.15704)。

![分桶重叠：160 ms 反向 + 80 ms 通信，8 个桶后步时间 170 ms](assets/18-nccl/fig-07.svg)

### 算例：8 个桶藏住 87.5% 的通信

设某模型一步反向计算耗时 `160 ms`（32 层 × 5 ms），梯度 AllReduce 总计 `80 ms`。如果不做重叠，串行总耗时为 `240 ms`。运行配套模拟器 [../18-nccl/sim_overlap.py](../18-nccl/sim_overlap.py) 对比不同桶数下的隐藏比例：

```bash
$ python3 sim_overlap.py example
Example: DDP training with gradient bucketing (GPU-18 Chapter 6)
(32 layers × 5.0 ms = 160.0 ms backward compute, 80.0 ms total all-reduce)

Scenario           Total (ms)   Exposed (ms)   Comm hidden %    Speedup
------------------------------------------------------------------------
Buckets=1               240.0           80.0            0.0%      1.00x
Buckets=4               180.0           20.0           75.0%      1.33x
Buckets=8               170.0           10.0           87.5%      1.41x
Buckets=16              165.0            5.0           93.8%      1.45x
Buckets=32              162.5            2.5           96.9%      1.48x
```

切 8 个桶时，每桶对应 20 ms 计算与 10 ms 通信：第 1 桶在第 20 ms 算完立刻通信、第 30 ms 结束，完全藏在第 2 桶的计算窗口内；一路推进下去，只有最后一个桶的 **10 ms** 暴露在反向结束之后，总步时间从 240 ms 降至 **170 ms**，**87.5%** 的通信被隐藏，带来 **1.41x** 加速。

生产模型里让分桶重叠失效的常见原因通常有三个：第一，模型在 `forward` 中动态跳过某些子模块，或层注册顺序与实际执行顺序倒置，导致第一批算完的梯度散落在靠后的桶里，前几个桶迟迟凑不齐、整个反向前半段完全没有通信发出（PyTorch DDP 会在首轮迭代后尝试按实际梯度就绪顺序重建桶来缓解）；第二，把 `bucket_cap_mb` 调得过小（例如 1–2 MiB），虽然理论上尾巴变短，但每个小桶落入第 2 章的延迟主导区，累加的启动开销反超省下的尾巴时间；第三，反向计算与通信争抢同一批 SM 或显存带宽，导致两者并行时各自拉长。因此调优分桶必须打开 `nsys` 时间线（GPU-14），亲眼确认第一个 `ncclKernel_AllReduce` 是否紧跟最后几层反向结束就立刻起跑，且最后一个通信核超出反向尾部的暴露时间足够窄。

## 第 7 章 · 规模变大以后：延迟成为主角

单机 8 卡跑通之后，很多团队会按固定带宽做除法去估算千卡训练的通信耗时，结果扩规模后步时间大幅超出预期。根本原因在于**规模扩大把矛盾从带宽项彻底扭转成了延迟项与控制开销**。

当消息总大小 $`S`$ 固定而卡数 $`n`$ 增加时，Ring 算法下每张卡切到的块大小 $`S/n`$ 越来越细，步数 $`2(n-1)`$ 却一路线性攀升。在 `test_collective.py` 的规模测试中（固定 1 MB、跨机 50 GB/s、每跳 1 µs），2、4、8、16 卡的 Ring `algbw` 依次从 45.6 GB/s 跌落到 28.0、20.7、15.1 GB/s。真实万卡集群的物理跨机延迟远不止 1 µs——Llama 3 论文记录，最外层的流水并行（PP）与数据并行（DP）跨越交换机多跳后，单跳网络延迟可达**数十微秒**[[11]](https://arxiv.org/pdf/2407.21783)。

![固定 1 MB：卡数越多，环的 algbw 越低](assets/18-nccl/fig-08.svg)

跨过数百卡门槛后，单纯调几个 NCCL 环境变量已经救不了场，必须从三层同时发力：

1. **算法换轨**：从线性步数的 Ring 切向对数步数的双二叉树、二维分层环或网内规约[[5]](https://developer.nvidia.com/blog/massively-scale-deep-learning-training-nccl-2-4/)。
2. **并行拓扑对齐**：把通信频率最高的张量并行压在单机 8 卡 NVLink 内，只把粒度粗、可重叠的 DP 与 PP 放到跨机网络上（详见 GPU-21）。
3. **通信库深度定制**：Meta 在 Llama 3 训练中维护了自己的 NCCL 分支 **NCCLX**[[11]](https://arxiv.org/pdf/2407.21783)。论文指出，原版 NCCL 在 FSDP 的 all-gather/reduce-scatter 以及 PP 点对点传输中，分块与多阶段拷贝会产生大量细小控制报文、额外显存拷贝和 SM 周期消耗；NCCLX 针对真实多跳网络延迟重写了分块与传输流水线，并在网络 QoS 层为**小控制消息赋予更高优先级**，彻底避免关键握手报文在深缓冲核心交换机里被大象流队头阻塞[[11]](https://arxiv.org/pdf/2407.21783)。

## 第 8 章 · 挂死排查：从超时日志找到卡住的 rank

分布式集合通信是一场全员到齐才发车的接力赛。只要上千个 rank 里有一个没进调用、进调用的顺序跟别人反了、或者底层某张网卡掉线卡死，其余全部 rank 就会在同步点死等，直到触发 watchdog 超时整作业崩溃。

### 超时机制与按症状选工具

PyTorch 分布式进程组对 NCCL 后端的默认超时时间是 **10 分钟**（其他后端 30 分钟）[[8]](https://docs.pytorch.org/docs/main/distributed.html)。一旦越线，watchdog 会触发异步中止并拉垮进程（底层对应 NCCL 的 `ncclCommGetAsyncError` 与 `ncclCommAbort`[[5]](https://developer.nvidia.com/blog/massively-scale-deep-learning-training-nccl-2-4/)），因为异步 CUDA 流出错后继续跑用户代码会污染状态。在 Llama 3 的大规模训练故障统计中，NCCL watchdog 超时出现 7 次（占总中断的 1.7%），归因标记为"未知"[[11]](https://arxiv.org/pdf/2407.21783)——这说明超时本身永远只是症状，绝不是根因。

遇到超时切忌盲目调大 timeout：如果是代码分支不一致漏调了一次 `all_reduce`，把超时从 10 分钟拉到 2 小时只会白烧几百张卡的空转机时。正确做法是保持合理超时，按卡死发生的阶段选用对应探针：

| 症状阶段 | 首选工具 | 核查焦点 |
|---|---|---|
| 初始化卡住 | `NCCL_DEBUG=INFO` + `NCCL_DEBUG_SUBSYS=INIT,BOOTSTRAP,NET` | Bootstrap 建连、选中的网卡、各 rank 握手是否齐备[[12]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/logging.html) |
| 运行中活锁/卡死 | **NCCL RAS**（2.24+，本机默认监听 `28028` 端口，`ncclras` 客户端查询） | 作业运行期实时揪出无响应进程与异常通信组[[10]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/ras.html) |
| 超时崩溃后验尸 | **PyTorch Flight Recorder**（环形缓冲 + 超时自动转储 + `fr_trace.py` 汇总） | 对比全员最后完成与正在等待的集合通信序号，定位停在 $`N-1`$ 步的罪魁 rank[[9]](https://docs.pytorch.org/tutorials/unstable/flight_recorder_tutorial.html) |
| 传输层报错 | `NCCL_DEBUG_SUBSYS=NET` | 网卡选择、建链握手、RDMA/Socket 报错详情 |

![挂死排查：按症状选工具，找到落后的那个 rank](assets/18-nccl/fig-09.svg)

开启 PyTorch Flight Recorder 几乎零开销，强烈建议列为生产训练作业的默认模板：

```bash
# 1. 生产作业默认开启 Flight Recorder（每 rank 环形缓冲默认 2000 条记录，超时自动 dump）
export TORCH_NCCL_TRACE_BUFFER_SIZE=2000
export TORCH_NCCL_DUMP_ON_TIMEOUT=1
export TORCH_NCCL_DEBUG_INFO_TEMP_FILE=/var/log/nccl_trace/dump_

# 2. 作业超时崩溃后，汇总所有 rank 的转储文件，直接列出落后的 rank 与卡住的调用栈
python3 -m torch.distributed.flight_recorder.fr_trace /var/log/nccl_trace/

# 3. 若作业尚在挂死中（NCCL 2.24+），直接用 ncclras 探测本机 28028 端口查看卡死状态
ncclras -p 28028
```

拿到 `fr_trace` 汇总表后，如果绝大多数 rank 都卡在第 $`N`$ 次集合通信，唯独某个 rank 停在第 $`N-1`$ 次（或压根没发起第 $`N`$ 次），立刻就能把它揪出来——接着检查该 rank 的 Python 调用栈（代码条件分支错位）或它所在节点的硬件/网卡健康度（回到 GPU-16、GPU-17 与 GPU-20）。

按挂死发生的阶段还可以快速区分三类典型故障签名：如果作业连第一步计算都没进、卡在 `init_process_group` 或第一次通信建环，八成是带外控制面网络（OOB Bootstrap）选错了网卡（如误选了 Docker 虚拟网桥或不可达私网口），打开 `NCCL_DEBUG_SUBSYS=INIT,BOOTSTRAP,NET` 并显式用 `NCCL_SOCKET_IFNAME` 绑定管理网卡即可秒解；如果训练稳定跑了几百步后突然在某一次 `all_reduce` 停住、且 Flight Recorder 显示所有 rank 都已经进入第 $`N`$ 次调用却无一返回，则重点转向底层物理通道（某条 IB/RoCE 链路闪断、PFC 死锁或某张 GPU 触发 Xid 74/79 掉线）；如果只有一个 rank 根本没进第 $`N`$ 次调用，则基本可锁定为应用层控制流不对称（例如某张卡的数据集提前读到 EOF、早停条件各卡不一致，或在条件判断里漏包了同步操作）。

## 第 9 章 · 环境变量：先看清再改

NCCL 暴露了上百个环境变量，互联网上流传着各种"提速万能配方"。直接照抄别人的配置极其危险：环境变量的行为强依赖于集群拓扑、网卡类型和 NCCL 版本，盲目照搬轻则性能倒退，重则报错甚至静默算错。

调参必须守住两条铁律：**先看清 NCCL 默认选了什么，再一次只改一个变量**。不设置 `NCCL_DEBUG_SUBSYS` 时，`NCCL_DEBUG=INFO` 默认只打印 `INIT,BOOTSTRAP,ENV`[[2]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)。做性能诊断时加上 `TUNING`（输出每个消息区间选中的算法、协议、通道数与线程数[[12]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/logging.html)），看拓扑加 `GRAPH`，查跨机网卡加 `NET`：

| 环境变量 | 作用 | 谨慎修改边界 |
|---|---|---|
| `NCCL_DEBUG` / `NCCL_DEBUG_SUBSYS` | 日志级别与子系统过滤 | 任何性能分析与排障的第一步 |
| `NCCL_ALGO` | 限定可用算法（2.24+ 支持按集合操作分别指定） | 2.24 起若未含 `Ring` 且无可用备选会**直接失败**而非静默退回 Ring[[2]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html) |
| `NCCL_PROTO` | 限定可用协议 | 官方不建议设置；仅在怀疑某协议有缺陷时排除它，严禁盲开 `LL128`[[2]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html) |
| `NCCL_MIN_NCHANNELS` / `NCCL_MAX_NCHANNELS` | 通信通道数（2.25+ 上限 64，此前为 32[[2]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)） | 确认因通道不足喂不饱带宽时按需调整 |
| `NCCL_NVLS_ENABLE` | 控制 NVLink SHARP（默认 `2`） | 排查 H100 上 NVLS 是否被静默关闭时核查 |

每改动一个环境变量，都必须在**完整消息大小扫描**和**目标节点规模**上重跑 `nccl-tests` 并核对数值正确性，确认有真实收益后再附带原因写入版本控制的作业模板。

![环境变量：先看 NCCL 选了什么，再一次改一个](assets/18-nccl/fig-10.svg)

## 第 10 章 · 上线前核对清单与自测

前九章按三层选择、上限模型、分桶重叠与排障工具链完整梳理了 NCCL 的性能与稳定性边界。上线前逐条核对下表，并用配套模拟器把核心公式跑通。

### 核对清单

| 检查项 | 查验手段 | 放行标志 |
|---|---|---|
| `busbw` 全区间基线 | `nccl-tests` 扫全消息大小（第 2 章） | 大消息 `busbw` 贴近链路单向带宽，小消息延迟合理 |
| 摸清默认选择 | `NCCL_DEBUG=INFO` + `NCCL_DEBUG_SUBSYS=TUNING`（第 9 章） | 各消息区间选中的算法、协议与通道数已归档 |
| 目标规模延迟验证 | 在生产节点规模上实测中小消息（第 3、7 章） | 延迟未随规模线性失控，未误锁单机 Ring |
| 协议未被错误硬编码 | 审计作业模板中的 `NCCL_PROTO`（第 4 章） | 保持默认，或仅用于排除已确认有缺陷的协议 |
| NVLS 真正生效 | 检查 H100 节点初始化日志（第 5 章） | NVLS 通道成功启用，无同卡多 rank 静默回退 |
| 梯度通信藏进反向 | `nsys` 时间线 + `bucket_cap_mb` 调优（第 6 章） | 反向结束后仅暴露最后一个桶的通信尾巴 |
| 挂死可一键验尸 | 默认开启 Flight Recorder 与 NCCL RAS（第 8 章） | 超时自动转储各 rank 调用序号，支持实时 `ncclras` 探测 |
| 环境变量有据可查 | 版本化管理作业模板（第 9 章） | 每条覆盖项均注明收益证据与适用版本 |

### 代码练习

进入 [../18-nccl/](../18-nccl/)，所有模拟器和 9 组单元测试仅需 Python 3.9+ 标准库即可直接运行：

```bash
cd 18-nccl
# 1. 运行全部 9 组单元测试（验证 nccl-tests 公式、Ring/Tree 交界、协议折扣与重叠物理边界）
python3 test_collective.py

# 2. 对比 8 卡 1 MB 在 NVLink (450 GB/s) 与跨机 400G (50 GB/s) 下的算法与协议
python3 sim_collective.py compare --num-ranks 8 --msg-bytes 1048576 --link-bw 450
python3 sim_collective.py ring --num-ranks 8 --msg-bytes 1048576 --link-bw 50

# 3. 扫 1 KB 到 1 GB 消息曲线，观察延迟主导区到带宽主导区的拐点
python3 sim_collective.py ring --msg-range --num-ranks 8 --protocol LL128 --link-bw 450

# 4. 运行 DDP 分桶重叠算例与桶数扫描（验证 160 ms + 80 ms / 8 桶 = 170 ms）
python3 sim_overlap.py example
python3 sim_overlap.py bucket-sweep --num-layers 32
```

推荐动手做三个扩展验证：

1. **寻找规模拐点**：运行 `sim_collective.py compare --num-ranks N --msg-bytes 10485760 --link-bw 50`，把 `N` 从 `8` 依次拉到 `64`、`256`、`1024`，观察固定 10 MB 消息时 Ring 是在哪一规模被 Tree 反超的。
2. **验证协议代价翻转**：对比 `--msg-bytes 1048576`（1 MB）与 `--msg-bytes 268435456`（256 MB）下 `Simple`、`LL`、`LL128` 的耗时排名，验证小消息 `LL` 最快、大消息 `LL` 耗时翻倍的物理拐点。
3. **验证通信主导时的重叠边界**：用 `sim_overlap.py timeline --num-layers 32 --compute-time-ms 2.0 --comm-time-ms 160.0 --num-buckets 8`（计算 64 ms < 通信 160 ms），观察此时总时间如何受限于 $`T_{\text{comm}} + T_{\text{comp}}/B`$，以及为什么光靠调大桶数无法把总时间压到 160 ms 以下。

### 自测题

1. NCCL 在一次集合通信中做哪三层选择？每一层分别决定什么？
2. 8 卡 H100 机内 AllReduce 的 `busbw` 与 `algbw` 物理上限各是多少？为什么 1 MB 时 `busbw` 远低于上限？
3. 为什么纯 Ring 在数百卡以上会遇到瓶颈？双二叉树依靠哪两条结构不变量同时拿到满带宽与对数延迟？
4. `LL` 与 `LL128` 如何省去内存栅栏？各自付出多少带宽代价？为什么不能在未知平台上强设 `NCCL_PROTO=LL128`？
5. 反向计算 160 ms、总梯度通信 80 ms、均分 8 桶时，理想步时间是多少？把桶切得极小为何反而可能拖慢训练？
6. 千卡作业跑着跑着触发 NCCL 10 分钟超时崩溃，为什么不应直接调大 timeout？用 Flight Recorder 如何锁定罪魁 rank？

### 下一步

硬件、RDMA 网络与集合通信库三层全部就绪之后，进入集群编排层：在多租户的 Kubernetes 集群上，GPU 如何经 Device Plugin 与 DRA 安全暴露给容器，调度器如何把一个分布式作业的所有 Pod 按 Gang Scheduling 与网络拓扑严丝合缝地摆进同一个 leaf 或 pod 里。下一篇 [GPU-19｜集群｜Kubernetes 上的 GPU：设备插件与拓扑感知调度](./19-k8s.md) 展开讲解。

## 参考文献

按正文首次引用顺序编号，资料截至 2026 年 11 月中。

[1] Hu et al. Demystifying NCCL: An In-depth Analysis of GPU Communication Protocols and Algorithms. arXiv 2507.04786 (2025) [arxiv.org/pdf/2507.04786](https://arxiv.org/pdf/2507.04786)

[2] NVIDIA. NCCL User Guide: Environment Variables [docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)

[3] NVIDIA. nccl-tests: Performance reported by NCCL tests [github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md)

[4] NVIDIA Technical Blog. NVIDIA Hopper Architecture In-Depth (2022) [developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)

[5] NVIDIA Technical Blog. Massively Scale Your Deep Learning Training with NCCL 2.4 (2019) [developer.nvidia.com/blog/massively-scale-deep-learning-training-nccl-2-4/](https://developer.nvidia.com/blog/massively-scale-deep-learning-training-nccl-2-4/)

[6] PyTorch. torch.nn.parallel.DistributedDataParallel [docs.pytorch.org/docs/main/generated/torch.nn.parallel.DistributedDataParallel.html](https://docs.pytorch.org/docs/main/generated/torch.nn.parallel.DistributedDataParallel.html)

[7] Li et al. PyTorch Distributed: Experiences on Accelerating Data Parallel Training. VLDB 2020 [arxiv.org/pdf/2006.15704](https://arxiv.org/pdf/2006.15704)

[8] PyTorch. Distributed communication package: torch.distributed [docs.pytorch.org/docs/main/distributed.html](https://docs.pytorch.org/docs/main/distributed.html)

[9] PyTorch Tutorials. Flight Recorder for Debugging Stuck Jobs [docs.pytorch.org/tutorials/unstable/flight_recorder_tutorial.html](https://docs.pytorch.org/tutorials/unstable/flight_recorder_tutorial.html)

[10] NVIDIA. NCCL User Guide: Troubleshooting, RAS [docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/ras.html](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/ras.html)

[11] Llama Team, AI @ Meta. The Llama 3 Herd of Models. arXiv 2407.21783 (2024) [arxiv.org/pdf/2407.21783](https://arxiv.org/pdf/2407.21783)

[12] NVIDIA. NCCL User Guide: Troubleshooting, Logging [docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/logging.html](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/logging.html)

---

[在 Colab 里跑本章 CPU 练习](https://colab.research.google.com/github/zyaochen/zero-to-gpu/blob/main/colab/18-nccl.ipynb) · 上一章：[GPU-17｜集群｜RDMA 网络：InfiniBand、RoCE 与拥塞控制](./17-rdma.md) · [目录](./README.md) · 下一章：[GPU-19｜集群｜Kubernetes 上的 GPU：设备插件与拓扑感知调度](./19-k8s.md)
