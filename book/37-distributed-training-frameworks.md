# GPU-37｜集群｜分布式训练框架实战：FSDP2、Megatron-Core、TorchTitan 与千卡容错 MFU 账本

> **这篇文档解决什么问题**：读完 GPU-21 的并行维度公式与 GPU-20 的集群可靠性模型后，工程团队真正把 70B 稠密模型或数百亿 MoE 推上百卡到千卡训练时，立刻会撞上框架选型与系统工程实施的四道硬墙：第一，FSDP2、TorchTitan 与 Megatron-Core 同样标榜支持多维并行，究竟在张量切分抽象、编译器兼容性与通信重叠上限上差在哪里；第二，同样的 64 张 H100 跑 Llama-70B，为什么裸 FSDP2 单卡显存吃掉 41.3 GiB 而三维并行压到 19.4 到 23.5 GiB，激活检查点该选选择性重算还是全量重算；第三，拉到 1,024×H100 规模时，为什么裸 FSDP2 的端到端 MFU 跌到 44.9%，而 Interleaved 1F1B 虚拟流水线与 3D 并行能把它推回 61.6%；第四，在千卡集群每四小时出现一次节点故障的现实下，百秒级同步 Checkpoint 会把有效训练率 ETTR 拖垮到 85.00%，而两阶段异步内存快照（DCP）凭什么把它一举拉到 97.17%。本篇用纯标准库模拟器与逐笔账本，把三大工业级训练框架的选型边界、显存通信公式、千卡 MFU 拆解和 Young-Daly 异步容错一次讲透。

**阅读地图**：导读先给出五条量化结论；第 1 章拆解 FSDP2、TorchTitan 与 Megatron-Core 三套框架的底层抽象与选型边界；第 2 章算清 64 卡与千卡上的单卡显存四笔账，并拆解标准 1F1B、Interleaved 1F1B 与 ZeroBubble 流水线气泡公式；第 3 章拆解 1,024×H100 训练单步时间线与 MFU 失血项，定位核效率、重算、暴露通信与慢卡长尾；第 4 章用 Young-Daly 最优周期公式对比同步停机落盘与两阶段异步内存快照（PyTorch DCP 与 Megatron Async），量化千卡集群的有效好吞吐 ETTR；第 5 章贴出 `sim_train_frameworks.py` 全部实跑输出与不变量校验；第 6 章给出生产排障表、启动与调优清单、自测题及诚实边界声明。

**代码**：配套目录 [`37-distributed-training-frameworks/`](../37-distributed-training-frameworks/) 包含纯 Python 3.10+ 标准库模拟器 `sim_train_frameworks.py` 与 6 个单元测试 `test_gpu37.py`，在线运行见 [Colab 入口](https://colab.research.google.com/github/zyaochen/zero-to-gpu/blob/main/colab/37-distributed-training-frameworks.ipynb)。

**主线位置**：本篇位于 L6 进阶专题，承接 GPU-18（[NCCL](./18-nccl.md)）、GPU-20（[可靠性与可观测](./20-reliability.md)）、GPU-21（[训练并行](./21-train-parallel.md)）与 GPU-22（[MoE 与专家并行](./22-moe-ep.md)），把单点并行公式收口到工业级多机分布式训练框架的端到端时间账 $`T = T_{\text{compute}} + W_{\text{mem}} + W_{\text{host}} + W_{\text{comm}} + W_{\text{idle}}`$ 上：前三章消 $`W_{\text{mem}}`$ 与 $`W_{\text{comm}}`$ 抬高 MFU，第四章消停机与回滚带来的 $`W_{\text{idle}}`$ 抬高 ETTR，两者相乘才是千卡训练真正的有效产出 Goodput。

## 导读：五条量化结论

1. **框架选型按并行维数与编译侵入性划界**：8 到 128 卡稠密模型微调与快速实验首选原生 **FSDP2**（逐参数 `DTensor` 零扁平碎片、`torch.compile` 零阻碍）；中大型多维预训练选 **TorchTitan**（`DeviceMesh` 自由组合 TP、FSDP2、PP 与 CP，保留标准 `nn.Module`）；千卡至万卡级 MoE 压榨与极限 MFU 选 **Megatron-Core**（5D 并行加 TransformerEngine 融合核，但承担架构适配成本）。
2. **激活检查点叠加 Sequence Parallelism 让显存水位腰斩**：在 64×H100 上训练 Llama-70B，单卡裸 FSDP2（选择性重算）需占用 **41.3 GiB**（其中激活高达 25.0 GiB）；切到 TorchTitan 2D（TP8 乘 DP8 FSDP2）后，张量并行与序列并行把单卡激活压到 **3.1 GiB**，总显存降至 **19.4 GiB**，留出充裕空间放大微批或拉长上下文；Megatron 3D 全重算更可把激活进一步压到 **0.6 GiB**。
3. **虚拟流水线把 8 级 PP 气泡砍去七成**：在 8 级流水并行、32 个微批条件下，标准 1F1B 的理论气泡率高达 **17.95%**；引入 Interleaved 1F1B 虚拟切分（`v = 4`）后，气泡率骤降至 **5.19%**（不足原来的三分之一），ZeroBubble 通过将反向拆分为输入梯度 B 与权重梯度 W 也能把气泡压到 **6.28%**。
4. **千卡规模下三维并行 MFU 领先裸 FSDP2 16.7 个百分点**：在 1,024×H100 上跑 Llama-70B（全局批量 4M tokens），裸 FSDP2 因跨机全收集暴露通信叠加全重算 33% 算力税，单步耗时 3,877.6 ms、端到端 MFU 仅 **44.9%**（1,056 tok/s/GPU）；Megatron 3D（TP8 乘 PP4 虚拟 4 级 乘 DP32）把单步压至 2,824.6 ms、MFU 拉到 **61.6%**（1,450 tok/s/GPU），TorchTitan 2D 组合也能稳居 **59.9%**。
5. **两阶段异步 Checkpoint 把千卡 ETTR 从 85.00% 推上 97.17%**：在集群平均故障间隔 MTBF 为 4.0 小时的千卡环境下，传统同步落盘（单次停顿 120 s）即便按 Young-Daly 调到最优 31.0 分钟周期，有效训练率 ETTR 也锁死在 **85.01%**；改用两阶段异步 DCP（GPU 仅在 HBM 到锁页内存快照停顿 **1.8 s**，后台独立刷盘），Young-Daly 最优周期缩短到 **3.8 分钟**，检查点停顿与故障回滚损失双双压到 **0.79%**，ETTR 跃升至 **97.17%**。

---

## 第 1 章 三大分布式训练框架的抽象边界与选型坐标

把同一个 70B Transformer 交给 FSDP2、TorchTitan 或 Megatron-Core，三者在底层都做完全相同的矩阵乘与集合通信，但它们在「参数怎么切、通信怎么触发、模型代码要改多少」三条设计轴上走出了截然不同的工程路线。选错框架的代价极高：小团队在 32 卡上硬啃 Megatron-Core，半年都在修自定义模型结构适配；千卡 MoE 集群硬跑单维 FSDP，RDMA 网络被 All-Gather 淹没，一半 GPU 时间花在干等通信。

![FSDP2、TorchTitan 与 Megatron-Core 按并行维数与编译侵入性划界](assets/37-distributed-training-frameworks/fig-01.svg)

### 1.1 FSDP2：告别扁平大缓冲的 `DTensor` 逐参数分片

早期 PyTorch FSDP1 沿袭 ZeRO-3 思路，把同一模块内所有参数强行拼进一块连续的 `FlatParameter` 大张量再切分。这种设计在实战中制造了三桩顽疾：
1. **显存碎片与类型冻结**：不同 dtype、不同冻结状态（例如 LoRA 适配器与冻结底座混合）的参数无法混拼进同一块 `FlatParameter`，稍有不慎就触发额外拷贝或显存池碎片暴涨；
2. **打破 `torch.compile` 追踪边界**：`FlatParameter` 在前向钩子里动态改写张量底层存储指针，Dynamo 很难在不产生 graph break 的情况下穿透追踪；
3. **Checkpoint 拓扑强绑定**：保存时必须先 All-Gather 或按扁平偏移落盘，换卡数重训时做弹性重分片极其脆弱。

**FSDP2（`fully_shard`）** 的核心革新在于彻底抛弃 `FlatParameter`，改用 PyTorch 原生 **`DTensor`（Distributed Tensor）** 按每个参数独立在第 0 维做分片。每张卡只持有该参数的一段标准分片视图：
- 前向计算前通过轻量 `AllGather` 拼回完整权重，算完立刻释放临时聚合缓冲；
- 反向传播后执行 `ReduceScatter` 把梯度归约并直接落进各卡对应的分片槽位；
- 因为所有参数始终是合法的独立 `DTensor`，原生支持混合精度、参数冻结、`torch.compile` 整图编译与 FP8 动态缩放，且无需改写一行模型前向数学逻辑。

但单维 FSDP2 的物理软肋同样清晰：当数据并行度扩到 512 甚至 1,024 卡时，每一层前向和反向都要跨节点跑全量 `AllGather` 与 `ReduceScatter`，且全局批量受收敛性约束不能无限放大，导致单卡微批变小、计算时间变短、通信再也藏不住计算后面。因此在跨多机柜场景，FSDP2 必须叠加 **HSDP（Hybrid Sharded Data Parallel，机内分片加机间复制）** 或与张量并行组合成二维、三维网格。

### 1.2 TorchTitan：以 `DeviceMesh` 组合式拼装 3D 与 4D 并行

**TorchTitan** 是 PyTorch 官方给出的生产级大规模预训练参考栈，它不另起炉灶重写一套私有模型库，而是把 **N 维 `DeviceMesh`** 作为统一坐标原点，将四项正交能力以无侵入方式叠加在标准 `nn.Module` 上：
- **机内维度跑 TP 加 Sequence Parallelism**：在 8 卡 NVLink 域内自动改写 `RowwiseParallel` 与 `ColwiseParallel` 线性层；
- **跨机维度跑 FSDP2 或 HSDP**：在节点间切分权重与优化器状态，并由 `torch.compile` 负责局部算子融合与通信调度；
- **长上下文维度叠加 Context Parallel（CP）**：将 128K 以上序列切分到环形或全收集注意力组，避免激活显存爆棚；
- **默认接入 PyTorch DCP（Distributed Checkpoint）**：异步落盘原生支持跨拓扑重加载（例如 512 卡保存、换 384 卡弹性续训），免去线下转换脚本。

TorchTitan 的定位很明确：只要你的模型架构仍在高频迭代（例如尝试新注意力变体、新位置编码或新多模态编码器），同时又需要稳健地跑到数百卡甚至上千卡规模，它是「研发敏捷度」与「硬件效率」之间平衡点最好的一条路线。

### 1.3 Megatron-Core：为万卡稠密与 MoE 压榨而生的 5D 极致栈

当算力池迈过千卡门槛、单次预训练烧掉数百万美元电费与折旧费时，**哪怕 5 个百分点的 MFU 差距都值数十万美元**。此时 **Megatron-Core** 依然是工业界最硬核的压榨工具，其优势集中体现在三个层面：
1. **完备的 5D 并行协同（TP、PP、CP、EP、DP）**：不仅把张量、流水、上下文与数据并行彻底打通，更针对 DeepSeek 与 Mixtral 这类稀疏 MoE 架构深度优化了 **Expert Parallelism（EP）加 Token Dispatcher**，通过双流把跨机 All-to-All 专家路由通信严丝合缝藏进稠密共享专家与注意力计算里；
2. **Interleaved 1F1B 虚拟流水与分布式优化器**：在同一批 GPU 上交错排布多个不连续层段，把流水线启动与排空气泡直接除以虚拟段数 `v`，同时用 Distributed Optimizer（等价 ZeRO-1）在数据并行组内摊薄 FP32 优化器状态，避免全参数跨机重复收集；
3. **TransformerEngine 硬件级融合核**：在 Hopper 与 Blackwell 上深度绑定 FP8 延迟缩放、块级缩放（MXFP8）、融合 SwiGLU 与融合 RoPE，把 GEMM 有效核效率推到 H100 标称峰值的八成上下。

它的反面代价同样真实：Megatron-Core 对模型定义有很强的侵入性（强制接入自研 `TransformerLayer`、自定义权重布局与词表并行封装），一旦研究团队提出非常规网络结构，框架适配与精度对拍的工程周期明显长于原生 PyTorch 路线。

| 评估维度 | FSDP2（原生 PyTorch） | TorchTitan（组合式参考栈） | Megatron-Core（5D 极致栈） |
|---|---|---|---|
| 核心并行抽象 | 逐参数 `DTensor` 分片 | N 维 `DeviceMesh` 正交拼装 | 5D 并行专有执行图（TP、PP、CP、EP、DP） |
| 模型代码侵入度 | 极低（直接包标准 `nn.Module`） | 低（按并行计划声明式映射） | 高（须遵循 Megatron 层与权重规范） |
| `torch.compile` 兼容性 | 原生友好、几乎无图断裂 | 原生深度集成 | 部分模块需避开自定义 CUDA 扩展冲突 |
| MoE 专家并行深度 | 需手工拼装或依赖外围补丁 | 持续演进中 | 最成熟（融合 Token 重排与 All-to-All 重叠） |
| 最佳甜点集群规模 | 8 到 128 卡（微调、对齐、中等预训练） | 64 到 2,048 卡（高速迭代大模型预训练） | 512 到 16,384+ 卡（旗舰稠密与超大 MoE 预训练） |

---

## 第 2 章 显存四笔账与流水线气泡公式：把 OOM 和空转扼杀在起跑线

集群训练启动前，绝对不要靠「先跑起来看报不报 OOM，报了就胡乱开全重算」碰运气。在混合精度（BF16 权重与梯度加 FP32 AdamW 优化器）标准口径下，单张 GPU 的训练显存与流水线气泡完全可以靠精确解析式在 CPU 上一秒算透。

### 2.1 混合精度 AdamW 的 16 B 静态账与激活检查点账

对于参数量为 $`P`$ 的模型，标准 BF16 混合精度训练配 AdamW 优化器，全量未分片静态状态严格占 **16 B 每参数**：
- **BF16 权重**：2 B；
- **BF16 梯度**：2 B；
- **FP32 优化器状态**（主权重副本 4 B 加一阶动量 $`m`$ 4 B 加二阶方差 $`v`$ 4 B）：12 B。

当引入张量并行度 $`t = \text{TP}`$、流水并行度 $`p = \text{PP}`$ 与数据并行度 $`d = \text{DP}`$，并结合 ZeRO 分片级别 $`Z \in \{1, 2, 3\}`$（其中 Megatron 分布式优化器对应 $`Z = 1`$，FSDP2 对应 $`Z = 3`$）时，单卡静态显存三笔账满足：

$$
M_{\text{static}} = \frac{P}{t \cdot p}\left(
\frac{2}{d^{\mathbb{I}[Z \ge 3]}} + \frac{2}{d^{\mathbb{I}[Z \ge 2]}} + \frac{12}{d^{\mathbb{I}[Z \ge 1]}}
\right) \text{ Bytes}
$$

第四笔账是**激活显存**，也是最容易被低估的 OOM 元凶。在开启 Sequence Parallelism（SP）把 LayerNorm 与 Dropout 激活沿序列维均分给 $`t`$ 张卡后，单个 Transformer 层在一个微批 $`B`$、序列长 $`S`$、隐藏维 $`H`$ 下的激活占位遵循三档阶梯：
- **不重算（None）**：保留全部线性层输入与注意力 Softmax 中间张量，约 $`34 B S H / t`$；
- **选择性重算（Selective）**：只丢弃计算快但显存巨大的注意力 Softmax、Dropout 与部分激活函数中间态，反向时即时重算，显存骤降至约 $`10 B S H / t`$，算力代价仅增 **8%** 左右；
- **全量重算（Full）**：每层只留入口激活，反向时整层重算前向，显存压到极致约 $`2 B S H / t`$，但要付出约 **33%** 的额外前向计算税。

还要算上一项流水线特有项：在 1F1B 调度下，第 0 级流水卡为了填满后续流水段，最多需要同时在显存里滞留 $`p`$ 份在途（in-flight）微批激活；而在纯 DP 或 FSDP2（$`p = 1`$）下只滞留 1 份，但要承担全部 $`L`$ 层。

![Llama-70B（64×H100）四种并行策略的单卡显存峰值对比](assets/37-distributed-training-frameworks/fig-02.svg)

代入 **Llama-70B**（80 层、隐藏维 8,192、序列长 4,096、微批 1）运行在 **64×H100（80 GiB HBM）** 上，四笔账的精确对决结果一目了然：
- **裸 FSDP2（DP = 64，选择性重算）**：静态权重 2.0 GiB、梯度 2.0 GiB、优化器 12.2 GiB，合计仅 16.3 GiB；但由于未切 TP，单卡必须独自兜住全部 80 层激活高达 **25.0 GiB**，总峰值冲到 **41.3 GiB**；若序列长翻倍到 8,192 或微批增至 2，单卡激活立刻冲破 50 GiB 逼近 80 GiB 红线，被迫退回全量重算交 33% 算力税；
- **TorchTitan 2D（TP = 8 乘 FSDP2 DP = 8，选择性重算）**：静态状态同样均分在 64 卡上仍是 16.3 GiB，但机内 TP 叠加 SP 把单卡激活直接除以 8 砍到 **3.1 GiB**，总峰值骤降至 **19.4 GiB**，省出超过 60 GiB 富余空间；
- **Megatron 3D（TP = 8 乘 PP = 4 乘 DP = 2 分布式优化器）**：因权重与梯度不在 2 路 DP 间切分，静态状态略高（权重 4.1 GiB 加梯度 4.1 GiB 加优化器 12.2 GiB），选择性重算总显存 **23.5 GiB**；若面对超长序列打开全重算，激活可进一步压到 **0.6 GiB**（总计 **21.0 GiB**）。

### 2.2 流水线气泡账：1F1B、Interleaved 1F1B 与 ZeroBubble

一旦引入跨机流水并行（$`p > 1`$），由于阶段间的串行依赖，流水线在每个全局步的预热（Warmup）和排空（Cooldown）阶段必然出现算力空泡。对于 $`p`$ 级流水、每全局步切分 $`m`$ 个微批，标准 **1F1B（One Forward One Backward）** 调度的理论气泡占比为：

$$
f_{\text{1F1B}} = \frac{p - 1}{m + p - 1}
$$

当集群扩大到 $`p = 8`$ 级跨机流水、全局步仅有 $`m = 32`$ 个微批时，标准 1F1B 的气泡高达 $`7 / 39 = 17.95\%`$——相当于近五分之一的昂贵算力在每一步里纯坐冷板凳。工业界给出两把剪刀把气泡剪碎：

1. **Interleaved 1F1B（虚拟流水段 `v`）**：不再让第 0 张卡连续吃掉第 1 到 10 层，而是把模型切成 $`p \cdot v`$ 个更薄的虚拟块，每张卡交错持有 $`v`$ 个不相邻块（例如 `v = 4`）。微批在卡间多绕几圈，每单步的计算块变细、预热排空时间直接缩水为原来的 $`1/v`$：

$$
f_{\text{interleaved}} = \frac{p - 1}{v \cdot m + p - 1}
$$

同样在 $`p = 8, m = 32`$ 下取 $`v = 4`$，气泡立刻从 **17.95%** 暴跌到 **5.19%**（砍掉超过七成气泡），付出的代价只是跨级 P2P 点对点激活传输次数翻倍——而在 InfiniBand 或 RoCE 400G 网络上，单微批激活点对点传输时间远小于层计算，很容易藏在相邻计算块后；
2. **ZeroBubble（反向 B、W 拆分）**：常规反向传播把「对激活求导 B（必须立刻发给前一级解除依赖）」和「对权重求导 W（只更新本地梯度，无跨卡依赖）」捆在一起执行。ZeroBubble 调度器主动把 W 拆出来，精准塞进原本干等的流水线空泡槽里，同样把有效气泡削去约三分之二（算例中压至 **6.28%**）。

![PP=8、32 微批下三种流水线调度的气泡率对比](assets/37-distributed-training-frameworks/fig-03.svg)

---

## 第 3 章 千卡 MFU 真实拆解：从 989 TFLOPS 到实测 61.6% 每一步丢在哪

很多团队拿到千卡集群后只盯着一个总指标：端到端 MFU（Model FLOPs Utilization）怎么只有四十几？按 H100 SXM 稠密 BF16 峰值 **989 TFLOPS** 与标准 Transformer 训练有效算力 $`6 P \cdot N_{\text{tok}}`$ 计算，理想零开销单步时间 $`T_{\text{ideal}}`$ 只是一道小学除法。真正把 $`T_{\text{step}}`$ 拉长、吃掉近一半 MFU 的，是串联在关键路径上的五项税：

$$
T_{\text{step}} = \left(
\underbrace{\frac{T_{\text{ideal}}}{\eta_{\text{kernel}}}}_{\text{核执行基准}}
+ \underbrace{T_{\text{recompute}}}_{\text{激活重算税}}
+ \underbrace{T_{\text{comm,exp}}}_{\text{暴露通信等待}}
\right) \cdot \frac{1}{1 - f_{\text{bubble}}} \cdot (1 + \delta_{\text{straggler}})
$$

把这套分解套在 **1,024×H100 训练 Llama-70B（全局批量 4,194,304 tokens）** 上，三种工程配置的分水岭立刻浮出水面：

![1,024×H100 训练 Llama-70B 的端到端 MFU 对比](assets/37-distributed-training-frameworks/fig-04.svg)

1. **第一项税：底层核效率天花板（约 22% 物理折损）**。即便单机单卡跑纯 GEMM，受限于非矩阵算子（RMSNorm、RoPE、Softmax）、张量形状对齐与轻微功耗降频，H100 上整层前反向有效核效率 $`\eta_{\text{kernel}}`$ 大约在 76% 到 80% 之间（本算例取 78%）。这意味着任何训练框架的物理 MFU 上限天然锚在七成多，绝无可能摸到 100%；
2. **第二项税：重算策略税（8% vs 33%）**。裸 FSDP2（DP = 1,024）因为没切张量并行，单卡激活水位太高被迫开启全量重算，白白多跑一遍前向，直接吃掉 **33%** 有效计算时间；TorchTitan 2D 与 Megatron 3D 靠机内 TP = 8 加 SP 把单卡激活压到几 GiB，只需开启选择性重算，算力税立刻压到 **8%**，一口气赢回超过十个百分点的 MFU；
3. **第三项税：暴露通信税（28% vs 16% vs 11%）**。在 1,024 卡裸 FSDP2 中，全部跨机集合通信挤在 128 台机器的 RDMA 网络上，随着单卡微批缩小，All-Gather 预取再也盖不住前向时间，暴露通信占比飙升至 **28%**；TorchTitan 2D 把最频繁的张量切分通信收进机内 450 GB/s NVLink 域，跨机数据并行度降至 128，暴露通信缩到 **16%**；Megatron 3D 再通过 PP = 4 把跨机 DP 组压到 32 卡，并配合梯度桶化重叠与细粒度通信内核，把暴露通信压低到 **11%**；
4. **第四项税：流水线气泡（2.3%）与慢卡长尾（4% 到 8%）**。Megatron 3D（PP = 4，虚拟流水 `v = 4`，32 微批）把流水气泡压到微不足道的 **2.3%**；与此同时，集群规模越大、全同步集合通信参与节点越多，任意一台机器发生网卡微突拥塞、PCIe 降速或散热降频，都会通过集体同步屏障把全体 1,024 张卡一起拖慢（Straggler 放大效应）。裸 FSDP2 的全局单桶同步长尾高达 8%，而拓扑对齐的 3D 分组通信能将慢卡尾延迟压至 4%。

最终结果收口在一张账单上：裸 FSDP2 单步耗 **3,877.6 ms**、MFU 停在 **44.9%**（1,056 tok/s/GPU）；TorchTitan 2D 单步缩到 **2,903.6 ms**、MFU 跃至 **59.9%**（1,411 tok/s/GPU）；Megatron 3D 更把单步推至 **2,824.6 ms**、MFU 达到 **61.6%**（1,450 tok/s/GPU）——**同样的一千张 H100，仅靠并行网格与框架重叠调优，每天产出的有效训练 token 净增 37%**。

### 3.1 千卡慢卡（Straggler）的三步隔离实战

实操中如果实测 MFU 比理论拆解低了五个百分点以上，且单机验收（GPU-16）与单组通信带宽正常，八成是遇到了隐藏的**慢节点或慢卡**。定位不能靠盯着平均吞吐猜，必须走三步精确隔离：
1. **看每步 `AllReduce` 前的到达时间差（Barrier Skew）**：在每 100 步记录每个 rank 抵达首个集合通信原语的本地主机时间戳，中位数与 P99 差值超过 15 ms 即确认存在 Straggler；
2. **用单机微基准快速点名**：只对耗时落在最慢 5% 的节点触发轻量健康探针——核对 GPU 实际运行频率是否被 TDP 或散热顶死（降频超 150 MHz）、排查 ECC 不可纠正报错前兆与 PCIe 链路是否从 Gen5 降级到 Gen3，以及检查该节点网卡 RoCE PFC 暂停帧计数是否异常飙升；
3. **隔离驱逐与热备接管**：命中慢节点后立即打污点摘除、由集群调度器拉起健康备用节点并从最近一份异步 Checkpoint 热重启，绝不让一颗坏卡拖死整个千卡作业。

---

## 第 4 章 千卡容错账本：异步 Checkpoint 与 Young-Daly 最优周期

高 MFU 只是故事的一半。在 1,024 卡甚至万卡训练周期长达数周的真实机房里，GPU HBM ECC 翻页、光模块闪断、NVLink 掉线与主机内核崩溃每天都在发生。行业公开数据表明，千卡级集群的平均故障间隔 **MTBF** 往往只有 **3 到 6 小时**（按每卡年化故障率推算，卡数乘以 100，整群 MTBF 除以 100）。

因此衡量千卡训练真实效率的终极指标在于综合 **Goodput = MFU 乘 ETTR**，其中 **ETTR（Effective Training Time Ratio，有效训练时间占比）** 定义为扣除三笔容错停机税后真正推进训练步数的时间比例：

$$
\text{ETTR} = 1 - \underbrace{\frac{C_{\text{stall}}}{T_{\text{ckpt}}}}_{\text{检查点停顿税}}
- \underbrace{\frac{T_{\text{ckpt}}}{2 \cdot \text{MTBF}}}_{\text{故障回滚重算税}}
- \underbrace{\frac{T_{\text{recover}}}{\text{MTBF}}}_{\text{重启重载恢复税}}
$$

公式里的三笔税彼此拉扯：Checkpoint 间隔 $`T_{\text{ckpt}}`$ 设得太长，一次故障就要白算半个周期；设得太短，频繁停下来存盘又把 GPU 全耗在等存储上。对 $`T_{\text{ckpt}}`$ 求导令一阶导数为零，就得到经典的 **Young-Daly 最优 Checkpoint 间隔公式**：

$$
T_{\text{ckpt}}^* = \sqrt{2 \cdot \text{MTBF} \cdot C_{\text{stall}}}
$$

这一最优周期的核心取决于 $`C_{\text{stall}}`$ ——即每次打 Checkpoint 时 GPU 计算流真正被迫停住的阻塞秒数。

![两阶段异步分布式 Checkpoint 将 GPU 阻塞停顿从 120 s 压到 1.8 s](assets/37-distributed-training-frameworks/fig-05.svg)

### 4.1 同步阻塞落盘与两阶段异步 DCP 对比

对一个 70B 模型（权重加优化器状态共约 1.1 TB），如果在传统同步 Checkpoint 路径下，所有卡停住计算一起往并行文件系统或对象存储写文件，哪怕聚合写带宽冲到 10 GB/s，单次同步阻塞 $`C_{\text{stall}}`$ 也要花掉 **120 s**。代入千卡 MTBF = 4.0 小时（14,400 s）、故障重启恢复时间 300 s：
- Young-Daly 算出的最优间隔是 **31.0 分钟**；
- 此时检查点停顿白丢 **6.45%**，故障平均回滚再丢 **6.45%**，加上重启重载丢 **2.08%**，整套集群的 ETTR 死死卡在 **85.01%**——无论把存储调得多稳，每七天就有一整天在为同步存盘和回滚买单。

**两阶段异步持久化（PyTorch DCP `async_save` 与 Megatron Async Persistent Checkpoint）** 把这道死结从根上剪开：
1. **第一阶段（GPU 阻塞窗口仅 1.8 s）**：到达检查点步号，暂停优化器步进，每张 GPU 只把本地持有的十余 GiB 分片通过 PCIe Gen5（约 50 GB/s 实测带宽）或 Grace-Blackwell NVLink-C2C 极速拷贝到本机锁页主机内存（Pinned RAM），随后立刻解锁计算流继续跑下一步训练；
2. **第二阶段（后台完全异步重叠）**：独立后台进程或线程池从主机内存异步并发刷写到对象存储或分布式文件系统，写完所有分片后最后原子提交一份清单文件（Manifest）；即便后台落盘持续 90 秒，只要比下一次检查点周期短，就对 GPU 零阻塞。

![千卡集群（MTBF = 4 h）三种 Checkpoint 策略的有效训练率 ETTR](assets/37-distributed-training-frameworks/fig-06.svg)

把 $`C_{\text{stall}}`$ 从 120 s 压到 **1.8 s**（同时配合热备节点和增量分片重载将重启恢复缩到 180 s），Young-Daly 公式立刻给出惊人的杠杆效应：
- 最优保存周期自动缩短到 **3.8 分钟**（几乎每几十步就存一次，故障最多回滚不到两分钟）；
- 检查点停顿税与回滚税双双跌至 **0.79%**，重启恢复税压到 **1.25%**；
- 集群有效训练率 **ETTR 从 85.00% 一举跃升至 97.17%**——在完全不买一张新卡、不改一行算子的前提下，白白把千卡集群的有效年产出拔高了 **14.3%**。

### 4.2 内存冗余检查点与无盘快恢复延伸

在万卡级超大规模集群中，如果连对象存储的聚合吞吐都扛不住三分钟一次的全量持久化，工业界还会引入第三层优化——**机间内存对等快照（In-Memory Redundant Checkpointing，如 Gemini 或 Megatron Local Checkpoint）**：每台主机把本地 8 张卡的 1.8 s 内存快照顺手同步一份到相邻机架的冗余节点内存里，高频每 3 分钟只做内存级冗余保护、低频每 30 分钟才异步落盘到对象存储。除非两台跨机架对等节点在三十分钟内同时阵亡，否则单点故障恢复直接从内存拉取分片，连远端读盘时间都一并抹去。

---

## 第 5 章 模拟器实跑输出与不变量校验

运行配套纯 Python 标准库模拟器与 6 个单元测试（零第三方依赖、纯 CPU 秒出）：

```bash
cd 37-distributed-training-frameworks
python3 test_gpu37.py -v
python3 sim_train_frameworks.py
```

以下为完整真实运行输出：

```text
=== 1. Llama-70B Per-GPU Training Memory Ledger (64x H100 80 GiB) ===
  FSDP2 (DP=64, selective)               | W=  2.0 G=  2.0 Opt= 12.2 Act= 25.0 -> Total= 41.3 GiB
  TorchTitan (TP=8, DP=8 FSDP2, sel)     | W=  2.0 G=  2.0 Opt= 12.2 Act=  3.1 -> Total= 19.4 GiB
  Megatron (TP=8, PP=4, DP=2 Z1, sel)    | W=  4.1 G=  4.1 Opt= 12.2 Act=  3.1 -> Total= 23.5 GiB
  Megatron (TP=8, PP=4, DP=2 Z1, full)   | W=  4.1 G=  4.1 Opt= 12.2 Act=  0.6 -> Total= 21.0 GiB

=== 2. Pipeline Bubble Fraction (PP=8, microbatches=32) ===
  Standard 1F1B (v=1)       : 17.95%
  Interleaved 1F1B (v=4)    :  5.19%
  ZeroBubble (B/W split)    :  6.28%

=== 3. 1024x H100 Llama-70B MFU Decomposition (GBS=4M tokens) ===
  FSDP2-only (1024 DP, full ckpt)      | step=3877.6 ms | bubble= 0.0% | MFU= 44.9% |   1056 tok/s/GPU
  TorchTitan 2D (TP8 x FSDP128, sel)   | step=2903.6 ms | bubble= 0.0% | MFU= 59.9% |   1411 tok/s/GPU
  Megatron 3D (TP8 x PP4 v4 x DP32)    | step=2824.6 ms | bubble= 2.3% | MFU= 61.6% |   1450 tok/s/GPU

=== 4. 1024-GPU Fault Tolerance & Async Checkpoint ETTR (MTBF=4.0h) ===
  Sync Ckpt (120s stall, fixed 30m)    | T=30.0m | stall=6.67% rollback=6.25% recover=2.08% -> ETTR=85.00%
  Sync Ckpt (120s stall, Young-Daly)   | T=31.0m | stall=6.45% rollback=6.45% recover=2.08% -> ETTR=85.01%
  Async DCP (1.8s stall, Young-Daly)   | T= 3.8m | stall=0.79% rollback=0.79% recover=1.25% -> ETTR=97.17%
```

四组实测输出严格闭合了全部核心不变量：
- **显存守恒**：64 卡均分 70B 乘 16 B 的理论静态状态为 $`1,120 \text{ GB} / 64 = 17.5 \text{ GB} \approx 16.3 \text{ GiB}`$，与模拟器输出 `2.0 + 2.0 + 12.2 = 16.3 GiB` 精确吻合；SP 叠加 TP = 8 将单卡选择性激活精确除以 8（从 25.0 GiB 降到 3.1 GiB），全重算进一步降至 0.6 GiB；
- **气泡解析精确性**：`7 / 39 = 17.95%` 与 `7 / 135 = 5.19%` 精确验证虚拟流水线 `v = 4` 把气泡砍去 71%；
- **千卡 MFU 分水岭**：2D 组合与 3D 并行凭借免全重算与局部 NVLink 收敛，分别把 MFU 从 44.9% 推高到 59.9% 与 61.6%；
- **Young-Daly 平衡点验证**：在最优周期 $`T^*`$ 处，检查点停顿税与故障回滚税严格相等（同步组均为 6.45%，异步组均为 0.79%），把同步与异步的 ETTR 差距拉出 12.16 个百分点。

---

## 第 6 章 生产命令模板、排障表、自测题与边界声明

### 6.1 三大框架关键调优开关速查

```bash
# 1. PyTorch FSDP2 / TorchTitan（启用可组合编译、异步 DCP 与通信重叠）
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export CUDA_DEVICE_MAX_CONNECTIONS=1          # 防止 TP 通信与 GEMM 互相阻塞流调度
torchrun --nnodes=128 --nproc_per_node=8 \
  -m torchtitan.train \
  --job.config_file train_configs/llama3_70b.toml \
  --parallelism.tensor_parallel_degree 8 \
  --parallelism.data_parallel_shard_degree 128 \
  --activation_checkpoint.mode selective \
  --checkpoint.enable_checkpoint \
  --checkpoint.async_mode async

# 2. Megatron-Core 3D + 虚拟流水 + 分布式优化器 + 异步持久化关键参数
--tensor-model-parallel-size 8 \
--pipeline-model-parallel-size 4 \
--num-layers-per-virtual-pipeline-stage 5 \
--sequence-parallel \
--use-distributed-optimizer \
--overlap-grad-reduce \
--overlap-param-gather \
--recompute-granularity selective \
--async-save
```

### 6.2 千卡训练高频故障与排障对照表

| 线上现象 | 高概率根因 | 排查动作与修复方向 |
|---|---|---|
| 扩卡到 512 以上后 MFU 断崖跌破 45% | 单维 FSDP 跨机全收集暴露、或单卡微批太小导致计算盖不住通信 | 先用 Nsight Systems 看 NCCL 与 GEMM 重叠比；引入机内 TP = 8 或 HSDP 缩短跨机分片域 |
| 开启 TP = 8 后通信重叠不升反降 | 漏设 `CUDA_DEVICE_MAX_CONNECTIONS=1` 或 TP 跨出单机 NVLink 域落进 RDMA | 核对 `nvidia-smi topo -m`，确保 TP 严锁 8 卡 NVSwitch 域并开启通信计算双流重叠 |
| 训练跑几小时后某步莫名卡死触发 NCCL Watchdog 超时 | 单台节点 RDMA 链路抖动、IB 光模块掉包或个别 rank 在主机侧数据加载死锁 | 查超时前最后抵达集合通信的 rank 列表，对最慢 5% 节点跑单机 ECC 与 `nccl-tests` 点名剔除 |
| 异步 Checkpoint 开启后主机内存暴涨触发 OOM Killer | 保存间隔短于后台刷对象存储实际耗时，造成多个主机内存快照积压排队 | 监控后台落盘完成时间 `async_flush_s`，强制门控「上一次落盘未完成跳过本次快照」并限制并发写线程 |
| 启用 Interleaved 1F1B 后 P2P 显存暴涨或延迟放大 | 虚拟段数 `v` 切太碎导致点对点发送缓冲膨胀且单段计算时间盖不住通信 | 把 `v` 控制在 2 到 4 之间，确认每虚拟段含 2 到 5 层并开启批量异步 `isend` 与 `irecv` 重叠 |

### 6.3 上线前核对清单

- **先算四笔显存账再定重算档**：用 `sim_train_frameworks.py` 先核算目标拓扑下权重、梯度、优化器与激活水位；能用 TP 加 SP 加选择性重算装进 80 GiB HBM 时，绝不默认开全量重算白交 33% 算力税。
- **并行域严守硬件带宽边界**：TP 严锁机内 NVLink 域（单机 8 卡或 NVL72 整柜），PP 跨机切分必配 Interleaved 1F1B（虚拟段数 v 取 2 到 4），避免标准 1F1B 白丢近两成气泡。
- **实测标定 MFU 五项税**：上线前跑 50 步 `nsys` 剖析，分别记录实际核效率、暴露通信占比、气泡占比与 Barrier 到达偏斜，与模拟器基线对账。
- **强制启用两阶段异步 Checkpoint 并压测真恢复**：在正式起训前做一次真实故障演练（强制杀掉一台节点并重拉恢复），确认 GPU 快照停顿低于 3 秒、后台刷盘不击穿主机内存、换卡数重分片恢复后首步 Loss 与断点前无缝衔接。
- **同时汇报 MFU 与 Goodput**：向业务与管理层汇报集群效率时，一律同时给出单步 MFU、周期 ETTR 与两者乘积 Goodput，防止拿无故障十分钟峰值 MFU 掩盖百卡停机黑洞。

### 6.4 自测题（带参考答案）

1. **为什么 PyTorch FSDP2 要废弃 FSDP1 的 `FlatParameter`，改用逐参数 `DTensor` 分片？**
   答：`FlatParameter` 把同模块参数硬拼成一大块连续张量，既无法灵活混合冻结参数与不同 dtype、容易引发分配器碎片，又在钩子内篡改底层存储指针导致 `torch.compile` 频繁图断裂且 Checkpoint 强绑定卡数拓扑；FSDP2 逐参数用 `DTensor` 切片后，每张参数保持独立标准视图，彻底消除图断裂并原生支持 DCP 弹性重分片。
2. **同样 64 张 H100 训 Llama-70B，为什么 TorchTitan 2D（TP8 乘 DP8）的单卡总显存（19.4 GiB）比裸 FSDP2（41.3 GiB）少了一半以上？**
   答：两者在 64 张卡上的静态权重、梯度与优化器状态完全相同（均为 16.3 GiB）；差距全在第四笔账激活显存上。裸 FSDP2 未切张量并行，单卡必须独扛全部 80 层激活（25.0 GiB）；引入 TP = 8 叠加 Sequence Parallelism 后，每层激活被 8 张卡均分，单卡激活骤降至 3.1 GiB。
3. **在 PP = 8、32 个微批的流水线里，Interleaved 1F1B（`v = 4`）靠什么把气泡从 17.95% 压到 5.19%，又引入了什么新代价？**
   答：它把模型切成 32 个更薄的虚拟阶段交错分配给 8 张卡，使每个微批填满和排空单轮流水的时间缩水为原来的四分之一，气泡率从 $`7/39`$ 降至 $`7/135`$；代价是相邻流水卡之间的 P2P 激活点对点传输次数乘以 `v`，需要保证单段计算足够长以隐藏翻倍的 P2P 通信。
4. **按照 Young-Daly 公式，为什么把同步 Checkpoint 120 s 改成异步 DCP 1.8 s 后，最优保存周期反而从 31.0 分钟大幅缩短到了 3.8 分钟？**
   答：Young-Daly 最优周期 $`T^* = \sqrt{2 \cdot \text{MTBF} \cdot C_{\text{stall}}}`$ 与 GPU 实际阻塞时间 $`C_{\text{stall}}`$ 的平方根成正比。单次保存对训练流的停顿成本下降 66 倍后，大幅提高保存频率几乎不再产生停顿税（仅 0.79%），却能把一旦发生故障时的期望回滚重算损失从 15.5 分钟压低到不到两分钟，从而把千卡 ETTR 从 85.01% 拉升到 97.17%。
5. **什么场景下千卡训练单步 MFU 看起来有 60%，但最终交付模型的周均真实吞吐却只有不到 48%？**
   答：单步 MFU 只统计集群无故障跑通的一步，没有计入日常硬件掉卡、慢节点重启、同步 Checkpoint 停顿与故障回滚丢弃的算力。如果集群 ETTR 只有 80%，真实产出 Goodput = 60% 乘 80% = 48%，必须双指标同看。

### 6.5 诚实清单与跨仓分工边界

- **仿真与真机边界声明**：第 5 章输出全部来自纯 Python 标准库模拟器 `37-distributed-training-frameworks/sim_train_frameworks.py`，其显存四笔账、1F1B 气泡公式与 Young-Daly ETTR 公式均为精确解析模型；千卡 MFU 分解中的核效率（78%）、暴露通信占比与慢卡长尾取自行业公开 H100 集群典型量级，用于清晰呈现三维并行与裸 FSDP2 的结构性差异。真实集群上线前务必结合具体网络拓扑、模型形状与 NCCL 版本做 `nsys` 实测标定。
- **跨仓单一权威源分工**：并行数学原理与 Roofline 口径见本仓 GPU-02 与 GPU-21，单机与集群网络底层见 GPU-13、GPU-17 与 GPU-18；训练算法、预训练配比与强化学习后训练理论见总纲仓 `llm-atlas`；在线推理引擎（PagedAttention、PD 分离与 RadixAttention）则归属 `zero-to-vllm` 与 `zero-to-sglang`。

## 参考文献

[1] PyTorch Team. FSDP2: Fully Sharded Data Parallel with DTensor (PyTorch Distributed Docs, 2025–2026) <https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html>

[2] Liang et al. TorchTitan: One-Stop PyTorch Native Solution for Production Ready LLM Pre-Training (arXiv:2410.06511) <https://arxiv.org/abs/2410.06511>

[3] NVIDIA. Megatron-Core Developer Guide: 5D Parallelism, Interleaved 1F1B & Async Checkpointing <https://docs.nvidia.com/megatron-core/developer-guide/latest/>

[4] Narayanan et al. Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM (SC '21, arXiv:2104.04473) <https://arxiv.org/abs/2104.04473>

[5] Qi et al. Zero Bubble Pipeline Parallelism (ICLR 2024, arXiv:2401.10241) <https://arxiv.org/abs/2401.10241>

[6] Daly, J. T. A Higher Order Estimate of the Optimum Checkpoint Interval for Restart Dumps. Future Generation Computer Systems, 22(3):303–312 (2006) <https://doi.org/10.1016/j.future.2004.11.016>

[7] Llama Team, AI @ Meta. The Llama 3 Herd of Models — Infrastructure, Scaling, and Reliability (arXiv:2407.21783) <https://arxiv.org/abs/2407.21783>

---

[在 Colab 里跑本章 CPU 练习](https://colab.research.google.com/github/zyaochen/zero-to-gpu/blob/main/colab/37-distributed-training-frameworks.ipynb) · 上一章：[GPU-36｜集群｜TPU 底层编程与 Collective Matmul：Pallas、RDMA 与计算通信流水线重叠](./36-tpu-pallas-collective-matmul.md) · [目录](./README.md)
