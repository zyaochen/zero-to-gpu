# GPU-22｜LLM｜MoE 与专家并行：all-to-all 与负载均衡

> **这篇文档解决什么问题**：混合专家模型（MoE）让每个 token 只激活少数几个专家，计算量大幅瘦身，却在分布式系统里凭空造出两种棘手的新等待：token 必须经 **all-to-all** 跨卡发往专家再原路收回（$`W_{\text{comm}}`$），而每一层都要等分到 token 最多的那张卡算完（$`W_{\text{idle}}`$）。本篇基于 DeepSeek-V3、Mixtral、Switch Transformer、MegaBlocks、Loss-Free Balancing 与 EPLB 的一线工程数据，算清 all-to-all 字节账与计算通信比，拆解节点受限去重路由、DualPipe/DeepEP 重叠、无辅助损失偏置均衡与推理冗余专家摆放。

**使用方式**：第 1 章拆解稀疏激活引入的两种新等待；第 2 至 5 章深入 all-to-all 字节、计算通信比、节点受限路由与通信重叠；第 6 至 8 章剖析负载不均、训练期偏置均衡与推理期 EPLB 冗余专家；第 9 章将全部优化装入同一本时间账排出先后顺序；第 10 章提供核对清单、配套代码实验与自测题。

**代码**：配套模拟器位于 [../22-moe-ep/](../22-moe-ep/)，包含 `sim_a2a.py`（单卡出口字节与 MiB/MB 双单位、IB/NVLink 分离延迟、节点受限去重路由及真实 SwiGLU 专家计算通信比）、`sim_imbalance.py`（top-k 互异采样偏斜、MaxVio 效率上限、DeepSeek-V3 偏置迭代、EPLB 热专家复制与 Switch 容量因子）以及 `test_a2a.py`、`test_imbalance.py` 单元测试，仅需 Python 3.9+ 标准库。

**主线位置**：[GPU-00｜索引｜从 0 开始 GPU 优化：路线、章节与练习](./README.md) 建立了时间账 $`T = T_{\text{compute}} + W_{\text{mem}} + W_{\text{host}} + W_{\text{comm}} + W_{\text{idle}}`$。[GPU-21｜LLM｜训练并行：TP、PP、DP、ZeRO 与 FP8](./21-train-parallel.md) 处理了稠密模型的并行切分。本篇转向 MoE：稀疏激活削薄了 $`T_{\text{compute}}`$，却把密集 all-to-all 灌进 $`W_{\text{comm}}`$、把最忙专家木桶效应灌进 $`W_{\text{idle}}`$。模型训好上线后的在线推理服务，交由下一篇 [GPU-23｜LLM｜推理系统：KV cache、PagedAttention 与 PD 分离](./23-inference.md)。

## 导读 · 先给结论

- **MoE 省了计算，换来两笔高昂的新账**：DeepSeek-V3 总参 671B、每 token 仅激活 37B（5.5%），但跨节点专家并行让全层计算通信比逼近 **1:1**（第 1 章）。[[1]](https://arxiv.org/pdf/2412.19437)
- **all-to-all 按 top-k 份数和隐层维度收费**：不去重时，DeepSeek-V3 每 token 每层 BF16 dispatch 需 114,688 字节，是 Mixtral（16,384 字节）的 7 倍（第 2 章）。[[1]](https://arxiv.org/pdf/2412.19437)[[2]](https://arxiv.org/pdf/2401.04088)
- **细粒度专家天然卡在通信侧**：DeepSeek-V3 经节点去重与 FP8 dispatch 后，路由专家前向每 IB 字节仅配约 **8,192 FLOPs**，不到 H100 FP8 算力/IB 带宽平衡点（39,580）的四分之一（第 3 章）。[[1]](https://arxiv.org/pdf/2412.19437)[[3]](https://www.nvidia.com/en-us/data-center/h100/)
- **节点受限路由把跨机流量挪回 NVLink**：限定每 token 最多去 $`M = 4`$ 个节点、每节点经 IB 只发 1 份再由机内 NVLink 分发，配合 FP8 dispatch 可直接砍掉逾六成 IB 流量（第 4 章）。[[1]](https://arxiv.org/pdf/2412.19437)
- **all-to-all 消不掉，只能用双向流水线藏**：DeepSeek-V3 用 DualPipe 交叉重叠，并用 20 个 SM 切 10 条通信通道吃满 IB 与 NVLink，开源实现即 DeepEP（第 5 章）。[[1]](https://arxiv.org/pdf/2412.19437)[[4]](https://github.com/deepseek-ai/DeepEP)
- **训练均衡靠无辅助损失偏置，不靠大辅助损失**：专家层效率上限为 $`1 / (1 + \text{MaxVio})`$；将 MaxVio 从 0.72 压至 0.04，效率天花板从 **58.1%** 跃升至 **96.2%** 且不干扰主损失梯度（第 7 章）。[[5]](https://arxiv.org/pdf/2408.15664)[[6]](https://arxiv.org/pdf/2101.03961)
- **推理均衡靠热专家冗余复制与周期重排**：DeepSeek-V3 预填充配 32 个冗余专家、解码扩至 40 节点 EP320，按线上滑动统计每 10 分钟经 EPLB 动态调整摆放（第 8 章）。[[1]](https://arxiv.org/pdf/2412.19437)[[7]](https://github.com/deepseek-ai/EPLB)

![MoE：省下计算，多出 all-to-all 和等最忙的专家](assets/22-moe-ep/fig-01.svg)

**与系列其他文档的分工**：[GPU-13｜单机｜NVLink 与 NVSwitch](./13-nvlink.md) 与 [GPU-17｜集群｜RDMA 网络：InfiniBand、RoCE 与拥塞控制](./17-rdma.md) 拆解了机内 NVLink 与跨机收敛比（MoE all-to-all 对收敛比极度敏感）；[GPU-18｜集群｜NCCL：算法、协议与挂死排查](./18-nccl.md) 讲通用集合通信；[GPU-21｜LLM｜训练并行：TP、PP、DP、ZeRO 与 FP8](./21-train-parallel.md) 讲稠密模型并行与 FP8；在线推理引擎见 [GPU-23｜LLM｜推理系统：KV cache、PagedAttention 与 PD 分离](./23-inference.md)。

## 第 1 章 · MoE 省下计算，多出两种等待

在稠密 Transformer 里，每个 token 都老老实实穿过整张网络的全部参数。**混合专家模型（Mixture of Experts，MoE）** 把每一层的 FFN 替换成一排相互独立的专家网络，并由轻量路由器为每个 token 动态挑出 top-$`k`$ 个专家执行计算。总参数量因此可以轻松撑到数千亿甚至万亿，而单 token 计算量只随激活参数增长：

- **Mixtral 8×7B**：每层 8 个专家，每 token 选 top-2；总参 **47B**，激活 **13B**（约 27.7%）[[2]](https://arxiv.org/pdf/2401.04088)。
- **DeepSeek-V3**：除前三层外全为 MoE 层，每层配 **1 个共享专家 + 256 个路由专家**（专家中间维 2,048），每 token 激活 8 个路由专家且限最多发往 4 个节点；总参 **671B**，激活仅 **37B**（约 5.5%）[[1]](https://arxiv.org/pdf/2412.19437)。这种"切细路由专家 + 隔离共享专家吸收通用知识"的架构源自 DeepSeekMoE[[8]](https://arxiv.org/pdf/2401.06066)，而更早的 GShard 用 top-2 门控便把翻译模型推上了 600B 以上（2,048 TPU v3 训练 4 天）[[9]](https://arxiv.org/pdf/2006.16668)。

![稀疏激活：参数多，每个 token 的计算少](assets/22-moe-ep/fig-02.svg)

拿"激活参数 37B"去按 37B 稠密模型的速度估算 MoE 训练工期，一定会栽大跟头。因为放回时间账 $`T = T_{\text{compute}} + W_{\text{mem}} + W_{\text{host}} + W_{\text{comm}} + W_{\text{idle}}`$ 后，MoE 只是压薄了 $`T_{\text{compute}}`$，却在另外两个科目上开了高额新账：

1. **专家并行（EP）的密集 all-to-all（记入 $`W_{\text{comm}}`$）**：专家横跨多机多卡分布，每个 MoE 层前向必须执行一次 `dispatch`（把 token 发给目标专家卡）加一次 `combine`（把加权结果收归原卡），反向再原样走一遍。DeepSeek-V3 明确指出，跨节点专家并行直接让训练的整体计算通信比逼近 **1:1**[[1]](https://arxiv.org/pdf/2412.19437)。
2. **动态负载偏斜造成的木桶等待（记入 $`W_{\text{idle}}`$）**：每个 batch 里路由给各个专家的 token 数并不均匀，同步 `combine` 必须死等分到 token 最多的那张卡算完，其余所有卡陪站空转。同时别忘了，推理服务时的显存占用依然按完整的稀疏总参（如 Mixtral 的 47B）而非激活参数买单[[2]](https://arxiv.org/pdf/2401.04088)。

## 第 2 章 · all-to-all 的字节账：每个 token 发 $`k`$ 份

与 AllReduce 按参数量算账不同，MoE 层的 all-to-all 通信量完全不看总参数量，只取决于 **token 数、top-$`k`$ 路由数、隐层维度 $`h`$ 与传输精度**。而且，MoE 的 all-to-all 在系统实现上比规则 AllReduce 棘手得多：AllReduce 每次传输的缓冲区大小在编译期就是固定的，而 MoE 路由器每一步动态决定把哪些 token 送给哪张卡，每对卡之间的发送长度每步都在剧烈波动。因此，一次真实的 `dispatch` 往往拆成两步——先用一次极轻的元数据交换告诉对端"我要发多少个 token 给你"，再发起变长载荷传输（即 `AlltoAllv` 或成组点对点收发[[10]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/p2p.html)）。同时别忘了反向传播的对称性：前向的 `dispatch` 在反向变成 `combine`（把专家算出的输入梯度传回源 token 所在卡），前向的 `combine` 在反向变成 `dispatch`（把上游梯度送往对应专家卡），因此**每个 MoE 层在一个训练步里要经历整整 4 次 all-to-all 集合通信**。

### 不去重基线与单卡出口模型

不做任何节点去重时，每个 token 在单个 MoE 层仅 `dispatch` 就要发出 $`k \cdot h \cdot b_{\text{elem}}`$ 字节，`combine` 原样收回同样体积。代入两大标杆模型（BF16，2 字节）：

- **Mixtral 8×7B**（$`h = 4096, k = 2`$）：单 token 单层 `dispatch` = $`2 \times 4096 \times 2 = \mathbf{16,384\text{ B}}`$[[2]](https://arxiv.org/pdf/2401.04088)。
- **DeepSeek-V3**（$`h = 7168, k = 8`$）：单 token 单层 `dispatch` = $`8 \times 7168 \times 2 = \mathbf{114,688\text{ B}}`$，`dispatch + combine` = **229,376 B**（全网 61 层中有 58 层 MoE[[1]](https://arxiv.org/pdf/2412.19437)），整整是 Mixtral 的 **7 倍**——专家切得越细、$`k`$ 越大，all-to-all 越沉重。

估算跨卡通信延迟时切忌把整个 EP 组的集群总字节除以单条链路带宽：all-to-all 是 $`E_{\text{ep}}`$ 张卡**并行收发**，决定延迟的是**单卡出口字节除以单卡链路带宽**，其中发往本机其他卡的走 450 GB/s NVLink，发往外机的走 50 GB/s IB。运行配套模拟器 [../22-moe-ep/sim_a2a.py](../22-moe-ep/sim_a2a.py)（DeepSeek-V3 形状，4,096 tokens，跨 8 节点 EP=64）：

```bash
$ python3 sim_a2a.py dispatch --hidden 7168 --top-k 8 --batch 4096 --ep-rank 64
dispatch 集群总字节           448.12 MiB (469.89 MB)
combine 集群总字节            448.12 MiB (469.89 MB)
dispatch 单卡出口            6.893 MiB (7.227 MB)
combine 单卡出口             6.893 MiB (7.227 MB)
--------------------------------------------------------
多节点 IB 延迟                256.97 us (单卡 50 GB/s)
多节点 NVLink4 延迟           3.57 us (单卡 450 GB/s)
总延迟（流水并行）                256.97 us
```

可以看到，64 卡跨 8 节点时，87.5% 的跨卡流量都要穿过 50 GB/s 的 IB 网卡，单卡出口虽仅 7.23 MB，IB 延迟却高达 `256.97 µs`，比机内 NVLink 的 `3.57 µs` 慢出整整两个数量级。

![all-to-all 字节：每个 token 每层发 k 份 h 维向量](assets/22-moe-ep/fig-03.svg)

### DeepSeek-V3 的两记"瘦身刀"

为了打穿这堵跨机带宽墙，DeepSeek-V3 同时挥出两刀[[1]](https://arxiv.org/pdf/2412.19437)：

1. **FP8 dispatch + BF16 combine**：在 `dispatch` 进网卡前先将激活量化为 **FP8**，把去程字节直接砍半；而回程 `combine` 保留 **BF16** 以守住梯度汇聚与残差加和的数值精度[[1]](https://arxiv.org/pdf/2412.19437)。
2. **节点受限去重路由（$`M = 4`$）**：限制每 token 最多发往 4 个节点，每个目标节点经 IB 只发 **1 份**，到达后再经高速 NVLink 转发给该节点内命中的多个专家；回程先在节点内经 NVLink 局部累加再经 IB 发回 1 份[[1]](https://arxiv.org/pdf/2412.19437)。

两刀叠加后，DeepSeek-V3 单 token 单层走 IB 的流量上限骤降至：

$$V_{\text{IB,max}} = \underbrace{4 \times 7168 \times 1}_{\text{FP8 dispatch } 28,672\text{ B}} + \underbrace{4 \times 7168 \times 2}_{\text{BF16 combine } 57,344\text{ B}} = 86,016\text{ B}$$

仅为原始不去重 BF16（229,376 B）的 **37.5%**！

## 第 3 章 · 计算通信比：细粒度专家为什么受通信限制

字节算清了，再把它跟专家 FFN 的真实计算量做一次 Roofline 式的比值，就能瞬间明白为什么专家切得越细、通信瓶颈越致命。

### 每个 IB 字节仅配 8,192 FLOPs

DeepSeek-V3 的每个路由专家采用 SwiGLU 结构（`gate_proj`、`up_proj`、`down_proj` 三个 $`7168 \times 2048`$ 矩阵）[[1]](https://arxiv.org/pdf/2412.19437)。单 token 穿过 1 个路由专家的前向计算量为 $`2 \times 3 \times 7168 \times 2048 = 88,080,384\text{ FLOPs}`$，穿过 8 个专家合计 **704,643,072 FLOPs**。除以第 2 章压到极致的 IB 上限 86,016 B，得出每个 IB 字节对应的前向算力强度：

$$I_{\text{IB}} = \frac{704,643,072\text{ FLOPs}}{86,016\text{ B}} \approx 8,192\text{ FLOPs/B}$$

把这把尺子往硬件上靠：H100 SXM 的稠密 FP8 峰值为 **1,979 TFLOPS**（产品页 3,958 TFLOPS 带星号为稀疏口径[[3]](https://www.nvidia.com/en-us/data-center/h100/)），而单卡 IB 带宽为 **50 GB/s**[[1]](https://arxiv.org/pdf/2412.19437)，硬件的算通平衡点高达：

$$I_{\text{hw}} = \frac{1,979 \times 10^{12}}{50 \times 10^{9}} = 39,580\text{ FLOPs/B}$$

8,192 还不到 39,580 的四分之一！换算成时间直觉（以 H100 峰值作量级参照，DeepSeek-V3 实际用 H800[[1]](https://arxiv.org/pdf/2412.19437)）：单 token 专家前向计算峰值仅需 `0.356 µs`，而 IB 传输要 `1.72 µs`——**纯看路由专家前向，通信是计算的 4.8 倍**。这也是为什么盲目把专家越切越细反而会把步时间越调越慢：把专家中间维度 $`d_{\text{ffn}}`$ 缩小为原来的 $`1/4`$、同时把每 token 激活专家数 $`k`$ 放大 4 倍（类似从 Mixtral 的粗专家走向 DeepSeek-V3 的细粒度专家），单 token 的总激活计算量 $`6 k h d_{\text{ffn}}`$ 一点没变，但 `dispatch + combine` 的跨卡字节数 $`2 k h b_{\text{elem}}`$ 却结结实实暴涨了 **4 倍**，算通比随之跌至四分之一！用一句话总结这条硬约束：**专家粒度的细化空间，严格受限于集群跨机带宽与通信隐藏能力，绝不是越细越好**。

![每个 IB 字节约 8192 FLOPs：细粒度专家受通信限制](assets/22-moe-ep/fig-04.svg)

那 DeepSeek-V3 为什么还能高速训练？因为除了路由专家 FFN，每一层里还有**注意力（MLA）、共享专家以及整套反向传播**的计算时间可以用来当"掩体"。把整层所有算子合在一起，计算与跨机通信的比例恰好拉回到约 **1:1**[[1]](https://arxiv.org/pdf/2412.19437)——这意味着只要不重叠，步时间直接翻倍；只要重叠做好，all-to-all 就能几乎完全藏进计算里，做到接近零额外开销[[1]](https://arxiv.org/pdf/2412.19437)。

## 第 4 章 · 节点受限路由：让 token 少走 IB

既然机内 NVLink 与跨机 IB 天生差着好几倍带宽，最好的优化就是从算法路由层面直接顺应硬件拓扑。

DeepSeek-V3 训练用的 H800 集群节点内 NVLink 带宽 160 GB/s，恰好是单卡 IB 50 GB/s 的 **3.2 倍**[[1]](https://arxiv.org/pdf/2412.19437)。团队设计的**节点受限路由**（Node-Limited Routing）在选专家前先多走一步：按每个节点上亲和分数最高的若干专家之和，先筛出 top-$`M`$ 个节点（训练取 $`M = 4`$），再只在这些节点的专家池里挑出 top-8[[1]](https://arxiv.org/pdf/2412.19437)。

传输流水线则像接力棒一样无缝衔接：

1. **去程（dispatch）**：token 先经 IB 发往每个命中节点上的同号转发卡（每节点仅发 1 份），该卡一收到立刻经 NVLink 广播给本机内真正承载目标专家的 GPU，绝不被后续到达的 token 阻塞[[1]](https://arxiv.org/pdf/2412.19437)；
2. **回程（combine）**：各目标专家算完后先经 NVLink 交给同机转发卡做局部累加，再经 IB 统一回传 1 份给源卡完成最终加和[[1]](https://arxiv.org/pdf/2412.19437)。

![节点受限路由：IB 上每个节点只发一份](assets/22-moe-ep/fig-05.svg)

这套机制直接推导出一个优雅的硬件扩容平衡点：当 IB 与 NVLink 完全重叠时，每个目标节点平均可承载 **3.2 个专家**而不给 NVLink 增加一丝一毫瓶颈；4 个节点合计最多可把每 token 激活专家数扩到 $`4 \times 3.2 = 12.8 \approx 13`$ 个而通信耗时纹丝不动[[1]](https://arxiv.org/pdf/2412.19437)。在配套模拟器 `sim_a2a.py noderoute` 中直接验证 $`M=4`$ 的去重收益（FP8 dispatch / BF16 combine，8 节点 × 8 卡）：

```bash
$ python3 sim_a2a.py noderoute --hidden 7168 --top-k 8 --batch 4096 --gpus-per-node 8 --num-nodes 8 --max-nodes-per-token 4
无去重单卡 IB 出口                      9.19 MiB (9.64 MB)
去重后单卡 IB 出口                      4.60 MiB (4.82 MB, 省 50.0%)
去重后单卡 NVLink 转发                  10.34 MiB (10.84 MB)
--------------------------------------------------------
无去重总延迟                           192.75 us (IB 192.75 us)
节点受限去重总延迟                        96.37 us (IB 96.37 us, NVLink 24.09 us)
```

单靠节点去重一项，就把跨机 IB 单卡出口与延迟实打实砍掉整整 **50.0%**（`192.75 µs → 96.37 µs`），而转嫁到机内 NVLink 的转发仅耗时 `24.09 µs`，完全被 IB 掩盖。

## 第 5 章 · 重叠和通信库：把 all-to-all 藏到计算后面

字节压到 1:1 计算通信比之后，剩下的硬仗是如何把 `dispatch` 与 `combine` 严丝合缝地塞进注意力与专家 GEMM 的缝隙里。

### DualPipe、20 SM 专用通道与 DeepEP

DeepSeek-V3 在 2,048 张 H800 上的并行布局极具颠覆性：**16 路 PP + 跨 8 节点的 64 路 EP + ZeRO-1 DP，完全弃用张量并行（TP=1）**[[1]](https://arxiv.org/pdf/2412.19437)。每层 256 个路由专家均匀落在 64 张卡上（每卡 4 个），彻底省掉了每层 4 次 TP AllReduce。

在此基础上，通信隐藏靠两层绝活完成[[1]](https://arxiv.org/pdf/2412.19437)：

- **算法调度层（DualPipe）**：常规 1F1B 流水线只在单方向推进微批，单个 Transformer 层内部 `dispatch` 必须先于专家 MLP 完成、专家 MLP 必须先于 `combine` 完成，单微批内天然存在严密的数据依赖，根本无法自我重叠。DualPipe 的破局思路是从流水线两端同时双向注入微批，并把成对的一个前向块与一个反向块细拆成 `Attention`、`All-to-All Dispatch`、`MLP`、`All-to-All Combine` 四个子组件交错排布——当正向微批在跑跨机 `dispatch`/`combine` 时，反向微批恰好在算重计算的 `Attention`/`MLP`（反之亦然），同时兼顾把反向权重梯度 `Wgrad` 延迟到通信间隙填缝。代价是流水线两端均需保有对应阶段的权重副本（显存占用略增），换来的却是气泡减半且跨节点 all-to-all 几乎彻底从关键路径蒸发。
- **底层内核层（Warp 专门化 + DeepEP）**：DeepSeek 用 Warp 专门化技术仅划出 **20 个 SM** 组成 10 条独立通信通道——分别由不同 warp 流水线化负责 IB 发送、IB→NVLink 转发与 NVLink 接收——20 个 SM 便足以把整张卡的 IB 与 NVLink 双双打满[[1]](https://arxiv.org/pdf/2412.19437)。这套工业级内核已经开源为 **DeepEP**（要求 Hopper 及以上架构，同时支持高吞吐训练内核与低延迟推理内核、含 FP8 dispatch 与机内转发）[[4]](https://github.com/deepseek-ai/DeepEP)。

使用 DeepEP 类通信内核务必警惕一个常见误区：**不要以为给通信分越多 SM 越快**。DeepEP 明确说明其 dispatch/combine 占用 GPU SM，不支持零 SM 的 RDMA EP[[4]](https://github.com/deepseek-ai/DeepEP)；一旦 20 个 SM 已经打满 50 GB/s 网卡，再多划 SM 不仅让通信零提速，反而直接从并发执行的 GEMM 嘴里抢走算力，把整体步时间越调越长。

![DualPipe：用另一个方向的计算盖住这一个方向的 all-to-all](assets/22-moe-ep/fig-06.svg)

## 第 6 章 · 负载不均：所有卡等最忙的专家

通信账算清了，再来看 MoE 的第二笔大账：**动态负载偏斜（Load Imbalance）**。all-to-all 的 `combine` 是全局同步栅栏，所有卡必须等分到 token 最多的那张卡把专家 FFN 算完。如果最忙的专家吞下了平均值 2 倍的 token，那么全集群其余卡有整整一半时间在干瞪眼。

### 路由坍塌、容量因子与 MegaBlocks 无损计算

专家负载失衡会同时打垮算法质量与系统吞吐[[1]](https://arxiv.org/pdf/2412.19437)：在训练动力学上会诱发**路由坍塌（Routing Collapse）**——少数热门专家越训越好、越被路由器青睐，冷门专家彻底废掉；在系统层面上，专家层的理论计算效率上限直接被锁死在 $`\text{mean} / \max`$。监测负载时千万别只看整个 epoch 的全局平均，很多时候全局统计看似均匀，但落到单个训练步里依然高度偏斜，必须按步、按卡盯紧**批次级最大值**。

历史上处理不均走过三条演进路线：

1. **固定容量因子 + 丢 token（GShard / Switch Transformer）**：给每个专家设定静态缓冲区上限 $`\text{Capacity} = \text{CF} \times (N_{\text{tok}} \cdot k / E)`$（Switch 通常取 $`\text{CF} \in [1.0, 1.25]`$）；超额 token 直接被**丢弃**（跳过 FFN 走残差直通下一层），虽在 Switch 这类粗粒度 top-1 实验中通常丢失不到 1%，但一旦迁移到百专家细粒度 MoE 或训练早期路由剧烈震荡时，丢弃率会瞬间飙升并直接拉坏收敛曲线；反过来若为防丢弃而把 CF 拉高到 2.0 以上，大量零填充（padding）又会成倍吞噬显存与计算时间[[6]](https://arxiv.org/pdf/2101.03961)[[9]](https://arxiv.org/pdf/2006.16668)。
2. **块稀疏无损算子（MegaBlocks）**：把变长专家矩阵乘改写为块稀疏（Block-Sparse）GEMM，每个专家来多少 token 就紧凑算多少，既不丢 token 也不做无效 padding，端到端训练比 Tutel 快最高 **40%**（相比 Tutel 无丢弃 padding 模式快 **1.38× 至 4.35×**）[[11]](https://arxiv.org/pdf/2211.15841)。但切记：块稀疏省的是 padding 与无效计算，**跨卡之间最忙那张卡的木桶等待依然原封不动**。
3. **无丢弃算法均衡（DeepSeek-V3）**：通过动态偏置从源头把每一步的专家负载拉平，配合无丢弃分组矩阵乘全程零丢弃（第 7 章）[[1]](https://arxiv.org/pdf/2412.19437)。

![负载不均：所有卡等最忙的专家](assets/22-moe-ep/fig-07.svg)

## 第 7 章 · 训练时的均衡：辅助损失和无辅助损失的偏置

训练期调均衡的核心矛盾，在于**系统均匀度与语言模型质量之间的拉扯**。

### 辅助损失的两难困境与无辅助损失偏置

从 Switch Transformer 开始，主流方案是在主交叉熵损失外加一项**负载均衡辅助损失**（Switch 默认系数 $`\alpha = 10^{-2}`$，并在 $`10^{-1}`$ 至 $`10^{-5}`$ 间扫描）[[6]](https://arxiv.org/pdf/2101.03961)。但辅助损失有个天然死结：系数设大了，它会不断往路由器里注入与语言建模目标背道而驰的**干扰梯度**，肉眼可见地拉差验证集 loss；系数设小了，又压不住路由坍塌[[5]](https://arxiv.org/pdf/2408.15664)。

**无辅助损失负载均衡（Auxiliary-Loss-Free Balancing）** 给出了极为优雅的解耦方案[[5]](https://arxiv.org/pdf/2408.15664)，并在 DeepSeek-V3 上完成了超大规模验证[[1]](https://arxiv.org/pdf/2412.19437)：

- 给第 $`i`$ 个专家维护一个动态标量偏置 $`b_i`$，在 top-$`K`$ 选专家时把 $`b_i`$ 加到原始亲和分数 $`s_{i,t}`$ 上决定路由归属；
- **偏置绝不参与门控加权**：乘到专家 FFN 输出上的权重仍然严格取原始分数，完全不产生干扰梯度[[1]](https://arxiv.org/pdf/2412.19437)；
- 每一步结束时按负载直觉微调：若专家过载则 $`b_i \leftarrow b_i - \gamma`$，若欠载则 $`b_i \leftarrow b_i + \gamma`$（DeepSeek-V3 前 14.3T token 取 $`\gamma = 0.001`$，最后 500B token 置零，另仅配极微弱的 $`0.0001`$ 序列级平衡损失防止单条样本极端扎堆）[[1]](https://arxiv.org/pdf/2412.19437)。

![均衡程度换算成效率上限：1 / (1 + MaxVio)](assets/22-moe-ep/fig-08.svg)

### 用 MaxVio 直接折算专家层效率上限

Loss-Free Balancing 论文定义了最直观的偏斜度量 **MaxVio**[[5]](https://arxiv.org/pdf/2408.15664)：

$$\text{MaxVio} = \frac{\max_i L_i - \bar{L}}{\bar{L}}, \qquad \eta_{\text{ceiling}} = \frac{\bar{L}}{\max_i L_i} = \frac{1}{1 + \text{MaxVio}}$$

论文在 1B / 3B 模型上的对照极富说服力：传统辅助损失下全局 MaxVio 仍高达 **0.72 / 0.52**（0.72 对应专家层效率上限仅 **58.1%**），而切换无辅助损失偏置后双双压低至 **0.04**（效率上限飙升至 **96.2%**），且困惑度还略胜一筹[[5]](https://arxiv.org/pdf/2408.15664)。

在配套模拟器 [../22-moe-ep/sim_imbalance.py](../22-moe-ep/sim_imbalance.py) 中，可以直接跑一场从极端偏斜出发的真实策略对照（64 专家、1,024 tokens、top-2、初始 Zipf $`\alpha = 0.8`$）：

```bash
$ python3 sim_imbalance.py rebalance --num-experts 64 --num-tokens 1024 --alpha 0.8 --top-k 2
策略                               max/mean     MaxVio       效率上限 说明
------------------------------------------------------------------------------------
无均衡（初始路由）                          18.562     17.562       5.4% 基线
无辅助损失偏置(60步,γ=0.05)                 1.156      0.156      86.5% 不丢 token
EPLB 冗余专家(+8副本)                     4.219      3.219      23.7% 推理复制热专家
Switch 容量因子(CF=1.25)                3.386      2.386      29.5% 丢弃 63.1% token
```

仅需 60 步偏置迭代，`max/mean` 就从灾难性的 `18.562` 收敛至 `1.156`（效率上限从 `5.4%` 拉到 `86.5%`）且**零丢弃 token**；而在同级别初始偏斜下，硬切 `CF = 1.25` 会被迫丢掉高达 `63.1%` 的 token。调偏置更新步长 $`\gamma`$ 时也有清晰的工程边界：$`\gamma`$ 设得太大，偏置会在每一步来回过冲，把原本平稳的专家路由震成乒乓球；设得太小，面对数据配比切换或新领域语料涌入时收敛太慢、拖累连续几百步的吞吐。DeepSeek-V3 在最后 500B token 退火阶段将 $`\gamma`$ 归零，也是为了在收敛尾声冻结路由归属、让各领域专家彻底固化专长而不受动态偏置扰动[[1]](https://arxiv.org/pdf/2412.19437)。

## 第 8 章 · 推理时的均衡：冗余专家和 EPLB

模型进入线上推理后，游戏规则变了：权重冻结、不能再改路由偏置，且线上用户请求的领域热点每小时都在漂移（早高峰写代码、晚高峰聊娱乐，触发的专家截然不同）。推理侧唯一能动的杠杆是**复制高热专家（冗余专家）** 并**周期性重排每张卡上放哪些专家**。

### DeepSeek-V3 的 PD 分离大 EP 架构与 EPLB

DeepSeek-V3 在推理期直接将预填充（Prefill）与解码（Decode）拆成两套完全不同的专家并行部署[[1]](https://arxiv.org/pdf/2412.19437)，背后的硬件算账非常值得琢磨：

- **预填充集群（小 EP32，凑大矩阵吃满算力）**：注意力采用 `TP4 + SP + DP8`，MoE 采用 **EP32**（每卡承载 8 个路由专家，外加 1 个热专家副本，全集群共 32 个冗余专家）[[1]](https://arxiv.org/pdf/2412.19437)。Prefill 本身输入 token 极多、受 Tensor Core 算力约束，刻意把 EP 收小到 32 可以让每个专家在每一步凑足大批量 token，维持高算术强度、减少跨机 all-to-all 扇出。
- **解码集群（超大 EP320，一卡一专家换极速读权重）**：最小部署单元扩大至 **40 节点 × 8 卡 = 320 张 GPU**，注意力 `TP4 + SP + DP80`，MoE 采用超大规模 **EP320**——每张卡仅承载 **1 个专家**（256 张卡放路由专家，其余 64 张卡专放冗余专家与共享专家）[[1]](https://arxiv.org/pdf/2412.19437)。Decode 受 HBM 带宽约束，每步每张卡要把本卡全部被激活专家的权重从 HBM 读一遍；把专家铺薄到"一卡仅 1 专家"后，单卡 HBM 搬运量直接压缩到理论底线，同时配合超大 DP80 凑出足够的解码全局 batch，再让 `dispatch` 与 `combine` 直接经 IB 低延迟点对点传输[[1]](https://arxiv.org/pdf/2412.19437)，把单用户 TPOT 压进交互阈值。

为了不让热专家的摆放过时，DeepSeek-V3 按线上滑动统计**每 10 分钟**动态重新计算一次冗余分配[[1]](https://arxiv.org/pdf/2412.19437)，开源工具即 **EPLB（Expert Parallelism Load Balancer）**[[7]](https://github.com/deepseek-ai/EPLB)。EPLB 提供两套启发式装箱算法[[7]](https://github.com/deepseek-ai/EPLB)：

- **分层均衡策略（Hierarchical）**：先把专家组均匀打散到各节点，再在节点内部复制热专家并装箱到单卡，尽可能保持组内局部性，适合 EP 较小的预填充阶段；
- **全局均衡策略（Global）**：打破专家组边界，在全集群范围内统一复制并装箱，适合超大 EP（如 EP320）的解码阶段。

EPLB 只管最优摆放，热点预测交由外围的历史滑动窗口统计完成[[7]](https://github.com/deepseek-ai/EPLB)——切忌上线摆好一次就永远不动，否则业务流量分布一漂移，单卡尾延迟很快就会重新飙高。实际部署时还要把重排周期与权重热迁移耗时对好账：每次刷新专家摆放表只需通过双缓冲后台异步拉取新增的热专家权重，等新副本在目标卡就绪后再原子切换路由表，就能把每 10 分钟一次的动态重排对在线 P99 延迟的冲击压到几乎无感。

![推理时的均衡：复制热专家，定期重排](assets/22-moe-ep/fig-09.svg)

## 第 9 章 · MoE 层的时间账：先减字节，再重叠，再均衡

把字节、节点去重、通信重叠和负载均衡并排摆进同一本单 token 路由专家前向时间账（延续第 3 章 DeepSeek-V3 形状与 H100 FP8 峰值 `0.356 µs`、IB 50 GB/s 的量级标尺[[1]](https://arxiv.org/pdf/2412.19437)），优化的先后次序立刻清晰无比：

| 演进阶段 | IB 传输耗时 | 最忙专家计算耗时 | 合计单 token 耗时 | 主导瓶颈 |
|---|---|---|---|---|
| 1. 不去重 + BF16 + 不重叠（最坏 8 节点） | 4.59 µs（229,376 B） | 0.36 µs | **4.95 µs** | IB 字节爆炸 |
| 2. 节点受限 ($`M=4`$) + FP8 dispatch（MaxVio=0.72，不重叠） | 1.72 µs（86,016 B） | 0.61 µs | **2.33 µs** | IB 传输 |
| 3. 叠加无辅助损失均衡（MaxVio → 0.04，仍不重叠） | 1.72 µs | 0.37 µs | **2.09 µs** | IB 传输 |
| 4. 叠加 DualPipe / DeepEP 双向重叠 | 1.72 µs | 藏在通信内 | **1.72 µs** | IB 硬件下限 |

这本账精准反驳了实践中最容易走弯路的一个动作——**MoE 训练一慢就先去死磕负载均衡**。在通信还没减字节、还没重叠之前，MaxVio 从 0.72 费劲调到 0.04 也只省下区区 `0.24 µs`；而先把节点去重和 FP8 dispatch 落地，一步就能把耗时砍掉超过一半（`4.95 → 2.33 µs`）。

排障一个偏慢的 MoE 作业，照着**先减字节 → 再藏通信 → 最后拉均衡**的顺序依次在 `nsys` 时间线和通信计数器上问四个问题，几乎能精准命中每一处浪费：

1. **字节有没有多发**：抓一次 dispatch 实际发出的 IB 与 NVLink 字节数，对照第 2 章公式核对——确认 dispatch 已切成 FP8、节点受限 $`M`$ 已把跨机副本压下来、且机内转发没误走成跨机多次发送；
2. **传输带宽有没有跑满**：核查 IB 网卡端口速率、ECMP 流碰撞和 PFC 暂停计数（参见 GPU-17），排查是否因为小消息元数据同步过密导致线速折半；
3. **通信有没有真正藏进计算**：在 `nsys` 里把通信流和计算流对齐到同一时间轴，确认 all-to-all 内核与注意力/GEMM 并行重叠而非前后串行，同时扫描通信 SM 数量确认既打满网卡又不抢光 GEMM 算力；
4. **最忙那张卡拖慢了多少**：拉出单步、单层的各卡专家计算完工时刻分布与批次级 MaxVio，确认不是某几个热点专家把其余全部 GPU 钉死在 `combine` 栅栏前。

![MoE 层的时间账：先减字节，再重叠，再均衡](assets/22-moe-ep/fig-10.svg)

## 第 10 章 · 上线前核对清单与自测

前九章围绕 MoE 新增的 all-to-all 通信与负载木桶，走完了从字节算账到 DualPipe/DeepEP 重叠、从训练偏置到推理 EPLB 的全链路。上线前逐条核验下表，并用配套模拟器把核心机制跑通。

### 核对清单

| 检查项 | 查验手段 | 放行标志 |
|---|---|---|
| all-to-all 单卡出口账 | 按 $`k \cdot h \cdot b_{\text{elem}}`$ 与目标节点数核对（第 2 章） | 实测单卡 IB/NVLink 发送量与估算吻合 |
| 明确算通瓶颈归属 | 对比单字节 FLOPs 与硬件算通平衡点（第 3 章） | 清楚当前专家粒度是通信受限还是计算受限 |
| 节点受限与 FP8 dispatch | 检查路由目标节点数分布与 dispatch 缓冲区精度（第 2、4 章） | 每 token 触达节点 $`\le M`$，去程字节减半 |
| 通信真正藏进计算 | `nsys` 核查 all-to-all 与 GEMM 是否并行（第 5 章） | 暴露通信占整层时间极小，总时间逼近 $`\max(T_{\text{comp}}, T_{\text{comm}})`$ |
| 通信 SM 划拨适度 | 扫描通信 SM 数对比步时间（第 5 章） | 刚好打满网卡且不明显拖慢并发 GEMM |
| 批次级 MaxVio 监控 | 按步、按层记录各卡专家 token 极差（第 6、7 章） | 批次级 MaxVio 稳居低位，不看全局均值自欺 |
| 均衡不伤模型质量 | 对比无辅助损失偏置前后的验证集 loss（第 7 章） | MaxVio 大降的同时验证 loss 不恶化 |
| 推理热专家周期重排 | 线上滑动窗口统计 + EPLB 定时刷新（第 8 章） | 各卡解码负载均匀，尾延迟不随业务热点漂移 |
| 优化严格按暴露段排序 | `nsys` 拆解 dispatch / GEMM / combine 三段耗时（第 9 章） | 先砍暴露最大段：减字节 → 重叠 → 均衡 |

### 代码练习

进入 [../22-moe-ep/](../22-moe-ep/)，全部模拟器与单元测试只需 Python 3.9+ 标准库即可直接运行：

```bash
cd 22-moe-ep
# 1. 运行两套单元测试（校验 DeepSeek-V3 字节、单卡出口、去重、top-k 守恒、MaxVio、偏置收敛与 EPLB）
python3 test_a2a.py && python3 test_imbalance.py

# 2. 核算 DeepSeek-V3 形状单卡出口与多节点 IB/NVLink 延迟，并对比 M=4 节点受限去重收益
python3 sim_a2a.py dispatch --hidden 7168 --top-k 8 --batch 4096 --ep-rank 64
python3 sim_a2a.py noderoute --hidden 7168 --top-k 8 --batch 4096 --gpus-per-node 8 --num-nodes 8 --max-nodes-per-token 4
python3 sim_a2a.py latency --hidden 7168 --ffn-dim 2048 --top-k 8 --batch 4096 --ep-rank 64 --dtype fp8 --overlap

# 3. 对比真实均衡策略：无辅助损失偏置迭代 vs EPLB 热专家复制 vs Switch 容量因子
python3 sim_imbalance.py zipf --num-experts 64 --num-tokens 2048 --alpha 0.8 --top-k 2
python3 sim_imbalance.py rebalance --num-experts 64 --num-tokens 1024 --alpha 0.8 --top-k 2
python3 sim_imbalance.py imbalance --distribution skew --max-to-mean 1.72 --num-experts 64 --num-tokens 2048
```

建议动手做三个对照实验：

1. **扫描专家粒度对算通比的影响**：用 `sim_a2a.py overhead` 保持总激活计算量不变，对比"粗专家（`--ffn-dim 8192 --top-k 2`）"与"细专家（`--ffn-dim 2048 --top-k 8`）"，观察通信占总时间的比例如何成倍攀升。
2. **检验节点受限上限 $`M`$ 的边际变化**：在 `sim_a2a.py noderoute` 上将 `--max-nodes-per-token` 依次调为 `2`、`4`、`8`，对比 IB 延迟与 NVLink 转发延迟的此消彼长。
3. **验证 MaxVio 与效率上限的精确映射**：用 `sim_imbalance.py imbalance --distribution skew --max-to-mean X` 分别传入 `1.72`（对应 MaxVio=0.72）与 `1.04`（对应 MaxVio=0.04），核对模拟输出的专家层效率上限是否精准吻合 `58.1%` 与 `96.2%`。

### 自测题

1. DeepSeek-V3 总参数量与每 token 激活参数量各是多少？相比同等激活参数量的稠密模型，MoE 在时间账上多出哪两项等待？
2. 不做去重时，每个 token 每层 `dispatch` 要发多少字节？DeepSeek-V3 靠哪两招把跨机 IB 字节压到原始 BF16 的 37.5%？
3. 为什么专家切得越细、top-$`k`$ 越大，MoE 层越容易落入通信瓶颈？如何算清每个 IB 字节对应的专家 FLOPs？
4. 节点受限路由为什么能让 DeepSeek-V3 在不增加通信成本的前提下，把每 token 激活专家数最高扩到 13 个？
5. 为什么传统负载均衡辅助损失陷入"系数两难"？无辅助损失偏置如何更新、为什么不会干扰主损失梯度？
6. 当 MaxVio 为 `0.72` 时专家层效率上限是多少？推理阶段为什么必须结合线上统计周期性重跑 EPLB？

### 下一步

训练篇全部收官。模型训成权重之后，就要推向线上承受亿级真实用户请求——此刻的核心瓶颈不再是反向传播与梯度规约，而瞬间切换为 **KV cache 显存墙、Decode 阶段的 HBM 带宽墙，以及 Prefill 与 Decode 相互打架的调度冲突**。下一篇 [GPU-23｜LLM｜推理系统：KV cache、PagedAttention 与 PD 分离](./23-inference.md) 正式进入推理系统实战。

**延伸阅读**：Maarten Grootendorst 的 [A Visual Guide to Mixture of Experts](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-mixture-of-experts)（2024 年 10 月）以大量直观图解介绍了路由器、辅助损失、容量因子、Switch Transformer 及 Mixtral 的稀疏参数结构，适合快速建立架构直觉；涉及跨机 all-to-all 通信与推理期冗余专家放置的部分，以本篇为准。

## 参考文献

按正文首次引用顺序编号，资料截至 2026 年 11 月中。

[1] DeepSeek-AI. DeepSeek-V3 Technical Report. arXiv 2412.19437 [arxiv.org/pdf/2412.19437](https://arxiv.org/pdf/2412.19437)

[2] Jiang et al. Mixtral of Experts. arXiv 2401.04088 [arxiv.org/pdf/2401.04088](https://arxiv.org/pdf/2401.04088)

[3] NVIDIA H100 Tensor Core GPU 产品页 [www.nvidia.com/en-us/data-center/h100/](https://www.nvidia.com/en-us/data-center/h100/)

[4] DeepSeek-AI. DeepEP（GitHub README） [github.com/deepseek-ai/DeepEP](https://github.com/deepseek-ai/DeepEP)

[5] Wang et al. Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts. arXiv 2408.15664 [arxiv.org/pdf/2408.15664](https://arxiv.org/pdf/2408.15664)

[6] Fedus, Zoph, Shazeer. Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity. JMLR 2022 [arxiv.org/pdf/2101.03961](https://arxiv.org/pdf/2101.03961)

[7] DeepSeek-AI. EPLB: Expert Parallelism Load Balancer（GitHub README） [github.com/deepseek-ai/EPLB](https://github.com/deepseek-ai/EPLB)

[8] Dai et al. DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models. arXiv 2401.06066 [arxiv.org/pdf/2401.06066](https://arxiv.org/pdf/2401.06066)

[9] Lepikhin et al. GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding. ICLR 2021 [arxiv.org/pdf/2006.16668](https://arxiv.org/pdf/2006.16668)

[10] NVIDIA NCCL User Guide. Point-to-point communication [docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/p2p.html](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/p2p.html)

[11] Gale et al. MegaBlocks: Efficient Sparse Training with Mixture-of-Experts. MLSys 2023 [arxiv.org/pdf/2211.15841](https://arxiv.org/pdf/2211.15841)

---

[在 Colab 里跑本章 CPU 练习](https://colab.research.google.com/github/zyaochen/zero-to-gpu/blob/main/colab/22-moe-ep.ipynb) · 上一章：[GPU-21｜LLM｜训练并行：TP、PP、DP、ZeRO 与 FP8](./21-train-parallel.md) · [目录](./README.md) · 下一章：[GPU-23｜LLM｜推理系统：KV cache、PagedAttention 与 PD 分离](./23-inference.md)
