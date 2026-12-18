# GPU-21｜LLM｜训练并行：TP、PP、DP、ZeRO 与 FP8

> **这篇文档解决什么问题**：大模型膨胀到单张 80 GB 显卡装不下、算不完时，必须沿多个维度切分到几百上千张卡上。切法不同，每张卡付出的代价截然不同：张量并行（TP）每层卡在 AllReduce，流水线并行（PP）卡在填充排空气泡，数据并行（DP）卡在梯度同步，分片（ZeRO/FSDP）多出参数收集，而 FP8 则直接把核心计算本身提速。本篇基于 ZeRO、Megatron-LM、PTD-P、Llama 3 与 DeepSeek-V3 的一线公开数据，算清显存账（16 字节模型状态 + 二次方激活）与等待账，给出由内到外的并行选型顺序。

**使用方式**：第 1 章拆解 4D 并行的等待归属；第 2、3 章算清模型状态与激活显存；第 4 至 7 章逐个剖析 ZeRO/FSDP、TP、PP 与序列/上下文并行（SP/CP）；第 8 章展开 FP8 精度与提速账本；第 9 章给出并行度选型顺序；第 10 章提供核对清单、配套代码实验与自测题。

**代码**：配套模拟器位于 [../21-train-parallel/](../21-train-parallel/)，包含 `sim_memory.py`（混合精度 Adam 16 字节/参数模型状态、Megatron 激活公式与统一口径 TP/DP AllReduce 通信）、`sim_parallel.py`（含激活显存可行性过滤及 BF16/FP8 估算的并行方案搜索）与 `test_parallel.py`（6 组严格单元测试），仅需 Python 3.9+ 标准库即可运行。

**主线位置**：[GPU-00｜索引｜从 0 开始 GPU 优化：路线、章节与练习](./README.md) 建立了时间账 $`T = T_{\text{compute}} + W_{\text{mem}} + W_{\text{host}} + W_{\text{comm}} + W_{\text{idle}}`$。[GPU-18｜集群｜NCCL：算法、协议与挂死排查](./18-nccl.md) 与 [GPU-20｜集群｜可靠性与可观测：故障、静默错误与 checkpoint](./20-reliability.md) 分别打通了集合通信与万卡级 ETTR。本篇进入训练作业内部：并行切分决定了 $`W_{\text{comm}}`$（TP/DP/CP/ZeRO 通信）与 $`W_{\text{idle}}`$（PP 气泡）的量级，而 FP8 直接压缩 $`T_{\text{compute}}`$。稀疏路由 MoE 模型引入的专家并行与 all-to-all 通信，交由下一篇 [GPU-22｜LLM｜MoE 与专家并行：all-to-all 与负载均衡](./22-moe-ep.md)。

## 导读 · 先给结论

- **不同切法在时间账的不同科目付账**：Llama 3 405B 组合使用 TP=8、PP=16、DP=64–128（长上下文加 CP=16），在 8K–16K H100 上跑出 38%–43% BF16 MFU（第 1 章）。[[1]](https://arxiv.org/pdf/2407.21783)
- **混合精度 Adam 模型状态严格占每参数 16 字节**：参数本身仅占 2 字节，8B 模型的完整模型状态高达 128 GB，单卡 80 GB H100 跑纯 DP 直接 OOM（第 2 章）。[[2]](https://arxiv.org/pdf/1910.02054)
- **长序列下激活显存比模型状态更凶猛**：8B 模型 32 层、序列 8,192、不重算时单微批激活约 **380.1 GB**；开启序列并行（SP）加选择性重算可压至约 1/5 且重算耗时开销极低（第 3 章）。[[3]](https://arxiv.org/pdf/2205.05198)
- **ZeRO 前两阶段几乎免费，第三阶段多付 50% 通信**：分片优化器与梯度可省 75%–87.5% 模型状态显存且通信不变；全分片参数后总通信从 $`2\Psi`$ 涨到 $`3\Psi`$（第 4 章）。[[2]](https://arxiv.org/pdf/1910.02054)
- **TP 锁死机内 NVLink，PP 气泡盯紧 $`(p-1)/m`$**：TP 每层前向两次、反向两次同步 AllReduce；PP 用 1F1B 控住显存，靠 $`m \gg p`$ 和交错调度把气泡压到一成以内（第 5、6 章）。[[4]](https://arxiv.org/pdf/1909.08053)[[5]](https://arxiv.org/pdf/2104.04473)
- **FP8 让 GEMM 峰值翻倍，但整步不能直接除以 2**：DeepSeek-V3 用细粒度分组缩放与定期 FP32 累加把 FP8 训练相对损失误差压在 **0.25%** 以内（第 8 章）。[[6]](https://arxiv.org/pdf/2412.19437)
- **选并行度按带宽由内到外排成 `[TP, CP, PP, DP]`**：解析模型只用来剔除 OOM 与明显次优组合，最终定案必须实测几十步（第 9 章）。[[1]](https://arxiv.org/pdf/2407.21783)[[5]](https://arxiv.org/pdf/2104.04473)

![并行切分决定每张卡在等什么](assets/21-train-parallel/fig-01.svg)

**与系列其他文档的分工**：[GPU-06｜硬件｜Tensor Core 与低精度：从 mma 到 FP8 和 FP4](./06-tensor-core.md) 拆解了硬件 Tensor Core 与 FP8 数值格式；[GPU-13｜单机｜NVLink 与 NVSwitch](./13-nvlink.md) 与 [GPU-18｜集群｜NCCL：算法、协议与挂死排查](./18-nccl.md) 覆盖物理互联与集合通信重叠；[GPU-14｜单机｜性能分析与 Profiling](./14-profiling.md) 讲 `nsys` 时间线定位；MoE 专家并行见 [GPU-22｜LLM｜MoE 与专家并行：all-to-all 与负载均衡](./22-moe-ep.md)。

## 第 1 章 · 并行切分决定每张卡在等什么

面对百亿、千亿参数大模型，只按"显存能放下就行"去拼并行度，往往一跑起来 MFU 只有二十出头。根源在于每一种并行切分都在时间账 $`T = T_{\text{compute}} + W_{\text{mem}} + W_{\text{host}} + W_{\text{comm}} + W_{\text{idle}}`$ 上开了不同的账单：

- **张量并行（TP）**：把单层权重矩阵横向/纵向劈开到多卡，每层前向两次、反向两次同步 AllReduce，直接焊在关键路径的 $`W_{\text{comm}}`$ 上（第 5 章）。
- **流水线并行（PP）**：按层把模型切成 $`p`$ 段，段间点对点激活通信很轻，但流水线填充与排空会在 $`W_{\text{idle}}`$ 里留下气泡（第 6 章）。
- **数据并行（DP）**：切分 batch，仅在反向传播中做梯度规约，大块通信可经分桶藏进反向计算（见 GPU-18）。
- **ZeRO / FSDP 分片**：消除 DP 间的显存冗余，前两阶段白拿显存，全分片则在 $`W_{\text{comm}}`$ 里多出参数 AllGather（第 4 章）。
- **上下文并行（CP）**：把超长序列切段分散到多卡，在 $`W_{\text{comm}}`$ 里付出注意力 K/V 收集代价（第 7 章）。

![四种切法，各付一种等待](assets/21-train-parallel/fig-02.svg)

观察 Llama 3 405B 预训练三个阶段的真实 4D 并行配置[[1]](https://arxiv.org/pdf/2407.21783)，最能看出工业界如何按硬件带宽层次拼装组合：

| 阶段 | 总卡数 | 并行配置（`TP × CP × PP × DP`） | 序列长度 | 每卡有效算力 | BF16 MFU |
|---|---|---|---|---|---|
| 阶段 1 | 8,192 H100 | `8 × 1 × 16 × 64` | 8,192 | 430 TFLOPs | **43%** |
| 阶段 2 | 16,384 H100 | `8 × 1 × 16 × 128` | 8,192 | 400 TFLOPs | **41%** |
| 长上下文阶段 | 16,384 H100 | `8 × 16 × 16 × 8` | 131,072 | 380 TFLOPs | **38%** |

更早的 Megatron PTD-P 在 3,072 张 A100 上训练 1 万亿参数模型，单卡达到 163 TFLOP/s（理论峰值的 **52%**），整集群总吞吐 502 PFLOP/s[[5]](https://arxiv.org/pdf/2104.04473)。两代标杆共同印证了一件事：万卡训练里，哪怕顶级团队也只能把四到五成硬件峰值转化为有效计算；把 TP 死锁在单机 8 卡、PP 跨机、DP 扩规模，是所有高 MFU 方案的共同底座。

## 第 2 章 · 模型状态：每个参数 16 字节

训练显存由两座大山组成：**模型状态（Model States）** 与 **激活值（Activations）**。新手最常犯的算账失误，是看到 8B 模型用 BF16 权重只占 16 GB，就以为一张 80 GB H100 跑纯数据并行绰绰有余——结果一启动就在第一步 `optimizer.step()` 立刻 OOM。

### 16 字节的精确构成

在标准混合精度 Adam 训练中，设模型总参数量为 $`\Psi`$，ZeRO 论文给出了精确的模型状态字节账[[2]](https://arxiv.org/pdf/1910.02054)：

$$M_{\text{states}} = \underbrace{2\Psi}_{\text{BF16/FP16 参数}} + \underbrace{2\Psi}_{\text{BF16/FP16 梯度}} + \underbrace{4\Psi}_{\text{FP32 主参数副本}} + \underbrace{4\Psi}_{\text{Adam 一阶动量 } m} + \underbrace{4\Psi}_{\text{Adam 二阶方差 } v} = 16\Psi\text{ 字节}$$

前向与反向用 16 位参数和梯度（各 $`2\Psi`$）；为了防止极小更新量在 BF16/FP16 精度下被舍入吃掉，Adam 优化器必须在后台额外维护一份 **FP32 主参数副本**（$`4\Psi`$）以及 FP32 动量与方差（各 $`4\Psi`$），优化器状态合计 $`K\Psi = 12\Psi`$[[2]](https://arxiv.org/pdf/1910.02054)。这里值得看清为什么不能省掉那 4 字节的 FP32 主参数副本：BF16 尾数只有 7 位（相对精度约 $`2^{-7} \approx 0.8\%`$），而大模型训练中学习率乘以梯度步长往往比权重本体小四到五个数量级；如果直接在 BF16 权重上做原地加法，更新量会因为对阶右移被彻底舍入为零，模型根本训不动。此外，实际使用 Megatron-LM 或 DeepSpeed 做多微批梯度累积时，框架往往还会额外保留一份 FP32 的主梯度累加缓冲区，把每参数模型状态进一步推高到 18 字节。权重本身只占全部模型状态的八分之一！

套进这把尺子立见分晓：1.5B 的 GPT-2 模型状态至少占 **24 GB**，7.5B 模型在纯数据并行下每卡要吃 **120 GB**[[2]](https://arxiv.org/pdf/1910.02054)；8B 模型单模型状态就高达 $`16 \times 8 = \mathbf{128\text{ GB}}`$，根本塞不进单张 80 GB H100。实测显存峰值时，务必在第一次 `optimizer.step()` 完成后调用 `torch.cuda.memory.max_memory_allocated()`[[8]](https://docs.pytorch.org/docs/2.15/generated/torch.cuda.memory.max_memory_allocated.html)——因为优化器动量与方差往往是惰性分配的，第一步前向结束读出的显存极具欺骗性。

![混合精度 Adam：每个参数 16 字节，参数本身只占 2 字节](assets/21-train-parallel/fig-03.svg)

## 第 3 章 · 激活显存往往比模型状态还大

模型状态只跟参数量 $`\Psi`$ 挂钩，但**激活显存**随序列长度 $`s`$、微批大小 $`b`$ 和层数 $`L`$ 暴涨——在长序列下，注意力分数矩阵甚至按 $`s^2`$ 膨胀，体量远远反超模型状态。

### Megatron 精确公式与 8B 实算

Korthikanti 等人针对标准 GPT 结构（16 位训练、多头注意力 + $`4h`$ MLP）推导出单层必须为反向传播保留的激活字节数[[3]](https://arxiv.org/pdf/2205.05198)：

$$M_{\text{act,layer}} = s b h \left(34 + \frac{5 a s}{h}\right)$$

其中 $`s`$ 为序列长度、$`b`$ 为微批大小、$`h`$ 为隐层维度、$`a`$ 为注意力头数。括号里 `34` 对应线性层、LayerNorm 和激活函数的输入；而 $`5as/h`$ 来自注意力分数矩阵，随序列长度 $`s`$ 呈二次方飙升（换成 GQA 或不同 MLP 宽度时系数微调，量级不变）。

用配套计算器 [../21-train-parallel/sim_memory.py](../21-train-parallel/sim_memory.py) 直接算一个 8B 规模形状（$`L=32, h=4096, a=32, s=8192, b=1`$）：

```bash
$ python3 sim_memory.py model --params 8 --hidden 4096 --layers 32 --seq 8192 --gpu h100-sxm
GPU              H100 SXM
模型参数             8.00B (TP=1)
隐层 / 头 / 层       h=4096, a=32, L=32
序列 / 微批          s=8192, b=1
可用显存             80.0 GB

项                             GB    % HBM
-----------------------------------------
参数 (BF16/FP16, 2B)         16.00    20.0%
梯度 (BF16/FP16, 2B)         16.00    20.0%
优化器状态 (FP32, 12B)          96.00   120.0%
模型状态合计 (16B/参数)           128.00   160.0%
-----------------------------------------
激活（不重算）                   380.10   475.1%
激活（选择性重算+SP）               36.51    45.6%
激活（全量重算+SP）                 2.15     2.7%
-----------------------------------------
总计（含激活:none）              508.10   635.1%
```

在 $`s = 8192`$ 下，$`5as/h = 320`$，单层激活高达 11.88 GB，32 层不重算单微批就要 **380.10 GB**——几乎是 128 GB 模型状态的 **3 倍**！

![8B 规模、序列 8192：激活比模型状态还大](assets/21-train-parallel/fig-04.svg)

### 别一上来就开全量重算：SP + 选择性重算

面对显存告急，很多工程师习惯随手打开全量激活重算（Full Activation Checkpointing），结果显存降到 2.15 GB，步时间却直接多出三四成（等于把整个前向白算两遍）。更聪明的解法是 **序列并行（SP）+ 选择性重算（Selective Recomputation）**[[3]](https://arxiv.org/pdf/2205.05198)：

- **选择性重算**精准丢弃括号里占显存最大、重算成本却极低的 $`5as/h`$ 注意力项，保留便宜的线性层输入；
- **序列并行（SP）** 与 TP 搭配，把整层激活再除以 TP 度 $`t`$，总激活压至：

$$M_{\text{act,selective+SP}} = \frac{34 s b h L}{t}$$

代入上面的 8B 算例，32 层激活先从 380.10 GB 跌到 **36.51 GB**，再经 `TP=8` 切分后每卡仅剩 **4.56 GB**。论文实测表明，两者联用能把激活显存压到约五分之一，同时把全量重算带来的额外计算开销削减 **90% 以上**——在 22B 模型上全量重算拖慢 39% 而选择性重算只多 7%，在 GPT-3/MT-NLG 上仅增加 1.6%–2.7% FLOPs；2,240 卡 A100 训练 530B 模型时，MFU 达到 **54.2%**，比全量重算（42.1%）直接快了 **29%**[[3]](https://arxiv.org/pdf/2205.05198)。

## 第 4 章 · ZeRO 和 FSDP：用通信换显存

纯数据并行里，64 张卡各自存着 64 份一模一样的优化器状态和梯度，极其浪费。**ZeRO**（Zero Redundancy Optimizer）与 **PyTorch FSDP** 的核心思想是把这份冗余按数据并行度 $`N_d`$ 切碎，每张卡只存自己负责的 $`1/N_d`$，用到全量时再跨卡拼起来。

### 三个阶段的显存与通信账本

标准数据并行每步对梯度做一次 AllReduce（内部拆成一次 ReduceScatter + 一次 AllGather），每卡总通信量为 $`2\Psi`$[[2]](https://arxiv.org/pdf/1910.02054)。ZeRO 逐级剥离冗余的成本极其透明[[2]](https://arxiv.org/pdf/1910.02054)：

| 阶段 | 分片内容 | 每卡模型状态（$`N_d`$ 路 DP） | 7.5B / 64 卡实算 | 通信量（相对 DP） |
|---|---|---|---|---|
| **纯 DP** | 无 | $`16\Psi`$ | 120.0 GB | $`2\Psi`$（`1.0x`） |
| **ZeRO-1**（$`P_{os}`$） | 优化器状态 | $`4\Psi + \frac{12\Psi}{N_d}`$ | 31.4 GB（约 1/4） | $`2\Psi`$（`1.0x`，不变） |
| **ZeRO-2**（$`P_{os+g}`$） | 优化器 + 梯度 | $`2\Psi + \frac{14\Psi}{N_d}`$ | 16.6 GB（约 1/8） | $`2\Psi`$（`1.0x`，不变） |
| **ZeRO-3**（$`P_{os+g+p}`$） | 优化器 + 梯度 + 参数 | $`\frac{16\Psi}{N_d}`$ | 1.9 GB（线性降 64 倍） | $`3\Psi`$（**`1.5x`，多 50%**） |

这张表说明了一切：**ZeRO-1 与 ZeRO-2 几乎是白捡的午餐**——显存骤降到四分之一、八分之一，通信量一比特都没多（原本 AllReduce 里就有 ReduceScatter 和 AllGather，只是换成了对更新后参数的 AllGather）。真正开始"用通信换显存"是从 **ZeRO-3 / FSDP 全分片** 开始的：前向与反向用完参数就丢，下次用还得重新 AllGather 一遍，总通信暴涨 50% 达到 $`3\Psi`$[[2]](https://arxiv.org/pdf/1910.02054)[[9]](https://arxiv.org/pdf/2304.11277)。

![ZeRO：前两个阶段省显存不加通信，第三个阶段多 50%](assets/21-train-parallel/fig-05.svg)

### 别盲开 ZeRO-3：混合分片与 Llama 3 的折中

一上来就默认开 ZeRO-3 是非常典型的负优化——显存虽然宽裕得用不完，但在小 batch 或跨机带宽吃紧时，多出来的 50% 参数 AllGather 根本藏不住，步时间反而拉长。具体拆解这多出的 $`1\Psi`$ 流量：前向传播算第 $`l`$ 层前必须先 AllGather 该层参数（$`0.5\Psi`$ 等效双向总量记为 $`\Psi`$）、算完立刻释放；反向传播算第 $`l`$ 层前又要再 AllGather 一遍该层参数（再付 $`\Psi`$），算完梯度后再 ReduceScatter 归还各自分片（$`\Psi`$），三者相加正是 $`3\Psi`$。想把这笔额外通信藏住，必须借助 FSDP 的前向预取（`forward_prefetch`）——在算第 $`l`$ 层 GEMM 的同时，后台通信流提前拉取第 $`l+1`$ 层的参数分片，并配合 `limit_all_gathers` 防止提前拉取太多层把刚省下的显存又撑爆。PyTorch FSDP 还支持通过分片因子做**混合分片（Hybrid Sharding，HSDP）**：在单机 8 卡 NVLink 域内做全分片、跨机只做普通 DP 梯度同步，既吃满高速机内带宽又避开跨机频繁收集参数[[9]](https://arxiv.org/pdf/2304.11277)。Llama 3 则更精细地选在 ZeRO-2 与 ZeRO-3 之间——用 FSDP 分片优化器和梯度，但在前向结束后**不把参数立刻重新分片**，从而省去反向传播时额外的一次参数 AllGather[[1]](https://arxiv.org/pdf/2407.21783)。原则很简单：永远选"能装下显存的最低分片阶段"。

## 第 5 章 · 张量并行：每层都等一次 all-reduce

如果连单层权重或单卡激活都装不下，或者跨机分片吃不消，就必须切开单个矩阵乘本身——这就是**张量并行（Tensor Parallelism，TP）**。

### Megatron 切法与关键路径通信账

Megatron-LM 的经典切法极其优雅：将每个 Transformer 层的 MLP 第一层线性变换权重 $`A`$ 按列切分为 $`[A_1, A_2]`$，第二层权重 $`B`$ 按行切分为 $`\begin{bmatrix} B_1 \\ B_2 \end{bmatrix}`$。因为逐元素非线性函数（GeLU / SwiGLU）满足 $`\text{GeLU}(X[A_1, A_2]) = [\text{GeLU}(XA_1), \text{GeLU}(XA_2)]`$，两层矩阵乘之间**完全不需要任何卡间通信**；直到第二层输出部分和 $`Y_1 B_1`$ 与 $`Y_2 B_2`$ 之后，才做一次 AllReduce 相加还原完整隐层。注意力模块同样按多头天然独立切分，只在输出投影矩阵 $`W_O`$ 末尾做一次 AllReduce。于是整个 Transformer 层前向仅需 2 次 AllReduce、反向对称需要 2 次 AllReduce（合计每层 4 次）[[4]](https://arxiv.org/pdf/1909.08053)。在 512 张 GPU 上训练 8.3B 模型时，8 卡机内 TP 配合 64 路 DP 达到了 15.1 PFLOP/s、扩展效率 **76%**[[4]](https://arxiv.org/pdf/1909.08053)。

按统一口径算清这笔流量：单次 AllReduce 传输的是该层激活张量 $`S = b \cdot s \cdot h \cdot 2`$ 字节（BF16），环形 AllReduce 下每卡实际收发系数为 $`2(t-1)/t`$，因此单层 4 次同步的总通信量为：

$$V_{\text{TP,layer}} = 4 \times (2 b s h) \times \frac{2(t - 1)}{t}$$

以 $`b=1, s=8192, h=4096, t=8`$ 为例，单次激活仅 67.1 MB，每卡收发系数 1.75，32 层总计约 15.0 GB；在 H100 单向 450 GB/s 的第四代 NVLink[[10]](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/) 上仅需约 33.4 ms，完全在可控范围内。

![张量并行每层都等 all-reduce，所以只放在机内](assets/21-train-parallel/fig-06.svg)

### 铁律：TP 永远留在单机 NVLink 域内

为什么 PTD-P 论文把"TP 度一般不超过单机卡数"写成了第一条黄金法则[[5]](https://arxiv.org/pdf/2104.04473)，FSDP 论文与 Llama 3 也无一例外把 TP 死死锁在 `TP=8`[[9]](https://arxiv.org/pdf/2304.11277)[[1]](https://arxiv.org/pdf/2407.21783)？原因就在 GPU-17 算过的那个 9 倍断层：TP 的 AllReduce 卡在每一层的计算关键路径正中央，前一层通信没完下一层就动不了；一旦为了省显存把 TP 从 8 拉到 16 跨出节点，链路带宽骤降为 50 GB/s 网卡，每层通信时间立刻暴涨近十倍，整机算力瞬间腰斩。显存不够时宁可加 PP 或分片，绝不轻易让 TP 跨机（除非处于 NVL72 这类 72 卡整机柜 NVLink 域内）。

## 第 6 章 · 流水线并行：气泡是 $`(p-1)/m`$

跨出单机 8 卡后，模型依然放不下怎么办？把模型的 $`L`$ 层按顺序切成 $`p`$ 段，放到 $`p`$ 台节点上接力执行——这就是**流水线并行（Pipeline Parallelism，PP）**。相邻阶段之间每层边界只做一次点对点激活传递，跨机通信极轻，但付出的代价转移到了时间账的 $`W_{\text{idle}}`$：**流水线气泡（Bubble）**。

### 气泡公式与 1F1B / 交错调度

将一个全局微批序列拆成 $`m`$ 个微批（microbatch）送入 $`p`$ 级流水线，填充和排空两头的总空闲时间为 $`(p-1)(t_f + t_b)`$，而有效计算时间为 $`m(t_f + t_b)`$，因此流水线气泡占比为[[5]](https://arxiv.org/pdf/2104.04473)：

$$f_{\text{bubble}} = \frac{p - 1}{m}$$

这条简洁的公式立刻暴露了 PP 的两大博弈：

1. **必须满足 $`m \gg p`$**：若 $`p=4, m=4`$，气泡高达 **75%**；若 $`p=8, m=8`$，气泡飙到 **87.5%**（几乎全员空转）；只有当 $`m=64`$（$`8p`$）时，$`p=8`$ 的气泡才压回 **10.9%**。实战里常见一个误区：固定全局 batch 不变却盲目把 PP 从 4 加到 16，结果每条流水线分到的微批数 $`m`$ 被压缩，气泡反暴涨导致 MFU 暴跌。
2. **用 1F1B 解决大 $`m`$ 引发的显存爆炸**：早期的 GPipe 先把全部 $`m`$ 个微批前向算完再统一反向，必须同时囤积 $`m`$ 份激活，大 $`m`$ 直接 OOM；**PipeDream-Flush 的 1F1B（一前向一反向）调度**把每一步拆成热身（Warmup）、稳态（1F1B）与排空（Cooldown）三段——第 0 级最多连续发起 $`p`$ 个前向后就必须等反向回流，每完成一次反向立刻释放一份激活，把全流水线的最大在途微批数死死锁在 $`\le p`$ 个，气泡维持 $`(p-1)/m`$ 不变，显存却大幅下降[[5]](https://arxiv.org/pdf/2104.04473)。不过要注意 1F1B 存在**首尾阶段显存不均衡**：第 0 级在途存 $`p`$ 份激活（还常带着词表 Embedding），而最后一级只存 1 份激活（却带着超大词表的 LM Head 与 Cross-Entropy loss），因此大规模训练常人为给首尾两个阶段少排 1–2 个 Transformer 层来拉平峰值显存。
3. **交错调度与 DualPipe 进一步榨干气泡**：PTD-P 的**交错 1F1B**（Interleaved 1F1B）让每张卡承担 $`v`$ 段不相邻的虚拟阶段（要求 $`m`$ 为 $`p`$ 的整数倍），将气泡再除以 $`v`$，实测吞吐提升 **10% 以上**[[5]](https://arxiv.org/pdf/2104.04473)；DeepSeek-V3 的 **DualPipe** 则从流水线两端双向注入微批，把前向计算与反向通信深度咬合，进一步压平气泡与跨机通信暴露[[6]](https://arxiv.org/pdf/2412.19437)。

![流水线气泡占比 (p−1)/m：m 要远大于 p](assets/21-train-parallel/fig-07.svg)

## 第 7 章 · 序列并行和上下文并行：长序列的激活怎么切

当训练上下文从 8K 拉长到 128K（131,072）时，TP、PP 与 DP 统统失效——沿第 3 章公式把 $`s=131,072`$ 代进 8B 形状，光注意力分数一项 $`5as/h = 5,120`$ 就让单层未重算激活冲上惊人的 **2,767 GB**；即便用 **FlashAttention** 完全免除保存注意力矩阵、把激活显存压回关于 $`s`$ 的线性增长[[11]](https://arxiv.org/pdf/2205.14135)，单层线性激活依然有 **18.3 GB**（32 层近 586 GB），必须在序列维度开刀。

### 序列并行（SP）与上下文并行（CP）的分工

沿序列维切分有两把手术刀，分工极为明确：

- **序列并行（SP）——机内免费切激活**：TP 只切开了线性层矩阵乘，LayerNorm 与 Dropout 在 TP 组内原本是重复计算、重复存激活的。SP 把这些非张量并行区域沿序列维切成 $`t`$ 份，进 TP 区前做一次 AllGather、出 TP 区做一次 ReduceScatter[[3]](https://arxiv.org/pdf/2205.05198)。由于原本 TP 的环形 AllReduce 本身就等价于一次 ReduceScatter 加一次 AllGather，**SP 与 TP 合用时总通信量一字节都没多**，却白赚了把整层激活除以 $`t`$ 的红利[[3]](https://arxiv.org/pdf/2205.05198)。
- **上下文并行（CP）——跨卡切超长序列**：序列飙到 128K 时，单靠机内 `TP=8` 除以 8 仍杯水车薪（千万别为了切序列把 TP 扩到 16 跨机！），必须引入独立的 **CP** 维度把长序列切成段分给多组卡[[1]](https://arxiv.org/pdf/2407.21783)。

![长序列：激活沿序列维切](assets/21-train-parallel/fig-08.svg)

Llama 3 405B 的 128K 长上下文阶段给出了教科书级示范[[1]](https://arxiv.org/pdf/2407.21783)：团队将序列切成 $`2 \times \text{CP}`$ 块，每个 CP rank 取**头尾对称的两块**（如第 0 块配最后一块），巧妙拉平因果注意力下三角掩码造成的负载不均；计算注意力时先 AllGather 全量 K/V 再算本地 Q。业界另一条经典路径是 **Ring Attention**——把 K/V 块沿逻辑环一站站传给邻居，用当前块的 FlashAttention 计算盖住下一块的 P2P 传输。之所以 Llama 3 仍选择了看似更朴素的 AllGather K/V，原因很实在：在 GQA 架构下（405B 仅 8 个 KV 头），K/V 体积只有 Q 的八分之一，而注意力计算量按 $`O(s^2)`$ 增长、K/V 通信仅按 $`O(s)`$ 增长，计算耗时比通信大出不止一个数量级，且 AllGather 无需改动复杂的文档内变长注意力掩码[[1]](https://arxiv.org/pdf/2407.21783)。最终在 `TP=8, CP=16, PP=16, DP=8` 下，每组卡处理的局部序列回到熟悉的 `8,192`，MFU 仅从短序列的 41% 微降至 **38%**[[1]](https://arxiv.org/pdf/2407.21783)。

切分超长序列时还须留心一点：CP 切开的是序列维的激活和注意力计算，但对模型参数本身零切分，因此 CP 往往与 ZeRO/FSDP 组合使用——切长序列靠 CP，切模型状态靠 TP/PP/ZeRO，各司其职才不会互相挤占通信带宽。

## 第 8 章 · FP8：算力翻倍，精度要管

前七章一直在削减 $`W_{\text{comm}}`$ 与 $`W_{\text{idle}}`$，**FP8 混合精度训练**则直击账本的第一项——把 $`T_{\text{compute}}`$ 本身砍短。H100 SXM 产品页标注的稀疏 FP8 峰值 3,958 TFLOPS 与 BF16 1,979 TFLOPS 折算回稠密口径后分别是 **1,979 TFLOPS** 与 **989 TFLOPS**[[13]](https://www.nvidia.com/en-us/data-center/h100/)，Tensor Core 稠密 GEMM 算力恰好翻倍，且反向激活可用 FP8 暂存进一步减负显存。

### E4M3 / E5M2 编码与 DeepSeek-V3 实战方案

FP8 分为两种标准编码[[12]](https://arxiv.org/pdf/2209.05433)：**E4M3**（4 位指数 + 3 位尾数，舍弃无穷大表示以换取更大范围，最大值 **448**，精度更高）与 **E5M2**（5 位指数 + 2 位尾数，最大值 **57,344**，动态范围更宽）。由于 8 位动态范围极窄，张量转入 FP8 前必须乘以缩放因子拉入有效区间[[12]](https://arxiv.org/pdf/2209.05433)。

DeepSeek-V3 首次在超大规模 MoE 预训练（仅耗 2.788M H800 GPU 小时）上把 FP8 跑到了与 BF16 近乎无损的精度——全程相对 BF16 基线的损失误差严格控制在 **0.25% 以内**[[6]](https://arxiv.org/pdf/2412.19437)，核心靠四项精细工程：

1. **三大核心 GEMM 全上 FP8**：前向 `Fprop`、激活梯度 `Dgrad` 与权重梯度 `Wgrad` 均以 FP8 输入、BF16/FP32 输出，同时以 FP8 缓存反向激活大幅省显存[[6]](https://arxiv.org/pdf/2412.19437)。
2. **数值敏感模块稳守高精度**：Embedding、输出头、MoE 路由门控、归一化与注意力算子一律保留在 BF16/FP32[[6]](https://arxiv.org/pdf/2412.19437)。
3. **细粒度分组缩放驯服离群值**：整张量缩放极易被个别超大离群值毁掉全局精度；DeepSeek-V3 将激活按 `1 × 128` tile（反向 `128 × 1`）、权重按 `128 × 128` block 独立缩放，把离群值的破坏半径锁死在极小局部块内[[6]](https://arxiv.org/pdf/2412.19437)。
4. **全张量统一 E4M3 + 定期升至 CUDA Core FP32 累加**：摒弃传统"前向 E4M3、反向 E5M2"的常规做法，全部张量统一采用精度更高的 E4M3，同时每累加 128 个元素便把 Tensor Core 内部低精度部分和提拔到 CUDA Core 上做 FP32 累加，根除硬件累加器截断误差[[6]](https://arxiv.org/pdf/2412.19437)。

![FP8：GEMM 峰值翻倍，精度靠细粒度缩放](assets/21-train-parallel/fig-09.svg)

切入 FP8 时务必记住阿姆达尔定律：**不要按硬件峰值翻倍去幻想整步时间减半**。FP8 只加速 GEMM，注意力、LayerNorm、量化/反量化 kernel、集合通信和流水线气泡一毫秒都不会少。在 `sim_parallel.py scheme` 中对比同配置（8B、64 × H100、TP=8、PP=2、选择性重算）切入 `--dtype fp8` 后的端到端时间构成：

```bash
$ python3 sim_parallel.py scheme --params 8 --seq 8192 --layers 32 --hidden 4096 \
    --ngpus 64 --tp 8 --pp 2 --dtype fp8 --gpu h100-sxm
计算时间           2274.26 ms   # 对比 BF16 3791.71 ms，缩短约 40%
TP 通信          2038.90 ms (917.50 GB/GPU)
PP 气泡          142.14 ms (6.2%)
DP 通信          30.00 ms (暴露 15.00 ms)
总时间 (est)      4470.30 ms
MFU            33.9% (FP8 峰值口径)
```

可以看到，计算时间从 BF16 的 `3791.71 ms` 缩到 `2274.26 ms`，但由于 `TP 通信` 仍稳稳占着 `2038.90 ms`，整步通信占比反向攀升，FP8 峰值口径下的表观 MFU 也随之折半区间。另一方面，由于算力变快了一倍，原本能被 BF16 计算盖住的 DP 通信和主机侧算子下发缝隙也会在 FP8 下重新露头，必须同步核查通信与计算重叠、梯度分桶和算子融合。因此切入 FP8 前必须先用 profiler 量清 GEMM 的时间占比再算收益，同时持续盯着与 BF16 基线的验证集 loss 曲线。

## 第 9 章 · 选方案：先放得下，再按带宽由内到外排

PTD-P 论文用实测证明：即使在高速集群网络上，次优的 TP 与 PP 组合依然会让吞吐暴跌 **2 倍**，因为各并行维度的通信、气泡和显存效应高度非线性耦合[[5]](https://arxiv.org/pdf/2104.04473)。选并行度必须遵循清晰的硬件带宽层次与排除顺序。

### 由内到外的四维排布：`[TP, CP, PP, DP]`

PTD-P 的三条铁律（TP 止步于单机卡数、TP × PP 只做到装得下显存、DP 用来横向扩规模并精调微批）[[5]](https://arxiv.org/pdf/2104.04473)，在 Llama 3 里凝练成了最核心的拓扑映射次序：**由内到外排布 `[TP, CP, PP, DP]`**[[1]](https://arxiv.org/pdf/2407.21783)——通信最密、最卡关键路径的维度塞进机内 450 GB/s NVLink，最外层延迟可达数十微秒的多跳网络只留给可重叠的 DP 和轻通信的 PP。

具体落地按五步收敛：

1. **先算显存硬账**：模型状态按 $`16\Psi`$，激活按 $`sbh(34 + 5as/h)L`$，默认先开 FlashAttention + SP + 选择性重算。
2. **机内定 TP**：仅在显存或激活装不下时，在单机 NVLink 内逐步调大 TP（2 → 4 → 8），绝不轻易跨机。
3. **跨机补 PP 与 CP**：单机仍装不下再加 PP，同时盯死 $`m \ge 4p\text{–}8p`$ 控气泡；长序列激活撑爆时补 CP。
4. **选最低可行分片**：剩余模型状态优先用免费白拿的 ZeRO-1/2 消化，仍差一口气再上混合分片或 ZeRO-3。
5. **余卡全给 DP**：剩下的卡全扩 DP，同时警惕单 DP 组 batch 过小拉低效率（Llama 3 从 8K 扩到 16K 卡、DP 从 64 翻倍至 128 后，每组 batch 从 32 减半至 16，MFU 从 43% 降到 41%[[1]](https://arxiv.org/pdf/2407.21783)）。

![选方案：先放得下，再按带宽由内到外排](assets/21-train-parallel/fig-10.svg)

### 用解析模拟器剪枝，用实测几十步拍板

运行配套搜索器 [../21-train-parallel/sim_parallel.py](../21-train-parallel/sim_parallel.py) 对比 8B 模型、$`s=8192`$、64 × H100 在**关闭重算**与**开启选择性重算**下的可行域变化，能直观看到激活显存如何彻底重塑搜索空间：

```bash
$ python3 sim_parallel.py search --params 8 --seq 8192 --layers 32 --hidden 4096 \
    --ngpus 64 --tp-max 8 --pp-max 4 --recompute none --gpu h100-sxm
 TP  PP  DP     MFU      状态+激活      激活       策略        计算      暴露通信     气泡%
----------------------------------------------------------------------------------
  8   1   8   51.7%     63.5GB   47.5G      纯DP  3791.7ms  2073.9ms    0.0%
  8   2   4   49.9%     55.5GB   47.5G      纯DP  3791.7ms  2053.9ms    6.2%
  8   4   2   49.0%     51.5GB   47.5G      纯DP  3791.7ms  2043.9ms    9.4%

共 3 个可行方案（枚举 12 个，剔除 9 个显存不足；显示前 3 个）。

$ python3 sim_parallel.py search --params 8 --seq 8192 --layers 32 --hidden 4096 \
    --ngpus 64 --tp-max 8 --pp-max 4 --gpu h100-sxm
 TP  PP  DP     MFU      状态+激活      激活       策略        计算      暴露通信     气泡%
----------------------------------------------------------------------------------
  1   1  64   73.9%     54.3GB   36.5G   ZeRO-2  3791.7ms   315.0ms    0.0%
  1   2  32   72.5%     54.0GB   36.5G   ZeRO-1  3791.7ms   155.0ms    6.2%
  1   4  16   71.8%     46.0GB   36.5G   ZeRO-1  3791.7ms    75.0ms    9.4%
```

不开启重算时，12 个候选方案里有 9 个直接因 380 GB 激活被显存过滤淘汰，只剩 `TP=8` 存活；一旦打开选择性重算把激活压到 36.5 GB，`TP=1, PP=1, DP=64` 配合 ZeRO-2 反而因为彻底省去每层 TP AllReduce 跃居前列。不过务必牢记：解析模型对核心利用率与通信重叠做了常数化假设，**它只用于快速淘汰 OOM 和明显糟糕的候选；排在前三五名的方案，最终一定要拉到真机上各跑几十步，看实测 MFU、峰值显存和 `nsys` 时间线一锤定音**。

## 第 10 章 · 上线前核对清单与自测

前九章打通了稠密大模型训练的显存账、通信账、气泡账与 FP8 加速账。上线前逐条核查下表，并用配套模拟器把所有边界条件亲手跑一遍。

### 核对清单

| 检查项 | 查验手段 | 放行标志 |
|---|---|---|
| 模型状态按 16 字节核对 | $`16\Psi`$ 对照第一步 `optimizer.step()` 后峰值显存（第 2 章） | 估算与 `max_memory_allocated()` 实测基本吻合 |
| 激活显存显式估算 | 代入 $`sbh(34 + 5as/h)L`$ 核算不重算与重算差值（第 3 章） | 摸清长序列激活占比，不盲开全量重算 |
| SP + 选择性重算生效 | 核查框架配置与步时间开销（第 3、7 章） | 激活大降而重算耗时控制在个位数百分比 |
| 分片阶段选最低可行档 | 对比纯 DP / ZeRO-1 / ZeRO-2 / ZeRO-3 步时间（第 4 章） | 优先 ZeRO-1/2 或混合分片，不白付 50% 参数通信 |
| TP 严守机内 NVLink | 核对 `TP <= 单机卡数`（第 5 章） | 无跨机 TP AllReduce |
| 流水线气泡受控 | 核对 $`(p-1)/m`$ 并在 `nsys` 测量首尾空窗（第 6 章） | $`m \ge 4p\text{–}8p`$，气泡压在一成左右或启用交错调度 |
| 超长序列配齐 Flash + CP | 在目标上下文长度测峰值显存（第 7 章） | 保持 TP 在机内，按 `[TP, CP, PP, DP]` 由内到外排布 |
| FP8 按 GEMM 占比算账 | profiler 统计 GEMM 时间占比 + 对比 BF16 loss（第 8 章） | 敏感模块留高精度，损失偏差受控，不按峰值翻倍虚估 |
| 候选方案真机实测定案 | 前 3–5 个解析候选各跑几十步（第 9 章） | 步时间、MFU 与峰值显存均为真机实测值 |

### 代码练习

进入 [../21-train-parallel/](../21-train-parallel/)，全部脚本遵循 Python 3.9+ 标准库语法（刻意规避仅在 Python 3.12 支持的 PEP 701 f-string 嵌套写法[[7]](https://docs.python.org/3/whatsnew/3.12.html)），可直接运行：

```bash
cd 21-train-parallel
# 1. 运行全部 6 组单元测试（校验 ZeRO 7.5B/64卡数字、Megatron 激活、1F1B 气泡、统一通信、FP8 与可行性搜索）
python3 test_parallel.py

# 2. 拆解 8B 模型 16 字节模型状态与三种重算模式下的激活显存
python3 sim_memory.py model --params 8 --hidden 4096 --layers 32 --seq 8192 --gpu h100-sxm

# 3. 对比纯 DP 与 ZeRO-3 显存，并核对统一口径 TP/DP AllReduce 通信量
python3 sim_memory.py parallel --params 8 --ngpus 64 --strategy dp --gpu h100-sxm
python3 sim_memory.py parallel --params 8 --ngpus 64 --strategy zero3 --gpu h100-sxm
python3 sim_memory.py comm --params 8 --ngpus 64 --layers 32 --hidden 4096 --gbs-tokens 8192 --tp 8 --pp 2 --dp 4

# 4. 对比开启/关闭选择性重算对方案搜索的筛选效应，并测试 FP8 加速
python3 sim_parallel.py search --params 8 --seq 8192 --layers 32 --hidden 4096 --ngpus 64 --tp-max 8 --pp-max 4 --recompute none --gpu h100-sxm
python3 sim_parallel.py search --params 8 --seq 8192 --layers 32 --hidden 4096 --ngpus 64 --tp-max 8 --pp-max 4 --gpu h100-sxm
python3 sim_parallel.py scheme --params 8 --seq 8192 --layers 32 --hidden 4096 --ngpus 64 --tp 8 --pp 2 --dtype fp8 --gpu h100-sxm
```

推荐动手完成三个拓展对照实验：

1. **验证 70B 模型跨机选型**：把 `sim_parallel.py search` 的参数改成 `--params 70 --layers 80 --hidden 8192 --seq 8192 --ngpus 128 --tp-max 8 --pp-max 8`，观察在大模型下纯 DP 与低 TP 方案如何被显存刷掉、最优组合如何自动收敛到 `TP=8` + `PP` + `ZeRO`。
2. **观察阿姆达尔定律下的 FP8 加速天花板**：固定 `sim_parallel.py scheme --dtype fp8`，将 `--gemm-frac` 分别设为 `0.5`、`0.7`、`0.9`，对比 BF16 与 FP8 的计算时间与整步总时间缩减比例。
3. **追踪长序列激活爆炸**：在 `sim_memory.py model` 上把 `--seq` 从 `4096` 依次拉到 `8192`、`32768`、`131072`，对比不重算激活（二次方飙升）与选择性重算 + SP（线性增长）之间的差距。

### 自测题

1. 混合精度 Adam 每个参数需要多少字节模型状态？各占几字节？为什么 8B 模型不能在 80 GB 显卡上用纯 DP 训练？
2. 每层激活 $`sbh(34 + 5as/h)`$ 里，哪一项随序列长度二次方增长？选择性重算与序列并行（SP）各自压掉哪一部分？
3. ZeRO 三个阶段分别把每卡模型状态压到多少？为什么说 ZeRO-1/2 几乎不增加通信，而 ZeRO-3 多出 50% 通信？
4. 为什么 PTD-P 与 Llama 3 都把 TP 严格限制在单机 8 卡以内？Llama 3 的四个并行维度由内到外怎样排列？
5. $`p=8`$ 段流水线、$`m=16`$ 个微批时气泡占比是多少？1F1B 调度主要省的是气泡还是显存？
6. H100 的稠密 FP8 峰值是 BF16 的 2 倍，为什么切到 FP8 后整步训练时间往往远达不到提速 2 倍？DeepSeek-V3 用哪两项核心技术稳住了 FP8 精度？

### 下一步

本篇处理的都是**稠密（Dense）** Transformer——每个 token 都要乘遍全部参数。而现代超大规模模型越来越倾向 **MoE（混合专家）** 架构：参数量动辄数千亿，每个 token 却只激活少数几个专家。把专家切到不同 GPU 上后，常规的规则 AllReduce 变成了高度动态、极易偏斜的 **all-to-all** 通信与负载均衡难题。下一篇 [GPU-22｜LLM｜MoE 与专家并行：all-to-all 与负载均衡](./22-moe-ep.md) 展开拆解。

## 参考文献

按正文首次引用顺序编号，资料截至 2026 年 11 月中。

[1] Llama Team, AI @ Meta. The Llama 3 Herd of Models. arXiv 2407.21783 (2024) [arxiv.org/pdf/2407.21783](https://arxiv.org/pdf/2407.21783)

[2] Rajbhandari et al. ZeRO: Memory Optimizations Toward Training Trillion Parameter Models. arXiv 1910.02054 [arxiv.org/pdf/1910.02054](https://arxiv.org/pdf/1910.02054)

[3] Korthikanti et al. Reducing Activation Recomputation in Large Transformer Models. arXiv 2205.05198 [arxiv.org/pdf/2205.05198](https://arxiv.org/pdf/2205.05198)

[4] Shoeybi et al. Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism. arXiv 1909.08053 [arxiv.org/pdf/1909.08053](https://arxiv.org/pdf/1909.08053)

[5] Narayanan et al. Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM. arXiv 2104.04473 [arxiv.org/pdf/2104.04473](https://arxiv.org/pdf/2104.04473)

[6] DeepSeek-AI. DeepSeek-V3 Technical Report. arXiv 2412.19437 [arxiv.org/pdf/2412.19437](https://arxiv.org/pdf/2412.19437)

[7] Python Documentation. What's New In Python 3.12（PEP 701：f-string 语法形式化） [docs.python.org/3/whatsnew/3.12.html](https://docs.python.org/3/whatsnew/3.12.html)

[8] PyTorch 2.15 Documentation. torch.cuda.memory.max_memory_allocated [docs.pytorch.org/docs/2.15/generated/torch.cuda.memory.max_memory_allocated.html](https://docs.pytorch.org/docs/2.15/generated/torch.cuda.memory.max_memory_allocated.html)

[9] Zhao et al. PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel. VLDB 2023 [arxiv.org/pdf/2304.11277](https://arxiv.org/pdf/2304.11277)

[10] NVIDIA Technical Blog. NVIDIA Hopper Architecture In-Depth (2022) [developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)

[11] Dao et al. FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness. NeurIPS 2022 [arxiv.org/pdf/2205.14135](https://arxiv.org/pdf/2205.14135)

[12] Micikevicius et al. FP8 Formats for Deep Learning. arXiv 2209.05433 [arxiv.org/pdf/2209.05433](https://arxiv.org/pdf/2209.05433)

[13] NVIDIA. H100 Tensor Core GPU 产品页 [www.nvidia.com/en-us/data-center/h100/](https://www.nvidia.com/en-us/data-center/h100/)

---

[在 Colab 里跑本章 CPU 练习](https://colab.research.google.com/github/zyaochen/zero-to-gpu/blob/main/colab/21-train-parallel.ipynb) · 上一章：[GPU-20｜集群｜可靠性与可观测：故障、静默错误与 checkpoint](./20-reliability.md) · [目录](./README.md) · 下一章：[GPU-22｜LLM｜MoE 与专家并行：all-to-all 与负载均衡](./22-moe-ep.md)
