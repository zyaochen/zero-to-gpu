# GPU-23｜LLM｜推理系统：KV cache、PagedAttention 与 PD 分离

> **这篇文档解决什么问题**：大模型从训练转入在线推理后，硬件瓶颈瞬间切换——不再卡在反向梯度与跨机 AllReduce，而是卡在 **KV cache 显存墙**、**解码阶段 HBM 带宽墙** 与 **多请求调度干扰**。本篇以 Llama 3 70B 部署在 8 张 H100 SXM 上为主线算例，定量推演 KV 字节账、TP 切分后的单卡并发上限、Decode 的 TPOT 下限，再基于 vLLM、Orca、Sarathi-Serve、DistServe、Splitwise、Mooncake 与 SGLang 的实测数据，讲清分页、连续批处理、分块预填充、PD 分离、结构压缩与前缀复用如何协同拉高 Goodput。

**使用方式**：第 1 章切分推理的 Prefill 与 Decode 两阶段；第 2 至 4 章算清 KV 字节、并发显存与解码带宽三本硬账；第 5 至 8 章逐一拆解 PagedAttention、连续批处理/分块预填充、PD 分离以及 KV 压缩与复用；第 9 章用双 SLO Goodput 统一度量；第 10 章提供核对清单、配套代码实验与自测题。

**代码**：配套模拟器位于 [../23-inference/](../23-inference/)，包含 `sim_kv.py`（KV 字节账、按 TP 切分单卡并发上限、MHA/GQA/MLA 对比与带 HBM 容量拦截的 batch 扫描）、`sim_decode.py`（Decode 延迟/吞吐与 OOM 边界）、`sim_pd.py`（Prefill Roofline、单次 KV 传输延迟、PD 实例配比与 DistServe 双 SLO Goodput）及 `test_kv.py`（7 组单元测试），仅需 Python 3.9+ 标准库。

**主线位置**：[GPU-00｜索引｜从 0 开始 GPU 优化：路线、章节与练习](./README.md) 建立了时间账 $`T = T_{\text{compute}} + W_{\text{mem}} + W_{\text{host}} + W_{\text{comm}} + W_{\text{idle}}`$。[GPU-22｜LLM｜MoE 与专家并行：all-to-all 与负载均衡](./22-moe-ep.md) 收尾了训练篇。本篇拆解在线推理服务：Prefill 主要落在 $`T_{\text{compute}}`$，Decode 主要落在 $`W_{\text{mem}}`$，TP AllReduce 与跨实例 KV 传输记入 $`W_{\text{comm}}`$，排队、显存碎片与预填充打断全部记入 $`W_{\text{idle}}`$。下一篇 [GPU-24｜LLM｜综合：从选卡到上线](./24-capstone.md) 把全系列串成端到端训推规划流程。

## 导读 · 先给结论

- **推理天生劈成两截，受制于完全相反的硬件瓶颈**：Prefill（预填充）一次扫过整段提示词，受算力限制，决定 **TTFT**；Decode（解码）每步每请求只吐 1 个 token 却要读全量权重与 KV，受 HBM 带宽限制，决定 **TPOT**（第 1 章）。[[1]](https://arxiv.org/pdf/2311.18677)[[2]](https://arxiv.org/pdf/2401.09670)
- **KV cache 随上下文线性膨胀且请求间不可摊薄**：Llama 3 70B（GQA 8 头）每 token 占 327,680 字节，单条 16,384 token 请求就占 **5,368.7 MB**（第 2 章）。[[3]](https://arxiv.org/pdf/2407.21783)
- **显存容量直接锁死 Decode 最大并发**：70B 在 8 × H100（TP=8）上每卡剩 **59.70 GB** 给 KV，KV 同步切分后每卡仅占 1 个 KV 头，16K 上下文下最多并行 **88** 个请求（第 3 章）。[[4]](https://www.nvidia.com/en-us/data-center/h100/)
- **攒批只摊薄权重读取，摊不薄 KV 读取**：88 并发在 2K 上下文每步 HBM 下限仅 **7.47 ms**，拉长到 16K 上下文则涨到 **22.90 ms**，吞吐骤降至约三分之一（第 4 章）。[[4]](https://www.nvidia.com/en-us/data-center/h100/)
- **PagedAttention 夺回被碎片吞掉的并发**：连续预留模式下仅 20.4%–38.2% 的 KV 显存存有效 token，按块分页把浪费锁死在最后一块以内，同延迟吞吐提升 **2–4 倍**（第 5 章）。[[5]](https://arxiv.org/pdf/2309.06180)
- **分块预填充与 PD 分离消除两段互扰**：分块把长提示词拆进多个解码步消灭秒级停顿；PD 分离则让两段各选卡型与并行度，70B 4K 请求每卡传 KV 仅约 **3.36 ms**（预填充的 4.6%）（第 6、7 章）。[[6]](https://arxiv.org/pdf/2403.02310)[[2]](https://arxiv.org/pdf/2401.09670)
- **推理上线严禁只看离线吞吐，必须按双 SLO Goodput 验收**：分别给 TTFT 与 TPOT 设上限，以达标率下的每卡最大请求率为准（第 9 章）。[[2]](https://arxiv.org/pdf/2401.09670)

![推理服务：预填充等算力，解码等带宽，中间等显存和调度](assets/23-inference/fig-01.svg)

**与系列其他文档的分工**：[GPU-02｜硬件｜性能账本：Roofline、算术强度与三类瓶颈](./02-ledger.md) 建立了 Roofline 拐点框架；[GPU-08｜硬件｜注意力内核](./08-attention.md) 讲 PagedAttention 与 FlashDecoding 的底层算子实现；[GPU-10｜系统｜显存管理](./10-memory-mgmt.md) 与 [GPU-21｜LLM｜训练并行：TP、PP、DP、ZeRO 与 FP8](./21-train-parallel.md) 分别讲显存分配与张量并行；后续前沿专题见 [GPU-25｜LLM｜投机解码：αK 与 MTP / EAGLE 谱系](./25-speculative.md) 与 [GPU-26｜系统｜CXL：一致性互连与 KV offload 工程化](./26-cxl.md)。

## 第 1 章 · 推理分两段：预填充受算力限制，解码受带宽限制

用训练思维调推理最容易踩坑：看到 Decode 时 GPU SM 利用率只有个位数，便怀疑 GEMM 内核没写好，换了一圈算子却纹丝不动。原因在于自回归推理把单次请求硬生生劈成物理性质截然相反的两段[[1]](https://arxiv.org/pdf/2311.18677)：

- **预填充（Prefill）——计算密集，决定 TTFT（首 token 延迟）**：一次并行吃进整段提示词，算出第一个输出 token 并填满所有层的 KV cache[[2]](https://arxiv.org/pdf/2401.09670)。
- **解码（Decode）——访存密集，决定 TPOT（单输出 token 延迟）**：每步只为每个请求吐 1 个新 token，却必须把整套模型权重和全部历史 KV cache 完整从 HBM 搬进片上读一遍[[2]](https://arxiv.org/pdf/2401.09670)[[5]](https://arxiv.org/pdf/2309.06180)。

用 GPU-02 的 Roofline 尺子量一下就知道差距有多悬殊：H100 SXM 的稠密 BF16 峰值 989 TFLOPS（产品页 1,979 带星号为稀疏口径[[4]](https://www.nvidia.com/en-us/data-center/h100/)），HBM3 带宽 **3.35 TB/s**[[4]](https://www.nvidia.com/en-us/data-center/h100/)，硬件算术强度拐点高达：

$$I_{\text{ridge}} = \frac{989\text{ TFLOPS}}{3.35\text{ TB/s}} \approx 295.2\text{ FLOP/B}$$

当 Decode 批大小 $`B = 1`$ 时，每从 HBM 读入 1 个 BF16 权重（2 字节）只做 1 次乘加（2 FLOPs），算术强度仅约 **1 FLOP/B**——离 295 的拐点差着整整两个数量级，Tensor Core 99% 的时间都在等 HBM 喂字节[[5]](https://arxiv.org/pdf/2309.06180)。相反，在 Prefill 阶段，一段 4,096 token 的提示词读入 1 次权重即可复用 4,096 次，算术强度飙破 4,000 FLOP/B，牢牢卡在算力天花板上。运行配套模拟器 [../23-inference/sim_pd.py](../23-inference/sim_pd.py) 核算 Llama 3 70B（70.6B 参数）在 8 × H100（TP=8）上单条 4,096 token 提示词的 Roofline 下限：

```bash
$ python3 sim_pd.py prefill_roofline --model llama-70b-bf16 --gpu h100-sxm --tp 8
Prefill Roofline（llama-70b-bf16, batch=1, seq_len=4096, TP=8, eff=100%）
权重 (per GPU)                        17.65 GB
KV 写入 (per GPU)                      0.17 GB
总 FLOP (2*N*B*S)                    578.4 TFLOP
算术强度                              4057.43 FLOP/B
有效 Roofline 拐点                      295.2 FLOP/B
算力下限 T_compute                      73.10 ms
带宽下限 T_mem                           5.32 ms
Roofline 预填充时间 max()                73.10 ms (56034 tok/s)
```

算力下限 `73.10 ms` 远超带宽下限 `5.32 ms`。一个请求的总延迟近似满足 $`T_{\text{e2e}} \approx \text{TTFT} + N_{\text{out}} \times \text{TPOT}`$；在时间账里，Prefill 是 $`T_{\text{compute}}`$，Decode 是 $`W_{\text{mem}}`$，TP 通信和跨实例传输是 $`W_{\text{comm}}`$，排队与停顿是 $`W_{\text{idle}}`$。

![预填充受算力限制，批大小为 1 的解码只有约 1 FLOP/B](assets/23-inference/fig-02.svg)

## 第 2 章 · KV cache 的账：每个 token 每层存一份 K 和 V

自回归生成每步都要对历史全部 token 做注意力计算。为避免反复重算，引擎把每一层历史 token 的 Key 和 Value 向量常驻在 HBM 里，这就是 **KV cache**。它按请求独立占有、随序列长度线性膨胀，直接统治推理的显存与带宽账本。

### 精确公式与三款模型实算

每个 token 在全模型中占据的 KV 字节数遵循唯一标准公式：

$$B_{\text{KV/tok}} = 2 \times L \times n_{\text{kv}} \times d_{\text{head}} \times b_{\text{elem}}$$

其中系数 `2` 代表 K 与 V 两份张量，$`L`$ 为层数，$`n_{\text{kv}}`$ 为每层 KV 头数，$`d_{\text{head}} = h / n_{\text{q}}`$ 为单头维度（**注意分母是查询头数 $`n_{\text{q}}`$，千万别误除以 KV 头数！**），$`b_{\text{elem}}`$ 为精度字节数（BF16/FP16 为 2）。

代入三个代表性模型对照（Llama 3 架构参数取自论文表 3[[3]](https://arxiv.org/pdf/2407.21783)，OPT-13B 取自 vLLM 论文[[5]](https://arxiv.org/pdf/2309.06180)）：

| 模型 | 关键维度（$`L, n_{\text{q}}, n_{\text{kv}}, d_{\text{head}}`$） | 每 token KV 字节 | 单条 16,384 token 请求 |
|---|---|---|---|
| **OPT-13B（FP16，MHA）** | 40 层，40/40 头，128 维（$`h=5120`$） | **819,200 B**（约 800 KiB） | 论文举 2K 请求可达 1.6 GB |
| **Llama 3 8B（BF16，GQA）** | 32 层，32/8 头，128 维（$`h=4096`$） | **131,072 B**（128 KiB） | **2,147.5 MB** |
| **Llama 3 70B（BF16，GQA）** | 80 层，64/8 头，128 维（$`h=8192`$） | **327,680 B**（320 KiB） | **5,368.7 MB** |

若 Llama 3 70B 没有使用 GQA、而是 64 个头全部独立存 K/V（标准 MHA），每 token KV 将膨胀 8 倍达到 `2,621,440 B`，单条 16K 请求的 KV 高达 **42,949.7 MB**——单张 80 GB 显卡连两条请求都塞不下！GQA 仅靠让 8 个查询头共享 1 组 K/V，便直接砍掉了 **87.5%** 的 KV 显存与解码带宽（可用 `sim_kv.py compare --model llama-70b-bf16 --seq-len 16384` 一键复核）。

![每个 token 的 KV：2 × 层数 × KV 头数 × 每头维度 × 字节](assets/23-inference/fig-03.svg)

## 第 3 章 · 显存容量决定并发上限

算清单条请求的 KV 体积后，立刻将它装进物理 GPU 的 HBM 里。Decode 阶段全靠攒大批摊薄权重读取，而批到底能攒多大，死死卡在**单卡剩余 KV 显存**这条硬天花板上。正如 vLLM 论文指出的，哪怕 13B 模型跑在 40 GB A100 上，权重就吃掉约 65% 显存、剩给动态状态的不到 30%，零浪费时也仅能塞进几十个并发请求[[5]](https://arxiv.org/pdf/2309.06180)。

### 别漏除 TP：Llama 3 70B 在 8 × H100 上最多 88 并发

一个高频算账错误是把张量并行（TP）误当成"只切权重、不切 KV"，直接用单卡剩余显存除以整模型的 5,368.7 MB，算出的并发凭空缩水 8 倍。实际上，TP 按注意力头切分时，**KV 头同步均匀分摊到各张卡上**（只要 $`\text{TP} \le n_{\text{kv}}`$；若 $`\text{TP} > n_{\text{kv}}`$，超出的卡则不得不重复存 KV 副本）。

对 Llama 3 70B（70.6B 参数，8 个 KV 头）跑在 8 × H100 SXM（每卡 80 GB HBM）上：每卡权重占 $`141.20 / 8 = 17.65\text{ GB}`$，预留 15% 激活工作区 `2.65 GB`，每卡可支配 KV 空间为 **59.70 GB**；每卡仅存 1 个 KV 头，每 token 占 `40,960 B`，16,384 token 请求每卡仅占 `671.1 MB`——因此最大理论并发精确为：

$$B_{\max} = \left\lfloor \frac{59.70\text{ GB}}{0.6711\text{ GB/req}} \right\rfloor = 88\text{ 请求}$$

直接用配套工具 [../23-inference/sim_kv.py](../23-inference/sim_kv.py) 验证各上下文长度下的精确并发容量：

```bash
$ python3 sim_kv.py capacity --model llama-70b-bf16 --gpu h100-sxm --tp 8 --batch 64
总 HBM                   80.00 GB
权重 (per GPU)            17.65 GB
激活值 (估 15%)              2.65 GB
可用 (KV缓存)               59.70 GB

   seq_len   KV/req/GPU(MB)       最大并发      每卡KV用量(GB)     batch可行?
--------------------------------------------------------------------
      2048             83.9        711           59.64           OK
      4096            167.8        355           59.56           OK
      8192            335.5        177           59.39           OK
     16384            671.1         88           59.06           OK
```

上下文从 2K 涨到 16K，单实例理论并发从 **711** 线性压缩至 **88**。还有两条实战细节必须提前算进显存预留：第一，只有当 $`\text{TP} \le n_{\text{kv}}`$ 时，KV cache 才能随 TP 等比例切分；如果给只有 8 个 KV 头的 Llama 3 70B 硬开 `TP=16`，每组 KV 头不得不在两张卡上各存一份重复副本，单卡 KV 容量不再继续缩小。第二，主流推理引擎（如 vLLM、SGLang）在启动时会预跑一次假前向测出最大激活峰值，再按 `gpu_memory_utilization`（常见取 `0.85–0.90`）扣留出用于 CUDA Graph 捕获和 PyTorch 内存分配器余量的缓冲带，把剩余的全部 HBM 一次性划成固定大小的 KV Block 池。而且这个 88 依然建立在"零碎片浪费"的理想前提下——第 5 章会看到，如果没有 PagedAttention，传统连续预留连这一半的并发都摸不到[[5]](https://arxiv.org/pdf/2309.06180)。

![Llama 3 70B、8 张 H100：每卡 59.70 GB 给 KV，16384 token 最多 88 个并发](assets/23-inference/fig-04.svg)

## 第 4 章 · 解码的时间账：每步把权重和 KV 各读一遍

明确并发上限后，再看 Decode 每一步的 HBM 带宽下限。正如 GQA 论文指出的，自回归解码的核心瓶颈就是每步从 HBM 加载权重与 K/V 缓存的显存带宽[[7]](https://arxiv.org/pdf/2305.13245)。忽略 TP AllReduce 与 kernel 启动开销，单步解码的理论物理下限极其简洁：

$$\text{TPOT}_{\text{HBM}} = \frac{W_{\text{per\_gpu}} + B \cdot S \cdot B_{\text{KV/tok/gpu}}}{\text{BW}_{\text{HBM}}}$$

其中 $`W_{\text{per\_gpu}}`$ 为单卡权重字节，$`B`$ 为当前并发批大小，$`S`$ 为平均上下文长度，$`\text{BW}_{\text{HBM}} = 3.35\text{ TB/s}`$[[4]](https://www.nvidia.com/en-us/data-center/h100/)。

### 攒批摊薄权重，永远摊不薄 KV

看清分子里两项的本质区别：权重 $`W_{\text{per\_gpu}}`$ 是**全批共享**的，批从 1 扩到 88 时读权重耗时几乎不变、每请求分摊降至 1/88；而 KV 项 $`B \cdot S \cdot B_{\text{KV/tok/gpu}}`$ 与批大小 $`B`$ **严格成正比**，因为每个请求只能读自己的历史上下文！

- **短上下文（2,048 token）**：`B=1` 单读权重下限约 `5.27 ms`；扩到 `B=88` 时每卡 KV 仅 `7.38 GB`（小于权重 `17.65 GB`），合计搬运 `25.03 GB`，每步仅需 **7.47 ms**，整实例吞吐飙升至约 **11,780 tok/s**。
- **长上下文（16,384 token）**：KV 体积反客为主碾压权重。运行 `sim_kv.py scaling`（内置 HBM 容量 OOM 拦截）扫描 16K 下的 TPOT 与吞吐曲线：

```bash
$ python3 sim_kv.py scaling --gpu h100-sxm --tp 8
Decode 阶段 HBM 下限延迟与容量检查 (seq_len=16384, TP=8, H100 SXM)
   batch     HBM下限(ms)     吞吐(tok/s)     每卡KV(GB)      KV占可用%           容量
--------------------------------------------------------------------------
       1          5.47         182.8         0.67        1.1%           OK
       4          6.07         659.0         2.68        4.5%           OK
      16          8.47        1888.2        10.74       18.0%           OK
      64         18.09        3538.0        42.95       71.9%           OK
      88         22.90        3843.3        59.06       98.9%           OK
     256           OOM           OOM       171.80      287.8%  OOM(max=88)
```

在 16K 上下文下，批从 `64` 拉到满容量的 `88`，每卡 KV 占满 98.9% 的可用空间，吞吐仅微涨 8.6%（`3538 → 3843 tok/s`），单步延迟却跳增 26.6%（`18.09 → 22.90 ms`）；再往上强塞到 `256` 直接爆显存（`171.80 GB > 59.70 GB`）。从 Roofline 算术强度也能把这一现象看得一清二楚：Decode 里的**线性层**（QKV/O/FFN 投影）算术强度随批大小 $`B`$ 线性增长（$`I_{\text{linear}} \approx B`$），攒到两三百批就能跨过 295 FLOP/B 的算力拐点；而**注意力层**每个请求独享自己的历史 KV，在 GQA（8 个查询头共享 1 组 K/V）下其算术强度永远钉死在个位数，与批大小 $`B`$ 毫无关系！因此上下文越长、注意力读取占比越高，攒批的边际收益就越迅速枯竭。实战中除了按上下文长度与 TPOT SLO 分档限流之外，当实测 TPOT 显著高于 HBM 下限时，还要排查 TP AllReduce 延迟以及小步长下 CPU 侧 Python 调度与 kernel 启动缝隙——开启 **CUDA Graph** 捕获固定批大小档位，往往是把 5–10 ms 级 Decode 贴近 HBM 物理下限的必选项（详见 GPU-15）。

![攒批摊薄权重，摊不薄 KV：长上下文时每步时间跟着批大小涨](assets/23-inference/fig-05.svg)

## 第 5 章 · PagedAttention：按块分配，把浪费压到一个块以内

前面算出的 `88` 并发建立在显存 100% 无损利用的理想假设上。但在早期的推理引擎里，由于事前根本不知道每个请求最终会输出 50 个字还是 4,000 个字，只能硬着头皮按 `max_seq_len` 预先圈出一整段物理连续的显存块。

### 从 20%–38% 利用率到近零浪费

vLLM 论文对既有系统的显存实测揭开了惊人的真相：在连续预留机制下，仅有 **20.4% 到 38.2%** 的 KV cache 显存真正存着有效 token，其余超过六成的宝贵 HBM 全被"提前占坑的未来槽位"与"外部对齐碎片"白白吞噬[[5]](https://arxiv.org/pdf/2309.06180)！按此折算，原本装得下 88 个 16K 并发的 8 × H100，实际连 18–34 个请求都塞不进去，并发被腰斩，权重摊薄彻底落空。

**PagedAttention** 精准照搬了操作系统的虚拟内存分页思想[[5]](https://arxiv.org/pdf/2309.06180)：

1. **逻辑连续、物理离散**：将每个请求的 KV cache 切成固定大小（如每块 16 个 token）的 KV Block，由块管理器维护一张逻辑块到物理块的**块表（Block Table）**；
2. **按需动态追加**：请求每吐满一个块才申请下一个物理块，彻底消灭预留浪费与外部碎片，**每个请求的显存浪费严格封顶在最后一个未填满的块以内**（平均仅半块，占比不到 4%）[[5]](https://arxiv.org/pdf/2309.06180)；
3. **块级共享与写时复制（Copy-on-Write）**：并行采样、Beam Search 或共享系统提示词的多个序列直接把块表指向同一组物理块，仅当某序列修改末块时才触发块级复制[[5]](https://arxiv.org/pdf/2309.06180)。

凭借近零显存浪费带来的并发倍增，vLLM 在相同延迟约束下将系统吞吐比 FasterTransformer 与 Orca 拉高了 **2–4 倍**，且模型越大、序列越长、采样越复杂优势越突出[[5]](https://arxiv.org/pdf/2309.06180)。同时，动态增长带来了一个新问题：当并发涌入导致全局物理 KV 块耗尽时怎么办？vLLM 设计了两种**显存抢占**（Preemption）策略[[5]](https://arxiv.org/pdf/2309.06180)——一是**换出（Swapping）**，把被选中的低优请求全部物理块经 PCIe 拷到宿主机 CPU 内存暂存，等其他请求释放显存再拷回；二是**重算（Recomputation）**，干脆直接丢弃该请求的 KV 块，等有空位时把已生成 token 拼回提示词做一次快速 Prefill。实践表明，块大小设为 16 token 左右时，较小序列走重算往往比经 PCIe 换出换入更快，而块大小本身则是底层向量化并行度与末块浪费的折中（分页注意力内核实现见 GPU-08）。

![PagedAttention：按块分配，浪费只在最后一个没填满的块](assets/23-inference/fig-06.svg)

## 第 6 章 · 连续批处理与分块预填充：让解码不被打断

用分页腾出了显存空间，接下来靠调度器把它吃干抹净。如果沿用传统的**请求级静态批处理**，一批里 10 个请求只要有 1 个在写千字长文，其余 9 个早早写完的短请求只能占着坑原地陪等，新来的请求也进不来，造成巨大的 $`W_{\text{idle}}`$。

### 迭代级连续批处理（Orca）

**Orca** 提出了**迭代级调度（Iteration-Level Scheduling / Continuous Batching）**：不再等整批结束，而是每完成一步解码就立刻重排下一批的成员——吐出 EOS 的请求当场退出释放 KV 块，队列里的新请求下一毫秒立刻补位进来[[8]](https://www.usenix.org/system/files/osdi22-yu.pdf)。同时用**选择性批处理**化解变长对齐难题：线性投影照常拼成大矩阵乘吃满 Tensor Core，注意力则按请求长度独立计算。在 GPT-3 175B 评测中，Orca 在同延迟下取得了 FasterTransformer **36.9 倍**的吞吐[[8]](https://www.usenix.org/system/files/osdi22-yu.pdf)。

### 分块预填充（Sarathi-Serve）：消灭秒级卡顿

但连续批处理引入了一个棘手的新副作用——**Prefill 抢占导致的 Decode 停顿（Generation Stall）**。回看第 1 章的算账：Llama 3 70B 处理一条 4,096 token 的新提示词，光算力下限就要 `73.1 ms`（实测往往数百毫秒），而正常 Decode 一步才 `10–20 ms`。当新请求插队进来做整段 Prefill 时，正在流畅吐字的几十个 Decode 请求全部被硬生生按住暂停；Sarathi-Serve 在早期 vLLM 上甚至实测到了长达**数秒**的生成卡顿[[6]](https://arxiv.org/pdf/2403.02310)！看 TPOT 均值根本察觉不到，但用户的直观感受就是"输出隔两秒卡一下"——因此线上必须盯紧 **TPOT 的 P99 尾部**。

**Sarathi-Serve** 用**分块预填充（Chunked Prefill）** 巧妙破局[[6]](https://arxiv.org/pdf/2403.02310)：给每一步设定统一的 token 预算（论文中 LLaMA2-70B 在 4×A100 上取 `512` tokens），调度器在每一步优先把当前所有活跃 Decode 请求装进预算（每个请求仅占 1 个 token 槽位），再将剩余预算切给排队中的 Prefill 请求，把长提示词拆成若干小块分多步消化，**让 Prefill 搭便车（Piggybacking）与 Decode 合成混合批**。妙处在于 Decode 本身受带宽受限、Tensor Core 算力大片闲置，塞进几百个 Prefill token 恰好顺手白嫖这部分闲置算力，几乎不抬高单步延迟，同时彻底消除了整段预填充造成的停顿！相对 vLLM，Sarathi-Serve 在单卡 A100 上将 Mistral-7B 服务容量推高 **2.6 倍**，在双卡 A100 上将 Yi-34B 推高至多 **3.7 倍**[[6]](https://arxiv.org/pdf/2403.02310)。每步预算大小需要在 TTFT 与 TPOT P99 之间折中：预算设太大，单步解码波动变宽；预算设太小（例如只剩几十个 token），一段 4K 提示词被剁成几十块，反而要在计算后续块时反复从 HBM 重读前面已算好的 KV 块、增加额外带宽税并拖慢 TTFT。

![整段预填充让解码停一下，分块预填充把它摊到多步](assets/23-inference/fig-07.svg)

## 第 7 章 · 预填充与解码分离：用一次 KV 传输换掉两段互相干扰

分块预填充缓解了共置混跑的停顿，却改变不了一个根本结构束缚：**Prefill 与 Decode 绑在完全相同的卡型和相同的 TP 并行度上**。Prefill 渴求极致算力与高 TP 压低 TTFT，Decode 渴求海量 HBM 带宽与大批吞吐——硬把两者关在同一个实例里，无论怎么调参数都在互相掣肘。

### PD 分离的架构收益与成本算盘

**DistServe** 与 **Splitwise** 系统性地推动了 **Prefill-Decode 分离（Disaggregation）** 架构：将集群拆成专职 Prefill 池与专职 Decode 池，前者算完提示词立刻把 KV cache 经高速网络送给后者，随后各自独立按需配置卡型与并行度[[1]](https://arxiv.org/pdf/2311.18677)[[2]](https://arxiv.org/pdf/2401.09670)：

- **DistServe**：彻底拔除 PD 互扰并解耦并行度，在 90%+ 请求满足双 SLO 的严苛约束下，每卡 Goodput 较当时最佳共置系统提升 **7.4 倍**（或同等流量下将 SLO 收紧 **12.6 倍**）[[2]](https://arxiv.org/pdf/2401.09670)。
- **Splitwise**：进一步利用异构卡型降本——Decode 吃不满最新旗舰卡的算力，可下放到性价比更高的老一代或大显存带宽机型，使集群吞吐最高提升 **1.4 倍**且成本低 **20%**（同成本同功耗下吞吐提升 **2.35 倍**）[[1]](https://arxiv.org/pdf/2311.18677)。
- **Mooncake**：围绕分布式 KV cache 池构建大规模分离集群，在部分模拟场景吞吐提升最高 **525%**，在真实线上负载下多承接 **75%** 的请求[[9]](https://arxiv.org/pdf/2407.00079)。

![预填充与解码分离：一次 KV 传输，换掉两段持续的干扰](assets/23-inference/fig-08.svg)

### KV 跨机传输到底贵不贵？

PD 分离划不划算，核心算一笔账：**单次 KV 传输耗时相对 Prefill 本身占多大比例？**（注意 KV 只在预填充结束时传输**一次**，可按层流水边算边传，与后续 Decode 的每步 TPOT 毫无关系。）DistServe 实测即便是 175B 的 OPT 模型，KV 传输也仅占端到端延迟不到 **0.1%**，95% 以上请求传输耗时低于 **30 ms**[[2]](https://arxiv.org/pdf/2401.09670)。

用配套模拟器 `sim_pd.py kv_transfer` 直接算清 Llama 3 70B（4,096 token 请求、TP=8）的传输时间：

```bash
$ python3 sim_pd.py kv_transfer --model llama-70b-bf16 --seq-len 4096 --tp 8
KV / 请求 (整模型)                         1342.18 MB
KV / 请求 (per GPU)                      167.77 MB
预填充峰值时间 (B=1)                           73.10 ms
RDMA 单次传输 (50 GB/s)                      3.36 ms (4.6% of prefill)
NVLink 单次传输 (450 GB/s)                   0.37 ms (0.5% of prefill)
稳态带宽需求 (@ 10.0 req/s)                    1.68 GB/s per GPU
```

每卡只需发送 `167.77 MB`：经 400 Gb/s ConnectX-7 RDMA 网卡（50 GB/s[[10]](https://www.nvidia.com/content/dam/en-zz/Solutions/networking/ethernet-adapters/connectx-7-datasheet-Final.pdf)）仅需 **3.36 ms**（不到 73.1 ms 预填充峰值的 **4.6%**），机内 NVLink（450 GB/s[[4]](https://www.nvidia.com/en-us/data-center/h100/)）更是只有 **0.37 ms**。更进一步，工程实现上甚至不必等 80 层全部算完才发包，而是采用**逐层流水线传输（Layer-wise KV Transfer）**——第 $`l`$ 层刚算出 K/V 就立刻挂上 RDMA 异步发送队列，同时 GPU 继续往下算第 $`l+1`$ 层，整段传输延迟几乎完全藏进 Prefill 的计算外壳里。

但切忌陷入"分离一定比共置强"的教条：PD 分离成败的关键在**两池卡数配比（P:D Ratio）与流量输入/输出长度比的匹配**。RAG 与文档摘要这类"长输入、短输出"业务极度吃 Prefill 算力，需要把大部分卡配给 P 池；而深度思考模型（长思维链 CoT）与代码生成这类"短输入、超长输出"业务极度吃 Decode 显存与带宽，需要把大部分卡配给 D 池。如果线上流量稀薄、提示词普遍很短，或者两类实例配比僵化导致一边排队一边空转，分离反而多付了传输延迟与运维复杂度。是否上 PD 分离，先看共置下 TPOT 尾部是否被长提示词拖垮、两段最优并行度是否背离，再做决定。

## 第 8 章 · 压缩与复用：每个 token 的 KV 更小，算过的前缀不再重算

前几章都在既定的 KV 大小上腾挪，最釜底抽薪的办法是直接缩小 KV 本身，并避免对公共提示词做重复劳动——KV 每缩小一半，第 3 章的并发上限就翻一倍、第 4 章长上下文的 TPOT 下限也近乎腰斩。

### 模型结构压缩与低比特 KV

- **GQA（Grouped-Query Attention）**：折中 MHA 与 MQA，让多个查询头共用 1 组 K/V，在质量几乎追平 MHA 的前提下拿到逼近 MQA 的推理速度[[7]](https://arxiv.org/pdf/2305.13245)。Llama 3 70B 借 8 个 KV 头直接将 KV 压小 **8 倍**[[3]](https://arxiv.org/pdf/2407.21783)。
- **MLA（Multi-Head Latent Attention）**：DeepSeek-V2 干脆不再缓存高维 K/V，而是只缓存一个极低维的联合潜在压缩向量、计算注意力时再动态投影还原（并经矩阵吸收融合），相比 DeepSeek 67B 将 KV cache 狠砍 **93.3%**，最大生成吞吐拉高到 **5.76 倍**[[11]](https://arxiv.org/pdf/2405.04434)。
- **FP8 / INT4 KV 量化**：在不改模型架构的前提下，在线将 KV 以 8 位或 4 位存进 HBM，按比例压缩显存和带宽，上线前须在长上下文检索类评测集上校验精度损耗。

![压缩与复用：每个 token 的 KV 更小，共享前缀只算一次](assets/23-inference/fig-09.svg)

### 前缀缓存与分层 KV 池

真实线上对话与 Agent 工作流里，成千上万个请求都顶着长达数千 token 的同一段系统提示词、工具定义或共享文档[[12]](https://arxiv.org/pdf/2312.07104)。**SGLang** 提出的 **RadixAttention** 用基数树（Radix Tree）自动管理全集群历史 KV 块，新请求一到达即匹配最长公共前缀直接复用，彻底免除重复 Prefill 计算，论文报告吞吐最高提升 **6.4 倍**[[12]](https://arxiv.org/pdf/2312.07104)。当海量冷热 KV 超出 HBM 容量时，**Mooncake** 进一步盘活集群闲置的主机 CPU 内存与高速 NVMe SSD 组成**多级分布式 KV 缓存池**[[9]](https://arxiv.org/pdf/2407.00079)（只要从下层读回 KV 的耗时显著低于重算 Prefill 的时间就稳赚不赔）。

线上开启前缀缓存有两条必踩的工程细节：第一，**千万别把每次请求都会变的动态字段（当前时间戳、随机 Request ID、用户名）放在 Prompt 最开头**！哪怕开头改了一个 token，整棵前缀树从根节点起就全盘失配，命中率直接归零、白占显存——所有静态系统指令和共享文档必须严格前置，动态变量一律后置。第二，在多副本集群里必须配合**前缀感知路由（Prefix-Aware Routing）**，尽量把共享同一段长系统提示词或同一会话历史的多轮请求稳定路由到持有该热 KV 的同一台实例；否则随机轮询一打散，每台实例都得各自从头重算一遍 Prefill，缓存命中率按副本数线性雪崩，淘汰策略（如基数树叶子节点 LRU）也来不及留住真正的热点前缀。

## 第 9 章 · 用 Goodput 记账：满足 SLO 的请求才算数

离线压测跑出每秒上万 token 的吞吐冠军，上线后却收到大片用户投诉"首字等半天、吐字一卡一卡"——这是推理选型最经典的翻车现场。原因在于离线基准把所有请求一次性灌进引擎、只数总 token，完全无视单请求的延迟体验。

### DistServe 双 SLO Goodput 标准

DistServe 给出了在线推理唯一站得住脚的验收尺子——**Goodput**[[2]](https://arxiv.org/pdf/2401.09670)：

1. 分别为 **TTFT**（首字延迟）与 **TPOT**（字间延迟）设定独立的 SLO 上限；
2. 单个请求必须**同时满足两项上限**才算达标；
3. 按真实线上的到达率与长度分布施压，在**达标请求比例 ≥ 目标值（如 90% 或 99%）** 的前提下，系统能扛住的最大请求率除以总卡数，即为每卡 Goodput。

用第 4 章的实算立刻就能体会 Goodput 与吞吐的天壤之别：Llama 3 70B 在 8 × H100 上跑 88 个 16K 并发，吞吐高达 `3,843 tok/s`，可单步 TPOT 下限已经顶到 `22.90 ms`；如果业务给 TPOT 划的红线是 `20 ms`，那么这组吞吐冠军配置的 **Goodput 直接归零**！

把所有推理延迟严丝合缝地装回本系列的时间账，调优顺序自然浮出水面：

- **$`T_{\text{compute}}`$ 偏高（TTFT 慢）**：查 Prefill 算力利用率、前缀缓存命中率、TP 度是否足够或是否需增加 P 实例；
- **$`W_{\text{mem}}`$ 偏高（TPOT 慢）**：查每步读了多少权重与 KV 字节，短上下文攒大批，长上下文压 KV 精度/控并发或换大带宽卡型；
- **$`W_{\text{comm}}`$ 偏高**：查 TP AllReduce 与 PD 间 KV 传输是否走满 NVLink/RDMA 并按层流水重叠；
- **$`W_{\text{idle}}`$ 偏高（排队与尾部抖动）**：查是否启用了 PagedAttention、连续批处理、分块预填充或 PD 分离。

每一次改动都必须回到真实分布压测的 **Goodput** 上验收，而不是盯着离线总吞吐自嗨。

![推理的时间账：先找离下限最远的一项，再用 goodput 复测](assets/23-inference/fig-10.svg)

## 第 10 章 · 上线前核对清单与自测

前九章按两阶段物理瓶颈、三本容量/带宽账、四大系统优化与 Goodput 验收闭环走完了推理全栈。上线前逐条对账，再用配套模拟器把所有数字亲手跑一遍。

### 核对清单

| 检查项 | 查验手段 | 放行标志 |
|---|---|---|
| KV 字节精确对账 | $`2 L n_{\text{kv}} d_{\text{head}} b_{\text{elem}}`$ 核对框架启动日志（第 2 章） | 框架分配的 KV 块总容量与公式严密吻合 |
| TP 切分后的并发上限 | `（HBM − 单卡权重 − 激活）÷ 单请求单卡 KV`（第 3 章） | 引擎最大并发配额绝不越过 HBM 物理容量 |
| Decode TPOT 紧贴下限 | `（单卡权重 + 批内单卡 KV）÷ HBM 带宽` 对照 `nsys`（第 4 章） | 实测 TPOT 贴近物理下限，启动开销经 CUDA Graph 压平 |
| PagedAttention 零碎片 | 监控 KV 物理块中有效 token 占比（第 5 章） | 浪费锁死在末块以内，并发逼近理论上限 |
| 连续批处理生效 | 核查请求结束后是否立刻释放槽位（第 6 章） | 无短请求陪长请求空等 |
| 预填充不打断解码 | 盯紧 TPOT P99 尾部与新请求到达相关性（第 6 章） | 分块预填充生效，TPOT P99 无秒级尖峰 |
| PD 分离有定量依据 | 测单次 KV 传输耗时与 Prefill 耗时之比及实例配比（第 7 章） | 传输耗时远小于 Prefill，两池负载均衡无单边空转 |
| KV 压缩与前缀复用有效 | 测 KV 量化评测集指标 + 前缀树命中率（第 8 章） | 静态提示词前置，命中率带动 TTFT 显著下降 |
| 以双 SLO Goodput 定案 | 按线上真实到达率与长度分布压测（第 9 章） | TTFT 与 TPOT 双达标率满足 SLA 且每卡 Goodput 最优 |

### 代码练习

进入 [../23-inference/](../23-inference/)，所有模拟器与 7 组单元测试只需 Python 3.9+ 标准库即可直接运行：

```bash
cd 23-inference
# 1. 运行全部 7 组单元测试（校验 OPT-13B FP16、MHA/GQA 8x、TP=8 88 并发、OOM 拦截、Prefill Roofline 与双 SLO Goodput）
python3 test_kv.py

# 2. 核算 Llama 3 70B 在 8×H100 上的 KV 容量、GQA 压缩比与带 OOM 拦截的 Decode 曲线
python3 sim_kv.py capacity --model llama-70b-bf16 --gpu h100-sxm --tp 8 --batch 64
python3 sim_kv.py compare --model llama-70b-bf16 --seq-len 16384
python3 sim_kv.py scaling --gpu h100-sxm --tp 8

# 3. 验证 Decode 多模型对比与 Prefill Roofline / KV 传输 / PD 配比 / DistServe Goodput
python3 sim_decode.py latency --model llama-70b-bf16 --gpu h100-sxm --tp 8
python3 sim_pd.py prefill_roofline --model llama-70b-bf16 --gpu h100-sxm --tp 8
python3 sim_pd.py kv_transfer --model llama-70b-bf16 --seq-len 4096 --tp 8
python3 sim_pd.py pd_split --model llama-70b-bf16 --total-gpus 32 --tp 8
python3 sim_pd.py goodput --model llama-70b-bf16 --gpu h100-sxm --tp 8
```

建议动手做三个拓展验证：

1. **模拟 KV 量化释放长上下文并发**：在 `sim_kv.py compare` 中对比 `FP16`、`FP8/INT8` 与 `INT4` 下 16K 上下文的 KV 占用，再换算回 8 × H100 单卡 `59.70 GB` 可用显存，验证把 KV 压到 FP8 后最大并发如何从 88 翻倍至 177、且 88 并发下的 TPOT 下限下降了多少毫秒。
2. **探索 PD 配比随输入/输出长度比的漂移**：运行 `sim_pd.py pd_split --model llama-70b-bf16 --total-gpus 32 --tp 8`（查看 `--help` 调输入提示词长度与输出生成长度），对比"长输入短输出（RAG/摘要）"与"短输入长输出（深度推理/写代码）"两类业务对 Prefill 卡与 Decode 卡配比的截然不同需求。
3. **验证双 SLO Goodput 截断效应**：运行 `sim_pd.py goodput` 调整 TTFT 与 TPOT 的 SLO 红线，观察当 TPOT 收紧到 `20 ms` 以下时，长上下文高并发批如何立刻失去达标资格。

### 自测题

1. Prefill 与 Decode 分别卡在什么硬件瓶颈上？各自对应哪个用户体验延迟指标？
2. 写出每 token KV cache 字节数公式；Llama 3 70B（8 个 KV 头）每 token 占多少字节？若退回 64 头标准 MHA 会放大几倍？
3. Llama 3 70B 在 8 × H100 SXM（TP=8）上，16,384 token 请求最多支持多少并发？为什么算并发时必须把模型总 KV 除以 TP？
4. 为什么攒批能摊薄权重读取却摊不薄 KV 读取？16K 上下文下为何一味拉大批大小既易 OOM 又会拉爆 TPOT？
5. PagedAttention 如何把 KV 显存浪费压到一个块以内？为什么块大小不能设得无限大或无限小？
6. 分块预填充与 PD 分离各自解决什么问题？评估 PD 分离是否划算时，单次 KV 传输时间应该和谁比较？

### 下一步

从硬件微架构、访存与 Tensor Core、互联与 NCCL、K8s 调度与可靠性，一路走到训练并行、MoE 与推理系统——全系列所有单点乐高都已拼齐。下一篇 [GPU-24｜LLM｜综合：从选卡到上线](./24-capstone.md) 把全部二十三篇串成一套完整的端到端工程剧本：给一份真实业务目标，怎样选卡、算工期、校公开基准、定推理卡数与单价，并一路安全推上线。

## 参考文献

按正文首次引用顺序编号，资料截至 2026 年 11 月中。

[1] Patel et al. Splitwise: Efficient Generative LLM Inference Using Phase Splitting. ISCA 2024 [arxiv.org/pdf/2311.18677](https://arxiv.org/pdf/2311.18677)

[2] Zhong et al. DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving. OSDI 2024 [arxiv.org/pdf/2401.09670](https://arxiv.org/pdf/2401.09670)

[3] Llama Team, AI @ Meta. The Llama 3 Herd of Models. arXiv 2407.21783 [arxiv.org/pdf/2407.21783](https://arxiv.org/pdf/2407.21783)

[4] NVIDIA H100 Tensor Core GPU 产品页 [www.nvidia.com/en-us/data-center/h100/](https://www.nvidia.com/en-us/data-center/h100/)

[5] Kwon et al. Efficient Memory Management for Large Language Model Serving with PagedAttention. SOSP 2023 [arxiv.org/pdf/2309.06180](https://arxiv.org/pdf/2309.06180)

[6] Agrawal et al. Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve. OSDI 2024 [arxiv.org/pdf/2403.02310](https://arxiv.org/pdf/2403.02310)

[7] Ainslie et al. GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints. EMNLP 2023 [arxiv.org/pdf/2305.13245](https://arxiv.org/pdf/2305.13245)

[8] Yu et al. Orca: A Distributed Serving System for Transformer-Based Generative Models. OSDI 2022 [www.usenix.org/system/files/osdi22-yu.pdf](https://www.usenix.org/system/files/osdi22-yu.pdf)

[9] Qin et al. Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving. arXiv 2407.00079 [arxiv.org/pdf/2407.00079](https://arxiv.org/pdf/2407.00079)

[10] NVIDIA. ConnectX-7 Datasheet [www.nvidia.com/content/dam/en-zz/Solutions/networking/ethernet-adapters/connectx-7-datasheet-Final.pdf](https://www.nvidia.com/content/dam/en-zz/Solutions/networking/ethernet-adapters/connectx-7-datasheet-Final.pdf)

[11] DeepSeek-AI. DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model. arXiv 2405.04434 [arxiv.org/pdf/2405.04434](https://arxiv.org/pdf/2405.04434)

[12] Zheng et al. SGLang: Efficient Execution of Structured Language Model Programs. NeurIPS 2024 [arxiv.org/pdf/2312.07104](https://arxiv.org/pdf/2312.07104)

---

[在 Colab 里跑本章 CPU 练习](https://colab.research.google.com/github/zyaochen/zero-to-gpu/blob/main/colab/23-inference.ipynb) · 上一章：[GPU-22｜LLM｜MoE 与专家并行：all-to-all 与负载均衡](./22-moe-ep.md) · [目录](./README.md) · 下一章：[GPU-24｜LLM｜综合：从选卡到上线](./24-capstone.md)
