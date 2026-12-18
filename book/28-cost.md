# GPU-28｜LLM｜推理成本经济学：\$ per token 与集群单卡经济

> 🎯 **这篇文档解决什么问题**：每百万 token 多少钱，是推理服务最常被问的数，也最常被算错。本篇把它拆成卡时价、每卡吞吐、利用率三个量，用 Llama 3 70B 的估算与配套 CPU 模拟器看批大小如何拉开 40 倍单价差，用 DeepSeek 公开的一天线上账本复算成本、收入和节点秒，再分开看输入和输出、缓存命中、峰谷调度与卡时价组成，最后换到调用方算三种典型应用的账单。

> 💡 **扩展 GPU-24**：GPU-24（[GPU-24｜LLM｜综合：从选卡到上线](./24-capstone.md)）从选卡到上线走完一遍，本篇把其中的成本一项展开成 \$ per token 和单卡经济账。

**使用方式**：第 1 章给核心公式，第 2 章算批大小敏感度。第 3、4 章复算 DeepSeek 的公开账本并做节点秒对账。第 5 到 8 章分别拆解输入输出、缓存命中、峰谷利用率和卡时价。第 9 章算三类应用账单并对照 LMSYS 复现，第 10 章给清单、模拟器练习和自测。

**代码**：配套目录 [`28-cost/`](../28-cost/) 包含 `sim_cost.py`（每百万 token 成本正反算、Llama-3-70B 批大小与利用率单价曲线、DeepSeek 24 小时公开账本与 226.9 节点秒对账、H100 电费占比与 Chat/RAG/Agent 账单）和 `test_gpu28.py`（纯 Python 3.9+ 标准库，CPU 直接运行），在线运行见 [Colab 入口](https://colab.research.google.com/github/zyaochen/zero-to-gpu/blob/main/colab/28-cost.ipynb)。

**🧭 主线位置**：GPU-00（[GPU-00｜索引｜从 0 开始 GPU 优化：路线、章节与练习](./README.md)）建立了时间账 $`T = T_{\text{compute}} + W_{\text{mem}} + W_{\text{host}} + W_{\text{comm}} + W_{\text{idle}}`$。GPU-23（[GPU-23｜LLM｜推理系统：KV cache、PagedAttention 与 PD 分离](./23-inference.md)）讲推理系统怎样压缩等待，GPU-24 第 8 章给出按每百万 token 算成本的方法。本篇把整本时间账完整换算成现金：每卡吞吐来自单步时间账，利用率是集群层面的 $`W_{\text{idle}}`$，卡时价是换算的汇率。GPU-27（[GPU-27｜硬件｜NVL72 与 Grace-Blackwell Superchip：打穿 TP=8](./27-nvl72.md)）讲了更大的 NVLink 域，下一章 GPU-29（[GPU-29｜LLM｜推理引擎实战：SGLang vs vLLM 选型](./29-engine-choice.md)）接着比较推理引擎。

## 导读 · 先给结论

- **成本只由三个量决定**。每百万 token 成本由卡时价、每卡吞吐和利用率共同决定；按每卡时 2 美元、每卡 1,850 tok/s 的解码有效吞吐，输出成本约 0.3003 美元/百万 token（第 1 章）。[[1]](https://raw.githubusercontent.com/deepseek-ai/open-infra-index/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md)
- **批大小能让单价差 40 倍**。Llama 3 70B 在 8×H100（上下文 4,096）上，批大小 1 约 23.639 美元/百万输出，批大小 64 降至 0.588 美元（第 2 章）。[[2]](https://arxiv.org/pdf/2407.21783)[[3]](https://arxiv.org/pdf/2309.06180)
- **DeepSeek 一天成本 87,072 美元**。按 R1 标价折算理论收入 562,027 美元、利润率 545%，原文明确指出因免费流量、V3 低价与夜间折扣，实际收入低得多（第 3 章）。[[1]](https://raw.githubusercontent.com/deepseek-ai/open-infra-index/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md)
- **吞吐和节点数精确对账**。把 608B 输入与 168B 输出按报告吞吐折算为节点秒，合 226.9 个节点，与报告的 226.75 高度一致，证明其吞吐为线上有效吞吐（第 4 章）。[[1]](https://raw.githubusercontent.com/deepseek-ai/open-infra-index/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md)
- **输出成本贵约 5 倍**。按有效吞吐折算每百万输入约 0.0603 美元、输出约 0.3003 美元（4.98 倍），而 R1 标价只差 3.98 倍（第 5 章）。[[1]](https://raw.githubusercontent.com/deepseek-ai/open-infra-index/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md)
- **一半以上输入命中缓存**。56.3% 命中硬盘 KV 缓存；缓存只匹配前缀，命中价比未命中低 3.93 倍到 30 倍（第 6 章）。[[4]](https://api-docs.deepseek.com/guides/kv_cache)[[5]](https://api-docs.deepseek.com/quick_start/pricing)
- **峰谷和卡时价决定剩下的账**。平均节点是峰值的 81.6%，靠夜里挪去训练避免多花 22.6%；GPU 电费只占 2 美元卡时价的 3.5%–7.0%（第 7、8 章）。[[1]](https://raw.githubusercontent.com/deepseek-ai/open-infra-index/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md)[[6]](https://www.nvidia.com/en-us/data-center/h100/)

![每百万 token 的成本，是时间账按卡时价换成的钱](assets/28-cost/fig-01.svg)

**📎 与系列其他文档的分工**：GPU-23（[GPU-23｜LLM｜推理系统：KV cache、PagedAttention 与 PD 分离](./23-inference.md)）讲 KV cache、PagedAttention 和预填充解码分离。GPU-24（[GPU-24｜LLM｜综合：从选卡到上线](./24-capstone.md)）讲从选卡到上线的整体方案。GPU-26（[GPU-26｜系统｜CXL：一致性互连与 KV offload 工程化](./26-cxl.md)）讲 KV 怎样停放在主机内存和 CXL 上。本篇聚焦推理单位经济：每百万 token 的成本怎样算、怎样核对、怎样压低。

## 第 1 章 · 成本公式：每百万 token 的价格由三个数决定

谈推理成本，最常见的单位是每百万 token 多少美元。拆开以后，它严格由三个量决定：单卡每小时价格 $`C_{\text{gpu-hr}}`$、单卡每秒有效产出 $`\text{TPS}_{\text{gpu}}`$ 以及集群时间利用率 $`U`$：

$$
\text{Cost}_{1\text{M}} = \frac{C_{\text{gpu-hr}}}{3600 \cdot \text{TPS}_{\text{gpu}} \cdot U} \times 10^{6}
$$

分子是一张卡一秒钟烧掉的钱，分母是一秒钟里实际产出的 token 数。拿 DeepSeek 公开推理系统说明里的数字代入：假设单张 H800 租用成本每小时 2 美元，一个 8 卡 H800 节点在解码阶段平均每秒输出约 14.8k 个 token[[1]](https://raw.githubusercontent.com/deepseek-ai/open-infra-index/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md)（单卡 1,850 tok/s）。因为这个 1,850 已经是折入了节点占用期空转的有效吞吐（第 4 章验证），取 $`U = 1`$ 代入即得每百万输出 token 成本约 **0.3003 美元**。

同一个公式也可以反过来用：给定市场 API 标价 $`\text{Price}_{1\text{M}}`$ 与目标毛利率 $`m`$，立即反推出达标所需的最低单卡吞吐：

$$
\text{TPS}_{\min} = \frac{C_{\text{gpu-hr}} \times 10^6}{3600 \cdot U \cdot \text{Price}_{1\text{M}} \cdot (1 - m)}
$$

拿一个具体数字来算：假设租用单卡 H100/H800 的卡时价是 2.00 美元、集群综合时间利用率 $`U = 0.80`$，外部竞品把输出标价压到了 2.19 美元/百万 token（DeepSeek-R1 标价[[1]](https://raw.githubusercontent.com/deepseek-ai/open-infra-index/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md)）。要做到**打平 GPU 成本（$`m = 0`$）**，单卡解码吞吐只需达到 317 tok/s；要守住 **50% 毛利（$`m = 0.5`$）**，单卡解码吞吐必须做到 634 tok/s 以上。第 9 章还会用 LMSYS 在 H100 集群上的第三方复现核对这个量级——他们折算出的每百万输出 token 成本约 **0.20 美元**（精确复算 0.199 美元）[[7]](https://lmsys.org/blog/2025-05-05-large-scale-ep/)。

### 三个旋钮各归谁管

- **卡时价 $`C_{\text{gpu-hr}}`$**：由采购折旧、云租约、机房与电力决定（第 8 章）。
- **每卡吞吐 $`\text{TPS}_{\text{gpu}}`$**：由单步时间账 $`T_{\text{compute}} + W_{\text{mem}} + W_{\text{host}} + W_{\text{comm}}`$ 和稳态批大小决定；vLLM 论文开篇即强调，高吞吐推理的关键是一次批处理足够多的请求[[3]](https://arxiv.org/pdf/2309.06180)（第 2 章）。
- **集群利用率 $`U`$**：对应集群层面的 $`W_{\text{idle}}`$——白天按峰值配卡、夜间空转的损失（第 7 章）。

不要直接拿别家的 API 标价当作自家集群的成本标尺：公开标价里混合了毛利、折扣策略与免费产品的分摊，各家的卡时价与吞吐口径又不相同。做预算前先把公式里这三个量各自定死口径，再拿市场价做外部对照。

![每百万 token 成本 = 卡时价 ÷ 3600 ÷（每卡吞吐 × 利用率）× 一百万](assets/28-cost/fig-02.svg)

## 第 2 章 · 批大小：同一台机器，单价能差 40 倍

同一台 8×H100 服务器跑同一个模型，每步处理 1 个请求还是 64 个请求，每卡吞吐能差几十倍，单价也跟着差几十倍。

### 解码一步读多少字节

Llama 3 70B（70.6B 参数，80 层，模型维度 8,192，64 个注意力头，8 个 KV 头，头维度 128）[[2]](https://arxiv.org/pdf/2407.21783) 按 TP8 切到 8 张 H100 SXM（每卡 HBM 带宽 3.35 TB/s[[6]](https://www.nvidia.com/en-us/data-center/h100/)）：BF16 下每卡权重约 17.65 GB，每卡每 token KV 为 40,960 字节。假设上下文长度固定为 $`S`$、仅计显存读取时间（下限模型），批大小 $`B`$ 下的单步耗时为：

$$
t_{\text{step}}(B) = \frac{W_{\text{gpu}} + B \cdot S \cdot \text{KV}_{\text{tok/gpu}}}{\text{BW}_{\text{HBM}}}
$$

### 批大小 1 到 128 的成本曲线

运行配套模拟器 `28-cost/sim_cost.py`（默认 8×H100、$`S = 4{,}096`$、每卡时 2.00 美元、$`U = 1.00`$），再对照把上下文拉长到 16,384、卡时价抬到 2.50 美元、利用率降到 0.80 的结果：

```bash
cd 28-cost
python3 sim_cost.py
python3 sim_cost.py --gpu-hr 2.5 --ctx 16384 --util 0.8
```

```text
# 默认口径 (ctx=4096, $2.00/hr, util=1.00):
=== 1. Llama-3-70B Batch-Size Cost Curve (8x H100, ctx=4096, $2.00/hr, util=1.00) ===
Batch KV/GPU(GB)  Fits  Step(ms)   tps/GPU   $/1M out
    1       0.17  True      5.32      23.5     23.639
    8       1.34  True      5.67     176.4      3.150
   32       5.37  True      6.87     582.1      0.954
   64      10.74  True      8.47     944.1      0.588
  128      21.47  True     11.68    1370.0      0.406
Utilization impact at B=64 : util=0.8 -> $0.736/1M, util=0.5 -> $1.177/1M

# 长上下文与现实利用率 (ctx=16384, $2.50/hr, util=0.80):
Batch KV/GPU(GB)  Fits  Step(ms)   tps/GPU   $/1M out
    1       0.67  True      5.47      22.9     37.979
    8       5.37  True      6.87     145.5      5.965
   32      21.47  True     11.68     342.5      2.535
   64      42.95  True     18.09     442.2      1.963
  128      85.90 False     30.91     517.6      1.677
```

![批大小从 1 到 64，单价降约 40 倍：权重每步只读一次](assets/28-cost/fig-03.svg)

数字背后的逻辑极其直白：在 4K 上下文下，批大小从 1 涨到 64，单步时间只从 5.32 ms 慢到 8.47 ms（1.59 倍），但每步产出涨了 64 倍，单价直接从 **23.639 美元** 砸到 **0.588 美元**，相差 **40.2 倍**！原因是每步 17.65 GB 的固定权重读取（$`W_{\text{mem}}`$）被批内所有请求平摊。vLLM 提出 PagedAttention 消除碎片、在同等延迟下将吞吐提高 2–4 倍[[3]](https://arxiv.org/pdf/2309.06180)，本质上就是把能开的稳态批推大，直接砍掉单价。

同时看第二段长上下文输出：当上下文拉长到 16,384 时，`B = 128` 仅 KV 单卡就冲到 85.90 GB 直接 OOM（`Fits=False`）；即便退到 `B = 64`，单步耗时也拉长到 18.09 ms，叠加 2.50 美元卡时价与 0.80 利用率，单价升至 **1.963 美元**。

### 单价与延迟（TPOT SLO）的帕累托边界

把 `Step(ms)`（即 TPOT 下限）和 `$/1M out` 并排读，就能看清推理经济学里最核心的权衡：

- **批从 1 到 32 是几乎免费的降本红利**：在 4K 上下文下，单步时间只从 5.32 ms 微增到 6.87 ms（用户端仍远高于每秒 140 token 的极速阅读体验），单价却暴跌 **24.8 倍**（23.639 → 0.954 美元）。这个区间里 KV 读取远小于 17.65 GB 权重读取，拉大并发几乎不牺牲延迟。
- **批从 32 到 128 进入「以延迟换单价」的斜坡**：KV 占单步读字节的比例快速抬升，单步耗时从 6.87 ms 拉长到 11.68 ms，单价再压低 2.35 倍（0.954 → 0.406 美元）。一旦业务给定了硬性的 TPOT 上限（例如要求单用户不慢于 20 ms/token，算上计算、通信与调度开销后，纯显存读取下限通常只能留 10–12 ms），最大合法批大小就被 SLO 锁死了。

因此绝不能拿单请求压测结果来报价，也不能脱离显存上限与 TPOT SLO 去空谈理论大 batch 单价；任何靠谱的推理报价单都必须同时写清「上下文分布、TPOT/TTFT SLO、稳态批大小和利用率」四个前提。

## 第 3 章 · DeepSeek 公开账本：一天成本 87,072 美元，理论毛利 545%

2025 年 2 月，DeepSeek 在开源周最后一篇说明里披露了一整天（UTC+8 的 2025 年 2 月 27 日 12:00 至 28 日 12:00）的 V3/R1 线上推理完整账本[[1]](https://raw.githubusercontent.com/deepseek-ai/open-infra-index/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md)，全部服务跑在 H800 上且精度与训练一致。这是目前口径最透明的一份工业级样本。

### 账本原文与逐项复算

- **节点与日成本**：24 小时内节点占用峰值 278 个、平均 226.75 个（每节点 8×H800，即平均 1,814 张卡、峰值 2,224 张卡）。按假设每卡时 2 美元复算：$`226.75 \times 8 \times 24 \times 2 = 87{,}072`$ 美元，与原文分毫不差。
- **流量与缓存命中**：总输入 608B token，其中 342B（56.3%）命中硬盘 KV 缓存[[1]](https://raw.githubusercontent.com/deepseek-ai/open-infra-index/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md)[[4]](https://api-docs.deepseek.com/guides/kv_cache)，未命中 266B；总输出 168B token（含网页、APP 和 API 全量请求）。
- **理论 R1 收入**：按 R1 标价（命中输入 0.14 美元/百万、未命中输入 0.55 美元/百万、输出 2.19 美元/百万）逐项复算：

| 账本科目 | 24 小时用量 | R1 标价（美元/百万） | 理论金额（美元） | 占理论收入比 |
|---|---|---|---|---|
| 命中硬盘 KV 缓存输入 | 342B token（56.3%） | 0.14 | 47,880 | 8.5% |
| 未命中缓存输入 | 266B token（43.7%） | 0.55 | 146,300 | 26.0% |
| 解码输出 | 168B token | 2.19 | 367,920 | 65.5% |
| **理论收入合计** | **776B token** | — | **562,100**（原文 562,027） | **100.0%** |
| **GPU 租用成本（平均 226.75 节点）** | **43,536 卡·小时** | **2.00 美元/卡时** | **87,072** | **利润率 545.6%** |

  表格里有两点极容易被忽略：一是 608B/342B 取整只造成 73 美元的微小尾差，整份账本高度自洽；二是虽然输出 token 只占全天总 token 量的 **21.6%**（168B / 776B），却贡献了 **65.5%** 的理论收入。

![DeepSeek 一天：成本 87,072 美元，按 R1 价格折算收入 562,027 美元](assets/28-cost/fig-04.svg)

### 545% 不是公司真实利润

原文坦诚列出了实际收入远低于理论值的原因：V3 定价明显低于 R1；网页与 APP 流量免费；夜间闲时自动打折[[1]](https://raw.githubusercontent.com/deepseek-ai/open-infra-index/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md)。此外，87,072 美元仅涵盖推理 GPU 租金，未计入模型研发、预训练沉没成本、主机存储、公网带宽以及跨地域冗余备份，且 DeepSeek 后续价格表已更新为 `deepseek-flash` 与 `deepseek-v4-pro`[[5]](https://api-docs.deepseek.com/quick_start/pricing)。

如果站在产品与财务负责人视角看这组数字，可以做一个直观的敏感度反推：假设全天流量中有一半来自免费网页和 APP、剩下付费 API 里又有一半走更便宜的模型或闲时五折价，综合实现单价就会从 R1 峰时标价跌去六到七成，毛利率立刻从账面 545% 收敛到传统云服务的常规区间。因此读这份账本的正确方式，是抽取其中经得起交叉检验的**工程吞吐、节点占用与缓存命中率**，而收入与毛利必须按自家产品的真实付费比例、免费获客成本和现行价格表重算。

## 第 4 章 · 节点秒对账：吞吐和节点数能互相印证

账本里同时给出了「token 总量 + 平均节点数」和「每节点平均吞吐」两组数字。如果它们出自同一套线上计量，用吞吐把 token 总量换算成节点秒，理应精确闭合。

### 节点秒闭合验算

DeepSeek 报告单节点 H800 在 prefill 阶段平均每秒处理 **73.7k** 输入 token（含命中缓存部分，命中段只需回载重叠前缀的 KV[[4]](https://api-docs.deepseek.com/guides/kv_cache)），在 decode 阶段平均每秒输出 **14.8k** token[[1]](https://raw.githubusercontent.com/deepseek-ai/open-infra-index/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md)。直接相除：

$$
\frac{608 \times 10^9}{73{,}700} + \frac{168 \times 10^9}{14{,}800} = 8.250 \times 10^6 + 1.135 \times 10^7 = 1.960 \times 10^7\;\text{节点秒}
$$

除以一天的 86,400 秒，折合平均 **226.9 个节点**——与原文报告的 **226.75 个节点** 在取整精度内完全重合！`sim_cost.py` 第二段自动完成全部账本与节点秒对账：

```text
=== 2. DeepSeek 24h Ledger & Node-Second Reconciliation ===
Daily cost (avg 226.75 nodes) : $87,072 (peak 278 nodes: $106,752, +22.6%)
Avg/Peak node ratio           : 81.6%, Cache hit ratio: 56.2%
Theoretical R1 revenue        : $562,100 (margin 545.6%, output share 65.5%)
Node-sec reconciliation       : prefill 8.250e+06 (42.1%) + decode 1.135e+07 (57.9%) -> 226.9 nodes
Unit cost ($2/hr)             : input $0.0603/1M, output $0.3003/1M (ratio 4.98x vs R1 price 3.98x)
LMSYS H100 repro (22.3k/node) : output $0.199/1M
H100 GPU power (700W)         : $0.10/kWh -> $0.07/hr (3.5%), $0.20/kWh -> $0.14/hr (7.0%)
```

这个闭合说明一件极其重要的事：73.7k 与 14.8k 是用全天 token 总量除以实际节点占用秒得到的**线上有效吞吐**，节点占用期间的攒批空隙、请求长短不齐、KV 回载等待与 PD 池配比微调产生的损耗已经全部折算在内，而非满批压测峰值。

这套「节点秒闭合验算」完全可以直接搬到你自己的推理集群做月度财务与性能审计：把过去 24 小时计费系统记录的输入/输出总 token 数，分别除以监控上报的 P 池与 D 池平均节点吞吐，加总后再除以 86,400，如果算出来的「理论节点数」明显小于运维账单上实际占用的「计费节点数」，中间的差额就是藏在集群里的隐性损耗——通常来自 P/D 池配比失衡（一方排队一方空转）、热点路由倾斜、冷启动拉模型权重、或者故障节点未及时摘除。反过来，用压测峰值去算成本往往会严重低估真实账单，线上核算必须盯紧节点秒口径。

### prefill 与 decode 的节点配比

按节点秒拆解，输入 token 是输出的 3.6 倍，但 prefill 只占 **42.1%** 的节点时间，decode 吃掉了 **57.9%**。DeepSeek 在架构上也按两段解耦部署：prefill 单元跨 4 节点配 32 个冗余路由专家，decode 单元跨 18 节点配 32 个冗余路由专家，并用双微批重叠隐藏跨机 EP 通信[[1]](https://raw.githubusercontent.com/deepseek-ai/open-infra-index/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md)；LMSYS 在 H100 上复现同样采用了 PD 分离加大规模专家并行[[7]](https://lmsys.org/blog/2025-05-05-large-scale-ep/)（通信账见 GPU-22，PD 配比见 GPU-23）。

![token 总量除以有效吞吐，折合 226.9 个节点，和报告的 226.75 对得上](assets/28-cost/fig-05.svg)

## 第 5 章 · 输入和输出分开算：输出贵约 5 倍，标价只差约 4 倍

把上章的有效吞吐除以每节点 8 张卡：prefill 单卡约 **9,212 tok/s**，decode 单卡约 **1,850 tok/s**。按每卡时 2 美元代入第 1 章公式：

- 每百万输入 token 综合成本约 **0.0603 美元**（因含 56.3% 命中缓存的输入，未命中输入的纯计算成本高于此值，原文未分拆两类输入吞吐）；
- 每百万输出 token 成本约 **0.3003 美元**。

输出单位成本是输入的 **4.98 倍**。对比 R1 标价（未命中输入 0.55 美元、输出 2.19 美元），标价只差 **3.98 倍**；拿标价除以成本，输入约 9.1 倍、输出约 7.3 倍——在这份口径下，输出相对成本其实定价更克制。LMSYS 在 96 张 H100 上针对 2,000 token 输入的复现呈现同样的不对称性：单节点输入 52.3k tok/s、输出 22.3k tok/s[[7]](https://lmsys.org/blog/2025-05-05-large-scale-ep/)。

### 物理根因：$`T_{\text{compute}}`$ 与 $`W_{\text{mem}}`$ 的分野

DeepSeek 报告每条请求平均输出速度 20–22 tok/s，每个输出 token 平均需要读取 **4,989 个 token 的 KV**[[1]](https://raw.githubusercontent.com/deepseek-ai/open-infra-index/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md)。解码每步只出一个 token，却要把权重与全部历史 KV 搬过一遍 HBM，主要付的是 $`W_{\text{mem}}`$；prefill 一次吞下整段提示词，算术强度高、跑在算力屋顶，主要付的是 $`T_{\text{compute}}`$。

![按有效吞吐，输出成本是输入的 4.98 倍；R1 标价只差 3.98 倍](assets/28-cost/fig-06.svg)

因此工程降本和商业定价都必须把输入与输出分开记账。设某类业务平均每请求的输入输出比为 $`R = I / O`$，输入与输出单位成本分别为 $`c_{\text{in}}`$ 和 $`c_{\text{out}}`$，则输入成本占该请求总成本的比例为：

$$
s_{\text{in}}(R) = \frac{R \cdot c_{\text{in}}}{R \cdot c_{\text{in}} + c_{\text{out}}} = \frac{R}{R + c_{\text{out}} / c_{\text{in}}}
$$

以本章的 4.98 倍成本比代入：当业务是短输入长推理（$`R = 0.5`$）时，输入只占总成本的 9.1%，降本的唯一主战场是 decode（大批量、投机解码 GPU-25、低精度权重与 KV 压缩）；当业务变成输入输出比 5:1 的常规摘要时，两段成本恰好打平（50.1% vs 49.9%）；一旦进入输入输出比高达 40:1 的 RAG 或 100:1 以上的长程 Agent，哪怕输入单价只有输出的五分之一，输入依然吃掉 89% 到 95% 的总成本！如果只用一个「综合每百万 token 成本」给所有业务平摊，长输入短输出的业务会被严重高估，长思维链输出的业务反而被严重低估。降输入成本的核心武器则是下一章的前缀缓存。

## 第 6 章 · 缓存命中：一半以上的输入不用再算

DeepSeek 一天 608B 输入中有 **56.3%** 命中了硬盘 KV 缓存[[1]](https://raw.githubusercontent.com/deepseek-ai/open-infra-index/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md)，省下超过一半的 prefill 算力。

### 前缀匹配机制与定价折扣

DeepSeek API 文档明确了硬盘 KV 缓存的三条规则：每个请求都会自动构建缓存；**只匹配输入的前缀部分**；按「尽力而为」方式保留，不用的缓存通常在几小时到几天后清理[[4]](https://api-docs.deepseek.com/guides/kv_cache)。

不同厂商的缓存折扣幅度都极其可观：

- **DeepSeek**：R1 命中 0.14 美元 vs 未命中 0.55 美元（便宜 **3.93 倍**）[[1]](https://raw.githubusercontent.com/deepseek-ai/open-infra-index/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md)；现行 `deepseek-v4-pro` 峰时价命中 0.044 美元 vs 未命中 1.32 美元，价差高达 **30 倍**[[5]](https://api-docs.deepseek.com/quick_start/pricing)。
- **Anthropic**：采用写/读分离计费——5 分钟 TTL 写入按基础输入价的 **1.25×**、1 小时 TTL 写入按 **2.0×**，读取在主流模型上仅 **0.1×**[[8]](https://docs.anthropic.com/en/docs/about-claude/pricing)。设前缀在有效期内除首次写入外再被命中 $`k`$ 次，则开启缓存相对裸跑的总成本比值为 $`(w + 0.10 k) / (1 + k)`$（其中 $`w \in \{1.25, 2.00\}`$）：5 分钟缓存只要复用一次即可回本（$`(1.25 + 0.10)/2 = 0.675`$，直接省 32.5%），1 小时缓存复用两次即省 26.7%（$`(2.00 + 0.20)/3 = 0.733`$），复用 10 次后综合输入成本更是压到裸跑的约两成。

![缓存只匹配前缀：固定内容放前面，命中价比未命中低 3.93 到 30 倍](assets/28-cost/fig-07.svg)

应用侧最常见且最可惜的失误，是在系统提示词的最开头插入动态时间戳、UUID 或请求 ID：因为前缀缓存逐 token 严格匹配，第 1 个 token 一变，后面几万个共享的工具定义和系统提示词全部失效、命中率归零。正确写法是把固定不变的系统提示词、工具声明与长文档放在最前面，把每轮变化的变量统一挪到末尾或用户消息里。除此之外，在多实例部署或 Agent 场景里，还要保证同一会话的连续请求落回持有缓存的同一节点，并且缓存过期时间（TTL）长于工具调用的典型停顿间隔——否则前缀虽然写得完全规范，仍会因为路由打散或中途过期而被迫反复整段重写（路由亲和与 TTL 成本回放详见 GPU-29 第 6 章与 GPU-31 第 3 章）。回到时间账，缓存命中把昂贵的 prefill $`T_{\text{compute}}`$ 换成了便宜得多的 KV 回载 $`W_{\text{host}}`$，服务方省卡、调用方省钱。

## 第 7 章 · 利用率与峰谷：白天满载，夜里把卡挪去训练

在第 1 章公式里，利用率 $`U`$ 与吞吐处于完全对称的分母位置：辛苦调 kernel 把吞吐翻倍，如果集群有一半时间空转，单价照样打回原形。

DeepSeek 一天的节点占用峰值 278 个、平均 226.75 个，均峰比高达 **81.6%**[[1]](https://raw.githubusercontent.com/deepseek-ai/open-infra-index/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md)。如果按峰值 278 节点全天固定不动，日成本会升到 **106,752 美元**（多花 **22.6%**）。他们稳住 81.6% 均峰比的关键在于**训推共池分时调度**：白天高峰全员跑推理，夜间低谷收缩推理节点、立刻切给研究与训练任务[[1]](https://raw.githubusercontent.com/deepseek-ai/open-infra-index/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md)。

另一条平抑峰谷的杠杆是**差异化定价**：DeepSeek 闲时价格为峰时的一半[[5]](https://api-docs.deepseek.com/quick_start/pricing)，Anthropic 异步批处理（Batch API）输入输出统打五折[[8]](https://docs.anthropic.com/en/docs/about-claude/pricing)。两者在财务上其实打的是同一本账：夜间或低谷期 GPU 的固定折旧已经在按秒发生，闲着不动边际收益是零、边际成本主要是不到 0.14 美元/小时的电费；只要闲时定价仍明显高于边际电费与少量运维摊销，每多接进一笔异步批处理请求，都是在帮整座集群分摊固定折旧。同时，离线评测、批量文档摘要、合成数据生成这类对 TTFT 不敏感的流量进入异步队列后，引擎可以把批大小直接攒到显存允许的最高水位（如第 2 章里的 B=64 或 B=128），进一步把单 token 成本压到在线交互流量的几分之一。

但落地训推共池也有一项容易被忽略的隐性开销：**切换窗口与冷启动损耗**。把一批夜间跑训练的节点在早高峰前切回在线推理，需要完成训练 checkpoint 落盘、清空显存、重新拉取推理权重、预热 CUDA Graph 并重建前缀缓存——如果整套切换流程耗时 15 分钟，一天往返两次就会吃掉约 2% 的有效机时；因此生产集群往往通过主机内存常驻权重镜像、按分批滚动切换（而不是整群同时切换）以及预热公共系统提示词缓存，把这段切换期的 $`W_{\text{idle}}`$ 压到最低。

![利用率从 1 降到 0.5，单价从 0.588 涨到 1.177 美元](assets/28-cost/fig-08.svg)

如第 2 章模拟器所示，同一批大小 `B = 64` 下，利用率从 1.0 跌到 0.8、0.5，单价线性抬升为 0.736、1.177 美元。集群层面的 $`W_{\text{idle}}`$ 靠改单个 CUDA kernel 救不回来，必须靠调度弹性、训推混部与峰谷定价来消化。

## 第 8 章 · 卡时价：2 美元是假设，电费只占其中一小块

前文沿用的每卡时 2 美元来自 DeepSeek 账本的假设租价[[1]](https://raw.githubusercontent.com/deepseek-ai/open-infra-index/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md)。卡时价对单价是线性乘数，拆清它的成本结构就能避免省小钱亏大钱。

### GPU 电费只占个位数百分比

H100 SXM 最大 TDP 为 **700 W**[[6]](https://www.nvidia.com/en-us/data-center/h100/)，满载跑一小时耗电 0.7 kWh。按假设的 0.10 美元/kWh 电价仅 **0.07 美元/小时**（占 2 美元卡时价的 **3.5%**），按 0.20 美元/kWh 也仅 **0.14 美元/小时**（占 **7.0%**）。即便算上主机 CPU、内存、网卡、交换机和机房 PUE 制冷，卡时价的大头依然是**硬件折旧、资金成本、机房机柜与运维**，而非电费。

这引出一条反直觉的运维原则：不要为了省电费而盲目给推理 GPU 人为降功耗锁低频——电费只占卡时价的个位数比例，人为锁频拉低吞吐后，固定的折旧成本分摊到更少的 token 上，每百万 token 成本反而上升（这与 GPU-34 里在 TDP 墙内通过减少片外访存提升有效频率的「能耗导向调优」是两回事）。

![H100 满功耗一小时 0.7 kWh：按假设电价，电费只占 2 美元卡时价的 3.5% 到 7.0%](assets/28-cost/fig-09.svg)

### 自建和租用的经济差别

把卡时价进一步拆成**固定成本**与**变动成本**，就能看清自建与云租用各自的痛点：

- **变动成本（电费为主）**：即使把单卡 700 W 乘上主机附加功耗与机房 PUE，满载与空转之间的电费差价也只占每卡时成本的一小部分。
- **固定成本（折旧、资金与机柜租赁）**：对于自建集群，只要服务器上了架，无论 GPU 利用率是 90% 还是 10%，按 3 到 5 年计提的硬件折旧、机房机柜费和专职运维成本都在按日历时间匀速流逝；利用率掉一半，分摊到每个 token 上的固定成本立刻翻倍。
- **云租用的弹性边界**：租用云卡（如第 9 章 LMSYS 租用 12 节点 H100 复现[[7]](https://lmsys.org/blog/2025-05-05-large-scale-ep/)）时，卡时价写入合同。按需短租虽能随峰谷退卡，但单价远高于包年包月预留实例；而签下长期承诺合约后，它的经济属性就重新向自建靠拢。因此无论自建还是长租，第 7 章的训推分时共池与异步批处理填谷都是决定盈亏的生命线。

## 第 9 章 · 三种应用的账单：输入往往是大头

换到调用方视角，面对同一份 API 价格表，不同业务形态的账单构成大相径庭。按现行 `deepseek-v4-pro` 峰时价（命中输入 0.044 美元/百万、未命中输入 1.32 美元/百万、输出 3.96 美元/百万）[[5]](https://api-docs.deepseek.com/quick_start/pricing)，`sim_cost.py` 第三段核算了三类典型业务每千次请求的账单：

```text
=== 3. Caller Application Bills per 1k Requests (V4-Pro Peak Pricing) ===
App            In  Hit%   Out  Cached($)  NoCache($)  InShare
Chat         2000    50   500      3.344       4.620    40.8%
RAG         20000    20   500     23.276      28.380    91.5%
Agent       30000    80  1000     12.936      43.560    69.4%
```

- **普通对话（Chat）**：2,000 输入（命中 50%）、500 输出，每千次 **3.344 美元**（输入占 40.8%），唯一由输出占大头的场景。
- **检索增强（RAG）**：20,000 输入（每次检索片段不同、命中仅 20%）、500 输出，每千次飙至 **23.276 美元**，**91.5% 全花在输入上**。
- **Agent 单轮**：30,000 输入（历史上下文与工具声明稳定、命中 80%）、1,000 输出，开启缓存后仅 **12.936 美元**（输入占 69.4%），但一旦前缀破坏失去缓存，账单暴涨 3.4 倍至 **43.560 美元**成为三者最贵！

调用方做预算时切忌只盯最贵的输出单价：在 RAG 与长程 Agent 中，输入 token 是输出的几十倍，哪怕输入单价只有输出的几分之一，依然主导总账单。对应三类业务，调用方最高 ROI 的降本抓手也完全不同：

- **普通对话（Chat）**：输出占总成本的 59.2%，核心抓手是按问题难度做大小模型路由（简单问答分流到小模型）并约束不必要的冗余输出长度。
- **检索增强（RAG）**：91.5% 花在低命中率的未命中输入上，把大段召回原文直接塞进提示词极其烧钱；在送入大模型之前增加轻量精排（rerank）与片段裁剪，把 20,000 输入压到 6,000，就能立竿见影地砍掉七成账单，远比压榨输出长度有效。
- **长程 Agent**：第一要务是锁死前缀稳定性——固定工具声明与系统提示词顺序、禁止在头部插动态字段、配合会话粘性路由保住 80%+ 命中率（否则账单瞬间放大 3.4 倍），其次才是在上下文过长时按步数收益触发历史压缩。Agent 类服务的前缀稳定、缓存 TTL 选择与上下文压缩将在 GPU-31（[GPU-31｜LLM｜Agent Workload Serving：会话原语与约束解码](./31-agent-serving.md)）深入展开。

![RAG 和 Agent 的账单主要花在输入上，Agent 不用缓存最贵](assets/28-cost/fig-10.svg)

### LMSYS 第三方复现核对服务方量级

LMSYS 团队在 12 个 8×H100 节点（96 卡）上用 SGLang 复现了 DeepSeek 的 PD 分离 + 大规模 EP 架构：在 2,000 token 输入压测下，单节点输入 52.3k tok/s、输出 22.3k tok/s（较同资源常规 TP 输出吞吐最高提升 5 倍），换算每百万输出成本 **0.20 美元**（按 2 美元/卡时、单卡 2,787.5 tok/s 复算为 **0.199 美元**），约为官方 API 价格的五分之一[[7]](https://lmsys.org/blog/2025-05-05-large-scale-ep/)。

该 0.199 美元低于第 5 章 DeepSeek 线上的 0.3003 美元，根因正在于前文强调的口径差异：LMSYS 是固定 2K 输入的稳态压测峰值，而 DeepSeek 是全天真实长短混杂流量下的有效吞吐，外加 H100 与 H800 硬件及软件版本差异。做自家容量与成本模型时，必须始终把压测吞吐与线上有效吞吐严格分开。

## 第 10 章 · 上线前核对清单、模拟器练习与自测

### 📌 核对清单

| 检查项 | 怎样查 | 通过的标志 |
|---|---|---|
| 成本公式口径 | 写明卡时价、吞吐（有效 vs 压测）、利用率三个量（第 1 章） | 能用 `sim_cost.py` 精确复算每百万 token 成本 |
| 稳态批大小 | 按线上真实并发与长度分布测批大小，不用 B=1 报价（第 2 章） | 单价曲线覆盖主干长度且无 OOM |
| 账本闭合 | 核对全天成本、理论收入与实际收费折扣（第 3 章） | 剔除免费流量与闲时折扣后毛利真实 |
| 节点秒对账 | `token 总量 / 有效吞吐 / 86400` 对比实际平均节点数（第 4 章） | 两者一致，prefill/decode 节点配比合理 |
| 输入输出分账 | 分别核算 prefill 与 decode 单位成本（第 5 章） | 标价对成本的倍数清晰可解释 |
| 缓存前缀稳定 | 审查系统提示词前部有无时间戳/随机 ID，按日监控命中率（第 6 章） | 共享前缀全部前置，命中率达标 |
| 峰谷治理 | 统计 24 小时均/峰节点比，配置夜间训推共池或闲时折扣（第 7 章） | 均峰比向 80%+ 靠拢，低谷不白烧折旧 |
| 卡时价构成 | 区分硬件折旧固定成本与电费变动成本（第 8 章） | 用真实财务卡时价替换假设值，不盲目降频 |
| 应用账单拆解 | 按输入长度、命中率、输出长度分别算每千次请求（第 9 章） | 明确成本主矛盾在未命中输入还是输出 |

### 练习

所有成本曲线、账本对账与业务账单均可在 [`28-cost/`](../28-cost/) 下用纯 CPU 模拟器复现（或通过章末 Colab notebook 运行）：

```bash
cd 28-cost
python3 test_gpu28.py -v
python3 sim_cost.py
python3 sim_cost.py --gpu-hr 2.5 --ctx 16384 --util 0.8
```

1. **长上下文批大小天花板扫描**：分别用 `--ctx 4096`、`--ctx 16384` 和 `--ctx 32768` 运行 `sim_cost.py`，记录每档上下文下 8×H100 出现 `Fits=False`（OOM）的临界批大小与最低可行输出单价。
2. **卡时价与利用率敏感度**：固定 `--ctx 4096`，将 `--gpu-hr` 设为 `1.5` 和 `4.0`，把 `--util` 从 `1.0` 调到 `0.4`，验证为何把利用率从 0.4 提到 0.8 对单价的压缩效果等价于把整套推理引擎吞吐翻倍。
3. **未命中输入的真实成本反推**：在 `sim_cost.py` 中参考 DeepSeek 账本，假设命中的 342B 输入几乎只消耗极少 prefill 时间，从 73.7k 的综合输入吞吐反推未命中 266B 输入的真实单卡吞吐与单位成本。
4. **自定业务账单测算**：修改 `sim_cost.py` 中三类应用的 `(in_tokens, hit_rate, out_tokens)` 参数，代入你所在业务的真实流量，量化把缓存命中率提升 20 个百分点能省下多少月账单。

### 自测题

1. 每百万 token 成本由哪三个量决定？各自对应全系列时间账的哪一项？
2. Llama 3 70B 在 8×H100（ctx=4096）上，批大小从 1 涨到 64 为什么能让单价下降约 40 倍？上下文拉长到 16,384 后为什么这个红利会受限？
3. DeepSeek 公开账本里的 545% 利润率为什么不等于公司真实毛利？原文列举了哪三条原因？
4. 节点秒对账算出 226.9 个节点并与原文 226.75 吻合，这证明了什么口径？为什么不能拿压测峰值吞吐直接报价？
5. 按有效吞吐算，输出和输入的单位成本差几倍？造成这种差距的底层时间账原因是什么？
6. 为什么在系统提示词开头放当前时间戳会导致 Agent 类应用账单飙升 3 倍以上？

**下一步**：本篇的每卡吞吐最终要落在具体推理引擎的调度与缓存实现上。下一章 GPU-29（[GPU-29｜LLM｜推理引擎实战：SGLang vs vLLM 选型](./29-engine-choice.md)）对比 SGLang 与 vLLM 在前缀树、Chunked Prefill、CPU-GPU 重叠和多实例路由上的真实权衡。

## 参考文献

按正文首次引用顺序编号，资料截至 2026 年 11 月中。

[1] DeepSeek. Day 6: One More Thing, DeepSeek-V3/R1 Inference System Overview（open-infra-index，2025） [raw.githubusercontent.com/deepseek-ai/open-infra-index/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md](https://raw.githubusercontent.com/deepseek-ai/open-infra-index/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md)

[2] Llama Team, AI @ Meta. The Llama 3 Herd of Models. arXiv 2407.21783 [arxiv.org/pdf/2407.21783](https://arxiv.org/pdf/2407.21783)

[3] Kwon et al. Efficient Memory Management for Large Language Model Serving with PagedAttention. SOSP 2023 [arxiv.org/pdf/2309.06180](https://arxiv.org/pdf/2309.06180)

[4] DeepSeek API 文档. Context Caching [api-docs.deepseek.com/guides/kv_cache](https://api-docs.deepseek.com/guides/kv_cache)

[5] DeepSeek API 文档. Models &amp; Pricing（核实日见文末） [api-docs.deepseek.com/quick_start/pricing](https://api-docs.deepseek.com/quick_start/pricing)

[6] NVIDIA H100 Tensor Core GPU 产品页 [www.nvidia.com/en-us/data-center/h100/](https://www.nvidia.com/en-us/data-center/h100/)

[7] SGLang Team. Deploying DeepSeek with PD Disaggregation and Large-Scale Expert Parallelism on 96 H100 GPUs. LMSYS 博客，2025 [lmsys.org/blog/2025-05-05-large-scale-ep/](https://lmsys.org/blog/2025-05-05-large-scale-ep/)

[8] Anthropic 文档. Pricing（Prompt caching 与 Batch 定价） [docs.anthropic.com/en/docs/about-claude/pricing](https://docs.anthropic.com/en/docs/about-claude/pricing)

---

**延伸**：本篇算的是「一张卡每次请求的现金账」，把视野再拉到机群与预算层（口径对齐 → 池化混部 → Token 预算与 Chargeback → Prompt Cache 定价对照），LLM 系列的 [LLM-75｜GPU 利用率与 AI 成本治理：从指标失真、算力弹性到 Token 预算闭环](https://zyaochen.github.io/llm-atlas/75-gpu-util-cost-governance/) 是同一路线的长文——含 LLaMA-3 / BLOOM 故障画像、Koordinator / Kueue / Karpenter 开源混部、AWS SP / Reserved / 短租承诺模型、Anthropic / OpenAI / Bedrock 缓存定价四组业界对照。本篇章给你的「此卡此 token」单价，走进 LLM-75 的「机群此业务」账单之间，是同一个现金尺度在不同粒度的两个截面。

[在 Colab 里跑本章 CPU 练习](https://colab.research.google.com/github/zyaochen/zero-to-gpu/blob/main/colab/28-cost.ipynb) · 上一章：[GPU-27｜硬件｜NVL72 与 Grace-Blackwell Superchip：打穿 TP=8](./27-nvl72.md) · [目录](./README.md) · 下一章：[GPU-29｜LLM｜推理引擎实战：SGLang vs vLLM 选型](./29-engine-choice.md)
