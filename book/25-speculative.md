# GPU-25｜LLM｜投机解码：αK 与 MTP / EAGLE 谱系

> 🎯 **这篇文档解决什么问题**：解码每一步要读全部权重，却只为每个请求出一个 token，算力大多空着。投机解码先用便宜的办法猜几个 token，再让大模型一步验证，猜对几个就一次前进几个，输出分布不变。本篇说明接受规则为什么无损，用 $`\alpha K`$ 公式估收益，比较独立草稿模型、Medusa 和 EAGLE 草稿头、MTP、n-gram 四类草稿，再用 EAGLE-3 论文的实测与配套 CPU 模拟器说明批变大以后收益怎样缩水。

> 💡 **扩展 GPU-23**：GPU-23（[GPU-23｜LLM｜推理系统：KV cache、PagedAttention 与 PD 分离](./23-inference.md)）讲推理系统的内存侧（KV cache、PagedAttention、PD 分离），本篇补算法侧的投机解码。建议先读 GPU-23。

**使用方式**：第 1 章讲为什么能猜。第 2、3 章讲无损接受规则和收益公式。第 4 到 7 章比较四类草稿。第 8 章讲批大小塌缩，第 9 章讲上线工程与监控，第 10 章给核对清单、模拟器练习和自测。

**代码**：配套目录 [`25-speculative/`](../25-speculative/) 包含 `sim_speculative.py`（解码 Roofline 余量、20 万次无损拒绝采样验证、$`\alpha K`$ 收益账本与大批次加速比塌缩扫描）和 `test_gpu25.py`（纯 Python 3.9+ 标准库，CPU 直接运行），在线运行见 [Colab 入口](https://colab.research.google.com/github/zyaochen/zero-to-gpu/blob/main/colab/25-speculative.ipynb)。

**🧭 主线位置**：GPU-00（[GPU-00｜索引｜从 0 开始 GPU 优化：路线、章节与练习](./README.md)）建立了时间账 $`T = T_{\text{compute}} + W_{\text{mem}} + W_{\text{host}} + W_{\text{comm}} + W_{\text{idle}}`$。GPU-23 说明解码受 HBM 带宽限制，时间主要是 $`W_{\text{mem}}`$。本篇用空闲的算力换掉一部分 $`W_{\text{mem}}`$：多花一点 $`T_{\text{compute}}`$，让一次权重读取产出多个 token。下一章 GPU-26（[GPU-26｜系统｜CXL：一致性互连与 KV offload 工程化](./26-cxl.md)）接着讲 KV 太大时怎样借助 CXL 扩展内存。

## 导读 · 先给结论

- **解码有算力富余**。70B 在 8 张 H100 上批大小 1 时每步读权重约 5.27 ms，算术强度约 1 FLOP/B，离脊点 295.2 FLOP/B 很远（第 1 章）。[[1]](https://arxiv.org/pdf/2309.06180)[[2]](https://www.nvidia.com/en-us/data-center/h100/)
- **接受规则无损**。按 $`\min(1, p(x)/q(x))`$ 接受，被拒时从修正分布 $`\mathrm{norm}(\max(0, p - q))`$ 重采样，输出和大模型同分布（第 2 章）。[[3]](https://arxiv.org/pdf/2211.17192)[[4]](https://arxiv.org/abs/2302.01318)
- **收益看 $`\alpha`$、$`K`$、$`c`$**。期望前进 $`(1 - \alpha^{K+1}) / (1 - \alpha)`$ 个 token，再除以 $`(K c + 1)`$ 得理论加速比（第 3 章）。[[3]](https://arxiv.org/pdf/2211.17192)
- **草稿越像越好**。EAGLE 在 LLaMA2-Chat 70B 上加速 2.7 到 3.5 倍，EAGLE-3 最高 6.5 倍（第 5 章）。[[5]](https://arxiv.org/pdf/2401.15077)[[6]](https://arxiv.org/pdf/2503.01840)
- **MTP 把草稿挪到训练阶段**。DeepSeek-V3 第二个 token 接受率 85% 到 90%，解码速度 1.8 倍（第 6 章）。[[7]](https://arxiv.org/pdf/2412.19437)
- **无模型草稿只对重复内容有效**。n-gram 收益较小，但高峰时不加负载（第 7 章）。[[8]](https://docs.vllm.ai/en/latest/features/speculative_decoding/)
- **批大了收益缩水**。H100 上 EAGLE 在批大小 24 时降到 0.93x，EAGLE-3 在 64 时仍有 1.38x；批大到验证阶段跨过脊点后，投机解码会由提速转为减速（第 8 章）。[[6]](https://arxiv.org/pdf/2503.01840)

![投机解码：先猜几个 token，大模型一步验证，输出分布不变](assets/25-speculative/fig-01.svg)

**📎 与系列其他文档的分工**：GPU-02（[GPU-02｜硬件｜性能账本：Roofline、算术强度与三类瓶颈](./02-ledger.md)）讲 Roofline 和算术强度。GPU-23（[GPU-23｜LLM｜推理系统：KV cache、PagedAttention 与 PD 分离](./23-inference.md)）讲解码的带宽账、KV 管理和 goodput。GPU-22（[GPU-22｜LLM｜MoE 与专家并行：all-to-all 与负载均衡](./22-moe-ep.md)）讲 DeepSeek-V3 的 MoE 结构。GPU-29（[GPU-29｜LLM｜推理引擎实战：SGLang vs vLLM 选型](./29-engine-choice.md)）比较推理引擎的实现。

## 第 1 章 · 解码为什么能「猜」：带宽限制下算力有富余

GPU-23 算过，解码每一步要把全部权重读一遍，却只为每个请求算一个 token，受的是 HBM 带宽限制。读权重的时间是固定的，这一步多算几个 token 几乎不增加时间。投机解码利用的就是这份富余：先用便宜的办法猜出后面几个 token，再让大模型一步把它们全部验证，猜对几个就一次前进几个。

### 一步解码在等什么

vLLM 论文指出，逐 token 的顺序生成让工作负载受访存限制，用不满 GPU 的算力[[1]](https://arxiv.org/pdf/2309.06180)。以 GPU-23 的例子算：Llama 3 70B 按张量并行切到 8 张 H100 SXM 上，每卡 17.65 GB 权重，HBM 带宽 3.35 TB/s[[2]](https://www.nvidia.com/en-us/data-center/h100/)，批大小为 1 时光读权重就要约 5.27 ms。这 5.27 ms 里，每个 BF16 权重读进来是 2 字节，只参与一次乘加（2 FLOP），权重算术强度约 $`I_W = 1.0\text{ FLOP/B}`$。H100 的 BF16 稠密峰值 989 TFLOPS（规格页 1,979 是稀疏口径[[2]](https://www.nvidia.com/en-us/data-center/h100/)），脊点约 $`295.2\text{ FLOP/B}`$，超过 99% 的乘加单元都在空等显存搬运。

### 一次验证 $`K + 1`$ 个 token

如果这一步把猜出来的 $`K`$ 个 token 连同当前位置一起送进模型，权重还是只读一遍，每个权重字节参与 $`B \cdot (K + 1)`$ 次乘加，算术强度变为：

$$
I_W(B, K) \approx B \cdot (K + 1)\;\text{FLOP/B}
$$

批大小 $`B = 1`$ 时，$`K = 3`$ 的算术强度仅 4.0 FLOP/B，$`K = 7`$ 也只有 8.0 FLOP/B，仍然远低于 295.2 FLOP/B，单步时间仍由读权重主导。但一旦批大小来到 64、草稿长度取 5，一次验证的 token 总数就达到 $`64 \times 6 = 384`$，算术强度冲到 384.0 FLOP/B，已经越过脊点进入算力受限区。运行配套模拟器 `25-speculative/sim_speculative.py` 可以直接看到这段 Roofline 余量表：

```bash
cd 25-speculative
python3 sim_speculative.py
```

```text
=== 1. Decode Roofline Headroom (Llama-3-70B, TP=8, h100-sxm) ===
Batch   K Tokens  t_W(ms)  I_W(F/B)   Ridge
    1   0      1     5.27       1.0   295.2
    1   3      4     5.27       4.0   295.2
    1   7      8     5.27       8.0   295.2
   64   0     64     5.27      64.0   295.2
   64   5    384     5.27     384.0   295.2
```

![批大小 1 时验证 8 个 token，算术强度仍远低于拐点](assets/25-speculative/fig-02.svg)

放进时间账：投机解码把一部分 $`W_{\text{mem}}`$ 换成了 $`T_{\text{compute}}`$。解码原本是读一次权重出一个 token，现在是读一次权重出好几个 token，多出来的计算在小批次下落在原本空闲的乘加单元上。正因如此，上线绝不能不分负载一刀切地常开投机解码——低峰批小时 TPOT 明显下降，高峰大批次跨过脊点后，多验证的 token 开始占用真实计算时间，吞吐反而会倒退（第 8 章详细量化）。

## 第 2 章 · 接受规则：猜错了也不改变输出分布

猜出来的 token 来自更小、更快的草稿模型，概率分布和大模型不同；如果直接采纳草稿结果，生成质量就会偏离大模型。投机解码之所以能在生产系统里放心开启，靠的是一条修正拒绝采样规则：按概率决定接受或拒绝每个草稿 token，被拒时从修正后的残差分布里重采样，使最终输出在理论上与大模型逐个自回归采样完全同分布。

### 接受与修正重采样

记大模型在当前位置的概率分布为 $`p`$，草稿模型的分布为 $`q`$。草稿模型先按 $`q`$ 采样出一个候选 token $`x`$，大模型在并行验证中一次性算出所有候选位置的 $`p(x)`$。修正拒绝采样规则如下：

$$
P(\text{accept} \mid x) = \min\!\left(1,\; \frac{p(x)}{q(x)}\right), \qquad p'(y) = \frac{\max(0,\; p(y) - q(y))}{\sum_{z} \max(0,\; p(z) - q(z))}
$$

如果 $`q(x) \le p(x)`$，直接接受；如果 $`q(x) > p(x)`$，以 $`p(x)/q(x)`$ 的概率接受。一旦在某个位置被拒，就从残差分布 $`p'`$ 里重新采样一个 token 替换该位置，并丢弃其后的所有草稿 token。

把两条产出 token $`x`$ 的路径写开，无损恒等式一步即可看清：

1. **草稿先采出 $`x`$ 且通过接受检验**：发生概率为 $`q(x) \cdot \min(1, p(x)/q(x)) = \min(p(x), q(x))`$。
2. **草稿在任意候选上被拒，随后残差重采样命中 $`x`$**：总拒绝概率为 $`1 - \alpha = \sum_{z} \max(0, p(z) - q(z))`$，乘以归一化残差概率 $`p'(x)`$，分母与总拒绝概率恰好约掉，剩下 $`\max(0, p(x) - q(x))`$。

两项相加，最终输出 $`x`$ 的精确概率为：

$$
P(\text{output} = x) = \min(p(x), q(x)) + \max(0, p(x) - q(x)) = p(x)
$$

这个恒等式对词表里的每一个 token $`x`$ 都严格成立，与草稿分布 $`q`$ 离 $`p`$ 有多远无关——草稿猜得差只会拉低接受率 $`\alpha`$、拖慢速度，绝不会扭曲生成分布。Leviathan 等人完整证明了该过程严格保持目标分布 $`p`$[[3]](https://arxiv.org/pdf/2211.17192)；Chen 等人同期独立提出了同样的修正拒绝采样，不改大模型权重也不损失采样质量[[4]](https://arxiv.org/abs/2302.01318)。

一次验证最少前进 1 个 token（第一个位置就被拒时，采用从 $`p'`$ 重采样的那个 token），最多前进 $`K + 1`$ 个 token（$`K`$ 个草稿全部接受，再顺带采出大模型在最后位置给出的下一个 token）[[3]](https://arxiv.org/pdf/2211.17192)。因此从步数看，投机解码最坏情况也不会比逐个生成少走一步，代价仅在于额外的草稿和验证开销。

### 接受率 $`\alpha`$ 与蒙特卡洛核验

单位置的期望接受率 $`\alpha`$ 衡量 $`p`$ 与 $`q`$ 的重叠面积：

$$
\alpha = \mathbb{E}\!\left[\sum_{x} \min(p(x),\, q(x))\right] = 1 - \text{TV}(p, q)
$$

其中 $`\text{TV}(p, q)`$ 是总变差距离[[3]](https://arxiv.org/pdf/2211.17192)。两个分布完全一致时 $`\alpha = 1`$，完全不重叠时 $`\alpha = 0`$；贪心解码（温度 0）下规则退化为检查两边的 argmax token 是否相同。在 `sim_speculative.py` 的第二段输出中，20 万次蒙特卡洛采样验证了这套无损恒等式（解析 $`\alpha = 0.8500`$，经验 $`\alpha = 0.8501`$，输出分布与目标 $`p`$ 的总变差距离仅 `0.00168`）：

```text
=== 2. Lossless Rejection Sampling Verification (200k trials, seed=42) ===
Analytical alpha = 0.8500, Empirical alpha = 0.8501
Target p         = [0.4, 0.3, 0.15, 0.1, 0.05]
Empirical output = [0.4005, 0.2986, 0.1508, 0.0997, 0.0505]
Total variation distance = 0.00168
```

![接受规则：按 min(1, p ÷ q) 接受，被拒时从修正分布重新采样](assets/25-speculative/fig-03.svg)

工程上要区分「标准拒绝采样」与「放宽接受阈值的有损近似变体」：后者确实会改写生成分布，而前者在数学上完全无损。唯一需要留意的是硬件数值精度：vLLM 文档明确说明，多 token 并行验证时浮点矩阵乘的累加顺序与单 token 解码略有不同，可能导致极少数边界 token 发生细微变化[[8]](https://docs.vllm.ai/en/latest/features/speculative_decoding/)，因此上线验收看的是固定随机种子下的评测集得分与 logprobs 误差上界，而非逐字全等。

## 第 3 章 · $`\alpha K`$ 账：期望前进几个 token，扣掉草稿开销还剩多少

每一步猜 $`K`$ 个 token，假设各位置独立且接受率均为 $`\alpha`$，一次验证前进的 token 数服从截断几何分布（上限 $`K + 1`$）[[3]](https://arxiv.org/pdf/2211.17192)。再记草稿模型单步耗时与大模型单步耗时之比为 $`c`$，一步需要跑 $`K`$ 次草稿加 1 次验证（共 $`K c + 1`$ 个大模型步时间），由此得到两条核心账本公式（Leviathan 定理 3.8）[[3]](https://arxiv.org/pdf/2211.17192)：

$$
\mathbb{E}[\text{tokens}] = \frac{1 - \alpha^{K+1}}{1 - \alpha} \xrightarrow{K \to \infty} \frac{1}{1 - \alpha}, \qquad S(\alpha, K, c) = \frac{1 - \alpha^{K+1}}{(1 - \alpha)(K c + 1)}
$$

拿 DeepSeek-V3 的公开数据核对：它的 MTP 模块每步多预测 1 个 token（$`K = 1`$），报告的接受率 $`\alpha`$ 在 85% 到 90% 之间，解码速度达到原来的 1.8 倍[[7]](https://arxiv.org/pdf/2412.19437)。代入公式，$`K = 1`$ 时期望前进 $`1 + \alpha = 1.85`$ 到 $`1.90`$ 个 token，扣掉草稿模块耗时（$`c \approx 0.05`$）后加速比 $`1.76\times`$ 到 $`1.81\times`$，与实测 1.8 倍高度吻合。

在 Leviathan 等人的实验里，草稿模型比目标模型小一到两个数量级，$`c < 0.05`$ 甚至接近 0[[3]](https://arxiv.org/pdf/2211.17192)。用 `sim_speculative.py` 扫一遍 $`K = 1 \dots 8`$（$`c = 0.05`$），可以看到常数 $`\alpha`$ 与位置衰减 $`\alpha_i = \alpha \cdot 0.90^i`$ 的鲜明反差：

```bash
cd 25-speculative
python3 sim_speculative.py --alpha 0.90 --c 0.05 --ctx 512
```

```text
=== 3. alpha-K Speedup Ledger (c = 0.05) ===
  K  E[tok](0.85)   S(0.85)  E[tok](0.90)   S(0.90)  S(decay)
  1          1.85     1.76x          1.90     1.81x     1.81x
  2          2.57     2.34x          2.71     2.46x     2.39x
  3          3.19     2.77x          3.44     2.99x     2.75x
  4          3.71     3.09x          4.10     3.41x     2.92x
  5          4.15     3.32x          4.69     3.75x     2.97x
  6          4.53     3.48x          5.22     4.01x     2.94x
  7          4.85     3.59x          5.70     4.22x     2.87x
  8          5.12     3.66x          6.13     4.38x     2.79x
Asymptote 1/(1-0.85) = 6.67, 1/(1-0.90) = 10.00; DeepSeek-V3 MTP (K=1, alpha=0.85..0.90) -> 1.85..1.90 tok/step
Optimal K* at alpha=0.90, c=0.05 -> K*=13 (4.67x)
```

![α = 0.85 时，K 从 1 加到 7，期望前进数从 1.85 涨到 4.85](assets/25-speculative/fig-04.svg)

注意最右列 `S(decay)`：按常数 $`\alpha = 0.85`$ 算，$`K`$ 越大收益越接近极限 6.67，到 $`K = 10`$ 才见顶（3.70x）；把 $`\alpha`$ 提到 0.90 时，理论上限推到 10.00，最优草稿长度右移到 $`K^* = 13`$（4.67x）。但在真实线上请求中，EAGLE-2 指出接受率既随位置递减又依赖上下文[[9]](https://arxiv.org/pdf/2406.16858)。一旦每往后一位接受率按 0.90 衰减，前几步连对的概率以乘积 $`\prod_{i=1}^{k} \alpha_i`$ 迅速萎缩：默认 $`\alpha = 0.85`$ 下峰值提前在 $`K = 5`$（2.70x）出现，即便初始 $`\alpha = 0.90`$ 也在 $`K = 5`$（2.97x）见顶。

决定最优 $`K^*`$ 的直观判据是边际收支平衡：把草稿长度从 $`K - 1`$ 加到 $`K`$ 时，分子新增的期望前进 token 数为「前 $`K`$ 个草稿全部通过的联合概率」$`P_K = \prod_{i=1}^{K} \alpha_i`$，而分母固定多付一份草稿步耗时 $`c`$。只有当边际新增收益 $`P_K / c`$ 大于当前的整体加速比 $`S(K - 1)`$ 时，多猜这一步才划算；一旦 $`P_K < c \cdot S(K - 1)`$，再继续拉长 $`K`$ 就是在给后端注定被拒的 token 白交草稿税。线上调优时应直接按分位置统计的实测接受率表求解这个拐点，而不是照着常数 $`\alpha`$ 曲线把 $`K`$ 拉到两位数。

## 第 4 章 · 独立草稿模型：最早的做法，$`c`$ 和 $`\alpha`$ 要一起看

最直接的草稿是一个同系列的小模型：和大模型共用词表，单独跑自回归，每步猜一个 token。它不需要改大模型权重，也不需要额外训练，是投机解码最早的形态。

### 两篇奠基论文的数据

Leviathan 等人在 T5-XXL 上用同系列小模型做草稿，相对标准 T5X 实现加速 2 到 3 倍，输出分布完全相同，草稿耗时比 $`c`$ 始终小于 0.05[[3]](https://arxiv.org/pdf/2211.17192)。Chen 等人在 70B 参数的 Chinchilla 上做了同样验证，分布式部署下解码加速 2 到 2.5 倍，不损失采样质量也不改大模型[[4]](https://arxiv.org/abs/2302.01318)。

### 独立草稿的取舍

独立草稿模型最大的优势是即插即用：只要词表一致，任何小模型都能立刻接入。但它在生产里也有三条硬短板：

1. **$`\alpha`$ 上限偏低**：小模型和大模型是独立训练的，内部表征与条件概率分布差距较大。
2. **$`c`$ 不可忽视**：草稿模型也要读自己的权重和 KV cache，$`K`$ 步草稿是 $`K`$ 次串行小模型解码。按第 3 章公式，同样取 $`K = 3`$，如果草稿耗时比 $`c`$ 从 0.05 涨到 0.20，分母从 1.15 涨到 1.60，加速比直接缩水近三成。
3. **运维与显存税**：线上要多部署一套权重、多管一份 KV cache，增加了调度与版本对齐复杂度。

选独立草稿时切忌只追求参数极小以压低 $`c`$：如果模型小到分布与目标模型相去甚远，$`\alpha`$ 掉得比 $`c`$ 降得更快，整体加速反而不如稍大一点但更贴合目标分布的候选。正确做法是在两三个候选模型上同步量出目标业务流量的实测 $`(\alpha, c)`$，代入 $`S(\alpha, K, c)`$ 挑净收益最高的那个。

![独立草稿模型：即插即用，α 和 c 要在目标任务上一起量](assets/25-speculative/fig-05.svg)

后来的演进几乎都在绕开独立草稿的这三条短板：把草稿做成大模型身上的轻量模块、直接复用大模型隐藏状态以同时拉高 $`\alpha`$ 与压低 $`c`$（第 5、6 章），或者干脆不用模型、从上下文里检索重复片段当草稿（第 7 章）。

## 第 5 章 · 草稿头：Medusa 与 EAGLE 把草稿长在大模型身上

草稿头的思路是把猜 token 的模块直接嫁接到大模型之上，读取大模型已经算好的隐藏特征。这样草稿天然继承了大模型的语义上下文，$`\alpha`$ 明显高于独立小模型；同时它只有一两层轻量结构，单步开销 $`c`$ 极低。

### Medusa：多个解码头加树注意力

Medusa 在大模型最后一层之上挂接多个额外的并行解码头，每个头各自负责预测未来更远的一个位置，并行吐出多个候选 token[[10]](https://arxiv.org/pdf/2401.10774)。随后把各头的候选组合成一棵候选树，利用定制的树注意力掩码（tree attention mask）在大模型一次前向里同时验证多条路径[[10]](https://arxiv.org/pdf/2401.10774)。论文报告，只训练解码头的 Medusa-1 加速 2.2 倍以上且无损质量，和大模型联合微调的 Medusa-2 加速 2.3 到 2.8 倍[[10]](https://arxiv.org/pdf/2401.10774)。

### EAGLE 系列：从特征自回归到多层融合

EAGLE 的核心洞察是：在特征层（大模型倒数第二层输出）做自回归比直接在离散 token 层更平滑、不确定性更低[[5]](https://arxiv.org/pdf/2401.15077)。草稿头拿大模型上一层的隐藏特征加上刚刚采出的 token 嵌入作为输入，自回归地预测下一步特征，再复用大模型的输出头（LM head）映射成候选 token。在 LLaMA2-Chat 70B 上，EAGLE 将解码延迟加速 2.7 到 3.5 倍、吞吐翻倍，同时严格保持输出分布不变[[5]](https://arxiv.org/pdf/2401.15077)。

沿着这条路线，EAGLE 完成了两次关键迭代：

- **EAGLE-2**：针对「接受率高度依赖上下文」的现象，放弃固定形状的静态草稿树，改由草稿头输出的置信度动态展开草稿树——草稿越有把握的分支展开越深，加速提高到 3.05 到 4.26 倍，比 EAGLE-1 快 20% 到 40%[[9]](https://arxiv.org/pdf/2406.16858)。
- **EAGLE-3**：放弃特征层预测约束，改回直接预测 token，并通过名为 training-time test 的多步自回归训练方式融合大模型多层隐藏特征，使草稿头能吃到更多数据规模红利[[6]](https://arxiv.org/pdf/2503.01840)。论文报告最高延迟加速达 6.5 倍，比 EAGLE-2 再快约 1.4 倍[[6]](https://arxiv.org/pdf/2503.01840)。

### 树形验证为什么比链式草稿更抗衰减

链式草稿每步只赌一条路径：只要第 2 个位置猜错，后面第 3 到第 $`K`$ 个候选就全部作废。树形验证把候选组织成一棵包含 $`M`$ 个节点的小树（例如在首层展开 top-2 或 top-3 分支，再对高置信分支继续向下延展），验证时把这 $`M`$ 个节点扁平拼接成一次前向输入，并用定制的树注意力掩码保证每个节点只能看见前文历史和它在树上的祖先节点[[10]](https://arxiv.org/pdf/2401.10774)[[9]](https://arxiv.org/pdf/2406.16858)。只要批大小很小、验证总 token 数 $`B \cdot (M + 1)`$ 仍落在脊点左侧，多塞进来的树节点几乎不增加读权重耗时，却能把「首层猜中主分布」的概率从单个 top-1 提升到多分支并集，大幅抬高期望接受长度。但树形验证同样受第 8 章的 Roofline 约束：随着并发批 $`B`$ 增大，必须同步收窄树宽和树深，否则 $`M`$ 个候选节点会比链式草稿更早把验证步推过脊点。

![草稿头：读大模型的特征，α 更高、c 更低](assets/25-speculative/fig-06.svg)

需要牢记两点边界：第一，上述 2.7× 到 6.5× 均是小批次下的延迟加速，批变大后的衰减见第 8 章；第二，草稿头强绑定目标模型的隐藏层分布，如果把开源原版草稿头直接套在自己 SFT/RL 微调过的模型上，由于隐藏特征已经漂移，接受长度会大幅腰斩——换模型或做过深度微调后，必须用贴近线上分布的数据重训草稿头。

## 第 6 章 · MTP：训练时就让模型多预测几个 token

与模型训完再外挂草稿头不同，多 token 预测（Multi-Token Prediction, MTP）把这件事直接前置到预训练阶段：在预训练损失里除了下一个 token，同时要求模型预测更远的几个 token。训完之后，这些模块天然具备做投机草稿的能力，不再需要额外维护一套后置草稿训练流程。

### Gloeckle 等人：$`n`$ 个独立输出头

Gloeckle 等人让模型在预训练语料的每个位置并行预测未来 $`n`$ 个 token，共享主干网络、仅在输出端分成 $`n`$ 个独立输出头[[11]](https://arxiv.org/pdf/2404.19737)。他们证明多 token 预测不仅提升样本效率，而且推理时可以直接拿额外输出头做自投机解码：用 4-token 预测训练的模型，推理最快可达 3 倍，且在较大批大小下依然有收益[[11]](https://arxiv.org/pdf/2404.19737)。

### DeepSeek-V3：顺序因果 MTP 模块

DeepSeek-V3 没有采用独立并行头，而是构建了顺序 MTP 模块，在每一个预测深度 $`k`$ 都保留完整的因果链[[7]](https://arxiv.org/pdf/2412.19437)：第 $`k`$ 个 MTP 模块接收上一深度的表示和对应偏移 token 的嵌入，经过单层轻量 Transformer 块后，共享主模型的嵌入层与输出头给出预测。

技术报告明确指出，MTP 的首要目标是提升主模型表征质量，推理时既可以直接丢弃 MTP 模块以零额外显存运行，也可以保留下来做投机解码降低生成延迟[[7]](https://arxiv.org/pdf/2412.19437)。按报告评估，DeepSeek-V3 第二个 token 的接受率在各类话题上稳定在 85% 到 90%，带来约 1.8 倍解码加速[[7]](https://arxiv.org/pdf/2412.19437)，与第 3 章模拟器的计算（$`1.76\times \dots 1.81\times`$）精确吻合。

![MTP：训练时多预测几个 token，推理时拿来当草稿](assets/25-speculative/fig-07.svg)

在生产使用 MTP 时，并非接上的 MTP 层数越多越快：预测深度越深，条件熵越高、接受率逐层衰减，而顺序 MTP 模块每多一层都要多跑一次串行前向，增加 $`c`$。工程上应逐层实测边际接受率，只开启边际加速为正的深度。vLLM 等主流引擎已把 `mtp` 与 `draft_model`、`ngram`、`eagle3` 并列为一级投机解码选项[[8]](https://docs.vllm.ai/en/latest/features/speculative_decoding/)。

## 第 7 章 · 不用模型的草稿：n-gram、后缀匹配与 Lookahead

前三章的方案都需要额外的神经网络参数。还有一类零模型草稿，直接从提示词和已生成文本里检索现成片段，草稿耗时 $`c \approx 0`$。在代码补全、文档修订、带长检索片段（RAG）的问答和 Agent 工具回填里，输出经常大段复现上下文，这类方法几乎不花算力就能捡到可观加速。

### 上下文匹配：n-gram 与后缀匹配

n-gram 草稿取当前输出末尾的若干 token，在提示词与已生成历史里查找匹配子串，把紧随其后的若干 token 当作草稿送入验证。vLLM 将其实现为 `ngram` 方法，支持配置匹配窗口的最小和最大长度；同类实现还有按后缀树/后缀数组查找的 `suffix` 方法[[8]](https://docs.vllm.ai/en/latest/features/speculative_decoding/)。由于 CPU/轻量查找耗时相对一次大模型前向可以忽略，只要命中就是净收益。

它的局限在于强依赖任务分布：开放式闲聊与创意写作几乎找不到重复片段，接受长度趋近 1。因此 vLLM 文档将其定位为「降延迟不如 EAGLE/MTP 等模型类草稿，但在高峰大负载下不会给 GPU 带来额外压力」的保底手段[[8]](https://docs.vllm.ai/en/latest/features/speculative_decoding/)。线上不应把 n-gram 不加区分地铺在所有流量上，而应按业务类型路由，或按每个请求的实时命中率动态开关。

### Lookahead：用 Jacobi 迭代自己造草稿

Lookahead Decoding 把自回归解码写成非线性不动点方程组，用并行 Jacobi 迭代在单次前向中同时推进多个未来位置，并把迭代轨迹里涌现出的 n-gram 片段收集成草稿池供大模型验证[[12]](https://arxiv.org/pdf/2402.02057)。它同样无需草稿模型或额外训练，论文在 MT-Bench 上报告最高 1.8 倍加速，在多卡代码补全任务上可扩展至 4 倍[[12]](https://arxiv.org/pdf/2402.02057)。

![四类草稿：模型类降延迟最多，n-gram 收益小但高峰不加负载](assets/25-speculative/fig-08.svg)

### 四类草稿横向选型对照

把第 4 到第 7 章的四类草稿放到同一张表里，决定选型的关键并不是论文最高加速比，而是「目标模型能否改训练」「流量分布重复度」和「线上集群并发水位」三件事：

| 草稿类型 | 代表方案 | 训练与适配成本 | 典型 $`\alpha`$ 与 $`c`$ | 额外显存与运维 | 最适合的场景 |
|---|---|---|---|---|---|
| 独立草稿模型 | T5 小模型、同族 1B/8B | 零训练（要求词表完全一致） | $`\alpha`$ 偏低、$`c`$ 不可忽略 | 需多部署一套权重与独立 KV | 快速验证、无训练条件、同族小模型现成 |
| 外挂草稿头 | Medusa、EAGLE / 2 / 3 | 需针对目标模型单独训 1–2 层头 | $`\alpha`$ 高、$`c`$ 极低（树验证进一步抬升接受长度） | 权重极小，但大模型微调后须同步重训 | 追求极限低延迟的开源/自研闭源推理服务 |
| 训练期 MTP | Gloeckle MTP、DeepSeek-V3 MTP | 预训练阶段即写入损失函数 | $`\alpha \approx 0.85\text{–}0.90`$，$`c`$ 极低 | 共享嵌入与 LM head，运维最省心 | 自研基座模型团队，或开源权重自带 MTP 模块 |
| 无模型草稿 | n-gram、suffix、Lookahead | 零训练、零额外权重 | 重复流量高命中、$`c \approx 0`$；闲聊趋近 0 | 几乎零显存占用，高峰不增 GPU 压力 | 代码补全、文档改写、RAG 回填及高峰保底 |

选型实践里常见一条稳健路径：先用线下日志统计线上请求中「输出片段能在提示词或历史上下文里命中的比例」，重复度高就直接开零成本的 n-gram 拿到第一波红利；若目标权重自带 MTP（如 DeepSeek-V3），优先开 1 层 MTP 换取稳定的约 1.8 倍提速；对时延要求苛刻且有训练预算的团队，再按线上分布训练 EAGLE-3 草稿头并配动态草稿树。

## 第 8 章 · 批变大以后：算力富余消失，加速跟着缩水

前几章展示的 2× 到 6.5× 收益基本来自小批次延迟测试。回到第 1 章的 Roofline：投机解码借的是解码期间闲置的算力；当线上并发批大小 $`B`$ 拉大时，每次权重读取被更多请求平摊，验证阶段一次要处理的 token 总数 $`B(K + 1)`$ 很快推过脊点，多验证的猜错 token 从「免费搭车」变成「真金白银的算力消耗」。

### EAGLE-3 论文里的批大小实测

EAGLE-3 论文收录了两组不同引擎与硬件上的批大小扫描。第一组由 SGLang 团队在 H100 上测得，目标模型为 LLaMA-Instruct 3.1 8B，数据集 MT-Bench，基线为关闭投机解码的 SGLang[[6]](https://arxiv.org/pdf/2503.01840)：

| 批大小 | 2 | 8 | 16 | 24 | 48 | 64 |
|---|---|---|---|---|---|---|
| EAGLE | 1.40x | 1.23x | 1.02x | 0.93x | 0.88x | 0.99x |
| EAGLE-3 | 1.81x | 1.62x | 1.48x | 1.39x | 1.38x | 1.38x |

EAGLE 在批大小 16 时已接近盈亏平衡，到 24 时跌成 0.93x（比不开更慢）；EAGLE-3 凭借更高的接受长度撑得更久，但收益同样从 1.81x 滑落到 64 时的 1.38x[[6]](https://arxiv.org/pdf/2503.01840)。第二组在 A100 上用 vLLM 测同一模型，EAGLE-3 从批大小 2 的 1.75x 跌至 56 时的 1.01x，而 EAGLE 在 56 时只有 0.71x[[6]](https://arxiv.org/pdf/2503.01840)。

### 模拟器复现大批次加速比塌缩

用 `sim_speculative.py` 跑 Llama-3-70B（8×H100、$`K = 5, \alpha = 0.85, c = 0.05, \text{ctx} = 512`$）从批大小 1 扫到 512，可以直接看到验证阶段跨越脊点后加速比如何单调崩塌并转负：

```text
=== 4. Batch-Size Collapse Sweep (K=5, alpha=0.85, c=0.05, ctx=512) ===
Batch t_base(ms) t_spec(ms)   I_ver    Bound  Speedup
    1       5.27       6.60     6.0   memory    3.32x
    8       5.32       6.68    47.5   memory    3.30x
   32       5.47       6.98   185.0   memory    3.25x
   64       5.67       8.58   356.9  compute    2.74x
  128       6.07      15.88   666.6  compute    1.59x
  256       6.87      30.62  1177.8  compute    0.93x
  512       9.14      61.07  1910.0  compute    0.62x
```

![批变大，加速缩水：EAGLE 在批大小 24 时降到 0.93x](assets/25-speculative/fig-09.svg)

顺着模拟器输出把这笔物理账读透：当批大小在 `1..32` 之间时，验证阶段算术强度 `I_ver` 从 `6.0` 爬到 `185.0 FLOP/B`，始终留在 H100 的 295.2 脊点左侧，受显存带宽支配，`t_spec` 仅从 `6.60 ms` 微微抬升到 `6.98 ms`，加速比稳在 `3.25x..3.32x`。一旦批大小跨过 `64`，`I_ver` 跃升至 `356.9 FLOP/B` 进入 `compute` 算力受限区，`t_spec` 陡增到 `8.58 ms`，加速比开始下滑至 `2.74x`；到 `B = 256` 时验证单步暴涨至 `30.62 ms`（基线仅 `6.87 ms`），即便每次期望前进 4.15 个 token，也抵不上单步慢 4.46 倍的代价，净加速比翻负为 `0.93x`；到 `B = 512` 时更是跌至 `0.62x`。

这组表把容量规划里最致命的错觉撕开了：如果拿批大小 1 的 3× 加速去估算缩容卡数，线上高峰并发上来后吞吐不升反降，集群会瞬间排队雪崩。正确做法是按线上真实的批大小分布扫描 goodput，并启用动态负载门控——低峰小批时开大 $`K`$ 降 TPOT，高峰大批接近脊点前逐步缩减 $`K`$ 直至关闭（或切到零额外 GPU 负载的 n-gram 保底[[8]](https://docs.vllm.ai/en/latest/features/speculative_decoding/)）。

## 第 9 章 · 上线：KV 回滚、接受率监控和一致性校验

把投机解码推到线上，必须收住三件事：猜错 token 的 KV 回滚、分流量的接受率监控、以及版本升级与数值一致性校验。

### KV 回滚

验证一步时，大模型把 $`K`$ 个草稿 token 和当前位置一并前向，对应位置的 K 和 V 都已写入 KV cache。被拒位置之后的所有 KV 槽位立刻作废，下一步必须从最后一个被接受的位置续跑。在 PagedAttention 等按块管理的系统里（GPU-23 第 5 章），线性草稿的回滚只需把请求的逻辑序列长度指针退回，作废槽位在下一步直接覆写，无需搬运数据；若在退回时刚好释放掉一整块末尾物理页，则须把该页归还空闲块池，否则长时间运行会累积隐性显存泄漏。草稿模型或草稿头维护的独立 KV 也必须同步回退，否则草稿与主模型状态错位会导致后续接受率归零。若采用 Medusa 或 EAGLE-2/3 的树形验证，一次验证会把多条分支的候选一起写入连续或分页槽位，被接受的那条路径在树缓冲里往往是非连续下标，回滚时还需要把选中路径的 KV 压实拷贝到紧邻前文末尾的位置，再更新块表映射。

### 监控、升级纪律与一致性校验

上线后最核心的健康指标需要拆成三层来看，不能只盯一个全局平均数：第一层是**按任务类型和分位置拆分的接受率 $`\alpha_i`$**，用来判断草稿头是否跟上了业务分布以及第 $`K`$ 位是否还有边际正收益；第二层是**按当前并发批大小分桶的平均前进 token 数与单步耗时**，用来及时发现高峰时段验证步跨过脊点后的收益倒挂；第三层才是**目标 TPOT/TTFT SLO 下的有效吞吐（goodput）**。如果线上平均接受长度突然掉坑，十有八九是两种原因：一是线上流量分布漂移（例如新接入了代码或推理占比不同的业务），二是大模型升级了权重却忘了同步重训草稿头或 MTP 模块。因此必须把草稿权重和大模型权重绑定为同一个发布单元，并在 CI 与灰度门禁里加上接受长度回归检查。

一致性校验则要尊重硬件数值边界：正如 vLLM 文档所提示，批大小变动和并行验证的浮点累加顺序差异都会让 logprobs 出现微小抖动[[8]](https://docs.vllm.ai/en/latest/features/speculative_decoding/)。校验方法是在固定随机种子下对基准评测集跑开关对比，确认评测分数与 logprobs 差异落在 FP16/BF16 数值容差以内。

![投机解码的时间账：多一点 T_compute，少几次读权重](assets/25-speculative/fig-10.svg)

回到全系列时间账总结：投机解码减少的是每产出一个 token 分摊的权重读取等待 $`W_{\text{mem}}`$；付出的代价包括草稿计算与被拒 token 的白算（记入 $`T_{\text{compute}}`$），以及树验证掩码与 KV 回滚的调度开销（记入 $`W_{\text{host}}`$）。只要批大小落在脊点左侧的富余区，省下的 $`W_{\text{mem}}`$ 远大于新增的 $`T_{\text{compute}} + W_{\text{host}}`$；跨过脊点后，收支反转，必须及时关停。

## 第 10 章 · 上线前核对清单、模拟器练习与自测

### 📌 核对清单

| 检查项 | 怎样查 | 通过的标志 |
|---|---|---|
| 算力确有富余 | 按目标批大小算解码验证的算术强度 $`B(K+1)`$（第 1 章） | 离目标卡脊点留足余量 |
| 走标准拒绝采样 | 确认实现用 $`\min(1, p/q)`$ 接受、被拒从残差重采样（第 2 章） | 理论上严格无损 |
| $`K`$ 有依据 | 用实测分位置接受率与 $`c`$ 代入公式或 `sim_speculative.py`（第 3 章） | 加速比落在曲线峰值附近 |
| 草稿选型 | 独立草稿、草稿头、MTP、n-gram 分别量实测 $`(\alpha, c)`$（第 4 到 7 章） | 选目标流量净收益最高者 |
| 草稿和模型同版本 | 草稿头或 MTP 与大模型绑定训练和发布（第 5、6、9 章） | 升级后接受长度无回归 |
| 按流量路由 | 统计输出与上下文的重复比例（第 7 章） | 重复多的流量可用 n-gram 保底 |
| 批大小扫描 | 在真实批大小分布下扫开关吞吐与 TPOT（第 8 章） | 明确收益转负的批大小阈值 |
| 按负载动态开关 | 批大或排队深时缩小 $`K`$ 或关闭（第 8 章） | 高峰吞吐不低于不开时 |
| KV 回滚无泄漏 | 被拒槽位逻辑回退，草稿 KV 同步回退（第 9 章） | 长跑无 KV 泄漏与状态错位 |
| 一致性校验 | 固定种子比评测指标与 logprobs 误差（第 9 章） | 差异在硬件数值误差范围内 |

### 练习

所有练习均可在 [`25-speculative/`](../25-speculative/) 的纯 CPU 环境下直接跑通（或点击章末 Colab 链接在浏览器运行）：

```bash
cd 25-speculative
python3 test_gpu25.py -v
python3 sim_speculative.py
python3 sim_speculative.py --alpha 0.90 --c 0.05 --ctx 512
```

1. **验证无损拒绝采样**：阅读 `sim_speculative.py` 中的拒绝采样实现，尝试把目标分布 `p` 和草稿分布 `q` 改成更偏斜的分布，增大采样次数观察总变差距离如何随 $`1/\sqrt{N}`$ 收敛。
2. **位置衰减与最优 $`K^*`$**：用 `--alpha 0.85 --c 0.05 --decay 0.85` 和 `--decay 0.95` 分别运行 `sim_speculative.py`，记录常数 $`\alpha`$ 与衰减 $`\alpha`$ 下的最优 $`K^*`$ 差了多少。
3. **跨代 GPU 的批大小塌缩拐点**：把 `--gpu` 分别切换为 `common/specs.py` 里的不同芯片（如 A100 与 H100），再把 `--ctx` 从 `512` 拉长到 `8192`，观察上下文变长增加每步 KV 读流量后，收益转负的批大小是变大了还是变小了。
4. **独立草稿 $`c`$ 敏感度**：固定 `--alpha 0.85`，把 `--c` 从 `0.02` 逐步加大到 `0.20`，记录最优 $`K^*`$ 和最大加速比何时跌破 `1.5x`。

### 自测题

1. 为什么批小时验证 $`K + 1`$ 个 token 和生成 1 个 token 时间差不多？批大时为什么不成立？
2. 修正拒绝采样规则怎样保证输出和大模型逐个采样同分布？接受率 $`\alpha`$ 与总变差距离是什么关系？
3. 一次验证期望前进多少个 token？加上草稿耗时比 $`c`$ 后的改进倍数公式是什么？为什么位置衰减会让最优 $`K`$ 明显变小？
4. DeepSeek-V3 的 MTP 第二个 token 接受率是多少？用公式算出的每步前进数与实测 1.8 倍是否吻合？
5. Medusa、EAGLE、EAGLE-2、EAGLE-3 各自解决了前代什么瓶颈？
6. n-gram 草稿适合什么样的流量？EAGLE 在 H100 上批大小多大时收益转负？

**下一步**：投机解码压缩了解码时的 $`W_{\text{mem}}`$。当并发和上下文继续拉长、HBM 本身装不下全部 KV cache 时，下一章 GPU-26（[GPU-26｜系统｜CXL：一致性互连与 KV offload 工程化](./26-cxl.md)）讲如何用 CXL 内存池承接停放层 KV。

## 参考文献

按正文首次引用顺序编号，资料截至 2026 年 11 月中。

[1] Kwon et al. Efficient Memory Management for Large Language Model Serving with PagedAttention. SOSP 2023 [arxiv.org/pdf/2309.06180](https://arxiv.org/pdf/2309.06180)

[2] NVIDIA H100 Tensor Core GPU 产品页 [www.nvidia.com/en-us/data-center/h100/](https://www.nvidia.com/en-us/data-center/h100/)

[3] Leviathan, Kalman, Matias. Fast Inference from Transformers via Speculative Decoding. ICML 2023, arXiv 2211.17192 [arxiv.org/pdf/2211.17192](https://arxiv.org/pdf/2211.17192)

[4] Chen et al. Accelerating Large Language Model Decoding with Speculative Sampling. arXiv 2302.01318 [arxiv.org/abs/2302.01318](https://arxiv.org/abs/2302.01318)

[5] Li et al. EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty. ICML 2024, arXiv 2401.15077 [arxiv.org/pdf/2401.15077](https://arxiv.org/pdf/2401.15077)

[6] Li et al. EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test. arXiv 2503.01840 [arxiv.org/pdf/2503.01840](https://arxiv.org/pdf/2503.01840)

[7] DeepSeek-AI. DeepSeek-V3 Technical Report. arXiv 2412.19437 [arxiv.org/pdf/2412.19437](https://arxiv.org/pdf/2412.19437)

[8] vLLM 文档：Speculative Decoding [docs.vllm.ai/en/latest/features/speculative_decoding/](https://docs.vllm.ai/en/latest/features/speculative_decoding/)

[9] Li et al. EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees. EMNLP 2024, arXiv 2406.16858 [arxiv.org/pdf/2406.16858](https://arxiv.org/pdf/2406.16858)

[10] Cai et al. Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads. ICML 2024, arXiv 2401.10774 [arxiv.org/pdf/2401.10774](https://arxiv.org/pdf/2401.10774)

[11] Gloeckle et al. Better &amp; Faster Large Language Models via Multi-token Prediction. ICML 2024, arXiv 2404.19737 [arxiv.org/pdf/2404.19737](https://arxiv.org/pdf/2404.19737)

[12] Fu et al. Break the Sequential Dependency of LLM Inference Using Lookahead Decoding. ICML 2024, arXiv 2402.02057 [arxiv.org/pdf/2402.02057](https://arxiv.org/pdf/2402.02057)

---

[在 Colab 里跑本章 CPU 练习](https://colab.research.google.com/github/zyaochen/zero-to-gpu/blob/main/colab/25-speculative.ipynb) · 上一章：[GPU-24｜LLM｜综合：从选卡到上线](./24-capstone.md) · [目录](./README.md) · 下一章：[GPU-26｜系统｜CXL：一致性互连与 KV offload 工程化](./26-cxl.md)
