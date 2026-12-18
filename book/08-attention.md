# GPU-08｜硬件｜注意力内核

> 🎯 **这篇文档解决什么问题**：注意力是大模型里最常用、也最容易写慢的算子。按公式直接写，$`N \times N`$ 的分数矩阵要在显存里写一遍、读一遍，序列一长，搬运的时间就远超计算。FlashAttention 四代把这个算子从“等显存”一步步推到接近矩阵乘的利用率，每一代处理的等待都不同：先是中间矩阵的往返，然后是工作划分，再是 Hopper 上没用起来的异步硬件，最后是 Blackwell 上跟不上 Tensor Core 的指数单元。本篇沿这条线讲清每一代改了什么、为什么有效，以及训练、推理、自定义变体各该选哪个 kernel。

**使用方式**：第 1 章用一个具体形状算账，定天花板。第 2 章讲在线 softmax，第 3、4 章讲 FlashAttention-1、2，第 5 章用 Triton 教程读一遍 FA2 的前向代码。第 6、7 章讲 Hopper 上的 FlashAttention-3 和 Blackwell 上的 FlashAttention-4。第 8 章讲反向，第 9 章讲推理 decode，第 10 章讲选型，第 11 章给核对清单、代码练习和自测。

**代码**：配套目录 [`../08-attention/`](../08-attention/) 包含 [`sim_attn.py`](../08-attention/sim_attn.py)（标准三段式 vs FA2 分块融合的 HBM 流量、算力下限与 FA1–FA4 公开实测）、[`sim_online_softmax.py`](../08-attention/sim_online_softmax.py)（在线 softmax 重缩放、MUFU `exp` 耗时下限、真实 SMEM 约束块大小与 IO 下界）和 [`test_attn.py`](../08-attention/test_attn.py)（7 个单元测试），只需 Python 标准库；[`triton_attn.py`](../08-attention/triton_attn.py) 与 [`gpu_attn_ref.cu`](../08-attention/gpu_attn_ref.cu) 为 GPU 教学参考框架。

**主线位置**：GPU-00（[GPU-00｜索引｜从 0 开始 GPU 优化：路线、章节与练习](./README.md)）建立了时间账 $`T = T_{\text{compute}} + W_{\text{mem}} + W_{\text{host}} + W_{\text{comm}} + W_{\text{idle}}`$。GPU-04 到 GPU-06 处理了 kernel 内部的 $`W_{\text{mem}}`$ 和 Tensor Core 喂数，GPU-07（[GPU-07｜硬件｜Triton、CUTLASS 与 CuTe DSL](./07-dsl.md)）讲了把这些交给 Triton、CUTLASS 和 CuTe 的写法。本篇把前面所有手段用在一个算子上：注意力的 $`W_{\text{mem}}`$ 来自 $`N \times N`$ 中间矩阵的往返，消掉之后，瓶颈依次转到工作划分、异步重叠和指数单元。硬件篇到此结束，下一篇 GPU-09（[GPU-09｜系统｜驱动、CUDA 兼容与 Xid](./09-driver.md)）进入系统层，讲驱动、CUDA 兼容与 Xid。

## 导读 · 先给结论

- **标准注意力的时间大多花在搬 $`S`$ 和 $`P`$ 上**。$`N = 8192`$、$`d = 128`$、32 个头时，H100 上计算下限约 1.11 ms，加上 Q/K/V/O 读写后标准三段式总流量 17.45 GB（其中 $`S`$、$`P`$ 读写约 17.2 GB、5.13 ms），搬运是计算的 4.6 倍（第 1 章）[[1]](https://www.nvidia.com/en-us/data-center/h100/)。
- **在线 softmax 让注意力可以分块**。维护每行的最大值和指数和，最大值变大时乘 $`\exp(m - m')`$ 换基准，不必等整行到齐（第 2 章）[[2]](https://arxiv.org/abs/1805.02867)。
- **FlashAttention-1 消掉中间矩阵的往返，FlashAttention-2 改进分工**。前者 GPT-2 注意力提速 7.6 倍；后者在 A100 上从峰值的 25% 到 40% 提到 50% 到 73%（第 3、4 章）[[3]](https://arxiv.org/abs/2205.14135)[[4]](https://arxiv.org/abs/2307.08691)。
- **Hopper 上要把 softmax 藏到矩阵乘后面**。FlashAttention-2 在 H100 上只有 35%；FlashAttention-3 用 warp 特化和 pingpong 调度，FP16 到 740 TFLOPs/s、75%（第 6 章）[[5]](https://arxiv.org/abs/2407.08608)。
- **Blackwell 上指数单元成了新瓶颈**。Tensor Core 每 SM 每周期运算翻倍到 8192 次，MUFU 仍是 16 次；FlashAttention-4 用 FMA 模拟 `exp` 和条件重缩放，B200 上到 1613 TFLOPs/s、71%（第 7 章）[[6]](https://arxiv.org/abs/2603.05451)[[7]](https://arxiv.org/pdf/2603.05451)。
- **反向重算，decode 切 KV**。反向只存每行的归一化因子，按块重算 $`S`$ 和 $`P`$；decode 时查询只有一行，Flash-Decoding 沿 KV 切块并行，超长序列生成最多快 8 倍（第 8、9 章）[[8]](https://arxiv.org/pdf/2205.14135)[[9]](https://crfm.stanford.edu/2023/10/12/flashdecoding.html)。
- **先确认实际跑的是哪个 kernel**。SDPA 输入不满足限制时会悄悄换实现，用 `sdpa_kernel` 锁定；自定义变体用 FlexAttention，A100 上前向达到 FlashAttention-2 的 90%（第 10 章）[[10]](https://docs.pytorch.org/docs/main/generated/torch.nn.functional.scaled_dot_product_attention.html)[[11]](https://pytorch.org/blog/flexattention/)。

![FlashAttention 四代：每一代消掉一种等待，瓶颈随之换地方](assets/08-attention/fig-01.svg)

**与系列其他文档的分工**：GPU-04（[GPU-04｜硬件｜访存与归约：合并访存、共享内存与 warp 归约](./04-memory.md)）讲显存层次和访存优化，GPU-06（[GPU-06｜硬件｜Tensor Core 与低精度：从 mma 到 FP8 和 FP4](./06-tensor-core.md)）讲 Tensor Core、WGMMA 和 `tcgen05` 指令，GPU-07（[GPU-07｜硬件｜Triton、CUTLASS 与 CuTe DSL](./07-dsl.md)）讲 Triton、CUTLASS 和 CuTe 的写法，本篇把它们用在注意力上。KV cache 的分页管理和推理引擎调度在 GPU-23（[GPU-23｜LLM｜推理系统：KV cache、PagedAttention 与 PD 分离](./23-inference.md)），FlexAttention 依赖的 `torch.compile` 在 GPU-15（[GPU-15｜单机｜PyTorch 运行时](./15-runtime.md)）。

## 第 1 章 · 注意力在等什么：分数矩阵的来回搬运

GPU-07 说抽象层最大的回报是融合，注意力是最典型的例子。本章先算一笔账：标准写法的注意力，时间花在哪里。结论是，大部分时间花在把一个随序列长度平方增长的中间矩阵写回显存、再读出来，矩阵乘本身只占一小部分。

### 标准写法的三段

注意力的计算是 $`S = QK^{\top}`$、$`P = \text{softmax}(S)`$、$`O = PV`$。按三个独立的算子写，每一步的结果都要写回 HBM，下一步再读出来：$`S`$ 写一次读一次，$`P`$ 也写一次读一次。FlashAttention 论文开头指出，自注意力的时间和内存复杂度都随序列长度二次增长[[3]](https://arxiv.org/abs/2205.14135)，增长的正是 $`S`$ 和 $`P`$ 这两个 $`N \times N`$ 的矩阵。

### 算一个例子

取序列长度 $`N = 8192`$、头维度 $`d = 128`$、32 个头、BF16（2 字节/元素）、batch 为 1，在 H100 SXM 上：

- **计算量**：前向两次矩阵乘共 $`4 N^2 d \times \text{heads} \approx 1.10\;\text{TFLOP}`$。H100 SXM 的 BF16 Tensor Core 在规格页上是 1,979 TFLOPS，星号注明含稀疏[[1]](https://www.nvidia.com/en-us/data-center/h100/)，稠密按约 989 TFLOPS 算，计算下限约 1.11 ms。
- **分数矩阵**：$`S`$ 有 $`N^2 \times 32`$ 个元素，BF16 下约 4.29 GB；$`P`$ 一样大。写 $`S`$、读 $`S`$、写 $`P`$、读 $`P`$ 共约 17.2 GB（计入 Q/K/V/O 本身 0.27 GB 后合计 17.45 GB）。
- **搬运时间**：H100 SXM 的显存带宽 3.35 TB/s[[1]](https://www.nvidia.com/en-us/data-center/h100/)，仅搬 $`S`$、$`P`$ 就需要约 5.13 ms（总流量耗时 5.21 ms），是计算下限的 4.6 倍。

用 FLOPs 直接估标准注意力的耗时往往会低估好几倍，且序列越长偏差越大，正是因为标准实现受限于随 $`N^2`$ 增长的 HBM 读写量而非算力；正确的估法是把 FLOPs 耗时和中间矩阵搬运耗时同时算出来取大值。运行 [`../08-attention/sim_attn.py`](../08-attention/sim_attn.py) 可以直接对比标准三段式与 FA2 分块融合（$`B = 256`$）的完整流量与耗时账本：

```bash
python3 ../08-attention/sim_attn.py savings \
  --seq-len 8192 --head-dim 128 --num-heads 32 --block-size 256 --gpu h100-sxm
```

```text
对比：标准三段式 vs 分块融合（FA2）
  参数：N=8192, d=128, heads=32, block_size=256, causal=False
  计算量：1.100 TFLOP（989 TFLOPS 算力下限 1.11 ms）

  标准三段式：17.45 GB HBM（读 8.79 + 写 8.66）
  FA2 分块：  4.43 GB HBM（读 4.36 + 写 0.07）
  削减：      13.02 GB (74.6%)

  @ 3.35 TB/s HBM / 989 TFLOPS BF16：
    标准访存耗时：5208.4 μs (5.21 ms)
    FA2 访存耗时：1322.1 μs (1.32 ms)
    算力耗时下限：1111.7 μs (1.11 ms)
    访存流量加速：3.94x
```

![标准注意力：搬 S 和 P 的时间是计算下限的 4.6 倍](assets/08-attention/fig-02.svg)

### 要消掉的是哪一块

FlashAttention 系列的出发点就在这里：让 $`S`$ 和 $`P`$ 不再完整地写回 HBM，只在片上的 SRAM 里分块处理[[3]](https://arxiv.org/abs/2205.14135)。片上空间有限，H100 每个 SM 的共享内存最多 228 KiB[[12]](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html)，放不下 4.29 GB 的 $`S`$，所以必须分块；分块后访存耗时从 5.21 ms 压到 1.32 ms，逼近 1.11 ms 的计算下限。要让分块成立，先要解决 softmax 需要先知道整行最大值和总和的问题，这是第 2 章在线 softmax 的主题。

## 第 2 章 · 在线 softmax：边读边改，不等整行到齐

第 1 章的结论是 $`S`$ 和 $`P`$ 不能整个写回显存，只能分块处理。难点在 softmax：每个元素都要除以整行的指数和，而且为了数值稳定，还要先减去整行最大值。块是一块一块到的，整行要到最后才齐。本章讲在线 softmax 怎么绕过这个限制。

### 安全 softmax 要三遍

数值稳定的 softmax 一般这样算：第一遍求整行最大值 $`m`$，第二遍求 $`\sum_j \exp(x_j - m)`$，第三遍算每个元素 $`\exp(x_j - m)`$ 除以这个和。三遍意味着整行数据要读三次。Milakov 和 Gimelshein 提出了一种访存更少的在线算法来计算经典 softmax[[2]](https://arxiv.org/abs/1805.02867)，核心是把前两遍合成一遍。

### 一遍里同时维护最大值和归一化和

做法是边读边维护两个量：到目前为止的最大值 $`m`$，和以 $`m`$ 为基准的指数和 $`l`$。读到一个新块时，先求出新块的局部最大值并与旧 $`m`$ 取大得到 $`m'`$，然后把旧基准下的 $`l`$ 乘上修正因子 $`\alpha = \exp(m - m')`$ 换算到新基准，再加上新块的局部指数和。读完整行时，$`m`$ 和 $`l`$ 恰好等于三遍算法里的精确最大值和精确指数和。论文的测试里，单独的 softmax 提速最多 1.3 倍，和 TopK 融合后最多 5 倍[[2]](https://arxiv.org/abs/1805.02867)。

![在线 softmax：最大值变了，就把已累加的和与输出一起换基准](assets/08-attention/fig-03.svg)

### 放进注意力：输出也要跟着重缩放

注意力里还有一步 $`O = PV`$。FlashAttention 把同样的基准换算推到输出累加器上：每个 $`Q`$ 块维护自己的 $`m`$、$`l`$ 和未归一化的输出累加器 $`O`$。每读进一块 $`K_j, V_j`$，先算出分数块 $`S_{ij} = Q_i K_j^{\top}`$，再同步更新三项：

$$m' = \max(m, \max_j S_{ij}), \quad \alpha = e^{m - m'}, \quad l' = \alpha \cdot l + \sum_j e^{S_{ij} - m'}, \quad O' = \alpha \cdot O + e^{S_{ij} - m'} V_j$$

所有 $`K, V`$ 块扫完后，最后统一用 $`O \leftarrow O / l`$ 得到精确输出。自己实现在线 softmax 时最常见的数值 bug 就是只给 $`l`$ 乘了 $`\alpha`$ 却漏掉对 $`O`$ 的重缩放，结果旧块的贡献仍按旧最大值基准累加，误差随序列长度越滚越大——只要 $`m`$ 变化，$`l`$ 和 $`O`$ 必须乘上同一个 $`\exp(m - m')`$，并与 PyTorch 参考结果逐元素核对。

前向只需额外存下每行的统计量（$`m`$、$`l`$ 或合并后的 log-sum-exp），供反向在片上重算（第 8 章）。代价是多出来的非矩阵乘运算：每个块都要做 `exp`、乘缩放因子、比较最大值。在 A100 上这类运算比矩阵乘贵很多倍（第 4 章），到 Blackwell 上甚至再度成为主瓶颈（第 7 章），所以后续几代 FlashAttention 都在持续压降重缩放和 `exp` 次数。

## 第 3 章 · FlashAttention-1：分块加融合，HBM 访问量降一个量级

有了在线 softmax，$`S`$ 和 $`P`$ 就可以分块在片上算完。本章看 FlashAttention-1 的分块方式、论文证明的 IO 复杂度，以及它在训练里带来的实际收益。

### 分块方式

FlashAttention 是精确的注意力算法，不做近似；它用分块减少 HBM 和片上 SRAM 之间的读写[[3]](https://arxiv.org/abs/2205.14135)。$`Q`$、$`K`$、$`V`$ 按行切成块，块的大小由 SRAM 容量决定。一个块的 $`Q`$、$`K`$、$`V`$ 读进 SRAM 后，在片上算出这一块的分数、做在线 softmax、乘 $`V`$、更新输出累加器，$`S`$ 和 $`P`$ 从头到尾不写回 HBM。整个注意力融合成一个 kernel[[3]](https://arxiv.org/abs/2205.14135)。

### IO 复杂度：和 SRAM 大小有关

论文的定理 2 比较了两种写法的 HBM 访问量[[8]](https://arxiv.org/pdf/2205.14135)：设序列长度为 $`N`$、头维度为 $`d`$、片上 SRAM 大小为 $`M`$，标准注意力需要 $`\Theta(Nd + N^2)`$ 次 HBM 访问，FlashAttention 需要 $`\Theta(N^2 d^2 / M)`$ 次。在常见的 $`d`$ 和 $`M`$ 下，FlashAttention 的 HBM 访问要少很多倍[[8]](https://arxiv.org/pdf/2205.14135)，且在一段 SRAM 大小范围内达到 IO 最优[[3]](https://arxiv.org/abs/2205.14135)。

这个式子也说明了片上容量的作用：$`M`$ 越大，分块越大，$`K, V`$ 的重读次数越少。H100 每个 SM 的共享内存最多 228 KiB，比 A100 的 164 KiB 多 39%，单个线程块最多用 227 KiB[[12]](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html)。块大小要在这个上限内同时放下 $`Q`$、$`K`$、$`V`$ 块和输出累加器。

![FlashAttention-1：S、P 留在片上，HBM 访问量和 SRAM 大小挂钩](assets/08-attention/fig-04.svg)

### 实际收益

论文报告，在 GPT-2 上，因为不再读写 $`N \times N`$ 的注意力矩阵，注意力计算提速 7.6 倍[[8]](https://arxiv.org/pdf/2205.14135)。端到端训练里，BERT-large（序列长度 512）比 MLPerf 1.1 的训练速度纪录快 15%[[3]](https://arxiv.org/abs/2205.14135)。注意不要把单个注意力算子的提速倍数直接套到整个训练作业上：除注意力外，MLP 矩阵乘、集合通信和数据加载仍占大头，评估端到端收益前要先用 profiler 摸清注意力在单步时间里的真实占比。

## 第 4 章 · FlashAttention-2：换循环顺序、改 warp 分工

FlashAttention-1 消掉了 $`S`$、$`P`$ 的往返，但离矩阵乘的效率还差得远。本章看 FlashAttention-2 找到的原因和三处改动。这一代没有用新硬件，改的全是“块怎么分、谁做什么”。

### 只到峰值的 25% 到 40%

FlashAttention-2 的论文开头就指出，FlashAttention 远不如优化过的矩阵乘快，只达到理论峰值的 25% 到 40%[[4]](https://arxiv.org/abs/2307.08691)。作者把原因归到 GPU 上线程块之间、warp 之间的工作划分不好，结果要么占用率低，要么多出不必要的共享内存读写[[4]](https://arxiv.org/abs/2307.08691)。

### 三处改动

- **减少非矩阵乘运算**。以 A100 为例，FP16/BF16 矩阵乘的理论吞吐是 312 TFLOPs/s，非矩阵乘的 FP32 运算只有 19.5 TFLOPs/s[[13]](https://arxiv.org/pdf/2307.08691)；换句话说，每个非矩阵乘 FLOP 比矩阵乘 FLOP 贵 16 倍[[13]](https://arxiv.org/pdf/2307.08691)。哪怕 softmax 占总 FLOPs 的比例很小，按 1/16 的吞吐折算成时间仍然很重。FlashAttention-2 调整算法压减这类运算，例如输出累加器不再每块都除以 $`l`$，留到循环结束统一除一次。
- **换循环顺序，按序列维并行**。原论文外层循环走 $`K`$、$`V`$ 列块，内层走 $`Q`$ 行块；FlashAttention-2 反过来，外层走 $`Q`$ 行块，内层走 $`K`$、$`V`$ 列块[[13]](https://arxiv.org/pdf/2307.08691)。外层循环沿序列长度方向彼此独立，可以直接分给不同的线程块且互不通信，在 batch 和头数较小时明显拉高 SM 占用率[[13]](https://arxiv.org/pdf/2307.08691)。
- **改 warp 分工，避开 split-K**。FlashAttention 在一个线程块内把 $`K`$、$`V`$ 分给 4 个 warp，每个 warp 算一部分，最后必须把中间结果写进共享内存、同步、再相加，这叫 split-K[[13]](https://arxiv.org/pdf/2307.08691)。FlashAttention-2 改为把 $`Q`$ 分给各个 warp，$`K`$、$`V`$ 大家共用，各 warp 算完自己那几行就结束，省掉了中间结果的共享内存读写和同步。

![FlashAttention-2：warp 改按 Q 分工，省掉中间结果的汇总](assets/08-attention/fig-05.svg)

### 结果

三处改动合起来，比 FlashAttention 快约 2 倍，在 A100 上达到理论峰值的 50% 到 73%，接近矩阵乘的效率[[4]](https://arxiv.org/abs/2307.08691)。端到端训练 GPT 类模型时，每张 A100 最高 225 TFLOPs/s，模型 FLOPs 利用率 72%[[4]](https://arxiv.org/abs/2307.08691)。

## 第 5 章 · 用 Triton 读一遍 FA2 前向

前两章讲的是算法。本章对照 Triton 官方的融合注意力教程，看第 2 到 4 章的几件事在代码里落在哪：$`Q`$ 块留在片上、$`K`$、$`V`$ 块循环读入、在线 softmax 的修正因子、causal 掩码怎么分段。Triton 的块程序模型见 GPU-07（[GPU-07｜硬件｜Triton、CUTLASS 与 CuTe DSL](./07-dsl.md)）。

### 教程的整体结构与在线 softmax 内循环

教程实现了 Tri Dao 的 FlashAttention v2 前向算法[[14]](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html)。每个程序实例负责一个 $`Q`$ 块，$`Q`$ 读进来以后全程留在片上；$`K`$、$`V`$ 块在内层函数 `_attn_fwd_inner` 里循环读入，携带输出累加器 `acc`、行和 `l_i`、行最大值 `m_i` 和 `q`[[14]](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html)。这就是第 4 章“外层走 $`Q`$ 行块、内层走 $`K, V`$ 列块”的直接落地。

进入内循环前，缩放系数先乘上 $`1 / \ln 2 \approx 1.44269504`$[[14]](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html)，之后所有指数都走硬件原生的 `exp2`（利用 $`e^x = 2^{x / \ln 2}`$）。每读进一块 $`K, V`$，在线 softmax 核心只需几行代码[[14]](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html)：

```python
# 进入循环前已将 qk_scale 乘上 1 / ln(2) = 1.44269504，循环内统一用 exp2
for start_n in range(lo, hi, BLOCK_N):
    k = tl.load(K_block_ptr)
    qk = tl.dot(q, k)                                  # S_ij = Q_i @ K_j^T
    if STAGE == 2:                                     # 仅跨对角线块需要掩码
        mask = offs_m[:, None] >= (start_n + offs_n[None, :])
        qk = qk * qk_scale + tl.where(mask, 0.0, -1.0e6)
        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        qk -= m_ij[:, None]
    else:                                              # 对角线以下全有效，跳过掩码
        m_ij = tl.maximum(m_i, tl.max(qk, 1) * qk_scale)
        qk = qk * qk_scale - m_ij[:, None]

    p = tl.math.exp2(qk)                               # 当前块未归一化权重
    alpha = tl.math.exp2(m_i - m_ij)                   # 基准换算修正因子
    l_i = l_i * alpha + tl.sum(p, 1)                   # 重缩放旧和 + 新块和
    acc = acc * alpha[:, None]                         # 同步重缩放输出累加器
    v = tl.load(V_block_ptr)
    acc = tl.dot(p.to(v.dtype), v, acc)                # P_ij @ V_j
    m_i = m_ij
```

![Triton 融合注意力：内层循环逐块做在线 softmax](assets/08-attention/fig-06.svg)

### causal 掩码：分两段走，算 FLOPs 别忘减半

causal 注意力里，$`Q`$ 块只看它前面的 $`K`$。教程把内层循环拆成两段：完全在对角线以下的块不需要掩码，直接算；跨对角线的那一块单独处理，加上掩码。代码里用 `STAGE` 参数区分，causal 时外层传 3，内层先以 1 处理非对角块、再以 2 处理对角块[[14]](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html)，省掉大部分块上的逐元素掩码判断。

顺带提一个测速口径：causal 注意力跳过了对角线以上的上三角，实际矩阵乘计算量约为完整注意力的**一半**（$`2 N^2 d \times \text{heads}`$）。如果拿完整 $`N^2`$ 的 FLOPs 除以 causal 耗时，算出来的“利用率”会凭空腰斩；对比吞吐时必须按实际执行过的块折算 FLOPs，或把 causal 与非 causal 分开汇报。

## 第 6 章 · FlashAttention-3：在 H100 上把 softmax 藏到矩阵乘后面

FlashAttention-2 在 A100 上接近矩阵乘的效率，搬到 H100 上却只剩 35%。本章看差距从哪来，以及 FlashAttention-3 用 Hopper 的哪些能力补上。TMA、warpgroup 指令和 warp 特化的写法见 GPU-06（[GPU-06｜硬件｜Tensor Core 与低精度：从 mma 到 FP8 和 FP4](./06-tensor-core.md)）和 GPU-07（[GPU-07｜硬件｜Triton、CUTLASS 与 CuTe DSL](./07-dsl.md)）。

### H100 上只有 35%

FlashAttention-3 论文指出，FlashAttention-2 在 H100 上的利用率只有 35%[[5]](https://arxiv.org/abs/2407.08608)。原因是它没有用上 Hopper 的新能力：Tensor Core 指令和 TMA 都是异步的，可以一边搬、一边算、一边做 softmax，而 FlashAttention-2 还是按顺序一步接一步走；所以在 H100 上直接沿用 FA2，换卡提速会远低于两代卡的峰值之比。

### 三项技术

论文的三项技术都建立在 Tensor Core 和 TMA 的异步性上[[5]](https://arxiv.org/abs/2407.08608)：

- **warp 特化，让搬运和计算重叠**。生产者 warp 用 TMA 读 $`K`$、$`V`$，消费者 warpgroup 做矩阵乘。TMA 发起读取后不必等别的读取完成[[15]](https://arxiv.org/pdf/2407.08608)。
- **块级矩阵乘和 softmax 交错**。softmax 里的乘加、`exp` 吞吐低，FlashAttention-3 把它们和异步的 WGMMA 矩阵乘重叠起来[[15]](https://arxiv.org/pdf/2407.08608)。论文里的 pingpong 调度，就是让一个 warpgroup 做 softmax 时，另一个 warpgroup 在做矩阵乘[[15]](https://arxiv.org/pdf/2407.08608)。
- **FP8 的块量化和非相干处理**。利用硬件的 FP8 支持，同时用块量化和非相干变换控制离群值误差；FP8 版本的数值误差比基线 FP8 注意力低 2.6 倍[[5]](https://arxiv.org/abs/2407.08608)。

![FlashAttention-3 的 pingpong：两个 warpgroup 轮流做矩阵乘和 softmax](assets/08-attention/fig-07.svg)

### 结果

在 H100 上，FlashAttention-3 比 FlashAttention-2 快 1.5 到 2.0 倍；FP16 最高 740 TFLOPs/s，利用率 75%；FP8 接近 1.2 PFLOPs/s[[5]](https://arxiv.org/abs/2407.08608)。拿 H100 SXM 的稠密 BF16 峰值核对：$`740 / 989.5 \approx 74.8\%`$，和论文的 75% 一致。

这一代的瓶颈和第 4 章不同。FlashAttention-2 处理的是同一代硬件上的工作划分；FlashAttention-3 处理的是新硬件上搬运、矩阵乘和 softmax 三者串行造成的等待。

## 第 7 章 · FlashAttention-4：Blackwell 上 Tensor Core 翻倍，exp 单元没跟上

到了 Blackwell，瓶颈又变了。本章看 FlashAttention-4 论文说的“硬件不对称扩展”：Tensor Core 吞吐翻倍，其他单元没跟上，于是 softmax 里的指数运算重新成了瓶颈。`tcgen05` 和 Tensor Memory 的指令细节见 GPU-06（[GPU-06｜硬件｜Tensor Core 与低精度：从 mma 到 FP8 和 FP4](./06-tensor-core.md)）。

### 不对称：矩阵乘快了，指数没快

论文的判断是：Blackwell 上 Tensor Core 吞吐翻倍，而共享内存带宽、指数单元等其他功能单元增长更慢，或者原地不动[[6]](https://arxiv.org/abs/2603.05451)。具体数字：B200 的 Tensor Core 每 SM 每周期 8192 次运算，是 Hopper 4096 次的两倍[[7]](https://arxiv.org/pdf/2603.05451)（由 2.25 PFLOPS 除以 1850 MHz 再除以 148 个 SM 推出）；负责 `exp` 的多功能单元 MUFU 每 SM 每周期仍是 16 次，和 Hopper 一样[[7]](https://arxiv.org/pdf/2603.05451)。矩阵乘和指数的吞吐比拉大到 $`8192 / 16 = 512:1`$，比 Hopper 时代翻了一倍。论文也提到 B300、GB300 把指数吞吐翻倍到每周期 32 次[[7]](https://arxiv.org/pdf/2603.05451)。

即便在 H100 上，MUFU 的指数耗时就已经占到矩阵乘下限的一半；到了 B200，Tensor Core 耗时减半而 MUFU 几乎不变，指数单元会直接顶到主瓶颈。运行 [`../08-attention/sim_online_softmax.py`](../08-attention/sim_online_softmax.py) 可以直接看到这笔 MUFU 时间账：

```bash
python3 ../08-attention/sim_online_softmax.py scaling \
  --seq-len 8192 --head-dim 128 --num-heads 32 --block-size 256 --gpu h100-sxm
```

```text
在线 softmax 与 MUFU exp 开销分析 (H100 SXM)
  参数：N=8192, d=128, heads=32, block_size=256
  块数：32，每 token 重缩放：31 次
  总 exp 计算量：2.156 GExp（主 softmax 2.147 G + 重缩放 8.13 M）
  MUFU 峰值吞吐：3865.0 GExp/s（132 SM × 16 exp/cyc × 1.83 GHz）
  MUFU 纯 exp 耗时下限：557.7 μs（0.56 ms）
  对比 Tensor Core 矩阵乘下限（989 TFLOPS）：1111.7 μs（exp/GEMM = 50.2%）
```

如果把参数里的 `--gpu` 换成 `b200`，Tensor Core 矩阵乘下限跌到约 489 μs，而 MUFU 纯 `exp` 耗时仍在 492 μs——也就是说，不做软硬协同优化，光是算 `exp` 就会把 Tensor Core 全部堵死。这也是换到 B200 后不能指望注意力随 Tensor Core 一起翻倍的原因。

### 三项技术

FlashAttention-4 针对这些新瓶颈做了三件事[[6]](https://arxiv.org/abs/2603.05451)：

- **重新设计流水**。利用完全异步的 MMA 和更大的块，让 Tensor Core、softmax 和访存尽量重叠。
- **减少非矩阵乘运算**。一部分 `exp` 改在 FMA 单元上用多项式近似计算，和 MUFU 并行，抬高总指数吞吐[[7]](https://arxiv.org/pdf/2603.05451)；再加上条件重缩放，最大值变化不大时跳过不必要的重缩放[[7]](https://arxiv.org/pdf/2603.05451)。这是第 2 章重缩放开销在新硬件上的再次优化。
- **反向减少共享内存流量**。用 Tensor Memory 和两个 CTA 协作的 MMA 模式，减少共享内存读写和原子加（第 8 章）。

![Blackwell 的不对称：Tensor Core 翻倍，指数单元原地不动](assets/08-attention/fig-08.svg)

### 结果

B200 上 BF16 最高 1613 TFLOPs/s，利用率 71%；比 cuDNN 9.13 最多快 1.3 倍，比 Triton 快 2.7 倍[[6]](https://arxiv.org/abs/2603.05451)。用论文给的 2.25 PFLOPS 核对：$`1613 / 2250 \approx 71.7\%`$，和 71% 一致。实现上，FlashAttention-4 全部用 Python 里的 CuTe-DSL 写成，编译时间比传统 C++ 模板写法快 20 到 30 倍[[6]](https://arxiv.org/abs/2603.05451)，这正是 GPU-07 第 5 章讲的那条路。

## 第 8 章 · 反向传播：不存 P，按块重算

前向消掉了 $`S`$ 和 $`P`$ 的 HBM 往返，训练还要反向。标准实现会把前向的 $`P`$ 存下来留给反向用，那一份 $`N \times N`$ 的矩阵又把第 1 章的流量带了回来。本章看 FlashAttention 系列怎么处理反向：存什么、重算什么、怎么分工，以及反向特有的确定性问题。

### 存每行一个统计量，反向时重算 S 和 P

FlashAttention 的做法是前向只存输出 $`O`$ 和 softmax 的归一化因子，反向时用它们在片上快速重算注意力[[8]](https://arxiv.org/pdf/2205.14135)。论文把这看成一种选择性的梯度检查点[[8]](https://arxiv.org/pdf/2205.14135)：只对注意力这一个算子丢弃中间结果，换来多做一次矩阵乘。

有人看到反向重算了注意力，担心这是“拿时间换显存”、会拖慢训练，于是为了“省重算”关掉融合注意力，结果显存暴涨、速度反而更慢。拿第 1 章的例子一算就清楚：$`S`$ 和 $`P`$ 每头有 $`8192 \times 8192`$ 个元素，BF16 一层约 4.29 GB；改成每行存一个归一化因子后，存储缩小正好 8192 倍（等于序列长度 $`N`$）。代价是反向多算一遍 $`QK^{\top}`$ 和 softmax，但按第 1 章的账，搬一遍 $`S`$、$`P`$ 的时间是算一遍的 4.6 倍，重算比存显存再读回便宜得多。

![反向：不存 P，存每行一个统计量，再按块重算](assets/08-attention/fig-09.svg)

### 反向的工作划分

反向要算 $`dQ`$、$`dK`$、$`dV`$ 三个梯度。以 $`dQ`$ 为例，它是每个 $`K/V`$ 块贡献之和；如果按 $`K/V`$ 块分给不同的线程块并行，每个线程块只算出 $`dQ`$ 的一部分，最后还要把各部分加起来。这类跨块累加就是反向比前向难写快的地方。

FlashAttention-2 在反向里同样按 warp 划分避开 split-K[[13]](https://arxiv.org/pdf/2307.08691)，理由和第 4 章前向一样：split-K 要求各 warp 把中间结果写到共享内存、同步、再相加，效率低[[13]](https://arxiv.org/pdf/2307.08691)。FlashAttention-4 在 Blackwell 上继续减少这类开销：反向用 Tensor Memory 存放更多中间结果，减少共享内存流量[[7]](https://arxiv.org/pdf/2603.05451)，并用 2-CTA 的 MMA 模式减少共享内存流量和原子加[[6]](https://arxiv.org/abs/2603.05451)。

### 确定性：同样的输入，梯度可能差最后几位

跨块累加的顺序如果不固定，浮点加法的结果就会有微小差别。PyTorch 的 SDPA 文档写明，在 CUDA 上用 cuDNN 时，这个算子可能为了性能选择非确定性的算法；需要确定性时可以设置 `torch.backends.cudnn.deterministic = True`，可能有性能代价[[10]](https://docs.pytorch.org/docs/main/generated/torch.nn.functional.scaled_dot_product_attention.html)。做 loss 曲线逐位对比、复现训练问题时，先把这个开关定下来，再比较两次运行。

## 第 9 章 · Decode：查询只有一行时，靠切 KV 喂满 GPU

前面几章都是训练和 prefill 的场景，查询和键值一样长。推理生成时，每一步只为一个新 token 算注意力，瓶颈变了。本章先算 decode 注意力的账，再看 Flash-Decoding 怎么把并行度找回来。KV cache 的分页管理和推理引擎的调度见 GPU-23（[GPU-23｜LLM｜推理系统：KV cache、PagedAttention 与 PD 分离](./23-inference.md)）。

### decode 注意力的账：每字节只做一次运算

推理时查询长度通常是 1[[9]](https://crfm.stanford.edu/2023/10/12/flashdecoding.html)。沿用第 1 章的例子，上下文 8192 个 token，32 个头，$`d = 128`$，BF16，假设 32 个头各有自己的 $`K`$、$`V`$：

- **要读的字节**：一层的 $`K`$ 和 $`V`$ 共 $`2 \times 8192 \times 128 \times 32 \times 2\;\text{B} \approx 134.2\;\text{MB}`$。
- **要做的运算**：$`QK^{\top}`$ 和 $`PV`$ 两次矩阵向量乘，共 $`4 \times 8192 \times 128 \times 32 \approx 134.2\;\text{MFLOP}`$。

算术强度只有 $`1\;\text{FLOP/B}`$。H100 稠密 BF16 峰值和 HBM 带宽之比是 $`989.5 / 3.35 \approx 295\;\text{FLOP/B}`$，decode 注意力离这个拐点差了两个数量级，是纯粹的访存受限。它的天花板就是把 KV 读完的时间：$`134.2\;\text{MB} / 3.35\;\text{TB/s} \approx 40.1\;\mu\text{s}`$。因此衡量 decode 注意力只能看有效带宽占比，盯着算力利用率去调计算纯属走错方向。

### FlashAttention 在 decode 时喂不满 GPU

训练时 FlashAttention 沿 batch 和查询长度两个维度并行[[9]](https://crfm.stanford.edu/2023/10/12/flashdecoding.html)。decode 时查询长度是 1，只要 batch 小于 SM 数（A100 是 108 个），GPU 就用不满；batch 为 1 时，FlashAttention 用到的 GPU 不到 1%[[9]](https://crfm.stanford.edu/2023/10/12/flashdecoding.html)。读 KV 的线程块太少，连 HBM 带宽都跑不满。

上下文变长、batch 变大，注意力在推理中的比重都会上升：要读的 KV 随 batch 增长，而模型其余权重矩阵要读的字节只取决于模型大小[[9]](https://crfm.stanford.edu/2023/10/12/flashdecoding.html)。

![Flash-Decoding：查询只有一行时，沿 KV 切块把 SM 喂满](assets/08-attention/fig-10.svg)

### Flash-Decoding：沿 KV 再切一刀

Flash-Decoding 分三步把 SM 喂满[[9]](https://crfm.stanford.edu/2023/10/12/flashdecoding.html)：

- 把 $`K`$、$`V`$ 切成更小的块。这些块只是完整张量的视图，不触发 GPU 拷贝[[9]](https://crfm.stanford.edu/2023/10/12/flashdecoding.html)。
- 每个块和查询并行地算注意力，直接复用 FlashAttention；每个块每行额外写出一个标量——局部注意力的 log-sum-exp[[9]](https://crfm.stanford.edu/2023/10/12/flashdecoding.html)。
- 第二个 kernel 用这些 log-sum-exp 对所有块做归约，得出最终输出。

第三步就是第 2 章在线 softmax 的重缩放，只是从块内搬到了块间：各块的局部最大值和局部和不同，按 log-sum-exp 换算到同一基准再相加。对超长序列，Flash-Decoding 让生成最多快 8 倍[[9]](https://crfm.stanford.edu/2023/10/12/flashdecoding.html)。

## 第 10 章 · 选哪个注意力 kernel：SDPA、FlexAttention 与专用实现

前面七章讲的是 kernel 内部怎么写快。多数团队并不自己写注意力 kernel，而是在现成的里面选一个。本章讲 PyTorch 的两个入口：SDPA 在几个融合后端之间自动挑选，FlexAttention 把注意力变体编译成融合 kernel；最后给一张按场景选型的表。

### SDPA：自动挑后端，挑不上会静默退回

PyTorch 的 `scaled_dot_product_attention` 支持 FlashAttention-2、Memory-Efficient Attention 以及 C++ 参考版本等后端[[10]](https://docs.pytorch.org/docs/main/generated/torch.nn.functional.scaled_dot_product_attention.html)，可以用 `torch.backends.cuda.enable_flash_sdp()` 这类开关全局启停。

上线时最容易踩的坑，是以为调用了 SDPA 就一定走了 FlashAttention：每个融合 kernel 都有输入限制（数据类型、头维度、掩码形式等），一旦换了头维度或加了自定义掩码超出范围，SDPA 会静默切回 C++ 路径，第 1 章的 $`N \times N`$ 流量与显存瞬间回来[[10]](https://docs.pytorch.org/docs/main/generated/torch.nn.functional.scaled_dot_product_attention.html)。正确做法是在上线验证和每次升级框架/驱动后，用 `sdpa_kernel` 显式锁定融合后端，让不满足条件的情况直接打印原因；若是自定义掩码或位置偏置，则转用 FlexAttention：

```python
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

# 1. 锁定融合后端，防止静默退回 C++ 参考实现
with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
    out = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)

# 2. FlexAttention：用 mask_mod 跳过整块遮罩，用 score_mod 即时计算位置偏置（不物化 N×N）
def causal_sliding_mask(b, h, q_idx, kv_idx):
    return (q_idx >= kv_idx) & (q_idx - kv_idx <= 4096)

def alibi_score_mod(score, b, h, q_idx, kv_idx):
    return score - (q_idx - kv_idx) * (0.5 ** (h + 1))

block_mask = create_block_mask(causal_sliding_mask, B=None, H=None, Q_LEN=8192, KV_LEN=8192)
compiled_flex = torch.compile(flex_attention)
out_flex = compiled_flex(q, k, v, score_mod=alibi_score_mod, block_mask=block_mask)
```

### FlexAttention：变体写成几行 Python，编译成融合 kernel

因果、滑动窗口、ALiBi、文档掩码、软截断，注意力的变体很多，还经常要组合。现成的优化 kernel 不支持某个变体时，只能退回慢的写法，还容易显存溢出[[11]](https://pytorch.org/blog/flexattention/)。FlexAttention 提供两个钩子：

- **score_mod**：在 softmax 之前改注意力分数[[11]](https://pytorch.org/blog/flexattention/)。比如相对位置偏置，分数加上 `q_idx - kv_idx`，在 kernel 里即时算，不需要物化 $`N \times N`$ 的张量[[11]](https://pytorch.org/blog/flexattention/)。
- **mask_mod**：传给 `create_block_mask` 生成 `BlockMask`，FlexAttention 用它跳过整块被遮住的部分[[11]](https://pytorch.org/blog/flexattention/)。做掩码时推荐用 `mask_mod` 和 `create_block_mask`，比用 `score_mod` 写掩码更快[[11]](https://pytorch.org/blog/flexattention/)。

这些函数经 `torch.compile` 降成一个融合的 FlashAttention 式 kernel，反向也自动生成[[11]](https://pytorch.org/blog/flexattention/)。代价是通用性带来的一点性能损失：PyTorch 博客在 A100 上对比因果注意力，FlexAttention 前向达到 FlashAttention-2 的 90%，反向 85%[[11]](https://pytorch.org/blog/flexattention/)。

![选注意力 kernel：先确认实际跑的是谁，再按场景换](assets/08-attention/fig-11.svg)

### 按场景选

| 场景 | 先试 | 要核对的 |
|---|---|---|
| 标准因果注意力，求省事 | SDPA，用 `sdpa_kernel` 锁定融合后端 | 有没有退回 C++ 版本的警告 |
| H100 上训练，追求利用率 | FlashAttention-3（第 6 章） | 数据类型和头维度在支持范围内，实测利用率 |
| B200 上训练 | FlashAttention-4 或 cuDNN（第 7 章） | 两者在目标形状上的实测对比 |
| 自定义掩码或位置偏置 | FlexAttention 的 `mask_mod` 和 `score_mod` | 和最快 kernel 的差距、编译时间 |
| 推理 decode | 支持沿 KV 切分的 decode kernel（第 9 章） | 达到的带宽占 HBM 带宽的比例 |
| 需要逐位复现 | 打开确定性开关（第 8 章） | 性能代价 |

## 第 11 章 · 上线前核对清单、代码练习与自测

把前十章的算力/流量账、在线 softmax、硬件代际匹配、反向与 decode 选型收束成一张上线前核对清单，并用配套 CPU 模拟器动手核对每一条关键曲线。

### 核对清单

| 检查项 | 怎样查 | 通过的标志 |
|---|---|---|
| 算清目标形状的下限 | 按 $`4 N^2 d \cdot \text{heads}`$（causal 减半）算 FLOPs 除以稠密峰值，同时算 $`S, P`$ 字节数（第 1 章） | 有一张写明口径的账：稠密还是稀疏、哪种精度 |
| 实际跑的是融合 kernel | 用 `sdpa_kernel` 锁定融合后端，看有没有警告；profiler 里看 kernel 名（第 10 章） | 没有退回 C++ 版本，kernel 名和预期一致 |
| 实现与硬件代际匹配 | H100 上不沿用只针对 A100 的实现，B200 上对比 FlashAttention-4 和 cuDNN（第 6、7 章） | 实测利用率接近该代论文报告的水平 |
| 反向没有存 $`P`$ | 对比融合与非融合写法的峰值显存（第 8 章） | 注意力的激活显存随 $`N`$ 线性增长 |
| 确定性需求已定 | 需要逐位复现时设置 `cudnn.deterministic`（第 8 章） | 两次运行梯度一致，性能代价有记录 |
| decode 用带宽衡量 | KV 字节数除以 kernel 时间，和 HBM 带宽比（第 9 章） | 小 batch、长上下文时带宽仍接近 HBM 带宽 |
| 自定义变体没有物化 $`N \times N`$ | 用 FlexAttention 的 `mask_mod` 和 `score_mod` 表达，看显存（第 10 章） | 显存不随 $`N^2`$ 增长，速度和最快 kernel 的差距有记录 |

### 代码练习

进入 [`../08-attention/`](../08-attention/)，以下 CPU 练习只需 Python 3.9+ 标准库即可直接运行：

1. **核算标准三段式 vs FA2 的流量与因果掩码折半**：运行 `python3 sim_attn.py savings --seq-len 8192 --head-dim 128 --num-heads 32 --block-size 256 --gpu h100-sxm`，再追加 `--causal` 参数重跑，观察总 FLOPs 从 1.100 TFLOP 减半为 0.550 TFLOP、FA2 分块读入量如何同步下降，以及 `python3 sim_attn.py benchmarks` 汇总的 FA1–FA4 公开实测。
2. **对比 H100 与 B200 的 MUFU `exp` 瓶颈**：分别用 `--gpu h100-sxm` 和 `--gpu b200` 运行 `python3 sim_online_softmax.py scaling --seq-len 8192 --head-dim 128 --num-heads 32 --block-size 256`，观察 H100 上 `exp/GEMM` 为 50.2%、而到了 B200 上由于 Tensor Core 翻倍而 MUFU 仍为 16 exp/cycle/SM，`exp` 耗时直接追平甚至超过矩阵乘下限。
3. **验证真实 SMEM 约束下的块大小与 IO 下界**：运行 `python3 sim_online_softmax.py blocks --gpu h100-sxm`（227 KiB opt-in）对比 `--gpu a100-sxm`（163 KiB opt-in），再运行 `python3 sim_online_softmax.py io-lower --gpu h100-sxm`，区分绝对输入输出下限 $`4Nd`$（0.27 GB）、FA1 渐近量级 $`\Theta(N^2 d^2 / M)`$（0.61 GB）与 FA2 分块实算流量（4.43 GB）。
4. **运行全部单元测试**：执行 `python3 test_attn.py`，确认 7 个单元测试全部通过（含在线 softmax 与标准三遍 softmax 的逐元素数值等价验证）。

### 自测题

**1. $`N = 8192`$、$`d = 128`$、32 个头，标准注意力的时间主要花在哪？**

答：计算下限约 1.11 ms；$`S`$、$`P`$ 各写一次读一次，约 17.2 GB（总流量 17.45 GB），按 3.35 TB/s 约 5.13 ms（总 5.21 ms），是计算的 4.6 倍[[1]](https://www.nvidia.com/en-us/data-center/h100/)。时间主要花在搬中间矩阵上。

**2. 在线 softmax 的修正因子是什么，为什么需要它？**

答：$`\exp(m - m')`$。读到新块时最大值可能变大，已累加的指数和与输出要换到新的基准才能继续相加；Triton 教程里写作 `alpha = exp2(m_i - m_ij)`[[14]](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html)。

**3. FlashAttention-2 比 FlashAttention-1 快在哪？**

答：工作划分。减少非矩阵乘运算，外层循环改走 $`Q`$ 块并在序列维上并行，warp 按 $`Q`$ 分工避开 split-K；A100 上从 25% 到 40% 提到 50% 到 73%[[4]](https://arxiv.org/abs/2307.08691)。

**4. FlashAttention-2 在 H100 上只有 35%，FlashAttention-3 做了什么？**

答：用 warp 特化让 TMA 搬运和矩阵乘重叠，用 pingpong 把一个 warpgroup 的 softmax 藏在另一个的矩阵乘后面，再加 FP8 块量化；FP16 到 740 TFLOPs/s、75%[[5]](https://arxiv.org/abs/2407.08608)。

**5. 为什么 B200 上注意力的瓶颈又回到了 softmax？**

答：Tensor Core 每 SM 每周期 8192 次运算，是 Hopper 的两倍，负责 `exp` 的 MUFU 仍是 16 次[[7]](https://arxiv.org/pdf/2603.05451)。FlashAttention-4 用 FMA 多项式模拟一部分 `exp`，并跳过不必要的重缩放。

**6. decode 时 batch 为 1，FlashAttention 为什么用不满 GPU，怎么办？**

答：它沿 batch 和查询长度并行，decode 时查询长度是 1，batch 小于 SM 数就用不满，batch 为 1 时不到 1%[[9]](https://crfm.stanford.edu/2023/10/12/flashdecoding.html)。Flash-Decoding 沿 KV 切块并行，每块多写一个 log-sum-exp，再归约。

### 下一步

到这里，硬件篇讲完了单个 kernel 怎么把 GPU 用满。接下来进入系统层：kernel 要跑起来，先要驱动、CUDA 版本和容器彼此兼容；GPU 出了硬件故障，驱动会用 Xid 报出来。GPU-09（[GPU-09｜系统｜驱动、CUDA 兼容与 Xid](./09-driver.md)）讲驱动、CUDA 兼容和 Xid。

## 参考文献

按正文首次引用顺序编号，资料截至 2026 年 11 月中。

[1] NVIDIA. H100 Tensor Core GPU [www.nvidia.com/en-us/data-center/h100/](https://www.nvidia.com/en-us/data-center/h100/)

[2] Milakov, Gimelshein. Online normalizer calculation for softmax. arXiv:1805.02867 [arxiv.org/abs/1805.02867](https://arxiv.org/abs/1805.02867)

[3] Dao et al. FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness. arXiv:2205.14135 [arxiv.org/abs/2205.14135](https://arxiv.org/abs/2205.14135)

[4] Dao. FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning. arXiv:2307.08691 [arxiv.org/abs/2307.08691](https://arxiv.org/abs/2307.08691)

[5] Shah et al. FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision. arXiv:2407.08608 [arxiv.org/abs/2407.08608](https://arxiv.org/abs/2407.08608)

[6] Zadouri et al. FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling. arXiv:2603.05451 [arxiv.org/abs/2603.05451](https://arxiv.org/abs/2603.05451)

[7] Zadouri et al. FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling（全文 PDF） [arxiv.org/pdf/2603.05451](https://arxiv.org/pdf/2603.05451)

[8] Dao et al. FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness（全文 PDF） [arxiv.org/pdf/2205.14135](https://arxiv.org/pdf/2205.14135)

[9] Stanford CRFM. Flash-Decoding for long-context inference (2023) [crfm.stanford.edu/2023/10/12/flashdecoding.html](https://crfm.stanford.edu/2023/10/12/flashdecoding.html)

[10] PyTorch. torch.nn.functional.scaled_dot_product_attention [docs.pytorch.org/docs/main/generated/torch.nn.functional.scaled_dot_product_attention.html](https://docs.pytorch.org/docs/main/generated/torch.nn.functional.scaled_dot_product_attention.html)

[11] PyTorch Blog. FlexAttention: The Flexibility of PyTorch with the Performance of FlashAttention [pytorch.org/blog/flexattention/](https://pytorch.org/blog/flexattention/)

[12] NVIDIA. Hopper Tuning Guide [docs.nvidia.com/cuda/hopper-tuning-guide/index.html](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html)

[13] Dao. FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning（全文 PDF） [arxiv.org/pdf/2307.08691](https://arxiv.org/pdf/2307.08691)

[14] Triton. Tutorial: Fused Attention [triton-lang.org/main/getting-started/tutorials/06-fused-attention.html](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html)

[15] Shah et al. FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision（全文 PDF） [arxiv.org/pdf/2407.08608](https://arxiv.org/pdf/2407.08608)

---

[在 Colab 里跑本章 CPU 练习](https://colab.research.google.com/github/zyaochen/zero-to-gpu/blob/main/colab/08-attention.ipynb) · 上一章：[GPU-07｜硬件｜Triton、CUTLASS 与 CuTe DSL](./07-dsl.md) · [目录](./README.md) · 下一章：[GPU-09｜系统｜驱动、CUDA 兼容与 Xid](./09-driver.md)
