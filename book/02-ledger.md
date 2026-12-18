# GPU-02｜硬件｜性能账本：Roofline、算术强度与三类瓶颈

> 🎯 **这篇文档解决什么问题**：优化前先要知道还能快多少。一个 kernel 跑了 200 微秒，是已经贴着硬件上限，还是只用了一成算力？要靠一本账来回答：运算量有多少，搬运字节数多少，这张卡每秒能算多少、能搬多少。本篇从 Roofline 模型讲起，教你给逐元素、归一化、矩阵乘、注意力这些常见算子算强度，测出本机实际的两根线，用开销、带宽、算力三类瓶颈给实测时间归类。读完应当能在写代码前估出算子的时间下限，拿到 profile 后说清它卡在哪一类、该往哪个方向改。
>
> **使用方式**：第 1、2 章讲记账方法；第 3 章把纸面的线换成实测的线；第 4、5 章是全篇重点，讲如何判瓶颈、融合为什么有效；第 6 章用 `ncu` 验证；第 7、8 章分别算 LLM 推理和训练的账；第 9 章讲这本账在哪些地方会骗人；第 10 章重算 Blackwell 各精度拐点；第 11 章是核对清单、代码练习与自测题。
>
> **代码**：配套目录 [`../02-ledger/`](../02-ledger/) 包含 [`sim_roofline.py`](../02-ledger/sim_roofline.py)（拐点、算子强度、GEMM 分块、decode 扫 batch、注意力与 MFU 计算器）、[`sim_regime.py`](../02-ledger/sim_regime.py)（batch 翻倍判瓶颈、算子融合流量账、kernel 启动开销占比）和 [`test_roofline.py`](../02-ledger/test_roofline.py)（11 个单元测试，纯 Python 标准库可直接在 CPU 运行），以及 [`gpu_mamf.py`](../02-ledger/gpu_mamf.py)、[`gpu_regimes.py`](../02-ledger/gpu_regimes.py) 和 [`ncu_roofline.sh`](../02-ledger/ncu_roofline.sh)（需要 Ampere 及以上 GPU 和 PyTorch 2.x）。

**主线位置**：GPU-01（[GPU-01｜硬件｜GPU 架构：SM、存储层级与延迟隐藏](./01-arch.md)）讲 SM 上驻留的 warp 不够多时访存延迟藏不住；本篇处理的等待是**建坐标**：给每个 kernel 和每个训练步算出理论时间，判断等待落在算力、带宽还是固定开销。同时首次给出全系列的时间账记号（$`T_{\text{compute}}`$、$`W_{\text{mem}}`$、$`W_{\text{host}}`$、$`W_{\text{comm}}`$、$`W_{\text{idle}}`$）和四把尺子（GPU-Util、SM Activity、Tensor Core Active、MFU/HFU）；读完后瓶颈会转到 [GPU-03｜硬件｜CUDA 编程模型：线程层级、stream 与编译链](./03-cuda.md)，由它讲主机与设备如何互相等待。

本篇的核心观点是**不测不知**。一个跑了 200 微秒的 kernel，到底是达到了硬件的 80% 利用率，还是只用了 10% 算力，两种情况下的改进策略完全不同。Williams 等人[[1]](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.html) 定义的 Roofline 模型提供了一套硬约束：给定运算量和搬运字节数，任何 GPU 上的执行时间都不可能比「运算量 ÷ 峰值算力」和「字节数 ÷ 峰值带宽」中的较大者更短。建立这套账本是后续所有优化的前提；判断错了瓶颈，优化方向就会适得其反。Horace He[[2]](https://horace.io/brrr_intro.html) 的案例表明，把 4 个逐元素算子融合不仅要算能省多少字节，还要确认融合后仍卡在带宽还是已经跨到算力，才能决定下一步往哪走。

## 导读 · 先给结论

1. **时间下限只由两个数决定**。运算量除以算力峰值，字节数除以显存带宽，取较大的那个就是下限，两项完全不重叠时是二者之和，所以下限和上限最多差 2 倍。[[1]](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.html)[[3]](https://docs.nvidia.com/deeplearning/performance/dl-performance-gpu-background/index.html)[[4]](https://jax-ml.github.io/scaling-book/)
2. **拐点是一张卡最重要的比值**。H100 SXM 的 BF16 稠密峰值 989 TFLOPS、显存带宽 3.35 TB/s，拐点约 295 FLOP/字节。算子的算术强度低于它就受带宽限制，高于它才有机会吃满 Tensor Core。[[5]](https://www.nvidia.com/en-us/data-center/h100/)[[4]](https://jax-ml.github.io/scaling-book/)
3. **深度学习里大部分算子都在拐点左边**。ReLU 的强度是 0.25，LayerNorm 不到 10，batch 为 1 的线性层约为 1。BERT 训练里矩阵乘占 99.8% 的运算量，只占 61% 的时间，剩下近四成花在几乎不算东西的归一化和逐元素算子上。[[3]](https://docs.nvidia.com/deeplearning/performance/dl-performance-gpu-background/index.html)[[6]](https://arxiv.org/abs/2007.00072)
4. **厂商峰值要打折**。H100 SXM 上实测矩阵乘最好跑到 853 TFLOPS，持续负载下 786，分别是峰值的 86% 和 79%；B200 是 77% 和 64%。拐点要用实测值重算。[[7]](https://github.com/stas00/ml-engineering/blob/master/compute/accelerator/README.md)
5. **先判瓶颈再动手**。batch 翻倍时间只涨一成左右是开销受限，药是 CUDA Graph 和编译；带宽受限的药是融合和降精度；算力受限才轮到 Tensor Core 和低精度格式。[[2]](https://horace.io/brrr_intro.html)
6. **LLM 里算术强度差异最大**。prefill（序列很长）落在拐点右侧，decode（每次只生成 1 token）落在拐点极左侧；训练需要同时考虑参数梯度、激活重算和通信的额外字节。[[8]](https://arxiv.org/abs/2211.05102)[[9]](https://arxiv.org/abs/2204.02311)
7. **分层 Roofline 区分 HBM 与片上瓶颈**。全局 Roofline 以 HBM 为界，片上 Roofline 以 L2 和共享内存为界，不同层级对应的优化手段截然不同。[[10]](https://arxiv.org/abs/2009.05257)

![H100 SXM 屋顶线：拐点左侧等带宽，右侧才拼算力](assets/02-ledger/fig-01.svg)

**与系列其他文档的分工**：GPU-00（[GPU-00｜索引｜从 0 开始 GPU 优化：路线、章节与练习](./README.md)）给出全系列的路线图；GPU-01 讲 SM 和缓存层级；本篇给出算账的工具和方法，作为后续所有章节的统一尺度。GPU-03～08 深挖 L1 内的各项等待，每篇找到一个具体的消除手段；GPU-09～12 处理主机与驱动的延迟；GPU-14 讲怎么用 profiling 工具读这本账；GPU-16 定下单机验收的基线，后续集群与 LLM 层的所有等待都以此为参照。

## 第 1 章 · 在等什么：时间账的坐标系

### 1.1 一条折线隐藏的两个维度

一个 kernel 的运行时间 $`T`$ 来自两项竞争：计算需要多久、搬运需要多久，取二者之和（完全不能重叠）或较大者（完全重叠）。Roofline 模型把高维的性能投影到二维平面上：横轴是算术强度 $`I = F / B`$（每搬运 1 字节数据做多少次浮点运算），纵轴是可达吞吐 $`\text{Perf} = F / t`$，折点的位置由峰值算力 $`P`$ 和峰值带宽 $`W`$ 共同决定[[1]](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.html)：

$$
\text{Perf}(I) \le \min(P,\; W \cdot I), \qquad I_{\text{ridge}} = \frac{P}{W}
$$

画在对数坐标系上，拐点左侧（$`I < P/W`$）是一条斜率为 1 的斜线，高度等于 $`W \cdot I`$；拐点右侧（$`I > P/W`$）是一条高度为 $`P`$ 的水平线。再加上与计算量和字节数无关的固定启动开销，所有 kernel 的执行时间都落入三类制约：受 HBM 带宽制约、受算力制约，或者受固定开销制约。

从端到端视角，全系列统一使用如下时间账：

$$
T = T_{\text{compute}} + W_{\text{mem}} + W_{\text{host}} + W_{\text{comm}} + W_{\text{idle}}
$$

「暴露的」是关键词：被重叠藏到计算后面的等待不计入关键路径。$`T_{\text{compute}}`$ 是有效计算时间（理想下限为 $`F / P`$）；$`W_{\text{mem}}`$ 是 SM 等 HBM 的访存等待；$`W_{\text{host}}`$ 是主机与驱动侧等待（PCIe、显存分配、kernel 发射）；$`W_{\text{comm}}`$ 是卡间或网络通信等待；$`W_{\text{idle}}`$ 是硬件空转（等调度或尾波）。本章聚焦单个 kernel 内部的 $`T_{\text{compute}}`$ 与 $`W_{\text{mem}}`$。

**四把尺子（GPU-02 首次定义，后续章节直接沿用名称）**：

- **GPU-Util**：采样窗口内是否有任意 kernel 在跑。采样周期通常为几十到上百毫秒，只要窗口内有一瞬间在跑哪怕只占 1 个 SM 的 kernel，也会显示 100%，不能拿它当饱和度。
- **SM Activity**：实际有多少 SM 和 warp 在干活。
- **Tensor Core Active / DRAM Active**：矩阵计算单元和 HBM 带宽分别是否喂饱。
- **MFU / HFU 与 tokens/s**：端到端有效产出。

### 1.2 Roofline 为什么有两条线

任何计算都需要运算和搬运两个动作。对于算术强度为 $`I = F / B`$ 的计算，理论时间下限为：

$$
T_{\min} = \max\!\left(\frac{F}{P},\; \frac{B}{W}\right)
$$

当 $`I < P / W`$ 时由带宽项 $`B / W`$ 主导；当 $`I > P / W`$ 时才由算力项 $`F / P`$ 主导[[3]](https://docs.nvidia.com/deeplearning/performance/dl-performance-gpu-background/index.html)。

H100 SXM 的 BF16 稠密峰值是 989 TFLOPS，HBM3 带宽 3.35 TB/s，理论拐点 $`989 / 3.35 \approx 295\;\text{FLOP/B}`$。同一张卡的 FP32 非 Tensor Core 峰值只有 67 TFLOPS，对应拐点则是 $`67 / 3.35 \approx 20\;\text{FLOP/B}`$[[5]](https://www.nvidia.com/en-us/data-center/h100/)。

厂商数字都是理论峰值，持续负载下会打折：H100 上 BF16 矩阵乘短时最好跑到 853 TFLOPS（86% 峰值），持续满载 786 TFLOPS（79%）。按持续值和九成带宽算出的「实测拐点」约为 261 FLOP/B，与理论拐点 295 相差约一成。优化前先在本机用 `gpu_mamf.py` 测出实测矩阵乘吞吐和实测拷贝带宽，两数相除就得到本机真正的拐点。

### 1.3 算术强度与三类等待

通过代数化简写出 kernel 的 $`F`$ 和 $`B`$，算出 $`I = F/B`$，就能在 Roofline 上找到位置：$`I < P/W`$ 卡带宽，$`I > P/W`$ 卡算力，在拐点附近两项相当。

Roofline 平面之外还有第三类等待——**固定开销**（kernel launch 延迟、显存分配、PCIe 握手），它只和「发起多少次操作」有关，和 $`F`$、$`B`$ 无关。数据量很小时，一个 5 微秒的 launch 开销就比搬运和计算本身还长。三类瓶颈的改法截然不同：开销受限靠减少 kernel 数（融合、编译、CUDA Graph）；带宽受限靠减少搬运字节（融合、降精度、改分块）；算力受限才去提升计算密度（Tensor Core、更低精度格式）[[3]](https://docs.nvidia.com/deeplearning/performance/dl-performance-gpu-background/index.html)。

衡量开销可以直接看 `nsys` 时间线上相邻 kernel 之间的间隙。若一步有 50 个 kernel、每个间隙 1 微秒，累计 50 微秒而整步只跑 100 微秒，一半时间都丢在了 $`W_{\text{host}}`$ 里。只要 $`W_{\text{host}} / (T_{\text{compute}} + W_{\text{mem}}) > 10\%`$，就值得优先消开销。

### 1.4 时间账的使用场景

给定一个模型、一张卡和一个 batch，先估算全步的 $`F`$（绝大部分来自矩阵乘）和 $`B`$（需要经过显存的读写字节以及暴露的通信字节），分别除以峰值算力和峰值带宽，取较大者即为最乐观下限[[4]](https://jax-ml.github.io/scaling-book/)。实测远慢于下限时，要么漏算了某项搬运，要么优化方向瞄错了瓶颈。

带宽受限的 kernel 同样有大幅加速空间——通过降精度（例如 4-bit 权重让搬运字节减半、强度翻倍）、算子融合或缓存友好的分块来压低 $`B`$。优化的目标也不是让每个算子都贴近算力峰值（例如 LLM decode 单 token 线性层的强度天然在 1 左右），而是消掉一切不在硬件下限里的额外等待。时间账本身不含 profile 实测，容易漏算中间结果回写或通信未重叠，第 9 章会逐项拆解这些盲区。

## 第 2 章 · 常见算子的强度与分块

建账的第一步是认清常见算子的算术强度。它们横跨四个数量级——从 0.25 FLOP/B 的逐元素操作到 1365 FLOP/B 的大矩阵乘，决定了各自落在 Roofline 的哪一侧。

### 2.1 逐元素与归一化：内存密集的极端

ReLU、GELU、LayerNorm、Dropout 计算极轻，几乎全在搬数据。一个 64M 元素的 BF16 ReLU 做 64M 次比较，搬运 256 MiB（每元素读 2 字节、写 2 字节），算术强度约 0.25 FLOP/B。对比 H100 295 FLOP/B 的拐点[[3]](https://docs.nvidia.com/deeplearning/performance/dl-performance-gpu-background/index.html)，它连拐点的千分之一都不到，完全受 HBM 带宽制约。LayerNorm 对 $`8192 \times 8192`$ 矩阵按行算均值和方差，每元素同样只做屈指可数的几次运算，强度在 1 FLOP/B 量级，仍不到拐点的 1%。

按九成有效带宽 3.02 TB/s 估算[[3]](https://docs.nvidia.com/deeplearning/performance/dl-performance-gpu-background/index.html)，256 MiB 的理论搬运下限约 85 µs，算力利用率连峰值的 0.1% 都不到。单个逐元素算子本身没有太多可抠之处，真正的优化空间在**融合**：LayerNorm → 线性层 → GELU 串联时，分开跑会让中间张量反复落地 HBM，总流量翻数倍；融合成一个 kernel 后中间结果留在寄存器或共享内存，直接省掉显存往返（前提是不触发寄存器溢出）。

### 2.2 矩阵乘：从左边到右边的跨越

对 $`C = A \times B`$（$`A \in \mathbb{R}^{m \times k}`$，$`B \in \mathbb{R}^{k \times n}`$，BF16 每元素 2 字节），浮点运算量 $`F = 2mnk`$，最小读写字节 $`B = 2(mk + kn + mn)`$，全局算术强度为：

$$
I_{\text{GEMM}} = \frac{2mnk}{2(mk + kn + mn)} = \frac{mnk}{mk + kn + mn}
$$

当 $`m = n = k = 4096`$ 时，运行 [`../02-ledger/sim_roofline.py`](../02-ledger/sim_roofline.py) 可以直接看到全局强度和各级分块的片上强度：

```bash
python3 ../02-ledger/sim_roofline.py gemm --m 4096 --n 4096 --k 4096
```

```text
H100 SXM GEMM M=4096 N=4096 K=4096，每元素 2 字节
  运算 137.4 GFLOP，搬运 96.0 MiB，强度 1365 FLOP/字节（拐点 295）
  算力时间 139.0 us，访存时间 30.0 us → 算力受限，理论下限 139.0 us
  分块 64×64：片上强度   32.0 FLOP/字节（对 L2 和共享内存而言）
  分块 128×128：片上强度   64.0 FLOP/字节（对 L2 和共享内存而言）
  分块 128×256：片上强度   85.3 FLOP/字节（对 L2 和共享内存而言）
  分块 256×256：片上强度  128.0 FLOP/字节（对 L2 和共享内存而言）
```

4096 方阵的强度高达 1365 FLOP/B，远超拐点 295，是典型的算力受限[[11]](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html)。但同样是矩阵乘，换成单 token 推理的线性层（$`1 \times 4096`$ 乘 $`4096 \times 14336`$），运算量约 117 MFLOP，却要搬运约 117 MB（112 MiB）权重，强度退化到 1 FLOP/B，重新掉回拐点左侧。

**强度随 batch 增长**是 Transformer 推理和训练的核心机制。`sim_roofline.py decode` 显示，$`d = 4096, f = 14336`$ 的线性层在 H100 上强度随 token 数从 1.0 爬升至 8.0、31.7、62.7、123.1、237.0 FLOP/B，越过 295 拐点约需 295 个 token；权重换成 4-bit（`--wbytes 0.5`）后，权重搬运缩至四分之一，越过拐点只需约 74 个 token（第 7 章展开）。

### 2.3 分块强度与片上数据复用

全局强度高不代表不受片上带宽制约。一个 SM 的共享内存只有几百 KB，放不下 4096 方阵，必须分块计算。上一段 `sim_roofline.py gemm` 的输出给出了不同 tile 的片上强度：$`64 \times 64`$ 分块的片上强度仅 32.0 FLOP/B，$`128 \times 128`$ 是 64.0，$`256 \times 256`$ 升到 128.0 FLOP/B。分块越大，片上复用次数越多，但共享内存与寄存器消耗同步上涨。Boehm[[12]](https://siboehm.com/articles/22/CUDA-MMM) 完整记录了多层分块一步步追近 cuBLAS 的过程（GPU-05 详述）。

多层 Roofline 的价值就在于把「HBM 瓶颈」和「L2 / 共享内存瓶颈」分开看：全局强度够高但片上强度低，说明瓶颈在片上缓存往返，要加大分块提高复用；全局强度低，则要靠融合或降精度减少 HBM 往返。

### 2.4 手写 kernel 的目标设定

面对任意 kernel，按四步设目标：先测当前实测时间，再用 `sim_roofline.py` 算出理论下限，拆出差距落在哪一层，最后决定是改访问模式、改分块还是换精度[[13]](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)。切忌只盯原始 FLOPS 而忽略有效产出——重复计算或冗余搬运会让账面吞吐看起来很高、实际有效产出很低。同时要尊重收益递减律：一旦大矩阵乘逼近实测上限（H100 BF16 MAMF 约为峰值的 86%），继续手工抠汇编不如换算法或交给编译器（如 Triton）。

![常见算子强度跨四个数量级：只有大矩阵乘和长 prefill 过拐点](assets/02-ledger/fig-02.svg)

## 第 3 章 · 实测的两根线：从理论到真卡

Roofline 的算力线和带宽线上写的是理论值，真实 GPU 打不到。H100 SXM 厂商标称 BF16 稠密峰值 989 TFLOPS，但最好矩阵乘实测 853 TFLOPS（86%），持续满载 786 TFLOPS（79%）；B200 则是 77% 和 64%。差额来自芯片内部通路带宽、调度与功耗墙限制，并非硬件故障。因此必须把纸面拐点换成实测拐点。

### 3.1 峰值打不满：MAMF 与 MSMF

Bekman[[7]](https://github.com/stas00/ml-engineering/blob/master/compute/accelerator/README.md) 和 Luo 等人[[14]](https://arxiv.org/abs/2402.13499) 对多代 GPU 做了系统基准测试。持续满载、受 TDP 功耗墙降频后仍能稳定维持的矩阵乘吞吐叫 **MSMF**（Maximum Sustainable Matmul FLOPS），H100 上约 786 TFLOPS；短时测得的最好成绩叫 **MAMF**（Maximum Achievable Matmul FLOPS），H100 上约 853 TFLOPS[[7]](https://github.com/stas00/ml-engineering/blob/master/compute/accelerator/README.md)。运行 [`../02-ledger/sim_roofline.py`](../02-ledger/sim_roofline.py) 的 `ridge` 子命令，可以把四代卡的理论拐点与实测拐点并列对照：

```bash
python3 ../02-ledger/sim_roofline.py ridge
```

```text
GPU                      BF16    HBM     拐点 │   MSMF   带宽×0.9     实测拐点
A100 80GB SXM             312  2.039    153 │    271     1.84      148
H100 SXM                  989   3.35    295 │    786     3.02      261
H800 SXM                  989   3.35    295 │      -     3.02        -
B200（DGX B200 / 8）       2250      8    281 │   1439     7.20      200
GB200（NVL72 / 72）        2500      8    312 │      -     7.20        -
GB300（NVL72 / 72）        2500      8    312 │      -     7.20        -
Rubin                    4000   19.2    208 │      -    17.28        -
单位：TFLOPS、TB/s、FLOP/字节。MSMF 缺省时用 MAMF。
```

A100 的 MAMF 达标称的 87%，而 B200 的 MSMF 为 1439 TFLOPS（64%）[[7]](https://github.com/stas00/ml-engineering/blob/master/compute/accelerator/README.md)。画 Roofline 时把理论线和实测线并排画上：理论拐点（295）代表架构纸面平衡点，实测拐点（261）才反映你在真卡上实际撞墙的位置。

### 3.2 带宽也要实测

规格表给出的 HBM 带宽是理论值：H100 为 3.35 TB/s，B200 为 8 TB/s[[15]](https://www.nvidia.com/en-us/data-center/dgx-b200/)。真实拷贝 kernel 跑出的可达带宽略低于标称；本篇脚本在缺省本机实测时按标称的 90% 估算（H100 取 3.02 TB/s，B200 取 7.20 TB/s），上机后务必用大数组拷贝（避开 L2 缓存命中、取多次稳态中位数）替换成实测值，并同步重算实测拐点。

### 3.3 非 Tensor Core 算子的屋顶

GPU 上不止有 Tensor Core。H100 SXM 上 FP32 标量 / SIMD 单元的理论峰值只有 67 TFLOPS[[5]](https://www.nvidia.com/en-us/data-center/h100/)，约为 BF16 Tensor Core 的 1/15（$`989 / 67 \approx 14.8`$），对应拐点下移到 $`67 / 3.35 = 20\;\text{FLOP/B}`$[[3]](https://docs.nvidia.com/deeplearning/performance/dl-performance-gpu-background/index.html)。

算子落在哪条执行路径上，就要用哪条路径的屋顶来衡量。逐元素算子和归一化尽量保持在 BF16/FP8 并与前后算子融合，避免不必要的 FP32 读写把搬运量翻倍、又把算力屋顶压低一个数量级。

![峰值打折与单元切换：实测线和 FP32 屋顶都远低于标称](assets/02-ledger/fig-03.svg)

## 第 4 章 · 三类瓶颈与判断方法

### 4.1 开销、带宽、算力：治疗方向完全不同

一个 kernel 的耗时受三类因素制约[[2]](https://horace.io/brrr_intro.html)：

- **开销（Overhead）**：kernel launch、显存分配、PCIe 握手、Python 调度，不随数据量增长。治法是减少 kernel 个数（算子融合、`torch.compile`、CUDA Graph——后者可把 Python 层调度开销从毫秒级压到微秒级[[16]](https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/)）。
- **带宽（Bandwidth）**：从 HBM、L2、共享内存搬数据的时间。治法是减少搬运字节（算子融合、降精度、缓存友好分块）。Ivanov 等人[[6]](https://arxiv.org/abs/2007.00072) 的量化表明，Transformer 训练里大量时间消耗在数据搬运而非乘加本身。
- **算力（Compute）**：Tensor Core 或标量单元吞吐见顶。治法是提升计算密度（增大分块、切 Tensor Core 或更低精度格式）。

三条优化路径互相牵制：为消开销而强行融合过大的算子可能撑爆寄存器导致溢出、反增显存流量；在带宽受限时堆再多 Tensor Core 也只会让计算单元空转耗电。动代码前必须先判类。

### 4.2 batch 翻倍判瓶颈

一个无需复杂工具就能快速定性的实验是 **batch 翻倍法**[[2]](https://horace.io/brrr_intro.html)：测出较小 batch 的时间 $`t_1`$ 和翻倍后的时间 $`t_2`$，看比值 $`r = t_2 / t_1`$：

- **$`r \approx 1.0 \sim 1.2`$（开销受限）**：数据量和计算量都翻了倍，耗时却只涨一成，说明绝大部分时间花在固定的发射和调度开销上，优先上 CUDA Graph 或 `torch.compile`。
- **$`r \approx 1.5 \sim 2.0`$ 且算术强度低于拐点（带宽受限）**：搬运字节翻倍推动时间线性上涨，优先融合算子或降精度。
- **$`r \approx 2.0`$ 且算术强度高于拐点（算力受限）**：计算量翻倍推动时间线性上涨，优先检查 Tensor Core 利用率、分块尺寸和低精度路径。

实验时避开紧邻的小整数（如 batch 8 到 9），拉大区间以排除 L2 缓存边界和尾波抖动；同一模型换卡后瓶颈可能改变，需按目标卡独立验证。

### 4.3 案例：四个逐元素算子的融合账本

以 64M 个 BF16 元素（128 MiB）依次经过 4 个逐元素算子为例[[2]](https://horace.io/brrr_intro.html)。分开跑时，每个算子读一遍、写一遍，各搬 256 MiB，4 个共 1024 MiB；融合成一个 kernel 后，只从 HBM 读一次输入、写一次最终输出，总流量压回 256 MiB。运行 [`../02-ledger/sim_regime.py`](../02-ledger/sim_regime.py) 验证：

```bash
python3 ../02-ledger/sim_regime.py fuse --n 4
```

```text
H100 SXM，4 个逐元素算子，64M 个 BF16 元素
  分开跑：读写   1024 MiB，下限   320.5 us
  融合后：读写    256 MiB，下限    80.1 us，快 4.0 倍
```

融合把理论下限从 320.5 µs 压到 80.1 µs，快了 4 倍，但复测后仍要看新的瓶颈在哪：融合后的强度仍在 1 FLOP/B 量级，远低于 295 拐点，所以**依然是带宽受限**，下一步只能靠降低数据精度（FP8 / FP4）或剪掉冗余计算分支来继续压缩字节数，而不是去调 Tensor Core。此外，融合的前提是片上寄存器与共享内存装得下，否则寄存器溢出反而把流量打回 HBM。

![三类瓶颈的治疗路径相反：先用 batch 翻倍判类，再动手](assets/02-ledger/fig-04.svg)

## 第 5 章 · 融合为什么有效

### 5.1 中间结果不落显存

融合的第一笔收益是**消除中间张量的显存往返**。矩阵乘后接 ReLU 和 LayerNorm，分开跑时 GEMM 输出（几百 MB）先写回 HBM，ReLU 读出再写回，LayerNorm 再读出，总流量膨胀到 2～3 倍且跨算子串行。融合后 GEMM 算出的子块直接在寄存器或共享内存里交给后续逐元素算子，只有最终结果落盘，算术强度随之抬升，有时能把整个子图从带宽受限推进到算力受限[[17]](https://pytorch.org/assets/pytorch2-2.pdf)。

片上容量是融合的硬边界。$`64 \times 64`$ 的 BF16 输出块只占 8 KB，三个中间状态合计 24 KB，轻松驻留；若换成 $`256 \times 256`$ 的 FP32 累加块，单份就占 256 KB，超过 H100 每 SM 228 KB 的共享内存上限，强行融合只会溢出回 HBM。同样，直接把 softmax 这类需要整行归约的算子硬塞进 Tensor Core GEMM 的尾声，可能打断矩阵流水线，不如采用 FlashAttention 这类专为片上分块设计的算法结构。

### 5.2 摊销固定启动开销

融合的第二笔收益是**摊销 kernel launch 固定开销**。单次 kernel 启动通常有数微秒的固定成本，对大矩阵乘微不足道，对小张量逐元素算子却是绝对大头。运行 [`../02-ledger/sim_regime.py`](../02-ledger/sim_regime.py) 的 `launch` 子命令（假设每次启动固定开销 5 µs）：

```bash
python3 ../02-ledger/sim_regime.py launch --us 5
```

```text
H100 SXM，每个 kernel 固定开销 5 us；BF16 逐元素 a + b 的有效时间与开销占比
        4096 元素：搬运      0.01 us，开销占  99.9%
       65536 元素：搬运      0.12 us，开销占  97.7%
     1048576 元素：搬运      1.88 us，开销占  72.7%
    16777216 元素：搬运     30.05 us，开销占  14.3%
   268435456 元素：搬运    480.78 us，开销占   1.0%
```

1M 元素以下时，超过七成甚至九成九的时间都在等启动。把 $`N`$ 个小算子融成一个 kernel，启动成本从 $`5N\;\mu\text{s}`$ 压回 $`5\;\mu\text{s}`$，因此 PyTorch、JAX 与各类编译器都把算子融合排在优化第一位[[13]](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)。

### 5.3 谁来做融合

工程上融合有三个层级：

- **手写 CUDA kernel**：控制力最强、性能天花板最高，但需要手管共享内存布局、warp 同步与寄存器溢出，只留给核心瓶颈（如定制 attention 或极端 GEMM）。
- **Triton**：以 tile 为编程抽象，编译器自动处理共享内存分配、同步与流水调度，很多场景下自动搜索出的分块比手写更激进[[18]](https://www.eecs.harvard.edu/~htk/publication/2019-mapl-tillet-kung-cox.pdf)。
- **`torch.compile` + TorchInductor**：自动分析计算图、将相邻可融合算子编译成 Triton kernel，覆盖绝大多数通用融合模式，遇到复杂动态控制流时再回退手写[[17]](https://pytorch.org/assets/pytorch2-2.pdf)。

成熟系统往往三层并用：常规融合交给 `torch.compile`，核心矩阵乘交给 cuBLAS / CUTLASS，特殊业务融合用 Triton 定制。

![融合 4 个逐元素算子：显存搬运和理论下限同降 4 倍](assets/02-ledger/fig-05.svg)

## 第 6 章 · 用 `ncu` 验证理论与实测

纸面账本假设访存完美合并、无预取冗余、无缓存驱逐，而真实 GPU 的实测往往与理论下限差 20%～50%。Nsight Compute（`ncu`）负责把真实硬件计数器读回账本，定位每一分差额的物理来源[[19]](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)。

### 6.1 Speed Of Light 与停顿原因

`ncu` 的 Speed Of Light（SOL）给出算力与访存单元占**厂商标称峰值**的百分比。判读时别忘了分母口径：H100 BF16 持续可达吞吐约 786 TFLOPS（标称 989 TFLOPS 的 79%[[7]](https://github.com/stas00/ml-engineering/blob/master/compute/accelerator/README.md)），一个 SOL 32% 的持续 kernel 折算到实测上限其实是 $`32\% \times 989 / 786 \approx 40\%`$[[19]](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)。不同类型 kernel 的合理 SOL 也不同，不能拿统一百分比一刀切。

比 SOL 更直接指向改法的是 **stall reason**（停顿原因）：区分等全局内存、等 L2 / 共享内存、流水线满还是栅栏等待。长 kernel 可能包含多个执行阶段，采样窗口内看到的 top-1 停顿未必覆盖全程，需要结合时间线综合判断。

### 6.2 分层 Roofline 与片上强度

除了以 HBM 为参照的全局 Roofline，还可以分别针对 L2 和共享内存绘制分层 Roofline[[10]](https://arxiv.org/abs/2009.05257)。第 2 章算过，4096 方阵的全局强度是 1365 FLOP/B，但 $`64 \times 64`$ 分块的片上强度只有 32 FLOP/B，差了四十多倍。只看全局 Roofline 会误判为纯算力受限，实际瓶颈却可能卡在 L2 往返上。用 `ncu` 的分层 Achieved Bandwidth（HBM、L2、共享内存）反推各层强度时，注意 L2 字节数统计的是所有经过 L2 的流量（包含从 HBM 穿透上来的部分）。

### 6.3 profile 时的数字为什么不一样

在 `ncu` / `nsys` 监控下跑出的耗时常比裸跑慢 10%～40%，因为硬件性能计数器采集中断和多次重放会打断流水线并驱逐缓存，因此 profiler 测出的耗时应视为上界、吞吐视为下界[[20]](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)。

另一个常见差额来自字节计数口径：`ncu` 的 `dram__bytes_read.sum` 记的是硬件实际搬运的字节，包含 32 字节 sector 对齐浪费[[21]](https://developer.nvidia.com/blog/unlock-gpu-performance-global-memory-access-in-cuda/) 与硬件预取，必然大于等于按元素大小算出的理论下限。

### 6.4 把 `ncu` 的字节读回账本

以单 token decode 线性层（$`d = 4096, f = 14336`$）为例，理论最小搬运约 117 MB（权重 112 MiB + 输入 8 KiB + 输出 28 KiB）。若 `ncu` 报出的 DRAM 读字节只比 117 MB 多出几个百分点，属于对齐和预取的硬件固有成本；若多出数倍，通常说明全局访存未合并或中间结果溢出，这才是真正可消的等待[[19]](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)[[21]](https://developer.nvidia.com/blog/unlock-gpu-performance-global-memory-access-in-cuda/)。完整的 `ncu` / `nsys` 采集与对账流程在 [GPU-14｜单机｜性能分析与 Profiling](./14-profiling.md) 展开。

## 第 7 章 · LLM 推理的账：prefill 与 decode

Transformer 推理分 **prefill**（并行处理整段输入提示词）和 **decode**（自回归逐 token 生成）两个阶段。两者算术强度相差超过三个数量级，时间账结构与优化手段完全相反。

### 7.1 decode 线性层的强度曲线

decode 阶段的线性层计算 $`y = W^T x`$（$`W \in \mathbb{R}^{4096 \times 14336}`$）。batch 为 1 时，运算量 $`2 \times 4096 \times 14336 \approx 117\;\text{MFLOP}`$，搬运权重约 117 MB，强度仅 1.0 FLOP/B，完全卡在 HBM 带宽上，时间下限约 35.1 µs[[8]](https://arxiv.org/abs/2211.05102)。把多个并发请求的 token 拼成 batch 后，权重仍只读一遍，算术强度随 batch 近似线性爬升。运行 [`../02-ledger/sim_roofline.py`](../02-ledger/sim_roofline.py) 的 `decode` 子命令：

```bash
python3 ../02-ledger/sim_roofline.py decode --gpu h100-sxm
```

```text
H100 SXM 线性层 d=4096 f=14336，权重 2 字节/元素；拐点 295
  tokens      强度   上限 TFLOPS     占峰值    时间 us  瓶颈
       1     1.0         3.3    0.3%     35.1  带宽
       8     8.0        26.7    2.7%     35.1  带宽
      32    31.7       106.1   10.7%     35.4  带宽
      64    62.7       210.2   21.3%     35.8  带宽
     128   123.1       412.2   41.7%     36.5  带宽
     256   237.0       793.8   80.3%     37.9  带宽
     512   441.1       989.0  100.0%     60.8  算力
    1024   774.9       989.0  100.0%    121.6  算力
    4096  1792.0       989.0  100.0%    486.4  算力
  token 数远小于 d、f 时强度约等于 token 数 × 2 / 权重字节，越过拐点约需 295 个 token
```

从 1 个 token 到 256 个 token，吞吐涨了近 256 倍，单步耗时却几乎停在 35.1～37.9 µs 不动——因为卡的是权重搬运，算力几乎白送。直到 batch 越过 295 拐点进入算力受限区（如 512 token 的 60.8 µs），耗时才开始随 token 数线性增长。若用 `--wbytes 0.5` 把权重压成 4-bit，权重搬运减到四分之一，约 74 个 token 就能跨过拐点。

![Decode 线性层强度随批大小爬升：4-bit 比 BF16 早 4 倍过拐点](assets/02-ledger/fig-06.svg)

### 7.2 prefill 注意力的强度与成本

prefill 计算自注意力 $`\text{softmax}(QK^T / \sqrt{d})V`$，输入序列长 $`n`$、单头维度 $`d`$。以 FlashAttention 类融合实现计，$`QK^T`$ 和乘 $`V`$ 合计做 $`4 n^2 d`$ 次浮点运算，只读写 $`Q, K, V, O`$ 共 $`4nd`$ 个 BF16 元素（$`8nd`$ 字节），算术强度为：

$$
I_{\text{prefill-attn}} = \frac{4 n^2 d}{8 n d} = \frac{n}{2}
$$

当 $`n = 8192`$ 时，强度高达 4096 FLOP/B；$`n = 32768`$ 时达到 8192 FLOP/B（`sim_roofline.py attn --ctx 32768`），远在拐点右侧，完全算力受限[[22]](https://arxiv.org/abs/2307.08691)。

### 7.3 decode 注意力与 KV cache

decode 每步只来一个 $`1 \times d`$ 的 query 向量，却要把上下文里全部历史 KV cache 读一遍。设上下文长度 $`L_{\text{ctx}} = 32768`$、$`d = 128`$、FP8 存储（1 字节/元素），单个 KV 头占 $`32768 \times 128 \times 2 \times 1\;\text{B} = 8\;\text{MiB}`$；每层 8 个 KV 头共 64 MiB，32 层整模型共 2 GiB。单头下每个历史 token 做 $`4d`$ 次浮点运算、搬 $`2d`$ 字节（FP8），强度恒为 2 FLOP/B（BF16 下为 1 FLOP/B，GQA 32Q:8KV 共享时翻 4 倍至 4 FLOP/B），**与上下文长度无关**——上下文翻倍，KV 搬运和耗时同步翻倍[[23]](https://arxiv.org/abs/2309.06180)。

![Decode 注意力强度恒定：上下文翻倍，KV 搬运与耗时同翻倍](assets/02-ledger/fig-07.svg)

因此 decode 阶段虽然单 token 强度低，但依然大有可为：PagedAttention 分页管理 KV 减少碎片与拷贝[[23]](https://arxiv.org/abs/2309.06180)，GQA 让多个 query 头共享 KV 头直接砍掉搬运量，KV 量化（FP8 / INT4）进一步压缩字节并腾出显存以容纳更大 batch——把更多请求装进显存，才是把线性层推过拐点的关键。

## 第 8 章 · LLM 训练的账：MFU 与每卡吞吐

### 8.1 每 token 运算量与 MFU 定义

训练一个稠密 Transformer，每 token 的有效浮点运算量由矩阵乘（$`6N`$，含前向 $`2N`$ 和反向对激活与权重的梯度 $`4N`$）加上注意力项 $`12 L H Q T`$ 组成（$`L`$ 层数、$`H`$ 头数、$`Q`$ 为 `head_dim`、$`T`$ 序列长度）[[9]](https://arxiv.org/abs/2204.02311)：

$$
\text{FLOPs}_{\text{token}} = 6N + 12 L H Q T, \qquad \text{MFU} = \frac{\text{tokens/s} \times \text{FLOPs}_{\text{token}}}{\text{Peak}_{\text{dense}}}
$$

若开启梯度检查点（activation checkpointing），前向重算一次，硬件实际执行约 $`8N`$（对应 HFU），但 MFU 分子只记模型必需的有效运算 $`6N + 12LHQT`$，不含重算和通信开销[[24]](https://arxiv.org/abs/2407.21783)[[25]](https://arxiv.org/abs/2410.06511)。

运行 [`../02-ledger/sim_roofline.py`](../02-ledger/sim_roofline.py) 的 `mfu` 子命令核对 8.03B 稠密模型在 H100 SXM 上的吞吐对账：

```bash
python3 ../02-ledger/sim_roofline.py mfu --tps 9000
```

```text
H100 SXM 训练账：N=8.03B，L=32，H=32，Q=128，T=8192
  每 token 运算：6N = 48.2 GFLOP，注意力 12LHQT = 12.9 GFLOP（占 21%）
  MFU 30% 需要每卡每秒     4859 个 token
  MFU 40% 需要每卡每秒     6478 个 token
  MFU 50% 需要每卡每秒     8098 个 token
  实测每卡每秒 9000 个 token → MFU 55.6%
```

对标论文 MFU 时必须核清两件事：分子是否包含注意力项和重算，分母用的是稠密峰值（989 TFLOPS）还是稀疏峰值，或是实测 MSMF（786 TFLOPS）。量实测 MFU 一律用包含数据加载、前反向、通信和优化器更新在内的端到端 wall-clock 时间。MFU 也不是越高越好——为了追高 MFU 把 batch size 拉到极端，可能反增显存压力、拉长通信或恶化收敛效率。

![8B 稠密训练 MFU 随吞吐线性增长：达 50% 需每卡 8,098 tok/s](assets/02-ledger/fig-08.svg)

### 8.2 注意力成本与通信开销

在 8.03B 模型 8192 序列长度下，注意力只占 21% 的浮点运算，但分布式训练里的通信（如数据并行的梯度 all-reduce）规模与参数量成正比[[26]](https://arxiv.org/abs/2104.04473)。若通信没有和反向计算重叠，$`W_{\text{comm}}`$ 会直接叠加在关键路径上拉低 MFU。高效训练靠梯度分桶与异步集合通信让 Tensor Core 计算和 NVLink / 网卡通信并行推进，把 $`W_{\text{comm}}`$ 藏到计算背后[[27]](https://arxiv.org/abs/2402.15627)（详见 GPU-21）。注意力内部的 softmax 也要通过 FlashAttention 等融合算法避免多次 HBM 往返[[22]](https://arxiv.org/abs/2307.08691)。

### 8.3 重算与显存账的权衡

前向激活如果放不下显存，系统要么 OOM，要么被迫卸载到主机内存（带宽跌落两个数量级）。梯度检查点在反向时重算部分前向激活，多花约三分之一的总计算量（从 $`6N`$ 变 $`8N`$），换取显存占用大幅下降[[28]](https://arxiv.org/abs/2205.05198)。何时值得重算由显存账和时间账联合决定：只要重算耗时低于显存外溢搬运或被迫缩 batch 导致的吞吐损失，就应该开选择性重算。

## 第 9 章 · 账本在哪里会骗人

纸面账本有四处常见盲区，上机复测时必须逐项排查：

1. **漏算的中间结果与格式转换**。账本常只数主要输入输出，却漏掉未融合的 softmax 统计量、反向 ReLU 掩码读、梯度累加读写，以及 FP8 ↔ FP32 转换产生的额外读写与 launch 开销[[3]](https://docs.nvidia.com/deeplearning/performance/dl-performance-gpu-background/index.html)。理论与实测差出 2 倍以上时，先用 `ncu` 查真实搬运字节。
2. **非规则访问导致的有效带宽缩水**。标称 3.35 TB/s[[5]](https://www.nvidia.com/en-us/data-center/h100/) 只在连续合并访问下接近；gather / scatter、稀疏访存或寄存器溢出都会把有效带宽打折。规划下限时宁可先按九成假设值（3.02 TB/s）起算，再以本机实测替代。
3. **热降频与频率抖动**。持续负载触发 TDP 降频会导致同一 kernel 冷热启动相差 10%～20%[[5]](https://www.nvidia.com/en-us/data-center/h100/)。计时前务必预热 5～10 个迭代、多次测量取中位数，并用 `ncu` 或 DCGM 确认频率稳定无 throttle。
4. **通信未能完全重叠**。发起延迟、总线争抢以及多卡同步时的慢卡拖尾，都会让一部分 $`W_{\text{comm}}`$ 暴露在关键路径上，导致实测 MFU 比理论低数个百分点甚至超过十个百分点[[27]](https://arxiv.org/abs/2402.15627)。排查时用端到端 wall-clock 倒推 MFU，并在 `nsys` 时间线上核对通信与计算的重叠区间。

## 第 10 章 · Blackwell 时代的拐点：按精度分开算

前 9 章的拐点都以 H100 SXM 为参照：BF16 稠密 989 TFLOPS 除以 3.35 TB/s，约 295 FLOP/B[[5]](https://www.nvidia.com/en-us/data-center/h100/)。换到 Blackwell 之后，常听到一句「拐点大幅右移，访存瓶颈都变成算力瓶颈了」。这句话只对一半：按官网规格算，B200 和 B300 的 BF16 拐点约 281 FLOP/B，和 H100 几乎一样；真正右移的是 FP4 的拐点，而且 B300 比 B200 移得更多。

### 10.1 从官网规格算出单卡数字

NVIDIA 官网给的是 8 卡整板的规格，而且 Tensor Core 数字大多是稀疏口径，页面脚注写明「稠密是稀疏的一半」[[29]](https://www.nvidia.com/en-us/data-center/hgx/)。所以单卡稠密峰值要做两步换算：先除以 2 去掉稀疏，再除以 8 摊到每张卡。HGX B200 和 HGX B300 的 BF16 都标 36 PFLOPS（稀疏），换算后每卡 $`36 / 2 / 8 = 2.25\;\text{PFLOPS}`$；FP8 都标 72 PFLOPS（稀疏），每卡 $`4.5\;\text{PFLOPS}`$。FP4 稠密值整板 B200 是 72 PFLOPS、B300 是 108 PFLOPS，每卡分别是 9 PFLOPS 和 13.5 PFLOPS。装进 GB200 / GB300 超级芯片时功耗上限更高，按芯片给的 NVFP4 稠密值是 Blackwell 10 PFLOPS、Blackwell Ultra 15 PFLOPS，FP8 稠密都是 5 PFLOPS[[30]](https://developer.nvidia.com/blog/inside-nvidia-blackwell-ultra-the-chip-powering-the-ai-factory-era/)。本章统一按 HGX 8 卡板卡口径算；换成超级芯片口径时用同一算式重算，结论不变。

带宽这一侧，DGX B200 8 卡共 64 TB/s HBM3e，每卡 8 TB/s[[15]](https://www.nvidia.com/en-us/data-center/dgx-b200/)；GB300 NVL72 72 颗芯片合计最高 576 TB/s，每卡同样是 8 TB/s，用的仍是 HBM3e[[31]](https://www.nvidia.com/en-us/data-center/gb300-nvl72/)。B300 相对 B200 加了显存容量和 FP4 算力，没有加显存带宽；HBM4 要到 Vera Rubin 才出现，见 [GPU-32｜LLM｜Rubin 时代与 Dynamo 推理：Blackwell 之后的时间账（2026）](./32-rubin-dynamo.md)。

| 单卡（稠密口径） | 显存带宽 | BF16 峰值 / 拐点 | FP8 峰值 / 拐点 | FP4 峰值 / 拐点 |
|---|---|---|---|---|
| H100 SXM | 3.35 TB/s | 989 TFLOPS / 295 | 1,979 TFLOPS / 591 | 无原生 FP4 |
| H200 SXM | 4.8 TB/s | 989 TFLOPS / 206 | 1,979 TFLOPS / 412 | 无原生 FP4 |
| B200 | 8 TB/s | 2.25 PFLOPS / 281 | 4.5 PFLOPS / 563 | 9 PFLOPS / 1,125 |
| B300 | 8 TB/s | 2.25 PFLOPS / 281 | 4.5 PFLOPS / 563 | 13.5 PFLOPS / 1,688 |

同精度下，B200、B300 的拐点和 H100 基本持平（BF16 281 对 295，FP8 563 对 591）；H200 只加带宽不加算力，拐点反而左移到 206；真正大幅右移只发生在 FP4，B300 算力加一半而带宽不变，拐点从 1,125 跃升到 1,688 FLOP/B。

![同一精度下拐点几乎不动，右移的是 FP4](assets/02-ledger/fig-09.svg)

### 10.2 精度一换，算术强度也跟着换

权重从 BF16 换到 FP8，字节数减半、算术强度翻倍；FP8 拐点也恰好是 BF16 的 2 倍，两边一起翻倍，瓶颈分类不变——FP8 省下的是绝对时间，并非把访存瓶颈变成了算力瓶颈。

NVFP4 每 16 个值共用一个 FP8 缩放因子，折合每个值 4.5 bit（0.5625 字节）[[32]](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/)。对批大小为 $`B`$ 的 decode 权重矩阵乘，每个权重参与 $`2B`$ 次浮点运算：

- **BF16 权重**：$`I \approx 2B / 2 = B`$，H100 需 $`B > 295`$、B200 需 $`B > 281`$ 越过拐点。
- **FP8 权重**：$`I \approx 2B / 1 = 2B`$，H100 需 $`B > 296`$、B200 需 $`B > 282`$。
- **NVFP4 权重**：$`I \approx 2B / 0.5625 \approx 3.56B`$，B200 需 $`B > 1125 / 3.56 \approx 316`$，B300 需 $`B > 1688 / 3.56 \approx 475`$。

从 H100 BF16 到 B200 FP4，跨过拐点的批大小门槛一直稳在 281～316；到了 B300 FP4 才跳到约 475，这与 DGX B300 相对 B200 提升 1.5 倍稠密 FP4 算力而显存带宽不变的定位一致[[33]](https://www.nvidia.com/en-us/data-center/dgx-b300/)。判断仍跑在 BF16/FP32 上的逐元素和归一化算子时，切忌拿 FP4 的拐点去对照——它们对应的仍是 BF16 那一列（281），在任何一代卡上都是访存受限。

### 10.3 案例：把一个 decode 服务从 H100 FP8 迁到 B300 NVFP4

考虑一个在 H100 上以 FP8 跑 70B 稠密模型、稳态并发 256 的 decode 服务，迁到 B300 NVFP4：

- **算天花板**：B300 单卡 FP4 稠密 13.5 PFLOPS、显存 8 TB/s，FP4 拐点 1,688 FLOP/B。并发 256 时权重强度为 $`3.56 \times 256 \approx 910\;\text{FLOP/B}`$，低于拐点，受带宽制约。70B NVFP4 权重约 $`70 \times 10^9 \times 0.5625 \approx 39.4\;\text{GB}`$，单卡放得下，读一遍下限约 $`39.4\;\text{GB} / 8\;\text{TB/s} \approx 4.9\;\text{ms}`$。
- **测实际与定位等待**：先按 [GPU-16｜单机｜单机验收与调优](./16-node-burnin.md) 实测本机可达 HBM 带宽替换 8 TB/s，再用 `nsys` 抓稳态每步时长对照 4.9 ms。权重读取变快后，KV 读取、几十个小 kernel 的发射间隙（$`W_{\text{host}}`$，见 [GPU-15｜单机｜PyTorch 运行时](./15-runtime.md)）和多卡 TP 通信（$`W_{\text{comm}}`$）在单步中的占比反而更突出。
- **两条并行优化路**：想吃到 B300 的 FP4 算力，需借助 288 GB HBM3e 容量[[30]](https://developer.nvidia.com/blog/inside-nvidia-blackwell-ultra-the-chip-powering-the-ai-factory-era/) 把并发提到约 475 以上；想压低固定开销，则用 CUDA Graph 固化 decode 步并融合逐元素算子。每改一项都在同一组请求上用 `nsys` 复测确认。

### 10.4 MFU 的分母要跟着精度换

Blackwell 一张卡同时标着多种精度峰值，算 MFU 时分母必须取实际所用精度的**稠密峰值**：B200 跑 BF16 训练分母是 2.25 PFLOPS，误用 BF16 稀疏（4.5 PFLOPS）会腰斩 MFU，误用 FP4 稠密（9 PFLOPS）会低估到四分之一。混合精度训练务必注明分母精度口径。另外，B200 的 BF16 算力与带宽相对 H100 同步增长约 2.3～2.4 倍，换卡后不随硬件变快的发射、同步和通信等待占比反而升高，这些正是 GPU-14 到 GPU-21 要逐项消掉的等待。

### 10.5 拿到一张新卡时的拐点核算步骤

1. 从官方规格页抄下各精度 Tensor Core 峰值，核对脚注统一换算成**单卡稠密值**。
2. 抄下单卡显存带宽，并在真卡上按 GPU-16 方法实测一次，后续一律以实测值为准。
3. 按精度分别计算拐点（至少算 BF16 与实际部署的低精度）。
4. 按真实存储位宽（含缩放因子，如 NVFP4 的 4.5 bit）计算算子强度。
5. 将每个主要算子的强度与对应精度拐点对照，判类后再进 `ncu` 验证。

## 第 11 章 · 上线前核对清单、代码练习与自测

### 📌 上线前核对清单

| 检查项 | 验收标准 |
|---|---|
| 拐点对标 | 已用本机实测峰值（MSMF/MAMF）和实测带宽重算实测拐点，并明确它与理论拐点的差额来源 |
| 强度推导 | 关键算子（逐元素、矩阵乘、注意力）均有显式的 $`F`$、$`B`$ 算式与算术强度 |
| 瓶颈判类 | 通过 batch 翻倍或 `nsys` 间隙占比明确当前卡在开销、带宽还是算力 |
| decode 分类 | 算清 decode 线性层在不同并发（如 1 / 256 / 512 token）下分别落在拐点哪一侧 |
| profiler 对标 | 用 `ncu` 抓取真实 kernel 的 `dram__bytes_read.sum`、SOL 和 stall reason，逐项解释与理论下限的差距 |
| MFU 口径 | 明确分子是否含注意力项与重算、分母取何种精度的单卡稠密峰值 |

### 代码练习

在 [`../02-ledger/`](../02-ledger/) 下运行全部单元测试与核心模拟器，复现正文所有数字与拐点：

```bash
cd ../02-ledger
python3 test_roofline.py
python3 sim_roofline.py ridge
python3 sim_roofline.py ops --gpu h100-sxm
python3 sim_roofline.py decode --wbytes 0.5
python3 sim_roofline.py attn --ctx 32768
python3 sim_regime.py regime --t1 1.00 --t2 1.10
```

`test_roofline.py` 包含 11 个单元测试（复现 NVIDIA 性能指南表 1、H100 拐点 295、PaLM 附录 B 的 MT-NLG MFU 等），全部应输出 `ok`。有真实 GPU 时，再跑 `python3 gpu_mamf.py`、`python3 gpu_regimes.py repeat/batch/fuse` 和 `./ncu_roofline.sh python3 gpu_regimes.py fuse`，拿本机实测线替换纸面线。

### 自测题

**1. H100 SXM 的理论拐点是多少？实测拐点呢？为什么不一样？**

- 理论拐点：$`989\;\text{TFLOPS} / 3.35\;\text{TB/s} \approx 295\;\text{FLOP/B}`$[[5]](https://www.nvidia.com/en-us/data-center/h100/)。
- 实测拐点：$`786\;\text{TFLOPS} / 3.02\;\text{TB/s} \approx 261\;\text{FLOP/B}`$（`sim_roofline.py ridge`）。
- 差额来源：持续满载触发 TDP 功耗墙降频加上调度搬运开销，使 MSMF 约为峰值的 79%[[7]](https://github.com/stas00/ml-engineering/blob/master/compute/accelerator/README.md)；带宽侧按 90% 取可达带宽假设，换成实测拷贝带宽后拐点同步更新。

**2. batch 为 1 的 decode 线性层（$`d = 4096, f = 14336`$，BF16）强度是多少？H100 能跑多快？**

- 运算 $`F = 2 \times 4096 \times 14336 \approx 117\;\text{MFLOP}`$；搬运 $`B = 2(d + df + f) \approx 117\;\text{MB}`$；强度 $`I \approx 1.0\;\text{FLOP/B}`$，远低于拐点。
- 下限 $`T_{\min} = \max(F/P,\; B/W) = \max(0.12\;\mu\text{s},\; 35.1\;\mu\text{s}) = 35.1\;\mu\text{s}`$（带宽受限，`sim_roofline.py decode`）。

**3. 4 个逐元素算子（64M 个 BF16 元素）分开跑和融合后各搬运多少字节？**

- 分开跑：每个算子读一遍、写一遍共 256 MiB，4 个共 1024 MiB，H100 下限 320.5 µs[[3]](https://docs.nvidia.com/deeplearning/performance/dl-performance-gpu-background/index.html)。
- 融合后：只读一次输入、写一次结果，共 256 MiB，下限 80.1 µs，快 4.0 倍，同时省去 3 次 kernel 启动（`sim_regime.py fuse --n 4`）。

**4. Roofline 两条线分别由谁决定？**

算力峰值线与显存带宽线由硬件设计决定；实际能贴近屋顶的百分比由算法、编译调度和访问模式共同决定。

**5. 为什么 decode 是 LLM 推理的瓶颈？**

单 token decode 的线性层每读一个权重只做 2 次浮点运算，强度仅 1 FLOP/B，远在带宽区；且 batch 大小受显存 KV 容量和请求到达率限制，GPU 大部分时间花在等 HBM 搬运权重和 KV 上[[8]](https://arxiv.org/abs/2211.05102)。prefill 一次并行处理成百上千 token，强度高出数千倍，落在算力区。

**6. 8.03B 稠密模型（$`L=32, H=32, Q=128, T=8192`$）在 H100 上达到 MFU 50% 需要多少吞吐？实测每卡每秒 9000 token 对应多少 MFU？**

- 每 token 有效运算为 $`6N + 12LHQT = 48.2 + 12.9 = 61.1\;\text{GFLOP}`$；MFU 50% 需要每卡每秒 8098 token（`sim_roofline.py mfu`）。
- 实测 9000 tok/s 对应 $`\text{MFU} = (9000 \times 61.1\;\text{GFLOP}) / 989\;\text{TFLOPS} \approx 55.6\%`$。端到端训练中，通信、流水气泡和数据加载还会把实际 MFU 往下拉[[26]](https://arxiv.org/abs/2104.04473)[[34]](https://arxiv.org/abs/2402.16363)。

### 瓶颈转移与下一步

实战中用 `ncu -k regex:<kernel> --metrics dram__bytes_read.sum <cmd>` 核对单个 kernel 的实际显存流量[[19]](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)[[21]](https://developer.nvidia.com/blog/unlock-gpu-performance-global-memory-access-in-cuda/)，用 `nsys profile -o report <cmd>` 看整步时间线上的发射间隙与 PCIe 传输[[20]](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)。

本篇建好了单卡性能坐标系，但还没解决主机与 GPU 互相等待（$`W_{\text{host}}`$）：同步点、可分页内存拷贝、逐个 kernel 发射的开销无法靠改 kernel 内部消除。下一篇 [GPU-03｜硬件｜CUDA 编程模型：线程层级、stream 与编译链](./03-cuda.md) 讲如何用 stream、event、pinned 内存和 CUDA Graph 把主机侧等待从关键路径上挪下来[[16]](https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/)。

## 参考文献

按正文首次引用顺序编号，资料截至 2026 年 11 月中。

[1] Williams et al. Roofline: An Insightful Visual Performance Model for Floating-Point Programs and Multicore Architectures. UC Berkeley EECS-2008-134 (2008) [www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.html](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.html)

[2] He. Making Deep Learning Go Brrrr From First Principles (2022) [horace.io/brrr_intro.html](https://horace.io/brrr_intro.html)

[3] NVIDIA. GPU Performance Background User’s Guide (2023) [docs.nvidia.com/deeplearning/performance/dl-performance-gpu-background/index.html](https://docs.nvidia.com/deeplearning/performance/dl-performance-gpu-background/index.html)

[4] Austin et al. How To Scale Your Model (2025) [jax-ml.github.io/scaling-book/](https://jax-ml.github.io/scaling-book/)

[5] NVIDIA. H100 Tensor Core GPU 产品规格 (2023) [www.nvidia.com/en-us/data-center/h100/](https://www.nvidia.com/en-us/data-center/h100/)

[6] Ivanov et al. Data Movement Is All You Need: A Case Study on Optimizing Transformers. MLSys (2021) [arxiv.org/abs/2007.00072](https://arxiv.org/abs/2007.00072)

[7] Bekman. Machine Learning Engineering Open Book, Accelerators 章节 (2026) [github.com/stas00/ml-engineering/blob/master/compute/accelerator/README.md](https://github.com/stas00/ml-engineering/blob/master/compute/accelerator/README.md)

[8] Pope et al. Efficiently Scaling Transformer Inference. MLSys (2023) [arxiv.org/abs/2211.05102](https://arxiv.org/abs/2211.05102)

[9] Chowdhery et al. PaLM: Scaling Language Modeling with Pathways. JMLR (2023) [arxiv.org/abs/2204.02311](https://arxiv.org/abs/2204.02311)

[10] Yang et al. Hierarchical Roofline Performance Analysis for Deep Learning Applications. arXiv (2020) [arxiv.org/abs/2009.05257](https://arxiv.org/abs/2009.05257)

[11] NVIDIA. Matrix Multiplication Background User’s Guide (2023) [docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html)

[12] Boehm. How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance: a Worklog (2022) [siboehm.com/articles/22/CUDA-MMM](https://siboehm.com/articles/22/CUDA-MMM)

[13] NVIDIA. CUDA C++ Best Practices Guide (2026) [docs.nvidia.com/cuda/cuda-c-best-practices-guide/](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)

[14] Luo et al. Benchmarking and Dissecting the Nvidia Hopper GPU Architecture. arXiv (2024) [arxiv.org/abs/2402.13499](https://arxiv.org/abs/2402.13499)

[15] NVIDIA. DGX B200 产品规格 (2025) [www.nvidia.com/en-us/data-center/dgx-b200/](https://www.nvidia.com/en-us/data-center/dgx-b200/)

[16] PyTorch Blog. Accelerating PyTorch with CUDA Graphs (2021) [pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/](https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/)

[17] Ansel et al. PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation. ASPLOS (2024) [pytorch.org/assets/pytorch2-2.pdf](https://pytorch.org/assets/pytorch2-2.pdf)

[18] Tillet et al. Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations. MAPL (2019) [www.eecs.harvard.edu/~htk/publication/2019-mapl-tillet-kung-cox.pdf](https://www.eecs.harvard.edu/~htk/publication/2019-mapl-tillet-kung-cox.pdf)

[19] NVIDIA. Nsight Compute Profiling Guide (2026) [docs.nvidia.com/nsight-compute/ProfilingGuide/index.html](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)

[20] NVIDIA. Nsight Systems User Guide (2026) [docs.nvidia.com/nsight-systems/UserGuide/index.html](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)

[21] Devaramani, Bentz, Scudiero. Unlock GPU Performance: Global Memory Access in CUDA. NVIDIA Technical Blog (2025) [developer.nvidia.com/blog/unlock-gpu-performance-global-memory-access-in-cuda/](https://developer.nvidia.com/blog/unlock-gpu-performance-global-memory-access-in-cuda/)

[22] Dao. FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning. arXiv (2023) [arxiv.org/abs/2307.08691](https://arxiv.org/abs/2307.08691)

[23] Kwon et al. Efficient Memory Management for Large Language Model Serving with PagedAttention. SOSP (2023) [arxiv.org/abs/2309.06180](https://arxiv.org/abs/2309.06180)

[24] Grattafiori et al. The Llama 3 Herd of Models. arXiv (2024) [arxiv.org/abs/2407.21783](https://arxiv.org/abs/2407.21783)

[25] Liang et al. TorchTitan: One-stop PyTorch native solution for production ready LLM pre-training. arXiv (2024) [arxiv.org/abs/2410.06511](https://arxiv.org/abs/2410.06511)

[26] Narayanan et al. Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM. SC (2021) [arxiv.org/abs/2104.04473](https://arxiv.org/abs/2104.04473)

[27] Jiang et al. MegaScale: Scaling Large Language Model Training to More Than 10,000 GPUs. NSDI (2024) [arxiv.org/abs/2402.15627](https://arxiv.org/abs/2402.15627)

[28] Korthikanti et al. Reducing Activation Recomputation in Large Transformer Models. MLSys (2023) [arxiv.org/abs/2205.05198](https://arxiv.org/abs/2205.05198)

[29] NVIDIA. HGX Platform 规格：HGX B300 与 HGX B200 (2026) [www.nvidia.com/en-us/data-center/hgx/](https://www.nvidia.com/en-us/data-center/hgx/)

[30] NVIDIA Technical Blog. Inside NVIDIA Blackwell Ultra: The Chip Powering the AI Factory Era (2025) [developer.nvidia.com/blog/inside-nvidia-blackwell-ultra-the-chip-powering-the-ai-factory-era/](https://developer.nvidia.com/blog/inside-nvidia-blackwell-ultra-the-chip-powering-the-ai-factory-era/)

[31] NVIDIA. GB300 NVL72 产品规格 (2026) [www.nvidia.com/en-us/data-center/gb300-nvl72/](https://www.nvidia.com/en-us/data-center/gb300-nvl72/)

[32] NVIDIA Technical Blog. Introducing NVFP4 for Efficient and Accurate Low-Precision Inference (2025) [developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/)

[33] NVIDIA. DGX B300 产品页 (2026) [www.nvidia.com/en-us/data-center/dgx-b300/](https://www.nvidia.com/en-us/data-center/dgx-b300/)

[34] Yuan et al. LLM Inference Unveiled: Survey and Roofline Model Insights. arXiv (2024) [arxiv.org/abs/2402.16363](https://arxiv.org/abs/2402.16363)

---

[在 Colab 里跑本章 CPU 练习](https://colab.research.google.com/github/zyaochen/zero-to-gpu/blob/main/colab/02-ledger.ipynb) · 上一章：[GPU-01｜硬件｜GPU 架构：SM、存储层级与延迟隐藏](./01-arch.md) · [目录](./README.md) · 下一章：[GPU-03｜硬件｜CUDA 编程模型：线程层级、stream 与编译链](./03-cuda.md)
