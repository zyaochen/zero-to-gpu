# GPU-33｜LLM｜Tensor Core 三代跃迁：Volta→Turing→Ampere→Hopper，为什么每代都要重写 kernel

> 🎯 **这篇文档解决什么问题**：同一张 H100 上，优化过的矩阵乘能跑到峰值的八到九成，按 Ampere 写法实现的 FlashAttention-2 只有 35%[[1]](https://arxiv.org/html/2407.08608v2)。本篇从 Volta 到 Hopper 逐代看 Tensor Core 改了什么：每 SM 的乘加速率、数据类型、矩阵指令的形状，以及搬运和同步的方式。再用三笔账说明为什么乘加变快以后旧 kernel 会“等搬运”，最后用 FlashAttention 从 Ampere 写法到 Hopper 写法的公开数据走一轮五步。读完以后，拿到下一代 GPU 的规格，能判断现有 kernel 要重写哪几层。

> 💡 **扩展 GPU-06**：GPU-06（[GPU-06｜硬件｜Tensor Core 与低精度：从 mma 到 FP8 和 FP4](./06-tensor-core.md)）讲 Hopper 与 Blackwell 的 Tensor Core，本篇往前补 Volta 到 Hopper 四代的指令演进，解释为什么每一代都要重写 kernel。

**使用方式**：第 1 章换算四代的乘加速率。第 2 到 5 章逐代讲 Volta、Turing、Ampere、Hopper。第 6 章算三笔账，第 7 章讲每代要重写的三层。第 8 章是五步案例，第 9 章是代际对照表，第 10 章给清单和自测。

**代码**：配套目录 [`33-tensor-core-generations/`](../33-tensor-core-generations/) 包含 `sim_tc_generations.py`（V100 / T4 / A100 / H100 四代峰值反推与脊点、每 SM 乘加发射间隔、共享内存按分块尺寸的读取带宽压力与 FlashAttention-2/3 消融对账）和 `test_gpu33.py`（纯 Python 3.9+ 标准库，CPU 直接运行），在线运行见 [Colab 入口](https://colab.research.google.com/github/zyaochen/zero-to-gpu/blob/main/colab/33-tensor-core-generations.ipynb)。

**🧭 主线位置**：GPU-00（[GPU-00｜索引｜从 0 开始 GPU 优化：路线、章节与练习](./README.md)）建立了时间账 $`T = T_{\text{compute}} + W_{\text{mem}} + W_{\text{host}} + W_{\text{comm}} + W_{\text{idle}}`$。GPU-06（[GPU-06｜硬件｜Tensor Core 与低精度：从 mma 到 FP8 和 FP4](./06-tensor-core.md)）讲 Tensor Core 与低精度指令，本篇是它的延伸：往回看 Volta 到 Hopper 四代，解释乘加单元每代变快以后，$`W_{\text{mem}}`$ 为什么会在旧 kernel 里变大。上一篇 GPU-32（[GPU-32｜LLM｜Rubin 时代与 Dynamo 推理：Blackwell 之后的时间账（2026）](./32-rubin-dynamo.md)）讲 Rubin 时代 kernel 要随硬件和模型重写，本篇回到 Tensor Core 本身，看这种重写从哪一代就开始了。

## 导读 · 先给结论

- **每 SM 速率每代翻倍**。每 SM 每时钟 FP16 乘加从 V100 的 512 次到 A100 的 1,024 次、H100 的 2,048 次（第 1 章）。[[2]](https://images.nvidia.com/content/volta-architecture/pdf/volta-architecture-whitepaper.pdf)[[3]](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/)[[4]](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)
- **Volta 定下分工**。V100 有 640 个 Tensor Core，CUDA 9 的 `wmma` 让一个 warp 做 16×16 的矩阵乘；`mma.sync.m8n8k4` 从 `sm_70` 就有（第 2 章）。[[2]](https://images.nvidia.com/content/volta-architecture/pdf/volta-architecture-whitepaper.pdf)[[5]](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)
- **Turing 变的是精度和形状**。T4 的 FP16、INT8、INT4 分别是 65、130、260，带宽约 320 GB/s，脊点约 203（第 3 章）。[[6]](https://www.nvidia.com/en-us/data-center/tesla-t4/)
- **Ampere 让搬运异步**。A100 稠密 FP16 312 TFLOPS，`cp.async` 把数据直接装进共享内存、不经过寄存器（第 4 章）。[[3]](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/)
- **Hopper 把乘加和搬运都放大**。`wgmma` 由四个 warp 一起发，TMA 一条指令搬整块，少量线程就能用满带宽（第 5 章）。[[5]](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)[[4]](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)
- **三笔账和三层重写**。脊点从 138.9 涨到 295.4，发射节奏和共享内存读取量每代翻倍；指令、布局、流水三层都要改，`sm_90a` 的代码不能在后续世代运行（第 6、7 章）。[[5]](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)[[7]](https://raw.githubusercontent.com/NVIDIA/cutlass/main/media/docs/cpp/efficient_gemm.md)
- **五步案例**。FlashAttention-2 在 H100 上利用率 35%，FlashAttention-3 改用 Hopper 的写法后最高 740 TFLOPs/s、利用率 74.8%（第 8 章）。[[8]](https://arxiv.org/abs/2407.08608)

![乘加单元每代变快，kernel 要跟着重写搬运和同步](assets/33-tensor-core-generations/fig-01.svg)

**📎 与系列其他文档的分工**：GPU-02（[GPU-02｜硬件｜性能账本：Roofline、算术强度与三类瓶颈](./02-ledger.md)）讲 Roofline 和脊点。GPU-05（[GPU-05｜硬件｜GEMM 逐步优化：从朴素循环到 warp 分块](./05-gemm.md)）讲 GEMM 的分块。GPU-06（[GPU-06｜硬件｜Tensor Core 与低精度：从 mma 到 FP8 和 FP4](./06-tensor-core.md)）讲 Tensor Core 指令与 FP8、FP4，以及 Blackwell 的 tcgen05 和 Tensor Memory。GPU-07（[GPU-07｜硬件｜Triton、CUTLASS 与 CuTe DSL](./07-dsl.md)）讲 Triton、CUTLASS 和 CuTe。GPU-08（[GPU-08｜硬件｜注意力内核](./08-attention.md)）讲注意力 kernel。本篇只讲 Volta 到 Hopper 每代改了什么、kernel 为什么要跟着重写。

## 第 1 章 · 这一层在等什么：乘加单元每代翻倍，喂数据的路径要跟着重写

Tensor Core 是 SM 里专做小矩阵乘加的单元。从 Volta 到 Hopper，它每个时钟能做的乘加次数一代比一代多，但每次乘加需要的操作数仍然要从 HBM 经过共享内存、寄存器送进来。乘加单元变快以后，旧 kernel 里“先搬、再算”的写法会让它空等。本章先把四代的乘加速率换到同一个口径，再说明这种空等在时间账里记在哪一项。

### 每个 SM 每个时钟能做多少次乘加

按白皮书，V100 每个 SM 有 8 个 Tensor Core，每个每时钟做 64 次 FP16 乘加（FMA），一个 SM 合计 512 次[[2]](https://images.nvidia.com/content/volta-architecture/pdf/volta-architecture-whitepaper.pdf)。Turing 的 SM 同样是 8 个 Tensor Core、每个 64 次[[9]](https://images.nvidia.com/aem-dam/en-zz/Solutions/design-visualization/technologies/turing-architecture/NVIDIA-Turing-Architecture-Whitepaper.pdf)，每 SM 每时钟也是 512 次。A100 改成每 SM 4 个 Tensor Core，每个 256 次，合计 1024 次，白皮书写明这是 Volta 和 Turing 每 SM 算力的 2 倍[[3]](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/)。Hopper 的技术博客写明，同数据类型下 H100 每个 SM 的矩阵乘加速率是 A100 的 2 倍，用 FP8 时是 4 倍[[4]](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)，即每 SM 每时钟 2048 次 FP16 乘加。

一次乘加算两次浮点运算，所以四代每 SM 每时钟的 FP16 运算量是 1024、1024、2048、4096 次。三代里翻了两番，而 SM 的数量只从 V100 的 80 个[[2]](https://images.nvidia.com/content/volta-architecture/pdf/volta-architecture-whitepaper.pdf)涨到 H100 的 132 个[[4]](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)。整卡峰值的增长主要来自每个 SM 内部变快。

![每个 SM 每时钟的乘加，三代里翻了两番](assets/33-tensor-core-generations/fig-02.svg)

### 峰值等于 SM 数乘每 SM 速率乘时钟

整卡稠密 FP16 峰值满足：

$$
F_{\text{peak}} = N_{\text{SM}} \times R_{\text{FMA/SM}} \times 2 \times f_{\text{clk}}
$$

这几个数可以互相核对。V100 有 80 个 SM、加速时钟 1,530 MHz[[3]](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/)，$`80 \times 512 \times 2 \times 1.53\text{ GHz} \approx 125.3\text{ TFLOPS}`$，和白皮书的 125 Tensor TFLOPS 一致[[2]](https://images.nvidia.com/content/volta-architecture/pdf/volta-architecture-whitepaper.pdf)。A100 有 108 个 SM、加速时钟 1,410 MHz[[3]](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/)，$`108 \times 1024 \times 2 \times 1.41\text{ GHz} \approx 311.9\text{ TFLOPS}`$，和稠密 FP16 的 312 一致[[3]](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/)。H100 规格页给的 FP16 是带稀疏的 1,979 TFLOPS[[10]](https://www.nvidia.com/en-us/data-center/h100/)，稠密减半为 989.5；按 132 个 SM 和每 SM 2,048 次乘加反推，时钟约 1.83 GHz。后面所有「每 SM 每时钟」的推算都建立在这套核对过的口径上。

每 SM 速率翻倍，意味着同一个 SM 每个时钟要拿到的操作数也翻倍。操作数从 HBM 到共享内存、从共享内存到寄存器，每一段都要有指令去搬。A100 以前，这些搬运由做计算的同一批线程发出，和乘加指令排在同一条指令流里。PTX 文档对 Volta 时代的 `mma.sync.m8n8k4` 有一句提醒：它针对 `sm_70` 优化，在其他架构上性能可能大幅下降[[5]](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)。旧指令在新卡上能跑，但跑不快；把 A100 上调好的 kernel 直接搬到 H100 上，它并不会按峰值比例自动提速，第 8 章的 FlashAttention-2 利用率跌到 35% 就是直接例证。

放进时间账：在 $`T = T_{\text{compute}} + W_{\text{mem}} + W_{\text{host}} + W_{\text{comm}} + W_{\text{idle}}`$ 里，Tensor Core 忙着的时间是 $`T_{\text{compute}}`$；它算完一块、下一块操作数还没到寄存器的时间属于「搬运与计算串行」，记在 $`W_{\text{mem}}`$。每代乘加变快，$`T_{\text{compute}}`$ 缩短，如果搬运和同步方式不变，$`W_{\text{mem}}`$ 在总时间里的占比就必然放大。

## 第 2 章 · Volta：一个 warp 做一块 16×16 的矩阵乘

Volta 是第一代带 Tensor Core 的数据中心 GPU。它定下了后面几代沿用的分工：矩阵乘以 warp 为单位发出，操作数先放进每个线程的寄存器，再交给 Tensor Core。本章看 V100 的规格、它的编程接口，以及在这一代就已经存在的“搬运和计算排在同一条指令流里”的问题。

### V100 的规格与编程接口

V100 用 80 个 SM[[2]](https://images.nvidia.com/content/volta-architecture/pdf/volta-architecture-whitepaper.pdf)，共 640 个 Tensor Core，每个 SM 8 个[[2]](https://images.nvidia.com/content/volta-architecture/pdf/volta-architecture-whitepaper.pdf)；每个 Tensor Core 每时钟做 64 次 FMA，一个 SM 的 8 个合计 512 次[[2]](https://images.nvidia.com/content/volta-architecture/pdf/volta-architecture-whitepaper.pdf)。整卡 Tensor 峰值 125 TFLOPS，显存带宽 900 GB/s[[2]](https://images.nvidia.com/content/volta-architecture/pdf/volta-architecture-whitepaper.pdf)。按 GPU-02（[GPU-02｜硬件｜性能账本：Roofline、算术强度与三类瓶颈](./02-ledger.md)）的 Roofline，脊点约 125 ÷ 0.9 ≈ 139 FLOP/B：一个 kernel 每从 HBM 读一个字节，要做 139 次以上的运算，才不受带宽限制。

编程接口上，Volta 的 Tensor Core 在 CUDA 9 里以 warp 级矩阵运算（wmma）的形式提供[[2]](https://images.nvidia.com/content/volta-architecture/pdf/volta-architecture-whitepaper.pdf)，白皮书写明这个接口假定矩阵是 16×16，由 warp 的全部 32 个线程共同持有[[2]](https://images.nvidia.com/content/volta-architecture/pdf/volta-architecture-whitepaper.pdf)。一次 wmma 的 m16n16k16 运算做 16 × 16 × 16 = 4096 次乘加。PTX 层面还有更底层的 mma.sync.m8n8k4，FP16 版本要求 sm_70 或更高[[5]](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)，也就是从 Volta 起就有，并不是 Turing 才引入的。

![Volta 的主循环：搬运和乘加由同一批线程发出](assets/33-tensor-core-generations/fig-03.svg)

### 这一代就埋下的等待

一个 wmma kernel 的主循环大致是：线程从全局内存读一块 A 和 B，写进共享内存，同步；再用 wmma 的 load 把共享内存里的数据装进寄存器里的 fragment，调用 mma，循环推进 K 维；最后把结果 store 回去。读全局内存、写共享内存、装 fragment 这几步，都是计算线程自己发出的普通指令，它们和乘加指令共用同一批线程的发射机会和寄存器。

按每 SM 每时钟 512 次乘加算，一个 SM 每 8 个时钟就要发出一条 m16n16k16 的 wmma 运算，才能让 Tensor Core 不停（主编估算，见第 6 章）。这个节奏在 V100 上还有余量，因为搬运指令可以插在乘加指令之间。常用的补救是双缓冲：CUTLASS 文档描述，共享内存里放两块，一块给当前的矩阵运算用，另一块接收为下一轮主循环装载的数据[[7]](https://raw.githubusercontent.com/NVIDIA/cutlass/main/media/docs/cpp/efficient_gemm.md)；但搬运仍由计算线程自己发出。到后面几代，每 SM 的乘加速率翻了两番，同样的写法就排不开了。PTX 文档专门提醒 mma.sync.m8n8k4 针对 sm_70 优化，在其他架构上性能可能大幅下降[[5]](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)，这是指令层面“为某一代写”的直接证据。

放进时间账：V100 上 kernel 的 $`W_{\text{mem}}`$ 主要来自 HBM 带宽和共享内存的装载，脊点约 138.9，矩阵够大的 GEMM 可以落在计算一侧。搬运和计算串在同一条指令流里，这一代还不显眼，但它决定了后面每一代要改的地方。写 `wmma` 代码时切忌把 fragment 当成可以随意按索引读写的普通数组——PTX 文档写明 `wmma.mma` 寄存器参数持有的是「未指定布局」的 fragment[[5]](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)，逐元素后处理应先 store 回共享内存，或改用文档公开了线程映射关系的 `mma.sync`。

## 第 3 章 · Turing：乘加单元没变快，变的是精度和指令形状

Turing 的 Tensor Core 每 SM 每时钟的 FP16 乘加次数和 Volta 一样，变化在两处：多了 INT8 和 INT4 两种整数精度，PTX 里多了 m16n8k8 这类新形状和配套的 ldmatrix。推理用的 T4 是这一代的数据中心卡。本章用 T4 说明一件容易被忽略的事：乘加速率不变，带宽变低，脊点照样会往上走。

### T4 的规格

白皮书写明 Turing 的 Tensor Core 增加了 INT8 和 INT4 精度模式[[9]](https://images.nvidia.com/aem-dam/en-zz/Solutions/design-visualization/technologies/turing-architecture/NVIDIA-Turing-Architecture-Whitepaper.pdf)；每个 SM 有 64 个 CUDA 核和 8 个 Tensor Core[[9]](https://images.nvidia.com/aem-dam/en-zz/Solutions/design-visualization/technologies/turing-architecture/NVIDIA-Turing-Architecture-Whitepaper.pdf)，每个 Tensor Core 用 FP16 输入时每时钟最多 64 次 FMA[[9]](https://images.nvidia.com/aem-dam/en-zz/Solutions/design-visualization/technologies/turing-architecture/NVIDIA-Turing-Architecture-Whitepaper.pdf)。T4 有 2560 个 CUDA 核和 320 个 Tensor Core[[9]](https://images.nvidia.com/aem-dam/en-zz/Solutions/design-visualization/technologies/turing-architecture/NVIDIA-Turing-Architecture-Whitepaper.pdf)，按每 SM 8 个折算是 40 个 SM。规格页给出 FP16 65 TFLOPS、INT8 130 TOPS、INT4 260 TOPS[[6]](https://www.nvidia.com/en-us/data-center/tesla-t4/)，显存带宽 320+ GB/s[[6]](https://www.nvidia.com/en-us/data-center/tesla-t4/)。按 40 × 512 × 2 反推，65 TFLOPS 对应的时钟约 1.59 GHz（主编推断）。

数据类型每减半一次，吞吐翻一倍：FP16 到 INT8 是 65 到 130，INT8 到 INT4 是 130 到 260[[6]](https://www.nvidia.com/en-us/data-center/tesla-t4/)。这和后面几代 FP8、FP4 的规律相同：Tensor Core 按位宽给吞吐，操作数位数少一半，同样的数据通路每时钟能送进的元素就多一倍。

![T4：位宽减半，吞吐翻倍；带宽低，脊点反而更高](assets/33-tensor-core-generations/fig-04.svg)

### 新形状与 ldmatrix

PTX 文档列出，FP16 的 mma 形状 m16n8k8 要求 sm_75 或更高[[5]](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)，INT8 的 m8n8k16 也要求 sm_75[[5]](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)；ldmatrix 同样要求 sm_75[[5]](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)。ldmatrix 的作用是由一个 warp 协作，把一个或多个矩阵从共享内存装进 mma 指令要用的寄存器[[5]](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)。和 Volta 上逐线程用普通 load 装 fragment 相比，它把“共享内存到寄存器”这一段变成了一条专用指令，布局也由文档写明，kernel 作者可以据此安排共享内存的排布、避免 bank 冲突。

对 kernel 作者来说，这意味着为 Volta 写的 m8n8k4 主循环要改。PTX 文档写明 m8n8k4 针对 sm_70 优化，在其他架构上性能可能大幅下降[[5]](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)。所以从 Volta 搬到 Turing，主循环里的 mma 形状、fragment 的装载方式要一起换。这是第一次“同一个算子，换一代卡要换一套指令”。

### 脊点为什么反而更高

T4 的 FP16 脊点约 65 ÷ 0.32 ≈ 203 FLOP/B，比 V100 的 139 还高，尽管 T4 的峰值只有 V100 的一半左右。原因是 T4 的显存带宽只有 320 GB/s 左右[[6]](https://www.nvidia.com/en-us/data-center/tesla-t4/)。脊点是峰值除以带宽，两者一起决定；只看乘加速率会误判 kernel 落在哪一侧。在 T4 上做推理，小批量的矩阵乘大多落在带宽一侧，INT8 量化省下的字节比省下的乘加更有用。

放进时间账：Turing 没有让 $`T_{\text{compute}}`$ 在同精度下变短，但 INT8、INT4 让同样字节数里装下更多元素，直接压小 $`W_{\text{mem}}`$。把 Volta 上调好的 kernel 原样搬到 T4 上通常会大跌眼镜，原因恰恰有二：`mma.sync.m8n8k4` 在 `sm_70` 以外架构上会显著掉速，且 T4 脊点高达 203.1，必须先按脊点确认瓶颈，在带宽侧切 INT8、在计算侧换 `m16n8k8` 与 `ldmatrix`。

## 第 4 章 · Ampere：每个 Tensor Core 大了四倍，搬运第一次可以异步

A100 是这条线上变化最大的一代之一。每个 Tensor Core 每时钟的乘加次数变成 Volta 的 4 倍，每 SM 的算力翻倍；同时，搬运这一侧第一次有了专门的异步指令 cp.async 和共享内存里的异步屏障。本章看规格、新的数据类型和稀疏，再看 cp.async 改变了主循环的哪一段。

### 规格与数据类型

A100 的第三代 Tensor Core 每个每时钟做 256 次 FP16/FP32 乘加[[3]](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/)；每 SM 4 个，合计 1024 次稠密乘加，是 Volta 和 Turing 每 SM 的 2 倍[[3]](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/)。整卡 108 个 SM、432 个 Tensor Core[[3]](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/)，加速时钟 1410 MHz[[3]](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/)。稠密 FP16 Tensor 峰值 312 TFLOPS，带稀疏 624[[3]](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/)；显存 40 GB HBM2，带宽 1555 GB/s[[3]](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/)。FP16 脊点约 312 ÷ 1.555 ≈ 201 FLOP/B。

数据类型上，A100 新增 TF32：峰值 156 TFLOPS[[3]](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/)，而普通 FP32 只有 19.5 TFLOPS[[3]](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/)，博客写明 TF32 比 V100 的 FP32 FMA 快 10 倍[[3]](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/)。BF16 的 mma 形状 m16n8k8 和 m16n8k16 要求 sm_80[[5]](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)，TF32 的 m16n8k4 和 m16n8k8 也要求 sm_80[[5]](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)；FP16 的 m16n8k16 同样从 sm_80 起才有[[5]](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)。一条 m16n8k16 做 16 × 8 × 16 = 2048 次乘加。

稀疏方面，A100 定义了 2:4 结构化稀疏：每 4 个元素里最多 2 个非零[[3]](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/)，满足这个结构的矩阵，Tensor Core 吞吐翻倍[[3]](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/)。这就是规格表里 312 和 624 两个数的来源。比较不同代的峰值时，要先确认两边都是稠密口径。

![A100 的 cp.async：全局内存直接进共享内存，不经过寄存器](assets/33-tensor-core-generations/fig-05.svg)

### cp.async：搬运不再经过寄存器

Volta 和 Turing 上，把一块数据从全局内存搬进共享内存，要由线程先 load 到寄存器，再 store 到共享内存。博客写明，A100 新增的异步拷贝指令把数据直接从全局内存装进共享内存，可以绕过 L1，并且不再需要经过寄存器文件[[3]](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/)。PTX 里这条指令是 cp.async：源地址在全局内存，目的地址在共享内存[[5]](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)，要求 sm_80 或更高[[5]](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)。配套的是基于共享内存的屏障单元[[3]](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/)，PTX 里叫 mbarrier，它是建在共享内存里的屏障[[5]](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)。CUDA 11 开始为这些新数据类型、稀疏、异步拷贝和屏障指令提供编程支持[[3]](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/)。

这改变了主循环的形状。线程发出 cp.async 以后不必等数据到达，可以接着对上一块数据做 mma；等到要用下一块时，再用 cp.async 的等待指令或屏障确认它已到达。CUTLASS 文档描述的就是这种双缓冲：共享内存里放两块，一块给当前的矩阵运算用，另一块接收从全局内存为下一轮主循环装载的数据[[7]](https://raw.githubusercontent.com/NVIDIA/cutlass/main/media/docs/cpp/efficient_gemm.md)。把流水线拉深到三四级，就能把 HBM 的延迟藏到计算后面。

但发出 cp.async 的仍然是做计算的那批线程，每条指令搬的量很小，地址也要线程自己算。每 SM 每时钟要喂 1024 次乘加，搬运指令和 mma、ldmatrix 抢同一批 warp 的发射机会。第 6 章会算出，这个压力到 H100 上再翻一倍。

放进时间账：`cp.async` 让「全局内存到共享内存」这一段可以和计算重叠，$`W_{\text{mem}}`$ 里属于 HBM 延迟的那部分能藏起来；寄存器不再中转，也给计算留出了寄存器。还藏不掉的是地址计算和搬运指令本身占用的发射机会。核算 A100 利用率时注意不要拿带 2:4 稀疏的 624 TFLOPS 作稠密 GEMM 的分母，稠密天花板应始终用 312 TFLOPS。

## 第 5 章 · Hopper：四个 warp 一起发一条乘加，搬运交给 TMA

H100 的每 SM 乘加速率又翻了一倍。这一次，NVIDIA 没有只把指令形状再放大一点，而是把乘加和搬运都改成了异步的、粒度更大的操作：乘加由四个 warp 组成的 warpgroup 一起发出，搬运由专门的 TMA 单元按整块完成，同步用带事务计数的屏障。本章看这三件事分别解决什么问题。

### 规格

H100 SXM5 有 132 个 SM，每 SM 4 个第四代 Tensor Core，共 528 个[[4]](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)。同数据类型下每 SM 的矩阵乘加速率是 A100 的 2 倍，FP8 是 4 倍[[4]](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)，即每 SM 每时钟 2048 次 FP16 乘加，平均每个 Tensor Core 512 次（主编推断）。规格页上 FP16 和 BF16 都是 1979 TFLOPS、FP8 是 3958 TFLOPS，都带星号[[10]](https://www.nvidia.com/en-us/data-center/h100/)，星号注明是带稀疏的数字[[10]](https://www.nvidia.com/en-us/data-center/h100/)；稠密口径减半，FP16 约 989.5、FP8 约 1979。显存带宽 3.35 TB/s[[10]](https://www.nvidia.com/en-us/data-center/h100/)，FP16 脊点约 989.5 ÷ 3.35 ≈ 295 FLOP/B。

### wgmma：乘加的粒度从 warp 变成 warpgroup

PTX 文档定义，warpgroup 是四个连续的 warp，第一个 warp 的编号是 4 的倍数[[5]](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)。wgmma.mma_async 在整个 warpgroup 上做矩阵乘加[[5]](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)：warpgroup 里的所有线程一起把 A、B、D 放进寄存器或共享内存，再发出乘加[[5]](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)。FP16 的稠密形状从 m64n8k16、m64n16k16 一直到 m64n256k16，N 按 8 递增[[5]](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)。一条 m64n256k16 做 64 × 256 × 16 = 262144 次乘加，是 mma.sync m16n8k16 的 128 倍；摊到 warpgroup 里的每个 warp，也是 32 倍。

两点变化最关键。其一，B 矩阵（以及可选的 A）可以直接从共享内存读，不必先用 ldmatrix 装进寄存器，“共享内存到寄存器”这一段的指令没有了。其二，它是异步的：发出以后线程可以去做别的事，要用结果之前，必须用 wgmma.commit_group 和 wgmma.wait_group 等这批乘加完成[[5]](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)。wgmma 要求 sm_90a[[5]](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)，后缀 a 的含义见第 7 章。

![Hopper：乘加、搬运、同步三样都换成大粒度的异步操作](assets/33-tensor-core-generations/fig-06.svg)

### TMA、线程块集群和事务屏障

TMA（Tensor Memory Accelerator）是一个新的硬件单元，在全局内存和共享内存之间高效地搬大块数据，还支持集群内线程块之间的异步拷贝[[4]](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)。博客写明，用 TMA 只需要少量 CUDA 线程就能用满 H100 的全部内存带宽，其余线程可以专心做计算[[4]](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)。PTX 里对应的是 cp.async.bulk.tensor，它发起一次张量数据的异步拷贝[[5]](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)，线程只需发出一条指令描述要搬的整块，不必每个线程各算各的地址。和 A100 上每个线程各自发 cp.async 相比，搬运从“很多条小指令”变成“一条描述整块的指令”。

配套的有两样。异步事务屏障用来做原子的数据搬运和同步[[4]](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)：CUTLASS 文档描述，TMA 把数据写进共享内存以后，会更新这一级缓冲对应的屏障，通知等待的线程缓冲已经填好[[7]](https://raw.githubusercontent.com/NVIDIA/cutlass/main/media/docs/cpp/efficient_gemm.md)。线程块集群让多个 SM 上同时运行的线程块可以同步并协作地取数和交换数据[[4]](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)，分布式共享内存让 SM 之间直接读写彼此的共享内存[[4]](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)，同一块数据可以由集群里的一个线程块取来、多个线程块共用。

放进时间账：`wgmma` 和 TMA 都是异步的，搬运、乘加、softmax 这类其他运算可以由不同的 warp 并行推进，$`W_{\text{mem}}`$ 能藏到 $`T_{\text{compute}}`$ 后面；发射乘加和搬运所需的指令数大幅减少，计算线程不再被搬运占住。同 A100 一样，核算 H100 稠密 FP16 利用率的分母是 989.5 TFLOPS，而不是规格页带星号的稀疏口径 1,979 TFLOPS[[10]](https://www.nvidia.com/en-us/data-center/h100/)。代价则是 kernel 的整体结构要重来，见第 7 章。

## 第 6 章 · 乘加涨得比带宽快：三笔账算出“等搬运”从哪来

前四章逐代讲了改了什么。本章换个角度，把四代放在一起算三笔账：整卡的脊点、每个 SM 发射乘加指令的节奏、每个 SM 从共享内存取操作数的速度。三笔账都指向同一个结论：乘加单元涨得比喂数据的路径快，旧写法会在新卡上等搬运。全部是主编按规格做的估算，计算见代码。

### 第一笔账：脊点往右走

FP16 稠密脊点（峰值除以 HBM 带宽）：V100 约 139，T4 约 203，A100 约 201，H100 约 295 FLOP/B。从 V100 到 H100，峰值涨了约 7.92 倍（125 到 989.5[[2]](https://images.nvidia.com/content/volta-architecture/pdf/volta-architecture-whitepaper.pdf)[[10]](https://www.nvidia.com/en-us/data-center/h100/)），带宽只涨了约 3.72 倍（0.9 到 3.35 TB/s[[2]](https://images.nvidia.com/content/volta-architecture/pdf/volta-architecture-whitepaper.pdf)[[10]](https://www.nvidia.com/en-us/data-center/h100/)），脊点涨了约 2.13 倍。从 A100 到 H100，峰值约 3.17 倍，带宽约 2.15 倍[[3]](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/)[[10]](https://www.nvidia.com/en-us/data-center/h100/)。同一个 GEMM，在 V100 上落在计算一侧，到 H100 上可能就落在带宽一侧；分块要更大，数据在片上的复用要更多，GPU-05（[GPU-05｜硬件｜GEMM 逐步优化：从朴素循环到 warp 分块](./05-gemm.md)）讲的分块参数每代都要重调。

![三笔账：乘加涨得比喂数据的路径快](assets/33-tensor-core-generations/fig-07.svg)

### 第二笔账：每个 SM 多久要发一条乘加

用每条指令的乘加次数除以每 SM 每时钟的乘加次数，可以得到“每隔几个时钟就要发一条，Tensor Core 才不停”。wmma 的 m16n16k16 是 4096 次乘加，V100 上一个 SM 每 8 个时钟要发一条。mma.sync 的 m16n8k16 是 2048 次（从 sm_80 起才有[[5]](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)），A100 上每 SM 每 2 个时钟一条；同一条指令放到 H100 上，每 SM 每个时钟就要一条。每条 mma 之前还要有 ldmatrix 把操作数装进寄存器、有 cp.async 把下一块搬进共享内存，这些指令和 mma 抢同一批 warp 的发射机会。

wgmma 的 m64n256k16 是 262144 次乘加[[5]](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)，H100 上一个 SM 每 128 个时钟发一条就够了。指令数降了两个数量级，搬运又交给了 TMA，做计算的 warp 才有余力去做 softmax、类型转换这些乘加以外的工作。这是 Hopper 把乘加粒度放大到 warpgroup 的直接原因。

### 第三笔账：共享内存每时钟要送出多少字节

对分块尺寸 $`(T_M, T_N)`$、单步 $`K`$ 切片宽度为 $`T_K`$ 的 FP16（2 字节）主循环，每读 1 字节共享内存可支撑的 FMA 次数与每 SM 每时钟所需共享内存读取带宽分别为：

$$
\text{FMA/B}_{\text{SMEM}} = \frac{T_M T_N T_K}{2\,(T_M + T_N)\,T_K} = \frac{T_M T_N}{2\,(T_M + T_N)}, \qquad B_{\text{SMEM/clk}} = \frac{R_{\text{FMA/SM}}}{\text{FMA/B}_{\text{SMEM}}} = \frac{2\,(T_M + T_N)\,R_{\text{FMA/SM}}}{T_M T_N}
$$

运行 `33-tensor-core-generations/sim_tc_generations.py`，一次算出四代规格核对表以及三笔账的全部结果：

```bash
cd 33-tensor-core-generations
python3 sim_tc_generations.py
```

```text
=== 1. Four-Generation Tensor Core Ledger (Dense FP16) ===
GPU                Arch   SMs FMA/SM  Peak(TF) Calc(TF) BW(TB/s)  Ridge
Tesla V100 SXM2   sm_70    80    512     125.0    125.3    0.900  138.9
Tesla T4          sm_75    40    512      65.0     65.0    0.320  203.1
A100 40GB SXM     sm_80   108   1024     312.0    311.9    1.555  200.6
H100 SXM5        sm_90a   132   2048     989.5    989.4    3.350  295.4
V100 -> H100: peak 7.92x, BW 3.72x, ridge 2.13x

=== 2. Ledger 2: MMA Issue Interval per SM to Keep Tensor Core Busy ===
Instruction                         FMA/inst  Cycles/SM
V100 wmma m16n16k16                     4096        8.0
A100 mma.sync m16n8k16                  2048        2.0
H100 mma.sync m16n8k16 (legacy)         2048        1.0
H100 wgmma m64n256k16 (native)        262144      128.0

=== 3. Ledger 3: SMEM Operand Read Pressure (FP16, tile 64x64) ===
V100 :  32.0 B/clk  |  A100 :  64.0 B/clk  |  H100 : 128.0 B/clk
H100 tile sweep: 32x32->256.0 | 64x64->128.0 | 64x128->96.0 | 64x256->80.0 | 128x256->48.0 B/clk
```

如果沿用 64×64 输出块，每 SM 每时钟要从共享内存读出的字节从 V100 的 32.0 B/clk 翻到 A100 的 64.0 B/clk、H100 的 128.0 B/clk，而且在 `mma.sync` 写法里还要全部经过寄存器；换用 `wgmma` 后 B 直接从共享内存读[[5]](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)，同时把分块拉大到 64×256 或 128×256，共享内存读取压力立刻压回 80.0 B/clk 和 48.0 B/clk。

三笔账合起来：峰值涨幅（7.92×）大于 HBM 带宽涨幅（3.72×），脊点右移 2.13×；每 SM 乘加速率每代翻倍，旧指令的发射节奏和共享内存读取带宽跟着翻倍。这也是为什么只看 HBM 脊点判断「计算受限」的大 GEMM 在新卡上仍可能利用率不高——卡住 Tensor Core 的往往是片上的发射间隔或共享内存读取。放进时间账：第一笔账对应 HBM 侧的 $`W_{\text{mem}}`$，第二、三笔对应片上的 $`W_{\text{mem}}`$ 与指令发射空转，kernel 只有按这一代结构重写才能把它们全部喂饱。

## 第 7 章 · 每代要重写的三层：指令、操作数布局、同步与流水

前面几章分别讲了每代的新指令。对写 kernel 的人来说，问题是：从上一代搬到下一代，要改哪些地方，哪些可以保留。本章把要改的东西分成三层，逐层对照四代，再说明为什么 Hopper 的 kernel 不能原样带到下一代。GEMM 的分块方法交给 GPU-05（[GPU-05｜硬件｜GEMM 逐步优化：从朴素循环到 warp 分块](./05-gemm.md)），CUTLASS、Triton 的抽象交给 GPU-07（[GPU-07｜硬件｜Triton、CUTLASS 与 CuTe DSL](./07-dsl.md)），本章只讲每代必须改的部分。

### 指令层：每代都有新形状

Volta 的 FP16 mma 是 m8n8k4，要求 sm_70[[5]](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)，一个 warp 一次做 4 个 8×8×4 的乘加[[5]](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)；Turing 加了 FP16 的 m16n8k8 和 INT8 的 m8n8k16，要求 sm_75[[5]](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)；Ampere 加了 FP16 的 m16n8k16，以及 BF16、TF32 的形状，要求 sm_80[[5]](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)；Hopper 的 wgmma 是 m64nNk16，要求 sm_90a[[5]](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)。旧形状在新卡上大多还能编译运行，但 PTX 文档对 m8n8k4 写明，它针对 sm_70 优化，在其他架构上性能可能大幅下降[[5]](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)。能跑和跑得快是两回事。

Hopper 这一代还多了一层约束。PTX 文档说明，带后缀 a 的目标（如 sm_90a）包含只在该架构上支持的特性，不遵循向后兼容的分层模型，为它生成的 PTX 不能在后续世代的设备上运行[[5]](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)。wgmma 只在 sm_90a 上有[[5]](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)，所以用 wgmma 写的 kernel，到下一代 GPU 上必须换指令重写，不会像以前那样“慢一点但能跑”。

![每代要重写的三层：指令、操作数布局、同步与流水](assets/33-tensor-core-generations/fig-08.svg)

### 操作数布局层：寄存器还是共享内存

Volta 的 wmma 里，寄存器参数持有的 fragment 布局是未指定的[[5]](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)，作者只能整块读写。mma.sync 在 PTX 文档里逐个形状写明了矩阵元素怎样分布到 warp 的各个线程[[5]](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)，Turing 起再配合 ldmatrix 从共享内存按 mma 要求的布局装进寄存器[[5]](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)，作者要自己安排共享内存的排布。Ampere 的 cp.async 让数据从全局内存直接进共享内存、不经过寄存器[[3]](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/)，但从共享内存进寄存器仍靠 ldmatrix。Hopper 的 wgmma 可以把操作数放在寄存器或共享内存[[5]](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)，共享内存里的布局要符合 wgmma 的描述符要求，于是共享内存的排布方式又要重新设计一遍。

### 同步与流水层：从双缓冲到按 warp 分工

Ampere 风格的流水，CUTLASS 文档描述为两级双缓冲：共享内存里两块，一块给当前计算、一块接收下一轮的数据[[7]](https://raw.githubusercontent.com/NVIDIA/cutlass/main/media/docs/cpp/efficient_gemm.md)；寄存器里也有两份 fragment。所有 warp 既搬运又计算。从 Hopper 开始，CUTLASS 3.0 引入了 warp 分工（warp specialization）[[7]](https://raw.githubusercontent.com/NVIDIA/cutlass/main/media/docs/cpp/efficient_gemm.md)：一个线程块分成两组 warp[[7]](https://raw.githubusercontent.com/NVIDIA/cutlass/main/media/docs/cpp/efficient_gemm.md)，生产者 warpgroup 用 TMA 把数据从全局内存装进共享内存缓冲[[7]](https://raw.githubusercontent.com/NVIDIA/cutlass/main/media/docs/cpp/efficient_gemm.md)，消费者 warpgroup 用 wgmma 计算，双方用异步流水的屏障交接，TMA 写完会更新对应缓冲的屏障[[7]](https://raw.githubusercontent.com/NVIDIA/cutlass/main/media/docs/cpp/efficient_gemm.md)。在此基础上的“乒乓”设计，让两个消费者 warpgroup 各算一块输出，一个做收尾写回时另一个在做乘加，以尽量让 Tensor Core 一直忙[[7]](https://raw.githubusercontent.com/NVIDIA/cutlass/main/media/docs/cpp/efficient_gemm.md)。

同步原语也随之变化：Volta 和 Turing 主要靠线程块级的同步，Ampere 有了共享内存里的 mbarrier[[5]](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)，Hopper 的事务屏障把数据搬运和同步合在一起[[4]](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)。主循环的骨架、每个 warp 的角色、屏障放在哪里，都要按这一代重写。

到 Blackwell 这一步还会再变。CUTLASS 文档写明，Blackwell SM100 的 kernel 采用了很不一样的 warp 分工结构，不过生产者和消费者分开的思路仍然适用[[7]](https://raw.githubusercontent.com/NVIDIA/cutlass/main/media/docs/cpp/efficient_gemm.md)。细节交给 GPU-06（[GPU-06｜硬件｜Tensor Core 与低精度：从 mma 到 FP8 和 FP4](./06-tensor-core.md)）。

放进时间账：三层里，指令层决定 $`T_{\text{compute}}`$ 能不能到峰值，布局层和流水层决定 $`W_{\text{mem}}`$ 能藏掉多少。即便只调用现成库，也不能以为换了新卡就能全自动吃到红利——库里往往只有热点算子按新架构重写过，其余算子仍在跑旧的通用实现，上线前必须用 profiler 把热点 kernel 名称和目标架构逐个拉出来核对。

## 第 8 章 · 五步案例：为 Ampere 写的注意力 kernel 在 H100 上只用到 35%

本章用一个有公开前后数字的案例走完五步：FlashAttention-2 是按 Ampere 的写法实现的注意力 kernel，放到 H100 上利用率只有 35%；FlashAttention-3 按 Hopper 的指令和流水重写后，FP16 最高到 740 TFLOPs/s。选注意力而不选 GEMM，是因为它有论文给出的逐项消融数据，每一步改动带来多少收益都能对上。数字全部来自 FlashAttention-3 论文，注意力 kernel 的算法本身交给 GPU-08（[GPU-08｜硬件｜注意力内核](./08-attention.md)）。

### 定天花板与测实际

天花板有两个。论文写明 H100 SXM5 的 FP16 矩阵乘是 989 TFLOPS，而指数这类特殊函数只有 3.9 TFLOPS[[1]](https://arxiv.org/html/2407.08608v2)，相差约 254 倍。注意力里有两个矩阵乘，中间夹着 softmax 的指数运算；矩阵乘吃满 Tensor Core 时，softmax 的指数运算就算量很小，也可能因为单元慢而拖住整体。

实际值：论文摘要写明 FlashAttention-2 在 H100 上利用率只有 35%[[8]](https://arxiv.org/abs/2407.08608)，按 989 折算约 346 TFLOPS（主编推算）；正文对比说，优化过的 GEMM kernel 在 H100 上能到 80% 到 90%[[1]](https://arxiv.org/html/2407.08608v2)。同一张卡上，矩阵乘能跑到八九成，注意力只有三成多，差距不在 Tensor Core 本身。

### 定位等待

论文给出两层原因。实现层面，FlashAttention-2 在调用 Tensor Core 时用的是 Ampere 的指令，没有换成 Hopper 专用的指令[[1]](https://arxiv.org/html/2407.08608v2)，也就是第 7 章说的指令层没有改。更根本的是算法层面：它遵循一个简化的同步模型，设计里没有显式利用异步和低精度[[1]](https://arxiv.org/html/2407.08608v2)。按第 6 章的三笔账看，搬运由计算线程自己发、和乘加串行，softmax 又和两个矩阵乘串行，Tensor Core 有大段时间在等搬运和等 softmax。

![同一张 H100：注意力从 35% 到 75%，靠的是把搬运和 softmax 异步起来](assets/33-tensor-core-generations/fig-09.svg)

### 消除或隐藏

FlashAttention-3 的改法对应第 5、7 章的三样新东西：利用 Tensor Core 和 TMA 的异步，通过 warp 分工让整体的计算和数据搬运重叠；把分块的矩阵乘和 softmax 交错执行；再利用 FP8 的硬件支持做分块量化[[8]](https://arxiv.org/abs/2407.08608)。乒乓调度让两个 warpgroup 轮流做矩阵乘和 softmax，论文在头维 128、序列长 8192 的 FP16 前向上测到，从 570 TFLOPS 提高到 620 到 640 TFLOPS[[1]](https://arxiv.org/html/2407.08608v2)。

### 复测

论文第 4.2 节在固定配置（批 4、序列长 8448、头数 16、头维 128）上做了消融[[11]](https://arxiv.org/pdf/2407.08608v2)：只保留 warp 分工、去掉矩阵乘与 softmax 的流水，4.021 ms、582 TFLOPs/s；只保留流水、去掉 warp 分工，4.105 ms、570 TFLOPs/s；两者都用，3.538 ms、661 TFLOPs/s[[11]](https://arxiv.org/pdf/2407.08608v2)。两项一起带来从 570 到 661 TFLOPs 的提升[[11]](https://arxiv.org/pdf/2407.08608v2)，约 16%，时间少了约 13.8%。在不同的序列长度和头维上，FlashAttention-3 的 FP16 最高到 740 TFLOPs/s，是 H100 理论峰值的 75%[[11]](https://arxiv.org/pdf/2407.08608v2)，比 FlashAttention-2 最多快 2.0 倍[[11]](https://arxiv.org/pdf/2407.08608v2)；FP8 接近 1.2 PFLOPs/s[[8]](https://arxiv.org/abs/2407.08608)。

`sim_tc_generations.py` 第四段把这组消融实验和算力落差统一对账出来：

```text
=== 4. Five-Step Case: FlashAttention-2 vs FlashAttention-3 on H100 ===
H100 Tensor Core (989 TF) vs SFU exp (3.9 TF) = 253.6x
FA2 (Ampere style)                  : 346.1 TFLOPS (35.0% peak)
FA3 pipeline only                   : 4.105 ms, 570.0 TFLOPS (57.6%)
FA3 warp-spec only                  : 4.021 ms, 582.0 TFLOPS (58.8%)
FA3 warp-spec + pipeline (B4 S8448) : 3.538 ms, 661.0 TFLOPS (66.8%)
FA3 FP16 peak (best shape)          : 740.0 TFLOPS (74.8%)
Combined ablation gain vs pipeline-only: +16.0% TFLOPS (-13.8% time)
```

消融的两行说明单独一项的收益有限：只做一项是 570 或 582 TFLOPS，两项一起才到 661 TFLOPS（+16.0%、耗时降 13.8%）。这与第 6 章的结论一致：搬运、乘加、softmax 三者必须同时异步起来，Tensor Core 才不会空等。切忌把 FlashAttention-2 在 A100 上的表现按峰值比例直接折算到 H100——峰值翻倍而同步结构没变时，等待占比反而更高，换卡后务必核实真正跑上了 Hopper 专用实现。

放进时间账：FlashAttention-2 在 H100 上的大部分时间是 $`W_{\text{mem}}`$（搬运和计算串行）加上 softmax 占住的停顿；FlashAttention-3 用 TMA 和 warp 分工把 $`W_{\text{mem}}`$ 藏到 $`T_{\text{compute}}`$ 后面，用乒乓把慢 253.6 倍的 SFU 指数计算藏到另一个 warpgroup 的矩阵乘后面，利用率从 35.0% 跃升到 74.8%。

## 第 9 章 · 代际对照表：把四代压到一张表里，拿到下一代规格时照着填

前八章分散给出了各代的规格、指令和写法。本章把它们压成一张表，按同一口径逐行对照，并说明拿到下一代 GPU 的规格时，这张表的每一行该去哪里找、怎样核对。表里的数都已在前文给出来源；只有反推的时钟和每 SM 速率是主编推算，已在各章注明。

### 规格与三笔账

SM 数：V100 80[[2]](https://images.nvidia.com/content/volta-architecture/pdf/volta-architecture-whitepaper.pdf)，T4 40（由 320 个 Tensor Core 按每 SM 8 个折算[[9]](https://images.nvidia.com/aem-dam/en-zz/Solutions/design-visualization/technologies/turing-architecture/NVIDIA-Turing-Architecture-Whitepaper.pdf)），A100 108[[3]](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/)，H100 132[[4]](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)。每 SM Tensor Core：8、8、4、4[[2]](https://images.nvidia.com/content/volta-architecture/pdf/volta-architecture-whitepaper.pdf)[[9]](https://images.nvidia.com/aem-dam/en-zz/Solutions/design-visualization/technologies/turing-architecture/NVIDIA-Turing-Architecture-Whitepaper.pdf)[[3]](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/)[[4]](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)。每 SM 每时钟 FP16 乘加：512、512、1024、2048。稠密 FP16 峰值：125、65、312、约 989.5 TFLOPS[[2]](https://images.nvidia.com/content/volta-architecture/pdf/volta-architecture-whitepaper.pdf)[[6]](https://www.nvidia.com/en-us/data-center/tesla-t4/)[[3]](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/)[[10]](https://www.nvidia.com/en-us/data-center/h100/)。显存带宽：900 GB/s、约 320 GB/s、1555 GB/s、3.35 TB/s[[2]](https://images.nvidia.com/content/volta-architecture/pdf/volta-architecture-whitepaper.pdf)[[6]](https://www.nvidia.com/en-us/data-center/tesla-t4/)[[3]](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/)[[10]](https://www.nvidia.com/en-us/data-center/h100/)。FP16 脊点：约 139、203、201、295 FLOP/B。

按位宽给吞吐的规律在每代都成立：T4 的 INT8 是 FP16 的 2 倍、INT4 是 4 倍[[6]](https://www.nvidia.com/en-us/data-center/tesla-t4/)；A100 的 2:4 稀疏让吞吐翻倍[[3]](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/)；H100 的 FP8 每 SM 速率是 A100 的 4 倍[[4]](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)，稠密 FP8 约 1979 TFLOPS[[10]](https://www.nvidia.com/en-us/data-center/h100/)。比较时先把稀疏数字减半、把不同数据类型分开。

![四代对照：拿到下一代规格时按这张表填](assets/33-tensor-core-generations/fig-10.svg)

### 指令、搬运与同步

乘加指令：Volta 是 wmma 和 mma.sync.m8n8k4（sm_70）；Turing 加 m16n8k8、INT8 的 m8n8k16（sm_75）；Ampere 加 m16n8k16 和 BF16、TF32 形状（sm_80）；Hopper 是 wgmma 的 m64nNk16（sm_90a）[[5]](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)。共享内存到寄存器：Volta 用 wmma 的 load，Turing 起用 ldmatrix（sm_75）[[5]](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)，Hopper 的 wgmma 可直接读共享内存[[5]](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)。全局内存到共享内存：Volta、Turing 经过寄存器中转，Ampere 用 cp.async（sm_80）[[5]](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)，Hopper 用 TMA 和 cp.async.bulk.tensor[[4]](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)[[5]](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)。同步：线程块级同步，Ampere 起有 mbarrier[[5]](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)，Hopper 有事务屏障和线程块集群[[4]](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)。kernel 结构：所有 warp 都搬都算的双缓冲，到 Hopper 的生产者、消费者 warp 分工[[7]](https://raw.githubusercontent.com/NVIDIA/cutlass/main/media/docs/cpp/efficient_gemm.md)。

### 拿到下一代规格时怎样填

规格这几行，从架构白皮书或技术博客找 SM 数、每 SM Tensor Core 数和每 SM 每时钟乘加次数，用“SM 数 × 每 SM 速率 × 2 × 时钟”和规格页的稠密峰值互相核对；规格页的数字先看有没有稀疏的星号。指令这几行，从 PTX 文档每条指令的“Target ISA Notes”找它要求的 sm 版本，留意带后缀 a 的目标不能在后续世代运行[[5]](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)。kernel 结构这一行，看 CUTLASS 文档里针对这一代的 kernel 设计说明，它通常是第一个公开新写法的地方。

放进时间账：表里前半部分给出每代的 $`T_{\text{compute}}`$ 下限和 $`W_{\text{mem}}`$ 门槛（脊点），后半部分给出藏起 $`W_{\text{mem}}`$ 的手段。拿到新一代硬件规格时，不能只填规格那几行就按峰值估算升级收益——峰值只是下限，必须把指令、搬运、同步与 kernel 结构每一行都填满，再补上同口径的实测数字和测量条件。

## 第 10 章 · 上线前核对清单与自测

前九章沿着“乘加单元每代变快、喂数据的路径要跟着重写”展开：第 1 章换算每 SM 的乘加速率，第 2 到 5 章逐代讲 Volta、Turing、Ampere、Hopper 改了什么，第 6 章算三笔账，第 7 章把要重写的东西分成三层，第 8 章用 FlashAttention 走了一轮五步，第 9 章压成一张代际对照表。本章把这些变成上线前的核对清单，再给出练习和自测题。

### 📌 核对清单

| 检查项 | 怎样查 | 通过的标志 |
|---|---|---|
| 峰值口径 | 用 SM 数 × 每 SM 乘加 × 2 × 时钟核对规格页，稀疏数字减半（第 1、9 章） | 分母是稠密、同数据类型的峰值 |
| 脊点 | 峰值除以 HBM 带宽，判断 kernel 在哪一侧（第 6 章） | 知道新卡上这个 kernel 等的是带宽还是计算 |
| 乘加指令 | 反汇编或看 kernel 名，确认用的是 mma.sync 还是 wgmma（第 5、7 章） | 用的是目标架构的指令 |
| 目标架构 | 编译选项里的 sm 版本，留意带 a 后缀的目标（第 7 章） | 换代时有对应架构的编译产物 |
| 全局到共享内存 | 看搬运用普通 load、cp.async 还是 TMA（第 4、5 章） | 搬运不经过寄存器，并和计算重叠 |
| 共享内存到寄存器 | 看是否用 ldmatrix，或 wgmma 直接读共享内存（第 3、5 章） | 没有逐线程的标量装载 |
| 流水级数 | 数共享内存缓冲的级数和屏障的位置（第 4、7 章） | HBM 延迟被藏住，停顿里等全局内存的比例低 |
| warp 分工 | 看是否有生产者、消费者 warpgroup 的划分（第 7 章） | 计算 warp 不发搬运指令 |
| 乘加以外的运算 | 看 softmax、类型转换是否和矩阵乘交错（第 8 章） | 特殊函数的时间藏在另一组 warp 的乘加后面 |
| 复测记录 | 记录卡型、驱动、库版本、问题规模和 TFLOPS（第 9 章） | 前后两次同口径可比 |

### 练习

四代峰值核对、三笔账计算与 FlashAttention-2/3 消融对账均可在 [`33-tensor-core-generations/`](../33-tensor-core-generations/) 的纯 CPU 环境下运行（或点击章末 Colab 链接）：

```bash
cd 33-tensor-core-generations
python3 test_gpu33.py -v
python3 sim_tc_generations.py
python3 sim_tc_generations.py --tile-m 64 --tile-n 256
```

- **分块放大与共享内存降压**：依次运行 `--tile-m 32 --tile-n 32`、`--tile-m 64 --tile-n 256` 和 `--tile-m 128 --tile-n 256`，观察 H100 的每时钟共享内存读取字节数如何从 256.0 B/clk 一路降到 48.0 B/clk，并解释为什么小分块无法喂饱 Hopper Tensor Core。
- **FP8 下的三笔账**：参考第 1 章与第 6 章的公式，在 `sim_tc_generations.py` 里为 H100 增加 FP8 模式（每 SM 每时钟 4,096 次 FMA、每元素 1 字节），核算相同 64×256 分块下每时钟共享内存读取压力和脊点变化。
- **跨代反推校验**：在脚本里加入一块 Blackwell B200 的稠密 BF16/FP8 规格，校验其每 SM 速率与脊点趋势是否延续了「峰值涨幅快于片上与片外搬运」的规律。
- **读论文消融表**：挑一篇针对 Blackwell（如第 5 章或 GPU-32 提到的 FlashAttention-4）的 kernel 论文，将它的每项硬件协同改写和消融数字映射回指令、布局、同步与流水三层。

### 自测题

1. V100、A100、H100 每 SM 每时钟各能做多少次 FP16 乘加？由此怎样核对整卡峰值？
2. 为什么 T4 的峰值只有 V100 的一半左右，脊点却更高？
3. A100 的 cp.async 和 Volta 上的搬运方式相比，少了哪一步？
4. wgmma 的 warpgroup 由几个 warp 组成？一条 m64n256k16 是 mma.sync m16n8k16 的多少倍？
5. 为 sm_90a 编译的 kernel 能不能在下一代 GPU 上运行？为什么？
6. 第 8 章的消融里，只做 warp 分工或只做流水，分别到多少 TFLOPs/s？两者一起呢？

**下一步**：本篇讲到 Hopper 为止。Blackwell 的 tcgen05、Tensor Memory 和 FP4 见 GPU-06（[GPU-06｜硬件｜Tensor Core 与低精度：从 mma 到 FP8 和 FP4](./06-tensor-core.md)）；它们怎样改变一个机柜的时间账，见 GPU-32（[GPU-32｜LLM｜Rubin 时代与 Dynamo 推理：Blackwell 之后的时间账（2026）](./32-rubin-dynamo.md)）。全系列的路线回到 GPU-00（[GPU-00｜索引｜从 0 开始 GPU 优化：路线、章节与练习](./README.md)）。

## 参考文献

按正文首次引用顺序编号，资料截至 2026 年 11 月中。

[1] Shah et al. FlashAttention-3（arXiv HTML 全文，第 1、3、4 节） [arxiv.org/html/2407.08608v2](https://arxiv.org/html/2407.08608v2)

[2] NVIDIA. Tesla V100 GPU Architecture（Volta 架构白皮书） [images.nvidia.com/content/volta-architecture/pdf/volta-architecture-whitepaper.pdf](https://images.nvidia.com/content/volta-architecture/pdf/volta-architecture-whitepaper.pdf)

[3] NVIDIA Technical Blog. NVIDIA Ampere Architecture In-Depth [developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/)

[4] NVIDIA Technical Blog. NVIDIA Hopper Architecture In-Depth [developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)

[5] NVIDIA. Parallel Thread Execution ISA（PTX ISA 文档，mma、wgmma、cp.async、mbarrier 各节） [docs.nvidia.com/cuda/parallel-thread-execution/index.html](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)

[6] NVIDIA. Tesla T4 Tensor Core GPU（产品规格页） [www.nvidia.com/en-us/data-center/tesla-t4/](https://www.nvidia.com/en-us/data-center/tesla-t4/)

[7] NVIDIA CUTLASS 文档. Efficient GEMM in CUDA（含 Hopper Warp Specialization） [raw.githubusercontent.com/NVIDIA/cutlass/main/media/docs/cpp/efficient_gemm.md](https://raw.githubusercontent.com/NVIDIA/cutlass/main/media/docs/cpp/efficient_gemm.md)

[8] Shah et al. FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision（arXiv:2407.08608） [arxiv.org/abs/2407.08608](https://arxiv.org/abs/2407.08608)

[9] NVIDIA. NVIDIA Turing GPU Architecture（Turing 架构白皮书） [images.nvidia.com/aem-dam/en-zz/Solutions/design-visualization/technologies/turing-architecture/NVIDIA-Turing-Architecture-Whitepaper.pdf](https://images.nvidia.com/aem-dam/en-zz/Solutions/design-visualization/technologies/turing-architecture/NVIDIA-Turing-Architecture-Whitepaper.pdf)

[10] NVIDIA. H100 Tensor Core GPU（产品规格页） [www.nvidia.com/en-us/data-center/h100/](https://www.nvidia.com/en-us/data-center/h100/)

[11] Shah et al. FlashAttention-3（arXiv PDF 全文，第 4.2 节消融实验） [arxiv.org/pdf/2407.08608v2](https://arxiv.org/pdf/2407.08608v2)

---

[在 Colab 里跑本章 CPU 练习](https://colab.research.google.com/github/zyaochen/zero-to-gpu/blob/main/colab/33-tensor-core-generations.ipynb) · 上一章：[GPU-32｜LLM｜Rubin 时代与 Dynamo 推理：Blackwell 之后的时间账（2026）](./32-rubin-dynamo.md) · [目录](./README.md) · 下一章：[GPU-34｜LLM｜功耗墙、AFD 与 SSD 直连 KV：MiniMax-M4 时代的硬件协同账本](./34-power-wall-ssd-kv.md)
