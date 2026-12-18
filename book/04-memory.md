# GPU-04｜硬件｜访存与归约：合并访存、共享内存与 warp 归约

> 🎯 **这篇文档解决什么问题**：大模型里除了矩阵乘，几乎所有算子都受访存限制：逐元素运算、归一化、softmax、embedding、优化器更新。它们的快慢取决于两件事：从显存搬来的字节有多少真被用上，片上的共享内存和寄存器有没有用对。本篇从一个 warp 发出的 32 个地址讲起，算清它们会变成几个 32 字节 sector；再讲共享内存的 32 个 bank 为什么会让按列读慢下来；然后用矩阵转置和并行归约两个经典案例把规则串起来；最后讲 Ampere 以后的异步拷贝、L2 持久化，以及归约类算子为什么要融合。
>
> **使用方式**：第 1 到 3 章讲全局内存，第 4、5 章讲共享内存，第 6、7 章讲归约，这七章是主干。第 8、9 章讲 Ampere 和 Hopper 新增的搬运手段，第 10 章讲融合，第 11 章是核对清单、代码练习和自测题。写框架层算子的读者重点读第 2、6、7 章和讲融合的第 10 章。
>
> **代码**：配套目录 [`../04-memory/`](../04-memory/) 包含 [`sim_memory.py`](../04-memory/sim_memory.py)（32 字节 sector 去重计数、32-bank 冲突路数、Harris 转置与归约七步公开实测账本）、[`test_memory.py`](../04-memory/test_memory.py)（11 个单元测试）和 [`gpu_launch.py`](../04-memory/gpu_launch.py)（纯 Python 标准库，CPU 可直接运行），以及 `coalesce.cu`、`transpose.cu`、`reduce.cu` 和 `ncu_mem.sh`（需要 Volta 及以上 GPU 与 Nsight Compute）。

**主线位置**：GPU-00（[GPU-00｜索引｜从 0 开始 GPU 优化：路线、章节与练习](./README.md)）的时间账是 $`T = T_{\text{compute}} + W_{\text{mem}} + W_{\text{host}} + W_{\text{comm}} + W_{\text{idle}}`$；GPU-03（[GPU-03｜硬件｜CUDA 编程模型：线程层级、stream 与编译链](./03-cuda.md)）处理了主机侧的 $`W_{\text{host}}`$。本篇处理 $`W_{\text{mem}}`$：kernel 内部 SM 等显存数据的时间，其中很大一块来自多搬了没用的字节。读完后，访存受限的算子能逼近拷贝带宽；矩阵乘这类算力受限的算子，瓶颈转到乘加单元等数据，交给 GPU-05（[GPU-05｜硬件｜GEMM 逐步优化：从朴素循环到 warp 分块](./05-gemm.md)）用分块复用和双缓冲处理。

## 导读 · 先给结论

- **全局内存按 32 字节事务搬**。一个 warp 读 32 个连续 `float` 是 4 个事务；步长 2 变成 8 个，步长到 8 以后每个线程独占一个，有效字节只剩 12.5%（第 2 章）。[[1]](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html)[[2]](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)
- **先看 sectors 与 requests 之比**。GH200 上同样 2,097,152 个加载请求，合并版是每请求 4 个 sector，步长版是 32 个（第 2 章）。[[3]](https://developer.nvidia.com/blog/unlock-gpu-performance-global-memory-access-in-cuda/)
- **共享内存按 32 个 bank 并行**。32 位字的步长为 $`s`$ 时，冲突路数是 $`\gcd(s, 32)`$；$`32 \times 32`$ 的 tile 按列读是 32 路冲突，补一列就消掉（第 4 章）。[[1]](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html)
- **转置要先合并写，再消冲突**。Harris 在 M2050 上从 18.8 GB/s 做到 99.5 GB/s，是同卡拷贝的 94.6%（第 5 章）。[[4]](https://developer.nvidia.com/blog/efficient-matrix-transpose-cuda-cc/)
- **归约七步，后四步省的是指令**。G80 上从 2.083 GB/s 到 62.671 GB/s，累计约 30 倍；前三步修访存模式，后四步减空闲线程和循环开销（第 6 章）。[[5]](https://developer.download.nvidia.com/assets/cuda/files/reduction.pdf)
- **warp 内用 shuffle，块间可用原子**。shuffle 在寄存器之间交换，不用共享内存和 `__syncthreads`；原子加能一次 launch 做完，代价是浮点结果不再逐位可复现（第 7 章）。[[6]](https://developer.nvidia.com/blog/faster-parallel-reductions-kepler/)
- **归约类算子要融合**。BERT 训练里归一化类算子只占 0.17% 的浮点运算，却占 25.5% 的时间；softmax 融合后读写元素约降到四分之一（第 10 章）。[[7]](https://arxiv.org/abs/2007.00072)[[8]](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html)

**与系列其他文档的分工**：SM、warp 驻留和延迟隐藏在 GPU-01（[GPU-01｜硬件｜GPU 架构：SM、存储层级与延迟隐藏](./01-arch.md)）；判断 kernel 是不是访存受限的 Roofline 在 GPU-02（[GPU-02｜硬件｜性能账本：Roofline、算术强度与三类瓶颈](./02-ledger.md)）；线程下标、stream 和编译链在 GPU-03（[GPU-03｜硬件｜CUDA 编程模型：线程层级、stream 与编译链](./03-cuda.md)）；共享内存分块在矩阵乘里的用法在 GPU-05（[GPU-05｜硬件｜GEMM 逐步优化：从朴素循环到 warp 分块](./05-gemm.md)）；online softmax 在注意力里的完整推导在 GPU-08（[GPU-08｜硬件｜注意力内核](./08-attention.md)）。

## 第 1 章 · 访存层级与粒度：SM 在等什么

逐元素、归一化、softmax 这类算子，每个元素只做几次运算，时间几乎全花在搬数据上。GPU-02 的 Roofline 会把它们判成访存受限；本章往下再走一层：数据从显存到寄存器要经过哪几层，每一层按多大的粒度搬，多搬的字节为什么藏不住。后面各章算的 sector 数和冲突路数，都建立在这一章的粒度上。

### 四层存储：延迟差一个数量级

一次全局内存加载要经过显存、全卡共享的 L2、每个 SM 一块的 L1（和共享内存共用片上存储），最后进线程私有的寄存器。Luo 等人在 H800 PCIe 上用微基准测得的延迟是：全局内存 478.8 个时钟周期，L2 263.0，L1 40.7，共享内存 29.0[[9]](https://arxiv.org/abs/2402.13499)。容量方面，H100 的 L2 从 A100 的 40 MB 增加到 50 MB，每个 SM 的共享内存最多 228 KB[[10]](https://docs.nvidia.com/cuda/hopper-tuning-guide/)。

![访存层级：延迟差一个数量级，搬运粒度各不相同](assets/04-memory/fig-01.svg)

延迟大本身不一定是问题——GPU-01 讲过，只要每个 SM 上挂着足够多的在途请求，一个 warp 等数据时调度器就切到别的 warp，延迟就能被藏住。**带宽藏不住**：每多搬一个没用的字节，都实打实占掉一份显存带宽。所以看到访存受限的 kernel 慢，不要先去硬拉占用率——当显存带宽已经被白搬字节塞满时，驻留更多 warp 只会制造更多白搬，耗时纹丝不动。第一个要问的永远是「搬来的字节里有多少真被用上」。

### 三种粒度：sector、缓存行、bank

每一层都有自己的搬运粒度，粒度之内没用上的字节照样要搬：

- **32 字节事务（sector）**：全局内存按 32 字节的事务访问；一个 warp 发出加载时，32 个线程的请求被合并成满足它们所需的若干个事务，事务数取决于每个线程读的字宽和地址分布[[1]](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html)。第 2、3 章算的就是这个数。
- **128 字节缓存行**：L1 和 L2 的缓存行由 4 个 sector 组成[[11]](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)，命中与否按 sector 记。
- **32 个 bank**：共享内存分成 32 个 bank，相邻的 32 位字落在相邻的 bank，每个 bank 每周期提供 32 位[[1]](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html)。同一 warp 的多个线程访问同一 bank 的不同字时要串行，第 4 章算这个。

### 两个比值判断访存做得好不好

本篇所有实验都用两个比值判断：

- **每请求 sector 数**：Nsight Compute 里 sector 计数除以请求计数。一个 warp 读 32 个连续 `float` 是 4，步长很大时是 32[[3]](https://developer.nvidia.com/blog/unlock-gpu-performance-global-memory-access-in-cuda/)，直接暴露有没有白搬。
- **有效带宽与拷贝带宽之比**：有效带宽是算法必须搬的字节除以 kernel 时间，参照物是同一张卡上一个只做拷贝的 kernel。拷贝 kernel 的带宽就是这类算子的天花板——第 5 章的转置最终做到同卡拷贝的 94.6%[[4]](https://developer.nvidia.com/blog/efficient-matrix-transpose-cuda-cc/)。

Horace He 把深度学习的耗时分成计算、访存和开销三类，逐元素算子和归一化基本都落在访存一类[[12]](https://horace.io/brrr_intro.html)。对这一类算子，上面两个比值就是全部的优化目标：每请求 sector 数压到 4，有效带宽逼近同卡拷贝。

## 第 2 章 · 合并访存：每个线程的地址决定 sector 数

### 连续、错位与步长

最理想的情况是相邻线程读相邻的 4 字节 `float`：一个 warp 共请求 $`32 \times 4 = 128`$ 字节，当起始地址对齐 32 字节边界时，正好落入 4 个 32 字节事务，内存系统利用率 100%[[1]](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html)。从这里出发有三种典型偏离[[2]](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)：

- **错位**：地址连续，但起点没有对齐到 32 字节边界，整个 warp 横跨 5 个 32 字节段（160 B），有效占比 $`128 / 160 = 80\%`$。`cudaMalloc` 分配的基址保证至少 256 字节对齐，错位通常来自在大数组中间切子视图（如 `in[i + offset]`）。
- **步长 2**：相邻线程隔一个字读，在 V100 及后续架构上每个 warp 触及 8 个段（256 B），一半字节没用上，有效占比 50%。
- **大步长（$`\ge 8`$ 个 `float`）**：相邻线程间距达到或超过 32 字节，32 个线程各自落入不同的 32 字节段，每个 warp 搬运 32 个段（1024 B），有效占比只剩 $`128 / 1024 = 12.5\%`$。

![步长决定 sector 数：同样 128 字节有用数据，搬 4 到 32 个 sector](assets/04-memory/fig-02.svg)

大步长最常来自三类代码模式：按列读行主序矩阵（步长是一整行）、在结构体数组（AoS）里只读一个字段（步长是整个结构体大小），或多维张量的维度顺序没有与 `threadIdx.x` 对齐。运行 [`../04-memory/sim_memory.py`](../04-memory/sim_memory.py) 可以直接对比行读与列读的去重 sector 计数：

```bash
python3 ../04-memory/sim_memory.py coalesce --pattern col --m 128 --n 32 --stride 1
```

```text
模式         col
矩阵         128x32
步长         1（偏移 0 B）
有效字节            128 B
实际搬运           1024 B
Sector 数         32
利用率           12.5%
```

换成 `--pattern row` 时，同样 128 B 有效字节只需 4 个 sector、利用率 100.0%。

### 用 `ncu` 把 sector 数量出来

Devaramani 等人在 GH200 上对照了合并读与步长读两个加载元素数完全相同的 kernel：Nsight Compute 报出的加载请求数都是 2,097,152，sector 数分别是 8,388,608 和 67,108,864——即每请求 **4 个 sector 对 32 个 sector**；步长版读入的 sector 是写出 sector 的 8 倍，多出的七份全是白搬的字节[[3]](https://developer.nvidia.com/blog/unlock-gpu-performance-global-memory-access-in-cuda/)。

排查时直接用 `ncu --metrics` 抓取两个计数器[[3]](https://developer.nvidia.com/blog/unlock-gpu-performance-global-memory-access-in-cuda/)：

- `l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum`：全局加载请求数（一个 warp 一条加载指令算 1 次）。
- `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum`：这些请求触及的 32 字节 sector 总数。

切忌只看 DRAM 吞吐百分比就以为 kernel 跑满了——步长版的 DRAM 一样可以非常忙，只是八分之七都在白搬字节[[3]](https://developer.nvidia.com/blog/unlock-gpu-performance-global-memory-access-in-cuda/)。必须同时把 `sectors / requests` 压到接近 4，并核对有效带宽是否向同卡拷贝带宽靠拢；编译时加 `-lineinfo`，`ncu` 就能把每请求 sector 数超标的加载精确指到源码行[[11]](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)。

## 第 3 章 · 数据布局与向量化：降低步长

找到白搬的加载后，不经过共享内存的改法有两条：调整数据布局让 `threadIdx.x` 对应步长为 1 的那一维；用向量类型让每个线程一次搬 8 或 16 字节、减少发射指令数。

### AoS 改 SoA：让同一字段连续

结构体数组（AoS）把一个对象的所有字段摆在一起，数组结构体（SoA）把所有对象的同一字段连续存放。GPU 上一个 warp 的 32 个线程通常并行处理 32 个对象的同一个字段：以每个对象含 4 个 `float`（共 16 字节）为例，AoS 下读字段 `x` 的步长是 4 个字，每个 32 字节段里只有 2 个线程需要的数据，32 个线程共触及 16 个段（512 B），有效占比仅 $`128 / 512 = 25\%`$；改成 SoA 后 32 个 `x` 连续排列，立刻回到 4 个段、100%。

框架里的多维张量同理：同一份四维特征图，NCHW 下最内层步长为 1 的是宽度 `W`，NHWC 下则是通道 `C`。写 kernel 的铁律只有一条——让 `threadIdx.x` 映射到内存里步长为 1 的那一维。若上游算子已经锁定了布局且改不动，就只能经共享内存中转，这正是第 5 章转置的做法。

### 向量化加载：指令少了，寄存器多了

每个线程用 `float2` / `float4`（或 `int2` / `int4`）加载时，编译器生成更宽的访存指令，SASS 中表现为 `LDG.E.64`、`LDG.E.128` 与 `STG.E.64`、`STG.E.128`[[13]](https://developer.nvidia.com/blog/cuda-pro-tip-increase-performance-with-vectorized-memory-access/)。Luitjens 和 Devaramani 的拷贝实验表明，改用 `int2` 和 `int4` 后加载/存储指令数分别降到二分之一和四分之一，实测带宽同步提升[[13]](https://developer.nvidia.com/blog/cuda-pro-tip-increase-performance-with-vectorized-memory-access/)。

向量化有三个前提和一个代价：

- **指针按向量大小对齐**：`float4` 要求 16 字节对齐。`cudaMalloc` 基址保证至少 256 字节对齐[[2]](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)，但从大数组中间切出的子视图未必对齐。
- **结构体大小为 2 的幂字节**：避免未对齐访问或编译器填充[[13]](https://developer.nvidia.com/blog/cuda-pro-tip-increase-performance-with-vectorized-memory-access/)。
- **尾部单独走标量路径**：元素总数不是 4 的倍数时，主循环走 `float4`，余数由标量分支收尾，常与 grid-stride 循环配合让块数和数据量解耦[[14]](https://developer.nvidia.com/blog/cuda-pro-tip-write-flexible-kernels-grid-stride-loops/)。
- **代价是寄存器压力上升**：向量加载需要更宽的寄存器对或四联寄存器接结果，已经受寄存器限制或并行度很低的 kernel，盲目向量化反而可能降低驻留度[[13]](https://developer.nvidia.com/blog/cuda-pro-tip-increase-performance-with-vectorized-memory-access/)。

需要分清的是，向量化削的是**指令数**，不改变 **sector 数**：一个 warp 用 `float4` 读 $`32 \times 16 = 512`$ 个连续字节，依然是每 32 字节一个事务，只是指令从 4 条压成 1 条。把步长访问直接改成 `float4` 救不了白搬——必须先把 `sectors / requests` 修回 4，再上向量化。改完后用 `cuobjdump -sass` 反汇编确认出现了 `LDG.E.128`[[15]](https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html)；若仍是一串 32 位 `LDG`，多半是编译器无法证明指针对齐，需回查指针类型与偏移。

## 第 4 章 · 共享内存与 bank：冲突路数 = $`\gcd(\text{步长}, 32)`$

### 共享内存的容量与 bank 映射

共享内存驻留在 SM 片上，生命周期同线程块。H800 访问延迟仅 29.0 周期，对比全局内存的 478.8 周期低一个数量级[[9]](https://arxiv.org/abs/2402.13499)。容量方面 A100 每 SM 164 KB，H100 每 SM 228 KB（单块最多 227 KB，超过 48 KB 静态声明上限需用动态分配并显式申请）[[10]](https://docs.nvidia.com/cuda/hopper-tuning-guide/)。它在访存优化中承担三个角色：把不合并的全局访问中转成合并访问（第 5 章转置）、在块内复用热数据（GPU-05 矩阵乘分块）、在块内线程间交换中间结果（第 6 章归约）。若数据只用一次且本身就能合并读写，硬加一层共享内存中转反而平添同步和读写开销。

共享内存划分为 32 个 bank，相邻 32 位字依次映射到相邻 bank，每 bank 每周期提供 32 位[[1]](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html)。同一 warp 内多个线程访问同一 bank 的**不同**地址时发生 bank 冲突，访问被迫串行；多个线程同时读**同一个**字（广播）或写同一个字则不算冲突[[1]](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html)。

当线程 $`t \in [0, 31]`$ 以步长 $`s`$ 访问第 $`t \cdot s`$ 个 32 位字时，落在 bank $`(t \cdot s) \bmod 32`$。32 个线程触及的不同 bank 数为 $`32 / \gcd(s, 32)`$，每个被访问的 bank 上正好挤着 $`\gcd(s, 32)`$ 个线程，因此冲突路数为：

$$
\text{bank\_ways}(s) = \gcd(s, 32)
$$

对照编程指南：步长 1 或 3 无冲突，步长 2 是 2 路冲突，步长 16 是 16 路，步长 32 是最坏的 32 路冲突（例如按列读 `float tile[32][32]`，32 个线程全部撞进同一个 bank）[[1]](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html)。运行 [`../04-memory/sim_memory.py`](../04-memory/sim_memory.py) 验证：

```bash
python3 ../04-memory/sim_memory.py bank --stride 16
python3 ../04-memory/sim_memory.py bank --stride 32
```

```text
步长         16
Bank 冲突路数        16
状态         16 路冲突（gcd(16, 32) = 16，串行化 16x）
步长         32
Bank 冲突路数        32
状态         32 路冲突（gcd(32, 32) = 32，串行化 32x）
```

在 `ncu` 的 Memory Workload Analysis 里可以直接核对改前改后的共享内存 bank 冲突计数[[11]](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)。

![共享内存冲突路数等于 gcd(步长, 32)：补一列即可归 1](assets/04-memory/fig-03.svg)

### 消冲突与显式同步

- **补一列（padding）**：把 tile 声明为 `__shared__ float tile[32][33]`，每行多补 1 个字（32 行共多占 128 字节）。按列读时相邻线程间距变为 33 个字，$`\gcd(33, 32) = 1`$，冲突彻底归零。Harris 的转置靠这一行改动在 M2050 上把带宽从 51.3 GB/s 推到 99.5 GB/s[[4]](https://developer.nvidia.com/blog/efficient-matrix-transpose-cuda-cc/)。
- **swizzle**：不改行宽，而将第 $`r`$ 行第 $`c`$ 列的元素存到第 $`(r,\; c \oplus f(r))`$ 位置，读写两侧套用同一异或映射，按列读时自动把同列元素打散到不同 bank。swizzle 零空间浪费但下标容易写错，工程里多由矩阵库和 Hopper TMA 内置完成（第 8 章），手写 kernel 优先用补一列。
- **写完再读必须同步**：块内线程经共享内存通信时，写读之间必须放 `__syncthreads()`。Volta 起 warp 内线程支持独立调度，过去依赖「同一 warp 天然步调一致」的隐式写法已不再安全，warp 内经共享内存交换数据必须显式调用 `__syncwarp()` 提供内存栅栏[[16]](https://developer.nvidia.com/blog/using-cuda-warp-level-primitives/)；开发期用 `compute-sanitizer --tool racecheck` 扫共享内存竞态[[17]](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html)。

## 第 5 章 · 转置案例：读写合并与消冲突的完整实例

矩阵转置几乎不做计算，只把行列互换，读写总字节数与纯拷贝完全相等，是检验合并访存和 bank 冲突最干净的实验台。Harris 在 M2050 和 K20c 上用每块负责 $`32 \times 32`$ tile、$`32 \times 8`$ 线程（每线程处理 4 元素）的设计，一步步把转置推近拷贝天花板[[4]](https://developer.nvidia.com/blog/efficient-matrix-transpose-cuda-cc/)。

先选对参照天花板：拷贝 kernel 自己也跑不到规格表标称带宽，拿转置去和纸面峰值比会误判还有巨大优化空间。正确做法是在同一张卡上先测纯拷贝 `copy`（M2050 为 105.2 GB/s，K20c 为 136.0 GB/s）和经共享内存中转的 `copySharedMem`（M2050 为 104.6 GB/s，K20c 为 152.3 GB/s，ECC 开）[[4]](https://developer.nvidia.com/blog/efficient-matrix-transpose-cuda-cc/)。

1. **naive（按行读、按列写）**：读侧连续合并，但写侧相邻线程相隔一整行，每线程独占一个 32 字节 sector。实测 M2050 仅 18.8 GB/s（占 `copy` 的 17.9%），K20c 仅 55.3 GB/s。
2. **coalesced（共享内存中转合并写）**：先按行把 tile 读进 `tile[32][32]`，`__syncthreads()` 后按列从共享内存读出、再按行写回全局内存。全局读写两侧都合并了，M2050 涨到 51.3 GB/s（快 2.7 倍），K20c 到 97.6 GB/s，但按列读 tile 撞上 32 路 bank 冲突，离拷贝还差一半。
3. **no_bank_conflicts（补一列 `tile[32][33]`）**：消掉 32 路冲突后，M2050 跃升到 **99.5 GB/s**（`copy` 的 94.6%），K20c 跃升到 **144.3 GB/s**（`copySharedMem` 的 94.7%），剩下的 5% 仅是共享内存中转加一次栅栏的固有成本[[4]](https://developer.nvidia.com/blog/efficient-matrix-transpose-cuda-cc/)。

运行 [`../04-memory/sim_memory.py`](../04-memory/sim_memory.py) 的 `transpose` 子命令查看 M2050 实测账本与 4096×4096 FP32 矩阵耗时（加 `--gpu k20c` 或 `--gpu h100-sxm` 可切换基准）：

```bash
python3 ../04-memory/sim_memory.py transpose --m 4096 --n 4096
```

```text
基准：Tesla M2050 (Harris 2013 实测)
矩阵：4096 × 4096 FP32，读写总流量：134.22 MB (0.134 GB)

优化阶段                         GB/s       占拷贝比      时间 (ms)
----------------------------------------------------------
copy (参照天花板)               105.20     100.0%        1.276
naive (按列写不合并)              18.80      17.9%        7.139
coalesced (32路冲突)           51.30      48.8%        2.616
no_bank_conflicts           99.50      94.6%        1.349
```

![转置三步：先合并写，再消 bank 冲突，追上拷贝](assets/04-memory/fig-04.svg)

在新卡上复现这组实验时，矩阵必须远大于 L2 容量（H100 L2 为 50 MB[[10]](https://docs.nvidia.com/cuda/hopper-tuning-guide/)），否则测到的是 L2 带宽而非 HBM 带宽。全局合并与片上消冲突两层必须依次打通：只修一层，等待就会原封不动转到另一层。

## 第 6 章 · 归约七步：从发散到指令开销

归约把 $`n`$ 个数合成一个（求和、最大值、范数）。因为块之间无法用 `__syncthreads()` 同步，经典做法是两遍归约：第一遍每块算出局部部分和写回全局内存，第二遍再归约这些部分和。Harris 2007 年的经典讲义在 G80（384 位总线、900 MHz DDR，理论带宽 $`384 \times 1800 / 8 = 86.4\;\text{GB/s}`$）上用每块 128 线程处理 4M 个 `int`，完整记录了**等待如何从访存与分支一步步转移到指令开销**[[5]](https://developer.download.nvidia.com/assets/cuda/files/reduction.pdf)。

运行 [`../04-memory/sim_memory.py`](../04-memory/sim_memory.py) 的 `reduce` 子命令复现七步实测（加 `--gpu h100-sxm` 可按占理论带宽比例估算 H100 耗时）：

```bash
python3 ../04-memory/sim_memory.py reduce --n 4194304 --dtype fp32
```

```text
基准：NVIDIA G80 (Harris 2007 公开实测，理论带宽 86.4 GB/s)
元素数：4194304，类型：fp32（4 B），读总流量：16.78 MB

阶段       优化说明                     GB/s      占理论%     时间 (ms)      累计加速
------------------------------------------------------------------------
stage1   交错寻址 + 分支发散             2.083      2.4%       8.054     1.00x
stage2   交错寻址 + bank 冲突          4.854      5.6%       3.456     2.33x
stage3   顺序寻址（消冲突）               9.741     11.3%       1.722     4.68x
stage4   加载时先加一次                17.377     20.1%       0.965     8.34x
stage5   展开最后一个 warp            31.289     36.2%       0.536    15.02x
stage6   完全展开循环                 43.996     50.9%       0.381    21.12x
stage7   每线程累加多个元素              62.671     72.5%       0.268    30.09x
```

![归约七步：G80 上从 2.083 GB/s 到 62.671 GB/s，累计 30.04 倍](assets/04-memory/fig-05.svg)

七步清晰分成前后两段[[5]](https://developer.download.nvidia.com/assets/cuda/files/reduction.pdf)：

- **第 1～3 步修分支与 bank**：第 1 版用 `tid % (2*s) == 0` 交错寻址，同 warp 内半数以上线程空转且取模昂贵（8.054 ms，2.083 GB/s）；第 2 版改用连续线程索引 `index = 2 * s * tid` 消掉发散，却引入共享内存 bank 冲突（3.456 ms，4.854 GB/s）；第 3 版改用步长从 `blockDim.x / 2` 逐轮减半的顺序寻址 `sdata[tid] += sdata[tid + s]`，同 warp 连续访问彻底消掉冲突（1.722 ms，9.741 GB/s，累计 4.68 倍）。但第 3 版在加载完数据进入树归约第一轮时，就有一半线程立刻无事可干。
- **第 4～7 步减空闲线程与指令**：第 4 版在从全局内存加载时每线程先读两个数相加再写共享内存，直接让块数减半（0.965 ms，17.377 GB/s）；第 5 版展开最后 32 个活跃线程省去循环与 `__syncthreads()`（0.536 ms，31.289 GB/s）；第 6 版用模板参数编译期完全展开归约循环（0.381 ms，43.996 GB/s）；第 7 版让每个线程先用寄存器累加多个元素再进块内树归约（0.268 ms，62.671 GB/s，占理论带宽 72.5%，累计加速超 30 倍；输入扩到 32M 元素时达 73 GB/s）。

从第 4 版到第 7 版，访存模式分毫未变，吞吐却又翻了 3.6 倍——访存修好后，瓶颈已经移到空闲线程、循环分支和栅栏指令上。同时切忌照抄讲义第 5 版的 `volatile` 无同步 warp 展开：Volta 起独立线程调度使隐式 warp 同步失效，在新卡或新编译器下会偶发错误[[16]](https://developer.nvidia.com/blog/using-cuda-warp-level-primitives/)，现代写法一律用第 7 章的 `__shfl_down_sync` 替代。

## 第 7 章 · warp Shuffle、原子与 CUB：从寄存器到原子

### warp 内与块内两层归约

Kepler 引入的 shuffle 指令允许同一 warp 内的线程直接互读寄存器，一条指令顶替一串共享内存读写且无需 `__syncthreads()`[[6]](https://developer.nvidia.com/blog/faster-parallel-reductions-kepler/)。Volta 及以后统一采用带活动线程掩码的 `_sync` 变体（如 `__shfl_down_sync`），在分支发散场景下同样保证同步语义[[16]](https://developer.nvidia.com/blog/using-cuda-warp-level-primitives/)。

warp 内求和以 `offset = 16, 8, 4, 2, 1` 连做五轮 `__shfl_down_sync`，全程留在寄存器，五轮后 lane 0 持有整 warp 的和[[6]](https://developer.nvidia.com/blog/faster-parallel-reductions-kepler/)。整块归约由此压缩成干净的两层：

1. 每个 warp 用 shuffle 归约自己的 32 个值，由各 warp 的 lane 0 写进共享内存里一个长度最多 32 的小数组；
2. 仅执行一次 `__syncthreads()` 后，第 0 个 warp 读回该小数组再做一次 shuffle 归约，得出整块的和。

对比第 6 章的共享内存树，共享内存占用从每块一整份输入缩减到 32 个字，`__syncthreads()` 从每轮一次压到仅一次；配合 grid-stride 循环先在寄存器里累加多个元素，就是现代块内归约的标准实现[[6]](https://developer.nvidia.com/blog/faster-parallel-reductions-kepler/)。

### 块间原子、warp 聚合与 CUB

Kepler 起硬件全局原子足够快，块内归约完成后每块只需发一次 `atomicAdd` 即可在单次 launch 内算完全局归约，省掉第二次 kernel 和临时缓冲[[6]](https://developer.nvidia.com/blog/faster-parallel-reductions-kepler/)。但浮点加法不满足结合律，原子操作每次运行的累加顺序不可控，结果不再逐位一致——需要确定性训练或精确对拍的场景绝不能用浮点原子，必须保留两遍归约或使用 CUB 的 device 级确定性接口。

高竞争原子场景（如 stream compaction 过滤）可用 **warp 聚合** 化解冲突：先在 warp 内通过投票指令统计当前 warp 共要写几个元素，只推选 1 个线程发一次原子拿全局起始偏移，再广播给 warp 内其余线程各自写入。Adinets 在 Kepler 上实测这一改动提速最高达 **21 倍**，有效带宽超 80 GiB/s，追平纯拷贝[[18]](https://developer.nvidia.com/blog/cuda-pro-tip-optimized-filtering-warp-aggregated-atomics/)。直方图则是另一类原子密集负载，自 Maxwell 起硬件支持高速共享内存原子，先在共享内存聚局部直方图再合并到全局内存是标准模式[[19]](https://developer.nvidia.com/blog/gpu-pro-tip-fast-histograms-using-shared-atomics-maxwell/)。

生产工程中，归约、前缀和（scan）、直方图和排序应优先调用 NVIDIA CCCL 里的 **CUB**（提供 warp、block、device 三级模板原语）[[20]](https://nvidia.github.io/cccl/unstable/cub/index.html)。CUB 按架构、数据规模和类型自动选择最优实现，实测性能与手写持平或更优[[6]](https://developer.nvidia.com/blog/faster-parallel-reductions-kepler/)；在前缀和上，CUB 的 device 级扫描采用 Merrill 和 Garland 的单遍 decoupled look-back 算法，比 GPU Gems 3 的经典两遍扫描少一半全局访存[[21]](https://developer.nvidia.com/gpugems/gpugems3/part-vi-gpu-computing/chapter-39-parallel-prefix-sum-scan-cuda)[[22]](https://research.nvidia.com/sites/default/files/pubs/2016-03_Single-pass-Parallel-Prefix/nvr-2016-002.pdf)。只有当归约必须和自定义算子深度融合进同一个 kernel 时，才值得手写。

## 第 8 章 · 向量化与异步拷贝：Ampere 与 Hopper 的搬运优化

传统从全局内存到共享内存的搬运要走 `LDG` → 寄存器 → `STS` → 共享内存：数据在寄存器中转既白占宝贵寄存器压低占用率，又迫使线程停等加载回来再写共享内存，搬运与计算只能靠切换 warp 掩盖[[23]](https://developer.nvidia.com/blog/controlling-data-movement-to-boost-performance-on-ampere-architecture/)。Ampere 和 Hopper 相继把搬运从线程寄存器里剥离出来：

- **LDGSTS / `cp.async`（CC 8.0+）**：面向逐元素的小粒度全局到共享异步拷贝，绕开寄存器直达共享内存，发起线程无需等待可立刻继续算[[24]](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html)。支持 4、8、16 字节拷贝——其中 4/8 字节同时缓存进 L1，16 字节可走 L1 bypass 不污染缓存；两侧均按 128 字节对齐时吞吐最优[[24]](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html)。在 C++ 层配合 `cuda::barrier` 或 `cuda::pipeline` 编排多级流水，盖住约 478.8 周期的全局内存延迟[[9]](https://arxiv.org/abs/2402.13499)[[25]](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-barriers.html)[[26]](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/pipelines.html)。
- **TMA（CC 9.0+）**：主机端先构造多维张量描述符 `CUtensorMap`（写明维度、步长与子块形状），kernel 里仅需单个线程发起一次批量搬运，硬件自动生成全部地址并通过共享内存里的 `mbarrier` 通知完成[[24]](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html)。在线程块集群内还支持多播——一份显存读取同时写进集群多个块的共享内存，并可按 swizzle 布局直接落地避免 bank 冲突。实际工程中通常经由 CUTLASS / CuTe[[27]](https://github.com/NVIDIA/cutlass)、ThunderKittens[[28]](https://arxiv.org/abs/2410.20399) 调用（Colfax 教程有完整拆解[[29]](https://research.colfax-intl.com/tutorial-hopper-tma/)），与 `wgmma` 的配合见 [GPU-06](./06-tensor-core.md) 与 [GPU-07](./07-dsl.md)。

![片外到共享内存三代演进：从寄存器中转到 TMA 硬件搬运](assets/04-memory/fig-06.svg)

注意适用边界：逐元素 kernel 每个元素只算一两次，没有足够计算可与搬运重叠也不缺寄存器，强加 `cp.async` 或 TMA 只会让代码复杂度翻倍却不提速；异步搬运专为片上反复计算的矩阵乘、注意力等高复用算子而生。

## 第 9 章 · L2 持久化：小数据的大流量优化

### set-aside 与访问策略窗口

从 CC 8.0 起，CUDA 允许把 L2 划出一块 **set-aside** 区域，通过 `cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, size)` 配置，上限与总容量由 `cudaGetDeviceProperties` 的 `persistingL2CacheMaxSize`、`l2CacheSize`、`accessPolicyMaxWindowSize` 查询[[30]](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/l2-cache-control.html)。set-aside 不是别人碰不得的私有区，而是在替换竞争中给持久化访问更高保留优先级——空闲时普通流式访问照样能用它。

通过挂在 stream（`cudaStreamSetAttribute`）或 CUDA Graph kernel 节点（`cudaGraphKernelNodeSetAttribute`）上的访问策略窗口 `accessPolicyWindow`（指定 `[base_ptr, base_ptr + num_bytes)`、`hitRatio`、`hitProp`、`missProp`），硬件以概率 `hitRatio` 随机将窗口内访问标记为持久化[[30]](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/l2-cache-control.html)。

### `hitRatio` 预算与重置

所有并发窗口的有效持久化总量不应超过 set-aside，否则持久化缓存行会互相驱逐（例如 set-aside 16 KB、窗口 32 KB 时设 `hitRatio = 0.5` 恰好装满，设 `1.0` 则反复颠簸；两个并发 16 KB 窗口也应各取 `0.5`）[[30]](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/l2-cache-control.html)：

$$
\sum_{i} \left(\text{window\_size}_i \times \text{hitRatio}_i\right) \le \text{set-aside}
$$

阶段切换后必须显式重置（对旧窗口重设 `cudaAccessPropertyNormal` 或调用 `cudaCtxResetPersistingL2Cache()`），不要指望缓存行自动过期，否则会长期挤占后续不带窗口的 kernel。环境限制有两条：MIG 模式下 L2 持久化不可用；MPS 模式下进程不能调 `cudaDeviceSetLimit`，只能在 MPS 启动时通过环境变量 `CUDA_DEVICE_DEFAULT_PERSISTING_L2_CACHE_PERCENTAGE_LIMIT` 预设[[30]](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/l2-cache-control.html)[[31]](https://docs.nvidia.com/deploy/mps/)。

![L2 持久化：窗口 × hitRatio 不要超过 set-aside](assets/04-memory/fig-07.svg)

L2 持久化只适合「热点小表反复读 + 大量一次性流式数据冲刷 L2」的场景（如 batch 内高频命中的热点 embedding 行）。开关前后务必用 `ncu --metrics dram__bytes_read.sum` 和 L2 命中率对账[[3]](https://developer.nvidia.com/blog/unlock-gpu-performance-global-memory-access-in-cuda/)[[11]](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)：只有 L2 命中率上升、DRAM 读字节下降、kernel 耗时缩短三者同时出现，才算真正命中关键路径，同时还要复测后续普通 kernel 有无退化。

## 第 10 章 · 归约类算子融合与验证：softmax、LayerNorm 与测试

### 小算子占大时间与 softmax 字节账

Ivanov 等人分析 BERT 训练发现：张量收缩（矩阵乘）占 99.80% 浮点运算与 61.0% 时间；统计归一化（softmax、LayerNorm）只占 0.17% 浮点运算却吞掉 25.5% 时间；逐元素运算占 0.03% 浮点运算与 13.5% 时间[[7]](https://arxiv.org/abs/2007.00072)。单个归一化 kernel 看上去不过几十微秒，拆成多步反复读写显存后，合起来就会吃掉四分之一的训练时间。

以 $`M \times N`$ 矩阵的 softmax 为例[[8]](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html)：

- **逐步实现**（求行最大值、减最大值取指数、求行和、相除）：共从 HBM 读 $`5MN + 2M`$ 个元素、写回 $`3MN + 2M`$ 个元素，总访存 $`8MN + 4M`$。
- **融合实现**：整行一次读进片上算完写回，读写各 $`MN`$ 个元素，总访存 $`2MN`$，理论加速比：

$$
\text{Speedup}_{\text{softmax}} = \frac{8MN + 4M}{2MN} \approx 4\times
$$

![softmax 不融合：DRAM 读写约是融合版的 4 倍](assets/04-memory/fig-08.svg)

融合的前提是一行放得进片上存储（Triton 教程将行长向上取到 2 的幂由单个 program 处理整行[[8]](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html)）；行太长放不下时，使用 Milakov 和 Gimelshein 的 **online softmax** 在一遍扫描内同步维护 running max 与缩放和，单算子最多快 1.3 倍、与 TopK 融合最多快 5 倍[[32]](https://arxiv.org/abs/1805.02867)（注意力中的完整推导见 [GPU-08](./08-attention.md)）。

### LayerNorm、编译器融合与字节验证

LayerNorm 与 softmax 结构一致（行内归约均值和方差 + 逐元素标准化、缩放和平移），Triton 教程[[33]](https://triton-lang.org/main/getting-started/tutorials/05-layer-norm.html) 和 Apex[[34]](https://github.com/NVIDIA/apex) 均提供了前反向融合参考实现。不想手写时，PyTorch 2 的 `torch.compile` 默认后端 TorchInductor 会把相邻逐元素与归约算子自动编译成融合 Triton kernel[[35]](https://pytorch.org/assets/pytorch2-2.pdf)。

融合有没有真正落盘，必须用 `ncu` 核对两个硬数：kernel 个数是否减少，以及 `dram__bytes_read.sum` / 写字节是否贴近一读一写的理论值 $`2MN \times \text{sizeof(elem)}`$[[3]](https://developer.nvidia.com/blog/unlock-gpu-performance-global-memory-access-in-cuda/)[[11]](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)。若字节数已降到底而时间没降，瓶颈已转到指令层，回到第 6 章的思路继续排查。

## 第 11 章 · 上线前核对清单、代码练习与自测

### 📌 核对清单

| 检查项 | 怎样查 | 通过的标志 |
|---|---|---|
| 有拷贝带宽作参照 | 同一张卡上测一个读写字节数相同的拷贝 kernel（第 1、5 章） | 有效带宽和拷贝带宽之比写进性能报告 |
| 全局加载已合并 | `ncu` 的 `sectors / requests`（第 2 章） | 4 字节元素的加载接近 4 |
| `threadIdx.x` 对上连续维 | 对照张量布局检查下标（第 3 章） | 相邻线程读相邻地址 |
| 向量化真的生效 | `cuobjdump -sass` 看加载指令（第 3 章） | 出现 `LDG.E.128`，尾部有标量处理 |
| 共享内存无冲突 | 按 $`\gcd(s, 32)`$ 估算，`ncu` 看冲突计数（第 4 章） | 按列读的 tile 已补一列或 swizzle |
| 同步正确 | `compute-sanitizer --tool racecheck`（第 4 章） | 无共享内存竞争报告；warp 内通信用 `_sync` 原语 |
| 归约的确定性符合要求 | 确认块间合并用的是原子还是两遍（第 7 章） | 需要逐位可复现的地方不用浮点原子 |
| 归约类算子已融合 | 数 kernel 个数，`ncu` 抓 DRAM 读写字节（第 10 章） | 字节数接近一读一写的理论值 |

### 代码练习

在 [`../04-memory/`](../04-memory/) 目录下运行 11 项单元测试与四个模拟器子命令（纯 Python，无需 GPU）：

```bash
cd ../04-memory
python3 test_memory.py
python3 sim_memory.py coalesce --pattern row --m 128 --n 32 --stride 1
python3 sim_memory.py coalesce --pattern col --m 128 --n 32 --stride 1
python3 sim_memory.py bank --stride 1
python3 sim_memory.py bank --stride 16
python3 sim_memory.py bank --stride 32
python3 sim_memory.py transpose --m 4096 --n 4096
python3 sim_memory.py reduce --n 4194304 --dtype fp32
```

推荐动手验证三件事：

1. 运行 `test_memory.py`，确认全部 11 项测试输出 `ok`（覆盖错位 5 sector、步长 2/4/8、按列 32 sector、`gcd(s, 32)` 冲突、Harris 转置与七步归约单调性）。
2. 给 `transpose` 与 `reduce` 加上 `--gpu h100-sxm` 参数，观察按带宽比例缩放后的 H100 参考耗时。
3. 有 GPU 机器时，用 `nvcc -O3 -std=c++17 -arch=sm_80` 编译 `coalesce.cu`、`transpose.cu`、`reduce.cu`，运行 `./ncu_mem.sh ./transpose` 和 `./ncu_mem.sh ./reduce` 对照清单核对 `sectors / requests` 与 bank 冲突计数。

### 自测题

**1. 一个 warp 读 32 个 `float`，起点比 32 字节边界偏了 4 字节，要几个 32 字节事务？有效占比多少？**

**答**：5 个[[2]](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)，有效占比 $`128 / 160 = 80\%`$。

**2. 结构体有 4 个 `float` 字段，32 个线程各读一个对象的同一字段，要几个事务？怎么改？**

**答**：步长 4 个字，每个 32 字节段里只有 2 个线程的数据，共 16 个事务，有效占比 25%。改成 SoA，回到 4 个事务。

**3. 共享内存里 `float tile[32][32]`，按列读是几路冲突？声明成 `tile[32][33]` 呢？**

**答**：按列读相邻线程差 32 个字，$`\gcd(32, 32) = 32`$ 路；补一列后差 33 个字，$`\gcd(33, 32) = 1`$，无冲突[[1]](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html)。

**4. Harris 的转置从 51.3 GB/s 到 99.5 GB/s，这一步改的是什么？为什么前一步没有到位？**

**答**：前一步经共享内存中转合并了全局读写，但按列读 tile 撞上 32 路 bank 冲突；这一步补一列消掉冲突，追到同卡拷贝的 94.6%[[4]](https://developer.nvidia.com/blog/efficient-matrix-transpose-cuda-cc/)。

**5. 归约第 4 版到第 7 版，带宽从 17.377 GB/s 到 62.671 GB/s，访存模式变了吗？**

**答**：没有。访存模式在第 3 版就已修好，后四步消的是空闲线程、循环与同步指令开销[[5]](https://developer.download.nvidia.com/assets/cuda/files/reduction.pdf)。

**6. softmax 逐步实现和融合实现的读写元素数各是多少？**

**答**：逐步实现读 $`5MN + 2M`$、写 $`3MN + 2M`$，融合后读写各 $`MN`$，理论加速约 4 倍[[8]](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html)。

### 下一步

消掉全局白搬、片上冲突与多余的显存往返后，访存受限的算子能贴近拷贝带宽。矩阵乘这类高复用密集算子不同，单次搬运合规后，瓶颈转到乘加单元等数据——下一篇 [GPU-05｜硬件｜GEMM 逐步优化：从朴素循环到 warp 分块](./05-gemm.md) 讲如何用块分块、线程分块与双缓冲流水把这份等待藏到计算后面。

## 参考文献

按正文首次引用顺序编号，资料截至 2026 年 11 月中。

[1] NVIDIA. CUDA Programming Guide, Writing CUDA Kernels (2026) [docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html)

[2] NVIDIA. CUDA C++ Best Practices Guide (2026) [docs.nvidia.com/cuda/cuda-c-best-practices-guide/](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)

[3] Devaramani, Bentz, Scudiero. Unlock GPU Performance: Global Memory Access in CUDA. NVIDIA Technical Blog (2025) [developer.nvidia.com/blog/unlock-gpu-performance-global-memory-access-in-cuda/](https://developer.nvidia.com/blog/unlock-gpu-performance-global-memory-access-in-cuda/)

[4] Harris. An Efficient Matrix Transpose in CUDA C/C++. NVIDIA Technical Blog (2013) [developer.nvidia.com/blog/efficient-matrix-transpose-cuda-cc/](https://developer.nvidia.com/blog/efficient-matrix-transpose-cuda-cc/)

[5] Harris. Optimizing Parallel Reduction in CUDA. NVIDIA (2007) [developer.download.nvidia.com/assets/cuda/files/reduction.pdf](https://developer.download.nvidia.com/assets/cuda/files/reduction.pdf)

[6] Luitjens. Faster Parallel Reductions on Kepler. NVIDIA Technical Blog (2014) [developer.nvidia.com/blog/faster-parallel-reductions-kepler/](https://developer.nvidia.com/blog/faster-parallel-reductions-kepler/)

[7] Ivanov et al. Data Movement Is All You Need: A Case Study on Optimizing Transformers. MLSys (2021) [arxiv.org/abs/2007.00072](https://arxiv.org/abs/2007.00072)

[8] Tillet et al. Triton 教程：Fused Softmax (2026) [triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html)

[9] Luo et al. Benchmarking and Dissecting the Nvidia Hopper GPU Architecture. arXiv (2024) [arxiv.org/abs/2402.13499](https://arxiv.org/abs/2402.13499)

[10] NVIDIA. Hopper Tuning Guide (2026) [docs.nvidia.com/cuda/hopper-tuning-guide/](https://docs.nvidia.com/cuda/hopper-tuning-guide/)

[11] NVIDIA. Nsight Compute Profiling Guide (2026) [docs.nvidia.com/nsight-compute/ProfilingGuide/index.html](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)

[12] He. Making Deep Learning Go Brrrr From First Principles (2022) [horace.io/brrr_intro.html](https://horace.io/brrr_intro.html)

[13] Luitjens, Devaramani. CUDA Pro Tip: Increase Performance with Vectorized Memory Access. NVIDIA Technical Blog (2025) [developer.nvidia.com/blog/cuda-pro-tip-increase-performance-with-vectorized-memory-access/](https://developer.nvidia.com/blog/cuda-pro-tip-increase-performance-with-vectorized-memory-access/)

[14] Harris. CUDA Pro Tip: Write Flexible Kernels with Grid-Stride Loops. NVIDIA Technical Blog (2013) [developer.nvidia.com/blog/cuda-pro-tip-write-flexible-kernels-grid-stride-loops/](https://developer.nvidia.com/blog/cuda-pro-tip-write-flexible-kernels-grid-stride-loops/)

[15] NVIDIA. CUDA Binary Utilities (2026) [docs.nvidia.com/cuda/cuda-binary-utilities/index.html](https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html)

[16] NVIDIA Technical Blog. Using CUDA Warp-Level Primitives (2018) [developer.nvidia.com/blog/using-cuda-warp-level-primitives/](https://developer.nvidia.com/blog/using-cuda-warp-level-primitives/)

[17] NVIDIA. Compute Sanitizer 文档 (2026) [docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html)

[18] Adinets. CUDA Pro Tip: Optimized Filtering with Warp-Aggregated Atomics. NVIDIA Technical Blog (2014) [developer.nvidia.com/blog/cuda-pro-tip-optimized-filtering-warp-aggregated-atomics/](https://developer.nvidia.com/blog/cuda-pro-tip-optimized-filtering-warp-aggregated-atomics/)

[19] Sakharnykh. GPU Pro Tip: Fast Histograms Using Shared Atomics on Maxwell. NVIDIA Technical Blog (2015) [developer.nvidia.com/blog/gpu-pro-tip-fast-histograms-using-shared-atomics-maxwell/](https://developer.nvidia.com/blog/gpu-pro-tip-fast-histograms-using-shared-atomics-maxwell/)

[20] NVIDIA. CUB 文档 (2026) [nvidia.github.io/cccl/unstable/cub/index.html](https://nvidia.github.io/cccl/unstable/cub/index.html)

[21] Harris, Sengupta, Owens. Parallel Prefix Sum (Scan) with CUDA. GPU Gems 3, Chapter 39 (2007) [developer.nvidia.com/gpugems/gpugems3/part-vi-gpu-computing/chapter-39-parallel-prefix-sum-scan-cuda](https://developer.nvidia.com/gpugems/gpugems3/part-vi-gpu-computing/chapter-39-parallel-prefix-sum-scan-cuda)

[22] Merrill, Garland. Single-pass Parallel Prefix Scan with Decoupled Look-back. NVIDIA Technical Report NVR-2016-002 (2016) [research.nvidia.com/sites/default/files/pubs/2016-03_Single-pass-Parallel-Prefix/nvr-2016-002.pdf](https://research.nvidia.com/sites/default/files/pubs/2016-03_Single-pass-Parallel-Prefix/nvr-2016-002.pdf)

[23] Tardy, Edwards. Controlling Data Movement to Boost Performance on the NVIDIA Ampere Architecture. NVIDIA Technical Blog (2020) [developer.nvidia.com/blog/controlling-data-movement-to-boost-performance-on-ampere-architecture/](https://developer.nvidia.com/blog/controlling-data-movement-to-boost-performance-on-ampere-architecture/)

[24] NVIDIA. CUDA Programming Guide, Asynchronous Data Copies (2026) [docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html)

[25] NVIDIA. CUDA Programming Guide, Asynchronous Barriers (2026) [docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-barriers.html](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-barriers.html)

[26] NVIDIA. CUDA Programming Guide, Pipelines (2026) [docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/pipelines.html](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/pipelines.html)

[27] NVIDIA. CUTLASS 与 CuTe DSL 代码仓库 (2026) [github.com/NVIDIA/cutlass](https://github.com/NVIDIA/cutlass)

[28] Spector et al. ThunderKittens: Simple, Fast, and Adorable AI Kernels. arXiv (2024) [arxiv.org/abs/2410.20399](https://arxiv.org/abs/2410.20399)

[29] Colfax Research. CUTLASS Tutorial: Mastering the NVIDIA Tensor Memory Accelerator (TMA) (2024) [research.colfax-intl.com/tutorial-hopper-tma/](https://research.colfax-intl.com/tutorial-hopper-tma/)

[30] NVIDIA. CUDA Programming Guide, L2 Cache Control (2026) [docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/l2-cache-control.html](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/l2-cache-control.html)

[31] NVIDIA. Multi-Process Service (2026) [docs.nvidia.com/deploy/mps/](https://docs.nvidia.com/deploy/mps/)

[32] Milakov, Gimelshein. Online normalizer calculation for softmax. arXiv (2018) [arxiv.org/abs/1805.02867](https://arxiv.org/abs/1805.02867)

[33] Tillet et al. Triton 教程：Layer Normalization (2026) [triton-lang.org/main/getting-started/tutorials/05-layer-norm.html](https://triton-lang.org/main/getting-started/tutorials/05-layer-norm.html)

[34] NVIDIA. Apex 代码仓库，fused LayerNorm (2026) [github.com/NVIDIA/apex](https://github.com/NVIDIA/apex)

[35] Ansel et al. PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation. ASPLOS (2024) [pytorch.org/assets/pytorch2-2.pdf](https://pytorch.org/assets/pytorch2-2.pdf)

---

[在 Colab 里跑本章 CPU 练习](https://colab.research.google.com/github/zyaochen/zero-to-gpu/blob/main/colab/04-memory.ipynb) · 上一章：[GPU-03｜硬件｜CUDA 编程模型：线程层级、stream 与编译链](./03-cuda.md) · [目录](./README.md) · 下一章：[GPU-05｜硬件｜GEMM 逐步优化：从朴素循环到 warp 分块](./05-gemm.md)
