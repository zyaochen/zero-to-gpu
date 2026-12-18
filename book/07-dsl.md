# GPU-07｜硬件｜Triton、CUTLASS 与 CuTe DSL

> 🎯 **这篇文档解决什么问题**：GPU-05 和 GPU-06 用 CUDA C++ 把矩阵乘从朴素循环写到 Tensor Core，每一步都要手算分块、共享内存、同步和流水，换一代架构又要重来。厂商库快，但难以定制，比如把激活函数融进矩阵乘。本篇讲手写之外的两条路：Triton 把块内的线程细节交给编译器，CUTLASS 和 CuTe DSL 把 GEMM 拆成可组合的部件、用布局描述数据和线程的对应。读完你能判断一个算子该停在哪一层，以及每一层要你自己负责什么。

**使用方式**：第 1 章定比较的尺子。第 2、3 章讲 Triton 的块程序和官方矩阵乘教程。第 4、5 章讲 CuTe 布局、CUTLASS 3.x 的分层以及 CuTe DSL。第 6 章讲 Hopper 的 TMA 与 warp 特化，第 7 章用 FlashAttention 三代看融合的回报，第 8 章讲 Blackwell 的 `tcgen05`。第 9 章讲调试和选层，第 10 章给核对清单、代码练习和自测。

**代码**：配套目录 [`../07-dsl/`](../07-dsl/) 包含 CPU 模拟器 [`sim_dsl.py`](../07-dsl/sim_dsl.py)（Triton `GROUP_SIZE_M` 块分组、CuTe 布局代数、各 GPU 真实共享内存上限过滤与 32-bank `Swizzle<B, M, S>` 位级模拟）、[`sim_autotune.py`](../07-dsl/sim_autotune.py)（共享内存预算、持久化网格 `min(SM, tiles)` 与多卡 autotune 扫描）以及 [`test_dsl.py`](../07-dsl/test_dsl.py)（8 个单元测试），纯 Python 标准库可跑；[`gpu_triton_mm.py`](../07-dsl/gpu_triton_mm.py)、[`gpu_cute_add.py`](../07-dsl/gpu_cute_add.py) 与 [`bench_dsl.sh`](../07-dsl/bench_dsl.sh) 需 NVIDIA GPU 运行。

**主线位置**：GPU-00（[GPU-00｜索引｜从 0 开始 GPU 优化：路线、章节与练习](./README.md)）建立了时间账 $`T = T_{\text{compute}} + W_{\text{mem}} + W_{\text{host}} + W_{\text{comm}} + W_{\text{idle}}`$。GPU-04 到 GPU-06 在 CUDA C++ 里处理 kernel 内部的 $`W_{\text{mem}}`$ 和 Tensor Core 喂数问题。本篇不新增等待项，处理的是同一批等待“交给谁来消”：哪些流水、分块和异步留给编译器或库，哪些仍要自己写。抽象层最大的回报是融合，最重要的融合算子注意力交给 GPU-08（[GPU-08｜硬件｜注意力内核](./08-attention.md)）。

## 导读 · 先给结论

- **Triton 分块的是程序，不是线程**。一个程序实例处理一整块数据，线程分工、共享内存和指令选择交给编译器；块大小、warp 数和流水级数交给 autotune，key 一变就全部重测（第 1、2 章）[[1]](https://triton-lang.org/main/programming-guide/chapter-1/introduction.html)[[2]](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html)。
- **块的顺序影响 L2**。官方教程的 9×9 例子里，前 9 个输出块按行优先要读 90 块，分组顺序只读 54 块（唯一加载减少 40.0%），A100 上从 220 TFLOPS 提到 245 TFLOPS（第 3 章）[[2]](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html)。
- **配置要先放得下**。H100 单个线程块最多 227 KiB 动态 opt-in 共享内存（A100 为 163 KiB，RTX 4090 为 99 KiB），静态分配默认限 48 KiB；autotune 的候选集合要按目标卡先过滤（第 3 章）[[3]](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html)。
- **CuTe 把下标写成布局**。布局是 Shape 加 Stride，表示从坐标到索引的函数；组合、补集、除法、乘积把分块和按线程划分统一成布局运算，swizzle 用一次按位异或打散共享内存 bank（第 4 章）[[4]](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/01_layout.html)[[5]](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/02_layout_algebra.html)。
- **CUTLASS 按层组装 GEMM**。Device、Kernel、Collective、Atom 四层，定制通常只改一层；CUTLASS 4.x 的 CuTe DSL 用 Python 写同一套概念（第 5 章）[[6]](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/gemm_api_3x.html)[[7]](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/overview.html)。
- **Hopper 起搬运和计算分给不同 warp**。生产者 warpgroup 用 TMA 搬数据，消费者 warpgroup 做 Tensor Core 计算；FlashAttention-3 用这套办法在 H100 上 FP16 到 740 TFLOPs/s、75%，而第二代只有 35%（第 6、7 章）[[8]](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html)[[9]](https://arxiv.org/abs/2407.08608)。
- **Blackwell 换了指令**。`tcgen05.mma` 支持 4、6、8 位浮点和块缩放，CUTLASS 文档称比 WGMMA 快 2 到 4 倍；warp 特化的结构也变了，为 Hopper 编的 kernel 要重新生成（第 8 章）[[10]](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/blackwell_functionality.html)。

![一个算子该停在哪一层：能往上就不往下](assets/07-dsl/fig-01.svg)

**与系列其他文档的分工**：GPU-05（[GPU-05｜硬件｜GEMM 逐步优化：从朴素循环到 warp 分块](./05-gemm.md)）用 CUDA C++ 逐步优化 GEMM，本篇看同一件事在更高的抽象层怎么写。GPU-06（[GPU-06｜硬件｜Tensor Core 与低精度：从 mma 到 FP8 和 FP4](./06-tensor-core.md)）讲 `wgmma`、TMA、`tcgen05` 和低精度格式的指令细节，本篇只讲它们对写法的影响。GPU-08（[GPU-08｜硬件｜注意力内核](./08-attention.md)）讲注意力内核。GPU-14（[GPU-14｜单机｜性能分析与 Profiling](./14-profiling.md)）讲 Nsight Compute 等分析工具，本篇用到时只说看什么。

## 第 1 章 · 三层抽象：流水和分块由谁来排

GPU-05 用 CUDA C++ 把矩阵乘从朴素循环一步步改到 warp 分块，GPU-06 换上了 Tensor Core。每一步都要手算分块大小、共享内存布局、同步点和流水深度。本章先看清手写之外的两条路分别替你做了哪些事，又把哪些事留给你，再定下本篇比较的尺子。

### 手写 CUDA：线程是单位，什么都自己排

CUDA 的编程模型是标量程序加分块的线程：你写一个线程做什么，再决定多少线程组成一个块。Triton 的文档把两者的差别概括成一组对照：CUDA 是“标量程序、分块线程”，Triton 是“分块程序、标量线程”[[1]](https://triton-lang.org/main/programming-guide/chapter-1/introduction.html)。在 CUDA 里，分块大小、哪些数据进共享内存、什么时候同步、几级流水、用哪条 Tensor Core 指令，全由写 kernel 的人决定。好处是没有任何东西挡在你和硬件之间；代价是每换一代架构，这些决定大多要重做一遍。

### Triton 和 CUTLASS：两种分工

**Triton** 把分块的单位从线程提到程序：一个程序实例处理一整块数据，块内怎么分给线程、怎么合并访存、怎么排流水，交给编译器[[1]](https://triton-lang.org/main/programming-guide/chapter-1/introduction.html)。你仍然决定块多大、块按什么顺序处理、要试哪些配置。

**CUTLASS** 走另一条路。它是 C++ 模板库，把 GEMM 拆成设备、kernel、collective、原子操作几层可以组合的部件[[6]](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/gemm_api_3x.html)；底下的 CuTe 用布局（Layout）描述数据和线程怎么对应[[4]](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/01_layout.html)。从 3.0 起，接口按 GEMM 算法本身的结构来分层，不再绑在某一代 GPU 上[[11]](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cutlass_3x_design.html)。CUTLASS 4.x 又加了 Python 写法 CuTe DSL，概念和 CuTe C++ 一一对应[[7]](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/overview.html)。

为什么不直接调厂商库？Triton 矩阵乘教程给的理由是：cuBLAS 这类库多半闭源，难以按深度学习的需要定制，例如把激活函数融进矩阵乘[[2]](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html)。需要定制、又不想从线程写起，就落到这两层。

![三层写法的分工：从左到右，交给编译器和库的越多](assets/07-dsl/fig-02.svg)

### 尺子：同一个矩阵乘，和谁比

比较三层写法必须用同一把尺子。理论上限查 GPU-02 的 Roofline：H100 SXM 规格页上 BF16 Tensor Core 是 1,979 TFLOPS，星号注明这是含 2:4 结构化稀疏的数[[12]](https://www.nvidia.com/en-us/data-center/h100/)，稠密矩阵乘的上限只有它的一半，约 989.5 TFLOPS。工程里如果把 1,979 TFLOPS 当目标，怎么调都会觉得“离峰值差一半”。实际评估时，一方面用稠密峰值锚定天花板，另一方面用同卡同形状的 cuBLAS（PyTorch 里的 `torch.matmul`）作为工程基线——Triton 教程本身的单元测试也是先拿 `torch.matmul` 对齐数值，再比吞吐[[2]](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html)。

差距出来后，沿着块调度、共享内存预算、软件流水和底层指令四个维度逐层定位：能在当前抽象层靠改配置或改布局解决的就留在本层，这一层表达不了时再往下切一层。

## 第 2 章 · Triton 的块程序：你写块，编译器排线程

第 1 章说 Triton 以块为单位。本章看这个模型具体长什么样：一个程序实例拿到什么、读写怎么表达、配置怎么交给自动调优。读懂这一层，后面两章的矩阵乘案例才看得懂改的是什么。

### 一个程序实例处理一块

Triton 重新审视了 GPU 上的 SPMD 执行模型，把被分块的对象从线程换成了程序[[1]](https://triton-lang.org/main/programming-guide/chapter-1/introduction.html)。写法上，用 `@triton.jit` 装饰一个函数，启动时给一个网格；每个程序实例用 `tl.program_id(axis)` 拿到自己的块号，用 `tl.arange` 生成块内的一组偏移，再用 `tl.load`、`tl.store` 成块读写，越界的部分用 `mask` 屏蔽。矩阵乘里，每个程序实例负责输出矩阵 C 的一个 $`\text{BLOCK\_M} \times \text{BLOCK\_N}`$ 块，沿 $`K`$ 维循环，每次读 A、B 各一块，用 `tl.dot` 累加到 FP32 累加器[[2]](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html)：

```python
@triton.jit
def matmul_kernel(
    a_ptr, b_ptr, c_ptr, M, N, K,
    stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    # 按 GROUP_SIZE_M 分组重排块坐标，提升 L2 复用（详见第 3 章）
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(a_ptr + offs_m[:, None] * stride_am + (k * BLOCK_K + offs_k)[None, :] * stride_ak,
                    mask=(offs_m[:, None] < M) & ((k * BLOCK_K + offs_k)[None, :] < K), other=0.0)
        b = tl.load(b_ptr + (k * BLOCK_K + offs_k)[:, None] * stride_bk + offs_n[None, :] * stride_bn,
                    mask=((k * BLOCK_K + offs_k)[:, None] < K) & (offs_n[None, :] < N), other=0.0)
        acc = tl.dot(a, b, acc)
    tl.store(c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn,
             acc.to(tl.bfloat16), mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))
```

这段代码里看不到 `threadIdx`，也看不到 `__shared__`。数据要不要先放进共享内存、warp 怎么分工、要不要发射 Tensor Core 指令，全部由编译器根据块大小和目标架构决定。你能影响编译器的旋钮集中在块形状、`num_warps`（一个程序实例占几个 warp）和 `num_stages`（软件流水级数）上。

![Triton 的一个程序实例：拿块号、成块读、成块算、成块写](assets/07-dsl/fig-03.svg)

### 配置交给 autotune

块多大、几个 warp、几级流水，最优值随矩阵形状和 GPU 架构变化。Triton 把候选配置列成一组 `triton.Config`，交给 `@triton.autotune` 装饰器；装饰器还要一个 `key`，只要 `key` 里的参数值一变，就把所有候选配置重测一遍[[2]](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html)。矩阵乘教程用的 `key` 是 $`(M, N, K)`$ 三个维度，CUDA 上第一组候选配置是 $`128 \times 256 \times 64`$ 的块、3 级流水、8 个 warp[[2]](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html)。

线上服务千万不要把 autotune 直接留到推理请求到来时现场跑：一旦遇到新形状，首请求要卡住把整套候选配置全编全测一遍，尾延迟立刻炸掉。另外，实测挑出的最优值如果正好顶在候选集合的边界上，说明搜索空间还不够宽；而且这组最优值只对当前卡型和当前 Triton 版本成立。成熟的工程做法是离线对业务常见形状区间调优并把配置表固化下来，换卡或升级 Triton 后再重新离线校准并复测确认不是测量噪声。

## 第 3 章 · Triton 矩阵乘：块的顺序、共享内存预算与持久化网格

第 2 章讲了块程序模型，本章看矩阵乘里直接左右性能的三个决定：程序实例按什么顺序扫过输出块、一组配置能不能放进目标卡的共享内存，以及持久化（persistent）kernel 怎么缩减启动网格。

### 块的顺序决定 L2 命中

每个程序实例算 C 的一块，要读 A 的一整行块和 B 的一整列块。同一时刻在 SM 上并发跑的程序实例如果读的是相同的行块和列块，数据就能在 L2 里复用。教程举的 9×9×9 块网格例子里，算出前 9 个输出块时，朴素行优先会扫完 A 的第 0 行（9 块）和 B 的全部 9 列（81 块），共加载 90 个唯一输入块；改成 `GROUP_SIZE_M=3` 的分组顺序后，前 9 个输出块排成一个 3×3 的子方阵，只覆盖 A 的 3 行（27 块）和 B 的 3 列（27 块），总共只读 54 块[[2]](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html)。

运行 [`../07-dsl/sim_dsl.py`](../07-dsl/sim_dsl.py) 可以精确复现这组 90 → 54 的账本：

```bash
python3 ../07-dsl/sim_dsl.py block-order \
  --m 1152 --n 1152 --k 1152 --group-size-m 3 \
  --block-size-m 128 --block-size-n 128 --block-size-k 128
```

```text
Triton 块调度分析 (1152×1152×1152, block=128×128×128)
  网格尺寸 (M×N×K 块)       9×9×9 (输出 81 块)
  考察窗口 (前 N 个输出块)  9
  行主序唯一 A/B 块加载     90 块 (1 A行 + 9 B列)
  GROUP_SIZE_M=3 唯一加载  54 块 (3 A行 + 3 B列)
  L2 唯一块加载减少         40.0%
```

教程报告，仅仅调整块顺序就能在某些架构上让矩阵乘提速 10% 以上，例如 A100 上从 220 TFLOPS 提到 245 TFLOPS[[2]](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html)。CUTLASS 里对应的部件叫 threadblock swizzle，目标完全一致：让同时运行的线程块大致在同一时间访问相同的全局内存块[[8]](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html)。

![算前 9 个输出块：行优先读 90 块，分组顺序只读 54 块](assets/07-dsl/fig-04.svg)

### 共享内存预算与持久化网格

块越大、流水越深，同时驻留在共享内存里的 A、B 块就越多。以单块多级缓冲粗算：

$$\text{SMEM}_{\text{block}} \approx \text{num\_stages} \times (B_M B_K + B_K B_N) \times \text{sizeof(dtype)} + 1\;\text{KiB}$$

套入教程第一组配置（FP16 下 $`B_M=128, B_N=256, B_K=64`$、3 级流水），得到 $`3 \times (128\times 64 + 64\times 256)\times 2 \approx 144\;\text{KiB}`$（粗算用于判量级，编译器实际分配略有浮动）。对照各代硬件的动态 opt-in 共享内存上限：H100 每个 SM 最多 228 KiB，单块最多 227 KiB；静态分配为了兼容仍限 48 KiB，超过 48 KiB 要走动态分配并显式申请[[3]](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html)。而 A100 单块上限是 163 KiB，RTX 4090 只有 99 KiB。因此把 A100 上调好的候选配置直接搬到别的卡上，轻则性能倒退，重则直接超出共享内存预算编译或运行失败。

在 [`../07-dsl/sim_autotune.py`](../07-dsl/sim_autotune.py) 里，对同一组 54 个 BF16 候选配置（$`B_K=64`$）按不同卡型过滤，H100（227 KiB）保留 46 个（85.2%），A100（163 KiB）保留 36 个（66.7%），RTX 4090（99 KiB）只剩 16 个（29.6%）。提前按目标卡上限过滤，可以省掉大量注定失败的编译时间。

另外，当输出瓦片数远多于 SM 数时（例如 $`4096 \times 4096`$ 按 $`64 \times 64`$ 切出 4096 块，而 H100 只有 132 个 SM），Triton 持久化矩阵乘教程采用固定网格 $`\min(\text{SM}, \text{tiles})`$：只启动 132 个常驻程序实例，每个实例循环处理最多 32 个输出瓦片，避免反复排程新块带来的尾效应与序幕开销[[16]](https://triton-lang.org/main/getting-started/tutorials/09-persistent-matmul.html)：

```bash
python3 ../07-dsl/sim_autotune.py persistent-grid --gpu h100-sxm --m 4096 --n 4096 --k 4096 --block-m 64 --block-n 64
```

```text
持久化 Kernel 网格分析 (H100 SXM, SM=132, 4096×4096×4096)
  输出瓦片网格               64×64 = 4096 blocks
  持久化启动块数             132 blocks (min(SM, tiles))
  每 SM 最多处理瓦片数       32
  网格缩减倍数               31.03x
```

## 第 4 章 · CuTe 布局：把下标公式变成可组合的对象

Triton 把下标藏进编译器。CUTLASS 走相反的路：把下标公式显式写成一个对象，叫布局（Layout），再给它一套运算，让分块、分线程、重排都用同一套运算表达。本章讲布局是什么、它的几种运算各做什么，以及 swizzle 怎么挂在布局上。

### 布局是 Shape 加 Stride

CuTe 文档的定义：布局是 Shape 和 Stride 组成的元组，它把 Shape 范围内的任意坐标，通过 Stride 映射到一个线性索引[[4]](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/01_layout.html)。说得更直白些，布局是从坐标空间到索引空间的函数[[4]](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/01_layout.html)。文档里的例子：Shape 为 $`(4, 2)`$、Stride 为 $`(1, 4)`$ 的布局，是一个 4×2 的列主序矩阵，沿列方向步长为 1，跨列步长为 4[[4]](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/01_layout.html)，坐标 $`(i, j)`$ 映射为 $`i \cdot 1 + j \cdot 4`$。

这个对象的用处在于它可以嵌套。Shape 和 Stride 都可以是嵌套的整数元组，于是“一个 warp 里 32 个线程怎么排”“一块数据在共享内存里怎么排”“一个 Tensor Core 指令要求寄存器里怎么排”都能用同一种对象写出来，再互相组合。如果相邻维度的步长恰好连续（例如行主序 `(256:128, 128:1)` 或列主序 `(128:1, 256:128)`），`coalesce` 会把它们合并成等价的一维连续布局 `(32768:1)`，便于编译器判断能否做大宽度向量化加载。

### 四种运算：组合、补集、除法、乘积

CuTe 给布局定义了一套代数：函数组合、用一个布局去复制另一个布局的乘积，以及用一个布局去拆分另一个布局的除法[[5]](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/02_layout_algebra.html)。几种运算的分工：

- **组合（composition）**：把一个布局当作从另一个布局里挑坐标的函数，是其余运算的基础[[5]](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/02_layout_algebra.html)。
- **补集（complement）**：找出一个布局没有碰到的那些元素，用另一个布局表示这些“剩下的”[[5]](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/02_layout_algebra.html)。分块时，块本身是一个布局，块与块之间怎么排就是它的补集。
- **除法（logical_divide）**：把布局 A 按 B 拆成两个 mode，第一个 mode 是 B 指到的元素，第二个是其余的[[5]](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/02_layout_algebra.html)。把数据按线程划分的工具都建立在除法上[[5]](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/02_layout_algebra.html)。
- **乘积（logical_product）**：第一个 mode 是 A，第二个 mode 按 B 复制 A[[5]](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/02_layout_algebra.html)，用来从小块拼出大块。

写 CuTe 代码有一条纪律：所有地址映射都通过布局和代数运算表达，不要在布局之外“临时”手写一套下标去补越界。一旦手写下标和布局脱节，换了块大小之后不仅容易算错，原本靠编译期静态形状保住的无冲突性质也会静默失效；需要特殊排列时，直接构造一个新布局去组合。

![CuTe 布局：坐标到索引的函数，加一套可组合的运算](assets/07-dsl/fig-05.svg)

### swizzle：在索引上做一次异或

共享内存按 32 个 4 字节 bank 组织（每周期 128 字节），同一 warp 的多个线程访问同一 bank 的不同地址时会被串行化（GPU-04 讲过）。CuTe 的 `Swizzle<B, M, S>` 是一个作用在线性索引上的按位映射：取出索引里的位段 $`[M+S,\; M+S+B)`$，右移 $`S`$ 位后与低位段 $`[M,\; M+B)`$ 做按位异或[[13]](https://raw.githubusercontent.com/NVIDIA/cutlass/main/include/cute/swizzle.hpp)：

$$\text{Swizzle}\langle B, M, S \rangle(a) = a \oplus \bigl((a \mathbin{\&} \text{mask}_{B, M+S}) \gg S\bigr)$$

把它和布局组合起来，逻辑坐标不变，物理地址被打散到不同的 bank。以一块 $`32 \times 32`$ 的 FP32 共享内存为例，无 swizzle 时行步长正好 128 字节（32 个 bank），按列读时 32 个线程全部撞在同一个 bank 上（32-way 冲突）；叠上 `Swizzle<5, 0, 5>` 后，行访问保持 1-way 无冲突，列访问从 32-way 直接降到 1-way 零冲突。用 [`sim_dsl.py`](../07-dsl/sim_dsl.py) 可以逐线程做位级验证：

```bash
python3 ../07-dsl/sim_dsl.py swizzle --dtype f32 --swizzle-bits 5
```

```text
CuTe Swizzle 32-Bank 冲突分析 (32×32, f32)
  硬件规格              32 banks × 4 B (128 B/周期)
  Swizzle 映射          Swizzle<5, 0, 5>
  无 Swizzle 冲突路数   行 1-way / 列 32-way
  Swizzle 后冲突路数    行 1-way / 列 1-way
  列访问冲突路数降幅    96.9%
```

实际工程里，CUTLASS 已经为常用的 Tensor Core 路径预先配好了 `Swizzle` 参数，改完布局后仍应以 Nsight Compute 的 bank 冲突计数和实测 kernel 时间一起复核。

## 第 5 章 · CUTLASS 3.x 与 CuTe DSL：按层组装一个 GEMM

第 4 章的布局是零件。本章看 CUTLASS 怎么把零件装成一个完整的 GEMM：分几层、每层管什么，以及 CUTLASS 4.x 的 Python 写法改变了什么。

### 四层 API：从主机接口到原子指令

CUTLASS 3.0 的 GEMM API 从高到低分四层：Device、Kernel、Collective，以及最底下的 Tiled MMA 和 Copy Atom[[6]](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/gemm_api_3x.html)。各层的分工：

- **Device**：主机侧接口，负责启动 kernel、管理可复用的主机侧参数；用户的 `.cu` 代码就是通过它调用 CUTLASS 的单卡 GEMM[[6]](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/gemm_api_3x.html)。
- **Kernel**：把 collective 排到彼此独立的输出块上，决定网格和块调度。
- **Collective**：一个线程块内主循环和尾声的实现。不同的并行单位可以有不同角色，例如在 warp 特化的算法里，有的 warp 负责拷数据，有的负责计算[[6]](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/gemm_api_3x.html)。
- **Tiled MMA / Copy Atom**：对应单条 Tensor Core 指令和单次拷贝，用 CuTe 布局描述。

这种分层的出发点，是让接口围绕 GEMM 算法本身的结构，而不是某一代 GPU，这样换架构时上层代码不必跟着改[[11]](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cutlass_3x_design.html)。做定制时最忌讳为了加一个融合激活或量化，就从 Atom 层重新拼整套 kernel——主循环和调度早已由 CUTLASS 调优过，手写往往既费工又跑不过现成组合。正路是先找最接近的现成组合用 CUTLASS Profiler 跑通基线，再只替换需要定制的那一层（大多数情况就是改 epilogue）。

![CUTLASS 3.x 的 GEMM 分四层，定制通常只改其中一层](assets/07-dsl/fig-06.svg)

### CuTe DSL：同一套概念，用 Python 写

CUTLASS 4.x 起有了 Python 的 kernel 编写栈，在 Python 语法下保留对显存、线程和数据层次的显式控制[[7]](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/overview.html)。其中的 CuTe DSL 提供和 CuTe C++ 一致的概念：布局、张量、拷贝原子、MMA 原子和分块操作[[7]](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/overview.html)。它是面向动态编译的 Python DSL[[14]](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/cute_dsl_general/dsl_introduction.html)，用 `@jit` 写主机侧的 JIT 函数，用 `@kernel` 写 GPU kernel；同一个函数重复调用时会复用缓存的中间表示[[14]](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/cute_dsl_general/dsl_introduction.html)。

对比 Triton，差别在控制粒度。Triton 里线程和共享内存是看不见的；CuTe DSL 里它们仍然显式存在，只是不用再写 C++ 模板和等漫长的 nvcc 编译。选哪个，看你需要控制到哪一层：要改 warp 分工、改 TMA 和 Tensor Core 指令的组织方式，用 CuTe DSL 或 C++；只需要换一种融合或块调度，Triton 往往够用。

## 第 6 章 · Hopper：TMA、warpgroup 和 warp 特化

前两章讲的是写法。本章看 Hopper 这一代硬件加了什么，为什么 CUTLASS 和 FlashAttention-3 这类 kernel 要按“生产者、消费者”重新组织，以及这对三层写法分别意味着什么。

### TMA：搬张量块的专用引擎

Hopper 在 Ampere 的异步拷贝基础上，加了一个专用的异步拷贝引擎 Tensor Memory Accelerator（TMA）[[3]](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html)。它能在全局内存和共享内存之间双向传输一维到五维的张量，也能在同一个 cluster 内不同 SM 的共享内存之间传输[[3]](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html)。和逐线程发 load 相比，一个线程发起一次 TMA 就能搬一整块，其余线程可以去做别的事。

同一代还加了 thread block cluster：一个线程块可以读写、原子操作同一 cluster 内其他线程块的共享内存，这叫分布式共享内存[[3]](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html)。共享内存本身也变大了，H100 每个 SM 最多 228 KiB，比 A100 的 164 KiB 多 39%[[3]](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html)。

### warpgroup：Tensor Core 指令的新粒度

Hopper 的 Tensor Core 指令（CUTLASS 文档里叫 GMMA）以 128 个线程、也就是 4 个 warp 为粒度执行，这 4 个 warp 合称一个 warpgroup[[15]](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/0t_mma_atom.html)。一条指令覆盖的矩阵块比 Ampere 的 `mma` 大，寄存器里的数据排布也更复杂，这正是 CuTe 用布局描述 MMA 原子的原因。指令本身的用法见 GPU-06（[GPU-06｜硬件｜Tensor Core 与低精度：从 mma 到 FP8 和 FP4](./06-tensor-core.md)）第 3 章，本章只看它对写法的影响。

![warp 特化：生产者 warpgroup 只搬，消费者 warpgroup 只算](assets/07-dsl/fig-07.svg)

### warp 特化：一部分 warp 只搬，一部分只算

有了 TMA 和 warpgroup，CUTLASS 从 Hopper 开始把线程块分成两组：生产者 warpgroup 和消费者 warpgroup[[8]](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html)。生产者用 TMA 把数据从全局内存搬进共享内存的缓冲区[[8]](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html)；消费者等缓冲区就绪后发 Tensor Core 指令，用完再把缓冲区还给生产者。搬运和计算由不同的 warp 负责，两者在时间上交叠。FlashAttention-3 用的是同样的思路：利用 Tensor Core 和 TMA 的异步性，通过 warp 特化让计算和数据搬运重叠[[9]](https://arxiv.org/abs/2407.08608)。

三层写法对此的处理不同。CUTLASS 和 CuTe DSL 里，warp 特化是你显式选用的 kernel 调度，生产者、消费者和中间的屏障都摆在明面上。Triton 里你看不到这些，是否用 TMA、怎么排流水由编译器决定；Triton 的持久化矩阵乘教程单独演示了 TMA 版本的写法[[16]](https://triton-lang.org/main/getting-started/tutorials/09-persistent-matmul.html)。

换到 H100 时别指望把 Ampere 时代写好的 kernel 直接跑上去就能吃满新硬件：TMA、warpgroup 指令和 warp 特化都需要显式选用对应的 `sm_90` CUTLASS 调度或新版 Triton，并用 Nsight Compute 核对实际执行的指令是不是已经从 `HMMA` 切到了 `HGMMA`、搬运是否真正和计算交叠。

## 第 7 章 · 融合的回报：FlashAttention 三代的利用率

前几章都以矩阵乘为例。抽象层真正值钱的地方，是把几个算子融成一个 kernel，而厂商库不提供这种组合。注意力是最典型的例子。本章用 FlashAttention 三代论文的公开数字，看融合和硬件特性各贡献了多少；注意力内核本身的细节留给 GPU-08（[GPU-08｜硬件｜注意力内核](./08-attention.md)）。

### 第一代：先把 HBM 往返省掉

标准注意力要先算出完整的分数矩阵，写回 HBM，再读出来做 softmax，再读出来乘 V。FlashAttention 的出发点是让注意力算法“IO 感知”：它是精确的注意力算法，用分块减少 HBM 和片上 SRAM 之间的读写次数[[17]](https://arxiv.org/abs/2205.14135)。中间的分数矩阵不再完整写回 HBM，只在片上分块处理。这一步省掉的是最昂贵的 $`W_{\text{mem}}`$。

### 第二代：分工改好，A100 上到 50% 到 73%

省掉往返之后，FlashAttention 仍远不如矩阵乘快，只达到理论峰值的 25% 到 40%[[18]](https://arxiv.org/abs/2307.08691)。作者把原因归到线程块之间、warp 之间的工作划分不好，导致占用率低或者多余的共享内存读写[[18]](https://arxiv.org/abs/2307.08691)。FlashAttention-2 调整了划分，在 A100 上达到理论峰值的 50% 到 73%；用于端到端训练 GPT 类模型时，每张 A100 最高 225 TFLOPs/s[[18]](https://arxiv.org/abs/2307.08691)。这一步没有新硬件，改的是第 2、3 章那类“块怎么分、谁做什么”。

![FlashAttention 三代：同一个算子，利用率从 40% 以下到 75%](assets/07-dsl/fig-08.svg)

### 第三代：在 H100 上用好异步

如果直接拿着 FlashAttention-2 在 A100 上的利用率去估 H100，会落空得很厉害：FlashAttention-2 拿到 H100 上利用率只有 35%[[9]](https://arxiv.org/abs/2407.08608)，因为它没用上 Hopper 的异步引擎。FlashAttention-3 引入了第 6 章的那一套：借助 Tensor Core 和 TMA 的异步性，用 warp 特化让计算和数据搬运重叠，再把分块矩阵乘和 softmax 交错执行；FP16 最高 740 TFLOPs/s，利用率 75%，FP8 接近 1.2 PFLOPs/s[[9]](https://arxiv.org/abs/2407.08608)。拿第 1 章的稠密峰值核对：$`740 / 989.5 \approx 74.8\%`$，和论文的 75% 严丝合缝。

三代合起来看，评估和优化一个融合 kernel 的顺序很清晰：先确认没有中间张量不必要地写回 HBM（融合省访存），再修块和 warp 的工作划分（同一代硬件吃满计算单元），最后针对新架构把搬运和计算做异步交叠。前两件事在 Triton 里就能写得很好；第三步里对 TMA 和 warp 特化的细致编排，FlashAttention-3 是落在 CUTLASS 和 CuTe 这一层实现的。

## 第 8 章 · Blackwell：tcgen05 和更低的精度

Hopper 的写法刚稳定，Blackwell 又换了一套 Tensor Core 指令。本章只讲 CUTLASS 文档里已经写明的变化，以及它对三层写法的影响；`tcgen05` 和 Tensor Memory 的指令细节、低精度格式本身见 GPU-06（[GPU-06｜硬件｜Tensor Core 与低精度：从 mma 到 FP8 和 FP4](./06-tensor-core.md)）第 4、5 章。

### tcgen05.mma：新指令和新数据类型

Blackwell SM100 引入了 `tcgen05.mma` 指令[[10]](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/blackwell_functionality.html)。它支持原有的 `tf32`、`half`、`bfloat16`、`int8` 等类型，也支持新的 4 位、6 位和 8 位浮点类型，可以带缩放因子，也可以不带[[10]](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/blackwell_functionality.html)。CUTLASS 文档给出的对比是，这些指令比 Hopper 的 WGMMA 快 2 到 4 倍[[10]](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/blackwell_functionality.html)：`f16`、`bf16`、`tf32`、`int8`、`fp8` 这些类型是 2 倍，带块缩放的 FP4 是 4 倍。

块缩放的意思是：沿矩阵乘的 $`K`$ 维，每 16 或 32 个元素共用一个缩放因子[[10]](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/blackwell_functionality.html)。缩放因子本身也是要读的数据，它的布局、搬运和 A、B 矩阵一起进入 kernel 的设计。

![Blackwell 的 tcgen05.mma：比 Hopper WGMMA 快 2 到 4 倍](assets/07-dsl/fig-09.svg)

### 对三层写法的影响

CUTLASS 文档提醒，Blackwell SM100 的 kernel 在 warp 特化的结构上和 Hopper 差别很大，但区分生产者和消费者的思路仍然适用[[8]](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html)。也就是说，第 6 章的概念留着，具体的调度要换一套。CUTLASS 为 SM100 提供了按 1 个 SM 或 2 个 SM 协作的 kernel 调度。

Triton 这边，持久化矩阵乘教程里已经包含一个 Blackwell 上两个 CTA 协作的 TMA 变体[[16]](https://triton-lang.org/main/getting-started/tutorials/09-persistent-matmul.html)。为 `sm_90` 编译的旧二进制拿到 Blackwell 上虽然能跑，但吞吐只停在 Hopper 水平，不会自动变成 `tcgen05`；迁移时必须按目标架构重新编译或升级 Triton 重新 autotune，并用 Nsight Compute 核对实际执行的指令与块缩放因子的读取是否成为新瓶颈。

## 第 9 章 · 调试、校验和选层

抽象层越高，出错时离现场越远。本章讲三件事：Triton 出错怎么查，CUTLASS 的 kernel 怎么同时校验和测速，以及一个算子最后该停在哪一层。

### Triton：先在 CPU 上跑解释器，再上真卡查竞争

Triton 有一个解释器模式：把环境变量 `TRITON_INTERPRET` 设为 1，所有 Triton kernel 跳过编译，由解释器用 NumPy 模拟执行[[19]](https://triton-lang.org/main/programming-guide/chapter-3/debugging.html)。这样可以在 kernel 里直接 `print` 中间结果，或者挂 `pdb` 单步调试。它有两处限制：不支持 `bfloat16` 运算，要先转成 `float32`；也不支持先 load 一个指针再用它去 load 的间接访问[[19]](https://triton-lang.org/main/programming-guide/chapter-3/debugging.html)。

Triton 还有四个调试操作：`static_print`、`static_assert` 在编译期用，`device_print`、`device_assert` 在运行期用；其中 `device_assert` 只有在 `TRITON_DEBUG` 设为 1 时才执行[[19]](https://triton-lang.org/main/programming-guide/chapter-3/debugging.html)。

切记不要在解释器里调通就认为 kernel 没问题：解释器是按顺序逐个执行程序实例的，碰不到真卡并行时的共享内存或全局内存竞争，而且调试时换成 `float32` 会掩盖 `bfloat16`/`fp8` 的精度差异。正确顺序是解释器调通逻辑后，在 GPU 上挂 `compute-sanitizer` 查竞争与越界，并用目标精度和 PyTorch 基线逐元素对拍[[19]](https://triton-lang.org/main/programming-guide/chapter-3/debugging.html)：

```bash
# 1. CPU 解释器单步验证逻辑（跳过编译，可用 pdb/print）
TRITON_INTERPRET=1 python3 my_kernel_test.py

# 2. GPU 上启用运行期断言，并挂 compute-sanitizer 查越界与数据竞争
TRITON_DEBUG=1 compute-sanitizer --tool memcheck python3 my_kernel_test.py
compute-sanitizer --tool racecheck python3 my_kernel_test.py

# 3. CUTLASS Profiler 先校验（误差阈值设为 0.05 或 0）再测速
cutlass_profiler --operation=Gemm --m=4096 --n=4096 --k=4096 \
  --A=bf16:row --B=bf16:column --C=bf16:row --verification-enabled=true
```

### CUTLASS：Profiler 先校验再测速

CUTLASS Profiler 默认先做常规校验，再做性能测试[[20]](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/profiler.html)。校验时浮点误差阈值默认是 0.05，设成 0 要求逐元素相等[[20]](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/profiler.html)。要注意它的默认编译范围：为了控制编译时间，每种数据类型、数学指令和布局只实例化一种块大小（通常是 128×128）和一种 cluster 大小（通常是 2×1×1）[[20]](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/profiler.html)。拿 Profiler 的默认结果下结论说“CUTLASS 只能跑到多少”，比的其实只是一种块形状。

### 该停在哪一层

综合本篇各章的权衡，为一个算子选抽象层可以按自顶向下的顺序决策：

- **厂商库直接满足**：用 cuBLAS 或 cuDNN，不必自己写。
- **需要融合或改块调度，对 warp 分工没有要求**：用 Triton。块级写法加离线 autotune，通常就能逼近库的水平（第 2、3 章）。
- **需要控制 warp 特化、TMA 和 Tensor Core 指令的组织，或吃最新架构特性**：用 CUTLASS 或 CuTe DSL（第 4 到 6 章、第 8 章）。
- **上面都表达不了**：最后才退回手写 CUDA C++。

## 第 10 章 · 上线前核对清单、代码练习与自测

把前九章的尺子、块调度、共享内存预算、布局与选层规则收束成一张上线前核对清单，再通过配套 CPU 模拟器亲手验证关键结论。

### 核对清单

| 检查项 | 怎样查 | 通过的标志 |
|---|---|---|
| 尺子用对了 | 规格表看是否含稀疏；同卡同形状跑 `torch.matmul` 或 cuBLAS（第 1 章） | 天花板用的是稠密口径或同卡库的实测 |
| 结果正确 | 和 `torch` 结果比对；Triton 先用解释器，再用 `compute-sanitizer`；CUTLASS 用 Profiler 校验（第 9 章） | 目标精度下误差在阈值内，sanitizer 无报错 |
| 配置离线定好 | 看 autotune 的 `key` 和候选集合（第 2 章） | 常见形状已调好并固定，线上不现场重测 |
| 候选配置放得下 | 粗算每组配置的共享内存，对照目标卡上限（第 3 章） | 候选集合已按目标卡过滤 |
| 块顺序照顾 L2 | 默认顺序和分组顺序各测一次（第 3 章） | 选了更快的那种，`GROUP_SIZE_M` 按卡调过 |
| 共享内存没有冲突 | Nsight Compute 看 bank 冲突；CuTe 布局加 swizzle（第 4 章） | 冲突计数接近 0 |
| 用上了目标架构的硬件 | Nsight Compute 看执行的指令和搬运方式（第 6、8 章） | Hopper 上有 TMA 和 warpgroup 指令，Blackwell 上有 `tcgen05` |
| 停在合适的层 | 按第 9 章的顺序复核 | 能用库的没自己写，能用 Triton 的没下到 CUDA |

### 代码练习

进入 [`../07-dsl/`](../07-dsl/)，以下练习只需 Python 3.9+ 标准库即可直接运行：

1. **复现 Triton 官方教程的 90 → 54 块分组**：运行 `python3 sim_dsl.py block-order --m 1152 --n 1152 --k 1152 --group-size-m 3 --block-size-m 128 --block-size-n 128 --block-size-k 128`，再把 `--group-size-m` 改成 1 和 9 对比窗口内的唯一 A/B 加载块数，体会为何 $`\text{GROUP\_SIZE\_M}`$ 过小或过大都会让 L2 复用回落。
2. **跨卡型扫描真实共享内存预算与持久化网格**：依次运行 `python3 sim_autotune.py autotune-sweep --gpu h100-sxm`、`--gpu a100-sxm`、`--gpu rtx-4090`，观察 54 个候选配置在 227 / 163 / 99 KiB 上限下如何被筛成 46 / 36 / 16 个；再运行 `python3 sim_autotune.py persistent-grid --gpu h100-sxm --m 4096 --n 4096 --k 4096 --block-m 64 --block-n 64`，验证持久化网格如何把 4096 个输出瓦片压到 132 个常驻块。
3. **验证 CuTe 布局 `coalesce` 与 `Swizzle` 位级冲突消除**：运行 `python3 sim_dsl.py layout-algebra --shape "256:128,128:1" --coalesce` 观察行主序连续合并，再依次用 `--swizzle-bits 0`、`3`、`5` 运行 `python3 sim_dsl.py swizzle --dtype f32`，观察 32-bank 列访问冲突如何按 $`32 \to 4 \to 1`$ 逐级归零。
4. **运行完整单元测试**：执行 `python3 test_dsl.py`，确认 8 个单元测试全部通过（涵盖 90→54 块分组、行列 coalesce、Swizzle 冲突路数与各卡共享内存上限单调性）。如果有 NVIDIA GPU，可进一步阅读 [`gpu_triton_mm.py`](../07-dsl/gpu_triton_mm.py) 与 [`gpu_cute_add.py`](../07-dsl/gpu_cute_add.py)。

### 自测题

**1. 规格页上 H100 SXM 的 BF16 是 1,979 TFLOPS，写稠密矩阵乘该拿多少当天花板？**

答：约 989.5 TFLOPS。规格页的星号注明那是含稀疏的数[[12]](https://www.nvidia.com/en-us/data-center/h100/)，稠密按一半算；更实际的尺子是同卡同形状的 cuBLAS。

**2. Triton 和 CUDA 的编程模型差在哪？**

答：CUDA 是标量程序、分块线程，Triton 是分块程序、标量线程[[1]](https://triton-lang.org/main/programming-guide/chapter-1/introduction.html)。Triton 里一个程序实例处理一整块，线程分工、共享内存和指令选择交给编译器。

**3. 为什么改程序实例的处理顺序就能变快？**

答：同时在跑的程序实例若读相同的行块和列块，就能在 L2 里复用。教程的 9×9 例子里，前 9 个输出块按行优先要读 90 块，分组顺序只读 54 块；A100 上从 220 到 245 TFLOPS[[2]](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html)。

**4. CuTe 的布局是什么，`logical_divide` 用来做什么？**

答：布局是 Shape 和 Stride 组成的元组，把坐标映射到索引[[4]](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/01_layout.html)。`logical_divide` 把布局 A 按 B 拆成两个 mode，第一个是 B 指到的元素，第二个是其余的；按线程划分数据的工具都建立在它上面[[5]](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/02_layout_algebra.html)。

**5. Hopper 上 CUTLASS 为什么把线程块分成生产者和消费者？**

答：生产者 warpgroup 用 TMA 把数据搬进共享内存，消费者 warpgroup 用 Tensor Core 计算[[8]](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html)，两者交叠，搬运藏到了计算后面。FlashAttention-3 用同样的 warp 特化，在 H100 上 FP16 到 740 TFLOPs/s[[9]](https://arxiv.org/abs/2407.08608)。

**6. Triton kernel 在解释器里结果正确，GPU 上偶尔出错，下一步做什么？**

答：解释器按顺序逐个执行程序实例[[19]](https://triton-lang.org/main/programming-guide/chapter-3/debugging.html)，碰不到并行时的竞争。下一步在 GPU 上用 `compute-sanitizer` 查竞争和越界[[19]](https://triton-lang.org/main/programming-guide/chapter-3/debugging.html)，并用目标精度和 `torch` 结果比对。

### 下一步

本篇比较的是同一个算子用哪一层写。第 7 章已经看到，抽象层的最大回报来自融合，而最重要的融合算子是注意力。GPU-08（[GPU-08｜硬件｜注意力内核](./08-attention.md)）专门讲注意力内核：在线 softmax 怎么分块和重缩放，FlashAttention 从第一代到 Blackwell 上的第四代各改了什么，以及推理 decode 侧的 Flash-Decoding。

## 参考文献

按正文首次引用顺序编号，资料截至 2026 年 11 月中。

[1] Triton documentation. Introduction [triton-lang.org/main/programming-guide/chapter-1/introduction.html](https://triton-lang.org/main/programming-guide/chapter-1/introduction.html)

[2] Triton documentation. Tutorial: Matrix Multiplication [triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html)

[3] NVIDIA. Hopper Tuning Guide [docs.nvidia.com/cuda/hopper-tuning-guide/index.html](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html)

[4] NVIDIA. CUTLASS Documentation: CuTe Layouts [docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/01_layout.html](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/01_layout.html)

[5] NVIDIA. CUTLASS Documentation: CuTe Layout Algebra [docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/02_layout_algebra.html](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/02_layout_algebra.html)

[6] NVIDIA. CUTLASS Documentation: CUTLASS 3.0 GEMM API [docs.nvidia.com/cutlass/latest/media/docs/cpp/gemm_api_3x.html](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/gemm_api_3x.html)

[7] NVIDIA. CUTLASS Documentation: CUTLASS Python Overview [docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/overview.html](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/overview.html)

[8] NVIDIA. CUTLASS Documentation: Efficient GEMM in CUDA [docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html)

[9] Shah et al. FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision. arXiv:2407.08608 [arxiv.org/abs/2407.08608](https://arxiv.org/abs/2407.08608)

[10] NVIDIA. CUTLASS Documentation: Blackwell SM100 GEMMs [docs.nvidia.com/cutlass/latest/media/docs/cpp/blackwell_functionality.html](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/blackwell_functionality.html)

[11] NVIDIA. CUTLASS 3.0 Design [docs.nvidia.com/cutlass/latest/media/docs/cpp/cutlass_3x_design.html](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cutlass_3x_design.html)

[12] NVIDIA. H100 Tensor Core GPU [www.nvidia.com/en-us/data-center/h100/](https://www.nvidia.com/en-us/data-center/h100/)

[13] NVIDIA. CUTLASS source: include/cute/swizzle.hpp [raw.githubusercontent.com/NVIDIA/cutlass/main/include/cute/swizzle.hpp](https://raw.githubusercontent.com/NVIDIA/cutlass/main/include/cute/swizzle.hpp)

[14] NVIDIA. CUTLASS Documentation: CuTe DSL Introduction [docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/cute_dsl_general/dsl_introduction.html](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/cute_dsl_general/dsl_introduction.html)

[15] NVIDIA. CUTLASS Documentation: CuTe MMA Atoms [docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/0t_mma_atom.html](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/0t_mma_atom.html)

[16] Triton documentation. Tutorial: Persistent Matmul [triton-lang.org/main/getting-started/tutorials/09-persistent-matmul.html](https://triton-lang.org/main/getting-started/tutorials/09-persistent-matmul.html)

[17] Dao et al. FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness. arXiv:2205.14135 [arxiv.org/abs/2205.14135](https://arxiv.org/abs/2205.14135)

[18] Dao. FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning. arXiv:2307.08691 [arxiv.org/abs/2307.08691](https://arxiv.org/abs/2307.08691)

[19] Triton documentation. Debugging Triton [triton-lang.org/main/programming-guide/chapter-3/debugging.html](https://triton-lang.org/main/programming-guide/chapter-3/debugging.html)

[20] NVIDIA. CUTLASS Documentation: CUTLASS Profiler [docs.nvidia.com/cutlass/latest/media/docs/cpp/profiler.html](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/profiler.html)

---

[在 Colab 里跑本章 CPU 练习](https://colab.research.google.com/github/zyaochen/zero-to-gpu/blob/main/colab/07-dsl.ipynb) · 上一章：[GPU-06｜硬件｜Tensor Core 与低精度：从 mma 到 FP8 和 FP4](./06-tensor-core.md) · [目录](./README.md) · 下一章：[GPU-08｜硬件｜注意力内核](./08-attention.md)
