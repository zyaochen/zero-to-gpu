# GPU-05｜硬件｜GEMM 逐步优化：从朴素循环到 warp 分块

> 🎯 **这篇文档解决什么问题**：GEMM（矩阵乘法）是密集计算的原型，写一遍 GEMM 就是走一遍完整的 GPU 优化。本篇用 FP32、不用 Tensor Core 的写法，从朴素三重循环出发，把乘加单元的等待分成「搬得太多」和「等得太久」两类，分别用分块复用和流水重叠消掉，最后对照 cuBLAS 验收。读完能解释任何密集矩阵算子的乘加单元在等什么、该怎么改。
>
> **使用方式**：第 1 章定天花板（H100 FP32 67 TFLOPS、拐点 20 FLOP/B），第 2、3 章消「搬得太多」，第 4 到 7 章消「等得太久」与资源约束，第 8、9 章讲实测验收与自动调参，第 10 章对照 cuBLAS 找最后几个百分点的差距，第 11 章是核对清单、代码练习和自测题。
>
> **代码**：配套目录 [`../05-gemm/`](../05-gemm/) 包含 [`sim_gemm.py`](../05-gemm/sim_gemm.py)（朴素与块分块实际 HBM 访存、线程分块共享内存读次数、FP32/BF16 Roofline 瓶颈分析）、[`sim_occupancy.py`](../05-gemm/sim_occupancy.py)（H100 多块驻留占用率 64 warp/SM 与 64K 寄存器模型、参数扫描、228 KiB 共享内存与缓冲级数权衡）和 [`test_gemm.py`](../05-gemm/test_gemm.py)（10 个单元测试，纯 Python 标准库可直接在 CPU 运行），以及 [`sgemm_naive.cu`](../05-gemm/sgemm_naive.cu) 与 [`benchmark.sh`](../05-gemm/benchmark.sh)（需要真实 GPU 和 Nsight Compute）。

**主线位置**：GPU-04（[GPU-04｜硬件｜访存与归约：合并访存、共享内存与 warp 归约](./04-memory.md)）把单次搬运做到不浪费（合并访存、bank 冲突、归约）。本篇处理乘加单元等数据的等待：分块让同一个数被反复使用，流水让搬运和计算重叠。读完后 FP32 CUDA Core 路径上的等待基本消完，由 GPU-06（[GPU-06｜硬件｜Tensor Core 与低精度：从 mma 到 FP8 和 FP4](./06-tensor-core.md)）换到 Tensor Core 路径。

## 导读 · 先给结论

- **天花板先用对精度**。H100 SXM 的 FP32 峰值 67 TFLOPS，拐点 $`67 / 3.35 = 20\;\text{FLOP/B}`$；989 TFLOPS 是 BF16 Tensor Core 的数[[1]](https://www.nvidia.com/en-us/data-center/h100/)。$`4096^3`$ 的计算下限 2.05 ms，访存下限 201.3 MB。
- **朴素实现强度仅 0.25 FLOP/B**。每次乘加都去显存取两个数，A、B 共读约 549.8 GB；Boehm 在 A6000 上的朴素 SGEMM 只有 cuBLAS 的 1.3%[[2]](https://siboehm.com/articles/22/CUDA-MMM)。
- **块分块把显存读量降两个数量级**。A、B 读量为 $`4\,MNK\,(1/B_N + 1/B_M)`$；$`128 \times 128`$ 子块将总访存压到约 4.36 GB、强度 31.51 FLOP/B，越过 FP32 拐点。201.3 MB 是每元素只读一次的理论下限，分块到不了。
- **线程分块把共享内存读再降一级**。$`8 \times 8`$ 线程分块让每次乘加的共享内存读从 2 次降到 0.25 次；Boehm 实测从 12.8% 跃升到 68.7%（相对 cuBLAS）[[2]](https://siboehm.com/articles/22/CUDA-MMM)。
- **双缓冲让搬运和计算重叠**。GEMM 寄存器多、占用率低，要在线程内做软件流水[[3]](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html)；Ampere 起的 LDGSTS 把显存数据直接拷进共享内存，Hopper 的 TMA 负责多维整块搬运[[4]](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html)。
- **低占用率不是病**。H100 每 SM 64 个 warp、64K 个寄存器[[5]](https://docs.nvidia.com/cuda/hopper-tuning-guide/)；每线程约 120～128 个寄存器时占用率 25%，GEMM 靠高 ILP 和双缓冲流水照样跑满。
- **验收看实测、对 cuBLAS**。每个估算量配一个 `ncu` 实测量；Boehm 的手写阶梯停在 cuBLAS 的 93.7%，剩下的差在 bank 冲突、双缓冲和按形状挑 kernel[[2]](https://siboehm.com/articles/22/CUDA-MMM)。

![分块消掉重复搬运，流水藏住剩下的等待](assets/05-gemm/fig-01.svg)

**与系列其他文档的分工**：GPU-02（[GPU-02｜硬件｜性能账本：Roofline、算术强度与三类瓶颈](./02-ledger.md)）给出 Roofline 和时间账的口径；GPU-03（[GPU-03｜硬件｜CUDA 编程模型：线程层级、stream 与编译链](./03-cuda.md)）讲波次和尾效应；GPU-04（[GPU-04｜硬件｜访存与归约：合并访存、共享内存与 warp 归约](./04-memory.md)）讲合并访存、共享内存 bank 和 L2 驻留控制。本篇假设单次搬运已经合并，重点是搬运次数和搬运时机。GPU-06（[GPU-06｜硬件｜Tensor Core 与低精度：从 mma 到 FP8 和 FP4](./06-tensor-core.md)）把乘加单元换成 Tensor Core，复用本篇的分块和流水思路。

## 第 1 章 · GEMM 的瓶颈在等什么

GEMM 是 $`C = A \times B`$（$`A \in \mathbb{R}^{M \times K}`$，$`B \in \mathbb{R}^{K \times N}`$，$`C \in \mathbb{R}^{M \times N}`$），总浮点运算量 $`2MNK`$。本篇用 FP32、不用 Tensor Core 的写法把分块与流水的道理讲透，Tensor Core 版本留给 GPU-06。

### 先定天花板：用对精度的峰值

H100 SXM 规格页同时列出多种峰值：FP32 CUDA Core 是 **67 TFLOPS**，BF16 Tensor Core 稠密是 **989 TFLOPS**（规格页标的 1,979 带星号为稀疏口径），HBM3 带宽 **3.35 TB/s**[[1]](https://www.nvidia.com/en-us/data-center/h100/)。本篇的 kernel 跑在 CUDA Core 上做 FP32 乘加，能用的天花板是 67 TFLOPS、拐点 **20.0 FLOP/B**；误拿 Tensor Core 峰值给 FP32 kernel 算利用率，会把「离峰值多远」夸大近 15 倍。

以 $`4096 \times 4096 \times 4096`$ FP32 GEMM 为例：计算量 $`2 \times 4096^3 = 137.4\;\text{GFLOP}`$，计算下限 $`137.4 / 67000 \approx 2.05\;\text{ms}`$；最小访存量（A、B 各读一遍、C 写一遍）$`3 \times 4096^2 \times 4\;\text{B} = 201.3\;\text{MB}`$，按 3.35 TB/s 仅需 0.060 ms，理论极限算术强度高达 682.67 FLOP/B。两者之比明确画出了目标线：只要把实际显存流量控制在理论下限的 30 倍以内（约 6 GB，搬运约 1.8 ms），GEMM 就能跨过 20.0 FLOP/B 拐点进入算力受限区。

### 朴素实现与 Boehm 的优化阶梯

朴素写法给每个输出 $`C[i][j]`$ 开一个线程，沿 $`K`$ 维循环每次读 $`A[i][k]`$ 和 $`B[k][j]`$ 各 4 字节做 1 次乘加（2 FLOP）。如果每次读都落到 HBM，算术强度仅 $`2 / 8 = 0.25\;\text{FLOP/B}`$，总访存高达 549.8 GB（计入 C 写回为 549,822.9 MB），按 3.35 TB/s 需要 164.13 ms，是计算下限的 80 倍。更糟的是，如果把 `threadIdx.x` 错配到行维度 $`i`$ 而不是列维度 $`j`$，同一个 warp 内的 32 个线程在读 $`B[k][j]`$ 与写 $`C[i][j]`$ 时还会触发非合并访存，每个请求多搬数倍无效 sector（GPU-04 第 2 章）。即便合并读写并借助 L1、L2 挡掉一部分重复访问，朴素写法离硬件峰值依然相差两个数量级——Boehm 在 A6000 上把 FP32 SGEMM 一步步推近 cuBLAS 时，朴素起点的吞吐只有 309.0 GFLOPs/s，仅占 cuBLAS 的 1.3%，修正全局合并后也只升到 8.5%[[2]](https://siboehm.com/articles/22/CUDA-MMM)。

在时间账 $`T = T_{\text{compute}} + W_{\text{mem}} + W_{\text{host}} + W_{\text{comm}} + W_{\text{idle}}`$ 里，朴素 GEMM 的 $`T_{\text{compute}}`$ 只有 2 ms 量级，其余几乎全记在 $`W_{\text{mem}}`$ 上，且可一分为二：**搬得太多**（同一个元素被从显存反复读，靠分块复用消除）与**等得太久**（每次乘加前干等搬运，靠双缓冲流水和 ILP 隐藏）。Boehm 的优化阶梯正好逐级消解这两类等待[[2]](https://siboehm.com/articles/22/CUDA-MMM)：

| kernel | GFLOPs/s | 相对 cuBLAS | 主要消除的等待 |
|---|---|---|---|
| 1 朴素 | 309.0 | 1.3% | — |
| 2 全局内存合并 | 1,986.5 | 8.5% | 每次搬运的浪费（GPU-04） |
| 3 共享内存缓存 | 2,980.3 | 12.8% | 重复读显存（第 2 章） |
| 4 一维线程分块 | 8,474.7 | 36.5% | 重复读共享内存（第 3 章） |
| 5 二维线程分块 | 15,971.7 | 68.7% | 同上，复用更高 |
| 6 向量化访存 | 18,237.3 | 78.4% | 访存指令数（第 7 章） |
| 10 warp 分块 | 21,779.3 | 93.7% | 寄存器与共享内存的组织 |

![最大的两跳来自复用：从 12.8% 到 68.7%](assets/05-gemm/fig-02.svg)

阶梯里幅度最大的两跳发生在第 3 步到第 5 步：数据搬上片后被复用多少次，直接决定了 kernel 能贴近峰值多远。

## 第 2 章 · 朴素与分块：访存复用的底层

### 朴素 GEMM 与块分块公式

朴素三重循环中，每个输出 $`C[i][j]`$ 都把 $`A`$ 的第 $`i`$ 行和 $`B`$ 的第 $`j`$ 列完整读一遍（$`A`$ 每元素读 $`N`$ 遍、$`B`$ 每元素读 $`M`$ 遍），总流量是理论下限 201.3 MB 的约 2700 倍[[2]](https://siboehm.com/articles/22/CUDA-MMM)：

```cuda
for (int i = 0; i < M; ++i)
  for (int j = 0; j < N; ++j)
    for (int k = 0; k < K; ++k)
      C[i][j] += A[i][k] * B[k][j];
```

**块分块**（block tiling）让每个线程块负责输出 $`C`$ 的一个 $`B_M \times B_N`$ 子块，沿 $`K`$ 维每次推进 $`B_K`$，先把 $`A[B_M \times B_K]`$ 和 $`B[B_K \times B_N]`$ 协作搬进共享内存，块内所有线程在共享内存上复用这一段数据：

```cuda
// 每个线程块负责 C 的一个 BM × BN 子块
for (int bk = 0; bk < K / BK; ++bk) {
  load A[BM × BK] -> smemA;     // 128 × 8 个 FP32 = 4 KiB
  load B[BK × BN] -> smemB;     // 8 × 128 个 FP32 = 4 KiB
  __syncthreads();
  // 在 smemA、smemB 上完成 BM × BN × BK 次乘加
  __syncthreads();
}
```

输出矩阵被切成 $`(M/B_M) \times (N/B_N)`$ 个块：$`A`$ 的每一行片被同行 $`N/B_N`$ 个块各读一次，$`B`$ 的每一列片被同列 $`M/B_M`$ 个块各读一次，加上写回 $`C`$ 的 $`4MN`$ 字节，FP32 实际 HBM 流量与算术强度为：

$$
B_{\text{HBM}} = 4\,MNK\!\left(\frac{1}{B_N} + \frac{1}{B_M}\right) + 4\,MN, \qquad I_{\text{block}} \approx \frac{2MNK}{4MNK(1/B_N + 1/B_M)} = \frac{B_M B_N}{2(B_M + B_N)}
$$

运行 [`../05-gemm/sim_gemm.py`](../05-gemm/sim_gemm.py) 的 `blocked` 和 `intensity` 子命令，直接核对 4096 方阵在 H100 FP32 路径下各分块尺寸的实际流量与 Roofline 瓶颈切换：

```bash
python3 ../05-gemm/sim_gemm.py blocked --m 4096 --n 4096 --k 4096 --bm 128 --bn 128 --bk 8
python3 ../05-gemm/sim_gemm.py intensity --m 4096 --n 4096 --k 4096 --gpu h100-sxm
```

```text
分块 GEMM                   M×N×K      BM×BN×BK       实际访存 MB     强度 FLOP/B
----------------------------------------------------------------------------
分块参数             4096x4096x4096     128x128x8        4362.1         31.51

分块描述：网格 32×32 blocks，沿 K 走 512 段 (BK=8)；A 读 32 遍 (2147.5 MB)，B 读 32 遍 (2147.5 MB)，C 写 67.1 MB
Block 布局：32 × 32 = 1024 blocks
相对朴素削减：126.0x（朴素 549822.9 MB → 分块 4362.1 MB）
相对理论下限：21.7x（下限 201.3 MB，L2 缓存可进一步压低）

算术强度分析 | GPU: H100 SXM | 路径: FP32 CUDA Core
  峰值: 67.0 TFLOPS，HBM 带宽: 3.35 TB/s，拐点: 20.0 FLOP/B，计算下限: 2.05 ms
------------------------------------------------------------------------------------------
分块配置                          HBM 访存 MB      搬运耗时 ms         算术强度         瓶颈
------------------------------------------------------------------------------------------
朴素（无分块）                        549822.9       164.13         0.25         带宽
块分块 32×32                       17247.0         5.15         7.97         带宽
块分块 64×64                        8657.0         2.58        15.88         带宽
块分块 128×128                      4362.1         1.30        31.51         算力
块分块 256×128                      3288.3         0.98        41.80         算力
理论下限（每元素一次）                       201.3        0.060       682.67         下限
```

![子块边长翻倍，强度翻倍：128×128 才越过 FP32 拐点](assets/05-gemm/fig-03.svg)

$`128 \times 128`$ 子块将 HBM 访存从 549.8 GB 压到 4.36 GB（削减 126 倍），搬运耗时降到 1.30 ms、低于 2.05 ms 计算下限，强度 31.51 FLOP/B 正式越过 20.0 FLOP/B 拐点。

### 为什么到不了 201.3 MB 与共享内存预算

201.3 MB 要求 $`A`$、$`B`$ 的每个元素只从显存读一次，但 4096 方阵的 $`A`$、$`B`$ 各占 67 MB，远超 H100 每 SM 228 KiB 共享内存与全卡 50 MB L2。真实 kernel 的显存流量落在分块公式值（4.36 GB）与理论下限（201.3 MB）之间，因为并发运行的线程块共享部分行片与列片，L2 会挡掉大量重复读——例如 Boehm 在 A6000 上实测 4092² 的 cuBLAS kernel，全程从全局内存读取约 500 MB（理论最少 278 MB）[[2]](https://siboehm.com/articles/22/CUDA-MMM)。

单缓冲时一段 $`A`$、$`B`$ 片仅占 $`(B_M + B_N) \cdot B_K \cdot 4\;\text{B}`$（$`128 \times 128 \times 8`$ 为 8 KiB）。H100 每 SM 共享内存上限 228 KiB，单块默认静态上限 48 KiB，超过需改用动态共享内存并经 `cudaFuncSetAttribute` 显式申请至最高 227 KiB[[5]](https://docs.nvidia.com/cuda/hopper-tuning-guide/)[[6]](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html)。

块分块只解决了 HBM 这一层。如果块内每个线程仍只负责一个输出元素，每做一次乘加就要从共享内存读两个数，共享内存读指令与带宽立刻成为新瓶颈——Boehm 的共享内存缓存版（kernel 3）也仅做到 cuBLAS 的 12.8%[[2]](https://siboehm.com/articles/22/CUDA-MMM)。

## 第 3 章 · 线程分块：数据复用倍增

**线程分块**（thread tiling）把复用再往片上推一级，推到寄存器里：每个线程负责 $`C`$ 子块里的 $`T_M \times T_N`$ 个输出。沿 $`K`$ 每推进 1 步，线程从共享内存取 $`A`$ 的 $`T_M`$ 个数和 $`B`$ 的 $`T_N`$ 个数放进寄存器，在寄存器里做完 $`T_M \times T_N`$ 次外积乘加：

```cuda
float acc[TM][TN] = {0};
for (int k = 0; k < BK; ++k) {
  float a[TM], b[TN];
  for (int m = 0; m < TM; ++m)
    a[m] = smemA[(ty * TM + m) * BK + k];
  for (int n = 0; n < TN; ++n)
    b[n] = smemB[k * BN + tx * TN + n];
  for (int m = 0; m < TM; ++m)
    for (int n = 0; n < TN; ++n)
      acc[m][n] += a[m] * b[n];  // TM × TN 次乘加仅消耗 TM + TN 次共享内存读
}
```

每次乘加对应的共享内存读次数降至：

$$
R_{\text{SMEM/FMA}} = \frac{T_M + T_N}{T_M \cdot T_N} = \frac{1}{T_M} + \frac{1}{T_N}
$$

运行 [`../05-gemm/sim_gemm.py`](../05-gemm/sim_gemm.py) 的 `thread-tile` 子命令直接对照各尺寸的共享内存复用和累加器寄存器需求：

```bash
python3 ../05-gemm/sim_gemm.py thread-tile --m 4096 --n 4096 --k 4096
```

```text
   TM×TN     每步SMEM读      每步乘加       每次乘加读SMEM     SMEM强度 FLOP/B       累加寄存器
------------------------------------------------------------------------------
     1×1           2         1           2.000              0.25           1
     2×2           4         4           1.000              0.50           4
     4×4           8        16           0.500              1.00          16
     8×1           9         8           1.125              0.44           8
     8×4          12        32           0.375              1.33          32
     8×8          16        64           0.250              2.00          64
    16×8          24       128           0.188              2.67         128

说明：每乘加读共享内存次数 = (TM + TN) / (TM × TN)，8×8 相对 1×1 降为 1/8（2.000 → 0.250）
约束：每线程寄存器硬上限 255 个 32-bit 寄存器，超限将溢出到 local memory
```

$`8 \times 8`$ 线程分块把每次乘加的共享内存读从 2.000 次压到 0.250 次（降为 1/8），且与 $`128 \times 128`$ 块分块配合正好需要 $`(128/8) \times (128/8) = 256`$ 个线程。Boehm 的实测趋势完全一致：一维线程分块升至 cuBLAS 的 36.5%，二维 $`8 \times 8`$ 线程分块跃升至 68.7%[[2]](https://siboehm.com/articles/22/CUDA-MMM)。

![8×8 线程分块：每次乘加只读 0.25 次共享内存](assets/05-gemm/fig-04.svg)

代价落在寄存器上：$`8 \times 8`$ 光累加器就占 64 个 FP32 寄存器，加上 `a[8]`、`b[8]` 两组操作数 16 个及地址/循环变量，每线程轻松消耗上百个寄存器，而单线程硬件硬上限是 255 个 32 位寄存器[[5]](https://docs.nvidia.com/cuda/hopper-tuning-guide/)。一旦超限，编译器会把变量溢出到片外 local memory，刚省下的访存又全加了回来。编译时务必加 `--ptxas-options=-v` 核对每线程寄存器数与 0 字节溢出，并在 `ncu` 中确认共享内存读指令数和停顿同步下降[[2]](https://siboehm.com/articles/22/CUDA-MMM)。

## 第 4 章 · 双缓冲 Pipeline：把搬运藏到计算后面

### 为什么 GEMM 必须靠线程内软件流水

前两章消掉了「搬得太多」，剩下的问题是「等得太久」：每个 $`K`$ 段都要先从显存把下一片 $`A`$、$`B`$ 搬进共享内存才能算。常规算子靠驻留大量 warp（高占用率）来隐藏访存延迟，但正如 CUTLASS 文档所指出的，分块 GEMM 单线程累加器就要吃掉寄存器预算的一半以上，占用率天生偏低，靠 SM 切换 warp 藏延迟的余量很小[[3]](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html)。

因此 CUTLASS 在块级共享内存与寄存器 fragment 两个层级上做**线程内软件流水（双缓冲）**：开两份共享内存缓冲轮换，计算第 $`k`$ 段的同时发起第 $`k+1`$ 段的异步搬运[[3]](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html)：

```cuda
load(A, B, k = 0) -> smem[0];
wait;
__syncthreads();

for (int k = 0; k < K / BK; ++k) {
  int cur = k % 2;
  if (k + 1 < K / BK) {
    async_load(A, B, k + 1) -> smem[1 - cur];  // 预取下一段
  }
  compute(smem[cur]);                          // 同时计算当前段
  wait_for(smem[1 - cur]);
  __syncthreads();
}
```

单缓冲每段耗时约等于「搬运 + 计算」且需两次 `__syncthreads()`（一次等搬完、一次防覆盖）；双缓冲把读写拆到两份缓冲上，每段只需一次栅栏，且只要当前段计算时长不短于下一段搬运，搬运耗时就被完全盖住。老架构的软件预取要先读进暂存寄存器再写共享内存，进一步挤占 GEMM 紧张的寄存器；Ampere（CC 8.0+）的 **LDGSTS**（`cuda::memcpy_async`）绕开寄存器直达共享内存，16 字节模式走 L1 bypass 不污染缓存；Hopper（CC 9.0+）的 **TMA** 进一步接管多维地址计算[[4]](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html)。延迟更长或每段计算更短时，可把流水级数 `num_stages` 扩至 3 级以上，代价是共享内存按级数线性增长。

![双缓冲轮换两份共享内存：把下一段搬运藏到当前计算后面](assets/05-gemm/fig-05.svg)

### 共享内存与缓冲级数的账

运行 [`../05-gemm/sim_occupancy.py`](../05-gemm/sim_occupancy.py) 的 `shared-memory` 子命令，直接核对 H100 上各分块在单/两/三级缓冲下的共享内存消耗及 opt-in 门槛[[5]](https://docs.nvidia.com/cuda/hopper-tuning-guide/)[[6]](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html)：

```bash
python3 ../05-gemm/sim_occupancy.py shared-memory
```

```text
共享内存与缓冲级数权衡 | H100: 228 KiB/SM，静态默认 48 KiB，动态 opt-in 最大 227 KiB
--------------------------------------------------------------------------------------------------
分块 BM×BN×BK            单缓冲 KiB     两级 KiB     三级 KiB      两级默认48K    两级opt-in
--------------------------------------------------------------------------------------------------
64×64×8                    4.0        8.0       12.0            ✓           ✓
128×128×8                  8.0       16.0       24.0            ✓           ✓
256×128×8                 12.0       24.0       36.0            ✓           ✓
128×128×16                16.0       32.0       48.0            ✓           ✓
128×256×16                24.0       48.0       72.0            ✓           ✓
128×256×32                48.0       96.0      144.0     需 opt-in           ✓
```

Boehm 做到 cuBLAS 的 93.7% 时尚未实现双缓冲，并在文末将其列为剩余核心优化项[[2]](https://siboehm.com/articles/22/CUDA-MMM)。实测中若 `ncu` 的 Warp State Statistics 显示 Long Scoreboard（等全局内存）和 Barrier 停顿占比高，即说明搬运未被盖住，应加双缓冲或加深流水级数，改完后再同步核对共享内存翻倍是否压低了占用率。

## 第 5 章 · 占用率与寄存器权衡

### H100 多块驻留占用率模型

H100 每 SM 上限为 64 个 warp（2048 线程）、32 个块、64K 个 32 位寄存器（每线程最多 255 个）以及 228 KiB 共享内存[[5]](https://docs.nvidia.com/cuda/hopper-tuning-guide/)。驻留块数取四项约束的最小值。运行 [`../05-gemm/sim_occupancy.py`](../05-gemm/sim_occupancy.py) 的 `analyze` 子命令（每块 256 线程、含每 warp 寄存器粒度对齐），观察随着 $`T_M \times T_N`$ 扩大，占用率如何逐级下降：

```bash
python3 ../05-gemm/sim_occupancy.py analyze
```

```text
GEMM 占用率分析 | GPU: H100 SXM (SM=132, 寄存器/SM=64K, 最大 warp/SM=64)
------------------------------------------------------------------------------------------------------------
TM×TN     Block    估算Regs    对齐Regs    块/SM    活跃Warp      占用率  评估
------------------------------------------------------------------------------------------------------------
1×1         256        29        32       8        64   100.0%  高占用率，TLP 充足
2×2         256        36        40       6        48    75.0%  高占用率，TLP 充足
4×4         256        56        56       4        32    50.0%  中等占用率，ILP + TLP 均衡
4×8         256        80        80       3        24    37.5%  低占用率，GEMM 常态（靠 ILP + 双缓冲）
8×4         256        80        80       3        24    37.5%  低占用率，GEMM 常态（靠 ILP + 双缓冲）
8×8         256       120       120       2        16    25.0%  低占用率，GEMM 常态（靠 ILP + 双缓冲）
8×16        256       200       200       1         8    12.5%  极低占用率，需高 ILP 与多级流水
16×16       256       344       256       1         8    12.5%  寄存器溢出到 local mem（应缩小分块）
```

实际寄存器用量以 `nvcc --ptxas-options=-v` 输出为准，运行时可调用 `cudaOccupancyMaxActiveBlocksPerMultiprocessor` 直接查询每 SM 驻留块数[[7]](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__OCCUPANCY.html)。

![寄存器翻倍，占用率减半](assets/05-gemm/fig-06.svg)

### 为什么低占用率也能跑满，以及何时出问题

并行度来自线程级并行（TLP）和指令级并行（ILP）两条路。Volkov 在 GTC 2010 的经典报告中给出两组量化证据：在 G80 上，即使无 ILP，25% 占用率也已接近峰值，每线程具备 3 条独立运算时 8% 占用率就够；CUBLAS 2.0 相对 1.1 版将每块线程从 512 降到 64、占用率从 67% 腰斩至 33%，吞吐反而从 128 升到 204 Gflop/s（1.6 倍）[[8]](https://www.nvidia.com/content/gtc-2010/pdfs/2238_gtc2010.pdf)。$`8 \times 8`$ 线程分块的内层循环每步发出 64 条写往不同累加器的独立乘加，提供了极高的 ILP，配合双缓冲软件流水，25% 占用率足以喂饱乘加单元[[3]](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html)。

因此不要把 GEMM 的低占用率当成性能缺陷去「修复」，更不要为了凑高占用率而用 `-maxrregcount` 硬压寄存器——那会把累加器溢出到 local memory，反而大幅拖慢 kernel[[9]](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html)。低占用率只有在三种情形下才真出问题：

1. **ILP 不够**：线程分块过小（如 $`1 \times 1`$），既缺独立指令又缺可切换 warp，延迟直接暴露；
2. **流水没做**：每 SM 只驻留 1～2 块却未做双缓冲，所有 warp 在同一栅栏前集体干等搬运；
3. **寄存器溢出**：强压寄存器或分块过大（如 $`16 \times 16`$）导致溢出至片外。

在块和线程之间再加一层 **warp 分块**（warp tiling）能把性能再推一截。仅做二维线程分块时，一个 warp 里的 32 个线程在输出子块上的排布形状往往细长，导致同一个 warp 每次外积不得不读入较多共享内存列与行、加剧 bank 竞争，也削弱了 warp 级寄存器广播复用。引入 warp 分块后，先把 $`B_M \times B_N`$ 划分成若干规整的 $`W_M \times W_N`$ 子块交给单个 warp，再把 warp 内 32 个线程组织成二维子网格（如 $`4 \times 8`$ 或 $`8 \times 4`$），每个线程在 warp 子块内按固定步长循环计算多个微型外积。这样既让同一 warp 的共享内存加载自然对齐到 128 位 `LDS.128` 广播，又使线程块大小与 warp 数量更容易独立调节。Boehm 靠 warp 分块将相对 cuBLAS 的吞吐从自动调参后的 84.8% 推到了 93.7%[[2]](https://siboehm.com/articles/22/CUDA-MMM)。

不同线程块大小（128、256、512）下的无溢出配置可以用 `sim_occupancy.py sweep` 一键扫描：

```bash
python3 ../05-gemm/sim_occupancy.py sweep
```

```text
参数空间扫描（block_size ∈ {128, 256, 512}，筛选无寄存器溢出的合法配置）
--------------------------------------------------------------------------------------------------
TM×TN     Block      累加器    估算Regs    块/SM    活跃Warp      占用率      无溢出
--------------------------------------------------------------------------------------------------
1×1         128        1        29      16        64   100.0%        ✓
2×2         128        4        36      12        48    75.0%        ✓
4×4         128       16        56       9        36    56.2%        ✓
8×8         128       64       120       4        16    25.0%        ✓
1×1         256        1        29       8        64   100.0%        ✓
2×2         256        4        36       6        48    75.0%        ✓
4×4         256       16        56       4        32    50.0%        ✓
8×8         256       64       120       2        16    25.0%        ✓
1×1         512        1        29       4        64   100.0%        ✓
2×2         512        4        36       3        48    75.0%        ✓
4×4         512       16        56       2        32    50.0%        ✓
8×8         512       64       120       1        16    25.0%        ✓

推荐配置：
  均衡型（占用率 >= 50%）：Block=128，TM×TN=4×4，占用率=56.2%
  高 ILP 型（GEMM 常用）：Block=128，TM×TN=8×8，占用率=25.0%（需配双缓冲流水）
```

观察 $`8 \times 8`$ 三行：每块 128、256、512 线程时，单 SM 驻留块数分别为 4、2、1，活跃 warp 数同为 16（25.0% 占用率），但块越小、每块同步范围越小，且在矩阵尺寸偏小时更容易避免尾波浪费。评估一组资源配置看三项硬指标：编译零溢出、`ncu` Occupancy 理论与实测吻合、kernel 实际耗时缩短[[10]](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)。

## 第 6 章 · 共享内存分块与 K 维分割

![BK 与流水级数推高共享内存：128×256×16 双缓冲顶到 48 KB](assets/05-gemm/fig-07.svg)

### $`B_K`$ 不改变显存读量，改变的是每段节奏

第 2 章公式 $`4\,MNK\,(1/B_N + 1/B_M)`$ 中不含 $`B_K`$——沿 $`K`$ 维每步走多宽，总显存读量不变。$`B_K`$ 权衡的是三件事：

- **共享内存占用**：每级占 $`(B_M + B_N) \cdot B_K \cdot 4\;\text{B}`$，$`B_K`$ 翻倍占用同步翻倍；
- **同步次数**：一个块共走 $`K / B_K`$ 段，每段至少一次 `__syncthreads()`（$`K = 4096`$ 时，$`B_K = 8`$ 走 512 段，$`B_K = 16`$ 只需 256 段）；
- **每段计算密度**：每线程每段做 $`T_M T_N B_K`$ 次乘加，$`B_K`$ 越大越容易盖住下一段搬运延迟。

Boehm 在二维线程分块版里先取 $`B_K = 8`$，随后在自动调参阶段纳入搜索空间按卡型重选[[2]](https://siboehm.com/articles/22/CUDA-MMM)。

### 小 $`M, N`$、长 $`K`$：split-K 与 L2 swizzle

输出子块总数为 $`(M / B_M) \times (N / B_N)`$。当 $`M = N = 512, K = 16384`$、子块 $`128 \times 128`$ 时，整张网格只有 16 个块，H100 的 132 个 SM 里超过八成完全闲置（$`W_{\text{idle}}`$）。CUTLASS 的 **parallel reduction split-K** 把内积沿 $`K`$ 维切成多段交给多组线程块并行算部分和，再用第二个规约 kernel 汇总[[3]](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html)：

| $`M = N = 512, K = 16384`$，$`128 \times 128`$ 子块 | 线程块数 | 每块 $`K`$ 段数（$`B_K = 8`$） | 额外开销 |
|---|---|---|---|
| 不切 $`K`$ | 16 | 2048 | 无 |
| 切成 4 段 | 64 | 512 | 4 份 1 MiB 部分和读写 + 规约 kernel |
| 切成 8 段 | 128 | 256 | 8 份部分和共 8 MiB + 规约 kernel |

是否切 $`K`$ 要算两边的总账：多出的并行度省下的 $`W_{\text{idle}}`$ 必须大于部分和读写加第二次 launch 的总成本；$`4096^2`$ 已有 1024 个子块，无需 split-K。

在块发射顺序上，CUTLASS 定义了 **threadblock swizzle**，把相邻发射的块映射到紧凑二维区域，让并发运行的块共享 L2 里的同一批 $`A`$ 行片和 $`B`$ 列片[[3]](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html)。但收益视 L2 压力而定——Boehm 在 A6000 上试过同样的交错，因该卡 L2 命中率原本已有约 80%、未见提速，最终删掉了这段代码[[2]](https://siboehm.com/articles/22/CUDA-MMM)。是否引入 swizzle，先用 `ncu` 看 L2 命中率和 `dram__bytes_read.sum` 再决定。

## 第 7 章 · 向量化与 L2 缓存

### GEMM 里的三处 128 位向量化

用 `float4` 配 `reinterpret_cast`（要求指针 16 字节对齐、结构大小为 2 的幂字节，维度非 4 倍数时补齐或走标量尾部）可生成 128 位宽指令 `LDG.E.128`、`STG.E.128`、`LDS.128`，将访存指令发射压力压到四分之一[[11]](https://developer.nvidia.com/blog/cuda-pro-tip-increase-performance-with-vectorized-memory-access/)。Boehm 的 kernel 6 在三处同时向量化[[2]](https://siboehm.com/articles/22/CUDA-MMM)：

1. **共享内存读**：内层循环每步要读 $`A`$ 的 $`T_M`$ 个数和 $`B`$ 的 $`T_N`$ 个数。$`B`$ 按行存时天然连续可用 `LDS.128`，而 $`A`$ 按行存时沿 $`T_M`$ 方向相隔 $`B_K`$ 只能发 32 位 `LDS`。把 $`A`$ 在写入共享内存时顺手转置存放，读 $`A`$ 也变成连续地址触发 `LDS.128`，Boehm 实测单这一项即提升约 500 GFLOPs（+3%）。
2. **全局内存读**：每线程用 `float4` 一次从 HBM 读 4 个相邻元素进共享内存，与 Ampere 16 B LDGSTS 走 L1 bypass 的对齐方式一致。
3. **结果写回**：每线程累加器沿 $`T_N`$ 方向每 4 个拼成 `float4` 写回 $`C`$。

### 共享内存 bank 冲突与 L2 定位

转置写入 `smemA` 时同一 warp 按列写，相邻线程跨一整行，极易撞进同一个 bank 触发串行化[[12]](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)。如果简单在每行尾部只补 1 个 `float`（4 字节），虽能消掉 32 位写入的 bank 冲突，却会破坏 16 字节对齐、让后续的 128 位向量化 `LDS.128` 失效；因此要配合向量化，行尾 padding 必须按 4 个 `float`（16 字节）步进，或者改用零空间浪费的异或 swizzle 映射（把列下标与行下标做按位异或，读写两侧共用同一映射），让 128 位加载既满足对齐又落进不同 bank。Boehm 的 kernel 6 跑到 19 TFLOPs 后 profiler 仍报共享内存 bank 冲突，这正是 cuBLAS 规避掉而手写版尚未解决的差距之一[[2]](https://siboehm.com/articles/22/CUDA-MMM)。验证时同时核对 SASS 出现 `LDS.128` / `LDG.E.128` 以及 `ncu` 共享内存冲突数下降。

H100 的 50 MB L2[[5]](https://docs.nvidia.com/cuda/hopper-tuning-guide/) 装不下 4096 方阵的 $`A`$、$`B`$（各 67 MB），只能辅助同时在跑的线程块复用刚读过的行列片；流式大 GEMM 不适合开 L2 持久化窗口（会挤占其余片空间，详见 GPU-04 第 9 章）。但在 batch 极小、权重矩阵 $`B`$ 远小于 50 MB 且会被多批输入反复读取的场景下，L2 命中率本身就决定实际有效带宽，第 10 章的分组发射策略正是用来提升这一层复用。

## 第 8 章 · 从估算到实测：校准与验收流程

[`sim_gemm.py`](../05-gemm/sim_gemm.py) 和 [`sim_occupancy.py`](../05-gemm/sim_occupancy.py) 把纸面公式写成可复跑的计算器，但最终验收必须在真实 GPU 上用 Nsight Compute 把每个估算量与硬件计数器一一配对[[10]](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)[[13]](https://developer.nvidia.com/blog/unlock-gpu-performance-global-memory-access-in-cuda/)：

| 估算量（本篇章节） | $`4096^3`$、$`128 \times 128 \times 8`$ 估算 | `ncu` 对应实测项 |
|---|---|---|
| kernel 时间下限（第 1 章） | FP32 计算 2.05 ms | Duration；SpeedOfLight 的 SM 吞吐百分比 |
| 显存读量（第 2 章） | $`A + B`$ 约 4.30 GB（L2 可进一步压低） | `dram__bytes_read.sum` |
| 共享内存读次数（第 3 章） | 每次乘加 0.25 次 | Memory Workload Analysis 的共享内存指令数与冲突 |
| 占用率（第 5 章） | 25%（$`8 \times 8`$、256 线程、2 块/SM） | Occupancy 的理论值与实测 achieved occupancy |
| 流水是否盖住搬运（第 4 章） | 计算类停顿为主 | Warp State Statistics 的停顿分布 |

实测与估算对不上时，按四种典型错配直接把「慢」翻译成时间账里多出的那一项：

1. **`dram__bytes_read.sum` 远高于分块估算**：并发块落点分散 L2 挡不住，或全局加载未合并浪费 sector（先查 L2 命中率与 `sectors / requests`）。
2. **显存读量正常、SM 吞吐低、Long Scoreboard 停顿占主导**：搬运没被流水盖住，加双缓冲或加深级数（第 4 章）。
3. **Barrier 停顿占主导**：warp 进度不齐或 $`B_K`$ 太小、栅栏过密（第 6 章）。
4. **实测占用率远低于理论值**：子块不够铺满 SM 或尾波过长（第 6 章 split-K、GPU-03 第 4 章）。

工程验收以同卡同精度 **cuBLAS** 为参照（同时留意 GPU-02 第 3 章的 MAMF/MSMF 功耗墙，参照和自研 kernel 用相同预热和持续时长测）。一份可复现的验收报告至少记录五项：GPU 型号与频率状态、CUDA 与驱动版本、矩阵尺寸与数据类型、cuBLAS 参照耗时、自研 kernel 耗时及上表实测列。

## 第 9 章 · 自动调参与性能边界

一个分块 GEMM 至少有 $`B_M, B_N, B_K, T_M, T_N`$、流水级数和每块线程数七个联动参数，最优组合随 GPU 型号与矩阵尺寸剧烈变化，绝不能在一张卡上调好就写死给所有卡用。

工程做法是**先按静态规则限定合法空间，再在目标卡上逐组编译、预热、多次计时取中位数**。合法性约束有四类：

- **形状**：$`B_M, B_N`$ 被 $`T_M, T_N`$ 整除，每块线程数 $`(B_M / T_M) \times (B_N / T_N) \le 1024`$，搬运循环整除线程数；
- **向量化**：参与 `float4` 读写的维度是 4 的倍数；
- **共享内存**：级数 $`\times (B_M + B_N) \cdot B_K \cdot 4\;\text{B}`$ 不超单块上限（超 48 KiB 显式 opt-in）；
- **寄存器**：编译后每线程 $`\le 255`$ 且零溢出。

切忌把「占用率 $`\ge 50\%`$」设为过滤条件——那会把 GEMM 表现最好的 25% 占用率配置全踢出去。Boehm 按向量化整除规则筛出约 400 组合法配置自动搜索，把吞吐从 kernel 6 的 78.4% 推到了 84.8%（相对 cuBLAS）[[2]](https://siboehm.com/articles/22/CUDA-MMM)。

主流工具均将此流程内建：Triton 提供 `@triton.autotune` 按 `key`（如 `M, N, K`）在运行时自动重搜 `triton.Config`（官方 CUDA 矩阵乘教程第一组候选为 `BLOCK_SIZE_M=128, BLOCK_SIZE_N=256, BLOCK_SIZE_K=64, num_stages=3, num_warps=8`）[[14]](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html)；CUTLASS 将多组 tile 实例化并由 `cutlass_profiler` 实测挑优（默认每种类型只实例化一种 tile 以控编译时间，全量实例化需设环境变量）[[15]](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/profiler.html)。

![调参挑参数，改结构才能跨过天花板](assets/05-gemm/fig-08.svg)

调参有清晰边界：它只能在固定 kernel 结构内挑参数，跨不过结构上限——从 84.8% 到 93.7% 靠的是引入 warp 分块改结构[[2]](https://siboehm.com/articles/22/CUDA-MMM)，而从 FP32 CUDA Core 的 67 TFLOPS 跨越到 TF32 / BF16 Tensor Core（H100 稠密 495 / 989 TFLOPS[[1]](https://www.nvidia.com/en-us/data-center/h100/)）必须换执行路径（GPU-06）。

## 第 10 章 · 离 cuBLAS 差在哪

Boehm 的手写阶梯止步于 cuBLAS 的 93.7%[[2]](https://siboehm.com/articles/22/CUDA-MMM)，最后 6.3% 来自三处工程细节与一个对标口径坑：

### 10.1 双缓冲流水与异步搬运

单缓冲每轮「加载 → `__syncthreads()` → 计算」串行浪费了内存控制器与计算单元的硬件并行性[[16]](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html)。CUTLASS 在共享内存和寄存器两层均做双缓冲，Ampere 起配合 `cp.async` 异步拷贝管道（Triton 用 `num_stages` 控制流水深度）彻底把显存搬运藏到计算后面[[3]](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html)[[4]](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html)[[17]](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/pipelines.html)[[18]](https://docs.nvidia.com/cuda/ampere-tuning-guide/)。

### 10.2 L2 分组发射策略

默认按行主序发射线程块时，同批运行的块共享 $`A`$ 的行却把 $`B`$ 整张表各读一遍。Triton 教程示例的 $`9 \times 9`$ 输出块网格中，行主序算前 9 块需载入 90 个输入块，改按每 3 行一组后只需 54 个，在 A100 FP16 GEMM 上将吞吐从 220 TFLOPS 推到 245 TFLOPS（+11%）[[14]](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html)。收益随矩阵规模与 L2 容量比变化，小矩阵或 L2 本已高命中时（如 Boehm 的 A6000）未必有效[[2]](https://siboehm.com/articles/22/CUDA-MMM)。

### 10.3 按形状派发 kernel 与 TF32 口径陷阱

cuBLAS 内置了庞大的按形状派发表：Boehm 用 `nsys` 追踪 4096 以内的方阵就发现了 **16 种不同 SGEMM 内核**——128 走 `ampere_sgemm_32x32_sliced1x4_nn`，256 走 64×32 sliced 配 `splitKreduce_kernel`，1024 到 4096 走 `ampere_sgemm_128x64_nn`[[2]](https://siboehm.com/articles/22/CUDA-MMM)。因此和 cuBLAS 对标必须按同一组尺寸逐一比对，单点胜负不能外推。

对标前还要核实数学模式：cuBLAS 默认模式 `CUBLAS_DEFAULT_MATH` 走纯 FP32，但若框架或代码开启了 `CUBLAS_TF32_TENSOR_OP_MATH`，FP32 输入会被路由到 TF32 Tensor Core——可用环境变量 `NVIDIA_TF32_OVERRIDE=0` 强制关闭 TF32，并用 `nsys` 看实际调用的 kernel 名确认执行路径[[19]](https://docs.nvidia.com/cuda/cublas/index.html)。

### 10.4 每一步优化在 `ncu` 里的验收指标

每做一步优化都要在 Nsight Compute 里看到对应计数器的真实移动[[10]](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)[[20]](https://developer.nvidia.com/nsight-compute-history)：

| 优化步骤 | 应观察的指标 | 期望的变化 |
|---|---|---|
| 合并读 | 全局加载 `sectors / requests` | 从远大于 4 降到接近 4 |
| 共享内存分块 | `dram__bytes_read.sum` | 数量级下降（$`4096^3`$、$`128 \times 128`$ 估算从 549.8 GB 降到约 4.36 GB） |
| 线程分块 | 共享内存加载指令数；MIO Throttle 停顿 | 指令数降到几分之一；停顿显著下降 |
| 向量化 | SASS 中 `LDS.128` 与 `LDG.E.128` 数量 | 128 位宽指令出现；32 位加载减少 |
| 双缓冲与流水线 | 资源与长计分板停顿时间 | 相对下降，计算占比提升 |
| 形状与参数调优 | tile 数量；末波 SM 占用 | tile 数贴近 SM 数整数倍；末波占用 $`\ge 50\%`$ |

实战按三级 `ncu` 工作流推进：第一级看高层吞吐与耗时（SpeedOfLight），第二级定位停顿原因（Warp State Statistics），第三级才深入 SASS 查 `LDS`/`LDG`/`FFMA` 指令比例。

## 第 11 章 · 📌 上线前核对清单、代码练习与自测

### 📌 上线前核对清单

- **天花板用对精度**：确认 kernel 走 CUDA Core 还是 Tensor Core，按对应峰值算下限（第 1 章）。
- **显存读量对得上**：按 $`4\,MNK(1/B_N + 1/B_M) + 4MN`$ 估算并用 `ncu` 的 `dram__bytes_read.sum` 核对（第 2、8 章）。
- **全局读合并**：`ncu` 里全局加载 `sectors / requests` 接近 4（GPU-04）。
- **共享内存同步无竞态**：用 `compute-sanitizer --tool racecheck` 检查，单缓冲每段两次 `__syncthreads()`，双缓冲至少一次。
- **寄存器零溢出**：`--ptxas-options=-v` 确认每线程寄存器 $`\le 255`$ 且溢出字节为 0（第 3、5 章）。
- **向量化生效且无 bank 冲突**：SASS 出现 `LDS.128` / `LDG.E.128`，16 字节对齐且有标量尾部；转置写入无 bank 冲突（第 7 章）。
- **流水盖住搬运、SM 铺满**：Warp State Statistics 里 Long Scoreboard 和 Barrier 不占主导；小 $`M, N`$ 长 $`K`$ 时评估 split-K（第 4、6 章）。
- **目标卡自动调参与同口径对标**：按目标 GPU 和尺寸区间搜索参数；对照 cuBLAS 前设 `NVIDIA_TF32_OVERRIDE=0` 确认同为纯 FP32（第 9、10 章）。

### 代码练习

在 [`../05-gemm/`](../05-gemm/) 目录下运行全部 10 项单元测试与核心模拟器（纯 Python，无需 GPU）：

```bash
cd ../05-gemm
python3 test_gemm.py
python3 sim_gemm.py naive --m 4096 --n 4096 --k 4096
python3 sim_gemm.py blocked --m 4096 --n 4096 --k 4096 --bm 128 --bn 128 --bk 8
python3 sim_gemm.py thread-tile --m 4096 --n 4096 --k 4096
python3 sim_gemm.py intensity --m 4096 --n 4096 --k 4096 --gpu h100-sxm
python3 sim_occupancy.py analyze
python3 sim_occupancy.py sweep
python3 sim_occupancy.py shared-memory
```

推荐动手做三项对比：

1. 运行 `test_gemm.py`，确认 10/10 全部通过（验证访存公式、FP32 vs BF16 拐点、SMEM 复用、H100 多块占用率与寄存器溢出）。
2. 把 `sim_gemm.py blocked` 的 `--bm`/`--bn` 从 `64` 调到 `128` 再到 `256`，观察实际 HBM 流量如何成比例减半、算术强度如何跨过 20.0 FLOP/B。
3. 有 GPU 机器时，运行 `./benchmark.sh` 编译并对比 `sgemm_naive.cu` 与 `ncu` 实测计数器。

### 自测题

以下 6 道题的答案都在本篇正文里。独立答出 4 题以上，再进入 GPU-06。

1. **天花板**。$`4096 \times 4096 \times 4096`$ 的 FP32 GEMM 在 H100 SXM 上不用 Tensor Core，计算下限是多少？A、B、C 各读写一次的访存下限是多少，搬完要多久？[[1]](https://www.nvidia.com/en-us/data-center/h100/)
2. **分块的显存读量**。同一尺寸用 $`128 \times 128`$ 的子块，实际 HBM 访存量大约是多少？对应的强度是多少，越过 FP32 拐点了吗？
3. **线程分块**。$`T_M \times T_N`$ 从 $`1 \times 1`$ 换成 $`8 \times 8`$，每次乘加对应的共享内存读次数从几次降到几次？代价是什么？[[2]](https://siboehm.com/articles/22/CUDA-MMM)
4. **占用率**。H100 上每块 256 线程、每线程 120～128 个寄存器，只看寄存器，每个 SM 能驻留几个块、占用率多少？为什么 GEMM 在这个占用率下仍可能跑满？[[5]](https://docs.nvidia.com/cuda/hopper-tuning-guide/)
5. **双缓冲**。$`128 \times 256 \times 16`$ 的分块用两级流水要多少共享内存？用三级呢？超过多少要显式申请？
6. **小 $`M, N`$、长 $`K`$**。$`M = N = 512, K = 16384`$、$`128 \times 128`$ 子块时一共几个线程块？在 132 个 SM 上会出现什么问题，CUTLASS 的对策是什么，代价是什么？[[3]](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html)

**参考答案要点**：① $`137.4\;\text{GFLOP} / 67\;\text{TFLOPS} \approx 2.05\;\text{ms}`$；$`201.3\;\text{MB} / 3.35\;\text{TB/s} \approx 0.060\;\text{ms}`$。② 约 4.36 GB（A、B 约 4.30 GB + C 0.067 GB），强度 31.51 FLOP/B，越过拐点 20.0。③ 从 2 次降到 0.25 次；每线程寄存器上百个，占用率下降。④ 2 个块、16 个 warp、25%；$`8 \times 8`$ 的 64 次独立乘加提供高 ILP，双缓冲在线程内藏搬运。⑤ 两级 48 KiB，三级 72 KiB；超过 48 KiB 需动态共享内存并显式申请。⑥ 16 个块，大部分 SM 空闲（$`W_{\text{idle}}`$）；split-K 把 $`K`$ 切给多组线程块再规约，代价是部分和读写与额外一次规约 kernel。

### 瓶颈转移到哪里

把本篇的手段用齐后，FP32 CUDA Core 路径上的等待基本消完：Boehm 的手写阶梯达到 cuBLAS 的 93.7%[[2]](https://siboehm.com/articles/22/CUDA-MMM)。再往上必须换执行路径——下一篇 [GPU-06｜硬件｜Tensor Core 与低精度：从 mma 到 FP8 和 FP4](./06-tensor-core.md) 讲矩阵单元快了一个数量级之后如何用异步搬运与低精度把喂数墙推开；[GPU-07｜硬件｜Triton、CUTLASS 与 CuTe DSL](./07-dsl.md) 讲如何把分块、流水和调参交给编译器与模板库；[GPU-08｜硬件｜注意力内核](./08-attention.md) 讲把 GEMM 与 softmax 融进片上的注意力内核。

## 参考文献

按正文首次引用顺序编号，资料截至 2026 年 11 月中。

[1] NVIDIA. H100 Tensor Core GPU 产品规格 (2023) [www.nvidia.com/en-us/data-center/h100/](https://www.nvidia.com/en-us/data-center/h100/)

[2] Boehm. How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance: a Worklog (2022) [siboehm.com/articles/22/CUDA-MMM](https://siboehm.com/articles/22/CUDA-MMM)

[3] NVIDIA. CUTLASS 文档：Efficient GEMM in CUDA (2026) [docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html)

[4] NVIDIA. CUDA Programming Guide, Asynchronous Data Copies (2026) [docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html)

[5] NVIDIA. Hopper Tuning Guide (2026) [docs.nvidia.com/cuda/hopper-tuning-guide/](https://docs.nvidia.com/cuda/hopper-tuning-guide/)

[6] NVIDIA. CUDA Programming Guide, Compute Capabilities (2026) [docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html)

[7] NVIDIA. CUDA Runtime API, Occupancy (2026) [docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__OCCUPANCY.html](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__OCCUPANCY.html)

[8] Volkov. Better Performance at Lower Occupancy. GTC (2010) [www.nvidia.com/content/gtc-2010/pdfs/2238_gtc2010.pdf](https://www.nvidia.com/content/gtc-2010/pdfs/2238_gtc2010.pdf)

[9] NVIDIA. NVCC Compiler Driver 文档 (2026) [docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html)

[10] NVIDIA. Nsight Compute Profiling Guide (2026) [docs.nvidia.com/nsight-compute/ProfilingGuide/index.html](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)

[11] Luitjens, Devaramani. CUDA Pro Tip: Increase Performance with Vectorized Memory Access. NVIDIA Technical Blog (2025) [developer.nvidia.com/blog/cuda-pro-tip-increase-performance-with-vectorized-memory-access/](https://developer.nvidia.com/blog/cuda-pro-tip-increase-performance-with-vectorized-memory-access/)

[12] NVIDIA. CUDA C++ Best Practices Guide (2026) [docs.nvidia.com/cuda/cuda-c-best-practices-guide/](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)

[13] Devaramani, Bentz, Scudiero. Unlock GPU Performance: Global Memory Access in CUDA. NVIDIA Technical Blog (2025) [developer.nvidia.com/blog/unlock-gpu-performance-global-memory-access-in-cuda/](https://developer.nvidia.com/blog/unlock-gpu-performance-global-memory-access-in-cuda/)

[14] Tillet et al. Triton 教程：Matrix Multiplication (2026) [triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html)

[15] NVIDIA. CUTLASS 文档：Profiler (2026) [docs.nvidia.com/cutlass/latest/media/docs/cpp/profiler.html](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/profiler.html)

[16] NVIDIA. CUDA Programming Guide, Writing CUDA Kernels (2026) [docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html)

[17] NVIDIA. CUDA Programming Guide, Pipelines (2026) [docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/pipelines.html](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/pipelines.html)

[18] NVIDIA. NVIDIA Ampere GPU Architecture Tuning Guide (2026) [docs.nvidia.com/cuda/ampere-tuning-guide/](https://docs.nvidia.com/cuda/ampere-tuning-guide/)

[19] NVIDIA. cuBLAS 文档 (2026) [docs.nvidia.com/cuda/cublas/index.html](https://docs.nvidia.com/cuda/cublas/index.html)

[20] NVIDIA. Nsight Compute 版本历史，2026.3.1 (2026) [developer.nvidia.com/nsight-compute-history](https://developer.nvidia.com/nsight-compute-history)

---

[在 Colab 里跑本章 CPU 练习](https://colab.research.google.com/github/zyaochen/zero-to-gpu/blob/main/colab/05-gemm.ipynb) · 上一章：[GPU-04｜硬件｜访存与归约：合并访存、共享内存与 warp 归约](./04-memory.md) · [目录](./README.md) · 下一章：[GPU-06｜硬件｜Tensor Core 与低精度：从 mma 到 FP8 和 FP4](./06-tensor-core.md)
