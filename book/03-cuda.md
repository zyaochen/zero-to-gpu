# GPU-03｜硬件｜CUDA 编程模型：线程层级、stream 与编译链

> 🎯 **这篇文档解决什么问题**：会写 PyTorch 的人很多，能说清一次 kernel launch 从主机到 GPU 经过了什么的人不多。本篇回答五个核心问题：主机与设备如何互相等待；隐式同步点挡住了哪些工作；线程层级从代码怎样映射到硬件调度；拷贝与计算怎样才能真正重叠；launch 开销何时值得用 CUDA Graph 优化。
>
> **使用方式**：第 1 章讲起点，拆清主机侧等待的三个来源；第 2 到 5 章讲结构（线程层级、并行度阶梯、波次尾效应与编译链），建立从源码到二进制的完整认识；第 6 到 8 章是重点，讲 stream、event、拷贝与计算重叠以及 CUDA Graph；第 9、10 章讲排错与 PyTorch 侧的对应行为；第 11 章是核对清单、动手练习和自测题。
>
> **代码**：配套目录 [`../03-cuda/`](../03-cuda/) 包含 [`sim_launch.py`](../03-cuda/sim_launch.py)（grid 波次与配置校验、2D 下标映射、pinned/pageable 与 PCIe 理论带宽对照、C1060/C2050/Hyper-Q 流重叠离散事件模拟、Gray V100 CUDA Graph 发射开销模型）和 [`test_launch.py`](../03-cuda/test_launch.py)（8 个单元测试），纯 Python 标准库，CPU 可直接运行。

**主线位置**：GPU-00（[GPU-00｜索引｜从 0 开始 GPU 优化：路线、章节与练习](./README.md)）建立了时间账 $`T = T_{\text{compute}} + W_{\text{mem}} + W_{\text{host}} + W_{\text{comm}} + W_{\text{idle}}`$，GPU-02（[GPU-02｜硬件｜性能账本：Roofline、算术强度与三类瓶颈](./02-ledger.md)）给出了 Roofline 这把尺子。本篇处理的是 $`W_{\text{host}}`$ 这一项（主机端同步等待、kernel 发射延迟、PCIe 数据搬运挡住计算）。消掉或隐藏主机侧等待后，瓶颈转向 kernel 内部 SM 等显存数据的时间（$`W_{\text{mem}}`$），交给 GPU-04（[GPU-04｜硬件｜访存与归约：合并访存、共享内存与 warp 归约](./04-memory.md)）。

## 导读 · 先给结论

- **主机只负责提交，GPU 负责执行**。kernel launch 和异步拷贝立即返回，任务还在 stream 里排队，真正执行的时刻由 GPU 决定（第 1 章）。[[1]](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html)[[2]](https://docs.nvidia.com/cuda/cuda-runtime-api/api-sync-behavior.html)
- **线程层级是一份可扩展的并行约定**。块之间没有先后顺序保证，也不能互相等待，所以同一份代码在 40 个 SM 和 132 个 SM 的卡上都能跑，SM 多的卡同时跑的块多（第 2 章）。[[3]](https://dl.acm.org/doi/10.1145/1365490.1365500)[[4]](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html)
- **并行度决定数量级**。T4 上 100 万元素的向量加法，单线程 91.8 ms，一个 256 线程的块 2.05 ms，铺满全卡 47.5 µs，共快 1932 倍，带宽到了标称的八成以上（第 3 章）。[[5]](https://developer.nvidia.com/blog/even-easier-introduction-cuda/)
- **一波容量是 SM 数乘每 SM 驻留块数**。H100 上 3907 个块排成 4 波，最后一波 70.0% 的块位有活，4 波共 4224 个块位，空出 317 个，约 7.5%（第 4 章）。
- **重叠有三个前提**。设备支持并发拷贝和执行、kernel 和拷贝在不同的非默认 stream、主机内存是 pinned 的；拷贝引擎的数量还决定了哪种发射顺序更快（第 7 章）。[[6]](https://developer.nvidia.com/blog/how-overlap-data-transfers-cuda-cc/)
- **pinned 内存更快，但要复用**。Harris 在 PCIe Gen2 的老笔记本上测得 pinned 5.77 GB/s、可分页 2.31 GB/s，约 2.5 倍；256 MiB 分别约 46.52 ms 和 116.21 ms（第 1、7 章）。[[7]](https://developer.nvidia.com/blog/how-optimize-data-transfers-cuda-cc/)
- **短 kernel 先删同步，再上 CUDA Graph**。V100 上 2.9 µs 的 kernel，每次都同步时含开销 9.6 µs，每步只同步一次降到 3.8 µs，CUDA Graph 降到 3.4 µs，建图约 50 步回本（第 8 章）。[[8]](https://developer.nvidia.com/blog/cuda-graphs/)

![kernel launch 立即返回，同步点才让主机等 GPU 清空队列](assets/03-cuda/fig-01.svg)

**与系列其他文档的分工**：GPU-01（[GPU-01｜硬件｜GPU 架构：SM、存储层级与延迟隐藏](./01-arch.md)）讲 warp 驻留与访存延迟隐藏，本篇讲主机与设备之间的交互；GPU-02（[GPU-02｜硬件｜性能账本：Roofline、算术强度与三类瓶颈](./02-ledger.md)）给出 Roofline 和理论时间，本篇用实测工具定位主机侧的等待；GPU-04（[GPU-04｜硬件｜访存与归约：合并访存、共享内存与 warp 归约](./04-memory.md)）处理 kernel 内部等显存的时间；GPU-15（[GPU-15｜单机｜PyTorch 运行时](./15-runtime.md)）深入 PyTorch 运行时的开销和调用链，本篇第 10 章只对上 CUDA 概念。

## 第 1 章 · 主机和设备在互相等什么

线上常见这样一幕：GPU 利用率看着不低，`nsys` 时间线上 kernel 和 kernel 之间却有空隙，拷贝和 kernel 一个接一个，没有交叠。这些空隙就是时间账里的 $`W_{\text{host}}`$：GPU 在等主机发下一个任务，或者等数据从主机内存搬过来。本章先讲主机和 GPU 怎样交接工作，再把 $`W_{\text{host}}`$ 拆成三个来源，后面各章分头处理。

### launch 返回时，kernel 还在排队

下面两行看起来像「启动 kernel，然后等它跑完」：

```cpp
kernel_func<<<grid, block>>>(args);
cudaDeviceSynchronize();  // host blocks until all GPU work is done
```

实际上 launch 这一行只是把 kernel 排进一个 stream。stream 里的 API 调用和 kernel launch 相对主机线程都是异步的[[1]](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html)：launch 返回时，kernel 可能还没开始，主机已经可以往下执行。因此用主机墙钟直接包住一次 kernel launch，量到的只是主机提交耗时而不是真实执行时间——怎么改 kernel 计时都差不多，真实耗时全落在了后面某次同步点上。精确计时必须在起止处同步，或使用 CUDA event 在 stream 内打时间戳（第 6 章）。

不指定 stream 的操作和 launch 都排进默认 stream，同一个 stream 里的操作按入队顺序依次执行[[1]](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html)：

```cpp
cudaMemcpyAsync(d_a, h_a, nbytes, cudaMemcpyHostToDevice, stream0);
kernel_func<<<grid, block, 0, stream0>>>(d_a);
// stream0 holds [H2D, kernel]; the kernel starts after the copy finishes
```

kernel 本来就依赖这次 H2D 拷贝的数据，排在同一 stream 里没有错。问题在于所有互不依赖的工作都挤在同一个 stream 里时，设备上的拷贝引擎和 SM 只能轮流干活，即使硬件支持同时拷贝和计算也没有并发任务可派发。第 6 章讲 stream 之间的并发规则，第 7 章讲怎样切块让拷贝和计算交叠。

### $`W_{\text{host}}`$ 的三个来源

![W_host 的三个来源：同步点、未重叠的拷贝、提交开销](assets/03-cuda/fig-02.svg)

- **同步点**。每次同步都让主机停下来等 GPU，GPU 做完后又要等主机提交下一个任务，两边轮流空着。Gray 在 V100 上测过一个 2.9 µs 的 kernel，每步连发 20 次、每次 launch 后都调用 `cudaStreamSynchronize`，用主机时钟算下来每个 kernel 9.6 µs[[8]](https://developer.nvidia.com/blog/cuda-graphs/)，开销占 $`(9.6 - 2.9) / 9.6 \approx 69.8\%`$。在 PyTorch 里，`.item()`、打印 loss、用 GPU 张量做 `if` 判断都会悄悄引入同步（第 10 章）。
- **未重叠的拷贝**。H2D 和 D2H 走 PCIe，速度取决于主机内存的类型。Harris 在一台 PCIe Gen2 的老笔记本（NVS 4200M）上用 16 MB 的拷贝测得：可分页内存（普通 `malloc`）H2D 约 2.31 GB/s，pinned 内存（`cudaMallocHost` 分配）约 5.77 GB/s，差 2.50 倍[[7]](https://developer.nvidia.com/blog/how-optimize-data-transfers-cuda-cc/)。按这组带宽，256 MiB 数据可分页约 116.21 ms，pinned 约 46.52 ms。PCIe 5.0 x16 的理论单向带宽约 63.02 GB/s[[9]](https://en.wikipedia.org/wiki/PCI_Express)，所以这组绝对值只能说明相对差距，代入时间账前要用本机的 `bandwidthTest` 重测。拷贝没有和计算交叠时，这段时间 SM 全空着。
- **提交开销**。每次 launch 都要经过主机端的驱动和 GPU 前端，kernel 越短，这笔开销的占比越高。Gray 的同一个实验里，去掉每次 launch 后的同步、每步只同步一次，每个 kernel 降到 3.8 µs；再用 CUDA Graph 把 20 个 kernel 一次提交，降到 3.4 µs[[8]](https://developer.nvidia.com/blog/cuda-graphs/)。剩下 $`3.4 - 2.9 = 0.5\;\mu\text{s}`$ 是 Graph 也消不掉的部分（第 8 章）。

三类加起来就是本篇处理的 $`W_{\text{host}}`$。定位时先用 `nsys` 看时间线上的空隙落在哪一类：kernel 之间的空隙旁边有同步调用，是第一类；拷贝和 kernel 首尾相接，是第二类；没有同步、kernel 之间仍有均匀的小缝，是第三类。

### 线程层级：同一份代码怎样铺到不同的卡上

$`W_{\text{host}}`$ 之外，本篇还要讲清 kernel 本身怎样铺满全卡，否则主机侧的等待消掉了，SM 却有一半闲着，等待只是换成了 $`W_{\text{idle}}`$。launch 时指定的两个参数决定了并行度：

```cpp
kernel_func<<<dim3(1024, 1, 1), dim3(256, 1, 1)>>>(args);
// gridDim  = (1024, 1, 1): 1024 blocks
// blockDim = (256, 1, 1):  256 threads per block
```

这两个参数定义的是一份可扩展的并行约定：块之间没有执行顺序的保证，也不能互相等待，所以同一份代码在 SM 多的卡上同时跑的块多，在 SM 少的卡上分几批跑[[3]](https://dl.acm.org/doi/10.1145/1365490.1365500)[[4]](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html)。块数按问题规模取，不按 SM 数取，代码才能换卡不改。

## 第 2 章 · 线程层级与硬件调度

### 2.1 从代码到硬件的合约

写 kernel 时用三层嵌套的索引：`threadIdx` 标识线程在块内的位置，`blockIdx` 标识块在网格内的位置。一个 launch 声明了 grid 和 block 的维度，GPU 据此创建对应数量的线程。最关键的是块之间没有执行顺序保证[[3]](https://dl.acm.org/doi/10.1145/1365490.1365500)，也不能互相等待，这是可扩展性的基础：同一份 kernel 代码可以在 40 个 SM 和 132 个 SM 的卡上直接运行，不需要改任何参数[[4]](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html)。

这个设计把逻辑并发和物理调度彻底解耦：逻辑上 kernel 声明线程数与块内同步点，物理上调度器按空闲资源自由派发块。一旦人为假设「块 0 先算完块 1 再读结果」，调度器就被锁死，甚至在块数多于 SM 驻留容量时直接死锁。

![CUDA 线程层级：从 grid 到 warp](assets/03-cuda/fig-03.svg)

二维网格下的全局坐标按行主序计算为 $`x = \text{blockIdx.x} \cdot \text{blockDim.x} + \text{threadIdx.x}`$、$`y = \text{blockIdx.y} \cdot \text{blockDim.y} + \text{threadIdx.y}`$。运行 [`../03-cuda/sim_launch.py`](../03-cuda/sim_launch.py) 的 `index` 子命令可以看到 $`4 \times 2`$ 网格、$`8 \times 4`$ 线程块下线程编号如何映射到全局下标和 warp 号：

```bash
python3 ../03-cuda/sim_launch.py index --bx 4 --by 2 --tx 8 --ty 4
```

```text
gridDim=(4,2), blockDim=(8,4), row_width=32

Examples of thread to global coordinate mapping (行主序):
  blockIdx   threadIdx   (x, y)     global_idx   warp
  (0,0)      (7,0)       (7,0)              7      0
  (0,0)      (0,1)       (0,1)             32      0
  (1,0)      (0,0)       (8,0)              8      0
  (3,1)      (7,3)       (31,7)            255      0
```

### 2.2 块的约束与上限检查

块是调度的最小单位，一个块从头到尾待在同一个 SM 上，块内线程共享该 SM 的共享内存，能用 `__syncthreads()` 互相等待。硬件硬上限从 Volta 到 Blackwell 保持一致[[10]](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html)：

- `blockDim.x`、`blockDim.y` 最大 1024，`blockDim.z` 最大 64，块内总线程数 $`\text{blockDim.x} \times \text{blockDim.y} \times \text{blockDim.z} \le 1024`$。
- `gridDim.x` 最大 $`2^{31} - 1`$，`gridDim.y`、`gridDim.z` 最大 65535。

超出上限不会在编译时报错，launch 时才返回 `cudaErrorInvalidConfiguration`；如果不检查 `cudaGetLastError()`，kernel 一个线程都不执行，结果数组保持原样，看起来就像算错了。例如 `grid=(1, 70000, 1)` 违反 `gridDim.y` 上限，`block=(1024, 2, 1)` 单维都合法但总线程数 2048 超过 1024，同样会被拒绝[[10]](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html)。

块大小怎么选是性能调优的第一个决策点。CUDA 最佳实践指南建议从 128 到 256 线程起步，且必须是 32 的倍数，避免最后一个 warp 出现空闲 lane[[11]](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)。块太小（32 或 64）时，即便寄存器和共享内存充裕，也可能先撞每 SM 32 块的上限；块太大（如 1024）则每 SM 最多放 2 块，一旦块内所有 warp 卡在同一个 `__syncthreads()` 上，调度器就少了其他块可切换。经验上先取 256，再按寄存器和共享内存用量微调。

### 2.3 warp：硬件执行的原子单位

块内的线程按线性编号（先 $`x`$ 后 $`y`$ 后 $`z`$）每 32 个切成一个 warp，共 $`\lceil (\text{blockDim.x} \cdot \text{blockDim.y} \cdot \text{blockDim.z}) / 32 \rceil`$ 个 warp[[10]](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html)。warp 是 SM 发射指令的原子单位，同一时钟周期内所有活动 lane 执行同一条指令（SIMT）。块内遇到按线程数据分叉的 `if-else` 时，两条路径都要顺序发射，未命中的 lane 置为 inactive、不写回结果，这就是 warp divergence[[10]](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html)。

### 2.4 occupancy 与驻留度的完整模型

SM 上能同时驻留多少块，由线程数、块数、寄存器和共享内存中最紧的那一项决定。以 H100（CC 9.0）为例：每 SM 最多 64 个 warp（2048 线程）、32 个块、64K 个 32 位寄存器[[10]](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html)，共享内存最多 228 KB，且 CUDA 给每个块保留 1 KB[[12]](https://docs.nvidia.com/cuda/hopper-tuning-guide/)。

以每块 256 线程、每线程 32 寄存器、每块 48 KB 共享内存为例：寄存器允许 $`65536 / (256 \times 32) = 8`$ 块，线程数允许 $`2048 / 256 = 8`$ 块，共享内存每块实占 $`48 + 1 = 49\;\text{KB}`$、允许 $`\lfloor 228 / 49 \rfloor = 4`$ 块。最紧的是共享内存，驻留 4 块、32 个 warp，occupancy 为 50%（完整取整规则见 [GPU-01](./01-arch.md) 第 2、5 章）。Runtime 提供 `cudaOccupancyMaxActiveBlocksPerMultiprocessor` 与 `cudaOccupancyMaxPotentialBlockSize` 自动查询[[13]](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__OCCUPANCY.html)。

## 第 3 章 · 向量加法的性能阶梯

### 3.1 单线程基线：一次只有一个请求在路上

Harris 在入门博客[[5]](https://developer.nvidia.com/blog/even-easier-introduction-cuda/)里用 $`N = 2^{20}`$（约 100 万）个 `float` 的向量加法在 T4（40 SM，标称带宽 320 GB/s）上演示并行度的数量级效应。先看 `<<<1, 1>>>` 单线程基线：

```cpp
__global__ void add(int n, float *x, float *y) {
  for (int i = 0; i < n; i++)
    y[i] = x[i] + y[i];
}
```

每个元素读 `x`、读 `y`、写 `y` 共 12 字节，$`2^{20}`$ 个元素约 12.6 MB，按 320 GB/s 算理论下限约 39 µs。博客实测单线程版耗时 **91.8 ms**，带宽仅 137 MB/s[[5]](https://developer.nvidia.com/blog/even-easier-introduction-cuda/)，比下限慢两千多倍。原因是同一时刻只有一个访存请求在途，每次加法都要干等一次完整显存延迟，显存带宽几乎全闲着，属于 $`W_{\text{mem}}`$ 里的延迟暴露。

### 3.2 单块 256 线程：块内并行

把 launch 改成 `<<<1, 256>>>`，让块内 256 个线程跨步分工[[5]](https://developer.nvidia.com/blog/even-easier-introduction-cuda/)：

```cpp
__global__ void add(int n, float *x, float *y) {
  int index = threadIdx.x;
  int stride = blockDim.x;
  for (int i = index; i < n; i += stride)
    y[i] = x[i] + y[i];
}
```

256 线程即 8 个 warp，每个线程循环 4096 次。耗时骤降到 **2.05 ms**（快 45 倍），带宽 6 GB/s[[5]](https://developer.nvidia.com/blog/even-easier-introduction-cuda/)。此时一个 SM 上有 8 个 warp 轮流发射、访存延迟已被摊开不少，但一个块只能落在一个 SM 上，T4 的 40 个 SM 里仍有 39 个完全闲置——等待从 $`W_{\text{mem}}`$ 转成了 $`W_{\text{idle}}`$。

### 3.3 多个块：铺满全卡

第三个版本启动足够多的块覆盖全部元素并铺满所有 SM[[5]](https://developer.nvidia.com/blog/even-easier-introduction-cuda/)：

```cpp
__global__ void add(int n, float *x, float *y) {
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = blockDim.x * gridDim.x;
  for (int i = index; i < n; i += stride)
    y[i] = x[i] + y[i];
}

int blockSize = 256;
int numBlocks = (N + blockSize - 1) / blockSize;  // 4096 blocks for 1M elements
add<<<numBlocks, blockSize>>>(N, x, y);
```

4096 个块铺满 40 个 SM，实测耗时降到 **47.5 µs**，带宽 **265 GB/s**（达标称 320 GB/s 的 83%），累计比单线程快 **1932 倍**[[5]](https://developer.nvidia.com/blog/even-easier-introduction-cuda/)。从单块到多块提速约 43 倍，与 SM 数 40 吻合。到此卡的总带宽见顶，剩下的等待回到 $`W_{\text{mem}}`$ 的带宽项，再加块也不会变快，只能靠少搬字节（降精度、融合）或换更高带宽的卡。

### 3.4 grid-stride 循环：块数和数据量解耦

上面的写法已经是 **grid-stride 循环**：起点是全局下标，步长是整网格总线程数。它的核心价值在于把块数与数据量解耦[[14]](https://developer.nvidia.com/blog/cuda-pro-tip-write-flexible-kernels-grid-stride-loops/)：

- 块数可直接取 SM 数的整数倍（如 `32 * numSMs`），让各 SM 负载均衡、消除尾波，换卡后无需改代码；
- 网格变小、线程复用，摊薄每线程初始化与退出开销；
- 用 `<<<1, 1>>>` 启动即退化为确定性串行执行，便于和 CPU 参考实现对拍及 `printf` 调试。

### 3.5 计时前先把数据搬进显存

Harris 的示例用 `cudaMallocManaged` 分配统一内存：如果未预取，kernel 首次触页会触发缺页迁移，把页迁移耗时全部算进 kernel 时间。加上 `cudaMemPrefetchAsync` 预取到 GPU 后，多块版耗时才落到 50 µs 以内（上述三组数字均为预取后实测）[[5]](https://developer.nvidia.com/blog/even-easier-introduction-cuda/)。生产代码通常采用 `cudaMalloc` 加显式拷贝，统一内存的适用边界见 [GPU-10｜系统｜显存管理](./10-memory-mgmt.md)。

## 第 4 章 · 块调度、波次与尾效应

网格块数和硬件容量对不齐时，最后一波只有部分 SM 在干活，其余 SM 空等，这段时间记在 $`W_{\text{idle}}`$ 里。

### 一波能放多少块与尾效应

全卡一波的容量是 $`W = N_{\text{SM}} \times B_{\text{SM}}`$（SM 数乘以每 SM 驻留块数），**不是 SM 数本身**。以 H100（132 SM、每块 256 线程、每 SM 驻留 8 块）处理 100 万元素为例，运行 [`../03-cuda/sim_launch.py`](../03-cuda/sim_launch.py) 的 `grid` 子命令可以直接看到波次拆分、grid-stride 方案和硬件上限校验：

```bash
python3 ../03-cuda/sim_launch.py grid --n 1000000 --block 256 --sms 132
```

```text
n=1000000, block_size=256, 132 SM, 8 resident/SM (slots/wave=1056)
  → 3907 blocks, 4 waves, last wave 739/1056 (70.0%) utilized
  → 317 empty slots in last wave (7.5% of 4224 total wave slots)

Grid-stride: 4224 blocks (32 × SM), balanced across all SMs regardless of n

Configuration checks:
  grid=(70000, 1, 1) block=(256, 1, 1):   ✓ 合法
  grid=(1, 70000, 1) block=(256, 1, 1):   × gridDim.y=70000超出[1,65535]
  grid=(1, 1, 1) block=(1024, 2, 1):   × 每块线程数2048超过1024
  grid=(1, 1, 1) block=(32, 1, 65):   × blockDim.z=65超出[1,64] ; 每块线程数2080超过1024
```

`ncu` 的 `launch__waves_per_multiprocessor` 直接报告每个 SM 跑了多少波，官方文档称之为 tail effect（尾效应）[[15]](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)。

![3907 块排 4 波，末波仅 70.0% 有活，空出 317 个块位](assets/03-cuda/fig-04.svg)

每块占的资源越重、一波容量越小、总波数越少，尾效应就越痛。A100（108 SM）上 $`256 \times 128`$ GEMM tile 在 $`N`$ 从 1536 增到 1544 时，刚好越过 108 块整波，第二波仅用到 $`9 / 108 = 8.33\%`$ 的 SM，吞吐几乎腰斩[[16]](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html)。再看一个极端例子：每 SM 只能驻留 1 块、网格发了 133 块，在 H100 的 132 SM 上要跑 2 波，第二波只有 1 块干活，整卡有效占用跌到 $`133 / 264 \approx 50.4\%`$；而在数据并行训练里每一步都要在集合通信处同步，单卡多出来的这一波尾巴还会拖着全集群所有卡一起等。反之，当总波数在几十以上时，末波最多占其中一两成，通常被摊薄到可忽略。

### 三种削尾巴的办法

1. **调整分块或问题切分**：让块数贴近一波容量的整数倍；cuBLAS 在量化边界附近常主动选用更窄的 tile（如 64 宽）以减轻波次量化[[16]](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html)。
2. **grid-stride 循环**：运行时用 `cudaDeviceGetAttribute` 读出 `cudaDevAttrMultiProcessorCount`，按 `32 * numSMs` 发块[[14]](https://developer.nvidia.com/blog/cuda-pro-tip-write-flexible-kernels-grid-stride-loops/)，天然对齐 SM 数，换到 A100（108 SM）或 T4（40 SM）自动适配。
3. **持久 kernel**：只发正好一波的块，块内循环领取任务直到队列清空，把尾巴粒度从块降到任务，代价是要自管任务分发与终止条件。

grid-stride 的额外整数循环判断在访存型 kernel 里通常藏在显存等待后面；改完后对照 `nsys` 耗时和 `ncu` 的 `launch__waves_per_multiprocessor`，确认波数对齐且总时间确实下降。

## 第 5 章 · 编译链：PTX、SASS 与 fatbin

同一个 `.cu` 程序换卡报 `no kernel image is available` 或首次启动卡顿数秒，根源都在编译产物与兼容规则。

### `nvcc` 的产物：PTX、cubin 与 fatbin

`nvcc` 把 `.cu` 拆成主机代码（交给 `gcc` / `clang` / MSVC）和设备代码[[17]](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html)。设备代码有两种形态，共同打包在可执行文件或动态库的 **fatbin** 容器里[[19]](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/cuda-platform.html)：

- **PTX**：虚拟指令集[[18]](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)，按虚拟架构编号（如 `compute_80`）[[19]](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/cuda-platform.html)。
- **cubin**：面向具体计算能力的原生 SASS 机器码（如 `sm_86`）[[19]](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/cuda-platform.html)。

默认写法 `nvcc --gpu-architecture=sm_100` 会自动展开为 `--gpu-architecture=compute_100 --gpu-code=sm_100,compute_100`[[17]](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html)，同时打入原生 cubin 和一份 PTX。

### 两条兼容规则

- **cubin 只在同一主版本内向上兼容**。`sm_86` 的 cubin 能在 8.6 和 8.9 上运行，不能在 8.0（次版本更低）或 9.0（跨主版本）上加载[[19]](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/cuda-platform.html)。H100 与 H200 同属 9.0，共用 `sm_90`；A100 是 8.0，需单独一份 `sm_80`[[20]](https://developer.nvidia.com/cuda-gpus)。
- **PTX 可向任何更高计算能力 JIT 编译**。只要 fatbin 里保留一份 `compute_80` 的 PTX，驱动就能在运行时将其 JIT 编译给 `sm_120` 等新卡，这是老程序在新卡上能跑的唯一兜底[[19]](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/cuda-platform.html)。

从 Hopper（CC 9.0）起，新增带 `a` 后缀的架构专属目标（如 `sm_90a`、`sm_100a`），用于开启不保证跨代兼容的专用特性（例如 GPU-06 的 `wgmma`）；它编出的 cubin **只能运行在编译时指定的确切计算能力上**[[10]](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html)。`-arch=sm_90a` 会展开为 `sm_90a,compute_90,compute_90a`[[17]](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html)，若只编这一个目标就部署到 Blackwell 卡上，没有原生 cubin 可用，只能退回对兜底 PTX 做 JIT，首次启动明显变慢。多代卡混部时应按目标逐一列出 `-gencode` 并保留一份最低目标的 PTX，上线前用 `cuobjdump --list-elf` 检查 fatbin 内实际装了哪些 cubin。

### JIT 的代价与 lazy loading

当 fatbin 里缺少当前卡的 cubin 时，驱动首次加载会实时编译 PTX 并把结果写进本地缓存；但新机器、无持久化缓存的新容器或驱动升级后缓存失效，首次启动延迟全部落入 $`W_{\text{host}}`$[[19]](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/cuda-platform.html)。频繁拉起推理进程的服务务必把所有线上卡型的 cubin 编进 fatbin。与加载时间相关的还有 **lazy loading**（CUDA 11.7 引入，12.2 起 Linux 默认开启，可用环境变量 `CUDA_MODULE_LOADING` 控制）[[21]](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/lazy-loading.html)，只在真正调用某个模块时才加载，大幅压低大型框架的进程初始化耗时。

## 第 6 章 · stream、event 与默认 stream 的陷阱

### stream：按顺序执行的工作队列

stream 是一条按入队顺序执行的设备操作队列：同一 stream 内严格按序，不同 stream 之间允许交错并发，实际能否同时跑取决于拷贝引擎和 SM 等硬件资源是否空闲[[1]](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html)[[6]](https://developer.nvidia.com/blog/how-overlap-data-transfers-cuda-cc/)。

![多 stream 切块把拷贝藏进计算：串行 9t 压到重叠 5t](assets/03-cuda/fig-05.svg)

### 默认 stream 会打断并发

不传 stream 参数时操作落入传统默认 stream（NULL stream，编号 0）。它由所有主机线程共享，会与设备上所有其他普通（阻塞）stream 隐式同步[[1]](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html)[[6]](https://developer.nvidia.com/blog/how-overlap-data-transfers-cuda-cc/)：

```cpp
cudaMemcpyAsync(d_a, h_a, 1GB, cudaMemcpyHostToDevice);
kernel_func<<<grid, block>>>(d_a);  // waits for the copy
cudaMemcpyAsync(h_a, d_a, 1GB, cudaMemcpyDeviceToHost);
```

哪怕代码主体已经建了多个 stream，只要中间某处第三方库调用或漏传参数的 `cudaMemcpy` 落到了传统默认 stream，整条并发链就会在那里瞬间断开。两种标准绕法：

- 用 `cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking)` 创建非阻塞 stream（`cudaStreamCreate` 默认是阻塞 stream），使其不再与默认 stream 同步[[1]](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html)；
- 编译时加 `--default-stream per-thread`（或定义宏 `CUDA_API_PER_THREAD_DEFAULT_STREAM`），让每个主机线程拥有独立的非阻塞默认 stream[[1]](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html)。Harris 的示例里，8 个工作 kernel 切到每线程默认 stream 后从完全串行变为 9 个 stream 全并发[[22]](https://developer.nvidia.com/blog/gpu-pro-tip-cuda-7-streams-simplify-concurrency/)。

书写多 stream 代码还应遵守两条习惯：先发出所有互不依赖的操作，再发有依赖的操作；任何形式的同步都尽量往后推[[1]](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html)。

### event：在 stream 里打时间戳与传依赖

CUDA event 在 stream 里插一个设备侧标记，既能精确计时，也能在 stream 间无阻塞地传递依赖：

```cpp
cudaEvent_t start, end;
cudaEventCreate(&start);
cudaEventCreate(&end);

cudaEventRecord(start, stream);
kernel_func<<<grid, block, 0, stream>>>(d_a);
cudaEventRecord(end, stream);

cudaEventSynchronize(end);
float ms = 0.0f;
cudaEventElapsedTime(&ms, start, end);  // milliseconds, ~0.5 us resolution
```

`cudaEventElapsedTime` 分辨率约 0.5 µs[[23]](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__EVENT.html)，测几微秒的短 kernel 要循环多次取平均，且务必把 event 记在被测操作所在的 stream 上（不传 stream 会落到默认 stream）。

同步原语从重到轻分三档：

- **`cudaDeviceSynchronize()`**：主机阻塞至全卡清空，最重，只用于收尾或基准边界。
- **`cudaStreamSynchronize(stream)`**：主机只等指定 stream 清空，不挡其他 stream[[1]](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html)[[6]](https://developer.nvidia.com/blog/how-overlap-data-transfers-cuda-cc/)；非阻塞查询用 `cudaStreamQuery` / `cudaEventQuery`。
- **`cudaStreamWaitEvent(stream, event)`**：主机完全不等，仅让目标 stream 之后的命令在设备侧等到 `event` 完成后再启动[[1]](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html)。典型写法是 `cudaEventRecord(copy_done, s_copy); cudaStreamWaitEvent(s_compute, copy_done);`，让数据依赖留在 GPU 侧闭环，且 `s_copy` 排在 `copy_done` 之后的新拷贝不会挡住 `s_compute`。反之，两个 stream 共享全局内存却不加 event 依赖，读侧可能读到旧值。

## 第 7 章 · 拷贝与计算重叠

### 重叠的三个前提与带宽对照

拷贝和计算要真正重叠，三条前提缺一不可[[6]](https://developer.nvidia.com/blog/how-overlap-data-transfers-cuda-cc/)：

1. 设备支持并发拷贝与执行（`cudaDeviceProp::deviceOverlap`，CC 1.1+ 基本全支持）。
2. kernel 和拷贝位于不同的非默认 stream（中间不能夹默认 stream 同步）。
3. 主机端缓冲区是 **pinned 内存**（`cudaMallocHost` / `cudaHostAlloc` 分配，而非普通 `malloc`）。用普通 `malloc` 配 `cudaMemcpyAsync` 时，代码看似异步，时间线上拷贝和 kernel 仍会串行。

运行 [`../03-cuda/sim_launch.py`](../03-cuda/sim_launch.py) 的 `xfer` 子命令，可以对照 Harris 的实测相对差距与各代 PCIe x16 的理论单向传输时间：

```bash
python3 ../03-cuda/sim_launch.py xfer --mib 256
```

```text
256 MiB transfer (Harris 2012, PCIe Gen2 NVS 4200M):
  pinned   @ 5.77 GB/s → 46.52 ms
  pageable @ 2.31 GB/s → 116.21 ms (差 2.50 倍)

Theoretical PCIe x16 unidirectional limits (128b/130b encoding):
  PCIe 3.0 x16 单向 15.75 GB/s → 17.04 ms
  PCIe 4.0 x16 单向 31.51 GB/s →  8.52 ms
  PCIe 5.0 x16 单向 63.02 GB/s →  4.26 ms ◀
```

### 切块流水与拷贝引擎的影响

把一次大任务切成 $`N`$ 块分给 $`N`$ 个 stream，每块依次做 H2D、kernel、D2H，这是 **版本 1**（按块循环）：

```cpp
for (int i = 0; i < nStreams; ++i) {
  int offset = i * streamSize;
  cudaMemcpyAsync(&d_a[offset], &a[offset], streamBytes, cudaMemcpyHostToDevice, stream[i]);
  kernel<<<streamSize / blockSize, blockSize, 0, stream[i]>>>(d_a, offset);
  cudaMemcpyAsync(&a[offset], &d_a[offset], streamBytes, cudaMemcpyDeviceToHost, stream[i]);
}
```

**版本 2**（按阶段循环）则先发完所有块的 H2D，再发所有 kernel，最后发所有 D2H[[6]](https://developer.nvidia.com/blog/how-overlap-data-transfers-cuda-cc/)。理想双拷贝引擎下，若整块 H2D、kernel、D2H 各占 1 个单位时间（串行 3.00），切成 $`N`$ 块后理论总时长压到：

$$
T_{\text{overlap}}(N) = 1 + \frac{2}{N}
$$

$`N = 4`$ 时理论下限为 1.50（加速 2 倍）。但在老硬件上，版本 1 和版本 2 的实测结果截然相反[[6]](https://developer.nvidia.com/blog/how-overlap-data-transfers-cuda-cc/)：

- **Tesla C1060（1 个拷贝引擎）**：串行 12.92 ms，版本 1 退化到 13.64 ms，版本 2 降到 8.85 ms。
- **Tesla C2050（2 个拷贝引擎，单硬件队列）**：串行 9.98 ms，版本 1 降到 5.74 ms，版本 2 为 7.60 ms。

![同一份重叠代码：C1060 上 V2 快，C2050 上 V1 快](assets/03-cuda/fig-06.svg)

原因在于拷贝引擎数与硬件队列结构。C1060 只有一个拷贝引擎，版本 1 里块 $`i`$ 的 D2H 排在块 $`i+1`$ 的 H2D 前面，要等块 $`i`$ 的 kernel 算完才能发，把后续 H2D 一并堵死；版本 2 先把 H2D 全部发完，拷贝引擎不再被 D2H 阻塞，理论耗时为串行的 $`8/12`$（约 8.7 ms），与实测 8.85 ms 高度吻合[[6]](https://developer.nvidia.com/blog/how-overlap-data-transfers-cuda-cc/)。C2050 在 H2D 和 D2H 两个方向各有一个拷贝引擎，版本 1 的 D2H 不再挡住 H2D，反而最快。从 CC 3.5（K20c）引入 **Hyper-Q** 起，多条独立硬件队列彻底消除了发射顺序敏感[[6]](https://developer.nvidia.com/blog/how-overlap-data-transfers-cuda-cc/)。

运行 [`../03-cuda/sim_launch.py`](../03-cuda/sim_launch.py) 的 `overlap` 子命令，用离散事件模拟完整复现了上述五种硬件场景：

```bash
python3 ../03-cuda/sim_launch.py overlap
```

```text
整块 H2D 1.0, kernel 1.0, D2H 1.0, 切成 4 个 stream
  单块：H2D 0.25, kernel 0.25, D2H 0.25

Serial time (all sequential) = 3.00 (h + k + d)

Scenario                                                     V1       V2
------------------------------------------------------------------------
1 copy engine, single queue (C1060)                        3.00     2.00
2 copy engines, single queue + Fermi signal (C2050)        1.50     2.25
2 copy engines, independent queues                         1.50     1.50
2 copy engines, Hyper-Q (K20c+)                            1.50     1.50
1 copy engine, Hyper-Q                                     2.00     2.00
```

现代卡上虽不再敏感于 V1/V2 发射顺序，但三条前提缺一不可，且切块粒度要让单块拷贝与计算量级相当（切太碎会放大 launch 固定开销），上线前务必用 `nsys` 时间线确认拷贝与计算确实交叠。

## 第 8 章 · CUDA Graph 与 launch 开销消除

### 一组实测：先删同步，再上 Graph

Gray 在 V100 上用处理 50 万元素、profiler 实测 2.9 µs 的短 kernel 做了一组对照：每步连发 20 个 kernel、共跑 1000 步，用主机墙钟除以总 kernel 数算含开销的每 kernel 耗时[[8]](https://developer.nvidia.com/blog/cuda-graphs/)。运行 [`../03-cuda/sim_launch.py`](../03-cuda/sim_launch.py) 的 `launch` 子命令直接复现：

```bash
python3 ../03-cuda/sim_launch.py launch
```

```text
20 kernels/step, 1000 steps, kernel base 2.9 us (V100, Gray 2019):

1. 每个 kernel 后 sync：
   每 kernel  9.6 us（每步 192.0 us）
   总计      192.0 ms
   开销占比  69.8%

2. 每步 sync 一次：
   每 kernel  3.8 us（每步 76.0 us）
   总计      76.0 ms
   开销占比  23.7%

3. CUDA Graph：
   每 kernel  3.4 us（每步 68.0 us）
   总计      68.0 ms
   开销占比  14.7%

Graph 建图 400 us，每 kernel 省 0.4 us（每步省 8.0 us），50 步回本
```

| 写法 | 每 kernel（含开销） | 每步 20 个 kernel | 开销占比 |
|---|---|---|---|
| 每个 kernel 后 `cudaStreamSynchronize` | 9.6 µs | 192 µs | 69.8% |
| 每步只同步一次 | 3.8 µs | 76 µs | 23.7% |
| 每步执行一次 CUDA Graph | 3.4 µs | 68 µs | 14.7% |

最大的一步收益来自**删掉多余同步**（9.6 µs → 3.8 µs，主机得以在前一个 kernel 执行时预提交下一个，把 6.7 µs 提交延迟压到 0.9 µs）；CUDA Graph 再把逐个提交的开销压掉 0.4 µs（3.8 µs → 3.4 µs）[[8]](https://developer.nvidia.com/blog/cuda-graphs/)。同样的 0.9 µs 开销放在 1 ms 大 kernel 上不到千分之一，所以 Graph 只对「短而多」的 kernel 链（小 batch decode、细碎逐元素算子、逐参数优化器更新）价值显著。

### CUDA Graph 的机制与适用边界

CUDA Graph 把一串操作（kernel、拷贝、memset、event、主机回调）及依赖表达成一张有向无环图，定义一次、执行多次[[24]](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html)。常用建图方式是流捕获（`cudaStreamBeginCapture` / `cudaStreamEndCapture`），捕获期间入队的操作只记录不执行；随后 `cudaGraphInstantiate` 预先创建并初始化全部工作描述符，使之后每次 `cudaGraphLaunch` 一次性提交整张图[[8]](https://developer.nvidia.com/blog/cuda-graphs/)[[24]](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html)。

![先删同步再上 CUDA Graph：单 kernel 从 9.6 降至 3.4 µs](assets/03-cuda/fig-07.svg)

建图加实例化约需 400 µs，每步省 8 µs，要跑 $`400 / 8 = 50`$ 步才回本[[8]](https://developer.nvidia.com/blog/cuda-graphs/)。CUDA Graph 不会让 kernel 本身变快，若形状频繁变动导致每隔几步就重建一次图，建图成本反而会把省下来的时间吃光。

图里固化的是指针地址而非指针指向的数据：原地更新权重或往同一块输入缓冲区写新数据，图无需修改；参数变但拓扑不变时，用 `cudaGraphExecUpdate` 增量更新而无需重新实例化；运行时设备侧分支可用条件节点（IF / WHILE / SWITCH），全程不回主机[[24]](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html)；动态 batch 负载则按几个固定档位预先捕获多张图，用少量 padding 换免重建。在 PyTorch 中可用 `torch.cuda.graph` 手动捕获[[25]](https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/)，或使用 `torch.compile(mode="reduce-overhead")` 自动包装 CUDA Graph（代价是多占一部分工作区缓存显存）[[26]](https://docs.pytorch.org/docs/2.9/generated/torch.compile.html)。

## 第 9 章 · 错误检查与排错

### 错误状态：报在下一次检查的地方

CUDA 运行时按主机线程维护错误状态，`cudaGetLastError()` 读取并重置为 `cudaSuccess`，`cudaPeekAtLastError()` 只读不重置[[27]](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/intro-to-cuda-cpp.html)。三尖括号 launch 不返回错误码，且运行时 API 返回异步错误时不清除状态——一个越界 kernel 触发的异步错误会被后续每一个 API 反复报出（例如报错落在完全无辜的 `cudaMemcpy` 上，删掉它错误又顺延到下一个 API），直到调用 `cudaGetLastError()` 清掉为止[[27]](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/intro-to-cuda-cpp.html)。

![同步错在 launch 即报，异步错拖到下一次检查才冒头](assets/03-cuda/fig-08.svg)

因此工程上必须分两处检查：

- **launch 后立刻查一次** `CHECK_CUDA(cudaGetLastError())`：不阻塞，抓非法 grid/block 配置及遗留异步错（查到 `cudaSuccess` 只说明提交配置合法，不代表 kernel 已执行完成）。
- **每个同步 API 查返回值**（`cudaDeviceSynchronize`、`cudaStreamSynchronize`、`cudaMemcpy`）：抓 kernel 执行期异常。

排错阶段可临时在每个 kernel 后加同步，或在 PyTorch 中设 `CUDA_LAUNCH_BLOCKING=1` 让报错精确落在出错行[[28]](https://docs.pytorch.org/docs/2.15/notes/cuda.html)，性能基准测试前务必撤掉。

### `compute-sanitizer` 与 `nsys`

`compute-sanitizer` 是定位越界与竞争的标准工具集[[29]](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html)：

- **`memcheck`**（默认）：精确定位越界、未对齐访存与硬件异常；
- **`racecheck`**：检测共享内存数据竞争（如漏写 `__syncthreads()`）；
- **`initcheck`**：检测读取未初始化全局内存；
- **`synccheck`**：检测非法同步原语（如部分线程走不到的 `__syncthreads()`）。

编译时加 `-lineinfo`（不影响优化级别）即可在报错里输出源码行号，如 `nvcc -Xcompiler -rdynamic -lineinfo -o out in.cu`[[29]](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html)。插桩会显著拖慢运行，用小规模输入复现即可。

`nsys` 负责时间线分析：`nsys profile ./app` 生成 `.nsys-rep` 报告，配合 `--capture-range=cudaProfilerApi` 与 `cudaProfilerStart` / `cudaProfilerStop` 跳过预热只抓稳态窗口[[30]](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)，逐项核对同步空隙、拷贝重叠与发射缝隙。

## 第 10 章 · PyTorch 中的 CUDA 概念

PyTorch 把前几章的底层机制全部映射成了框架开关[[28]](https://docs.pytorch.org/docs/2.15/notes/cuda.html)：

- **默认异步与隐式同步**：GPU 算子默认入队即返回；计时必须先调用 `torch.cuda.synchronize()` 或使用 `torch.cuda.Event`（直接用 `time.time()` 包 GPU 代码量到的只是 Python 发射耗时，真实耗时常被算到后面的 `.item()` 上）。训练循环中 `.item()`、打印 loss、用 GPU 张量做 `if` 判断都会触发 D2H 自动同步，应降低到每 $`N`$ 步执行一次。
- **pinned 内存与 `non_blocking=True`**：`DataLoader(..., pin_memory=True)` 复用一组页锁定缓冲，再配 `.to(device, non_blocking=True)` 才能实现 H2D 与计算重叠。pinned 内存过多会在内存紧张时造成严重问题，且单次 `pin_memory()` 代价昂贵，因此必须池化复用而非每 batch 临时锁页。
- **DDP 梯度分桶重叠**：DDP Reducer 按 `bucket_cap_mb` 把参数梯度分桶，一桶就绪即发起异步 all-reduce，与反向传播后续层重叠[[31]](https://docs.pytorch.org/docs/2.15/notes/ddp.html)。桶太大则首轮通信启动晚，桶太小则固定通信开销占比升高。
- **CUDA Graph 与 `torch.compile`**：`torch.cuda.graph` 用流捕获固化指针地址、跳过 Python / C++ / CUDA 驱动逐层分发开销；`torch.compile(mode="reduce-overhead")` 自动启用它（代价是缓存额外工作区显存）[[26]](https://docs.pytorch.org/docs/2.9/generated/torch.compile.html)[[28]](https://docs.pytorch.org/docs/2.15/notes/cuda.html)。
- **缓存分配器与 `nvidia-smi`**：PyTorch 缓存分配器释放张量时不做设备同步，空闲显存保留在分配器池内，所以 `nvidia-smi` 仍显示已用；看张量真实占用用 `memory_allocated()` / `max_memory_allocated()`，看分配器池总量用 `memory_reserved()` / `max_memory_reserved()`。`empty_cache()` 只把空闲缓存还给其他进程，不能增加 PyTorch 自己可用的显存，不要在训练循环里调用[[28]](https://docs.pytorch.org/docs/2.15/notes/cuda.html)。

## 第 11 章 · 上线前核对清单、代码练习与自测

### 📌 核对清单

| 检查项 | 怎样查 | 通过的标志 |
|---|---|---|
| 计时方法正确 | 计时前后同步，或用 CUDA event / `torch.cuda.Event`（第 6、10 章） | 换实现后计时随之变化，不会全算到后面某个 `.item()` 上 |
| 网格铺满全卡 | 块数和 SM 数对照，`ncu` 看波数（第 3、4 章） | 波数是整数或在几十以上，尾巴占比可以忽略 |
| 训练循环里没有多余同步 | 搜 `.item()`、打印 loss、用 GPU 张量做 `if` 判断（第 10 章） | 这类操作每 $`N`$ 步才做一次 |
| 拷贝藏在计算后面 | 核对重叠三前提：并发拷贝、非默认 stream、pinned 内存（第 7 章） | `nsys` 时间线上拷贝和 kernel 在时间上交叠 |
| 短 kernel 的提交开销可控 | `nsys` 看 kernel 之间的空隙，先删同步再考虑 CUDA Graph（第 8 章） | 空隙收窄，每步时间下降 |
| fatbin 覆盖要部署的卡 | `cuobjdump --list-elf` 看 fatbin 里的 cubin（第 5 章） | 每种目标卡都有 cubin，另带一份最低目标的 PTX |
| 错误检查到位 | launch 后查 `cudaGetLastError`，开发期跑 `compute-sanitizer`（第 9 章） | 报错落在真正出错的那一行 |

### 代码练习

在 [`../03-cuda/`](../03-cuda/) 目录下运行全部 8 项单元测试和 5 个模拟器子命令（纯 Python，无需 GPU）：

```bash
cd ../03-cuda
python3 test_launch.py
python3 sim_launch.py grid --n 1000000 --block 256 --sms 132
python3 sim_launch.py index --bx 4 --by 2 --tx 8 --ty 4
python3 sim_launch.py xfer --mib 256
python3 sim_launch.py overlap
python3 sim_launch.py launch
```

建议动手修改以下参数并观察变化：

1. 把 `grid` 的 `--n` 从 `1000000` 改成 `1081344`（正好 4224 块、4 个整波），对比末波利用率如何从 70.0% 跃升到 100.0%。
2. 运行 `overlap` 对照 C1060 单引擎下 V1（3.00）与 V2（2.00）、C2050 下 V1（1.50）与 V2（2.25），以及 Hyper-Q 下两者如何收敛到理论下限 $`1 + 2/N = 1.50`$。
3. 运行 `test_launch.py`，确认全部 8/8 测试通过。

### 自测题

**1. kernel launch 立即返回，这时 GPU 在做什么？**

**答**：launch 只是把任务排进 stream，主机拿回控制权时 GPU 可能还在执行前面排队的任务。需要结果时要同步，或者等一个 event。PyTorch 的 GPU 操作同样默认异步[[28]](https://docs.pytorch.org/docs/2.15/notes/cuda.html)。

**2. 写了多个 stream，时间线上拷贝和 kernel 还是一个接一个，先查什么？**

**答**：查重叠三前提：设备支持并发拷贝和执行，kernel 和拷贝在不同的非默认 stream 里，主机内存是 pinned 的[[6]](https://developer.nvidia.com/blog/how-overlap-data-transfers-cuda-cc/)。默认 stream 会和设备上所有其他阻塞 stream 同步，中间夹一个落到默认 stream 的操作就会打断重叠。

**3. 只编了 `sm_80` 的 cubin、没带 PTX，程序在 H100 上会怎样？**

**答**：跑不起来。cubin 不跨主版本，8.x 的 cubin 不能在计算能力 9.0 的卡上加载[[19]](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/cuda-platform.html)；没有 PTX，驱动也无从 JIT。带一份 `compute_80` 的 PTX，就能在更高的计算能力上 JIT 运行，代价是首次加载变慢。

**4. Gray 的实验里，CUDA Graph 的建图成本多少步回本？**

**答**：50 步。每步 20 个 kernel，每个 kernel 从 3.8 µs 降到 3.4 µs，每步省 $`20 \times 0.4 = 8\;\mu\text{s}`$；建图约 400 µs[[8]](https://developer.nvidia.com/blog/cuda-graphs/)，$`400 / 8 = 50`$ 步。形状频繁变化、每次都要重建时就划不来。

**5. 为什么不该在每个 kernel 后都同步？**

**答**：同步让主机等 GPU 把前面的工作做完，下一个 kernel 要等主机重新提交，GPU 在两次提交之间空着。Gray 的 V100 实验里，2.9 µs 的 kernel 每次都同步时含开销 9.6 µs，开销占 69.8%；每步只同步一次时降到 3.8 µs（23.7%）。

**6. pinned 内存快多少，代价是什么？**

**答**：Harris 在 PCIe Gen2 老平台上测得 pinned 5.77 GB/s、可分页 2.31 GB/s，快 2.50 倍[[7]](https://developer.nvidia.com/blog/how-optimize-data-transfers-cuda-cc/)；新平台绝对值需用 `bandwidthTest` 重测。代价是 pinned 内存不可换出、过多锁页会拖垮宿主机内存且分配开销大[[28]](https://docs.pytorch.org/docs/2.15/notes/cuda.html)，因此必须池化复用。

### 下一步

本篇消掉了主机侧的同步点、未重叠拷贝与发射开销。用 `nsys` 确认时间线上不再有空隙后，瓶颈回到 kernel 内部等显存数据的 $`W_{\text{mem}}`$：下一篇 [GPU-04｜硬件｜访存与归约：合并访存、共享内存与 warp 归约](./04-memory.md) 讲如何把单次搬运压到 4 个 sector、消除共享内存 bank 冲突，并用归约与融合逼近拷贝带宽。

## 参考文献

按正文首次引用顺序编号，资料截至 2026 年 11 月中。

[1] NVIDIA. CUDA Programming Guide, Asynchronous Execution (2026) [docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html)

[2] NVIDIA. CUDA Runtime API, API Synchronization Behavior (2026) [docs.nvidia.com/cuda/cuda-runtime-api/api-sync-behavior.html](https://docs.nvidia.com/cuda/cuda-runtime-api/api-sync-behavior.html)

[3] Nickolls et al. Scalable Parallel Programming with CUDA. ACM Queue (2008) [dl.acm.org/doi/10.1145/1365490.1365500](https://dl.acm.org/doi/10.1145/1365490.1365500)

[4] NVIDIA. CUDA Programming Guide, Programming Model (2026) [docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html)

[5] Harris. An Even Easier Introduction to CUDA (Updated). NVIDIA Technical Blog (2025) [developer.nvidia.com/blog/even-easier-introduction-cuda/](https://developer.nvidia.com/blog/even-easier-introduction-cuda/)

[6] Harris. How to Overlap Data Transfers in CUDA C/C++. NVIDIA Technical Blog (2012) [developer.nvidia.com/blog/how-overlap-data-transfers-cuda-cc/](https://developer.nvidia.com/blog/how-overlap-data-transfers-cuda-cc/)

[7] Harris. How to Optimize Data Transfers in CUDA C/C++. NVIDIA Technical Blog (2012) [developer.nvidia.com/blog/how-optimize-data-transfers-cuda-cc/](https://developer.nvidia.com/blog/how-optimize-data-transfers-cuda-cc/)

[8] Gray. Getting Started with CUDA Graphs. NVIDIA Technical Blog (2019) [developer.nvidia.com/blog/cuda-graphs/](https://developer.nvidia.com/blog/cuda-graphs/)

[9] Wikipedia. PCI Express, comparison table (2026) [en.wikipedia.org/wiki/PCI_Express](https://en.wikipedia.org/wiki/PCI_Express)

[10] NVIDIA. CUDA Programming Guide, Compute Capabilities (2026) [docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html)

[11] NVIDIA. CUDA C++ Best Practices Guide (2026) [docs.nvidia.com/cuda/cuda-c-best-practices-guide/](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)

[12] NVIDIA. Hopper Tuning Guide (2026) [docs.nvidia.com/cuda/hopper-tuning-guide/](https://docs.nvidia.com/cuda/hopper-tuning-guide/)

[13] NVIDIA. CUDA Runtime API, Occupancy (2026) [docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__OCCUPANCY.html](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__OCCUPANCY.html)

[14] Harris. CUDA Pro Tip: Write Flexible Kernels with Grid-Stride Loops. NVIDIA Technical Blog (2013) [developer.nvidia.com/blog/cuda-pro-tip-write-flexible-kernels-grid-stride-loops/](https://developer.nvidia.com/blog/cuda-pro-tip-write-flexible-kernels-grid-stride-loops/)

[15] NVIDIA. Nsight Compute Profiling Guide (2026) [docs.nvidia.com/nsight-compute/ProfilingGuide/index.html](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)

[16] NVIDIA. Matrix Multiplication Background User's Guide (2023) [docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html)

[17] NVIDIA. NVCC Compiler Driver 文档 (2026) [docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html)

[18] NVIDIA. Parallel Thread Execution ISA (2026) [docs.nvidia.com/cuda/parallel-thread-execution/index.html](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)

[19] NVIDIA. CUDA Programming Guide, CUDA Platform (2026) [docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/cuda-platform.html](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/cuda-platform.html)

[20] NVIDIA. CUDA GPU Compute Capability (2026) [developer.nvidia.com/cuda-gpus](https://developer.nvidia.com/cuda-gpus)

[21] NVIDIA. CUDA Programming Guide, Lazy Loading (2026) [docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/lazy-loading.html](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/lazy-loading.html)

[22] Harris. GPU Pro Tip: CUDA 7 Streams Simplify Concurrency. NVIDIA Technical Blog (2015) [developer.nvidia.com/blog/gpu-pro-tip-cuda-7-streams-simplify-concurrency/](https://developer.nvidia.com/blog/gpu-pro-tip-cuda-7-streams-simplify-concurrency/)

[23] NVIDIA. CUDA Runtime API, Event Management (2026) [docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__EVENT.html](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__EVENT.html)

[24] NVIDIA. CUDA Programming Guide, CUDA Graphs (2026) [docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html)

[25] PyTorch Blog. Accelerating PyTorch with CUDA Graphs (2021) [pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/](https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/)

[26] PyTorch. torch.compile API Reference (2.9) [docs.pytorch.org/docs/2.9/generated/torch.compile.html](https://docs.pytorch.org/docs/2.9/generated/torch.compile.html)

[27] NVIDIA. CUDA Programming Guide, Intro to CUDA C++ (2026) [docs.nvidia.com/cuda/cuda-programming-guide/02-basics/intro-to-cuda-cpp.html](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/intro-to-cuda-cpp.html)

[28] PyTorch. CUDA semantics (2026) [docs.pytorch.org/docs/2.15/notes/cuda.html](https://docs.pytorch.org/docs/2.15/notes/cuda.html)

[29] NVIDIA. Compute Sanitizer 文档 (2026) [docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html)

[30] NVIDIA. Nsight Systems User Guide (2026) [docs.nvidia.com/nsight-systems/UserGuide/index.html](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)

[31] PyTorch. Distributed Data Parallel 设计说明 (2026) [docs.pytorch.org/docs/2.15/notes/ddp.html](https://docs.pytorch.org/docs/2.15/notes/ddp.html)

---

[在 Colab 里跑本章 CPU 练习](https://colab.research.google.com/github/zyaochen/zero-to-gpu/blob/main/colab/03-cuda.ipynb) · 上一章：[GPU-02｜硬件｜性能账本：Roofline、算术强度与三类瓶颈](./02-ledger.md) · [目录](./README.md) · 下一章：[GPU-04｜硬件｜访存与归约：合并访存、共享内存与 warp 归约](./04-memory.md)
