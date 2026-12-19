# GPU-15｜单机｜PyTorch 运行时

> 🎯 **这篇文档解决什么问题**：同样的模型和 GPU，有的代码让 GPU 一直忙，有的让 GPU 一半时间在等。差别常常出在 PyTorch 运行时，核本身反倒相同：CPU 怎样把工作排进队列、哪里在同步、拷贝和计算是否重叠、每个核的发射成本有多高。本篇按 PyTorch 的 CUDA semantics 文档、`torch.compile` 文档、PyTorch 2 论文和 NVIDIA 的 CUDA Graphs 资料，讲清异步执行、同步点、多流、CUDA Graphs 和 `torch.compile` 各自解决什么问题，收益从哪里来，以及怎样测得准。

**使用方式**：第 1、2 章讲异步执行、同步点和发射开销。第 3 章讲多流和拷贝。第 4 章讲 CUDA Graphs。第 5 到 7 章讲 `torch.compile`：流水线、graph break 与重编译、收益来源。第 8 章讲测量，第 9 章讲怎么选，第 10 章给上线前清单、代码练习和自测。

**代码**：配套目录 [`../15-runtime/`](../15-runtime/) 包含 [`sim_launch.py`](../15-runtime/sim_launch.py)（eager、CUDA Graph 与算子融合三套发射时间账）、[`sim_compile.py`](../15-runtime/sim_compile.py)（Inductor 融合前后的发射次数、HBM 读写字节与访存耗时账单）、[`sim_streams.py`](../15-runtime/sim_streams.py)（含填充与排空开销的三段多流流水线模型）、[`test_runtime.py`](../15-runtime/test_runtime.py)（7 条单元测试，纯 Python 标准库可跑），以及需要 PyTorch 的只读体检脚本 [`check_runtime.py`](../15-runtime/check_runtime.py) 和真卡基准脚本 [`gpu_runtime.py`](../15-runtime/gpu_runtime.py)。

**主线位置**：GPU-00（[GPU-00｜索引｜从 0 开始 GPU 优化：路线、章节与练习](./README.md)）建立了时间账 $`T = T_{\text{compute}} + W_{\text{mem}} + W_{\text{host}} + W_{\text{comm}} + W_{\text{idle}}`$。GPU-14（[GPU-14｜单机｜性能分析与 Profiling](./14-profiling.md)）给出了测这本账的工具。本篇处理 $`W_{\text{host}}`$ 里由 PyTorch 运行时产生的部分：同步、发射和串行拷贝，并用算子融合同步削减 $`W_{\text{mem}}`$。单卡运行时理顺之后，下一步是对一整台机器做验收，交给 GPU-16（[GPU-16｜单机｜单机验收与调优](./16-node-burnin.md)）。

## 导读：先给结论

- **CPU 只负责排队**。GPU 操作默认异步，不同步就计时只量到排队时间；调试报错行号用 `CUDA_LAUNCH_BLOCKING=1`（第 1 章）[[1]](https://docs.pytorch.org/docs/main/notes/cuda.html)。
- **GPU 等 CPU 有两种原因**。同步点清空队列；短核的发射追不上执行，V100 上 2.9 µs 的核逐个同步时每个花 9.6 µs（第 2 章）[[2]](https://developer.nvidia.com/blog/cuda-graphs/)[[3]](https://docs.pytorch.org/docs/main/generated/torch.cuda.set_sync_debug_mode.html)。
- **多流的正确性靠用户**。`wait_stream` 管执行先后，`record_stream` 防止显存被提前复用；先 `pin_memory()` 再拷可能比直接拷更慢（第 3 章）[[1]](https://docs.pytorch.org/docs/main/notes/cuda.html)[[4]](https://docs.pytorch.org/tutorials/intermediate/pinmem_nonblock.html)。
- **CUDA Graphs 录一次、重放多次**。重放跳过 Python、C++ 和驱动分派开销；但 CPU 逻辑和动态形状不会报错，只会悄悄算错（第 4 章）[[1]](https://docs.pytorch.org/docs/main/notes/cuda.html)。
- **`torch.compile` 分三层**。TorchDynamo 抓图、AOTAutograd 切前后向、TorchInductor 生成 Triton；A100 上 180 多个模型几何平均推理加速 2.27×、训练 1.41×（第 5 章）[[5]](https://pytorch.org/assets/pytorch2-2.pdf)。
- **编译收益漏在断图和重编译**。依赖张量值的分支和 `.item()` 会断图；guard 失败就重编译，超过上限悄悄退回 eager（第 6 章）[[6]](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/torch.compiler_troubleshooting.html)。
- **编译收益的主体是融合和内联**。两项同时去掉时推理跌到 0.80×、训练 0.59×；仅去掉 CUDA Graphs 推理只少 0.10（第 7 章）[[5]](https://pytorch.org/assets/pytorch2-2.pdf)。

![GPU 等 CPU：同步、拷贝、发射三个来源，各有对策](assets/15-runtime/fig-01.svg)

**与系列其他文档的分工**：GPU-03（[GPU-03｜硬件｜CUDA 编程模型：线程层级、stream 与编译链](./03-cuda.md)）讲 CUDA 的 stream 和编译链，本篇讲 PyTorch 怎样封装和使用它们。GPU-07（[GPU-07｜硬件｜Triton、CUTLASS 与 CuTe DSL](./07-dsl.md)）讲 Triton，Inductor 生成的 GPU 代码正是 Triton 核。GPU-10（[GPU-10｜系统｜显存管理](./10-memory-mgmt.md)）讲缓存分配器，`record_stream` 的必要性源自那里。GPU-11（[GPU-11｜系统｜PCIe、NUMA 与 GPUDirect](./11-pcie-gdr.md)）讲 pinned 内存和 PCIe 物理链路。GPU-14（[GPU-14｜单机｜性能分析与 Profiling](./14-profiling.md)）讲 `nsys`/`ncu`，本篇每项改造都要用它对照验证。

## 第 1 章 异步执行：CPU 只负责排队

GPU-14 给出了看时间线的工具。打开一份真实训练的 `nsys` 报告，很多空隙并不出在 GPU 算得慢，而是出在 PyTorch 运行时：Python 逐行解释、框架分派算子、驱动把 kernel 塞进命令队列。理顺这条路径，先要抓住 PyTorch 的默认执行模型——**CPU 只负责入队就立刻返回**。

### 入队就返回与完整分派链路

PyTorch CUDA semantics 文档明确说明：GPU 操作默认是异步的，调用一个 GPU 算子只是把任务排进目标设备的队列，调用返回时 GPU 未必已经开始执行[[1]](https://docs.pytorch.org/docs/main/notes/cuda.html)。在 CPU 侧，每一次 eager 算子调用都要依次走完四段链路：先由 Python 完成字节码解释与参数解包，再交 C++ Dispatcher 按设备与 Autograd 分派键查表路由，接着由 ATen 算子包装层检查张量形状、步长并向缓存分配器申请输出显存，最后调用 `cudaLaunchKernel` 把启动描述符压进 CUDA stream 队列。整条链路走完，CPU 立刻返回执行下一行 Python，GPU 则从队列头部依次取出 kernel 异步执行。

之所以日常写代码感觉不到异步，靠的是两条默认保证：同一设备同一流内严格按入队顺序执行；CPU 与 GPU 之间、不同 GPU 之间搬数据时，PyTorch 默认插入必要同步[[1]](https://docs.pytorch.org/docs/main/notes/cuda.html)。只要 CPU 排队跑在 GPU 执行前面，两者就能完全重叠；一旦某一段 CPU 链路变慢（例如小算子太多、Python 循环太碎）或触发同步，GPU 队列立刻见底，空白就记进时间账的 $`W_{\text{host}}`$。

异步同时带来两个极易踩坑的副作用[[1]](https://docs.pytorch.org/docs/main/notes/cuda.html)：
1. **报错栈滞后**：设备端越界或非法指令通常在后续某个同步点才暴露，Python 回溯指向的并不是真正肇事的那一行。排查 bug 时临时加 `CUDA_LAUNCH_BLOCKING=1` 强制每次发射都同步等待，即可把异常精准定格在出问题的那一行（也可以在编译或调试镜像里配合 `TORCH_USE_CUDA_DSA=1` 开启设备端断言定位越界索引；调试完务必关闭，否则性能骤降）。
2. **不同步的计时完全失真**：用 `time.time()` 直接包住 `model(x)`，测到的只是 CPU 往队列塞任务的时间——队列未满时短得离谱，队列顶满后 CPU 被迫反压等待，结果忽长忽短。正确计时必须用 `torch.cuda.Event(enable_timing=True)` 或在计时首尾显式 `torch.cuda.synchronize()`（见第 8 章基准代码）。

![异步执行：CPU 排队就返回，不同步的计时只量到排队](assets/15-runtime/fig-02.svg)

## 第 2 章 同步点和发射开销：GPU 在等 CPU

异步重叠的前提是“CPU 始终跑在 GPU 前头”。打破这个前提的原因只有两类：一类是代码里混进了**同步点**强行清空队列，另一类是每个核太短、CPU **发射追不上执行**。

### 隐式同步点：把流水线一刀切断

凡是需要把 GPU 里的数值拉回 CPU 的操作都会触发同步，典型包括 `.item()`、`.cpu()`、打印 GPU 张量、用张量布尔值做 Python `if` 分支，以及 `nonzero()` 等依赖运行期数据结果的算子。训练循环里最常见的反模式是每一步都调用 `loss.item()` 打日志：每次调用都会逼着 CPU 死等 GPU 把之前排好的全部 kernel 跑空，时间线上每步末尾立刻出现一道明显的空白缝。正确做法是把 loss 留在 GPU 上做张量累加，每隔 N 步再取一次，或只在真正写日志的步读取。

扫描代码里隐藏的同步点，可以打开 PyTorch 提供的实验开关 `torch.cuda.set_sync_debug_mode("warn")`（或 `"error"`，等价于 1 / 2）[[3]](https://docs.pytorch.org/docs/main/generated/torch.cuda.set_sync_debug_mode.html)——它虽不能捕获 100% 的同步路径，但足以在测试步里把绝大多数误写的 `.item()` 和隐式拷贝揪出来。

### 发射开销：微核队列里的气泡账

即使一行同步都没有，只要单个 kernel 执行时间 $`t_k`$ 小于 CPU 两次发射的间隔 $`t_{\text{launch}}`$，GPU 上就会在相邻核之间反复出现气泡。在无重叠的 $`N`$ 个短核序列下，墙钟耗时为：

$$T_{\text{eager}} = N t_k + (N - 1)\max(0,\; t_{\text{launch}} - t_k)$$

NVIDIA CUDA Graphs 博客在 V100（CUDA 10.1）上实测了一个 2.9 µs 的短核：逐个同步发射时每个核平均耗到 **9.6 µs**（多出 6.7 µs，超过核本身两倍）；去掉逐个同步让发射重叠后降到 **3.8 µs**；改用 CUDA Graph 整图重放后压到 **3.4 µs**[[2]](https://developer.nvidia.com/blog/cuda-graphs/)。这还只是纯 C++ CUDA 层开销，PyTorch 之上还有 Python 解释、dispatcher 路由和张量元数据检查。在强扩展到成百上千张卡或小 batch 推理时，每个算子落在 GPU 上只剩几微秒，发射气泡很容易吃掉一半以上的步时间[[7]](https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/)。

![2.9 µs 的短核：逐个同步时每个 9.6 µs](assets/15-runtime/fig-03.svg)

## 第 3 章 流、事件和拷贝：让搬运和计算重叠

同一个 CUDA 流内的操作严格串行：H2D 拷贝、SM 计算、D2H 拷贝首尾相接，硬件上的复制引擎和计算引擎互相干等。把它们拆到独立流上构成三段流水线，设每批 H2D、计算、D2H 耗时分别为 $`t_{\text{H2D}}`$、$`t_{\text{comp}}`$、$`t_{\text{D2H}}`$，共 $`N`$ 批，则计入流水线填充与排空后的精确总墙钟时间为：

$$T_{\text{pipe}} = (t_{\text{H2D}} + t_{\text{comp}} + t_{\text{D2H}}) + (N - 1)\max(t_{\text{H2D}}, t_{\text{comp}}, t_{\text{D2H}})$$

当三段均衡（均为 $`t_{\text{stage}}`$）时，$`T_{\text{pipe}} = (N + 2)t_{\text{stage}}`$，比纯串行 $`3N t_{\text{stage}}`$ 在大 $`N`$ 下逼近 3× 加速，但小 $`N`$ 下填充和排空多出的 $`2 t_{\text{stage}}`$ 不能忽略。同时，整条流水线的稳态吞吐由三段中最慢的那一段 $`\max(t_{\text{H2D}}, t_{\text{comp}}, t_{\text{D2H}})`$ 封顶：如果 H2D 或 D2H 耗时反超计算（例如没开 `pin_memory` 或把大张量频繁拷回主机），就算建了三条流，SM 利用率 $`N t_{\text{comp}} / T_{\text{pipe}}`$ 仍会迅速下滑——可以用 [`sim_streams.py`](../15-runtime/sim_streams.py) `utilization` 子命令扫描不同三段比例下的 SM 占比。

### `wait_stream` 与 `record_stream` 缺一不可

PyTorch 里每个设备默认只有一个默认流（Legacy Default Stream）；只有通过 `torch.cuda.Stream()` 创建非默认流，复制引擎与计算引擎才具备并发执行的可能。值得注意的是，`stream_b.wait_stream(stream_a)` 以及 `stream_b.wait_event(event)` 都是**纯设备端异步等待**——CPU 把等待指令压进流队列就立刻返回，完全不会阻塞主机线程，这和会冻住整个 CPU 线程的 `torch.cuda.synchronize()` 有本质区别。

一旦离开默认流，**多流执行的先后顺序和显存生命周期安全完全由用户负责**[[1]](https://docs.pytorch.org/docs/main/notes/cuda.html)。假设在 `copy_stream` 上异步把数据拷到张量 `x`，再切回 `compute_stream` 计算 `y = model(x)`，必须成对做好两件事[[1]](https://docs.pytorch.org/docs/main/notes/cuda.html)：
- **`compute_stream.wait_stream(copy_stream)`**：在 GPU 侧建立事件依赖，保证 `x` 拷完后才开算（切忌建流后立刻同步或过早等待，否则并行直接退化为串行）；
- **`x.record_stream(compute_stream)`**：向 PyTorch 缓存分配器（GPU-10）登记 `x` 在 `compute_stream` 上仍会被读取——若漏掉这句，只要 `copy_stream` 推进过去且 Python 释放了 `x` 的局部引用，分配器就可能把 `x` 的显存块复用给下一批拷贝，悄无声息地把正在算的数据盖花，造成极难复现的随机数值错误。

反向传播时，PyTorch 自动把每个反向算子调度到对应前向算子所用的流上执行，沿用前向并发结构[[1]](https://docs.pytorch.org/docs/main/notes/cuda.html)。如果前向把某分支丢进了辅助流，记得在合流处显式同步该流，避免反向或下一步参数更新读到尚未写完的梯度。

```python
# 多流异步预取最小正确写法：wait_stream 管先后，record_stream 护显存
copy_stream = torch.cuda.Stream()
with torch.cuda.stream(copy_stream):
    next_x = host_batch.to("cuda", non_blocking=True)

cur_stream = torch.cuda.current_stream()
cur_stream.wait_stream(copy_stream)       # 等拷贝完成再算
next_x.record_stream(cur_stream)          # 防止缓存分配器在计算结束前复用显存
out = model(next_x)
```

用 [`../15-runtime/sim_streams.py`](../15-runtime/sim_streams.py) 验证 10 批均衡三段（各 200 µs）计入填充与排空后的加速比与 SM 利用率：

```bash
python3 ../15-runtime/sim_streams.py compare
```

```text
Scenario: H2D=200 us, compute=200 us, D2H=200 us, 10 batches

Serial execution:        Total wall clock: 6000 us  (Per-batch cycle: 600 us)
Three-stream pipeline:   Total wall clock: 2400 us  (Bottleneck: 200 us/batch, SM utilization: 83.3%)
Speedup (serial / pipeline): 2.50x
Bottleneck: Balanced (H2D = Compute = D2H = 200 us)
```

### `pin_memory` 与 `non_blocking` 的两个注意事项

从 pinned 内存出发的 H2D 拷贝速度更高，DataLoader 应直接配 `pin_memory=True` 复用常驻页锁定缓冲[[1]](https://docs.pytorch.org/docs/main/notes/cuda.html)。但 PyTorch 官方专题教程特别提醒两件事[[4]](https://docs.pytorch.org/tutorials/intermediate/pinmem_nonblock.html)：一是**不要在热循环里对普通张量现调 `x.pin_memory().to("cuda", non_blocking=True)`**，临时锁页的开销极高，往往比直接 `to("cuda")` 还慢一倍，通常直接 `to("cuda", non_blocking=True)` 吞吐就很好；二是 H2D 方向 `non_blocking=True` 对后续同流 GPU 算子是安全的，但 **D2H 方向在 CPU 读取目标张量之前必须显式同步**，否则会读到半截旧数据。

![多流：拷贝和计算重叠，正确性靠用户维护](assets/15-runtime/fig-04.svg)

## 第 4 章 CUDA Graphs：录一次，重放多次

第 2 章看到短核序列会被 CPU 发射气泡拖垮。CUDA Graphs 用“流捕获 + 整图重放”一把切掉逐核发射成本：在捕获状态下，发往该流（及其依赖流）的所有 kernel 和参数不会立刻执行，而是记录成一张静态依赖图；之后每次 `replay()` 只需一次 `cudaGraphLaunch`，彻底绕过 Python、PyTorch C++ 分派和 CUDA 驱动逐核提交开销[[1]](https://docs.pytorch.org/docs/main/notes/cuda.html)。在 MLPerf Training v1.0 强扩展测试里，CUDA Graphs 为 272 卡 Mask R-CNN 带来 1.70× 加速、为 4096 卡 BERT 带来 1.12× 加速[[7]](https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/)。

### 正确录制流程、显存池复用与静态地址约定

PyTorch 提供 `torch.cuda.CUDAGraph` 以及 `torch.cuda.graph`、`torch.cuda.make_graphed_callables` 两个封装（API 标注为 beta）[[1]](https://docs.pytorch.org/docs/main/notes/cuda.html)。捕获前必须先在**旁路流**上跑几步 eager 热身（初始化 cuBLAS/cuDNN 句柄与缓存分配器），捕获后因为图里写死了所有输入和输出张量的显存指针，新批次必须 `copy_()` 进固定的 `static_x`，重放后再从 `static_y` 读结果[[1]](https://docs.pytorch.org/docs/main/notes/cuda.html)。在推理服务中若需要为不同 batch size（例如 1、2、4、8、16）各录一张图，建议把同一个 `pool = torch.cuda.graph_pool_handle()` 传给所有 `torch.cuda.graph(g, pool=pool)`，让这些互斥执行的图共享中间激活显存池，避免显存按图数量线性膨胀。

```python
static_x = torch.randn(N, D, device="cuda")
s = torch.cuda.Stream()
s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):                    # 1. 旁路流上热身
    for _ in range(3):
        _ = model(static_x)
torch.cuda.current_stream().wait_stream(s)

g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):                     # 2. 捕获整段计算图
    static_y = model(static_x)

for batch in loader:
    static_x.copy_(batch)                     # 3. 写入固定地址并整图重放
    g.replay()
    use(static_y)
```

用 [`../15-runtime/sim_launch.py`](../15-runtime/sim_launch.py) 在统一 101 步口径下（2000 个 1 µs 微核、5 µs 发射间隔）对比 eager、CUDA Graph（1 次录制 + 100 次重放）和融合单核：

```bash
python3 ../15-runtime/sim_launch.py compare
```

```text
Three regimes: eager vs CUDA Graph vs fusion (101 total steps)
Scenario: 2000 kernels × 1 us each, 5 us launch interval

Eager execution (101 steps):                         Wall clock: 1009596 us (Bubbles: 80.0%)
CUDA Graph (1 record + 100 replays = 101 steps):     Total:       210096 us (Speedup vs eager: 4.81x)
Fusion (compiled into 1 kernel, 101 steps):          Total:       141905 us (Speedup vs eager: 7.11x)
```

### 静默算错比直接报错更危险

CUDA Graph 的限制分两档[[1]](https://docs.pytorch.org/docs/main/notes/cuda.html)：
- **会报错拦截的**：任何 CPU-GPU 同步操作（如 `.item()`）、普通动态控制流（除基于 GPU 数据的 `torch.cond()`）。
- **不报错却会悄悄算错的**：**纯 CPU 逻辑不会被录进图里**（例如在 `forward` 里累加 Python 计数器或按它改步长，重放时直接被跳过）；**动态形状不被允许**（图假定每次重放所有张量的 shape 与 stride 完全不变）。

把任何动态 CPU 逻辑或变长张量塞进 CUDA Graph，程序既不抛异常也不崩溃，只会输出错误结果。上线前务必把所有控制和统计移到图外，并与 eager 输出做逐项数值对齐。

![CUDA Graphs：录一次、重放多次，有的违规不会报错](assets/15-runtime/fig-05.svg)

## 第 5 章 `torch.compile`：从 Python 字节码到 Triton 核

CUDA Graphs 只砍掉了发射间隔，内核数量和每个内核来回读写 HBM 的字节数一个都没少。`torch.compile` 则在编译期把整串算子融合成更少的 Triton 内核，把中间结果留在寄存器和片上 SRAM 里，同时削减 $`W_{\text{host}}`$ 和 $`W_{\text{mem}}`$。

### 三层编译栈与 Guard 机制

PyTorch 2 论文（ASPLOS 2024）确立了三层分工[[5]](https://pytorch.org/assets/pytorch2-2.pdf)[[8]](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/torch.compiler_dynamo_overview.html)：
1. **TorchDynamo**：借助 CPython PEP 523 帧求值钩子，在字节码执行前安全地抽出 PyTorch 算子序列为 FX 计算图，把抓不到的 Python 片段平滑回退到解释器。这套设计让用户不必把模型代码重写成静态图 DSL，直接在原生 Python 上获得图级优化。
2. **AOTAutograd**：提前把前向图与反向图联合展开，并用 min-cut 分割算法切出最优的前向图与反向图。相比 eager 模式下为了反向传播把每个逐元素算子的中间激活都硬存进 HBM，min-cut 切分能自动识别“算起来极便宜、搬起来却很贵”的激活张量（例如 GELU、dropout mask 后的简单缩放或归一化中间值），选择在反向的融合 Triton 核里按需重算，既省显存容量又砍掉一轮 HBM 写读往返。
3. **TorchInductor**（默认后端 `backend="inductor"`[[9]](https://docs.pytorch.org/docs/main/generated/torch.compile.html)）：把 FX 图降级为循环级 IR，做算子融合、循环重排与访存合并，在 GPU 上生成融合后的 OpenAI Triton 内核，在 CPU 上生成 C++ / OpenMP 代码。

由于 Python 本身是动态语言，Dynamo / AOTAutograd / Inductor 三层都会在编译产物上挂载一组前置条件——**guard**[[5]](https://pytorch.org/assets/pytorch2-2.pdf)。后续每次调用先花微秒级时间校验 guard，命中则直接跑编译产物，不命中则重新抓图编译。在 NVIDIA A100 上横跨 180 多个真实模型的评测中，TorchInductor 相对 eager 取得**推理 2.27×、训练 1.41×** 的几何平均加速[[5]](https://pytorch.org/assets/pytorch2-2.pdf)。

### 四种编译模式的适用场景

`torch.compile(model, mode=...)` 提供四档预设[[9]](https://docs.pytorch.org/docs/main/generated/torch.compile.html)：
- **`default`**：平衡编译耗时与运行性能，不额外叠加 CUDA Graphs，最适合大 batch 训练；
- **`reduce-overhead`**：在 Inductor 融合之上自动套用 CUDA Graphs 压低 Python 发射开销，专为小 batch 推理和强扩展微核设计，代价是缓存工作区导致显存占用上升；
- **`max-autotune`**：花费更长首次编译时间，额外搜索更优的 GEMM/Triton 模板配置并启用 CUDA Graphs；
- **`max-autotune-no-cudagraphs`**：保留自动调优搜索，但不开 CUDA Graphs，兼顾显存预算或规避动态特性冲突。

![torch.compile 三层：抓图、切前后向、生成 Triton 核](assets/15-runtime/fig-06.svg)

## 第 6 章 graph break 和重编译：编译收益漏在哪里

把 `torch.compile` 当成“加上就能自动加速”的黑盒开关，最常遇到的结果是加了之后纹丝不动甚至更慢。根因几乎都落在两处漏点：**断图**（graph break）和**反复重编译**（recompilation）。

### graph break：把整图切回碎片

凡是依赖运行期张量数值的操作都会迫使 Dynamo 中断抓图、退回 Python 执行再开新图，包括数据相关控制流（`if x.sum() > 0:`、按张量值决定的循环）、直接读回标量或地址（`.item()`、`.data_ptr()`），以及非动态形状模式下的动态形状算子[[6]](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/torch.compiler_troubleshooting.html)[[8]](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/torch.compiler_dynamo_overview.html)。每次断图不仅意味着一次回到 Python 解释器的分派税，还会把相邻逐元素算子的融合边界硬生生劈断——原本能合成 1 个 Triton 核的链条被迫拆成两段，中间张量不得不重新落回 HBM 再读出。

排障只需两招：
- 用 `TORCH_LOGS="graph_breaks,recompiles" python train.py` 逐行打印每个断点的源码文件名、行号与原因，以及每次重编译触发的具体 guard 项（深查字节码与全部 guard 可用 `TORCH_LOGS="+dynamo,guards,bytecode"`）[[6]](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/torch.compiler_troubleshooting.html)[[8]](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/torch.compiler_dynamo_overview.html)；
- 用 `torch.where` 等张量算子替代数据相关分支，把 `.item()`、日志打印和指标统计挪出 `forward`；在核心模块上加 `fullgraph=True`[[9]](https://docs.pytorch.org/docs/main/generated/torch.compile.html) 放进 CI，一旦新提交引入断点直接报错拦截，不让性能悄悄退化。

### guard 失败与静默退回 eager

张量 guard 会校验对象类型、`dtype`、`device`、`requires_grad`、维数、每一维的 size 与 stride，以及函数捕获的外部 Python 全局或闭包变量[[8]](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/torch.compiler_dynamo_overview.html)。如果输入序列长度、batch size 或某个传入的 Python 标量超参每步都在变，guard 就会步步失败、反复触发重编译。

默认参数 `dynamic=None` 会在检测到首次形状变化后尝试生成更通用的动态形状内核[[9]](https://docs.pytorch.org/docs/main/generated/torch.compile.html)，但若变化过于频繁，达到 `torch._dynamo.config.recompile_limit`（官方示例默认为 8）上限后，Dynamo 会停止编译并**静默退回 eager 执行**（仅在 stderr 输出警告，程序不报错）[[6]](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/torch.compiler_troubleshooting.html)。对于变长序列或动态 batch，工程上最稳妥的办法有三条：一是把输入按常见长度分桶（padding/bucketing），把无限形状收束成几个固定档位；二是对已知变化的维度提前调用 `torch._dynamo.mark_dynamic(x, dim)` 或设 `dynamic=True`，避免先按静态编一遍再重编译；三是把随步变化的标量（如学习率、温度系数）封装成 0 维张量而不是 Python `float` 传入，彻底消除标量特化导致的重编译风暴。

![编译收益漏在两处：断图和重编译](assets/15-runtime/fig-07.svg)

## 第 7 章 收益来自哪里：融合、内联和 CUDA Graphs

`torch.compile` 把加速叠在一起，到底哪一项功劳最大？PyTorch 2 论文的表 4 在 NVIDIA A100（FP16 HuggingFace 模型集）上给出了精确的消融实验[[5]](https://pytorch.org/assets/pytorch2-2.pdf)：

| 去掉的优化项 | 推理加速（相对 eager） | 训练加速（相对 eager） |
|---|---|---|
| 无（全部打开） | 1.91× | 1.45× |
| 仅去掉 CUDA Graphs | 1.81×（−0.10） | 1.37×（−0.08） |
| 仅去掉融合（Fusion） | 1.68×（−0.23） | 1.27×（−0.18） |
| 仅去掉内联（Inlining） | 1.58×（−0.33） | 1.31×（−0.14） |
| 同时去掉融合与内联 | **0.80×（−1.11）** | **0.59×（−0.86）** |

结论一目了然：**融合与内联才是 `torch.compile` 收益的绝对主体**——两者一旦同时关闭，编译产物比原生 eager 还慢（0.80× / 0.59×）；而 CUDA Graphs 在常规模型集上只贡献了 0.10 / 0.08 的边际增量。原因就在 HBM 访存与发射两笔账的量级差上：

$$T_{\text{block}} = \frac{\text{Bytes}_{\text{HBM}}}{B_{\text{eff}}} + N_{\text{launch}} \cdot t_{\text{launch}} + t_{\text{guard}}$$

用 [`../15-runtime/sim_compile.py`](../15-runtime/sim_compile.py) 算一个典型大 batch 训练块（`batch=128, seq=1024, d=4096, ff=14336`，按 H100 SXM 3.35 TB/s[[10]](https://www.nvidia.com/en-us/data-center/h100/) 的 80% 即 2.68 TB/s 有效带宽计）：

```bash
python3 ../15-runtime/sim_compile.py typical --batch 128 --seq 1024 --d 4096 --ff 14336
```

```text
HBM effective bandwidth: 2.68 TB/s (80% of 3.35 TB/s H100 SXM nominal)
                            Eager     Compiled    Ratio
-------------------------------------------------------
Launches                        8            3     2.67x
HBM (MB)                  17824.1       6013.0     2.96x

Time (us):
  Memory                6650.8       2243.6     2.96x
  Launch overhead         40.0         15.0
  Guard check              0.0          2.0
  Total                 6690.8       2260.6     2.96x
```

大 batch 下，发射开销总共只有 40 µs vs 15 µs，而融合把 HBM 读写量从 17.8 GB 砍到 6.0 GB，访存耗时直降 4.4 ms，贡献了几乎全部 2.96× 加速。运行 `sim_compile.py sweep --seq 1024 --d 4096 --ff 14336` 跨 batch 扫描可以看到同一条清晰的物理分界：随着 batch 缩小、单核访存耗时退居几十微秒甚至几微秒，固定发射开销占比迅速抬头，这时 `mode="reduce-overhead"` 叠加 CUDA Graphs 才能打出可观收益；相反，在大 batch 训练里单核早已跑在毫秒级，盲目上 `reduce-overhead` 只会多占工作区显存、速度却和 `default` 几乎无差[[9]](https://docs.pytorch.org/docs/main/generated/torch.compile.html)。先拿 `nsys` 看清当前 batch 下到底是发射气泡占大头还是 HBM 读写占大头，再决定要不要开 CUDA Graphs，比凭直觉套模式稳得多。

![收益来自哪里：融合和内联是主体，CUDA Graphs 排在后面](assets/15-runtime/fig-08.svg)

## 第 8 章 测得准：热身、编译时间和同步

运行时优化的收益往往在 10%–50% 区间，基准脚本只要少写一行同步或把首次编译混进循环，测出来的结论就能完全颠倒。对比 eager、`torch.compile` 和 CUDA Graphs 必须严守四条铁律：

1. **同步后用 CUDA Event 计时**：排除 CPU 异步排队假象[[1]](https://docs.pytorch.org/docs/main/notes/cuda.html)。
2. **先热身再计时，编译耗时单记**：`torch.compile` 首次调用包含抓图与 Triton 编译，CUDA Graph 首次调用包含热身与录制；只跑一次就拿总耗时对比 eager 必然得出“编译更慢”的假结论。应先跑足热身步，再测稳态平均步时，同时把冷启动编译时间单独建账评估摊薄周期。
3. **固定输入形状**：确保对比区间内无 guard 失败和隐式重编译[[8]](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/torch.compiler_dynamo_overview.html)；评估变长负载时单独统计重编译次数。
4. **先核对数值再看速度**：每次开启多流、CUDA Graph 或编译模式，先用 `torch.testing.assert_close` 与 eager 输出对齐，防止静默算错[[1]](https://docs.pytorch.org/docs/main/notes/cuda.html)。

```python
import torch

def bench(fn, x, warmup=10, iters=50):
    # 1. 热身：消化 torch.compile 首次编译、CUDA Graph 捕获与缓存分配器预热
    for _ in range(warmup):
        out = fn(x)
    torch.cuda.synchronize()

    # 2. 用 CUDA Event 精确测量稳态 GPU 时间
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        out = fn(x)
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters, out  # 单位：ms/iter
```

除了报出毫秒数，每个候选方案还要抓一段 `nsys` 时间线（GPU-14），亲眼确认变快究竟来自核数减少（融合生效）、核间缝隙消失（CUDA Graph 生效）还是同步调用消失（第 2 章），避免被测量噪声误导。在评估冷启动成本时，还要顺手算一笔摊薄账：若 `torch.compile(mode="max-autotune")` 首次编译需要 2 分钟、每步省下 10 ms，跑 100 万步的长期训练当然物超所值，但只跑几百步的短评测试任务可能连编译时间都赚不回来——生产部署时建议打开持久化编译缓存（如设置 `TORCHINDUCTOR_CACHE_DIR`），把编译产物跨进程、跨重启复用起来，既保留稳态收益又压低拉起耗时。

![测得准的四条规则](assets/15-runtime/fig-09.svg)

## 第 9 章：eager、`torch.compile` 与 CUDA Graphs 的选型

这几种手段并不互斥——`mode="reduce-overhead"` 本身就是在 Inductor 融合外层再套 CUDA Graphs[[9]](https://docs.pytorch.org/docs/main/generated/torch.compile.html)，手写 CUDA Graph 也可以包住编译后的子模块。实际调优时切忌一口气把多流、CUDA Graph 和 `torch.compile` 全打开（出了速度异常或数值漂移根本无法归因），而是看着 `nsys` 时间线上最大的那块空白，**一次只加一项、每加一项先核对数值再复测时间**：

| 时间线上看到的现象 | 优先尝试 | 前提条件 |
|---|---|---|
| 每步末尾有明显空白，CPU 轨是同步调用 | 去掉 `.item()` 与 `.cpu()` 等同步点（第 2 章） | 日志和指标允许隔步或留在 GPU 累加 |
| H2D/D2H 拷贝与 SM 计算首尾串行 | 独立拷贝流 + `pin_memory=True` + `non_blocking=True`（第 3 章） | 跨流张量配对调用 `wait_stream` 与 `record_stream` |
| 满屏微核，核间密布细碎空隙 | CUDA Graphs 或 `torch.compile(mode="reduce-overhead")`（第 4、7 章） | 静态形状、无同步、无依赖重放的 CPU 逻辑 |
| 逐元素小核密集、HBM 读写量高 | `torch.compile(mode="default")`（第 5、7 章） | graph break 少、输入形状稳定或已分桶 |
| 开了编译收益不明显或反而变慢 | 查 `TORCH_LOGS="graph_breaks"` 与重编译日志（第 6 章） | 能重构热点路径里的动态分支或分桶形状 |

同时也要清楚**什么时候该安心留在 eager**，以及什么时候用局部捕获替代整网强录：开发和排障期应留在 eager（配合 `CUDA_LAUNCH_BLOCKING=1` 保留清晰栈信息[[1]](https://docs.pytorch.org/docs/main/notes/cuda.html)）；输入形状极度发散且无法分桶、反复重编译只会退回 eager 时[[6]](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/torch.compiler_troubleshooting.html)，不必强套编译；单核已经很长（如超大 GEMM 或 FlashAttention）、时间线上几乎没有空隙且逐元素占比极低时，运行时开销已不再是瓶颈，应转回 GPU-14 审视单核本身。如果模型只有外围预处理或采样带动态控制流、核心 Transformer 块本身是纯静态张量计算，不必整网硬录，用 `torch.cuda.make_graphed_callables` 只捕获中间的稳定模块即可既避开静默算错，又拿到主要发射收益。

![按时间线上的问题选方案，一次只加一项](assets/15-runtime/fig-10.svg)

## 第 10 章：上线前核对清单、代码练习与自测

### 核对清单

| 检查项 | 怎样查 | 通过的标志 |
|---|---|---|
| 计时方法可信 | CUDA Event 或首尾 `synchronize()`；排除热身和首次编译（第 1、8 章） | 多次复测方差小，与 `nsys` 步时一致 |
| 热点路径无隐式同步 | `torch.cuda.set_sync_debug_mode("warn")` 扫训推主循环（第 2 章） | 循环内无每步 `.item()` / `.cpu()` |
| 拷贝与计算真正重叠 | `nsys` 时间线；DataLoader 开 `pin_memory=True`（第 3 章） | 拷贝轨与计算轨在时间上重叠，无热循环临时 `pin_memory()` |
| 跨流显存安全 | 核对每个跨流张量的 `wait_stream` 与 `record_stream`（第 3 章） | 长跑多流数值与单流完全一致 |
| CUDA Graph 满足静态约束 | 检查无同步、无动态形状、无图内 CPU 状态更新（第 4 章） | 录图前后数值对齐且固定张量长期存活 |
| 无关键路径 graph break | `TORCH_LOGS="graph_breaks"`；关键模块设 `fullgraph=True`（第 6 章） | 热点前反向保持完整大图 |
| 无稳态重编译 | 检查重编译告警与 `recompile_limit`（第 6 章） | 稳态运行不再触发编译，未静默退回 eager |
| 编译模式与场景匹配 | 同输入对比 `default` 与 `reduce-overhead` 速度及显存（第 7 章） | 收益与显存增幅有实测数据留档 |
| 增量叠加、逐项归因 | 每次只启用一项运行时改动并留存时间线（第 9 章） | 每项改动均有独立加速比与数值验收记录 |

### 代码练习

进入 [`../15-runtime/`](../15-runtime/)，以下练习只需 Python 3.9+ 标准库即可直接运行（有 PyTorch + CUDA 的机器还可运行 `check_runtime.py` 与 `gpu_runtime.py` 做真卡复测）：

1. **量化发射气泡、CUDA Graph 摊薄与算子融合的三套时间账**：运行 `python3 sim_launch.py eager --kernels 2000 --kernel-us 1 --launch-us 5`、`python3 sim_launch.py graph --kernels 2000 --kernel-us 1 --launch-us 5` 与 `python3 sim_launch.py compare`，对比统一 101 步下 eager（80.0% 气泡）、CUDA Graph（4.81×）与融合单核（7.11×）的差异。
2. **核算 `torch.compile` 融合的发射与 HBM 两本账**：运行 `python3 sim_compile.py typical --batch 128 --seq 1024 --d 4096 --ff 14336` 和 `python3 sim_compile.py sweep --seq 1024 --d 4096 --ff 14336`，核对大 batch 下 HBM 访存耗时（从 6650.8 µs 降至 2243.6 µs）为何远超发射开销（从 40 µs 降至 15 µs）成为 2.96× 加速的决定项。
3. **验证含填充与排空开销的三段多流流水线**：运行 `python3 sim_streams.py compare`（10 批 × 各 200 µs，总耗时从 6000 µs 降至 2400 µs，加速 2.50×，SM 利用率 83.3%）和 `python3 sim_streams.py utilization`，观察三段占比变化如何决定整体瓶颈与 SM 利用率。
4. **跑通全部单元测试**：执行 `python3 test_runtime.py`，确认 `Test Results: 7/7 passed`（在带 GPU 的节点上可进一步执行 `python3 check_runtime.py` 与 `python3 gpu_runtime.py all` 验证真卡行为）。

### 自测题

**1. 为什么 `time.time()` 包住一次前向测不出模型的速度？应该怎样测？**

答：PyTorch 的 GPU 操作默认异步，CPU 把 kernel 排进队列就立即返回，不同步时 `time.time()` 测到的只是排队时间（队列未满时极短，队列满时混入部分执行时间）[[1]](https://docs.pytorch.org/docs/main/notes/cuda.html)。应先热身再在首尾调用 `torch.cuda.synchronize()`，或使用 `torch.cuda.Event(enable_timing=True)` 记录起止事件并同步后调用 `elapsed_time()`。

**2. 训练循环每一步都调用 `loss.item()`，时间线上会出现什么？怎样改？**

答：`.item()` 会强制把标量从 GPU 拷回 CPU 并触发同步，清空 GPU 命令队列，时间线上每步末尾都会出现一段 GPU 空白缝。改法是把 loss 留在 GPU 张量上累加，每隔 N 步才取回一次，并用 `torch.cuda.set_sync_debug_mode("warn")` 排查其他隐式同步[[3]](https://docs.pytorch.org/docs/main/generated/torch.cuda.set_sync_debug_mode.html)。

**3. 在新流上使用默认流生成的张量，为什么除了 `wait_stream` 还要 `record_stream`？**

答：`wait_stream` 只保证执行先后（新流等默认流写完再读），但 PyTorch 缓存分配器按分配流追踪显存生命周期；若不调用 `record_stream`，默认流一旦往前推进且 Python 释放引用，分配器就可能在新流读完之前把这块显存复用给新张量，造成静默数据覆盖[[1]](https://docs.pytorch.org/docs/main/notes/cuda.html)。

**4. CUDA Graph 录制的代码里有一个 Python 计数器在每步加一，重放时会怎样？会报错吗？**

答：不会报错，但**重放时计数器完全不会递增**。CUDA Graph 只捕获发往 GPU 流的设备操作，纯 CPU 逻辑不会被录进图里，重放时被静默跳过[[1]](https://docs.pytorch.org/docs/main/notes/cuda.html)，如果模型依赖该计数器做逻辑判断就会悄悄算错。

**5. PyTorch 2 论文的消融实验里，去掉 CUDA Graphs 和同时去掉融合与内联，加速分别变成多少？这说明编译收益主要来自哪里？**

答：在 A100 FP16 HuggingFace 模型集上，全开为推理 1.91× / 训练 1.45×；仅去掉 CUDA Graphs 变为 1.81× / 1.37×（仅降 0.10 / 0.08）；同时去掉融合与内联则暴跌到 **0.80× / 0.59×**（反而不如 eager）[[5]](https://pytorch.org/assets/pytorch2-2.pdf)。说明 `torch.compile` 收益的主体来自**算子融合与内联**（大幅减少 HBM 读写和核数），CUDA Graphs 主要在微核发射受限时作为补充。

**6. 一个函数的输入序列长度每步都不同，开了 `torch.compile` 之后可能发生什么？怎样确认？**

答：张量 guard 检查各维大小，形状步步变化会不断触发 guard 失败与重编译；在默认 `dynamic=None` 下会尝试泛化为动态核，若仍超出 `recompile_limit`（示例上限为 8），Dynamo 会放弃编译并悄悄退回 eager 执行[[6]](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/torch.compiler_troubleshooting.html)[[8]](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/torch.compiler_dynamo_overview.html)。可用 `TORCH_LOGS="+dynamo,guards,recompiles"` 观察重编译日志，并通过分桶或显式动态维度解决。

### 下一步

单卡上的运行时开销理顺后，一台 8 卡服务器在交付训练或推理集群前还需要一套完整的节点级体检：硬件健康、互连拓扑、通信带宽、功耗散热、长时间拷机稳定性以及基线建档。这些交给 GPU-16（[GPU-16｜单机｜单机验收与调优](./16-node-burnin.md)）。

## 参考文献

按正文首次引用顺序编号，资料截至 2026 年 11 月中。

[1] PyTorch, CUDA semantics [docs.pytorch.org/docs/main/notes/cuda.html](https://docs.pytorch.org/docs/main/notes/cuda.html)

[2] NVIDIA Technical Blog, Getting Started with CUDA Graphs (2019) [developer.nvidia.com/blog/cuda-graphs/](https://developer.nvidia.com/blog/cuda-graphs/)

[3] PyTorch, torch.cuda.set_sync_debug_mode [docs.pytorch.org/docs/main/generated/torch.cuda.set_sync_debug_mode.html](https://docs.pytorch.org/docs/main/generated/torch.cuda.set_sync_debug_mode.html)

[4] PyTorch Tutorials, A guide on good usage of non_blocking and pin_memory() in PyTorch [docs.pytorch.org/tutorials/intermediate/pinmem_nonblock.html](https://docs.pytorch.org/tutorials/intermediate/pinmem_nonblock.html)

[5] Ansel et al., PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation, ASPLOS 2024 [pytorch.org/assets/pytorch2-2.pdf](https://pytorch.org/assets/pytorch2-2.pdf)

[6] PyTorch, torch.compile Troubleshooting [docs.pytorch.org/docs/main/user_guide/torch_compiler/torch.compiler_troubleshooting.html](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/torch.compiler_troubleshooting.html)

[7] PyTorch Blog, Accelerating PyTorch with CUDA Graphs (2021) [pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/](https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/)

[8] PyTorch, Dynamo Overview [docs.pytorch.org/docs/main/user_guide/torch_compiler/torch.compiler_dynamo_overview.html](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/torch.compiler_dynamo_overview.html)

[9] PyTorch, torch.compile API [docs.pytorch.org/docs/main/generated/torch.compile.html](https://docs.pytorch.org/docs/main/generated/torch.compile.html)

[10] NVIDIA, H100 Tensor Core GPU [www.nvidia.com/en-us/data-center/h100/](https://www.nvidia.com/en-us/data-center/h100/)

---

[在 Colab 里跑本章 CPU 练习](https://colab.research.google.com/github/zyaochen/zero-to-gpu/blob/main/colab/15-runtime.ipynb) · 上一章：[GPU-14｜单机｜性能分析与 Profiling](./14-profiling.md) · [目录](./README.md) · 下一章：[GPU-16｜单机｜单机验收与调优](./16-node-burnin.md)
