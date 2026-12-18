# GPU-14｜单机｜性能分析与 Profiling

> 🎯 **这篇文档解决什么问题**：训练或推理比预期慢，第一件事是知道时间花在哪里。`nvidia-smi` 的利用率只能说明有没有 kernel 在跑；要找到原因，得按顺序用几种工具：DCGM 看整卡，Nsight Systems 看时间线，Nsight Compute 看单个核，PyTorch profiler 和 NVTX 把 kernel 对回代码。本篇按 NVIDIA 的 Nsight Systems 用户指南、Nsight Compute 文档、DCGM 文档和 PyTorch profiler 文档，讲清每种工具看什么、怎样只抓需要的那一段、怎样读报告，以及怎样用 Roofline 算出一个核的上限。

**使用方式**：第 1 章分清四种工具。第 2、3 章讲 Nsight Systems：抓时间线、分类空隙。第 4、5 章讲 Nsight Compute：重放与开销、读报告。第 6 章讲 Roofline，第 7 章讲 PyTorch profiler 和 NVTX，第 8 章讲常驻监控，第 9 章把它们串成一次完整分析，第 10 章给上线前清单、代码练习和自测。

**代码**：配套目录 [`../14-profiling/`](../14-profiling/) 包含 [`sim_prof_parse.py`](../14-profiling/sim_prof_parse.py)（`nsys cuda_gpu_trace` 区间并集与真实空隙解析、`ncu` 五分类与按精度选脊点的 Roofline 账本）、[`sim_gpu_util.py`](../14-profiling/sim_gpu_util.py)（`nvidia-smi` GPU-Util 与 DCGM SM Activity 对比及四种监控误区）、真实 PyTorch CUDA 负载 [`gpu_workload.py`](../14-profiling/gpu_workload.py)、抓取脚本 [`profile.sh`](../14-profiling/profile.sh) 与 [`test_prof.py`](../14-profiling/test_prof.py)（8 条单元测试），CPU 侧分析与单测只需 Python 标准库即可运行。

**主线位置**：GPU-00（[GPU-00｜索引｜从 0 开始 GPU 优化：路线、章节与练习](./README.md)）建立了时间账 $`T = T_{\text{compute}} + W_{\text{mem}} + W_{\text{host}} + W_{\text{comm}} + W_{\text{idle}}`$。GPU-13（[GPU-13｜单机｜NVLink 与 NVSwitch](./13-nvlink.md)）讲完了单机内卡与卡之间的互连。本篇给出测量这本账的工具：时间线上的空隙记在 $`W_{\text{host}}`$ 和 $`W_{\text{idle}}`$，单个核的瓶颈归到 $`T_{\text{compute}}`$ 或 $`W_{\text{mem}}`$。工具有了，下一个问题是 PyTorch 运行时本身怎样产生这些空隙和热点，交给 GPU-15（[GPU-15｜单机｜PyTorch 运行时](./15-runtime.md)）。

## 导读 · 先给结论

- **GPU 利用率只说明有没有 kernel 在跑**。它统计采样周期内至少有一个 kernel 执行的时间占比，不看用了多少 SM（第 1 章）[[1]](https://docs.nvidia.com/deploy/nvidia-smi/index.html)。
- **时间线只抓稳态的一段**。用 `--capture-range` 或 NVTX 限定范围，`nsys stats` 生成 kernel、API 和逐条时间线三类表，算空隙必须用带起始时间戳的逐条记录做区间并集（第 2 章）[[2]](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)。
- **先填空隙，再抠核**。空隙分同步、发射、CPU 三类；V100 上 2.9 µs 的短核逐个同步时每个花 9.6 µs，用 CUDA Graph 降到 3.4 µs（第 3 章）[[3]](https://developer.nvidia.com/blog/cuda-graphs/)。
- **`ncu` 会把核重放多遍**。显存能恢复，L1/L2 缓存不能；默认串行执行并锁定时钟，因此时长以 `nsys` 为准，`ncu` 只看比例与瓶颈类型（第 4 章）[[4]](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)。
- **读 `ncu` 报告按 SOL → 占用率 → stall 原因的顺序**。`long_scoreboard` 主导代表访存延迟受限，不一定是显存带宽打满（第 5 章）[[4]](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)。
- **Roofline 屋顶按实际精度选**。H100 SXM 稠密 BF16 脊点约 295.2 FLOP/byte，FP8 约 590.7，非 Tensor 的 FP32 只有 20.0（第 6 章）[[5]](https://www.nvidia.com/en-us/data-center/h100/)[[6]](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.html)。
- **常驻监控看 SM Activity 和 Tensor Activity**。SM Activity 0.8 以上是用好 GPU 的必要条件；DCGM 采集 profiling 指标时会与 Nsight 冲突，抓数前先 `dcgmi profile --pause`（第 8 章）[[7]](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/feature-overview.html)。

![时间去哪了：从整卡到时间线，再到单个核](assets/14-profiling/fig-01.svg)

**与系列其他文档的分工**：GPU-02（[GPU-02｜硬件｜性能账本：Roofline、算术强度与三类瓶颈](./02-ledger.md)）讲 Roofline 和三类瓶颈的原理，本篇讲怎样用工具测出来。GPU-04（[GPU-04｜硬件｜访存与归约：合并访存、共享内存与 warp 归约](./04-memory.md)）和 GPU-05（[GPU-05｜硬件｜GEMM 逐步优化：从朴素循环到 warp 分块](./05-gemm.md)）讲访存和 GEMM 的具体优化，`ncu` 报告指出的问题在那里改。GPU-15（[GPU-15｜单机｜PyTorch 运行时](./15-runtime.md)）讲 PyTorch 运行时，GPU-16（[GPU-16｜单机｜单机验收与调优](./16-node-burnin.md)）讲单机验收，GPU-20（[GPU-20｜集群｜可靠性与可观测：故障、静默错误与 checkpoint](./20-reliability.md)）讲集群可观测性。

## 第 1 章 · 先问时间去哪了：四种工具各看一层

前面几篇已经理清了单卡算力、显存、主机链路和多卡互连的天花板。实际调优时，第一步是量清一次训练或推理的时间到底花在哪里。这一步有四种互补工具，分别对应从宏观到微观的四个层次，顺序必须由粗到细。

### `nvidia-smi` 利用率的盲区

`nvidia-smi` 的 GPU 利用率定义是：在过去一个采样周期内，有一个或多个 kernel 在 GPU 上执行的时间占比[[1]](https://docs.nvidia.com/deploy/nvidia-smi/index.html)。它只回答“有没有 kernel 在跑”，既不问用了几块 SM，也不问算力单元是否在干活。哪怕一个只占 1 个 SM 的极小 kernel 持续挂在卡上，`nvidia-smi` 照样报 100%，真实 SM Activity 在 132 SM 的 H100 上却不到 1%（可用 `sim_gpu_util.py scenario --num-kernel 1 --sm-occupancy 0.01` 验证）。看到 `nvidia-smi` 100% 就断定 GPU 已经吃满，是最容易让人白绕弯路的错觉；要看清有没有用好卡，至少还要对照 DCGM 的 SM Activity（第 8 章）[[7]](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/feature-overview.html)并抓一段 `nsys` 时间线。

### 四种工具，四个层次

- **`nvidia-smi` 和 DCGM**：整卡视角、长期常驻、极低开销，用来巡检集群并筛出异常任务（第 8 章）。
- **Nsight Systems（`nsys`）**：系统级时间线，把 CPU 线程、CUDA API、GPU kernel、显存拷贝和 NVTX 区间对齐排开，回答“整步时间花在哪、GPU 在哪空着”（第 2、3 章）。
- **Nsight Compute（`ncu`）**：单核级硬件计数器，回答“挑出来的这个热点核为什么慢”（第 4 到 6 章）。
- **PyTorch profiler**：框架级算子视图，统计每个算子的 CPU/GPU 耗时，把底层模板化 kernel 名对回模型代码（第 7 章）。

不要反过来做——一上来就对整个程序跑 `ncu`，不仅会因重放把程序拖慢几十上百倍，还极容易把精力耗在一个只占总步时间 1% 的小核上。

![四种工具各看一层：利用率只说明有没有 kernel 在跑](assets/14-profiling/fig-02.svg)

## 第 2 章 · Nsight Systems：抓一段干净的时间线

时间线是整个性能分析的起点。抓得太长，报告动辄几 GB、打开缓慢，初始化和编译阶段的热身开销也会把统计表彻底污染；抓得太短，又看不到稳态周期。

### 只抓稳态的一段

基本用法是 `nsys profile -t cuda,nvtx -o 报告名 python train.py`，`-t` 可按需组合 `cuda`、`nvtx`、`osrt`、`cudnn`、`cublas` 等追踪层[[2]](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)。在 `torchrun` 多卡训练里，通常只给 local rank 0 包上 `nsys`、其余 rank 正常跑，以免 8 份海量 trace 同时写盘拖慢节点[[2]](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)。

限定稳态窗口常用两种办法[[2]](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)：
- **`--capture-range=cudaProfilerApi`**：跳过前几步热身后，在稳态循环里用 `torch.cuda.cudart().cudaProfilerStart()` / `cudaProfilerStop()` 圈出 2–3 步；
- **`--capture-range=nvtx`**：在已埋好 NVTX 标注的代码上直接按 range 名称触发启停。

### 三类统计表与区间并集对账

`nsys stats` 可从 `.nsys-rep` 导出多种统计表[[2]](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)，其中三张最常用：
- **`cuda_gpu_kern_sum`**：按 kernel 名聚合总耗时与启动次数，用来排热点核名单；
- **`cuda_api_sum`**：汇总 CPU 端 CUDA Runtime API 耗时，一眼揪出异常的同步调用；
- **`cuda_gpu_trace`**：逐条 kernel / memcpy 明细，包含精确的 `Start (ns)` 和 `Duration (ns)`。

必须注意：**核算设备真实忙闲比与时间线空隙，只能用带起始时间戳的 `cuda_gpu_trace`**。原因有两点：一是多流并发时不同 stream 上的 kernel 与 memcpy 在时间上会重叠，若简单把所有 `Duration` 相加除以窗口长度，利用率甚至可能超过 100%；二是如果手头只有没有起始时间的汇总表，强行把时长排序相减只会算出毫无物理意义的“假空隙”。唯一正确的算法是把所有事件按 `[Start, Start + Duration]` 排序并合并重叠区间得到真实忙时间 $`T_{\text{busy}}`$，再用相邻两个不重叠忙区间之差 `next_start - prev_end` 累加得到真实空闲时间 $`T_{\text{idle}}`$——此时总空隙之和必然与 $`T_{\text{wall}} - T_{\text{busy}}`$ 精确相等。

```bash
# 1. 只抓 cudaProfilerStart/Stop 之间的稳态步骤，并导出三类报表
nsys profile -t cuda,nvtx --capture-range=cudaProfilerApi -o step python train.py
nsys stats --report cuda_gpu_trace --report cuda_gpu_kern_sum --report cuda_api_sum \
  --format csv,column --output .,- step.nsys-rep

# 2. 用配套解析器对 cuda_gpu_trace CSV 做区间并集与真实空隙核算
python3 ../14-profiling/sim_prof_parse.py nsys --csv ../14-profiling/sample_nsys_kernels.csv
```

```text
总墙钟跨度          :      7.200 ms
设备真实忙时间(并集):      6.559 ms ( 91.1%)
  其中 Kernel 累加  :      4.759 ms
  其中 Memcpy 累加  :      1.800 ms
设备真实空闲时间    :      0.641 ms (  8.9%)

空隙段数            : 5
空隙总计            :      640.7 us（与空闲时间精确相等）
最大空隙            :      332.2 us
超过 100 us 的空隙 : 2 段 (250.0 us, 332.2 us)
结论: 存在 > 100 us 的时间线空洞，结合 NVTX / CPU 行排查同步等、发射等或主机开销。
```

![nsys：只抓稳态一段，空隙要用逐条记录算](assets/14-profiling/fig-03.svg)

## 第 3 章 · 读时间线：同步、发射和 CPU 三种空隙

时间线上 GPU 轨出现空白时，千万不要急着去优化单个 kernel——核越快、空白占比反而越大，整步耗时纹丝不动。先把 CPU 线程轨和 GPU 轨上下对齐，按 CPU 轨正在做的事把空隙分成三类：

- **同步空隙（Sync）**：CPU 轨上拖着长长的 `cudaStreamSynchronize`、`cudaDeviceSynchronize` 或同步 `cudaMemcpy`，GPU 必须等它返回才接到下一个任务。
- **发射空隙（Launch）**：GPU 轨上排着一长串极短的微核，核间全是细碎缝隙，而 CPU 轨密密麻麻排满 `cudaLaunchKernel`，发射赶不上执行。
- **CPU 空隙（Host）**：GPU 空着时 CPU 轨上根本没有 CUDA 调用，而是在跑 Python 逻辑、数据预处理或等待 DataLoader，要借助第 7 章的 NVTX 标注定位到具体代码段。

除了肉眼看图，还可以直接跑 `nsys analyze` 自动扫描内置专家规则：`cuda_memcpy_async`、`cuda_memcpy_sync`、`cuda_memset_sync`、`cuda_api_sync`、`gpu_gaps` 与 `gpu_time_util`[[2]](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)，快速标出同步拷贝、同步清零和明显空洞。

### 微核发射开销有多重：从 9.6 µs 到 3.4 µs

NVIDIA 的 CUDA Graphs 博客给出了一组经典实测（V100、CUDA 10.1）[[3]](https://developer.nvidia.com/blog/cuda-graphs/)：对于一个自身仅跑 2.9 µs 的短核，每次发射后逐个同步时每个核平均耗时飙到 **9.6 µs**（多出约 6.7 µs，是核本身的两倍多）；去掉逐个同步让发射异步重叠后降到 **3.8 µs**；用 CUDA Graph 整图捕获回放后进一步压到 **3.4 µs**[[3]](https://developer.nvidia.com/blog/cuda-graphs/)。

在强扩展训练或小 batch 推理里，大量张量算子执行时间只有几微秒，Python + 框架分派的 CPU 发射开销极易主导整步时间[[8]](https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/)。PyTorch 官方在 MLPerf Training v1.0 上实测，开启 CUDA Graphs 后 Mask R-CNN（272 卡）加速 1.70×、BERT（4096 卡）加速 1.12×[[8]](https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/)。具体到 PyTorch，既可用 `torch.cuda.CUDAGraph` 显式捕获，也可通过 `torch.compile(mode="reduce-overhead")` 自动融合算子并启用 CUDA Graph（GPU-15 详述）。顺带一提，用 `nsys` 抓带 CUDA Graph 的程序时，默认按整图记录而不展开图内每个节点，以压低追踪开销[[2]](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)。

![2.9 µs 的短核：逐个同步时每个 9.6 µs，CUDA Graph 降到 3.4 µs](assets/14-profiling/fig-04.svg)

## 第 4 章 · Nsight Compute：重放、开销和权限

时间线空隙处理干净后，从 `cuda_gpu_kern_sum` 挑出耗时最靠前的几个热点核，交给 Nsight Compute（`ncu`）深挖内部硬件计数器。理解 `ncu` 的重放机制，就能避开“怎么跑这么慢”和“为什么和 `nsys` 时长对不上”两个高频困惑。

### 为什么要重放，以及缓存为何无法还原

GPU 硬件一次能同时采集的计数器组有限，软件插桩计数器更会大幅拉长执行，因此 `--set full` 的全部指标不可能在一遍里收齐[[4]](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)。默认的 **kernel replay** 会把同一个核自动重放多遍：第一遍前备份该核可能触及的显存内容，后续每一遍开始前把被改写过的显存还原，保证每遍输入一致；但 **L1、L2 缓存状态无法回滚**[[4]](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)，所以后面几遍常因缓存变热而比第一遍快（加 `--cache-control all` 可在每遍重放前主动刷空缓存以换取最高可复现性[[9]](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html)）。

除默认的 kernel replay 外，`ncu` 还提供另外两种重放模式，适用场景界限分明[[4]](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)：

| 重放模式（`--replay-mode`） | 工作方式 | 适用场景与主要约束 |
|---|---|---|
| `kernel`（默认） | 仅针对命中的单个核保存/还原显存并重放多遍 | 绝大多数独立算子；L1/L2 缓存无法还原，默认串行化执行 |
| `application` | 重复启动整支目标程序，每次运行收一部分计数器 | 需要贴近整程上下文状态，要求 kernel 启动顺序与显存分配完全确定 |
| `range` | 捕获一整段指定范围内的 API 与并发核，整段一起重放 | 存在多流并发依赖、协作组或通信同步（单独串行重放会死锁）的核 |

如果某个多流生产者-消费者核或含设备间同步的通信核在默认 `kernel` 模式下直接卡死，不要误以为程序本身有死锁，换到 `range` 重放模式即可正常采集。

### 为什么 `ncu` 的耗时不能直接和 `nsys` 对账

同一热点核在 `ncu` 里测出的时间往往与 `nsys` 不一致，原因有三点[[4]](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)[[9]](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html)：
1. `ncu` 默认把所有核**串行执行**（`nsys` 保留真实多流并发）；
2. `ncu` 默认将核心与显存频率**锁定在 boost 或 base 时钟**（`--clock-control base`）；
3. 重放期间的缓存刷新和软件插桩改变了微架构热态。

因此工程口径非常清晰：**绝对时长与端到端收益一律以 `nsys` 为准，`ncu` 只看各单元的相对占比、SOL 百分比与 stall 结构**。

### 定向过滤与计数器权限

永远只对筛选出的少数热点核跑 `ncu`：用 `-k` 按正则匹配 kernel 名、`-s` 跳过热身启动、`-c` 限定采集次数，或用 `--nvtx-include` 限定到指定 NVTX 区间[[9]](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html)。若宿主机常驻了 `dcgm-exporter` 采集 profiling 指标，跑 `ncu` 前记得先暂停 DCGM（第 8 章）[[7]](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/feature-overview.html)：

```bash
# 1. 若宿主机常驻 dcgm-exporter，抓 Nsight 前先暂停 DCGM profiling 计数
dcgmi profile --pause

# 2. 定向采集：按正则匹配 gemm 核，跳过前 10 次热身，仅采集 1 次完整指标
ncu -k regex:gemm -s 10 -c 1 --set full --clock-control base -o gemm_report python train.py

# 3. 采集完毕后恢复 DCGM
dcgmi profile --resume
```

从 Linux 驱动 418.43 起，非 root 用户访问 GPU 性能计数器默认被拒并报 `ERR_NVGPUCTRPERM`[[10]](https://developer.nvidia.com/nvidia-development-tools-solutions-err_nvgpuctrperm-permission-issue-performance-counters)。可通过 `sudo` 运行，或在 `/etc/modprobe.d/*.conf` 中写入 `options nvidia NVreg_RestrictProfilingToAdminUsers=0`（通常需重载驱动或重启生效）[[10]](https://developer.nvidia.com/nvidia-development-tools-solutions-err_nvgpuctrperm-permission-issue-performance-counters)；多租户生产节点开放该参数前需先做安全评估。

![ncu 的重放：显存能恢复，缓存不能](assets/14-profiling/fig-05.svg)

## 第 5 章 · 读 `ncu` 报告：SOL、占用率和 stall 原因

`ncu --set full` 的报告包含十余个大节，直接按固定三步读下来就能迅速定性，不会迷失在几百个计数器里[[4]](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)。

### 第一步：GPU Speed Of Light Throughput（SOL）

SOL 用百分比展示计算吞吐（Compute / SM）和访存吞吐（Memory）各自逼近硬件理论峰值的程度，并标出最忙碌的子管线[[4]](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)：
- **Compute SOL 高（如 >= 60%）**：转进 *Compute Workload Analysis*，结合 Tensor Pipe Active 区分是 Tensor Core 打满（`TENSOR`）还是 FP32/INT/SFU 管线打满（`COMPUTE`）；
- **Memory SOL 高（如 >= 60%）**：转进 *Memory Workload Analysis*，排查究竟是 HBM/L2 带宽用尽、缓存命中率低，还是访存指令发射打满（`MEM`）；
- **两侧 SOL 都不高（均 < 60%）**：既没算满也没搬满，说明核被延迟或低并行度卡在了屋顶下方（`LATENCY`），立刻看第二步和第三步。

### 第二步：Occupancy（占用率）

占用率是每个 SM 上实际活跃 warp 数与硬件最大可驻留 warp 数之比[[4]](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)。`ncu` 文档的判断非常精准：**高占用率不保证高性能，但低占用率一定会削弱 SM 隐藏访存和指令延迟的能力**[[4]](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)。所以不要为了把占用率拉到 100% 而盲目砍寄存器或 shared memory（高算术强度的 GEMM 往往故意在较低占用率下换取更大寄存器分块）；只有当两侧 SOL 都偏低、同时占用率也偏低时，调小每线程寄存器数或调整 block 尺寸才是正道。

### 第三步：Warp State Statistics（stall 原因）

Warp State Statistics 给出 warp 每周期停顿在哪些具体原因上[[4]](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)，抓排名前两三项即可看清本质：
- **`long_scoreboard`**：warp 正在等待一次 L1TEX 长延迟访存（global/local/texture）返回结果[[4]](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)。这里极易误判：看到 `long_scoreboard` 排第一并不自动等于“显存带宽打满”——如果 SOL-Memory 本身并不高，说明问题在**访存延迟藏不住**，盲目压缩数据字节数未必提速，应优先通过增加并行 warp、循环展开（ILP）或软件流水预取来隐藏延迟[[4]](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)。
- **`math_pipe_throttle`**：所有就绪 warp 的下一条指令都排队等同一条已满载的计算管线，这是典型的算力受限信号[[4]](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)。

### 三步联读的五分类决策表

把上面三步与第 3 章的发射分析合起来，可以直接映射成与 [`sim_prof_parse.py`](../14-profiling/sim_prof_parse.py) 一致的五类瓶颈判据，避免在同一份报告里出现“分类判延迟、Roofline 却判带宽”的自相矛盾：

| 瓶颈分类 | 典型判据 | Roofline 位置 | 第一优先动作 |
|---|---|---|---|
| `LAUNCH` | 大量微核（如单核 < 10 µs）且 `nsys` 见密集发射缝隙 | 核外主机瓶颈 | 算子融合（`torch.compile` / Triton）或 CUDA Graph |
| `MEM` | `SOL-Memory >= 60%` 且高于 `SOL-Compute` | 撞显存带宽斜坡（脊点左侧） | 合并访存、提升复用/算子融合、降精度减字节 |
| `TENSOR` | `SOL-Compute >= 60%` 且 `Tensor Pipe Active >= 40%` | 逼近 Tensor Core 算力屋顶 | 已接近硬件上限；进一步收益靠换 FP8/FP4 或算法剪枝 |
| `COMPUTE` | `SOL-Compute >= 60%` 且 `Tensor Pipe Active < 40%` | 逼近非 Tensor 算力屋顶 | 检查是否可改走 Tensor Core、消冗余 SFU/标量指令 |
| `LATENCY` | Compute 与 Memory SOL 均 < 60%，常伴随低 Occupancy 或高 `long_scoreboard` | 屋顶下方空白区 | 提占用率（控寄存器/SMEM）、循环展开或软件流水藏延迟 |

![读 ncu 报告：SOL、占用率、stall 原因](assets/14-profiling/fig-06.svg)

## 第 6 章 · Roofline：先算清这个核的上限

`ncu` 给出的百分比都是相对本单元峰值的比例，但一个核**理论上应该撞算力屋顶还是带宽斜坡**，取决于它的算术强度（Arithmetic Intensity，AI）与所选精度对应的 Roofline 脊点。

### 模型与按精度分档的脊点

Williams、Waterman 与 Patterson 提出的 Roofline 模型[[6]](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.html)把可达性能表示为算力屋顶与带宽斜坡两者的最小值：

$$P_{\text{attainable}} = \min\!\big(P_{\text{peak}}(\text{precision}),\; \text{AI} \times B_{\text{HBM}}\big), \qquad I_{\text{ridge}}(\text{precision}) = \frac{P_{\text{peak}}(\text{precision})}{B_{\text{HBM}}}$$

其中算术强度 $`\text{AI}`$ 是总计算量（FLOP）与显存搬运量（byte）之比[[4]](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)。特别要注意两点：**一是必须按稠密算力算**（H100 规格表带星号的 1,979 TFLOPS BF16 是 2:4 稀疏值，稠密为一半约 989 TFLOPS[[5]](https://www.nvidia.com/en-us/data-center/h100/)）；**二是必须按核实际执行的精度和单元选屋顶**——拿 BF16 Tensor Core 峰值去评价一个 FP32 CUDA Core 核，只会算出虚假的个位数利用率。以 H100 SXM（HBM3 3.35 TB/s[[5]](https://www.nvidia.com/en-us/data-center/h100/)）为例：

- **FP8 Tensor Core（稠密 1,979 TFLOPS）**：脊点 $`1979 / 3.35 \approx 590.7\;\text{FLOP/byte}`$；
- **BF16 Tensor Core（稠密 989 TFLOPS）**：脊点 $`989 / 3.35 \approx 295.2\;\text{FLOP/byte}`$；
- **FP32 CUDA Core（稠密 67 TFLOPS）**：脊点 $`67 / 3.35 = 20.0\;\text{FLOP/byte}`$。

算两个典型核的落点，同时注意**理论理想算术强度与实测算术强度的差距**：
- **FP32 向量加法** `c = a + b`：每元素读 8 字节、写 4 字节共 12 字节，做 1 次浮点加，$`\text{AI} = 1/12 \approx 0.083\;\text{FLOP/byte}`$，远在所有脊点左侧，唯一合理的优化目标是把显存带宽推向 3.35 TB/s（或做算子融合把中间写回干掉）。
- **BF16 $`N \times N`$ 方阵乘法**：计算量 $`2N^3`$，理想读写三个矩阵共 $`3N^2 \times 2 = 6N^2`$ 字节，理想 $`\text{AI} = N / 3`$。$`N = 4096`$ 时约 1,365 FLOP/byte，远高于 295.2，落在 BF16 屋顶右侧，应追求打满 Tensor Core。实际在 `ncu` 的 Roofline 图里看到的实测算术强度通常会低于理想值 $`N/3`$——因为真实分块无法把整个矩阵一次留在片上 L2 或共享内存，缓存驱逐会带来额外的 DRAM 重读字节。如果 `ncu` 显示一个本该高算术强度的核却向左漂到了脊点左侧，说明数据复用失效（分块过小、跨步访问或 L2 命中率低），优先检查分块策略与访存合并，而不是急着改指令流水。

用 [`../14-profiling/sim_prof_parse.py`](../14-profiling/sim_prof_parse.py) 解析 [`sample_ncu_metrics.csv`](../14-profiling/sample_ncu_metrics.csv)，可以看到五分类（`LAUNCH` / `MEM` / `TENSOR` / `COMPUTE` / `LATENCY`）与按精度选脊点的 Roofline 账本完全自洽：

```bash
python3 ../14-profiling/sim_prof_parse.py ncu --csv ../14-profiling/sample_ncu_metrics.csv --gpu h100-sxm
```

```text
  BF16 屋顶:  989.0 TFLOPS / 3.35 TB/s -> 脊点 295.2 FLOP/byte
  FP8  屋顶: 1979.0 TFLOPS / 3.35 TB/s -> 脊点 590.7 FLOP/byte
  FP32 屋顶:   67.0 TFLOPS / 3.35 TB/s -> 脊点  20.0 FLOP/byte

  ampere_bf16_s16816gemm_bf16_128x128 [BF16, 脊点 295.2 FLOP/byte]:
    SOL-Compute  78.5% | SOL-Memory  34.2% | 分类 TENSOR -> 接近 BF16 算力屋顶（位于脊点 295.2 FLOP/byte 右侧）
  fp32_sgemm_cublas_kernel [FP32, 脊点 20.0 FLOP/byte]:
    SOL-Compute  71.2% | SOL-Memory  31.5% | 分类 COMPUTE -> 接近 FP32 算力屋顶（位于脊点 20.0 FLOP/byte 右侧）
  elementwise_scale_bf16_kernel [BF16, 脊点 295.2 FLOP/byte]:
    SOL-Compute  15.3% | SOL-Memory  84.6% | 分类 MEM -> 撞显存带宽斜坡（位于 BF16 脊点 295.2 FLOP/byte 左侧）
  low_occ_dep_chain_fp32_kernel [FP32, 脊点 20.0 FLOP/byte]:
    SOL-Compute  24.0% | SOL-Memory  28.5% | 分类 LATENCY -> 未触及 FP32 算力或带宽屋顶（屋顶下方延迟/占用率受限，先消 stall / 提占用率）
```

![H100 SXM 的两个脊点：BF16 约 295，FP32 是 20 FLOP/byte](assets/14-profiling/fig-07.svg)

## 第 7 章 · PyTorch profiler 和 NVTX：把 kernel 对回代码

`nsys` 和 `ncu` 呈现的是经过 C++ 模板展开后的底层 kernel 名，很难一眼看出是模型里哪一层调用的。PyTorch profiler 负责把 CUDA 核按算子聚合，NVTX 负责在系统时间线上直接挂出代码阶段名，两者合在一起完成“从硬件时间到源码行”的映射。

### PyTorch profiler 与 `schedule`

`torch.profiler` 底层经 CUPTI 采集 CPU 算子与 GPU kernel 关联[[11]](https://docs.pytorch.org/docs/main/profiler.html)。全程采集既慢又会撑爆内存，必须通过 `schedule(wait, warmup, active, repeat, skip_first)` 只记录稳态几步，并在每步末尾调用 `prof.step()`[[11]](https://docs.pytorch.org/docs/main/profiler.html)[[12]](https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe.html)：

```python
import torch
from torch.profiler import ProfilerActivity, profile, record_function, schedule

with profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
    schedule=schedule(wait=1, warmup=1, active=3, repeat=1),
    on_trace_ready=lambda p: p.export_chrome_trace(f"trace_{p.step_num}.json"),
) as prof:
    for batch in loader:
        torch.cuda.nvtx.range_push("train_step")
        with record_function("forward"):
            loss = model(batch)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.nvtx.range_pop()
        prof.step()

# 找具体慢算子务必按 self_cuda_time_total 排序，而不是 cuda_time_total
print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=10))
```

读 `key_averages().table()` 时要分清 `self` 和 `total`：`total` 包含所有子算子耗时，按它排序排在最前的一定是 `forward`、`model_inference` 这类外层包装；真正要找耗时大户必须按 `self_cuda_time_total`（不含子算子）排序[[12]](https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe.html)。导出结果既可通过 `export_chrome_trace` 在浏览器查看时间线，也可交给 `tensorboard_trace_handler` 在 TensorBoard 里联动内存曲线（配合 `profile_memory=True`）[[11]](https://docs.pytorch.org/docs/main/profiler.html)[[12]](https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe.html)。

### NVTX：零负担常驻代码的时间线分段器

NVTX 是跨平台的源码标注库，**不挂分析工具时默认是空操作**，几乎不引入运行时开销，适合长期保留在训练框架的数据加载、前向、反向、优化器边界处[[13]](https://nvidia.github.io/NVTX/)。用 `torch.cuda.nvtx.range_push` / `range_pop` 打好标签后[[11]](https://docs.pytorch.org/docs/main/profiler.html)，`nsys profile -t cuda,nvtx` 就会在时间线上画出带文字的阶段带，一眼定位第 3 章的 CPU 空隙落在哪一段[[2]](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)；`ncu --nvtx-include` 还能直接按这个标签过滤采集目标核[[9]](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html)。

![PyTorch profiler 的 schedule：只记录稳态的几步](assets/14-profiling/fig-08.svg)

## 第 8 章 · 常驻监控：GPU 利用率、SM Activity 和 DCGM

Nsight 属于按需抓拍工具，无法在全集群常年开启。集群侧长期观察“卡有没有真干活”，要靠低开销的 DCGM 硬件级 profiling 计数器，而不能拿 `nvidia-smi` 利用率当效率 KPI。

### 四个常驻指标怎么联读

- **GPU 利用率（`nvidia-smi`）**：过去一个采样周期（1 s 到 1/6 s 视产品而定）内至少有一个 kernel 在跑的时间占比，按卡分别报告[[1]](https://docs.nvidia.com/deploy/nvidia-smi/index.html)。它只说明卡有没有彻底闲着；此外若监控报表把 8 卡利用率简单求平均（如 1 卡 100% + 7 卡 0% 报成 12.5%），还会把单卡满载和整机低效混为一谈。
- **SM Activity（`DCGM_FI_PROF_SM_ACTIVE`，ID 1002）**：每个 SM 上至少有一个 warp 活跃的时间比例，在全卡所有 SM 上求平均[[7]](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/feature-overview.html)。注意活跃包含等访存的 warp；DCGM 文档给出的经验线是 **0.8 以上是用好 GPU 的必要不充分条件，低于 0.5 多半没用好**[[7]](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/feature-overview.html)。
- **SM Occupancy**：常驻 warp 数占硬件上限的比例，与第 5 章一致，高不等于好[[7]](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/feature-overview.html)。
- **Tensor Activity 与 DRAM Activity**：前者反映 Tensor（HMMA/IMMA）管线活跃周期占比，后者反映显存读写周期占比（实际可达上限约 0.8）[[7]](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/feature-overview.html)。

四项联读立刻能给出方向，也可以对照 [`sim_gpu_util.py`](../14-profiling/sim_gpu_util.py) `mislead` 子命令演示的四类典型现场误判逐一排查：
- **1 个常驻核仅占 1 个 SM**：`nvidia-smi` 报 100%，但 H100 上真实 SM Activity 仅 $`1/132 \approx 0.8\%`$，属于典型的 grid 过小、并行度严重不足；
- **2 个极小并发核各占 1 SM**：`nvidia-smi` 依旧满格 100%，真实 SM Activity 仅 1.5%；
- **微核短跑 + 长发射缝隙**（如 50 个满卡微核各跑 2 µs、核间发射空隙 8 µs，占空比 20%）：GPU-Util 与 SM Activity 同步跌至 20%，问题在 CPU 发射或隐式同步；
- **8 卡节点报表粗暴取平均**：1 张卡满载 100%、其余 7 张卡空闲 0%，`nvidia-smi` 本身是按卡分别报告的，但监控看板若直接按节点求平均就会变成“整机 12.5%”，把调度偏斜伪装成全机低效。

把 SM Activity、Tensor Activity 与 DRAM Activity 按卡、按任务维度放进常驻看板后，一眼就能分清：利用率高而 SM Activity 低是并行度不够；SM Activity 高而 Tensor Activity 低是没走上 Tensor Core；DRAM Activity 逼近 0.8 则是碰了显存带宽墙。锁出异常任务后，再按第 2–6 章上 `nsys` 与 `ncu`。

### 与 Nsight 争用硬件计数器

由于底层硬件计数器复用限制，DCGM 开启 profiling 指标采集时会和 Nsight Systems / Nsight Compute 冲突[[7]](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/feature-overview.html)。在常驻 `dcgm-exporter` 的节点上抓 Nsight 前，务必先执行 `dcgmi profile --pause`，抓完再 `dcgmi profile --resume`[[7]](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/feature-overview.html)，避免采集器报错退出或指标异常。

![常驻监控：利用率之外，再看 SM、Tensor、DRAM Activity](assets/14-profiling/fig-09.svg)

## 第 9 章 · 一次分析的顺序：从时间账到一个核

把前八章的工具串成标准五步接力，每一步的输出严格决定下一步的动作：

1. **整卡筛查（DCGM）**：先看任务的 SM Activity、Tensor Activity 与 DRAM Activity（第 8 章）。若 SM Activity 和 Tensor Activity 都已在高位，继续抠单核微架构的空间有限，应转向算法、精度（如 FP8）或并行策略。
2. **时间线抓拍（`nsys`）**：用 `cudaProfilerApi` 或 NVTX 只抓稳态 2–3 步（第 2 章），按区间并集算出真实空闲占比，把空隙归为同步、发射或 CPU 三类（第 3 章）。空隙占比可观时**先填空隙**，改完立刻重抓时间线复测。
3. **热点排榜与代码映射（`nsys stats` + PyTorch profiler / NVTX）**：从 `cuda_gpu_kern_sum` 按总耗时降序挑出 Top-N 热点核，结合按 `self_cuda_time_total` 排序的算子表和 NVTX 区间对回源码（第 7 章）。
4. **单核深挖（`ncu`）**：暂停 DCGM 后，用 `-k`、`-s`、`-c` 只采热点核的稳态启动（第 4 章），依次读 SOL、Occupancy 与 Warp Stall 原因（第 5 章）。
5. **Roofline 定上限**：按核实际精度算出脊点（第 6 章），判断该向左减访存/做融合，还是向右提算力/换 Tensor Core，还是在屋顶下方消停顿/提占用率。

### 什么时候该停手

优化优先级永远由**时间线上的总时间占比**决定，而不是由 `ncu` 里某个核的效率百分比决定。把一个占总步时间 2% 的核加速 5 倍，端到端也只快 1.6%；而把占 60% 步时间的 GEMM 提速 15%，收益立刻看得见。每次只改一处并回到第 2 步重抓 `nsys` 对账——某处变快后，原本被遮住的空隙或其他热点会浮上来。当时间线几乎没有空洞、剩余主要热点都已逼近各自精度的 Roofline 屋顶时，单机单核层的调优就该收手，向上进入框架运行时（GPU-15）或集群并行策略层寻找下一档收益。

![一次完整分析：先填空隙，再按时间线上的总时间挑核](assets/14-profiling/fig-10.svg)

## 第 10 章 · 上线前核对清单、代码练习与自测

### 核对清单

| 检查项 | 怎样查 | 通过的标志 |
|---|---|---|
| 不单看 `nvidia-smi` 利用率 | 联读 DCGM SM Activity、Tensor Activity、DRAM Activity（第 1、8 章） | 报表按卡、按任务拆分，能区分“有核在跑”与“算力吃满” |
| 时间线只抓稳态窗口 | `--capture-range=cudaProfilerApi` 或 NVTX；多卡只抓代表 rank（第 2 章） | 统计表不含初始化、编译与热身开销 |
| 真实空隙按并集核算 | `nsys stats --report cuda_gpu_trace` 导出含起始时间的明细（第 2、3 章） | 空隙归因到同步、发射或 CPU 三类并有对应动作 |
| 微核发射空隙已治理 | 检查密集 `cudaLaunchKernel` 串；评估算子融合或 CUDA Graph（第 3 章） | 核间细碎缝隙显著收窄，端到端步时间下降 |
| `ncu` 定向少量采集 | `-k`、`-s`、`-c` 或 `--nvtx-include`，配合 `--clock-control base`（第 4 章） | 只采热点核稳态启动；耗时对账以 `nsys` 为准 |
| 性能计数器权限合规 | 排查 `ERR_NVGPUCTRPERM` 与 `NVreg_RestrictProfilingToAdminUsers`（第 4 章） | 按集群安全策略授权可用 |
| 瓶颈归因与 Roofline 自洽 | SOL → Occupancy → Stall，并按核实际精度算脊点（第 5、6 章） | H100 SXM BF16 295.2 / FP8 590.7 / FP32 20.0 不混用 |
| 热点核准确对回源码 | PyTorch profiler 按 `self_cuda_time_total` 排序 + NVTX 分段（第 7 章） | 每个热点核都能对应到模型层与代码行 |
| 常驻监控与 Nsight 不冲突 | 抓 Nsight 前 `dcgmi profile --pause`，完成后 `--resume`（第 8 章） | 无硬件计数器资源占用报错 |

### 代码练习

进入 [`../14-profiling/`](../14-profiling/)，以下前四项练习只需 Python 3.9+ 标准库即可直接运行：

1. **用区间并集核算真实时间线空隙**：运行 `python3 sim_prof_parse.py nsys --csv sample_nsys_kernels.csv`，观察 7.200 ms 墙钟跨度下如何通过合并重叠区间算出 6.559 ms 真实忙时间（91.1%）与精确相等的 640.7 µs 空隙，并挑出超过 100 µs 的两段空洞（250.0 µs、332.2 µs）。
2. **演练无矛盾五分类与按精度选脊点的 Roofline 账本**：运行 `python3 sim_prof_parse.py ncu --csv sample_ncu_metrics.csv --gpu h100-sxm`，对比 BF16 GEMM（`TENSOR`，脊点 295.2）、FP32 SGEMM（`COMPUTE`，脊点 20.0）、BF16 逐元素核（`MEM`，脊点 295.2）与低占用率 FP32 核（`LATENCY`，屋顶下方）四类结论。
3. **拆解 `nvidia-smi` GPU-Util 与 DCGM SM Activity 的偏差**：运行 `python3 sim_gpu_util.py scenario --num-kernel 1 --sm-occupancy 0.01` 以及 `python3 sim_gpu_util.py mislead`，亲眼核对单 SM 满载（GPU-Util 100% vs SM Activity 0.8%）、微核空隙与 8 卡均值失真四种监控陷阱。
4. **预览四段真实 PyTorch CUDA 负载并跑通单测**：在无 GPU 机器上运行 `python3 gpu_workload.py 4 --dry-run` 查看负载设计与预期瓶颈；在带 CUDA GPU 与 Nsight 工具链的节点上可去掉 `--dry-run` 并配合 `profile.sh` 实测抓数；最后执行 `python3 test_prof.py` 确认全部 8 条单元测试通过。

### 自测题

**1. `nvidia-smi` 显示 GPU 利用率 100%，能说明 GPU 已经用满吗？还应该看哪个指标？**

答：不能。`nvidia-smi` 的 GPU 利用率只统计采样周期内“至少有一个 kernel 在执行”的时间占比，哪怕只有一个只占 1 个 SM 的微核持续在跑它也会报 100%[[1]](https://docs.nvidia.com/deploy/nvidia-smi/index.html)。还应联读 DCGM 的 **SM Activity**（0.8 以上才是用好 GPU 的必要条件）、**Tensor Activity** 和 **DRAM Activity**[[7]](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/feature-overview.html)。

**2. 怎样让 `nsys` 只抓训练稳态的几步？多进程训练时怎样减少数据量？**

答：跳过热身步后，在代码中用 `cudaProfilerStart()` / `cudaProfilerStop()` 配合 `--capture-range=cudaProfilerApi`（或用 NVTX 配合 `--capture-range=nvtx`）只记录 2–3 个稳态步；`torchrun` 多进程训练时只给代表性的单个 rank（如 local rank 0）套上 `nsys`，其余 rank 正常运行[[2]](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)。

**3. 时间线上 GPU 有一串很短的核，核与核之间有缝，CPU 行上密密地排着 `cudaLaunchKernel`。这是哪一类空隙？有哪两种处理办法？**

答：这是**发射空隙（Launch-bound）**，说明 CPU 提交微核的速度跟不上 GPU 执行速度。主要处理办法有两种：一是通过算子融合（如 `torch.compile` / Triton 融合内核）把多个微核合并成更少的粗粒度核；二是用 **CUDA Graph** 把整段固定拓扑的发射序列捕获成单次提交[[3]](https://developer.nvidia.com/blog/cuda-graphs/)[[8]](https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/)。

**4. `ncu` 报告的核时长比 `nsys` 时间线上的长（或对不上），可能是哪些原因？**

答：`ncu` 为收齐计数器会多次重放且默认**串行执行所有核**、将 GPU 时钟锁定在固定频率（boost 或 `--clock-control base`），并且可能启用 `--cache-control all` 刷新缓存或引入软件插桩开销[[4]](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)[[9]](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html)。因此时长对账以 `nsys` 为准，`ncu` 只看比例和瓶颈类型。

**5. 一个核的 `long_scoreboard` 排在最前，SOL 的访存百分比却不高。它是带宽受限还是延迟受限？该怎么改？**

答：是**访存延迟受限**，不是显存带宽受限。`long_scoreboard` 说明 warp 在等 L1TEX 长延迟访存返回，而带宽本身并未打满[[4]](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)。优化方向不是缩减数据字节数，而是通过提高占用率、循环展开（指令级并行）或异步预取流水来隐藏访存延迟。

**6. H100 SXM 上一个 FP32 核的算术强度高于 20、低于 295 FLOP/byte，它受算力还是带宽限制？换成 BF16 Tensor Core 的核呢？**

答：H100 SXM 的稠密 FP32 脊点为 $`67 / 3.35 = 20.0\;\text{FLOP/byte}`$，因此该 FP32 核位于 FP32 脊点右侧，**受 FP32 算力限制**；换成 BF16 Tensor Core 后，稠密脊点升至 $`989 / 3.35 \approx 295.2\;\text{FLOP/byte}`$，同样算术强度落在脊点左侧，转为**受显存带宽限制**[[5]](https://www.nvidia.com/en-us/data-center/h100/)[[6]](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.html)。

### 下一步

到这里，已经能从整卡监控、时间线空隙一路下钻到单个 kernel 的 Roofline 和停顿原因。在深度学习实践中，大量微核发射空隙、隐式同步点和算子拆碎都源自框架运行时的默认行为——算子如何分派、多流怎么同步、CUDA Graph 与 `torch.compile` 怎样把碎片合并成整图，全部交给 GPU-15（[GPU-15｜单机｜PyTorch 运行时](./15-runtime.md)）。

## 参考文献

按正文首次引用顺序编号，资料截至 2026 年 11 月中。

[1] NVIDIA, nvidia-smi documentation [docs.nvidia.com/deploy/nvidia-smi/index.html](https://docs.nvidia.com/deploy/nvidia-smi/index.html)

[2] NVIDIA, Nsight Systems User Guide [docs.nvidia.com/nsight-systems/UserGuide/index.html](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)

[3] NVIDIA Technical Blog, Getting Started with CUDA Graphs (2019) [developer.nvidia.com/blog/cuda-graphs/](https://developer.nvidia.com/blog/cuda-graphs/)

[4] NVIDIA, Nsight Compute Profiling Guide [docs.nvidia.com/nsight-compute/ProfilingGuide/index.html](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)

[5] NVIDIA, H100 Tensor Core GPU [www.nvidia.com/en-us/data-center/h100/](https://www.nvidia.com/en-us/data-center/h100/)

[6] Williams, Waterman, Patterson. Roofline: An Insightful Visual Performance Model for Floating-Point Programs and Multicore Architectures, UCB/EECS-2008-134 (2008) [www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.html](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.html)

[7] NVIDIA, DCGM User Guide: Feature Overview [docs.nvidia.com/datacenter/dcgm/latest/user-guide/feature-overview.html](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/feature-overview.html)

[8] PyTorch Blog, Accelerating PyTorch with CUDA Graphs (2021) [pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/](https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/)

[9] NVIDIA, Nsight Compute CLI [docs.nvidia.com/nsight-compute/NsightComputeCli/index.html](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html)

[10] NVIDIA Developer, ERR_NVGPUCTRPERM: Permission issue with Performance Counters [developer.nvidia.com/nvidia-development-tools-solutions-err_nvgpuctrperm-permission-issue-performance-counters](https://developer.nvidia.com/nvidia-development-tools-solutions-err_nvgpuctrperm-permission-issue-performance-counters)

[11] PyTorch, torch.profiler documentation [docs.pytorch.org/docs/main/profiler.html](https://docs.pytorch.org/docs/main/profiler.html)

[12] PyTorch Tutorials, PyTorch Profiler recipe [docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe.html](https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe.html)

[13] NVIDIA, NVTX (NVIDIA Tools Extension Library) [nvidia.github.io/NVTX/](https://nvidia.github.io/NVTX/)

---

[在 Colab 里跑本章 CPU 练习](https://colab.research.google.com/github/zyaochen/zero-to-gpu/blob/main/colab/14-profiling.ipynb) · 上一章：[GPU-13｜单机｜NVLink 与 NVSwitch](./13-nvlink.md) · [目录](./README.md) · 下一章：[GPU-15｜单机｜PyTorch 运行时](./15-runtime.md)
