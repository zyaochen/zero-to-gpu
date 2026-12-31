# GPU-36｜集群｜TPU 底层编程与 Collective Matmul：Pallas、RDMA 与计算通信流水线重叠

> 🎯 **这篇文档解决什么问题**：大模型张量并行（TP）每层都要做通信与矩阵乘交替，串行执行会把三成以上时间白白烧在通信等待 $`W_{\text{comm}}`$ 上。把视角跳出单一 GPU，落到 Google TPU v5p 的显式片上架构与 Pallas 内核编程模型，能看清两个在异构超节点上完全通用的硬核规律：第一，只有先统一「单向链路、每芯双向聚合与拓扑跳数」三套口径，才不会把 ICI 与 NVLink 混比错判；第二，把分块重排成 Chunk-Major 并用双 Semaphore 异步 RDMA 把 Ring All-Gather 与 Reduce-Scatter 揉进相邻 GEMM 的流水线，同时在层间保持分片状态消掉独立 All-Gather，就能把 32 层 TP MLP 的暴露通信等待压缩到不到 1%。

**使用方式**：第 1 章对齐 TPU v5p 与 NVIDIA H100、Blackwell 的互联带宽、拓扑与显式 VMEM 口径；第 2 章拆解 Pallas 的编译期追踪语义、对称地址空间 RDMA、双 DMA Semaphore 与防环形死锁规则；第 3 章核算四种 Reduce-Scatter 算法的字节账并验证 Ring 原语与双向双环扩展；第 4 章推导 Chunk-Major 布局、All-Gather-Matmul 与 Matmul-Reduce-Scatter 流水线重叠、多层分片级联以及向 GPU NVSHMEM 的跨平台迁移；第 5 章给出配套 CPU 模拟器的全部实测输出、工程排查清单与自测题。

**代码**：配套目录 [`36-tpu-pallas-collective-matmul/`](../36-tpu-pallas-collective-matmul/) 包含 `sim_tpu_collective_matmul.py`（TPU v5p ICI 与 NVLink 4、5 统一规格账本、四种 Reduce-Scatter 流量对比、位级精确的 Ring All-Gather 与双缓冲 Reduce-Scatter 仿真、TP MLP Collective Matmul 重叠与多层级联计时）和 `test_gpu36.py`（纯 Python 3.10+ 标准库，CPU 直接运行），在线运行见 [Colab 入口](https://colab.research.google.com/github/zyaochen/zero-to-gpu/blob/main/colab/36-tpu-pallas-collective-matmul.ipynb)。

**🧭 主线位置**：在 GPU-00（[GPU-00｜索引｜从 0 开始 GPU 优化：路线、章节与练习](./README.md)）的时间账 $`T = T_{\text{compute}} + W_{\text{mem}} + W_{\text{host}} + W_{\text{comm}} + W_{\text{idle}}`$ 中，GPU-13（[NVLink 与 NVSwitch](./13-nvlink.md)）、GPU-18（[NCCL](./18-nccl.md)）和 GPU-21（[训练并行](./21-train-parallel.md)）讲 NVIDIA 体系下的集合通信与重叠。本篇是这条通信主线的跨硬件延伸：切进 TPU 显式 DMA 与 Pallas 底层编程，完整推导「计算与集合通信融进单一内核」的 Collective Matmul 流水线账本，这套 Chunk-Major 分块与层间分片级联方法同样适用于 GPU 侧 NVSHMEM 与 Symmetric Memory 内核优化。

## 导读：先给结论

- **先统一口径再比互联（第 1 章）**：TPU v5p 单条 ICI 链路单向约 92 GB/s、每芯片 6 条链路双向聚合 **1,200 GB/s**，跨 3D Torus 可扩展至 8,960 芯片；对比 H100 NVLink 4（900 GB/s 双向、8 卡 NVSwitch 全互联）与 Blackwell NVLink 5（1,800 GB/s 双向、NVL72 全互联），核心分野不在纸面速率，而在 **3D Torus 邻接单跳 vs Switch 全互联** 以及 **128 MiB 显式 VMEM vs 硬件多级缓存**。
- **双 Semaphore 与「先全 Start 再 Wait」（第 2 章）**：TPU SPMD 对称地址空间允许源设备零握手直接 RDMA 写入目标 VMEM，但发送缓冲可覆写（`send_sem`）与接收缓冲可读（`recv_sem`）必须由两枚独立 DMA Semaphore 分别守卫；且所有设备必须先统一入队 `start()` 再进入等待，否则环形互等立即死锁。
- **Ring 算法贴合 Torus 物理边（第 3 章）**：4 节点对全张量 $`S`$ 做 Reduce-Scatter 时，朴素全广播消耗 12S、中心 Root 消耗 3.75S，而直发 Owner 与 Ring 均压到理论下限 3S；但直发在 3D Torus 上触发多跳争用，唯有 Ring 全程只走邻接单跳且与 GEMM 分块步调严格匹配。
- **Chunk-Major 重排解锁单次对齐 DMA（第 4 章）**：对 `[256, 1024]` 行主序张量直接列切会产生步长 1,024 的碎片访存；将其重排为 `[4, 256, 256]` Chunk-Major 布局后，每个 128 KiB 切片在片上完全连续且满足 TPU 原生 `(8, 128)` 向量寄存器对齐，可走单次全速 DMA。
- **计算盖住通信与多层级联消掉层间 All-Gather（第 4 章）**：在 TP=4、$`B = 256, H = 1024, F = 4096`$、BF16 下，单核矩阵乘下界 9.34 μs（每步 2.33 μs）大于 3 步 Ring ICI 通信下界 4.27 μs（每步 1.42 μs），流水线重叠可隐藏 **100%** 通信耗时；更进一步让层间激活保持 `[256, 256]` 分片状态、把 All-Gather 融进下一层首矩阵乘，32 层总耗时从串行 871.1 μs 压到 601.8 μs，达到纯计算理论下限的 **99.3%**。

📎 与系列其他文档的分工：NVLink 与单机多卡通信见 GPU-13（[NVLink 与 NVSwitch](./13-nvlink.md)）；NVL72 整柜域拓扑与端口守恒见 GPU-27（[NVL72 与 Grace-Blackwell](./27-nvl72.md)）；NCCL Ring 与 Tree 协议见 GPU-18（[NCCL](./18-nccl.md)）；非 NVIDIA 算力宏观选型对照见姐妹系列 `llm-atlas` 的 LLM-36。本篇专注 TPU 硬件模型、Pallas RDMA 原语与 Collective Matmul 内核流水线。

## 第 1 章 TPU 硬件模型与 ICI、NVLink 统一口径

看惯了 GPU 的 SIMT 多 Warp 并发和硬件 L1、L2 缓存，初读 TPU 代码最容易踩坑的地方，在于把 GPU 的隐式硬件调度直觉照搬过来。TPU 采用的是**单线程超长指令字（VLIW）加显式软件管理片上内存**的设计哲学，把硬件硅片面积尽可能让给脉动矩阵阵列和集中式片上 SRAM，而把指令捆绑、双缓冲预取与通信同步的职责显式交给编译器和内核作者。

### 1.1 TPU v5p 的计算、屋顶线与显式两级内存

一颗 TPU v5p 芯片内部集成 **2 个 TensorCore**，每个 TensorCore 都是一个宽发射单线程 VLIW 处理器。同一时钟周期内，一条 VLIW 指令包可以并行向标量单元（Scalar Unit）、向量处理单元（VPU）、脉动阵列矩阵乘单元（MXU）以及异步 DMA 引擎发射互不干扰的操作，省去了 GPU SM 上庞大的 Warp 调度器、大面积记分牌与海量线程上下文寄存器文件：

- **算力与 HBM 屋顶线口径**：单芯片 BF16 稠密矩阵乘峰值约 **459 TFLOPS**（折合每个 TensorCore 约 **230 TFLOPS**），外接每芯片 **95 GB** 的 HBM2e（芯片级聚合带宽约 **2,765 GB/s**，单核约 1,382 GB/s）。按 GPU-02 的脊点公式计算，TPU v5p 的 BF16 芯片级屋顶线脊点落在 $`459 \times 10^{12} / (2765 \times 10^9) \approx 166`$ FLOP/B。也就是说，只要单次片上矩阵乘块能把每搬入 1 字节 HBM 数据放大到 166 次以上浮点运算，MXU 就能彻底摆脱 HBM 带宽墙进入计算受限区。
- **向量寄存器原生分块**：FP32 向量寄存器以 `(8, 128)` 为原生网格形状（8 个 sublane 乘 128 个 lane，共 1,024 个元素）。MXU 脉动阵列则以 128 × 128 为原生硬件脉冲尺寸。任何片上内核的张量分块维度只有对齐 `(8, 128)` 的整数倍，才能避免向量通道补零浪费；若是奇异维度（例如列宽 100），编译器被迫自动补齐到 128 列，平白损失 22% 的片上有效带宽与算力。
- **集中式显式 VMEM 与缓冲预算**：每个 TensorCore 独享高达 **64 MiB** 的片上 SRAM 暂存区（VMEM，整芯片合计 **128 MiB**），芯片内**不设硬件管理的透明 L1 或 L2 缓存**，也不靠几十个活跃 Warp 轮换来隐藏访存延迟。程序员或编译器（XLA 与 Pallas）必须显式用异步 DMA 指令在 HBM 与 VMEM 之间搬运分块，并用 RDMA 加硬件 Semaphore 在芯片间直接收发 VMEM 数据。

这笔 64 MiB 单核片上预算在实战中意义极大。对比之下，H100 全卡 132 个 SM 的共享内存总和上限仅约 30.1 MiB（每 SM 最多 228 KiB），且被物理切碎在 132 个彼此隔离的 SM 里，单个 CTA 很难常驻完整的多兆字节中间权重与双缓冲通信槽；而在 TPU v5p 上，单层 TP=4 MLP 的 `[1024, 4096]` BF16 权重切片只占 8 MiB，输入输出激活与双缓冲 Ring 槽位合计不到 2 MiB，完全可以在 64 MiB VMEM 内从容排开三套流水缓冲区而不必反复回写 HBM。这正是 TPU 上编写手控 Collective Matmul 内核格外顺手的物理基础。

### 1.2 ICI 与 NVLink 统一口径对照

拿纸面参数对比 TPU 芯片间互联（ICI）和 NVIDIA NVLink 时，最常犯的错误是把「单向链路带宽」和「整芯双向聚合带宽」混在同一列。把三代主流超节点按同一标尺排开，真实差异立刻浮现：

![统一带宽口径后，TPU ICI 与 NVLink 的根本分野落在拓扑与片上 SRAM](assets/36-tpu-pallas-collective-matmul/fig-01.svg)

读懂这张表要看清三点系统级后果：
1. **单链路与双向聚合带宽**：TPU v5p 每芯片对外伸出 6 条 ICI 链路（沿三维网格的 ±X、±Y、±Z 六个方向），单链单向带宽约 **92 GB/s**（工程规格范围 90 到 100 GB/s）、单跳延迟约 **1 μs**，整芯片双向聚合达到 **1,200 GB/s**，介于 H100 NVLink 4（900 GB/s）与 Blackwell NVLink 5（1,800 GB/s）之间。
2. **Switch 全互联 vs 3D Torus 邻接网格**：NVSwitch 域内（8 卡 HGX 或 72 卡 NVL72）任意两张卡之间都是单跳全互联，做任意比例 All-to-All 通信不会发生中间卡转发争用，但需要昂贵的独立外部高速交换芯片与复杂铜缆背板；而 TPU 3D Torus 可零外部电交换机平滑扩展到 **8,960 颗芯片**（配合片间光电路开关 OCS 动态重配 3D 环面切片，并用扭曲环面 Twisted Torus 缩短对角线最长路径），但每颗芯片物理上只直连 6 个邻居，非邻接芯片通信必须多跳中转，吞吐对切片形状、对分带宽与集合算法映射极其敏感。
3. **软件栈边界**：NVIDIA 集群跨出 8 卡或 72 卡 NVSwitch 域后要切换协议栈走 InfiniBand 或 RoCE RDMA，带宽陡降一个量级；TPU 切片在 8,960 芯片以内全程共享统一 ICI 协议与硬件 RDMA 原语，同一套 Pallas 内核代码无需切换通信库即可在 4 芯、64 芯与千芯级切片上同构运行。

放进时间账：3D Torus 物理拓扑直接决定了在 TPU 上压低 $`W_{\text{comm}}`$ 的第一原则——**把集体通信尽量映射成只走邻接单跳的 Ring 流水，避免在高维 Torus 上盲目发起全对全直发**。

## 第 2 章 Pallas 编程模型、TPU RDMA 与双 Semaphore 同步

在 TPU 上写自定义底层通信加计算融合内核，标准工具是 JAX 生态下的 **Pallas**。与 Triton 类似，Pallas 让开发者用 Python 描述单个块级计算内核，再降级到 Mosaic 编译器生成底层 TPU 机器码。写对 Pallas 融合内核，必须先过「编译期追踪语义」、「网格与暂存声明」以及「双 Semaphore 同步」三道关。

### 2.1 编译期追踪语义、`BlockSpec` 与 `Ref`、`Value` 分界

Pallas 内核本质上是追踪式（Tracing）JAX 编译函数：Python 代码在编译阶段只执行一次，用来向编译器发射硬件指令流，而不是在芯片上逐行解释运行。这带来四条铁律：

1. **静态展开 vs 运行时控制流**：普通 Python 的 `if`、`for`、`while` 会在编译追踪期被彻底静态展开（非常适合展开步数已知的静态小环，例如 `for step in range(N_DEVICES - 1)`）；但凡分支条件依赖运行时张量数值或动态 `device_id`，必须改用 `pl.when`、`lax.cond` 或 `lax.fori_loop`。同样，普通 Python `print` 只会打印编译期 tracer 元信息，查看真机运行值必须用 `jax.debug.print`。
2. **`Ref` 与 `Value` 严格分离**：在 Pallas 内核里，指向 VMEM 或 HBM 缓冲区的对象是引用 `Ref`。对其执行切片 `x_ref.at[pl.ds(start, size)]` **只做地址偏移计算、不搬运任何数据**，返回的仍是 `Ref`，可直接作为 RDMA 的源或目的地址传入；只有显式下标读取 `x_ref[...]` 才会生成加载指令，把数据装进向量寄存器得到 `Value` 供算术运算或 `pl.dot` 消费；写回 VMEM 则通过 `out_ref[...] = val` 完成。
3. **网格与 `BlockSpec` 自动流水**：Pallas 通过 `pl.pallas_call(..., grid=(...), in_specs=[...], out_specs=[...], scratch_shapes=[...])` 将 HBM 张量自动分块双缓冲搬入 VMEM。其中 `in_specs` 与 `out_specs` 描述每个网格迭代坐标 `(i, j)` 需要哪块 HBM 窗口，由 Mosaic 编译器自动生成后台 HBM-to-VMEM DMA 预取；而跨步通信所需的持久化片上缓冲区（如 `carry_buf`、`recv_buf`）与硬件 DMA 字节计数器则通过 `scratch_shapes` 以 `pltpu.VMEM(shape, dtype)` 和 `pltpu.SemaphoreType.DMA` 显式申请，生命周期跨越整个内核而不被自动驱逐。
4. **HBM 同步与通信域隔离**：凡涉及多芯片集体通信的 Pallas 内核，通常配合 `jax.experimental.shard_map` 按逻辑设备轴（如 `axis_name="i"`）展开 SPMD 实例，并在 `pltpu.TPUCompilerParams(collective_id=...)` 中绑定唯一通信屏障编号，确保多芯片在同一时刻进入和离开对称片上内存窗口。

下面是一个精炼的 Pallas 单边异步 RDMA 交换骨架，浓缩了 `Ref` 切片、对称目标编号与双 Semaphore 的完整写法：

```python
def ring_step_rdma(src_ref, dst_ref, send_sem, recv_sem, next_dev):
    copy_op = pltpu.make_async_remote_copy(
        src_ref=src_ref,
        dst_ref=dst_ref,
        send_sem=send_sem,
        recv_sem=recv_sem,
        device_id=next_dev,
        device_id_type=pltpu.DeviceIdType.LOGICAL,
    )
    copy_op.start()       # 仅将异步 RDMA 写命令入队，立即返回给 MXU 做计算
    # ... 此处穿插本地分块矩阵乘 pl.dot(local_x, local_w) 掩盖传输延迟 ...
    copy_op.wait_send()   # 确认本地 src_ref 已被 DMA 读完，后续可安全覆写
    copy_op.wait_recv()   # 确认上游发往本地 dst_ref 的字节全部落盘，可供下一轮计算读取
```

### 2.2 对称地址空间 RDMA 与双 Semaphore 守卫规则

在 SPMD 多芯片执行模式下，所有 TPU 芯片运行同一份内核代码、持有完全对称的 VMEM 内存布局。这意味着源芯片不需要先向目标芯片发消息握手索要指针，可以直接发起单边 RDMA 写操作，把本地 `src_ref` 的字节流直送到目标逻辑编号 `dst_device_id` 的 `dst_ref` 缓冲区里。

以 4 节点两两配对交换为例，每个设备按 `my_id = lax.axis_index("i")` 计算对端编号：

$$
\text{pair}(d) = d + 1 - 2 \cdot (d \bmod 2)
$$

立刻无分支配出 `(0, 1)` 与 `(2, 3)` 两对。真正容易写死锁或写花内存的是异步同步顺序：一次芯片间 RDMA 涉及两块完全独立的片上内存，必须配齐两枚独立的 DMA Semaphore（`send_sem` 与 `recv_sem`）分别守卫各自的生命周期：

![TPU RDMA 必须双 Semaphore 分守收发缓冲，且先全 Start 再 Wait 防死锁](assets/36-tpu-pallas-collective-matmul/fig-02.svg)

- **`start()`**：把异步 RDMA 写命令推入硬件 DMA 队列并立即返回。此时本地 `src_ref` 正在被 DMA 引擎读出、不能覆写；本地 `recv_buf` 尚未收齐对端数据、不能读取。
- **`wait_send()`（守卫 `send_sem`）**：阻塞发送方，直到本地 DMA 引擎已经安全读走全部 `sizeof(src_ref)` 字节。它返回只代表**本地源缓冲区可以安全覆写或复用**，并不保证数据已经写完到达对端内存。
- **`wait_recv()`（守卫 `recv_sem`）**：阻塞接收方，直到硬件计数器确认对端发来的完整 `sizeof(dst_ref)` 字节已经落入本地目的缓冲区，此后本地 MXU 才能安全读取消费。

基于这两条语义，编写任何多节点双向或环形 RDMA 代码都必须死守「**先全 Start、再 Wait**」的顺序：所有参与设备必须先把各自的异步发送请求全部入队，然后再依次执行 `wait_send()` 与 `wait_recv()`。如果写成某台设备先等接收再发发送，整个环上所有设备同时卡在 `wait_recv()` 等上游发包，立刻触发永久环形死锁；而若为了图省事只留一个 `wait_recv()` 而删掉 `wait_send()`，下一轮计算提前覆写尚未发完的 `src_ref`，就会制造极难复现的间歇性数据损坏。更隐蔽的一种故障发生在跨步共享目标缓冲区时：若节点 0 算得极快、节点 1 尚未消费完第 0 轮收到的 `recv_buf`，节点 0 便冲进第 1 轮直接向节点 1 的同一块 `recv_buf` 覆盖写入，就会触发跨轮次写后读竞态。因此工程上要么按奇偶步做双接收槽乒乓（`recv_buf[step % 2]`），要么在循环边界通过轻量的接收就绪信号或对称双槽隔离确保下游消费完毕再允许上游覆写。

## 第 3 章 四种 Reduce-Scatter 流量账与双缓冲 Ring 实现

在 TP 层末尾把各卡局部矩阵乘结果归约并按特征维分片（Reduce-Scatter），以及在层首把分片拼接还原（All-Gather），构成了完整 Ring All-Reduce 的上下半场。理解为什么 Ring 是 3D Torus 上的唯一最优解，先看一笔 4 节点（全张量大小记作 $`S`$、末态每节点持有分片 $`S / 4`$）的网络总发送量账。

![Ring Reduce-Scatter 把 4 节点总流量压到下限 3S 且只走邻接单跳](assets/36-tpu-pallas-collective-matmul/fig-03.svg)

### 3.1 四种算法流量对比

1. **全张量广播**：每节点把完整张量 $`S`$ 发给其余 3 个节点，每节点发 3S，全网总流量高达 12S——四分之三的网络带宽都花在发送最终会被对端丢弃的非本地切片上。
2. **中心 Root 规约**：3 个非主节点各发完整 $`S`$ 给 Root（汇聚流量 3S），Root 算完再把 3 份 $`S / 4`$ 结果回发（0.75S），全网总流量 3.75S，不仅超出下限，还让 Root 节点的入出链路沦为单点拥塞瓶颈。
3. **直发 Owner（Direct All-to-All）**：每个节点把不属于自己的 3 个 $`S / 4`$ 切片直接发给各自目标节点，每节点发 0.75S、全网总流量刚好踩在理论下限 $`(N - 1) S / N \times N = 3S`$。但它要求任意两节点直接通信，在 3D Torus 上非邻接节点要跨多跳中转，争用共享中间链路。
4. **Ring Reduce-Scatter**：把 4 节点沿相邻物理边串成单向环（`next = (d + 1) mod 4`），分 3 步每步仅向紧邻下游发送 1 块 $`S / 4`$ 的累积部分和。全网总发送量同样死守理论最优 3S，每步 100% 走物理单跳邻边、所有链路负载均衡，而且每步收发一个分块的节奏天然可以与矩阵乘分块计算严丝合缝地交错重叠。

### 3.2 Ring All-Gather、双槽 Reduce-Scatter 与双向双环扩展

在 $`N`$ 设备上跑 `N - 1` 步单向 Ring 原语时，两个操作的片上 VMEM 缓冲设计有微妙差别：

- **Ring All-Gather（零额外 VMEM 暂存）**：输出缓冲区 `out_ref` 划分为 $`N`$ 个互不相交的切片槽，第 `step` 轮发送下标 `send_idx = (d + N - step) mod N`，接收下标 `recv_idx = (d + N - step - 1) mod N`。因为发送槽与接收槽永远指向不同的片上区域，直接原地读发写收即可，不占额外暂存空间。
- **Ring Reduce-Scatter（必须双槽隔离）**：每轮既要向外发送当前累计的部分和，又要接收上游传来的新部分和并与本地分块相加。如果发送和接收共用同一块缓冲区，并发 RDMA 读和写会直接发生内存别名踩踏。正确做法是在 VMEM 里显式开辟 `carry_buf`（存待发送的累积块）与 `recv_buf`（专收上游块）两枚独立槽位：首轮初始化 `carry_buf` 为下标 `(d + N - 1) mod N` 的本地切片，第 `step` 轮异步发 `carry_buf` 到 `next.recv_buf`，等双 Semaphore 齐备后，把本地 `recv_idx = (d + N - step - 2) mod N` 切片与 `recv_buf` 相加，末轮（`step == N - 2`）直写最终输出 `out_ref`，其余轮写回 `carry_buf` 供下一轮发出。

当单条物理轴具备**双向全双工 ICI 链路**（例如沿 `+X` 与 `-X` 两条独立物理光纤通道同时可发可收）时，还可以把上述单向环进一步升级为**双向双环（Bidirectional Ring）**：把每个分片沿特征维再一分为二，左半块走顺时针环 `next = (d + 1) mod N`，右半块同步走逆时针环 `prev = (d - 1 + N) mod N`。双环同时跑满一条物理轴的正反两个方向，把有效通信带宽翻倍、通信下界再砍一半（例如从 4.27 μs 压到 2.14 μs），唯一的工程代价是 VMEM 里要为左右两环分别维护一套 `send_sem`、`recv_sem` 与双槽缓冲区，且顺逆两环必须同时把 `start()` 入队完毕后再统一进入等待阶段。

第 5 章的纯标准库模拟器对单向 Ring All-Gather 与双槽 Reduce-Scatter 跑了位级精确仿真，Reduce-Scatter 最终结果与全局累加的误差为精确的 0.0。

## 第 4 章 Collective Matmul：Chunk-Major、流水线重叠与多层级联

把集合通信写成独立算子，哪怕单算子带宽跑到 100%，在端到端时间账上仍然白白暴露出整段 $`W_{\text{comm}}`$。**Collective Matmul** 的核心思想，是把 All-Gather 融进上行矩阵乘、把 Reduce-Scatter 融进下行矩阵乘，让 MXU 计算与 ICI RDMA 在同一个内核里并行跑满。

### 4.1 TP MLP 单层 Roofline 与时间下界核算

固定一组经典 TP=4 的两层 MLP 形状：`X = [256, 1024]`（每芯片仅持有输入分片 `[256, 256]`）、列切上行权重 `W1^i = [1024, 4096]`、行切下行权重 `W2^i = [4096, 1024]`，数据类型 BF16（2 字节），运行在 TPU v5p 单核（230 TFLOPS、ICI 单链 92 GB/s）：

- **单次矩阵乘计算下界**：每核完成一次 `[256, 1024] × [1024, 4096]` 的总计算量为 $`2 \times 256 \times 1024 \times 4096 \approx 2.1475 \times 10^9`$ FLOPs，理论计算时间下界为：

$$
T_{\text{comp}} = \frac{2.1475 \times 10^9}{230 \times 10^{12}} \approx 9.34\;\mu\text{s}
$$

- **单次 Ring 通信下界**：单分片大小 $`256 \times 256 \times 2 = 128\text{ KiB}`$，3 步 Ring 累计单向发送 384 KiB（393,216 字节），按 92 GB/s 折算通信时间下界为：

$$
T_{\text{comm}} = \frac{393{,}216}{92 \times 10^9} \approx 4.27\;\mu\text{s} \qquad (\text{每步约 } 1.42\;\mu\text{s})
$$

计算下界与通信下界之比达到 **2.18 倍**（$`9.34\;\mu\text{s}`$ 对 $`4.27\;\mu\text{s}`$）：如果串行执行，每次矩阵乘配通信至少耗时 13.61 μs，其中 31.4% 的时间被暴露的通信等待吃掉；一旦按 4 个分块交错流水，每步计算耗时 2.33 μs 稳稳大于每步通信 1.42 μs，**通信可以被 100% 藏在计算背后**，总耗时直接压回计算理论下限 9.34 μs。

### 4.2 Chunk-Major 布局：打通单次对齐 DMA

要把上面的理论重叠变成真机收益，必须先过数据布局关。如果激活张量按普通行主序 `[256, 1024]` 存放在 VMEM 里，按列切出 4 份 `[256, 256]` 切片时，每一行之间都夹着 768 个不属于本切片的元素（行步长 1,024），DMA 引擎被迫把一次 128 KiB 传输拆碎成 256 次跨步小拷贝，带宽瞬间腰斩。

![Chunk-Major 重排把跨步列切变成连续 (8, 128) 对齐的单次 DMA 块](assets/36-tpu-pallas-collective-matmul/fig-04.svg)

解法是提前把张量重排成 **Chunk-Major 布局**：经 `reshape(B, N, H // N)` 再 `transpose(1, 0, 2)` 变成 `[4, 256, 256]`。此时每块 128 KiB 的分片在物理地址上完全连续，且 256 同时是 8 与 128 的整数倍，严丝合缝贴合 TPU 原生 `(8, 128)` 向量寄存器与单次全速 DMA 对齐要求。对应的上行权重 $`W_1^i`$ 也可以离线一次性按第 0 维切成 `[4, 256, 4096]` 存放，运行时零转置直接用第 `c` 块输入乘以第 `c` 块权重，完全消除在线重排开销。

### 4.3 All-Gather-Matmul 与 Matmul-Reduce-Scatter 流水编排

利用矩阵乘沿归约维的块可加性 $`X W_1^i = \sum_{c=0}^{N-1} X_{\text{chunk}}[c] \cdot W_{1,\text{chunk}}^i[c]`$，上行融合核 **All-Gather-Matmul** 的四步交错节奏极其干净：

![每步计算 2.33 μs 完全盖住 1.42 μs ICI 传输，单层通信等待归零](assets/36-tpu-pallas-collective-matmul/fig-05.svg)

1. 第 0 步：在异步启动本地分片 `X[d]` 发往邻居的同时，MXU 立即计算本地第一块乘积 `out = X[d] @ W1[d]`（2.33 μs 计算完全吞掉 1.42 μs 的第 1 跳传输）；
2. 第 1 到 2 步：双 Semaphore 确认上一跳数据落位且发送槽空闲后，立刻启动下一跳 RDMA，同时把刚收到的远端分片乘以对应权重块累加到 `out`；
3. 第 3 步：收齐最后一块分片，完成末次乘加收口，无需额外通信。

下行融合核 **Matmul-Reduce-Scatter** 则采用了更巧妙的**按 Ring 消费顺序就地计算**策略：不再先算完完整的 `[4, 256, 256]` 中间部分和再做转置和通信（那样既浪费 VMEM 又暴露首步等待），而是先算第一个要发出的目标块 `send_buf = local1 @ W2[(d - 1) % 4]` 并立刻发起 `start()`，随即在传输途中就地计算下一轮待归约的本地块 `loc = local1 @ W2[(d - 2) % 4]`；等首跳抵达后把 `recv_buf + loc` 存入 `carry_buf` 发往下一跳，循环推进直到末步把 `recv_buf + loc` 直接写进本芯片持有的最终输出分片 `out_shard`。注意整个过程只需要 `carry_buf` 与 `recv_buf` 两块 128 KiB 暂存槽，把 VMEM 通信占用压缩到原来的二分之一。

### 4.4 多层串联与跨平台迁移边界

即便单层里做好了 Matmul-Reduce-Scatter，如果按传统思路在每层末尾再补做一次独立的 All-Gather 把激活还原成完整 `[256, 1024]` 传给下一层，那么每层之间仍会白白暴露出整整一条 4.27 μs 的独立 All-Gather 通信等待。

把视角拉高到多层 Transformer 堆叠，最漂亮的收口动作立刻水落石出：**让相邻层之间始终保持分片状态 `[256, 256]` 传递**，整个多层网络串联成如下对称级联：

$$
\text{out\_shard} = \text{Matmul-Reduce-Scatter}\Bigl(\,\text{GeLU}\bigl(\text{All-Gather-Matmul}(\text{prev\_shard},\; W_1^i)\bigr),\; W_2^i\,\Bigr)
$$

这样一来，每一层的 All-Gather 都被吸进了本层的 $`W_1`$ 矩阵乘，每一层的 Reduce-Scatter 都被吸进了本层的 $`W_2`$ 矩阵乘，层间不再有任何暴露的独立集合通信；只有在整个模型的最末一层需要不分片完整输出时，才在出口补做唯一一次收尾 All-Gather。如果层间穿插 RMSNorm 与残差连接，只要把归一化所需的局部平方和做一次极小的标量 All-Reduce（每 token 仅 4 字节，远小于激活张量），激活本身依然全程维持 `[B, H / N]` 分片状态（即 Megatron 体系中的 Sequence Parallelism 或 Feature-Sharded Residual 思想）。

![层间保持 Shard 级联消掉独立 All-Gather，32 层效率直逼 99.3%](assets/36-tpu-pallas-collective-matmul/fig-06.svg)

对照图 6 的 32 层实测账本（$`B = 256`$）：纯计算理论下限为 597.6 μs；全串行执行高达 871.1 μs（通信暴露浪费 45.8%）；只做单层 Reduce-Scatter 重叠而层间保留独立 All-Gather 仍需 734.3 μs；启用分片级联后总耗时直接落到 **601.8 μs**，相对串行提速 **1.45 倍**，逼近纯计算理论下限的 **99.3%**。

这套方法在硬件层面并不绑死在 TPU 上，可以一对一映射回 NVIDIA GPU 超节点（例如 PyTorch Symmetric Memory、NVSHMEM 与 Triton-Distributed）：

| 机制维度 | TPU v5p（Pallas + Mosaic） | NVIDIA H100、Blackwell（NVSHMEM、Symmetric Memory） |
|---|---|---|
| 对称内存分配 | SPMD VMEM `scratch_shapes` 对称地址 | `cudaMalloc` 加 NVLink 对等映射与 `SymmetricMemory` 句柄 |
| 单边异步写入 | `pltpu.make_async_remote_copy().start()` | NVSHMEM `put_nbi`、TMA 多播或显式 Copy Engine 异步写 |
| 收发双边同步 | 硬件 `send_sem` 与 `recv_sem` DMA 信号量 | PTX `mbarrier` 加对端信号旗标（Signal Flag）与内存栅栏 |
| 通信拓扑策略 | 严格邻接单跳 Ring（3D Torus） | NVSwitch 域内可选直发 All-to-All 或分块 Ring |
| 重叠算子边界 | 融合在单一 VLIW 内核中，零内核启动开销 | 单持久核内 CTA 分工（部分 CTA 搬运、其余 CTA 跑 MMA）或双流微块重叠 |

最后补一笔小批量在线解码的延迟墙账本：当批次 $`B`$ 从预填充的 256 骤降到在线解码的 8 甚至 1 时，单步矩阵乘计算时间随 $`B`$ 线性萎缩——$`B = 8`$ 时每步计算仅剩 $`2.33 \times 8 / 256 \approx 0.073\;\mu\text{s}`$，而单跳 ICI 链路延迟仍然卡在约 1 μs 的物理下限（NVLink 跨卡也有亚微秒级握手开销）。此时即便带宽项几乎为零，固定链路延迟也达到每步计算时间的 13 倍以上，通信从「带宽受限」瞬间堕入「延迟受限」，再精巧的流水线重叠也盖不住物理光速和协议握手耗时。因此在小批量解码场景下，工程上要么改用低 TP 度配更大 EP 或数据并行、要么转向投机解码拉高有效批次 $`B`$，把单步计算时长重新抬过单跳固定延迟门槛。

## 第 5 章 模拟器实测、工程排查清单与自测

运行配套纯标准库 CPU 模拟器与单元测试验证本章全部数值：

```bash
cd 36-tpu-pallas-collective-matmul
python3 test_gpu36.py -v
python3 sim_tpu_collective_matmul.py
```

### 5.1 模拟器真实运行输出

```text
=== TPU v5p ICI vs NVIDIA NVLink Unified Bandwidth Ledger ===
Platform             LinkUni(GB/s) AggBidir(GB/s)  Domain  SRAM(MiB)  Topology
TPU v5p ICI                   92.0         1200.0    8960      128.0  3D Torus (±X±Y±Z)
H100 NVLink 4                 25.0          900.0       8       30.1  NVSwitch All-to-All
Blackwell NVLink 5            50.0         1800.0      72       33.8  NVLink Switch NVL72

=== Reduce-Scatter Network Traffic Comparison (N=4, Full Tensor = S) ===
  全张量广播 (Naive Broadcast)        per_node=3.00S  total=12.00S  (发送会被丢弃的非本地切片)
  中心 Root 规约                     per_node=3.00S  total=3.75S  (Root 汇聚 (N-1)S 后回发 (N-1)S/N，负载不均)
  直发 Owner (Direct All-to-All)   per_node=0.75S  total=3.00S  (字节最优但在 Torus 上多跳争用)
  Ring Reduce-Scatter            per_node=0.75S  total=3.00S  (仅邻接单跳、带宽均衡、天然可与 GEMM 流水)
Bit-exact Collective Matmul (AG-Matmul + Matmul-RS) max abs err: 3.553e-15

=== TP MLP Collective Matmul Overlap (H=1024, F=4096, N=4, 230 TF/core, ICI 92 GB/s) ===
    B  ShardKiB  Tcomp(us)  Tcomm(us)    Serial   Overlap   Ratio  Hidden%
   64      32.0       2.33       1.07      3.40      2.33   2.18x   100.0%
  128      64.0       4.67       2.14      6.81      4.67   2.18x   100.0%
  256     128.0       9.34       4.27     13.61      9.34   2.18x   100.0%
  512     256.0      18.67       8.55     27.22     18.67   2.18x   100.0%

=== Multi-Layer Shard Cascade (Eliminating Inter-Layer All-Gather, B=256) ===
  L=4 : compute_floor=  74.7 us | serial= 108.9 us | exposed_AG=  91.8 us | cascaded=  79.0 us (vs serial 1.38x, eff=94.6%)
  L=8 : compute_floor= 149.4 us | serial= 217.8 us | exposed_AG= 183.6 us | cascaded= 153.7 us (vs serial 1.42x, eff=97.2%)
  L=32: compute_floor= 597.6 us | serial= 871.1 us | exposed_AG= 734.3 us | cascaded= 601.8 us (vs serial 1.45x, eff=99.3%)
```

注意表里一个有趣的尺度不变现象：当 `H`、`F` 与 `N` 固定而只变动批次大小 $`B`$ 时，单步矩阵乘计算量与单步通信字节数同时与 $`B`$ 成正比，因此理想计算通信比恒定维持在 **2.18 倍**；但在真实硬件上，当 $`B`$ 缩得很小（例如在线解码 $`B = 1`$ 到 8）时，每跳固定约 1 μs 的 ICI 链路延迟不再被带宽项盖住，通信会迅速从带宽受限转为**延迟受限**——此时可在 `sim_tpu_collective_matmul.py` 里调大 `ring_hop_overhead_us` 直接观察重叠率拐点如何跌落。

### 5.2 工程排查清单

1. **统一互联带宽口径**：做跨芯片选型表前，强制把单向链路带宽、每芯片双向聚合与扩展域跳数拆成独立列，禁止拿 NVLink 双向聚合直接除单链 TPU 单向带宽。
2. **严查 RDMA 入队与双 Semaphore 顺序**：所有参与芯片必须先全量 `start()`、再分别完成 `wait_send()` 与 `wait_recv()`；任何只等接收不等待发送完成、或未隔离 `carry_buf` 与 `recv_buf` 的实现都会在压力下出现数据污染。
3. **核对 Pallas 追踪期与运行期分支**：静态设备数循环用 Python `for` 展开，凡依赖运行时 `device_id` 或条件掩码的逻辑一律用 `lax.cond`、`pl.when` 或 `lax.fori_loop`；确认没有把 `Ref` 切片误当已加载的 `Value`。
4. **校验 Chunk-Major 对齐维度**：送入 ICI RDMA 与 MXU 前，确认每个分块物理连续且行列维度满足 `(8, 128)` 向量寄存器对齐，避免隐式跨步搬运拖垮片上吞吐。
5. **用极小批次复核延迟墙边界**：不要把大批量预填充下 100% 重叠结论直接外推到小批量在线解码，必须在 `B = 1..16` 下叠加单跳固定延迟重算重叠效率，必要时缩小 TP 并行度。
6. **端到端数值等价对拍**：将分片级联的 Collective Matmul 与未融合参照实现逐元素比对，在 FP64 与 FP32 下最大绝对误差应落在浮点舍入量级（如模拟器实测 `3.553e-15`）。

### 5.3 自测题（带参考答案）

1. **为什么在 TPU RDMA 里，`wait_send()` 和 `wait_recv()` 缺一不可？**
   答：它们守卫的是两块不同的物理缓冲区。`wait_send()` 只保证本地 DMA 已读完 `src_ref`，通知发送方可以安全覆写本地源缓冲；`wait_recv()` 才保证对端数据已经完整抵达本地 `dst_ref` 可供计算消费。少掉前者会覆写尚未发完的源数据，少掉后者会读到对端半截脏数据。
2. **直发 Owner 和 Ring Reduce-Scatter 的全网总流量都是 3S，为什么在 TPU 上优先选 Ring？**
   答：TPU 采用 3D Torus 邻接网格拓扑，芯片只直连 6 个物理邻居。直发 Owner 会让非邻接消息跨多跳争用中间链路，而 Ring 全程只走紧邻单跳，且每轮收发单个分块的节拍天然可以和矩阵乘分块流水重叠。
3. **为什么不直接对 `[256, 1024]` 行主序张量做列切，而要先转成 `[4, 256, 256]` Chunk-Major？**
   答：行主序下直接列切导致相邻两行之间间隔 1,024 个元素，DMA 被迫碎裂成数百次跨步小传输；重排为 Chunk-Major 后，每个 128 KiB 分块物理连续且严密对齐 TPU `(8, 128)` 原生向量寄存器，可走单次全速 DMA。
4. **Matmul-Reduce-Scatter 为什么要按 Ring 消费顺序就地计算分块，而不是先算完整个 `W2` 乘积再发？**
   答：先算完整乘积会先消耗整段计算时间再启动通信（丧失重叠机会），且必须在 VMEM 里多开辟一份完整 `[4, 256, 256]` 缓冲。按 Ring 顺序先算出首个待发送块立即入队 RDMA，在网络传输的同时就地算出下一轮本地待归约块，既省片上显存又把通信完整藏进计算。
5. **在 TP=4 MLP 上，为什么多层串联时要让层间保持分片状态 `[256, 256]`？**
   答：如果每层末尾用独立 All-Gather 拼回完整张量，每层之间就会多出一整段暴露在关键路径上的 4.27 μs 通信等待；保持分片状态后，下一层的 All-Gather 直接与下一层 $`W_1`$ 矩阵乘融合重叠，32 层整体效率从 81.4% 跃升至 99.3%。

---

上一篇：[GPU-35｜硬件｜编译器 Layout 建模与九步高性能 GEMM：从 Swizzle、Persistent Kernel 到动态扫描](./35-compiler-layouts-persistent-gemm.md) · [目录](./README.md) · [在 Colab 中运行本章代码](https://colab.research.google.com/github/zyaochen/zero-to-gpu/blob/main/colab/36-tpu-pallas-collective-matmul.ipynb) · 下一篇：[GPU-37｜集群｜分布式训练框架实战：FSDP2、Megatron-Core、TorchTitan 与千卡容错 MFU 账本](./37-distributed-training-frameworks.md)
