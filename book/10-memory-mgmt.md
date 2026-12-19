# GPU-10｜系统｜显存管理

> 🎯 **这篇文档解决什么问题**：作业跑起来之后，最常见的中断是显存不够。OOM 时手边常有三个对不上的数字：`nvidia-smi`、`memory_allocated`、`memory_reserved`；分配器为了凑出大块会同步回收缓存，让 GPU 停下来等；训练要多少显存、推理一个长请求会不会拖垮整个进程，也常常靠猜。本篇按 PyTorch 文档、分配器作者的说明、ZeRO 和 Korthikanti 等人的论文，讲清分配器怎样分块、碎片和 OOM 重试从哪来、几个分配器选项各管什么、怎样用 snapshot 定位，以及训练和推理的显存账怎么算、怎么省。

**使用方式**：第 1 章分清三个显存数字。第 2 到 5 章讲分配器：分块、碎片与重试、`PYTORCH_ALLOC_CONF`、`expandable_segments`。第 6 章讲 snapshot。第 7、8 章算训练显存并用重算降激活，第 9 章讲推理服务，第 10 章给核对清单、代码练习和自测。

**代码**：配套目录 [`../10-memory-mgmt/`](../10-memory-mgmt/) 包含 [`sim_alloc.py`](../10-memory-mgmt/sim_alloc.py)（512 B 对齐、严格 < 1 MiB / `>= 1 MiB` 两池分界、2M/20M/2M 倍数段申请、切分合并与 `inactive_split` 追踪）、[`sim_oom_retry.py`](../10-memory-mgmt/sim_oom_retry.py)（ZeRO $`16\Psi`$ 模型状态 + Korthikanti 激活预算、OOM 同步回收重试链与报错解析）和 [`test_memory_mgmt.py`](../10-memory-mgmt/test_memory_mgmt.py)（13 条单元测试），纯 Python 标准库可跑。

**主线位置**：GPU-00（[GPU-00｜索引｜从 0 开始 GPU 优化：路线、章节与练习](./README.md)）建立了时间账 $`T = T_{\text{compute}} + W_{\text{mem}} + W_{\text{host}} + W_{\text{comm}} + W_{\text{idle}}`$。GPU-09（[GPU-09｜系统｜驱动、CUDA 兼容与 Xid](./09-driver.md)）处理了作业起不来、中途掉卡。本篇处理作业内部的显存：分配器频繁向 CUDA 要显存、同步回收缓存时 GPU 在等，记在 $`W_{\text{mem}}`$；OOM 让作业中断，记在 $`W_{\text{idle}}`$。显存够用之后，下一个问题是数据怎样在主机和 GPU 之间搬运，交给 GPU-11（[GPU-11｜系统｜PCIe、NUMA 与 GPUDirect](./11-pcie-gdr.md)）。

## 导读：先给结论

- **三个数字各管一层**。`allocated` 是张量占用，`reserved` 是分配器手里的缓存，`nvidia-smi` 还算上缓存的空闲块和其他库的分配；`empty_cache()` 只还未用的缓存（第 1 章）[[1]](https://docs.pytorch.org/docs/main/notes/cuda.html)[[2]](https://zdevito.github.io/2022/08/04/cuda-caching-allocator.html)。
- **分配器的目标是稳态下不再调 `cudaMalloc`**。请求按 512 字节取整，严格小于 1 MiB 进 `small` 池，向 CUDA 一次要 2 MiB 或 20 MiB，再切分、合并、按流缓存（第 2 章）[[2]](https://zdevito.github.io/2022/08/04/cuda-caching-allocator.html)。
- **碎片让空闲够了也分配失败**。分配器不能挪块，只能 `cudaFree` 可归还的空闲缓存后重试，`cudaFree` 会同步整张卡；`retries` 频繁说明没到稳态（第 3 章）[[2]](https://zdevito.github.io/2022/08/04/cuda-caching-allocator.html)[[3]](https://arxiv.org/pdf/1910.02054)。
- **每个分配器选项对应一种问题**。`max_split_size_mb` 是最后手段，`roundup_power2_divisions` 对付形状变化，`garbage_collection_threshold` 提前回收（第 4 章）[[1]](https://docs.pytorch.org/docs/main/notes/cuda.html)。
- **`expandable_segments` 让段能增长**。它依赖 CUDA 10.2 的虚拟内存接口，针对 batch 变化留下的段尾空隙，仍是实验性选项（第 5 章）[[1]](https://docs.pytorch.org/docs/main/notes/cuda.html)[[4]](https://developer.nvidia.com/blog/introducing-low-level-gpu-virtual-memory-management/)。
- **先算账再调分配器**。混合精度 Adam 每参数 16 字节，7B 模型状态 112 GB；每层激活 $`sbh(34 + 5as/h)`$ 字节，选择性重算只多 2.7% FLOPs 就省下 70% 激活（第 6 到 8 章）[[3]](https://arxiv.org/pdf/1910.02054)[[5]](https://arxiv.org/pdf/2205.05198)。
- **推理服务把 OOM 限制在一个请求**。设进程上限并让超限分配直接抛异常，框架拒掉这个请求；KV cache 交给分块管理（第 9 章）[[1]](https://docs.pytorch.org/docs/main/notes/cuda.html)[[6]](https://arxiv.org/abs/2309.06180)。

![显存问题四步走：看对数字，分清碎片，算清需求，限住影响](assets/10-memory-mgmt/fig-01.svg)

**与系列其他文档的分工**：GPU-08（[GPU-08｜硬件｜注意力内核](./08-attention.md)）讲 FlashAttention：它在反向时于片上重算注意力，不保存完整的注意力矩阵，作用上接近对第 7 章激活里的 $`5as/h`$ 一项做选择性重算。GPU-14（[GPU-14｜单机｜性能分析与 Profiling](./14-profiling.md)）讲 profiling，显存时间线之外的 kernel 间隙在那里看。GPU-15（[GPU-15｜单机｜PyTorch 运行时](./15-runtime.md)）讲 PyTorch 运行时。GPU-21（[GPU-21｜LLM｜训练并行：TP、PP、DP、ZeRO 与 FP8](./21-train-parallel.md)）讲 ZeRO、FSDP 和张量并行的通信代价。GPU-23（[GPU-23｜LLM｜推理系统：KV cache、PagedAttention 与 PD 分离](./23-inference.md)）讲 KV cache 和 PagedAttention 的分块细节。

## 第 1 章 显存在等什么：三个数字说的不是一回事

GPU-09 讲的是作业起不来、中途掉卡。作业跑起来之后，最常见的中断是显存不够：OOM 直接让作业退出，而接近 OOM 时分配器的回收动作又会让 GPU 停下来等。本章先分清三个常被混用的显存数字，再看分配器为什么会让 GPU 等。

### allocated、reserved 和 nvidia-smi

PyTorch 用缓存分配器管理显存，好处是释放显存时不需要设备同步[[1]](https://docs.pytorch.org/docs/main/notes/cuda.html)。代价是看数字时要分三层：

- **allocated**：`memory_allocated()` 返回活跃张量实际占用的显存[[1]](https://docs.pytorch.org/docs/main/notes/cuda.html)。它包含对齐取整，例如 1 字节的分配按 512 字节计[[2]](https://zdevito.github.io/2022/08/04/cuda-caching-allocator.html)。
- **reserved**：`memory_reserved()` 返回分配器向 CUDA 申请并持有的全部显存[[1]](https://docs.pytorch.org/docs/main/notes/cuda.html)，包括已经空出来、但留着复用的块。
- **nvidia-smi**：分配器缓存着的空闲显存，在 `nvidia-smi` 里照样显示为已用[[1]](https://docs.pytorch.org/docs/main/notes/cuda.html)。cuBLAS、cuDNN、NCCL 自己也会直接向 CUDA 申请工作区显存[[2]](https://zdevito.github.io/2022/08/04/cuda-caching-allocator.html)，这部分不在 `reserved` 里，但会计入 `nvidia-smi`。

所以看到 `nvidia-smi` 快满了，不能直接断定模型装不下——减小 batch 后 `nvidia-smi` 往往依旧显示高占用，因为缓存分配器默认把用过的块留在缓存池中复用。判断真实余量应在训练脚本里打印 `max_memory_allocated()` 和 `max_memory_reserved()`。`torch.cuda.empty_cache()` 只把未使用的空闲缓存还给 CUDA 给其他进程用，既不会减少张量占用，也不会让 PyTorch 自身多出可用显存[[1]](https://docs.pytorch.org/docs/main/notes/cuda.html)。

![三个显存数字逐层包含：张量占用、分配器缓存、整张卡](assets/10-memory-mgmt/fig-02.svg)

### 分配器触发 GPU 等待的根因

缓存分配器的设计目标是尽快进入稳态：程序稳定跑几步后，不再调用 `cudaMalloc` 和 `cudaFree` 向 CUDA 申请或归还显存[[2]](https://zdevito.github.io/2022/08/04/cuda-caching-allocator.html)。PyTorch 依赖 CPU 跑在 GPU 前面来隐藏 Python 解释器开销，而 `cudaMalloc` 尤其是 `cudaFree` 会触发设备同步，直接打断这种超前发射[[2]](https://zdevito.github.io/2022/08/04/cuda-caching-allocator.html)。为此，PyTorch 用过 $`N`$ 字节就会一直缓存这 $`N`$ 字节，直到用户显式释放或显存紧张被迫回收[[2]](https://zdevito.github.io/2022/08/04/cuda-caching-allocator.html)。

进入稳态后，显存分配几乎零等待；偏离稳态则有两种代价——反复调 `cudaMalloc` 开新段，或在显存吃紧时把缓存 `cudaFree` 还给 CUDA 再重试、强行同步整张卡（第 3 章）。两者都记在时间账的 $`W_{\text{mem}}`$ 上；真正 OOM 导致作业中断，则记在 $`W_{\text{idle}}`$ 上。

## 第 2 章 分配器的分块机制：取整、两个池、切分与合并

要读懂碎片和 OOM 报错，先要知道分配器手里的显存是怎么组织的。本章按 PyTorch 核心开发者写的分配器指南，讲一次分配从请求到拿到块的过程。指南描述的是 2022 年 8 月时的核心机制[[2]](https://zdevito.github.io/2022/08/04/cuda-caching-allocator.html)，细微策略以实际使用的 PyTorch 版本为准。

### 两次取整与两池分界

第一次取整在请求进来时：默认向上取整到 512 字节的倍数[[1]](https://docs.pytorch.org/docs/main/notes/cuda.html)。第二次在缓存找不到合适块、分配器需要向 CUDA 要新段时：至少要 2 MiB 的倍数，以便后续切分复用[[2]](https://zdevito.github.io/2022/08/04/cuda-caching-allocator.html)：

- 严格小于 1 MiB 的请求：归入 `small` 池，向 CUDA 一次申请 2 MiB 段；
- 1 MiB 到 10 MiB 的请求（含正好 1 MiB）：归入 `large` 池，向 CUDA 一次申请 20 MiB 段；
- 大于 10 MiB 的请求：归入 `large` 池，向 CUDA 申请向上取整到 2 MiB 倍数的段[[2]](https://zdevito.github.io/2022/08/04/cuda-caching-allocator.html)。

把小于 1 MiB 的小张量隔离在独立的 `small` 池，是为了避免它们把 `large` 池里的大段切得支离破碎[[2]](https://zdevito.github.io/2022/08/04/cuda-caching-allocator.html)。用 [`../10-memory-mgmt/sim_alloc.py`](../10-memory-mgmt/sim_alloc.py) 测试恰好 1 MiB（1,048,576 字节）的边界请求，可以看到它进入 `large` 池并触发一个 20 MiB 的新段：

```bash
python3 ../10-memory-mgmt/sim_alloc.py allocate --request-bytes 1048576
```

```text
请求                 1,048,576 字节
对齐后                1,048,576 字节（对齐到 512 B）
选择池          large 池（< 1,048,576 B 进 small，>= 1 MiB 进 large）
段大小               20,971,520 字节
分配ID         1
位置           seg1

已分配                1,048,576 字节
已保留               20,971,520 字节
段内空闲              19,922,944 字节
利用率                    5.00%
```

### 最佳适配、切分、合并与按流缓存

找块采用最佳适配（best-fit）：在目标池里找能装下请求的最小空闲块[[2]](https://zdevito.github.io/2022/08/04/cuda-caching-allocator.html)。若找到的块比请求大，就把尾部多余部分切下来放回空闲池；释放时若同一段内前后相邻块也空闲，就合并回更大的连续块[[2]](https://zdevito.github.io/2022/08/04/cuda-caching-allocator.html)。

缓存是按 CUDA 流（stream）分开维护的，每个流各自复用自己的块，只有显存紧张时才清空所有缓存做重新平衡[[2]](https://zdevito.github.io/2022/08/04/cuda-caching-allocator.html)。在多流并发代码里，如果张量在流 A 上分配、在流 B 上读取，务必调用 `tensor.record_stream(stream_b)` 或做显式流同步[[2]](https://zdevito.github.io/2022/08/04/cuda-caching-allocator.html)——否则分配器只认流 A 的完成状态，可能在流 B 还没读完时就把同一块显存覆写给后续张量，引发难以复现的偶发数值错误；并且块释放后也始终回到分配它的原始流[[2]](https://zdevito.github.io/2022/08/04/cuda-caching-allocator.html)。判断分配模式是否健康，一个直接信号就是看 `reserved` 是否在训练前几步之后拉平不再上涨。

![一次分配的路径：512 字节取整，按大小分池，向 CUDA 按块要](assets/10-memory-mgmt/fig-03.svg)

## 第 3 章 碎片与 OOM 重试：空闲显存够，也会分配失败

触发 OOM 时，剩余可用显存未必真的耗尽。ZeRO 论文观察到，训练中不同张量的生命周期交错，显存会逐步碎片化；缺少足够大的连续块就会触发分配失败，即便总空闲显存远大于本次请求[[3]](https://arxiv.org/pdf/1910.02054)。本章讲 PyTorch 分配器遇到这种情况的内部重试链，以及怎样从统计指标把容量不足和碎片区分开。

### 碎片从哪来

缓存块多了以后，可能总空闲很大，但每个空闲块都比新请求小一点——尤其是某一步突然用了更大的 batch 或更长的序列，新分配全是上一步的放大版[[2]](https://zdevito.github.io/2022/08/04/cuda-caching-allocator.html)。用户态分配器不能搬动已有张量，只有 CUDA 驱动能通过改 GPU 页表重整物理页[[2]](https://zdevito.github.io/2022/08/04/cuda-caching-allocator.html)。

更顽固的一类碎片叫 `inactive_split`：一个大段里只要还夹着哪怕一个小活跃张量，整个段就无法归还 CUDA，段里其余大片空闲字节全被钉死[[2]](https://zdevito.github.io/2022/08/04/cuda-caching-allocator.html)。统计里的 `inactive_split_bytes` 记的正是这类从大段切出、当前空闲却因为同段有活跃邻居而在 OOM 重试时交不出去的显存[[2]](https://zdevito.github.io/2022/08/04/cuda-caching-allocator.html)。

### OOM 前的重试链

当缓存找不到合适块、且向 CUDA 调 `cudaMalloc` 申请新段也失败时，分配器不会立刻崩溃：它先等待所有跨流事件完成，再把缓存里所有可归还的整段空闲块 `cudaFree` 还给 CUDA，然后重试一次 `cudaMalloc`；仍失败才抛 `OutOfMemoryError`[[2]](https://zdevito.github.io/2022/08/04/cuda-caching-allocator.html)。`cudaFree` 会同步整张 GPU，代价极高；统计里的 `cudaMalloc retries` 如果在训练中持续往上走，即便没有真的 OOM，也意味着分配器始终没进稳态、一直在悄悄制造整卡同步等待[[2]](https://zdevito.github.io/2022/08/04/cuda-caching-allocator.html)。

运行 [`../10-memory-mgmt/sim_oom_retry.py`](../10-memory-mgmt/sim_oom_retry.py) 可以清楚看到 `inactive_split` 与同步回收在重试链里的作用：

```bash
python3 ../10-memory-mgmt/sim_oom_retry.py retry \
  --capacity-gb 80 --allocated-gb 60 --total-reserved-gb 76 \
  --inactive-split-gb 4 --max-free-block-gb 3 --request-gb 12
```

```text
当前状态：容量 80.00 GB，reserved 76.00 GB，allocated 60.00 GB，空闲缓存 16.00 GB（其中 inactive_split 4.00 GB 不可归还，可归还 12.00 GB），未预留 4.00 GB
请求：12.00 GB
第 1-2 步失败：缓存最大块 3.00 GB 且未预留 4.00 GB 均不足 12.00 GB，触发 cudaMalloc 重试
重试 1（同步整卡 + cudaFree 可归还缓存）：回收 12.00 GB（inactive_split 4.00 GB 被活跃块钉住无法归还），设备可用增至 16.00 GB
重试成功（cudaMalloc retries +1，本次产生整卡同步等待 W_mem）

结论：经历 1 次同步回收重试后成功（注意监控 cudaMalloc retries）
```

如果把上面命令里的 `--request-gb` 改成 18（此时总空闲明明还有 20 GB），由于 4 GB 的 `inactive_split` 被活跃块钉死无法归还，回收后设备可用仅 16 GB，就会立刻触发典型的碎片型 OOM。

![OOM 之前的重试：先同步回收所有空闲缓存，再试一次](assets/10-memory-mgmt/fig-04.svg)

### 读统计：容量不够还是碎片

用 `torch.cuda.memory_stats()` 或 `torch.cuda.memory_summary()` 查看核心字段[[2]](https://zdevito.github.io/2022/08/04/cuda-caching-allocator.html)，不要只扫一眼报错里的“free 还剩几 GiB”就下结论是碎片——报错时刻的剩余空闲很可能本来就不够装下一步的激活峰值。稳妥的判读顺序：

- **`allocated` 已逼近卡容量**：属于真实容量不足，改分配器参数无济于事，应去第 7、8 章削减模型状态或启用激活重算。
- **`reserved` 明显大于 `allocated`，且 `inactive_split_bytes` 占大头**：属于碎片问题，去第 4、5 章调分配器或查 snapshot。
- **未 OOM 但 `cudaMalloc retries` 持续增长**：隐性 $`W_{\text{mem}}`$ 同步等待，必须排查形状抖动或缓存水位。

OOM 多发生在前向接近尾声、反向尚未开始之际，此时为反向保存的临时张量最多[[2]](https://zdevito.github.io/2022/08/04/cuda-caching-allocator.html)。若要编写临时异常恢复逻辑，清空缓存必须在 `except` 块之外进行——因为异常对象和栈帧在离开 `except` 块前一直持有局部张量引用，在处理器内部调 `empty_cache()` 根本释放不了它们[[2]](https://zdevito.github.io/2022/08/04/cuda-caching-allocator.html)。

## 第 4 章 PYTORCH_ALLOC_CONF：几个开关各管一种浪费

分配器的行为由环境变量 `PYTORCH_ALLOC_CONF` 控制，旧名 `PYTORCH_CUDA_ALLOC_CONF` 只为兼容保留[[1]](https://docs.pytorch.org/docs/main/notes/cuda.html)，格式是逗号分隔的 `选项:值`。切忌把网上流传的一长串参数整包抄进环境变量——每个开关只针对特定类型的浪费，盲目叠在一起不仅省不了显存，还会拖慢每步耗时，甚至切到 `cudaMallocAsync` 后部分参数会被静默忽略。正确做法是先按第 3 章统计定性，每次只改一个开关，同时对照 `reserved` 峰值、`retries` 和每步耗时。

### 碎片：`max_split_size_mb`

它禁止分配器切分大于该阈值的块，可以减少大段被小张量钉住的碎片，救回一些勉强够用的作业；但性能代价随分配模式从零到显著不等[[1]](https://docs.pytorch.org/docs/main/notes/cuda.html)。官方文档把它明确定义为**最后手段**，仅用于因 OOM 中止、且观测到大量 `inactive_split` 块的作业[[1]](https://docs.pytorch.org/docs/main/notes/cuda.html)。

### 大小不一：`roundup_power2_divisions` 与 `max_non_split_rounding_mb`

默认按 512 字节取整对小张量很合适，但遇到大小相近的变长张量时会产生大量尺寸略有不同的大块，复用率急剧下降[[1]](https://docs.pytorch.org/docs/main/notes/cuda.html)。`roundup_power2_divisions` 把请求向上归并到 2 的幂区间等分点：例如分 4 份时，1024 到 2048 之间只有 1024、1280、1536、1792 四个档位，1200 字节的请求会统一取整到 1280[[1]](https://docs.pytorch.org/docs/main/notes/cuda.html)。也支持按尺寸区间分段设置，如 256 MB 以下分 1 份、256–512 MB 分 2 份、512 MB–1 GB 分 4 份、更大分 8 份[[1]](https://docs.pytorch.org/docs/main/notes/cuda.html)。代价是内部取整浪费：分 1 份平均浪费每次分配的 1/4，分 2 份平均浪费 1/8[[2]](https://zdevito.github.io/2022/08/04/cuda-caching-allocator.html)。

`max_non_split_rounding_mb` 放宽不可切分块的复用容差。默认只允许 20 MB 容差，因此 512 MB 请求只能复用 512–532 MB 的块[[1]](https://docs.pytorch.org/docs/main/notes/cuda.html)；适当调大后能复用更大的空闲块，少走昂贵的 `cudaMalloc`。

![PYTORCH_ALLOC_CONF：每个开关对一种浪费](assets/10-memory-mgmt/fig-05.svg)

### 多进程与服务：`garbage_collection_threshold` 与其他开关

`garbage_collection_threshold` 让分配器在显存占用超过比例阈值时主动回收旧的空闲块（默认 1.0 表示不提前回收；文档示例设为 0.8 即超过 80% 开始回收），避免逼到极限时触发代价极高的整卡同步全量回收[[1]](https://docs.pytorch.org/docs/main/notes/cuda.html)。`per_process_memory_fraction` 把单进程可用显存限制在设备可用显存的指定比例内，用于多进程共卡或服务端限流（第 9 章）[[1]](https://docs.pytorch.org/docs/main/notes/cuda.html)。

另有两项排查和后端开关：`backend` 默认 `native`，也可切换为依赖 CUDA 11.4+ 的 `cudaMallocAsync`，切换后 `max_split_size_mb` 等几个原生分配器参数会被忽略[[1]](https://docs.pytorch.org/docs/main/notes/cuda.html)；使用 `compute-sanitizer` 或 `cuda-memcheck` 排查越界访问时，可设 `PYTORCH_NO_CUDA_MEMORY_CACHING=1` 关闭缓存以尽早暴露精确的非法地址[[1]](https://docs.pytorch.org/docs/main/notes/cuda.html)。

## 第 5 章 expandable_segments：让段能长大，而不是再开一段

第 4 章的开关都在“块怎么切、怎么取整”上做文章。`expandable_segments` 换了一个思路：让分配器向 CUDA 要的段本身可以增长。它目前仍是实验性选项，默认关闭[[1]](https://docs.pytorch.org/docs/main/notes/cuda.html)。本章讲它解决的是哪种碎片，以及背后的 CUDA 虚拟内存接口。

### batch 一变，每层都留一条缝

默认情况下，大于 2 MiB 的分配按请求大小直接调用 `cudaMalloc`[[1]](https://docs.pytorch.org/docs/main/notes/cuda.html)。当每步形状固定或是固定尺寸的整数倍时，原有段能完美复用——因此形状完全固定的训练作业打开 `expandable_segments` 往往看不到显存下降。

真正会出问题的是 batch 或序列长度每步小幅波动的场景（如动态合批推理）[[1]](https://docs.pytorch.org/docs/main/notes/cuda.html)。先按 batch $`N`$ 分配；下一步跑 $`N - 1`$ 原段装得下；再跑 $`N + 1`$ 时，一部分张量能塞进旧段但塞不满，在段尾留下一条用不上的空隙，直到放不下时又被迫 `cudaMalloc` 开新段；一个 50 层以上的模型会把这套空隙重复 50 次以上，显存紧张时这些段尾缝隙还收不回来[[1]](https://docs.pytorch.org/docs/main/notes/cuda.html)。

### 一个流一个段，按需往后接

打开 `PYTORCH_ALLOC_CONF=expandable_segments:True` 后，分配器尽量让每个流只维护一个可增长的大段[[1]](https://docs.pytorch.org/docs/main/notes/cuda.html)。跑 $`N + 1`$ 时，张量沿着这个大段顺序往后铺，铺满了再追加物理显存接到段尾，彻底消除了每层一条的段尾空隙。

段能在线性虚拟地址上连续增长，依赖 CUDA 10.2 引入的低层虚拟内存管理接口[[4]](https://developer.nvidia.com/blog/introducing-low-level-gpu-virtual-memory-management/)。它把 `cudaMalloc` 拆成四步：`cuMemCreate` 按硬件对齐粒度创建物理显存句柄，`cuMemAddressReserve` 预留一段连续虚拟地址，`cuMemMap` 将物理句柄映射到虚拟地址，`cuMemSetAccess` 配置设备访问权限[[4]](https://developer.nvidia.com/blog/introducing-low-level-gpu-virtual-memory-management/)。预留足够宽的虚拟地址空间后，物理页就可以一块一块无缝往后接。

![expandable_segments：段尾空隙从每层一条，变成一个流一个段往后接](assets/10-memory-mgmt/fig-06.svg)

## 第 6 章 snapshot：看清每一块显存是谁分配的

统计数字能告诉你“有多少”，告诉不了你“是谁”。PyTorch 的显存 snapshot 记录每一次分配和释放，并附带分配时的 Python 调用栈[[7]](https://docs.pytorch.org/docs/main/torch_cuda_memory.html)。

### 三行代码抓一份，记得设上限并按需启停

采集记录时切忌开着默认配置跑完整场训练：Python 调用栈记录的默认上限是 `sys.maxsize`，每条记录占几 KB，长作业很快就会耗尽整台机器的主机内存，并导出大到难以打开的 GB 级文件[[7]](https://docs.pytorch.org/docs/main/torch_cuda_memory.html)。正确写法是显式设定 `max_entries`，只在可疑的那几步前后开启、导出后立刻关闭，顺带比对 `device_memory_used()` 与 `memory_reserved()` 之间的差额[[7]](https://docs.pytorch.org/docs/main/torch_cuda_memory.html)：

```python
import torch

# 仅在可疑的几步前后开启，显式限制条数防止撑爆主机内存
torch.cuda.memory._record_memory_history(max_entries=100_000)
try:
    run_suspect_steps()
finally:
    torch.cuda.memory._dump_snapshot("my_snapshot.pickle")
    torch.cuda.memory._record_memory_history(enabled=None)

# 核对 PyTorch 分配器之外的原始显存占用（cuBLAS/cuDNN/NCCL 工作区等）
reserved = torch.cuda.memory_reserved()
raw_used = torch.cuda.device_memory_used()
print(f"allocator reserved={reserved/1e9:.2f} GB, outside_pytorch={(raw_used - reserved)/1e9:.2f} GB")
```

把导出的 `my_snapshot.pickle` 拖进 `pytorch.org/memory_viz` 即可可视化——该工具是纯本机运行的 JavaScript 页面，不会上传任何数据[[7]](https://docs.pytorch.org/docs/main/torch_cuda_memory.html)。

### 两个视图与它的盲区

- **Active Memory Timeline**：展示单卡所有活跃张量随时间的起伏，悬停任意色块即可看到分配调用栈和地址，专门用来找峰值时刻是被哪行代码撑起来的[[7]](https://docs.pytorch.org/docs/main/torch_cuda_memory.html)。
- **Allocator State History**：左侧是分配器事件时间线，点选任意时刻，右侧展示当时每个 `cudaMalloc` 段怎么被切成活跃块与空闲块，一眼就能看出大段里是不是夹着钉死回收的小张量[[7]](https://docs.pytorch.org/docs/main/torch_cuda_memory.html)。

![snapshot：三行代码抓下来，两个视图分别找峰值和碎片](assets/10-memory-mgmt/fig-07.svg)

注意 snapshot 的盲区：它默认只看得到经过 PyTorch 缓存分配器的显存，直接调用 `cudaMalloc`、`cuMemCreate` 或第三方绑定分配的显存（如 NCCL 通信缓冲、cuBLAS 工作区）不在其中[[7]](https://docs.pytorch.org/docs/main/torch_cuda_memory.html)。用上面代码里的 `torch.cuda.device_memory_used() - torch.cuda.memory_reserved()` 即可量出这部分“分配器之外”的真实开销。

## 第 7 章 训练显存账：模型状态和激活各占多少

前六章讲分配器怎样管显存。本章换个角度：一个训练任务到底需要多少显存。选卡和排 OOM 时最常犯的低级错误，就是只算参数——按“7B 模型 BF16 权重只占 14 GB”直接拿单卡开跑，结果立刻 OOM。只有把**模型状态**和**激活**两笔账都算清，才能判断 OOM 是需求超标还是分配器没管好。

### 模型状态：每个参数 16 字节

ZeRO 论文按混合精度 Adam 记账[[3]](https://arxiv.org/pdf/1910.02054)：BF16/FP16 参数 $`2\Psi`$ 字节、BF16/FP16 梯度 $`2\Psi`$ 字节，加上优化器状态 $`K\Psi`$ 字节（FP32 主权重副本 $`4\Psi`$ + 一阶动量 $`4\Psi`$ + 二阶方差 $`4\Psi`$，故 $`K = 12`$），合计每参数 16 字节：

$$M_{\text{states}} = 2\Psi + 2\Psi + 12\Psi = 16\Psi \;\text{bytes}$$

论文里 1.5B 参数的 GPT-2 仅模型状态就至少要 24 GB[[3]](https://arxiv.org/pdf/1910.02054)；放到 7B 模型上则是 $`16 \times 7 = 112\;\text{GB}`$，单张 80 GB 卡连模型状态都装不下，还没算激活。所以大模型训练必须把模型状态切到多卡上。ZeRO 论文给出的 7.5B 参数、64 路数据并行实算表[[3]](https://arxiv.org/pdf/1910.02054)：

| 数据并行 64 路，7.5B 参数 | 每卡模型状态 | 切分了什么 |
|---|---|---|
| 标准数据并行 | 120 GB | 不切 |
| ZeRO-1 优化器状态切分（$`P_{os}`$） | 31.4 GB | 优化器状态 |
| ZeRO-2 再切梯度（$`P_{os+g}`$） | 16.6 GB | 优化器状态、梯度 |
| ZeRO-3 再切参数（$`P_{os+g+p}`$） | 1.88 GB | 优化器状态、梯度、参数 |

切到 ZeRO-3 之后模型状态只剩 1.88 GB，激活立刻成为显存主角。

![7B 模型训练：模型状态 112 GB，激活约 30.6 GB](assets/10-memory-mgmt/fig-08.svg)

### 激活：每层 $`sbh(34 + 5as/h)`$ 字节

Korthikanti 等人给出了 16 位激活下 Transformer 每层激活显存的精确估算公式[[5]](https://arxiv.org/pdf/2205.05198)：

$$M_{\text{act,layer}} = s b h \left(34 + \frac{5 a s}{h}\right) \;\text{bytes}$$

其中 $`s`$ 是序列长度，$`b`$ 是微批大小，$`h`$ 是隐藏维，$`a`$ 是注意力头数，16 位每元素 2 字节已并入系数[[5]](https://arxiv.org/pdf/2205.05198)。$`34`$ 对应线性层、LayerNorm、dropout 等固定部分，$`5as/h`$ 对应随序列长度增长的注意力分数与 softmax 部分。配合张量并行 + 序列并行（并行度 $`t`$），每卡激活可进一步除以 $`t`$[[5]](https://arxiv.org/pdf/2205.05198)。

取典型 7B 配置（32 层、$`s = 2048`$、$`b = 1`$、$`h = 4096`$、$`a = 32`$），$`5as/h = 80`$，单层激活约 0.956 GB，32 层合计 30.60 GB。用 [`../10-memory-mgmt/sim_oom_retry.py`](../10-memory-mgmt/sim_oom_retry.py) 可以把完整账本一次打出来：

```bash
python3 ../10-memory-mgmt/sim_oom_retry.py membudget --params-billion 7 --layers 32 --seq 2048 --dmodel 4096
```

```text
训练显存预算（bf16 + adamw，DP=1，ZeRO-0，TP=1，重算=none）
分项                              每卡显存       占比
------------------------------------------------
参数                          14.00 GB     9.8%
梯度                          14.00 GB     9.8%
优化器状态                       84.00 GB    58.9%
  └─ 模型状态小计                112.00 GB    78.5%
激活（16-bit）                  30.60 GB    21.5%
------------------------------------------------
每卡总计                       142.60 GB   100.0%

模型规格：7.0B 参数，32 层，s=2048，b=1，h=4096，a=32
对照 H100 SXM（80 GB HBM）：超出单卡容量（需 ZeRO/FSDP、张量并行或激活重算）
```

## 第 8 章 激活重算：拿计算换显存

第 7 章算出 7B 模型哪怕单条样本也要 30.60 GB 激活。少存激活的直接办法是重算（activation checkpointing）：前向时丢弃部分中间结果，反向用到时再算一次。一遇到 OOM 就盲目给所有层开全量重算，往往会把线性层这些最贵的矩阵乘也重跑一遍、让每步耗时暴涨三成以上；合理的做法是按性价比分档选重算策略。

### 全量重算：显存最少，时间多三到四成

全量重算只在每个 Transformer 层的边界保存输入，$`L`$ 层激活总量降到 $`2 s b h L`$ 字节[[5]](https://arxiv.org/pdf/2205.05198)。按第 7 章配置只需 $`2 \times 2048 \times 4096 \times 32 \approx 0.54\;\text{GB}`$，比 30.60 GB 少了一个多量级。代价是反向时整层前向要重跑一次，论文实测开销可达 30% 到 40% 的计算时间[[5]](https://arxiv.org/pdf/2205.05198)。

### 选择性重算：只重算注意力那一块

Korthikanti 等人指出，$`5as/h`$ 那一项（注意力分数、softmax、dropout）占掉激活的大头，但每元素浮点计算量极少[[5]](https://arxiv.org/pdf/2205.05198)。只重算这部分，每卡激活降到 $`34 s b h L / t`$ 字节：在 GPT-3 和 MT-NLG 上分别省下 70% 和 65% 的激活，只增加 2.7% 和 1.6% 的 FLOPs[[5]](https://arxiv.org/pdf/2205.05198)。

套回第 7 章的 7B 配置（$`5as/h = 80`$），选择性重算把激活从 30.60 GB 直接压到 9.13 GB，省下 $`80 / (34 + 80) \approx 70.2\%`$。与序列并行联用时，激活总占用降为五分之一，重算执行时间开销较全量重算减少 90% 以上，530B 模型的 MFU 从全量重算的 42.1% 提升到 54.2%[[8]](https://arxiv.org/abs/2205.05198)。

![激活重算：选择性重算省七成，全量重算省得最多但多花三到四成时间](assets/10-memory-mgmt/fig-09.svg)

### PyTorch 中的激活重算用法

- **`torch.utils.checkpoint`**：包裹指定子模块不存中间张量，反向时重新执行；官方文档推荐显式传入 `use_reentrant=False`[[9]](https://docs.pytorch.org/docs/2.15/checkpoint.html)。
- **选择性激活检查点（SAC）**：在 `checkpoint` 之上按算子类型决定保留还是重算，典型策略是保留 `matmul` 这类高算力算子输出、重算逐元素与注意力轻量算子[[10]](https://pytorch.org/blog/activation-checkpointing-techniques/)。
- **编译器显存预算**：在 `torch.compile` 下通过 `torch._dynamo.config.activation_memory_budget = 0.5` 指定预算比例，由编译器自动挑选重算哪些算子[[10]](https://pytorch.org/blog/activation-checkpointing-techniques/)。

## 第 9 章 推理服务：一个请求 OOM，不该拖垮整个进程

训练作业 OOM 了可以从 checkpoint 重启。推理服务不一样：一个超长请求触发 OOM 如果拖垮整个进程，同卡所有在途请求都会一起失败。服务端的要求是把进程显存上限管死，单个请求超限就干净拒掉它，其余请求不受波及。

### 给进程设上限，超了直接抛

`PYTORCH_ALLOC_CONF` 里有两项专门配合服务场景使用[[1]](https://docs.pytorch.org/docs/main/notes/cuda.html)：

- **`per_process_memory_fraction`**：把单进程可用显存限制为设备可用显存的指定比例（0 到 1）。
- **`throw_on_cudamalloc_oom`**：超过上限的分配直接跳过第 3 章的同步回收重试链，立即抛出 `OutOfMemoryError`。

官方推荐组合写法为 `PYTORCH_ALLOC_CONF="per_process_memory_fraction:0.95,throw_on_cudamalloc_oom:True"`[[1]](https://docs.pytorch.org/docs/main/notes/cuda.html)。切忌在服务端捕获 OOM 后调用 `empty_cache()` 再重试同一个请求——`empty_cache()` 和重试链一样会调 `cudaFree` 同步整张卡，把同一张卡上所有并发在途请求的尾延迟全部拖崩。正确做法是捕获异常后直接拒掉这个超限请求，把缓存水位控制交给平时的阈值回收。

### 提前回收，避开同步的全量回收

`garbage_collection_threshold` 让分配器在显存使用超过阈值（例如 0.8 即 80%）时主动回收旧的未用缓存块，避免触顶时被迫执行代价高昂的同步全量回收（`release_cached_blocks`）[[1]](https://docs.pytorch.org/docs/main/notes/cuda.html)。默认值是 1.0（不提前回收）[[1]](https://docs.pytorch.org/docs/main/notes/cuda.html)。

![推理服务：超限的请求直接抛异常、被拒，其余请求照常](assets/10-memory-mgmt/fig-10.svg)

### KV cache：推理显存的主角

大模型推理真正的显存大头是 KV cache。每个请求的 KV cache 体积庞大且随生成步数动态增长[[6]](https://arxiv.org/abs/2309.06180)；若按最大上下文长度提前连续预留，内部碎片和重复存储会吃掉大量显存并锁死并发批大小。PagedAttention 把 KV cache 切成固定大小的物理块按需分配，让 vLLM 做到 KV cache 几乎零浪费、吞吐提升 2 到 4 倍[[6]](https://arxiv.org/abs/2309.06180)。分页块表与前缀共享的完整细节留给 GPU-23（[GPU-23｜LLM｜推理系统：KV cache、PagedAttention 与 PD 分离](./23-inference.md)）。

## 第 10 章：上线前核对清单、代码练习与自测

把前九章的显存三口径、分配器统计、参数开关、snapshot 以及训练与推理显存预算收束成一张核对清单，并用配套模拟器亲手验证。

### 核对清单

| 检查项 | 怎样查 | 通过的标志 |
|---|---|---|
| 三个数字分开记 | 同时记 `max_memory_allocated`、`max_memory_reserved` 和 `nvidia-smi`（第 1 章） | 三者的差额都能解释 |
| 没有频繁的重试 | `memory_stats()` 里的 `cudaMalloc retries`（第 3 章） | 稳态下不再增长 |
| 碎片有据可查 | `inactive_split_bytes`；snapshot 的 Allocator State History（第 3、6 章） | 大块没有被小张量钉住 |
| 分配器设置有理由 | 每个 `PYTORCH_ALLOC_CONF` 选项对应一个观测到的问题（第 4、5 章） | `max_split_size_mb` 只在大量 inactive split 时使用 |
| 峰值能对上账 | $`16\Psi`$ 模型状态加 $`sbh(34 + 5as/h)`$ 激活（第 7 章） | 实测峰值与估算差额可解释 |
| 重算策略有取舍 | 先选择性重算，再整层重算（第 8 章） | 峰值下降，每步时间增量可接受 |
| 服务端 OOM 只影响一个请求 | `per_process_memory_fraction`、`throw_on_cudamalloc_oom`（第 9 章） | 注入超长请求，只有它被拒 |

### 代码练习

进入 [`../10-memory-mgmt/`](../10-memory-mgmt/)，以下练习只需 Python 3.9+ 标准库即可直接运行：

1. **验证 512 B 对齐与严格 1 MiB 两池分界**：依次运行 `python3 sim_alloc.py allocate --request-bytes 1`、`python3 sim_alloc.py allocate --request-bytes 1048576` 和 `python3 sim_alloc.py sequence --pattern "512K,1M,2M,1M"`，确认 1 字节对齐到 512 B 并从 `small` 池申请 2 MiB 段、正好 1 MiB 进 `large` 池申请 20 MiB 段，以及顺序释放后 `allocated` 归零而 `reserved` 保持 22 MiB。
2. **模拟碎片压力与 `inactive_split` 导致的 OOM**：运行 `python3 sim_alloc.py fragstress --iterations 100 --seed 42` 观察被活跃块钉住的 `inactive_split_bytes`；再用 `python3 sim_oom_retry.py retry --capacity-gb 80 --allocated-gb 60 --total-reserved-gb 76 --inactive-split-gb 4 --max-free-block-gb 3 --request-gb 18` 复现“总空闲 20 GB 却因 4 GB `inactive_split` 导致 18 GB 请求 OOM”，并运行 `python3 sim_oom_retry.py oom-pattern` 解析报错字符串。
3. **核算 7B/7.5B 训练显存与 ZeRO/重算收益**：分别运行 `python3 sim_oom_retry.py membudget --params-billion 7 --layers 32 --seq 2048 --dmodel 4096` 与 `--recompute selective`、`--recompute full`，对比激活显存从 30.60 GB 降至 9.13 GB 再降至 0.54 GB；再运行 `python3 sim_oom_retry.py membudget --params-billion 7.5 --dp 64 --zero-stage 3 --recompute selective` 复现 ZeRO 论文 64 路数据并行每卡 1.88 GB 模型状态。
4. **跑通全部单元测试**：执行 `python3 test_memory_mgmt.py`，确认全部 13 条单元测试通过。

### 自测题

**1. `nvidia-smi` 的读数比 `max_memory_reserved` 高，`max_memory_reserved` 又比 `max_memory_allocated` 高很多。这两个差额分别可能来自哪里？**

答：前者来自 PyTorch 缓存分配器之外的 CUDA 显存占用，主要是 CUDA 上下文以及 cuBLAS、cuDNN、NCCL 等库自己申请的工作区（也可用 `device_memory_used() - memory_reserved()` 核对）；后者是 PyTorch 缓存分配器留在手里待复用的空闲块（包括空闲整段与 `inactive_split` 碎片）。

**2. 一个 1 字节的张量，`allocated_bytes` 记多少？如果它是 `small` 池里第一次分配，`reserved` 会增加多少？**

答：`allocated_bytes` 记 512 字节（请求向上对齐到 512 B 倍数）；由于严格小于 1 MiB 进 `small` 池且是首次分配，分配器向 CUDA 申请一个 2 MiB 的新段，`reserved` 增加 2 MiB（2,097,152 字节）。

**3. 训练时 `cudaMalloc retries` 持续增长，说明什么？先看哪个指标，再用哪个工具？**

答：说明分配器没有进入稳态，反复因申请新段失败而触发 `cudaFree` 同步整卡回收缓存，在制造隐性的 $`W_{\text{mem}}`$ 停顿。先看 `memory_stats()` 中的 `allocated_bytes` 和 `inactive_split_bytes` 判断是容量逼近上限还是碎片，再用 `_record_memory_history` 与 `_dump_snapshot` 导出并在 `memory_viz` 的 Active Memory Timeline 与 Allocator State History 中定位具体调用栈和被钉住的大段。

**4. 什么情况下才用 `max_split_size_mb`？为什么文档说它是最后手段？**

答：只有在作业因碎片发生 OOM 且统计确认存在大量 `inactive_split` 块时才考虑使用。因为它禁止切分大于阈值的大块，虽能减少碎片，但会显著降低缓存复用率、视分配模式引入明显的性能退化。

**5. 70 亿参数模型用混合精度 Adam，模型状态多少？$`s = 2048`$、$`h = 4096`$、$`a = 32`$、32 层、微批 1，激活约多少？选择性重算后呢？**

答：模型状态按 $`16\Psi`$ 算为 112 GB（参数 14 GB + 梯度 14 GB + FP32 优化器状态 84 GB）。无重算时 $`5as/h = 80`$，每层 $`2048 \times 4096 \times 114 \approx 0.956\;\text{GB}`$，32 层激活约 30.60 GB。选择性重算去掉 $`5as/h`$ 项后降至 $`34sbhL \approx 9.13\;\text{GB}`$（省下约 70.2%）。

**6. 推理服务要求一个超长请求 OOM 时不影响其他请求，`PYTORCH_ALLOC_CONF` 怎么设？为什么不在捕获异常后调 `empty_cache()` 重试？**

答：设置 `per_process_memory_fraction:0.95,throw_on_cudamalloc_oom:True`（可配合 `garbage_collection_threshold:0.8` 平时回收）。不调 `empty_cache()` 重试是因为 `empty_cache()` 底层调用 `cudaFree` 会同步整张 GPU，卡住同一张卡上所有并发在途请求并导致尾延迟急剧飙升。

### 下一步

显存够用之后，数据还要从主机搬到显存，多卡之间也要交换数据。主机和 GPU 之间的 PCIe 链路、CPU 的 NUMA 布局，以及绕过主机内存的 GPUDirect，交给 GPU-11（[GPU-11｜系统｜PCIe、NUMA 与 GPUDirect](./11-pcie-gdr.md)）。

## 参考文献

按正文首次引用顺序编号，资料截至 2026 年 11 月中。

[1] PyTorch. CUDA semantics（main 文档） [docs.pytorch.org/docs/main/notes/cuda.html](https://docs.pytorch.org/docs/main/notes/cuda.html)

[2] DeVito. A guide to PyTorch’s CUDA Caching Allocator (2022) [zdevito.github.io/2022/08/04/cuda-caching-allocator.html](https://zdevito.github.io/2022/08/04/cuda-caching-allocator.html)

[3] Rajbhandari et al. ZeRO: Memory Optimizations Toward Training Trillion Parameter Models. SC (2020) [arxiv.org/pdf/1910.02054](https://arxiv.org/pdf/1910.02054)

[4] NVIDIA Technical Blog. Introducing Low-Level GPU Virtual Memory Management (2020) [developer.nvidia.com/blog/introducing-low-level-gpu-virtual-memory-management/](https://developer.nvidia.com/blog/introducing-low-level-gpu-virtual-memory-management/)

[5] Korthikanti et al. Reducing Activation Recomputation in Large Transformer Models. arXiv 2205.05198 (2022) [arxiv.org/pdf/2205.05198](https://arxiv.org/pdf/2205.05198)

[6] Kwon et al. Efficient Memory Management for Large Language Model Serving with PagedAttention. SOSP (2023) [arxiv.org/abs/2309.06180](https://arxiv.org/abs/2309.06180)

[7] PyTorch. Understanding CUDA Memory Usage（main 文档） [docs.pytorch.org/docs/main/torch_cuda_memory.html](https://docs.pytorch.org/docs/main/torch_cuda_memory.html)

[8] Korthikanti et al. Reducing Activation Recomputation in Large Transformer Models（摘要页） [arxiv.org/abs/2205.05198](https://arxiv.org/abs/2205.05198)

[9] PyTorch. torch.utils.checkpoint（2.15 文档） [docs.pytorch.org/docs/2.15/checkpoint.html](https://docs.pytorch.org/docs/2.15/checkpoint.html)

[10] PyTorch Blog. Current and New Activation Checkpointing Techniques in PyTorch [pytorch.org/blog/activation-checkpointing-techniques/](https://pytorch.org/blog/activation-checkpointing-techniques/)

---

[在 Colab 里跑本章 CPU 练习](https://colab.research.google.com/github/zyaochen/zero-to-gpu/blob/main/colab/10-memory-mgmt.ipynb) · 上一章：[GPU-09｜系统｜驱动、CUDA 兼容与 Xid](./09-driver.md) · [目录](./README.md) · 下一章：[GPU-11｜系统｜PCIe、NUMA 与 GPUDirect](./11-pcie-gdr.md)
