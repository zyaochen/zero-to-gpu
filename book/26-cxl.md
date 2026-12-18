# GPU-26｜系统｜CXL：一致性互连与 KV offload 工程化

> 🎯 **这篇文档解决什么问题**：KV cache 越来越大，HBM 放不下以后，KV 能挪到哪里、挪出去以后代价多大。本篇以 CXL 内存为例，说明它的协议和设备类型，按 Linux Access Coordinates 规则算清延迟与带宽，讲 Linux 里怎样配置 region、DAX 与 NUMA 节点，再用 Llama 3 70B 与 405B 的模拟器算例说明 CXL 内存适合停放和回载 KV、不适合在解码时逐步读取，最后讲怎样把它接进推理引擎。

> 💡 **扩展 GPU-23、GPU-11**：GPU-23（[GPU-23｜LLM｜推理系统：KV cache、PagedAttention 与 PD 分离](./23-inference.md)）提出 KV 分层卸载，GPU-11（[GPU-11｜系统｜PCIe、NUMA 与 GPUDirect](./11-pcie-gdr.md)）讲 PCIe 与 GPUDirect；本篇讲 KV 卸载到 CXL 内存时的互连参数和工程接口。

**使用方式**：第 1 章算容量账。第 2、3 章讲 CXL 协议与设备路径。第 4、5 章算延迟和带宽。第 6 章讲一致性和池化，第 7 章讲 Linux 配置。第 8、9 章讲 KV 卸载策略与引擎接入，第 10 章给清单、模拟器练习和自测。

**代码**：配套目录 [`26-cxl/`](../26-cxl/) 包含 `sim_cxl_kv.py`（HBM/主机 DRAM/CXL 三层容量账、Access Coordinates 延迟与最小带宽、流式读取 vs 回载 vs 重算拐点、写回策略流量）和 `test_gpu26.py`（纯 Python 3.9+ 标准库，CPU 直接运行），在线运行见 [Colab 入口](https://colab.research.google.com/github/zyaochen/zero-to-gpu/blob/main/colab/26-cxl.ipynb)。

**🧭 主线位置**：GPU-00（[GPU-00｜索引｜从 0 开始 GPU 优化：路线、章节与练习](./README.md)）建立了时间账 $`T = T_{\text{compute}} + W_{\text{mem}} + W_{\text{host}} + W_{\text{comm}} + W_{\text{idle}}`$。GPU-23 算出 KV 决定了能开多大的批，GPU-25（[GPU-25｜LLM｜投机解码：αK 与 MTP / EAGLE 谱系](./25-speculative.md)）用投机解码压缩解码的 $`W_{\text{mem}}`$。本篇处理 KV 放不下的情况：把暂时不用的 KV 停放到主机一侧，用一次回载的 $`W_{\text{host}}`$ 代替一次重算的 $`T_{\text{compute}}`$。GPU-27（[GPU-27｜硬件｜NVL72 与 Grace-Blackwell Superchip：打穿 TP=8](./27-nvl72.md)）接着讲 NVL72 怎样扩大 GPU 之间的高带宽域。

## 导读 · 先给结论

- **先算容量账**。Llama 3 70B 每 token 的 KV 是 327,680 字节，8 张 H100 只够约 88.96 个 16K 请求（第 1 章）。[[1]](https://arxiv.org/pdf/2407.21783)[[2]](https://www.nvidia.com/en-us/data-center/h100/)
- **CXL 在 PCIe 物理层上加了一致性和内存语义**。CXL.mem 让 CPU 一致地访问设备内存（第 2 章）。[[3]](https://computeexpresslink.org/wp-content/uploads/2023/12/CXL_3.0_white-paper_FINAL.pdf)[[4]](https://docs.kernel.org/driver-api/cxl/devices/device-types.html)
- **今天 KV 落在 CPU 一侧的 Type 3 内存**。H100 规格页列的是 NVLink 和 PCIe Gen5，GPU 经主机访问 CXL 内存（第 3 章）。[[4]](https://docs.kernel.org/driver-api/cxl/devices/device-types.html)[[2]](https://www.nvidia.com/en-us/data-center/h100/)
- **延迟按段相加，多几十到一百多纳秒**。Pond 估算 8 到 16 插槽的池多 70 到 90 ns，真实设备之间相差 1 倍到 3 倍（第 4 章）。[[5]](https://arxiv.org/pdf/2203.00241)[[6]](https://arxiv.org/pdf/2303.15375)
- **带宽取最小的一段**。真实卡只给出理论值的 20% 到 47%，喂满 8 卡 PCIe 要约 29 张卡，CXL 内存首先是容量（第 5 章）。[[7]](https://docs.kernel.org/driver-api/cxl/linux/access-coordinates.html)[[6]](https://arxiv.org/pdf/2303.15375)
- **只停放，不流式读取**。每步从主机读 KV 比从 HBM 慢 52.3 倍；回载 16K 请求经 8 路 PCIe 约 10.49 ms、单张 CXL 卡约 303.9 ms，均快于重算约 584.8 ms（第 8 章）。[[8]](https://arxiv.org/pdf/2405.14209)[[2]](https://www.nvidia.com/en-us/data-center/h100/)
- **引擎接口按主机内存设计**。vLLM、SGLang HiCache、LMCache 都能卸到主机内存，接 CXL 要放对 NUMA 节点、按带宽选对写回策略（第 9 章）。[[9]](https://docs.vllm.ai/en/latest/features/disagg_prefill/)[[10]](https://docs.sglang.io/advanced_features/hicache_design.html)

![CXL 内存是 KV 的停放层：用一次回载代替一次重算](assets/26-cxl/fig-01.svg)

**📎 与系列其他文档的分工**：GPU-11（[GPU-11｜系统｜PCIe、NUMA 与 GPUDirect](./11-pcie-gdr.md)）讲 PCIe 拓扑和 NUMA 亲和。GPU-23（[GPU-23｜LLM｜推理系统：KV cache、PagedAttention 与 PD 分离](./23-inference.md)）讲 KV 的容量账、PagedAttention 和 PD 分离。GPU-27（[GPU-27｜硬件｜NVL72 与 Grace-Blackwell Superchip：打穿 TP=8](./27-nvl72.md)）讲 NVL72 和 Grace-Blackwell 的高带宽域。GPU-29（[GPU-29｜LLM｜推理引擎实战：SGLang vs vLLM 选型](./29-engine-choice.md)）比较推理引擎的实现。本篇只讲 CXL 内存作为 KV 停放层的部分，不展开 NVLink 和 RDMA。

## 第 1 章 · 显存装不下以后：先把 KV 的容量账算清

GPU-23 算过一笔账：Llama 3 70B 切到 8 张 H100 上，权重占掉一部分显存，剩下的才能放 KV cache，16K 上下文时只够约 88.96 个请求同时在跑。会话一多、上下文一长，KV 就装不下了。这时只有三条路：把 KV 丢掉以后重算，把 KV 挪到外部内存存着，或者买更多卡。本篇聚焦第二条路里的 CXL 内存，先把三层容量账算清。

### 一个请求的 KV 有多大

Llama 3 论文的表 3 给出 70B 的结构：80 层，模型维度 8,192，64 个注意力头，8 个 KV 头[[1]](https://arxiv.org/pdf/2407.21783)，每个头维度 $`d_{\text{head}} = 8192 / 64 = 128`$。每 token 每层存 K 和 V 两份 BF16（2 字节）：

$$
\text{KV}_{\text{tok}} = 2 \cdot L \cdot n_{\text{kv}} \cdot d_{\text{head}} \cdot b = 2 \times 80 \times 8 \times 128 \times 2 = 327{,}680\;\text{B}
$$

张量并行切到 8 张卡上，每卡每 token 存 40,960 字节。一个 4,096 token 的请求 KV 约 1.342 GB（每卡 0.1678 GB）；一个 16,384 token 的请求 KV 约 5.369 GB（每卡 0.6711 GB）。容量按整份请求算，搬运按每卡各自那份算。对比同系列不同规模模型更能看出 GQA 压缩比对卸载账本的影响：Llama 3 405B 的层数增加到 126 层、同样保持 8 个 KV 头与 128 头维度[[1]](https://arxiv.org/pdf/2407.21783)，参数量扩大了 5.7 倍，但每 token KV 仅增长到 516,096 字节（1.57 倍）。这意味着模型参数越庞大、GQA 压得越狠，重算一次预填充的计算代价涨得远比搬运一份 KV 的字节数快，外部停放层的性价比也越高（第 8 章用模拟器定量验证）。

### 三层容量：HBM、主机内存、CXL

H100 SXM 每卡 80 GB HBM，带宽 3.35 TB/s[[2]](https://www.nvidia.com/en-us/data-center/h100/)。GPU-23 算出 8 卡留给 KV 的合计 477.6 GB，最多容纳 88.96 个 16K 请求。再往外一层是主机内存：DGX H100 的系统内存是 2 TB，由 32 条 DIMM 组成[[11]](https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html)，拿出一半（1,000 GB）能多停放 186.26 个 16K 请求。主机内存受限于服务器主板上的 DIMM 插槽数量与单条内存价格（大容量高密 DIMM 的每 GB 单价呈非线性跳涨），再往外扩展容量就要动用 PCIe 槽位上的 CXL 内存卡、本地 SSD 和远端存储。LMCache 论文的生产统计指出，多轮对话与 Agent 场景里需要保留的 KV 总量增速远超 GPU 显存容量[[12]](https://arxiv.org/abs/2510.09665)。

运行配套模拟器 `26-cxl/sim_cxl_kv.py`，可以一眼看到三层容量账：

```bash
cd 26-cxl
python3 sim_cxl_kv.py
```

```text
=== 1. KV Tier Capacity Ledger (Llama-3-70B, ctx=16384, TP=8) ===
KV per token : 327680 B total (40960 B/GPU)
ctx= 4096    : 1.342 GB total (0.1678 GB/GPU)
ctx=16384    : 5.369 GB total (0.6711 GB/GPU)
8x H100 HBM KV (477.6 GB) :  88.96 requests
Host DRAM 50% (1000 GB)   : 186.26 requests
1x CXL card (128 GB)      :  23.84 requests
```

![8 张 H100 只够 88.96 个 16K 请求，主机内存是下一层](assets/26-cxl/fig-02.svg)

放进时间账：KV 放不下时，如果靠缩小并发硬撑，每个 token 分摊的读权重时间变多，$`W_{\text{mem}}`$ 上升；如果直接丢弃 KV，下次重算会多出一段 $`T_{\text{compute}}`$；如果把暂时不用的 KV 停放到主机或 CXL 内存，回载时只多出一段 $`W_{\text{host}}`$。需要明确的是，外部内存不能直接提高正在解码的并发数——活跃解码请求的 KV 必须留在 HBM 里，外部内存只能承接空闲会话和冷前缀的停放，用回载代替重算。

## 第 2 章 · CXL 是什么：PCIe 物理层上跑三个协议

CXL 联盟把 CXL 定义为一种面向处理器、内存扩展和加速器的缓存一致性互连，让 CPU 的内存空间与设备内存保持一致[[13]](https://computeexpresslink.org/about-cxl/)。CXL 3.0 白皮书指出：它在 PCI Express 的 I/O 语义之上增加了一致性与内存语义[[3]](https://computeexpresslink.org/wp-content/uploads/2023/12/CXL_3.0_white-paper_FINAL.pdf)——物理层沿用 PCIe，协议栈扩展为三条通道。

### 三个协议各管什么

Linux 内核文档将 CXL 核心协议分为三个[[4]](https://docs.kernel.org/driver-api/cxl/devices/device-types.html)：

- **CXL.io**：基础交互协议，类似 PCIe 的配置机制，负责初始化、枚举和内存/缓存以外的 I/O 访问[[4]](https://docs.kernel.org/driver-api/cxl/devices/device-types.html)。
- **CXL.cache**：设备一致地访问并缓存主机内存的机制[[4]](https://docs.kernel.org/driver-api/cxl/devices/device-types.html)。
- **CXL.mem**：CPU 一致地访问并缓存设备内存的机制[[4]](https://docs.kernel.org/driver-api/cxl/devices/device-types.html)。

配置好后，CXL.cache 与 CXL.mem 对 Linux 基本透明[[4]](https://docs.kernel.org/driver-api/cxl/devices/device-types.html)。这对 KV offload 非常关键：挂在 CXL.mem 上的容量在 CPU 看来就是普通可寻址内存，load/store 直接走 CPU 缓存层次。方向不能搞混——CXL.cache 是设备访问主机，CXL.mem 是 CPU 访问设备；即便买了 CXL 平台，GPU 到主机之间走的仍是 PCIe 链路，不能把 CXL 误当成 GPU 提速版 PCIe。

### 版本怎样演进

CXL 1.0 于 2019 年 3 月发布；CXL 2.0 于 2020 年 11 月发布，新增单级交换、持久内存、内存池化与安全能力[[3]](https://computeexpresslink.org/wp-content/uploads/2023/12/CXL_3.0_white-paper_FINAL.pdf)。CXL 3.0 基于 PCIe 6.0，传输速率翻倍至 64 GT/s 且延迟不高于前代，采用 PAM-4 信号上的 256B flit[[3]](https://computeexpresslink.org/wp-content/uploads/2023/12/CXL_3.0_white-paper_FINAL.pdf)。CXL 4.0 将速率进一步翻倍至 128 GT/s，并保持对 3.x / 2.0 / 1.1 / 1.0 的完全向后兼容[[13]](https://computeexpresslink.org/about-cxl/)。

| 版本 | 物理层与速率 | 和 KV offload 相关的新能力 |
|---|---|---|
| 1.0 / 1.1 | PCIe 5.0，32 GT/s | 三协议，设备直连主机 |
| 2.0 | PCIe 5.0，32 GT/s | 单级交换、内存池化[[3]](https://computeexpresslink.org/wp-content/uploads/2023/12/CXL_3.0_white-paper_FINAL.pdf) |
| 3.0 | PCIe 6.0，64 GT/s | 增强一致性、内存共享、fabric（第 6 章）[[3]](https://computeexpresslink.org/wp-content/uploads/2023/12/CXL_3.0_white-paper_FINAL.pdf) |
| 4.0 | 128 GT/s | 带宽再翻倍，向后兼容[[13]](https://computeexpresslink.org/about-cxl/) |

1.x 与 2.0 的 32 GT/s 沿用的是 PCIe 5.0 电气接口[[5]](https://arxiv.org/pdf/2203.00241)。

![同一条 PCIe 物理层上跑三个协议，方向各不相同](assets/26-cxl/fig-03.svg)

## 第 3 章 · 三类设备：谁缓存谁的内存

CXL 设备按支持的协议组合分为三类，决定了它是否具备主机管理的设备内存（HDM）以及能否充当 KV 停放层。

### Type 1、Type 2、Type 3

- **Type 1**：支持 CXL.io + CXL.cache，具备一致缓存但没有 HDM[[4]](https://docs.kernel.org/driver-api/cxl/devices/device-types.html)，典型代表是把收包直接写进主机内存的智能网卡，与 KV 停放无关。
- **Type 2**：同时支持全部三个协议，通常是带高带宽内存的加速器[[4]](https://docs.kernel.org/driver-api/cxl/devices/device-types.html)。它拥有 HDM，允许设备与 CPU 一致共享本地内存，Linux 内核文档指出加速器可通过 DAX 设备或文件描述符对外暴露内存[[4]](https://docs.kernel.org/driver-api/cxl/devices/device-types.html)。
- **Type 3**：支持 CXL.io + CXL.mem，典型代表是内存扩展卡与内存池，直接把本地内存暴露给 CPU[[4]](https://docs.kernel.org/driver-api/cxl/devices/device-types.html)。CXL 交换机可在上下游和对等设备间路由协议；单块设备还可呈现为多逻辑设备（MLD）或多主机头设备，构成静态配置的内存池[[4]](https://docs.kernel.org/driver-api/cxl/devices/device-types.html)。

| 类型 | 协议 | HDM | 例子 | 和 KV 的关系 |
|---|---|---|---|---|
| Type 1 | io + cache | 无 | 智能网卡 | 无关 |
| Type 2 | io + cache + mem | 有 | 带 HBM 的加速器 | 设备内存可被 CPU 访问 |
| Type 3 | io + mem | 有 | 内存扩展卡、内存池 | 主机侧的 KV 停放层 |

### GPU 服务器上的 KV 走哪条路

H100 产品规格页列出的互连是 NVLink（900 GB/s 双向）和 PCIe Gen5（128 GB/s 双向）[[2]](https://www.nvidia.com/en-us/data-center/h100/)；NVIDIA 自己的 CPU-GPU 一致内存方案是 GH200 上的 NVLink-C2C（900 GB/s 一致接口，约 PCIe Gen5 的 7 倍）[[14]](https://www.nvidia.com/en-us/data-center/grace-hopper-superchip/)，公开资料中没有 H100 作为 CXL Type 2 设备接入的说明。

因此，今天在 H100 服务器上做 KV offload，CXL 落在 CPU 一侧：Type 3 内存卡插在 CPU 的 CXL 端口上成为主机内存的一部分。把一份 KV 块从 GPU HBM 卸出去，实际要走过五段物理通路：GPU HBM → GPU PCIe Gen5 x16 链路 → CPU 根复合体（Root Complex）→ CPU 的 CXL 根端口与链路 → Type 3 卡上的 CXL 控制器与 DDR5 颗粒。回载则是把这条路原样反着走一遍。

这条五段路径决定了两个硬约束：第一，GPU 本身看不到 CXL.mem 协议，搬运必须依赖主机侧的 DMA 拷贝（经 pinned host memory 缓冲区中转），因此属于时间账里的 $`W_{\text{host}}`$；第二，在双路服务器里，如果某张 GPU 挂在 Socket 0 的 PCIe 根端口上，而它使用的 CXL 内存却插在 Socket 1 上，数据还会额外横穿一道 CPU 间互连（UPI/xGMI），白白增加延迟并争抢跨路带宽。规划阶段必须把它当成主机内存的第二层来设计，按 PCIe-NUMA 拓扑把每张 GPU 绑定到同 Socket 的 CXL 端口，不要期待 GPU 直接对 Type 3 卡发起 load/store。

![今天 KV 落在 CPU 一侧的 Type 3 内存，GPU 经 PCIe 到达](assets/26-cxl/fig-04.svg)

## 第 4 章 · 延迟账：CXL 内存比本地 DRAM 慢多少

CXL 内存挂在 CPU 的 PCIe 端口上，比直插 DIMM 槽的 DRAM 多经过链路与控制器，延迟必然更高。

### 延迟按段相加

Linux 内核 CXL Access Coordinates 文档给出明确的延迟汇总规则：总读写延迟等于路径上每一段延迟之和——设备自身延迟、设备到交换机链路、交换机转发、交换机到根端口链路、根端口到 CPU[[7]](https://docs.kernel.org/driver-api/cxl/linux/access-coordinates.html)：

$$
L_{\text{total}} = L_{\text{dev}} + \sum L_{\text{link}} + \sum L_{\text{switch}} + L_{\text{host}}
$$

设备参数来自 CDAT 表，交换机参数来自 SSLBIS 子表；因为热插拔 CXL 设备开机时不存在、BIOS 无法写进 ACPI，内核驱动负责动态汇总[[7]](https://docs.kernel.org/driver-api/cxl/linux/access-coordinates.html)。

Pond 论文测算了各段量级：Intel 测得 CXL 端口一次往返约 25 ns，叠加控制器延迟，CXL 读比同 NUMA 节点本地 DRAM 多约 70 ns；走远线加 retimer 每方向再多约 10 ns[[5]](https://arxiv.org/pdf/2203.00241)。论文图 7 的拓扑对照为：本地 DRAM 85 ns，8 插槽池 155 ns（182%），16 插槽池 180 ns（212%）；8 到 16 插槽池比本地 DRAM 多 70 到 90 ns，机架级池则超过 180 ns[[5]](https://arxiv.org/pdf/2203.00241)。

### 真实设备差别很大

Demystifying CXL Memory 在第四代 Xeon 上实测三家厂商的真实 CXL 内存卡发现，访问延迟高度依赖控制器设计：CXL-A 的 load 延迟比远端 NUMA 节点上的 DDR5 长 35%，CXL-B 和 CXL-C 则拉长到约 2 倍和 3 倍[[6]](https://arxiv.org/pdf/2303.15375)。造成三倍差距的根因在于协议转换队列深度、地址解码流水以及卡上 DDR5 介质的时序调度，而不是那根相同的 PCIe 5.0 铜线。论文特别提醒，早期大量研究用双路服务器的远端 NUMA 节点来模拟 CXL 内存，但这与真实 CXL 设备在延迟分布、带宽随并发的衰减曲线以及混合读写行为上都存在显著偏差[[6]](https://arxiv.org/pdf/2303.15375)。相比之下，CXL 3.0 的低延迟 flit 变体省下的 2 到 5 ns[[3]](https://computeexpresslink.org/wp-content/uploads/2023/12/CXL_3.0_white-paper_FINAL.pdf) 远小于不同厂商控制器之间的差距。规划时绝不能拿某张卡的论文延迟通吃所有供应商，也不要用远端 NUMA 压测替代真卡实测；每换一种硬件都必须重新量一遍，并按最差型号留出余量。

![池越大延迟越高：8 插槽 155ns，16 插槽 180ns](assets/26-cxl/fig-05.svg)

### 对 GPU 搬 KV 影响多大

延迟升高对两类负载的影响天差地别。对 CPU 上以 64 字节缓存行为单位做随机指针追踪、要求微秒级响应的键值库或索引服务，Demystifying 测得把页放到 CXL 内存上会让尾延迟飙升 10% 到 82%[[6]](https://arxiv.org/pdf/2303.15375)。但对 GPU 回载 KV 而言，搬运粒度是整块连续张量：按每块 16 个 token 算，Llama 3 70B 每张卡一块 KV 的有效载荷是 $`16 \times 40{,}960 = 655{,}360`$ 字节（640 KiB），经 PCIe Gen5 x16（64 GB/s）连续拷贝耗时 10.24 µs，Pond 估的额外 90 ns 延迟仅占 **0.88%**（换到 Llama 3 405B，单卡 16-token 块为 1,008 KiB、拷贝 16.13 µs，90 ns 更只占 **0.56%**）。只要保持大块连续搬运并把延迟敏感的元数据、调度表和哈希索引留在本地 DRAM，CXL 的额外延迟几乎不会拖慢 KV 回载——真正决定速度的，是下一章的带宽链条。

## 第 5 章 · 带宽账：链路、控制器、交织，取最小的那个

Access Coordinates 对带宽的规则同样干脆：整条路径的有效带宽取各段带宽的最小值[[7]](https://docs.kernel.org/driver-api/cxl/linux/access-coordinates.html)：

$$
\text{BW}_{\text{eff}} = \min\!\bigl(\text{BW}_{\text{GPU-PCIe}},\; \text{BW}_{\text{CXL-link}},\; \text{BW}_{\text{switch-up}},\; \text{BW}_{\text{ctrl}}\bigr)
$$

### 链路带宽

内核文档按每条 lane 的速率 $`\text{GT/s} / 8`$（单位 GB/s）乘以宽度计算原始单向带宽[[7]](https://docs.kernel.org/driver-api/cxl/linux/access-coordinates.html)：PCIe 5.0（32 GT/s）x16 每方向 64 GB/s（x8 为 32 GB/s），H100 规格页写的 128 GB/s 是双向之和[[2]](https://www.nvidia.com/en-us/data-center/h100/)；CXL 3.0 x16 每方向 128 GB/s（双向 256 GB/s）[[3]](https://computeexpresslink.org/wp-content/uploads/2023/12/CXL_3.0_white-paper_FINAL.pdf)；CXL 4.0 x16 每方向 256 GB/s。经由交换机时，还要检查所有下游设备总带宽是否超过交换机上游链路[[7]](https://docs.kernel.org/driver-api/cxl/linux/access-coordinates.html)。

### 控制器效率与交织

链路只是理论上限，真卡能吐出多少取决于控制器。Demystifying 测得三张卡在全读负载下只达到理论带宽的 **46%（CXL-A）、47%（CXL-B）和 20%（CXL-C）**（对照远端 NUMA DDR5 为 70%）[[6]](https://arxiv.org/pdf/2303.15375)。以 DDR5-4800 单通道理论 38.4 GB/s 折算，CXL-A 实测仅 **17.66 GB/s**。Pond 也估算，一个 x8 CXL 端口在 2:1 读写比下约相当于一个 DDR5-4800 通道[[5]](https://arxiv.org/pdf/2203.00241)。在 Exploring and Evaluating Real-world CXL 的 AMD 平台上，单插槽 12 通道本地 DDR5-4800 峰值 460.8 GB/s，插上一张 128 GB 单通道 CXL 卡峰值带宽只增加 8.3%[[8]](https://arxiv.org/pdf/2405.14209)——可见 CXL 内存首先是容量层，不是带宽加速器。

要放大带宽必须多卡交织（interleave）。HDM 解码器可在同一主桥下或跨主桥把多张卡拼成一个 region[[15]](https://docs.kernel.org/driver-api/cxl/theory-of-operation.html)，例如 `cxl create-region -m -d decoder0.1 -w 2 -g 1024 mem0 mem1` 建立两路 1024 B 交织[[16]](https://raw.githubusercontent.com/pmem/ndctl/main/Documentation/cxl/cxl-create-region.txt)。交织粒度 `-g` 的选择直接影响连续块拷贝的吞吐：对 640 KiB 的整块 KV 搬运而言，256 B 到 4,096 B 的细粒度交织能让单次 DMA 拷贝均匀打散到所有参与交织的 CXL 卡上，把多张卡的控制器带宽并行吃满；而如果粒度设得过大或干脆不做交织、只把不同卡片划成独立 region，单个长请求的 KV 就可能全落在某一张卡上，整条回载路径立刻退化成单卡 17.66 GB/s 的瓶颈。但算一笔总账就能冷静下来：`sim_cxl_kv.py` 第二段输出显示，要喂满 8 张 GPU 各自 64 GB/s 的 PCIe（合计 512 GB/s），需要 **29 张** 17.66 GB/s 的 CXL-A 卡——一台常规服务器根本没有 29 个空闲 PCIe 槽位，因此绝不要拿 64 GB/s 链路标称值去估回载速度，必须按交织后 region 的实测顺序读写带宽规划。

```text
=== 2. CXL Access Coordinates (Latency Sum & Bandwidth Min) ===
Link BW/dir  : PCIe 5.0 x16 = 64 GB/s, CXL 3.0 x16 = 128 GB/s, CXL 4.0 x16 = 256 GB/s
16-tok block : 655360 B (640 KiB) -> PCIe 10.24 us, 400Gb NIC 13.11 us
Pond +90 ns  : 0.88% of one 16-tok PCIe block copy (BW dominates)
Real CXL-A   : 17.66 GB/s (46% of 38.4 GB/s DDR5-4800) -> 29 cards (29.0) needed to feed 8x PCIe (512 GB/s)
```

![带宽取最小的一段：一张真实 CXL 卡约 17.66 GB/s](assets/26-cxl/fig-06.svg)

## 第 6 章 · 一致性与池化：从按偏置到 back-invalidate

CXL 2.0 与 3.0 把视野扩展到多主机共用内存池甚至同时共享同一段地址。

### 增强一致性与 back-invalidate

在 CXL 1.x / 2.0 时代，Type 2 加速器为了维护本地 HDM 的一致性，必须采用「按偏置（bias）的一致性」：每块内存页面在任一时刻要么处于主机偏置模式（设备访问也要先绕主机查询一致性目录），要么处于设备偏置模式（主机不能直接缓存，切换模式前必须软件显式刷空缓存）。这种不对称模型在大容量异构内存下管理成本高。CXL 3.0 白皮书为此引入了**增强一致性（enhanced coherency）**：允许 Type 2 设备直接发出反向作废指令（back-invalidate）刷新主机缓存里的陈旧副本，并让设备在本地 HDM 地址范围内部署硬件 snoop filter 以高效映射更大容量，同时开放不经主机中转的直接对等访问[[3]](https://computeexpresslink.org/wp-content/uploads/2023/12/CXL_3.0_white-paper_FINAL.pdf)。在规范层面，这为未来多主机零拷贝共享同一份前缀 KV 铺平了道路——一台主机写完前缀块、其他主机无需网络复制即可直接看到最新版本；但截至目前，主流开源推理引擎尚未直接基于 CXL 3.0 硬件共享内存实现前缀复用，跨机共享仍以 RDMA/以太网传输为主。

### 池化和共享是两回事

- **池化（Pooling，CXL 2.0 起）**：把内存容量按需切分并动态分配/回收给不同主机，但同一时刻每段容量只归属一台主机[[3]](https://computeexpresslink.org/wp-content/uploads/2023/12/CXL_3.0_white-paper_FINAL.pdf)，对应设备层的多逻辑设备（MLD）与多主机头设备[[4]](https://docs.kernel.org/driver-api/cxl/devices/device-types.html)。
- **共享（Sharing，CXL 3.0 新增）**：允许多台主机同时读写同一块内存并由硬件保证一致性；3.0 同时引入最多 4,096 节点的 fabric，其中 GFAM 设备可被最多 4,095 个节点同时访问[[3]](https://computeexpresslink.org/wp-content/uploads/2023/12/CXL_3.0_white-paper_FINAL.pdf)。

架构设计切忌把 2.0 的池化当成 3.0 的共享：池化解决的是容量分配，跨主机复用前缀 KV 仍要走推理引擎的网络传输层（第 9 章）。

![池化分容量，共享才是多主机同时访问](assets/26-cxl/fig-07.svg)

### 池化省多少钱

Pond 基于 Azure 生产数据给出量化结论：DRAM 最高可占服务器成本的 50%，随着 CPU 核耗尽最多有 25% 的 DRAM 被搁浅，且约半数虚拟机用不满租用内存的一半[[5]](https://arxiv.org/pdf/2203.00241)。把池规模控制在 **8 到 16 个插槽**就能吃到池化的大部分红利——把 DRAM 成本压低 **7%**（折合服务器总成本约 3.5%），同时性能相对同 NUMA 本地分配仅差 1% 到 5%[[5]](https://arxiv.org/pdf/2203.00241)。放到推理集群上，不同机器的空闲会话波峰错开，小规模池化可以避免每台机器都按峰值配 DRAM，同时把额外延迟压在 70–90 ns 以内。

## 第 7 章 · Linux 里的 CXL 内存：region、DAX 和 NUMA 节点

Linux 内核把 CXL 子系统类比为 RAID 驱动：把底层 PCIe 与 ACPI 对象组装成可解码地址的逻辑内存拓扑[[15]](https://docs.kernel.org/driver-api/cxl/theory-of-operation.html)。

### 从 region 到无 CPU 的 NUMA 节点

上线分三步，每一步都对应明确的 Linux 工具命令：

1. **建 region**：先用 `cxl list -M -D` 查清每个 CXL 内存设备和根解码器，再用 `cxl create-region` 把单卡或多张卡按指定交织宽度与粒度组装成一个 region，`-t` 指定类型是 `ram` 还是 `pmem`[[16]](https://raw.githubusercontent.com/pmem/ndctl/main/Documentation/cxl/cxl-create-region.txt)：
   ```bash
   cxl create-region -m -t ram -d decoder0.1 -w 2 -g 1024 mem0 mem1
   ```
2. **选暴露方式**：想要绕过内核页分配器、由推理引擎自己按固定 KV 块管理 CXL 内存的团队，可以直接把 `/dev/daxN.Y` 经 `mmap` 映射进进程地址空间[[17]](https://docs.kernel.org/driver-api/cxl/linux/dax-driver.html)；想要让现有依赖主机内存的推理引擎无缝使用，则由 `dax_kmem` 驱动配合 `daxctl reconfigure-device` 把 `devdax` 模式转为 `system-ram`[[17]](https://docs.kernel.org/driver-api/cxl/linux/dax-driver.html)[[18]](https://raw.githubusercontent.com/pmem/ndctl/main/Documentation/daxctl/daxctl-reconfigure-device.txt)：
   ```bash
   daxctl reconfigure-device --mode=system-ram dax0.0
   ```
   注意该转换是破坏性的、会清空设备原有数据，默认以 `movable` 方式上线新内存块，且如果系统配置了内存块自动上线（`online_movable` / `online` 自动策略冲突），转为 `system-ram` 会直接失败[[18]](https://raw.githubusercontent.com/pmem/ndctl/main/Documentation/daxctl/daxctl-reconfigure-device.txt)。
3. **落成无 CPU 的 NUMA 节点**：转成系统内存后，CXL 内存以一个**无 CPU 的独立 NUMA 节点**出现，与本地 DRAM 分开，可上线到 `ZONE_NORMAL` 或 `ZONE_MOVABLE`[[19]](https://docs.kernel.org/driver-api/cxl/allocation/page-allocator.html)[[8]](https://arxiv.org/pdf/2405.14209)。这里有一个 GPU 工程细节需要注意：CUDA 异步 DMA 拷贝要求主机端缓冲为 pinned（锁页）内存，如果把全部 CXL 内存都挂在 `ZONE_MOVABLE` 上，大块长期锁页会与可迁移区的热拔插设计目标产生摩擦，需要实测 `cudaHostRegister` 或 `mlock` 在目标内核版本下的分配行为并按需选用 `ZONE_NORMAL` 或 DAX 直接映射。

![上线三步：建 region，选 DAX 或系统内存，落成 NUMA 节点](assets/26-cxl/fig-08.svg)

### 页分配、降级与自动迁移的陷阱

未显式指定策略时，内核默认优先从发起分配的 CPU 本地 NUMA 节点分配，只有本地节点紧张时才回落到 CXL 节点（容器环境可用 `cpusets.mems_allowed` 限制可见节点）[[19]](https://docs.kernel.org/driver-api/cxl/allocation/page-allocator.html)。若打开 `/sys/kernel/mm/numa/demotion_enabled`，内存回收时会优先按 HMAT/CDAT 里的距离和带宽坐标把冷页降级到 CXL 节点，而不是换出到磁盘 swap；但务必留意 Linux v6.15 及以下版本的内存降级不遵守 `cpusets.mems_allowed`[[20]](https://docs.kernel.org/driver-api/cxl/allocation/reclaim.html)，多租户容器混部时冷页可能越界落到别租户独占的 CXL 节点上。

切忌把 CXL 内存上线后就撒手不管、指望内核自动管好 KV。一方面默认策略会让本地 DRAM 先被推理引擎的 KV 缓冲挤满、CXL 节点却几乎空着，反而把系统守护进程和元数据推去回收；另一方面内核自动冷热页迁移的抖动对推理服务很不友好。Meta 的 TPP 方案在 CXL 1.1 生产机上通过主动降级冷页比当时默认 Linux 提升 18%（比 NUMA Balancing 高 5%–17%）[[21]](https://arxiv.org/abs/2206.02878)，但 Demystifying 实测 TPP 持续在本地 DRAM 与 CXL 之间搬页，让延迟敏感应用的 p99 延迟比静态固定放 25% 页到 CXL 高出 **174%**（其提出的按带宽比例分配策略对带宽密集应用最高提升 24%）[[6]](https://arxiv.org/pdf/2303.15375)。KV 缓冲由推理引擎自己申请、块大小固定且冷热状态引擎自己最清楚，最稳妥的做法是启动时用 `numactl` 或 `mbind` 显式把停放层缓冲绑到 CXL NUMA 节点（或直接 `mmap` DAX 设备），把本地 DRAM 留给引擎调度元数据、路由表与最热的 L2 缓冲。

## 第 8 章 · KV offload 落在哪：停放和回载，不能逐步读取

回到推理时间账，CXL 内存到底该怎么用，取决于 KV 是「每解码一步都要读」还是「会话恢复时整块回载一次」。

### 逐步读取：比 HBM 慢 52.3 倍

以 Llama 3 70B（8×H100）的 16K 请求为例，每张卡的 KV 为 0.6711 GB。从 HBM（3.35 TB/s）读只需 **0.200 ms**；若每步解码都经 PCIe Gen5 x16（64 GB/s）从主机流式读取，则要 **10.49 ms**——比 HBM 慢整整 **52.3 倍**，叠加 5.27 ms 权重读取会把 TPOT 拖垮数倍。实测论文同样证实，由于路径更长且受制于 CPU-GPU PCIe，基于 CXL 直接做逐步张量卸载收益甚微[[8]](https://arxiv.org/pdf/2405.14209)[[22]](https://arxiv.org/abs/2511.00321)。结论很硬：**正在解码的活跃 KV 必须全在 HBM。**

### 停放与回载：远快于整段重算

换作停放场景：会话暂停时把 KV 卸到主机/CXL，恢复时整块读回 HBM。16K 请求经 8 路 PCIe 并行回载仅 **10.49 ms**（4K 请求 **2.62 ms**）；即便全部数据挤在单张实测 17.66 GB/s 的 CXL-A 卡上，16K 回载也只要 **303.9 ms**（4K 为 **76.0 ms**）。

反观重算成本：线性投影主导的预填充计算量约 $`2 N S`$（上下文极长时还要加上与 $`S^2`$ 成正比的因果注意力项），与回载时间 $`t_{\text{reload}}(S) = \frac{S \cdot \text{KV}_{\text{tok}}}{\text{BW}_{\text{eff}}}`$ 直接作比，就能得到回载优于重算的硬不等式：

$$
\frac{\text{KV}_{\text{tok}}}{\text{BW}_{\text{eff}}} < \frac{2 N}{\text{GPUs} \cdot \text{Peak}_{\text{dense}} \cdot \text{MFU}}
$$

把 Llama 3 70B（$`N = 70.6\text{B}`$）与 8×H100（每卡 BF16 稠密峰值 989 TFLOPS[[2]](https://www.nvidia.com/en-us/data-center/h100/)、假设 MFU = 0.50）代入：70B 算 4,096 token 约 578.4 TFLOP（重算 146.2 ms），算 16,384 token 约 2,313.4 TFLOP（重算 **584.8 ms**）。即使只靠单张 17.66 GB/s 的 CXL-A 卡，回载 16K 也只需 303.9 ms，仍快于重算近一倍；如果换到 Llama 3 405B，参数量涨到 5.7 倍而每 token KV（516,096 B）只涨了 1.57 倍，重算 16K 飙到 3,354.7 ms，单张 CXL 卡回载 478.7 ms 的优势立刻拉大到 **7.0 倍**。需要注意，这个不等式里的 MFU 是假设值，模型越大（如 405B）或采用 GQA 压缩越狠、单位 token 的 KV 越小，回载相对重算的优势就越悬殊；反之，对于 KV 相对较胖的小模型或极高 MFU 的低精度硬件，就必须拿实测重算时间重新核对边界。`sim_cxl_kv.py` 第三段和 405B 参数运行实测输出如下：

```bash
cd 26-cxl
python3 sim_cxl_kv.py --model llama3-405b --ctx 16384 --mfu 0.5
```

```text
# Llama-3-70B 默认输出：
=== 3. Streaming vs Reload vs Recompute (8x H100, MFU=0.50) ===
   Ctx  KV(GB)  HBM(ms)  8xPCIe(ms)  1xCXL(ms)  Recomp(ms)  Slowdown
  4096   1.342    0.050        2.62       76.0       146.2     52.3x
 16384   5.369    0.200       10.49      303.9       584.8     52.3x

# Llama-3-405B 输出节选：
   Ctx  KV(GB)  HBM(ms)  8xPCIe(ms)  1xCXL(ms)  Recomp(ms)  Slowdown
  4096   2.114    0.079        4.13      119.7       838.7     52.3x
 16384   8.456    0.316       16.52      478.7      3354.7     52.3x
```

![回载比重算快，逐步读取比 HBM 慢 52.3 倍](assets/26-cxl/fig-09.svg)

FlexGen 的实测从容量层角度给出印证：当仅 8% KV 留在 GPU 时，本地 DRAM + CXL 的吞吐与本地 + 远端 DRAM 相差不到 3%，但比本地 DRAM + NVMe 在 LLaMA 上高 **24%**、在 OPT 上高 **20%**[[8]](https://arxiv.org/pdf/2405.14209)。

### 和 RDMA 网络及各层介质的定位对照

按 16-token 块算，70B 单卡一块为 640 KiB：经 PCIe Gen5 x16 需 10.24 µs，经 400 Gb/s ConnectX-7 网卡[[23]](https://www.nvidia.com/content/dam/en-zz/Solutions/networking/ethernet-adapters/connectx-7-datasheet-Final.pdf) 需 13.11 µs，处于同一量级。把推理集群里五层可用介质放到同一张表里，CXL 的真实定位一目了然：

| 存储层级 | 代表带宽量级 | 访问延迟量级 | 在推理引擎里的角色 | 是否适合解码逐步读 |
|---|---|---|---|---|
| GPU HBM3 | 单卡 3.35 TB/s[[2]](https://www.nvidia.com/en-us/data-center/h100/) | 亚微秒级（片外高并行） | L1 活跃解码 KV 与模型权重 | 是（唯一主力） |
| 主机本地 DRAM | 单插槽数百 GB/s（如 12 通道 DDR5-4800 约 460.8 GB/s[[8]](https://arxiv.org/pdf/2405.14209)），经 GPU PCIe 64 GB/s | ~85 ns[[5]](https://arxiv.org/pdf/2203.00241) | L2 热前缀停放与异步回载中转 | 否（慢 52.3×） |
| CXL Type 3 内存 | 单真卡实测 17.66 GB/s（46% 效率[[6]](https://arxiv.org/pdf/2303.15375)），多卡交织累加 | ~155–180 ns（8–16 槽池[[5]](https://arxiv.org/pdf/2203.00241)） | L2 扩展停放层（冷会话/长前缀） | 否（仅整块回载） |
| 跨机 RDMA 内存池 | 单卡 400 Gb/s 网卡单向 50 GB/s[[23]](https://www.nvidia.com/content/dam/en-zz/Solutions/networking/ethernet-adapters/connectx-7-datasheet-Final.pdf) | 微秒级网络 RTT | 跨节点共享前缀缓存 / PD 分离传输 | 否（仅整块回载） |
| 本地 NVMe SSD | 单盘数 GB/s 到十余 GB/s | 数十微秒级 | L3 冷归档（大块顺序读） | 否（仅超长历史归档） |

因此本机 CXL 与远端机器内存池在回载速度上处于同一量级，CXL 的定位在于比塞满高密 DIMM 更便宜的本地扩展容量，以及比 NVMe SSD 更高的随机块回载吞吐（FlexGen 实测高出 20%–24%[[8]](https://arxiv.org/pdf/2405.14209)）。放回时间账：停放回载用一次 $`W_{\text{host}}`$ 替换昂贵的重算 $`T_{\text{compute}}`$，且借助 SGLang HiCache 那样「算第 $`N`$ 层同时预取第 $`N+1`$ 层 KV」的逐层流水[[10]](https://docs.sglang.io/advanced_features/hicache_design.html)，只要单层回载时间满足 $`t_{\text{load, layer}} \le t_{\text{compute, layer}}`$，就能把绝大部分 $`W_{\text{host}}`$ 彻底藏进计算里。

### 逐层重叠预取的时间账核验

这条重叠条件可以直接用本章数字验证。Llama 3 70B 共 80 层，16K 请求在 8 卡 TP 下每卡每层的 KV 大小为 $`0.6711\text{ GB} / 80 \approx 8.39\text{ MB}`$。若走 8 路 PCIe 从本地 DRAM 并行预取，单层回载耗时仅 $`8.39\text{ MB} / 64\text{ GB/s} \approx 0.131\text{ ms}`$；只要该请求后续还携带一段新增输入（例如多轮对话或 Agent 新追加的 1,024 token 工具返回，单层预填充计算耗时约 0.46 ms），单层回载就能被完全盖住，TTFT 几乎与全热命中一致。但若全部 8 张 GPU 同时从同一张 17.66 GB/s 的单通道 CXL 卡争抢回载，单层总数据 67.11 MB 的回载时间拉长到 $`67.11\text{ MB} / 17.66\text{ GB/s} \approx 3.80\text{ ms}`$，远超单层计算时间，流水线就会立刻暴露等待——这正是多卡交织与把最热 L2 缓冲留在本地 DRAM 的直接物理依据。

## 第 9 章 · 引擎接口：把 CXL 内存接成 KV 的第二层

主流推理引擎均已提供将 KV 卸载到主机内存的接口；转成 `system-ram` 后的 CXL 内存本身就是主机内存的一层。

### 主流引擎卸载接口

- **vLLM OffloadingConnector**：配置 CPU 侧块大小与内存上限（如块大小 64、`cpu_bytes_to_use` 设配额），将 KV 卸至主机内存[[9]](https://docs.vllm.ai/en/latest/features/disagg_prefill/)。
- **SGLang HiCache**：按 GPU（L1）、主机内存（L2）、分布式存储（L3）三级组织，包含本地匹配、预取和写回三步，提供三种写回策略：`write_through`（每次访问即刻下写）、`write_through_selective`（命中次数过阈值才写）和 `write_back`（L1 逐出时才写）[[10]](https://docs.sglang.io/advanced_features/hicache_design.html)。
- **LMCache 与 Mooncake**：LMCache 作为独立于引擎的 KV 缓存层在 GPU/CPU/存储/网络间编排缓存，与 vLLM 联用论文报告吞吐最高提升 15 倍[[12]](https://arxiv.org/abs/2510.09665)；Mooncake 则汇总集群闲置 CPU/DRAM/SSD 构建分离式 KV 池[[24]](https://arxiv.org/pdf/2407.00079)。

![引擎按主机内存设计接口，CXL 内存接在 L2 这一层](assets/26-cxl/fig-10.svg)

### 接 CXL 内存要多做的三件事

现有接口都没有专门的 `--cxl` 开关，把 CXL 接进 L2 时必须在系统层补齐三点：

1. **显式隔离本地 DRAM 与 CXL 节点**：不要把主机内存配额直接设得超过本地 DRAM 指望内核自动溢出——那样 KV 块会随机落在快慢两层，导致同样长度请求的回载时间忽快忽慢。应把本地 DRAM 和 CXL NUMA 节点分别设配额并用 `numactl` / `mbind` 显式绑定（或直接 `mmap` `/dev/daxN.Y`），上线后通过 `numastat -p <pid>` 持续核验 KV 缓冲页确实按预期落在 CXL 节点、而引擎调度线程与索引表留在本地 DRAM。
2. **按真卡带宽选写回策略**：`sim_cxl_kv.py` 第四段量化了 1 req/s、16K 上下文下三种写回策略对单张 CXL-A（17.66 GB/s）的压力：

```text
=== 4. Write-Back Policy Traffic vs 1x CXL-A (17.66 GB/s, 1.0 req/s) ===
  write_through_gbs             :  21.47 GB/s [SATURATED]
  write_through_selective_gbs   :   8.59 GB/s [OK]
  write_back_gbs                :   1.34 GB/s [OK]
```

   `write_through` 每有新 KV 生成就立刻往 CXL 下写，直接以 21.47 GB/s 打穿单张 CXL-A，还会和正在发生的 KV 回载争抢同一条 CXL 通道；改用 `write_through_selective`（8.59 GB/s，仅下写命中次数过阈值的共享前缀）或 `write_back`（1.34 GB/s，仅在 L1 HBM 触发逐出时才下写）才能稳住带宽预算，把宝贵的 CXL 带宽留给关键路径上的回载。
3. **按空闲会话规模定卡数**：单张 128 GB 卡约停放 23.84 个 70B 16K 请求（405B 仅 15.14 个），需按会话到达率与平均停顿时间核定卡数（例如平均同时有 120 个暂停中的 70B 16K 会话，仅停放层就需要约 644 GB 容量，对应至少 6 张 128 GB 卡并做成多路交织 region）。更前沿的方向是 CXL 近存计算加速器，在内存侧直接做稀疏 token 页筛选避免搬回 GPU，已有研究报告吞吐最高提升 21.9 倍[[22]](https://arxiv.org/abs/2511.00321)，目前仍依赖专用硬件。

## 第 10 章 · 上线前核对清单、模拟器练习与自测

### 📌 核对清单

| 检查项 | 怎样查 | 通过的标志 |
|---|---|---|
| 容量账 | 用 `sim_cxl_kv.py` 算每 token KV 及 HBM/DRAM/CXL 容纳请求数（第 1 章） | 三层容量上限清楚 |
| 访问路径 | 画出 KV 从 HBM 经 PCIe 到 CPU 再到 Type 3 卡的拓扑（第 2、3 章） | GPU 回载走最近 CPU 端口 |
| 延迟实测 | 在真卡上测 load 延迟，不用远端 NUMA 模拟（第 4 章） | 按最差供应商实测留余量 |
| 带宽最小值 | 逐段对比 GPU PCIe、CXL 链路、交换机上游与控制器效率（第 5 章） | 规划基于实测最小值而非链路标称 |
| 交织配置 | 多卡用 `cxl create-region` 建交织 region（第 5、7 章） | 顺序读写带宽随卡数增长 |
| 池化边界 | 区分 2.0 池化与 3.0 共享，池规模控在 8–16 插槽（第 6 章） | 延迟增量可控、容量收益可算 |
| Linux 配置 | 检查 region 类型、DAX 或 `system-ram`、无 CPU NUMA 节点（第 7 章） | 无自动上线冲突、节点清晰 |
| 缓冲落点 | 监控各 NUMA 节点用量，确认停放 KV 显式落在 CXL 节点（第 7、9 章） | 本地 DRAM 不被挤占、回载延迟平稳 |
| 只停放不流式 | 确认解码期间活跃 KV 全在 HBM（第 8 章） | TPOT 与关闭卸载一致 |
| 回载对比重算 | 实测回载时间与目标 MFU 下的预填充重算时间（第 8 章） | 回载显著快于重算 |
| 写回策略 | 按 CXL 实测写带宽选 `write_through_selective` 或 `write_back`（第 9 章） | 写回流量不打满 CXL 卡 |

### 练习

所有计算与拐点均可直接在 [`26-cxl/`](../26-cxl/) 下用 CPU 模拟器复现（或打开章末 Colab notebook）：

```bash
cd 26-cxl
python3 test_gpu26.py -v
python3 sim_cxl_kv.py
python3 sim_cxl_kv.py --model llama3-405b --ctx 16384 --mfu 0.5
```

1. **跨模型容量与停放对比**：分别用 `--model llama3-8b`、`llama3-70b` 和 `llama3-405b` 跑 `sim_cxl_kv.py`，对比单张 128 GB CXL 卡能停放的 16K 请求数以及 16-token 块经 PCIe 与 400 Gb/s NIC 的耗时。
2. **回载 vs 重算对 MFU 的敏感度**：固定 `--model llama3-70b --ctx 16384`，把 `--mfu` 分别改为 `0.3`、`0.5` 和 `0.8`，观察单张 CXL-A 卡回载（303.9 ms）在什么 MFU 下会反过来慢于重算。
3. **写回策略带宽压测**：对照 `sim_cxl_kv.py` 的写回流量函数，计算当请求到达率升至 `4 req/s` 时，要撑住 `write_through_selective` 需要几路交织的 CXL-A 卡。
4. **Linux NUMA 拓扑巡检**：在手边带有 CXL 内存或双路 NUMA 的 Linux 机器上运行 `numactl --hardware` 与 `cxl list`，核对无 CPU 节点的内存距离表。

### 自测题

1. Llama 3 70B 每 token 的 KV 为什么是 327,680 字节？16K 请求在 8 卡 TP 下每张卡占多少？
2. CXL.cache 和 CXL.mem 的访问方向各是什么？KV 停放依赖哪一个？
3. 为什么今天的 H100 服务器上，KV 落在 CPU 一侧的 Type 3 内存而非 GPU 直连的 Type 2？
4. CXL Access Coordinates 的延迟和带宽分别按什么规则汇总？为什么对 640 KiB 的 KV 块拷贝来说 90 ns 延迟几乎可以忽略？
5. CXL 2.0 池化与 CXL 3.0 共享有什么本质区别？Pond 用多大插槽的池拿到 7% 的 DRAM 成本下降？
6. 为什么不能在解码时每步从 CXL 流式读 KV？停放回载与整段重算的时间对比如何？

**下一步**：CXL 给主机侧增加了大容量停放层，但 GPU 与它之间仍隔着一条 64 GB/s 的 PCIe。下一章 GPU-27（[GPU-27｜硬件｜NVL72 与 Grace-Blackwell Superchip：打穿 TP=8](./27-nvl72.md)）讲 NVL72 与 Grace-Blackwell 如何把 72 张 GPU 和 36 颗 Grace CPU 连进同一个高带宽域。

## 参考文献

按正文首次引用顺序编号，资料截至 2026 年 11 月中。

[1] Llama Team, AI @ Meta. The Llama 3 Herd of Models. arXiv 2407.21783 [arxiv.org/pdf/2407.21783](https://arxiv.org/pdf/2407.21783)

[2] NVIDIA H100 Tensor Core GPU 产品页 [www.nvidia.com/en-us/data-center/h100/](https://www.nvidia.com/en-us/data-center/h100/)

[3] Das Sharma, Agarwal. Compute Express Link 3.0 白皮书. CXL Consortium [computeexpresslink.org/wp-content/uploads/2023/12/CXL_3.0_white-paper_FINAL.pdf](https://computeexpresslink.org/wp-content/uploads/2023/12/CXL_3.0_white-paper_FINAL.pdf)

[4] Linux 内核文档. CXL Devices and Protocols [docs.kernel.org/driver-api/cxl/devices/device-types.html](https://docs.kernel.org/driver-api/cxl/devices/device-types.html)

[5] Li et al. Pond: CXL-Based Memory Pooling Systems for Cloud Platforms. ASPLOS 2023, arXiv 2203.00241 [arxiv.org/pdf/2203.00241](https://arxiv.org/pdf/2203.00241)

[6] Sun et al. Demystifying CXL Memory with Genuine CXL-Ready Systems and Devices. MICRO 2023, arXiv 2303.15375 [arxiv.org/pdf/2303.15375](https://arxiv.org/pdf/2303.15375)

[7] Linux 内核文档. CXL Access Coordinates Computation [docs.kernel.org/driver-api/cxl/linux/access-coordinates.html](https://docs.kernel.org/driver-api/cxl/linux/access-coordinates.html)

[8] Wang et al. Exploring and Evaluating Real-world CXL: Use Cases and System Adoption. IPDPS 2025, arXiv 2405.14209 [arxiv.org/pdf/2405.14209](https://arxiv.org/pdf/2405.14209)

[9] vLLM 文档. Disaggregated Prefilling（KV connector 列表） [docs.vllm.ai/en/latest/features/disagg_prefill/](https://docs.vllm.ai/en/latest/features/disagg_prefill/)

[10] SGLang 文档. HiCache System Design and Optimization [docs.sglang.io/advanced_features/hicache_design.html](https://docs.sglang.io/advanced_features/hicache_design.html)

[11] NVIDIA DGX H100 User Guide: Introduction [docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html](https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html)

[12] Cheng et al. LMCache: An Efficient KV Cache Layer for Enterprise-Scale LLM Inference. arXiv 2510.09665 [arxiv.org/abs/2510.09665](https://arxiv.org/abs/2510.09665)

[13] CXL Consortium. About CXL（含 CXL 4.0 要点） [computeexpresslink.org/about-cxl/](https://computeexpresslink.org/about-cxl/)

[14] NVIDIA GH200 Grace Hopper Superchip 产品页 [www.nvidia.com/en-us/data-center/grace-hopper-superchip/](https://www.nvidia.com/en-us/data-center/grace-hopper-superchip/)

[15] Linux 内核文档. Compute Express Link Driver Theory of Operation [docs.kernel.org/driver-api/cxl/theory-of-operation.html](https://docs.kernel.org/driver-api/cxl/theory-of-operation.html)

[16] ndctl 项目文档. cxl-create-region(1) [raw.githubusercontent.com/pmem/ndctl/main/Documentation/cxl/cxl-create-region.txt](https://raw.githubusercontent.com/pmem/ndctl/main/Documentation/cxl/cxl-create-region.txt)

[17] Linux 内核文档. CXL DAX Driver Operation [docs.kernel.org/driver-api/cxl/linux/dax-driver.html](https://docs.kernel.org/driver-api/cxl/linux/dax-driver.html)

[18] ndctl 项目文档. daxctl-reconfigure-device(1) [raw.githubusercontent.com/pmem/ndctl/main/Documentation/daxctl/daxctl-reconfigure-device.txt](https://raw.githubusercontent.com/pmem/ndctl/main/Documentation/daxctl/daxctl-reconfigure-device.txt)

[19] Linux 内核文档. CXL Memory Allocation: The Page Allocator [docs.kernel.org/driver-api/cxl/allocation/page-allocator.html](https://docs.kernel.org/driver-api/cxl/allocation/page-allocator.html)

[20] Linux 内核文档. CXL Memory Allocation: Reclaim [docs.kernel.org/driver-api/cxl/allocation/reclaim.html](https://docs.kernel.org/driver-api/cxl/allocation/reclaim.html)

[21] Maruf et al. TPP: Transparent Page Placement for CXL-Enabled Tiered-Memory. ASPLOS 2023, arXiv 2206.02878 [arxiv.org/abs/2206.02878](https://arxiv.org/abs/2206.02878)

[22] Scalable Processing-Near-Memory for 1M-Token LLM Inference: CXL-Enabled KV-Cache Management Beyond GPU Limits. arXiv 2511.00321 [arxiv.org/abs/2511.00321](https://arxiv.org/abs/2511.00321)

[23] NVIDIA. ConnectX-7 Datasheet [www.nvidia.com/content/dam/en-zz/Solutions/networking/ethernet-adapters/connectx-7-datasheet-Final.pdf](https://www.nvidia.com/content/dam/en-zz/Solutions/networking/ethernet-adapters/connectx-7-datasheet-Final.pdf)

[24] Qin et al. Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving. arXiv 2407.00079 [arxiv.org/pdf/2407.00079](https://arxiv.org/pdf/2407.00079)

---

[在 Colab 里跑本章 CPU 练习](https://colab.research.google.com/github/zyaochen/zero-to-gpu/blob/main/colab/26-cxl.ipynb) · 上一章：[GPU-25｜LLM｜投机解码：αK 与 MTP / EAGLE 谱系](./25-speculative.md) · [目录](./README.md) · 下一章：[GPU-27｜硬件｜NVL72 与 Grace-Blackwell Superchip：打穿 TP=8](./27-nvl72.md)
