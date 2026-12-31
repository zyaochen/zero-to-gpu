# GPU-34｜LLM｜功耗墙、AFD 与 SSD 直连 KV：MiniMax-M4 时代的硬件协同账本

> 🎯 **这篇文档解决什么问题**：前三十三篇把 GPU 优化拆进了五项时间账 $`T = T_{\text{compute}} + W_{\text{mem}} + W_{\text{host}} + W_{\text{comm}} + W_{\text{idle}}`$，但大多默认两条前提：芯片在标称频率下跑、热 KV 装得进 HBM。2026 年 12 月发布的 MiniMax-M4（2.74T 总参、66B 激活、1M 上下文，arXiv:2612.11484）及同期开源的 MSA2、MFlashKV 把这两条前提一起掀翻：持续 prefill 还没碰到算力屋顶就先撞上 TDP 功耗墙并把降频尾巴砸给下游算子；百万上下文 KV 被按 4 KiB NVMe SSD 物理页对齐，由 GPU warp 或昇腾 AIV 直接发起裸块读写；384 个路由专家在 Attention-FFN 分离（AFD）下呈现尖锐的 EP16 拐点；68 层解码被压成 136 个常驻 megakernel 并用 16 字节 epoch arena 替换 NCCL。本文把这四笔新账放回全系列时间账里做代数推导与工程拆解，并配三个纯 Python 标准库 CPU 模拟器逐条复现拐点。

> 💡 **扩展 GPU-02、GPU-22 与 GPU-23**：GPU-02（[GPU-02｜硬件｜性能账本：Roofline、算术强度与三类瓶颈](./02-ledger.md)）建立了带宽与算力双屋顶模型，GPU-22（[GPU-22｜LLM｜MoE 与专家并行](./22-moe-ep.md)）拆解了 EP 通信账，GPU-23（[GPU-23｜LLM｜推理系统：KV cache、PagedAttention 与 PD 分离](./23-inference.md)）讲透了 HBM 内的 KV 管理与 PD 分离。本篇在此之上叠加第三道屋顶（TDP 功耗频率墙）、SSD 直连介质层级（MFlashKV）和跨微批 AFD 专家并行拐点。

**阅读地图与使用方式**：第 1 章把四项机制映射回五项时间账；第 2 章推导 MSA2 的 4 KiB 块对齐、16-bit 键打包、Q-outer 反向原子流量、双层前瞻敏感度与 MFlashKV 零 CPU I/O 通路；第 3 章推导 AFD FP4 SwiGLU 算术强度与 EP8/EP16/EP32 拐点，并核算昇腾 950DT 异构超节点的硬件配比；第 4 章拆解 DVFS 功耗-频率耦合、能耗导向调优与 ABBA 交替基准漂移抵消证明；第 5 章分析 Fast MegaEngine 136 常驻核与 16 字节 epoch arena 的内存序与可见性；第 6 章梳理训练与 RL 侧的硬件协同延伸；第 7 章给出上线前排查核对表、诚实边界、动手练习与 6 道自测题。

**代码**：配套目录 [`34-power-wall-ssd-kv/`](../34-power-wall-ssd-kv/) 包含 `sim_ssd_kv.py`、`sim_afd_ep.py`、`sim_power_wall.py` 和 `test_gpu34.py`（纯 Python 3.10+ 标准库，CPU 直接运行），对应在线 notebook 见 [Colab 入口](https://colab.research.google.com/github/zyaochen/zero-to-gpu/blob/main/colab/34-power-wall-ssd-kv.ipynb)。

**🧭 主线位置**：GPU-00（[GPU-00｜索引｜从 0 开始 GPU 优化：路线、章节与练习](./README.md)）确立了「把等待一层层消掉」的主线。上一章 GPU-33（[GPU-33｜LLM｜Tensor Core 三代跃迁：Volta→Turing→Ampere→Hopper，为什么每代都要重写 kernel](./33-tensor-core-generations.md)）回答了乘加变快后为什么每代都要重写 kernel；本章往前再走一步——当低精度算子已经把 Tensor Core 推到硬件 TDP 上限、同时 1M 上下文突破 HBM 容量时，时间账该怎么重算。

## 导读：先给结论

- **时间账必须加入 TDP 频率项与存储页对齐项**。在持续 prefill 负载下，动态功耗满足 $`P_{\text{dyn}} \propto f^{\kappa}`$（$`\kappa > 2`$），单次操作能耗满足 $`E_{\text{op}} \propto f^{\kappa - 1}`$；高功耗上游算子触发的降频会经共享频率状态拖慢下游 MSA2 与 MoE 约 10%，而强行限频或串行化反而造成 60%–150% 的端到端退化（第 4 章）[[1]](https://arxiv.org/abs/2612.11484)。
- **能耗导向调优的关键是少搬片外字节，而不是压低算力**。以减少片外 HBM 流量为目标的能耗调优，让多层 prefill 延迟下降约 6%，其中超过一半的加速来自下游算子的频率恢复；为了剔除线性热漂移，必须采用 ABBA 交替端到端基准协议（第 4 章）[[1]](https://arxiv.org/abs/2612.11484)。
- **把 1M KV 放进 SSD 不拖慢延迟，前提是块大小与 4 KiB NVMe 页 1:1 对齐加双层前瞻**。MSA2 用 128:1 共享 KV 与无旋转 Value（$`d_k = 256, d_v = 192`$），把每 token FP8 KV 压到 17,408 B（17.0 KiB/tok），16-token 块恰好 4,096 B（读放大 1.00×）；MFlashKV 让 GPU warp 或昇腾 AIV 直接驱动 NVMe 队列，零 CPU 参与、无常驻轮询核，每 GB KV 存储成本降约 99.4%（第 2 章）[[1]](https://arxiv.org/abs/2612.11484)[[2]](https://github.com/MiniMax-AI/MFlashKV)。
- **MSA2 在 SM100 上相对 MSA 全线提速，反向原子流量降到 57.1%**。BF16 前向 3.98×、BF16 反向 1.54×、FP8 prefill 4.48×、FP8 decode 8.00×（作者口径），Q-outer 反向内核把 KV 原子累加流量压缩到 $`256 / (256 + 192) = 57.1\%`$（第 2 章）[[1]](https://arxiv.org/abs/2612.11484)[[3]](https://github.com/MiniMax-AI/MSA)。
- **AFD 解码下 EP16 落在权重带宽与 INT8 combine 墙的交点**。384 路由专家在 EP8 下每卡 48 专家、权重读取量是 EP16 的 2 倍；在 EP32 下每卡 12 专家、还没到 FP4 算力屋顶就先撞 combine 通信墙；配合独立索引器（延迟 -10%、吞吐损失 <2%）与算子融合（延迟 -8%），昇腾 950DT 在 100 tps/user 下达 1,589 tps/chip（第 3 章）[[1]](https://arxiv.org/abs/2612.11484)。
- **Fast MegaEngine 把 68 层解码压到 136 个常驻核，用 16 B epoch arena 去掉 NCCL 与 host 同步**。TP8 下每层仅 2 个常驻核（Rank0 额外算前瞻索引共 137 核），卡间直接写对端映射显存的 16 字节带 epoch 记录，把 $`W_{\text{host}}`$ 与集合同步账从 4.62 ms 压至 0.14 ms（`sim_ssd_kv.py` 示意，第 5 章）[[1]](https://arxiv.org/abs/2612.11484)。

## 第 1 章 五项时间账的 2026 升级：当算力不再是第一道墙

在 GPU-02 里，我们习惯用一条静态 Roofline 判生死：算术强度低于脊点就是 $`W_{\text{mem}}`$（显存带宽受限），高于脊点就是 $`T_{\text{compute}}`$（算力受限）。这条双段折线在 BF16 时代足够好用，但到了 2026 年末的万亿多模态 MoE 与 1M 上下文长程 Agent 推理，静态 Roofline 漏掉了两项直接改写时间账的物理现实：

1. **HBM 装不下热 KV，存储层级向下延伸到 NVMe SSD**。当单条 Agent 会话动辄 128K–1M token，把全部 KV 留在 HBM 会锁死并发上限；但一旦把 KV 挪到 SSD，如果块大小与 4 KiB 物理页对不上，或者每次读取都经过 Linux 页缓存、内核块层和主机中断，随机读放大与尾延迟抖动会让新增的 $`W_{\text{mem}}`$ 和 $`W_{\text{host}}`$ 瞬间击穿 TPOT SLO。
2. **低精度把芯片推到 TDP 墙，有效频率变成跨算子耦合变量**。当 FP8/FP4 融合内核把 Tensor Core 与 HBM 控制器同时拉满，片上电源管理模块（DVFS）会为了守住热设计功耗（TDP）强制降频。此时有效算力 $`P_{\text{eff}}(t) = P_{\text{peak}} \cdot f(t)`$ 不再是常数，上游一个高功耗投影 GEMM 拉低的频率滑窗会顺延到紧随其后的注意力与 MoE 算子上。

把这两项耦合显式写回时间账，单层实际耗时就不再是孤立算子耗时的简单求和，而是频率状态与异步 I/O 隐藏窗口的函数：

$$
T_{\text{layer}} = \sum_{i} \frac{T_{i,\text{nom}}}{f_i(\mathbf{P}_{\le i})} + \max\!\bigl(0,\; t_{\text{SSD\_wave}} - m \cdot t_{\text{compute\_layer}}\bigr) + W_{\text{comm}} + W_{\text{host}}
$$

其中 $`f_i(\mathbf{P}_{\le i}) \le 1`$ 表示第 $`i`$ 个算子执行时受自身及上游功耗历史影响的相对运行频率，$`m`$ 为跨层前瞻深度。

![MiniMax-M4 时代的五项时间账：TDP 功耗墙与 4 KiB SSD 对齐进主线](assets/34-power-wall-ssd-kv/fig-01.svg)

图 1 把 MiniMax-M4 技术报告 §3 中披露的四项核心硬件协同机制逐一锚定回本系列的五项时间账：TDP 能耗调优改写 $`T_{\text{compute}}`$ 的有效频率分母，MSA2 + MFlashKV 重构 $`W_{\text{mem}}`$ 的介质层级与块粒度，AFD EP16 与 peer-mapped arena 治理 $`W_{\text{comm}}`$，Fast MegaEngine 与双层前瞻分别压掉 $`W_{\text{host}}`$ 与 $`W_{\text{idle}}`$。接下来四章逐一打开这四笔账的推导与边界条件。

## 第 2 章 MSA2 与 MFlashKV：4 KiB 页对齐、双层前瞻与零 CPU 驱动

把 KV cache 卸载到 SSD 并不是新想法，但过去大多数卸载系统都卡在两道硬损耗上：一是注意力 KV 块字节数与 NVMe SSD 4 KiB 物理页失配造成的随机读放大（read amplification），二是经过 host CPU、文件系统页缓存和中断调度引入的尾延迟抖动。MiniMax-M4 把这两道墙拆成了模型几何层（MSA2）与存储驱动层（MFlashKV）的咬合设计[[1]](https://arxiv.org/abs/2612.11484)[[2]](https://github.com/MiniMax-AI/MFlashKV)[[3]](https://github.com/MiniMax-AI/MSA)。

### 2.1 128:1 共享 KV、4 KiB 页对齐与读放大算账

MSA2 在 68 层模型中为每层配置 128 个查询头、共享 **1 个 KV 头**（128:1 GQA/MQA 极致压缩），单 token 仅缓存一个 256 维向量：前 64 维施加 RoPE 旋转位置编码，后 192 维不旋转并**直接复用为 Value**。把 Value 与无旋转 Key 维度合并，既省掉了独立 Value 存储，又避开了 VO-RoPE 类方案在 BF16/FP8 精度下做逆旋转还原 Value 时引入的舍入误差。

按 FP8（$`b_{\text{fp8}} = 1\text{ B/elem}`$）逐项核算存储几何：

$$
\text{KV}_{\text{tok}} = L \cdot n_{\text{kv}} \cdot d_k \cdot b_{\text{fp8}} = 68 \times 1 \times 256 \times 1 = 17{,}408\text{ B} = 17.0\text{ KiB/tok}
$$

相比前代 MSA，单 token 全模型 KV 直接压到 1/4；哪怕是 1M（$`1{,}048{,}576`$）上下文，单条请求的完整 KV 也只有 $`17.0\text{ KiB} \times 1{,}048{,}576 = 17.0\text{ GiB}`$，这让普通企业级 NVMe SSD 阵列可以轻松承载数百上千条百万级上下文会话。

更关键的咬合发生在块大小与 NVMe 物理页之间。NVMe SSD 的最小物理读写与地址映射粒度是 $`P = 4{,}096\text{ B}`$（4 KiB）。若一个逻辑 KV 块的有效载荷为 $`B_{\text{blk}} = s_{\text{blk}} \cdot n_{\text{kv}} \cdot d_k \cdot b_{\text{fp8}}`$ 字节，按页向上取整后，单次随机读的实际物理读放大系数为：

$$
\text{RA}(B_{\text{blk}}) = \frac{\lceil B_{\text{blk}} / P \rceil \cdot P}{B_{\text{blk}}}, \qquad P = 4{,}096\text{ B}
$$

下表比较不同块 token 数 $`s_{\text{blk}}`$ 在 $`d_k = 256`$、FP8 下的页对齐、读放大以及 1M 上下文块总数：

| 块大小 $`s_{\text{blk}}`$ | 载荷 $`B_{\text{blk}}`$ | 占用 4 KiB 页数 | 读放大 $`\text{RA}`$ | 1M 上下文块数 | 能否装入 16-bit 块号 |
|---|---|---|---|---|---|
| 8 token | 2,048 B | 1 | 2.00× | 131,072 | 否（超 65,536） |
| 10 token | 2,560 B | 1 | 1.60× | 104,858 | 否 |
| 12 token | 3,072 B | 1 | 1.33× | 87,382 | 否 |
| **16 token** | **4,096 B** | **1** | **1.00×** | **65,536** | **是（精确满额）** |
| 24 token | 6,144 B | 2 | 1.33× | 43,691 | 是（但跨 2 页） |
| 32 token | 8,192 B | 2 | 1.00× | 32,768 | 是（稀疏粒度变粗一倍） |

这张表说明 `block_tokens = 16` 由三重硬件与算法约束唯一确定：

1. **精确 1:1 页对齐**：$`16 \times 256 \times 1\text{ B} = 4{,}096\text{ B}`$，既无半页浪费（$`\text{RA} = 1.00\times`$），也不会跨两页触发两次闪存页读取。若退回到未对齐的 10-token 块（2,560 B），SSD 仍得读满整个 4 KiB 页，平白多搬 60% 废字节（$`\text{RA} = 1.60\times`$）。
2. **16-bit 块号 + 16-bit 分数拼装 32-bit TopK 键**：1M（$`2^{20}`$）上下文除以 16 恰好是 $`65{,}536 = 2^{16}`$ 个块，块号刚好填满 `uint16`（0..65535）。把保序编码后的 16-bit 块相关性分数放在高 16 位、16-bit 块号放在低 16 位，拼成一个 32-bit 无符号键 `(score_u16 << 16) | block_id_u16`，稀疏索引器的 TopK 排序就能在寄存器和共享内存里用单条 32-bit 比较或基数排序指令完成，不用维护单独的 `(score, index)` 结构体数组。一旦把块长缩到 8 token，块数变成 131,072 溢出 `uint16`，TopK 键被迫扩到 64-bit，寄存器与共享内存带宽开销直接翻倍。
3. **可控的稀疏读取带宽**：每次稀疏选择固定取 $`k = 128`$ 个块（$`128 \times 16 = 2{,}048`$ token），单层读取 $`128 \times 4\text{ KiB} = 512\text{ KiB}`$，全模型 68 层每步仅需搬运 $`68 \times 512\text{ KiB} = 34.0\text{ MiB/step}`$。

### 2.2 Q-outer 反向核与 57.1% 原子流量压缩

在 128:1 共享 KV 的稀疏注意力反向传播里，如果沿用常规 K/V-outer 或朴素梯度累加布局，128 个查询头对同一份稀疏 KV 块并发写梯度会造成严重的全局显存原子竞争；如果把 Key 与 Value 的梯度拆开各自做原子加，单 token 需要累加的维度是 $`d_k + d_v = 256 + 192 = 448`$。

MSA2 的训练反向采用 **Q-outer 反向核**，外层按 Query 块划分线程块，使 $`\mathrm{d}Q`$ 停留在寄存器内累加、完全免去原子操作；同时利用「后 192 维 Value 与 Key 共享同一物理存储向量」的结构性质，在片上先把来自 $`S = QK^{\top}`$ 的 $`\mathrm{d}K_{\text{tail}}`$ 和来自 $`O = PV`$ 的 $`\mathrm{d}V`$ 合并成单一 256 维梯度向量，再一次性对 KV 缓冲区发原子累加。由此，KV 侧原子累加流量相对独立 K/V 布局的压缩比为：

$$
\rho_{\text{atomic}} = \frac{d_k}{d_k + d_v} = \frac{256}{256 + 192} = \frac{256}{448} \approx 57.1\%
$$

也就是说，仅靠结构共享加 Q-outer 规约顺序，就凭空消掉了 **42.9%** 的全局原子写流量。

![MSA2 内核较 MSA 全线提速，FP8 解码吞吐达到 8.00 倍](assets/34-power-wall-ssd-kv/fig-03.svg)

图 3 总结了论文 §3.1.2 与 `MiniMax-AI/MSA` 仓库公布的 SM100 内核吞吐（作者口径，MSA 基线 = 1.00×）：BF16 反向 **1.54×**、BF16 前向 **3.98×**、FP8 prefill **4.48×**、FP8 decode **8.00×**；配合投机在线 softmax（Speculative Online softmax）另带来约 **10%** 加速。

### 2.3 双层前瞻敏感度与 MFlashKV 两阶段零 CPU 通路

即使单块 4 KiB 严丝合缝，企业级 NVMe SSD 的一次随机读仍要百微秒量级。如果等第 $`n`$ 层注意力开算才去读 SSD，计算流必然停下来干等。MSA2 用 **2 层前瞻（$`m = 2`$）** 解耦了「选块」与「用块」：在第 $`n - 2`$ 层末尾就用中间激活 $`\text{RMSNorm}_n(x'_{n-2})`$ 算出第 $`n`$ 层的 Top-128 块索引并立即发射 SSD 读取。

记单层计算耗时为 $`t_{\text{layer}}`$，前瞻层数为 $`m`$，单波 SSD 读取耗时为 $`t_{\text{SSD}}`$，则可用隐藏窗口与暴露出来的等待时间满足：

$$
W_{\text{window}} = m \cdot t_{\text{layer}}, \qquad t_{\text{exposed}} = \max\!\bigl(0,\; t_{\text{SSD}} - m \cdot t_{\text{layer}}\bigr)
$$

前瞻层数 $`m`$ 的选择存在清晰的工程敏感度边界（以 `sim_ssd_kv.py` 的示意单层耗时 $`t_{\text{layer}} = 0.18\text{ ms}`$ 为例）：

- **$`m = 1`$**：隐藏窗口仅 0.18 ms，遇到 0.30 ms 的常规 SSD 波次会直接暴露 0.12 ms 气泡，每步 68 层累积损失超过 8 ms；
- **$`m = 2`$（MSA2 选择）**：隐藏窗口翻倍至 0.36 ms，可以把 0.15 ms 与 0.30 ms 的正常 SSD 波次完全盖住（$`t_{\text{exposed}} = 0.00\text{ ms}`$）；只有当 SSD 出现 0.45 ms 的尾延迟尖峰时，才会暴露出 0.09 ms；
- **$`m \ge 3`$**：虽然隐藏窗口继续变宽，但用三层前的激活预测第 $`n`$ 层 TopK 块会让索引近似误差上升，而且在飞（in-flight）的预取 HBM 中转缓冲区会按 $`m`$ 倍增长，挤占并发配额。

要让这 0.36 ms 的窗口不被操作系统抖动吞掉，数据通路必须彻底绕开 host CPU。MFlashKV 通过内核模块 `mflashkv_target.ko` 独占接管 NVMe 控制器，把提交队列（SQ）、完成队列（CQ）与门铃寄存器（Doorbell）直接映射到加速器可见地址空间[[2]](https://github.com/MiniMax-AI/MFlashKV)：

- **CUDA 后端（SM90+）**：GPU warp 直接向本地 NVMe SQ 写 64 字节命令并敲门铃（跨机则经 DOCA GPUNetIO + RoCEv2 访问远端 SSD 池）；`finish` 阶段借助 **Hopper TMA** 把完成页搬进共享内存，再由 16 个 warp 分散写入目标 HBM 槽位。
- **昇腾 950 AIV 后端**：矢量核直接通过 **UDMA** 访问本地 CPU URMA 导出的内存段，完成同类零 CPU 搬运。
- **两阶段流式 API 与 CUDA Graph 兼容**：`submit_batches` 在原生计算流上发射第一波 SSD 请求后立即返回，**不启动常驻轮询核（persistent polling kernel）**，避免白白占用 SM；`finish_batches` 在第 $`n`$ 层注意力前排空剩余波次。因为全程零逐 I/O CPU 介入、无主机回调，整条路径可以直接录进 CUDA Graph。

![MSA2 双层前瞻腾出 0.36 ms 隐藏窗口，把 0.30 ms 的 SSD 波次完全盖住](assets/34-power-wall-ssd-kv/fig-02.svg)

运行配套模拟器 `34-power-wall-ssd-kv/sim_ssd_kv.py`，可以完整复现上述存储几何、读放大对比与双层前瞻边界：

```bash
cd 34-power-wall-ssd-kv
python3 sim_ssd_kv.py
```

```text
=== MSA2 + MFlashKV Storage Ledger ===
KV per token (FP8, 68L) : 17408 B (17.0 KiB/tok)
16-token block size     : 4096 B (4 KiB) -> NVMe RA = 1.00x
Unaligned 10-tok block  : 2560 B -> NVMe RA = 1.60x
1M context block count  : 65536 (fits 16-bit ID: True)
Selected KV per step    : 2048 tokens, 512 KiB/layer, 34.0 MiB/step
Q-outer backward atomic : 57.1% (256/448)

=== 2-Layer Lookahead SSD Hiding (layer_compute=0.18 ms) ===
SSD wave 0.15 ms -> window 0.36 ms, exposed 0.00 ms, hidden=True
SSD wave 0.30 ms -> window 0.36 ms, exposed 0.00 ms, hidden=True
SSD wave 0.45 ms -> window 0.36 ms, exposed 0.09 ms, hidden=False
```

只要单次 SSD 波次延迟（例如图 2 中第 $`n - 2`$ 层花 0.06 ms 选块后发起的 0.30 ms 读取，跨 0 到 0.54 ms 三层时间轴）落在 2 层计算窗口内，暴露的 $`W_{\text{idle}}`$ 就是 0.00 ms。顺着这笔账再算一下吞吐容量：每条活跃请求每步全模型读取 $`34.0\text{ MiB}`$（$`68 \times 128 = 8{,}704`$ 次 4 KiB 裸块读）。如果解码一步耗时 20 ms（50 tok/s 单用户速度），单条请求对 SSD 的稳态读带宽需求约 $`34.0\text{ MiB} / 0.02\text{ s} \approx 1.70\text{ GiB/s}`$（约 435k 4 KiB IOPS）；一台配 8 块企业级 PCIe Gen5 NVMe SSD 的服务器（聚合随机读轻松过 40–60 GiB/s）即可在不拖慢单请求 TPOT 的前提下，把百万上下文的并发请求数从全 HBM 下的寥寥数条推升一个数量级。同时因为只有前瞻窗口内的 $`m = 2`$ 层在飞块需要驻留 HBM 中转缓冲区，每条请求在 HBM 中的临时中转占用仅 $`2 \times 512\text{ KiB} = 1\text{ MiB}`$，几乎不吃显存。论文报告 MFlashKV 在维持与全 HBM 同等单请求 TPOT 的前提下，靠更高并发拉升集群吞吐，每 GB KV 存储成本较全 HBM 降低约 **99.4%**[[1]](https://arxiv.org/abs/2612.11484)。

## 第 3 章 AFD 屋顶线与 EP16 拐点：异构超节点的 MoE 算账

把 KV 卸出 HBM 解开了显存容量枷锁，并发得以大幅抬升；但并发一上来，384 个路由专家的权重读取与跨卡 combine 通信立刻取代 KV 成为解码新瓶颈。这一章把 MiniMax-M4 §3.3.3 的 **AFD（Attention-FFN Disaggregation）** FP4 SwiGLU 屋顶线从第一性原理推一遍，算清 EP8 / EP16 / EP32 的倒 U 型拐点，再解释为什么国产昇腾 950DT 在 FP4 算力仅 0.13× GB300 的条件下仍能跑出高吞吐。

### 3.1 FP4 SwiGLU 算术强度的代数推导

在 MiniMax-M4 的路由专家里，每个专家是一个 SwiGLU 前馈网络，包含三个线性投影矩阵 $`W_{\text{gate}}, W_{\text{up}} \in \mathbb{R}^{h \times f}`$ 和 $`W_{\text{down}} \in \mathbb{R}^{f \times h}`$（$`h = 7{,}168,\; f = 5{,}120`$）。假设某个微批中恰好有 $`n_e`$ 个 token 被路由到该专家：

1. **计算量（FLOPs）**：三次矩阵乘各占 $`2 h f n_e`$ 次浮点运算（每次乘加算 2 FLOP），忽略逐元素 SiLU 与哈达玛积的低阶项，单专家总计算量为 $`\text{FLOPs}(n_e) = 6 h f n_e`$。
2. **权重访存字节**：三个矩阵共有 $`3 h f`$ 个参数；采用 1D 块缩放的 FP4 表示时，每个参数占 0.5 B 载荷加约 0.0625 B 块缩放元数据（$`\beta_4 = 0.5625\text{ B/param}`$），权重读总字节为 $`3 \beta_4 h f`$。
3. **激活访存字节**：输入、中间状态与输出读写与 $`n_e`$ 成正比，记每 token 激活读写为 $`c`$ 字节（`sim_afd_ep.py` 取 $`c = 4 h \times 1\text{ B} = 28{,}672\text{ B}`$）。

分子分母相除，即得 MiniMax-M4 §3.3.3 的 FP4 SwiGLU 算术强度公式[[1]](https://arxiv.org/abs/2612.11484)：

$$
I_{\text{FFN}}(n_e) = \frac{6 h f n_e}{3 \beta_4 h f + c n_e}
$$

把公式拆成两个渐近区间看，物理直觉立刻清晰：

- **小批次区间**（$`c n_e \ll 3 \beta_4 h f`$，权重读取主导）：分母中激活项可忽略，公式退化为线性关系 $`I_{\text{FFN}}(n_e) \approx \frac{2}{\beta_4} n_e \approx 3.556\, n_e`$。代入 $`n_e = 4`$ 得 14.2 FLOP/B，$`n_e = 16`$ 得 56.5 FLOP/B，与模拟器输出完全吻合。在 FP4 脊点动辄上千 FLOP/B 的硬件上，如果 Attention 与 FFN 绑在同一批卡上，Attention 受并发和长上下文拖累，$`n_e`$ 只有个位数到十几，FP4 Tensor Core 会被彻底饿死在权重带宽墙下。
- **大批次饱和区间**（$`c n_e \gg 3 \beta_4 h f`$，激活读写主导）：算术强度趋近渐近上限 $`I_{\max} = \frac{6 h f}{c}`$。在 $`c = 4h`$、$`f = 5{,}120`$ 下，$`I_{\max} = \frac{6 \times 5120}{4} = 7{,}680\text{ FLOP/B}`$；半饱和点（权重流量与激活流量相等处）落在 $`n_e^* = \frac{3 \beta_4 h f}{c} = \frac{3 \times 0.5625 \times 5120}{4} = 2{,}160`$ token/专家。

AFD 的核心价值，就是把 Attention 节点群与 FFN 节点群拆开独立扩缩容，让多组 Attention 节点向同一组 FFN 节点汇聚微批，使有效每专家批次放大到 $`n_e^{\text{AFD}} \approx \frac{b \cdot R_A}{12 g}`$（其中 $`b`$ 为单 Attention 节点微批，$`R_A`$ 为 Attention 与 FFN 节点配比，$`g`$ 为路由分组系数），再配合跨微批共享专家融合与 **INT8 combine** 通信压缩，把 FFN 节点往算力屋顶方向推。

### 3.2 EP8 / EP16 / EP32 倒 U 型拐点推演

固定每张 FFN 卡的入口 token 预算 $`B_{\text{gpu}} = 256`$、总路由专家数 $`E = 384`$、Top-$`k = 4`$，我们来算改变专家并行度 $`\text{EP}`$ 时时间账的三项怎么动：

1. **单卡专家数与每专家批次**：单卡持有专家数 $`E / \text{EP}`$ 与 $`\text{EP}`$ 成反比；全局微批 $`B_{\text{gpu}} \cdot \text{EP}`$ 使每专家分到的 token 数 $`n_e = \frac{B_{\text{gpu}} \cdot \text{EP} \cdot k}{E}`$ 与 $`\text{EP}`$ 成正比。
2. **权重读取时间 vs 计算时间**：单卡总权重读取量 $`W_{\text{gpu}} \propto E/\text{EP}`$，因此 **EP 每翻倍，$`t_W`$ 精确减半**；但单卡总计算量正比于 $`(E/\text{EP}) \times n_e = B_{\text{gpu}} \cdot k`$，与 $`\text{EP}`$ 无关，因此 **$`t_C`$ 保持常数**！
3. **INT8 combine 通信时间**：远程路由比例 $`\frac{\text{EP} - 1}{\text{EP}}`$ 随 EP 趋近 1，更重要的是当 EP 从机内或紧耦合域（如 EP8、EP16）跨出到更大扇出域（EP32）时，all-to-all 的集合同步延迟与跨节点尾延迟出现阶跃式抬升。

![AFD 解码下 EP16 吞吐最高，EP8 受权重带宽拖累而 EP32 撞 Combine 墙](assets/34-power-wall-ssd-kv/fig-04.svg)

运行 `34-power-wall-ssd-kv/sim_afd_ep.py` 验证这组权衡：

```bash
cd 34-power-wall-ssd-kv
python3 sim_afd_ep.py
```

```text
=== AFD FP4 SwiGLU Arithmetic Intensity vs n_e ===
n_e =    4 -> I_FFN =   14.2 FLOP/B
n_e =   16 -> I_FFN =   56.5 FLOP/B
n_e =   64 -> I_FFN =  221.0 FLOP/B
n_e =  256 -> I_FFN =  813.8 FLOP/B
n_e = 1024 -> I_FFN = 2469.9 FLOP/B

=== EP8 vs EP16 vs EP32 Crossover (256 tokens/GPU, INT8 combine) ===
  EP Exp/GPU    n_e   W_GB  t_W(ms)  t_C(ms)   t_Comm     Step   tps/GPU Bound
   8      48   21.3   2.97    0.929    0.188    0.086    1.014  252342.6 weight_bw
  16      24   42.7   1.49    0.464    0.188    0.121    0.586  436986.5 weight_bw
  32      12   85.3   0.74    0.232    0.188    0.467    0.699  365976.4 combine
```

输出清晰呈现了论文 §3.3.3 的倒 U 型吞吐曲线（模拟器示意参数口径）：

- **EP8**：每卡背负 48 个专家，单步读权重 **2.97 GB**（精确是 EP16 的 2 倍），$`t_W = 0.929\text{ ms}`$ 占总步长的 91.6%，吞吐被压在 **252k tps/GPU**。
- **EP16**（最优拐点）：每卡降至 24 个专家，权重读量砍半至 **1.49 GB**（$`t_W = 0.464\text{ ms}`$），INT8 combine 仍停留在低延迟域（$`0.121\text{ ms}`$），总步长缩到 **0.586 ms**，吞吐跃升 **+73%** 至 **437k tps/GPU**。
- **EP32**：权重时间虽然进一步压到 0.232 ms（已逼近 0.188 ms 的计算下限），但跨节点 all-to-all combine 飙升到 **0.467 ms**，直接接管关键路径，总步长反弹至 **0.699 ms**，吞吐回落到 **366k tps/GPU**。

工程上很容易踩的一个坑是「见权重带宽受限就盲目把 EP 扩到最大」。上面这组账说明：只有当 EP 翻倍省下的 $`\Delta t_W = \frac{1}{2} t_W(\text{EP})`$ 大于新增加的 $`\Delta t_{\text{comm}}`$ 时，扩 EP 才是正收益；一旦跨出高带宽域边界，多出来的通信尾延迟会反噬掉全部带宽红利。

### 3.3 国产超节点昇腾 950DT 的硬件配比算账

这套 Roofline 思维搬到异构国产超节点上同样立竿见影。MiniMax-M4 报告 §3.3.1 给出了昇腾 950DT 相对 GB300 的硬件比例[[1]](https://arxiv.org/abs/2612.11484)：

| 维度 | 昇腾 950DT / GB300 相对比例 | 对 Roofline 与系统设计的含义 |
|---|---|---|
| HBM 容量 | **0.50×** | 无法靠单芯片 HBM 硬塞 1M KV，必须依赖 MSA2（17 KiB/tok）+ MFlashKV 卸载到 SSD |
| HBM 带宽 | **0.50×** | 访存斜率是 GB300 的一半，对权重压缩（FP4）与减少片外搬运更敏感 |
| FP4 峰值算力 | **0.13×** | **FP4 脊点仅 GB300 的 $`0.13 / 0.50 = 0.26\times`$**，更小的 $`n_e`$ 就能达到算力屋顶 |

这个 **0.26× 脊点比** 是读懂昇腾 950DT 调优策略的钥匙：在 GB300 上，FP4 脊点极高，解码很难离开带宽区；而在昇腾 950DT 上，算力与带宽的配比更紧凑（FP4 算力相对带宽低了近 4 倍），因此不必拼命堆极大并发去填算力黑洞，反而是把每步的固定延迟与冗余搬运切掉回报最高。MiniMax-M4 在昇腾 950DT 上实施的两项定制改造正是顺着这笔账走的：

1. **独立索引器设备**：把稀疏选块索引器拆到独立设备异步执行，单请求延迟降 **10%**，吞吐损失 **<2%**；
2. **深度算子融合**：把 QK/O 投影 GEMM 与 RMSNorm、RoPE、FP8 量化和 reduce-scatter 融合，压掉中间张量往返 HBM 的次数，单请求延迟再降 **8%**。

叠加 MSA2 + MFlashKV 后，昇腾 950DT 在 **100 tps/user** 的严格延迟约束下跑出了 **1,589 tps/chip**（作者自报服务配置口径）[[1]](https://arxiv.org/abs/2612.11484)。

## 第 4 章 功耗墙编程：跨算子频率溢出、能耗调优与 ABBA 纪律

在 GPU-06 与 GPU-33 中，算子优化的目标很单纯：盯着 Nsight Compute 里的单算子微基准，把 Tensor Core 推到标称峰值的八九成。MiniMax-M4 报告 §3.3.4 在持续 prefill 稳态上给出了一条反直觉的结论：**单算子微基准跑得最快的实现，放进多层端到端流水线里可能反而是最慢的**[[1]](https://arxiv.org/abs/2612.11484)。罪魁祸首是第三道屋顶——TDP 功耗墙。

### 4.1 DVFS 物理耦合：$`P_{\text{dyn}} \propto f^{\kappa}`$ 与跨算子降频尾巴

CMOS 数字电路的动态功耗服从基本物理关系 $`P_{\text{dyn}} = C_{\text{eff}} V^2 f`$。当 GPU 运行在高频满载区时，为了满足时序收敛，供电电压 $`V`$ 必须随频率 $`f`$ 同步上调（近似 $`V \propto f^{\gamma}`$，$`\gamma > 0.5`$）。代入功耗公式立即得到动态功耗与单次操作能耗的超线性耦合：

$$
P_{\text{dyn}}(f) \propto f^{\kappa} \quad (\kappa = 1 + 2\gamma > 2), \qquad E_{\text{op}}(f) = \frac{P_{\text{dyn}}(f)}{f} \propto f^{\kappa - 1}
$$

假设一个算子在标称频率 $`f = 1`$ 下的相对功率为 $`r = P(1)/P_{\text{TDP}}`$。一旦 $`r > 1`$（瞬时功耗越过 TDP 上限），硬件 DVFS 控制器必须把稳态运行频率拉低到：

$$
f_{\text{eff}} = \min\!\Bigl(1,\; r^{-1/\kappa}\Bigr)
$$

以 `sim_power_wall.py` 中的 $`\kappa = 2.5`$ 为例，如果上游的 QKV/O 投影 GEMM 因为激进的片外 HBM 访问与高翻转率使 $`r = 1.45`$，芯片稳态频率会被硬压到 $`1.45^{-1/2.5} \approx 0.862`$（降频 13.8%）。更麻烦的是，DVFS 的功率积分滑窗和芯片结温具有时间惯性——**频率状态是跨算子共享的**。投影 GEMM 退出后，紧跟着上场的 MSA2 注意力与 MoE 算子尽管自身功耗并没超标（例如 $`r = 0.85`$ 与 $`0.92`$），却仍要在降下来的频率上起跑，等滑窗慢慢恢复。

![撞上 TDP 功耗墙后，人为限频倒退 60–150%，减片外访存反降 6% 延迟](assets/34-power-wall-ssd-kv/fig-05.svg)

论文 §3.3.4 用三组递进实验把这条因果链钉死（图 5）[[1]](https://arxiv.org/abs/2612.11484)：

1. **隔离验证溢出存在**：把高功耗投影 GEMM 替换成耗时完全相同、但功率受控的占位算子后，下游一行代码未动的 MSA2 与 MoE 算子耗时自动缩短约 **10%**——证明它们之前是在替上游算子背降频锅。
2. **证伪显式限频与串行化**：如果工程师试图靠 `nvidia-smi -lgc` 人为锁低时钟，或者拆散并行度把算子串行化来避开 TDP 墙，芯片在原本功耗充裕的低负载段也被锁死在低频，端到端延迟反而退化 **60%–150%**。
3. **能耗导向调优（Energy-Centric Tuning）**：真正有效的做法是**压低每次有效计算的片外 HBM 字节搬运**。因为片外 HBM 访存的每 bit 能耗比片上寄存器和共享内存高出数量级，减少冗余 HBM 读写（更好的分块复用、L2 驻留与算子融合）可以直接降低 $`C_{\text{eff}}`$ 进而压低 $`r`$，而不牺牲并行度。论文中，这套方法让多层 prefill 端到端延迟下降约 **6%**，且其中**超过一半的延迟收益来自下游算子的频率恢复**。

### 4.2 ABBA 交替协议精确抵消线性热漂移的证明

功耗墙调优极易被测量误差带偏。在持续 prefill 满载时，机柜液冷与风冷回路、散热底座和芯片结温会经历几分钟的升温爬坡，导致实际频率随时间产生单调漂移。假设连续测 4 个等长窗口 $`t \in \{0, 1, 2, 3\}`$，版本 $`X \in \{A, B\}`$ 的真实延迟为 $`L_X`$，系统存在每窗口 $`\delta`$ 的线性热漂移，则第 $`t`$ 窗口的观测值为 $`\hat{L}(X, t) = L_X + \delta t`$。

- **朴素顺序测试（`A → A → B → B`）**：A 落在槽位 $`\{0, 1\}`$（均槽 0.5），B 落在槽位 $`\{2, 3\}`$（均槽 2.5），测得差值为 $`\bar{L}_A - \bar{L}_B = (L_A - L_B) - 2\delta`$。只要升温漂移 $`2\delta`$ 达到几个百分点，就能完全淹没甚至反转 6% 的真实优化收益。
- **ABBA 交替协议（`A → B → B → A`）**：A 落在槽位 $`\{0, 3\}`$（均槽 1.5），B 落在槽位 $`\{1, 2\}`$（均槽 1.5），两者的线性漂移期望完全相等：

$$
\bar{L}_A - \bar{L}_B = \frac{(L_A + 0\delta) + (L_A + 3\delta)}{2} - \frac{(L_B + 1\delta) + (L_B + 2\delta)}{2} = L_A - L_B
$$

任何强度的线性热漂移 $`\delta`$ 在对称差分中被**精确消零**。这也是 MiniMax-M4 把热稳态下的 ABBA 交替协议定为端到端内核验收红线的数学原因。

运行 `34-power-wall-ssd-kv/sim_power_wall.py`（$`\kappa = 2.5`$，示意参数）复现跨算子频率传导、人为限频退化与 ABBA 漂移抵消：

```bash
cd 34-power-wall-ssd-kv
python3 sim_power_wall.py
```

```text
=== Power-Wall Frequency Spillover Simulation (kappa=2.5) ===
Baseline (high-power GEMM) : 3.207 ms
Energy-centric tuned       : 2.960 ms (saved 7.7%)
  of which downstream freq : 41.3% of total latency gain
Explicit throttling        : 3.700 ms (+15.4% regression)

ABBA drift-cancelled gain  : 0.600 ms (5.90%)
```

在模拟器最后一组 ABBA 样例中（`A1=[10.00, 10.05]`, `B1=[9.50, 9.55]`, `B2=[9.60, 9.65]`, `A2=[10.30, 10.35]`），每轮热漂移让基线从 10.025 ms 爬升到 10.325 ms（+0.300 ms），若只比 `A1` 与 `B2` 会低估收益为 0.400 ms，而 ABBA 对称均值精确还原出 **0.600 ms（5.90%）** 净加速。工程部署时还要补齐三条操作纪律：第一，先跑连续预热窗口直到 `nvidia-smi dmon` 里的芯片功耗、结温与 SM 时钟曲线拉平，再启动第一段 `A1`；第二，每次切换版本 `A` 与 `B` 时保持相同的输入序列长度与批次排布，避免因序列变长引入新的算术强度偏移；第三，把每个算子的平均时钟频率和瞬时功率和耗时一起落盘——如果在相同总耗时下某版算子把下游层的平均 SM 频率抬高了几个百分点，就说明它确实腾出了可兑现的 TDP 裕度。2026 年做满载内核优化必须记住一条新铁律：**功耗墙下，省掉的每一字节片外 HBM 流量不只省 $`W_{\text{mem}}`$，还在给下游算子买回频率裕度；所有改动必须过热稳态 ABBA 复测。**

## 第 5 章 Fast MegaEngine：136 个常驻核与 16 字节 peer-mapped arena

解决完 SSD 带宽、AFD 专家通信和 TDP 功耗三道大墙后，在低延迟小批次解码以及强化学习（RL）长尾采样通道里，隐藏在框架底层的 $`W_{\text{host}}`$ 与集合通信栅栏开销开始主导步长。这一章拆解 MiniMax-M4 §3.3.5 的 **Fast MegaEngine** 如何把 68 层 TP8 解码压到极限[[1]](https://arxiv.org/abs/2612.11484)。

### 5.1 从 952 核 + 68 次 NCCL 同步到 136 常驻核

在常规 PyTorch/推理引擎的 TP8 解码路径中，68 层模型每层通常包含 RMSNorm、QKV 投影、RoPE、稀疏索引、注意力、O 投影、all-reduce、残差、Router、MoE dispatch/GEMM/combine、量化等约十四个独立 CUDA kernel，全步接近 1,000 次 kernel 发射和 68 次层间集合通信同步。即便用 CUDA Graph 把主机发射路径打包，核与核之间的退出与调度气泡以及 NCCL 集合通信自身的启动与同步延迟依然会累积出数毫秒的固定税。

![Fast MegaEngine 把 68 层压成 136 个常驻核，省掉 4.49 ms 发射与同步账](assets/34-power-wall-ssd-kv/fig-06.svg)

Fast MegaEngine 对 TP8 低延迟解码做了三刀彻底重构：

1. **每层仅保留 2 个常驻 megakernel**：把一层内所有计算、归一化、量化与卡间数据交换融合进两个常驻内核，68 层整步解码只需 **136 个核**（Rank0 因额外兼算下一层的前瞻稀疏索引，共 **137 个核**），并借助依赖核提前发射（early dependent kernel launch）消掉核间切换空隙。
2. **用 16 字节带 epoch 的 peer-mapped arena 替换 NCCL**：彻底拿掉 NCCL 集合通信调用、全局 grid barrier 和 host 同步，全部卡间同步收敛到 NVLink 直接映射显存里的一块 16 字节状态记录区。
3. **跨层稀疏索引零暴露**：在其余卡执行第 $`n`$ 层主体计算时，Rank0 并行完成第 $`n + 1`$ 层的稀疏块索引计算，把选块时间藏进前一层。

### 5.2 16 字节 epoch arena 的内存序与可见性分析

为什么一块 16 字节的 peer-mapped 内存记录能安全替代 NCCL all-reduce 栅栏，而不会出现数据竞争或脏读？核心在于把「数据载荷」与「带单调版本号的释放标志」绑进硬件保证的跨设备内存序：

- **写端释放语义（Producer Release）**：发送卡先通过 NVLink peer-mapped 地址把本层小批次激活载荷写入对端 GPU 的接收槽位，随后执行系统级内存栅栏（如 PTX `fence.acq_rel.sys` / `st.release.sys`），再向对端 arena 原子写入一条 **16 字节（128-bit 对齐）** 记录，其中包含单调递增的 `epoch` 版本号与状态元信息。系统级 release 语义保证了「所有先前的载荷写入在 NVLink 域内全局可见」严格先于「16 字节 epoch 记录可见」。
- **读端获取自旋（Consumer Acquire）**：接收卡对应的 CTA/warp 不经 host CPU、不调 NCCL proxy，而是直接对本地 arena 槽位执行系统级 acquire 轮询（`ld.acquire.sys`），一旦读到的版本号匹配当前层期望的 `epoch`，即可安全消费接收槽位里的载荷并立即推进后续融合计算。
- **为什么必须带 `epoch` 而不是二值 flag**：在 68 层连续流水线里，如果只用 0/1 标志位，每层用完还必须额外发一轮确认包把标志清零，否则下一层提前到达的写入会触发经典的 ABA 误判（消费端把上一层的 1 当成这一层已就绪）。带单调递增 `epoch`（例如 `(step_id << 8) | layer_id`）后，同一块环形槽位可以直接覆写新版本号，无需清零握手、无需全局 grid barrier，把两次单向同步压成一次单向写入。

回到 `sim_ssd_kv.py` 的第三段输出（68 层 TP8 示意参数：常规每层 14 核、4 µs 发射开销、12 µs NCCL 同步 vs MegaEngine 每层 2 核、1 µs 提前依赖发射开销）：

```text
=== Fast MegaEngine Launch Ledger (68 layers, TP8) ===
Standard : 952 kernels, W_host+sync = 4.62 ms
Mega     : 136 kernels (Rank0=137), W_host = 0.14 ms, saved = 4.49 ms/step
```

单步省下的约 **4.49 ms** 在大批量离线推理中也许只占几个百分点，但在低延迟交互解码与强化学习长尾生成通道里是决定性的：在 MiniMax-M4 的 **Forge V2.0** RL 长尾通道中，正是 Fast MegaEngine 将策略过期度（policy staleness）的 **P90 压低 37%**、**P99 压低 68%**[[1]](https://arxiv.org/abs/2612.11484)。

## 第 6 章：训练与 RL 侧的硬件协同延伸

虽然本章聚焦推理时间账，MiniMax-M4 在 2.74T 模型的预训练与中训（§3.2）和万亿 RL 底座（§6.4）同样贯彻了「少等、少搬、口径对齐」的硬件协同思路[[1]](https://arxiv.org/abs/2612.11484)：

| 环节 | 硬件痛点 | MiniMax-M4 做法 | 消掉的时间账项 |
|---|---|---|---|
| 384 专家训练通信 | 专家梯度跨机同步阻塞主计算流 | **UltraEP**：异步副本同步 + DMA 梯度归约，将专家通信从关键路径剥离 | 压缩训练 $`W_{\text{comm}}`$ |
| 多模态图文混排 | 不同分辨率图像造成 ViT 长尾气泡，语言模型干等 | **三级 ViT 均衡**：依次执行 DP 预分配、图像 LPT（最长任务优先）调度与动态虚拟 ViT-CP | 消除多模态 $`W_{\text{idle}}`$ |
| 1M 稀疏上下文并行 | 反向传播跨机等待远程稀疏 KV 块 | **MagiSparse CP + KL 反向预取**，按稀疏索引提前拉取跨机 KV | 掩盖跨机 $`W_{\text{comm}}`$ |
| 低精度训推口径 | BF16 训练与 FP4 推理在长链 RL 中产生分布漂移 | 1M 中训阶段起贯通 **1D 块 FP4 QAT**（无 Hadamard 旋转），路由专家 FP4 / 注意力 FP8 / 反向 BF16 | 消除低精度回退与重算 |
| 万亿 RL 角色与教师切换 | P/D 比例动态抖动、28 教师频繁重加载导致分钟级停顿 | **Forge V2.0**：5–10 秒原地 P/D 热切换、**Delta 专家热切换**（增量 1–10%，<10 秒）、约 7 秒 HBM 快速恢复 | 把分钟级集群停顿压到十秒内 |

尤其值得留意第四行的「1D 块 FP4 QAT 无 Hadamard」与第五行的「Delta 专家热切换」：前者避免了线上 FP4 推理再做在线旋转矩阵变换的额外 $`T_{\text{compute}}`$ 与 $`W_{\text{mem}}`$，后者利用强化学习相邻步权重仅增量变动 1–10% 的事实，把全量参数广播变成稀疏增量同步，直接把 RL 集群的 $`W_{\text{idle}}`$ 从分钟级砍到十秒以内。

## 第 7 章：排查核对表、诚实边界、练习与自测

### 7.1 上线前核对与故障排查表

把 SSD 直连 KV、AFD 与功耗墙调优迁到自己集群前，按这张表逐项核对，出了异常按最右列定位：

| 维度 | 上线前必查项 | 合格判据 | 典型异常与排查方向 |
|---|---|---|---|
| **NVMe 页对齐** | `getconf PAGESIZE` 与模型 KV 块字节数 $`s_{\text{blk}} \cdot n_{\text{kv}} \cdot d_k \cdot b`$ | 物理页 4,096 B 且 $`\text{RA} = 1.00\times`$ | 读放大 >1.0× 说明块字节未整除 4 KiB，检查 `block_tokens` 或量化位宽是否变化 |
| **MFlashKV 裸盘隔离** | 确认 `mflashkv_target.ko` 接管独立离线 NVMe，原文件系统已卸载 | 裸盘无挂载点、无 ext4/xfs 残留 | 写操作直接覆盖 LBA 不可逆；严禁在系统盘或共享数据盘试跑 |
| **双层前瞻隐藏** | 实测单波 SSD P99 延迟 $`t_{\text{SSD}}`$ 与 $`2 \cdot t_{\text{layer}}`$ 对比 | $`t_{\text{SSD}} \le 2 \cdot t_{\text{layer}}`$，$`t_{\text{exposed}} \approx 0`$ | 若 P99 出现尖峰暴露等待，检查 NVMe 队列深度、GC 写入放大或 PCIe/RoCE 拥塞 |
| **AFD EP 拐点** | 将目标芯片的 HBM 带宽、FP4 峰值与互联带宽代入 `sim_afd_ep.py` | 选中 $`t_W`$ 与 $`t_{\text{comm}}`$ 交点处的 EP | 照抄 EP16 到更窄互联集群会撞 combine 墙；照抄到高带宽域可能浪费权重并发 |
| **TDP 稳态与 ABBA** | 持续满载热稳态后采集每层时钟与功耗曲线，走 `A→B→B→A` 对比 | 下游算子频率恢复且 ABBA 净差为正 | 严禁用冷启动微基准或 `AA→BB` 顺序验收；若人为锁频导致退化立即撤销 |
| **MegaEngine 内存序** | 核查 peer-mapped 16 B arena 的 release/acquire 作用域与 epoch 位宽 | 跨层长跑零脏读、无 epoch 回绕冲突 | 漏加 `.sys` 作用域在跨 NVLink 场景会出现间歇性静默错算，须用长跑校验与自检 |

### 7.2 诚实清单与来源边界

- **论文实测数字 vs 模拟器示意参数**：本文引用的 17.0 KiB/tok、4 KiB 块对齐、57.1% 反向原子流量、136/137 核、1,589 tps/chip（100 tps/user）、3.98×/1.54×/4.48×/8.00× 内核加速、约 6% 功耗调优收益、60%–150% 限频退化、99.4% 存储成本降幅、RL P90 -37% / P99 -68% 全部核自 `arXiv:2612.11484` 与 `MiniMax-AI/MSA`、`MiniMax-AI/MFlashKV` 官方文档（作者实测口径）；而 `sim_ssd_kv.py`、`sim_afd_ep.py`、`sim_power_wall.py` 中的硬件延迟、带宽与功耗系数（如 `layer_compute=0.18 ms`、`kappa=2.5`、256 token/GPU、`interconnect_bw_gbs=120.0`）是用于复现物理拐点的示意参数，对应特定机型的绝对成绩须以真机实测为准。
- **开源现状边界（截至 2026-12）**：`MiniMax-AI/MFlashKV`（MIT）与 `MiniMax-AI/MSA`（MIT）源码已公开，但 MiniMax-M4 模型权重尚未发布，Fast MegaEngine 与 Forge V2.0 未开源，上游 vLLM/SGLang/llama.cpp 尚无合并的 MiniMax-M4 实现。

### 7.3 动手练习

先在 `34-power-wall-ssd-kv/` 跑通全部单元测试，再做三组参数实验：

```bash
cd 34-power-wall-ssd-kv
python3 test_gpu34.py -v
python3 sim_ssd_kv.py
python3 sim_afd_ep.py
python3 sim_power_wall.py
```

1. **块长与 16-bit 键上限实验**：在 `sim_ssd_kv.py` 中把 `MSA2Config.block_tokens` 分别改为 8、12 和 32，运行并记录 NVMe 读放大 `read_amplification`、1M 上下文块数是否仍满足 `fits 16-bit ID: True` 以及单层读取量如何变化。
2. **自定义集群 AFD EP 拐点求解**：在 `sim_afd_ep.py` 中把 `hbm_bw_gbs`、`fp4_tflops` 和 `interconnect_bw_gbs` 替换为你手上集群的真实规格（例如 8×H100、GB200 NVL72 或国产加速卡），扫一遍 `ep in (4, 8, 16, 32, 64)`，找出该硬件下 `weight_bw` 与 `combine` 的精确交点。
3. **功耗指数 $`\kappa`$ 与频率惯性敏感度**：在 `sim_power_wall.py` 中把 `kappa` 从 2.2 扫到 3.0，并把 `freq_carryover` 从 0.3 调到 0.8，观察相同功率超标比例下，下游算子频率恢复占总延迟收益的比重如何变化；再往 `drift_a1..a2` 加入二次非线性温升项，验证何时需要把 ABBA 升级为多轮交替 `ABBAABBA`。

### 7.4 自测题（带参考答案）

1. **为什么 MSA2 把 16-token 块作为 1M SSD KV 的核心几何参数，而不是 8 token 或 10 token？**
   答：单 token FP8 KV 为 256 B，16 token 恰好是 4,096 B（4 KiB），与 NVMe 物理页精确 1:1 对齐（$`\text{RA} = 1.00\times`$），且 1M 上下文恰为 $`65{,}536 = 2^{16}`$ 块，刚好装入 16-bit 块号与 16-bit 分数拼成 32-bit TopK 键；8 token 会造成 2.00× 读放大并溢出 16-bit 块号，10 token 读放大 1.60× 且同样溢出 16-bit。
2. **MSA2 Q-outer 反向核把 KV 侧原子累加流量降到 57.1%，这个比例怎么算出来的？**
   答：MSA2 把 256 维 Key 的后 192 维不旋转并直接复用为 Value。独立 K/V 布局反向需对 $`d_k + d_v = 256 + 192 = 448`$ 维做原子累加，共享布局在片上合并梯度后只需对统一的 256 维 KV 向量累加，比例为 $`256 / 448 \approx 57.1\%`$，且 Q-outer 布局让 $`\mathrm{d}Q`$ 完全免去原子操作。
3. **在固定单卡入口 token 数下，把 AFD 的 EP 从 8 扩到 16 再扩到 32，为什么权重读取时间减半而计算时间不变，吞吐却先升后降？**
   答：单卡专家数按 $`1/\text{EP}`$ 减半，所以权重读取量与 $`t_W`$ 减半；但每专家分到的 token 数 $`n_e`$ 同比例翻倍，单卡总计算量 $`(E/\text{EP}) \cdot n_e`$ 保持不变，故 $`t_C`$ 不变。EP16 时减半的 $`t_W`$ 远大于新增通信开销；到 EP32 时跨节点 all-to-all combine 跳涨至主导项，吞吐反而回落。
4. **昇腾 950DT 的 FP4 峰值算力只有 GB300 的 0.13×，为什么在 100 tps/user 约束下仍能做到 1,589 tps/chip？**
   答：其 HBM 带宽为 GB300 的 0.50×，因此 FP4 脊点仅为 GB300 的 $`0.13 / 0.50 = 0.26\times`$，在更小批次下就能饱和计算单元；叠加 MSA2 + MFlashKV 解除 0.50× HBM 容量瓶颈、独立索引器降延迟 10% 与算子融合降延迟 8%，把有限算力高效地转化成了有效吞吐。
5. **在持续 prefill 撞上 TDP 功耗墙时，为什么人为限频会倒退 60%–150%，而减少片外 HBM 流量却能让全层加速约 6%？**
   答：动态功耗满足 $`P_{\text{dyn}} \propto f^{\kappa}`$（$`\kappa > 2`$），人为锁低频会把低功耗算子也一并拖慢；减少片外 HBM 流量则直接降低每有效操作的翻转能耗 $`E_{\text{op}}`$，在保住算子并行度的前提下削弱触发降频的功率峰值，并把频率裕度还给紧随其后的 MSA2 和 MoE 算子。
6. **Fast MegaEngine 用 16 字节带 epoch 的 peer-mapped arena 替代 NCCL 时，为什么必须带单调递增的 `epoch` 且写端要用 `.sys` 作用域的 release？**
   答：`.sys` 作用域的 release 保证先前的载荷写入在 NVLink 跨卡域内全局可见后再暴露标志位，防止接收端 acquire 轮询读到旧载荷；单调递增的 `epoch` 允许环形槽位原地覆写而不必等待接收端发清零回执，避免跨层流水线的 ABA 误判与全局栅栏开销。

## 参考文献

[1] MiniMax Team. MiniMax-M4: Scaling Model Intelligence Under Compute Constraints（arXiv:2612.11484, 2026-12） [https://arxiv.org/abs/2612.11484](https://arxiv.org/abs/2612.11484)

[2] MiniMax-AI. MFlashKV: Accelerator-Driven 4 KiB Block NVMe KV cache Storage Engine（GitHub, MIT） [https://github.com/MiniMax-AI/MFlashKV](https://github.com/MiniMax-AI/MFlashKV)

[3] MiniMax-AI. MSA: MiniMax Sparse Attention & MSA2 Kernels for NVIDIA SM100（GitHub, MIT） [https://github.com/MiniMax-AI/MSA](https://github.com/MiniMax-AI/MSA)

[4] MiniMax-AI. MiniMax-M4 Official Repository（GitHub） [https://github.com/MiniMax-AI/MiniMax-M4](https://github.com/MiniMax-AI/MiniMax-M4)

---

[在 Colab 里跑本章 CPU 练习](https://colab.research.google.com/github/zyaochen/zero-to-gpu/blob/main/colab/34-power-wall-ssd-kv.ipynb) · 上一章：[GPU-33｜LLM｜Tensor Core 三代跃迁：Volta→Turing→Ampere→Hopper，为什么每代都要重写 kernel](./33-tensor-core-generations.md) · [目录](./README.md) · 下一章：[GPU-35｜硬件｜编译器 Layout 建模与九步高性能 GEMM：从 Swizzle、Persistent Kernel 到动态扫描](./35-compiler-layouts-persistent-gemm.md)
