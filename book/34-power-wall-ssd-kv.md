# GPU-34｜LLM｜功耗墙、AFD 与 SSD 直连 KV：MiniMax-M4 时代的硬件协同账本

> 🎯 **这篇文档解决什么问题**：前三十三篇把 GPU 优化拆进了五项时间账 T = T_compute + W_mem + W_host + W_comm + W_idle，但大多默认两条前提：芯片在标称频率下跑、热 KV 装得进 HBM。2026 年 12 月发布的 MiniMax-M4（2.74T 总参、66B 激活、1M 上下文，arXiv:2612.11484）及同期开源的 MSA2、MFlashKV 把这两条前提一起掀翻：持续 prefill 还没碰到算力屋顶就先撞上 TDP 功耗墙并把降频尾巴砸给下游算子；百万上下文 KV 被按 4 KiB NVMe SSD 物理页对齐，由 GPU warp 或昇腾 AIV 直接发起裸块读写；384 个路由专家在 Attention-FFN 分离（AFD）下呈现尖锐的 EP16 拐点；68 层解码被压成 136 个常驻 megakernel 并用 16 字节 epoch arena 替换 NCCL。本文把这四笔新账放回全系列时间账里算清，并配可独立运行的 CPU 模拟器验证每一条拐点。

> 💡 **扩展 GPU-02、GPU-22 与 GPU-23**：GPU-02（[GPU-02｜硬件｜性能账本：Roofline、算术强度与三类瓶颈](./02-ledger.md)）建立了带宽与算力双屋顶模型，GPU-22（[GPU-22｜LLM｜MoE 与专家并行](./22-moe-ep.md)）拆解了 EP 通信账，GPU-23（[GPU-23｜LLM｜推理系统：KV cache、PagedAttention 与 PD 分离](./23-inference.md)）讲透了 HBM 内的 KV 管理与 PD 分离。本篇在此之上叠加第三道屋顶（TDP 功耗频率墙）、SSD 直连介质层级（MFlashKV）和跨微批 AFD 专家并行拐点。

**阅读地图与使用方式**：第 1 章把四项机制映射回五项时间账；第 2 章算清 MSA2 的 4 KiB 块对齐、2 层前瞻隐藏窗口与 MFlashKV 的零 CPU I/O 通路；第 3 章推导 AFD FP4 SwiGLU 算术强度与 EP8/EP16/EP32 拐点，并核算国产超节点昇腾 950DT 的硬件配比；第 4 章拆解 TDP 功耗-频率耦合、能耗导向调优与 ABBA 交替基准纪律；第 5 章核算 Fast MegaEngine 把 68 层压到 136 核后的 W_host 与通信收益；第 6 章梳理训练与 RL 侧的硬件延伸；第 7 章给出诚实清单、核对边界与动手练习。

**代码**：配套目录 [`34-power-wall-ssd-kv/`](../34-power-wall-ssd-kv/) 包含 `sim_ssd_kv.py`、`sim_afd_ep.py`、`sim_power_wall.py` 和 `test_gpu34.py`（纯 Python 标准库，CPU 可直接运行），对应在线笔记本入口见 [`colab/34-power-wall-ssd-kv.ipynb`](../colab/34-power-wall-ssd-kv.ipynb)。

<b>🧭 主线位置</b>：GPU-00（[GPU-00｜索引｜从 0 开始 GPU 优化：路线、章节与练习](./README.md)）确立了“把等待一层层消掉”的主线。上一章 GPU-33（[GPU-33｜LLM｜Tensor Core 三代跃迁：Volta→Turing→Ampere→Hopper，为什么每代都要重写 kernel](./33-tensor-core-generations.md)）回答了为什么乘加变快后每代都要重写 kernel；本章往前再走一步——当低精度算子已经把 Tensor Core 推到硬件 TDP 上限、同时 1M 上下文顶穿 HBM 容量时，时间账该怎么重算。

## 导读 · 先给结论

- **时间账必须加入 TDP 频率项与存储页对齐项**。在持续 prefill 负载下，动态功耗满足 P_dyn ∝ f^κ（κ > 2），单次操作能耗满足 E_op ∝ f^(κ-1)；高功耗上游算子触发的降频会经共享频率状态拖慢下游 MSA2 与 MoE 约 10%，而强行限频或串行化反而造成 60%–150% 的端到端退化（第 4 章）[[1]](https://arxiv.org/abs/2612.11484)。
- **能耗导向调优的关键是少搬片外字节，而不是压低算力**。以减少片外 HBM 流量为目标的能耗调优，让多层 prefill 延迟下降约 6%，其中超过一半的加速来自下游算子的频率恢复；为了剔除热漂移，必须采用 ABBA 交替端到端基准协议（第 4 章）[[1]](https://arxiv.org/abs/2612.11484)。
- **把 1M KV 放进 SSD 不拖慢延迟，前提是块大小与 4 KiB NVMe 页 1:1 对齐加双层前瞻**。MSA2 用 128:1 共享 KV 与无旋转 Value（d_k=256, d_v=192），把每 token FP8 KV 压到 17,408 B（17.0 KiB/tok），16-token 块恰好 4,096 B（读放大 1.00×）；MFlashKV 让 GPU warp 或昇腾 AIV 直接驱动 NVMe 队列，零 CPU 参与、无常驻轮询核，每 GB KV 存储成本降约 99.4%（第 2 章）[[1]](https://arxiv.org/abs/2612.11484)[[2]](https://github.com/MiniMax-AI/MFlashKV)。
- **MSA2 在 SM100 上相对 MSA 全线提速，反向原子流量降到 57.1%**。BF16 前向 3.98×、BF16 反向 1.54×、FP8 prefill 4.48×、FP8 decode 8.00×（作者口径），Q-outer 反向内核把 KV 原子累加流量压缩到 256 / (256 + 192) = 57.1%（第 2 章）[[1]](https://arxiv.org/abs/2612.11484)[[3]](https://github.com/MiniMax-AI/MSA)。
- **AFD 解码下 EP16 落在权重带宽与 INT8 combine 墙的交点**。384 路由专家在 EP8 下每卡 48 专家、权重读取量是 EP16 的 2 倍；在 EP32 下每卡 12 专家、还没到 FP4 算力屋顶就先撞 combine 通信墙；配合独立索引器（延迟 -10%、吞吐损失 <2%）与算子融合（延迟 -8%），昇腾 950DT 在 100 tps/user 下达 1,589 tps/chip（第 3 章）[[1]](https://arxiv.org/abs/2612.11484)。
- **Fast MegaEngine 把 68 层解码压到 136 个常驻核，用 16 B epoch arena 去掉 NCCL 与 host 同步**。TP8 下每层仅 2 个常驻核（Rank0 额外算前瞻索引共 137 核），卡间直接写对端映射显存的 16 字节带 epoch 记录，把 W_host 与集合同步账从 4.62 ms 压至 0.14 ms（`sim_ssd_kv.py` 示意，第 5 章）[[1]](https://arxiv.org/abs/2612.11484)。

## 第 1 章 · 五项时间账的 2026 升级：当算力不再是第一道墙

在 GPU-02 里，我们习惯用一条静态 Roofline 判生死：算术强度低于拐点就是 `W_mem`（显存带宽受限），高于拐点就是 `T_compute`（算力受限）。到了 2026 年末的万亿多模态与 1M 上下文推理，静态 Roofline 漏掉了两项正在吃掉大头时间的硬件现实：

1. **HBM 装不下热 KV，存储层级向下延伸到 NVMe SSD**：当每条长程 Agent 会话动辄 128K–1M token，把 KV 留在 HBM 会锁死并发上限；但一旦把 KV 挪到 SSD，如果块大小和 4 KiB 物理页对不上，或者走操作系统内核线程调度，新增的 `W_mem` 和 `W_host` 会瞬间把解码延迟拉崩。
2. **低精度把芯片推到 TDP 墙，有效频率变成跨算子耦合变量**：当 FP8/FP4 融合内核把 Tensor Core 与 HBM 同时拉满，电源管理模块（DVFS）会为了守住热设计功耗（TDP）拉低频率。这时 `T_compute` 里的峰值算力不再是常数，上游一个耗电算子会把整条流水线的有效频率一起拉下来。

![MiniMax-M4 时代的五项时间账：TDP 功耗墙与 4 KiB SSD 对齐进主线](assets/34-power-wall-ssd-kv/fig-01.svg)

图 1 把 MiniMax-M4 技术报告 §3 中披露的四项核心硬件协同机制，逐一锚定回本系列的五项时间账：TDP 能耗调优改写 `T_compute`，MSA2 + MFlashKV 重构 `W_mem`，AFD EP16 与 peer-mapped arena 治理 `W_comm`，Fast MegaEngine 与双层前瞻分别压掉 `W_host` 与 `W_idle`。

> 🧭 **回到主线**：先看最直观的一堵墙——1M 上下文把 HBM 撑爆后，MSA2 与 MFlashKV 怎么把 4 KiB SSD 裸块藏进前两层的计算时间里。

## 第 2 章 · MSA2 与 MFlashKV：4 KiB 页对齐、双层前瞻与零 CPU 驱动

把 KV cache 卸载到 SSD 并不是新鲜想法，但过去大多数系统都逃不开两个损耗：一是块大小与 4 KiB NVMe 物理页失配带来的随机读放大（read amplification），二是经过 host CPU、Linux 页缓存与中断的尾延迟抖动。MiniMax-M4 把这件事拆成了模型层（MSA2）与驱动层（MFlashKV）的咬合设计[[1]](https://arxiv.org/abs/2612.11484)[[2]](https://github.com/MiniMax-AI/MFlashKV)[[3]](https://github.com/MiniMax-AI/MSA)。

### 2.1 128:1 共享 KV 与 4 KiB 零读放大算账

MSA2 在 68 层模型中为每层配置 128 个查询头、共享 **1 个 KV 头**，单 token 缓存 256 维向量：前 64 维做 RoPE 旋转位置编码，后 192 维不旋转并**直接作为 Value**（避开 VO-RoPE 方案在 BF16/FP8 下逆旋转还原的舍入误差）。按 FP8（1 字节/元素）核算：

- 单 token 全模型 KV 大小：`68 × 256 × 1 B = 17,408 B = 17.0 KiB/tok`（为前代 MSA 的 1/4）；
- 单层 16-token 块大小：`16 × 256 × 1 B = 4,096 B = 4 KiB`，与 NVMe SSD 最小物理页精确 **1:1 对齐**，读放大系数 = **1.00×**；
- 1M（1,048,576）上下文恰为 `65,536` 个块，块号刚好装进 **16-bit 无符号整数**，与保序 16-bit 块分数拼成 32-bit TopK 键；
- 每次稀疏选择固定取 `k = 128` 块（2,048 token），单层读取 `512 KiB`、全模型 68 层读取 `34.0 MiB/step`；
- 训练反向采用 **Q-outer 反向核**，KV 侧原子累加流量压缩到 `d_k / (d_k + d_v) = 256 / 448 = 57.1%`。

![MSA2 内核较 MSA 全线提速，FP8 解码吞吐达到 8.00 倍](assets/34-power-wall-ssd-kv/fig-03.svg)

图 3 总结了论文 §3.1.2 与 `MiniMax-AI/MSA` 仓库公布的 SM100 内核吞吐（作者口径，MSA 基线 = 1.00×）：BF16 反向 **1.54×**、BF16 前向 **3.98×**、FP8 prefill **4.48×**、FP8 decode **8.00×**，配合投机在线 softmax（Speculative Online softmax）另带来约 **10%** 加速。

### 2.2 双层前瞻 + MFlashKV 两阶段流式 API

即使块大小严丝合缝，一次 NVMe SSD 随机读仍要百微秒量级。MSA2 用 **2 层前瞻（m = 2）** 把第 `n` 层的索引打分提前到第 `n-2` 层（读取 `RMSNorm_n(x'_{n-2})`），同时 MFlashKV 提供 `mflashkv_target.ko` 独占接管 NVMe 控制器并把 I/O 队列对与门铃直接暴露给加速器：

- **CUDA 后端（SM90+）**：GPU warp 直接写本地 NVMe SQ 并敲门铃（或经 DOCA GPUNetIO + RoCEv2 访问远端 SSD），`finish` 阶段用 **Hopper TMA** 把中转页装进共享内存，由 16 个 warp 分散写入目标 HBM 缓冲区；
- **昇腾 950 AIV 后端**：矢量核直接经 **UDMA** 访问本地 CPU URMA 导出的内存段；
- **两阶段流式 API**：`submit_batches` 在原生计算流上发射第一波 SSD 请求并立即返回（无常驻轮询核、零逐 I/O CPU 介入，可完整录进 CUDA Graph）；`finish_batches` 在第 `n` 层注意力开始前排空剩余波次。

![MSA2 双层前瞻腾出 0.36 ms 隐藏窗口，把 0.30 ms 的 SSD 波次完全盖住](assets/34-power-wall-ssd-kv/fig-02.svg)

运行配套模拟器 `34-power-wall-ssd-kv/sim_ssd_kv.py`，可以看到完整的几何账本、未对齐块的读放大对比以及前瞻隐藏窗口边界：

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

只要单次 SSD 波次延迟（例如图 2 中第 `n-2` 层用 0.06 ms 完成索引选块后发起的 0.30 ms 读取，跨 `0` 到 `0.54 ms` 三层时间轴）落在 2 层计算时间窗口（示意 0.36 ms）以内，暴露出来的 `W_idle` 为 0.00 ms。论文报告 MFlashKV 在维持与全 HBM 同等单请求 TPOT 的前提下，靠更高并发拉升集群吞吐，每 GB KV 存储成本较全 HBM 降低约 **99.4%**。

> 🧭 **回到主线**：把 KV 卸出 HBM 换来了更高的解码并发，但并发一上来，384 个路由专家的权重读取与跨卡 combine 通信立刻成为新瓶颈——下一章用 AFD 屋顶线算出为什么 EP16 是唯一甜点。

## 第 3 章 · AFD 屋顶线与 EP16 拐点：异构超节点怎么算 MoE 账

在 384 路由专家、Top-4 激活的 MoE 解码中，如果 Attention 和 FFN 绑在同一批卡上，Attention 受 KV 显存和长上下文并发限制，很难给每个专家凑够足够的激活 token 数 `n_e`，结果 FP4 Tensor Core 长期饿死在权重带宽墙下。MiniMax-M4 §3.3.3 采用 **AFD（Attention-FFN Disaggregation）** 把两者解耦到独立节点组，并对 FP4 SwiGLU 专家写出显式算术强度：

```text
I_FFN(n_e) = (6 * h * f * n_e) / (3 * beta_4 * h * f + c * n_e)
```

其中 `h = 7168, f = 5120`，`beta_4` 为 FP4 含块缩放元数据的每参数字节数（约 0.5625 B），`c` 为每 token 激活读写字节。AFD 下的有效每专家批次满足 `n_e^AFD ≈ b * R_A / (12 * g)`。再叠加跨微批共享专家融合与 **INT8 combine** 通信压缩，EP 并行度并非越大越好。

![AFD 解码下 EP16 吞吐最高，EP8 受权重带宽拖累而 EP32 撞 Combine 墙](assets/34-power-wall-ssd-kv/fig-04.svg)

运行 `34-power-wall-ssd-kv/sim_afd_ep.py`（固定单卡 256 token 入口负载、384 专家、INT8 combine 示意参数）输出如下：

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

这组数字直观复现了论文 §3.3.3 的倒 U 型结论：

- **EP8**：每卡背负 48 个专家，每步权重读量达到 **2.97 GB**（精确是 EP16 的 2 倍），`t_W = 0.929 ms`，吞吐被压在 **252k tps/GPU**（示意口径）；
- **EP16（最优点）**：每卡 24 专家，权重读取砍半至 **1.49 GB**，INT8 combine 仅 **0.121 ms**，单步压缩至 **0.586 ms**、吞吐跃升至 **437k tps/GPU**（示意口径）；
- **EP32**：每卡权重虽再减半，但跨节点 all-to-all combine 飙升至 **0.467 ms**，还没摸到计算屋顶就先撞上通信墙，单步反增至 **0.699 ms**、吞吐回落到 **366k tps/GPU**（示意口径）。

把这套协同搬到国产超节点上效果同样显著：报告 §3.3.1 披露，昇腾 950DT 单芯片的 HBM 容量与带宽是 GB300 的 **0.50×**、FP4 峰值算力是 **0.13×**，但凭借 MSA2 + MFlashKV、独立索引器设备（延迟 **-10%**、吞吐损失 **<2%**）以及 QK/O GEMM 与 RMSNorm/RoPE/FP8/reduce-scatter 融合（延迟 **-8%**），在 **100 tps/user** 延迟约束下跑出 **1,589 tps/chip**（作者自报服务配置口径）。

> 🧭 **回到主线**：解码侧靠 AFD EP16 卡住了权重与通信的交点；但一转到持续 prefill 满载场景，算子还没摸到算力屋顶就先触发芯片降频——下一章拆解 GPU 优化里长期被忽略的第三道屋顶：TDP 功耗墙。

## 第 4 章 · 功耗墙编程：跨算子频率溢出、能耗调优与 ABBA 纪律

在 GPU-06 与 GPU-33 里，我们关注的是单算子微基准能不能跑到峰值 TFLOPS 的八到九成。MiniMax-M4 报告 §3.3.4 给所有内核工程师泼了一盆冷水：**在持续 prefill 稳态下，单算子微基准跑得最猛的实现，放进多层端到端流水线里可能反而是慢的**[[1]](https://arxiv.org/abs/2612.11484)。

### 4.1 物理机制：P_dyn ∝ f^κ (κ > 2) 与跨算子降频尾巴

CMOS 电路的动态功耗随电压平方与频率线性增长，而维持高频又要求抬高电压，因此在满载频率区间内，动态功耗与单次操作能耗随频率 `f` 呈超线性耦合：

```text
P_dyn ∝ f^κ  (κ > 2),      E_op = P_dyn / f ∝ f^(κ - 1)
```

当一层中的 QKV 或 O 投影 GEMM 为了追极限吞吐制造了高片外 HBM 流量与高翻转率、瞬时功耗冲破 TDP 上限时，硬件电源控制器会通过 DVFS 压低核心频率。麻烦在于频率和热/功率滑窗状态是跨算子共享的：**投影 GEMM 退出后，降频状态还挂在芯片上，直接把紧接在后的 MSA2 注意力和 MoE 算子一起拖慢**。

![撞上 TDP 功耗墙后，人为限频倒退 60–150%，减片外访存反降 6% 延迟](assets/34-power-wall-ssd-kv/fig-05.svg)

论文做了三组递进实证（图 5）：

1. **证明溢出存在**：把高功耗投影算子换成同等耗时但功耗受限的占位符后，下游未改动的 MSA2 与 MoE 算子性能自动抬升约 **10%**；
2. **证伪人为限频**：如果试图靠显式锁低频率或把高功耗算子串行化来避开 TDP 墙，端到端性能直接退化 **60%–150%**；
3. **能耗导向调优生效**：改以最小化片外 HBM 流量与不必要的数据搬运为核心目标重写高功耗算子（压低单位有效计算的能耗 `E_op`），多层 prefill 端到端延迟降低约 **6%**，且其中**超过一半的延迟收益来自下游算子的频率恢复**。

### 4.2 模拟器复现与 ABBA 交替基准纪律

由于功耗墙效应依赖芯片进入热/频稳态，按传统「先测 100 轮 A，再测 100 轮 B」的顺序跑微基准，温度爬坡会让后跑的 B 系统性吃亏（或占便宜）。报告强制规定端到端对比采用 **ABBA 交替协议**：在热稳态下按 `A → B → B → A` 交错采样，线性热漂移在 `(mean(A1, A2) - mean(B1, B2))` 中精确抵消。

运行 `34-power-wall-ssd-kv/sim_power_wall.py`（`κ = 2.5`，示意参数）复现了频率传导、人为限频退化与 ABBA 漂移抵消：

```text
=== Power-Wall Frequency Spillover Simulation (kappa=2.5) ===
Baseline (high-power GEMM) : 3.207 ms
Energy-centric tuned       : 2.960 ms (saved 7.7%)
  of which downstream freq : 41.3% of total latency gain
Explicit throttling        : 3.700 ms (+15.4% regression)

ABBA drift-cancelled gain  : 0.600 ms (5.90%)
```

这个小实验揭示了 2026 年做 GPU 调优的一条新铁律：**功耗墙下，单算子 profile 必须配全层稳态 ABBA 端到端复测，省掉的每一字节片外流量不只省 `W_mem`，还在给下游算子买回频率裕度**。

> 🧭 **回到主线**：解决完带宽、通信和功耗三道大墙后，在低延迟小批次解码和 RL 长尾通道里，常规框架每层十几个小核与 NCCL 同步留下的 `W_host` 与栅栏开销浮出水面——下一章看 Fast MegaEngine 怎么把它一刀切干。

## 第 5 章 · Fast MegaEngine：136 个常驻核与 16 字节 peer-mapped arena

在 GPU-15（运行时）与 GPU-18（NCCL）中，我们算过常规解码路径的隐性税：68 层模型每层若拆出十几个独立 CUDA kernel 加上一次 all-reduce 集合通信，全步接近 1,000 次 kernel 发射和 68 次同步栅栏，即便用 CUDA Graph 也仍受限于多核切换与 NCCL 同步延迟。

![Fast MegaEngine 把 68 层压成 136 个常驻核，省掉 4.49 ms 发射与同步账](assets/34-power-wall-ssd-kv/fig-06.svg)

MiniMax-M4 报告 §3.3.5 为 TP8 低延迟解码打造了 **Fast MegaEngine**，把 `W_host` 与同步 `W_comm` 压到极限：

1. **每层仅 2 个常驻 megakernel**：68 层整步解码只需 **136 个核**（Rank0 因兼算前瞻索引共 **137 个核**），配合依赖核提前发射（early dependent kernel launch）消掉核间启动间隙；
2. **16 字节带 epoch 标签的 peer-mapped arena**：彻底去掉 NCCL、全局 grid barrier 和 host 同步，发送卡直接向对端映射显存写入 16 字节带 epoch 版本号的状态记录，接收卡自旋轮询命中即推进下一步；
3. **跨层索引零暴露**：Rank0 在其余卡计算第 `n` 层主体时并行完成第 `n+1` 层稀疏索引。

`sim_ssd_kv.py` 中对 68 层 TP8 发射与同步账本的示意核算显示：常规 952 核加每层集合同步的 `W_host + sync` 约 **4.62 ms**，Fast MegaEngine 压至 **0.14 ms**，每步节省约 **4.49 ms**。在 Forge V2.0 的 RL 长尾通道中，正是这套低延迟引擎将策略过期度 P90 压低 **37%**、P99 压低 **68%**[[1]](https://arxiv.org/abs/2612.11484)。

> 🧭 **回到主线**：推理侧的四项协同已经闭环；最后再扫一眼 MiniMax-M4 在训练与 RL 侧同样落到硬件层的几项配套优化，方便做训练基础设施的读者对齐全景。

## 第 6 章 · 训练与 RL 侧的硬件协同延伸

虽然本章聚焦推理时间账，MiniMax-M4 在训练（§3.2）和万亿 RL 底座（§6.4）同样贯彻了“少等、少搬、口径对齐”原则[[1]](https://arxiv.org/abs/2612.11484)：

| 环节 | 硬件痛点 | MiniMax-M4 做法 | 消掉的时间账项 |
|---|---|---|---|
| 384 专家训练通信 | 专家梯度跨机同步阻塞 | **UltraEP**：异步副本同步 + DMA 梯度归约 | 压缩训练 `W_comm` |
| 多模态图文混排 | 不同分辨率图像造成 ViT 长尾气泡 | **三级 ViT 均衡**：DP 预分配 → 图像 LPT → 动态虚拟 ViT-CP | 消除多模态 `W_idle` |
| 1M 稀疏上下文并行 | 反向传播等远程 KV 块 | **MagiSparse CP + KL 反向预取** | 掩盖跨机 `W_comm` |
| 低精度训推口径 | BF16 训练与 FP4 推理在 RL 漂移 | 1M 中训起贯通 **1D 块 FP4 QAT**（无 Hadamard），路由专家 FP4 / 注意力 FP8 / 反向 BF16 | 消除低精度回退与重算 |
| 万亿 RL 角色与教师切换 | P/D 比例抖动、28 教师频繁重加载 | **Forge V2.0**：5–10 秒原地 P/D 热切换、**Delta 专家热切换**（增量 1–10%，<10 秒）、约 7 秒 HBM 快速恢复 | 把分钟级集群停顿压到十秒内 |

> 🧭 **回到主线**：从 SSD 裸块、AFD 拐点、TDP 功耗墙到常驻 megakernel 与秒级 RL 切换，四笔硬件协同账都已落地——最后一章把验证边界、未发布项与可动手复现的练习摆在桌面上。

## 第 7 章 · 诚实清单、核对边界与练习

### 7.1 诚实清单与核对边界

- **论文实测数字 vs 模拟器示意参数**：本文引用的 17.0 KiB/tok、4 KiB 块对齐、57.1% 反向原子流量、136/137 核、1,589 tps/chip、3.98×/1.54×/4.48×/8.00× 内核加速、约 6% 功耗调优收益、60%–150% 限频退化、99.4% 存储成本降幅全部核自 `arXiv:2612.11484` 与 `MiniMax-AI/MSA`、`MiniMax-AI/MFlashKV` 官方文档（作者实测口径）；而 `sim_ssd_kv.py`、`sim_afd_ep.py`、`sim_power_wall.py` 中的硬件延迟/带宽/功耗系数（如 `layer_compute=0.18 ms`、`κ=2.5`、`256 token/GPU`）是用于演示物理拐点的示意参数，不代表特定机型的绝对微基准成绩。
- **开源现状边界（截至 2026-12-12）**：`MiniMax-AI/MFlashKV`（MIT）与 `MiniMax-AI/MSA`（MIT）源码已公开，但 MiniMax-M4 模型权重尚未发布，Fast MegaEngine 与 Forge V2.0 未开源，上游 vLLM/SGLang/llama.cpp 尚无合并的 MiniMax-M4 实现。
- **迁移前必核三件事**：① 若要复用 MFlashKV 接管 NVMe，必须在独立离线盘上验证 `getconf PAGESIZE` 为 4096 且卸载原文件系统（写操作直接覆盖 LBA 裸块不可逆）；② 若要做能耗导向调优，必须先用热稳态 ABBA 交替脚本复现漂移基线，禁止只看冷启动微基准；③ 若要部署 AFD，先按目标芯片的 HBM 带宽、FP4 算力与互联带宽代入 `sim_afd_ep.py` 重算 EP 拐点，切勿照抄 EP16。

### 7.2 动手练习

1. 在 `34-power-wall-ssd-kv/sim_ssd_kv.py` 中把 `block_tokens` 改为 `8` 或 `32`，观察 1M 上下文块数是否突破 16-bit 索引上限、每层读取字节和 NVMe 读放大如何变化。
2. 在 `sim_afd_ep.py` 中把 `hbm_bw_gbs` 和 `fp4_tflops` 替换成你手上集群的真实规格（例如 H20、B200 或国产加速卡），找出该硬件下的最优 EP 拐点。
3. 在 `sim_power_wall.py` 中将 `kappa` 从 `2.2` 调到 `3.0`，观察相同功率超标比例下，下游算子频率恢复占总延迟收益的比重如何变化。

> 🔑 **全文小结**：GPU-34 把全系列的时间账推到了 2026 年末的新前沿：算力密度高到撞上 TDP 墙后，优化的目标从「单算子峰值 TFLOPS」升级为「全层稳态能耗与频率裕度」；上下文长到顶穿 HBM 后，注意力块长必须与 4 KiB SSD 物理页和双层前瞻协同设计；专家多到 384 个后，AFD 下的 EP 并行度由权重读取与 INT8 combine 的交点精确锁定。

## 修订记录

| 日期 | 版本 | 变更说明 |
|---|---|---|
| 2026-12-12 | v1.0 | 初版成稿：基于 arXiv:2612.11484 与 MSA/MFlashKV 源码新增 GPU-34，配套 3 个 CPU 模拟器、单元测试、在线 notebook 与 6 张架构/数据图。 |

## 参考文献

[1] MiniMax Team. MiniMax-M4: Scaling Model Intelligence Under Compute Constraints（arXiv:2612.11484, 2026-12） [https://arxiv.org/abs/2612.11484](https://arxiv.org/abs/2612.11484)

[2] MiniMax-AI. MFlashKV: Accelerator-Driven 4 KiB Block NVMe KV cache Storage Engine（GitHub, MIT） [https://github.com/MiniMax-AI/MFlashKV](https://github.com/MiniMax-AI/MFlashKV)

[3] MiniMax-AI. MSA: MiniMax Sparse Attention & MSA2 Kernels for NVIDIA SM100（GitHub, MIT） [https://github.com/MiniMax-AI/MSA](https://github.com/MiniMax-AI/MSA)

[4] MiniMax-AI. MiniMax-M4 Official Repository（GitHub） [https://github.com/MiniMax-AI/MiniMax-M4](https://github.com/MiniMax-AI/MiniMax-M4)

---

上一章：[GPU-33｜LLM｜Tensor Core 三代跃迁：Volta→Turing→Ampere→Hopper，为什么每代都要重写 kernel](./33-tensor-core-generations.md) · [目录](./README.md)
