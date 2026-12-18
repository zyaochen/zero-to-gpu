# GPU-24｜LLM｜综合：从选卡到上线

> **这篇文档解决什么问题**：真正要立项落地一个大模型训练或推理项目时，技术评审会连续抛出一串无法回避的硬数字——到底要买多少张卡？训练要跑几天？推理要配多少 Prefill 与 Decode 实例？总预算和每百万 token 成本是多少？上线前怎么逐级验收？本篇把前二十三篇建立的方法论串成端到端闭环：用一个 70B 稠密训练案例和一个 Llama 3 70B 在线推理案例全流程算清每本账，用 Llama 3.1 405B 与 DeepSeek-V3 的公开账本做双口径校准，并给出从单机烧机到全集群 Goodput 压测的验收路线图。

**使用方式**：第 1 章确立立项必须回答的三本账；第 2 至 6 章走完训练全链路（显存门槛、工期与 MFU、双口径校准、并行切分起点、故障与 Daly 检查点进工期）；第 7 章走完推理实例数倒推；第 8 章核清训练卡时成本与推理单位成本；第 9 章给出逐级验收与回归时间账的排障路由；第 10 章汇总核对清单、配套代码实验与自测题。

**代码**：配套综合规划工具位于 [../24-capstone/](../24-capstone/)，基于 `common/specs.py`、Daly (2006) 检查点模型、五项无失真时间账与 Roofline 推理方程，包含 `sim_plan_train.py`、`sim_plan_infer.py`、`sim_calibrate.py` 与 `test_capstone.py`（6 组单元测试），仅需 Python 3.9+ 标准库即可直接运行。

**主线位置**：[GPU-00｜索引｜从 0 开始 GPU 优化：路线、章节与练习](./README.md) 建立了全系列统一的时间账 $`T = T_{\text{compute}} + W_{\text{mem}} + W_{\text{host}} + W_{\text{comm}} + W_{\text{idle}}`$。从硬件到推理系统，前二十三篇分别拆解了账本上的每一项。本篇是第一阶段主线的总收口：把全部单点知识组装成**选卡 → 算账 → 校准 → 切分 → 验收**的实战工作流。自下一篇 [GPU-25｜LLM｜投机解码：αK 与 MTP / EAGLE 谱系](./25-speculative.md) 起，系列进入前沿专题深挖。

## 导读 · 先给结论

- **选卡第一步永远先过显存硬门槛**：训练混合精度 Adam 模型状态占每参数 16 字节，70B 光状态就要 **1,120 GB**（至少 14 张 80 GB 卡）；推理 BF16 权重占 141.2 GB，更要给并发 KV cache 留足 HBM 空间（第 2 章）。[[1]](https://arxiv.org/pdf/1910.02054)[[2]](https://www.nvidia.com/en-us/data-center/h100/)
- **训练工期由 $`6NT`$、稠密峰值、MFU 与 ETTR 共同决定**：公开万卡 MFU 落在 38%–55.2%；70B / 1T token / 512 × H100 在 43% MFU + Daly 异步检查点下约 **22.64 天**（ETTR 98.6%），按 90% 有效率下限保守排期约 24.81–28.07 天（第 3 章）。[[3]](https://arxiv.org/pdf/2407.21783)[[4]](https://arxiv.org/pdf/2402.15627)
- **拿公开数据校准 MFU，必须先对齐时间分母与精度口径**：Llama 3.1 405B 模型卡总卡时反推全局 BF16 MFU 为 **34.5%**（稳态表 4 为 38%–43%）；DeepSeek-V3 原生 FP8 训练按 FP8 峰值算 **17.3%**，按 BF16 峰值折算才显 34.6%（第 4 章）。[[5]](https://huggingface.co/meta-llama/Llama-3.1-405B)[[6]](https://arxiv.org/pdf/2412.19437)
- **并行切分严守由内到外的带宽顺序**：TP 绝不出机，PP 按显存定，余卡给 DP——Llama 3 405B 三个阶段全锁死 TP=8、PP=16，扩规模只加 DP（第 5 章）。[[3]](https://arxiv.org/pdf/2407.21783)
- **故障与检查点必须进工期**：Llama 3 在 54 天内遭遇 419 次意外中断（每 3.09 小时一次），靠异步落盘与自动恢复依然保住 90%+ 有效训练时间（第 6 章）。[[3]](https://arxiv.org/pdf/2407.21783)
- **推理按 Prefill 与 Decode 双容量取大定实例数，成本受上下文长度支配**：70B 的 8 卡实例在 16K 上下文每百万 token 约 1.157 美元，在 2K 下仅约 0.377 美元，相差超 3 倍（第 7、8 章）。[[6]](https://arxiv.org/pdf/2412.19437)
- **上线前按单机 → 多机通信 → 小规模 → 全规模逐级验收**：发现实测与估算偏离时，按五项时间账精准回查对应章节，并把实测值写回方案重算（第 9 章）。[[7]](https://arxiv.org/pdf/2401.09670)

![从选卡到上线：先过显存，再算工期和实例数，最后逐级验收](assets/24-capstone/fig-01.svg)

**与系列其他文档的分工**：[GPU-02｜硬件｜性能账本：Roofline、算术强度与三类瓶颈](./02-ledger.md) 确立 Roofline；[GPU-16｜单机｜单机验收与调优](./16-node-burnin.md) 与 [GPU-18｜集群｜NCCL：算法、协议与挂死排查](./18-nccl.md) 覆盖硬件与通信验收；[GPU-20｜集群｜可靠性与可观测：故障、静默错误与 checkpoint](./20-reliability.md) 讲 Daly 检查点与 ETTR；[GPU-21｜LLM｜训练并行：TP、PP、DP、ZeRO 与 FP8](./21-train-parallel.md) 与 [GPU-23｜LLM｜推理系统：KV cache、PagedAttention 与 PD 分离](./23-inference.md) 分别展开训练与推理细节。本篇只做串联、算账与闭环落地。

## 第 1 章 · 一个方案先回答三个问题：装得下吗、算多久、在等什么

前二十三篇把 GPU 系统的每一块拼图都拆透了：微架构与算子管 $`T_{\text{compute}}`$ 与 $`W_{\text{mem}}`$，驱动、PCIe 与运行时管 $`W_{\text{host}}`$，NVLink、RDMA 与 NCCL 管 $`W_{\text{comm}}`$，调度与可靠性管 $`W_{\text{idle}}`$。但在立项评审会上，业务方不会问你 warp 怎么发 `mma` 指令，他们只问三个最实在的问题。直接拿产品页峰值 TFLOPS 除以 FLOPs 报工期，上线几乎百分百延期；把这三个问题拆成三本硬账，方案才站得住脚：

1. **装得下吗？（显存账）**：训练算模型状态加激活，推理算权重加目标并发的 KV cache。装不下，就先决定了最少卡数与最低并行切分度（第 2 章）。
2. **算多久 / 要几台？（吞吐账）**：训练按 $`6NT`$ 除以卡数、稠密峰值、实测 MFU 与 ETTR 定工期（第 3、6 章），并用公开模型数据校准口径（第 4 章）；推理按 Prefill 算力与 Decode 带宽两个容量分别折算实例数（第 7 章）。
3. **在等什么？（时间账）**：实测跑出来离天花板有差距，把差值精准拆进 $`T_{\text{compute}} + W_{\text{mem}} + W_{\text{host}} + W_{\text{comm}} + W_{\text{idle}}`$，缺哪项就翻回哪一篇下药，改完再把新实测写回方案重算（第 9 章）。

全篇围绕两条主线案例推进：**训练案例**为 70B 稠密模型、1T token、512 × H100 SXM；**推理案例**为 Llama 3 70B（70.6B）跑在 8 × H100 SXM（TP=8）上；**公开校准基准**取稠密代表 Llama 3.1 405B[[3]](https://arxiv.org/pdf/2407.21783)[[5]](https://huggingface.co/meta-llama/Llama-3.1-405B) 与稀疏 MoE 代表 DeepSeek-V3[[6]](https://arxiv.org/pdf/2412.19437)。

![一个方案先回答三个问题：装得下吗、算多久、在等什么](assets/24-capstone/fig-02.svg)

## 第 2 章 · 选卡先过显存：训练按每参数 16 字节，推理按权重加 KV

算力慢一点还能靠拉长工期硬扛，显存装不下连第一步都起不来。选卡永远先过显存账，再看带宽和算力。

- **训练显存账（16 字节/参数 + 激活）**：按 ZeRO 论文的混合精度 Adam 口径，16 位参数 2 B + 16 位梯度 2 B + FP32 优化器状态（主参数副本、动量、方差）12 B = **每参数 16 字节**[[1]](https://arxiv.org/pdf/1910.02054)。70B 稠密模型光模型状态就是 $`70 \times 16 = \mathbf{1,120\text{ GB}}`$，这还只是静态底账——一旦跑起前向传播，长序列和大微批产生的激活显存动辄再吃掉数百 GB，再加上 PyTorch 缓存分配器的碎片缓冲与 NCCL 通信缓冲区（单卡常需预留 8–12 GB 安全垫），单张 80 GB H100 SXM[[2]](https://www.nvidia.com/en-us/data-center/h100/) 实际能交给模型状态与激活的可用空间只有约 68–70 GB。因此仅装静态状态至少就要 **14–16 张卡**，必须走多维切分与选择性重计算（详见 GPU-21）。
- **推理显存账（2 字节权重 + 并发 KV）**：切忌按"权重放得下就行"来定推理卡数。Llama 3 70B 的 BF16 权重占 `141.2 GB`，看似 2 张 80 GB 卡就能塞下，但扣完激活与推理引擎 CUDA Graph 缓冲后几乎不剩 KV 空间，并发跌到个位数、每步读权重无法分摊、每卡吞吐极低。切到 **8 × H100（TP=8）** 时，单卡权重降至 `17.65 GB`，余出 **59.70 GB** 给 KV，16K 上下文可稳稳撑起 **88** 个并发（详见 GPU-23 第 3 章）。如果是服务 FP8 量化权重，单卡权重可再腰斩至约 `8.8 GB`，不仅能把可用 KV 池再撑大近 9 GB，还顺手让 TPOT 里的权重读取时间减半。

过完显存门槛再看第二维约束，不同负载紧盯的硬件指标截然不同：训练与 Prefill 盯**稠密 TFLOPS**（H100 SXM 产品页的 BF16 1,979 TFLOPS 带星号为 2:4 稀疏口径，稠密必须减半按 **989 TFLOPS** 算[[2]](https://www.nvidia.com/en-us/data-center/h100/)）；Decode 盯 **HBM 带宽与容量**（3.35 TB/s）；多卡并行与 MoE 盯 **NVLink（900 GB/s 双向）与 RDMA 网卡**。如果业务以小模型长上下文 Decode 为主，HBM 容量和带宽往往比纸面 TFLOPS 更值钱；盲目按峰值算力比价买单卡显存缩水或 NVLink 阉割的 PCIe 卡，最后全在多卡通信和 KV 换出上还债。

![70B：训练光模型状态就要 1120 GB，推理权重 141.2 GB 还要加 KV](assets/24-capstone/fig-03.svg)

## 第 3 章 · 工期 = $`6NT \div (\text{卡数} \times \text{稠密峰值} \times \text{MFU})`$

装得下之后，立刻算训练工期。对稠密 Transformer，单 token 前向（$`2N`$）加反向（$`4N`$）的近似浮点运算量为 $`6N`$，训完 $`T`$ 个 token 的总算力需求为 $`6NT`$（验证：Llama 3 405B 训 15.6T token，$`6 \times 405\text{B} \times 15.6\text{T} \approx 3.79 \times 10^{25}\text{ FLOPs}`$，与论文披露的 $`3.8 \times 10^{25}\text{ FLOPs}`$ 严丝合缝[[3]](https://arxiv.org/pdf/2407.21783)；超长上下文时另补注意力二次方项）。计入有效训练时间比（ETTR）后，端到端墙钟工期为：

$$T_{\text{wall}} = \frac{6 N T}{N_{\text{gpu}} \times P_{\text{dense}} \times \text{MFU} \times \text{ETTR}}$$

整条公式里只有 **MFU** 与 **ETTR** 存在工程不确定性。公开顶尖万卡集群的 BF16 MFU 标尺在 **38%–55.2%** 之间（Llama 3 405B 稳态 38%–43%[[3]](https://arxiv.org/pdf/2407.21783)，MegaScale 175B 在 12,288 卡上做到 55.2%[[4]](https://arxiv.org/pdf/2402.15627)）。排期时绝不能直接拍一个乐观数字，应当先用公开区间算上下界、再用小规模试跑的实测 MFU 收口。

以 70B 稠密模型、1T token、512 × H100 SXM（单卡稠密 989 TFLOPS，总峰值 506.37 PFLOPS）为例，运行配套规划器 [../24-capstone/sim_plan_train.py](../24-capstone/sim_plan_train.py) 直接产出含 Daly 最优检查点与泊松故障模拟的完整计划：

```bash
$ python3 sim_plan_train.py plan --model 70b --tokens 1t --gpu h100-sxm --num-gpu 512
Model                              70b (70.0B params)
Tokens                              1t (1.00T tokens)
GPU                           H100 SXM (BF16 dense peak 989 TFLOPS)
Count                              512 cards (job MTBF 98.98 h)
Peak throughput                 506.37 PF/s (all GPUs)
MFU target                        43.0%
Effective FP/s                  217.74 PF/s

Total FLOPs                  420000.00 EF
Training time                    22.33 days (steady compute @ MFU)
Ckpt interval                     1.28 hours (write block 30 s, 419 dumps)
Ckpt write OH                    0.145 days (0.65%)
Fault rework                     0.147 days (5.5 expected failures)
Fault recovery                   0.019 days (300 s/restart)
Total wall time                  22.64 days (ETTR 98.6%)

Card-hours                     278,160 GPU-hours
Total cost        $            556,321 (@ $2.00/GPU-h)
Cost/M tokens     $               0.56
```

在 512 卡规模下（作业 MTBF 约 99 小时，30 秒异步写盘、300 秒重启），43% MFU 对应纯计算 `22.33 天`、墙钟 `22.64 天`（ETTR 98.6%）；若保守按 MFU 38%–43% 叠加 90% 综合有效训练率（覆盖计划维护、数据管线切换与调优空窗）报双档排期，工期应落在 **24.81–28.07 天**（约 30.5 万–34.5 万卡时）。

进一步把 `22.64 天` 展开到全系列统一的五项时间账（运行 `sim_plan_train.py ledger --model 70b --tokens 1t --gpu h100-sxm --num-gpu 512`），每一天的去向都无处遁形：

```bash
$ python3 sim_plan_train.py ledger --model 70b --tokens 1t --gpu h100-sxm --num-gpu 512
Category                                Seconds       Days    % Total
------------------------------------------------------------------------
T_compute (6NT / peak, exact)            829436       9.60      42.4%
W_mem (HBM/stall share of gap)           795743       9.21      40.7%
W_host (sync/launch share)               140425       1.63       7.2%
W_comm (TP/DP exposed comm)              163318       1.89       8.4%
W_idle (ckpt+rework+recovery)             26894       0.31       1.4%
------------------------------------------------------------------------
Total                                   1955815      22.64     100.0%
End-to-end efficiency (T_compute / T)        42.4% (= MFU × ETTR)
```

端到端有效算力占比恰好等于 $`\text{MFU} \times \text{ETTR} = 43.0\% \times 98.6\% = \mathbf{42.4\%}`$：在 512 张 H100 上，真正花在矩阵乘上的净计算时间是 `9.60 天`，剩下 `13.04 天` 全部分布在访存停顿、主机调度、暴露通信与集群空闲这四个等待科目里——后面第 9 章验收时，拿真实 `nsys` 剖析数字直接填进这张五栏表，就能一眼定位该往哪一章砸优化人力。

![70B、1T token、512 张 H100：工期约 24.81 到 28.07 天](assets/24-capstone/fig-04.svg)

## 第 4 章 · 用公开数据校准：同一个 MFU 有好几种口径

看到友商或论文报出"MFU 50%+"，先别急着怀疑自己的团队没做好——**口径不对齐时，同一次训练能算出相差一倍的 MFU**。校准公开数据时必须死死核对三件事：FLOPs 是否含注意力项、分母是稳态单步还是全周期总卡时、峰值用的是 BF16 还是 FP8。

运行配套双口径校准器 [../24-capstone/sim_calibrate.py](../24-capstone/sim_calibrate.py) 对照两大公开标杆，瞬间看清差异来源：

```bash
$ python3 sim_calibrate.py verify llama3-405b --mfu 0.41 --checkpoint-oh 0.05 --fault-factor 1.08
Source: HF Llama-3.1-405B card (30.84M H100-h) & arXiv 2407.21783 (16,384 H100)
  GPU / Precision           H100 SXM / BF16 (dense peak 989 TFLOPS)
  Reported equiv. days      78.43 days (from 30.840M GPU-h)
  Estimated (MFU=41.0%)    74.89 days (-4.5%)
  Back-solved (BF16)        34.5% (overall GPU-hours basis)
  Paper reference           38%–43% (Table 4 steady-state)

$ python3 sim_calibrate.py verify deepseek-v3 --mfu 0.20 --precision fp8
Source: arXiv 2412.19437 Table 1 (2.664M pretrain H800-h on 2,048 H800)
  Active params / Tokens    37B / 14.80T
  GPU / Precision           H800 SXM / FP8 (dense peak 1979 TFLOPS)
  Reported equiv. days      54.20 days (from 2.664M GPU-h)
  Estimated (MFU=20.0%)    53.20 days (-1.8%)
  Back-solved (FP8 )        17.3% (overall GPU-hours basis)
  Back-solved (BF16)        34.6% (BF16 peak basis)
```

两组看似同样落在 `34.5%` 附近的反推数，背后的物理含义截然不同：

1. **Llama 3.1 405B（时间分母差）**：Hugging Face 模型卡公布的 `30.84M H100-h` 是全周期总卡时[[5]](https://huggingface.co/meta-llama/Llama-3.1-405B)，按 $`6NT`$ 直接反推全局 BF16 MFU 为 **34.5%**，低于论文表 4 的稳态 **38%–43%**[[3]](https://arxiv.org/pdf/2407.21783)——差出的约 15% 正是长上下文退化、故障恢复、日常维护以及总卡时包含的其他训练阶段的综合损耗。用 41% 稳态 MFU 叠加检查点与故障系数后，估算 `74.89 天` 与等效 `78.43 天` 误差仅 **-4.5%**。
2. **DeepSeek-V3（精度口径差）**：预训练 14.8T token 仅耗 `2.664M H800-h`（即每万亿 token 180K 卡时，2,048 卡上约 3.7 天[[6]](https://arxiv.org/pdf/2412.19437)）。按 37B 激活参数算 $`6NT \approx 3.2856 \times 10^{24}\text{ FLOPs}`$，若拿 BF16 989 TFLOPS 作分母显得高达 **34.6%**，但 DeepSeek-V3 跑的是原生 **FP8 混合精度训练**[[6]](https://arxiv.org/pdf/2412.19437)，按 FP8 稠密峰值 1,979 TFLOPS 口径算，全局等效 FP8 MFU 为 **17.3%**（其中不含注意力与 MoE 路由通信开销，MoE 跨机通信与细粒度缩放详见 GPU-21、GPU-22）。

由此还能引出一条立项评审里极具价值的认知：**MFU 从来不是唯一指标，真正决定项目烧多少钱的是"每万亿 token 消耗卡时"和"达到目标效果所需总卡时"**。DeepSeek-V3 在 FP8 口径下表观 MFU 虽然只有 `17.3%`，远低于 Llama 3.1 405B 的 `34.5%`，但凭借 671B 总参数 / 37B 激活参数的稀疏 MoE 架构，训完近 15T token 的总预训练卡时只有对方的不到十分之一（`2.664M` 对比 `30.84M` 卡时）！拿 MFU 跨架构盲目拉齐 KPI，很容易把团队逼进"为了拉高表观利用率而放弃稀疏架构或低比特计算"的本末倒置陷阱。

![校准先对口径：分母和峰值精度不同，MFU 能差一倍](assets/24-capstone/fig-05.svg)

## 第 5 章 · 训练方案：机内张量并行，跨机流水线并行和数据并行

确定卡数与预期 MFU 后，立刻按硬件带宽由高到低为作业定一套并行切分起点（细节见 GPU-21）。回顾 Llama 3 405B 论文表 4 的三阶段配置[[3]](https://arxiv.org/pdf/2407.21783)：

| 集群规模 | 并行配置（`TP / CP / PP / DP`） | 序列长度 | 每卡 TFLOPS | BF16 MFU |
|---|---|---|---|---|
| 8,192 H100 | `8 / 1 / 16 / 64` | 8,192 | 430 | **43%** |
| 16,384 H100 | `8 / 1 / 16 / 128` | 8,192 | 400 | **41%** |
| 16,384 H100 | `8 / 16 / 16 / 8` | 131,072 | 380 | **38%** |

规律极其干脆：**TP 严守单机 8 卡不出节点**（避免把每层 4 次同步 AllReduce 抛上慢 9 倍的跨机网络），**PP 按显存装得下定最小深度**，**长上下文加 CP**，**余下的卡全给 DP 扩规模**。

按此次序给 70B / 512 卡训练定起点：先设 `TP = 8`，把 70B 模型 80 层的矩阵乘横向切进同一台 8 卡 H100 SXM 节点，单卡模型状态从 1,120 GB 降至 140 GB（仍超 80 GB）；再设 `PP = 4`（每台节点装 20 层，4 台共 32 卡构成一份完整模型副本），单卡状态降至 **35 GB**；剩下 `512 / 32 = 16` 路全部交给 `DP = 16`，再开启零额外通信的 ZeRO-1 把每卡优化器状态进一步分片除以 16（12 B/param → 0.75 B/param，每卡模型状态直接从 35 GB 压到约 **10.4 GB**），为激活与长序列腾出超过 55 GB 的充裕余量！在此基础上，用 `m >= 4 × PP = 16` 以上的微批数驱动 1F1B 流水线，把 PP 气泡比例 $`(p-1)/(m+p-1)`$ 压进 16% 以内（开启交错 1F1B 虚拟阶段可再减半）。

同时还要核对一个极易踩坑的边界：**全局批大小（Global Batch Size）的算法上限**。DP 路数拉大后，若保持每路微批数不变，全局批大小随之膨胀，超过模型收敛拐点反而浪费 token 效率；此时要么改用更小的微批、要么缩短单步梯度累积，或者引入 Context Parallelism（CP）把超长序列切分出去，而不是无脑拉大全局批。小规模起跑后，立刻上 `nsys` 核对 TP AllReduce、PP 气泡与 DP 梯度归约重叠比例（参见 GPU-14），再微调微批数与重计算粒度。

![切分按带宽从高到低：张量并行不出机，流水线按显存定，剩下给数据并行](assets/24-capstone/fig-06.svg)

## 第 6 章 · 故障和检查点进工期：按中断间隔定保存频率

工期账里最容易被漏掉的一项是作业级 $`W_{\text{idle}}`$：同步训练里任意一张卡掉线，整作业一起停摆，因此**作业中断频率随总卡数线性攀升**，绝不能拿单卡几个月才坏一次的直觉去估千卡集群。

Llama 3 405B 在 54 天预训练窗口内共遭遇 **466 次中断**（47 次计划内维护 + **419 次意外中断**，平均每 **3.09 小时**一次意外中断，约 78% 归因于确认或疑似硬件问题、GPU 本体占 58.7%；此外机房昼夜温差还会带来 1%–2% 的动态调频吞吐波动）[[3]](https://arxiv.org/pdf/2407.21783)。即便如此，团队依靠自动故障隔离、快速重启与高频异步保存依然把有效训练时间稳在 **90% 以上**[[3]](https://arxiv.org/pdf/2407.21783)。

落盘开销必须按 GPU-20 的 **Daly (2006) 模型**动态核算，由三笔真实时间组成：

1. **写盘阻塞**：`总写盘次数 × 单次前台阻塞时间`（改两段式异步写后可缩至数秒–数十秒）；
2. **故障重算**：`预期中断次数 × 约半个保存间隔`；
3. **重启加载**：`预期中断次数 × 隔离补机与重载耗时`。

如第 3 章 `sim_plan_train.py` 输出所示，在 512 卡（作业 MTBF 98.98 h）、30 秒写盘阻塞下，Daly 最优保存间隔自动收敛到 **1.28 小时**，整期 22.64 天内预计仅 5.5 次故障，写盘（0.145 d）+ 重算（0.147 d）+ 重启（0.019 d）三项损耗合计仅 1.4%（ETTR 98.6%）。但把同样的公式搬到 **16,384 卡、405B、15.6T token**（作业 MTBF 缩到 **3.09 小时**，单次重启 300 秒）规模时，同步落盘与异步落盘的差距立刻裂成一道真金白银的鸿沟：

| 16,384 × H100 落盘方式 | 单次写盘阻塞 | Daly 最优间隔 | 写盘 + 重算 + 重启损耗 | 总墙钟工期 | ETTR | 总算力成本（2 美元/卡时） |
|---|---|---|---|---|---|---|
| 两段式异步落盘 | `10 s` | `0.13 h`（约 8 分钟） | `1.42 + 1.46 + 1.86 = 4.74 天` | **70.78 天** | **93.3%** | 5,566 万美元 |
| 传统同步落盘 | `300 s` | `0.66 h`（约 40 分钟） | `8.30 + 9.74 + 2.27 = 20.30 天` | **86.34 天** | **76.5%** | 6,790 万美元 |

仅仅把检查点从 5 分钟同步写盘改成 10 秒两段式异步写盘，万卡作业的墙钟工期就硬生生砍掉 **15.56 天**、单次训练直接省下 **1,224 万美元**！规模越大，写盘阻塞与温备恢复越不再是"锦上添花的运维特性"，而是直接决定项目成败的成本杠杆。

![Llama 3 405B：54 天 466 次中断，意外中断约 3.09 小时一次](assets/24-capstone/fig-07.svg)

## 第 7 章 · 推理方案：从请求量倒推实例数

训练报工期，在线推理报**集群实例数**。每一个推理实例（如 Llama 3 70B 的 `TP=8` H100 节点）同时受限于两套物理天花板——**Prefill 算力容量**（决定能接多少 QPS）与 **Decode 带宽与显存容量**（决定能吐多少 output tok/s）。线上必须同时满足 TTFT 与 TPOT 双重 SLO，且不可按"平均上下文长度"偷懒估算——少数长请求占的 KV 是短请求的好几倍，必须按高分位长度算账（或长短请求分池路由）。

在配套规划器 [../24-capstone/sim_plan_infer.py](../24-capstone/sim_plan_infer.py) 中，以 Llama 3 70B 服务 **100 QPS**（平均 3,072 输入 + 1,024 输出 = 4,096 总长，SLO 要求 TTFT ≤ 500 ms、TPOT ≤ 45 ms）为例直接推演 PD 分离集群规模：

```bash
$ python3 sim_plan_infer.py plan --model 70b --qps 100 --length 4096 --gpu h100-sxm
Model                                 70b (70.6B, L=80, KV_h=8)
GPU / Instance TP                H100 SXM (TP=8, HBM=80 GB @ 3.35 TB/s)
Traffic                             100.0 QPS (in=3072, out=1024, total=4096 tok)

KV cache / token                   0.3277 MB (327,680 B)
HBM batch cap / inst                  355 req (requested 128, effective 128)
Est TTFT vs SLO                  137.1 ms (SLO 500 ms, OK)
Est TPOT vs SLO                  14.26 ms (SLO 45.0 ms, OK)

Prefill capacity/inst                7.30 req/s -> 14 inst (112 GPUs)
Decode capacity/inst               8973.7 tok/s -> 12 inst (96 GPUs)
Total cards needed                    208 GPUs (26 × TP=8 PD instances)

Decode unit cost/M tok $            0.495 (at 100% decode inst util, @ $2.00/GPU-h)
Fleet cost/M out tok   $            1.128 (incl. prefill + decode GPUs)
```

推理实例规划与 GPU-23 的原理严丝合缝：

- **显存与 SLO 双校**：4,096 上下文下 `TP=8` 每卡容量上限达 355 请求，取 128 并发运行，估算 TTFT `137.1 ms` 与 TPOT `14.26 ms` 双双稳居 SLO 红线以内；
- **双池独立倒推**：Prefill 单实例撑 `7.30 req/s`，100 QPS 需要 **14 个 P 实例（112 卡）**；Decode 总输出需求 `100 × 1024 = 102,400 tok/s`，单实例撑 `8,973.7 tok/s`，需要 **12 个 D 实例（96 卡）**，合计 **208 张 H100**（若走共置混跑则按两者取大并额外留足连续批处理[[8]](https://www.usenix.org/system/files/osdi22-yu.pdf)与分块预填充[[9]](https://arxiv.org/pdf/2403.02310)的余量）；
- **单机压测校准**：纸面 Roofline 永远只是起点，真实压测数字必须反灌回规划器重新标定。比如线上拿 8 个实例（64 卡）先做摸底压测，测得 `TTFT = 210.0 ms`、`TPOT = 25.00 ms`，直接运行 `sim_plan_infer.py calibrate` 与理论值对齐：

```bash
$ python3 sim_plan_infer.py calibrate --model 70b --qps 100 --length 4096 --gpu h100-sxm \
    --actual-cards 64 --actual-ttft-ms 210 --actual-tpot-ms 25
Metric                     Roofline Est           Actual            Delta
--------------------------------------------------------------------------------
TTFT (ms)                         137.1            210.0           +53.2%
TPOT (ms)                         14.26            25.00           +75.3%

Implied prefill compute eff: 26.1% (assumed 40.0%)
Implied decode HBM eff:      57.1% of roofline floor
```

一组对照立刻揭穿了两边的真实短板：Prefill 算力实际只吃到 `26.1%`（低于 40% 假设），Decode 有效 HBM 带宽利用率只有理论下限的 `57.1%`（多半在 TP AllReduce 或缺少 CUDA Graph 上丢了延迟）。此时千万别按未校准的 208 卡直接拍板上线——要么先按 GPU-15 / GPU-23 把有效率修上去，要么老老实实把实测效率写回规划器扩容实例数，同时保留 **20%–30% 的峰值流量与单机故障冗余**，并按 DistServe 双 SLO **Goodput**[[7]](https://arxiv.org/pdf/2401.09670) 验收放行。

![推理实例数 = max（输出 token 需求 ÷ 解码容量，请求率 ÷ 预填充容量）](assets/24-capstone/fig-08.svg)

## 第 8 章 · 成本：训练按卡时乘单价，推理按每百万 token 算

卡时和实例数落定后，乘以机房真实折旧或租赁单价就得出财务总账。不同地区和采购合同单价差异巨大，这里借用 DeepSeek-V3 技术报告采用的统一公开基准价——**每 GPU 小时 2 美元**[[6]](https://arxiv.org/pdf/2412.19437)——示范核算结构（实际立项替换为自家单价即可）。

### 训练预算必须分成"正式运行 + 研发试错"两栏

DeepSeek-V3 报告表 1 把全部正式训练拆成三段：预训练 `2,664K` + 上下文扩展 `119K` + 后训练 `5K` = **2,788K H800 卡时**，按 2 美元/卡时合计 **557.6 万美元**[[6]](https://arxiv.org/pdf/2412.19437)。报告专门提醒：**这个数字严格只覆盖最终一次成功跑通的正式训练，不包含前期全部架构消融、小模型探索与失败重跑**[[6]](https://arxiv.org/pdf/2412.19437)。立项预算若只批正式训练的卡时（如本篇 70B 1T token 正式训练 27.8 万–34.5 万卡时，约 55.6 万–69.0 万美元），做到一半几乎必定超支——研发试错与消融池必须按历史比例单独单列。

### 推理单位成本：上下文长度拉高 8 倍，单价跳涨 3 倍

推理以**每百万输出 token 成本**衡量经济性。按每张卡 2 美元/小时计，一台 8 × H100 实例每小时成本为 **16 美元**。直接代入 GPU-23 第 4 章算出的 HBM 带宽下限吞吐：

- **2,048 token 短上下文**：单实例约 `11,780 tok/s`（每小时 42.41M tokens），每百万 token 约 **0.377 美元**；
- **16,384 token 长上下文**：单实例跌至约 `3,843 tok/s`（每小时 13.83M tokens），每百万 token 飙升至 **1.157 美元**（同样在上面 100 QPS / 4,096 token 的 PD 集群里，仅算 Decode 卡单价 0.495 美元/M tok，分摊进全部 Prefill 卡后全集群输出单价为 **1.128 美元/M out tok**）。

同一套模型、同一组 8 张卡，仅仅因为上下文长度翻了 8 倍，单位输出成本便暴涨 **3.07 倍**——差价几乎全部来自 Decode 每步多读的那几十 GB KV cache。这也用最硬的财务账印证了 GQA/MLA、KV 量化与前缀缓存为何是推理降本的第一杠杆。

此外，财务预算还必须再乘上一道**昼夜潮汐利用率系数**：上面算出的 `0.377` 或 `1.128 美元/百万 token` 全部假设实例一天 24 小时 100% 满载；而真实 C 端与办公类在线服务的峰谷比往往高达 3–5 倍，若按晚高峰峰值买死 208 张卡、全天平均负载只有 35%，摊到每个真实输出 token 上的实际成本就会瞬间再乘以近 3 倍。想要把账单真正打下来，除了压低单卡推理成本，工程上还要靠三件事填平低谷：在线池弹性扩缩容、夜间错峰接入离线批处理推理（Batch API，容忍小时级延迟、吃满超大 batch），以及按请求 SLA 梯度混部不同优先级的模型池。

![同一个 70B 实例：上下文长 8 倍，每百万 token 成本约 3.07 倍](assets/24-capstone/fig-09.svg)

## 第 9 章 · 上线前逐级验收：每一项等待回到对应的那一篇

估算写得再漂亮，没经过真机实测都只是纸面数字。工程上最忌讳拿到几千张新卡就一口气拉起全规模训练——一旦 MFU 掉到 20% 或频繁挂死，单机降频、网络碰撞、并行配置与调度碎片全缠在一团，根本无从下手。必须严格遵守**由小到大、逐级放行**的五级验收阶梯：

1. **单机验收（GPU-09 / GPU-16）**：驱动与固件对齐、静态体检零偏差、DCGM r3/r4 通过、单卡 GEMM/HBM 与 8 卡极差 ≤ 5%、NVLink 矩阵与 24h 满功耗长测无暗降频。
2. **多机通信验收（GPU-17 / GPU-18）**：`ib_write_bw --use_cuda` 点对点跑满线速，同 leaf 与跨 leaf 多次重复跑 `nccl-tests` 验证轨道对齐、ECMP 方差、PFC 计数与无慢节点。
3. **小规模试跑（GPU-21 / GPU-22）**：用目标模型和并行切分先跑几百步，实测峰值显存、单步 MFU 与 `nsys` 时间线，对照第 3、5 章预期。
4. **全规模演练（GPU-19 / GPU-20）**：在全量卡数下验证 Gang 调度、两段式异步 checkpoint 落盘/加载耗时、模拟拔卡后的自动隔离与温备恢复。
5. **推理压测（GPU-23）**：按线上真实长度分布与到达率压测单实例，确认双 SLO **Goodput** 达标、校验前缀缓存命中率与高分位 P99 尾部稳定后，再乘实例数扩池，并预演单节点摘除时的流量无缝切换与熔断降级。

这套五级阶梯还有一个必须守死的纪律：**前一级不签字，绝不放大到下一级**。单机 8 卡 GEMM 极差超过 5% 或带暗降频就强拉千卡，所有卡都会被最慢的那一台拖进水里；跨 leaf `nccl-tests` 没查清 ECMP 碰撞就强开大规模训练，最后只会得到一份无法归因的混沌 trace。每一级验收报告都应沉淀成一份可审计的基线档案（含驱动/NCCL 版本、每级实测吞吐与延迟曲线、已知坏卡隔离清单），供后续扩卡、升级内核与复盘对账。

正式点火前，强烈建议在全规模演练里加做一次**受控故障注入与回滚演习**：训练侧随机踢掉一台节点或拔掉一根光模块，亲眼验证监控告警是否在分钟级定位、调度器是否自动驱逐坏节点并用温备补位、最新异步检查点是否能无损恢复且 loss 曲线平稳衔接；推理侧主动模拟单台 P 实例或 D 实例宕机与突发 2 倍长上下文洪峰，确认网关自动摘除故障节点、超限请求优雅排队或降级而不把整池打雪崩。同时把演习中暴露出的超时阈值、温备池比例和自动摘流策略全部固化进上线变更单与值班手册。走完这一轮真刀真枪的演习，项目上线才真正有底气。

![逐级验收：每一级达标再放大，实测值写回方案](assets/24-capstone/fig-10.svg)

每一级一旦发现实测落后于理论天花板，立刻用全系列唯一的总地图——**五项时间账**——精准回溯对应篇目，一次只改一项，改完把新实测写回方案重算工期与卡数：

| 时间账科目 | 典型线上症状 | 精准回查篇目 |
|---|---|---|
| $`T_{\text{compute}}`$ | GEMM 远低于稠密峰值，FP8/Tensor Core 未吃满 | [GPU-05 GEMM](./05-gemm.md)、[GPU-06 Tensor Core](./06-tensor-core.md) |
| $`W_{\text{mem}}`$ | 访存算子慢、长上下文 Decode TPOT 飙高 | [GPU-04 访存](./04-memory.md)、[GPU-08 注意力](./08-attention.md)、[GPU-23 推理](./23-inference.md) |
| $`W_{\text{host}}`$ | `nsys` kernel 间出现大片空白、CPU 同步或数据加载卡顿 | [GPU-11 PCIe/NUMA](./11-pcie-gdr.md)、[GPU-15 PyTorch 运行时](./15-runtime.md) |
| $`W_{\text{comm}}`$ | AllReduce / All-to-All / KV 传输大量暴露在关键路径 | [GPU-13 NVLink](./13-nvlink.md)、[GPU-17 RDMA](./17-rdma.md)、[GPU-18 NCCL](./18-nccl.md)、[GPU-21](./21-train-parallel.md)、[GPU-22](./22-moe-ep.md) |
| $`W_{\text{idle}}`$ | 排队碎片、PP 气泡、MoE 慢专家、故障与落盘停顿 | [GPU-19 K8s 调度](./19-k8s.md)、[GPU-20 可靠性](./20-reliability.md)、[GPU-22 均衡](./22-moe-ep.md) |

## 第 10 章 · 方案核对清单与自测

前九章把整套二十四篇串联成了可落地的立项与上线手册。方案提交评审前逐条勾选下表，并用配套工具跑一遍端到端校准与灵敏度分析。

### 核对清单

| 检查项 | 查验手段 | 放行标志 |
|---|---|---|
| 显存门槛硬算清 | 训练 $`16\Psi + \text{激活}`$；推理权重 + 目标并发 KV（第 2 章） | 最少卡数、TP/PP 起点与 HBM 余量有据可查 |
| 工期给上下双档 | $`6NT / (N_{\text{gpu}} P_{\text{dense}} \cdot \text{MFU} \cdot \text{ETTR})`$（第 3 章） | MFU 锚定公开区间与小规模实测，不拿峰值虚报 |
| 公开校准口径对齐 | 核对 BF16/FP8 峰值精度、稳态/全周期分母与 FLOPs 口径（第 4 章） | 对标 Llama 3 / DeepSeek-V3 无口径混用 |
| 并行拓扑顺应带宽 | 核查 `TP <= 单机卡数`、PP 气泡与 DP 规模（第 5 章） | 无跨机 TP，微批数足够压平气泡 |
| 故障与检查点进工期 | 用目标规模 MTBF 代入 Daly 模型算保存间隔与 ETTR（第 6 章） | 写盘、重算、重启全部记入墙钟工期 |
| 推理双容量与高分位校核 | 分别核对 Prefill QPS 与 Decode tok/s，按高分位长度算 KV（第 7 章） | 双 SLO 达标，PD 配比均衡无单边短板 |
| 成本拆分完整透明 | 训练拆正式跑与研发消融池；推理按长度分布报每百万 token 单价（第 8 章） | 预算覆盖试错重跑，单位经济性清晰 |
| 五级逐级验收闭环 | 单机 → 多机通信 → 小规模 → 全规模 → 推理 Goodput（第 9 章） | 每级过线再放大，实测数据写回方案刷新排期 |

### 代码练习

进入 [../24-capstone/](../24-capstone/)，全部综合规划器与 6 组单元测试仅需 Python 3.9+ 标准库即可直接运行：

```bash
cd 24-capstone
# 1. 运行全部 6 组单元测试（校验小数参数解析、Daly 动态开销、无失真五项账本、Roofline 推理与双口径公开校准）
python3 test_capstone.py

# 2. 生成 70B / 1T token / 512×H100 训练计划、时间缺口拆解与五项时间账本
python3 sim_plan_train.py plan --model 70b --tokens 1t --gpu h100-sxm --num-gpu 512
python3 sim_plan_train.py deficit --model 70b --tokens 1t --gpu h100-sxm --num-gpu 512
python3 sim_plan_train.py ledger --model 70b --tokens 1t --gpu h100-sxm --num-gpu 512

# 3. 端到端对标 Llama 3.1 405B 与 DeepSeek-V3 公开训练数据（BF16 vs FP8 双口径）
python3 sim_calibrate.py list
python3 sim_calibrate.py verify llama3-405b --mfu 0.41 --checkpoint-oh 0.05 --fault-factor 1.08
python3 sim_calibrate.py verify deepseek-v3 --mfu 0.20 --precision fp8

# 4. 生成 70B / 100 QPS / 4096 上下文 PD 推理集群方案，并用实测延迟反推硬件有效利用率
python3 sim_plan_infer.py plan --model 70b --qps 100 --length 4096 --gpu h100-sxm
python3 sim_plan_infer.py calibrate --model 70b --qps 100 --length 4096 --gpu h100-sxm \
  --actual-cards 64 --actual-ttft-ms 210 --actual-tpot-ms 25
```

建议动手做三个端到端方案演练：

1. **复现万卡同步 vs 异步检查点的工期鸿沟**：运行 `sim_plan_train.py plan --model 405b --tokens 15.6t --gpu h100-sxm --num-gpu 16384 --mfu 0.41`，分别对比 `--ckpt-write-sec 10`（异步）与 `--ckpt-write-sec 300`（同步）下的 Daly 最优保存间隔、ETTR、总天数与总成本差额。
2. **用实测推理数字反向校准瓶颈**：调整 `sim_plan_infer.py calibrate` 里的 `--actual-ttft-ms` 与 `--actual-tpot-ms`，观察脚本如何分别反推出 Prefill 的有效算力利用率与 Decode 的有效 HBM 带宽利用率，借此锁定先优化 P 还是先优化 D。
3. **测试上下文长度对推理车队规模的放大效应**：把 `sim_plan_infer.py plan --model 70b --qps 100` 的 `--length` 从 `2048` 依次拉到 `4096`、`8192`、`16384`，记录总卡数与每百万输出 token 车队成本的跃升曲线。

### 自测题

1. 70B 稠密模型训练光模型状态占多少显存？推理 BF16 权重占多少？为什么不能按"权重放得下"只买 2 张 H100 做 70B 在线推理？
2. 训练工期公式 $`6NT / (N_{\text{gpu}} P_{\text{dense}} \cdot \text{MFU} \cdot \text{ETTR})`$ 中，哪两个因子不确定性最大？公开万卡训练的 BF16 MFU 大致在什么区间？
3. 为什么 Llama 3.1 405B 按模型卡总卡时反推的 MFU（34.5%）低于论文表 4（38%–43%）？DeepSeek-V3 为什么按 BF16 与 FP8 峰值算出的 MFU 正好差一倍？
4. Llama 3 405B 三个预训练阶段的 TP 与 PP 分别是多少？卡数从 8K 翻倍到 16K 时为什么只加 DP？
5. 在 16,384 卡、意外中断间隔约 3.09 小时的集群上，检查点与故障开销由哪三项组成？为什么要把写盘阻塞压到秒级？
6. 同一个 Llama 3 70B 的 8 卡实例，上下文从 2,048 拉长到 16,384，为什么每百万 token 推理成本会暴涨约 3 倍？

### 下一步

至此，从单卡微架构、访存与算子、互联与 NCCL、调度与可靠性，到训练并行、MoE 与推理系统的全链路主干全部贯通。从下一篇 [GPU-25｜LLM｜投机解码：αK 与 MTP / EAGLE 谱系](./25-speculative.md) 开始，系列切入前沿深度专题——首先解决推理 Decode 阶段最难啃的骨头：如何在不改变目标模型输出分布的前提下，用草稿模型或多 token 预测（MTP / EAGLE）打破"每步读一遍全量权重只吐 1 个 token"的带宽魔咒。

## 参考文献

按正文首次引用顺序编号，资料截至 2026 年 11 月中。

[1] Rajbhandari et al. ZeRO: Memory Optimizations Toward Training Trillion Parameter Models. arXiv 1910.02054 [arxiv.org/pdf/1910.02054](https://arxiv.org/pdf/1910.02054)

[2] NVIDIA H100 Tensor Core GPU 产品页 [www.nvidia.com/en-us/data-center/h100/](https://www.nvidia.com/en-us/data-center/h100/)

[3] Llama Team, AI @ Meta. The Llama 3 Herd of Models. arXiv 2407.21783 (2024) [arxiv.org/pdf/2407.21783](https://arxiv.org/pdf/2407.21783)

[4] Jiang et al. MegaScale: Scaling Large Language Model Training to More Than 10,000 GPUs. NSDI 2024, arXiv 2402.15627 [arxiv.org/pdf/2402.15627](https://arxiv.org/pdf/2402.15627)

[5] Meta. Llama 3.1 405B 模型卡（Hugging Face） [huggingface.co/meta-llama/Llama-3.1-405B](https://huggingface.co/meta-llama/Llama-3.1-405B)

[6] DeepSeek-AI. DeepSeek-V3 Technical Report. arXiv 2412.19437 [arxiv.org/pdf/2412.19437](https://arxiv.org/pdf/2412.19437)

[7] Zhong et al. DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving. OSDI 2024 [arxiv.org/pdf/2401.09670](https://arxiv.org/pdf/2401.09670)

[8] Yu et al. Orca: A Distributed Serving System for Transformer-Based Generative Models. OSDI 2022 [www.usenix.org/system/files/osdi22-yu.pdf](https://www.usenix.org/system/files/osdi22-yu.pdf)

[9] Agrawal et al. Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve. OSDI 2024 [arxiv.org/pdf/2403.02310](https://arxiv.org/pdf/2403.02310)

---

[在 Colab 里跑本章 CPU 练习](https://colab.research.google.com/github/zyaochen/zero-to-gpu/blob/main/colab/24-capstone.ipynb) · 上一章：[GPU-23｜LLM｜推理系统：KV cache、PagedAttention 与 PD 分离](./23-inference.md) · [目录](./README.md) · 下一章：[GPU-25｜LLM｜投机解码：αK 与 MTP / EAGLE 谱系](./25-speculative.md)
