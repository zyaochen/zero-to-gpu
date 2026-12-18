# GPU-20｜集群｜可靠性与可观测：故障、静默错误与 checkpoint

> **这篇文档解决什么问题**：上万张卡的同步分布式训练，平均每两三个小时就会遭遇一次中断；每一次中断都伴随检测空转、隔离补机、重启重载与回退重算。本篇结合 Llama 3、MegaScale、ByteRobust 与 Meta 研究集群的公开生产数据，定量推导集群故障频率与有效训练时间比（ETTR）、Young/Daly 最优 checkpoint 间隔、两段式异步落盘、慢节点与静默数据错误（SDC）排查、自动化恢复流水线，以及在 16,384 卡规模上排定优化优先级的完整算账方法。

**使用方式**：第 1、2 章量化大规模故障频率与 ETTR 指标；第 3、4 章推导 checkpoint 间隔与异步写入；第 5 至 7 章分别剖析隐式挂死、慢节点与静默数据错误；第 8 章讲自动恢复与 lemon 节点治理；第 9 章在 16,384 卡上算清整本 ETTR 账；第 10 章提供核对清单、配套代码实验与自测题。

**代码**：配套模拟器位于 [../20-reliability/](../20-reliability/)，包含 `sim_ckpt.py`（Young 1974 / Daly 2006 最优间隔与含重算的更新报酬 ETTR 模型）、`sim_failures.py`（作业级 MTBF 缩放与对齐 16,384 卡目标的连续时间泊松蒙特卡洛模拟）、`sim_straggler.py`（同步栅栏确定性与随机抖动慢节点分析）及 `test_reliability.py`（10 组单元测试），仅需 Python 3.9+ 标准库即可直接运行。

**主线位置**：[GPU-00｜索引｜从 0 开始 GPU 优化：路线、章节与练习](./README.md) 建立了时间账 $`T = T_{\text{compute}} + W_{\text{mem}} + W_{\text{host}} + W_{\text{comm}} + W_{\text{idle}}`$。[GPU-19｜集群｜Kubernetes 上的 GPU：设备插件与拓扑感知调度](./19-k8s.md) 处理了调度层的排队与碎片空转。本篇聚焦**作业运行期的 $`W_{\text{idle}}`$**——故障、慢节点和恢复到底吃掉了多少墙钟时间，用 ETTR 统一记账；单步计算效率（MFU）与有效运行比例（ETTR）相乘才是集群的真实产出。作业稳定跑起来之后，如何把千亿参数模型切分到成千上万张卡上，交由下一篇 [GPU-21｜LLM｜训练并行：TP、PP、DP、ZeRO 与 FP8](./21-train-parallel.md)。

## 导读 · 先给结论

- **万卡规模下故障是日常而非意外**：Llama 3 在 54 天预训练中遭遇 419 次意外中断（平均每 3.09 小时一次），约 78% 归因于确认或疑似硬件故障（第 1 章）。[[1]](https://arxiv.org/pdf/2407.21783)
- **作业 MTTF 与卡数严格成反比**：Meta 研究集群实测 8 卡作业 MTTF 为 47.7 天，1,024 卡骤降至 7.9 小时，外推到 16,384 卡仅约 1.8 小时（第 1 章）。[[2]](https://arxiv.org/pdf/2410.21680)
- **MFU × ETTR 才是真实算力产出**：公开万卡级训练系统将 ETTR 做到 90% 以上，ByteRobust 在 9,600 卡三个月作业上达到 97%（第 2 章）。[[1]](https://arxiv.org/pdf/2407.21783)[[3]](https://arxiv.org/pdf/2402.15627)[[4]](https://arxiv.org/pdf/2509.16293)
- **最优 checkpoint 间隔遵循平方根法则**：一阶 Young 公式给出 $`\tau^* = \sqrt{2 \delta M}`$，阻塞时间 $`\delta`$ 压低 100 倍，最优间隔与 checkpoint 损失同步压低 10 倍（第 3 章）。[[2]](https://arxiv.org/pdf/2410.21680)
- **把落盘移出关键路径，别忘恢复读取仍在关键路径**：两段式异步写先拷主机内存再后台写远端存储，阻塞缩至数秒；但重启时千卡并发读共享存储极易打满带宽（第 4 章）。[[3]](https://arxiv.org/pdf/2402.15627)[[5]](https://docs.pytorch.org/tutorials/recipes/distributed_async_checkpoint_recipe.html)
- **慢节点与静默数据错误（SDC）从不报错**：同步训练每步都按最慢的 rank 对齐，偶发 NaN 要按机器建档并用双阶段分组重放定位坏机（第 6、7 章）。[[6]](https://arxiv.org/pdf/2505.05713)[[7]](https://arxiv.org/pdf/2410.12588)[[4]](https://arxiv.org/pdf/2509.16293)
- **优化顺序先砍 checkpoint 阻塞，再压重启时长**：16,384 卡上同步写 5 分钟时 ETTR 仅约 65%，改两段式异步写即跳升至约 91.5%，再叠加温备快速重启可达约 95.2%（第 9 章）。[[2]](https://arxiv.org/pdf/2410.21680)

![一次故障的代价：写、等、恢复、重算](assets/20-reliability/fig-01.svg)

**与系列其他文档的分工**：[GPU-16｜单机｜单机验收与调优](./16-node-burnin.md) 讲单机上线前的 DCGM 诊断、Xid 归因与长测；[GPU-18｜集群｜NCCL：算法、协议与挂死排查](./18-nccl.md) 讲 Flight Recorder 与 NCCL RAS 的通信挂死定位；[GPU-19｜集群｜Kubernetes 上的 GPU：设备插件与拓扑感知调度](./19-k8s.md) 讲坏卡在调度层的隔离下线；[GPU-21｜LLM｜训练并行：TP、PP、DP、ZeRO 与 FP8](./21-train-parallel.md) 讲并行切分与每步 MFU 优化。

## 第 1 章 · 规模越大，故障越频繁

一台单机 8 卡跑上两周风平浪静，很容易给研发团队带来一种错觉："我们的硬件和框架很稳定。"可一旦把作业铺到几千上万张卡，同步训练的木桶效应瞬间反转局面——集群里任意一张 GPU、一根光模块、一颗内存条出事，整座万卡作业都必须停下来一起陪葬。

### Llama 3 的 54 天真实中断账本

Llama 3 405B 最多动用 16,384 张 H100 同步训练[[1]](https://arxiv.org/pdf/2407.21783)。论文公开了一段 54 天的预训练快照：全程累计中断 **466 次**，其中 **47 次**属于固件升级、配置变更或数据集更新等计划内中断（自动化运维平均每天至少触发一次计划内中断），其余 **419 次**均为意外中断[[1]](https://arxiv.org/pdf/2407.21783)——折算下来，平均每 **3.09 小时**就会毫无预警地炸一次。

拆开这 419 次意外中断的根因构成，硬件占据压倒性主导：

- **确认或疑似硬件问题合计约 78%**（含静默数据错误）[[1]](https://arxiv.org/pdf/2407.21783)；
- **GPU 本体是头号故障源，占 58.7%**，其中仅 **HBM3 显存故障**就贡献了 72 次（占 17.2%）[[1]](https://arxiv.org/pdf/2407.21783)。

![卡越多，作业越快遇到故障：MTTF 从 47.7 天降到约 1.8 小时](assets/20-reliability/fig-02.svg)

### 反比缩放律：MTTF 随卡数线性缩水

在独立故障的泊松假设下，每增加一倍节点，作业失效率 $`\lambda_{\text{job}} = N \cdot \lambda_{\text{node}}`$ 就翻一倍，平均无故障时间（MTTF / MTBF）随之严格减半：

$$\text{MTTF}_{\text{job}} = \frac{1}{N \cdot r_f} = \frac{\text{MTTF}_{\text{card}}}{N_{\text{gpu}}}$$

Meta 另一篇覆盖两座研究集群 11 个月、400 万个作业、超 1.5 亿 A100 卡时的系统研究印证了这条标度律[[2]](https://arxiv.org/pdf/2410.21680)：实测 8 卡作业的 MTTF 长达 **47.7 天**，到了 1,024 卡骤降为 **7.9 小时**；按拟合模型外推，16,384 卡作业的 MTTF 仅约 **1.8 小时**，扩到 131,072 卡更是缩短到 **0.23 小时**（不到 14 分钟一次）[[2]](https://arxiv.org/pdf/2410.21680)。反推 Llama 3 的 54 天 419 次中断，每张 H100 的等效年化失效率仅约 `0.1729`（平均约 **5.8 年**才坏一次）——单卡已经相当耐用，但乘上 16,384 张卡后，3 小时一炸就是铁一般的数学宿命。因此，万卡训练绝不能把"不出故障"当作设计目标，而必须在动工前按目标卡数算清 MTTF，直接面向高频容错做架构。

## 第 2 章 · ETTR：把故障的代价记进时间账

只看单步 MFU 是大规模训练最常见的盲区：模型内核调到 55% MFU，但频繁崩溃、拉起和回退重算吃掉了三成墙钟时间，最终算力交付依然大幅延期。业界用 **ETTR（Effective Training Time Ratio，有效训练时间比）** 专门衡量作业级时间账，它与 MFU 相乘才是集群真正落地的有效算力产出。

### 口径定义与万卡标杆

四篇主流系统论文对 ETTR 的定义完全一致：有效推进训练梯度的净时间占作业总墙钟时间之比[[1]](https://arxiv.org/pdf/2407.21783)[[2]](https://arxiv.org/pdf/2410.21680)[[4]](https://arxiv.org/pdf/2509.16293)；MegaScale 写出了最便于从日志直接统计的算式[[3]](https://arxiv.org/pdf/2402.15627)：

$$\text{ETTR} = \frac{N_{\text{valid\_iter}} \times T_{\text{iter}}}{T_{\text{wall}}}$$

横观公开万卡集群的实测成绩，**90% 是及格线，95%+ 是顶尖水平**：Llama 3 在每天至少一次计划维护的前提下保持了 **> 90%** 的有效训练时间[[1]](https://arxiv.org/pdf/2407.21783)；MegaScale 在 12,288 卡上训练 175B 模型拿到 **55.2% MFU** 的同时维持 **> 90%** 的 ETTR[[3]](https://arxiv.org/pdf/2402.15627)；ByteRobust 在 9,600 卡连续运行三个月的大作业上把 ETTR 推到了 **97%**[[4]](https://arxiv.org/pdf/2509.16293)。

![ETTR：有效训练时间占墙钟时间，上万卡要做到 90% 以上](assets/20-reliability/fig-03.svg)

从总墙钟时间里扣掉有效训练时间，剩余的全部作业级 $`W_{\text{idle}}`$ 可以干净地分成四笔账：

1. **落盘阻塞开销**：写 checkpoint 暂停训练的时间（第 3、4 章）；
2. **故障发现空转**：故障已发生但系统尚未察觉、全员傻等超时的时间（第 5 章）；
3. **恢复重建耗时**：诊断、踢坏机、补备机、拉进程与加载 checkpoint 的时间（第 4、8 章）；
4. **进度回退重算**：从上一次成功 checkpoint 到故障发生点之间白算的步数（第 3 章）。

运行配套模拟器 [../20-reliability/sim_failures.py](../20-reliability/sim_failures.py) 的 `--llama3` 校准场景（锚定 16,384 卡、3.09 小时作业 MTBF，配合两段式异步阻塞 10 s、自动恢复 300 s 及 Daly 最优间隔 470 s），50 轮连续时间泊松蒙特卡洛仿真结果精准落在公开系统的 90%+ 区间内：

```bash
$ python3 sim_failures.py --llama3
Calibrated 16,384-GPU Scenario (Llama 3 405B MTBF & ETTR target):
  Published anchor: 16,384 H100s, 419 unexpected interruptions in 54 days, ETTR > 90%
  Derived job MTBF: 3.09 hours (11135 s)
  Derived card annual failure rate: 0.1729 (~1 per 5.8 years)
  Calibrated assumptions (not published in paper): async ckpt block = 10 s, automated recovery = 300 s, Daly-optimal interval

Results over 50 runs:
  Average failures per run: 401.6
  Average ETTR (goodput): 93.4%
  Average total wall time: 1294.12 hours (53.92 days)
  Average rework time: 26.61 hours
```

## 第 3 章 · checkpoint 间隔：写得勤和重算多之间的平方根

checkpoint 间隔 $`\tau`$ 是一对典型的此消彼长：写得太勤，大量时间花在写盘阻塞上；写得太稀，一旦中断就要把过去几小时的步数全部推倒重算。把小规模的"每 1,000 步或每 2 小时存一次"照搬到万卡集群，必然撞墙。

### Young 与 Daly 经典公式

设单次 checkpoint 阻塞训练的时间为 $`\delta`$，作业平均无故障时间为 $`M`$，故障恢复（含重启与加载）时间为 $`R`$。在一阶近似（$`\delta \ll M`$）下，每隔 $`\tau`$ 秒写一次盘的直接写盘损失占比为 $`\delta / \tau`$；故障在间隔内均匀随机出现，平均回退重算 $`\tau / 2`$，摊到总时间上的重算损失占比为 $`\tau / (2M)`$。对两项之和 $`\delta/\tau + \tau/(2M)`$ 求导取极小值，立刻得到 **Young (1974) 一阶最优间隔**[[2]](https://arxiv.org/pdf/2410.21680)：

$$\tau^*_{\text{Young}} = \sqrt{2 \delta M}, \qquad L_{\text{ckpt+rework}} \approx \sqrt{\frac{2\delta}{M}}$$

当 $`\delta`$ 不再远小于 $`M`$ 时（一个间隔内可能反复失败，甚至在写盘途中崩溃），应采用 **Daly (2006) 高阶修正公式**（适用条件 $`\delta < 2M`$）：

$$\tau^*_{\text{Daly}} = \sqrt{2\delta M}\left[1 + \frac{1}{3}\sqrt{\frac{\delta}{2M}} + \frac{1}{9}\frac{\delta}{2M}\right] - \delta$$

并且，每个有效计算段 $`\tau`$ 在泊松故障下对应的精确更新报酬（Renewal-Reward）期望墙钟时间为：

$$\mathbb{E}[T_{\text{seg}}] = (M + R)\left(e^{(\tau + \delta)/M} - 1\right)$$

平方根法则给出了极具威力的工程推论：卡数翻 4 倍导致 $`M`$ 缩为四分之一时，最优间隔减半、checkpoint 损失翻倍；反过来，只要把单次阻塞时间 $`\delta`$ 压低到原来的百分之一，最优间隔就能缩为十分之一，**写盘与重算总损失同步暴降为十分之一**。

![checkpoint 间隔：写的损失 C/τ 和重算的损失 τ/(2M) 相等处最优](assets/20-reliability/fig-04.svg)

### 实跑验证：间隔太短太长都会腰斩 ETTR

在配套模拟器 [../20-reliability/sim_ckpt.py](../20-reliability/sim_ckpt.py) 上跑一组 16 卡、作业 MTBF 1.5 小时（5,400 s）、同步写盘 600 s、恢复 300 s 的扫描，可以清晰看到 Young 与 Daly 最优解稳居谷底，任何偏离都会让写盘或重算迅速爆炸：

```bash
$ python3 sim_ckpt.py --total-steps 100000 --ckpt-time 600 --mtbf 86400 --recovery-time 300 --step-time 0.1 --scale 16
  Job MTBF (16 cards): 5400.0 s (1.50 hours)
  Young tau*: 2545.6 s (25,456 steps)
  Daly  tau*: 2161.3 s (21,613 steps)

      Interval  Total(h)  Compute    Ckpt   Rework   Recov   Fails    ETTR
---------------------------------------------------------------------------
  Young(25456)      4.91     2.78    0.67     1.21    0.26    3.10   56.5%
   Daly(21613)      4.92     2.78    0.83     1.05    0.26    3.11   56.5%
         10000      5.46     2.78    1.67     0.73    0.29    3.45   50.9%
         50000      5.77     2.78    0.33     2.35    0.30    3.64   48.2%
        100000      9.69     2.78    0.17     6.24    0.51    6.12   28.7%
          1000     21.91     2.78   16.67     1.32    1.15   13.84   12.7%
```

这组表格同时揭示了一个残酷现实：即便精准卡在 Young/Daly 最优间隔上，只要同步写盘本身长达 600 秒（已占 5,400 秒 MTBF 的九分之一），ETTR 天花板也只有 **56.5%**；若偷懒整个训练只存一次（100,000 步），重算飙升到 6.24 小时、ETTR 跌成 **28.7%**；若盲目每 1,000 步存一次，写盘本身就吃掉 16.67 小时、ETTR 暴跌至 **12.7%**。想把 ETTR 推上 90%，光调间隔不够，必须把阻塞时间 $`\delta`$ 从分钟级砍到秒级。

## 第 4 章 · 把 checkpoint 移出关键路径

既然平方根法则把胜负系于阻塞时间 $`\delta`$，现代大模型训练框架不约而同走上了同一条架构路径：**两段式异步 checkpoint**。

### 两段式写入与 PyTorch `async_save`

两段式写入把一次庞大的模型状态持久化拆成快慢两步：

1. **前台快拷（阻塞训练）**：GPU 借高速 PCIe 带宽把片上权重与优化器状态一次性拷贝到宿主机 CPU 内存，拷贝结束瞬间训练立刻恢复继续算下一步。MegaScale 将这一阶段压进了**几秒钟**[[3]](https://arxiv.org/pdf/2402.15627)；ByteRobust 甚至做到了**每一步都写 checkpoint 而额外开销小于 0.9%**[[4]](https://arxiv.org/pdf/2509.16293)；早期的 CheckFreq 则借助流水化内存快照与自适应频率将恢复退回压至秒级、运行开销控制在 3.5% 以内[[8]](https://www.usenix.org/system/files/fast21-mohan.pdf)。
2. **后台慢写（与计算重叠）**：独立后台线程或进程接管主机内存快照，在训练正常推进的同时异步刷入远端分布式存储（如 MegaScale 使用的 HDFS[[3]](https://arxiv.org/pdf/2402.15627) 或对象存储）。

PyTorch 自 2.4.0 起在分布式 checkpoint 模块中内置了 `torch.distributed.checkpoint.async_save`[[5]](https://docs.pytorch.org/tutorials/recipes/distributed_async_checkpoint_recipe.html)。它同样先将数据复制到内部 CPU 暂存缓冲以确保一致性，并支持配合常驻 **pinned memory** 缓冲直接压低主要瓶颈（GPU→CPU 拷贝耗时）[[5]](https://docs.pytorch.org/tutorials/recipes/distributed_async_checkpoint_recipe.html)。使用异步落盘有两条不可违背的资源约束：

- **同一时刻只保留一个在途异步请求**：文档明确建议避免多个异步写请求并发叠加撑爆宿主机 CPU 内存[[5]](https://docs.pytorch.org/tutorials/recipes/distributed_async_checkpoint_recipe.html)。
- **实际间隔下界受限于后台刷盘时间**：实际 checkpoint 间隔不能短于后台把一整份快照刷完远端存储的时间，同时还要监控后台落盘是否与训练争抢主机内存带宽或前端网卡，因此实际采用 $`\tau = \max(\tau^*, T_{\text{bg\_write}})`$。

![两段式 checkpoint：只有拷到主机内存的几秒挡住训练](assets/20-reliability/fig-05.svg)

### 写入能异步，恢复读取永远在关键路径上

写入被藏到了后台，但故障重启时的**加载读取（Load）** 绝对无法绕开——在最后一块分片读进显存之前，全部一万张卡只能原地干等。MegaScale 明确指出，大规模恢复的关键路径瓶颈就是几千个 worker 同时猛读 HDFS 瞬间打满存储集群带宽[[3]](https://arxiv.org/pdf/2402.15627)。工程上通常用两招破局：一是**去重广播**（数据并行副本间只由一个组从远端存储读一次，再经高带宽后端 RDMA/NVLink 广播给其余副本）；二是**多层缓存**（把最新一份快照同时留一份在宿主机内存或跨机架邻居内存中，只要不是整片机房断电，直接点对点拉内存恢复，彻底绕开慢速远端存储）。

## 第 5 章 · 发现故障：心跳、超时和自检

故障发生的那一秒与系统终于决定启动恢复的那一秒之间，上万张健康 GPU 全在同步点空转。能否把这段发现延迟从十分钟压到几十秒，决定了故障排查会不会拖垮整本 ETTR 账。

### 显式故障好抓，隐式故障最耗时

ByteRobust 披露了某大规模生产平台三个月内 **778,135 个大模型训练作业**的故障全景：第一大类是明确的**显式 CUDA 错误（占 36.1%）**，进程直接抛错退出，机器和卡号一目了然；三个月累计捕捉到 38,236 次显式故障与 **5,948 次隐式故障**[[4]](https://arxiv.org/pdf/2509.16293)。真正令值班工程师头皮发麻的正是隐式故障——进程没退却死死挂住、loss 突然飞天、步时间莫名腰斩或发生静默数据错误；论文记录过一次由底层 CUDA 异常诱发的通信挂死，纯人工排查足足耗掉了一个半小时以上[[4]](https://arxiv.org/pdf/2509.16293)。

![发现故障：显式的有报错，隐式的要靠心跳、通信记录和自检](assets/20-reliability/fig-06.svg)

### 把"发现"与"定位"焊在一起的三层探针

只靠一个默认 10 分钟的超时开关去等作业崩溃，不仅白白空烧 10 分钟算力，崩溃日志里往往还只留下一句孤零零的 `Watchdog timeout`，看不出究竟是谁先卡的。现代万卡训练平台普遍串联三层检测手段：

1. **进程级心跳与分级超时**：MegaScale 由中央驱动进程周期收集所有执行进程心跳，超窗即判定失联并触发恢复[[3]](https://arxiv.org/pdf/2402.15627)；PyTorch 进程组对 NCCL 默认 10 分钟超时（其他后端 30 分钟）[[9]](https://docs.pytorch.org/docs/main/distributed.html)，Llama 3 的 419 次意外中断中有 7 次（1.7%）触发了 NCCL watchdog 超时[[1]](https://arxiv.org/pdf/2407.21783)。
2. **通信栈即时取证**：默认开启 PyTorch **Flight Recorder**（`TORCH_NCCL_DUMP_ON_TIMEOUT=1`）在超时瞬间自动转储各 rank 的集合通信历史序号[[10]](https://docs.pytorch.org/tutorials/unstable/flight_recorder_tutorial.html)，并在运行中利用 **NCCL 2.24+ RAS** 探活无响应进程[[11]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/ras.html)（详细命令见 GPU-18 第 8 章）。
3. **快速停机自检（Epilog Diagnostics）**：MegaScale 在捕获异常后立刻并发跑一套总耗时 **< 10 分钟**的自检测试集，迅速筛出硬件病灶[[3]](https://arxiv.org/pdf/2402.15627)；DCGM 则将 `r2` 诊断专门定位于作业失败后的收尾体检，捕捉不可恢复显存错、过温与 Xid[[12]](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/dcgm-diagnostics.html)（详见 GPU-16）。设计自检必须平衡两头：查得太久会直接吞噬 ETTR，查得太苛刻又会产生高误报把大量健康机器踢出集群[[3]](https://arxiv.org/pdf/2402.15627)。

## 第 6 章 · 慢节点：没坏，但拖慢所有人

最阴险的硬件亚健康既不触发 Xid，也不让进程崩溃，只是悄悄把某台节点的计算或发包速度拖慢三五成。在同步训练里，每一次 AllReduce 栅栏都必须等最后到达的那一个 rank，一台慢节点就能把几千张满血 H100 硬生生摁在地上陪跑。

### 生产集群里慢节点的真实破坏力

多篇万卡集群一线报告均证实慢节点（Straggler）绝非偶发个案：

- **Llama 3**：明确记录过"仍在工作但变慢"的节点极难发现，哪怕只有一台就能拖垮数千张卡（通信不断但极慢）；甚至机房中午气温升高引起 GPU 动态 boost 频率微降，都能造成全集群吞吐 **1%–2%** 的昼夜波动[[1]](https://arxiv.org/pdf/2407.21783)。
- **MegaScale**：通过细粒度全系统热力图揪出约 **0.5%** 持续偏慢的机器，将其隔离后整作业 MFU 直接回升约 **0.7%**[[3]](https://arxiv.org/pdf/2402.15627)。
- **大规模集群 what-if 分析（Lin 等人）**：生产环境中高达 **42.5%** 的作业因慢节点至少减速 10%，在长尾作业里慢节点直接白白浪费了 **45%** 的已分配算力，且成因横跨硬件、网络与软件栈，并非全是硬故障[[6]](https://arxiv.org/pdf/2505.05713)。
- **阿里巴巴 FALCON**：在超万卡集群上统计发现，由计算和跨节点网络引发的慢故障可持续数十秒至近十小时，平均将作业完成时间拉长到 **1.34 倍**；人工复查的 27 个大作业里，有 16 个踩过慢故障[[7]](https://arxiv.org/pdf/2410.12588)。

![慢节点：不报错，但同步训练每步都等它](assets/20-reliability/fig-07.svg)

### 定量直觉与定位方法

运行配套模拟器 [../20-reliability/sim_straggler.py](../20-reliability/sim_straggler.py)，对比理想零抖动同步栅栏与带 15% 步间随机抖动的慢节点拖累效果（8 节点，慢节点减速 1.5x）：

```bash
$ python3 sim_straggler.py --scan
# Deterministic (--jitter 0.00):
Stragglers  Max Step (ms)   Slowdown  Goodput Loss
         0          100.0      1.000          0.0%
         1          150.0      1.500         33.3%
         5          150.0      1.500         33.3%

$ python3 sim_straggler.py --scan --jitter 0.15
# Stochastic (--jitter 0.15):
Stragglers  Max Step (ms)   Slowdown  Goodput Loss
         0          123.2      1.000          0.0%
         1          151.8      1.231         18.8%
         2          162.8      1.321         24.3%
         5          178.1      1.445         30.8%
```

在纯确定性同步模型里，只要混进 **1 台** 1.5x 慢节点，全员步时间立刻顶到 150 ms，直接吃掉 **33.3%** 有效吞吐；加入贴近现实的 15% 步间随机抖动后，极值分布的尾部随慢节点数量继续叠加，有效吞吐损失从 1 台的 18.8% 一路攀升到 5 台的 30.8%。

揪出慢节点的唯一正道是把**逐 rank 细粒度耗时对比**做成常驻观测，不要等到作业报错才查机器：MegaScale 用低开销 CUDA 事件打点绘制全局热力图让慢机一目了然[[3]](https://arxiv.org/pdf/2402.15627)；Llama 3 通过按进程组优先排查异常通信对，往往只需查少数嫌疑节点就能锁定慢机[[1]](https://arxiv.org/pdf/2407.21783)；FALCON 通过自动化检测与在线缓解，在注入测试中将慢故障造成的减速砍掉了 **60.1%**[[7]](https://arxiv.org/pdf/2410.12588)。

## 第 7 章 · 静默数据错误：只有结果是错的

如果说慢节点至少还会在步时间监控里露出马脚，**静默数据错误（Silent Data Corruption，SDC）** 则是硬件可靠性的终极幽灵：计算单元算错了一个比特，硬件不抛 ECC、不吐 Xid、进程不崩溃，带着毒药的梯度直接汇入参数更新，轻则炸出一个突兀的 loss 尖峰或 NaN，重则悄无声息地把跑了几周的模型训废。

### 从 CPU 到 GPU 的跨代际系统性隐患

SDC 早已在超大规模 CPU 集群中被证实是系统性现实：Meta 在数十万台服务器上持续监测 18 个月以上，扫出了数百颗存在静默计算错误的 CPU[[13]](https://arxiv.org/pdf/2102.11245)；Google 将这类反复无常的坏核命名为 *mercurial core*，观测密度达到**每几千台机器就有几颗**，唯一的外部症状就是输出算错[[14]](https://sigops.org/s/conferences/hotos/2021/papers/hotos21-s01-hochschild.pdf)。

GPU 同样无法豁免。Llama 3 的 419 次意外中断中有 **6 次（1.4%）** 明确归因于 SDC[[1]](https://arxiv.org/pdf/2407.21783)——而且这只是被成功揪出来的冰山一角。ByteRobust 将 GPU SDC 列为大模型训练最棘手的挑战之一：它常表现为随机 loss 发散或 NaN，但常规停机短检根本复现不了；论文记录过一例与特定数据类型耦合的不确定性 GPU 计算错误，离线足足压测了 **8 小时以上**才最终锁定坏机[[4]](https://arxiv.org/pdf/2509.16293)。

![静默数据错误：两轮分组重放，交集就是可疑机器](assets/20-reliability/fig-08.svg)

### 实战定位：别拿跳过 batch 掩耳盗铃，用双阶段重放拿交集

训练里每隔几天冒一次 NaN、每次撞上的数据 batch 都不一样时，千万不要想当然地归咎于"数值不稳定"然后盲目降学习率或跳过该 batch——跳过数据只是把坏卡藏进了地毯底下。必须坚持两条铁规：

1. **回退重跑做分流**：从最近 checkpoint 回退重跑完全相同的一段数据。若在另一批机器上**稳定复现**，多半是脏数据或算子数值 Bug；若**无法复现**，立刻记录触发 NaN 的 rank 与宿主机编号，同一台机器反复上榜即按硬件 SDC 隔离。
2. **双阶段分组重放（Two-Stage Group Replay）**：面对数千台节点里藏着的一台隐蔽坏机，ByteRobust 设计了极具巧思的二维定位法[[4]](https://arxiv.org/pdf/2509.16293)——保持模型的 TP 与 PP 切分完全不变，仅重排数据并行（DP）分组：第一轮把机器按编号**连续分组**并行重放，圈出出错的那一组；第二轮按编号**取模交叉分组**再重放，圈出再次出错的组。两轮故障组的**交集**直接收敛到嫌疑机器（只要分组规模选得当，交集只剩唯一一台）[[4]](https://arxiv.org/pdf/2509.16293)，比逐台盲测快上两个数量级。

## 第 8 章 · 自动恢复：隔离、替换、重启

既然万卡作业平均每两三个小时就炸一次，靠 SRE 半夜收到电话爬起来手工摘节点、补机器、拉作业完全不可持续。一次恢复包含**隔离坏机 → 补入好机 → 重建进程与 NCCL 环 → 加载 checkpoint** 四步，每多花一分钟，都是上万张卡在原地空烧电费。

### 自动化、温备机与热更新

头部万卡集群在自动恢复上已经交出了清晰的技术路线：

- **近乎 100% 无人值守**：Llama 3 54 天内的 466 次中断中，**仅有 3 次**需要大量人工介入，其余全由自动化系统闭环[[1]](https://arxiv.org/pdf/2407.21783)。MegaScale 数周内自动恢复超 100 次，覆盖 90% 以上软硬件故障，诊断耗时 < 10 分钟、加载最近 checkpoint 后 15 分钟内即可追平崩溃前进度[[3]](https://arxiv.org/pdf/2402.15627)。
- **温备机（Warm Spare）与热更新（Hot Update）**：ByteRobust 把恢复最慢的两段拆开加速——预先维护经过自检的温备节点池，故障时秒级顶替坏机、避免整作业退回 Kubernetes 重走全套调度；针对无需换机的软件/配置修复则直接在原地保留运行环境做热更新。在 16,384 卡实测中，两项机制各自将恢复速度**加快了 10 倍以上**[[4]](https://arxiv.org/pdf/2509.16293)。遇到一时难以精准定位的模糊故障时，ByteRobust 甚至采取**过量驱逐（Over-Eviction）**，干脆把可疑范围内的小批机器一并换掉，用少量多余备机换取万卡集群立刻复工[[4]](https://arxiv.org/pdf/2509.16293)。

![自动恢复：隔离、补机、启动、加载，每一段都是整个作业在等](assets/20-reliability/fig-09.svg)

### 揪出"柠檬节点"（Lemon Nodes）

还有一类机器专治各种不服：每次出事重启后跑单次体检竟然全绿，放回集群过两天又炸掉下一个大作业。Meta 研究集群把这种间歇性坏机命名为 **Lemon 节点**——靠单次静态检查抓不住，必须靠**跨作业的故障历史档案**来审判[[2]](https://arxiv.org/pdf/2410.21680)。Meta 基于历史作业失败归因与节点共现统计训练出 Lemon 检测器，以 **> 85%** 的准确率揪出了 40 台问题服务器，直接把 512 卡以上大作业的失败率从 **14% 砍到了 4%**[[2]](https://arxiv.org/pdf/2410.21680)。因此，平台必须为每台物理机建立终身健康履历：累计被踢出次数或 Xid 频次触及红线即强制长期隔离送修，修完走完 GPU-16 的烧机漏斗才准回归。

## 第 9 章 · 一本 ETTR 账：在 16,384 卡上算一遍

把前面八章拆开的 MTTF、checkpoint 阻塞、异步落盘与自动重启装回同一张公式表里，我们立刻能看出在 16,384 卡规模上究竟该**先干哪件事、收益有多大**。

以 Meta 研究集群对 16,384 卡的外推基准 $`M = 1.8\text{ h} = 6,480\text{ s}`$[[2]](https://arxiv.org/pdf/2410.21680) 为锚点，按第 3 章一阶模型对比三档演进配置（写盘与重算损失合计约 $`\sqrt{2\delta / M}`$，重启摊销损失为 $`R / M`$）：

| 演进配置 | 落盘阻塞 $`\delta`$ | 重启恢复 $`R`$ | 最优间隔 $`\tau^*`$ | 写盘 + 重算损失 | 重启摊销损失 | 估算 ETTR |
|---|---|---|---|---|---|---|
| **配置一（同步写 + 常规重启）** | 300 s（5 min） | 300 s（5 min） | ~1,972 s（33 min） | ~30.4% | ~4.6% | **~65.0%** |
| **配置二（两段式异步写 + 常规重启）** | 5 s（假设） | 300 s（5 min） | ~255 s（4.2 min） | ~3.9% | ~4.6% | **~91.5%** |
| **配置三（两段式异步写 + 温备快速重启）** | 5 s（假设） | 60 s（1 min，假设） | ~255 s（4.2 min） | ~3.9% | ~0.9% | **~95.2%** |

注：配置一的两个 5 分钟与 Meta 论文假设对齐[[2]](https://arxiv.org/pdf/2410.21680)；配置二的 5 秒阻塞取自 MegaScale"几秒级"量级[[3]](https://arxiv.org/pdf/2402.15627)并假设后台刷盘可在 255 秒内结束；配置三的 1 分钟重启为工程目标假设。

![16384 卡的 ETTR 账：先改 checkpoint 阻塞，再改重启](assets/20-reliability/fig-10.svg)

这张算账表清楚地排定了全栈可靠性工程的投入优先级：

1. **第一步必须先砍 checkpoint 阻塞**：同步写 5 分钟时，光落盘和重算就一口吞掉三成算力（ETTR 跌到 65%）；此时哪怕把检测和重启优化到 0 秒，ETTR 最高也过不了 70%。先把两段式异步写做出来，ETTR 一步跨过 **91.5%** 及格线。
2. **第二步再压重启恢复时间**：阻塞缩到秒级后，重启摊销（4.6%）反超成为头号损失；引入温备机、热更新与并发内存加载把重启压进 1 分钟，ETTR 即可稳步站上 **95%+**。
3. **账外三项别漏盯**：这份一阶账本尚未扣除故障发现延迟（第 5 章）、慢节点隐性降速（第 6 章）以及万卡同步启停引发的机房供电冲击——Llama 3 论文特别提到，数万张卡同时启停会在数据中心配电网上掀起**几十兆瓦（MW）量级的瞬时功率浪涌**[[1]](https://arxiv.org/pdf/2407.21783)。线上实测 ETTR 若显著低于表格估算，八成就是这三项账外损耗在作怪。

## 第 10 章 · 上线前核对清单与自测

前九章按"算频率 → 立 ETTR 账 → 砍落盘 → 快发现 → 揪慢机与 SDC → 自动恢复"的顺序搭起了万卡可靠性防线。上线前逐项对账，并用配套模拟器亲手验证关键公式。

### 核对清单

| 检查项 | 查验手段 | 放行标志 |
|---|---|---|
| 目标规模 MTTF 摸底 | 按卡数与单节点历史失效率估算（第 1 章） | 明确 16K/千卡预期几小时中断一次 |
| MFU 与 ETTR 并报 | 从训练日志统计有效迭代时间 / 墙钟时间（第 2 章） | 每周输出 ETTR 并拆清四项损失占比 |
| checkpoint 间隔量化设定 | 代入 Young/Daly 公式并核对后台刷盘下界（第 3 章） | 随规模与实测 MTTF 动态调整，不沿用小规模步数 |
| 两段式异步写入生效 | 分别测前台拷贝阻塞、后台刷盘与 CPU 内存水位（第 4 章） | 阻塞压在秒级，仅 1 个在途请求，刷盘短于间隔 |
| 恢复读取不打满存储 | 实测全规模重启加载耗时（第 4 章） | 采用去重广播或内存缓存，不打爆共享存储 |
| 挂死可自动发现并定位 | 心跳 + Flight Recorder + NCCL RAS + 快速自检（第 5 章） | 超时自动 dump 调用序号，短检在 10 分钟内筛出坏机 |
| 慢节点常驻监控 | 逐 rank 步时间分位与热力图告警（第 6 章） | 持续慢于中位数的节点自动踢出 |
| SDC 与偶发 NaN 建档 | 记录每次 NaN 的 rank/宿主机 + 支持分组重放（第 7 章） | 同一节点重复异常自动隔离，不盲目跳过 batch |
| 恢复流水线无人值守 | 统计人工介入率与分段恢复耗时（第 8 章） | 90%+ 中断自动恢复，具备温备机与热更新能力 |
| Lemon 节点黑名单机制 | 跨作业记录单机被踢与 Xid 历史（第 8 章） | 反复炸作业的间歇性故障机长期隔离并过 GPU-16 复验 |

### 代码练习

进入 [../20-reliability/](../20-reliability/)，所有模拟器与 10 组单元测试仅需 Python 3.9+ 标准库即可直接运行：

```bash
cd 20-reliability
# 1. 运行全部 10 组单元测试（校验 Young/Daly 公式、含重算更新报酬模型、MTBF 缩放与慢节点模型）
python3 test_reliability.py -v

# 2. 扫描最优 checkpoint 间隔（对比 Young/Daly 最优与过密/过稀间隔下的重算爆炸）
python3 sim_ckpt.py --total-steps 100000 --ckpt-time 600 --mtbf 86400 \
                    --recovery-time 300 --step-time 0.1 --scale 16

# 3. 跑对齐 Llama 3 405B 故障率（16,384 卡、3.09h MTBF）的 50 轮泊松蒙特卡洛仿真
python3 sim_failures.py --llama3

# 4. 对比确定性同步栅栏与带 15% 随机步抖动的慢节点吞吐折损
python3 sim_straggler.py --scan
python3 sim_straggler.py --scan --jitter 0.15
```

建议动手完成三个定量对比实验：

1. **验证第 9 章的三档演进账本**：调用 `sim_ckpt.py` 设 `--scale 16384`、调整单卡 MTBF 使作业 MTBF 为 `6480 s`（1.8 小时），分别将 `--ckpt-time` 与 `--recovery-time` 设为 `(300, 300)`、`(5, 300)`、`(5, 60)`，对照精确更新报酬 ETTR 与一阶手算值（65% / 91.5% / 95.2%）的吻合度。
2. **观察同步写盘压垮万卡作业**：在 `sim_failures.py --llama3` 基础上，尝试把异步阻塞时间改成 300 s 或 600 s 同步写盘（查看 `python3 sim_failures.py --help`），观察 54 天总墙钟时间与 ETTR 如何暴跌。
3. **测试慢节点与抖动耦合**：在 `sim_straggler.py --scan` 中逐步增大 `--jitter`（如 `0.0`、`0.10`、`0.20`），观察即使 0 个永久慢节点时，单纯的随机步抖动本身就会在同步栅栏上吃掉多少吞吐。

### 自测题

1. Llama 3 405B 在 54 天预训练快照里发生了多少次意外中断？其中硬件问题占比多少？
2. 为什么 8 卡上连跑几周不出事的模型，扩到 16,384 卡后每两三小时就会坏一次？写出作业 MTTF 与卡数的关系式。
3. 单次 checkpoint 阻塞 $`\delta`$ 秒、作业 MTTF 为 $`M`$ 秒时，Young 一阶最优间隔与损失各是多少？若将 $`\delta`$ 压缩到原来的 1%，最优间隔与损失各如何变化？
4. 两段式异步 checkpoint 把哪一段耗时移出了关键路径？为什么故障重启后的读取仍然卡在关键路径上？
5. 慢节点从不报 CUDA 错误，为什么能拖慢整座万卡集群？如何将其与正常噪声区分开？
6. 训练每隔几天在不同 batch 上冒出一次随机 NaN，为什么不能只靠跳过该 batch 解决？如何用双阶段分组重放迅速锁定坏机？

### 下一步

到此集群层的网络、通信库、调度与可靠性四大支柱全部落地。从下一篇开始正式迈入大模型工作负载层——给定模型参数量、序列长度与千卡集群，如何把权重、梯度、优化器状态和激活显存精准切分到 TP、PP、DP、ZeRO 与 FP8 中，在显存不爆的前提下压出最高 MFU？请看 [GPU-21｜LLM｜训练并行：TP、PP、DP、ZeRO 与 FP8](./21-train-parallel.md)。

## 参考文献

按正文首次引用顺序编号，资料截至 2026 年 11 月中。

[1] Llama Team, AI @ Meta. The Llama 3 Herd of Models. arXiv 2407.21783 (2024) [arxiv.org/pdf/2407.21783](https://arxiv.org/pdf/2407.21783)

[2] Kokolis et al. Revisiting Reliability in Large-Scale Machine Learning Research Clusters. arXiv 2410.21680 [arxiv.org/pdf/2410.21680](https://arxiv.org/pdf/2410.21680)

[3] Jiang et al. MegaScale: Scaling Large Language Model Training to More Than 10,000 GPUs. NSDI 2024, arXiv 2402.15627 [arxiv.org/pdf/2402.15627](https://arxiv.org/pdf/2402.15627)

[4] Robust LLM Training Infrastructure at ByteDance (ByteRobust). arXiv 2509.16293 (2025) [arxiv.org/pdf/2509.16293](https://arxiv.org/pdf/2509.16293)

[5] PyTorch Tutorials. Asynchronous Saving with Distributed Checkpoint (DCP) [docs.pytorch.org/tutorials/recipes/distributed_async_checkpoint_recipe.html](https://docs.pytorch.org/tutorials/recipes/distributed_async_checkpoint_recipe.html)

[6] Lin et al. Understanding Stragglers in Large Model Training Using What-if Analysis. arXiv 2505.05713 [arxiv.org/pdf/2505.05713](https://arxiv.org/pdf/2505.05713)

[7] Wu et al. FALCON: Pinpointing and Mitigating Stragglers for Large-Scale Hybrid-Parallel Training. arXiv 2410.12588 [arxiv.org/pdf/2410.12588](https://arxiv.org/pdf/2410.12588)

[8] Mohan et al. CheckFreq: Frequent, Fine-Grained DNN Checkpointing. USENIX FAST 2021 [www.usenix.org/system/files/fast21-mohan.pdf](https://www.usenix.org/system/files/fast21-mohan.pdf)

[9] PyTorch. Distributed communication package: torch.distributed [docs.pytorch.org/docs/main/distributed.html](https://docs.pytorch.org/docs/main/distributed.html)

[10] PyTorch Tutorials. Flight Recorder for Debugging Stuck Jobs [docs.pytorch.org/tutorials/unstable/flight_recorder_tutorial.html](https://docs.pytorch.org/tutorials/unstable/flight_recorder_tutorial.html)

[11] NVIDIA. NCCL User Guide: Troubleshooting, RAS [docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/ras.html](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/ras.html)

[12] NVIDIA. DCGM User Guide: DCGM Diagnostics [docs.nvidia.com/datacenter/dcgm/latest/user-guide/dcgm-diagnostics.html](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/dcgm-diagnostics.html)

[13] Dixit et al. Silent Data Corruptions at Scale. arXiv 2102.11245 (2021) [arxiv.org/pdf/2102.11245](https://arxiv.org/pdf/2102.11245)

[14] Hochschild et al. Cores that don't count. HotOS 2021 [sigops.org/s/conferences/hotos/2021/papers/hotos21-s01-hochschild.pdf](https://sigops.org/s/conferences/hotos/2021/papers/hotos21-s01-hochschild.pdf)

---

[在 Colab 里跑本章 CPU 练习](https://colab.research.google.com/github/zyaochen/zero-to-gpu/blob/main/colab/20-reliability.ipynb) · 上一章：[GPU-19｜集群｜Kubernetes 上的 GPU：设备插件与拓扑感知调度](./19-k8s.md) · [目录](./README.md) · 下一章：[GPU-21｜LLM｜训练并行：TP、PP、DP、ZeRO 与 FP8](./21-train-parallel.md)
