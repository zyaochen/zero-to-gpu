# GPU-16｜单机｜单机验收与调优

> **这篇文档解决什么问题**：一台 8 卡 GPU 机器到货或维修返场后，如何用可量化、可重复的标准判定它能不能接入生产作业。多卡作业受制于最慢的卡和最慢的链路，因此单机验收必须逐卡、逐链路检查。本篇基于 NVIDIA 的 DCGM 诊断、`nvidia-smi`、Xid 目录与显存错误管理文档，将单机验收排成从快到慢的六层漏斗——静态体检、DCGM 诊断、单卡微基准、互联测试、满功耗长测，再讲 FAIL 后的归因分流、调优的边界，以及如何用报告和批次基线把验收结果沉淀下来。

**使用方式**：第 1 章确立验收的原则与漏斗顺序；第 2 至 6 章按耗时从短到长展开各层检查；第 7 章用 Xid 与行重映射做故障归因；第 8 章划清验收调优与作弊调参的界线；第 9 章讲结构化报告与批次基线；第 10 章提供核对清单、配套代码练习与自测题。

**代码**：配套模拟器位于 [../16-node-burnin/](../16-node-burnin/)，包含 `sim_burnin.py`、`make_samples.py` 与 `test_burnin.py`，仅依赖 Python 3.9+ 标准库。判定引擎读入各层观测 JSON，按跨代比例口径（BF16 90%、HBM 85%、NVLink/busbw 80%、PCIe 80% 及对齐 NVIDIA Xid 目录的零容忍规则）输出 `PASS`（退出码 `0`）、`FAIL`（退出码 `1`）或 `CONDITIONAL`（退出码 `2`）的整机结论。

**主线位置**：[GPU-00｜索引｜从 0 开始 GPU 优化：路线、章节与练习](./README.md) 建立了时间账 $`T = T_{\text{compute}} + W_{\text{mem}} + W_{\text{host}} + W_{\text{comm}} + W_{\text{idle}}`$。此前各篇分别拆解了账上的每一项，[GPU-15｜单机｜PyTorch 运行时](./15-runtime.md) 处理了运行时开销。本篇在机器上线前把关：一张降频的卡会同时抬高 $`T_{\text{compute}}`$ 和其他卡的等待时间 $`W_{\text{idle}}`$，一条慢链路会抬高 $`W_{\text{comm}}`$。单机验收过关后，多机之间的网络交由 [GPU-17｜集群｜RDMA 网络：InfiniBand、RoCE 与拥塞控制](./17-rdma.md) 处理。

## 导读 · 先给结论

- **最慢的卡决定整机**：环形 all-reduce 按最慢的一跳推进，同步训练每一步都等最慢的卡算完，验收必须看逐卡最小值和卡间极差，而不是整机平均值（第 1 章）。[[1]](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md)
- **先读状态再加负载**：持久模式、ECC 计数、PCIe 代际和宽度、NVLink 在线数、Fabric State 只需几秒就能读清，不该等到数小时压测才暴露低级配置错误（第 2 章）。[[2]](https://docs.nvidia.com/deploy/nvidia-smi/index.html)[[3]](https://docs.nvidia.com/datacenter/tesla/fabric-manager-user-guide/index.html)
- **DCGM 诊断分四级**：8 卡 Hopper 系统上最长的一级（r4）耗时上限 2.25 小时；一级只查软件就绪度，三级起才有压测、`nvbandwidth` 和 `nccl_tests`（第 3 章）。[[4]](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/dcgm-diagnostics.html)
- **单卡既和规格比，也和邻居比**：H100 SXM 标称 1,979 TFLOPS 是稀疏口径，稠密 BF16 峰值是其一半（989 TFLOPS）；同一机箱内只要有一张卡掉速，卡间极差就会立刻越过 5% 的红线（第 4 章）。[[5]](https://www.nvidia.com/en-us/data-center/h100/)
- **互联和每方向 450 GB/s 比**：`nvbandwidth` 的 8×8 点对点矩阵负责把故障定位到具体的卡和链路，`nccl-tests` 的 `busbw` 负责确认整个通信环（第 5 章）。[[6]](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)[[1]](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md)
- **降频不报错**：满功耗长测必须同步采集 `SW Power Cap`、`HW Slowdown` 和 `SW Thermal Slowdown`，只看退出码和日志报错会放过暗中降频的卡（第 6 章）。[[2]](https://docs.nvidia.com/deploy/nvidia-smi/index.html)[[4]](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/dcgm-diagnostics.html)
- **FAIL 按 Xid 与行重映射归因**：Xid 79 往往指向 PCIe 链路而非仅仅是卡本身；显存行重映射要重置 GPU 后才生效，最终是否返修由厂商现场诊断工具判定（第 7 章）。[[7]](https://docs.nvidia.com/deploy/xid-errors/analyzing-xid-catalog.html)[[8]](https://docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/rma-policy-thresholds-for-row-remapping.html)

![单机验收：从快到慢的漏斗，前一层不过就不跑下一层](assets/16-node-burnin/fig-01.svg)

**与系列其他文档的分工**：[GPU-02｜硬件｜性能账本：Roofline、算术强度与三类瓶颈](./02-ledger.md) 解释了矩阵乘为何达不到硬件峰值，构成第 4 章单卡合格线的理论背景；[GPU-09｜系统｜驱动、CUDA 兼容与 Xid](./09-driver.md) 讲清了驱动栈与 Xid 机制，本篇聚焦用 Xid 做上线前归因；[GPU-11｜系统｜PCIe、NUMA 与 GPUDirect](./11-pcie-gdr.md) 与 [GPU-13｜单机｜NVLink 与 NVSwitch](./13-nvlink.md) 分别展开了 PCIe 与 NVLink 架构，本篇将其测量方法落成验收判据；[GPU-14｜单机｜性能分析与 Profiling](./14-profiling.md) 介绍了 DCGM 指标与 Nsight 的使用与冲突；集群级长周期故障与容错见 [GPU-20｜集群｜可靠性与可观测：故障、静默错误与 checkpoint](./20-reliability.md)。

## 第 1 章 · 单机验收要回答什么

前面几篇拆解了单卡计算、显存、机内互联和软件运行时。当一台全新的 8 卡服务器到货，或者一台故障机修完准备重返资源池时，运维和系统工程师面对的是一个最直接的把关问题：这台机器能不能接生产作业。单机验收的目的，就是把这个笼统的问题拆成一组可测量、可自动判决、可跨机器对比的检查。

### 一块慢卡拖慢整台机器

多卡分布式训练每一步都要在同步点汇聚。在 GPU-13 分析过的环形 all-reduce 中，每一步传输的完成时间由最慢的那一跳决定[[1]](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md)；数据并行里的反向传播与梯度同步同样如此，7 张跑得飞快的卡必须空转等待第 8 张卡算完。因此，一台 8 卡机器的有效吞吐取决于最差的那张卡和最差的那条链路，整机平均值对生产作业毫无意义。

实践中经常出现一种失误：验收脚本只汇总 8 卡的平均 TFLOPS，结果整机顺利过关，上线后训练步时间却比同批机器慢出一截。原因很简单——一张因为散热或供电而降频 15% 的卡，摊进 8 卡平均值里只拉低了不到 2%，完全被噪声掩盖；但进入同步训练后，这 15% 的减速会实打实地放大到整机每一步的墙钟时间上。

这一物理事实确立了单机验收的两条基本原则：

1. **逐卡、逐链路记录，看下界和离散度**：永远盯住 8 张卡的最小值与卡间极差，同时检查点对点矩阵里的最慢路径，不拿平均值做决策。
2. **明确的三态结论与处置流**：判定输出只有 `PASS`（放行）、`FAIL`（拒收）以及介于两者之间的 `CONDITIONAL`（附条件待复核，例如压测时长未满或结温逼近余量区，必须走补测或排查散热，绝不模糊放行）。

### 从快到慢的漏斗

批量交付几十上百台机器时，时间就是成本。如果上来就对每台机器跑 24 小时满功耗压测，结果跑了半天才发现驱动没开持久模式或 PCIe 降成了 Gen4 x8，浪费的不仅是机时，还有排障人力。合理的做法是把验收排成从快到慢的漏斗：

- **第 1 层 · 静态体检（数秒）**：纯只读状态检查，立刻挡掉驱动版本不对、持久模式未开、PCIe 降速降宽、NVLink 离线和 Fabric Manager 未就绪等配置缺陷（第 2 章）。
- **第 2 层 · DCGM 诊断（秒级至 2.25 小时）**：用 NVIDIA 官方插件套组做标准化健康检查，从软件环境一路查到显存、互联和功耗瞬变（第 3 章）。[[4]](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/dcgm-diagnostics.html)
- **第 3 层 · 单卡微基准（数分钟）**：用稠密 BF16 GEMM 和显存带宽测试给每张卡打分，既对照硬件规格比例线，也对照同机其他 7 张卡的极差（第 4 章）。
- **第 4 层 · 互联测试（数分钟）**：先跑 `nvbandwidth` 点对点矩阵把慢链路定位到具体卡和通道，再跑 `nccl-tests` 验证整机 all-reduce 总线带宽（第 5 章）。
- **第 5 层 · 满功耗长测（≥ 24 小时）**：把整机推向 TDP 长时间运行，在稳态热平衡与电流波动下暴露隐性降频、供电不足和高温显存错误（第 6 章）。

前一层不过，就立刻止损、按第 7 章的 Xid 与显存错误规则归因修复；修完后必须重新从第一层静态体检开始跑，不能跳层放行。

![按耗时从短到长排：先排掉便宜的问题](assets/16-node-burnin/fig-02.svg)

## 第 2 章 · 静态体检：几秒钟排掉配置问题

机房里大量看似"性能不达标"的工单，根源其实只是部署配置偏差：驱动与固件版本错配、持久模式没开、PCIe 协商降代、NVLink 少了一条或者 Fabric Manager 注册失败。这些缺陷完全不需要跑任何计算负载，用只读命令几秒钟就能查个底朝天。

### 六项必查的只读状态

不要只用 `nvidia-smi` 看 8 张卡能不能列出来。一张卡即便 PCIe 降成了 Gen3 x8、少了几条 NVLink 甚至 Fabric 注册失败，它依然会在 `nvidia-smi` 列表里安安静静地显示出来，但一旦跑起分布式任务就会拖垮整机。开机静态体检必须逐卡核对以下六项：

- **持久模式（Persistence Mode）**：打开后，即使当前没有任何 CUDA 客户端连接，NVIDIA 驱动仍保持加载常驻内存[[2]](https://docs.nvidia.com/deploy/nvidia-smi/index.html)，消除每次拉起训练或推理进程时的驱动初始化延迟。`nvidia-smi -q` 中每张卡都必须为 `Enabled`。
- **ECC 错误计数**：`nvidia-smi -q` 将 ECC 计数分为两类——`Volatile` 记录自上次驱动加载以来的错误，重启清零；`Aggregate` 永久保存在板载存储中，反映整张卡整个生命周期的累计错误[[2]](https://docs.nvidia.com/deploy/nvidia-smi/index.html)。新到货机器的两类计数都应当为零；维修返场的机器则必须严查 `Aggregate` 中的不可纠正（Uncorrectable / Double-Bit）错误。
- **显存行重映射（Remapped Rows）**：HBM 每个 bank 都预留了硬件备用行，当某一行出现故障时，硬件会将其重映射到备用行；这一动作只有在 GPU 重置后才会生效，并且永久生效[[9]](https://docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/row-remapping.html)。如果体检时看到 `Remapping Pending` 为 `Yes`，说明存在待生效的错误行[[10]](https://docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/error-recovery-and-response-flags.html)，必须先执行 GPU 重置并复查重映射结果，再决定是否放行。
- **PCIe 链路代际与宽度**：在 `nvidia-smi -q` 的 `GPU Link Info` 中核对 `Link Generation` 与 `Link Width` 的 `Current` 值是否严格等于 `Max`[[2]](https://docs.nvidia.com/deploy/nvidia-smi/index.html)（例如 H100 SXM 应为 Gen5 x16）。哪怕只降了一代或宽度减半，主机与 GPU 间的拷贝和跨机 RDMA 路径都会掉速（详见 GPU-11）。
- **拓扑矩阵与 NVLink 在线状态**：运行 `nvidia-smi topo -m` 确认任意两张 GPU 之间都显示 `NV#` 而非 `PIX`/`SYS`，再用 `nvidia-smi nvlink -s` 检查每一条物理 NVLink 都处于 `Active` 状态且速率一致（详见 GPU-13 第 4 章）。
- **Fabric Manager 注册状态**：带 NVSwitch 的 8 卡整机上，每张卡的 `Fabric State` 必须为 `Completed` 且 `Status` 为 `Success`[[3]](https://docs.nvidia.com/datacenter/tesla/fabric-manager-user-guide/index.html)。一旦某张卡注册失败，它会丧失 NVLink 点对点通信能力[[3]](https://docs.nvidia.com/datacenter/tesla/fabric-manager-user-guide/index.html)，在后续通信里静默回退到 PCIe。

### 写成只读探针，开机即查

把上述检查写成开机只读脚本，与机型期望基线自动比对，几秒钟就能筛出全部配置与物理连接问题：

```bash
# 1. 逐卡采集持久模式、PCIe 当前/最大规格、不可纠正 ECC 累计与行重映射状态
nvidia-smi --query-gpu=index,persistence_mode,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max,ecc.errors.uncorrected.aggregate.total,remapped_rows.pending,remapped_rows.failure \
  --format=csv,noheader

# 2. 核对卡间拓扑、每条 NVLink 速率及 NVSwitch Fabric 注册状态
nvidia-smi topo -m
nvidia-smi nvlink -s
nvidia-smi -q -d FABRIC | grep -E "GPU |State|Status"
```

DCGM 的一级诊断（`dcgmi diag -r 1`）同样覆盖了软件库版本、待退休页、PCIe 与 NVLink 接口等基础静态项[[4]](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/dcgm-diagnostics.html)，可以作为脚本之后的标准就绪门禁。静态体检有一项与机型规格不符，就先修驱动、重启 Fabric Manager 或排查主板/线缆，全部归零后再进入下一层。

![静态体检：只读状态，几秒钟排掉配置问题](assets/16-node-burnin/fig-03.svg)

## 第 3 章 · DCGM 诊断：四个级别各管什么

静态体检只读寄存器和驱动状态，不会给 GPU 施加真实压力。漏斗的第二层交给 NVIDIA 官方的 DCGM 诊断工具（`dcgmi diag`）：它按四个级别组织了一组插件，从数秒级的软件环境校验一直延伸到两小时以上的显存遍历与功耗脉冲测试。

### 四个级别的定位与耗时

DCGM 官方文档对四个级别的使用场景划分得非常清楚：一级用于作业启动前的快速就绪检查，二级用于作业异常退出后的收尾体检，三级和四级则由管理员在上线验收或事后深度排障时运行[[4]](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/dcgm-diagnostics.html)。以下是在 8 卡 Hopper 系统上测得的耗时上限及包含的插件列表[[4]](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/dcgm-diagnostics.html)：

| 级别 | 8 卡 Hopper 耗时上限 | 包含的插件 | 典型用途 |
|---|---|---|---|
| `r1`（Short） | 2.5 秒 | `software` | 调度前就绪探针（Prolog） |
| `r2`（Medium） | 10.5 分钟 | `software`、`pcie`、`memory`、`memory_bandwidth` | 作业失败后收尾排查（Epilog） |
| `r3`（Long） | 35 分钟 | 以上，加 `diagnostic`、`targeted_stress`、`targeted_power`、`nvbandwidth`、`nccl_tests` | 新机/返场机标准验收 |
| `r4`（Extra Long） | 2.25 小时 | 以上，加 `memtest`、`pulse` | 深度烧机与电源/显存排障 |

常见的一个踩坑是新机上架时图省事只跑 `r1` 通过就放行。`r1` 只跑 `software` 插件，根本不加计算和显存负载，既查不出满功耗降频，也查不出高压下的显存翻转或 NVLink 降速。生产验收至少要跑 `r3`，对新批次首检或返修机应跑满 `r4`；日常排查单项故障时，也可以用 `-r` 指定单个或多个插件组合：

```bash
# 新机标准验收（三级，8 卡 Hopper 耗时上限 35 分钟，以 JSON 落盘便于引擎解析）
dcgmi diag -r 3 -j > dcgm_r3.json

# 深度压测验收（四级，含 memtest 与 pulse，上限 2.25 小时）
dcgmi diag -r 4 -j > dcgm_r4.json

# 针对性复测：只重跑 PCIe 与 Diagnostic 插件
dcgmi diag -r "pcie,diagnostic"
```

表里的插件正好串联起后续三章：`memory_bandwidth` 测每张卡读写本地 HBM 的速率（第 4 章），`pcie` 检查点对点传输正确性及写入时的错误与重传（第 5 章），`nvbandwidth` 与 `nccl_tests` 覆盖机内互联（第 5 章），`targeted_power`、`targeted_stress`、`pulse` 与 `memtest` 则是第 6 章满功耗压测的核心工具[[4]](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/dcgm-diagnostics.html)。

![DCGM 诊断四级：一级只查软件，三级起才有压测](assets/16-node-burnin/fig-04.svg)

### 判定边界：它能抓什么，不负责什么

只要压测类插件在运行期间捕捉到不可恢复的显存错误、温度越限或 Xid 异常，DCGM 就会直接判该插件失败[[4]](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/dcgm-diagnostics.html)。整体来看，整套诊断覆盖了待退休页、PCIe 与 NVLink 接口、显存单元、计算引擎、PCIe 重传计数、拓扑限制、驱动权限以及 cgroups 配置检查[[4]](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/dcgm-diagnostics.html)。

同样重要的是看清官方文档明确划出的边界：DCGM 诊断**不提供全面的底层硬件诊断，不主动修复问题，不替代厂商的现场诊断工具（Field Diagnostics）**，也不直接走 RMA 返修流程[[4]](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/dcgm-diagnostics.html)。因此，工程上要把 DCGM 当作筛查器——一旦报出硬件类 FAIL，先按失败插件名与卡号做定向复测，确认不是配置或驱动问题后，再交给厂商现场诊断工具出返修凭据（第 7 章）。

## 第 4 章 · 单卡微基准：和规格比，也和邻居比

DCGM 通过只说明卡没有明显坏掉，却不代表每张卡都能跑出应有的算力和带宽。单卡微基准用大规模稠密矩阵乘和显存拷贝给每张卡独立打分，再把同机 8 张卡横向对比，专门揪出"不报错但跑得慢"的亚健康卡。

### 两把尺子：硬件规格与同机邻居

第一把尺子是硬件规格。查阅 H100 SXM 产品规格表时，一个高频失误是把标称的 1,979 TFLOPS 直接拿来当稠密矩阵乘的分母——结果实测出 900 TFLOPS 时误以为整批机器只有峰值的四成多。实际上，产品页在 1,979 旁边加了星号注明那是开启 2:4 结构化稀疏后的理论峰值[[5]](https://www.nvidia.com/en-us/data-center/h100/)；大模型训练与推理常规的稠密 BF16 GEMM 峰值是其一半，即 **989 TFLOPS**。显存方面，H100 SXM 配备 80 GB HBM3，标称带宽为 **3.35 TB/s**[[5]](https://www.nvidia.com/en-us/data-center/h100/)。受指令发射、功耗墙与内存控制器效率制约，实测微基准不可能贴齐理论峰值（原因见 GPU-02），因此验收时通常取标称峰值的固定比例作为跨代稳定的合格线，并在报告中写明稠密口径。

第二把尺子是同一机箱里的另外 7 张卡。同型号、同批次、同风道条件下的 8 张卡理应跑出高度一致的成绩。如果某张卡虽然勉强高于规格比例线，却明显落后于同机邻居，多半已经出现了局部散热不良、供电偏弱或隐性降频。配套代码 [../16-node-burnin/sim_burnin.py](../16-node-burnin/sim_burnin.py) 用**卡间极差**度量这种离散度：

$$\text{spread} = \frac{\max_i x_i - \min_i x_i}{\bar{x}} \le 5.0\%$$

其中 $`x_i`$ 为第 $`i`$ 张卡的实测 BF16 TFLOPS，$`\bar{x}`$ 为 8 卡均值。下表汇总了配套判定引擎采用的跨代比例合格线及其在 H100 SXM 上的具体数值（这些比例属于仓库工程约定，NVIDIA 并未规定统一的验收百分比）：

| 检查项 | H100 SXM 规格（稠密） | 跨代比例口径 | H100 SXM 合格线 |
|---|---|---|---|
| BF16 稠密 GEMM | 989 TFLOPS（稀疏为 1,979） | `specs.bf16_tflops × 0.90` | $`\ge 890.1\text{ TFLOPS}`$ |
| HBM 带宽 | 3.35 TB/s | `specs.hbm_bw_tbs × 0.85` | $`\ge 2.85\text{ TB/s}`$ |
| HBM 可用容量 | 80 GB | `specs.hbm_gb × 0.98` | $`\ge 78.4\text{ GB}`$ |
| 卡间极差（BF16） | — | 全机型统一 | $`\le 5.0\%`$ |

按比例口径写判定规则有一个显而易见的工程好处：当集群从 A100 升级到 H100、再演进到 B200 时，只需切换机型规格表，合格线自动跟随缩放，无需硬编码每代卡的绝对数字。

![样例 fail_gpu5_slow：单张慢卡同时触犯规格下限与卡间极差红线](assets/16-node-burnin/fig-05.svg)

### 实跑样例：一张慢卡触发双重告警

在配套目录 [../16-node-burnin/](../16-node-burnin/) 下运行 `sim_burnin.py`，对比健康机 `healthy_pass.json` 与单卡偏慢样例 `fail_gpu5_slow.json` 的判定输出：

```bash
$ python3 sim_burnin.py report samples/healthy_pass.json; echo "exit=$?"
机型 H100-SXM  结论 PASS  FAIL 0  WARN 0
  [PASS       ] BF16 TFLOPS 卡间极差     实测 1.1%                 要求 <= 5.0%
exit=0

$ python3 sim_burnin.py report samples/fail_gpu5_slow.json; echo "exit=$?"
机型 H100-SXM  结论 FAIL  FAIL 2  WARN 0
  [FAIL       ] GPU5 BF16 TFLOPS     实测 850.0                要求 >= 890
  [FAIL       ] BF16 TFLOPS 卡间极差     实测 7.7%                 要求 <= 5.0%
exit=1
```

健康机的 8 卡极差仅为 `1.1%`，整机返回 `PASS`（退出码 `0`）。而在 `fail_gpu5_slow.json` 中，仅 GPU5 一张卡掉到 `850.0 TFLOPS`，不仅本身低于 `890` TFLOPS 的九成线，还将整机卡间极差拉升到 `7.7%`（超过 `5.0%` 上限），触发两项 `FAIL`、整机拒收（退出码 `1`）。两项同时报警把问题精确收敛到了 GPU5 这一张卡上，接下来只需针对 GPU5 核查时钟、结温和降频原因（第 6 章）。

## 第 5 章 · 互联：逐条链路测，再测集合通信

8 张卡各自跑分都过关，多卡训练依然可能卡在机内通信上。GPU-13 详细剖析了 NVLink 4、NVSwitch 架构及带宽度量公式，本篇把这些工具落地为两步互联验收：先测 8×8 点对点矩阵把问题定位到具体的卡和路径，再测整机 all-reduce 总线带宽确认集合通信环路没有短板。

### 点对点矩阵：先把慢链路揪出来

H100 的第四代 NVLink 标称总带宽为 900 GB/s[[6]](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)，注意这是**双向合计**，单向带宽上限为 **450 GB/s**。使用 NVIDIA 的 `nvbandwidth` 工具加上 `-p device_to_device` 参数，可以只测卡间拷贝[[11]](https://github.com/NVIDIA/nvbandwidth)，输出一张 8×8 的带宽矩阵。

读这张矩阵有三个诀窍：

1. **盯最小值**：整个矩阵中最低的那一格决定最差路径。
2. **看整行或整列**：如果某一行或某一列整体偏低，故障几乎肯定出在对应的那张 GPU 卡（或其插槽/NVLink 端口群）上；如果只有个别格子偏低，则指向特定路径或 NVSwitch 端口。
3. **辨别退回 PCIe 的特征**：在 NVSwitch 整机上，如果某张卡的 Fabric Manager 注册失败，它会失去 NVLink 点对点能力[[3]](https://docs.nvidia.com/datacenter/tesla/fabric-manager-user-guide/index.html)，点对点矩阵里它所在的那一行不会是"略低一点"（比如 320 GB/s），而是断崖式跌落到 PCIe 的水平（约 50 GB/s）。

同时不要忘了，速度与正确性要分开核验：DCGM 的 `pcie` 插件除了看传输吞吐，还会校验点对点读写的数据正确性以及 PCIe 重传计数[[4]](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/dcgm-diagnostics.html)，而 PCIe Gen5 x16 编码后的单向理论值为 63.0 GB/s，仓库约定其合格线为 80%（$`50.4\text{ GB/s}`$）。

![样例 fail_link_xid：一条慢链路拖住整个环](assets/16-node-burnin/fig-06.svg)

### all-reduce 的总线带宽：确认整个通信环

点对点全绿之后，再用 `nccl-tests` 测整机集合通信。按照 `nccl-tests` 的性能文档，算法带宽 $`\text{algbw} = S / t`$ 与总线带宽 $`\text{busbw}`$ 之间满足[[1]](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md)：

$$\text{busbw} = \text{algbw} \times \frac{2(n - 1)}{n}$$

其中 $`n`$ 为参与通信的 GPU 数量。$`\text{busbw}`$ 剥离了卡数带来的算法流量放大系数，直接反映底层硬件链路的瓶颈速率[[1]](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md)，因此可以直接与 450 GB/s 的单向 NVLink 带宽对比。

工程上切忌只跑 all-reduce 而不看点对点矩阵：all-reduce 只给出整个环的一个汇总数字，一旦偏低，最慢的那一跳被摊在总时间里，你根本无从判断是哪张卡或哪条链路出了问题。正确顺序是先用点对点矩阵定位，再用 all-reduce 确认整机协同。DCGM 的 `r3`/`r4` 已经内置了 `nvbandwidth` 与 `nccl_tests` 插件[[4]](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/dcgm-diagnostics.html)，需要看不同消息大小的分段曲线时再单独执行 `nccl-tests`。

配套判定引擎对 NVLink 点对点单向带宽和 all-reduce `busbw` 均设 `PASS` 线为单向标称值的 80%（$`360\text{ GB/s}`$；其中 P2P `337.5–360 GB/s`、busbw `315–360 GB/s` 为 `WARN`，低于下限为 `FAIL`）。观察 `fail_link_xid.json` 的判定输出，可以看到单条慢链路如何把整个环拉下水：

```bash
$ python3 sim_burnin.py report samples/fail_link_xid.json; echo "exit=$?"
机型 H100-SXM  结论 FAIL  FAIL 3  WARN 0
  [PASS       ] BF16 TFLOPS 卡间极差     实测 1.1%                 要求 <= 5.0%
  [FAIL       ] GPU2 NVLink P2P 单向   实测 320.0 GB/s           要求 >= 360 GB/s
  [FAIL       ] all-reduce busbw（单向容纳线） 实测 300.0 GB/s           要求 >= 360 GB/s
  [FAIL       ] 致命 Xid               实测 [79]                 要求 0（处置: 79: RESTART_BM, CONTACT_SUPPORT (GPU fallen off PCIe bus)）
exit=1
```

8 张卡的单卡算力极差只有 `1.1%`（全员正常），但 GPU2 的 NVLink P2P 单向带宽跌到 `320.0 GB/s`，紧接着把整机 all-reduce `busbw` 拖到 `300.0 GB/s`，叠加内核里捕捉到的致命 Xid 79，引擎直接输出 `FAIL`。

## 第 6 章 · 压测：在满功耗下跑够时间

单卡微基准与互联测试每项只持续几分钟，机箱连热平衡都还没建立起来。真正折磨生产集群的隐患——风道设计缺陷导致的慢热降频、电源模块扛不住同步前向/反向切换时的电流尖峰、HBM 在持续高温下的位翻转——只有在满功耗、长时间运行后才会浮出水面。

### 五类 DCGM 压测插件的分工

DCGM 的 `r3`/`r4` 把不同类型的物理压力拆到了五个插件里，各自瞄准一类硬件薄弱点[[4]](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/dcgm-diagnostics.html)：

| 插件 | 压力方式 | 主要暴露的问题 |
|---|---|---|
| `targeted_power` | 将功耗推向目标值（默认为 `TDP - 1`）并全程维持；低于目标功耗 75% 判失败 | 供电能力不足、风道散热瓶颈、异常功耗墙 |
| `targeted_stress` | 持续排队矩阵运算，动态调节负载以逼近目标性能 | 持续高载下的稳态降频与算力衰减 |
| `diagnostic` | 大矩阵乘的同时向显存各地址写入校验数据并读回比对 | 满载下的计算单元与显存数据静默错误 |
| `pulse` | 制造剧烈的功耗阶跃波动，拉出瞬间电流尖峰 | 电源（PSU）与主板供电电路的瞬态响应能力 |
| `memtest` | 以多种比特翻转模式遍历读写显存（类似 CPU 侧的 `memtest86`） | 显存颗粒与存储单元的底层硬件故障 |

在任一压测插件运行期间，只要出现不可恢复的显存错误、温度越过硬件上限或触发 Xid，DCGM 均直接判失败[[4]](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/dcgm-diagnostics.html)。

![压测：在满功耗下跑够时间，同时采降频原因](assets/16-node-burnin/fig-07.svg)

### 降频不报错：同步采集时钟与降频原因

长测中最隐蔽的陷阱是**只看压测程序有没有报错退出**。GPU 在过热或遭遇供电异常时会主动降频自保——测试脚本不会崩溃，也不会往日志里抛异常，只是悄悄变慢。如果验收不盯时钟和降频标志，这台卡就会带着暗伤混进生产集群。

压测全程必须按秒采样 `nvidia-smi -q` 中的 `Clocks Event Reasons`（旧版称 `Clocks Throttle Reasons`），重点区分三个标志[[2]](https://docs.nvidia.com/deploy/nvidia-smi/index.html)：

- **`SW Power Cap`**：功耗触及设定的功率上限，软件将核心时钟压在请求值以下。满载矩阵乘时偶尔触发属于正常的功率包络调节。
- **`HW Slowdown`**：硬件级保护触发（如严重过温、供电欠压或外部降频信号），核心时钟会被强行砍到一半甚至更低。验收中只要出现，必须追查散热与供电，绝不能放行。
- **`SW Thermal Slowdown`**：GPU 结温超过最高工作温度阈值，软件被迫压低时钟。同样属于硬性散热缺陷信号。

配套代码对 burn-in 长测的工程约定是：**压测时长不少于 24 小时**（不足 24 小时给 `WARN`），期间掉卡次数、ECC 双位错误数、异常降频事件数与 NCCL 通信失败数必须全为零；结温阈值方面，$`\ge 83^\circ\text{C}`$ 判 `FAIL`，$`78\text{–}83^\circ\text{C}`$ 落入余量区判 `WARN`（具体机型上限应以厂商规格书为准）。一旦压测途中因为修复问题中断，修完后必须重跑完整的 24 小时周期，不能只补跑剩余小时数。

## 第 7 章 · FAIL 之后：按 Xid 和显存错误归因

漏斗拦下一台 FAIL 的机器只是前半步，后半步是迅速判断究竟该重启重置、排查驱动、换线缆/转接卡，还是直接走厂商返修（RMA）。Linux 内核日志里的 Xid 编号与 `nvidia-smi` 里的显存行重映射记录，提供了最直接的归因线索。

### 用 Xid 目录分流：硬件致命 vs 软件排查

NVIDIA 的 Xid 目录为每个错误编号给出了原因说明与推荐处置动作[[7]](https://docs.nvidia.com/deploy/xid-errors/analyzing-xid-catalog.html)。下表整理了单机验收中最常遇到的几类 Xid 及配套引擎 [../16-node-burnin/sim_burnin.py](../16-node-burnin/sim_burnin.py) 中与目录严格对齐的分级规则：

| Xid | 含义 | Xid 目录建议处置 | 验收分级与动作 |
|---|---|---|---|
| `48` | 双位 ECC 错误（不可纠正显存错误） | `WORKFLOW_XID_48` | **致命（FAIL）**：拒收，排查显存与行重映射 |
| `64` | 显存行重映射失败（备用行耗尽或硬件异常） | `RESET_GPU`、`CONTACT_SUPPORT` | **致命（FAIL）**：拒收，联系厂商走现场诊断 |
| `74` | 到对端 GPU 或 NVSwitch 的 NVLink 连接出错 | `WORKFLOW_NVLINK_ERR`、`CONTACT_SUPPORT` | **致命（FAIL）**：两端同查，复测互联矩阵 |
| `79` | GPU 从 PCIe 总线上掉线 | `RESTART_BM`、`CONTACT_SUPPORT` | **致命（FAIL）**：拒收，重点查 PCIe 链路/供电 |
| `95` | 未被隔离的不可纠正显存错误 | `RESET_GPU` | **致命（FAIL）**：拒收，排查显存并防复发 |
| `63` | 显存行重映射事件 | `IGNORE` | **告警（WARN）**：记录并核查累计重映射计数 |
| `94` | 已被隔离的显存错误 | `RESTART_APP` | **告警（WARN）**：记录并观察是否反复出现 |
| `119`、`120` | GSP RPC 超时 / GSP 固件错误 | `RESET_GPU`、`INVESTIGATE_SW` | **告警（WARN）**：重置后复测，排查驱动与固件版本 |

两条现场归因经验格外关键。其一，**Xid 79 不一定坏在 GPU 卡本身**：目录明确指出它常由 PCIe 链路上的硬件故障引发[[7]](https://docs.nvidia.com/deploy/xid-errors/analyzing-xid-catalog.html)，因此不能一见 79 就盲目换卡，还要同步排查 Riser 转接卡、线缆、主板插槽和供电排线。其二，**Xid 74 必须两端同查**：当一张卡或 NVSwitch 端口出故障时，与它直连的健康对端卡也会同步报出 Xid 74[[7]](https://docs.nvidia.com/deploy/xid-errors/analyzing-xid-catalog.html)，单看日志里谁报错就换谁很容易换错卡。此外，配套代码将 `48 / 64 / 74 / 79 / 95` 划为零容忍致命项（`FAIL`），将 `13 / 31 / 43 / 45 / 63 / 92 / 94 / 119 / 120` 划为告警项（`WARN`），与 `09-driver/sim_xid.py` 及 NVIDIA 官方目录保持一致：例如 `119/120` 优先重置 GPU 并排查软件，不直接误判返修，而 `74` 作为物理互联错误直接拦截拒收。由于目录建议会随驱动代际微调，最终定级仍应以当前驱动版本对应的官方目录原文为准。

![FAIL 之后：按 Xid 目录的建议处理分流](assets/16-node-burnin/fig-08.svg)

### 显存错误：行重映射与返修门槛

当显存出现错误触发行重映射时，很多工程师容易掉进一个坑：看到某张卡报了 Xid 95 或出现不可纠正错误，顺手做一次 GPU 重置，发现重跑 DCGM 竟然通过了，便放行上线——结果跑了几天又炸掉。原因在于，GPU 重置只是让 `pending` 状态的行重映射生效、用硬件备用行把坏行遮盖起来[[9]](https://docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/row-remapping.html)[[10]](https://docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/error-recovery-and-response-flags.html)，并没有治好正在持续退化的显存颗粒。正确的做法是完整记录每次 Xid 与 `Remapped Rows` 累计值，同一张卡在验收期内重复报错就必须拒收。

至于一张卡究竟有没有达到返修（RMA）门槛，决定权不在 DCGM，而在 NVIDIA 的现场诊断工具（Field Diagnostics）[[8]](https://docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/rma-policy-thresholds-for-row-remapping.html)[[4]](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/dcgm-diagnostics.html)。官方显存管理文档明确列出了触发返修评估的行重映射门槛，例如：单个 bank 因不可纠正错误已重映射 8 行后再次重映射失败，或者整张卡因不可纠正错误累计重映射达到 512 次[[8]](https://docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/rma-policy-thresholds-for-row-remapping.html)。验收发现显存持续出错或触及上述红线时，应立即移交厂商现场诊断工具出据报告并走 RMA。

## 第 8 章 · 调优的边界：让测量可重复，不为过线而调

单机验收里的"调优"与业务训练调优有着本质区别。业务调优是想办法压榨硬件让特定模型跑得更快；而验收调优只允许做两件事：**把机器恢复到出厂应有的规范状态**，以及**消除测试环境噪声让测量结果可重复**。任何为了帮某台机器勉强过线而私自改参数的动作，本质上都是在欺骗后面的生产调度器。

### 哪些调整属于验收，哪些越了界

属于合理验收范畴的动作只有三类：

- **统一开启持久模式**：让驱动在无客户端时保持常驻[[2]](https://docs.nvidia.com/deploy/nvidia-smi/index.html)，既对齐生产环境配置，又避免冷启动延迟干扰微基准读数。
- **短时锁频用于定位与对比**：从 Volta 架构起，`nvidia-smi --lock-gpu-clocks=MIN,MAX`（简写 `-lgc`，需 root 权限）可以把 GPU 时钟锁在固定区间[[2]](https://docs.nvidia.com/deploy/nvidia-smi/index.html)。在对比两张卡的底层硬件一致性、或者对比更换散热硅脂前后的差异时，锁频能干净地剥离动态 boost 带来的抖动。但**放行用的正式成绩必须在生产使用的默认时钟策略下测出**——锁频测出 8 张整齐的分数就直接放行，只会掩盖某张卡在动态满载下过热降频的真问题，上线后极差立刻原形毕露。
- **修复静态配置偏差**：把第 2 章查出的驱动版本偏差、持久模式未开、Fabric Manager 未启动等拉回出厂基线，属于归位而非作弊。

![调优的边界：恢复出厂状态，让测量可重复](assets/16-node-burnin/fig-09.svg)

相反，为了帮一张偏慢的卡过线而单独拉高它的功耗上限、调高风扇/温度告警阈值，或者单机放宽合格线，都属于越界操作：这会让这张卡处于和同机其他卡不同的物理工况下，验收分数不再代表上线后的真实表现。如果确实因为机型或驱动特性需要调整合格线，必须对整批机器统一修改，写清依据并在基线档案中留痕（第 9 章）。

此外还要留意监控工具之间的采集冲突：DCGM 在开启硬件性能分析（Profiling）指标采集时，会与 Nsight Systems、Nsight Compute 等开发者剖析工具争抢硬件计数器而冲突[[12]](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/feature-overview.html)。验收排障需要用 Nsight 抓单卡细节时，应先暂停 DCGM 的性能分析采集（参见 GPU-14 第 8 章），查完后再恢复。

## 第 9 章 · 报告与基线：让每台机器可比

验收不是跑完命令看一眼屏幕就结束的。单台机器需要留下一份半年后仍能回溯的电子档案；批量交付几百台机器时，所有报告更要能聚合统计，用来识别整批次的系统性劣化。

### 结构化报告与三态退出码

配套判定引擎 [../16-node-burnin/sim_burnin.py](../16-node-burnin/sim_burnin.py) 示范了标准化的自动化验收流水线：每一层检查各自产出一份 JSON 观测记录，汇总后交由引擎逐条比对实测值、要求与等级（`PASS` / `WARN` / `FAIL`），再按三条硬规则聚合整机结论：

- 任一项为 `FAIL` → 整机 **`FAIL`**（拒收，进程退出码 **`1`**）。
- 无 `FAIL` 但存在至少一项 `WARN` → 整机 **`CONDITIONAL`**（附条件/待复核，进程退出码 **`2`**）。
- 全部项目为 `PASS` → 整机 **`PASS`**（放行，进程退出码 **`0`**）。

以 `warn_temp_short_burn.json` 为例，整机没有任何硬性故障，但 GPU0 结温落在了 `78–83°C` 余量区，且 burn-in 只跑了 12 小时：

```bash
$ python3 sim_burnin.py report samples/warn_temp_short_burn.json; echo "exit=$?"
机型 H100-SXM  结论 CONDITIONAL  FAIL 0  WARN 2
  [PASS       ] BF16 TFLOPS 卡间极差     实测 1.1%                 要求 <= 5.0%
  [WARN       ] GPU0 结温              实测 80°C                 要求 < 78°C（余量区）
  [WARN       ] burn-in 时长           实测 12.0h                要求 >= 24h
exit=2
```

三种退出码（`0` / `1` / `2`）让上游编排系统无需正则解析文本即可分流：退出码 `0` 自动入池，退出码 `1` 自动打标隔离并建维修单，退出码 `2` 进入人工复核或自动触发补跑 24 小时压测与散热巡检。

![整机结论：任一 FAIL 即 FAIL，有 WARN 是 CONDITIONAL](assets/16-node-burnin/fig-10.svg)

### 批次基线与档案完整性

只存一个整机 `PASS` 结论而不保留逐卡原始读数，是后期运维最大的后悔药——半年后这台机器上的训练任务变慢，你翻开验收记录只看到两个字"通过"，根本分不清是机器原本就在合格线边缘、还是运行半年后发生了硬件老化。

完整的验收档案必须同时存下**逐卡/逐链路实测值**与**测量条件元数据**（驱动版本、VBIOS/固件版本、时钟设置、DCGM 及微基准工具版本与参数）。当整批机器陆续上架时，把同批次健康机器的逐卡成绩汇总成分布，得到**批次基线**。比起静态的 90%/85%/80% 比例线，批次基线往往更灵敏：一台机器即便高于比例线，只要显著落在同批次分布的下沿，就值得提前排查；返修回来的机器既和批次基线比，也和自己返修前的历史档案比，才能确认故障是否彻底根除。一旦驱动大版本、固件或测试工具发生变化，旧基线不再直接可比，必须重新采样建档。

## 第 10 章 · 验收核对清单与自测

前九章按漏斗顺序走完了单机验收的全流程：从逐卡看极差的原则出发，依次经静态体检、DCGM 四级诊断、单卡微基准、机内互联与 24 小时满功耗压测，再用 Xid 与行重映射完成归因、划清调优边界并落盘基线。下面将全篇浓缩为上线核对清单、配套代码实验和自测题。

### 核对清单

| 检查项 | 查验手段 | 放行标志 |
|---|---|---|
| 配置与硬件规格一致 | `nvidia-smi -q`：持久模式、PCIe 代际与宽度（第 2 章） | 8 卡全为 Enabled，PCIe 当前值等于最大值 |
| 互联拓扑与 Fabric 就绪 | `topo -m`、`nvlink -s`、Fabric State（第 2 章） | 全为 `NV#`，链路全在线，`Completed / Success` |
| 显存无历史硬伤 | ECC `Aggregate`、Remapped Rows、`pending`（第 2、7 章） | 不可纠正计数为零，无 `pending` 与重映射失败 |
| DCGM 诊断通过 | `dcgmi diag -r 3` 或 `-r 4`（第 3 章） | 全部插件 Pass，无不可恢复错误或 Xid |
| 单卡算力与带宽达标 | BF16 稠密 GEMM、HBM 带宽、可用容量（第 4 章） | 逐卡过比例线，8 卡 BF16 极差 $`\le 5.0\%`$ |
| 机内互联达标 | `nvbandwidth` 8×8 矩阵、`nccl-tests` `busbw`（第 5 章） | 矩阵最小值与 `busbw` 均过单向 80% 线 |
| 满功耗长测无暗降频 | ≥ 24h 满载压测，按秒采时钟、结温与降频原因（第 6 章） | 无 `HW Slowdown`/过温降频/掉卡/Xid |
| 档案与测量条件完整 | 逐卡读数 + 驱动/固件/时钟/工具版本（第 8、9 章） | JSON 报告落盘，可纳入批次基线横向对比 |

### 代码练习

进入 [../16-node-burnin/](../16-node-burnin/)，所有练习和单元测试只需 Python 3.9+ 标准库即可在 CPU 上直接运行（亦可点文末链接在 Colab 中执行）：

```bash
cd 16-node-burnin
# 1. 运行全部 10 组单元测试，验证六条合格线边界、跨代比例口径与 Xid 分级
python3 test_burnin.py

# 2. 重新生成四份标准样例并逐一观察三态退出码（0=PASS, 1=FAIL, 2=CONDITIONAL）
python3 make_samples.py
for f in samples/*.json; do
  echo "=== $f ==="
  python3 sim_burnin.py report "$f"
  echo "exit=$?"
done
```

动手扩展实验（任选 2–3 项在本地验证）：

1. **跨代比例口径验证**：复制一份 `samples/healthy_pass.json`，将机型字段改为 `A100-SXM` 并按 A100 规格调整各卡 BF16（稠密峰值 312 TFLOPS）与 HBM 带宽（2.0 TB/s），观察 `sim_burnin.py` 如何自动按 90%/85% 比例缩放合格线。
2. **模拟"平均过关但极差超标"**：修改某份样例，让 7 张卡跑到 `960 TFLOPS`、仅 1 张卡跑到 `900 TFLOPS`（全员高于 890 合格线），跑 `sim_burnin.py report` 观察卡间极差如何单独把整机拦成 `FAIL`。
3. **验证 Xid 分流规则**：分别往观测 JSON 的 `xids` 列表填入 `74`（NVLink 致命错误）与 `119`（GSP 软件排查类错误），对比引擎输出的判定等级与处置提示。

### 自测题

1. 为什么单机验收必须盯着 8 张卡的最小值和卡间极差，而不能用整机平均值？
2. `nvidia-smi -q` 显示某张卡 `Remapped Rows` 的 `pending` 为 `Yes`，验收流程下一步该做什么？
3. 一台新机通过了 `dcgmi diag -r 1`，能不能直接放进生产集群？原因是什么？
4. H100 SXM 产品页标注 BF16 峰值为 1,979 TFLOPS，测稠密 GEMM 验收时应该拿哪个数作分母？
5. 跑 `nccl-tests` 发现整机 `busbw` 偏低，怎样最快定位到具体的故障卡或故障链路？
6. 24 小时压测全程没有报错退出，但采样日志里多次出现 `HW Slowdown`，这台机器能否放行？下一步该查什么？

### 下一步

单机验收把一台 8 卡节点内部的算力、显存和 NVLink 都确认干净了。把几十上百台这样的节点连成训练或推理集群，机器之间要跨越 RDMA 网卡与交换机织网——轨道优化拓扑、ECMP 哈希碰撞以及无损以太网的 PFC 拥塞控制都会带来全新的瓶颈和验收项，下一篇 [GPU-17｜集群｜RDMA 网络：InfiniBand、RoCE 与拥塞控制](./17-rdma.md) 正式进入集群网络层。

## 参考文献

按正文首次引用顺序编号，资料截至 2026 年 11 月中。

[1] NVIDIA. nccl-tests: Performance reported by NCCL tests [github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md)

[2] NVIDIA. nvidia-smi Documentation [docs.nvidia.com/deploy/nvidia-smi/index.html](https://docs.nvidia.com/deploy/nvidia-smi/index.html)

[3] NVIDIA. Fabric Manager User Guide [docs.nvidia.com/datacenter/tesla/fabric-manager-user-guide/index.html](https://docs.nvidia.com/datacenter/tesla/fabric-manager-user-guide/index.html)

[4] NVIDIA. DCGM User Guide: DCGM Diagnostics [docs.nvidia.com/datacenter/dcgm/latest/user-guide/dcgm-diagnostics.html](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/dcgm-diagnostics.html)

[5] NVIDIA. H100 Tensor Core GPU 产品页 [www.nvidia.com/en-us/data-center/h100/](https://www.nvidia.com/en-us/data-center/h100/)

[6] NVIDIA Technical Blog. NVIDIA Hopper Architecture In-Depth (2022) [developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)

[7] NVIDIA. Xid Errors: Analyzing Xid Errors with the Xid Catalog [docs.nvidia.com/deploy/xid-errors/analyzing-xid-catalog.html](https://docs.nvidia.com/deploy/xid-errors/analyzing-xid-catalog.html)

[8] NVIDIA. GPU Memory Error Management: RMA Policy Thresholds for Row Remapping [docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/rma-policy-thresholds-for-row-remapping.html](https://docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/rma-policy-thresholds-for-row-remapping.html)

[9] NVIDIA. GPU Memory Error Management: Row Remapping [docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/row-remapping.html](https://docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/row-remapping.html)

[10] NVIDIA. GPU Memory Error Management: Error Recovery and Response Flags [docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/error-recovery-and-response-flags.html](https://docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/error-recovery-and-response-flags.html)

[11] NVIDIA. nvbandwidth 代码仓库 [github.com/NVIDIA/nvbandwidth](https://github.com/NVIDIA/nvbandwidth)

[12] NVIDIA. DCGM User Guide: Feature Overview [docs.nvidia.com/datacenter/dcgm/latest/user-guide/feature-overview.html](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/feature-overview.html)

---

[在 Colab 里跑本章 CPU 练习](https://colab.research.google.com/github/zyaochen/zero-to-gpu/blob/main/colab/16-node-burnin.ipynb) · 上一章：[GPU-15｜单机｜PyTorch 运行时](./15-runtime.md) · [目录](./README.md) · 下一章：[GPU-17｜集群｜RDMA 网络：InfiniBand、RoCE 与拥塞控制](./17-rdma.md)
