# GPU-11｜系统｜PCIe、NUMA 与 GPUDirect

> 🎯 **这篇文档解决什么问题**：H100 的显存带宽是 TB/s 级，GPU 和 CPU 内存、网卡、NVMe 之间却大多只靠一条 PCIe x16。数据喂不饱卡、卡间拷贝比同型号机器慢、NCCL 在 P2P 阶段卡住，原因常常出在这条链路上，GPU 本身没有问题：降速降宽、跨 NUMA、IOMMU 翻译、ACS 改道、经主机内存中转。本篇讲怎么定这条链路的天花板，怎么查出数据实际走了哪条路，以及怎么把路上多余的等待去掉。

**使用方式**：第 1 章定 PCIe 的天花板。第 2 章读 `topo -m`，看 NCCL 怎么据此决定走不走 P2P。第 3 到 6 章逐项处理主机链路上的等待：NUMA 绑核、pinned 内存和 IOMMU、网卡直达显存的 GPUDirect RDMA、存储直达显存的 GPUDirect Storage。第 7 章讲 ACS 这个看不见的改道开关。第 8 章拿 DGX H100 和 GH200 练习，第 9 章给上线前清单、代码练习和自测。

**代码**：配套目录 [`../11-pcie-gdr/`](../11-pcie-gdr/) 包含 [`sim_pcie_bw.py`](../11-pcie-gdr/sim_pcie_bw.py)（PCIe Gen3–Gen6 编码与 `MPS/(MPS+H)` 解析有效载荷带宽模型）、[`sim_topo.py`](../11-pcie-gdr/sim_topo.py)（真实 `nvidia-smi topo -m` 符号矩阵解析与 NCCL P2P/GDR 路径分类）、样例文件 [`sample_topo.txt`](../11-pcie-gdr/sample_topo.txt) 和 [`test_pcie_gdr.py`](../11-pcie-gdr/test_pcie_gdr.py)（7 条单元测试），纯 Python 标准库可跑。

**主线位置**：GPU-00（[GPU-00｜索引｜从 0 开始 GPU 优化：路线、章节与练习](./README.md)）建立了时间账 $`T = T_{\text{compute}} + W_{\text{mem}} + W_{\text{host}} + W_{\text{comm}} + W_{\text{idle}}`$。GPU-10（[GPU-10｜系统｜显存管理](./10-memory-mgmt.md)）处理了显存的分配和碎片。本篇处理 $`W_{\text{host}}`$ 里链路这一段：GPU 和主机内存、网卡、存储之间搬数据时的等待；跨机通信经主机中转时，这段等待还会叠到 $`W_{\text{comm}}`$ 上。链路理顺后，下一个问题是多个作业怎么共享 GPU，交给 GPU-12（[GPU-12｜系统｜MIG、MPS 与容器](./12-sharing.md)）。

## 导读：先给结论

- **PCIe 的天花板按单向、编码后算**。Gen5 x16 每个方向 63.015 GB/s，H100 的显存带宽约是它的 47.6 倍；再扣 TLP 包头与数据链路层约 8% 到 10% 的流控开销，实际目标应取规格、负载下实际协商的代际宽度和同型号实测三者中最小的（第 1 章）[[1]](https://en.wikipedia.org/wiki/PCI_Express)[[2]](https://www.cl.cam.ac.uk/research/srg/netos/projects/pcie-bench/neugebauer2018understanding.pdf)。
- **`topo -m` 填的是符号，不是距离**。`NV#`、`PIX`、`PXB`、`PHB`、`NODE`、`SYS` 按路径经过的部件区分；`NCCL_P2P_LEVEL` 用同一套符号定义 P2P 的最大距离，超出就经主机内存中转（第 2 章）[[3]](https://docs.nvidia.com/deploy/nvidia-smi/index.html)[[4]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)。
- **跨 NUMA 的代价集中在小块读上**。公开测量里，64 字节 DMA 读远端比本地低 20%，512 字节看不出差别，写不受影响；绑核要 CPU 和内存一起绑（第 3 章）[[2]](https://www.cl.cam.ac.uk/research/srg/netos/projects/pcie-bench/neugebauer2018understanding.pdf)。
- **裸机 IOMMU 首先是正确性问题**。CUDA 不支持开着 IOMMU 翻译模式的裸机 P2P，可能静默破坏显存；裸机用 `iommu=pt` 或关闭，虚拟机开 IOMMU 并用 VFIO（第 4 章）[[5]](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/multi-gpu-systems.html)。
- **GPUDirect 省掉主机内存里的中转缓冲**。RDMA 让网卡直接读写显存，路径上只有 PCIe switch 时最好；GDS 让存储直接写显存，条件不满足时会悄悄退回 POSIX 兼容模式（第 5、6 章）[[6]](https://docs.nvidia.com/cuda/gpudirect-rdma/index.html)[[7]](https://docs.nvidia.com/gpudirect-storage/pdf/troubleshooting-guide.pdf)。
- **ACS 会把 switch 内的 P2P 改道到根复合体**。结果是显著降速甚至挂起，`topo -m` 上看不出来；用 `lspci -vvv` 找 `SrcValid+`，虚拟机里不能关（第 7 章）[[8]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/gpu_troubleshooting.html)。
- **DGX H100 的卡间走 NVSwitch，主机侧仍是 PCIe**。8 张卡、两颗 CPU、8 块 ConnectX-7；GH200 用 900 GB/s 的 NVLink-C2C 代替 PCIe，厂商口径是 Gen5 双向的 7 倍（第 8 章）[[9]](https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html)[[10]](https://www.nvidia.com/en-us/data-center/grace-hopper-superchip/)。

![一台 GPU 服务器里，数据进出显存的四条路](assets/11-pcie-gdr/fig-01.svg)

**与系列其他文档的分工**：GPU-03（[GPU-03｜硬件｜CUDA 编程模型：线程层级、stream 与编译链](./03-cuda.md)）讲 pinned 内存和异步拷贝在编程模型里的用法，本篇讲拷贝走的那条物理链路。GPU-10（[GPU-10｜系统｜显存管理](./10-memory-mgmt.md)）讲显存本身的管理。GPU-12（[GPU-12｜系统｜MIG、MPS 与容器](./12-sharing.md)）讲多个作业共享 GPU。GPU-13（[GPU-13｜单机｜NVLink 与 NVSwitch](./13-nvlink.md)）讲卡间的 NVLink 和 NVSwitch，GPU-17（[GPU-17｜集群｜RDMA 网络：InfiniBand、RoCE 与拥塞控制](./17-rdma.md)）讲跨机的 RDMA 网络，两篇都会用到本篇的拓扑读法和 GPUDirect RDMA。

## 第 1 章 主机链路的天花板：PCIe 各代带宽的换算口径

GPU-10 把显存内部的等待理清了。本章往外走一层：数据从 CPU 内存、网卡、硬盘进到显存，都要过 PCIe。先把这条链路的天花板算清，后面七章讲的拓扑、NUMA、IOMMU、GPUDirect 和 ACS，都在解释实测为什么到不了天花板。

### 规格表里的数字是每方向、已扣编码

PCIe 每代把单条通道（lane）的传输速率翻倍：Gen3 是 8.0 GT/s，Gen4 是 16.0 GT/s，Gen5 是 32.0 GT/s，Gen6 进一步升级到 64.0 GT/s PAM4 调制与 256 字节定长 FLIT 帧[[1]](https://en.wikipedia.org/wiki/PCI_Express)。PCIe 3.0/4.0/5.0 统一使用 `128b/130b` 物理层编码，线路编码开销仅约 1.54%（$`2/130`$）；Gen6 则通过 236 B 有效载荷 / 256 B FLIT（含 FEC 与 CRC）实现高信号完整性。汇总 x16 槽位各代单向编码后带宽（与 [`sim_pcie_bw.py`](../11-pcie-gdr/sim_pcie_bw.py) `peak` 子命令一致）[[1]](https://en.wikipedia.org/wiki/PCI_Express)：

| PCIe 代际 | 单 lane 线速 | 编码与帧方案 | x16 原始线速 | x16 单向编码后上限 | 相对 Gen5 倍数 |
|---|---|---|---|---|---|
| PCIe Gen3 | 8.0 GT/s | `128b/130b` | 16.000 GB/s | 15.754 GB/s | 0.25× |
| PCIe Gen4 | 16.0 GT/s | `128b/130b` | 32.000 GB/s | 31.508 GB/s | 0.50× |
| PCIe Gen5 | 32.0 GT/s | `128b/130b` | 64.000 GB/s | 63.015 GB/s | 1.00× |
| PCIe Gen6 | 64.0 GT/s | PAM4 FLIT（236B/256B） | 128.000 GB/s | 118.000 GB/s | 1.87× |

对标时最常搞错两个口径：一是把宣传页里的“双向 128 GB/s”拿去和单方向 H2D 实测比，误以为自己只跑出三分之一——PCIe 每条 lane 是一对全双工通道，单次 H2D 只占一个方向[[1]](https://en.wikipedia.org/wiki/PCI_Express)；二是忘了 63.015 GB/s 已经扣掉了 `128b/130b` 线路编码，不要重复乘一次编码效率。

![PCIe 每代翻倍，Gen5 x16 每个方向 63.015 GB/s](assets/11-pcie-gdr/fig-02.svg)

和显存比，这条链路窄得多。H100 的 HBM3 最高 3 TB/s[[11]](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html)，是 Gen5 x16 单方向的 $`3000 / 63.015 \approx 47.6`$ 倍。凡是每步都要从主机取数据的负载（数据加载、CPU offload、激活或 KV cache 换入换出、经主机中转的跨机通信），$`W_{\text{host}}`$ 都很容易盖过计算成为最大项。

### 编码之后还有协议开销

编码之后的 63.015 GB/s 也不是应用能拿到的净载荷。PCIe 把数据切成事务层包（TLP）传输：Gen3–5 下每个 TLP 带 2 字节物理层帧、6 字节数据链路层头（序号 + LCRC）和 16 字节 64-bit TLP 头（合 $`H_{\text{TLP}} = 24\;\text{B}`$），数据链路层的流控信用更新（FC DLLP）与 ACK 确认还要额外占掉约 8%–10%[[2]](https://www.cl.cam.ac.uk/research/srg/netos/projects/pcie-bench/neugebauer2018understanding.pdf)。最大载荷尺寸（MPS，常见 BIOS 配置为 128 B、256 B 或 512 B）直接决定包头占比：MPS 为 128 B 时 TLP 效率仅 $`128/152 \approx 84.2\%`$，提到 256 B 升至 $`256/280 \approx 91.4\%`$，提到 512 B 进一步升至 $`512/536 \approx 95.5\%`$。单向有效载荷协议上限满足：

$$\text{BW}_{\text{eff}} = \text{BW}_{\text{enc}} \times \frac{\text{MPS}}{\text{MPS} + H_{\text{TLP}}} \times (1 - \text{overhead}_{\text{DLLP}})$$

用 [`../11-pcie-gdr/sim_pcie_bw.py`](../11-pcie-gdr/sim_pcie_bw.py) 把 Gen5 x16、MPS = 256 B 的逐项扣减打印出来：

```bash
python3 ../11-pcie-gdr/sim_pcie_bw.py h2d --gen gen5 --width 16 --mps 256
```

```text
PCIe 单向有效载荷带宽解析分解（Gen5 x16, MPS=256 B）
==================================================================
原始线速（未编码）                :   64.000 GB/s
物理层编码（128b/130b）:   63.015 GB/s（效率 98.46%）
TLP 载荷效率（256/(256+24)）     :   57.614 GB/s（效率 91.43%）
DLLP 流控/ACK 扣减（-9.0%）       :   52.429 GB/s

解析协议上限（pinned 大块传输）   : 52.43 GB/s
```

Neugebauer 等人当年的实测来自 PCIe 3.0 平台[[2]](https://www.cl.cam.ac.uk/research/srg/netos/projects/pcie-bench/neugebauer2018understanding.pdf)，解析模型帮我们看清开销来自哪一层，真实机器能跑到多少仍需实测。还有一个常见运维误判：GPU 处于空闲状态时会自动降入节能状态，把 `nvidia-smi -q` 里 `GPU Link` 的 `Current` 从 Gen5 降到 Gen1/Gen2；只有让卡先跑起拷贝或计算负载再读取 `Current`（或用 `sudo lspci -vv` 对照 `LnkCap` 与 `LnkSta`），看到的才是真实协商速率[[3]](https://docs.nvidia.com/deploy/nvidia-smi/index.html)。负载下如果 `Current` 仍低于 `Max`（例如插进 x8 槽、Riser 接触不良或 BIOS 强锁 Gen4），软件调优毫无意义，必须先修硬件与 BIOS。因此定天花板时永远取三个数里最小的那个：

- 本机 PCIe 代际与宽度对应的单向编码后规范值[[1]](https://en.wikipedia.org/wiki/PCI_Express)；
- **负载下** `nvidia-smi -q` 中 `GPU Link` 的 `Current` 对应的速率与宽度[[3]](https://docs.nvidia.com/deploy/nvidia-smi/index.html)；
- 同型号健康机器上用 pinned 内存跑 CUDA `bandwidthTest` 测得的 H2D/D2H 实测值[[12]](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html)。

## 第 2 章 拓扑：topo -m 的六种连接与 NCCL 的 P2P 判定

第 1 章算的是一条链路的天花板。一台 8 卡机器里，两张卡之间、卡和网卡之间走的路各不相同：有的只过一个 PCIe switch，有的要绕到 CPU，有的还要跨 socket。本章讲怎么读出每一对设备之间走哪条路，以及 NCCL 据此决定要不要用点对点（P2P）传输。

### `topo -m` 的图例：六种连接，按经过的部件分

`nvidia-smi topo -m` 打印所有 GPU 和网卡之间的连接矩阵，以及每张 GPU 的 CPU 和内存亲和性[[3]](https://docs.nvidia.com/deploy/nvidia-smi/index.html)。矩阵里填入的六种连接符号按经过硬件部件由近到远排列，直观标明数据路径跨越的层级[[3]](https://docs.nvidia.com/deploy/nvidia-smi/index.html)：

- **`NV#`**：经过 `#` 条绑定在一起的 NVLink（如 `NV18`）。
- **`PIX`**：最多只经过一个 PCIe switch。
- **`PXB`**：经过多个 PCIe switch，但不经过 PCIe Host Bridge。
- **`PHB`**：经过 PCIe Host Bridge（通常就是 CPU 根复合体）。
- **`NODE`**：经过同一 NUMA 节点内多个 Host Bridge 之间的互连。
- **`SYS`**：经过 NUMA 节点之间的 SMP 互连（如 QPI/UPI/xGMI）。

`PIX` 和 `PXB` 的流量留在 PCIe switch 层；从 `PHB` 起流量进入 CPU 根复合体，到了 `SYS` 还要过跨 socket 互连，P2P 流量会与 CPU 内存访问争抢资源。

![topo -m 的六种符号：越往下，路径经过的部件越多](assets/11-pcie-gdr/fig-03.svg)

### NCCL 用同一套符号决定要不要走 P2P

NCCL 的 P2P 传输直接用 CUDA 访问对端显存，走 NVLink 或 PCIe[[4]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)。环境变量 `NCCL_P2P_LEVEL` 定义 NCCL 愿意启用 P2P 的最远符号（`NVL` / `PIX` / `PXB` / `PHB` / `SYS` / `LOC`）；不设时由 NCCL 按架构和环境自选[[4]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)。两张卡在 `topo -m` 里若是 `SYS` 而 `NCCL_P2P_LEVEL` 没放到 `SYS`，这对卡就不走 P2P，改走主机内存中转——卡间变慢是因为路径变了。网卡和 GPU 之间同样由 `NCCL_NET_GDR_LEVEL` 控制（第 5 章）[[4]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)。

用 [`../11-pcie-gdr/sim_topo.py`](../11-pcie-gdr/sim_topo.py) 解析真实符号格式的拓扑矩阵（如 DGX H100 风格的 [`sample_topo.txt`](../11-pcie-gdr/sample_topo.txt)），可以自动按 `NCCL_P2P_LEVEL` 和 `NCCL_NET_GDR_LEVEL` 统计全机路径：

```bash
python3 ../11-pcie-gdr/sim_topo.py parse ../11-pcie-gdr/sample_topo.txt --p2p-level PXB --gdr-level PIX
```

```text
解析到 12 个设备（8 GPU，4 NIC）

GPU-GPU 连接符号分布（共 56 个有向对，NCCL_P2P_LEVEL=PXB）：
符号       层级         有向对数 说明
--------------------------------------------------------------------
NV18     NVL          56  NVLink 直连 / NVSwitch 互连（NV#）
满足 NCCL_P2P_LEVEL=PXB 的 GPU 对：56 / 56

GPU -> 最近 NIC 亲和（NCCL_NET_GDR_LEVEL=PIX）：
  GPU0   -> 最近 NIC0   (PIX )  [GDR OK]
  GPU1   -> 最近 NIC0   (PIX )  [GDR OK]
  ...
  GPU7   -> 最近 NIC3   (PIX )  [GDR OK]
```

### 三条命令核对实际路径

生产排障不能只看 `nvidia-smi topo -p2p p` 全是 `OK` 就认为 NCCL 一定走上了高速 P2P：`topo -p2p` 只反映驱动认为可访问，实际还要过 `NCCL_P2P_LEVEL`、IOMMU（第 4 章）和 ACS（第 7 章）三关。尤其对比两类常见机型更能看出差异：在 DGX H100 这类全互联 NVSwitch 节点上，GPU 两两之间全部是 `NV18`、每张 GPU 到最近网卡是 `PIX`；而在无 NVSwitch 的双路 PCIe 8 卡机上，同 PCIe switch 下的两张卡是 `PIX`、同 CPU 跨 switch 是 `PHB`、跨 CPU 则是 `SYS`。此时如果把 `NCCL_P2P_LEVEL` 设在 `PIX` 而不是 `PHB`，同 CPU 内跨 switch 的卡对就会放弃 P2P 退回主机内存；反过来若在双路跨 `SYS` 上硬开 P2P，又会和 CPU 访存抢跨 socket 互连。务必把三条命令放在一起核对：

- **`nvidia-smi topo -m`**：记下每对 GPU、每张 GPU 到最近网卡的符号[[3]](https://docs.nvidia.com/deploy/nvidia-smi/index.html)。
- **`nvidia-smi topo -p2p p`（PCIe）与 `-p2p n`（NVLink）**：核对非对角线状态是否为 `OK`[[8]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/gpu_troubleshooting.html)。
- **`NCCL_TOPO_DUMP_FILE=/tmp/nccl_topo.xml`**：导出 NCCL 自己从 `/sys` 探测到的拓扑 XML 与 `topo -m` 比对[[4]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)。容器或虚拟机若没挂好 `/sys` 或暴露的是虚拟拓扑，NCCL 会误判 GPU 与网卡的物理邻近关系并选出次优路径[[8]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/gpu_troubleshooting.html)，遇到“裸机快、容器慢”时先对比这两份文件。

## 第 3 章 NUMA：设备读远端内存时的折损与绑核

第 2 章的 `NODE` 和 `SYS` 两种连接都和 NUMA 有关。双路服务器上，每颗 CPU 带着自己的内存控制器和 PCIe 根复合体。GPU 或网卡挂在哪颗 CPU 下，它访问那颗 CPU 的内存就是本地，访问另一颗的就要过 socket 之间的互连[[2]](https://www.cl.cam.ac.uk/research/srg/netos/projects/pcie-bench/neugebauer2018understanding.pdf)。本章讲这种不对称有多大，以及怎么用绑核把它消掉。

### 公开测量：小块 DMA 读受影响，写基本不受影响

Neugebauer 等人在双路系统上对比主机缓冲区放本地节点和远端节点时的 DMA 读写吞吐[[2]](https://www.cl.cam.ac.uk/research/srg/netos/projects/pcie-bench/neugebauer2018understanding.pdf)：

- 64 字节 DMA 读：远端比本地低 20%（约 32 Gb/s 降至约 25 Gb/s）；
- 128 和 256 字节读：差距缩小到 5%–7%；
- 512 字节及以上读：看不出差别；
- DMA 写：基本不受缓冲区在本地还是远端的影响。

H2D 拷贝是 GPU 拷贝引擎从主机内存做 DMA 读，D2H 则是 DMA 写。GPU 拷贝多为大块传输，不同代际 CPU 的跨 socket 折损幅度不一，拿到新机型后应分别绑本地和远端节点各测一次 `bandwidthTest`。

![远端 NUMA 的代价集中在小块读：64 字节降 20%，512 字节看不出差别](assets/11-pcie-gdr/fig-04.svg)

### 找到节点并同时绑 CPU 和内存

`nvidia-smi topo -cpu` 打印每张 GPU 的 CPU 亲和、内存亲和和 NUMA 节点号[[3]](https://docs.nvidia.com/deploy/nvidia-smi/index.html)。8 卡双路机器上通常前 4 卡和后 4 卡分挂两颗 CPU，网卡亦然。

绑核时切忌只用 `taskset` 或 `--cpunodebind` 绑 CPU 而不绑内存——那样 pinned 缓冲区仍按默认策略分配，很容易落到另一颗 CPU 的内存上，导致拷贝带宽纹丝不动。正确做法是在分配 pinned 缓冲区之前，用 `numactl` 同时指定 `--cpunodebind` 和 `--membind`[[13]](https://man7.org/linux/man-pages/man8/numactl.8.html)，确认 DataLoader worker 继承了绑定，再用 `numastat` 复核进程内存落点。

## 第 4 章 pinned 内存与 IOMMU：DMA 地址这一关

第 3 章解决了内存放在哪个节点。本章看另一件事：设备做 DMA 时用的是什么地址，这个地址要不要翻译。pinned 内存决定主机页能不能被设备直接访问；IOMMU 决定设备发出的地址要不要再查一次表。两者都影响 H2D 的速度，IOMMU 还关系到 P2P 的正确性。

### pinned 内存：高于可分页内存的带宽来源与使用边界

CUDA Best Practices Guide 明确指出：页锁定（pinned）内存的主机与设备传输带宽最高（PCIe Gen3 x16 上约 12 GB/s）[[12]](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html)。两者的本质差别在 DMA 能否直接访问目标物理页：
- **可分页内存（pageable）**：操作系统随时可能把虚拟页换出或迁移物理地址，GPU 的拷贝引擎不能直接对它做 DMA。驱动必须先由 CPU 把数据 `memcpy` 到一块内部预留的 pinned 中转缓冲（staging buffer），再由 GPU DMA 搬进显存；大块拷贝虽然会切成若干 chunk 做流水重叠，但整条通路同时受限于 CPU 内存复制速度与 PCIe DMA 速度，吞吐明显落后于直拷（可用 `sim_pcie_bw.py pinned` 对比不同主机 `memcpy` 带宽下的落差）。
- **pinned 内存**：通过 `cudaHostAlloc()` 分配，或对已有缓冲区调用 `cudaHostRegister()` 就地锁页[[12]](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html)，物理页框被钉死在内存中，GPU 拷贝引擎直接发起 DMA，既省掉一次 CPU `memcpy`，也使 `cudaMemcpyAsync` 真正具备异步重叠能力（详见 GPU-03 第 7 章）。

同时要注意 pinned 内存是稀缺资源，锁得过多会压缩 OS 可换出页、拖累整机页缓存和进程调度，且 `cudaHostAlloc` 与 `cudaHostRegister` 本身涉及内核页表操作、开销很重[[12]](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html)。实践上应预分配固定大小的 pinned 池（如 PyTorch DataLoader 开 `pin_memory=True`）反复复用，绝不在训练热循环里每步现分配现释放。

### IOMMU：小块读降速之外，裸机 P2P 首要是正确性

大多数现代服务器在 PCIe 设备和主机之间放了 IOMMU，负责把设备发出的 DMA 总线地址翻译为物理地址，并用片内 IO-TLB 缓存近期翻译条目；一旦访问工作集超出 IO-TLB 覆盖范围，每次未命中都要额外走一次完整多级页表遍历，DMA 事务立刻变慢[[2]](https://www.cl.cam.ac.uk/research/srg/netos/projects/pcie-bench/neugebauer2018understanding.pdf)。Neugebauer 等人实测，当访问范围超过 256 KiB（对应 64 项 4 KiB IO-TLB）后，64 字节读吞吐暴跌近 70%、256 字节读降 30%、512 字节及以上无明显变化[[2]](https://www.cl.cam.ac.uk/research/srg/netos/projects/pcie-bench/neugebauer2018understanding.pdf)。

![IOMMU 打开、访问范围超过 256KB 后，小块 DMA 读吞吐骤降](assets/11-pcie-gdr/fig-05.svg)

对 GPU 服务器，IOMMU 还有更要命的正确性红线。CUDA 编程指南写明：Linux 裸机上，CUDA 和驱动**不支持**开着 IOMMU 翻译模式的 PCIe P2P，强行运行可能静默破坏显存；裸机必须关闭 IOMMU 或切到直通模式，而虚拟机正好相反——必须开启 IOMMU 并用 VFIO 做直通[[5]](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/multi-gpu-systems.html)。NCCL 排障文档提醒，裸机误开 IOMMU 翻译导致的故障症状往往表现为间歇性 NaN、校验失败或随机段错误，极像应用或框架 bug，不会报出干净的 NCCL 错误[[8]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/gpu_troubleshooting.html)，因此裸机训练节点千万不要照搬虚拟化集群的安全基线。

### 检查 NUMA 亲和与 IOMMU 模式

```bash
# 1. 查看每张 GPU 的 CPU/NUMA 亲和，并同时绑定 CPU 与内存做本机对照测试
nvidia-smi topo -cpu
numactl --cpunodebind=0 --membind=0 ./bandwidthTest --device=0 --memory=pinned

# 2. 核对裸机内核参数与 IOMMU 模式（裸机出现 Default domain type: Translated 是危险信号）
cat /proc/cmdline
dmesg | grep -i -E "iommu|dmar|default domain"
```

内核启动参数加入 `iommu=pt`（等价于 `iommu.passthrough=1`）即可让裸机 DMA 默认走直通模式绕过地址翻译[[14]](https://docs.kernel.org/admin-guide/kernel-parameters.html)；改完重启后用上面命令复核输出为 `Passthrough`（或无翻译域），再跑第 7 章的 P2P 校验。

## 第 5 章 GPUDirect RDMA：网卡直接读写显存

前四章讲的都是 GPU 和主机内存之间的路。跨机通信时，数据要从网卡进显存，或从显存发给网卡。如果中间先落一次主机内存，$`W_{\text{host}}`$ 就会直接叠到 $`W_{\text{comm}}`$ 上。本章讲 GPUDirect RDMA 怎么省掉这一跳，以及它对拓扑和软件的要求。

### 省掉的是哪一跳

没有 GPUDirect 时，GPU 的 DMA 引擎只能和主机内存互拷，网卡也只能把包 DMA 到主机内存，中间必须经由一块主机内存 bounce buffer，一条消息过两次 PCIe 并吃掉主机内存带宽[[15]](https://docs.nvidia.com/gpudirect-storage/pdf/design-guide.pdf)。GPUDirect RDMA（自 Kepler 与 CUDA 5.0 引入）利用标准 PCIe 特性，在 GPU 和第三方设备（网卡、存储适配器等）之间建立直接 DMA 通路，网卡直接读写 GPU 暴露的显存地址，数据只过一次 PCIe[[6]](https://docs.nvidia.com/cuda/gpudirect-rdma/index.html)。

![GPUDirect RDMA：网卡直接读写显存，省掉主机内存里的中转](assets/11-pcie-gdr/fig-06.svg)

### 拓扑要求与软件核对

GPUDirect RDMA 最关键的限制是 GPU 和网卡必须在同一个上游 PCIe 根复合体下[[6]](https://docs.nvidia.com/cuda/gpudirect-rdma/index.html)。官方文档按路径分三档，正好对应第 2 章 `topo -m` 的符号[[6]](https://docs.nvidia.com/cuda/gpudirect-rdma/index.html)：

- **只经过 PCIe switch（`PIX` / `PXB`）**：最优，性能最好；
- **经过一个 CPU（`PHB`）**：能工作，但性能下降，部分处理器上 P2P 读带宽受限严重；
- **跨 socket 互连（`SYS`）**：性能极差，甚至不能可靠工作。

NCCL 通过 `NCCL_NET_GDR_LEVEL` 决定在多远的距离内启用 GPUDirect RDMA（例如设为 `PXB`）[[4]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)。软件侧还必须满足驱动条件：传统专有内核驱动路径需加载随 CUDA 驱动分发的 `nvidia-peermem` 内核模块（每次开机需 `sudo modprobe nvidia-peermem`，并用 `lsmod | grep nvidia-peermem` 核对模块已绑定到 RDMA 核心）；而在较新 Linux 内核搭配开源版 NVIDIA 驱动时，可直接走内核原生的 DMA-BUF 路径，NCCL 会在初始化阶段自动探测并启用[[8]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/gpu_troubleshooting.html)。

因此只确认“网卡支持 RDMA”远远不够——遇到跨机 `nccl-tests` 带宽明显偏低、同时 `numastat` 或 `perf` 显示主机内存读写流量暴涨时，按以下四步逐项核对即可迅速锁定是否退回了主机内存中转：
1. 检查 `lsmod | grep nvidia-peermem`（或开源驱动下的 DMA-BUF 支持）是否就绪；
2. 对照 `nvidia-smi topo -m` 确认每张 GPU 到所配 InfiniBand / RoCE 网卡的路径是 `PIX` 或 `PXB`，而不是经过 CPU 的 `PHB` 或跨 socket 的 `SYS`；
3. 检查启动脚本中的 `NCCL_IB_HCA` 与 rank 绑核配置，确保每张 GPU 优先使用同一 PCIe switch 下的本地网卡，不出现 0 号卡去抢 7 号卡对应网卡的错位；
4. 开启 `NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET` 抽查初始化日志，确认出现 `GDRDMA` 启用记录而非 `NET/IB` 回退到主机缓冲。

## 第 6 章 GPUDirect Storage：存储直接写进显存

第 5 章把网卡和显存之间的中转省掉了。存储是另一条进显存的路：训练数据、checkpoint、推理时换入的权重，都要从 NVMe 或网络文件系统读进来。本章讲 GPUDirect Storage（GDS）省掉的是什么、什么情况下会悄悄退回老路，以及怎么核对。

### 老路要绕一次 CPU 内存

传统路径下，读一份 checkpoint 要先把数据从盘读进操作系统页缓存或用户缓冲区，再由 GPU 拷进显存，既占主机内存带宽又耗 CPU[[15]](https://docs.nvidia.com/gpudirect-storage/pdf/design-guide.pdf)。GDS 让存储侧（NVMe、网卡或 RAID 卡）的 DMA 引擎直接读写 GPU 显存，避开 CPU bounce buffer，降低延迟与 CPU 负载[[15]](https://docs.nvidia.com/gpudirect-storage/pdf/design-guide.pdf)[[16]](https://docs.nvidia.com/gpudirect-storage/overview-guide/index.html)。应用侧使用 cuFile API（`cuFileRead`、`cuFileWrite`、`cuFileBufRegister`）。与 GPUDirect RDMA 一致，GPU 和本地 NVMe 挂在同一个 PCIe switch 下（可用 `lspci -t` 核对 PCI 树）时收益最大[[15]](https://docs.nvidia.com/gpudirect-storage/pdf/design-guide.pdf)。

![用了 cuFile 不等于走了 GDS：条件不满足时会退回 POSIX 兼容模式](assets/11-pcie-gdr/fig-07.svg)

### 兼容模式：能跑，但没直达

GDS 提供了兼容模式：一旦底层文件系统（如未启用 O_DIRECT 支持或不在兼容列表内）、内核驱动或目标缓冲区类型（例如 CUDA 托管内存 `cudaMallocManaged` 或系统普通分配内存）不满足要求，cuFile 会静默退回普通 POSIX 读写并经主机内存 bounce buffer 中转，程序照跑不报错[[16]](https://docs.nvidia.com/gpudirect-storage/overview-guide/index.html)。所以“代码改用了 cuFile”绝不等于“数据真走了 GDS”，上线验收必须逐一核查以下三处[[7]](https://docs.nvidia.com/gpudirect-storage/pdf/troubleshooting-guide.pdf)：

- **环境体检**：运行 `gdscheck.py -p`，核对平台内核、NVMe/Weka/Lustre/NFS 驱动支持状态以及 `allow_compat_mode` 开关；同时用 `lspci -t` 核对 GPU 与本地 NVMe 是否挂在同一个 PCIe switch 下[[15]](https://docs.nvidia.com/gpudirect-storage/pdf/design-guide.pdf)。
- **对照组实测**：检查 `/etc/cufile.json` 中的 `allow_compat_mode`，用 `CUFILE_FORCE_COMPAT_MODE=1` 强制走兼容模式，与关闭该变量时的 `gdsio` 或 checkpoint 读取吞吐、主机 CPU 占用做 A/B 对照——如果两者读速和 CPU 占用几乎一致，八成是已经悄悄退回兼容路径。
- **日志核验**：查看运行时生成的 `cufile.log`，一旦出现 `cufile IO mode: POSIX` 字样，即确凿证明本次 I/O 退回了 POSIX 兼容模式，需按日志给出的原因逐项排查文件系统挂载参数或缓冲注册方式。

另外，切忌在没有先看 profiler 时间线（GPU-14）的情况下盲目上 GDS：很多训练任务读数据慢，瓶颈并不在磁盘搬运到显存，而在 CPU 侧的图像与视频解码、文本 tokenize 或数据增强。如果 CPU 预处理已经堵死了 DataLoader，把存储读写换成 GDS 端到端步时间也不会动；只有在确认纯读取大文件（如几十到上百 GB 的模型权重与 checkpoint 加载）卡在主机内存拷贝带宽或页缓存抖动时，GDS 才能打出立竿见影的收益。

## 第 7 章 ACS：P2P 被绕到根复合体

第 4 章讲了 IOMMU 让裸机 P2P 出错的情况。NCCL 排障文档把 P2P 问题的两大根因归为裸机 IOMMU 与 PCIe 访问控制服务（ACS）[[8]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/gpu_troubleshooting.html)。

### ACS 把 switch 内的 P2P 流量改道

没开 ACS 时，同一个 PCIe switch 下两张卡的读写直接在 switch 内部转发，兑现 `PIX` 与 `PXB` 的拓扑优势。打开 ACS 后，switch 会强制把所有 PCIe P2P 流量先上行重定向回 CPU 根复合体，经 IOMMU / 根复合体做访问检查后再下行折返到目标卡——不仅白白把一跳变成三跳、把有效带宽腰斩甚至打成零头，在部分主板上还会直接触发死锁或 NCCL 挂起[[8]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/gpu_troubleshooting.html)。最坑的是 `nvidia-smi topo -m` 只看物理 PCIe 树拓扑、完全看不出 ACS 改道：表里明明写着 `PIX`，实际流量却在绕 `PHB`。

排查这类“拓扑正常却 P2P 奇慢或卡死”的故障，有一个立竿见影的对照实验：先设 `NCCL_P2P_DISABLE=1` 临时禁用 P2P 重跑一次通信测试。如果关掉 P2P 之后作业立刻不再挂起、甚至速度比开着 P2P 更快，几乎可以锁定根因就在裸机 IOMMU 翻译（第 4 章）或 PCIe switch 的 ACS 开关上。

![topo -m 看着正常、P2P 却慢或挂起：按这个顺序查 ACS](assets/11-pcie-gdr/fig-08.svg)

### 查、关、验与虚拟化边界

在裸机上，可以通过 BIOS 关闭 IO 虚拟化 / VT-d（会连同 IOMMU 一起关掉），或在 Broadcom PLX switch 上用 `setpci` 关闭 ACS[[8]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/gpu_troubleshooting.html)。切记 `setpci` 的修改**不跨重启**，手工执行完测通带宽就收工的话，节点一重启问题立刻复发——必须写进开机脚本或落到 BIOS，并纳入上线巡检。相反，虚拟机依赖 ACS 保证设备隔离，**不能关闭 ACS**，只能按 NCCL 文档在网卡上打开 ATS 并接受 P2P 绕根复合体的代价[[8]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/gpu_troubleshooting.html)。

```bash
# 1. 检查所有 PCIe bridge 的 ACSCtl（出现 SrcValid+ 说明 ACS 开启）
sudo lspci -vvv | grep -E '^[0-9a-f]{2}:|ACSCtl'

# 2. 裸机 PLX switch 临时关闭示例（替换 03:00.0 为实际 bridge BDF；持久化需进 BIOS 或开机脚本）
sudo setpci -s 03:00.0 ECAP_ACS+0x6.w=0000

# 3. 验证 P2P 正确性与卡间带宽，并用 NCCL_P2P_DISABLE 做对照定位
./simpleP2P               # 末尾须见 Test passed
./nvbandwidth -t device_to_device_memcpy_read_ce
```

## 第 8 章 两类机器：DGX H100 与 GH200 的主机链路

前七章的方法对任何机器都适用。本章拿两台公开资料齐全的机器练手：DGX H100 是 8 卡双路 CPU 的经典训练节点，GH200 把 CPU 和 GPU 放进同一块超级芯片。两者的主机链路形态不同，排查 $`W_{\text{host}}`$ 的重心也跟着变。

### DGX H100：卡间走 NVSwitch，主机侧仍是 PCIe

DGX H100 用户指南列出的核心硬件[[9]](https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html)：8 张 H100（合计 640 GB HBM）、2 颗支持 PCIe Gen5 的 Intel Xeon 8480C（每颗 56 核）、4 颗第 4 代 NVSwitch（提供 900 GB/s 卡间双向带宽）、4 个 OSFP 口对应 8 块单口 ConnectX-7 InfiniBand 网卡（每 4 块合成一个网络模块，经 interposer 板同时接向 CPU 与 GPU 托盘，使每张 GPU 都能在 switch 层配对专属的高速网卡），以及 8 块 3.84 TB NVMe U.2 缓存盘。

从 $`W_{\text{host}}`$ 视角拆解这台节点：单机 8 卡间通信全走 NVSwitch（GPU-13），完全不经过 PCIe；但只要涉及**主机内存到显存的数据喂入、跨机 RDMA 集合通信、checkpoint 落盘与加载**，数据依然必须经过 PCIe 并分属两颗 Xeon CPU 的 NUMA 域。因此第 1 章的负载下链路速率核对、第 3 章的按 GPU 绑定本地 NUMA CPU 与内存、第 5 章对照 `topo -m` 确认每张 GPU 精确绑定同 switch 下的那块 ConnectX-7（绝不能按设备编号 0..7 猜），以及第 6 章的 NVMe GDS 核验，在 DGX H100 上一项都不能省。

![同样是 W_host，DGX H100 和 GH200 的主机链路不同](assets/11-pcie-gdr/fig-09.svg)

### GH200：CPU 和 GPU 之间换成了 NVLink-C2C

GH200 把 72 核 Grace CPU 和 Hopper GPU 集成在同一块超级芯片模组上，两者之间不再走 PCIe，而是通过 **NVLink-C2C** 高速一致性互连直连[[10]](https://www.nvidia.com/en-us/data-center/grace-hopper-superchip/)。厂商标称一致性接口带宽 900 GB/s，是 PCIe Gen5 的 7 倍[[10]](https://www.nvidia.com/en-us/data-center/grace-hopper-superchip/)——拿第 1 章的规范值一核对即可验证口径：PCIe Gen5 x16 双向编码后约 126 GB/s，$`900 / 126 \approx 7.1`$，由此可知 900 GB/s 是双向合计口径，和单向 H2D 比较时应按单向 450 GB/s 预算。GH200 同时向软件暴露 CPU LPDDR5X 与 GPU HBM3 之间硬件一致的统一地址空间（单模组合计最高 624 GB 快速内存）[[10]](https://www.nvidia.com/en-us/data-center/grace-hopper-superchip/)，传统架构里昂贵的 pinned 中转与整块 H2D 搬运代价大幅缩小，$`W_{\text{host}}`$ 的排查重心随之转向外置网卡与存储设备的接入路径，以及热数据在 HBM3 与 Grace 内存之间的放置策略（避免高频权重或 KV cache 落在带宽更低的主机内存侧）。

无论拿到的是 DGX H100、OEM HGX 还是 GH200，绝不要把整机厂商的出厂状态当成“已经调优完毕”：同一型号不同批次的节点，只要 BIOS 版本、内核启动参数或操作系统镜像稍有差别，IOMMU 翻译模式、PCIe MPS 大小或 switch 的 ACS 开关就可能悄悄漂移，而 `nvidia-smi topo -m` 打印出来的矩阵看起来完全一模一样。每台新机上架前都应跑一遍第 9 章巡检并与同型号健康基线比对存档。

## 第 9 章：上线前核对清单、代码练习与自测

把前八章的链路速率、拓扑、NUMA、IOMMU、ACS 和 GPUDirect 检查压成上线巡检清单，再用配套 CPU 模拟器亲手算一遍 PCIe 协议上限和符号拓扑分类。

### 核对清单

| 检查项 | 怎样查 | 通过的标志 |
|---|---|---|
| 链路没有降速降宽 | 负载下用 `nvidia-smi -q` 对比 GPU Link 的 `Max` 和 `Current`，或 `lspci` 的 `LnkCap` 和 `LnkSta`；`bandwidthTest` 测 H2D、D2H（第 1 章） | 负载下 `Current` 等于 `Max`，实测和同型号机器一致 |
| 拓扑记录在案 | `nvidia-smi topo -m`、`topo -p2p p`；`NCCL_TOPO_DUMP_FILE` 导出 NCCL 看到的拓扑（第 2 章） | 符号和机型手册一致，P2P 矩阵非对角线全是 `OK` |
| 进程和内存绑在 GPU 那一侧 | `topo -cpu` 找节点，`numactl` 同时绑 CPU 和内存，`numastat` 核对（第 3 章） | 每个 rank 的内存落在它那张卡所在的节点 |
| pinned 内存复用 | 查 DataLoader 的 `pin_memory` 和自定义缓冲的分配位置（第 4 章） | 缓冲预分配后反复使用，训练循环里没有现分配 |
| 裸机 IOMMU 不在翻译模式 | `cat /proc/cmdline`；`dmesg` 里找 `Default domain type`（第 4 章） | 裸机是直通或关闭；虚拟机开 IOMMU 并用 VFIO |
| ACS 状态符合节点类型 | `sudo lspci -vvv` 看 `ACSCtl`；重启后再查一次（第 7 章） | 裸机没有 `SrcValid+`；虚拟机保留 ACS、网卡开 ATS |
| P2P 正确且够快 | `simpleP2P` 查正确性，`nvbandwidth` 测卡间带宽（第 7 章） | 最后一行 `Test passed`，带宽和同型号一致 |
| GPUDirect RDMA 生效 | `lsmod` 查 `nvidia-peermem` 或确认 DMA-BUF；`topo -m` 看 GPU 到网卡的符号（第 5 章） | 模块已加载，每张卡用同一 PCIe switch 下的网卡 |
| GDS 没有退回兼容模式 | `gdscheck.py -p`；`/etc/cufile.json` 的 `allow_compat_mode`；`cufile.log`（第 6 章） | 日志里没有 `cufile IO mode: POSIX` |

### 代码练习

进入 [`../11-pcie-gdr/`](../11-pcie-gdr/)，以下练习只需 Python 3.9+ 标准库即可直接运行：

1. **核对 PCIe Gen3–Gen6 编码峰值与 TLP 有效载荷分解**：运行 `python3 sim_pcie_bw.py peak` 确认 Gen3–5 均为 `128b/130b`（Gen5 x16 单向 63.015 GB/s）、Gen6 为 PAM4 FLIT（118.000 GB/s TLP 空间）；再对比 `python3 sim_pcie_bw.py h2d --gen gen5 --width 16 --mps 128` 与 `--mps 256`、`--mps 512`，观察 MPS 越小包头占比越高、有效载荷上限如何变化。
2. **对比 pinned 与可分页内存的解析模型**：运行 `python3 sim_pcie_bw.py pinned --gen gen5 --width 16 --host-memcpy-gbs 30` 与 `--host-memcpy-gbs 50`，理解可分页内存 H2D 带宽如何由 CPU 中转 `memcpy` 带宽与分片流水共同决定。
3. **解析真实 `nvidia-smi topo -m` 符号矩阵并切换 NCCL 级别**：先用 `python3 sim_topo.py parse sample_topo.txt --p2p-level PXB --gdr-level PIX` 检查 DGX H100 样例；再运行 `python3 sim_topo.py sample --profile pcie-dual-socket > /tmp/pcie_topo.txt`（或当前目录临时文件）并用 `--p2p-level PIX` 与 `--p2p-level PHB` 对比满足 P2P 的 GPU 对数变化（记得用完删掉临时文件）。
4. **跑通全部单元测试**：执行 `python3 test_pcie_gdr.py`，确认全部 7 条单元测试通过。

### 自测题

**1. 一张 Gen5 x16 的卡，H2D 的天花板怎么定？**

答：取三者中最小的：规格表的单向编码后带宽 63.015 GB/s[[1]](https://en.wikipedia.org/wiki/PCI_Express)，负载下 `nvidia-smi -q` 显示的 `Current` 代际和宽度对应的值（空闲时它可能降下来）[[3]](https://docs.nvidia.com/deploy/nvidia-smi/index.html)，同型号机器上 `bandwidthTest` 的实测。规格还要再扣 TLP 头和数据链路层约 8%–10% 的流控开销[[2]](https://www.cl.cam.ac.uk/research/srg/netos/projects/pcie-bench/neugebauer2018understanding.pdf)，所以不要拿 63 GB/s 当实测目标。

**2. `topo -m` 上两张卡是 `SYS`，NCCL 会怎么传？**

答：看 `NCCL_P2P_LEVEL`。它定义 NCCL 愿意用 P2P 的最大距离，没设时由 NCCL 按架构和环境自选[[4]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)。上限没到 `SYS`，这对卡之间就不走 P2P，改经主机内存中转。

**3. 只用 `taskset` 绑了 CPU，拷贝带宽没变，为什么？**

答：内存还按默认策略分配，pinned 缓冲可能在另一个节点。要同时用 `--membind` 把内存绑到 GPU 所在节点[[13]](https://man7.org/linux/man-pages/man8/numactl.8.html)，并在分配缓冲之前绑好。公开测量里，远端节点的代价集中在小块 DMA 读：64 字节读降 20%，512 字节读看不出差别[[2]](https://www.cl.cam.ac.uk/research/srg/netos/projects/pcie-bench/neugebauer2018understanding.pdf)。

**4. 裸机训练节点为什么不能开 IOMMU 翻译模式？**

答：CUDA 和驱动不支持开着 IOMMU 翻译模式的裸机 PCIe P2P，可能静默破坏显存[[5]](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/multi-gpu-systems.html)，且症状常常像框架 bug[[8]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/gpu_troubleshooting.html)。裸机用 `iommu=pt` 或关闭 IOMMU；虚拟机相反，开 IOMMU 并用 VFIO 直通。

**5. `topo -m` 是 `PIX`，卡间带宽却很低，甚至 NCCL 挂起，先查什么？**

答：查 ACS。ACS 打开时，switch 把所有点对点流量改道到根复合体，会显著降速甚至挂起[[8]](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/gpu_troubleshooting.html)，而 `topo -m` 看不出这种改道。用 `lspci -vvv` 找 `SrcValid+`；用 `NCCL_P2P_DISABLE` 关掉 P2P 再跑一次做对照。

**6. 应用改用了 cuFile，怎么确认真的走了 GDS？**

答：GDS 条件不满足时会退回 POSIX 兼容模式，程序照常运行。要查 `gdscheck.py -p` 的输出和 `/etc/cufile.json` 的 `allow_compat_mode`，并在 `cufile.log` 里确认没有 `cufile IO mode: POSIX`[[7]](https://docs.nvidia.com/gpudirect-storage/pdf/troubleshooting-guide.pdf)。

### 下一步

本篇处理的是一台机器里 GPU 和主机、网卡、存储之间的链路。这些路径理顺之后，下一个问题是同一台机器上的多个作业怎么分 GPU：MIG 把一张卡切成彼此隔离的实例，MPS 让多个进程共享一张卡。GPU-12（[GPU-12｜系统｜MIG、MPS 与容器](./12-sharing.md)）讲这两种共享方式和它们的隔离边界。

## 参考文献

按正文首次引用顺序编号，资料截至 2026 年 11 月中。

[1] Wikipedia. PCI Express [en.wikipedia.org/wiki/PCI_Express](https://en.wikipedia.org/wiki/PCI_Express)

[2] Neugebauer et al. Understanding PCIe performance for end host networking. SIGCOMM 2018 [www.cl.cam.ac.uk/research/srg/netos/projects/pcie-bench/neugebauer2018understanding.pdf](https://www.cl.cam.ac.uk/research/srg/netos/projects/pcie-bench/neugebauer2018understanding.pdf)

[3] NVIDIA. nvidia-smi documentation [docs.nvidia.com/deploy/nvidia-smi/index.html](https://docs.nvidia.com/deploy/nvidia-smi/index.html)

[4] NVIDIA. NCCL User Guide: Environment Variables [docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)

[5] NVIDIA. CUDA Programming Guide: Multi-GPU Systems [docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/multi-gpu-systems.html](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/multi-gpu-systems.html)

[6] NVIDIA. Developing a Linux Kernel Module using GPUDirect RDMA [docs.nvidia.com/cuda/gpudirect-rdma/index.html](https://docs.nvidia.com/cuda/gpudirect-rdma/index.html)

[7] NVIDIA. GPUDirect Storage Troubleshooting Guide [docs.nvidia.com/gpudirect-storage/pdf/troubleshooting-guide.pdf](https://docs.nvidia.com/gpudirect-storage/pdf/troubleshooting-guide.pdf)

[8] NVIDIA. NCCL User Guide: Troubleshooting (GPU Direct) [docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/gpu_troubleshooting.html](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/gpu_troubleshooting.html)

[9] NVIDIA. DGX H100/H200 User Guide: Introduction [docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html](https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html)

[10] NVIDIA. GH200 Grace Hopper Superchip [www.nvidia.com/en-us/data-center/grace-hopper-superchip/](https://www.nvidia.com/en-us/data-center/grace-hopper-superchip/)

[11] NVIDIA. Hopper Tuning Guide [docs.nvidia.com/cuda/hopper-tuning-guide/index.html](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html)

[12] NVIDIA. CUDA C++ Best Practices Guide [docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html)

[13] man7.org. numactl(8) [man7.org/linux/man-pages/man8/numactl.8.html](https://man7.org/linux/man-pages/man8/numactl.8.html)

[14] The Linux Kernel documentation. Kernel parameters [docs.kernel.org/admin-guide/kernel-parameters.html](https://docs.kernel.org/admin-guide/kernel-parameters.html)

[15] NVIDIA. GPUDirect Storage Design Guide [docs.nvidia.com/gpudirect-storage/pdf/design-guide.pdf](https://docs.nvidia.com/gpudirect-storage/pdf/design-guide.pdf)

[16] NVIDIA. GPUDirect Storage Overview Guide [docs.nvidia.com/gpudirect-storage/overview-guide/index.html](https://docs.nvidia.com/gpudirect-storage/overview-guide/index.html)

---

[在 Colab 里跑本章 CPU 练习](https://colab.research.google.com/github/zyaochen/zero-to-gpu/blob/main/colab/11-pcie-gdr.ipynb) · 上一章：[GPU-10｜系统｜显存管理](./10-memory-mgmt.md) · [目录](./README.md) · 下一章：[GPU-12｜系统｜MIG、MPS 与容器](./12-sharing.md)
