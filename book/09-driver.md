# GPU-09｜系统｜驱动、CUDA 兼容与 Xid

> 🎯 **这篇文档解决什么问题**：作业提交后起不来，或者跑到一半 GPU 报错退出，这两类问题不涉及性能调优，却最容易让整张卡、整个作业空转。前者多是驱动、CUDA 运行时和容器镜像的版本没对上；后者由驱动以 Xid 的形式写进内核日志，可能是应用的 bug，也可能是显存或链路的硬件问题。本篇按 NVIDIA 的兼容性文档、Xid 目录和显存错误管理文档，讲清怎样判断版本能不能配、Xid 该重启应用还是重置 GPU、显存出错的卡什么时候能继续用，以及恢复之后怎样验证再放回调度。

**使用方式**：第 1 章讲 CUDA 程序依赖的几层和启动时的初始化开销。第 2 到 4 章讲版本栈：三种兼容、前向兼容包、容器。第 5 到 7 章讲 Xid：怎么读、应用类的 13 和 31、显存类错误。第 8 章讲 DCGM 诊断，第 9 章给核对清单、代码练习和自测。

**代码**：配套目录 [`../09-driver/`](../09-driver/) 包含 [`sim_compat.py`](../09-driver/sim_compat.py)（向后兼容 / 次版本兼容 / 非单调前向兼容矩阵检查与 Jetson 规则）、[`sim_xid.py`](../09-driver/sim_xid.py)（真实 `NVRM: Xid (PCI:...): <code>` 日志解析与官方目录即时/调查动作分诊）和 [`test_driver.py`](../09-driver/test_driver.py)（14 条单元测试），只需 Python 标准库；[`check_node.sh`](../09-driver/check_node.sh) 用于在 GPU 节点上一键体检。

**主线位置**：GPU-00（[GPU-00｜索引｜从 0 开始 GPU 优化：路线、章节与练习](./README.md)）建立了时间账 $`T = T_{\text{compute}} + W_{\text{mem}} + W_{\text{host}} + W_{\text{comm}} + W_{\text{idle}}`$。GPU-01 到 GPU-08 处理的都是 kernel 跑起来以后的等待，GPU-08（[GPU-08｜硬件｜注意力内核](./08-attention.md)）讲完了注意力内核。本篇进入系统层，处理 $`W_{\text{idle}}`$ 里最贵的一类：环境不配套导致作业起不来，GPU 故障导致作业中断、节点下线。环境稳定之后，下一个问题是作业内部的显存分配，交给 GPU-10（[GPU-10｜系统｜显存管理](./10-memory-mgmt.md)）。

## 导读 · 先给结论

- **`nvidia-smi` 的 CUDA 版本是驱动支持的上限**。它已改名为 CUDA UMD Version，不是应用实际用的运行时版本；CUDA 13.4 起 Linux 驱动不再随工具包分发（第 1 章）[[1]](https://docs.nvidia.com/deploy/nvidia-smi/index.html)[[2]](https://docs.nvidia.com/deploy/cuda-compatibility/why-cuda-compatibility.html)。
- **新驱动跑旧程序没有条件，旧驱动跑新程序有条件**。同一主版本内是次版本兼容，CUDA 13.x 要 580 及以上的驱动，不能用 PTX JIT、要指定目标架构 SASS（第 2 章）[[3]](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html)[[4]](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html)。
- **跨主版本要查前向兼容矩阵**。只适用于数据中心 GPU 等平台；矩阵不单调，`cuda-compat-13-5` 在 535 上兼容、在 570 上不兼容（第 3 章）[[5]](https://docs.nvidia.com/deploy/cuda-compatibility/forward-compatibility.html)。
- **容器里驱动来自宿主机，运行时来自镜像**。官方镜像用 `NVIDIA_REQUIRE_CUDA` 声明要求，驱动不够时容器不启动（第 4 章）[[6]](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/docker-specialized.html)。
- **Xid 先看目录给的即时动作**。13、31、94 重启应用，79 重启机器，95 重置 GPU；Xid 154 直接汇总所需的恢复动作（第 5、6 章）[[7]](https://docs.nvidia.com/deploy/xid-errors/analyzing-xid-catalog.html)。
- **Ampere 起显存错误能隔离、能下线、能在重置时修**。已隔离的错误只杀遇到它的应用；行重映射最多 512 次，`pending` 期间其他应用照常运行（第 7 章）[[8]](https://docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/error-containment.html)[[9]](https://docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/row-remapping.html)[[10]](https://docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/error-recovery-and-response-flags.html)。
- **恢复之后先过诊断**。DCGM 诊断分四级，Hopper 8 卡系统上 `r1` 不到 2.5 秒、`r3` 不到 35 分钟（第 8 章）[[11]](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/dcgm-diagnostics.html)。

![起不来查版本栈，掉卡读 Xid，恢复之后先过诊断](assets/09-driver/fig-01.svg)

**与系列其他文档的分工**：GPU-11（[GPU-11｜系统｜PCIe、NUMA 与 GPUDirect](./11-pcie-gdr.md)）讲 PCIe 链路，Xid 79 和 32 的硬件侧排查会用到。GPU-12（[GPU-12｜系统｜MIG、MPS 与容器](./12-sharing.md)）讲 MIG 和容器切分。GPU-13（[GPU-13｜单机｜NVLink 与 NVSwitch](./13-nvlink.md)）讲 NVLink，Xid 74 属于那里。GPU-16（[GPU-16｜单机｜单机验收与调优](./16-node-burnin.md)）讲单机验收，DCGM 基线在那里展开。GPU-19（[GPU-19｜集群｜Kubernetes 上的 GPU：设备插件与拓扑感知调度](./19-k8s.md)）讲 Kubernetes 上的 GPU Operator，GPU-20（[GPU-20｜集群｜可靠性与可观测：故障、静默错误与 checkpoint](./20-reliability.md)）讲集群级的故障、静默错误和 checkpoint。

## 第 1 章 · 任务在等什么：起不来和掉卡

前面八篇处理的等待都发生在 kernel 跑起来以后。本篇处理更早、也更贵的一类：任务根本跑不起来，或者跑到一半 GPU 报错退出。前者多是驱动、CUDA 和容器的版本没对上，后者由驱动以 Xid 的形式写进内核日志。两者都让整张卡、甚至整个作业空转，记在时间账的 $`W_{\text{idle}}`$ 上，而且一停就是分钟到小时级。

### 一个 CUDA 程序依赖的几层

CUDA 兼容性文档的说法是，运行一个 CUDA 应用需要支持 CUDA 的 GPU，以及一个与构建该应用所用工具包兼容的驱动[[2]](https://docs.nvidia.com/deploy/cuda-compatibility/why-cuda-compatibility.html)。从下往上数有四层：

- **内核态驱动**：驱动包里的内核模块。`nvidia-smi` 里以前叫 Driver Version，现在已弃用，改叫 KMD Version[[1]](https://docs.nvidia.com/deploy/nvidia-smi/index.html)。
- **用户态 CUDA 驱动**：`libcuda.so`，和内核态组件同在驱动包里[[2]](https://docs.nvidia.com/deploy/cuda-compatibility/why-cuda-compatibility.html)。`nvidia-smi` 的 CUDA Version 也已弃用，改叫 CUDA UMD Version，含义是这个驱动支持的最高 CUDA 版本，通常但不总是系统上装的工具包版本[[1]](https://docs.nvidia.com/deploy/nvidia-smi/index.html)。
- **CUDA 运行时和库**：`libcudart`、cuBLAS、cuDNN 等，随应用或镜像一起分发。库之间也有依赖，例如每个 cuDNN 版本要求特定版本的 cuBLAS[[3]](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html)。
- **框架和应用**：PyTorch 这类框架带着自己编译时用的 CUDA 版本。

日常排障中最容易混淆的，就是把 `nvidia-smi` 右上角的 CUDA 版本当成“机器里装的 CUDA 版本”，顺手装了同版本框架结果报缺库或版本不匹配。那个数字只是驱动支持的上限，应用实际用的是自带的 `libcudart`。`deviceQuery` 会把两者并排打出来，例如 `CUDA Driver Version / Runtime Version 13.4 / 13.4`[[2]](https://docs.nvidia.com/deploy/cuda-compatibility/why-cuda-compatibility.html)，排障时应分别记录 KMD 版本、CUDA UMD 版本和应用实际加载的运行时版本。另外，从 CUDA 13.4 起，Linux 驱动不再随工具包一起分发，要单独获取[[2]](https://docs.nvidia.com/deploy/cuda-compatibility/why-cuda-compatibility.html)，装工具包时顺手升驱动的旧习惯也要改掉。

![一个 CUDA 程序依赖四层，nvidia-smi 的 CUDA 版本只是驱动的上限](assets/09-driver/fig-02.svg)

### 启动也要等：驱动初始化

还有一种不报错、只是慢的等待。在没有图形界面常驻的无头服务器上，所有 GPU 客户端退出后，驱动会把 GPU 去初始化[[12]](https://docs.nvidia.com/deploy/driver-persistence/overview.html)。下一个程序再碰这张卡时要重新初始化，因为要擦除 ECC，每张卡有 1 到 3 秒的启动开销；去初始化还会丢掉一部分非持久状态，下次初始化时回到默认值[[12]](https://docs.nvidia.com/deploy/driver-persistence/overview.html)。NVIDIA 提供了持久化守护进程 `nvidia-persistenced` 让 GPU 保持初始化，并明确后续开发和修复都集中在这个守护进程上[[13]](https://docs.nvidia.com/deploy/driver-persistence/persistence-daemon.html)。批量起短任务、频繁做健康检查的集群，必须确认它随系统常驻运行。

## 第 2 章 · 三种兼容：新驱动跑旧程序容易，旧驱动跑新程序有条件

升级驱动要停机、要验证，数据中心通常比工具包和框架升级得慢。所以最常遇到的问题是：驱动没动，镜像里的 CUDA 变新了，能不能跑。本章按 NVIDIA 的定义把兼容分成三种，讲清每种的条件和失败时的报错。

### 按驱动和运行时的新旧分三种

兼容性文档用 `libcuda.so` 和 CUDA 运行时的相对版本来划分[[2]](https://docs.nvidia.com/deploy/cuda-compatibility/why-cuda-compatibility.html)：

| CUDA 驱动相对运行时 | 兼容类型 | 要求 |
|---|---|---|
| 更新 | 向后兼容（backward） | 无 |
| 更旧，但主版本相同 | 次版本兼容（minor-version） | 不能用 PTX JIT，要有目标架构 SASS；`nvcc` 指定 `-arch=sm_xx` |
| 主版本更旧 | 前向兼容（forward-compat） | 额外的 `cuda-compat-X-Y` 兼容包（第 3 章） |

向后兼容是一直成立的：驱动对 CUDA 一直向后兼容[[14]](https://docs.nvidia.com/deploy/cuda-compatibility/frequently-asked-questions.html)，新驱动跑旧工具包构建的程序，不需要任何额外条件[[2]](https://docs.nvidia.com/deploy/cuda-compatibility/why-cuda-compatibility.html)。所以只要能升驱动，升到最新的生产分支是最省事的办法。

### 次版本兼容：同一个主版本内，有最低驱动

从 CUDA 11 开始，用同一主版本内任一工具包构建的应用，可以在不低于最低驱动版本的系统上运行，但功能集有限制[[3]](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html)。最低版本按主版本给出：CUDA 13.x 要 R580 及以上[[4]](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html)；CUDA 12.x 是 R525 到 R580 之间[[3]](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html)，最低确切版本是 525.60.13[[5]](https://docs.nvidia.com/deploy/cuda-compatibility/forward-compatibility.html)；CUDA 11.x 是 R450 到 R525 之间[[3]](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html)。文档里的例子是随 CUDA 13.0 发布的 580.65.06 驱动跑 13.4 的运行时，`deviceQuery` 打出 `13.0 / 13.4`，结果 PASS[[3]](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html)。

在这之前，CUDA 10.x 每个次版本都要求新的最低驱动，管理员每次都得升驱动[[3]](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html)。对照用的驱动分支表：CUDA 13.0 对应 R580，13.1 对应 R590，13.2 对应 R595，13.3 对应 R610，13.4 对应 R615，13.5 对应 R620[[4]](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html)。旧分支上只能用到旧的功能，13.5 的新功能和新平台要 R620 或更新的驱动[[4]](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html)。

![三种兼容：驱动越旧，条件越多](assets/09-driver/fig-03.svg)

### 次版本兼容的三个限制

不要误以为同一主版本内就能无条件混用——在旧驱动上常见某些模型能跑、自定义算子却加载报错，往往正是撞上了次版本兼容的三条硬限制：

- **功能受限**：依赖新驱动的新功能，在旧驱动上会返回 `cudaErrorCallRequiresNewerDriver`[[3]](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html)。应用应该显式检查返回值，管理员则需升级驱动。
- **PTX JIT 不能用**：只把设备代码编成 PTX 的应用在旧驱动上不能工作[[3]](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html)，因为旧驱动的 JIT 编译器读不懂新版 PTX。
- **必须指定目标架构 SASS**：`nvcc` 要带 `-arch=sm_xx`（或对应的 `-gencode`）参数[[3]](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html)，确保二进制里直接包含目标卡的 SASS。

驱动低于最低版本时，应用会在初始化时直接失败，例如 `deviceQuery` 报 `cudaGetDeviceCount returned 3` 和 `initialization error`[[3]](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html)。因此验证环境不能只看 `deviceQuery` 通过，还必须跑通应用自己的冒烟测试。

## 第 3 章 · 前向兼容包：跨主版本时，查矩阵而不是猜

驱动停在旧的主版本、应用要新的主版本，就要用前向兼容。前向兼容从 CUDA 10.0 开始提供[[5]](https://docs.nvidia.com/deploy/cuda-compatibility/forward-compatibility.html)，做法是在系统里多装一份新版本的用户态驱动库。本章讲这个包是什么、怎么装、什么时候不能用。

### 包里是什么，装到哪

前向兼容只适用于 NVIDIA 数据中心 GPU、部分 NGC Server Ready 的 RTX 卡和 Jetson[[5]](https://docs.nvidia.com/deploy/cuda-compatibility/forward-compatibility.html)，普通消费级卡不在其列。兼容包名为 `cuda-compat-<主版本>-<次版本>`，从与该 CUDA 版本配套的驱动生成，例如 `cuda-compat-13-5` 用 620 版驱动库构建，装到 `/usr/local/cuda-13.5/compat/` 下[[5]](https://docs.nvidia.com/deploy/cuda-compatibility/forward-compatibility.html)。包里包含 `libcuda.so`、PTX JIT 编译器等用户态库。

这个包只提供库，不会自动配置系统去找它们[[5]](https://docs.nvidia.com/deploy/cuda-compatibility/forward-compatibility.html)。必须显式通过 `export LD_LIBRARY_PATH=/usr/local/cuda-13.5/compat` 让应用加载新的 `libcuda.so`[[5]](https://docs.nvidia.com/deploy/cuda-compatibility/forward-compatibility.html)；装了包却没设路径，应用加载的仍是宿主机旧库，前向兼容等于没开。由于前向兼容定义在内核态驱动和用户态 CUDA 驱动之间，次版本兼容的 PTX JIT 限制在这里不再适用[[5]](https://docs.nvidia.com/deploy/cuda-compatibility/forward-compatibility.html)——需要 PTX JIT 的应用即使同主版本，也可以借助兼容包绕过第 2 章的限制。

### 支持矩阵：不是越新越好

兼容包和驱动分支的组合由一张官方支持矩阵规定。列是驱动分支：535 及以上（CUDA 12.2）、570 及以上（CUDA 12.8）、580 及以上（CUDA 13.0）、590、595、610、615、620[[5]](https://docs.nvidia.com/deploy/cuda-compatibility/forward-compatibility.html)。读表时要记住三条：

- **矩阵不是单调的**。`cuda-compat-13-5` 在 535、580、595、610、615 上兼容，但在 570 和 590 上**不兼容**[[5]](https://docs.nvidia.com/deploy/cuda-compatibility/forward-compatibility.html)。绝不能把兼容包当万能补丁装最新了事，也不能因为 13-5 能在 535 上用，就外推它在更新的 570 上也能用。
- **没列出的分支不支持**。表里没有的分支（如 R550、已停支分支和新功能分支）不是前向兼容的目标[[5]](https://docs.nvidia.com/deploy/cuda-compatibility/forward-compatibility.html)。
- **表格里的 X 只说明没有兼容包**。例如 12.4 的包与 535 兼容，对 550 不适用——因为 12.4 本来就和 550 原生配对，不需要额外兼容包；12.3 的包与 550 不兼容是因为它比驱动早，但 12.3 构建的程序天然受向后兼容保护[[5]](https://docs.nvidia.com/deploy/cuda-compatibility/forward-compatibility.html)。

用 [`../09-driver/sim_compat.py`](../09-driver/sim_compat.py) 查 R535 与 R570 搭配 `cuda-compat-13-5`，可以直观看到矩阵的非单调性：

```bash
python3 ../09-driver/sim_compat.py check --driver 535 --cudart 13.5 --compat-pkg cuda-compat-13-5
python3 ../09-driver/sim_compat.py check --driver 570 --cudart 13.5 --compat-pkg cuda-compat-13-5
```

```text
驱动 R535 + libcudart 13.5 + cuda-compat-13-5：✓ forward-compat
  理由：驱动 R535 + cuda-compat-13-5 命中前向兼容矩阵，可运行 libcudart 13.5
  生效 CUDA UMD/运行版本：13.5
  限制与说明：
    · 仅适用于数据中心 GPU、部分 NGC Server Ready RTX 及 Jetson（消费级卡报 804）
    · 必须显式设置 LD_LIBRARY_PATH=/usr/local/cuda-13.5/compat
    · 不含 OpenGL/Vulkan 互操作；驱动整体升级时应移除旧兼容包
驱动 R570 + libcudart 13.5 + cuda-compat-13-5：✗ incompatible
  理由：cuda-compat-13-5 与驱动分支 R570 不兼容（前向兼容矩阵不单调；cuda-compat-13-5 支持的分支：[535, 580, 595, 610, 615]）
  限制与说明：
    · 每次更换驱动分支必须查表，不能按版本号大小外推
    · 若强行加载会触发 803 (CUDA_ERROR_SYSTEM_DRIVER_MISMATCH)
```

![前向兼容矩阵不单调：同一个包，新驱动上反而可能不兼容](assets/09-driver/fig-04.svg)

### 报错码和部署方式

前向兼容只覆盖 CUDA，OpenGL、Vulkan 互操作这类需要内核态支持的功能不在其列[[5]](https://docs.nvidia.com/deploy/cuda-compatibility/forward-compatibility.html)。部署出错时有两个专门的错误码：`803`（`CUDA_ERROR_SYSTEM_DRIVER_MISMATCH`）表示内核态驱动与用户态 CUDA 驱动不匹配；`804`（`CUDA_ERROR_COMPAT_NOT_SUPPORTED_ON_DEVICE`）表示系统按前向兼容配置了，但当前 GPU 卡型不支持[[5]](https://docs.nvidia.com/deploy/cuda-compatibility/forward-compatibility.html)。

NVIDIA 推荐共享部署：系统里放一份版本最高的兼容包供所有工具包共用[[5]](https://docs.nvidia.com/deploy/cuda-compatibility/forward-compatibility.html)。按应用各自加载不同的包也可以，但旧的兼容包不支持新驱动——整机升级驱动时必须移除系统里旧的前向兼容包，并检查各应用启动脚本里的 `LD_LIBRARY_PATH`[[5]](https://docs.nvidia.com/deploy/cuda-compatibility/forward-compatibility.html)。每次配好之后，用 `deviceQuery` 确认显示的驱动版本已经切到兼容包的版本。

## 第 4 章 · 容器里的版本栈：驱动来自宿主机，运行时来自镜像

训练和推理大多跑在容器里。容器把第 1 章的四层拆成两半：内核态驱动和 `libcuda.so` 来自宿主机，运行时、库和框架来自镜像。本章看 NVIDIA Container Toolkit 怎么把这两半拼起来，以及版本不配套时容器为什么起不来。

### 驱动库是挂进来的

容器里的驱动库由 NVIDIA Container Toolkit 从宿主机挂载进去，挂哪些由 `NVIDIA_DRIVER_CAPABILITIES` 控制[[6]](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/docker-specialized.html)。不设时默认是 `utility` 和 `compute`[[6]](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/docker-specialized.html)：前者用于 `nvidia-smi` 和 NVML，后者用于 CUDA 和 OpenCL 应用。因此镜像里只带运行时、库和框架，绝对不要在镜像里重复装宿主机驱动。

### 镜像自带版本要求，驱动不够就不启动

官方 CUDA 镜像会设置 `NVIDIA_REQUIRE_CUDA` 声明需要的 CUDA 版本；宿主机驱动不足以运行这个版本时，容器在启动阶段就会被拦住[[6]](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/docker-specialized.html)。约束可以组合，空格分隔表示“或”，逗号分隔表示“且”，例如 `cuda>=11.0 driver>=450`[[6]](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/docker-specialized.html)。

`NVIDIA_DISABLE_REQUIRE` 可以一次关掉所有这类约束，但文档给它的适用范围极窄：仅限于用的是 CUDA 11.7 之前的旧基础镜像、又暂时不能换镜像的场景[[6]](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/docker-specialized.html)。图省事直接设 `NVIDIA_DISABLE_REQUIRE=true` 并不能解决版本不兼容，只是把启动期的清晰拦截拖延成运行时调用 CUDA 时的初始化崩溃或算子异常。

![容器里的版本栈：驱动来自宿主机，运行时来自镜像](assets/09-driver/fig-05.svg)

### 兼容在容器里照样成立

第 2、3 章的次版本兼容和前向兼容，在 NGC 框架容器和基于官方 CUDA 基础镜像的容器里都能用：这些镜像自带兼容库，容器工具包负责按宿主机驱动版本自动加载正确的库[[14]](https://docs.nvidia.com/deploy/cuda-compatibility/frequently-asked-questions.html)。

NGC 容器起不来时，常见报错类似 `This container was built for NVIDIA driver Release 450.51 or later, but version 418.126.02 was detected and compatibility mode is UNAVAILABLE`[[14]](https://docs.nvidia.com/deploy/cuda-compatibility/frequently-asked-questions.html)。文档给出的根因只有两个：宿主机驱动版本不满足要求，或者这台机器没有数据中心 GPU[[14]](https://docs.nvidia.com/deploy/cuda-compatibility/frequently-asked-questions.html)（前向兼容不适用）。排障时先读镜像的 `NVIDIA_REQUIRE_CUDA` 和宿主机的 KMD/UMD 版本，再对照第 2、3 章决定升驱动、换镜像还是启用兼容包。

## 第 5 章 · 读 Xid：先看目录给的动作，再决定查谁

GPU 在运行中出错，驱动会往内核日志写一条 Xid。本章讲 Xid 是什么、在哪看、怎么读，以及 NVIDIA 的 Xid 目录怎样把上百个编号归成几类处置动作。第 6、7 章再分别展开应用类和显存类 Xid。

### Xid 是一条线索，不是诊断结论

Xid 是 NVIDIA 驱动写到操作系统内核日志或事件日志里的错误报告[[15]](https://docs.nvidia.com/deploy/xid-errors/introduction.html)。它可能指向硬件问题、NVIDIA 软件问题，也可能是用户程序的问题，且同一个编号的含义在各驱动版本间保持一致[[15]](https://docs.nvidia.com/deploy/xid-errors/introduction.html)。单看 Xid 编号往往不足以直接定案，应把 Xid 分类当作进一步排查的起点[[15]](https://docs.nvidia.com/deploy/xid-errors/introduction.html)。NVSwitch 的错误另有一套 SXid，只适用于 Hopper 及更早的 GPU[[15]](https://docs.nvidia.com/deploy/xid-errors/introduction.html)。

在 Linux 上，Xid 进内核日志，按发行版不同落到 `journalctl`、`/var/log/messages` 或 `/var/log/syslog`；用 `NVRM: Xid` 去 `grep` 就能找全[[16]](https://docs.nvidia.com/deploy/xid-errors/working-with-xid-errors.html)。一条典型记录形如 `NVRM: Xid (0000:03:00): 14, Channel 00000001`：括号里是 PCI 总线、设备、功能号（不是数字 GPU 编号），`14` 是 Xid 编号，后面是该 Xid 的附加字段[[16]](https://docs.nvidia.com/deploy/xid-errors/working-with-xid-errors.html)。日志里第一条 Xid 前面还有一行带 GPU GUID 的记录[[16]](https://docs.nvidia.com/deploy/xid-errors/working-with-xid-errors.html)，用它把 PCI 地址精确对应到物理卡。

### 目录给两种动作：即时和调查

Ampere 及更新的 GPU 有一份官方 Xid 目录[[7]](https://docs.nvidia.com/deploy/xid-errors/analyzing-xid-catalog.html)，对每个 Xid 给出两列动作：**即时动作**是可以自动化执行的恢复动作，目标是尽快让系统恢复接任务；**调查动作**用于问题反复出现或不符合预期时的深入根因定位[[7]](https://docs.nvidia.com/deploy/xid-errors/analyzing-xid-catalog.html)。运维里最浪费算力的误操作就是“见 Xid 就下线送修”——Xid 13、31、43 绝大多数是应用 bug，盲目送修只会换来大量返厂无故障的空转卡。

| Xid | 含义 | 即时动作 | 调查动作 |
|---|---|---|---|
| 13 | 图形引擎异常 | `RESTART_APP` | 专门流程（第 6 章） |
| 31 | GPU 显存页错误 | `RESTART_APP` | 专门流程（第 6 章） |
| 43 | 应用触发软件故障，GPU 仍健康 | `IGNORE` | `CONTACT_SUPPORT` |
| 45 | 应用被终止后的清理 | 单独出现时 `RESTART_FM`，否则按伴随 Xid 处理 | 无 |
| 48 | 双比特 ECC 错误 | 专门流程（第 7 章） | 专门流程 |
| 63 / 64 | 行重映射记录成功 / 失败 | `IGNORE` / `RESET_GPU` | `IGNORE` / `CONTACT_SUPPORT` |
| 74 | NVLink 错误 | NVLink 专门流程 | `CONTACT_SUPPORT` |
| 79 | GPU 从总线上掉了 | `RESTART_BM` | `CONTACT_SUPPORT` |
| 92 | 单比特 ECC 错误率过高 | `IGNORE` | `CONTACT_SUPPORT` |
| 94 / 95 | 已隔离 / 未隔离的显存错误 | `RESTART_APP` / `RESET_GPU` | `IGNORE`（作为连带错误） |
| 119 | GSP RPC 超时 | `RESET_GPU` | `INVESTIGATE_SW` |

表中各行取自 Xid 目录[[7]](https://docs.nvidia.com/deploy/xid-errors/analyzing-xid-catalog.html)。几个常见细节：Xid 43 表示应用自己触发了故障，GPU 仍然健康；Xid 45 在 Ctrl-C、GPU 重置、`SIGKILL` 时都会出现，多数只是正常清理；Xid 79 常由 PCIe 链路硬件故障引起，要结合系统事件日志（SEL）和内核 PCIe 日志看；Xid 32 主要和 PCIe 信号质量有关，一般不是用户程序造成的[[7]](https://docs.nvidia.com/deploy/xid-errors/analyzing-xid-catalog.html)。

用 [`../09-driver/sim_xid.py`](../09-driver/sim_xid.py) 可以按真实 dmesg 格式模拟并直接解析官方目录给出的分级动作（也可以通过 `--log` 或 `--stdin` 喂入生产节点的真实内核日志）：

```bash
python3 ../09-driver/sim_xid.py simulate --code 13 --pci 0000:03:00
```

```text
示例内核日志行（真实 NVIDIA dmesg 格式）：
  Nov  4 10:45:23 gpu-node kernel: NVRM: Xid (PCI:0000:03:00): 13, pid=34812, name=python3, Graphics Exception: ESR 0x405840=0xa0040800

═══════════════════════════════════════════════════════════
PCI 0000:03:00  Xid 13：Graphics Engine Exception
═══════════════════════════════════════════════════════════
分类：app_or_compute
即时动作：RESTART_APP    调查动作：WORKFLOW_DEBUG_APP

含义：
  图形/计算引擎异常，典型原因是用户程序越界访问、非法指令或非法寄存器
...
处置与排查步骤：
  - 即时动作（RESTART_APP）：重启应用程序（无需重置 GPU 或重启节点）
  - 调查步骤 1：用 Compute Sanitizer memcheck 或 cuda-gdb 复现，定位非法访问代码行
  - 调查步骤 2：设 CUDA_DEVICE_WAITS_ON_EXCEPTION=1 出错后停住，再用 cuda-gdb 挂载排查
  - 调查步骤 3：前两步无结论且问题跟着卡走，再跑 DCGM 诊断并提交 bug
```

![Xid 目录的即时动作：多数只需重启应用](assets/09-driver/fig-06.svg)

### Xid 154：驱动直接告诉你该做什么

Xid 154 不单独出现，它和别的 Xid 一起记录，汇总这些 Xid 需要的最终恢复动作[[7]](https://docs.nvidia.com/deploy/xid-errors/analyzing-xid-catalog.html)。取值按严重程度分五级：`None`、`Drain P2P`、`Drain and Reset`、`GPU Reset Required`、`Node Reboot Required`[[7]](https://docs.nvidia.com/deploy/xid-errors/analyzing-xid-catalog.html)。`nvidia-smi` 能直接显示这个恢复动作，也能列出 ECC 计数（对应 Xid 48）和电源线状态（对应 Xid 54）[[16]](https://docs.nvidia.com/deploy/xid-errors/working-with-xid-errors.html)。写自动化运维脚本时，优先直接消费 Xid 154 的动作，比自己拼多条 Xid 规则更可靠。

需要上报支持时，以 root 运行 `nvidia-bug-report.sh` 收集日志；该脚本一般很快，但最长可能耗时一小时，卡住时加 `--safe-mode` 换安全收集路径[[16]](https://docs.nvidia.com/deploy/xid-errors/working-with-xid-errors.html)。疑似硬件问题时，联系硬件厂商走诊断流程[[16]](https://docs.nvidia.com/deploy/xid-errors/working-with-xid-errors.html)。

## 第 6 章 · Xid 13 和 31：先当应用的 bug 查

训练作业里最常见的 Xid 是 13 和 31。两者的即时动作都是重启应用，调查动作都指向专门调试流程[[7]](https://docs.nvidia.com/deploy/xid-errors/analyzing-xid-catalog.html)。本章把这个流程讲完整：怎样先排除应用自身的问题，什么时候才怀疑驱动和硬件。

### 两种 Xid 的含义

Xid 13 是图形/计算引擎异常，用于记录一般的用户程序故障，典型情况是越界访问、非法指令或非法寄存器；只有在罕见情况下才是硬件或系统软件 bug[[7]](https://docs.nvidia.com/deploy/xid-errors/analyzing-xid-catalog.html)。Xid 31 是 GPU 显存页错误，由 MMU 报出，通常是应用访问了非法地址（野指针、越界、释放后读写），罕见情况下源于驱动或硬件页表异常[[7]](https://docs.nvidia.com/deploy/xid-errors/analyzing-xid-catalog.html)。

这和 Xid 43 不同：43 表示应用触发了软件故障，必须终止，但 GPU 仍处于健康状态[[7]](https://docs.nvidia.com/deploy/xid-errors/analyzing-xid-catalog.html)。13 和 31 后面常跟着一条 45，那是驱动在清理被终止的应用[[7]](https://docs.nvidia.com/deploy/xid-errors/analyzing-xid-catalog.html)，不需要单独处理。遇到 Xid 13/31 切忌直接重启节点或重置 GPU——不仅白白浪费时间，作业换台机器还是会在同一步挂掉，反而把现场抹掉了。

### 目录建议的三步调试

对 13 和 31，官方目录给出的标准调查步骤一致[[7]](https://docs.nvidia.com/deploy/xid-errors/analyzing-xid-catalog.html)[[16]](https://docs.nvidia.com/deploy/xid-errors/working-with-xid-errors.html)：

```bash
# 步骤 1：用 Compute Sanitizer memcheck 插桩复现，精确到非法访存代码行
compute-sanitizer --tool memcheck python3 train.py

# 步骤 2：插桩太慢或仅大规模复现时，让异常现场挂起再用 cuda-gdb 挂载
CUDA_DEVICE_WAITS_ON_EXCEPTION=1 python3 train.py
# 另开终端挂载对应进程 PID
cuda-gdb --pid <PID>
```

如果前两步都查不出应用问题，再进入步骤 3 怀疑驱动或硬件并提交 bug[[7]](https://docs.nvidia.com/deploy/xid-errors/analyzing-xid-catalog.html)。

![Xid 13 和 31：先当应用的 bug 查，查不出再怀疑硬件](assets/09-driver/fig-07.svg)

### 怎样判断问题跟着作业走还是跟着卡走

按目录逻辑整理的一套交叉验证顺序（建议）：

- 同一个作业换到别的卡、别的节点上跑。在别处同样出错，说明问题跟着作业走，基本是应用或框架的问题。
- 同一张卡上换别的作业。只有这张卡出错，说明问题跟着卡走，进一步检查这张卡是否有显存类 Xid（第 7 章）并跑 DCGM 诊断（第 8 章）。
- Xid 13 和 31 同时伴随 48、94、95 这类显存错误时，先按第 7 章处理显存错误，13 和 31 可能只是坏页引发的连带结果。

## 第 7 章 · 显存错误：先隔离、再下线、等重置时修

HBM 出现不可纠正的 ECC 错误时，老一代 GPU 只能整卡重置。从 Ampere 开始，NVIDIA 加了三层机制：错误隔离、动态页下线、行重映射。本章讲这三层分别做什么、对应哪些 Xid，以及运维上什么时候可以让卡继续跑、什么时候必须排空重置。

### 第一、二层：错误隔离只杀遇到错误的应用，坏页不再分配

在 Volta 这类旧架构上，不可纠正的 ECC 错误会影响当时在跑的所有 GPU 负载[[8]](https://docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/error-containment.html)。从 Ampere 架构的数据中心 GPU 开始，影响限定在遇到错误的应用上，其余负载在精度和性能上都不受影响，也可以继续启动新的负载[[8]](https://docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/error-containment.html)。但仍有少数不可纠正的错误隔离不住（如落在共享硬件区域），可能影响卡上所有负载[[8]](https://docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/error-containment.html)。

两种结果对应两个 Xid：Xid 94 是已隔离的错误，即时动作是重启遇到错误的应用；Xid 95 是未隔离的错误，影响多个应用，必须重置 GPU 后才能重启应用[[7]](https://docs.nvidia.com/deploy/xid-errors/analyzing-xid-catalog.html)。日志末尾的 `RST` 字段直接给出答案：已隔离时是 `RST: No`，未隔离时是 `RST: Yes`[[17]](https://docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/user-visible-statistics.html)。

第二层是动态页下线。驱动定位到出错的显存页后，把这一页标为不可用[[18]](https://docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/dynamic-page-offlining.html)，正在运行和新启动的程序都不会再分配到它。支持动态页下线的 GPU，大多数不可纠正的 ECC 错误不需要立即重置就能恢复[[18]](https://docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/dynamic-page-offlining.html)。

### 第三层：行重映射，重置时用备用行修好

DRAM 的每个 bank 都有硬件备用行[[9]](https://docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/row-remapping.html)。行重映射用备用行替换退化的存储单元，需要一次 GPU 重置才生效，生效后在卡的整个寿命内保持[[9]](https://docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/row-remapping.html)。旧 GPU 的页退休最多 64 次，行重映射最多支持 512 次[[9]](https://docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/row-remapping.html)。在常规维护窗口重置时，行重映射在硬件层面修好显存，地址空间里不留空洞，之前下线的页也被收回[[19]](https://docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/response-to-uncorrectable-contained-ecc-errors.html)。Xid 63 表示一条重映射记录成功写入 InfoROM，Xid 64 表示写入失败[[17]](https://docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/user-visible-statistics.html)；目录给 63 的即时动作是 `IGNORE`，给 64 的是 `RESET_GPU`[[7]](https://docs.nvidia.com/deploy/xid-errors/analyzing-xid-catalog.html)。

![显存错误三层处理：先隔离，再下线，重置时修](assets/09-driver/fig-08.svg)

### 什么时候能继续跑，什么时候要排空

行重映射挂起时会设置 `pending` 标志，表示下次重置时执行；即使标志已设，不受影响的应用照常运行，新负载也能启动[[10]](https://docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/error-recovery-and-response-flags.html)。因此一看到 `pending` 或 Xid 63 就把整台节点摘除下线，只会制造大量不必要的空转和维护积压。正确做法是按恢复动作标志分级处置[[10]](https://docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/error-recovery-and-response-flags.html)：

- **Reset**：终止该卡上所有 GPU 进程，用 `nvidia-smi -r` 重置，再启动新进程。
- **Reboot**：故障可能让操作系统处于不一致状态，要重启操作系统。
- **Drain and Reset**：卡暂时以降低的容量运行（部分显存被下线），停止调度新任务，存量任务跑完或到 checkpoint 后再重置。

Xid 48 是不可纠正的双比特 ECC 错误，要重置 GPU 或重启节点才能清除；它单独出现时即时动作是重置 GPU，和 63 或 64 一起出现时是排空再重置[[7]](https://docs.nvidia.com/deploy/xid-errors/analyzing-xid-catalog.html)。Xid 171、172 是对 48 的补充，分别标明错误发生在 DRAM 还是 SRAM[[17]](https://docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/user-visible-statistics.html)。

### 什么时候该换卡

行重映射失败标志（`failure`）被设置、并经 Field Diagnostic 确认时，满足 RMA 条件[[20]](https://docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/rma-policy-thresholds-for-row-remapping.html)。触发失败标志的情况有三种[[20]](https://docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/rma-policy-thresholds-for-row-remapping.html)：某个 bank 已有 8 行因不可纠正错误被重映射，又来一次；对已经重映射过的行再次重映射；不可纠正错误的重映射累计达到 512 次。Blackwell 上，同一 bank 第三次因不可纠正错误重映射时，如果有备用通道，会触发 HBM 通道修复[[20]](https://docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/rma-policy-thresholds-for-row-remapping.html)。SRAM 另有阈值：奇偶校验保护的 SRAM 在同一地址 bank 内超过 4 次，SECDED 保护的超过 2 次[[20]](https://docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/rma-policy-thresholds-for-row-remapping.html)。

查看这些状态用 `nvidia-smi -q -d ROW_REMAPPER` 或 `--query-remapped-rows`[[1]](https://docs.nvidia.com/deploy/nvidia-smi/index.html)。注意计数是 InfoROM 里的记录数，不是硬件里已经生效的重映射数[[17]](https://docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/user-visible-statistics.html)。分桶计数显示每个 bank 还剩多少备用行，文档里的例子有 640 个 bank 全在 Max 档，也有 635 个 bank 剩 8 行、3 个剩 7 行、2 个只剩 1 行的退化卡[[17]](https://docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/user-visible-statistics.html)。

## 第 8 章 · 放回调度之前：DCGM 诊断分四级

前三章的处置都以“恢复”结束：重启应用、重置 GPU、重启节点。如果只在节点上架时跑一次检查，故障恢复后不做验收就直接放回调度，坏卡就会变成“黑洞节点”，反复把接上去的作业在几分钟内拖死。NVIDIA 的 DCGM 诊断就是用来把这道关的，在负载部署前后评估节点就绪程度[[11]](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/dcgm-diagnostics.html)。

### 四个级别，耗时差三个数量级

`dcgmi diag` 用 `-r` 指定级别，高级别包含低级别的全部测试[[11]](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/dcgm-diagnostics.html)。文档在 Hopper 系统上测得的耗时上限[[11]](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/dcgm-diagnostics.html)：

| 级别 | 4 卡系统 | 8 卡系统 | 文档建议的用途 |
|---|---|---|---|
| `r1` Short | 2.5 秒以内 | 2.5 秒以内 | 就绪检查 |
| `r2` Medium | 2.5 分钟以内 | 10.5 分钟以内 | 失败后的收尾检查 |
| `r3` Long | 10 分钟以内 | 35 分钟以内 | 管理员事后检查 |
| `r4` Extra Long | 45 分钟以内 | 2.25 小时以内 | 管理员事后检查 |

按文档插件表，`software` 在四个级别都跑，`pcie`、`memory`、`memory_bandwidth` 在三个级别跑，`diagnostic` 在三、四级跑[[11]](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/dcgm-diagnostics.html)。`diagnostic` 默认以高功耗、高吞吐压测五分钟，同时监控 Xid、温度越限、不可纠正显存错误，并校验读写数据正确性[[11]](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/dcgm-diagnostics.html)。

```bash
# 显存行重映射与恢复状态查询
nvidia-smi -q -d ROW_REMAPPER

# 作业前置就绪检查（< 2.5 秒）与作业异常后收尾检查
dcgmi diag -r 1
dcgmi diag -r 2

# 硬件 Xid / GPU 重置后的长压测（8 卡预留 >= 35 分钟，可自定义压测时长）
dcgmi diag -r 3 -p diagnostic.test_duration=300.0
```

![DCGM 诊断四级：8 卡系统上从 2.5 秒到 2.25 小时](assets/09-driver/fig-09.svg)

### 按时机选级别

按文档各级别用途整理的一套集群运维节奏（建议）：

- **每个作业开始前**：跑 `r1`。两秒多的代价可以接受，能挡住驱动没加载、卡不可见这类低级问题。
- **作业因 GPU 错误失败后**：跑 `r2` 作为收尾，通过则放回调度，不通过自动摘除转人工。
- **Xid 指向硬件、或 GPU 重置之后**：跑 `r3`，覆盖压测和显存带宽，8 卡机预留半小时以上。
- **新节点上线、返修回来**：跑 `r3` 或 `r4`，保存输出作为这台机器的健康基线。显存类的 RMA 判定另由 Field Diagnostic 完成（第 7 章）[[20]](https://docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/rma-policy-thresholds-for-row-remapping.html)。

## 第 9 章 · 上线前核对清单、代码练习与自测

把前八章的版本兼容判定、容器约束、Xid 分级与 DCGM 复测压成一张核对清单，再通过配套脚本动手演练一遍。

### 核对清单

| 检查项 | 怎样查 | 通过的标志 |
|---|---|---|
| 驱动版本记录在案 | `nvidia-smi -q` 记 KMD Version 和 CUDA UMD Version；`deviceQuery` 看驱动和运行时版本（第 1 章） | 每类机型的驱动分支统一，有记录 |
| 持久化守护进程在运行 | 确认 `nvidia-persistenced` 随系统启动（第 1 章） | 短任务启动不再有每卡 1 到 3 秒的初始化 |
| 镜像与驱动的兼容类型已判定 | 对照驱动分支表和最低驱动（第 2 章） | 向后兼容或次版本兼容；后者确认编出 SASS、不依赖 PTX JIT |
| 前向兼容按矩阵配置 | 查“兼容包 × 驱动分支”一格，设置 `LD_LIBRARY_PATH`（第 3 章） | 格子是兼容；`deviceQuery` 显示兼容包的版本 |
| 容器版本约束生效 | 读镜像的 `NVIDIA_REQUIRE_CUDA`，不随意设 `NVIDIA_DISABLE_REQUIRE`（第 4 章） | 驱动不够时容器起不来，而不是跑到一半报错 |
| Xid 采集和自动处置 | `grep "NVRM: Xid"`，按目录的即时动作和 Xid 154 处置（第 5 章） | 每条 Xid 有卡、作业、动作的记录 |
| 应用类 Xid 有调试路径 | `memcheck`、`cuda-gdb`、`CUDA_DEVICE_WAITS_ON_EXCEPTION`（第 6 章） | 13、31 能定位到代码行 |
| 显存错误分级处置 | `nvidia-smi -q -d ROW_REMAPPER`；读恢复动作标志（第 7 章） | `pending` 并入维护窗口，`failure` 走 RMA |
| 恢复后过诊断 | 作业前 `r1`，失败后 `r2`，硬件问题后 `r3`（第 8 章） | 通过才放回调度 |

### 代码练习

进入 [`../09-driver/`](../09-driver/)，以下 CPU 练习只需 Python 3.9+ 标准库即可运行：

1. **验证三种兼容规则与非单调矩阵**：运行 `python3 sim_compat.py jumps` 纵览 9 组典型组合（含向后兼容、`R580 + 13.4` 与 `R515 + 11.8` 的次版本兼容限制、`R535` 兼容而 `R570` 不兼容 `cuda-compat-13-5` 的反例，以及未列入矩阵的 `R550`）；再用 `python3 sim_compat.py jetson --jetpack 6.0 --container-cuda 12.6` 查看 Jetson 规则。
2. **演练真实格式 Xid 日志分诊**：运行 `python3 sim_xid.py catalog --filter ecc_memory` 对照 Xid 48/63/64/92/94/95 的即时动作与调查动作，再分别执行 `python3 sim_xid.py simulate --code 94`、`--code 95`、`--code 79` 和 `--code 154`，对比 `RESTART_APP`、`RESET_GPU` 与 `RESTART_BM` 的分界。
3. **解析内核日志并跑通全部单测**：尝试用 `echo "Nov 4 10:45:23 n1 kernel: NVRM: Xid (PCI:0000:1b:00): 95, Uncontained: LTC (0, 0) ECC Uncorrected Error. RST: Yes" | python3 sim_xid.py parse --stdin` 测试日志管道解析，最后运行 `python3 test_driver.py` 确认全部 14 条单元测试通过。在生产 GPU 节点上可直接执行 [`check_node.sh`](../09-driver/check_node.sh) 汇总驱动、ECC 与 dmesg Xid 状态。

### 自测题

**1. `nvidia-smi` 显示 CUDA 13.4，为什么镜像里的 CUDA 13.5 程序可能起不来？**

答：那个数字是驱动支持的最高 CUDA 版本（CUDA UMD Version），不是运行时版本[[1]](https://docs.nvidia.com/deploy/nvidia-smi/index.html)。13.4 对应 R615 分支，13.5 对应 R620[[4]](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html)。同属 13.x，次版本兼容让程序有机会在 R615 上运行，但用到需要新驱动的功能会报 `cudaErrorCallRequiresNewerDriver`，依赖 PTX JIT 的部分也不能用[[3]](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html)。

**2. 驱动是 535，要跑 CUDA 13.5 的程序，怎么办？**

答：跨主版本，需要前向兼容。前提是数据中心 GPU；查矩阵，`cuda-compat-13-5` 在 535 上是兼容的，装包后把 `/usr/local/cuda-13.5/compat` 加进 `LD_LIBRARY_PATH`[[5]](https://docs.nvidia.com/deploy/cuda-compatibility/forward-compatibility.html)。

**3. 同一个 `cuda-compat-13-5`，换到 570 驱动上为什么不行？**

答：矩阵不单调，13-5 这一行在 570 和 590 上标的是不兼容[[5]](https://docs.nvidia.com/deploy/cuda-compatibility/forward-compatibility.html)。每次换驱动分支都要重新查表。

**4. 容器报“compatibility mode is UNAVAILABLE”，先查什么？**

答：文档给的原因是宿主机驱动版本不对，或机器上没有数据中心 GPU[[14]](https://docs.nvidia.com/deploy/cuda-compatibility/frequently-asked-questions.html)。先查宿主机驱动是否满足镜像的 `NVIDIA_REQUIRE_CUDA`[[6]](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/docker-specialized.html)，再查卡型。

**5. 训练作业报 Xid 13，要不要重置 GPU？**

答：不用。目录给的即时动作是重启应用[[7]](https://docs.nvidia.com/deploy/xid-errors/analyzing-xid-catalog.html)。Xid 13 典型是越界访问，先用 `memcheck` 或 `cuda-gdb` 定位，必要时设 `CUDA_DEVICE_WAITS_ON_EXCEPTION=1` 后连调试器。

**6. 一张 A100 报 Xid 94，同时 row remapping pending，要不要立刻下线？**

答：不用立刻下线。94 是已隔离的错误，重启受影响的应用即可[[7]](https://docs.nvidia.com/deploy/xid-errors/analyzing-xid-catalog.html)；`pending` 期间其他应用照常运行，修复在下次重置时完成[[10]](https://docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/error-recovery-and-response-flags.html)，可以并入维护窗口。如果恢复动作标志是 `Drain and Reset`，就停止调度新任务，等存量跑完再重置。

### 下一步

环境对上、故障能处置之后，作业才算真正在 GPU 上稳定运行。接下来的等待发生在作业内部：显存怎么分配、碎片怎么来、OOM 之后怎么办。GPU-10（[GPU-10｜系统｜显存管理](./10-memory-mgmt.md)）讲显存管理。

## 参考文献

按正文首次引用顺序编号，资料截至 2026 年 11 月中。

[1] NVIDIA. nvidia-smi documentation [docs.nvidia.com/deploy/nvidia-smi/index.html](https://docs.nvidia.com/deploy/nvidia-smi/index.html)

[2] NVIDIA. CUDA Compatibility: Why CUDA Compatibility [docs.nvidia.com/deploy/cuda-compatibility/why-cuda-compatibility.html](https://docs.nvidia.com/deploy/cuda-compatibility/why-cuda-compatibility.html)

[3] NVIDIA. CUDA Compatibility: Minor Version Compatibility [docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html)

[4] NVIDIA. CUDA Toolkit Release Notes [docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html)

[5] NVIDIA. CUDA Compatibility: Forward Compatibility [docs.nvidia.com/deploy/cuda-compatibility/forward-compatibility.html](https://docs.nvidia.com/deploy/cuda-compatibility/forward-compatibility.html)

[6] NVIDIA Container Toolkit. Specialized Configurations with Docker [docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/docker-specialized.html](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/docker-specialized.html)

[7] NVIDIA. Xid Errors: Analyzing Xid Errors with the Xid Catalog [docs.nvidia.com/deploy/xid-errors/analyzing-xid-catalog.html](https://docs.nvidia.com/deploy/xid-errors/analyzing-xid-catalog.html)

[8] NVIDIA. GPU Memory Error Management: Error Containment [docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/error-containment.html](https://docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/error-containment.html)

[9] NVIDIA. GPU Memory Error Management: Row Remapping [docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/row-remapping.html](https://docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/row-remapping.html)

[10] NVIDIA. GPU Memory Error Management: Error Recovery and Response Flags [docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/error-recovery-and-response-flags.html](https://docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/error-recovery-and-response-flags.html)

[11] NVIDIA. DCGM User Guide: DCGM Diagnostics [docs.nvidia.com/datacenter/dcgm/latest/user-guide/dcgm-diagnostics.html](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/dcgm-diagnostics.html)

[12] NVIDIA. Driver Persistence: Overview [docs.nvidia.com/deploy/driver-persistence/overview.html](https://docs.nvidia.com/deploy/driver-persistence/overview.html)

[13] NVIDIA. Driver Persistence: Persistence Daemon [docs.nvidia.com/deploy/driver-persistence/persistence-daemon.html](https://docs.nvidia.com/deploy/driver-persistence/persistence-daemon.html)

[14] NVIDIA. CUDA Compatibility: Frequently Asked Questions [docs.nvidia.com/deploy/cuda-compatibility/frequently-asked-questions.html](https://docs.nvidia.com/deploy/cuda-compatibility/frequently-asked-questions.html)

[15] NVIDIA. Xid Errors: Introduction [docs.nvidia.com/deploy/xid-errors/introduction.html](https://docs.nvidia.com/deploy/xid-errors/introduction.html)

[16] NVIDIA. Xid Errors: Working with Xid Errors [docs.nvidia.com/deploy/xid-errors/working-with-xid-errors.html](https://docs.nvidia.com/deploy/xid-errors/working-with-xid-errors.html)

[17] NVIDIA. GPU Memory Error Management: User Visible Statistics [docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/user-visible-statistics.html](https://docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/user-visible-statistics.html)

[18] NVIDIA. GPU Memory Error Management: Dynamic Page Offlining [docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/dynamic-page-offlining.html](https://docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/dynamic-page-offlining.html)

[19] NVIDIA. GPU Memory Error Management: Response to Uncorrectable Contained ECC Errors [docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/response-to-uncorrectable-contained-ecc-errors.html](https://docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/response-to-uncorrectable-contained-ecc-errors.html)

[20] NVIDIA. GPU Memory Error Management: RMA Policy Thresholds for Row Remapping [docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/rma-policy-thresholds-for-row-remapping.html](https://docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/rma-policy-thresholds-for-row-remapping.html)

---

[在 Colab 里跑本章 CPU 练习](https://colab.research.google.com/github/zyaochen/zero-to-gpu/blob/main/colab/09-driver.ipynb) · 上一章：[GPU-08｜硬件｜注意力内核](./08-attention.md) · [目录](./README.md) · 下一章：[GPU-10｜系统｜显存管理](./10-memory-mgmt.md)
