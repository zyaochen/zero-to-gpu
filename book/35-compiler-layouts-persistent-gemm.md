# GPU-35｜硬件｜编译器 Layout 建模与九步高性能 GEMM：从 Swizzle、Persistent Kernel 到动态扫描

> 🎯 **这篇文档解决什么问题**：在 Hopper 与 Blackwell 时代，单靠调大矩阵分块再也吃不满 1,400 TFLOPS 以上的张量核，真正决定算子跑在峰值的 2% 还是 95% 的，是编译器对片上 Layout、XOR Swizzle、异步多级流水线与跨线程角色分工的精确建模，以及面对不规则变长负载时的动态并行调度能力。本篇沿着「Layout 建模、九步 Blackwell GEMM 演进、Gluon 显式访存与进阶 Triton 算子、三级并行前缀扫描与变长压缩」四个台阶，把时间账里的 $`W_{\text{mem}}`$、$`W_{\text{host}}`$ 与 $`W_{\text{idle}}`$ 逐层拆清并落到可运行的纯标准库模拟器中。

**使用方式**：第 1 章拆解现代底层编译器 IR（如 TVM TIRx）描述张量布局与 Swizzle 的三个核心设计决定；第 2 章以 B200 上 $`4096^3`$ FP16 GEMM 为主线，逐一量化九步优化如何实现 744.7 倍提速并指出每步同步陷阱；第 3 章剖析 Triton Gluon 的显式 `BlockedLayout` 与缓存行带宽墙；第 4 章拆解 Grouped GEMM、Persistent Matmul 与 `dot_scaled` 块缩放低精度矩阵乘；第 5 章用三级并行前缀扫描与 RLE 压缩解压补齐动态变长算子的 GPU 调度基元；第 6 章给出模拟器真实运行输出、工程排查清单与自测题。

**代码**：配套目录 [`35-compiler-layouts-persistent-gemm/`](../35-compiler-layouts-persistent-gemm/) 包含 `sim_layout_gemm_scan.py`（九步 GEMM 账本与相位校验、SMEM 32-Bank XOR Swizzle 冲突统计、Gluon `BlockedLayout` 平铺与广播计算器、`dot_scaled` 物理字节偏移、Grouped GEMM 静态持久调度均衡度、三级并行前缀扫描与 RLE 编解码）和 `test_gpu35.py`（纯 Python 3.10+ 标准库，CPU 直接运行），在线运行见 [Colab 入口](https://colab.research.google.com/github/zyaochen/zero-to-gpu/blob/main/colab/35-compiler-layouts-persistent-gemm.ipynb)。

**🧭 主线位置**：在 GPU-00（[GPU-00｜索引｜从 0 开始 GPU 优化：路线、章节与练习](./README.md)）的时间账 $`T = T_{\text{compute}} + W_{\text{mem}} + W_{\text{host}} + W_{\text{comm}} + W_{\text{idle}}`$ 中，GPU-05（[GEMM 逐步优化](./05-gemm.md)）讲经典分块，GPU-06（[Tensor Core 与低精度](./06-tensor-core.md)）讲低精度指令，GPU-07（[Triton、CUTLASS 与 CuTe DSL](./07-dsl.md)）对比三类 DSL，GPU-33（[Tensor Core 三代跃迁](./33-tensor-core-generations.md)）解释每代重写内核的物理根源。本篇把这四章往编译器底层与现代 Blackwell 编程实践推进一层：看清 Layout 怎样直接决定硬件吞吐、九步演进怎样逐层消灭 $`W_{\text{mem}}`$ 与 $`W_{\text{idle}}`$，以及不规则算子怎样借助扫描原语消除负载空转。

## 导读：先给结论

- **三个正交抽象维度（第 1 章）**：任何现代片上分块操作都由作用域（Scope，谁发起）、布局（Layout，元素落到哪）与派发（Dispatch，走哪条硬件引擎）共同定义；把物理复制作为一等公民、用具名硬件轴直接映射 `TLane` 与 `TCol`、再把非仿射 XOR Swizzle 独立成复合对象，才能无失真表达现代张量核。
- **九步演进的两次关键跃迁（第 2 章）**：在锁频 B200（148 SM）上跑 $`4096^3`$ FP16 矩阵乘，从单 Tile 基线 70.0 ms 演进到双 MMA Consumer 的 0.094 ms（1,462.1 TFLOPS，744.7 倍提速），最大单步跃迁在 Step 4 用单线程 TMA 替换标量拷贝（142.9 倍），后半程靠 Warp Specialization、2-CTA Cluster 与共享 B Tile 将宏分块算术强度从 64.0 推高至 170.7 FLOP/B。
- **持久化同步的相位奇偶约束（第 2 章）**：Persistent Kernel 跨输出块复用 `mbarrier` 时，必须保证每轮 K 维迭代结束后屏障相位准确归零，即 `K_TILES` 必须被 `2 * PIPE_DEPTH` 整除；漏翻相位位不会触发报错，却会让下一轮 `try_wait` 立即返回并产出静默错结果。
- **显式 Layout 决定八倍带宽差（第 3 章）**：在 8 TB/s HBM3e 硬件上，缺乏显式块布局的标量拷贝仅跑出 0.67 TB/s（峰值的 8.3%），转置维度未对齐主合并轴的布局仅 0.77 TB/s；把 `BlockedLayout` 对齐到 128 字节缓存行后带宽直冲 6.59 TB/s，同时需盯紧大张量平铺带来的寄存器膨胀与小张量跨 Warp 广播副本。
- **三类进阶 Triton 算子各消一项等待（第 4 章）**：Grouped GEMM 用固定 `NUM_SM` 静态步进领取多问题全局队列消掉 $`W_{\text{host}}`$；Persistent Matmul 把网格压到 SM 数量并用分组顺序提升 L2 复用消掉 $`W_{\text{idle}}`$；Block-Scaled Matmul（`dot_scaled`）按 16 或 32 元素微块在片上反缩放并要求 K 偏移按物理存储字节推进，压薄 $`W_{\text{mem}}`$。
- **三级扫描化解变长负载倾斜（第 5 章）**：面对输出偏移不规则的压缩与稀疏路由任务，先用 0/1 边界标记配合 Warp Shuffle、Block 共享内存与 Grid 递归三层扫描实现零原子竞争写回；解压端采用「1 线程负责 1 输出元素 + `upper_bound` 二分查找」的输出中心调度，彻底消灭长短段不均导致的 SM 空转。

📎 与系列其他文档的分工：GPU 硬件存储层级与延迟隐藏基础见 GPU-01（[GPU 架构](./01-arch.md)）；Roofline 脊点计算方法见 GPU-02（[性能账本](./02-ledger.md)）；传统共享内存分块与 Bank 冲突入门见 GPU-04（[访存与归约](./04-memory.md)）与 GPU-05（[GEMM 逐步优化](./05-gemm.md)）；跨芯片 TPU Pallas 与通信计算重叠流水线见下一篇 GPU-36（[TPU 底层编程与 Collective Matmul](./36-tpu-pallas-collective-matmul.md)）。

## 第 1 章 编译器 Layout 建模的三个核心设计决定

早期 GPU 编译器（如传统 TensorIR 与初级循环调度器）把内存看成平坦一维地址加嵌套循环下标，把线程映射和同步隐藏在自动优化 pass 里。进入 Hopper 与 Blackwell 世代后，异步张量搬运引擎 TMA、片上张量内存 TMEM、2-CTA 协同集群与细粒度块缩放指令全部对元素在寄存器与共享内存中的物理坐标提出了严格要求，平坦线性地址抽象彻底失灵。

![现代内核编译器用作用域、布局与派发三个正交轴描述张量操作](assets/35-compiler-layouts-persistent-gemm/fig-01.svg)

以新一代硬件原生编译器中间表示（如 TVM TIRx 与 CuTe 布局代数体系）为例，任何片上分块操作都由三个正交轴精确定义：**Scope**（作用域）标明由谁执行（单 elected 线程发起 TMA 或异步 MMA，整个 Warpgroup 协同写回，还是 2-CTA Cluster 协作）；**Layout**（布局）标明张量逻辑坐标怎样映到物理硬件坐标；**Dispatch**（派发）决定降级到哪条微架构指令路径（例如 `tma` 或 `tcgen05`）。围绕 Layout 建模，编译器必须做出三个决定性取舍。

### 1.1 决定一：物理副本成为一等公民

传统步长张量常用「将某一维步长设为 0」的技巧来表达广播，但在底层内核代码生成阶段，把「多逻辑坐标指向同一物理槽」和「同一逻辑数据在多个物理寄存器窗口持有独立副本」混为一谈，会导致编译器无法区分内存别名与广播并发。

现代 `TileLayout` 把布局显式拆为分片映射 $`D(x)`$、物理副本集 $`R`$ 与常量偏移 $`O`$ 三部分：

$$
L(x) = \{\, D(x) + r + O \mid r \in R \,\}
$$

写作 `TileLayout(S[shape:strides] + R[replica_shape:replica_stride] + offset)`。例如在块缩放低精度矩阵乘中，32 行缩放因子需要同时喂给四个不同的 Warp 窗口（对应 `TLane` 0 到 31、32 到 63、64 到 95、96 到 127）；将其声明为 `S[(32, sf_per_mma):(1@TLane, 1@TCol)] + R[4:32@TLane]`，编译器一眼就能看出这四份副本物理独立，支持四路无冲突并发读取，同时在计算逻辑坐标时不强行展开副本，把副本消费留给最终指令派发器。

### 1.2 决定二：具名硬件轴替代平坦字节偏移

在 Blackwell 片上张量内存（TMEM）里，数据并不住在普通字节编址的线性空间里，而是按硬件专用的行通道 `TLane` 与列槽 `TCol` 组织。如果强迫布局函数必须求值为单一整数偏移，遇到非 2 的幂列宽（如 112 列）时地址算术会变得极其脆弱。

引入**具名硬件轴**（Named Axes，如 `laneid`、`warpid`、`tid_in_wg`、`TLane`、`TCol`）后，布局映射可以直接返回带轴标签的坐标组合。比如 `TileLayout(S[(2, 128, 112):(112@TCol, 1@TLane, 1@TCol)])` 直接把逻辑三维索引 `(a, l, c)` 映为 `TLane = l` 与 `TCol = 112 * a + c`。虽然 `1@laneid` 与 `1@TLane` 在数值上都是 1，但编译器在类型层面严密区分线程通道与张量内存行号，从语法源头杜绝错位访存。

### 1.3 决定三：非仿射 XOR Swizzle 独立建模

共享内存由 32 个 4 字节 Bank 交错排布。对于一个 32×32 的 FP32 矩阵块，一个 Warp 沿第 0 列并发读取 32 行时，所有地址满足 $`(r \cdot 32 + 0) \bmod 32 = 0`$，全部撞向 Bank 0，酿成灾难性的 **32 路 Bank Conflict**。

硬件与底层内核用按位异或（XOR）打散列号，把逻辑列 $`c`$ 映射为物理列 $`c \oplus r`$（或按 128 字节原子块做低位异或）。由于按位异或属于非仿射位运算，无法被线性步长公式表达。把 `TileLayout` 严格限定在仿射映射范围内，再把按位异或单独抽象为 `SwizzleLayout`，通过复合对象 `ComposeLayout(swizzle, tile)` 显式组合，既守住了仿射代数可组合、可求逆的简洁性质，又在 `sim_layout_gemm_scan.py` 验证中把 32 路列冲突瞬间压降到 1 路零冲突。

放进时间账：这三个决定直接削减片上访存冲突与指令发射冗余，压缩 $`W_{\text{mem}}`$ 并为下章的多级流水铺平通道。

## 第 2 章 九步 Blackwell 高性能 GEMM 演进与同步账本

光懂抽象语法还不够，只有把一个 $`M = N = K = 4096`$ 的 FP16 矩阵乘从零推到硬件极限，才能看清每一步优化到底消掉了时间账里的哪一项等待。固定硬件口径为锁频 NVIDIA B200（148 SM，总运算量 $`2 \times 4096^3 = 1.374 \times 10^{11}`$ FLOPs），数据主路径依次经过 GMEM、SMEM、`tcgen05` MMA 引擎、TMEM、寄存器文件（FP32 转 FP16）再写回 GMEM，基础单块尺寸取 128 × 128 × 64（硬件指令每步推进 $`K = 16`$，FP32 累加）。

![九步演进把 Blackwell FP16 GEMM 推进 744 倍，逼近 cuBLAS 峰值](assets/35-compiler-layouts-persistent-gemm/fig-02.svg)

### 2.1 前四步：打通路径与 142 倍 TMA 跃迁

- **Step 1（单 Tile 同步基线，70.0 ms / 2.0 TFLOPS）**：只起 1×1 CTA 网格，用同步复制把一块数据装入共享内存，`cta_sync()` 后由 `elect_sync()` 选出的单线程发异步 MMA，分配 512 列 TMEM 存累加结果，算完转 FP16 写回并释放 TMEM 许可。这一步只求正确跑通整条指令链，算力利用率几乎为零。
- **Step 2（K 维循环与 `mbarrier` 相位翻转，68.5 ms）**：沿 $`K`$ 维拆成 `K_TILES = 4096 / 64 = 64` 轮循环，首轮设 `accum = False` 清零累加器、后续设 `True`。关键硬件陷阱落在这里：异步硬件屏障 `mbarrier` 每次抵达完成后都会翻转内部的 1 比特奇偶相位（Parity），循环代码必须同步执行 `phase_mma ^= 1`。一旦漏掉这行异或，从第 2 轮开始 `try_wait` 看到的仍是上一轮已经满足的旧相位，会直接跳过等待继续发射下一条 MMA，程序既不崩溃也不报错，却产出完全错误的数值。
- **Step 3（二维空间 Tiling，53.6 ms / 1.3×）**：把网格扩成 `[32, 32]` 共 1,024 个 CTA 并行计算全部输出块。耗时仅仅缩短约 23%，说明此时瓶颈完全锁死在每块内部用普通线程做标量同步搬运产生的巨额 $`W_{\text{mem}}`$，多开 CTA 也救不了单块极低的访存效率。
- **Step 4（TMA 异步整块搬运，0.490 ms / 280.5 TFLOPS / 142.9×）**：把标量搬运替换为硬件 TMA 引擎异步块加载，用 `arrive.expect_tx` 声明单步期望搬运字节数 $`(128 \times 64 + 128 \times 64) \times 2 = 32{,}768`$ 字节。这里藏着一个高频实操坑：必须限定单个线程（`tid == 0`）发起 TMA，若让一个 Warpgroup 里的 4 个 Warp 各自调用 `elect_sync()`，会向硬件连发 4 份完全重复的搬运请求，直接把带宽和屏障计数全打乱。写回阶段同样经共享内存临时块配合 `fence.proxy_async` 与 `commit_group` 异步落盘。仅此一步就把时间砍掉 99%，实现了全流程最大单步跳跃。

### 2.2 第五到第七步：多级流水、持久化与角色解耦

Step 4 虽然搬运极快，但每轮仍处于「先等 TMA 搬完，再发 MMA，再等 MMA 算完，才发下一轮 TMA」的串行节拍，搬运和计算互相等待。

- **Step 5（多 Stage 环形软件流水，0.360 ms / 381.8 TFLOPS）**：把共享内存与 `tma_bar` 扩成深度 `PIPE_DEPTH = 2`（甚至 4）的环形缓冲池，循环开始前先预取多轮输入，迭代中按 `stage = k % PIPE_DEPTH` 轮转槽位。注意相位翻转时机随之改变：不再每步翻转，而是**仅在环形槽位回绕（`stage == PIPE_DEPTH - 1`）时翻转 `phase_tma`**。
- **Step 6（Persistent Kernel，0.310 ms / 443.4 TFLOPS / 225.8×）**：取消 1,024 块静态网格，改起恰好等于物理 SM 数量（148 个）的常驻 CTA，在 `while tile_scheduler.valid()` 循环里持续领取输出块，并按 8 行 M 块聚组横扫 N 列的调度顺序最大化 L2 缓存复用。SMEM、TMEM 与 `mbarrier` 全程只初始化一次，彻底消掉波次切换空泡与尾波闲置（$`W_{\text{idle}}`$）。但复用屏障引入了一条严苛的数学约束：跨输出块复用 `mbarrier` 时，必须保证处理完前一个输出块的全部 K 步后，屏障奇偶相位恰好归零，即要求 `K % BLK_K == 0` 且 `K_TILES % (2 * PIPE_DEPTH) == 0`。对于 `K = 4096, BLK_K = 64, PIPE_DEPTH = 4`，`K_TILES = 64` 恰为 8 的倍数，相位自然归零；若 `K = 384`（`K_TILES = 6`），不手动重设相位就会直接触发跨块同步失灵。
- **Step 7（Warp Specialization，0.230 ms / 597.6 TFLOPS / 304.3×）**：前六步里，同一组线程既要管地址计算、发 TMA、发 MMA，又要做后处理写回，寄存器压力和发射槽位严重互相踩踏。Step 7 把线程拆成 2 个独立 Warpgroup 并建起 4 组定向屏障：`tma2mma`（搬完通知算）、`mma2tma`（算完通知槽位可覆写）、`mma2ld`（整块累加完成通知写回）与 `ld2mma`（128 个写回线程全部读走 TMEM 后释放给下一块，初始计数设为 128）。其中生产者专门发 TMA、计算消费者专门喂张量核、独立写回 Warpgroup 走 PTX 具名屏障槽位 `warpgroup_sync(10)`（绝不可误用 `cta_sync()`，否则不走写回分支的生产者 Warp 会导致全 CTA 永久死锁）。

![Warp Specialization 与 2-CTA Cluster 用四组屏障解耦搬运、计算与写回](assets/35-compiler-layouts-persistent-gemm/fig-03.svg)

### 2.3 第八到第九步：扩大片上复用半径直抵峰值

Step 7 跑完后，计算与搬运已经高度重叠，单块 $`128 \times 128`$ 的片上数据复用率成为新天花板：每推进一单位 K 维，需读入 $`(128 + 128) \times 2 = 512`$ 字节、完成 $`2 \times 128 \times 128 = 32{,}768`$ 次浮点运算，宏观分块算术强度只有 **64.0 FLOP/B**。

- **Step 8（2-CTA Cluster 协同 MMA，0.104 ms / 1,321.5 TFLOPS / 673.1×）**：将相邻两个 CTA 绑成 `CTA_GROUP = 2` 集群，利用 Blackwell 协同张量核直接跨 CTA 读取对端共享内存，把有效宏观输出块从 128 × 128 扩至 256 × 256（输出元素翻 4 倍、输入流量仅翻 2 倍），算术强度立刻翻倍跃升到 **128.0 FLOP/B**。同步细节同步升级：只有集群内首号 CTA（`cbx == 0`）发起 MMA，抵达信号须显式携带 `cta_group = 2, cta_mask = 3` 同时唤醒双 CTA，写回 `Dsmem` 缩成半宽分两趟 `T.unroll(2)` 回写节省片上容量，结束清理前必须先做 `cluster_sync()` 再释放 TMEM。
- **Step 9（双 MMA Consumer 共享 B Tile，0.094 ms / 1,462.1 TFLOPS / 744.7×）**：再增设 1 个计算 Warpgroup（共 3 个 Warpgroup），两个 MMA 消费者沿 M 轴切开各算一半行块，却**共同消费同一份 `Bsmem`**，宏观分块扩至 512 × 256，算术强度推升到 **170.7 FLOP/B**。两个写回角色分别占用独立具名屏障槽 10 与 11 互不碰撞，最终把耗时压到 **0.094 ms**，实测吞吐与厂商闭源库 cuBLAS 持平。

从时间账复盘这九步：Step 1 到 3 只是铺开并行度；Step 4 用 TMA 砍碎了第一块巨石 $`W_{\text{mem}}`$；Step 5 到 7 用多级流水、常驻调度与角色分工把残留的 $`W_{\text{mem}}`$ 和 $`W_{\text{idle}}`$ 藏到计算背后；Step 8 到 9 则通过扩大复用半径把单位字节算术强度拉升 2.67 倍，彻底喂饱 Blackwell 张量核。

## 第 3 章 Triton Gluon：把隐式 Layout 交给开发者显式掌控

高阶块级语言 Triton 之所以上手快，是因为编译器自动推断了张量在 Warp、Lane 与寄存器间的映射；但当开发者需要精细压榨 8 TB/s 显存带宽、手控非连续转置拷贝或验证零跨线程通信转换时，黑盒自动推断就会变成瓶颈。**Triton Gluon** 保留了 Python 块级 SPMD 编程体验，却把 Layout、片上内存分配与异步搬运全部暴露成显式类型。

![显式 BlockedLayout 把标量 666 GB/s 访存一路拉升到 6.6 TB/s 带宽上限](assets/35-compiler-layouts-persistent-gemm/fig-04.svg)

### 3.1 `BlockedLayout` 几何公式与平铺、广播双语义

Gluon 用四元组显式定义二维张量到 `(warp, lane, register)` 的映射：

```python
gl.BlockedLayout(
    size_per_thread=[2, 4],
    threads_per_warp=[16, 2],
    warps_per_cta=[2, 2],
    order=[1, 0],
)
```

单个基础块覆盖的逻辑形状等于三个维度元组逐元素相乘：

$$
S_{\text{block}} = S_{\text{thread}} \odot S_{\text{lane}} \odot S_{\text{warp}} = [2 \times 16 \times 2,\; 4 \times 2 \times 2] = [64,\; 16]
$$

`order = [1, 0]` 指定按行主序（内维优先）铺排，改为 `[0, 1]` 则翻为列主序。一旦把具体张量套进这个 `[64, 16]` 块，就会触发两种截然相反的资源语义（由配套模拟器 `sim_layout_gemm_scan.py` 精确核算）：

- **张量大于块触发平铺（Tiling）**：装入 128 × 128 张量时，必须在行方向平铺 2 份、列方向平铺 8 份，共 16 块副本。单线程原占 `2 × 4 = 8` 个寄存器，平铺后瞬间膨胀到 **128 个寄存器**；稍不留神就会撑爆 SM 寄存器文件、把活跃 Warp 数打腰斩。
- **张量小于块触发广播（Broadcasting）**：装入 32 × 8 小张量（仅 256 个逻辑元素）时，行列两轴各发生 2 倍广播，对应 4 个 Warp 各自持有一份物理副本，物理寄存器槽位占满 **1,024 槽**（4 倍冗余），换取任意 Warp 本地读取零跨线程同步。

### 3.2 缓存行合并访存与零开销布局断言

图 4 展示了一组极具启发性的 GB200 实测带宽对比（搬运 $`2^{31}`$ 个 FP32 共 8 GiB 读加 8 GiB 写，总流量 16 GiB）：
- **无 Layout 标量拷贝**：每 CTA 串行发标量 `gl.load` 与 `gl.store`，耗时 24.0 ms，有效带宽仅 **666 GB/s**（不到 8 TB/s 峰值的 8.3%）。
- **显式对齐 1D `BlockedLayout`**：4 个 Warp 共 128 线程，令单线程处理 `R = 1` 个 FP32 时，一个 Warp 32 个线程单条 `LDG.E` 恰好对齐连续的 **128 字节缓存行**（4 个 32 字节扇区），有效带宽直接飙升至 **6.57–6.61 TB/s**。反直觉的是，盲目把 `R` 加大到 8 或 16 反而把带宽拉低至 6.21 TB/s，因为单次合并请求已经吃满 128 字节扇区，继续加宽只增加了指令发射跨度与寄存器压力。
- **2D 转置与 `SliceLayout`**：对转置非连续视图，如果死守行优先布局 `BlockedLayout([1,1],[1,32],[1,4],[1,0])`，相邻线程跨步读取撕裂缓存行，带宽暴跌到 **0.774 TB/s**；一旦把布局对调为列优先 `BlockedLayout([1,1],[32,1],[4,1],[0,1])`，带宽立刻拉回 **6.590 TB/s**，甚至在隔行切片上跑出 **6.258 TB/s**，比 PyTorch 原生 `Tensor.contiguous()`（2.946 TB/s）快出一倍以上。

在复杂算子里，还可以用 `SliceLayout(dim, parent)` 从父布局削去一维实现零成本广播，用 `gl.convert_layout(x, target, assert_trivial=True)` 在**编译期强制断言**两次布局转换无需任何跨线程或共享内存重排，底层统一降级为按位基向量描述的 `DistributedLinearLayout`（例如低 5 比特映 32 Lane、高 2 比特映 4 Warp），确保 `reshape` 与 `permute` 全程零开销。

## 第 4 章 三类生产级进阶 Triton 算子：Grouped、Persistent 与 Block-Scaled

掌握了 Layout 与持久化思想后，再回头看大模型训练与推理里最常自己手写的三种高阶 Triton 矩阵乘，所有实现细节都会顺理成章。

![Grouped、Persistent 与 Block-Scaled 三类进阶算子各自消除不同等待](assets/35-compiler-layouts-persistent-gemm/fig-05.svg)

### 4.1 Grouped GEMM：固定 CTA 队列消除多小矩阵发射墙

MoE 路由后，几十上百个专家各自收到的 token 数长短不一，形成一组异形小矩阵乘。它既不是等宽的 Batched GEMM，也不能强行拼成单一巨矩阵；若用 Python 循环逐个调 cuBLAS，主机发射延迟（$`W_{\text{host}}`$）会迅速吞没计算时间。

Grouped GEMM 的解法是把每个问题 $`g`$ 的输出分块数 $`T_g = \lceil M_g / B_M \rceil \cdot \lceil N_g / B_N \rceil`$ 逻辑串联成一条全局任务队列（前缀边界 $`P_g = \sum_{i < g} T_i`$），把每个问题的基址指针、尺寸与步幅数组放在 GPU 全局内存中，随后只起固定 `NUM_SM` 个 CTA。第 $`p`$ 号 CTA 纯静态按步长 `tile_idx += NUM_SM` 轮询全局队列，不依赖任何全局原子计数器，在设备端自主反解当前 tile 属于哪个问题以及对应的二维坐标 `(tile_m, tile_n)`。自动调优同时搜索分块大小与 `NUM_SM`。在 4 组 128 × 128 小矩阵基准上，Grouped Triton 耗时 0.012 ms，比循环调 cuBLAS（0.023 ms）快近一倍；但当单矩阵大到 `M = 1024, N = K = 8192` 时，cuBLAS（2.67 ms）又反超 Triton（2.84 ms）。同时静态调度在问题尺寸极度悬殊时存在尾波倾斜（见第 6 章模拟器实测的 1.20× 倾斜），需要结合实际路由偏斜分布决定是否引入动态任务队列。

### 4.2 Persistent Matmul：分组排布与子块写回

Persistent Matmul 把常规「1 Program 算 1 个输出块」改造成「网格硬压到 `min(NUM_SM, num_tiles)`、每个 Program 循环消费一串块」。配合 `GROUP_SIZE_M` 将相邻 M 行块聚组横扫 N 列，可把 L2 缓存命中率大幅推高。

生产实现里有两个极易忽略的细节：第一，写回阶段若一次性把整块 `BM × BN` 累加器经共享内存落盘，会抢占流水线所需的片上空间，常用 `EPILOGUE_SUBTILE` 把累加器沿 N 维拆成两半依次写回，换取更深的 `num_stages` 软件流水；第二，面对长输出或 Hopper/Blackwell 架构差异，TMA 路径需提前在主机侧按转置布局构造 `B[N, K]` 描述符并用 `tl.dot(a, b.T, acc)` 复原乘法，Blackwell 更进一步支持硬件 CLC（Cluster Launch Control）动态持久调度。

### 4.3 Block-Scaled Matmul（`dot_scaled`）：微块缩放与 5D 打包偏移

进入 FP4（MXFP4、NVFP4）与 MXFP8 时代，量化缩放因子不再是整矩阵标量，而是沿 K 维每 `VEC_SIZE` 个元素共享一个缩放因子（MXFP4/MXFP8/混合精度取 32，NVFP4 取 16），硬件指令 `tl.dot_scaled` 在张量核累加回路内部完成反缩放乘加：

$$
C = (A \odot \text{scale}_a)(B \odot \text{scale}_b)^{\top}, \qquad \text{scale}_a \in \mathbb{R}^{M \times (K / V)},\quad \text{scale}_b \in \mathbb{R}^{N \times (K / V)}
$$

写对这套内核必须盯死三条物理约束：
1. **K 偏移按物理存储字节推进**：FP4 每字节打包 2 个元素（`ELEM_PER_BYTE = 2`），FP8 为 1。主循环数学上推进 `BLOCK_K` 个逻辑元素，但物理指针偏移必须推进 `BLOCK_K // ELEM_PER_BYTE_A` 与 `BLOCK_K // ELEM_PER_BYTE_B` 字节（例如混合 FP8×FP4、`BLOCK_K = 128` 时，A 走 128 字节而 B 只走 64 字节，缩放因子列推进 `128 / 32 = 4` 列）。
2. **缩放因子 5D 打包与 TMA 合并**：硬件要求把缩放因子重排为 `(M/128, K/V/4, 32, 4, 4)` 物理布局，且送入 TMA 前把末维合并成 256 字节大块，避免 TMA 发射大量 16 字节碎片请求打垮 L2 带宽；同时 Blackwell FP4 右操作数要求列主序布局。
3. **验证路径把布局和数学拆开**：正确性对拍时必须先写 `unpack_scale` 将 5D 打包布局还原成二维逻辑缩放表并 `repeat_interleave(VEC_SIZE)`，再与 FP32 参考矩阵乘比对，确保把打包索引写错与硬件低精度舍入误差清晰剥离开。

## 第 5 章 GPU 动态调度基元：三级并行前缀扫描与变长压缩

矩阵乘是高度规则的稠密计算，但真实系统里还充斥着大量「输出长度或写入偏移在运行前未知」的动态算子：稀疏索引过滤、MoE token 路由重排、变长 KV 打包与游程压缩（RLE）。直接让线程用 `atomicAdd` 抢输出位置会把整个 SM 锁成串行排队；解决这类问题的通用并行基元就是**前缀扫描（Prefix Scan）**。

![三级并行前缀扫描把不规则变长输出变成完全均衡的并发写入](assets/35-compiler-layouts-persistent-gemm/fig-06.svg)

### 5.1 结合律约束与三级递归扫描实现

包含式前缀扫描定义 `y[i] = x[0] ⊕ x[1] ⊕ ... ⊕ x[i]`。它只需要二元算子 `⊕` 满足**结合律**并具备两侧单位元 `e`，**不要求交换律**（合并函数必须严格保持左右顺序，加、取最大、逻辑或合法，减法非法）。在 32 线程 Warp 与 1,024 线程 Block 硬件模型下，完整扫描按三级展开：

1. **Warp 级扫描**：无需共享内存，利用 `__shfl_up_sync(0xffffffff, v, delta)` 按 `delta = 1, 2, 4, 8, 16` 做 5 轮倍增归约（32 位整型或 64 位长整型分别走对应 shuffle 路径）。例如输入 `[1..8]` 经三步即得 `[1, 3, 6, 10, 15, 21, 28, 36]`。
2. **Block 级扫描**：块内 32 个 Warp 各自算完局部前缀，把末号通道（`lane == 31`）的总和写进共享内存 `shared_warp_sums[warp_id]`；首次 `__syncthreads()` 后由 Warp 0 对这 32 个摘要原地再做一次 Warp 扫描；二次 `__syncthreads()` 后所有 `warp_id > 0` 的线程统一加上 `shared_warp_sums[warp_id - 1]`。注意尾部越界线程必须喂入单位元并**照常抵达所有同步屏障**，否则立即触发屏障分化死锁。
3. **Grid 级递归与工作区公式**：当元素数超过 1,024 时，第一趟产出 `num_blocks = ceil(n / 1024)` 份局部前缀与块总和数组，对块总和数组递归调用扫描，最后由 `fixup_kernel` 给 `blockIdx.x > 0` 的每个线程补上前置块累计和。整套递归所需的临时显存工作区由几何级数精确给出（末项 4,096 字节覆盖各级 256 字节对齐余量）：

$$
\text{Workspace}_{\text{scan}}(n) = n \cdot \text{sizeof}(D) + \sum_{\text{level}} 2 \cdot \lceil n_{\text{level}} / 1024 \rceil \cdot \text{sizeof}(D) + 4096
$$

工程编写递归对齐时有一个极易忽略的小坑：标准 256 字节向上对齐应写成 `(offset + 255) & ~255`，若误写成 `(offset + 256) & ~255`，原本已对齐的地址会被平白多推走 256 字节；同时生产级库（如 CUB `DeviceScan`）常进一步改用单趟 Decoupled Look-Back 消除多轮递归内核发射与全局显存往返。

### 5.2 用扫描跑通变长 RLE 压缩与输出中心解压

以经典字符串 `AAABBCCCCA` 为例，RLE 压缩通过四步彻底消除输出写冲突：
1. 并行比较相邻元素生成 0/1 边界标记 `flags = [1, 0, 0, 1, 0, 1, 0, 0, 0, 1]`；
2. 对 `flags` 跑三级包含式前缀扫描，得 `scanned = [1, 1, 1, 2, 2, 3, 3, 3, 3, 4]`，末元素即压缩后段数 4；
3. 仅 `flags[i] == 1` 的线程把字符和起始下标直接散射到唯一槽位 `scanned[i] - 1`，零原子竞争产出 `symbols = ['A', 'B', 'C', 'A']` 与 `starts = [0, 3, 5, 9]`；
4. 相邻起始下标相减得各段长度 `lengths = [3, 2, 4, 1]`。

反过来做 RLE 解压时，最致命的错误是「1 个线程负责 1 个压缩段」：若某段重复 100 万次而其他段只有 1 次，单线程要串行写 100 万次，整个 GPU 的其余 SM 全部干等（巨额 $`W_{\text{idle}}`$）。正解是**输出中心调度（Output-Centric Dispatch）**：先对 `lengths` 跑一次前缀扫描还原每段起始输出偏移 `run_starts = [0, 3, 5, 9, 10]`，按总输出元素数起线程，**每条线程只负责写出 1 个输出元素**，在 `run_starts` 上执行一次 `upper_bound(tid) - 1` 二分查找定位所属压缩段并直接写出。虽然每线程多了 $`O(\log M)`$ 次只读二分搜索，却换来跨全卡 100% 均衡的合并写回。

## 第 6 章 模拟器实测、工程排查清单与自测

运行配套 CPU 模拟器与单元测试验证本章全部数字与不变量：

```bash
cd 35-compiler-layouts-persistent-gemm
python3 test_gpu35.py -v
python3 sim_layout_gemm_scan.py
```

### 6.1 模拟器真实运行输出

```text
=== 9-Step Blackwell FP16 GEMM Evolution (M=N=K=4096, B200 148 SMs) ===
Step   MacroTile       ms  Speedup    TFLOPS  AI(F/B)  Parity  Stage
   1  128x128x64   70.000     1.0x       2.0     64.0    True  单 Tile 同步基线
   2  128x128x64   68.500     1.0x       2.0     64.0    True  K-loop + mbarrier 相位翻转
   3  128x128x64   53.600     1.3x       2.6     64.0    True  2D 空间 Tiling (32x32)
   4  128x128x64    0.490   142.9x     280.5     64.0    True  TMA 异步块搬运 (tid=0)
   5  128x128x64    0.360   194.4x     381.8     64.0    True  多 Stage 软件流水 (depth=2)
   6  128x128x64    0.310   225.8x     443.4     64.0    True  Persistent Kernel (148 CTA)
   7  128x128x64    0.230   304.3x     597.6     64.0    True  Warp Specialization (2 WG)
   8  256x256x64    0.104   673.1x    1321.5    128.0    True  2-CTA Cluster 协同 (256x256)
   9  512x256x64    0.094   744.7x    1462.1    170.7    True  双 MMA Consumer (512x256)

=== Layout, Swizzle & Gluon BlockedLayout Analysis ===
SMEM 32x32 column-0 bank conflicts: raw=32-way, XOR-swizzled=1-way
Tensor (128, 128) on block (64, 16): mode=tiling, regs/thread=128, broadcast=1x, logical=16384, physical_slots=16384
Tensor (32, 8) on block (64, 16): mode=broadcast, regs/thread=8, broadcast=4x, logical=256, physical_slots=1024
--- Block-Scaled Matmul K-Offset Packing ---
  mxfp4          BLOCK_K=256 VEC=32 offs_k_a=128B offs_k_b=128B scales/step=8
  nvfp4          BLOCK_K=256 VEC=16 offs_k_a=128B offs_k_b=128B scales/step=16
  mxfp8          BLOCK_K=128 VEC=32 offs_k_a=128B offs_k_b=128B scales/step=4
  mixed_fp8_fp4  BLOCK_K=128 VEC=32 offs_k_a=128B offs_k_b=64B scales/step=4

=== Grouped GEMM Static Persistent Dispatch (NUM_SM=128) ===
  Uniform 8x(1024^2)   tiles=512  tiles/SM=4..4 imbalance=1.00x SM_GFLOPS=0.5..0.5
  Skewed MoE-like      tiles=277  tiles/SM=2..3 imbalance=1.20x SM_GFLOPS=0.5..0.7

=== 3-Level Parallel Prefix Scan & RLE Compression/Decompression ===
Input:      AAABBCCCCA
Compressed: symbols=['A', 'B', 'C', 'A'], starts=[0, 3, 5, 9], lengths=[3, 2, 4, 1]
Recovered:  AAABBCCCCA (exact_match=True)
Scan workspace n=     1,024 (fp32/i32):   0.01 MiB (8,200 B)
Scan workspace n= 1,048,576 (fp32/i32):   4.01 MiB (4,206,600 B)
Scan workspace n=16,777,216 (fp32/i32):  64.13 MiB (67,244,168 B)
```

### 6.2 工程排查清单

1. **检查 `mbarrier` 相位翻转与持久化归零**：开启多级流水时确认 `phase_tma` 仅在环形回绕处翻转；Persistent Kernel 复用屏障前强制断言 `K_TILES % (2 * PIPE_DEPTH) == 0`，否则显式重初始化或按输出块追踪累计奇偶。
2. **检查 TMA 发射去重与具名屏障槽位**：确认 TMA 仅由单个线程发出；Warp Specialization 场景中给每个独立写回 Warpgroup 分配互不重叠的 PTX 具名屏障槽位（如 10 与 11），绝不混用全 CTA 屏障。
3. **检查 Cluster 掩码与 TMEM 释放顺序**：2-CTA 协同 MMA 的抵达信号必须带 `cta_group = 2` 与 `cta_mask = 3`；核函数退出前先执行 `cluster_sync()` 再释放 TMEM 分配许可，防止另一 CTA 仍在读片上结果。
4. **检查 Gluon 寄存器压力与合并主轴**：张量远大于 `BlockedLayout` 块时核算平铺后的单线程寄存器数；处理转置视图时对齐连续维对应的 `order`，并用 `assert_trivial=True` 拦住隐式跨线程重排。
5. **检查 `dot_scaled` 字节步进与 5D 缩放解包**：核对混合精度下左右操作数的物理字节步进不混用；验证路径把 5D 缩放布局解包还原后再与 FP32 参照对拍。
6. **检查动态扫描的边界线程与解压倾斜**：Block 扫描中越界线程必须传入单位元并参与所有同步；变长展开一律采用输出中心二分调度，杜绝按段分线程引发的长尾拖慢。

### 6.3 自测题（带参考答案）

1. **为什么现代底层编译器要把 XOR Swizzle 从 `TileLayout` 里拆成独立对象，而不是直接塞进线性步长公式？**
   答：`TileLayout` 描述的是满足可组合、可求逆性质的仿射线性映射加物理副本集合；而消除共享内存 Bank 冲突的 XOR Swizzle 属于非仿射按位异或置换。拆成独立 `SwizzleLayout` 再做 `ComposeLayout` 组合，能同时保住仿射布局代数推导与零冲突物理访存。
2. **九步 Blackwell GEMM 中，Step 8 与 Step 9 为什么能把吞吐从 597.6 TFLOPS 翻倍拉到 1,462.1 TFLOPS？**
   答：Step 7 虽已实现流水重叠，但单 CTA 128 × 128 分块的每步算术强度只有 64.0 FLOP/B。Step 8 通过 2-CTA Cluster 把宏观分块扩至 256 × 256（算术强度翻倍到 128.0 FLOP/B），Step 9 再通过双 MMA Consumer 沿 M 轴切开共享同一份 B Tile 将宏观分块扩至 512 × 256（170.7 FLOP/B），成倍摊薄了全局显存读取压力。
3. **Persistent Kernel 复用 `mbarrier` 时，如果 `K = 384, BLK_K = 64, PIPE_DEPTH = 4` 会出什么问题？**
   答：此时 `K_TILES = 6`，不能被 `2 * PIPE_DEPTH = 8` 整除。处理完第一个输出块后，环形槽位对应的 `mbarrier` 奇偶相位未归零；下一个输出块若按默认初始相位 0 等待，会直接命中上一块留下的旧相位，造成未搬完数据就提前发射 MMA 的静默数值错误。
4. **在 Gluon `BlockedLayout` 里，同样是 `[64, 16]` 块，放进 `(128, 128)` 与 `(32, 8)` 两种张量各自付出什么代价？**
   答：放 `(128, 128)` 触发 16 倍平铺，单线程寄存器从 8 暴涨到 128，容易压低 SM 占用率甚至触发寄存器溢写；放 `(32, 8)` 触发 4 倍跨 Warp 广播，256 个逻辑元素占掉 1,024 个物理寄存器槽，以空间换零同步本地读取。
5. **在 RLE 解压中，为什么宁可让每条线程多做一次 $`O(\log M)`$ 的二分查找，也不用「1 线程解压 1 个压缩段」？**
   答：真实压缩流的段长度分布高度偏斜。按段分线程会让长段所在线程串行写入数十万次，其余上万条 GPU 线程全部空转等待；改为输出中心调度（1 线程写 1 输出元素）后，虽然多了只读 L1/L2 命中的轻量二分查找，但全卡写回任务 100% 均衡且完全合并。

---

上一篇：[GPU-34｜LLM｜功耗墙、AFD 与 SSD 直连 KV：MiniMax-M4 时代的硬件协同账本](./34-power-wall-ssd-kv.md) · [目录](./README.md) · 下一篇：[GPU-36｜集群｜TPU 底层编程与 Collective Matmul：Pallas、RDMA 与计算通信流水线重叠](./36-tpu-pallas-collective-matmul.md) · [在 Colab 中运行本章代码](https://colab.research.google.com/github/zyaochen/zero-to-gpu/blob/main/colab/35-compiler-layouts-persistent-gemm.ipynb)
