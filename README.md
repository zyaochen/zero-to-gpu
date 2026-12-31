# zero-to-gpu

“从 0 开始 GPU 优化”飞书系列的配套代码。每章一个目录，目录名和文档章节号一一对应，索引页是 GPU-00。

系列文档的 Markdown 版放在 [`book/`](book/README.md)，共 38 篇（索引 GPU-00 加 GPU-01 到 GPU-37），从索引页读起；各章末尾有 Colab 入口与上一章、下一章链接。配套代码与 Colab notebook 已覆盖全部 37 章（`01-arch/` 到 `37-distributed-training-frameworks/`）。

在线阅读：<https://zyaochen.github.io/zero-to-gpu/>，带侧边目录和全文搜索。它由 `mkdocs.yml` 从 `book/` 生成，推送到 main 后自动发布；本地预览：`pip install -r docs-site/requirements.txt && mkdocs serve`。

## 在 Colab 上跑

[`colab/`](colab/) 下每章一个 notebook，打开后依次执行：克隆本仓库、装 `requirements-cpu.txt`、跑本章单元测试、跑正文里的 CPU 命令。notebook 里的命令都在 Python 3.11 的 CPU 环境下实跑过，退出码为 0；少数演示脚本按设计以非 0 退出（样例本身不达标），已在命令后注明。需要 GPU、模型文件或运行中服务的命令没有放进去。

入口示例：[![在 Colab 中打开](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zyaochen/zero-to-gpu/blob/main/colab/02-ledger.ipynb)

## 版本基线

- CUDA 13.4 Update 2，驱动分支 R615；13.x 应用可在 R580 及以上驱动运行，13.4 新特性要求 R615
- PyTorch 2.15.0（默认 wheel 基于 CUDA 13.2），NCCL 2.32.3，CUTLASS 4.8.1，Nsight Compute 2026.3.1
- CUDA 13 最低支持 Turing（sm_75），编译时按自己的卡改 `-arch`
- CPU 练习只用 Python 3.10 及以上的标准库，不需要装任何包

## 文件命名约定

| 前缀或后缀 | 含义 | 运行环境 |
|---|---|---|
| `sim_*.py` | 模拟器或计算器，复现硬件和系统的关键账本 | CPU |
| `gpu_*.py` | 需要 GPU 的 Python 实验 | GPU |
| `*.cu` | CUDA 源文件，`nvcc -O3 -arch=sm_XX` 编译 | GPU |
| `*.sh` | 启动、压测或验收脚本 | GPU |
| `test_*.py` | 模拟器的单元测试，`python3 -m pytest` 或直接运行 | CPU |

## 目录

| 目录 | 章节 | 内容 |
|---|---|---|
| `common/` | 全系列 | GPU 规格表 |
| `01-arch/` | GPU-01 GPU 架构 | 设备属性读取、SM/warp/occupancy 计算器（CPU）、显存与共享内存微基准（GPU） |
| `02-ledger/` | GPU-02 性能账本 | Roofline 与 MFU 计算器：算术强度、拐点、kernel 理论上限、训练 MFU（CPU），瓶颈与融合实验（GPU） |
| `03-cuda/` | GPU-03 CUDA 编程模型 | vec_add、stream 与 event、PTX/SASS 对照 |
| `04-memory/` | GPU-04 访存与归约 | 合并访存、bank conflict、warp shuffle 归约的对比 |
| `05-gemm/` | GPU-05 GEMM 逐步优化 | 从朴素到寄存器分块的逐步 GEMM，CPU 上验证分块正确性 |
| `06-tensor-core/` | GPU-06 Tensor Core 与低精度 | mma/wgmma 示例、FP8 与 MX 缩放模拟（CPU） |
| `07-dsl/` | GPU-07 Triton、CUTLASS 与 CuTe DSL | 同一个 kernel 的三种写法 |
| `08-attention/` | GPU-08 注意力内核 | 分块注意力与在线 softmax 的 CPU 参考实现、HBM 读写账本 |
| `09-driver/` | GPU-09 驱动、CUDA 兼容与 Xid | 版本兼容检查脚本、Xid 速查 |
| `10-memory-mgmt/` | GPU-10 显存管理 | caching allocator 模拟器、memory snapshot 分析 |
| `11-pcie-gdr/` | GPU-11 PCIe、NUMA 与 GPUDirect | PCIe 带宽账、拓扑解析、IOMMU 检查 |
| `12-sharing/` | GPU-12 MIG、MPS 与容器 | MIG 切分方案计算器 |
| `13-nvlink/` | GPU-13 NVLink 与 NVSwitch | 单机 all-reduce 带宽账、nccl-tests 结果解析 |
| `14-profiling/` | GPU-14 Profiling | nsys/ncu 抓取脚本、报告解析 |
| `15-runtime/` | GPU-15 PyTorch 运行时 | launch 开销与 CUDA Graph 收益模拟、torch.compile 对比 |
| `16-node-burnin/` | GPU-16 单机验收与调优 | 验收脚本与合格线 |
| `17-rdma/` | GPU-17 RDMA 网络 | 拓扑与带宽计算器、ECMP 哈希极化模拟 |
| `18-nccl/` | GPU-18 NCCL | ring/tree 通信量与延迟模型、协议选择模拟 |
| `19-k8s/` | GPU-19 Kubernetes 上的 GPU | 拓扑感知调度模拟 |
| `20-reliability/` | GPU-20 可靠性与可观测 | 故障注入模拟、checkpoint 间隔计算 |
| `21-train-parallel/` | GPU-21 训练并行 | TP/PP/DP/ZeRO 显存与通信账本、并行方案搜索 |
| `22-moe-ep/` | GPU-22 MoE 与专家并行 | all-to-all 通信量与负载不均模拟 |
| `23-inference/` | GPU-23 推理系统 | KV cache 账本、PD 配比计算器 |
| `24-capstone/` | GPU-24 综合：从选卡到上线 | 选卡、并行、吞吐与成本的综合计算器 |
| `25-speculative/` | GPU-25 投机解码 | 无损拒绝采样验证、MTP/EAGLE 接受率与批量坍缩账本（CPU） |
| `26-cxl/` | GPU-26 CXL 与 KV 卸载 | HBM/DRAM/CXL 容积、链式最小带宽、流式读取 vs 重载与重算拐点（CPU） |
| `27-nvl72/` | GPU-27 NVL72 与 Grace-Blackwell | 72 卡域端口守恒、TP16/TP72 解码延迟与故障域 MTBF 账本（CPU） |
| `28-cost/` | GPU-28 推理成本经济学 | `$/1M tok`、批量 40× 敏感度、DeepSeek 24h 账本与场景对比（CPU） |
| `29-engine-choice/` | GPU-29 推理引擎选型 | 前缀块复用、Chunked Prefill ITL/TTFT 权衡与多实例路由模拟（CPU） |
| `30-linear-attention/` | GPU-30 线性注意力与 KDA | 定长状态 vs 线性 KV 交叉点、检查点开销与双池容量求解（CPU） |
| `31-agent-serving/` | GPU-31 Agent Workload Serving | 长会话 KV 保留 vs 重算拐点、缓存 TTL 回本与上下文压缩账本（CPU） |
| `32-rubin-dynamo/` | GPU-32 Rubin 时代与 Dynamo | H100/GB300/Rubin 同口径脊点、NVFP4 4.5 bit 与 DeepSeek-V3 五步解码（CPU） |
| `33-tensor-core-generations/` | GPU-33 Tensor Core 三代跃迁 | V100 到 H100 峰值验证、MMA 发射间隔、SMEM 带宽压力与 FA3 消融（CPU） |
| `34-power-wall-ssd-kv/` | GPU-34 功耗墙、AFD 与 SSD 直连 KV | MSA2 4 KiB 块对齐与前瞻、AFD EP8/16/32 拐点、TDP 功耗频率溢出与 ABBA 模拟器（CPU） |
| `35-compiler-layouts-persistent-gemm/` | GPU-35 编译器 Layout 与九步 GEMM | Blackwell 九步 GEMM、mbarrier 相位奇偶、XOR Swizzle、Gluon 布局、`dot_scaled`、Grouped 调度与三级 Scan/RLE（CPU） |
| `36-tpu-pallas-collective-matmul/` | GPU-36 TPU Pallas 与 Collective Matmul | TPU v5p ICI 与 NVLink 统一口径、4 种 Reduce-Scatter 流量、Ring 精确仿真、TP MLP 重叠与多层级联（CPU） |
| `37-distributed-training-frameworks/` | GPU-37 分布式训练框架实战 | FSDP2 / TorchTitan / Megatron-Core 显存四笔账、Interleaved 1F1B 气泡、千卡 MFU 拆解与 Young-Daly 异步 DCP ETTR（CPU） |

37 个章节目录全部配备纯 Python 标准库 `sim_*.py` 模拟器和 `test_*.py` 单元测试，在只有 CPU 的机器上即可全部跑通；需要真卡的脚本以 `gpu_` 开头或是 `.cu`、`.sh` 文件，文件头写明依赖版本。每个目录的 README 给出运行命令和实测输出，CI 自动校验全部单元测试与文档规范。

全系列共用一条主线：GPU 优化就是把等待一层层消掉。每篇处理时间账 T = T_compute + W_mem + W_host + W_comm + W_idle 里的一项，配套代码负责把这一项的天花板、实际值和消除前后的差算出来。

## 安装依赖

依赖分两档，版本都锁定了：

```bash
pip install -r requirements-cpu.txt          # 模拟器和单元测试
pip install -r requirements-gpu.txt          # 有 GPU 的机器
```

## 快速试跑

一次跑完全部单元测试：

```bash
cd zero-to-gpu
for d in [0-3][0-9]-*; do (cd $d && for t in test_*.py; do python3 $t > /dev/null && echo "ok   $d/$t" || echo "FAIL $d/$t"; done); done
```


```bash
cd zero-to-gpu
python3 common/specs.py          # 打印各代 GPU 规格和 BF16 拐点
```

## 引用

如果本系列对你的工作有帮助，可以这样引用：

```bibtex
@misc{zero-to-gpu,
  author       = {zyaochen},
  title        = {从 0 开始 GPU 优化（zero-to-gpu）},
  year         = {2026},
  howpublished = {\url{https://github.com/zyaochen/zero-to-gpu}},
  note         = {GitHub repository}
}
```
