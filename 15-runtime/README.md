# GPU-15 · PyTorch 运行时 · 配套代码

[![在 Colab 中打开](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zyaochen/zero-to-gpu/blob/main/colab/15-runtime.ipynb)　CPU 练习和单元测试可以直接在 Colab 里跑。

## 一句话

GPU 等 CPU 发射：Python 和框架开销让 kernel 之间出现空隙，torch.compile 融合与 CUDA Graph 消除 launch 等待、多流隐藏拷贝与计算的串行。

## 文件清单

| 文件 | 环境 | 做什么 | 对应文档章节 |
|---|---|---|---|
| `sim_launch.py` | Python 3.9+（纯标准库） | 模拟 eager、CUDA Graph、融合三套发射模型及时间账 | 第 2-4 章 |
| `sim_compile.py` | Python 3.9+（纯标准库） | 典型训练块 Inductor 融合前后的发射次数、HBM 字节与访存耗时 | 第 5、7 章 |
| `sim_streams.py` | Python 3.9+（纯标准库） | 三段流水（H2D、SM、D2H）含填充/排空开销的重叠与 SM 利用率 | 第 3 章 |
| `test_runtime.py` | Python 3.9+（纯标准库） | 7 组严格单元测试（可用 `python3` 或 `pytest` 运行） | 全章 |
| `check_runtime.py` | PyTorch 2.x（可选） | 只读核对版本、设备、CUDA Graph/compile 能力 | 第 8-9 章 |
| `gpu_runtime.py` | PyTorch 2.x + CUDA（需要真卡） | GPU 上测量 launch、Graph、同步、多流的真实时间 | 第 8 章 |

## 快速开始

### 1. 模拟器（无需 GPU）

```bash
# eager 发射气泡：2000 个 1 us 小核，5 us 发射间隔
python3 sim_launch.py eager --kernels 2000 --kernel-us 1 --launch-us 5

# CUDA Graph 成本摊薄：录制一次，重放多次
python3 sim_launch.py graph --kernels 2000 --kernel-us 1 --launch-us 5

# 三套方案对比（eager vs Graph vs fusion，统一 101 步口径）
python3 sim_launch.py compare

# 典型训练块 compile 前后账单（含 HBM 访存时间）
python3 sim_compile.py typical --batch 128 --seq 1024 --d 4096 --ff 14336

# 多流流水效率（均衡三段，含 2 段填充/排空开销）
python3 sim_streams.py compare
```

### 2. 测试（无需 GPU）

```bash
python3 test_runtime.py
# 或 pytest test_runtime.py
```

### 3. 真卡测量（可选，需要 GPU 和 PyTorch）

```bash
python3 gpu_runtime.py all
```

## 期望输出

- `sim_launch.py compare`（2000 × 1 us，5 us 发射间隔，101 步）：eager 1009596 us（80.0% 气泡），CUDA Graph（1 次录制 + 100 次重放）210096 us（4.81x），融合 141905 us（7.11x）。
- `sim_compile.py typical --batch 128 --seq 1024 --d 4096 --ff 14336`（2.68 TB/s 有效 HBM）：eager 8 次发射 / 17824.1 MB / 访存 6650.8 us / 总计 6690.8 us；compiled 3 次发射 / 6013.0 MB / 访存 2243.6 us / 总计 2260.6 us（2.96x）。
- `sim_streams.py compare`（10 批 × 三段各 200 us）：串行 6000 us，三段流水 2400 us（含 2 段填充/排空 400 us），SM 利用率 83.3%，加速 2.50x，瓶颈 Balanced (H2D = Compute = D2H = 200 us)。
- `python3 test_runtime.py`：`Test Results: 7/7 passed`。

## 核心假设（参数标定）

| 参数 | 值 | 出处 |
|---|---|---|
| HBM 有效带宽（H100 SXM） | 2.68 TB/s（3.35 TB/s × 80%） | NVIDIA H100 产品页 |
| 发射间隔 | 5 us（典型量级 3–10 us） | NVIDIA CUDA Graphs 博客（2019） |
| Guard 检查 | 2 us | torch.compile 典型开销 |
| PCIe Gen5 x16 | 63 GB/s 单向 | PCIe 5.0 规格 |
| 融合开销削减 | 30% | Ansel et al., PyTorch 2 (ASPLOS 2024) |

## 注

**`gpu_runtime.py` 未在本仓库真卡上复测。CPU 模拟器输出均已在本机 Python 3.9+ 实跑核对。**
