# 36-tpu-pallas-collective-matmul

GPU-36《TPU 底层编程与 Collective Matmul：Pallas、RDMA 与计算通信流水线重叠》配套 CPU 模拟器与单元测试。仅依赖 Python 3.10+ 标准库。

## 文件说明

| 文件 | 作用 | 环境 |
|---|---|---|
| `sim_tpu_collective_matmul.py` | 统一口径对比 TPU v5p ICI 与 NVLink 4/5 带宽及拓扑、核算 4 种 Reduce-Scatter 传输量、运行位级精确的 Ring All-Gather 与双槽 Reduce-Scatter、计算 TP 两层 MLP 的 Collective Matmul 重叠账本与多层分片级联收益 | CPU |
| `test_gpu36.py` | 6 项单元测试，验证传输量比例（`12S / 3.75S / 3S / 3S`）、Ring 集合通信精确性、TP MLP 9.34 μs 计算与 4.27 μs 通信重叠账本、Collective Matmul 数值等价及多层级联效率逼近 99%+ | CPU |

## 运行命令

```bash
cd 36-tpu-pallas-collective-matmul
python3 test_gpu36.py -v
python3 sim_tpu_collective_matmul.py
python3 sim_tpu_collective_matmul.py --scenario overlap
python3 sim_tpu_collective_matmul.py --scenario cascade
```
