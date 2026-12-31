# GPU-37 配套代码：分布式训练框架实战（FSDP2、Megatron-Core 与 TorchTitan）

纯 Python 3.10+ 标准库模拟器，无需 GPU 即可在 CPU 复现 GPU-37 正文全部显存、流水线气泡、千卡 MFU 与 Young-Daly 异步容错账本：

- `sim_train_frameworks.py`：
  1. Llama-70B 在 64×H100 上的单卡静态状态与激活检查点四笔显存账（FSDP2 / TorchTitan 2D / Megatron-Core 3D）；
  2. 标准 1F1B、Interleaved 1F1B（`v=4`）与 ZeroBubble 流水线气泡公式对比；
  3. 1,024×H100 训练单步时间与 MFU 逐项拆解（核效率、重算、暴露通信、气泡、慢卡尾延迟）；
  4. Young-Daly 最优 Checkpoint 周期与千卡集群有效训练率 ETTR（同步 120 s 落盘 vs 两阶段异步 DCP 1.8 s 停顿）。
- `test_gpu37.py`：6 个单元测试。

## 运行命令

```bash
python3 test_gpu37.py -v
python3 sim_train_frameworks.py
```
