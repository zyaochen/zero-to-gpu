# 34-power-wall-ssd-kv

GPU-34《功耗墙、AFD 与 SSD 直连 KV：MiniMax-M4 时代的硬件协同账本》配套 CPU 模拟器与单元测试。仅依赖 Python 3.10+ 标准库。

## 文件说明

| 文件 | 作用 | 环境 |
|---|---|---|
| `sim_ssd_kv.py` | 核算 MSA2 128:1 共享 KV（17.0 KiB/tok、16 tok = 4 KiB NVMe 对齐）、Q-outer 反向原子流量（57.1%）、2 层前瞻隐藏窗口与 Fast MegaEngine 136 核发射账本 | CPU |
| `sim_afd_ep.py` | 计算 AFD 下 FP4 SwiGLU 算术强度 `I_FFN(n_e)` 与 EP8 / EP16 / EP32 在权重读取与 INT8 combine 通信之间的拐点 | CPU |
| `sim_power_wall.py` | 模拟 `P_dyn ~ f^kappa (kappa > 2)` 下的跨算子功耗-频率传导、能耗导向调优与 ABBA 交替基准漂移抵消 | CPU |
| `test_gpu34.py` | 三个模拟器的单元测试 | CPU |

## 运行命令

```bash
cd 34-power-wall-ssd-kv
python3 test_gpu34.py -v
python3 sim_ssd_kv.py
python3 sim_afd_ep.py
python3 sim_power_wall.py
```

## 期望输出

`python3 test_gpu34.py -v` 通过全部 4 项单元测试（退出码 0）。三个模拟器关键输出如下：

- `sim_ssd_kv.py`：每 token FP8 KV `17408 B (17.0 KiB/tok)`，16-token 块 `4096 B (4 KiB)` 读放大 `1.00x`（对比未对齐 10-token 块 `1.60x`），1M 上下文 `65536` 块可装入 16-bit 块号，Q-outer 反向原子流量 `57.1% (256/448)`，Fast MegaEngine 将 68 层从 952 核压至 136 核（Rank0 为 137 核），每步节省 `4.49 ms` 发射与同步开销。
- `sim_afd_ep.py`：256 token/GPU、INT8 combine 下，EP8 单卡读权重 `2.97 GB`（受权重带宽限制，`252,342.6 tps/GPU`），EP16 单卡读权重减半至 `1.49 GB` 且单步最优（`0.586 ms`、`436,986.5 tps/GPU`），EP32 的 combine 通信升至 `0.467 ms` 成为主导瓶颈（`365,976.4 tps/GPU`）。
- `sim_power_wall.py`：示意参数下，能耗导向调优降低整层耗时 `7.7%`（其中 `41.3%` 来自下游算子频率恢复），人为限频反而退化 `+15.4%`，ABBA 交替协议精确抵消线性热漂移并测得 `0.600 ms (5.90%)` 净加速。
