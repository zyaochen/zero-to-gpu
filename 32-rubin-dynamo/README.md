# 32-rubin-dynamo

GPU-32《Rubin 时代与 Dynamo 推理：Blackwell 之后的时间账（2026）》配套 CPU 模拟器与单元测试。仅依赖 Python 3.9+ 标准库（硬件规格复用 `../common/specs.py`）。

## 文件说明

| 文件 | 作用 | 环境 |
|---|---|---|
| `sim_rubin_dynamo.py` | 统一 H100 / GB300 / Vera Rubin 至每卡、稠密、单向口径并计算各精度脊点，核算 NVFP4（4.5 bit/val）字节节省，并完成 DeepSeek-V3 在 GB300 与 Rubin NVL72 上的五步解码拆解及上下文扫描 | CPU |
| `test_gpu32.py` | 单元测试（覆盖整柜稀疏口径归一、三代脊点对比、NVFP4 4.5 bit 与 MLA KV 字节核算、DeepSeek-V3 五步算例复算） | CPU |

## 运行命令

```bash
cd 32-rubin-dynamo
python3 test_gpu32.py -v
python3 sim_rubin_dynamo.py
python3 sim_rubin_dynamo.py --reqs 64 --ctx 4096
```

## 期望输出

`python3 test_gpu32.py -v` 通过全部 3 项单元测试（退出码 0）。默认参数（72 卡机柜、每卡 64 请求、平均上下文 4096）下 `python3 sim_rubin_dynamo.py` 的关键输出如下：

- 三代统一口径与脊点（FLOP/B）：H100（BF16 `295` / FP8 `591`）、GB300（BF16 `312` / FP8 `625` / FP4 `1875`）、Rubin（BF16 `208` / FP8 `911` / FP4 `1823`）；Rubin 相对 GB300 的 HBM 带宽为 `2.40x`、FP8 稠密 `3.50x`、BF16 稠密 `1.60x`（故 BF16 脊点反而下降）。
- NVFP4 字节账：每 16 个值共用 1 个 E4M3 缩放因子，有效位宽 `4.5 bit/val`（比朴素 4-bit 多 `12.5%`），相对 FP16 省 `3.56x`、相对 FP8 省 `1.78x`。
- DeepSeek-V3 解码每步拆解：GB300 基线（FP8 权重 `9.32 GB` + BF16 KV `18.42 GB`，KV 占 `66%`）读内存 `3.47 ms`、all-to-all `0.71 ms`、计算 `0.95 ms`；换到 Rubin 后读内存降至 `1.44 ms`（`2.40x`）；再叠加 NVFP4 权重（`5.24 GB`）+ FP8 KV（`9.21 GB`），GB300 读内存降至 `1.81 ms`（通信占比升至 `39%`），Rubin 降至 `0.75 ms`（通信 `0.43 ms` 占比升至 `57%`，成为下一个瓶颈）。
- 上下文扫描（Rubin、NVFP4+FP8）：上下文 `1K` 时通信（`0.43 ms`）已超过读内存（`0.39 ms`，`108.3%`）；上下文增至 `64K` 时 KV 升至 `147.37 GB`（占读内存字节 `96.6%`），读内存主导（`7.95 ms`）。
