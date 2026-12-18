# 33-tensor-core-generations

GPU-33《Tensor Core 三代跃迁：Volta→Turing→Ampere→Hopper，为什么每代都要重写 kernel》配套 CPU 模拟器与单元测试。仅依赖 Python 3.9+ 标准库（硬件规格与 `../common/specs.py` 互相核对）。

## 文件说明

| 文件 | 作用 | 环境 |
|---|---|---|
| `sim_tc_generations.py` | 核对 Volta / Turing / Ampere / Hopper 四代每 SM 乘加速率与峰值恒等式，计算三笔账（脊点右移、MMA 发射节奏、共享内存每时钟读取压力与分块扫描），并复现 FlashAttention-2/3 在 H100 上的消融与重叠模型 | CPU |
| `test_gpu33.py` | 单元测试（覆盖四代峰值核验与 T4 脊点反超 V100、`wgmma` 128x 粒度与 32→64→128 B/clk SMEM 压力翻倍、FA3 消融与流水重叠） | CPU |

## 运行命令

```bash
cd 33-tensor-core-generations
python3 test_gpu33.py -v
python3 sim_tc_generations.py
python3 sim_tc_generations.py --tile-m 64 --tile-n 256
```

## 期望输出

`python3 test_gpu33.py -v` 通过全部 3 项单元测试（退出码 0）。默认参数（`tile 64x64`）下 `python3 sim_tc_generations.py` 的关键输出如下：

- 四代规格核验（峰值 = SM × 每 SM 乘加 × 2 × 时钟）：V100（`80 SM, 512 FMA/SM, 125.0 TF, 脊点 138.9`）、T4（`40 SM, 512 FMA/SM, 65.0 TF, 脊点 203.1`）、A100 40GB（`108 SM, 1024 FMA/SM, 312.0 TF, 脊点 200.6`）、H100 SXM5（`132 SM, 2048 FMA/SM, 989.5 TF, 脊点 295.4`）；V100 到 H100 峰值涨 `7.92x`、带宽涨 `3.72x`、脊点右移 `2.13x`。
- 第二笔账（每 SM 发射间隔）：V100 `wmma m16n16k16` 每 `8.0` 周期发 1 条；A100 `mma.sync m16n8k16` 每 `2.0` 周期发 1 条；旧指令放到 H100 需每 `1.0` 周期发 1 条；原生 `wgmma m64n256k16`（`262144 FMA/inst`）放宽至每 `128.0` 周期发 1 条。
- 第三笔账（共享内存读取压力，`64x64` FP16 分块）：每 SM 每时钟读取量从 V100 的 `32.0 B/clk` 翻倍至 A100 的 `64.0 B/clk`、H100 的 `128.0 B/clk`；在 H100 上将分块扩至 `64x256 / 128x256` 可压低至 `80.0 / 48.0 B/clk`。
- 五步案例（FlashAttention-2 vs FlashAttention-3 on H100）：FP16 Tensor Core（`989 TF`）与 SFU 指数单元（`3.9 TF`）相差 `253.6x`；FA2 利用率仅 `35.0% (346.1 TF)`，FA3 消融中仅流水 `570.0 TF (4.105 ms)`、仅 warp 分工 `582.0 TF (4.021 ms)`、两者结合达 `661.0 TF (3.538 ms, +16.0% TFLOPS / -13.8% 时间)`，最佳形状峰值达 `740.0 TF (74.8%)`。
