# 27-nvl72

GPU-27《NVL72 与 Grace-Blackwell Superchip：打穿 TP=8》配套 CPU 模拟器与单元测试。仅依赖 Python 3.9+ 标准库（硬件规格复用 `../common/specs.py`）。

## 文件说明

| 文件 | 作用 | 环境 |
|---|---|---|
| `sim_nvl72.py` | 核对 GB200 NVL72 机柜端口守恒与 C2C/LPDDR5X 带宽比，计算 Llama-3-405B 在 H100 与 NVL72 上不同 TP 度数的通信/权重读账本、MoE all-to-all 域内外对比与故障域 MTBF | CPU |
| `test_gpu27.py` | 单元测试（覆盖 9×144=72×18 端口守恒、405B TP 表复算、启动延迟对高 TP 的影响、Llama 3 故障域 9 倍缩尺） | CPU |

## 运行命令

```bash
cd 27-nvl72
python3 test_gpu27.py -v
python3 sim_nvl72.py
python3 sim_nvl72.py --batch 64 --launch-us 10
```

## 期望输出

`python3 test_gpu27.py -v` 通过全部 3 项单元测试（退出码 0）。默认参数（`batch=64, launch=0.0 us`）下 `python3 sim_nvl72.py` 的关键输出如下：

- 机柜拓扑与 Superchip 比值：`36` 颗 Grace CPU + `72` 张 Blackwell GPU，交换端口与 GPU 链路精确守恒 `1296 == 1296`；单卡 NVLink 5 双向 `1800 GB/s`（单向 `900 GB/s`）、整柜 `129.6 TB/s`；单托盘快内存 `1704 GB`；C2C 带宽为 PCIe Gen5 的 `7.03x`，Superchip HBM 为 Grace LPDDR5X 的 `31.25x`；GB200 较 H100 BF16 稠密 `2.53x`、HBM `2.39x`（脊点 `295.2 -> 312.5 FLOP/B`）。
- Llama-3-405B TP 解码账本（批大小 64）：H100 TP8 通信 `2.06 ms`（BF16 OOM）；H100 跨机 TP16 通信 `19.82 ms` 超过读权重 `15.11 ms`（比值 `1.31`）；NVL72 TP16 通信 `1.10 ms` 对读权重 `6.33 ms`（比值 `0.17`）；NVL72 TP72 通信 `1.16 ms` 与读权重 `1.41 ms` 接近（比值 `0.82`）。
- 部署单元与 MoE all-to-all：DeepSeek-V3 prefill 单元（32 卡）占 `0.44` 机柜，decode 单元（320 卡）占 `4.44` 机柜，16384 卡训练占 `227.6` 机柜；MoE all-to-all 域内 `0.71 ms` vs 50 GB/s 网卡 `12.77 ms`（`18x`）。
- 故障域 MTBF（Llama 3 口径）：8 卡域 `263.9 天`，16 卡域 `132.0 天`，72 卡域全原因 `29.3 天`（仅 GPU 故障 `50.0 天`）。
