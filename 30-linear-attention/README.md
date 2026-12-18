# 30-linear-attention

GPU-30《线性注意力与 KDA：KV 消失之后的 serving》配套 CPU 模拟器与单元测试。仅依赖 Python 3.9+ 标准库。

## 文件说明

| 文件 | 作用 | 环境 |
|---|---|---|
| `sim_linear_attn.py` | 核算 Qwen3-Next（36 层 GDN + 12 层全注意力）与 Kimi Linear（20 层 KDA + 7 层 MLA）的 KV 与固定状态显存交叉点、状态检查点开销、双池并发与最优池比例，以及纯标准库 GDN / KDA 递推核验 | CPU |
| `test_gpu30.py` | 单元测试（覆盖 Qwen3-Next 3072 tok 交叉点、Kimi Linear 73.9% 节余、40 GB 双池 250 并发/3427 tok 均衡点及 GDN/KDA 递推恒等式） | CPU |

## 运行命令

```bash
cd 30-linear-attention
python3 test_gpu30.py -v
python3 sim_linear_attn.py
python3 sim_linear_attn.py --cache-gb 40 --pool-ratio 0.9
```

## 期望输出

`python3 test_gpu30.py -v` 通过全部 3 项单元测试（退出码 0）。默认参数下 `python3 sim_linear_attn.py` 的关键输出如下：

- 全注意力对照与混合模型显存账：Llama-3-70B 在 1M 上下文（`1,048,576 tok`）单请求 KV 达 `343.60 GB`。Qwen3-Next 每 token KV `24576 B`（全注意力基线的 `25.0%`），每请求状态 FP32 `75.5 MB` / BF16 `37.7 MB`，KV 与 FP32 状态在 `3072 tok` 处相等（BF16 状态在 `1536 tok`）；上下文 `4K / 32K / 256K` 总显存分别 `0.176 / 0.881 / 6.518 GB`。Kimi Linear 每 token KV `8064 B`（全 MLA 基线 `31104 B` 的 `25.9%`），FP32 状态 `41.9 MB`（交叉点 `5201 tok`），上下文 `4K / 128K / 1M` 较全 MLA 分别节省 `41.2% / 73.0% / 73.9%`。
- 状态检查点开销（Qwen3-Next FP32、`ctx=32768`）：每 `256 tok` 存一份需 `128` 份共 `9.66 GB`（达 KV 的 `12.0x`），仅请求结束存 1 份仅 `0.08 GB`（`0.1x` KV）。
- 双池并发（40 GB 缓存、`mamba-full-memory-ratio=0.90`）：状态池 `18.95 GB`（`no_buffer` 装 `250` 请求）、KV 池 `21.05 GB`（装 `856,633 tok`），在平均上下文 `3427 tok/req` 处两池同步饱和；开启投机 4-token `extra_buffer (1.16x)` 并发降至 `216`，非投机 `extra_buffer (2.00x)` 降至 `125`；平均上下文 `16384` 时最优池比例为 `0.188`。
