# 23-inference

[![在 Colab 中打开](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zyaochen/zero-to-gpu/blob/main/colab/23-inference.ipynb)　CPU 练习和单元测试可以直接在 Colab 里跑。

GPU-23 推理系统的配套练习：KV cache 显存账本与 TP 并发、带 HBM 容量校验的 Decode 延迟与吞吐、Prefill Roofline、单次 KV 传输与 DistServe Goodput。

| 文件 | 环境 | 做什么 | 对应文档章节 |
|---|---|---|---|
| `sim_kv.py` | CPU (Python 3.9+) | 按模型配置计算 KV 字节、除以 TP 算单卡最大并发、对比 MHA(含层数 L)/GQA/MLA/INT4 压缩比、带容量检查的 batch 扫描 | 第 2–3、8 章 |
| `sim_decode.py` | CPU (Python 3.9+) | 带 HBM 容量校验的 Decode 延迟与吞吐扫描、模型对比、Roofline 分析与 OOM 边界 | 第 4 章 |
| `sim_pd.py` | CPU (Python 3.9+) | Roofline 预填充 `max(FLOPs/Peak, Bytes/BW)`、单次 KV 传输延迟、PD 实例配比与 DistServe 双 SLO Goodput | 第 1、7、9 章 |
| `test_kv.py` | CPU (Python 3.9+) | 校验 OPT-13B FP16 (819,200 B/tok)、MHA 基准、TP=8 并发=88、HBM OOM 拦截、Prefill Roofline、KV 传输与 DistServe Goodput | 全章 |

## 运行

```bash
cd zero-to-gpu/23-inference

# 测试
python3 test_kv.py

# KV cache 账本与并发（Llama 3 70B TP=8，8B TP=1）
python3 sim_kv.py config --model llama-70b-bf16 --tp 8
python3 sim_kv.py capacity --model llama-70b-bf16 --gpu h100-sxm --tp 8 --batch 64
python3 sim_kv.py compare --model llama-70b-bf16 --seq-len 16384
python3 sim_kv.py scaling --gpu h100-sxm --tp 8

# Decode 延迟与吞吐（超 HBM 自动标 OOM）
python3 sim_decode.py latency --model llama-70b-bf16 --gpu h100-sxm --tp 8
python3 sim_decode.py compare --gpu h100-sxm

# Prefill Roofline、单次 KV 传输、PD 分离与 DistServe Goodput
python3 sim_pd.py prefill_roofline --model llama-70b-bf16 --gpu h100-sxm --tp 8
python3 sim_pd.py kv_transfer --model llama-70b-bf16 --seq-len 4096 --tp 8
python3 sim_pd.py pd_split --model llama-70b-bf16 --total-gpus 32 --tp 8
python3 sim_pd.py goodput --model llama-70b-bf16 --gpu h100-sxm --tp 8
```

## 期望输出

- `test_kv.py`：`7/7 全部测试通过 ✓`（含 OPT-13B FP16 = 819,200 B/tok ≈ 800 KiB、Llama 3 70B GQA 8.0x / 省 87.5%、TP=8 16K 最大并发 = 88、batch=256 OOM 拦截）。
- `sim_kv.py capacity --model llama-70b-bf16 --gpu h100-sxm --tp 8 --batch 64`：每卡可用 KV 59.70 GB，2048 tok 最大并发 711，16384 tok 最大并发 88。
- `sim_kv.py compare --model llama-70b-bf16 --seq-len 16384`：MHA 基准 42949.7 MB，GQA 5368.7 MB（8.0x，节省 87.5%）。
- `sim_kv.py scaling --gpu h100-sxm --tp 8`：16384 tok 下 batch=88 HBM 下限 22.90 ms（3843.3 tok/s），batch=256 标 `OOM(max=88)`。
- `sim_pd.py prefill_roofline --model llama-70b-bf16 --gpu h100-sxm --tp 8`：B=1, S=4096 算力约束，峰值下限 `73.10 ms`。
- `sim_pd.py kv_transfer --model llama-70b-bf16 --seq-len 4096 --tp 8`：每卡 167.77 MB，50 GB/s RDMA 单次传输 `3.36 ms`（预填充的 4.6%），450 GB/s NVLink `0.37 ms`。

## 依赖

- Python 3.9+（仅标准库）
- `common/specs.py`（共用 GPU 规格表）
