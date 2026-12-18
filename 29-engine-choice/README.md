# 29-engine-choice

GPU-29《推理引擎实战：SGLang vs vLLM 选型》配套 CPU 模拟器与单元测试。仅依赖 Python 3.9+ 标准库（硬件规格复用 `../common/specs.py`）。

## 文件说明

| 文件 | 作用 | 环境 |
|---|---|---|
| `sim_engine_tradeoff.py` | 量化块哈希（vLLM）vs token 级 radix（SGLang）前缀复用率、分块预填充 token 预算的 TTFT/ITL 权衡、CPU-GPU 重叠调度加速，以及多实例轮询 / 会话粘连 / 缓存感知路由模拟 | CPU |
| `test_gpu29.py` | 单元测试（覆盖块大小 16 复用率、70B 预算 2048 vs 8192 算例、ITL SLO 反推预算、CPU 重叠恒等式、偏斜流量下路由命中率与均衡度） | CPU |

## 运行命令

```bash
cd 29-engine-choice
python3 test_gpu29.py -v
python3 sim_engine_tradeoff.py
python3 sim_engine_tradeoff.py --prompt 32768 --itl-slo 100 --skew 1.0
```

## 期望输出

`python3 test_gpu29.py -v` 通过全部 4 项单元测试（退出码 0）。默认参数下 `python3 sim_engine_tradeoff.py` 的关键输出如下：

- 前缀缓存粒度（块大小 16）：前缀 `30 / 100 / 1000 / 4096` token 分别复用 `16 (53.3%) / 96 (96.0%) / 992 (99.2%) / 4096 (100.0%)`。
- 分块预填充预算扫描（Llama-3-70B、8×H100、64 并发 decode、32768 新提示词）：预算 `2048` 需 `17` 步、ITL `79.2 ms`、TTFT `1.31 s`；预算 `8192` 需 `5` 步、ITL `298.4 ms`、TTFT `1.21 s`；不分块一次卡顿 `1169 ms`；满足 `ITL <= 100 ms` 的最大预算为 `2629` token。
- CPU-GPU 重叠模型（`t_GPU=5.0 ms`）：`t_CPU=0.5 / 1.0 / 5.0 ms` 重叠后分别提速 `1.10x / 1.20x / 2.00x`（串行时 GPU 空等比例 `9.1% / 16.7% / 50.0%`）。
- 多实例路由（4 worker、8 前缀组、Zipf `skew=1.0`）：`round_robin` 命中率 `36.5%`（Max/Mean `1.00`）；纯 `sticky` 命中率 `99.0%` 但热点倾斜达 `1.71`；带负载上限的 `cache_aware` 命中率 `91.6%` 且 Max/Mean 控制在 `1.16`。
