# 31-agent-serving

GPU-31《Agent Workload Serving：会话原语与约束解码》配套 CPU 模拟器与单元测试。仅依赖 Python 3.9+ 标准库（硬件规格复用 `../common/specs.py`）。

## 文件说明

| 文件 | 作用 | 环境 |
|---|---|---|
| `sim_agent_serving.py` | 核算 Agent 长会话 KV 容量、留还是丢（Keep-vs-Drop）停顿分界线、主机内存卸载回载加速比、5 分钟 vs 1 小时缓存寿命（TTL）成本与轨迹回放、路由键分片及上下文压缩账本 | CPU |
| `test_gpu31.py` | 单元测试（覆盖第 261 步 54.6 GB / 15.2 s / 178 s 分界线 / 142x 卸载加速、12x 逐出价差、0.65 次回本阈值及 70% 压缩算例） | CPU |

## 运行命令

```bash
cd 31-agent-serving
python3 test_gpu31.py -v
python3 sim_agent_serving.py
python3 sim_agent_serving.py --ctx 166721 --out 151 --mfu 0.5
```

## 期望输出

`python3 test_gpu31.py -v` 通过全部 3 项单元测试（退出码 0）。默认参数（AgentSysBench 第 261 步：`166,721` 输入 / `151` 输出、8×H100、`MFU=0.50`）下 `python3 sim_agent_serving.py` 的关键输出如下：

- 会话 KV、留丢分界线与主机回载：输入/输出比 `1104.1x`；Llama-3-70B 该步 KV `54.6 GB`（占 8×H100 整机显存 `8.5%`），整段重算（含因果注意力二次项，共约 `60.0 PFLOP`）需 `15.15 s`，留丢相等的停顿分界线为 `178 s (3.0 min)`；经 8 路 PCIe Gen5（`512 GB/s`）从主机内存回载仅 `0.107 s`，比重算快 `142x`（Llama-3-8B 同上下文 KV `21.9 GB`、分界线 `74 s`、回载快 `59x`）。
- 提示词缓存过期账本与轨迹回放：按 Opus 4.6 标价，第 261 步命中仅 `$0.087`、逐出重写达 `$1.05`（`12.0x`）；升级 1 小时寿命的理论回本门槛为每段前缀避免 `0.65` 次逐出；200 会话 20 轮轨迹回放中，5 分钟 TTL 导致 `91.0%` 会话被逐出、重写占总成本 `42.7%`（`$271.20`），1 小时 TTL 消除逐出并将总成本降至 `$208.20`。
- 路由键分片与压缩：按 `15 req/min/key`，`600 req/min` 需拆为 `40` 个 `prompt_cache_key`；70% 压缩将第 261 步从 `166,721 -> 50,016 tok`（KV `54.6 -> 16.4 GB`），平均 `156 s / 5K` 输出折合 `31.2 ms/out tok`。
