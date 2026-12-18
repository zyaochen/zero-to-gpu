# 26-cxl

GPU-26《CXL：一致性互连与 KV offload 工程化》配套 CPU 模拟器与单元测试。仅依赖 Python 3.9+ 标准库（硬件规格复用 `../common/specs.py`）。

## 文件说明

| 文件 | 作用 | 环境 |
|---|---|---|
| `sim_cxl_kv.py` | 核算 HBM / 主机 DRAM / CXL 三层 KV 容量账、Linux CXL Access Coordinates（延迟相加与带宽取最小）、流式读取 vs 回载 vs 重算对比及写回策略流量 | CPU |
| `test_gpu26.py` | 单元测试（覆盖 Llama-3-70B KV 几何、链路带宽公式、CXL-A 交织上限、52.3x 流式退化与回载对比重算） | CPU |

## 运行命令

```bash
cd 26-cxl
python3 test_gpu26.py -v
python3 sim_cxl_kv.py
python3 sim_cxl_kv.py --model llama3-405b --ctx 16384 --mfu 0.5
```

## 期望输出

`python3 test_gpu26.py -v` 通过全部 4 项单元测试（退出码 0）。默认参数（Llama-3-70B、TP=8、16K 上下文）下 `python3 sim_cxl_kv.py` 的关键输出如下：

- 容量账：每 token KV `327680 B`（每卡 `40960 B`），4K / 16K 请求分别为 `1.342 GB / 5.369 GB`；8×H100 HBM KV 预算（`477.6 GB`）容纳 `88.96` 个 16K 请求，主机 DRAM 一半（`1000 GB`）容纳 `186.26` 个，单张 128 GB CXL 卡容纳 `23.84` 个。
- 访问坐标：单向链路带宽 PCIe 5.0 x16 `64 GB/s`、CXL 3.0 x16 `128 GB/s`、CXL 4.0 x16 `256 GB/s`；每卡 16-token 块（`640 KiB`）经 PCIe 拷贝耗时 `10.24 us`（400Gb NIC 为 `13.11 us`），Pond 额外 `+90 ns` 延迟仅占 `0.88%`；真实 CXL-A 卡实测读带宽 `17.66 GB/s`（DDR5-4800 的 46%），喂满 8 张 GPU 的 PCIe（`512 GB/s`）需 `29` 张卡。
- 流式 vs 回载 vs 重算（8×H100、`MFU=0.50`）：流式读取比 HBM 慢 `52.3x`；16K 请求经 HBM 读 `0.200 ms`，8 路 PCIe 回载 `10.49 ms`，单张 CXL-A 回载 `303.9 ms`，均快于整段重算 `584.8 ms`（4K 请求为 `2.62 ms / 76.0 ms` 对重算 `146.2 ms`）。
- 写回策略流量（16K、1 req/s）：`write_through` 需 `21.47 GB/s`（打满单张 CXL-A），`write_through_selective` 降至 `8.59 GB/s`，`write_back` 仅 `1.34 GB/s`。
