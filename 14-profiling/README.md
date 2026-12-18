# GPU-14 Profiling：配套代码

[![在 Colab 中打开](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zyaochen/zero-to-gpu/blob/main/colab/14-profiling.ipynb)　CPU 练习和单元测试可以直接在 Colab 里跑。

性能分析的核心顺序：先用 Nsight Systems 看整体时间线、找真实空隙，再用 Nsight Compute 深挖单个热点核的瓶颈并按实际精度对齐 Roofline。本目录包含两个 CPU 分析器、四段真实 PyTorch CUDA 负载和一键抓取脚本。

## 文件清单

| 文件 | 环境 | 做什么 | 对应文档章节 |
|------|------|--------|-----------|
| `sim_prof_parse.py` | Python 3.9+ (仅标准库) | `nsys cuda_gpu_trace` 区间并集与真实空隙解析、`ncu` 无矛盾五分类、按精度选脊点的 Roofline 账本 | GPU-14 第 2、3、5、6 章 |
| `sim_gpu_util.py` | Python 3.9+ (仅标准库) | `nvidia-smi` GPU-Util vs DCGM SM Activity 对比与四种常见监控误区 | GPU-14 第 3、8 章 |
| `test_prof.py` | Python 3.9+ (仅标准库) | 8 项单元测试：区间并集、重叠流、五分类、多精度 Roofline 脊点、GPU-Util 边界 | 验收 |
| `sample_nsys_kernels.csv` | 任何机器 | 合成 `cuda_gpu_trace` 样例（含 `Start (ns)` 与 `Duration (ns)`，跨度 7.200 ms） | 实验素材 |
| `sample_ncu_metrics.csv` | 任何机器 | 合成 `ncu` 指标样例（含 `Precision` 与 `Tensor Pipe Active (%)`，覆盖 4 类典型核） | 实验素材 |
| `gpu_workload.py` | PyTorch + CUDA（CPU 可 `--dry-run`） | 四段真实 CUDA 负载（`launch_heavy` / `memory_bound` / `compute_latency` / `good_kernel`，带 NVTX 标注） | GPU-14 第 9–10 章 |
| `profile.sh` | CUDA + `nsys` / `ncu` | 一键抓 `nsys cuda_gpu_trace` CSV + 定向 `-c` `ncu` 报告（未在本仓库真卡复测） | GPU-14 第 2、4、8 章 |

## 运行方式

```bash
python3 sim_prof_parse.py nsys --csv sample_nsys_kernels.csv
python3 sim_prof_parse.py ncu --csv sample_ncu_metrics.csv --gpu h100-sxm
python3 sim_gpu_util.py scenario --num-kernel 1 --sm-occupancy 0.01
python3 sim_gpu_util.py mislead
python3 gpu_workload.py 4 --dry-run
python3 test_prof.py
```

## 期望输出

以下输出来自本机真实运行（无 GPU）：

### 解析 nsys 时间线（区间并集 + 真实空隙）

```
$ python3 sim_prof_parse.py nsys --csv sample_nsys_kernels.csv
                      设备利用率分析（区间并集口径）                       
------------------------------------------------------------
总墙钟跨度          :      7.200 ms
设备真实忙时间(并集):      6.559 ms ( 91.1%)
  其中 Kernel 累加  :      4.759 ms
  其中 Memcpy 累加  :      1.800 ms
设备真实空闲时间    :      0.641 ms (  8.9%)

                        按 Kernel 名统计                        
------------------------------------------------------------
Kernel 名                                  次数     总计(us)    均值(us)
------------------------------------------------------------------
ampere_bf16_s16816gemm_bf16_128x128        3     4191.5    1397.2
elementwise_scale_bf16_kernel              1      567.8     567.8

               真实时间线空隙（next_start - prev_end）               
------------------------------------------------------------
空隙段数            : 5
空隙总计            :      640.7 us（与空闲时间精确相等）
最大空隙            :      332.2 us
超过 100 us 的空隙 : 2 段 (250.0 us, 332.2 us)
结论: 存在 > 100 us 的时间线空洞，结合 NVTX / CPU 行排查同步等、发射等或主机开销。
```

### 分析 ncu 五分类与按精度 Roofline

```
$ python3 sim_prof_parse.py ncu --csv sample_ncu_metrics.csv --gpu h100-sxm
                    五分类瓶颈分析 (GPU: H100 SXM)                     
----------------------------------------------------------------
MEM:
  elementwise_scale_bf16_kernel: SOL-Memory 84.6% >= 60% 且高于 Compute (15.3%)，显存带宽受限
TENSOR:
  ampere_bf16_s16816gemm_bf16_128x128: SOL-Compute 78.5%，Tensor Pipe Active 72.4%，Tensor Core 算力受限
COMPUTE:
  fp32_sgemm_cublas_kernel: SOL-Compute 71.2%，Tensor Pipe 0.0%（非 Tensor 算力受限）
LATENCY:
  low_occ_dep_chain_fp32_kernel: SOL-Compute 24.0% 与 SOL-Memory 28.5% 均 < 60%，Occupancy 32.0%（延迟/占用率受限）

                     Stall Reason 排序（前 3 项）                     
----------------------------------------------------------------
  ampere_bf16_s16816gemm_bf16_128x128: MemDep 21.0%, ExecDep 18.4%, LG Throttle 8.5%
  fp32_sgemm_cublas_kernel: ExecDep 24.6%, MemDep 22.8%, LG Throttle 10.2%
  elementwise_scale_bf16_kernel: MemDep 68.4%, LG Throttle 6.2%, TCache Miss 4.3%
  low_occ_dep_chain_fp32_kernel: MemDep 48.0%, ExecDep 26.5%, LG Throttle 5.0%

                 按精度选脊点的 Roofline 账本 (H100 SXM)                 
----------------------------------------------------------------
  BF16 屋顶:  989.0 TFLOPS / 3.35 TB/s -> 脊点 295.2 FLOP/byte
  FP8  屋顶: 1979.0 TFLOPS / 3.35 TB/s -> 脊点 590.7 FLOP/byte
  FP32 屋顶:   67.0 TFLOPS / 3.35 TB/s -> 脊点  20.0 FLOP/byte

  ampere_bf16_s16816gemm_bf16_128x128 [BF16, 脊点 295.2 FLOP/byte]:
    SOL-Compute  78.5% | SOL-Memory  34.2% | 分类 TENSOR -> 接近 BF16 算力屋顶（位于脊点 295.2 FLOP/byte 右侧）
  fp32_sgemm_cublas_kernel [FP32, 脊点 20.0 FLOP/byte]:
    SOL-Compute  71.2% | SOL-Memory  31.5% | 分类 COMPUTE -> 接近 FP32 算力屋顶（位于脊点 20.0 FLOP/byte 右侧）
  elementwise_scale_bf16_kernel [BF16, 脊点 295.2 FLOP/byte]:
    SOL-Compute  15.3% | SOL-Memory  84.6% | 分类 MEM -> 撞显存带宽斜坡（位于 BF16 脊点 295.2 FLOP/byte 左侧）
  low_occ_dep_chain_fp32_kernel [FP32, 脊点 20.0 FLOP/byte]:
    SOL-Compute  24.0% | SOL-Memory  28.5% | 分类 LATENCY -> 未触及 FP32 算力或带宽屋顶（屋顶下方延迟/占用率受限，先消 stall / 提占用率）
```

### GPU-Util 场景演示

```
$ python3 sim_gpu_util.py scenario --num-kernel 1 --sm-occupancy 0.01
                GPU-Util vs SM Activity 场景分析                
------------------------------------------------------------
GPU 型号              : h100-sxm (132 SMs)
并发 kernel 数        : 1
每个 kernel 占用 SM % : 1.00% | 时间占空比: 100.0%

峰值活跃 SM 数        : 2 / 132
GPU-Util（nvidia-smi）: 100.0%
SM Activity（DCGM）   :   1.5%

警告: SM Activity 仅 1.5%（< 50%），数据并行度不足或存在大量空隙。
```

### 负载预览（无 GPU）

```
$ python3 gpu_workload.py 4 --dry-run
Workload 4: good_kernel
  内容: 4096x4096 BF16 GEMM（Tensor Core 对照组，算术强度 ~1365 FLOP/byte > 295）
  预期: TENSOR 瓶颈：高 SOL-Compute 与高 Tensor Pipe Active，接近 BF16 算力屋顶
  [dry-run] 未启动 CUDA；在 GPU 节点去掉 --dry-run 并配合 profile.sh 抓取。
```

### 单元测试

```
$ python3 test_prof.py
PASS (8 tests)
```

## 核心公式与口径

- **真实设备忙闲比**：按 `[Start, Start + Duration]` 合并多流重叠区间，求 `busy_ns / (max_end - min_start)`；真实空隙由相邻忙区间 `next_start - prev_end` 得到，各段空隙之和与 `idle_ns` 精确相等。
- **五分类与 Roofline 一致性**：先判小核高频发射（`LAUNCH`），再判 `SOL-Memory >= 60%`（`MEM`，撞带宽斜坡）与 `SOL-Compute >= 60%`（结合 `Tensor Pipe Active` 区分 `TENSOR` / `COMPUTE`，撞对应精度算力屋顶），两侧 SOL 均低时归为 `LATENCY`（位于屋顶下方，先提占用率与消停顿）。
- **按精度选脊点（H100 SXM）**：`BF16 = 989 / 3.35 ≈ 295.2 FLOP/byte`、`FP8 = 1979 / 3.35 ≈ 590.7 FLOP/byte`、`FP32 = 67 / 3.35 = 20.0 FLOP/byte`。

## GPU 侧脚本说明

- `gpu_workload.py` 在带 CUDA GPU 的节点上直接通过 PyTorch 启动四段带 NVTX 标注的真实 CUDA kernel（`python3 gpu_workload.py 1|2|3|4`）。
- `profile.sh` 先运行 `nsys profile` 并通过 `nsys stats --report cuda_gpu_trace --format csv` 导出含起始时间的逐条记录，再以 `--launch-count` 限量运行 `ncu`。如果节点常驻 `dcgm-exporter`，抓 Nsight 前需先执行 `dcgmi profile --pause`，完成后 `dcgmi profile --resume`。
