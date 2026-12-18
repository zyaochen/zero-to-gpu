# 13-nvlink

[![在 Colab 中打开](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zyaochen/zero-to-gpu/blob/main/colab/13-nvlink.ipynb)　CPU 练习和单元测试可以直接在 Colab 里跑。

GPU-13 NVLink 与 NVSwitch 配套代码。单机内部的四层互连、环形 all-reduce 带宽模型、真实 `nvidia-smi topo -m` 符号矩阵解析，以及 `nccl-tests`（`all_reduce_perf`）日志验收判定。

## 文件清单

| 文件 | 环境 | 做什么 | 对应文档章节 |
|------|------|--------|-----------|
| `sim_nvlink.py` | CPU Python 3.9+ | NVLink 1–6 代际带宽（同步自 `common/specs.py`，含 Rubin 3000 GB/s 双向）、环形 all-reduce 模型、真实 `nvidia-smi topo -m` 符号矩阵解析 | 第 2–7 章 |
| `sim_nccl_check.py` | CPU Python 3.9+ | 解析真实 `nccl-tests` `all_reduce_perf` 列格式日志，对标每方向天花板判定 PASS/WARN/FAIL | 第 6–7 章 |
| `test_nvlink.py` | CPU Python 3.9+ | 单元测试：规格值、环形公式、单调性、符号拓扑解析、合成日志判定 | 验收 |
| `topo_sample_8gpu_nvswitch.txt` | 无 GPU | H100 HGX 样例：8 卡全互联 `NV18`（真实 `topo -m` 符号格式） | 第 4 章 |
| `topo_sample_8gpu_hybrid.txt` | 无 GPU | 混合拓扑样例：GPU0..3 与 GPU4..7 各自 `NV18`，跨组经 `SYS` | 第 5 章 |
| `nccl_test_h100_8gpu_good.log` | 无 GPU | **合成样例（SYNTHETIC FIXTURE，非真机实测）**：真实 `all_reduce_perf` 格式，1 GiB busbw 382.83 GB/s（85.1%） | 第 6–7 章 |
| `nccl_test_h100_8gpu_pcie_hybrid.log` | 无 GPU | **合成样例（SYNTHETIC FIXTURE，非真机实测）**：一跳退回 PCIe Gen5 x16，1 GiB busbw 52.40 GB/s（11.6%） | 第 5–7 章 |

## 运行方式

```bash
python3 sim_nvlink.py specs
python3 sim_nvlink.py ring --gen nvlink4 --n 8
python3 sim_nvlink.py ring --n 8 --slowest pcie5 --alpha-us 5 --msg 1e8
python3 sim_nvlink.py topo-parse topo_sample_8gpu_hybrid.txt
python3 sim_nccl_check.py threshold
python3 sim_nccl_check.py parse nccl_test_h100_8gpu_good.log
python3 sim_nccl_check.py parse nccl_test_h100_8gpu_pcie_hybrid.log
python3 test_nvlink.py
```

口径：
- 厂商标的 600 / 900 / 1800 / 3000 GB/s 为单卡双向合计；算通信时间与对标 `busbw` 一律用每方向带宽（A100 300、H100 450、B200 900、Rubin 1500 GB/s）。
- `nccl-tests` 的 `busbw = algbw × 2(n−1)/n`，直接和环上最慢一跳的每方向带宽比较；8 卡 H100 走 NVSwitch 时天花板是 450 GB/s，`algbw` 天花板是 450 × 8/14 ≈ 257.1 GB/s。
- 带宽验收以大消息（>= 256 MiB）为准，小消息主要反映固定延迟；PASS >= 80%、WARN 50%–80%、FAIL < 50% 为仓库约定线，生产环境应替换为同机型实测基线。

## 期望输出

以下输出来自本机真实运行（无 GPU）：

### specs

```
$ python3 sim_nvlink.py specs
gen       GPU       link/dir  links     GPU/dir   GPU bidir 备注
------------------------------------------------------------------------
nvlink1   P100       20 GB/s      4     80 GB/s    160 GB/s  
nvlink2   V100       25 GB/s      6    150 GB/s    300 GB/s  
nvlink3   A100       25 GB/s     12    300 GB/s    600 GB/s  
nvlink4   H100       25 GB/s     18    450 GB/s    900 GB/s  
nvlink5   B200       50 GB/s     18    900 GB/s   1800 GB/s  
nvlink6   Rubin    41.7 GB/s     36   1500 GB/s   3000 GB/s  初步规格（取自 common/specs.py）

口径：厂商宣传的 600 / 900 / 1800 / 3000 GB/s 为双向合计；算通信时间与对标 busbw 一律用 GPU/dir。
```

### ring（NVSwitch）

```
$ python3 sim_nvlink.py ring --gen nvlink4 --n 8
ring all-reduce, slowest hop: nvlink4 (450 GB/s per dir per GPU), alpha 0.0 us/step
 GPUs      size     algbw     busbw        time  busbw/B
----------------------------------------------------------
    2    1.0 GB     450.0     450.0     2222 us  100.0%
    4    1.0 GB     300.0     450.0     3333 us  100.0%
    8    1.0 GB     257.1     450.0     3889 us  100.0%
```

### ring（环上有一跳 PCIe Gen5，100 MB，每步 5 µs）

```
$ python3 sim_nvlink.py ring --n 8 --slowest pcie5 --alpha-us 5 --msg 1e8
ring all-reduce, slowest hop: pcie5 (63.015 GB/s per dir), alpha 5.0 us/step
 GPUs      size     algbw     busbw        time  busbw/B
----------------------------------------------------------
    2  100.0 MB      62.6      62.6     1597 us   99.4%
    4  100.0 MB      41.5      62.2     2410 us   98.8%
    8  100.0 MB      35.1      61.5     2847 us   97.5%
```

### topo-parse（混合拓扑）

```
$ python3 sim_nvlink.py topo-parse topo_sample_8gpu_hybrid.txt
nvidia-smi topo -m 符号矩阵解析：8 个 GPU（共 56 个有向卡对）

符号       类型                                 有向对数       占比
------------------------------------------------------------
NV18     NVLink 直连 / NVSwitch（NV#）            24    42.9%
SYS      跨 NUMA 节点（QPI/UPI/xGMI）              32    57.1%

NVLink 链路对（NV#）  ：24 / 56（42.9%）
PCIe / SYS 链路对     ：32 / 56（57.1%）

结论：
  ⚠ 混合拓扑：24 对走 NVLink，其余 32 对经 PCIe/SYS；
    跨组 8 卡环形 all-reduce 将被最慢一跳拖低到 PCIe/SYS 量级。
```

### threshold

```
$ python3 sim_nccl_check.py threshold
hop                    每方向上限    PASS >=    WARN >=
----------------------------------------------------
nvlink3            300.0 GB/s      240.0      150.0
nvlink4            450.0 GB/s      360.0      225.0
nvlink5            900.0 GB/s      720.0      450.0
nvlink6           1500.0 GB/s     1200.0      750.0
pcie-gen5-x16       63.0 GB/s       50.4       31.5
```

### parse（全 NVLink 合成样例）

```
$ python3 sim_nccl_check.py parse nccl_test_h100_8gpu_good.log
nccl-tests all_reduce_perf 日志：nccl_test_h100_8gpu_good.log
注：此文件为合成测试样例（SYNTHETIC FIXTURE），用于演示解析与判定逻辑，非真机实测。
检测到 GPU rank 数：8
对标每方向天花板（nvlink4，8 卡）：450 GB/s

      size   time(us)     algbw     busbw       效率         判定
----------------------------------------------------------------
     8 MiB       89.5     93.73    164.03    36.5%  FAIL(小消息)
    64 MiB      365.4    183.66    321.40    71.4%  WARN(小消息)
   256 MiB     1289.0    208.25    364.44    81.0%       PASS
   1.0 GiB     4908.3    218.76    382.83    85.1%       PASS

大消息（>= 256 MiB）验收总结：
  结果：2 PASS，0 WARN，0 FAIL | busbw 范围：364.44 - 382.83 GB/s
  ✓ PASS：大消息 busbw 达到每方向天花板 80% 以上（仓库约定线，生产请替换为同机型基线）。
```

### parse（PCIe 一跳合成样例）

```
$ python3 sim_nccl_check.py parse nccl_test_h100_8gpu_pcie_hybrid.log
nccl-tests all_reduce_perf 日志：nccl_test_h100_8gpu_pcie_hybrid.log
注：此文件为合成测试样例（SYNTHETIC FIXTURE），用于演示解析与判定逻辑，非真机实测。
检测到 GPU rank 数：8
对标每方向天花板（nvlink4，8 卡）：450 GB/s

      size   time(us)     algbw     busbw       效率         判定
----------------------------------------------------------------
     8 MiB      361.2     23.22     40.64     9.0%  FAIL(小消息)
    64 MiB     2376.4     28.24     49.42    11.0%  FAIL(小消息)
   256 MiB     9149.1     29.34     51.35    11.4%       FAIL
   1.0 GiB    35863.1     29.94     52.40    11.6%       FAIL

大消息（>= 256 MiB）验收总结：
  结果：0 PASS，0 WARN，2 FAIL | busbw 范围：51.35 - 52.40 GB/s
  ✗ FAIL：大消息 busbw 低于天花板 50%，检查 topo -m（是否退回 PCIe/SYS）、NCCL_P2P_* 与 Fabric Manager。
```

### 单元测试

```
$ python3 test_nvlink.py
PASS (9 tests)
```
