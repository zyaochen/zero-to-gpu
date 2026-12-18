# GPU-09 驱动、CUDA 兼容与 Xid

[![在 Colab 中打开](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zyaochen/zero-to-gpu/blob/main/colab/09-driver.ipynb)　CPU 练习和单元测试可以直接在 Colab 里跑。

驱动与 CUDA 运行时兼容性检查（向后兼容 / 次版本兼容 / 前向兼容矩阵）、真实 NVIDIA Xid 日志解析与目录分诊、GPU 节点环境检查。

## 文件清单

| 文件 | 环境 | 做什么 | 对应文档章节 |
|------|------|-------|-----------|
| `sim_compat.py` | 本地 Python 3.9+ 标准库 | 按 NVIDIA 兼容规则判定 backward / minor-version / forward-compat（含不单调矩阵校验） | GPU-09 第 2-4 章 |
| `sim_xid.py` | 本地 Python 3.9+ 标准库 | 解析真实 `NVRM: Xid (PCI:...): <code>` 内核日志，按官方 Xid 目录给出即时/调查动作 | GPU-09 第 5-7 章 |
| `test_driver.py` | 本地 Python 3.9+ 标准库 | 14 条单元测试：三种兼容规则、非单调矩阵、Xid 格式解析与目录动作 | 测试校验 |
| `check_node.sh` | GPU 节点（部分需 root） | 检查节点驱动版本、GPU 信息、显存、温度、dmesg Xid 与 ECC 统计 | GPU-09 第 8-9 章 |

## 运行方式

### 1. CUDA 版本兼容检查

```bash
# 向后兼容（驱动 >= 运行时，无限制）
python3 sim_compat.py check --driver 615 --cudart 13.4

# 次版本兼容（同主版本旧驱动，需 SASS、禁 PTX JIT）
python3 sim_compat.py check --driver 580 --cudart 13.4

# 跨主版本前向兼容（查不单调矩阵）
python3 sim_compat.py check --driver 535 --cudart 13.5 --compat-pkg cuda-compat-13-5
python3 sim_compat.py check --driver 570 --cudart 13.5 --compat-pkg cuda-compat-13-5

# 常见版本组合（含 R515+11.8 与 R550+13.0 反例）
python3 sim_compat.py jumps

# Jetson 平台规则
python3 sim_compat.py jetson --jetpack 6.0 --container-cuda 12.6
```

### 2. Xid 错误诊断

```bash
# 查看 NVIDIA Xid 目录（即时动作 + 调查动作）
python3 sim_xid.py catalog

# 按分类或即时动作过滤（如 ecc_memory、RESTART_APP）
python3 sim_xid.py catalog --filter ecc_memory

# 生成真实 dmesg 格式的示例 Xid 日志并诊断
python3 sim_xid.py simulate --code 13 --pci 0000:03:00
python3 sim_xid.py simulate --code 95 --pci 0000:1b:00

# 从日志文件或管道解析真实内核日志
python3 sim_xid.py parse --log /var/log/kern.log
grep "NVRM: Xid" /var/log/messages | python3 sim_xid.py parse --stdin
```

### 3. 单元测试

```bash
python3 test_driver.py
```

### 4. 节点环境检查（生产 GPU 节点）

```bash
./check_node.sh
sudo ./check_node.sh --full
```

## 期望输出示例

### `sim_compat.py check --driver 580 --cudart 13.4`（次版本兼容）

```
驱动 R580 + libcudart 13.4：✓ minor-version
  理由：同主版本（CUDA 13.x）次版本兼容：驱动 R580（>= R580，UMD 13.0）运行 libcudart 13.4
  生效 CUDA UMD/运行版本：13.0
  限制与说明：
    · 不能使用 PTX JIT，二进制必须包含目标 GPU 架构的 SASS
    · 编译时 nvcc 必须指定目标架构（如 -arch=sm_90）
    · 依赖 CUDA 13.0 之后新驱动的特性会返回 cudaErrorCallRequiresNewerDriver
```

### `sim_xid.py simulate --code 13 --pci 0000:03:00`

```
示例内核日志行（真实 NVIDIA dmesg 格式）：
  Nov  4 10:45:23 gpu-node kernel: NVRM: Xid (PCI:0000:03:00): 13, pid=34812, name=python3, Graphics Exception: ESR 0x405840=0xa0040800

═══════════════════════════════════════════════════════════
PCI 0000:03:00  Xid 13：Graphics Engine Exception
═══════════════════════════════════════════════════════════
分类：app_or_compute
即时动作：RESTART_APP    调查动作：WORKFLOW_DEBUG_APP

含义：
  图形/计算引擎异常，典型原因是用户程序越界访问、非法指令或非法寄存器

常见原因：
  · 用户 CUDA kernel 越界访存、非法指令或寄存器错误（最常见）
  · 罕见情况下为驱动或硬件问题

处置与排查步骤：
  - 即时动作（RESTART_APP）：重启应用程序（无需重置 GPU 或重启节点）
  - 调查步骤 1：用 Compute Sanitizer memcheck 或 cuda-gdb 复现，定位非法访问代码行
  - 调查步骤 2：设 CUDA_DEVICE_WAITS_ON_EXCEPTION=1 出错后停住，再用 cuda-gdb 挂载排查
  - 调查步骤 3：前两步无结论且问题跟着卡走，再跑 DCGM 诊断并提交 bug
```

### `test_driver.py`

```
运行 GPU-09 驱动/CUDA 兼容与 Xid 测试...

✓ test_compat_backward_newer_driver
✓ test_compat_backward_exact_match
✓ test_compat_minor_version_cuda13
✓ test_compat_minor_version_r515_cuda118
✓ test_compat_cross_major_without_pkg
✓ test_compat_forward_matrix_non_monotonic
✓ test_compat_r550_not_in_forward_matrix
✓ test_compat_r550_cuda12_native_and_minor
✓ test_xid_parse_authentic_formats
✓ test_xid_catalog_actions
✓ test_xid_13_and_31_app_workflow
✓ test_xid_94_vs_95_and_79
✓ test_xid_154_recovery_summary
✓ test_xid_unknown_code

==================================================
全部 14 条测试通过 ✓
==================================================
```

## 核心数字

- **三种兼容**：驱动 >= 运行时为向后兼容（无限制）；同主版本旧驱动为次版本兼容（CUDA 11.x >= R450、12.x >= R525、13.x >= R580，禁 PTX JIT）；跨主版本需前向兼容包 `cuda-compat-X-Y`。
- **前向兼容矩阵不单调**：`cuda-compat-13-5` 在 R535/R580/R595/R610/R615 兼容，在 R570/R590 不兼容；R550 不在矩阵中。
- **Xid 目录分级**：Xid 13/31/94 即时动作为 `RESTART_APP`；Xid 64/95/119 为 `RESET_GPU`；Xid 79 为 `RESTART_BM`；Xid 63/92 为 `IGNORE`；多条同现优先看 Xid 154。

## 参考文献

- NVIDIA CUDA Compatibility：https://docs.nvidia.com/deploy/cuda-compatibility/
- NVIDIA CUDA Toolkit Release Notes：https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/
- NVIDIA Xid Errors Catalog：https://docs.nvidia.com/deploy/xid-errors/analyzing-xid-catalog.html
