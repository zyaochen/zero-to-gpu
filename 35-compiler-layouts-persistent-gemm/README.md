# 35-compiler-layouts-persistent-gemm

GPU-35《编译器 Layout 建模与九步高性能 GEMM：从 Swizzle、Persistent Kernel 到动态扫描》配套 CPU 模拟器与单元测试。仅依赖 Python 3.10+ 标准库。

## 文件说明

| 文件 | 作用 | 环境 |
|---|---|---|
| `sim_layout_gemm_scan.py` | 复现 Blackwell B200 九步 FP16 GEMM 演进与 `mbarrier` 奇偶相位校验、SMEM 32-Bank XOR Swizzle 冲突数、Gluon `BlockedLayout` 平铺寄存器与广播分析、`dot_scaled` 字节步进、Grouped GEMM 静态持久调度及三级并行前缀扫描与 RLE 压缩解压 | CPU |
| `test_gpu35.py` | 9 项单元测试，校验九步单调加速与 744× 峰值、相位奇偶约束、Swizzle 零冲突、Gluon 平铺与广播、Grouped GEMM 均衡度、三级 Scan 与 RLE 编解码精确还原 | CPU |

## 运行命令

```bash
cd 35-compiler-layouts-persistent-gemm
python3 test_gpu35.py -v
python3 sim_layout_gemm_scan.py
python3 sim_layout_gemm_scan.py --scenario gemm
python3 sim_layout_gemm_scan.py --scenario scan
```
