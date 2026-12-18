#!/usr/bin/env python3
"""GPU 负载生成器：四段真实 PyTorch CUDA 负载用于 nsys / ncu profiling 练习。
对应 GPU-14 第 9、10 章。

需要环境（真实 GPU 运行）：
  - NVIDIA GPU + CUDA 驱动 + PyTorch（支持 torch.cuda）
  - 配合 profile.sh 使用 nsys / ncu 抓取并交给 sim_prof_parse.py 分析

在无 GPU 机器上可传 --dry-run 查看四段负载的参数与预期瓶颈形态（不启动 CUDA）。

四段负载：
  1. launch_heavy     - 2000 次 1024 元素微核发射（小核高频，发射空隙主导）
  2. memory_bound     - 64M BF16 元素逐点访存 + 转置拷贝（高 SOL-Memory，低算术强度）
  3. compute_latency  - 串行短向量依赖链（低占用率，高依赖停顿）
  4. good_kernel      - 4096x4096 BF16 GEMM（Tensor Core 计算受限对照组）

用法：
  python3 gpu_workload.py 1
  python3 gpu_workload.py 4 --iters 10
  python3 gpu_workload.py 1 --dry-run
"""
import argparse
import sys
import time


WORKLOAD_META = {
    '1': {
        'name': 'launch_heavy',
        'summary': '2000 次 1024-element 微核发射（验证 nsys 时间线发射空隙与低 SM Activity）',
        'expected': 'LAUNCH 瓶颈：大量 ~1-3 us 微核 + 核间发射空隙；可用算子融合或 CUDA Graph 消除',
    },
    '2': {
        'name': 'memory_bound',
        'summary': '64M BF16 元素连续读写与非合并转置（验证高 SOL-Memory 显存带宽瓶颈）',
        'expected': 'MEM 瓶颈：算术强度 < 2 FLOP/byte，远低于 H100 BF16 脊点 295 FLOP/byte',
    },
    '3': {
        'name': 'compute_latency',
        'summary': '极小向量 (256 元素) 长串行依赖迭代（验证低占用率 + 延迟受限）',
        'expected': 'LATENCY 瓶颈：仅少数 SM 活跃，SOL-Compute 与 SOL-Memory 均低，gpu_util 仍可显高',
    },
    '4': {
        'name': 'good_kernel',
        'summary': '4096x4096 BF16 GEMM（Tensor Core 对照组，算术强度 ~1365 FLOP/byte > 295）',
        'expected': 'TENSOR 瓶颈：高 SOL-Compute 与高 Tensor Pipe Active，接近 BF16 算力屋顶',
    },
}


def _require_cuda():
    try:
        import torch
    except ImportError:
        sys.exit('错误：未安装 PyTorch。请在带 CUDA GPU 的机器安装 torch，或传 --dry-run 预览配置。')
    if not torch.cuda.is_available():
        sys.exit('错误：未检测到可用 CUDA GPU。请在 GPU 节点运行，或传 --dry-run 预览配置。')
    return torch


def run_launch_heavy(torch, iters: int = 1):
    device = torch.device('cuda')
    x = torch.ones(1024, dtype=torch.bfloat16, device=device)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    torch.cuda.nvtx.range_push('workload_1_launch_heavy')
    for _ in range(iters):
        for _ in range(2000):
            x = x.add_(1.0)
    torch.cuda.nvtx.range_pop()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1e3


def run_memory_bound(torch, iters: int = 10):
    device = torch.device('cuda')
    a = torch.randn((8192, 8192), dtype=torch.bfloat16, device=device)
    b = torch.empty_like(a)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    torch.cuda.nvtx.range_push('workload_2_memory_bound')
    for _ in range(iters):
        b.copy_(a.transpose(0, 1))
        b.mul_(1.01)
    torch.cuda.nvtx.range_pop()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1e3


def run_compute_latency(torch, iters: int = 5):
    device = torch.device('cuda')
    x = torch.ones(256, dtype=torch.float32, device=device)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    torch.cuda.nvtx.range_push('workload_3_compute_latency')
    for _ in range(iters):
        for _ in range(500):
            x = torch.sin(x).add_(0.001)
    torch.cuda.nvtx.range_pop()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1e3


def run_good_kernel(torch, iters: int = 10):
    device = torch.device('cuda')
    a = torch.randn((4096, 4096), dtype=torch.bfloat16, device=device)
    b = torch.randn((4096, 4096), dtype=torch.bfloat16, device=device)
    # Warmup
    _ = torch.matmul(a, b)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    torch.cuda.nvtx.range_push('workload_4_good_kernel')
    for _ in range(iters):
        c = torch.matmul(a, b)
    torch.cuda.nvtx.range_pop()
    torch.cuda.synchronize()
    _ = c[0, 0].item()
    return (time.perf_counter() - t0) * 1e3


RUNNERS = {
    '1': run_launch_heavy,
    '2': run_memory_bound,
    '3': run_compute_latency,
    '4': run_good_kernel,
}


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('workload_id', choices=sorted(WORKLOAD_META), help='负载编号：1|2|3|4')
    parser.add_argument('--iters', type=int, default=None, help='重复轮数')
    parser.add_argument('--dry-run', action='store_true', help='仅打印负载说明，不初始化 CUDA')
    args = parser.parse_args()

    meta = WORKLOAD_META[args.workload_id]
    print(f'Workload {args.workload_id}: {meta["name"]}')
    print(f'  内容: {meta["summary"]}')
    print(f'  预期: {meta["expected"]}')

    if args.dry_run:
        print('  [dry-run] 未启动 CUDA；在 GPU 节点去掉 --dry-run 并配合 profile.sh 抓取。')
        return

    torch = _require_cuda()
    runner = RUNNERS[args.workload_id]
    ms = runner(torch) if args.iters is None else runner(torch, iters=args.iters)
    print(f'  实测 GPU: {torch.cuda.get_device_name(0)} | 耗时: {ms:.2f} ms')


if __name__ == '__main__':
    main()
