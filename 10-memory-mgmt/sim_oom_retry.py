"""OOM 重试链与训练显存预算模拟。对应 GPU-10 第 3、7、8 章。

训练显存账（ZeRO 论文 Rajbhandari et al. 2020 + Korthikanti et al. 2022）：
  1. 模型状态（混合精度 Adam/AdamW，每参数 16 字节 = 16 * P）：
     - bf16/fp16 参数：2 * P 字节
     - bf16/fp16 梯度：2 * P 字节
     - fp32 优化器状态（master weights 4P + momentum 4P + variance 4P，K = 12）：12 * P 字节
     示例：7B 模型状态 = 16 * 7 = 112 GB（单张 80 GB 卡放不下，需 ZeRO/FSDP 切分）。
  2. Transformer 激活（16 位激活，Korthikanti et al. arXiv 2205.05198）：
     - 无重算（none）：每层 s * b * h * (34 + 5 * a * s / h) 字节
     - 选择性重算（selective，重算注意力 5as/h 项）：每层 34 * s * b * h 字节（多 ~2.7% FLOPs，省 ~70% 激活）
     - 全量重算（full，仅保存层边界输入）：每层 2 * s * b * h 字节（多 ~30-40% 计算时间）
     示例：L=32, s=2048, b=1, h=4096, a=32 -> 无重算 30.60 GB，选择性重算 9.13 GB，全量重算 0.54 GB。

OOM 重试链（DeVito 2022 指南）：
  1. 先查分配器目标池里的可复用空闲块。
  2. 若无合适块，向 CUDA 调 cudaMalloc 申请新段（受设备剩余容量限制）。
  3. cudaMalloc 失败时，等待跨流事件并 cudaFree 所有可归还的整段空闲缓存（同步整张卡；
     注意：inactive_split_bytes 因同段仍有活跃块，无法归还 CUDA），再重试一次 cudaMalloc。
  4. 仍失败则抛 OutOfMemoryError。

子命令：
  retry         模拟 OOM 重试路径（区分可复用缓存、未预留空间、同步回收与 inactive_split 碎片）
  membudget     训练显存预算（16P 模型状态 + sbh(34 + 5as/h) 激活，支持 ZeRO 与重算模式）
  budget-sweep  扫描单卡容量能放下的模型配置
  oom-pattern   解析 PyTorch OOM 报错字符串，定位容量不足还是碎片问题

用法：
  python3 sim_oom_retry.py retry --capacity-gb 80 --allocated-gb 60 --total-reserved-gb 78 --inactive-split-gb 4 --request-gb 12
  python3 sim_oom_retry.py membudget --params-billion 7 --layers 32 --seq 2048 --dmodel 4096 --heads 32
  python3 sim_oom_retry.py membudget --params-billion 7 --layers 32 --seq 2048 --dmodel 4096 --recompute selective
  python3 sim_oom_retry.py budget-sweep --gpu h100-sxm
  python3 sim_oom_retry.py oom-pattern
"""
import argparse
import os
import re
import sys
from dataclasses import dataclass
from typing import Optional, Tuple

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))
from specs import get  # noqa: E402


def bytes_fmt(b: float) -> str:
    """按十进制 GB/MB/KB 格式化字节数（与 GPU-10 正文 7B*16 = 112 GB 口径一致）。"""
    for unit, divisor in (('GB', 1e9), ('MB', 1e6), ('KB', 1e3)):
        if abs(b) >= divisor:
            return f'{b / divisor:.2f} {unit}'
    return f'{b:.0f} B'


@dataclass
class MemBudgetBreakdown:
    """训练显存预算分项（单位：字节）。"""
    params: int
    activations: int
    gradients: int
    optimizer_state: int
    kv_cache: int = 0

    @property
    def model_states(self) -> int:
        return self.params + self.gradients + self.optimizer_state

    @property
    def total(self) -> int:
        return self.model_states + self.activations + self.kv_cache


def estimate_model_params(params_billion: float, dtype_bytes: int = 2) -> int:
    """纯权重显存（字节）：P * dtype_bytes。"""
    return int(round(params_billion * 1e9 * dtype_bytes))


def estimate_model_states(
    params_billion: float,
    dtype: str = 'bf16',
    optimizer: str = 'adamw',
    dp: int = 1,
    zero_stage: int = 0,
) -> Tuple[int, int, int]:
    """按 ZeRO 论文口径计算每卡 (params, gradients, optimizer_state) 字节数。

    混合精度（bf16/fp16）+ Adam/AdamW：
      - 参数：2 * P
      - 梯度：2 * P
      - 优化器状态：12 * P（fp32 master copy 4P + momentum 4P + variance 4P）
      - 合计：16 * P（7B -> 112 GB；7.5B -> 120 GB）
    ZeRO 切分（数据并行度 dp）：
      - Stage 0：不切分
      - Stage 1 (Pos)：切分优化器状态（/ dp）
      - Stage 2 (Pos+g)：再切分梯度（/ dp）
      - Stage 3 (Pos+g+p)：再切分参数（/ dp）
    """
    if dp < 1:
        raise ValueError('dp 必须 >= 1')
    if zero_stage not in (0, 1, 2, 3):
        raise ValueError('zero_stage 必须为 0、1、2 或 3')

    p = params_billion * 1e9
    opt = optimizer.lower()
    dt = dtype.lower()

    if dt in ('bf16', 'fp16'):
        param_bytes = 2 * p
        grad_bytes = 2 * p
        if opt in ('adam', 'adamw'):
            # fp32 参数副本 (4P) + fp32 一阶矩 (4P) + fp32 二阶矩 (4P) = 12P
            opt_bytes = 12 * p
        elif opt == 'sgd':
            # fp32 参数副本 (4P)
            opt_bytes = 4 * p
        else:
            raise ValueError(f'未知优化器：{optimizer}')
    elif dt == 'fp32':
        param_bytes = 4 * p
        grad_bytes = 4 * p
        if opt in ('adam', 'adamw'):
            # fp32 一阶矩 (4P) + fp32 二阶矩 (4P) = 8P（无需单独 master copy）
            opt_bytes = 8 * p
        elif opt == 'sgd':
            opt_bytes = 0
        else:
            raise ValueError(f'未知优化器：{optimizer}')
    else:
        raise ValueError(f'未知精度：{dtype}')

    if zero_stage >= 1:
        opt_bytes /= dp
    if zero_stage >= 2:
        grad_bytes /= dp
    if zero_stage >= 3:
        param_bytes /= dp

    return int(round(param_bytes)), int(round(grad_bytes)), int(round(opt_bytes))


def estimate_activation_per_layer(
    seq_len: int,
    hidden_size: int,
    num_heads: Optional[int] = None,
    batch_size: int = 1,
    recompute: str = 'none',
    tp: int = 1,
) -> int:
    """按 Korthikanti et al. (arXiv 2205.05198) 估算每层 Transformer 激活显存（字节，16 位激活）。

    - recompute='none':      s * b * h * (34 + 5 * a * s / h) / tp
    - recompute='selective': 34 * s * b * h / tp  （重算注意力 5as/h 项）
    - recompute='full':      2 * s * b * h        （只保存层边界输入，2 字节/元素）
    """
    if tp < 1:
        raise ValueError('tp 必须 >= 1')
    heads = num_heads if num_heads is not None else max(1, hidden_size // 128)
    s, b, h, a = seq_len, batch_size, hidden_size, heads

    mode = recompute.lower()
    if mode == 'none':
        per_layer = s * b * h * (34.0 + 5.0 * a * s / h) / tp
    elif mode == 'selective':
        per_layer = (34.0 * s * b * h) / tp
    elif mode == 'full':
        per_layer = 2.0 * s * b * h
    else:
        raise ValueError(f'未知重算模式：{recompute}，可选 none / selective / full')
    return int(round(per_layer))


def estimate_activation_total(
    layers: int,
    seq_len: int,
    hidden_size: int,
    num_heads: Optional[int] = None,
    batch_size: int = 1,
    recompute: Optional[str] = None,
    checkpointing: bool = False,
    tp: int = 1,
) -> int:
    """估算 L 层 Transformer 的总激活显存（字节）。"""
    if recompute is None:
        recompute = 'selective' if checkpointing else 'none'
    per_layer = estimate_activation_per_layer(
        seq_len=seq_len,
        hidden_size=hidden_size,
        num_heads=num_heads,
        batch_size=batch_size,
        recompute=recompute,
        tp=tp,
    )
    return layers * per_layer


def estimate_oom_retry_sequence(
    total_reserved_gb: float,
    request_gb: float,
    capacity_gb: Optional[float] = None,
    allocated_gb: Optional[float] = None,
    inactive_split_gb: float = 0.0,
    max_free_block_gb: Optional[float] = None,
) -> Tuple[int, str]:
    """模拟 PyTorch 缓存分配器的真实 OOM 重试路径。

    参数：
      total_reserved_gb: 当前分配器 reserved 显存（GB）
      request_gb: 本次请求大小（GB）
      capacity_gb: GPU 总可用容量（GB；默认取 max(80.0, total_reserved_gb)）
      allocated_gb: 当前活跃张量占用的显存（GB；默认取 total_reserved_gb * 0.7）
      inactive_split_gb: 因同段内仍有活跃块而无法在重试时归还 CUDA 的空闲碎片（GB）
      max_free_block_gb: 现有缓存中最大的单个连续空闲块（GB；默认取 releasable_cache）

    返回：
      (重试次数: 0=直接成功, 1=同步释放缓存后重试成功, -1=OOM 失败, 过程说明)
    """
    cap = capacity_gb if capacity_gb is not None else max(80.0, total_reserved_gb)
    alloc = allocated_gb if allocated_gb is not None else min(total_reserved_gb, total_reserved_gb * 0.7)
    if alloc > total_reserved_gb:
        raise ValueError('allocated_gb 不能大于 total_reserved_gb')
    if total_reserved_gb > cap:
        raise ValueError('total_reserved_gb 不能大于 capacity_gb')

    cached_free = max(0.0, total_reserved_gb - alloc)
    inactive_split = min(inactive_split_gb, cached_free)
    releasable_cache = max(0.0, cached_free - inactive_split)
    unreserved = max(0.0, cap - total_reserved_gb)
    largest_free = max_free_block_gb if max_free_block_gb is not None else releasable_cache

    steps = [
        f'当前状态：容量 {cap:.2f} GB，reserved {total_reserved_gb:.2f} GB，'
        f'allocated {alloc:.2f} GB，空闲缓存 {cached_free:.2f} GB'
        f'（其中 inactive_split {inactive_split:.2f} GB 不可归还，可归还 {releasable_cache:.2f} GB），'
        f'未预留 {unreserved:.2f} GB',
        f'请求：{request_gb:.2f} GB',
    ]

    # 第 1 步：尝试直接复用缓存中的连续空闲块
    if largest_free >= request_gb:
        steps.append(f'第 1 步（缓存命中）：最大连续空闲块 {largest_free:.2f} GB >= {request_gb:.2f} GB，直接复用（0 次重试，无同步）')
        return 0, '\n'.join(steps)

    # 第 2 步：缓存找不到合适块，向 CUDA 申请新段
    if unreserved >= request_gb:
        steps.append(f'第 1 步（缓存未命中）：最大连续空闲块 {largest_free:.2f} GB < {request_gb:.2f} GB')
        steps.append(f'第 2 步（cudaMalloc 新段）：未预留显存 {unreserved:.2f} GB >= {request_gb:.2f} GB，申请新段成功（0 次重试）')
        return 0, '\n'.join(steps)

    steps.append(
        f'第 1-2 步失败：缓存最大块 {largest_free:.2f} GB 且未预留 {unreserved:.2f} GB 均不足 {request_gb:.2f} GB，触发 cudaMalloc 重试'
    )

    # 第 3 步：OOM 重试 —— 等待跨流事件，cudaFree 所有可归还的整段空闲缓存（同步整卡）
    after_free_available = unreserved + releasable_cache
    steps.append(
        f'重试 1（同步整卡 + cudaFree 可归还缓存）：回收 {releasable_cache:.2f} GB'
        f'（inactive_split {inactive_split:.2f} GB 被活跃块钉住无法归还），'
        f'设备可用增至 {after_free_available:.2f} GB'
    )
    if after_free_available >= request_gb:
        steps.append('重试成功（cudaMalloc retries +1，本次产生整卡同步等待 W_mem）')
        return 1, '\n'.join(steps)

    deficit = request_gb - after_free_available
    if (cap - alloc) >= request_gb:
        cause = '总空闲显存原本足够，但 inactive_split 碎片钉住了大段导致连续分配失败'
    else:
        cause = '活跃张量占用已逼近设备容量，属于真实容量不足'
    steps.append(f'OOM 失败（OutOfMemoryError）：仍差 {deficit:.2f} GB；根因判断：{cause}')
    return -1, '\n'.join(steps)


def cmd_retry(args):
    """模拟 OOM 重试链。"""
    retry_count, narrative = estimate_oom_retry_sequence(
        total_reserved_gb=args.total_reserved_gb,
        request_gb=args.request_gb,
        capacity_gb=args.capacity_gb,
        allocated_gb=args.allocated_gb,
        inactive_split_gb=args.inactive_split_gb,
        max_free_block_gb=args.max_free_block_gb,
    )
    print(narrative)
    print()
    if retry_count == 0:
        print('结论：0 次重试即满足请求（稳态，无 cudaFree 同步）')
    elif retry_count > 0:
        print(f'结论：经历 {retry_count} 次同步回收重试后成功（注意监控 cudaMalloc retries）')
    else:
        print('结论：触发 OutOfMemoryError，无法满足请求')


def cmd_membudget(args):
    """训练显存预算计算器。"""
    params, gradients, optimizer_state = estimate_model_states(
        params_billion=args.params_billion,
        dtype=args.dtype,
        optimizer=args.optimizer,
        dp=args.dp,
        zero_stage=args.zero_stage,
    )
    recompute = args.recompute
    if recompute is None:
        recompute = 'selective' if args.checkpointing else 'none'

    heads = args.heads if args.heads is not None else max(1, args.dmodel // 128)
    activations = estimate_activation_total(
        layers=args.layers,
        seq_len=args.seq,
        hidden_size=args.dmodel,
        num_heads=heads,
        batch_size=args.batch_size,
        recompute=recompute,
        tp=args.tp,
    )

    budget = MemBudgetBreakdown(
        params=params,
        activations=activations,
        gradients=gradients,
        optimizer_state=optimizer_state,
    )

    gpu = get(args.gpu)
    print(f'训练显存预算（{args.dtype} + {args.optimizer}，DP={args.dp}，ZeRO-{args.zero_stage}，TP={args.tp}，重算={recompute}）')
    print(f"{'分项':20} {'每卡显存':>15} {'占比':>8}")
    print('-' * 48)
    print(f"{'参数':20} {bytes_fmt(budget.params):>15} {100*budget.params/budget.total:>7.1f}%")
    print(f"{'梯度':20} {bytes_fmt(budget.gradients):>15} {100*budget.gradients/budget.total:>7.1f}%")
    print(f"{'优化器状态':20} {bytes_fmt(budget.optimizer_state):>15} {100*budget.optimizer_state/budget.total:>7.1f}%")
    print(f"{'  └─ 模型状态小计':20} {bytes_fmt(budget.model_states):>15} {100*budget.model_states/budget.total:>7.1f}%")
    print(f"{'激活（16-bit）':20} {bytes_fmt(budget.activations):>15} {100*budget.activations/budget.total:>7.1f}%")
    print('-' * 48)
    print(f"{'每卡总计':20} {bytes_fmt(budget.total):>15} {'100.0%':>8}")
    print()
    print(
        f'模型规格：{args.params_billion}B 参数，{args.layers} 层，'
        f's={args.seq}，b={args.batch_size}，h={args.dmodel}，a={heads}'
    )
    fits = '可放下' if budget.total <= gpu.hbm_gb * 1e9 else '超出单卡容量（需 ZeRO/FSDP、张量并行或激活重算）'
    print(f'对照 {gpu.name}（{gpu.hbm_gb:g} GB HBM）：{fits}')


def cmd_budget_sweep(args):
    """扫描单卡显存能放下的模型规模（含真实 16P 模型状态与选择性/全量重算）。"""
    gpu = get(args.gpu)
    target_gb = gpu.hbm_gb * 0.85

    print(f'{gpu.name} 显存 {gpu.hbm_gb:g} GB，预留 15% 给上下文/工作区，可用上限 {target_gb:.1f} GB')
    print(f'口径：混合精度 AdamW（16P）+ 全量激活重算（2sbhL），微批 b=1')
    print()
    print(f"{'模型':>6} {'层':>4} {'h':>6} {'s':>6} {'模型状态':>10} {'激活(full)':>11} {'总计':>10} {'单卡':>4}")
    print('-' * 66)

    configs = [
        (1.0, 24, 2048, 2048),
        (1.5, 48, 1600, 1024),
        (3.0, 28, 3072, 2048),
        (4.0, 32, 3072, 4096),
        (7.0, 32, 4096, 2048),
        (13.0, 40, 5120, 2048),
    ]
    for params_b, layers, h, seq in configs:
        p, g, o = estimate_model_states(params_b, 'bf16', 'adamw')
        ms = p + g + o
        act = estimate_activation_total(layers, seq, h, batch_size=1, recompute='full')
        total = ms + act
        fits = '✓' if total <= target_gb * 1e9 else '✗'
        print(
            f'{params_b:>5.1f}B {layers:>4} {h:>6} {seq:>6} '
            f'{ms/1e9:>9.1f}G {act/1e9:>10.2f}G {total/1e9:>9.2f}G {fits:>4}'
        )


def parse_oom_message(msg: str) -> dict:
    """解析 PyTorch OutOfMemoryError 报错中的关键显存字段。"""
    patterns = {
        'requested_gib': r'Tried to allocate ([\d.]+)\s*(GiB|MiB)',
        'total_capacity_gib': r'([\d.]+)\s*GiB total capacity',
        'allocated_gib': r'([\d.]+)\s*GiB already allocated',
        'free_gib': r'([\d.]+)\s*GiB free',
        'reserved_unallocated_gib': r'([\d.]+)\s*GiB reserved (?:in total by PyTorch|but unallocated)',
    }
    extracted = {}
    for key, pat in patterns.items():
        m = re.search(pat, msg)
        if m:
            val = float(m.group(1))
            if key == 'requested_gib' and m.group(2) == 'MiB':
                val /= 1024.0
            extracted[key] = val
    return extracted


def cmd_oom_pattern(args):
    """解析 OOM 报错字符串并判断容量不足还是碎片问题。"""
    msg = args.error_msg if args.error_msg else (
        'RuntimeError: CUDA out of memory. Tried to allocate 5.00 GiB '
        '(GPU 0; 79.99 GiB total capacity; 60.50 GiB already allocated; '
        '2.10 GiB free; 11.20 GiB reserved but unallocated; '
        '0 GiB unaccounted for)'
    )

    print('OOM 报错解析：')
    print(f'  {msg}')
    print()

    ext = parse_oom_message(msg)
    if 'total_capacity_gib' not in ext or 'allocated_gib' not in ext:
        print('未能从报错中提取 total capacity / already allocated 字段，请核对输入格式。')
        return

    cap = ext['total_capacity_gib']
    alloc = ext['allocated_gib']
    req = ext.get('requested_gib', 0.0)
    unalloc_res = ext.get('reserved_unallocated_gib', 0.0)
    free = ext.get('free_gib', max(0.0, cap - alloc - unalloc_res))

    print(f"{'请求大小':18} {req:>8.2f} GiB")
    print(f"{'总容量':18} {cap:>8.2f} GiB")
    print(f"{'已分配 (allocated)':18} {alloc:>8.2f} GiB ({100*alloc/cap:5.1f}%)")
    print(f"{'预留未用缓存':18} {unalloc_res:>8.2f} GiB ({100*unalloc_res/cap:5.1f}%)")
    print(f"{'设备空闲 (free)':18} {free:>8.2f} GiB ({100*free/cap:5.1f}%)")
    frag_ratio = 100.0 * unalloc_res / (alloc + unalloc_res) if (alloc + unalloc_res) > 0 else 0.0
    print(f"{'缓存空闲占比':18} {frag_ratio:>7.1f}%")
    print()
    if unalloc_res >= req and req > 0:
        print('判断：预留未用缓存大于请求大小，属于典型碎片/inactive_split 问题（优先查 snapshot 与 expandable_segments / max_split_size_mb）')
    elif alloc + req > cap:
        print('判断：allocated + 请求已超过设备总容量，属于真实容量不足（优先减模型状态或启用激活重算）')
    else:
        print('判断：介于边界，建议同时查看 memory_stats() 的 inactive_split_bytes 与 cudaMalloc retries')


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest='cmd', required=True)

    sp_retry = subparsers.add_parser('retry', help='OOM 重试流程模拟')
    sp_retry.add_argument('--total-reserved-gb', type=float, default=76.0, help='分配器当前 reserved 显存（GB）')
    sp_retry.add_argument('--request-gb', type=float, default=10.0, help='本次请求大小（GB）')
    sp_retry.add_argument('--capacity-gb', type=float, default=None, help='设备可用容量（GB，默认 max(80, reserved)）')
    sp_retry.add_argument('--allocated-gb', type=float, default=None, help='当前活跃张量 allocated（GB）')
    sp_retry.add_argument('--inactive-split-gb', type=float, default=0.0, help='被活跃块钉住无法归还的碎片（GB）')
    sp_retry.add_argument('--max-free-block-gb', type=float, default=None, help='缓存中最大单个连续空闲块（GB）')

    sp_budget = subparsers.add_parser('membudget', help='训练显存预算（16P + sbh(34+5as/h)）')
    sp_budget.add_argument('--params-billion', type=float, default=7.0, help='参数量（十亿 B）')
    sp_budget.add_argument('--layers', type=int, default=32, help='Transformer 层数 L')
    sp_budget.add_argument('--seq', type=int, default=2048, help='序列长度 s')
    sp_budget.add_argument('--dmodel', type=int, default=4096, help='隐藏维 h')
    sp_budget.add_argument('--heads', type=int, default=None, help='注意力头数 a（默认 h // 128）')
    sp_budget.add_argument('--batch-size', type=int, default=1, help='微批大小 b（默认 1）')
    sp_budget.add_argument('--dtype', default='bf16', choices=['bf16', 'fp16', 'fp32'], help='训练精度')
    sp_budget.add_argument('--optimizer', default='adamw', choices=['adamw', 'adam', 'sgd'], help='优化器')
    sp_budget.add_argument('--dp', type=int, default=1, help='数据并行度（用于 ZeRO 切分）')
    sp_budget.add_argument('--zero-stage', type=int, default=0, choices=[0, 1, 2, 3], help='ZeRO 切分阶段')
    sp_budget.add_argument('--tp', type=int, default=1, help='张量+序列并行度 t')
    sp_budget.add_argument('--recompute', default=None, choices=['none', 'selective', 'full'], help='激活重算策略')
    sp_budget.add_argument('--checkpointing', action='store_true', help='简写：启用选择性重算（等价 --recompute selective）')
    sp_budget.add_argument('--gpu', default='h100-sxm', help='对照 GPU 型号')

    sp_sweep = subparsers.add_parser('budget-sweep', help='单卡模型规模扫描')
    sp_sweep.add_argument('--gpu', default='h100-sxm', help='GPU 型号')

    sp_oom = subparsers.add_parser('oom-pattern', help='解析 PyTorch OOM 报错')
    sp_oom.add_argument('--error-msg', help='报错字符串（可选，默认示例）')

    args = parser.parse_args()

    if args.cmd == 'retry':
        cmd_retry(args)
    elif args.cmd == 'membudget':
        cmd_membudget(args)
    elif args.cmd == 'budget-sweep':
        cmd_budget_sweep(args)
    elif args.cmd == 'oom-pattern':
        cmd_oom_pattern(args)


if __name__ == '__main__':
    main()
