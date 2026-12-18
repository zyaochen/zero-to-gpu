"""MIG 切分方案计算器：H100 / A100 80GB profile 规格与硬件放置表（CPU）。对应 GPU-12 第 2-3 章。

核心约束（NVIDIA MIG User Guide — Supported MIG Profiles & Placement Rules）：
  - H100 80GB / A100 80GB：硬件切分为 8 个显存 slice（每份 ~10 GB）与 7 个算力 slice（槽位 0..6
    含算力+显存，槽位 7 仅含第 8 个显存 slice）。
  - 合法 profile（A100-80GB / H100-80GB 同名）：
      1g.10gb    (1/7 SM, 1/8 Mem = 10GB, 最多 7 个, 合法起点 {0,1,2,3,4,5,6}, 占 1 槽)
      1g.10gb+me (1/7 SM, 1/8 Mem = 10GB, 最多 1 个, 合法起点 {0,1,2,3,4,5,6}, 占 1 槽)
      1g.20gb    (1/7 SM, 2/8 Mem = 20GB, 最多 4 个, 合法起点 {0,2,4,6},       占 2 槽)
      2g.20gb    (2/7 SM, 2/8 Mem = 20GB, 最多 3 个, 合法起点 {0,2,4},         占 2 槽)
      3g.40gb    (3/7 SM, 4/8 Mem = 40GB, 最多 2 个, 合法起点 {0,4},           占 4 槽)
      4g.40gb    (4/7 SM, 4/8 Mem = 40GB, 最多 1 个, 合法起点 {0},             占 4 槽)
      7g.80gb    (7/7 SM, 8/8 Mem = 80GB, 最多 1 个, 合法起点 {0},             占 8 槽)
  - 放置规则（nvidia-smi mig -lgipp）：每个 profile 只能从固定起始位置开始、占据固定连续槽位数；
    反复零散增删会产生硬件位置碎片（例如槽位 2、5 各放一个 1g.10gb 后，剩余 6 槽也放不下 3g.40gb）。

子命令：
  avail       列出 H100 / A100 80GB 所有支持的 MIG profile、比例与合法起始位置
  check       按给定顺序校验一组需求能否放下，并打印 {start}:span 放置方案
  order       对比原始创建顺序与“大 profile 优先”顺序的放置结果
  ceiling     打印 80GB 卡的 MIG 硬件上限与碎片反例

用法：
  python3 sim_mig_plan.py avail
  python3 sim_mig_plan.py check --demand 3g.40gb 3g.40gb 1g.10gb
  python3 sim_mig_plan.py check --demand 4g.40gb 3g.40gb
  python3 sim_mig_plan.py order --demand 3g.40gb 4g.40gb
  python3 sim_mig_plan.py ceiling
"""
import argparse
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class MIGProfile:
    """MIG GPU Instance profile 规格（对应 nvidia-smi mig -lgip / -lgipp）。"""
    name: str
    compute_slices: int           # 算力 slice 数（分母 7）
    mem_slices: int               # 显存 slice 数（分母 8）
    l2_slices: int                # L2 缓存 slice 数（分母 8）
    memory_gb: int                # 标称显存容量（GB）
    max_instances: int            # 单卡最多可建数量
    valid_starts: Tuple[int, ...] # 合法起始槽位（0..7）
    span: int                     # 占用的连续硬件槽位数

    def __str__(self) -> str:
        starts_str = ','.join(f'{{{s}}}:{self.span}' for s in self.valid_starts)
        return (
            f'{self.name:11} SM={self.compute_slices}/7  Mem={self.mem_slices}/8 ({self.memory_gb:2d}GB)  '
            f'L2={self.l2_slices}/8  max={self.max_instances}  placements={starts_str}'
        )


# H100 80GB / A100 80GB 官方支持 profile 表（NVIDIA MIG User Guide — Supported MIG Profiles）
MIG_PROFILES_80GB: Dict[str, MIGProfile] = {
    '1g.10gb':    MIGProfile('1g.10gb',    1, 1, 1, 10, 7, (0, 1, 2, 3, 4, 5, 6), 1),
    '1g.10gb+me': MIGProfile('1g.10gb+me', 1, 1, 1, 10, 1, (0, 1, 2, 3, 4, 5, 6), 1),
    '1g.20gb':    MIGProfile('1g.20gb',    1, 2, 1, 20, 4, (0, 2, 4, 6),          2),
    '2g.20gb':    MIGProfile('2g.20gb',    2, 2, 2, 20, 3, (0, 2, 4),             2),
    '3g.40gb':    MIGProfile('3g.40gb',    3, 4, 4, 40, 2, (0, 4),                4),
    '4g.40gb':    MIGProfile('4g.40gb',    4, 4, 4, 40, 1, (0,),                  4),
    '7g.80gb':    MIGProfile('7g.80gb',    7, 8, 8, 80, 1, (0,),                  8),
}

# 向后兼容别名
H100_PROFILES = MIG_PROFILES_80GB


def list_profiles() -> None:
    """列出 H100 / A100 80GB 支持的所有 MIG profile。"""
    print('A100-80GB / H100-80GB 支持的 MIG Profile（来源：NVIDIA MIG User Guide）')
    print('-' * 92)
    for name in ('1g.10gb', '1g.10gb+me', '1g.20gb', '2g.20gb', '3g.40gb', '4g.40gb', '7g.80gb'):
        print(MIG_PROFILES_80GB[name])


def can_fit_single(
    profile_name: str,
    used_slots: List[bool],
    used_compute: int = 0,
    existing_counts: Optional[Dict[str, int]] = None,
) -> Tuple[bool, Optional[Tuple[int, int]]]:
    """按官方放置表检查单个 profile 能否放入当前 8 槽位状态中。

    返回：(能否放下, (start_slot, end_slot) 或 None)。
    """
    if profile_name not in MIG_PROFILES_80GB:
        return False, None

    p = MIG_PROFILES_80GB[profile_name]
    if existing_counts is not None and existing_counts.get(profile_name, 0) >= p.max_instances:
        return False, None
    if used_compute + p.compute_slices > 7:
        return False, None

    for start in p.valid_starts:
        end = start + p.span
        if end <= 8 and all(not used_slots[idx] for idx in range(start, end)):
            return True, (start, end)

    return False, None


def try_placement(
    demands: List[str],
    initial_occupied_slots: Optional[List[int]] = None,
) -> Tuple[bool, List[Tuple[str, Tuple[int, int]]], str]:
    """按给定创建顺序尝试在 8 槽位硬件网格上依次放置 MIG profile。

    Args:
        demands: 按顺序请求的 profile 名称列表
        initial_occupied_slots: 可选，模拟碎片场景下预先占用的槽位下标（0..7）

    Returns:
        (是否全部成功, 已放置清单 [(name, (start, end)), ...], 失败原因或空字符串)
    """
    invalid = [d for d in demands if d not in MIG_PROFILES_80GB]
    if invalid:
        raise ValueError(
            f'未知 80GB MIG profile：{invalid}；合法列表：{list(MIG_PROFILES_80GB.keys())}'
        )

    used_slots = [False] * 8
    used_compute = 0
    if initial_occupied_slots:
        for s in initial_occupied_slots:
            if not (0 <= s < 8):
                raise ValueError(f'非法槽位号 {s}，必须在 0..7')
            used_slots[s] = True
            if s < 7:
                used_compute += 1

    counts: Counter = Counter()
    placement: List[Tuple[str, Tuple[int, int]]] = []

    for profile_name in demands:
        p = MIG_PROFILES_80GB[profile_name]
        if counts[profile_name] >= p.max_instances:
            return False, placement, f'{profile_name} 超过单卡上限（最多 {p.max_instances} 个）'
        if used_compute + p.compute_slices > 7:
            return False, placement, f'放置 {profile_name} 时算力 slice 不足（已用 {used_compute}/7，需 +{p.compute_slices}）'

        ok, slot_range = can_fit_single(profile_name, used_slots, used_compute, counts)
        if not ok or slot_range is None:
            free_slots = [idx for idx, used in enumerate(used_slots) if not used]
            return (
                False,
                placement,
                f'{profile_name} 无可用合法起始位置 {p.valid_starts}（span={p.span}，当前空闲槽位 {free_slots}）',
            )

        for idx in range(slot_range[0], slot_range[1]):
            used_slots[idx] = True
        used_compute += p.compute_slices
        counts[profile_name] += 1
        placement.append((profile_name, slot_range))

    return True, placement, ''


def sort_largest_first(demands: List[str]) -> List[str]:
    """推荐排序：按占位大小（span）与算力 slice 降序、合法起点更少者优先（如 4g.40gb 先于 3g.40gb）。"""
    return sorted(
        demands,
        key=lambda x: (
            MIG_PROFILES_80GB[x].span,
            MIG_PROFILES_80GB[x].compute_slices,
            -len(MIG_PROFILES_80GB[x].valid_starts),
        ),
        reverse=True,
    )


def _format_placement(placement: List[Tuple[str, Tuple[int, int]]]) -> str:
    lines = []
    for name, (start, end) in placement:
        p = MIG_PROFILES_80GB[name]
        lines.append(
            f'  {name:11} -> {{{start}}}:{end - start}  slots[{start}..{end - 1}]  '
            f'(SM {p.compute_slices}/7, Mem {p.memory_gb}GB)'
        )
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest='cmd', help='子命令')

    subparsers.add_parser('avail', help='列出 A100-80GB / H100-80GB 所有支持的 profile')

    check_p = subparsers.add_parser('check', help='按顺序校验一组 MIG profile 能否放下')
    check_p.add_argument('--demand', nargs='+', required=True, help='profile 需求列表（空格分隔）')

    order_p = subparsers.add_parser('order', help='对比原始顺序与大 profile 优先顺序')
    order_p.add_argument('--demand', nargs='+', required=True, help='profile 需求列表')

    subparsers.add_parser('ceiling', help='输出 80GB 卡 MIG 上限与硬件碎片演示')

    args = parser.parse_args()
    if not args.cmd:
        parser.print_help()
        return

    if args.cmd == 'avail':
        list_profiles()

    elif args.cmd == 'check':
        ok, placement, reason = try_placement(args.demand)
        print(f'需求顺序：{" + ".join(args.demand)}')
        if ok:
            print('✓ 可以放下')
            print('放置方案（nvidia-smi mig -lgipp 口径）：')
            print(_format_placement(placement))
        else:
            print(f'✗ 无法放下：{reason}')
            if placement:
                print('已放置部分：')
                print(_format_placement(placement))

    elif args.cmd == 'order':
        orig = args.demand
        reordered = sort_largest_first(orig)
        ok1, p1, r1 = try_placement(orig)
        ok2, p2, r2 = try_placement(reordered)

        print(f'1) 原始顺序：{" -> ".join(orig)}')
        if ok1:
            print('   结果：✓ 可以放下')
            print(_format_placement(p1))
        else:
            print(f'   结果：✗ 无法放下（{r1}）')

        print()
        print(f'2) 推荐顺序（大且约束强优先）：{" -> ".join(reordered)}')
        if ok2:
            print('   结果：✓ 可以放下')
            print(_format_placement(p2))
        else:
            print(f'   结果：✗ 仍无法放下（{r2}）')

        print()
        if not ok1 and ok2:
            print('对比结论：创建顺序直接决定成败！先建大/位置受限 profile 可避开硬件位置冲突。')
        elif ok1 and ok2:
            print('对比结论：两种顺序均可放下；生产上仍建议按固定方案整体重建，避免零散增删碎片。')
        else:
            print('对比结论：该需求组合超出 80GB 单卡硬件切片上限，任何顺序均无法放下。')

    elif args.cmd == 'ceiling':
        print('A100-80GB / H100-80GB MIG 硬件上限：')
        print('  显存切片：8 个显存 slice（约 10 GB/slice，合计 80 GB）')
        print('  算力切片：7 个算力 slice（槽位 0..6，槽位 7 仅含显存）')
        print('  最多实例：7 个 1g.10gb（总 7/7 SM，7/8 显存）；或 4 个 1g.20gb；或 2 个 3g.40gb；或 1×4g.40gb + 1×3g.40gb')
        print()
        print('碎片反例（GPU-12 第 3 章）：若槽位 2 与槽位 5 各占一个 1g.10gb，')
        ok_frag, _, reason_frag = try_placement(['3g.40gb'], initial_occupied_slots=[2, 5])
        print(f'  此时尝试再建 1 个 3g.40gb -> {"✓" if ok_frag else "✗"}（{reason_frag}）')


if __name__ == '__main__':
    main()
