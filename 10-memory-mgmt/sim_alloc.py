"""PyTorch CUDA 缓存分配器模拟：块、池、切分、合并与碎片（CPU 模拟）。对应 GPU-10 第 2 至 4 章。

核心机制（PyTorch CUDACachingAllocator / DeVito 2022 指南）：
  1. 所有请求向上取整到 512 字节的倍数（BLOCK_LO 对齐）。
  2. 请求按严格小于 1 MiB 分入两个池：< 1 MiB 进 small 池，>= 1 MiB 进 large 池。
  3. 找块采用最佳适配（best-fit）：在目标池中找 >= 对齐大小的最小空闲块；找不到则向 CUDA 申请新段。
  4. 新段大小规则：
     - < 1 MiB（small 池）：一次申请 2 MiB（SMALL_BUFFER_SIZE）
     - 1 MiB 到 10 MiB（large 池）：一次申请 20 MiB（LARGE_BUFFER_SIZE）
     - > 10 MiB（large 池）：向上取整到 2 MiB 的倍数
  5. 复用时若块比请求大，从末尾切出剩余部分放回空闲池。
  6. 释放时与同一段内相邻空闲块合并，缩小碎片。

子命令：
  allocate   模拟单条分配请求，显示取整、选池、段大小与利用率
  sequence   模拟一系列请求，跟踪两池与碎片演变
  fragstress 重复分配/随机释放不对称大小，观察碎片率
  poolstats  统计两池段数与有效利用率

用法：
  python3 sim_alloc.py allocate --request-bytes 1
  python3 sim_alloc.py allocate --request-bytes 1048576
  python3 sim_alloc.py sequence --pattern "512K,1M,2M,1M"
  python3 sim_alloc.py fragstress --iterations 100 --seed 42
  python3 sim_alloc.py poolstats
"""
import argparse
import os
import random
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))
from specs import get  # noqa: E402

# ===== PyTorch CUDACachingAllocator 常量 =====
# 来源：pytorch/c10/cuda/CUDACachingAllocator.cpp & DeVito (2022)
BLOCK_LO = 512                          # 请求向上取整到 512 字节倍数
SMALL_POOL_THRESHOLD = 1 * 1024 * 1024  # 严格 < 1 MiB 进 small 池；>= 1 MiB 进 large 池
SMALL_BUFFER_SIZE = 2 * 1024 * 1024     # small 池一次申请 2 MiB 段
LARGE_BUFFER_THRESHOLD = 10 * 1024 * 1024  # 1 MiB..10 MiB 申请 20 MiB 段
LARGE_BUFFER_SIZE = 20 * 1024 * 1024    # large 池常规段大小 20 MiB
ROUND_LARGE_UNIT = 2 * 1024 * 1024      # > 10 MiB 向上取整到 2 MiB 倍数


def round_up(size: int, alignment: int) -> int:
    """向上取整到 alignment 的倍数（size=0 返回 0）。"""
    if size <= 0:
        return 0
    return ((size + alignment - 1) // alignment) * alignment


def choose_pool_for_size(aligned_size: int) -> str:
    """按 PyTorch 规则选池：严格小于 1 MiB 进 small 池，>= 1 MiB 进 large 池。"""
    return 'small' if aligned_size < SMALL_POOL_THRESHOLD else 'large'


def segment_size_for(aligned_size: int) -> int:
    """按 PyTorch 规则计算向 CUDA 申请的新段大小。"""
    if aligned_size < SMALL_POOL_THRESHOLD:
        return SMALL_BUFFER_SIZE
    if aligned_size <= LARGE_BUFFER_THRESHOLD:
        return LARGE_BUFFER_SIZE
    return round_up(aligned_size, ROUND_LARGE_UNIT)


@dataclass
class Block:
    """显存块。"""
    size: int
    allocated: bool
    alloc_id: int = 0
    segment_id: int = 0


@dataclass
class Segment:
    """显存段，对应一次 cudaMalloc。"""
    segment_id: int
    size: int
    pool: str  # 'small' 或 'large'
    blocks: List[Block] = field(default_factory=list)

    def fragmentation(self) -> float:
        """段内空闲比例：空闲字节 / 段大小。"""
        free_bytes = sum(b.size for b in self.blocks if not b.allocated)
        return free_bytes / self.size if self.size > 0 else 0.0

    def inactive_split_bytes(self) -> int:
        """因同段内仍有活跃块而无法在 OOM 重试时归还 CUDA 的空闲字节数。"""
        has_active = any(b.allocated for b in self.blocks)
        if not has_active:
            return 0
        return sum(b.size for b in self.blocks if not b.allocated)


class CachingAllocator:
    """PyTorch 风格的 CUDA 缓存分配器（CPU 模拟）。"""

    def __init__(self, gpu_name: str = 'h100-sxm'):
        self.gpu = get(gpu_name)
        self.segments: Dict[int, Segment] = {}
        self.next_alloc_id = 1
        self.next_segment_id = 1
        self.total_allocated = 0
        self.total_reserved = 0
        self.num_alloc_retries = 0

    def choose_pool(self, aligned_size: int) -> str:
        """严格 < 1 MiB 进 small 池，>= 1 MiB 进 large 池。"""
        return choose_pool_for_size(aligned_size)

    def allocate(self, requested_size: int, alloc_id_hint=None) -> Tuple[int, str, str]:
        """分配显存。返回：(分配 ID, 池名, 段名)。"""
        if requested_size <= 0:
            raise ValueError('请求字节数必须大于 0')

        # 第 1 步：向上取整到 512 字节倍数
        aligned_size = round_up(requested_size, BLOCK_LO)
        pool = self.choose_pool(aligned_size)

        # 第 2 步：在目标池中做最佳适配查找
        best_block = None
        best_block_size = float('inf')
        for seg_id, seg in self.segments.items():
            if seg.pool != pool:
                continue
            for i, block in enumerate(seg.blocks):
                if not block.allocated and block.size >= aligned_size:
                    if block.size < best_block_size:
                        best_block = (seg_id, i)
                        best_block_size = block.size

        if best_block is not None:
            seg_id, block_idx = best_block
            segment = self.segments[seg_id]
            block = segment.blocks[block_idx]
            # 第 3 步：切分多余部分
            if block.size > aligned_size:
                remainder = Block(
                    size=block.size - aligned_size,
                    allocated=False,
                    segment_id=seg_id,
                )
                block.size = aligned_size
                segment.blocks.insert(block_idx + 1, remainder)
            block.allocated = True
            block.alloc_id = self.next_alloc_id
            self.total_allocated += aligned_size
            result_id = self.next_alloc_id
            self.next_alloc_id += 1
            return result_id, pool, f'seg{seg_id}'

        # 第 4 步：找不到合适空闲块，向 CUDA 申请新段
        buffer_size = segment_size_for(aligned_size)
        seg_id = self.next_segment_id
        self.segments[seg_id] = Segment(
            segment_id=seg_id,
            size=buffer_size,
            pool=pool,
            blocks=[Block(size=buffer_size, allocated=False, segment_id=seg_id)],
        )
        self.total_reserved += buffer_size
        self.next_segment_id += 1

        return self.allocate(requested_size, alloc_id_hint)

    def free(self, alloc_id: int) -> None:
        """释放块并合并同段相邻空闲块。"""
        freed = False
        for seg in self.segments.values():
            for block in seg.blocks:
                if block.allocated and block.alloc_id == alloc_id:
                    self.total_allocated -= block.size
                    block.allocated = False
                    block.alloc_id = 0
                    freed = True
                    break
            if freed:
                break

        if freed:
            self.coalesce_segment()

    def coalesce_segment(self) -> None:
        """合并同一段内相邻的空闲块。"""
        for seg in self.segments.values():
            blocks = seg.blocks
            i = 0
            while i < len(blocks) - 1:
                if not blocks[i].allocated and not blocks[i + 1].allocated:
                    blocks[i].size += blocks[i + 1].size
                    blocks.pop(i + 1)
                else:
                    i += 1

    def get_stats(self) -> Dict[str, object]:
        """返回分配器统计信息（含 inactive_split_bytes）。"""
        fragmentation: Dict[str, float] = {}
        total_free = 0
        inactive_split = 0
        for pool in ('small', 'large'):
            pool_segments = [s for s in self.segments.values() if s.pool == pool]
            pool_frag = (
                sum(s.fragmentation() for s in pool_segments) / len(pool_segments)
                if pool_segments else 0.0
            )
            fragmentation[pool] = pool_frag
            for seg in pool_segments:
                total_free += sum(b.size for b in seg.blocks if not b.allocated)
                inactive_split += seg.inactive_split_bytes()

        return {
            'allocated': self.total_allocated,
            'reserved': self.total_reserved,
            'free': total_free,
            'inactive_split_bytes': inactive_split,
            'num_segments': len(self.segments),
            'small_pool_segments': len([s for s in self.segments.values() if s.pool == 'small']),
            'large_pool_segments': len([s for s in self.segments.values() if s.pool == 'large']),
            'fragmentation': fragmentation,
        }


def parse_size_token(token: str) -> int:
    s = token.strip().upper()
    mult = 1
    if s.endswith('K'):
        mult = 1024
        s = s[:-1]
    elif s.endswith('M'):
        mult = 1024 * 1024
        s = s[:-1]
    elif s.endswith('G'):
        mult = 1024 * 1024 * 1024
        s = s[:-1]
    return int(s) * mult


def cmd_allocate(args):
    """模拟单条分配请求。"""
    alloc = CachingAllocator(args.gpu)
    req = args.request_bytes

    aligned = round_up(req, BLOCK_LO)
    pool = alloc.choose_pool(aligned)
    buffer_size = segment_size_for(aligned)

    print(f"{'请求':12} {req:>15,} 字节")
    print(f"{'对齐后':12} {aligned:>15,} 字节（对齐到 {BLOCK_LO} B）")
    print(f"{'选择池':12} {pool} 池（< {SMALL_POOL_THRESHOLD:,} B 进 small，>= 1 MiB 进 large）")
    print(f"{'段大小':12} {buffer_size:>15,} 字节")

    alloc_id, _, seg_loc = alloc.allocate(req)
    stats = alloc.get_stats()

    print(f"{'分配ID':12} {alloc_id}")
    print(f"{'位置':12} {seg_loc}")
    print()
    print(f"{'已分配':12} {stats['allocated']:>15,} 字节")
    print(f"{'已保留':12} {stats['reserved']:>15,} 字节")
    print(f"{'段内空闲':12} {stats['reserved'] - stats['allocated']:>15,} 字节")
    print(f"{'利用率':12} {100 * stats['allocated'] / stats['reserved']:>14.2f}%")


def cmd_sequence(args):
    """模拟一系列分配与释放请求。"""
    sizes = [parse_size_token(s) for s in args.pattern.split(',') if s.strip()]
    alloc = CachingAllocator(args.gpu)
    alloc_ids = []

    print(f"{'步':>3} {'操作':6} {'请求':>12} {'对齐':>12} {'池':6} {'已分配':>12} {'已保留':>12} {'利用率':>8}")
    print('-' * 82)

    for i, size in enumerate(sizes):
        alloc_id, pool, _ = alloc.allocate(size)
        alloc_ids.append(alloc_id)
        stats = alloc.get_stats()
        util = 100 * stats['allocated'] / stats['reserved'] if stats['reserved'] > 0 else 0
        aligned = round_up(size, BLOCK_LO)
        print(f"{i:3d} {'分配':6} {size:>12,} {aligned:>12,} {pool:6} {stats['allocated']:>12,} {stats['reserved']:>12,} {util:7.1f}%")

    print()
    print('按顺序释放：')
    for i, alloc_id in enumerate(alloc_ids):
        alloc.free(alloc_id)
        stats = alloc.get_stats()
        util = 100 * stats['allocated'] / stats['reserved'] if stats['reserved'] > 0 else 0
        print(f"{i:3d} {'释放':6} {'':>12} {'':>12} {'':6} {stats['allocated']:>12,} {stats['reserved']:>12,} {util:7.1f}%")


def cmd_fragstress(args):
    """重复分配与随机释放不对称大小，观察段内空闲与 inactive_split。"""
    rng = random.Random(args.seed)
    alloc = CachingAllocator(args.gpu)

    sizes = [256 * 1024, 512 * 1024, 1024 * 1024, 2 * 1024 * 1024, 3 * 1024 * 1024]
    alloc_ids = []

    print(f"{'迭代':>4} {'已分配':>14} {'已保留':>14} {'inactive_split':>16} {'空闲(small)':>12} {'空闲(large)':>12}")
    print('-' * 82)

    for iteration in range(args.iterations):
        size = rng.choice(sizes)
        alloc_id, _, _ = alloc.allocate(size)
        alloc_ids.append(alloc_id)

        if len(alloc_ids) > 2 and rng.random() < 0.5:
            idx = rng.randint(0, len(alloc_ids) - 2)
            alloc.free(alloc_ids[idx])
            alloc_ids.pop(idx)

        stats = alloc.get_stats()
        if iteration % 10 == 0 or iteration == args.iterations - 1:
            frag_small = stats['fragmentation']['small']
            frag_large = stats['fragmentation']['large']
            print(
                f"{iteration:4d} {stats['allocated']:>14,} {stats['reserved']:>14,} "
                f"{stats['inactive_split_bytes']:>16,} {frag_small:>11.1%} {frag_large:>11.1%}"
            )

    print()
    final_stats = alloc.get_stats()
    print(f"最终已分配：{final_stats['allocated']:,} 字节")
    print(f"最终已保留：{final_stats['reserved']:,} 字节")
    print(f"inactive_split_bytes（被活跃块钉住的空闲碎片）：{final_stats['inactive_split_bytes']:,} 字节")


def cmd_poolstats(args):
    """统计两池段数与有效利用率。"""
    if args.pattern_file:
        with open(args.pattern_file, 'r', encoding='utf-8') as f:
            requests = [parse_size_token(line) for line in f if line.strip() and not line.startswith('#')]
    else:
        requests = [100 * 1024 for _ in range(10)] + [10 * 1024 * 1024 for _ in range(5)]

    alloc = CachingAllocator(args.gpu)
    for req in requests:
        alloc.allocate(req)

    stats = alloc.get_stats()
    print(f"{'池':8} {'段数':>6} {'总大小':>15} {'已分配':>15} {'空闲':>15} {'空闲比':>8}")
    print('-' * 76)

    for pool in ('small', 'large'):
        segs = [s for s in alloc.segments.values() if s.pool == pool]
        if segs:
            seg_size = sum(s.size for s in segs)
            seg_alloc = sum(sum(b.size for b in s.blocks if b.allocated) for s in segs)
            seg_free = seg_size - seg_alloc
            frag = stats['fragmentation'][pool]
            print(f"{pool:8} {len(segs):>6} {seg_size:>15,} {seg_alloc:>15,} {seg_free:>15,} {frag:>7.1%}")

    print()
    print(f"总计已分配：{stats['allocated']:,} 字节")
    print(f"总计已保留：{stats['reserved']:,} 字节")
    print(f"利用率：{100 * stats['allocated'] / stats['reserved']:.1f}%")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--gpu', default='h100-sxm', help='GPU 型号（默认 h100-sxm）')
    subparsers = parser.add_subparsers(dest='cmd', required=True)

    sp_alloc = subparsers.add_parser('allocate', help='单条分配请求')
    sp_alloc.add_argument('--request-bytes', type=int, default=1048576, help='请求大小（字节）')

    sp_seq = subparsers.add_parser('sequence', help='一系列请求')
    sp_seq.add_argument('--pattern', default='512K,1M,2M,1M', help='大小模式，逗号分隔（支持 K/M/G 后缀）')

    sp_frag = subparsers.add_parser('fragstress', help='碎片压力测试')
    sp_frag.add_argument('--iterations', type=int, default=100, help='迭代次数')
    sp_frag.add_argument('--seed', type=int, default=42, help='随机种子')

    sp_pool = subparsers.add_parser('poolstats', help='两池统计')
    sp_pool.add_argument('--pattern-file', help='请求模式文件（可选）')

    args = parser.parse_args()

    if args.cmd == 'allocate':
        cmd_allocate(args)
    elif args.cmd == 'sequence':
        cmd_sequence(args)
    elif args.cmd == 'fragstress':
        cmd_fragstress(args)
    elif args.cmd == 'poolstats':
        cmd_poolstats(args)


if __name__ == '__main__':
    main()
