"""Launch overhead, grid configuration, and stream overlap: simulator for GPU-03.

Topics: launch latency, grid quantization, wave efficiency, PCIe transfer time,
and H2D/compute/D2H overlap simulation.

Formulas & published references:
  grid_blocks = ceil(n / block_size)
  waves = ceil(grid_blocks / (sm_count * resident_blocks_per_sm))
  wave_utilization = (((grid_blocks - 1) % slots) + 1) / slots
  Harris (2012, PCIe Gen2 NVS 4200M): pinned = 5.77 GB/s, pageable = 2.31 GB/s (~2.5x)
  PCIe x16 unidirectional theoretical (128b/130b): Gen3 ~15.75, Gen4 ~31.51, Gen5 ~63.02 GB/s
  Gray (2019, V100 CUDA Graphs): 2.9 us kernel, 9.6 us/kern (sync each),
    3.8 us/kern (sync per step), 3.4 us/kern (CUDA Graph), ~400 us graph build (~50 steps breakeven)

Subcommands:
  grid       Grid configuration, block count, wave efficiency
  index      2D to 1D index mapping for threads
  xfer       Pinned vs pageable transfer time (Harris data) & PCIe Gen3/4/5 limits
  overlap    Discrete-event simulator for H2D/compute/D2H pipelining
  launch     Launch overhead benchmark replication (Gray CUDA Graph paper)

Usage:
  python3 sim_launch.py grid --n 1000000 --block 256 --sms 132
  python3 sim_launch.py index --bx 4 --by 2 --tx 8 --ty 4
  python3 sim_launch.py xfer --mib 256 --pcie-gen 5
  python3 sim_launch.py overlap
  python3 sim_launch.py launch
"""
import argparse
import math

# Harris (2012) "How to Optimize Data Transfers in CUDA C/C++" (NVS 4200M, PCIe Gen2)
HARRIS_PINNED_GBS = 5.77
HARRIS_PAGEABLE_GBS = 2.31

# PCIe x16 unidirectional theoretical bandwidth (GB/s, 128b/130b encoding)
# Gen3: 8 GT/s * 16 * (128/130) / 8 = 15.754 GB/s
# Gen4: 16 GT/s * 16 * (128/130) / 8 = 31.508 GB/s
# Gen5: 32 GT/s * 16 * (128/130) / 8 = 63.015 GB/s
PCIE_X16_UNIDIR_GBS = {
    3: 8.0 * 16 * (128 / 130) / 8.0,
    4: 16.0 * 16 * (128 / 130) / 8.0,
    5: 32.0 * 16 * (128 / 130) / 8.0,
}


def grid_config(n, block_size, sm_count, resident_per_sm=8):
    """Compute grid configuration, waves, and tail efficiency."""
    grid_blocks = math.ceil(n / block_size) if n > 0 else 0
    slots_per_wave = sm_count * resident_per_sm
    num_waves = math.ceil(grid_blocks / slots_per_wave) if grid_blocks > 0 else 0

    if grid_blocks > 0:
        last_wave_blocks = ((grid_blocks - 1) % slots_per_wave) + 1
        wave_util = last_wave_blocks / slots_per_wave
        empty_slots = slots_per_wave - last_wave_blocks
        total_slots = num_waves * slots_per_wave
        tail_waste_pct = empty_slots / total_slots * 100.0
    else:
        last_wave_blocks = 0
        wave_util = 0.0
        empty_slots = 0
        total_slots = 0
        tail_waste_pct = 0.0

    return {
        'n': n,
        'block_size': block_size,
        'grid_blocks': grid_blocks,
        'sm_count': sm_count,
        'resident_per_sm': resident_per_sm,
        'slots_per_wave': slots_per_wave,
        'num_waves': num_waves,
        'last_wave_blocks': last_wave_blocks,
        'last_wave_util': wave_util,
        'empty_slots': empty_slots,
        'total_slots': total_slots,
        'tail_waste_pct': tail_waste_pct,
    }


def xfer_time_ms(mib, bw_gbs):
    """Transfer time in milliseconds for `mib` MiB at `bw_gbs` GB/s (10^9 B/s)."""
    bytes_val = mib * 1024 * 1024
    return (bytes_val / (bw_gbs * 1e9)) * 1e3


def xfer_estimate(mib=256):
    """Compute Harris pinned/pageable and PCIe Gen3/4/5 x16 unidirectional transfer times (ms)."""
    t_pinned_ms = xfer_time_ms(mib, HARRIS_PINNED_GBS)
    t_pageable_ms = xfer_time_ms(mib, HARRIS_PAGEABLE_GBS)
    pcie = {
        gen: {
            'bw_gbs': bw,
            'time_ms': xfer_time_ms(mib, bw),
        }
        for gen, bw in PCIE_X16_UNIDIR_GBS.items()
    }
    return {
        'mib': mib,
        'pinned_gbs': HARRIS_PINNED_GBS,
        'pageable_gbs': HARRIS_PAGEABLE_GBS,
        'pinned_ms': t_pinned_ms,
        'pageable_ms': t_pageable_ms,
        'ratio': t_pageable_ms / t_pinned_ms,
        'pcie': pcie,
    }


def launch_overhead_analysis(kernel_us=2.9, sync_each_us=9.6, sync_step_us=3.8,
                             graph_us=3.4, graph_build_us=400.0,
                             kernels_per_step=20, num_steps=1000):
    """Replicate Gray (2019) V100 CUDA Graph launch overhead benchmark."""
    total_kernels = kernels_per_step * num_steps
    base_total_ms = total_kernels * kernel_us / 1e3

    def _stats(per_kern_us):
        total_ms = total_kernels * per_kern_us / 1e3
        overhead_pct = (per_kern_us - kernel_us) / per_kern_us * 100.0
        return {
            'per_kernel_us': per_kern_us,
            'per_step_us': per_kern_us * kernels_per_step,
            'total_ms': total_ms,
            'overhead_pct': overhead_pct,
        }

    savings_per_kernel_us = sync_step_us - graph_us
    savings_per_step_us = savings_per_kernel_us * kernels_per_step
    breakeven_steps = graph_build_us / savings_per_step_us

    return {
        'kernel_us': kernel_us,
        'kernels_per_step': kernels_per_step,
        'num_steps': num_steps,
        'base_total_ms': base_total_ms,
        'sync_each': _stats(sync_each_us),
        'sync_step': _stats(sync_step_us),
        'graph': _stats(graph_us),
        'graph_build_us': graph_build_us,
        'savings_per_kernel_us': savings_per_kernel_us,
        'savings_per_step_us': savings_per_step_us,
        'breakeven_steps': breakeven_steps,
    }


def cmd_grid(args):
    """Subcommand: grid configuration."""
    cfg = grid_config(args.n, args.block_size, args.sms, args.resident)
    print(f"n={cfg['n']}, block_size={cfg['block_size']}, {cfg['sm_count']} SM, "
          f"{cfg['resident_per_sm']} resident/SM (slots/wave={cfg['slots_per_wave']})")
    print(f"  → {cfg['grid_blocks']} blocks, {cfg['num_waves']} waves, "
          f"last wave {cfg['last_wave_blocks']}/{cfg['slots_per_wave']} ({cfg['last_wave_util']*100:.1f}%) utilized")
    print(f"  → {cfg['empty_slots']} empty slots in last wave "
          f"({cfg['tail_waste_pct']:.1f}% of {cfg['total_slots']} total wave slots)")
    print()

    # Grid-stride suggestion (Harris 2013: 32 * numSMs)
    grid_stride_blocks = 32 * cfg['sm_count']
    print(f"Grid-stride: {grid_stride_blocks} blocks (32 × SM), balanced across all SMs regardless of n")
    print()

    # Common configuration limit checks (CC 7.0-10.0)
    tests = [
        (70000, 1, 256, 1, 1, "合法"),
        (1, 70000, 256, 1, 1, "gridDim.y=70000 超出 [1, 65535]"),
        (1, 1, 1024, 2, 1, "blockDim.x=1024, blockDim.y=2 → 2048 线程，超过 1024"),
        (1, 1, 32, 1, 65, "blockDim.z=65 超出 [1, 64]; 2080 线程超过 1024"),
    ]
    print("Configuration checks:")
    for gx, gy, bx, by, bz, msg in tests:
        threads_per_block = bx * by * bz
        errors = []
        if gx > 2**31 - 1:
            errors.append("gridDim.x超界")
        if gy > 65535:
            errors.append(f"gridDim.y={gy}超出[1,65535]")
        if bx > 1024:
            errors.append(f"blockDim.x={bx}超出[1,1024]")
        if by > 1024:
            errors.append(f"blockDim.y={by}超出[1,1024]")
        if bz > 64:
            errors.append(f"blockDim.z={bz}超出[1,64]")
        if threads_per_block > 1024:
            errors.append(f"每块线程数{threads_per_block}超过1024")

        status = "  × " + " ; ".join(errors) if errors else "  ✓ " + msg
        print(f"  grid=({gx}, {gy}, 1) block=({bx}, {by}, {bz}): {status}")


def cmd_index(args):
    """Subcommand: 2D thread to 1D index mapping."""
    bx, by, tx, ty = args.bx, args.by, args.tx, args.ty
    row_width = bx * tx

    print(f"gridDim=({bx},{by}), blockDim=({tx},{ty}), row_width={row_width}")
    print()
    print("Examples of thread to global coordinate mapping (行主序):")
    print(f"  {'blockIdx':<10} {'threadIdx':<11} {'(x, y)':<10} {'global_idx':>10}   {'warp':>4}")

    samples = [
        (0, 0, tx - 1, 0),            # last x of first block, first y
        (0, 0, 0, 1),                 # first x, second y
        (1, 0, 0, 0),                 # first x of second block
        (bx - 1, by - 1, tx - 1, ty - 1),  # last thread of last block
    ]

    for bi, bj, ti, tj in samples:
        gi = bi * tx + ti
        gj = bj * ty + tj
        linear = gj * row_width + gi
        block_linear = tj * tx + ti
        warp_in_block = block_linear // 32
        print(f"  ({bi},{bj})      ({ti},{tj})       ({gi},{gj}){'':<4} {linear:10d}   {warp_in_block:4d}")


def cmd_xfer(args):
    """Subcommand: pinned vs pageable transfer time & PCIe theoretical limits."""
    est = xfer_estimate(args.mib)

    print(f"{est['mib']} MiB transfer (Harris 2012, PCIe Gen2 NVS 4200M):")
    print(f"  pinned   @ {est['pinned_gbs']:.2f} GB/s → {est['pinned_ms']:.2f} ms")
    print(f"  pageable @ {est['pageable_gbs']:.2f} GB/s → {est['pageable_ms']:.2f} ms (差 {est['ratio']:.2f} 倍)")
    print()

    print("Theoretical PCIe x16 unidirectional limits (128b/130b encoding):")
    for gen in [3, 4, 5]:
        info = est['pcie'][gen]
        marker = " ◀" if gen == args.pcie_gen else ""
        print(f"  PCIe {gen}.0 x16 单向 {info['bw_gbs']:5.2f} GB/s → {info['time_ms']:5.2f} ms{marker}")


def sim_overlap(order, scenario, h_dur, k_dur, d_dur):
    """Discrete-event simulator for H2D / kernel / D2H stream overlap.

    Models hardware engine concurrency and queue ordering per Harris (2012)
    "How to Overlap Data Transfers in CUDA C/C++":
      - Within each stream s: strict dependency h2d(s) -> kern(s) -> d2h(s).
      - copy_engines == 1: H2D and D2H share a single copy engine.
      - copy_engines >= 2: H2D and D2H have independent copy engines.
      - hyper_q == False: each hardware engine executes operations in strict
        submission order (FIFO), causing head-of-line blocking when an earlier
        queued op waits on another engine (e.g., C1060 V1: d2h_0 blocks h2d_1).
        When kernel_wait_signal == True (Fermi C2050 single hardware work queue),
        a D2H issued after a batch of kernels cannot start until all previously
        submitted kernels complete (false dependency in V2).
      - hyper_q == True (Kepler K20c+): independent hardware work queues allow
        any ready operation to dispatch as soon as its engine is free, removing
        false dependencies and head-of-line blocking.
    """
    copy_engines = scenario['copy_engines']
    hyper_q = scenario['hyper_q']
    kernel_wait_signal = scenario.get('kernel_wait_signal', False)

    durations = {'h2d': h_dur, 'kern': k_dur, 'd2h': d_dur}

    def engine_of(op_type):
        if op_type == 'kern':
            return 'kern'
        if copy_engines == 1:
            return 'copy'
        return op_type  # 'h2d' or 'd2h'

    # Track per-stream dependency (previous op index in the same stream)
    last_op_in_stream = {}
    stream_pred = []
    # For Fermi single work queue (kernel_wait_signal=True): D2H waits on all prior kernels
    prior_kernels = []
    fermi_preds = []

    for idx, (op_type, stream_id) in enumerate(order):
        stream_pred.append(last_op_in_stream.get(stream_id))
        last_op_in_stream[stream_id] = idx
        if op_type == 'kern':
            prior_kernels.append(idx)
            fermi_preds.append([])
        elif op_type == 'd2h' and kernel_wait_signal and not hyper_q:
            fermi_preds.append(list(prior_kernels))
        else:
            fermi_preds.append([])

    finish_time = [None] * len(order)
    engine_free = {'kern': 0.0, 'copy': 0.0, 'h2d': 0.0, 'd2h': 0.0}

    if not hyper_q:
        # Strict FIFO queue per engine: each engine processes its ops in submission order.
        # Compute topological execution respecting both stream deps and per-engine FIFO order.
        engine_last_op = {}
        engine_pred = []
        for idx, (op_type, _) in enumerate(order):
            eng = engine_of(op_type)
            engine_pred.append(engine_last_op.get(eng))
            engine_last_op[eng] = idx

        # Iteratively resolve earliest start times until all ops are scheduled
        remaining = set(range(len(order)))
        while remaining:
            progressed = False
            for idx in sorted(remaining):
                preds = []
                if stream_pred[idx] is not None:
                    preds.append(stream_pred[idx])
                if engine_pred[idx] is not None:
                    preds.append(engine_pred[idx])
                preds.extend(fermi_preds[idx])

                if all(finish_time[p] is not None for p in preds):
                    op_type, _ = order[idx]
                    eng = engine_of(op_type)
                    ready = max((finish_time[p] for p in preds), default=0.0)
                    start = max(ready, engine_free[eng])
                    end = start + durations[op_type]
                    finish_time[idx] = end
                    engine_free[eng] = end
                    remaining.remove(idx)
                    progressed = True
            if not progressed:
                raise RuntimeError("Circular dependency detected in overlap simulation")
    else:
        # Hyper-Q: each engine dispatches the earliest-ready pending op (ties broken by submission order).
        pending = list(range(len(order)))
        while pending:
            # Find ops whose stream dependency is already completed
            ready_ops = []
            for idx in pending:
                sp = stream_pred[idx]
                if sp is None or finish_time[sp] is not None:
                    op_type, _ = order[idx]
                    eng = engine_of(op_type)
                    dep_time = 0.0 if sp is None else finish_time[sp]
                    est_start = max(dep_time, engine_free[eng])
                    ready_ops.append((est_start, idx, op_type, eng))

            # Pick the operation that can start earliest (ties -> submission order)
            ready_ops.sort(key=lambda x: (x[0], x[1]))
            start, idx, op_type, eng = ready_ops[0]
            end = start + durations[op_type]
            finish_time[idx] = end
            engine_free[eng] = end
            pending.remove(idx)

    return max(finish_time) if finish_time else 0.0


def cmd_overlap():
    """Subcommand: discrete-event simulator for H2D/compute/D2H overlap."""
    scenarios = [
        {
            'name': '1 copy engine, single queue (C1060)',
            'copy_engines': 1,
            'hyper_q': False,
            'kernel_wait_signal': False,
        },
        {
            'name': '2 copy engines, single queue + Fermi signal (C2050)',
            'copy_engines': 2,
            'hyper_q': False,
            'kernel_wait_signal': True,
        },
        {
            'name': '2 copy engines, independent queues',
            'copy_engines': 2,
            'hyper_q': False,
            'kernel_wait_signal': False,
        },
        {
            'name': '2 copy engines, Hyper-Q (K20c+)',
            'copy_engines': 2,
            'hyper_q': True,
            'kernel_wait_signal': False,
        },
        {
            'name': '1 copy engine, Hyper-Q',
            'copy_engines': 1,
            'hyper_q': True,
            'kernel_wait_signal': False,
        },
    ]

    h, k, d = 1.0, 1.0, 1.0
    n_chunks = 4
    h_per_chunk = h / n_chunks
    k_per_chunk = k / n_chunks
    d_per_chunk = d / n_chunks

    print(f"整块 H2D {h}, kernel {k}, D2H {d}, 切成 {n_chunks} 个 stream")
    print(f"  单块：H2D {h_per_chunk}, kernel {k_per_chunk}, D2H {d_per_chunk}")
    print()

    # Submission order V1: loop per stream [H2D_i, kern_i, D2H_i]
    v1_order = []
    for i in range(n_chunks):
        v1_order.extend([('h2d', i), ('kern', i), ('d2h', i)])

    # Submission order V2: grouped by op [H2D_0..3, kern_0..3, D2H_0..3]
    v2_order = (
        [('h2d', i) for i in range(n_chunks)]
        + [('kern', i) for i in range(n_chunks)]
        + [('d2h', i) for i in range(n_chunks)]
    )

    print("Serial time (all sequential) = 3.00 (h + k + d)")
    print()
    print(f"{'Scenario':<54} {'V1':>8} {'V2':>8}")
    print("-" * 72)
    for scenario in scenarios:
        t_v1 = sim_overlap(v1_order, scenario, h_per_chunk, k_per_chunk, d_per_chunk)
        t_v2 = sim_overlap(v2_order, scenario, h_per_chunk, k_per_chunk, d_per_chunk)
        print(f"{scenario['name']:<54} {t_v1:8.2f} {t_v2:8.2f}")


def cmd_launch():
    """Subcommand: launch overhead benchmark replication (Gray's CUDA Graph blog)."""
    res = launch_overhead_analysis()

    print(f"{res['kernels_per_step']} kernels/step, {res['num_steps']} steps, "
          f"kernel base {res['kernel_us']:.1f} us (V100, Gray 2019):")
    print()

    for idx, (label, key) in enumerate([
        ("每个 kernel 后 sync", 'sync_each'),
        ("每步 sync 一次", 'sync_step'),
        ("CUDA Graph", 'graph'),
    ], start=1):
        s = res[key]
        print(f"{idx}. {label}：")
        print(f"   每 kernel  {s['per_kernel_us']:.1f} us（每步 {s['per_step_us']:.1f} us）")
        print(f"   总计      {s['total_ms']:.1f} ms")
        print(f"   开销占比  {s['overhead_pct']:.1f}%")
        print()

    print(f"Graph 建图 {res['graph_build_us']:.0f} us，"
          f"每 kernel 省 {res['savings_per_kernel_us']:.1f} us（每步省 {res['savings_per_step_us']:.1f} us），"
          f"{res['breakeven_steps']:.0f} 步回本")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest='cmd', help='Subcommand')

    p_grid = subparsers.add_parser('grid', help='Grid configuration and wave efficiency')
    p_grid.add_argument('--n', type=int, default=1000000, help='Total elements')
    p_grid.add_argument('--block', type=int, dest='block_size', default=256, help='Block size (threads)')
    p_grid.add_argument('--sms', type=int, default=132, help='SM count')
    p_grid.add_argument('--resident', type=int, default=8, help='Resident blocks per SM')
    p_grid.set_defaults(func=cmd_grid)

    p_index = subparsers.add_parser('index', help='2D index mapping')
    p_index.add_argument('--bx', type=int, default=4, help='gridDim.x')
    p_index.add_argument('--by', type=int, default=2, help='gridDim.y')
    p_index.add_argument('--tx', type=int, default=8, help='blockDim.x')
    p_index.add_argument('--ty', type=int, default=4, help='blockDim.y')
    p_index.set_defaults(func=cmd_index)

    p_xfer = subparsers.add_parser('xfer', help='Transfer time: pinned vs pageable & PCIe limits')
    p_xfer.add_argument('--mib', type=int, default=256, help='Transfer size in MiB')
    p_xfer.add_argument('--pcie-gen', type=int, default=5, choices=[3, 4, 5], help='PCIe generation')
    p_xfer.set_defaults(func=cmd_xfer)

    p_overlap = subparsers.add_parser('overlap', help='H2D/compute/D2H overlap scenarios')
    p_overlap.set_defaults(func=lambda a: cmd_overlap())

    p_launch = subparsers.add_parser('launch', help='Launch overhead: Gray CUDA Graph benchmark')
    p_launch.set_defaults(func=lambda a: cmd_launch())

    args = parser.parse_args()
    if args.cmd:
        args.func(args)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
