"""Tensor Core 峰值、片段布局、喂数账与流水模型（对应 GPU-06 第 1-4 章）。

核心公式与数据来源：
  1. H100 SXM 稠密峰值：BF16 989 TFLOPS、FP8 1979 TFLOPS（规格表带稀疏标注除以 2）
  2. SM 喂数账：H100 每 SM 每周期 2048 个 FP16 FMA（4096 FLOP），共享内存 128 B/cycle（Luo et al. 2024 实测 127.9 B/cycle）；
     操作数从 SMEM 直喂时需 >= 32 FLOP/B（FP16），对应分块 >= 64×64
  3. 片段寄存器：mma.sync m16n8k16（f16 输入、f32 累加）每线程 16 个元素，但 .f16x2 打包后占 10 个 32-bit 寄存器（A:4, B:2, C:4, 40 B）
  4. 流水模型：全局内存延迟取 Luo et al. 2024 (arXiv:2402.13499) H800 实测 478.8 cycles，
     SMEM/L2 搬入带宽 128 B/cycle/SM，展示 sync < double-buffer < multistage 的延迟隐藏规律

子命令：
  peak        各 GPU 的 Tensor Core 稠密峰值（BF16 / FP8 / FP4）
  utilization 给定形状与占有率的 Tensor Core 吞吐估算
  fragment    wmma / mma.sync / wgmma / tcgen05 的每线程元素数与真实 32-bit 寄存器数
  strength    GEMM 的全局与片上算术强度、Roofline 拐点
  pipeline    GEMM 主循环的每 k-step 周期模型（sync / double-buffer / multistage）

用法：
  python3 sim_tc.py peak --gpu h100-sxm --dtype fp8
  python3 sim_tc.py fragment --api mma.sync --m 16 --n 8 --k 16
  python3 sim_tc.py strength --m 4096 --n 4096 --k 4096 --tile-m 128 --tile-n 128
  python3 sim_tc.py pipeline --mode sync
  python3 sim_tc.py pipeline --mode double-buffer
  python3 sim_tc.py pipeline --mode multistage --stages 4
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))
from specs import GPUS, get  # noqa: E402

# 各代 SM 硬件规格（NVIDIA 架构白皮书 & CUDA Programming Guide Compute Capabilities）
# Ampere (CC 8.0)、Hopper (CC 9.0)、Blackwell (CC 10.0) 每 SM 最多驻留 64 warps (2048 线程)
ARCHITECTURES = {
    'Ampere': {
        'tc_per_sm': 4,
        'max_warp_per_sm': 64,
        'regs_per_sm': 65536,
        'fp16_flop_per_sm_cycle': 2048,  # 1024 FMAs/cycle/SM
        'smem_bytes_per_cycle': 128,
        'has_wgmma': False,
        'has_tcgen05': False,
    },
    'Hopper': {
        'tc_per_sm': 4,
        'max_warp_per_sm': 64,
        'regs_per_sm': 65536,
        'fp16_flop_per_sm_cycle': 4096,  # 2048 FMAs/cycle/SM (2x Ampere)
        'smem_bytes_per_cycle': 128,     # Luo et al. 2024: 127.9 B/cycle/SM
        'has_wgmma': True,
        'has_tcgen05': False,
    },
    'Blackwell': {
        'tc_per_sm': 4,
        'max_warp_per_sm': 64,
        'regs_per_sm': 65536,
        'fp16_flop_per_sm_cycle': 8192,  # 4096 FMAs/cycle/SM (2x Hopper)
        'smem_bytes_per_cycle': 128,
        'has_wgmma': True,
        'has_tcgen05': True,
    },
    'Blackwell Ultra': {
        'tc_per_sm': 4,
        'max_warp_per_sm': 64,
        'regs_per_sm': 65536,
        'fp16_flop_per_sm_cycle': 8192,
        'smem_bytes_per_cycle': 128,
        'has_wgmma': True,
        'has_tcgen05': True,
    },
    'Rubin': {
        'tc_per_sm': 4,
        'max_warp_per_sm': 64,
        'regs_per_sm': 65536,
        'fp16_flop_per_sm_cycle': 8192,
        'smem_bytes_per_cycle': 128,
        'has_wgmma': True,
        'has_tcgen05': True,
    },
}

# Luo et al. 2024 (arXiv:2402.13499) H800 PCIe 实测全局内存延迟（clock cycles）
HOPPER_GMEM_LATENCY_CYCLES = 478.8

# Fragment 规格（FP16/BF16 输入，FP32 累加；严格区分每线程元素数与 32-bit 寄存器数）
# 来源：NVIDIA PTX ISA 文档 mma.sync / wgmma / tcgen05 章节
FRAGMENTS = {
    'wmma': [
        # 1 warp = 32 threads；布局不公开，给出按元素折算的最小寄存器数
        {'shape': (16, 16, 16), 'threads': 32,
         'a_elems': 8, 'b_elems': 8, 'c_elems': 8,
         'a_regs': 4, 'b_regs': 4, 'c_regs': 8},
        {'shape': (32, 8, 16), 'threads': 32,
         'a_elems': 8, 'b_elems': 4, 'c_elems': 8,
         'a_regs': 4, 'b_regs': 2, 'c_regs': 8},
        {'shape': (8, 32, 16), 'threads': 32,
         'a_elems': 4, 'b_elems': 8, 'c_elems': 8,
         'a_regs': 2, 'b_regs': 4, 'c_regs': 8},
    ],
    'mma.sync': [
        # 1 warp = 32 threads；A/B 为 .f16x2（每寄存器装 2 个元素），C/D 为 .f32（每寄存器装 1 个元素）
        {'shape': (16, 8, 16), 'threads': 32,
         'a_elems': 8, 'b_elems': 4, 'c_elems': 4,
         'a_regs': 4, 'b_regs': 2, 'c_regs': 4},
        {'shape': (16, 8, 8), 'threads': 32,
         'a_elems': 4, 'b_elems': 2, 'c_elems': 4,
         'a_regs': 2, 'b_regs': 1, 'c_regs': 4},
    ],
    'wgmma': [
        # 1 warpgroup = 4 warps = 128 threads；A/B 可在共享内存，D(FP32) 在寄存器（64*256/128 = 128 regs/thread）
        {'shape': (64, 256, 16), 'threads': 128,
         'smem_a_bytes': 64 * 16 * 2, 'smem_b_bytes': 16 * 256 * 2,
         'acc_regs_per_thread': 128},
    ],
    'tcgen05': [
        # Blackwell SM100：单线程发起，D(FP32) 在 TMEM（每 CTA 512 列 × 128 行 × 4B = 256 KiB）
        # 128×256 FP32 累加器占 128*256*4 = 131072 B（128 KiB，256 列，恰好半块 TMEM），MMA 本身占 0 累加寄存器
        {'shape': (128, 256, 16), 'threads': 1,
         'tmem_bytes': 128 * 256 * 4, 'tmem_cols': 256, 'tmem_total_bytes': 256 * 1024,
         'acc_regs_per_thread': 0},
        {'shape': (64, 256, 16), 'threads': 1,
         'tmem_bytes': 64 * 256 * 4, 'tmem_cols': 128, 'tmem_total_bytes': 256 * 1024,
         'acc_regs_per_thread': 0},
    ],
}


def get_fragment_info(api: str, m: int = 16, n: int = 8, k: int = 16) -> dict:
    """查询指定 Tensor Core 指令的片段规格。"""
    if api not in FRAGMENTS:
        raise ValueError(f'未知 API {api}，可选：{", ".join(FRAGMENTS)}')
    candidates = FRAGMENTS[api]
    for frag in candidates:
        if frag['shape'] == (m, n, k):
            return dict(frag)
    return dict(candidates[0])


def strength_analysis(m: int, n: int, k: int, tile_m: int, tile_n: int, gpu_name: str = 'h100-sxm') -> dict:
    """计算 BF16 GEMM 的全局算术强度与片上（SMEM 喂数）算术强度。"""
    gpu = get(gpu_name)
    total_flops = 2 * m * n * k
    total_bytes = (m * k + k * n + m * n) * 2  # BF16 = 2 B/elem，每元素一次下限
    strength_math = total_flops / total_bytes

    # 片上喂数强度：每推进一步 k 读 A 的 tile_m 个、B 的 tile_n 个 BF16，做 2*tile_m*tile_n FLOP
    # => 2*tile_m*tile_n / (2*(tile_m + tile_n)) = tile_m*tile_n / (tile_m + tile_n) FLOP/B
    strength_smem = (tile_m * tile_n) / (tile_m + tile_n)
    arch = ARCHITECTURES.get(gpu.arch, ARCHITECTURES['Hopper'])
    smem_ridge = arch['fp16_flop_per_sm_cycle'] / arch['smem_bytes_per_cycle']  # H100: 4096/128 = 32 FLOP/B
    hbm_ridge = gpu.ridge('bf16')

    return {
        'gpu': gpu.name,
        'm': m, 'n': n, 'k': k,
        'tile_m': tile_m, 'tile_n': tile_n,
        'total_flops': total_flops,
        'total_bytes': total_bytes,
        'strength_math': strength_math,
        'strength_smem': strength_smem,
        'hbm_ridge': hbm_ridge,
        'smem_ridge': smem_ridge,
        'bound': '算力' if strength_math >= hbm_ridge else '带宽',
        'smem_fed': strength_smem >= smem_ridge,
    }


def pipeline_model(
    gpu_name: str = 'h100-sxm',
    tile_m: int = 128,
    tile_n: int = 128,
    tile_k: int = 64,
    mode: str = 'sync',
    stages: int = 4,
    load_latency_cycles: float = HOPPER_GMEM_LATENCY_CYCLES,
) -> dict:
    """GEMM 主循环单 k-step 周期模型（sync / double-buffer / multistage）。

    参数出处：
      - 每 SM Tensor Core 速率：H100 4096 BF16 FLOP/cycle/SM（2048 FMA/cycle）
      - 全局内存延迟：Luo et al. 2024 (arXiv:2402.13499) H800 实测 478.8 cycles
      - 每 SM 共享内存写入接口带宽：128 B/cycle/SM（Luo et al. 2024 实测 127.9 B/cycle）
    """
    gpu = get(gpu_name)
    arch = ARCHITECTURES.get(gpu.arch, ARCHITECTURES['Hopper'])

    bytes_per_elem = 2  # BF16
    bytes_per_kstep = (tile_m * tile_k + tile_k * tile_n) * bytes_per_elem
    flops_per_kstep = 2 * tile_m * tile_n * tile_k

    compute_cycles = flops_per_kstep / arch['fp16_flop_per_sm_cycle']
    load_bw_cycles = bytes_per_kstep / arch['smem_bytes_per_cycle']
    load_cycles = load_latency_cycles + load_bw_cycles

    if mode == 'sync':
        total_cycles = compute_cycles + load_cycles
        eff_stages = 1
    elif mode == 'double-buffer':
        total_cycles = max(compute_cycles, load_cycles)
        eff_stages = 2
    elif mode == 'multistage':
        eff_stages = max(2, stages)
        # (stages - 1) 路在途请求摊薄延迟，但每步仍需占用 128 B/cycle 搬入接口带宽
        effective_load = load_latency_cycles / (eff_stages - 1) + load_bw_cycles
        total_cycles = max(compute_cycles, effective_load)
    else:
        raise ValueError(f'未知模式 {mode}')

    utilization_pct = (compute_cycles / total_cycles) * 100.0
    achieved_tflops = gpu.bf16_tflops * (utilization_pct / 100.0)

    return {
        'gpu': gpu.name,
        'mode': mode,
        'stages': eff_stages,
        'tile_m': tile_m, 'tile_n': tile_n, 'tile_k': tile_k,
        'bytes_per_kstep': bytes_per_kstep,
        'compute_cycles': compute_cycles,
        'load_latency_cycles': load_latency_cycles,
        'load_bw_cycles': load_bw_cycles,
        'total_cycles': total_cycles,
        'peak_tflops': gpu.bf16_tflops,
        'utilization_pct': utilization_pct,
        'achieved_tflops': achieved_tflops,
    }


def cmd_peak(args):
    """各 GPU 的 Tensor Core 稠密峰值。"""
    gpu = get(args.gpu)
    arch = ARCHITECTURES.get(gpu.arch)
    if not arch:
        print(f'ERROR: {gpu.arch} 无 Tensor Core 配置')
        return

    peak_map = {'bf16': gpu.bf16_tflops, 'fp8': gpu.fp8_tflops, 'fp4': gpu.fp4_tflops}
    tflops = peak_map[args.dtype]
    sm_str = str(gpu.sm) if gpu.sm > 0 else 'N/A'

    print(f'{"GPU":22} {"架构":15} {"SM":>4} {"TC/SM":>6} {"最大Warp/SM":>11} {"稠密峰值(TFLOPS)":>16} {"精度":>6}')
    print('-' * 88)
    print(f'{gpu.name:22} {gpu.arch:15} {sm_str:>4} {arch["tc_per_sm"]:6d} '
          f'{arch["max_warp_per_sm"]:11d} {tflops:16.0f} {args.dtype:>6}')


def cmd_utilization(args):
    """给定形状和占有率的 Tensor Core 吞吐估算。"""
    gpu = get(args.gpu)
    arch = ARCHITECTURES.get(gpu.arch, ARCHITECTURES['Hopper'])
    m, n, k = args.m, args.n, args.k
    ops = 2 * m * n * k
    warps_in_flight = int(gpu.sm * arch['max_warp_per_sm'] * args.occupancy) if gpu.sm > 0 else 0
    # 参考 Luo et al. 2024 H800 实测：wgmma 88%-96%，mma ~65%
    eff = 0.88 if arch['has_wgmma'] else 0.65
    est_tflops = gpu.bf16_tflops * eff
    exec_us = ops / (est_tflops * 1e12) * 1e6 if est_tflops > 0 else 0.0

    print(f'{"参数":22} {"值":>22}')
    print('-' * 46)
    print(f'{"GPU":22} {gpu.name:>22}')
    print(f'{"M×N×K":22} {f"{m}×{n}×{k}":>22}')
    print(f'{"FLOPs":22} {f"{ops/1e9:.2f} G":>22}')
    print(f'{"占有率":22} {f"{args.occupancy*100:.0f}%":>22}')
    print(f'{"在途 Warp 数":22} {warps_in_flight:>22d}')
    print(f'{"推估吞吐（TFLOPS）":22} {est_tflops:>22.1f}')
    print(f'{"执行时间（µs）":22} {exec_us:>22.2f}')


def cmd_fragment(args):
    """fragment 的每线程元素数与真实 32-bit 寄存器占用。"""
    frag = get_fragment_info(args.api, args.m, args.n, args.k)
    m, n, k = frag['shape']
    print(f'{"API":18} {args.api:>14}')
    print(f'{"Shape (M×N×K)":18} {f"{m}×{n}×{k}":>14}')
    print(f'{"参与线程数":18} {frag["threads"]:>14d}')

    if args.api in ('wmma', 'mma.sync'):
        total_elems = frag['a_elems'] + frag['b_elems'] + frag['c_elems']
        total_regs = frag['a_regs'] + frag['b_regs'] + frag['c_regs']
        a_str = f'{frag["a_elems"]} / {frag["a_regs"]} (.f16x2)'
        b_str = f'{frag["b_elems"]} / {frag["b_regs"]} (.f16x2)'
        c_str = f'{frag["c_elems"]} / {frag["c_regs"]} (.f32)'
        print(f'{"A (元素 / 寄存器)":18} {a_str:>18}')
        print(f'{"B (元素 / 寄存器)":18} {b_str:>18}')
        print(f'{"C/D (元素 / 寄存器)":18} {c_str:>18}')
        print(f'{"总计每线程元素数":18} {total_elems:>14d}')
        print(f'{"总计 32-bit 寄存器":18} {total_regs:>14d}')
        print(f'{"总计寄存器字节":18} {total_regs * 4:>14d}')
    elif args.api == 'wgmma':
        smem_a_str = f'{frag["smem_a_bytes"]} B'
        smem_b_str = f'{frag["smem_b_bytes"]} B'
        print(f'{"共享内存 A":18} {smem_a_str:>14}')
        print(f'{"共享内存 B":18} {smem_b_str:>14}')
        print(f'{"累加器寄存器/线程":18} {frag["acc_regs_per_thread"]:>14d}')
    elif args.api == 'tcgen05':
        tmem_str = f'{frag["tmem_bytes"] // 1024} KiB ({frag["tmem_cols"]}/512 列)'
        tmem_tot = f'{frag["tmem_total_bytes"] // 1024} KiB'
        print(f'{"TMEM 累加器占用":18} {tmem_str:>22}')
        print(f'{"CTA TMEM 总容量":18} {tmem_tot:>14}')
        print(f'{"MMA 累加寄存器/线程":18} {frag["acc_regs_per_thread"]:>14d}')


def cmd_strength(args):
    """GEMM 的全局与片上算术强度。"""
    res = strength_analysis(args.m, args.n, args.k, args.tile_m, args.tile_n, args.gpu)
    mnk_str = f'{res["m"]}×{res["n"]}×{res["k"]}'
    tile_str = f'{res["tile_m"]}×{res["tile_n"]}'
    flops_str = f'{res["total_flops"] / 1e9:.1f} G'
    bytes_str = f'{res["total_bytes"] / 1e6:.1f} MB'
    print(f'{"维度":22} {"值":>22}')
    print('-' * 46)
    print(f'{"GPU":22} {res["gpu"]:>22}')
    print(f'{"M×N×K":22} {mnk_str:>22}')
    print(f'{"Tile M×N":22} {tile_str:>22}')
    print(f'{"总 FLOPs":22} {flops_str:>22}')
    print(f'{"下限访存字节 (BF16)":22} {bytes_str:>22}')
    print(f'{"全局数学强度 (FLOP/B)":22} {res["strength_math"]:>22.2f}')
    print(f'{"HBM Roofline 拐点":22} {res["hbm_ridge"]:>22.1f}')
    print(f'{"HBM 瓶颈":22} {res["bound"]:>22}')
    print(f'{"片上喂数强度 (FLOP/B)":22} {res["strength_smem"]:>22.1f}')
    print(f'{"SMEM 喂数门槛 (FLOP/B)":22} {res["smem_ridge"]:>22.1f}')
    print(f'{"SMEM 喂得上":22} {("✓ 满足" if res["smem_fed"] else "✗ 不足"):>22}')


def cmd_pipeline(args):
    """GEMM 主循环的每步周期模型。"""
    res = pipeline_model(
        gpu_name=args.gpu,
        tile_m=args.tile_m,
        tile_n=args.tile_n,
        tile_k=args.tile_k,
        mode=args.mode,
        stages=args.stages,
        load_latency_cycles=args.load_latency,
    )
    tile_str = f'{res["tile_m"]}×{res["tile_n"]}×{res["tile_k"]}'
    bytes_str = f'{res["bytes_per_kstep"] / 1024:.1f} KiB'
    mode_str = f'{res["mode"]} ({res["stages"]} 级)'
    print(f'{"参数":25} {"值":>30}')
    print('-' * 58)
    print(f'{"GPU":25} {res["gpu"]:>30}')
    print(f'{"Tile (M×N×K)":25} {tile_str:>30}')
    print(f'{"每 k-step 字节 (BF16)":25} {bytes_str:>30}')
    print(f'{"计算周期 (4096 FLOP/cyc)":25} {res["compute_cycles"]:>30.1f}')
    print(f'{"全局内存延迟 (cycles)":25} {res["load_latency_cycles"]:>30.1f}')
    print(f'{"SMEM 搬入带宽周期 (128B/c)":25} {res["load_bw_cycles"]:>30.1f}')
    print()
    print(f'{"模式":25} {mode_str:>30}')
    print(f'{"每 k-step 有效周期":25} {res["total_cycles"]:>30.1f}')
    print(f'{"峰值 TFLOPS (BF16 稠密)":25} {res["peak_tflops"]:>30.0f}')
    print(f'{"流水利用率":25} {res["utilization_pct"]:>29.1f}%')
    print(f'{"推估吞吐 (TFLOPS)":25} {res["achieved_tflops"]:>30.1f}')
    print()
    print('【出处】全局内存延迟 478.8 cycles 与 SMEM 128 B/cycle 取自 Luo et al. 2024 (arXiv:2402.13499)')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest='cmd', help='子命令')

    sp = subparsers.add_parser('peak', help='Tensor Core 稠密峰值')
    sp.add_argument('--gpu', default='h100-sxm')
    sp.add_argument('--dtype', default='bf16', choices=['bf16', 'fp8', 'fp4'])
    sp.set_defaults(func=cmd_peak)

    sp = subparsers.add_parser('utilization', help='运用率估算')
    sp.add_argument('--gpu', default='h100-sxm')
    sp.add_argument('--m', type=int, default=128)
    sp.add_argument('--n', type=int, default=128)
    sp.add_argument('--k', type=int, default=64)
    sp.add_argument('--occupancy', type=float, default=0.5)
    sp.set_defaults(func=cmd_utilization)

    sp = subparsers.add_parser('fragment', help='Fragment 元素数与寄存器占用')
    sp.add_argument('--api', default='mma.sync', choices=['wmma', 'mma.sync', 'wgmma', 'tcgen05'])
    sp.add_argument('--m', type=int, default=16)
    sp.add_argument('--n', type=int, default=8)
    sp.add_argument('--k', type=int, default=16)
    sp.set_defaults(func=cmd_fragment)

    sp = subparsers.add_parser('strength', help='全局与片上算术强度')
    sp.add_argument('--gpu', default='h100-sxm')
    sp.add_argument('--m', type=int, default=4096)
    sp.add_argument('--n', type=int, default=4096)
    sp.add_argument('--k', type=int, default=4096)
    sp.add_argument('--tile-m', type=int, default=128)
    sp.add_argument('--tile-n', type=int, default=128)
    sp.set_defaults(func=cmd_strength)

    sp = subparsers.add_parser('pipeline', help='GEMM 流水线周期模型')
    sp.add_argument('--gpu', default='h100-sxm')
    sp.add_argument('--tile-m', type=int, default=128)
    sp.add_argument('--tile-n', type=int, default=128)
    sp.add_argument('--tile-k', type=int, default=64)
    sp.add_argument('--mode', default='sync', choices=['sync', 'double-buffer', 'multistage'])
    sp.add_argument('--stages', type=int, default=4)
    sp.add_argument('--load-latency', type=float, default=HOPPER_GMEM_LATENCY_CYCLES,
                    help=f'全局内存加载延迟（cycles，默认 {HOPPER_GMEM_LATENCY_CYCLES} 取自 Luo et al. 2024）')
    sp.set_defaults(func=cmd_pipeline)

    args = parser.parse_args()
    if not hasattr(args, 'func'):
        parser.print_help()
        return
    args.func(args)


if __name__ == '__main__':
    main()
