"""低精度格式与缩放：FP8、FP4 的精确表示范围、缩放开销与 DeepSeek-V3 配方（对应 GPU-06 第 5-7 章）。

格式规范来源：
  - IEEE 754 (FP32, FP16) & Google/NVIDIA BF16
  - Micikevicius et al. (2022) "FP8 Formats for Deep Learning" (arXiv:2209.05433):
      E4M3: 4 位指数 (bias=7), 3 位尾数, max=448 (无 Inf, 仅 1 个 NaN), min_normal=2^-6, min_subnormal=2^-9
      E5M2: 5 位指数 (bias=15), 2 位尾数, max=57344, min_normal=2^-14, min_subnormal=2^-16
  - NVIDIA NVFP4 / MXFP4 (2025):
      FP4 E2M1: 2 位指数 (bias=1), 1 位尾数, 非负值 {0, 0.5, 1, 1.5, 2, 3, 4, 6}, max=6, min_normal=1, min_subnormal=0.5
      MXFP4: 每 32 元素共享 1 个 E8M0 缩放因子 -> 4.25 bits/elem
      NVFP4: 每 16 元素共享 1 个 E4M3 缩放因子 + 每张量 1 个 FP32 -> 4.5 bits/elem
  - DeepSeek-V3 Technical Report (arXiv:2412.19437):
      671B 总参 (37B 激活), 61 层, hidden=7168, 全张量 E4M3, 激活 1×128 / 权重 128×128 在线缩放,
      H800 FP8 GEMM 每 N_C=128 元素提升至 CUDA Core FP32 累加

子命令：
  format      各格式的精确范围（最大值、最小正规数、最小次正规数、1 附近间距）
  overhead    缩放因子的显存开销（1×128 / 128×128 / MXFP4 / NVFP4）
  noise       混合精度的量化噪声估计
  deadzone    低精度梯度缩放的下溢与过流风险评估
  deepseekmoe DeepSeek-V3 FP8 训练配方与显存账

用法：
  python3 sim_quantize.py format
  python3 sim_quantize.py format --fmt fp8-e4m3 --check-range 1e-2 400
  python3 sim_quantize.py overhead --params 671 --granule block
  python3 sim_quantize.py noise --weight-fmt fp8-e4m3 --act-fmt fp8-e4m3
  python3 sim_quantize.py deadzone --fmt fp8-e5m2 --grad-scale 256.0
  python3 sim_quantize.py deepseekmoe
"""
import argparse
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))
from specs import GPUS, get  # noqa: E402

# 精确浮点格式规格（来源：IEEE 754、Micikevicius et al. 2022 arXiv:2209.05433、NVIDIA NVFP4 2025）
FORMATS = {
    'fp32': {
        'bits': 32,
        'exp_bits': 8,
        'mant_bits': 23,
        'exp_bias': 127,
        'max': (2.0 - 2.0**-23) * (2.0**127),
        'min_normal': 2.0**-126,
        'min_subnormal': 2.0**-149,
        'eps_at_1': 2.0**-23,
        'note': 'IEEE 754 binary32',
    },
    'bf16': {
        'bits': 16,
        'exp_bits': 8,
        'mant_bits': 7,
        'exp_bias': 127,
        'max': (2.0 - 2.0**-7) * (2.0**127),
        'min_normal': 2.0**-126,
        'min_subnormal': 2.0**-133,
        'eps_at_1': 2.0**-7,
        'note': '指数同 FP32，训练通常无需 loss scaling',
    },
    'fp16': {
        'bits': 16,
        'exp_bits': 5,
        'mant_bits': 10,
        'exp_bias': 15,
        'max': 65504.0,
        'min_normal': 2.0**-14,
        'min_subnormal': 2.0**-24,
        'eps_at_1': 2.0**-10,
        'note': 'IEEE 754 binary16，绝对值 < 2^-24 下溢为 0',
    },
    'fp8-e4m3': {
        'bits': 8,
        'exp_bits': 4,
        'mant_bits': 3,
        'exp_bias': 7,
        'max': 448.0,            # 2^(15-7) * (1 + 6/8) = 448（无 Inf，仅 1 个 NaN 编码）
        'min_normal': 2.0**-6,   # 0.015625
        'min_subnormal': 2.0**-9,  # 1/512 ≈ 0.001953125
        'eps_at_1': 2.0**-3,     # 1/8 = 0.125
        'note': 'Hopper+ (Micikevicius et al. 2022)：权重/激活推荐，精度高于 E5M2',
    },
    'fp8-e5m2': {
        'bits': 8,
        'exp_bits': 5,
        'mant_bits': 2,
        'exp_bias': 15,
        'max': 57344.0,          # 2^(30-15) * (1 + 3/4) = 57344
        'min_normal': 2.0**-14,  # ~6.1035e-5
        'min_subnormal': 2.0**-16,  # ~1.5259e-5
        'eps_at_1': 2.0**-2,     # 1/4 = 0.25
        'note': 'Hopper+ (Micikevicius et al. 2022)：梯度推荐，动态范围同 FP16',
    },
    'fp4-e2m1': {
        'bits': 4,
        'exp_bits': 2,
        'mant_bits': 1,
        'exp_bias': 1,
        'max': 6.0,              # 非负值仅 {0, 0.5, 1, 1.5, 2, 3, 4, 6}
        'min_normal': 1.0,
        'min_subnormal': 0.5,
        'eps_at_1': 0.5,
        'note': 'Blackwell MXFP4 (4.25 b/elem) / NVFP4 (4.5 b/elem)，必须配细粒度块缩放',
    },
}


def quantization_noise(mant_bits: int) -> float:
    """给定尾数位宽的相对均匀量化噪声标准差 σ ≈ 2^(-mant_bits) / √12。"""
    return (2.0 ** (-mant_bits)) / math.sqrt(12.0)


def check_value_range(fmt_name: str, val_min: float, val_max: float) -> dict:
    """判断正数区间 [val_min, val_max] 是否落在格式的可表示范围内。"""
    fmt = FORMATS[fmt_name]
    fits_normal = (val_min >= fmt['min_normal']) and (val_max <= fmt['max'])
    fits_subnormal = (val_min >= fmt['min_subnormal']) and (val_max <= fmt['max'])
    return {
        'fmt': fmt_name,
        'fits_normal': fits_normal,
        'fits_subnormal': fits_subnormal,
        'underflow': val_min < fmt['min_subnormal'],
        'overflow': val_max > fmt['max'],
    }


def scale_overhead(params_m: float, granule: str = 'block') -> dict:
    """计算不同缩放粒度下缩放因子的显存开销与每元素有效位宽。"""
    total_elems = params_m * 1e6
    configs = {
        'vector':  ('1×128 (DeepSeek-V3 激活 FP32)', 128, 4.0, 8.0),
        'block':   ('128×128 (DeepSeek-V3 权重 FP32)', 128 * 128, 4.0, 8.0),
        'row':     ('per-row (假设行宽 4096 FP32)', 4096, 4.0, 8.0),
        'mxfp4':   ('MXFP4 (每 32 元素 1 个 E8M0)', 32, 1.0, 4.0),
        'nvfp4':   ('NVFP4 (每 16 元素 1 个 E4M3)', 16, 1.0, 4.0),
    }
    if granule not in configs:
        raise ValueError(f'未知粒度 {granule}，可选：{", ".join(configs)}')

    desc, group_size, bytes_per_scale, base_bits = configs[granule]
    num_scales = math.ceil(total_elems / group_size)
    scale_bytes = num_scales * bytes_per_scale
    data_bytes = total_elems * (base_bits / 8.0)
    effective_bits = base_bits + (bytes_per_scale * 8.0) / group_size
    overhead_pct = (scale_bytes / data_bytes) * 100.0

    return {
        'params_m': params_m,
        'granule': granule,
        'desc': desc,
        'group_size': group_size,
        'num_scales': num_scales,
        'scale_mb': scale_bytes / 1e6,
        'data_mb': data_bytes / 1e6,
        'effective_bits': effective_bits,
        'overhead_pct': overhead_pct,
    }


def deepseek_v3_recipe(seq_len: int = 8192, num_layers: int = 61, hidden_dim: int = 7168) -> dict:
    """DeepSeek-V3 FP8 配方显存账（arXiv:2412.19437：671B 总参、61 层、hidden=7168、全张量 E4M3）。"""
    params_b = 671.0
    # 权重存储对比：FP8 (1 B/param) vs BF16 (2 B/param) vs FP32 (4 B/param)
    fp8_weights_gb = params_b * 1.0
    bf16_weights_gb = params_b * 2.0
    fp32_weights_gb = params_b * 4.0

    # DeepSeek-V3：FP32 主权重 (4B) + BF16 Adam m,v (2+2=4B) + 权重梯度 BF16 (2B)
    # 与全 FP32 基线（FP32 权重 4B + FP32 梯度 4B + FP32 Adam m,v 8B = 16 B/param）对比
    # 纯权重 + 前向缓存层面 FP8 相对 FP32 省 75%，相对 BF16 省 50%
    weight_scales_gb = (params_b * 1e9 / (128 * 128)) * 4.0 / 1e9  # 每 128×128 块一个 FP32 缩放因子
    # 训练常驻总状态：FP32 master (4B) + BF16 grad (2B) + BF16 Adam m,v (4B) + FP8 weight copy (1B)
    ds_train_state_gb = params_b * (4 + 2 + 4 + 1) + weight_scales_gb
    fp32_train_state_gb = params_b * (4 + 4 + 8)

    return {
        'params_b': params_b,
        'active_params_b': 37.0,
        'num_layers': num_layers,
        'hidden_dim': hidden_dim,
        'seq_len': seq_len,
        'fp8_weights_gb': fp8_weights_gb,
        'bf16_weights_gb': bf16_weights_gb,
        'fp32_weights_gb': fp32_weights_gb,
        'weight_scales_gb': weight_scales_gb,
        'weight_savings_vs_fp32_pct': (1.0 - (fp8_weights_gb + weight_scales_gb) / fp32_weights_gb) * 100.0,
        'weight_savings_vs_bf16_pct': (1.0 - (fp8_weights_gb + weight_scales_gb) / bf16_weights_gb) * 100.0,
        'ds_train_state_gb': ds_train_state_gb,
        'fp32_train_state_gb': fp32_train_state_gb,
        'accum_promotion_interval': 128,  # N_C = 128 (4 条 FP8 wgmma m64nNk32)
    }


def cmd_format(args):
    """列出各浮点格式的精确范围。"""
    print(f'{"格式":<11} {"位宽":>4} {"最大可表示":>13} {"最小正规数":>13} {"最小次正规数":>13} {"1附近间距":>11}')
    print('-' * 72)

    for fmt_name, fmt in FORMATS.items():
        if args.fmt and args.fmt != fmt_name:
            continue
        print(f'{fmt_name:<11} {fmt["bits"]:>4d} {fmt["max"]:>13.4g} '
              f'{fmt["min_normal"]:>13.4g} {fmt["min_subnormal"]:>13.4g} {fmt["eps_at_1"]:>11.4g}')
        print(f'  {fmt["note"]}')

        if args.check_range:
            val_min, val_max = args.check_range
            chk = check_value_range(fmt_name, val_min, val_max)
            if chk['fits_normal']:
                status = '✓ 完全落在正规数范围内'
            elif chk['fits_subnormal']:
                status = '⚠ 可表示（含次正规数，精度下降）'
            else:
                reasons = []
                if chk['underflow']:
                    reasons.append('下溢为 0')
                if chk['overflow']:
                    reasons.append('溢出超最大值')
                status = '✗ 超出范围：' + '、'.join(reasons)
            print(f'  检查 [{val_min:.2e}, {val_max:.2e}]: {status}')


def cmd_overhead(args):
    """缩放因子的显存开销。"""
    res = scale_overhead(args.params, args.granule)
    print(f'{"参数":22} {"值":>32}')
    print('-' * 56)
    print(f'{"总参数 (M)":22} {res["params_m"]:>32.1f}')
    print(f'{"缩放策略":22} {res["desc"]:>32}')
    print(f'{"缩放因子数量":22} {res["num_scales"]:>32,d}')
    print(f'{"数据主体 (MB)":22} {res["data_mb"]:>32.2f}')
    print(f'{"缩放因子开销 (MB)":22} {res["scale_mb"]:>32.3f}')
    print(f'{"相对数据开销 (%)":22} {res["overhead_pct"]:>31.2f}%')
    print(f'{"每元素有效位宽 (bits)":22} {res["effective_bits"]:>32.3f}')


def cmd_noise(args):
    """混合精度的量化噪声估算（模型示意，不可替代高精度基线实测对拍）。"""
    if args.weight_fmt not in FORMATS or args.act_fmt not in FORMATS:
        print(f'ERROR: 未知格式 {args.weight_fmt} 或 {args.act_fmt}')
        return
    fw = FORMATS[args.weight_fmt]
    fa = FORMATS[args.act_fmt]

    sigma_w = quantization_noise(fw['mant_bits'])
    sigma_a = quantization_noise(fa['mant_bits'])
    # 点积相对误差按独立零均值误差近似：sqrt(sigma_w^2 + sigma_a^2) / sqrt(dim)
    dot_rel_err = math.sqrt(sigma_w**2 + sigma_a**2) / math.sqrt(args.dim)

    print(f'{"指标":24} {"值":>22}')
    print('-' * 48)
    print(f'{"权重格式":24} {args.weight_fmt:>22}')
    print(f'{"激活格式":24} {args.act_fmt:>22}')
    print(f'{"内维 K (dim)":24} {args.dim:>22d}')
    print(f'{"权重相对噪声 σ_w":24} {sigma_w:>22.6f}')
    print(f'{"激活相对噪声 σ_a":24} {sigma_a:>22.6f}')
    print(f'{"点积相对误差估算":24} {dot_rel_err:>22.6f}')
    print('\n注：简化均匀量化模型仅供比较不同位宽的相对趋势；上线须以真实 K 与 FP32 基线对拍验收。')


def cmd_deadzone(args):
    """梯度缩放的下溢与过流风险评估。"""
    if args.fmt not in FORMATS:
        print(f'ERROR: 未知格式 {args.fmt}')
        return
    fmt = FORMATS[args.fmt]
    scaled_min = args.grad_min * args.grad_scale
    scaled_max = args.grad_max * args.grad_scale
    chk = check_value_range(args.fmt, scaled_min, scaled_max)

    raw_range = f'[{args.grad_min:.1e}, {args.grad_max:.1e}]'
    scaled_range = f'[{scaled_min:.2e}, {scaled_max:.2e}]'
    fmt_range = f'[{fmt["min_subnormal"]:.2e}, {fmt["max"]:.2e}]'
    print(f'{"参数":24} {"值":>24}')
    print('-' * 50)
    print(f'{"格式":24} {args.fmt:>24}')
    print(f'{"原始梯度范围":24} {raw_range:>24}')
    print(f'{"缩放因子 (S)":24} {args.grad_scale:>24.2e}')
    print(f'{"缩放后范围":24} {scaled_range:>24}')
    print(f'{"格式范围 [min_sub, max]":24} {fmt_range:>24}')
    print(f'{"过流风险":24} {("RISK" if chk["overflow"] else "SAFE"):>24}')
    print(f'{"下溢风险":24} {("RISK" if chk["underflow"] else "SAFE"):>24}')


def cmd_deepseekmoe(args):
    """DeepSeek-V3 FP8 配方（arXiv:2412.19437）。"""
    res = deepseek_v3_recipe(args.seq, args.num_layers, args.hidden_dim)
    params_str = f'{res["params_b"]:.0f} / {res["active_params_b"]:.0f}'
    arch_str = f'{res["num_layers"]} / {res["hidden_dim"]}'
    print(f'{"配置 / 显存账":28} {"值":>22}')
    print('-' * 52)
    print(f'{"总参数 / 激活参数 (B)":28} {params_str:>22}')
    print(f'{"层数 / 隐层维度":28} {arch_str:>22}')
    print(f'{"权重 (FP8 E4M3, GB)":28} {res["fp8_weights_gb"]:>22.1f}')
    print(f'{"128×128 缩放因子 (GB)":28} {res["weight_scales_gb"]:>22.3f}')
    print(f'{"权重相对 BF16 节省":28} {res["weight_savings_vs_bf16_pct"]:>21.1f}%')
    print(f'{"权重相对 FP32 节省":28} {res["weight_savings_vs_fp32_pct"]:>21.1f}%')
    print(f'{"训练常驻状态 (GB)":28} {res["ds_train_state_gb"]:>22.1f}')
    print(f'{"FP32 全精度训练状态 (GB)":28} {res["fp32_train_state_gb"]:>22.1f}')
    print()
    print('DeepSeek-V3 FP8 关键配方（arXiv:2412.19437）：')
    print('  1. 全张量采用 E4M3（不用 E5M2），以细粒度在线缩放弥补范围')
    print('  2. 激活按 1×128 tile 分组缩放，权重按 128×128 block 分组缩放')
    print('  3. H800 FP8 GEMM 累加约 14 位精度，每 N_C=128 元素（4 条 wgmma）提升至 CUDA Core FP32 累加')
    print('  4. 嵌入层、输出头、MoE 门控、归一化与注意力保留 BF16/FP32，相对 BF16 基线 loss 误差 < 0.25%')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest='cmd', help='子命令')

    sp = subparsers.add_parser('format', help='各浮点格式的精确范围')
    sp.add_argument('--fmt', default=None, choices=list(FORMATS))
    sp.add_argument('--check-range', nargs=2, type=float, default=None, metavar=('MIN', 'MAX'))
    sp.set_defaults(func=cmd_format)

    sp = subparsers.add_parser('overhead', help='缩放因子显存开销')
    sp.add_argument('--params', type=float, default=671.0, help='参数量（百万）')
    sp.add_argument('--granule', default='block', choices=['vector', 'row', 'block', 'mxfp4', 'nvfp4'])
    sp.set_defaults(func=cmd_overhead)

    sp = subparsers.add_parser('noise', help='混合精度量化噪声估计')
    sp.add_argument('--weight-fmt', default='fp8-e4m3', choices=list(FORMATS))
    sp.add_argument('--act-fmt', default='fp8-e4m3', choices=list(FORMATS))
    sp.add_argument('--batch', type=int, default=64)
    sp.add_argument('--dim', type=int, default=4096)
    sp.set_defaults(func=cmd_noise)

    sp = subparsers.add_parser('deadzone', help='下溢与过流风险评估')
    sp.add_argument('--fmt', default='fp8-e5m2', choices=list(FORMATS))
    sp.add_argument('--grad-scale', type=float, default=256.0)
    sp.add_argument('--grad-min', type=float, default=1e-5)
    sp.add_argument('--grad-max', type=float, default=1e-1)
    sp.set_defaults(func=cmd_deadzone)

    sp = subparsers.add_parser('deepseekmoe', help='DeepSeek-V3 FP8 配方')
    sp.add_argument('--seq', type=int, default=8192)
    sp.add_argument('--num-layers', type=int, default=61)
    sp.add_argument('--hidden-dim', type=int, default=7168)
    sp.set_defaults(func=cmd_deepseekmoe)

    args = parser.parse_args()
    if not hasattr(args, 'func'):
        parser.print_help()
        return
    args.func(args)


if __name__ == '__main__':
    main()
