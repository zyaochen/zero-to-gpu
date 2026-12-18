"""CUDA 版本兼容检查器：给定驱动和程序，判断是否能跑、用哪种兼容模式。对应 GPU-09 第 2 至 4 章。

核心思路（NVIDIA CUDA Compatibility 文档）：
  libcuda.so（用户态驱动，随驱动包分发）和 libcudart（运行时，随应用/镜像分发）版本独立。
  nvidia-smi 右上角显示的 CUDA Version（现称 CUDA UMD Version）只是驱动支持的最高 CUDA 版本。

三种兼容模式（按驱动相对运行时的版本划分）：
  1. 向后兼容（backward）：驱动支持版本 >= 运行时版本。无额外条件，支持 PTX JIT。
  2. 次版本兼容（minor-version）：同一 CUDA 主版本内驱动更旧，且满足该主版本最低驱动要求
     （CUDA 11.x >= R450，CUDA 12.x >= R525，CUDA 13.x >= R580）。
     有三个限制：新功能报 cudaErrorCallRequiresNewerDriver、不能用 PTX JIT、nvcc 必须指定目标架构 SASS。
  3. 前向兼容（forward-compat）：跨主版本（或需绕过次版本 PTX JIT 限制）时安装 cuda-compat-X-Y 包，
     将 /usr/local/cuda-X.Y/compat 加入 LD_LIBRARY_PATH。
     仅支持数据中心 GPU 等少数平台，且“兼容包 × 驱动分支”支持矩阵不单调（必须查表，不能外推）。

子命令：
  check     检查驱动版本和 libcudart 版本是否兼容，输出兼容模式与限制。
  jumps     展示常见驱动与 CUDA 运行时版本组合（含不单调矩阵反例）。
  jetson    Jetson 平台嵌入式驱动的兼容规则。

用法：
  python3 sim_compat.py check --driver 615 --cudart 13.4
  python3 sim_compat.py check --driver 580 --cudart 13.4
  python3 sim_compat.py check --driver 535 --cudart 13.5 --compat-pkg cuda-compat-13-5
  python3 sim_compat.py jumps
  python3 sim_compat.py jetson --jetpack 6.0 --container-cuda 12.6
"""
import argparse
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

# NVIDIA 驱动分支与原生支持的最高 CUDA 版本。
# 来源：NVIDIA CUDA Toolkit Release Notes / Forward Compatibility 文档
# https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html
# https://docs.nvidia.com/deploy/cuda-compatibility/forward-compatibility.html
DRIVER_CUDA_SUPPORT: Dict[int, Dict[str, object]] = {
    620: {'cuda_max': (13, 5), 'branch': 'PB', 'eol': '2028-06'},
    615: {'cuda_max': (13, 4), 'branch': 'LTSB', 'eol': '2027-06'},
    610: {'cuda_max': (13, 3), 'branch': 'PB', 'eol': '2026-12'},
    595: {'cuda_max': (13, 2), 'branch': 'PB', 'eol': '2026-09'},
    590: {'cuda_max': (13, 1), 'branch': 'PB', 'eol': '2026-06'},
    580: {'cuda_max': (13, 0), 'branch': 'LTSB', 'eol': '2027-09'},
    570: {'cuda_max': (12, 8), 'branch': 'PB', 'eol': '2026-06'},
    550: {'cuda_max': (12, 4), 'branch': 'LTSB', 'eol': '2027-01'},
    535: {'cuda_max': (12, 2), 'branch': 'LTSB', 'eol': '2026-06'},
    525: {'cuda_max': (12, 0), 'branch': 'PB', 'eol': '2024-11'},
    515: {'cuda_max': (11, 7), 'branch': 'LTSB (EOL)', 'eol': '2023-11'},
    450: {'cuda_max': (11, 0), 'branch': 'LTSB (EOL)', 'eol': '2022-07'},
}

# 各 CUDA 主版本的次版本兼容最低驱动分支。
# 来源：NVIDIA Minor Version Compatibility & Release Notes
# - CUDA 11.x: R450 以上（450..525）
# - CUDA 12.x: R525 以上（确切最低 525.60.13）
# - CUDA 13.x: R580 以上
MINOR_COMPAT_MIN_DRIVER: Dict[int, int] = {
    11: 450,
    12: 525,
    13: 580,
}

# 前向兼容支持矩阵：cuda-compat-<major>-<minor> -> 支持的宿主机驱动分支集合。
# 来源：NVIDIA CUDA Forward Compatibility Support Matrix（GPU-09 第 3 章）
# 注意：
#   1. 矩阵不单调：cuda-compat-13-5 在 535、580、595、610、615 兼容，在 570、590 不兼容。
#   2. 未列出的分支（如 R550、R515）不是前向兼容目标。
FORWARD_COMPAT_BRANCHES: Set[int] = {535, 570, 580, 590, 595, 610, 615, 620}

FORWARD_COMPAT_MATRIX: Dict[Tuple[int, int], Set[int]] = {
    (12, 4): {535},
    (12, 5): {535},
    (12, 6): {535},
    (12, 8): {535},
    (13, 0): {535, 570},
    (13, 1): {535, 570, 580},
    (13, 2): {535, 580},
    (13, 3): {535, 580, 595},
    (13, 4): {535, 580, 595, 610},
    # 明确体现矩阵非单调性：535/580/595/610/615 兼容，570 与 590 不兼容
    (13, 5): {535, 580, 595, 610, 615},
}


@dataclass
class CompatResult:
    """兼容性检查结果。"""
    compatible: bool
    mode: str  # 'backward', 'minor-version', 'forward-compat', 'incompatible'
    reason: str
    actual_cuda: str  # 驱动/兼容包提供的 UMD CUDA 版本或实际运行版本
    limitations: List[str]


def parse_version(v: str) -> Tuple[int, int, int]:
    """解析 CUDA 版本号（如 '12.4', '13.5.0'）为 (major, minor, patch)。"""
    cleaned = v.strip()
    parts = cleaned.split('.')
    if len(parts) < 2 or not parts[0].isdigit() or not parts[1].isdigit():
        raise ValueError(f'无法解析 CUDA 版本号：{v!r}')
    major = int(parts[0])
    minor = int(parts[1])
    patch = int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else 0
    return (major, minor, patch)


def parse_compat_pkg(pkg: str) -> Tuple[int, int, str]:
    """解析 cuda-compat 包名或版本，返回 (major, minor, canonical_name)。

    支持：
      - 'cuda-compat-13-5' -> (13, 5, 'cuda-compat-13-5')
      - '13-5'             -> (13, 5, 'cuda-compat-13-5')
      - '13.5'             -> (13, 5, 'cuda-compat-13-5')
    拒绝旧式错误后缀（如 '13.0-2'）并给出标准命名提示。
    """
    s = pkg.strip()
    m = re.fullmatch(r'(?:cuda-compat-)?(\d+)-(\d+)', s)
    if m:
        maj, minor = int(m.group(1)), int(m.group(2))
        return maj, minor, f'cuda-compat-{maj}-{minor}'
    m2 = re.fullmatch(r'(\d+)\.(\d+)', s)
    if m2:
        maj, minor = int(m2.group(1)), int(m2.group(2))
        return maj, minor, f'cuda-compat-{maj}-{minor}'
    raise ValueError(
        f'非标准 compat 包名 {pkg!r}，NVIDIA 官方命名格式为 cuda-compat-<主版本>-<次版本>（如 cuda-compat-13-5）'
    )


def fmt_ver(ver: Tuple[int, int]) -> str:
    return f'{ver[0]}.{ver[1]}'


def check_compat(driver_ver: int, cudart_ver: str, compat_pkg_ver: Optional[str] = None) -> CompatResult:
    """检查宿主机驱动与程序 CUDA 运行时版本的兼容性。

    Args:
        driver_ver: 宿主机驱动分支号（如 535, 550, 580, 615）
        cudart_ver: 程序/镜像的 libcudart 版本（如 "13.4", "11.8"）
        compat_pkg_ver: 可选，前向兼容包名或版本（如 "cuda-compat-13-5"）

    Returns:
        CompatResult，mode 为 'backward' | 'minor-version' | 'forward-compat' | 'incompatible'。
    """
    if driver_ver not in DRIVER_CUDA_SUPPORT:
        return CompatResult(
            compatible=False,
            mode='incompatible',
            reason=f'驱动分支 R{driver_ver} 未知，可选：{sorted(DRIVER_CUDA_SUPPORT.keys())}',
            actual_cuda='',
            limitations=['确认宿主机 KMD 驱动分支号'],
        )

    try:
        cudart_major, cudart_minor, _ = parse_version(cudart_ver)
    except ValueError as e:
        return CompatResult(
            compatible=False,
            mode='incompatible',
            reason=str(e),
            actual_cuda='',
            limitations=['使用 X.Y 格式指定 libcudart 版本'],
        )

    cudart_ver_tuple = (cudart_major, cudart_minor)
    cudart_str = fmt_ver(cudart_ver_tuple)

    if cudart_major not in MINOR_COMPAT_MIN_DRIVER:
        return CompatResult(
            compatible=False,
            mode='incompatible',
            reason=f'CUDA 主版本 {cudart_major}.x 不在支持列表（11.x / 12.x / 13.x）',
            actual_cuda='',
            limitations=['升级或更换 CUDA 工具链版本'],
        )

    driver_info = DRIVER_CUDA_SUPPORT[driver_ver]
    driver_max: Tuple[int, int] = driver_info['cuda_max']  # type: ignore[assignment]
    driver_max_str = fmt_ver(driver_max)

    # 若用户显式指定了 cuda-compat 包，先校验前向兼容矩阵
    if compat_pkg_ver is not None:
        try:
            pkg_maj, pkg_min, canonical_pkg = parse_compat_pkg(compat_pkg_ver)
        except ValueError as e:
            return CompatResult(
                compatible=False,
                mode='incompatible',
                reason=str(e),
                actual_cuda='',
                limitations=['使用官方包名 cuda-compat-<major>-<minor> 并查阅前向兼容矩阵'],
            )

        pkg_ver = (pkg_maj, pkg_min)
        if pkg_ver < cudart_ver_tuple:
            return CompatResult(
                compatible=False,
                mode='incompatible',
                reason=f'{canonical_pkg}（CUDA {fmt_ver(pkg_ver)}）低于程序需要的 libcudart {cudart_str}',
                actual_cuda='',
                limitations=[f'至少安装 cuda-compat-{cudart_major}-{cudart_minor}'],
            )

        if driver_max >= pkg_ver:
            return CompatResult(
                compatible=False,
                mode='incompatible',
                reason=(
                    f'驱动 R{driver_ver} 原生已支持 CUDA {driver_max_str} >= {canonical_pkg}，'
                    '旧兼容包不支持更新的驱动，且不需要安装前向兼容包'
                ),
                actual_cuda='',
                limitations=['移除旧的 cuda-compat 包，直接使用宿主机原生驱动的向后兼容'],
            )

        if driver_ver not in FORWARD_COMPAT_BRANCHES:
            return CompatResult(
                compatible=False,
                mode='incompatible',
                reason=(
                    f'驱动分支 R{driver_ver} 不在 NVIDIA 前向兼容支持矩阵中，'
                    f'{canonical_pkg} 对 R{driver_ver} 不受支持'
                ),
                actual_cuda='',
                limitations=[
                    f'支持的矩阵分支：{sorted(FORWARD_COMPAT_BRANCHES)}',
                    '升级驱动到支持的目标分支，或更换与当前驱动匹配的镜像',
                ],
            )

        supported_drivers = FORWARD_COMPAT_MATRIX.get(pkg_ver, set())
        if driver_ver not in supported_drivers:
            return CompatResult(
                compatible=False,
                mode='incompatible',
                reason=(
                    f'{canonical_pkg} 与驱动分支 R{driver_ver} 不兼容'
                    f'（前向兼容矩阵不单调；{canonical_pkg} 支持的分支：{sorted(supported_drivers)}）'
                ),
                actual_cuda='',
                limitations=[
                    '每次更换驱动分支必须查表，不能按版本号大小外推',
                    '若强行加载会触发 803 (CUDA_ERROR_SYSTEM_DRIVER_MISMATCH)',
                ],
            )

        return CompatResult(
            compatible=True,
            mode='forward-compat',
            reason=(
                f'驱动 R{driver_ver} + {canonical_pkg} 命中前向兼容矩阵，'
                f'可运行 libcudart {cudart_str}'
            ),
            actual_cuda=fmt_ver(pkg_ver),
            limitations=[
                '仅适用于数据中心 GPU、部分 NGC Server Ready RTX 及 Jetson（消费级卡报 804）',
                f'必须显式设置 LD_LIBRARY_PATH=/usr/local/cuda-{pkg_maj}.{pkg_min}/compat',
                '不含 OpenGL/Vulkan 互操作；驱动整体升级时应移除旧兼容包',
            ],
        )

    # 情况 1：驱动原生支持版本 >= 运行时版本 -> 向后兼容（含精确匹配），无条件
    if driver_max >= cudart_ver_tuple:
        if driver_max == cudart_ver_tuple:
            reason = f'驱动 R{driver_ver}（CUDA UMD {driver_max_str}）与 libcudart {cudart_str} 精确匹配（向后兼容）'
        else:
            reason = f'驱动 R{driver_ver}（CUDA UMD {driver_max_str}）高于 libcudart {cudart_str}，向后兼容'
        return CompatResult(
            compatible=True,
            mode='backward',
            reason=reason,
            actual_cuda=cudart_str,
            limitations=['无限制（支持 PTX JIT 与完整运行时特性）'],
        )

    # 情况 2：同主版本内驱动更旧 -> 次版本兼容（需满足该主版本最低驱动）
    if driver_max[0] == cudart_major:
        min_drv = MINOR_COMPAT_MIN_DRIVER[cudart_major]
        if driver_ver >= min_drv:
            lims = [
                '不能使用 PTX JIT，二进制必须包含目标 GPU 架构的 SASS',
                '编译时 nvcc 必须指定目标架构（如 -arch=sm_90）',
                f'依赖 CUDA {driver_max_str} 之后新驱动的特性会返回 cudaErrorCallRequiresNewerDriver',
            ]
            if 'EOL' in str(driver_info['branch']):
                lims.append(f'注意：驱动分支 R{driver_ver} 已停止维护（EOL {driver_info["eol"]}）')
            return CompatResult(
                compatible=True,
                mode='minor-version',
                reason=(
                    f'同主版本（CUDA {cudart_major}.x）次版本兼容：'
                    f'驱动 R{driver_ver}（>= R{min_drv}，UMD {driver_max_str}）运行 libcudart {cudart_str}'
                ),
                actual_cuda=driver_max_str,
                limitations=lims,
            )

    # 情况 3：跨主版本（或低于同主版本最低驱动）且未装兼容包 -> 不兼容
    pkg_name = f'cuda-compat-{cudart_major}-{cudart_minor}'
    matrix_drivers = FORWARD_COMPAT_MATRIX.get(cudart_ver_tuple, set())
    if driver_ver in matrix_drivers:
        hint = f'可在数据中心 GPU 上安装 {pkg_name} 并设置 LD_LIBRARY_PATH=/usr/local/cuda-{cudart_str}/compat'
    else:
        hint = (
            f'驱动 R{driver_ver} 不支持 {pkg_name}（矩阵允许：{sorted(matrix_drivers) or "无"}），'
            f'需升级驱动至 R{MINOR_COMPAT_MIN_DRIVER[cudart_major]}+ 或更换镜像'
        )
    return CompatResult(
        compatible=False,
        mode='incompatible',
        reason=(
            f'跨主版本不兼容：驱动 R{driver_ver}（最高 CUDA {driver_max_str}）'
            f'无法直接运行 libcudart {cudart_str}（未提供前向兼容包）'
        ),
        actual_cuda='',
        limitations=[
            '直接启动会失败（如 cudaGetDeviceCount returned 3 / initialization error）',
            hint,
        ],
    )


def cmd_check(args):
    """执行 check 子命令。"""
    result = check_compat(args.driver, args.cudart, args.compat_pkg)
    status = '✓' if result.compatible else '✗'
    pkg_note = f' + {args.compat_pkg}' if args.compat_pkg else ''
    print(f'驱动 R{args.driver} + libcudart {args.cudart}{pkg_note}：{status} {result.mode}')
    print(f'  理由：{result.reason}')
    if result.actual_cuda:
        print(f'  生效 CUDA UMD/运行版本：{result.actual_cuda}')
    print('  限制与说明：')
    for lim in result.limitations:
        print(f'    · {lim}')


def cmd_jumps(args):
    """执行 jumps 子命令，展示典型驱动与 CUDA 运行时组合。"""
    print('常见驱动与 CUDA 运行时版本组合（按 NVIDIA 官方兼容定义）：')
    print()

    scenarios = [
        (615, '13.4', None),               # 精确匹配（向后兼容，无限制）
        (615, '13.0', None),               # 新驱动跑旧程序（向后兼容，无限制）
        (580, '13.4', None),               # 同主版本 13.x 次版本兼容（禁 PTX JIT）
        (550, '12.4', None),               # CUDA 12 LTS 精确匹配（向后兼容）
        (550, '12.8', None),               # 同主版本 12.x 次版本兼容
        (515, '11.8', None),               # 同主版本 11.x 次版本兼容（R515 已停支，禁 PTX JIT）
        (535, '13.5', 'cuda-compat-13-5'), # 跨主版本前向兼容（矩阵支持）
        (570, '13.5', 'cuda-compat-13-5'), # 矩阵非单调反例：570 不支持 cuda-compat-13-5
        (550, '13.0', 'cuda-compat-13-0'), # 未列入矩阵分支反例：R550 不支持前向兼容
    ]

    for driver, cudart, compat in scenarios:
        result = check_compat(driver, cudart, compat)
        status = '✓' if result.compatible else '✗'
        compat_str = f' + {compat}' if compat else ''
        print(f'{status} 驱动 R{driver:3d} + libcudart {cudart}{compat_str}')
        print(f'  → {result.mode:15s} {result.reason}')
        if result.actual_cuda:
            print(f'     生效 CUDA 版本：{result.actual_cuda}')
        if result.mode == 'minor-version':
            print('     注意：次版本兼容不能使用 PTX JIT，必须编译目标架构 SASS')
        print()


def cmd_jetson(args):
    """执行 jetson 子命令：按 JetPack 嵌入式驱动对应的 CUDA 版本做兼容判定。"""
    jetpack_map = {
        '5.1': {'cuda': '11.4', 'ref_driver': 450},
        '6.0': {'cuda': '12.2', 'ref_driver': 535},
        '6.1': {'cuda': '12.6', 'ref_driver': 535},
    }
    print(f'JetPack {args.jetpack}（Jetson 嵌入式驱动）：')
    if args.jetpack not in jetpack_map:
        print(f'  未知 JetPack 版本 {args.jetpack}，可选：{sorted(jetpack_map.keys())}')
        return

    jp = jetpack_map[args.jetpack]
    print(f'  宿主机嵌入式驱动原生支持 CUDA：{jp["cuda"]}')
    print(f'  容器内若装了 libcudart {args.container_cuda}：')
    result = check_compat(jp['ref_driver'], args.container_cuda, args.compat_pkg)
    status = '✓' if result.compatible else '✗'
    print(f'    {status} {result.mode}：{result.reason}')
    for lim in result.limitations:
        print(f'      · {lim}')
    print('    注意：Jetson 支持前向兼容包，但容器需经 NVIDIA Container Toolkit 挂载宿主机驱动库')


def main():
    parser = argparse.ArgumentParser(
        description='CUDA 版本兼容检查器',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    subparsers = parser.add_subparsers(dest='command')

    check_parser = subparsers.add_parser('check', help='检查驱动与 libcudart 兼容性')
    check_parser.add_argument('--driver', type=int, required=True, help='驱动分支号（如 535, 550, 580, 615）')
    check_parser.add_argument('--cudart', type=str, required=True, help='libcudart 版本（如 12.4, 13.4）')
    check_parser.add_argument('--compat-pkg', type=str, default=None, help='可选，cuda-compat 包名（如 cuda-compat-13-5）')
    check_parser.set_defaults(func=cmd_check)

    jumps_parser = subparsers.add_parser('jumps', help='常见版本组合矩阵')
    jumps_parser.set_defaults(func=cmd_jumps)

    jetson_parser = subparsers.add_parser('jetson', help='Jetson 卡兼容规则')
    jetson_parser.add_argument('--jetpack', type=str, default='6.0', help='JetPack 版本（5.1 / 6.0 / 6.1）')
    jetson_parser.add_argument('--container-cuda', type=str, default='12.2', help='容器内 CUDA 版本')
    jetson_parser.add_argument('--compat-pkg', type=str, default=None, help='可选，cuda-compat 包名')
    jetson_parser.set_defaults(func=cmd_jetson)

    args = parser.parse_args()
    if not args.command:
        parser.print_help()
    else:
        args.func(args)


if __name__ == '__main__':
    main()
