"""单元测试：sim_compat 与 sim_xid 的逻辑正确性（对齐 NVIDIA 官方文档与 GPU-09）。

测试覆盖：
  1. 向后兼容（驱动 >= 运行时）：无条件、无 PTX JIT 限制
  2. 次版本兼容（同主版本旧驱动，含 R580+13.4、R515+11.8）：提示禁 PTX JIT 与 SASS 要求
  3. 前向兼容（跨主版本 + cuda-compat-X-Y）：验证不单调矩阵（535 支持、570/590 不支持 13-5）
  4. 未列入矩阵分支（R550 + cuda-compat-13-0）与错误包名格式均判为不兼容
  5. 真实 NVIDIA Xid 日志解析：NVRM: Xid (PCI:0000:03:00): 13 与 NVRM: Xid (0000:03:00): 14
  6. 拒绝伪造的旧格式 NVRM: Xid 0.13
  7. Xid 目录即时动作与调查动作（13/31/43/48/63/64/79/94/95/119/154）
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sim_compat import check_compat, FORWARD_COMPAT_MATRIX
from sim_xid import parse_xid_line, diagnose_xid, XID_CATALOG


def test_compat_backward_newer_driver():
    """新驱动跑旧运行时：向后兼容，无限制（不应出现禁 PTX JIT）。"""
    result = check_compat(615, '13.0')
    assert result.compatible is True
    assert result.mode == 'backward', f'应为 backward，得 {result.mode}'
    assert result.actual_cuda == '13.0'
    assert not any('不能使用 PTX' in lim or '没有 PTX' in lim for lim in result.limitations), \
        '向后兼容不应限制 PTX JIT'


def test_compat_backward_exact_match():
    """驱动最高支持版本与运行时精确匹配：向后兼容，无限制。"""
    result = check_compat(610, '13.3')
    assert result.compatible is True
    assert result.mode == 'backward', f'精确匹配应归入 backward，得 {result.mode}'
    assert result.actual_cuda == '13.3'


def test_compat_minor_version_cuda13():
    """同主版本旧驱动（R580 + CUDA 13.4）：次版本兼容，必须提示 PTX JIT 与 SASS 限制。"""
    result = check_compat(580, '13.4')
    assert result.compatible is True
    assert result.mode == 'minor-version', f'应为 minor-version，得 {result.mode}'
    assert result.actual_cuda == '13.0'
    assert any('PTX JIT' in lim for lim in result.limitations), '次版本兼容必须提示不能使用 PTX JIT'
    assert any('SASS' in lim or '-arch' in lim for lim in result.limitations), '次版本兼容必须提示指定目标架构 SASS'
    assert any('cudaErrorCallRequiresNewerDriver' in lim for lim in result.limitations)


def test_compat_minor_version_r515_cuda118():
    """R515（CUDA 11.7）+ libcudart 11.8：同主版本 11.x 次版本兼容（非前向兼容），并提示 PTX 限制与 EOL。"""
    result = check_compat(515, '11.8')
    assert result.compatible is True
    assert result.mode == 'minor-version', f'R515 + 11.8 应为 minor-version，得 {result.mode}'
    assert result.actual_cuda == '11.7'
    assert any('PTX JIT' in lim for lim in result.limitations)
    assert any('EOL' in lim or '停止维护' in lim for lim in result.limitations)


def test_compat_cross_major_without_pkg():
    """跨主版本无 compat 包（R535 + CUDA 13.5）：不兼容。"""
    result = check_compat(535, '13.5', compat_pkg_ver=None)
    assert result.compatible is False
    assert result.mode == 'incompatible'
    assert any('cuda-compat-13-5' in lim for lim in result.limitations)


def test_compat_forward_matrix_non_monotonic():
    """前向兼容矩阵不单调：cuda-compat-13-5 在 R535/R580/R615 兼容，在 R570/R590 不兼容。"""
    ok_535 = check_compat(535, '13.5', compat_pkg_ver='cuda-compat-13-5')
    assert ok_535.compatible is True
    assert ok_535.mode == 'forward-compat'
    assert ok_535.actual_cuda == '13.5'
    assert any('LD_LIBRARY_PATH' in lim for lim in ok_535.limitations)
    assert any('数据中心 GPU' in lim for lim in ok_535.limitations)

    ok_580 = check_compat(580, '13.5', compat_pkg_ver='cuda-compat-13-5')
    assert ok_580.compatible is True and ok_580.mode == 'forward-compat'

    # 非单调关键反例：570 与 590 比 535 新，但 cuda-compat-13-5 在其上不兼容
    bad_570 = check_compat(570, '13.5', compat_pkg_ver='cuda-compat-13-5')
    assert bad_570.compatible is False and bad_570.mode == 'incompatible'

    bad_590 = check_compat(590, '13.5', compat_pkg_ver='cuda-compat-13-5')
    assert bad_590.compatible is False and bad_590.mode == 'incompatible'
    assert 535 in FORWARD_COMPAT_MATRIX[(13, 5)]
    assert 570 not in FORWARD_COMPAT_MATRIX[(13, 5)]
    assert 590 not in FORWARD_COMPAT_MATRIX[(13, 5)]


def test_compat_r550_not_in_forward_matrix():
    """R550 不在 CUDA 13 前向兼容矩阵中，R550 + 13.0 + cuda-compat-13-0 必须判为不兼容。"""
    r_canonical = check_compat(550, '13.0', compat_pkg_ver='cuda-compat-13-0')
    assert r_canonical.compatible is False
    assert r_canonical.mode == 'incompatible'
    assert '不在' in r_canonical.reason

    # 非标准包名（如旧版错误示例 '13.0-2'）也应被拒绝
    r_bad_name = check_compat(550, '13.0', compat_pkg_ver='13.0-2')
    assert r_bad_name.compatible is False
    assert r_bad_name.mode == 'incompatible'


def test_compat_r550_cuda12_native_and_minor():
    """R550（最高 CUDA 12.4）对 12.4 及以下为 backward，对 12.8 为 minor-version，对 13.0 为 incompatible。"""
    for v in ('11.8', '12.0', '12.2', '12.4'):
        r = check_compat(550, v)
        assert r.compatible and r.mode == 'backward', f'R550 + {v} 应为 backward，得 {r.mode}'

    r_minor = check_compat(550, '12.8')
    assert r_minor.compatible and r_minor.mode == 'minor-version'

    r_cross = check_compat(550, '13.0')
    assert not r_cross.compatible and r_cross.mode == 'incompatible'


# ============ Xid 测试 ============

def test_xid_parse_authentic_formats():
    """解析真实 NVIDIA dmesg Xid 日志格式，并拒绝伪造的 0.13 格式。"""
    line_pci = 'Nov  4 10:45:23 gpu-node kernel: NVRM: Xid (PCI:0000:03:00): 13, pid=34812, name=python3, Graphics Exception'
    parsed = parse_xid_line(line_pci)
    assert parsed == ('0000:03:00', 13), f'解析结果不符：{parsed}'

    line_noprefix = 'NVRM: Xid (0000:1b:00): 14, Channel 00000001'
    parsed2 = parse_xid_line(line_noprefix)
    assert parsed2 == ('0000:1b:00', 14), f'解析结果不符：{parsed2}'

    # 伪造的旧格式不应被误判为合法 NVIDIA 日志
    fake_line = 'Nov  4 10:45:23 gpu-node NVRM: Xid 0.13: GR: Graphics Exception on SM'
    assert parse_xid_line(fake_line) is None, '旧伪造格式 Xid 0.13 不应匹配真实 PCI 日志格式'


def test_xid_catalog_actions():
    """核对 NVIDIA Xid 目录的即时动作与调查动作（GPU-09 第 5 章对照表）。"""
    expected_immediate = {
        13: 'RESTART_APP',
        31: 'RESTART_APP',
        43: 'IGNORE',
        45: 'WORKFLOW_XID_45',
        48: 'WORKFLOW_XID_48',
        63: 'IGNORE',
        64: 'RESET_GPU',
        74: 'WORKFLOW_NVLINK',
        79: 'RESTART_BM',
        92: 'IGNORE',
        94: 'RESTART_APP',
        95: 'RESET_GPU',
        119: 'RESET_GPU',
        154: 'FOLLOW_XID_154',
    }
    for code, expected in expected_immediate.items():
        assert code in XID_CATALOG, f'目录缺失 Xid {code}'
        actual = XID_CATALOG[code]['immediate_action']
        assert actual == expected, f'Xid {code} 即时动作应为 {expected}，得 {actual}'


def test_xid_13_and_31_app_workflow():
    """Xid 13 与 31：即时动作是 RESTART_APP（无需重置 GPU），调查步骤包含 memcheck/cuda-gdb。"""
    for code in (13, 31):
        diag = diagnose_xid('0000:03:00', code)
        assert diag.immediate_action == 'RESTART_APP'
        assert diag.requires_gpu_reset_or_reboot is False
        joined = ' '.join(diag.actions)
        assert 'memcheck' in joined and 'cuda-gdb' in joined, f'Xid {code} 应引导 memcheck/cuda-gdb 排查'
        assert 'CUDA_DEVICE_WAITS_ON_EXCEPTION=1' in joined


def test_xid_94_vs_95_and_79():
    """Xid 94 (已隔离 RST: No) 只需 RESTART_APP；Xid 95 (未隔离 RST: Yes) 需 RESET_GPU；Xid 79 需 RESTART_BM。"""
    d94 = diagnose_xid('0000:1b:00', 94, 'NVRM: Xid (PCI:0000:1b:00): 94, Contained ECC Error. RST: No')
    assert d94.immediate_action == 'RESTART_APP'
    assert d94.requires_gpu_reset_or_reboot is False
    assert d94.recovery_hint == 'RST: No'

    d95 = diagnose_xid('0000:1b:00', 95, 'NVRM: Xid (PCI:0000:1b:00): 95, Uncontained ECC Error. RST: Yes')
    assert d95.immediate_action == 'RESET_GPU'
    assert d95.requires_gpu_reset_or_reboot is True
    assert d95.recovery_hint == 'RST: Yes'

    d79 = diagnose_xid('0000:1b:00', 79)
    assert d79.immediate_action == 'RESTART_BM'
    assert d79.requires_gpu_reset_or_reboot is True


def test_xid_154_recovery_summary():
    """Xid 154 提取驱动汇总的恢复动作。"""
    line = 'NVRM: Xid (PCI:0000:1b:00): 154, GPU recovery action changed from 0x0 (None) to 0x2 (GPU Reset Required)'
    diag = diagnose_xid('0000:1b:00', 154, line)
    assert diag.immediate_action == 'FOLLOW_XID_154'
    assert diag.recovery_hint == 'GPU Reset Required'
    assert diag.requires_gpu_reset_or_reboot is True


def test_xid_unknown_code():
    """未知 Xid 编号优雅降级，不崩溃。"""
    diag = diagnose_xid('0000:03:00', 9999)
    assert diag.code == 9999
    assert diag.category == 'unknown'
    assert diag.immediate_action == 'CHECK_XID_CATALOG'
    assert len(diag.actions) > 0


def run_all():
    tests = [
        test_compat_backward_newer_driver,
        test_compat_backward_exact_match,
        test_compat_minor_version_cuda13,
        test_compat_minor_version_r515_cuda118,
        test_compat_cross_major_without_pkg,
        test_compat_forward_matrix_non_monotonic,
        test_compat_r550_not_in_forward_matrix,
        test_compat_r550_cuda12_native_and_minor,
        test_xid_parse_authentic_formats,
        test_xid_catalog_actions,
        test_xid_13_and_31_app_workflow,
        test_xid_94_vs_95_and_79,
        test_xid_154_recovery_summary,
        test_xid_unknown_code,
    ]
    print('运行 GPU-09 驱动/CUDA 兼容与 Xid 测试...\n')
    for fn in tests:
        fn()
        print(f'✓ {fn.__name__}')
    print()
    print('=' * 50)
    print(f'全部 {len(tests)} 条测试通过 ✓')
    print('=' * 50)


if __name__ == '__main__':
    run_all()
