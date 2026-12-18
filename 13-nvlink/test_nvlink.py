"""13-nvlink CPU 测试（无需 GPU）。

测试 NVLink 1–6 代际规格（含 Rubin 3000 GB/s 双向同步自 common/specs.py）、
环形 all-reduce 公式与最慢跳短板效应、真实 nvidia-smi topo -m 符号矩阵解析、
以及真实 nccl-tests all_reduce_perf 合成样例的解析与验收判定。

运行方式：python3 test_nvlink.py  或  pytest test_nvlink.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', 'common'))

import sim_nvlink as nv
import sim_nccl_check as nc
from specs import GPUS


def test_nvlink_specs_match_common():
    assert nv.gpu_gbs('nvlink3') == GPUS['a100-sxm'].nvlink_gbs / 2 == 300.0
    assert nv.gpu_gbs('nvlink4') == GPUS['h100-sxm'].nvlink_gbs / 2 == 450.0
    assert nv.gpu_gbs('nvlink5') == GPUS['b200'].nvlink_gbs / 2 == 900.0
    # NVLink 6 (Vera Rubin): 3000 GB/s bidirectional -> 1500 GB/s per direction, 36 links (preliminary)
    assert nv.gpu_gbs('nvlink6') == GPUS['rubin'].nvlink_gbs / 2 == 1500.0
    assert nv.NVLINK_GENS['nvlink6']['links'] == 36
    assert nv.NVLINK_GENS['nvlink6']['prelim'] is True


def test_ring_allreduce_formula_and_slowest_hop():
    r_nv = nv.ring_allreduce(8, nv.gpu_gbs('nvlink4'), msg_size_bytes=1e9, alpha_us=0.0)
    # 零延迟极限下 busbw == 每方向链路带宽 B，algbw = B * n / (2(n-1))
    assert abs(r_nv['busbw_gbs'] - 450.0) < 1e-6
    assert abs(r_nv['algbw_gbs'] - 450.0 * 8 / 14) < 1e-6
    assert abs(r_nv['efficiency'] - 1.0) < 1e-6

    r_pcie = nv.ring_allreduce(8, nv.SLOW_HOPS['pcie5'], msg_size_bytes=1e9, alpha_us=0.0)
    assert abs(r_pcie['busbw_gbs'] - 63.015) < 1e-6
    assert r_nv['busbw_gbs'] / r_pcie['busbw_gbs'] > 7.0


def test_ring_allreduce_monotonicity():
    """固定最慢跳带宽时，随着卡数增大 algbw 向 B/2 单调下降，而 busbw 保持等于 B。"""
    algbw = {n: nv.ring_allreduce(n, 450.0)['algbw_gbs'] for n in (2, 4, 8, 16)}
    assert algbw[2] > algbw[4] > algbw[8] > algbw[16] > 225.0
    assert all(abs(nv.ring_allreduce(n, 450.0)['busbw_gbs'] - 450.0) < 1e-6 for n in (2, 4, 8, 16))


def test_ring_allreduce_latency_penalty():
    small = nv.ring_allreduce(8, 450.0, msg_size_bytes=8e6, alpha_us=5.0)
    large = nv.ring_allreduce(8, 450.0, msg_size_bytes=1e9, alpha_us=5.0)
    assert small['efficiency'] < large['efficiency'] < 1.0
    assert small['efficiency'] < 0.50
    assert large['efficiency'] > 0.95


def test_symbolic_topo_nvswitch_full():
    path = os.path.join(HERE, 'topo_sample_8gpu_nvswitch.txt')
    devices, matrix = nv.parse_topo_matrix(path)
    assert devices == [f'GPU{i}' for i in range(8)]
    off_diag = [matrix[i][j] for i in range(8) for j in range(8) if i != j]
    assert len(off_diag) == 56
    assert all(s == 'NV18' for s in off_diag)
    assert all(matrix[i][i] == 'X' for i in range(8))


def test_symbolic_topo_hybrid_split():
    path = os.path.join(HERE, 'topo_sample_8gpu_hybrid.txt')
    devices, matrix = nv.parse_topo_matrix(path)
    assert len(devices) == 8
    nv_pairs = sum(1 for i in range(8) for j in range(8) if i != j and nv.canonical_topo_level(matrix[i][j]) == 'NVL')
    sys_pairs = sum(1 for i in range(8) for j in range(8) if i != j and matrix[i][j] == 'SYS')
    # 两个 4 卡 NV18 岛：2 * (4 * 3) = 24 对 NVLink；跨岛 2 * 4 * 4 = 32 对 SYS
    assert nv_pairs == 24
    assert sys_pairs == 32


def test_nccl_parse_good_synthetic_fixture():
    path = os.path.join(HERE, 'nccl_test_h100_8gpu_good.log')
    cfg, rows = nc.parse_nccl_log_file(path)
    assert cfg['synthetic_fixture'] is True
    assert cfg['gpu_count'] == 8
    assert len(rows) == 4
    # 验证 8 卡环形比例 busbw ≈ algbw * 2*(8-1)/8 = algbw * 1.75
    for r in rows:
        assert abs(r['busbw'] - r['algbw'] * 1.75) < 0.05
    largest = max(rows, key=lambda r: r['size'])
    assert largest['size'] == 1024 ** 3
    status, eff = nc.judge_result(largest['busbw'], nc.EXPECTED_BUSBW[('nvlink4', 8)])
    assert status == 'PASS'
    assert 80.0 <= eff <= 90.0


def test_nccl_parse_hybrid_pcie_fallback_fails():
    good_path = os.path.join(HERE, 'nccl_test_h100_8gpu_good.log')
    bad_path = os.path.join(HERE, 'nccl_test_h100_8gpu_pcie_hybrid.log')
    _, good_rows = nc.parse_nccl_log_file(good_path)
    cfg, bad_rows = nc.parse_nccl_log_file(bad_path)
    assert cfg['synthetic_fixture'] is True
    assert cfg['gpu_count'] == 8
    largest_bad = max(bad_rows, key=lambda r: r['size'])
    largest_good = max(good_rows, key=lambda r: r['size'])
    status, eff = nc.judge_result(largest_bad['busbw'], nc.EXPECTED_BUSBW[('nvlink4', 8)])
    assert status == 'FAIL'
    assert eff < 15.0
    assert largest_good['busbw'] / largest_bad['busbw'] > 7.0


def test_expected_busbw_thresholds():
    for gen in ('nvlink3', 'nvlink4', 'nvlink5', 'nvlink6'):
        assert nc.EXPECTED_BUSBW[(gen, 8)] == nv.gpu_gbs(gen)
    assert nc.judge_result(360.0, 450.0)[0] == 'PASS'
    assert nc.judge_result(300.0, 450.0)[0] == 'WARN'
    assert nc.judge_result(200.0, 450.0)[0] == 'FAIL'


def main():
    tests = [
        test_nvlink_specs_match_common,
        test_ring_allreduce_formula_and_slowest_hop,
        test_ring_allreduce_monotonicity,
        test_ring_allreduce_latency_penalty,
        test_symbolic_topo_nvswitch_full,
        test_symbolic_topo_hybrid_split,
        test_nccl_parse_good_synthetic_fixture,
        test_nccl_parse_hybrid_pcie_fallback_fails,
        test_expected_busbw_thresholds,
    ]
    for fn in tests:
        fn()
    print(f'PASS ({len(tests)} tests)')


if __name__ == '__main__':
    main()
