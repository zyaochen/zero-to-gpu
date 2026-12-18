"""单元测试：PCIe 编码/TLP 解析带宽模型与 nvidia-smi topo -m 符号拓扑解析。对应 GPU-11。

验证要点：
  1. PCIe Gen3 / Gen4 / Gen5 均采用 128b/130b（非 8b/10b！），每方向编码后峰值：
     Gen3 x16 = 15.754 GB/s，Gen4 x16 = 31.508 GB/s，Gen5 x16 = 63.015 GB/s。
  2. PCIe Gen6 采用 PAM4 FLIT（236B TLP / 256B），单向远高于 Gen5。
  3. 解析 TLP 载荷效率 MPS/(MPS+H) 与 DLLP 开销的单调性及物理上限。
  4. 真实 nvidia-smi topo -m 符号排序（NV# < PIX < PXB < PHB < NODE < SYS）与解析。
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import sim_pcie_bw
import sim_topo


def test_pcie_encoding_schemes():
    """Gen3/Gen4/Gen5 全部使用 128b/130b（~98.46%），绝非 8b/10b；Gen6 使用 PAM4 FLIT。"""
    expected_128_130 = 128 / 130
    for gen in ('gen3', 'gen4', 'gen5'):
        spec = sim_pcie_bw.PCIE_SPECS[gen]
        assert spec['encoding'] == '128b/130b', f'{gen} 应使用 128b/130b，得 {spec["encoding"]}'
        assert abs(spec['encoding_eff'] - expected_128_130) < 1e-9

    gen6 = sim_pcie_bw.PCIE_SPECS['gen6']
    assert 'FLIT' in gen6['encoding']
    assert abs(gen6['encoding_eff'] - 236 / 256) < 1e-9


def test_pcie_encoded_single_direction_peaks():
    """核对 GPU-11 第 1 章公开规格表（每方向、已扣编码）。"""
    assert abs(sim_pcie_bw.peak_bw_single('gen3', 16) - 15.754) < 0.01
    assert abs(sim_pcie_bw.peak_bw_single('gen4', 16) - 31.508) < 0.01
    assert abs(sim_pcie_bw.peak_bw_single('gen5', 16) - 63.015) < 0.01
    assert abs(sim_pcie_bw.peak_bw_single('gen6', 16) - 118.0) < 0.01

    # 双向等于 2 倍单向
    assert abs(sim_pcie_bw.peak_bw('gen5', 16) - 2 * sim_pcie_bw.peak_bw_single('gen5', 16)) < 1e-9


def test_tlp_payload_efficiency_and_effective_bw():
    """解析 TLP 载荷比 MPS/(MPS+24) 随 MPS 单调递增，且有效带宽严格低于编码后峰值。"""
    eff64 = sim_pcie_bw.tlp_payload_efficiency('gen5', 64)
    eff256 = sim_pcie_bw.tlp_payload_efficiency('gen5', 256)
    eff512 = sim_pcie_bw.tlp_payload_efficiency('gen5', 512)
    assert abs(eff256 - 256 / 280) < 1e-9
    assert eff64 < eff256 < eff512 < 1.0

    # Gen5 x16 MPS=256B, DLLP=9%: 63.015 * (256/280) * 0.91 ≈ 52.43 GB/s
    h2d_g5 = sim_pcie_bw.h2d_effective_bw('gen5', 16, mps=256)
    assert 50.0 < h2d_g5 < 55.0, f'Gen5 x16 有效载荷上限应约 52.4 GB/s，得 {h2d_g5:.2f}'

    # Gen4 x16 使用 128b/130b 后约为 Gen5 的一半（~26.2 GB/s，而非旧版错用 8b/10b 算出的 19.1 GB/s）
    h2d_g4 = sim_pcie_bw.h2d_effective_bw('gen4', 16, mps=256)
    assert abs(h2d_g5 / h2d_g4 - 2.0) < 1e-9, 'Gen5 相对 Gen4 同编码下应严格翻倍'
    assert 25.0 < h2d_g4 < 28.0


def test_bandwidth_monotonicity():
    """代际单调性（Gen6 > Gen5 > Gen4 > Gen3）与宽度单调性（x16 > x8 > x4 > x1）。"""
    peaks = [sim_pcie_bw.peak_bw_single(g, 16) for g in ('gen3', 'gen4', 'gen5', 'gen6')]
    assert peaks[0] < peaks[1] < peaks[2] < peaks[3]

    for gen in ('gen3', 'gen4', 'gen5', 'gen6'):
        w_peaks = [sim_pcie_bw.peak_bw_single(gen, w) for w in (1, 2, 4, 8, 16)]
        assert w_peaks == sorted(w_peaks) and w_peaks[0] < w_peaks[-1]
        for w in (1, 4, 8, 16):
            assert sim_pcie_bw.h2d_effective_bw(gen, w) < sim_pcie_bw.peak_bw_single(gen, w)


def test_pageable_analytical_model():
    """可分页内存带宽受制于主机 memcpy 与 PCIe 链路，始终 <= pinned 带宽。"""
    pinned = sim_pcie_bw.h2d_effective_bw('gen5', 16, mps=256)
    pipe = sim_pcie_bw.pageable_h2d_analytical_bw(pinned, host_memcpy_gbs=30.0, pipelined=True)
    serial = sim_pcie_bw.pageable_h2d_analytical_bw(pinned, host_memcpy_gbs=30.0, pipelined=False)
    assert serial < pipe <= pinned


def test_topo_symbol_order_and_nccl_levels():
    """符号排序：NV# < PIX < PXB < PHB < NODE < SYS，并核对 NCCL_P2P_LEVEL 判定。"""
    ranks = [sim_topo.symbol_rank(s) for s in ('NV18', 'PIX', 'PXB', 'PHB', 'NODE', 'SYS')]
    assert ranks == [0, 1, 2, 3, 4, 5]

    assert sim_topo.is_within_level('NV18', 'NVL') is True
    assert sim_topo.is_within_level('PIX', 'NVL') is False
    assert sim_topo.is_within_level('PIX', 'PXB') is True
    assert sim_topo.is_within_level('PXB', 'PXB') is True
    assert sim_topo.is_within_level('PHB', 'PXB') is False
    assert sim_topo.is_within_level('SYS', 'SYS') is True
    assert sim_topo.is_within_level('NV18', 'LOC') is False


def test_topo_parse_dgx_h100_and_pcie_samples():
    """解析真实符号格式矩阵（含 NIC 列、CPU/NUMA 亲和列与 Legend）。"""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False, encoding='utf-8') as f:
        f.write(sim_topo.sample_dgx_h100())
        fname = f.name
    try:
        devices, matrix = sim_topo.parse_topo_matrix(fname)
        assert len(devices) == 12  # 8 GPU + 4 NIC
        assert len(matrix) == 12 and all(len(r) == 12 for r in matrix)
        # DGX H100 所有 GPU 之间都是 NV18（不是 PCIe！）
        for i in range(8):
            for j in range(8):
                expected = 'X' if i == j else 'NV18'
                assert matrix[i][j] == expected, f'DGX H100 GPU{i}-GPU{j} 应为 {expected}，得 {matrix[i][j]}'
        # GPU0 与 NIC0 为 PIX，与 NIC2 为 SYS
        assert matrix[0][8] == 'PIX'
        assert matrix[0][10] == 'SYS'
    finally:
        os.unlink(fname)

    with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False, encoding='utf-8') as f:
        f.write(sim_topo.sample_pcie_dual_socket())
        fname2 = f.name
    try:
        devs2, mat2 = sim_topo.parse_topo_matrix(fname2)
        assert len(devs2) == 8
        assert mat2[0][1] == 'PIX'
        assert mat2[0][2] == 'PXB'
        assert mat2[0][3] == 'PHB'
        assert mat2[0][4] == 'SYS'
    finally:
        os.unlink(fname2)


def run_all():
    tests = [
        test_pcie_encoding_schemes,
        test_pcie_encoded_single_direction_peaks,
        test_tlp_payload_efficiency_and_effective_bw,
        test_bandwidth_monotonicity,
        test_pageable_analytical_model,
        test_topo_symbol_order_and_nccl_levels,
        test_topo_parse_dgx_h100_and_pcie_samples,
    ]
    print('运行 GPU-11 PCIe 与符号拓扑测试...\n')
    for fn in tests:
        fn()
        print(f'✓ {fn.__name__}')
    print()
    print('=' * 50)
    print(f'全部 {len(tests)} 条测试通过 ✓')
    print('=' * 50)


if __name__ == '__main__':
    run_all()
