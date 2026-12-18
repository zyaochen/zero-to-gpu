"""sim_memory.py 的单元测试。python3 test_memory.py 或 pytest test_memory.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sim_memory import (
    G80_THEORETICAL_GBS,
    HARRIS_REDUCE_STAGES,
    SECTOR_SIZE,
    SHARED_BANKS,
    WARP_THREADS,
    bank_conflicts,
    coalesce_sectors,
    coalesce_utilization,
    reduce_bandwidth_estimate,
    transpose_bandwidth_estimate,
)


def test_coalesce_continuous():
    """连续对齐读 32 个 float：128 字节，恰好 4 个 sector，利用率 100%。"""
    addresses = [i * 4 for i in range(32)]
    assert coalesce_sectors(addresses) == 4
    useful, transferred, util = coalesce_utilization('row', 128, 32, stride=1)
    assert useful == 128
    assert transferred == 128
    assert abs(util - 100.0) < 1e-6


def test_coalesce_misaligned_offset():
    """起点偏离 32B 边界 4 字节：跨 5 个 sector，利用率 128/160 = 80%。"""
    useful, transferred, util = coalesce_utilization('row', 128, 32, stride=1, offset_bytes=4)
    assert useful == 128
    assert transferred == 5 * SECTOR_SIZE
    assert abs(util - 80.0) < 1e-6


def test_coalesce_stride_2_and_aos_stride_4():
    """步长 2 -> 8 个 sector (50%)；AoS 4-float 结构体 (步长 4) -> 16 个 sector (25%)。"""
    u2, t2, util2 = coalesce_utilization('row', 128, 32, stride=2)
    assert t2 // SECTOR_SIZE == 8
    assert abs(util2 - 50.0) < 1e-6

    u4, t4, util4 = coalesce_utilization('row', 128, 32, stride=4)
    assert t4 // SECTOR_SIZE == 16
    assert abs(util4 - 25.0) < 1e-6


def test_coalesce_stride_8_and_col():
    """步长 >= 8 或按列读 (n=32)：32 线程各占 1 个 sector，恰好 32 个 sector，利用率 12.5%。"""
    for stride in [8, 16, 32]:
        addresses = [i * stride * 4 for i in range(32)]
        sectors = coalesce_sectors(addresses)
        assert sectors == 32, f'步长 {stride} 应为 32 个 sector，得到 {sectors}'

    useful, transferred, util = coalesce_utilization('col', 128, 32, stride=1)
    assert useful == 128
    assert transferred == 32 * SECTOR_SIZE == 1024
    assert abs(util - 12.5) < 1e-6


def test_coalesce_empty_and_broadcast():
    """边界：空地址返回 0；所有线程读同一地址（广播）仅占 1 个 sector。"""
    assert coalesce_sectors([]) == 0
    assert coalesce_sectors([64] * 32) == 1


def test_bank_conflicts_gcd_rule():
    """共享内存冲突路数 = gcd(stride, 32)；补一列 tile[32][33] 消冲突；步长 0 广播无冲突。"""
    expected = {
        0: 1,
        1: 1,
        2: 2,
        3: 1,
        4: 4,
        8: 8,
        16: 16,
        32: 32,
        33: 1,  # tile[32][33] padding
    }
    for stride, ways in expected.items():
        got = bank_conflicts(stride)
        assert got == ways, f'stride={stride}: 预期 {ways}，得 {got}'


def test_transpose_harris_m2050_and_k20c():
    """复现 Harris (2013) M2050 与 K20c 实测：naive < coalesced < no_bank_conflicts < copy。"""
    bw_naive, t_naive = transpose_bandwidth_estimate(4096, 4096, optimization='naive', gpu='m2050')
    bw_coal, t_coal = transpose_bandwidth_estimate(4096, 4096, optimization='coalesced', gpu='m2050')
    bw_nobc, t_nobc = transpose_bandwidth_estimate(4096, 4096, optimization='no_bank_conflicts', gpu='m2050')
    bw_copy, t_copy = transpose_bandwidth_estimate(4096, 4096, optimization='copy', gpu='m2050')

    assert bw_naive == 18.8
    assert bw_coal == 51.3
    assert bw_nobc == 99.5
    assert bw_copy == 105.2
    assert bw_naive < bw_coal < bw_nobc < bw_copy
    assert t_naive > t_coal > t_nobc > t_copy
    # 99.5 / 105.2 ≈ 94.6%
    assert abs(bw_nobc / bw_copy - 0.9458) < 0.002

    # K20c 实测
    k_naive, _ = transpose_bandwidth_estimate(4096, 4096, optimization='naive', gpu='k20c')
    k_coal, _ = transpose_bandwidth_estimate(4096, 4096, optimization='coalesced', gpu='k20c')
    k_nobc, _ = transpose_bandwidth_estimate(4096, 4096, optimization='no_bank_conflicts', gpu='k20c')
    assert (k_naive, k_coal, k_nobc) == (55.3, 97.6, 144.3)

    # 总流量 = 2 * M * N * 4 字节（读写合计）
    expected_t_nobc_us = (2 * 4096 * 4096 * 4) / (99.5 * 1e9) * 1e6
    assert abs(t_nobc - expected_t_nobc_us) < 1e-6


def test_transpose_h100_units():
    """H100 模型估算单位必须为 GB/s（~2850 GB/s 量级），不可错用 TB/s 数值当 GB/s。"""
    bw_naive, _ = transpose_bandwidth_estimate(4096, 4096, optimization='naive', gpu='h100-sxm')
    bw_coal, _ = transpose_bandwidth_estimate(4096, 4096, optimization='coalesced', gpu='h100-sxm')
    bw_nobc, _ = transpose_bandwidth_estimate(4096, 4096, optimization='no_bank_conflicts', gpu='h100-sxm')
    assert 500 < bw_naive < 600
    assert 1400 < bw_coal < 1550
    assert 2800 < bw_nobc < 2950
    assert bw_naive < bw_coal < bw_nobc


def test_reduce_harris_7_stages_monotonic():
    """Harris (2007) G80 七步归约：带宽严格递增（2.083 -> 62.671 GB/s），耗时严格递减（8.054 -> 0.268 ms）。"""
    n = 4 * 1024 * 1024  # 4M int32
    prev_bw = 0.0
    prev_t = float('inf')

    for key, _, expected_bw in HARRIS_REDUCE_STAGES:
        bw, time_us = reduce_bandwidth_estimate(n, dtype='fp32', level=key, gpu='g80')
        assert abs(bw - expected_bw) < 1e-6
        assert bw > prev_bw, f'{key} 带宽应严格大于前一步：{bw} <= {prev_bw}'
        assert time_us < prev_t, f'{key} 耗时应严格小于前一步：{time_us} >= {prev_t}'
        prev_bw = bw
        prev_t = time_us

    # 验证首尾耗时与累计加速比（4M int32 = 16 MiB）
    bw1, t1_us = reduce_bandwidth_estimate(n, dtype='fp32', level='stage1', gpu='g80')
    bw7, t7_us = reduce_bandwidth_estimate(n, dtype='fp32', level='stage7', gpu='g80')
    assert abs(t1_us / 1000.0 - 8.054) < 0.01
    assert abs(t7_us / 1000.0 - 0.268) < 0.005
    assert abs(bw7 / G80_THEORETICAL_GBS - 0.7254) < 0.002
    assert 29.9 < bw7 / bw1 < 30.2


def test_reduce_dtype_size_and_h100_scaling():
    """FP32 数据量是 BF16 的 2 倍，同带宽下耗时精确为 2 倍；H100 缩放单位为 GB/s。"""
    bw_bf16, t_bf16 = reduce_bandwidth_estimate(4194304, 'bf16', 'stage7', gpu='h100-sxm')
    bw_fp32, t_fp32 = reduce_bandwidth_estimate(4194304, 'fp32', 'stage7', gpu='h100-sxm')
    assert bw_bf16 == bw_fp32
    assert 2300 < bw_fp32 < 2500  # 3350 * 0.7254 ≈ 2430 GB/s
    assert abs(t_fp32 / t_bf16 - 2.0) < 1e-6


def test_hardware_constants():
    """硬件常量：sector 32B，共享内存 32 banks，warp 32 线程。"""
    assert SECTOR_SIZE == 32
    assert SHARED_BANKS == 32
    assert WARP_THREADS == 32


if __name__ == '__main__':
    fails = 0
    for k, v in list(globals().items()):
        if k.startswith('test_'):
            try:
                v()
                print('ok  ', k)
            except AssertionError as e:
                fails += 1
                print('FAIL', k, e)
    sys.exit(fails)
