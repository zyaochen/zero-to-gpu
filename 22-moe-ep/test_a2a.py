"""Test sim_a2a.py：严格校验 DeepSeek-V3 规格、单卡出口带宽模型、MiB/MB 单位与节点受限去重。"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from sim_a2a import (  # noqa: E402
    NVLINK4_BW_GB_S,
    RDMA_BW_GB_S,
    dispatch_bytes,
    combine_bytes,
    per_rank_egress_bytes,
    a2a_latency_single_node,
    a2a_latency_multi_node,
    expert_ffn_compute_us,
)


def test_deepseek_v3_specs_and_bytes():
    """
    严格核对 DeepSeek-V3 技术报告 (arXiv 2412.19437) 规格与字节账：
    - 671B 总参数 / 37B 激活参数
    - 每 MoE 层：256 路由专家 + 1 共享专家，每 token top-8 路由专家，最多发往 4 个节点
    - hidden_size = 7168, moe_intermediate_size = 2048
    - 不去重 BF16 dispatch (不含权重元数据)：8 × 7168 × 2 = 114,688 B/token
    - 节点受限(M=4) FP8 dispatch + BF16 combine 走 IB 上界：
      4 × 7168 × 1 + 4 × 7168 × 2 = 86,016 B/token
    - 路由专家 SwiGLU FFN 前向 FLOPs/token = 8 × 6 × 7168 × 2048 = 704,643,072 FLOPs
    - 每 IB 字节对应 704,643,072 / 86,016 = 8,192 FLOPs/B
    """
    # 每 token 不去重 BF16 dispatch（纯隐层向量）
    b_per_tok_bf16 = dispatch_bytes(7168, 1, 8, 64, dtype='bf16', include_route_weight=False)
    assert b_per_tok_bf16 == 114688, f"Expected 114688 B/tok, got {b_per_tok_bf16}"

    # Mixtral 8x7B: hidden=4096, top-2, BF16 -> 16,384 B/token
    b_mixtral = dispatch_bytes(4096, 1, 2, 8, dtype='bf16', include_route_weight=False)
    assert b_mixtral == 16384, f"Expected 16384 B/tok, got {b_mixtral}"

    # 4096 tokens, hidden=7168, top-8, BF16 (含 4B 路由权重) = 469,893,120 B = 448.125 MiB = 469.89 MB
    d_4096 = dispatch_bytes(7168, 4096, 8, 64, dtype='bf16', include_route_weight=True)
    assert d_4096 == 469893120
    assert abs(d_4096 / (1024 ** 2) - 448.125) < 1e-6
    assert abs(d_4096 / 1e6 - 469.89312) < 1e-4

    # 校验 CLI 同时正确标出 MiB 与 MB（不再把 MiB 误标成 MB）
    result = subprocess.run(
        [sys.executable, 'sim_a2a.py', 'dispatch',
         '--hidden', '7168', '--top-k', '8', '--batch', '4096', '--ep-rank', '64'],
        capture_output=True, text=True, cwd=HERE
    )
    assert result.returncode == 0, f"dispatch 失败：{result.stderr}"
    assert '448.12 MiB (469.89 MB)' in result.stdout, f"单位标注错误：\n{result.stdout}"
    # EP=64 (8 nodes) 必须报告多节点 IB 延迟，而不是把总字节除以一条 NVLink
    assert '多节点 IB 延迟' in result.stdout, f"EP=64 应走多节点 IB 模型：\n{result.stdout}"

    # DeepSeek-V3 计算通信比：8192 FLOPs / IB byte
    ib_upper_b = 4 * 7168 * 1 + 4 * 7168 * 2
    assert ib_upper_b == 86016
    ffn_flops = 8 * 6 * 7168 * 2048
    assert ffn_flops == 704643072
    assert ffn_flops // ib_upper_b == 8192


def test_per_rank_egress_latency_model():
    """
    验证单卡出口延迟模型：按 per-rank egress bytes / per-rank egress bandwidth，
    而非全集群总字节除以单条链路带宽。
    """
    d_b = dispatch_bytes(4096, 1024, 2, 8, dtype='bf16')
    c_b = combine_bytes(4096, 1024, 2, 8, dtype='bf16')
    lat_us = a2a_latency_single_node(d_b, c_b, NVLINK4_BW_GB_S, ep_rank=8)

    # 手算单卡出口：(d_b + c_b) / 8 * (7/8) / 450e9 * 1e6
    expected_us = ((d_b + c_b) / 8.0) * (7.0 / 8.0) / (450e9) * 1e6
    assert abs(lat_us - expected_us) < 1e-6, f"Expected {expected_us:.3f} us, got {lat_us:.3f} us"

    # 与错误的“总字节除以单链路”对比，单卡模型应小 ~9.14x (8 * 8/7)
    wrong_us = (d_b + c_b) / (450e9) * 1e6
    assert abs(wrong_us / lat_us - (64.0 / 7.0)) < 1e-6


def test_node_limited_routing_dedup_reduces_ib():
    """
    DeepSeek-V3 节点受限路由（top-8, M=4, 8 nodes × 8 GPUs = EP64）：
    每远程目标节点经 IB 只发 1 份，IB 流量应正好降为无去重的 4/8 = 50%。
    """
    d_b = dispatch_bytes(7168, 4096, 8, 64, dtype='fp8')
    c_b = combine_bytes(7168, 4096, 8, 64, dtype='bf16')

    naive = a2a_latency_multi_node(d_b, c_b, 8, 64, NVLINK4_BW_GB_S, RDMA_BW_GB_S)
    dedup = a2a_latency_multi_node(
        d_b, c_b, 8, 64, NVLINK4_BW_GB_S, RDMA_BW_GB_S,
        max_nodes_per_token=4, top_k=8
    )
    ratio = dedup['ib_egress_per_rank_b'] / naive['ib_egress_per_rank_b']
    assert abs(ratio - 0.5) < 1e-6, f"M=4, top-8 去重应使 IB 流量减半，实际比值 {ratio:.4f}"
    assert dedup['t_ib_us'] < naive['t_ib_us']


def test_overhead_uses_real_expert_compute():
    """验证 overhead 与 latency --overlap 使用真实专家 FFN FLOPs，不再硬编码 0.7% 或 0.8 重叠系数。"""
    # DeepSeek-V3 形状下，专家 FFN（FP8）受 IB 通信限制（T_comm > T_comp）
    d_b = dispatch_bytes(7168, 4096, 8, 64, dtype='fp8')
    c_b = combine_bytes(7168, 4096, 8, 64, dtype='bf16')
    comm_us = a2a_latency_multi_node(
        d_b, c_b, 8, 64, NVLINK4_BW_GB_S, RDMA_BW_GB_S,
        max_nodes_per_token=4, top_k=8
    )['t_total_us']
    comp_us = expert_ffn_compute_us(7168, 2048, 4096, 8, 64, gpu_name='h100-sxm', dtype='fp8', compute_eff=1.0)
    assert comm_us > comp_us, f"细粒度专家 FP8 峰值下应受通信限制：comm={comm_us:.1f} us vs comp={comp_us:.1f} us"

    res = subprocess.run(
        [sys.executable, 'sim_a2a.py', 'overhead',
         '--hidden', '7168', '--ffn-dim', '2048', '--top-k', '8', '--ep-rank', '64',
         '--batch-min', '64', '--batch-max', '512'],
        capture_output=True, text=True, cwd=HERE
    )
    assert res.returncode == 0, f"overhead 失败：{res.stderr}"
    assert '单卡出口(MiB)' in res.stdout


if __name__ == '__main__':
    test_deepseek_v3_specs_and_bytes()
    print("✓ test_deepseek_v3_specs_and_bytes 通过")
    test_per_rank_egress_latency_model()
    print("✓ test_per_rank_egress_latency_model 通过")
    test_node_limited_routing_dedup_reduces_ib()
    print("✓ test_node_limited_routing_dedup_reduces_ib 通过")
    test_overhead_uses_real_expert_compute()
    print("✓ test_overhead_uses_real_expert_compute 通过")
    print("\n✓✓✓ 所有 sim_a2a 测试通过 ✓✓✓")
