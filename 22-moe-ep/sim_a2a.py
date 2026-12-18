"""All-to-All 通信量与延迟：MoE 调度和专家并行的通信账（CPU）。对应 GPU-22 第 2 至 5 章。

核心物理口径：
  - batch (num_tokens) 为整个 EP 组所有 rank 合计的 token 数，每 rank 持有 batch / ep_rank 个 token。
  - 全集群 dispatch 字节 = num_tokens × top_k × (hidden × dtype_bytes + 4)（+4 为 FP32 路由权重）。
  - 单卡出口（per-rank egress）字节：
      * 单节点（ep_rank <= gpus_per_node）：每卡经 NVLink 发出 (total / ep_rank) × (ep_rank - 1) / ep_rank，
        除以单卡 NVLink 单向带宽（H100 = 450 GB/s）。
      * 多节点（未做节点去重）：每卡经 IB 发出 (total / ep_rank) × (num_nodes - 1) / num_nodes，
        经机内 NVLink 发出 (total / ep_rank) × (gpus_per_node - 1) / ep_rank。
      * DeepSeek-V3 节点受限路由（max_nodes_per_token = M）：每个 token 发往同一目标节点的多个专家时，
        经 IB 只发 1 份（去重），到目标节点后再经 NVLink 转发；combine 先在节点内累加再经 IB 发回。
  - 单位严格区分：除以 1024^2 标 MiB，除以 10^6 标 MB。
  - 计算通信比：专家 SwiGLU FFN 前向每 token 每专家 = 6 × hidden × ffn_dim FLOPs，
    重叠下限为 max(T_comm, T_compute)（不再使用无出处的固定重叠系数）。

子命令：
  dispatch   计算集群总字节与单卡出口字节（MiB / MB）及正确单卡链路延迟
  overhead   按真实专家 FFN FLOPs 与每卡通信时间扫 batch，计算通信/计算占比
  noderoute  对比无去重 vs DeepSeek-V3 节点受限去重路由的 IB/NVLink 单卡流量与延迟
  latency    按单节点/多节点单卡出口模型估延迟，可选与真实专家计算重叠分析
"""
import argparse
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))
from specs import GPUS, get  # noqa: E402

# 单卡单向出口带宽（GB/s，十进制 10^9 B/s）
# H100 SXM NVLink 4 双向 900 GB/s -> 单向 450 GB/s；ConnectX-7 400 Gb/s IB -> 50 GB/s
NVLINK4_BW_GB_S = 450.0
RDMA_BW_GB_S = 50.0

DTYPE_BYTES = {'bf16': 2.0, 'fp8': 1.0, 'fp4': 0.5}


def dispatch_bytes(hidden, num_tokens, top_k, ep_rank, dtype='bf16', include_route_weight=True):
    """计算全集群（所有 EP rank 合计）不去重时的 dispatch 字节数。"""
    elem_bytes = DTYPE_BYTES[dtype]
    weight_b = 4 if include_route_weight else 0
    return num_tokens * top_k * (elem_bytes * hidden + weight_b)


def combine_bytes(hidden, num_tokens, top_k, ep_rank, dtype='bf16', include_route_weight=True):
    """计算全集群（所有 EP rank 合计）不去重时的 combine 字节数。"""
    elem_bytes = DTYPE_BYTES[dtype]
    weight_b = 4 if include_route_weight else 0
    return num_tokens * top_k * (elem_bytes * hidden + weight_b)


def per_rank_egress_bytes(total_bytes, ep_rank):
    """单卡出口字节数：所有 rank 并行发送，且本地 1/ep_rank 不走外部链路。"""
    if ep_rank <= 1:
        return 0.0
    return (float(total_bytes) / ep_rank) * ((ep_rank - 1.0) / ep_rank)


def a2a_latency_single_node(dispatch_b, combine_b, bw_gb_s, ep_rank):
    """单节点内 all-to-all（NVLink）延迟（微秒）：单卡出口字节 / 单卡出口带宽。"""
    if ep_rank <= 1 or bw_gb_s <= 0:
        return 0.0
    egress_b = per_rank_egress_bytes(dispatch_b + combine_b, ep_rank)
    return (egress_b / (bw_gb_s * 1e9)) * 1e6


def a2a_latency_multi_node(
    dispatch_b,
    combine_b,
    gpus_per_node,
    ep_rank,
    nvlink_bw=NVLINK4_BW_GB_S,
    rdma_bw=RDMA_BW_GB_S,
    max_nodes_per_token=None,
    top_k=None,
):
    """多节点 all-to-all 延迟（微秒），按单卡出口字节除以单卡链路带宽计算。

    - 无节点去重（max_nodes_per_token=None）：
        单卡经 IB 发出 (total / ep_rank) * (num_nodes - 1) / num_nodes；
        单卡经机内 NVLink 发出 (total / ep_rank) * (gpus_per_node - 1) / ep_rank。
    - DeepSeek-V3 节点受限去重（max_nodes_per_token=M，需给 top_k）：
        每 token 最多触达 M_eff = min(M, num_nodes) 个节点，在每个远程目标节点上经 IB 只发 1 份，
        IB 单卡流量相对未去重缩小 min(M_eff, top_k) / top_k 倍；
        到达目标节点后再经 NVLink 转发给该节点内的目标专家。

    返回字典：t_total_us, t_dispatch_us, t_combine_us, t_ib_us, t_nvlink_us,
              ib_egress_per_rank_b, nvlink_egress_per_rank_b。
    """
    num_nodes = max(1, (ep_rank + gpus_per_node - 1) // gpus_per_node)
    if num_nodes <= 1:
        t_d = (per_rank_egress_bytes(dispatch_b, ep_rank) / (nvlink_bw * 1e9)) * 1e6
        t_c = (per_rank_egress_bytes(combine_b, ep_rank) / (nvlink_bw * 1e9)) * 1e6
        nv_b = per_rank_egress_bytes(dispatch_b + combine_b, ep_rank)
        return {
            't_total_us': t_d + t_c,
            't_dispatch_us': t_d,
            't_combine_us': t_c,
            't_ib_us': 0.0,
            't_nvlink_us': t_d + t_c,
            'ib_egress_per_rank_b': 0.0,
            'nvlink_egress_per_rank_b': nv_b,
        }

    per_rank_d = float(dispatch_b) / ep_rank
    per_rank_c = float(combine_b) / ep_rank

    remote_node_frac = (num_nodes - 1.0) / num_nodes
    local_node_other_gpu_frac = (min(gpus_per_node, ep_rank) - 1.0) / ep_rank

    if max_nodes_per_token is not None and top_k is not None and top_k > 0:
        m_eff = min(max_nodes_per_token, num_nodes)
        # 每 token 期望触达 m_eff * (num_nodes - 1)/num_nodes 个远程节点，每远程节点经 IB 只发 1 份
        ib_dedup_scale = min(float(m_eff), float(top_k)) / float(top_k)
        ib_d = per_rank_d * remote_node_frac * ib_dedup_scale
        ib_c = per_rank_c * remote_node_frac * ib_dedup_scale
        # 到达目标节点后经机内 NVLink 分发给该节点内的目标专家（近似按全部非本地份走 NVLink 转发）
        nv_d = per_rank_d * ((ep_rank - 1.0) / ep_rank)
        nv_c = per_rank_c * ((ep_rank - 1.0) / ep_rank)
    else:
        ib_d = per_rank_d * remote_node_frac
        ib_c = per_rank_c * remote_node_frac
        nv_d = per_rank_d * local_node_other_gpu_frac
        nv_c = per_rank_c * local_node_other_gpu_frac

    t_ib_d = (ib_d / (rdma_bw * 1e9)) * 1e6
    t_ib_c = (ib_c / (rdma_bw * 1e9)) * 1e6
    t_nv_d = (nv_d / (nvlink_bw * 1e9)) * 1e6
    t_nv_c = (nv_c / (nvlink_bw * 1e9)) * 1e6

    # 流水转发时 IB 与机内 NVLink 可并行：每阶段取较慢链路
    t_dispatch = max(t_ib_d, t_nv_d)
    t_combine = max(t_ib_c, t_nv_c)

    return {
        't_total_us': t_dispatch + t_combine,
        't_dispatch_us': t_dispatch,
        't_combine_us': t_combine,
        't_ib_us': t_ib_d + t_ib_c,
        't_nvlink_us': t_nv_d + t_nv_c,
        'ib_egress_per_rank_b': ib_d + ib_c,
        'nvlink_egress_per_rank_b': nv_d + nv_c,
    }


def expert_ffn_compute_us(hidden, ffn_dim, num_tokens, top_k, ep_rank, gpu_name='h100-sxm',
                          dtype='bf16', compute_eff=0.5):
    """估算单卡上路由专家 SwiGLU FFN 前向计算时间（微秒）。

    SwiGLU 有 gate/up/down 三个 hidden × ffn_dim 矩阵：
      FLOPs / token / expert = 2 × 3 × hidden × ffn_dim = 6 × hidden × ffn_dim
    DeepSeek-V3 (hidden=7168, ffn_dim=2048, top_k=8):
      8 × 6 × 7168 × 2048 = 704,643,072 FLOPs/token
    """
    gpu = get(gpu_name)
    peak_tflops = gpu.fp8_tflops if (dtype == 'fp8' and gpu.fp8_tflops > 0) else gpu.bf16_tflops
    tokens_per_rank = float(num_tokens) / max(1, ep_rank)
    flops_per_rank = tokens_per_rank * top_k * 6.0 * hidden * ffn_dim
    return (flops_per_rank / (peak_tflops * 1e12 * compute_eff)) * 1e6


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest='cmd')

    # dispatch 子命令
    dispatch_p = subparsers.add_parser('dispatch', help='计算 dispatch/combine 字节与单卡延迟')
    dispatch_p.add_argument('--hidden', type=int, default=4096, help='隐层宽度')
    dispatch_p.add_argument('--top-k', type=int, default=2, help='每 token 激活专家数')
    dispatch_p.add_argument('--ep-rank', type=int, default=8, help='EP rank 总数')
    dispatch_p.add_argument('--gpus-per-node', type=int, default=8, help='每节点 GPU 数')
    dispatch_p.add_argument('--batch', type=int, default=32, help='EP 组总 token 数')
    dispatch_p.add_argument('--dtype', choices=['bf16', 'fp8', 'fp4'], default='bf16', help='数据类型')

    # overhead 子命令
    overhead_p = subparsers.add_parser('overhead', help='按真实专家 FFN FLOPs 扫 batch 看通信占比')
    overhead_p.add_argument('--hidden', type=int, default=7168)
    overhead_p.add_argument('--ffn-dim', type=int, default=2048, help='单专家 SwiGLU 中间维（DeepSeek-V3=2048）')
    overhead_p.add_argument('--batch-min', type=int, default=64)
    overhead_p.add_argument('--batch-max', type=int, default=4096)
    overhead_p.add_argument('--top-k', type=int, default=8)
    overhead_p.add_argument('--ep-rank', type=int, default=64)
    overhead_p.add_argument('--gpus-per-node', type=int, default=8)
    overhead_p.add_argument('--dtype', choices=['bf16', 'fp8'], default='fp8')
    overhead_p.add_argument('--compute-eff', type=float, default=0.5, help='专家 GEMM 算力利用率')
    overhead_p.add_argument('--gpu', default='h100-sxm', help='GPU 规格')

    # noderoute 子命令（DeepSeek-V3 节点受限路由）
    noderoute_p = subparsers.add_parser('noderoute', help='对比无去重 vs DeepSeek-V3 节点受限去重路由')
    noderoute_p.add_argument('--hidden', type=int, default=7168)
    noderoute_p.add_argument('--top-k', type=int, default=8)
    noderoute_p.add_argument('--batch', type=int, default=4096)
    noderoute_p.add_argument('--gpus-per-node', type=int, default=8)
    noderoute_p.add_argument('--num-nodes', type=int, default=8)
    noderoute_p.add_argument('--max-nodes-per-token', type=int, default=4, help='DeepSeek-V3 节点受限 M')
    noderoute_p.add_argument('--dispatch-dtype', choices=['bf16', 'fp8'], default='fp8')
    noderoute_p.add_argument('--combine-dtype', choices=['bf16', 'fp8'], default='bf16')

    # latency 子命令
    latency_p = subparsers.add_parser('latency', help='估单卡出口延迟与计算重叠下限')
    latency_p.add_argument('--hidden', type=int, default=4096)
    latency_p.add_argument('--ffn-dim', type=int, default=2048)
    latency_p.add_argument('--top-k', type=int, default=2)
    latency_p.add_argument('--ep-rank', type=int, default=8)
    latency_p.add_argument('--batch', type=int, default=32)
    latency_p.add_argument('--dtype', choices=['bf16', 'fp8'], default='bf16')
    latency_p.add_argument('--overlap', action='store_true', help='按 max(T_comm, T_compute) 估计理想重叠下限')
    latency_p.add_argument('--gpus-per-node', type=int, default=8)
    latency_p.add_argument('--gpu', default='h100-sxm')

    args = parser.parse_args()
    if args.cmd is None:
        parser.print_help()
        return

    if args.cmd == 'dispatch':
        dispatch_b = dispatch_bytes(args.hidden, args.batch, args.top_k, args.ep_rank, args.dtype)
        combine_b = combine_bytes(args.hidden, args.batch, args.top_k, args.ep_rank, args.dtype)
        per_rank_d = per_rank_egress_bytes(dispatch_b, args.ep_rank)
        per_rank_c = per_rank_egress_bytes(combine_b, args.ep_rank)
        num_nodes = max(1, (args.ep_rank + args.gpus_per_node - 1) // args.gpus_per_node)

        print(f"{'指标':<24} {'数值':<32}")
        print("-" * 56)
        print(f"{'hidden':<24} {args.hidden}")
        print(f"{'top-k':<24} {args.top_k}")
        print(f"{'batch tokens (全 EP 组)':<24} {args.batch}")
        print(f"{'EP rank 数 / 节点数':<24} {args.ep_rank} / {num_nodes}")
        print(f"{'dtype':<24} {args.dtype}")
        print("-" * 56)
        print(f"{'dispatch 集群总字节':<24} {dispatch_b / (1024**2):.2f} MiB ({dispatch_b / 1e6:.2f} MB)")
        print(f"{'combine 集群总字节':<24} {combine_b / (1024**2):.2f} MiB ({combine_b / 1e6:.2f} MB)")
        print(f"{'dispatch 单卡出口':<24} {per_rank_d / (1024**2):.3f} MiB ({per_rank_d / 1e6:.3f} MB)")
        print(f"{'combine 单卡出口':<24} {per_rank_c / (1024**2):.3f} MiB ({per_rank_c / 1e6:.3f} MB)")
        print("-" * 56)
        if num_nodes == 1:
            lat = a2a_latency_single_node(dispatch_b, combine_b, NVLINK4_BW_GB_S, args.ep_rank)
            print(f"{'单节点 NVLink4 延迟':<24} {lat:.2f} us (单卡 450 GB/s)")
        else:
            res = a2a_latency_multi_node(dispatch_b, combine_b, args.gpus_per_node, args.ep_rank)
            print(f"{'多节点 IB 延迟':<24} {res['t_ib_us']:.2f} us (单卡 50 GB/s)")
            print(f"{'多节点 NVLink4 延迟':<24} {res['t_nvlink_us']:.2f} us (单卡 450 GB/s)")
            print(f"{'总延迟（流水并行）':<24} {res['t_total_us']:.2f} us")

    elif args.cmd == 'overhead':
        num_nodes = max(1, (args.ep_rank + args.gpus_per_node - 1) // args.gpus_per_node)
        print(f"配置：hidden={args.hidden}, ffn_dim={args.ffn_dim}, top_k={args.top_k}, "
              f"EP={args.ep_rank} ({num_nodes} 节点), dtype={args.dtype.upper()}, gpu={args.gpu}")
        print(f"{'batch':>8} {'单卡出口(MiB)':>14} {'通信(us)':>12} {'专家算(us)':>12} {'通信占比%':>11}")
        print("-" * 62)

        step = max(1, (args.batch_max - args.batch_min) // 8)
        for batch in range(args.batch_min, args.batch_max + 1, step):
            d_b = dispatch_bytes(args.hidden, batch, args.top_k, args.ep_rank, args.dtype)
            c_b = combine_bytes(args.hidden, batch, args.top_k, args.ep_rank, 'bf16')
            if num_nodes == 1:
                comm_us = a2a_latency_single_node(d_b, c_b, NVLINK4_BW_GB_S, args.ep_rank)
                egress_mib = per_rank_egress_bytes(d_b + c_b, args.ep_rank) / (1024 ** 2)
            else:
                res = a2a_latency_multi_node(d_b, c_b, args.gpus_per_node, args.ep_rank)
                comm_us = res['t_total_us']
                egress_mib = (res['ib_egress_per_rank_b'] + res['nvlink_egress_per_rank_b']) / (1024 ** 2)

            comp_us = expert_ffn_compute_us(
                args.hidden, args.ffn_dim, batch, args.top_k, args.ep_rank,
                gpu_name=args.gpu, dtype=args.dtype, compute_eff=args.compute_eff
            )
            overhead_pct = comm_us / (comm_us + comp_us) * 100.0 if (comm_us + comp_us) > 0 else 0.0
            print(f"{batch:>8} {egress_mib:>14.3f} {comm_us:>12.2f} {comp_us:>12.2f} {overhead_pct:>10.1f}%")

    elif args.cmd == 'noderoute':
        num_nodes = args.num_nodes
        gpus_per_node = args.gpus_per_node
        ep_rank = num_nodes * gpus_per_node

        d_b = dispatch_bytes(args.hidden, args.batch, args.top_k, ep_rank, args.dispatch_dtype)
        c_b = combine_bytes(args.hidden, args.batch, args.top_k, ep_rank, args.combine_dtype)

        naive = a2a_latency_multi_node(d_b, c_b, gpus_per_node, ep_rank, NVLINK4_BW_GB_S, RDMA_BW_GB_S)
        dedup = a2a_latency_multi_node(
            d_b, c_b, gpus_per_node, ep_rank, NVLINK4_BW_GB_S, RDMA_BW_GB_S,
            max_nodes_per_token=args.max_nodes_per_token, top_k=args.top_k
        )
        ib_saving = (1.0 - dedup['ib_egress_per_rank_b'] / naive['ib_egress_per_rank_b']) * 100.0 if naive['ib_egress_per_rank_b'] > 0 else 0.0

        print(f"{'参数':<32} {'数值':<24}")
        print("-" * 56)
        print(f"{'节点数 × 每节点 GPU = EP':<32} {num_nodes} × {gpus_per_node} = {ep_rank}")
        print(f"{'hidden / top-k / batch':<32} {args.hidden} / {args.top_k} / {args.batch}")
        print(f"{'dispatch / combine dtype':<32} {args.dispatch_dtype.upper()} / {args.combine_dtype.upper()}")
        print(f"{'节点受限 M (max nodes/token)':<32} {args.max_nodes_per_token}")
        print("-" * 56)
        print(f"{'无去重单卡 IB 出口':<32} {naive['ib_egress_per_rank_b']/(1024**2):.2f} MiB ({naive['ib_egress_per_rank_b']/1e6:.2f} MB)")
        print(f"{'去重后单卡 IB 出口':<32} {dedup['ib_egress_per_rank_b']/(1024**2):.2f} MiB ({dedup['ib_egress_per_rank_b']/1e6:.2f} MB, 省 {ib_saving:.1f}%)")
        print(f"{'去重后单卡 NVLink 转发':<32} {dedup['nvlink_egress_per_rank_b']/(1024**2):.2f} MiB ({dedup['nvlink_egress_per_rank_b']/1e6:.2f} MB)")
        print("-" * 56)
        print(f"{'无去重总延迟':<32} {naive['t_total_us']:.2f} us (IB {naive['t_ib_us']:.2f} us)")
        print(f"{'节点受限去重总延迟':<32} {dedup['t_total_us']:.2f} us (IB {dedup['t_ib_us']:.2f} us, NVLink {dedup['t_nvlink_us']:.2f} us)")

    elif args.cmd == 'latency':
        d_b = dispatch_bytes(args.hidden, args.batch, args.top_k, args.ep_rank, args.dtype)
        c_b = combine_bytes(args.hidden, args.batch, args.top_k, args.ep_rank, args.dtype)
        num_nodes = max(1, (args.ep_rank + args.gpus_per_node - 1) // args.gpus_per_node)

        print(f"{'配置':<30} {'数值':<24}")
        print("-" * 54)
        print(f"{'hidden / ffn_dim / top-k':<30} {args.hidden} / {args.ffn_dim} / {args.top_k}")
        print(f"{'batch tokens / EP / 节点数':<30} {args.batch} / {args.ep_rank} / {num_nodes}")
        print("-" * 54)

        if num_nodes > 1:
            res = a2a_latency_multi_node(d_b, c_b, args.gpus_per_node, args.ep_rank)
            t_comm = res['t_total_us']
            print(f"{'模式':<30} 多节点（单卡 IB + NVLink）")
            print(f"{'dispatch 延迟':<30} {res['t_dispatch_us']:.2f} us")
            print(f"{'combine 延迟':<30} {res['t_combine_us']:.2f} us")
        else:
            t_comm = a2a_latency_single_node(d_b, c_b, NVLINK4_BW_GB_S, args.ep_rank)
            print(f"{'模式':<30} 单节点（单卡 NVLink4）")

        print(f"{'通信总延迟':<30} {t_comm:.2f} us")
        if args.overlap:
            t_comp = expert_ffn_compute_us(
                args.hidden, args.ffn_dim, args.batch, args.top_k, args.ep_rank,
                gpu_name=args.gpu, dtype=args.dtype
            )
            t_serial = t_comm + t_comp
            t_overlapped = max(t_comm, t_comp)
            exposed_comm = max(0.0, t_comm - t_comp)
            hidden_pct = (min(t_comm, t_comp) / t_comm * 100.0) if t_comm > 0 else 0.0
            print(f"{'专家 FFN 计算时间':<30} {t_comp:.2f} us")
            print(f"{'串行总时间 (T_comp+T_comm)':<30} {t_serial:.2f} us")
            print(f"{'理想重叠下限 max(comp,comm)':<30} {t_overlapped:.2f} us")
            print(f"{'暴露通信 / 被隐藏比例':<30} {exposed_comm:.2f} us / {hidden_pct:.1f}%")


if __name__ == '__main__':
    main()
