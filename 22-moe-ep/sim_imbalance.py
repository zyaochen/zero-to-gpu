"""专家负载不均与均衡策略：参数化偏斜（Zipf α / max-to-mean）与真实均衡模拟（CPU）。对应 GPU-22 第 6-8 章。

物理口径与指标（Wang et al. 2024, Loss-Free Balancing, arXiv 2408.15664；DeepSeek-V3, arXiv 2412.19437）：
  - 每个 token 路由至 top_k 个互不相同的专家，总专家激活次数 = num_tokens × top_k。
  - max-to-mean 偏斜比：skew = max_load / mean_load。
  - MaxVio（最大过载率）：MaxVio = (max_load - mean_load) / mean_load = skew - 1。
  - 专家层计算效率上限：eta = mean_load / max_load = 1 / (1 + MaxVio)。
    例：MaxVio = 0.72 -> 58.1%；MaxVio = 0.04 -> 96.2%。

均衡策略（均为真实迭代/分配模拟，不使用无依据的经验系数）：
  1. 无辅助损失偏置更新（DeepSeek-V3 / Loss-Free Balancing）：
     每步按 s_{t,i} + b_i 选 top-k 专家；过载专家 b_i -= gamma，欠载专家 b_i += gamma，观察 MaxVio 收敛。
  2. EPLB 冗余专家复制（推理部署）：
     将 num_redundant 个额外副本贪心分配给当前单副本负载最高的专家，负载均分至该专家的副本。
  3. Switch Transformer 容量因子（Capacity Factor）：
     每专家上限 ceil(mean_load × CF)，超出部分丢弃，输出丢弃率与截断后偏斜比。

子命令：
  zipf       按参数化 Zipf 偏斜 α 与 top-k 采样专家负载，输出 MaxVio 与效率上限
  rebalance  对比无均衡、DeepSeek-V3 偏置迭代、EPLB 冗余专家复制与 Switch 容量因子
  imbalance  按指定分布（zipf / uniform / explicit max-to-mean）统计偏斜与效率上限
"""
import argparse
import math
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'common'))
from specs import GPUS, get  # noqa: E402


def zipf_distribution(num_experts, num_tokens, alpha, top_k=1, seed=42):
    """按参数化 Zipf 权重 P(rank k) ∝ 1 / k^alpha 为每个 token 采样 top_k 个互不相同的专家。

    注意：alpha 为合成偏斜参数（0 = 均匀，越大越偏斜），并非某次特定 MoE 训练的实测常数；
    用于参数化扫描不同偏斜程度下的 MaxVio 与效率上限。

    使用 Efraimidis-Spirakis 加权无放回采样：对每个专家生成 key = u^(1/w)，取最大 top_k 个。
    总激活次数恒等于 num_tokens * top_k。
    """
    if top_k < 1 or top_k > num_experts:
        raise ValueError(f"top_k={top_k} 必须在 [1, num_experts={num_experts}] 范围内")

    rng = random.Random(seed)
    weights = [1.0 / ((k + 1) ** alpha) for k in range(num_experts)]
    expert_loads = [0] * num_experts

    if top_k == 1:
        # 快速路径：单专家采样
        cum_weights = []
        acc = 0.0
        for w in weights:
            acc += w
            cum_weights.append(acc)
        for _ in range(num_tokens):
            r = rng.random() * acc
            lo, hi = 0, num_experts - 1
            while lo < hi:
                mid = (lo + hi) // 2
                if cum_weights[mid] < r:
                    lo = mid + 1
                else:
                    hi = mid
            expert_loads[lo] += 1
        return expert_loads

    # 加权无放回采样（log(u)/w 等价于 u^(1/w) 的单调变换）
    inv_w = [1.0 / w for w in weights]
    for _ in range(num_tokens):
        # 选出 log(u) / w 最大的 top_k 个专家
        keys = [math.log(max(rng.random(), 1e-15)) * iw for iw in inv_w]
        # 部分排序取最大 top_k 索引
        top_indices = sorted(range(num_experts), key=lambda idx: keys[idx], reverse=True)[:top_k]
        for idx in top_indices:
            expert_loads[idx] += 1

    return expert_loads


def uniform_distribution(num_experts, num_tokens, top_k=1):
    """理想均匀分布：总激活 num_tokens * top_k 均分给 num_experts 个专家。"""
    total = num_tokens * top_k
    per_expert = total // num_experts
    remainder = total % num_experts
    loads = [per_expert] * num_experts
    for i in range(remainder):
        loads[i] += 1
    return loads


def skew_distribution(num_experts, num_tokens, max_to_mean, top_k=1):
    """构造具有指定 max-to-mean 偏斜比（>= 1.0）的确定性负载向量。"""
    if max_to_mean < 1.0 or max_to_mean > num_experts:
        raise ValueError(f"max_to_mean={max_to_mean} 须在 [1.0, {num_experts}] 范围内")
    total = num_tokens * top_k
    mean_load = total / float(num_experts)
    max_load = int(round(mean_load * max_to_mean))
    max_load = min(total, max(1, max_load))
    rem = total - max_load
    other_n = num_experts - 1
    if other_n == 0:
        return [total]
    base = rem // other_n
    extra = rem % other_n
    loads = [max_load] + [base + (1 if i < extra else 0) for i in range(other_n)]
    return loads


def imbalance_ratio(loads):
    """计算 max-to-mean 偏斜比 = max_load / mean_load。"""
    if not loads:
        return 0.0
    mean_load = sum(loads) / float(len(loads))
    return max(loads) / mean_load if mean_load > 0 else 0.0


def max_vio(loads):
    """计算 MaxVio = (max_load - mean_load) / mean_load（Wang et al. 2024, arXiv 2408.15664）。"""
    if not loads:
        return 0.0
    mean_load = sum(loads) / float(len(loads))
    return (max(loads) - mean_load) / mean_load if mean_load > 0 else 0.0


def efficiency_ceiling(loads):
    """专家层计算效率上限 = mean_load / max_load = 1 / (1 + MaxVio)。"""
    ratio = imbalance_ratio(loads)
    return (1.0 / ratio) if ratio > 0 else 0.0


def simulate_bias_balancing(num_experts, num_tokens, alpha, top_k=2, steps=60, gamma=0.05, seed=42):
    """真实逐步模拟 DeepSeek-V3 / Loss-Free Balancing 偏置更新规则。

    构造每专家的偏好基线 log(1 / (i+1)^alpha)（对应 Zipf 路由偏斜），每个 token 附带
    高斯随机亲和分数，按 score + b_i 选 top-k 专家；每步结束按 DeepSeek-V3 规则更新：
      - 若 load_i > mean_load: b_i -= gamma
      - 若 load_i < mean_load: b_i += gamma

    返回 dict: initial_loads, final_loads, initial_max_vio, final_max_vio, history_max_vio。
    """
    rng = random.Random(seed)
    # 专家基础偏好（不均衡源头）：按 log-Zipf 递减
    base_logits = [-alpha * math.log(i + 1.0) for i in range(num_experts)]
    biases = [0.0] * num_experts
    mean_load = (num_tokens * top_k) / float(num_experts)

    # 固定一批 token 的随机扰动，便于清晰观察偏置 b_i 逐步收敛过程
    token_noise = [
        [rng.gauss(0.0, 1.0) for _ in range(num_experts)]
        for _ in range(num_tokens)
    ]

    history_vio = []
    initial_loads = None
    final_loads = None

    for step in range(steps):
        loads = [0] * num_experts
        for t in range(num_tokens):
            noise_t = token_noise[t]
            scores = [base_logits[i] + noise_t[i] + biases[i] for i in range(num_experts)]
            top_idx = sorted(range(num_experts), key=lambda idx: scores[idx], reverse=True)[:top_k]
            for idx in top_idx:
                loads[idx] += 1

        vio = max_vio(loads)
        history_vio.append(vio)
        if step == 0:
            initial_loads = loads
        final_loads = loads

        # DeepSeek-V3 规则：过载减 gamma，欠载加 gamma（不产生辅助损失梯度）
        for i in range(num_experts):
            if loads[i] > mean_load:
                biases[i] -= gamma
            elif loads[i] < mean_load:
                biases[i] += gamma

    return {
        'initial_loads': initial_loads,
        'final_loads': final_loads,
        'initial_ratio': imbalance_ratio(initial_loads),
        'final_ratio': imbalance_ratio(final_loads),
        'initial_max_vio': history_vio[0],
        'final_max_vio': history_vio[-1],
        'final_efficiency': efficiency_ceiling(final_loads),
        'history_max_vio': history_vio,
    }


def apply_eplb_replication(loads, num_redundant=8):
    """EPLB 风格热专家复制（贪心将冗余副本逐一分配给当前最忙专家）。

    若逻辑专家 i 拥有 r_i 个物理副本，则其负载均摊为 loads[i] / r_i；
    总物理槽位 = len(loads) + num_redundant。
    返回 dict: replicas, replica_loads, max_to_mean, max_vio, efficiency。
    """
    n = len(loads)
    replicas = [1] * n
    for _ in range(max(0, num_redundant)):
        hottest = max(range(n), key=lambda i: loads[i] / float(replicas[i]))
        replicas[hottest] += 1

    replica_loads = []
    for i in range(n):
        per_rep = loads[i] / float(replicas[i])
        replica_loads.extend([per_rep] * replicas[i])

    ratio = imbalance_ratio(replica_loads)
    vio = max_vio(replica_loads)
    eff = efficiency_ceiling(replica_loads)
    return {
        'replicas': replicas,
        'replica_loads': replica_loads,
        'max_to_mean': ratio,
        'max_vio': vio,
        'efficiency': eff,
    }


def apply_capacity_factor(loads, capacity_factor=1.25):
    """Switch Transformer 容量因子截断：每专家上限 ceil(mean × CF)，超出部分丢弃。"""
    total = sum(loads)
    mean_load = total / float(len(loads)) if loads else 0.0
    cap = max(1, int(math.ceil(mean_load * capacity_factor)))
    kept = [min(x, cap) for x in loads]
    dropped = total - sum(kept)
    drop_rate = (dropped / float(total)) if total > 0 else 0.0
    return {
        'capacity': cap,
        'kept_loads': kept,
        'dropped_tokens': dropped,
        'drop_rate': drop_rate,
        'max_to_mean': imbalance_ratio(kept),
        'efficiency': efficiency_ceiling(kept),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest='cmd')

    # zipf 子命令
    zipf_p = subparsers.add_parser('zipf', help='参数化 Zipf 偏斜下的专家负载与 MaxVio')
    zipf_p.add_argument('--num-experts', type=int, default=64, help='专家数')
    zipf_p.add_argument('--num-tokens', type=int, default=2048, help='token 数')
    zipf_p.add_argument('--alpha', type=float, default=0.8, help='合成 Zipf 偏斜参数 α（0=均匀）')
    zipf_p.add_argument('--top-k', type=int, default=2, help='每 token 激活的互异专家数')
    zipf_p.add_argument('--seed', type=int, default=42)

    # rebalance 子命令
    rebalance_p = subparsers.add_parser('rebalance', help='对比真实均衡模拟：偏置迭代 / EPLB 复制 / 容量因子')
    rebalance_p.add_argument('--num-experts', type=int, default=64)
    rebalance_p.add_argument('--num-tokens', type=int, default=1024)
    rebalance_p.add_argument('--alpha', type=float, default=0.8, help='初始路由偏斜参数 α')
    rebalance_p.add_argument('--top-k', type=int, default=2)
    rebalance_p.add_argument('--bias-steps', type=int, default=60, help='偏置更新步数')
    rebalance_p.add_argument('--gamma', type=float, default=0.05, help='偏置步长 γ')
    rebalance_p.add_argument('--redundant', type=int, default=8, help='EPLB 冗余专家副本数')
    rebalance_p.add_argument('--capacity-factor', type=float, default=1.25, help='Switch 容量因子')
    rebalance_p.add_argument('--seed', type=int, default=42)

    # imbalance 子命令
    imbalance_p = subparsers.add_parser('imbalance', help='负载不均统计（MaxVio 与效率上限）')
    imbalance_p.add_argument('--num-experts', type=int, default=64)
    imbalance_p.add_argument('--num-tokens', type=int, default=2048)
    imbalance_p.add_argument('--top-k', type=int, default=2)
    imbalance_p.add_argument('--distribution', choices=['zipf', 'uniform', 'skew'], default='zipf')
    imbalance_p.add_argument('--alpha', type=float, default=0.8, help='Zipf α（distribution=zipf 时）')
    imbalance_p.add_argument('--max-to-mean', type=float, default=1.72,
                             help='指定 max/mean 偏斜比（distribution=skew 时，1.72 对应 MaxVio=0.72）')
    imbalance_p.add_argument('--seed', type=int, default=42)

    args = parser.parse_args()
    if args.cmd is None:
        parser.print_help()
        return

    if args.cmd == 'zipf':
        loads = zipf_distribution(args.num_experts, args.num_tokens, args.alpha, top_k=args.top_k, seed=args.seed)
        sorted_experts = sorted(enumerate(loads), key=lambda x: x[1], reverse=True)
        top_n = min(10, len(sorted_experts))
        total_act = sum(loads)
        mean_l = total_act / float(len(loads))

        print(f"{'合成偏斜参数 Zipf α':<24} {args.alpha}")
        print(f"{'专家数 / top-k':<24} {args.num_experts} / {args.top_k}")
        print(f"{'token 数 / 总激活数':<24} {args.num_tokens} / {total_act}")
        print("-" * 42)
        print(f"{'最大负载 / 最小负载':<24} {max(loads)} / {min(loads)}")
        print(f"{'平均负载':<24} {mean_l:.2f}")
        print(f"{'max/mean 偏斜比':<24} {imbalance_ratio(loads):.3f}")
        print(f"{'MaxVio':<24} {max_vio(loads):.3f}")
        print(f"{'专家层效率上限 1/(1+MV)':<24} {efficiency_ceiling(loads) * 100:.1f}%")
        print()
        print(f"{f'热专家（top {top_n}）':<16} {'激活数':>10}")
        print("-" * 28)
        for expert_idx, load in sorted_experts[:top_n]:
            print(f"{'专家 ' + str(expert_idx):<16} {load:>10}")

    elif args.cmd == 'rebalance':
        bias_res = simulate_bias_balancing(
            args.num_experts, args.num_tokens, args.alpha,
            top_k=args.top_k, steps=args.bias_steps, gamma=args.gamma, seed=args.seed
        )
        base_loads = bias_res['initial_loads']
        base_ratio = bias_res['initial_ratio']
        base_vio = bias_res['initial_max_vio']
        base_eff = efficiency_ceiling(base_loads)

        eplb_res = apply_eplb_replication(base_loads, num_redundant=args.redundant)
        cf_res = apply_capacity_factor(base_loads, capacity_factor=args.capacity_factor)

        print(f"配置：E={args.num_experts}, tokens={args.num_tokens}, top-k={args.top_k}, 初始偏斜 α={args.alpha}")
        print(f"{'策略':<30} {'max/mean':>10} {'MaxVio':>10} {'效率上限':>10} {'说明':<20}")
        print("-" * 84)
        print(f"{'无均衡（初始路由）':<30} {base_ratio:>10.3f} {base_vio:>10.3f} {base_eff*100:>9.1f}% {'基线':<20}")
        print(f"{f'无辅助损失偏置({args.bias_steps}步,γ={args.gamma})':<30} {bias_res['final_ratio']:>10.3f} "
              f"{bias_res['final_max_vio']:>10.3f} {bias_res['final_efficiency']*100:>9.1f}% {'不丢 token':<20}")
        print(f"{f'EPLB 冗余专家(+{args.redundant}副本)':<30} {eplb_res['max_to_mean']:>10.3f} "
              f"{eplb_res['max_vio']:>10.3f} {eplb_res['efficiency']*100:>9.1f}% {'推理复制热专家':<20}")
        print(f"{f'Switch 容量因子(CF={args.capacity_factor})':<30} {cf_res['max_to_mean']:>10.3f} "
              f"{cf_res['max_to_mean']-1:>10.3f} {cf_res['efficiency']*100:>9.1f}% "
              f"丢弃 {cf_res['drop_rate']*100:.1f}% token")

    elif args.cmd == 'imbalance':
        if args.distribution == 'zipf':
            loads = zipf_distribution(args.num_experts, args.num_tokens, args.alpha, top_k=args.top_k, seed=args.seed)
        elif args.distribution == 'uniform':
            loads = uniform_distribution(args.num_experts, args.num_tokens, top_k=args.top_k)
        else:
            loads = skew_distribution(args.num_experts, args.num_tokens, args.max_to_mean, top_k=args.top_k)

        print(f"{'指标':<28} {'数值':<20}")
        print("-" * 48)
        print(f"{'分布类型':<28} {args.distribution}")
        if args.distribution == 'zipf':
            print(f"{'合成 Zipf α':<28} {args.alpha}")
        elif args.distribution == 'skew':
            print(f"{'目标 max/mean':<28} {args.max_to_mean}")
        print(f"{'专家数 / top-k':<28} {args.num_experts} / {args.top_k}")
        print(f"{'总激活数 (tokens×k)':<28} {sum(loads)}")
        print("-" * 48)
        print(f"{'最大负载 / 最小负载':<28} {max(loads)} / {min(loads)}")
        print(f"{'平均负载':<28} {sum(loads) / len(loads):.2f}")
        print(f"{'max/mean（偏斜比）':<28} {imbalance_ratio(loads):.3f}")
        print(f"{'MaxVio':<28} {max_vio(loads):.3f}")
        print(f"{'专家层效率上限 1/(1+MV)':<28} {efficiency_ceiling(loads) * 100:.1f}%")


if __name__ == '__main__':
    main()
