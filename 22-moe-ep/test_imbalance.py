"""Test sim_imbalance.py：严格校验 top-k 采样、MaxVio/效率上限、偏置迭代收敛与 EPLB 冗余复制。"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from sim_imbalance import (  # noqa: E402
    zipf_distribution,
    uniform_distribution,
    skew_distribution,
    imbalance_ratio,
    max_vio,
    efficiency_ceiling,
    simulate_bias_balancing,
    apply_eplb_replication,
    apply_capacity_factor,
)


def test_top_k_conservation_and_skew_monotonicity():
    """验证 top-k 采样保持总激活数 == num_tokens * top_k，且偏斜比随 alpha 单调递增。"""
    loads_u = uniform_distribution(64, 2048, top_k=2)
    assert sum(loads_u) == 2048 * 2
    assert abs(imbalance_ratio(loads_u) - 1.0) < 1e-6
    assert abs(max_vio(loads_u) - 0.0) < 1e-6
    assert abs(efficiency_ceiling(loads_u) - 1.0) < 1e-6

    loads_low = zipf_distribution(64, 2048, alpha=0.4, top_k=2, seed=42)
    loads_high = zipf_distribution(64, 2048, alpha=1.2, top_k=2, seed=42)
    assert sum(loads_low) == 2048 * 2
    assert sum(loads_high) == 2048 * 2
    assert imbalance_ratio(loads_high) > imbalance_ratio(loads_low) > 1.0


def test_max_vio_and_efficiency_ceiling_paper_numbers():
    """核对 Loss-Free Balancing (arXiv 2408.15664) 的 MaxVio 换算：
      - MaxVio = 0.72 -> 效率上限 1 / 1.72 = 58.14%
      - MaxVio = 0.04 -> 效率上限 1 / 1.04 = 96.15%
    """
    loads_aux = skew_distribution(100, 10000, max_to_mean=1.72, top_k=1)
    assert abs(max_vio(loads_aux) - 0.72) < 0.01
    assert abs(efficiency_ceiling(loads_aux) - 1.0 / 1.72) < 0.005

    loads_lf = skew_distribution(100, 10000, max_to_mean=1.04, top_k=1)
    assert abs(max_vio(loads_lf) - 0.04) < 0.01
    assert abs(efficiency_ceiling(loads_lf) - 1.0 / 1.04) < 0.005


def test_deepseek_bias_balancing_converges():
    """验证 DeepSeek-V3 无辅助损失偏置更新规则在迭代后显著降低 MaxVio 并提升效率上限。"""
    res = simulate_bias_balancing(
        num_experts=64, num_tokens=1024, alpha=0.8, top_k=2, steps=60, gamma=0.05, seed=42
    )
    assert sum(res['initial_loads']) == 1024 * 2
    assert sum(res['final_loads']) == 1024 * 2
    assert res['final_max_vio'] < res['initial_max_vio'] * 0.3, (
        f"偏置迭代应显著降低 MaxVio：{res['initial_max_vio']:.3f} -> {res['final_max_vio']:.3f}"
    )
    assert res['final_efficiency'] > 0.75, f"收敛后效率上限偏低：{res['final_efficiency']:.3f}"


def test_eplb_replication_and_capacity_factor():
    """验证 EPLB 贪心复制热专家与 Switch 容量因子截断的物理约束。"""
    loads = zipf_distribution(64, 2048, alpha=0.8, top_k=2, seed=42)
    base_max = max(loads)
    base_ratio = imbalance_ratio(loads)

    eplb = apply_eplb_replication(loads, num_redundant=8)
    assert sum(eplb['replicas']) == 64 + 8
    assert max(eplb['replica_loads']) < base_max
    assert eplb['max_to_mean'] < base_ratio
    assert eplb['max_to_mean'] >= 1.0

    cf = apply_capacity_factor(loads, capacity_factor=1.25)
    assert cf['drop_rate'] > 0.0
    assert cf['max_to_mean'] <= 1.25 / (1.0 - cf['drop_rate']) + 0.05


def test_cli_formatting_and_determinism():
    """验证 CLI 不再漏 f 前缀（不再输出字面 '{top_n}'），且固定种子可完全复现。"""
    cmd = [
        sys.executable, 'sim_imbalance.py', 'zipf',
        '--num-experts', '64', '--num-tokens', '1024', '--alpha', '0.8', '--top-k', '2', '--seed', '12345'
    ]
    r1 = subprocess.run(cmd, capture_output=True, text=True, cwd=HERE)
    r2 = subprocess.run(cmd, capture_output=True, text=True, cwd=HERE)
    assert r1.returncode == 0, f"zipf 失败：{r1.stderr}"
    assert r1.stdout == r2.stdout, "固定种子下输出不一致"
    assert '{top_n}' not in r1.stdout, "表头漏了 f 前缀"
    assert '热专家（top 10）' in r1.stdout


if __name__ == '__main__':
    test_top_k_conservation_and_skew_monotonicity()
    print("✓ test_top_k_conservation_and_skew_monotonicity 通过")
    test_max_vio_and_efficiency_ceiling_paper_numbers()
    print("✓ test_max_vio_and_efficiency_ceiling_paper_numbers 通过")
    test_deepseek_bias_balancing_converges()
    print("✓ test_deepseek_bias_balancing_converges 通过")
    test_eplb_replication_and_capacity_factor()
    print("✓ test_eplb_replication_and_capacity_factor 通过")
    test_cli_formatting_and_determinism()
    print("✓ test_cli_formatting_and_determinism 通过")
    print("\n✓✓✓ 所有 sim_imbalance 测试通过 ✓✓✓")
