"""生成 4 份样例观测 JSON：验收各层结论的演示用例。
对应 GPU-16 第 1 章。

四个样例：
  1. healthy_pass.json         - 八卡全过，六类全 PASS（exit 0）
  2. fail_gpu5_slow.json       - GPU5 算力 850 TF < 890 TF 合格线且极差 > 5%（FAIL, exit 1）
  3. fail_link_xid.json        - 慢链 + 致命 Xid 79，多条 FAIL 聚合（FAIL, exit 1）
  4. warn_temp_short_burn.json - 温度撞 WARN 区 + burn-in 不足 24h（CONDITIONAL, exit 2）

参考值取自 H100-SXM：989 TF 稠密 BF16（90% 线 = 890 TF）、3.35 TB/s HBM、80 GB、
900 GB/s 双向 NVLink（450 GB/s 单向）、PCIe Gen5 x16 63.0 GB/s 单向（80% 线 = 50.4 GB/s）。
"""
import json
import os


def sample_healthy_pass():
    """健康机：八卡均匀合成样本（~915 TFLOPS per GPU, 极差 ~1.1%）、无错误、24h+ burn-in。"""
    return {
        'model': 'H100-SXM',
        'compute': [
            {'gpu': i, 'bf16_tflops': round(915.0 + (i - 4) * 1.5, 2), 'fp32_tflops': round(56.8 + (i - 4) * 0.1, 2)}
            for i in range(8)
        ],
        'memory': [
            {'gpu': i, 'hbm_bw_tbs': round(2.92 + (i % 2) * 0.05, 3), 'hbm_gb': 79.5, 'ecc_dbe': 0, 'max_temp_c': 75 + (i % 3)}
            for i in range(8)
        ],
        'links': [
            {'gpu': i, 'min_nvlink_gbs': round(385.0 + (i * 0.3), 2), 'busbw_gbs': 360.0}
            for i in range(8)
        ],
        'pcie': [
            {'gpu': i, 'link_gen': 5, 'link_width': 16, 'bw_gbs': 51.2}
            for i in range(8)
        ],
        'xids': [],
        'burnin': {
            'hours': 24.5,
            'cards_dropped': 0,
            'ecc_dbe_total': 0,
            'throttle_events': 0,
            'nccl_failures': 0,
        },
    }


def sample_fail_gpu5_slow():
    """单卡算力不足：GPU5 的 BF16 TFLOPS 降到 850.0，低于 890 合格线（90% × 989）。"""
    data = sample_healthy_pass()
    data['compute'][5]['bf16_tflops'] = 850.0  # < 890.1 FAIL，且卡间极差 ~7.7% > 5% FAIL
    return data


def sample_fail_link_xid():
    """链路慢 + 致命 Xid：GPU2 NVLink P2P 单向 320 GB/s（< 337.5 FAIL）+ busbw 300 GB/s（< 315 FAIL）+ Xid 79。"""
    data = sample_healthy_pass()
    data['links'][2]['min_nvlink_gbs'] = 320.0
    data['links'][0]['busbw_gbs'] = 300.0
    data['xids'] = [
        {'timestamp': '2026-11-05T10:30:15Z', 'code': 79, 'gpu': 2},
    ]
    data['burnin']['ecc_dbe_total'] = 0
    return data


def sample_warn_temp_short_burn():
    """温度撞警告区 + burn-in 不足：GPU0 温度 80°C、burn-in 只跑了 12h → CONDITIONAL（exit 2）。"""
    data = sample_healthy_pass()
    data['memory'][0]['max_temp_c'] = 80.0
    data['burnin']['hours'] = 12.0
    return data


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    samples_dir = os.path.join(base_dir, 'samples')
    os.makedirs(samples_dir, exist_ok=True)

    samples = {
        'healthy_pass.json': sample_healthy_pass(),
        'fail_gpu5_slow.json': sample_fail_gpu5_slow(),
        'fail_link_xid.json': sample_fail_link_xid(),
        'warn_temp_short_burn.json': sample_warn_temp_short_burn(),
    }

    for name, data in samples.items():
        path = os.path.join(samples_dir, name)
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)
        print(f"OK  samples/{name}")


if __name__ == '__main__':
    main()
