# GPU-20: Reliability & Observability — Checkpoint Interval, Failure Rates & Stragglers

[![在 Colab 中打开](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zyaochen/zero-to-gpu/blob/main/colab/20-reliability.ipynb)　CPU 练习和单元测试可以直接在 Colab 里跑。

Large-scale GPU training faces three main reliability challenges: (1) hardware failures cause job interruption, (2) slow nodes stall synchronous training, (3) silent data corruption corrupts models. This directory contains stdlib-only simulators for checkpoint interval optimization (Young 1974 / Daly 2006), job-level failure rate estimation with continuous-time Poisson Monte Carlo, and deterministic/stochastic straggler impact analysis.

## Files

| File | Environment | Purpose | Docs Section |
|------|-------------|---------|--------------|
| `sim_ckpt.py` | CPU-only, Python 3.9+ | Young (1974) and Daly (2006) checkpoint interval formulas; renewal-reward ETTR including rework | Ch. 3, 9 |
| `sim_failures.py` | CPU-only, Python 3.9+ | Job-level MTBF scaling; continuous-time Poisson Monte Carlo calibrated to 16,384-GPU MTBF/ETTR | Ch. 1, 2 |
| `sim_straggler.py` | CPU-only, Python 3.9+ | Synchronous barrier straggler slowdown (deterministic worst-case and per-step jitter) | Ch. 6 |
| `test_reliability.py` | CPU-only, Python 3.9+ unittest | Verify Young/Daly formulas, rework accounting, MTBF scaling, and straggler models | All simulators |

## Quick Start

### Checkpoint Interval Optimization

Find the optimal checkpoint interval for a 100k-step job on 16 cards with 1.5h job MTBF:

```bash
python3 sim_ckpt.py --total-steps 100000 --ckpt-time 600 --mtbf 86400 \
                     --recovery-time 300 --step-time 0.1 --scale 16
```

Output shows Young and Daly optima, wasted rework time, and ETTR (goodput) at each interval.

### Failure Simulation (Calibrated 16,384-GPU Scenario)

Simulate a 54-day training run anchored on Llama 3 405B's published failure rate (16,384 H100s, 419 unexpected interruptions in 54 days → 3.09 h job MTBF, >90% ETTR target) using calibrated two-stage async checkpoint blocking time (10 s) and automated restart (300 s):

```bash
python3 sim_failures.py --llama3
```

### Straggler Impact

Measure slowdown from 1–5 stragglers running 50% slower (deterministic barrier and with 15% per-step jitter):

```bash
python3 sim_straggler.py --scan
python3 sim_straggler.py --scan --jitter 0.15
```

### Run Tests

```bash
python3 test_reliability.py -v
```

## Expected Output

Checkpoint interval scan (16 cards, 1.5h job MTBF, 600s synchronous checkpoint write):
```
      Interval  Total(h)  Compute    Ckpt   Rework   Recov   Fails    ETTR
---------------------------------------------------------------------------
  Young(25456)      4.91     2.78    0.67     1.21    0.26    3.10   56.5%
   Daly(21613)      4.92     2.78    0.83     1.05    0.26    3.11   56.5%
         10000      5.46     2.78    1.67     0.73    0.29    3.45   50.9%
         50000      5.77     2.78    0.33     2.35    0.30    3.64   48.2%
...
        100000      9.69     2.78    0.17     6.24    0.51    6.12   28.7%
```

Calibrated 16,384-GPU scenario (`sim_failures.py --llama3`, 50 MC runs):
```
Results over 50 runs:
  Average failures per run: 401.6
  Average ETTR (goodput): 93.4%
  Average total wall time: 1294.12 hours (53.92 days)
```

Straggler scan (1.5x slowdown, deterministic vs `--jitter 0.15`):
```
# Deterministic (--jitter 0.00):
Stragglers  Max Step (ms)   Slowdown  Goodput Loss
         1          150.0      1.500         33.3%

# Stochastic (--jitter 0.15):
Stragglers  Max Step (ms)   Slowdown  Goodput Loss
         1          151.8      1.231         18.8%
         5          178.1      1.445         30.8%
```

## Key Parameters & Formulas

- **Young (1974) / Daly (2006) first-order optimum:** $\tau^* = \sqrt{2 \delta M}$
- **Daly (2006) higher-order optimum ($\delta < 2M$):** $\tau^* = \sqrt{2 \delta M}\left[1 + \frac{1}{3}\sqrt{\frac{\delta}{2M}} + \frac{1}{9}\frac{\delta}{2M}\right] - \delta$
- **Renewal-reward expected wall time per interval:** $E[T_{\text{seg}}] = (M + R)\left(e^{(\tau + \delta)/M} - 1\right)$
  - $\delta$ = checkpoint write blocking time (s)
  - $M$ = job Mean Time Between Failures (s)
  - $R$ = recovery time including restart and checkpoint load (s)
- **Job MTBF scales inversely with cluster size:** $\lambda_{\text{job}} = N \cdot \lambda_{\text{card}}$, $\text{MTBF}_{\text{job}} = \text{MTBF}_{\text{card}} / N$

## Reference Data

- **Llama 3 (arXiv 2407.21783):** 16,384 H100s, 54 days, 419 unexpected interruptions → 3.09 h job MTBF, >90% effective training time
- **MegaScale (NSDI 2024, arXiv 2402.15627):** 12,288 GPUs, 55.2% MFU, >90% effective training time with two-stage async checkpointing
- **Daly, J. T. (2006):** *A higher order estimate of the optimum checkpoint interval for restart dumps*, Future Generation Computer Systems 22(3):303–312
- **Young, J. W. (1974):** *A first order approximation to the optimum checkpoint interval*, Communications of the ACM 17(9):530–531
