# GPU-18: NCCL — Algorithms, Protocols & Hang Diagnosis

[![在 Colab 中打开](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zyaochen/zero-to-gpu/blob/main/colab/18-nccl.ipynb)　CPU 练习和单元测试可以直接在 Colab 里跑。

CPU-runnable simulators and tests for NCCL collective communication timing and DDP compute-communication overlap analysis.

## 文件 Files

| 文件 File | 环境 Env | 说明 Description | 章节 Chapter |
|------|-------------|-------------|---------|
| `sim_collective.py` | CPU（Python 3.9+） | Ring & tree all-reduce: alpha-beta model with protocol efficiency (Simple/LL/LL128); computes algbw, busbw, efficiency | 第 2–4 章 |
| `sim_overlap.py` | CPU（Python 3.9+） | Backward-allreduce overlap: bucketed pipeline model `max(T_comp, T_comm) + exposed_tail` bounded by `[max(T_comp, T_comm), T_comp + T_comm]` | 第 6 章 |
| `test_collective.py` | CPU（Python 3.9+） | 9 unit tests covering nccl-tests formulas, ring/tree crossover, protocol efficiencies, and overlap bounds (`python3` or `pytest`) | 全章 |

## 运行 Running

### Collective Simulation
```bash
# Ring 8 ranks, 1 MB, NVLink 450 GB/s, Simple protocol
python3 sim_collective.py ring --num-ranks 8 --msg-bytes 1048576 --link-bw 450

# Ring, LL128 protocol
python3 sim_collective.py ring --num-ranks 8 --msg-bytes 1048576 --link-bw 450 --protocol LL128

# Compare ring vs tree, all protocols
python3 sim_collective.py compare --num-ranks 8 --msg-bytes 1048576 --link-bw 450

# Cross-node: 50 GB/s 400G network
python3 sim_collective.py ring --num-ranks 8 --msg-bytes 1048576 --link-bw 50

# Message size sweep (1 KB to 1 GB)
python3 sim_collective.py ring --msg-range --num-ranks 8 --protocol LL128 --link-bw 450
```

### Overlap Simulation
```bash
# Timeline for 32 layers, 5 ms compute/layer (160 ms), 80 ms total comm, 8 buckets
python3 sim_overlap.py timeline --num-layers 32 --compute-time-ms 5.0 --comm-time-ms 80.0 --num-buckets 8

# Sweep: effect of bucket count (1..24)
python3 sim_overlap.py bucket-sweep --num-layers 32

# GPU-18 Ch 6 worked example (32 layers, 160 ms backward compute, 80 ms total all-reduce)
python3 sim_overlap.py example
```

### Tests
```bash
python3 test_collective.py
# or: pytest test_collective.py
```

## 预期输出 Expected Output

```
# Ring 8 ranks, 1 MB, NVLink 450 GB/s, Simple protocol
Collective: RING all-reduce
Protocol:    Simple
Ranks:       8
Message:     1024.0 KB
Steps:       14
Chunk:       128.0 KB

Timing:      0.018 ms
Algbw:       58.00 GB/s (actual)
Busbw:       101.51 GB/s (algbw × 2(n-1)/n, compare with link 450 GB/s)
Efficiency:  22.6%

# Overlap timeline: 32 layers × 5 ms = 160 ms compute, 80 ms total comm, 8 buckets
No overlap:          240.0 ms
Overlapped total:    170.0 ms
Exposed comm:        10.0 ms (12.5%)
Hidden comm:         70.0 ms (87.5%)
Speedup:             1.41x

# All 9 tests pass
9/9 tests passed
```

## 关键参数 Key Parameters

- **H100 NVLink4:** 450 GB/s single direction (intra-node)
- **400G network:** 50 GB/s single direction (cross-node)
- **Alpha (per-hop latency):** 1 µs default for Simple over NVLink; scaled by protocol (`LL: 0.6/3.4`, `LL128: 1.9/3.4`, `Simple: 1.0`)
- **Protocol bandwidth efficiency (Hu et al., arXiv 2507.04786):**
  - **Simple:** ~100% of link BW (memory-fence sync, highest per-hop latency, best for large messages)
  - **LL:** 50% in model (4 B data + 4 B flag per 8 B atomic store; 25%–50% in literature, lowest latency)
  - **LL128:** 93.75% (`120/128`, ~95% in literature; 120 B data + 8 B flag per 128 B atomic store, requires platform 128 B atomic write support)

## 模型与公式 Model & Formula

**Ring all-reduce (Patarasuk & Yuan 2009; nccl-tests `PERFORMANCE.md`):**
```
T_ring = 2(n-1) * (alpha + S / (n * B_eff))
algbw  = S / T_ring
busbw  = algbw * 2(n-1)/n   # bounded above by link_bw
```

**Tree depth (Double Binary Tree):** `depth = ceil(log2(n))`, `2 * depth` latency hops, pipelined bandwidth term `~2 * S / B_eff`.

**Bucketed overlap (`sim_overlap.py`):**
```
T_total = max(T_comp, T_comm) + min(T_comp, T_comm) / num_buckets
# Physically bounded: max(T_comp, T_comm) <= T_total <= T_comp + T_comm
```

## 参考 References

- **Hu et al. (2025):** "Demystifying NCCL: An In-depth Analysis of GPU Communication Protocols and Algorithms" (arXiv 2507.04786)
- **NVIDIA nccl-tests:** `doc/PERFORMANCE.md`
- **Patarasuk & Yuan (2009):** "Bandwidth Optimal All-Reduce Algorithms for Clusters"
- **Thakur et al. (2005):** "Optimization of Collective Communication Operations in MPICH"
- **Li et al. (VLDB 2020):** "PyTorch Distributed: Experiences on Accelerating Data Parallel Training"
- **MegaScale (arXiv 2402.15627):** Large-scale distributed training
