#!/usr/bin/env bash
# One-click profiling script: nsys cuda_gpu_trace + targeted ncu on a GPU workload.
# 对应 GPU-14 第 2、4、8、9 章：先抓 nsys 时间线，再对少量热点核抓 ncu；抓 ncu 前注意暂停 DCGM。

set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT_DIR="${SCRIPT_DIR}/profile_output"
WORKLOAD="${1:-${SCRIPT_DIR}/gpu_workload.py}"
WORKLOAD_ID="${2:-4}"
NCU_LAUNCH_COUNT="${3:-5}"

mkdir -p "$OUTPUT_DIR"

echo "GPU Profiling Script"
echo "===================="
echo "Workload: $WORKLOAD (ID: $WORKLOAD_ID)"
echo "Output:   $OUTPUT_DIR"
echo ""

if ! command -v nsys &> /dev/null; then
    echo "Error: nsys not found. Install NVIDIA Nsight Systems." >&2
    exit 1
fi

if ! command -v ncu &> /dev/null; then
    echo "Error: ncu not found. Install NVIDIA Nsight Compute." >&2
    exit 1
fi

# Note: if dcgm-exporter is active on the node, pause DCGM profiling counters before Nsight:
#   sudo dcgmi profile --pause   (and resume afterwards with: sudo dcgmi profile --resume)

# Stage 1: Nsight Systems timeline (low overhead) + cuda_gpu_trace CSV (with Start (ns) & Duration (ns))
echo "Stage 1: Nsight Systems (timeline + cuda_gpu_trace CSV)"
NSYS_BASE="${OUTPUT_DIR}/profile_nsys"
nsys profile \
    --trace=cuda,cudnn,nvtx \
    --force-overwrite=true \
    --output="${NSYS_BASE}" \
    python3 "$WORKLOAD" "$WORKLOAD_ID"

NSYS_CSV="${OUTPUT_DIR}/profile_nsys_cuda_gpu_trace.csv"
nsys stats \
    --report cuda_gpu_trace \
    --format csv \
    --output "${OUTPUT_DIR}/profile_nsys" \
    "${NSYS_BASE}.nsys-rep"

echo "✓ Nsys trace CSV: ${NSYS_CSV}"
echo ""

# Stage 2: Targeted Nsight Compute replay (limit launch count with -c to avoid profiling hundreds of kernels)
echo "Stage 2: Nsight Compute (targeted -c ${NCU_LAUNCH_COUNT} launches)"
NCU_CSV="${OUTPUT_DIR}/profile_ncu.csv"
ncu --set full \
    --nvtx \
    --launch-count "${NCU_LAUNCH_COUNT}" \
    --csv \
    --log-file "${NCU_CSV}" \
    python3 "$WORKLOAD" "$WORKLOAD_ID"

echo "✓ NCU CSV: ${NCU_CSV}"
echo ""
echo "Next:"
echo "  python3 ${SCRIPT_DIR}/sim_prof_parse.py nsys --csv ${NSYS_CSV}"
