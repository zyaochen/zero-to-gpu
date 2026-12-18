#!/usr/bin/env bash
#
# GPU-17 RDMA Network: Cross-machine RDMA WRITE bandwidth measurement with perftest (ib_write_bw)
#
# Prerequisites: OFED / rdma-core with linux-rdma/perftest (ib_write_bw), two machines with RoCEv2/IB NICs.
# Reference: https://github.com/linux-rdma/perftest
#
# Usage on server (receiver):
#   $ ./gpu_perftest_bw.sh server [message_size_bytes|all] [duration_sec]
#
# Usage on client (sender):
#   $ ./gpu_perftest_bw.sh client <server_ip> [message_size_bytes|all] [duration_sec]
#
# Optional environment overrides:
#   RDMA_DEV=mlx5_0   IB/RoCE HCA device name (passed to -d)
#   RDMA_PORT=1       HCA port number (passed to -i)
#   GID_INDEX=3       RoCEv2 GID index from show_gids.sh (passed to -x)
#   CUDA_DEV=0        If set, enable GPUDirect RDMA via --use_cuda=<id>
#   DRY_RUN=1         Print the exact ib_write_bw command without executing it
#
# Note: This script has not been executed on live RDMA hardware in this repo.

set -Eeuo pipefail

MODE="${1:-}"
RDMA_DEV="${RDMA_DEV:-mlx5_0}"
RDMA_PORT="${RDMA_PORT:-1}"
GID_INDEX="${GID_INDEX:-3}"
CUDA_DEV="${CUDA_DEV:-}"
DRY_RUN="${DRY_RUN:-0}"

function show_usage() {
    cat <<EOF
Usage:
  $0 server [message_size_bytes|all] [duration_sec]
  $0 client <server_ip> [message_size_bytes|all] [duration_sec]

Arguments:
  server               Start ib_write_bw in listening mode
  client               Connect to <server_ip> and run ib_write_bw
  message_size_bytes   Payload size in bytes (default: 1048576 = 1 MiB) or "all" for -a sweep
  duration_sec         Test duration in seconds (default: 10, passed to -D)

Environment overrides:
  RDMA_DEV=mlx5_0  RDMA_PORT=1  GID_INDEX=3  CUDA_DEV=<gpu_id>  DRY_RUN=1
EOF
    exit 1
}

function check_perftest() {
    if [[ "$DRY_RUN" != "1" ]] && ! command -v ib_write_bw &> /dev/null; then
        echo "ERROR: ib_write_bw (perftest) not found. Install with: apt-get install perftest" >&2
        exit 1
    fi
}

function build_cmd() {
    local msg_size="$1"
    local duration="$2"
    local target_ip="${3:-}"

    CMD=(
        ib_write_bw
        -d "$RDMA_DEV"
        -i "$RDMA_PORT"
        -x "$GID_INDEX"
        -c RC
        -D "$duration"
        --report_gbits
    )

    if [[ "$msg_size" == "all" ]]; then
        CMD+=(-a)
    else
        CMD+=(-s "$msg_size")
    fi

    if [[ -n "$CUDA_DEV" ]]; then
        CMD+=(--use_cuda="$CUDA_DEV")
    fi

    if [[ -n "$target_ip" ]]; then
        CMD+=("$target_ip")
    fi
}

function run_cmd() {
    if [[ "$DRY_RUN" == "1" ]]; then
        printf '[dry-run] %s\n' "${CMD[*]}"
    else
        "${CMD[@]}"
    fi
}

case "$MODE" in
    server)
        MESSAGE_SIZE="${2:-1048576}"
        DURATION="${3:-10}"
        check_perftest
        build_cmd "$MESSAGE_SIZE" "$DURATION"
        echo "Starting ib_write_bw server (dev=$RDMA_DEV port=$RDMA_PORT gid=$GID_INDEX size=$MESSAGE_SIZE duration=${DURATION}s)..."
        run_cmd
        ;;
    client)
        SERVER_IP="${2:-}"
        if [[ -z "$SERVER_IP" ]]; then
            echo "ERROR: client mode requires <server_ip>" >&2
            show_usage
        fi
        MESSAGE_SIZE="${3:-1048576}"
        DURATION="${4:-10}"
        check_perftest
        build_cmd "$MESSAGE_SIZE" "$DURATION" "$SERVER_IP"
        echo "Starting ib_write_bw client to $SERVER_IP (dev=$RDMA_DEV port=$RDMA_PORT gid=$GID_INDEX size=$MESSAGE_SIZE duration=${DURATION}s)..."
        run_cmd
        ;;
    *)
        show_usage
        ;;
esac
