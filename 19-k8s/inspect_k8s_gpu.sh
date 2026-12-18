#!/usr/bin/env bash
set -Eeuo pipefail

# Inspect Kubernetes GPU resources, authentic NFD/GPU-Operator labels, and topology
# Read-only operations using kubectl.
# Usage: ./inspect_k8s_gpu.sh [node-name]
#
# Authentic labels & resource fields checked:
#   - Node resources (k8s-device-plugin):
#       status.capacity["nvidia.com/gpu"], status.allocatable["nvidia.com/gpu"]
#   - GPU Feature Discovery / NFD labels (NVIDIA GPU Operator):
#       nvidia.com/gpu.product, nvidia.com/gpu.count, nvidia.com/gpu.memory,
#       nvidia.com/gpu.family, nvidia.com/cuda.driver-version.major
#   - Kubernetes topology labels:
#       topology.kubernetes.io/zone, topology.kubernetes.io/region
#
# Dependencies: kubectl configured to access a Kubernetes cluster

NODE="${1:-}"

if [[ -z "$NODE" ]]; then
    echo "Usage: $0 <node-name>"
    echo ""
    echo "List all nodes with GPU product, zone, capacity, and allocatable GPUs:"
    kubectl get nodes -o custom-columns=\
'NAME:.metadata.name,PRODUCT:.metadata.labels.nvidia\.com/gpu\.product,ZONE:.metadata.labels.topology\.kubernetes\.io/zone,GPU_CAP:.status.capacity.nvidia\.com/gpu,GPU_ALLOC:.status.allocatable.nvidia\.com/gpu' \
        2>/dev/null || echo "  (kubectl unavailable or no nodes found)"
    exit 1
fi

echo "==================================================================="
echo "Node: $NODE"
echo "==================================================================="

echo ""
echo "--- Capacity vs Allocatable (nvidia.com/gpu) ---"
kubectl get node "$NODE" -o custom-columns=\
'NAME:.metadata.name,CAPACITY:.status.capacity.nvidia\.com/gpu,ALLOCATABLE:.status.allocatable.nvidia\.com/gpu' \
    2>/dev/null || echo "  (No GPU capacity/allocatable info)"

echo ""
echo "--- Authentic GPU Operator / NFD & Topology Labels ---"
kubectl get node "$NODE" \
    -o go-template='{{range $k, $v := .metadata.labels}}{{printf "%s=%s\n" $k $v}}{{end}}' \
    2>/dev/null | grep -E '^(nvidia\.com/gpu\.|nvidia\.com/cuda\.|feature\.node\.kubernetes\.io/|topology\.kubernetes\.io/)' | sort \
    || echo "  (No GPU/NFD/topology labels found)"

echo ""
echo "--- NVIDIA GPU Operator Pods (gpu-operator namespace) ---"
kubectl get pods -n gpu-operator -o wide 2>/dev/null | head -20 || echo "  (GPU Operator not installed)"

echo ""
echo "--- Device Plugin & Allocated Resources ---"
kubectl describe node "$NODE" 2>/dev/null | grep -A 5 "nvidia.com/gpu" || echo "  (No nvidia.com/gpu resources)"

echo ""
echo "--- Pods requesting nvidia.com/gpu on this node ---"
kubectl get pods --all-namespaces --field-selector spec.nodeName="$NODE" \
    -o jsonpath='{range .items[*]}{.metadata.namespace}{"\t"}{.metadata.name}{"\t"}{.spec.containers[*].resources.limits.nvidia\.com/gpu}{"\n"}{end}' \
    2>/dev/null | awk -F'\t' '$3 != ""' || echo "  (No GPU pods on this node)"

echo ""
echo "==================================================================="
