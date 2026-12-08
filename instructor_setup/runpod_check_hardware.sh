#!/bin/bash
# Check that a RunPod pod got the hardware it was created with.
#
# RunPod sometimes hands out a "GPU pod" with no GPU attached, with the NVIDIA
# driver missing or broken, or with a far smaller disk than requested. Each of
# those otherwise surfaces much later, as an unrelated-looking failure in a pip
# install or in a participant's first cell.
#
# deploy_runpod.py sends this file to the pod and runs it at the start of every
# setup (a problem aborts the setup) and again in the post-setup check and
# --check. It only reads; it changes nothing on the pod.
#
# Usage: runpod_check_hardware.sh CONTAINER_DISK_GB VOLUME_DIR VOLUME_GB NEED_GPU
#   CONTAINER_DISK_GB  size requested for the container disk (mounted at /)
#   VOLUME_DIR         where the volume is mounted, e.g. /workspace
#   VOLUME_GB          size requested for the volume
#   NEED_GPU           1 to check the GPU and its driver, 0 for an API-only pod
#
# Prints a readable summary, then one machine-readable line:
#   CHECK_HARDWARE=<problems separated by "; ">     (empty when all is well)
# Exits 1 if there is any problem.
set -uo pipefail

usage="usage: runpod_check_hardware.sh CONTAINER_DISK_GB VOLUME_DIR VOLUME_GB NEED_GPU"
container_gb=${1:?$usage}
volume_dir=${2:?$usage}
volume_gb=${3:?$usage}
need_gpu=${4:?$usage}

problems=()

# Compare a mount's total size with what was requested. df rounds and file
# systems keep some space for themselves, so allow 10% below the request.
check_disk() {
    local name=$1 path=$2 want_gb=$3 have_gb
    have_gb=$(df -BG --output=size "$path" 2>/dev/null | tail -n 1 | tr -dc '0-9')
    if [ -z "$have_gb" ]; then
        problems+=("$name: cannot read the size of $path")
    elif [ "$have_gb" -lt $((want_gb * 9 / 10)) ]; then
        problems+=("$name is $have_gb GB, expected $want_gb GB")
    else
        echo "    $name: $have_gb GB"
    fi
}
check_disk "container disk" / "$container_gb"
# The volume must be a mount of its own: without one, /workspace is just a
# folder on the container disk, and everything in it is lost when the pod
# restarts. On a network volume df reports the whole storage cluster, not the
# pod's quota, so the size comparison there only catches a volume that is
# mounted and visibly too small.
if mountpoint -q "$volume_dir"; then
    check_disk "volume ($volume_dir)" "$volume_dir" "$volume_gb"
else
    problems+=("no volume mounted at $volume_dir")
fi

# The GPU, in the order the layers depend on each other: the driver's own tool,
# a device behind it, then a real allocation. nvidia-smi can report a healthy
# GPU on a host where creating a CUDA context still fails, so the last step
# puts a tensor on the device instead of trusting torch.cuda.is_available().
check_gpu() {
    local gpus cuda_error
    if ! command -v nvidia-smi >/dev/null 2>&1; then
        problems+=("nvidia-smi not found (NVIDIA driver not installed)")
        return
    fi
    if ! gpus=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1); then
        problems+=("nvidia-smi failed (no GPU, or a driver problem): $(echo "$gpus" | head -n 1)")
        return
    fi
    if [ -z "$gpus" ]; then
        problems+=("no GPU attached")
        return
    fi
    if ! cuda_error=$(python3 -c '
import torch
x = torch.randn(1024, 1024, device="cuda")
(x @ x).sum().item()
' 2>&1); then
        problems+=("GPU present but CUDA unusable: $(echo "$cuda_error" | tail -n 1)")
        return
    fi
    echo "    GPU: $(echo "$gpus" | paste -sd ';' -)"
}
if [ "$need_gpu" = 1 ]; then
    check_gpu
fi

# Join the problems with "; " for the caller to parse.
joined=""
for problem in "${problems[@]+"${problems[@]}"}"; do
    joined="${joined:+$joined; }$problem"
done
echo "CHECK_HARDWARE=$joined"
if [ -n "$joined" ]; then
    echo "    HARDWARE PROBLEM: $joined" >&2
    exit 1
fi
