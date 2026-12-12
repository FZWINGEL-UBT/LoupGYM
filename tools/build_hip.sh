#!/bin/bash
# Build LoupGYM native training libraries for AMD GPUs (ROCm / HIP) from the same single-source CUDA/HIP files.
#   tools/build_hip.sh                          # all 3 training libs for gfx90a (MI200), gfx942 (MI300), gfx1100 (RDNA3)
#   tools/build_hip.sh --all                    # all 3 training libs + loupstrain_cli
#   HIP_ARCH=gfx942 tools/build_hip.sh --all    # single target (e.g., MI300)
# Objects and libraries: build/hip/<targets-joined-by-hyphen>/; load from Python via
# LOUP_ARCH=<that folder name> or LOUP_GPU=hip.
set -euo pipefail
cd "$(dirname "$0")/.."

export ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
export PATH="$ROCM_PATH/bin:$PATH"
HIP_ARCH="${HIP_ARCH:-gfx90a,gfx942,gfx1100}"
JOBS="${JOBS:-12}"

targets=()
for arg in "$@"; do
  case "$arg" in
    --all)
      targets+=(hip-all)
      ;;
    *)
      targets+=("$arg")
      ;;
  esac
done

exec make -j"$JOBS" GPU=hip ROCM_PATH="$ROCM_PATH" HIP_ARCH="$HIP_ARCH" "${targets[@]}"
