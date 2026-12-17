#!/usr/bin/env bash
# WSL correctness only. Stage atlas' boxes.npz in .run via Windows scp.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p .run/cache
cd .run
py=$HOME/environments/loupdft/bin/python
bank=$HOME/.cache/loupmd/bundles/MACE-OFF24_medium_1_8_efc88599df915a81.loup
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH=/mnt/d/Margraf/LoupMD-release:../../information_physics:..
export TMPDIR=$PWD LOUP_CACHE_DIR=$PWD/cache LOUPMD_CACHE=$PWD/cache CUDA_CACHE_PATH=$PWD/cache
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
case ${1:-} in
  bridge|support)
    python3 /mnt/d/Margraf/FastMACE/tools/ci/local_gpu.py run --purpose "Loup-R OFF24 $1 probes" --wait-minutes 240 -- "$py" ../labels.py "$1" "$bank"
    ;;
  bend)
    train=/mnt/d/Margraf/LoupMD-fasttiers/.tmp_o/local_screen/data/water/train_aug.xyz
    guard=/mnt/d/Margraf/FastMACE/tools/ci/local_gpu.py
    python3 "$guard" check --cpu-only
    "$py" ../bend.py "$train"
    python3 "$guard" run --purpose "Loup-R matched water bend and replay labels" --wait-minutes 240 -- "$py" ../bend.py "$train" "$bank"
    ;;
  angles) "$py" ../angle.py;;
  angle_teacher)
    python3 /mnt/d/Margraf/FastMACE/tools/ci/local_gpu.py run --purpose "Loup-R frozen restart angular OFF24" --wait-minutes 240 -- "$py" ../angle.py "$bank"
    ;;
  analyse) "$py" ../report.py;;
  preflight) "$py" -c 'from spectrum import verify; from panels import scans; verify(); print(scans()[-1])';;
  *) echo 'Usage: bash run.sh preflight|bridge|support|analyse|angles|angle_teacher|bend' >&2; exit 2;;
esac
