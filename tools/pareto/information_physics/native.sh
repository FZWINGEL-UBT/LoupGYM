#!/usr/bin/env bash
# WSL correctness only. Stage compactP.loupt and edge.loupt in .run via Windows
# scp from the paths in ../shell_probe/targets.sha256. Never convert models here.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p .run/cache
cd .run
md=/mnt/d/Margraf/LoupMD-fasttiers
q=/mnt/d/Margraf/FastMACE/tools/ci/local_gpu.py
py=$HOME/environments/loupdft/bin/python
cache=$HOME/.cache/loupmd
off=$cache/bundles/MACE-OFF24_medium_1_8_efc88599df915a81.loup
mh=$cache/mace-mh-1_8_22_38_f02b0fc8ebb6ba85.loup
student=$md/plans/bond-student/weights/water_s23n05w_original.loupt
export TMPDIR=$PWD LOUP_CACHE_DIR=$PWD/cache LOUPMD_CACHE=$PWD/cache CUDA_CACHE_PATH=$PWD/cache
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-} PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH=/mnt/d/Margraf/LoupMD-release:../../shell_probe
run() {
    local purpose=$1
    shift
    python3 "$q" run --purpose "Loup Information: $purpose" --wait-minutes 240 -- "$@"
}
case ${1:-all} in
    build|all)
        python3 "$q" check --cpu-only
        nvcc=(/usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_120)
        "${nvcc[@]}" -I../../shell_oracle ../check.cu -o check
        "${nvcc[@]}" --split-compile=6 -DLOUPT_F64 -DLOUPT_NO_TC -I"$md/src/train/loupt" ../student.cu -lcublas -o student
        run 'moving H4 gradients' ./check > check.txt
        ;;
    water|curvature) ;;
    *) exit 2;;
esac
if [[ ${1:-all} == all || ${1:-all} == water ]]; then
    printf '%s  %s\n' 9f6962fc458f0f9a0e649dfda6b13d089cc026cc52cdd0da9aa2b13cd6419e8e "$student" \
      1e092b77d5b7ae120586937e634be57b540fc6953602b411651a0976550f6410 compactP.loupt | sha256sum -c -
    run 'OFF24 synthetic dimers' "$py" ../teacher.py "$off"
    run 's23n05w on dimers' ./student "$student" dimers_teacher.xyz water.bin
    run 'compactP on dimers' ./student compactP.loupt dimers_teacher.xyz compactP.bin
    run 'OFF24 angular derivative, exchange and image probes' "$py" ../water.py "$off"
fi
if [[ ${1:-all} == all || ${1:-all} == curvature ]]; then
    printf '%s  %s\n' 99ed64c28cfe30f6a132007a1e13c6880aae64b8bb5a175d3614bbdc61262d43 edge.loupt | sha256sum -c -
    run 'MH1 modal probes' "$py" ../curvature.py "$mh" "$md/.tmp_o/local_screen/data/sto/valid.xyz"
    run 'frozen edge curvature' ./student edge.loupt curvature.xyz edge.bin
fi
