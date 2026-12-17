#!/usr/bin/env bash
# NFS cwd: binary 'shell', staged dependencies and this src/train/shell tree.
set -euo pipefail
[[ $PWD == /mnt/homes/zwingel/* ]]
export TMPDIR=$PWD/tmp LD_LIBRARY_PATH=/mnt/homes/zwingel/loupt_screen/lib CUDA_CACHE_PATH=$PWD/tmp/cache
mkdir -p tmp logs sto
D=${DATA:-/mnt/homes/zwingel/loupt_screen/data/sto}
X=${START:-$D/valid.xyz}
exe=${EXE:-./shell-v4}
small=${SMALL:-/mnt/homes/zwingel/loup-f-radial/v1/sto-40.xyz}
contacts=${CONTACTS:-/mnt/homes/zwingel/pareto_dec17/relay/lift/gatesE}
guard(){
    local u m line
    hostname -s
    for i in 1 2 3; do
        sleep 1
        nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
        line=$(nvidia-smi --query-gpu=utilization.gpu,memory.free,clocks.sm,power.draw,driver_version,name --format=csv,noheader,nounits)
        echo "$line"
        IFS=, read -r u m _ <<<"$line"
        (( u < 90 && m >= ${FREE_MIB:-6500} )) || return 75
    done
}
run(){
    local log=logs/$1;shift
    { guard && { printf 'run '; printf '%q ' "$@";echo; "$@"; }; } 2>&1 | tee "$log"
}
case $1 in
 fit)
    shift;tag=$1;epochs=$2;radius=$3;taper=$4;shift 4
    for mode;do
        id=$tag-$mode;model=sto/$id.shl
        run "$id.fit" "$exe" fit sto "$mode" "${H:-32}" "$radius" "${L:-2.6}" "$taper" "${SEED:-42}" "$epochs" "${LR:-.0035}" "$D" "$model" 100
        sha256sum "$model" >logs/"$id".sha
    done;;
 check|dump|screen|nve|test|san|small|images|close|frozen)
    task=$1;shift
    for id;do
        model=sto/$id.shl
        case $task in
         check)run "$id.check" "$exe" check "$model" "$D/valid.xyz";;
         dump)run "$id.dump" "$exe" dump "$model" "$D/valid.xyz" sto/"$id".tsv;;
         frozen)run "$id.frozen" python3 src/train/shell/frozen.py "$exe" "$model" "$D/valid.xyz";;
         test)run "$id.test" "$exe" score "$model" "$D/teacher-test.xyz";;
         screen)run "$id.screen" "$exe" md "$model" "$X" 10 "${STEPS:-80}" 1 .25;;
         nve)run "$id.nve" "$exe" md "$model" "$X" 1 "${STEPS:-10000}" "${DT:-1}" .25;;
         small)
            for seed in ${SEEDS:-42 43 44};do
                SHELL_THERMAL_SEED=$seed run "$id.small$seed-${DT:-1}" "$exe" md "$model" "$small" 1 "${STEPS:-10000}" "${DT:-1}" .5
            done;;
         images)SHELL_MD_CHECK=1 SHELL_THERMAL_SEED=42 run "$id.images" "$exe" md "$model" "$small" 1 16 1 .03;;
         close)
            for pair in Sr-O Ti-O;do
                run "$id.$pair" "$exe" dump "$model" "$contacts/$pair.xyz" sto/"$id.$pair".tsv
            done;;
         san)run "$id.memcheck" compute-sanitizer --error-exitcode 4 --tool memcheck "$exe" md "$model" "$X" 1 3 1 .01
             SHELL_GRAPH_OFF=1 run "$id.racecheck" compute-sanitizer --error-exitcode 4 --tool racecheck "$exe" md "$model" "$X" 1 3 1 .01;;
        esac
    done;;
 pair)
    export CUDA_CACHE_PATH LOUP_CACHE_DIR
    CUDA_CACHE_PATH=$(mktemp -d "$PWD/tmp/driver.XXXXXXXX")
    LOUP_CACHE_DIR=$(mktemp -d "$PWD/tmp/loup.XXXXXXXX")
    run "$2-$3.pair" "$exe" compare sto/"$2".shl sto/"$3".shl "$X" 10 "${STEPS:-480}" 1 .25;;
 *)exit 2;;
esac
