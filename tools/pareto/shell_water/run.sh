#!/usr/bin/env bash
# NFS cwd: shell_water17. First run stage.py $HOME/loupt_screen/data/water,
# then contacts.py pairs data/train_close.xyz > train_close.json.
set -euo pipefail
home=/mnt/homes/zwingel
host=$(hostname -s)
case $host in
    leeloo|trillian) ;;
    leto|murphy) [[ ${COORDINATED:-} == "$host" ]] || exit 75;;
    *) exit 2;;
esac
[[ $PWD == "$home"/shell_water17 || $PWD == "$home"/shell_water17/* ]]
modeldir=$PWD
held=$home/loupt_screen/data/water
py=$home/environments/loupdft/bin/python
san=$home/benchmark-loup-20261112/prefix/toolchain/bin/compute-sanitizer
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LD_LIBRARY_PATH=$home/loupt_screen/lib
export TZ=Europe/Berlin
mode=$1; tag=$2; shift 2
[[ $tag =~ ^[[:alnum:]_-]+$ && ! -e $tag ]]
if [[ $mode == fit ]]; then
    bin=${SHELL_BIN:-$home/shell_exp17/shell}
else
    parent=$1; shift
    ck=$modeldir/$parent/model.shl
    bin=${SHELL_BIN:-$modeldir/$parent/shell}
    [[ -s $ck ]]
fi
[[ -x $bin ]]
mem=4096
if [[ $mode == pair || $mode == bulk ]]; then mem=13000; fi
mkdir -p guards
log=guards/$tag.$host.$$.log
export TMPDIR=$PWD TMP=$PWD TEMP=$PWD
for i in 1 2 3; do
    sleep 1
    gpu=$(nvidia-smi --query-gpu=utilization.gpu,memory.free,clocks.sm,power.draw,driver_version,name --format=csv,noheader,nounits)
    apps=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader)
    printf '%s\n%s\n' "$gpu" "$apps" | tee -a "$log"
    IFS=, read -r u m _ <<<"$gpu"
    [[ $u =~ ^[0-9]+$ && $m =~ ^[[:space:]]*[0-9]+$ ]] && (( u < 90 && m >= mem )) || exit 75
    if [[ $mode == memcheck || $mode == racecheck ]]; then [[ -z $apps ]] || exit 75; fi
done
out=$PWD/$tag
mkdir "$out"
cp "$log" "$out/guard.log"
printf '%s\n' "$host" > "$out/host"
export TMPDIR=$out TEMP=$out TMP=$out LOUP_CACHE_DIR=$out/plans CUDA_CACHE_PATH=$out/cache XDG_CACHE_HOME=$out/cache
mkdir "$LOUP_CACHE_DIR" "$CUDA_CACHE_PATH"
sha=$(sha256sum "$bin" | cut -d' ' -f1)
mkdir -p binaries
if [[ ! -x binaries/$sha ]]; then cp "$bin" "$out/bin"; mv "$out/bin" binaries/"$sha"; fi
ln -s ../binaries/"$sha" "$out/shell"
bin=$out/shell
printf '%s  %s\n' "$sha" "$bin" | sha256sum --check
sha256sum "$bin" data/{valid,train_aug}.xyz > "$out/input.sha256"
if [[ $mode != fit ]]; then sha256sum "$ck" >> "$out/input.sha256"; fi
run() {
    local name=$1; shift
    printf '%q ' "$@" >> "$out/commands"; echo >> "$out/commands"
    "$@" > "$out/$name.log" 2>&1 || { tail -30 "$out/$name.log"; exit 1; }
    tail -2 "$out/$name.log"
}
analyze() {
    local key=$1 split=$2; shift 2
    sha256sum "$split" >> "$out/input.sha256"
    run "$key-dump" "$bin" dump "$ck" "$split" "$out/$key.tsv"
    "$py" contacts.py "$split" "$out/$key.tsv" "$@" > "$out/$key.json"
}
case $mode in
    fit)
        # fit TAG MODE R L EPOCHS [CLOSE_SCALE SEED LR H TAPER]
        run fit "$bin" fit water "$1" "${8:-32}" "$2" "$3" "${9:-.75}" "${6:-42}" "$4" "${7:-.003}" data "$out/model.shl" "${5:-100}"
        ck=$out/model.shl
        sha256sum "$ck" > "$out/model.sha256"
        run valid "$bin" score "$ck" data/valid.xyz
        run train_close "$bin" score "$ck" data/train_close.xyz;;
    audit)
        run check "$bin" check "$ck" data/valid.xyz
        analyze valid data/valid.xyz
        analyze train_close data/train_close.xyz train_close.json
        analyze invariance data/invariance.xyz
        analyze dimer data/dimer.xyz;;
    ablate)
        run ablate "$py" ablate.py "$out" "$ck";;
    moving)
        export SHELL_MD_CHECK=1
        run moving "$bin" md "$ck" data/valid.xyz 1 16 .5 .02
        grep -q '^moving_parity rebuild=1 ' "$out/moving.log";;
    lock)
        # One exact checkpoint, locked before exposure to either heldout score.
        mkdir heldout-lock
        sha256sum "$bin" "$ck" > heldout-lock/selected.sha256
        run test "$bin" score "$ck" "$held/teacher-test.xyz"
        sha256sum "$held/teacher-test.xyz" >> "$out/input.sha256"
        run close "$bin" check "$ck" "$held/close_test.xyz"
        "$py" contacts.py pairs "$held/close_test.xyz" > "$out/close_pairs.json"
        analyze close "$held/close_test.xyz" "$out/close_pairs.json";;
    bulk|nve)
        if [[ $mode == nve ]]; then repeat=2; steps=20000; else repeat=8; steps=${1:-32}; fi
        run "$mode" "$bin" md "$ck" data/valid.xyz "$repeat" "$steps" .5 .25;;
    pair)
        control=$modeldir/$1/model.shl
        sha256sum "$control" >> "$out/input.sha256"
        run pair "$bin" compare "$control" "$ck" data/valid.xyz 8 "${2:-640}" .5 .25;;
    memcheck|racecheck)
        if [[ $mode == racecheck ]]; then export SHELL_GRAPH_OFF=1; fi
        sha256sum "$san" >> "$out/input.sha256"
        "$san" --version > "$out/version"
        run "$mode" "$san" --error-exitcode 3 --tool "$mode" "$bin" md "$ck" data/valid.xyz 1 4 .5 .25;;
    *) exit 2;;
esac
nvidia-smi --query-gpu=clocks.sm,power.draw --format=csv,noheader > "$out/post.log"
touch "$out/done"
