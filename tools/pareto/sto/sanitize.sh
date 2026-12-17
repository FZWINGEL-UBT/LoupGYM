#!/usr/bin/env bash
# Run graph-on memory checks and graph-off race checks on a trained candidate.
set -euo pipefail
source ./race.sh
san=/mnt/homes/zwingel/benchmark-loup-20261112/prefix/toolchain/bin/compute-sanitizer
name=$1
out=$2
ck=$name/$name.loupt
export LOUPT_WS=1 LOUPT_WS_LITE=1 LOUPT_WS_DM=1 LOUPT_WS_MD=1 LOUPT_WS_MD_PART=1
export LOUPT_WS_MD_STEPS=3 LOUPT_WS_MD_WARM=1 LOUPT_WS_MD_TEMP=600 LOUPT_WS_MD_DT=1
LOUPT_WS_DG=$(awk '$1=="lmax" {print $2}' "$ck")
export LOUPT_WS_DG
guard
mkdir "$out"
sha256sum paired "$ck" "$D/valid.xyz" > "$out/hashes"
for tool in memcheck racecheck; do
    if [[ $tool == memcheck ]]; then export LOUPT_WS_MD_GRAPH=1; else export LOUPT_WS_MD_GRAPH=0; fi
    "$san" --tool "$tool" --error-exitcode 86 ./paired --name "$name" --load "$ck" \
        --train "$D/valid.xyz" --bench 1,1,1 --bench-steps 0 --q16 0 > "$out/$tool.log" 2>&1
    grep -E '^(RESULT_WS_MD|========= .*SUMMARY)' "$out/$tool.log"
done
