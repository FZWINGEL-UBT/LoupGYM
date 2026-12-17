#!/usr/bin/env bash
# Invoke under the workstation admission policy or local_gpu.py run. No MD timing.
set -euo pipefail
system=$1
mode=$2
out=$3
case "$system" in
    sto) r=3.5; l=2.6; taper=.65; epochs=60; lr=.0035; close=100;;
    water) r=3.6; l=4.8; taper=.75; epochs=35; lr=.003; close=3;;
    *) exit 2;;
esac
: "${DATA:?set DATA to the parent of sto and water}"
: "${BIN:=./compact}"
"$BIN" fit "$system" "$mode" 32 "${R:-$r}" "${L:-$l}" "${TAPER:-$taper}" "${SEED:-42}" "${EPOCHS:-$epochs}" "${LR:-$lr}" "$DATA/$system" "$out" "${CLOSE:-$close}"
"$BIN" check "$out" "$DATA/$system/valid.xyz"
sha256sum "$out"
