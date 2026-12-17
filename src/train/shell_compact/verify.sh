#!/usr/bin/env bash
# Run inside a GPU reservation with the trained pilots and contact inputs in cwd.
set -euo pipefail
: "${DATA:?set DATA to the parent of sto and water}"
: "${BIN:=./compact}"
for sys in sto water; do
    modes=(0 15 19)
    if [[ $sys == sto ]]; then modes+=(4 5); fi
    for mode in "${modes[@]}"; do
        echo "$sys/$mode"
        "$BIN" check "$sys/$mode.cmp" "$DATA/$sys/valid.xyz"
    done
done
# Never let a change in parent modes expand the compact checkpoint layout.
for mode in 16 20 21; do
    if msg=$("$BIN" fit sto "$mode" 32 3.5 2.6 .65 42 1 .0035 "$DATA/sto" invalid.cmp 100 2>&1); then exit 1; fi
    [[ $msg == *'model or fit parameters'* ]] || { echo "$msg"; exit 1; }
done
if [[ -n ${OTHER_MODEL:-} ]]; then
    if msg=$("$BIN" score "$OTHER_MODEL" "$DATA/sto/valid.xyz" 2>&1); then exit 1; fi
    [[ $msg == *'invalid sparse shell checkpoint'* ]] || { echo "$msg"; exit 1; }
fi
for stem in sto/{Sr-O,Ti-O,dimer} water/data/{dimer,train_close,invariance}; do
    "$BIN" dump "${stem%%/*}/15.cmp" "$stem.xyz" "$stem.tsv"
done
