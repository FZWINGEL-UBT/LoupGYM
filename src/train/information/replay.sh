#!/usr/bin/env bash
# Run from a fresh loupi_fast17 root. Stage engine and pareto as in build.sh,
# refs/{water_radial4_calibrated_table.loupt,water_radial4_basis.txt} from
# LoupMD-fasttiers/plans/bond-student/weights. Holdout access only after lock.
# Separate L4 archive: colab.json, regenerated offline from the run root with
# python3 colab.py > colab.json. Use pair-specific means, not pooled names.
set -euo pipefail
export TMPDIR=$PWD/tmp OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=/mnt/homes/zwingel/environments/loupdft/bin/python
function run { bash run.sh "$@"; }
function convert { "$py" rank.py "$1" "$2.loupt" "$3.loupt"; }
function project { "$py" pareto/water/transfer.py "$1/$1.loupt" "refs/$2.loupt" --inner "$3" --outer "$4"; }
case $1 in
train)
    mkdir -p tmp
    cp ../loupt_screen/out/s23n05w*/*.loupt refs/base.loupt
    cp ../loupt_screen/out/s23n04w*/*.loupt refs/h16.loupt
    bash build.sh sm_89
    bash build.sh sm_80
    convert table refs/water_radial4_calibrated_table refs/rad4
    convert reduce refs/rad4 refs/single
    run fit rank48 single 70 .0015 42
    run fit wide48 rad4 70 .0015 42
    run score valid48 valid base rank48 wide48
    run pair screen48 256 wide48 rank48
    project rank48 rank50 3.42 5
    project wide48 wide50 3.42 5
    STRESS=120 MOL=7 run fit rank50p rank50 110 .00145 43
    STRESS=120 MOL=7 run fit wide50p wide50 110 .00145 43
    run score v50p valid rank50p wide50p
    run pair screen50p 192 base rank50p
    convert widen refs/h16 refs/nwide
    convert reduce refs/nwide refs/nrank
    run fit ir16 nrank 90 .0016 42
    run fit iw16 nwide 90 .0016 42
    run score vh16 valid ir16 iw16
    run pair sh16 192 iw16 ir16
    project rank50p rank485 3.30 4.85
    project wide50p wide485 3.30 4.85
    STRESS=100 MOL=7 run fit fast1 rank485 120 .0014 44
    STRESS=100 MOL=7 run fit fast2 wide485 120 .0014 44
    run calibrate fit1 fast1
    run calibrate fit2 fast2
    run score vfast valid fast1 fast2 fit1 fit2;;
locked)
    run score signed valid base rank48 rank50p fast1 fit1 fast2 fit2
    run score test teacher-test base fit1 fit2
    run score close close_test base fit1 fit2
    run score dimer dimers base fit1 fit2
    run fd fd1 fit1
    run fd fd2 fit2
    run sanitize mem1 fit1
    for model in fit1 fit2 base; do run nve "nve_$model" 20000 "$model"; done
    for control in base fit2; do
        run pair "${control}_first" 832 "$control" fit1
        run pair "${control}_last" 832 fit1 "$control"
    done;;
constants)
    for mask in 1 2 3; do I6_CONSTANT=$mask run fit "fix$mask" rad4 70 .0015 42; done
    run score vfix valid fix1 fix2 fix3 wide48;;
*) exit 2;;
esac
