"""Re-run selected fits from receipt.json in a NEW subdirectory of shell_water17.

On an assigned host, copy this folder to /mnt/homes/zwingel/shell_water17/;
set COORDINATED=leto only with its owner's permission. For a fresh workspace:

    /mnt/homes/zwingel/environments/loupdft/bin/python replay.py replay1 wide240 wide0 wide21
    cd replay1
    bash run.sh audit aWide wide240
    bash run.sh moving motion wide240
    bash run.sh nve nWide wide240
    bash run.sh pair mirror wide21 wide0 290
    bash run.sh memcheck mWide wide240
    bash run.sh racecheck rWide wide240
    bash run.sh ablate maskWide wide240

Use stock240 long19 to replay the paired 240-epoch core comparison; long0,
long19, long20, long21 for the 4.0 Å local and window comparisons. Trained
reductions need not be bitwise deterministic. SHL1 is the parent's v4 baseline.
No test evaluations. Each GPU process goes through run.sh and its own guard.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess as sp
import sys


home = Path('/mnt/homes/zwingel')
source = Path(__file__).resolve().parent


def run(cmd, log=None, **extra):
    if log is None:
        sp.run(cmd, check=True, env={**os.environ, **extra})
    else:
        with open(log, 'w') as stream:
            sp.run(cmd, check=True, env={**os.environ, **extra}, stdout=stream)


def replay(name, selected):
    receipt = json.loads((source/'receipt.json').read_text())
    jobs = {k:receipt['fits'][k] for k in selected}
    target = home/'shell_water17'/name
    assert target.resolve().parent == home/'shell_water17'
    target.mkdir()
    for suffix in ('*.py','*.sh'):
        for path in source.glob(suffix):
            shutil.copyfile(path,target/path.name)
    os.chdir(target)
    tmp = str(target)
    os.environ.update(TMPDIR=tmp,TEMP=tmp,TMP=tmp,CUDA_CACHE_PATH=tmp+'/cache',XDG_CACHE_HOME=tmp+'/cache',
                      OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    run([sys.executable,'stage.py',home/'loupt_screen/data/water'],'stage.json')
    for split, expected in receipt['input_sha256'].items():
        assert sha256(Path('data',split+'.xyz').read_bytes()).hexdigest()==expected
    run([sys.executable,'contacts.py','pairs','data/train_close.xyz'],'train_close.json')
    run([sys.executable,'core.py'],'rational.json')
    engines = {'SHL1':home/'shell_exp17/shell-v4','SHW1':target/'core3','SHW2':target/'bands4'}
    for magic in sorted(set(fit['magic'] for fit in jobs.values())-{'SHL1'}):
        run(['bash','build.sh',engines[magic].name],RADIAL=str(int(magic=='SHW2')))
    for tag, fit in jobs.items():
        op, system, mode, hidden, R, L, taper, seed, epochs, peak, data, out, close = shlex.split(fit['command'])
        assert (op,system,data,out)==('fit','water','data','OUT')
        run(['bash','run.sh','fit',tag,mode,R,L,epochs,close,seed,peak,hidden,taper],
            SHELL_BIN=str(engines[fit['magic']]))
    run([sys.executable,'receipt.py'],'replayed.json')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory')
    p.add_argument('fits',nargs='+')
    args = p.parse_args()
    replay(args.directory,args.fits)
