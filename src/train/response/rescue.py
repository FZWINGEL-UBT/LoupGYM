"""Start at the same reconstructed geometry and equal-time momenta.

Test whether the learned path still detaches these H atoms and hits the
original drift trigger. No geometry, labels, or optimizer updates from the
failure history are used to fit either model. Use direct deployed binary
for a 10ps NVE start and the trace instrument for onset/512-step witnesses.
"""
from pathlib import Path
import sys
import os
import subprocess
import json
import re
import numpy as np
sys.path.insert(0,'/mnt/homes/zwingel/shell_water17')
from stage import frames,lattice
root,ck=map(Path,sys.argv[1:])
raw=ck.read_bytes();old=Path('ls342/model.shl').read_bytes()
assert raw[:4] in (b'RQB1',b'RQL1',b'RSP1')
horizon=int(os.environ.get('HORIZON','256'))
start=Path(f'rewind{horizon}/forward/start.xyz')


def run(tag,weights,production):
    p=root/(tag+'.weights');p.write_bytes(weights)
    def md(binary,steps):
        return subprocess.check_output([binary,'md',p,start,'1',str(steps),'.5','.25'],text=True)
    metrics={}
    for steps in [horizon,512]:
        case=root/(tag+str(steps));case.mkdir()
        os.environ['RSP_TRACE']=str(case)
        log=md(root/'shell',steps)
        text,rows=list(frames(case/'frames.xyz'))[-1]
        x=np.array([row.split()[1:4] for row in rows],float)
        z=np.array([a[0] for a in rows]);h=lattice(text);inv=np.linalg.inv(h)
        d=(x-x[5079])@inv
        dx=(d-np.rint(d))@h
        r=np.linalg.norm(dx,axis=1)
        angle=np.rad2deg(np.arccos(dx[5080]@dx[5081]/(r[5080]*r[5081])))
        s=np.loadtxt(case/'steps.tsv',skiprows=1)[-1]
        metrics[steps]=dict(step=int(s[0]),drift=s[1],T=s[2],E=s[3],O5079_H5080=r[5080],O5079_H5081=r[5081],angle_deg=angle,nH_under_1p28=int(np.sum((z=='H')&(r<1.28))),observed=log)
    if production and metrics[512]['step']==512:
        log=md(str(Path(production).resolve()),20000)
        metrics['nve']={k:float(v) for k,v in re.findall(r'(steps|dt_fs|T_K|drift_meV_atom|max_abs_drift_meV_atom|slope_meV_atom_ps)=(\S+)',log)}
    if production and tag=='frozen':
        for split in ('valid','train_aug'):
            metrics[split]=subprocess.check_output([str(Path(production).resolve()),'score',p,'data/'+split+'.xyz'],text=True).strip()
    p.unlink()
    return metrics


if raw[:4]==b'RSP1':report=dict(original=run('original',old,None))
else:
    prod='bound' if raw[:4]==b'RQB1' else 'lower'
    assert raw[12:56]==old[4:48]
    report=dict(frozen=run('frozen',raw[:12]+old[4:],prod),refit=run('refit',raw,prod))
print(json.dumps(report,indent=2,allow_nan=False))
