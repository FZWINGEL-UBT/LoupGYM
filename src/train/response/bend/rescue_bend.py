"""Frozen diagnostic conditions of parent rescue.py, unchanged compiled RQL1."""
from pathlib import Path
import sys
import os
import subprocess
import json
import numpy as np
sys.path.insert(0,'/mnt/homes/zwingel/shell_water17')
from stage import frames,lattice
root,ck=map(Path,sys.argv[1:])
start=Path('rewind256/forward/start.xyz')
os.environ['RSP_TRACE']=str(root)
log=subprocess.check_output([root/'shell','md',ck,start,'1','512','.5','.25'],text=True)
steps=np.loadtxt(root/'steps.tsv',skiprows=1)
metrics=[]
for m,(text,rows) in zip(steps,frames(root/'frames.xyz')):
    x=np.array([row.split()[1:4] for row in rows],float)
    z=np.array([a[0] for a in rows]);h=lattice(text);inv=np.linalg.inv(h)
    d=(x-x[5079])@inv
    dx=(d-np.rint(d))@h
    r=np.linalg.norm(dx,axis=1)
    angle=np.rad2deg(np.arccos(dx[5080]@dx[5081]/(r[5080]*r[5081])))
    metrics.append(dict(step=int(m[0]),drift=m[1],T=m[2],E=m[3],O5079_H5080=r[5080],O5079_H5081=r[5081],angle_deg=angle,nH_under_1p28=int(np.sum((z=='H')&(r<1.28)))))
print(json.dumps(dict(observed=log,frames=metrics),allow_nan=False))
