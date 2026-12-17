"""Capture pre-Verlet states and compare dynamic forces with rebuilt FP64.

All rows are diagnostics, with native force as the reference and the actual
virial in steps.tsv. The placeholder molecule/stress format columns are not
physical labels. Never use these files for training or heldout evaluation.
"""
from pathlib import Path
import json
import os
import subprocess
import sys
import numpy as np

root,model=map(Path,sys.argv[1:])
os.environ['RSP_TRACE']=str(root)
binary=root/'shell'
log=subprocess.check_output([binary,'md',model,'data/valid.xyz','2','20000','.5','.25'],text=True)
subprocess.run([binary,'dump',model,root/'frames.xyz',root/'static.tsv'],check=True)
s=np.loadtxt(root/'steps.tsv',skiprows=1)
v=np.loadtxt(root/'static.tsv').reshape(len(s),-1,12)
e=np.loadtxt(root/'static.tsv.ew')
assert v.shape[1]==5184 and np.isfinite(v).all() and np.isfinite(e).all()
rows=[]
for m,a,q in zip(s,v,e):
    step,drift,temp,energy,mx,i=m[:6]
    rec=dict(step=int(step),temperature=temp,drift=drift,force=mx,i=int(i))
    assert np.isclose(np.linalg.norm(a[int(i),9:12]),mx)
    for key,j,k in [('gpu32',3,1),('gpu64',6,11)]:
        rec[key]=dict(maxF=abs(a[:,9:12]-a[:,j:j+3]).max(),dE=energy-q[k],maxW=abs(m[6:]-q[k+1:k+10]).max())
    rows.append(rec)
print(json.dumps(dict(observed=log,rows=rows),indent=2,allow_nan=False))
