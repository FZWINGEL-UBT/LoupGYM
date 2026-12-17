"""Approximate history reconstruction. This is NOT a saved pre-event history.

Use a common frame with equal-time ASE momenta, reverse all momenta, and
integrate with the identical list, potential, and timestep. Reverse again to
check reconstruction of the starting state on the same dynamical horizon.
"""
from pathlib import Path
import sys
import os
import subprocess
import json
import numpy as np
sys.path.insert(0,'/mnt/homes/zwingel/shell_water17')
from stage import frames,lattice,writeframe
root,ck=map(Path,sys.argv[1:])


def state(src):
    hdr,rows=src
    return lattice(hdr),np.array([row.split()[1:4]+row.split()[5:8] for row in rows],float)


def advance(name,initial,steps):
    path=root/name;path.mkdir()
    hdr,rows=initial
    with (path/'start.xyz').open('w') as stream:
        out=[]
        for row in rows:
            vals=row.split();vals[5:8]=[str(-float(q)) for q in vals[5:8]];out.append(' '.join(vals)+'\n')
        writeframe(stream,hdr,out)
    os.environ['RSP_TRACE']=str(path)
    log=subprocess.check_output([root/'shell','md',ck,path/'start.xyz','1',str(steps),'.5','.25'],text=True)
    subprocess.run([root/'shell','dump',ck,path/'frames.xyz',path/'static.tsv'],check=True)
    f=list(frames(path/'frames.xyz'));s=np.loadtxt(path/'steps.tsv',skiprows=1)
    metrics=[]
    for (header,lines),m in zip(f,s):
        h,x=state((header,lines));inv=np.linalg.inv(h)
        z=np.array([a[0] for a in lines])
        d=(x[:,:3]-x[5079,:3])@inv
        r=np.linalg.norm((d-np.rint(d))@h,axis=1)
        metrics.append(dict(step=int(m[0]),drift=m[1],E=m[3],O5079_H5080=r[5080],O5079_H5081=r[5081],nH_under_1p28=int(np.sum((z=='H')&(r<1.28)))))
    return f[-1],dict(observed=log,rows=metrics)

initial=next(row for i,row in enumerate(frames(Path('trace2/frames.xyz'))) if i==1)
length=int(os.getenv('HORIZON','64'))
past,reverse=advance('reverse',initial,length)
end,forward=advance('forward',past,reverse['rows'][-1]['step'])
h,x=state(initial);y=state(end)[1]
u=(x[:,:3]-y[:,:3])@np.linalg.inv(h)
dr=np.linalg.norm((u-np.rint(u))@h,axis=1)
print(json.dumps(dict(reverse=reverse,forward=forward,max_position_A=dr.max(),rms_position_A=np.sqrt(np.mean(dr*dr)),
                      max_momentum=float(abs(x[:,3:]-y[:,3:]).max())),indent=2,allow_nan=False))
