"""Frozen inference reliance, not a refit. Preserve the local encoder and core."""
from pathlib import Path
import json
import struct
import subprocess
import sys
import numpy as np

root, model = map(Path, sys.argv[1:])
raw=model.read_bytes()
magic=raw[:4]
start=4 if magic==b'RSP1' else 12
ns,H,mode,a,R,taper,offset=struct.unpack_from('<iii4d',raw,start)
assert magic in (b'RSP1',b'RQB1',b'RQL1') and ns==2 and mode==3
out=143+66*H+1
stride=out+2*H
params=np.frombuffer(raw,offset=start+44,dtype='<f4')
assert params.size==2*stride+64+192+256
report={'local_A':a,'long_A':R,'filter':params[2*stride:2*stride+64].reshape(4,16).tolist()}
for what in ('all','without_k','without_a','without_collective','without_bridge','without_phi','without_psi','local_only'):
    w=params.copy()
    sites=w[:2*stride].reshape(2,stride)
    radial=w[2*stride+64:-256].reshape(3,2,32)
    if what in ('without_k','without_collective','local_only'):sites[:,out+H:]=0
    if what in ('without_a','without_collective','local_only'):sites[:,out:out+H]=0
    if what in ('without_bridge','without_phi','local_only'):radial[:,0]=0
    if what in ('without_bridge','without_psi','local_only'):radial[:,1]=0
    path=root/'masked.shl'
    path.write_bytes(raw[:start+44]+w.tobytes())
    row=subprocess.check_output([root/'shell','score',path,'data/valid.xyz'],text=True)
    report[what]={k:float(v) for k,v in (item.split('=') for item in row.split()[1:])}
    path.unlink()
print(json.dumps(report,indent=2,allow_nan=False))
