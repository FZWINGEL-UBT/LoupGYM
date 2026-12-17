"""Check actual moving-site FD at field knots, pair knots, tapers and cutoffs.

Two isolated O sites (p=0 outside local radius) let us place an exact shifted
profile knot. A separate H pair keeps a nonempty CSR even beyond the bridge.
A second panel attaches pitched outward H arms to exercise nonzero p and h.
All rows are diagnostic probes with format-only zero labels, never fit data.
"""
import json
from pathlib import Path
import struct
import subprocess
import sys
import numpy as np

root,model=map(Path,sys.argv[1:])
raw=model.read_bytes()
magic=raw[:4]
ns,H,mode,a,R,taper,offset=struct.unpack_from('<iii4d',raw,4 if magic==b'RSP1' else 12)
assert magic in (b'RSP1',b'RQB1',b'RQL1') and ns==2 and mode==3
coords=root/'knots.xyz'
dump=root/'knots.tsv'
info=[]
step=2.e-5
with coords.open('w') as stream:
    for arms in (False,True):
        tests=[('local',a),('local_taper',a-taper),('bridge',R),('guard',2.18)]
        tests.extend(('field',R*np.sqrt(k/16)) for k in range(1,16))
        if not arms:
            tests.extend(('pair',R*np.sqrt(s)) for k in range(1,29) if (a/R)**2<(s:=k*2.02/29-.51)<1)
        for name,r in tests:
            info.append((arms,name,r))
            for k in range(-2,3):
                x=4+r+k*step
                tail=[('H',3.2,4.55),('H',x+.81,3.44)] if arms else [('H',17.,17.),('H',18.4,17.)]
                stream.write('4\nLattice="24 0 0 0 24 0 0 0 24" Properties=species:S:1:pos:R:3:mol_id:I:1:REF_forces:R:3 REF_energy=0 REF_stress="_JSON [[0,0,0],[0,0,0],[0,0,0]]" pbc="T T T"\n')
                for i,(z,u,v) in enumerate([('O',4.,4.),('O',x,4.),*tail]):
                    stream.write(f'{z} {u:.16g} {v} 4 {i%2} 0 0 0\n')
subprocess.run([root/'shell','dump',model,coords,dump],check=True)
values=np.loadtxt(dump).reshape(len(info),5,4,12)
energy=np.loadtxt(str(dump)+'.ew').reshape(len(info),5,-1)[:,:,11]
assert np.isfinite(values).all() and np.isfinite(energy).all()
rows=[]
for j,(arms,name,r) in enumerate(info):
    m=values[j,2]
    actual=-m[1,6]-(m[3,6] if arms else 0)
    grad=energy[j]@np.array([1.,-8.,0.,8.,-1.])/(12*step)
    rows.append(dict(arms=arms,channel=name,r_A=r,analytic=actual,fd=grad,error=abs(actual-grad)))
summary=dict(count=len(rows),max_fd=max(x['error'] for x in rows),max_deployment=float(abs(values[:,:,:,3:6]-values[:,:,:,6:9]).max()),rows=rows)
print(json.dumps(summary,indent=2,allow_nan=False))
assert summary['max_fd']<1e-5
