"""Frozen intervention vs refit on the *same* captured frames, not a teacher score."""
from pathlib import Path
import struct
import subprocess
import sys
import json
import numpy as np

root,ck=map(Path,sys.argv[1:])
raw=ck.read_bytes()
assert raw[:4] in (b'RQB1',b'RQL1')
old=Path('ls342/model.shl').read_bytes()
assert old[:4]==b'RSP1' and raw[12:56]==old[4:48]

def evaluate(tag,binary,weights,frames):
    p=root/(tag+'.weights')
    p.write_bytes(weights)
    tsv=root/(tag+'.tsv')
    subprocess.run([binary,'dump',p,frames/'frames.xyz',tsv],check=True)
    p.unlink()
    v=np.loadtxt(tsv).reshape(-1,5184,12)
    e=np.loadtxt(str(tsv)+'.ew')
    assert np.isfinite(v).all() and np.isfinite(e).all()
    return v[:,:,6:9],e[:,11]


def omit_k(raw):
    start=48 if raw[:4]==b'RSP1' else 56
    w=np.frombuffer(raw,dtype='<f4',offset=start).copy()
    stride=143+68*32+1
    w[:2*stride].reshape(2,stride)[:,-32:]=0
    return raw[:start]+w.tobytes()

report={}
for frames in [Path('trace2'),*sorted(Path('.').glob('onset[0-9]'))]:
    s=np.loadtxt(frames/'steps.tsv',skiprows=1)
    if s[-1,0]==20000:continue
    base=np.loadtxt(frames/'static.tsv').reshape(-1,5184,12)[:,:,6:9]
    energy=np.loadtxt(frames/'static.tsv.ew')[:,11]
    cold,coldE=evaluate(frames.name+'-old-minus-k',str(Path('short').resolve()),omit_k(old),frames)
    hot,hotE=evaluate(frames.name+'-new-minus-k',root/'shell',omit_k(raw),frames)
    frozen,frE=evaluate(frames.name+'-frozen',root/'shell',raw[:12]+old[4:],frames)
    refit,rfE=evaluate(frames.name+'-refit',root/'shell',raw,frames)
    rows=[]
    for j,m in enumerate(s):
        i=int(m[5]);u=base[j,i]/np.linalg.norm(base[j,i])
        row=dict(step=int(m[0]),atom=i)
        for name,f,e,off,d in [('old',base,energy,cold,coldE),('frozen',frozen,frE,cold,coldE),('refit',refit,rfE,hot,hotE)]:
            row[name]=dict(E=e[j],q=e[j]-d[j],F_aligned=f[j,i]@u,q_aligned=(f[j,i]-off[j,i])@u,maxF=np.linalg.norm(f[j],axis=1).max())
        rows.append(row)
    report[frames.name]=rows
print(json.dumps(report,indent=2,allow_nan=False))
