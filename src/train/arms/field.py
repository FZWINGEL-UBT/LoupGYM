"""Independent training diagnostic: actual learned packets vs I1 teacher contrasts.

Use a deterministic subsample of unperturbed training frames and the supplied
OHH ordering solely to identify the two probe locations, not during inference.
No test/validation structures, regression coefficients or trajectory labels.
"""
from pathlib import Path
import json
import struct
import sys

import numpy as np
from probes import frames, load
from stage import lattice


def norm2(x):
    return np.einsum('...i,...i->...', x,x)


def switch(t):
    x=np.clip(t,0,1)
    return x**3*(10+x*(6*x-15))


def taper(r,a,b,c,d):
    return switch((r-a*a)/(b*b-a*a))*switch((d*d-r)/(d*d-c*c))


def gather(i,x):
    out=np.zeros((648,*x.shape[1:]))
    np.add.at(out,i,x)
    return out


def packets(dx,r2,p,R,taper_A,only_O):
    i,j=np.where((r2<R*R)&(r2>0))
    z=(i%3!=0).astype(int);b=(j%3!=0).astype(int)
    s=r2[i,j]
    pair=z+b
    cutoff=np.array([1.6,.65,1.])[pair]
    begin=np.array([2.18,.81,1.24])[pair]
    tau2=np.array([2.8,1.15,1.9])[pair]**2
    y=12*s*(R*R+tau2)/(R*R*(s+tau2))
    k=np.minimum(y.astype(int),11);a=y-k;v=1-a
    weights=np.stack([v**3,4+a*a*(3*a-6),4+v*v*(3*v-6),a**3],1)/6
    weights*=taper(s,cutoff,begin,R-taper_A,R)[:,None]
    f=np.zeros((len(i),4))
    for d in range(4):
        f+=p[z[:,None],60*b[:,None]+15*np.arange(4)+k[:,None]+d]*weights[:,d,None]
    if only_O:
        f[b==1]=0
    x=dx[i,j]/R
    atom=(np.arange(648)%3!=0).astype(int)
    w=p[:,195:218]
    q=w[atom,18]+gather(i,(w[z[:,None],4*b[:,None]+np.arange(4)]*f).sum(1))
    u=gather(i,x*(w[z[:,None],8+3*b[:,None]+np.arange(3)]*f[:,:3]).sum(1)[:,None])
    moment=x[:,:,None]*x[:,None,:]-np.eye(3)*norm2(x)[:,None,None]/3
    B=gather(i,moment*(w[z[:,None],14+2*b[:,None]+np.arange(2)]*f[:,:2]).sum(1)[:,None,None])
    q+=w[atom,19]*norm2(u)+w[atom,20]*norm2(B).sum(1)
    v=u*(1+w[atom,21]*q)[:,None]+np.einsum('nij,nj->ni',B,u)*w[atom,22,None]
    return q/np.sqrt(1+q*q),v/np.sqrt(1+norm2(v))[:,None]


def compare(model,target):
    mode, raw, p=load(model)
    R,L,t=struct.unpack_from('<3d',raw,16)
    samples=[]
    for ix,(header,rows) in enumerate(frames(Path('data/train_aug.xyz'))):
        if ix%17 or 'regime=close ' in header:continue
        assert ''.join(s[0] for s in rows)=='OHH'*216
        cell=lattice(header);x=np.array([s.split()[1:4] for s in rows],float)
        dx=x[None,:,:]-x[:,None,:];dx-=np.rint(dx@np.linalg.inv(cell))@cell
        s=norm2(dx);q,v=packets(dx,s,p.astype(float),R,t,mode==37)
        a,b=np.where((s[::3]<L*L)&(s[::3]>0));i=3*a
        is_H=b%3!=0
        w=np.where(is_H,taper(s[i,b],1.32,1.68,3.05,3.6),taper(s[i,b],1.6,2.18,L-.55,L))
        cp=0 if mode==31 else .4+.25*p[1,131];eta=.25+.25*p[1,132] if mode in (34,36) else 0
        c=np.where(is_H,.4+.25*p[1,133],cp)
        def arm(k):
            y=dx[i,i+k]-dx[i,b]
            val=w*(q[b]+c*(v[b]*y).sum(1))*np.maximum(1-norm2(y)/4.8**2,0)**3
            return gather(i,val*np.where(is_H,eta,1))[::3]
        ua,ub=arm(1),arm(2)
        pair=target[ix,:,:,:2]@np.array([.9846596653565114,-.17448594046513613])
        samples.append(np.stack((ua*.5+ub*.5,ua*.5-ub*.5,pair[:,0],pair[:,1]),1))
    a,b,c,d=np.vstack(samples).T
    def metric(x,y):
        return dict(rms=np.mean(x*x)**.5,oracle_rms=np.mean(y*y)**.5,cosine=x@y/np.linalg.norm(x)/np.linalg.norm(y),
                    pearson=np.corrcoef(x,y)[0,1])
    return dict(training_frames=len(samples),arms=len(a)*2,common=metric(a,c),odd=metric(b,d))


if __name__=='__main__':
    target=np.load('/mnt/homes/zwingel/loupi_oracle17/pair.npy',mmap_mode='r')
    assert target.shape==(540,216,2,5)
    print(json.dumps({s:compare(Path(s),target) for s in sys.argv[1:]},indent=2,allow_nan=False))
