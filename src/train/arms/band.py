"""Linear span test on unperturbed training frames; no energy/force labels.

For frozen learned scalar q and polar p, jointly regress the signed latent
I1 channel. Report the exact maximum cosine for each finite column span plus
a diagnostic transfer to other training frames. This is not a fit to forces.
"""
from field import Path, frames, lattice, load, norm2, packets, taper, switch, struct, np, json, sys


def basis(x,cell,R,L,t,p,mode,common=False):
    dx=x[None,:,:]-x[:,None,:];dx-=np.rint(dx@np.linalg.inv(cell))@cell
    s=norm2(dx);q,v=packets(dx,s,p,R,t,mode==37)
    a,b=np.where((s[::3]<L*L)&(s[::3]>0));i=3*a
    r=s[i,b];H=b%3!=0
    wo=(~H)*taper(r,1.6,2.18,L-.55,L)
    wh=H*taper(r,1.32,1.68,3.05,3.6)
    wide=H*taper(r,1.32,1.68,L-.55,L)
    def arm(k):
        y=dx[i,i+k]-dx[i,b];r2=norm2(y);u=(r2-14.)*.2
        low=np.maximum(1-r2/4.8**2,0)**3
        rise=switch((np.sqrt(r2)-3.3)/.3)
        high=low*rise
        channels=[np.ones(len(i)),q[b],(v[b]*y).sum(1)]
        out=[]
        for gate in [wo,wh,wide]:
            for k in [low,high]:
                for order in range(4):
                    for z in channels:
                        out.append(np.bincount(a,z*gate*k*u**order,minlength=216))
        return np.stack(out,1)
    first,second=arm(1),arm(2)
    if common:return np.stack([.5*(first+second),.5*(first-second)],axis=1)
    return .5*(first-second)


def scan(model,labels):
    mode, raw, p=load(model);R,L,t=struct.unpack_from('<3d',raw,16)
    columns=[];targets=[]
    for ix,(header,rows) in enumerate(frames(Path('data/train_aug.xyz'))):
        if ix%9 or 'regime=close ' in header:continue
        assert ''.join(s[0] for s in rows)=='OHH'*216
        cell=lattice(header);x=np.array([s.split()[1:4] for s in rows],float)
        columns.append(basis(x,cell,R,L,t,p.astype(float),mode))
        targets.append(labels[ix,:,1,:2]@np.array([.9846596653565114,-.17448594046513613]))
    X=np.vstack(columns);y=np.hstack(targets);fit=np.repeat(np.arange(len(columns))%4!=3,216)
    labels=np.arange(72).reshape(3,2,4,3)
    output={}
    for name,sources in [('O',[0]),('narrow_H',[1]),('O+narrow_H',[0,1]),('O+wide_H',[0,2])]:
        result={}
        for j,profile in enumerate(('low','band')):
            for order in (0,1,3):
                for tag,channels in [('sites',[0]),('q',[1]),('p',[2]),('qp',[1,2]),('1qp',[0,1,2])]:
                    subset=labels[sources,j,:order+1][:,:,channels].ravel()
                    A=X[:,subset]
                    coef=np.linalg.lstsq(A,y,rcond=None)[0]
                    B=np.linalg.lstsq(A[fit],y[fit],rcond=None)[0]
                    def cos(u,v):return u@v/np.linalg.norm(u)/np.linalg.norm(v)
                    result[f'{profile}{order}_{tag}']=[cos(A@coef,y),cos(A[~fit]@B,y[~fit])]
                    if j and order==1 and tag=='1qp':result['band1_coeffs']=coef.tolist()
                    if j and order==0 and tag=='sites':result['band0_sites_coeffs']=coef.tolist()
        output[name]=result
    return dict(frames=len(columns),training_arms=2*len(y),modes=output)


if __name__=='__main__':
    labels=np.load('/mnt/homes/zwingel/loupi_oracle17/pair.npy',mmap_mode='r')
    for path in map(Path,sys.argv[1:]):
        info=scan(path,labels)
        Path('band_'+path.stem+'.json').write_text(json.dumps(info,indent=2,allow_nan=False))
        for k,r in info['modes'].items():
            print(path.stem, k,{j:np.round(r[j],4).tolist() for j in ('low0_sites','band0_sites','band0_sites_coeffs','band1_sites','band3_sites')},flush=True)
