"""Frozen train-only least-squares capacity vs the I1 latent field.

Training and validation atom order is from the dataset. Derivatives are one
seeded coordinate direction per validation frame, not full Jacobian norms.
"""
from hashlib import sha256
from band import Path, frames, lattice, load, struct, np, json, sys, basis

root=Path('/mnt/homes/zwingel/loupi_oracle17')
axis=np.array([.9846596653565114,-.17448594046513613])
version='w38-latent-v1'
profiles={'O':[0], 'O+narrow_H':[0,1], 'O+wide_H':[0,2]}
columns=np.arange(72).reshape(3,2,4,3)


def cases():
    for key,sources in profiles.items():
        for band,tag in enumerate(['low','band']):
            for k in (0,1,3):
                for name,channels in [('sites',[0]),('qp',[1,2]),('1qp',[0,1,2])]:
                    J=columns[sources,band,:k+1][:,:,channels].ravel()
                    yield f'{key}.{tag}{k}.{name}',J


def targets(pair):
    return {'odd':pair[:,1,:2]@axis,'common_q0':pair[:,0,0],'common_q1':pair[:,0,1]}


def features(split,directions=None):
    mode, raw, p=load(Path('weights/w38.shl'))
    R,L,t=struct.unpack_from('<3d',raw,16)
    assert mode==38
    for ix,(header,rows) in enumerate(frames(Path(f'data/{split}.xyz'))):
        if split=='train_aug' and (ix%9 or 'regime=close ' in header):continue
        assert ''.join(s[0] for s in rows)=='OHH'*216
        cell=lattice(header);x=np.array([s.split()[1:4] for s in rows],float)
        def phi(y):return basis(y,cell,R,L,t,p.astype(float),mode,True)
        fd=None
        if directions is not None:
            h=1e-5;u=h*directions[ix]
            fd=(phi(x+u)-phi(x-u))/(2*h)
        yield ix,phi(x),fd


def fit():
    labels=np.load(root/'pair.npy',mmap_mode='r')
    idx,X,_=zip(*features('train_aug'));X=np.vstack(X)
    y=targets(labels[list(idx)].reshape(-1,2,5));reg={}
    for tag,J in cases():
        reg[tag]={}
        for name,value in y.items():
            A=X[:,int(name=='odd'),:][:,J]
            # Affine offset for common fields only. An odd constant violates exchange.
            if name!='odd':A=np.column_stack([A,np.ones(len(A))])
            reg[tag][name]=np.linalg.lstsq(A,value,rcond=None)[0].tolist()
    payload=dict(version=version,training_idx=idx,control='coefficients fitted only on train_aug target/hot; no validation inputs',
                 packet_checkpoint_sha256=sha256(Path('weights/w38.shl').read_bytes()).hexdigest(),weights=reg)
    with open('frozen.json','x') as out:json.dump(payload,out,indent=2,allow_nan=False)


def metrics(x,y):
    def rms(u):return np.mean(u*u)**.5
    return dict(cos=x@y/np.linalg.norm(x)/np.linalg.norm(y),centered_cos=np.corrcoef(x,y)[0,1],
                rms=rms(x),oracle_rms=rms(y),mean=x.mean(),oracle_mean=y.mean(),
                rmse=rms(x-y),relative_rmse=rms(x-y)/rms(y),relative_to_std=rms(x-y)/y.std())


def validate(kind):
    frozen=Path('frozen.json').read_bytes();payload=json.loads(frozen)
    assert payload['version']==version and payload['packet_checkpoint_sha256']==sha256(Path('weights/w38.shl').read_bytes()).hexdigest()
    if kind=='kit':
        raw=np.load(root/'valid_kit.npy');assert raw.shape==(30,2,648,5)
        a=raw[:,:,1::3];b=raw[:,:,2::3]
        pair,jvp=np.stack([.5*(a+b),.5*(a-b)],axis=3).transpose(1,0,2,3,4)
    else:
        pair=np.load(root/'valid_pair.npy');jvp=np.load(root/'valid_pair_jvp.npy')
    dirs=np.load(root/'valid_dir.npy');assert dirs.shape==(30,648,3)
    cache=Path('candidate-fields.npz')
    if cache.exists():
        d=np.load(cache);assert np.array_equal(d['dirs'],dirs)
        X,dX=d['X'],d['dX']
    else:
        ix,X,dX=zip(*features('valid',dirs));assert len(ix)==30
        X,dX=np.vstack(X),np.vstack(dX)
        np.savez(cache,X=X,dX=dX,dirs=dirs)
    results={}
    for which,A,Y in [('amplitude',X,pair),('JVP',dX,jvp)]:
        result={};y=targets(Y.reshape(-1,2,5))
        for tag,J in cases():
            result[tag]={}
            for name,value in y.items():
                coef=payload['weights'][tag][name];B=A[:,int(name=='odd'),:][:,J]
                pred=B@coef[:len(J)]
                if which=='amplitude' and name!='odd':pred+=coef[-1]
                result[tag][name]=metrics(pred,value)
        result['deployed_odd']=metrics(A[:,1,:][:,columns[[0,2],1,0,0]]@np.array([1.7538,-.9282]),y['odd'])
        results[which]=result
        for key in ['O.band0.sites','O+narrow_H.band0.sites','O+wide_H.low0.sites','O+wide_H.band0.sites','O+wide_H.band0.1qp','O+wide_H.band3.1qp']:
            print(which,key,{n:tuple(round(v[k],4) for k in ('cos','centered_cos','relative_rmse')) for n,v in result[key].items()})
    results.update(frozen_sha256=sha256(frozen).hexdigest(),labels=kind,valid_frames=len(pair),
                   direction='one fixed Gaussian Cartesian direction per valid frame; central h=1e-5 A; fixed cell')
    Path(f'valid_capacity_{kind}.json').write_text(json.dumps(results,indent=2,allow_nan=False))


if __name__=='__main__':
    if sys.argv[1]=='fit':fit()
    else:validate(sys.argv[1])
