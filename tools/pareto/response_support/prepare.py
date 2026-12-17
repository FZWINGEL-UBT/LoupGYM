"""Train-only Loup-Response §3 contrast design. No teacher calls or force labels."""
from collections import defaultdict
import ctypes as ct
import csv
import hashlib
import json
from pathlib import Path
import re

import numpy as np

N=648
TRAIN=Path('../loupt_screen/data/water/train_aug.xyz')
SEED=17122026
CONFIGS={'short':(3.10,4.8),'main':(3.45,4.8),'wide':(5.15,5.50)}
SCALES=(.01,.04)
PAIRS=np.triu_indices(N,1)
NAMES=['local','linear','bridge','star','union']
COLUMNS=['naive_both_outer']+[p+'_'+name for p in ('wedge','all') for name in ['total']+NAMES]


def digest(path):
    with open(path,'rb') as f:
        h=hashlib.sha256()
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()


def parents():
    groups=defaultdict(list)
    with TRAIN.open() as stream:
        for frame,count in enumerate(stream):
            assert int(count)==N
            tags=dict(re.findall(r'(\w+)=("[^"]*"|\S+)',next(stream)))
            assert tags['split']=='train'
            if tags['regime']=='close':
                for _ in range(N): next(stream)
                continue
            assert tags['regime'] in ('target','hot') and tags['Properties'].startswith('species:S:1:pos:R:3:')
            assert tags['sampler_model']=='off24-medium'
            cell=np.fromstring(tags['Lattice'].strip('"'),sep=' ').reshape(3,3)
            cols=[next(stream).split(None,4) for _ in range(N)]
            assert all(row[0]==('H' if i%3 else 'O') for i,row in enumerate(cols))
            x=np.array([row[1:4] for row in cols],float)
            groups[tags['trajectory_id']].append((dict(index=frame,id=tags['frame_id'],regime=tags['regime'],replica=tags['replica'],temp=float(tags['temperature_K'])),cell,x))
    assert len(groups)==8 and sum(map(len,groups.values()))==300
    for trajectory,records in groups.items():
        meta,cell,x=records[len(records)//2]
        yield dict(meta,trajectory=trajectory,length=len(records)),cell,x


def distances(x,cell):
    # Any active image anywhere in either box must be within cutoff+2δ at
    # the parent. Reciprocal plane spacing proves the fractional rounding
    # shortcut enumerates every such image, even for these skew frames.
    inv=np.linalg.inv(cell)
    assert np.max(np.linalg.norm(inv,axis=0))*(5.50+2*max(SCALES)+1.e-10)<.5
    diff=(x[:,None]-x[None,:])@inv
    diff-=np.rint(diff)
    d=np.linalg.norm(diff@cell,axis=-1)
    assert d[PAIRS].min()>2*max(SCALES)
    return d


def maskset(d,pad,a,r,j,k):
    # Independent NumPy reconstruction for every actually scored pair.
    L=d<=a+pad; R=d<=r+pad
    jl=L[:,j];kl=L[:,k];jr=R[:,j];kr=R[:,k]
    local=L[jl&kl].any(0)
    linear=R[jl&kl].any(0)|L[(jl&kr)|(kl&jr)].any(0)
    star=R[(jl&kr)|(kl&jr)].any(0)|L[jr&kr].any(0)
    # Directly enumerate bridges for split inputs, including c=d.
    bridge=L[R[jl&kl].any(0)].any(0)|L[jl&R[kl].any(0)].any(0)|L[kl&R[jl].any(0)].any(0)
    all_i=np.ones(N,bool);all_i[[j,k]]=False
    wedge=(d[j]<4.8)&(d[k]<4.8)&all_i
    return np.stack([wedge&~(jl|kl)]+[p&~h for p in (wedge,all_i) for h in (np.bool_(False),local,linear,bridge,star,bridge|star)])


def checked_table(census,d,pad,a,r):
    c=np.empty((len(PAIRS[0]),len(COLUMNS)),np.uint16)
    census(d,a,r,pad,c)
    for i in [1,7]:
        assert (c[:,i]>=c[:,i+1]).all() and (c[:,i+1]>=c[:,i+2]).all()
        assert (c[:,i+2]>=c[:,i+3]).all() and (c[:,i+2]>=c[:,i+4]).all()
        assert (c[:,i+3]>=c[:,i+5]).all() and (c[:,i+4]>=c[:,i+5]).all()
    assert (c[:,0]>=c[:,4]).all() and not c[:,6].any() and not c[:,5].any()
    return c


def main():
    lib=ct.CDLL('./cache/census.so'); census=lib.census
    census.argtypes=[np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS'),*[ct.c_double]*3,np.ctypeslib.ndpointer(np.uint16,flags='C_CONTIGUOUS')]
    census.restype=None
    rng=np.random.default_rng(SEED)
    meta=[]; tallies=[]; plan=[]; boxes=[]; coordinates=[]; masks=[]
    for t,(record,cell,x) in enumerate(parents()):
        d=distances(x,cell)
        axis=rng.normal(size=x.shape);axis/=np.linalg.norm(axis,axis=1,keepdims=True)
        meta.append(dict(record,parent=t,min_A=d[PAIRS].min()))
        for scale in SCALES:
            pad=2*scale+1.e-10
            counts={key:checked_table(census,d,pad,*cut) for key,cut in CONFIGS.items()}
            assert (counts['short']>=counts['main']).all() and (counts['main']>=counts['wide']).all()
            for name,c in counts.items():
                tally=dict(parent=t,delta=scale,config=name,priority_pairs=int(np.count_nonzero(c[:,4])))
                tally.update(zip(COLUMNS,c.sum(0).tolist()))
                tallies.append(tally)
            if scale==SCALES[0]:
                # Fixed cross-scale, cross-architecture stratified sample. All
                # pairs have positive mass, even those with no missing wedge.
                densities=[np.full(len(PAIRS[0]),1/len(PAIRS[0]))]
                for name in ('short','main'):
                    w=counts[name][:,4].astype(float)
                    densities.append(w/w.sum())
                n=(2,3,3)
                q=np.average(densities,axis=0,weights=n)
                draws=[(kind,l) for kind,(p,m) in enumerate(zip(densities,n)) for l in rng.choice(len(p),m,p=p)]
                bg=rng.choice([-1.,1.],size=(len(draws),2,N))
            for draw,(kind,l) in enumerate(draws):
                j,k=(int(v[l]) for v in PAIRS)
                pair_masks=[]
                for name,cut in CONFIGS.items():
                    bits=maskset(d,pad,*cut,j,k)
                    assert np.array_equal(bits.sum(1),counts[name][l]),(t,draw,name)
                    pair_masks.append(bits)
                masks.append(pair_masks)
                signs=np.repeat(bg[draw],4,axis=0)
                signs[:,j]=[1,1,-1,-1]*2;signs[:,k]=[1,-1,1,-1]*2
                plan.append(dict(batch=len(plan),parent=t,delta=scale,draw=draw,stratum=('uniform','short','main')[kind],j=j,k=k,prob=q[l]))
                boxes.append(cell); coordinates.append(x+scale*signs[:,:,None]*axis)
        print('planned',t,record['id'],flush=True)
    # Noise audits duplicate both scales of two different temperatures. Same
    # atom order, extra two batches translated without changing any distances.
    first_hot=next(i for i,f in enumerate(meta) if f['regime']=='hot')
    repeat=[]
    for i,translation in [(5,False),(8+5,False),(16*first_hot+5,True),(16*first_hot+8+5,True)]:
        dx=[2.618,-1.414,3.142] if translation else [0.,0.,0.]
        repeat.append(dict(source=i,batch=len(boxes),dx=dx))
        coordinates.append(coordinates[i]+dx); boxes.append(boxes[i])
    for path,rows in [('pairs.csv',plan),('counts.csv',tallies)]:
        with open(path,'w') as stream:
            out=csv.DictWriter(stream,fieldnames=rows[0].keys(),lineterminator='\n');out.writeheader();out.writerows(rows)
    np.save('cache/masks.npy',np.asarray(masks))
    np.savez('boxes.npz',x=np.asarray(coordinates),box=np.asarray(boxes),Z=np.tile(np.array([8,1,1],np.int32),N//3))
    info=dict(train=str(TRAIN),sha256=digest(TRAIN),seed=SEED,numpy=np.__version__,parents=meta,configs=CONFIGS,
              repeat=repeat,hashes={p:digest(p) for p in ('pairs.csv','counts.csv','cache/masks.npy','boxes.npz')})
    Path('design.json').write_text(json.dumps(info,indent=2)+'\n')


if __name__=='__main__':main()
