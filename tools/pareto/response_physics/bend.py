"""Matched ordinary-train replays vs angular interventions. No other split or restart inputs."""
import argparse
import json
from pathlib import Path
import re
import shutil
import sys
import numpy as np
from labels import SHA,BANK_SHA
from teacher import digest,load

TRAIN_SHA='15aa0e53e213c36a28f8cff3b9e53a4ddc7012c2492cd6799a76ee26d72b42ff'
SEED=271842
N=648
COUNT=12
# Minimum H-to-external distances, not intramolecular O-H lengths.
MIN_HO=1.48
MIN_HH=1.45


def field(header,key):return re.search(r'\b'+key+r'=(\S+)',header)[1]


def read_frame(stream):
    n=int(stream.readline());assert n==N
    h=stream.readline().decode().rstrip()
    lines=[stream.readline().decode().split() for _ in range(N)]
    assert ''.join(r[0] for r in lines)=='OHH'*(N//3)
    assert field(h,'Properties')=='species:S:1:pos:R:3:mol_id:I:1:momenta:R:3:REF_forces:R:3:REF_node_energy:R:1'
    assert field(h,'split')=='train' and field(h,'regime') in ('target','hot')
    assert field(h,'teacher_sha256')==SHA and field(h,'teacher_head')=='default'
    data=np.array([r[1:] for r in lines],float)
    cell=np.fromstring(h.split('Lattice="')[1].split('"')[0],sep=' ').reshape(3,3)
    assert np.linalg.det(cell)>0 and np.linalg.svd(cell,compute_uv=False).min()>18.
    stress=np.array(json.loads(h.split('REF_stress="_JSON ')[1].split('"')[0]))
    return h,data,cell,(float(field(h,'REF_energy')),data[:,7:10],stress,data[:,10])


def select(path):
    assert digest(path)==TRAIN_SHA
    groups={};close=0
    with path.open('rb') as src:
        for i in range(540):
            at=src.tell();assert int(src.readline())==N
            h=src.readline().decode();assert field(h,'split')=='train'
            if field(h,'regime')=='close':close+=1
            else:groups.setdefault(field(h,'trajectory_id'),[]).append((i,at))
            for _ in range(N):src.readline()
        assert not src.read() and close==240 and len(groups)==8
        # Midpoints of temporal thirds. Do not select by forces or angles.
        for samples in groups.values():
            for k in (1,3,5):
                index,at=samples[k*len(samples)//6]
                src.seek(at);yield index,read_frame(src)


def norms(x):return np.sqrt(np.einsum('...i,...i->...',x,x))


def angular(x,cell,index,rng):
    # The shortest singular value exceeds 18 Å. Any image closer than 9 Å
    # must be the componentwise nearest fractional image. No near contact or
    # overlapping 3.45 Å ball is missed in a tilted box.
    inv=np.linalg.inv(cell)
    def mic(d):return d-np.rint(d@inv)@cell
    O=x[::3];pair=np.minimum(norms(mic(O[:,None]-O)),9.)
    arm=mic(x.reshape(-1,3,3)[:,1:]-O[:,None]);length=norms(arm)
    u,v=(arm/length[:,:,None]).transpose(1,0,2)
    b=(u+v)/norms(u+v)[:,None];p=(u-v)/norms(u-v)[:,None]
    before=np.rad2deg(np.arccos((u*v).sum(1)))
    assert length.min()>.7 and length.max()<1.25
    # Stratification is per frame. When geometry rejects one water, keep the
    # same pre-drawn angle and find a different water, never soften a tail.
    angles=115+(np.arange(COUNT)+rng.random(COUNT))*((178-115)/COUNT)
    rng.shuffle(angles)
    signs=np.array([1.,-1.])[:,None]
    def rotate(j,theta):
        half=np.deg2rad(theta/2)
        return length[j,:,None]*(b[j]*np.cos(half)+signs*p[j]*np.sin(half))
    def nearest(j,H,background):
        d=norms(mic(H[:,None]-background)).reshape(2,-1,3)
        d[:,j]=np.inf
        return d[:,:,0].min(),d[:,:,1:].min()
    # Several deterministic farthest-site starts to maximize the minimum
    # O separation. Recheck all H contacts after simultaneous displacement.
    best=-1.
    for first in rng.choice(len(O),size=10,replace=False):
        ids=[];dist=np.full(len(O),np.inf);dist[first]=np.inf
        for k,theta in enumerate(angles):
            order=np.argsort(-dist) if k else np.roll(np.arange(len(O)),-first)
            for j in order:
                if dist[j]<=0:break
                ho,hh=nearest(j,O[j]+rotate(j,theta),x)
                if ho>=MIN_HO and hh>=MIN_HH:
                    ids.append(int(j));dist=np.minimum(dist,pair[j]);break
        assert len(ids)==COUNT
        sep=pair[np.ix_(ids,ids)]+20*np.eye(COUNT)
        if sep.min()>best:best=float(sep.min());chosen=ids
    assert best>6.,(index,best)
    y=x.copy();rows=[]
    for j,t in zip(chosen,angles):
        hh=slice(3*j+1,3*j+3)
        # Preserve the input image of each H, including wrapped molecules.
        y[hh]+=rotate(j,t)-arm[j]
    shell=[]
    for j,t in zip(chosen,angles):
        hh=slice(3*j+1,3*j+3);r=mic(y[hh]-O[j]);a,c=r/norms(r)[:,None]
        assert abs(norms(r)-length[j]).max()<1.e-13
        assert np.linalg.norm((a+c)/np.linalg.norm(a+c)-b[j])<1.e-12
        assert np.linalg.norm((a-c)/np.linalg.norm(a-c)-p[j])<1.e-12
        assert abs(np.rad2deg(np.arccos(a@c))-t)<1.e-10
        ho,hhmin=nearest(j,y[hh],y)
        assert ho>=MIN_HO and hhmin>=MIN_HH
        rows.append(dict(O=3*j,original_deg=before[j],modified_deg=t,OH_A=length[j].tolist(),
                         min_external_HO_A=ho,min_external_HH_A=hhmin))
        shell.append((norms(mic(y[hh,None]-y))<3.45).any(0))
    assert np.count_nonzero((x!=y).any(1))==2*COUNT
    return y,dict(parent_index=index,min_OO_A=best,shared_short_receivers=int((np.sum(shell,axis=0)>1).sum()),bends=rows)


def prepare(path):
    rng=np.random.default_rng(SEED);selection=[];pos=[]
    for i,(h,data,cell,_) in select(path):
        x=data[:,:3].copy();y,meta=angular(x,cell,i,rng)
        meta.update(frame_id=field(h,'frame_id'),trajectory=field(h,'trajectory_id'),regime=field(h,'regime'))
        selection.append(meta);pos.append(y)
    assert len(pos)==24 and sum(s['regime']=='hot' for s in selection)==12
    np.save('modified.npy',pos)
    out=dict(seed=SEED,train_sha256=TRAIN_SHA,positions_sha256=digest('modified.npy'),frames=selection)
    Path('selection.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print('Selection',[(m['parent_index'],round(m['min_OO_A'],3),m['shared_short_receivers']) for m in selection])


def write_frame(fp,h,data,x,kind,labels):
    E,F,S,node=labels
    h=re.sub(r'REF_energy=\S+',f'REF_energy={E:.17g}',h)
    h=re.sub(r'REF_stress="[^"]*"',f'REF_stress="_JSON {json.dumps(S.tolist())}"',h)
    parent=field(h,'frame_id');h=h.replace('frame_id='+parent,'frame_id='+parent+':'+kind+' base_frame_id='+parent)
    print(N,file=fp);print(h,file=fp)
    for i,r in enumerate(x):
        print('OHH'[i%3],*r,int(data[i,3]),*data[i,4:7],*F[i],node[i],file=fp)


def label(path,bundle):
    record=json.loads(Path('selection.json').read_text());selection=record['frames']
    assert digest('modified.npy')==record['positions_sha256']
    modified=np.load('modified.npy');engine,meta=load(bundle,'default',SHA)
    assert meta['bundle_sha256']==BANK_SHA
    engine.set_system([8,1,1]*(N//3),skin=0.)
    reproduction=[];max_net=0.;max_closure=0.
    tags=['replay','bent']
    outputs={}
    for tag in tags:
        with open(tag+'.tail','w') as stream:
            for k,(i,(h,data,cell,reference)) in enumerate(select(path)):
                assert i==selection[k]['parent_index'] and field(h,'frame_id')==selection[k]['frame_id']
                x=data[:,:3].copy() if tag=='replay' else modified[k]
                pred=engine.evaluate_per_atom(x,cell,compute_stress=True)
                E,F,S,node=pred
                max_net=max(max_net,float(np.linalg.norm(F.sum(0))))
                max_closure=max(max_closure,float(abs(E-node.sum())))
                assert all(np.isfinite(v).all() for v in pred)
                if tag=='replay':reproduction.append(tuple(a-b for a,b in zip(pred,reference)))
                write_frame(stream,h,data,x,tag,pred)
        # Read exactly what the native loader receives, checking metadata,
        # positions, moments, per-node energies and all nine stress entries.
        with open(tag+'.tail','rb') as trial:
            for k,(_,(_,data,box,_)) in enumerate(select(path)):
                h,a,cell,(E,F,S,node)=read_frame(trial)
                assert field(h,'base_frame_id')==selection[k]['frame_id']
                assert np.array_equal(a[:,3:7],data[:,3:7]) and np.array_equal(box,cell)
                assert np.array_equal(a[:,:3],data[:,:3] if tag=='replay' else modified[k])
                assert abs(E-node.sum())<1.e-6 and np.max(abs(F.sum(axis=0)))<1.e-8 and np.max(abs(S-S.T))<1.e-8
            assert not trial.read()
        # The 540-frame prefix is copied verbatim, not parsed/reformatted.
        with open(tag+'.xyz','wb') as dst:
            for src in (path,Path(tag+'.tail')):
                with src.open('rb') as fp:shutil.copyfileobj(fp,dst)
        outputs[tag]=dict(sha256=digest(tag+'.xyz'),tail_sha256=digest(tag+'.tail'))
    assert 'torch' not in sys.modules
    diffs={}
    for name,v,scale in zip(('E_meV_atom','F_meV_A','S_meV_A3','node_meV'),zip(*reproduction),(1000/N,1000,1000,1000)):
        err=np.array(v)*scale;diffs[name]=dict(rms=float(np.mean(err**2)**.5),max_abs=float(abs(err).max()))
    print('Replay',diffs,'outputs',outputs,'net/closure',max_net,max_closure,flush=True)
    assert diffs['F_meV_A']['rms']<.05 and diffs['S_meV_A3']['rms']<.001
    assert diffs['E_meV_atom']['rms']<.005 and diffs['node_meV']['rms']<.05
    rows=[row for f in selection for row in f['bends']]
    angles=np.array([r['modified_deg'] for r in rows])
    hist=np.histogram(angles,np.linspace(115,178,13))[0];assert (hist==24).all()
    out=dict(teacher=meta,train_sha256=TRAIN_SHA,selection_sha256=digest('selection.json'),outputs=outputs,
        protocol='540 verbatim + 3 ordinary temporal-third midpoint frames from each of 8 train trajectories. Replay and bent relabeled with identical native OFF24 evaluate_per_atom, entire 648-site PBC cell, zero skin.',
        frame_count=564,ordinary=324,close=240,bends=len(rows),bins_115_178=hist.tolist(),angle_min_max=[angles.min(),angles.max()],
        replay_vs_source=diffs,max_net_eV_A=max_net,max_node_sum_error_eV=max_closure,
        min_external_HO_A=min(r['min_external_HO_A'] for r in rows),min_external_HH_A=min(r['min_external_HH_A'] for r in rows),
        min_selected_OO_A=min(f['min_OO_A'] for f in selection),max_shared_short_receivers=max(f['shared_short_receivers'] for f in selection))
    Path('bend.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('train',type=Path);p.add_argument('bank',type=Path,nargs='?')
    args=p.parse_args()
    if args.bank is None:prepare(args.train)
    else:label(args.train,args.bank)
