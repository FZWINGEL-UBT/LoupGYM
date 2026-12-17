"""Closed-form projection on frozen native columns. No fitting to dimer data."""
import csv
from itertools import product
import re
from pathlib import Path

import numpy as np

from study import N, dataset, pred, require

DIMER = Path('../loupi_physics17')
MODELS = ['s23n05w','compactP']
# Coefficients multiply raw undirected pair-energy columns; preserve the
# production 5.5 Å kernel as the sum of an exact partition of unity.
ONE = np.array([1.,1.,1.])
SHORT = np.array([1.,0.,0.])
OUTER = ONE-SHORT
WINDOWS = {'native':[ONE], 'short':[SHORT], 'outer':[OUTER],
           'split':[SHORT,OUTER], 'split3':np.eye(3)}


def native(name, n, frames, volume):
    p = Path(name)
    width = 10+3*n
    y = np.fromfile(p,'<f8',count=frames*width)
    k = (1+3*n)*frames
    return np.column_stack((y[:frames],y[k:].reshape(frames,9)/volume[:,None],
                            y[frames:k].reshape(frames,3*n)))


def features(label,n,volume):
    y = np.fromfile('axes.'+label,'<f8').reshape(len(volume),6,10+3*n)
    require(np.isfinite(y).all(), 'nonfinite native column')
    y[:,:,1:10] /= volume[:,None,None]
    return y.transpose(0,2,1)


def liquid(split):
    labels,meta,frames = dataset(split)
    vol = np.array([np.linalg.det(cell) for _,cell,_ in frames])
    p = [pred(split,'original'), native('../shell_probe17/water.'+split,N,len(meta),vol)]
    x = features(split,N,vol)
    # The first six columns are features; final two columns are fit targets.
    a = np.concatenate((x,np.stack([labels-base for base in p],axis=-1)),axis=-1)
    a[:,0,:] /= N
    return a,meta


def grams(a, close, joint, close_weight):
    weights = np.where(close,close_weight,1.)
    weights /= weights.sum()
    mu = weights@a[:,0,:]
    def gram(x):
        v = (x*np.sqrt(weights[:,None,None]/x.shape[1])).reshape(-1,8)
        return v.T@v
    g = gram(a[:,10:,:])
    if joint:
        g += 100*gram(a[:,:1,:]-mu)+120*gram(a[:,1:10,:])
    return g,mu


def fit(g,idx,windows,kind):
    if kind=='raw':return np.zeros(6)
    if kind=='init':return np.kron(ONE,[.002,0])  # arms/probe.cuh, theta=0; not fitted
    vectors = {'axis':[(1,0)],'positive':[(1,0)],'iso':[(0,1)],'traceless':[(1,-1)],'joint':[(1,0),(0,1)]}[kind]
    z = np.stack([np.kron(w,v) for w in windows for v in vectors],axis=1)
    xx,xy = z.T@g[:6,:6]@z,z.T@g[:6,idx]
    # At most 3 positive coefficients: enumerate faces for the constrained
    # optimum instead of clipping the unconstrained multivariate solution.
    best = np.zeros(len(xy));value=0
    subsets = product((False,True),repeat=len(xy)) if kind=='positive' else [[True]*len(xy)]
    for subset in subsets:
        ix = np.flatnonzero(subset)
        if not len(ix):continue
        b = np.zeros(len(xy));h = xx[np.ix_(ix,ix)]
        scale = np.sqrt(np.diag(h))
        b[ix] = np.linalg.solve(h/np.outer(scale,scale),xy[ix]/scale)/scale
        if kind=='positive' and (b<0).any():continue
        delta = b@xx@b-2*b@xy
        if delta<value:best,value=b,delta
    return z@best


def rms(x):return np.sqrt((x*x).mean())


def liquid_metrics(a,meta,model,coef,offset):
    groups={'all':np.ones(len(meta),bool)}
    for label in dict.fromkeys(m[1] for m in meta):
        groups[label[:14]] = np.array([m[1]==label for m in meta])
    move = a[:,:,:6]@coef
    before = -a[:,:,model+6]
    raw_e = move[:,0]+before[:,0]
    move[:,0] += offset
    after = before+move
    for name,i in groups.items():
        err,base = after[i,10:],before[i,10:]
        yield [name,1000*rms(err),1000*(rms(err)-rms(base)),1000*rms(move[i,10:]),
               1000*rms(after[i,0]),1000*rms(after[i,1:10]),1000*rms(raw_e[i]),
               1000*rms((err-base).reshape(-1,3,3)[:,0]),
               1000*rms((err-base).reshape(-1,3,3)[:,1:]),
               int(np.count_nonzero((err*err).sum(1)>(base*base).sum(1)))]


def dimers():
    y,xyz,tags = [],[],[]
    with (DIMER/'dimers_teacher.xyz').open() as src:
        for n in src:
            header=next(src)
            tags.append(re.search(r'frame_id=(\S+)',header)[1])
            a = np.array([next(src).split()[1:] for _ in range(int(n))],float)
            xyz.append(a[:,:3]);y.append(np.r_[float(re.search(r'REF_energy=(\S+)',header)[1]), a[:,-3:].flatten()])
    scans=['roll_4.1','roll_4.55','twist_4.1','twist_4.55']
    require(tags==[s+'_'+str(i) for s in scans for i in range(64)],'dimer order mismatch')
    volume = np.full(len(y),25.**3)
    x = features('dimer',6,volume)
    xyz = np.array(xyz)
    # Signed z torque on rotating first OHH about its oxygen.
    def project(values):
        F = values[:,1:].reshape(-1,6,3)[:,:3]
        torque = np.cross(xyz[:,:3]-xyz[:,:1],F).sum(1)[:,2].reshape(4,64)
        energy = values[:,0].reshape(4,64)
        return 1000*(energy-energy.mean(1,keepdims=True)),1000*torque
    ref = project(np.array(y))
    baseline = []
    for binary in ('water.bin','compactP.bin'):
        values = native(DIMER/binary,6,len(y),volume)
        baseline.append(project(np.column_stack((values[:,0],values[:,10:]))))
    def evaluate(model,coef):
        shift = x@coef
        e,t = project(np.column_stack((shift[:,0],shift[:,10:])))
        for j,s in enumerate(scans):
            E,T = ref[0][j],ref[1][j]
            u,v = baseline[model][0][j]-E,baseline[model][1][j]-T
            yield [s,rms(T),rms(v+t[j]),rms(v+t[j])-rms(v),rms(t[j]),rms(u+e[j]),rms(u+e[j])-rms(u),
                   np.ptp(e[j]),np.ptp(T)]
    return evaluate


def run():
    tr,meta=liquid('train');valid,vm=liquid('valid')
    close=np.array([row[3]=='close' for row in meta])
    require(close.sum()==240,'wrong close split')
    frozen=[]
    for joint,cw in ((False,.03),(True,.03),(False,0.)):
        g,mu=grams(tr,close,joint,cw)
        for model,name in enumerate(MODELS):
            idx=6+model
            for win,windows in WINDOWS.items():
                for kind in ['raw','init','axis','positive','iso','traceless','joint']:
                    if kind in ('raw','init') and win!='native':continue
                    b=fit(g,idx,windows,kind)
                    offset=mu[idx]-mu[:6]@b if kind!='raw' else 0.
                    frozen.append(([name,'EFS' if joint else 'F',cw,win,kind],model,b,offset))
    # Freeze all coefficients BEFORE comparing to independent dimer labels.
    evaluate=dimers()
    with open('axes.liquid.csv','w') as stream,open('axes.dimer.csv','w') as stream2:
        a=csv.writer(stream,lineterminator='\n');d=csv.writer(stream2,lineterminator='\n')
        fields=['model','objective','close','window','control']
        a.writerow(fields+'group F dF movement E S E_before_offset O_move H_move worsened offset_eV_atom axis0 iso0 axis1 iso1 axis2 iso2'.split())
        d.writerow(fields+'scan ref_T T dT T_movement centered_E dE correction_ptp reference_T_ptp'.split())
        for key,model,b,offset in frozen:
            for row in liquid_metrics(valid,vm,model,b,offset):a.writerow([*key,*row,offset,*b])
            for row in evaluate(model,b):d.writerow([*key,*row])


if __name__=='__main__':run()
