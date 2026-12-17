"""Finite-product support projection; see Loup-Response §3 (17 Dec 2026).
No approximation of the teacher Hessian. Values in (meV/A)^2/component.
"""
import csv
from itertools import combinations,product
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import t
from prepare import COLUMNS,CONFIGS,N,SCALES,digest,maskset

FORCES=Path('../loupr_physics17/forces.npz')


def contrasts(f):
    # Full 2x2 enumeration, not two draws with replacement. Conditional on
    # the complement, each Walsh coefficient is exactly Δ/4. The second row
    # uses an independent complement, INCLUDING the receiving coordinate.
    return (f[...,0::4,:,:]-f[...,1::4,:,:]-f[...,2::4,:,:]+f[...,3::4,:,:])*.25


def moments(a):
    x,y=a[...,0,:,:],a[...,1,:,:]
    return (x*y).sum(-1),((x*x+y*y)*.5).sum(-1)


def toy():
    # Same polynomial as missing.mjs. Exhaust all complementary signs.
    sign=[1,-1]
    def f(x,y,z): return 11+5*x+6*y+8*z+3*x*y+4*x*z+7*y*z+2*x*y*z
    both=[]
    for h in [f,lambda x,z,y:f(x,y,z),lambda y,z,x:f(x,y,z)]:
        rows=np.array([[h(a,b,c) for c in uv for a,b in product(sign,repeat=2)] for uv in product(sign,repeat=2)])
        both.append([v.mean() for v in moments(contrasts(rows[:,:,None,None]))])
    assert np.array_equal(both,[[9,13],[16,20],[49,53]])
    mse=np.mean([(f(x,y,z)-11-5*x-6*y-8*z-7*y*z)**2 for x,y,z in product(sign,repeat=3)])
    assert mse==29
    # Nonuniform deterministic-mixture sampling: two uniform and three
    # biased draws, group means mixed in their original proportions.
    p=np.array([[.5,.5],[.9,.1]]); q=np.average(p,axis=0,weights=[2,3])
    weighted=np.average(p@(np.array([9.,16.])/q),weights=[2,3])
    assert abs(weighted-25)<1.e-12
    # Independently enumerate local, linear, pair, star and pair+star
    # supports. Include paths through a moving non-triple background site.
    d=np.full((N,N),20.);np.fill_diagonal(d,0.)
    coords=np.array([[-4.5,0],[0,0],[4.5,0],[0,2.7],[-2.8,2.7],[2.8,2.7],[0,6.5]])
    n=len(coords);d[:n,:n]=np.linalg.norm(coords[:,None]-coords,axis=-1)
    L=[set(np.flatnonzero(row<=3.1)) for row in d[:n]]
    R=[set(np.flatnonzero(row<=4.8)) for row in d[:n]]
    linear=[L[c]|{j} for c in range(n) for j in R[c]]
    pair=[L[c]|L[j] for c in range(n) for j in R[c]]
    star=[L[c]|{j,k} for c in range(n) for j in R[c] for k in R[c]]
    for j,k in combinations(range(n),2):
        masks=maskset(d,0.,3.1,4.8,j,k)
        for col,H in enumerate([L,linear,pair,star,pair+star],8):
            for i in set(range(n))-{j,k}:
                assert masks[col,i]==(not any({i,j,k}<=s for s in H))
    return dict(crossed_xy_xz_yz=[x for x,y in both],pair_sum=weighted,wrong_same_sum=33,with_triple=mse,brute_triples=n*(n-1)*(n-2)//2)


def csvrows(name):
    with open(name) as f:return list(csv.DictReader(f))


def stats(z,replicas,hot):
    # Keep errors signed. Treat 300/450 K with the same replica id as one
    # cluster, retaining all pairs and outputs within that cluster together.
    m=z.mean(); se=z.std(ddof=1)/np.sqrt(len(z))
    paired=np.array([z[replicas==key].mean() for key in np.unique(replicas)])
    half=t.ppf(.95,len(paired)-1)*paired.std(ddof=1)/np.sqrt(len(paired))
    return dict(mean=m,se_8traj=se,lower95_4rep=m-half,upper95_4rep=m+half,
                rms_if_positive=np.sqrt(m) if m>0 else None,
                target=z[~hot].mean(),hot=z[hot].mean(),positive_trajectories=int((z>0).sum()),
                leave_one_replica_out=[(paired.sum()-value)/(len(paired)-1) for value in paired])


def score():
    checks=toy()
    design=json.loads(Path('design.json').read_text())
    assert all(digest(k)==v for k,v in design['hashes'].items())
    plan=csvrows('pairs.csv'); counts=csvrows('counts.csv')
    masks=np.load('cache/masks.npy')
    z=np.load(FORCES); F=z['F']*1000
    assert F.shape==(len(plan)+4,8,N,3) and np.isfinite(F).all() and np.isfinite(z['E']).all()
    assert masks.shape==(len(plan),len(CONFIGS),len(COLUMNS),N)
    a=contrasts(F); xy,same=moments(a)
    rep=np.array([t['replica'] for t in design['parents']]);hot=np.array([t['regime']=='hot' for t in design['parents']])
    assert len(np.unique(rep))==4 and all((rep==key).sum()==2 for key in rep)
    rows=[]; summaries={}; differences={}
    for i,rec in enumerate(plan):
        assert i==int(rec['batch'])
        for c,name in enumerate(CONFIGS):
            row=dict(batch=i,config=name)
            for col in ['wedge_total','wedge_bridge','all_bridge','all_union']:
                use=masks[i,c,COLUMNS.index(col)]
                row[col+'_n']=int(use.sum())
                row[col+'_sum']=xy[i,use].sum()
                row[col+'_same']=same[i,use].sum()
                row[col+'_estimate']=row[col+'_sum']/(3*N*float(rec['prob']))
            rows.append(row)
    with open('draws.csv','w') as stream:
        out=csv.DictWriter(stream,fieldnames=rows[0].keys(),lineterminator='\n');out.writeheader();out.writerows(rows)
    for delta in SCALES:
        subset=[i for i,t0 in enumerate(plan) if float(t0['delta'])==delta]
        ids=np.array([int(plan[i]['parent']) for i in subset])
        assert np.array_equal(ids,np.repeat(np.arange(len(rep)),8))
        mu=np.array([1/(3*N*float(plan[i]['prob'])) for i in subset])
        summary={}; parent={}
        for c,name in enumerate(CONFIGS):
            total={k:sum(int(r[k]) for r in counts if float(r['delta'])==delta and r['config']==name) for k in COLUMNS}
            assert total['wedge_union']==0 and total['wedge_star']==0
            assert total['all_total']==len(rep)*N*(N-1)*(N-2)//2
            record={'absent_counts_except_total':total}; parent[name]={}
            for col in ('wedge_total','wedge_bridge','all_bridge','all_union','all_restored'):
                if col=='all_restored':
                    used=masks[subset,c,COLUMNS.index('all_bridge')]&~masks[subset,c,COLUMNS.index('all_union')]
                else:
                    used=masks[subset,c,COLUMNS.index(col)]
                cross=(xy[subset]*used).sum(1)*mu
                biased=(same[subset]*used).sum(1)*mu
                traj=cross.reshape(len(rep),-1).mean(1);parent[name][col]=traj
                record[col]=dict(**stats(traj,rep,hot),wrong_same_mean=biased.mean(),
                                 hits=int(used.any(1).sum()),outputs=int(used.sum()),negative_outputs=int((xy[subset][used]<0).sum()),
                                 largest_abs_draw=float(abs(cross).max()),observed_trajectories=traj.tolist())
            summary[name]=record
        summaries[delta]=summary
        differences[delta]={name:stats(parent[name]['wedge_bridge']-parent['main']['wedge_bridge'],rep,hot) for name in ('short','wide')}
    repeats=[]
    def rms(x):return np.sqrt(np.mean(x*x))
    for r in design['repeat']:
        i=r['source'];j=r['batch'];m=masks[i,1,COLUMNS.index('wedge_bridge')]
        diff=F[i]-F[j]; da=a[i]-a[j]
        repeats.append(dict(**r,delta=float(plan[i]['delta']),raw_rms=rms(diff),raw_max=abs(diff).max(),
                            contrast_rms=rms(da),contrast_max=abs(da).max(),
                            main_outputs=int(m.sum()),main_signal_rms=rms(a[i][:,m]) if m.any() else None,
                            main_change_rms=rms(da[:,m]) if m.any() else None,
                            main_draw_change=(xy[i,m]-xy[j,m]).sum()/(3*N*float(plan[i]['prob']))))
    result=dict(source='Loup-Response §3, 17 Dec 2026; OFF24 train-only signed two-point force ANOVA',
                units='(meV/A)^2 per component; RMS and repeated force/contrast discrepancies meV/A',
                force_file=str(FORCES),force_sha256=digest(FORCES),toy=checks,repeats=repeats,config=CONFIGS,
                population='Parent 4.8A wedges, plus all distinct i for unordered j<k on the same samples. Counts of absent index sets (total=population).',
                design='8 trajectory midpoints, 2+3+3 independent uniform/short/main priority draws with replacement, probabilities at .01 reused for .04. No selection using labels.',
                inference='Signed MSE. Lower95 and upper95 are individual one-sided t limits, df=3 grouping 300/450 K by replica. Descriptive only, no teacher precision allowance. Same-background is intentionally invalid.',
                support=summaries,paired_wedge_delta_vs_main=differences)
    Path('receipt.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for delta,ss in summaries.items():
        for name,record in ss.items():
            for label in ('wedge_bridge','all_bridge','all_union','all_restored'):
                row=record[label]
                print(delta,name,label,*(f'{row[k]:.6g}' for k in ('mean','lower95_4rep','upper95_4rep','wrong_same_mean','hits','outputs','negative_outputs')))
    print(repeats)


if __name__=='__main__':
    if sys.argv[1]=='toy':print(toy())
    else:score()
