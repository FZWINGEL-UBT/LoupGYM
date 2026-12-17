"""Fit on 366 STO train frames only; frozen validation and independent curvature labels."""
import csv
import itertools
import json
from pathlib import Path
import subprocess
import numpy as np
import tilts
from teacher import digest,writeframe

N=320
F=slice(1,961)
S=slice(961,970)
H=170
LINEAR,QUAD=172,173
Y=174
frozen=Path('../shell_probe17')
base=Path('../loupt_screen/data/sto')

def check_hashes():
    out={}
    for line in (frozen/'targets.sha256').read_text().splitlines():
        sha,path=line.split()
        if '/sto/' in path or path in ('sto.train','sto.valid') or path.endswith('edge.loupt'):
            if '/' not in path:path=frozen/path
            assert digest(path)==sha
            out[Path(path).name]=sha
    assert len(out)==5
    return out


def predictions(path,n):
    # First block is intact, second (if present) is B2-off. Do not mix.
    raw=np.fromfile(path,dtype='<f8',count=n*970)
    return np.column_stack([raw[:n],raw[n:n*961].reshape(n,-1),raw[961*n:].reshape(n,9)])


def design(xyz,edge):
    with subprocess.Popen(['./features',str(xyz)],stdout=subprocess.PIPE) as p:
        for pred in edge:
            v=np.frombuffer(p.stdout.read(8*(970*(Y+1)+1)),dtype='<f8')
            X=v[:-1].reshape(Y+1,970).T.copy()
            assert np.isfinite(X).all() and 3000<v[-1]<5000
            X[:,Y]-=pred
            yield X,v[-1]
        assert not p.stdout.read(1) and p.wait()==0


def prepare():
    G=np.zeros((Y+1,Y+1));edge=predictions(frozen/'sto.train',366)
    # Same metric as shell_probe17: tensor stress includes all nine entries.
    for X,vol in design(base/'train.xyz',edge):
        X[0]*=10*np.sqrt(3*N)/N
        X[S]*=10*np.sqrt(3*N)/(3*vol)
        G+=X.T@X
    G/=3*N*len(edge)
    assert np.min(np.diag(G))>=0
    return G


def fit(G,idx):
    # Whiten reference span with a fixed spectral cutoff. Penalize the
    # FWL-residualized candidate in its *original* column RMS units.
    scale=np.sqrt(np.diag(G));scale[scale==0]=1
    cols=np.r_[idx];B=G[np.ix_(cols,cols)]/np.outer(scale[cols],scale[cols])
    s,U=np.linalg.eigh(B);keep=s>1e-9*s.max();dual=U[:,keep]/scale[cols,None]/np.sqrt(s[keep])
    def projection(i):
        b=np.zeros(Y);b[cols]=dual@(dual.T@G[cols,i]);return b
    basefit=projection(Y)
    def add(ids):
        if not ids:return basefit,{}
        z=-np.column_stack([projection(i) for i in ids])
        z[ids,np.arange(len(ids))]+=1
        normal=z.T@G[:Y,:Y]@z
        rhs=z.T@G[:Y,Y]
        b=np.linalg.solve(normal+3.e-4*np.diag(G[ids,ids]),rhs)
        meta={}
        for j,i in enumerate(ids):
            meta[str(i)]=dict(norm_fraction=np.sqrt(normal[j,j]/G[i,i]),coefficient=b[j],
                partial_corr=rhs[j]/np.sqrt(normal[j,j]*(G[Y,Y]-basefit@G[:Y,Y])))
        if LINEAR in ids:
            meta['OO_direct_cubic_pressure_GPa']=-3*160.21766208*b[ids.index(LINEAR)]/3.905**3
        return basefit+z@b,meta
    return add,int(sum(keep))


def curves():
    meta=json.loads(Path('curvature_teacher.json').read_text())
    assert meta['xyz_sha256']==digest('curvature.xyz')
    scan=np.load('directions.npz');directions=scan['probes'];steps=scan['steps'];keys=scan['keys']
    edge=predictions('edge.bin',len(directions));slopes=[];energies=[];vol=[]
    for j,(X,V) in enumerate(design('curvature.xyz',edge)):
        X[:,Y]+=edge[j]
        slopes.append(np.r_[directions[j]@X,directions[j]@edge[j]])
        energies.append(np.r_[X[0],edge[j,0]])
        vol.append(V)
    # Derivative differences at ±h and ±h/2, in eV/Å² (unit displacement)
    # or eV (unit strain). Plus an energy-vs-slope consistency check.
    steps=steps[:,None]
    w=np.array(slopes).reshape(len(keys),4,-1)
    energy=np.array(energies).reshape(len(keys),4,-1)
    lo=(w[:,3]-w[:,0])/(2*steps);hi=(w[:,2]-w[:,1])/steps
    # Quadrature exact through degree three on {-1,-1/2,1/2,1}.
    integrated=steps*((w[:,0]+w[:,3])+8*(w[:,1]+w[:,2]))/9
    mismatch=np.abs(energy[:,3]-energy[:,0]-integrated)
    qc={name:dict(max_real_energy_error_meV=float(1000*mismatch[:,j].max()),
                 max_rel_step_change=float(np.max(abs(lo[:,j]-hi[:,j])/np.maximum(.05,abs(lo[:,j])))))
                 for name,j in [('MH1',Y),('edge',Y+1),('H4',H),('linear',LINEAR),('quadratic',QUAD)]}
    result=(4*hi-lo)/3
    for i,(_,tag) in enumerate(keys):
        if tag[0] in 'SD':
            # Back out the unstrained parent volume (trace-free symmetric G).
            V=(vol[4*i]+vol[4*i+3])/(2-steps[i,0]**2)
            result[i]*=160.21766208/V
    return keys,result,qc,meta


def audit():
    # Finite differences on a real cell, including all nine affine pulls.
    # This independently checks the host adapter, periodic signs and every
    # matched control; check.cu covers the moving CSR and CUDA overflow.
    with open(base/'valid.xyz') as rows:
        n=int(next(rows))
        cell=np.fromstring(next(rows).split('Lattice="')[1].split('"')[0],sep=' ').reshape(3,3)
        atoms=[next(rows).split() for _ in range(n)]
    x=np.array([row[1:4] for row in atoms],float);symbols=[row[0] for row in atoms]
    g=np.random.default_rng(1347)
    step=2.e-6
    probes=[(g.normal(size=x.shape),np.zeros((3,3))) for _ in range(3)]
    probes.extend((np.zeros_like(x),G) for G in np.eye(9).reshape(9,3,3))
    fixture=Path('tmp/fd.xyz')
    try:
        with fixture.open('w') as stream:
            def save(y,box):
                writeframe(stream,symbols,y,box,0.,np.zeros_like(x),np.zeros_like(cell),'fd')
            save(x,cell)
            for dx,G in probes:
                for t in (step,-step):
                    save(x+t*(dx+x@G.T),cell+t*cell@G.T)
        tables=[X[:,:Y] for X,_ in design(fixture,np.zeros((1+2*len(probes),970)))]
    finally:
        fixture.unlink(missing_ok=True)
    t=tables[0]
    net=t[F].reshape(n,3,-1).sum(axis=0)
    affine=t[S].reshape(3,3,-1)
    assert np.abs(net).max()<1.e-9 and np.abs(affine-affine.transpose(1,0,2)).max()<1.e-9
    fd=np.array([(a[0]-b[0])/(2*step) for a,b in zip(tables[1::2],tables[2::2])])
    analytic=np.array([G.ravel()@t[S]-dx.ravel()@t[F] for dx,G in probes])
    err=abs(fd-analytic)/(1+abs(analytic))
    assert err.max()<1.e-5,(np.unravel_index(err.argmax(),err.shape),err.max())
    return dict(max_scaled_error=err.max(),max_H4_scaled_error=err[:,H].max(),net_force_max=abs(net).max())


def summarize():
    out=dict(sha=check_hashes(),fit={});G=prepare()
    fits={'edge':np.zeros(Y)}
    for name,ctrl in [('offset',np.array([0])),('local',np.r_[0:61,161:170]),('wide',np.arange(170)),
                      ('wide_unpenalized_product',np.r_[0:170,171])]:
        estimator,rank=fit(G,ctrl)
        for tag,ids in [('',[]),('_H4',[H]),('_product',[171]),('_linear',[LINEAR]),
                        ('_quadratic',[QUAD]),('_OO',[LINEAR,QUAD])]:
            if any(i in ctrl for i in ids):continue
            b,meta=estimator(ids);label=name+tag
            assert label not in fits
            fits[label]=b;out['fit'][label]=dict(rank=rank,**meta)
    np.savez('coefficients.npz',**fits)
    out['coefficient_sha256']=digest('coefficients.npz')
    # Only after freeze: labels for validation frame-level and grouped metrics.
    projections=[];groups=[]
    out['host_audit']=audit()
    for frame in (base/'valid.xyz').read_text().splitlines()[1::322]:
        groups.append(frame.split('trajectory_id=')[1].split()[0])
    assignment=np.array([list(dict.fromkeys(groups)).index(k) for k in groups]);sizes=np.bincount(assignment)
    assert sizes.tolist()==[10,5,10,5]
    pred=predictions(frozen/'sto.valid',30);errors={k:[] for k in fits}
    for i,(X,vol) in enumerate(design(base/'valid.xyz',pred)):
        if not i:
            c=X[F,161:170];y=X[F,H]
            out['kit_first_valid_force_norm_fraction']=np.linalg.norm(y-c@np.linalg.lstsq(c,y,rcond=None)[0])/np.linalg.norm(y)
            assert abs(out['kit_first_valid_force_norm_fraction']-.06987888235135091)<1.e-11
        X[0]/=N;X[S]/=vol
        for k,b in fits.items():errors[k].append(X[:,Y]-X[:,:Y]@b)
    with open(base/'valid.xyz') as rows:
        for _ in range(30):
            n=int(next(rows));cell=np.fromstring(next(rows).split('Lattice="')[1].split('"')[0],sep=' ').reshape(3,3)
            values=[next(rows).split() for _ in range(n)]
            z=np.array([('Sr','Ti','O').index(row[0]) for row in values]);x=np.array([row[1:4] for row in values],float)
            projections.append(tilts.geometry(cell,z,x)[0])
    bootstrap=np.array(list(itertools.product(range(4),repeat=4)))
    def rms(x):return float(np.mean(x*x)**.5)
    out['validation']={};samples={}
    for label,err in errors.items():
        a=np.array(err)*1000;f=a[:,F].reshape(-1,N,3);q=tilts.projections(projections,f*.001)
        v=dict(E_meV_atom=rms(a[:,0]),S_meV_A3=rms(a[:,S]),F_meV_A=rms(f),
              M_meV_A=rms(q['M'][2]),R_meV_A=rms(q['R'][2]),O_tangent_meV_A=rms(q['tangent'][2]))
        pressure=-np.trace(a[:,S].reshape(-1,3,3),axis1=1,axis2=2)/3
        v.update(pressure_rmse_meV_A3=rms(pressure),pressure_bias_meV_A3=float(-pressure.mean()))
        for tag,per in [('F',(f*f).mean(axis=(1,2))),('MR',q['M+R'][0]/6)]:
            ss=np.bincount(assignment,per);v[tag+'_groups']=np.sqrt(ss/sizes).tolist()
            samples[label,tag]=np.sqrt(ss[bootstrap].sum(1)/sizes[bootstrap].sum(1))
            if label.endswith(('_H4','_linear','_quadratic','_OO')):
                baseline=label.rsplit('_',1)[0];delta=samples[label,tag]-samples[baseline,tag]
                v[tag+'_delta_group_95']=np.quantile(delta,[.025,.975]).tolist()
        out['validation'][label]=v
        print(label,'F/M/R',*(round(v[k+'_meV_A'],7) for k in ('F','M','R')))
    # Compare against the actual frozen FP64 export (not the published
    # deployment-precision column) of shell_probe/RECEIPT.md.
    raw=out['validation']['edge']
    np.testing.assert_allclose([raw[k] for k in ('F_meV_A','E_meV_atom','S_meV_A3')],
                               [8.142501,.049019,.101022],rtol=0,atol=1.e-6)
    keys,result,qc,meta=curves();out.update(curvature_qc=qc,teacher=meta,curvature={})
    # With Ti and Sr fixed, h is additive over oxygen sites. The diagonal
    # O blocks see the same amplitudes up to sign in each paired M/R drive.
    direct={tag:result[[k for k,(_,t) in enumerate(keys) if t[0]==tag],H] for tag in ('M','R')}
    out['max_unit_H4_M_minus_R_eV_A2']=abs(direct['M']-direct['R']).max()
    assert out['max_unit_H4_M_minus_R_eV_A2']<1.e-10
    assert abs(direct['M'][-3:]).max()<1.e-20
    def stiffness(tag):
        return result[[i for i,(_,t) in enumerate(keys) if t[0]==tag]]
    contrast=stiffness('M')-stiffness('R')
    np.testing.assert_allclose(contrast[-3:,LINEAR],-4/3.905**2,atol=1.e-9,rtol=0.)
    np.testing.assert_allclose(contrast[-3:,QUAD],0.,atol=1.e-9,rtol=0.)
    out['cubic_direct_M_minus_R']={'linear':contrast[-1,LINEAR],'quadratic':contrast[-1,QUAD]}
    with open('stiffness.csv','w',newline='') as fp:
        writer=csv.writer(fp,lineterminator='\n');writer.writerow(['parent','mode','unit','MH1',*fits,'H4_unit','linear_unit','quadratic_unit'])
        for (parent,name),r in zip(keys,result):
            writer.writerow([parent,name,'GPa' if name[0] in 'DS' else 'eV/A2',r[Y],*[r[Y+1]+r[:Y]@b for b in fits.values()],r[H],r[LINEAR],r[QUAD]])
    for parent in ('thermal','ideal'):
        for family in ('M','R','D','S','M-R'):
            if family=='M-R':r=contrast[-3:] if parent=='ideal' else contrast[:-3]
            else:r=result[[(p=='4')==(parent=='ideal') and tag[0]==family for p,tag in keys]]
            target=r[:,Y];err=target-r[:,Y+1];c={}
            for k,b in fits.items():
                delta=r[:,:Y]@b;c[k]=dict(rmse=rms(err-delta),bias=float((delta-err).mean()))
                if k.endswith('_H4'):
                    old=b-fits[k.removesuffix('_H4')]
                    c[k].update(increment_rms=rms(r[:,:Y]@old),direct_H4_rms=rms(r[:,H]*b[H]))
            out['curvature'][parent+'_'+family]=dict(target_mean=float(target.mean()),scores=c)
            print(parent,family,'target',target.mean(),'rmse',*[round(c[k]['rmse'],7) for k in ('edge','offset_OO','wide','wide_H4','wide_OO')])
    Path('sto.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print('QC',qc,'fixture',out['kit_first_valid_force_norm_fraction'])

if __name__=='__main__':summarize()
