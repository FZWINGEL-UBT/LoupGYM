"""64-angle scans, using rigid torque rather than differences of large atom offsets."""
from pathlib import Path
import csv
import json
import sys
import numpy as np
from teacher import digest, load

N=64
names=['roll_4.1','roll_4.55','twist_4.1','twist_4.55']
phi=np.arange(N)*np.pi/N

def samples():
    lines=Path('dimers_teacher.xyz').read_text().splitlines()
    assert len(lines)==8*4*N
    e=np.array([float(s.split('REF_energy=')[1].split()[0]) for s in lines[1::8]])
    v=np.array([[l.split()[1:] for l in lines[i+2:i+8]] for i in range(0,len(lines),8)],float)
    return v[:,:,:3],e,v[:,:,-3:]


def torque(x,f):
    return np.cross(x[:,:3]-x[:,:1],f[:,:3]).sum(axis=1)[:,2]*1e3


def checks(bundle):
    x,E,F=samples()
    engine,meta=load(bundle,'default','e5ccf5837f685899811a68754e7c994393bfd1a81720393b03c643b46c70bc69')
    engine.set_system([8,1,1]*2,skin=0.)
    assert 25-np.ptp(x,axis=1).max()>engine.cutoff()
    checks={}
    for key in ('larger_cell','translated_wrapped','exchanged','separated'):
        y=x.copy();L=25.
        if key=='larger_cell':L=38.
        if key=='translated_wrapped':y=(x+np.array([19.75,19.5,19.25]))%L
        if key=='exchanged':y[:,[1,2]]=x[:,[2,1]]
        if key=='separated':
            L=40.
            y[:,3:]+=np.array([15.,0.,0.])
            assert np.linalg.norm(y[:,:3,None]-y[:,None,3:],axis=-1).min()>engine.cutoff()
        labels=[engine.evaluate(r,np.eye(3)*L,False) for r in y]
        e=np.array([q[0] for q in labels]);f=np.stack([q[1] for q in labels])
        if key=='exchanged':f[:,[1,2]]=f[:,[2,1]]
        if key=='separated':
            checks[key]=dict(range_meV=float(np.ptp(e)*1000),max_torque_meV=float(abs(torque(x,f)).max()))
            assert np.ptp(e)*1e3<.005 and abs(torque(x,f)).max()<.005
        else:
            checks[key]=dict(max_dE_meV=float(1000*abs(e-E).max()),max_dF_meV_A=float(1000*abs(f-F).max()))
            assert 1000*abs(e-E).max()<.005 and 1000*abs(f-F).max()<.015
    # Independent angular energy secant about the rotating first oxygen.
    errs=[]
    for i in [k*N+j for k in range(4) for j in (5,13,22,44)]:
        def energy(t):
            c,s=np.cos(t),np.sin(t);r=x[i].copy()
            r[1:3]=r[0]+(r[1:3]-r[0])@np.array([[c,s,0],[-s,c,0],[0,0,1]])
            return 1e3*engine.evaluate(r,np.eye(3)*25,False)[0]
        h=.02
        fd=(energy(2*h)-8*energy(h)+8*energy(-h)-energy(-2*h))/(12*h)
        errs.append(fd-torque(x,F)[i])
    checks['torque_negative_dE_dphi_meV']=dict(rms=float(np.mean(np.square(errs))**.5),max_abs=float(np.max(np.abs(errs))))
    assert np.max(np.abs(errs))<.1
    Path('checks.json').write_text(json.dumps(checks,indent=2)+'\n')


def report():
    x,e,f=samples();out=dict(teacher=json.loads(Path('water_teacher.json').read_text()),
        checks=json.loads(Path('checks.json').read_text()),student_sha256={
            's23n05w':'9f6962fc458f0f9a0e649dfda6b13d089cc026cc52cdd0da9aa2b13cd6419e8e',
            'compactP':digest('compactP.loupt')},scans={})
    assert out['teacher']['xyz_sha256']==digest('dimers_teacher.xyz')
    predictions={'OFF24':(e,f)}
    for model,file in [('s23n05w','water.bin'),('compactP','compactP.bin')]:
        raw=np.fromfile(file,'<f8');n=len(e)
        assert raw.size==n*28 and np.isfinite(raw).all()
        predictions[model]=(raw[:n],raw[n:19*n].reshape(-1,6,3))
    curves=[];rms=lambda v:float(np.mean(np.square(v))**.5)
    for k,name in enumerate(names):
        sl=slice(k*N,(k+1)*N);r=x[sl]
        gap=np.linalg.norm(r[:,:3,None]-r[:,None,3:],axis=-1).min(axis=(1,2))
        d={} ;out['scans'][name]=dict(min_gap_A=float(gap.min()),metrics=d)
        # axis is the unoriented H-H line, normalized for the quoted k.
        v=r[:,1]-r[:,2];u=r[:,4]-r[:,5]
        axis=(np.einsum('ij,ij->i',v,u)/(np.linalg.norm(v,axis=1)*np.linalg.norm(u,axis=1)))**2
        assert np.allclose(axis,(np.sin(phi) if k<2 else np.cos(phi))**2)
        values={}
        for model,(E,F) in predictions.items():
            de=(E[sl]-E[sl][0])*1e3;de-=de.mean()
            tau=torque(r,F[sl]);values[model]=(de,tau)
            omega=2*np.arange(1,8);angles=omega[:,None]*phi
            a=2*np.cos(angles)@de/N;b=2*np.sin(angles)@tau/N
            metric=dict(energy_range_meV=float(np.ptp(de)),peak_torque_meV=float(abs(tau).max()),
                        energy_cos_2_to_14_meV=a.tolist(),torque_sin_2_to_14_meV=b.tolist(),
                        torque_rms_meV=rms(tau),sin2_residual_fraction=rms(tau-b[0]*np.sin(2*phi))/rms(tau),
                        harmonic_consistency_meV=float(abs(omega*a-b).max()))
            # Unexplained bisector torque alone imposes this Euclidean bound
            # on all 18 components (not a liquid error prediction).
            lever=np.sqrt(np.sum((r[:,1:3,:2]-r[:,0:1,:2])**2,axis=(1,2)))
            if model=='OFF24':
                metric.update(blind_torque_force_lower_bound_meV_A=rms(tau/lever)/np.sqrt(18),
                             k_axis_meV=float(b[0]*(-1 if k<2 else 1)),
                             k_axis_raw_HH_meV_A4=float(b[0]*(-1 if k<2 else 1)/np.linalg.norm(v[0])**4))
            else:
                metric.update(torque_error_rms_meV=rms(tau-values['OFF24'][1]),
                              centered_energy_error_rms_meV=rms(de-values['OFF24'][0]),
                              force_error_rms_meV_A=1000*rms(F[sl]-f[sl]))
            d[model]=metric
        # Independent check against kit/diagnostics.json (FP64 s23n05w).
        expected=[30.4153092953,4.6181683634,4.3587660235,.7082158971][k]
        assert abs(d['s23n05w']['energy_range_meV']-expected)<1e-5
        for i,t in enumerate(phi):
            curves.append([name,i,t,gap[i],axis[i],*[a[i] for pair in values.values() for a in pair]])
    for key,other in [('twist_4.1','twist_4.55'),('twist_4.55','twist_4.1')]:
        k=out['scans'][key]['metrics']['OFF24']['k_axis_meV'];d0=float(key.split('_')[1]);d1=float(other.split('_')[1])
        obs=np.array([c[6] for c in curves if c[0]==other])
        out['scans'][key]['transfer_to_'+other]={str(power):dict(predicted_k_meV=k*(d0/d1)**power,
            torque_error_rms_meV=rms(obs-k*(d0/d1)**power*np.sin(2*phi))) for power in (0,5)}
    with open('curves.csv','w',newline='') as fp:
        w=csv.writer(fp,lineterminator='\n');w.writerow(['scan','k','phi_rad','gap_A','normalized_axis_dot_squared',
          *[m+'_'+q for m in predictions for q in ('centered_E_meV','torque_meV')]])
        w.writerows(curves)
    Path('water.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    for name,row in out['scans'].items():
        print(name,[(k,v['energy_range_meV'],v['torque_sin_2_to_14_meV'][:2]) for k,v in row['metrics'].items()])
    print(out['checks'])

if __name__=='__main__':
    if len(sys.argv)>1:checks(sys.argv[1])
    report()
