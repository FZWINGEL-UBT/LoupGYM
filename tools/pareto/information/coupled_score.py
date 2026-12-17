"""Score only untouched validation. No coefficient learning or selection."""
import csv
import json
from pathlib import Path

import numpy as np

from study import N, SIZE, pred, dataset, require
from analyse import qr,project,rms,groups


def cosine(a,b):
    return float((a*b).sum()/np.linalg.norm(a)/np.linalg.norm(b))


def data(prefix,name):
    values=np.fromfile(prefix+'.'+name,'<f8').reshape(-1,SIZE+216)
    require(np.isfinite(values).all(),'nonfinite result')
    return values[:,:SIZE], values[:,SIZE:]


def fd(name,geometry,dirs):
    values,d=data('cfd',name)
    x=values[0]
    def diff(y):
        a,b,c,e=y[1:].reshape(12,4,-1).transpose(1,0,2)
        return (8*(c-e)-(a-b))/(6.e-5)
    exact=np.r_[-dirs.reshape(3,-1)@x[10:],x[1:10]*np.linalg.det(geometry[1])]
    delta=abs(diff(values[:,0])[:,0]-exact)
    result={'max_cart':max(delta[:3]),'max_affine':max(delta[3:]),'scaled':max(delta/np.maximum(abs(exact),1.))}
    return result,diff(d)[0]


def run():
    y,meta,geometry=dataset('valid')
    q=qr(geometry)
    base=pred('valid','original')
    labels=np.load('valid_pair.npy')[:,:,1,:2]@np.array([.9846596653565114,-.17448594046513613])
    candidate=np.load('../loupi_arms17/candidate-fields.npz')
    dirs=np.load('directions.npy')
    require(np.array_equal(dirs[0],candidate['dirs'][0]),'different directional perturbations')
    models={k:pred('valid',k) for k in ('original','drop_all_odd','drop_scalar_odd','odd_preserve','odd_q_preserve')}
    # In this specific quadratic head the vector polynomial is additive
    # (no scalar x vector cross term). Construct the exact no-vector oracle
    # on the very same odd axis, not the reoptimized scalar-only direction.
    models['odd_fixed_nov']=models['odd_preserve']+(pred('valid','drop_vector_odd')-base)
    checks={}
    for line in Path('coupled.plan').read_text().splitlines():
        name,*values=line.split(); h,co,ch=values[-3:]
        ref='odd_preserve' if name.endswith('_vector') else 'odd_fixed_nov'
        p,d=data('cvalid',name)
        models[name]=p
        column={'0':12,'1':36,'2':60}[h]
        def proxy(key):
            X=candidate[key][:,1,:]
            return (float(co)*X[:,12]+float(ch)*X[:,column]).reshape(30,216)
        a,derivative=fd(name,geometry[0],dirs)
        a.update(max_field=float(abs(d-proxy('X')).max()),
                 relative_dir=float(np.linalg.norm(derivative-proxy('dX')[0])/np.linalg.norm(derivative)),
                 cosine=cosine(d,labels), field_relative_RMSE=float(rms(d-labels)/rms(labels)),
                 max_net=abs(p[:,10:].reshape(30,N,3).sum(1)).max(),
                 max_skew=abs(p[:,1:10].reshape(30,3,3)-p[:,1:10].reshape(30,3,3).transpose(0,2,1)).max(),
                 matched=ref, matched_force_movement=rms((p-models[ref])[:,10:])*1000)
        checks[name]=a
    for name in ('o','narrow','wide'):
        diff=(models[name+'_scalar']-models[name+'_vector'])-(models['odd_fixed_nov']-models['odd_preserve'])
        checks[name+'_scalar']['max_vector_delta_F_discrepancy']=abs(diff[:,10:]).max()
        require(abs(diff[:,10:]).max()<1.e-10,'non-additive vector head')
    Path('coupled_checks.json').write_text(json.dumps(checks,indent=2)+'\n')
    print(json.dumps(checks,indent=2))
    for a in checks.values():
        require(a['scaled']<1.e-5 and a['max_net']<1.e-9 and a['max_skew']<1.e-10,'coupled VJP mismatch')
        require(a['max_field']<1.e-11 and a['relative_dir']<1.e-5,'frozen field mismatch')
    with open('coupled.csv','w') as stream:
        out=csv.writer(stream,lineterminator='\n')
        out.writerow('case group n F E S delta_F move_F move_E move_S F_O F_H worse rms_symmetric rms_antisymmetric stretch_movement_fraction transfer_F transfer_dF transfer_StretchFrac'.split())
        for name,p in models.items():
            ref=models[checks[name]['matched']] if name in checks else base
            err=1000*(p-y);delta=1000*(p-base);transfer=1000*(p-ref)
            e,m,t=[project(q,x[:,10:]) for x in (err,delta,transfer)]
            for key,sel in groups(meta,'valid'):
                force=err[sel,10:].reshape(-1,3,3)
                def scores(x):return [rms(x[sel,10:]),rms(x[sel,0])/N,rms(x[sel,1:10])]
                def fraction(a):
                    return float(a[sel,4:6].sum()/a[sel].sum()) if a[sel].sum() else 0.
                orig=1000*rms((base-y)[sel,10:])
                worse=np.count_nonzero(e[sel].sum(1)>((err-delta)[sel,10:]**2).sum(1)+1.e-8)
                out.writerow([name,key,sel.sum(),*scores(err),rms(force)-orig,*scores(delta),rms(force[:,0]),
                              rms(force[:,1:]),worse,*np.sqrt(e[sel,4:6].mean(0)/216),fraction(m),
                              rms(transfer[sel,10:]),rms(force)-1000*rms((ref-y)[sel,10:]),fraction(t)])


if __name__=='__main__':run()
