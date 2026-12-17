"""Read frozen OFF24 labels; emit SVD/torque receipts without fitting the teacher."""
import csv
import json
from pathlib import Path
import numpy as np
import panels
from spectrum import CAPS,analyse,rms,transverse,verify
from teacher import digest


def torque(x,E,F):
    # The two rotation directions have disjoint support and unit-normalized
    # lever arms. On one isolated bridge every rank-0/1 packet in this family
    # is blind to twist. Unlike the same-bisector scan this is an actual cut.
    phi=panels.TWIST
    arms=(x[:,:3]-x[:,:1],x[:,3:]-x[:,3:4])
    left,right=[np.cross(a,b).sum(1)[:,2] for a,b in zip(arms,(F[:,:3],F[:,3:]))]
    lever=np.array([np.linalg.norm(a[:,:,:2],axis=(1,2)) for a in arms])
    cart=rms(np.hypot(left/lever[0],right/lever[1]))/np.sqrt(18.)
    e=E-E.mean();harmonics=np.arange(2,10,2)
    b=2*np.sin(harmonics[:,None]*phi)@left/len(phi)
    a=2*np.cos(harmonics[:,None]*phi)@e/len(phi)
    return dict(range_meV=float(np.ptp(E)),tau_rms_meV=rms(left),tau_max_meV=abs(left).max(),
                axial_torque_closure_meV=abs(left+right).max(),tau_sin_even_meV=b.tolist(),
                E_cos_even_meV=a.tolist(),sin2_minus_2cos2_meV=b[0]-2*a[0],
                blind_whole_cart_meV_A=cart)


def derivative_check(E,F):
    # dE/dd = -sum F_right,z = sum F_left,z, with no external field.
    h=panels.DIST[1]-panels.DIST[0]
    slope=(E[:-4]-8*E[1:-3]+8*E[3:-1]-E[4:])/(12*h)
    net=(F[:,:3,2]-F[:,3:,2]).sum(1)*.5
    return dict(axial_net_rms=rms(net),axial_energy_derivative_error_rms=rms(slope-net[2:-2]))


def summary(F,E):
    result=analyse(F,panels.DIST)
    result.update(derivative_check(E,F))
    return result


def aggregate(radial,names):
    # Per-view per-panel maxima are valid simultaneously because these
    # six panels have disjoint rows. Equal panel sizes => RMS of floors.
    rows=[radial[name] for name in names]
    def pool(fn):return rms(np.array([fn(row) for row in rows]))
    out={k:pool(lambda r:r[k]) for k in ('H_centered_rms','H16_centered_rms','all_centered_rms',
                                         'axial_net_rms','net_xy_rms','transverse_cart')}
    for key in CAPS:
        out[key]={k:pool(lambda r:r['variants'][key][k]) for k in rows[0]['variants'][key]}
    return out


def congruent_bound(x,F):
    # The first predeclared panel uses congruent, equal-arm OHH caps. At
    # either O, a local polar vector is parallel to its bisector by O(3)
    # and H exchange. Identical short maps give the same coefficient. Thus
    # N is not just rank one: its axis is fixed before looking at any labels.
    # This applies to the single *polar* shifted bridge, not a general B2-P.
    u=x[:,1:3]-x[:,:1];v=x[:,4:]-x[:,3:4]
    np.testing.assert_allclose(u@u.transpose(0,2,1),v@v.transpose(0,2,1),atol=2e-14,rtol=0.)
    assert np.ptp(np.linalg.norm(u,axis=-1))<1e-14
    def unit(a):return a/np.linalg.norm(a)
    left,right=unit(u[0].sum(0)),unit(v[0].sum(0))
    axis=unit((right-left)[:2])
    # At fixed local packets on this cut the free longitudinal bilinear
    # (p_L·y)(p_R·y) gives a distinct explicit direction. Unit y or y/R
    # changes a radial factor only. By contrast T_L:T_R has none.
    longitudinal=unit(right[2]*left[:2]+left[2]*right[:2])
    design=np.column_stack([axis,longitudinal])
    s=np.linalg.svd(design,compute_uv=False)
    assert s[1]>1.e-6
    def orthogonal_floor(direction):
        orth=np.array([-direction[1],direction[0]])
        return [np.linalg.norm(transverse(f)@orth)/np.sqrt(f.size) for f in F]
    return dict(panel='asym0',selection='Predeclared panel; post-hoc geometric projections, not independent confirmation.',
        cap_geometry='Both OHH 0.96 Å equal arms, 104.5 degrees. Outward bisectors tilted by 7 and 10 degrees. Not the coaxial symmetric scan.',
        left_unit_bisector=left.tolist(),right_unit_bisector=right.tolist(),
        axis_xy=axis.tolist(),cart_floor_by_pose=orthogonal_floor(axis),
        longitudinal_only_axis_xy=longitudinal.tolist(),longitudinal_only_cart_floor_by_pose=orthogonal_floor(longitudinal),
        axis_angle_degrees=float(np.rad2deg(np.arctan2(abs(np.linalg.det(design)),abs(axis@longitudinal)))),
        two_unit_axis_singular_values=s.tolist(),condition_number=s[0]/s[1],
        free_B2P='Independent scalar-polar and longitudinal coefficients span both transverse directions on this panel. No axis-only floor for their combination; this does not assert a realizable radial fit.',
        tensor='T:T with no bond direction gives no new transverse axis. It can rescale a shared slope and resolve relative plane twist.')


def run():
    verify()
    meta=json.loads(Path('bridge_teacher.json').read_text())
    assert meta['labels_sha256']==digest('bridge.npz')
    Z,x,cell,names,audit=panels.scans()
    with np.load('bridge.npz',allow_pickle=False) as data:
        for k,v in [('Z',Z),('x',x),('cell',cell),('names',names)]:np.testing.assert_array_equal(data[k],v)
        E=data['E'];F=data['F']*1e3
    assert meta['geometry']==audit
    E=1e3*(E-E[0,:,0][None,:,None])
    radial={};twist={};noise={};pooled=[]
    asym=[name for name in names if name.startswith('asym')]
    for j,ctrl in enumerate(meta['controls']):
        tag=ctrl['name'];scans={};angles={};diff={}
        for i,k in enumerate(names):
            v=F[j,i];e=E[j,i]
            if k.startswith('twist'):
                angles[k]=torque(x[i],e,v)
            else:
                scans[k]=summary(v,e)
            diff[k]=dict(force_rms=rms(v-F[0,i]),force_max=abs(v-F[0,i]).max(),
                         energy_max_meV=abs(e-E[0,i]).max())
        radial[tag]=scans;twist[tag]=angles;noise[tag]=diff
        pooled.append(aggregate(scans,asym))
    # The transformed samples are equivalent poses of the same geometries,
    # not independent teacher draws or a rigorous error bound for exact OFF24.
    err=F[1:,:len(asym)]-F[0,:len(asym)]
    movement=max(map(rms,err))
    centered=max(rms(f-f.mean(axis=1,keepdims=True)) for f in err)
    net_noise=max(np.linalg.norm(transverse(f.reshape(-1,6,3)))/np.sqrt(f.size) for f in err)
    metric=lambda key:[a[key]['all_cart'] for a in pooled]
    controls={key:[min(metric(key)),max(metric(key))] for key in CAPS}
    for key in CAPS:assert np.ptp(metric(key))<=2*movement+1e-12
    assert movement<.03, movement
    assert max(a['twist8.00']['tau_max_meV'] for a in twist.values())<.005
    assert max(r['axial_energy_derivative_error_rms'] for r in radial['native'].values())<.1
    congruent=congruent_bound(x[0],F[:,0])
    assert min(congruent['cart_floor_by_pose'])>=max(r['asym0']['transverse_cart'] for r in radial.values())
    print('pose error: centered force',centered,'relative net Cartesian',net_noise,'congruent asym0',congruent)
    out=dict(teacher=meta,units='Forces, singular values and RMS floors in meV/Å; energies/torques in meV.',
             variants='one: single shift; two_b: independent b; R0/1/2: no b with none/linear/quadratic field',
             rank_caps_16_and_12_centered_lifted=CAPS,distances_A=panels.DIST.tolist(),
             cap_spec='tilt from outward, azimuth, transverse roll (deg), OH1, OH2 (Å), HOH (deg)',
             asymmetric_caps=panels.CAPS,asymmetric_panel_rms=pooled[0],
             congruent_asym0=congruent,
             numerical_control=dict(max_asymmetric_force_rms_difference=movement,
               max_asymmetric_centered_force_rms_difference=centered,max_relative_net_cart_difference=net_noise,
               all_cart_range_observed=controls,pose_differences=noise,
               warning='Empirical native precision check, not an independent confidence interval or a bound on teacher rounding.'),
             radial=radial['native'],twist=twist['native'],
             pose_transverse_floors={t:{k:v['transverse_cart'] for k,v in d.items()} for t,d in radial.items()},
             pose_twist_floors={t:{k:v['blind_whole_cart_meV_A'] for k,v in d.items()} for t,d in twist.items()})
    Path('bridge.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    with Path('forces.csv').open('w',newline='') as fp:
        writer=csv.writer(fp,lineterminator='\n')
        writer.writerow(['panel','distance_A','phi_rad','E_minus_first_meV',
                         *[f'{s}{a}_meV_A' for s in ('OL','H1L','H2L','OR','H1R','H2R') for a in 'xyz']])
        for i,k in enumerate(names):
            for j in range(panels.M):
                writer.writerow([k,x[i,j,3,2]-x[i,j,0,2],panels.TWIST[j] if k.startswith('twist') else '',
                                 E[0,i,j],*F[0,i,j].ravel()])
    print('asymmetric pooled',json.dumps(pooled[0]))
    print('pose range',controls,'max RMS force movement',movement)
    for k,v in radial['native'].items():print(k,'T',v['transverse_cart'],'internal',*[v['variants'][u]['internal_cart'] for u in CAPS])
    for k,v in twist['native'].items():print(k,v)


if __name__=='__main__':run()
