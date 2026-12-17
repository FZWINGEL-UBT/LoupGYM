"""Predeclared Loup-R single-bridge witnesses. Do not select on teacher answers."""
import numpy as np

M=24
RADIUS=4.80
LOCAL=3.45
BOX=26.
DIST=np.linspace(4.35,4.78,M)
TWIST=np.arange(M)*np.pi/M
# Per end: tilt from outward axis, azimuth of tilted bisector, transverse roll
# (degrees), OH lengths (Å), HOH angle (degrees). Both azimuths vary across
# scans; no shape is changed within a distance scan.
CAPS=[((7,13,28,.96,.96,104.5),(10,117,61,.96,.96,104.5)),
      ((16,134,79,.94,.98,103),(6,241,144,.99,.95,106)),
      ((9,228,127,.97,.935,105),(19,38,83,.93,.985,102)),
      ((12,64,69,.97,.98,107),(13,315,112,.95,.975,101)),
      ((18,309,97,.955,.94,105.5),(9,201,23,.965,.985,103)),
      ((6,179,156,.95,.98,102),(11,82,58,.965,.945,106))]


def cap(sign,spec):
    beta,az,roll,l1,l2,angle=spec
    t,a,g,h=np.deg2rad([beta,az,roll,angle/2])
    u=np.array([np.cos(a),np.sin(a),0.])
    v=np.array([-np.sin(a),np.cos(a),0.])
    z=np.array([0.,0.,sign])
    b=np.sin(t)*u+np.cos(t)*z
    p=np.cos(g)*(np.cos(t)*u-np.sin(t)*z)+np.sin(g)*v
    return np.array([np.zeros(3),l1*(np.cos(h)*b+np.sin(h)*p),l2*(np.cos(h)*b-np.sin(h)*p)])


def symmetric(phi):return (0,0,np.rad2deg(phi),.96,.96,104.5)


def frame(d,left,right):
    # Round each translated center once, then add its immutable rigid arms.
    origin=np.array([8.,8.,7.])
    return np.vstack([origin+cap(-1,left),(origin+[0.,0.,d])+cap(1,right)])


def audit_panel(x,twist=False,isolated=False):
    # All intrafragment distances remain short. Nonzero images are separated
    # by at least the shortest lattice vector minus the *diameter*, including
    # after simultaneous rigid rotations of the cell and the cap pair.
    dist=np.linalg.norm(x[:,:,None]-x[:,None,:],axis=-1)
    image_lower=BOX-dist.max()
    assert image_lower>6.
    assert max(dist[:,:3,:3].max(),dist[:,3:,3:].max())<LOCAL
    cross=dist[:,:3,3:].reshape(M,9)
    if isolated:
        assert cross.min()>6.
    else:
        assert (cross[:,0]>LOCAL).all() and (cross[:,0]<RADIUS).all()
        assert cross[:,1:].min()>RADIUS
        np.testing.assert_allclose(cross[:,0],cross[0,0] if twist else DIST,rtol=0.,atol=5.e-15)
    if not twist:
        for start in (0,3):
            v=x[:,start:start+3]-x[:,start:start+1]
            assert np.max(abs(v-v[0]))<5e-15
    return dict(other_min_A=float(cross[:,1:].min()),image_min_bound_A=float(image_lower),
                student_cross_count=int((cross[0]<RADIUS).sum()),
                teacher_cross_counts=(cross<6.).sum(axis=1).tolist())


def scans():
    groups={f'asym{i}':np.array([frame(d,left,right) for d in DIST]) for i,(left,right) in enumerate(CAPS)}
    groups['symmetric']=np.array([frame(d,symmetric(.37),symmetric(0.)) for d in DIST])
    for d in [4.35,4.55,4.78,8.]:
        groups[f'twist{d:.2f}']=np.array([frame(d,symmetric(t),symmetric(0.)) for t in TWIST])
    audit={k:audit_panel(v,k.startswith('twist'),k=='twist8.00') for k,v in groups.items()}
    Z=np.array([8,1,1]*2,dtype=np.int32)
    cell=np.broadcast_to(BOX*np.eye(3),(len(groups),3,3))
    return Z,np.stack(list(groups.values())),cell,list(groups),audit


def repeats():
    yield 'native',np.eye(3),np.zeros(3),np.arange(6)
    yield 'reordered',np.eye(3),np.array([2.31,-.57,1.3]),np.array([4,1,5,0,2,3])
    for i,angle in enumerate([.643,-1.207]):
        axis=np.roll(np.array([1.,-2.,3.]),i);axis/=np.linalg.norm(axis)
        K=np.cross(np.eye(3),axis)
        Q=np.eye(3)+np.sin(angle)*K+(1-np.cos(angle))*(K@K)
        yield f'rotated{i}',Q,np.array([-.31,.19,.53]),np.roll(np.arange(6)[::-1],i)
