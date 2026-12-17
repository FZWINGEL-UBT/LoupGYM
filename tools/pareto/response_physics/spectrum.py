"""One-bridge force tests: Loup-Response §6 and response-screening.md §2.

The Cartesian floors below apply to these equally weighted teacher rows only.
Take a maximum, never a sum, across bounds acting on the same components.
"""
import numpy as np

# Variant: (ordinary ceilings on the 16-site-coordinate view, H-only ceilings).
# The single shift uses |y+delta|², NOT the b-free two-spline definition.
CAPS={'one':((2,3),(2,3)),'two_b':((3,5),(3,5)),
      'R0':((3,5),(2,4)),'R1':((4,7),(3,6)),'R2':((5,9),(4,8))}


def singular(A):return np.linalg.svd(A,compute_uv=False)


def rms(A):return float(np.linalg.norm(A)/np.sqrt(A.size))


def tail(s,k):return float(np.linalg.norm(s[k:]))


def transverse(F):
    # Coordinates of the relative translation in an orthonormal Cartesian
    # basis. For 3+3 atoms, N = sqrt(2/3) (F_L-F_R)/2, even with net noise.
    return (F[:,:3,:2].sum(1)-F[:,3:,:2].sum(1))/np.sqrt(6.)


def probes(F):
    H=F[:,[1,2,4,5]].reshape(len(F),12)
    # The O transverse pulls are the signed transverse net (eta times a
    # constant) minus the two corresponding H forces. z centers must stay out.
    return H,np.column_stack([H,F[:,[0,3],:2].reshape(len(F),4)])


def analyse(F,d):
    M=len(F);den=np.sqrt(F.size)
    x=2*(d-d.min())/np.ptp(d)-1
    basis=np.linalg.qr(np.column_stack([np.ones(M),x]))[0]
    def P(A):return A-basis@(basis.T@A)
    def spectra(A):
        centered=A-A.mean(0)
        return singular(centered),singular(np.column_stack([P(centered),P(x[:,None]*centered)]))
    H,U=probes(F);N=transverse(F)
    h,lh=spectra(H);u,lu=spectra(U)
    # U contains both N columns (linear combinations with orthonormal weights).
    # Appending P X² N does not add a profile: eta,x eta,x² eta already occur.
    # Squared operator norm <=3, *not* 2. This tests that the net uses the
    # same eta as the internal response, without fixing any observed direction.
    joint=singular(np.column_stack([P(U),P(x[:,None]*U),P((x*x)[:,None]*N)]))
    # With no shift b, H sees r eta but not eta. Appending (r/r_max)N
    # preserves the H-only ceilings. H and N overlap, so norms <=sqrt(2)
    # before lifting and <=2 after lifting. No division by the teacher net.
    j0,lj0=spectra(np.column_stack([H,(d/d.max())[:,None]*N]))
    net=singular(N);net_floor=net[1]/den
    # Equal-sized fragments have the same residual cost for either net.
    rel=N*np.sqrt(1.5)
    assert np.isclose(net_floor,singular(rel)[1]/np.sqrt(3*M*3*3),rtol=1.e-10,atol=1.e-13)
    values={}
    for key,((a,b),(c,e)) in CAPS.items():
        herr=max(tail(h,c),tail(lh,e)/np.sqrt(2.))
        uerr=max(tail(u,a),tail(lu,b)/np.sqrt(2.))
        shared=tail(joint,b)/np.sqrt(3.)
        if key.startswith('R'):
            shared=max(shared,tail(j0,c)/np.sqrt(2.),tail(lj0,e)/2.)
        values[key]=dict(H_projected=herr/np.sqrt(H.size),H16_projected=uerr/np.sqrt(U.size),
                         H_centered_cart=tail(h,c)/den,H_lifted_cart=tail(lh,e)/(np.sqrt(2.)*den),
                         H16_cart=uerr/den,shared_eta_cart=shared/den,
                         internal_cart=max(herr,uerr,shared)/den,
                         all_cart=max(herr,uerr,shared,net[1])/den)
    spectra_out=dict(H=h,H_lift=lh,H16=u,H16_lift=lu,H16_shared_lift=joint,
                     H_no_b_shared=j0,H_no_b_shared_lift=lj0,relative_net=singular(rel))
    return dict(spectra={k:s.tolist() for k,s in spectra_out.items()},variants=values,
                transverse_cart=net_floor,net_xy_rms=rms(rel),net_axis_rms=[rms(z) for z in rel.T],
                net_total_max=float(np.linalg.norm(F.sum(axis=1),axis=1).max()),
                H_centered_rms=rms(H-H.mean(0)),H16_centered_rms=rms(U-U.mean(0)),
                all_centered_rms=rms(F-F.mean(0)))


def verify():
    # Conservative scalar first variations with independent H directions, a
    # common transverse derivative and a shared radial oxygen profile f.
    rng=np.random.default_rng(1284);d=np.linspace(4.35,4.78,24);M=len(d)
    eta,xi,f=rng.normal(size=(3,M));a,b,c,t,u,v=rng.normal(size=(6,12))
    def forces(H,net):
        F=np.zeros((len(H),6,3));F[:,[1,2,4,5]]=H.reshape(-1,4,3)
        F[:,0]=-F[:,1:3].sum(1);F[:,3]=-F[:,4:].sum(1)
        F[:,0,:2]+=net;F[:,3,:2]-=net
        return F
    for key,((cr,lr),(h,l)) in CAPS.items():
        A=a+(eta*d)[:,None]*b
        if not key.startswith('R'):A+=eta[:,None]*c
        if key!='one':A+=xi[:,None]*t
        if key in ('R1','R2'):A+=f[:,None]*u
        if key=='R2':A+=f[:,None]**2*v
        net=eta[:,None]*[.3,-.7]
        res=analyse(forces(A,net),d)
        assert res['variants'][key]['all_cart']<1.e-12
        assert [sum(x>1e-10 for x in res['spectra'][name]) for name in ('H','H_lift','H16','H16_lift')]==[h,l,cr,lr]
        # A rotating net direction alone breaks every shared-distance variant.
        assert analyse(forces(A,np.column_stack([eta,xi])),d)['transverse_cart']>.05
    # §6 Vandermonde example: centered rank 3 but lifted rank 6.
    x=np.linspace(-1,1,8);A=np.zeros((8,12));A[:,:3]=np.column_stack([x**2,x**4,x**6])
    bad=analyse(forces(A,np.zeros((8,2))),x+2)['variants']['two_b']
    assert bad['H_centered_cart']<1.e-12 and bad['H_lifted_cart']>1.e-5
