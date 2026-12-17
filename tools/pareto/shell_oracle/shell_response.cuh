// Attribution: extracted verbatim (code block in §1, unchanged below this banner)
// from user-supplied "Loup shell interaction _ Reference implementation and checks.md"
// (17 December 2026; Downloads). Algebra reference, not a launch-ready CUDA kernel.
// Interface: loup_shell::{V,Sums,accumulate,features,seed,Pull,pull,Grad,unweight}.
#pragma once
// C++17 reference fragment. No dependencies. Scalar S may carry a tangent.
// This is an algebra reference, not a launch-ready CUDA kernel.
#ifdef __CUDACC__
#define SHELL_FN __host__ __device__ __forceinline__
#else
#define SHELL_FN inline
#endif
namespace loup_shell {
template<class S> struct V { S x{},y{},z{}; };
template<class S> SHELL_FN V<S> operator+(V<S> a,V<S> b) {
  return {a.x+b.x,a.y+b.y,a.z+b.z};
}
template<class S> SHELL_FN V<S> operator*(V<S> a,S t) {
  return {a.x*t,a.y*t,a.z*t};
}
template<class S> SHELL_FN S dot(V<S> a,V<S> b) {
  return a.x*b.x+a.y*b.y+a.z*b.z;
}
template<class S> SHELL_FN V<S> cross(V<S> a,V<S> b) {
  return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};
}
template<class S> struct Sums {
  V<S> P{},L{},R{},Jx{},Jy{},Jz{},Vq{};
  S T{},D{},B{},U{},C{},H{};
};
template<class S> SHELL_FN void accumulate(Sums<S>& z,V<S> n,V<S> v,S u) {
  S t=dot(n,v);
  z.P=z.P+v; z.L=z.L+n*t; z.R=z.R+cross(n,v);
  z.Jx=z.Jx+v*n.x; z.Jy=z.Jy+v*n.y; z.Jz=z.Jz+v*n.z;
  z.T=z.T+t; z.D=z.D+dot(v,v); z.B=z.B+t*t;
  z.U=z.U+u; z.Vq=z.Vq+n*u; z.C=z.C+u*u; z.H=z.H+u*t;
}
// Call after summing components over a hub. For a nonlinear head compute
// invariants first, then use the head's partials as b in seed() below.
template<class S> SHELL_FN void features(const Sums<S>& z,S* out) {
  out[0]=dot(z.P,z.P); out[1]=dot(z.P,z.L); out[2]=dot(z.L,z.L);
  out[3]=z.T*z.T; out[4]=dot(z.R,z.R); out[5]=z.D; out[6]=z.B;
  out[7]=dot(z.Jx,z.Jx)+dot(z.Jy,z.Jy)+dot(z.Jz,z.Jz);
  out[8]=z.U*z.U; out[9]=z.U*z.T; out[10]=dot(z.Vq,z.Vq);
  out[11]=dot(z.Vq,z.P); out[12]=dot(z.Vq,z.L);
  out[13]=z.C; out[14]=z.H;
}
template<class S> SHELL_FN Sums<S> seed(const Sums<S>& z,const S* b) {
  const S two=S(2);
  Sums<S> g{};
  g.P=z.P*(two*b[0])+z.L*b[1]+z.Vq*b[11];
  g.L=z.P*b[1]+z.L*(two*b[2])+z.Vq*b[12];
  g.T=two*b[3]*z.T+b[9]*z.U; g.R=z.R*(two*b[4]); g.D=b[5]; g.B=b[6];
  g.Jx=z.Jx*(two*b[7]); g.Jy=z.Jy*(two*b[7]); g.Jz=z.Jz*(two*b[7]);
  g.U=two*b[8]*z.U+b[9]*z.T;
  g.Vq=z.Vq*(two*b[10])+z.P*b[11]+z.L*b[12];
  g.C=b[13]; g.H=b[14]; return g;
}
template<class S> struct Pull { V<S> n,v; S u; };
template<class S> SHELL_FN Pull<S> pull(const Sums<S>& g,V<S> n,V<S> v,S u) {
  S t=dot(n,v),dt=g.T+dot(n,g.L)+S(2)*g.B*t+g.H*u;
  V<S> jv{dot(g.Jx,v),dot(g.Jy,v),dot(g.Jz,v)};
  V<S> jtn=g.Jx*n.x+g.Jy*n.y+g.Jz*n.z;
  return {g.L*t+v*dt+cross(v,g.R)+jv+g.Vq*u,
          g.P+n*dt+cross(g.R,n)+jtn+v*(S(2)*g.D),
          g.U+dot(n,g.Vq)+S(2)*g.C*u+g.H*t};
}
// n=x/r0, v=w(r^2)*p and u=w(r^2)*q. Returns gradients with respect to x,p,q.
// Add the sender derivatives to the local encoder's reverse.
template<class S> struct Grad { V<S> x,p; S q; };
template<class S> SHELL_FN Grad<S> unweight(Pull<S> g,V<S> x,V<S> p,S q,
                                             S inv_r0,S w,S dw_ds) {
  S dw=dot(g.v,p)+g.u*q;
  return {g.n*inv_r0+x*(S(2)*dw_ds*dw),g.v*w,g.u*w};
}
} // namespace loup_shell
#undef SHELL_FN
