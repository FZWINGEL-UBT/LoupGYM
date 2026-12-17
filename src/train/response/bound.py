"""Compile an isolated bounded RSP1 sibling, including all mixed derivatives.

A single density packet still suffices, but a nonlinear function of the SUM
changes support: arbitrary numbers of leaves can now interact at one hub.
The off-diagonal radial Hessian conditioned on fixed X remains separable.
"""
from partition import patch,root

# Calibrated by the training panel, never the failure trigger or validation.
scale=(root.parent/'bound_scale').read_text().strip()
assert float(scale)>0
patch('relay.cuh',('bool valid_mode()const{return ns==2&&mode>=0&&mode<=5;}',
                   'bool valid_mode()const{return ns==2&&mode==3;}'))
p=root/'train.cuh'
s=p.read_text();assert s.count('RSP1')==2
s=s.replace('RSP1','RQB1')
# A bounded checkpoint carries its energy scale in addition to the magic.
# Reject a load at a different scale instead of silently changing the PES.
s=s.replace('out.write("RQB1",4);', 'out.write("RQB1",4);double cap='+scale+';out.write((const char*)&cap,8);')
s=s.replace('char magic[4];in.read(magic,4);','char magic[4];in.read(magic,4);double cap;in.read((char*)&cap,8);if(cap!='+scale+')throw std::runtime_error("quadratic scale mismatch");')
p.write_text(s)

p=root/'kernels.cuh'
s=p.read_text()
a=s.index('    T E{},lambda{},rho=field?')
b=s.index('            #pragma unroll 4',a)
s=s[:a]+'''    T E{},lambda{},rho=field[i],q{},f{},act{},part{},k{};
    int ai=base+66*H+1+l;
    if(l<H){
        q=T(b[l]);
        #pragma unroll 8
        for(int j=0;j<64;j++)q+=T(W[j*H+l])*h.y[j];
        f=sigmoid(q);act=q*f;
        k=T(.025)*T(p[ai+H]);
        part=T(.5)*rho*rho*k*act;
    }
    // q_site=.5*k(X)*h². Bound the total, not individual neurons. b'(q_site)
    // multiplies both k's direct seed and the quadratic part of lambda. Jet
    // propagates b'' when differentiating the parameter pullback for F and S.
    T site_q=sum(part),tq=site_q*T(1./CAP_VALUE);
    T atten=shrink(tq*tq),pull=atten*atten*atten;
    if(l<H){
        T seed=energy_seed<T>(t),a=T(.025)*T(p[ai]);
        T coef=T(.1)*T(u[l])+rho*a;
        E=coef*act+atten*part;
        lambda=(a+rho*k*pull)*act;
        coef+=T(.5)*rho*rho*k*pull;
        h.dh[l]=seed*coef*f*(T(1)+q*(T(1)-f));
        if constexpr(!std::is_arithmetic_v<T>){
            grad(gradp,ai,seed*T(.025)*act*rho);
            grad(gradp,ai+H,seed*T(.0125)*act*rho*rho*pull);
            grad(gradp,base+65*H+l,seed*T(.1)*act);grad(gradp,base+64*H+l,h.dh[l]);
'''.replace('CAP_VALUE',scale)+s[b:]
p.write_text(s)
