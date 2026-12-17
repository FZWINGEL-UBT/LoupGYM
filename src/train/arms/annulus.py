"""Extend ARM1 with signed species probes selected on train-only latent fields.

40: mode 38 with only odd response replaced, 41: mode 38 plus weak, signed,
zero-init annular plane. 42: both. No H packet enters the common channel.
"""
from refine import patch

patch('relay.cuh',('mode<=39','mode<=42'),
      ('    __host__ __device__ bool plane()', '''    __host__ __device__ bool band()const{return mode==40||mode==42;}
    __host__ __device__ bool plane()'''),
      ('mode==36||mode==39;', 'mode==36||mode==39||mode==41||mode==42;'))
patch('lists.cuh', ('c.narrow()?(3.6+skin)', 'c.band()?(c.L+skin)*(c.L+skin):c.narrow()?(3.6+skin)'))
patch('train.cuh', ('if(c.packet(f.sp[h.snd[e]])){','if(c.band()||c.packet(f.sp[h.snd[e]])){'),
      ('f.sp[h.snd[e]]==1?3.6*3.6','!c.band()&&f.sp[h.snd[e]]==1?3.6*3.6'))
# H entries need direct force collection but not encoder gradients. The H
# packet is never read for the annulus. O packets and both base banks remain.
patch('schedule.cuh', ('    if(c.mode&&c.packet(a)){','    if(c.mode&&(c.packet(a)||c.band())){'),
      ('        if(!l){\n            if(c.mode>=19', '        if(!l&&c.packet(a)){\n            if(c.mode>=19'))
patch('probe.cuh',
      ('    auto z=Z[j].z;T ap=', '''    if(h&&c.band()){
        win=val(r)<1.68*1.68?rise(r,1.32,1.68):fall(r,c.L-.55,c.L);
        return {x,{},T(0),T(0),T(0),win.w,win.d,true};
    }
    auto z=Z[j].z;T ap='''),
      ('template<class T> struct Sums {', '''// Match the teacher's quintic in r, not r^2, only in the shoulder.
// Derivative d is wrt r^2; the mixed path gets the tangent of w.
template<class T> RD Gate<T> annulus(T s){
    if(val(s)<=3.3*3.3)return {};
    if(val(s)>=3.6*3.6)return {T(1),T(0)};
    T r=T(sqrt(val(s)));
    if constexpr(!std::is_arithmetic_v<T>)r.d=s.d/(2*r.v);
    T t=(r-T(3.3))*T(1/.3);
    return {Spline<T>::switch5(t),Spline<T>::dswitch5(t)*T(.5/.3)/r};
}
template<class T> struct Sums {'''),
      ('    ProbeEdge<T> reg{};', '    T U{},dU{},field0{},field1{};\n    ProbeEdge<T> reg{};'),
      ('other=other+C[csr.dst[e]]*(a.w*v*v*v*v*v);','''T outer=c.mode>=41?annulus(a.x.dot(a.x)).w:T(1);
                other=other+C[csr.dst[e]]*(outer*a.w*v*v*v*v*v);'''),
      ('                T u{};', '                T u{},odd_u{};'),
      ('                        if(val(v)>0)u+=a.w*(a.hydrogen?eta:T(1))*(a.q+(a.hydrogen?ch:cp)*a.p.dot(y))*v*v*v;', '''                        if(val(v)>0){
                            u+=a.w*(a.hydrogen?eta:T(1))*(a.q+(a.hydrogen?ch:cp)*a.p.dot(y))*v*v*v;
                            if(c.band())odd_u+=a.w*T(a.hydrogen?-.9282:1.7538)*annulus(y.dot(y)).w*v*v*v;
                        }'''),
      ('                    u=sum(u);\n                }else u=na?cache1:cache0;', '''                    u=sum(u);odd_u=c.band()?sum(odd_u):u;
                }else {u=na?cache1:cache0;odd_u=na?field1:field0;}'''),
      ('                    z.add(w,s,u,h);', '''                    if(!na)field0=odd_u;else if(na==1)field1=odd_u;
                    U+=w*u;z.add(w,s,odd_u,h);'''),
      ('                T du=w*(b.u+b.su*s+T(2)*u*b.uu+b.Hu.dot(h));','''                T dOdd=w*(b.u+b.su*s+T(2)*odd_u*b.uu+b.Hu.dot(h));
                T du=w*dU+(c.band()?T(0):dOdd);'''),
      ('T dw=b.W+b.s*s+b.u*u+b.su*s*u+b.uu*u*u+b.ss*s*s+b.H.dot(h)+b.Hu.dot(h)*u;', 'T dw=dU*u+b.W+b.s*s+b.u*odd_u+b.su*s*odd_u+b.uu*odd_u*odd_u+b.ss*s*s+b.H.dot(h)+b.Hu.dot(h)*odd_u;'),
      ('T ds=w*(b.s+b.su*u+T(2)*b.ss*s);','T ds=w*(b.s+b.su*odd_u+T(2)*b.ss*s);'),
      ('auto dh=(b.H+b.Hu*u)*w;', 'auto dh=(b.H+b.Hu*odd_u)*w;'),
      ('                            dy=dy+dr;dx=-dr;dw=du*coef*gq*v*v*v;', '''                            dw=du*coef*gq*v*v*v;
                            if(c.band()){
                                auto mask=annulus(y.dot(y));T scale=dOdd*T(a.hydrogen?-.9282:1.7538);
                                dw+=scale*mask.w*v*v*v;
                                dr=dr+y*(T(2)*scale*a.w*v*v*(mask.d*v-T(3)*inv*mask.w));
                            }
                            dy=dy+dr;dx=-dr;'''),
      ('                                dw+=da;dx=dx-a.x*(T(10)*da*a.w*invd);','''                                auto mask=c.mode>=41?annulus(a.x.dot(a.x)):Gate<T>{T(1),T(0)};
                                dw+=da*mask.w;dx=dx+a.x*(T(2)*da*a.w*(mask.d-T(5)*invd*mask.w));'''),
      ('T I[11]={z.u,z.u*z.u,z.s*z.u,hp*z.u,hp,','T I[11]={U,U*U,z.s*U,hp*U,hp,'),
      ('            if(j==10){','            if(j==10&&c.mode>=41){scale=T(.0002);v=scale*raw;}else if(j==10){'),
      ('        b.u=k[0]+T(2)*k[1]*z.u+k[2]*z.s+k[3]*hp;', '        dU=k[0]+T(2)*k[1]*U+k[2]*z.s+k[3]*hp;'),
      ('b.s=k[2]*z.u+T(2)*k[5]*z.s;', 'b.s=k[2]*U+T(2)*k[5]*z.s;'),
      ('T bhp=k[3]*z.u+k[4];','T bhp=k[3]*U+k[4];'))
