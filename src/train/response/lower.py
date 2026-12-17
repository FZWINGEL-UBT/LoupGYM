"""One-sided C² extension: identity down to -C, bounded below by -2C.

Only the energy continuation changes. Jet differentiation propagates both
b' and b'' into k, lambda and short features, with b'=1 and b''=0 at -C.
"""
from bound import patch,root,scale

cap=(root.parent/'lower_scale').read_text().strip()
assert float(cap)>0
patch('kernels.cuh',
      ('    T site_q=sum(part),tq=site_q*T(1./'+scale+');\n    T atten=shrink(tq*tq),pull=atten*atten*atten;', '''    T site_q=sum(part),atten=T(1),pull=T(1),cap=T('''+cap+''');
    if(val(site_q)<-val(cap)){
        T tq=(site_q+cap)/cap;
        atten=shrink(tq*tq);pull=atten*atten*atten;
    }'''),
      ('        E=coef*act+atten*part;', '''        E=coef*act+atten*part;
        if(!l)E+=(atten-T(1))*cap;'''))
p=root/'train.cuh'
s=p.read_text();assert s.count('RQB1')==2
s=s.replace('RQB1','RQL1').replace('double cap='+scale+';','double cap='+cap+';').replace('if(cap!='+scale+')','if(cap!='+cap+')')
p.write_text(s)
