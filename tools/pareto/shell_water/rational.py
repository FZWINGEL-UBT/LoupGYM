"""Specialize a private generate.py output; never patch Relay or the shared shell tree."""
import json
from pathlib import Path
import sys

work = Path(sys.argv[1])
# Parent SHL1 modes 20 and 21 are axial controls and are deliberately NOT
# water modes. SHW1 is fixed-window only. radial.py adds the SHW2 namespace.
config = work/'relay.cuh'
source = config.read_text()
axial = '||mode==20||mode==21'
assert source.count(axial) == 1
config.write_text(source.replace(axial,''))
fit = json.loads(Path(sys.argv[2]).read_text())
assert fit['basis'] == ['OO', 'OH', 'HH']
# Distinct magic locks this fixed prior, including its rounded parameters.
A = tuple(round(v, 2) for v in fit['fit_A'])
c = tuple(fit['c'])
assert A == (10866.71, 13634.51, 3673.43) and c == (24,30,30)
k = work/'kernels.cuh'
s = k.read_text()
old = 'energy+=T(.5*h.A)*d*d*d;ds+=T(-.75*h.A)*q*d*d/s;'
assert s.count(old) == 1
s = s.replace(old, f'''
            if(c.ns==2){{
                // q=b/r, d=q-1. Each direction contributes half the energy.
                // C2 splice, dE/dd=A*d^2*(3+u)/(1+u)^3, dd/ds=-q/(2*s).
                int pair=a+b;
                T A=pair==0?T({A[0]}):pair==1?T({A[1]}):T({A[2]});
                T u=d*(pair==0?T({c[0]}):T({c[1]})),inv=T(1)/(T(1)+u),v=d*inv;
                energy+=T(.5)*A*d*v*v;
                ds-=T(.25)*A*q*v*v*(T(3)+u)*inv/s;
            }} else {{{old}}}''')
k.write_text(s)
k = work/'train.cuh'
s = k.read_text()
assert s.count('SHL1') == 2
k.write_text(s.replace('SHL1','SHW1'))
