"""RIN1 ablation: change only the compact geometry filter support R→a.

All controls and cold-start draws remain identical (including the intended
band shape in *scaled* coordinates). The old physical knot radii and initial
peak move by a/R; this is a support+resolution test, not a pure deletion.
The bridge, envelope, skin list and short encoder retain their original radii.
"""
from pathlib import Path
import sys

work=Path(sys.argv[1])
for name in ['bridge.cuh','packed.cuh','kernels.cuh']:
    p=work/name
    text=p.read_text()
    if name=='bridge.cuh':
        old='density(T s){return {s*T(16),T(16)};}'
        assert text.count(old)==1
        text=text.replace(old,'''density(T s,const Config& c){
    // s=|x|²/R²; both value and derivative use the same knot rescaling.
    // eval/back<true> omit k>=16 controls, so the extension is exactly C² zero.
    T scale=T(16*c.L*c.L/(c.R*c.R));return {s*scale,scale};
}''')
    text=text.replace('density(s)','density(s,c)').replace('density(ds)','density(ds,c)')
    p.write_text(text)
p=work/'train.cuh'
s=p.read_text()
assert s.count('RSP1')==2
p.write_text(s.replace('RSP1','RIN1'))
