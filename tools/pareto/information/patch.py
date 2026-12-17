"""Insert a diagnostic-only additive correction in a private Loup-T copy."""
from hashlib import sha256
from pathlib import Path

src = Path('base/loupt/loupt.cu').read_bytes()
assert sha256(src).hexdigest() == '70feeacb6d391b35bdec804c43d56416570cf93668555f9d1a3cadd62d697904'
code = src.decode()

def before(anchor, text):
    global code
    assert code.count(anchor) == 1, anchor
    code = code.replace(anchor, text+'\n'+anchor)


before('struct HostFrameData {', '#include "intervention.cuh"')
args = 'Fields f{bz.p,brow.p,bsnd.p,bvec.p,xm.p,vs.p,par(iWss),par(iWsd),par(iWdd1),par(iWdd2)};'
before('                k_b2r_quad_fwd<T><<<nblk(N), 256, 0, st>>>(N, D, scale, xm.p,', '''
                if (cut.receiver) {
                    '''+args+'''
                    apply_edges<false><<<nblk(32*N),256,0,st>>>(N,f,cut,outer);
                    subtract_field<<<nblk(N),256,0,st>>>(N,bz.p,cut,outer,rphi.p,rE.p);
                }''')
before('            } else {\n            l2_head_bwd(false);', '''
                if (cut.receiver) {
                    '''+args+'''
                    apply_edges<true><<<nblk(32*N),256,0,st>>>(N,f,cut,outer,rphib.p,rEb.p,g_e.p,xmb.p,vsb.p);
                }''')
Path('native.cu').write_text(code)
