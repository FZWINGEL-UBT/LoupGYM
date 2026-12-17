"""One intervention per validation pass on frozen weights, not retraining or timing."""
import json
from pathlib import Path
import struct
import subprocess as sp
import sys
import tempfile

from receipt import kv


def main(root, model):
    p = bytearray(model.read_bytes())
    magic, ns, hidden, mode = struct.unpack_from('<4siii',p)
    assert magic in (b'SHL1',b'SHW1',b'SHW2') and ns == 2 and hidden == 32
    assert mode in (19,20,21)
    banks = [0,34] if mode==21 else [0]
    oxygen = 48+4*120
    def offset(k, bank=0):
        return oxygen+4*(bank+k)
    def erase(indices):
        return {offset(i,b):0. for i in indices for b in banks}
    actions = {'intact':{},'no_shell':erase(range(19)), 'no_axial':erase([4]), 'no_J':erase([7]),
               'no_scalar':erase([8,9,10,11,12,13,14,18]), 'no_center':erase([15,16]),
               'no_linear_T_U':erase([17,18])}
    if mode>=20:
        actions['flat_radial']={offset(i,b):1. for i in range(19,34) for b in banks}
    if mode==21:
        actions['no_long']={offset(i,0):0. for i in range(19)}
        actions['no_short']={offset(i,34):0. for i in range(19)}
    out = {}
    with tempfile.TemporaryDirectory(dir=root) as work:
        ck = Path(work)/'masked.shl'
        for name, updates in actions.items():
            v = p.copy()
            for k, x in updates.items():
                struct.pack_into('<f',v,k,x)
            ck.write_bytes(v)
            score = sp.check_output([root/'shell','score',ck,'data/valid.xyz'],text=True)
            out[name] = kv(score)
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:]))
