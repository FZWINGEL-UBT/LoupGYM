"""Verify native frozen and refitted safety interventions on identical damaged frames.
Usage: python3 bounded.py ../loupr17 bound42 trace2   (or lower42)
No time integration, teacher score, or new parameter optimization.
"""
import json
from pathlib import Path
import struct
import sys
import tempfile
import numpy as np
import gram
import witness


def run(root, fit, trace):
    model = root/fit/'model.shl'
    parent = root/'ls342/model.shl'
    inputs = [root/trace/'frames.xyz', root/trace/'steps.tsv']
    files = [model, parent, *inputs, Path(__file__), Path(gram.__file__), Path(witness.__file__),
             Path(__file__).with_name('reference.cpp')]
    new, old = model.read_bytes(), parent.read_bytes()
    tag, scale, ns, H, mode, a, R, taper, offset = struct.unpack_from('<4sd3i4d', new)
    assert tag in (b'RQB1', b'RQL1') and scale > 0
    assert old[:4] == b'RSP1' and old[4:48] == new[12:56] and ns == 2 and mode == 3
    steps, h, z, x, _, motion = map(np.array, zip(*witness.load(inputs[0])))
    nf, n = z.shape
    log = np.loadtxt(inputs[1], skiprows=1, ndmin=2)
    assert np.array_equal(log[:, 0], steps)
    atom = log[:, 5].astype(int)
    idx = np.arange(nf)
    unit = motion[idx, atom]/log[:, 4:5]
    assert np.allclose(np.linalg.norm(unit, axis=1), 1.)
    direction = np.zeros_like(x[-1]); direction[atom[-1]] = unit[-1]
    out = dict(magic=tag.decode(), C_eV=scale, frame_steps=steps.tolist(), tracked_atoms=atom.tolist())
    # Header surgery changes only the bound, never a readout or a learned filter.
    with tempfile.NamedTemporaryFile(dir=Path.cwd()) as fp:
        fp.write(new[:12]+old[4:]);fp.flush()
        for name, ck in [('frozen', Path(fp.name)), ('refit', model)]:
            dump = root/(fit+'-fixed')/(trace+'-'+name+'.tsv')
            ew = Path(str(dump)+'.ew')
            files.extend([dump, ew])
            gpu = np.loadtxt(dump).reshape(nf, n, 12)
            obs = np.loadtxt(ew, ndmin=2)
            assert np.array_equal(gpu[:, :, 9:], motion) and np.array_equal(gpu[:, :, 2], z)
            assert (gpu[:, :, 0] == idx[:, None]).all() and (gpu[:, :, 1] == np.arange(n)).all()
            assert np.array_equal(obs[:, 0], idx)
            terms, fields = gram.reference(ck, max(a,R), h, x, z, 'witness')
            raw = .5*fields[:, :, 1]*fields[:, :, 0]**2
            if tag == b'RQL1':
                d = np.minimum(raw+scale, 0.)
                capped = np.maximum(raw, -scale)+d/np.hypot(1., d/scale)
            else:
                capped = raw/np.hypot(1., raw/scale)
            assert gram.peak(capped.sum(axis=1)-terms[:, 2, 0]) < 1e-8
            total = terms.sum(axis=1)
            forces = total[:, 10:].reshape(nf, n, 3)
            vf = terms[:, 2, 10:].reshape(nf, n, 3)
            af = terms[:, 1, 10:].reshape(nf, n, 3)
            ah = fields[:, :, 2]*fields[:, :, 0]
            assert gram.peak(ah.sum(axis=1)-terms[:, 1, 0]) < 1e-8
            errors = dict(F_eVA=gram.peak(forces-gpu[:, :, 6:9]), E_eV=gram.peak(total[:, 0]-obs[:, 11]),
                          virial_eV=gram.peak(total[:, 1:10]-obs[:, 12:]))
            assert max(errors.values()) < 2e-8, errors
            # Fourth-order directional check at maximum force on the event frame.
            eps = 2.e-5
            shifted = x[-1]+(eps*np.array([-2, -1, 1, 2]))[:, None, None]*direction
            sample = gram.reference(ck, max(a,R), np.repeat(h[-1:], 4, axis=0), shifted,
                                    np.repeat(z[-1:], 4, axis=0))[:, :, 0]
            fd = -np.array([1., -8., 8., -1.]) @ sample/(12*eps)
            exact = terms[-1, :, 10:] @ direction.ravel()
            err = gram.peak((fd-exact)/np.maximum(1,abs(exact)))
            assert err < 1e-6, err
            out[name] = dict(cpu_vs_gpu64_max=errors, fd_scaled=err, fd_trigger=fd.tolist(), analytic_trigger=exact.tolist(),
                             q_raw_min=raw.min(axis=1).tolist(), q_min=capped.min(axis=1).tolist(),
                             q_total=terms[:, 2, 0].tolist(), site_energy_sum=total[:, 0].tolist(),
                             ah_min=ah.min(axis=1).tolist(), ah_total=terms[:, 1, 0].tolist(),
                             ah_projection=(af[idx,atom]*unit).sum(axis=1).tolist(),
                             term_projection=np.einsum('fij,fj->fi', terms[:, :, 10:].reshape(nf, len(gram.ALL), n, 3)[idx, :, atom], unit).tolist(),
                             q_projection=(vf[idx,atom]*unit).sum(axis=1).tolist(),
                             F_projection=(forces[idx,atom]*unit).sum(axis=1).tolist())
    out['sha256'] = {str(p): gram.digest(p) for p in files}
    return out


if __name__ == '__main__':
    print(json.dumps(run(Path(sys.argv[1]), *sys.argv[2:]), indent=2, allow_nan=False))
