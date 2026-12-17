"""Per-site frozen checkpoint diagnostics; thresholds use train_aug only, never trace labels."""
from pathlib import Path
import json
import sys
import struct
import numpy as np
import gram
import witness


P = [0, .0001, .001, .01, .5, .99, .999, .9999, 1]


def evaluate(model, radius, H, x, z, frame, close=None):
    pred, f = gram.reference(model, radius, H, x, z, 'witness')
    h, k, a = f[:, :, :3].transpose(2, 0, 1)
    q, ah = .5*k*h**2, a*h
    for u, col in [(ah, 1), (q, 2)]:
        assert gram.peak(u.sum(axis=1)-pred[:, col, 0]) < 1e-8
    values = dict(h=h, k=k, a=a, q=q, ah=ah, collective=q+ah)
    def site(i, j):
        return dict(frame_or_step=int(frame[i]), atom=int(j), species='OH'[z[i,j]],
                    **{label: float(v[i,j]) for label, v in values.items()})
    def summarize(mask):
        i, j = np.nonzero(mask)
        stats = {label: np.quantile(v[i,j], P).tolist() for label,v in values.items()}
        argmin = np.argmin(q[i,j])
        return dict(count=len(i), quantiles=stats, lowest_q_site=site(i[argmin], j[argmin]))
    if close is None:
        return dict(all=summarize(z>=0), frames=[site(i, j) for i,j in enumerate(q.argmin(axis=1))])
    return {group: {label: summarize(mask[:,None] & (z==s)) for s,label in enumerate('OH')}
            for group,mask in [('regular', ~close), ('close', close)]}


def run(model, train, trace):
    magic, ns, H, mode, a, R, taper, offset = struct.unpack_from('<4s3i4d', model.read_bytes())
    assert magic==b'RSP1' and ns==2 and mode==3
    h, x, z, _, _, kind = gram.load(train)
    assert z.shape==(540,648) and np.sum(kind=='close')==240
    result = dict(quantile_probabilities=P, close_relative_weight=.03,
                  sha256={str(p):gram.digest(p) for p in (model, train, trace, Path(__file__), Path(gram.__file__),
                          Path(witness.__file__), Path(__file__).with_name('reference.cpp'))})
    result['train'] = evaluate(model, max(R,a), h, x, z, np.arange(len(z)), kind=='close')
    steps, h, z, x, *_ = map(np.array, zip(*witness.load(trace)))
    result['trace'] = evaluate(model, max(R,a), h, x, z, steps)
    return result


if __name__ == '__main__':
    print(json.dumps(run(*map(Path,sys.argv[1:])), indent=2, allow_nan=False))
