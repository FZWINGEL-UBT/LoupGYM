"""Per-coordinate reference using the supplied kit unmodified, fresh16 only."""
from multiprocessing import Pool
import sys
import numpy as np

sys.path.insert(0, '../loupi_kit17/kit')
import fresh


def reference(row):
    z, r, L, _, _, _, _ = row
    w = fresh.params()
    theta = np.deg2rad(82.67)
    hold = fresh.One(z, r, L, 'odd', theta)
    hold.component = 'both'
    ablate = [None, fresh.Outer(z, r, L, 'odd'), fresh.Outer(z, r, L, 'odd', 'scalar'),
              fresh.Outer(z, r, L, 'odd', 'vector'), fresh.Cut(z, r, L, 'odd', theta),
              hold, fresh.Outer(z, r, L, 'even')]
    result = []
    for projection in ablate:
        energy, force, vir = fresh.eval_model(z, r, L, w, proj=projection)
        result.append(np.r_[energy+w['e0'][z].sum(), vir.flatten()/L**3, force.flatten()])
    return result


if __name__ == '__main__':
    with Pool(8) as pool:
        oracle = pool.map(reference, fresh.dataset())
    np.save('oracle.npy', np.array(oracle).transpose(1, 0, 2))
