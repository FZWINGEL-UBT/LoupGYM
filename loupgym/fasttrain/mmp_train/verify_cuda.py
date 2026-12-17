"""Verify pure C++/CUDA MMP trainer kernels against MatrixMomentKit/model.py
and 5-point finite differences on synthetic cells (M0, M1, M3, batched).
"""
import json
import sys
from pathlib import Path
import numpy as np

KIT_DIR = Path("/mnt/c/Users/fzwin/.gemini/antigravity/brain/220a9868-1ea4-4fd3-9b76-3bf88179e079/scratch/MatrixMomentKit")
sys.path.insert(0, str(KIT_DIR))
import model as ref_model

from mmp_driver import MMPCUDAEngine, build_graph_periodic, pack_batch


def diff5(f, h=1e-4):
    return (f(-2 * h) - 8 * f(-h) + 8 * f(h) - f(2 * h)) / (12 * h)


def main():
    lib_path = Path(__file__).parent / "libmmp_train.so"
    rng = np.random.default_rng(413)
    H = np.array([[5.7, 1.1, -0.4], [0.0, 6.2, 0.3], [0.0, 0.0, 5.9]])
    r = rng.uniform(0.03, 0.97, (13, 3)) @ H.T
    z = np.arange(len(r), dtype=np.int32) % 3
    rc = 4.1
    S, J = 3, 16

    W_ref, c_ref, e_ref = ref_model.initialize(species=S, J=J, seed=613)
    graph_ref = ref_model.candidates(r, H, rc + 0.3)

    u_val = float(rng.normal())
    a_val = rng.normal(size=r.shape)
    L_val = rng.normal(size=(3, 3))

    E_ref, F_ref, V_ref, (dW_ref, dc_ref, de_ref) = ref_model.evaluate(
        (W_ref, c_ref, e_ref), r, H, z, rc, graph=graph_ref, seeds=(u_val, a_val, L_val)
    )

    ptr, src, dst, d_all = build_graph_periodic(r, H, rc + 0.3)
    struct = dict(z=z, edge_ptr=ptr, edge_src=src, edge_dst=dst, edge_d=d_all)
    batch = pack_batch([struct])

    eng = MMPCUDAEngine(lib_path, max_atoms=64, max_edges=4096, max_structs=8, S=S, J=J, n_heads=1)
    E_cu, F_cu, V_cu = eng.forward(batch, rc, W_ref[None, ...], c_ref, e_ref)
    dW_cu, dc_cu, de_cu = eng.backward(
        batch, rc,
        np.array([u_val], dtype=np.float64),
        a_val,
        L_val[None, ...],
    )

    results = {
        "m1_energy_err": float(abs(E_cu[0] - E_ref)),
        "m1_force_err": float(np.max(np.abs(F_cu - F_ref))),
        "m1_virial_err": float(np.max(np.abs(V_cu[0] - V_ref))),
        "m1_dW_err": float(np.max(np.abs(dW_cu[0] - dW_ref))),
        "m1_dc_err": float(np.max(np.abs(dc_cu - dc_ref))),
        "m1_de_err": float(np.max(np.abs(de_cu - de_ref))),
    }
    for k, v in results.items():
        assert v < 1e-12, f"Parity failure {k}: {v}"
    eng.close()

    # Check M3 (2 heads) + batch of 2 structures against 5-point finite differences
    eng2 = MMPCUDAEngine(lib_path, max_atoms=64, max_edges=4096, max_structs=8, S=S, J=J, n_heads=2)
    W2 = np.stack([W_ref, 0.07 * rng.standard_normal(W_ref.shape)], axis=0)
    H2 = np.array([[5.1, 0.2, 0.0], [0.0, 5.4, -0.3], [0.0, 0.0, 5.6]])
    r2 = rng.uniform(0.05, 0.95, (9, 3)) @ H2.T
    z2 = np.arange(len(r2), dtype=np.int32) % 3
    ptr2, src2, dst2, d_all2 = build_graph_periodic(r2, H2, rc + 0.3)
    batch2 = pack_batch([struct, dict(z=z2, edge_ptr=ptr2, edge_src=src2, edge_dst=dst2, edge_d=d_all2)])

    u2 = rng.normal(size=2)
    a2 = rng.normal(size=(batch2["n_atoms"], 3))
    L2 = rng.normal(size=(2, 3, 3))
    E2, F2, V2 = eng2.forward(batch2, rc, W2, c_ref, e_ref)
    dW2, dc2, de2 = eng2.backward(batch2, rc, u2, a2, L2)

    fd_errs = []
    for _ in range(4):
        dir_W = rng.normal(size=W2.shape) / np.sqrt(W2.size)
        dir_c = rng.normal(size=c_ref.shape) / np.sqrt(c_ref.size)
        dir_e = rng.normal(size=e_ref.shape) / np.sqrt(e_ref.size)

        def f_theta(t):
            e_t, f_t, v_t = eng2.forward(batch2, rc, W2 + t * dir_W, c_ref + t * dir_c, e_ref + t * dir_e)
            return float((u2 * e_t).sum() + (a2 * f_t).sum() + (L2 * v_t).sum())

        analytic = float((dW2 * dir_W).sum() + (dc2 * dir_c).sum() + (de2 * dir_e).sum())
        fd_errs.append(abs(diff5(f_theta, 1e-4) - analytic))

    results["m3_batched_fd_grad_err"] = float(max(fd_errs))
    assert results["m3_batched_fd_grad_err"] < 1e-7, f"M3 FD grad error: {results['m3_batched_fd_grad_err']}"
    eng2.close()

    # Check M0 (n_heads = 0)
    eng0 = MMPCUDAEngine(lib_path, max_atoms=64, max_edges=4096, max_structs=8, S=S, J=J, n_heads=0)
    E0, F0, V0 = eng0.forward(batch, rc, np.zeros((1, S, 48, S * J)), c_ref, e_ref)
    _, dc0, de0 = eng0.backward(batch, rc, np.array([u_val]), a_val, L_val[None, ...])
    E0_ref, F0_ref, V0_ref, (_, dc0_ref, de0_ref) = ref_model.evaluate(
        (np.zeros_like(W_ref), c_ref, e_ref), r, H, z, rc, graph=graph_ref, seeds=(u_val, a_val, L_val)
    )
    results["m0_energy_err"] = float(abs(E0[0] - E0_ref))
    results["m0_force_err"] = float(np.max(np.abs(F0 - F0_ref)))
    results["m0_dc_err"] = float(np.max(np.abs(dc0 - dc0_ref)))
    assert results["m0_energy_err"] < 1e-12 and results["m0_force_err"] < 1e-12 and results["m0_dc_err"] < 1e-12
    eng0.close()

    print(json.dumps(results, indent=2))
    print("ALL CUDA TRAINER PARITY & FD CHECKS PASSED")


if __name__ == "__main__":
    main()
