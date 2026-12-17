"""Verify Loup-CM2 CUDA trainer: conservative F=-dE/dr, virial, and Dual-number param gradients."""
import sys
from pathlib import Path
import numpy as np

KIT_DIR = Path("/mnt/c/Users/fzwin/.gemini/antigravity/brain/220a9868-1ea4-4fd3-9b76-3bf88179e079/scratch/FP16MomentKit")
sys.path.insert(0, str(KIT_DIR))
import model as kit_model
from cm2_driver import LoupCM2GPU, make_knots, get_lib


def build_csr(edges, n_atoms):
    order = np.argsort(edges[:, 0], kind="stable")
    edges = edges[order]
    counts = np.bincount(edges[:, 0], minlength=n_atoms)
    row_ptr = np.zeros(n_atoms + 1, dtype=np.int32)
    row_ptr[1:] = np.cumsum(counts)
    return edges, row_ptr


def test_config(S, K2, C0, C1, H_dim, rc1, rc2, warp_r0):
    rng = np.random.default_rng(100 + S * 7 + K2 * 3 + int(warp_r0 * 10))
    r, cell, z = kit_model.sto(seed=55, noise=0.07)
    if S == 2:
        z = (z % 2).astype(np.int32)
    edges = kit_model.graph(r, cell, R=rc1 + 0.1)
    edges, row_ptr = build_csr(edges, len(z))
    i, j, n = edges[:, 0], edges[:, 1], edges[:, 2:]
    knots1, scale1, knots2, scale2 = make_knots(S, K2, rc1, rc2, warp_r0)

    n_params = get_lib().cm2_total_params(S, K2, C0, C1, H_dim)
    theta = rng.normal(scale=0.05, size=n_params)

    def make_gpu(r_, cell_):
        dx_ = r_[j] - r_[i] + n @ cell_.T
        return LoupCM2GPU(row_ptr, i, j, dx_, z, np.zeros(len(z), dtype=np.int32),
                          1, S, K2, C0, C1, H_dim, knots1, scale1, knots2, scale2,
                          rc1, rc2, warp_r0)

    gpu = make_gpu(r, cell)
    E0, F0, V0 = gpu.forward(theta)

    # 1. Conservative Force FD check
    dr = rng.normal(size=r.shape)
    dr /= np.linalg.norm(dr)
    eps = 1e-6
    Ep = make_gpu(r + eps * dr, cell).forward(theta)[0][0]
    Em = make_gpu(r - eps * dr, cell).forward(theta)[0][0]
    fd_F = -(Ep - Em) / (2 * eps)
    an_F = float(np.sum(F0 * dr))
    err_F = abs(fd_F - an_F) / max(1.0, abs(fd_F))

    # 2. Conservative Virial FD check: r -> (I + eps*A) r, cell -> (I + eps*A) cell
    A = rng.normal(size=(3, 3))
    A /= np.linalg.norm(A)
    Ep_v = make_gpu(r @ (np.eye(3) + eps * A).T, (np.eye(3) + eps * A) @ cell).forward(theta)[0][0]
    Em_v = make_gpu(r @ (np.eye(3) - eps * A).T, (np.eye(3) - eps * A) @ cell).forward(theta)[0][0]
    fd_V = -(Ep_v - Em_v) / (2 * eps)
    an_V = float(np.sum(V0[0] * A))
    err_V = abs(fd_V - an_V) / max(1.0, abs(fd_V))

    # 3. Parameter Gradient FD check (combined E + F + V loss!)
    ref_E = rng.normal(size=(1,))
    ref_F = rng.normal(size=(len(z), 3))
    ref_V = rng.normal(size=(1, 3, 3))
    wE, wF, wV = 0.7, 1.3, 0.4

    def loss_and_grad(th):
        pE, pF, pV = gpu.forward(th)
        dE, dF, dV = pE - ref_E, pF - ref_F, pV - ref_V
        loss = 0.5 * (wE * np.sum(dE**2) + wF * np.sum(dF**2) + wV * np.sum(dV**2))
        g = gpu.backward(wE * dE, wF * dF, wV * dV)
        return loss, g

    _, g0 = loss_and_grad(theta)
    dth = rng.normal(size=theta.shape)
    dth /= np.linalg.norm(dth)
    lp = loss_and_grad(theta + eps * dth)[0]
    lm = loss_and_grad(theta - eps * dth)[0]
    fd_g = (lp - lm) / (2 * eps)
    an_g = float(np.dot(g0, dth))
    err_g = abs(fd_g - an_g) / max(1.0, abs(fd_g))

    print(f"[S={S} K2={K2} C0={C0} C1={C1} H={H_dim} warp={warp_r0}] "
          f"params={n_params} | err_F={err_F:.3e} | err_V={err_V:.3e} | err_grad={err_g:.3e}")
    assert err_F < 1e-7, f"Force FD fail: {err_F}"
    assert err_V < 1e-7, f"Virial FD fail: {err_V}"
    assert err_g < 1e-7, f"Grad FD fail: {err_g}"


if __name__ == "__main__":
    test_config(S=3, K2=2, C0=6, C1=2, H_dim=32, rc1=3.8, rc2=3.4, warp_r0=0.0)
    test_config(S=2, K2=2, C0=6, C1=2, H_dim=32, rc1=4.0, rc2=3.5, warp_r0=1.0)
    test_config(S=3, K2=4, C0=8, C1=4, H_dim=48, rc1=4.2, rc2=3.8, warp_r0=1.0)
    print("ALL LOUP-CM2 CUDA VERIFICATION TESTS PASSED!")
