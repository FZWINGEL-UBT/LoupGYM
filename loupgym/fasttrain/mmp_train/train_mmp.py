"""Pure C++/CUDA trainer CLI for the Matrix Moment Potential (MMP).
Supports M0 (pair only), M1 (full 1-head), M2 (rank-R factorized W=U@T), M3 (2-head).
Zero PyTorch dependencies.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from ase.io import read as ase_read

from mmp_driver import MMPCUDAEngine, build_graph_periodic, pack_batch, sha256_file


def load_extxyz(path: str | Path, species_z: List[int], rc: float,
                energy_key: Optional[str] = None,
                forces_key: Optional[str] = None,
                stress_key: Optional[str] = None,
                virial_key: Optional[str] = None) -> List[Dict]:
    atoms_list = ase_read(str(path), index=":")
    z_to_idx = {int(z): i for i, z in enumerate(species_z)}
    structs = []
    for idx, at in enumerate(atoms_list):
        nums = at.get_atomic_numbers()
        z = np.array([z_to_idx[int(n)] for n in nums], dtype=np.int32)
        r = np.asarray(at.get_positions(), dtype=np.float64)
        # ASE cell rows are lattice vectors; MatrixMomentKit uses columns!
        H = np.asarray(at.get_cell().array, dtype=np.float64).T
        pbc = tuple(bool(x) for x in at.get_pbc())
        ptr, src, dst, d_all = build_graph_periodic(r, H, rc, pbc=pbc)

        # Energy
        E = None
        for k in ([energy_key] if energy_key else []) + ["REF_energy", "energy", "mace_energy", "free_energy"]:
            if k and k in at.info:
                E = float(at.info[k])
                break
        if E is None:
            try:
                E = float(at.get_potential_energy())
            except Exception:
                E = None

        # Forces
        F = None
        for k in ([forces_key] if forces_key else []) + ["REF_forces", "forces", "mace_forces"]:
            if k and k in at.arrays:
                F = np.asarray(at.arrays[k], dtype=np.float64)
                break
        if F is None:
            try:
                F = np.asarray(at.get_forces(), dtype=np.float64)
            except Exception:
                F = None

        # Virial (convention: Xi = -dE/deps; ASE stress = (1/V) dE/deps = -Xi/V => Xi = -V * stress)
        vir = None
        for k in ([virial_key] if virial_key else []) + ["REF_virial", "virial"]:
            if k and k in at.info:
                v = np.asarray(at.info[k], dtype=np.float64)
                vir = v.reshape(3, 3) if v.size == 9 else None
                break
        if vir is None:
            for k in ([stress_key] if stress_key else []) + ["REF_stress", "stress"]:
                if k and k in at.info:
                    st = np.asarray(at.info[k], dtype=np.float64)
                    vol = abs(float(np.linalg.det(H)))
                    if st.size == 9:
                        vir = -vol * st.reshape(3, 3)
                    elif st.size == 6:
                        xx, yy, zz, yz, xz, xy = st.ravel()
                        vir = -vol * np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]], dtype=np.float64)
                    break

        structs.append(dict(
            idx=idx, z=z, r=r, H=H,
            edge_ptr=ptr, edge_src=src, edge_dst=dst, edge_d=d_all,
            E=E, F=F, vir=vir,
        ))
    return structs


def ridge_init_offsets(structs: List[Dict], S: int, reg: float = 1e-6) -> np.ndarray:
    """Fit per-species energy offsets e_base[S] via ridge regression on training energies."""
    rows, rhs = [], []
    for s in structs:
        if s["E"] is not None:
            counts = np.bincount(s["z"], minlength=S).astype(np.float64)
            rows.append(counts)
            rhs.append(s["E"])
    if not rows:
        return np.zeros(S, dtype=np.float64)
    A = np.vstack(rows)
    y = np.array(rhs, dtype=np.float64)
    ATA = A.T @ A + reg * np.eye(S)
    return np.linalg.solve(ATA, A.T @ y)


def compute_scales(structs: List[Dict], e_base: np.ndarray) -> Tuple[float, float, float]:
    e_res, f_all, v_all = [], [], []
    for s in structs:
        na = len(s["z"])
        if s["E"] is not None:
            e0 = float(np.sum(e_base[s["z"]]))
            e_res.append((s["E"] - e0) / na)
        if s["F"] is not None:
            f_all.append(s["F"].ravel())
        if s["vir"] is not None:
            v_all.append((s["vir"] / na).ravel())
    scale_E = float(np.sqrt(np.mean(np.square(e_res)))) if e_res else 1.0
    scale_F = float(np.sqrt(np.mean(np.square(np.concatenate(f_all))))) if f_all else 1.0
    scale_V = float(np.sqrt(np.mean(np.square(np.concatenate(v_all))))) if v_all else 1.0
    return max(scale_E, 1e-6), max(scale_F, 1e-6), max(scale_V, 1e-6)


def evaluate_dataset(eng: MMPCUDAEngine, structs: List[Dict], rc: float,
                     W: np.ndarray, c_lin: np.ndarray, e_base: np.ndarray,
                     batch_size: int = 8) -> Dict[str, float]:
    e_errs, f_errs, v_errs = [], [], []
    frame_f_rmses = []
    max_net_f = 0.0

    for start in range(0, len(structs), batch_size):
        sub = structs[start:start + batch_size]
        batch = pack_batch(sub)
        E_p, F_p, V_p = eng.forward(batch, rc, W, c_lin, e_base)
        off = 0
        for sid, s in enumerate(sub):
            na = len(s["z"])
            fp = F_p[off:off + na]
            off += na
            net_f = float(np.max(np.abs(fp.sum(axis=0))))
            if net_f > max_net_f:
                max_net_f = net_f
            if s["E"] is not None:
                e_errs.append((E_p[sid] - s["E"]) / na)
            if s["F"] is not None:
                df = (fp - s["F"]).ravel()
                f_errs.append(df)
                frame_f_rmses.append(float(np.sqrt(np.mean(df * df))))
            if s["vir"] is not None:
                v_errs.append(((V_p[sid] - s["vir"]) / na).ravel())

    out = {"max_net_force_meV_A": max_net_f * 1000.0}
    if f_errs:
        fa = np.abs(np.concatenate(f_errs)) * 1000.0
        out["force_rmse_meV_A"] = float(np.sqrt(np.mean(fa * fa)))
        out["force_mae_meV_A"] = float(np.mean(fa))
        out["force_p95_meV_A"] = float(np.percentile(fa, 95))
        out["force_p99_meV_A"] = float(np.percentile(fa, 99))
        out["force_worst_frame_rmse_meV_A"] = float(max(frame_f_rmses) * 1000.0)
    if e_errs:
        ea = np.abs(np.array(e_errs)) * 1000.0
        out["energy_rmse_meV_atom"] = float(np.sqrt(np.mean(ea * ea)))
    if v_errs:
        va = np.abs(np.concatenate(v_errs)) * 1000.0
        out["virial_rmse_meV_atom"] = float(np.sqrt(np.mean(va * va)))
    return out


class AdamW:
    def __init__(self, shapes: List[Tuple[int, ...]], weight_decay: float = 1e-4,
                 beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        self.m = [np.zeros(sh, dtype=np.float64) for sh in shapes]
        self.v = [np.zeros(sh, dtype=np.float64) for sh in shapes]
        self.wd = weight_decay
        self.b1 = beta1
        self.b2 = beta2
        self.eps = eps
        self.t = 0

    def step(self, params: List[np.ndarray], grads: List[np.ndarray], lr: float,
             wd_mask: List[bool], grad_clip: float = 1.0):
        self.t += 1
        gnorm = math.sqrt(sum(float(np.sum(g * g)) for g in grads))
        scale = min(1.0, grad_clip / (gnorm + 1e-12)) if grad_clip > 0 else 1.0
        bc1 = 1.0 - self.b1 ** self.t
        bc2 = 1.0 - self.b2 ** self.t
        for i, (p, g) in enumerate(zip(params, grads)):
            gs = g * scale
            if wd_mask[i] and self.wd > 0:
                p *= (1.0 - lr * self.wd)
            self.m[i] = self.b1 * self.m[i] + (1.0 - self.b1) * gs
            self.v[i] = self.b2 * self.v[i] + (1.0 - self.b2) * (gs * gs)
            mhat = self.m[i] / bc1
            vhat = self.v[i] / bc2
            p -= lr * mhat / (np.sqrt(vhat) + self.eps)
        return gnorm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--test", default=None)
    ap.add_argument("--species", required=True, help="Comma-separated atomic numbers, e.g. 8,22,38")
    ap.add_argument("--rc", type=float, default=6.0)
    ap.add_argument("--J", type=int, default=16)
    ap.add_argument("--mode", choices=["M0", "M1", "M2", "M3"], default="M1")
    ap.add_argument("--rank", type=int, default=8, help="Rank for M2")
    ap.add_argument("--init-from", default=None, help="M1 checkpoint .npz for M2 SVD init")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-min", type=float, default=1e-5)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--wE", type=float, default=1.0)
    ap.add_argument("--wF", type=float, default=10.0)
    ap.add_argument("--wV", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--seed", type=int, default=613)
    ap.add_argument("--lib", default=str(Path(__file__).parent / "libmmp_train.so"))
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    species_z = [int(x) for x in args.species.split(",")]
    S = len(species_z)
    J = args.J
    K = S * J
    n_heads = 0 if args.mode == "M0" else (2 if args.mode == "M3" else 1)

    t0 = time.time()
    print(f"Loading datasets (rc={args.rc}, species={species_z}, mode={args.mode})...", flush=True)
    train_s = load_extxyz(args.train, species_z, args.rc)
    val_s = load_extxyz(args.val, species_z, args.rc)
    test_s = load_extxyz(args.test, species_z, args.rc) if args.test else None
    print(f"Loaded train={len(train_s)}, val={len(val_s)}, test={len(test_s) if test_s else 0} in {time.time()-t0:.1f}s", flush=True)

    all_s = train_s + val_s + (test_s or [])
    max_na = max(len(s["z"]) for s in all_s) * max(args.batch_size, 8)
    max_ne = max(len(s["edge_src"]) for s in all_s) * max(args.batch_size, 8)
    max_ns = max(args.batch_size, 8)

    eng = MMPCUDAEngine(args.lib, max_atoms=max_na, max_edges=max_ne, max_structs=max_ns,
                        S=S, J=J, n_heads=n_heads)

    rng = np.random.default_rng(args.seed)
    e_base = ridge_init_offsets(train_s, S)
    scale_E, scale_F, scale_V = compute_scales(train_s, e_base)
    print(f"Ridge e_base={e_base.tolist()} | scales E={scale_E:.4f} F={scale_F:.4f} V={scale_V:.4f}", flush=True)

    c_lin = np.zeros((S, K), dtype=np.float64)
    if args.mode == "M0":
        W = np.zeros((1, S, 48, K), dtype=np.float64)
        params = [c_lin, e_base]
        wd_mask = [True, False]
    elif args.mode in ("M1", "M3"):
        W = 0.05 * rng.standard_normal((n_heads, S, 48, K))
        params = [W, c_lin, e_base]
        wd_mask = [True, True, False]
    elif args.mode == "M2":
        R = args.rank
        U = np.zeros((S, 48, R), dtype=np.float64)
        T = np.zeros((S, R, K), dtype=np.float64)
        if args.init_from:
            ckpt = np.load(args.init_from)
            W0 = ckpt["W"][0]
            c_lin = ckpt["c_lin"].copy()
            e_base = ckpt["e_base"].copy()
            for z in range(S):
                u_z, sv, vt_z = np.linalg.svd(W0[z], full_matrices=False)
                sq = np.sqrt(sv[:R])
                U[z] = u_z[:, :R] * sq[None, :]
                T[z] = sq[:, None] * vt_z[:R, :]
            print(f"Initialized M2 rank={R} from SVD of {args.init_from}", flush=True)
        else:
            U = 0.08 * rng.standard_normal((S, 48, R))
            T = 0.08 * rng.standard_normal((S, R, K))
        W = np.zeros((1, S, 48, K), dtype=np.float64)
        params = [U, T, c_lin, e_base]
        wd_mask = [True, True, True, False]

    opt = AdamW([p.shape for p in params], weight_decay=args.wd)
    best_val_f = float("inf")
    best_path = out_dir / "best.npz"
    history = []

    n_train = len(train_s)
    t_train = time.time()
    for step in range(1, args.steps + 1):
        # Cosine LR schedule
        prog = (step - 1) / max(args.steps - 1, 1)
        lr = args.lr_min + 0.5 * (args.lr - args.lr_min) * (1.0 + math.cos(math.pi * prog))

        idxs = rng.integers(0, n_train, size=args.batch_size)
        sub = [train_s[int(i)] for i in idxs]
        batch = pack_batch(sub)

        if args.mode == "M2":
            for z in range(S):
                W[0, z] = U[z] @ T[z]

        E_p, F_p, V_p = eng.forward(batch, args.rc, W, c_lin, e_base)

        B = len(sub)
        u_seed = np.zeros(B, dtype=np.float64)
        a_seed = np.zeros((batch["n_atoms"], 3), dtype=np.float64)
        L_seed = np.zeros((B, 3, 3), dtype=np.float64)

        off = 0
        for sid, s in enumerate(sub):
            na = len(s["z"])
            if s["E"] is not None:
                u_seed[sid] = (2.0 * args.wE / B) * (E_p[sid] - s["E"]) / ((na * scale_E) ** 2)
            if s["F"] is not None:
                a_seed[off:off + na] = (2.0 * args.wF / (B * 3.0 * na)) * (F_p[off:off + na] - s["F"]) / (scale_F ** 2)
            if s["vir"] is not None:
                L_seed[sid] = (2.0 * args.wV / (B * 9.0)) * (V_p[sid] - s["vir"]) / ((na * scale_V) ** 2)
            off += na

        dW, dc, de = eng.backward(batch, args.rc, u_seed, a_seed, L_seed)

        if args.mode == "M0":
            grads = [dc, de]
        elif args.mode in ("M1", "M3"):
            grads = [dW, dc, de]
        elif args.mode == "M2":
            dU = np.zeros_like(U)
            dT = np.zeros_like(T)
            for z in range(S):
                dU[z] = dW[0, z] @ T[z].T
                dT[z] = U[z].T @ dW[0, z]
            grads = [dU, dT, dc, de]

        opt.step(params, grads, lr=lr, wd_mask=wd_mask, grad_clip=args.grad_clip)

        if step % args.eval_every == 0 or step == args.steps:
            if args.mode == "M2":
                for z in range(S):
                    W[0, z] = U[z] @ T[z]
            val_m = evaluate_dataset(eng, val_s, args.rc, W, c_lin, e_base)
            elapsed = time.time() - t_train
            vf = val_m.get("force_rmse_meV_A", float("inf"))
            ve = val_m.get("energy_rmse_meV_atom", float("nan"))
            vv = val_m.get("virial_rmse_meV_atom", float("nan"))
            print(f"step={step:5d}/{args.steps} lr={lr:.2e} val_F={vf:.2f} meV/A val_E={ve:.2f} val_V={vv:.2f} ({elapsed:.1f}s)", flush=True)
            history.append({"step": step, "lr": lr, "val": val_m, "elapsed_s": elapsed})
            if vf < best_val_f:
                best_val_f = vf
                save_dict = dict(W=W, c_lin=c_lin, e_base=e_base, species=np.array(species_z),
                                 rc=np.array(args.rc), J=np.array(J), mode=np.array(args.mode))
                if args.mode == "M2":
                    save_dict["U"] = U
                    save_dict["T"] = T
                np.savez(best_path, **save_dict)

    # Final evaluation on best checkpoint
    ckpt = np.load(best_path)
    W_best, c_best, e_best = ckpt["W"], ckpt["c_lin"], ckpt["e_base"]
    final = {
        "args": vars(args),
        "best_ckpt": str(best_path),
        "best_ckpt_sha256": sha256_file(best_path),
        "val_best": evaluate_dataset(eng, val_s, args.rc, W_best, c_best, e_best),
        "train_best": evaluate_dataset(eng, train_s, args.rc, W_best, c_best, e_best),
    }
    if test_s:
        final["test_best"] = evaluate_dataset(eng, test_s, args.rc, W_best, c_best, e_best)
    (out_dir / "summary.json").write_text(json.dumps(final, indent=2))
    print("DONE:", json.dumps(final["val_best"], indent=2), flush=True)
    eng.close()


if __name__ == "__main__":
    main()
