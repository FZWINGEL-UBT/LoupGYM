"""Native C++/CUDA trainer for Loup-CM2 (Asymmetric 2-Hop Cartesian-Moment GNN).

Zero PyTorch. Supports AdamW + cosine decay and/or full-batch L-BFGS-B on GPU.
Trains on frozen SrTiO3 (366/30/60) and water (540/30/60) splits from stage0_1_manifest.json.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from ase.io import read as ase_read
from ase.neighborlist import neighbor_list
from scipy.optimize import minimize

from cm2_driver import LoupCM2GPU, make_knots, get_lib
from soap_opt import BlockedSOAP, cm2_block_slices


DATASETS = {
    "sto": {
        "species": ["O", "Sr", "Ti"],
        "train": "/mnt/homes/zwingel/loupt_screen/data/sto/train.xyz",
        "valid": "/mnt/homes/zwingel/loupt_screen/data/sto/valid.xyz",
        "test": "/mnt/homes/zwingel/loupt_screen/data/sto/teacher-test.xyz",
    },
    "water": {
        "species": ["H", "O"],
        "train": "/mnt/homes/zwingel/loupt_screen/data/water/train_aug.xyz",
        "valid": "/mnt/homes/zwingel/loupt_screen/data/water/valid.xyz",
        "test": "/mnt/homes/zwingel/loupt_screen/data/water/teacher-test.xyz",
        "close_test": "/mnt/homes/zwingel/loupt_screen/data/water/close_test.xyz",
    },
}


def load_split(xyz_path, species_list, rc1):
    frames = ase_read(str(xyz_path), index=":")
    sp_map = {s: idx for idx, s in enumerate(species_list)}

    all_src, all_dst, all_dx, all_sp, all_frame = [], [], [], [], []
    ref_E, ref_F, ref_V, vols, n_atoms_per_frame = [], [], [], [], []

    atom_offset = 0
    for f_idx, atoms in enumerate(frames):
        n = len(atoms)
        n_atoms_per_frame.append(n)
        sp = np.array([sp_map[s] for s in atoms.get_chemical_symbols()], dtype=np.int32)
        all_sp.append(sp)
        all_frame.append(np.full(n, f_idx, dtype=np.int32))

        ref_E.append(float(atoms.info["REF_energy"]))
        ref_F.append(np.asarray(atoms.arrays["REF_forces"], dtype=np.float64))
        vol = float(atoms.get_volume())
        vols.append(vol)

        if "REF_stress" in atoms.info:
            st = np.asarray(atoms.info["REF_stress"], dtype=np.float64).ravel()
            if st.size == 6:
                S_mat = np.array([
                    [st[0], st[5], st[4]],
                    [st[5], st[1], st[3]],
                    [st[4], st[3], st[2]],
                ], dtype=np.float64)
            else:
                S_mat = st.reshape(3, 3)
            ref_V.append(-vol * S_mat)
        else:
            ref_V.append(np.zeros((3, 3), dtype=np.float64))

        i_idx, j_idx, D_vec = neighbor_list("ijD", atoms, rc1)
        all_src.append(i_idx.astype(np.int32) + atom_offset)
        all_dst.append(j_idx.astype(np.int32) + atom_offset)
        all_dx.append(D_vec.astype(np.float64))
        atom_offset += n

    atom_species = np.concatenate(all_sp)
    atom_frame = np.concatenate(all_frame)
    edge_src = np.concatenate(all_src)
    edge_dst = np.concatenate(all_dst)
    edge_dx = np.concatenate(all_dx, axis=0)

    order = np.argsort(edge_src, kind="stable")
    edge_src = edge_src[order]
    edge_dst = edge_dst[order]
    edge_dx = edge_dx[order]

    n_atoms = len(atom_species)
    counts = np.bincount(edge_src, minlength=n_atoms)
    row_ptr = np.zeros(n_atoms + 1, dtype=np.int32)
    row_ptr[1:] = np.cumsum(counts)

    return {
        "n_frames": len(frames),
        "n_atoms": n_atoms,
        "n_edges": len(edge_src),
        "n_atoms_per_frame": np.array(n_atoms_per_frame, dtype=np.float64),
        "vols": np.array(vols, dtype=np.float64),
        "row_ptr": row_ptr,
        "edge_src": edge_src,
        "edge_dst": edge_dst,
        "edge_dx": edge_dx,
        "atom_species": atom_species,
        "atom_frame": atom_frame,
        "ref_E": np.array(ref_E, dtype=np.float64),
        "ref_F": np.concatenate(ref_F, axis=0),
        "ref_V": np.array(ref_V, dtype=np.float64),
    }


def fit_e0(split, n_species):
    n_frames = split["n_frames"]
    A = np.zeros((n_frames, n_species), dtype=np.float64)
    for f in range(n_frames):
        mask = split["atom_frame"] == f
        A[f] = np.bincount(split["atom_species"][mask], minlength=n_species)
    E0, *_ = np.linalg.lstsq(A, split["ref_E"], rcond=None)
    return E0


def eval_metrics(gpu, split, theta):
    pE, pF, pV = gpu.forward(theta)
    dE_pa = (pE - split["ref_E"]) / split["n_atoms_per_frame"]
    dF = pF - split["ref_F"]
    pS = -pV / split["vols"][:, None, None]
    rS = -split["ref_V"] / split["vols"][:, None, None]
    dS = pS - rS
    dF_abs = np.abs(dF) * 1000.0
    return {
        "E_rmse_meV_atom": float(np.sqrt(np.mean(dE_pa**2)) * 1000.0),
        "F_rmse_meV_A": float(np.sqrt(np.mean(dF**2)) * 1000.0),
        "S_rmse_meV_A3": float(np.sqrt(np.mean(dS**2)) * 1000.0),
        "F_p95_meV_A": float(np.percentile(dF_abs, 95)),
        "F_p99_meV_A": float(np.percentile(dF_abs, 99)),
        "F_max_meV_A": float(np.max(dF_abs)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", choices=["sto", "water"], required=True)
    ap.add_argument("--rc1", type=float, default=3.8)
    ap.add_argument("--rc2", type=float, default=3.4)
    ap.add_argument("--warp-r0", type=float, default=0.0)
    ap.add_argument("--K2", type=int, default=2)
    ap.add_argument("--C0", type=int, default=6)
    ap.add_argument("--C1", type=int, default=2)
    ap.add_argument("--H", type=int, default=32)
    ap.add_argument("--adam-steps", type=int, default=300)
    ap.add_argument("--soap-steps", type=int, default=0)
    ap.add_argument("--lbfgs-iters", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument("--w-e", type=float, default=1.0)
    ap.add_argument("--w-f", type=float, default=10.0)
    ap.add_argument("--w-v", type=float, default=1.0)
    ap.add_argument("--reg", type=float, default=1e-7)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", type=str, default="")
    ap.add_argument("--out-dir", type=str, default="/mnt/homes/zwingel/loup_cm2_runs")
    args = ap.parse_args()

    t0 = time.time()
    cfg = DATASETS[args.system]
    species = cfg["species"]
    S = len(species)
    knots1, scale1, knots2, scale2 = make_knots(S, args.K2, args.rc1, args.rc2, args.warp_r0)

    print(f"Loading {args.system} (rc1={args.rc1}, rc2={args.rc2}, warp_r0={args.warp_r0}, "
          f"K2={args.K2}, C0={args.C0}, C1={args.C1}, H={args.H})...", flush=True)
    splits, gpus = {}, {}
    for name in ["train", "valid", "test"] + (["close_test"] if "close_test" in cfg else []):
        splits[name] = load_split(cfg[name], species, args.rc1)
        sp = splits[name]
        gpus[name] = LoupCM2GPU(
            sp["row_ptr"], sp["edge_src"], sp["edge_dst"], sp["edge_dx"],
            sp["atom_species"], sp["atom_frame"],
            sp["n_frames"], S, args.K2, args.C0, args.C1, args.H,
            knots1, scale1, knots2, scale2, args.rc1, args.rc2, args.warp_r0
        )
        print(f"  {name:10s}: {sp['n_frames']} frames, {sp['n_atoms']} atoms, "
              f"{sp['n_edges']/sp['n_atoms']:.2f} edges/at", flush=True)

    n_params = gpus["train"].total_params
    rng = np.random.default_rng(args.seed)
    theta = rng.normal(scale=0.05, size=n_params)
    E0_init = fit_e0(splits["train"], S)
    theta[-S:] = E0_init
    print(f"Total parameters: {n_params}", flush=True)

    tr = splits["train"]
    gpu_tr = gpus["train"]
    n_f_tr, n_a_tr = tr["n_frames"], tr["n_atoms"]
    inv_na = 1.0 / tr["n_atoms_per_frame"]
    inv_vol = 1.0 / tr["vols"]

    def loss_and_grad(th):
        pE, pF, pV = gpu_tr.forward(th)
        dE_pa = (pE - tr["ref_E"]) * inv_na
        dF = pF - tr["ref_F"]
        dS = (pV - tr["ref_V"]) * inv_vol[:, None, None]

        loss = (0.5 * args.w_e * float(np.mean(dE_pa**2))
                + 0.5 * args.w_f * float(np.mean(dF**2))
                + 0.5 * args.w_v * float(np.mean(dS**2))
                + 0.5 * args.reg * float(np.dot(th[:-S], th[:-S])))

        adj_E = (args.w_e / n_f_tr) * dE_pa * inv_na
        adj_F = (args.w_f / (3.0 * n_a_tr)) * dF
        adj_V = (args.w_v / (9.0 * n_f_tr)) * dS * inv_vol[:, None, None]

        g = gpu_tr.backward(adj_E, adj_F, adj_V)
        g[:-S] += args.reg * th[:-S]
        return loss, g, float(np.sqrt(np.mean(dF**2)) * 1000.0)

    best_val = [1e9, theta.copy()]

    # Phase 1: AdamW warmup with cosine schedule + grad clip 1.0
    if args.adam_steps > 0:
        m_adam = np.zeros_like(theta)
        v_adam = np.zeros_like(theta)
        b1, b2, eps = 0.9, 0.999, 1e-8
        for step in range(1, args.adam_steps + 1):
            loss, g, tr_f = loss_and_grad(theta)
            gnorm = float(np.linalg.norm(g))
            if gnorm > 1.0:
                g = g * (1.0 / gnorm)
            lr_t = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * step / args.adam_steps)))
            m_adam = b1 * m_adam + (1.0 - b1) * g
            v_adam = b2 * v_adam + (1.0 - b2) * (g * g)
            m_hat = m_adam / (1.0 - b1**step)
            v_hat = v_adam / (1.0 - b2**step)
            theta -= lr_t * m_hat / (np.sqrt(v_hat) + eps)

            if step % 50 == 0 or step == args.adam_steps:
                vm = eval_metrics(gpus["valid"], splits["valid"], theta)
                if vm["F_rmse_meV_A"] < best_val[0]:
                    best_val[0] = vm["F_rmse_meV_A"]
                    best_val[1] = theta.copy()
                print(f"  [Adam {step:4d}] loss={loss:.5e} | tr_F={tr_f:.2f} | "
                      f"val_F={vm['F_rmse_meV_A']:.2f} meV/A, val_E={vm['E_rmse_meV_atom']:.2f} "
                      f"({time.time()-t0:.1f}s)", flush=True)

    # Phase 1b: Blocked SOAP (coupled betas=0.995, wd=0.0)
    if args.soap_steps > 0:
        blocks = cm2_block_slices(S, args.K2, args.C0, args.C1, args.H)
        opt_soap = BlockedSOAP(blocks, lr=args.lr, beta1=0.95, beta2=0.995, shampoo_beta=0.995, precond_freq=10)
        for step in range(1, args.soap_steps + 1):
            loss, g, tr_f = loss_and_grad(theta)
            gnorm = float(np.linalg.norm(g))
            if gnorm > 1.0:
                g = g * (1.0 / gnorm)
            lr_t = args.lr * (0.02 + 0.98 * 0.5 * (1.0 + np.cos(np.pi * step / args.soap_steps)))
            opt_soap.step(theta, g, lr=lr_t)
            if step % 50 == 0 or step == args.soap_steps:
                vm = eval_metrics(gpus["valid"], splits["valid"], theta)
                if vm["F_rmse_meV_A"] < best_val[0]:
                    best_val[0] = vm["F_rmse_meV_A"]
                    best_val[1] = theta.copy()
                print(f"  [SOAP {step:4d}] loss={loss:.5e} | tr_F={tr_f:.2f} | "
                      f"val_F={vm['F_rmse_meV_A']:.2f} meV/A, val_E={vm['E_rmse_meV_atom']:.2f} "
                      f"({time.time()-t0:.1f}s)", flush=True)

    # Phase 2: Full-batch L-BFGS-B polish
    if args.lbfgs_iters > 0:
        it_c = [0]
        def lbfgs_cb(th):
            loss, g, tr_f = loss_and_grad(th)
            it_c[0] += 1
            if it_c[0] % 100 == 0:
                vm = eval_metrics(gpus["valid"], splits["valid"], th)
                if vm["F_rmse_meV_A"] < best_val[0]:
                    best_val[0] = vm["F_rmse_meV_A"]
                    best_val[1] = th.copy()
                print(f"  [LBFGS {it_c[0]:4d}] loss={loss:.5e} | tr_F={tr_f:.2f} | "
                      f"val_F={vm['F_rmse_meV_A']:.2f} meV/A, val_E={vm['E_rmse_meV_atom']:.2f} "
                      f"({time.time()-t0:.1f}s)", flush=True)
            return loss, g

        res = minimize(
            lbfgs_cb, theta, jac=True, method="L-BFGS-B",
            options={"maxiter": args.lbfgs_iters, "maxcor": 30, "ftol": 1e-15, "gtol": 1e-9}
        )
        vm_fin = eval_metrics(gpus["valid"], splits["valid"], res.x)
        if vm_fin["F_rmse_meV_A"] < best_val[0]:
            best_val[0] = vm_fin["F_rmse_meV_A"]
            best_val[1] = res.x.copy()

    theta_best = best_val[1]
    metrics = {name: eval_metrics(gpus[name], splits[name], theta_best) for name in splits}

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.tag or f"cm2_{args.system}_rc{args.rc1:.1f}_{args.rc2:.1f}_K2{args.K2}_C{args.C0}x{args.C1}_H{args.H}_w{args.warp_r0:.1f}"
    ckpt_path = out_dir / f"{tag}.npz"
    np.savez(
        ckpt_path,
        theta=theta_best,
        knots1=knots1, scale1=scale1, knots2=knots2, scale2=scale2,
        rc1=np.float64(args.rc1), rc2=np.float64(args.rc2), warp_r0=np.float64(args.warp_r0),
        S=np.int32(S), K2=np.int32(args.K2), C0=np.int32(args.C0), C1=np.int32(args.C1), H=np.int32(args.H),
        species=np.array(species),
    )
    sha256 = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()

    summary = {
        "tag": tag,
        "system": args.system,
        "rc1": args.rc1, "rc2": args.rc2, "warp_r0": args.warp_r0,
        "K2": args.K2, "C0": args.C0, "C1": args.C1, "H": args.H,
        "n_params": int(n_params),
        "elapsed_s": round(time.time() - t0, 2),
        "ckpt_path": str(ckpt_path),
        "ckpt_sha256": sha256,
        "metrics": metrics,
    }
    (out_dir / f"{tag}.json").write_text(json.dumps(summary, indent=2))
    print(f"\n=== DONE {tag} ({summary['elapsed_s']}s) ===", flush=True)
    for name, m in metrics.items():
        print(f"  {name:10s}: F={m['F_rmse_meV_A']:.3f} meV/A (p95={m['F_p95_meV_A']:.1f}, p99={m['F_p99_meV_A']:.1f}, max={m['F_max_meV_A']:.1f}) | "
              f"E={m['E_rmse_meV_atom']:.3f} meV/at | S={m['S_rmse_meV_A3']:.3f} meV/A^3", flush=True)
    print(f"  ckpt={ckpt_path} sha256={sha256[:16]}...", flush=True)


if __name__ == "__main__":
    main()
