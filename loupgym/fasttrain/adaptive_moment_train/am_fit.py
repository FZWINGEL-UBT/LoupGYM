"""Pure C++/CUDA + NumPy closed-form ridge regression trainer for the Adaptive Cartesian Moment Potential.
Implements Page 16 Experiment 1 (learning curves, cutoff sweeps, 12->8 pruning, +4 scalar coupling,
and atom-only cubic invariants). Zero PyTorch dependencies.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "mmp_train"))
from mmp_driver import build_graph_periodic, sha256_file
from train_mmp import load_extxyz


def _ip(a: np.ndarray):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))


def _dp(a: np.ndarray):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


class AMCUDAEngine:
    def __init__(self, lib_path: str | Path):
        self.lib = ctypes.CDLL(str(lib_path))
        ci, cd = ctypes.c_int, ctypes.c_double
        ip, dp = ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_double)
        self.lib.am_compute_moments.argtypes = [
            ci, ci, ci, ci, ci, cd,
            ip, ip, dp, ip,
            ip, dp, dp, ip, dp, dp,
            dp, dp,
        ]
        self.lib.am_compute_moments.restype = ci
        self.lib.am_compute_forces.argtypes = [
            ci, ci, ci, ci, ci, cd,
            ip, ip, dp, ip,
            ip, dp, dp, ip, dp, dp,
            dp, dp, dp, dp,
        ]
        self.lib.am_compute_forces.restype = ci

    def moments(self, s: Dict, S: int, C: int, C_u: int, L: float,
                ch_sp, ch_alpha, ch_d, u_sp, u_alpha, u_d):
        na = len(s["z"])
        ne = len(s["edge_src"])
        M = np.zeros((na, C, 4, 4), dtype=np.float64)
        U = np.zeros((na, max(C_u, 1)), dtype=np.float64)
        ret = self.lib.am_compute_moments(
            na, ne, S, C, C_u, float(L),
            _ip(s["edge_ptr"]), _ip(s["edge_dst"]), _dp(s["edge_d"]), _ip(s["z"]),
            _ip(ch_sp), _dp(ch_alpha), _dp(ch_d),
            _ip(u_sp), _dp(u_alpha), _dp(u_d),
            _dp(M), _dp(U),
        )
        if ret != 0:
            raise RuntimeError(f"am_compute_moments failed ({ret})")
        return M, (U[:, :C_u] if C_u > 0 else np.zeros((na, 0), dtype=np.float64))

    def forces(self, s: Dict, S: int, C: int, C_u: int, L: float,
               ch_sp, ch_alpha, ch_d, u_sp, u_alpha, u_d,
               D_adj: np.ndarray, dU_adj: np.ndarray):
        na = len(s["z"])
        ne = len(s["edge_src"])
        F = np.zeros((na, 3), dtype=np.float64)
        V = np.zeros((3, 3), dtype=np.float64)
        D_c = np.ascontiguousarray(D_adj, dtype=np.float64)
        dU_c = np.ascontiguousarray(dU_adj if C_u > 0 else np.zeros((na, 1)), dtype=np.float64)
        ret = self.lib.am_compute_forces(
            na, ne, S, C, C_u, float(L),
            _ip(s["edge_src"]), _ip(s["edge_dst"]), _dp(s["edge_d"]), _ip(s["z"]),
            _ip(ch_sp), _dp(ch_alpha), _dp(ch_d),
            _ip(u_sp), _dp(u_alpha), _dp(u_d),
            _dp(D_c), _dp(dU_c), _dp(F), _dp(V),
        )
        if ret != 0:
            raise RuntimeError(f"am_compute_forces failed ({ret})")
        return F, V


def make_scale(alpha: float) -> float:
    return float(2.0 ** round(-3.0 * math.log2(max(alpha, 1e-6))))


def build_channel_grids(system: str, rc: float, L: float = 4.0):
    """Build pair-specific 4-knot radial grids per (center_species, neighbor_species)."""
    if system == "sto":
        # species order: 0=O(8), 1=Ti(22), 2=Sr(38) -> C = 12 (4 per neighbor species)
        S, C = 3, 12
        # Scale knots proportionally when rc != 4.25
        sc = rc / 4.25
        base = {
            (0, 0): [2.50, 2.95, 3.55, 4.25],  # O-O
            (0, 1): [2.16, 2.47, 2.97, 4.25],  # O-Ti
            (0, 2): [2.60, 3.00, 3.60, 4.25],  # O-Sr
            (1, 0): [2.16, 2.47, 2.97, 4.25],  # Ti-O
            (1, 1): [3.40, 3.70, 4.00, 4.25],  # Ti-Ti
            (1, 2): [3.15, 3.50, 3.88, 4.25],  # Ti-Sr
            (2, 0): [2.60, 3.00, 3.60, 4.25],  # Sr-O
            (2, 1): [3.15, 3.50, 3.88, 4.25],  # Sr-Ti
            (2, 2): [3.40, 3.70, 4.00, 4.25],  # Sr-Sr
        }
        ch_sp = np.zeros((S, C), dtype=np.int32)
        ch_alpha = np.zeros((S, C), dtype=np.float64)
        ch_d = np.zeros((S, C), dtype=np.float64)
        for zi in range(S):
            for zj in range(S):
                for k in range(4):
                    a = zj * 4 + k
                    R = base[(zi, zj)][k] * sc
                    alp = (R / L) ** 2
                    ch_sp[zi, a] = zj
                    ch_alpha[zi, a] = alp
                    ch_d[zi, a] = make_scale(alp)
        # 4 extra scalar channels per center (short/mid-range O & Ti/Sr)
        C_u = 4
        u_sp = np.array([[1, 2, 0, 1], [0, 0, 2, 1], [0, 0, 1, 2]], dtype=np.int32)
        u_R = np.array([[1.95, 2.35, 2.25, 3.30], [1.95, 2.70, 3.30, 3.80], [2.35, 3.25, 3.30, 3.80]]) * sc
        u_alpha = (u_R / L) ** 2
        u_d = np.vectorize(make_scale)(u_alpha)
        return S, C, C_u, ch_sp, ch_alpha, ch_d, u_sp, u_alpha, u_d

    elif system == "water":
        # species order: 0=H(1), 1=O(8) -> C = 8 (4 per neighbor species)
        S, C = 2, 8
        sc = rc / 4.00
        base = {
            (0, 0): [1.65, 2.20, 3.00, 4.00],  # H-H
            (0, 1): [1.33, 1.66, 2.50, 4.00],  # H-O
            (1, 0): [1.33, 1.66, 2.50, 4.00],  # O-H
            (1, 1): [2.94, 3.20, 3.60, 4.00],  # O-O
        }
        ch_sp = np.zeros((S, C), dtype=np.int32)
        ch_alpha = np.zeros((S, C), dtype=np.float64)
        ch_d = np.zeros((S, C), dtype=np.float64)
        for zi in range(S):
            for zj in range(S):
                for k in range(4):
                    a = zj * 4 + k
                    R = base[(zi, zj)][k] * sc
                    alp = (R / L) ** 2
                    ch_sp[zi, a] = zj
                    ch_alpha[zi, a] = alp
                    ch_d[zi, a] = make_scale(alp)
        C_u = 4
        u_sp = np.array([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=np.int32)
        u_R = np.array([[1.15, 2.00, 1.90, 2.60], [1.15, 2.00, 2.75, 3.40]]) * sc
        u_alpha = (u_R / L) ** 2
        u_d = np.vectorize(make_scale)(u_alpha)
        return S, C, C_u, ch_sp, ch_alpha, ch_d, u_sp, u_alpha, u_d
    else:
        raise ValueError(system)


def feature_count_per_species(C: int, C_u: int, use_cubic: bool) -> int:
    P = C * (C + 1) // 2
    n = 1 + C + 3 * P
    if C_u > 0:
        n += C_u + C * C_u
    if use_cubic:
        n += 2 * C  # v_a^T Q_a v_a and tr(Q_a^3)
    return n


def eval_linear_efv(eng: AMCUDAEngine, s: Dict, S: int, C: int, C_u: int, L: float,
                    ch_sp, ch_alpha, ch_d, u_sp, u_alpha, u_d,
                    theta: np.ndarray, use_cubic: bool = False):
    """Evaluate exact E, F, V for parameter vector theta[S, n_feat]."""
    M, U = eng.moments(s, S, C, C_u, L, ch_sp, ch_alpha, ch_d, u_sp, u_alpha, u_d)
    na = len(s["z"])
    D_adj = np.zeros((na, C, 4, 4), dtype=np.float64)
    dU_adj = np.zeros((na, C_u), dtype=np.float64)
    E_total = 0.0

    P_idx = [(a, b) for a in range(C) for b in range(a, C)]
    for z in range(S):
        mask = np.where(s["z"] == z)[0]
        if len(mask) == 0:
            continue
        Mz = M[mask]  # [nz, C, 4, 4]
        mz = Mz[:, :, 0, 0]       # [nz, C]
        vz = Mz[:, :, 1:, 0]      # [nz, C, 3]
        Qz = Mz[:, :, 1:, 1:]     # [nz, C, 3, 3]
        th = theta[z]
        col = 0

        # Offset
        E_total += len(mask) * th[col]
        col += 1

        # Linear m_a
        c_lin = th[col:col + C]
        E_total += float(np.sum(mz * c_lin[None, :]))
        D_adj[mask, :, 0, 0] += c_lin[None, :]
        col += C

        # Quadratic m_a m_b
        for a, b in P_idx:
            w = th[col]; col += 1
            if w != 0.0:
                E_total += w * float(np.sum(mz[:, a] * mz[:, b]))
                D_adj[mask, a, 0, 0] += w * mz[:, b]
                D_adj[mask, b, 0, 0] += w * mz[:, a]

        # Quadratic v_a . v_b
        for a, b in P_idx:
            w = th[col]; col += 1
            if w != 0.0:
                E_total += w * float(np.sum(vz[:, a] * vz[:, b]))
                # Symmetric D_adj: d(v_a . v_b)/dM_{a, 1:, 0} = 0.5 * w * v_b (since M_{0,1:} = M_{1:,0})
                D_adj[mask, a, 1:, 0] += 0.5 * w * vz[:, b]
                D_adj[mask, a, 0, 1:] += 0.5 * w * vz[:, b]
                D_adj[mask, b, 1:, 0] += 0.5 * w * vz[:, a]
                D_adj[mask, b, 0, 1:] += 0.5 * w * vz[:, a]

        # Quadratic Q_a : Q_b
        for a, b in P_idx:
            w = th[col]; col += 1
            if w != 0.0:
                E_total += w * float(np.sum(Qz[:, a] * Qz[:, b]))
                D_adj[mask, a, 1:, 1:] += w * Qz[:, b]
                D_adj[mask, b, 1:, 1:] += w * Qz[:, a]

        # Extra scalar coupling: d^T u + m^T B u
        if C_u > 0:
            Uz = U[mask]
            du = th[col:col + C_u]; col += C_u
            E_total += float(np.sum(Uz * du[None, :]))
            dU_adj[mask] += du[None, :]
            Bmat = th[col:col + C * C_u].reshape(C, C_u); col += C * C_u
            E_total += float(np.sum((mz @ Bmat) * Uz))
            D_adj[mask, :, 0, 0] += Uz @ Bmat.T
            dU_adj[mask] += mz @ Bmat

        # Atom-only cubic invariants: v_a^T Q_a v_a and tr(Q_a^3)
        if use_cubic:
            for a in range(C):
                w1 = th[col]; col += 1
                w2 = th[col]; col += 1
                va = vz[:, a]   # [nz, 3]
                Qa = Qz[:, a]   # [nz, 3, 3]
                if w1 != 0.0:
                    Qva = np.einsum("nij,nj->ni", Qa, va)
                    E_total += w1 * float(np.sum(va * Qva))
                    D_adj[mask, a, 1:, 0] += w1 * Qva
                    D_adj[mask, a, 0, 1:] += w1 * Qva
                    D_adj[mask, a, 1:, 1:] += w1 * np.einsum("ni,nj->nij", va, va)
                if w2 != 0.0:
                    Q2 = np.einsum("nij,njk->nik", Qa, Qa)
                    E_total += w2 * float(np.sum(Q2 * Qa))
                    D_adj[mask, a, 1:, 1:] += 3.0 * w2 * Q2

    F, V = eng.forces(s, S, C, C_u, L, ch_sp, ch_alpha, ch_d, u_sp, u_alpha, u_d, D_adj, dU_adj)
    return E_total, F, V


def build_frame_design(eng: AMCUDAEngine, s: Dict, S: int, C: int, C_u: int, L: float,
                       ch_sp, ch_alpha, ch_d, u_sp, u_alpha, u_d,
                       use_cubic: bool = False):
    """Build exact linear design rows (X_E [1, P_tot], X_F [3N, P_tot], X_V [9, P_tot])
    for one structure using exact per-channel edge geometry."""
    M, U = eng.moments(s, S, C, C_u, L, ch_sp, ch_alpha, ch_d, u_sp, u_alpha, u_d)
    na = len(s["z"])
    n_f = feature_count_per_species(C, C_u, use_cubic)
    P_tot = S * n_f

    # Precompute per-edge channel basis derivatives G_edge[e, a, 4, 4, 3] ->
    # Actually, much faster: for each channel a, compute the linear map from D_adj[i, a, 4, 4]
    # to forces & virial via vectorized NumPy on edges!
    src = s["edge_src"]
    dst = s["edge_dst"]
    ed = s["edge_d"]
    z_atom = s["z"]
    inv_L = 1.0 / L
    x = ed * inv_L
    sv = np.einsum("ij,ij->i", x, x)
    p = np.column_stack((np.ones(len(ed)), x))  # [E, 4]

    # Precompute per-atom symmetric basis derivative tensors? Even simpler:
    # For each edge e, g_e(D_i) = sum_a (2/L) [f_a(s) (D_{i,a} p_e)_{1:4} + f_a'(s) (p_e^T D_{i,a} p_e) x_e]
    # Notice: for each atom i and channel a, we only need 3 linear functionals of D_{i,a}:
    #   - D_{i,a}[0,0] (scalar m_a) -> coeff c0_e = (2/L) f_a'(s) x_e
    #   - D_{i,a}[1:,0] = D_{i,a}[0,1:] (vector v_a, 2*v_a^T d_v) -> coeff c1_e[3, 3]
    #   - D_{i,a}[1:,1:] (tensor Q_a) -> coeff c2_e[3, 3, 3]
    # Let's compute exact X_E, X_F, X_V by looping over features per species and using
    # precomputed edge masks per (zi, zj, a)!
    zi_e = z_atom[src]
    zj_e = z_atom[dst]

    # Precompute fa, dfa for every edge and channel a in [0, C)
    # Only where ch_sp[zi_e, a] == zj_e and alpha > s
    alp_e = ch_alpha[zi_e]  # [E, C]
    d_e_sc = ch_d[zi_e]     # [E, C]
    sp_match = (ch_sp[zi_e] == zj_e[:, None])
    diff_e = np.where(sp_match, np.maximum(alp_e - sv[:, None], 0.0), 0.0)
    fa_e = d_e_sc * (diff_e ** 3)              # [E, C]
    dfa_e = -3.0 * d_e_sc * (diff_e ** 2)      # [E, C]

    if C_u > 0:
        ualp_e = u_alpha[zi_e]
        ud_e = u_d[zi_e]
        usp_match = (u_sp[zi_e] == zj_e[:, None])
        udiff_e = np.where(usp_match, np.maximum(ualp_e - sv[:, None], 0.0), 0.0)
        dfu_e = -3.0 * ud_e * (udiff_e ** 2)   # [E, C_u]

    X_E = np.zeros(P_tot, dtype=np.float64)
    X_F = np.zeros((na, 3, P_tot), dtype=np.float64)
    X_V = np.zeros((9, P_tot), dtype=np.float64)

    m_all = M[:, :, 0, 0]    # [N, C]
    v_all = M[:, :, 1:, 0]   # [N, C, 3]
    Q_all = M[:, :, 1:, 1:]  # [N, C, 3, 3]

    # Helper to scatter edge force g_e [E_sub, 3] for edges belonging to center species z
    def add_col(col_idx: int, e_val: float, g_e: np.ndarray, e_idx: np.ndarray):
        X_E[col_idx] = e_val
        if len(e_idx) > 0:
            np.add.at(X_F[:, :, col_idx], src[e_idx], g_e)
            np.add.at(X_F[:, :, col_idx], dst[e_idx], -g_e)
            X_V[:, col_idx] = -(g_e.T @ ed[e_idx]).ravel()

    P_idx = [(a, b) for a in range(C) for b in range(a, C)]
    for z in range(S):
        base_col = z * n_f
        col = base_col
        atom_mask = np.where(z_atom == z)[0]
        e_idx = np.where(zi_e == z)[0]
        if len(atom_mask) == 0:
            continue
        src_z = src[e_idx]
        x_z = x[e_idx]
        fa_z = fa_e[e_idx]
        dfa_z = dfa_e[e_idx]
        # Precompute scalar edge force factor: (2/L) * dfa_z[:, a] * x_z
        c0_z = (2.0 * inv_L) * dfa_z[:, :, None] * x_z[:, None, :]  # [Ez, C, 3]

        # 1. Offset
        X_E[col] = float(len(atom_mask))
        col += 1

        # 2. Linear m_a
        for a in range(C):
            e_val = float(np.sum(m_all[atom_mask, a]))
            add_col(col, e_val, c0_z[:, a, :], e_idx)
            col += 1

        # 3. Quadratic m_a m_b
        for a, b in P_idx:
            e_val = float(np.sum(m_all[atom_mask, a] * m_all[atom_mask, b]))
            g_e = c0_z[:, a, :] * m_all[src_z, b, None] + c0_z[:, b, :] * m_all[src_z, a, None]
            add_col(col, e_val, g_e, e_idx)
            col += 1

        # 4. Quadratic v_a . v_b
        # For D_{1:,0} = D_{0,1:} = 0.5 * u: (D p)_{1:4} = 0.5 * u, p^T D p = x . u
        # => g_e = (2/L) [ 0.5 * fa * u + dfa * (x . u) * x ] = (1/L) fa * u + (2/L) dfa * (x . u) * x
        for a, b in P_idx:
            e_val = float(np.sum(v_all[atom_mask, a] * v_all[atom_mask, b]))
            vb = v_all[src_z, b]  # [Ez, 3]
            va = v_all[src_z, a]
            xb = np.einsum("ij,ij->i", x_z, vb)
            xa = np.einsum("ij,ij->i", x_z, va)
            g_e = (inv_L * fa_z[:, a, None] * vb + c0_z[:, a, :] * xb[:, None]
                   + inv_L * fa_z[:, b, None] * va + c0_z[:, b, :] * xa[:, None])
            add_col(col, e_val, g_e, e_idx)
            col += 1

        # 5. Quadratic Q_a : Q_b
        # For D_{1:,1:} = Q: (D p)_{1:4} = Q x, p^T D p = x^T Q x
        # => g_e = (2/L) [ fa * (Q x) + dfa * (x^T Q x) * x ]
        for a, b in P_idx:
            e_val = float(np.sum(Q_all[atom_mask, a] * Q_all[atom_mask, b]))
            Qb = Q_all[src_z, b]
            Qa = Q_all[src_z, a]
            Qbx = np.einsum("nij,nj->ni", Qb, x_z)
            Qax = np.einsum("nij,nj->ni", Qa, x_z)
            xQbx = np.einsum("ni,ni->n", x_z, Qbx)
            xQax = np.einsum("ni,ni->n", x_z, Qax)
            g_e = (2.0 * inv_L * fa_z[:, a, None] * Qbx + c0_z[:, a, :] * xQbx[:, None]
                   + 2.0 * inv_L * fa_z[:, b, None] * Qax + c0_z[:, b, :] * xQax[:, None])
            add_col(col, e_val, g_e, e_idx)
            col += 1

        # 6. Extra scalar coupling: d^T u + m^T B u
        if C_u > 0:
            cu_z = (2.0 * inv_L) * dfu_e[e_idx, :, None] * x_z[:, None, :]  # [Ez, C_u, 3]
            for u in range(C_u):
                e_val = float(np.sum(U[atom_mask, u]))
                add_col(col, e_val, cu_z[:, u, :], e_idx)
                col += 1
            for a in range(C):
                for u in range(C_u):
                    e_val = float(np.sum(m_all[atom_mask, a] * U[atom_mask, u]))
                    g_e = c0_z[:, a, :] * U[src_z, u, None] + cu_z[:, u, :] * m_all[src_z, a, None]
                    add_col(col, e_val, g_e, e_idx)
                    col += 1

        # 7. Atom-only cubic invariants: v_a^T Q_a v_a and tr(Q_a^3)
        if use_cubic:
            for a in range(C):
                va = v_all[src_z, a]
                Qa = Q_all[src_z, a]
                Qva = np.einsum("nij,nj->ni", Qa, va)
                e1 = float(np.sum(v_all[atom_mask, a] * np.einsum("nij,nj->ni", Q_all[atom_mask, a], v_all[atom_mask, a])))
                # D_{1:,0} = D_{0,1:} = Qva, D_{1:,1:} = va va^T
                xQva = np.einsum("ni,ni->n", x_z, Qva)
                xv = np.einsum("ni,ni->n", x_z, va)
                g1 = (2.0 * inv_L * fa_z[:, a, None] * (Qva + xv[:, None] * va)
                      + c0_z[:, a, :] * (2.0 * xQva + xv * xv)[:, None])
                add_col(col, e1, g1, e_idx)
                col += 1

                Q2 = np.einsum("nij,njk->nik", Qa, Qa)
                Q2_at = np.einsum("nij,njk->nik", Q_all[atom_mask, a], Q_all[atom_mask, a])
                e2 = float(np.sum(Q2_at * Q_all[atom_mask, a]))
                Q2x = np.einsum("nij,nj->ni", Q2, x_z)
                xQ2x = np.einsum("ni,ni->n", x_z, Q2x)
                g2 = 3.0 * (2.0 * inv_L * fa_z[:, a, None] * Q2x + c0_z[:, a, :] * xQ2x[:, None])
                add_col(col, e2, g2, e_idx)
                col += 1

    return X_E, X_F.reshape(-1, P_tot), X_V


def verify_fd(lib_path: str):
    eng = AMCUDAEngine(lib_path)
    rng = np.random.default_rng(123)
    H = np.array([[5.5, 0.4, -0.2], [0.0, 5.8, 0.3], [0.0, 0.0, 5.6]])
    r = rng.uniform(0.05, 0.95, (10, 3)) @ H.T
    z = np.arange(len(r), dtype=np.int32) % 3
    rc, L = 4.25, 4.0
    S, C, C_u, ch_sp, ch_alpha, ch_d, u_sp, u_alpha, u_d = build_channel_grids("sto", rc, L)
    n_f = feature_count_per_species(C, C_u, use_cubic=True)
    theta = 0.05 * rng.standard_normal((S, n_f))

    def eval_r(r_in, H_in):
        ptr, src, dst, d_all = build_graph_periodic(r_in, H_in, rc + 0.2)
        s = dict(z=z, edge_ptr=ptr, edge_src=src, edge_dst=dst, edge_d=d_all)
        return eval_linear_efv(eng, s, S, C, C_u, L, ch_sp, ch_alpha, ch_d, u_sp, u_alpha, u_d, theta, use_cubic=True), s

    (E0, F0, V0), s0 = eval_r(r, H)

    def diff5(f, h=2e-5):
        return (f(-2*h) - 8*f(-h) + 8*f(h) - f(2*h)) / (12*h)

    f_err = max(abs(diff5(lambda t: eval_r(r + t * np.eye(r.size)[k].reshape(r.shape), H)[0][0]) + F0.ravel()[k])
                for k in range(r.size))
    v_err = max(abs(diff5(lambda t: eval_r(r + t * (r @ L_m.T), H + t * (L_m @ H))[0][0]) + V0.ravel()[k])
                for k, L_m in enumerate(np.eye(9).reshape(9, 3, 3)))

    # Verify design matrix X_E, X_F, X_V matches eval_linear_efv exactly!
    X_E, X_F, X_V = build_frame_design(eng, s0, S, C, C_u, L, ch_sp, ch_alpha, ch_d, u_sp, u_alpha, u_d, use_cubic=True)
    th_flat = theta.ravel()
    out = {
        "max_force_fd_err": float(f_err),
        "max_virial_fd_err": float(v_err),
        "design_E_err": float(abs(X_E @ th_flat - E0)),
        "design_F_err": float(np.max(np.abs((X_F @ th_flat).reshape(F0.shape) - F0))),
        "design_V_err": float(np.max(np.abs((X_V @ th_flat).reshape(3, 3) - V0))),
    }
    print(json.dumps(out, indent=2))
    assert out["max_force_fd_err"] < 1e-8
    assert out["max_virial_fd_err"] < 1e-8
    assert out["design_E_err"] < 1e-12 and out["design_F_err"] < 1e-12 and out["design_V_err"] < 1e-12
    print("ALL ADAPTIVE MOMENT FD & DESIGN CHECKS PASSED")


def fit_and_eval(eng: AMCUDAEngine, train_s, val_s, test_s, S, C, C_u, L,
                 ch_sp, ch_alpha, ch_d, u_sp, u_alpha, u_d,
                 use_cubic: bool = False, wE: float = 1.0, wF: float = 10.0, wV: float = 1.0):
    n_f = feature_count_per_species(C, C_u, use_cubic)
    P_tot = S * n_f
    H = np.zeros((P_tot, P_tot), dtype=np.float64)
    g = np.zeros(P_tot, dtype=np.float64)
    n_F_tot = 0

    for s in train_s:
        na = len(s["z"])
        X_E, X_F, X_V = build_frame_design(eng, s, S, C, C_u, L, ch_sp, ch_alpha, ch_d, u_sp, u_alpha, u_d, use_cubic)
        if s["E"] is not None:
            we = wE / (na * na)
            H += we * np.outer(X_E, X_E)
            g += we * s["E"] * X_E
        if s["F"] is not None:
            wf = wF / (3.0 * na)
            H += wf * (X_F.T @ X_F)
            g += wf * (X_F.T @ s["F"].ravel())
            n_F_tot += 3 * na
        if s["vir"] is not None:
            wv = wV / (9.0 * na * na)
            H += wv * (X_V.T @ X_V)
            g += wv * (X_V.T @ s["vir"].ravel())

    # Precompute val/test design matrices once for instant lambda selection
    val_D = [build_frame_design(eng, s, S, C, C_u, L, ch_sp, ch_alpha, ch_d, u_sp, u_alpha, u_d, use_cubic) for s in val_s]
    test_D = [build_frame_design(eng, s, S, C, C_u, L, ch_sp, ch_alpha, ch_d, u_sp, u_alpha, u_d, use_cubic) for s in test_s]

    diag_scale = np.maximum(np.diag(H), 1e-12)
    best_lam, best_val_f, best_w = None, float("inf"), None
    for lam in [1e-10, 1e-8, 1e-6, 1e-4, 1e-2]:
        H_reg = H + lam * np.diag(diag_scale)
        # Don't penalize offset e_z
        for z in range(S):
            H_reg[z * n_f, z * n_f] = H[z * n_f, z * n_f] + 1e-12
        try:
            w = np.linalg.solve(H_reg, g)
        except np.linalg.LinAlgError:
            continue
        f_errs = [((X_F @ w) - s["F"].ravel()) for (X_E, X_F, X_V), s in zip(val_D, val_s)]
        vf = float(np.sqrt(np.mean(np.square(np.concatenate(f_errs))))) * 1000.0
        if vf < best_val_f:
            best_val_f, best_lam, best_w = vf, lam, w

    def eval_split(split_s, split_D):
        e_errs, f_errs, v_errs = [], [], []
        for (X_E, X_F, X_V), s in zip(split_D, split_s):
            na = len(s["z"])
            if s["E"] is not None:
                e_errs.append((float(X_E @ best_w) - s["E"]) / na)
            if s["F"] is not None:
                f_errs.append((X_F @ best_w) - s["F"].ravel())
            if s["vir"] is not None:
                v_errs.append(((X_V @ best_w) - s["vir"].ravel()) / na)
        fa = np.abs(np.concatenate(f_errs)) * 1000.0
        return {
            "F_rmse_meV_A": float(np.sqrt(np.mean(fa * fa))),
            "F_p99_meV_A": float(np.percentile(fa, 99)),
            "E_rmse_meV_atom": float(np.sqrt(np.mean(np.square(e_errs))) * 1000.0),
            "V_rmse_meV_atom": float(np.sqrt(np.mean(np.square(np.concatenate(v_errs)))) * 1000.0),
        }

    return {
        "lam": best_lam,
        "n_params": P_tot,
        "val": eval_split(val_s, val_D),
        "test": eval_split(test_s, test_D),
    }, best_w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-fd", action="store_true")
    ap.add_argument("--system", choices=["sto", "water"], default="sto")
    ap.add_argument("--data-dir", default="/mnt/homes/zwingel/loupt_screen/data/sto")
    ap.add_argument("--lib", default=str(Path(__file__).parent / "libam_train.so"))
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    if args.verify_fd:
        verify_fd(args.lib)
        return

    eng = AMCUDAEngine(args.lib)
    species_z = [8, 22, 38] if args.system == "sto" else [1, 8]
    train_file = "train.xyz" if args.system == "sto" else "train_aug.xyz"
    cutoffs = [4.0, 4.25, 4.5] if args.system == "sto" else [3.75, 4.0]
    results = []

    for rc in cutoffs:
        t0 = time.time()
        train_all = load_extxyz(Path(args.data_dir) / train_file, species_z, rc)
        val_s = load_extxyz(Path(args.data_dir) / "valid.xyz", species_z, rc)
        test_s = load_extxyz(Path(args.data_dir) / "teacher-test.xyz", species_z, rc)
        S, C, C_u, ch_sp, ch_alpha, ch_d, u_sp, u_alpha, u_d = build_channel_grids(args.system, rc)
        print(f"=== {args.system.upper()} rc={rc} loaded in {time.time()-t0:.1f}s (N_train={len(train_all)}) ===", flush=True)

        # Learning curve on base model (C channels, no extra scalars)
        for nf in [8, 32, 64, len(train_all)]:
            res, _ = fit_and_eval(eng, train_all[:nf], val_s, test_s, S, C, 0, 4.0,
                                  ch_sp, ch_alpha, ch_d, u_sp, u_alpha, u_d, use_cubic=False)
            row = {"system": args.system, "rc": rc, "variant": f"{C}ch", "n_frames": nf, **res}
            results.append(row)
            print(f"  rc={rc} {C:2d}ch n={nf:3d} | val_F={res['val']['F_rmse_meV_A']:6.2f} test_F={res['test']['F_rmse_meV_A']:6.2f} val_E={res['val']['E_rmse_meV_atom']:5.2f} val_V={res['val']['V_rmse_meV_atom']:5.2f}", flush=True)

        # Full data: +4 scalar coupling
        res_u, _ = fit_and_eval(eng, train_all, val_s, test_s, S, C, C_u, 4.0,
                                ch_sp, ch_alpha, ch_d, u_sp, u_alpha, u_d, use_cubic=False)
        row_u = {"system": args.system, "rc": rc, "variant": f"{C}ch+4scalar", "n_frames": len(train_all), **res_u}
        results.append(row_u)
        print(f"  rc={rc} {C:2d}ch+4s ALL | val_F={res_u['val']['F_rmse_meV_A']:6.2f} test_F={res_u['test']['F_rmse_meV_A']:6.2f} val_E={res_u['val']['E_rmse_meV_atom']:5.2f} val_V={res_u['val']['V_rmse_meV_atom']:5.2f}", flush=True)

        # Full data: +4 scalar + atom-only cubic invariants
        res_c, _ = fit_and_eval(eng, train_all, val_s, test_s, S, C, C_u, 4.0,
                                ch_sp, ch_alpha, ch_d, u_sp, u_alpha, u_d, use_cubic=True)
        row_c = {"system": args.system, "rc": rc, "variant": f"{C}ch+4scalar+cubic", "n_frames": len(train_all), **res_c}
        results.append(row_c)
        print(f"  rc={rc} {C:2d}ch+4s+cub | val_F={res_c['val']['F_rmse_meV_A']:6.2f} test_F={res_c['test']['F_rmse_meV_A']:6.2f} val_E={res_c['val']['E_rmse_meV_atom']:5.2f} val_V={res_c['val']['V_rmse_meV_atom']:5.2f}", flush=True)

    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(results, indent=2))
    print("AM_FIT_DONE", flush=True)


if __name__ == "__main__":
    main()
