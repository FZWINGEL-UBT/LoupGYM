"""Pure NumPy + ctypes driver for the pure C++/CUDA MMP trainer (libmmp_train.so).
Zero PyTorch dependencies.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


def _c_int_p(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))


def _c_dbl_p(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


class MMPCUDAEngine:
    def __init__(self, lib_path: str | Path, max_atoms: int, max_edges: int,
                 max_structs: int, S: int, J: int = 16, n_heads: int = 1):
        self.lib = ctypes.CDLL(str(lib_path))
        self._setup_signatures()
        self.S = int(S)
        self.J = int(J)
        self.K = self.S * self.J
        self.n_heads = int(n_heads)
        self.max_atoms = int(max_atoms)
        self.max_edges = int(max_edges)
        self.max_structs = int(max_structs)
        self.handle = self.lib.mmp_create(
            self.max_atoms, self.max_edges, self.max_structs,
            self.S, self.J, self.n_heads
        )
        if not self.handle:
            raise RuntimeError("mmp_create returned NULL")

    def _setup_signatures(self):
        c_void_p = ctypes.c_void_p
        c_int = ctypes.c_int
        c_dbl = ctypes.c_double
        c_int_p = ctypes.POINTER(ctypes.c_int32)
        c_dbl_p = ctypes.POINTER(ctypes.c_double)

        self.lib.mmp_create.argtypes = [c_int, c_int, c_int, c_int, c_int, c_int]
        self.lib.mmp_create.restype = c_void_p

        self.lib.mmp_destroy.argtypes = [c_void_p]
        self.lib.mmp_destroy.restype = None

        self.lib.mmp_forward.argtypes = [
            c_void_p, c_int, c_int, c_int, c_dbl,
            c_int_p, c_int_p, c_int_p, c_dbl_p, c_int_p, c_int_p,
            c_dbl_p, c_dbl_p, c_dbl_p,
            c_dbl_p, c_dbl_p, c_dbl_p,
        ]
        self.lib.mmp_forward.restype = c_int

        self.lib.mmp_backward.argtypes = [
            c_void_p, c_int, c_int, c_dbl,
            c_dbl_p, c_dbl_p, c_dbl_p,
            c_dbl_p, c_dbl_p, c_dbl_p,
        ]
        self.lib.mmp_backward.restype = c_int

    def close(self):
        if getattr(self, "handle", None):
            self.lib.mmp_destroy(self.handle)
            self.handle = None

    def __del__(self):
        self.close()

    def forward(self, batch: Dict[str, np.ndarray], rc: float,
                W: np.ndarray, c_lin: np.ndarray, e_base: np.ndarray
                ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_atoms = int(batch["n_atoms"])
        n_edges = int(batch["n_edges"])
        n_structs = int(batch["n_structs"])
        W_c = np.ascontiguousarray(W, dtype=np.float64)
        c_c = np.ascontiguousarray(c_lin, dtype=np.float64)
        e_c = np.ascontiguousarray(e_base, dtype=np.float64)

        E_out = np.zeros(n_structs, dtype=np.float64)
        F_out = np.zeros((n_atoms, 3), dtype=np.float64)
        vir_out = np.zeros((n_structs, 3, 3), dtype=np.float64)

        ret = self.lib.mmp_forward(
            self.handle, n_atoms, n_edges, n_structs, float(rc),
            _c_int_p(batch["edge_ptr"]),
            _c_int_p(batch["edge_src"]),
            _c_int_p(batch["edge_dst"]),
            _c_dbl_p(batch["edge_d"]),
            _c_int_p(batch["z_atom"]),
            _c_int_p(batch["struct_id"]),
            _c_dbl_p(W_c), _c_dbl_p(c_c), _c_dbl_p(e_c),
            _c_dbl_p(E_out), _c_dbl_p(F_out), _c_dbl_p(vir_out),
        )
        if ret != 0:
            raise RuntimeError(f"mmp_forward failed with code {ret}")
        return E_out, F_out, vir_out

    def backward(self, batch: Dict[str, np.ndarray], rc: float,
                 u_seed: np.ndarray, a_seed: np.ndarray, L_seed: np.ndarray
                 ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_atoms = int(batch["n_atoms"])
        n_structs = int(batch["n_structs"])
        u_c = np.ascontiguousarray(u_seed, dtype=np.float64)
        a_c = np.ascontiguousarray(a_seed, dtype=np.float64)
        L_c = np.ascontiguousarray(L_seed, dtype=np.float64)

        nh = max(self.n_heads, 1)
        dW = np.zeros((nh, self.S, 48, self.K), dtype=np.float64)
        dc = np.zeros((self.S, self.K), dtype=np.float64)
        de = np.zeros(self.S, dtype=np.float64)

        ret = self.lib.mmp_backward(
            self.handle, n_atoms, n_structs, float(rc),
            _c_dbl_p(u_c), _c_dbl_p(a_c), _c_dbl_p(L_c),
            _c_dbl_p(dW), _c_dbl_p(dc), _c_dbl_p(de),
        )
        if ret != 0:
            raise RuntimeError(f"mmp_backward failed with code {ret}")
        return dW[:self.n_heads], dc, de


def pack_batch(structs: Sequence[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    """Pack a list of pre-graphed structures into flat CSR arrays."""
    n_structs = len(structs)
    n_atoms_list = [len(s["z"]) for s in structs]
    n_atoms = sum(n_atoms_list)
    n_edges = sum(len(s["edge_src"]) for s in structs)

    edge_ptr = np.zeros(n_atoms + 1, dtype=np.int32)
    edge_src = np.empty(n_edges, dtype=np.int32)
    edge_dst = np.empty(n_edges, dtype=np.int32)
    edge_d = np.empty((n_edges, 3), dtype=np.float64)
    z_atom = np.empty(n_atoms, dtype=np.int32)
    struct_id = np.empty(n_atoms, dtype=np.int32)

    atom_off = 0
    edge_off = 0
    for sid, s in enumerate(structs):
        na = len(s["z"])
        ne = len(s["edge_src"])
        z_atom[atom_off:atom_off + na] = s["z"]
        struct_id[atom_off:atom_off + na] = sid
        if ne > 0:
            edge_src[edge_off:edge_off + ne] = s["edge_src"] + atom_off
            edge_dst[edge_off:edge_off + ne] = s["edge_dst"] + atom_off
            edge_d[edge_off:edge_off + ne] = s["edge_d"]
        edge_ptr[atom_off:atom_off + na + 1] = s["edge_ptr"] + edge_off
        atom_off += na
        edge_off += ne

    return {
        "n_atoms": n_atoms,
        "n_edges": n_edges,
        "n_structs": n_structs,
        "n_atoms_per_struct": np.array(n_atoms_list, dtype=np.int32),
        "edge_ptr": np.ascontiguousarray(edge_ptr, dtype=np.int32),
        "edge_src": np.ascontiguousarray(edge_src, dtype=np.int32),
        "edge_dst": np.ascontiguousarray(edge_dst, dtype=np.int32),
        "edge_d": np.ascontiguousarray(edge_d, dtype=np.float64),
        "z_atom": np.ascontiguousarray(z_atom, dtype=np.int32),
        "struct_id": np.ascontiguousarray(struct_id, dtype=np.int32),
    }


def build_graph_periodic(r: np.ndarray, H: np.ndarray, rc: float, pbc: Tuple[bool, bool, bool] = (True, True, True)):
    """Build CSR directed neighbor list (src, dst, d_e) with |d_e| < rc, including periodic self-images."""
    r = np.asarray(r, dtype=np.float64)
    H = np.asarray(H, dtype=np.float64)  # columns are cell vectors
    n_atoms = len(r)
    if any(pbc):
        invH = np.linalg.inv(H)
        frac = r @ invH.T
        ptp = np.ptp(frac, axis=0) if n_atoms > 0 else np.zeros(3)
        bound = np.ceil(ptp + rc * np.linalg.norm(invH, axis=1)).astype(int)
        for ax in range(3):
            if not pbc[ax]:
                bound[ax] = 0
    else:
        bound = np.zeros(3, dtype=int)

    # Vectorized over shifts
    ii, jj = np.meshgrid(np.arange(n_atoms, dtype=np.int32),
                         np.arange(n_atoms, dtype=np.int32), indexing="ij")
    ii = ii.ravel()
    jj = jj.ravel()
    base_d = r[jj] - r[ii]

    src_list, dst_list, d_list = [], [], []
    rc2 = rc * rc
    for nx in range(-bound[0], bound[0] + 1):
        for ny in range(-bound[1], bound[1] + 1):
            for nz in range(-bound[2], bound[2] + 1):
                shift = H @ np.array([nx, ny, nz], dtype=np.float64)
                d = base_d + shift
                r2 = np.einsum("ij,ij->i", d, d)
                if nx == 0 and ny == 0 and nz == 0:
                    mask = (r2 < rc2) & (ii != jj)
                else:
                    mask = r2 < rc2
                if np.any(mask):
                    src_list.append(ii[mask])
                    dst_list.append(jj[mask])
                    d_list.append(d[mask])

    if src_list:
        src = np.concatenate(src_list)
        dst = np.concatenate(dst_list)
        d_all = np.concatenate(d_list, axis=0)
        order = np.argsort(src, kind="stable")
        src = src[order]
        dst = dst[order]
        d_all = d_all[order]
        counts = np.bincount(src, minlength=n_atoms)
        ptr = np.zeros(n_atoms + 1, dtype=np.int32)
        ptr[1:] = np.cumsum(counts)
    else:
        src = np.empty(0, dtype=np.int32)
        dst = np.empty(0, dtype=np.int32)
        d_all = np.empty((0, 3), dtype=np.float64)
        ptr = np.zeros(n_atoms + 1, dtype=np.int32)

    return ptr, src, dst, d_all


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
