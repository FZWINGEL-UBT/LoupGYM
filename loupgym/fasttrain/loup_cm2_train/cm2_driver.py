"""Python ctypes driver for libloup_cm2_train.so (pure C++/CUDA, zero PyTorch)."""
import ctypes
from pathlib import Path
import numpy as np

_LIB = None

def get_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    so_path = Path(__file__).with_name("libloup_cm2_train.so")
    lib = ctypes.CDLL(str(so_path))

    c_int = ctypes.c_int
    c_double = ctypes.c_double
    c_void_p = ctypes.c_void_p
    c_int_p = ctypes.POINTER(c_int)
    c_double_p = ctypes.POINTER(c_double)

    lib.cm2_total_params.argtypes = [c_int, c_int, c_int, c_int, c_int]
    lib.cm2_total_params.restype = c_int

    lib.cm2_create.argtypes = [
        c_int, c_int, c_int,
        c_int, c_int, c_int, c_int, c_int,
        c_int_p, c_int_p, c_int_p,
        c_double_p, c_int_p, c_int_p,
        c_double_p, c_double_p,
        c_double_p, c_double_p,
        c_double, c_double, c_double,
    ]
    lib.cm2_create.restype = c_void_p

    lib.cm2_destroy.argtypes = [c_void_p]
    lib.cm2_destroy.restype = None

    lib.cm2_forward.argtypes = [c_void_p, c_double_p, c_double_p, c_double_p, c_double_p]
    lib.cm2_forward.restype = None

    lib.cm2_backward.argtypes = [c_void_p, c_double_p, c_double_p, c_double_p, c_double_p]
    lib.cm2_backward.restype = None

    _LIB = lib
    return lib


def make_knots(n_species, K2, rc1, rc2, warp_r0):
    """Build shifted-cubic radial knots in u-space and normalization scales."""
    if warp_r0 <= 0.0:
        # u = (r / rc)^2 in [0, 1]
        r1 = np.linspace(0.55 * rc1, rc1, 4)
        a1 = (r1 / rc1) ** 2
        r2 = np.linspace(0.65 * rc2, rc2, K2) if K2 > 1 else np.array([rc2])
        a2 = (r2 / rc2) ** 2
    else:
        # u = r / (r + warp_r0)
        u_max1 = rc1 / (rc1 + warp_r0)
        u_min1 = (0.35 * rc1) / (0.35 * rc1 + warp_r0)
        a1 = np.linspace(u_min1, u_max1, 4)
        u_max2 = rc2 / (rc2 + warp_r0)
        u_min2 = (0.50 * rc2) / (0.50 * rc2 + warp_r0)
        a2 = np.linspace(u_min2, u_max2, K2) if K2 > 1 else np.array([u_max2])

    knots1 = np.tile(a1, n_species).astype(np.float64)
    scale1 = (1.0 / np.maximum(knots1 ** 3, 1e-6)).astype(np.float64)
    knots2 = a2.astype(np.float64)
    scale2 = (1.0 / np.maximum(knots2 ** 3, 1e-6)).astype(np.float64)
    return knots1, scale1, knots2, scale2


class LoupCM2GPU:
    def __init__(self, row_ptr, edge_src, edge_dst, edge_dx, atom_species, atom_frame,
                 n_frames, S, K2, C0, C1, H, knots1, scale1, knots2, scale2,
                 rc1, rc2, warp_r0):
        self.lib = get_lib()
        self.n_atoms = len(atom_species)
        self.n_edges = len(edge_src)
        self.n_frames = int(n_frames)
        self.S, self.K2, self.C0, self.C1, self.H = int(S), int(K2), int(C0), int(C1), int(H)
        self.total_params = self.lib.cm2_total_params(self.S, self.K2, self.C0, self.C1, self.H)

        row_ptr = np.ascontiguousarray(row_ptr, dtype=np.int32)
        edge_src = np.ascontiguousarray(edge_src, dtype=np.int32)
        edge_dst = np.ascontiguousarray(edge_dst, dtype=np.int32)
        edge_dx = np.ascontiguousarray(edge_dx, dtype=np.float64)
        atom_species = np.ascontiguousarray(atom_species, dtype=np.int32)
        atom_frame = np.ascontiguousarray(atom_frame, dtype=np.int32)
        knots1 = np.ascontiguousarray(knots1, dtype=np.float64)
        scale1 = np.ascontiguousarray(scale1, dtype=np.float64)
        knots2 = np.ascontiguousarray(knots2, dtype=np.float64)
        scale2 = np.ascontiguousarray(scale2, dtype=np.float64)

        self.ctx = self.lib.cm2_create(
            self.n_atoms, self.n_edges, self.n_frames,
            self.S, self.K2, self.C0, self.C1, self.H,
            row_ptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            edge_src.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            edge_dst.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            edge_dx.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            atom_species.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            atom_frame.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            knots1.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            scale1.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            knots2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            scale2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            float(rc1), float(rc2), float(warp_r0),
        )

    def __del__(self):
        if getattr(self, "ctx", None):
            self.lib.cm2_destroy(self.ctx)
            self.ctx = None

    def forward(self, theta):
        theta = np.ascontiguousarray(theta, dtype=np.float64)
        pred_E = np.empty(self.n_frames, dtype=np.float64)
        pred_F = np.empty((self.n_atoms, 3), dtype=np.float64)
        pred_V = np.empty((self.n_frames, 3, 3), dtype=np.float64)
        self.lib.cm2_forward(
            self.ctx,
            theta.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            pred_E.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            pred_F.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            pred_V.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return pred_E, pred_F, pred_V

    def backward(self, adj_E, adj_F, adj_V):
        adj_E = np.ascontiguousarray(adj_E, dtype=np.float64)
        adj_F = np.ascontiguousarray(adj_F, dtype=np.float64)
        adj_V = np.ascontiguousarray(adj_V, dtype=np.float64)
        grad = np.empty(self.total_params, dtype=np.float64)
        self.lib.cm2_backward(
            self.ctx,
            adj_E.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            adj_F.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            adj_V.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            grad.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return grad
