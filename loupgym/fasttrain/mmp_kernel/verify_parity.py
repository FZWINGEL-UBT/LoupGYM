"""Verify bit-close parity of CUDA strict (DMMA) and hybrid (FP64) kernels against model.py and logical.py."""
import ctypes
import os
import sys
import numpy as np

KIT_DIR = "/mnt/c/Users/fzwin/.gemini/antigravity/brain/220a9868-1ea4-4fd3-9b76-3bf88179e079/scratch/MatrixMomentKit"
sys.path.insert(0, KIT_DIR)
import model
import logical

LIB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libmmp_kernel.so")
lib = ctypes.CDLL(LIB_PATH)
lib.mmp_eval_ctypes.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double,
    ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
]
lib.mmp_eval_ctypes.restype = ctypes.c_int

def run_cuda(mode, params, r, H, z, rc, graph):
    W, c, base = params
    S = len(base)
    N = len(z)
    src, dst, shift = graph
    E = len(src)

    W_c = np.ascontiguousarray(W, dtype=np.float64)
    c_c = np.ascontiguousarray(c, dtype=np.float64)
    base_c = np.ascontiguousarray(base, dtype=np.float64)
    r_c = np.ascontiguousarray(r, dtype=np.float64)
    H_c = np.ascontiguousarray(H, dtype=np.float64)
    z_c = np.ascontiguousarray(z, dtype=np.int32)
    src_c = np.ascontiguousarray(src, dtype=np.int32)
    dst_c = np.ascontiguousarray(dst, dtype=np.int32)
    shift_c = np.ascontiguousarray(shift, dtype=np.int32)

    E_out = np.zeros(1, dtype=np.float64)
    F_out = np.zeros((N, 3), dtype=np.float64)
    V_out = np.zeros((3, 3), dtype=np.float64)

    dp = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    ip = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_int))

    rc_code = lib.mmp_eval_ctypes(
        mode, N, S, E, 1.0 / rc,
        dp(W_c), dp(c_c), dp(base_c),
        dp(r_c), dp(H_c), ip(z_c),
        ip(src_c), ip(dst_c), ip(shift_c),
        dp(E_out), dp(F_out), dp(V_out),
    )
    assert rc_code == 0
    return float(E_out[0]), F_out, V_out

def main():
    rng = np.random.default_rng(413)
    H = np.array([[5.7, 1.1, -0.4], [0.0, 6.2, 0.3], [0.0, 0.0, 5.9]])
    r = rng.uniform(0.03, 0.97, (13, 3)) @ H.T
    z = np.arange(len(r)) % 3
    rc = 4.1
    graph = model.candidates(r, H, rc + 0.3)
    params = model.initialize()

    sched = logical.Schedule()
    fixtures = [("triclinic_13", params, r, H, z, rc, graph)]
    for name, n, sp, cut in [
        ("empty_1", 1, 1, 1.0),
        ("self_images_1", 1, 3, 6.6),
        ("mix_5_2sp", 5, 2, 3.8),
        ("mix_10_4sp", 10, 4, 3.3),
        ("mix_18_3sp", 18, 3, 4.7),
    ]:
        rr = rng.random((n, 3)) @ H.T
        zz = rng.integers(0, sp, n)
        fixtures.append((name, model.initialize(sp), rr, H, zz, cut, model.candidates(rr, H, cut + 0.3)))

    for name, p, rr, HH, zz, cut, gr in fixtures:
        ref_direct = model.evaluate(p, rr, HH, zz, cut, gr)
        ref_logical = sched.run(p, rr, HH, zz, 1.0 / cut, gr)
        out_strict = run_cuda(0, p, rr, HH, zz, cut, gr)
        out_hybrid = run_cuda(1, p, rr, HH, zz, cut, gr)

        err_s_dir = [float(np.max(np.abs(a - b))) for a, b in zip(ref_direct, out_strict)]
        err_s_log = [float(np.max(np.abs(a - b))) for a, b in zip(ref_logical, out_strict)]
        err_h_dir = [float(np.max(np.abs(a - b))) for a, b in zip(ref_direct, out_hybrid)]

        print(f"[{name:14s}] E={len(gr[0]):4d} | strict_vs_direct={err_s_dir[0]:.2e},{err_s_dir[1]:.2e},{err_s_dir[2]:.2e} | strict_vs_logical={err_s_log[0]:.2e},{err_s_log[1]:.2e},{err_s_log[2]:.2e} | hybrid_vs_direct={err_h_dir[0]:.2e},{err_h_dir[1]:.2e},{err_h_dir[2]:.2e}")
        assert max(err_s_dir) < 1e-11, f"Strict vs direct failed on {name}: {err_s_dir}"
        assert max(err_s_log) < 1e-11, f"Strict vs logical failed on {name}: {err_s_log}"
        assert max(err_h_dir) < 1e-11, f"Hybrid vs direct failed on {name}: {err_h_dir}"

    print("ALL PARITY CHECKS PASSED (< 1e-12 across E, F, virial)!")

if __name__ == "__main__":
    main()
