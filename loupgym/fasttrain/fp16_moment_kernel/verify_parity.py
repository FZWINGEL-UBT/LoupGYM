"""Verify FP16 TC SplitWeights and FP64 Ref CUDA kernels against FP16MomentKit/model.py & robust.py."""
import ctypes
import os
import sys
import numpy as np

KIT_DIR = "/mnt/c/Users/fzwin/.gemini/antigravity/brain/220a9868-1ea4-4fd3-9b76-3bf88179e079/scratch/FP16MomentKit"
sys.path.insert(0, KIT_DIR)
import model

LIB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libfp16_moment.so")
lib = ctypes.CDLL(LIB_PATH)
lib.fp16m_eval_ctypes.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double,
    ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
]
lib.fp16m_eval_ctypes.restype = ctypes.c_int

def run_cuda(mode, W, b, r, H, z, edges, rc=4.0):
    N = len(z)
    S = len(W)
    E = len(edges)
    W_c = np.ascontiguousarray(W, dtype=np.float64)
    b_c = np.ascontiguousarray(b, dtype=np.float64)
    r_c = np.ascontiguousarray(r, dtype=np.float64)
    H_c = np.ascontiguousarray(H, dtype=np.float64)
    z_c = np.ascontiguousarray(z, dtype=np.int32)
    src_c = np.ascontiguousarray(edges[:, 0], dtype=np.int32)
    dst_c = np.ascontiguousarray(edges[:, 1], dtype=np.int32)
    shift_c = np.ascontiguousarray(edges[:, 2:], dtype=np.int32)

    E_out = np.zeros(1, dtype=np.float64)
    F_out = np.zeros((N, 3), dtype=np.float64)
    V_out = np.zeros((3, 3), dtype=np.float64)
    dp = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    ip = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_int))

    rc_code = lib.fp16m_eval_ctypes(
        mode, N, S, E, rc,
        dp(W_c), dp(b_c), dp(r_c), dp(H_c), ip(z_c),
        ip(src_c), ip(dst_c), ip(shift_c),
        dp(E_out), dp(F_out), dp(V_out),
    )
    assert rc_code == 0
    return float(E_out[0]), F_out, V_out

def main():
    # Load frozen fitted weights from FP16MomentKit if present, else untrained
    ckpt_path = os.path.join(KIT_DIR, "fitted.npz")
    if os.path.exists(ckpt_path):
        d = np.load(ckpt_path)
        W, b = d["W"], d["b"]
        print("Loaded frozen fitted.npz weights from FP16MomentKit")
    else:
        W, b = model.untrained()
        print("Using model.untrained() weights")

    f_rmses_tc = []
    for seed in range(72510, 72516):
        r, H, z = model.sto(seed=seed, noise=0.06, repeat=2)
        edges = model.graph(r, H, R=4.25)
        E_py, F_py, V_py = model.reference(W, b, r, H, z, edges)
        E_ref, F_ref, V_ref = run_cuda(1, W, b, r, H, z, edges)
        E_tc, F_tc, V_tc = run_cuda(0, W, b, r, H, z, edges)

        ref_errs = [abs(E_py - E_ref), float(np.max(np.abs(F_py - F_ref))), float(np.max(np.abs(V_py - V_ref)))]
        f_rmse_mev = float(np.sqrt(np.mean((F_py - F_tc) ** 2))) * 1000.0
        e_err_mev = abs(E_py - E_tc) / len(z) * 1000.0
        v_rmse_mev = float(np.sqrt(np.mean((V_py - V_tc) ** 2))) / len(z) * 1000.0
        f_rmses_tc.append(f_rmse_mev)

        print(f"[seed={seed}] FP64_ref_err={ref_errs[0]:.2e},{ref_errs[1]:.2e},{ref_errs[2]:.2e} | FP16_TC: |dE/N|={e_err_mev:.4f} meV/at, F_RMSE={f_rmse_mev:.4f} meV/A, V_RMSE={v_rmse_mev:.4f} meV/at")
        assert max(ref_errs) < 1e-12, f"FP64 ref failed: {ref_errs}"
        assert f_rmse_mev < 0.05, f"FP16 TC force RMSE too high: {f_rmse_mev}"

    print(f"ALL FP16 MOMENTS PARITY CHECKS PASSED! Mean FP16 TC SplitWeights F_RMSE = {np.mean(f_rmses_tc):.5f} meV/A")

if __name__ == "__main__":
    main()
