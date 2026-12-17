"""Native blocked SOAP optimizer (coupled betas=0.995, wd=0.0) for Loup-CM2 2D weight blocks.

Implements Shampoo/SOAP Kronecker eigenbasis preconditioning (Vyas et al. 2024) on each
2D weight matrix block (per species), with Adam in the rotated eigenbasis and zero weight decay,
matching Loup-T's proven recipe.
"""
import numpy as np


def cm2_block_slices(S, K2, C0, C1, H):
    """Return list of (start, end, shape_or_None) for every parameter block in Loup-CM2."""
    A = S * 4
    D1 = 5 * A
    M2 = K2 * (C0 + C1)
    D2_in = H + M2 * 2 + C1 * M2

    blocks = []
    p = 0

    def add_2d(count, rows, cols):
        nonlocal p
        for _ in range(count):
            sz = rows * cols
            blocks.append((p, p + sz, (rows, cols)))
            p += sz

    def add_1d(sz):
        nonlocal p
        blocks.append((p, p + sz, None))
        p += sz

    add_2d(S, H, D1)      # W1_1
    add_1d(S * H)         # b1_1
    add_2d(S, C0, H)      # W1_h0
    add_1d(S * C0)        # b1_h0
    add_2d(S, C1, H)      # W1_g1
    add_1d(S * C1)        # b1_g1
    add_2d(S, C1, A)      # Wv
    add_2d(S, C1, A)      # WQv
    add_2d(S, H, D2_in)   # W2_1
    add_1d(S * H)         # b2_1
    add_1d(S * H)         # w2_2
    add_1d(S * A)         # c_pair
    add_1d(S)             # E0
    return blocks


class BlockedSOAP:
    def __init__(self, blocks, lr=3e-3, beta1=0.95, beta2=0.995, shampoo_beta=0.995,
                 eps=1e-8, precond_freq=10, max_precond_dim=128):
        self.blocks = blocks
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.shampoo_beta = shampoo_beta
        self.eps = eps
        self.precond_freq = precond_freq
        self.max_precond_dim = max_precond_dim
        self.step_num = 0
        self.state = []

        for s, e, shape in blocks:
            sz = e - s
            if shape is None:
                self.state.append({
                    "kind": "1d",
                    "m": np.zeros(sz, dtype=np.float64),
                    "v": np.zeros(sz, dtype=np.float64),
                })
            else:
                r, c = shape
                use_L = r <= max_precond_dim
                use_R = c <= max_precond_dim
                self.state.append({
                    "kind": "2d",
                    "shape": shape,
                    "use_L": use_L,
                    "use_R": use_R,
                    "L": np.zeros((r, r), dtype=np.float64) if use_L else None,
                    "R": np.zeros((c, c), dtype=np.float64) if use_R else None,
                    "QL": np.eye(r, dtype=np.float64) if use_L else None,
                    "QR": np.eye(c, dtype=np.float64) if use_R else None,
                    "m": np.zeros(shape, dtype=np.float64),
                    "v": np.zeros(shape, dtype=np.float64),
                })

    def step(self, theta, grad, lr=None):
        self.step_num += 1
        t = self.step_num
        lr_t = self.lr if lr is None else lr
        b1, b2, sb = self.beta1, self.beta2, self.shampoo_beta
        bc1 = 1.0 - b1 ** t
        bc2 = 1.0 - b2 ** t
        do_eig = (t == 1) or (t % self.precond_freq == 0)

        for (s, e, shape), st in zip(self.blocks, self.state):
            g = grad[s:e]
            if st["kind"] == "1d":
                st["m"] = b1 * st["m"] + (1.0 - b1) * g
                st["v"] = b2 * st["v"] + (1.0 - b2) * (g * g)
                upd = (st["m"] / bc1) / (np.sqrt(st["v"] / bc2) + self.eps)
                theta[s:e] -= lr_t * upd
            else:
                G = g.reshape(shape)
                if st["use_L"]:
                    st["L"] = sb * st["L"] + (1.0 - sb) * (G @ G.T)
                if st["use_R"]:
                    st["R"] = sb * st["R"] + (1.0 - sb) * (G.T @ G)

                if do_eig:
                    if st["use_L"]:
                        _, st["QL"] = np.linalg.eigh(st["L"] + 1e-12 * np.eye(shape[0]))
                    if st["use_R"]:
                        _, st["QR"] = np.linalg.eigh(st["R"] + 1e-12 * np.eye(shape[1]))

                # Rotate gradient into eigenbasis
                G_rot = G
                if st["use_L"]:
                    G_rot = st["QL"].T @ G_rot
                if st["use_R"]:
                    G_rot = G_rot @ st["QR"]

                st["m"] = b1 * st["m"] + (1.0 - b1) * G_rot
                st["v"] = b2 * st["v"] + (1.0 - b2) * (G_rot * G_rot)
                U_rot = (st["m"] / bc1) / (np.sqrt(st["v"] / bc2) + self.eps)

                # Rotate update back
                U = U_rot
                if st["use_L"]:
                    U = st["QL"] @ U
                if st["use_R"]:
                    U = U @ st["QR"].T

                theta[s:e] -= lr_t * U.ravel()
