"""Alternative heavy-skeleton / bond-order Gaussian walk basis (twa) for interleaving.

Complements tw1 (which used H-inclusive A*0.5, monotonic exp bond weights, k=2..8).
Operators (4 matrices, k=2..9 -> 8 powers):
  1) M0 = Ah * 0.4 : heavy-atom ONLY unweighted covalent adjacency (no H-bounce walks)
  2) M1 = _norm_sym(A * exp(-0.5*(dr/0.15)^2)) * 0.2 : Gaussian single-bond-centered
     radial weight adjacency (suppresses short double bonds differently from exp slope)
  3) M2 = _norm_sym(A * exp(-dr/0.35)) * 0.2 : broader monotonic bond-order weight
  4) M3 = Ah * exp(-dr/0.30) * 0.15 : unnormalized heavy-atom bond-weighted walks
For each k compute 15 element-pair walk sums Tr(P_a M^k P_b) and 5 species diagonal
moments -> 20*8 = 160 per matrix * 4 = 640 base + quadratic 24 core (324) = 964 full.
"""
import numpy as np

MAX_ATOMS = 32
RCOV = np.zeros(32, dtype=np.float64)
RCOV[1] = 0.31; RCOV[6] = 0.76; RCOV[7] = 0.71; RCOV[8] = 0.66; RCOV[9] = 0.57
ELEMS = np.array([1, 6, 7, 8, 9], dtype=np.float64)
_IU = np.triu_indices(5)
N_BASE = 640
_CORE_IDX = np.array([0, 7, 15, 22, 30, 41, 60, 80, 100, 120, 160, 180, 220, 240, 280, 320, 380, 420, 480, 520, 580, 620, 635, 639], dtype=np.int64)
N_CORE = 24
FULL_DIM = N_BASE + N_CORE + N_CORE * (N_CORE + 1) // 2  # 964


def _norm_sym(M):
    ds = np.maximum(M.sum(axis=2), 1e-6)
    dinv = 1.0 / np.sqrt(ds)
    return M * dinv[:, :, None] * dinv[:, None, :]


def _base_chunk(z_flat, pos_flat, offsets):
    n = offsets.shape[0] - 1
    Z = np.zeros((n, MAX_ATOMS), dtype=np.float64)
    P = np.zeros((n, MAX_ATOMS, 3), dtype=np.float64)
    for im in range(n):
        s, e = offsets[im], offsets[im + 1]
        na = e - s
        Z[im, :na] = z_flat[s:e]
        P[im, :na] = pos_flat[s:e]

    mask = (Z > 0).astype(np.float64)
    hmask = (Z > 1).astype(np.float64)
    pair_mask = mask[:, :, None] * mask[:, None, :] * (1.0 - np.eye(MAX_ATOMS)[None])
    hpair = hmask[:, :, None] * hmask[:, None, :] * (1.0 - np.eye(MAX_ATOMS)[None])
    diff = P[:, :, None, :] - P[:, None, :, :]
    R = np.sqrt(np.sum(diff * diff, axis=-1))
    zrc = RCOV[Z.astype(np.int64)]
    thr = zrc[:, :, None] + zrc[:, None, :] + 0.30
    A = ((R < thr) & (R > 0.5)) * pair_mask
    dr = R - (zrc[:, :, None] + zrc[:, None, :])
    Ah = A * hpair

    mats = [
        Ah * 0.4,
        _norm_sym(A * np.exp(-0.5 * (dr / 0.15) ** 2)) * 0.2,
        _norm_sym(A * np.exp(-dr / 0.35)) * 0.2,
        Ah * np.exp(-dr / 0.30) * 0.15,
    ]
    O = (np.abs(Z[:, :, None] - ELEMS[None, None, :]) < 0.5).astype(np.float64)
    OT = np.ascontiguousarray(O.transpose(0, 2, 1))

    feats = []
    for M in mats:
        Mp = M @ M
        for k in range(2, 10):
            Tab = OT @ (Mp @ O)
            tvals = Tab[:, _IU[0], _IU[1]]
            dg = np.diagonal(Mp, axis1=1, axis2=2)
            cl = (OT @ dg[:, :, None])[:, :, 0]
            feats.append(np.concatenate([tvals * 0.2, cl * 0.2], axis=1))
            if k < 9:
                Mp = Mp @ M
    B = np.concatenate(feats, axis=1)
    assert B.shape[1] == N_BASE, B.shape
    return B


def mol_tw_alt(z_flat, pos_flat, offsets):
    n = offsets.shape[0] - 1
    out = np.empty((n, FULL_DIM), dtype=np.float64)
    st = 0
    chunk = 1024
    while st < n:
        en = min(n, st + chunk)
        a0, a1 = offsets[st], offsets[en]
        noff = offsets[st:en + 1] - a0
        B = _base_chunk(z_flat[a0:a1], pos_flat[a0:a1], noff)
        C = B[:, _CORE_IDX]
        prods = [C[:, i] * C[:, j] for i in range(N_CORE) for j in range(i, N_CORE)]
        out[st:en] = np.concatenate([B, C, np.stack(prods, axis=1)], axis=1)
        st = en
    return out


def full_dim():
    return FULL_DIM


def mol_tw_alt_into(z_flat, pos_flat, offsets, col_map, out):
    full = mol_tw_alt(z_flat, pos_flat, offsets)
    for c in range(len(col_map)):
        dst = col_map[c]
        if dst >= 0:
            out[:, dst] = full[:, c]


def pilot_std(z_flat, pos_flat, offsets, chunk=2048):
    n_mols = offsets.shape[0] - 1
    s1 = np.zeros(FULL_DIM, dtype=np.float64)
    s2 = np.zeros(FULL_DIM, dtype=np.float64)
    for st in range(0, n_mols, chunk):
        en = min(n_mols, st + chunk)
        a0, a1 = offsets[st], offsets[en]
        noff = offsets[st:en + 1] - a0
        buf = mol_tw_alt(z_flat[a0:a1], pos_flat[a0:a1], noff)
        s1 += buf.sum(axis=0)
        s2 += np.einsum('ij,ij->j', buf, buf)
    mu = s1 / float(n_mols)
    return np.sqrt(np.maximum(s2 / float(n_mols) - mu * mu, 0.0))
