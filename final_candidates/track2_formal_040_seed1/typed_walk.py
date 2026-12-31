"""Element-typed covalent graph walk / bond-order path invariants (tw1).

For four symmetric chemical-graph operators (scaled adjacency, degree-normalized
adjacency, bond-length-excess weighted normalized adjacency, heavy-atom bond-weight
normalized adjacency), compute walk sums between element types Tr(P_a M^k P_b) for
k=2..8 and species-resolved closed-walk diagonal moments sum_{i:z_i=a}(M^k)_{ii}.
Plus fixed quadratic expansion of 24 core features. Pure distance/adjacency sums
over species -> exact permutation/rotation/translation/reflection invariance.
"""
import numpy as np

MAX_ATOMS = 32
RCOV = np.zeros(32, dtype=np.float64)
RCOV[1] = 0.31; RCOV[6] = 0.76; RCOV[7] = 0.71; RCOV[8] = 0.66; RCOV[9] = 0.57
ELEMS = np.array([1, 6, 7, 8, 9], dtype=np.float64)
_IU = np.triu_indices(5)
N_BASE = 4 * 7 * 20  # 560
_CORE_IDX = [0, 17, 34, 45, 60, 83, 105, 128, 140, 157, 174, 185, 200, 223, 245, 268, 280, 297, 314, 325, 400, 450, 510, 550]
N_CORE = len(_CORE_IDX)
FULL_DIM = N_BASE + N_CORE + N_CORE * (N_CORE + 1) // 2  # 884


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
    idx = np.arange(MAX_ATOMS)
    offd = 1.0 - np.eye(MAX_ATOMS)[None]
    pair_mask = mask[:, :, None] * mask[:, None, :] * offd

    diff = P[:, :, None, :] - P[:, None, :, :]
    R = np.sqrt(np.sum(diff * diff, axis=-1))
    zrc = RCOV[Z.astype(np.int64)]
    thr = zrc[:, :, None] + zrc[:, None, :] + 0.30
    A = ((R < thr) & (R > 0.5)) * pair_mask

    # bond-length excess relative to covalent single-bond radius sum -> bond order proxy
    dr = R - (zrc[:, :, None] + zrc[:, None, :])
    wb = A * np.clip(np.exp(-dr / 0.22), 0.2, 3.5)

    mats = [
        A * 0.5,
        _norm_sym(A) * 0.2,
        _norm_sym(wb) * 0.2,
        _norm_sym(wb * (hmask[:, :, None] * hmask[:, None, :])) * 0.2,
    ]

    O = (np.abs(Z[:, :, None] - ELEMS[None, None, :]) < 0.5).astype(np.float64)  # (n,32,5)
    OT = np.ascontiguousarray(O.transpose(0, 2, 1))

    feats = []
    for M in mats:
        Mp = M @ M  # k = 2
        for k in range(2, 9):
            Tab = OT @ (Mp @ O)  # (n,5,5), symmetric
            tvals = Tab[:, _IU[0], _IU[1]]  # 15
            dg = np.diagonal(Mp, axis1=1, axis2=2)  # (n,32)
            cl = (OT @ dg[:, :, None])[:, :, 0]  # 5 closed-walk moments per species
            feats.append(np.concatenate([tvals * 0.2, cl * 0.2], axis=1))
            if k < 8:
                Mp = Mp @ M

    B = np.concatenate(feats, axis=1)
    assert B.shape[1] == N_BASE, B.shape
    return B


def mol_typed_walk(z_flat, pos_flat, offsets):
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


def mol_typed_walk_into(z_flat, pos_flat, offsets, col_map, out):
    full = mol_typed_walk(z_flat, pos_flat, offsets)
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
        buf = mol_typed_walk(z_flat[a0:a1], pos_flat[a0:a1], noff)
        s1 += buf.sum(axis=0)
        s2 += np.einsum('ij,ij->j', buf, buf)
    mu = s1 / float(n_mols)
    return np.sqrt(np.maximum(s2 / float(n_mols) - mu * mu, 0.0))
