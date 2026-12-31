"""Global covalent-graph topological spectral invariants (NumPy float64, batched).

All matrices are symmetric with eigenvalues in [-1, 1] (or scaled to [-1,1]):
  - normalized covalent adjacency D^-1/2 A D^-1/2
  - covalent adjacency scaled by 1/4
  - heavy-atom covalent adjacency (scaled by 1/3 and degree-normalized)
  - bond-length Gaussian weighted adjacency (two bond-length centers) degree-normalized
Features are eigenvalue power sums sum(lambda^k) for k>=2 (padded zero eigenvalues
contribute 0 -> strictly permutation invariant and bounded), plus fixed quadratic
expansion of 24 core features. Pure geometry + covalent bond graph -> invariant to
atom permutation, rotation and translation.
"""
import numpy as np

MAX_ATOMS = 32
RCOV = np.zeros(32, dtype=np.float64)
RCOV[1] = 0.31
RCOV[6] = 0.76
RCOV[7] = 0.71
RCOV[8] = 0.66
RCOV[9] = 0.57

_CORE_IDX = [0, 2, 4, 6, 9, 12, 15, 17, 19, 22, 25, 28, 31, 34, 37, 40, 43, 46, 49, 52, 55, 58, 60, 61]
# 24 core features; base count:
# 15 (An k2..16) + 10 (A/4 k3..12) + 23 (heavy: 10 raw k3..12 + 13 norm k2..14) + 22 (2 weighted x 11 k2..12) = 70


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

    diff = P[:, :, None, :] - P[:, None, :, :]
    R = np.sqrt(np.sum(diff * diff, axis=-1))
    R_safe = np.maximum(R, 1e-3)
    idx = np.arange(MAX_ATOMS)
    eye = np.eye(MAX_ATOMS)[None]
    offd = 1.0 - eye
    mask = (Z > 0).astype(np.float64)
    pair_mask = mask[:, :, None] * mask[:, None, :] * offd
    hmask = ((Z > 1) * 1.0)
    hpair = hmask[:, :, None] * hmask[:, None, :] * offd

    zrc = RCOV[Z.astype(np.int64)]
    thr = zrc[:, :, None] + zrc[:, None, :] + 0.30
    A = ((R < thr) & (R > 0.5)) * pair_mask

    feats = []
    # 1. Normalized covalent adjacency power sums k=2..16 (15)
    An = _norm_sym(A)
    eig = np.linalg.eigvalsh(An)
    for k in range(2, 17):
        feats.append(np.sum(eig ** k, axis=1) * 0.1)
    # -> 15

    # 2. Raw covalent adjacency / 4 power sums k=3..12 (10)
    eigA = np.linalg.eigvalsh(A * 0.25)
    for k in range(3, 13):
        feats.append(np.sum(eigA ** k, axis=1) * 2.0)
    # -> 25

    # 3. Heavy-atom adjacency: raw /3 k=3..12 (10) + normalized k=2..14 (13) = 23
    Ah = A * hpair
    eigAh = np.linalg.eigvalsh(Ah * (1.0 / 3.0))
    for k in range(3, 13):
        feats.append(np.sum(eigAh ** k, axis=1) * 2.0)
    Anh = _norm_sym(Ah)
    eighn = np.linalg.eigvalsh(Anh)
    for k in range(2, 15):
        feats.append(np.sum(eighn ** k, axis=1) * 0.1)
    # -> 48

    # 4. Bond-length weighted adjacency normalized power sums k=2..12 (11 each = 22)
    for mu in (1.32, 1.50):
        W = np.exp(-0.5 * ((R_safe - mu) / 0.075) ** 2) * A
        Wn = _norm_sym(W)
        eigW = np.linalg.eigvalsh(Wn)
        for k in range(2, 13):
            feats.append(np.sum(eigW ** k, axis=1) * 0.1)
    # -> 70

    B = np.stack(feats, axis=1)
    assert B.shape[1] == 70, B.shape
    return B


def mol_graph_spec(z_flat, pos_flat, offsets):
    n = offsets.shape[0] - 1
    nc = len(_CORE_IDX)
    out = np.empty((n, full_dim()), dtype=np.float64)
    st = 0
    chunk = 4096
    while st < n:
        en = min(n, st + chunk)
        a0, a1 = offsets[st], offsets[en]
        noff = offsets[st:en + 1] - a0
        B = _base_chunk(z_flat[a0:a1], pos_flat[a0:a1], noff)
        C = B[:, _CORE_IDX]
        cols = [B, C]
        prods = []
        for i in range(C.shape[1]):
            for j in range(i, C.shape[1]):
                prods.append(C[:, i] * C[:, j])
        out[st:en] = np.concatenate(cols + [np.stack(prods, axis=1)], axis=1)
        st = en
    return out


def mol_graph_spec_into(z_flat, pos_flat, offsets, col_map, out):
    full = mol_graph_spec(z_flat, pos_flat, offsets)
    for c in range(len(col_map)):
        dst = col_map[c]
        if dst >= 0:
            out[:, dst] = full[:, c]


def full_dim():
    nc = len(_CORE_IDX)
    return 70 + nc + nc * (nc + 1) // 2


def pilot_std(z_flat, pos_flat, offsets, chunk=2048):
    n_mols = offsets.shape[0] - 1
    s1 = np.zeros(full_dim(), dtype=np.float64)
    s2 = np.zeros(full_dim(), dtype=np.float64)
    for st in range(0, n_mols, chunk):
        en = min(n_mols, st + chunk)
        a0, a1 = offsets[st], offsets[en]
        noff = offsets[st:en + 1] - a0
        buf = mol_graph_spec(z_flat[a0:a1], pos_flat[a0:a1], noff)
        s1 += buf.sum(axis=0)
        s2 += np.einsum('ij,ij->j', buf, buf)
    mu = s1 / float(n_mols)
    return np.sqrt(np.maximum(s2 / float(n_mols) - mu * mu, 0.0))
