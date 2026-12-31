"""Compact global spectral and geometric moment invariants (NumPy float64, batched).

Features are permutation-invariant eigenvalue power sums sum(lambda^k), k>=1 (padded
zero eigenvalues contribute 0), radius-of-gyration tensor invariants and pairwise
distance moments. Strictly invariant to atom permutation, rotation and translation.
Columns are scaled by fixed mathematical constants so all base features are O(1).
"""
import numpy as np

MAX_ATOMS = 32
_CORE_IDX = [0, 1, 2, 4, 7, 9, 11, 13, 14, 16, 19, 20, 23, 26, 29, 32, 38, 44, 50, 55, 60, 68, 72, 73]
# 24 core features -> full dim = 75 + 24 + 300 = 399


def _base_chunk(z_flat, pos_flat, offsets):
    n = offsets.shape[0] - 1
    Z = np.zeros((n, MAX_ATOMS), dtype=np.float64)
    P = np.zeros((n, MAX_ATOMS, 3), dtype=np.float64)
    mask = np.zeros((n, MAX_ATOMS), dtype=np.float64)
    hmask = np.zeros((n, MAX_ATOMS), dtype=np.float64)
    for im in range(n):
        s, e = offsets[im], offsets[im + 1]
        na = e - s
        Z[im, :na] = z_flat[s:e]
        P[im, :na] = pos_flat[s:e]
        mask[im, :na] = 1.0
        hmask[im, :na] = (z_flat[s:e] != 1)

    diff = P[:, :, None, :] - P[:, None, :, :]
    R = np.sqrt(np.sum(diff * diff, axis=-1))
    R_safe = np.maximum(R, 1e-3)
    idx = np.arange(MAX_ATOMS)

    eye_mask = 1.0 - np.eye(MAX_ATOMS)[None]
    pair_mask = mask[:, :, None] * mask[:, None, :] * eye_mask

    feats = []

    # 0..7: full Coulomb power sums k=1..6 (8 -> 6 features) + eig max, eig min = 8 features
    C = (Z[:, :, None] * Z[:, None, :]) / R_safe * pair_mask * 0.025
    C[:, idx, idx] = 0.5 * (Z ** 2.4) * 0.025
    eigC = np.linalg.eigvalsh(C)
    c_sc = [1.0, 1.0, 0.1, 0.01, 0.002, 0.0003]
    for k in range(1, 7):
        feats.append(np.sum(eigC ** k, axis=1) * c_sc[k - 1])
    feats.append(eigC[:, -1])
    feats.append(eigC[:, 0])
    # total so far = 8

    # 8..15: heavy Coulomb power sums k=1..6 + eig max, min = 8 features
    Zh = Z * hmask
    Ch = (Zh[:, :, None] * Zh[:, None, :]) / R_safe * (hmask[:, :, None] * hmask[:, None, :] * eye_mask) * 0.03
    Ch[:, idx, idx] = 0.5 * (Zh ** 2.4) * 0.03
    eigCh = np.linalg.eigvalsh(Ch)
    for k in range(1, 7):
        feats.append(np.sum(eigCh ** k, axis=1) * c_sc[k - 1])
    feats.append(eigCh[:, -1])
    feats.append(eigCh[:, 0])
    # total so far = 16

    # 16..42: normalized Gaussian adjacency traces k=2..10 at 3 widths = 27 features (eigenvalues in [-1,1])
    for s in (1.6, 2.4, 3.5):
        K = np.exp(-0.5 * (R_safe / s) ** 2) * pair_mask
        ds = np.maximum(K.sum(axis=2), 1e-6)
        dinv = 1.0 / np.sqrt(ds)
        An = K * dinv[:, :, None] * dinv[:, None, :]
        eigK = np.linalg.eigvalsh(An)
        for k in range(2, 11):
            feats.append(np.sum(eigK ** k, axis=1) * 0.1)
    # total so far = 43

    # 43..66: Rg tensor invariants 3 weights x 8 = 24 features
    for w in (mask, hmask, Z * mask):
        Wsum = np.maximum(w.sum(axis=1), 1.0)
        com = np.einsum('na,nak->nk', w, P) / Wsum[:, None]
        Dc = P - com[:, None, :]
        G = np.einsum('nak,nal->nkl', Dc * w[:, :, None], Dc) / Wsum[:, None, None]
        ev = np.maximum(np.linalg.eigvalsh(G), 0.0)
        feats.extend([ev[:, 0], ev[:, 1], ev[:, 2],
                      np.sqrt(ev[:, 0]), np.sqrt(ev[:, 1]), np.sqrt(ev[:, 2]),
                      (ev[:, 2] - ev[:, 0]) / (ev[:, 2] + 1e-6),
                      (ev[:, 0] * ev[:, 1] * ev[:, 2]) ** (1.0 / 3.0)])
    # total so far = 67

    # 67..74: pairwise distance moments (4) + 2 exp sums (2) + atom counts scaled (2) = 8 features
    inv_m = 1.0 / np.maximum(pair_mask.sum(axis=(1, 2)), 1.0)
    r_mean = (R * pair_mask).sum(axis=(1, 2)) * inv_m
    r_c = (R - r_mean[:, None, None]) * pair_mask
    r_m2 = (r_c ** 2).sum(axis=(1, 2)) * inv_m
    r_m3 = (r_c ** 3).sum(axis=(1, 2)) * inv_m
    r_m4 = (r_c ** 4).sum(axis=(1, 2)) * inv_m
    feats.extend([r_mean * 0.2, np.sqrt(np.maximum(r_m2, 0)) * 0.2,
                  (r_m3 / (r_m2 + 1e-6) ** 1.5) * 0.2, (r_m4 / (r_m2 + 1e-6) ** 2) * 0.1])
    for a in (2.0, 6.0):
        feats.append((np.exp(-0.5 * (R_safe * R_safe) / a) * pair_mask).sum(axis=(1, 2)) * 0.1)
    feats.append(hmask.sum(axis=1) * 0.1)
    feats.append(mask.sum(axis=1) * 0.05)

    B = np.stack(feats, axis=1)
    assert B.shape[1] == 75, B.shape
    return B


def mol_glob_spec(z_flat, pos_flat, offsets):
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


def full_dim():
    nc = len(_CORE_IDX)
    return 75 + nc + nc * (nc + 1) // 2


def pilot_std(z_flat, pos_flat, offsets, chunk=2048):
    n_mols = offsets.shape[0] - 1
    s1 = np.zeros(full_dim(), dtype=np.float64)
    s2 = np.zeros(full_dim(), dtype=np.float64)
    for st in range(0, n_mols, chunk):
        en = min(n_mols, st + chunk)
        a0, a1 = offsets[st], offsets[en]
        noff = offsets[st:en + 1] - a0
        buf = mol_glob_spec(z_flat[a0:a1], pos_flat[a0:a1], noff)
        s1 += buf.sum(axis=0)
        s2 += np.einsum('ij,ij->j', buf, buf)
    mu = s1 / float(n_mols)
    return np.sqrt(np.maximum(s2 / float(n_mols) - mu * mu, 0.0))


def mol_glob_spec_into(z_flat, pos_flat, offsets, col_map, out):
    full = mol_glob_spec(z_flat, pos_flat, offsets)
    for c in range(len(col_map)):
        dst = col_map[c]
        if dst >= 0:
            out[:, dst] = full[:, c]
