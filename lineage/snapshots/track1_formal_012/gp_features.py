"""Global non-local pair-distance histogram, composition cross terms, and global RBF kernel features."""
from __future__ import annotations

import numpy as np
from numba import njit, prange

ZMAP_LOCAL = np.zeros(32, dtype=np.int64)
for _i, _z in enumerate([1, 6, 7, 8, 9]):
    ZMAP_LOCAL[_z] = _i

PAIR_IDX_LOCAL = np.full((5, 5), -1, dtype=np.int64)
_p = 0
for _a in range(5):
    for _b in range(_a, 5):
        PAIR_IDX_LOCAL[_a, _b] = _p
        PAIR_IDX_LOCAL[_b, _a] = _p
        _p += 1


def gp_default_params():
    return dict(
        gp_nc=36,
        gp_rmin=1.2,
        gp_rmax=7.8,
        gp_sigma=0.13,
        gp_rc=8.2,
    )


@njit(parallel=True, cache=True)
def global_pair_feats(z_flat, pos_flat, offsets, centers, sigma, rc):
    n_mol = offsets.shape[0] - 1
    nc = centers.shape[0]
    npair = 15
    out = np.zeros((n_mol, npair * nc + 15), dtype=np.float64)
    for m in prange(n_mol):
        s = offsets[m]
        e = offsets[m + 1]
        nat = e - s
        cnt = np.zeros(5, dtype=np.float64)
        for i in range(nat):
            cnt[ZMAP_LOCAL[z_flat[s + i]]] += 1.0
        for a in range(5):
            for b in range(a, 5):
                ch = PAIR_IDX_LOCAL[a, b]
                out[m, npair * nc + ch] = cnt[a] * cnt[b] * 0.25
        for i in range(nat):
            zi = ZMAP_LOCAL[z_flat[s + i]]
            for j in range(i + 1, nat):
                r = np.sqrt((pos_flat[s + i, 0] - pos_flat[s + j, 0]) ** 2 +
                            (pos_flat[s + i, 1] - pos_flat[s + j, 1]) ** 2 +
                            (pos_flat[s + i, 2] - pos_flat[s + j, 2]) ** 2)
                if r >= rc:
                    continue
                fc = 0.5 * (np.cos(np.pi * r / rc) + 1.0)
                zj = ZMAP_LOCAL[z_flat[s + j]]
                base = PAIR_IDX_LOCAL[zi, zj] * nc
                for k in range(nc):
                    d = (r - centers[k]) / sigma
                    if d > -4.0 and d < 4.0:
                        out[m, base + k] += np.exp(-0.5 * d * d) * fc
    return out


def rbf_global_feats(Gb, Cglob, sig_g):
    """RBF kernel between global fingerprint rows Gb and global landmarks Cglob."""
    x2 = np.einsum("ij,ij->i", Gb, Gb)
    c2 = np.einsum("ij,ij->i", Cglob, Cglob)
    d2 = x2[:, None] + c2[None, :] - 2.0 * (Gb @ Cglob.T)
    np.maximum(d2, 0.0, out=d2)
    d2 *= -0.5 / (float(sig_g) ** 2)
    np.exp(d2, out=d2)
    return d2
