"""Topological graph-distance resolved non-local pair features for Batch 4 screening."""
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

RCOV = np.zeros(32, dtype=np.float64)
RCOV[1] = 0.31
RCOV[6] = 0.76
RCOV[7] = 0.71
RCOV[8] = 0.66
RCOV[9] = 0.57


@njit(parallel=True, cache=True)
def topo_pair_feats(z_flat, pos_flat, offsets):
    """720-col topological pair descriptor:
    - d_graph==1: 15 x 8 Gaussians on r in [0.65,1.95], sig 0.065, cutoff 2.05 (120)
    - d_graph==2: 15 x 10 Gaussians on r in [1.50,3.40], sig 0.10, cutoff 3.60 (150)
    - d_graph==3: 15 x 10 Gaussians on r in [1.90,4.50], sig 0.13, cutoff 4.80 (150)
    - d_graph>=4: 15 x 16 Gaussians on r in [2.60,8.00], sig 0.16, cutoff 8.40 (240)
    - 15 x 4 topological pair counts * 0.25 (60)
    Total = 720.
    """
    n_mol = offsets.shape[0] - 1
    n1 = 8
    n2 = 10
    n3 = 10
    n4 = 16
    blk = n1 + n2 + n3 + n4  # 44
    d_per_t = 15 * blk
    out = np.zeros((n_mol, d_per_t + 60), dtype=np.float64)
    rc1 = 2.05
    rc2 = 3.60
    rc3 = 4.80
    rc4 = 8.40
    for m in prange(n_mol):
        s = offsets[m]
        e = offsets[m + 1]
        nat = e - s
        dmat = np.empty((nat, nat), dtype=np.float64)
        adj = np.empty((nat, nat), dtype=np.uint8)
        dist = np.empty((nat, nat), dtype=np.int32)
        for a in range(nat):
            za = z_flat[s + a]
            for b in range(a, nat):
                zb = z_flat[s + b]
                dx = pos_flat[s + a, 0] - pos_flat[s + b, 0]
                dy = pos_flat[s + a, 1] - pos_flat[s + b, 1]
                dz = pos_flat[s + a, 2] - pos_flat[s + b, 2]
                r = np.sqrt(dx * dx + dy * dy + dz * dz)
                dmat[a, b] = r
                dmat[b, a] = r
                is_bond = 0
                if a != b and r < 1.22 * (RCOV[za] + RCOV[zb]):
                    is_bond = 1
                adj[a, b] = is_bond
                adj[b, a] = is_bond
                dist[a, b] = 0 if a == b else (1 if is_bond else 100)
                dist[b, a] = 0 if a == b else (1 if is_bond else 100)
        # Floyd-Warshall for shortest path hop count
        for k in range(nat):
            for i in range(nat):
                dik = dist[i, k]
                if dik > 6:
                    continue
                for j in range(nat):
                    dkj = dist[k, j]
                    if dkj > 6:
                        continue
                    nd = dik + dkj
                    if nd < dist[i, j]:
                        dist[i, j] = nd
        for i in range(nat):
            zi = ZMAP_LOCAL[z_flat[s + i]]
            for j in range(i + 1, nat):
                r = dmat[i, j]
                dij = dist[i, j]
                if dij == 1:
                    tb = 0
                    rc = rc1
                    c_start = 0.65
                    c_end = 1.95
                    nc = n1
                    sig = 0.065
                    r_off = 0
                elif dij == 2:
                    tb = 1
                    rc = rc2
                    c_start = 1.50
                    c_end = 3.40
                    nc = n2
                    sig = 0.10
                    r_off = n1
                elif dij == 3:
                    tb = 2
                    rc = rc3
                    c_start = 1.90
                    c_end = 4.50
                    nc = n3
                    sig = 0.13
                    r_off = n1 + n2
                else:
                    tb = 3
                    rc = rc4
                    c_start = 2.60
                    c_end = 8.00
                    nc = n4
                    sig = 0.16
                    r_off = n1 + n2 + n3
                zj = ZMAP_LOCAL[z_flat[s + j]]
                ch = PAIR_IDX_LOCAL[zi, zj]
                out[m, d_per_t + tb * 15 + ch] += 0.25
                if r >= rc:
                    continue
                fc = 0.5 * (np.cos(np.pi * r / rc) + 1.0)
                base = ch * blk + r_off
                for k in range(nc):
                    cen = c_start + (c_end - c_start) * k / (nc - 1)
                    dd = (r - cen) / sig
                    if dd > -4.0 and dd < 4.0:
                        out[m, base + k] += np.exp(-0.5 * dd * dd) * fc
    return out
