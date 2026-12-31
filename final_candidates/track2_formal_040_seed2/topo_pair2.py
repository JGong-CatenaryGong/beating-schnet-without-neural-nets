"""Ring-context-stratified topological-hop all-pairs radial basis (tp2).

Extends topo_pair by splitting each topological hop class h in {2, 3, 4, >=5} into
two ring contexts:
  ctx=0: both endpoints are ring atoms (lie on a simple cycle of the covalent graph)
  ctx=1: at least one endpoint is acyclic (not on a ring)
Radial grids/sigmas/cutoffs identical to topo_pair (hc0: 1.30..3.50 sigma 0.15 rc 4.5;
hc1: 1.90..5.40 sigma 0.22 rc 6.0; hc2: 2.30..6.60 sigma 0.28 rc 7.2;
hc3: 2.80..8.00 sigma 0.34 rc 8.5), 16 Gaussians per type x 15 element pairs x 4 hops
x 2 ring contexts = 120 types x 16 = 1920 full dim.
Strictly invariant to permutation, rotation, translation and reflection.
"""
import math
import numpy as np
from numba import njit, prange

ELEM_TO_IDX = np.zeros(32, dtype=np.int64)
for _i, _z in enumerate((1, 6, 7, 8, 9)):
    ELEM_TO_IDX[_z] = _i

RCOV = np.zeros(32, dtype=np.float64)
RCOV[1] = 0.31
RCOV[6] = 0.76
RCOV[7] = 0.71
RCOV[8] = 0.66
RCOV[9] = 0.57

_PIDX = np.full((5, 5), -1, dtype=np.int64)
_pid = 0
for _a in range(5):
    for _b in range(_a, 5):
        _PIDX[_a, _b] = _pid
        _PIDX[_b, _a] = _pid
        _pid += 1

N_PAIR15 = 15
N_HOP = 4
N_CTX = 2
N_RAD_TP2 = 16
TP2_BLOCK = N_RAD_TP2
TP2_FULL_DIM = N_CTX * N_HOP * N_PAIR15 * N_RAD_TP2  # 1920

_RC_H = np.array([4.5, 6.0, 7.2, 8.5], dtype=np.float64)
_SIG_H = np.array([0.15, 0.22, 0.28, 0.34], dtype=np.float64)


@njit(inline="always")
def _hop_class(h):
    if h == 2:
        return 0
    elif h == 3:
        return 1
    elif h == 4:
        return 2
    return 3


@njit(parallel=True, cache=True)
def mol_topopair2_into(z_flat, pos_flat, offsets, col_map, out):
    n_mols = offsets.shape[0] - 1
    centers = np.empty(4 * N_RAD_TP2, dtype=np.float64)
    for hc in range(4):
        lo = 0.0
        hi = 0.0
        if hc == 0:
            lo = 1.30; hi = 3.50
        elif hc == 1:
            lo = 1.90; hi = 5.40
        elif hc == 2:
            lo = 2.30; hi = 6.60
        else:
            lo = 2.80; hi = 8.00
        for m in range(N_RAD_TP2):
            centers[hc * N_RAD_TP2 + m] = lo + (hi - lo) * m / (N_RAD_TP2 - 1)

    for im in prange(n_mols):
        i0 = offsets[im]
        na = offsets[im + 1] - i0
        adj = np.empty((64, 16), dtype=np.int64)
        deg = np.empty(64, dtype=np.int64)
        for a in range(na):
            deg[a] = 0
        for a in range(na):
            za = z_flat[i0 + a]
            xa = pos_flat[i0 + a, 0]; ya = pos_flat[i0 + a, 1]; za_p = pos_flat[i0 + a, 2]
            for b in range(a + 1, na):
                zb = z_flat[i0 + b]
                dx = pos_flat[i0 + b, 0] - xa
                dy = pos_flat[i0 + b, 1] - ya
                dz = pos_flat[i0 + b, 2] - za_p
                r2 = dx * dx + dy * dy + dz * dz
                thr = RCOV[za] + RCOV[zb] + 0.30
                if r2 < thr * thr and r2 > 1e-8:
                    adj[a, deg[a]] = b; deg[a] += 1
                    adj[b, deg[b]] = a; deg[b] += 1

        # ring atom membership: deg >= 2 and two neighbors connected when excluding i
        is_ring = np.zeros(64, dtype=np.bool_)
        vis = np.zeros(64, dtype=np.int64)
        q = np.empty(64, dtype=np.int64)
        for i in range(na):
            if deg[i] < 2:
                is_ring[i] = False
                continue
            on_ring = False
            # Multi-source BFS from all neighbors except target, avoiding vertex i:
            # i lies on a simple cycle iff some neighbor target is reachable from
            # the remaining neighbors of i in G - {i} (independent of neighbor order).
            for tj in range(deg[i]):
                if on_ring:
                    break
                target = adj[i, tj]
                for a in range(na):
                    vis[a] = 0
                qs = 0; qe = 0
                for nj in range(deg[i]):
                    if nj == tj:
                        continue
                    u0 = adj[i, nj]
                    if vis[u0] == 0:
                        vis[u0] = 1
                        q[qe] = u0; qe += 1
                found = False
                while qs < qe:
                    u = q[qs]; qs += 1
                    if u == target:
                        found = True
                        break
                    for nb_i in range(deg[u]):
                        v = adj[u, nb_i]
                        if v != i and vis[v] == 0:
                            vis[v] = 1
                            q[qe] = v; qe += 1
                if found:
                    on_ring = True
            is_ring[i] = on_ring

        # all-pairs hop BFS
        hop = np.full((64, 64), -1, dtype=np.int64)
        for src in range(na):
            hop[src, src] = 0
            qs = 0; qe = 0
            q[qe] = src; qe += 1
            while qs < qe:
                u = q[qs]; qs += 1
                hu = hop[src, u]
                for nb_i in range(deg[u]):
                    v = adj[u, nb_i]
                    if hop[src, v] < 0:
                        hop[src, v] = hu + 1
                        q[qe] = v; qe += 1

        dense = np.zeros(TP2_FULL_DIM, dtype=np.float64)
        for a in range(na):
            ea = ELEM_TO_IDX[z_flat[i0 + a]]
            for b in range(a + 1, na):
                h = hop[a, b]
                if h < 2:
                    continue
                hc = _hop_class(h)
                rc = _RC_H[hc]
                dx = pos_flat[i0 + a, 0] - pos_flat[i0 + b, 0]
                dy = pos_flat[i0 + a, 1] - pos_flat[i0 + b, 1]
                dz = pos_flat[i0 + a, 2] - pos_flat[i0 + b, 2]
                r = math.sqrt(dx * dx + dy * dy + dz * dz)
                if r >= rc:
                    continue
                tcut = 0.75 * rc
                if r <= tcut:
                    fc = 1.0
                else:
                    fc = 0.5 * (math.cos(math.pi * (r - tcut) / (0.25 * rc)) + 1.0)
                ctx = 0 if (is_ring[a] and is_ring[b]) else 1
                pid = _PIDX[ea, ELEM_TO_IDX[z_flat[i0 + b]]]
                sig = _SIG_H[hc]
                inv_s2 = 1.0 / (sig * sig)
                base = ((ctx * N_HOP + hc) * N_PAIR15 + pid) * N_RAD_TP2
                cbase = hc * N_RAD_TP2
                for m in range(N_RAD_TP2):
                    dr = r - centers[cbase + m]
                    dense[base + m] += math.exp(-0.5 * dr * dr * inv_s2) * fc
        for c in range(len(col_map)):
            dst = col_map[c]
            if dst >= 0:
                out[im, dst] = dense[c]


def mol_topopair2(z_flat, pos_flat, offsets, col_map, k_out):
    out = np.zeros((offsets.shape[0] - 1, k_out), dtype=np.float64)
    mol_topopair2_into(z_flat, pos_flat, offsets, col_map, out)
    return out


def pilot_std(z_flat, pos_flat, offsets, chunk=1024):
    n_mols = offsets.shape[0] - 1
    s1 = np.zeros(TP2_FULL_DIM, dtype=np.float64)
    s2 = np.zeros(TP2_FULL_DIM, dtype=np.float64)
    cm = np.arange(TP2_FULL_DIM, dtype=np.int64)
    for st in range(0, n_mols, chunk):
        en = min(n_mols, st + chunk)
        a0, a1 = offsets[st], offsets[en]
        noff = offsets[st:en + 1] - a0
        buf = mol_topopair2(z_flat[a0:a1], pos_flat[a0:a1], noff, cm, TP2_FULL_DIM)
        s1 += buf.sum(axis=0)
        s2 += np.einsum('ij,ij->j', buf, buf)
        del buf
    mu = s1 / float(n_mols)
    return np.sqrt(np.maximum(s2 / float(n_mols) - mu * mu, 0.0))
