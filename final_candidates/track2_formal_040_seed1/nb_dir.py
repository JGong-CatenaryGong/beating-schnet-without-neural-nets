"""Nonbonded approach-direction basis: 1-4 and 1-5 pair distance x bond-angle Legendre coupling.

For unordered atom pairs (a, b) with covalent-graph hop h in {3, 4} (1-4 and 1-5
separations) and geometric distance r_ab below hop cutoff, couple Gaussians of r_ab
with Legendre P_0..2 of cos(angle x-b-c) (where c is a bonded neighbor of endpoint x)
summed symmetrically over BOTH endpoints x in {a, b} and their bonded neighbors c.

Symmetrization over endpoints and typing by unordered (species_a, species_b) pair
and neighbor species z_c guarantee exact invariance to atom permutation. Pure
distances and graph adjacency guarantee rotation/translation/reflection invariance.
"""
import math
import numpy as np
from numba import njit, prange

RCOV = np.zeros(32, dtype=np.float64)
RCOV[1] = 0.31
RCOV[6] = 0.76
RCOV[7] = 0.71
RCOV[8] = 0.66
RCOV[9] = 0.57

ELEM_TO_IDX = np.zeros(32, dtype=np.int64)
for _i, _z in enumerate((1, 6, 7, 8, 9)):
    ELEM_TO_IDX[_z] = _i

_PIDX = np.full((5, 5), -1, dtype=np.int64)
_pid = 0
for _a in range(5):
    for _b in range(_a, 5):
        _PIDX[_a, _b] = _pid
        _PIDX[_b, _a] = _pid
        _pid += 1
N_PAIR15 = 15
N_HOP = 2
N_RAD_ND = 10
N_ANG_ND = 3
ND_BLOCK = N_RAD_ND * N_ANG_ND  # 30
ND_FULL_DIM = N_HOP * N_PAIR15 * 5 * ND_BLOCK  # 2*15*5*30 = 4500

_RC_H = np.array([5.2, 6.2], dtype=np.float64)
_SIG_H = np.array([0.18, 0.26], dtype=np.float64)


@njit(parallel=True, cache=True)
def mol_nbdir_into(z_flat, pos_flat, offsets, col_map, out):
    n_mols = offsets.shape[0] - 1
    centers = np.empty(2 * N_RAD_ND, dtype=np.float64)
    for hc in range(2):
        lo = 2.0 if hc == 0 else 2.3
        hi = 4.8 if hc == 0 else 5.6
        for m in range(N_RAD_ND):
            centers[hc * N_RAD_ND + m] = lo + (hi - lo) * m / (N_RAD_ND - 1)

    for im in prange(n_mols):
        i0 = offsets[im]
        na = offsets[im + 1] - i0
        adj = np.empty((64, 16), dtype=np.int64)
        deg = np.empty(64, dtype=np.int64)
        for a in range(na):
            deg[a] = 0
        for a in range(na):
            za = z_flat[i0 + a]
            for b in range(a + 1, na):
                zb = z_flat[i0 + b]
                dx = pos_flat[i0 + a, 0] - pos_flat[i0 + b, 0]
                dy = pos_flat[i0 + a, 1] - pos_flat[i0 + b, 1]
                dz = pos_flat[i0 + a, 2] - pos_flat[i0 + b, 2]
                r2 = dx * dx + dy * dy + dz * dz
                thr = RCOV[za] + RCOV[zb] + 0.30
                if r2 < thr * thr and r2 > 1e-8:
                    adj[a, deg[a]] = b
                    deg[a] += 1
                    adj[b, deg[b]] = a
                    deg[b] += 1

        hop = np.full((64, 64), -1, dtype=np.int64)
        q = np.empty(64, dtype=np.int64)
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

        dense = np.zeros(ND_FULL_DIM, dtype=np.float64)
        for a in range(na):
            ea = ELEM_TO_IDX[z_flat[i0 + a]]
            for b in range(a + 1, na):
                h = hop[a, b]
                if h != 3 and h != 4:
                    continue
                hc = 0 if h == 3 else 1
                rc = _RC_H[hc]
                dx = pos_flat[i0 + b, 0] - pos_flat[i0 + a, 0]
                dy = pos_flat[i0 + b, 1] - pos_flat[i0 + a, 1]
                dz = pos_flat[i0 + b, 2] - pos_flat[i0 + a, 2]
                r = math.sqrt(dx * dx + dy * dy + dz * dz)
                if r >= rc or r < 1e-8:
                    continue
                # smooth taper on outer 20% of cutoff
                tcut = 0.8 * rc
                fc = 1.0 if r <= tcut else 0.5 * (math.cos(math.pi * (r - tcut) / (0.2 * rc)) + 1.0)
                ux = dx / r; uy = dy / r; uz = dz / r
                pid = _PIDX[ea, ELEM_TO_IDX[z_flat[i0 + b]]]
                sig = _SIG_H[hc]
                inv_s2 = 1.0 / (sig * sig)
                rads = np.empty(N_RAD_ND, dtype=np.float64)
                cbase = hc * N_RAD_ND
                for m in range(N_RAD_ND):
                    dr = r - centers[cbase + m]
                    rads[m] = math.exp(-0.5 * dr * dr * inv_s2) * fc

                # accumulate angular Legendre sums symmetric over endpoints (x=a,b)
                # For endpoint a: angle b-a-c has cos = dot(u, v_c) where v_c points from a to c.
                # For endpoint b: angle a-b-c has cos = dot(-u, v_c) where v_c points from b to c.
                for side in range(2):
                    x = a if side == 0 else b
                    sgn = 1.0 if side == 0 else -1.0
                    xx = pos_flat[i0 + x, 0]
                    xy = pos_flat[i0 + x, 1]
                    xz = pos_flat[i0 + x, 2]
                    for nb_i in range(deg[x]):
                        c = adj[x, nb_i]
                        if c == a or c == b:
                            continue
                        vcx = pos_flat[i0 + c, 0] - xx
                        vcy = pos_flat[i0 + c, 1] - xy
                        vcz = pos_flat[i0 + c, 2] - xz
                        rb = math.sqrt(vcx * vcx + vcy * vcy + vcz * vcz)
                        if rb < 1e-8:
                            continue
                        # smooth bond cutoff (cos taper to 2.3 A)
                        if rb >= 2.3:
                            continue
                        bc = 0.5 * (math.cos(math.pi * rb / 2.3) + 1.0)
                        cs = sgn * (ux * vcx + uy * vcy + uz * vcz) / rb
                        if cs > 1.0:
                            cs = 1.0
                        elif cs < -1.0:
                            cs = -1.0
                        l0 = 1.0
                        l1 = cs
                        l2 = 0.5 * (3.0 * cs * cs - 1.0)
                        zc_idx = ELEM_TO_IDX[z_flat[i0 + c]]
                        base = ((hc * N_PAIR15 + pid) * 5 + zc_idx) * ND_BLOCK
                        for m in range(N_RAD_ND):
                            rm = rads[m] * bc
                            dense[base + m * 3 + 0] += rm * l0
                            dense[base + m * 3 + 1] += rm * l1
                            dense[base + m * 3 + 2] += rm * l2

        for c in range(len(col_map)):
            dst = col_map[c]
            if dst >= 0:
                out[im, dst] = dense[c]


def mol_nbdir(z_flat, pos_flat, offsets, col_map, k_out):
    out = np.zeros((offsets.shape[0] - 1, k_out), dtype=np.float64)
    mol_nbdir_into(z_flat, pos_flat, offsets, col_map, out)
    return out


def pilot_std(z_flat, pos_flat, offsets, chunk=1024):
    n_mols = offsets.shape[0] - 1
    s1 = np.zeros(ND_FULL_DIM, dtype=np.float64)
    s2 = np.zeros(ND_FULL_DIM, dtype=np.float64)
    cm = np.arange(ND_FULL_DIM, dtype=np.int64)
    for st in range(0, n_mols, chunk):
        en = min(n_mols, st + chunk)
        a0, a1 = offsets[st], offsets[en]
        noff = offsets[st:en + 1] - a0
        buf = mol_nbdir(z_flat[a0:a1], pos_flat[a0:a1], noff, cm, ND_FULL_DIM)
        s1 += buf.sum(axis=0)
        s2 += np.einsum('ij,ij->j', buf, buf)
        del buf
    mu = s1 / float(n_mols)
    return np.sqrt(np.maximum(s2 / float(n_mols) - mu * mu, 0.0))
