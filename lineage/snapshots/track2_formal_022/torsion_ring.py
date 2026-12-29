"""Outer-bond radial + canonical angle + dihedral 4-body torsion features.

Canonical species orientation: for asymmetric quadruplet types (code < rev_code),
distinguish side 1 (i-j) and side 2 (k-l) outer bond lengths and bond angles;
for self-reverse types (code == rev_code), use strictly symmetric functions so
atom-index ordering never affects features.
"""
import math
import numpy as np
from numba import njit, prange

ELEM_TO_IDX = np.zeros(32, dtype=np.int64)
for _i, _z in enumerate((1, 6, 7, 8, 9)):
    ELEM_TO_IDX[_z] = _i

_CODE_TO_TYPE = np.full(625, -1, dtype=np.int64)
IS_SYM = np.zeros(325, dtype=np.bool_)
_tid = 0
for _a in range(5):
    for _b in range(5):
        for _c in range(5):
            for _d in range(5):
                _code = _a * 125 + _b * 25 + _c * 5 + _d
                _rev = _d * 125 + _c * 25 + _b * 5 + _a
                if _code <= _rev:
                    _CODE_TO_TYPE[_code] = _tid
                    _CODE_TO_TYPE[_rev] = _tid
                    if _code == _rev:
                        IS_SYM[_tid] = True
                    _tid += 1
N_TOR_TYPES = _tid  # 325

RCOV = np.empty(32, dtype=np.float64)
RCOV[1] = 0.31
RCOV[6] = 0.76
RCOV[7] = 0.71
RCOV[8] = 0.66
RCOV[9] = 0.57

@njit(inline="always")
def _bond_thr(za, zb):
    return RCOV[za] + RCOV[zb] + 0.30


N_RAD_T = 3
N_M_T = 5
N_ANG_T = 12
TOR_BLOCK = N_RAD_T * N_M_T * N_ANG_T  # 180
TOR_FULL_DIM = N_TOR_TYPES * TOR_BLOCK  # 58500


@njit(inline="always")
def _flat_or_cos(r, rc, flat):
    if flat > 0.0:
        if r < flat:
            return 1.0
        return 0.5 * (math.cos(math.pi * (r - flat) / (rc - flat)) + 1.0)
    return 0.5 * (math.cos(r * math.pi / rc) + 1.0)


@njit(parallel=True, cache=True)
def mol_torsion_ring_into(z_flat, pos_flat, offsets, col_map, out, rc_c, rc_n, flat_c, flat_n):
    n_mols = offsets.shape[0] - 1
    r_centers = np.empty(3, dtype=np.float64)
    r_centers[0] = 1.25
    r_centers[1] = 1.39
    r_centers[2] = 1.53
    inv_sig2 = 1.0 / (0.10 * 0.10)

    for im in prange(n_mols):
        rws = np.empty(3, dtype=np.float64)
        tms = np.empty(5, dtype=np.float64)
        fs = np.empty(12, dtype=np.float64)
        nb_j = np.empty(32, dtype=np.int64)
        nb_k = np.empty(32, dtype=np.int64)
        i0 = offsets[im]
        na = offsets[im + 1] - i0
        adj = np.zeros((na, 8), dtype=np.int64)
        ndeg = np.zeros(na, dtype=np.int64)
        for a in range(na):
            za = z_flat[i0 + a]
            if za == 1:
                continue
            deg = 0
            for b in range(na):
                if b == a or z_flat[i0 + b] == 1:
                    continue
                ddx = pos_flat[i0 + a, 0] - pos_flat[i0 + b, 0]
                ddy = pos_flat[i0 + a, 1] - pos_flat[i0 + b, 1]
                ddz = pos_flat[i0 + a, 2] - pos_flat[i0 + b, 2]
                r2 = ddx * ddx + ddy * ddy + ddz * ddz
                th = _bond_thr(za, z_flat[i0 + b])
                if r2 < th * th and deg < 8:
                    adj[a, deg] = b
                    deg += 1
            ndeg[a] = deg
        q_at = np.empty(64, dtype=np.int64)
        q_ds = np.empty(64, dtype=np.int64)
        stamp = np.zeros(na, dtype=np.int64)
        st_id = 0
        for j in range(na):
            zj_raw = z_flat[i0 + j]
            if zj_raw == 1:
                continue
            xj = pos_flat[i0 + j, 0]
            yj = pos_flat[i0 + j, 1]
            zj_pos = pos_flat[i0 + j, 2]
            for k in range(j + 1, na):
                zk_raw = z_flat[i0 + k]
                if zk_raw == 1:
                    continue
                dxk = pos_flat[i0 + k, 0] - xj
                dyk = pos_flat[i0 + k, 1] - yj
                dzk = pos_flat[i0 + k, 2] - zj_pos
                rjk2 = dxk * dxk + dyk * dyk + dzk * dzk
                if rjk2 >= rc_c * rc_c or rjk2 < 1e-8:
                    continue
                rjk = math.sqrt(rjk2)
                # ring test: BFS from j to k on heavy-atom graph excluding edge (j,k), max path 6 bonds (ring size <=7)
                st_id += 1
                qhead = 0
                qtail = 0
                stamp[j] = st_id
                for e in range(ndeg[j]):
                    nb0 = adj[j, e]
                    if nb0 != k and stamp[nb0] != st_id:
                        stamp[nb0] = st_id
                        q_at[qtail] = nb0
                        q_ds[qtail] = 1
                        qtail += 1
                is_ring = 0
                while qhead < qtail:
                    u = q_at[qhead]
                    du = q_ds[qhead]
                    qhead += 1
                    if u == k:
                        if du <= 6:
                            is_ring = 1
                        break
                    if du >= 6:
                        continue
                    for e2 in range(ndeg[u]):
                        v = adj[u, e2]
                        if stamp[v] != st_id:
                            stamp[v] = st_id
                            q_at[qtail] = v
                            q_ds[qtail] = du + 1
                            qtail += 1
                if is_ring == 0:
                    continue
                fc_jk = _flat_or_cos(rjk, rc_c, flat_c)
                ux = dxk / rjk
                uy = dyk / rjk
                uz = dzk / rjk

                ni_j = 0
                for a in range(na):
                    if a == j or a == k:
                        continue
                    ddx = pos_flat[i0 + a, 0] - xj
                    ddy = pos_flat[i0 + a, 1] - yj
                    ddz = pos_flat[i0 + a, 2] - zj_pos
                    r2 = ddx * ddx + ddy * ddy + ddz * ddz
                    if r2 < rc_n * rc_n and r2 > 1e-8:
                        nb_j[ni_j] = a
                        ni_j += 1
                ni_k = 0
                xk = pos_flat[i0 + k, 0]
                yk = pos_flat[i0 + k, 1]
                zk_pos = pos_flat[i0 + k, 2]
                for a in range(na):
                    if a == j or a == k:
                        continue
                    ddx = pos_flat[i0 + a, 0] - xk
                    ddy = pos_flat[i0 + a, 1] - yk
                    ddz = pos_flat[i0 + a, 2] - zk_pos
                    r2 = ddx * ddx + ddy * ddy + ddz * ddz
                    if r2 < rc_n * rc_n and r2 > 1e-8:
                        nb_k[ni_k] = a
                        ni_k += 1

                szj = ELEM_TO_IDX[zj_raw]
                szk = ELEM_TO_IDX[zk_raw]
                for ir in range(3):
                    dr = rjk - r_centers[ir]
                    rws[ir] = math.exp(-0.5 * dr * dr * inv_sig2)

                for aj in range(ni_j):
                    i_loc = nb_j[aj]
                    xi = pos_flat[i0 + i_loc, 0] - xj
                    yi = pos_flat[i0 + i_loc, 1] - yj
                    zi_v = pos_flat[i0 + i_loc, 2] - zj_pos
                    rij = math.sqrt(xi * xi + yi * yi + zi_v * zi_v)
                    fc_ij = _flat_or_cos(rij, rc_n, flat_n)
                    n1x = (yi * uz - zi_v * uy) / rij
                    n1y = (zi_v * ux - xi * uz) / rij
                    n1z = (xi * uy - yi * ux) / rij
                    n1_norm = math.sqrt(n1x * n1x + n1y * n1y + n1z * n1z)
                    if n1_norm < 1e-8:
                        continue
                    a1 = (xi * ux + yi * uy + zi_v * uz) / rij
                    szi = ELEM_TO_IDX[z_flat[i0 + i_loc]]

                    for bk in range(ni_k):
                        l_loc = nb_k[bk]
                        if l_loc == i_loc:
                            continue
                        xl = pos_flat[i0 + l_loc, 0] - xk
                        yl = pos_flat[i0 + l_loc, 1] - yk
                        zl_v = pos_flat[i0 + l_loc, 2] - zk_pos
                        rkl = math.sqrt(xl * xl + yl * yl + zl_v * zl_v)
                        fc_kl = _flat_or_cos(rkl, rc_n, flat_n)
                        n2x = (uy * zl_v - uz * yl) / rkl
                        n2y = (uz * xl - ux * zl_v) / rkl
                        n2z = (ux * yl - uy * xl) / rkl
                        n2_norm = math.sqrt(n2x * n2x + n2y * n2y + n2z * n2z)
                        if n2_norm < 1e-8:
                            continue
                        cphi = (n1x * n2x + n1y * n2y + n1z * n2z) / (n1_norm * n2_norm)
                        if cphi > 1.0:
                            cphi = 1.0
                        elif cphi < -1.0:
                            cphi = -1.0
                        tms[0] = 1.0
                        tms[1] = cphi
                        tms[2] = 2.0 * cphi * cphi - 1.0
                        tms[3] = (4.0 * cphi * cphi - 3.0) * cphi
                        tms[4] = (8.0 * cphi * cphi * cphi - 4.0 * cphi) * cphi - 1.0
                        a2 = -(xl * ux + yl * uy + zl_v * uz) / rkl

                        szl = ELEM_TO_IDX[z_flat[i0 + l_loc]]
                        c_fwd = szi * 125 + szj * 25 + szk * 5 + szl
                        c_rev = szl * 125 + szk * 25 + szj * 5 + szi
                        tid = _CODE_TO_TYPE[c_fwd if c_fwd <= c_rev else c_rev]

                        if IS_SYM[tid]:
                            # symmetric functions of (r_ij, a1) and (r_kl, a2)
                            u1 = (rij - 1.32) / 0.36
                            u2 = (rkl - 1.32) / 0.36
                            if u1 > 1.3:
                                u1 = 1.3
                            elif u1 < -1.3:
                                u1 = -1.3
                            if u2 > 1.3:
                                u2 = 1.3
                            elif u2 < -1.3:
                                u2 = -1.3
                            sa = a1 + a2
                            pa = a1 * a2
                            us = u1 + u2
                            up = u1 * u2
                            uq = u1 * u1 + u2 * u2
                            fs[0] = 1.0
                            fs[1] = sa
                            fs[2] = pa
                            fs[3] = a1 * a1 + a2 * a2
                            fs[4] = us
                            fs[5] = up
                            fs[6] = uq
                            fs[7] = sa * us
                            fs[8] = sa * up
                            fs[9] = pa * us
                            fs[10] = us * uq
                            fs[11] = sa * pa
                        else:
                            if c_rev < c_fwd:
                                r1 = rkl
                                r2 = rij
                                c1 = a2
                                c2 = a1
                            else:
                                r1 = rij
                                r2 = rkl
                                c1 = a1
                                c2 = a2
                            u1 = (r1 - 1.32) / 0.36
                            u2 = (r2 - 1.32) / 0.36
                            if u1 > 1.3:
                                u1 = 1.3
                            elif u1 < -1.3:
                                u1 = -1.3
                            if u2 > 1.3:
                                u2 = 1.3
                            elif u2 < -1.3:
                                u2 = -1.3
                            fs[0] = 1.0
                            fs[1] = c1
                            fs[2] = c2
                            fs[3] = c1 * c2
                            fs[4] = u1
                            fs[5] = u2
                            fs[6] = u1 * u2
                            fs[7] = c1 * u1
                            fs[8] = c2 * u2
                            fs[9] = c2 * u1
                            fs[10] = u1 * u1
                            fs[11] = u2 * u2

                        w_base = fc_ij * fc_jk * fc_kl
                        sin_w = min(1.0, n1_norm * 1.5) * min(1.0, n2_norm * 1.5)
                        tbase = tid * TOR_BLOCK
                        idx = 0
                        for ir in range(3):
                            wr = w_base * rws[ir]
                            for im2 in range(5):
                                wt = wr * tms[im2]
                                for ia2 in range(12):
                                    dst = col_map[tbase + idx]
                                    if dst >= 0:
                                        out[im, dst] += sin_w * wt * fs[ia2]
                                    idx += 1


def mol_torsion_ring(z_flat, pos_flat, offsets, col_map, n_out, rc_c, rc_n, flat_c, flat_n):
    out = np.zeros((offsets.shape[0] - 1, n_out), dtype=np.float64)
    mol_torsion_ring_into(z_flat, pos_flat, offsets, col_map, out, rc_c, rc_n, flat_c, flat_n)
    return out
