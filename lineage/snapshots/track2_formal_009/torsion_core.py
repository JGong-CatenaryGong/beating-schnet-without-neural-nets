"""Reflection/rotation/translation/permutation invariant 4-body torsion features.

Canonicalizes endpoint ordering by species code, and uses symmetric angle
polynomials so permutation of outer neighbors never changes features.
"""
import math
import numpy as np
from numba import njit, prange

ELEM_TO_IDX = np.zeros(32, dtype=np.int64)
for _i, _z in enumerate((1, 6, 7, 8, 9)):
    ELEM_TO_IDX[_z] = _i

_CODE_TO_TYPE = np.full(625, -1, dtype=np.int64)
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
                    _tid += 1
N_TOR_TYPES = _tid  # 325
N_RAD_T = 4
N_M_T = 4
N_ANG_T = 3
TOR_BLOCK = N_RAD_T * N_M_T * N_ANG_T  # 48
TOR_FULL_DIM = N_TOR_TYPES * TOR_BLOCK  # 15600


@njit(parallel=True, cache=True)
def mol_torsion_compact_into(z_flat, pos_flat, offsets, col_map, out, rc_c, rc_n, flat_c=0.0, flat_n=0.0):
    n_mols = offsets.shape[0] - 1
    inv_rc_c = math.pi / rc_c
    inv_rc_n = math.pi / rc_n
    r_centers = np.empty(4, dtype=np.float64)
    r_centers[0] = 1.10
    r_centers[1] = 1.32
    r_centers[2] = 1.54
    r_centers[3] = 1.76
    inv_sig2 = 1.0 / (0.16 * 0.16)

    for im in prange(n_mols):
        i0 = offsets[im]
        na = offsets[im + 1] - i0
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
                if rjk < flat_c:
                    fc_jk = 1.0
                else:
                    fc_jk = 0.5 * (math.cos(math.pi * (rjk - flat_c) / (rc_c - flat_c)) + 1.0)
                ux = dxk / rjk
                uy = dyk / rjk
                uz = dzk / rjk

                nb_j = np.empty(32, dtype=np.int64)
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
                nb_k = np.empty(32, dtype=np.int64)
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
                for aj in range(ni_j):
                    i_loc = nb_j[aj]
                    xi = pos_flat[i0 + i_loc, 0] - xj
                    yi = pos_flat[i0 + i_loc, 1] - yj
                    zi_v = pos_flat[i0 + i_loc, 2] - zj_pos
                    rij = math.sqrt(xi * xi + yi * yi + zi_v * zi_v)
                    if rij < flat_n:
                        fc_ij = 1.0
                    else:
                        fc_ij = 0.5 * (math.cos(math.pi * (rij - flat_n) / (rc_n - flat_n)) + 1.0)
                    n1x = (yi * uz - zi_v * uy) / rij
                    n1y = (zi_v * ux - xi * uz) / rij
                    n1z = (xi * uy - yi * ux) / rij
                    n1_norm = math.sqrt(n1x * n1x + n1y * n1y + n1z * n1z)
                    if n1_norm < 1e-8:
                        continue
                    a1 = (xi * ux + yi * uy + zi_v * uz) / rij
                    for bk in range(ni_k):
                        l_loc = nb_k[bk]
                        if l_loc == i_loc:
                            continue
                        xl = pos_flat[i0 + l_loc, 0] - xk
                        yl = pos_flat[i0 + l_loc, 1] - yk
                        zl_v = pos_flat[i0 + l_loc, 2] - zk_pos
                        rkl = math.sqrt(xl * xl + yl * yl + zl_v * zl_v)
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
                        t0 = 1.0
                        t1 = cphi
                        t2 = 2.0 * cphi * cphi - 1.0
                        t3 = (4.0 * cphi * cphi - 3.0) * cphi
                        a2 = -(xl * ux + yl * uy + zl_v * uz) / rkl
                        ang0 = 1.0
                        ang1 = a1 + a2
                        ang2 = a1 * a2
                        if rkl < flat_n:
                            fc_kl = 1.0
                        else:
                            fc_kl = 0.5 * (math.cos(math.pi * (rkl - flat_n) / (rc_n - flat_n)) + 1.0)
                        w_base = fc_ij * fc_jk * fc_kl
                        sin_w = min(1.0, n1_norm * 1.5) * min(1.0, n2_norm * 1.5)

                        szi = ELEM_TO_IDX[z_flat[i0 + i_loc]]
                        szl = ELEM_TO_IDX[z_flat[i0 + l_loc]]
                        c_fwd = szi * 125 + szj * 25 + szk * 5 + szl
                        c_rev = szl * 125 + szk * 25 + szj * 5 + szi
                        code = c_fwd if c_fwd <= c_rev else c_rev
                        tid = _CODE_TO_TYPE[code]
                        tbase = tid * TOR_BLOCK
                        rws = np.empty(4, dtype=np.float64)
                        for ir in range(4):
                            dr = rjk - r_centers[ir]
                            rws[ir] = math.exp(-0.5 * dr * dr * inv_sig2)
                        tms = np.empty(4, dtype=np.float64)
                        tms[0] = t0
                        tms[1] = t1
                        tms[2] = t2
                        tms[3] = t3
                        angs = np.empty(3, dtype=np.float64)
                        angs[0] = ang0
                        angs[1] = ang1
                        angs[2] = ang2
                        idx = 0
                        for ir in range(4):
                            wr = w_base * rws[ir]
                            for im2 in range(4):
                                wt = wr * tms[im2]
                                for ia2 in range(3):
                                    dst = col_map[tbase + idx]
                                    if dst >= 0:
                                        out[im, dst] += sin_w * wt * angs[ia2]
                                    idx += 1


def mol_torsion_compact(z_flat, pos_flat, offsets, col_map, n_out, rc_c, rc_n, flat_c=0.0, flat_n=0.0):
    out = np.zeros((offsets.shape[0] - 1, n_out), dtype=np.float64)
    mol_torsion_compact_into(z_flat, pos_flat, offsets, col_map, out, rc_c, rc_n, flat_c, flat_n)
    return out
