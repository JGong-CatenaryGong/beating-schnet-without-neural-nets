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
N_TOR_TYPES = _tid
N_RAD_T = 6
N_M_T = 4
N_ANG_T = 6
TOR_BLOCK = N_RAD_T * N_M_T * N_ANG_T  # 144
TOR_FULL_DIM = N_TOR_TYPES * TOR_BLOCK  # 46800


@njit(parallel=True, cache=True)
def mol_torsion_rich_into(z_flat, pos_flat, offsets, col_map, out, rc_c, rc_n, flat_c, flat_n):
    n_mols = offsets.shape[0] - 1
    r_centers = np.empty(6, dtype=np.float64)
    r_centers[0] = 1.05
    r_centers[1] = 1.20
    r_centers[2] = 1.35
    r_centers[3] = 1.50
    r_centers[4] = 1.65
    r_centers[5] = 1.80
    inv_sig2 = 1.0 / (0.12 * 0.12)

    for im in prange(n_mols):
        # Per-thread buffers hoisted outside quadruplet loop
        rws = np.empty(6, dtype=np.float64)
        tms = np.empty(4, dtype=np.float64)
        angs = np.empty(6, dtype=np.float64)
        nb_j = np.empty(32, dtype=np.int64)
        nb_k = np.empty(32, dtype=np.int64)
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
                for ir in range(6):
                    dr = rjk - r_centers[ir]
                    rws[ir] = math.exp(-0.5 * dr * dr * inv_sig2)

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
                        if rkl < flat_n:
                            fc_kl = 1.0
                        else:
                            fc_kl = 0.5 * (math.cos(math.pi * (rkl - flat_n) / (rc_n - flat_n)) + 1.0)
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
                        a2 = -(xl * ux + yl * uy + zl_v * uz) / rkl
                        s1 = a1 + a2
                        s2 = a1 * a2
                        angs[0] = 1.0
                        angs[1] = s1
                        angs[2] = s2
                        angs[3] = a1 * a1 + a2 * a2
                        angs[4] = s1 * s2
                        angs[5] = s2 * s2
                        w_base = fc_ij * fc_jk * fc_kl
                        sin_w = min(1.0, n1_norm * 1.5) * min(1.0, n2_norm * 1.5)

                        szi = ELEM_TO_IDX[z_flat[i0 + i_loc]]
                        szl = ELEM_TO_IDX[z_flat[i0 + l_loc]]
                        c_fwd = szi * 125 + szj * 25 + szk * 5 + szl
                        c_rev = szl * 125 + szk * 25 + szj * 5 + szi
                        code = c_fwd if c_fwd <= c_rev else c_rev
                        tid = _CODE_TO_TYPE[code]
                        tbase = tid * TOR_BLOCK
                        idx = 0
                        for ir in range(6):
                            wr = w_base * rws[ir]
                            for im2 in range(4):
                                wt = wr * tms[im2]
                                for ia2 in range(6):
                                    dst = col_map[tbase + idx]
                                    if dst >= 0:
                                        out[im, dst] += sin_w * wt * angs[ia2]
                                    idx += 1


def mol_torsion_rich(z_flat, pos_flat, offsets, col_map, n_out, rc_c, rc_n, flat_c, flat_n):
    out = np.zeros((offsets.shape[0] - 1, n_out), dtype=np.float64)
    mol_torsion_rich_into(z_flat, pos_flat, offsets, col_map, out, rc_c, rc_n, flat_c, flat_n)
    return out
