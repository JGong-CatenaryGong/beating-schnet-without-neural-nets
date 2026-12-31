"""Outer Gaussian shell-product + canonical angle + dihedral 4-body torsion basis.

For non-self-reverse species quadruplet types, oriented side-1/side-2 outer shell
products are distinct; for self-reverse types, symmetrized (1<->2) combinations
guarantee exact permutation invariance.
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

N_RAD_T = 4
N_M_T = 4
N_ANG_T = 12
TOR_BLOCK = N_RAD_T * N_M_T * N_ANG_T  # 192
TOR_FULL_DIM = N_TOR_TYPES * TOR_BLOCK  # 62400


@njit(inline="always")
def _cut_shell(r, rc, flat):
    if flat > 0.0:
        if r < flat:
            return 1.0
        return 0.5 * (math.cos(math.pi * (r - flat) / (rc - flat)) + 1.0)
    return 0.5 * (math.cos(r * math.pi / rc) + 1.0)


@njit(parallel=True, cache=True)
def mol_torsion_shell_into(z_flat, pos_flat, offsets, col_map, out, rc_c, rc_n, flat_c, flat_n):
    n_mols = offsets.shape[0] - 1
    rc_cent = np.empty(4, dtype=np.float64)
    rc_cent[0] = 1.20
    rc_cent[1] = 1.37
    rc_cent[2] = 1.54
    rc_cent[3] = 1.71
    inv_sc = 1.0 / (0.12 * 0.12)
    oc_cent = np.empty(3, dtype=np.float64)
    oc_cent[0] = 1.09
    oc_cent[1] = 1.38
    oc_cent[2] = 1.56
    inv_so = 1.0 / (0.11 * 0.11)

    for im in prange(n_mols):
        rws = np.empty(4, dtype=np.float64)
        tms = np.empty(4, dtype=np.float64)
        fs = np.empty(12, dtype=np.float64)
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
                fc_jk = _cut_shell(rjk, rc_c, flat_c)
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
                for ir in range(4):
                    dr = rjk - rc_cent[ir]
                    rws[ir] = math.exp(-0.5 * dr * dr * inv_sc)

                for aj in range(ni_j):
                    i_loc = nb_j[aj]
                    xi = pos_flat[i0 + i_loc, 0] - xj
                    yi = pos_flat[i0 + i_loc, 1] - yj
                    zi_v = pos_flat[i0 + i_loc, 2] - zj_pos
                    rij = math.sqrt(xi * xi + yi * yi + zi_v * zi_v)
                    fc_ij = _cut_shell(rij, rc_n, flat_n)
                    n1x = (yi * uz - zi_v * uy) / rij
                    n1y = (zi_v * ux - xi * uz) / rij
                    n1z = (xi * uy - yi * ux) / rij
                    n1_norm = math.sqrt(n1x * n1x + n1y * n1y + n1z * n1z)
                    if n1_norm < 1e-8:
                        continue
                    a1 = (xi * ux + yi * uy + zi_v * uz) / rij
                    szi = ELEM_TO_IDX[z_flat[i0 + i_loc]]
                    g1a = math.exp(-0.5 * (rij - oc_cent[0]) * (rij - oc_cent[0]) * inv_so)
                    g1b = math.exp(-0.5 * (rij - oc_cent[1]) * (rij - oc_cent[1]) * inv_so)
                    g1c = math.exp(-0.5 * (rij - oc_cent[2]) * (rij - oc_cent[2]) * inv_so)

                    for bk in range(ni_k):
                        l_loc = nb_k[bk]
                        if l_loc == i_loc:
                            continue
                        xl = pos_flat[i0 + l_loc, 0] - xk
                        yl = pos_flat[i0 + l_loc, 1] - yk
                        zl_v = pos_flat[i0 + l_loc, 2] - zk_pos
                        rkl = math.sqrt(xl * xl + yl * yl + zl_v * zl_v)
                        fc_kl = _cut_shell(rkl, rc_n, flat_n)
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

                        g2a = math.exp(-0.5 * (rkl - oc_cent[0]) * (rkl - oc_cent[0]) * inv_so)
                        g2b = math.exp(-0.5 * (rkl - oc_cent[1]) * (rkl - oc_cent[1]) * inv_so)
                        g2c = math.exp(-0.5 * (rkl - oc_cent[2]) * (rkl - oc_cent[2]) * inv_so)

                        szl = ELEM_TO_IDX[z_flat[i0 + l_loc]]
                        c_fwd = szi * 125 + szj * 25 + szk * 5 + szl
                        c_rev = szl * 125 + szk * 25 + szj * 5 + szi
                        tid = _CODE_TO_TYPE[c_fwd if c_fwd <= c_rev else c_rev]

                        if IS_SYM[tid]:
                            us_a = g1a + g2a
                            us_b = g1b + g2b
                            us_c = g1c + g2c
                            up_b = g1b * g2b
                            sa = a1 + a2
                            pa = a1 * a2
                            fs[0] = 1.0
                            fs[1] = us_a
                            fs[2] = us_b
                            fs[3] = us_c
                            fs[4] = up_b
                            fs[5] = g1a * g2c + g1c * g2a
                            fs[6] = sa
                            fs[7] = pa
                            fs[8] = sa * us_b
                            fs[9] = pa * us_b
                            fs[10] = (a1 * g1b + a2 * g2b)
                            fs[11] = (a1 * g2b + a2 * g1b)
                        else:
                            if c_rev < c_fwd:
                                ga, gb, gc_ = g2a, g2b, g2c
                                u_a, u_b, u_c = g1a, g1b, g1c
                                c1, c2 = a2, a1
                            else:
                                ga, gb, gc_ = g1a, g1b, g1c
                                u_a, u_b, u_c = g2a, g2b, g2c
                                c1, c2 = a1, a2
                            # canonical side 1 = (ga,gb,gc_), side 2 = (u_a,u_b,u_c)
                            fs[0] = ga * u_a
                            fs[1] = ga * u_b
                            fs[2] = ga * u_c
                            fs[3] = gb * u_a
                            fs[4] = gb * u_b
                            fs[5] = gb * u_c
                            fs[6] = gc_ * u_a
                            fs[7] = gc_ * u_b
                            fs[8] = gc_ * u_c
                            fs[9] = c1 * gb
                            fs[10] = c2 * u_b
                            fs[11] = c1 * c2

                        w_base = fc_ij * fc_jk * fc_kl
                        sin_w = min(1.0, n1_norm * 1.5) * min(1.0, n2_norm * 1.5)
                        tbase = tid * TOR_BLOCK
                        idx = 0
                        for ir in range(4):
                            wr = w_base * rws[ir]
                            for im2 in range(4):
                                wt = wr * tms[im2]
                                for ia2 in range(12):
                                    dst = col_map[tbase + idx]
                                    if dst >= 0:
                                        out[im, dst] += sin_w * wt * fs[ia2]
                                    idx += 1


def mol_torsion_shell(z_flat, pos_flat, offsets, col_map, n_out, rc_c, rc_n, flat_c, flat_n):
    out = np.zeros((offsets.shape[0] - 1, n_out), dtype=np.float64)
    mol_torsion_shell_into(z_flat, pos_flat, offsets, col_map, out, rc_c, rc_n, flat_c, flat_n)
    return out
