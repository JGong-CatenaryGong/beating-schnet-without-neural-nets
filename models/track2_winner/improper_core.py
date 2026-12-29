"""Improper / out-of-plane 4-body basis around heavy centers.

For each heavy center j and unordered triple of neighbors within cutoff, types by
(central species, sorted neighbor species multiset): 5 * 35 = 175 types.
All polynomial features are fully symmetric under permuting the three neighbors
and reflection-invariant (Gram determinant of unit bond vectors = squared triple
product measures non-planarity / pyramidalization). End-to-end float64.
"""
import math
import numpy as np
from numba import njit, prange

ELEM_TO_IDX = np.zeros(32, dtype=np.int64)
for _i, _z in enumerate((1, 6, 7, 8, 9)):
    ELEM_TO_IDX[_z] = _i

# Neighbor species multisets (a<=b<=c): 35 types
_MS_CODE = np.full(125, -1, dtype=np.int64)
_ms = 0
for _a in range(5):
    for _b in range(_a, 5):
        for _c in range(_b, 5):
            _MS_CODE[_a * 25 + _b * 5 + _c] = _ms
            _ms += 1
N_MS = _ms  # 35
N_TYPES = 5 * N_MS  # 175

N_RAD_S = 3
N_FEAT = 12
IM_BLOCK = N_RAD_S * N_FEAT  # 36
IM_FULL_DIM = N_TYPES * IM_BLOCK  # 6300


@njit(inline="always")
def _cut_im(r, rc, flat):
    if flat > 0.0:
        if r < flat:
            return 1.0
        if r >= rc:
            return 0.0
        return 0.5 * (math.cos(math.pi * (r - flat) / (rc - flat)) + 1.0)
    if r >= rc:
        return 0.0
    return 0.5 * (math.cos(r * math.pi / rc) + 1.0)


@njit(parallel=True, cache=True)
def mol_improper_into(z_flat, pos_flat, offsets, col_map, out, rc_n, flat_n):
    n_mols = offsets.shape[0] - 1
    sc0 = 1.10
    sc1 = 1.26
    sc2 = 1.42
    inv_ss = 1.0 / (0.11 * 0.11)

    for im in prange(n_mols):
        nb = np.empty(16, dtype=np.int64)
        rws = np.empty(3, dtype=np.float64)
        fs = np.empty(12, dtype=np.float64)
        i0 = offsets[im]
        na = offsets[im + 1] - i0
        for j in range(na):
            zj_raw = z_flat[i0 + j]
            if zj_raw == 1:
                continue
            xj = pos_flat[i0 + j, 0]
            yj = pos_flat[i0 + j, 1]
            zj_pos = pos_flat[i0 + j, 2]
            nn = 0
            for a in range(na):
                if a == j:
                    continue
                ddx = pos_flat[i0 + a, 0] - xj
                ddy = pos_flat[i0 + a, 1] - yj
                ddz = pos_flat[i0 + a, 2] - zj_pos
                r2 = ddx * ddx + ddy * ddy + ddz * ddz
                if r2 < rc_n * rc_n and r2 > 1e-8:
                    nb[nn] = a
                    nn += 1
            if nn < 3:
                continue
            szj = ELEM_TO_IDX[zj_raw]
            for p in range(nn - 2):
                ip = nb[p]
                dx1 = pos_flat[i0 + ip, 0] - xj
                dy1 = pos_flat[i0 + ip, 1] - yj
                dz1 = pos_flat[i0 + ip, 2] - zj_pos
                r1 = math.sqrt(dx1 * dx1 + dy1 * dy1 + dz1 * dz1)
                w1 = _cut_im(r1, rc_n, flat_n)
                if w1 <= 0.0:
                    continue
                s1z = ELEM_TO_IDX[z_flat[i0 + ip]]
                for q in range(p + 1, nn - 1):
                    iq = nb[q]
                    dx2 = pos_flat[i0 + iq, 0] - xj
                    dy2 = pos_flat[i0 + iq, 1] - yj
                    dz2 = pos_flat[i0 + iq, 2] - zj_pos
                    r2 = math.sqrt(dx2 * dx2 + dy2 * dy2 + dz2 * dz2)
                    w2c = _cut_im(r2, rc_n, flat_n)
                    if w2c <= 0.0:
                        continue
                    s2z = ELEM_TO_IDX[z_flat[i0 + iq]]
                    for r in range(q + 1, nn):
                        ir = nb[r]
                        dx3 = pos_flat[i0 + ir, 0] - xj
                        dy3 = pos_flat[i0 + ir, 1] - yj
                        dz3 = pos_flat[i0 + ir, 2] - zj_pos
                        r3 = math.sqrt(dx3 * dx3 + dy3 * dy3 + dz3 * dz3)
                        w3c = _cut_im(r3, rc_n, flat_n)
                        if w3c <= 0.0:
                            continue
                        s3z = ELEM_TO_IDX[z_flat[i0 + ir]]

                        # sort species (and vectors together) ascending; features symmetric anyway
                        a_s = s1z
                        b_s = s2z
                        c_s = s3z
                        if a_s > b_s:
                            ts = a_s; a_s = b_s; b_s = ts
                        if b_s > c_s:
                            ts = b_s; b_s = c_s; c_s = ts
                        if a_s > b_s:
                            ts = a_s; a_s = b_s; b_s = ts

                        tid = szj * N_MS + _MS_CODE[a_s * 25 + b_s * 5 + c_s]

                        u1x = dx1 / r1; u1y = dy1 / r1; u1z = dz1 / r1
                        u2x = dx2 / r2; u2y = dy2 / r2; u2z = dz2 / r2
                        u3x = dx3 / r3; u3y = dy3 / r3; u3z = dz3 / r3
                        c12 = u1x * u2x + u1y * u2y + u1z * u2z
                        c13 = u1x * u3x + u1y * u3y + u1z * u3z
                        c23 = u2x * u3x + u2y * u3y + u2z * u3z
                        s1 = c12 + c13 + c23
                        s2 = c12 * c13 + c12 * c23 + c13 * c23
                        q3 = c12 * c13 * c23
                        gram = 1.0 + 2.0 * q3 - (c12 * c12 + c13 * c13 + c23 * c23)
                        w2v = gram if gram > 0.0 else 0.0

                        ur1 = (r1 - 1.25) / 0.30
                        ur2 = (r2 - 1.25) / 0.30
                        ur3 = (r3 - 1.25) / 0.30
                        if ur1 > 1.5: ur1 = 1.5
                        elif ur1 < -1.5: ur1 = -1.5
                        if ur2 > 1.5: ur2 = 1.5
                        elif ur2 < -1.5: ur2 = -1.5
                        if ur3 > 1.5: ur3 = 1.5
                        elif ur3 < -1.5: ur3 = -1.5
                        e1 = ur1 + ur2 + ur3
                        e2 = ur1 * ur2 + ur1 * ur3 + ur2 * ur3
                        e3 = ur1 * ur2 * ur3

                        fs[0] = 1.0
                        fs[1] = s1
                        fs[2] = s2
                        fs[3] = q3
                        fs[4] = w2v
                        fs[5] = e1
                        fs[6] = e2
                        fs[7] = e3
                        fs[8] = e1 * s1
                        fs[9] = ur1 * ur1 + ur2 * ur2 + ur3 * ur3
                        fs[10] = s1 * w2v
                        fs[11] = e1 * e1

                        mr = (r1 + r2 + r3) / 3.0
                        d0 = mr - sc0
                        d1 = mr - sc1
                        d2 = mr - sc2
                        wcut = w1 * w2c * w3c
                        rws[0] = wcut * math.exp(-0.5 * d0 * d0 * inv_ss)
                        rws[1] = wcut * math.exp(-0.5 * d1 * d1 * inv_ss)
                        rws[2] = wcut * math.exp(-0.5 * d2 * d2 * inv_ss)

                        tbase = tid * IM_BLOCK
                        idx = 0
                        for ir3 in range(3):
                            wr = rws[ir3]
                            for if12 in range(12):
                                dst = col_map[tbase + idx]
                                if dst >= 0:
                                    out[im, dst] += wr * fs[if12]
                                idx += 1


def mol_improper(z_flat, pos_flat, offsets, col_map, n_out, rc_n, flat_n):
    out = np.zeros((offsets.shape[0] - 1, n_out), dtype=np.float64)
    mol_improper_into(z_flat, pos_flat, offsets, col_map, out, rc_n, flat_n)
    return out
