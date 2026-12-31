"""Canonical-ordered improper / out-of-plane 4-body basis (bond-order and angle resolved).

Unlike improper_core (symmetric radial polynomials + Gaussians on mean bond length only),
this basis canonically sorts each neighbor triple by (species_idx, bond_length) so that
specific bond lengths u0,u1,u2 and specific pairwise cosines c01,c02,c12 retain their
canonical identity, and couples them explicitly. Smooth canonical sorting makes the
features continuous functions of geometry and invariant to atom permutation.
"""
import math
import numpy as np
from numba import njit, prange

ELEM_TO_IDX = np.zeros(32, dtype=np.int64)
for _i, _z in enumerate((1, 6, 7, 8, 9)):
    ELEM_TO_IDX[_z] = _i

_MS_CODE = np.full(125, -1, dtype=np.int64)
_ms = 0
for _a in range(5):
    for _b in range(_a, 5):
        for _c in range(_b, 5):
            _MS_CODE[_a * 25 + _b * 5 + _c] = _ms
            _ms += 1
N_MS = _ms  # 35
N_TYPES = 5 * N_MS  # 175

N_RAD = 4
N_FEAT = 24
IM2_BLOCK = N_RAD * N_FEAT  # 96
IM2_FULL_DIM = N_TYPES * IM2_BLOCK  # 16800


def full_dim(mode):
    return IM2_FULL_DIM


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


@njit(inline="always")
def _swap3(i_arr, j):
    # helper placeholder (not used)
    pass


@njit(parallel=True, cache=True)
def mol_improper2_into(z_flat, pos_flat, offsets, col_map, out, rc_n, flat_n):
    n_mols = offsets.shape[0] - 1
    inv_ss = 1.0 / (0.075 * 0.075)

    for im in prange(n_mols):
        nb = np.empty(24, dtype=np.int64)
        rws = np.empty(4, dtype=np.float64)
        fs = np.empty(24, dtype=np.float64)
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
                    if nn < 24:
                        nb[nn] = a
                        nn += 1
            if nn < 3:
                continue
            szj = ELEM_TO_IDX[zj_raw]
            for p in range(nn - 2):
                ip = nb[p]
                dx0 = pos_flat[i0 + ip, 0] - xj
                dy0 = pos_flat[i0 + ip, 1] - yj
                dz0 = pos_flat[i0 + ip, 2] - zj_pos
                r0 = math.sqrt(dx0 * dx0 + dy0 * dy0 + dz0 * dz0)
                w0 = _cut_im(r0, rc_n, flat_n)
                if w0 <= 0.0:
                    continue
                s0 = ELEM_TO_IDX[z_flat[i0 + ip]]
                for q in range(p + 1, nn - 1):
                    iq = nb[q]
                    dx1 = pos_flat[i0 + iq, 0] - xj
                    dy1 = pos_flat[i0 + iq, 1] - yj
                    dz1 = pos_flat[i0 + iq, 2] - zj_pos
                    r1 = math.sqrt(dx1 * dx1 + dy1 * dy1 + dz1 * dz1)
                    w1 = _cut_im(r1, rc_n, flat_n)
                    if w1 <= 0.0:
                        continue
                    s1 = ELEM_TO_IDX[z_flat[i0 + iq]]
                    for r in range(q + 1, nn):
                        ir = nb[r]
                        dx2 = pos_flat[i0 + ir, 0] - xj
                        dy2 = pos_flat[i0 + ir, 1] - yj
                        dz2 = pos_flat[i0 + ir, 2] - zj_pos
                        r2 = math.sqrt(dx2 * dx2 + dy2 * dy2 + dz2 * dz2)
                        w2 = _cut_im(r2, rc_n, flat_n)
                        if w2 <= 0.0:
                            continue
                        s2 = ELEM_TO_IDX[z_flat[i0 + ir]]

                        # sort 3 items by key = s*10 + r ascending via argsort (avoid chain swaps in nested loops)
                        keys3 = np.empty(3, dtype=np.float64)
                        rarr = np.empty(3, dtype=np.float64)
                        sarr = np.empty(3, dtype=np.int64)
                        warr = np.empty(3, dtype=np.float64)
                        xarr = np.empty(3, dtype=np.float64)
                        yarr = np.empty(3, dtype=np.float64)
                        zarr = np.empty(3, dtype=np.float64)
                        rarr[0] = r0; rarr[1] = r1; rarr[2] = r2
                        sarr[0] = s0; sarr[1] = s1; sarr[2] = s2
                        warr[0] = w0; warr[1] = w1; warr[2] = w2
                        xarr[0] = dx0; xarr[1] = dx1; xarr[2] = dx2
                        yarr[0] = dy0; yarr[1] = dy1; yarr[2] = dy2
                        zarr[0] = dz0; zarr[1] = dz1; zarr[2] = dz2
                        for u3 in range(3):
                            keys3[u3] = float(sarr[u3]) * 10.0 + rarr[u3]
                        ord3 = np.argsort(keys3)
                        i_0 = ord3[0]; i_1 = ord3[1]; i_2 = ord3[2]
                        ra = rarr[i_0]; rb = rarr[i_1]; rc = rarr[i_2]
                        sa = sarr[i_0]; sb = sarr[i_1]; sc = sarr[i_2]
                        wa = warr[i_0]; wb = warr[i_1]; wc = warr[i_2]
                        xax = xarr[i_0]; yax = yarr[i_0]; zaz = zarr[i_0]
                        xbx = xarr[i_1]; ybx = yarr[i_1]; zbz = zarr[i_1]
                        xcx = xarr[i_2]; ycx = yarr[i_2]; zcz = zarr[i_2]

                        tid = szj * N_MS + _MS_CODE[sa * 25 + sb * 5 + sc]
                        u0x = xax / ra; u0y = yax / ra; u0z = zaz / ra
                        u1x = xbx / rb; u1y = ybx / rb; u1z = zbz / rb
                        u2x = xcx / rc; u2y = ycx / rc; u2z = zcz / rc
                        c01 = u0x * u1x + u0y * u1y + u0z * u1z
                        c02 = u0x * u2x + u0y * u2y + u0z * u2z
                        c12 = u1x * u2x + u1y * u2y + u1z * u2z
                        q3 = c01 * c02 * c12
                        gram = 1.0 + 2.0 * q3 - (c01 * c01 + c02 * c02 + c12 * c12)
                        w2v = gram if gram > 0.0 else 0.0

                        v0 = (ra - 1.30) / 0.25
                        v1 = (rb - 1.30) / 0.25
                        v2 = (rc - 1.30) / 0.25
                        if v0 > 1.5: v0 = 1.5
                        elif v0 < -1.5: v0 = -1.5
                        if v1 > 1.5: v1 = 1.5
                        elif v1 < -1.5: v1 = -1.5
                        if v2 > 1.5: v2 = 1.5
                        elif v2 < -1.5: v2 = -1.5

                        fs[0] = 1.0
                        fs[1] = c01
                        fs[2] = c02
                        fs[3] = c12
                        fs[4] = c01 * c02
                        fs[5] = c01 * c12
                        fs[6] = c02 * c12
                        fs[7] = w2v
                        fs[8] = w2v * (c01 + c02 + c12)
                        fs[9] = v0
                        fs[10] = v1
                        fs[11] = v2
                        fs[12] = v0 * c01
                        fs[13] = v1 * c01
                        fs[14] = v1 * c02
                        fs[15] = v2 * c02
                        fs[16] = v0 * c12
                        fs[17] = v2 * c12
                        fs[18] = v0 * v1
                        fs[19] = v0 * v2
                        fs[20] = v1 * v2
                        fs[21] = v0 * v0
                        fs[22] = v1 * v1
                        fs[23] = v2 * v2

                        mr = (ra + rb + rc) / 3.0
                        wcut = wa * wb * wc
                        for ir3 in range(4):
                            cc = 1.15 + 0.13 * ir3
                            dr = mr - cc
                            rws[ir3] = wcut * math.exp(-0.5 * dr * dr * inv_ss)

                        tbase = tid * IM2_BLOCK
                        idx = 0
                        for ir3 in range(4):
                            wr = rws[ir3]
                            for if12 in range(24):
                                dst = col_map[tbase + idx]
                                if dst >= 0:
                                    out[im, dst] += wr * fs[if12]
                                idx += 1


def mol_improper2(z_flat, pos_flat, offsets, col_map, n_out, rc_n, flat_n):
    out = np.zeros((offsets.shape[0] - 1, n_out), dtype=np.float64)
    mol_improper2_into(z_flat, pos_flat, offsets, col_map, out, rc_n, flat_n)
    return out


def pilot_std(z_flat, pos_flat, offsets, rc_n, flat_n, chunk=1024):
    n_mols = offsets.shape[0] - 1
    df = IM2_FULL_DIM
    s1 = np.zeros(df, dtype=np.float64)
    s2 = np.zeros(df, dtype=np.float64)
    cm = np.arange(df, dtype=np.int64)
    for st in range(0, n_mols, chunk):
        en = min(n_mols, st + chunk)
        a0 = offsets[st]
        a1 = offsets[en]
        noff = offsets[st:en + 1] - a0
        buf = mol_improper2(z_flat[a0:a1], pos_flat[a0:a1], noff, cm, df, rc_n, flat_n)
        s1 += buf.sum(axis=0)
        s2 += np.einsum("ij,ij->j", buf, buf)
        del buf
    mu = s1 / float(n_mols)
    var = np.maximum(s2 / float(n_mols) - mu * mu, 0.0)
    return np.sqrt(var)
