"""Invariant linear ACE features (full and compact col_map output).

End-to-end float64 NumPy/Numba. Features depend only on internal distances
and angles (permutation, translation, and rotation invariant).
"""
import math
import numpy as np
from numba import njit, prange

ELEM_TO_IDX = np.zeros(32, dtype=np.int64)
for _i, _z in enumerate((1, 6, 7, 8, 9)):
    ELEM_TO_IDX[_z] = _i


def make_norms(l_max):
    norm0 = np.empty(l_max + 1, dtype=np.float64)
    norm_m = np.zeros((l_max + 1, l_max + 1), dtype=np.float64)
    for l in range(l_max + 1):
        norm0[l] = math.sqrt((2 * l + 1) / (4.0 * math.pi))
        for m in range(1, l + 1):
            norm_m[l, m] = math.sqrt(
                2.0 * (2 * l + 1) / (4.0 * math.pi)
                * math.factorial(l - m) / math.factorial(l + m)
            )
    return norm0, norm_m


@njit(cache=True)
def _rsh_unit(x, y, z, l_max, norm0, norm_m, out_y):
    s2 = x * x + y * y
    if s2 < 1e-30:
        phi = 0.0
        s = 0.0
    else:
        phi = math.atan2(y, x)
        s = math.sqrt(s2)
    plm = np.zeros((9, 9), dtype=np.float64)
    plm[0, 0] = 1.0
    for l in range(1, l_max + 1):
        plm[l, l] = -(2.0 * l - 1.0) * s * plm[l - 1, l - 1]
        plm[l, l - 1] = (2.0 * l - 1.0) * z * plm[l - 1, l - 1]
        for m in range(0, l - 1):
            plm[l, m] = ((2.0 * l - 1.0) * z * plm[l - 1, m] - (l + m - 1.0) * plm[l - 2, m]) / (l - m)
    for l in range(0, l_max + 1):
        out_y[l * l + l] = norm0[l] * plm[l, 0]
        for m in range(1, l + 1):
            v = norm_m[l, m] * plm[l, m]
            out_y[l * l + (l - m)] = v * math.sin(m * phi)
            out_y[l * l + (l + m)] = v * math.cos(m * phi)


@njit(parallel=True, cache=True)
def mol_ace_features(z_flat, pos_flat, offsets, centers, sigma_r, rc, l_max, norm0, norm_m):
    n_mols = offsets.shape[0] - 1
    n_rad = centers.shape[0]
    n_ch = 5 * n_rad
    l2 = (l_max + 1) * (l_max + 1)
    n_pairs = n_ch * (n_ch + 1) // 2
    p_dim = n_pairs * (l_max + 1)
    out = np.zeros((n_mols, 5 * p_dim + 25 * n_rad), dtype=np.float64)
    inv_s2 = 1.0 / (sigma_r * sigma_r)

    for im in prange(n_mols):
        i0 = offsets[im]
        i1 = offsets[im + 1]
        na = i1 - i0
        nbr_j = np.empty(64, dtype=np.int64)
        nbr_ux = np.empty(64, dtype=np.float64)
        nbr_uy = np.empty(64, dtype=np.float64)
        nbr_uz = np.empty(64, dtype=np.float64)
        gvals = np.empty((64, n_rad), dtype=np.float64)
        C = np.zeros(n_ch * l2, dtype=np.float64)
        ybuf = np.empty(l2, dtype=np.float64)
        c0buf = np.zeros(5 * n_rad, dtype=np.float64)

        for ia in range(na):
            gi = i0 + ia
            zi = ELEM_TO_IDX[z_flat[gi]]
            xi = pos_flat[gi, 0]
            yi = pos_flat[gi, 1]
            zzi = pos_flat[gi, 2]
            nn = 0
            for jb in range(na):
                if jb == ia:
                    continue
                gj = i0 + jb
                dx = pos_flat[gj, 0] - xi
                dy = pos_flat[gj, 1] - yi
                dz = pos_flat[gj, 2] - zzi
                r2 = dx * dx + dy * dy + dz * dz
                if r2 < rc * rc:
                    r = math.sqrt(r2)
                    fc = 0.5 * (math.cos(math.pi * r / rc) + 1.0)
                    nbr_j[nn] = ELEM_TO_IDX[z_flat[gj]]
                    nbr_ux[nn] = dx / r
                    nbr_uy[nn] = dy / r
                    nbr_uz[nn] = dz / r
                    for n in range(n_rad):
                        dr = r - centers[n]
                        gvals[nn, n] = math.exp(-0.5 * dr * dr * inv_s2) * fc
                    nn += 1
            C[:] = 0.0
            for n in range(5 * n_rad):
                c0buf[n] = 0.0
            for k in range(nn):
                _rsh_unit(nbr_ux[k], nbr_uy[k], nbr_uz[k], l_max, norm0, norm_m, ybuf)
                base_ch = nbr_j[k] * n_rad
                for n in range(n_rad):
                    gv = gvals[k, n]
                    row_base = (base_ch + n) * l2
                    c0buf[base_ch + n] += gv * 0.28209479177387814
                    for q in range(l2):
                        C[row_base + q] += gv * ybuf[q]
            pbase = zi * p_dim
            idx = 0
            for a in range(n_ch):
                aoff = a * l2
                for b in range(a, n_ch):
                    boff = b * l2
                    for l in range(l_max + 1):
                        s = 0.0
                        for q in range(l * l, (l + 1) * (l + 1)):
                            s += C[aoff + q] * C[boff + q]
                        out[im, pbase + idx] += s
                        idx += 1
            rbase = 5 * p_dim + zi * (5 * n_rad)
            for q in range(5 * n_rad):
                out[im, rbase + q] += c0buf[q]
    return out


@njit(parallel=True, cache=True)
def mol_ace_compact(z_flat, pos_flat, offsets, centers, sigma_r, rc, l_max, norm0, norm_m, col_map, n_out):
    n_mols = offsets.shape[0] - 1
    n_rad = centers.shape[0]
    n_ch = 5 * n_rad
    l2 = (l_max + 1) * (l_max + 1)
    n_pairs = n_ch * (n_ch + 1) // 2
    p_dim = n_pairs * (l_max + 1)
    out = np.zeros((n_mols, n_out), dtype=np.float64)
    inv_s2 = 1.0 / (sigma_r * sigma_r)

    for im in prange(n_mols):
        i0 = offsets[im]
        i1 = offsets[im + 1]
        na = i1 - i0
        nbr_j = np.empty(64, dtype=np.int64)
        nbr_ux = np.empty(64, dtype=np.float64)
        nbr_uy = np.empty(64, dtype=np.float64)
        nbr_uz = np.empty(64, dtype=np.float64)
        gvals = np.empty((64, n_rad), dtype=np.float64)
        C = np.zeros(n_ch * l2, dtype=np.float64)
        ybuf = np.empty(l2, dtype=np.float64)
        c0buf = np.zeros(5 * n_rad, dtype=np.float64)

        for ia in range(na):
            gi = i0 + ia
            zi = ELEM_TO_IDX[z_flat[gi]]
            xi = pos_flat[gi, 0]
            yi = pos_flat[gi, 1]
            zzi = pos_flat[gi, 2]
            nn = 0
            for jb in range(na):
                if jb == ia:
                    continue
                gj = i0 + jb
                dx = pos_flat[gj, 0] - xi
                dy = pos_flat[gj, 1] - yi
                dz = pos_flat[gj, 2] - zzi
                r2 = dx * dx + dy * dy + dz * dz
                if r2 < rc * rc:
                    r = math.sqrt(r2)
                    fc = 0.5 * (math.cos(math.pi * r / rc) + 1.0)
                    nbr_j[nn] = ELEM_TO_IDX[z_flat[gj]]
                    nbr_ux[nn] = dx / r
                    nbr_uy[nn] = dy / r
                    nbr_uz[nn] = dz / r
                    for n in range(n_rad):
                        dr = r - centers[n]
                        gvals[nn, n] = math.exp(-0.5 * dr * dr * inv_s2) * fc
                    nn += 1
            C[:] = 0.0
            for n in range(5 * n_rad):
                c0buf[n] = 0.0
            for k in range(nn):
                _rsh_unit(nbr_ux[k], nbr_uy[k], nbr_uz[k], l_max, norm0, norm_m, ybuf)
                base_ch = nbr_j[k] * n_rad
                for n in range(n_rad):
                    gv = gvals[k, n]
                    row_base = (base_ch + n) * l2
                    c0buf[base_ch + n] += gv * 0.28209479177387814
                    for q in range(l2):
                        C[row_base + q] += gv * ybuf[q]
            pbase = zi * p_dim
            idx = 0
            for a in range(n_ch):
                aoff = a * l2
                for b in range(a, n_ch):
                    boff = b * l2
                    for l in range(l_max + 1):
                        dst = col_map[pbase + idx]
                        if dst >= 0:
                            s = 0.0
                            for q in range(l * l, (l + 1) * (l + 1)):
                                s += C[aoff + q] * C[boff + q]
                            out[im, dst] += s
                        idx += 1
            rbase = 5 * p_dim + zi * (5 * n_rad)
            for q in range(5 * n_rad):
                dst = col_map[rbase + q]
                if dst >= 0:
                    out[im, dst] += c0buf[q]
    return out


@njit(parallel=True, cache=True)
def mol_ace_compact_into(z_flat, pos_flat, offsets, centers, sigma_r, rc, l_max, norm0, norm_m, col_map, out):
    n_mols = offsets.shape[0] - 1
    n_rad = centers.shape[0]
    n_ch = 5 * n_rad
    l2 = (l_max + 1) * (l_max + 1)
    n_pairs = n_ch * (n_ch + 1) // 2
    p_dim = n_pairs * (l_max + 1)
    inv_s2 = 1.0 / (sigma_r * sigma_r)

    for im in prange(n_mols):
        i0 = offsets[im]
        i1 = offsets[im + 1]
        na = i1 - i0
        nbr_j = np.empty(64, dtype=np.int64)
        nbr_ux = np.empty(64, dtype=np.float64)
        nbr_uy = np.empty(64, dtype=np.float64)
        nbr_uz = np.empty(64, dtype=np.float64)
        gvals = np.empty((64, n_rad), dtype=np.float64)
        C = np.zeros(n_ch * l2, dtype=np.float64)
        ybuf = np.empty(l2, dtype=np.float64)
        c0buf = np.zeros(5 * n_rad, dtype=np.float64)

        for ia in range(na):
            gi = i0 + ia
            zi = ELEM_TO_IDX[z_flat[gi]]
            xi = pos_flat[gi, 0]
            yi = pos_flat[gi, 1]
            zzi = pos_flat[gi, 2]
            nn = 0
            for jb in range(na):
                if jb == ia:
                    continue
                gj = i0 + jb
                dx = pos_flat[gj, 0] - xi
                dy = pos_flat[gj, 1] - yi
                dz = pos_flat[gj, 2] - zzi
                r2 = dx * dx + dy * dy + dz * dz
                if r2 < rc * rc:
                    r = math.sqrt(r2)
                    fc = 0.5 * (math.cos(math.pi * r / rc) + 1.0)
                    nbr_j[nn] = ELEM_TO_IDX[z_flat[gj]]
                    nbr_ux[nn] = dx / r
                    nbr_uy[nn] = dy / r
                    nbr_uz[nn] = dz / r
                    for n in range(n_rad):
                        dr = r - centers[n]
                        gvals[nn, n] = math.exp(-0.5 * dr * dr * inv_s2) * fc
                    nn += 1
            C[:] = 0.0
            for n in range(5 * n_rad):
                c0buf[n] = 0.0
            for k in range(nn):
                _rsh_unit(nbr_ux[k], nbr_uy[k], nbr_uz[k], l_max, norm0, norm_m, ybuf)
                base_ch = nbr_j[k] * n_rad
                for n in range(n_rad):
                    gv = gvals[k, n]
                    row_base = (base_ch + n) * l2
                    c0buf[base_ch + n] += gv * 0.28209479177387814
                    for q in range(l2):
                        C[row_base + q] += gv * ybuf[q]
            pbase = zi * p_dim
            idx = 0
            for a in range(n_ch):
                aoff = a * l2
                for b in range(a, n_ch):
                    boff = b * l2
                    for l in range(l_max + 1):
                        dst = col_map[pbase + idx]
                        if dst >= 0:
                            s = 0.0
                            for q in range(l * l, (l + 1) * (l + 1)):
                                s += C[aoff + q] * C[boff + q]
                            out[im, dst] += s
                        idx += 1
            rbase = 5 * p_dim + zi * (5 * n_rad)
            for q in range(5 * n_rad):
                dst = col_map[rbase + q]
                if dst >= 0:
                    out[im, dst] += c0buf[q]
