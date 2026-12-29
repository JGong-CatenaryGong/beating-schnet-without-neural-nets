"""Local compact 2-body + 3D triangle-basis atomic Gaussian kernel utilities (float64)."""
from __future__ import annotations

import numpy as np
from scipy.linalg.blas import dgemm
from numba import njit, prange

ZMAP = np.zeros(32, dtype=np.int64)
for _i, _z in enumerate([1, 6, 7, 8, 9]):
    ZMAP[_z] = _i

PAIR_IDX = np.full((5, 5), -1, dtype=np.int64)
_p = 0
for _a in range(5):
    for _b in range(_a, 5):
        PAIR_IDX[_a, _b] = _p
        PAIR_IDX[_b, _a] = _p
        _p += 1

DEFAULT_PARAMS = dict(
    mult=1.15,
    reg=5e-7,
    m_h=11500,
    m_c=14500,
    m_n=6700,
    m_o=7500,
    m_f=1300,
    fps_frac=0.30,
    pool_size=9000,
    chunk=1024,
)


@njit(parallel=True, cache=True)
def desc_chunk(z_flat, pos_flat, offsets,
               rad_c, rad_sig, rmin_c, rmin_sig, rmax_c, rmax_sig, cos_c, cos_sig,
               rc_rad, rc_ang):
    n_mol = offsets.shape[0] - 1
    total_atoms = offsets[n_mol]
    nr = rad_c.shape[0]
    n1, n2, nt = rmin_c.shape[0], rmax_c.shape[0], cos_c.shape[0]
    d_rad = 5 * nr
    blk = n1 * n2 * nt
    d_atom = d_rad + 15 * blk
    out = np.zeros((total_atoms, d_atom), dtype=np.float64)
    atom_z = np.empty(total_atoms, dtype=np.int64)
    for m in prange(n_mol):
        s = offsets[m]
        e = offsets[m + 1]
        nat = e - s
        dmat = np.empty((nat, nat), dtype=np.float64)
        for a in range(nat):
            atom_z[s + a] = ZMAP[z_flat[s + a]]
            pa_x = pos_flat[s + a, 0]
            pa_y = pos_flat[s + a, 1]
            pa_z = pos_flat[s + a, 2]
            dmat[a, a] = 0.0
            for b in range(a + 1, nat):
                dx = pa_x - pos_flat[s + b, 0]
                dy = pa_y - pos_flat[s + b, 1]
                dz = pa_z - pos_flat[s + b, 2]
                r = np.sqrt(dx * dx + dy * dy + dz * dz)
                dmat[a, b] = r
                dmat[b, a] = r
        for i in range(nat):
            row = s + i
            for j in range(nat):
                if j == i:
                    continue
                r = dmat[i, j]
                if r >= rc_rad:
                    continue
                fc = 0.5 * (np.cos(np.pi * r / rc_rad) + 1.0)
                ze = ZMAP[z_flat[s + j]]
                b0 = ze * nr
                for k in range(nr):
                    d = (r - rad_c[k]) / rad_sig
                    if d > -4.0 and d < 4.0:
                        out[row, b0 + k] += np.exp(-0.5 * d * d) * fc
            for j in range(nat):
                if j == i:
                    continue
                rij = dmat[i, j]
                if rij >= rc_ang:
                    continue
                fc1 = 0.5 * (np.cos(np.pi * rij / rc_ang) + 1.0)
                for k in range(j + 1, nat):
                    if k == i:
                        continue
                    rik = dmat[i, k]
                    if rik >= rc_ang:
                        continue
                    rjk = dmat[j, k]
                    denom = 2.0 * rij * rik
                    cos_t = (rij * rij + rik * rik - rjk * rjk) / denom if denom > 1e-12 else 1.0
                    if cos_t > 1.0:
                        cos_t = 1.0
                    elif cos_t < -1.0:
                        cos_t = -1.0
                    fc2 = 0.5 * (np.cos(np.pi * rik / rc_ang) + 1.0)
                    w = fc1 * fc2
                    rmin = rij if rij < rik else rik
                    rmax = rij if rij >= rik else rik
                    ch = PAIR_IDX[ZMAP[z_flat[s + j]], ZMAP[z_flat[s + k]]]
                    b_base = d_rad + ch * blk
                    for k1 in range(n1):
                        d1 = (rmin - rmin_c[k1]) / rmin_sig
                        if d1 < -3.5 or d1 > 3.5:
                            continue
                        g1 = np.exp(-0.5 * d1 * d1)
                        for k2 in range(n2):
                            d2 = (rmax - rmax_c[k2]) / rmax_sig
                            if d2 < -3.5 or d2 > 3.5:
                                continue
                            g2 = g1 * np.exp(-0.5 * d2 * d2) * w
                            br = b_base + (k1 * n2 + k2) * nt
                            for kt in range(nt):
                                dt = (cos_t - cos_c[kt]) / cos_sig
                                if dt > -3.5 and dt < 3.5:
                                    out[row, br + kt] += g2 * np.exp(-0.5 * dt * dt)
    return out, atom_z


@njit(parallel=True, cache=True)
def aggregate_ke(Ke, starts, counts, n_chunk):
    m_cols = Ke.shape[1]
    out = np.zeros((n_chunk, m_cols), dtype=np.float64)
    for j in prange(n_chunk):
        st = starts[j]
        cnt = counts[j]
        for r in range(cnt):
            src = st + r
            for k in range(m_cols):
                out[j, k] += Ke[src, k]
    return out


def default_basis():
    return dict(
        rad_c=np.linspace(0.65, 3.4, 28).astype(np.float64),
        rad_sig=np.float64(0.065),
        rmin_c=np.linspace(0.75, 3.0, 6).astype(np.float64),
        rmin_sig=np.float64(0.20),
        rmax_c=np.linspace(0.85, 3.2, 6).astype(np.float64),
        rmax_sig=np.float64(0.24),
        cos_c=np.linspace(-1.0, 1.0, 10).astype(np.float64),
        cos_sig=np.float64(0.13),
        rc_rad=np.float64(3.2),
        rc_ang=np.float64(3.2),
    )


def basis_args(b):
    return (
        b["rad_c"], b["rad_sig"], b["rmin_c"], b["rmin_sig"],
        b["rmax_c"], b["rmax_sig"], b["cos_c"], b["cos_sig"],
        b["rc_rad"], b["rc_ang"],
    )


def element_counts(z_flat, offsets):
    n_mol = len(offsets) - 1
    mol_of_atom = np.searchsorted(offsets, np.arange(len(z_flat)), side="right") - 1
    E = np.zeros((n_mol, 5), dtype=np.float64)
    for k, zv in enumerate((1, 6, 7, 8, 9)):
        E[:, k] = np.bincount(mol_of_atom[z_flat == zv], minlength=n_mol)
    return E


def phi_block(z_flat, pos_flat, offsets, s0, s1, lm_list, sig_e, c2s, offsets_col, b):
    n_chunk = s1 - s0
    zs = z_flat[offsets[s0]:offsets[s1]]
    ps = pos_flat[offsets[s0]:offsets[s1]]
    offs = offsets[s0:s1 + 1] - offsets[s0]
    A, az = desc_chunk(zs, ps, offs, *basis_args(b))
    n_at = len(az)
    mol_of_atom = np.searchsorted(offs, np.arange(n_at), side="right") - 1
    Phi_blk = np.empty((n_chunk, offsets_col[-1]), dtype=np.float64)
    for e in range(5):
        a_ids = np.nonzero(az == e)[0]
        col_slice = slice(offsets_col[e], offsets_col[e + 1])
        if len(a_ids) == 0:
            Phi_blk[:, col_slice] = 0.0
            continue
        Xe = np.ascontiguousarray(A[a_ids])
        C = lm_list[e]
        d2 = np.matmul(Xe, C.T)
        d2 *= -2.0
        x2 = np.einsum("ij,ij->i", Xe, Xe)
        d2 += x2[:, None]
        d2 += c2s[e][None, :]
        np.maximum(d2, 0.0, out=d2)
        d2 *= -0.5 / (float(sig_e[e]) ** 2)
        np.exp(d2, out=d2)
        # Ke is d2 now; aggregate rows per molecule with parallel Numba
        m_ids = mol_of_atom[a_ids]
        cnts = np.bincount(m_ids, minlength=n_chunk).astype(np.int64)
        starts = np.zeros(n_chunk, dtype=np.int64)
        acc = 0
        for j in range(n_chunk):
            starts[j] = acc
            acc += int(cnts[j])
        Phi_blk[:, col_slice] = aggregate_ke(d2, starts, cnts, n_chunk)
    return Phi_blk


def predict_atomic_residual(z_flat, pos_flat, offsets, lm_list, sig_e, w, b, chunk=1024):
    n_mol = len(offsets) - 1
    m_per_e = [c.shape[0] for c in lm_list]
    offsets_col = np.cumsum([0] + m_per_e)
    c2s = [np.sum(c * c, axis=1) for c in lm_list]
    preds = np.empty(n_mol, dtype=np.float64)
    for s0 in range(0, n_mol, chunk):
        s1 = min(n_mol, s0 + chunk)
        Pb = phi_block(z_flat, pos_flat, offsets, s0, s1, lm_list, sig_e, c2s, offsets_col, b)
        preds[s0:s1] = Pb @ w
    return preds


def accumulate_gram(z_flat, pos_flat, offsets, lm_list, sig_e, b, target, chunk=2048):
    n_mol = len(offsets) - 1
    m_per_e = [c.shape[0] for c in lm_list]
    offsets_col = np.cumsum([0] + m_per_e)
    M_tot = int(offsets_col[-1])
    c2s = [np.sum(c * c, axis=1) for c in lm_list]
    G = np.zeros((M_tot, M_tot), dtype=np.float64, order="F")
    bvec = np.zeros(M_tot, dtype=np.float64)
    for s0 in range(0, n_mol, chunk):
        s1 = min(n_mol, s0 + chunk)
        Pb = phi_block(z_flat, pos_flat, offsets, s0, s1, lm_list, sig_e, c2s, offsets_col, b)
        G = dgemm(1.0, Pb, Pb, beta=1.0, c=G, trans_a=1, trans_b=0, overwrite_c=True)
        bvec += Pb.T @ target[s0:s1]
    return G, bvec
