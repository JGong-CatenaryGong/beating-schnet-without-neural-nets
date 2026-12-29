"""Core non-neural model library: many-body atomic descriptors + multi-scale Gaussian local kernel
with FPS inducing environments and Nyström molecular-sum features.

All features and linear algebra are end-to-end float64 and invariant to atom permutation,
molecular rotation, translation, and molecule order.
"""
from __future__ import annotations

import numpy as np
from numba import njit, prange
from scipy import sparse
from scipy.linalg import eigh, cho_factor, cho_solve

ELEMENTS = np.array([1, 6, 7, 8, 9], dtype=np.int64)
N_EL = 5

PAIR_CH = np.zeros((5, 5), dtype=np.int64)
_c = 0
for _a in range(5):
    for _b in range(_a, 5):
        PAIR_CH[_a, _b] = _c
        PAIR_CH[_b, _a] = _c
        _c += 1
N_PAIR = 15

DEFAULT_CONFIG = {
    "m_centers": [2300, 4100, 1500, 1500, 500],
    "alpha2": 0.45,
    "rms_floor": 0.10,
    "denom_sharp": 0.32,
    "denom_med": 1.2,
    "pool_n_mols": 30000,
    "pool_max": 30000,
    "fps_pool_max": 30000,
    "chunk_mols": 2000,
    "holdout_frac": 0.08,
    "m_g": 2000,
    "den_g1": 0.7,
    "den_g2": 2.0,
}


def z_to_eidx(z_flat):
    out = np.zeros(len(z_flat), dtype=np.int64)
    for k, e in enumerate(ELEMENTS):
        out[z_flat == e] = k
    return out


def build_basis():
    mu_r2 = np.concatenate([np.linspace(0.70, 2.50, 24), np.linspace(2.70, 5.80, 16)])
    sr2 = np.concatenate([np.full(24, 0.06), np.full(16, 0.18)])
    inv_sr2 = 1.0 / sr2

    mu_r3 = np.array([1.00, 1.38, 1.80, 2.30, 2.90, 3.55], dtype=np.float64)
    inv_sr3 = np.full(len(mu_r3), 1.0 / 0.32)
    n_r3 = len(mu_r3)
    pp, pq = [], []
    for p in range(n_r3):
        for q in range(p, n_r3):
            pp.append(p)
            pq.append(q)
    pp = np.array(pp, dtype=np.int64)
    pq = np.array(pq, dtype=np.int64)

    mu_th3 = np.linspace(0.0, np.pi, 10)
    inv_sth3 = np.full(len(mu_th3), 1.0 / 0.25)

    rcut2 = 6.0
    rcut3 = 4.2
    return (mu_r2, inv_sr2, rcut2, mu_r3, inv_sr3, pp, pq, mu_th3, inv_sth3, rcut3)


@njit(parallel=True, cache=True)
def compute_descriptors(e_flat, pos, offsets, mu_r2, inv_sr2, rcut2, mu_r3, inv_sr3, pp, pq, mu_th3, inv_sth3, rcut3, pair_ch):
    n_mol = len(offsets) - 1
    n_r2 = len(mu_r2)
    n_r3 = len(mu_r3)
    n_th3 = len(mu_th3)
    n_rp = len(pp)
    n_b3 = n_rp * n_th3
    d2 = 5 * n_r2
    dim = d2 + 15 * n_b3
    n_atoms = len(e_flat)
    out = np.zeros((n_atoms, dim), dtype=np.float64)

    inv_rcut2 = np.pi / rcut2
    inv_rcut3 = np.pi / rcut3
    rcut2_sq = rcut2 * rcut2
    rcut3_sq = rcut3 * rcut3

    for m in prange(n_mol):
        start = offsets[m]
        end = offsets[m + 1]
        cap = end - start + 1
        nb_dx = np.empty(cap, dtype=np.float64)
        nb_dy = np.empty(cap, dtype=np.float64)
        nb_dz = np.empty(cap, dtype=np.float64)
        nb_r = np.empty(cap, dtype=np.float64)
        nb_e = np.empty(cap, dtype=np.int64)
        nb_g = np.empty(cap * n_r3, dtype=np.float64)
        tbas = np.empty(n_th3, dtype=np.float64)
        rp = np.empty(n_rp, dtype=np.float64)

        for a in range(start, end):
            ax = pos[a, 0]
            ay = pos[a, 1]
            az = pos[a, 2]
            row = out[a]
            k_nb = 0

            for j in range(start, end):
                if j == a:
                    continue
                dx = pos[j, 0] - ax
                dy = pos[j, 1] - ay
                dz = pos[j, 2] - az
                r2 = dx * dx + dy * dy + dz * dz
                if r2 < rcut2_sq:
                    r = np.sqrt(r2)
                    ej = e_flat[j]
                    fcut = 0.5 * (np.cos(inv_rcut2 * r) + 1.0)
                    base = ej * n_r2
                    for n in range(n_r2):
                        dr = (r - mu_r2[n]) * inv_sr2[n]
                        if dr * dr < 36.0:
                            row[base + n] += np.exp(-0.5 * dr * dr) * fcut
                    if r2 < rcut3_sq:
                        fcut3 = 0.5 * (np.cos(inv_rcut3 * r) + 1.0)
                        nb_dx[k_nb] = dx
                        nb_dy[k_nb] = dy
                        nb_dz[k_nb] = dz
                        nb_r[k_nb] = r
                        nb_e[k_nb] = ej
                        gbase = k_nb * n_r3
                        for n in range(n_r3):
                            dr = (r - mu_r3[n]) * inv_sr3[n]
                            if dr * dr < 36.0:
                                nb_g[gbase + n] = np.exp(-0.5 * dr * dr) * fcut3
                            else:
                                nb_g[gbase + n] = 0.0
                        k_nb += 1

            for i in range(k_nb):
                ei = nb_e[i]
                ri = nb_r[i]
                dxi = nb_dx[i]
                dyi = nb_dy[i]
                dzi = nb_dz[i]
                gbi = i * n_r3
                for j in range(i + 1, k_nb):
                    ej = nb_e[j]
                    rj = nb_r[j]
                    cos_t = (dxi * nb_dx[j] + dyi * nb_dy[j] + dzi * nb_dz[j]) / (ri * rj)
                    if cos_t > 1.0:
                        cos_t = 1.0
                    elif cos_t < -1.0:
                        cos_t = -1.0
                    theta = np.arccos(cos_t)
                    for b in range(n_th3):
                        dt = (theta - mu_th3[b]) * inv_sth3[b]
                        if dt * dt < 36.0:
                            tbas[b] = np.exp(-0.5 * dt * dt)
                        else:
                            tbas[b] = 0.0
                    gbj = j * n_r3
                    for m2 in range(n_rp):
                        p = pp[m2]
                        q = pq[m2]
                        if p == q:
                            rp[m2] = nb_g[gbi + p] * nb_g[gbj + p]
                        else:
                            rp[m2] = nb_g[gbi + p] * nb_g[gbj + q] + nb_g[gbi + q] * nb_g[gbj + p]
                    ch = pair_ch[ei, ej]
                    bbase = d2 + ch * n_b3
                    for m2 in range(n_rp):
                        v = rp[m2]
                        o = bbase + m2 * n_th3
                        for b in range(n_th3):
                            row[o + b] += v * tbas[b]

    return out


def atomic_descriptors_chunked(e_flat, pos, offsets, basis, chunk_mols=2000):
    n_mol = len(offsets) - 1
    for m0 in range(0, n_mol, chunk_mols):
        m1 = min(n_mol, m0 + chunk_mols)
        a0 = int(offsets[m0])
        a1 = int(offsets[m1])
        sub_off = offsets[m0:m1 + 1] - a0
        X = compute_descriptors(
            e_flat[a0:a1], pos[a0:a1], sub_off,
            basis[0], basis[1], basis[2], basis[3], basis[4], basis[5], basis[6],
            basis[7], basis[8], basis[9], PAIR_CH,
        )
        yield m0, m1, a0, a1, X


def sqdist_from_prod(X, C, c_norm2):
    x_norm2 = np.einsum("ij,ij->i", X, X)
    d2 = x_norm2[:, None] + c_norm2[None, :] - 2.0 * (X @ C.T)
    np.maximum(d2, 0.0, out=d2)
    return d2





def select_fps(X_scaled, m_z, rng, pool_max=24000):
    n = X_scaled.shape[0]
    if n == 0 or m_z == 0:
        return np.zeros((0, X_scaled.shape[1]), dtype=np.float64)
    if n <= m_z:
        idx = rng.choice(n, size=m_z, replace=True)
        return X_scaled[idx].copy()
    if n > pool_max:
        pidx = rng.choice(n, size=pool_max, replace=False)
        pool = np.ascontiguousarray(X_scaled[pidx])
    else:
        pool = X_scaled
    P = pool.shape[0]
    sq = np.einsum("ij,ij->i", pool, pool)
    chosen = np.empty(m_z, dtype=np.int64)
    cur = int(rng.integers(0, P))
    min_d2 = np.full(P, np.inf, dtype=np.float64)
    for k in range(m_z):
        chosen[k] = cur
        dots = pool @ pool[cur]
        d2 = sq + sq[cur] - 2.0 * dots
        np.minimum(min_d2, d2, out=min_d2)
        cur = int(np.argmax(min_d2))
    return pool[chosen].copy()


def median_sqdist(X_scaled, rng, sample_n=2500):
    n = X_scaled.shape[0]
    if n < 2:
        return 1.0
    idx = rng.choice(n, size=min(sample_n, n), replace=False)
    S = X_scaled[idx]
    vals = []
    for i0 in range(0, len(S), 500):
        S_sub = S[i0:i0 + 500]
        xn = np.einsum("ij,ij->i", S_sub, S_sub)
        cn = np.einsum("ij,ij->i", S, S)
        d2 = xn[:, None] + cn[None, :] - 2.0 * (S_sub @ S.T)
        np.maximum(d2, 0.0, out=d2)
        rows = np.arange(i0, min(len(S), i0 + 500))
        mask = np.arange(len(S))[None, :] > rows[:, None]
        vals.append(d2[mask])
    allv = np.concatenate(vals)
    return float(np.median(allv)) if len(allv) else 1.0


def composition_from_e(e_flat, offsets):
    n_mol = len(offsets) - 1
    atom_mol = np.repeat(np.arange(n_mol, dtype=np.int64), np.diff(offsets))
    E = np.empty((n_mol, 5), dtype=np.float64)
    for k in range(5):
        E[:, k] = np.bincount(atom_mol, weights=(e_flat == k).astype(np.float64), minlength=n_mol)
    return E


def build_dual_features(e_flat, pos, offsets, basis, scales, centers, den_sharp, den_med, chunk_mols=2000):
    """Unwhitened molecular kernel features at two bandwidths, concatenated as [P_sharp, P_med]."""
    n_mol = len(offsets) - 1
    m_widths = [int(c.shape[0]) for c in centers]
    m_c_tot = sum(m_widths)
    c_offsets = np.cumsum([0] + m_widths)
    P = np.empty((n_mol, 2 * m_c_tot), dtype=np.float64)
    for m0, m1, a0, a1, X in atomic_descriptors_chunked(e_flat, pos, offsets, basis, chunk_mols=chunk_mols):
        ncm = m1 - m0
        mol_counts = np.diff(offsets[m0:m1 + 1])
        atom_mol_local = np.repeat(np.arange(ncm, dtype=np.int32), mol_counts).astype(np.int32)
        e_chunk = e_flat[a0:a1]
        for z in range(5):
            C = centers[z]
            mz = m_widths[z]
            if mz == 0:
                P[m0:m1, c_offsets[z]:c_offsets[z + 1]] = 0.0
                P[m0:m1, m_c_tot + c_offsets[z]:m_c_tot + c_offsets[z + 1]] = 0.0
                continue
            idx_z = np.flatnonzero(e_chunk == z)
            if len(idx_z) == 0:
                P[m0:m1, c_offsets[z]:c_offsets[z + 1]] = 0.0
                P[m0:m1, m_c_tot + c_offsets[z]:m_c_tot + c_offsets[z + 1]] = 0.0
                continue
            Xz = X[idx_z] * scales[z][None, :]
            cn2 = np.einsum("ij,ij->i", C, C)
            K1 = np.empty((len(idx_z), mz), dtype=np.float64)
            K2 = np.empty((len(idx_z), mz), dtype=np.float64)
            inv_d1 = -1.0 / den_sharp[z]
            inv_d2 = -1.0 / den_med[z]
            for r0 in range(0, len(idx_z), 4096):
                r1 = min(len(idx_z), r0 + 4096)
                sub = Xz[r0:r1]
                d2 = sub @ C.T
                d2 *= -2.0
                xn = np.einsum("ij,ij->i", sub, sub)
                d2 += xn[:, None]
                d2 += cn2[None, :]
                np.maximum(d2, 0.0, out=d2)
                np.multiply(d2, inv_d2, out=K2[r0:r1])
                np.exp(K2[r0:r1], out=K2[r0:r1])
                np.multiply(d2, inv_d1, out=d2)
                np.exp(d2, out=d2)
                K1[r0:r1] = d2
            mz_local = atom_mol_local[idx_z]
            S = sparse.csr_matrix(
                (np.ones(len(idx_z), dtype=np.float64), (mz_local, np.arange(len(idx_z), dtype=np.int32))),
                shape=(ncm, len(idx_z)),
            )
            P[m0:m1, c_offsets[z]:c_offsets[z + 1]] = S @ K1
            P[m0:m1, m_c_tot + c_offsets[z]:m_c_tot + c_offsets[z + 1]] = S @ K2
    return P


Z_VALS = np.array([1.0, 6.0, 7.0, 8.0, 9.0], dtype=np.float64)


def build_global_basis():
    mu_r2 = np.linspace(0.70, 5.60, 30)
    inv_sr2 = np.full(30, 1.0 / 0.13)
    rcut2 = 6.0
    mu_rb3 = np.linspace(0.9, 3.3, 8)
    inv_srb3 = np.full(8, 1.0 / 0.28)
    mu_th3 = np.linspace(0.0, np.pi, 6)
    inv_sth3 = np.full(6, 1.0 / 0.42)
    rcut3 = 3.6
    return (mu_r2, inv_sr2, rcut2, mu_rb3, inv_srb3, mu_th3, inv_sth3, rcut3)


@njit(parallel=True, cache=True)
def compute_global_descriptors(e_flat, pos, offsets, mu_r2, inv_sr2, rcut2, mu_rb3, inv_srb3, mu_th3, inv_sth3, rcut3, pair_ch):
    n_mol = len(offsets) - 1
    n_r2 = len(mu_r2)
    n_rb3 = len(mu_rb3)
    n_th3 = len(mu_th3)
    n_b3 = n_rb3 * n_th3
    d_coul = 15
    d2g = 15 * n_r2 + d_coul
    dim = d2g + 15 * n_b3 + 32
    out = np.zeros((n_mol, dim), dtype=np.float64)
    inv_rc2 = np.pi / rcut2
    inv_rc3 = np.pi / rcut3
    rc2sq = rcut2 * rcut2
    rc3sq = rcut3 * rcut3

    for m in prange(n_mol):
        start = offsets[m]
        end = offsets[m + 1]
        n = end - start
        cap = n + 1
        Cm = np.zeros((n, n), dtype=np.float64)
        for a_loc in range(n):
            z_a = Z_VALS[e_flat[start + a_loc]]
            Cm[a_loc, a_loc] = 0.5 * (z_a ** 2.4)

        row = out[m]
        nb_dx = np.empty(cap, dtype=np.float64)
        nb_dy = np.empty(cap, dtype=np.float64)
        nb_dz = np.empty(cap, dtype=np.float64)
        nb_r = np.empty(cap, dtype=np.float64)
        nb_e = np.empty(cap, dtype=np.int64)
        tbas = np.empty(n_th3, dtype=np.float64)

        for i_loc in range(n):
            a = start + i_loc
            ax = pos[a, 0]
            ay = pos[a, 1]
            az = pos[a, 2]
            for j_loc in range(i_loc + 1, n):
                j = start + j_loc
                dx = pos[j, 0] - ax
                dy = pos[j, 1] - ay
                dz = pos[j, 2] - az
                r2 = dx * dx + dy * dy + dz * dz
                r_all = np.sqrt(r2)
                ei = e_flat[a]
                ej = e_flat[j]
                zj = Z_VALS[ej]
                zi = Z_VALS[ei]
                Cm[i_loc, j_loc] = zi * zj / r_all
                Cm[j_loc, i_loc] = zi * zj / r_all
                ch = pair_ch[ei, ej]
                row[15 * n_r2 + ch] += zi * zj / (r_all + 1e-6)
                if r2 < rc2sq:
                    r = r_all
                    fcut = 0.5 * (np.cos(inv_rc2 * r) + 1.0)
                    base = ch * n_r2
                    for b in range(n_r2):
                        dr = (r - mu_r2[b]) * inv_sr2[b]
                        if dr * dr < 36.0:
                            row[base + b] += np.exp(-0.5 * dr * dr) * fcut

            k_nb = 0
            for j in range(start, end):
                if j == a:
                    continue
                dx = pos[j, 0] - ax
                dy = pos[j, 1] - ay
                dz = pos[j, 2] - az
                r2 = dx * dx + dy * dy + dz * dz
                if r2 < rc3sq:
                    nb_dx[k_nb] = dx
                    nb_dy[k_nb] = dy
                    nb_dz[k_nb] = dz
                    nb_r[k_nb] = np.sqrt(r2)
                    nb_e[k_nb] = e_flat[j]
                    k_nb += 1
            for u in range(k_nb):
                for v in range(u + 1, k_nb):
                    ri = nb_r[u]
                    rj = nb_r[v]
                    cos_t = (nb_dx[u] * nb_dx[v] + nb_dy[u] * nb_dy[v] + nb_dz[u] * nb_dz[v]) / (ri * rj)
                    if cos_t > 1.0:
                        cos_t = 1.0
                    elif cos_t < -1.0:
                        cos_t = -1.0
                    theta = np.arccos(cos_t)
                    for b in range(n_th3):
                        dt = (theta - mu_th3[b]) * inv_sth3[b]
                        if dt * dt < 36.0:
                            tbas[b] = np.exp(-0.5 * dt * dt)
                        else:
                            tbas[b] = 0.0
                    rb = 0.5 * (ri + rj)
                    fcr = 0.5 * (np.cos(inv_rc3 * ri) + 1.0) * 0.5 * (np.cos(inv_rc3 * rj) + 1.0)
                    ch3 = pair_ch[nb_e[u], nb_e[v]]
                    bbase = d2g + ch3 * n_b3
                    for q in range(n_rb3):
                        drr = (rb - mu_rb3[q]) * inv_srb3[q]
                        g = np.exp(-0.5 * drr * drr) * fcr if drr * drr < 36.0 else 0.0
                        o = bbase + q * n_th3
                        for b in range(n_th3):
                            row[o + b] += g * tbas[b]

        ev = np.linalg.eigvalsh(Cm)
        for k in range(min(n, 32)):
            row[d2g + 15 * n_b3 + k] = ev[n - 1 - k]
    return out



@njit(parallel=True, cache=True)
def compute_global_descriptors(e_flat, pos, offsets, mu_r2, inv_sr2, rcut2, mu_rb3, inv_srb3, mu_th3, inv_sth3, rcut3, pair_ch):
    n_mol = len(offsets) - 1
    n_r2 = len(mu_r2)
    n_rb3 = len(mu_rb3)
    n_th3 = len(mu_th3)
    n_b3 = n_rb3 * n_th3
    d_coul = 15
    d2g = 15 * n_r2 + d_coul
    dim = d2g + 15 * n_b3 + 32
    out = np.zeros((n_mol, dim), dtype=np.float64)
    inv_rc2 = np.pi / rcut2
    inv_rc3 = np.pi / rcut3
    rc2sq = rcut2 * rcut2
    rc3sq = rcut3 * rcut3

    for m in prange(n_mol):
        start = offsets[m]
        end = offsets[m + 1]
        n = end - start
        cap = n + 1
        Cm = np.zeros((n, n), dtype=np.float64)
        for a_loc in range(n):
            z_a = Z_VALS[e_flat[start + a_loc]]
            Cm[a_loc, a_loc] = 0.5 * (z_a ** 2.4)

        row = out[m]
        nb_dx = np.empty(cap, dtype=np.float64)
        nb_dy = np.empty(cap, dtype=np.float64)
        nb_dz = np.empty(cap, dtype=np.float64)
        nb_r = np.empty(cap, dtype=np.float64)
        nb_e = np.empty(cap, dtype=np.int64)
        tbas = np.empty(n_th3, dtype=np.float64)

        for i_loc in range(n):
            a = start + i_loc
            ax = pos[a, 0]
            ay = pos[a, 1]
            az = pos[a, 2]
            for j_loc in range(i_loc + 1, n):
                j = start + j_loc
                dx = pos[j, 0] - ax
                dy = pos[j, 1] - ay
                dz = pos[j, 2] - az
                r2 = dx * dx + dy * dy + dz * dz
                r_all = np.sqrt(r2)
                ei = e_flat[a]
                ej = e_flat[j]
                zj = Z_VALS[ej]
                zi = Z_VALS[ei]
                Cm[i_loc, j_loc] = zi * zj / r_all
                Cm[j_loc, i_loc] = zi * zj / r_all
                ch = pair_ch[ei, ej]
                row[15 * n_r2 + ch] += zi * zj / (r_all + 1e-6)
                if r2 < rc2sq:
                    r = r_all
                    fcut = 0.5 * (np.cos(inv_rc2 * r) + 1.0)
                    base = ch * n_r2
                    for b in range(n_r2):
                        dr = (r - mu_r2[b]) * inv_sr2[b]
                        if dr * dr < 36.0:
                            row[base + b] += np.exp(-0.5 * dr * dr) * fcut

            k_nb = 0
            for j in range(start, end):
                if j == a:
                    continue
                dx = pos[j, 0] - ax
                dy = pos[j, 1] - ay
                dz = pos[j, 2] - az
                r2 = dx * dx + dy * dy + dz * dz
                if r2 < rc3sq:
                    nb_dx[k_nb] = dx
                    nb_dy[k_nb] = dy
                    nb_dz[k_nb] = dz
                    nb_r[k_nb] = np.sqrt(r2)
                    nb_e[k_nb] = e_flat[j]
                    k_nb += 1
            for u in range(k_nb):
                for v in range(u + 1, k_nb):
                    ri = nb_r[u]
                    rj = nb_r[v]
                    cos_t = (nb_dx[u] * nb_dx[v] + nb_dy[u] * nb_dy[v] + nb_dz[u] * nb_dz[v]) / (ri * rj)
                    if cos_t > 1.0:
                        cos_t = 1.0
                    elif cos_t < -1.0:
                        cos_t = -1.0
                    theta = np.arccos(cos_t)
                    for b in range(n_th3):
                        dt = (theta - mu_th3[b]) * inv_sth3[b]
                        if dt * dt < 36.0:
                            tbas[b] = np.exp(-0.5 * dt * dt)
                        else:
                            tbas[b] = 0.0
                    rb = 0.5 * (ri + rj)
                    fcr = 0.5 * (np.cos(inv_rc3 * ri) + 1.0) * 0.5 * (np.cos(inv_rc3 * rj) + 1.0)
                    ch3 = pair_ch[nb_e[u], nb_e[v]]
                    bbase = d2g + ch3 * n_b3
                    for q in range(n_rb3):
                        drr = (rb - mu_rb3[q]) * inv_srb3[q]
                        g = np.exp(-0.5 * drr * drr) * fcr if drr * drr < 36.0 else 0.0
                        o = bbase + q * n_th3
                        for b in range(n_th3):
                            row[o + b] += g * tbas[b]

        ev = np.linalg.eigvalsh(Cm)
        for k in range(min(n, 32)):
            row[d2g + 15 * n_b3 + k] = ev[n - 1 - k]
    return out




def global_descriptors_all(e_flat, pos, offsets, gbasis):
    return compute_global_descriptors(
        e_flat, pos, offsets,
        gbasis[0], gbasis[1], gbasis[2], gbasis[3], gbasis[4],
        gbasis[5], gbasis[6], gbasis[7], PAIR_CH,
    )


def compute_global_kernel_features(G_scaled, C_g, den1, den2):
    """Dual-bandwidth Gaussian molecular kernel features against inducing molecules C_g."""
    N = G_scaled.shape[0]
    M = C_g.shape[0]
    cn2 = np.einsum("ij,ij->i", C_g, C_g)
    gn2 = np.einsum("ij,ij->i", G_scaled, G_scaled)
    P1 = np.empty((N, M), dtype=np.float64)
    P2 = np.empty((N, M), dtype=np.float64)
    inv1 = -1.0 / den1
    inv2 = -1.0 / den2
    for r0 in range(0, N, 2048):
        r1 = min(N, r0 + 2048)
        sub = G_scaled[r0:r1]
        d2 = sub @ C_g.T
        d2 *= -2.0
        d2 += gn2[r0:r1, None]
        d2 += cn2[None, :]
        np.maximum(d2, 0.0, out=d2)
        np.multiply(d2, inv2, out=P2[r0:r1])
        np.exp(P2[r0:r1], out=P2[r0:r1])
        np.multiply(d2, inv1, out=P1[r0:r1])
        np.exp(P1[r0:r1], out=P1[r0:r1])
    return np.hstack([P1, P2])
