"""Broad-kernel local atomic features: Gaussian (dm_g * med_d) + Matern-5/2 (dm_m * med_d)
with unwhitened molecular kernel-sum features, pure-FPS inducing points (selected via
low-dim random projection for speed), and per-element descriptor scaling.
End-to-end float64; invariant to atom permutation, rotation, translation, molecule order.
"""
from __future__ import annotations

import numpy as np
from numba import njit, prange
from scipy import sparse

ELEMENTS = np.array([1, 6, 7, 8, 9], dtype=np.int64)
N_EL = 5

PAIR_CH = np.zeros((5, 5), dtype=np.int64)
_c = 0
for _a in range(5):
    for _b in range(_a, 5):
        PAIR_CH[_a, _b] = _c
        PAIR_CH[_b, _a] = _c
        _c += 1

DEFAULT_CONFIG = {
    "m_centers": [2300, 4100, 1500, 1500, 500],
    "alpha2": 0.45,
    "rms_floor": 0.10,
    "denom_gauss": 50.0,
    "denom_matern": 30.0,
    "pool_n_mols": 30000,
    "pool_max": 30000,
    "fps_method": "proj",
    "fps_pool_max": 30000,
    "fps_proj_dim": 512,
    "chunk_mols": 1500,
    "holdout_frac": 0.08,
}


def z_to_eidx(z_flat):
    out = np.zeros(len(z_flat), dtype=np.int64)
    for k, e in enumerate(ELEMENTS):
        out[z_flat == e] = k
    return out


def build_basis(cfg=None):
    if cfg is not None and "mu_r2" in cfg:
        mu_r2 = np.asarray(cfg["mu_r2"], dtype=np.float64)
        sr2 = np.asarray(cfg["sr2"], dtype=np.float64)
    else:
        mu_r2 = np.concatenate([np.linspace(0.72, 2.44, 32), np.linspace(2.60, 6.00, 16)])
        sr2 = np.concatenate([np.full(32, 0.048), np.full(16, 0.20)])
    inv_sr2 = 1.0 / sr2

    mu_r3 = np.array([0.95, 1.20, 1.45, 1.72, 2.05, 2.45, 2.95, 3.55], dtype=np.float64)
    sr3 = np.array([0.15, 0.15, 0.16, 0.17, 0.19, 0.22, 0.26, 0.30], dtype=np.float64)
    inv_sr3 = 1.0 / sr3
    n_r3 = len(mu_r3)
    pp, pq = [], []
    for p in range(n_r3):
        for q in range(p, n_r3):
            pp.append(p)
            pq.append(q)
    pp = np.array(pp, dtype=np.int64)
    pq = np.array(pq, dtype=np.int64)

    mu_th3 = np.linspace(0.0, np.pi, 14)
    inv_sth3 = np.full(len(mu_th3), 1.0 / 0.17)

    rcut2 = 6.2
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


def select_fps_projected(X_scaled, m_z, rng, pool_max=50000, proj_dim=256):
    """Farthest-point sampling over a pool of pool_max atoms, using distances in a
    random linear projection for speed. Returns original full-dimensional rows."""
    n = X_scaled.shape[0]
    dim = X_scaled.shape[1]
    if n == 0 or m_z == 0:
        return np.zeros((0, dim), dtype=np.float64)
    if n <= m_z:
        idx = rng.choice(n, size=m_z, replace=True)
        return np.ascontiguousarray(X_scaled[idx])
    if n > pool_max:
        pidx = rng.choice(n, size=pool_max, replace=False)
    else:
        pidx = np.arange(n)
    R = rng.standard_normal((dim, proj_dim)) / np.sqrt(float(proj_dim))
    P = len(pidx)
    pool_p = np.empty((P, proj_dim), dtype=np.float64)
    for i0 in range(0, P, 5000):
        i1 = min(P, i0 + 5000)
        pool_p[i0:i1] = X_scaled[pidx[i0:i1]] @ R
    sq = np.einsum("ij,ij->i", pool_p, pool_p)
    chosen = np.empty(m_z, dtype=np.int64)
    cur = int(rng.integers(0, P))
    min_d2 = np.full(P, np.inf, dtype=np.float64)
    for k in range(m_z):
        chosen[k] = cur
        dots = pool_p @ pool_p[cur]
        d2 = sq + sq[cur] - 2.0 * dots
        np.minimum(min_d2, d2, out=min_d2)
        cur = int(np.argmax(min_d2))
    orig_rows = pidx[chosen]
    return np.ascontiguousarray(X_scaled[orig_rows])


def select_exact_fps(X_scaled, m_z, rng, fps_pool_max=10000):
    """Exact unprojected farthest-point sampling on a subsampled pool of size fps_pool_max.

    Precomputes pairwise squared distances via blocked BLAS GEMM once (float64), avoiding
    m_z full-pool matrix-vector passes. Identical selection/RNG stream to iterative loop;
    D2 and pool copies are released on return, well before feature/Gram allocation.
    """
    n, dim = X_scaled.shape
    if n == 0 or m_z == 0:
        return np.zeros((0, dim), dtype=np.float64)
    if n <= m_z:
        idx = rng.choice(n, size=m_z, replace=True)
        return np.ascontiguousarray(X_scaled[idx])
    if n > fps_pool_max:
        pidx = rng.choice(n, size=fps_pool_max, replace=False)
        pool = np.ascontiguousarray(X_scaled[pidx])
        del pidx
    else:
        pool = np.ascontiguousarray(X_scaled)
    P = pool.shape[0]
    sq = np.einsum("ij,ij->i", pool, pool)
    D2 = np.empty((P, P), dtype=np.float64)
    for i0 in range(0, P, 2000):
        i1 = min(P, i0 + 2000)
        D2[i0:i1] = pool[i0:i1] @ pool.T
    D2 *= -2.0
    D2 += sq[:, None]
    D2 += sq[None, :]
    np.maximum(D2, 0.0, out=D2)
    np.fill_diagonal(D2, 0.0)
    del sq
    chosen = np.empty(m_z, dtype=np.int64)
    cur = int(rng.integers(0, P))
    min_d2 = np.full(P, np.inf, dtype=np.float64)
    for k in range(m_z):
        chosen[k] = cur
        np.minimum(min_d2, D2[cur], out=min_d2)
        cur = int(np.argmax(min_d2))
    out = np.ascontiguousarray(pool[chosen])
    del D2, pool, min_d2
    return out


def composition_from_e(e_flat, offsets):
    n_mol = len(offsets) - 1
    atom_mol = np.repeat(np.arange(n_mol, dtype=np.int64), np.diff(offsets))
    E = np.empty((n_mol, 5), dtype=np.float64)
    for k in range(5):
        E[:, k] = np.bincount(atom_mol, weights=(e_flat == k).astype(np.float64), minlength=n_mol)
    return E


def build_mixed_features(e_flat, pos, offsets, basis, scales, centers, den_g, den_m, chunk_mols=2000):
    """Molecular features [P_gauss | P_matern], each of width m_c_tot."""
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
        P[m0:m1, :] = 0.0
        for z in range(5):
            C = centers[z]
            mz = m_widths[z]
            if mz == 0:
                continue
            idx_z = np.flatnonzero(e_chunk == z)
            if len(idx_z) == 0:
                continue
            Xz = X[idx_z] * scales[z][None, :]
            cn2 = np.einsum("ij,ij->i", C, C)
            K1 = np.empty((len(idx_z), mz), dtype=np.float64)
            K2 = np.empty((len(idx_z), mz), dtype=np.float64)
            inv_dg = -1.0 / den_g[z]
            inv_dm = 1.0 / den_m[z]
            for r0 in range(0, len(idx_z), 4096):
                r1 = min(len(idx_z), r0 + 4096)
                sub = Xz[r0:r1]
                dd = sub @ C.T
                dd *= -2.0
                dd += np.einsum("ij,ij->i", sub, sub)[:, None]
                dd += cn2[None, :]
                np.maximum(dd, 0.0, out=dd)
                np.multiply(dd, inv_dg, out=K1[r0:r1])
                np.exp(K1[r0:r1], out=K1[r0:r1])
                x = np.sqrt(np.maximum(dd * inv_dm, 0.0))
                r = np.sqrt(5.0) * x
                K2[r0:r1] = (1.0 + r + (r * r) / 3.0) * np.exp(-r)
            mz_local = atom_mol_local[idx_z]
            S = sparse.csr_matrix(
                (np.ones(len(idx_z), dtype=np.float64), (mz_local, np.arange(len(idx_z), dtype=np.int32))),
                shape=(ncm, len(idx_z)),
            )
            P[m0:m1, c_offsets[z]:c_offsets[z + 1]] = S @ K1
            P[m0:m1, m_c_tot + c_offsets[z]:m_c_tot + c_offsets[z + 1]] = S @ K2
    return P
