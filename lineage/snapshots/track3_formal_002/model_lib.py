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
    "m_targets": [5000, 8500, 2800, 3000, 700],
    "alpha2": 0.4,          # weight fraction of median distance variance on 2-body block
    "denom_fast": 0.35,     # multiplier on median squared distance for sharp RBF component
    "denom_slow": 1.2,      # multiplier on median squared distance for broad RBF component
    "w_fast": 0.6,          # kernel mixture weight of sharp component
    "w_slow": 0.4,          # kernel mixture weight of broad component
    "pool_n_mols": 35000,
    "pool_max": 35000,      # max reservoir atoms per element for scaling estimation
    "fps_pool_max": 30000,  # max pool atoms per element for FPS
    "random_frac": 0.5,     # fraction of inducing points drawn at random (density-weighted)
    "chunk_mols": 2000,
    "holdout_frac": 0.06,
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


def select_mixed_inducing(X_scaled, m_z, rng, pool_max=30000, random_frac=0.5):
    n = X_scaled.shape[0]
    if n == 0 or m_z == 0:
        return np.zeros((0, X_scaled.shape[1]), dtype=np.float64)
    m_z = int(min(m_z, n)) if n < m_z else int(m_z)
    n_rand = int(round(m_z * random_frac))
    n_rand = min(n_rand, n)
    n_fps = m_z - n_rand
    C_fps = select_fps(X_scaled, n_fps, rng, pool_max=pool_max) if n_fps > 0 else np.zeros((0, X_scaled.shape[1]))
    if n_rand > 0:
        ridx = rng.choice(n, size=n_rand, replace=(n_rand > n))
        C_rand = X_scaled[ridx].copy()
    else:
        C_rand = np.zeros((0, X_scaled.shape[1]))
    return np.vstack([C_fps, C_rand]) if (len(C_fps) + len(C_rand)) > 0 else np.zeros((0, X_scaled.shape[1]))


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


def compute_kernel_block(Xz_scaled, C, cn2, den1, den2, wf, ws):
    m = C.shape[0]
    n = Xz_scaled.shape[0]
    Kz = np.empty((n, m), dtype=np.float64)
    for r0 in range(0, n, 4096):
        r1 = min(n, r0 + 4096)
        sub = Xz_scaled[r0:r1]
        d2 = sub @ C.T
        d2 *= -2.0
        xn = np.einsum("ij,ij->i", sub, sub)
        d2 += xn[:, None]
        d2 += cn2[None, :]
        np.maximum(d2, 0.0, out=d2)
        tmp = np.empty_like(d2)
        np.multiply(d2, -1.0 / den2, out=tmp)
        np.exp(tmp, out=tmp)
        if ws != 1.0:
            tmp *= ws
        np.multiply(d2, -1.0 / den1, out=d2)
        np.exp(d2, out=d2)
        if wf != 1.0:
            d2 *= wf
        d2 += tmp
        Kz[r0:r1] = d2
    return Kz


def build_molecular_features(e_flat, pos, offsets, basis, scales, centers, w_nys, den1s, den2s, wfs, wss, chunk_mols=2000):
    n_mol = len(offsets) - 1
    m_offsets = np.cumsum([0] + [0 if w is None else w.shape[1] for w in w_nys])
    M_tot = int(m_offsets[-1])
    P = np.empty((n_mol, M_tot), dtype=np.float64)
    for m0, m1, a0, a1, X in atomic_descriptors_chunked(e_flat, pos, offsets, basis, chunk_mols=chunk_mols):
        ncm = m1 - m0
        mol_counts = np.diff(offsets[m0:m1 + 1])
        atom_mol_local = np.repeat(np.arange(ncm, dtype=np.int32), mol_counts).astype(np.int32)
        e_chunk = e_flat[a0:a1]
        for z in range(5):
            W = w_nys[z]
            if W is None or W.shape[1] == 0:
                P[m0:m1, m_offsets[z]:m_offsets[z + 1]] = 0.0
                continue
            C = centers[z]
            idx_z = np.flatnonzero(e_chunk == z)
            if len(idx_z) == 0:
                P[m0:m1, m_offsets[z]:m_offsets[z + 1]] = 0.0
                continue
            Xz = X[idx_z] * scales[z][None, :]
            Kz = compute_kernel_block(Xz, C, np.einsum("ij,ij->i", C, C), den1s[z], den2s[z], wfs[z], wss[z])
            mz_local = atom_mol_local[idx_z]
            S = sparse.csr_matrix(
                (np.ones(len(idx_z), dtype=np.float64), (mz_local, np.arange(len(idx_z), dtype=np.int32))),
                shape=(ncm, len(idx_z)),
            )
            Phi = S @ Kz
            P[m0:m1, m_offsets[z]:m_offsets[z + 1]] = Phi @ W
    return P
