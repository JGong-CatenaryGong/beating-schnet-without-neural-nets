"""Compact 2-body + 3-body atomic descriptors with per-element PCA compression and additive Gaussian kernel features."""
from __future__ import annotations

import numpy as np
from numba import njit, prange
from scipy.linalg.blas import dgemm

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
    mult=0.90,
    reg=4.0e-7,
    m_h=15800,
    m_c=19950,
    m_n=9100,
    m_o=10500,
    m_f=1650,
    fps_frac=0.60,
    pool_size=60000,
    pca_mols=16000,
    k_rad=64,
    k_ang=1024,
    chunk_mols=1024,
    soft_budget_s=850.0,
)


@njit(parallel=True, cache=True)
def desc_basis(z_flat, pos_flat, offsets, rad_c, rad_sig, r1_c, r1_sig, r2_c, r2_sig,
               cos_c, cos_sig, rc_rad, rc_ang):
    n_mol = offsets.shape[0] - 1
    total_atoms = offsets[n_mol]
    nr = rad_c.shape[0]
    n1, n2, nt = r1_c.shape[0], r2_c.shape[0], cos_c.shape[0]
    d_rad = 5 * nr
    blk = n1 * n2 * nt
    d_ang = 15 * blk
    rad_out = np.zeros((total_atoms, d_rad), dtype=np.float64)
    ang_out = np.zeros((total_atoms, d_ang), dtype=np.float64)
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
                        rad_out[row, b0 + k] += np.exp(-0.5 * d * d) * fc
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
                    b_base = ch * blk
                    for k1 in range(n1):
                        d1 = (rmin - r1_c[k1]) / r1_sig
                        if d1 < -3.5 or d1 > 3.5:
                            continue
                        g1 = np.exp(-0.5 * d1 * d1)
                        for k2 in range(n2):
                            d2 = (rmax - r2_c[k2]) / r2_sig
                            if d2 < -3.5 or d2 > 3.5:
                                continue
                            g2 = g1 * np.exp(-0.5 * d2 * d2) * w
                            br = b_base + (k1 * n2 + k2) * nt
                            for kt in range(nt):
                                dt = (cos_t - cos_c[kt]) / cos_sig
                                if dt > -3.5 and dt < 3.5:
                                    ang_out[row, br + kt] += g2 * np.exp(-0.5 * dt * dt)
    return rad_out, ang_out, atom_z


def default_basis():
    return dict(
        rad_c=np.linspace(0.65, 3.4, 28).astype(np.float64),
        rad_sig=np.float64(0.065),
        r1_c=np.linspace(0.75, 3.0, 6).astype(np.float64),
        r1_sig=np.float64(0.20),
        r2_c=np.linspace(0.85, 3.2, 6).astype(np.float64),
        r2_sig=np.float64(0.24),
        cos_c=np.linspace(-1.0, 1.0, 10).astype(np.float64),
        cos_sig=np.float64(0.13),
        rc_rad=np.float64(3.2),
        rc_ang=np.float64(3.2),
    )


def basis_args(b):
    return (
        b["rad_c"], b["rad_sig"], b["r1_c"], b["r1_sig"],
        b["r2_c"], b["r2_sig"], b["cos_c"], b["cos_sig"],
        b["rc_rad"], b["rc_ang"],
    )


def element_counts(z_flat, offsets):
    n_mol = len(offsets) - 1
    mol_of_atom = np.searchsorted(offsets, np.arange(len(z_flat)), side="right") - 1
    E = np.zeros((n_mol, 5), dtype=np.float64)
    for k, zv in enumerate((1, 6, 7, 8, 9)):
        E[:, k] = np.bincount(mol_of_atom[z_flat == zv], minlength=n_mol)
    return E


def fit_pca_models(z, p, off, b, max_mols=16000, k_rad=64, k_ang=1024, seed=0):
    """Fit per-element radial and angular PCA on training-fold atoms only (streamed covariance)."""
    n_tr = len(off) - 1
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(n_tr, min(max_mols, n_tr), replace=False))
    args_b = basis_args(b)
    nr = len(b["rad_c"])
    na_c = len(b["r1_c"]) * len(b["r2_c"]) * len(b["cos_c"])
    dr = 5 * nr
    da = 15 * na_c
    sums_r = [np.zeros(dr, dtype=np.float64) for _ in range(5)]
    sums_a = [np.zeros(da, dtype=np.float64) for _ in range(5)]
    gr = [np.zeros((dr, dr), dtype=np.float64) for _ in range(5)]
    ga = [np.zeros((da, da), dtype=np.float64) for _ in range(5)]
    cnts = np.zeros(5, dtype=np.int64)
    for s0 in range(0, len(idx), 1000):
        m_idx = idx[s0:s0 + 1000]
        lens = off[m_idx + 1] - off[m_idx]
        oo = np.zeros(len(m_idx) + 1, dtype=np.int64)
        oo[1:] = np.cumsum(lens)
        zs = np.concatenate([z[off[i]:off[i + 1]] for i in m_idx])
        ps = np.concatenate([p[off[i]:off[i + 1]] for i in m_idx])
        R, A, az = desc_basis(zs, ps, oo, *args_b)
        for e in range(5):
            ids = np.nonzero(az == e)[0]
            if len(ids) == 0:
                continue
            Xr = R[ids]
            Xa = A[ids]
            cnts[e] += len(ids)
            sums_r[e] += Xr.sum(0)
            sums_a[e] += Xa.sum(0)
            gr[e] += Xr.T @ Xr
            ga[e] += Xa.T @ Xa
        del R, A

    models = []
    for e in range(5):
        n_e = max(int(cnts[e]), 1)
        mu_r = sums_r[e] / n_e
        mu_a = sums_a[e] / n_e
        cr = gr[e] / n_e - np.outer(mu_r, mu_r)
        ca = ga[e] / n_e - np.outer(mu_a, mu_a)
        er, Vr = np.linalg.eigh(0.5 * (cr + cr.T))
        ea, Va = np.linalg.eigh(0.5 * (ca + ca.T))
        er = er[::-1]
        Vr = Vr[:, ::-1]
        ea = ea[::-1]
        Va = Va[:, ::-1]
        kr = min(k_rad, int(np.sum(er > max(1e-10, 1e-6 * er[0])))) if er[0] > 0 else 1
        ka = min(k_ang, int(np.sum(ea > max(1e-9, 1e-6 * ea[0])))) if ea[0] > 0 else 1
        kr = max(kr, 1)
        ka = max(ka, 1)
        models.append((
            mu_r.astype(np.float64),
            np.ascontiguousarray(Vr[:, :kr], dtype=np.float64),
            mu_a.astype(np.float64),
            np.ascontiguousarray(Va[:, :ka], dtype=np.float64),
        ))
    return models


def project_data(z, p, off, models, b, mol_offset=0):
    """Project molecules into per-element PCA space; returns proj_data[e] = (X_e, mol_local_ids_e, global_atom_ids_e) and E."""
    args_b = basis_args(b)
    n_mol = len(off) - 1
    bufs_X = [[] for _ in range(5)]
    bufs_m = [[] for _ in range(5)]
    bufs_g = [[] for _ in range(5)]
    E = np.zeros((n_mol, 5), dtype=np.float64)
    for s0 in range(0, n_mol, 1000):
        s1 = min(n_mol, s0 + 1000)
        zs = z[off[s0]:off[s1]]
        ps = p[off[s0]:off[s1]]
        oo = off[s0:s1 + 1] - off[s0]
        R, A, az = desc_basis(zs, ps, oo, *args_b)
        for e in range(5):
            ids = np.nonzero(az == e)[0]
            mu_r, Vr, mu_a, Va = models[e]
            kr = Vr.shape[1]
            ka = Va.shape[1]
            if len(ids):
                Pr = (R[ids] - mu_r) @ Vr
                Pa = (A[ids] - mu_a) @ Va
                Xe = np.hstack([Pr, Pa]).astype(np.float64)
                m_local = np.searchsorted(oo, ids, side="right") - 1
                me = m_local.astype(np.int64) + s0
                ge = (off[s0] + ids).astype(np.int64)
                E[s0:s1, e] = np.bincount(m_local, minlength=s1 - s0)
            else:
                Xe = np.zeros((0, kr + ka), dtype=np.float64)
                me = np.zeros(0, dtype=np.int64)
                ge = np.zeros(0, dtype=np.int64)
            bufs_X[e].append(Xe)
            bufs_m[e].append(me)
            bufs_g[e].append(ge)
        del R, A
    proj_data = []
    for e in range(5):
        Xe = np.vstack(bufs_X[e]) if bufs_X[e] else np.zeros((0, models[e][1].shape[1] + models[e][3].shape[1]))
        me = np.concatenate(bufs_m[e]) if bufs_m[e] else np.zeros(0, dtype=np.int64)
        ge = np.concatenate(bufs_g[e]) if bufs_g[e] else np.zeros(0, dtype=np.int64)
        proj_data.append((np.ascontiguousarray(Xe), me, ge))
    return proj_data, E


@njit(parallel=True, cache=True)
def ke_transform_aggregate(Ke, x2_slice, c2, inv2s, starts, counts, out):
    nc = len(starts)
    m_cols = Ke.shape[1]
    for j in prange(nc):
        st = starts[j]
        cnt = counts[j]
        if cnt == 0:
            for k in range(m_cols):
                out[j, k] = 0.0
            continue
        for r in range(cnt):
            idx = st + r
            x2i = x2_slice[idx]
            if r == 0:
                for k in range(m_cols):
                    v = -2.0 * Ke[idx, k] + x2i + c2[k]
                    if v < 0.0:
                        v = 0.0
                    out[j, k] = np.exp(v * inv2s)
            else:
                for k in range(m_cols):
                    v = -2.0 * Ke[idx, k] + x2i + c2[k]
                    if v < 0.0:
                        v = 0.0
                    out[j, k] += np.exp(v * inv2s)


@njit(parallel=True, cache=True)
def fps_indices(X, m, first):
    n = X.shape[0]
    d = X.shape[1]
    chosen = np.empty(m, dtype=np.int64)
    min_d2 = np.full(n, 1e30, dtype=np.float64)
    chosen[0] = first
    for i in prange(n):
        s = 0.0
        for k in range(d):
            v = X[i, k] - X[first, k]
            s += v * v
        min_d2[i] = s
    for j in range(1, m):
        best_i = 0
        best_v = -1.0
        for i in range(n):
            if min_d2[i] > best_v:
                best_v = min_d2[i]
                best_i = i
        chosen[j] = best_i
        for i in prange(n):
            s = 0.0
            for k in range(d):
                v = X[i, k] - X[best_i, k]
                s += v * v
            if s < min_d2[i]:
                min_d2[i] = s
    return chosen


def select_landmarks_from_proj(proj_data, m_targets, fps_frac, pool_size, seed, kr_list=None):
    """Select landmark indices in each element's projected descriptor array (FPS + random)."""
    lm_list = []
    for e in range(5):
        Xe_full = proj_data[e][0]
        n = Xe_full.shape[0]
        if n == 0:
            lm_list.append(np.zeros((0, Xe_full.shape[1]), dtype=np.float64))
            continue
        k_r_sub = min(kr_list[e], Xe_full.shape[1]) if kr_list is not None else min(64, Xe_full.shape[1])
        k_a_sub = min(192, max(Xe_full.shape[1] - k_r_sub, 0))
        Xe_view = np.hstack([Xe_full[:, :k_r_sub], Xe_full[:, k_r_sub:k_r_sub + k_a_sub]]) if k_a_sub > 0 else np.ascontiguousarray(Xe_full[:, :k_r_sub])
        rng_e = np.random.default_rng(int(seed) + 1000 + e)
        m_e = min(m_targets[e], n)
        n_fps = int(round(fps_frac * m_e))
        n_rand = m_e - n_fps
        pool_sz = min(pool_size, n)
        sub_pos = rng_e.choice(n, pool_sz, replace=False)
        Xsub = np.ascontiguousarray(Xe_view[sub_pos])
        del Xe_view
        n_fps_pool = min(n_fps, pool_sz)
        f_local = fps_indices(Xsub, max(n_fps_pool, 1), first=(17 * e + 3) % pool_sz)
        fps_pos = sub_pos[f_local[:n_fps_pool]]
        del Xsub
        avail = np.ones(n, dtype=bool)
        avail[fps_pos] = False
        avail_pos = np.nonzero(avail)[0]
        rand_pos = rng_e.choice(avail_pos, min(n_rand, len(avail_pos)), replace=False)
        chosen = np.concatenate([rand_pos, fps_pos]) if len(fps_pos) else rand_pos
        lm_list.append(np.ascontiguousarray(Xe_full[chosen], dtype=np.float64))
    return lm_list


def med_sig(lm_list, mult=1.0, n_ref=400):
    sig = np.zeros(5, dtype=np.float64)
    for e in range(5):
        C = lm_list[e]
        if len(C) == 0:
            sig[e] = 1.0
            continue
        Csub = C[:min(n_ref, len(C))]
        d2 = np.maximum(np.sum(Csub * Csub, 1)[:, None] + np.sum(Csub * Csub, 1)[None, :] - 2.0 * (Csub @ Csub.T), 0.0)
        nz = d2[d2 > 1e-12]
        sig[e] = float(np.sqrt(np.median(nz))) if len(nz) else 1.0
    return sig * float(mult)


class PhiBuilder:
    def __init__(self, proj_data, lm_list, n_mol_range, mol_offset=0, chunk_mols=1024):
        self.proj_data = proj_data
        self.mol_offset = mol_offset
        self.n_mol_range = n_mol_range
        self.chunk_mols = chunk_mols
        self.M_per = [c.shape[0] for c in lm_list]
        self.offs_col = np.cumsum([0] + self.M_per)
        self.M_tot = int(self.offs_col[-1])
        self.x2 = [np.einsum("ij,ij->i", proj_data[e][0], proj_data[e][0]) if len(proj_data[e][0]) else np.zeros(0, dtype=np.float64) for e in range(5)]
        self.n_chunks = (n_mol_range + chunk_mols - 1) // chunk_mols
        self.chunk_info = []
        max_na = np.zeros(5, dtype=np.int64)
        for ci in range(self.n_chunks):
            s0 = ci * chunk_mols
            s1 = min(n_mol_range, s0 + chunk_mols)
            info = []
            for e in range(5):
                Xe, me, _ = proj_data[e]
                a0 = int(np.searchsorted(me, mol_offset + s0, side="left"))
                a1 = int(np.searchsorted(me, mol_offset + s1, side="left"))
                info.append((a0, a1))
                if a1 - a0 > max_na[e]:
                    max_na[e] = a1 - a0
            self.chunk_info.append((s0, s1, info))
        self.bufs = [np.empty((int(max_na[e]), self.M_per[e]), dtype=np.float64) if max_na[e] > 0 else None for e in range(5)]
        for e in range(5):
            if self.bufs[e] is not None:
                self.bufs[e][:] = 0.0
        self.P_out = np.empty((self.chunk_mols, self.M_tot), dtype=np.float64)
        self.meta = []
        for s0, s1, info in self.chunk_info:
            nc = s1 - s0
            mets = []
            for e in range(5):
                a0, a1 = info[e]
                if a1 > a0:
                    mb = self.proj_data[e][1][a0:a1] - (self.mol_offset + s0)
                    cnts = np.bincount(mb, minlength=nc).astype(np.int64)
                else:
                    cnts = np.zeros(nc, dtype=np.int64)
                starts = np.zeros(nc, dtype=np.int64)
                acc = 0
                for j in range(nc):
                    starts[j] = acc
                    acc += int(cnts[j])
                mets.append((starts, cnts))
            self.meta.append(mets)

    def set_lm(self, lm_list, sig_e):
        self.CT = [np.ascontiguousarray(c.T) for c in lm_list]
        self.c2 = [np.sum(c * c, axis=1) for c in lm_list]
        self.inv2s = [-0.5 / (float(s) ** 2) for s in sig_e]

    def fill_chunk(self, ci):
        s0, s1, info = self.chunk_info[ci]
        nc = s1 - s0
        offs_col = self.offs_col
        out = self.P_out
        for e in range(5):
            a0, a1 = info[e]
            cs = slice(offs_col[e], offs_col[e + 1])
            if a1 <= a0:
                out[:nc, cs] = 0.0
                continue
            Xe = self.proj_data[e][0]
            Ke = self.bufs[e][:a1 - a0]
            np.matmul(Xe[a0:a1], self.CT[e], out=Ke)
            starts, cnts = self.meta[ci][e]
            ke_transform_aggregate(Ke, self.x2[e][a0:a1], self.c2[e], self.inv2s[e], starts, cnts, out[:nc, cs])
        return out[:nc]


def phi_from_raw_chunk(z_c, p_c, off_c, models, b, lm_list, CT, c2, inv2s):
    R, A, az = desc_basis(z_c, p_c, off_c, *basis_args(b))
    n_mol = len(off_c) - 1
    M_per = [c.shape[0] for c in lm_list]
    co = np.cumsum([0] + M_per)
    Phi = np.empty((n_mol, int(co[-1])), dtype=np.float64)
    for e in range(5):
        cs = slice(co[e], co[e + 1])
        ids = np.nonzero(az == e)[0]
        if len(ids) == 0:
            Phi[:, cs] = 0.0
            continue
        mu_r, Vr, mu_a, Va = models[e]
        Xe = np.hstack([(R[ids] - mu_r) @ Vr, (A[ids] - mu_a) @ Va])
        Ke = Xe @ CT[e]
        x2 = np.einsum("ij,ij->i", Xe, Xe)
        mb = np.searchsorted(off_c, ids, side="right") - 1
        cnts = np.bincount(mb, minlength=n_mol).astype(np.int64)
        starts = np.zeros(n_mol, dtype=np.int64)
        acc = 0
        for j in range(n_mol):
            starts[j] = acc
            acc += int(cnts[j])
        ke_transform_aggregate(Ke, x2, c2[e], inv2s[e], starts, cnts, Phi[:, cs])
    del R, A
    return Phi


class StreamPhiBuilder:
    """Computes projected atomic Gaussian kernel Phi blocks directly from raw coordinates per chunk."""
    def __init__(self, z, p, off, models, b, lm_list, sig_e, chunk_mols=1024, mol_offset=0):
        self.z = z
        self.p = p
        self.off = off
        self.models = models
        self.args_b = basis_args(b)
        self.chunk_mols = chunk_mols
        self.mol_offset = mol_offset
        self.n_mol = len(off) - 1 - mol_offset
        self.M_per = [c.shape[0] for c in lm_list]
        self.offs_col = np.cumsum([0] + self.M_per)
        self.M_tot = int(self.offs_col[-1])
        self.CT = [np.ascontiguousarray(c.T) for c in lm_list]
        self.c2 = [np.sum(c * c, axis=1) for c in lm_list]
        self.set_sig(sig_e)
        # Precompute element atom indices & molecule aggregation per chunk from z only
        self.n_chunks = (self.n_mol + chunk_mols - 1) // chunk_mols
        self.chunk_meta = []
        max_na = np.zeros(5, dtype=np.int64)
        z_elem_all = ZMAP[z]
        for ci in range(self.n_chunks):
            s0 = ci * chunk_mols
            s1 = min(self.n_mol, s0 + chunk_mols)
            nc = s1 - s0
            a_s = off[mol_offset + s0] - off[mol_offset]
            a_e = off[mol_offset + s1] - off[mol_offset]
            z_c = z_elem_all[a_s:a_e]
            offs_local = off[mol_offset + s0:mol_offset + s1 + 1] - off[mol_offset + s0]
            mets = []
            for e in range(5):
                ids = np.nonzero(z_c == e)[0]
                na = len(ids)
                if na > max_na[e]:
                    max_na[e] = na
                if na:
                    mb = np.searchsorted(offs_local, ids, side="right") - 1
                    cnts = np.bincount(mb, minlength=nc).astype(np.int64)
                else:
                    cnts = np.zeros(nc, dtype=np.int64)
                starts = np.zeros(nc, dtype=np.int64)
                acc = 0
                for j in range(nc):
                    starts[j] = acc
                    acc += int(cnts[j])
                mets.append((ids, starts, cnts))
            self.chunk_meta.append((s0, s1, mets))
        self.bufs = [np.empty((int(max_na[e]), self.M_per[e]), dtype=np.float64) if max_na[e] > 0 else None for e in range(5)]
        for e in range(5):
            if self.bufs[e] is not None:
                self.bufs[e][:] = 0.0
        self.P_out = np.empty((chunk_mols, self.M_tot), dtype=np.float64)

    def set_sig(self, sig_e):
        self.inv2s = [-0.5 / (float(s) ** 2) for s in sig_e]

    def fill_chunk(self, ci):
        s0, s1, mets = self.chunk_meta[ci]
        nc = s1 - s0
        off0 = self.off[self.mol_offset + s0]
        off1 = self.off[self.mol_offset + s1]
        zs = self.z[off0:off1]
        ps = self.p[off0:off1]
        oo = self.off[self.mol_offset + s0:self.mol_offset + s1 + 1] - off0
        R, A, az = desc_basis(zs, ps, oo, *self.args_b)
        out = self.P_out
        offs_col = self.offs_col
        for e in range(5):
            cs = slice(offs_col[e], offs_col[e + 1])
            ids, starts, cnts = mets[e]
            if len(ids) == 0:
                out[:nc, cs] = 0.0
                continue
            mu_r, Vr, mu_a, Va = self.models[e]
            Xe = np.hstack([(R[ids] - mu_r) @ Vr, (A[ids] - mu_a) @ Va])
            na = len(ids)
            Ke = self.bufs[e][:na]
            np.matmul(Xe, self.CT[e], out=Ke)
            x2 = np.einsum("ij,ij->i", Xe, Xe)
            ke_transform_aggregate(Ke, x2, self.c2[e], self.inv2s[e], starts, cnts, out[:nc, cs])
            del Xe
        del R, A
        return out[:nc]


@njit(parallel=True, cache=True)
def mirror_upper_to_lower(G):
    n = G.shape[0]
    for i in prange(n):
        for j in range(i + 1, n):
            G[j, i] = G[i, j]
