"""Train sparse additive atomic Gaussian KRR with mixed landmarks and Huber-L1 IRLS."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import numpy as np
from numba import njit, prange
from scipy.linalg.blas import dgemm
from scipy.linalg.lapack import dpotrf, dpotrs

from model_core import (
    DEFAULT_PARAMS,
    default_basis,
    basis_args,
    desc_chunk,
    element_counts,
    phi_block,
)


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


def load_flat(path):
    d = np.load(path, allow_pickle=False)
    return (
        np.asarray(d["z_flat"], dtype=np.int16),
        np.asarray(d["pos_flat"], dtype=np.float64),
        np.asarray(d["offsets"], dtype=np.int64),
        np.asarray(d["y_u0_ev"], dtype=np.float64),
    )


def mixed_landmarks(Xe, m_e, fps_frac, rng, seed_offset):
    n_pool = len(Xe)
    m_e = min(m_e, n_pool)
    n_fps = min(int(round(fps_frac * m_e)), m_e)
    n_rand = m_e - n_fps
    sub_n = min(12000, n_pool)
    sub_pos = rng.choice(n_pool, sub_n, replace=False)
    Xsub = np.ascontiguousarray(Xe[sub_pos])
    f_local = fps_indices(Xsub, min(n_fps, sub_n), first=(17 * seed_offset + 3) % sub_n)
    fps_positions = sub_pos[f_local]
    avail_mask = np.ones(n_pool, dtype=bool)
    avail_mask[fps_positions] = False
    avail_pos = np.nonzero(avail_mask)[0]
    n_rand_eff = min(n_rand, len(avail_pos))
    rand_pos = rng.choice(avail_pos, n_rand_eff, replace=False)
    # random landmarks first so median scale estimate uses random rows
    chosen = np.concatenate([rand_pos, fps_positions])
    return np.ascontiguousarray(Xe[chosen], dtype=np.float64)


def select_landmarks(z, p, off, b, m_targets, pool_size, fps_frac, rng):
    n_tr = len(off) - 1
    args_b = basis_args(b)
    pool_idx = rng.choice(n_tr, min(pool_size, n_tr), replace=False)
    lens = off[pool_idx + 1] - off[pool_idx]
    op = np.zeros(len(pool_idx) + 1, dtype=np.int64)
    op[1:] = np.cumsum(lens)
    zp = np.concatenate([z[off[i]:off[i + 1]] for i in pool_idx])
    pp = np.concatenate([p[off[i]:off[i + 1]] for i in pool_idx])
    Apool, azp = desc_chunk(zp, pp, op, *args_b)
    lm_list = []
    for e in range(4):
        idx = np.nonzero(azp == e)[0]
        Xe = np.ascontiguousarray(Apool[idx])
        lm_list.append(mixed_landmarks(Xe, m_targets[e], fps_frac, rng, e))
        del Xe
    del Apool

    f_mols = np.unique(np.searchsorted(off, np.nonzero(z == 9)[0], side="right") - 1)
    f_descs = []
    for s0 in range(0, len(f_mols), 1000):
        sub = f_mols[s0:s0 + 1000]
        fl = off[sub + 1] - off[sub]
        fo = np.zeros(len(sub) + 1, dtype=np.int64)
        fo[1:] = np.cumsum(fl)
        fz = np.concatenate([z[off[m]:off[m + 1]] for m in sub])
        fp = np.concatenate([p[off[m]:off[m + 1]] for m in sub])
        Af, azf = desc_chunk(fz, fp, fo, *args_b)
        f_descs.append(Af[azf == 4])
    if f_descs:
        F_all = np.vstack(f_descs)
        lm_list.append(mixed_landmarks(F_all, m_targets[4], fps_frac, rng, 4))
        del F_all, f_descs
    else:
        lm_list.append(np.zeros((1, lm_list[0].shape[1]), dtype=np.float64))
    return lm_list


def gram_from_phi(Phi, target, weights, G, Gtmp, reg):
    M_tot = Phi.shape[1]
    bvec = np.zeros(M_tot, dtype=np.float64)
    n = Phi.shape[0]
    for s0 in range(0, n, 4096):
        s1 = min(n, s0 + 4096)
        Pc = Phi[s0:s1]
        Gb = Gtmp[:s1 - s0]
        beta = 0.0 if s0 == 0 else 1.0
        if weights is None:
            Gb[:] = Pc
            dgemm(1.0, Gb, Pc, beta=beta, c=G, trans_a=1, trans_b=0, overwrite_c=True)
            bvec += Pc.T @ target[s0:s1]
        else:
            wt = weights[s0:s1]
            Gb[:] = Pc * wt[:, None]
            dgemm(1.0, Gb, Pc, beta=beta, c=G, trans_a=1, trans_b=0, overwrite_c=True)
            bvec += Pc.T @ (wt * target[s0:s1])
    G.flat[::M_tot + 1] += reg
    C, info = dpotrf(G, lower=1, clean=0, overwrite_a=1)
    if info != 0:
        return None
    x, info2 = dpotrs(C, np.asfortranarray(bvec.reshape(-1, 1)), lower=1, overwrite_b=0)
    if info2 != 0:
        return None
    return np.asarray(x[:, 0], dtype=np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-data", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--output", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = {}
    if args.config and Path(args.config).is_file():
        cfg = json.loads(Path(args.config).read_text())
    hp = dict(DEFAULT_PARAMS)
    hp.update(cfg)

    b = default_basis()
    z, p, off, y = load_flat(args.train_data)
    n_train = len(off) - 1

    E = element_counts(z, off)
    atom_coef, *_ = np.linalg.lstsq(E, y, rcond=None)
    res = y - E @ atom_coef
    res_mean = float(res.mean())
    res_c = res - res_mean

    rng_lm = np.random.default_rng(int(args.seed) + 202612)
    m_targets = [int(hp["m_h"]), int(hp["m_c"]), int(hp["m_n"]), int(hp["m_o"]), int(hp["m_f"])]
    lm_list = select_landmarks(
        z, p, off, b, m_targets, int(hp["pool_size"]), float(hp["fps_frac"]), rng_lm,
    )
    M_per_e = [c.shape[0] for c in lm_list]
    M_tot = sum(M_per_e)

    med_l2 = np.zeros(5, dtype=np.float64)
    for e in range(5):
        C = lm_list[e][:min(400, len(lm_list[e]))]
        d2 = np.sum(C * C, 1)[:, None] + np.sum(C * C, 1)[None, :] - 2.0 * (C @ C.T)
        nz = d2[d2 > 1e-12]
        med_l2[e] = float(np.sqrt(np.median(nz))) if len(nz) else 1.0
        if not np.isfinite(med_l2[e]) or med_l2[e] < 1e-3:
            med_l2[e] = 1.0
    sig_e = med_l2 * float(hp["mult"])

    chunk = int(hp["chunk"])
    # Materialize train Phi once; all subsequent IRLS iterations reuse it via BLAS.
    Phi = np.empty((n_train, M_tot), dtype=np.float64)
    c2s = [np.sum(c * c, axis=1) for c in lm_list]
    offsets_col = np.cumsum([0] + M_per_e)
    for s0 in range(0, n_train, chunk):
        s1 = min(n_train, s0 + chunk)
        Phi[s0:s1] = phi_block(z, p, off, s0, s1, lm_list, sig_e, c2s, offsets_col, b)

    reg0 = float(hp["reg"])
    delta = float(hp["irls_delta"])
    n_irls = int(hp["n_irls"])
    lam_ladder = [reg0, reg0 * 2.0, reg0 * 5.0, reg0 * 20.0, reg0 * 100.0, 1e-4]
    G = np.empty((M_tot, M_tot), dtype=np.float64, order="F")
    Gtmp = np.empty((min(4096, n_train), M_tot), dtype=np.float64)

    w = None
    reg_used = reg0
    for lam in lam_ladder:
        w_try = gram_from_phi(Phi, res_c, None, G, Gtmp, lam)
        if w_try is not None:
            w = w_try
            reg_used = lam
            break
    if w is None:
        raise RuntimeError("Initial L2 Cholesky ridge solve failed")

    weights = None
    for _ in range(n_irls):
        r = res_c - Phi @ w
        weights = 1.0 / np.maximum(np.abs(r), delta)
        weights /= weights.mean()
        w_next = None
        for lam_mult in [1.0, 2.0, 10.0]:
            w_next = gram_from_phi(Phi, res_c, weights, G, Gtmp, reg_used * lam_mult)
            if w_next is not None:
                break
        if w_next is not None:
            w = w_next

    del Phi, G, Gtmp, weights
    gc.collect()

    lm_flat = np.vstack(lm_list)
    out_dir = Path(args.output)
    art = out_dir / "artifact"
    art.mkdir(parents=True, exist_ok=True)
    np.savez(
        art / "model.npz",
        w=np.asarray(w, dtype=np.float64),
        atom_coef=np.asarray(atom_coef, dtype=np.float64),
        res_mean=np.array(res_mean, dtype=np.float64),
        sig_e=np.asarray(sig_e, dtype=np.float64),
        lm_flat=np.asarray(lm_flat, dtype=np.float64),
        lm_counts=np.asarray(M_per_e, dtype=np.int64),
        reg_used=np.array(reg_used, dtype=np.float64),
        **b,
    )
    (out_dir / "train_summary.json").write_text(json.dumps({
        "n_train": n_train, "M_tot": M_tot, "reg_used": reg_used, "mult": float(hp["mult"]),
        "n_irls": n_irls, "irls_delta": delta,
    }))


if __name__ == "__main__":
    main()
