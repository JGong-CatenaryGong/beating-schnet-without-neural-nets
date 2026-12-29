"""Train script for local many-body atomic kernel Nyström ridge model (track3, cand_002)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.linalg import eigh, cho_factor, cho_solve

from model_lib import (
    DEFAULT_CONFIG, z_to_eidx, build_basis, atomic_descriptors_chunked,
    select_mixed_inducing, median_sqdist, composition_from_e, compute_kernel_block,
    build_molecular_features,
)


def load_npz_mols(path):
    with np.load(path, allow_pickle=False) as d:
        zf = np.asarray(d["z_flat"], dtype=np.int64)
        pf = np.asarray(d["pos_flat"], dtype=np.float64)
        off = np.asarray(d["offsets"], dtype=np.int64)
        y = np.asarray(d["y_u0_ev"], dtype=np.float64) if "y_u0_ev" in d.files else None
    return zf, pf, off, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-data", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--output", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = dict(DEFAULT_CONFIG)
    if args.config and Path(args.config).is_file():
        user_cfg = json.loads(Path(args.config).read_text())
        if isinstance(user_cfg, dict):
            cfg.update(user_cfg)

    t_start = time.time()
    zf, pf, off, y = load_npz_mols(args.train_data)
    e_flat = z_to_eidx(zf)
    n_mol = len(off) - 1
    basis = build_basis()
    mu_r2 = basis[0]
    d2_dim = 5 * len(mu_r2)
    dim_full = int(5 * len(mu_r2) + 15 * len(basis[5]) * len(basis[7]))

    rng = np.random.default_rng(int(args.seed) + 202601)

    # 1. Reservoir pool per element
    pool_n_mols = min(n_mol, int(cfg["pool_n_mols"]))
    pool_mol_idx = rng.choice(n_mol, size=pool_n_mols, replace=False)
    z_parts, p_parts, counts_pool = [], [], []
    for i in pool_mol_idx:
        s, e = int(off[i]), int(off[i + 1])
        z_parts.append(zf[s:e])
        p_parts.append(pf[s:e])
        counts_pool.append(e - s)
    z_sub = np.concatenate(z_parts).astype(np.int64)
    p_sub = np.concatenate(p_parts, axis=0)
    off_sub = np.zeros(pool_n_mols + 1, dtype=np.int64)
    off_sub[1:] = np.cumsum(np.array(counts_pool, dtype=np.int64))
    e_sub = z_to_eidx(z_sub)

    pool_max = int(cfg["pool_max"])
    acc_u = [np.empty(0, dtype=np.float64) for _ in range(5)]
    acc_X = [np.empty((0, dim_full), dtype=np.float64) for _ in range(5)]
    for m0, m1, a0, a1, X in atomic_descriptors_chunked(e_sub, p_sub, off_sub, basis, chunk_mols=4000):
        e_chunk = e_sub[a0:a1]
        for z in range(5):
            idx_z = np.flatnonzero(e_chunk == z)
            if len(idx_z) == 0:
                continue
            u = rng.random(len(idx_z))
            u_all = np.concatenate([acc_u[z], u])
            X_all = np.concatenate([acc_X[z], X[idx_z]], axis=0)
            if len(u_all) > int(1.5 * pool_max):
                keep_idx = np.argpartition(u_all, pool_max)[:pool_max]
                acc_u[z] = u_all[keep_idx]
                acc_X[z] = np.ascontiguousarray(X_all[keep_idx])
            else:
                acc_u[z] = u_all
                acc_X[z] = X_all

    pool_by_el = []
    for z in range(5):
        u_all = acc_u[z]
        X_all = acc_X[z]
        if len(u_all) > pool_max:
            keep_idx = np.argpartition(u_all, pool_max)[:pool_max]
            X_all = np.ascontiguousarray(X_all[keep_idx])
        pool_by_el.append(np.ascontiguousarray(X_all))
    del acc_u, acc_X, p_sub
    print(f"[train] pool built in {time.time() - t_start:.1f}s sizes={[len(x) for x in pool_by_el]}", flush=True)

    # 2. Per-element scaling + multi-scale kernel bandwidths + mixed inducing points + Nyström W
    t0 = time.time()
    m_targets = [int(x) for x in cfg["m_targets"]]
    alpha2 = float(cfg["alpha2"])
    fps_pool_max = int(cfg["fps_pool_max"])
    denom_fast = float(cfg["denom_fast"])
    denom_slow = float(cfg["denom_slow"])
    w_fast = float(cfg["w_fast"])
    w_slow = float(cfg["w_slow"])
    random_frac = float(cfg["random_frac"])

    scales, centers, w_nys = [], [], []
    den1s, den2s, wfs, wss = [], [], [], []
    for z in range(5):
        Xp = pool_by_el[z]
        if len(Xp) < 20:
            scales.append(np.ones(dim_full, dtype=np.float64))
            centers.append(np.zeros((0, dim_full), dtype=np.float64))
            w_nys.append(np.zeros((0, 0), dtype=np.float64))
            den1s.append(1.0); den2s.append(1.0); wfs.append(w_fast); wss.append(w_slow)
            continue
        mz_req = int(min(m_targets[z], max(20, len(Xp) - 1)))
        ms = np.mean(Xp ** 2, axis=0)
        ms2, ms3 = ms[:d2_dim], ms[d2_dim:]
        scale = np.empty_like(ms)
        scale[:d2_dim] = 1.0 / np.sqrt(ms2 + 0.02 * ms2.mean())
        scale[d2_dim:] = 1.0 / np.sqrt(ms3 + 0.02 * ms3.mean())
        Xs = Xp * scale[None, :]
        m2 = median_sqdist(Xs[:, :d2_dim], rng, sample_n=2500)
        m3 = median_sqdist(Xs[:, d2_dim:], rng, sample_n=2500)
        s2 = np.sqrt(alpha2 / max(m2, 1e-12))
        s3 = np.sqrt((1.0 - alpha2) / max(m3, 1e-12))
        full_scale = scale
        full_scale[:d2_dim] *= s2
        full_scale[d2_dim:] *= s3
        Xfull = Xp * full_scale[None, :]
        C = select_mixed_inducing(Xfull, mz_req, rng, pool_max=fps_pool_max, random_frac=random_frac)
        m_c = int(C.shape[0])
        med_d = median_sqdist(Xfull, rng, sample_n=2500)
        den1 = denom_fast * med_d
        den2 = denom_slow * med_d
        cn2 = np.einsum("ij,ij->i", C, C)
        Kmm = compute_kernel_block(C, C, cn2, den1, den2, w_fast, w_slow)
        Kmm.flat[::m_c + 1] = 1.0
        ev, U = eigh(Kmm, check_finite=False)
        keep = ev > 1e-7
        if not np.any(keep):
            keep[np.argmax(ev)] = True
        W = U[:, keep] / np.sqrt(ev[keep])[None, :]
        scales.append(full_scale)
        centers.append(np.ascontiguousarray(C))
        w_nys.append(np.ascontiguousarray(W))
        den1s.append(den1); den2s.append(den2); wfs.append(w_fast); wss.append(w_slow)
        print(f"[train] el {z}: pool={len(Xp)} M={m_c} M_eff={W.shape[1]} med_d={med_d:.4f} ev_min={ev[0]:.2e}", flush=True)
        del Xs, Xfull
    del pool_by_el
    print(f"[train] inducing + nyström prepared in {time.time() - t0:.1f}s", flush=True)

    # 3. Full molecular Nyström features
    t0 = time.time()
    Psi = build_molecular_features(
        e_flat, pf, off, basis, scales, centers, w_nys,
        den1s, den2s, wfs, wss, chunk_mols=int(cfg["chunk_mols"]),
    )
    mu_Psi = Psi.mean(axis=0)
    Psi -= mu_Psi[None, :]
    print(f"[train] Psi {Psi.shape} built in {time.time() - t0:.1f}s", flush=True)

    # 4. Atom reference + residual target
    E_mat = composition_from_e(e_flat, off)
    E_aug = np.column_stack([E_mat, np.ones(n_mol, dtype=np.float64)])
    atom_sol, *_ = np.linalg.lstsq(E_aug, y, rcond=None)
    res = y - E_aug @ atom_sol
    mu_res = float(res.mean())
    yc = res - mu_res

    # 5. Lambda selection via Cholesky solves on 94%/6% internal split (no large eigh needed)
    t0 = time.time()
    G_full = Psi.T @ Psi
    b_full = Psi.T @ yc
    perm = rng.permutation(n_mol)
    n_hold = int(max(500, int(cfg["holdout_frac"]) * n_mol))
    va_sub = perm[:n_hold]
    Psi_va = Psi[va_sub]
    yc_va = yc[va_sub]
    G_sub = G_full - Psi_va.T @ Psi_va
    b_sub = b_full - Psi_va.T @ yc_va
    M_g = G_sub.shape[0]
    A_buf = np.empty_like(G_sub)
    lams = np.logspace(-3.0, 5.0, 17)
    best_lam, best_hold_mae = 1.0, float("inf")
    for lam in lams:
        A_buf[:] = G_sub
        A_buf.flat[::M_g + 1] += lam
        try:
            cf_tmp = cho_factor(A_buf, lower=True, overwrite_a=True, check_finite=False)
            w_tmp = cho_solve(cf_tmp, b_sub, check_finite=False)
            mae = float(np.mean(np.abs(Psi_va @ w_tmp - yc_va)))
        except Exception as exc:
            print(f"[train] lambda {lam} failed: {exc}", flush=True)
            continue
        if mae < best_hold_mae:
            best_hold_mae = mae
            best_lam = float(lam)
    del A_buf, G_sub, Psi_va
    print(f"[train] best lambda {best_lam:.4g} holdout MAE {best_hold_mae:.6f} eV (Gram+lambda select {time.time() - t0:.1f}s)", flush=True)

    # 6. Final ridge solve on full training fold
    G_full.flat[::G_full.shape[0] + 1] += best_lam
    cf = cho_factor(G_full, lower=True, overwrite_a=True, check_finite=False)
    del G_full
    w = cho_solve(cf, b_full, check_finite=False)
    del cf

    train_res_pred = Psi @ w
    train_mae = float(np.mean(np.abs(train_res_pred - yc)))
    print(f"[train] train MAE {train_mae:.6f} eV, total train time {time.time() - t_start:.1f}s", flush=True)

    # 7. Save numeric artifact
    art = Path(args.output) / "artifact"
    art.mkdir(parents=True, exist_ok=True)
    offset_const = float(atom_sol[5] + mu_res - mu_Psi @ w)
    save_dict = {
        "w": np.asarray(w, dtype=np.float64),
        "c_atom": np.asarray(atom_sol[:5], dtype=np.float64),
        "offset_const": np.array(offset_const, dtype=np.float64),
        "den1s": np.asarray(den1s, dtype=np.float64),
        "den2s": np.asarray(den2s, dtype=np.float64),
        "wfs": np.asarray(wfs, dtype=np.float64),
        "wss": np.asarray(wss, dtype=np.float64),
        "mu_r2": basis[0], "inv_sr2": basis[1], "rcut2": np.array(basis[2]),
        "mu_r3": basis[3], "inv_sr3": basis[4], "pp": basis[5], "pq": basis[6],
        "mu_th3": basis[7], "inv_sth3": basis[8], "rcut3": np.array(basis[9]),
        "scales": np.stack(scales, axis=0),
        "chunk_mols": np.array(int(cfg["chunk_mols"]), dtype=np.int64),
    }
    for z in range(5):
        save_dict[f"centers_{z}"] = np.asarray(centers[z], dtype=np.float64)
        save_dict[f"w_nys_{z}"] = np.asarray(w_nys[z], dtype=np.float64)
    np.savez(art / "model.npz", **save_dict)

    (Path(args.output) / "train_summary.json").write_text(json.dumps({
        "train_mae_ev": train_mae,
        "holdout_lambda_mae_ev": best_hold_mae,
        "lambda_best": best_lam,
        "n_train": n_mol,
        "train_wall_s": time.time() - t_start,
    }))


if __name__ == "__main__":
    main()
