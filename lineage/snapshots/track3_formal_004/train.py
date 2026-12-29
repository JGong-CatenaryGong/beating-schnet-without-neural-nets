"""Train script: unwhitened dual-scale local atomic kernel features + ridge (track3, cand_004)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from model_lib import (
    DEFAULT_CONFIG, z_to_eidx, build_basis, atomic_descriptors_chunked,
    select_fps, median_sqdist, composition_from_e, build_dual_features,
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

    # 2. Per-element scaling + pure FPS centers (no K_MM whitening)
    t0 = time.time()
    m_centers = [int(x) for x in cfg["m_centers"]]
    alpha2 = float(cfg["alpha2"])
    fps_pool_max = int(cfg["fps_pool_max"])
    den_sharp_mult = float(cfg["denom_sharp"])
    den_med_mult = float(cfg["denom_med"])

    scales, centers = [], []
    den_sharp, den_med = [], []
    for z in range(5):
        Xp = pool_by_el[z]
        if len(Xp) < 20:
            scales.append(np.ones(dim_full, dtype=np.float64))
            centers.append(np.zeros((0, dim_full), dtype=np.float64))
            den_sharp.append(1.0); den_med.append(1.0)
            continue
        mz_req = int(min(m_centers[z], max(20, len(Xp) - 1)))
        ms = np.mean(Xp ** 2, axis=0)
        ms2, ms3 = ms[:d2_dim], ms[d2_dim:]
        scale = np.empty_like(ms)
        floor_frac = float(cfg["rms_floor"])
        scale[:d2_dim] = 1.0 / np.sqrt(ms2 + floor_frac * ms2.mean())
        scale[d2_dim:] = 1.0 / np.sqrt(ms3 + floor_frac * ms3.mean())
        Xs = Xp * scale[None, :]
        m2 = median_sqdist(Xs[:, :d2_dim], rng, sample_n=2500)
        m3 = median_sqdist(Xs[:, d2_dim:], rng, sample_n=2500)
        s2 = np.sqrt(alpha2 / max(m2, 1e-12))
        s3 = np.sqrt((1.0 - alpha2) / max(m3, 1e-12))
        full_scale = scale
        full_scale[:d2_dim] *= s2
        full_scale[d2_dim:] *= s3
        Xfull = Xp * full_scale[None, :]
        C = select_fps(Xfull, mz_req, rng, pool_max=fps_pool_max)
        med_d = median_sqdist(Xfull, rng, sample_n=2500)
        scales.append(full_scale)
        centers.append(np.ascontiguousarray(C))
        den_sharp.append(den_sharp_mult * med_d)
        den_med.append(den_med_mult * med_d)
        print(f"[train] el {z}: pool={len(Xp)} M={C.shape[0]} med_d={med_d:.4f}", flush=True)
        del Xs, Xfull
    del pool_by_el
    print(f"[train] FPS centers selected in {time.time() - t0:.1f}s", flush=True)

    # 3. Dual-bandwidth unwhitened molecular features
    t0 = time.time()
    P = build_dual_features(
        e_flat, pf, off, basis, scales, centers, den_sharp, den_med,
        chunk_mols=int(cfg["chunk_mols"]),
    )
    mu_P = P.mean(axis=0)
    P -= mu_P[None, :]
    print(f"[train] dual features {P.shape} built in {time.time() - t0:.1f}s", flush=True)

    # 4. Atom reference + residual target
    E_mat = composition_from_e(e_flat, off)
    E_aug = np.column_stack([E_mat, np.ones(n_mol, dtype=np.float64)])
    atom_sol, *_ = np.linalg.lstsq(E_aug, y, rcond=None)
    res = y - E_aug @ atom_sol
    mu_res = float(res.mean())
    yc = res - mu_res

    # 5. Relative lambda selection on internal split via Cholesky (memory-lean Gram reuse)
    t0 = time.time()
    perm = rng.permutation(n_mol)
    n_hold = int(max(500, int(cfg["holdout_frac"]) * n_mol))
    va_sub = perm[:n_hold]
    P_va = P[va_sub]
    yc_va = yc[va_sub]
    G_sub = P.T @ P
    b_sub = P.T @ yc
    G_sub -= P_va.T @ P_va
    b_sub -= P_va.T @ yc_va
    M_g = G_sub.shape[0]
    mean_diag = float(np.trace(G_sub)) / float(M_g)
    A_buf = np.empty_like(G_sub)
    rel_lams = np.logspace(-8.0, -1.5, 27)
    best_lam, best_hold_mae = mean_diag * 1e-4, float("inf")
    for rl in rel_lams:
        lam = float(rl) * mean_diag
        A_buf[:] = G_sub
        A_buf.flat[::M_g + 1] += lam
        try:
            cf_tmp = cho_factor(A_buf, lower=True, overwrite_a=True, check_finite=False)
            w_tmp = cho_solve(cf_tmp, b_sub, check_finite=False)
            mae = float(np.mean(np.abs(P_va @ w_tmp - yc_va)))
        except Exception as exc:
            print(f"[train] rel_lambda {rl} failed: {exc}", flush=True)
            continue
        if mae < best_hold_mae:
            best_hold_mae = mae
            best_lam = lam
    del A_buf, G_sub, P_va
    print(f"[train] best rel_lambda {best_lam / mean_diag:.4g} (abs {best_lam:.4g}, mean_diag {mean_diag:.4g}) holdout MAE {best_hold_mae:.6f} eV ({time.time() - t0:.1f}s)", flush=True)

    # 6. Final ridge solve on full training fold (compute full Gram fresh to keep peak RSS low)
    G_full = P.T @ P
    b_full = P.T @ yc
    G_full.flat[::G_full.shape[0] + 1] += best_lam
    cf = cho_factor(G_full, lower=True, overwrite_a=True, check_finite=False)
    del G_full
    w = cho_solve(cf, b_full, check_finite=False)
    del cf

    train_res_pred = P @ w
    train_mae = float(np.mean(np.abs(train_res_pred - yc)))
    print(f"[train] train MAE {train_mae:.6f} eV, total train time {time.time() - t_start:.1f}s", flush=True)

    # 7. Save numeric artifact (centers concatenated per scale layout via per-element arrays)
    art = Path(args.output) / "artifact"
    art.mkdir(parents=True, exist_ok=True)
    offset_const = float(atom_sol[5] + mu_res - mu_P @ w)
    save_dict = {
        "w": np.asarray(w, dtype=np.float64),
        "c_atom": np.asarray(atom_sol[:5], dtype=np.float64),
        "offset_const": np.array(offset_const, dtype=np.float64),
        "den_sharp": np.asarray(den_sharp, dtype=np.float64),
        "den_med": np.asarray(den_med, dtype=np.float64),
        "mu_r2": basis[0], "inv_sr2": basis[1], "rcut2": np.array(basis[2]),
        "mu_r3": basis[3], "inv_sr3": basis[4], "pp": basis[5], "pq": basis[6],
        "mu_th3": basis[7], "inv_sth3": basis[8], "rcut3": np.array(basis[9]),
        "scales": np.stack(scales, axis=0),
        "chunk_mols": np.array(int(cfg["chunk_mols"]), dtype=np.int64),
    }
    for z in range(5):
        save_dict[f"centers_{z}"] = np.asarray(centers[z], dtype=np.float64)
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
