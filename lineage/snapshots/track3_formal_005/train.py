"""Train script: joint local-atomic + global-molecular kernel ridge (track3, cand_005)."""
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
    build_global_basis, global_descriptors_all, compute_global_kernel_features,
)


def load_npz_mols(path):
    with np.load(path, allow_pickle=False) as d:
        zf = np.asarray(d["z_flat"], dtype=np.int64)
        pf = np.asarray(d["pos_flat"], dtype=np.float64)
        off = np.asarray(d["offsets"], dtype=np.int64)
        y = np.asarray(d["y_u0_ev"], dtype=np.float64) if "y_u0_ev" in d.files else None
    return zf, pf, off, y


def assemble_gram(buf, G_ll, G_lg, G_gg, s_g):
    ml = G_ll.shape[0]
    buf[:ml, :ml] = G_ll
    if s_g > 0.0:
        np.multiply(G_lg, s_g, out=buf[:ml, ml:])
        buf[ml:, :ml] = buf[:ml, ml:].T
        np.multiply(G_gg, s_g * s_g, out=buf[ml:, ml:])
    else:
        buf[:ml, ml:] = 0.0
        buf[ml:, :ml] = 0.0
        buf[ml:, ml:] = 0.0
    buf.flat[::buf.shape[0] + 1] += 0.0  # keep layout; diagonal added by caller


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
    d2_dim = 5 * len(basis[0])
    dim_full = int(5 * len(basis[0]) + 15 * len(basis[5]) * len(basis[7]))

    rng = np.random.default_rng(int(args.seed) + 202601)

    # 1. Reservoir pool for local atomic descriptors
    pool_n_mols = min(n_mol, int(cfg.get("pool_n_mols", 30000)))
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
    del acc_u, acc_X, p_sub, z_sub, off_sub
    print(f"[train] pool built in {time.time() - t_start:.1f}s sizes={[len(x) for x in pool_by_el]}", flush=True)

    # 2. Local per-element scaling + pure FPS centers
    t0 = time.time()
    m_centers = [int(x) for x in cfg["m_centers"]]
    alpha2 = float(cfg["alpha2"])
    rms_floor = float(cfg["rms_floor"])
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
        scale[:d2_dim] = 1.0 / np.sqrt(ms2 + rms_floor * ms2.mean())
        scale[d2_dim:] = 1.0 / np.sqrt(ms3 + rms_floor * ms3.mean())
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
        del Xs, Xfull
    del pool_by_el
    print(f"[train] FPS centers selected in {time.time() - t0:.1f}s", flush=True)

    # 3. Unwhitened local dual-bandwidth molecular features
    t0 = time.time()
    P_l = build_dual_features(
        e_flat, pf, off, basis, scales, centers, den_sharp, den_med,
        chunk_mols=int(cfg["chunk_mols"]),
    )
    mu_P_l = P_l.mean(axis=0)
    P_l -= mu_P_l[None, :]
    ml = P_l.shape[1]
    print(f"[train] local features {P_l.shape} built in {time.time() - t0:.1f}s", flush=True)

    # 3b. Global molecular descriptor + dual-bandwidth global kernel features
    t0 = time.time()
    gbasis = build_global_basis()
    g_all = global_descriptors_all(e_flat, pf, off, gbasis)
    g_ms = np.mean(g_all ** 2, axis=0)
    g_scale = 1.0 / np.sqrt(g_ms + 0.05 * g_ms.mean())
    g_all *= g_scale[None, :]
    med_dg = median_sqdist(g_all, rng, sample_n=3000)
    m_g_req = int(min(int(cfg["m_g"]), max(20, n_mol // 10)))
    C_g = select_fps(g_all, m_g_req, rng, pool_max=25000)
    den_g1 = float(cfg["den_g1"]) * med_dg
    den_g2 = float(cfg["den_g2"]) * med_dg
    P_g = compute_global_kernel_features(g_all, C_g, den_g1, den_g2)
    del g_all
    mu_P_g = P_g.mean(axis=0)
    P_g -= mu_P_g[None, :]
    mean_norm_l = float(np.mean(np.einsum("ij,ij->j", P_l, P_l)))
    mean_norm_g = float(np.mean(np.einsum("ij,ij->j", P_g, P_g)))
    s_norm = np.sqrt(mean_norm_l / max(mean_norm_g, 1e-12))
    P_g *= s_norm
    mg = P_g.shape[1]
    m_tot = ml + mg
    print(f"[train] global features {P_g.shape} built in {time.time() - t0:.1f}s, s_norm={s_norm:.4f}", flush=True)

    # 4. Atom reference + residual target
    E_mat = composition_from_e(e_flat, off)
    E_aug = np.column_stack([E_mat, np.ones(n_mol, dtype=np.float64)])
    atom_sol, *_ = np.linalg.lstsq(E_aug, y, rcond=None)
    res = y - E_aug @ atom_sol
    mu_res = float(res.mean())
    yc = res - mu_res

    # 5. Joint (s_g, rel_lambda) selection on internal holdout via block Gram assembly
    t0 = time.time()
    perm = rng.permutation(n_mol)
    n_hold = int(max(500, int(cfg["holdout_frac"]) * n_mol))
    va_sub = perm[:n_hold]
    P_va_l = P_l[va_sub]
    P_va_g = P_g[va_sub]
    yc_va = yc[va_sub]

    G_ll = P_l.T @ P_l
    tmp_g = P_va_l.T @ P_va_l
    G_ll -= tmp_g
    del tmp_g
    G_lg = P_l.T @ P_g
    tmp_g = P_va_l.T @ P_va_g
    G_lg -= tmp_g
    del tmp_g
    G_gg = P_g.T @ P_g
    tmp_g = P_va_g.T @ P_va_g
    G_gg -= tmp_g
    del tmp_g
    b_l = P_l.T @ yc - P_va_l.T @ yc_va
    b_g = P_g.T @ yc - P_va_g.T @ yc_va
    mean_diag = float(np.trace(G_ll)) / float(ml)

    A_buf = np.empty((m_tot, m_tot), dtype=np.float64)
    b_vec = np.empty(m_tot, dtype=np.float64)

    def eval_pair(sg, rl):
        lam = float(rl) * mean_diag
        if sg == 0.0:
            # pure local solve on smaller block
            L_buf = G_ll.copy()
            L_buf.flat[::ml + 1] += lam
            try:
                cf_t = cho_factor(L_buf, lower=True, overwrite_a=True, check_finite=False)
                wl = cho_solve(cf_t, b_l, check_finite=False)
            except Exception:
                return float("inf")
            return float(np.mean(np.abs(P_va_l @ wl - yc_va)))
        assemble_gram(A_buf, G_ll, G_lg, G_gg, sg)
        A_buf.flat[::m_tot + 1] += lam
        b_vec[:ml] = b_l
        np.multiply(b_g, sg, out=b_vec[ml:])
        try:
            cf_t = cho_factor(A_buf, lower=True, overwrite_a=True, check_finite=False)
            w_t = cho_solve(cf_t, b_vec, check_finite=False)
        except Exception:
            return float("inf")
        pred = P_va_l @ w_t[:ml] + P_va_g @ w_t[ml:]
        return float(np.mean(np.abs(pred - yc_va)))

    coarse_sgs = [0.0, 0.5, 1.0, 2.0]
    coarse_rls = list(np.logspace(-8.0, -4.0, 9))
    best_pair, best_hold_mae = (0.0, 1e-5), float("inf")
    for sg in coarse_sgs:
        for rl in coarse_rls:
            mae = eval_pair(sg, rl)
            if mae < best_hold_mae:
                best_hold_mae = mae
                best_pair = (sg, rl)
    # local refinement of rel_lambda around best at fixed s_g
    rl_b = best_pair[1]
    for mult in (0.5623, 1.778, 3.1623):
        rl = float(rl_b) * mult
        if rl < 1e-10 or rl > 1e-3:
            continue
        mae = eval_pair(best_pair[0], rl)
        if mae < best_hold_mae:
            best_hold_mae = mae
            best_pair = (best_pair[0], rl)

    del G_ll, G_lg, G_gg, A_buf, P_va_l, P_va_g
    sg_best, rl_best = best_pair
    lam_best = rl_best * mean_diag
    print(f"[train] best s_g {sg_best} rel_lambda {rl_best:.4g} (abs {lam_best:.4g}) holdout MAE {best_hold_mae:.6f} eV ({time.time() - t0:.1f}s)", flush=True)

    # 6. Final joint ridge solve on full training fold
    G_ll_f = P_l.T @ P_l
    G_lg_f = P_l.T @ P_g
    G_gg_f = P_g.T @ P_g
    b_lf = P_l.T @ yc
    b_gf = P_g.T @ yc
    A_full = np.empty((m_tot, m_tot), dtype=np.float64)
    assemble_gram(A_full, G_ll_f, G_lg_f, G_gg_f, sg_best)
    del G_ll_f, G_lg_f, G_gg_f
    A_full.flat[::m_tot + 1] += lam_best
    b_full = np.concatenate([b_lf, sg_best * b_gf])
    del b_lf, b_gf
    cf = cho_factor(A_full, lower=True, overwrite_a=True, check_finite=False)
    del A_full
    w_full = cho_solve(cf, b_full, check_finite=False)
    del cf

    w_l = np.ascontiguousarray(w_full[:ml])
    w_g_scaled = np.ascontiguousarray(sg_best * s_norm * w_full[ml:])
    train_pred_res = P_l @ w_l + P_g @ (sg_best * w_full[ml:])
    train_mae = float(np.mean(np.abs(train_pred_res - yc)))
    print(f"[train] train MAE {train_mae:.6f} eV, total train time {time.time() - t_start:.1f}s", flush=True)

    # 7. Save numeric artifact
    art = Path(args.output) / "artifact"
    art.mkdir(parents=True, exist_ok=True)
    offset_const = float(atom_sol[5] + mu_res - (mu_P_l @ w_l + (mu_P_g * s_norm) @ (sg_best * w_full[ml:])))
    first64_pred = P_l[:64] @ w_l + P_g[:64] @ (sg_best * w_full[ml:]) + E_mat[:64] @ atom_sol[:5] + atom_sol[5] + mu_res
    np.save(Path(args.output) / "first64_pred.npy", first64_pred.astype(np.float64))
    save_dict = {
        "w_l": np.asarray(w_l, dtype=np.float64),
        "w_g": np.asarray(w_g_scaled, dtype=np.float64),
        "c_atom": np.asarray(atom_sol[:5], dtype=np.float64),
        "offset_const": np.array(offset_const, dtype=np.float64),
        "den_sharp": np.asarray(den_sharp, dtype=np.float64),
        "den_med": np.asarray(den_med, dtype=np.float64),
        "den_g1": np.array(den_g1, dtype=np.float64),
        "den_g2": np.array(den_g2, dtype=np.float64),
        "g_scale": np.asarray(g_scale, dtype=np.float64),
        "centers_g": np.asarray(C_g, dtype=np.float64),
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
        "s_g_best": sg_best,
        "rel_lambda_best": rl_best,
        "n_train": n_mol,
        "train_wall_s": time.time() - t_start,
    }))


if __name__ == "__main__":
    main()
