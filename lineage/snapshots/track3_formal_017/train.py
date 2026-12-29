"""Train script: cand_015 backbone with refined Matern block regularization (s_m=0.26) and
matched Huber rel_lambda valley grid (track3, cand_017). Adds feature block variance logging.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.linalg.blas import dsyrk
from threadpoolctl import threadpool_limits

from model_lib import (
    DEFAULT_CONFIG, z_to_eidx, build_basis, atomic_descriptors_chunked,
    select_fps_projected, select_exact_fps, median_sqdist, composition_from_e,
    build_mixed_features,
)


def load_npz_mols(path):
    with np.load(path, allow_pickle=False) as d:
        zf = np.asarray(d["z_flat"], dtype=np.int64)
        pf = np.asarray(d["pos_flat"], dtype=np.float64)
        off = np.asarray(d["offsets"], dtype=np.int64)
        y = np.asarray(d["y_u0_ev"], dtype=np.float64) if "y_u0_ev" in d.files else None
    return zf, pf, off, y


def gram_and_rhs(P, row_idx, y, wt=None, chunk=2000, G_out=None, b_out=None):
    """Compute G = X^T diag(wt) X (lower tri via dsyrk) and b = X^T (wt*y) for rows row_idx of P."""
    W = P.shape[1]
    if G_out is None:
        G_out = np.zeros((W, W), dtype=np.float64, order="F")
    if b_out is None:
        b_out = np.zeros(W, dtype=np.float64)
    else:
        b_out[:] = 0.0
    n_r = len(row_idx)
    first = True
    for i0 in range(0, n_r, chunk):
        i1 = min(n_r, i0 + chunk)
        rc = row_idx[i0:i1]
        Xc = np.array(P[rc])
        yc_part = y[rc]
        if wt is None:
            beta = 0.0 if first else 1.0
            G_out = dsyrk(1.0, Xc, beta=beta, c=G_out, lower=1, trans=1, overwrite_c=1)
            b_out += Xc.T @ yc_part
        else:
            w_part = wt[i0:i1]
            b_out += Xc.T @ (w_part * yc_part)
            Xc *= np.sqrt(w_part)[:, None]
            beta = 0.0 if first else 1.0
            G_out = dsyrk(1.0, Xc, beta=beta, c=G_out, lower=1, trans=1, overwrite_c=1)
        first = False
    return G_out, b_out


def solve_spd(G, lam, b):
    """In-place SPD solve (G is consumed/overwritten)."""
    W = G.shape[0]
    G.flat[::W + 1] += lam
    try:
        cf = cho_factor(G, lower=True, overwrite_a=True, check_finite=False)
    except Exception:
        return None
    return cho_solve(cf, b, check_finite=False)


def ordered_grid(lo_exp, hi_exp, n, center_exp=-11.0):
    pts = np.logspace(lo_exp, hi_exp, n)
    # order by closeness in log10 space to center_exp (stable)
    order = sorted(range(len(pts)), key=lambda i: abs(np.log10(pts[i]) - center_exp))
    return [float(pts[i]) for i in order]


def main():
    t_start = time.time()
    threadpool_limits(limits=32)
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-data", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--output", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = dict(DEFAULT_CONFIG)
    cfg.update({
        "m_centers": [2300, 4500, 1600, 1600, 0],
        "fps_method": "exact",
        "fps_pool_max": 10000,
        "matern_block_scale": 0.26,
        "huber_rl_grid": [2.5e-13, 3.5e-13, 4.5e-13],
        "huber_delta_fixed": 0.014,
        "huber_iter_sel": 3,
        "huber_iter_final": 6,
        "cap_score_ev": 0.15,
        "rl_grid_lo": -13.0,
        "rl_grid_hi": -8.0,
        "rl_grid_n": 9,
        # soft wall-clock budget knobs (seconds from t_start)
        "budget_total_s": 890.0,
        "rl_scan_deadline_s": 400.0,
        "huber_sel_deadline_s": 560.0,
        "huber_iter_stop_s": 670.0,
    })
    if args.config and Path(args.config).is_file():
        user_cfg = json.loads(Path(args.config).read_text())
        if isinstance(user_cfg, dict):
            cfg.update(user_cfg)

    budget_total = float(cfg["budget_total_s"])
    zf, pf, off, y = load_npz_mols(args.train_data)
    e_flat = z_to_eidx(zf)
    n_mol = len(off) - 1
    basis = build_basis(cfg)
    d2_dim = 5 * len(basis[0])
    dim_full = int(5 * len(basis[0]) + 15 * len(basis[5]) * len(basis[7]))

    rng = np.random.default_rng(int(args.seed) + 202601)

    pool_max = int(cfg["pool_max"])
    pool_n_mols = min(n_mol, int(cfg.get("pool_n_mols", 30000)))
    pool_mol_idx = rng.choice(n_mol, size=pool_n_mols, replace=False)
    z_parts, p_parts = [], []
    for i in pool_mol_idx:
        s, e = int(off[i]), int(off[i + 1])
        z_parts.append(zf[s:e])
        p_parts.append(pf[s:e])
    z_sub = np.concatenate(z_parts).astype(np.int64)
    p_sub = np.concatenate(p_parts, axis=0)
    off_sub = np.zeros(pool_n_mols + 1, dtype=np.int64)
    off_sub[1:] = np.cumsum(np.array([len(z) for z in z_parts], dtype=np.int64))
    e_sub = z_to_eidx(z_sub)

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
        u_all, X_all = acc_u[z], acc_X[z]
        if len(u_all) > pool_max:
            keep_idx = np.argpartition(u_all, pool_max)[:pool_max]
            X_all = np.ascontiguousarray(X_all[keep_idx])
        pool_by_el.append(np.ascontiguousarray(X_all))
    del acc_u, acc_X, p_sub, z_sub, off_sub, pool_mol_idx, p_parts
    print(f"[train] pool built in {time.time() - t_start:.1f}s sizes={[len(x) for x in pool_by_el]}", flush=True)

    t0 = time.time()
    m_centers = [int(x) for x in cfg["m_centers"]]
    alpha2 = float(cfg["alpha2"])
    rms_floor = float(cfg["rms_floor"])
    fps_method = str(cfg.get("fps_method", "proj"))
    fps_pool_max = int(cfg["fps_pool_max"])
    fps_proj_dim = int(cfg["fps_proj_dim"])
    denom_gauss_mult = float(cfg["denom_gauss"])
    denom_matern_mult = float(cfg["denom_matern"])

    scales, centers, den_g, den_m = [], [], [], []
    for z in range(5):
        Xp = pool_by_el[z]
        if len(Xp) < 20:
            scales.append(np.ones(dim_full, dtype=np.float64))
            centers.append(np.zeros((0, dim_full), dtype=np.float64))
            den_g.append(1.0)
            den_m.append(1.0)
            continue
        mz_req = int(min(m_centers[z], max(20, len(Xp) - 1)))
        ms = np.mean(Xp ** 2, axis=0)
        ms2, ms3 = ms[:d2_dim], ms[d2_dim:]
        scale = np.empty_like(ms)
        scale[:d2_dim] = 1.0 / np.sqrt(ms2 + rms_floor * ms2.mean())
        scale[d2_dim:] = 1.0 / np.sqrt(ms3 + rms_floor * ms3.mean())
        s2 = np.sqrt(alpha2 / max(median_sqdist((Xp * scale[None, :])[:, :d2_dim], rng, sample_n=2500), 1e-12))
        s3 = np.sqrt((1.0 - alpha2) / max(median_sqdist((Xp * scale[None, :])[:, d2_dim:], rng, sample_n=2500), 1e-12))
        scale[:d2_dim] *= s2
        scale[d2_dim:] *= s3
        Xfull = Xp * scale[None, :]
        if fps_method == "exact":
            C = select_exact_fps(Xfull, mz_req, rng, fps_pool_max=fps_pool_max)
        else:
            C = select_fps_projected(Xfull, mz_req, rng, pool_max=fps_pool_max, proj_dim=fps_proj_dim)
        med_d = median_sqdist(Xfull, rng, sample_n=2500)
        scales.append(scale)
        centers.append(np.ascontiguousarray(C))
        den_g.append(denom_gauss_mult * med_d)
        den_m.append(denom_matern_mult * med_d)
        del Xfull
    del pool_by_el
    print(f"[train] {fps_method} FPS centers selected in {time.time() - t0:.1f}s (elapsed {time.time() - t_start:.1f}s)", flush=True)

    t0 = time.time()
    P = build_mixed_features(
        e_flat, pf, off, basis, scales, centers, den_g, den_m,
        chunk_mols=int(cfg["chunk_mols"]),
    )
    # Per-element block column scaling (folded back into saved w so predict.py is unchanged).
    # F kernel-center columns are heavily regularized via small col scale to prevent rare
    # multi-F extrapolation blowups at tiny ridge lambda.
    m_widths = [int(c.shape[0]) for c in centers]
    m_c_tot = sum(m_widths)
    c_off_el = np.cumsum([0] + m_widths)
    col_scale = np.ones(P.shape[1], dtype=np.float64)
    sm_scale = float(cfg.get("matern_block_scale", 1.0))
    if sm_scale != 1.0:
        col_scale[m_c_tot:] *= sm_scale
    el_scales_cfg = cfg.get("el_col_scales", [1.0, 1.0, 1.0, 1.0, 0.01])
    for z in range(5):
        sz = float(el_scales_cfg[z])
        if sz != 1.0:
            for blk in range(2):
                c0 = blk * m_c_tot + c_off_el[z]
                c1 = blk * m_c_tot + c_off_el[z + 1]
                col_scale[c0:c1] = sz
    if np.any(col_scale != 1.0):
        P *= col_scale[None, :]
    mu_P = P.mean(axis=0)
    P -= mu_P[None, :]
    W = P.shape[1]
    print(f"[train] mixed features {P.shape} built in {time.time() - t0:.1f}s (elapsed {time.time() - t_start:.1f}s)", flush=True)
    # Block variance guard/log (guards against constant-block regressions)
    v_sample = np.var(P[:min(2000, n_mol)], axis=0)
    gauss_vars, matern_vars = [], []
    for z in range(5):
        c0, c1 = c_off_el[z], c_off_el[z + 1]
        gauss_vars.append(float(np.mean(v_sample[c0:c1])) if c1 > c0 else 0.0)
        matern_vars.append(float(np.mean(v_sample[m_c_tot + c0:m_c_tot + c1])) if c1 > c0 else 0.0)
    print(f"[train] block mean variances (col-scaled, centered) gauss={[round(v, 5) for v in gauss_vars]} matern={[round(v, 5) for v in matern_vars]}", flush=True)
    nonempty_vars = [v for v in (gauss_vars + matern_vars) if v != 0.0]
    if len(nonempty_vars) == 0 or max(nonempty_vars) <= 1e-10:
        raise RuntimeError("Feature block variance check failed: degenerate/constant features")

    E_mat = composition_from_e(e_flat, off)
    E_aug = np.column_stack([E_mat, np.ones(n_mol, dtype=np.float64)])
    atom_sol, *_ = np.linalg.lstsq(E_aug, y, rcond=None)
    res = y - E_aug @ atom_sol
    mu_res = float(res.mean())
    yc = res - mu_res

    # 5. rel_lambda selection on internal holdout using chunked dsyrk Gram on tr_sub
    t_s1 = time.time()
    perm = rng.permutation(n_mol)
    n_hold = int(max(500, int(cfg["holdout_frac"]) * n_mol))
    va_sub = np.ascontiguousarray(perm[:n_hold])
    tr_sub = np.ascontiguousarray(perm[n_hold:])
    P_va = np.ascontiguousarray(P[va_sub])
    yc_va = yc[va_sub]

    G_sub, b_sub = gram_and_rhs(P, tr_sub, yc, chunk=2000)
    mean_diag_sub = float(np.trace(G_sub)) / float(W)
    best_rl = 1e-11
    best_hold_mae = float("inf")
    w_best_ridge_sub = None
    rl_lo = float(cfg.get("rl_grid_lo", -13.0))
    rl_hi = float(cfg.get("rl_grid_hi", -8.0))
    rl_n = int(cfg.get("rl_grid_n", 13))
    rl_center = float(cfg.get("rl_grid_center_exp", -11.0))
    grid_rls = ordered_grid(rl_lo, rl_hi, rl_n, center_exp=rl_center)
    refine_mults = (0.5623, 1.778)

    rl_deadline = min(float(cfg["rl_scan_deadline_s"]), budget_total - 260.0)
    n_rl_done = 0
    t_rl0 = time.time()
    for rl in grid_rls:
        el = time.time() - t_start
        if n_rl_done >= 1 and (el > rl_deadline or el > budget_total - 240.0):
            print(f"[train] ridge rl scan stopped by soft budget at n={n_rl_done} elapsed={el:.1f}s", flush=True)
            break
        Gc = G_sub.copy(order="F")
        w_t = solve_spd(Gc, float(rl) * mean_diag_sub, b_sub)
        del Gc
        n_rl_done += 1
        if w_t is None:
            continue
        mae = float(np.mean(np.abs(P_va @ w_t - yc_va)))
        if mae < best_hold_mae:
            best_hold_mae = mae
            best_rl = float(rl)
            w_best_ridge_sub = w_t.copy()
    # refinement points only if time budget allows
    est_rl_solve_s = max(1.0, (time.time() - t_rl0) / max(n_rl_done, 1))
    for mult in refine_mults:
        el = time.time() - t_start
        if el + 1.6 * est_rl_solve_s > min(rl_deadline + 40.0, budget_total - 220.0):
            break
        rl_t = float(best_rl) * mult
        if rl_t < 1e-14 or rl_t > 1e-2:
            continue
        Gc = G_sub.copy(order="F")
        w_t = solve_spd(Gc, rl_t * mean_diag_sub, b_sub)
        del Gc
        if w_t is None:
            continue
        mae = float(np.mean(np.abs(P_va @ w_t - yc_va)))
        if mae < best_hold_mae:
            best_hold_mae = mae
            best_rl = rl_t
            w_best_ridge_sub = w_t.copy()
    print(f"[train] ridge best rel_lambda {best_rl:.4g} holdout MAE {best_hold_mae:.6f} eV (stage1 {time.time() - t_s1:.1f}s, elapsed {time.time() - t_start:.1f}s)", flush=True)

    # 6. Huber rel_lambda selection on tr_sub at fixed delta, warm-started per candidate from its own ridge solution
    t_s2 = time.time()
    lam_sub = best_rl * mean_diag_sub
    w0_sub = w_best_ridge_sub
    if w0_sub is None:
        w0_sub = solve_spd(G_sub.copy(order="F"), lam_sub, b_sub)
    if w0_sub is None:
        w0_sub = solve_spd(G_sub.copy(order="F"), 1e-8 * mean_diag_sub, b_sub)

    # Precompute per-candidate ridge warm-start solutions from G_sub (cheap Cholesky per candidate)
    huber_rl_grid = [float(x) for x in cfg["huber_rl_grid"]]
    init_warm_sols = {}
    for rl_cand in huber_rl_grid:
        if time.time() - t_start > budget_total - 200.0:
            break
        wc_init = solve_spd(G_sub.copy(order="F"), rl_cand * mean_diag_sub, b_sub)
        if wc_init is not None:
            init_warm_sols[rl_cand] = wc_init
    del G_sub, b_sub

    cap_score = float(cfg.get("cap_score_ev", 0.15))
    best_delta = 0.0
    best_huber_rl = best_rl
    if w_best_ridge_sub is not None:
        err_r = np.abs(P_va @ w_best_ridge_sub - yc_va)
        best_score = float(np.mean(np.minimum(err_r, cap_score))) if cap_score > 0 else float(np.mean(err_r))
    else:
        best_score = float("inf")
    best_huber_mae = best_hold_mae
    n_sel_iter = int(cfg["huber_iter_sel"])
    delta_fixed = float(cfg["huber_delta_fixed"])
    huber_sel_deadline = min(float(cfg["huber_sel_deadline_s"]), budget_total - 210.0)
    huber_iter_stop = min(float(cfg["huber_iter_stop_s"]), budget_total - 170.0)
    est_irls_sub = 18.0
    if w0_sub is not None and delta_fixed > 0.0:
        Gw_buf = np.zeros((W, W), dtype=np.float64, order="F")
        bw_buf = np.zeros(W, dtype=np.float64)
        for rl_cand in huber_rl_grid:
            el = time.time() - t_start
            est_cand_s = n_sel_iter * est_irls_sub * 1.35
            if el > huber_sel_deadline or el + est_cand_s > budget_total - 180.0:
                print(f"[train] skip remaining huber rl cands at rl={rl_cand} elapsed={el:.1f}s", flush=True)
                break
            lam_cand = rl_cand * mean_diag_sub
            w_cur = init_warm_sols.get(rl_cand, w0_sub).copy()
            n_it_done = 1 if rl_cand in init_warm_sols else 0
            for _it in range(n_sel_iter):
                el_it = time.time() - t_start
                if _it >= 1 and (el_it > huber_iter_stop or el_it + 1.35 * est_irls_sub > budget_total - 175.0):
                    print(f"[train] huber sel inner stop for rl={rl_cand} after {_it} iters elapsed={el_it:.1f}s", flush=True)
                    break
                t_it = time.time()
                r_all = P @ w_cur - yc
                wt_all = np.minimum(1.0, delta_fixed / (np.abs(r_all) + 1e-12))
                Gw_buf, bw_buf = gram_and_rhs(P, tr_sub, yc, wt=wt_all[tr_sub], chunk=2000, G_out=Gw_buf, b_out=bw_buf)
                w_next = solve_spd(Gw_buf, lam_cand, bw_buf)
                dt_it = time.time() - t_it
                est_irls_sub = max(5.0, 0.5 * est_irls_sub + 0.5 * dt_it)
                if w_next is None:
                    break
                w_cur = w_next
                n_it_done += 1
            if n_it_done == 0:
                continue
            err_h = np.abs(P_va @ w_cur - yc_va)
            hm = float(np.mean(err_h))
            sc = float(np.mean(np.minimum(err_h, cap_score))) if cap_score > 0 else hm
            print(f"[train] huber rl={rl_cand:.3g} delta={delta_fixed} holdout MAE {hm:.6f} cap_score {sc:.6f} eV (elapsed {time.time() - t_start:.1f}s)", flush=True)
            if sc < best_score:
                best_score = sc
                best_huber_mae = hm
                best_delta = delta_fixed
                best_huber_rl = rl_cand
        del Gw_buf, bw_buf
    del P_va, w0_sub
    print(f"[train] selected delta={best_delta} huber_rl={best_huber_rl:.4g} (holdout {best_huber_mae:.6f} eV, elapsed {time.time() - t_start:.1f}s)", flush=True)

    # 7. Final fit on 100% train fold with soft-budget guarded IRLS
    t_s3 = time.time()
    all_rows = np.arange(n_mol, dtype=np.int64)
    Gf, bf = gram_and_rhs(P, all_rows, yc, chunk=2000)
    md_full = float(np.trace(Gf)) / float(W)
    rl_for_final = best_huber_rl if best_delta > 0.0 else best_rl
    lam_full = rl_for_final * md_full

    # Start with a guaranteed valid fallback weight vector from subtrain
    w_full = w_best_ridge_sub if w_best_ridge_sub is not None else None
    w_try = solve_spd(Gf, lam_full, bf)
    del Gf
    if w_try is None:
        for mult in (10.0, 100.0):
            Gf2, bf2 = gram_and_rhs(P, all_rows, yc, chunk=2000)
            w_try = solve_spd(Gf2, lam_full * mult, bf2)
            del Gf2, bf2
            if w_try is not None:
                break
    if w_try is not None:
        w_full = w_try
    del bf
    if w_full is None:
        raise RuntimeError("Final ridge failed and no fallback available")

    n_final = int(cfg["huber_iter_final"])
    n_full_done = 0
    if best_delta > 0.0 and (time.time() - t_start) < budget_total:
        G_buf = np.zeros((W, W), dtype=np.float64, order="F")
        b_buf = np.zeros(W, dtype=np.float64)
        est_full_it_s = 32.0
        for it in range(n_final):
            el = time.time() - t_start
            if el + 1.35 * est_full_it_s > budget_total:
                print(f"[train] final IRLS stopped by soft budget before it={it+1} elapsed={el:.1f}s", flush=True)
                break
            t_it = time.time()
            r_full = P @ w_full - yc
            wt_full = np.minimum(1.0, best_delta / (np.abs(r_full) + 1e-12))
            G_buf, b_buf = gram_and_rhs(P, all_rows, yc, wt=wt_full, chunk=2000, G_out=G_buf, b_out=b_buf)
            w_next = solve_spd(G_buf, lam_full, b_buf)
            dt_it = time.time() - t_it
            est_full_it_s = max(10.0, 0.5 * est_full_it_s + 0.5 * dt_it)
            if w_next is not None:
                w_full = w_next
                n_full_done += 1
            print(f"[train] final IRLS it={it+1} took {dt_it:.1f}s (elapsed {time.time() - t_start:.1f}s)", flush=True)
        del G_buf, b_buf

    t_save = time.time()
    art = Path(args.output) / "artifact"
    art.mkdir(parents=True, exist_ok=True)
    w_save = w_full * col_scale
    offset_const = float(atom_sol[5] + mu_res - mu_P @ w_full)
    save_dict = {
        "w": np.asarray(w_save, dtype=np.float64),
        "c_atom": np.asarray(atom_sol[:5], dtype=np.float64),
        "offset_const": np.array(offset_const, dtype=np.float64),
        "den_g": np.asarray(den_g, dtype=np.float64),
        "den_m": np.asarray(den_m, dtype=np.float64),
        "scales": np.stack(scales, axis=0),
        "chunk_mols": np.array(int(cfg["chunk_mols"]), dtype=np.int64),
        "mu_r2": basis[0], "inv_sr2": basis[1], "rcut2": np.array(basis[2]),
        "mu_r3": basis[3], "inv_sr3": basis[4], "pp": basis[5], "pq": basis[6],
        "mu_th3": basis[7], "inv_sth3": basis[8], "rcut3": np.array(basis[9]),
    }
    for z in range(5):
        save_dict[f"centers_{z}"] = np.asarray(centers[z], dtype=np.float64)
    np.savez(art / "model.npz", **save_dict)
    save_wall = time.time() - t_save

    train_mae_diag = None
    if time.time() - t_start < budget_total - 10.0:
        n_diag = min(2000, n_mol)
        sub_off_d = off[:n_diag + 1]
        P_diag = build_mixed_features(e_flat[:sub_off_d[-1]], pf[:sub_off_d[-1]], sub_off_d, basis, scales, centers, den_g, den_m, chunk_mols=n_diag)
        diag_pred = (P_diag * col_scale[None, :]) @ w_full + E_mat[:n_diag] @ atom_sol[:5] + offset_const
        train_mae_diag = float(np.mean(np.abs(diag_pred - y[:n_diag])))
        del P_diag

    (Path(args.output) / "train_summary.json").write_text(json.dumps({
        "train_mae_first2000_ev": train_mae_diag,
        "holdout_lambda_mae_ev": best_hold_mae,
        "holdout_huber_mae_ev": best_huber_mae,
        "huber_delta_best": best_delta,
        "rel_lambda_best": best_rl,
        "huber_rl_best": best_huber_rl,
        "n_final_irls_done": n_full_done,
        "n_train": n_mol,
        "save_wall_s": save_wall,
        "train_wall_s": time.time() - t_start,
    }))
    print(f"[train] first2000 train MAE {train_mae_diag} eV, total train time {time.time() - t_start:.1f}s (save {save_wall:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
