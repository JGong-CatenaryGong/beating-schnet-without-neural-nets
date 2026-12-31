"""Train script: W=41,000 fixed-W N/O quota rebalance m_centers=[300,14600,2800,2800,0] with fps_pool_max=14,000,
fps_pool_max_c=pool_max_c=30,000 (trims last 400 C centers of cand_039, adds N +150 / O +250 as exact FPS prefix extensions;
W, RSS and wall profile unchanged vs cand_039 W=41k), soft budget 1045s / hard_start 1045s / guard 1.06. Parent: cand_039.
cand_025 lineage: W=34,000 nested heavy-atom basis m_centers=[300,11800,2500,2400,0] with fps_pool_max=14,000,
fast precomputed-D2 exact FPS (saves ~180s/fold of FPS time so all 6 full-train Huber IRLS iterations finish
within a 945s soft budget; 5-fold train wall target ~4,550s < 4,800s) and temporary center offloading during IRLS.
cand_025 lineage: W=32,000 nested heavy-atom basis m_centers=[300,11000,2400,2300,0] with fps_pool_max=14,000
and temporary center offloading during IRLS to cap peak RSS (track3, cand_025).

vs cand_024: nested heavy-atom expansion m_centers [300,10200,2400,2100,0] ->
[300,11000,2400,2300,0] (sum per scale 15,000 -> 16,000, width 30,000 -> 32,000). On identical
fps_pool_max=14,000 stream, every element's centers are exact prefix supersets of cand_024
(H=300 and N=2400 unchanged; C 10,200 -> 11,000; O 2,100 -> 2,300). fps_pool_max stays 14,000
(C pool fraction 78.6%) and pool_n_mols stays 30,000 to preserve IRLS wall budget inside the
895s soft cap (budget guard completes as many full-train IRLS steps as fit and keeps latest
valid w_full). To keep peak RSS near ~29 GB at W=32k, centers (and only centers) are written
to a temporary npz in args.output right after P is built, freed from RAM during IRLS, and
reloaded before model.npz save; temp file is unlinked afterwards. Since Stage 2 on cand_019/020 always selected the single
Huber candidate rl=4.5e-13, delta=0.014, subtrain Stage-1/Stage-2 Gram scans are removed and their
budget is given directly to full-train Huber IRLS (fixed delta=0.014, rl=4.5e-13). Pipeline keeps
ONE preallocated Gram buffer at a time (in-place Cholesky, never G + G.copy()), solves a full-train
ridge fallback w_full first, then runs budget-guarded full-train Huber IRLS up to huber_iter_final,
always saving a valid float64 model.npz and exiting 0 inside the ~895s soft budget.
"""
from __future__ import annotations

import argparse
import gc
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
    """Compute G = X^T diag(wt) X (lower tri via dsyrk, beta=0 on first chunk overwrites G_out)
    and b = X^T (wt*y) for rows row_idx of P. row_idx=None means all rows (contiguous fast path)."""
    W = P.shape[1]
    if G_out is None:
        G_out = np.zeros((W, W), dtype=np.float64, order="F")
    if b_out is None:
        b_out = np.zeros(W, dtype=np.float64)
    else:
        b_out[:] = 0.0
    n_r = P.shape[0] if row_idx is None else len(row_idx)
    first = True
    buf = np.empty((min(chunk, max(1, n_r)), W), dtype=np.float64, order="F")
    bcap = buf.shape[0]
    for i0 in range(0, n_r, chunk):
        i1 = min(n_r, i0 + chunk)
        n = i1 - i0
        sl = slice(i0, i1) if row_idx is None else row_idx[i0:i1]
        if n == bcap:
            B = buf
            np.copyto(B, P[sl])
        else:
            B = np.asfortranarray(P[sl])
        yc_part = y[sl]
        if wt is None:
            b_out += B.T @ yc_part
            beta = 0.0 if first else 1.0
            G_out = dsyrk(1.0, B, beta=beta, c=G_out, lower=1, trans=1, overwrite_c=1)
        else:
            w_part = wt[sl]
            b_out += B.T @ (w_part * yc_part)
            B *= np.sqrt(w_part)[:, None]
            beta = 0.0 if first else 1.0
            G_out = dsyrk(1.0, B, beta=beta, c=G_out, lower=1, trans=1, overwrite_c=1)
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
        "m_centers": [300, 14600, 2800, 2800, 0],
        "fps_method": "exact",
        "fps_pool_max": 14000,
        "fps_pool_max_c": 30000,
        "pool_max_c": 30000,
        "matern_block_scale": 0.45,
        "huber_rl_fixed": 4.5e-13,
        "huber_delta_fixed": 0.014,
        "huber_iter_final": 6,
        "chunk_gram": 1200,
        "budget_total_s": 1045.0,
        "huber_hard_start_s": 1045.0,
        "huber_guard_factor": 1.06,
    })
    if args.config and Path(args.config).is_file():
        user_cfg = json.loads(Path(args.config).read_text())
        if isinstance(user_cfg, dict):
            cfg.update(user_cfg)

    budget_total = float(cfg["budget_total_s"])
    Path(args.output).mkdir(parents=True, exist_ok=True)
    zf, pf, off, y = load_npz_mols(args.train_data)
    e_flat = z_to_eidx(zf)
    n_mol = len(off) - 1
    basis = build_basis(cfg)
    d2_dim = 5 * len(basis[0])
    dim_full = int(5 * len(basis[0]) + 15 * len(basis[5]) * len(basis[7]))

    rng = np.random.default_rng(int(args.seed) + 202601)

    pool_max = int(cfg["pool_max"])
    pool_max_c = int(cfg.get("pool_max_c", pool_max))
    pool_max_by_el = [pool_max, pool_max_c, pool_max, pool_max, pool_max]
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
            old_n = len(acc_u[z])
            u_all = np.concatenate([acc_u[z], u])
            pmax_z = int(pool_max_by_el[z])
            if len(u_all) > int(1.5 * pmax_z):
                keep_idx = np.argpartition(u_all, pmax_z)[:pmax_z]
                Xc = X[idx_z]
                Xn = np.empty((len(keep_idx), dim_full), dtype=np.float64)
                old_mask = keep_idx < old_n
                Xn[old_mask] = acc_X[z][keep_idx[old_mask]]
                new_pos = keep_idx[~old_mask] - old_n
                Xn[~old_mask] = Xc[new_pos]
                acc_u[z] = u_all[keep_idx].copy()
                acc_X[z] = Xn
                del Xc, Xn, keep_idx
            else:
                acc_u[z] = u_all
                acc_X[z] = np.concatenate([acc_X[z], X[idx_z]], axis=0)
            del u, u_all

    pool_by_el = []
    for z in range(5):
        u_all, X_all = acc_u[z], acc_X[z]
        pmax_z = int(pool_max_by_el[z])
        if len(u_all) > pmax_z:
            keep_idx = np.argpartition(u_all, pmax_z)[:pmax_z]
            X_all = np.ascontiguousarray(X_all[keep_idx])
        pool_by_el.append(np.ascontiguousarray(X_all))
    del acc_u, acc_X, p_sub, z_sub, off_sub, pool_mol_idx, p_parts
    print(f"[train] pool built in {time.time() - t_start:.1f}s sizes={[len(x) for x in pool_by_el]}", flush=True)

    t0 = time.time()
    m_centers = [int(x) for x in cfg["m_centers"]]
    alpha2 = float(cfg["alpha2"])
    rms_floor = float(cfg["rms_floor"])
    fps_method = str(cfg.get("fps_method", "exact"))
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
            fpool_z = int(cfg.get("fps_pool_max_c", fps_pool_max)) if z == 1 else fps_pool_max
            C = select_exact_fps(Xfull, mz_req, rng, fps_pool_max=fpool_z)
        else:
            C = select_fps_projected(Xfull, mz_req, rng, pool_max=fps_pool_max, proj_dim=fps_proj_dim)
        med_d = median_sqdist(Xfull, rng, sample_n=2500)
        scales.append(scale)
        centers.append(np.ascontiguousarray(C))
        den_g.append(denom_gauss_mult * med_d)
        den_m.append(denom_matern_mult * med_d)
        del Xfull
    del pool_by_el
    gc.collect()
    print(f"[train] {fps_method} FPS centers selected in {time.time() - t0:.1f}s (elapsed {time.time() - t_start:.1f}s)", flush=True)

    t0 = time.time()
    P = build_mixed_features(
        e_flat, pf, off, basis, scales, centers, den_g, den_m,
        chunk_mols=int(cfg["chunk_mols"]),
    )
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

    n_vsample = min(2000, n_mol)
    v_sample = np.var(P[:n_vsample], axis=0)
    gauss_vars, matern_vars = [], []
    for z in range(5):
        c0, c1 = c_off_el[z], c_off_el[z + 1]
        gauss_vars.append(float(np.mean(v_sample[c0:c1])) if c1 > c0 else 0.0)
        m0 = m_c_tot + c0
        m1 = m_c_tot + c1
        matern_vars.append(float(np.mean(v_sample[m0:m1])) if m1 > m0 else 0.0)
    print(f"[train] block mean variances gauss={[round(v, 5) for v in gauss_vars]} matern={[round(v, 5) for v in matern_vars]}", flush=True)
    nonempty_vars = [v for v in (gauss_vars + matern_vars) if v != 0.0]
    if len(nonempty_vars) == 0 or max(nonempty_vars) <= 1e-10:
        raise RuntimeError("Feature block variance check failed: degenerate/constant features")

    # Offload centers to a temporary npz during feature-fitting/IRLS to keep peak RSS low
    Path(args.output).mkdir(parents=True, exist_ok=True)
    tmp_centers_path = Path(args.output) / "_tmp_centers_offload.npz"
    np.savez(tmp_centers_path, **{f"c_{z}": centers[z] for z in range(5)})
    centers = []
    gc.collect()

    E_mat = composition_from_e(e_flat, off)
    E_aug = np.column_stack([E_mat, np.ones(n_mol, dtype=np.float64)])
    atom_sol, *_ = np.linalg.lstsq(E_aug, y, rcond=None)
    res = y - E_aug @ atom_sol
    mu_res = float(res.mean())
    yc = res - mu_res

    # Full-train ridge warm start + guaranteed fallback weight vector (single Gram buffer reused)
    chunk_gram = int(cfg["chunk_gram"])
    rl_fixed = float(cfg.get("huber_rl_fixed", 4.5e-13))
    delta_fixed = float(cfg.get("huber_delta_fixed", 0.014))

    G_buf = np.zeros((W, W), dtype=np.float64, order="F")
    b_buf = np.zeros(W, dtype=np.float64)
    G_buf, b_buf = gram_and_rhs(P, None, yc, chunk=chunk_gram, G_out=G_buf, b_out=b_buf)
    md_full = float(np.trace(G_buf)) / float(W)
    lam_full = rl_fixed * md_full

    w_full = solve_spd(G_buf, lam_full, b_buf)
    if w_full is None:
        for mult in (10.0, 100.0, 1000.0):
            if (time.time() - t_start) > budget_total - 20.0:
                break
            G_buf, b_buf = gram_and_rhs(P, None, yc, chunk=chunk_gram, G_out=G_buf, b_out=b_buf)
            w_full = solve_spd(G_buf, lam_full * mult, b_buf)
            if w_full is not None:
                break
    print(f"[train] full-train ridge solved (ok={w_full is not None}) at rl={rl_fixed:.3g} elapsed={time.time() - t_start:.1f}s", flush=True)
    if w_full is None:
        raise RuntimeError("Full-train ridge failed; cannot form valid fallback")

    n_final = int(cfg["huber_iter_final"])
    hard_start = float(cfg.get("huber_hard_start_s", 1080.0))
    guard_fac = float(cfg.get("huber_guard_factor", 1.03))
    n_full_done = 0
    holdout_mae_final = None
    if delta_fixed > 0.0 and (time.time() - t_start) < min(budget_total, hard_start):
        est_full_it_s = 60.0
        for it in range(n_final):
            el = time.time() - t_start
            if el >= hard_start or el + guard_fac * est_full_it_s > budget_total:
                print(f"[train] final IRLS stopped by budget guard before it={it+1} elapsed={el:.1f}s est_it={est_full_it_s:.1f}s", flush=True)
                break
            t_it = time.time()
            r_full = P @ w_full - yc
            wt_full = np.minimum(1.0, delta_fixed / (np.abs(r_full) + 1e-12))
            G_buf, b_buf = gram_and_rhs(P, None, yc, wt=wt_full, chunk=chunk_gram, G_out=G_buf, b_out=b_buf)
            w_next = solve_spd(G_buf, lam_full, b_buf)
            dt_it = time.time() - t_it
            est_full_it_s = max(10.0, 0.5 * est_full_it_s + 0.5 * dt_it)
            if w_next is not None:
                w_full = w_next
                n_full_done += 1
            print(f"[train] final IRLS it={it+1} ok={w_next is not None} took {dt_it:.1f}s (elapsed {time.time() - t_start:.1f}s)", flush=True)
    del G_buf, b_buf
    gc.collect()

    t_save = time.time()
    with np.load(tmp_centers_path, allow_pickle=False) as cd:
        centers = [np.asarray(cd[f"c_{z}"], dtype=np.float64) for z in range(5)]
    t_save_load = time.time() - t_save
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
    try:
        tmp_centers_path.unlink()
    except OSError:
        pass
    save_wall = time.time() - t_save

    train_mae_diag = None
    if time.time() - t_start < budget_total - 60.0:
        n_diag = min(1000, n_mol)
        sub_off_d = off[:n_diag + 1]
        P_diag = build_mixed_features(e_flat[:sub_off_d[-1]], pf[:sub_off_d[-1]], sub_off_d, basis, scales, centers, den_g, den_m, chunk_mols=n_diag)
        diag_pred = (P_diag * col_scale[None, :]) @ w_full + E_mat[:n_diag] @ atom_sol[:5] + offset_const
        train_mae_diag = float(np.mean(np.abs(diag_pred - y[:n_diag])))
        del P_diag

    (Path(args.output) / "train_summary.json").write_text(json.dumps({
        "train_mae_first2000_ev": train_mae_diag,
        "holdout_lambda_mae_ev": None,
        "holdout_huber_mae_ev": holdout_mae_final,
        "huber_delta_best": delta_fixed if n_full_done > 0 else 0.0,
        "rel_lambda_best": rl_fixed,
        "huber_rl_best": rl_fixed,
        "n_final_irls_done": n_full_done,
        "n_train": n_mol,
        "save_wall_s": save_wall,
        "train_wall_s": time.time() - t_start,
    }))
    print(f"[train] first2000 train MAE {train_mae_diag} eV, total train time {time.time() - t_start:.1f}s (save {save_wall:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
