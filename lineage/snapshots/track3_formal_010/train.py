"""Train script: fine-basis broad Gaussian + Matern-5/2 features with Huber-IRLS ridge (track3, cand_010)."""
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
    select_fps_projected, median_sqdist, composition_from_e, build_mixed_features,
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
        Xc = P[rc]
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


def main():
    threadpool_limits(limits=32)
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-data", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--output", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = dict(DEFAULT_CONFIG)
    cfg.update({
        "holdout_frac": 0.10,
        "huber_deltas": [0.015],
        "huber_iter_sel": 3,
        "huber_iter_final": 4,
        "rl_grid_lo": -13.0,
        "rl_grid_hi": -8.0,
        "rl_grid_n": 13,
    })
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
        C = select_fps_projected(Xfull, mz_req, rng, pool_max=fps_pool_max, proj_dim=fps_proj_dim)
        med_d = median_sqdist(Xfull, rng, sample_n=2500)
        scales.append(scale)
        centers.append(np.ascontiguousarray(C))
        den_g.append(denom_gauss_mult * med_d)
        den_m.append(denom_matern_mult * med_d)
        del Xfull
    del pool_by_el
    print(f"[train] FPS centers selected in {time.time() - t0:.1f}s", flush=True)

    t0 = time.time()
    P = build_mixed_features(
        e_flat, pf, off, basis, scales, centers, den_g, den_m,
        chunk_mols=int(cfg["chunk_mols"]),
    )
    mu_P = P.mean(axis=0)
    P -= mu_P[None, :]
    W = P.shape[1]
    print(f"[train] mixed features {P.shape} built in {time.time() - t0:.1f}s", flush=True)

    E_mat = composition_from_e(e_flat, off)
    E_aug = np.column_stack([E_mat, np.ones(n_mol, dtype=np.float64)])
    atom_sol, *_ = np.linalg.lstsq(E_aug, y, rcond=None)
    res = y - E_aug @ atom_sol
    mu_res = float(res.mean())
    yc = res - mu_res

    # 5. rel_lambda selection on 8% holdout using chunked dsyrk Gram on tr_sub
    t0 = time.time()
    perm = rng.permutation(n_mol)
    n_hold = int(max(500, int(cfg["holdout_frac"]) * n_mol))
    va_sub = np.ascontiguousarray(perm[:n_hold])
    tr_sub = np.ascontiguousarray(perm[n_hold:])
    P_va = np.ascontiguousarray(P[va_sub])
    yc_va = yc[va_sub]

    G_sub, b_sub = gram_and_rhs(P, tr_sub, yc, chunk=2000)
    mean_diag_sub = float(np.trace(G_sub)) / float(W)
    best_rl, best_hold_mae = 1e-11, float("inf")
    rl_lo = float(cfg.get("rl_grid_lo", -14.0))
    rl_hi = float(cfg.get("rl_grid_hi", -7.0))
    rl_n = int(cfg.get("rl_grid_n", 15))
    for rl in np.logspace(rl_lo, rl_hi, rl_n):
        Gc = G_sub.copy()
        w_t = solve_spd(Gc, float(rl) * mean_diag_sub, b_sub)
        if w_t is None:
            continue
        mae = float(np.mean(np.abs(P_va @ w_t - yc_va)))
        if mae < best_hold_mae:
            best_hold_mae = mae
            best_rl = float(rl)
    for mult in (0.5623, 1.778):
        rl_t = float(best_rl) * mult
        if rl_t < 1e-15 or rl_t > 1e-2:
            continue
        Gc = G_sub.copy()
        w_t = solve_spd(Gc, rl_t * mean_diag_sub, b_sub)
        if w_t is None:
            continue
        mae = float(np.mean(np.abs(P_va @ w_t - yc_va)))
        if mae < best_hold_mae:
            best_hold_mae = mae
            best_rl = rl_t
    print(f"[train] ridge best rel_lambda {best_rl:.4g} holdout MAE {best_hold_mae:.6f} eV ({time.time() - t0:.1f}s)", flush=True)

    # 6. Huber delta selection on the SAME tr_sub with the SAME lam_sub as ridge holdout
    t0 = time.time()
    lam_sub = best_rl * mean_diag_sub
    w0_sub = solve_spd(G_sub, lam_sub, b_sub)
    del G_sub, b_sub
    md_full = 0.0
    for r0 in range(0, n_mol, 4000):
        sl = P[r0:r0 + 4000]
        md_full += float(np.sum(sl * sl))
    md_full /= float(W)

    best_delta, best_huber_mae = 0.0, best_hold_mae
    w_best_sub = None
    n_sel_iter = int(cfg["huber_iter_sel"])
    deltas_cfg = list(cfg["huber_deltas"])
    if w0_sub is not None:
        Gw_buf = np.zeros((W, W), dtype=np.float64, order="F")
        bw_buf = np.zeros(W, dtype=np.float64)
        for delta in deltas_cfg:
            delta = float(delta)
            if delta <= 0.0:
                continue
            w_cur = w0_sub.copy()
            for _it in range(n_sel_iter):
                r_all = P @ w_cur - yc
                wt_all = np.minimum(1.0, delta / (np.abs(r_all) + 1e-12))
                Gw_buf, bw_buf = gram_and_rhs(P, tr_sub, yc, wt=wt_all[tr_sub], chunk=2000, G_out=Gw_buf, b_out=bw_buf)
                w_next = solve_spd(Gw_buf, lam_sub, bw_buf)
                if w_next is None:
                    break
                w_cur = w_next
            hm = float(np.mean(np.abs(P_va @ w_cur - yc_va)))
            print(f"[train] huber delta={delta} holdout MAE {hm:.6f} eV (elapsed {time.time() - t0:.1f}s)", flush=True)
            if hm < best_huber_mae:
                best_huber_mae = hm
                best_delta = delta
                w_best_sub = w_cur.copy()
        del Gw_buf, bw_buf

    # 6b. Warm-started rel_lambda refinement under Huber objective (monotonic vs holdout baseline)
    rl_final = best_rl
    if best_delta > 0.0 and w_best_sub is not None:
        t_ref = time.time()
        best_rl_ref_mae = best_huber_mae
        best_rl_ref = best_rl
        Gw_buf = np.zeros((W, W), dtype=np.float64, order="F")
        bw_buf = np.zeros(W, dtype=np.float64)
        for mult in (0.35, 3.0):
            rl_cand = float(best_rl) * mult
            lam_cand = rl_cand * mean_diag_sub
            w_cur = w_best_sub.copy()
            for _it in range(2):
                r_all = P @ w_cur - yc
                wt_all = np.minimum(1.0, best_delta / (np.abs(r_all) + 1e-12))
                Gw_buf, bw_buf = gram_and_rhs(P, tr_sub, yc, wt=wt_all[tr_sub], chunk=2000, G_out=Gw_buf, b_out=bw_buf)
                w_next = solve_spd(Gw_buf, lam_cand, bw_buf)
                if w_next is None:
                    break
                w_cur = w_next
            hm = float(np.mean(np.abs(P_va @ w_cur - yc_va)))
            print(f"[train] huber rel_lambda refine mult={mult} (rl={rl_cand:.3e}) holdout MAE {hm:.6f} eV", flush=True)
            if hm < best_rl_ref_mae:
                best_rl_ref_mae = hm
                best_rl_ref = rl_cand
        del Gw_buf, bw_buf
        if best_rl_ref != best_rl:
            rl_final = best_rl_ref
            best_huber_mae = best_rl_ref_mae
            print(f"[train] refined Huber rel_lambda {best_rl:.4g} -> {rl_final:.4g} (holdout {best_huber_mae:.6f} eV, {time.time() - t_ref:.1f}s)", flush=True)
    best_rl = rl_final
    del w_best_sub
    del P_va
    print(f"[train] selected delta={best_delta} rel_lambda={best_rl:.4g} (holdout {best_huber_mae:.6f} eV)", flush=True)

    # 7. Final fit on 100% train fold (IRLS if best_delta > 0)
    t0 = time.time()
    lam_full = best_rl * md_full
    all_rows = np.arange(n_mol, dtype=np.int64)
    w_full = None
    for mult in (1.0, 10.0, 100.0):
        Gf, bf = gram_and_rhs(P, all_rows, yc, chunk=2000)
        w_try = solve_spd(Gf, lam_full * mult, bf)
        if w_try is not None:
            w_full = w_try
            break
    if w_full is None:
        raise RuntimeError("Final ridge Cholesky failed for all multipliers")
    if best_delta > 0.0:
        n_final = int(cfg["huber_iter_final"])
        G_buf = np.zeros((W, W), dtype=np.float64, order="F")
        b_buf = np.zeros(W, dtype=np.float64)
        for _it in range(n_final):
            r_full = P @ w_full - yc
            wt_full = np.minimum(1.0, best_delta / (np.abs(r_full) + 1e-12))
            G_buf, b_buf = gram_and_rhs(P, all_rows, yc, wt=wt_full, chunk=2000, G_out=G_buf, b_out=b_buf)
            w_next = solve_spd(G_buf, lam_full, b_buf)
            if w_next is not None:
                w_full = w_next
        del G_buf

    art = Path(args.output) / "artifact"
    art.mkdir(parents=True, exist_ok=True)
    offset_const = float(atom_sol[5] + mu_res - mu_P @ w_full)
    save_dict = {
        "w": np.asarray(w_full, dtype=np.float64),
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

    n_diag = min(2000, n_mol)
    sub_off_d = off[:n_diag + 1]
    P_diag = build_mixed_features(e_flat[:sub_off_d[-1]], pf[:sub_off_d[-1]], sub_off_d, basis, scales, centers, den_g, den_m, chunk_mols=n_diag)
    diag_pred = P_diag @ w_full + E_mat[:n_diag] @ atom_sol[:5] + offset_const
    train_mae_diag = float(np.mean(np.abs(diag_pred - y[:n_diag])))

    (Path(args.output) / "train_summary.json").write_text(json.dumps({
        "train_mae_first2000_ev": train_mae_diag,
        "holdout_lambda_mae_ev": best_hold_mae,
        "holdout_huber_mae_ev": best_huber_mae,
        "huber_delta_best": best_delta,
        "rel_lambda_best": best_rl,
        "n_train": n_mol,
        "train_wall_s": time.time() - t_start,
    }))
    print(f"[train] first2000 train MAE {train_mae_diag:.6f} eV, total train time {time.time() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
