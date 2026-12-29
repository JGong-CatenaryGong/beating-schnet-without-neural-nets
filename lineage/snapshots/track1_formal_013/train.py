"""Joint additive atomic Gaussian KRR + Gp linear branch + two-view global Gp-RBF kernel branch via exact Schur-complement LU solve."""
from __future__ import annotations

import os
os.environ["OPENBLAS_THREAD_TIMEOUT"] = "0"

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
from scipy.linalg.blas import dsyrk, dgemm
from scipy.linalg.lapack import dgetrf, dgetrs

from model_core import (
    DEFAULT_PARAMS,
    default_basis,
    element_counts,
    fit_pca_models,
    project_data,
    select_landmarks_from_proj,
    med_sig,
    StreamPhiBuilder,
    mirror_upper_to_lower,
)
from gp_features import (
    gp_default_params,
    global_pair_feats,
    global_angle_feats,
    angle_default_params,
    angle_cos_centers,
    rbf_global_feats,
)

hp_gp_keys = ("gp_nc", "gp_rmin", "gp_rmax", "gp_sigma", "gp_rc")


def load_flat(path):
    d = np.load(path, allow_pickle=False)
    return (
        np.asarray(d["z_flat"], dtype=np.int16),
        np.asarray(d["pos_flat"], dtype=np.float64),
        np.asarray(d["offsets"], dtype=np.int64),
        np.asarray(d["y_u0_ev"], dtype=np.float64),
    )


def restore_from_file_into(G, path, M):
    bcols = 128
    buf = bytearray(bcols * M * 8)
    with open(path, "rb") as f:
        for a in range(0, M, bcols):
            b = min(M, a + bcols)
            nbytes = (b - a) * M * 8
            f.readinto(memoryview(buf)[:nbytes])
            arr = np.frombuffer(buf[:nbytes], dtype=np.float64).reshape((M, b - a), order="F")
            G[:, a:b] = arr


def lu_solve_matrix(lu, piv, rhs):
    b_copy = np.array(rhs, dtype=np.float64, order="F", copy=True)
    x, info = dgetrs(lu, piv, b_copy, overwrite_b=1)
    if info != 0:
        return None, info
    return np.asarray(x, dtype=np.float64, order="F"), 0


def col_rms_with_floor(ss, cnt):
    r = np.sqrt(ss / max(cnt, 1))
    return np.maximum(r, 0.05 * float(np.median(r[r > 0]))).astype(np.float64)


def main():
    t_start = time.time()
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
    hp["soft_budget_s"] = 840.0
    hp["chunk_mols"] = 512
    hp.update(cfg)
    gpd = gp_default_params()
    for k in hp_gp_keys:
        if k in hp:
            gpd[k] = hp[k]
    apd = angle_default_params()
    for k in ("ga_ncos", "ga_cos_sig", "ga_rc_nb"):
        if k in hp:
            apd[k] = hp[k]

    soft_budget = float(hp.get("soft_budget_s", 840.0))
    b = default_basis()
    z, p, off, y = load_flat(args.train_data)
    n_train = len(off) - 1

    E = element_counts(z, off)
    atom_coef, *_ = np.linalg.lstsq(E, y, rcond=None)
    res = y - E @ atom_coef
    res_mean = float(res.mean())
    res_c = np.ascontiguousarray(res - res_mean, dtype=np.float64)
    del E, res

    gp_centers = np.linspace(float(gpd["gp_rmin"]), float(gpd["gp_rmax"]), int(gpd["gp_nc"])).astype(np.float64)
    gp_sigma = np.float64(gpd["gp_sigma"])
    gp_rc = np.float64(gpd["gp_rc"])
    D_g = int(gp_centers.shape[0]) * 15 + 15
    ga_centers = angle_cos_centers(int(apd["ga_ncos"]))
    ga_sig = np.float64(apd["ga_cos_sig"])
    ga_rc = np.float64(apd["ga_rc_nb"])
    D_ga = int(5 * 15 * len(ga_centers))

    # Stream column RMS normalization stats for Gp and Ga on training molecules
    gp_sumsq = np.zeros(D_g, dtype=np.float64)
    ga_sumsq = np.zeros(D_ga, dtype=np.float64)
    gp_cnt = 0
    for s0 in range(0, n_train, 2000):
        s1 = min(n_train, s0 + 2000)
        zs = z[off[s0]:off[s1]]
        ps = p[off[s0]:off[s1]]
        oo = off[s0:s1 + 1] - off[s0]
        gp_sumsq += np.sum(global_pair_feats(zs, ps, oo, gp_centers, gp_sigma, gp_rc) ** 2, axis=0)
        ga_sumsq += np.sum(global_angle_feats(zs, ps, oo, ga_centers, ga_sig, ga_rc) ** 2, axis=0)
        gp_cnt += (s1 - s0)
    gp_rms = col_rms_with_floor(gp_sumsq, gp_cnt)
    ga_rms = col_rms_with_floor(ga_sumsq, gp_cnt)

    # View A global kernel landmarks on Gp fingerprint (identical to cand_012)
    M_gA = int(hp.get("m_global_a", 2000))
    mult_gA = float(hp.get("mult_g_a", 1.0))
    rng_a = np.random.default_rng(int(args.seed) + 42)
    c_idx_A = rng_a.choice(n_train, min(M_gA, n_train), replace=False)
    Cglob_A = np.empty((len(c_idx_A), D_g), dtype=np.float64)
    for k, mi in enumerate(c_idx_A):
        zs = z[off[mi]:off[mi + 1]]
        ps = p[off[mi]:off[mi + 1]]
        oo = np.array([0, len(zs)], dtype=np.int64)
        Cglob_A[k] = global_pair_feats(zs, ps, oo, gp_centers, gp_sigma, gp_rc)[0]
    Cglob_A /= gp_rms
    subA = Cglob_A[:min(400, len(Cglob_A))]
    d2A = np.maximum(np.sum(subA * subA, 1)[:, None] + np.sum(subA * subA, 1)[None, :] - 2.0 * (subA @ subA.T), 0.0)
    nzA = d2A[d2A > 1e-12]
    sig_gA = (float(np.sqrt(np.median(nzA))) if len(nzA) else 10.0) * mult_gA

    # View B global kernel landmarks on combined [Gp, Ga] fingerprint
    M_gB = int(hp.get("m_global_b", 2000))
    mult_gB = float(hp.get("mult_g_b", 1.0))
    rng_b = np.random.default_rng(int(args.seed) + 43)
    c_idx_B = rng_b.choice(n_train, min(M_gB, n_train), replace=False)
    Cglob_B = np.empty((len(c_idx_B), D_g + D_ga), dtype=np.float64)
    for k, mi in enumerate(c_idx_B):
        zs = z[off[mi]:off[mi + 1]]
        ps = p[off[mi]:off[mi + 1]]
        oo = np.array([0, len(zs)], dtype=np.int64)
        gpb = global_pair_feats(zs, ps, oo, gp_centers, gp_sigma, gp_rc)[0] / gp_rms
        gab = global_angle_feats(zs, ps, oo, ga_centers, ga_sig, ga_rc)[0] / ga_rms
        Cglob_B[k, :D_g] = gpb
        Cglob_B[k, D_g:] = gab
    subB = Cglob_B[:min(400, len(Cglob_B))]
    d2B = np.maximum(np.sum(subB * subB, 1)[:, None] + np.sum(subB * subB, 1)[None, :] - 2.0 * (subB @ subB.T), 0.0)
    nzB = d2B[d2B > 1e-12]
    sig_gB = (float(np.sqrt(np.median(nzB))) if len(nzB) else 10.0) * mult_gB
    M_g = len(Cglob_A) + len(Cglob_B)

    t_p0 = time.time()
    models = fit_pca_models(
        z, p, off, b, max_mols=int(hp["pca_mols"]),
        k_rad=int(hp["k_rad"]), k_ang=int(hp["k_ang"]), seed=int(args.seed) + 17,
    )
    t_pca = time.time() - t_p0
    kr_list = [models[e][1].shape[1] for e in range(5)]
    t_p1 = time.time()
    proj_data, _ = project_data(z, p, off, models, b)
    t_proj = time.time() - t_p1

    scale_m = min(1.0, (float(n_train) / 18000.0) ** 2)
    m_targets = [int(round(int(hp[k]) * scale_m)) for k in ("m_h", "m_c", "m_n", "m_o", "m_f")]
    t_l0 = time.time()
    lm_list = select_landmarks_from_proj(
        proj_data, m_targets, float(hp["fps_frac"]), int(hp["pool_size"]), int(args.seed), kr_list=kr_list,
    )
    t_lm = time.time() - t_l0
    sig_e = med_sig(lm_list, mult=float(hp["mult"]))
    M_per = [c.shape[0] for c in lm_list]
    M_k = int(sum(M_per))

    del proj_data
    gc.collect()

    chunk_mols = int(hp.get("chunk_mols", 512))
    pb = StreamPhiBuilder(z, p, off, models, b, lm_list, sig_e, chunk_mols=chunk_mols)
    M_A = M_k + D_g

    out_dir = Path(args.output)
    art = out_dir / "artifact"
    art.mkdir(parents=True, exist_ok=True)
    gfile = out_dir / "_gramA_backup.bin"

    G_A = np.zeros((M_A, M_A), dtype=np.float64, order="F")
    G_B = np.zeros((M_g, M_g), dtype=np.float64, order="F")
    C_AB = np.zeros((M_A, M_g), dtype=np.float64, order="F")
    b_A = np.zeros(M_A, dtype=np.float64)
    b_B = np.zeros(M_g, dtype=np.float64)
    P_A = np.empty((chunk_mols, M_A), dtype=np.float64)
    t_fill, t_mm = 0.0, 0.0
    for ci in range(pb.n_chunks):
        s0, s1 = pb.chunk_meta[ci][0], pb.chunk_meta[ci][1]
        nc = s1 - s0
        tf0 = time.time()
        Pb = pb.fill_chunk(ci)
        P_A[:nc, :M_k] = Pb
        zs = z[off[s0]:off[s1]]
        ps = p[off[s0]:off[s1]]
        oo = off[s0:s1 + 1] - off[s0]
        Gb = global_pair_feats(zs, ps, oo, gp_centers, gp_sigma, gp_rc) / gp_rms
        Gab = global_angle_feats(zs, ps, oo, ga_centers, ga_sig, ga_rc) / ga_rms
        P_A[:nc, M_k:] = Gb
        PgA = rbf_global_feats(Gb, Cglob_A, sig_gA)
        F2 = np.hstack([Gb, Gab])
        PgB = rbf_global_feats(F2, Cglob_B, sig_gB)
        Pgb = np.hstack([PgA, PgB])
        del PgA, PgB, F2
        t_fill += time.time() - tf0
        tm0 = time.time()
        dsyrk(1.0, P_A[:nc], beta=1.0, c=G_A, trans=1, lower=0, overwrite_c=1)
        dsyrk(1.0, Pgb, beta=1.0, c=G_B, trans=1, lower=0, overwrite_c=1)
        dgemm(1.0, P_A[:nc], Pgb, beta=1.0, c=C_AB, trans_a=1, trans_b=0, overwrite_c=1)
        b_A += P_A[:nc].T @ res_c[s0:s1]
        b_B += Pgb.T @ res_c[s0:s1]
        t_mm += time.time() - tm0
    mirror_upper_to_lower(G_A)
    mirror_upper_to_lower(G_B)
    t_gram_total = time.time() - t_start
    del pb, P_A
    gc.collect()

    G_B_clean = G_B
    gbb_mean = float(np.mean(np.diag(G_A)[M_k:]))
    diag_B = np.diag(G_B_clean).copy()
    meanB_A = float(np.mean(diag_B[:len(Cglob_A)]))
    meanB_B = float(np.mean(diag_B[len(Cglob_A):]))
    rbr = float(hp.get("gp_reg_rel", 2.0e-8))
    reg_b0 = rbr * gbb_mean
    rg_rel = float(hp.get("pg_reg_rel", 1.0e-6))
    reg_B_base = np.empty(M_g, dtype=np.float64)
    reg_B_base[:len(Cglob_A)] = rg_rel * meanB_A
    reg_B_base[len(Cglob_A):] = rg_rel * meanB_B

    G_A.tofile(str(gfile))
    sample_rows_A = np.concatenate([
        np.linspace(0, M_k - 1, 56, dtype=np.int64),
        np.linspace(M_k, M_A - 1, 8, dtype=np.int64),
    ])
    Gsamp_A = G_A[sample_rows_A, :].copy()
    Csamp_A = C_AB[sample_rows_A, :].copy()
    b_A_samp = b_A[sample_rows_A].copy()
    sample_rows_B = np.linspace(0, M_g - 1, min(16, M_g), dtype=np.int64)
    b_B_samp = b_B[sample_rows_B].copy()
    bnorm = float(np.linalg.norm(np.concatenate([b_A_samp, b_B_samp]))) + 1e-12

    reg0 = float(hp["reg"])
    reg_ladder = [reg0, reg0 * 1.5, reg0 * 2.5, reg0 * 5.0, reg0 * 10.0]
    best_w_A = None
    best_w_B = None
    best_rel_res = float("inf")
    reg_used = reg0
    reg_b_used = reg_b0
    reg_g_used = rg_rel
    t_c0 = time.time()

    try:
        for pass_idx, reg_w in enumerate(reg_ladder):
            scale_f = reg_w / reg0
            reg_diag_A = np.empty(M_A, dtype=np.float64)
            reg_diag_A[:M_k] = reg_w
            reg_diag_A[M_k:] = reg_b0 * scale_f
            reg_B_vec = reg_B_base * scale_f
            if pass_idx > 0:
                if (time.time() - t_start) > (soft_budget - 120.0) and best_w_A is not None:
                    break
                restore_from_file_into(G_A, str(gfile), M_A)
            G_A.flat[::M_A + 1] += reg_diag_A
            lu_A, piv_A, info = dgetrf(G_A, overwrite_a=1)
            if info != 0:
                continue
            w_A0, i0 = lu_solve_matrix(lu_A, piv_A, b_A.reshape(-1, 1))
            if i0 != 0 or w_A0 is None:
                continue
            w_A0 = w_A0[:, 0]
            X, ix = lu_solve_matrix(lu_A, piv_A, C_AB)
            if ix != 0 or X is None:
                continue
            S = np.zeros((M_g, M_g), dtype=np.float64, order="F")
            dgemm(1.0, C_AB, X, beta=0.0, c=S, trans_a=1, trans_b=0, overwrite_c=1)
            S *= -1.0
            S += G_B_clean
            S.flat[::M_g + 1] += reg_B_vec
            rhs_B = b_B - C_AB.T @ w_A0
            lu_B, piv_B, infoB = dgetrf(S, overwrite_a=1)
            if infoB != 0:
                del X
                continue
            w_B_cand, ib = lu_solve_matrix(lu_B, piv_B, rhs_B.reshape(-1, 1))
            del lu_B
            if ib != 0 or w_B_cand is None:
                del X
                continue
            w_B_cand = w_B_cand[:, 0]
            w_A_cand = np.asarray(w_A0 - X @ w_B_cand, dtype=np.float64).copy()
            del X
            w_B_cand = np.asarray(w_B_cand, dtype=np.float64).copy()
            if not np.all(np.isfinite(w_A_cand)) or not np.all(np.isfinite(w_B_cand)):
                continue
            res_A = Gsamp_A @ w_A_cand + Csamp_A @ w_B_cand + reg_diag_A[sample_rows_A] * w_A_cand[sample_rows_A] - b_A_samp
            res_B = (C_AB[:, sample_rows_B].T @ w_A_cand) + (G_B_clean[sample_rows_B, :] @ w_B_cand) + reg_B_vec[sample_rows_B] * w_B_cand[sample_rows_B] - b_B_samp
            rel_res = float(np.sqrt(np.dot(res_A, res_A) + np.dot(res_B, res_B))) / bnorm
            if rel_res < best_rel_res:
                best_rel_res = rel_res
                best_w_A = w_A_cand
                best_w_B = w_B_cand
                reg_used = reg_w
                reg_b_used = reg_b0 * scale_f
                reg_g_used = rg_rel * scale_f
            if rel_res < 1e-8:
                best_w_A = w_A_cand
                best_w_B = w_B_cand
                reg_used = reg_w
                reg_b_used = reg_b0 * scale_f
                reg_g_used = rg_rel * scale_f
                break
    finally:
        del G_A, Gsamp_A, Csamp_A
        if gfile.exists():
            gfile.unlink()
        gc.collect()

    if best_w_A is None:
        raise RuntimeError("Schur LU ridge solve failed to produce finite weights")

    w_full = np.concatenate([best_w_A, best_w_B]).astype(np.float64)
    save_dict = dict(
        w=np.asarray(w_full, dtype=np.float64),
        atom_coef=np.asarray(atom_coef, dtype=np.float64),
        res_mean=np.array(res_mean, dtype=np.float64),
        sig_e=np.asarray(sig_e, dtype=np.float64),
        M_per=np.asarray(M_per, dtype=np.int64),
        reg_used=np.array(reg_used, dtype=np.float64),
        reg_b_used=np.array(reg_b_used, dtype=np.float64),
        reg_g_used=np.array(reg_g_used, dtype=np.float64),
        gp_centers=gp_centers,
        gp_sigma=np.array(gp_sigma, dtype=np.float64),
        gp_rc=np.array(gp_rc, dtype=np.float64),
        gp_rms=np.asarray(gp_rms, dtype=np.float64),
        Cglob_A=np.asarray(Cglob_A, dtype=np.float64),
        sig_gA=np.array(sig_gA, dtype=np.float64),
        ga_centers=ga_centers,
        ga_sig=np.array(ga_sig, dtype=np.float64),
        ga_rc=np.array(ga_rc, dtype=np.float64),
        ga_rms=np.asarray(ga_rms, dtype=np.float64),
        Cglob_B=np.asarray(Cglob_B, dtype=np.float64),
        sig_gB=np.array(sig_gB, dtype=np.float64),
        **b,
    )
    for e in range(5):
        save_dict[f"lm_{e}"] = np.asarray(lm_list[e], dtype=np.float64)
        mu_r, Vr, mu_a, Va = models[e]
        save_dict[f"mu_r_{e}"] = np.asarray(mu_r, dtype=np.float64)
        save_dict[f"Vr_{e}"] = np.asarray(Vr, dtype=np.float64)
        save_dict[f"mu_a_{e}"] = np.asarray(mu_a, dtype=np.float64)
        save_dict[f"Va_{e}"] = np.asarray(Va, dtype=np.float64)
    np.savez(art / "model.npz", **save_dict)
    (out_dir / "train_summary.json").write_text(json.dumps({
        "n_train": n_train, "M_k": M_k, "D_g": D_g, "M_g": M_g, "M_A": M_A,
        "reg_used": float(reg_used), "reg_b_used": float(reg_b_used), "pg_reg_rel_used": float(reg_g_used),
        "best_rel_res": best_rel_res, "mult": float(hp["mult"]),
        "sig_gA": sig_gA, "sig_gB": sig_gB,
        "wall_s": round(time.time() - t_start, 2),
        "t_pca": round(t_pca, 2), "t_proj": round(t_proj, 2), "t_lm": round(t_lm, 2),
        "t_fill": round(t_fill, 2), "t_mm": round(t_mm, 2),
        "t_gram_stage": round(t_gram_total, 2),
        "t_lu_and_save": round(time.time() - t_c0, 2),
    }))


if __name__ == "__main__":
    main()
