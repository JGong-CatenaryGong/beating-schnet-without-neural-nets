"""Joint additive atomic Gaussian KRR (per-element mult_e) + Gp linear + 5-view global RBF Schur LU solve with in-place G_B Schur accumulation."""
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
    global_torsion_feats,
    angle_default_params,
    angle_cos_centers,
    rbf_global_feats,
)
from topo_features import topo_pair_feats

hp_gp_keys = ("gp_nc", "gp_rmin", "gp_rmax", "gp_sigma", "gp_rc")


def load_flat(path):
    d = np.load(path, allow_pickle=False)
    return (
        np.asarray(d["z_flat"], dtype=np.int16),
        np.asarray(d["pos_flat"], dtype=np.float64),
        np.asarray(d["offsets"], dtype=np.int64),
        np.asarray(d["y_u0_ev"], dtype=np.float64),
    )


def save_rect_to_file(arr, path):
    rows, cols = arr.shape
    buf = bytearray(64 * cols * 8)
    mv = memoryview(buf)
    with open(path, "wb") as f:
        for r0 in range(0, rows, 64):
            r1 = min(rows, r0 + 64)
            chunk = np.ascontiguousarray(arr[r0:r1, :]).ravel()
            nbytes = (r1 - r0) * cols * 8
            mv[:nbytes] = chunk.tobytes()
            f.write(mv[:nbytes])


def restore_rect_from_file_into(arr, path, rows, cols):
    bcols = 64
    buf = bytearray(bcols * cols * 8)
    with open(path, "rb") as f:
        for r0 in range(0, rows, bcols):
            r1 = min(rows, r0 + bcols)
            nbytes = (r1 - r0) * cols * 8
            f.readinto(memoryview(buf)[:nbytes])
            block = np.frombuffer(buf[:nbytes], dtype=np.float64).reshape((r1 - r0, cols))
            arr[r0:r1, :] = block


def col_rms_with_floor(ss, cnt):
    r = np.sqrt(ss / max(cnt, 1))
    return np.maximum(r, 0.05 * float(np.median(r[r > 0]))).astype(np.float64)


def build_landmark_features(c_idx, z, p, off, feat_fn):
    out = None
    for k, mi in enumerate(c_idx):
        zs = z[off[mi]:off[mi + 1]]
        ps = p[off[mi]:off[mi + 1]]
        oo = np.array([0, len(zs)], dtype=np.int64)
        row = feat_fn(zs, ps, oo)[0]
        if out is None:
            out = np.empty((len(c_idx), len(row)), dtype=np.float64)
        out[k] = row
    return out


def median_kernel_width(C):
    sub = C[:min(400, len(C))]
    d2 = np.maximum(np.sum(sub * sub, 1)[:, None] + np.sum(sub * sub, 1)[None, :] - 2.0 * (sub @ sub.T), 0.0)
    nz = d2[d2 > 1e-12]
    return float(np.sqrt(np.median(nz))) if len(nz) else 10.0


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
    hp["soft_budget_s"] = 845.0
    hp["chunk_mols"] = 256
    hp["mult_e"] = [1.03, 0.85, 0.90, 0.90, 0.90]
    hp.update(cfg)
    gpd = gp_default_params()
    for k in hp_gp_keys:
        if k in hp:
            gpd[k] = hp[k]
    apd = angle_default_params()
    for k in ("ga_ncos", "ga_cos_sig", "ga_rc_nb"):
        if k in hp:
            apd[k] = hp[k]

    soft_budget = float(hp.get("soft_budget_s", 845.0))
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
    D_gt = 150
    D_gtopo = 720

    gp_sumsq = np.zeros(D_g, dtype=np.float64)
    ga_sumsq = np.zeros(D_ga, dtype=np.float64)
    gt_sumsq = np.zeros(D_gt, dtype=np.float64)
    gtopo_sumsq = np.zeros(D_gtopo, dtype=np.float64)
    gp_cnt = 0
    for s0 in range(0, n_train, 2000):
        s1 = min(n_train, s0 + 2000)
        zs = z[off[s0]:off[s1]]
        ps = p[off[s0]:off[s1]]
        oo = off[s0:s1 + 1] - off[s0]
        gp_sumsq += np.sum(global_pair_feats(zs, ps, oo, gp_centers, gp_sigma, gp_rc) ** 2, axis=0)
        ga_sumsq += np.sum(global_angle_feats(zs, ps, oo, ga_centers, ga_sig, ga_rc) ** 2, axis=0)
        gt_sumsq += np.sum(global_torsion_feats(zs, ps, oo) ** 2, axis=0)
        gtopo_sumsq += np.sum(topo_pair_feats(zs, ps, oo) ** 2, axis=0)
        gp_cnt += (s1 - s0)
    gp_rms = col_rms_with_floor(gp_sumsq, gp_cnt)
    ga_rms = col_rms_with_floor(ga_sumsq, gp_cnt)
    gt_rms = col_rms_with_floor(gt_sumsq, gp_cnt)
    gtopo_rms = col_rms_with_floor(gtopo_sumsq, gp_cnt)

    gp_fn = lambda zs, ps, oo: global_pair_feats(zs, ps, oo, gp_centers, gp_sigma, gp_rc)
    ga_fn = lambda zs, ps, oo: global_angle_feats(zs, ps, oo, ga_centers, ga_sig, ga_rc)

    # View V3: RBF on sqrt-scaled Gp (seed+52)
    gp_sqrt = np.sqrt(gp_rms).astype(np.float64)
    M_gV3 = int(hp.get("m_global_v3", 2000))
    mult_gV3 = float(hp.get("mult_g_v3", 0.8))
    rng_v3 = np.random.default_rng(int(args.seed) + 52)
    c_idx_V3 = rng_v3.choice(n_train, min(M_gV3, n_train), replace=False)
    Cglob_V3 = build_landmark_features(c_idx_V3, z, p, off, lambda zs, ps, oo: gp_fn(zs, ps, oo) / gp_sqrt)
    sig_gV3 = median_kernel_width(Cglob_V3) * mult_gV3

    # View C on [Ga, Gt] (seed+44)
    M_gC = int(hp.get("m_global_c", 2000))
    mult_gC = float(hp.get("mult_g_c", 0.89))
    rng_c = np.random.default_rng(int(args.seed) + 44)
    c_idx_C = rng_c.choice(n_train, min(M_gC, n_train), replace=False)
    Cglob_C = np.hstack([
        build_landmark_features(c_idx_C, z, p, off, ga_fn) / ga_rms,
        build_landmark_features(c_idx_C, z, p, off, global_torsion_feats) / gt_rms,
    ])
    sig_gC = median_kernel_width(Cglob_C) * mult_gC

    # View E on Gtopo (seed+46)
    M_gE = int(hp.get("m_global_e", 2000))
    mult_gE = float(hp.get("mult_g_e", 0.89))
    rng_e = np.random.default_rng(int(args.seed) + 46)
    c_idx_E = rng_e.choice(n_train, min(M_gE, n_train), replace=False)
    Cglob_E = build_landmark_features(c_idx_E, z, p, off, lambda zs, ps, oo: topo_pair_feats(zs, ps, oo)) / gtopo_rms
    sig_gE = median_kernel_width(Cglob_E) * mult_gE

    # View F1 on raw Gp (seed+50)
    M_gF1 = int(hp.get("m_global_f1", 2000))
    mult_gF1 = float(hp.get("mult_g_f1", 0.8))
    rng_f1 = np.random.default_rng(int(args.seed) + 50)
    c_idx_F1 = rng_f1.choice(n_train, min(M_gF1, n_train), replace=False)
    Cglob_F1 = build_landmark_features(c_idx_F1, z, p, off, gp_fn)
    sig_gF1 = median_kernel_width(Cglob_F1) * mult_gF1

    # View V4 on sqrt-Gtopo (seed+55)
    gtopo_sqrt = np.sqrt(gtopo_rms).astype(np.float64)
    M_gV4 = int(hp.get("m_global_v4", 2000))
    mult_gV4 = float(hp.get("mult_g_v4", 0.89))
    rng_v4 = np.random.default_rng(int(args.seed) + 55)
    c_idx_V4 = rng_v4.choice(n_train, min(M_gV4, n_train), replace=False)
    Cglob_V4 = build_landmark_features(c_idx_V4, z, p, off, lambda zs, ps, oo: topo_pair_feats(zs, ps, oo) / gtopo_sqrt)
    sig_gV4 = median_kernel_width(Cglob_V4) * mult_gV4

    nV3, nC, nE, nF1 = len(Cglob_V3), len(Cglob_C), len(Cglob_E), len(Cglob_F1)
    nV4 = len(Cglob_V4)
    M_g = nV3 + nC + nE + nF1 + nV4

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
    mult_e_cfg = hp.get("mult_e")
    if mult_e_cfg is not None:
        mult_e_arr = np.asarray(mult_e_cfg, dtype=np.float64).reshape(5)
        sig_e = med_sig(lm_list, mult=1.0) * mult_e_arr
    else:
        sig_e = med_sig(lm_list, mult=float(hp["mult"]))
    M_per = [c.shape[0] for c in lm_list]
    M_k = int(sum(M_per))

    del proj_data
    gc.collect()

    chunk_mols = int(hp.get("chunk_mols", 256))
    pb = StreamPhiBuilder(z, p, off, models, b, lm_list, sig_e, chunk_mols=chunk_mols)
    M_A = M_k + D_g

    out_dir = Path(args.output)
    art = out_dir / "artifact"
    art.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    gfile = out_dir / "_gramA_backup.bin"
    cfile = out_dir / "_crossAB_backup.bin"
    bfile = out_dir / "_gramB_backup.bin"

    G_A = np.zeros((M_A, M_A), dtype=np.float64, order="F")
    G_B = np.zeros((M_g, M_g), dtype=np.float64, order="F")
    C_AB = np.zeros((M_A, M_g), dtype=np.float64, order="F")
    b_A = np.zeros(M_A, dtype=np.float64)
    b_B = np.zeros(M_g, dtype=np.float64)
    P_A = np.empty((chunk_mols, M_A), dtype=np.float64)
    Pgb = np.empty((chunk_mols, M_g), dtype=np.float64)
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
        Gb_raw = global_pair_feats(zs, ps, oo, gp_centers, gp_sigma, gp_rc)
        Gb = Gb_raw / gp_rms
        Gab = global_angle_feats(zs, ps, oo, ga_centers, ga_sig, ga_rc) / ga_rms
        Gtb = global_torsion_feats(zs, ps, oo) / gt_rms
        Gtpo_raw = topo_pair_feats(zs, ps, oo)
        Gtpob = Gtpo_raw / gtopo_rms
        Gtpob_sqrt = Gtpo_raw / gtopo_sqrt
        Gb_sqrt = Gb_raw / gp_sqrt
        P_A[:nc, M_k:] = Gb
        Pgb[:nc, :nV3] = rbf_global_feats(Gb_sqrt, Cglob_V3, sig_gV3)
        Pgb[:nc, nV3:nV3 + nC] = rbf_global_feats(np.hstack([Gab, Gtb]), Cglob_C, sig_gC)
        Pgb[:nc, nV3 + nC:nV3 + nC + nE] = rbf_global_feats(Gtpob, Cglob_E, sig_gE)
        Pgb[:nc, nV3 + nC + nE:nV3 + nC + nE + nF1] = rbf_global_feats(Gb_raw, Cglob_F1, sig_gF1)
        Pgb[:nc, nV3 + nC + nE + nF1:] = rbf_global_feats(Gtpob_sqrt, Cglob_V4, sig_gV4)
        t_fill += time.time() - tf0
        tm0 = time.time()
        dsyrk(1.0, P_A[:nc], beta=1.0, c=G_A, trans=1, lower=0, overwrite_c=1)
        dsyrk(1.0, Pgb[:nc], beta=1.0, c=G_B, trans=1, lower=0, overwrite_c=1)
        dgemm(1.0, P_A[:nc], Pgb[:nc], beta=1.0, c=C_AB, trans_a=1, trans_b=0, overwrite_c=1)
        b_A += P_A[:nc].T @ res_c[s0:s1]
        b_B += Pgb[:nc].T @ res_c[s0:s1]
        t_mm += time.time() - tm0
    mirror_upper_to_lower(G_A)
    mirror_upper_to_lower(G_B)
    t_gram_total = time.time() - t_start
    del pb, P_A, Pgb
    gc.collect()

    gbb_mean = float(np.mean(np.diag(G_A)[M_k:]))
    diag_B = np.diag(G_B)
    rbr = float(hp.get("gp_reg_rel", 1.0e-5))
    reg_b0 = rbr * gbb_mean
    clip_margin = float(hp.get("res_clip_margin", 0.5))
    res_clip_lo = float(np.min(res_c)) - clip_margin
    res_clip_hi = float(np.max(res_c)) + clip_margin
    rg_rel = float(hp.get("pg_reg_rel", 1.0e-6))
    reg_B_base = np.empty(M_g, dtype=np.float64)
    reg_B_base[:nV3] = rg_rel * float(np.mean(diag_B[:nV3]))
    reg_B_base[nV3:nV3 + nC] = rg_rel * float(np.mean(diag_B[nV3:nV3 + nC]))
    reg_B_base[nV3 + nC:nV3 + nC + nE] = rg_rel * float(np.mean(diag_B[nV3 + nC:nV3 + nC + nE]))
    reg_B_base[nV3 + nC + nE:nV3 + nC + nE + nF1] = rg_rel * float(np.mean(diag_B[nV3 + nC + nE:nV3 + nC + nE + nF1]))
    reg_B_base[nV3 + nC + nE + nF1:] = rg_rel * float(np.mean(diag_B[nV3 + nC + nE + nF1:]))

    save_rect_to_file(G_A, str(gfile))
    save_rect_to_file(C_AB, str(cfile))
    save_rect_to_file(G_B, str(bfile))
    sample_rows_A = np.concatenate([
        np.linspace(0, M_k - 1, 56, dtype=np.int64),
        np.linspace(M_k, M_A - 1, 8, dtype=np.int64),
    ])
    Gsamp_A = G_A[sample_rows_A, :].copy()
    Csamp_A = C_AB[sample_rows_A, :].copy()
    b_A_samp = b_A[sample_rows_A].copy()
    sample_rows_B = np.linspace(0, M_g - 1, min(18, M_g), dtype=np.int64)
    Gsamp_B = G_B[sample_rows_B, :].copy()
    csamp_B_orig = C_AB[:, sample_rows_B].copy()
    b_B_samp = b_B[sample_rows_B].copy()
    bnorm = float(np.linalg.norm(np.concatenate([b_A_samp, b_B_samp]))) + 1e-12

    rhs_B = np.zeros(M_g, dtype=np.float64)
    schur_block = int(hp.get("schur_block", 1000))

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
            if pass_idx > 0 and (time.time() - t_start) > (soft_budget - 150.0) and best_w_A is not None:
                break
            scale_f = reg_w / reg0
            reg_diag_A = np.empty(M_A, dtype=np.float64)
            reg_diag_A[:M_k] = reg_w
            reg_diag_A[M_k:] = reg_b0 * scale_f
            reg_B_vec = reg_B_base * scale_f
            if pass_idx > 0:
                restore_rect_from_file_into(G_A, str(gfile), M_A, M_A)
                restore_rect_from_file_into(C_AB, str(cfile), M_A, M_g)
                restore_rect_from_file_into(G_B, str(bfile), M_g, M_g)
            G_A.flat[::M_A + 1] += reg_diag_A
            lu_A, piv_A, info = dgetrf(G_A, overwrite_a=1)
            if info != 0:
                continue
            b0_col = np.array(b_A.reshape(-1, 1), dtype=np.float64, order="F", copy=True)
            w_A0_arr, i0 = dgetrs(lu_A, piv_A, b0_col, overwrite_b=1)
            if i0 != 0:
                continue
            w_A0 = np.asarray(w_A0_arr[:, 0], dtype=np.float64).copy()
            block_ok = True
            for j0 in range(0, M_g, schur_block):
                j1 = min(M_g, j0 + schur_block)
                XJ = np.array(C_AB[:, j0:j1], dtype=np.float64, order="F", copy=True)
                XJ_s, ij = dgetrs(lu_A, piv_A, XJ, overwrite_b=1)
                if ij != 0:
                    block_ok = False
                    break
                XJ = XJ_s
                T = C_AB[:, j0:].T @ XJ
                G_B[j0:, j0:j1] -= T
                if j1 < M_g:
                    G_B[j0:j1, j1:] -= T[j1 - j0:].T
                rhs_B[j0:j1] = b_B[j0:j1] - C_AB[:, j0:j1].T @ w_A0
                C_AB[:, j0:j1] = XJ
                del XJ, T
            if not block_ok:
                continue
            G_B.flat[::M_g + 1] += reg_B_vec
            lu_B, piv_B, infoB = dgetrf(G_B, overwrite_a=1)
            if infoB != 0:
                continue
            rb_col = np.array(rhs_B.reshape(-1, 1), dtype=np.float64, order="F", copy=True)
            w_B_arr, ib = dgetrs(lu_B, piv_B, rb_col, overwrite_b=1)
            if ib != 0:
                continue
            w_B_cand = np.asarray(w_B_arr[:, 0], dtype=np.float64).copy()
            # C_AB now holds X = G_A^{-1} C_AB_orig
            w_A_cand = np.asarray(w_A0 - C_AB @ w_B_cand, dtype=np.float64).copy()
            del lu_A, piv_A
            if not np.all(np.isfinite(w_A_cand)) or not np.all(np.isfinite(w_B_cand)):
                continue
            res_A = Gsamp_A @ w_A_cand + Csamp_A @ w_B_cand + reg_diag_A[sample_rows_A] * w_A_cand[sample_rows_A] - b_A_samp
            res_B = (csamp_B_orig.T @ w_A_cand) + (Gsamp_B @ w_B_cand) + reg_B_vec[sample_rows_B] * w_B_cand[sample_rows_B] - b_B_samp
            rel_res = float(np.sqrt(np.dot(res_A, res_A) + np.dot(res_B, res_B))) / bnorm
            if rel_res < best_rel_res:
                best_rel_res = rel_res
                best_w_A = w_A_cand
                best_w_B = w_B_cand
                reg_used = reg_w
                reg_b_used = reg_b0 * scale_f
                reg_g_used = rg_rel * scale_f
            if (rel_res < 1e-5 and np.max(np.abs(w_A_cand)) < 1e4 and np.max(np.abs(w_B_cand)) < 1e4):
                best_w_A = w_A_cand
                best_w_B = w_B_cand
                reg_used = reg_w
                reg_b_used = reg_b0 * scale_f
                reg_g_used = rg_rel * scale_f
                break
    finally:
        G_A = None
        G_B = None
        C_AB = None
        Gsamp_A = None
        Csamp_A = None
        for fp in (gfile, cfile, bfile):
            if fp.exists():
                fp.unlink()
        gc.collect()

    if best_w_A is None:
        raise RuntimeError("Blocked Schur LU ridge solve failed to produce finite weights")

    w_full = np.concatenate([best_w_A, best_w_B]).astype(np.float64)
    save_dict = dict(
        w=np.asarray(w_full, dtype=np.float64),
        atom_coef=np.asarray(atom_coef, dtype=np.float64),
        res_mean=np.array(res_mean, dtype=np.float64),
        res_clip_lo=np.array(res_clip_lo, dtype=np.float64),
        res_clip_hi=np.array(res_clip_hi, dtype=np.float64),
        sig_e=np.asarray(sig_e, dtype=np.float64),
        M_per=np.asarray(M_per, dtype=np.int64),
        reg_used=np.array(reg_used, dtype=np.float64),
        reg_b_used=np.array(reg_b_used, dtype=np.float64),
        reg_g_used=np.array(reg_g_used, dtype=np.float64),
        gp_centers=gp_centers,
        gp_sigma=np.array(gp_sigma, dtype=np.float64),
        gp_rc=np.array(gp_rc, dtype=np.float64),
        gp_rms=np.asarray(gp_rms, dtype=np.float64),
        Cglob_V3=np.asarray(Cglob_V3, dtype=np.float64),
        sig_gV3=np.array(sig_gV3, dtype=np.float64),
        ga_centers=ga_centers,
        ga_sig=np.array(ga_sig, dtype=np.float64),
        ga_rc=np.array(ga_rc, dtype=np.float64),
        ga_rms=np.asarray(ga_rms, dtype=np.float64),
        Cglob_C=np.asarray(Cglob_C, dtype=np.float64),
        sig_gC=np.array(sig_gC, dtype=np.float64),
        gt_rms=np.asarray(gt_rms, dtype=np.float64),
        gtopo_rms=np.asarray(gtopo_rms, dtype=np.float64),
        Cglob_E=np.asarray(Cglob_E, dtype=np.float64),
        sig_gE=np.array(sig_gE, dtype=np.float64),
        Cglob_F1=np.asarray(Cglob_F1, dtype=np.float64),
        sig_gF1=np.array(sig_gF1, dtype=np.float64),
        Cglob_V4=np.asarray(Cglob_V4, dtype=np.float64),
        sig_gV4=np.array(sig_gV4, dtype=np.float64),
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
        "best_rel_res": best_rel_res, "mult": float(hp["mult"]), "sig_e": [float(x) for x in sig_e],
        "gp_reg_rel": rbr, "res_clip_lo": res_clip_lo, "res_clip_hi": res_clip_hi,
        "sig_gV3": sig_gV3, "sig_gC": sig_gC, "sig_gE": sig_gE, "sig_gF1": sig_gF1, "sig_gV4": sig_gV4,
        "wall_s": round(time.time() - t_start, 2),
        "t_pca": round(t_pca, 2), "t_proj": round(t_proj, 2), "t_lm": round(t_lm, 2),
        "t_fill": round(t_fill, 2), "t_mm": round(t_mm, 2),
        "t_gram_stage": round(t_gram_total, 2),
        "t_lu_and_save": round(time.time() - t_c0, 2),
    }))


if __name__ == "__main__":
    main()
