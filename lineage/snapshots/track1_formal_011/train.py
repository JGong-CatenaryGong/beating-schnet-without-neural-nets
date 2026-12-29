"""Sparse additive atomic Gaussian KRR + global non-local pair-distance linear branch, LU ridge with stability guard."""
from __future__ import annotations

import os
os.environ["OPENBLAS_THREAD_TIMEOUT"] = "0"

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
from scipy.linalg.blas import dsyrk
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
from gp_features import gp_default_params, global_pair_feats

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
    hp.update(cfg)
    gpd = gp_default_params()
    for k in hp_gp_keys:
        if k in hp:
            gpd[k] = hp[k]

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

    # Compute column RMS of global features on training data (streamed) with relative floor
    gp_sumsq = None
    gp_cnt = 0
    for s0 in range(0, n_train, 2000):
        s1 = min(n_train, s0 + 2000)
        zs = z[off[s0]:off[s1]]
        ps = p[off[s0]:off[s1]]
        oo = off[s0:s1 + 1] - off[s0]
        gb = global_pair_feats(zs, ps, oo, gp_centers, gp_sigma, gp_rc)
        ss = np.sum(gb * gb, axis=0)
        gp_sumsq = ss if gp_sumsq is None else gp_sumsq + ss
        gp_cnt += (s1 - s0)
    gp_rms_raw = np.sqrt(gp_sumsq / max(gp_cnt, 1))
    gp_rms = np.maximum(gp_rms_raw, 0.05 * float(np.median(gp_rms_raw[gp_rms_raw > 0]))).astype(np.float64)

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

    chunk_mols = int(hp.get("chunk_mols", 1024))
    pb = StreamPhiBuilder(z, p, off, models, b, lm_list, sig_e, chunk_mols=chunk_mols)
    D_g = gp_centers.shape[0] * 15 + 15
    M_tot = M_k + D_g

    out_dir = Path(args.output)
    art = out_dir / "artifact"
    art.mkdir(parents=True, exist_ok=True)
    gfile = out_dir / "_gram_backup.bin"

    G = np.zeros((M_tot, M_tot), dtype=np.float64, order="F")
    bvec = np.zeros(M_tot, dtype=np.float64)
    P_aug = np.empty((chunk_mols, M_tot), dtype=np.float64)
    t_fill, t_mm = 0.0, 0.0
    for ci in range(pb.n_chunks):
        s0, s1 = pb.chunk_meta[ci][0], pb.chunk_meta[ci][1]
        nc = s1 - s0
        tf0 = time.time()
        Pb = pb.fill_chunk(ci)
        P_aug[:nc, :M_k] = Pb
        zs = z[off[s0]:off[s1]]
        ps = p[off[s0]:off[s1]]
        oo = off[s0:s1 + 1] - off[s0]
        Gb = global_pair_feats(zs, ps, oo, gp_centers, gp_sigma, gp_rc) / gp_rms
        P_aug[:nc, M_k:] = Gb
        t_fill += time.time() - tf0
        tm0 = time.time()
        dsyrk(1.0, P_aug[:nc], beta=1.0, c=G, trans=1, lower=0, overwrite_c=1)
        bvec += P_aug[:nc].T @ res_c[s0:s1]
        t_mm += time.time() - tm0
    mirror_upper_to_lower(G)
    t_gram_total = time.time() - t_start
    del pb, P_aug
    gc.collect()

    G.tofile(str(gfile))
    gbb_mean = float(np.mean(np.diag(G)[M_k:]))
    rbr = float(hp.get("gp_reg_rel", 2.0e-8))
    reg_b0 = rbr * gbb_mean

    sample_rows = np.concatenate([
        np.linspace(0, M_k - 1, 56, dtype=np.int64),
        np.linspace(M_k, M_tot - 1, 8, dtype=np.int64),
    ])
    Gsamp = G[sample_rows, :].copy()
    bnorm = float(np.linalg.norm(bvec[sample_rows])) + 1e-12

    reg0 = float(hp["reg"])
    reg_ladder = [reg0, reg0 * 1.5, reg0 * 2.5, reg0 * 5.0, reg0 * 10.0]
    best_w = None
    best_rel_res = float("inf")
    reg_used = reg0
    reg_b_used = reg_b0
    t_c0 = time.time()

    try:
        for pass_idx, reg_w in enumerate(reg_ladder):
            scale_f = reg_w / reg0
            reg_diag = np.empty(M_tot, dtype=np.float64)
            reg_diag[:M_k] = reg_w
            reg_diag[M_k:] = reg_b0 * scale_f
            if pass_idx > 0:
                if (time.time() - t_start) > (soft_budget - 90.0) and best_w is not None:
                    break
                restore_from_file_into(G, str(gfile), M_tot)
            G.flat[::M_tot + 1] += reg_diag
            lu, piv, info = dgetrf(G, overwrite_a=1)
            if info != 0:
                continue
            b_col = np.asfortranarray(bvec.reshape(-1, 1))
            x, info2 = dgetrs(lu, piv, b_col, overwrite_b=0)
            if info2 != 0:
                continue
            w_cand = np.asarray(x[:, 0], dtype=np.float64).copy()
            if not np.all(np.isfinite(w_cand)):
                continue
            res_vec = Gsamp @ w_cand - bvec[sample_rows] + reg_diag[sample_rows] * w_cand[sample_rows]
            rel_res = float(np.linalg.norm(res_vec)) / bnorm
            if rel_res < best_rel_res:
                best_rel_res = rel_res
                best_w = w_cand
                reg_used = reg_w
                reg_b_used = reg_b0 * scale_f
            if rel_res < 1e-8:
                best_w = w_cand
                reg_used = reg_w
                reg_b_used = reg_b0 * scale_f
                break
    finally:
        del G, Gsamp, bvec
        if gfile.exists():
            gfile.unlink()
        gc.collect()

    if best_w is None:
        raise RuntimeError("LU ridge solve failed to produce finite weights")

    save_dict = dict(
        w=np.asarray(best_w, dtype=np.float64),
        atom_coef=np.asarray(atom_coef, dtype=np.float64),
        res_mean=np.array(res_mean, dtype=np.float64),
        sig_e=np.asarray(sig_e, dtype=np.float64),
        M_per=np.asarray(M_per, dtype=np.int64),
        reg_used=np.array(reg_used, dtype=np.float64),
        reg_b_used=np.array(reg_b_used, dtype=np.float64),
        gp_centers=gp_centers,
        gp_sigma=np.array(gp_sigma, dtype=np.float64),
        gp_rc=np.array(gp_rc, dtype=np.float64),
        gp_rms=np.asarray(gp_rms, dtype=np.float64),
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
        "n_train": n_train, "M_k": M_k, "D_g": D_g, "M_tot": M_tot,
        "reg_used": float(reg_used), "reg_b_used": float(reg_b_used), "best_rel_res": best_rel_res,
        "mult": float(hp["mult"]),
        "wall_s": round(time.time() - t_start, 2),
        "t_pca": round(t_pca, 2), "t_proj": round(t_proj, 2), "t_lm": round(t_lm, 2),
        "t_fill": round(t_fill, 2), "t_mm": round(t_mm, 2),
        "t_gram_stage": round(t_gram_total, 2),
        "t_lu_and_save": round(time.time() - t_c0, 2),
    }))


if __name__ == "__main__":
    main()
