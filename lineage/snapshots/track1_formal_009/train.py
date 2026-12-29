"""Train sparse additive atomic Gaussian KRR on PCA-compressed descriptors with LU ridge solve and stability guard."""
from __future__ import annotations

import os
os.environ["OPENBLAS_THREAD_TIMEOUT"] = "0"

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
from scipy.linalg.blas import dgemm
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
)


def load_flat(path):
    d = np.load(path, allow_pickle=False)
    return (
        np.asarray(d["z_flat"], dtype=np.int16),
        np.asarray(d["pos_flat"], dtype=np.float64),
        np.asarray(d["offsets"], dtype=np.int64),
        np.asarray(d["y_u0_ev"], dtype=np.float64),
    )


def restore_from_file_into(G, path, M):
    """Restore F-order matrix G in place from raw binary file without extra large allocations."""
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
    hp.update(cfg)

    soft_budget = float(hp.get("soft_budget_s", 860.0))
    b = default_basis()
    z, p, off, y = load_flat(args.train_data)
    n_train = len(off) - 1

    E = element_counts(z, off)
    atom_coef, *_ = np.linalg.lstsq(E, y, rcond=None)
    res = y - E @ atom_coef
    res_mean = float(res.mean())
    res_c = np.ascontiguousarray(res - res_mean, dtype=np.float64)
    del E, res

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
    M_tot = int(sum(M_per))

    # Free projected full-dataset arrays before allocating large Gram G
    del proj_data
    gc.collect()

    chunk_mols = int(hp.get("chunk_mols", 1024))
    pb = StreamPhiBuilder(z, p, off, models, b, lm_list, sig_e, chunk_mols=chunk_mols)

    out_dir = Path(args.output)
    art = out_dir / "artifact"
    art.mkdir(parents=True, exist_ok=True)
    gfile = out_dir / "_gram_backup.bin"

    G = np.zeros((M_tot, M_tot), dtype=np.float64, order="F")
    bvec = np.zeros(M_tot, dtype=np.float64)
    t_fill, t_mm = 0.0, 0.0
    for ci in range(pb.n_chunks):
        s0, s1 = pb.chunk_meta[ci][0], pb.chunk_meta[ci][1]
        tf0 = time.time()
        Pb = pb.fill_chunk(ci)
        t_fill += time.time() - tf0
        tm0 = time.time()
        dgemm(1.0, Pb, Pb, beta=1.0, c=G, trans_a=1, trans_b=0, overwrite_c=True)
        bvec += Pb.T @ res_c[s0:s1]
        t_mm += time.time() - tm0
    t_gram_total = time.time() - t_start
    del pb
    gc.collect()

    # Backup unmodified G to disk for cheap in-place restores if LU stability guard triggers
    G.tofile(str(gfile))
    sample_rows = np.linspace(0, M_tot - 1, min(64, M_tot), dtype=np.int64)
    Gsamp = G[sample_rows, :].copy()
    bnorm = float(np.linalg.norm(bvec[sample_rows])) + 1e-12

    reg0 = float(hp["reg"])
    reg_ladder = [reg0, reg0 * 1.5, reg0 * 2.5, reg0 * 5.0, reg0 * 10.0]
    best_w = None
    best_rel_res = float("inf")
    reg_used = reg0
    t_c0 = time.time()

    for pass_idx, reg in enumerate(reg_ladder):
        if pass_idx > 0:
            if (time.time() - t_start) > (soft_budget - 90.0) and best_w is not None:
                break
            restore_from_file_into(G, str(gfile), M_tot)
        G.flat[::M_tot + 1] += reg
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
        res_vec = Gsamp @ w_cand - bvec[sample_rows] + reg * w_cand[sample_rows]
        rel_res = float(np.linalg.norm(res_vec)) / bnorm
        if rel_res < best_rel_res:
            best_rel_res = rel_res
            best_w = w_cand
            reg_used = reg
        if rel_res < 1e-8:
            best_w = w_cand
            reg_used = reg
            break

    # Cleanup backup and G before saving artifact
    del G, lu, Gsamp, bvec
    if gfile.exists():
        gfile.unlink()

    if best_w is None:
        raise RuntimeError("LU ridge solve failed to produce finite weights")

    save_dict = dict(
        w=np.asarray(best_w, dtype=np.float64),
        atom_coef=np.asarray(atom_coef, dtype=np.float64),
        res_mean=np.array(res_mean, dtype=np.float64),
        sig_e=np.asarray(sig_e, dtype=np.float64),
        M_per=np.asarray(M_per, dtype=np.int64),
        reg_used=np.array(reg_used, dtype=np.float64),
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
        "n_train": n_train, "M_tot": M_tot, "reg_used": float(reg_used), "best_rel_res": best_rel_res,
        "mult": float(hp["mult"]),
        "wall_s": round(time.time() - t_start, 2),
        "t_pca": round(t_pca, 2), "t_proj": round(t_proj, 2), "t_lm": round(t_lm, 2),
        "t_fill": round(t_fill, 2), "t_mm": round(t_mm, 2),
        "t_gram_stage": round(t_gram_total, 2),
        "t_lu_and_save": round(time.time() - t_c0, 2),
    }))


if __name__ == "__main__":
    main()
