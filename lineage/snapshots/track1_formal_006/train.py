"""Train sparse additive atomic Gaussian KRR on PCA-compressed local descriptors (float64, streaming Gram)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.linalg.blas import dgemm
from scipy.linalg.lapack import dpotrf, dpotrs

from model_core import (
    DEFAULT_PARAMS,
    default_basis,
    element_counts,
    fit_pca_models,
    project_data,
    select_landmarks_from_proj,
    med_sig,
    PhiBuilder,
)


def load_flat(path):
    d = np.load(path, allow_pickle=False)
    return (
        np.asarray(d["z_flat"], dtype=np.int16),
        np.asarray(d["pos_flat"], dtype=np.float64),
        np.asarray(d["offsets"], dtype=np.int64),
        np.asarray(d["y_u0_ev"], dtype=np.float64),
    )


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

    scale_m = min(1.0, (float(n_train) / 20000.0) ** 2)
    m_targets = [int(round(int(hp[k]) * scale_m)) for k in ("m_h", "m_c", "m_n", "m_o", "m_f")]
    t_l0 = time.time()
    lm_list = select_landmarks_from_proj(
        proj_data, m_targets, float(hp["fps_frac"]), int(hp["pool_size"]), int(args.seed), kr_list=kr_list,
    )
    t_lm = time.time() - t_l0
    sig_e = med_sig(lm_list, mult=float(hp["mult"]))
    M_per = [c.shape[0] for c in lm_list]
    M_tot = int(sum(M_per))

    chunk_mols = int(hp.get("chunk_mols", 1024))
    pb = PhiBuilder(proj_data, lm_list, n_train, mol_offset=0, chunk_mols=chunk_mols)
    pb.set_lm(lm_list, sig_e)
    del proj_data

    reg0 = float(hp["reg"])
    reg_ladder = [reg0, reg0 * 2.0, reg0 * 5.0, reg0 * 20.0, reg0 * 100.0, 1e-3, 1e-2]
    w = None
    reg_used = reg0
    t_fill, t_mm = 0.0, 0.0
    t_fill_1, t_mm_1, n_passes = 0.0, 0.0, 0
    t_c0 = time.time()
    for lam in reg_ladder:
        n_passes += 1
        G = np.zeros((M_tot, M_tot), dtype=np.float64, order="F")
        bvec = np.zeros(M_tot, dtype=np.float64)
        pb.inv2s = [-0.5 / (float(s) ** 2) for s in sig_e]
        for ci in range(pb.n_chunks):
            s0, s1 = pb.chunk_info[ci][0], pb.chunk_info[ci][1]
            tf0 = time.time()
            Pb = pb.fill_chunk(ci)
            t_fill += time.time() - tf0
            tm0 = time.time()
            dgemm(1.0, Pb, Pb, beta=1.0, c=G, trans_a=1, trans_b=0, overwrite_c=True)
            bvec += Pb.T @ res_c[s0:s1]
            t_mm += time.time() - tm0
        if n_passes == 1:
            t_fill_1, t_mm_1 = t_fill, t_mm
        G.flat[::M_tot + 1] += lam
        C, info = dpotrf(G, lower=1, clean=0, overwrite_a=1)
        if info != 0:
            del G, C
            continue
        b_col = np.asfortranarray(bvec.reshape(-1, 1))
        x, info2 = dpotrs(C, b_col, lower=1, overwrite_b=0)
        if info2 == 0:
            w = np.asarray(x[:, 0], dtype=np.float64)
            reg_used = lam
            del G, C, b_col, x
            break
        del G, C, bvec
    if w is None:
        raise RuntimeError("Cholesky ridge solve failed for all regularization levels")

    out_dir = Path(args.output)
    art = out_dir / "artifact"
    art.mkdir(parents=True, exist_ok=True)
    save_dict = dict(
        w=np.asarray(w, dtype=np.float64),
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
        "n_train": n_train, "M_tot": M_tot, "reg_used": reg_used, "mult": float(hp["mult"]),
        "wall_s": round(time.time() - t_start, 2),
        "t_pca": round(t_pca, 2), "t_proj": round(t_proj, 2), "t_lm": round(t_lm, 2),
        "t_fill": round(t_fill, 2), "t_mm": round(t_mm, 2),
        "t_fill_pass1": round(t_fill_1, 2), "t_mm_pass1": round(t_mm_1, 2), "n_gram_passes": n_passes,
        "t_solve_and_save": round(time.time() - t_c0, 2),
    }))


if __name__ == "__main__":
    main()
