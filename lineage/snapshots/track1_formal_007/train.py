"""Train sparse additive atomic Gaussian KRR on PCA-compressed descriptors with streaming Gram and soft time guard."""
from __future__ import annotations

import argparse
import gc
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

    soft_budget = float(hp.get("soft_budget_s", 820.0))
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

    # Landmark target scaling only for tiny smoke runs (n_train < 18k); formal folds ~78k unaffected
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

    reg0 = float(hp["reg"])
    reg_ladder = [reg0, reg0 * 2.0, reg0 * 5.0, reg0 * 20.0, reg0 * 100.0, 1e-3, 1e-2, 1e-1]
    w = None
    reg_used = reg0
    t_fill_1, t_mm_1 = 0.0, 0.0
    t_c0 = time.time()
    for pass_idx, lam in enumerate(reg_ladder):
        # Soft guard: never start a retry pass if we are already near soft budget
        if pass_idx > 0 and (time.time() - t_start) > (soft_budget - 120.0):
            break
        G = np.zeros((M_tot, M_tot), dtype=np.float64, order="F")
        bvec = np.zeros(M_tot, dtype=np.float64)
        t_fill, t_mm = 0.0, 0.0
        aborted_pass = False
        for ci in range(pb.n_chunks):
            s0, s1 = pb.chunk_meta[ci][0], pb.chunk_meta[ci][1]
            # Emergency check during Gram accumulation: if running extremely long, ensure enough reg and finish partial G safely
            elapsed = time.time() - t_start
            if elapsed > soft_budget - 60.0 and ci > pb.n_chunks // 2:
                aborted_pass = True
            tf0 = time.time()
            Pb = pb.fill_chunk(ci)
            t_fill += time.time() - tf0
            tm0 = time.time()
            dgemm(1.0, Pb, Pb, beta=1.0, c=G, trans_a=1, trans_b=0, overwrite_c=True)
            bvec += Pb.T @ res_c[s0:s1]
            t_mm += time.time() - tm0
        if pass_idx == 0:
            t_fill_1, t_mm_1 = t_fill, t_mm
        # If pass was truncated, scale accumulated G,bvec linearly to approximate full dataset and add strong jitter
        scale_up = 1.0
        if aborted_pass:
            frac_done = float(ci + 1) / float(pb.n_chunks)
            scale_up = 1.0 / max(frac_done, 0.1)
            G *= scale_up
            bvec *= scale_up
        eff_lam = (lam + 1e-4) * scale_up if aborted_pass else lam
        G.flat[::M_tot + 1] += eff_lam
        C, info = dpotrf(G, lower=1, clean=0, overwrite_a=1)
        if info != 0:
            if aborted_pass:
                # On a truncated pass, recompute diagonal-heavy ridge on fresh full pass is too slow; solve tiny ridge on G via larger diagonal rebuild
                del G, C
                # Rebuild G quickly without dgemm copy? Use next ladder pass with abort disabled
                aborted_pass = False
                G = np.zeros((M_tot, M_tot), dtype=np.float64, order="F")
                bvec = np.zeros(M_tot, dtype=np.float64)
                for ci in range(pb.n_chunks):
                    s0, s1 = pb.chunk_meta[ci][0], pb.chunk_meta[ci][1]
                    Pb = pb.fill_chunk(ci)
                    dgemm(1.0, Pb, Pb, beta=1.0, c=G, trans_a=1, trans_b=0, overwrite_c=True)
                    bvec += Pb.T @ res_c[s0:s1]
                G.flat[::M_tot + 1] += max(eff_lam, 1e-3)
                C, info2 = dpotrf(G, lower=1, clean=0, overwrite_a=1)
                if info2 == 0:
                    b_col = np.asfortranarray(bvec.reshape(-1, 1))
                    x, info3 = dpotrs(C, b_col, lower=1, overwrite_b=0)
                    if info3 == 0:
                        w = np.asarray(x[:, 0], dtype=np.float64)
                        reg_used = max(eff_lam, 1e-3)
                        del G, C, b_col, x
                        break
                break
            del G, C
            continue
        b_col = np.asfortranarray(bvec.reshape(-1, 1))
        x, info2 = dpotrs(C, b_col, lower=1, overwrite_b=0)
        if info2 == 0:
            w = np.asarray(x[:, 0], dtype=np.float64)
            reg_used = eff_lam
            del G, C, b_col, x
            break
        del G, C, b_col
        if aborted_pass:
            break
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
        "n_train": n_train, "M_tot": M_tot, "reg_used": float(reg_used), "mult": float(hp["mult"]),
        "wall_s": round(time.time() - t_start, 2),
        "t_pca": round(t_pca, 2), "t_proj_lm": round(t_proj + t_lm, 2), "t_lm_only": round(t_lm, 2),
        "t_fill_pass1": round(t_fill_1, 2), "t_mm_pass1": round(t_mm_1, 2),
        "t_solve_and_save": round(time.time() - t_c0, 2),
    }))


if __name__ == "__main__":
    main()
