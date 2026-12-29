#!/usr/bin/env python3
"""B0 baseline: BoB + Nystrom Laplacian KRR training, selection (train CV only), and freeze.

All model selection uses ONLY internal folds of the 97,703 train_idx pack.
Never decrypts or accesses sealed val/test data.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_api.pack import TrainPack  # noqa: E402
from src.baselines.bob_krr import (  # noqa: E402
    BoBTransformer, NystromLaplacianKRR, compute_atomrefs, predict_atomref, bob_from_frozen
)
from src.metrics.regression import mae_ev, rmse_ev  # noqa: E402


def load_train_bob(pack_path, cache_path):
    tp = TrainPack(pack_path)
    # Use cached features + matching bag-length metadata if present
    meta_path = cache_path.with_suffix(".meta.json")
    if cache_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        X = np.load(cache_path, mmap_mode="r")
        bob = bob_from_frozen(meta["elements"], meta["max_diag"], meta["max_pair"])
        return tp, X, bob

    zs, ps, _ = tp.get_many(np.arange(len(tp)))
    bob = BoBTransformer()
    X, over = bob.fit_transform(zs, ps)
    assert X.ndim == 2 and X.shape[0] == len(zs)
    np.save(cache_path, X)
    meta_path.write_text(json.dumps({
        "elements": bob.elements,
        "max_diag": bob.max_diag.tolist(),
        "max_pair": bob.max_pair.tolist(),
        "feature_dim": int(bob.feature_dim_),
        "fit_on": "all 97703 train_idx molecules (label-free bag-length statistics)",
    }, indent=2))
    return tp, X, bob


def fit_predict_fold(X, y, tr_idx, va_idx, z_list_all, params):
    Xtr = np.ascontiguousarray(X[tr_idx])
    Xva = np.ascontiguousarray(X[va_idx])
    z_tr = [z_list_all[i] for i in tr_idx]
    z_va = [z_list_all[i] for i in va_idx]

    atomref = compute_atomrefs(z_tr, y[tr_idx])
    ref_tr = predict_atomref(z_tr, atomref)
    y_res = y[tr_idx] - ref_tr
    y_offset = float(np.mean(y_res))
    y_res = y_res - y_offset

    t0 = time.perf_counter()
    model = NystromLaplacianKRR(
        sigma=params["sigma"], reg_lambda=params["reg_lambda"],
        n_landmarks=params["n_landmarks"], seed=params["landmark_seed"],
    ).fit(Xtr, y_res)
    t_fit = time.perf_counter() - t0
    t1 = time.perf_counter()
    pred = model.predict(Xva) + predict_atomref(z_va, atomref) + y_offset
    t_pred = time.perf_counter() - t1
    return pred, t_fit, t_pred, model, atomref, y_offset


def save_model(artifact_dir: Path, model, atomref, y_offset, bob):
    artifact_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        artifact_dir / "model.npz",
        landmarks=model.landmarks_,
        beta=model.beta_,
        sigma=np.array(model.sigma, dtype=np.float64),
        reg_lambda=np.array(model.reg_lambda, dtype=np.float64),
        seed=np.array(model.seed, dtype=np.int64),
        y_offset=np.array(y_offset, dtype=np.float64),
        atomref_elements=np.array(sorted(atomref.keys()), dtype=np.int16),
        atomref_values=np.array([atomref[k] for k in sorted(atomref.keys())], dtype=np.float64),
        bob_elements=np.array(bob.elements, dtype=np.int16),
        bob_max_diag=bob.max_diag.astype(np.int64),
        bob_max_pair=bob.max_pair.astype(np.int64),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", default=str(ROOT / "search/shared_data/train_molecules.npz"))
    ap.add_argument("--cache", default=str(ROOT / ".cache/bob/X_train_all.npy"))
    ap.add_argument("--work-dir", default=str(ROOT / "artifacts/baselines/b0"))
    ap.add_argument("--landmark-seed", type=int, default=20261228)
    args = ap.parse_args()

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    tp, X, bob = load_train_bob(Path(args.pack), Path(args.cache))
    y = tp.y_u0_ev
    fold = tp.cv_fold
    print(f"Loaded BoB features: X={X.shape}, train labels={len(y)}", flush=True)

    # Measure median L1 from 500 train molecules (deterministic subsample of train)
    from scipy.spatial.distance import pdist
    med_l1 = float(np.median(pdist(np.asarray(X[:500]), metric="cityblock")))
    print(f"Reference L1 scale (first 500 train molecules median pairwise L1): {med_l1:.2f}", flush=True)

    tr0 = np.nonzero(fold != 0)[0]
    va0 = np.nonzero(fold == 0)[0]
    z_all, _, _ = tp.get_many(np.arange(len(tp)))

    grid_results_path = work_dir / "fold0_grid_results.json"
    raw_loaded = json.loads(grid_results_path.read_text()) if grid_results_path.exists() else {}
    results = raw_loaded.get("results", []) if isinstance(raw_loaded, dict) else []

    # Expanded regularization and width grid (previous small range over-regularized DFT labels)
    sigmas = [0.5 * med_l1, 1.0 * med_l1, 2.0 * med_l1, 4.0 * med_l1, 8.0 * med_l1, 16.0 * med_l1]
    lambdas = [1e-14, 1e-13, 1e-12, 1e-11, 1e-10, 1e-9]
    tested = {(round(r["sigma"], 6), r["reg_lambda"], r["n_landmarks"]) for r in results}


    # Cache kernel decomposition C^T C per sigma to evaluate multiple lambdas quickly
    from src.baselines.bob_krr import laplacian_kernel
    import scipy.linalg

    z_tr0 = [z_all[i] for i in tr0]
    z_va0 = [z_all[i] for i in va0]
    atomref0 = compute_atomrefs(z_tr0, y[tr0])
    ref_tr0 = predict_atomref(z_tr0, atomref0)
    ref_va0 = predict_atomref(z_va0, atomref0)
    y_off0 = float(np.mean(y[tr0] - ref_tr0))
    y_res0 = y[tr0] - ref_tr0 - y_off0

    def run_combo_fast(sigma, reg_lambda, n_landmarks):
        t0 = time.perf_counter()
        rng = np.random.default_rng(args.landmark_seed)
        land_idx = np.sort(rng.choice(len(tr0), size=min(n_landmarks, len(tr0)), replace=False))
        L = np.ascontiguousarray(np.asarray(X[tr0[land_idx]]))
        C = laplacian_kernel(np.ascontiguousarray(np.asarray(X[tr0])), L, sigma)
        W = laplacian_kernel(L, L, sigma)
        G = C.T @ C
        G += (reg_lambda * len(tr0)) * W
        G[np.diag_indices_from(G)] += 1e-8
        b = C.T @ y_res0
        beta = scipy.linalg.solve(G, b, assume_a="pos", overwrite_a=True)
        t_fit = time.perf_counter() - t0
        t1 = time.perf_counter()
        pred = np.empty(len(va0))
        for s in range(0, len(va0), 4096):
            pred[s:s + 4096] = laplacian_kernel(np.ascontiguousarray(np.asarray(X[va0[s:s + 4096]])), L, sigma) @ beta
        pred += ref_va0 + y_off0
        t_pred = time.perf_counter() - t1
        return mae_ev(y[va0], pred), rmse_ev(y[va0], pred), t_fit, t_pred

    print("=== B0 Fold-0 hyperparameter selection (internal train CV fold 0 only) ===", flush=True)
    for n_land in (10000, 24000):
        # Fine-tune at 24k landmarks around the best region of the 10k scan
        best_so_far = min(results, key=lambda r: r["fold0_val_mae_ev"]) if results else None
        if n_land == 10000:
            s_list = sigmas
            l_list = lambdas
        else:
            best_ratio = best_so_far["sigma_ratio_to_median_l1"] if best_so_far else 2.0
            best_reg = best_so_far["reg_lambda"] if best_so_far else 1e-12
            s_list = sorted({round(r * med_l1, 6) for r in (max(0.25, best_ratio / 1.5), best_ratio, best_ratio * 1.5)})
            l_list = sorted({best_reg / 10.0, best_reg / 3.0, best_reg, best_reg * 3.0})
        # group by (n_land, sigma) to reuse C^T C across lambdas
        for s in s_list:
            todo_l = [l for l in l_list if (round(s, 6), l, n_land) not in tested]
            if not todo_l:
                continue
            t_sigma0 = time.perf_counter()
            rng = np.random.default_rng(args.landmark_seed)
            land_idx = np.sort(rng.choice(len(tr0), size=min(n_land, len(tr0)), replace=False))
            L = np.ascontiguousarray(np.asarray(X[tr0[land_idx]]))
            C = laplacian_kernel(np.ascontiguousarray(np.asarray(X[tr0])), L, s)
            W = laplacian_kernel(L, L, s)
            CtC = C.T @ C
            Cty = C.T @ y_res0
            del C
            t_pre = time.perf_counter() - t_sigma0
            for l in todo_l:
                G = CtC.copy()
                G += (l * len(tr0)) * W
                G[np.diag_indices_from(G)] += 1e-8
                t_fit0 = time.perf_counter()
                beta = scipy.linalg.solve(G, Cty, assume_a="pos", overwrite_a=True)
                t_fit = time.perf_counter() - t_fit0 + t_pre
                t1 = time.perf_counter()
                pred = np.empty(len(va0))
                for st in range(0, len(va0), 4096):
                    pred[st:st + 4096] = laplacian_kernel(
                        np.ascontiguousarray(np.asarray(X[va0[st:st + 4096]])), L, s
                    ) @ beta
                pred += ref_va0 + y_off0
                t_pred = time.perf_counter() - t1
                m_mae = mae_ev(y[va0], pred)
                m_rmse = rmse_ev(y[va0], pred)
                rec = {
                    "sigma": float(s), "sigma_ratio_to_median_l1": float(s / med_l1),
                    "reg_lambda": float(l), "n_landmarks": int(n_land),
                    "fold0_val_mae_ev": float(m_mae), "fold0_val_rmse_ev": float(m_rmse),
                    "fit_solve_s": float(t_fit), "pred_s": float(t_pred),
                }
                results.append(rec)
                tested.add((round(s, 6), l, n_land))
                print(f"  M={n_land} sigma/med={s/med_l1:.3f} reg={l:.0e}: fold0 MAE={m_mae*1000:.3f} meV, RMSE={m_rmse*1000:.3f} meV (pred {t_pred:.1f}s)", flush=True)
            grid_results_path.write_text(json.dumps({"median_l1": med_l1, "results": results}, indent=2))
            del CtC, G, W, beta
        # print summary after each M stage
    all_recs = results if isinstance(results, list) else results.get("results", [])
    best = min(all_recs, key=lambda r: r["fold0_val_mae_ev"])
    print(f"BEST fold-0 config: {best}", flush=True)
    (work_dir / "selected_b0_hyperparams.json").write_text(json.dumps(best, indent=2))

    # Stage B: 5-fold CV with frozen selected config + refit on all train
    params = {
        "sigma": best["sigma"], "reg_lambda": best["reg_lambda"],
        "n_landmarks": best["n_landmarks"], "landmark_seed": args.landmark_seed,
    }
    oof = np.empty(len(y), dtype=np.float64)
    fold_maes = []
    total_t0 = time.perf_counter()
    for k in range(5):
        tr_k = np.nonzero(fold != k)[0]
        va_k = np.nonzero(fold == k)[0]
        pred_k, t_fit, t_pred, _, _, _ = fit_predict_fold(X, y, tr_k, va_k, z_all, params)
        oof[va_k] = pred_k
        fm = mae_ev(y[va_k], pred_k)
        fold_maes.append(fm)
        print(f"  B0 CV fold {k}: MAE={fm*1000:.3f} meV (fit {t_fit:.1f}s, pred {t_pred:.1f}s)", flush=True)
    cv_mae = mae_ev(y, oof)
    cv_rmse = rmse_ev(y, oof)
    np.save(work_dir / "b0_oof_train_pred_ev.npy", oof)
    print(f"B0 5-fold OOF CV MAE = {cv_mae*1000:.3f} meV ({cv_mae:.6f} eV), RMSE = {cv_rmse*1000:.3f} meV, fold MAEs (meV) = {[round(x*1000,3) for x in fold_maes]}", flush=True)

    # Final refit on all 97,703 train labels
    all_idx = np.arange(len(y))
    _, t_pred_small, t_fit_full, model_full, atomref_full, y_off_full = fit_predict_fold(
        X, y, all_idx, all_idx[:16], z_all, params
    )
    full_art = work_dir / "model_artifact"
    save_model(full_art, model_full, atomref_full, y_off_full, bob)

    summary = {
        "selected_params": params,
        "fold0_selection_table_file": str(grid_results_path.relative_to(ROOT)),
        "cv_5fold_mae_ev": float(cv_mae),
        "cv_5fold_rmse_ev": float(cv_rmse),
        "cv_5fold_fold_mae_ev": fold_maes,
        "final_refit_train_labels": int(len(y)),
        "final_refit_wall_time_s": float(t_fit_full),
        "feature_dim": int(bob.feature_dim_),
        "n_landmarks": int(model_full.landmarks_.shape[0]),
        "artifact_size_bytes": int(sum(p.stat().st_size for p in full_art.rglob("*") if p.is_file())),
        "model_artifact_dir": str(full_art.relative_to(ROOT)),
    }
    (work_dir / "b0_cv_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("B0 summary saved to", work_dir / "b0_cv_summary.json", flush=True)


if __name__ == "__main__":
    main()
