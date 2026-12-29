#!/usr/bin/env python3
"""B1 baseline: FCHL (via qml 0.4.0.27 Fortran extension) + Nystrom Gaussian KRR.

Runs inside .venvs/b1-qml (Python 3.11, numpy 1.24, NO torch).
Model selection uses ONLY internal train CV fold 0 (fit on folds 1-4, validate on fold 0).
FCHL kernel parameters fixed before selection: qml defaults (two_body_width=0.2,
three_body_width=pi, two_body_power=4, three_body_power=2, cut_distance=5.0 A) with
alchemy="off" (fixed choice to make Nyström FCHL kernels tractable on CPU; recorded here).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import scipy.linalg

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "external" / "qml-0.4.0.27"))

import qml.fchl as fchl  # noqa: E402

KERNEL_KW = dict(
    two_body_scaling=float(np.sqrt(8.0)),
    three_body_scaling=1.6,
    two_body_width=0.2,
    three_body_width=float(np.pi),
    two_body_power=4.0,
    three_body_power=2.0,
    cut_start=1.0,
    cut_distance=5.0,
    fourier_order=1,
    alchemy="off",
)


def compute_atomrefs(zs, y):
    elems = sorted({int(v) for arr in zs for v in np.asarray(arr).tolist()})
    counts = np.zeros((len(y), len(elems)), dtype=np.float64)
    for i, z in enumerate(zs):
        for v in z.tolist():
            counts[i, elems.index(int(v))] += 1
    coef, *_ = np.linalg.lstsq(counts, y, rcond=None)
    return dict(zip(elems, coef.tolist()))


def atomref_pred(zs, atomref):
    return np.array([sum(atomref[int(v)] for v in z) for z in zs])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", default=str(ROOT / "search/shared_data" / "train_molecules.npz"))
    ap.add_argument("--rep-cache", default=str(ROOT / "artifacts/baselines/b1_cache/R_train.npy"))
    ap.add_argument("--work-dir", default=str(ROOT / "artifacts/baselines/b1"))
    ap.add_argument("--n-landmarks", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261228)
    args = ap.parse_args()

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    from src.data_api.pack import TrainPack
    tp = TrainPack(args.pack)
    fold = tp.cv_fold
    y = tp.y_u0_ev
    R = np.load(args.rep_cache, mmap_mode="r")
    assert R.shape == (len(y), 29, 5, 29)

    tr0 = np.nonzero(fold != 0)[0]
    va0 = np.nonzero(fold == 0)[0]
    m = min(args.n_landmarks, len(tr0))
    rng = np.random.default_rng(args.seed)
    land_local = np.sort(rng.choice(len(tr0), size=m, replace=False))
    land_rows = tr0[land_local]
    L_fchl = np.ascontiguousarray(np.asarray(R[land_rows]))

    sigmas = [0.5, 1.0, 2.0, 4.0, 8.0]
    reg_grid = [1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2]

    zs_all, _, _ = tp.get_many(np.arange(len(y)))
    z_tr0 = [zs_all[i] for i in tr0]
    z_va0 = [zs_all[i] for i in va0]
    atomref0 = compute_atomrefs(z_tr0, y[tr0])
    y_off0 = float(np.mean(y[tr0] - atomref_pred(z_tr0, atomref0)))
    y_res0 = y[tr0] - atomref_pred(z_tr0, atomref0) - y_off0

    cache_dir = work_dir / "kernel_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    c_p, w_p, cv_p = cache_dir / "C_all.npy", cache_dir / "W.npy", cache_dir / "Cva_all.npy"
    if c_p.exists() and w_p.exists() and cv_p.exists():
        C_all = np.load(c_p, mmap_mode="r")
        W = np.load(w_p, mmap_mode="r")
        Cva_all = np.load(cv_p, mmap_mode="r")
        print("Loaded cached multi-sigma kernels from disk.", flush=True)
    else:
        print(f"B1: computing multi-sigma Nyström cross kernels C (fold0 train={len(tr0)} x M={m}, {len(sigmas)} sigmas) ...", flush=True)
        t0 = time.perf_counter()
        C_all = np.asarray(fchl.get_global_kernels(np.asarray(R[tr0]), L_fchl, sigmas, **KERNEL_KW), dtype=np.float64)
        print(f"  C_all computed in {time.perf_counter() - t0:.1f}s, shape={C_all.shape}", flush=True)
        np.save(c_p, C_all)
        W = np.asarray(fchl.get_global_kernels(L_fchl, L_fchl, sigmas, **KERNEL_KW), dtype=np.float64)
        np.save(w_p, W)
        t1 = time.perf_counter()
        Cva_all = np.asarray(fchl.get_global_kernels(np.asarray(R[va0]), L_fchl, sigmas, **KERNEL_KW), dtype=np.float64)
        np.save(cv_p, Cva_all)
        print(f"  Cva_all computed in {time.perf_counter() - t1:.1f}s", flush=True)

    ref_tr0 = atomref_pred(z_tr0, atomref0)
    ref_va0 = atomref_pred(z_va0, atomref0)

    # Load existing per-sigma results if resuming after partial completion
    sel_path = work_dir / "fold0_selection.json"
    results = []
    done_sigmas = set()
    if sel_path.exists():
        results = json.loads(sel_path.read_text()).get("results", [])
        done_sigmas = {r["sigma"] for r in results if sum(1 for rr in results if rr["sigma"] == r["sigma"]) == len(reg_grid)}

    for si, s in enumerate(sigmas):
        if s in done_sigmas:
            print(f"  skipping already-completed sigma={s} (loaded from json)", flush=True)
            continue
        Cs = np.ascontiguousarray(np.asarray(C_all[si]))
        Ws = np.ascontiguousarray(np.asarray(W[si]))
        CtC = Cs.T @ Cs
        Cty = Cs.T @ y_res0
        for reg in reg_grid:
            G = CtC.copy()
            G += (reg * len(tr0)) * Ws
            G[np.diag_indices_from(G)] += 1e-8
            try:
                beta = scipy.linalg.solve(G, Cty, assume_a="pos", overwrite_a=True)
            except Exception as e:
                print(f"  sigma={s} reg={reg} solve failed: {e}", flush=True)
                continue
            pred = Cva_all[si] @ beta + ref_va0 + y_off0
            mae = float(np.mean(np.abs(y[va0] - pred)))
            rmse = float(np.sqrt(np.mean((y[va0] - pred) ** 2)))
            results.append({
                "sigma": s, "reg_lambda": reg, "n_landmarks": m,
                "fold0_val_mae_ev": mae, "fold0_val_rmse_ev": rmse,
            })
            print(f"  sigma={s} reg={reg:.0e}: fold0 MAE={mae*1000:.3f} meV, RMSE={rmse*1000:.3f} meV", flush=True)
        (work_dir / "fold0_selection.json").write_text(json.dumps({"results": results}, indent=2))

    best = min(results, key=lambda r: r["fold0_val_mae_ev"])
    print(f"B1 BEST fold-0 config: {best}", flush=True)

    # Final refit on ALL 97,703 train labels with frozen selected config
    all_idx = np.arange(len(y))
    zs_all_list = zs_all
    atomref_full = compute_atomrefs(zs_all_list, y)
    ref_full = atomref_pred(zs_all_list, atomref_full)
    y_off_full = float(np.mean(y - ref_full))
    y_res_full = y - ref_full - y_off_full

    t2 = time.perf_counter()
    cf_p = cache_dir / f"C_full_s{best['sigma']}.npy"
    if cf_p.exists():
        C_full = np.load(cf_p)
    else:
        C_full = np.asarray(fchl.get_global_kernels(np.asarray(R[all_idx]), L_fchl, [best["sigma"]], **KERNEL_KW), dtype=np.float64)[0]
        np.save(cf_p, C_full)
    W_full = np.asarray(fchl.get_global_kernels(L_fchl, L_fchl, [best["sigma"]], **KERNEL_KW), dtype=np.float64)[0]
    G = C_full.T @ C_full + (best["reg_lambda"] * len(y)) * W_full
    G[np.diag_indices_from(G)] += 1e-8
    beta_full = scipy.linalg.solve(G, C_full.T @ y_res_full, assume_a="pos", overwrite_a=True)
    t_fit_full = time.perf_counter() - t2

    art_dir = work_dir / "model_artifact"
    art_dir.mkdir(exist_ok=True)
    np.savez(
        art_dir / "model.npz",
        landmarks_fchl=L_fchl, beta=beta_full,
        sigma=np.array(best["sigma"]), reg_lambda=np.array(best["reg_lambda"]),
        y_offset=np.array(y_off_full),
        cut_distance=np.array(5.0),
        atomref_elements=np.array(sorted(atomref_full.keys()), dtype=np.int16),
        atomref_values=np.array([atomref_full[k] for k in sorted(atomref_full.keys())]),
    )

    summary = {
        "implementation": "qml PyPI 0.4.0.27 (local sdist compiled with conda-forge gfortran + OpenBLAS)",
        "qml_module_reported_version": "0.2.1 (hardcoded in qml/__init__.py); distribution version 0.4.0.27",
        "qml_sdist_sha256": hashlib.sha256((ROOT / "artifacts/baselines/b1_cache/qml-0.4.0.27.tar.gz").read_bytes()).hexdigest(),
        "kernel_config": KERNEL_KW,
        "selection_protocol": "Internal train CV fold 0 holdout (fit on 78,162 fold-train labels, selected on 19,541 fold-0 internal val). Sealed public val/test never touched.",
        "best_fold0_config": best,
        "final_refit_train_labels": int(len(y)),
        "final_refit_landmarks": int(m),
        "final_refit_landmark_indices_sha256": hashlib.sha256(land_rows.tobytes()).hexdigest(),
        "landmark_seed": args.seed,
        "final_refit_wall_time_s": t_fit_full,
        "artifact_size_bytes": int(sum(p.stat().st_size for p in art_dir.rglob("*") if p.is_file())),
    }
    (work_dir / "b1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("B1 summary saved to", work_dir / "b1_summary.json", flush=True)


if __name__ == "__main__":
    main()
