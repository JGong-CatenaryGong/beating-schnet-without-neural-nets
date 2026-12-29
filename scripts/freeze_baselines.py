#!/usr/bin/env python3
"""Freeze B0 (and B1 if ready) into frozen_submissions/ with hashes and non-neural audit."""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.verify_nonnn_audit import audit_dir  # noqa: E402


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write_freeze_record(dest: Path, baseline_id: str, extra: dict):
    py_hashes = {p.name: sha256_file(p) for p in sorted(dest.glob("*.py"))}
    art_npz = dest / "artifact" / "model.npz"
    rec = {
        "baseline_id": baseline_id,
        "artifact_model_npz_sha256": sha256_file(art_npz) if art_npz.is_file() else None,
        "code_files": sorted(py_hashes.keys()),
        "code_sha256": py_hashes,
        "code_bundle_sha256": hashlib.sha256(
            "".join(f"{k}\0{py_hashes[k]}\n" for k in sorted(py_hashes)).encode()
        ).hexdigest(),
        "audit": audit_dir(dest),
        **extra,
    }
    (dest / "freeze_record.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return rec


def freeze_b0():
    summary_p = ROOT / "artifacts/baselines/b0/b0_cv_summary.json"
    art_src = ROOT / "artifacts/baselines/b0/model_artifact"
    if not summary_p.exists() or not (art_src / "model.npz").exists():
        print("B0 summary/artifact not ready yet; skip.")
        return None
    summary = json.loads(summary_p.read_text())
    dest = ROOT / "frozen_submissions" / "baseline_b0"
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    shutil.copy2(ROOT / "src/baselines/bob_krr.py", dest / "bob_krr.py")
    shutil.copy2(ROOT / "src/baselines/b0_submission/train.py", dest / "train.py")
    shutil.copy2(ROOT / "src/baselines/b0_submission/predict.py", dest / "predict.py")
    shutil.copytree(art_src, dest / "artifact")
    cfg = {
        "sigma": summary["selected_params"]["sigma"],
        "reg_lambda": summary["selected_params"]["reg_lambda"],
        "n_landmarks": summary["selected_params"]["n_landmarks"],
        "landmark_seed": summary["selected_params"]["landmark_seed"],
    }
    (dest / "baseline_config.json").write_text(json.dumps(cfg, indent=2))
    extra = {
        "method": "Bag of Bonds (with diagonal self bags, train-only bag lengths) + Nystrom Laplacian KRR",
        "selected_hyperparams": summary["selected_params"],
        "cv_5fold_mae_ev": summary["cv_5fold_mae_ev"],
        "cv_5fold_rmse_ev": summary["cv_5fold_rmse_ev"],
        "cv_5fold_fold_mae_ev": summary["cv_5fold_fold_mae_ev"],
        "final_refit_train_labels": summary["final_refit_train_labels"],
        "feature_dim": summary["feature_dim"],
        "artifact_size_bytes": summary["artifact_size_bytes"],
        "predict_uses_no_labels": True,
        "uses_labels_from_train_only": True,
    }
    rec = write_freeze_record(dest, "baseline_b0", extra)
    print("B0 frozen to", dest, "audit passed:", rec["audit"]["auto_audit_passed"])
    return rec


def freeze_b1():
    summary_p = ROOT / "artifacts/baselines/b1/b1_summary.json"
    art_src = ROOT / "artifacts/baselines/b1/model_artifact"
    if not summary_p.exists() or not (art_src / "model.npz").exists():
        print("B1 summary/artifact not ready yet; skip.")
        return None
    summary = json.loads(summary_p.read_text())
    dest = ROOT / "frozen_submissions" / "baseline_b1"
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    shutil.copy2(ROOT / "src/baselines/b1_submission/predict.py", dest / "predict.py")
    shutil.copy2(ROOT / "src/baselines/b1_submission/predict_core.py", dest / "predict_core.py")
    # Also copy train.py wrapper for interface completeness (not re-run by 06; artifact frozen)
    (dest / "train.py").write_text(
        '"""B1 frozen baseline reference model is already fitted into artifact/. '
        'Hyperparameters in baseline_config.json. Re-fitting requires qml in .venvs/b1-qml."""\n'
        'raise SystemExit("B1 is provided as a frozen pre-fitted non-neural baseline artifact for final test.")\n'
    )
    shutil.copytree(art_src, dest / "artifact")
    (dest / "baseline_config.json").write_text(json.dumps(summary["best_fold0_config"], indent=2), encoding="utf-8")
    extra = {
        "method": "FCHL (qml 0.4.0.27, cut=5.0 A, alchemy=off) + Nystrom Gaussian KRR",
        "qml_sdist_sha256": summary["qml_sdist_sha256"],
        "kernel_config": summary["kernel_config"],
        "selection_protocol": summary["selection_protocol"],
        "best_fold0_config": summary["best_fold0_config"],
        "final_refit_train_labels": summary["final_refit_train_labels"],
        "final_refit_landmarks": summary["final_refit_landmarks"],
        "artifact_size_bytes": summary["artifact_size_bytes"],
        "predict_wrapper_note": "predict.py uses stdlib subprocess to call the fixed non-neural qml Fortran FCHL interpreter in .venvs/b1-qml (no torch in that env either).",
    }
    rec = write_freeze_record(dest, "baseline_b1", extra)
    print("B1 frozen to", dest, "audit passed:", rec["audit"]["auto_audit_passed"])
    return rec


if __name__ == "__main__":
    freeze_b0()
    freeze_b1()
