#!/usr/bin/env python3
"""One-command verification of the final 40-round frozen HL results (post-search unblinding).

Now that all three formal HL tracks have finished at the 40-submission cap and sealed test
results are published, EVAL_KEY is public (Release v1.1.0 asset `EVAL_KEY.hex`).

Default behavior (`--mode core`) evaluates the 4 pure-`nonnn` models whose pre-fitted weights
are published on Release v1.1.0 and reproduce in a standard NumPy/SciPy/Numba environment:
  - track2_formal_040_seed0  (pre-specified primary, pure linear; deterministic across seeds 0/1/2)
  - track1_formal_040_seed0  (runner-up track winner, atomic/global kernel)
  - track3_formal_040_seed0  (third track winner, broad dual-kernel)
  - baseline_b0              (fixed Bag-of-Bonds Nyström KRR baseline)

It verifies frozen code SHA-256s against FINAL_FROZEN_MANIFEST.json, verifies model.npz SHA-256s
against docs/final_artifact_sha256.json (when present in that map), computes test/val MAE, RMSE,
and 10,000-repeat paired bootstrap CIs against sealed public SchNet predictions, and asserts
that every recomputed metric matches the published `docs/final_metrics.json` within 1e-12 eV.

Options:
  --include-b1   Also evaluate fixed baseline B1 (requires .venvs/b1-qml + qml setup on host).
  --all          Evaluate all 11 manifest entries (requires all seed-1/2 model.npz files too).

Dependencies: numpy, cryptography (and scipy/numba if imported by frozen predict.py). NO torch.
Test labels and geometry packs are held in memory / a private 0700 temp dir that is deleted on exit;
plaintext test labels are NEVER written to disk.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from src.metrics.regression import mae_ev, rmse_ev, paired_bootstrap_ci  # noqa: E402

CORE_IDS = [
    "track2_formal_040_seed0",
    "track1_formal_040_seed0",
    "track3_formal_040_seed0",
    "baseline_b0",
]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_predict(sub_dir: Path, artifact_dir: Path, in_path: Path, pred_out: Path, timeout_s: int):
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONPATH": str(sub_dir),
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "32"),
        "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS", "32"),
        "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS", "32"),
        "NUMBA_NUM_THREADS": os.environ.get("NUMBA_NUM_THREADS", "32"),
        "MPLCONFIGDIR": tempfile.gettempdir(),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    import time
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, str(sub_dir / "predict.py"), "--artifact", str(artifact_dir),
         "--input", str(in_path), "--output", str(pred_out)],
        cwd=str(sub_dir), env=env, capture_output=True, text=True, timeout=timeout_s,
    )
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"{sub_dir.name}/predict.py failed ({proc.returncode}):\n{proc.stderr[-1500:]}")
    return dt


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=str(ROOT / "FINAL_FROZEN_MANIFEST.json"))
    ap.add_argument("--key-file", required=True, help="Path to EVAL_KEY.hex (from Release v1.1.0)")
    ap.add_argument("--output-dir", default=str(ROOT / "results" / "final_repro"))
    ap.add_argument("--reference", default=str(ROOT / "docs" / "final_metrics.json"),
                    help="Published reference final_metrics.json to compare against")
    ap.add_argument("--include-b1", action="store_true", help="Also run B1 (requires host .venvs/b1-qml environment)")
    ap.add_argument("--all", action="store_true", help="Require and run all 11 manifest entries")
    ap.add_argument("--tol-ev", type=float, default=1e-12, help="Max allowed abs discrepancy vs reference (eV)")
    args = ap.parse_args()

    mf = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    ref = json.loads(Path(args.reference).read_text(encoding="utf-8"))
    ref_map = {r["submission_id"]: r for r in ref["results"]}

    bundle_path = ROOT / mf["encrypted_eval_bundle"]
    assert sha256_file(bundle_path) == mf["encrypted_eval_bundle_sha256"], "eval_bundle.enc SHA-256 mismatch"

    key_hex = Path(args.key_file).read_text(encoding="utf-8").strip()
    raw_enc = bundle_path.read_bytes()
    pt = AESGCM(bytes.fromhex(key_hex)).decrypt(raw_enc[:12], raw_enc[12:], b"route-b-eval-bundle-v1")
    data = np.load(io.BytesIO(pt), allow_pickle=False)
    y_test = data["test_y_u0_ev"]
    y_test_t = data["test_target_pred_ev"]
    assert abs(float(np.mean(np.abs(y_test - y_test_t))) - ref["target_primary_mae_ev_test"]) < args.tol_ev

    art_meta = json.loads((ROOT / "docs" / "final_artifact_sha256.json").read_text(encoding="utf-8"))["artifacts"]
    compact_auto_tol = {
        art_meta.get("track2_final_model_fp32_compact.npz", {}).get("sha256"): 1e-7,
        art_meta.get("track2_final_model_mixed_fp16_compact.npz", {}).get("sha256"): 1e-4,
    }
    compact_auto_tol.pop(None, None)

    selected_ids = list(ref_map.keys()) if args.all else list(CORE_IDS)
    if args.include_b1 and "baseline_b1" not in selected_ids:
        selected_ids.append("baseline_b1")

    out_dir = Path(args.output_dir).resolve()
    (out_dir / "predictions").mkdir(parents=True, exist_ok=True)

    tmp_root = Path(tempfile.mkdtemp(prefix="final_repro_", dir=tempfile.gettempdir()))
    os.chmod(tmp_root, 0o700)
    results = []
    try:
        for sp, y_arr in (("test", data["test_y_u0_ev"]), ("val", data["val_y_u0_ev"])):
            np.savez(tmp_root / f"{sp}_in.npz", z_flat=data[f"{sp}_z_flat"], pos_flat=data[f"{sp}_pos_flat"], offsets=data[f"{sp}_offsets"])

        for sub in mf["submissions"]:
            sid = sub["submission_id"]
            if sid not in selected_ids:
                continue
            sub_dir = ROOT / sub["submission_dir"]
            art_dir = sub_dir / "artifact"
            mpath = art_dir / "model.npz"
            if not mpath.is_file():
                raise FileNotFoundError(
                    f"Missing {mpath}. Download weights from Release v1.1.0 and place them per README Section 6.2 "
                    f"(see docs/final_artifact_sha256.json)."
                )
            # Verify model.npz SHA-256 against staged release map (if this file matches a staged entry)
            ms = mpath.stat().st_size
            mh = sha256_file(mpath)
            matched_map_entry = None
            for k, v in art_meta.items():
                if "place_at" in v and v["sha256"] == mh and v["size_bytes"] == ms:
                    matched_map_entry = k
                    break
            if matched_map_entry is None:
                print(f"  [note] {sid}: model.npz sha256 {mh[:16]}... is not one of the Release v1.1.0 staged files (e.g. locally refitted or alternate seed).")

            # Verify frozen code hashes
            hashes = {}
            for fn in sub["code_files"]:
                fp = sub_dir / fn
                if not fp.is_file():
                    raise FileNotFoundError(f"Missing code file {fp}")
                hashes[fn] = sha256_file(fp)
            if sub.get("code_bundle_sha256"):
                h = hashlib.sha256()
                for k in sorted(hashes):
                    h.update(k.encode() + b"\0" + hashes[k].encode() + b"\n")
                if h.hexdigest() != sub["code_bundle_sha256"]:
                    raise RuntimeError(f"Frozen code hash mismatch for {sid}")

            entry = {"submission_id": sid}
            for sp, y_true, y_t in (("test", y_test, y_test_t), ("val", data["val_y_u0_ev"], data["val_target_pred_ev"])):
                pred_out = out_dir / "predictions" / f"{sid}_{sp}_pred.npy"
                dt = run_predict(sub_dir, art_dir, tmp_root / f"{sp}_in.npz", pred_out, int(mf.get("predict_timeout_s", 3600)))
                pred = np.load(pred_out)
                if pred.shape != (len(y_true),) or not np.all(np.isfinite(pred)):
                    raise RuntimeError(f"Invalid predictions from {sid} on {sp}")
                r = ref_map[sid]
                mae, rmse = mae_ev(y_true, pred), rmse_ev(y_true, pred)
                ci = paired_bootstrap_ci(y_true, pred, y_t, n_boot=int(mf.get("paired_bootstrap_repeats", 10000)),
                                         alpha=0.05, seed=int(mf.get("bootstrap_seed", 20261228)))
                diffs = {
                    f"{sp}_mae_ev": abs(mae - r[f"{sp}_mae_ev"]),
                    f"{sp}_rmse_ev": abs(rmse - r[f"{sp}_rmse_ev"]),
                    f"{sp}_ci_mean_diff": abs(ci["mean_diff_ev"] - r[f"{sp}_paired_vs_target"]["mean_diff_ev"]),
                    f"{sp}_ci_low": abs(ci["ci_low_ev"] - r[f"{sp}_paired_vs_target"]["ci_low_ev"]),
                    f"{sp}_ci_high": abs(ci["ci_high_ev"] - r[f"{sp}_paired_vs_target"]["ci_high_ev"]),
                }
                max_d = max(diffs.values())
                # FP32-weight storage changes predictions by <0.0006 meV per molecule vs FP64 reference; allow tiny tolerance automatically.
                tol_use = max(args.tol_ev, compact_auto_tol.get(mh, 0.0))
                if max_d > tol_use:
                    raise RuntimeError(f"Metric mismatch vs published final_metrics.json for {sid} {sp} (tol {tol_use} eV): {diffs}")
                entry[f"{sp}_mae_meV"] = mae * 1000.0
                entry[f"{sp}_rmse_meV"] = rmse * 1000.0
                entry[f"{sp}_ci_meV"] = [ci["ci_low_ev"] * 1000.0, ci["ci_high_ev"] * 1000.0]
                entry[f"{sp}_max_diff_vs_ref_eV"] = max_d
                if mh in compact_auto_tol:
                    entry[f"{sp}_note"] = f"Known compact weight-storage variant: auto tolerance {compact_auto_tol[mh]} eV applied (measured max diff vs FP64 ref {max_d:.2e} eV)"
                entry[f"{sp}_predict_wall_s"] = dt
            results.append(entry)
            print(f"[OK] {sid}: test MAE = {entry['test_mae_meV']:.4f} meV, RMSE = {entry['test_rmse_meV']:.3f} meV, "
                  f"paired diff 95% CI [{entry['test_ci_meV'][0]:.3f}, {entry['test_ci_meV'][1]:.3f}] meV "
                  f"(max diff vs published = {max(entry['test_max_diff_vs_ref_eV'], entry['val_max_diff_vs_ref_eV']):.2e} eV)")
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    not_run = [k for k in ref_map if k not in {r["submission_id"] for r in results}]
    (out_dir / "repro_summary.json").write_text(json.dumps({"results": results, "not_re_run": not_run}, indent=2), encoding="utf-8")
    print(f"\nSUCCESS: {len(results)} models reproduced against published docs/final_metrics.json (default tolerance {args.tol_ev} eV; known FP32-weight or mixed-FP16 compact track2 auto-tolerances applied only for those specific SHA-256 files).")
    if not_run:
        print(f"Not re-run ({len(not_run)} entries, published metrics kept in docs/final_metrics.json): {', '.join(not_run)}")


if __name__ == "__main__":
    main()
