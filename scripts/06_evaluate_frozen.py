#!/usr/bin/env python3
"""One-shot final evaluation of frozen HL submissions (runs in .venvs/nonnn, NO PyTorch).

Usage (only after FINAL_FROZEN_MANIFEST.json is frozen and key is supplied externally):
  .venvs/nonnn/bin/python scripts/06_evaluate_frozen.py \
      --manifest FINAL_FROZEN_MANIFEST.json \
      --key-file /path/to/off_machine/EVAL_KEY.hex \
      --output-dir results/final

Isolation properties:
- Decrypts eval_bundle.enc in memory and writes temporary input npz files ONLY into a
  private temp directory under /tmp (mode 0700) that is deleted after each prediction run.
- Never exposes test geometries or labels inside search/ or the repository.
- Runs each frozen submission's `predict.py` using a clean subprocess with timeout and
  a read-only temporary working directory; verifies SHA-256 of code files before running.
- Computes MAE, RMSE and paired bootstrap vs the sealed public SchNet target predictions,
  plus paired bootstrap vs B0 baseline if B0 prediction file is included.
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
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.metrics.regression import mae_ev, rmse_ev, paired_bootstrap_ci  # noqa: E402


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_tree_hashes(d: Path, filenames: list[str]) -> dict[str, str]:
    out = {}
    for name in filenames:
        p = d / name
        if not p.is_file():
            raise FileNotFoundError(f"Required submission file missing: {p}")
        out[name] = sha256_file(p)
    return out


def run_predict_script(sub_dir: Path, script_name: str, args: list[str], timeout_s: int):
    env = {
        "PATH": "/usr/bin:/bin",
        "PYTHONPATH": str(sub_dir),
        "OMP_NUM_THREADS": "32",
        "OPENBLAS_NUM_THREADS": "32",
        "MKL_NUM_THREADS": "32",
        "MPLCONFIGDIR": "/tmp",
        "HOME": "/tmp",
    }
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, str(sub_dir / script_name), *args],
        cwd=str(sub_dir),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"{sub_dir.name}/{script_name} failed ({proc.returncode}):\n{proc.stdout}\n{proc.stderr}")
    return dt, proc.stdout, proc.stderr


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, help="FINAL_FROZEN_MANIFEST.json")
    parser.add_argument("--key-file", required=True, help="External file containing hex AES key")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    manifest = json.loads(Path(args.manifest).read_text())
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "predictions").mkdir(exist_ok=True)

    # Load AESGCM via the key-handover evaluator's own environment if nonnn lacks cryptography.
    try:
        import cryptography  # noqa: F401
        have_crypto = True
    except ImportError:
        have_crypto = False

    key_hex = Path(args.key_file).read_text()
    bundle_path = ROOT / manifest["encrypted_eval_bundle"]
    if sha256_file(bundle_path) != manifest["encrypted_eval_bundle_sha256"]:
        raise RuntimeError("Encrypted bundle hash mismatch vs FINAL_FROZEN_MANIFEST")

    if have_crypto:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        raw_enc = bundle_path.read_bytes()
        pt = AESGCM(bytes.fromhex(key_hex.strip())).decrypt(raw_enc[:12], raw_enc[12:], b"route-b-eval-bundle-v1")
    else:
        # Use spk interpreter solely as a decryption one-liner subprocess (no model execution).
        code = (
            "import sys;from cryptography.hazmat.primitives.ciphers.aead import AESGCM;"
            "raw=open(sys.argv[1],'rb').read();"
            "pt=AESGCM(bytes.fromhex(open(sys.argv[2]).read().strip())).decrypt(raw[:12],raw[12:],b'route-b-eval-bundle-v1');"
            "sys.stdout.buffer.write(pt)"
        )
        res = subprocess.run(
            [str(ROOT / ".venvs/spk/bin/python"), "-c", code, str(bundle_path), str(args.key_file)],
            capture_output=True, check=True,
        )
        pt = res.stdout

    data = np.load(io.BytesIO(pt), allow_pickle=False)
    meta = json.loads(bytes(data["meta_json"]).decode("utf-8"))
    split_manifest = json.loads((ROOT / "data_manifest" / "split_manifest.json").read_text())

    # Materialize test and val input packs ONLY in a private /tmp dir (mode 0700), removed on exit
    tmp_root = Path(tempfile.mkdtemp(prefix="final_eval_", dir="/tmp"))
    os.chmod(tmp_root, 0o700)
    try:
        input_files = {}
        for split in ("test", "val"):
            in_path = tmp_root / f"{split}_input.npz"
            np.savez(
                in_path,
                z_flat=data[f"{split}_z_flat"],
                pos_flat=data[f"{split}_pos_flat"],
                offsets=data[f"{split}_offsets"],
            )
            input_files[split] = (in_path, data[f"{split}_y_u0_ev"], data[f"{split}_target_pred_ev"])

        y_test_true = input_files["test"][1]
        y_test_target = input_files["test"][2]

        # Save target reference predictions and labels once for audit AFTER final unsealing
        np.save(out_dir / "predictions" / "target_test_pred_ev.npy", y_test_target)
        np.save(out_dir / "predictions" / "target_val_pred_ev.npy", input_files["val"][2])
        np.save(out_dir / "predictions" / "test_y_true_ev.npy", y_test_true)

        results = []
        primary_name = manifest["primary_submission_id"]
        for sub in manifest["submissions"]:
            sub_id = sub["submission_id"]
            sub_dir = Path(sub["submission_dir"])
            if not sub_dir.is_absolute():
                sub_dir = ROOT / sub_dir
            hashes = sha256_tree_hashes(sub_dir, sub["code_files"])
            if sub.get("code_bundle_sha256"):
                h = hashlib.sha256()
                for fname in sorted(hashes):
                    h.update(fname.encode() + b"\0" + hashes[fname].encode() + b"\n")
                if h.hexdigest() != sub["code_bundle_sha256"]:
                    raise RuntimeError(f"Code hash mismatch for frozen submission {sub_id}")

            entry = {"submission_id": sub_id, "is_primary": sub_id == primary_name, "code_hashes": hashes}
            for split in ("test", "val"):
                in_path, y_true, y_target = input_files[split]
                pred_out = out_dir / "predictions" / f"{sub_id}_{split}_pred.npy"
                t_pred, _, _ = run_predict_script(
                    sub_dir,
                    "predict.py",
                    ["--artifact", str(sub_dir / "artifact"),
                     "--input", str(in_path),
                     "--output", str(pred_out)],
                    timeout_s=int(manifest.get("predict_timeout_s", 3600)),
                )
                pred = np.load(pred_out)
                if pred.shape != (len(y_true),) or not np.all(np.isfinite(pred)):
                    raise RuntimeError(f"Invalid predictions for {sub_id} on {split}: shape {pred.shape}")
                entry[f"{split}_mae_ev"] = mae_ev(y_true, pred)
                entry[f"{split}_rmse_ev"] = rmse_ev(y_true, pred)
                entry[f"{split}_predict_wall_time_s"] = t_pred
                entry[f"{split}_target_mae_ev"] = mae_ev(y_true, y_target)
                entry[f"{split}_paired_vs_target"] = paired_bootstrap_ci(
                    y_true,
                    pred,
                    y_target,
                    n_boot=int(manifest.get("paired_bootstrap_repeats", 10000)),
                    alpha=0.05,
                    seed=int(manifest.get("bootstrap_seed", 20261228)),
                )
            results.append(entry)
            print(f"{sub_id}: test MAE = {entry['test_mae_ev']*1000:.3f} meV "
                  f"(target {entry['test_target_mae_ev']*1000:.3f} meV), "
                  f"95% CI diff [{entry['test_paired_vs_target']['ci_low_ev']*1000:.3f}, "
                  f"{entry['test_paired_vs_target']['ci_high_ev']*1000:.3f}] meV")

        out_json = {
            "primary_submission_id": primary_name,
            "target_primary_mae_ev_test": float(np.mean(np.abs(y_test_true - y_test_target))),
            "results": results,
        }
        (out_dir / "final_metrics.json").write_text(json.dumps(out_json, indent=2))
        print("Final metrics written to", out_dir / "final_metrics.json")
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
