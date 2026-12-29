#!/usr/bin/env python3
"""Rebuild frozen HL snapshot artifacts on all 97,703 training molecules (--seed 0).

Example:
  python refit_all.py --train-data /path/to/train_molecules.npz --threads 32
Outputs go to models/<name>/artifact/model.npz (original code is never modified).
"""
from __future__ import annotations
import argparse, hashlib, json, os, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] if (Path(__file__).resolve().parent.name == "tools") else Path(__file__).resolve().parent


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-data", required=True, help="Path to train_molecules.npz (97,703 molecules)")
    ap.add_argument("--threads", type=int, default=min(32, os.cpu_count() or 8))
    ap.add_argument("--timeout-s", type=int, default=3600)
    args = ap.parse_args()

    mf = json.loads((ROOT / "snapshot_manifest.json").read_text())
    train_npz = Path(args.train_data).resolve()
    if sha256_file(train_npz) != mf["train_pack_sha256"]:
        print("WARNING: train pack SHA-256 differs from frozen manifest (expect identical only for exact original pack); continuing anyway.")

    cfg = ROOT / "refit_empty_config.json"
    cfg.write_text("{}")
    results = []
    for m in mf["models"]:
        name = m["model_dir"].split("/")[-1]
        if name == "baseline_b0":
            continue  # B0 uses pre-fitted baseline artifact; skip in HL refit
        mdir = ROOT / m["model_dir"]
        for fn in m["py_files"]:
            assert sha256_file(mdir / fn) == m["py_sha256"][fn], f"Code modified in {mdir}/{fn}!"
        art_dir = mdir / "artifact"
        art_dir.mkdir(exist_ok=True)
        out_parent = mdir / "_refit_out"
        if out_parent.exists():
            import shutil; shutil.rmtree(out_parent)
        env = dict(os.environ)
        env["PYTHONPATH"] = str(mdir)
        env["OMP_NUM_THREADS"] = str(args.threads)
        env["OPENBLAS_NUM_THREADS"] = str(args.threads)
        env["NUMBA_NUM_THREADS"] = str(args.threads)
        env["MPLCONFIGDIR"] = "/tmp"
        t0 = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, str(mdir / "train.py"), "--train-data", str(train_npz),
             "--config", str(cfg), "--output", str(out_parent), "--seed", "0"],
            cwd=str(mdir), env=env, capture_output=True, text=True, timeout=args.timeout_s,
        )
        wall = time.perf_counter() - t0
        if proc.returncode != 0:
            raise RuntimeError(f"Refit failed for {name}:\n{proc.stderr[-1500:]}")
        src_art = out_parent / "artifact" if (out_parent / "artifact").is_dir() else out_parent
        import shutil
        shutil.copy2(src_art / "model.npz", art_dir / "model.npz")
        shutil.rmtree(out_parent, ignore_errors=True)
        sha = sha256_file(art_dir / "model.npz")
        rec = {
            "name": name, "refit_wall_time_s": round(wall, 1),
            "new_model_npz_sha256": sha,
            "expected_pre_unblinding_sha256": m["artifact_model_npz_sha256"],
            "byte_identical_to_prepackaged": sha == m["artifact_model_npz_sha256"],
        }
        results.append(rec)
        print(json.dumps(rec), flush=True)
    cfg.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
