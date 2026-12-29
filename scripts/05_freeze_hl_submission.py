#!/usr/bin/env python3
"""Freeze an HL submission's code (and optionally a fitted artifact) with SHA-256 hashes.

For final pre-test freezing:
  python scripts/05_freeze_hl_submission.py \
      --submission-dir <candidate_code_dir> \
      --submission-id track1_round037 \
      --artifact-dir <fitted_artifact_dir> \
      --output-root frozen_submissions

Produces frozen_submissions/<submission_id>/ containing code copy, copied artifact (if given),
and freeze_record.json with per-file and combined code_bundle_sha256, then prints the manifest entry.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def code_bundle_hash(hashes: dict[str, str]) -> str:
    h = hashlib.sha256()
    for fname in sorted(hashes):
        h.update(fname.encode() + b"\0" + hashes[fname].encode() + b"\n")
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission-dir", required=True)
    ap.add_argument("--submission-id", required=True)
    ap.add_argument("--artifact-dir", default=None)
    ap.add_argument("--code-files", nargs="+", default=["train.py", "predict.py"])
    ap.add_argument("--output-root", default=str(ROOT / "frozen_submissions"))
    ap.add_argument("--cv-mae-ev", type=float, default=None)
    ap.add_argument("--notes", default="")
    args = ap.parse_args()

    src = Path(args.submission_dir).resolve()
    out = Path(args.output_root).resolve() / args.submission_id
    if out.exists():
        raise FileExistsError(f"Frozen destination already exists (never overwrite frozen code): {out}")
    out.mkdir(parents=True)

    hashes = {}
    for fname in args.code_files:
        s = src / fname
        if not s.is_file():
            raise FileNotFoundError(f"Missing required code file {s}")
        shutil.copy2(s, out / fname)
        hashes[fname] = sha256_file(out / fname)

    # copy any extra local python helper modules imported by train/predict
    for extra in sorted(src.glob("*.py")):
        if extra.name not in hashes:
            shutil.copy2(extra, out / extra.name)
            hashes[extra.name] = sha256_file(out / extra.name)

    if args.artifact_dir:
        art_dst = out / "artifact"
        shutil.copytree(Path(args.artifact_dir).resolve(), art_dst)

    rec = {
        "submission_id": args.submission_id,
        "source_submission_dir": str(src),
        "code_files": sorted(hashes.keys()),
        "code_sha256": hashes,
        "code_bundle_sha256": code_bundle_hash({k: hashes[k] for k in args.code_files if k in hashes}),
        "cv_mae_ev": args.cv_mae_ev,
        "notes": args.notes,
        "frozen_readonly_rule": "Do not edit files under frozen_submissions after freeze.",
    }
    (out / "freeze_record.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(json.dumps(rec, indent=2))


if __name__ == "__main__":
    main()
