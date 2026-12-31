#!/usr/bin/env python3
"""Download and SHA-256-verify Stage-5 final Release assets from GitHub Release v1.1.0.

Pure Python standard library (urllib + hashlib + shutil) — no curl, no GitHub token required.

By default downloads and verifies:
  - track2_final_model.npz (13.86 MB) -> final_candidates/track2_formal_040_seed{0,1,2}/artifact/model.npz
    (Track 2 is deterministic: seed 0/1/2 refits are byte-identical, so one file serves all three paths)
  - track1_final_model.npz (558.92 MB) -> final_candidates/track1_formal_040_seed0/artifact/model.npz
  - track3_final_model.npz (1.28 GB) -> final_candidates/track3_formal_040_seed0/artifact/model.npz
  - baseline_b0_model.npz (137.09 MB) -> frozen_submissions/baseline_b0/artifact/model.npz
  - eval_bundle.enc (16.32 MB, encrypted test/val bundle) -> frozen_data/eval_bundle.enc
  - EVAL_KEY.hex (65 B, AES-GCM key published post-search) -> EVAL_KEY.hex

Options:
  --compact      Use lightweight 1.80 MB lossless track2_final_model_compact.npz (bit-identical outputs).
  --fp32         Use 1.03 MB FP32-weight compact Track 2 file (test MAE 9.216267 meV).
  --mixed        Use 0.80 MB wa-FP16/wt-FP32 mixed compact Track 2 file (test MAE 9.222082 meV).
  --include-b1   Also download baseline_b1_model.npz (for optional B1 runs with a qml environment).
  --with-train   Also download train_molecules.npz (49 MB, for refitting from scratch).
  --base-url     Override release asset base URL (useful for mirrors/local testing).

Existing files whose SHA-256 already matches are skipped (never re-downloaded).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASE = "https://github.com/JGong-CatenaryGong/beating-schnet-without-neural-nets/releases/download/v1.1.0"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_verified(base_url: str, asset_name: str, dst: Path, expected_sha: str):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and sha256_file(dst) == expected_sha:
        print(f"  [skip] {dst.relative_to(ROOT)} already present and SHA-256 verified")
        return
    url = f"{base_url.rstrip('/')}/{asset_name}"
    print(f"  downloading {asset_name} -> {dst.relative_to(ROOT)} ...", flush=True)
    tmp_fd, tmp_name = tempfile.mkstemp(prefix=dst.name + ".", suffix=".part", dir=str(dst.parent))
    tmp_path = Path(tmp_name)
    try:
        import os
        os.close(tmp_fd)
        urllib.request.urlretrieve(url, tmp_path)
        got = sha256_file(tmp_path)
        if got != expected_sha:
            raise RuntimeError(f"SHA-256 mismatch for {asset_name}: expected {expected_sha}, got {got}")
        shutil.move(str(tmp_path), str(dst))
    finally:
        tmp_path.unlink(missing_ok=True)
    print(f"  [ok] {asset_name} SHA-256 verified ({dst.stat().st_size:,} bytes)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default=DEFAULT_BASE)
    grp = ap.add_mutually_exclusive_group()
    grp.add_argument("--compact", action="store_true", help="Use 1.80 MB lossless compact Track 2 model.npz")
    grp.add_argument("--fp32", action="store_true", help="Use 1.03 MB FP32-weight compact Track 2 model.npz (test MAE 9.216267 meV)")
    grp.add_argument("--mixed", action="store_true", help="Use 0.80 MB mixed wa-FP16/wt-FP32 Track 2 model.npz (test MAE 9.222082 meV)")
    ap.add_argument("--include-b1", action="store_true", help="Also fetch baseline_b1_model.npz (optional qml env needed to run)")
    ap.add_argument("--with-train", action="store_true", help="Also fetch train_molecules.npz for refitting")
    args = ap.parse_args()

    meta = json.loads((ROOT / "docs" / "final_artifact_sha256.json").read_text(encoding="utf-8"))

    t2_asset = ("track2_final_model_mixed_fp16_compact.npz" if args.mixed else
                ("track2_final_model_fp32_compact.npz" if args.fp32 else
                 ("track2_final_model_compact.npz" if args.compact else "track2_final_model.npz")))
    fetch_list = [t2_asset, "track1_final_model.npz", "track3_final_model.npz", "baseline_b0_model.npz"]
    if args.include_b1:
        fetch_list.append("baseline_b1_model.npz")

    print("Fetching & verifying model weights:")
    for name in fetch_list:
        entry = meta["artifacts"][name]
        target_rel = entry["place_at"][0]
        dst = ROOT / target_rel
        fetch_verified(args.base_url, name, dst, entry["sha256"])
        # Place byte-identical copy into additional seed paths if any (Track 2 seed 1/2)
        for extra_rel in entry["place_at"][1:]:
            extra = ROOT / extra_rel
            extra.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(dst, extra)

    print("Fetching & verifying encrypted bundle and EVAL_KEY:")
    for name in ("eval_bundle.enc", "EVAL_KEY.hex"):
        info = meta["key_bundle_and_train"][name]
        dst = ROOT / ("frozen_data/eval_bundle.enc" if name == "eval_bundle.enc" else "EVAL_KEY.hex")
        fetch_verified(args.base_url, name, dst, info["sha256"])

    if args.with_train:
        info = meta["key_bundle_and_train"]["train_molecules.npz"]
        fetch_verified(args.base_url, "train_molecules.npz", ROOT / "train_molecules.npz", info["sha256"])

    print("\nAll requested assets downloaded and SHA-256 verified.")
    extra = "  (known compact weights detected automatically by evaluate_final.py)" if (args.fp32 or args.mixed or args.compact) else ""
    print(f"Next step: python evaluate_final.py --key-file {ROOT / 'EVAL_KEY.hex'}{extra}")


if __name__ == "__main__":
    main()
