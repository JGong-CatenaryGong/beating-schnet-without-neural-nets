#!/usr/bin/env python3
"""Build the 0.80 MB mixed wa-FP16 / wt-FP32 Track 2 model locally (or download it from Release v1.1.0).

Reads an existing Track 2 model.npz (uncompressed FP64 `track2_final_model.npz` OR lossless FP64
`track2_final_model_compact.npz`), converts wa* -> float16, wt* -> float32, cm_* -> int32, and saves
with np.savez_compressed. Output is verified against the known SHA-256 of the canonical file.

Writes to `track2_final_model_mixed_fp16_compact.npz` in repo root by default so it never overwrites
an existing model; use `--install` to also place copies into the three track2 seed artifact dirs.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_SHA256 = "51647c7c400e263a7e37efbda4eab2e3121b6434167b2cbdb2a640af54618a23"
EXPECTED_BYTES = 800789


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", default=None, help="Source Track 2 model.npz (default: final_candidates/track2_formal_040_seed0/artifact/model.npz)")
    ap.add_argument("--output", default=str(ROOT / "track2_final_model_mixed_fp16_compact.npz"))
    ap.add_argument("--install", action="store_true", help="Also place as model.npz into final_candidates/track2_formal_040_seed{0,1,2}/artifact/")
    args = ap.parse_args()

    src = Path(args.input) if args.input else (ROOT / "final_candidates" / "track2_formal_040_seed0" / "artifact" / "model.npz")
    if not src.is_file():
        raise FileNotFoundError(f"Source Track 2 model.npz not found at {src}. Download from Release v1.1.0 (`python tools/fetch_final_assets.py`) first or pass --input.")
    with np.load(src, allow_pickle=False) as z:
        arrs = {k: z[k] for k in z.files}

    conv = {}
    for k, a in arrs.items():
        if k.startswith("wa") and k[2:].isdigit():
            assert float(np.max(np.abs(a))) < 65504, f"{k} exceeds float16 range"
            conv[k] = a.astype(np.float16)
        elif k.startswith("wt") and k[2:].isdigit():
            conv[k] = a.astype(np.float32)
        elif k.startswith("cm_") and a.dtype.kind in "iu":
            conv[k] = a.astype(np.int32)
        else:
            conv[k] = a

    dst = Path(args.output)
    np.savez_compressed(dst, **conv)
    sz = dst.stat().st_size
    sha = sha256_file(dst)
    assert sz == EXPECTED_BYTES and sha == EXPECTED_SHA256, f"Unexpected output hash: {sha} ({sz} B) != {EXPECTED_SHA256}"
    print(f"[OK] Created {dst} ({sz:,} bytes), SHA-256 verified: {sha}")

    if args.install:
        for s in range(3):
            t = ROOT / "final_candidates" / f"track2_formal_040_seed{s}" / "artifact" / "model.npz"
            t.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(dst, t)
            print(f"  installed -> {t.relative_to(ROOT)}")
    print("Direct inference: python final_candidates/track2_formal_040_seed0/predict.py --artifact final_candidates/track2_formal_040_seed0/artifact --input my.npz --output preds.npy")


if __name__ == "__main__":
    main()
