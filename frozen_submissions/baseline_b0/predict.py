#!/usr/bin/env python3
"""Standalone predict.py for frozen B0 (BoB + Nystrom Laplacian KRR) model.

Interface (plan section 8.5):
  python predict.py --artifact <artifact_dir> --input <molecules.npz> --output <predictions.npy>

Input npz keys: `z_flat`, `pos_flat`, `offsets` (molecule atom ranges).
Output: 1D float64 array shape [N] in original molecule order, no NaN/Inf.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from bob_krr import NystromLaplacianKRR, predict_atomref, bob_from_frozen, laplacian_kernel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    art = np.load(Path(args.artifact) / "model.npz", allow_pickle=False)
    landmarks = np.asarray(art["landmarks"], dtype=np.float64)
    beta = np.asarray(art["beta"], dtype=np.float64)
    sigma = float(art["sigma"])
    y_offset = float(art["y_offset"])
    atomref = {int(k): float(v) for k, v in zip(art["atomref_elements"], art["atomref_values"])}
    bob = bob_from_frozen(art["bob_elements"], art["bob_max_diag"], art["bob_max_pair"])

    d = np.load(args.input, allow_pickle=False, mmap_mode="r")
    z_flat = d["z_flat"]
    pos_flat = d["pos_flat"]
    offsets = d["offsets"]
    n = len(offsets) - 1

    preds = np.empty(n, dtype=np.float64)
    chunk = 2000
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        zs = [np.asarray(z_flat[offsets[i]:offsets[i + 1]], dtype=np.int64) for i in range(s, e)]
        ps = [np.asarray(pos_flat[offsets[i]:offsets[i + 1]], dtype=np.float64) for i in range(s, e)]
        Xc, _ = bob.transform(zs, ps)
        k_part = np.empty((len(zs), landmarks.shape[0]), dtype=np.float64)
        for r in range(0, len(zs), 1024):
            k_part[r:r + 1024] = laplacian_kernel(
                np.ascontiguousarray(Xc[r:r + 1024], dtype=np.float64), landmarks, sigma
            )
        preds[s:e] = k_part @ beta + predict_atomref(zs, atomref) + y_offset

    assert preds.shape == (n,) and np.all(np.isfinite(preds))
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, preds)


if __name__ == "__main__":
    main()
