#!/usr/bin/env python3
"""Standalone train.py for frozen B0 (BoB + Nystrom Laplacian KRR) reference baseline.

Interface:
  python train.py --train-data <train_molecules.npz> --val-data <unused_or_internal>
      --config <frozen_config.json> --output <artifact_dir> --seed <seed>

Fits ONLY on `--train-data` labels (val-data is ignored for parameter fitting and only
used for reporting an optional diagnostic MAE if explicitly provided).
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from bob_krr import BoBTransformer, NystromLaplacianKRR, compute_atomrefs, predict_atomref


def read_pack(path):
    d = np.load(path, allow_pickle=False, mmap_mode="r")
    zf, pf, off = d["z_flat"], d["pos_flat"], d["offsets"]
    n = len(off) - 1
    zs = [np.asarray(zf[off[i]:off[i + 1]], dtype=np.int64) for i in range(n)]
    ps = [np.asarray(pf[off[i]:off[i + 1]], dtype=np.float64) for i in range(n)]
    ys = np.asarray(d["y_u0_ev"], dtype=np.float64) if "y_u0_ev" in d.files else None
    return zs, ps, ys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-data", required=True)
    ap.add_argument("--val-data", default=None)
    ap.add_argument("--config", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--seed", type=int, default=20261228)
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    zs, ps, ys = read_pack(args.train_data)
    bob = BoBTransformer().fit(zs, ps)
    X = bob.transform(zs, ps)[0]
    atomref = compute_atomrefs(zs, ys)
    y_res = ys - predict_atomref(zs, atomref)
    y_offset = float(np.mean(y_res))
    y_res = y_res - y_offset

    model = NystromLaplacianKRR(
        sigma=cfg["sigma"], reg_lambda=cfg["reg_lambda"],
        n_landmarks=cfg["n_landmarks"], seed=int(cfg.get("landmark_seed", args.seed)),
    ).fit(X, y_res)

    art = out / "artifact"
    art.mkdir(exist_ok=True)
    np.savez(
        art / "model.npz",
        landmarks=model.landmarks_, beta=model.beta_,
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
    (out / "train_meta.json").write_text(json.dumps({"n_train_fitted": len(ys), "config": cfg}, indent=2))


if __name__ == "__main__":
    main()
