"""Minimal interface example for HL (NOT a tuned baseline).

Pure NumPy implementation: per-element-pair Gaussian radial distance histograms
plus linear atom-reference fit, solved with closed-form Ridge regression.
Runs in .venvs/nonnn without numba or torch.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ELEMENTS = (1, 6, 7, 8, 9)


def load_mols(path):
    d = np.load(path, allow_pickle=False)
    zf, pf, off = d["z_flat"], d["pos_flat"], d["offsets"]
    zs = [zf[off[i]:off[i + 1]] for i in range(len(off) - 1)]
    ps = [pf[off[i]:off[i + 1]] for i in range(len(off) - 1)]
    y = d["y_u0_ev"].copy() if "y_u0_ev" in d.files else None
    return zs, ps, y


def featurize(zs, ps, centers, width):
    pairs = [(a, b) for i, a in enumerate(ELEMENTS) for b in ELEMENTS[i:]]
    out = np.zeros((len(zs), len(pairs) * len(centers) + len(ELEMENTS)), dtype=np.float64)
    for m, (z, p) in enumerate(zip(zs, ps)):
        for j, e in enumerate(ELEMENTS):
            out[m, j] = np.sum(z == e)
        for pi, (a, b) in enumerate(pairs):
            mask_a = z == a
            mask_b = z == b
            if not np.any(mask_a) or not np.any(mask_b):
                continue
            if a == b:
                ia = np.where(mask_a)[0]
                tri = np.triu_indices(len(ia), k=1)
                d = np.sqrt(((p[ia[tri[0]]] - p[ia[tri[1]]]) ** 2).sum(-1))
            else:
                d = np.sqrt(((p[mask_a][:, None, :] - p[mask_b][None, :, :]) ** 2).sum(-1)).ravel()
            vals = np.exp(-0.5 * ((d[:, None] - centers[None, :]) / width) ** 2).sum(axis=0)
            base = len(ELEMENTS) + pi * len(centers)
            out[m, base:base + len(centers)] = vals
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-data", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--output", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = {}
    if args.config and Path(args.config).is_file():
        cfg = json.loads(Path(args.config).read_text())
    n_bins = int(cfg.get("n_bins", 16))
    width = float(cfg.get("width", 0.35))
    reg = float(cfg.get("reg", 1e-3))

    centers = np.linspace(0.7, 6.0, n_bins)
    zs, ps, y = load_mols(args.train_data)
    X = featurize(zs, ps, centers, width)

    # element reference energies from train only
    E = np.array([[np.sum(z == e) for e in ELEMENTS] for z in zs], dtype=np.float64)
    atom_coef, *_ = np.linalg.lstsq(E, y, rcond=None)
    res = y - E @ atom_coef
    offset = float(res.mean())
    res = res - offset

    # standardized ridge
    mu, sd = X.mean(0), X.std(0) + 1e-12
    Xs = (X - mu) / sd
    A = Xs.T @ Xs + reg * np.eye(Xs.shape[1]) * len(y)
    w = np.linalg.solve(A, Xs.T @ res)

    art = Path(args.output) / "artifact"
    art.mkdir(parents=True, exist_ok=True)
    np.savez(
        art / "model.npz",
        w=w, mu=mu, sd=sd, centers=centers, atom_coef=atom_coef, offset=np.array(offset),
        width=np.array(width),
    )
    train_pred = Xs @ w + E @ atom_coef + offset
    (Path(args.output) / "train_summary.json").write_text(json.dumps({
        "train_mae_ev": float(np.mean(np.abs(y - train_pred))), "n_train": len(y)
    }))


if __name__ == "__main__":
    main()
