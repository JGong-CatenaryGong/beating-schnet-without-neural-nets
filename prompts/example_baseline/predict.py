"""Minimal predict.py matching example_baseline/train.py."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from train import ELEMENTS, featurize, load_mols


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    m = np.load(Path(args.artifact) / "model.npz", allow_pickle=False)
    centers = m["centers"]
    width = float(m["width"])
    zs, ps, _ = load_mols(args.input)
    X = featurize(zs, ps, centers, width)
    Xs = (X - m["mu"]) / m["sd"]
    E = np.array([[np.sum(z == e) for e in ELEMENTS] for z in zs], dtype=np.float64)
    preds = Xs @ m["w"] + E @ m["atom_coef"] + float(m["offset"])
    np.save(args.output, preds.astype(np.float64))


if __name__ == "__main__":
    main()
