"""Predict U0 energy with saved linear ACE ridge ensemble (float64)."""
import argparse
from pathlib import Path

import numpy as np

from ace_core import make_norms, mol_ace_features
from train import elem_counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    m = np.load(Path(args.artifact) / "model.npz", allow_pickle=False)
    meta = m["meta"]
    n_models = int(m["n_models"])
    atom_coef = m["atom_coef"]
    ym = float(m["ym"])
    r_lo = float(m["r_lo"])
    r_hi = float(m["r_hi"])

    d = np.load(args.input, allow_pickle=False)
    z_flat = np.ascontiguousarray(d["z_flat"], dtype=np.int16)
    pos_flat = np.ascontiguousarray(d["pos_flat"], dtype=np.float64)
    offsets = np.ascontiguousarray(d["offsets"], dtype=np.int64)
    n_mols = len(offsets) - 1

    P = np.empty((n_models, n_mols), dtype=np.float64)
    for k in range(n_models):
        n_rad = int(meta[k, 0])
        l_max = int(meta[k, 1])
        rc = float(meta[k, 2])
        sigma_r = float(meta[k, 3])
        r_min = float(meta[k, 5])
        r_max = float(meta[k, 6])
        centers = np.linspace(r_min, r_max, n_rad).astype(np.float64)
        n0, nm = make_norms(l_max)
        X = mol_ace_features(z_flat, pos_flat, offsets, centers, sigma_r, rc, l_max, n0, nm)
        mu = m[f"mu{k}"]
        sd = m[f"sd{k}"]
        w = m[f"w{k}"]
        X -= mu
        X /= sd
        rk = X @ w + ym
        P[k, :] = np.clip(rk, r_lo, r_hi)
        del X

    mean_p = P.mean(axis=0)
    if n_models >= 4:
        trim_p = np.sort(P, axis=0)[1:-1].mean(axis=0)
    else:
        trim_p = mean_p
    acc = 0.5 * mean_p + 0.5 * trim_p
    E = elem_counts(z_flat, offsets)
    preds = acc + E @ atom_coef
    np.save(args.output, np.asarray(preds, dtype=np.float64).reshape(-1))


if __name__ == "__main__":
    main()
