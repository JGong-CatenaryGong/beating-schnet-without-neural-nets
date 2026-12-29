"""Train 12-model multi-scale linear ACE ridge ensemble (float64)."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from ace_core import make_norms, mol_ace_features

ELEMENTS = (1, 6, 7, 8, 9)

DEFAULT_MODELS = [
    # [n_rad, l_max, rc, sigma_r, alpha, r_min, r_max]
    [8.0, 4.0, 4.5, 0.20, 0.10, 0.7, 3.9],
    [8.0, 5.0, 4.5, 0.20, 0.10, 0.7, 3.9],
    [8.0, 5.0, 3.8, 0.20, 0.10, 0.7, 3.2],
    [9.0, 4.0, 4.2, 0.20, 0.15, 0.7, 3.6],
    [8.0, 4.0, 3.2, 0.20, 0.10, 0.7, 2.6],
    [8.0, 4.0, 3.5, 0.22, 0.10, 0.7, 2.9],
    [9.0, 5.0, 4.4, 0.20, 0.15, 0.7, 3.8],
    [10.0, 4.0, 4.5, 0.18, 0.20, 0.7, 3.9],
    # long/medium cutoffs with bond-concentrated radial centers [0.9, 3.4]
    [8.0, 4.0, 5.5, 0.20, 0.40, 0.9, 3.4],
    [8.0, 5.0, 5.0, 0.20, 0.30, 0.9, 3.4],
    [8.0, 5.0, 4.5, 0.20, 0.40, 0.9, 3.4],
    # short cutoff with bond-concentrated centers
    [8.0, 5.0, 3.4, 0.20, 0.25, 0.9, 2.8],
]


def elem_counts(z_flat, offsets):
    n_mols = len(offsets) - 1
    mol_idx = np.repeat(np.arange(n_mols, dtype=np.int64), np.diff(offsets))
    E = np.zeros((n_mols, len(ELEMENTS)), dtype=np.float64)
    for j, zv in enumerate(ELEMENTS):
        E[:, j] = np.bincount(mol_idx, weights=(z_flat == zv).astype(np.float64), minlength=n_mols)
    return E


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
    models_cfg = cfg.get("models", DEFAULT_MODELS)

    d = np.load(args.train_data, allow_pickle=False)
    z_flat = np.ascontiguousarray(d["z_flat"], dtype=np.int16)
    pos_flat = np.ascontiguousarray(d["pos_flat"], dtype=np.float64)
    offsets = np.ascontiguousarray(d["offsets"], dtype=np.int64)
    y = np.ascontiguousarray(d["y_u0_ev"], dtype=np.float64)

    E = elem_counts(z_flat, offsets)
    atom_coef, *_ = np.linalg.lstsq(E, y, rcond=None)
    y_res = y - E @ atom_coef
    ym = float(y_res.mean())
    yc = y_res - ym

    save_arrays = {}
    meta = np.zeros((len(models_cfg), 7), dtype=np.float64)
    n_rows = float(len(y))

    for k, row in enumerate(models_cfg):
        n_rad = int(row[0])
        l_max = int(row[1])
        rc = float(row[2])
        sigma_r = float(row[3])
        alpha = float(row[4])
        r_min = float(row[5])
        r_max = float(row[6])
        meta[k] = [n_rad, l_max, rc, sigma_r, alpha, r_min, r_max]
        centers = np.linspace(r_min, r_max, n_rad).astype(np.float64)
        n0, nm = make_norms(l_max)
        X = mol_ace_features(z_flat, pos_flat, offsets, centers, sigma_r, rc, l_max, n0, nm)
        mu = X.mean(axis=0)
        X -= mu
        var = np.einsum("ij,ij->j", X, X) / n_rows
        sd = np.sqrt(np.maximum(var, 0.0))
        med_sd = float(np.median(sd[sd > 1e-12])) if np.any(sd > 1e-12) else 1.0
        sd_s = np.maximum(sd, 1e-3 * med_sd)
        X /= sd_s
        A = X.T @ X
        b = X.T @ yc
        del X
        A.flat[::A.shape[0] + 1] += alpha
        cf = cho_factor(A, lower=True, overwrite_a=True, check_finite=False)
        w = cho_solve(cf, b, check_finite=False)
        save_arrays[f"w{k}"] = np.asarray(w, dtype=np.float64)
        save_arrays[f"mu{k}"] = np.asarray(mu, dtype=np.float64)
        save_arrays[f"sd{k}"] = np.asarray(sd_s, dtype=np.float64)
        del A

    save_arrays["meta"] = meta
    save_arrays["atom_coef"] = np.asarray(atom_coef, dtype=np.float64)
    save_arrays["ym"] = np.array(ym, dtype=np.float64)
    save_arrays["n_models"] = np.array(len(models_cfg), dtype=np.int64)
    save_arrays["r_lo"] = np.array(float(y_res.min()) - 0.5, dtype=np.float64)
    save_arrays["r_hi"] = np.array(float(y_res.max()) + 0.5, dtype=np.float64)

    art = Path(args.output) / "artifact"
    art.mkdir(parents=True, exist_ok=True)
    np.savez(art / "model.npz", **save_arrays)


if __name__ == "__main__":
    main()
