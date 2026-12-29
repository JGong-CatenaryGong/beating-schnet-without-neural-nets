"""Train variance-filtered Huber-IRLS multi-scale linear ACE ensemble (float64)."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from ace_core import make_norms, mol_ace_features, mol_ace_compact

ELEMENTS = (1, 6, 7, 8, 9)

DEFAULT_MODELS = [
    # [n_rad, l_max, rc, sigma_r, alpha, sd_threshold]
    [8.0, 4.0, 4.5, 0.20, 0.1, 0.15],
    [8.0, 5.0, 4.5, 0.20, 0.1, 0.15],
    [8.0, 5.0, 3.8, 0.20, 0.1, 0.15],
    [9.0, 4.0, 4.2, 0.20, 0.1, 0.15],
    [8.0, 4.0, 5.5, 0.22, 0.1, 0.15],
    [8.0, 4.0, 3.2, 0.20, 0.1, 0.15],
    [9.0, 5.0, 4.4, 0.20, 0.1, 0.18],
    [10.0, 4.0, 4.5, 0.18, 0.1, 0.18],
    [8.0, 5.0, 5.0, 0.20, 0.1, 0.15],
    [8.0, 4.0, 3.5, 0.22, 0.1, 0.15],
]

HUBER_DELTA = 0.05
N_IRLS = 2
PILOT_MOLS = 16384


def elem_counts(z_flat, offsets):
    n_mols = len(offsets) - 1
    mol_idx = np.repeat(np.arange(n_mols, dtype=np.int64), np.diff(offsets))
    E = np.zeros((n_mols, len(ELEMENTS)), dtype=np.float64)
    for j, zv in enumerate(ELEMENTS):
        E[:, j] = np.bincount(mol_idx, weights=(z_flat == zv).astype(np.float64), minlength=n_mols)
    return E


def full_dim(n_rad, l_max):
    n_ch = 5 * n_rad
    p_dim = (n_ch * (n_ch + 1) // 2) * (l_max + 1)
    return 5 * p_dim + 25 * n_rad


def weighted_gram_accum(X, sw, alpha, A, G, Xw):
    n, D = X.shape
    A[:] = 0.0
    ss = np.sqrt(sw)
    blk = Xw.shape[0]
    for r0 in range(0, n, blk):
        r1 = min(n, r0 + blk)
        np.multiply(X[r0:r1], ss[r0:r1, None], out=Xw[:r1 - r0])
        np.dot(Xw[:r1 - r0].T, Xw[:r1 - r0], out=G)
        A += G
    A.flat[::D + 1] += alpha
    return A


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
    delta = float(cfg.get("huber_delta", HUBER_DELTA))
    n_irls = int(cfg.get("n_irls", N_IRLS))
    pilot_mols = int(cfg.get("pilot_mols", PILOT_MOLS))

    d = np.load(args.train_data, allow_pickle=False)
    z_flat = np.ascontiguousarray(d["z_flat"], dtype=np.int16)
    pos_flat = np.ascontiguousarray(d["pos_flat"], dtype=np.float64)
    offsets = np.ascontiguousarray(d["offsets"], dtype=np.int64)
    y = np.ascontiguousarray(d["y_u0_ev"], dtype=np.float64)

    n_rows = len(y)
    E = elem_counts(z_flat, offsets)
    atom_coef, *_ = np.linalg.lstsq(E, y, rcond=None)
    y_res = y - E @ atom_coef
    ym = float(y_res.mean())
    yc = y_res - ym

    npil = min(pilot_mols, n_rows)
    off_p = offsets[:npil + 1] - offsets[0]
    zp = z_flat[offsets[0]:offsets[npil]]
    pp = pos_flat[offsets[0]:offsets[npil]]

    save_arrays = {}
    meta = np.zeros((len(models_cfg), 5), dtype=np.float64)

    for k, row in enumerate(models_cfg):
        n_rad = int(row[0])
        l_max = int(row[1])
        rc = float(row[2])
        sigma_r = float(row[3])
        alpha = float(row[4])
        th = float(row[5])
        meta[k] = [n_rad, l_max, rc, sigma_r, alpha]
        centers = np.linspace(0.7, rc - 0.6, n_rad).astype(np.float64)
        n0, nm = make_norms(l_max)
        D_full = full_dim(n_rad, l_max)

        # Pilot relative-sd mask from a deterministic slice of train data only
        Xp = mol_ace_features(zp, pp, off_p, centers, sigma_r, rc, l_max, n0, nm)
        Xp -= Xp.mean(axis=0)
        sdp = np.sqrt(np.maximum(np.einsum("ij,ij->j", Xp, Xp) / float(npil), 0.0))
        pos_sd = sdp[sdp > 1e-12]
        med_sd_p = float(np.median(pos_sd)) if len(pos_sd) else 1.0
        del Xp
        keep_idx = np.flatnonzero(sdp > th * med_sd_p).astype(np.int64)
        Dk = len(keep_idx)
        col_map = np.full(D_full, -1, dtype=np.int64)
        col_map[keep_idx] = np.arange(Dk, dtype=np.int64)
        del sdp

        # Compact standardized train features written directly by Numba
        Xs = mol_ace_compact(z_flat, pos_flat, offsets, centers, sigma_r, rc, l_max, n0, nm, col_map, Dk)
        mu = Xs.mean(axis=0)
        Xs -= mu
        sd = np.sqrt(np.maximum(np.einsum("ij,ij->j", Xs, Xs) / float(n_rows), 0.0))
        sd = np.maximum(sd, 1e-12)
        Xs /= sd

        A = Xs.T @ Xs
        b = Xs.T @ yc
        A.flat[::Dk + 1] += alpha
        w = cho_solve(cho_factor(A, lower=True, overwrite_a=True, check_finite=False), b, check_finite=False)
        del b

        if n_irls > 0:
            G = np.empty((Dk, Dk), dtype=np.float64)
            Xw = np.empty((8192, Dk), dtype=np.float64)
            for _ in range(n_irls):
                res = yc - Xs @ w
                sw = np.minimum(1.0, delta / np.maximum(np.abs(res), 1e-12))
                weighted_gram_accum(Xs, sw, alpha, A, G, Xw)
                bw = Xs.T @ (sw * yc)
                w = cho_solve(cho_factor(A, lower=True, overwrite_a=True, check_finite=False), bw, check_finite=False)
                del sw, bw, res
            del G, Xw

        # Fold standardization into compact linear weights: Z@w = X_raw @ wk + bias
        wk = w / sd
        bias_k = ym - float(np.dot(mu / sd, w))

        save_arrays[f"w{k}"] = np.asarray(wk, dtype=np.float64)
        save_arrays[f"col_map{k}"] = col_map
        save_arrays[f"bias{k}"] = np.array(bias_k, dtype=np.float64)
        save_arrays[f"dk{k}"] = np.array(Dk, dtype=np.int64)
        del Xs, A, w, mu, sd, wk, col_map

    save_arrays["meta"] = meta
    save_arrays["atom_coef"] = np.asarray(atom_coef, dtype=np.float64)
    save_arrays["n_models"] = np.array(len(models_cfg), dtype=np.int64)
    save_arrays["r_lo"] = np.array(float(y_res.min()) - 0.5, dtype=np.float64)
    save_arrays["r_hi"] = np.array(float(y_res.max()) + 0.5, dtype=np.float64)
    save_arrays["mean_w"] = np.array(float(cfg.get("mean_w", 0.25)), dtype=np.float64)

    art = Path(args.output) / "artifact"
    art.mkdir(parents=True, exist_ok=True)
    np.savez(art / "model.npz", **save_arrays)


if __name__ == "__main__":
    main()
