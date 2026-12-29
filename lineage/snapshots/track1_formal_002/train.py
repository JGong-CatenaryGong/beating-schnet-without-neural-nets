"""Train sparse additive atomic Gaussian kernel ridge model (compact local v2 basis)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import scipy.linalg as la

from scipy.linalg.lapack import dpotrf, dpotrs

from model_core import (
    DEFAULT_PARAMS,
    default_basis,
    basis_args,
    desc_chunk,
    element_counts,
    accumulate_gram,
)


def load_flat(path):
    d = np.load(path, allow_pickle=False)
    return (
        np.asarray(d["z_flat"], dtype=np.int16),
        np.asarray(d["pos_flat"], dtype=np.float64),
        np.asarray(d["offsets"], dtype=np.int64),
        np.asarray(d["y_u0_ev"], dtype=np.float64),
    )


def select_landmarks(z, p, off, b, m_targets, pool_size, rng):
    n_tr = len(off) - 1
    args_b = basis_args(b)
    pool_idx = rng.choice(n_tr, min(pool_size, n_tr), replace=False)
    lens = off[pool_idx + 1] - off[pool_idx]
    op = np.zeros(len(pool_idx) + 1, dtype=np.int64)
    op[1:] = np.cumsum(lens)
    zp = np.concatenate([z[off[i]:off[i + 1]] for i in pool_idx])
    pp = np.concatenate([p[off[i]:off[i + 1]] for i in pool_idx])
    Apool, azp = desc_chunk(zp, pp, op, *args_b)
    lm_list = []
    for e in range(4):
        idx = np.nonzero(azp == e)[0]
        sel = rng.choice(idx, min(m_targets[e], len(idx)), replace=False)
        lm_list.append(np.ascontiguousarray(Apool[sel], dtype=np.float64))
    del Apool

    f_mols = np.unique(np.searchsorted(off, np.nonzero(z == 9)[0], side="right") - 1)
    f_descs = []
    for s0 in range(0, len(f_mols), 1000):
        sub = f_mols[s0:s0 + 1000]
        fl = off[sub + 1] - off[sub]
        fo = np.zeros(len(sub) + 1, dtype=np.int64)
        fo[1:] = np.cumsum(fl)
        fz = np.concatenate([z[off[m]:off[m + 1]] for m in sub])
        fp = np.concatenate([p[off[m]:off[m + 1]] for m in sub])
        Af, azf = desc_chunk(fz, fp, fo, *args_b)
        f_descs.append(Af[azf == 4])
    if f_descs:
        F_all = np.vstack(f_descs)
        sel_f = rng.choice(len(F_all), min(m_targets[4], len(F_all)), replace=False)
        lm_list.append(np.ascontiguousarray(F_all[sel_f], dtype=np.float64))
        del F_all, f_descs
    else:
        lm_list.append(np.zeros((1, lm_list[0].shape[1]), dtype=np.float64))
    return lm_list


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
    hp = dict(DEFAULT_PARAMS)
    hp.update(cfg)

    b = default_basis()
    z, p, off, y = load_flat(args.train_data)
    n_train = len(off) - 1

    E = element_counts(z, off)
    atom_coef, *_ = np.linalg.lstsq(E, y, rcond=None)
    res = y - E @ atom_coef
    res_mean = float(res.mean())
    res_c = res - res_mean

    rng_lm = np.random.default_rng(int(args.seed) + 202612)
    m_targets = [int(hp["m_h"]), int(hp["m_c"]), int(hp["m_n"]), int(hp["m_o"]), int(hp["m_f"])]
    lm_list = select_landmarks(z, p, off, b, m_targets, int(hp["pool_size"]), rng_lm)
    M_per_e = [c.shape[0] for c in lm_list]
    M_tot = sum(M_per_e)

    med_l2 = np.zeros(5, dtype=np.float64)
    for e in range(5):
        C = lm_list[e][:min(400, len(lm_list[e]))]
        d2 = np.sum(C * C, 1)[:, None] + np.sum(C * C, 1)[None, :] - 2.0 * (C @ C.T)
        nz = d2[d2 > 1e-12]
        med_l2[e] = float(np.sqrt(np.median(nz))) if len(nz) else 1.0
        if not np.isfinite(med_l2[e]) or med_l2[e] < 1e-3:
            med_l2[e] = 1.0
    sig_e = med_l2 * float(hp["mult"])

    gram_chunk = int(hp.get("gram_chunk", 2048))
    reg0 = float(hp["reg"])
    lam_ladder = [reg0, reg0 * 2.0, reg0 * 5.0, reg0 * 20.0, reg0 * 100.0, 1e-4, 1e-3]
    w = None
    reg_used = reg0
    for attempt, lam in enumerate(lam_ladder):
        # Recompute G cleanly on retry because failed Cholesky partially overwrites it.
        G, bvec = accumulate_gram(z, p, off, lm_list, sig_e, b, res_c, chunk=gram_chunk)
        G.flat[::M_tot + 1] += lam
        G_f = np.asfortranarray(G)
        del G
        C, info = dpotrf(G_f, lower=1, clean=0, overwrite_a=1)
        if info == 0:
            b_col = np.asfortranarray(bvec.reshape(-1, 1))
            del bvec
            x, info2 = dpotrs(C, b_col, lower=1, overwrite_b=0)
            if info2 == 0:
                w = np.asarray(x[:, 0], dtype=np.float64)
                reg_used = lam
                break
    if w is None:
        raise RuntimeError("Cholesky ridge solve failed for all regularization levels")

    lm_flat = np.vstack(lm_list)
    out_dir = Path(args.output)
    art = out_dir / "artifact"
    art.mkdir(parents=True, exist_ok=True)
    np.savez(
        art / "model.npz",
        w=np.asarray(w, dtype=np.float64),
        atom_coef=np.asarray(atom_coef, dtype=np.float64),
        res_mean=np.array(res_mean, dtype=np.float64),
        sig_e=np.asarray(sig_e, dtype=np.float64),
        lm_flat=np.asarray(lm_flat, dtype=np.float64),
        lm_counts=np.asarray(M_per_e, dtype=np.int64),
        reg_used=np.array(reg_used, dtype=np.float64),
        **b,
    )
    (out_dir / "train_summary.json").write_text(json.dumps({
        "n_train": n_train, "M_tot": M_tot, "reg_used": reg_used, "mult": float(hp["mult"]),
    }))


if __name__ == "__main__":
    main()
