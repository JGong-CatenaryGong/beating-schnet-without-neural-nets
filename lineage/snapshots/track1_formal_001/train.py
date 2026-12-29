"""Train sparse additive atomic Gaussian kernel ridge model on QM9 U0."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import scipy.linalg as la

from model_core import (
    DEFAULT_PARAMS,
    default_basis,
    basis_args,
    desc_chunk,
    element_counts,
    build_phi,
)


def load_flat(path):
    d = np.load(path, allow_pickle=False)
    return (
        np.asarray(d["z_flat"], dtype=np.int16),
        np.asarray(d["pos_flat"], dtype=np.float64),
        np.asarray(d["offsets"], dtype=np.int64),
        np.asarray(d["y_u0_ev"], dtype=np.float64),
    )


def slice_flat(z, p, off, indices):
    lens = off[indices + 1] - off[indices]
    new_off = np.zeros(len(indices) + 1, dtype=np.int64)
    new_off[1:] = np.cumsum(lens)
    zs = np.concatenate([z[off[i]:off[i + 1]] for i in indices])
    ps = np.concatenate([p[off[i]:off[i + 1]] for i in indices])
    return zs, ps, new_off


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
    seed = int(args.seed) + 202612
    rng = np.random.default_rng(seed)

    # Atomic reference energies fitted from training labels only
    E = element_counts(z, off)
    atom_coef, *_ = np.linalg.lstsq(E, y, rcond=None)
    res = y - E @ atom_coef
    res_mean = float(res.mean())
    res_c = res - res_mean

    # Landmark selection: random pool for H,C,N,O and dedicated F-containing pool for F
    pool_n = min(int(hp["pool_size"]), n_train)
    pool_idx = rng.choice(n_train, pool_n, replace=False)
    zp, pp, op = slice_flat(z, p, off, pool_idx)
    args_b = basis_args(b)
    Apool, azp = desc_chunk(zp, pp, op, *args_b)

    m_targets = [int(hp["m_h"]), int(hp["m_c"]), int(hp["m_n"]), int(hp["m_o"]), int(hp["m_f"])]
    lm_list = []
    for e in range(4):
        idx = np.nonzero(azp == e)[0]
        m_e = min(m_targets[e], len(idx))
        sel = rng.choice(idx, m_e, replace=False)
        lm_list.append(np.ascontiguousarray(Apool[sel], dtype=np.float64))
    del Apool

    f_pos = np.nonzero(z == 9)[0]
    f_mols = np.unique(np.searchsorted(off, f_pos, side="right") - 1) if len(f_pos) else np.zeros(0, dtype=np.int64)
    f_descs = []
    for s0 in range(0, len(f_mols), 1000):
        sub_m = f_mols[s0:s0 + 1000]
        lens = off[sub_m + 1] - off[sub_m]
        so = np.zeros(len(sub_m) + 1, dtype=np.int64)
        so[1:] = np.cumsum(lens)
        sz = np.concatenate([z[off[m]:off[m + 1]] for m in sub_m])
        sp_ = np.concatenate([p[off[m]:off[m + 1]] for m in sub_m])
        Af, azf = desc_chunk(sz, sp_, so, *args_b)
        f_descs.append(Af[azf == 4])
    if f_descs:
        F_all = np.vstack(f_descs)
        sel_f = rng.choice(len(F_all), min(m_targets[4], len(F_all)), replace=False)
        lm_list.append(np.ascontiguousarray(F_all[sel_f], dtype=np.float64))
        del F_all, f_descs
    else:
        # Degenerate fallback: zero landmark of dimension matching others
        lm_list.append(np.zeros((1, lm_list[0].shape[1]), dtype=np.float64))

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

    chunk = int(hp["chunk"])
    Phi = build_phi(z, p, off, lm_list, sig_e, b, chunk=chunk)
    G = Phi.T @ Phi
    bvec = Phi.T @ res_c
    del Phi

    reg0 = float(hp["reg"])
    w = None
    reg_used = reg0
    for lam in [reg0, reg0 * 2.0, reg0 * 10.0, reg0 * 100.0, 1e-3, 1e-2]:
        try:
            A = G + lam * np.eye(M_tot, dtype=np.float64)
            c_fac = la.cho_factor(A, lower=True, check_finite=False)
            w = la.cho_solve(c_fac, bvec, check_finite=False)
            reg_used = lam
            break
        except la.LinAlgError:
            continue
    if w is None:
        w = np.linalg.lstsq(G + reg0 * np.eye(M_tot), bvec, rcond=1e-10)[0]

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
