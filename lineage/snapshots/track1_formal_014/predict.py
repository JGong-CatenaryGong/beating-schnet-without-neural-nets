"""Predict QM9 U0 from PCA atomic Gaussian kernel + Gp linear + three-view global RBF kernel branches."""
from __future__ import annotations

import os
os.environ["OPENBLAS_THREAD_TIMEOUT"] = "0"

import argparse
from pathlib import Path

import numpy as np

from model_core import (
    default_basis,
    element_counts,
    phi_from_raw_chunk,
)
from gp_features import global_pair_feats, global_angle_feats, global_torsion_feats, rbf_global_feats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    m = np.load(Path(args.artifact) / "model.npz", allow_pickle=False)
    b = default_basis()
    for k in list(b.keys()):
        if k in m.files:
            v = m[k]
            b[k] = v.astype(np.float64) if v.ndim > 0 else np.float64(v)

    models = []
    lm_list = []
    for e in range(5):
        models.append((
            np.asarray(m[f"mu_r_{e}"], dtype=np.float64),
            np.asarray(m[f"Vr_{e}"], dtype=np.float64),
            np.asarray(m[f"mu_a_{e}"], dtype=np.float64),
            np.asarray(m[f"Va_{e}"], dtype=np.float64),
        ))
        lm_list.append(np.asarray(m[f"lm_{e}"], dtype=np.float64))
    CT = [np.ascontiguousarray(c.T) for c in lm_list]
    c2 = [np.sum(c * c, axis=1) for c in lm_list]
    sig_e = np.asarray(m["sig_e"], dtype=np.float64)
    inv2s = [-0.5 / (float(s) ** 2) for s in sig_e]
    w_full = np.asarray(m["w"], dtype=np.float64)
    M_k = int(sum(np.asarray(m["M_per"], dtype=np.int64)))
    gp_centers = np.asarray(m["gp_centers"], dtype=np.float64)
    D_g = len(gp_centers) * 15 + 15
    M_A = M_k + D_g
    w_A = w_full[:M_A]
    w_B = w_full[M_A:]
    w_k = w_A[:M_k]
    w_gp = w_A[M_k:]
    gp_sigma = np.float64(m["gp_sigma"])
    gp_rc = np.float64(m["gp_rc"])
    gp_rms = np.asarray(m["gp_rms"], dtype=np.float64)
    Cglob_A = np.asarray(m["Cglob_A"], dtype=np.float64)
    sig_gA = float(m["sig_gA"])
    ga_centers = np.asarray(m["ga_centers"], dtype=np.float64)
    ga_sig = np.float64(m["ga_sig"])
    ga_rc = np.float64(m["ga_rc"])
    ga_rms = np.asarray(m["ga_rms"], dtype=np.float64)
    Cglob_B = np.asarray(m["Cglob_B"], dtype=np.float64)
    sig_gB = float(m["sig_gB"])
    gt_rms = np.asarray(m["gt_rms"], dtype=np.float64)
    Cglob_C = np.asarray(m["Cglob_C"], dtype=np.float64)
    sig_gC = float(m["sig_gC"])
    atom_coef = np.asarray(m["atom_coef"], dtype=np.float64)
    res_mean = float(m["res_mean"])
    nA, nB = len(Cglob_A), len(Cglob_B)

    d = np.load(args.input, allow_pickle=False)
    z = np.asarray(d["z_flat"], dtype=np.int16)
    p = np.asarray(d["pos_flat"], dtype=np.float64)
    off = np.asarray(d["offsets"], dtype=np.int64)
    n_mol = len(off) - 1
    preds = np.empty(n_mol, dtype=np.float64)
    E = element_counts(z, off)
    base = E @ atom_coef + res_mean

    chunk = 1024
    for s0 in range(0, n_mol, chunk):
        s1 = min(n_mol, s0 + chunk)
        o_s = off[s0:s1 + 1] - off[s0]
        z_c = z[off[s0]:off[s1]]
        p_c = p[off[s0]:off[s1]]
        Phi = phi_from_raw_chunk(z_c, p_c, o_s, models, b, lm_list, CT, c2, inv2s)
        Gb = global_pair_feats(z_c, p_c, o_s, gp_centers, gp_sigma, gp_rc) / gp_rms
        Gab = global_angle_feats(z_c, p_c, o_s, ga_centers, ga_sig, ga_rc) / ga_rms
        Gtb = global_torsion_feats(z_c, p_c, o_s) / gt_rms
        PgA = rbf_global_feats(Gb, Cglob_A, sig_gA)
        PgB = rbf_global_feats(np.hstack([Gb, Gab]), Cglob_B, sig_gB)
        PgC = rbf_global_feats(np.hstack([Gab, Gtb]), Cglob_C, sig_gC)
        preds[s0:s1] = Phi @ w_k + Gb @ w_gp + PgA @ w_B[:nA] + PgB @ w_B[nA:nA + nB] + PgC @ w_B[nA + nB:]

    out = np.asarray(base + preds, dtype=np.float64).reshape(-1)
    np.save(args.output, out)


if __name__ == "__main__":
    main()
