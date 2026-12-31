"""Predict QM9 U0 from PCA atomic Gaussian kernel + Gp linear + multi-view global RBF kernel branches."""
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
from topo_features import topo_pair_feats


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
    gp_sqrt = np.sqrt(gp_rms)
    Cglob_V3 = np.asarray(m["Cglob_V3"], dtype=np.float64)
    sig_gV3 = float(m["sig_gV3"])
    ga_centers = np.asarray(m["ga_centers"], dtype=np.float64)
    ga_sig = np.float64(m["ga_sig"])
    ga_rc = np.float64(m["ga_rc"])
    ga_rms = np.asarray(m["ga_rms"], dtype=np.float64)
    gt_rms = np.asarray(m["gt_rms"], dtype=np.float64)
    Cglob_C = np.asarray(m["Cglob_C"], dtype=np.float64)
    sig_gC = float(m["sig_gC"])
    gtopo_rms = np.asarray(m["gtopo_rms"], dtype=np.float64)
    Cglob_E = np.asarray(m["Cglob_E"], dtype=np.float64)
    sig_gE = float(m["sig_gE"])
    Cglob_F1 = np.asarray(m["Cglob_F1"], dtype=np.float64)
    sig_gF1 = float(m["sig_gF1"])
    Cglob_V4 = np.asarray(m["Cglob_V4"], dtype=np.float64)
    sig_gV4 = float(m["sig_gV4"])
    gtopo_sqrt = np.sqrt(gtopo_rms)
    atom_coef = np.asarray(m["atom_coef"], dtype=np.float64)
    res_mean = float(m["res_mean"])
    res_clip_lo = float(m["res_clip_lo"]) if "res_clip_lo" in m.files else -1e30
    res_clip_hi = float(m["res_clip_hi"]) if "res_clip_hi" in m.files else 1e30
    nV3 = len(Cglob_V3)
    nC = len(Cglob_C)
    nE = len(Cglob_E)
    nF1 = len(Cglob_F1)
    oC = nV3
    oE = oC + nC
    oF1 = oE + nE
    oV4 = oF1 + nF1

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
        Gb_raw = global_pair_feats(z_c, p_c, o_s, gp_centers, gp_sigma, gp_rc)
        Gb_sqrt = Gb_raw / gp_sqrt
        Gab = global_angle_feats(z_c, p_c, o_s, ga_centers, ga_sig, ga_rc) / ga_rms
        Gtb = global_torsion_feats(z_c, p_c, o_s) / gt_rms
        Gtpo_raw = topo_pair_feats(z_c, p_c, o_s)
        Gtpob = Gtpo_raw / gtopo_rms
        Gtpob_sqrt = Gtpo_raw / gtopo_sqrt
        PgV3 = rbf_global_feats(Gb_sqrt, Cglob_V3, sig_gV3)
        PgC = rbf_global_feats(np.hstack([Gab, Gtb]), Cglob_C, sig_gC)
        PgE = rbf_global_feats(Gtpob, Cglob_E, sig_gE)
        PgF1 = rbf_global_feats(Gb_raw, Cglob_F1, sig_gF1)
        PgV4 = rbf_global_feats(Gtpob_sqrt, Cglob_V4, sig_gV4)
        preds[s0:s1] = (Phi @ w_k + (Gb_raw / gp_rms) @ w_gp
                        + PgV3 @ w_B[:oC] + PgC @ w_B[oC:oE] + PgE @ w_B[oE:oF1]
                        + PgF1 @ w_B[oF1:oV4] + PgV4 @ w_B[oV4:])
        np.clip(preds[s0:s1], res_clip_lo, res_clip_hi, out=preds[s0:s1])

    out = np.asarray(base + preds, dtype=np.float64).reshape(-1)
    np.save(args.output, out)


if __name__ == "__main__":
    main()
