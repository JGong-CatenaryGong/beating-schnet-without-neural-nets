"""Predict QM9 U0 using saved sparse atomic kernel model (geometry-only input)."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from model_core import predict_atomic_residual, element_counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    m = np.load(Path(args.artifact) / "model.npz", allow_pickle=False)
    b = {
        "rad_c": np.asarray(m["rad_c"], dtype=np.float64),
        "rad_sig": np.float64(m["rad_sig"]),
        "rmin_c": np.asarray(m["rmin_c"], dtype=np.float64),
        "rmin_sig": np.float64(m["rmin_sig"]),
        "rmax_c": np.asarray(m["rmax_c"], dtype=np.float64),
        "rmax_sig": np.float64(m["rmax_sig"]),
        "cos_c": np.asarray(m["cos_c"], dtype=np.float64),
        "cos_sig": np.float64(m["cos_sig"]),
        "rc_rad": np.float64(m["rc_rad"]),
        "rc_ang": np.float64(m["rc_ang"]),
    }
    sig_e = np.asarray(m["sig_e"], dtype=np.float64)
    lm_counts = np.asarray(m["lm_counts"], dtype=np.int64)
    lm_flat = np.asarray(m["lm_flat"], dtype=np.float64)
    lm_list = []
    pos = 0
    for cnt in lm_counts.tolist():
        lm_list.append(np.ascontiguousarray(lm_flat[pos:pos + cnt]))
        pos += cnt

    d = np.load(args.input, allow_pickle=False)
    z = np.asarray(d["z_flat"], dtype=np.int16)
    p = np.asarray(d["pos_flat"], dtype=np.float64)
    off = np.asarray(d["offsets"], dtype=np.int64)

    w = np.asarray(m["w"], dtype=np.float64)
    res_pred = predict_atomic_residual(z, p, off, lm_list, sig_e, w, b, chunk=1024) + float(m["res_mean"])
    E = element_counts(z, off)
    preds = res_pred + E @ np.asarray(m["atom_coef"], dtype=np.float64)
    preds = np.asarray(preds, dtype=np.float64).reshape(-1)
    np.save(args.output, preds)


if __name__ == "__main__":
    main()
