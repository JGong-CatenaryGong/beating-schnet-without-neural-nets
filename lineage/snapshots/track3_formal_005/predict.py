"""Predict script: joint local-atomic + global-molecular kernel ridge (track3, cand_005)."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from model_lib import (
    z_to_eidx, build_dual_features, composition_from_e,
    build_global_basis, global_descriptors_all, compute_global_kernel_features,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    with np.load(Path(args.artifact) / "model.npz", allow_pickle=False) as m:
        w_l = m["w_l"].astype(np.float64)
        w_g = m["w_g"].astype(np.float64)
        c_atom = m["c_atom"].astype(np.float64)
        offset_const = float(m["offset_const"])
        den_sharp = [float(x) for x in m["den_sharp"]]
        den_med = [float(x) for x in m["den_med"]]
        den_g1 = float(m["den_g1"])
        den_g2 = float(m["den_g2"])
        g_scale = m["g_scale"].astype(np.float64)
        C_g = m["centers_g"].astype(np.float64)
        scales = [m["scales"][z].astype(np.float64) for z in range(5)]
        centers = [m[f"centers_{z}"].astype(np.float64) for z in range(5)]
        basis = (
            m["mu_r2"].astype(np.float64), m["inv_sr2"].astype(np.float64), float(m["rcut2"]),
            m["mu_r3"].astype(np.float64), m["inv_sr3"].astype(np.float64),
            m["pp"].astype(np.int64), m["pq"].astype(np.int64),
            m["mu_th3"].astype(np.float64), m["inv_sth3"].astype(np.float64), float(m["rcut3"]),
        )
        chunk_mols = int(m["chunk_mols"])

    with np.load(args.input, allow_pickle=False) as d:
        zf = np.asarray(d["z_flat"], dtype=np.int64)
        pf = np.asarray(d["pos_flat"], dtype=np.float64)
        off = np.asarray(d["offsets"], dtype=np.int64)

    n_mol = len(off) - 1
    e_flat = z_to_eidx(zf)
    gbasis = build_global_basis()
    g_all = global_descriptors_all(e_flat, pf, off, gbasis)
    g_all *= g_scale[None, :]
    P_g_all = compute_global_kernel_features(g_all, C_g, den_g1, den_g2)
    del g_all

    preds = np.empty(n_mol, dtype=np.float64)
    for m0 in range(0, n_mol, chunk_mols):
        m1 = min(n_mol, m0 + chunk_mols)
        a0, a1 = int(off[m0]), int(off[m1])
        sub_off = off[m0:m1 + 1] - a0
        e_sub = e_flat[a0:a1]
        p_sub = pf[a0:a1]
        P_l = build_dual_features(
            e_sub, p_sub, sub_off, basis, scales, centers, den_sharp, den_med,
            chunk_mols=m1 - m0,
        )
        E_chunk = composition_from_e(e_sub, sub_off)
        preds[m0:m1] = P_l @ w_l + P_g_all[m0:m1] @ w_g + E_chunk @ c_atom + offset_const

    np.save(args.output, np.asarray(preds, dtype=np.float64))


if __name__ == "__main__":
    main()
