"""Predict U0 with OF-heavy multi-basis torsion + Top-K ACE ensemble (float64)."""
import argparse
from pathlib import Path

import numpy as np

from ace_core import make_norms, mol_ace_compact
import torsion_base as tb
import torsion_rich as tr
import torsion_outer as to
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
    dka_arr = m["dka"]
    kind_arr = m["kind_arr"]
    kt_arr = m["kt_arr"]
    tor_modes = m["tor_modes_arr"]
    atom_coef = m["atom_coef"]
    r_lo = float(m["r_lo"])
    r_hi = float(m["r_hi"])
    mean_w = float(m["mean_w"]) if "mean_w" in m.files else 0.85

    d = np.load(args.input, allow_pickle=False)
    z_flat = np.ascontiguousarray(d["z_flat"], dtype=np.int16)
    pos_flat = np.ascontiguousarray(d["pos_flat"], dtype=np.float64)
    offsets = np.ascontiguousarray(d["offsets"], dtype=np.int64)
    n_mols = len(offsets) - 1

    tor_cache = {}
    P = np.empty((n_models, n_mols), dtype=np.float64)
    for k in range(n_models):
        n_rad = int(meta[k, 0])
        l_max = int(meta[k, 1])
        rc = float(meta[k, 2])
        sigma_r = float(meta[k, 3])
        centers = np.linspace(0.7, rc - 0.6, n_rad).astype(np.float64)
        n0, nm = make_norms(l_max)
        kt = int(kt_arr[k])
        kind = int(kind_arr[k])
        if kind not in tor_cache:
            bkind = int(tor_modes[kind][0])
            rc_c, rc_n, flat_c, flat_n = [float(v) for v in tor_modes[kind][1:5]]
            if bkind == 2:
                tor_cache[kind] = to.mol_torsion_outer(z_flat, pos_flat, offsets, m[f"cm_t{k}"], kt, rc_c, rc_n, flat_c, flat_n)
            elif bkind == 1:
                tor_cache[kind] = tr.mol_torsion_rich(z_flat, pos_flat, offsets, m[f"cm_t{k}"], kt, rc_c, rc_n, flat_c, flat_n)
            else:
                tor_cache[kind] = tb.mol_torsion_compact(z_flat, pos_flat, offsets, m[f"cm_t{k}"], kt, rc_c, rc_n)
        Xt = tor_cache[kind]
        dka = int(dka_arr[k])
        Xa = mol_ace_compact(z_flat, pos_flat, offsets, centers, sigma_r, rc, l_max, n0, nm, m[f"cm_a{k}"], dka)
        rk = Xa @ m[f"wa{k}"] + Xt @ m[f"wt{k}"] + float(m[f"bias{k}"])
        P[k, :] = np.clip(rk, r_lo, r_hi)
        del Xa

    tor_cache.clear()
    mean_p = P.mean(axis=0)
    if n_models >= 4:
        trim_p = np.sort(P, axis=0)[1:-1].mean(axis=0)
    else:
        trim_p = mean_p
    acc = mean_w * mean_p + (1.0 - mean_w) * trim_p
    E = elem_counts(z_flat, offsets)
    preds = acc + E @ atom_coef
    np.save(args.output, np.asarray(preds, dtype=np.float64).reshape(-1))


if __name__ == "__main__":
    main()
