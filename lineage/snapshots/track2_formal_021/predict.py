"""Predict U0 with multi-torsion block models + Top-K ACE ensemble (float64)."""
import argparse
from pathlib import Path

import numpy as np

from ace_core import make_norms, mol_ace_compact
import torsion_base as tb
import torsion_rich as tr
import torsion_outer as to
import torsion_shell as ts
import improper_core as imc
import torsion_bo as tbo
import torsion_ring as trg
import torsion_ring2 as trg2
from train import elem_counts


def _tor_compute(bkind, z_flat, pos_flat, offsets, cm, kt, rc_c, rc_n, flat_c, flat_n):
    if bkind in (7, 8, 9):
        return trg2.mol_torsion_ring2(z_flat, pos_flat, offsets, cm, kt, bkind - 7, rc_c, rc_n, flat_c, flat_n)
    if bkind == 6:
        return trg.mol_torsion_ring(z_flat, pos_flat, offsets, cm, kt, rc_c, rc_n, flat_c, flat_n)
    if bkind == 5:
        return tbo.mol_torsion_bo(z_flat, pos_flat, offsets, cm, kt, rc_c, rc_n, flat_c, flat_n)
    if bkind == 4:
        return imc.mol_improper(z_flat, pos_flat, offsets, cm, kt, rc_c, rc_n)
    if bkind == 3:
        return ts.mol_torsion_shell(z_flat, pos_flat, offsets, cm, kt, rc_c, rc_n, flat_c, flat_n)
    if bkind == 2:
        return to.mol_torsion_outer(z_flat, pos_flat, offsets, cm, kt, rc_c, rc_n, flat_c, flat_n)
    if bkind == 1:
        return tr.mol_torsion_rich(z_flat, pos_flat, offsets, cm, kt, rc_c, rc_n, flat_c, flat_n)
    return tb.mol_torsion_compact(z_flat, pos_flat, offsets, cm, kt, rc_c, rc_n)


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
    k1_arr, k2_arr, k3_arr = m["k1_arr"], m["k2_arr"], m["k3_arr"]
    kt1_arr, kt2_arr, kt3_arr = m["kt1_arr"], m["kt2_arr"], m["kt3_arr"]
    tor_modes = m["tor_modes_arr"]
    atom_coef = m["atom_coef"]
    r_lo = float(m["r_lo"])
    r_hi = float(m["r_hi"])
    mean_w = float(m["mean_w"]) if "mean_w" in m.files else 0.75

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
        dka = int(dka_arr[k])
        Xa = mol_ace_compact(z_flat, pos_flat, offsets, centers, sigma_r, rc, l_max, n0, nm, m[f"cm_a{k}"], dka)
        wt = m[f"wt{k}"]
        rk = Xa @ m[f"wa{k}"]
        del Xa
        pos = 0
        for kind, kt, tag in ((int(k1_arr[k]), int(kt1_arr[k]), "cm_t1_"), (int(k2_arr[k]), int(kt2_arr[k]), "cm_t2_"), (int(k3_arr[k]), int(kt3_arr[k]), "cm_t3_")):
            if kind < 0:
                continue
            if kind not in tor_cache:
                bkind = int(tor_modes[kind][0])
                rc_c, rc_n, flat_c, flat_n = [float(v) for v in tor_modes[kind][1:5]]
                tor_cache[kind] = _tor_compute(bkind, z_flat, pos_flat, offsets, m[f"{tag}{k}"], kt, rc_c, rc_n, flat_c, flat_n)
            rk += tor_cache[kind] @ wt[pos:pos + kt]
            pos += kt
        rk = rk + float(m[f"bias{k}"])
        P[k, :] = np.clip(rk, r_lo, r_hi)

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
