"""Predict U0 with multi-block ACE + torsion/improper/global ensemble (float64)."""
import argparse
from pathlib import Path

import numpy as np

from ace_core import make_norms, mol_ace_compact
import torsion_base as tb
import torsion_rich as tr
import torsion_outer as to
import torsion_shell as ts
import improper_core as imc
import improper2 as im2
import torsion_bo as tbo
import torsion_ring as trg
import torsion_ring2 as trg2
import torsion_harm as tha
import topo_pair as tpa
import glob_spec as gs
import graph_spec as gs2
import nb_dir as ndb
import topo_pair2 as tp2
import typed_walk as twk
import tw_alt as twa
from train import elem_counts


def _tor_compute(bkind, z_flat, pos_flat, offsets, cm, kt, rc_c, rc_n, flat_c, flat_n):
    if bkind == 34:
        return tpa.mol_topopair(z_flat, pos_flat, offsets, cm, kt)
    if bkind == 39:
        out = np.zeros((len(offsets) - 1, kt), dtype=np.float64)
        twk.mol_typed_walk_into(z_flat, pos_flat, offsets, cm, out)
        return out
    if bkind == 40:
        out = np.zeros((len(offsets) - 1, kt), dtype=np.float64)
        twa.mol_tw_alt_into(z_flat, pos_flat, offsets, cm, out)
        return out
    if bkind == 38:
        return tp2.mol_topopair2(z_flat, pos_flat, offsets, cm, kt)
    if bkind == 37:
        return ndb.mol_nbdir(z_flat, pos_flat, offsets, cm, kt)
    if bkind == 36:
        out = np.zeros((len(offsets) - 1, kt), dtype=np.float64)
        gs2.mol_graph_spec_into(z_flat, pos_flat, offsets, cm, out)
        return out
    if bkind == 35:
        out = np.zeros((len(offsets) - 1, kt), dtype=np.float64)
        gs.mol_glob_spec_into(z_flat, pos_flat, offsets, cm, out)
        return out
    if bkind == 33:
        return im2.mol_improper2(z_flat, pos_flat, offsets, cm, kt, rc_c, rc_n)
    if 20 <= bkind < 30:
        return tha.mol_torsion_harm(z_flat, pos_flat, offsets, cm, kt, bkind - 20, rc_c, rc_n, flat_c, flat_n)
    if bkind >= 7:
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
    blk_kinds = m["blk_kinds"]
    blk_kts = m["blk_kts"]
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
        dka = len(m[f"wa{k}"])
        Xa = mol_ace_compact(z_flat, pos_flat, offsets, centers, sigma_r, rc, l_max, n0, nm, m[f"cm_a{k}"], dka)
        wt = m[f"wt{k}"]
        rk = Xa @ m[f"wa{k}"]
        del Xa
        pos = 0
        for bpos in range(len(blk_kinds[k])):
            kind = int(blk_kinds[k, bpos])
            kt = int(blk_kts[k, bpos])
            if kind < 0:
                continue
            if kind not in tor_cache:
                bkind = int(tor_modes[kind][0])
                rc_c, rc_n, flat_c, flat_n = [float(v) for v in tor_modes[kind][1:5]]
                tor_cache[kind] = _tor_compute(bkind, z_flat, pos_flat, offsets, m[f"cm_t_{kind}"], kt, rc_c, rc_n, flat_c, flat_n)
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
