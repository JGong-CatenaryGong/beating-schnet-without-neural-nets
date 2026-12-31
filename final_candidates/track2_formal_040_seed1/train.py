"""Train multi-block ACE + torsion/improper/global ensemble (up to 5 blocks per member, Batch 8 TW 4th block)."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from ace_core import make_norms, mol_ace_features, mol_ace_compact_into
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

ELEMENTS = (1, 6, 7, 8, 9)

# [n_rad, l_max, rc, sigma_r, alpha_ace, top_k_ace, kind1, kind2, kind3, kind4]
MAX_BLOCKS = 5
DEFAULT_MODELS = [[8.0, 5.0, 5.0, 0.2, 0.08, 12500.0, 11.0, 25.0, 30.0, 36.0, 34.0], [8.0, 5.0, 4.5, 0.2, 0.08, 13500.0, 27.0, 3.0, 4.0, 37.0, -1.0], [8.0, 5.0, 3.8, 0.2, 0.08, 13000.0, 21.0, 9.0, 29.0, 36.0, -1.0], [9.0, 4.0, 4.2, 0.2, 0.08, 14000.0, 8.0, 9.0, 12.0, 37.0, -1.0], [8.0, 4.0, 5.5, 0.22, 0.08, 11000.0, 16.0, 26.0, 28.0, 36.0, 34.0], [8.0, 4.0, 3.2, 0.2, 0.08, 11000.0, 2.0, 3.0, 4.0, 36.0, 34.0], [8.0, 4.0, 5.5, 0.22, 0.08, 11000.0, 18.0, 24.0, 10.0, 32.0, -1.0], [10.0, 4.0, 4.5, 0.18, 0.08, 14500.0, 22.0, 20.0, 4.0, 37.0, -1.0], [8.0, 5.0, 5.0, 0.2, 0.08, 12500.0, 0.0, 1.0, 17.0, 36.0, 34.0], [8.0, 4.0, 3.2, 0.2, 0.08, 11000.0, 11.0, 17.0, 10.0, 32.0, -1.0]]

# Per-present-block alpha for each model row (len == number of kind >= 0 in row)
DEFAULT_BLOCK_ALPHAS = [[0.035, 0.035, 0.02, 0.035, 0.05], [0.035, 0.035, 0.035, 0.035], [0.035, 0.035, 0.035, 0.035], [0.035, 0.035, 0.035, 0.035], [0.035, 0.035, 0.02, 0.035, 0.05], [0.035, 0.035, 0.035, 0.035, 0.05], [0.035, 0.035, 0.035, 0.05], [0.035, 0.035, 0.035, 0.035], [0.035, 0.035, 0.035, 0.035, 0.05], [0.035, 0.035, 0.02, 0.05]]

TORSION_MODES = [
    [2.0, 2.05, 1.95, 0.0, 0.0, 2500.0],    # 0: OC2500 (outer cosine)
    [2.0, 1.85, 1.80, 1.62, 1.58, 2500.0],  # 1: OF2500 (outer flat)
    [2.0, 1.85, 1.80, 1.62, 1.58, 1500.0],  # 2: OF1500
    [1.0, 1.85, 1.80, 1.62, 1.58, 1500.0],  # 3: RF1500 (rich flat)
    [3.0, 1.85, 1.80, 1.62, 1.58, 1500.0],  # 4: SH1500 (shell flat)
    [2.0, 2.10, 2.00, 1.72, 1.68, 3000.0],  # 5: OW3000 (outer wide flat)
    [2.0, 2.10, 2.00, 1.72, 1.68, 2000.0],  # 6: OW2000
    [2.0, 2.05, 1.95, 0.0, 0.0, 1500.0],    # 7: OC1500
    [5.0, 1.95, 1.80, 1.62, 1.58, 2000.0],  # 8: BO2000 (narrow bond-order central shells)
    [2.0, 2.10, 2.00, 1.72, 1.68, 1500.0],  # 9: OW1500
    [4.0, 1.95, 1.65, 0.0, 0.0, 1000.0],    # 10: IM1000 (improper; 1.95/1.65 flat)
    [5.0, 1.95, 1.80, 1.62, 1.58, 1500.0],  # 11: BO1500
    [4.0, 2.15, 1.80, 0.0, 0.0, 1500.0],    # 12: IM2_15 (wide improper 2.15/1.80, Top-1500)
    [2.0, 1.85, 1.80, 1.62, 1.58, 2000.0],  # 13: OF2000
    [6.0, 2.10, 2.00, 1.72, 1.68, 2000.0],  # 14: RTW2000 (ring-bond wide flat outer torsion)
    [6.0, 1.85, 1.80, 1.62, 1.58, 2000.0],  # 15: RTF2000 (ring-bond flat outer torsion)
    [9.0, 1.85, 1.80, 1.62, 1.58, 1500.0],  # 16: RS15 (small ring 3-4 outer torsion, ring2 mode 2)
    [7.0, 1.85, 1.80, 1.62, 1.58, 1500.0],  # 17: RP15 (ring-path puckering torsion, ring2 mode 0)
    [8.0, 1.85, 1.80, 1.62, 1.58, 1500.0],  # 18: RTB15 (narrow bond-order ring torsion, ring2 mode 1)
    [12.0, 1.85, 1.80, 1.62, 1.58, 2000.0], # 19: RS6_20 (ring 6-7 outer torsion, ring2 mode 5)
    [13.0, 1.85, 1.80, 1.62, 1.58, 1500.0], # 20: RP5_15 (5-ring path puckering torsion, ring2 mode 6)
    [9.0, 1.85, 1.80, 1.62, 1.58, 2000.0],  # 21: RS20 (small ring 3-4 outer torsion Top-2000, ring2 mode 2)
    [20.0, 2.10, 2.00, 1.72, 1.68, 2000.0], # 22: OHW20 (high-harmonic T_0..7 outer wide torsion, harm mode 0)
    [21.0, 1.85, 1.80, 1.62, 1.58, 1500.0], # 23: RTH15 (high-harmonic T_0..7 ring outer torsion, harm mode 1)
    [22.0, 1.85, 1.80, 1.62, 1.58, 2000.0], # 24: OHF20 (high-harmonic T_0..7 outer flat torsion, harm mode 2)
    [6.0, 2.10, 2.00, 1.72, 1.68, 2500.0],  # 25: RTW25 (ring-bond wide flat outer torsion Top-2500, bkind 6)
    [8.0, 1.85, 1.80, 1.62, 1.58, 2000.0],  # 26: RTB20 (narrow bond-order ring torsion Top-2000, ring2 mode 1)
    [23.0, 2.05, 1.95, 0.0, 0.0, 1500.0],   # 27: BOC15 (BOH narrow bond-order T_0..7 torsion, cosine cutoffs, harm mode 3)
    [33.0, 1.95, 1.65, 0.0, 0.0, 1200.0],   # 28: IMQ12 (canonical ordered improper Top-1200, rc_n=1.95 flat_n=1.65)
    [33.0, 1.95, 1.65, 0.0, 0.0, 1500.0],   # 29: IMQ15 (canonical ordered improper Top-1500, rc_n=1.95 flat_n=1.65)
    [33.0, 1.95, 1.65, 0.0, 0.0, 2500.0],   # 30: IMQ25 (canonical ordered improper Top-2500, rc_n=1.95 flat_n=1.65)
    [34.0, 0.0, 0.0, 0.0, 0.0, 1200.0],  # 31: TPall (topological-hop pair basis, bkind 34)
    [35.0, 0.0, 0.0, 0.0, 0.0, 399.0],   # 32: GSall (global spectral/moment invariants, bkind 35)
    [36.0, 0.0, 0.0, 0.0, 0.0, 394.0],   # 33: G3all (covalent graph spectral invariants, bkind 36)
    [37.0, 1.85, 2.30, 0.0, 0.0, 1500.0],  # 34: ND15 (nonbonded approach-angle basis, bkind 37)
    [38.0, 0.0, 0.0, 0.0, 0.0, 1920.0],   # 35: TP2all (ring-context hop pair basis, bkind 38)
    [39.0, 0.0, 0.0, 0.0, 0.0, 780.0],   # 36: TW780 (element-typed graph walk basis, bkind 39, Top-780)
    [40.0, 0.0, 0.0, 0.0, 0.0, 560.0],   # 37: TWA560 (alternative heavy-skeleton walk basis, bkind 40, Top-560)
]

HUBER_DELTA = 0.02
ALPHA_TOR = 0.035
N_IRLS = 2
PILOT_MOLS = 16384
SOFT_BUDGET_S = 780.0
MIN_MODELS = 6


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


def huber_gram_from_base(X, sw, A0, Aw):
    out = np.flatnonzero(sw < 1.0)
    if len(out) == 0:
        np.copyto(Aw, A0)
        return Aw
    Xsub = X[out]
    Xsub *= np.sqrt(1.0 - sw[out])[:, None]
    np.dot(Xsub.T, Xsub, out=Aw)
    del Xsub, out
    np.subtract(A0, Aw, out=Aw)
    return Aw


def topk_keep(sdp, k_cols):
    d_full = len(sdp)
    k_cols = min(int(k_cols), d_full)
    sel = np.argpartition(sdp, d_full - k_cols)[d_full - k_cols:]
    return np.sort(sel).astype(np.int64)


def _tor_full_dim(bkind):
    if bkind == 34:
        return tpa.TP_FULL_DIM
    if bkind == 39:
        return twk.full_dim()
    if bkind == 40:
        return twa.full_dim()
    if bkind == 38:
        return tp2.TP2_FULL_DIM
    if bkind == 37:
        return ndb.ND_FULL_DIM
    if bkind == 36:
        return gs2.full_dim()
    if bkind == 35:
        return gs.full_dim()
    if bkind == 33:
        return im2.full_dim(0)
    if 20 <= bkind < 30:
        return tha.full_dim(bkind - 20)
    if bkind >= 7:
        return trg2.full_dim(bkind - 7)
    if bkind == 6:
        return trg.TOR_FULL_DIM
    if bkind == 5:
        return tbo.TOR_FULL_DIM
    if bkind == 4:
        return imc.IM_FULL_DIM
    if bkind == 3:
        return ts.TOR_FULL_DIM
    if bkind == 2:
        return to.TOR_FULL_DIM
    if bkind == 1:
        return tr.TOR_FULL_DIM
    return tb.TOR_FULL_DIM


def _tor_fill_into(bkind, zp, pp, offp, cm, Xout, rc_c, rc_n, flat_c, flat_n):
    if bkind == 34:
        tpa.mol_topopair_into(zp, pp, offp, cm, Xout)
        return
    if bkind == 39:
        twk.mol_typed_walk_into(zp, pp, offp, cm, Xout)
        return
    if bkind == 40:
        twa.mol_tw_alt_into(zp, pp, offp, cm, Xout)
        return
    if bkind == 38:
        tp2.mol_topopair2_into(zp, pp, offp, cm, Xout)
        return
    if bkind == 37:
        ndb.mol_nbdir_into(zp, pp, offp, cm, Xout)
        return
    if bkind == 36:
        gs2.mol_graph_spec_into(zp, pp, offp, cm, Xout)
        return
    if bkind == 35:
        gs.mol_glob_spec_into(zp, pp, offp, cm, Xout)
        return
    if bkind == 33:
        im2.mol_improper2_into(zp, pp, offp, cm, Xout, rc_c, rc_n)
        return
    if 20 <= bkind < 30:
        tha.mol_torsion_harm_into(zp, pp, offp, cm, Xout, bkind - 20, rc_c, rc_n, flat_c, flat_n)
    elif bkind >= 7:
        trg2.mol_torsion_ring2_into(zp, pp, offp, cm, Xout, bkind - 7, rc_c, rc_n, flat_c, flat_n)
    elif bkind == 6:
        trg.mol_torsion_ring_into(zp, pp, offp, cm, Xout, rc_c, rc_n, flat_c, flat_n)
    elif bkind == 5:
        tbo.mol_torsion_bo_into(zp, pp, offp, cm, Xout, rc_c, rc_n, flat_c, flat_n)
    elif bkind == 4:
        imc.mol_improper_into(zp, pp, offp, cm, Xout, rc_c, rc_n)
    elif bkind == 3:
        ts.mol_torsion_shell_into(zp, pp, offp, cm, Xout, rc_c, rc_n, flat_c, flat_n)
    elif bkind == 2:
        to.mol_torsion_outer_into(zp, pp, offp, cm, Xout, rc_c, rc_n, flat_c, flat_n)
    elif bkind == 1:
        tr.mol_torsion_rich_into(zp, pp, offp, cm, Xout, rc_c, rc_n, flat_c, flat_n)
    else:
        tb.mol_torsion_compact_into(zp, pp, offp, cm, Xout, rc_c, rc_n)


def _model_kinds(row):
    ks = []
    for j in range(6, 6 + MAX_BLOCKS):
        if len(row) > j:
            kv = int(row[j])
            if kv >= 0:
                ks.append(kv)
    return ks


def main():
    t_start = time.time()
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
    tor_modes = cfg.get("torsion_modes", TORSION_MODES)
    block_alphas_cfg = cfg.get("block_alphas", DEFAULT_BLOCK_ALPHAS)
    delta = float(cfg.get("huber_delta", HUBER_DELTA))
    alpha_tor_cfg = float(cfg.get("alpha_tor", ALPHA_TOR))
    n_irls = int(cfg.get("n_irls", N_IRLS))
    pilot_mols = int(cfg.get("pilot_mols", PILOT_MOLS))
    soft_budget = float(cfg.get("soft_budget_s", SOFT_BUDGET_S))
    min_models = min(int(cfg.get("min_models", MIN_MODELS)), len(models_cfg))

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

    used_kinds = sorted(set(k for row in models_cfg for k in _model_kinds(row)))
    sdp_cache = {}
    cm_t_by_kind = {}
    kt_by_kind = {}
    for kind in used_kinds:
        bkind = int(tor_modes[kind][0])
        rc_c, rc_n, flat_c, flat_n = [float(v) for v in tor_modes[kind][1:5]]
        kt = int(tor_modes[kind][5])
        ck = (bkind, rc_c, rc_n, flat_c, flat_n)
        if ck not in sdp_cache:
            if bkind == 40:
                sdp_t = twa.pilot_std(zp, pp, off_p, chunk=1024)
            elif bkind == 39:
                sdp_t = twk.pilot_std(zp, pp, off_p, chunk=1024)
            elif bkind == 38:
                sdp_t = tp2.pilot_std(zp, pp, off_p, chunk=1024)
            elif bkind == 37:
                sdp_t = ndb.pilot_std(zp, pp, off_p, chunk=1024)
            elif bkind == 36:
                sdp_t = gs2.pilot_std(zp, pp, off_p, chunk=1024)
            elif bkind == 34:
                sdp_t = tpa.pilot_std(zp, pp, off_p, chunk=1024)
            elif bkind == 35:
                sdp_t = gs.pilot_std(zp, pp, off_p, chunk=1024)
            elif bkind == 33:
                sdp_t = im2.pilot_std(zp, pp, off_p, rc_c, rc_n, chunk=1024)
            elif 20 <= bkind < 30:
                sdp_t = tha.pilot_std(zp, pp, off_p, bkind - 20, rc_c, rc_n, flat_c, flat_n, chunk=512)
            elif bkind >= 7:
                sdp_t = trg2.pilot_std(zp, pp, off_p, bkind - 7, rc_c, rc_n, flat_c, flat_n, chunk=1024)
            else:
                d_tor_full = _tor_full_dim(bkind)
                cm_t_id = np.arange(d_tor_full, dtype=np.int64)
                Xp_t = np.zeros((npil, d_tor_full), dtype=np.float64)
                _tor_fill_into(bkind, zp, pp, off_p, cm_t_id, Xp_t, rc_c, rc_n, flat_c, flat_n)
                Xp_t -= Xp_t.mean(axis=0)
                sdp_t = np.sqrt(np.maximum(np.einsum("ij,ij->j", Xp_t, Xp_t) / float(npil), 0.0))
                del Xp_t, cm_t_id
            sdp_cache[ck] = sdp_t
        sdp_t = sdp_cache[ck]
        t_keep = topk_keep(sdp_t, kt)
        cm_tv = np.full(len(sdp_t), -1, dtype=np.int64)
        cm_tv[t_keep] = np.arange(len(t_keep), dtype=np.int64)
        cm_t_by_kind[kind] = cm_tv
        kt_by_kind[kind] = len(t_keep)
        del t_keep
    sdp_cache.clear()

    save_arrays = {}
    meta = np.zeros((len(models_cfg), 5), dtype=np.float64)
    blk_kinds = np.full((len(models_cfg), MAX_BLOCKS), -1, dtype=np.int64)
    blk_kts = np.zeros((len(models_cfg), MAX_BLOCKS), dtype=np.int64)
    n_done = 0

    for k, row in enumerate(models_cfg):
        if k >= min_models and (time.time() - t_start) > soft_budget:
            break
        n_rad = int(row[0])
        l_max = int(row[1])
        rc = float(row[2])
        sigma_r = float(row[3])
        alpha = float(row[4])
        top_k = int(row[5])
        ks = _model_kinds(row)
        meta[k] = [n_rad, l_max, rc, sigma_r, alpha]
        centers = np.linspace(0.7, rc - 0.6, n_rad).astype(np.float64)
        n0, nm = make_norms(l_max)
        D_full = full_dim(n_rad, l_max)

        Xp = mol_ace_features(zp, pp, off_p, centers, sigma_r, rc, l_max, n0, nm)
        Xp -= Xp.mean(axis=0)
        sdp = np.sqrt(np.maximum(np.einsum("ij,ij->j", Xp, Xp) / float(npil), 0.0))
        del Xp
        keep_idx = topk_keep(sdp, top_k)
        del sdp
        Dka = len(keep_idx)
        cm_a = np.full(D_full, -1, dtype=np.int64)
        cm_a[keep_idx] = np.arange(Dka, dtype=np.int64)
        del keep_idx

        kts = [kt_by_kind[kk] for kk in ks]
        Dtot = Dka + sum(kts)
        Xs = np.zeros((n_rows, Dtot), dtype=np.float64)
        mol_ace_compact_into(z_flat, pos_flat, offsets, centers, sigma_r, rc, l_max, n0, nm, cm_a, Xs)

        offset = Dka
        for bi, (kk, ktt) in enumerate(zip(ks, kts)):
            cm_s = cm_t_by_kind[kk].copy()
            mpos = cm_s >= 0
            cm_s[mpos] += offset
            bk = int(tor_modes[kk][0])
            rc_c, rc_n, flat_c, flat_n = [float(v) for v in tor_modes[kk][1:5]]
            _tor_fill_into(bk, z_flat, pos_flat, offsets, cm_s, Xs, rc_c, rc_n, flat_c, flat_n)
            del cm_s, mpos
            offset += ktt
            blk_kinds[k, bi] = kk
            blk_kts[k, bi] = ktt

        mu = Xs.mean(axis=0)
        Xs -= mu
        sd = np.sqrt(np.maximum(np.einsum("ij,ij->j", Xs, Xs) / float(n_rows), 0.0))
        sd = np.maximum(sd, 1e-12)
        Xs /= sd

        alpha_vec = np.empty(Dtot, dtype=np.float64)
        alpha_vec[:Dka] = alpha
        bals_row = block_alphas_cfg[k] if k < len(block_alphas_cfg) else None
        off = Dka
        for bi, ktt in enumerate(kts):
            ab = bals_row[bi] if bals_row is not None else alpha_tor_cfg
            alpha_vec[off:off + ktt] = ab
            off += ktt

        A0 = Xs.T @ Xs
        b0 = Xs.T @ yc
        Aw = A0.copy()
        Aw.flat[::Dtot + 1] += alpha_vec
        w = cho_solve(cho_factor(Aw, lower=True, overwrite_a=True, check_finite=False), b0, check_finite=False)

        for it in range(n_irls):
            if it >= 1 and k >= min_models and (time.time() - t_start) > soft_budget + 40.0:
                break
            res = yc - Xs @ w
            sw = np.minimum(1.0, delta / np.maximum(np.abs(res), 1e-12))
            huber_gram_from_base(Xs, sw, A0, Aw)
            bw = Xs.T @ (sw * yc)
            Aw.flat[::Dtot + 1] += alpha_vec
            w = cho_solve(cho_factor(Aw, lower=True, overwrite_a=True, check_finite=False), bw, check_finite=False)
            del sw, bw, res

        wk = w / sd
        bias_k = ym - float(np.dot(mu / sd, w))

        save_arrays[f"wa{k}"] = np.asarray(wk[:Dka], dtype=np.float64)
        save_arrays[f"wt{k}"] = np.asarray(wk[Dka:], dtype=np.float64)
        save_arrays[f"cm_a{k}"] = cm_a
        save_arrays[f"bias{k}"] = np.array(bias_k, dtype=np.float64)
        for kk in set(ks):
            save_arrays[f"cm_t_{kk}"] = cm_t_by_kind[kk]
        meta_k = meta[k].copy()
        del Xs, A0, Aw, w, mu, sd, wk, cm_a
        n_done = k + 1

    save_arrays["blk_kinds"] = blk_kinds[:n_done]
    save_arrays["blk_kts"] = blk_kts[:n_done]
    save_arrays["meta"] = meta[:n_done]
    save_arrays["tor_modes_arr"] = np.asarray(tor_modes, dtype=np.float64)
    save_arrays["atom_coef"] = np.asarray(atom_coef, dtype=np.float64)
    save_arrays["n_models"] = np.array(n_done, dtype=np.int64)
    save_arrays["r_lo"] = np.array(float(y_res.min()) - 0.5, dtype=np.float64)
    save_arrays["r_hi"] = np.array(float(y_res.max()) + 0.5, dtype=np.float64)
    save_arrays["mean_w"] = np.array(float(cfg.get("mean_w", 0.5)), dtype=np.float64)

    art = Path(args.output) / "artifact"
    art.mkdir(parents=True, exist_ok=True)
    np.savez(art / "model.npz", **save_arrays)


if __name__ == "__main__":
    main()
