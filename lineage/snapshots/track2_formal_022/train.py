"""Train multi-torsion block models (1/2/3 concatenated torsion bases per member) + Top-K ACE ensemble.

Batch 4: adds narrow bond-order resolved torsion (BO) and improper/out-of-plane (IM) bases.
"""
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
import torsion_bo as tbo
import torsion_ring as trg
import torsion_ring2 as trg2

ELEMENTS = (1, 6, 7, 8, 9)

# kind1/kind2/kind3 index into TORSION_MODES (-1 = absent block)
DEFAULT_MODELS = [
    # [n_rad, l_max, rc, sigma_r, alpha_ace, top_k_ace, kind1, kind2, kind3]
    [8.0, 5.0, 5.0, 0.20, 0.08, 12500.0, 11.0, 14.0, 10.0],   # m0: ACE k8 + BO15+RTW20+IM1k
    [8.0, 5.0, 4.5, 0.20, 0.08, 13500.0, 2.0, 3.0, 4.0],      # m1: ACE k1 + T1
    [8.0, 5.0, 3.8, 0.20, 0.08, 13000.0, 21.0, 9.0, 10.0],    # m2: ACE k2 + RS20+OW15+IM1k
    [9.0, 4.0, 4.2, 0.20, 0.08, 14000.0, 8.0, 9.0, 12.0],     # m3: ACE k3 + A5(BO20+OW15+IM2_15)
    [8.0, 4.0, 5.5, 0.22, 0.08, 11000.0, 0.0, 19.0, -1.0],    # m4: ACE k4 + K(OC25+RS6_20)
    [8.0, 4.0, 3.2, 0.20, 0.08, 11000.0, 2.0, 3.0, 4.0],      # m5: ACE k5 + T1
    [8.0, 4.0, 5.5, 0.22, 0.08, 11000.0, 18.0, 13.0, 10.0],   # m6: ACE k4 + E(RT15+OF20+IM10)
    [10.0, 4.0, 4.5, 0.18, 0.08, 14500.0, 6.0, 20.0, 4.0],    # m7: ACE k7 + J(OW20+RP5_15+SH15)
    [8.0, 5.0, 5.0, 0.20, 0.08, 12500.0, 0.0, 1.0, -1.0],     # m8: ACE k8 + D3
    [8.0, 4.0, 3.2, 0.20, 0.08, 11000.0, 11.0, 17.0, 10.0],   # m9: ACE k5 + B(BO15+RP15+IM10)
]

# Torsion modes: [basis_kind(1=rich,2=outer,3=shell,4=improper,5=bo), rc_c, rc_n, flat_c, flat_n, k_tor]
# For bkind=4 (improper): entry [1] is rc_n (1.95), entry [2] is flat_n (1.65).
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
]

HUBER_DELTA = 0.025
ALPHA_TOR = 0.035
N_IRLS = 2
PILOT_MOLS = 16384
SOFT_BUDGET_S = 820.0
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
    if bkind >= 7:
        trg2.mol_torsion_ring2_into(zp, pp, offp, cm, Xout, bkind - 7, rc_c, rc_n, flat_c, flat_n)
    elif bkind == 6:
        trg.mol_torsion_ring_into(zp, pp, offp, cm, Xout, rc_c, rc_n, flat_c, flat_n)
    elif bkind == 5:
        tbo.mol_torsion_bo_into(zp, pp, offp, cm, Xout, rc_c, rc_n, flat_c, flat_n)
    elif bkind == 4:
        # rc_c holds rc_n(1.95), rc_n holds flat_n(1.65) for improper modes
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
    for j in (6, 7, 8):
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
    delta = float(cfg.get("huber_delta", HUBER_DELTA))
    alpha_tor_cfg = float(cfg.get("alpha_tor", ALPHA_TOR))
    n_irls = int(cfg.get("n_irls", N_IRLS))
    pilot_mols = int(cfg.get("pilot_mols", PILOT_MOLS))
    soft_budget = float(cfg.get("soft_budget_s", SOFT_BUDGET_S))
    min_models = int(cfg.get("min_models", MIN_MODELS))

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
            if bkind >= 7:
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
    dka_arr = np.zeros(len(models_cfg), dtype=np.int64)
    k1_arr = np.full(len(models_cfg), -1, dtype=np.int64)
    k2_arr = np.full(len(models_cfg), -1, dtype=np.int64)
    k3_arr = np.full(len(models_cfg), -1, dtype=np.int64)
    kt1_arr = np.zeros(len(models_cfg), dtype=np.int64)
    kt2_arr = np.zeros(len(models_cfg), dtype=np.int64)
    kt3_arr = np.zeros(len(models_cfg), dtype=np.int64)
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
        kind1 = ks[0]
        kind2 = ks[1] if len(ks) > 1 else -1
        kind3 = ks[2] if len(ks) > 2 else -1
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

        kt1 = kt_by_kind[kind1]
        kt2 = kt_by_kind[kind2] if kind2 >= 0 else 0
        kt3 = kt_by_kind[kind3] if kind3 >= 0 else 0
        Dtot = Dka + kt1 + kt2 + kt3
        Xs = np.zeros((n_rows, Dtot), dtype=np.float64)
        mol_ace_compact_into(z_flat, pos_flat, offsets, centers, sigma_r, rc, l_max, n0, nm, cm_a, Xs)

        offset = Dka
        for kk, ktt in ((kind1, kt1), (kind2, kt2), (kind3, kt3)):
            if kk < 0:
                continue
            cm_s = cm_t_by_kind[kk].copy()
            mpos = cm_s >= 0
            cm_s[mpos] += offset
            bk = int(tor_modes[kk][0])
            rc_c, rc_n, flat_c, flat_n = [float(v) for v in tor_modes[kk][1:5]]
            _tor_fill_into(bk, z_flat, pos_flat, offsets, cm_s, Xs, rc_c, rc_n, flat_c, flat_n)
            del cm_s, mpos
            offset += ktt

        mu = Xs.mean(axis=0)
        Xs -= mu
        sd = np.sqrt(np.maximum(np.einsum("ij,ij->j", Xs, Xs) / float(n_rows), 0.0))
        sd = np.maximum(sd, 1e-12)
        Xs /= sd

        alpha_vec = np.empty(Dtot, dtype=np.float64)
        alpha_vec[:Dka] = alpha
        alpha_vec[Dka:] = alpha_tor_cfg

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
        save_arrays[f"cm_t1_{k}"] = cm_t_by_kind[kind1]
        save_arrays[f"cm_t2_{k}"] = cm_t_by_kind[kind2] if kind2 >= 0 else np.zeros(1, dtype=np.int64)
        save_arrays[f"cm_t3_{k}"] = cm_t_by_kind[kind3] if kind3 >= 0 else np.zeros(1, dtype=np.int64)
        save_arrays[f"bias{k}"] = np.array(bias_k, dtype=np.float64)
        dka_arr[k] = Dka
        k1_arr[k] = kind1
        k2_arr[k] = kind2
        k3_arr[k] = kind3
        kt1_arr[k] = kt1
        kt2_arr[k] = kt2
        kt3_arr[k] = kt3
        del Xs, A0, Aw, w, mu, sd, wk, cm_a
        n_done = k + 1

    save_arrays["dka"] = dka_arr[:n_done]
    save_arrays["k1_arr"] = k1_arr[:n_done]
    save_arrays["k2_arr"] = k2_arr[:n_done]
    save_arrays["k3_arr"] = k3_arr[:n_done]
    save_arrays["kt1_arr"] = kt1_arr[:n_done]
    save_arrays["kt2_arr"] = kt2_arr[:n_done]
    save_arrays["kt3_arr"] = kt3_arr[:n_done]
    save_arrays["meta"] = meta[:n_done]
    save_arrays["tor_modes_arr"] = np.asarray(tor_modes, dtype=np.float64)
    save_arrays["atom_coef"] = np.asarray(atom_coef, dtype=np.float64)
    save_arrays["n_models"] = np.array(n_done, dtype=np.int64)
    save_arrays["r_lo"] = np.array(float(y_res.min()) - 0.5, dtype=np.float64)
    save_arrays["r_hi"] = np.array(float(y_res.max()) + 0.5, dtype=np.float64)
    save_arrays["mean_w"] = np.array(float(cfg.get("mean_w", 0.85)), dtype=np.float64)

    art = Path(args.output) / "artifact"
    art.mkdir(parents=True, exist_ok=True)
    np.savez(art / "model.npz", **save_arrays)


if __name__ == "__main__":
    main()
