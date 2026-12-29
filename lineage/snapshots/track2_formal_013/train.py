"""Train mixed single/dual-torsion (OF+SH, RF+OW) + rich/outer + Top-K ACE ensemble (float64, alpha_tor, soft budget)."""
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

ELEMENTS = (1, 6, 7, 8, 9)

# kind1/kind2 index into TORSION_MODES (kind2=-1 means single torsion block)
DEFAULT_MODELS = [
    # [n_rad, l_max, rc, sigma_r, alpha_ace, top_k_ace, kind1, kind2]
    [8.0, 4.0, 4.5, 0.20, 0.08, 12000.0, 1.0, -1.0],   # k0: RF3000
    [8.0, 5.0, 4.5, 0.20, 0.08, 13500.0, 6.0, 5.0],     # k1: D1 = OF2000 + SH2000
    [8.0, 5.0, 3.8, 0.20, 0.08, 13000.0, 7.0, 8.0],     # k2: D2 = RF2500 + OW2500
    [9.0, 4.0, 4.2, 0.20, 0.08, 14000.0, 2.0, -1.0],    # k3: OF3000
    [8.0, 4.0, 5.5, 0.22, 0.08, 11000.0, 1.0, -1.0],    # k4: RF3000
    [8.0, 4.0, 3.2, 0.20, 0.08, 11000.0, 6.0, 5.0],     # k5: D1
    [9.0, 5.0, 4.4, 0.20, 0.08, 14500.0, 7.0, 8.0],     # k6: D2
    [10.0, 4.0, 4.5, 0.18, 0.08, 14500.0, 2.0, -1.0],   # k7: OF3000
    [8.0, 5.0, 5.0, 0.20, 0.08, 12500.0, 1.0, -1.0],    # k8: RF3000
    [8.0, 4.0, 3.5, 0.22, 0.08, 11500.0, 6.0, 5.0],     # k9: D1
]

# Torsion modes: [basis_kind(0=base,1=rich,2=outer,3=shell), rc_c, rc_n, flat_c, flat_n, k_tor]
TORSION_MODES = [
    [0.0, 2.05, 1.95, 0.0, 0.0, 3000.0],    # 0: unused
    [1.0, 1.85, 1.80, 1.62, 1.58, 3000.0],  # 1: RF3000
    [2.0, 1.85, 1.80, 1.62, 1.58, 3000.0],  # 2: OF3000
    [2.0, 2.05, 1.95, 0.0, 0.0, 3000.0],    # 3: OC3000 (unused)
    [2.0, 2.10, 2.00, 1.72, 1.68, 3000.0],  # 4: OW3000 (unused in default)
    [3.0, 1.85, 1.80, 1.62, 1.58, 2000.0],  # 5: SH2000
    [2.0, 1.85, 1.80, 1.62, 1.58, 2000.0],  # 6: OF2000
    [1.0, 1.85, 1.80, 1.62, 1.58, 2500.0],  # 7: RF2500
    [2.0, 2.10, 2.00, 1.72, 1.68, 2500.0],  # 8: OW2500
]

HUBER_DELTA = 0.03
ALPHA_TOR = 0.05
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
    if bkind == 3:
        return ts.TOR_FULL_DIM
    if bkind == 2:
        return to.TOR_FULL_DIM
    if bkind == 1:
        return tr.TOR_FULL_DIM
    return tb.TOR_FULL_DIM


def _tor_fill_into(bkind, zp, pp, offp, cm, Xout, rc_c, rc_n, flat_c, flat_n):
    if bkind == 3:
        ts.mol_torsion_shell_into(zp, pp, offp, cm, Xout, rc_c, rc_n, flat_c, flat_n)
    elif bkind == 2:
        to.mol_torsion_outer_into(zp, pp, offp, cm, Xout, rc_c, rc_n, flat_c, flat_n)
    elif bkind == 1:
        tr.mol_torsion_rich_into(zp, pp, offp, cm, Xout, rc_c, rc_n, flat_c, flat_n)
    else:
        tb.mol_torsion_compact_into(zp, pp, offp, cm, Xout, rc_c, rc_n)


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

    used_kinds = set()
    for r in models_cfg:
        k1 = int(r[6])
        k2 = int(r[7]) if len(r) > 7 else -1
        used_kinds.add(k1)
        if k2 >= 0:
            used_kinds.add(k2)
    used_kinds = sorted(used_kinds)

    sdp_cache = {}
    cm_t_by_kind = {}
    kt_by_kind = {}
    for kind in used_kinds:
        bkind = int(tor_modes[kind][0])
        rc_c, rc_n, flat_c, flat_n = [float(v) for v in tor_modes[kind][1:5]]
        kt = int(tor_modes[kind][5])
        ck = (bkind, rc_c, rc_n, flat_c, flat_n)
        if ck not in sdp_cache:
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
    kind1_arr = np.zeros(len(models_cfg), dtype=np.int64)
    kind2_arr = np.full(len(models_cfg), -1, dtype=np.int64)
    kt1_arr = np.zeros(len(models_cfg), dtype=np.int64)
    kt2_arr = np.zeros(len(models_cfg), dtype=np.int64)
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
        kind1 = int(row[6])
        kind2 = int(row[7]) if len(row) > 7 else -1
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
        Dtot = Dka + kt1 + kt2
        Xs = np.zeros((n_rows, Dtot), dtype=np.float64)
        mol_ace_compact_into(z_flat, pos_flat, offsets, centers, sigma_r, rc, l_max, n0, nm, cm_a, Xs)

        cm_s1 = cm_t_by_kind[kind1].copy()
        m1 = cm_s1 >= 0
        cm_s1[m1] += Dka
        bkind1 = int(tor_modes[kind1][0])
        rc_c, rc_n, flat_c, flat_n = [float(v) for v in tor_modes[kind1][1:5]]
        _tor_fill_into(bkind1, z_flat, pos_flat, offsets, cm_s1, Xs, rc_c, rc_n, flat_c, flat_n)
        del cm_s1, m1

        if kind2 >= 0:
            cm_s2 = cm_t_by_kind[kind2].copy()
            m2 = cm_s2 >= 0
            cm_s2[m2] += (Dka + kt1)
            bkind2 = int(tor_modes[kind2][0])
            rc_c, rc_n, flat_c, flat_n = [float(v) for v in tor_modes[kind2][1:5]]
            _tor_fill_into(bkind2, z_flat, pos_flat, offsets, cm_s2, Xs, rc_c, rc_n, flat_c, flat_n)
            del cm_s2, m2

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
        save_arrays[f"cm_t{k}"] = cm_t_by_kind[kind1]
        save_arrays[f"cm_t2_{k}"] = cm_t_by_kind[kind2] if kind2 >= 0 else np.zeros(1, dtype=np.int64)
        save_arrays[f"bias{k}"] = np.array(bias_k, dtype=np.float64)
        dka_arr[k] = Dka
        kind1_arr[k] = kind1
        kind2_arr[k] = kind2
        kt1_arr[k] = kt1
        kt2_arr[k] = kt2
        del Xs, A0, Aw, w, mu, sd, wk, cm_a
        n_done = k + 1

    save_arrays["dka"] = dka_arr[:n_done]
    save_arrays["kind1_arr"] = kind1_arr[:n_done]
    save_arrays["kind2_arr"] = kind2_arr[:n_done]
    save_arrays["kt1_arr"] = kt1_arr[:n_done]
    save_arrays["kt2_arr"] = kt2_arr[:n_done]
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
