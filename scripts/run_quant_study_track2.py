#!/usr/bin/env python3
"""Post-hoc parameter quantization study for deterministic track2 winner (track2_formal_040_seed0).

Runs on a separate copy/in-memory arrays of frozen model arrays; frozen originals are never modified.
Note: legacy JSON key "lossless_size_estimates_mb" collects container size variants; ONLY the 1.80 MB row is strict lossless (FP32 1.03 MB is near-lossless; BF16 0.66 MB is lossy/unusable).
Uses ONLY unsealed training molecules from search/shared_data/train_molecules.npz to measure
prediction perturbation |pred_quant - pred_fp64| and MAE changes. Never touches test/val data or keys.

Run:
  .venvs/nonnn/bin/python quant_experiment_track2/run_quant_study.py --n-mols 3000
"""
from __future__ import annotations

import argparse
import importlib.util
import io
import json
import shutil
import tempfile
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def to_bf16(w: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even bfloat16 quantization, returning float64 values."""
    x = np.asarray(w, dtype=np.float32)
    bits = x.view(np.uint32)
    # add half of 0x10000 plus LSB for round-to-nearest-even
    rounding = 0x7FFF + (bits & 1)
    q = ((bits + rounding) & 0xFFFF0000).astype(np.uint32)
    return q.view(np.float32).astype(np.float64)


def seg_slices_for_wt(m, k):
    """Per-kind block slices of wt{k} exactly matching predict.py accumulation loop."""
    pos = 0
    segs = []
    for bpos in range(len(m["blk_kinds"][k])):
        kind = int(m["blk_kinds"][k, bpos])
        kt = int(m["blk_kts"][k, bpos])
        if kind < 0:
            continue
        segs.append((pos, pos + kt))
        pos += kt
    return segs


def quant_per_segment(arr, segs, mode, group_size=256):
    """Quantize tensor segment-wise (grouped by basis block type to avoid absmax=1e7 crushing small blocks)."""
    out = np.zeros_like(arr, dtype=np.float64)
    for s, e in segs:
        sub = arr[s:e]
        if mode == "int8_seg":
            sc = np.max(np.abs(sub)) / 127.0 if np.max(np.abs(sub)) > 0 else 1.0
            out[s:e] = np.round(sub / sc) * sc
        elif mode == "int8_g":
            for gs in range(0, e - s, group_size):
                ge = min(e - s, gs + group_size)
                chunk = sub[gs:ge]
                mx = np.max(np.abs(chunk))
                sc = mx / 127.0 if mx > 0 else 1.0
                out[s + gs:s + ge] = np.round(chunk / sc) * sc
        elif mode == "fp16_scaled_seg":
            mx = np.max(np.abs(sub))
            fac = (30000.0 / mx) if mx > 0 else 1.0
            out[s:e] = (sub * fac).astype(np.float16).astype(np.float64) / fac
    return out


def main():
    ap = argparse.ArgumentParser(description="Post-hoc quantization sensitivity study on Track 2 final weights (train geometries only).")
    ap.add_argument("--n-mols", type=int, default=3000)
    ap.add_argument("--model-dir", default=str(ROOT / "final_candidates" / "track2_formal_040_seed0"),
                    help="Directory containing frozen predict.py and artifact/model.npz")
    ap.add_argument("--train-data", default=str(ROOT / "train_molecules.npz"),
                    help="Path to train_molecules.npz (download with: python tools/fetch_final_assets.py --with-train)")
    ap.add_argument("--output", default=str(ROOT / "results_quant" / "quant_study_results.json"))
    args = ap.parse_args()

    MODEL_DIR = Path(args.model_dir).resolve()
    tr = np.load(Path(args.train_data), allow_pickle=False)
    n_tot = len(tr["offsets"]) - 1
    idx = np.arange(min(args.n_mols, n_tot))
    off = tr["offsets"][: len(idx) + 1]
    off = off - off[0]
    z_flat = tr["z_flat"][: off[-1]].astype(np.int16)
    pos_flat = tr["pos_flat"][: off[-1]].astype(np.float64)
    y_true = tr["y_u0_ev"][idx].astype(np.float64)

    sys.path.insert(0, str(MODEL_DIR))
    spec = importlib.util.spec_from_file_location("t2_predict", MODEL_DIR / "predict.py")
    pred_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pred_mod)
    if not (MODEL_DIR / "artifact" / "model.npz").is_file():
        raise FileNotFoundError(f"Missing {MODEL_DIR}/artifact/model.npz — download weights first via `python tools/fetch_final_assets.py` or pass --model-dir pointing to a dir with artifact/model.npz.")
    m = np.load(MODEL_DIR / "artifact/model.npz", allow_pickle=False)
    n_models = int(m["n_models"])
    meta = m["meta"]
    atom_coef = m["atom_coef"]
    r_lo, r_hi = float(m["r_lo"]), float(m["r_hi"])
    mean_w = float(m["mean_w"]) if "mean_w" in m.files else 0.75
    E = pred_mod.elem_counts(z_flat, off)

    print(f"Extracting features once for {len(idx)} train molecules ({n_models} ensemble members)...", flush=True)
    t0 = time.perf_counter()
    Xa_all, Xt_all = [], []
    for k in range(n_models):
        n_rad, l_max = int(meta[k, 0]), int(meta[k, 1])
        rc, sigma_r = float(meta[k, 2]), float(meta[k, 3])
        centers = np.linspace(0.7, rc - 0.6, n_rad).astype(np.float64)
        n0, nm = pred_mod.make_norms(l_max)
        dka = len(m[f"wa{k}"])
        Xa = pred_mod.mol_ace_compact(z_flat, pos_flat, off, centers, sigma_r, rc, l_max, n0, nm, m[f"cm_a{k}"], dka)
        Xa_all.append(np.asarray(Xa, dtype=np.float64))
        segs = seg_slices_for_wt(m, k)
        Xts = []
        pos = 0
        for bpos in range(len(m["blk_kinds"][k])):
            kind = int(m["blk_kinds"][k, bpos])
            kt = int(m["blk_kts"][k, bpos])
            if kind < 0:
                continue
            bkind = int(m["tor_modes_arr"][kind][0])
            rc_c, rc_n, flat_c, flat_n = [float(v) for v in m["tor_modes_arr"][kind][1:5]]
            Xb = pred_mod._tor_compute(bkind, z_flat, pos_flat, off, m[f"cm_t_{kind}"], kt, rc_c, rc_n, flat_c, flat_n)
            Xts.append(np.asarray(Xb, dtype=np.float64))
        # Concatenate in exact wt order? Safer: keep list of (seg_slice, Xb) matching segs order
        Xt_blocks = []
        bpos_list = [bpos for bpos in range(len(m["blk_kinds"][k])) if int(m["blk_kinds"][k, bpos]) >= 0]
        for bpos, (s, e) in zip(bpos_list, segs):
            kind = int(m["blk_kinds"][k, bpos])
            kt = int(m["blk_kts"][k, bpos])
            bkind = int(m["tor_modes_arr"][kind][0])
            rc_c, rc_n, flat_c, flat_n = [float(v) for v in m["tor_modes_arr"][kind][1:5]]
            Xb = pred_mod._tor_compute(bkind, z_flat, pos_flat, off, m[f"cm_t_{kind}"], kt, rc_c, rc_n, flat_c, flat_n)
            Xt_blocks.append((s, e, np.asarray(Xb, dtype=np.float64)))
        Xt_all.append(Xt_blocks)
    print(f"Feature extraction took {time.perf_counter()-t0:.1f}s", flush=True)

    # Verify baseline reproduces original predict.py on same subset
    def forward(wa_map, wt_map, atom_c=atom_coef, compute32=False):
        P = np.empty((n_models, len(idx)), dtype=np.float64)
        for k in range(n_models):
            wa = wa_map[k]
            wt = wt_map[k]
            if compute32:
                rk = (Xa_all[k].astype(np.float32) @ wa.astype(np.float32)).astype(np.float64)
            else:
                rk = Xa_all[k] @ wa
            for s, e, Xb in Xt_all[k]:
                if compute32:
                    rk += (Xb[:, :].astype(np.float32) @ wt[s:e].astype(np.float32)).astype(np.float64)
                else:
                    rk += Xb @ wt[s:e]
            rk = rk + float(m[f"bias{k}"])
            P[k] = np.clip(rk, r_lo, r_hi)
        mean_p = P.mean(axis=0)
        trim_p = np.sort(P, axis=0)[1:-1].mean(axis=0)
        acc = mean_w * mean_p + (1.0 - mean_w) * trim_p
        return acc + E @ atom_c

    wa0 = {k: m[f"wa{k}"].copy() for k in range(n_models)}
    wt0 = {k: m[f"wt{k}"].copy() for k in range(n_models)}
    pred_ref = forward(wa0, wt0)
    pred_ref32acc = forward(wa0, wt0, compute32=True)

    # Cross-check against official predict.py on the exact same 3000 molecules via subprocess on temp geometry npz
    import subprocess, tempfile
    import os
    with tempfile.TemporaryDirectory(prefix="qchk_") as td:
        tin = Path(td) / "in.npz"
        tout = Path(td) / "out.npy"
        np.savez(tin, z_flat=z_flat, pos_flat=pos_flat, offsets=off)
        env = {**os.environ, "PYTHONPATH": str(MODEL_DIR), "PYTHONDONTWRITEBYTECODE": "1"}
        subprocess.run([sys.executable, str(MODEL_DIR / "predict.py"),
                        "--artifact", str(MODEL_DIR / "artifact"), "--input", str(tin), "--output", str(tout)],
                       cwd=str(MODEL_DIR), env=env, check=True)
        official = np.load(tout)
    max_vs_official = float(np.max(np.abs(official - pred_ref))) * 1000
    print(f"Baseline forward cross-check vs official predict.py: max diff = {max_vs_official:.2e} meV", flush=True)
    print(f"Reference sample train MAE = {np.mean(np.abs(y_true - pred_ref))*1000:.4f} meV", flush=True)
    print(f"Pure FP32 dot-product compute (no weight storage quant) vs FP64 compute: mean |dp| = {np.mean(np.abs(pred_ref32acc-pred_ref))*1000:.5f} meV, max = {np.max(np.abs(pred_ref32acc-pred_ref))*1000:.3f} meV\n", flush=True)

    schemes = []

    # Storage-only weight quantization (compute stays float64)
    def storage_scheme(name, fn_wa, fn_wt, note=""):
        wa_q = {k: fn_wa(wa0[k]) for k in range(n_models)}
        wt_q = {k: fn_wt(wt0[k], k) for k in range(n_models)}
        with np.errstate(over="ignore", invalid="ignore"):
            pq = forward(wa_q, wt_q)
        finite = np.all(np.isfinite(pq))
        dp = (pq - pred_ref) * 1000.0
        if finite:
            mae_ref = np.mean(np.abs(y_true - pred_ref)) * 1000
            mae_q = np.mean(np.abs(y_true - pq)) * 1000
            d_mae = mae_q - mae_ref
            d_med, d_mean, d_p99, d_max = float(np.median(np.abs(dp))), float(np.mean(np.abs(dp))), float(np.percentile(np.abs(dp), 99)), float(np.max(np.abs(dp)))
        else:
            d_med = d_mean = d_p99 = d_max = float("nan")
            d_mae = float("nan")
        # weight storage MB (fp32/bf16/fp16 all 2 or 4 bytes noted separately)
        schemes.append({
            "name": name, "finite": bool(finite),
            "d_pred_mean_meV": d_mean, "d_pred_median_meV": d_med, "d_pred_p99_meV": d_p99, "d_pred_max_meV": d_max,
            "sample_train_mae_change_meV": float(d_mae), "note": note,
        })
        print(f"{name:32s} | finite={str(finite):5s} | dPred mean={d_mean:10.4f} med={d_med:10.4f} p99={d_p99:10.4f} max={d_max:10.4f} meV | sampleMAE delta={d_mae:+.4f} meV | {note}", flush=True)

    storage_scheme("weights FP32 (compute FP64)", lambda w: w.astype(np.float32).astype(np.float64), lambda w, k: w.astype(np.float32).astype(np.float64), "0.75 MB weights raw")
    storage_scheme("weights BF16 (compute FP64)", to_bf16, lambda w, k: to_bf16(w), "no overflow at 5e7, 2 bytes/weight, ~0.37 MB")
    storage_scheme("weights FP16 naive (compute FP64)", lambda w: w.astype(np.float16).astype(np.float64), lambda w, k: w.astype(np.float16).astype(np.float64), "wt up to 5e7 >> FP16 max 65504 -> overflow")
    storage_scheme("weights FP16 scaled-per-block", lambda w: quant_per_segment(w, [(0, len(w))], "fp16_scaled_seg"), lambda w, k: quant_per_segment(w, seg_slices_for_wt(m, k), "fp16_scaled_seg"), "scale each block to ~30000 before FP16; 2B/w")
    storage_scheme("weights INT8 per-block symmetric", lambda w: quant_per_segment(w, [(0, len(w))], "int8_seg"), lambda w, k: quant_per_segment(w, seg_slices_for_wt(m, k), "int8_seg"), "1 scale per wa / per tor kind; 1B/w")
    storage_scheme("weights INT8 group-256 symmetric", lambda w: quant_per_segment(w, [(0, len(w))], "int8_g", 256), lambda w, k: quant_per_segment(w, seg_slices_for_wt(m, k), "int8_g", 256), "1 scale per 256 weights; ~1.01B/w")
    # Mixed: quantize wa only vs wt only
    storage_scheme("ONLY wa -> BF16 (wt FP64)", to_bf16, lambda w, k: w, "isolate ACE weights")
    storage_scheme("ONLY wt -> BF16 (wa FP64)", lambda w: w, lambda w, k: to_bf16(w), "isolate torsion/walk weights")

    # Compute precision scheme (weights stored FP32 or BF16, dot product in FP32)
    for nm, fn in [("FP32 weights + FP32 compute", lambda w: w.astype(np.float32).astype(np.float64)),
                   ("BF16 weights + FP32 compute", to_bf16)]:
        wa_q = {k: fn(wa0[k]) for k in range(n_models)}
        wt_q = {k: fn(wt0[k]) for k in range(n_models)}
        pq = forward(wa_q, wt_q, compute32=True)
        dp = (pq - pred_ref) * 1000.0
        mae_ref = np.mean(np.abs(y_true - pred_ref)) * 1000
        d_mae = np.mean(np.abs(y_true - pq)) * 1000 - mae_ref
        schemes.append({
            "name": nm, "finite": True,
            "d_pred_mean_meV": float(np.mean(np.abs(dp))), "d_pred_median_meV": float(np.median(np.abs(dp))),
            "d_pred_p99_meV": float(np.percentile(np.abs(dp), 99)), "d_pred_max_meV": float(np.max(np.abs(dp))),
            "sample_train_mae_change_meV": float(d_mae), "note": "features & weights FP32, matmul FP32",
        })
        print(f"{nm:32s} | dPred mean={np.mean(np.abs(dp)):10.4f} med={np.median(np.abs(dp)):10.4f} p99={np.percentile(np.abs(dp),99):10.4f} max={np.max(np.abs(dp)):10.4f} meV | sampleMAE delta={d_mae:+.4f} meV", flush=True)

    # Lossless storage sizes
    print("\n=== Model container sizes (see README for lossless vs near-lossless vs lossy rows) ===")
    all_keys = m.files
    size_rows = []
    _szdir = Path(tempfile.mkdtemp(prefix="qsz_"))
    raw_npz = _szdir / "_tmp_uncompressed_size.npz"
    np.savez(raw_npz, **{k: m[k] for k in all_keys})
    size_rows.append(("current uncompressed float64+int64 npz", raw_npz.stat().st_size / 1e6))
    raw_npz.unlink()
    comp_npz = _szdir / "_tmp_compressed_size.npz"
    np.savez_compressed(comp_npz, **{k: m[k] for k in all_keys})
    size_rows.append(("np.savez_compressed (FP64+int64, lossless!)", comp_npz.stat().st_size / 1e6))
    comp_npz.unlink()

    # int32 cm + float32 weights compressed
    d_fp32_idx32 = {}
    for k in all_keys:
        a = m[k]
        if k.startswith("cm_"):
            a = a.astype(np.int32)
        elif k.startswith("wa") or k.startswith("wt"):
            a = a.astype(np.float32)
        d_fp32_idx32[k] = a
    np.savez_compressed(comp_npz, **d_fp32_idx32)
    size_rows.append(("compressed + cm int32 + weights FP32", comp_npz.stat().st_size / 1e6))
    # uint16 cm (shift +1 to map -1->0, max 14500) + bf16 weights stored as uint16 bit pattern
    d_u16 = {}
    for k in all_keys:
        a = m[k]
        if k.startswith("cm_"):
            a = (a + 1).astype(np.uint16)
        elif k.startswith("wa") or k.startswith("wt"):
            a = a.astype(np.float32).view(np.uint32)[:, :1].copy() if False else (a.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)  # approximate bf16 bits note
        d_u16[k] = a
    # proper BF16 bit extraction (round to nearest even) for size estimate:
    for k in all_keys:
        if k.startswith("wa") or k.startswith("wt"):
            x = m[k].astype(np.float32)
            bits = x.view(np.uint32)
            q = (bits + (0x7FFF + (bits & 1))) & 0xFFFF0000
            d_u16[k] = (q >> 16).astype(np.uint16)
    np.savez_compressed(comp_npz, **d_u16)
    size_rows.append(("compressed + cm uint16 + weights BF16 (bits as uint16)", comp_npz.stat().st_size / 1e6))
    comp_npz.unlink()

    for label, sz in size_rows:
        print(f"  {label:52s}: {sz:.3f} MB")

    shutil.rmtree(_szdir, ignore_errors=True)

    out = {
        "sample_n_mols": int(len(idx)),
        "source_formal_submission": "track2_formal_040_seed0",
        "note": "Post-hoc quantization experiment on train-molecule geometries only. No test/val access, frozen models untouched.",
        "baseline_sample_train_mae_meV": float(np.mean(np.abs(y_true - pred_ref)) * 1000),
        "crosscheck_vs_official_predict_max_diff_meV": max_vs_official,
        "schemes": schemes,
        "lossless_size_estimates_mb": [{"scheme": a, "mb": b} for a, b in size_rows],
    }
    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nSaved", out_p)


if __name__ == "__main__":
    main()
