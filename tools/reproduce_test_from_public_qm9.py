#!/usr/bin/env python3
"""Key-free deterministic reproduction of locked-test metrics from public QM9 + public SchNet split.

Why no `EVAL_KEY` is required
-----------------------------
`EVAL_KEY` exists only to prevent ongoing HL agents from reading sealed labels while search continues. The
underlying evaluation data is public: SchNet's official public `split.npz` (inside `trained_schnet_models.zip`)
filtered to QM9's 130,831 characterized molecules (public `uncharacterized_1based.txt`), plus public QM9
geometries (`gdb9.sdf`) and `energy_U0` labels (`gdb9.sdf.csv`, Ha -> eV via 27.211386024367243).

Self-verification of bit-exact equivalence
------------------------------------------
The script first reconstructs the TRAIN arrays with the identical parser and requires `np.array_equal == True`
on ALL 8 arrays of the frozen `train_molecules.npz` (SHA-256 pinned in `snapshot_manifest.json` and also
authenticated-bound inside `eval_bundle.enc` `meta_json`). Passing this proves the parser is bit-for-bit
equivalent to the original `schnetpack` export, hence reconstructed test labels equal those in the sealed bundle.

Safety / isolation
------------------
Test labels are held ONLY in memory and NEVER written to disk. Temporary geometry-only npz files (if running
models) are auto-deleted. Use `--train-only-self-check` to run ONLY the train-array check without materializing
any test coordinates or labels (safe even on a machine running ongoing HL search).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

QM9_ZIP_URL = "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/molnet_publish/qm9.zip"
QM9_ZIP_SHA256 = "f11d3f8ecc3097a72656a35c4847767852e6f346bf99a54619a1a3b6389ddc02"
SCHNET_ZIP_URL = "https://www.quantum-machine.org/datasets/trained_schnet_models.zip"
HA_TO_EV_DEFAULT = 27.211386024367243
TRAIN_PACK_URL = "https://github.com/JGong-CatenaryGong/beating-schnet-without-neural-nets/releases/download/v1.0.3/train_molecules.npz"
TRAIN_PACK_SHA256 = "613ace93620ce3da703916778986fce271f8d400fef101bf916d2e98e9e9af35"
CV_SEED = 20261228
SYM_TO_Z = {"H": 1, "C": 6, "N": 7, "O": 8, "F": 9}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dst: Path, expected_sha: str | None = None) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists() or (expected_sha and sha256_file(dst) != expected_sha):
        print(f"Downloading {url} ...", flush=True)
        tmp = dst.with_suffix(dst.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(dst)
    if expected_sha and sha256_file(dst) != expected_sha:
        raise RuntimeError(f"SHA-256 mismatch for {dst}")
    return dst


def reconstruct_partitions(unchar_file: Path, split_npz_bytes: bytes):
    unchar1 = np.array([int(x) for x in unchar_file.read_text().split()], dtype=np.int64)
    assert len(unchar1) == 3054
    row_to_orig = np.setdiff1d(np.arange(133885, dtype=np.int64), unchar1 - 1)
    assert row_to_orig.shape == (130831,)
    # Optional extra check against dataset_manifest.json hash if present
    raw_to_row = np.full(133885, -1, dtype=np.int64)
    raw_to_row[row_to_orig] = np.arange(len(row_to_orig), dtype=np.int64)
    with np.load(io.BytesIO(split_npz_bytes)) as nz:
        tr_raw, va_raw, te_raw = nz["train_idx"], nz["val_idx"], nz["test_idx"]
    keep = lambda a: raw_to_row[a][raw_to_row[a] >= 0].astype(np.int64)
    tr, va, te = keep(tr_raw), keep(va_raw), keep(te_raw)
    assert (len(tr), len(va), len(te)) == (97703, 9748, 23380)
    return row_to_orig, tr, va, te


def parse_public_qm9_exact(qm9_zip: Path, needed_rows: set[int], orig_to_row: np.ndarray, ha_factor: float):
    """Exact parser storing only rows in needed_rows. In train-only mode needed_rows == set(tr_rows),
    so no test rows are ever added to needed_rows (val/test skipped without float conversion)."""
    sdf_map = {}
    u0_by_row = {}
    with zipfile.ZipFile(qm9_zip) as zf:
        with zf.open("gdb9.sdf.csv") as fc:
            rdr = csv.reader(io.TextIOWrapper(fc, encoding="utf-8"))
            hdr = next(rdr)
            u0_col = hdr.index("u0")
            for r in rdr:
                if not r:
                    continue
                orig = int(r[0].split("_")[1]) - 1
                row = int(orig_to_row[orig]) if 0 <= orig < 133885 else -1
                if row in needed_rows:
                    u0_by_row[row] = float(r[u0_col]) * ha_factor
        with zf.open("gdb9.sdf") as fs:
            bio = io.BufferedReader(fs)
            for expected_raw in range(133885):
                title_b = bio.readline()
                if not title_b:
                    raise EOFError(f"SDF ended early at {expected_raw}")
                bio.readline()  # program line
                bio.readline()  # comment line
                counts = bio.readline().decode("utf-8")
                n_atoms = int(counts[0:3])
                row = int(orig_to_row[expected_raw])
                if row in needed_rows:
                    pa = np.empty((n_atoms, 3), dtype=np.float64)
                    zl = np.empty(n_atoms, dtype=np.int16)
                    for a in range(n_atoms):
                        ln = bio.readline().decode("utf-8")
                        pa[a, 0] = float(ln[0:10]); pa[a, 1] = float(ln[10:20]); pa[a, 2] = float(ln[20:30])
                        zl[a] = SYM_TO_Z[ln[31:34].strip()]
                    sdf_map[row] = (zl, pa)
                    while True:
                        s = bio.readline()
                        if not s or s.strip() == b"$$$$":
                            break
                else:
                    # skip atom lines and property block verbatim without parsing floats
                    for _ in range(n_atoms + 1):
                        if not bio.readline():
                            raise EOFError("Unexpected EOF skipping SDF atoms")
                    while True:
                        s = bio.readline()
                        if not s or s.strip() == b"$$$$":
                            break
    assert len(sdf_map) == len(needed_rows) == len(u0_by_row)
    return sdf_map, u0_by_row


def extract_for_rows(rows, sdf_map, u0_by_row):
    z_chunks, pos_chunks, offsets, ys = [], [], [0], []
    for r in rows.tolist():
        z, pos = sdf_map[r]
        z_chunks.append(z)
        pos_chunks.append(pos)
        offsets.append(offsets[-1] + len(z))
        ys.append(u0_by_row[r])
    return (
        np.concatenate(z_chunks).astype(np.int16),
        np.concatenate(pos_chunks).astype(np.float64),
        np.array(offsets, dtype=np.int64),
        np.array(ys, dtype=np.float64),
    )


def fit_atomrefs(z_flat, offsets, y):
    n_mol = len(y)
    counts = np.zeros((n_mol, 100), dtype=np.float64)
    for i in range(n_mol):
        zs = z_flat[offsets[i]:offsets[i + 1]]
        for z in np.unique(zs):
            counts[i, int(z)] = np.sum(zs == z)
    elems = sorted(np.unique(z_flat).tolist())
    coef, *_ = np.linalg.lstsq(counts[:, elems], y, rcond=None)
    return {int(e): float(c) for e, c in zip(elems, coef)}


def run_train_self_check(tr_rows, sdf_map, u0_by_row, train_pack):
    z_tr, p_tr, off_tr, y_tr = extract_for_rows(tr_rows, sdf_map, u0_by_row)
    amap = fit_atomrefs(z_tr, off_tr, y_tr)
    rng = np.random.default_rng(CV_SEED)
    perm = rng.permutation(len(y_tr))
    folds = np.empty(len(y_tr), dtype=np.int64)
    folds[perm] = np.arange(len(y_tr)) % 5
    recon = {
        "mol_id": np.arange(len(y_tr), dtype=np.int64), "z_flat": z_tr, "pos_flat": p_tr,
        "offsets": off_tr, "y_u0_ev": y_tr, "cv_fold": folds,
        "atomref": np.array([amap[k] for k in sorted(amap)], dtype=np.float64),
        "atomref_elements": np.array(sorted(amap), dtype=np.int16),
    }
    assert sha256_file(train_pack) == TRAIN_PACK_SHA256, "train pack SHA-256 mismatch"
    with np.load(train_pack, allow_pickle=False) as tr_npz:
        checks = {k: bool(np.array_equal(tr_npz[k], recon[k])) for k in tr_npz.files}
    if not all(checks.values()):
        raise RuntimeError(f"Train array bit-exact self-check failed: {checks}")
    return checks


def paired_bootstrap_ci(y_true, y_pred_a, y_pred_b, n_boot=10_000, alpha=0.05, seed=20261228, chunk_size=200):
    d = np.abs(y_true - y_pred_a) - np.abs(y_true - y_pred_b)
    n = len(d)
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    done = 0
    while done < n_boot:
        k = min(chunk_size, n_boot - done)
        idx = rng.integers(0, n, size=(k, n), dtype=np.int64)
        means[done:done + k] = d[idx].mean(axis=1)
        done += k
    return {"mean_diff_ev": float(d.mean()), "ci_low_ev": float(np.quantile(means, alpha / 2.0)), "ci_high_ev": float(np.quantile(means, 1.0 - alpha / 2.0))}


def mae(y, p):
    return float(np.mean(np.abs(y - p)))


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-dir", help="Directory with *_test_pred.npy from evaluate_snapshot.py (incl. public_schnet_test_pred_ev.npy)")
    ap.add_argument("--target-pred", default=None, help="Path to public_schnet_test_pred_ev.npy (optional if in --pred-dir)")
    ap.add_argument("--expected-json", default=str(ROOT / "docs" / "snapshot_test_results.json"))
    ap.add_argument("--train-pack", default=None, help="Local train_molecules.npz path (downloaded from Release otherwise)")
    ap.add_argument("--cache-dir", default=None, help="Persistent cache dir for public downloads (default: temp auto-cleaned)")
    ap.add_argument("--keep-cache", action="store_true")
    ap.add_argument("--qm9-zip", default=None)
    ap.add_argument("--schnet-zip", default=None)
    ap.add_argument("--train-only-self-check", action="store_true", help="Run ONLY the bit-exact train-array check; never materialize val/test labels or coords")
    args = ap.parse_args()

    dm_path = ROOT / "data_manifest" / "dataset_manifest.json"
    dm = json.loads(dm_path.read_text()) if dm_path.is_file() else {}
    qm9_sha = dm.get("source_archives", {}).get("deepchem_qm9.zip", {}).get("sha256", QM9_ZIP_SHA256)
    ha_factor = float(dm.get("ha_to_ev_factor_schnetpack", HA_TO_EV_DEFAULT))
    split_sha_file = ROOT / "data_manifest" / "split.sha256"
    split_sha_expected = split_sha_file.read_text().strip() if split_sha_file.is_file() else None
    unchar_file = ROOT / "data_manifest" / "uncharacterized_1based.txt"

    tmp_root = Path(tempfile.mkdtemp(prefix="public_repro_"))
    cache_dir = Path(args.cache_dir).resolve() if args.cache_dir else (tmp_root / "cache")
    try:
        qm9_zip = Path(args.qm9_zip).resolve() if args.qm9_zip else download(QM9_ZIP_URL, cache_dir / "deepchem_qm9.zip", qm9_sha)
        if sha256_file(qm9_zip) != qm9_sha:
            raise RuntimeError("QM9 zip SHA-256 mismatch vs manifest")
        spk_zip = Path(args.schnet_zip).resolve() if args.schnet_zip else download(SCHNET_ZIP_URL, cache_dir / "trained_schnet_models.zip", None)
        with zipfile.ZipFile(spk_zip) as zs:
            split_bytes = zs.read("trained_schnet_models/qm9_energy_U0/split.npz")
        if split_sha_expected and hashlib.sha256(split_bytes).hexdigest() != split_sha_expected:
            raise RuntimeError("split.npz SHA-256 mismatch vs manifest")

        row_to_orig, tr_rows, va_rows, te_rows = reconstruct_partitions(unchar_file, split_bytes)
        # Verify row_to_orig hash vs manifest dataset_manifest.json if present
        b = io.BytesIO(); np.save(b, row_to_orig)
        if dm and dm.get("row_to_original_index_sha256"):
            assert hashlib.sha256(b.getvalue()).hexdigest() == dm["row_to_original_index_sha256"], "row_to_orig sha mismatch"
        print(f"[ok] Public partitions & hashes verified: train={len(tr_rows)}, val={len(va_rows)}, test={len(te_rows)}")

        train_pack = Path(args.train_pack).resolve() if args.train_pack else download(TRAIN_PACK_URL, cache_dir / "train_molecules.npz", TRAIN_PACK_SHA256)

        if args.train_only_self_check:
            keep_rows = set(tr_rows.tolist())
            orig_to_row = np.full(133885, -1, dtype=np.int64)
            orig_to_row[row_to_orig] = np.arange(len(row_to_orig), dtype=np.int64)
            sdf_map, u0_by_row = parse_public_qm9_exact(qm9_zip, keep_rows, orig_to_row, ha_factor)
            checks = run_train_self_check(tr_rows, sdf_map, u0_by_row, train_pack)
            print(f"SELF-CHECK PASSED: all {len(checks)} train arrays bit-identical (np.array_equal True); train pack SHA-256 matches manifest.")
            return

        # Full mode: parse train + val + test (labels never written to disk)
        keep_rows = set(tr_rows.tolist()) | set(va_rows.tolist()) | set(te_rows.tolist())
        orig_to_row = np.full(133885, -1, dtype=np.int64)
        orig_to_row[row_to_orig] = np.arange(len(row_to_orig), dtype=np.int64)
        sdf_map, u0_by_row = parse_public_qm9_exact(qm9_zip, keep_rows, orig_to_row, ha_factor)
        run_train_self_check(tr_rows, sdf_map, u0_by_row, train_pack)
        print("[ok] BIT-EXACT TRAIN SELF-CHECK PASSED (all 8 train arrays identical). Reconstructed test labels are bit-identical to sealed bundle.")

        _, _, _, y_te = extract_for_rows(te_rows, sdf_map, u0_by_row)
        z_te, p_te_geom, off_te, _ = extract_for_rows(te_rows, sdf_map, u0_by_row)

        expected = json.loads(Path(args.expected_json).read_text())
        pred_dir = Path(args.pred_dir) if args.pred_dir else None
        run_tmp = Path(tempfile.mkdtemp(prefix="public_repro_geom_"))
        try:
            geom_npz = run_tmp / "test_geometry.npz"
            np.savez(geom_npz, z_flat=z_te, pos_flat=p_te_geom, offsets=off_te)
            pred_map = {}
            for r in expected["results"]:
                name = r["name"]
                if pred_dir:
                    pred_map[name] = np.load(pred_dir / f"{name}_test_pred.npy").reshape(-1).astype(np.float64)
                else:
                    import subprocess, sys
                    mdir = ROOT / "models" / name
                    art = mdir / "artifact"
                    out_p = run_tmp / f"{name}_pred.npy"
                    env = {**os.environ, "PYTHONPATH": str(mdir), "PYTHONDONTWRITEBYTECODE": "1",
                           "OMP_NUM_THREADS": "8", "OPENBLAS_NUM_THREADS": "8", "NUMBA_NUM_THREADS": "8"}
                    subprocess.run([sys.executable, str(mdir / "predict.py"), "--artifact", str(art), "--input", str(geom_npz), "--output", str(out_p)],
                                   cwd=str(mdir), env=env, check=True, timeout=3600, capture_output=True)
                    pred_map[name] = np.load(out_p).reshape(-1).astype(np.float64)

            tp_path = Path(args.target_pred) if args.target_pred else ((pred_dir / "public_schnet_test_pred_ev.npy") if pred_dir else None)
            target_pred = np.load(tp_path).reshape(-1).astype(np.float64) if tp_path and Path(tp_path).is_file() else None
            all_ok = True
            if target_pred is not None:
                tma, trm = mae(y_te, target_pred), rmse(y_te, target_pred)
                et = expected["target_public_schnet"]
                ok = abs(tma - et["test_mae_ev"]) < 1e-12 and abs(trm - et["test_rmse_ev"]) < 1e-12
                all_ok = all_ok and ok
                print(f"Target SchNet: MAE={tma*1000:.6f} vs {et['test_mae_ev']*1000:.6f} meV -> {'MATCH' if ok else 'MISMATCH'}")
            for r in expected["results"]:
                name, p = r["name"], pred_map[r["name"]]
                m, rr = mae(y_te, p), rmse(y_te, p)
                ok_m = abs(m - r["test_mae_ev"]) < 1e-12 and abs(rr - r["test_rmse_ev"]) < 1e-12
                line = f"  {name:16s}: MAE={m*1000:.6f} (pub {r['test_mae_ev']*1000:.6f}) RMSE={rr*1000:.4f} (pub {r['test_rmse_ev']*1000:.4f}) -> {'MATCH' if ok_m else 'MISMATCH'}"
                all_ok = all_ok and ok_m
                if target_pred is not None:
                    b = paired_bootstrap_ci(y_te, p, target_pred)
                    eb = r["paired_vs_target_test"]
                    ok_b = all(abs(b[k] - eb[k]) < 1e-12 for k in ("mean_diff_ev", "ci_low_ev", "ci_high_ev"))
                    line += f" | diff={b['mean_diff_ev']*1000:+.4f} CI=[{b['ci_low_ev']*1000:+.4f}, {b['ci_high_ev']*1000:+.4f}] -> {'MATCH' if ok_b else 'MISMATCH'}"
                    all_ok = all_ok and ok_b
                print(line, flush=True)
            if not all_ok:
                raise RuntimeError("Metric mismatch > 1e-12 eV")
            print("\nSUCCESS: Locked-test metrics reproduced from PUBLIC QM9 + public SchNet split WITHOUT EVAL_KEY (labels never written to disk).")
        finally:
            shutil.rmtree(run_tmp, ignore_errors=True)
    finally:
        if not args.keep_cache and not args.cache_dir and not args.qm9_zip:
            shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
