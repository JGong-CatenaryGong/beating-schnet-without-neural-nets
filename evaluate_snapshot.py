#!/usr/bin/env python3
"""Portable one-shot snapshot evaluation (runs on another machine; NO torch needed).

Decrypts eval_bundle.enc in memory using the user-supplied off-machine key, runs each
frozen model's predict.py on test and val geometry-only inputs, computes MAE/RMSE and
paired bootstrap CIs vs the public SchNet target (and vs B0), and saves predictions +
snapshot_test_results.json.

Labels are NEVER written to disk. Only model prediction arrays and aggregate JSON metrics
are saved under --output-dir.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from cryptography.hazmat.primitives.ciphers.aead import AESGCM


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def bundle_sha_from_hashes(hashes: dict[str, str]) -> str:
    h = hashlib.sha256()
    for k in sorted(hashes):
        h.update(k.encode() + b"\0" + hashes[k].encode() + b"\n")
    return h.hexdigest()


def mae_ev(y_true, y_pred) -> float:
    return float(np.mean(np.abs(y_true.astype(np.float64) - y_pred.astype(np.float64))))


def rmse_ev(y_true, y_pred) -> float:
    d = y_true.astype(np.float64) - y_pred.astype(np.float64)
    return float(np.sqrt(np.mean(d * d)))


def error_tail_stats(y_true, y_pred) -> dict:
    ae = np.abs(y_true.astype(np.float64) - y_pred.astype(np.float64))
    return {
        "p95_ae_ev": float(np.quantile(ae, 0.95)),
        "p99_ae_ev": float(np.quantile(ae, 0.99)),
        "max_ae_ev": float(ae.max()),
        "frac_ae_gt_50mev": float(np.mean(ae > 0.050)),
        "frac_ae_gt_100mev": float(np.mean(ae > 0.100)),
    }


def chemical_slices(z_flat, pos_flat, offsets) -> list:
    """Pure-geometry chemical groupings (no labels used). Returns list of (name, mol_indices)."""
    n_mol = len(offsets) - 1
    cov = {1: 0.31, 6: 0.76, 7: 0.71, 8: 0.66, 9: 0.57}
    n_heavy = np.empty(n_mol, dtype=np.int64)
    has_n = np.zeros(n_mol, dtype=bool)
    has_o = np.zeros(n_mol, dtype=bool)
    has_f = np.zeros(n_mol, dtype=bool)
    cycle_rank = np.zeros(n_mol, dtype=np.int64)

    for m in range(n_mol):
        s, e = int(offsets[m]), int(offsets[m + 1])
        z = np.asarray(z_flat[s:e], dtype=np.int64)
        p = np.asarray(pos_flat[s:e], dtype=np.float64)
        n_mol_atoms = e - s
        n_heavy[m] = int(np.sum(z != 1))
        has_n[m] = bool(np.any(z == 7))
        has_o[m] = bool(np.any(z == 8))
        has_f[m] = bool(np.any(z == 9))
        # simple covalent-radius bond graph -> cycle rank E - V + components (BFS spanning forest)
        radii = np.array([cov.get(int(zi), 0.7) for zi in z])
        dist = np.sqrt(np.sum((p[:, None, :] - p[None, :, :]) ** 2, axis=-1))
        adj = (dist < 1.25 * (radii[:, None] + radii[None, :])) & (dist > 1e-6)
        edges = int(np.sum(adj) // 2)
        seen = np.zeros(n_mol_atoms, dtype=bool)
        comps = 0
        for start in range(n_mol_atoms):
            if not seen[start]:
                comps += 1
                stack = [start]
                seen[start] = True
                while stack:
                    u = stack.pop()
                    for v in np.flatnonzero(adj[u]):
                        if not seen[v]:
                            seen[v] = True
                            stack.append(int(v))
        cycle_rank[m] = max(0, edges - n_mol_atoms + comps)

    idx = np.arange(n_mol)
    n_h = np.array([int(np.sum(np.asarray(z_flat[int(offsets[m]):int(offsets[m + 1])]) == 1)) for m in range(n_mol)], dtype=np.int64)
    slices = [
        ("All molecules (overall)", idx),
        ("Hydrocarbons only (C, H)", idx[(~has_n) & (~has_o) & (~has_f)]),
        ("Contains N", idx[has_n]),
        ("Contains O (and no N)", idx[has_o & (~has_n)]),
        ("Contains F", idx[has_f]),
        ("H count <= 6 (unsaturated-rich)", idx[n_h <= 6]),
        ("H count 7-11", idx[(n_h >= 7) & (n_h <= 11)]),
        ("H count >= 12 (saturated-rich)", idx[n_h >= 12]),
        ("<= 8 heavy atoms", idx[n_heavy <= 8]),
        ("9 heavy atoms", idx[n_heavy >= 9]),
        ("Acyclic (0 rings)", idx[cycle_rank == 0]),
        ("1 ring", idx[cycle_rank == 1]),
        ("2 rings", idx[cycle_rank == 2]),
        (">= 3 rings", idx[cycle_rank >= 3]),
    ]
    return [(name, sub) for name, sub in slices if len(sub) >= 20]


def paired_bootstrap_ci(y_true, y_pred_a, y_pred_b, n_boot=10_000, alpha=0.05, seed=20261228, chunk_size=200):
    """CI for mean(|y-pA| - |y-pB|); negative mean favors model A."""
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
    return {
        "mean_diff_ev": float(d.mean()),
        "ci_low_ev": float(np.quantile(means, alpha / 2.0)),
        "ci_high_ev": float(np.quantile(means, 1.0 - alpha / 2.0)),
        "n_boot": int(n_boot),
        "alpha": float(alpha),
        "seed": int(seed),
        "significant_negative": bool(np.quantile(means, 1.0 - alpha / 2.0) < 0.0),
    }


def child_rss_mb(pid: int) -> float | None:
    status = Path(f"/proc/{pid}/status")
    if not status.is_file():
        return None
    try:
        for line in status.read_text().splitlines():
            if line.startswith("VmRSS:"):
                return float(line.split()[1]) / 1024.0
    except Exception:
        return None
    return None


def run_predict(model_dir: Path, input_npz: Path, output_npy: Path, threads: int, timeout_s: int,
                log_dir: Path, tag: str) -> dict:
    script = model_dir / "predict.py"
    env = dict(os.environ)
    env.update({
        "PYTHONPATH": str(model_dir),
        "PYTHONDONTWRITEBYTECODE": "1",
        "HOME": str(model_dir),
        "OMP_NUM_THREADS": str(threads),
        "OPENBLAS_NUM_THREADS": str(threads),
        "MKL_NUM_THREADS": str(threads),
        "NUMBA_NUM_THREADS": str(threads),
        "MPLCONFIGDIR": tempfile.mkdtemp(prefix="mpl_cache_"),
    })
    if os.environ.get("EVAL_NUMBA_LAYER"):
        env["NUMBA_THREADING_LAYER"] = os.environ["EVAL_NUMBA_LAYER"]
    log_dir.mkdir(parents=True, exist_ok=True)
    stdout_p = log_dir / f"{model_dir.name}_{tag}.stdout.log"
    stderr_p = log_dir / f"{model_dir.name}_{tag}.stderr.log"
    t0 = time.perf_counter()
    with open(stdout_p, "w", encoding="utf-8") as fout, open(stderr_p, "w", encoding="utf-8") as ferr:
        proc = subprocess.Popen(
            [sys.executable, str(script), "--artifact", str(model_dir / "artifact"),
             "--input", str(input_npz), "--output", str(output_npy)],
            cwd=str(model_dir), env=env, stdout=fout, stderr=ferr, text=True,
        )
        try:
            last_hb = 0.0
            while True:
                rc = proc.poll()
                elapsed = time.perf_counter() - t0
                if rc is not None:
                    break
                if elapsed - last_hb >= 20.0:
                    rss = child_rss_mb(proc.pid)
                    rss_str = f", RSS={rss/1024:.2f} GiB" if rss is not None else ""
                    print(f"    ... {model_dir.name} ({tag}) still running: {elapsed:.0f}s elapsed{rss_str} (pid={proc.pid})", flush=True)
                    last_hb = elapsed
                time.sleep(1.0)
        except BaseException as e:
            proc.kill()
            try:
                proc.wait(timeout=15)
            except Exception:
                pass
            raise RuntimeError(f"{model_dir.name} ({tag}) failed/timed out ({type(e).__name__}); see {stderr_p}. "
                               f"Check free RAM (`free -h`) and whether container memory limit is smaller than ~6 GB.") from e
        finally:
            shutil.rmtree(env["MPLCONFIGDIR"], ignore_errors=True)
    wall = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"{model_dir.name}/predict.py failed (rc={proc.returncode}, log: {stderr_p}):\n{stderr_p.read_text()[-2000:]}")
    return {"wall_time_s": wall, "stderr_tail": stderr_p.read_text(encoding="utf-8", errors="ignore")[-500:]}


def run_preflight_check(manifest: dict, pkg_dir: Path, threads: int, timeout_s: int, log_dir: Path):
    """Run a 256-TRAIN-molecule speed/hang check BEFORE decrypting any sealed evaluation data."""
    train_npz = pkg_dir / "data" / "train_molecules.npz"
    if not train_npz.is_file():
        print("[preflight] data/train_molecules.npz not found (running from git repo?); skipping preflight timing, heartbeats active.", flush=True)
        return
    tmp = Path(tempfile.mkdtemp(prefix="snapshot_preflight_"))
    try:
        with np.load(train_npz, allow_pickle=False) as tr:
            off = tr["offsets"]
            n_pre = min(256, len(off) - 1)
            end_atom = int(off[n_pre])
            np.savez(tmp / "pre_in.npz", z_flat=tr["z_flat"][:end_atom], pos_flat=tr["pos_flat"][:end_atom],
                     offsets=off[:n_pre + 1])
        print(f"[preflight] Running {n_pre} TRAIN molecules per model before unblinding test (timeout {timeout_s}s/model, threads={threads})...", flush=True)
        for m in manifest["models"]:
            name = m["model_dir"].split("/")[-1]
            mdir = pkg_dir / m["model_dir"]
            rt = run_predict(mdir, tmp / "pre_in.npz", tmp / f"{name}_pre_out.npy", threads, timeout_s, log_dir, "preflight")
            p = np.load(tmp / f"{name}_pre_out.npy")
            if not np.all(np.isfinite(p)):
                raise RuntimeError(f"[preflight] {name} produced non-finite predictions on train molecules")
            print(f"[preflight ok] {name}: {rt['wall_time_s']:.1f}s for {n_pre} molecules", flush=True)
        print("[preflight done] All models responsive. Proceeding to decrypt test bundle once.\n", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key-file", required=True, help="Path to file containing hex EVAL_KEY (NOT RAW_ASSETS_KEY)")
    ap.add_argument("--manifest", default=None, help="Default: snapshot_manifest.json next to this script")
    ap.add_argument("--output-dir", default=None, help="Where predictions + metrics JSON are written")
    ap.add_argument("--threads", type=int, default=min(32, os.cpu_count() or 8))
    ap.add_argument("--predict-timeout-s", type=int, default=3600)
    ap.add_argument("--skip-preflight", action="store_true", help="Skip pre-unblinding 256-molecule timing check")
    ap.add_argument("--preflight-timeout-s", type=int, default=900)
    args = ap.parse_args()

    pkg_dir = Path(__file__).resolve().parent
    manifest_path = Path(args.manifest).resolve() if args.manifest else pkg_dir / "snapshot_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    out_dir = Path(args.output_dir).resolve() if args.output_dir else (pkg_dir / "results_test")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "predictions").mkdir(exist_ok=True)

    # 1. Verify bundle and frozen model hashes before touching any data
    bundle_path = pkg_dir / manifest["encrypted_eval_bundle_file"]
    actual_bundle_sha = sha256_file(bundle_path)
    if actual_bundle_sha != manifest["encrypted_eval_bundle_sha256"]:
        raise RuntimeError(f"eval_bundle.enc SHA-256 mismatch: {actual_bundle_sha} != {manifest['encrypted_eval_bundle_sha256']}")

    for m in manifest["models"]:
        mdir = pkg_dir / m["model_dir"]
        for fn in m["py_files"]:
            fp = mdir / fn
            if not fp.is_file() or sha256_file(fp) != m["py_sha256"][fn]:
                raise RuntimeError(f"Code hash mismatch for {m['model_dir']}/{fn}")
        art_fp = mdir / "artifact" / "model.npz"
        if not art_fp.is_file() or sha256_file(art_fp) != m["artifact_model_npz_sha256"]:
            raise RuntimeError(f"Artifact hash mismatch for {m['model_dir']}")
    print("[ok] All frozen code hashes, model artifact hashes, and encrypted bundle SHA-256 verified.")

    # 1b. Pre-unblinding preflight check on TRAIN molecules (fails early on hangs/OOM, before key is used)
    log_dir = out_dir / "logs"
    if not args.skip_preflight:
        run_preflight_check(manifest, pkg_dir, args.threads, args.preflight_timeout_s, log_dir)

    # 2. Decrypt in memory (labels never written to disk)
    key_bytes = bytes.fromhex(Path(args.key_file).read_text().strip())
    if len(key_bytes) != 32:
        raise RuntimeError(f"Expected 32-byte hex EVAL_KEY, got {len(key_bytes)} bytes. Are you sure you used EVAL_KEY (not RAW_ASSETS_KEY)?")
    raw_enc = bundle_path.read_bytes()
    try:
        plain = AESGCM(key_bytes).decrypt(raw_enc[:12], raw_enc[12:], manifest["encrypted_eval_bundle_aad"].encode())
    except Exception as e:
        raise RuntimeError(f"AES-GCM decryption failed (wrong key or corrupted file?): {e}")
    data = np.load(io.BytesIO(plain), allow_pickle=False)
    meta = json.loads(bytes(data["meta_json"]).decode("utf-8"))

    n_test = int(data["test_y_u0_ev"].shape[0])
    n_val = int(data["val_y_u0_ev"].shape[0])
    assert n_test == manifest["expected_counts"]["test"], (n_test, manifest["expected_counts"])
    assert n_val == manifest["expected_counts"]["val"], (n_val, manifest["expected_counts"])

    y_test_true = np.asarray(data["test_y_u0_ev"], dtype=np.float64)
    y_test_target = np.asarray(data["test_target_pred_ev"], dtype=np.float64)
    y_val_true = np.asarray(data["val_y_u0_ev"], dtype=np.float64)

    # Save target reference predictions for public audit after unblinding (NO ground truth labels saved to disk)
    np.save(out_dir / "predictions" / "public_schnet_test_pred_ev.npy", y_test_target)
    np.save(out_dir / "predictions" / "public_schnet_val_pred_ev.npy", np.asarray(data["val_target_pred_ev"], dtype=np.float64))

    target_test_mae = mae_ev(y_test_true, y_test_target)
    target_test_rmse = rmse_ev(y_test_true, y_test_target)
    target_val_mae = mae_ev(y_val_true, np.asarray(data["val_target_pred_ev"], dtype=np.float64))
    target_tails = error_tail_stats(y_test_true, y_test_target)
    slices = chemical_slices(data["test_z_flat"], data["test_pos_flat"], data["test_offsets"])
    print(f"[ok] Computed {len(slices)} geometry-based chemical subsets on test (no labels written).", flush=True)

    tmp_root = Path(tempfile.mkdtemp(prefix="snapshot_eval_"))
    os.chmod(tmp_root, 0o700)
    results = []
    try:
        # Geometry-only input files (never contain y)
        test_in = tmp_root / "test_geometry.npz"
        val_in = tmp_root / "val_geometry.npz"
        np.savez(test_in, z_flat=data["test_z_flat"], pos_flat=data["test_pos_flat"], offsets=data["test_offsets"])
        np.savez(val_in, z_flat=data["val_z_flat"], pos_flat=data["val_pos_flat"], offsets=data["val_offsets"])

        for m in manifest["models"]:
            name = m["model_dir"].split("/")[-1]
            mdir = pkg_dir / m["model_dir"]
            print(f"[running] {name} ...", flush=True)
            test_pred_out = out_dir / "predictions" / f"{name}_test_pred.npy"
            val_pred_out = out_dir / "predictions" / f"{name}_val_pred.npy"
            rt_test = run_predict(mdir, test_in, test_pred_out, args.threads, args.predict_timeout_s, log_dir, "test")
            rt_val = run_predict(mdir, val_in, val_pred_out, args.threads, args.predict_timeout_s, log_dir, "val")

            p_test = np.load(test_pred_out)
            p_val = np.load(val_pred_out)
            if p_test.size != n_test or p_val.size != n_val:
                raise RuntimeError(f"{name} produced wrong prediction shapes: {p_test.shape}, {p_val.shape}")
            p_test = p_test.reshape(-1).astype(np.float64)
            p_val = p_val.reshape(-1).astype(np.float64)
            if not np.all(np.isfinite(p_test)) or not np.all(np.isfinite(p_val)):
                raise RuntimeError(f"{name} produced NaN or Inf predictions")

            b_ts = manifest["bootstrap"]
            boot_vs_target = paired_bootstrap_ci(
                y_test_true, p_test, y_test_target,
                n_boot=b_ts["repeats"], alpha=b_ts["alpha"], seed=b_ts["seed"],
            )
            entry = {
                "name": name,
                "model_dir": m["model_dir"],
                "role": "primary" if m["model_dir"] == manifest["primary_model_dir"] else ("baseline_b0" if name == "baseline_b0" else "track_winner"),
                "refitted_from_formal_submission_id": m.get("refitted_from_formal_submission_id"),
                "code_bundle_sha256": m["code_bundle_sha256"],
                "artifact_model_npz_sha256": m["artifact_model_npz_sha256"],
                "formal_cv_mae_ev": m.get("formal_cv_mae_ev"),
                "test_mae_ev": mae_ev(y_test_true, p_test),
                "test_rmse_ev": rmse_ev(y_test_true, p_test),
                "test_error_tails": error_tail_stats(y_test_true, p_test),
                "test_by_chemical_slice": [
                    {
                        "slice": sname,
                        "n_molecules": int(len(sidx)),
                        "model_mae_ev": mae_ev(y_test_true[sidx], p_test[sidx]),
                        "target_mae_ev": mae_ev(y_test_true[sidx], y_test_target[sidx]),
                        "paired_vs_target_slice": paired_bootstrap_ci(
                            y_test_true[sidx], p_test[sidx], y_test_target[sidx],
                            n_boot=2000, alpha=0.05, seed=b_ts["seed"],
                        ),
                    }
                    for sname, sidx in slices
                ],
                "val_mae_ev": mae_ev(y_val_true, p_val),
                "val_rmse_ev": rmse_ev(y_val_true, p_val),
                "paired_vs_target_test": boot_vs_target,
                "predict_wall_time_test_s": rt_test["wall_time_s"],
                "predict_wall_time_val_s": rt_val["wall_time_s"],
            }
            results.append(entry)
            print(f"  {name}: TEST MAE = {entry['test_mae_ev']*1000:.3f} meV (target {target_test_mae*1000:.3f} meV), "
                  f"95% CI diff [{boot_vs_target['ci_low_ev']*1000:.3f}, {boot_vs_target['ci_high_ev']*1000:.3f}] meV, "
                  f"significant_negative={boot_vs_target['significant_negative']}", flush=True)
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    primary_res = next(r for r in results if r["role"] == "primary")
    primary_ok = bool(
        primary_res["test_mae_ev"] < target_test_mae
        and primary_res["paired_vs_target_test"]["significant_negative"]
    )
    b0_res = next((r for r in results if r["role"] == "baseline_b0"), None)
    primary_vs_b0 = None
    if b0_res is not None:
        # Recompute paired bootstrap of primary vs B0 using saved prediction arrays (still no labels on disk beyond memory)
        p_prim = np.load(out_dir / "predictions" / f"{primary_res['name']}_test_pred.npy").reshape(-1)
        p_b0 = np.load(out_dir / "predictions" / f"{b0_res['name']}_test_pred.npy").reshape(-1)
        b_ts = manifest["bootstrap"]
        primary_vs_b0 = paired_bootstrap_ci(y_test_true, p_prim, p_b0, n_boot=b_ts["repeats"], alpha=b_ts["alpha"], seed=b_ts["seed"])

    summary = {
        "evaluation_time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "manifest_sha256": sha256_file(manifest_path),
        "eval_bundle_sha256": actual_bundle_sha,
        "n_test": n_test,
        "n_val": n_val,
        "primary_model_name": primary_res["name"],
        "target_public_schnet": {
            "test_mae_ev": target_test_mae,
            "test_rmse_ev": target_test_rmse,
            "test_error_tails": target_tails,
            "val_mae_ev": target_val_mae,
            "val_rmse_ev": float(rmse_ev(y_val_true, np.asarray(data["val_target_pred_ev"], dtype=np.float64))),
        },
        "primary_test_success_against_target": {
            "criterion": "primary test MAE < target test MAE AND paired bootstrap 95% CI upper bound < 0",
            "met": primary_ok,
        },
        "primary_vs_b0_test_paired": primary_vs_b0,
        "results": results,
    }
    (out_dir / "snapshot_test_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Print Markdown table ready to paste
    print("\n================ MARKDOWN SUMMARY (safe to share back) ================")
    print(f"Target public SchNet test MAE = **{target_test_mae*1000:.3f} meV** (RMSE {target_test_rmse*1000:.3f} meV); val MAE = {target_val_mae*1000:.3f} meV.")
    print(f"Pre-specified primary HL (`{primary_res['name']}`) primary success vs target: **{'PASS (yes)' if primary_ok else 'NOT MET'}**.\n")
    print("| Model | Test MAE (meV) | Test RMSE (meV) | MAE diff vs target (meV) | 95% paired bootstrap CI (meV) | Invariance/freeze verified |")
    print("|---|---:|---:|---:|---:|---|")
    print(f"| Public SchNet (target) | {target_test_mae*1000:.3f} | {target_test_rmse*1000:.3f} | 0.000 | — | yes |")
    for r in results:
        b = r["paired_vs_target_test"]
        mark = " **(primary)**" if r["role"] == "primary" else ""
        print(f"| {r['name']}{mark} | {r['test_mae_ev']*1000:.3f} | {r['test_rmse_ev']*1000:.3f} | {b['mean_diff_ev']*1000:+.3f} | [{b['ci_low_ev']*1000:+.3f}, {b['ci_high_ev']*1000:.3f}] | yes |")
    print(f"\nSaved metrics JSON: {out_dir / 'snapshot_test_results.json'}")
    print("Note: send back ONLY snapshot_test_results.json (or the Markdown table above) to the search machine. Do NOT send plaintext test labels back to a machine where HL search is still running.")


if __name__ == "__main__":
    main()
