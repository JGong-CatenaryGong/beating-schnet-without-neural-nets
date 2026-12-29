#!/usr/bin/env python3
"""Outer evaluator for HL candidate submissions (Route B, CV-only feedback).

Label isolation design:
- Candidate `train.py` is given ONLY `--train-data` (labels of the training fold subset)
  and `--config` and `--seed`. It NEVER receives validation labels.
- Candidate `predict.py` receives `--input` npz containing ONLY (`z_flat`, `pos_flat`,
  `offsets`) with NO `y_u0_ev` key. Predictions are compared against held-out labels
  held ONLY by this outer script.
- Both train.py and predict.py run inside `hl_guard_runner.py` (nonnn interpreter with
  sys.addaudithook bans on network, subprocess, protected paths, and RLIMIT_AS/RLIMIT_CPU).

Outputs:
- Feedback JSON (ONLY aggregate metrics & timing/resource stats; never per-molecule
  predictions or residuals) written to --feedback-out and printed to stdout.
- Full run record appended to lineage/submissions.jsonl; code snapshot archived under
  lineage/snapshots/<submission_id>/ with SHA-256 hashes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_api.pack import TrainPack  # noqa: E402
from src.data_api.subset import write_subset_from_pack  # noqa: E402
from src.metrics.regression import mae_ev, rmse_ev  # noqa: E402
from scripts.verify_nonnn_audit import audit_dir  # noqa: E402


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def code_hashes_and_bundle(sub_dir: Path):
    files = sorted(p for p in sub_dir.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    hashes = {str(p.relative_to(sub_dir)): sha256_file(p) for p in files}
    h = hashlib.sha256()
    for k in sorted(hashes):
        h.update(k.encode() + b"\0" + hashes[k].encode() + b"\n")
    return hashes, h.hexdigest()


def run_guarded(script: Path, script_args: list[str], cwd: Path, memory_gb: float, timeout_s: int, cores: str, stats_dir: Path, tag: str):
    nonnn_py = str(ROOT / ".venvs" / "nonnn" / "bin" / "python")
    runner = str(ROOT / "scripts" / "hl_guard_runner.py")
    stats_path = stats_dir / f"{tag}_stats.json"
    cmd = [
        nonnn_py, runner,
        "--script", str(script),
        "--cwd", str(cwd),
        "--memory-gb", str(memory_gb),
        "--timeout-s", str(timeout_s),
        "--cpu-seconds", str(int(timeout_s)),
        "--cores", cores,
        "--stats-out", str(stats_path),
        "--args", *script_args,
    ]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s + 60, env=env)
    stats = json.loads(stats_path.read_text()) if stats_path.exists() else {"wall_time_s": 0.0, "child_peak_rss_mb": 0.0}
    return proc.returncode, proc.stdout, proc.stderr, float(stats["wall_time_s"]), float(stats["child_peak_rss_mb"])


def load_flat_input(path):
    d = np.load(path, allow_pickle=False)
    zf, pf, off = d["z_flat"], d["pos_flat"], d["offsets"]
    return [np.asarray(zf[off[i]:off[i + 1]], dtype=np.int64) for i in range(len(off) - 1)], \
        [np.asarray(pf[off[i]:off[i + 1]], dtype=np.float64) for i in range(len(off) - 1)]


def write_custom_input(path, z_list, p_list):
    n = len(z_list)
    off = np.zeros(n + 1, dtype=np.int64)
    off[1:] = np.cumsum([len(z) for z in z_list])
    zf = np.concatenate([np.asarray(z, dtype=np.int16) for z in z_list]) if n else np.zeros(0, dtype=np.int16)
    pf = np.concatenate([np.asarray(p, dtype=np.float64) for p in p_list], axis=0) if n else np.zeros((0, 3))
    np.savez(path, z_flat=zf, pos_flat=pf, offsets=off)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission-dir", required=True)
    ap.add_argument("--submission-id", required=True)
    ap.add_argument("--track", default="track0")
    ap.add_argument("--parent-id", default=None)
    ap.add_argument("--notes", default="")
    ap.add_argument("--model-family", default="")
    ap.add_argument("--mode", choices=["formal", "pilot", "smoke"], default="formal")
    ap.add_argument("--pilot-folds", default="0,1", help="Comma-separated fold ids for pilot mode (default '0,1')")
    ap.add_argument("--smoke-fold", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--config", default=None, help="Optional JSON config file passed to train.py")
    ap.add_argument("--pack", default=str(ROOT / "search/shared_data" / "train_molecules.npz"))
    ap.add_argument("--memory-gb", type=float, default=64.0)
    ap.add_argument("--timeout-per-stage-s", type=int, default=1500)
    ap.add_argument("--cores", default="0-31")
    ap.add_argument("--invariance-atol-ev", type=float, default=1e-5)
    ap.add_argument("--max-formal-per-track", type=int, default=40)
    ap.add_argument("--max-candidate-cv-wall-s", type=float, default=7200.0, help="Max cumulative train+predict wall time across CV folds for a formal candidate")
    ap.add_argument("--max-plausible-mae-ev", type=float, default=5.0, help="Fold holdout MAE above this indicates broken scale/offset bug (train-only atomref itself is ~0.87 eV)")
    ap.add_argument("--feedback-out", default=None)
    ap.add_argument("--skip-key-gate", action="store_true", help="Only for pre-key-deletion developer smoke tests")
    ap.add_argument("--no-record", action="store_true", help="Do not write snapshot or append submissions.jsonl (engineering check only)")
    args = ap.parse_args()

    sub_dir = Path(args.submission_dir).resolve()
    pack_path = Path(args.pack).resolve()

    # Protocol-frozen hard caps: CLI flags may only TIGHTEN limits, never exceed frozen protocol.
    if args.mode == "formal":
        import yaml
        proto_cfg = yaml.safe_load((ROOT / "configs" / "hl_protocol.yaml").read_text())
        task_cfg = yaml.safe_load((ROOT / "configs" / "benchmark_task.yaml").read_text())
        res_cfg = task_cfg["resource_budget"]
        track_cfg = proto_cfg["tracks"]
        hard_formal_cap = int(track_cfg["max_formal_submissions_per_track"])
        args.max_formal_per_track = min(int(args.max_formal_per_track), hard_formal_cap)
        args.memory_gb = min(float(args.memory_gb), float(res_cfg["per_candidate_memory_gb"]))
        max_cores = int(res_cfg["per_candidate_cpu_cores"])
        def _count_cores(spec: str) -> int:
            n = 0
            for part in spec.split(","):
                if "-" in part:
                    a, b = part.split("-")
                    n += max(0, int(b) - int(a) + 1)
                elif part.strip():
                    n += 1
            return n
        if _count_cores(args.cores) > max_cores:
            raise RuntimeError(f"Requested cores '{args.cores}' exceeds protocol per-candidate cap of {max_cores} cores.")
        args.max_candidate_cv_wall_s = min(float(args.max_candidate_cv_wall_s), float(res_cfg["per_candidate_wall_time_hours"]) * 3600.0)

    # 0. Formal budget & lineage enforcement
    if args.mode == "formal" and args.no_record:
        raise RuntimeError("Formal submissions must be recorded in lineage (--no-record is forbidden in formal mode).")

    # 1. Key gate: formal and pilot HL submissions require keys absent on this machine
    key_dir = ROOT / "key_handover"
    if args.mode in ("formal", "pilot") and (not args.skip_key_gate):
        leftover_keys = list(key_dir.glob("*.hex")) if key_dir.exists() else []
        if leftover_keys:
            raise RuntimeError(f"G0 key-custody gate failed: key files still on machine: {leftover_keys}. Handover and delete before HL.")

    # Formal budget / early-stop / sequential ID gate BEFORE creating any snapshot or lineage record
    if args.mode == "formal":
        from src.metrics.budget import compute_track_budget_status
        from scripts.check_track_stop_status import load_formal_records
        bst = compute_track_budget_status(load_formal_records(args.track), max_per_track=args.max_formal_per_track)
        expected_id = f"{args.track}_formal_{bst['next_formal_index']:03d}"
        refusal = None
        if bst["stop"]:
            refusal = {
                "submission_id": args.submission_id,
                "status": "early_stop_triggered" if bst["n_formal"] < args.max_formal_per_track else "formal_budget_exhausted",
                "cv_mae_ev": None, "val_mae_ev": None,
                "error_message": bst["stop_reason"] + " (refusal NOT recorded in formal lineage)",
            }
        elif args.submission_id != expected_id:
            refusal = {
                "submission_id": args.submission_id,
                "status": "bad_submission_sequence",
                "cv_mae_ev": None, "val_mae_ev": None,
                "error_message": f"Expected next formal submission_id '{expected_id}', got '{args.submission_id}' (refusal NOT recorded)",
            }
        if refusal is not None:
            if args.feedback_out:
                Path(args.feedback_out).write_text(json.dumps(refusal, indent=2))
            print(json.dumps(refusal, indent=2))
            return

    # 2. Code snapshot & hashes (before running, to ensure recorded hash matches what executed)
    code_hashes, code_bundle_sha = code_hashes_and_bundle(sub_dir)
    lineage_dir = ROOT / "lineage"
    snap_root = lineage_dir / "snapshots"
    snap_dir = snap_root / args.submission_id
    if not args.no_record:
        if snap_dir.exists():
            raise FileExistsError(f"submission_id already archived: {args.submission_id}")
        snap_dir.mkdir(parents=True)
        for rel in code_hashes:
            dst = snap_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(sub_dir / rel, dst)
    else:
        snap_dir = ROOT / ".cache" / "test_runs" / "nolock_snap" / args.submission_id
        snap_dir.mkdir(parents=True, exist_ok=True)

    # 3. Static non-neural audit
    audit = audit_dir(sub_dir)
    lineage_run_dir = (ROOT / ".cache" / "test_runs" / "nolock_runs" if args.no_record else lineage_dir / "runs") / args.submission_id
    lineage_run_dir.mkdir(parents=True, exist_ok=True)
    (lineage_run_dir / "static_audit.json").write_text(json.dumps(audit, indent=2))

    feedback = {
        "submission_id": args.submission_id,
        "parent_submission_id": args.parent_id,
        "mode": args.mode,
        "val_mae_ev": None,  # NEVER default to 0.0: failed runs must not masquerade as best score
        "cv_mae_ev": None,
        "cv_rmse_ev": None,
        "fold_mae_ev": [],
        "train_mae_ev": None,
        "train_wall_time_s": 0.0,
        "inference_ms_per_1000": 0.0,
        "peak_memory_gb": 0.0,
        "artifact_size_mb": 0.0,
        "invariance_tests_passed": False,
        "status": "ok",
        "error_message": "",
    }

    if not audit["auto_audit_passed"]:
        feedback["status"] = "audit_failed"
        feedback["error_message"] = f"Static non-neural audit failed: {audit['hard_errors'][:5]}"
        _finish(args, feedback, code_bundle_sha, lineage_run_dir, lineage_dir, audit, snap_dir)
        return

    # Guard runs must execute in fresh temp dirs outside protected paths; stage under /tmp/<unique>
    tmp_root = Path(tempfile.mkdtemp(prefix=f"hl_eval_{args.submission_id}_", dir="/tmp"))
    os.chmod(tmp_root, 0o700)
    config_path = Path(args.config).resolve() if args.config else None

    try:
        tp = TrainPack(pack_path)
        if args.mode == "smoke":
            folds = [args.smoke_fold]
        elif args.mode == "pilot":
            folds = [int(x) for x in args.pilot_folds.split(",") if x.strip()]
        else:
            folds = [0, 1, 2, 3, 4]
        fold_maes, fold_rmses = [], []
        total_train_time, total_pred_time = 0.0, 0.0
        n_pred_total = 0
        peak_rss_mb = 0.0
        inv_passed = False

        for k in folds:
            tr_idx = np.nonzero(tp.cv_fold != k)[0]
            va_idx = np.nonzero(tp.cv_fold == k)[0]
            fdir = tmp_root / f"fold_{k}"
            art_parent = fdir / "train_out"
            fdir.mkdir(parents=True)

            train_npz = write_subset_from_pack(pack_path, tr_idx, fdir / "train_labels.npz", include_labels=True)
            va_in_npz = write_subset_from_pack(pack_path, va_idx, fdir / "val_geometry_only.npz", include_labels=False)
            pred_out = fdir / "val_pred.npy"

            t_args = ["--train-data", str(train_npz), "--config", str(config_path) if config_path else "none", "--output", str(art_parent), "--seed", str(args.seed)]
            # candidates may ignore --config when 'none'; create an empty JSON config file instead so path always exists
            if config_path is None:
                cfg_empty = fdir / "config.json"
                cfg_empty.write_text("{}")
                t_args[3] = str(cfg_empty)

            rc, out, err, wall_train, rss_train = run_guarded(
                sub_dir / "train.py", t_args, sub_dir, args.memory_gb, args.timeout_per_stage_s, args.cores,
                lineage_run_dir, f"fold{k}_train",
            )
            peak_rss_mb = max(peak_rss_mb, rss_train)
            (lineage_run_dir / f"fold{k}_train.stdout.log").write_text(out)
            (lineage_run_dir / f"fold{k}_train.stderr.log").write_text(err)
            total_train_time += wall_train
            if args.mode == "formal" and (total_train_time + total_pred_time) > args.max_candidate_cv_wall_s:
                feedback["status"] = "candidate_wall_budget_exceeded"
                feedback["error_message"] = f"Cumulative candidate train+predict wall time exceeded {args.max_candidate_cv_wall_s}s budget at fold {k} train."
                _finish(args, feedback, code_bundle_sha, lineage_run_dir, lineage_dir, audit, snap_dir)
                return
            if rc != 0:
                feedback["status"] = "train_failed"
                feedback["error_message"] = f"fold {k} train.py exited {rc}: {err[-800:]}"
                _finish(args, feedback, code_bundle_sha, lineage_run_dir, lineage_dir, audit, snap_dir)
                return

            # find artifact dir: standard is train_out/artifact OR train_out itself
            art_dir = art_parent / "artifact" if (art_parent / "artifact").is_dir() else art_parent
            p_args = ["--artifact", str(art_dir), "--input", str(va_in_npz), "--output", str(pred_out)]
            rc, out, err, wall_pred, rss_pred = run_guarded(
                sub_dir / "predict.py", p_args, sub_dir, args.memory_gb, args.timeout_per_stage_s, args.cores,
                lineage_run_dir, f"fold{k}_predict",
            )
            peak_rss_mb = max(peak_rss_mb, rss_pred)
            (lineage_run_dir / f"fold{k}_predict.stdout.log").write_text(out)
            (lineage_run_dir / f"fold{k}_predict.stderr.log").write_text(err)
            total_pred_time += wall_pred
            if args.mode == "formal" and (total_train_time + total_pred_time) > args.max_candidate_cv_wall_s:
                feedback["status"] = "candidate_wall_budget_exceeded"
                feedback["error_message"] = f"Cumulative candidate train+predict wall time exceeded {args.max_candidate_cv_wall_s}s budget at fold {k} predict."
                _finish(args, feedback, code_bundle_sha, lineage_run_dir, lineage_dir, audit, snap_dir)
                return
            n_pred_total += len(va_idx)
            if rc != 0:
                feedback["status"] = "predict_failed"
                feedback["error_message"] = f"fold {k} predict.py exited {rc}: {err[-800:]}"
                _finish(args, feedback, code_bundle_sha, lineage_run_dir, lineage_dir, audit, snap_dir)
                return

            pred = np.load(pred_out)
            if pred.shape != (len(va_idx),) and not (pred.shape == (len(va_idx), 1)):
                feedback["status"] = "bad_output_shape"
                feedback["error_message"] = f"Expected ({len(va_idx)},), got {pred.shape}"
                _finish(args, feedback, code_bundle_sha, lineage_run_dir, lineage_dir, audit, snap_dir)
                return
            pred = pred.reshape(-1).astype(np.float64)
            if not np.all(np.isfinite(pred)):
                feedback["status"] = "non_finite_predictions"
                feedback["error_message"] = "NaN or Inf in predictions"
                _finish(args, feedback, code_bundle_sha, lineage_run_dir, lineage_dir, audit, snap_dir)
                return

            y_va = tp.y_u0_ev[va_idx]
            fold_mae_k = mae_ev(y_va, pred)
            fold_maes.append(fold_mae_k)
            fold_rmses.append(rmse_ev(y_va, pred))
            if fold_mae_k > args.max_plausible_mae_ev:
                feedback["fold_mae_ev"] = [float(x) for x in fold_maes]
                feedback["status"] = "implausible_mae"
                feedback["error_message"] = f"Fold {k} holdout MAE {fold_mae_k:.3f} eV exceeds plausible threshold {args.max_plausible_mae_ev} eV (likely energy offset/atomref scaling bug)."
                _finish(args, feedback, code_bundle_sha, lineage_run_dir, lineage_dir, audit, snap_dir)
                return
            np.save(lineage_run_dir / f"fold{k}_val_pred.npy", pred)  # only fold train-val predictions (CV OOF), allowed to store

            # 4. Invariance & interface checks on fold k's trained artifact (use small sample)
            inv_dir = fdir / "inv"
            inv_dir.mkdir(exist_ok=True)
            sample_idx = va_idx[:16]
            z_s, p_s, _ = tp.get_many(sample_idx)
            base_in = inv_dir / "base.npz"
            write_custom_input(base_in, z_s, p_s)
            base_out = inv_dir / "base_pred.npy"

            rng = np.random.default_rng(1234 + k)
            zp, pp, order = [], [], rng.permutation(len(z_s))
            for i in range(len(z_s)):
                perm = rng.permutation(len(z_s[i]))
                Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
                if np.linalg.det(Q) < 0:
                    Q[:, 0] *= -1
                zp.append(z_s[i][perm])
                pp.append(p_s[i][perm] @ Q.T + rng.normal(size=3) * 5.0)
            inv_in = inv_dir / "inv.npz"
            write_custom_input(inv_in, zp, pp)
            inv_out = inv_dir / "inv_pred.npy"

            ok_local = True
            for stage_name, inp, outp in (("base", base_in, base_out), ("inv", inv_in, inv_out)):
                rc, _, err, _, rss_i = run_guarded(
                    sub_dir / "predict.py",
                    ["--artifact", str(art_dir), "--input", str(inp), "--output", str(outp)],
                    sub_dir, args.memory_gb, args.timeout_per_stage_s, args.cores,
                    lineage_run_dir, f"fold{k}_inv_{stage_name}",
                )
                peak_rss_mb = max(peak_rss_mb, rss_i)
                if rc != 0:
                    ok_local = False
                    break
            if ok_local:
                b_pred = np.load(base_out).reshape(-1)
                i_pred = np.load(inv_out).reshape(-1)
                max_diff = float(np.max(np.abs(b_pred - i_pred)))
                # Also verify permutation consistency: p_inv[order] vs independent run on permuted order
                perm_in = inv_dir / "perm.npz"
                write_custom_input(perm_in, [zp[i] for i in order], [pp[i] for i in order])
                perm_out = inv_dir / "perm_pred.npy"
                rc, _, _, _, rss_p = run_guarded(
                    sub_dir / "predict.py",
                    ["--artifact", str(art_dir), "--input", str(perm_in), "--output", str(perm_out)],
                    sub_dir, args.memory_gb, args.timeout_per_stage_s, args.cores,
                    lineage_run_dir, f"fold{k}_inv_perm",
                )
                peak_rss_mb = max(peak_rss_mb, rss_p)
                order_ok = False
                if rc == 0:
                    po = np.load(perm_out).reshape(-1)
                    order_ok = float(np.max(np.abs(po - i_pred[order]))) < args.invariance_atol_ev
                inv_passed = bool(max_diff < args.invariance_atol_ev and order_ok)
                (lineage_run_dir / "invariance_report.json").write_text(json.dumps({
                    "max_symmetry_diff_ev": max_diff, "order_sync_ok": order_ok, "passed": inv_passed,
                    "atol_ev": args.invariance_atol_ev,
                }, indent=2))

            feedback["invariance_tests_passed"] = inv_passed
            if not inv_passed:
                feedback["status"] = "invariance_failed"
                feedback["error_message"] = "Candidate failed symmetry or input-order consistency test"
                _finish(args, feedback, code_bundle_sha, lineage_run_dir, lineage_dir, audit, snap_dir)
                return

        peak_mem_gb = peak_rss_mb / 1024.0
        # Also scan artifact sizes
        art_bytes = sum(
            p.stat().st_size for k in folds
            for p in (tmp_root / f"fold_{k}" / "train_out").rglob("*") if p.is_file()
        ) / max(1, len(folds))
        mean_cv_mae = float(np.mean(fold_maes))
        feedback.update({
            "val_mae_ev": mean_cv_mae,
            "cv_mae_ev": mean_cv_mae,
            "cv_rmse_ev": float(np.sqrt(np.mean(np.square(fold_rmses)))),
            "fold_mae_ev": [float(x) for x in fold_maes],
            "train_wall_time_s": float(total_train_time),
            "inference_ms_per_1000": float(total_pred_time / max(1, n_pred_total) * 1000.0 * 1000.0),
            "peak_memory_gb": float(peak_mem_gb),
            "artifact_size_mb": float(art_bytes / (1024.0 ** 2)),
            "invariance_tests_passed": True,
            "status": "ok",
        })
    except subprocess.TimeoutExpired:
        feedback["status"] = "timeout"
        feedback["error_message"] = "Candidate exceeded wall-time budget"
    except Exception as e:
        feedback["status"] = "runner_error"
        feedback["error_message"] = str(e)
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    _finish(args, feedback, code_bundle_sha, lineage_run_dir, lineage_dir, audit, snap_dir)


def _finish(args, feedback, code_bundle_sha, run_dir, lineage_dir, audit, snap_dir):
    data_manifest = json.loads((ROOT / "data_manifest" / "split_manifest.json").read_text())
    lineage_rec = {
        "submission_id": args.submission_id,
        "parent_submission_id": args.parent_id,
        "track": args.track,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mode": args.mode,
        "seed": args.seed,
        "code_sha256": code_bundle_sha,
        "config_sha256": sha256_file(Path(args.config)) if args.config else None,
        "data_manifest_sha256": hashlib.sha256(json.dumps(data_manifest, sort_keys=True).encode()).hexdigest(),
        "cv_mae_ev": feedback.get("cv_mae_ev"),
        "val_mae_ev": feedback.get("val_mae_ev"),
        "status": feedback.get("status"),
        "train_wall_time_s": feedback.get("train_wall_time_s"),
        "peak_memory_gb": feedback.get("peak_memory_gb"),
        "invariance_tests_passed": feedback.get("invariance_tests_passed"),
        "model_family": args.model_family,
        "notes": args.notes,
        "static_audit_passed": audit["auto_audit_passed"],
    }
    (run_dir / "run_record.json").write_text(json.dumps({"lineage": lineage_rec, "feedback": feedback}, indent=2))
    if not args.no_record:
        with open(lineage_dir / "submissions.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(lineage_rec, ensure_ascii=False) + "\n")
    if args.feedback_out:
        Path(args.feedback_out).write_text(json.dumps(feedback, indent=2))
    print(json.dumps(feedback, indent=2))


if __name__ == "__main__":
    main()
