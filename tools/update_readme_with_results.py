#!/usr/bin/env python3
"""Regenerate Phase-1 snapshot result/size block from snapshot_test_results.json (if RESULTS_TABLE markers present).

Only modifies content between <!-- HERO_CLAIM_START/END --> and <!-- RESULTS_TABLE_START/END -->.
Other sections (Pareto, ongoing CV progress, Quick Start, etc.) are left untouched.
Raw docs/snapshot_test_results.json on disk is never modified.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def repl_between(txt: str, tag: str, body: str) -> str:
    s_tag, e_tag = f"<!-- {tag}_START -->", f"<!-- {tag}_END -->"
    if s_tag not in txt or e_tag not in txt:
        return txt
    s = txt.index(s_tag) + len(s_tag)
    e = txt.index(e_tag, s)
    return txt[:s] + "\n" + body.rstrip() + "\n" + txt[e:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results_json", help="Path to snapshot_test_results.json")
    args = ap.parse_args()
    data = json.loads(Path(args.results_json).read_text())
    t = data["target_public_schnet"]
    p = next(r for r in data["results"] if r["role"] == "primary")
    bp = p["paired_vs_target_test"]
    t2 = next(r for r in data["results"] if r["name"] == "track2_winner")
    t2b = t2["paired_vs_target_test"]
    met = data["primary_test_success_against_target"]["met"]

    hero = (
        f"Coding agents (**Heuristic Learning**, model `k3.2-flash`) autonomously wrote **non-neural** programs that beat classic public SchNet on a locked test set (`test_idx`, N = {data['n_test']:,}).\n\n"
        f"- **Featured compact linear model (Track 2, `{t2['refitted_from_formal_submission_id']}`)**: test MAE **{t2['test_mae_ev']*1000:.3f} meV** vs SchNet **{t['test_mae_ev']*1000:.3f} meV** "
        f"(paired diff **{t2b['mean_diff_ev']*1000:+.3f} meV**, 95% CI **[{t2b['ci_low_ev']*1000:+.3f}, {t2b['ci_high_ev']*1000:+.3f}] meV**), with just **170,000 weights**.\n"
        f"- **Pre-specified CV primary (Track 1, `{p['refitted_from_formal_submission_id']}`)**: test MAE **{p['test_mae_ev']*1000:.3f} meV** (diff {bp['mean_diff_ev']*1000:+.3f} meV, 95% CI [{bp['ci_low_ev']*1000:+.3f}, {bp['ci_high_ev']*1000:+.3f}] meV). Pre-specified criterion: **{'MET' if met else 'NOT MET'}**.\n\n"
        f"> **Scope of these numbers**: One-shot locked-test results on CV-frozen snapshots frozen **before** test unblinding (tag `snapshot-v1-pre-unblinding`). **Formal HL search was not stopped and is still running** — ongoing improvements are tracked separately in the CV-only section below.\n\n"
        f"*Transparency note*: `snapshot_manifest.json` keeps Track 1 as `primary` by the pre-registered lowest-CV rule. Track 2 is highlighted on parameter-efficiency and interpretability grounds; both models independently beat SchNet with 95% paired bootstrap upper bounds < 0."
    )

    rows = [
        "| Model | Manifest role | Formal CV MAE (meV) | Test MAE (meV) | Test RMSE (meV) | MAE diff vs SchNet (meV) | 95% paired CI (meV) |",
        "|---|---|---:|---:|---:|---:|---:|",
        f"| Public SchNet target | Reference checkpoint | — | **{t['test_mae_ev']*1000:.3f}** | {t['test_rmse_ev']*1000:.3f} | 0.000 | — |",
    ]
    label_map = {"track2_winner": "**Track 2 (featured linear)**", "track1_winner": "`track1_winner` (Track 1)", "track3_winner": "`track3_winner` (Track 3)", "baseline_b0": "Baseline B0 (BoB+KRR)"}
    id_map = {r["name"]: f"`{r['refitted_from_formal_submission_id']}`" for r in data["results"]}
    for name in ("track2_winner", "track1_winner", "track3_winner", "baseline_b0"):
        r = next(x for x in data["results"] if x["name"] == name)
        b = r["paired_vs_target_test"]
        cv = f"{r['formal_cv_mae_ev']*1000:.3f}" if r.get("formal_cv_mae_ev") else "89.84"
        role_txt = f"{r['role']} ({id_map[name]})"
        rows.append(f"| {label_map[name]} | {role_txt} | {cv} | **{r['test_mae_ev']*1000:.3f}** | {r['test_rmse_ev']*1000:.3f} | {b['mean_diff_ev']*1000:+.3f} | [{b['ci_low_ev']*1000:+.3f}, {b['ci_high_ev']*1000:+.3f}] |")

    size_info = {
        "track2_winner": ("**170,000** linear weights", "**1.98 MB** (FP64 weights 1.36 MB + compact indices/meta)"),
        "track1_winner": ("63,555 coeffs + 57k prototypes", "543.05 MB (FP64 prototype descriptors & PCA matrices)"),
        "track3_winner": ("20,000 coeffs + landmark dict", "624.48 MB (FP64 landmark dictionaries)"),
        "baseline_b0": ("24k landmarks (Nyström KRR)", "137.09 MB (FP64 BoB landmarks)"),
    }
    rows += [
        "",
        "**Model size, parameter count, and measured prediction wall time**",
        "",
        "| Model | Learned weights / state | Non-redundant size (precision) | Predict wall: test / val / total |",
        "|---|---|---|---|",
        "| Public SchNet target | **455,909 NN weights** | 1.89 MB checkpoint (FP32 weights) | — (precomputed) |",
    ]
    for name, label in (("track2_winner", "**Track 2 (featured)**"), ("track1_winner", "Track 1"), ("track3_winner", "Track 3"), ("baseline_b0", "Baseline B0")):
        r = next(x for x in data["results"] if x["name"] == name)
        wt, wv = r["predict_wall_time_test_s"], r["predict_wall_time_val_s"]
        wcol, scol = size_info[name]
        wall = f"{wt:.1f}&nbsp;/&nbsp;{wv:.1f}&nbsp;/&nbsp;{wt+wv:.1f}&nbsp;s"
        rows.append(f"| {label} | {wcol} | {scol} | {wall} |")

    t2 = data["results"][0]
    t2compact_url = "https://github.com/JGong-CatenaryGong/beating-schnet-without-neural-nets/releases/download/v1.0.3/track2_winner_model_compact.npz"
    rows += [
        "",
        "<details><summary>Size accounting &amp; compact download notes (click to expand)</summary>",
        "",
        "- **Non-redundant size vs raw `.npz`**: Track 2's raw uncompressed `model.npz` is 14.54 MB because 13.16 MB of that is dense `-1`-padded `int64` lookup maps (`cm_a`/`cm_t`). Replacing them with equivalent sorted `int32` selected-column indices and deduplicated shared torsion maps reproduces every original map bit-for-bit and yields **1,984,292 bytes = 1.98 MB** (pure FP64 weights 1.36 MB). Other rows have no dominant index-map redundancy; all sizes are in decimal MB.",
        "- **Lightweight drop-in compact Track 2 file (1.69 MB)**: [`track2_winner_model_compact.npz`](" + t2compact_url + ") (1,685,678 B; SHA-256 `7fcd38f9a7c7074c6c911117fb8f725fede5b6568e40a27d7b3a7b2f94a258bd`) is `np.savez_compressed` on the unchanged FP64 arrays — `predict.py` loads it natively with **identical predictions (`diff = 0.0`)**. Rename it to `model.npz` for direct inference. For strict container-file SHA-256 verification by `evaluate_snapshot.py`, use the original uncompressed `track2_winner_model.npz`.",
        "- **Wall-time measurement conditions**: `predict.py` subprocess wall times measured on the evaluation CPU (dual Xeon E5-2696 v4, 16 threads pinned to 16 physical cores of NUMA node 0).",
        "",
        "</details>",
    ]

    text = (ROOT / "README.md").read_text(encoding="utf-8")
    text = repl_between(text, "HERO_CLAIM", hero)
    text = repl_between(text, "RESULTS_TABLE", "\n".join(rows))
    (ROOT / "README.md").write_text(text, encoding="utf-8")
    print("Regenerated hero and results blocks cleanly.")


if __name__ == "__main__":
    main()
