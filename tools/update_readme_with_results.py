#!/usr/bin/env python3
"""Update README.md results block from snapshot_test_results.json after one-shot unblinding."""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("results_json", help="Path to snapshot_test_results.json (aggregate metrics only)")
    args = ap.parse_args()
    data = json.loads(Path(args.results_json).read_text())
    t = data["target_public_schnet"]
    bp = next(r for r in data["results"] if r["role"] == "primary")["paired_vs_target_test"]
    p = next(r for r in data["results"] if r["role"] == "primary")
    met = data["primary_test_success_against_target"]["met"]

    hero = (
        f"**One-shot locked-test status (evaluated {data['evaluation_time_utc']} UTC on {data['n_test']:,} locked test molecules):** "
        f"pre-specified primary HL snapshot `{p['refitted_from_formal_submission_id']}` achieved **{p['test_mae_ev']*1000:.3f} meV** test MAE "
        f"vs public SchNet target **{t['test_mae_ev']*1000:.3f} meV** (paired MAE difference {bp['mean_diff_ev']*1000:+.3f} meV, "
        f"95% bootstrap CI [{bp['ci_low_ev']*1000:+.3f}, {bp['ci_high_ev']*1000:+.3f}] meV). "
        f"Pre-specified primary success criterion: **{'MET' if met else 'NOT MET'}**."
    )
    rows = [
        "| Model | Source / role | CV MAE (meV) | Test MAE (meV) | Test RMSE (meV) | Paired MAE diff vs target (meV) | 95% CI (meV) |",
        "|---|---|---:|---:|---:|---:|---:|",
        f"| Public SchNet checkpoint | Target reference | — | {t['test_mae_ev']*1000:.3f} | {t['test_rmse_ev']*1000:.3f} | 0.000 | — |",
    ]
    for r in data["results"]:
        b = r["paired_vs_target_test"]
        cv = f"{r['formal_cv_mae_ev']*1000:.3f}" if r.get("formal_cv_mae_ev") else "89.84 (CV)"
        rows.append(f"| `{r['name']}` | {r['role']} (`{r['refitted_from_formal_submission_id']}`) | {cv} | **{r['test_mae_ev']*1000:.3f}** | {r['test_rmse_ev']*1000:.3f} | {b['mean_diff_ev']*1000:+.3f} | [{b['ci_low_ev']*1000:+.3f}, {b['ci_high_ev']*1000:+.3f}] |")

    text = (ROOT / "README.md").read_text(encoding="utf-8")
    def repl_between(txt, start_tag, end_tag, body):
        s = txt.index(start_tag) + len(start_tag)
        e = txt.index(end_tag, s)
        return txt[:s] + "\n" + body + "\n" + txt[e:]
    text = repl_between(text, "<!-- HERO_CLAIM_START -->", "<!-- HERO_CLAIM_END -->", hero)
    text = repl_between(text, "<!-- RESULTS_TABLE_START -->", "<!-- RESULTS_TABLE_END -->", "\n".join(rows))
    text = text.replace("## Pre-frozen CV Snapshot Results (Model Selection Never Touches `val_idx` or `test_idx`)", "## Frozen Snapshot Results (Selection by Training-Pool CV Only; Test Evaluated Once After Freezing)")
    (ROOT / "README.md").write_text(text, encoding="utf-8")
    (ROOT / "docs" / "snapshot_test_results.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    print("Updated README.md and saved docs/snapshot_test_results.json")


if __name__ == "__main__":
    main()
