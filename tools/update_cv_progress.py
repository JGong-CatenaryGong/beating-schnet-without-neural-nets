#!/usr/bin/env python3
"""Update README's top CV-only summary and Section 5 CV-only progress table from formal lineage.

Usage (on host or from an exported submissions.jsonl):
  python tools/update_cv_progress.py --lineage /path/to/submissions.jsonl

Only formal submissions with timestamp_utc <= --cutoff (default: file read time UTC) are included.
Does NOT touch locked-test claims or results tables.
"""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SNAP = {
    "track1": ("track1_formal_014", 9.374608375631924, 14),
    "track2": ("track2_formal_022", 9.813410855376356, 22),
    "track3": ("track3_formal_015", 14.672653722397377, 16),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lineage", required=True, help="Path to submissions.jsonl")
    ap.add_argument("--cutoff", default=None, help="UTC timestamp cutoff (YYYY-MM-DDTHH:MM:SSZ)")
    args = ap.parse_args()
    cutoff = args.cutoff or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    by = {k: [] for k in SNAP}
    for line in Path(args.lineage).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        if d.get("mode") == "formal" and d.get("track") in by and d.get("timestamp_utc", "") <= cutoff:
            by[d["track"]].append(d)

    rows = [
        "| Track | Frozen snapshot CV best (snapshot formal #) | Latest CV best at cutoff | Delta vs snapshot CV | Formal runs at cutoff (ok / failed) |",
        "|---|---|---:|---:|---:|",
    ]
    summ = {}
    for tr in ("track1", "track2", "track3"):
        sid_s, cv_s, n_s = SNAP[tr]
        recs = by[tr]
        ok = [r for r in recs if r.get("status") == "ok" and isinstance(r.get("cv_mae_ev"), (int, float))]
        best = min(ok, key=lambda r: r["cv_mae_ev"])
        n_now = len(recs); n_fail = n_now - len(ok)
        cv_now = best["cv_mae_ev"] * 1000.0
        delta = cv_now - cv_s
        b_round = int(best["submission_id"].rsplit("_", 1)[1])
        summ[tr] = (cv_s, cv_now, b_round)
        rows.append(f"| {tr.replace('track', 'Track ')} | {cv_s:.4f} meV (`{sid_s}`, #{n_s}) | **{cv_now:.4f} meV** (`{best['submission_id']}`) | **{delta:+.4f} meV** | {n_now} ({len(ok)} / {n_fail}) |")

    hero_body = (
        f"> **Ongoing HL update (train-internal CV only, not locked test; cutoff `{cutoff}` UTC)**: since the snapshot freeze, continuing search lowered 5-fold CV MAE from **{summ['track1'][0]:.3f} → {summ['track1'][1]:.3f} meV** (Track 1, #{summ['track1'][2]}), **{summ['track2'][0]:.3f} → {summ['track2'][1]:.3f} meV** (Track 2, #{summ['track2'][2]}), and **{summ['track3'][0]:.3f} → {summ['track3'][1]:.3f} meV** (Track 3, #{summ['track3'][2]}). Post-snapshot Track 1/2 rounds include disclosed cross-track prompt hints — see [Section 5](#5-ongoing-hl-progress-train-internal-cv-only) for full provenance."
    )

    body = (
        f"*CV snapshot cutoff: `{cutoff}` (UTC), read from formal `mode == \"formal\"` records in `{Path(args.lineage).name}` (includes `train_failed` timeout submissions in formal count).* \n\n"
        + "\n".join(rows)
        + "\n\n"
        f"> **CV-only — not locked-test results.** These numbers come from continuing **training-pool 5-fold CV** while formal HL search keeps running (fixed fold assignment `cv_fold`, seed `20261228`; each fold model fits 78,162 training labels). They were the **sole selection criterion** for the frozen winners before test unblinding; locked-test metrics of the selected winners are reported in Section 1. Formal search has completed at the 40-submission cap on all three tracks. New confirmatory test claims for post-snapshot models require a fresh, non-reused test partition. Updated via `python tools/update_cv_progress.py --lineage <submissions.jsonl>`."
    )

    rp = ROOT / "README.md"
    t = rp.read_text(encoding="utf-8")
    hs_tag, he_tag = "<!-- HERO_CV_PROGRESS_START -->", "<!-- HERO_CV_PROGRESS_END -->"
    if hs_tag in t and he_tag in t:
        hs = t.index(hs_tag) + len(hs_tag)
        he = t.index(he_tag, hs)
        t = t[:hs] + "\n" + hero_body + "\n" + t[he:]
    s_tag, e_tag = "<!-- CV_PROGRESS_START -->", "<!-- CV_PROGRESS_END -->"
    s = t.index(s_tag) + len(s_tag)
    e = t.index(e_tag, s)
    rp.write_text(t[:s] + "\n" + body.rstrip() + "\n" + t[e:], encoding="utf-8")
    print(f"Updated CV-only progress table (and hero summary if markers present) at cutoff {cutoff}")


if __name__ == "__main__":
    main()
