#!/usr/bin/env python3
"""Query formal HL track budget / early-stop status from lineage (authoritative for agents)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.metrics.budget import compute_track_budget_status  # noqa: E402


def load_formal_records(track: str):
    jl = ROOT / "lineage" / "submissions.jsonl"
    recs = []
    if jl.exists():
        with open(jl, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    if r.get("mode") == "formal" and r.get("track") == track:
                        recs.append(r)
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", required=True, choices=["track1", "track2", "track3"])
    args = ap.parse_args()
    st = compute_track_budget_status(load_formal_records(args.track))
    st["track"] = args.track
    st["suggested_submission_id"] = f"{args.track}_formal_{st['next_formal_index']:03d}"
    st["suggested_parent_submission_id"] = None
    # best parent ID from lineage snapshots: find latest ok formal submission with best cv
    recs = load_formal_records(args.track)
    best = st["best_cv_mae_ev"]
    if best is not None:
        bests = [r["submission_id"] for r in recs if r.get("status") == "ok" and r.get("cv_mae_ev") is not None and abs(r["cv_mae_ev"] - best) <= 1e-15]
        if bests:
            st["best_submission_id"] = bests[-1]
    print(json.dumps(st, indent=2))


if __name__ == "__main__":
    main()
