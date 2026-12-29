#!/usr/bin/env python3
"""Plot formal HL search trajectories (train-internal 5-fold CV MAE) with milestone annotations."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

COLORS = {"track1": "#1f77b4", "track2": "#d95f02", "track3": "#2b8cbe"}
COLORS = {"track1": "#1b6ca8", "track2": "#d1495b", "track3": "#3b8c6e"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default=None, help="Only include formal submissions with timestamp_utc <= cutoff")
    ap.add_argument("--out-dir", default=str(ROOT / "reports" / "figures"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    recs = []
    for line in (ROOT / "lineage" / "submissions.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        if d.get("mode") != "formal":
            continue
        if args.cutoff and d.get("timestamp_utc", "") > args.cutoff:
            continue
        recs.append(d)
    recs.sort(key=lambda d: d.get("timestamp_utc", ""))

    csv_path = out_dir / "search_trajectory.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["submission_id", "track", "timestamp_utc", "status", "cv_mae_mev", "train_wall_time_s", "code_sha256"])
        for d in recs:
            v = d.get("cv_mae_ev")
            w.writerow([d["submission_id"], d["track"], d.get("timestamp_utc"), d.get("status"),
                        f"{v*1000:.6f}" if isinstance(v, (int, float)) else "", d.get("train_wall_time_s"), d.get("code_sha256")])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.2, 6.6), sharex=True, gridspec_kw={"height_ratios": [1.55, 1.0], "hspace": 0.10})

    for tr, ax in (("track1", ax1), ("track2", ax1), ("track3", ax2)):
        sub = [d for d in recs if d["track"] == tr]
        xs = [int(d["submission_id"].rsplit("_", 1)[1]) for d in sub]
        ys = [d["cv_mae_ev"] * 1000 if isinstance(d.get("cv_mae_ev"), (int, float)) and d.get("status") == "ok" else None for d in sub]
        best = None
        bx, by = [], []
        for x, y in zip(xs, ys):
            if y is not None and (best is None or y < best):
                best = y
            if best is not None:
                bx.append(x)
                by.append(best)
        ax.plot(bx, by, color=COLORS[tr], linewidth=2.2, drawstyle="steps-post", label=f"{tr} best-so-far CV")
        ok_x = [x for x, y in zip(xs, ys) if y is not None]
        ok_y = [y for y in ys if y is not None]
        ax.scatter(ok_x, ok_y, color=COLORS[tr], alpha=0.45, s=20, label=f"{tr} formal submissions")
        fail_x = [x for x, d in zip(xs, sub) if d.get("status") != "ok"]
        for fx in fail_x:
            ax.axvline(fx, color="gray", linestyle=":", alpha=0.6, linewidth=1)
        if fail_x:
            ax.scatter([], [], color="gray", marker="|", label="train_failed (timeout, CV excluded)")

    # Target reference line (val MAE of public SchNet - clearly labeled as val reference, not test)
    for ax in (ax1, ax2):
        ax.axhline(11.182, color="#444444", linestyle="--", linewidth=1.1)
        ax.grid(True, alpha=0.25)
        ax.set_ylabel("5-fold CV MAE (meV, train pool only)")
    ax1.text(0.8, 11.45, "Public SchNet target reference (val MAE = 11.18 meV; test never used for search)", fontsize=7.5, color="#444444")

    ax1.set_ylim(8.8, 28.5)
    ax1.set_title("Heuristic Learning formal search trajectories on QM9 U0 (training-pool 5-fold CV; snapshot freeze)", fontsize=10.5)
    ax1.annotate("T1: local 3-body atomic KRR + LU\n(Cholesky failure fixed in 008)", xy=(8, 10.3), xytext=(3.2, 17.5),
                 arrowprops=dict(arrowstyle="->", color="#1b6ca8"), fontsize=7.5, color="#1b6ca8")
    ax1.annotate("T1: +global linear &\nmulti-view RBF blocks\n014 = 9.375 meV", xy=(14, 9.375), xytext=(10.5, 15.8),
                 arrowprops=dict(arrowstyle="->", color="#1b6ca8"), fontsize=7.5, color="#1b6ca8", fontweight="bold")
    ax1.annotate("T2: ring-resolved torsion +\ncross-paired linear ensemble\n022 = 9.813 meV", xy=(22, 9.813), xytext=(17.2, 12.4),
                 arrowprops=dict(arrowstyle="->", color="#d1495b"), fontsize=7.5, color="#d1495b", fontweight="bold")
    handles, labels = ax1.get_legend_handles_labels()
    uniq = dict(zip(labels, handles))
    ax1.legend(uniq.values(), uniq.keys(), loc="upper right", fontsize=7, framealpha=0.9)

    # Track 3 panel: highlight bug-affected submissions 006-010 and fix in 011
    ax2.axvspan(5.5, 10.5, color="#f6d55c", alpha=0.18)
    ax2.text(6.0, 40.0, "006–010: hidden Matérn truncation bug\n(Matérn term effectively constant 1)", fontsize=7.3, color="#7a5a00")
    ax2.annotate("011: bug found & fixed by agent\n18.45 -> 16.32 meV", xy=(11, 16.32), xytext=(12.2, 24.5),
                 arrowprops=dict(arrowstyle="->", color="#3b8c6e"), fontsize=7.5, color="#3b8c6e")
    ax2.text(15.3, 14.95, "best 015 = 14.673 meV", fontsize=7.5, color="#3b8c6e", fontweight="bold")
    ax2.set_ylim(13.5, 45)
    ax2.set_xlabel("Formal submission index within each track (dotted vertical lines = train_failed timeout submissions)")
    ax2.legend(loc="upper right", fontsize=7, framealpha=0.9)

    max_idx = max(int(d["submission_id"].rsplit("_", 1)[1]) for d in recs) + 1 if recs else 25
    ax2.set_xlim(0.4, max(max_idx, 24))
    handles2, labels2 = ax2.get_legend_handles_labels()
    uniq2 = dict(zip(labels2, handles2))
    ax2.legend(uniq2.values(), uniq2.keys(), loc="upper right", fontsize=7, framealpha=0.9)
    png_path = out_dir / "search_trajectory.png"
    fig.savefig(png_path, dpi=220, bbox_inches="tight")
    print(f"Wrote {csv_path} and {png_path}")


if __name__ == "__main__":
    main()
