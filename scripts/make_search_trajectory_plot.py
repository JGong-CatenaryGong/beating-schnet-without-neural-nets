#!/usr/bin/env python3
"""Plot complete formal HL search trajectories (train-internal 5-fold CV MAE) vs elapsed wall time.

X-axis is elapsed hours since the first formal CV completion (t0 = 2026-12-28T13:06:03Z UTC).
Default input is lineage/final_formal_submissions.jsonl (all 120 formal records; all tracks stopped
at the 40-submission cap). Also marks the Phase-1 pre-unblinding snapshot freeze cutoff and the
three audit-verified cross-track prompt timestamps.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe

ROOT = Path(__file__).resolve().parents[1]
COLORS = {"track1": "#1b6ca8", "track2": "#d1495b", "track3": "#3b8c6e"}
HALO = [pe.withStroke(linewidth=3.0, foreground="white")]


def parse_ts(s: str) -> datetime.datetime:
    return datetime.datetime.fromisoformat(s.replace("Z", "+00:00"))


def check_overlaps(fig, tag):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    legs = [ax.get_legend() for ax in fig.axes if ax.get_legend() is not None]
    leg_ids = {id(t) for leg in legs for t in leg.get_texts()}
    boxes = []
    for t in fig.findobj(matplotlib.text.Text):
        if t.get_visible() and t.get_text().strip() and id(t) not in leg_ids and len(t.get_text().strip()) > 3:
            boxes.append((t.get_text().replace("\n", " ")[:34], matplotlib.text.Text.get_window_extent(t, r)))
    for leg in legs:
        boxes.append(("<LEGEND>", leg.get_window_extent(r)))
    bad = []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i][1], boxes[j][1]
            if min(a.x1, b.x1) - max(a.x0, b.x0) > 2 and min(a.y1, b.y1) - max(a.y0, b.y0) > 2:
                bad.append((boxes[i][0], boxes[j][0]))
    out = []
    for ax in fig.axes:
        ab = ax.get_window_extent(r)
        for t in ax.texts:
            bb = t.get_window_extent(r)
            if bb.x0 < ab.x0 - 2 or bb.x1 > ab.x1 + 2 or bb.y0 < ab.y0 - 2 or bb.y1 > ab.y1 + 2:
                out.append(t.get_text()[:30])
    print(f"[{tag}] overlaps={len(bad)} out_of_axes={len(out)}", bad, out)
    assert not bad and not out, f"Layout check failed: overlaps={bad}, out_of_axes={out}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lineage", default=str(ROOT / "lineage" / "final_formal_submissions.jsonl"))
    ap.add_argument("--cutoff", default=None, help="Optional UTC cutoff timestamp_utc <= cutoff")
    ap.add_argument("--out-dir", default=str(ROOT / "docs"))
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    recs = []
    for line in Path(args.lineage).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        if d.get("mode") != "formal":
            continue
        if args.cutoff and d.get("timestamp_utc", "") > args.cutoff:
            continue
        recs.append(d)
    recs.sort(key=lambda d: d.get("timestamp_utc", ""))
    t0 = parse_ts(recs[0]["timestamp_utc"])

    def hrs_ts(ts):
        return (parse_ts(ts) - t0).total_seconds() / 3600.0

    def hrs(d):
        return hrs_ts(d["timestamp_utc"])

    csv_path = out_dir / "search_trajectory.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["submission_id", "track", "timestamp_utc", "elapsed_hours_since_t0", "status", "cv_mae_mev", "train_wall_time_s", "code_sha256"])
        for d in recs:
            v = d.get("cv_mae_ev")
            w.writerow([d["submission_id"], d["track"], d.get("timestamp_utc"), f"{hrs(d):.4f}", d.get("status"),
                        f"{v*1000:.6f}" if isinstance(v, (int, float)) else "", d.get("train_wall_time_s"), d.get("code_sha256")])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.2, 7.6), sharex=True,
                                   gridspec_kw={"height_ratios": [1.55, 1.0], "hspace": 0.12})
    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, color="#EDF2F7", linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        ax.set_ylabel("5-fold CV MAE (meV, train pool only)", fontsize=9.8)

    for tr, ax in (("track1", ax1), ("track2", ax1), ("track3", ax2)):
        sub = [d for d in recs if d["track"] == tr]
        xs = [hrs(d) for d in sub]
        ys = [d["cv_mae_ev"] * 1000 if isinstance(d.get("cv_mae_ev"), (int, float)) and d.get("status") == "ok" else None for d in sub]
        best = None
        bx, by = [], []
        for x, y in zip(xs, ys):
            if y is not None and (best is None or y < best):
                best = y
            if best is not None:
                bx.append(x)
                by.append(best)
        ax.plot(bx, by, color=COLORS[tr], linewidth=2.4, drawstyle="steps-post", zorder=4)
        ok_x = [x for x, y in zip(xs, ys) if y is not None]
        ok_y = [y for y in ys if y is not None]
        ax.scatter(ok_x, ok_y, color=COLORS[tr], alpha=0.45, s=18, edgecolor="white", linewidth=0.4, zorder=3)
        for x, d in zip(xs, sub):
            if d.get("status") != "ok":
                ax.axvline(x, color="#CBD5E1", linestyle=":", alpha=0.9, linewidth=1.0, zorder=1)

    # Phase-1 freeze cutoff vertical line (25.1 h)
    freeze_cutoff = json.loads((ROOT / "lineage" / "LINEAGE_VERIFICATION.json").read_text())["freeze_cutoff_utc"]
    t_freeze = hrs_ts(freeze_cutoff)
    for ax in (ax1, ax2):
        ax.axvline(t_freeze, color="#475569", linestyle="--", linewidth=1.2, alpha=0.8, zorder=2)

    # Cross-track prompt hint vertical dotted amber lines (known timestamps from audit doc)
    hints = [
        ("A", "2026-12-29T15:19:57Z"),
        ("B", "2026-12-30T00:45:45Z"),
        ("C", "2026-12-30T02:07:24Z"),
    ]
    for tag, ts in hints:
        hx = hrs_ts(ts)
        ax1.axvline(hx, color="#D97706", linestyle=":", linewidth=1.6, zorder=3)
        ax1.text(hx, 27.9, tag, color="#B45309", fontsize=8.5, fontweight="bold", ha="center", va="top",
                 bbox=dict(boxstyle="circle,pad=0.2", fc="#FFFBEB", ec="#D97706", lw=0.8), zorder=8)

    # SchNet val MAE reference on top panel
    ax1.axhline(11.182, color="#4A5568", linestyle="--", linewidth=1.1, zorder=1)
    t_ref = ax1.text(40.5, 11.42, "Public SchNet val MAE = 11.18 meV (reference only)", fontsize=8.0, color="#4A5568", fontweight="bold", va="bottom", zorder=5)
    t_ref.set_path_effects(HALO)

    # Snapshot stars (014/022/015) and final best markers (040)
    for sid, col in (("track1_formal_014", COLORS["track1"]), ("track2_formal_022", COLORS["track2"])):
        d = next(r for r in recs if r["submission_id"] == sid)
        ax1.scatter([hrs(d)], [d["cv_mae_ev"] * 1000.0], marker="*", s=230, color=col, edgecolor="white", linewidth=1.1, zorder=9)
    for sid, col in (("track2_formal_040", COLORS["track2"]), ("track1_formal_040", COLORS["track1"])):
        sub_ok = [r for r in recs if r["track"] == ("track2" if "track2" in sid else "track1") and r.get("status") == "ok"]
        best_d = min(sub_ok, key=lambda r: r["cv_mae_ev"])
        ax1.scatter([hrs(best_d)], [best_d["cv_mae_ev"] * 1000.0], marker="D", s=65, color=col, edgecolor="white", linewidth=1.2, zorder=10)

    ax1.set_ylim(7.9, 28.8)
    ax1.set_title("Complete formal HL search vs. wall-clock time (all 3 tracks to 40-submission cap; train-internal 5-fold CV)",
                  loc="left", fontsize=11.0, fontweight="bold", color="#0F172A", pad=10)

    ax1.annotate("Phase-1 snapshot freeze (25.1 h)\nT1 #014: 9.375 meV · T2 #022: 9.813 meV\n(both completed 24.5 h, before cross-track hints)",
                 xy=(t_freeze, 14.2), xytext=(28.0, 22.2), fontsize=8.3, color="#334155", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#CBD5E1"),
                 arrowprops=dict(arrowstyle="->", color="#475569", lw=1.2), zorder=11)
    ax1.annotate("Final CV winners at 40 rounds\nT2 (CV 8.500, test 9.216 meV)\nT1 (CV 8.859, test 9.231 meV)",
                 xy=(hrs(next(r for r in recs if r["submission_id"] == "track2_formal_040")), 8.50),
                 xytext=(47.5, 14.5), fontsize=8.4, color=COLORS["track2"], fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=COLORS["track2"], lw=1.3), zorder=11).set_path_effects(HALO)
    ax1.text(33.0, 17.3, "Cross-track hints:\nA @ 26.2 h · B @ 35.7 h · C @ 37.0 h\n(dotted amber A/B/C lines)", fontsize=7.8, color="#92400E",
             bbox=dict(boxstyle="round,pad=0.3", fc="#FFFBEB", ec="#FCD34D"), zorder=11)

    handles1 = [
        Line2D([0], [0], color=COLORS["track1"], lw=2.4, label="Track 1 best-so-far CV"),
        Line2D([0], [0], color=COLORS["track2"], lw=2.4, label="Track 2 best-so-far CV"),
        Line2D([0], [0], marker="*", color="none", markerfacecolor="#475569", markersize=13, label="Phase-1 snapshot best"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="#475569", markersize=7, label="Final 40-round CV winner"),
        Line2D([0], [0], color="#D97706", linestyle=":", lw=1.6, label="Cross-track prompt hint"),
    ]
    ax1.legend(handles=handles1, loc="upper left", bbox_to_anchor=(0.005, 0.97), fontsize=7.6, ncol=2,
               frameon=True, facecolor="white", framealpha=0.96, edgecolor="#E2E8F0")

    # Track 3 panel
    d006 = next(r for r in recs if r["submission_id"] == "track3_formal_006")
    d010 = next(r for r in recs if r["submission_id"] == "track3_formal_010")
    d011 = next(r for r in recs if r["submission_id"] == "track3_formal_011")
    d015 = next(r for r in recs if r["submission_id"] == "track3_formal_015")
    b0, b1 = hrs(d006) - 0.25, hrs(d010) + 0.25
    ax2.axvspan(b0, b1, color="#f6d55c", alpha=0.22, zorder=0)
    ax2.text(b0 + 0.3, 42.0, "006–010: hidden Matérn truncation bug\n(Matérn term effectively constant 1)",
             fontsize=7.8, color="#7a5a00", fontweight="bold", va="top", zorder=6).set_path_effects(HALO)
    ax2.scatter([hrs(d015)], [d015["cv_mae_ev"] * 1000.0], marker="*", s=230, color=COLORS["track3"], edgecolor="white", linewidth=1.1, zorder=9)
    ax2.annotate("011: bug found & fixed by agent\n18.45 -> 16.32 meV (14.0 h)", xy=(hrs(d011), d011["cv_mae_ev"] * 1000.0),
                 xytext=(15.2, 27.0), fontsize=8.0, color=COLORS["track3"], fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=COLORS["track3"], lw=1.3), zorder=10).set_path_effects(HALO)
    ax2.annotate(f"Phase-1 snapshot 015 = 14.673 meV\n({hrs(d015):.1f} h)", xy=(hrs(d015), d015["cv_mae_ev"] * 1000.0),
                 xytext=(28.5, 21.0), fontsize=8.0, color=COLORS["track3"], fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=COLORS["track3"], lw=1.1), zorder=10).set_path_effects(HALO)
    ax2.text(62.2, 14.2, "Final CV best #40\n12.010 meV (test 12.33 meV)", fontsize=8.2, color=COLORS["track3"],
             fontweight="bold", ha="right", va="bottom", zorder=10).set_path_effects(HALO)
    ax2.set_ylim(10.8, 45.5)
    ax2.set_xlim(-0.6, 65.5)
    ax2.set_xticks(range(0, 66, 5))
    ax2.set_xlabel("Elapsed wall time (hours since first formal CV completion, t0 = 2026-12-28T13:06:03Z UTC)", fontsize=10)
    handles2 = [
        Line2D([0], [0], color=COLORS["track3"], lw=2.4, label="Track 3 best-so-far CV (no cross-track feature adoption)"),
        Line2D([0], [0], color="#94A3B8", linestyle=":", lw=1.2, label="train_failed timeout rounds (CV excluded)"),
    ]
    ax2.legend(handles=handles2, loc="upper right", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.96, edgecolor="#E2E8F0")

    foot = ("Train-internal CV only (not locked-test MAE); final locked-test MAEs of CV winners shown for reference from Section 1. "
            "Left of the grey dashed freeze line = Phase-1 snapshot window (zero cross-track prompts).")
    fig.text(0.5, 0.008, textwrap.fill(foot, width=155), ha="center", va="bottom", fontsize=8.2, color="#64748B")
    fig.subplots_adjust(left=0.075, right=0.985, top=0.935, bottom=0.12)
    check_overlaps(fig, "search_trajectory_full_time")
    png_path = out_dir / "search_trajectory.png"
    fig.savefig(png_path, dpi=220)
    plt.close(fig)
    print(f"Wrote {png_path} and {csv_path} ({len(recs)} rows)")


if __name__ == "__main__":
    main()
