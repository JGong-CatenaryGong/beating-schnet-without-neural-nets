#!/usr/bin/env python3
"""Plot Phase-1 formal HL search trajectories (train-internal 5-fold CV MAE) vs elapsed wall time.

X-axis is elapsed hours since the first formal CV completion (t0 = 2026-12-28T13:06:03Z UTC).
Default cutoff is the frozen Phase-1 lineage freeze cutoff from lineage/LINEAGE_VERIFICATION.json
(2026-12-29T14:11:16Z UTC), matching the Phase-1 token-cost table in README Section 5.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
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
        if t.get_visible() and t.get_text().strip() and id(t) not in leg_ids:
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
    freeze_cutoff = json.loads((ROOT / "lineage" / "LINEAGE_VERIFICATION.json").read_text())["freeze_cutoff_utc"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default=freeze_cutoff, help="Only include formal submissions with timestamp_utc <= cutoff")
    ap.add_argument("--lineage", default=str(ROOT / "lineage" / "submissions.jsonl"))
    ap.add_argument("--out-dir", default=str(ROOT / "docs"))
    ap.add_argument("--no-csv", action="store_true")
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

    def hrs(d):
        return (parse_ts(d["timestamp_utc"]) - t0).total_seconds() / 3600.0

    if not args.no_csv:
        csv_path = out_dir / "search_trajectory.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["submission_id", "track", "timestamp_utc", "elapsed_hours_since_t0", "status", "cv_mae_mev", "train_wall_time_s", "code_sha256"])
            for d in recs:
                v = d.get("cv_mae_ev")
                w.writerow([d["submission_id"], d["track"], d.get("timestamp_utc"), f"{hrs(d):.4f}", d.get("status"),
                            f"{v*1000:.6f}" if isinstance(v, (int, float)) else "", d.get("train_wall_time_s"), d.get("code_sha256")])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.2, 7.4), sharex=True,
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
        ax.plot(bx, by, color=COLORS[tr], linewidth=2.4, drawstyle="steps-post", zorder=4, label=f"{tr} best-so-far CV")
        ok_x = [x for x, y in zip(xs, ys) if y is not None]
        ok_y = [y for y in ys if y is not None]
        ax.scatter(ok_x, ok_y, color=COLORS[tr], alpha=0.50, s=24, edgecolor="white", linewidth=0.5, zorder=3)
        for d, x in zip(sub, xs):
            if d.get("status") != "ok":
                ax.axvline(x, color="#94A3B8", linestyle=":", alpha=0.85, linewidth=1.2, zorder=2)

    # SchNet val MAE reference on top panel
    ax1.axhline(11.182, color="#4A5568", linestyle="--", linewidth=1.2, zorder=1)
    t_ref = ax1.text(5.8, 11.28, "SchNet val MAE = 11.18 meV",
                     fontsize=7.5, color="#4A5568", fontweight="bold", va="bottom", zorder=5)
    t_ref.set_path_effects(HALO)

    # Snapshot stars at 014 (track1), 022 (track2), 015 (track3)
    snap_pts = {}
    for sid in ("track1_formal_014", "track2_formal_022", "track3_formal_015"):
        d = next(r for r in recs if r["submission_id"] == sid)
        snap_pts[sid] = (hrs(d), d["cv_mae_ev"] * 1000.0)
        ax = ax2 if d["track"] == "track3" else ax1
        ax.scatter([hrs(d)], [d["cv_mae_ev"] * 1000.0], marker="*", s=260, color=COLORS[d["track"]],
                   edgecolor="white", linewidth=1.2, zorder=9)

    ax1.set_ylim(8.6, 28.5)
    ax1.set_title("Phase-1 HL search vs. wall-clock time (train-internal 5-fold CV to snapshot freeze)",
                  loc="left", fontsize=11.0, fontweight="bold", color="#0F172A", pad=10)
    t_freeze = (parse_ts(args.cutoff) - t0).total_seconds() / 3600.0
    for ax in (ax1, ax2):
        ax.axvline(t_freeze, color="#64748B", linestyle="--", linewidth=1.0, alpha=0.7, zorder=1)

    # Milestone callouts placed in open bands (checked for overlaps)
    ax1.annotate("T1 #008: local 3-body atomic KRR + LU\n(self-fixed Cholesky; CV 10.30 meV at 14.8 h)",
                 xy=(14.76, 10.30), xytext=(1.0, 9.15), fontsize=8.0, color=COLORS["track1"], fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=COLORS["track1"], lw=1.2, connectionstyle="arc3,rad=-0.06"),
                 zorder=10).set_path_effects(HALO)
    ax1.annotate("T1 #014 snapshot = 9.375 meV (24.5 h)\n+global linear & multi-view RBF blocks",
                 xy=(snap_pts["track1_formal_014"][0], snap_pts["track1_formal_014"][1]),
                 xytext=(16.6, 13.7), fontsize=8.0, color=COLORS["track1"], fontweight="bold", ha="center", va="center",
                 arrowprops=dict(arrowstyle="->", color=COLORS["track1"], lw=1.2), zorder=10).set_path_effects(HALO)
    ax1.annotate("T2 #022 snapshot = 9.813 meV (24.5 h)\nring-resolved torsion + cross-paired linear ensemble",
                 xy=(snap_pts["track2_formal_022"][0], snap_pts["track2_formal_022"][1]),
                 xytext=(17.4, 18.3), fontsize=8.0, color=COLORS["track2"], fontweight="bold", ha="center", va="center",
                 arrowprops=dict(arrowstyle="->", color=COLORS["track2"], lw=1.2), zorder=10).set_path_effects(HALO)

    handles1 = [
        Line2D([0], [0], color=COLORS["track1"], lw=2.4, label="Track 1 best-so-far CV"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["track1"], alpha=0.6, markersize=6, label="Track 1 formal CV submissions"),
        Line2D([0], [0], color=COLORS["track2"], lw=2.4, label="Track 2 best-so-far CV"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["track2"], alpha=0.6, markersize=6, label="Track 2 formal CV submissions"),
        Line2D([0], [0], color="#94A3B8", linestyle=":", lw=1.4, label="train_failed timeout (CV excluded)"),
        Line2D([0], [0], marker="*", color="none", markerfacecolor="#475569", markersize=13, label="Frozen snapshot model"),
    ]
    ax1.legend(handles=handles1, loc="upper right", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.96, edgecolor="#E2E8F0")

    # Track 3 panel: highlight bug-affected rounds 006–010 by wall time and fix in 011
    d006 = next(r for r in recs if r["submission_id"] == "track3_formal_006")
    d010 = next(r for r in recs if r["submission_id"] == "track3_formal_010")
    d011 = next(r for r in recs if r["submission_id"] == "track3_formal_011")
    b0, b1 = hrs(d006) - 0.25, hrs(d010) + 0.25
    ax2.axvspan(b0, b1, color="#f6d55c", alpha=0.22, zorder=0)
    ax2.text(b0 + 0.2, 41.8, "006–010: hidden Matérn truncation bug\n(Matérn term effectively constant 1)",
             fontsize=7.8, color="#7a5a00", fontweight="bold", va="top", zorder=6).set_path_effects(HALO)
    ax2.annotate("011: bug found & fixed by agent\n18.45 -> 16.32 meV (at 14.0 h)", xy=(hrs(d011), d011["cv_mae_ev"] * 1000.0),
                 xytext=(14.3, 26.5), fontsize=8.0, color=COLORS["track3"], fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=COLORS["track3"], lw=1.3), zorder=10).set_path_effects(HALO)
    ax2.annotate(f"Snapshot best 015 = 14.673 meV\n({snap_pts['track3_formal_015'][0]:.1f} h elapsed)",
                 xy=snap_pts["track3_formal_015"], xytext=(22.5, 20.5), fontsize=8.0, ha="center", color=COLORS["track3"], fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=COLORS["track3"], lw=1.2), zorder=10).set_path_effects(HALO)
    ax2.set_ylim(13.2, 45.5)
    ax2.set_xlim(-0.3, 27.2)
    ax2.set_xticks(range(0, 28, 2))
    ax2.set_xlabel("Elapsed wall time (hours since first formal CV completion, t0 = 2026-12-28T13:06:03Z UTC)", fontsize=10)
    handles2 = [
        Line2D([0], [0], color=COLORS["track3"], lw=2.4, label="Track 3 best-so-far CV"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["track3"], alpha=0.6, markersize=6, label="Track 3 formal CV submissions"),
        Line2D([0], [0], color="#94A3B8", linestyle=":", lw=1.4, label="train_failed timeout (#10 at 9.8 h)"),
    ]
    ax2.legend(handles=handles2, loc="upper right", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.96, edgecolor="#E2E8F0")

    fig.text(0.5, 0.005, f"Freeze cutoff {args.cutoff} UTC (matches Phase-1 snapshot lineage & Section 5 token window). Window predates all cross-track prompt hints (first at 15:19:57Z).",
             ha="center", fontsize=8.0, color="#64748B")
    fig.subplots_adjust(left=0.085, right=0.985, top=0.93, bottom=0.10)
    check_overlaps(fig, "search_trajectory_time")
    png_path = out_dir / "search_trajectory.png"
    fig.savefig(png_path, dpi=220)
    plt.close(fig)
    print(f"Wrote {png_path}" + ("" if args.no_csv else f" and {out_dir / 'search_trajectory.csv'}"))


if __name__ == "__main__":
    main()
