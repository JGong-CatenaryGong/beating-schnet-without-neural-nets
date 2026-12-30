#!/usr/bin/env python3
"""Local CV-only trajectory visualization with cross-track prompt migration markers.

Reads lineage/submissions.jsonl (mode == 'formal') read-only. Never touches test data.
"""
from __future__ import annotations
import json
import textwrap
import time
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe
import numpy as np
from scipy.stats import linregress

import argparse

ROOT = Path(__file__).resolve().parents[1]
_ap = argparse.ArgumentParser(description="Plot train-internal CV trajectories with cross-track prompt markers.")
_ap.add_argument("--lineage", default=str(ROOT / "lineage" / "ongoing_formal_submissions_cutoff.jsonl"))
_ap.add_argument("--cutoff", default=None, help="Optional UTC cutoff timestamp (defaults to max record timestamp)")
_ap.add_argument("--out-dir", default=str(ROOT / "docs" / "figures"))
_args = _ap.parse_args()
OUT = Path(_args.out_dir)
OUT.mkdir(parents=True, exist_ok=True)

by_track = defaultdict(dict)
max_ts = ""
for line in Path(_args.lineage).read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    d = json.loads(line)
    if d.get("mode") == "formal":
        idx = int(d["submission_id"].split("_")[-1])
        by_track[d["track"]][idx] = d
        max_ts = max(max_ts, d.get("timestamp_utc", ""))
cutoff = _args.cutoff or max_ts

SNAP = {"track1": 14, "track2": 22, "track3": 15}
COL = {"track1": "#1D6FD1", "track2": "#7C3AED", "track3": "#2F8F6B"}
TITLE = {
    "track1": "Track 1 (kernel primary snapshot family)",
    "track2": "Track 2 (featured linear expansion family)",
    "track3": "Track 3 (kernel capacity family — no cross-track feature adoption)",
}
YLIM = {"track1": (8.2, 16.8), "track2": (8.5, 18.2), "track3": (12.1, 23.0)}
HALO = [pe.withStroke(linewidth=2.8, foreground="white")]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10.5,
    "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.labelsize": 10.5, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
    "text.color": "#1E293B", "axes.labelcolor": "#1E293B", "axes.edgecolor": "#CBD5E1",
    "grid.color": "#EDF2F7", "grid.linewidth": 0.8,
})


def check_overlaps(fig, tag):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    legs = list(fig.legends) + [ax.get_legend() for ax in fig.axes if ax.get_legend() is not None]
    leg_ids = {id(txt) for leg in legs if leg.get_visible() for txt in leg.get_texts()}
    boxes = []
    for t in fig.findobj(matplotlib.text.Text):
        if t.get_visible() and t.get_text().strip() and id(t) not in leg_ids:
            boxes.append((t.get_text().replace("\n", " ")[:30], matplotlib.text.Text.get_window_extent(t, r)))
    for leg in legs:
        if leg.get_visible():
            boxes.append(("<LEGEND>", leg.get_window_extent(r)))
    bad = []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i][1], boxes[j][1]
            if min(a.x1, b.x1) - max(a.x0, b.x0) > 2 and min(a.y1, b.y1) - max(a.y0, b.y0) > 2:
                bad.append((boxes[i][0], boxes[j][0], boxes[i][1], boxes[j][1]))
    # check annotations stay inside figure canvas
    W, H = fig.get_size_inches() * fig.dpi
    out = []
    for ax in fig.axes:
        for t in ax.texts:
            bb = t.get_window_extent(r)
            if bb.x0 < 2 or bb.x1 > W - 2 or bb.y0 < 2 or bb.y1 > H - 2:
                out.append(t.get_text()[:30])
    print(f"[{tag}] overlaps={len(bad)} out_of_figure={len(out)}");
    for b in bad: print("  BAD:", b[0], "<->", b[1])


# ---------------- Figure 1 ----------------
fig, axes = plt.subplots(3, 1, figsize=(12.8, 12.6))

for ax, tr in zip(axes, ("track1", "track2", "track3")):
    recs = by_track[tr]
    xs = sorted(recs)
    ok_x = [x for x in xs if recs[x].get("status") == "ok"]
    fail_x = [x for x in xs if recs[x].get("status") != "ok"]
    ymin, ymax = YLIM[tr]
    span = ymax - ymin
    xmax = max(36.5, max(xs) + 3.0)
    ax.set_ylim(ymin, ymax)
    ax.set_xlim(0, xmax)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.set_ylabel("5-fold CV MAE (meV)")
    ax.set_xticks(np.arange(0, int(np.ceil(xmax / 2.0)) * 2 + 1, 2))

    # Pre-snapshot phase shading (no text inside crowded left top; put label centered in open upper middle of band)
    s = SNAP[tr]
    ax.axvspan(0, s + 0.5, color="#EFF6FF", alpha=0.9, zorder=0)
    ax.text(0.5, ymax - span * 0.028, "Pre-snapshot phase (no cross-track prompts)",
            color="#2563EB", fontsize=8.3, fontweight="bold", ha="left", va="top", zorder=7).set_path_effects(HALO)

    # Individual ok points (only those inside ylim connected)
    pts = [(x, recs[x]["cv_mae_ev"] * 1000.0) for x in ok_x]
    in_pts = [(x, y) for x, y in pts if ymin <= y <= ymax]
    ax.plot([p[0] for p in in_pts], [p[1] for p in in_pts], "-", color=COL[tr], alpha=0.30, lw=1.2, zorder=2)
    ax.scatter([p[0] for p in in_pts], [p[1] for p in in_pts], s=32, color=COL[tr], alpha=0.85,
               edgecolor="white", linewidth=0.7, zorder=4)

    # Running best step curve
    cur = None
    rx, ry = [], []
    for x in xs:
        if recs[x].get("status") == "ok":
            v = recs[x]["cv_mae_ev"] * 1000.0
            if cur is None or v < cur:
                cur = v
                if ymin <= cur <= ymax:
                    rx.append(x); ry.append(cur)
    ax.step(rx, ry, where="post", color=COL[tr], lw=2.4, zorder=5)

    # Snapshot star + compact label
    snap_y = recs[s]["cv_mae_ev"] * 1000.0
    ax.scatter([s], [snap_y], marker="*", s=330, color=COL[tr], edgecolor="white", linewidth=1.4, zorder=9)
    if tr == "track1":
        s_xytext, s_ha = (11.4, 12.35), "center"
    elif tr == "track2":
        s_xytext, s_ha = (22.0, 11.25), "center"
    else:
        s_xytext, s_ha = (16.2, 16.1), "left"
    ax.annotate(f"Snapshot #{s}: CV {snap_y:.3f} meV\n(before cross-track prompts)" if tr == "track1" else f"Snapshot #{s}: CV {snap_y:.3f} meV\n(tested on DBL; before cross-track prompts)",
                xy=(s, snap_y), xytext=s_xytext, ha=s_ha, va="center",
                fontsize=8.5, fontweight="bold", color=COL[tr],
                arrowprops=dict(arrowstyle="->", color=COL[tr], lw=1.2), zorder=10).set_path_effects(HALO)

    # Off-scale high points: clean small red triangles on top edge, ONE consolidated summary text on right-top
    off_high = [(x, recs[x]["cv_mae_ev"] * 1000.0) for x in ok_x if recs[x]["cv_mae_ev"] * 1000.0 > ymax]
    for ox, _ in off_high:
        ax.scatter([ox], [ymax - span * 0.018], marker="^", s=26, color="#DC2626", zorder=11)


    # Failed rounds along bottom strip
    for fx in fail_x:
        ax.scatter([fx], [ymin + span * 0.022], marker="x", s=42, color="#64748B", lw=1.8, zorder=7)

    # Transfer lines & boxes placed in verified empty pockets
    if tr == "track1":
        for bx, tag in [(15.5, "A"), (20.5, "B")]:
            ax.axvline(bx, color="#D97706", linestyle="--", lw=1.8, zorder=6)
            ax.text(bx, ymax - span * 0.045, tag, ha="center", va="center", fontsize=9.5, fontweight="bold",
                    color="white", zorder=14,
                    bbox=dict(boxstyle="circle,pad=0.28", fc="#D97706", ec="white", lw=1.4))

        # Box A strictly LEFT of dashed line A (15.5) -> short right-pointing arrow to line A
        ax.annotate("Transfer A · prompt 12-29 15:19:57Z (after #15)\n"
                    "track2 hint: graph-hop topology → Gtopo / RBF\n"
                    "#16–17 trial 9.53 / 9.55 → #18–19 best 9.175",
                    xy=(15.5, 14.7), xytext=(12.7, 15.05), ha="right", va="center",
                    fontsize=8.0, color="#92400E",
                    bbox=dict(boxstyle="round,pad=0.36", fc="#FFFBEB", ec="#D97706", lw=1.2),
                    arrowprops=dict(arrowstyle="->", color="#B45309", lw=1.8, shrinkA=2, shrinkB=3,
                                    connectionstyle="arc3,rad=0.0"), zorder=12)

        # Box B strictly RIGHT of dashed line B (20.5) -> short left-pointing arrow to line B
        ax.annotate("Transfer B · prompt 12-30 00:45:45Z (after #20)\n"
                    "track2 hint: residual clip margin=0.5 eV\n"
                    "#21–24 MAE 9.14→8.94; #21 RMSE 26.8→20.8 meV",
                    xy=(20.5, 12.2), xytext=(22.9, 12.2), ha="left", va="center",
                    fontsize=8.0, color="#92400E",
                    bbox=dict(boxstyle="round,pad=0.36", fc="#FFFBEB", ec="#D97706", lw=1.2),
                    arrowprops=dict(arrowstyle="->", color="#B45309", lw=1.8, shrinkA=2, shrinkB=3,
                                    connectionstyle="arc3,rad=0.0"), zorder=12)

        bidx = min(ok_x, key=lambda k: recs[k]["cv_mae_ev"])
        bval = recs[bidx]["cv_mae_ev"] * 1000.0
        ax.text(bidx + 0.4, bval + 0.34, f"Best #{bidx}: {bval:.3f} meV", fontsize=8.8, fontweight="bold", color=COL[tr], ha="left", zorder=9).set_path_effects(HALO)
        ax.set_xlabel("Formal submission round (grey × on bottom axis = train_failed rounds: #4)")
    elif tr == "track2":
        ax.axvline(30.5, color="#D97706", linestyle="--", lw=1.8, zorder=6)
        ax.annotate("Transfer C (prompt 12-30 02:07:24Z, right after #30)\n"
                    "Hint from track1: topo_pair hop-stratified basis (1-2/1-3/1-4/≥5 hops)\n"
                    "→ #31–#34 add topo_pair + global shape: plateau 9.462 breaks to 9.031 meV",
                    xy=(30.5, 12.2), xytext=(11.5, 14.7), fontsize=8.2, color="#92400E", va="center", ha="left",
                    bbox=dict(boxstyle="round,pad=0.4", fc="#FFFBEB", ec="#FCD34D", lw=0.9),
                    arrowprops=dict(arrowstyle="->", color="#D97706", lw=1.2), zorder=12)
        bidx = min(ok_x, key=lambda k: recs[k]["cv_mae_ev"])
        bval = recs[bidx]["cv_mae_ev"] * 1000.0
        ax.text(bidx - 0.3, bval - 0.85 if bval - 0.85 > ymin + 0.1 else bval + 0.55, f"Best #{bidx}: {bval:.3f} meV", fontsize=8.8, fontweight="bold", color=COL[tr], ha="right", zorder=9).set_path_effects(HALO)
        ax.set_xlabel("Formal submission round (grey × on bottom axis = train_failed round: #6)")
    else:
        best_val = recs[max(ok_x)]["cv_mae_ev"] * 1000.0 if max(ok_x) == max(by_track["track3"]) else None
        bidx = min(ok_x, key=lambda k: recs[k]["cv_mae_ev"])
        bval = recs[bidx]["cv_mae_ev"] * 1000.0
        ax.annotate(f"Best #{bidx}: {bval:.3f} meV", xy=(bidx, bval), xytext=(bidx - 0.3, bval + 0.72), ha="right", fontsize=8.8, fontweight="bold", color=COL[tr], arrowprops=dict(arrowstyle="->", color=COL[tr], lw=1.0), zorder=9).set_path_effects(HALO)
        ax.text(0.985, 0.80, "Track 3: no cross-track feature hints adopted\n(steady own capacity-expansion path serves as internal reference)",
                transform=ax.transAxes, ha="right", va="top", fontsize=8.5, color="#166534",
                bbox=dict(boxstyle="round,pad=0.35", fc="#F0FDF4", ec="#BBF7D0"), zorder=12)
        ax.set_xlabel("Formal submission round (grey × on bottom axis = train_failed rounds: #10, #25)")

    ax.set_title(TITLE[tr], loc="left", color="#0F172A", pad=8)

handles = [
    Line2D([0], [0], color="#1D6FD1", lw=2.4, label="Best-so-far CV MAE (running minimum)"),
    Line2D([0], [0], marker="o", color="none", markerfacecolor="#1D6FD1", markersize=7, label="Individual ok run CV MAE"),
    Line2D([0], [0], marker="*", color="none", markerfacecolor="#1D6FD1", markersize=15, label="Frozen Phase-1 test snapshot model"),
    Line2D([0], [0], color="#D97706", linestyle="--", lw=1.8, label="Cross-track prompt hint delivered"),
]
handles.append(Line2D([0], [0], marker="^", color="none", markerfacecolor="#DC2626", markersize=8, label="Off-scale run above axis (see footnote)"))
fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.965), ncol=3, frameon=True,
           facecolor="white", edgecolor="#E2E8F0", fontsize=9.0)
fig.suptitle("Formal HL Search Trajectories (Train-Internal 5-fold CV Only) with Cross-Track Prompt Interventions",
             fontsize=14, fontweight="bold", y=0.994)
foot = (f"CV-only (never locked-test MAE). Last completed formal record {max_ts} UTC from {Path(_args.lineage).name}. Off-scale runs above y-limit (red ▲ at top edge): "
        "Track 1 #1 (25.66 meV) and #20 (934.36 meV diverged outlier, omitted from slope fits); Track 3 #1 (41.8), #2 (44.2), #3 (37.5), #4 (31.0), #5 (29.9) meV.")
fig.text(0.5, 0.006, textwrap.fill(foot, width=135), ha="center", va="bottom", fontsize=8.4, color="#64748B")
fig.subplots_adjust(left=0.07, right=0.985, top=0.885, bottom=0.095, hspace=0.28)
check_overlaps(fig, "fig1")
fig.savefig(OUT / "cv_trajectory_cross_track_markers.png", dpi=220)
plt.close(fig)
print("saved cv_trajectory_cross_track_markers.png")

# ---------------- Figure 2: local pre/post zoom (fit lines only over observed rounds) ----------------
windows = [
    ("track1", "Transfer A (track1 @ #16): graph-topology hint", 15.5, list(range(11, 16)), list(range(16, 20))),
    ("track1", "Transfer B (track1 @ #21): residual clip margin=0.5", 20.5, [17, 18, 19], [21, 22, 23, 24]),
    ("track2", "Transfer C (track2 @ #31): topo_pair hop-basis hint", 30.5, list(range(25, 31)), list(range(31, 35))),
]

fig, axes = plt.subplots(1, 3, figsize=(15.6, 5.5))
for ax, (tr, title, split_x, pre_ids, post_ids) in zip(axes, windows):
    recs = by_track[tr]
    pre = [(x, recs[x]["cv_mae_ev"] * 1000.0) for x in pre_ids if x in recs and recs[x]["status"] == "ok"]
    post = [(x, recs[x]["cv_mae_ev"] * 1000.0) for x in post_ids if x in recs and recs[x]["status"] == "ok"]
    px, py = zip(*pre); qx, qy = zip(*post)
    ls_pre = linregress(px, py)
    ls_post = linregress(qx, qy)

    all_y = list(py) + list(qy)
    ymin_d, ymax_d = min(all_y), max(all_y)
    span_d = ymax_d - ymin_d
    y_lo = ymin_d - span_d * 0.48   # reserve bottom strip for stats box, no collision
    y_hi = ymax_d + span_d * 0.16
    ax.set_ylim(y_lo, y_hi)
    ax.set_xlim(min(px) - 0.8, max(qx) + 0.8)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(True, zorder=0); ax.tick_params(length=0)
    ax.axvline(split_x, color="#D97706", linestyle="--", lw=1.8, zorder=2)
    ax.text(split_x - 0.2, y_hi - span_d * 0.02, "Before", fontsize=8.5, color="#475569", ha="right", va="top", fontweight="bold")
    ax.text(split_x + 0.2, y_hi - span_d * 0.02, "After", fontsize=8.5, color="#B45309", ha="left", va="top", fontweight="bold")

    ax.scatter(px, py, s=62, color="#475569", edgecolor="white", zorder=5)
    ax.scatter(qx, qy, s=62, color="#1D6FD1", edgecolor="white", zorder=5)
    for x, y in pre + post:
        t = ax.text(x, y + span_d * 0.055, f"{y:.3f}", ha="center", va="bottom", fontsize=8.0, color="#1E293B", zorder=6)
        t.set_path_effects(HALO)

    fx_pre = np.linspace(min(px), max(px), 20)
    ax.plot(fx_pre, ls_pre.intercept + ls_pre.slope * fx_pre, color="#475569", lw=2, zorder=3)
    fx_post = np.linspace(min(qx), max(qx), 20)
    ax.plot(fx_post, ls_post.intercept + ls_post.slope * fx_post, color="#1D6FD1", lw=2, zorder=3)

    ax.set_title(title, fontsize=10.5, loc="left", pad=10)
    ax.set_xlabel("Formal round #")
    ax.set_ylabel("CV MAE (meV)")
    ax.set_xticks(list(px) + list(qx))

    pre_mean, post_mean = float(np.mean(py)), float(np.mean(qy))
    pre_best, post_best = min(py), min(qy)
    txt = (f"Window mean: {pre_mean:.3f} → {post_mean:.3f} ({post_mean - pre_mean:+.3f} meV)\n"
           f"Window best: {pre_best:.3f} → {post_best:.3f} ({post_best - pre_best:+.3f} meV)\n"
           f"Local slope: {ls_pre.slope:+.3f} → {ls_post.slope:+.3f} meV/round")
    ax.text(0.5, 0.035, txt, transform=ax.transAxes, fontsize=8.2, va="bottom", ha="center",
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#E2E8F0"), zorder=10)

fig.suptitle("Local Pre/Post Zoom Around Cross-Track Prompts (Train-Internal CV Only, Descriptive)",
             fontsize=13, fontweight="bold", y=0.985)
fig.text(0.5, 0.01, textwrap.fill(f"Small-n observational windows; Transfer B pre-window (#17–19) sits right after Gtopo refinement, and #20 (934.4 meV outlier) is omitted — interpret running-best & plateau-break trends alongside. "
         f"Batch prompts also contained other suggestions. Latest completed record {max_ts} UTC.", width=165), ha="center", va="bottom", fontsize=8.2, color="#64748B")
fig.subplots_adjust(left=0.055, right=0.99, top=0.835, bottom=0.21, wspace=0.24)
check_overlaps(fig, "fig2")
fig.savefig(OUT / "cv_pre_post_intervention_zoom.png", dpi=220)
plt.close(fig)
print("saved cv_pre_post_intervention_zoom.png")
