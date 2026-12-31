#!/usr/bin/env python3
"""Reproduce README Pareto figures A (learnable parameters vs MAE) and B (training cost vs MAE).

Dependencies: numpy, matplotlib, scipy.
Usage: python scripts/make_pareto_figures.py [--out-dir docs/figures]

Sources read locally from repository files:
- docs/final_metrics.json          (Stage-5 final locked-test MAEs after 40 formal rounds)
- FINAL_FROZEN_MANIFEST.json       (exact fresh-refit wall times on 97,703 train labels)
- docs/snapshot_test_results.json  (Phase-1 frozen snapshot locked-test MAEs)

Pairing rules (verified directly against publisher PDF tables by cell coordinates):
- GotenNet Table 8 lists parameters and training GPU days for shared-coefficient (hat) variants
  (GotenNet-S_hat / B_hat / L_hat). We pair them ONLY with U0 MAE of the SAME hat variant from
  Table 7 (3.89 / 3.76 / 3.67 meV). Cross-check: Table 8 std. MAE values (0.67/0.61/0.56) equal
  the Table 7 hat rows' std. MAE, not the non-hat rows (0.60/0.56/0.52).
- Non-hat GotenNet-L (U0 = 3.37 meV, parameter count not listed in Table 8) and Wigner Kernels
  (full KRR, ~4.2 meV) are drawn as labeled horizontal reference lines.
- External-pretrained models are excluded: different information budget.
"""
from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe
import numpy as np
from scipy.interpolate import PchipInterpolator

ROOT = Path(__file__).resolve().parents[1]
_ap = argparse.ArgumentParser()
_ap.add_argument("--out-dir", default=str(ROOT / "docs" / "figures"))
_args = _ap.parse_args()
OUT = Path(_args.out_dir)
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11.5,
    "axes.titlepad": 12,
    "axes.labelpad": 8,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "xtick.color": "#4A5568",
    "ytick.color": "#4A5568",
    "text.color": "#1E293B",
    "axes.labelcolor": "#1E293B",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 1.0,
    "grid.color": "#EDF2F7",
    "grid.linewidth": 0.8,
    "savefig.dpi": 300,
})

C_T2 = "#1D6FD1"
C_T2S = "#60A5FA"
C_T1 = "#E08A2B"
C_T3 = "#4E9A82"
C_TGT = "#2D3748"
C_LIT = "#7C8B9F"
HALO = [pe.withStroke(linewidth=3.2, foreground="white")]

snap_res = json.loads((ROOT / "docs" / "snapshot_test_results.json").read_text())
fin_res = json.loads((ROOT / "docs" / "final_metrics.json").read_text())
mf = json.loads((ROOT / "FINAL_FROZEN_MANIFEST.json").read_text())

fin_map = {r["submission_id"]: r for r in fin_res["results"]}
refit_s = {r["submission_id"]: r["refit_wall_time_s"] for r in mf["fresh_refit_records"]}

# Final Track 2 linear weights verified from model.npz: sum(wa0..wa9) + sum(wt0..wt9) = 186,578 (+10 scalar biases)
T2_FINAL_PARAMS = 186_578
t2_final_mae = fin_map["track2_formal_040_seed0"]["test_mae_ev"] * 1000.0
t1_final_mae = fin_map["track1_formal_040_seed0"]["test_mae_ev"] * 1000.0
t3_final_mae = fin_map["track3_formal_040_seed0"]["test_mae_ev"] * 1000.0

t2_snap_mae = next(r for r in snap_res["results"] if r["name"] == "track2_winner")["test_mae_ev"] * 1000.0
t1_snap_mae = next(r for r in snap_res["results"] if r["name"] == "track1_winner")["test_mae_ev"] * 1000.0
tgt_mae = snap_res["target_public_schnet"]["test_mae_ev"] * 1000.0

LIT_PTS = [
    (r"Equiformer", 3.5, 6.59),
    (r"TensorNet", 4.0, 3.90),
    (r"GotenNet-$\hat{\mathrm{S}}$", 6.1, 3.89),
    (r"GotenNet-$\hat{\mathrm{B}}$", 9.2, 3.76),
    (r"GotenNet-$\hat{\mathrm{L}}$", 18.3, 3.67),
    (r"EquiformerV2", 11.2, 6.17),
    (r"Allegro", 17.9, 4.70),
    (r"Geoformer", 50.6, 4.43),
]

PARAM_POINTS = [
    (0.17, t2_snap_mae, "Track2 snapshot"),
    (T2_FINAL_PARAMS / 1e6, t2_final_mae, "Track2 final"),
    (0.455909, tgt_mae, "SchNet"),
] + [(p, m, n) for n, p, m in LIT_PTS]

frontier = []
for x, y, name in sorted(PARAM_POINTS, key=lambda t: t[0]):
    if not frontier or y < frontier[-1][1] - 1e-12:
        frontier.append((x, y, name))
print("Combined non-dominated frontier:", [(round(x, 4), round(y, 4), n) for x, y, n in frontier])


def style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, which="major", alpha=1.0, zorder=0)
    ax.grid(False, which="minor")
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def callout(ax, text, xy, xy_text, color="#1E293B", bold=False, fontsize=9.5, align="center", rad=0.0, lw=1.0):
    ann = ax.annotate(
        text, xy=xy, xycoords="data", xytext=xy_text, textcoords="data",
        fontsize=fontsize, fontweight="bold" if bold else "normal", color=color, ha=align, va="center",
        arrowprops=dict(arrowstyle="->", color="#94A3B8" if color != C_T2 else C_T2, lw=lw, shrinkA=4, shrinkB=6,
                        connectionstyle=f"arc3,rad={rad}"),
        zorder=12,
    )
    ann.set_path_effects(HALO)
    return ann


def hline_label(ax, x, y, text, color, ha="left", va="bottom", fontsize=8.2, transform=None):
    t = ax.text(x, y, text, fontsize=fontsize, color=color, ha=ha, va=va, fontweight="bold",
                transform=transform or ax.transData, zorder=8)
    t.set_path_effects(HALO)
    return t


def draw_params(ax):
    style_ax(ax)
    ax.set_xscale("log")
    ax.set_xlim(0.11, 95)
    ax.set_ylim(1.6, 21.2)
    ax.set_xlabel("Learnable parameters (M, log scale; fewer is better)")
    ax.set_ylabel("MAE (meV; lower is better)")
    ax.set_title("A. Parameter efficiency vs. accuracy", loc="left", color="#0F172A")

    ax.text(0.121, 5.55, "BETTER: lower-left", fontsize=8.2, fontweight="bold", color="#15803D", va="center", ha="left",
            bbox=dict(boxstyle="round,pad=0.32", fc="#F0FDF4", ec="#BBF7D0", lw=0.9), zorder=8)

    ax.axhline(4.2, color="#64748B", linestyle=(0, (2, 3)), linewidth=1.3, zorder=1)
    hline_label(ax, 0.12, 4.36, "Wigner Kernels ~4.2 (full KRR)", "#475569", ha="left", va="bottom")

    ax.axhline(3.37, color="#64748B", linestyle=(0, (4, 2, 1, 2)), linewidth=1.2, zorder=1)
    hline_label(ax, 0.12, 3.18, "GotenNet-L (non-hat) 3.37\nparams not listed (Table 8)", "#475569", ha="left", va="top", fontsize=8.0)

    # Phase-1 Track 1 kernel reference line (cleanly between 9.22 and 11.54)
    ax.axhline(t1_snap_mae, color=C_T1, linestyle=(0, (5, 3)), linewidth=1.3, alpha=0.85, zorder=1)
    hline_label(ax, 90.0, t1_snap_mae - 0.28, "Phase-1 Track 1 (kernel) = 10.07  ·  57k prototypes", "#B45309", ha="right", va="top")

    front_names = {n for _, _, n in frontier}
    for name, pm, mae in LIT_PTS:
        on_f = name in front_names
        ax.scatter([pm], [mae], s=92, marker="o", facecolor="white" if on_f else "#F1F5F9",
                   edgecolor="#3B6C99" if on_f else "#94A3B8", linewidth=1.8 if on_f else 1.3, zorder=6)

    fx = np.array([p[0] for p in frontier])
    fy = np.array([p[1] for p in frontier])
    f_lin = PchipInterpolator(np.log10(fx), fy)
    lx_dense = np.linspace(np.log10(fx[0]), np.log10(fx[-1]), 400)
    ax.plot(10 ** lx_dense, f_lin(lx_dense), color=C_T2, linestyle=(0, (5, 2)), linewidth=2.0, zorder=4)

    # Measured points
    ax.scatter([0.455909], [tgt_mae], s=125, marker="D", color=C_TGT, edgecolor="white", linewidth=1.4, zorder=9)
    ax.scatter([0.17], [t2_snap_mae], s=150, marker="o", color=C_T2S, edgecolor="white", linewidth=1.3, zorder=9)
    ax.scatter([T2_FINAL_PARAMS / 1e6], [t2_final_mae], s=360, marker="*", color=C_T2, edgecolor="white", linewidth=1.6, zorder=10,
               path_effects=[pe.withStroke(linewidth=4, foreground="#DBEAFE")])

    callout(ax, f"Track 2 final (featured)\n0.187M weights · {t2_final_mae:.2f} meV",
            (T2_FINAL_PARAMS / 1e6, t2_final_mae), (1.35, 5.45), color=C_T2, bold=True, fontsize=9.3, align="center")
    callout(ax, f"Track 2 Phase-1 snapshot\n0.17M · {t2_snap_mae:.2f} meV", (0.17, t2_snap_mae), (0.118, 15.8),
            color="#2563EB", bold=True, fontsize=9.0, align="left")
    callout(ax, f"SchNet target\n0.456M · {tgt_mae:.2f} meV", (0.455909, tgt_mae), (0.80, 16.8),
            color=C_TGT, bold=True, fontsize=9.0, align="left", rad=0.05)

    lit_labels = [
        (r"Equiformer", 3.5, 6.59, (2.8, 9.4)),
        (r"EquiformerV2", 11.2, 6.17, (15.5, 8.6)),
        (r"TensorNet", 4.0, 3.90, (2.85, 2.15)),
        (r"GotenNet-$\hat{\mathrm{S}}$", 6.1, 3.89, (5.9, 5.35)),
        (r"GotenNet-$\hat{\mathrm{B}}$", 9.2, 3.76, (10.2, 2.10)),
        (r"GotenNet-$\hat{\mathrm{L}}$", 18.3, 3.67, (25.5, 2.35)),
        (r"Allegro", 17.9, 4.70, (24.0, 5.55)),
        (r"Geoformer", 50.6, 4.43, (52.0, 6.1)),
    ]
    for label, x, y, (tx, ty) in lit_labels:
        callout(ax, label, (x, y), (tx, ty), color="#475569", fontsize=8.5, rad=0.04)

    ax.legend(handles=[
        Line2D([0], [0], linestyle=(0, (5, 2)), color=C_T2, lw=2.0, label="Combined Pareto front (cross-split)"),
        Line2D([0], [0], marker="*", color="none", markerfacecolor=C_T2, markersize=14, label="Track 2 final (locked test_idx)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=C_T2S, markersize=7, label="Track 2 Phase-1 snapshot"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor=C_TGT, markersize=7, label="SchNet (locked test_idx)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor="#3B6C99", markersize=7, label="Literature (other splits)"),
    ], loc="upper right", bbox_to_anchor=(0.99, 0.99), frameon=True, facecolor="white", framealpha=0.96,
        edgecolor="#E2E8F0", fontsize=8.2)


P1_FOOT = ("Combined frontier spans parametric points (measured + cross-split literature). Both Track 2 measured points (Phase-1 snapshot and 40-round final, 0.187M weights) sit on the frontier. "
           "GotenNet points pair matching shared-coefficient (hat) params (Table 8) & U0 MAE (Table 7). External-pretrained models excluded.")


def draw_train(ax):
    style_ax(ax)
    ax.set_xscale("log")
    ax.set_xlim(0.06, 135)
    ax.set_ylim(1.8, 23.0)
    ax.set_xlabel("Single-model training / refit wall time (hours, log scale)")
    ax.set_ylabel("MAE (meV; lower is better)")
    ax.set_title("B. Training barrier vs. accuracy", loc="left", color="#0F172A")

    ax.axvspan(0.06, 0.9, color="#EFF6FF", alpha=0.55, zorder=0)
    ax.axvspan(15, 70, color="#F8FAFC", alpha=0.9, zorder=0)
    ax.text(0.072, 21.9, "CPU 32 threads\n(measured full-train refits)", fontsize=8.0, color="#3B82F6", fontweight="bold", va="top")

    t_mae = tgt_mae
    ax.axhline(t_mae, color=C_TGT, linestyle=(0, (5, 3)), linewidth=1.4, zorder=2)
    hline_label(ax, 2.0, t_mae + 0.28, f"SchNet test MAE = {t_mae:.2f} meV  (training wall n/a)", C_TGT,
                ha="left", va="bottom", fontsize=8.5)

    for name, avg_h, lo_h, hi_h, y, (tx, ty) in [
        (r"GotenNet-$\hat{\mathrm{B}}$" + " (A100)\nU0 = 3.76 meV", 1.15 * 24, 0.75 * 24, 1.92 * 24, 3.76, (16.0, 7.8)),
        (r"GotenNet-$\hat{\mathrm{L}}$" + " (A100)\nU0 = 3.67 meV", 1.87 * 24, 1.37 * 24, 2.33 * 24, 3.67, (62.0, 5.6)),
    ]:
        ax.errorbar([avg_h], [y], xerr=[[avg_h - lo_h], [hi_h - avg_h]], fmt="^", markersize=10,
                    markerfacecolor="white", markeredgecolor=C_LIT, markeredgewidth=1.8,
                    ecolor="#94A3B8", elinewidth=1.4, capsize=4, zorder=6)
        callout(ax, name, (avg_h, y), (tx, ty), color="#475569", fontsize=8.8)

    # Final seed-0 full-train refits (97,703 labels)
    t2_h = refit_s["track2_formal_040_seed0"] / 3600.0
    t1_h = refit_s["track1_formal_040_seed0"] / 3600.0
    t3_h = refit_s["track3_formal_040_seed0"] / 3600.0
    for x, y, col, sz in ((t3_h, t3_final_mae, C_T3, 85), (t1_h, t1_final_mae, C_T1, 90), (t2_h, t2_final_mae, C_T2, 140)):
        ax.scatter([x], [y], s=sz, marker="s", color=col, edgecolor="white", linewidth=1.5, zorder=8,
                   path_effects=[pe.withStroke(linewidth=3, foreground="#DBEAFE" if col == C_T2 else "white")])

    callout(ax, f"Track 2 final (featured)\n{t2_h*60:.1f} min CPU · {t2_final_mae:.2f} meV", (t2_h, t2_final_mae),
            (0.068, 5.6), color=C_T2, bold=True, fontsize=9.2, align="left")
    callout(ax, f"Track 1 final (seed 0)\n{t1_h*60:.1f} min · {t1_final_mae:.2f} meV", (t1_h, t1_final_mae),
            (0.85, 6.8), color="#B45309", fontsize=8.8, align="center")
    callout(ax, f"Track 3 final (seed 0)\n{t3_h*60:.1f} min · {t3_final_mae:.2f} meV", (t3_h, t3_final_mae),
            (1.35, 16.2), color="#3F7D68", fontsize=8.8, align="left")

    ax.text(0.068, 2.5, "BETTER: lower-left", fontsize=8.3, fontweight="bold", color="#15803D", va="center",
            bbox=dict(boxstyle="round,pad=0.32", fc="#F0FDF4", ec="#BBF7D0", lw=0.9), zorder=8)

    ax.legend(handles=[
        Line2D([0], [0], marker="s", color="none", markerfacecolor=C_T2, markersize=9, label="Final full-train refit (CPU, 32 threads)"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor="white", markeredgecolor=C_LIT, markersize=9, label="Lit. A100 training (avg ± min–max)"),
    ], loc="upper right", bbox_to_anchor=(0.99, 0.99), frameon=True, facecolor="white", framealpha=0.96,
        edgecolor="#E2E8F0", fontsize=8.4)


P2_FOOT = ("Squares: locked test_idx MAE vs fresh CPU full-train refit of 40-round winners (seed 0, 97,703 labels, 32 threads). Triangles: published QM9 U0 MAE (Table 7) vs A100 GPU-days min–max (Table 8) "
           "for matching shared-coefficient (hat) variants. Cross-hardware times compare resource barriers, not speedups.")


def check_text_overlaps(fig, tag):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    legs = list(fig.legends) + [ax.get_legend() for ax in fig.axes if ax.get_legend() is not None]
    leg_text_ids = {id(txt) for leg in legs if leg.get_visible() for txt in leg.get_texts()}
    boxes = []
    for t in fig.findobj(matplotlib.text.Text):
        if not t.get_visible() or not t.get_text().strip() or id(t) in leg_text_ids:
            continue
        bb = matplotlib.text.Text.get_window_extent(t, renderer=r)
        boxes.append((t.get_text().replace("\n", " ")[:38], bb))
    for leg in legs:
        if leg.get_visible():
            boxes.append(("<LEGEND BOX>", leg.get_window_extent(renderer=r)))
    bad = []
    for ax in fig.axes:
        ab = ax.get_window_extent(renderer=r)
        for t in ax.texts:
            if isinstance(t, matplotlib.text.Annotation) and t.get_visible():
                bb = matplotlib.text.Text.get_window_extent(t, renderer=r)
                if bb.x0 < ab.x0 - 2 or bb.x1 > ab.x1 + 2 or bb.y0 < ab.y0 - 2 or bb.y1 > ab.y1 + 2:
                    bad.append((t.get_text()[:30], "OUT_OF_AXES_BOUNDS"))
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i][1], boxes[j][1]
            ox = min(a.x1, b.x1) - max(a.x0, b.x0)
            oy = min(a.y1, b.y1) - max(a.y0, b.y0)
            if ox > 2 and oy > 2:
                bad.append((boxes[i][0], boxes[j][0]))
    print(f"[{tag}] text/legend/bounds issues: {len(bad)}", bad)
    assert not bad, f"Figure layout issues in {tag}: {bad}"


for fn, draw_fn, foot in (("pareto_parameter_mae.png", draw_params, P1_FOOT), ("pareto_training_mae.png", draw_train, P2_FOOT)):
    fig, ax = plt.subplots(figsize=(8.8, 6.6))
    draw_fn(ax)
    fig.subplots_adjust(left=0.10, right=0.975, top=0.91, bottom=0.19)
    fig.text(0.5, 0.018, textwrap.fill(foot, width=108), ha="center", va="bottom", fontsize=7.8, color="#64748B", linespacing=1.35)
    check_text_overlaps(fig, fn)
    fig.savefig(OUT / fn, dpi=300)
    plt.close(fig)
    print("wrote", fn)
