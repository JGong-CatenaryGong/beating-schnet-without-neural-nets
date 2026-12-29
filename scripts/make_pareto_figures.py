#!/usr/bin/env python3
"""Polished local Pareto figures A (params vs MAE) and B (training cost vs MAE) — user review only."""
from __future__ import annotations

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

import argparse

ROOT = Path(__file__).resolve().parents[1]
CLONE = ROOT
MF_PATH = ROOT / "snapshot_manifest.json"
_ap = argparse.ArgumentParser()
_ap.add_argument("--out-dir", default=str(ROOT / "docs" / "figures"))
_args = _ap.parse_args()
OUT = Path(_args.out_dir)
OUT.mkdir(parents=True, exist_ok=True)

# Modern clean scientific style
plt.rcParams.update({
    "font.family": "DejaVu Sans",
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
    "grid.linestyle": "-",
    "savefig.dpi": 300,
})

C_T2 = "#1D6FD1"      # vivid clean blue for featured Track 2
C_T1 = "#E08A2B"      # warm amber for Track 1
C_T3 = "#4E9A82"      # muted sage for Track 3
C_TGT = "#2D3748"     # dark slate for SchNet target
C_LIT = "#7C8B9F"     # soft slate blue-grey for literature

res = json.loads((CLONE / "docs" / "snapshot_test_results.json").read_text())
mf = json.loads(MF_PATH.read_text())
mf_map = {m["model_dir"].split("/")[-1]: m for m in mf["models"]}
res_map = {r["name"]: r for r in res["results"]}
tgt = res["target_public_schnet"]

r_mae = lambda k: res_map[k]["test_mae_ev"] * 1000.0
refit_h = {k: mf_map[k]["refit_wall_time_s_outer"] / 3600.0 for k in ("track2_winner", "track1_winner", "track3_winner")}

HALO = [pe.withStroke(linewidth=3.2, foreground="white")]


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


# Combined parametric points (params in millions)
LIT_PTS = [
    ("TensorNet", 4.0, 3.9),
    ("GotenNet-S", 6.1, 3.71),
    ("GotenNet-B", 9.2, 3.43),
    ("Allegro", 17.9, 4.7),
    ("GotenNet-L", 18.3, 3.37),
]
PARAM_POINTS = [(0.17, r_mae("track2_winner"), "T2"), (0.455909, r_mae("track1_winner") * 0 + tgt["test_mae_ev"] * 1000, "TGT")] + \
               [(p, m, name) for name, p, m in LIT_PTS]

# Compute true non-dominated set (minimize params & MAE)
frontier = []
for x, y, name in sorted(PARAM_POINTS, key=lambda t: t[0]):
    if not frontier or y < frontier[-1][1] - 1e-12:
        frontier.append((x, y, name))
print("Combined non-dominated frontier:", frontier)


def draw_params(ax):
    style_ax(ax)
    ax.set_xscale("log")
    ax.set_xlim(0.11, 48)
    ax.set_ylim(2.0, 21.0)
    ax.set_xlabel("Learnable parameters (M, log scale; fewer is better)")
    ax.set_ylabel("Test MAE (meV; lower is better)")
    ax.set_title("A. Parameter efficiency vs. accuracy", loc="left", color="#0F172A")

    # Soft shaded ideal lower-left corner arrow badge
    ax.text(0.122, 3.15, "BETTER: lower-left", fontsize=8.3, fontweight="bold", color="#15803D", va="center", ha="left",
            bbox=dict(boxstyle="round,pad=0.35", fc="#F0FDF4", ec="#BBF7D0", lw=0.9), zorder=6)
    ax.annotate("", xy=(0.13, 2.35), xytext=(0.19, 2.85), arrowprops=dict(arrowstyle="->", color="#15803D", lw=1.4), zorder=7)

    # Kernel horizontal reference lines (explicit state noted)
    ax.axhline(4.2, color="#64748B", linestyle=(0, (2, 3)), linewidth=1.3, zorder=1)
    ax.text(0.115, 4.38, "Wigner Kernels ~4.2  (full-KRR; retains training set)", fontsize=8.2, color="#475569", fontweight="bold")

    t1_mae = r_mae("track1_winner")
    ax.axhline(t1_mae, color=C_T1, linestyle=(0, (5, 3)), linewidth=1.3, alpha=0.85, zorder=1)
    ax.text(44.0, t1_mae - 0.45, "Track 1 (kernel) = 10.07  ·  57k prototypes", fontsize=8.2, color="#B45309", ha="right", va="top")

    # Literature points: non-frontier Allegro slightly muted, frontier ones highlighted with ring
    front_names = {n for _, _, n in frontier}
    for name, pm, mae in LIT_PTS:
        on_f = name in front_names
        ax.scatter([pm], [mae], s=95, marker="o", facecolor="white" if on_f else "#F1F5F9",
                   edgecolor="#3B6C99" if on_f else "#94A3B8", linewidth=1.8 if on_f else 1.3, zorder=6)

    # Smooth PCHIP frontier curve on log10(x)
    fx = np.array([p[0] for p in frontier])
    fy = np.array([p[1] for p in frontier])
    lx = np.log10(fx)
    f_lin = PchipInterpolator(lx, fy)
    lx_dense = np.linspace(lx.min(), lx.max(), 300)
    ax.plot(10 ** lx_dense, f_lin(lx_dense), color=C_T2, linestyle=(0, (5, 2)), linewidth=2.0, zorder=4)

    # SchNet measured and Track 2 measured (star with white halo)
    ax.scatter([0.455909], [tgt["test_mae_ev"] * 1000], s=125, marker="D", color=C_TGT, edgecolor="white", linewidth=1.4, zorder=9)
    ax.scatter([0.17], [r_mae("track2_winner")], s=340, marker="*", color=C_T2, edgecolor="white", linewidth=1.6, zorder=10,
               path_effects=[pe.withStroke(linewidth=4, foreground="#DBEAFE")])

    # Clean callouts (non-crossing leader lines)
    callout(ax, "Track 2 (featured)\n0.17M params", (0.17, r_mae("track2_winner")), (0.125, 14.4), color=C_T2, bold=True, fontsize=9.6, align="left")
    callout(ax, "SchNet target\n0.456M params", (0.455909, tgt["test_mae_ev"] * 1000), (0.456, 18.3), color=C_TGT, bold=True, fontsize=9.3, align="center", rad=0.0)

    # Literature labels with generous spacing around bottom-right cluster
    lit_labels = [
        ("TensorNet", 4.0, 3.9, (2.1, 6.6)),
        ("GotenNet-S", 6.1, 3.71, (5.5, 8.0)),
        ("Allegro (off front)", 17.9, 4.7, (27.0, 8.2)),
        ("GotenNet-B", 9.2, 3.43, (7.5, 2.75)),
        ("GotenNet-L", 18.3, 3.37, (24.0, 2.65)),
    ]
    for label, x, y, (tx, ty) in lit_labels:
        is_off = "off front" in label
        callout(ax, label if not is_off else "Allegro", (x, y), (tx, ty), color="#64748B", fontsize=8.5, rad=0.05)

    # Legend in clean area above frontier (middle-left open region)
    ax.legend(handles=[
        Line2D([0], [0], linestyle=(0, (5, 2)), color=C_T2, lw=2.0, label="Combined Pareto front (cross-split)"),
        Line2D([0], [0], marker="*", color="none", markerfacecolor=C_T2, markersize=14, label="Track 2 (locked test_idx)"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor=C_TGT, markersize=7, label="SchNet (locked test_idx)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor="#3B6C99", markersize=7, label="Literature (other splits)"),
    ], loc="upper right", bbox_to_anchor=(0.99, 0.99), frameon=True, facecolor="white", framealpha=0.96, edgecolor="#E2E8F0", fontsize=8.4)


P1_FOOT = ("Combined frontier is computed over parametric points (lower parameters & lower MAE preferred); frontier includes both measured and cross-split literature points as marked. "
           "Kernel models (no fixed parameter vector) are horizontal reference lines with their prototype/training-set state noted. Track 2 weights: exact 170,000 floats; SchNet: 455,909.")


def draw_train(ax):
    style_ax(ax)
    ax.set_xscale("log")
    ax.set_xlim(0.08, 130)
    ax.set_ylim(1.8, 23.0)
    ax.set_xlabel("Single-model training / refit wall time (hours, log scale)")
    ax.set_ylabel("Test MAE (meV; lower is better)")
    ax.set_title("B. Training barrier vs. accuracy", loc="left", color="#0F172A")

    # Subtle hardware regime bands
    ax.axvspan(0.08, 0.9, color="#EFF6FF", alpha=0.55, zorder=0)
    ax.axvspan(15, 70, color="#F8FAFC", alpha=0.9, zorder=0)
    ax.text(0.11, 21.6, "CPU 32 threads\n(measured refits)", fontsize=8.2, color="#3B82F6", fontweight="bold", va="top")
    ax.text(50.0, 21.6, "A100 GPU\ntraining (lit.)", fontsize=8.2, color="#64748B", fontweight="bold", va="top", ha="center")

    # SchNet target test MAE line
    t_mae = tgt["test_mae_ev"] * 1000.0
    ax.axhline(t_mae, color=C_TGT, linestyle=(0, (5, 3)), linewidth=1.4, zorder=2)
    ax.text(0.015, t_mae + 0.35, f"SchNet test MAE = {t_mae:.2f} meV  (training wall n/a)", transform=ax.get_yaxis_transform(), fontsize=8.5, color=C_TGT, fontweight="bold", ha="left", va="bottom")

    # Literature A100 training with min-max error bars
    for name, avg_h, lo_h, hi_h, y, (tx, ty) in [
        ("GotenNet-B", 1.15 * 24, 0.75 * 24, 1.92 * 24, 3.43, (15.0, 6.6)),
        ("GotenNet-L", 1.87 * 24, 1.37 * 24, 2.33 * 24, 3.37, (55.0, 6.6)),
    ]:
        ax.errorbar([avg_h], [y], xerr=[[avg_h - lo_h], [hi_h - avg_h]], fmt="^", markersize=10,
                    markerfacecolor="white", markeredgecolor=C_LIT, markeredgewidth=1.8,
                    ecolor="#94A3B8", elinewidth=1.4, capsize=4, zorder=6)
        callout(ax, name + " (A100)", (avg_h, y), (tx, ty), color="#64748B", fontsize=8.8)

    # CPU measured full-train refits
    for key, col, sz in (("track3_winner", C_T3, 85), ("track1_winner", C_T1, 90), ("track2_winner", C_T2, 135)):
        ax.scatter([refit_h[key]], [r_mae(key)], s=sz, marker="s", color=col, edgecolor="white", linewidth=1.5, zorder=8,
                   path_effects=[pe.withStroke(linewidth=3, foreground="#DBEAFE" if key == "track2_winner" else "white")])

    callout(ax, "Track 2 (featured)\n10.8 min CPU · 10.44 meV", (refit_h["track2_winner"], r_mae("track2_winner")), (0.095, 6.3), color=C_T2, bold=True, fontsize=9.4, align="left")
    callout(ax, "Track 1: 23.9 min\n10.07 meV", (refit_h["track1_winner"], r_mae("track1_winner")), (1.6, 8.2), color="#B45309", fontsize=9.0, align="center")
    ax.text(0.28, 19.3, "Track 3 (12.9 min, 19.43 meV)", fontsize=8.5, color="#3F7D68", va="center", path_effects=HALO)

    # Lower-left BETTER badge
    ax.text(0.098, 2.5, "BETTER: lower-left", fontsize=8.3, fontweight="bold", color="#15803D", va="center",
            bbox=dict(boxstyle="round,pad=0.32", fc="#F0FDF4", ec="#BBF7D0", lw=0.9), zorder=8)

    ax.legend(handles=[
        Line2D([0], [0], marker="s", color="none", markerfacecolor=C_T2, markersize=9, label="Full-train refit (CPU, 32 threads)"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor="white", markeredgecolor=C_LIT, markersize=9, label="Lit. A100 training (avg ± min–max)"),
    ], loc="center left", bbox_to_anchor=(0.03, 0.67), frameon=True, facecolor="white", framealpha=0.96, edgecolor="#E2E8F0", fontsize=8.5)


P2_FOOT = ("Y = test MAE on locked test_idx (N=23,380) of each model. CPU refits: full 97,703 training labels, seed 0, 32 threads on build host. A100 training times from GotenNet Table 8. "
           "Cross-hardware wall time compares training resource barriers, not hardware-normalized speedup.")


def save_single(fn, draw_fn, foot):
    fig, ax = plt.subplots(figsize=(8.8, 6.6))
    draw_fn(ax)
    fig.subplots_adjust(left=0.10, right=0.975, top=0.91, bottom=0.19)
    fig.text(0.5, 0.018, textwrap.fill(foot, width=105), ha="center", va="bottom", fontsize=8.0, color="#64748B", linespacing=1.35)
    fig.savefig(OUT / fn, dpi=300)
    plt.close(fig)
    print("wrote", fn)


save_single("pareto_parameter_mae.png", draw_params, P1_FOOT)
save_single("pareto_training_mae.png", draw_train, P2_FOOT)

fig, axes = plt.subplots(1, 2, figsize=(16.6, 6.6))
draw_params(axes[0])
draw_train(axes[1])
fig.subplots_adjust(left=0.055, right=0.99, top=0.89, bottom=0.20, wspace=0.20)
pair_foot = ("Left: parametric points (lower params & lower MAE preferred); combined frontier spans measured and cross-split literature points. Kernel models shown as labeled MAE lines.  "
             "Right: full-train refit wall times vs. test MAE (cross-hardware CPU vs A100 comparison shows resource barrier).")
fig.text(0.5, 0.018, textwrap.fill(pair_foot, width=170), ha="center", va="bottom", fontsize=8.8, color="#64748B", linespacing=1.35)
fig.savefig(OUT / "pareto_AB_polished.png", dpi=300)
plt.close(fig)
print("wrote pair AB polished")
