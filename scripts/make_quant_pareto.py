#!/usr/bin/env python3
"""Render local two-panel Pareto plot of on-disk size vs locked-test MAE for Track 2 quantization."""
from pathlib import Path
import json, textwrap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe
import numpy as np
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
_ap = __import__("argparse").ArgumentParser()
_ap.add_argument("--out-dir", default=str(ROOT / "docs" / "figures"))
_args = _ap.parse_args()
OUT = Path(_args.out_dir)
OUT.mkdir(parents=True, exist_ok=True)
data = json.loads((ROOT / "docs" / "quantization" / "quant_pareto_points.json").read_text())
pts = {p["key"]: p for p in data["points"]}
schnet_mae = 11.539902816312207

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10.5,
    "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.labelsize": 11, "xtick.labelsize": 9.8, "ytick.labelsize": 9.8,
    "text.color": "#1E293B", "axes.labelcolor": "#1E293B", "axes.edgecolor": "#CBD5E1",
    "grid.color": "#EDF2F7", "grid.linewidth": 0.8,
})
HALO = [pe.withStroke(linewidth=3.2, foreground="white")]
C_DROP = "#1D6FD1"
C_PACK = "#D97706"
C_REF = "#475569"
C_BAD = "#DC2626"

# Frontier with epsilon tolerance 1e-4 meV for numerical ties
front_keys = ["int8_block_packed", "bf16_packed_u16", "fp16_scaled_packed", "wa_fp16_wt_fp32", "fp32_i32", "lossless_fp64_i32"]
front_pts = sorted([(pts[k]["size_mb"], pts[k]["test_mae_meV"], k) for k in front_keys])


def style(ax, logy=False):
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(True, which="major", color="#EDF2F7", linewidth=0.8, zorder=0)
    if logy:
        ax.grid(True, which="minor", color="#F4F6F9", linewidth=0.5, zorder=0)
        ax.set_yscale("log")
    ax.set_axisbelow(True); ax.tick_params(length=0)


def callout(ax, text, xy, xytext, color="#1E293B", bold=False, fs=9.0, ha="center", rad=0.0):
    a = ax.annotate(text, xy=xy, xytext=xytext, ha=ha, va="center", fontsize=fs,
                    fontweight="bold" if bold else "normal", color=color,
                    arrowprops=dict(arrowstyle="->", color="#94A3B8", lw=1.1, shrinkA=4, shrinkB=5,
                                    connectionstyle=f"arc3,rad={rad}"), zorder=12)
    a.set_path_effects(HALO)
    return a


def draw_overview(ax):
    style(ax, logy=True)
    ax.set_xlim(0.2, 15.4)
    ax.set_ylim(5.0, 7500)
    ax.set_xticks([1, 2, 4, 6, 8, 10, 12, 14])
    ax.set_xlabel("On-disk model.npz size (MB; np.savez_compressed unless marked raw)")
    ax.set_ylabel("Locked-test MAE (meV, log scale; lower is better)")
    ax.set_title("A. Full overview — accuracy cliff below ~0.7 MB", loc="left", color="#0F172A")

    ax.axhline(schnet_mae, color=C_REF, linestyle="--", lw=1.3, zorder=1)
    t = ax.text(15.1, schnet_mae * 1.12, "Public SchNet test MAE = 11.54 meV (above line = loses)", ha="right", va="bottom", fontsize=8.5, color=C_REF, fontweight="bold")
    t.set_path_effects(HALO)

    fx = [p[0] for p in front_pts]; fy = [p[1] for p in front_pts]
    ax.plot(fx, fy, linestyle=(0, (5, 2)), color="#3B82F6", lw=2.0, zorder=3)

    # Points
    p = pts["raw_fp64"]
    ax.scatter([p["size_mb"]], [p["test_mae_meV"]], marker="s", s=85, color=C_REF, edgecolor="white", zorder=7)
    ax.scatter([pts["lossless_fp64_zlib"]["size_mb"]], [pts["lossless_fp64_zlib"]["test_mae_meV"]], marker="o", s=100, color=C_DROP, edgecolor="white", lw=1.4, zorder=8)
    for k in ("fp32_i32", "wa_fp16_wt_fp32", "wa_bf16_wt_fp32"):
        p = pts[k]
        is_star = k in ("fp32_i32", "wa_fp16_wt_fp32")
        ax.scatter([p["size_mb"]], [p["test_mae_meV"]], marker="*" if is_star else "o", s=280 if is_star else 90,
                   color=C_DROP if is_star else "#60A5FA", edgecolor="white", lw=1.3, zorder=9)
    for k in ("fp16_scaled_packed", "bf16_packed_u16", "int8_block_packed", "int8_g256_packed"):
        p = pts[k]
        col = C_PACK if k == "fp16_scaled_packed" else C_BAD
        ax.scatter([p["size_mb"]], [p["test_mae_meV"]], marker="^", s=115, facecolor="white", edgecolor=col, lw=2.0, zorder=8)

    # Highlight practical cluster box (zoomed in Panel B)
    ax.add_patch(Rectangle((0.60, 8.7), width=1.38, height=1.8, fill=True, facecolor="#DBEAFE", alpha=0.28,
                           edgecolor=C_DROP, linestyle=":", lw=1.3, zorder=2))

    # Clean non-overlapping callouts with generous separation
    callout(ax, "INT8 group-256\n0.45 MB · 2,499 meV", (0.453, 2499), (1.1, 4400), color="#B91C1C", fs=8.8, ha="left")
    callout(ax, "INT8 per-block\n0.41 MB · 1,782 meV", (0.411, 1782), (1.1, 1650), color="#B91C1C", fs=8.8, ha="left")
    callout(ax, "BF16 weights (packed)\n0.66 MB · MAE 55.5 meV", (0.663, 55.5), (2.6, 78.0), color="#B91C1C", bold=True, fs=8.8, ha="left")
    callout(ax, "Practical cluster: MAE 9.22–9.57 meV\n(zoomed individually in Panel B →)", (1.6, 8.75), (3.4, 6.2), color=C_DROP, bold=True, fs=8.6, ha="left")
    callout(ax, "Lossless FP64 compressed\n1.77–1.80 MB · 9.216 meV (diff = 0)", (1.80, 9.35), (4.6, 21.0), color="#1E40AF", fs=8.6, ha="left")
    callout(ax, "Original uncompressed\n13.86 MB · 9.216 meV", (13.86, 9.216), (14.9, 6.3), color=C_REF, fs=8.6, ha="right")

    ax.legend(handles=[
        Line2D([0], [0], linestyle=(0, (5, 2)), color="#3B82F6", lw=2, label="Non-dominated Pareto front"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=C_DROP, markersize=8, label="Drop-in in unmodified predict.py"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor="white", markeredgecolor=C_PACK, markeredgewidth=1.8, markersize=9, label="Packed (needs small unpack wrapper)"),
    ], loc="upper right", frameon=True, facecolor="white", framealpha=0.96, edgecolor="#E2E8F0", fontsize=8.2)


def draw_zoom(ax):
    style(ax, logy=False)
    ax.set_xlim(0.58, 2.08)
    ax.set_ylim(8.5, 11.95)
    ax.set_xlabel("On-disk compressed model.npz size (MB)")
    ax.set_ylabel("Locked-test MAE (meV, linear scale)")
    ax.set_title("B. Zoom on the useful frontier (beats-SchNet region)", loc="left", color="#0F172A")

    ax.axhline(schnet_mae, color=C_REF, linestyle="--", lw=1.3, zorder=1)
    t = ax.text(2.04, schnet_mae + 0.04, "Public SchNet test MAE = 11.54 meV", ha="right", va="bottom", fontsize=8.8, color=C_REF, fontweight="bold")
    t.set_path_effects(HALO)

    zkeys = ["fp16_scaled_packed", "wa_fp16_wt_fp32", "fp32_i32", "lossless_fp64_i32"]
    zf = sorted([(pts[k]["size_mb"], pts[k]["test_mae_meV"]) for k in zkeys])
    ax.plot([p[0] for p in zf], [p[1] for p in zf], linestyle=(0, (5, 2)), color=C_DROP, lw=2.0, zorder=3)

    # Points
    p = pts["fp16_scaled_packed"]
    ax.scatter([p["size_mb"]], [p["test_mae_meV"]], marker="^", s=130, facecolor="white", edgecolor=C_PACK, lw=2.0, zorder=9)

    p = pts["wa_fp16_wt_fp32"]
    ax.scatter([p["size_mb"]], [p["test_mae_meV"]], marker="*", s=300, color=C_DROP, edgecolor="white", lw=1.5, zorder=10)

    p = pts["wa_bf16_wt_fp32"]
    ax.scatter([p["size_mb"]], [p["test_mae_meV"]], marker="o", s=95, color="#60A5FA", edgecolor="white", lw=1.4, zorder=8)

    p = pts["fp32_i32"]
    ax.scatter([p["size_mb"]], [p["test_mae_meV"]], marker="*", s=360, color=C_DROP, edgecolor="white", lw=1.6, zorder=11,
               path_effects=[pe.withStroke(linewidth=4, foreground="#DBEAFE")])

    p = pts["lossless_fp64_zlib"]
    ax.scatter([p["size_mb"]], [p["test_mae_meV"]], marker="o", s=95, color=C_DROP, edgecolor="white", lw=1.4, zorder=9)
    p2 = pts["lossless_fp64_i32"]
    ax.scatter([p2["size_mb"]], [p2["test_mae_meV"]], marker="o", s=40, color="#60A5FA", edgecolor="white", lw=1.0, zorder=8)

    # Off-frontier note via small upward arrow from BF16 point location below bottom

    # Clean callouts
    callout(ax, "Scaled FP16 (packed*)\n0.69 MB · 9.571 meV", (0.688, 9.571), (0.62, 10.25), color="#B45309", bold=True, fs=8.6, ha="left")
    callout(ax, "wa FP16 / wt FP32 (drop-in)\n0.80 MB · 9.222 meV (+0.006)", (0.801, 9.222), (0.70, 8.95), color=C_DROP, bold=True, fs=8.7, ha="left")
    callout(ax, "wa BF16 / wt FP32\n0.82 MB · 9.343 (dominated)", (0.823, 9.343), (1.12, 10.95), color="#3B6C99", fs=8.4, ha="left")
    callout(ax, "FP32 weights (drop-in)\n1.03 MB · 9.21627 meV", (1.033, 9.2163), (1.30, 9.55), color=C_DROP, bold=True, fs=9.0, ha="left")
    callout(ax, "Lossless FP64\n1.77–1.80 MB · diff = 0\n(MAE 9.21627 meV)", (1.79, 9.21627), (1.70, 10.35), color="#1E40AF", fs=8.4, ha="center")

    ax.set_ylim(8.55, 11.95)


fig, axes = plt.subplots(1, 2, figsize=(15.2, 6.7), gridspec_kw={"width_ratios": [1.08, 1.0]})
draw_overview(axes[0])
draw_zoom(axes[1])
fig.suptitle("Track 2 (track2_formal_040): On-Disk Size vs. Quantization Level — Locked-Test MAE Trade-off",
             fontsize=14, fontweight="bold", y=0.985)
foot = ("Locked test_idx N=23,380 (evaluated post-search; labels in memory only). All sizes are real np.savez_compressed container bytes (except raw uncompressed reference at 13.86 MB; FP64 int32-cm variant 1.77 MB). "
        "Drop-in frontier runs from 0.80 → 1.03 → 1.80 MB with MAE 9.222 → 9.216 meV (vs SchNet 11.54). Drop-in points verified against unmodified predict.py (max check diff ≤2e-9 meV). *Packed scaled-FP16 stores scaled float16 codes + scales (needs small dequant wrapper; MAE computed with exact dequantized FP64 weights).")
foot += " BF16 packed (0.66 MB, 55.5 meV) lies above Panel B zoom." if "BF16 packed (0.66 MB, 55.5 meV)" not in foot else ""
fig.text(0.5, 0.012, textwrap.fill(foot, width=175), ha="center", va="bottom", fontsize=8.2, color="#64748B", linespacing=1.35)
fig.subplots_adjust(left=0.065, right=0.985, top=0.89, bottom=0.17, wspace=0.22)

# Overlap & bounds check
fig.canvas.draw(); r = fig.canvas.get_renderer()
legs = [ax.get_legend() for ax in fig.axes if ax.get_legend() is not None]
leg_ids = {id(t) for leg in legs for t in leg.get_texts()}
boxes = []
for t in fig.findobj(matplotlib.text.Text):
    if t.get_visible() and t.get_text().strip() and id(t) not in leg_ids and len(t.get_text().strip()) > 2:
        boxes.append((t.get_text()[:34], matplotlib.text.Text.get_window_extent(t, r)))
for leg in legs:
    boxes.append(("<LEGEND>", leg.get_window_extent(r)))
bad = []
for i in range(len(boxes)):
    for j in range(i+1, len(boxes)):
        a, b = boxes[i][1], boxes[j][1]
        if min(a.x1, b.x1)-max(a.x0, b.x0) > 2 and min(a.y1, b.y1)-max(a.y0, b.y0) > 2:
            bad.append((boxes[i][0], boxes[j][0]))
out = []
for ax in fig.axes:
    ab = ax.get_window_extent(r)
    for t in ax.texts:
        bb = t.get_window_extent(r)
        if bb.x0 < ab.x0 - 2 or bb.x1 > ab.x1 + 2 or bb.y0 < ab.y0 - 2 or bb.y1 > ab.y1 + 2:
            out.append(t.get_text()[:30])
print("Text/legend overlaps:", len(bad), bad, "out_of_axes:", out)
assert not bad and not out
fig.savefig(OUT / "quantization_size_vs_mae_pareto.png", dpi=220)
print("saved", OUT / "quantization_size_vs_mae_pareto.png")
