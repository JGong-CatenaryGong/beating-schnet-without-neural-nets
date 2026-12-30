# Beating Classic SchNet Without Neural Networks
### Autonomous Heuristic Learning (Coding-Agent Program Search) for QM9 `U0` Molecular Energy Prediction

[![License: MITNC-1.1](https://img.shields.io/badge/License-MITNC--1.1-red.svg)](https://github.com/the-shop/mitnc/blob/v1.1/LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25765014.svg)](https://doi.org/10.5281/zenodo.25765014)

**Links**: [Pre-fitted weights & assets (Release v1.0.3)](https://github.com/JGong-CatenaryGong/beating-schnet-without-neural-nets/releases/tag/v1.0.3) · [Full technical report](docs/TECHNICAL_REPORT.md) · [Pre-unblinding freeze tag `snapshot-v1-pre-unblinding`](https://github.com/JGong-CatenaryGong/beating-schnet-without-neural-nets/tree/snapshot-v1-pre-unblinding) · [Raw test metrics JSON](docs/snapshot_test_results.json)

<!-- HERO_CLAIM_START -->
Coding agents (**Heuristic Learning**, model `k3.2-flash`) autonomously wrote **non-neural** programs that beat classic public SchNet on a locked test set (`test_idx`, N = 23,380).

- **Featured compact linear model (Track 2, `track2_formal_022`)**: test MAE **10.443 meV** vs SchNet **11.540 meV** (paired diff **-1.097 meV**, 95% CI **[-1.570, -0.562] meV**), with just **170,000 weights**.
- **Pre-specified CV primary (Track 1, `track1_formal_014`)**: test MAE **10.074 meV** (diff -1.466 meV, 95% CI [-2.074, -0.713] meV). Pre-specified criterion: **MET**.

> **Scope of these numbers**: One-shot locked-test results on CV-frozen snapshots frozen **before** test unblinding (tag `snapshot-v1-pre-unblinding`). **Formal HL search was not stopped and is still running** — ongoing improvements are tracked separately in the CV-only section below.

*Transparency note*: `snapshot_manifest.json` keeps Track 1 as `primary` by the pre-registered lowest-CV rule. Track 2 is highlighted on parameter-efficiency and interpretability grounds; both models independently beat SchNet with 95% paired bootstrap upper bounds < 0.
<!-- HERO_CLAIM_END -->

<!-- HERO_CV_PROGRESS_START -->
> **Ongoing HL update (train-internal CV only, not locked test; cutoff `2026-12-30T08:49:50Z` UTC)**: since the snapshot freeze, continuing search lowered 5-fold CV MAE from **9.375 → 8.937 meV** (Track 1, #24), **9.813 → 9.031 meV** (Track 2, #34), and **14.673 → 12.893 meV** (Track 3, #28). Post-snapshot Track 1/2 rounds include disclosed cross-track prompt hints — see [Section 5](#5-ongoing-hl-progress-train-internal-cv-only) for full provenance.
<!-- HERO_CV_PROGRESS_END -->

## 1. Frozen Snapshot Results (Locked Test, Evaluated Once)

<!-- RESULTS_TABLE_START -->
| Model | Manifest role | Formal CV MAE (meV) | Test MAE (meV) | Test RMSE (meV) | MAE diff vs SchNet (meV) | 95% paired CI (meV) |
|---|---|---:|---:|---:|---:|---:|
| Public SchNet target | Reference checkpoint | — | **11.540** | 30.068 | 0.000 | — |
| **Track 2 (featured linear)** | track_winner (`track2_formal_022`) | 9.813 | **10.443** | 57.209 | -1.097 | [-1.570, -0.562] |
| `track1_winner` (Track 1) | primary (`track1_formal_014`) | 9.375 | **10.074** | 68.797 | -1.466 | [-2.074, -0.713] |
| `track3_winner` (Track 3) | track_winner (`track3_formal_015`) | 14.673 | **19.426** | 72.688 | +7.886 | [+7.275, +8.625] |
| Baseline B0 (BoB+KRR) | baseline_b0 (`frozen_baseline_b0_artifact`) | 89.84 | **89.055** | 132.937 | +77.515 | [+76.371, +78.677] |

**Model size, parameter count, and measured prediction wall time**

| Model | Learned weights / state | Non-redundant size (precision) | Predict wall: test / val / total |
|---|---|---|---|
| Public SchNet target | **455,909 NN weights** | 1.89 MB checkpoint (FP32 weights) | — (precomputed) |
| **Track 2 (featured)** | **170,000** linear weights | **1.98 MB** (FP64 weights 1.36 MB + compact indices/meta) | 61.7&nbsp;/&nbsp;11.5&nbsp;/&nbsp;73.2&nbsp;s |
| Track 1 | 63,555 coeffs + 57k prototypes | 543.05 MB (FP64 prototype descriptors & PCA matrices) | 74.1&nbsp;/&nbsp;28.0&nbsp;/&nbsp;102.1&nbsp;s |
| Track 3 | 20,000 coeffs + landmark dict | 624.48 MB (FP64 landmark dictionaries) | 153.4&nbsp;/&nbsp;65.1&nbsp;/&nbsp;218.5&nbsp;s |
| Baseline B0 | 24k landmarks (Nyström KRR) | 137.09 MB (FP64 BoB landmarks) | 41.2&nbsp;/&nbsp;15.7&nbsp;/&nbsp;57.0&nbsp;s |

<details><summary>Size accounting &amp; compact download notes (click to expand)</summary>

- **Non-redundant size vs raw `.npz`**: Track 2's raw uncompressed `model.npz` is 14.54 MB because 13.16 MB of that is dense `-1`-padded `int64` lookup maps (`cm_a`/`cm_t`). Replacing them with equivalent sorted `int32` selected-column indices and deduplicated shared torsion maps reproduces every original map bit-for-bit and yields **1,984,292 bytes = 1.98 MB** (pure FP64 weights 1.36 MB). Other rows have no dominant index-map redundancy; all sizes are in decimal MB.
- **Lightweight drop-in compact Track 2 file (1.69 MB)**: [`track2_winner_model_compact.npz`](https://github.com/JGong-CatenaryGong/beating-schnet-without-neural-nets/releases/download/v1.0.3/track2_winner_model_compact.npz) (1,685,678 B; SHA-256 `7fcd38f9a7c7074c6c911117fb8f725fede5b6568e40a27d7b3a7b2f94a258bd`) is `np.savez_compressed` on the unchanged FP64 arrays — `predict.py` loads it natively with **identical predictions (`diff = 0.0`)**. Rename it to `model.npz` for direct inference. For strict container-file SHA-256 verification by `evaluate_snapshot.py`, use the original uncompressed `track2_winner_model.npz`.
- **Wall-time measurement conditions**: `predict.py` subprocess wall times measured on the evaluation CPU (dual Xeon E5-2696 v4, 16 threads pinned to 16 physical cores of NUMA node 0).

</details>
<!-- RESULTS_TABLE_END -->

## 2. Pareto Perspective: Parameter Efficiency and Training Barrier

<table>
  <tr>
    <td width="50%"><img src="docs/figures/pareto_parameter_mae.png" alt="Learnable parameters vs. MAE" width="100%"></td>
    <td width="50%"><img src="docs/figures/pareto_training_mae.png" alt="Training wall time vs. MAE" width="100%"></td>
  </tr>
</table>

- **Parameter efficiency**: Track 2 uses **0.17M** linear weights — **2.68× fewer** than SchNet (**0.456M**) with lower locked-test MAE, anchoring the leftmost end of the combined parametric frontier. Track 2's MAE is measured on `test_idx`; literature points are on their own QM9 splits (not paired claims).
- **Scope & model pairing**: This is an efficiency trade-off, **not an absolute-accuracy SOTA claim** — non-hat GotenNet-L (~3.37 meV, parameter count unlisted) and Wigner Kernels (~4.2 meV) reach higher precision and are shown as horizontal reference lines. GotenNet points plot **matching shared-coefficient (hat) variants** for parameters, A100 training time, and MAE. External-pretrained models are excluded (different information budget).
- **Training barrier**: Track 2 refits on CPU in **~10.8 min** via closed-form Ridge / Huber-IRLS (97,703 labels, `--seed 0`), whereas shared-coefficient GotenNet-B̂ / L̂ report multi-day A100 training (**1.15 / 1.87 GPU days** on average). Cross-hardware times compare resource barriers, not speedups.

Provenance & script: [`pareto_sources.json`](docs/figures/pareto_sources.json) · `python scripts/make_pareto_figures.py` ([script](scripts/make_pareto_figures.py)).

<details>
<summary>Exact plotted coordinates and sources (click to expand)</summary>

**Panel A — parametric points** (minimizing both parameters and MAE defines the dashed frontier):

| Model | Params | MAE (meV) | MAE basis | Source |
|---|---:|---:|---|---|
| **Track 2 (measured)** | **0.17M** | **10.44** | Locked `test_idx` | Frozen `model.npz` weights (170,000 floats) + `snapshot_test_results.json` |
| SchNet target (measured) | 0.456M | 11.54 | Locked `test_idx` | `snapshot_test_results.json` (off frontier: dominated by Track 2) |
| Equiformer (lit.) | 3.5M | 6.59 | Published QM9 `U0` | GotenNet Table 8 (params) & Table 1 (`U0`) — **on frontier** |
| TensorNet (lit.) | 4.0M | 3.90 | Published QM9 `U0` | TensorNet NeurIPS 2023 Table 1 (same table) — **on frontier** |
| GotenNet-Ŝ (lit., hat) | 6.1M | 3.89 | Published QM9 `U0` | GotenNet Table 8 (`Ŝ` params) & Table 7 (`Ŝ` `U0`) — **on frontier** |
| GotenNet-B̂ (lit., hat) | 9.2M | 3.76 | Published QM9 `U0` | GotenNet Table 8 (`B̂` params) & Table 7 (`B̂` `U0`) — **on frontier** |
| GotenNet-L̂ (lit., hat) | 18.3M | 3.67 | Published QM9 `U0` | GotenNet Table 8 (`L̂` params) & Table 7 (`L̂` `U0`) — **on frontier** |
| EquiformerV2 (lit.) | 11.2M | 6.17 | Published QM9 `U0` | GotenNet Table 8 & Table 1 (off frontier, dominated) |
| Allegro (lit.) | 17.9M | 4.70 | Published QM9 `U0` | TensorNet Table 1 (off frontier, dominated) |
| Geoformer (lit.) | 50.6M | 4.43 | Published QM9 `U0` | GotenNet Table 8 & Table 1 (off frontier, dominated) |

**Panel A — horizontal reference lines (not parametric points)**: Wigner Kernels full KRR ~4.2 meV (JCP 2024 Table II, 110k train, retains training set); non-hat GotenNet-L **3.37 meV** (GotenNet Table 7 `U0`; Table 8 does not list non-hat parameter counts — its `18.3M` is `L̂`); Track 1 kernel **10.07 meV** on locked `test_idx` (63,555 expansion coefficients + 57k prototypes).

**Panel B — plotted points**: Squares are locked `test_idx` MAE vs. full-train CPU refit wall time (32 threads, 97,703 labels, seed 0): Track 2 **10.8 min / 10.44 meV**, Track 1 **23.9 min / 10.07 meV**, Track 3 **12.9 min / 19.43 meV**. Triangles are GotenNet Table 8 `GPU days (min/avg/max)` for shared-coefficient **hat** variants paired with the `U0` MAE of the same hat row in Table 7: **GotenNet-B̂** `0.75 / 1.15 / 1.92 d` with `3.76 meV`; **GotenNet-L̂** `1.37 / 1.87 / 2.33 d` with `3.67 meV`.

*Pairing note*: GotenNet Table 8's parameter and timing rows correspond to shared-coefficient (`hat`) variants — confirmed both by their `Ŝ/B̂/L̂` row labels and by exact `std. MAE` agreement with Table 7's hat rows (`0.67 / 0.61 / 0.56`). An earlier revision of Panel A paired Table 8's hat parameter counts with non-hat MAEs (`3.71 / 3.43 / 3.37`); that mismatch is corrected here so every point pairs identical model variants.

</details>

## 3. Snapshot Models & Literature Context

1. **Track 1 — Sparse additive atomic RBF kernel + multi-view global kernels** (`track1_formal_014`): `3.2 Å` 2-body + 3-body atomic descriptors, PCA (`64 + 1024` PCs), Gaussian atomic kernel over 57k inducing environments (LU solve), plus non-local global RBF kernel blocks on pair-distance, angle, and torsion fingerprints solved jointly via exact Schur complement. Adding global views drove CV MAE from `10.120` (`010`) to `9.375` meV (`014`).
2. **Track 2 — Cross-paired linear multi-torsion basis ensemble (featured compact model)** (`track2_formal_022`): pure linear combination of spherical-harmonic power-spectrum (ACE-style) bases and many-body torsion bases (bond-order, improper, ring-resolved torsions) with **BFS ring-topology typing** invented by the agent; trained via Cholesky Ridge + Huber-IRLS with residual bounding. **10 linear members, 170,000 weights total (1.36 MB FP64)**, ~110 KB Python source, no prototype library needed at inference.
3. **Track 3 — Broad dual-kernel local features with Huber-IRLS** (`track3_formal_015`): Gaussian + Matérn atomic kernels with FPS landmarks; notable self-debugging episode where the agent found a Matérn argument truncation bug (`006–010` effectively truncated Matérn to constant 1) and fixed it in `formal_011` (CV `18.45 → 16.32` meV). Details preserved verbatim in `lineage/journals/track3_JOURNAL.md`.

**Literature reference ladder (cross-split, not paired claims)**: classic SchNet ~11–14 meV; FCHL19 KRR ~10.84 meV (75k train); Zeni et al. compact linear basis ~33.8 meV (107.8k train); non-neural Wigner Kernels ~4.2 meV (110k train, full KRR); pure-geometry neural SOTA GotenNet-L ~3.37 meV (110k train). Our pre-declared target was **classic public SchNet**, not modern SOTA.

## 4. Phase-1 Search Cost & Isolation Guardrails

All formal HL subagents used **Kimi K3.2 Flash** (`k3.2-flash`, `kimi-coding` provider). Token counts below are truncated at exact formal submission completion timestamps (tokens spent afterward on later candidates excluded):

| Metric | Track 1 (through `014`) | Track 2 (through `022`) | Track 3 (through `016`) |
|---|---:|---:|---:|
| Formal submissions (`ok` / timeout) | 14 (13 / 1) | 22 (21 / 1) | 16 (15 / 1) |
| Relay subagent sessions (incl. truncated) | 3 | 5 | 4 |
| LLM steps (`assistant/message`) | 368 | 525 | 437 |
| Non-cached input + output tokens | **1,766,275** | **2,349,259** | **2,459,511** |
| Cache-read input tokens | 79,490,314 | 97,053,694 | 82,591,446 |
| Nominal total tokens (incl. cache) | 81,256,589 | 99,402,953 | 85,050,957 |
| Best formal CV MAE in window (meV) | 9.375 | 9.813 | 14.673 |

Across the three tracks: **6.58M non-cached input + output tokens** (**265.71M** nominal including cache). Most of the ~23–25 h wall span was spent waiting on outer Python 5-fold CV runs (12.2–12.8 h cumulative training subprocess wall per track, using zero LLM tokens). Shared Lead orchestration (~60.4–62.6M nominal tokens, counted once) and pilot sessions (17.18M nominal) are listed separately in [`docs/TECHNICAL_REPORT.md`](docs/TECHNICAL_REPORT.md) §5.4 and [`docs/formal_agent_cost_stats.json`](docs/formal_agent_cost_stats.json).

*Isolation scope note*: Filesystem/directory isolation and sandbox guardrails held throughout, but the outer orchestrator later included cross-track method hints in post-snapshot batch prompts (after all snapshot models above were frozen) — fully disclosed with verbatim evidence in [Section 5](#cross-track-prompt-migration-in-post-snapshot-search-audit-disclosure) and [`docs/formal_cross_track_hint_audit.md`](docs/formal_cross_track_hint_audit.md).

![Phase-1 formal HL search trajectories vs. elapsed wall time](docs/search_trajectory.png)

*Wall-clock view of the Phase-1 snapshot window* (through freeze cutoff `2026-12-29T14:11:16Z` UTC, matching the token table above): X-axis is elapsed hours since first formal CV completion (`2026-12-28T13:06:03Z` UTC). Track 1 (`#014`) and Track 2 (`#022`) both reached their frozen snapshot bests at **~24.5 h elapsed**. This window predates all cross-track prompts; for ongoing post-snapshot CV on the submission-round axis, see [Section 5](#5-ongoing-hl-progress-train-internal-cv-only). Reproduce with `python scripts/make_search_trajectory_plot.py`.

- **Zero neural networks, zero distillation**: enforced by static AST audit ([`scripts/verify_nonnn_audit.py`](scripts/verify_nonnn_audit.py)) and a PyTorch-free `nonnn` venv with runtime audit hooks blocking network, subprocesses, and protected paths.
- **Labels held by outer evaluator**: `predict.py` receives geometry-only inputs (`z_flat`, `pos_flat`, `offsets`) and agents only see aggregate 5-fold CV feedback (no validation labels).
- **Encrypted partitions & off-machine key**: `val_idx` and `test_idx` (with precomputed SchNet predictions) were sealed in `eval_bundle.enc` (AES-256-GCM, sha256 `34c17b44c9d038c36d5a67dea09e801f5d2c16da569284a4cc89bd470647297f`) using SchNet's official `split.npz` indices filtered to 130,831 characterized QM9 molecules (`train` 97,703, `val` 9,748, `test` 23,380). Keys were removed from host before formal HL.
- **Pre-committed hashes & unmerged lineages**: archived code and refitted model SHA-256s were frozen in `snapshot_manifest.json` (tag `snapshot-v1-pre-unblinding`, commit `fd4324b`, timestamped 2026-12-29 23:14:55 Beijing time, ~1 h 47 min before test evaluation completed at `2026-12-29T17:01:58Z` UTC). Each winner is an unmerged single-lineage code snapshot (no cross-branch manual merging). All `train_failed` runs, Track 3's worse test result (19.426 meV), and RMSE/max-error tail trade-offs are reported openly.

## 5. Ongoing HL Progress (Train-Internal CV Only)

*Sections 1–4 describe the frozen pre-unblinding snapshot. This section covers formal HL search that continued **after** that snapshot was frozen — none of the models below has been evaluated on `test_idx`.*

<!-- CV_PROGRESS_START -->
*CV snapshot cutoff: `2026-12-30T08:49:50Z` (UTC), read from formal `mode == "formal"` records in `ongoing_formal_submissions_cutoff.jsonl` (includes `train_failed` timeout submissions in formal count).* 

| Track | Frozen snapshot CV best (snapshot formal #) | Latest CV best at cutoff | Delta vs snapshot CV | Formal runs at cutoff (ok / failed) |
|---|---|---:|---:|---:|
| Track 1 | 9.3746 meV (`track1_formal_014`, #14) | **8.9368 meV** (`track1_formal_024`) | **-0.4378 meV** | 24 (23 / 1) |
| Track 2 | 9.8134 meV (`track2_formal_022`, #22) | **9.0312 meV** (`track2_formal_034`) | **-0.7822 meV** | 34 (33 / 1) |
| Track 3 | 14.6727 meV (`track3_formal_015`, #16) | **12.8931 meV** (`track3_formal_028`) | **-1.7795 meV** | 28 (26 / 2) |

> **CV-only — not locked-test results.** These numbers come from continuing **training-pool 5-fold CV** while formal HL search keeps running (fixed fold assignment `cv_fold`, seed `20261228`; each fold model fits 78,162 training labels). They have **not** been evaluated on `test_idx`, and they do not change the pre-unblinding locked-test results above. New confirmatory test claims for post-snapshot models require a fresh, non-reused test partition. Updated via `python tools/update_cv_progress.py --lineage <submissions.jsonl>`.
<!-- CV_PROGRESS_END -->

### Cross-track prompt migration in post-snapshot search (audit disclosure)

Subagent workspaces, CPU allocations, and directory access remained strictly isolated throughout HL search, and **all three models in the locked-test table above were completed before any cross-track method hint was given** (snapshot completions `09:56:34Z`–`13:37:15Z` UTC on 2026-12-29; first cross-track prompt `15:19:57Z`). However, a post-hoc verbatim audit of subagent session prompts found that later batch prompts written by the **outer orchestrator (Lead)** carried specific feature ideas from one track into another. Full verbatim prompt quotes, timestamps, and session-log evidence are published in [`docs/formal_cross_track_hint_audit.md`](docs/formal_cross_track_hint_audit.md), and the deviation is recorded in [`docs/deviations_from_official.md`](docs/deviations_from_official.md).

So for the post-snapshot trajectories above, the accurate description is **orchestrated multi-track evolutionary search with three documented cross-track idea migrations** — not three mutually blind independent runs end-to-end. Track 3 had **no cross-track feature hints adopted** in its audited prompts.

| Transfer | Delivered after formal round (prompt created UTC) | Cross-track idea summary | Observed train-internal CV behavior after transfer (exploratory) |
|---|---|---|---|
| **A**: Track 2 → Track 1 | After #15 (`2026-12-29T15:19:57Z`) | Graph-distance / hop-stratified topology features | Initial linear `Gtopo` runs #16–17 (`9.53`, `9.55 meV`) worse than best 9.375; after agent refactored as an RBF kernel view, #18–19 reached **9.175 meV** (best window `9.375 → 9.175`) |
| **B**: Track 2 → Track 1 | After #20 (`2026-12-30T00:45:45Z`) | Train-residual prediction clipping `[min−0.5, max+0.5]` eV (`margin=0.5`) | #21–24 set **4 consecutive new running-best records** (`9.140 → 8.937 meV`); #21 CV RMSE dropped **26.83 → 20.80 meV** (tail errors reduced by clipping) |
| **C**: Track 1 → Track 2 | After #30 (`2026-12-30T02:07:24Z`) | Hop-stratified `topo_pair` pair basis plus global molecular-shape moments (also mentioned in same hint) | Prior #27–30 nearly flat (`9.490 → 9.462 meV`, window slope −0.030/round); #31–34 broke the plateau with **4 straight new bests** down to **9.031 meV** (slope −0.094/round) |

![Train-internal CV trajectories with cross-track prompt markers](docs/figures/cv_trajectory_cross_track_markers.png)

- **How to read the effect of cross-track hints**: The strongest alignment is on **Track 2**, where `topo_pair` / global-shape ideas coincided with an immediate break of a near-stalled plateau, and on **Track 1**'s residual-clipping transfer, which sharply reduced tail RMSE while improving MAE.
- **What is not caused by cross-talk alone**: Track 3 also kept improving on its own capacity-expansion path without adopting cross-track features, reaching **12.893 meV** at round #28. Ongoing compute and agent self-refinement produce real gains on their own, so window comparisons are descriptive rather than single-variable causal A/B tests. Also note Track 1 `#20` (`status=ok`) had a diverged CV MAE of **934.4 meV** (marked with a red top-edge triangle, omitted from local slope fits).
- **Protocol status**: Stopping rules and budgets were **not** changed after this audit (each track still stops at pre-declared early stopping or 40 formal submissions, selected purely by train-internal CV). Candidate models still fit only on training labels, remain non-neural, and never accessed `test_idx` or `val_idx`.

<details>
<summary>Pre/post local zoom around the three transfers &amp; reproducibility (click to expand)</summary>

![Pre/post local zoom around cross-track prompt transfers](docs/figures/cv_pre_post_intervention_zoom.png)

The CV table above and both figures are generated deterministically from the bundled cutoff snapshot of formal lineage records `lineage/ongoing_formal_submissions_cutoff.jsonl` (86 formal records up to `2026-12-30T08:49:50Z` UTC; metadata and SHA-256 in `lineage/ONGOING_CV_CUTOFF.json`). Keeping this separate file leaves the frozen Phase-1 `lineage/submissions.jsonl` and `tools/verify_lineage.py` snapshot hashes untouched.

Reproduce plots and table from this repository checkout (requires `numpy`, `scipy`, `matplotlib` for plots):

```bash
python scripts/make_cv_progress_plots.py
python tools/update_cv_progress.py --lineage lineage/ongoing_formal_submissions_cutoff.jsonl --cutoff 2026-12-30T08:49:50Z
```

</details>

## 6. Quick Start & Reproduction

### 6.1 Audit frozen code hashes offline (seconds, NumPy only)

```bash
python3 tools/verify_lineage.py
```
Recomputes archived code bundle SHA-256s for all 53 formal snapshots in `lineage/submissions.jsonl` and verifies frozen winner code matches lineage.

### 6.2 Set up the non-neural environment (Python 3.11/3.12, no PyTorch)

```bash
python3 -m venv .venv-nonnn
source .venv-nonnn/bin/activate
pip install -r requirements.txt
# Or exact full search environment lock (incl. scikit-learn, ase, matplotlib):
# pip install -r requirements-nonnn-lock.txt

# Mandatory 5-second OpenBLAS check before inference:
python -c "from threadpoolctl import threadpool_info; print(threadpool_info())"
```
The check must report `'internal_api': 'openblas'` (or `'mkl'`) from `numpy.libs`, not system `/usr/lib/libblas.so.3`.

<details><summary>Why OpenBLAS matters (reference-BLAS pitfall, pinned versions, NUMA tip)</summary>

- **Pinned & verified versions**: tested on CPython 3.12.16 with `numpy==2.5.5`, `scipy==1.18.1`, `numba==0.68.1`, `threadpoolctl==3.8.0`, `cryptography==51.0.1` (`requirements.txt`). Python 3.11 is also fine; fallback if wheels missing: `pip install "numpy>=2.0,<3" scipy numba threadpoolctl cryptography`.
- **Avoid OS-packaged `python-numpy` linked to netlib reference BLAS**: distro NumPy linked to `/usr/lib/libblas.so.3` uses a single-threaded, non-SIMD scalar `dgemm` (~1 GFLOP/s vs hundreds on OpenBLAS — **100–300× slower**). On Track 1's kernel projection (`Xe @ CT[e]`), reference BLAS can run **for hours on 1 CPU core at 100%** (~1% total CPU on a 72-thread machine, 0 swap — looking like a deadlock). PyPI wheels bundle OpenBLAS (`numpy.libs/libscipy_openblas...so`) and bypass system `libblas`. Verify via `python -c "import numpy; np.show_config(); from threadpoolctl import threadpool_info; print(threadpool_info())"`.
- **Dual-socket NUMA tip** (e.g., dual Xeon E5-2696 v4 where `NUMA node0 CPU(s): 0-21,44-65`): pin to physical cores of one socket with `taskset -c 0-15 ... --threads 16` to avoid SMT siblings (44–65) and cross-socket QPI traffic.

</details>

### 6.3 Download pre-fitted weights (or refit them)

**Option A — Download from [Release v1.0.3](https://github.com/JGong-CatenaryGong/beating-schnet-without-neural-nets/releases/tag/v1.0.3)** into `models/<name>/artifact/model.npz`:
- Uncompressed originals (`track2_winner_model.npz`, `track1_winner_model.npz`, `track3_winner_model.npz`, `baseline_b0_model.npz`) match `snapshot_manifest.json` file SHA-256s directly. Release also hosts `eval_bundle.enc`, `train_molecules.npz`, and `RELEASE_ASSETS_SHA256SUMS.txt`.
- **1.69 MB lightweight Track 2 alternative**: [`track2_winner_model_compact.npz`](https://github.com/JGong-CatenaryGong/beating-schnet-without-neural-nets/releases/download/v1.0.3/track2_winner_model_compact.npz) (SHA-256 `7fcd38f9a7c7074c6c911117fb8f725fede5b6568e40a27d7b3a7b2f94a258bd`) — lossless `np.savez_compressed` of unchanged FP64 arrays, drop-in for `predict.py` with `diff = 0.0` (use uncompressed original for strict file-byte manifest checks).

**Option B — Rebuild on all 97,703 training labels (`--seed 0`, CPU)**:
```bash
# train_molecules.npz (97,703 labels, sha256 613ace93...) can be downloaded from Release assets:
python refit_all.py --train-data /path/to/train_molecules.npz --threads 32
```

<details><summary>Generate train_molecules.npz and eval_bundle.enc from public QM9 yourself</summary>

1. `python tools/download_schnet_target.py` downloads `trained_schnet_models.zip` (contains official `split.npz` and `best_model`).
2. Build QM9 ASE database with `scripts/00_prepare_qm9.py` in the `schnetpack` environment (`environments/schnetpack/requirements-lock.txt`); uses public DeepChem QM9 `gdb9.sdf` + PyG cross-check (mirror URLs and rationale in script header and `docs/deviations_from_official.md`).
3. Run `scripts/01_export_fixed_splits.py` (`schnetpack` env) to generate `search/shared_data/train_molecules.npz` and an encrypted bundle.

</details>

### 6.4 Run inference and verify the locked test

Run any frozen model on geometry-only `z_flat`, `pos_flat`, `offsets` input:
```bash
python models/track2_winner/predict.py \
  --artifact models/track2_winner/artifact \
  --input my_geometry_only.npz \
  --output preds.npy
```

**How to verify our reported test numbers** — two paths depending on whether `EVAL_KEY` is published yet:

> **Key custody policy (one place to read this)**: `EVAL_KEY` is deliberately withheld from public assets **while HL search on the host machine continues** — publishing it would expose per-molecule test labels and residuals to ongoing search. Only the custodian holds it off-machine, and it was deleted from host before formal HL began.

**Path 1 — Key-free verification from public QM9 data (available now)**:
Uses public SchNet `split.npz` + public QM9 data to rebuild the exact test labels in memory (`numpy` only; never writes labels to disk). Includes a built-in self-proof: requires all 8 reconstructed train arrays to be `np.array_equal` to frozen `train_molecules.npz` (`613ace93...`) before touching test labels.

```bash
# (a) Safe audit mode on any machine: verifies train bit-exactness, never materializes test labels/coords
python tools/reproduce_test_from_public_qm9.py --train-only-self-check

# (b) Full metric verification on a machine holding prediction .npy files (e.g. results_test/predictions from evaluate_snapshot.py)
#     Recomputes MAE/RMSE and 10,000-repeat paired CIs and compares to docs/snapshot_test_results.json (tolerance 1e-12 eV)
python tools/reproduce_test_from_public_qm9.py \
  --pred-dir /path/to/results_test/predictions \
  --cache-dir /tmp/hl_public_cache --keep-cache
```
Omit `--pred-dir` to run each model's `predict.py` on rebuilt geometry-only inputs (requires weights in `models/<name>/artifact/model.npz`). Pass `--target-pred /path/to/public_schnet_test_pred_ev.npy` if predictions and target predictions live separately.

<details><summary>Why public-data reconstruction is bit-identical to sealed labels</summary>

The original `eval_bundle.enc` was built deterministically by `scripts/01_export_fixed_splits.py` from public QM9 (`gdb9.sdf` 4-decimal coordinates, `gdb9.sdf.csv` `u0` in Hartree × `27.211386024367243`) and official SchNet `split.npz` filtered by the public `uncharacterized_1based.txt` complement — with no secret randomness in split membership or labels. The AES-GCM authenticated `meta_json` inside `eval_bundle.enc` binds `train_pack_sha256`, and `eval_bundle.enc` SHA-256 is pinned in pre-unblinding commits. Reproducing all 8 train arrays bit-for-bit (`np.array_equal`) with the same code path proves reconstructed test labels equal the encrypted ones. The shipped script's `--train-only-self-check` passed all 8 `np.array_equal` checks on the exact parser code.

</details>

**Path 2 — Direct custodian `evaluate_snapshot.py` (once `EVAL_KEY` is available)**:
Once formal HL on the host has fully stopped, the custodian may publish `EVAL_KEY.hex` (65 bytes) **directly to a GitHub Release from an off-host machine** (never copy it back to the host while HL agents run). With uncompressed weights in place and `eval_bundle.enc` (sha256 `34c17b44...`) alongside:
```bash
python evaluate_snapshot.py --key-file /path/to/EVAL_KEY.hex --output-dir results_test --threads 32
python fill_report.py --results results_test/snapshot_test_results.json --out docs/TECHNICAL_REPORT.md
```
To fold aggregate metrics back into this README's hero/results blocks: `python tools/update_readme_with_results.py results_test/snapshot_test_results.json` (leaves CV progress, Pareto, and documentation sections untouched).

## 7. Repository Map

- `models/` — frozen `train.py`/`predict.py` code and `MODEL_INFO.json` hashes (Track 1/2/3 winners, B0 portable, B1 FCHL source with host wrapper notes).
- `prompts/` — verbatim `TASK_SPEC.md`, `DATA_API.md`, and `example_baseline/` given to HL subagents (Chinese, as used).
- `lineage/` — frozen Phase-1 `submissions.jsonl`, archived `snapshots/<id>/` code, `runs/<id>/run_record.json` and agent `journals/`, plus a separate ongoing-search cutoff export `ongoing_formal_submissions_cutoff.jsonl` (used in Section 5; Phase-1 files stay untouched).
- `scripts/`, `src/`, `configs/`, `data_manifest/` — outer-CV harness (`run_hl_submission.py`), sandbox guard, static audit, QM9/split export scripts, frozen `split_manifest.json` and protocol configs.
- `evaluate_snapshot.py`, `refit_all.py`, `fill_report.py`, `tools/` — portable test, refit, report, lineage verification, and key-free reproduction tools.
- `docs/` — full [`TECHNICAL_REPORT.md`](docs/TECHNICAL_REPORT.md), figures, raw `snapshot_test_results.json`, search trajectory data, and token cost stats.

## Citation

Please cite using GitHub's **Cite this repository** button (`CITATION.cff`, DOI `10.5281/zenodo.25765014`) or:
```bibtex
@misc{hl_qm9_2026,
  title = {Beating Classic SchNet Without Neural Networks: Autonomous Program Search (Heuristic Learning) on QM9 U0},
  author = {Junyi Gong},
  year = {2026},
  doi = {10.5281/zenodo.25765014},
  howpublished = {\url{https://github.com/JGong-CatenaryGong/beating-schnet-without-neural-nets}},
}
```

## Acknowledgements

This project was inspired by **Jiayi Weng's** *Beating Neural Nets with Code* ([blog post](https://trinkle23897.github.io/beating-neural-nets/), [GitHub repository](https://github.com/Trinkle23897/beating-neural-nets)), which showed that coding agents—by reasoning about data and refining code—can discover non-neural programs that compete with trained neural networks. We also acknowledge Wu, Wang, Wei, and Mireshghallah's parallel demonstration, [*Coding Agents Are Capable Generative Models*](https://github.com/a-little-hoof/beating-neural-nets-in-generation) ([blog](https://nicholas0228.github.io/blog/coding-agents/)), whose open reporting of non-SOTA baselines, anti-shortcut checks, and ablation structure helped inform how we presented our own evaluation and analysis.

Our artifacts and protocol were authored independently: `prompts/TASK_SPEC.md` and `prompts/DATA_API.md` were written specifically for QM9 `U0` under our Route B protocol; no prompt templates, skills, or model code from those projects are included or adapted, and all HL subagents worked in network-disabled sandboxes. QM9 is due to Ramakrishnan et al. (2014); public SchNet weights and `split.npz` are from Schütt et al. / SchNetPack (`https://www.quantum-machine.org/datasets/trained_schnet_models.zip`).

## License

**MIT + No Capture License (`MITNC-1.1`, SPDX `LicenseRef-MITNC-1.1`):** All original code, model `train.py`/`predict.py` source snapshots, prompts/journal logs, reports, and documentation authored for this project are released under the [MITNC-1.1](https://github.com/the-shop/mitnc/blob/v1.1/LICENSE) license (full verbatim text in `LICENSE`). `NC` stands for **No Capture**, **not** NonCommercial: MIT-style use, modification, redistribution, and commercial use remain free for everyone except an `Excluded Party` as strictly defined in `LICENSE` Section 2(a) (entities whose Controlled Group trains on public third-party works and meets the defined asymmetric research-restriction or asymmetric VIP-gating conduct triggers). All text-and-data-mining rights are reserved (EU Directive 2019/790 Art. 4(3) and equivalents). Independent non-Excluded users may freely use AI coding/assistant services on their own behalf under `LICENSE` Section 2(d). This is a **source-available license (not OSI-approved open source)**; GitHub displays it as `Other`. Third-party software, libraries, datasets, and pre-trained weights referenced or downloaded (QM9 dataset, public SchNet checkpoint, SchNetPack, NumPy/SciPy/Numba, `qml`, etc.) remain governed by their own upstream licenses; `MITNC-1.1` applies only to original works owned by the copyright holder.
