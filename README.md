# Beating Classic SchNet Without Neural Networks
### Autonomous Heuristic Learning (Coding-Agent Program Search) for QM9 `U0` Molecular Energy Prediction

[![License: MITNC-1.1](https://img.shields.io/badge/License-MITNC--1.1-red.svg)](https://github.com/the-shop/mitnc/blob/v1.1/LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25765014.svg)](https://doi.org/10.5281/zenodo.25765014)

**Links**: [Final weights, `EVAL_KEY` & test metrics (Release v1.1.0)](https://github.com/JGong-CatenaryGong/beating-schnet-without-neural-nets/releases/tag/v1.1.0) · [Phase-1 snapshot weights (Release v1.0.3)](https://github.com/JGong-CatenaryGong/beating-schnet-without-neural-nets/releases/tag/v1.0.3) · [Final evaluation report](docs/FINAL_EVALUATION_REPORT.md) · [Full technical report (Phase-1)](docs/TECHNICAL_REPORT.md) · [Pre-unblinding Phase-1 tag `snapshot-v1-pre-unblinding`](https://github.com/JGong-CatenaryGong/beating-schnet-without-neural-nets/tree/snapshot-v1-pre-unblinding)

Coding agents (**Heuristic Learning**, model `k3.2-flash`) autonomously wrote **non-neural** programs that beat classic public SchNet on QM9 `U0`. **Formal HL search has now finished** — all three tracks stopped naturally at the **40-submission cap**, and the pre-specified overall primary was selected **solely by internal 5-fold CV** before test unblinding.

- **Final pre-specified primary — Track 2 (`track2_formal_040`, linear-in-features ensemble)**: locked-test MAE **9.216 meV** vs SchNet **11.540 meV** (paired diff **−2.324 meV**, 95% CI **[−2.821, −1.741] meV**), using just **186,578 linear weights (~1.49 MB FP64)** and refitting on CPU in **~7.2 minutes**.
- **Two of three final track winners beat SchNet**: Track 1 kernel winner scores **9.231 meV** (seed 0; seeds 0/1/2 span **9.220–9.348 meV**); Track 3 reaches **12.331 meV** and **does not** beat SchNet (reported openly).
- **Important tail caveat**: the primary wins MAE and typical/quantile errors (median AE **5.13 vs 7.49 meV**), but **loses on test RMSE (61.2 vs 30.1 meV)** due to ~10 extreme extrapolation outliers (Section 1 below).

> **Test-unblinding & provenance summary**: `test_idx` (23,380 molecules) has been decrypted **twice**: (1) **First unblinding** — immutable GitHub tag [`snapshot-v1-pre-unblinding`](https://github.com/JGong-CatenaryGong/beating-schnet-without-neural-nets/tree/snapshot-v1-pre-unblinding) frozen ~1 h 47 min *before* evaluation; snapshot models `014`/`022`/`015` also beat SchNet (`10.074` and `10.443` meV) and predate all cross-track hints. (2) **Second unblinding** — Stage-5 final models, selected by CV and committed under a local (workspace) tag `stage5-frozen-pre-unseal` (`13:32:18+08:00` Beijing) **1 h 39 min before** results commit `c2365f1`; evaluated on host with custodian `EVAL_KEY` *after all HL search had stopped*, so **no second-unblinding test signal could feed back into search, training, or selection** (search and CV-only selection had permanently stopped before decryption). The partition itself had already been evaluated in Phase 1, and Phase-1 aggregate results were public during later rounds — but subagent formal feedback remained CV-only and final selection rules were frozen pre-unseal.. Final `track1`/`track2` trajectories also include **disclosed cross-track prompt hints** ([Section 4](#cross-track-prompt-migration-disclosed--audit-verified)); Track 3 does not.

## 1. Final 40-Round Results (Pre-Specified Primary: Track 2, 9.216 meV)

> **Evidence tier**: [Section 3](#3-phase-1-frozen-snapshot-first-unblinding-on-test_idx--historical-anchor) provides the project's cleanest **confirmatory first-unblinding evidence** (public GitHub pre-unblinding tag `snapshot-v1-pre-unblinding`). The results below are **supporting evidence on a reused test partition**: a **final read-only locked-test evaluation on the reused `test_idx` partition** of CV-selected frozen models — not a fresh independent confirmation draw.

Selected strictly by frozen rule (`primary_submission_id = track2_formal_040_seed0`, lowest formal CV MAE among track winners). Frozen manifest `FINAL_FROZEN_MANIFEST.json` (SHA-256 `52e07db5…`) was committed before unsealing; independent script `scripts/07_verify_results.py` recomputed all published MAE/RMSE and 10,000-repeat paired bootstrap CIs from saved predictions with **0.0 discrepancy**, and [`evaluate_final.py`](evaluate_final.py) lets anyone reproduce them with public Release assets.

| Model | Role | Formal CV MAE (meV) | Test MAE (meV) | Test RMSE (meV) | Val MAE (meV) | MAE diff vs SchNet (meV), 95% paired CI | Beats SchNet MAE? |
|---|---|---:|---:|---:|---:|---|---|
| Public classic SchNet | Sealed target checkpoint | — | **11.540** | **30.068** | 11.182 | 0 (reference) | — |
| **Track 2 `track2_formal_040` (seed 0)** | **Pre-specified primary** | **8.500** | **9.216** | 61.177 | 8.513 | **−2.324 [−2.821, −1.741]** | **Yes (PASS)** |
| Track 1 `track1_formal_040` (seed 0) | Runner-up track winner (kernel) | 8.859 | 9.231 | 57.289 | 8.343 | −2.309 [−2.761, −1.778] | Yes |
| Track 3 `track3_formal_040` (seed 0) | Third track winner (kernel) | 12.010 | 12.331 | 62.001 | 11.480 | +0.791 [+0.272, +1.399] | No (loses) |
| Baseline B0 (BoB + Nyström KRR) | Fixed non-neural baseline | 89.84 | 89.055 | 132.937 | 88.574 | +77.515 [+76.371, +78.677] | No |
| Baseline B1 (global FCHL Nystrom, M=2k) | Fixed non-neural baseline | — | 56.527 | 100.332 | 55.833 | +44.987 [+44.129, +45.929] | No |

- **Deterministic primary — one model, not three seed trials**: Track 2 never reads `--seed` and uses closed-form convex solves; seeds `0/1/2` refits produced **byte-identical** `model.npz` (SHA-256 `9a56e025…`) and bit-identical predictions, so it is reported once. Track 1 (stochastic landmark sampling) scores **9.231 / 9.220 / 9.348 meV** on seeds 0/1/2 (all significantly better than SchNet; `track1_seed1` vs primary diff `+0.0035 meV`, 95% CI `[−0.29, +0.28]` — statistically tied on test, but Track 2 wins the pre-specified CV selection `8.500 < 8.859`). Track 3 on seeds 1/2 scores `12.495 / 12.382 meV` (also losing to SchNet). Raw unmodified evaluator output with all 11 entries is in [`docs/final_metrics.json`](docs/final_metrics.json).
- **What "linear-in-features ensemble with bounded robust aggregation" means**: each member is a closed-form Ridge / Huber-IRLS linear expansion over analytic basis functions, followed by per-member prediction clipping and a bounded ensemble blend (trimmed-mean + mean mixture), plus an additive atom-reference term — linear in features, with bounded robust aggregation rather than a purely linear map.
- **Primary tracks CV to test**: primary's CV best improved `9.813 → 8.500 meV` from snapshot to final round, and its test MAE improved `10.443 → 9.216 meV`; Track 3 improved substantially (`19.426 → 12.331 meV` on test) but still trails SchNet.
- **Baseline caveat**: B1 is a weak Nyström approximation using global Gaussian kernels on summed FCHL vectors, **not** canonical atomic-decomposition full FCHL KRR — do not read B1's 56.5 meV as full FCHL performance ([`docs/b1_kernel_formula_note.md`](docs/b1_kernel_formula_note.md)).

*Stage-5 pre-unseal freeze verification boundary*: `FINAL_FROZEN_MANIFEST.json` (SHA-256 `52e07db5…`) was frozen pre-decryption in local workspace git (`9cbc7ea`, local tag `stage5-frozen-pre-unseal`, embedded timestamp `2026-12-31T13:32:18+08:00`, 1 h 39 min 12 s before results commit `c2365f1`). Those local commits/tags are not GitHub server-timestamped objects, so a manifest hash command proves content identity, not a third-party pre-unblinding timestamp. We include the verbatim annotated tag object and metadata for offline hash-linkage checks ([`docs/stage5_freeze_tag_object.txt`](docs/stage5_freeze_tag_object.txt), [`docs/stage5_freeze_provenance.json`](docs/stage5_freeze_provenance.json)); only Phase-1's `snapshot-v1-pre-unblinding` tag carries public GitHub pre-unblinding timestamp evidence.

### Model size, parameter count, refit cost, and inference speed (final winners, seed 0)

| Model | Learned weights / state | Model file size (precision) | Fresh full-train CPU refit (97,703 labels) | Test predict wall (23,380 mols) |
|---|---|---|---|---|
| Public SchNet target | **455,909 NN weights** | 1.89 MB checkpoint (FP32) | public pre-trained checkpoint | precomputed |
| **Track 2 final (primary)** | **186,578 linear weights** (+10 biases) | Raw `model.npz` **13.86 MB**; lossless FP64 compact **1.80 MB**; FP32-weight compact **1.03 MB** | **433 s (~7.2 min)** | **10.6 s** (val 5.1 s) |
| Track 1 final | kernel coeffs + ~57k atomic prototypes | **558.92 MB** (`model.npz`, FP64) | **558 s (~9.3 min)** | **17.2 s** (val 7.9 s) |
| Track 3 final | kernel coeffs + ~41k FPS landmarks | **1.28 GB** (`model.npz`, FP64) | **1,022 s (~17.0 min)** | **54.3 s** (val 23.5 s) |

*Track 2 size & hash details*: exact `wa`+`wt` weights = 186,578 FP64 floats (**1.49 MB**); raw 13.86 MB container includes dense `int64` lookup maps. Original uncompressed SHA-256 `9a56e025…`, lossless 1.80 MB compact SHA-256 `4bd83543…` ([download](https://github.com/JGong-CatenaryGong/beating-schnet-without-neural-nets/releases/download/v1.1.0/track2_final_model_compact.npz), `predict.py` `diff = 0.0`). Smaller 1.03 MB / 0.80 MB compact files and quantization trade-offs are compared in [Compact storage & weight quantization](#compact-storage--weight-quantization-track-2-on-disk-size-vs-mae) below. Prediction walls measured on idle evaluation host (32 CPU threads).

<details>
<summary>RMSE tail-risk, error quantiles, and chemical subset results (click to expand)</summary>

**Primary vs. SchNet test error distribution**: MAE and quantile accuracy favor Track 2, while extreme outliers dominate squared error.

| Metric | Primary (`track2_s0`) | Public SchNet | Reading |
|---|---:|---:|---|
| Median AE (p50) | **5.13 meV** | 7.49 meV | Primary better on typical molecules |
| p90 / p95 / p99 AE | **16.74 / 22.96 / 46.10 meV** | 23.77 / 32.41 / 59.84 meV | Primary better through p99 |
| p99.9 AE | 315.7 meV | 170.1 meV | Extreme tail favors SchNet |
| Max single-molecule error | **4,952 meV** | 1,846 meV | A few molecules explode to 3–5 eV |
| Molecules where HL has smaller error | **61.1%** (14,277 / 23,380) | 38.9% | Typical win is broad |
| Share of squared error from top 10 errors | **90.9%** (top 1 = 28.0%) | — | Explains RMSE 61.2 vs 30.1 meV |

**Post-hoc root-cause audit (exploratory, never used for selection)**: top-5 errors (3.1–5.0 eV) are specific N/O-rich 9-heavy-atom topologies whose linear descriptors extrapolate strongly (primary predicts +5.6 to +6.7 eV above the mean energy of same-formula training isomers vs actual +1.5 to +2.6 eV; SchNet also over-predicts by +0.88 to +1.85 eV there). Also **21 test molecules (0.09%) have formulas absent from training** (including one water molecule `H2O`); on those 21 primary MAE is 143.3 meV vs Track 1's 58.2 meV and SchNet's 68.5 meV. On the 95.67% of test molecules with >50 same-formula training examples, primary MAE is **8.706 meV vs SchNet 11.564 meV**.

**Chemical subset MAE on test (meV, post-hoc geometry groupings)**:

| Chemical subset | N molecules | SchNet | Track 2 final | Track 1 (s1) | Track 3 (s0) |
|---|---:|---:|---:|---:|---:|
| All test molecules | 23,380 | 11.540 | **9.216** | 9.220 | 12.331 |
| Hydrocarbons (C, H only) | 815 | 10.438 | **6.918** | 7.975 | 9.291 |
| Contains N | 14,251 | 12.721 | **10.659** | 10.798 | 14.621 |
| Contains O (no N) | 8,290 | 9.622 | 6.774 | **6.522** | 8.454 |
| Contains F (weakness) | 348 | **8.598** | 28.267 | 12.692 | 24.849 |
| ≥3 rings (strength) | 4,628 | 15.641 | **9.773** | 10.869 | 14.444 |
| 9 heavy atoms | 19,469 | 12.531 | **9.869** | 10.004 | 13.324 |

Full subset data and all-seed metrics: [`docs/final_chemical_slices_test.json`](docs/final_chemical_slices_test.json) · [`docs/final_posthoc_paired_stats.json`](docs/final_posthoc_paired_stats.json) · [`docs/FINAL_EVALUATION_REPORT.md`](docs/FINAL_EVALUATION_REPORT.md). Any "top-k excluded" RMSE variants are biased post-hoc illustrations only and are not headline results.

</details>

## 2. Pareto Perspective: Parameter Efficiency, Training Barrier & Storage Size

<table>
  <tr>
    <td width="50%"><img src="docs/figures/pareto_parameter_mae.png" alt="Learnable parameters vs. MAE" width="100%"></td>
    <td width="50%"><img src="docs/figures/pareto_training_mae.png" alt="Training wall time vs. MAE" width="100%"></td>
  </tr>
</table>

- **Parameter efficiency**: final Track 2 uses **0.187M** linear weights — **2.44× fewer** than SchNet (**0.456M**) — and reaches **9.22 meV** MAE. Both the Phase-1 snapshot Track 2 (`0.170M`, `10.44 meV`) and final Track 2 (`0.187M`, `9.22 meV`) lie on the combined parametric frontier (literature points on their own QM9 splits, not paired claims).
- **Scope & model pairing**: an efficiency result, **not an absolute-accuracy SOTA claim** — non-hat GotenNet-L (~3.37 meV, parameter count unlisted) and Wigner Kernels (~4.2 meV) achieve lower MAE (horizontal reference lines). GotenNet points strictly pair **shared-coefficient (`hat`)** parameters and A100 times with same-variant `U0` MAE; external-pretrained models are excluded.
- **Training barrier**: final Track 2 refits in **7.2 min** on CPU via closed-form Ridge / Huber-IRLS (97,703 labels), whereas shared-coefficient GotenNet-B̂/L̂ report **1.15 / 1.87 A100 GPU days** average training. Cross-hardware times compare resource barriers, not hardware-normalized speedups.

Provenance & script: [`pareto_sources.json`](docs/figures/pareto_sources.json) · `python scripts/make_pareto_figures.py` ([script](scripts/make_pareto_figures.py)).

<details>
<summary>Exact plotted coordinates and sources (click to expand)</summary>

**Panel A — parametric points** (minimizing both parameters and MAE defines the dashed frontier):

| Model | Params | MAE (meV) | MAE basis | Source |
|---|---:|---:|---|---|
| Track 2 Phase-1 snapshot | 0.17M | 10.44 | Locked `test_idx` (1st unblinding) | 170,000 `wa`+`wt` floats + `snapshot_test_results.json` — **on frontier** |
| **Track 2 final (featured)** | **0.187M** | **9.22** | Locked `test_idx` (2nd unblinding) | 186,578 linear weights + `docs/final_metrics.json` — **on frontier** |
| SchNet target | 0.456M | 11.54 | Locked `test_idx` | Same target MAE in both evaluations (off frontier) |
| Equiformer (lit.) | 3.5M | 6.59 | Published QM9 `U0` | GotenNet Table 8 (params) & Table 1 (`U0`) — **on frontier** |
| TensorNet (lit.) | 4.0M | 3.90 | Published QM9 `U0` | TensorNet NeurIPS 2023 Table 1 — **on frontier** |
| GotenNet-Ŝ (lit., hat) | 6.1M | 3.89 | Published QM9 `U0` | GotenNet Table 8 (`Ŝ`) & Table 7 (`Ŝ` `U0`) — **on frontier** |
| GotenNet-B̂ (lit., hat) | 9.2M | 3.76 | Published QM9 `U0` | GotenNet Table 8 (`B̂`) & Table 7 (`B̂` `U0`) — **on frontier** |
| GotenNet-L̂ (lit., hat) | 18.3M | 3.67 | Published QM9 `U0` | GotenNet Table 8 (`L̂`) & Table 7 (`L̂` `U0`) — **on frontier** |
| EquiformerV2 (lit.) | 11.2M | 6.17 | Published QM9 `U0` | GotenNet Table 8 & Table 1 (off frontier) |
| Allegro (lit.) | 17.9M | 4.70 | Published QM9 `U0` | TensorNet Table 1 (off frontier) |
| Geoformer (lit.) | 50.6M | 4.43 | Published QM9 `U0` | GotenNet Table 8 & Table 1 (off frontier) |

**Panel A — horizontal reference lines**: Wigner Kernels full KRR ~4.2 meV (JCP 2024 Table II, retains training set); non-hat GotenNet-L **3.37 meV** (Table 7 `U0`; its parameter count is not listed — Table 8's `18.3M` belongs to `L̂` whose `U0` is `3.67 meV`); Phase-1 Track 1 kernel **10.07 meV** on locked `test_idx`.

**Panel B — plotted points**: Squares are locked `test_idx` MAE vs fresh seed-0 CPU refit wall time (97,703 labels): Track 2 final **7.2 min / 9.22 meV**, Track 1 final **9.3 min / 9.23 meV**, Track 3 final **17.0 min / 12.33 meV** (walls from `FINAL_FROZEN_MANIFEST.json` `fresh_refit_records`). Triangles pair Table 8 `GPU days (min/avg/max)` with same-hat Table 7 `U0`: **GotenNet-B̂** `0.75 / 1.15 / 1.92 d` with `3.76 meV`; **GotenNet-L̂** `1.37 / 1.87 / 2.33 d` with `3.67 meV`.

*Pairing note*: GotenNet Table 8's parameter and timing rows are shared-coefficient (`hat`) variants, confirmed by `std. MAE` exact agreement with Table 7's hat rows (`0.67 / 0.61 / 0.56`, vs non-hat `0.60 / 0.56 / 0.52`). An earlier version of Panel A mistakenly paired hat parameter counts with non-hat MAEs and has been corrected. Also, the dashed frontier on Panel A spans points measured on different QM9 splits — "off frontier" labels denote position on that cross-split landscape plot, not strict same-protocol domination conclusions.

</details>

### Compact storage & weight quantization (Track 2 on-disk size vs. MAE)

We measured real on-disk `np.savez_compressed` container sizes (compact `int32 cm` index maps unless noted) against **full locked-test MAE** (all 23,380 `test_idx` molecules; evaluated post-search with labels in memory only) for 10 storage/quantization schemes. **Parameter count stays 186,578 linear weights in every row.** Every **drop-in** row loads directly in **unmodified `predict.py`** (cross-checked to ≤`2e-9` meV); `packed*` rows pack integer/scale codes or bit patterns into smaller files and need a tiny unpack wrapper (MAE computed with exact dequantized FP64 weights).

![Quantization on-disk size vs locked-test MAE Pareto](docs/figures/quantization_size_vs_mae_pareto.png)

> **Post-hoc compression comparison — not an independent confirmatory result**: All schemes above were compared on the same locked test partition `test_idx`, and the 0.80 MB variant is highlighted only as the **smallest drop-in size found in this post-hoc comparison**. The pre-specified primary model remains Track 2's frozen FP64 model (**9.216272 meV**), which the 1.80 MB lossless compact file reproduces with `diff = 0.0`.

| Scheme | Loading format | On-disk size (MB) | Locked-test MAE (meV) | Δ vs FP64 (meV) | Verdict |
|---|---|---:|---:|---:|---|
| Original `np.savez` (FP64 weights + int64 `cm`) | drop-in (original) | 13.86 | **9.21627** | 0 | Reference container (12.35 MB is dense lookup maps) |
| Lossless `np.savez_compressed` (FP64 weights) | **drop-in (strictly lossless)** | **1.80** (`1.77` with int32 `cm`) | **9.21627** | **0 (`diff = 0.0`)** | Zero-loss download — [`download`](https://github.com/JGong-CatenaryGong/beating-schnet-without-neural-nets/releases/download/v1.1.0/track2_final_model_compact.npz) |
| **Weights FP32** (int32 `cm`) | **drop-in (near-lossless)** | **1.03** | **9.21627** (9.216267) | **−0.000005** | Negligible shift — [`download`](https://github.com/JGong-CatenaryGong/beating-schnet-without-neural-nets/releases/download/v1.1.0/track2_final_model_fp32_compact.npz) |
| **Mixed: `wa` FP16 / `wt` FP32** (int32 `cm`) | **drop-in (smallest in post-hoc sweep)** | **0.80** (0.8008) | **9.22208** | **+0.00581** | Beats SchNet clearly (CI vs SchNet `[−2.82, −1.74]` meV) — [`download`](https://github.com/JGong-CatenaryGong/beating-schnet-without-neural-nets/releases/download/v1.1.0/track2_final_model_mixed_fp16_compact.npz) (or 2s local build `make_mixed_fp16_track2.py`) |
| Mixed: `wa` BF16 / `wt` FP32 | drop-in | 0.82 | 9.34277 | +0.1265 | Larger size and higher MAE than the 0.80 MB `wa` FP16 variant |
| Scaled FP16 codes + per-segment scales | packed* (dequant wrapper) | **0.69** (0.6881) | **9.57141** | +0.35514 | Still beats SchNet (11.54 meV), but needs scale wrapper |
| BF16 weights (packed `uint16` bit patterns) | packed* (unpack wrapper) | 0.66 | **55.504** | +46.29 | **Fails** (also loses on BF16 stored as FP32: 0.72 MB) |
| INT8 per-block codes + scales | packed* | 0.41 | **1,782.0** | +1,772.7 | **Completely breaks model** |
| INT8 group-256 codes + scales | packed* | 0.45 | **2,499.1** | +2,489.9 | Larger size and higher MAE than INT8 per-block |

*Why the cliff sits around ~0.7 MB*: `wa` (ACE basis) weights are modest (`|wa| ≤ 1,170`), so storing just `wa` as native `float16` fits easily below FP16's 65,504 limit and only perturbs MAE by **+0.006 meV** — giving a **0.80 MB drop-in file**. `wt` (torsion/graph-walk) weights, by contrast, reach **10⁶–10⁷** (`L1` norm ~`3.4×10⁸`) and rely on **cancellation of large terms** against eV-scale outputs: scaling into FP16 or rounding to BF16's 8-bit mantissa (or naive FP16 which overflows >65,504, or coarse INT8 steps) breaks that cancellation balance. At 1.80 → 1.03 → 0.80 MB the drop-in frontier stays at **9.22 → 9.216 meV**; below ~0.7 MB MAE jumps past SchNet and collapses.*

*Bundled JSON notes*: [`quant_pareto_points.json`](docs/quantization/quant_pareto_points.json) (exact points plotted above) · [`quant_study_results.json`](docs/quantization/quant_study_results.json) (earlier 3,000-train-molecule sweep; its legacy key `lossless_size_estimates_mb` mixes strictly lossless 1.80 MB, near-lossless 1.03 MB, and unusable 0.66 MB BF16 container sizes — see [`docs/quantization/README.md`](docs/quantization/README.md)). Full-test checks of compact files: [`fp32_quant_test_check.json`](docs/fp32_quant_test_check.json) (1.03 MB) and [`mixed_fp16_quant_test_check.json`](docs/mixed_fp16_quant_test_check.json) (0.80 MB).

Reproduce figure from bundled data: `python scripts/make_quant_pareto.py` · Reproduce train-only precision sweep (needs `train_molecules.npz`): `python scripts/run_quant_study_track2.py --train-data train_molecules.npz`.

## 3. Phase-1 Frozen Snapshot (First Unblinding on `test_idx` — Historical Anchor)

Phase-1 snapshots were frozen on GitHub tag [`snapshot-v1-pre-unblinding`](https://github.com/JGong-CatenaryGong/beating-schnet-without-neural-nets/tree/snapshot-v1-pre-unblinding) (commit `fd4324b`, `2026-12-29T23:14:55+08:00` Beijing, **~1 h 47 min before** test evaluation completed at `2026-12-29T17:01:58Z` UTC) and evaluated **once** off-machine on `DBL` with custodian `EVAL_KEY` (`snapshot_manifest.json` file-hash checks; SHA-256 of raw `docs/snapshot_test_results.json` is `19a79cc4…`).

These are the **cleanest confirmatory numbers in the project**: frozen on GitHub before anyone evaluated test, selected without any cross-track prompt hints (all three completed `09:56–13:37 UTC` Dec 29, before first cross-track prompt at `15:19:57Z`), and belonging to the **first unblinding** of `test_idx`. `snapshot_manifest.json` designated Track 1 (`track1_formal_014`) as `primary` by lowest snapshot CV (`9.375` vs Track 2 `9.813` meV); Track 2 is highlighted for compact linear interpretability. Both beat SchNet significantly; Track 3 (`19.426 meV`) does not.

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

### Snapshot model families & literature context

1. **Track 1 — Sparse additive atomic RBF kernel + multi-view global kernels** (`track1_formal_014`): `3.2 Å` 2-body + 3-body atomic descriptors, PCA (`64 + 1024` PCs), Gaussian atomic kernel over 57k inducing environments (LU solve), plus non-local global RBF kernel blocks on pair-distance, angle, and torsion fingerprints solved jointly via exact Schur complement. Adding global views drove CV MAE from `10.120` (`010`) to `9.375` meV (`014`).
2. **Track 2 — Cross-paired linear multi-torsion basis ensemble (featured compact model)** (`track2_formal_022`): linear-in-features combination of spherical-harmonic power-spectrum (ACE-style) bases and many-body torsion bases (bond-order, improper, ring-resolved torsions) with an **agent-designed BFS ring-topology encoding scheme**; trained via Cholesky Ridge + Huber-IRLS with residual bounding. **10 linear members, 170,000 weights total (1.36 MB FP64)**, ~110 KB Python source, no prototype library needed at inference.
3. **Track 3 — Broad dual-kernel local features with Huber-IRLS** (`track3_formal_015`): Gaussian + Matérn atomic kernels with FPS landmarks; notable self-debugging episode where the agent found a Matérn argument truncation bug (`006–010` effectively truncated Matérn to constant 1) and fixed it in `formal_011` (CV `18.45 → 16.32` meV). Details preserved verbatim in `lineage/journals/track3_JOURNAL.md`.

**Literature reference ladder (cross-split, not paired claims)**: classic SchNet ~11–14 meV; FCHL19 KRR ~10.84 meV (75k train); Zeni et al. compact linear basis ~33.8 meV (107.8k train); non-neural Wigner Kernels ~4.2 meV (110k train, full KRR); strong from-scratch pure-geometry reference GotenNet-L ~3.37 meV (110k train). Our pre-declared target was **classic public SchNet**, not modern SOTA.

## 4. Search Trajectory & Cross-Track Prompt Audit (Rounds 1–40)

All formal submissions are published in `lineage/final_formal_submissions.jsonl` (**120 records = 40 per track**; metadata & SHA-256 in `lineage/FINAL_LINEAGE_INFO.json`). Early stopping never triggered; every track reached round 40 and its CV-best submission was round 40 (`track1` #40 = `8.859 meV`, `track2` #40 = `8.500 meV`, `track3` #40 = `12.010 meV`).

<!-- CV_PROGRESS_START -->
*Formal search record cutoff: `2026-12-31T03:50:57Z` (UTC), read from formal `mode == "formal"` records in `final_formal_submissions.jsonl` (includes `train_failed` timeout submissions in formal count).*

| Track | Frozen snapshot CV best (snapshot formal #) | Latest CV best at cutoff | Delta vs snapshot CV | Formal runs at cutoff (ok / failed) |
|---|---|---:|---:|---:|
| Track 1 | 9.3746 meV (`track1_formal_014`, #14) | **8.8594 meV** (`track1_formal_040`) | **-0.5152 meV** | 40 (39 / 1) |
| Track 2 | 9.8134 meV (`track2_formal_022`, #22) | **8.5001 meV** (`track2_formal_040`) | **-1.3134 meV** | 40 (39 / 1) |
| Track 3 | 14.6727 meV (`track3_formal_015`, #16) | **12.0096 meV** (`track3_formal_040`) | **-2.6631 meV** | 40 (38 / 2) |

> **Training-pool CV — the selection criterion used before unblinding.** Formal HL search has now **completed** at the 40-submission cap on all three tracks (it is no longer running). These 5-fold CV numbers (fixed fold assignment `cv_fold`, seed `20261228`; each fold fits 78,162 training labels) were the sole metric used to select the frozen winners before test unblinding. Locked-test metrics of those final winners — and the two-unblinding disclosure — are reported in Section 1.
<!-- CV_PROGRESS_END -->

### Cross-track prompt migration (disclosed & audit-verified)

Subagent filesystem, directory, and CPU isolation held throughout HL search, and **all three Phase-1 snapshot models predate any cross-track method hint**. However, a verbatim audit of subagent session prompts found that the **outer orchestrator (Lead)** passed specific feature ideas across tracks in three later next-batch prompts. Final post-snapshot trajectories are therefore accurately described as **orchestrated multi-track evolutionary search with documented elite-idea migration**, not three mutually blind runs end-to-end. Track 3 adopted no cross-track feature hints. Full verbatim prompt quotes and timestamps: [`docs/formal_cross_track_hint_audit.md`](docs/formal_cross_track_hint_audit.md); protocol deviation log: [`docs/deviations_from_official.md`](docs/deviations_from_official.md) (D7, D8).

| Transfer | Delivered after formal round (prompt UTC) | Cross-track idea summary | Observed train-internal CV behavior (exploratory) |
|---|---|---|---|
| **A**: Track 2 → Track 1 | After #15 (`2026-12-29T15:19:57Z`) | Graph-distance / hop-stratified topology features | Linear `Gtopo` runs #16–17 (`9.53`, `9.55 meV`) worse than best 9.375; after agent refactored as RBF view, #18–19 reached **9.175 meV** (best window `9.375 → 9.175`) |
| **B**: Track 2 → Track 1 | After #20 (`2026-12-30T00:45:45Z`) | Train-residual clipping `[min−0.5, max+0.5]` eV (`margin=0.5`) | #21–24 set 4 straight new bests (`9.140 → 8.937 meV`); #21 CV RMSE dropped **26.83 → 20.80 meV**; Track 1 later finished at **8.859 meV** (#40) |
| **C**: Track 1 → Track 2 | After #30 (`2026-12-30T02:07:24Z`) | Hop-stratified `topo_pair` pair basis + global-shape moments | Prior #27–30 nearly flat (`9.490 → 9.462`, slope −0.030/round); #31–34 broke plateau (`→ 9.031 meV`), continuing down to **8.500 meV** at #40 |

![Train-internal CV trajectories with cross-track prompt markers](docs/figures/cv_trajectory_cross_track_markers.png)

- **Cross-talk was a plateau-breaker, not the whole story**: the sharpest alignment is Track 2's immediate break of its `#27–#30` plateau after `topo_pair` ideas, and Track 1's tail-RMSE drop after residual clipping. Yet Track 3 also kept improving without cross-track hints (CV `14.673 → 12.010 meV`), showing continued search compute and self-refinement produce real gains independently. Windows are descriptive observations, not randomized single-variable A/B tests.
- **Outliers & budget honesty**: Track 1 `#20` (`status=ok`) diverged to CV MAE **934.4 meV** (red top-edge triangle, omitted from local slope fits); timeout failures (`train_failed`) consume formal budget and are marked with `×` along panel bottoms. Selection rules and stopping budgets were never modified based on intermediate results or test scores.

<details>
<summary>Pre/post local zoom around the three transfers &amp; figure reproducibility</summary>

![Pre/post local zoom around cross-track prompt transfers](docs/figures/cv_pre_post_intervention_zoom.png)

Reproduce both plots and the CV table above from bundled `lineage/final_formal_submissions.jsonl` (requires `numpy`, `scipy`, `matplotlib` for plots):

```bash
python scripts/make_cv_progress_plots.py
python tools/update_cv_progress.py --lineage lineage/final_formal_submissions.jsonl --cutoff 2026-12-31T03:50:57Z
```

</details>

## 5. Search Cost & Isolation Guardrails

![Complete formal HL search vs. wall-clock time](docs/search_trajectory.png)

*Wall-clock view of the entire formal search*: X-axis is elapsed hours since first formal CV completion (`2026-12-28T13:06:03Z` UTC) to last (`2026-12-31T03:50:57Z`, **~62.7 h elapsed**). The grey dashed line marks the Phase-1 pre-unblinding snapshot freeze (`25.1 h`, before all cross-track prompts); amber dotted lines A/B/C mark the three cross-track prompt timestamps. Reproduce via `python scripts/make_search_trajectory_plot.py` (writes `docs/search_trajectory.png` and `docs/search_trajectory.csv`, 120 rows).

All formal HL subagents used **Kimi K3.2 Flash** (`k3.2-flash`, `kimi-coding`). Full 40-round subagent token totals (pilot + 8 formal batch sessions per track; excludes shared Lead orchestration window, which is **counted once, never multiplied by 3**):

| Track | Formal runs (budget counter) | Formal CV train subprocess wall sum (32 cores/fold) | Subagent sessions | Non-cached input / output tokens | Cache-read tokens |
|---|---:|---:|---:|---:|---:|
| Track 1 | 40 (39 ok / 1 failed) | 39.1 h | 9 | 2.37M / 1.61M | 184.9M |
| Track 2 | 40 (39 ok / 1 failed) | 27.5 h | 9 | 3.00M / 2.02M | 249.7M |
| Track 3 | 40 (38 ok / 2 failed) | 41.3 h | 9 | 2.57M / 1.23M | 138.9M |

- Formal wall spans and per-fold CPU training sums are taken from `docs/final_formal_wall_clock_summary.json` and `docs/final_search_token_usage_by_track.json` (local agent pre-screening work happens inside subagent sessions outside the 40-submission outer counter). Most outer wall time was spent waiting on Python 5-fold CV subprocesses (not LLM token generation).
- Refitting each final winner on all 97,703 training labels took **7.2 / 9.3 / 17.0 minutes** on CPU for Track 2 / 1 / 3 respectively — orders of magnitude cheaper in training barrier than multi-day neural GNN pre-training.

<details>
<summary>Phase-1 snapshot-window token breakdown (for exact Phase-1 cost accounting)</summary>

These numbers were truncated at exact formal submission completion timestamps for the Phase-1 snapshot models (`014`, `022`, `016` window) from `docs/formal_agent_cost_stats.json`:

| Metric | Track 1 (through `014`) | Track 2 (through `022`) | Track 3 (through `016`) |
|---|---:|---:|---:|
| Formal submissions (`ok` / timeout) | 14 (13 / 1) | 22 (21 / 1) | 16 (15 / 1) |
| Relay subagent sessions (incl. truncated) | 3 | 5 | 4 |
| LLM steps (`assistant/message`) | 368 | 525 | 437 |
| Non-cached input + output tokens | **1,766,275** | **2,349,259** | **2,459,511** |
| Cache-read input tokens | 79,490,314 | 97,053,694 | 82,591,446 |
| Nominal total tokens (incl. cache) | 81,256,589 | 99,402,953 | 85,050,957 |
| Best formal CV MAE in window (meV) | 9.375 | 9.813 | 14.673 |

Phase-1 non-cached input + output tokens summed to **6.58M** (**265.71M** nominal including cache); shared Lead orchestration (~60.4–62.6M nominal tokens, counted once) and pilot sessions (17.18M nominal) are detailed in [`docs/TECHNICAL_REPORT.md`](docs/TECHNICAL_REPORT.md) §5.4 and [`docs/formal_agent_cost_stats.json`](docs/formal_agent_cost_stats.json).

</details>

### Isolation guardrails during search (and what changed after search ended)

- **Zero neural networks, zero distillation**: enforced by static AST audit ([`scripts/verify_nonnn_audit.py`](scripts/verify_nonnn_audit.py)) and a PyTorch-free `nonnn` environment with runtime audit hooks blocking network, subprocesses, and protected paths.
- **Labels held by outer evaluator**: `predict.py` receives geometry-only inputs (`z_flat`, `pos_flat`, `offsets`) and subagents only saw aggregate 5-fold CV feedback (never validation or test labels, never per-molecule CV residuals from outer evaluator).
- **Encrypted partitions & key custody during search**: `val_idx` and `test_idx` (with precomputed SchNet predictions) were sealed in `eval_bundle.enc` (AES-256-GCM, sha256 `34c17b44…`) with `EVAL_KEY` kept off-machine until all HL search permanently ended. **After search completion**, `EVAL_KEY.hex` was used locally for final evaluation, deleted from `key_handover/`, and is now published on [Release v1.1.0](https://github.com/JGong-CatenaryGong/beating-schnet-without-neural-nets/releases/tag/v1.1.0) so anyone can verify results without any secret held back.
- **Pre-committed hashes & unmerged code lineages**: Phase-1 frozen models and code were hash-locked in `snapshot_manifest.json` before unblinding; Stage-5 final code snapshots (`code_files` and `code_bundle_sha256` in `FINAL_FROZEN_MANIFEST.json`) were hash-verified before refitting and again before evaluation. Every winner is an unmerged single-lineage code snapshot (cross-track sharing, where it occurred post-snapshot, happened only via disclosed prompt hints — never manual code merging). All `train_failed` runs, Track 3's losses to SchNet, and RMSE tail trade-offs are reported openly.

## 6. Quick Start & Reproduction

### 6.1 Offline manifest and code-hash audit (seconds, NumPy only)

```bash
# Phase-1 archived snapshot code verification (53 formal snapshots, unchanged)
python3 tools/verify_lineage.py

# Verify final manifest is byte-identical to the pre-unseal file (commit 9cbc7ea)
python3 -c "import hashlib; assert hashlib.sha256(open('FINAL_FROZEN_MANIFEST.json','rb').read()).hexdigest() == '52e07db50918ae3aa77c85cb66f007c15042381e154be2c09e75324c9e2de9f8'; print('FINAL_FROZEN_MANIFEST.json SHA-256 OK')"
```

Also verify the exported local annotated tag object's git SHA-1 and its target commit link:

```bash
python3 -c "import hashlib; b=open('docs/stage5_freeze_tag_object.txt','rb').read(); assert hashlib.sha1(b'tag %d'%len(b)+bytes([0])+b).hexdigest()=='546e564171b9e007e8e7357cca321211d964692a'; print('Tag object SHA-1 OK -> commit', b.decode().splitlines()[0].split()[1])"
```

(This proves internal tag→commit linkage; as noted in Section 1 it is a local object export, not a GitHub server timestamp.)

### 6.2 Set up the non-neural environment (Python 3.11/3.12, no PyTorch)

```bash
python3 -m venv .venv-nonnn
source .venv-nonnn/bin/activate
pip install -r requirements.txt

# Mandatory 5-second OpenBLAS check before inference:
python -c "from threadpoolctl import threadpool_info; print(threadpool_info())"
```

The check must report `'internal_api': 'openblas'` (or `'mkl'`), not system `/usr/lib/libblas.so.3` (otherwise kernel matrix multiplies can run **100–300× slower**). Pure Python standard library + NumPy also suffices for `tools/fetch_final_assets.py`.

<details><summary>Why OpenBLAS matters (reference-BLAS pitfall, pinned versions, NUMA tip)</summary>

- **Pinned & verified versions**: tested on CPython 3.12.16 with `numpy==2.5.5`, `scipy==1.18.1`, `numba==0.68.1`, `threadpoolctl==3.8.0`, `cryptography==51.0.1` (`requirements.txt`). Python 3.11 is also fine; fallback if wheels missing: `pip install "numpy>=2.0,<3" scipy numba threadpoolctl cryptography`.
- **Avoid OS-packaged `python-numpy` linked to netlib reference BLAS**: distro NumPy linked to `/usr/lib/libblas.so.3` uses a single-threaded, non-SIMD scalar `dgemm` (~1 GFLOP/s vs hundreds on OpenBLAS — **100–300× slower**). On Track 1's kernel projection (`Xe @ CT[e]`), reference BLAS can run **for hours on 1 CPU core at 100%** (~1% total CPU on a 72-thread machine, 0 swap — looking like a deadlock). PyPI wheels bundle OpenBLAS (`numpy.libs/libscipy_openblas...so`) and bypass system `libblas`. Verify via `python -c "import numpy; np.show_config(); from threadpoolctl import threadpool_info; print(threadpool_info())"`.
- **Dual-socket NUMA tip** (e.g., dual Xeon E5-2696 v4 where `NUMA node0 CPU(s): 0-21,44-65`): pin to physical cores of one socket with `taskset -c 0-15 ... --threads 16` to avoid SMT siblings (44–65) and cross-socket QPI traffic.

</details>

### 6.3 One-command download of final weights, `EVAL_KEY`, and encrypted bundle (Release v1.1.0)

From the root of a checkout of this repository, run the stdlib-only downloader — it downloads the four default model files (`track2`, `track1`, `track3` seed-0 refits and `baseline_b0`), `eval_bundle.enc`, and `EVAL_KEY.hex`, places them at the exact manifest paths, and **verifies every file's SHA-256** before reporting success (already-present verified files are skipped):

```bash
python tools/fetch_final_assets.py

# Lighter & faster for Track 2 (1.80 MB lossless compact drop-in instead of 13.86 MB uncompressed, bit-identical predictions):
# python tools/fetch_final_assets.py --compact
```

- **What gets placed where**: `track2` `model.npz` (deterministic — seeds 0/1/2 identical) is placed into `final_candidates/track2_formal_040_seed{0,1,2}/artifact/model.npz`; `track1` and `track3` go to `final_candidates/track{1,3}_formal_040_seed0/artifact/model.npz`; `baseline_b0` to `frozen_submissions/baseline_b0/artifact/model.npz`; `eval_bundle.enc` to `frozen_data/eval_bundle.enc`; `EVAL_KEY.hex` to repo root `./EVAL_KEY.hex` (ignored by git via `.gitignore`).
- **Manual download alternative**: all files are on [Release v1.1.0](https://github.com/JGong-CatenaryGong/beating-schnet-without-neural-nets/releases/tag/v1.1.0) with a `RELEASE_ASSETS_SHA256SUMS.txt` checksum manifest and `README_RELEASE_ASSETS.md` placement guide. Exact per-file SHA-256 and `place_at` paths are machine-readable in [`docs/final_artifact_sha256.json`](docs/final_artifact_sha256.json), and a consolidated sha256sum file covering all 11 model/weight, data-pack, bundle, and key files on `v1.1.0` is in [`docs/final_model_and_key_sha256sums.txt`](docs/final_model_and_key_sha256sums.txt) (all 11 verified against GitHub's recorded digests; plus the JSON/MD report files on the Release).
- **Useful flags**: `--fp32` downloads the **1.03 MB FP32-weight compact Track 2** (test MAE `9.216267 meV`); `--mixed` downloads the **0.80 MB `wa` FP16 / `wt` FP32 variant** (test MAE `9.222082 meV`); `--compact` downloads the 1.80 MB strictly lossless version (`evaluate_final.py` automatically applies matching comparison tolerances for these specific known compact files); `--include-b1` also fetches `baseline_b1_model.npz` (67.3 MB; running B1 additionally needs the `qml` environment described below); `--with-train` fetches `train_molecules.npz` (48.9 MB, for refitting or running the quantization script from scratch).

### 6.4 Reproduce the final locked-test metrics (one command)

With the default downloaded weights and `EVAL_KEY.hex` in place:

```bash
python evaluate_final.py --key-file EVAL_KEY.hex
```

What it does:
1. Verifies `eval_bundle.enc` SHA-256 against `FINAL_FROZEN_MANIFEST.json` and decrypts it in memory (`AESGCM`, AAD `route-b-eval-bundle-v1`); **plaintext test labels are never written to disk** (only a private `0700` temp dir holding geometry-only inputs, deleted on exit).
2. Verifies each frozen model's code file hashes against `code_bundle_sha256` in the manifest and checks `model.npz` SHA-256 against `docs/final_artifact_sha256.json`.
3. Runs each frozen `predict.py` on `test_idx` (23,380 molecules) and `val_idx` (9,748 molecules), computes MAE, RMSE, and 10,000-repeat paired bootstrap CIs against the sealed public SchNet target predictions, and **asserts agreement with published `docs/final_metrics.json` to `< 1e-12` eV**.

We ran these exact commands in a clean isolated checkout (using `fetch_final_assets.py --compact`): Track 2 primary reproduced **9.2163 meV** MAE and `[-2.821, -1.741]` meV CI with **max difference vs published = `2.4e-16` eV** across all 4 default models (max discrepancy `0`–`5.4e-14` eV, i.e. floating-point rounding only).

- **Scope of default check**: covers the 4 models reproducible in pure `nonnn` (`track2_formal_040_seed0` primary, `track1_formal_040_seed0`, `track3_formal_040_seed0`, `baseline_b0`). Raw published `docs/final_metrics.json` contains **all 11 evaluated entries** (every track seed `0/1/2`, B0, B1, and target), independently verified by `07_verify_results.py` (`max MAE discrepancy = 0.0`). Options:
  - `--all` also evaluates `track1`/`track3` seed-1/2 entries if you place their `model.npz` refits at the matching `final_candidates/<id>/artifact/` paths (`track2` seed 1/2 already match byte-for-byte).
  - `--include-b1` also runs B1, which wraps `qml`'s compiled FCHL library and requires a host `.venvs/b1-qml` environment with `external/qml-0.4.0.27` (otherwise skip B1 — its published test MAE is `56.527 meV`).

Run a frozen final model directly on any geometry-only input (`z_flat`, `pos_flat`, `offsets`):

```bash
python final_candidates/track2_formal_040_seed0/predict.py \
  --artifact final_candidates/track2_formal_040_seed0/artifact \
  --input my_geometry_only.npz \
  --output preds.npy
```

<details>
<summary>Refit final winners from training labels (or refit other seeds) yourself</summary>

Download `train_molecules.npz` via `python tools/fetch_final_assets.py --with-train` (or from the Release). Hyperparameters are embedded as code defaults, so passing an empty JSON config `{}` reproduces the Stage-5 fresh refit recipe (97,703 train labels, CPU):

```bash
echo '{}' > empty_config.json
# Deterministic Track 2 (7.2 min on 32 CPU cores):
OMP_NUM_THREADS=32 OPENBLAS_NUM_THREADS=32 python final_candidates/track2_formal_040_seed0/train.py \
  --train-data train_molecules.npz --config empty_config.json \
  --output /tmp/refit_t2_seed0 --seed 0
# Produces /tmp/refit_t2_seed0/artifact/model.npz (byte-identical to release for Track 2).

# Same pattern for Track 1 / Track 3 (stochastic landmark sampling — change --seed to 1 or 2 for seed-sensitivity runs):
python final_candidates/track1_formal_040_seed0/train.py --train-data train_molecules.npz --config empty_config.json --output /tmp/refit_t1_s1 --seed 1
python final_candidates/track3_formal_040_seed0/train.py --train-data train_molecules.npz --config empty_config.json --output /tmp/refit_t3_s1 --seed 1
```

</details>

<details><summary>Generate train_molecules.npz and eval_bundle.enc from public QM9 yourself</summary>

1. `python tools/download_schnet_target.py` downloads `trained_schnet_models.zip` (contains official `split.npz` and `best_model`).
2. Build QM9 ASE database with `scripts/00_prepare_qm9.py` in the `schnetpack` environment (`environments/schnetpack/requirements-lock.txt`); uses public DeepChem QM9 `gdb9.sdf` + PyG cross-check (mirror URLs and rationale in script header and `docs/deviations_from_official.md`).
3. Run `scripts/01_export_fixed_splits.py` (`schnetpack` env) to generate `search/shared_data/train_molecules.npz` and an encrypted bundle.

</details>

<details>
<summary>Phase-1 snapshot weights & Phase-1 test reproduction (Release v1.0.3)</summary>

Phase-1 frozen snapshot models remain in `models/<name>/` with `snapshot_manifest.json` and `evaluate_snapshot.py` unchanged:

- Download Phase-1 uncompressed `track1_winner_model.npz`, `track2_winner_model.npz`, `track3_winner_model.npz`, `baseline_b0_model.npz` (and optionally `track2_winner_model_compact.npz`, 1.69 MB drop-in) from [Release v1.0.3](https://github.com/JGong-CatenaryGong/beating-schnet-without-neural-nets/releases/tag/v1.0.3) into `models/<name>/artifact/model.npz`, plus `train_molecules.npz` if refitting via `python refit_all.py --train-data train_molecules.npz --threads 32`.
- With `EVAL_KEY.hex` (now public on Release v1.1.0) run:
  ```bash
  python evaluate_snapshot.py --key-file EVAL_KEY.hex --output-dir results_phase1 --threads 32
  ```
  `evaluate_snapshot.py` checks `snapshot_manifest.json` file-byte SHA-256s (so use uncompressed originals for strict audit; compact Track 2 gives bit-identical predictions but a different container-file hash).
- Key-free public-QM9 verification (no key needed; proves reconstructed labels match sealed ones by bit-exact train-array self-proof):
  ```bash
  python tools/reproduce_test_from_public_qm9.py --train-only-self-check
  ```

</details>

## 7. Repository Map

- `FINAL_FROZEN_MANIFEST.json`, `evaluate_final.py`, `final_candidates/`, `frozen_submissions/` — Stage-5 final frozen manifest (SHA-256 `52e07db5…`), one-command verifier, and byte-exact frozen code snapshots for all 9 track refit entries plus B0/B1 at the exact manifest `submission_dir` paths.
- `models/`, `snapshot_manifest.json`, `evaluate_snapshot.py`, `refit_all.py` — Phase-1 frozen snapshot model code, manifest, and evaluation scripts (unchanged from Phase 1).
- `prompts/` — verbatim `TASK_SPEC.md`, `DATA_API.md`, and `example_baseline/` given to HL subagents (Chinese, as used).
- `lineage/` — frozen Phase-1 `submissions.jsonl` and archived `snapshots/` code (verified by `tools/verify_lineage.py`), plus completed-search exports `final_formal_submissions.jsonl` (all 120 formal records) and `ongoing_formal_submissions_cutoff.jsonl`.
- `scripts/`, `src/`, `configs/`, `data_manifest/` — outer-CV harness, sandbox guard, static non-neural audit, QM9/split export scripts, frozen protocol configs, and plot scripts (`scripts/make_*.py`).
- `tools/` — `fetch_final_assets.py` (one-command verified asset download), `update_cv_progress.py`, `update_readme_with_results.py`, `reproduce_test_from_public_qm9.py`.
- `docs/` — final evaluation report (`FINAL_EVALUATION_REPORT.md`), raw final metrics (`final_metrics.json`), artifact SHA-256 map, cross-track prompt audit (`formal_cross_track_hint_audit.md`), deviations log, Phase-1 technical report and raw snapshot JSON, and all figures.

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
