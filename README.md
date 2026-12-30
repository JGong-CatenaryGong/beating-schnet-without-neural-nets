# Beating Classic SchNet Without Neural Networks
### Autonomous Heuristic Learning (Coding-Agent Program Search) for QM9 `U0` Molecular Energy Prediction

[![License: MITNC-1.1](https://img.shields.io/badge/License-MITNC--1.1-red.svg)](https://github.com/the-shop/mitnc/blob/v1.1/LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25765014.svg)](https://doi.org/10.5281/zenodo.25765014)

**Pre-fitted model weights & data assets**: https://github.com/JGong-CatenaryGong/beating-schnet-without-neural-nets/releases/tag/v1.0.3 (attached `<model_name>_model.npz` files match the SHA-256 hashes in `snapshot_manifest.json` and the one-shot test results).

<!-- HERO_CLAIM_START -->
**One-shot locked-test results (evaluated 2026-12-29T17:01:58Z UTC on 23,380 locked test molecules): two non-neural models beat classic SchNet — and our featured pure linear model uses only 170,000 weights (~1.36 MB FP64).**

- **Featured compact linear model — Track 2 (`track2_formal_022`)**: test MAE **10.443 meV** vs public SchNet **11.540 meV** (paired MAE difference **-1.097 meV**, 95% bootstrap CI **[-1.570, -0.562] meV** — significantly lower). Closed-form Ridge/Huber linear expansion over analytic many-body and ring-resolved torsion bases: **170k weights** (<40% of SchNet's 455,909 parameters; FP64 weight vector 1.36 MB; non-redundant state **1.98 MB** with FP64 weights and compact indices, vs 1.89 MB FP32 SchNet checkpoint), and faster measured prediction on this machine (**73.2 s** vs 102.1 s for test+val).
- **Pre-specified CV primary — Track 1 (`track1_formal_014`)**: designated `primary_model_name` before unblinding under the pre-declared lowest-CV rule; its pre-specified primary test result also **MET** the formal criterion (test MAE **10.074 meV**, diff -1.466 meV, 95% CI [-2.074, -0.713] meV).

*Transparency note on emphasis*: `snapshot_manifest.json` and raw `docs/snapshot_test_results.json` retain Track 1's `primary` label by the pre-registered CV-only rule. Highlighting Track 2 is a disclosed narrative emphasis on parameter size, training/predict efficiency, and linear interpretability — both models independently beat SchNet with 95% paired bootstrap upper bounds < 0.
<!-- HERO_CLAIM_END -->

> **Snapshot scope & ongoing HL updates**: All accuracy numbers in this report are for **CV-frozen snapshots frozen before test unblinding** (`snapshot-v1-pre-unblinding`, selected strictly by training-pool CV) and evaluated **once** on the locked test set. **Formal Heuristic Learning (HL) search was not stopped and is continuing to run and improve** — newer candidates from ongoing search are not reflected in these snapshot metrics. Subsequent model and metric updates from continuing HL will be released separately with clear provenance (and fresh, non-reused test partitions for any new confirmatory test claims).


> **Motivation & context.** Following Jiayi Weng's *Beating Neural Nets with Code* ([blog](https://trinkle23897.github.io/beating-neural-nets/)) and contemporary coding-agent exploration such as Wu et al.'s [*Coding Agents Are Capable Generative Models*](https://nicholas0228.github.io/blog/coding-agents/) ([repo](https://github.com/a-little-hoof/beating-neural-nets-in-generation)), this repository tests **Heuristic Learning (HL)** on a quantum-chemistry regression task: **can coding agents, using zero neural networks and zero gradient-descent training, write programs that beat a classic end-to-end SchNet on QM9 atomization energy `U0`?**

![Formal HL search trajectories](docs/search_trajectory.png)

---

## Highlights

- **Sub-10 meV cross-validation MAE without any neural network**: Track 1 reached **9.3746 meV** (`track1_formal_014`) and Track 2 reached **9.8134 meV** (`track2_formal_022`) on the fixed 5-fold training-pool CV. The classic public SchNet target achieves **11.182 meV** MAE on its own validation split (`val_idx`, which it used for checkpoint selection). **On the locked test set (evaluated once after freezing): our featured compact linear model Track 2 achieved 10.443 meV test MAE vs classic SchNet's 11.540 meV (paired diff -1.097 meV, 95% CI [-1.570, -0.562] meV), using only 170,000 linear weights.**
- **Zero neural components, zero distillation**: No `torch`, no MLPs, no pre-trained neural descriptors, no neural teacher labels. Static AST audits + runtime audit hooks + a `nonnn` Python environment with **PyTorch not installed**.
- **Unmerged, auditable agent lineages**: Unlike multi-agent workflows that manually or semi-automatically merge branches after inspecting results, each frozen winner here is the **exact unmodified `train.py`/`predict.py` snapshot** of one formal submission in `lineage/submissions.jsonl` (`code_sha256` cryptographically verified). All prompts (`prompts/TASK_SPEC.md`), agent journals (`lineage/journals/`), code snapshots (`lineage/snapshots/`), and `run_record.json` files are included.
- **Deterministic, closed-form training**: Track 1 solves convex kernel ridge regression (LU with residual-norm guards + exact Schur complements for multi-block kernels); Track 2 solves linear Ridge / Huber-IRLS over analytic many-body basis blocks. Retraining twice in independent processes on the same subset yielded **`max |Δw| = 0.0` and `max |Δpred| = 0.0`**.
- **Compact linear model option**: Track 2's entire prediction rule is **170,000 floating-point coefficients (1.36 MB FP64)** plus analytic basis code (~113 KB) — fewer parameters than classic SchNet (~456k parameters).

## Frozen Snapshot Results (Selection by Training-Pool CV Only; Test Evaluated Once After Freezing)

<!-- RESULTS_TABLE_START -->
| Model | Role in frozen manifest | Formal CV MAE (meV) | Test MAE (meV) | Test RMSE (meV) | Paired MAE diff vs target (meV) | 95% CI (meV) |
|---|---|---:|---:|---:|---:|---:|
| Public SchNet checkpoint | Target reference | — | 11.540 | 30.068 | 0.000 | — |
| `track1_winner` | primary (`track1_formal_014`) | 9.375 | **10.074** | 68.797 | -1.466 | [-2.074, -0.713] |
| **`track2_winner` (featured compact)** | track_winner (`track2_formal_022`) | 9.813 | **10.443** | 57.209 | -1.097 | [-1.570, -0.562] |
| `track3_winner` | track_winner (`track3_formal_015`) | 14.673 | **19.426** | 72.688 | +7.886 | [+7.275, +8.625] |
| `baseline_b0` | baseline_b0 (`frozen_baseline_b0_artifact`) | 89.84 (CV) | **89.055** | 132.937 | +77.515 | [+76.371, +78.677] |

**Parameter count, non-redundant state size, and measured prediction wall time:**

| Model | Learned weights / parameters | Non-redundant state size (precision) | Predict wall: test / val / total | Test MAE (meV) | Test RMSE (meV) |
|---|---|---|---|---:|---:|
| Public SchNet target | **455,909 NN weights** | 1.89 MB file (FP32 weights; 1.82 MB tensors) | — (precomputed) | 11.540 | 30.068 |
| **Track 2 (featured)** | **170,000 linear weights** | **1.98 MB** (FP64 weights 1.36 MB + compact indices & meta) | 61.7&nbsp;/&nbsp;11.5&nbsp;/&nbsp;73.2&nbsp;s | 10.443 | 57.209 |
| Track 1 (CV primary) | 63,555 coeffs + **57k prototypes** | 543.05 MB (FP64 prototype descriptors & PCA matrices) | 74.1&nbsp;/&nbsp;28.0&nbsp;/&nbsp;102.1&nbsp;s | 10.074 | 68.797 |
| Track 3 | 20,000 coeffs + **landmark dict** | 624.48 MB (FP64 landmark dictionaries & features) | 153.4&nbsp;/&nbsp;65.1&nbsp;/&nbsp;218.5&nbsp;s | 19.426 | 72.688 |
| Baseline B0 | 24k landmarks (KRR) | 137.09 MB (FP64 BoB landmarks) | 41.2&nbsp;/&nbsp;15.7&nbsp;/&nbsp;57.0&nbsp;s | 89.055 | 132.937 |

*Size accounting note*: "Non-redundant state size" excludes dense `-1`-padded `int64` column-lookup maps that inflate raw `.npz` containers. For Track 2, replacing those maps (13.16 MB uncompressed) with equivalent sorted `int32` selected-column index lists and deduplicated shared torsion maps reconstructs every original map bit-for-bit, giving **1,984,292 bytes = 1.98 MB** (1.89 MiB) of non-redundant arrays with unchanged FP64 weights (1.36 MB); raw uncompressed `model.npz` on disk is 14.54 MB. Other rows' `.npz` files are already non-redundant state (stored precision noted; sizes in decimal MB). Wall times are `predict.py` subprocess walls measured on the evaluation CPU (dual Xeon E5-2696 v4, 16 threads pinned to 16 physical cores of NUMA node 0).
Compact drop-in download for Track 2: [track2_winner_model_compact.npz](https://github.com/JGong-CatenaryGong/beating-schnet-without-neural-nets/releases/download/v1.0.3/track2_winner_model_compact.npz) (1.69 MB, 1,685,678 B; SHA-256 7fcd38f9a7c7074c6c911117fb8f725fede5b6568e40a27d7b3a7b2f94a258bd) is np.savez_compressed on the unchanged FP64 arrays, giving bit-identical arrays and predict.py outputs (diff = 0.0). Rename to model.npz in models/track2_winner/artifact/ for direct inference; use original uncompressed track2_winner_model.npz for strict file-byte checks in evaluate_snapshot.py.
<!-- RESULTS_TABLE_END -->

<!-- PARETO_SECTION_START -->
## Pareto Perspective: Parameter Efficiency and Training Barrier

<table>
  <tr>
    <td width="50%"><img src="docs/figures/pareto_parameter_mae.png" alt="Parameter count vs. locked-test MAE" width="100%"></td>
    <td width="50%"><img src="docs/figures/pareto_training_mae.png" alt="Single-model training wall time vs. locked-test MAE" width="100%"></td>
  </tr>
</table>

- **Parameter efficiency (Panel A)**: On the locked test set (`test_idx`, N = 23,380), our featured Track 2 pure linear model achieves **10.443 meV MAE with 170,000 learned weights (0.17M)** — **2.68× fewer parameters** than classic SchNet (**455,909 weights, 0.456M**) while achieving significantly lower MAE (**11.540 meV** SchNet; paired difference **−1.097 meV**, 95% CI **[−1.570, −0.562] meV**). The dashed blue curve is the combined non-dominated parametric frontier computed over both measured and literature parametric points (open markers = literature on different test splits). Kernel models lack a single fixed parameter vector, so Track 1 (with 57k stored prototypes) and Wigner Kernels (full-KRR retaining/querying training environments) are drawn as explicitly labeled MAE reference lines rather than given artificial parameter counts.
- **Scope vs. SOTA**: Modern high-parameter neural models (GotenNet-L 18.3M params, `U0` ~3.37 meV; TensorNet 4.0M, ~3.9 meV) and non-neural full-KRR Wigner Kernels (~4.2 meV) achieve higher absolute accuracy. We do **not** claim QM9 SOTA accuracy; our point is a distinct trade-off on the **parameter-efficiency frontier** (sub-0.2M fixed linear weights, no prototypes needed at inference).
- **Training resource barrier (Panel B)**: Y is the **test MAE of each full-train artifact** (`--seed 0`, all 97,703 training labels). Track 2 refits on CPU (32 threads assigned on build host) in **~10.8 minutes** (10 members fitted, below its 820 s soft budget) via closed-form Ridge / few-step Huber-IRLS, compared with A100 multi-day non-convex training in literature (GotenNet Table 8 mean ± min–max error bars). Since the public SchNet checkpoint's training wall time was not published, it is shown as its measured test-MAE line (11.54 meV) rather than an estimated X coordinate. Cross-hardware wall times compare **training resource barriers** (CPU-only vs multi-day GPU access), not hardware-normalized speedup.

Exact coordinates, literature table citations, and a one-command reproduction script are provided in [`docs/figures/pareto_sources.json`](docs/figures/pareto_sources.json) and [`scripts/make_pareto_figures.py`](scripts/make_pareto_figures.py) (`python scripts/make_pareto_figures.py`).
<!-- PARETO_SECTION_END -->

### Literature context (cross-split reference only — not paired test claims)

Our pre-declared target is **classic SchNet** (`qm9_energy_U0`, cutoff 10 Å, 128 features, 6 interactions). Modern QM9 `U0` models trained on ~110k labels from scratch achieve far lower absolute errors (pure-geometry neural SOTA GotenNet-L **~3.37 meV**; non-neural Wigner Kernels **~4.2 meV**; FCHL19 KRR **~10.84 meV** at 75k labels). We explicitly **do not** claim to beat modern QM9 SOTA in absolute MAE; our claim is about what autonomous non-neural program search achieves under a strict non-neural information budget.

---

## The Three Non-Neural Model Families Found by HL

1. **Track 1 — Sparse additive local atomic RBF kernel + multi-view non-local global kernels (`9.375 meV` CV)**
   - Tight-cutoff (`3.2 Å`) 2-body and 3-body atomic environment descriptors, PCA-compressed (`64 + 1024` PCs), Gaussian atomic kernel summed over `M = 57k` inducing environments (Nyström / subset-of-regressors KRR, `dsyrk` Gram accumulation, LU solve with residual-norm guard).
   - Key breakthrough after plateauing around 10.12 meV: **parallel non-local global RBF kernel views** on molecular pair-distance (`Gp`), angle (`Ga`), and torsion (`Gt`) fingerprints, jointly solved via **exact block Schur complement**. Adding these global views from `formal_010` to `014` lowered CV MAE monotonically from `10.120` to `9.375` meV without increasing local inducing count.
2. **Track 2 — Cross-paired linear multi-torsion basis ensemble (`9.813 meV` CV)**
   - Pure linear combination of spherical-harmonic power-spectrum (ACE-style) bases plus **many-body torsion basis families** (bond-order-resolved torsions, improper/out-of-plane Gram-determinant bases, outer-shell torsions), with **BFS ring-topology typing** (ring-internal vs acyclic torsions split by ring size) that the agent introduced to model conjugated/ring strain differences.
   - Trained by closed-form Cholesky Ridge + Huber-IRLS and residual bounding (`[min(res)-0.5, max(res)+0.5]` eV) to prevent catastrophic outlier extrapolation (early `formal_001` without bounding had a −21.95 eV outlier error and 82.8 meV CV RMSE; `formal_022` has 24.0 meV CV RMSE).
   - 10 linear ensemble members with trimmed-mean aggregation: **170,000 weights total** (1.36 MB FP64).
3. **Track 3 — Broad dual-kernel atomic features with Huber-IRLS and self-debugging (`14.673 meV` CV)**
   - Gaussian + Matérn local kernels with exact-FPS landmarks and reallocation; Huber-IRLS regression to handle high-error ionic/tail molecules.
   - Notable HL process episode: submissions `006–010` plateaued around 18.45 meV because, unbeknownst to the agent, a Matérn argument truncation reduced the Matérn term to **constant 1**. The agent later audited its own `model_lib.py`, identified the constant-truncation bug, fixed the kernel formula in `formal_011` (CV dropped `18.45 -> 16.32 meV`), and reached `14.67 meV` by `015`. This bug and its discovery are preserved verbatim in `lineage/` and `lineage/journals/track3_JOURNAL.md`.

---

## LLM Search Budget & Cost (Kimi K3.2 Flash)

All formal HL subagents ran on **`k3.2-flash`** (`kimi-coding` provider). Token counts below are parsed from session logs and **truncated at exact formal submission completion timestamps** (tokens spent afterward on later candidates excluded, even within the same session):

| Metric | Track 1 (through `014`) | Track 2 (through `022`) | Track 3 (through `016`) |
|---|---:|---:|---:|
| Formal submissions (`ok` / timeout) | 14 (13 / 1) | 22 (21 / 1) | 16 (15 / 1) |
| Relay subagent sessions (incl. truncated) | 3 | 5 | 4 |
| LLM steps (`assistant/message`) | 368 | 525 | 437 |
| Non-cached input + output tokens | **1,766,275** | **2,349,259** | **2,459,511** |
| Cache-read input tokens | 79,490,314 | 97,053,694 | 82,591,446 |
| Nominal total tokens (incl. cache) | 81,256,589 | 99,402,953 | 85,050,957 |
| Best formal CV MAE in window (meV) | 9.375 | 9.813 | 14.673 |

Summed across all three tracks: **6.58M non-cached input + output tokens** (**265.71M** nominal tokens including cache reads). Most of the ~22.9–24.5 hour wall-clock span per track was spent waiting for outer Python 5-fold CV runs (12.2–12.8 h cumulative training subprocess wall per track, consuming **zero** LLM tokens). Full cost accounting — including separately listed shared Lead orchestration (~60.4–62.6M nominal tokens, counted once) and pilot sessions (17.18M nominal tokens) — is in [`docs/TECHNICAL_REPORT.md`](docs/TECHNICAL_REPORT.md) §5.4 and [`docs/formal_agent_cost_stats.json`](docs/formal_agent_cost_stats.json).

---

## Isolation, Leakage Prevention, and Pre-Registration

- **Data partitions**: QM9 characterized molecules (`130,831` total) partitioned using SchNetPack's **official** `split.npz` indices (inside `trained_schnet_models.zip`): `train` 97,703, `val` 9,748, `test` 23,380. Original QM9 sequential IDs are hidden from HL.
- **Two-layer encryption**: `val_idx` and `test_idx` geometries, labels, and precomputed target SchNet predictions were sealed in `eval_bundle.enc` (AES-256-GCM, AAD `route-b-eval-bundle-v1`, sha256 `34c17b44c9d038c36d5a67dea09e801f5d2c16da569284a4cc89bd470647297f`). Decryption keys were handed to the human custodian off-machine and deleted from the search machine (`key_handover/` removed) **before formal HL began**.
- **Outer-CV harness holds labels**: HL agents call `scripts/run_hl_submission.py` (or formal submissions are run by it). Candidate `predict.py` receives geometry-only `z_flat`, `pos_flat`, `offsets` (`predict.py` never sees validation labels). Feedback JSON returns only aggregate CV MAE/RMSE, fold MAEs, timing/memory, and pass/fail invariance flags — see any `feedback_*.json` summary in `lineage/runs/<sid>/run_record.json`.
- **Guarded execution**: `scripts/hl_guard_runner.py` enforces CPU/memory/wall-time limits, process affinity, filesystem/network audit hooks (`sys.addaudithook` blocking protected paths and socket connections), and forbids subprocess spawning from candidate code. `scripts/verify_nonnn_audit.py` performs static AST checks against neural frameworks (`torch`, `schnetpack`, `tensorflow`, `sklearn.neural_network`), pickle loading, and network imports.
- **Pre-committed evaluator and model hashes**: `evaluate_snapshot.py`, `fill_report.py`, `snapshot_manifest.json` (containing `model.npz` SHA-256s of all full-train refits and per-file `.py` SHA-256s) are committed **before** test unblinding.

---

## Quick Start

### 1. Offline lineage & code-hash audit (seconds, no heavy dependencies)

```bash
python3 tools/verify_lineage.py
```
This recomputes the archived code bundle SHA-256 for every formal submission in `lineage/submissions.jsonl` and checks them against the recorded `code_sha256` values, and verifies that `models/` frozen code matches lineage.

### 2. Environment for non-neural models

Python 3.11 or 3.12, **no PyTorch needed**:
```bash
python3 -m venv .venv-nonnn
source .venv-nonnn/bin/activate
pip install -r requirements.txt
# Or install the exact full lock used during HL search (includes scikit-learn, ase, matplotlib):
# pip install -r requirements-nonnn-lock.txt
```

### Python / NumPy Version and OpenBLAS Requirements (Read This Before Running Inference!)

**Verified Python and package versions.** All pre-unblinding refits and packaged smoke tests ran on **CPython 3.12.16** with the exact PyPI wheel versions pinned in `requirements.txt`:
- `numpy==2.5.5`
- `scipy==1.18.1`
- `numba==0.68.1`
- `threadpoolctl==3.8.0`
- `cryptography==51.0.1`

Python **3.11 or 3.12 is recommended** (use a clean virtual environment via `python3 -m venv .venv` and `pip install -r requirements.txt`; if exact pins are unavailable on another platform, `pip install "numpy>=2.0,<3" scipy numba threadpoolctl cryptography` is an acceptable fallback).

**Why you must NOT run this directly with OS-packaged `python-numpy` (critical).** Distribution-packaged NumPy builds (e.g. Arch Linux `/usr/lib/python3.14/site-packages/numpy` or apt `python3-numpy` linked to system `/usr/lib/libblas.so.3`) frequently link **netlib reference BLAS**, not OpenBLAS. You can recognize this by `np.show_config()` reporting `"blas": {"name": "cblas", "openblas configuration": "unknown"}` and C stacks showing `/usr/lib/libblas.so.3` `dgemm_`. Reference BLAS `dgemm` is a **single-threaded, non-SIMD scalar loop (~1 GFLOP/s vs hundreds of GFLOP/s on OpenBLAS — a 100–300x slowdown)**. On Track 1's kernel projection (`Xe @ CT[e]`, ~57k landmarks), reference BLAS can make a single model run for **many hours at 1 CPU core at 100%** (which on a 72-thread dual-Xeon machine looks like ~1% total CPU and ~0% swap, masquerading as a deadlock!). PyPI official NumPy/SciPy wheels **bundle multithreaded OpenBLAS** (`numpy.libs/libscipy_openblas...so`) and completely bypass `/usr/lib/libblas.so.3`.

**Mandatory 5-second OpenBLAS verification (run inside your venv before evaluating):**
```bash
python -c "import numpy; from threadpoolctl import threadpool_info; print(threadpool_info())"
```
The output **must** show `'internal_api': 'openblas'` with `filepath` pointing to `.../site-packages/numpy.libs/libscipy_openblas...so` (or `'mkl'`). If it points to `/usr/lib/libblas.so.3` or `'internal_api': 'blas'`, reinstall NumPy from PyPI wheels in a fresh venv — do not proceed to full inference.

**Dual-socket / NUMA tip (e.g., dual Xeon E5-2696 v4):** Pinning the process to physical cores of a single socket avoids cross-socket QPI memory traffic on the large kernel feature matrices. On a system where `lscpu` shows `NUMA node0 CPU(s): 0-21,44-65`, running `taskset -c 0-15 python evaluate_snapshot.py --key-file /path/to/EVAL_KEY.hex --output-dir results_test --threads 16` keeps all 16 threads on 16 physical cores of socket 0 (avoiding SMT siblings 44–65).

### 3. Refit the frozen models from public training data

We do not commit multi-hundred-MB `model.npz` binaries to git (GitHub's 100 MiB file limit). You have two options:

**Option A — Download pre-fitted frozen artifacts from GitHub Release (available now):**
From the [v1.0.3 Release](https://github.com/JGong-CatenaryGong/beating-schnet-without-neural-nets/releases/tag/v1.0.3), download the attached files and place them into `models/<name>/artifact/model.npz` (create `artifact/` if absent): `track2_winner_model.npz` → `models/track2_winner/artifact/model.npz`, `track1_winner_model.npz` → `models/track1_winner/artifact/model.npz`, `track3_winner_model.npz` → `models/track3_winner/artifact/model.npz`, `baseline_b0_model.npz` → `models/baseline_b0/artifact/model.npz`. Verify their SHA-256 against `snapshot_manifest.json` (checked automatically by `evaluate_snapshot.py`). Also available on the Release: `train_molecules.npz` (training pack) and `eval_bundle.enc` (encrypted evaluation bundle ciphertext) plus `RELEASE_ASSETS_SHA256SUMS.txt`.

**Lightweight drop-in compact Track 2 model (1.69 MB)**: download [track2_winner_model_compact.npz](https://github.com/JGong-CatenaryGong/beating-schnet-without-neural-nets/releases/download/v1.0.3/track2_winner_model_compact.npz) (SHA-256 7fcd38f9a7c7074c6c911117fb8f725fede5b6568e40a27d7b3a7b2f94a258bd) and place it at `models/track2_winner/artifact/model.npz`. It is the exact original FP64 arrays saved in lossless zlib `.npz` form: the frozen `predict.py` loads it natively with no code changes and gives **identical predictions (max diff = 0.0 eV)**. Use the original uncompressed `track2_winner_model.npz` if you want `evaluate_snapshot.py` strict container-file SHA-256 check against `snapshot_manifest.json` to pass.

**Option B — Rebuild from scratch on the full 97,703 training set (~10–24 min CPU per HL model):**
You need `train_molecules.npz` (97,703 labeled training molecules, sha256 `613ace93...`):
- Download it from the Release assets into `data/train_molecules.npz`, **or** generate it from public QM9 + official SchNet split yourself:
  1. Run `python tools/download_schnet_target.py` to fetch `trained_schnet_models.zip` (contains official `split.npz` and `best_model`).
  2. Build the QM9 ASE database (`scripts/00_prepare_qm9.py` uses public DeepChem QM9 `gdb9.sdf` + PyG cross-check and SchNetPack's ASE writer — run this step in the `schnetpack` environment described in `environments/schnetpack/requirements-lock.txt`; see script header for exact QM9 mirror URLs and rationale in `docs/deviations_from_official.md`).
  3. Run `scripts/01_export_fixed_splits.py` (with `schnetpack` env) to produce `search/shared_data/train_molecules.npz` and an encrypted bundle.

Then refit:
```bash
python refit_all.py --train-data data/train_molecules.npz --threads 32
```
Each `model.npz` is written to `models/<name>/artifact/model.npz`. On the same CPU/BLAS stack refits are byte-identical (`expected_pre_unblinding_sha256` in `MODEL_INFO.json`); across different CPUs/BLAS thread reductions tiny floating-point differences may occur.

### 4. Run predictions on geometry-only inputs

Each model exposes the standard CLI:
```bash
python models/track2_winner/predict.py   --artifact models/track2_winner/artifact   --input my_geometry_only.npz   --output preds.npy
```
`my_geometry_only.npz` contains `z_flat` (int), `pos_flat` (N×3 float Å), and `offsets` (int64 molecule atom offsets).

### 5. One-shot locked test (custodian protocol — on a separate machine)

`evaluate_snapshot.py` in this repository is the **exact** script that was frozen before unblinding. It requires `eval_bundle.enc` (encrypted with custodian `EVAL_KEY`, sha256 `34c17b44c9d038c36d5a67dea09e801f5d2c16da569284a4cc89bd470647297f`) and model `artifact/model.npz` files whose hashes match `snapshot_manifest.json`:

```bash
python evaluate_snapshot.py --key-file /path/to/EVAL_KEY.hex --output-dir results_test --threads 32
python fill_report.py --results results_test/snapshot_test_results.json --out docs/TECHNICAL_REPORT.md
```
To fold verified aggregate metrics (no test labels) back into this README:
```bash
python tools/update_readme_with_results.py results_test/snapshot_test_results.json
```

> **Key-custody policy:** To prevent any plaintext test leakage back into ongoing HL agents on the host machine, `EVAL_KEY` is **not** published while HL search is running. Once HL search on the host has ended, `EVAL_KEY` may be released publicly (with an immutable Release tag) so anyone can reproduce our test MAE and bootstrap intervals bit-for-bit from `eval_bundle.enc`.

---

<!-- REPRO_SECTION_START -->
## Reproducing Locked-Test Metrics Without Publishing `EVAL_KEY` (During Ongoing HL)

`EVAL_KEY` is intentionally **not** in this repository while formal HL search on the host machine continues: publishing it would expose per-molecule test labels and residuals (far richer signal than aggregate MAE) that could leak back into ongoing search. However, **the evaluation data itself is public** — test/val membership comes from SchNet's official public `split.npz` inside `trained_schnet_models.zip` filtered to QM9's 130,831 characterized molecules (public `uncharacterized_1based.txt`), and geometries/labels come from public QM9 (`gdb9.sdf` and `gdb9.sdf.csv`). Encryption only guarded the labels from host-side agents; it did not add any secret randomness to the split or labels.

We therefore provide **key-free deterministic verification** in [`tools/reproduce_test_from_public_qm9.py`](tools/reproduce_test_from_public_qm9.py) (pure Python standard library + NumPy only — **no torch, no schnetpack, no AES key required**, and test labels are **never written to disk**):

1. **Bit-exact self-proof before touching test labels**: the script reconstructs the training arrays from public sources with the identical parser and requires `np.array_equal == True` on **all 8 arrays** of the frozen `train_molecules.npz` (SHA-256 `613ace93620ce3da703916778986fce271f8d400fef101bf916d2e98e9e9af35`, authenticated-bound inside `eval_bundle.enc` `meta_json`). Since the encryption bundle is SHA-256 pinned (`34c17b44...`) and was built by the same deterministic code path, passing this proves reconstructed test labels are bit-identical to the sealed labels. This check has been run on the exact shipped script (`--train-only-self-check` passes all 8 `np.array_equal` checks).
2. **Safe audit mode (never materializes any test coordinates or labels)**, runnable on any machine including a search host:
   ```bash
   python tools/reproduce_test_from_public_qm9.py --train-only-self-check
   ```
3. **Full locked-test verification on a non-search machine (e.g. with saved prediction `.npy` arrays from `evaluate_snapshot.py`)**:
   ```bash
   # Requires results_test/predictions/ containing *_test_pred.npy and public_schnet_test_pred_ev.npy
   # Downloads public QM9 (45 MB) + SchNet zip (28 MB) + train pack (47 MB) to verify hashes, unless paths passed via flags
   python tools/reproduce_test_from_public_qm9.py --pred-dir /path/to/results_test/predictions --cache-dir /tmp/hl_public_cache --keep-cache
   ```
   It recomputes all model test MAE/RMSE, target MAE, and the 10,000-repeat paired bootstrap CIs from public QM9 labels held only in memory and asserts agreement with published `docs/snapshot_test_results.json` within `1e-12` eV. Omit `--pred-dir` (after placing model weights into `models/<name>/artifact/model.npz`, e.g. the 1.69 MB compact Track 2 file renamed to `model.npz`) to run the models' `predict.py` directly.

**Direct `EVAL_KEY` one-command path (after HL search has stopped)**: once formal HL on the build host has fully terminated, the custodian can publish the 65-byte `EVAL_KEY.hex` **directly as a GitHub Release asset from an off-host machine** (it should never be copied back onto the host while HL agents run). Anyone can then run `python evaluate_snapshot.py --key-file EVAL_KEY.hex --output-dir results_test` on the Release's `eval_bundle.enc` and original uncompressed model weights; AES-256-GCM authenticated decryption plus the pinned bundle SHA-256 self-verify correctness.
<!-- REPRO_SECTION_END -->

## Repository Map

- `models/` — frozen `train.py`/`predict.py` code and `MODEL_INFO.json` hashes for Track 1/2/3 winners, B0 (portable BoB+Nyström KRR), and B1 (FCHL source; host-bound wrapper notes included).
- `prompts/` — verbatim `TASK_SPEC.md`, `DATA_API.md`, and `example_baseline/` given to HL subagents (in Chinese, as used).
- `lineage/` — `submissions.jsonl` filtered to the exact snapshot cutoff, `snapshots/<id>/` archived code for formal submissions, `runs/<id>/run_record.json` and audit/invariance reports, and `journals/` with per-submission agent research notes.
- `scripts/`, `src/`, `configs/`, `data_manifest/` — complete outer-CV harness (`run_hl_submission.py`), sandbox guard (`hl_guard_runner.py`), non-neural static audit (`verify_nonnn_audit.py`), dataset preparation and encryption scripts, baseline trainers, and frozen `split_manifest.json` + protocol YAML configs.
- `evaluate_snapshot.py`, `refit_all.py`, `fill_report.py` — portable off-machine test, refit, and report-generation scripts.
- `docs/` — technical report (`TECHNICAL_REPORT.md`), search trajectory data/figure, exact token cost statistics, baseline gate reports (`g2_baselines_report.md`), pilot report, and documented protocol deviations (`deviations_from_official.md`).

## Citation

Please cite using GitHub's **Cite this repository** button (`CITATION.cff`) or:
```bibtex
@misc{hl_qm9_2026,
  title = {Beating Classic SchNet Without Neural Networks: Autonomous Program Search (Heuristic Learning) on QM9 U0},
  author = {Junyi Gong},
  year = {2026},
  howpublished = {\url{https://github.com/JGong-CatenaryGong/beating-schnet-without-neural-nets}},
}
```

## Acknowledgements

This project was inspired by **Jiayi Weng's** *Beating Neural Nets with Code* ([blog post](https://trinkle23897.github.io/beating-neural-nets/), [GitHub repository](https://github.com/Trinkle23897/beating-neural-nets)), which showed that coding agents—by reasoning about data and refining code—can discover non-neural programs that compete with trained neural networks. We also acknowledge Wu, Wang, Wei, and Mireshghallah's parallel demonstration, [*Coding Agents Are Capable Generative Models*](https://github.com/a-little-hoof/beating-neural-nets-in-generation) ([blog](https://nicholas0228.github.io/blog/coding-agents/)), whose open reporting of non-SOTA baselines, anti-shortcut checks, and ablation structure helped inform how we presented our own evaluation and analysis.

While inspired by these works, our artifacts and protocol were authored independently: our task specification ([`prompts/TASK_SPEC.md`](prompts/TASK_SPEC.md)) and data API guide ([`prompts/DATA_API.md`](prompts/DATA_API.md)) were written specifically for QM9 `U0` energy prediction under our pre-registered Route B protocol. No prompt templates, skills, or model code from those projects are included or adapted, and all HL subagents worked in isolated sandboxes with network access disabled. Pre-unblinding code/artifact hashes and one-shot locked-test isolation were used to keep ongoing search feedback independent of the test partition.

QM9 is due to Ramakrishnan et al. (2014); the public SchNet checkpoint (`best_model`) and native `split.npz` are by Schütt et al. / SchNetPack (`https://www.quantum-machine.org/datasets/trained_schnet_models.zip`).

## License


**License — MIT + No Capture License (`MITNC-1.1`, SPDX `LicenseRef-MITNC-1.1`):** All original code, model `train.py`/`predict.py` source snapshots, prompts/journal logs, reports, and documentation authored for this project are released under the [MITNC-1.1](https://github.com/the-shop/mitnc/blob/v1.1/LICENSE) license (full verbatim text in `LICENSE`). `NC` stands for **No Capture**, **not** NonCommercial: MIT-style use, modification, redistribution, and commercial use remain free for everyone except an `Excluded Party` as strictly defined in `LICENSE` Section 2(a) (entities whose Controlled Group trains on public third-party works and meets the defined asymmetric research-restriction or asymmetric VIP-gating conduct triggers). All text-and-data-mining rights are reserved (EU Directive 2019/790 Art. 4(3) and equivalents). Independent non-Excluded users may freely use AI coding/assistant services on their own behalf under `LICENSE` Section 2(d). This is a **source-available license (not OSI-approved open source)**; GitHub displays it as `Other`. Third-party software, libraries, datasets, and pre-trained weights referenced or downloaded (QM9 dataset, public SchNet checkpoint, SchNetPack, NumPy/SciPy/Numba, `qml`, etc.) remain governed by their own upstream licenses; `MITNC-1.1` applies only to original works owned by the copyright holder.
