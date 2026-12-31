# QM9 Non-Neural Heuristic Learning vs Public Classic SchNet — Final One-Shot Test Report

**Unsealed & evaluated**: 2026-12-31 (user executed `scripts/06_evaluate_frozen.py` with external `EVAL_KEY`, followed by independent recomputation `scripts/07_verify_results.py`).
**Freeze anchor**: `FINAL_FROZEN_MANIFEST.json` committed in git commit `9cbc7ea` and tag `stage5-frozen-pre-unseal` at `2026-12-31T13:32:18+08:00`, **before** any test decryption or any test metric computation.
**Independent verification**: `07_verify_results.py` recomputed all MAE, RMSE and 10,000-repetition paired bootstrap CIs from saved per-molecule predictions with **max MAE discrepancy = 0.00e+00**.

---

## 1. Headline result (pre-specified primary comparison)

- **Pre-specified primary submission**: `track2_formal_040_seed0` (`track2_winner`, fresh-refit on all 97,703 train labels, seed 0).
- **Primary success criterion (frozen)**: primary test MAE < public SchNet test MAE **AND** paired bootstrap 95% CI upper bound of `(MAE_primary − MAE_target)` < 0.
- **Result: PASS.**

| Model | Role | Test MAE (meV) | Test RMSE (meV) | Median AE (meV) | MAE diff vs SchNet (meV) & 95% paired CI | Verdict vs SchNet MAE |
|---|---|---:|---:|---:|---|---|
| **Public classic SchNet** (`qm9_energy_U0`, cutoff 10 Å, 128 features, 6 interactions) | Sealed target | **11.540** (RMSE 30.068) | **30.068** | 7.49 | 0 (reference) | — |
| **`track2_formal_040_seed0`** (pure linear many-body/walk basis, deterministic) | **Pre-specified primary** | **9.216** | 61.177 | **5.13** | **−2.324 [−2.821, −1.741]** | **Beats SchNet (significant)** |
| `track1_formal_040_seed0` | Runner-up track winner | 9.231 | 57.289 | 5.44 | −2.309 [−2.761, −1.778] | Beats SchNet MAE (significant) |
| `track1_formal_040_seed1` | Runner-up (best test MAE of track1) | 9.220 | 57.587 | 5.43 | −2.320 [−2.763, −1.791] | Beats SchNet MAE (significant) |
| `track1_formal_040_seed2` | Runner-up | 9.348 | 57.147 | 5.56 | −2.192 [−2.633, −1.671] | Beats SchNet MAE (significant) |
| `track3_formal_040_seed0` | Third track winner | 12.331 | 62.002 | 7.08 | **+0.791 [+0.272, +1.399]** | **Does NOT beat SchNet** |
| `track3_formal_040_seed1/2` | Track3 other seeds | 12.495 / 12.382 | 69.188 / 62.387 | 7.15 / 7.13 | [+0.370, +1.657] / [+0.334, +1.450] | Does not beat SchNet |
| **Baseline B0** (BoB + Nyström Laplacian KRR, M=24k) | Fixed baseline | 89.055 | 132.937 | 65.81 | +77.515 [+76.371, +78.677] | Loses to SchNet; beaten by HL |
| **Baseline B1** (FCHL global kernel Nyström KRR, M=2k) | Fixed baseline | 56.527 | 100.332 | 41.34 | +44.987 [+44.129, +45.929] | Loses to SchNet; beaten by HL |

**Note on seed entries for `track2` (deterministic estimator — not three independent seed trials):**
The primary model `track2` is a **fully deterministic algorithm** (fixed closed-form geometric/topological basis features + convex linear Ridge / Huber-IRLS solve). Its code parses the required `--seed` interface argument (`train.py` line 219) but **never reads it anywhere**, and contains no random number generation (`np.random`/`rng`/`shuffle`/`choice` do not appear anywhere in its source). Our pre-declared Stage 5 refit protocol uniformly required fresh refits at seeds `0, 1, 2` for all three tracks, which is why `FINAL_FROZEN_MANIFEST.json` and the raw `final_metrics.json` contain entries `track2_formal_040_seed0/1/2`. All three refits produced **byte-identical** `artifact/model.npz` files (SHA-256 `9a56e02536ddb159f3109d731df0e839a9a31610f3e466fde3c54a8843fd1496` for all three) and bit-identical test predictions (`max |pred_i − pred_j| = 0.0 meV`). They are therefore reported **once** above as the single deterministic model result, rather than listed as three separate seed runs. (Raw evaluator outputs are preserved unmodified for audit.) For genuine seed-sensitivity checks, see stochastic `track1` (kernel landmarks sampled from `--seed`) and `track3` (FPS pool sampling/projection from `--seed`), both reported across their three actual seeds below.

External `val` (9,748 molecules; sealed during search, reported alongside test):
- Public SchNet val MAE = **11.182 meV** (matches pre-computed checkpoint check 11.1822 meV exactly).
- Primary (`track2_formal_040_seed0`) val MAE = **8.513 meV** (RMSE 24.228 meV); track1 val MAE = **8.306–8.603 meV**; track3 val MAE = **11.480–11.679 meV**.

Descriptive (post-hoc) note on track1 vs primary: on test MAE, `track1_seed1` (9.220) and primary (9.216) are statistically indistinguishable (pairwise diff `track1_s1 − primary_s0` = +0.0035 meV, 95% CI [−0.29, +0.28] meV). **Primary conclusion remains bound to `track2_formal_040_seed0`** per the frozen selection rule (lowest formal CV MAE: 8.500 vs 8.859 meV). Two of the three independently evolved track winners (`track1`, `track2`) beat SchNet on test MAE; `track3` does not.

---

## 2. Important caveat: RMSE and extreme tail errors

**Primary wins on MAE and on all median-to-99th-percentile error quantiles, but loses on test RMSE** (61.18 vs 30.07 meV; paired RMSE diff +31.11 meV, 95% CI [+9.77, +48.00] meV). This is **not** a uniform degradation: it is driven by a tiny number of extreme extrapolation outliers.

Error quantiles on test (meV):

| Metric | Primary (`track2_s0`) | SchNet | Interpretation |
|---|---:|---:|---|
| Median (p50) AE | **5.13** | 7.49 | Primary better on typical molecule |
| p90 AE | **16.74** | 23.77 | Primary better |
| p95 AE | **22.96** | 32.41 | Primary better |
| p99 AE | **46.10** | 59.84 | Primary better |
| p99.9 AE | 315.7 | 170.1 | Primary worse in extreme tail |
| Max AE | **4,952 meV** | 1,846 meV | A few molecules explode to 3–5 eV |
| Fraction of test molecules where HL beats SchNet pairwise | **61.1%** (primary has smaller AE on 14,277 of 23,380 molecules) | 38.9% | — |
| Top 10 outlier share of primary's total squared error | **90.9%** (top 1 alone = 28.0%) | — | Extreme concentration |

Post-hoc sensitivity analysis (**NOT** the frozen primary result; shown only to illustrate tail concentration): if one excludes the top-k worst primary test molecules (choosing k after seeing errors is biased and therefore these numbers are **illustrative only**, never to be quoted as headline results), RMSE falls from 61.2 meV to 24.4 meV (top-5 removed; SchNet on the same remaining molecules = 22.6 meV) or 18.4 meV (top-10 removed; SchNet = 19.9 meV). On the full 23,380 molecules the primary result stands exactly as measured.

### Root-cause diagnosis of the top outliers (post-unsealing audit against public QM9 source, cross-checked bit-exactly)

We verified test row mapping against public QM9 (`gdb9.sdf.csv` `u0` × `27.211386024367243` matched all 23,380 `test_y_u0_ev` labels with **max diff = 0.0 eV**, and public `split.npz` SHA-256 matched `split_manifest.json`). Findings:

1. **Feature over-extrapolation on specific chemical motifs (top 5 errors, 3.1–5.0 eV)**:
   - Compositions are N/O-rich 9-heavy-atom molecules (`C4N3O2H5`, `C5N3OH3`, `C4N3O2H3`, `C3N4O2H2`, `C6NO2H9`) and **are present in training** (30 to 4,220 training isomers of the same formula).
   - Bond lengths (1.05–1.64 Å) and valences are normal — geometries are not broken.
   - On these 5 molecules, **all four independent predictors over-predict the energy**: primary predicts +5.6 to +6.7 eV above the mean energy of training isomers of the *same* formula, whereas the actual label is only +1.5 to +2.6 eV above that mean. Even SchNet over-predicts by +0.88 to +1.85 eV on these same molecules (vs its 7.5 meV median).
   - Interpretation: specific bonding/topological motifs trigger strong extrapolation in hand-crafted linear/kernel descriptors (and to a smaller degree in SchNet's learned local features). Track1's residual clipping (`[min_train_res−0.5, max_train_res+0.5] eV` on residuals over its local atomic baseline) did not prevent ~4.5 eV deviations on these structures either.
2. **Unseen compositions in training (smaller number of cases)**:
   - Exactly **21 of 23,380 test molecules (0.09%)** have a molecular formula with **0 training molecules** in `train_idx`. Example: **water `H2O`** (`orig0=2`) is in test and has 0 occurrences in train.
   - On that water molecule, primary (`track2`) misses by **+1.88 eV** and SchNet by **−0.59 eV**, whereas local atomic-kernel model `track1` misses by only **+0.085 eV** (local H–O–H environments transfer from hydroxyl-containing molecules, while track2's global formula/basis linear features do not decompose per local environment).
   - Across the 21 zero-formula-in-train test molecules: MAE = primary **143.3 meV**, track1 **58.2 meV**, SchNet **68.5 meV** (contributes 4.4% of primary's total squared error).
   - Across the 95.67% of test molecules with **>50 same-formula molecules in train**: primary MAE = **8.706 meV vs SchNet 11.564 meV** (clear win on the bulk of the dataset).

---

## 3. Chemical subset MAE on test (post-hoc geometry-only groupings)

| 化学子类 | 分子数 | SchNet | 主模型 track2_s0 | track1_s1 | track3_s0 | B1 | B0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 全部测试分子 | 23,380 | 11.540 | **9.216** | 9.220 | 12.331 | 56.527 | 89.055 |
| 仅烃类（C, H） | 815 | 10.438 | **6.918** | 7.975 | 9.291 | 48.169 | 97.376 |
| 含 N | 14,251 | 12.721 | **10.659** | 10.798 | 14.621 | 64.939 | 94.668 |
| 含 O（不含 N） | 8,290 | 9.622 | 6.774 | **6.522** | 8.454 | 42.782 | 78.589 |
| 含 F | 348 | **8.598** | 28.267 | 12.692 | 24.849 | 83.415 | 82.336 |
| ≤8 重原子 | 3,911 | 6.608 | 5.968 | **5.318** | 7.387 | 46.561 | 68.306 |
| 9 重原子 | 19,469 | 12.531 | **9.869** | 10.004 | 13.324 | 58.529 | 93.223 |
| 无环（0 ring） | 2,337 | 11.569 | 11.245 | **10.590** | 14.342 | 52.885 | 69.567 |
| 1 环 | 9,232 | 10.312 | 9.354 | **8.820** | 11.813 | 55.663 | 75.966 |
| 2 环 | 7,183 | 10.466 | **8.020** | 8.224 | 10.981 | 51.023 | 82.459 |
| ≥3 环 | 4,628 | 15.641 | **9.773** | 10.869 | 14.444 | 68.632 | 135.244 |

Notable strength: **polycyclic molecules (≥3 rings)** — primary MAE **9.77 meV vs SchNet 15.64 meV**. Notable weakness: **fluorine-containing molecules** (only 348 test molecules, primary 28.27 meV vs SchNet 8.60 meV — F-specific linear basis imbalance / extrapolation).

---

## 4. Efficiency, size, and cost

- **Model size and inference (32 CPU cores on idle host)**:
  - Primary `track2_formal_040_seed0`: **13.86 MB** model state (pure coefficients, **no prototype molecule storage**); test predict wall **10.6 s** for 23,380 molecules (**~2,200 molecules/s**); full-train refit **433 s** on 97,703 labels.
  - `track1` winner: **~558 MB** model state (57k local atomic kernel prototypes + global views); test predict **~17.2 s** (~1,360 mols/s); refit **~560–604 s**.
  - `track3` winner: **~1.28 GB** model state (41k FPS prototype environments + kernel matrix); test predict **~54.3 s** (~430 mols/s); refit **~934–1,022 s**.
  - Public SchNet target: neural network on GPU/CPU (its test predictions were precomputed on this hardware via SchNetPack).
- **Fixed baselines vs HL**: B0 BoB KRR went from **89.06 meV** test MAE to **9.22 meV**; B1 FCHL Nyström from **56.53 meV** to **9.22 meV** (~6–10× reduction in MAE).
- **Search budget & cost (formal + internal CV)**:
  - All three tracks ran to **40 formal submissions each** (120 formal runs total; early stop never triggered; hard cap 40 reached naturally on all three). Formal CV train wall-time sum per track: track1 **39.1 h**, track2 **27.5 h**, track3 **41.3 h** (each fold capped at 32 CPU cores, 64 GiB RLIMIT_AS).
  - LLM token usage of subagents (pilot + 8 formal batch sessions per track, excluding Lead's shared orchestration window): track1 ~2.37M non-cached input + 1.61M output tokens (~188.9M cache-read tokens), track2 ~3.00M input + 2.02M output (~249.7M cache-read), track3 ~2.57M input + 1.23M output (~138.9M cache-read). Local agent pre-screening CPU work was additional and is not bounded by the 40-submission formal counter (see `docs/formal_cross_track_hint_audit.md` and discussion of HL budgets).

---

## 5. Scope, honesty boundaries, and claims we DO / DO NOT make

1. **Primary claim supported**: On QM9 `energy_U0` with SchNetPack's official `split.npz` (filtered to the 130,831 characterized molecules), an automated coding-agent search (HL) found a **strictly non-neural** model (pure linear basis ensemble, 13.86 MB) that, trained **only** on `train_idx` (97,703 molecules) and selected **only** by internal 5-fold CV MAE, achieves **lower one-shot sealed test MAE (9.216 vs 11.540 meV, paired 95% CI diff [−2.82, −1.74] meV)** than the fixed public classic SchNet checkpoint `qm9_energy_U0` (11.54 meV test MAE). It also beats both our fixed non-neural baselines (BoB KRR 89.1 meV, FCHL-global Nyström KRR 56.5 meV) by an order of magnitude.
2. **Do NOT claim it beats modern neural networks or best non-neural kernels**:
   - The target is the **fixed public classic SchNet checkpoint** (MAE 11.54 meV on this split). Modern equivariant GNNs (later SchNet variants, PaiNN, NequIP, MACE, etc.) achieve substantially lower QM9 U0 MAE (~3–5 meV) than classic SchNet.
   - Literature full-kernel atomic FCHL18/19 KRR at N=75k reports ~0.25 kcal/mol (~10.84 meV) — our 9.22 meV MAE is competitive with that reference number on MAE, but our **B1 baseline is NOT canonical full FCHL KRR**: source audit showed B1 used `qml`'s `get_global_kernels` (Gaussian on summed global FCHL vectors) rather than canonical atomic-decomposition `get_local_kernels` (Eq. 12), and only M=2,000 landmarks. Thus B1's 56.5 meV is a weak Nyström global-kernel baseline and **must not** be presented as "beating full FCHL". (See `docs/b1_kernel_formula_note.md`.)
3. **Test RMSE and tail risk must be disclosed alongside MAE**: HL models here have better typical accuracy (median AE 5.13 meV) but **much worse tail risk (RMSE 57–61 meV vs 30 meV)** driven by ~10 molecules with 3–5 eV errors, plus poor performance on F-containing molecules. A robust deployment model would need tail regularization / uncertainty-aware fallback, which is **future work**, not retrofitted here.
4. **Search independence disclosure**: track1 and track2 benefited from documented cross-track feature suggestions passed by the Lead orchestrator in batch prompts (traceable in session logs and listed in `docs/formal_cross_track_hint_audit.md`); track3's trajectory was free of cross-track feature migration. All formal selection rules and stopping rules (40 formal cap, early stop ≥15 formal + 8 consecutive non-improvements) were fixed before formal search and executed unmodified.
5. **Other documented protocol deviations**: coordinates from public DeepChem `gdb9.sdf` (4-decimal Å) rather than figshare XYZ due to AWS WAF (cross-checked against PyG to 4.76e-7 Å; labels match public `u0` to 0.0 eV in double precision conversion); evaluation performed via local pure-PyTorch SchNet reimplementation of the public checkpoint with `val` MAE verified to 11.1822 meV. See `docs/deviations_from_official.md`.

---

## 6. Reproduction commands (already run by user on 2026-12-31)

```bash
.venvs/nonnn/bin/python scripts/06_evaluate_frozen.py \
  --manifest FINAL_FROZEN_MANIFEST.json \
  --key-file <EVAL_KEY.hex> \
  --output-dir /home/jgong/study/beatschnet/results/final

.venvs/nonnn/bin/python scripts/07_verify_results.py \
  --final-dir results/final \
  --test-labels-npy results/final/predictions/test_y_true_ev.npy
# -> VERIFIED: all MAE/RMSE/paired bootstrap numbers recompute consistently (max MAE diff 0.00e+00).
```

Files in `results/final/`:
- `final_metrics.json` (authoritative frozen-evaluation output of `06`);
- `posthoc_paired_stats.json` (MAE and RMSE paired bootstrap CIs for all 11 entries);
- `chemical_slices_test.json` and `chemical_slices_table.md` (geometry-based chemical subset MAEs);
- `predictions/` (per-molecule predictions for all 11 frozen entries, sealed SchNet reference predictions, and exported `test_y_true_ev.npy` from post-unsealing evaluation).
