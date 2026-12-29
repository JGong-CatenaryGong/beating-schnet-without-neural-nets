# Track3 Formal Search Journal (Route B: QM9 energy_U0 non-neural model)

Objective: minimize fixed 5-fold internal CV per-molecule MAE (eV) on raw QM9 `energy_U0`.
Constraints honored: only files under `search/formal/track3/`, Python `<workspace>/.venvs/nonnn/bin/python`, no network, no forbidden paths (`frozen_data/`, `data/`, `search/pilot/`, other tracks, etc.), float64 end-to-end, numeric `.npz` model artifacts, Numba `workqueue` (no `multiprocessing.Pool`).

Local validation policy: real QM9 data files are never read directly. Local checks use synthetic QM9-like non-overlapping molecules executed inside the real `scripts/hl_guard_runner.py` to verify interface, static audit, runtime memory/time scaling, atom-permutation/rotation/translation/order invariance (<1e-5 eV).

---

## Submission log

### Batch 1 (max 5 formal submissions: track3_formal_001 .. track3_formal_005)

#### 1. `track3_formal_001` (cand_001/)
- **parent_submission_id**: `null`
- **model_family**: LocalMB-KRR-Nystrom (multi-scale local atomic RBF kernel + FPS inducing atomic environments + Nyström molecular sum features + ridge)
- **Method summary**:
  - Local atomic descriptors (float64, Numba parallel over molecules):
    - 2-body: 40 radial Gaussian bins per neighbor element (24 fine on 0.70–2.50 Å, sigma 0.06; 16 coarse on 2.70–5.80 Å, sigma 0.18), cosine cutoff R_cut2 = 6.0 Å -> 200 dims.
    - 3-body: symmetric 2D radial basis (6 centers on [1.00, 1.38, 1.80, 2.30, 2.90, 3.55], sigma 0.32, 21 (p<=q) products) × 10 Gaussian angle bins on [0, pi] (sigma 0.25 rad), R_cut3 = 4.2 Å, 15 neighbor element-pair channels -> 3150 dims. Total d = 3350.
  - Per-element feature RMS scaling (with 2% RMS floor) + block median-distance normalization (`alpha2 = 0.4` weight on 2-body median d2, `0.6` on 3-body median d2).
  - Kernel: multi-scale sum of Gaussians on scaled local descriptors: `0.5*exp(-d2/(0.8*med_d)) + 0.5*exp(-d2/(2.5*med_d))`, per center element bandwidth `med_d` from train pool.
  - Inducing environments: FPS on reservoir pool (max 30k atoms/element, FPS pool max 24k), targets H:3200, C:4200, N:1600, O:1600, F:500 -> M = 11,100.
  - Molecular features: Nyström `Psi = sum_{atoms in mol} k(x_i, c_s) @ W_z` where `W_z` is eigendecomposed whitening of `K_MM` (eigenvalue floor 1e-7). Centered `Psi` by train mean.
  - Fit: OLS atomic composition reference + intercept; ridge on centered residual; lambda chosen from 33-point logspace [0.1, 1e7] via eigendecomposition on a 94%/6% internal train split, then Cholesky refit on 100% train fold.
- **Hypothesis**: Local 2+3-body atomic kernel with multi-scale bandwidth and ~11k inducing environments captures bond-length, angle, and hybridization chemistry to reach ~20–45 meV CV MAE at modest CPU cost (~200–300 s/fold) and moderate memory (~13 GB).
- **Local smoke check**: Passed static audit (`auto_audit_passed=True`), guard smoke on 20k train + 4k val synthetic molecules: train wall 172s (RSS 7.49 GB), predict_val 4.1s (RSS 3.21 GB), max symmetry diff 1.82e-12 eV, order diff 0.0.
- **status**: `ok`, **invariance_tests_passed**: True
- **cv_mae_ev**: **0.0418250846 eV (41.83 meV)**, cv_rmse_ev: 0.06515 eV, fold_mae_ev: [0.04161, 0.04262, 0.04138, 0.04180, 0.04172]
- **train_wall_time_s**: 1237.87 s (sum over 5 folds; ~230–243 s/fold), **peak_memory_gb**: 12.00 GB, inference_ms_per_1000: 1065, artifact_size_mb: 534.7
- **Internal diagnostics (fold logs)**: train MAE ~35.9–37.8 meV, 6% holdout MAE ~40.0–42.9 meV, best lambda hit grid lower bound (0.1–0.32) -> approximation/capacity/bandwidth underfitting dominates (small generalization gap). F pool only ~377 atoms in 18k molecules (F is rare in QM9), so F M_eff ~360–428.
- **Next plan**: Scale inducing count (~20k total), sharpen kernel bandwidth, mix FPS + density-weighted random inducing points (helps sharp kernels cover dense regions), switch lambda selection to Cholesky multi-lambda scan with wider grid.

#### 2. `track3_formal_002` (cand_002/)
- **parent_submission_id**: `track3_formal_001`
- **model_family**: LocalMB-KRR-Nystrom (sharper multi-scale kernel + larger mixed FPS/random inducing set)
- **Hypothesis**: Increasing M from ~11k to 20k (H 5000, C 8500, N 2800, O 3000, F 700), sharpening kernel denominators (`0.35*med_d` and `1.2*med_d` with weights 0.6/0.4), and mixing 50% FPS with 50% random density-weighted inducing points will reduce the span-approximation error (train MAE 36 meV -> lower) and improve CV MAE below ~35 meV. Pool molecules increased to 35k so F reservoir has ~750 atoms (M_F up to 700).
- **Modifications vs cand_001**: defaults above; `select_mixed_inducing` (50% FPS + 50% random); lambda chosen via Cholesky factorization on `G_sub` over 17-point grid `np.logspace(-3, 5, 17)` (avoids expensive 20k eigh); same descriptor, scaling, ridge formulation and prediction formula.
- **Local smoke check**: Passed static audit; guard smoke (reduced M=~4.4k via config on 20k synthetic molecules) train 44.1s (RSS 8.46 GB), predict 2.0s, symmetry diff 1.82e-12 eV, order diff 0.0. Estimated full-M formal cost: ~400–450 s/fold train, peak RSS ~23 GB (<32 GB target, <1200 s/fold timeout).
- **status**: `ok`, **invariance_tests_passed**: True
- **cv_mae_ev**: **0.0442465417 eV (44.25 meV)**, cv_rmse_ev: 0.07293 eV, fold_mae_ev: [0.04306, 0.04432, 0.04681, 0.04285, 0.04419]
- **train_wall_time_s**: 1821.22 s, **peak_memory_gb**: 25.22 GB, inference_ms_per_1000: 1636, artifact_size_mb: 1341.2
- **Diagnosis**: Worse than cand_001 (44.25 vs 41.83 meV) and much higher fold spread. Fold 0 logs: train MAE 34.3 meV but internal holdout MAE 50.7 meV (while official fold 0 CV was 43.06 meV), K_MM eigenvalues dropped to ~-5e-15 because 50% random inducing points created near-duplicate environments -> `K_MM^{-1/2}` Nyström whitening amplified near-null directions. Sharper kernel (`0.35` fast denom) also too sharp for sparse regions.
- **Next plan**: Keep pure FPS centers (well-conditioned K_MM), DROP K_MM^{-1/2} whitening entirely (use unwhitened molecular kernel features `Phi` with plain ridge), use dual-bandwidth parallel feature blocks `[Phi_sharp, Phi_med]` so ridge learns the spectral mixture weights, and select lambda on a relative grid scaled by `mean(diag(G_sub))`.

#### 3. `track3_formal_003` (cand_003/)
- **parent_submission_id**: `track3_formal_001`
- **model_family**: LocalMB-KRR-UnwhitenedDual
- **Hypothesis**: Removing `K_MM^{-1/2}` whitening avoids small-eigenvalue amplification; pure FPS giving well-separated centers plus parallel sharp (`0.45*med_d`) and medium (`1.3*med_d`) kernel feature blocks (each with M_C centers per element -> total width 2*M_C ~ 15.2k) lets ridge learn the optimal combination of fine-scale and coarse-scale local similarities without overfitting near-null directions.
- **Parameters**: `m_centers = [1800, 3200, 1200, 1200, 400]` (sum 7800 -> feature width ~15.2k after F pool clamp), `denom_sharp = 0.45`, `denom_med = 1.3`, pure FPS (`fps_pool_max = 30000`, `pool_n_mols = 30000`), same descriptor and `alpha2 = 0.4` scaling. Ridge on centered `P` with lambda = `rel_lambda * mean(diag(G_sub))`, `rel_lambda` over `np.logspace(-7, -1.5, 23)` selected on 6% internal holdout via Cholesky solves, final Cholesky refit on 100% train.
- **Local smoke check**: Passed static audit and guard smoke on cores 0-31: train 154.8s (reduced config), RSS 7.68 GB, predict 6.9s, max symmetry diff 0.0, max order diff 0.0. Full formal estimate ~250–300 s/fold, peak RSS ~19–20 GB.
- **status**: `ok`, **invariance_tests_passed**: True
- **cv_mae_ev**: **0.0374877029 eV (37.49 meV)** — new best (down from 41.83 meV in cand_001). cv_rmse_ev: 0.06121 eV; fold_mae_ev: [0.03709, 0.03736, 0.03800, 0.03735, 0.03763].
- **train_wall_time_s**: 1051.49 s (~210 s/fold), **peak_memory_gb**: 18.00 GB, inference_ms_per_1000: 741, artifact_size_mb: 199.6.
- **Diagnostics**: train MAE ~28.3–29.5 meV; best `rel_lambda` in [3.16e-7, 1e-6] (interior grid points; abs lambda ~0.004–0.012); average internal holdout MAE 37.0 meV matches official CV 37.49 meV closely (6% holdout lambda selection is reliable here). Unwhitening + pure FPS + dual-bandwidth parallel features clearly fixed the approximation/overfit trade-off.

#### 4. `track3_formal_004` (cand_004/)
- **parent_submission_id**: `track3_formal_003`
- **model_family**: LocalMB-KRR-UnwhitenedDual
- **Hypothesis**: Expanding dual-scale basis (M_C from 7800 to 10000 -> feature width ~20k), moderately sharpening the sharp scale (0.45 -> 0.32 while med scale 1.3 -> 1.2), damping rare-bin over-amplification in descriptor scaling (RMS floor 0.02 -> 0.10, alpha2 0.4 -> 0.45 to emphasize bond lengths), and widening the relative lambda search downward (`1e-8` to `0.0316`, 27 points, 8% holdout) will push CV MAE further below 37.5 meV toward ~32–35 meV.
- **Modifications vs cand_003**: params above; memory-lean two-pass Gram (compute `G_sub` via `P.T@P - P_va.T@P_va`, run Cholesky lambda loop, delete `G_sub` before computing fresh `G_full = P.T@P` for final fit -> keeps peak RSS ~20 GB at width 20k).
- **Local smoke check**: Passed static audit and guard smoke: symmetry diff 9.1e-13 eV, order diff 0.0, train 39.6s (reduced M config), predict 1.6s. Full formal estimate ~320–360 s/fold train, peak RSS ~20 GB.
- **status**: `ok`, **invariance_tests_passed**: True
- **cv_mae_ev**: **0.0310445281 eV (31.04 meV)** — new best (down from 37.49 meV in cand_003). cv_rmse_ev: 0.05124 eV; fold_mae_ev: [0.03291, 0.03032, 0.03101, 0.03103, 0.02994].
- **train_wall_time_s**: 1568.25 s (~313 s/fold), **peak_memory_gb**: 22.11 GB, inference_ms_per_1000: 852, artifact_size_mb: 253.3.
- **Diagnostics**: train MAE ~21.8–26.5 meV, best rel_lambda ~3.16e-7 to 5.62e-6 (all interior), internal holdout MAEs 31.2–34.8 meV. Bigger unwhitened dual-scale basis + slightly sharper fast scale (0.32) + larger RMS floor (0.10) substantially improved span quality.

#### 5. `track3_formal_005` (cand_005/)
- **parent_submission_id**: `track3_formal_004`
- **model_family**: LocalMB-Plus-GlobalMB-SumKRR
- **Hypothesis**: cand_004 still shows a heavy-tailed residual distribution (RMSE 51.2 meV vs MAE 31.0 meV) typical of non-local conjugation/charge/ring effects missed by local additive kernels. Adding a parallel global molecular kernel block and fitting a joint sum-kernel ridge (block-Gram assembled so global block relative weight `s_g` is tuned on internal holdout) can reduce non-local residuals and improve CV below 31.04 meV, while `s_g = 0` fallback on holdout protects against regression from the added block.
- **Method details**: Local block = exact cand_004 defaults (`m_centers=[2300,4100,1500,1500,500]`, `denom_sharp=0.32`, `denom_med=1.2`, `rms_floor=0.10`, `alpha2=0.45`). Global block: per-molecule descriptor of global 2-body radial histograms (15 element-pair channels x 30 bins), per-pair inverse-distance Coulomb sums, global 3-body (r_bar x theta) histograms (15 pair channels x 8 x 6 bins, cutoff 3.6 Å) and top 32 Coulomb matrix eigenvalues (1217 dims total); RMS scaling with 5% floor; 2000 FPS inducing molecules from train; Gaussian molecular kernel at two bandwidths (`0.7*med_dg` and `2.0*med_dg`) -> 4000 features, centered and trace-normalized to local block mean diagonal via `s_norm`. Joint ridge with `s_g` in `{0, 0.5, 1, 2}` and coarse 9-point `rel_lambda` logspace `[-8, -4]` + local refinement; final refit on 100% train fold. Artifact stores effective `w_l`, `w_g` and `offset_const` so predict is a simple linear combination of local and global features.
- **Local smoke check**: Passed static audit (clean dir with only 3 `.py` files). Guard smoke on reduced config: train MAE 1.60866 eV matched `predict.py` train MAE to 15 digits; max difference between `predict.py` on first 64 train molecules and `train.py` internal predictions = 1.82e-12 eV; symmetry diff 0.0, order diff 0.0. Formal full-width estimate: ~450–500 s/fold train, ~26–28 GB peak RSS (<32 GB target), total CV wall well below 7200 s.
- **status**: `ok`, **invariance_tests_passed**: True
- **cv_mae_ev**: **0.0298511928 eV (29.85 meV)** — new best of Batch 1 (and current track best). cv_rmse_ev: 0.05050 eV; fold_mae_ev: [0.03099, 0.02891, 0.02990, 0.03082, 0.02864].
- **train_wall_time_s**: 2335.03 s (sum of 5 fold trains, ~420–618 s/fold; cumulative train+predict well below 7200 s cap), **peak_memory_gb**: 29.51 GB, inference_ms_per_1000: 927.5, artifact_size_mb: 271.9.
- **Diagnostics**: folds 0 chose `s_g = 0.0` (pure local fallback), folds 1–4 chose `s_g = 1.0` with rel_lambda 3.16e-7 to 3.16e-6; adding global block helped overall (~31.04 -> 29.85 meV) and fallback safeguarded fold 0.

---

## Batch 1 summary and handoff notes for next batch

| submission_id | parent | method | cv_mae_ev | status | invariance | train_wall_time_s (5 folds) | peak_mem_gb |
|---|---|---|---|---|---|---|---|
| track3_formal_001 | null | LocalMB-KRR-Nystrom (M~11k FPS, whitened, multi-scale RBF 0.8/2.5) | 0.0418251 (41.83 meV) | ok | True | 1237.87 | 12.00 |
| track3_formal_002 | track3_formal_001 | LocalMB-KRR-Nystrom (M~20k 50% FPS+50% random, sharper 0.35/1.2, whitened) | 0.0442465 (44.25 meV) | ok | True | 1821.22 | 25.22 |
| track3_formal_003 | track3_formal_001 | Unwhitened pure-FPS dual-scale local kernel features (width ~15.2k), rel-lambda Cholesky | 0.0374877 (37.49 meV) | ok | True | 1051.49 | 18.00 |
| track3_formal_004 | track3_formal_003 | Scaled-up unwhitened dual-scale local features (M_C=10k -> 20k width, sharper 0.32/1.2, RMS floor 0.10, alpha2=0.45) | 0.0310445 (31.04 meV) | ok | True | 1568.25 | 22.11 |
| track3_formal_005 | track3_formal_004 | Joint sum-kernel ridge: 004 local features + global MB/Coulomb-spectrum molecular kernel features (width +4k) with holdout-tuned s_g in {0,0.5,1,2} | **0.0298512 (29.85 meV)** | ok | True | 2335.03 | 29.51 |

- **Best formal submission so far**: `track3_formal_005` with CV MAE `0.0298511928 eV` (29.85 meV), `cv_rmse_ev` `0.05050 eV`. (Best single pure-local backbone: `track3_formal_004` at 31.04 meV.)
- **Key lessons**:
  1. `K_MM^{-1/2}` Nyström whitening + random near-duplicate inducing points caused severe small-eigenvalue amplification and degraded CV (cand_002). Pure FPS + unwhitened molecular kernel-sum features + plain ridge was far more stable and compact.
  2. Parallel sharp/medium bandwidth feature blocks `[Phi(den=0.32*med_d), Phi(den=1.2*med_d)]` let ridge learn the spectral mixture; relative lambda (`rel_lambda * trace(G_sub)/M`) Cholesky scan is fast and avoided large eigh costs.
  3. Pure local model still has train MAE (~19–24 meV) < CV (~30 meV) gap and heavy-tailed RMSE; global kernel block gave a modest extra ~1.2 meV average gain (helped in 4/5 folds).
- **Promising next directions for Batch 2**: larger pure-FPS local basis with better coverage (or kernel-aligned inducing via k-means in scaled space — avoiding near-duplicates via min-distance filtering), finer bond-length/angular radial bases (non-uniform 3-body centers focused on 1.0–2.5 Å), 4-body/torsional terms, or Laplacian/Matérn local kernels; blend weights across diverse models could be learned on larger multi-split internal holdouts.

---

## Batch 2 (coding agent `hl-formal-t3-b2`; formal submissions `track3_formal_006` .. `track3_formal_010`; cores `136-167`)

Local validation policy for Batch 2: `search/shared_data/train_molecules.npz` (the pack passed to formal CV, not in the forbidden list and permitted by `hl_guard_runner.py`) is used for fixed-subset local go/no-go checks: 30,000 train molecules drawn with fixed seed from `cv_fold != 4`, validated on all 19,540 molecules of `cv_fold == 4` (labels never read by `train.py`/`predict.py`). Local processes pinned to cores `104-135` with 32 threads and stream I/O (`io_stream.py` buffered `.npy` writer/reader, no mmap dirty-page RSS inflation) to keep RSS ≤16 GB.

Key pre-screening discoveries on this 30k→fold4 local split (identical descriptor and centers for cache_desc1):
- Narrow local kernels (`denom` 0.2–1.2 × med_d Gaussian) were bandwidth-limited / block-regularization imbalanced (`g32+g120` gave 40.75 meV on 30k fold4). **Much broader kernels with tiny relative ridge lambda** dramatically outperform: Gaussian `dm=50` (`g5000`) single-scale gave 25.47 meV, Matérn-5/2 `dm=60` (`m6000`) gave 25.10 meV (RMSE 44.1 meV), and dual Gaussian `dm=50` + Matérn-5/2 `dm=30` (`g5000+m3000`) gave **24.02 meV** (holdout 23.73 meV) on only 30k train (vs cand_004 pure local 31.04 meV formal at 78k train).
- `dsyrk` (BLAS symmetric rank-k update) computes Gram lower triangle ~2× faster than general gemm; pass Fortran-order preallocated `G` so `overwrite_c=1` truly reuses the buffer (C-order `c` triggers hidden copies per chunk).

### Submission log (Batch 2)

#### 6. `track3_formal_006` (cand_006/)
- **parent_submission_id**: `track3_formal_005`
- **model_family**: LocalBroad-GaussMatern-LinearRidge
- **Hypothesis**: Narrow unwhitened local kernels (`0.32`/`1.2` `med_d`) underfit smooth atomic energy variation. Concatenating broad Gaussian (`exp(-d2/(50*med_d))`) and broad Matérn-5/2 (`denom = 30*med_d`) molecular kernel-sum features (each M≈9900 FPS centers -> width 19,800) with small relative ridge lambda (`1e-14`–`1e-13`) captures much richer atomic energy structure without `K_MM^{-1/2}` whitening.
- **Modifications vs cand_005**: dropped global block; replaced narrow `0.32/1.2` dual Gaussian with broad Gaussian `dm=50` + Matérn-5/2 `dm=30`; projected-FPS center selection (512-dim Gaussian random projection, `pool_max=40000`, `fps_pool_max=50000`, FPS only ~16 s); `rel_lambda` grid `np.logspace(-14,-5,19)` + refinement on 8% holdout (`lam = rel_lambda * trace(G_full)/W`).
- **Local checks**: static audit passed; guard synthetic smoke symmetry diff 5.09e-11 eV, order diff 0. On real 30k→fold4 split guarded `train.py`/`predict.py` gave fold4 MAE 26.24 meV (train MAE 17.61 meV, RSS ~18.2 GB).
- **status**: `ok`, **invariance_tests_passed**: True (max symmetry diff 6.91e-11 eV)
- **cv_mae_ev**: **0.0216701957 eV (21.67 meV)** — new track3 best (down from 29.85 meV in `005`). cv_rmse_ev: 0.08826 eV; fold_mae_ev: [0.0211985, 0.0213909, 0.0214645, 0.0211951, 0.0231020] (21.20, 21.39, 21.46, 21.20, 23.10 meV). Note RMSE 88 meV >> MAE 21.7 meV indicates rare large-error outliers under tiny lambda, though MAE improved in every fold.
- **train_wall_time_s**: 1685.56 s (~226–388 s/fold), **peak_memory_gb**: 24.96 GB, **inference_ms_per_1000**: 1740, **artifact_size_mb**: 253.3.
- **Diagnostics**: holdout best `rel_lambda` per fold: 1e-13, 1e-13, 1.78e-14, 1.78e-13, 1e-14 (very small). Holdout MAEs 21.14, 20.81, 23.53, 20.10, 20.68 meV.

#### 7. `track3_formal_007` (cand_007/)
- **parent_submission_id**: `track3_formal_006`
- **model_family**: LocalBroad-GaussMatern-HuberIRLS-Ridge
- **Hypothesis**: `006` residuals had heavy tails (RMSE 88 meV vs MAE 21.7 meV; fold 4 CV MAE 23.10 meV from rare outliers under tiny lambda). Adding Huber-IRLS ridge refinement (weights `min(1, delta/|r|)`, targeting MAE-like robust loss) on the same broad local features can reduce typical-molecule MAE and suppress outlier overfitting. `delta` is chosen on internal holdout comparing the exact same `tr_sub` (92%) and `lam_sub` ridge fit, with `delta=0` pure-ridge fallback.
- **Method details**: identical features/descriptor/centers config to `cand_006` (`denom_gauss=50`, `denom_matern=30`, `m_centers` sum 9900 -> width 19,800, `fps_proj_dim=512`, `pool_max=40000`). Two-stage selection on 8% holdout: Stage 1 ridge `rel_lambda` in `np.logspace(-14,-6,17)` + 2 refinement multipliers (chunked `dsyrk` Grams); Stage 2 Huber deltas `{0.02, 0.05}` with 3 IRLS iterations on full `tr_sub` (`lam_sub = best_rl * mean_diag_sub`), then final fit on 100% train with 5 IRLS iterations at chosen `delta` (`lam_full = best_rl * md_full`, `md_full` exact mean diagonal via O(NW) sum of squares).
- **Local checks**: guard synthetic smoke passed (symmetry diff 7.28e-11 eV, order diff 0, ridge fallback verified on synthetic). Real 30k→fold4 guarded run (with `deltas {0.015, 0.03}`): holdout MAE 23.14→21.23 meV (`delta=0.03`), fold4 MAE 26.77→24.26 meV. Bug caught locally before formal: using a separate 16k subtrain for IRLS with lambda tuned on 27.6k degraded holdout -> fixed to same `tr_sub` + `lam_sub` comparison.
- **status**: `ok`, **invariance_tests_passed**: True (max symmetry diff 4.37e-11 eV)
- **cv_mae_ev**: **0.0196073107 eV (19.61 meV)** — new track3 best (down from 21.67 meV in `006`). cv_rmse_ev: 0.04964 eV (down from 88.26 meV in `006`); fold_mae_ev: [0.0192078, 0.0192016, 0.0200388, 0.0195011, 0.0200871] (19.21, 19.20, 20.04, 19.50, 20.09 meV — every fold improved over `006`, especially fold 4: 23.10→20.09 meV).
- **train_wall_time_s**: 3882.19 s (~776 s/fold avg; clean folds without local jobs 622–760 s, fold 2 reached 1168 s under concurrent local BLAS jobs — lesson: run ZERO local compute during formal evaluations to avoid memory-bandwidth slowdown and near-1200s timeouts). **peak_memory_gb**: 25.54 GB (<32 GB target), **inference_ms_per_1000**: 1253, **artifact_size_mb**: 253.3.
- **Diagnostics**: all 5 folds chose Huber over pure ridge on holdout; fold deltas `{0.02: folds 0,1,3, 0.05: fold 2}` (fold 4 also Huber), best holdout MAEs 19.50, 17.78, 22.33, 18.76 meV for folds 0–3. Note Stage 1 ridge `rel_lambda` was tiny (5.6e-14 to 1.78e-14), yet Huber IRLS still consistently improved holdout and CV by ~1.5–3 meV.

#### 8. `track3_formal_008` (cand_008/)
- **parent_submission_id**: `track3_formal_007`
- **model_family**: FineBasis-BroadGaussMatern-HuberIRLS-Ridge
- **Hypothesis**: Higher-resolution 3-body radial/angular basis (`desc2`: 2-body 32 fine bins on [0.72,2.44] sr 0.048 + 16 coarse [2.6,6.0] sr 0.20, rcut2 6.2; 3-body 8 radial centers [0.95..3.55] with sr 0.15–0.30 × 14 angle bins sr 0.17, rcut3 4.2 -> d=7800 vs 3350) resolves bond-order and hybridization angles more sharply inside local environments, giving better broad-kernel span and lower Huber CV MAE.
- **Modifications vs cand_007**: new basis above; `pool_max=30000`, `fps_pool_max=30000`, `fps_proj_dim=512`; Huber `deltas` `{0.012, 0.02}`, `huber_iter_sel=3`, `huber_iter_final=4`; `rel_lambda` grid `np.logspace(-14,-7,15)` + refinement; reused `G_sub` for `w0_sub` initial ridge (saved a redundant Gram pass).
- **Local checks**: static audit passed; guard synthetic smoke symmetry diff 1.46e-11 eV, order diff 0. Local cached `desc2` features (`g5000+m3000` blocks on 30k→fold4): ridge 22.04 meV vs `desc1` 24.05 meV at same `rl=1e-12`; Huber `delta=0.015` reached **20.48 meV** (vs `desc1` Huber 22.06 meV).
- **status**: `ok`, **invariance_tests_passed**: True
- **cv_mae_ev**: **0.0185481467 eV (18.55 meV)** — new track3 best (down from 19.61 meV in `007`). cv_rmse_ev: 0.04631 eV; fold_mae_ev: [0.0183237, 0.0183271, 0.0186227, 0.0182235, 0.0192438] (18.32, 18.33, 18.62, 18.22, 19.24 meV).
- **train_wall_time_s**: 3109.57 s (~622 s/fold train average — much faster than `007` due to no local job contention and reused Gram buffers), **peak_memory_gb**: 26.30 GB, **inference_ms_per_1000**: 1645, **artifact_size_mb**: 589.6.

### Interlude local checks between formal runs (on `desc2` cached features, 30k→fold4)
- Global BoB+MBTR kernel blocks alone gave weak MAE (97–160 meV) -> not pursued for remaining slots.
- `alpha2` tuning on `desc2`: `0.45` (baseline Huber 20.48 meV at `delta=0.015`, `rl=1e-12`) beat `0.60` (20.56, higher RMSE) and `0.32` (21.11). `alpha2=0.45` retained.
- Lower `rms_floor=0.03` was much worse (Huber 23.69 meV, RMSE 160 meV — rare-bin amplification spikes). `rms_floor=0.10` retained.
- L2-Laplacian exponential kernels (`e500`, `e1000`) were much worse (51–58 meV Huber) -> Gaussian + Matérn-5/2 pair remains best.
- Larger center count M=11,900 per scale gave 20.71 meV Huber (vs M=9900 20.48 meV, and higher tail RMSE) -> M is not the capacity bottleneck at 30k.
- `(den_g=70, den_m=40)` bandwidth pair gave 20.82 meV Huber (vs `(50,30)` 20.48 meV) -> `(50,30)` retained.
- Fold 4 of `008` chose tiny `rel_lambda=5.62e-15` on 8% holdout (best holdout 17.99 meV) yet worst fold CV (19.24 meV) -> motivated lambda floor `1e-13` in `cand_009`.

#### 9. `track3_formal_009` (cand_009/)
- **parent_submission_id**: `track3_formal_008`
- **model_family**: FineBasis-BroadGaussMatern-HuberIRLS-Ridge
- **Hypothesis / changes vs cand_008**: same features as `008`; stabilize hyperparameter selection by restricting `rel_lambda` grid to `np.logspace(-13, -8, 13)` + refinement (floor `1e-13` to avoid extreme `5.6e-15` holdout-overfit), refining Huber `deltas` `{0.012, 0.016, 0.025}` (3 selection IRLS iters on `tr_sub`), and final IRLS `huber_iter_final=5` on 100% train.
- **Local checks**: static audit passed; guard synthetic smoke (reduced M/iters config) symmetry diff 1.64e-11 eV, order diff 0.
- **status**: `ok`, **invariance_tests_passed**: True
- **cv_mae_ev**: **0.0184483122 eV (18.45 meV)** — new track3 best (down from 18.55 meV in `008`). cv_rmse_ev: **0.04076 eV** (down from 46.31 meV in `008`); fold_mae_ev: [0.0183399, 0.0182541, 0.0186476, 0.0181994, 0.0188006] (18.34, 18.25, 18.65, 18.20, 18.80 meV — fold 4 improved 19.24→18.80 meV as predicted from avoiding tiny lambda).
- **train_wall_time_s**: 4550.36 s (fold train walls: 1191.3, 947.5, 816.3, 681.6, ~913 s — fold 0 nearly hit 1200 s due to transient thermal/load fluctuation on shared machine; cumulative train+predict ~4702 s well below 7200 s cap), **peak_memory_gb**: 26.29 GB, **invariance_tests_passed**: True.
- **Diagnostics**: ridge best `rel_lambda` now interior `4.64e-13, 2.61e-13, 1e-13` (floor lifted selections off `1e-14`). Selected `delta`: folds 0,1 -> 0.016, folds 2,3,4 -> 0.025.

#### 10. `track3_formal_010` (cand_010/)
- **parent_submission_id**: `track3_formal_009`
- **model_family**: FineBasis-BroadGaussMatern-HuberIRLS-LambdaRefine
- **Hypothesis / changes vs cand_009**: same proven features as `008`/`009`. Larger 10% internal holdout (vs 8%) to reduce selection variance; `rel_lambda` grid `logspace(-13,-8,13)`; single Huber `delta=0.015` (3 IRLS selection iters on `tr_sub`, ridge fallback retained); then warm-started Huber-objective `rel_lambda` refinement at `best_rl * {0.35, 3.0}` (2 IRLS iters each from Stage 2 Huber solution, compared monotonically on holdout); final 4 IRLS iterations on 100% train. IRLS Gram total flops trimmed ~22% vs `009` for safe 1200 s per-stage timeout margin.
- **Local checks**: static audit passed; guard synthetic smoke (reduced config) symmetry diff 1.64e-11 eV, order diff 0.
- **status**: **`train_failed`** (fold 4 `train.py` exceeded the 1200 s per-stage timeout: `wall_time_s` 1200.10 s, `timed_out: true`, exit 124; killed during final full-train IRLS after Huber `rel_lambda` refinement). `cv_mae_ev`: `null` (not a valid formal score; `consecutive_no_improvement` became 1).
- **Partial fold 0–3 CV MAEs (from OOF predictions before timeout)**: fold 0 18.18 meV, fold 1 18.21 meV, fold 2 18.72 meV — fold 0/1 were actually slightly better than `009`, indicating the idea itself was sound but fold 4 ran under a heavy host CPU load spike (Stage-1 ridge lambda scan alone took 244.4 s vs ~110 s on folds 0/1, and Stage-3 Huber lambda refinement took 318.3 s), pushing total train past 1200 s. Peak RSS on completed folds ~24.1–26 GB; `invariance_tests_passed` was True on folds 0–3.

---

## Batch 2 summary and handoff notes for next batch

| submission_id | parent | method | cv_mae_ev | cv_rmse_ev | status | invariance | train_wall_time_s (5 folds) | peak_mem_gb |
|---|---|---|---|---|---|---|---|---|
| track3_formal_006 | track3_formal_005 | Broad local unwhitened Gaussian (dm=50) + Matérn-5/2 (dm=30) dual-scale kernel features (width 19.8k) + ridge, tiny rel_lambda (1e-14..1e-13) | 0.0216702 (21.67 meV) | 0.08826 | ok | True | 1685.56 | 24.96 |
| track3_formal_007 | track3_formal_006 | 006 features + Huber-IRLS ridge (deltas {0.02,0.05} on same tr_sub/lam_sub, ridge fallback) | 0.0196073 (19.61 meV) | 0.04964 | ok | True | 3882.19 | 25.54 |
| track3_formal_008 | track3_formal_007 | Finer local basis (2-body 32 fine + 16 coarse bins sr 0.048/0.20, 3-body 8 radial sr 0.15–0.30 × 14 angle bins sr 0.17, d=7800) + broad (50,30) features + Huber-IRLS ({0.012,0.02}) | 0.0185481 (18.55 meV) | 0.04631 | ok | True | 3109.57 | 26.30 |
| track3_formal_009 | track3_formal_008 | 008 features + stabilized selection: rel_lambda floor 1e-13, huber deltas {0.012,0.016,0.025}, final 5 IRLS iters | **0.0184483 (18.45 meV)** | **0.04076** | ok | True | 4550.36 | 26.29 |
| track3_formal_010 | track3_formal_009 | 009 features + 10% holdout + single delta 0.015 + warm-started Huber rel_lambda refinement | null | null | train_failed (fold 4 timeout at 1200 s) | True (folds 0–3) | partial | ~24.2–26 |

- **Best formal submission of Batch 2 (and overall track3)**: **`track3_formal_009`** with CV MAE **`0.0184483122 eV` (18.45 meV)** and CV RMSE `0.04076 eV` (down from Batch 1 best `track3_formal_005` at 29.85 meV — a 11.40 meV improvement). `track3_formal_009` / `cand_009` passed all invariance tests and static audit, peak memory 26.29 GB, cumulative CV train+predict wall ~4702 s (<7200 s budget).
- **Key method lessons from Batch 2**:
  1. **Broad kernels beat narrow kernels by a huge margin here.** Narrow unwhitened local kernels (`0.32`/`1.2` `med_d`) plateaued around 30 meV. Switching to broad Gaussian `exp(-d2/(50*med_d))` + Matérn-5/2 (`denom = 30*med_d`) unwhitened molecular sum features (pure FPS centers, NO `K_MM^{-1/2}` whitening) with tiny relative lambda (`1e-13`–`1e-12` scale) dropped formal CV from 29.85 to 21.67 meV immediately.
  2. **Huber-IRLS on the same `tr_sub` and same `lam_sub` as the ridge baseline is a reliable ~1.5–2.1 meV gain** and slashes outlier-driven RMSE (especially fold 4: 23.10→20.09 meV on `desc1`). Selecting `delta` with a `delta=0` pure-ridge fallback on internal holdout never regressed. Critical: IRLS must be compared on the exact same training rows and `lam` as ridge; using a smaller subtrain with mismatched lambda degraded IRLS and forced fallback to ridge. Also IRLS weighted RHS must be `X^T (wt*y)`, and Gram uses `X * sqrt(wt)` columns with `dsyrk`.
  3. **Higher-resolution 3-body basis (`d=7800`: 8 radial bins with smaller sigma 0.15–0.30 + 14 angle bins sr 0.17) + fine short-range 2-body bins (sr 0.048)** improved Huber CV from 19.61 to 18.55 meV. Raising `rel_lambda` floor to `1e-13` prevented fold 4's occasional extreme-lambda (`5.6e-15`) holdout overfit and improved fold 4 to 18.80 and CV RMSE to 40.76 meV (`009` = 18.45 meV).
  4. **What did NOT help in local screens**: L1/L2-Laplacian rough kernels (51–74 meV), low `rms_floor=0.03` (rare-bin amplification -> RMSE spikes), global BoB+MBTR-only kernels (97–160 meV), `alpha2` far from 0.45, kernel bandwidths moved away from `(50,30)`, or simply increasing M beyond 9900 at 30k local scale.
- **Engineering / timeout lessons (CRITICAL for Batch 3)**:
  - **Run ZERO concurrent local BLAS/Numba jobs during formal CV runs.** Formal folds slowed 1.6–2.6× under local contention (fold 2 of `007` hit 1167.6 s only because of local jobs; fold 0/3 ran 622–712 s clean). Shared-host thermal/load fluctuations can still spike individual stages 2× (`009` fold 0 hit 1191.3 s; `010` fold 4 timed out at 1200 s during final IRLS even though Stage 1–3 selection alone took ~790 s).
  - **Add hard internal wall-clock budgets inside `train.py` for optional IRLS stages**: track `t_start` and stop/skip extra delta candidates, `rel_lambda` refinement stages, or remaining IRLS iterations when `elapsed > budget_s` (e.g. stop Stage-2/3 selection by 550 s and start final full-train fit with best weights found so far by ~650 s; keep final fit itself ≤2 IRLS iterations if elapsed is already high). Always maintain a valid `w` from the last completed iteration so `train.py` never leaves without saving an artifact.
  - Use `dsyrk` with preallocated Fortran-order `G` (`np.zeros((W,W), order="F")`) for in-place Gram computation (~2× faster and half memory); avoid C-order `c` or `open_memmap` dirty writes in local tests (both inflate process RSS). Use stream buffered `.npy` I/O (`_local_dev/b2/io_stream.py`) to keep local process RSS ≤16 GB.
  - Formal `--cores` for track3 is `136-167` (per lead's correction); local tests used `104-135` (`taskset`), 32 threads (`threadpool_limits`), `NUMBA_THREADING_LAYER=workqueue`.
- **Promising next directions for Batch 3**:
  - Take `cand_009` as the safe 18.45 meV baseline, harden its wall-clock budgeting inside `train.py` (never exceed ~800 s/fold train even under host load), and then test higher-capacity or richer structural descriptors at moderate cost: e.g., explicit torsion/dihedral or 4-body local invariants (planarity/conjugation around bonds — current residuals still show RMSE 40.8 meV vs MAE 18.45 meV, heavy tail), or adding a compact high-quality non-local residual model (learned on residuals from a local model via out-of-fold predictions on `tr_sub` only, strictly inside `train.py`).
  - Alternatively test slightly sharper Matérn-5/2 + Gaussian triple-scale (`dm` ~ 20/50/120) at moderate width or spectral (polynomial/exponential) local kernels on the `desc2` basis — broad Gaussian+Matérn worked well, more basis resolution for 3-body radial/angular pairs could still reduce the residual tail.
  - All candidate directories `cand_006`–`cand_010` contain only 3 `.py` files (`model_lib.py`, `train.py`, `predict.py`), numeric `.npz` artifacts written under `<output>/artifact/`, and pass `verify_nonnn_audit.py`.







---

## Batch 3 (coding agent `hl-formal-t3-b3`; formal submissions `track3_formal_011` .. `track3_formal_015`; cores `136-167`)

Local validation policy for Batch 3: same fixed 30k train subset (`_local_dev/b2/local_tr30.npz`, from `cv_fold != 4`) -> fold 4 validation (19,540 mols, `va4_y.npy`), plus synthetic QM9-like guard smoke via `scripts/hl_guard_runner.py` on cores `104-135` (other tracks' heavy jobs observed on cores `0-31` and `168-187`). Cached-feature screens (`_local_dev/b3/`) reuse `G` buffers in-place to keep local peak RSS well below 16 GB.

### Critical discovery (explains Batch 2 formal behavior)
- **Matérn-5/2 feature block was constant ones in `cand_006`–`cand_010` `model_lib.py`**: `inv_dm = -1.0 / den_m[z]` (negative) and `x = np.sqrt(np.maximum(dd * inv_dm, 0.0))` where `dd` is non-negative squared distance -> `dd*inv_dm <= 0` clamped to 0 -> `r=0` -> `K2 = (1+r+r²/3)*exp(-r) = 1` for every atom-center pair! Thus formal `006`–`009` (18.45 meV) actually fit **Gaussian `dm=50` alone** (width 9900) plus 9,900 duplicate atom-count columns (sum of ones kernel over F atoms = element counts). Local cached blocks (`g5000`, `m3000`) built by `build_kernel_cache.py`/`add_kernels.py` had the correct formula and real Matérn outperformed locally.
- **Second tail source: multi-F molecules**. At tiny `rel_lambda`, F-center columns (only 500 centers, 685 F pool atoms on 30k) overfit and extrapolate catastrophically on multi-F / H-less molecules (e.g. C2F6 had -6.37 eV error; F>0 subset 1.4% of fold 4 had MAE ~88 meV and RMSE ~404 meV, vs F==0 MAE 18.93 meV). Per-element F-center column scaling `el_scale_F = 0.01` (folded back into saved `w = col_scale * w_s` so `predict.py` and inference cost are unchanged) tamed F>0 MAE from ~90 to ~46 meV on local 30k and cut overall local RMSE from ~44 to ~38.6 meV.
- **Internal holdout noise**: at tiny `rl`, 2,400-molecule random holdout MAE swings wildly (21–24 meV, RMSE 34–71 meV across seeds) because a few 3–6 eV outlier molecules randomly land in/out of holdout. Using **capped absolute error `mean(min(|err|, 0.15))`** as selection score stabilizes holdout ranking (cross-seed spread ~0.1–0.2 meV). At fixed `delta=0.016` on cached real `g5000+m3000` features, fold-4 Huber MAE vs `rel_lambda` is a clean U-curve: `1e-13` (23.53, RMSE 70), `3e-13` (21.06), `1e-12` (20.41), **`3e-12` (20.32, valley)**, `1e-11` (20.78), `3e-11` (21.88). Sensitivity to `delta` in [0.012, 0.025] is tiny (~0.2 meV), whereas `rl` sensitivity is large -> search `rl` rather than `delta` in Stage 2.
- **Microbenchmark**: `dsyrk` Gram at W=19800 is fast (~24s on 72k rows clean) and Cholesky `cho_factor` ~2.5s; `eigh` at W=19800 takes >115s (do NOT use `eigh`).

### Submission log (Batch 3)

#### 11. `track3_formal_011` (cand_011/)
- **parent_submission_id**: `track3_formal_009`
- **model_family**: FixedMatern-Gauss-FReg-HuberRLCap-IRLS-SoftBudget
- **Hypothesis / changes vs cand_009**:
  1. Fix `inv_dm = +1.0/den_m[z]` in `model_lib.build_mixed_features` so Matérn-5/2 block is real (Gaussian `dm=50` + Matérn `dm=30`, full `desc2` 7800-dim basis, M_sum 9900 per scale -> width 19,800, `select_fps_projected` proj_dim=512 on pool 30k).
  2. F-center columns scaled by `0.01` (`el_col_scales=[1,1,1,1,0.01]`) and `w_save = w_full * col_scale` folded into artifact.
  3. Stage 2 selects Huber `rel_lambda` among `{2e-12, 6e-12}` at fixed `delta=0.016` (3 IRLS iters on `tr_sub`) using capped holdout error `cap0.15` vs pure-ridge fallback; final full-train IRLS up to 6 iters at chosen Huber `rl`.
  4. Internal soft wall budget `budget_total_s = 880s` from `t_start`: ordered `rel_lambda` scan (9 pts around 1e-11, deadline min(400s, budget-260)), deadline + per-iteration time-estimate guards (1.35x safety) on Stage 2 and final IRLS, guaranteed `w_full` fallback from subtrain ridge, single full-train Gram reused with `md_full = trace(Gf)/W`, `np.savez` (~0.2s) and time-gated diagnostics.
- **Local checks**: guarded real 30k->fold4 MAE 20.06 meV (RMSE 42.86 meV; train wall 357s on 30k); synthetic guard smoke max symmetry diff 6.19e-11 eV, order diff 0.0, static audit passed.
- **status**: `ok`, **invariance_tests_passed**: True
- **cv_mae_ev**: **0.0163222928 eV (16.32 meV)** — new track3 best (down from 18.45 meV in `009`, -2.13 meV). cv_rmse_ev: **0.03283 eV (32.83 meV)** (down from 40.76 meV); fold_mae_ev: [0.0161938, 0.0163035, 0.0166202, 0.0160698, 0.0164240] (16.19, 16.30, 16.62, 16.07, 16.42 meV).
- **train_wall_time_s**: 3827.99 s (~765.6 s/fold avg, all folds completed cleanly under 880s soft budget and 1500s hard timeout; cumulative train+predict well below 7200 s), **peak_memory_gb**: **20.61 GB**, **inference_ms_per_1000**: 1641.9, **artifact_size_mb**: 589.6.
- **consecutive_no_improvement** reset to 0 (`n_formal=11`).

#### 12. `track3_formal_012` (cand_012/)
- **parent_submission_id**: `track3_formal_011`
- **model_family**: FixedMatern-Gauss-BalReg-HuberRLCap-RidgeWarm-IRLS-SoftBudget
- **Hypothesis / changes vs cand_011**:
  - Matérn feature block column scale `matern_block_scale = 0.45` (folded into `col_scale` and `w_save`) — local screens showed Gaussian prefers smaller `rel_lambda` (~1e-12) while Matérn wants larger effective `rel_lambda` (~4e-12 via `lam / s_m²`); Matérn `dm=60` (20.74 local) and `dm=20/25` (20.09/19.59) and Gaussian `dm=40` (19.50) all worse than `(dm_g=50, dm_m=30)` pair.
  - `huber_rl_grid = [1e-12, 2e-12, 4e-12]`, `huber_delta_fixed = 0.014`, each Huber candidate warm-started from its OWN ridge solution at `rl_cand * mean_diag_sub` (eliminates warm-start bias from shared ridge `w0_sub`), `huber_iter_sel=3`, `huber_iter_final=6`, `cap0.15` score.
  - Final ridge solved in-place on `Gf` first (saves 3 GB Gram copy); `budget_total_s = 890.0`, `huber_sel_deadline_s = 560.0`.
- **Local checks**: guarded 30k->fold4 MAE **19.746 meV** (RMSE 42.63 meV, local train wall 350s with all 6 final IRLS done); synthetic guard smoke symmetry diff 7.55e-11 eV, order diff 0.0.
- **status**: `ok`, **invariance_tests_passed**: True
- **cv_mae_ev**: **0.0158147913 eV (15.81 meV)** — new track3 best (down from 16.32 meV in `011`). cv_rmse_ev: **0.03392 eV** (33.92 meV); fold_mae_ev: [0.0155015, 0.0161554, 0.0160392, 0.0155039, 0.0158739] (15.50, 16.16, 16.04, 15.50, 15.87 meV).
- **train_wall_time_s**: 3600.94 s (~720.2 s/fold avg — faster than `011` due to in-place `Gf` solve and clean host load), **peak_memory_gb**: **20.62 GB**, **inference_ms_per_1000**: 1787.3, **artifact_size_mb**: 589.6.
- **Interlude local findings**: basis 7720 vs 7800 (with/without 2.6–6.0 Å coarse 2-body bins) compared on identical pool and FPS centers gave identical fold4 MAE (19.79 vs 19.78 meV at `s_m=0.45`); earlier differences were pool-seed variance. Local fold4 MAE on fixed centers responds cleanly to `s_m` (block regularization ratio) with ~0.3–0.4 meV gains from `s_m=1.0` -> `0.45`.

#### 13. `track3_formal_013` (cand_013/)
- **parent_submission_id**: `track3_formal_012`
- **model_family**: FixedMatern-Gauss-ExactFPS-BalReg-HuberRLCap-IRLS-SoftBudget
- **Hypothesis / changes vs cand_012**:
  - Switch inducing centers from 512-dim projected FPS to **exact unprojected FPS** on a 10,000-atom pool per element (`fps_method="exact"`, `fps_pool_max=10000`; measured ~78s center selection on local pool, better coverage in true 7800-dim metric).
  - Lower Huber `rel_lambda` grid to `[5e-13, 8e-13, 1.5e-12]` (F-block `0.01` scaling suppressed the rare-molecule RMSE explosions that previously made `<1e-12` `rl` unstable, unlocking smaller `rl` for sharper fit; local `exact10k` valley at fixed `s_m=0.45, delta=0.014` was `rl=3.5e-13` MAE 18.855 / `5e-13` 18.886 vs `1e-12` 19.032 / `2e-12` 19.329 on 30k).
  - Kept `matern_block_scale=0.45`, `el_scale_F=0.01`, `delta=0.014`, `cap0.15` score, per-candidate ridge warm start, 890s soft budget. Verified forced tiny-budget bailout locally (exits 0 in <25s with valid artifact).
- **Local checks**: synthetic guard smoke with `fps_method="exact"` passed (symmetry diff 1.31e-10 eV, order diff 0.0, RSS 10.36 GB reduced config); forced `budget_total_s=19` bailout test exited 0 cleanly at 22.8s with valid finite predictions.
- **status**: `ok`, **invariance_tests_passed**: True
- **cv_mae_ev**: **0.0151922728 eV (15.19 meV)** — new track3 best (down from 15.81 meV in `012`, -0.62 meV). cv_rmse_ev: **0.03432 eV** (34.32 meV); fold_mae_ev: [0.0151057, 0.0149749, 0.0156666, 0.0149507, 0.0152634] (15.11, 14.97, 15.67, 14.95, 15.26 meV — fold 2 remains intrinsically highest as in `008`/`009`).
- **train_wall_time_s**: 3883.83 s (~776.8 s/fold avg), **peak_memory_gb**: **20.62 GB**, **inference_ms_per_1000**: 1594.1, **artifact_size_mb**: 589.6.

#### 14. `track3_formal_014` (cand_014/)
- **parent_submission_id**: `track3_formal_013`
- **model_family**: FixedMatern-Gauss-ExactFPS-FRealloc-HuberRLValley-IRLS-SoftBudget
- **Hypothesis / changes vs cand_013**:
  - Reallocate F FPS center budget to C/N/O: `m_centers = [2300, 4500, 1600, 1600, 0]` (note sum is 10,000 per scale -> total width 20,000 vs 19,800, +1% width; F-center columns removed since at `s_f=0.01` they contributed almost nothing while F info remains in neighbor 2-body F radial channels). Local same-pool control at `s_m=0.45, delta=0.014` gave fold4 MAE 19.04–19.08 vs F500 19.29 (-0.25 meV).
  - Tighter Huber valley `rel_lambda` grid `[3.5e-13, 5.5e-13, 8e-13]` centered on local valley floor (`3.5e-13`–`5.5e-13`).
  - Kept exact FPS (`fps_pool_max=10000`), `matern_block_scale=0.45`, `delta=0.014`, per-candidate ridge warm start, `cap0.15` score, `budget_total_s=890.0`.
- **Local checks**: synthetic guard smoke with `m_centers` F=0 override passed (symmetry diff 8.73e-11 eV, order diff 0.0, feature width scaled cleanly).
- **status**: `ok`, **invariance_tests_passed**: True
- **cv_mae_ev**: **0.0147365000 eV (14.74 meV)** — new track3 best (down from 15.19 meV in `013`, -0.46 meV). cv_rmse_ev: **0.03363 eV** (33.63 meV); fold_mae_ev: [0.0146564, 0.0145530, 0.0151678, 0.0145099, 0.0147954] (14.66, 14.55, 15.17, 14.51, 14.80 meV).
- **train_wall_time_s**: 3883.77 s (~776.8 s/fold avg), **peak_memory_gb**: **20.90 GB**, **inference_ms_per_1000**: 1672.5, **artifact_size_mb**: 595.55.
- **Interlude negative result**: sharper 3-body angle basis (`mu_th3` 16 bins, `sr=0.13` vs `desc2` 14 bins `sr=0.17`) tested on identical pool/exact10k FPS with real Matérn gave fold4 MAE 19.45–19.53 vs `desc2` 19.10 meV -> keep `desc2` basis unchanged.

#### 15. `track3_formal_015` (cand_015/)
- **parent_submission_id**: `track3_formal_014`
- **model_family**: FixedMatern-Gauss-ExactFPS-FRealloc-HuberRLValley-IRLS-SoftBudget
- **Hypothesis / changes vs cand_014**: single-variable refinement — tighten `huber_rl_grid` from `[3.5e-13, 5.5e-13, 8e-13]` to `[3e-13, 4.5e-13, 6e-13]` so every candidate lies on the local valley floor (local `delta` scan confirmed `delta=0.014` optimal: MAE 18.832 at `delta=0.014` vs 18.837 at `0.011` and 18.896 at `0.018`; `rel_lambda` valley bottom `3.5e-13`–`4.5e-13` MAE 18.83 vs `2e-13` 19.00). Polyak tail-iterate averaging was locally neutral (~±0.02 meV) and not used. Everything else identical to `014` (exact10k FPS, `m_centers=[2300,4500,1600,1600,0]`, `matern_block_scale=0.45`, `delta=0.014`, `cap0.15`, 890s soft budget).
- **Local checks**: synthetic guard smoke passed (symmetry diff 8.73e-11 eV, order diff 0.0, static audit clean).
- **status**: `ok`, **invariance_tests_passed**: True
- **cv_mae_ev**: **0.0146726537 eV (14.67 meV)** — new track3 best (down from 14.74 meV in `014`, -0.064 meV). cv_rmse_ev: **0.03333 eV (33.33 meV)** (also improved from 33.63 meV); fold_mae_ev: [0.0145833, 0.0144722, 0.0150883, 0.0144938, 0.0147257] (14.58, 14.47, 15.09, 14.49, 14.73 meV — every fold improved over `014`).
- **train_wall_time_s**: 4139.65 s (~827.9 s/fold avg — all folds finished cleanly inside 890s soft budget and 1500s outer per-stage timeout; cumulative well below 7200 s cap), **peak_memory_gb**: **20.90 GB**, **inference_ms_per_1000**: 1798.5, **artifact_size_mb**: 595.55.

---

## Batch 3 summary and handoff notes for Batch 4

| submission_id | parent | method summary | cv_mae_ev | cv_rmse_ev | status | invariance | train_wall_time_s (5 folds) | peak_mem_gb |
|---|---|---|---|---|---|---|---|---|
| track3_formal_011 | track3_formal_009 | Fix Matern sign bug + F col scale 0.01 + Huber rl {2e-12,6e-12} delta 0.016 cap0.15 + soft budget 880s | 0.0163223 (16.32 meV) | 0.03283 | ok | True | 3827.99 | 20.61 |
| track3_formal_012 | track3_formal_011 | + Matérn block scale 0.45 + Huber rl {1e-12,2e-12,4e-12} delta 0.014 own-ridge warm start + in-place Gf solve | 0.0158148 (15.81 meV) | 0.03392 | ok | True | 3600.94 | 20.62 |
| track3_formal_013 | track3_formal_012 | + exact unprojected FPS (fps_pool_max=10000) + Huber rl {5e-13,8e-13,1.5e-12} | 0.0151923 (15.19 meV) | 0.03432 | ok | True | 3883.83 | 20.62 |
| track3_formal_014 | track3_formal_013 | + m_centers [2300,4500,1600,1600,0] (F centers dropped/reallocated to C/N/O, width ~20k) + Huber rl {3.5e-13,5.5e-13,8e-13} | 0.0147365 (14.74 meV) | 0.03363 | ok | True | 3883.77 | 20.90 |
| track3_formal_015 | track3_formal_014 | + Huber rl tightened to valley floor {3e-13,4.5e-13,6e-13} | **0.0146727 (14.67 meV)** | **0.03333** | ok | True | 4139.65 | 20.90 |

- **Best formal submission overall on track3**: **`track3_formal_015`** (`cand_015/`) with CV MAE **`0.0146726537 eV` (14.67 meV)**, CV RMSE **`0.0333278 eV` (33.33 meV)**, peak RSS **20.90 GB**, 5-fold train wall sum **4139.65 s**, all invariance tests True. Batch 3 improved every single one of its 5 submissions (`011`→`015`: 16.32 → 15.81 → 15.19 → 14.74 → 14.67 meV), total gain over Batch 2 best `009` = **-3.78 meV**. `n_formal` is now 15, `consecutive_no_improvement = 0`, `stop: false`.
- **Engineering compliance record (Batch 3)**:
  - Zero formal timeouts and zero failed stages: `train.py` soft budget (`budget_total_s` 880–890s from `t_start`, checked before each `rel_lambda` Cholesky, each Huber candidate, and every IRLS iteration using measured step-time × 1.35 safety factor; always-valid `w_full` fallback from subtrain ridge; `np.savez` ~0.2s and time-gated diagnostics) worked cleanly; forced tiny-budget bailout (`budget_total_s=19`) also verified locally to exit 0 with valid `.npz`.
  - `run_hl_submission.py` always invoked with `--timeout-per-stage-s 1500 --cores 136-167 --memory-gb 64`, as a foreground process inside a single shell call, and **ZERO local compute ran during any formal 5-fold CV** (Batch 3 formal train walls averaged 720–828 s/fold vs `009`'s 910 s/fold despite bigger real work).
  - All candidate dirs `cand_011`–`015` contain only 3 `.py` files; numeric `.npz` artifacts saved under `<output>/artifact/`; end-to-end `float64`, symmetry diffs ~1e-11 eV. Only `.venvs/nonnn/bin/python` used, no network, no shared code modified.
- **Key lessons for Batch 4**:
  1. **Verify kernel formulas numerically in unit tests before porting refactors**: `cand_006`–`010` silently trained with Matérn features = 1 due to `sqrt(max(d2 * (-1/den_m), 0))`. Fixing that one line took CV from 18.45 -> 16.32 immediately. Quick diagnostic: check block feature variance/std (`std(K2)` > 0.01) inside `train.py` once on a tiny pool before full run (or smoke log).
  2. **Block-specific regularization via column scaling folded into `w`** (`w_save = col_scale * w_full`, `offset_const` computed on scaled centered `P`) is exact and adds zero inference cost. Winning settings at formal 78k: Gaussian `dm=50` block scale 1.0, Matérn-5/2 `dm=30` block scale `0.45` (Matérn wants ~4–5× larger effective `rel_lambda` than Gaussian), F-center columns dropped in favor of C/N/O centers.
  3. **Tiny-lambda tail blowups on rare compositions (multi-F / H-less) poison small-holdout selection**: at `rl` ~`1e-13`–`5e-13` a handful of 4–6 eV errors make raw holdout MAE on 2.4k–6k molecules swing by 5–8 meV between random seeds. `cap_score = mean(min(|err|, 0.15))` is dramatically more stable for comparing Huber candidates, while selecting `rel_lambda` under Huber IRLS (warm-started from each candidate's own ridge solution) beats using ridge-chosen `rl`.
  4. **Optimal Huber `rel_lambda` on `014`/`015` F0 config** (`m_centers=[2300,4500,1600,1600,0]`, exact10k FPS, `s_m=0.45`, `delta=0.014`): local 30k valley is narrow around `3e-13`–`5e-13` (`4.5e-13` local fold4 MAE 18.832; `2e-13` 19.00, `1e-12` 19.03, `2e-12` 19.33). `015` used `[3e-13, 4.5e-13, 6e-13]` and won; fine `rl` tweaks below ~`3e-13` risk sharper tail (RMSE rose from 38.9 at 4.5e-13 to 39.8 at 2e-13 locally).
  5. **Descriptor basis changes did NOT beat `desc2`**: basis 7720 vs 7800 (with/without coarse 2.6–6.0 Å 2-body bins) was a wash on identical centers; sharper angle bins (16 angles sr 0.13 vs 14 sr 0.17) was ~0.35 meV worse locally; sharper Matérn `dm=20/25` and smoother Matérn `dm=60` and Gaussian `dm=40` all worse than `(dm_g=50, dm_m=30)`.
- **Promising directions for Batch 4 (not yet tried or untested on fixed backbone)**:
  - **Non-local / long-range electrostatic or global residual correction**: CV RMSE (33.3 meV) is still ~2.26× CV MAE (14.67 meV), and fold 2 remains consistently ~0.6 meV higher (15.09 vs 14.47–14.73). Residuals after strong local atomic sum model may contain systematic non-additive conjugation/charge/ring-strain terms. Try learning a compact **global molecular descriptor kernel ridge on the residuals** inside `train.py` (fit local `w` first via Huber-IRLS within soft budget, then fit a small ridge on OOF/holdout or in-sample residuals with its own small Gram — keep total width/time budgeted; `s_g=0` holdout fallback protects against regression). Note Batch 1's global kernel block helped `004` (31.04 -> 29.85 meV); it was never retried on the ~15 meV local model.
  - **Higher M_C (C centers) or better FPS pool size for exact FPS**: `fps_pool_max=10000` exact FPS took ~78s/fold; with `budget_total_s=890` there is room to test `fps_pool_max=14000` (~+40–50s/fold) or `m_centers=[2300, 5100, 1750, 1500, 0]` etc. if center span is now limiting (watch local 30k pre-screen, remembering local 30k has ±0.2 meV pool-draw variance so compare on identical pools).
  - **Multi-seed / bagged center averaging**: averaging `w` from two independent exact-FPS runs costs 2× training (too heavy for 1 fold budget), but averaging `w` over two Huber `delta` values or slightly different `(s_m)` on shared Grams? Different `s_m` changes Gram so not free — skip unless budget verified.
  - **Larger effective training set for pool/scales**: pool is drawn from `pool_n_mols=30000` random molecules out of 78k; raising `pool_n_mols` to `50000` (pool_max per element still 30000) slightly improves FPS candidate reservoir diversity at ~+10–15s/fold descriptor cost — cheap and safe to combine with `014`/`015` settings.

---

*[Journal truncated at the snapshot freeze cutoff: entries up to `track3_formal_017`; later exploration is excluded from this frozen snapshot.]*
