# Track 1 Formal Search Journal (Batch 1)

Working directory: `search/formal/track1/`
Interpreter: `.venvs/nonnn/bin/python` only. Local scratch and offline tests in `work/`.
Local offline screening uses `search/shared_data/train_molecules.npz` (official training pack with frozen `cv_fold`) and `hl_guard_runner.py` for guard/resource/invariance checks.

## Initial local screening summary (before formal 001)
- Global 2+3 body MBTR histogram (9,725 dims) + Gaussian SoR KRR (M=4000, 30k train subset): ~86.8 meV. Global Laplacian KRR on variance-scaled histogram was poor (>120 meV).
- Additive local atomic environment kernel (sparse atomic inducing points + molecule-sum aggregation Phi) with Gaussian kernel worked substantially better than global histogram kernels or Laplacian atomic kernels.
- Local atomic descriptor v3: 2-body radial (5 elements x 30 Gaussians on r in [0.65,4.95], sigma=0.09, rc=5.2) + 3-body Gaussian basis on (r_min, r_max, cos_theta) per neighbor element pair (15 x 6 x 6 x 12 = 6480 dims, rc_ang=4.8), D_atom=6630.
- Full fold 0 (78,162 train / 19,541 val) local Cholesky ridge on Phi with M~11,594 random atomic landmarks: ~25.4-26.0 meV. `w^T w` ridge regularization favored smaller lambda (~5e-6) and kernel width multiplier ~2.15 relative to per-element median landmark L2 distance.
- `cand_001` guard-runner fold 0 check: MAE 0.025979 eV (25.98 meV), RMSE 39.85 meV, train wall 106.2s, train peak RSS 11.45 GB, predict wall 25.5s, max symmetry diff 7.28e-12 eV.

## Formal submissions

### track1_formal_001
- parent_submission_id: null
- directory: `cand_001/`
- method_family: sparse additive atomic Gaussian kernel ridge on 2-body radial + 3-body (rmin, rmax, cos) 3D basis (D_atom=6630), M~11.8k random atomic landmarks, sigma_e = 2.15 * median_L2_e, Cholesky ridge reg=5e-6 on Phi (w^T w penalty).
- hypothesis: Local atomic environment sum kernel with fine 3D triangle bins outperforms global histogram kernels; sparse atomic inducing points keep memory/time manageable.
- CV MAE: **0.02566034013630395 eV (25.66 meV)**; fold MAEs [0.02598, 0.02573, 0.02534, 0.02553, 0.02573]; CV RMSE 0.04056 eV.
- status: ok; invariance_tests_passed: true; train_wall_time_s: 480.72; peak_memory_gb: 11.48; artifact_size_mb: 597.0; inference_ms_per_1000: 1194.5.
- next: test K_CC/Nyström regularization, larger/diverse landmarks, sharper/inverse-distance basis, polynomial vs Laplacian atomic kernels, and per-element kernel weights to push toward <20 meV.

### track1_formal_002
- parent_submission_id: track1_formal_001
- directory: `cand_002/`
- method_family: sparse additive atomic Gaussian kernel ridge on compact local descriptor (rc_rad=rc_ang=3.2 A, 2-body 28 Gaussians sigma=0.065 in [0.65,3.4], 3-body (rmin,rmax,cos) basis 6x6x10, D_atom=5540), M~30,800 atomic landmarks (8500/10500/5000/5800/1000 targets, F from F-molecules), sigma_e = 1.0 * median_L2_e, reg=1e-6. Streaming Gram accumulation via BLAS dgemm + in-place LAPACK dpotrf/dpotrs (keeps RSS ~16.5 GB and fits 32 GiB RLIMIT_AS easily). In-place predict without materializing full val Phi.
- hypothesis: Tight local cutoff (3.2 A vs 5.2 A) removes non-local geometry noise, higher basis sharpness and 3x more inducing atomic environments greatly improve sparse atomic kernel generalization. (Verified: fold 0 local MAE dropped 25.98 -> 13.66 meV.)
- CV MAE: **0.013874661030286653 eV (13.87 meV)**; fold MAEs [0.01366, 0.01377, 0.01400, 0.01387, 0.01408]; CV RMSE 0.026715 eV.
- status: ok; invariance_tests_passed: true; train_wall_time_s: 1948.24; peak_memory_gb: 16.49; artifact_size_mb: 1302.1; inference_ms_per_1000: 2949.4.
- local 30k/8k screening notes (for next rounds):
  - mult=1.0 optimal vs 0.8/0.9; smaller reg (2e-7 vs 1e-6) gave 18.39 vs 18.82 meV on 30k/M=18.4k.
  - K_CC regularization, polynomial kernels, Laplacian atomic kernels, and global linear Ridge stage-2 residual correction all gave no meaningful improvement.
  - Landmark scaling is a strong lever: on 30k subset with rc=3.8 basis, doubling landmarks from 11.5k to 22k cut MAE 24.57 -> 20.73 meV.

### track1_formal_003
- parent_submission_id: track1_formal_002
- directory: `cand_003/`
- method_family: sparse additive atomic Gaussian KRR (same rc=3.2 D=5540 basis as 002), M~41,500 landmarks with 30% FPS + 70% random mix per element (m targets 11500/14500/6700/7500/1300, FPS pool <=12k atoms), sigma_e = 1.0 * median_L2 (first 400 random landmarks), reg=5e-7, streaming Gram + in-place dpotrf/dpotrs.
- hypothesis: Increasing landmark density and explicitly covering rare atomic environments via FPS reduces sparse SoR approximation error and outlier extrapolation error.
- CV MAE: **0.011924417090434916 eV (11.92 meV)**; fold MAEs [0.01192, 0.01171, 0.01214, 0.01182, 0.01203]; CV RMSE 0.024688 eV.
- status: ok; invariance_tests_passed: true; train_wall_time_s: 3346.01; peak_memory_gb: 24.78; artifact_size_mb: 1754.4; inference_ms_per_1000: 3858.1.
- engineering notes: fold train walls under concurrent multi-track load grew to 477/604/672/837 s (still <1200 s per-stage limit; cumulative train 3346 s < 7200 s budget). Keep next candidates per-fold train wall comfortably below ~800-900 s; do not push M much higher. Peak RSS was 24.8 GB (<=32 GB target).
- next: compare 2x(M~26k) complementary-cutoff ensemble vs single larger M; avoid over-length local runs (use 20k subset checks only, RSS <=16 GB).

### track1_formal_004
- parent_submission_id: track1_formal_003
- directory: `cand_004/`
- method_family: sparse additive atomic Gaussian KRR + Huber-L1 IRLS (`mult=1.2, reg=5e-7, irls_delta=0.012, n_irls=4`, M~28.9k resident Phi + BLAS dgemm weighted Gram updates).
- hypothesis: Smaller kernel width oversmooths? Actually hypothesis was larger mult=1.2 and Huber-L1 IRLS targeting MAE (which cut 20k-subset MAE from 21.74 to ~20.0 meV) would offset reducing M from 41.5k to 28.9k. Also expected cached-Phi IRLS to be cheap.
- result: **status = train_failed** (fold 3 train.py exited 124 -> exceeded 1200 s per-stage timeout under heavy multi-track load). cv_mae_ev: null. Fold 0-2 OOF MAEs were 12.48 / 12.14 / 12.67 meV (worse than 003's 11.92 / 11.71 / 12.14 meV). Fold train walls ~1040-1070 s; peak RSS ~27.4 GB; invariance passed on completed folds.
- lesson: Cutting landmark count M to afford multi-solve IRLS is a losing trade-off; multi-pass Gram accumulation stretches per-fold wall time too close to 1200 s under load. Single-pass L2 Cholesky on streaming Gram is much safer.

### track1_formal_005
- parent_submission_id: track1_formal_003
- directory: `cand_005/`
- method_family: sparse additive atomic Gaussian KRR, identical landmarks to 003 (M~41.5k, 30% FPS mix), single L2 Cholesky on streaming Gram, mult=1.15, reg=5e-7; in-place `phi_block` with Numba parallel row aggregation.
- hypothesis: mult slightly above 1.0 (validated on 20k subset) would further improve generalization at same M.
- CV MAE: **0.012707385518132669 eV (12.71 meV)**; fold MAEs [0.01266, 0.01256, 0.01294, 0.01255, 0.01283]; CV RMSE 0.025122 eV.
- status: ok; invariance_tests_passed: true; train_wall_time_s: 5205.23; peak_memory_gb: 37.62 (above 32 GB target under concurrent load, below 64 GB hard cap); artifact_size_mb: 1754.4; inference_ms_per_1000: 2925.2.
- conclusion: mult=1.15 was too broad at full 78k training scale (small 20k subset hyperparameter preference did not transfer; full-scale data prefers sharper kernel mult~1.0). Local 20k-subset mult preference also coincided with much longer wall time under multi-track load.

## Batch 1 Summary (track1_formal_001 .. track1_formal_005)
- 5 formal submissions completed (budget check: `n_formal=5`, `next_formal_index=6`, `stop=false`, `consecutive_no_improvement=2`).
- **Best formal submission: `track1_formal_003` with CV MAE = 0.011924417090434916 eV (11.924 meV)**, CV RMSE 0.024688 eV, status ok, invariance passed, peak RSS 24.78 GB, train_wall_time_s 3346.0 s, artifact ~1754 MB, directory `cand_003/`.
- Evolution of CV MAE: 001 = 25.66 meV -> 002 = 13.87 meV -> 003 = **11.92 meV** (best); 004 = train_failed (fold 3 1200 s timeout under load); 005 = 12.71 meV.
- Model recipe of best (`cand_003`):
  - Atomic reference energies via least squares on element counts from `--train-data`; residual mean centered.
  - Per-atom local descriptor D=5540: 2-body radial (5 neighbor elements x 28 Gaussians in [0.65,3.4], sigma=0.065, cosine cutoff rc=3.2) + 3-body Gaussian basis on (r_min, r_max, cos_theta) per neighbor element pair (15 x 6 x 6 x 10, rmin centers [0.75,3.0] sigma=0.20, rmax [0.85,3.2] sigma=0.24, cos 10 centers [-1,1] sigma=0.13, cosine cutoff rc=3.2). End-to-end float64.
  - Per-element Gaussian atomic kernels (`sigma_e = 1.0 * median_L2` of first 400 random landmarks per element); molecular design matrix `Phi[m, j] = sum_{i in mol m, elem(j)} k(x_i, c_j)` built in streaming blocks with sparse/parallel row aggregation.
  - Landmarks (~41,500 total: targets H/C/N/O/F = 11500/14500/6700/7500/1300) = 30% FPS + 70% random per element (FPS on <=12k atom pool subsample; F landmarks drawn from all F-containing train molecules).
  - Ridge regularization `w^T w` with `reg=5e-7` via BLAS `dgemm` streaming Gram accumulation into Fortran-order G and in-place LAPACK `dpotrf`/`dpotrs` (with reg fallback ladder). Pure numeric `.npz` model artifact.
- Key lessons for Batch 2+ agents:
  1. Keep tight local cutoff (rc~3.2 A) and local atomic Gaussian kernel (`w^T w` ridge on summed atomic kernel features) — outperformed global histogram kernels, Laplacian kernels, polynomial kernels, K_CC regularization, and multi-scale concatenation at fixed budget.
  2. Landmark density M is a dominant lever (30.8k -> 41.5k gave ~2 meV gain; 30% FPS mix helped over pure random at 30k/20k tests). Landmark scaling is limited by 1200 s/fold stage wall time under concurrent multi-track load (system load/thermal throttling stretched fold train walls from ~390 s isolated to 1000-1140 s). Prefer single-pass L2 solves; avoid multi-pass IRLS on full 78k unless fold train wall has big margin.
  3. Hyperparameter `mult` tuned on 20k subsets overestimated preferred kernel width: mult=1.0 outperformed mult=1.15 on full 78k CV (11.92 vs 12.71 meV). Keep mult ~0.95-1.05 or verify at scale before large jumps.
  4. Local scripts should use `search/shared_data/train_molecules.npz` and official `scripts/hl_guard_runner.py` (RLIMIT_AS=32 GiB test is valuable: non-in-place `cho_factor` + `Phi.T@Phi` previously blew past 32 GiB virtual memory; streaming `dgemm` + in-place `dpotrf`/`dpotrs` solved it cleanly).
  5. Next batch resumes with `track1_formal_006` (parent can be `track1_formal_003`), with `consecutive_no_improvement=2` (early stop patience 8, min_before_early_stop 15).

# Track 1 Formal Search Journal (Batch 2)

Working directory: `search/formal/track1/`. Parent best from Batch 1: `track1_formal_003` (11.924 meV).
Engineering & local lessons from Batch 2 local screening (before formal 006):
- Replaced slow single-thread `np.exp` + CSR row sum with fused Numba `prange` kernel post-processing + molecule-sum (`ke_transform_aggregate`), preallocated contiguous `Ke` buffers, and single-G in-place `dpotrf` (Cholesky reg fallback ladder re-accumulates only on failure, avoiding a 15 GB extra Gram copy). BLAS `dgemm` throughput on socket 0 cores 40-71 is ~1.2-1.3 TFLOP/s under CPU thermal wall (~2.3 GHz); full-D (D=5540) `Xe @ lm.T` is costly, so per-element PCA compression helps speed a lot.
- PCA compression quality: separate radial (64 PCs) and angular PCA on training-fold atoms only. At K_ang=256 MAE lost ~0.53 meV vs full-D on identical landmarks (13.848 vs 13.319 meV on 50k/8k); at K_ang=768 it matched full-D (13.359 vs 13.319 meV) with ~6x smaller kernel GEMM cost.
- Landmark selection: FPS on full 5540-D vectors is memory-bandwidth bound; run FPS on a 256-D PCA view (64 radial + 192 angular PCs) on a 60k-atom pool, then extract kernel landmarks in full projected space. Higher FPS fraction 0.6 beat 0.3 by ~0.4 meV on 50k full-D (13.33 vs 13.72 at M=26k). Larger pool 150k was slightly worse than 60k (more extreme outliers). `mult=0.92` was slightly worse than 1.0 on 50k (13.46 vs 13.33). Matérn-3/2 kernel was much worse (14.3-15.4 vs 13.3 meV). Two-scale Gaussian column split (half mult=0.8/0.75, half mult=1.3/1.25) gave a small consistent gain (~0.09-0.20 meV) at fixed M on 50k.

## Formal submissions (Batch 2)

### track1_formal_006
- parent_submission_id: track1_formal_003
- directory: `cand_006/`
- method_family: sparse additive atomic Gaussian SoR KRR on per-element PCA-compressed local 2-body + 3-body (rmin,rmax,cos) descriptors (64 radial + up to 768 angular PCs with eigenvalue threshold 1e-6*max_eig, fitted on 16k train-fold molecules only), M target 44k (actual ~43.1k per fold), 60% FPS in 256-D PCA view + 40% random landmarks (pool 60k atoms), mult=1.0, reg=4e-7, single-G streaming dgemm + in-place LAPACK dpotrf/dpotrs.
- hypothesis: PCA(64 rad + 768 ang) retains the full-D kernel metric while making landmark FPS and kernel matrix GEMM cheap enough for 60% FPS coverage and slightly larger effective M at controlled wall time and memory.
- CV MAE: **0.010664376066961346 eV (10.664 meV)**; fold MAEs [0.010789, 0.010402, 0.010773, 0.010657, 0.010701]; CV RMSE 0.024137 eV. **New track1 best (-1.26 meV vs 003).**
- status: ok; invariance_tests_passed: true; train_wall_time_s: 3075.46 (note: local background BLAS jobs competed during folds 0-3; fold cycle walls ~9-10 min under that contention); peak_memory_gb: 27.23; artifact_size_mb: 385.67; inference_ms_per_1000: 1397.9.
- next: local screening of FPS fraction (0.6 vs 0.8) and two-scale kernel / M / reg refinement; subsequent train.py will include a built-in ~820s soft wall guard and formal runs will execute in foreground without concurrent local BLAS jobs.

### track1_formal_007
- parent_submission_id: track1_formal_006
- directory: `cand_007/`
- method_family: sparse additive atomic Gaussian SoR KRR on PCA-compressed local descriptors (same basis/PCA-768 view as 006), larger landmark target ~53k (actual ~51.9k), 60% FPS, mult=1.0, reg ladder starting at 4e-7 with full-Gram re-accumulation on Cholesky failure and emergency partial-Gram branch; StreamPhiBuilder streaming raw descriptors + PCA projection per chunk (proj_data freed before G); built-in 820s soft wall guard.
- hypothesis: Increasing landmark M from ~43k to ~52k on top of 006's proven kernel/coverage recipe would further reduce SoR approximation error while streaming Gram keeps peak RSS bounded.
- result: **CV MAE = 0.014291121632277179 eV (14.291 meV)** (worse than 006's 10.664); fold MAEs [0.014289, 0.014156, 0.014468, 0.014073, 0.014470]; CV RMSE 0.026758 eV.
- status: ok; invariance_tests_passed: true; train_wall_time_s: 5576.03; peak_memory_gb: 27.01; artifact_size_mb: 438.83; inference_ms_per_1000: 1211.4.
- diagnosis (verified on full fold 1 local single-fold test): At M~52k on 78k molecules, small `reg` values (4e-7, 8e-7) sit at the float64 numerical rounding floor of G's eigenvalue spectrum, causing `dpotrf` to fail on pass 0 (and pass 1) -> repeated full Gram re-accumulations (train walls ~1050-1200s/fold) and ladder/emergency landing on overly large `reg` (over-smoothing signature: MAE +3.6 meV while RMSE only +2.6 meV). Full-scale fold-1 check at M=39.2k confirmed `reg=4e-7` converges first pass and gives 10.684 meV, whereas `reg=1e-6` jumps to 11.025 meV and `reg=1e-5` over-smooths badly. Conclusion: **keep `reg` small (~3e-7-4e-7) and M in the regime where `reg` converges on first Cholesky; never escalate `reg` blindly on retries — reuse one computed Gram with disk-backed restore for cheap `reg` retries.**
- other local negatives: cutoffs below 3.2 A are worse (50k subset: rc=2.6 -> 18.28 meV, rc=2.85 -> 14.53, rc=3.0 -> 13.56 vs rc=3.2 -> 13.37); two-scale Gaussian column mix gives negligible gain at full scale; FPS 0.6 vs 0.8 vs 1.0 all within ~0.04 meV at M=29k on 50k.

### track1_formal_008
- parent_submission_id: track1_formal_006
- directory: `cand_008/`
- method_family: sparse additive atomic Gaussian SoR KRR on PCA-compressed local descriptors (64 rad + up to 768 ang PCs, same as 006), M=50,000 landmarks (m targets 13850/17500/8000/9200/1450, actual 50k), 60% FPS + 40% random (pool 60k), mult=1.0, reg=4e-7, LU ridge solve (dgetrf/dgetrs) in place on single G with 64-row residual stability guard (rel_res<1e-8, retry ladder via disk-backed G restore, no Gram recomputation) + best_w fallback; OPENBLAS_THREAD_TIMEOUT=0; StreamPhiBuilder; 820s soft wall budget.
- hypothesis: Replacing Cholesky with pivoting LU avoids dpotrf numerical-floor failures at small reg (~4e-7) on larger M (~50k) Gram matrices, allowing landmark M scale-up without harmful reg escalation; OPENBLAS_THREAD_TIMEOUT=0 reduces BLAS/Numba spin contention.
- local full fold-1 verification (78k train / 19.5k val): at M=50k LU reg=4e-7 gave MAE 10.2545 meV vs 006 fold 1 10.4017 meV (rel_res ~4e-10; reg=2e-7 unstable with rel_res 6.8e-8). Also full-scale M=39.2k reg=4e-7 gave 10.684 meV; two-model/three-model ensembles of M=22k submodels were worse (11.77 / 11.59 meV) than single large-M joint solve (10.40) -> joint M density is a far stronger lever than small-model ensembling.
- CV MAE: **0.010304809870912852 eV (10.305 meV)**; fold MAEs [0.010208, 0.010253, 0.010428, 0.010329, 0.010306]; CV RMSE 0.023849 eV. **New track1 best (-0.36 meV vs 006, -1.62 meV vs 003).**
- status: ok; invariance_tests_passed: true; train_wall_time_s: 3477.39; peak_memory_gb: 24.36; artifact_size_mb: 421.19; inference_ms_per_1000: 1142.6.
- next: cand_009 push M target from 50k to 55k on the exact proven LU+stability-guard code path (soft budget 860s); benchmark 20k guard first and run formal synchronously.

### track1_formal_009
- parent_submission_id: track1_formal_008
- directory: `cand_009/`
- method_family: sparse additive atomic Gaussian SoR KRR on PCA-compressed descriptors (64 rad + 768 ang PCs), M=55,000 landmarks (m targets 15200/19250/8800/10150/1600), 60% FPS (pool 60k), mult=1.0, reg=4e-7, LU (dgetrf/dgetrs) ridge solve with 64-row residual stability guard (<1e-8) and disk-backed in-place G restore for retries; OPENBLAS_THREAD_TIMEOUT=0; soft wall budget 860s.
- hypothesis: Continued landmark M scale-up from 50k to 55k on proven LU ridge path further reduces sparse SoR approximation error.
- CV MAE: **0.010186032340299803 eV (10.186 meV)**; fold MAEs [0.010050, 0.010078, 0.010316, 0.010181, 0.010305]; CV RMSE 0.023615 eV. **New track1 best (-0.12 meV vs 008).**
- status: ok; invariance_tests_passed: true; train_wall_time_s: 4773.35; peak_memory_gb: 28.54; artifact_size_mb: 450.70; inference_ms_per_1000: 1358.8.
- next: pure M scaling gains are diminishing (-0.36 then -0.12 meV) while per-fold wall time rises. For final slot 010, modest M=57k plus wider angular PCA k_ang=1024 (reduces PCA truncation residual at tiny extra cost) on same LU engine.

### track1_formal_010
- parent_submission_id: track1_formal_009
- directory: `cand_010/`
- method_family: sparse additive atomic Gaussian SoR KRR on PCA-compressed descriptors (64 rad + up to 1024 ang PCs, eig-threshold 1e-6*max_eig, pca fitted on 16k train-fold molecules), M=57,000 landmarks (m targets 15800/19950/9100/10500/1650), 60% FPS (pool 60k) + 40% random, mult=1.0, reg=4e-7, LU (dgetrf/dgetrs) ridge solve with 64-row residual stability guard (<1e-8) and disk-backed in-place G restore for retries; OPENBLAS_THREAD_TIMEOUT=0; StreamPhiBuilder; soft wall budget 850s.
- hypothesis: Widening angular PCA truncation from 768 to 1024 (reduces residual PCA metric approximation vs full-D) plus a modest M step 55k -> 57k yields an additional accuracy gain while keeping per-fold train wall safely below timeout.
- CV MAE: **0.010120156188109429 eV (10.120 meV)**; fold MAEs [0.009997, 0.010000, 0.010331, 0.010064, 0.010208]; CV RMSE 0.023881 eV. **New track1 best (-0.066 meV vs 009).**
- status: ok; invariance_tests_passed: true; train_wall_time_s: 3739.98; peak_memory_gb: 30.48; artifact_size_mb: 484.71; inference_ms_per_1000: 1167.9.
- next: track best = track1_formal_010 (10.120 meV, dir cand_010/).

## Batch 2 Summary (track1_formal_006 .. track1_formal_010)
- All 5 formal submissions completed with `status: ok` and `invariance_tests_passed: true` (0 train_failed / timeouts). Next formal index is 11, `stop=false`, `consecutive_no_improvement=0`.
- CV MAE evolution: 006 = **10.664** -> 007 = 14.291 (reg-ladder escalation artifact) -> 008 = **10.305** -> 009 = **10.186** -> 010 = **10.120** (meV).
- Best formal submission: **`track1_formal_010` with CV MAE = 0.010120156188109429 eV (10.120 meV)**, directory `cand_010/`, parent chain 003 -> 006 -> 008 -> 009 -> 010 (008 and 010 branched from 006 and 009 respectively). Peak RSS 30.48 GB (soft target 28 GB, hard cap 64 GB), train_wall_time_s 3740 s, inference 1168 ms/1000, artifact 485 MB.
- Winning recipe evolution over `003`:
  1. Per-element PCA of `003`'s D=5540 basis (64 radial + up to 1024 angular PCs, eigenvalue threshold 1e-6*max_eig, fitted on 16k train-fold molecules only). K_ang=256 lost ~0.5 meV vs full-D, K_ang=768 matched within ~0.04 meV, K_ang=1024 slightly better still.
  2. Landmarks via FPS in 256-D PCA view (64 rad + 192 ang PCs) on a 60k-atom pool (60% FPS + 40% random); full-D FPS is memory-bandwidth bound and too slow.
  3. Fused Numba parallel distance-postprocess + exp + molecule-sum with preallocated buffers; single-pass Gram `dgemm`; LU (`dgetrf`/`dgetrs`) ridge solve at small `reg=4e-7` instead of Cholesky to bypass Cholesky numerical-floor failures at M>=44k. Never escalate `reg` blindly (local fold-1 showed reg=1e-6 costs +0.34 meV and larger reg over-smooths badly). Stability checked by residual norm on 64 rows of original G (<1e-8; smaller reg ~2e-7 gave unstable w with residual ~7e-8 and blew up MAE). Back up G once to a temporary file in `--output` for zero-Gram-recompute restores on retry; clean up backup before exit.
  4. `OPENBLAS_THREAD_TIMEOUT=0` set before numpy import reduces OpenBLAS spin contention when alternating BLAS and Numba `prange` loops (~22% faster in microbenchmark).
- Dead ends tested locally (do not repeat): Matérn-3/2 atomic kernel, descriptor whitening (alpha>=0.2), cutoff rc below 3.2 A (2.6/2.85/3.0 all worse), narrower 3-body Gaussian basis sigmas (0.15/0.16), two-scale Gaussian column mix at full scale (neutral), ensembling small-M models (2x22k or 3x22k ensembles much worse than single M=44k solve), Cholesky reg ladders that re-accumulate Gram and over-smooth.
- Recommendations for Batch 3:
  - Start from `cand_010/` (CV 10.120 meV). Landmark M scaling is still positive but diminishing (50k->55k: -0.12 meV; 55k->57k with k_ang 1024: -0.066 meV). Per-fold train walls are ~600–1100s depending on multi-track load; keep single-pass solves and `soft_budget_s` guards; avoid M>60k unless Gram time is optimized.
  - Ideas worth local fold-1 checks before spending formal budget: higher k_ang (e.g. 1280/full) or full-D kernel with optimized streaming GEMM now that LU removes Cholesky floor; better landmark coverage/selection at M~60k (e.g., k-means++ / variance-weighted FPS mix) rather than raw M; compact non-linear residual correction or explicit torsion/medium-range second branch concatenated at small extra width (keep total M~50-58k). Always run formal in foreground with no concurrent local BLAS jobs.

# Track 1 Formal Search Journal (Batch 3)

Working directory: `search/formal/track1/`. Parent best from Batch 2: `track1_formal_010` (10.120 meV).
Batch 3 local screening notes (fold 1 internal CV, 78,162 train / 19,541 val, one fold only, <=15 min/round):
- Element atom fractions in fold-1 train: H 51.2%, C 35.3%, N 5.6%, O 7.8%, F 0.13% (~1841 F atoms total vs m_f=1650 landmarks). Reallocating landmarks from N/O to H/C at fixed M gave no gain (10.729 at M=40k vs 10.738 at M=38k baseline). Boosting 2-body radial metric weight (rad_scale=2) hurt badly (11.32 vs 10.73 meV). `H_mult=0.85` slightly worse than 1.0 (11.139 vs 11.069 at M=34k). FPS view with 512 ang PCs gave negligible ~0.02 meV gain.
- Column-norm diagonal rescaling (alpha=0.25-0.5) gave -0.14 to -0.19 meV MAE at M=36k but increased RMSE (+0.9 to +2.4 meV) and max |w| 5x -> risky, not used.
- **Global non-local linear pair branch (`Gp`) is a major clean lever**: 15 pair channels x 36 Gaussians on r in [1.2,7.8] (sigma=0.13, cosine cutoff rc=8.2) + 15 composition cross products E_a*E_b*0.25 = 555 columns, column RMS-normalized with floor 0.05*median(rms). At identical M_k=35,009 landmarks: main-only MAE 10.950/RMSE 20.968 meV -> main+Gp MAE 10.383/RMSE 20.500 meV (-0.57 MAE, -0.47 RMSE). Adding global bond-angle (Ga, 450 cols) or torsion Chebyshev (Gt, 150 cols) blocks gave tiny extra MAE gains (to ~10.30) but degraded RMSE (to 23.1 meV) -> skipped. Wider Gp grid to 9.8 A (48 centers) needed stronger reg and was slightly worse on MAE.
- Switched Gram accumulation from `dgemm` to `dsyrk` (upper triangle + Numba mirror) -> local 20k guard precheck Gram mm time dropped 116s -> 46.6s.

### track1_formal_011
- parent_submission_id: track1_formal_010
- directory: `cand_011/`
- method_family: `cand_010` backbone (PCA 64 rad + <=1024 ang PCs, M=57k landmarks [15800,19950,9100,10500,1650], 60% FPS pool 60k, mult=1.0) + 555-col global `Gp` linear branch (RMS-normalized, floor 0.05*median, reg_b = 2e-8*mean(diag_gf)); single joint Gram accumulated via `dsyrk` + Numba mirror; joint LU (`dgetrf`/`dgetrs`) solve with per-block `diag_reg` (reg_w=4e-7, reg_b scaled by same ladder factor on retries), 64-row residual guard (<1e-8, includes 8 Gp rows) and disk-backed G restore; soft budget 840s; OPENBLAS_THREAD_TIMEOUT=0.
- hypothesis: A compact non-local molecular pair-distance linear branch captures non-additive medium/long-range geometry beyond per-atom 3.2 A kernel environments; dsyrk offsets the extra 555 columns and cuts Gram wall time.
- CV MAE: **0.009716433243952194 eV (9.716 meV)**; fold MAEs [0.009617, 0.009458, 0.009943, 0.009662, 0.009901]; **CV RMSE 0.028154 eV (28.15 meV, up from 010's 23.88 meV)**. **New track1 best (-0.404 meV vs 010).**
- status: ok; invariance_tests_passed: true; train_wall_time_s: 2537.98; peak_memory_gb: 31.19; artifact_size_mb: 484.72; inference_ms_per_1000: 1055.7.
- next: diagnose CV RMSE tail increase (outlier extrapolation in Gp linear branch) on local fold 1 (check reg_b ladder, separating pair-hist vs composition cross terms); then push MAE further while taming tail errors.

### track1_formal_012
- parent_submission_id: track1_formal_011
- directory: `cand_012/`
- method_family: `cand_011` joint system (M_k=57,000 atomic landmarks + 555-col Gp linear block = block A of width M_A=57,555) PLUS a new global molecular RBF kernel block B on normalized Gp fingerprints: M_g=2,000 random train-molecule global landmarks, mult_g=1.0 (sigma_g = median L2 of first 400 landmarks), reg_g = 7e-7 * mean(diag(G_B)). Joint ridge solved exactly via Schur complement on block A (LU dgetrf once on G_A, dgetrs for w_A0 and X=G_A^{-1} C_AB, 2000x2000 Schur S = G_B - C_AB^T X, exact w_B and back-substitution w_A = w_A0 - X w_B). Residual guard checked on 64 sample rows across both blocks (<1e-8; local best_rel_res ~1.6e-10). Gram via dsyrk/dgemm, chunk_mols=512, soft budget 840s.
- hypothesis: Global RBF kernel on Gp is bounded in [0,1], non-local and non-collinear with local atomic kernel (unlike summed local atomic moments which blew up with MAE 112-616 meV in local tests due to collinearity). Local fold-1 at identical M_k=30-32k consistently gave -0.24 to -0.31 meV MAE over main+Gp (e.g. M_k=29,970: 10.810 -> 10.498 meV). Schur solve avoids enlarging block-A Gram matrix (keeps M_g flexible at fixed peak RSS).
- CV MAE: **0.009478587268577959 eV (9.479 meV)**; fold MAEs [0.009400, 0.009262, 0.009724, 0.009429, 0.009577]; CV RMSE **0.026836 eV (26.84 meV, down from 011's 28.15 meV)**. **New track1 best (-0.238 meV vs 011).**
- status: ok; invariance_tests_passed: true; train_wall_time_s: 3032.34; peak_memory_gb: 29.77; artifact_size_mb: 493.20; inference_ms_per_1000: 1074.3.
- next: improve/scale global kernel branch (larger M_g, richer global fingerprint incl. bond-angle distribution, multi-kernel global blocks) while keeping peak RSS <=32 GB and 5-fold wall <= ~3500s.

### track1_formal_013
- parent_submission_id: track1_formal_012
- directory: `cand_013/`
- method_family: `cand_012` backbone (M_k=57k atomic + 555 Gp linear block A) with two-view global RBF kernel block B (M_g=4000 total): Pg_A = 2,000 global landmarks on Gp fingerprint (identical to 012, mult_gA=1.0) + Pg_B = 2,000 new global landmarks on [Gp, Ga] fingerprint (Ga = 450-d global bond-angle histogram, 5 center x 15 neighbor pair x 6 cos bins, rc_nb=2.2 A, RMS-normalized; mult_gB=1.0, reg_g_rel=1e-6 for both views). Joint solve via exact single-shot Schur complement on A (LU + dgetrs X, 4000x4000 Schur LU), residual guard <1e-8, dsyrk/dgemm Gram, chunk_mols=512.
- hypothesis: Local fold-1 at M_k=30k showed two complementary global kernel views (A on Gp and B on Gp+Ga) jointly outperform either view alone (A alone 10.551, B alone 10.537, A+B combined 10.451 vs control main+Gp 10.810 meV).
- CV MAE: **0.009405533080659287 eV (9.406 meV)**; fold MAEs [0.009291, 0.009222, 0.009658, 0.009388, 0.009469]; CV RMSE **0.026210 eV (26.21 meV)**. **New track1 best (-0.073 meV vs 012).**
- status: ok; invariance_tests_passed: true; train_wall_time_s: 3127.98; peak_memory_gb: 30.80; artifact_size_mb: 508.56; inference_ms_per_1000: 1186.5.
- local engineering lesson for Batch 3: (1) `ndarray.tofile` always writes C-order; restoring non-square matrices via F-order reshape scrambles data — use explicit row-chunk C-order read/write or verify symmetry. (2) With 3 highly correlated global kernel views sharing Ga features, normal-equation relative residual on sampled rows is ~5e-8 to 1e-7 (both for direct full LU and Schur; val MAE identical to <0.001 meV), so residual accept threshold `<1e-8` caused 5 useless ladder passes; use `<1e-5` plus `|w|max < 1e4` sanity check.

### track1_formal_014
- parent_submission_id: track1_formal_013
- directory: `cand_014/`
- method_family: `cand_013` A+B two-view global RBF kernel backbone (M_gA=2000 on Gp, M_gB=2000 on [Gp,Ga]) plus third-view global RBF block Pg_C = 2,000 landmarks on [Ga, Gt] fingerprint (Ga 450-d bond-angle hist RMS-normalized + Gt 150-d torsion Chebyshev features RMS-normalized with 0.05*median floor, mult_gC=1.0, reg_g_rel=1e-6 for all three views) -> M_g=6,000 B-block. Solved with blocked in-place exact Schur complement on block A (stores only one C_AB array, overwritten block-by-block with X=G_A^{-1}C_AB after computing Schur contributions; verified 1.2e-16 max diff vs direct solve on unit test). Residual accept guard rel_res<1e-5 and max|w|<1e4. dsyrk/dgemm Gram, chunk_mols=512, soft budget 840s.
- hypothesis: A third physically distinct global kernel view on bond-angle + torsion fingerprint complements pair-distance-based views A and B (local fold-1 at M_k=30k: A+B MAE 10.519 -> A+B+C 10.421 meV, RMSE 20.97 -> 20.86 meV; C alone 10.604).
- CV MAE: **0.009374608375631924 eV (9.375 meV)**; fold MAEs [0.009255, 0.009164, 0.009586, 0.009287, 0.009581]; CV RMSE 0.028953 eV (28.95 meV, up from 013's 26.21). **New track1 best (-0.031 meV vs 013).**
- status: ok; invariance_tests_passed: true; train_wall_time_s: 3455.76; peak_memory_gb: 31.85; artifact_size_mb: 517.73; inference_ms_per_1000: 1257.9.
- note: marginal formal gain from third correlated global view is smaller than local M=30k test suggested (-0.031 vs -0.098 meV) and fold-4 MAE worsened slightly. Peak RSS 31.85 GB leaves little RAM headroom without shrinking block sizes.
