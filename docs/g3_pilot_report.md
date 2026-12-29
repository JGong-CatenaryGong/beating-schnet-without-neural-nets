# Gate G3 Report — HL Pilot (Stage 3 Pre-run)

Date: 2026-12-28

All pilot sessions used ONLY `train_molecules.npz` internal folds and `.venvs/nonnn` (no torch). Formal 40-per-track budget is untouched by pilot (`mode=pilot` recorded separately in `lineage/submissions.jsonl`).

## Pilot results (feedback metric = mean CV MAE on internal folds 0 and 1)

| Track | Submission ID | Status | CV MAE (meV) | Invariance passed | Train wall (2 folds, s) | Peak RSS (GB) |
|---|---|---|---:|---|---:|---:|
| track1 | track1_pilot_01 | ok | 28.08 | True | 94.9 | 10.93 |
| track1 | track1_pilot_02 | ok | 23.46 | True | 198.5 | 18.98 |
| track1 | track1_pilot_03 | ok | 5590558.51 | True | 388.9 | 19.29 |
| track1 | track1_pilot_04 | ok | 22.74 | True | 342.1 | 19.29 |
| track2 | track2_pilot_01 | ok | 24.65 | True | 59.6 | 19.03 |
| track2 | track2_pilot_02 | ok | 20.90 | True | 221.1 | 19.43 |
| track3 | track3_pilot_01 | ok | 87.94 | True | 59.1 | 4.56 |
| track3 | track3_pilot_02 | ok | 34.24 | True | 105.3 | 5.67 |
| track3 | track3_pilot_03 | ok | 26.61 | True | 97.6 | 5.68 |

## Best pilot per track (for context only; formal tracks start fresh per frozen protocol)

- **track1**: best `track1_pilot_04` = **22.74 meV** (MBTR k2+k3 block-scaled descriptors + whitened Nystrom Gaussian KRR, 2-model ensemble). Pilot_03 had an atomref-division bug producing 5590 eV MAE (passed symmetry & finiteness checks; surfaced via fold MAE).
- **track2**: best `track2_pilot_02` = **20.90 meV** (3-model fixed convex ensemble of sparse atomic power-spectrum ridge models on induced atomic environments; end-to-end float64).
- **track3**: best `track3_pilot_03` = **26.61 meV** (3-body invariant radial/angle features + linear Ridge + whitened PCA + Gaussian KRR on residual).

## Gate G3 checklist

| Requirement | Status | Evidence |
|---|---|---|
| Three independent agent environments run | PASS | 3 independent subagent sessions (`hl-track1/2/3`) in isolated `search/pilot/trackX/` dirs with disjoint 32-core CPU ranges; all completed 2–4 formal pilot submissions each |
| Submission, freeze/snapshot, CV validation, lineage automated | PASS | `scripts/run_hl_submission.py` snapshots code with SHA-256, audits AST/artifacts, runs guarded fold CV, runs invariance/order checks, appends `submissions.jsonl`. Rollback supported by reusing any earlier snapshot in `lineage/snapshots/<id>/` |
| Candidates cannot read test data | PASS | Test geometries/labels AND target test predictions are AES-256-GCM sealed; keys verified deleted off disk; all plaintext full-dataset QM9 files sealed in `raw_assets_sealed.tar.enc`; runtime `sys.addaudithook` blocks protected paths, network, subprocesses. All 3 tracks explicitly confirmed no forbidden path access, no network, no shared file edits (verified `git status` only shows outer runner's lineage append) |
| Non-neural audit workflow executable | PASS | `scripts/verify_nonnn_audit.py` hard-rejects torch/schnetpack/network imports and `.pt/.ckpt/.pkl` files and object arrays; pilot_03's code bug showed outer runner relied on MAE — now mitigated (see fixes) |
| Runtime budget sanity | PASS (with fixes below) | All valid pilots fit in 47–190 s train per fold (budget ~20–25 min/fold) and peak RSS 4.6–19.4 GB (< 64 GB per-process cap) |

## Issues discovered in pilot and fixes applied BEFORE formal Stage 4

1. **RLIMIT_CPU false-kill of multi-threaded BLAS/Numba** (600 CPU-s cap with 32 threads = ~19 s wall): fixed in `hl_guard_runner.py` to `32 x wall_timeout_s`; wall timeout enforced via subprocess timeout.
2. **Numba parallel `/dev/shm` semaphore warning**: fixed by setting `NUMBA_THREADING_LAYER=workqueue` in guard child env.
3. **Physical RAM sharing vs global OOM**: cgroup `memory.max` is `max`, physical RAM is 251 GiB and concurrent local side experiments + baselines hit **247.3 GB peak**, causing 1 global OOM kill (track3 lost a local test process). Mitigation: pilot tracks notified to run max 1 heavy local experiment at a time with peak RSS <=16 GB; formal task spec tightened to recommend typical candidate peak <=32 GB and local side tests <=16 GB; formal per-candidate cap 64 GiB RLIMIT_AS.
4. **OpenBLAS multi-thread spin-wait stalls on shared CPU**: B1 solve stage exhibited pure userspace spin (0 voluntary context switches). Fixed for baseline runs by setting `OPENBLAS_NUM_THREADS=1` for small matrix BLAS while keeping `OMP_NUM_THREADS` for Fortran kernels. Task spec advises controlling BLAS threads with `threadpool_limits`.
5. **`val_mae_ev` default `0.0` on early failure**: fixed to `None` on initialization (failed runs can never masquerade as best CV score; winner selection must also filter `status == 'ok'`).
6. **Implausible energy-offset bugs passing `status=ok`**: added `--max-plausible-mae-ev` default **5.0 eV** gate; fold holdout MAE > 5.0 eV marks `status=implausible_mae` and halts remaining folds (still counts as one formal submission toward budget).
7. **float32 symmetry tolerance**: documented in `TASK_SPEC.md` that float32 feature/kernel intermediates can produce ~3e-5 eV symmetry deviation (>1e-5 atol); float64 end-to-end recommended.
