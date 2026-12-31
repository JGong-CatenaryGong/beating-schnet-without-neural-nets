# Deviations from the Original Plan and Official Download Path (Route B)

## D1. Target model and split (user-approved switch to Route B)
Original plan required training SchNetPack v2.3.0 `qm9_atomwise` (cutoff 5 A, `lr=5e-4`) from
scratch on a fresh 110k/10k split. This machine has **no CUDA GPU** (only nouveau-driven GT 730
display hardware and a BMC VGA device), and PyTorch CUDA training is unavailable. Classic SchNet
with official `patience=200` and `max_epochs=100000` on CPU would be extremely slow and uncertain.

Route B replaces the from-scratch target with the **public pretrained classic SchNet checkpoint**
released by the SchNet authors (`qm9_energy_U0`, cutoff 10 A, 128 features, 6 interactions,
50 Gaussians, trained with lr=1e-4 decay=0.8) and its **native `split.npz` partition** filtered to
characterized QM9 molecules:
- train: 97,703 molecules
- val: 9,748 molecules (sealed, never used for HL model selection)
- test: 23,380 molecules (sealed, one-shot final evaluation only)

To make the comparison stricter on HL than on the target:
- Target checkpoint was selected using its 10k val split and has cutoff 10 A.
- HL may fit parameters ONLY on the 97,703 `train_idx` molecules and may use ONLY internal
  5-fold CV on `train_idx` for model selection. It never sees `val_idx` or `test_idx`.

## D2. SchNetPack v2.3.0 source provenance
- Target tag `v2.3.0` resolves to commit `f75bd8575fabcb5c33d3c4a52047e1b5ddd178f9` (verified via
  GitHub refs API; matches planned prefix `f75bd8575fab`).
- `git clone` and `codeload.github.com` tarball downloads were extremely slow/truncated from this
  network, so `schnetpack==2.3.0` sdist was installed from PyPI (`external/schnetpack`). Its
  `qm9_atomwise.yaml`, `qm9.yaml`, `schnet.yaml`, and `pyproject.toml` were verified **byte-identical**
  (`cmp`) against `raw.githubusercontent.com/atomistic-machine-learning/schnetpack/v2.3.0/...`.

## D3. QM9 download mirror and label/coordinate precision
- Official SchNetPack QM9 figshare download URLs (`ndownloader.figshare.com`,
  `springernature.figshare.com`, `figshare.com/ndownloader/...`) returned HTTP 403 (`awselb/2.0`)
  or HTTP 202 with header `x-amzn-waf-action: challenge` (AWS WAF browser challenge) from this
  host's egress IP. Therefore figshare files could not be fetched programmatically without a browser.
- QM9 structures and labels were obtained from DeepChem's MoleculeNet mirror
  (`https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/molnet_publish/qm9.zip`, sha256 in
  `data_manifest/dataset_manifest.json`), which contains `gdb9.sdf`, `gdb9.sdf.csv`, `QM9_README`:
  - `u0` in Hartree parsed from CSV **full-precision decimal strings as float64**.
  - Positions in Angstrom read from SDF (4 decimal places) as **float64**.
- Original raw molecule indices `i` in `0..133884` were cross-checked via PyG's `qm9_v3.zip`
  (`idx` field). Across all 130,831 characterized molecules:
  - `SDF title == CSV mol_id == PyG name` (e.g. `gdb_1`)
  - `SDF atomic numbers == PyG z` (exact for every molecule)
  - max `|pos_sdf - pos_pyg_float32|` = `4.76e-7` Angstrom (pure float32 representation rounding)
  - max `|u0_ha*27.211386246 - pyg_u0_float32|` = `0.0017` eV (pure float32 label rounding in PyG)
- Uncharacterized list: derived as `set(range(133885)) - set(pyg_idx)`, giving exactly 3,054
  indices — matching SchNetPack's documented 3,054 uncharacterized count. Stored at
  `data_manifest/uncharacterized_1based.txt`.
- Note: SDF coordinates have 4 decimals (<= 5e-5 A rounding vs original 6-decimal xyz). Both the
  public SchNet target and HL receive **identical** coordinates, so this is a shared input
  representation with no asymmetric advantage. Labels are exact float64 without float32 rounding.
- Labels in `energy_U0` eV are read via SchNetPack's `load_dataset(..., property_units={'energy_U0':'eV'})`
  using SchNetPack's own `Ha -> eV` conversion factor `27.211386024367243`.

## D4. Public checkpoint extraction and inference environment
- Public `best_model` is a 2019 PyTorch legacy pickle referencing old `schnetpack` classes.
  `src/baselines/public_schnet.py` unpickles it with a restricted `Unpickler` that maps legacy
  `schnetpack` classes to inert `_LegacyObject` attribute containers (never executing legacy
  package code), copies tensors into a clean pure-PyTorch `PublicSchNet` module, and runs on CPU.
- Forward formula verified: filter MLP `Linear(50->128) -> ShiftedSoftplus -> Linear(128->128)`;
  CFConv `Linear(in2f, no bias) -> neighbor sum -> Linear(f2out) + ShiftedSoftplus -> Linear(dense)`
  with residual connection; head `Linear(128->64) -> ShiftedSoftplus -> Linear(64->1)`;
  ScaleShift (`std=0.1897`, `mean=-4.2440`) plus per-element `atomref` (H=-13.6131, C=-1029.8632,
  N=-1485.3025, O=-2042.6112, F=-2713.4849 eV) and sum aggregation.
- Verification metrics: full `val_idx` MAE = **11.1822 meV** (0.011182 eV), matching classic SchNet
  QM9 U0 benchmark literature (~11.3 meV). Invariance check (permutation + random rotation +
  translation): max prediction deviation `4.55e-13` eV; batch vs single-molecule diff `0.0`.
- Public SchNet's predictions on `val_idx` and `test_idx` were computed once and **sealed inside**
  `frozen_data/eval_bundle.enc`. Test MAE of the target was never printed or logged in plaintext.

## D5. Container resource and isolation constraints
- Running as `uid=1000` inside a restricted container: `no_new_privileges` set (sudo unusable),
  no docker/podman, user-namespace `unshare -Ur` denied, POSIX named semaphores (`/dev/shm/sem.*`)
  denied (`SemLock` PermissionError), `/dev/shm` file writes denied, cgroup files read-only.
- Mitigations implemented:
  1. Test and val geometries/labels/target predictions are encrypted at rest with **AES-256-GCM**
     (`frozen_data/eval_bundle.enc`, 12-byte nonce prepended, AAD `route-b-eval-bundle-v1`).
  2. Decryption key is temporarily placed at `key_handover/EVAL_KEY.hex` (`0600` permissions)
     **only until handover**. Before Stage 3 (HL pilot) and formal HL search, the user MUST move
     the key off this machine and delete the local file. Formal HL is blocked while the key file exists.
  3. HL train pack (`search/shared_data/train_molecules.npz`) contains ONLY `train_idx` molecules
     and assigns sequential IDs `0..97702`, NOT original QM9 `gdb` indices — preventing inference
     of test-set membership by set complement.
  4. Outer HL runner will enforce `sys.addaudithook` path bans (`frozen_data/`, `key_handover/`,
     `data/raw/`, `.venvs/spk/`, etc.) and AST static scans banning network modules and torch.
  5. Original per-candidate memory budget (256 GB) exceeded physical RAM (251 GiB) and POSIX
     semaphore-based process pools fail; per-candidate budget set to 32 CPU cores / 64 GiB RAM
     and max 2 concurrent candidate trainings. Parallel CPU work uses threads (PyTorch/NumPy/SciPy
     BLAS release GIL) or subprocess pipes instead of `multiprocessing.SemLock`.

## D6. Toolchain inside workspace
All tools installed inside workspace to comply with `workspace-write` sandbox:
- `.tools/uv`, `.tools/bin/micromamba`, `.tools/gitenv/bin/git` (2.56.1), `.tools/uv-python` (CPython 3.12.16).
- `.venvs/nonnn`: numpy 2.5.5, scipy 1.18.1, scikit-learn 1.10.0, ase, numba (NO torch).
- `.venvs/spk`: torch 2.16.0+cpu (CUDA unavailable), schnetpack 2.3.0, used ONLY for data prep and target inference.

## D7. Cross-track prompt hint migration during post-snapshot Stage 4 search

- **Original expectation**: track-level isolation across directories, session logs, and method ideas (§5.1 of the technical report describes fresh independent tracks prohibited from reading other tracks' directories). Filesystem and runtime isolation guardrails remained enforced.
- **Observed deviation (discovered and disclosed 2026-12-30)**: verbatim audit of DSH subagent session prompts showed the outer orchestrator (Lead) embedded feature/method ideas learned from one track into three later next-batch prompts of other tracks:
  1. Track 2 → Track 1 (prompt created `2026-12-29T15:19:57Z`, Track 1 batch 4): graph-hop topology descriptors hint; adopted in Track 1 from `formal_016` (linear `Gtopo`) and refined into RBF view in `formal_018`/`019`.
  2. Track 2 → Track 1 (prompt created `2026-12-30T00:45:45Z`, Track 1 batch 5): train-residual prediction clipping `[min_train_res - margin, max_train_res + margin]` with example `margin=0.5 eV`; adopted in Track 1 from `formal_021` (`021`–`024` CV MAE 9.140 → 8.937 meV, `021` CV RMSE 26.83 → 20.80 meV).
  3. Track 1 → Track 2 (prompt created `2026-12-30T02:07:24Z`, Track 2 batch 7): hop-stratified pair distribution (`1-2/1-3/1-4/long-range`) plus global shape moment ideas; adopted in Track 2 from `formal_031` (`topo_pair.py` plus global-shape features, `031`–`034` CV MAE 9.331 → 9.031 meV).
- **Track 3 check**: prompts for Track 3 batches 1–6 derived from Track 3's own `JOURNAL.md` and compute/budget rules; no cross-track feature hints were adopted in its winning trajectory (`015`–`028`, best `028` at 12.893 meV).
- **Impact boundary**:
  - **Phase-1 locked-test snapshot models are unaffected by cross-track prompts**: `track3_formal_015` (`09:56:34Z`), `track1_formal_014` (`13:37:13Z`), and `track2_formal_022` (`13:37:15Z`) all completed on 2026-12-29 before the earliest cross-track prompt (`15:19:57Z`).
  - Test labels on the host remain encrypted and untouched by HL agents, `EVAL_KEY` stays off-machine, non-neural and train-only parameter fitting rules are unchanged, and pre-declared CV-based winner selection and stopping budgets were **not** modified after this audit.
  - **What changes is narrative framing of post-snapshot trajectories**: they must be described as orchestrated multi-track evolutionary search with documented cross-track idea migration, not three fully independent blind trials from start to finish. New confirmatory test claims for post-snapshot candidates require a fresh non-reused test partition and selection rules fixed before unblinding.
- **Remediation & full evidence**: full verbatim prompt quotes, session timestamps, and lineage cross-checks are in [`formal_cross_track_hint_audit.md`](formal_cross_track_hint_audit.md). Orchestrator rules were updated so subsequent batch prompts contain only each track's own `JOURNAL.md` history plus generic compute/budget discipline.

## D8. Stage-5 final unblinding on host and test-set reuse (2026-12-31, after all HL stopped)

- **All formal HL search had finished** before unblinding: all three tracks stopped naturally at the 40-submission hard cap (last formal completion `2026-12-31T03:50:57Z` UTC; no HL processes remained running).
- **Pre-unseal freeze anchor**: `FINAL_FROZEN_MANIFEST.json` (`generated_utc` = `2026-12-31T05:32:03Z`) was committed in workspace git commit `9cbc7ea0ed1bb8d2c4638f5b58e3d045fee96273` and annotated tag `stage5-frozen-pre-unseal` at `2026-12-31T13:32:18+08:00` Beijing time, with file SHA-256 `52e07db50918ae3aa77c85cb66f007c15042381e154be2c09e75324c9e2de9f8` (byte-identical copy in this repository root). One-shot evaluation results were first committed at `15:11:30+08:00` (`c2365f1`, **1 h 39 min later**).
- **Local unblinding with custodian key after search completion**: The custodian supplied `EVAL_KEY` to run `scripts/06_evaluate_frozen.py` **on this host machine** (`results/final/`). `test_y_true_ev.npy` and per-molecule predictions were written to `results/final/predictions/` for audit; `07_verify_results.py` independently recomputed all MAE/RMSE and 10,000-repeat paired bootstrap CIs with **max MAE discrepancy 0.0**. The local `key_handover/EVAL_KEY.hex` file was removed afterward, and formal HL never resumed. Because search and winner selection (CV-only) were complete before key entry, so **no second-unblinding test information** could flow back into training, search, or model selection (Phase-1 aggregate results had already been evaluated and published during later post-snapshot rounds; subagent formal feedback remained CV-only).
- **Test partition reuse disclosure**: `test_idx` was now decrypted/evaluated for the **second** time in the project (first on external machine `DBL` for Phase-1 pre-unblinding snapshots under GitHub tag `snapshot-v1-pre-unblinding`; second here for the Stage-5 40-round winners). Stage-5 results must therefore be reported as the CV-selected final models evaluated on the reused locked test partition with pre-unseal frozen manifests — **not** as a fresh never-before-unsealed test draw. Phase-1 first-unblinding results are retained unchanged alongside Stage-5 results.
- **Publication of `EVAL_KEY.hex` post-search**: Since all HL search and model selection have permanently ended, publishing `EVAL_KEY.hex` (SHA-256 `a3fe50e5b62919249e60cfb9fc0a395f413eed74eca100dcca8adc90965ab294`) as a GitHub Release asset no longer risks leaking test feedback into search; it enables external one-command verification with `evaluate_final.py`.
- **Unblinding interruption note (verbatim from workspace deviations log)**:

## 12. Final evaluation harness relative-path fix (2026-12-31, post-unseal-start, zero metrics computed)
On the first invocation of `scripts/06_evaluate_frozen.py` with a relative `--output-dir results/final`,
decryption succeeded, `06` saved the reference target predictions and `test_y_true_ev.npy`, and launched
the first frozen model's `predict.py`. Because `run_predict_script` sets `cwd=sub_dir` while passing the
unresolved relative `pred_out` path, the first model's `predict.py` raised `FileNotFoundError` at `np.save`
**after computing all predictions in memory and before writing any prediction file or computing any MAE**.
`finally` removed the private `/tmp` geometry directory; `final_metrics.json` was never written and no model
metric was printed or computed. No frozen model code, weights, or hashes were modified. We fixed only
`scripts/06_evaluate_frozen.py` (`out_dir = Path(args.output_dir).resolve()`) and removed the partial
`results/final/` directory so the clean re-run writes fresh files with absolute paths.
