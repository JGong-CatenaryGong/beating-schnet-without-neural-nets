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
