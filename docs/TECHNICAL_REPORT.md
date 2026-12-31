# Heuristic Learning for Non-Neural Molecular Energy Prediction: Autonomous Program Search Reaching Sub-10 meV Cross-Validation MAE on QM9 and Challenging Classic SchNet

> **Update (2026-12-31 — Stage-5 final results published)**: Formal HL search has completed at the 40-submission cap on all three tracks. The final pre-specified CV-selected primary (`track2_formal_040`) achieved locked-test MAE **9.216 meV** vs public SchNet **11.540 meV** (paired 95% CI [−2.821, −1.741] meV) in a **final read-only evaluation on the reused `test_idx` partition** of CV-selected frozen models (supporting evidence on a twice-unblinded partition; Phase-1 results below remain the first-unblinding confirmatory evaluation). See **README Section 1** and **[`docs/FINAL_EVALUATION_REPORT.md`](FINAL_EVALUATION_REPORT.md)** (plus `docs/final_metrics.json`) for final results, and README Section 3 for how Phase-1 snapshots serve as the first-unblinding anchor. The body of this technical report below documents the **Phase-1 frozen snapshot experiment**.
>
> **Status of this document**: Phase-1 technical report with one-shot locked-test evaluation of pre-frozen CV snapshots (snapshot freeze: **2026-12-29T14:11:16Z** UTC; evaluation completed: **2026-12-29T17:01:58Z** UTC).  
> **Evaluation provenance**: Snapshot models were selected by training-pool 5-fold CV and refitted on all 97,703 training molecules before test unblinding. The encrypted evaluation bundle (SHA-256 `34c17b44c9d038c36d5a67dea09e801f5d2c16da569284a4cc89bd470647297f`) was decrypted in memory **on a separate machine** using the custodian's off-machine key; plaintext test labels were never written to disk or returned to the machine running ongoing HL search. All frozen model and code SHA-256 hashes were verified before inference.

**Authors**: Junyi Gong (Shenzhen MSU-BIT University)  
**Repository / frozen artifacts**: https://github.com/JGong-CatenaryGong/beating-schnet-without-neural-nets (pre-unblinding freeze tag `snapshot-v1-pre-unblinding`, post-test results tag `v1.0.0`; artifact and code SHA-256s in Section 11)

---

## Abstract

Heuristic Learning (HL)—using coding agents to iteratively modify programs rather than optimizing neural network weights via gradient descent—has recently been shown to produce non-neural programs that rival or exceed neural models in image classification and image generation. In this report, we present a preliminary study of HL for **quantum-chemical molecular energy prediction** on the QM9 benchmark, targeting raw `energy_U0` in electronvolts (eV) measured by per-molecule mean absolute error (MAE).

We design a non-neural program-search protocol with strong information isolation: three coding-agent tracks start from identical task specifications in separate filesystem-isolated workspaces under a strict non-neural constraint, receiving only **internal 5-fold cross-validation (CV) metrics computed on a 97,703-molecule training pool**. (Subagent sandboxes never accessed other tracks' files, but an audit disclosed orchestrator-level cross-track prompt hints in later post-snapshot rounds — see §5.1 and `docs/formal_cross_track_hint_audit.md`; all frozen snapshot models reported below predate those prompts.) Neither the public SchNet validation labels (9,748 molecules) nor the sealed test set (23,380 molecules) are accessible to HL agents. Feedback returned by an outer evaluator contains only aggregate CV statistics, never per-molecule predictions or residuals. Candidate code runs inside a deep-learning-free Python environment (`torch` not installed) protected by runtime Python audit hooks.

At the snapshot of this draft, across formal 5-fold CV evaluations on the training pool (78,162 training labels per fold):
- **Track 1** converged on a sparse additive local atomic Gaussian kernel combined with **non-local multi-view global kernel branches**, reaching a 5-fold CV MAE of **9.375 meV** (`track1_formal_014`).
- **Track 2** converged on a linear-in-features basis ensemble of multi-body basis expansions combining SOAP-like power spectra with **ring-topology-resolved and improper four-body torsion bases**, reaching **9.813 meV** (`track2_formal_022`).
- **Track 3** (an independent session converging to a broad Matérn/Gaussian local kernel family) reached **14.673 meV** (`track3_formal_015`).

These CV results are substantially lower than our fixed classical reference baselines—Bag of Bonds + Nystrom KRR (**89.84 meV** 5-fold CV) and an FCHL + Nystrom KRR baseline (**56.31 meV** on an internal fold-0 holdout)—and lower than the validation MAE of the public classic SchNet checkpoint (**11.182 meV** on its own held-out validation partition). On a double-retraining audit of a frozen candidate snapshot, independent fresh processes produced **bit-identical model weights and predictions (maximum difference = 0.0)**, contrasting with stochastic non-convex gradient training. We further analyze model state sizes, deterministic optimization, self-debugging episodes recorded in search lineage, and non-neural alternatives' position relative to modern quantum machine-learning benchmarks.

**Final one-shot locked-test comparison against classic SchNet**: On the locked `test_idx` partition (N = 23,380 molecules, evaluated once for these pre-frozen snapshot models), the public SchNet target achieved MAE **11.540 meV** (RMSE 30.068 meV). The pre-specified primary HL model (`track1_formal_014`, refitted from frozen snapshot `track1_winner` and selected by training-pool 5-fold CV prior to unblinding) achieved test MAE **10.074 meV** (RMSE 68.797 meV). The paired mean MAE difference (HL minus target) is **-1.466 meV**, with a 10,000-repeat paired bootstrap 95% percentile confidence interval of **[-2.074, -0.713] meV** (bootstrap seed 20261228). The pre-specified primary success criterion (lower test MAE than target AND 95% CI upper bound < 0) is **MET**.

**Featured compact linear model (Track 2)** — highlighted in this work on parameter-efficiency, inference-speed, and interpretability grounds: Track 2 (`track2_formal_022`, linear-in-features Ridge/Huber-IRLS (with bounded ensemble aggregation) over analytic many-body power-spectrum and ring-resolved torsion bases) achieved one-shot test MAE **10.443 meV** (test RMSE 57.209 meV), paired MAE difference vs SchNet **-1.097 meV** with 95% bootstrap CI **[-1.570, -0.562] meV** — independently and significantly beating SchNet as well. Its entire learned state is **170,000 floating-point linear weights (1.36 MB FP64; ~0.68 MB FP32)**, fitting in **13.87 MiB** on disk even before lossless index compaction (~1.97 MB compacted, vs 517.89 MiB for Track 1's prototype kernel model) and only ~0.37× SchNet's 455,909-parameter count. On the evaluation CPU it predicted test + validation molecules in 73.2 s total (test 61.7 s, val 11.5 s) vs 102.1 s for Track 1 (test 74.1 s, val 28.0 s). *Transparency note*: under the pre-registered CV-only selection rule (`primary_model_name` in `snapshot_manifest.json`), `track1_winner` was designated the formal statistical primary and its pre-specified primary test result (MET) is reported unchanged above and in Table 3. Highlighting Track 2 is a disclosed post-evaluation narrative emphasis based on model size, efficiency, and linear interpretability — not cherry-picking a winning test outcome over a losing one, since both models satisfy paired significance against SchNet on `test_idx`.

---

## 1. Introduction and Motivation

### 1.1 Context: Heuristic Learning and rapid domain expansion

In late December 2026, Jiayi Weng's essay *Beating Neural Nets with Code* popularized **Heuristic Learning (HL)**: instead of training a neural network through gradient descent, an outer coding agent proposes, tests, and edits non-neural programs based on scalar feedback, leaving behind an executable policy that runs without a neural network or gradient descent. Weng demonstrated this paradigm on ImageNet classification (Fisher vectors + ridge regression reaching 66.0% Top-1, above AlexNet's 56.5%) and other tasks.

Within days, related results began to appear across domains. On December 28, 2026, Miles Cranmer reported a 154-byte MNIST classifier (with weights) achieving 95% accuracy found with an LLM agent and symbolic regression. On December 29, 2026 (repository created 2026-12-29T06:37:39Z), Wu, Wang, Wei, and Mireshghallah released *Coding Agents Are Capable Generative Models*, demonstrating non-neural single-pass image generation on CIFAR-10 (FID-5K 17.23 on 5,000 locked test images, compared to DDPM 100-step FID 19.11, with a 15 MB program and 0.03 s/image on one CPU core) and ImageNet 64×64.

These studies suggest that HL's domain reach is expanding quickly. However, quantum chemistry and molecular machine learning differ from benchmark image classification in ways that demand stricter experimental design:
1. Labels come from electronic-structure theory (DFT) and carry meaningful units, atomic reference conventions, and smooth physical symmetries (permutation, translation, rotation invariance).
2. Classical machine learning (e.g., kernel ridge regression with molecular descriptors) has a long history in quantum chemistry, so demonstrating value requires distinguishing **three different claims**: (i) beating a specific classic neural model, (ii) beating ordinary off-the-shelf non-neural baselines, and (iii) outperforming human-designed state-of-the-art non-neural representations. These must not be conflated.
3. Adaptive search by a coding agent creates strong risks of test-set leakage and validation overfitting unless isolation and evaluation are enforced externally and mechanically.

### 1.2 What this study asks—and deliberately does not ask

**Primary Phase-1 question**: Under frozen task definitions, identical input `(z, pos)` geometry, identical raw `energy_U0` labels in eV, and a strict non-neural, non-pretrained constraint on final models, can an automated coding-agent search develop a non-neural program that **exceeds the public classic SchNet checkpoint** on a locked, untouched test set?

We also measure fixed non-neural reference baselines (B0: Bag of Bonds + KRR; B1: FCHL + KRR) to test whether HL merely reproduces standard descriptor-plus-KRR practice.

**Explicit non-goals for Phase 1** (following our pre-registered scope):
- We do **not** attempt to beat modern QM9 state-of-the-art neural models (which reach ~3.4 meV `U0` MAE) or the best published non-neural full-KRR models (~4.2 meV `U0` MAE).
- We do **not** claim that neural networks are unnecessary for molecular machine learning in general, nor that our models extrapolate better to unseen chemistry or non-equilibrium geometries, nor that we discovered new quantum-mechanical laws.
- Because the outer coding agents are themselves large language models (neural networks), we never claim that "no neural network was involved in the research process"—only that **the final trained prediction programs contain no neural network and use no pretrained neural representations**.

---

## 2. Benchmark Landscape (Verified Literature Coordinates)

To position our results honestly, Table 1 summarizes published QM9 `U0` (ground-state internal energy / atomization energy, per-molecule MAE) accuracies from verified sources. Note that these literature numbers come from **different random splits and training set sizes** and are listed only as landscape coordinates, not as paired controlled comparisons. Invariance of MAE to subtracting and re-adding the same atomic reference constants implies that atomization-energy MAE and raw `U0` MAE are numerically comparable when offsets are applied consistently.

**Table 1. Published QM9 `U0` MAE reference points (landscape coordinates; differing splits).**

| Method | Type | Train size / split | Reported MAE (`U0`) | MAE in meV | Key source / conditions |
|---|---|---|---:|---:|---|
| Classic SchNet (Schütt et al. 2017; public checkpoint) | Neural GNN | ~97.7k effective train (native 100k raw split filtered) | — (val MAE measured locally: 0.011182 eV) | **11.182 meV (local val)**; literature ~11.3 meV | SchNet authors' public `qm9_energy_U0` checkpoint (`cutoff=10 Å`, 128 features, 6 blocks) |
| Classic SchNet (early benchmark tables) | Neural GNN | ~110k | ~0.26–0.32 kcal/mol | **~11.3–14 meV** | Schütt et al.; standard benchmark tables (e.g., DimeNet) |
| BoB + KRR (literature full KRR) | Non-neural | QM9 large splits | 1.5 kcal/mol | **~65 meV** | Faber et al., compiled in Wiley review (Int. J. Quantum Chem. 2021, 10.1002/qua.26870) |
| Compact linear ridge (SSB basis) | Non-neural linear | 107,800 | 0.78 ± 0.02 kcal/mol | **~33.8 meV** | Zeni, Rossi, Glielmo, & De Gironcoli, J. Chem. Phys. 154, 224112 (2021), arXiv:2105.11231 |
| FCHL19 + KRR (universal hyperparams) | Non-neural | 20,000 / 75,000 (5-fold CV) | 0.47 / 0.25 kcal/mol | **20.4 / 10.84 meV** | Christensen et al., *FCHL revisited*, arXiv:1909.01946 |
| FCHL18 + KRR | Non-neural | 20,000 / 75,000 (5-fold CV) | 0.30 / <0.25 kcal/mol | **13.0 / <10.84 meV** | Christensen et al. (arXiv:1909.01946), best MAE among compared KRR models at max split |
| **Wigner Kernels (non-neural SOTA)** | Non-neural full KRR | **110,000** (16 random splits) | **4.2 ± 0.3 meV** (JCP Table II); 4.3 ± 0.1 meV (preprint) | **~4.2 meV** | Bigi, Pozdnyakov, Ceriotti, J. Chem. Phys. 161, 044116 (2024) / arXiv:2303.04124; full non-sparse KRR, local additive Wigner body-ordered kernel |
| PaiNN / DimeNet++ | Neural GNN | 110,000 (standard split) | ~5.85–5.9 / ~6.3 meV | **~5.9 / ~6.3 meV** | Standard QM9 tables (PaiNN, DimeNet++) |
| TensorNet | Neural | 110,000 (averaged splits) | 3.9(1) meV | **3.9 meV** | Simeon & De Fabritiis, TensorNet (NeurIPS 2023 Table 1; 4.0M parameters) |
| Allegro | Neural | 110,000 | 4.7 meV | **4.7 meV** | Musaelian et al. (17.9M parameters) |
| **GotenNet-L (strong from-scratch pure-geometry reference)** | Neural | **110,000** | **3.37 meV** | **~3.37 meV** | Aykent & Xia, ICLR 2025 (non-hat `U0` MAE; Table 8's 18.3M params belong to shared-coefficient GotenNet-L̂, whose `U0` is 3.67 meV; non-hat param count not listed) |

**Key takeaway from the landscape**: Classic SchNet (~11 meV) is a **historical milestone, not modern SOTA**. Both non-neural methods (Wigner Kernels ~4.2 meV; expert KRR with FCHL18 ~<10.8 meV at 75k training) and modern geometric neural networks (GotenNet-L ~3.37 meV) already exceed classic SchNet. Consequently, our Phase-1 milestone is specifically **whether an agent-searched non-neural program can exceed classic SchNet on a locked paired test set and exceed ordinary fixed non-neural baselines**, not whether non-neural methods as a whole can reach ~4 meV.

---

## 3. Task Definition, Data Provenance, and Frozen Partitions (Route B Protocol)

### 3.1 Why Route B: hardware constraint and target choice

Our compute node has **no CUDA GPU** (192 physical / 384 logical AMD EPYC CPU cores with AVX-512, ~251 GiB physical RAM, no root privileges inside a restricted container, `/dev/shm` POSIX named semaphores disabled, user namespaces unavailable). Training SchNetPack v2.3.0 `qm9_atomwise` (5 Å cutoff, official `patience=200`, `max_epochs=100000`) from scratch on CPU would be prohibitively slow and uncertain.

We therefore froze an alternative Route B protocol (`configs/benchmark_task.yaml`, `configs/hl_protocol.yaml`; git tag `protocol-route-b-v1-freeze`, later `formal-protocol-v1-freeze` for formal search stopping rules):
- **Target model**: the SchNet authors' publicly released classic SchNet checkpoint `qm9_energy_U0` (`trained_schnet_models.zip` hosted at `quantum-machine.org`, also used by PyG's `SchNet.from_qm9_pretrained`). SHA-256 of inner `best_model` file: `ca567abbd43b5d0740a558d708761e232cf6d5e732f3ec498bc608e67105c62d`.
- Its training configuration (`args.json` bundled in archive) was verified to use: `features=128`, `interactions=6`, `num_gaussians=50`, `cutoff=10.0 Å`, cosine cutoff, `lr=1e-4` with `lr_decay=0.8`, and `split=[100000, 10000]`.
- We extracted tensor weights using a restricted `pickle.Unpickler` that maps legacy `schnetpack` classes to inert attribute containers (never executing 2019 code) and re-implemented inference as a clean, pure-PyTorch `PublicSchNet` module (`src/baselines/public_schnet.py`).
  - Verification: symmetry (atom permutation + random rotation + translation) max deviation **4.55e-13 eV**; batch vs single-molecule max difference **0.0**.
  - Measured MAE on the public model's full native `val_idx` (9,748 characterized molecules): **11.1822 meV (0.011182 eV)** (RMSE 21.60 meV), matching classic SchNet QM9 `U0` literature (~11.3 meV).

### 3.2 Exact frozen partitions

Public `split.npz` assigns raw QM9 indices in `0..133884` (`train_idx=100,000`, `val_idx=10,000`, `test_idx=23,885`). After removing QM9's 3,054 uncharacterized molecules, we obtained three **pairwise disjoint partitions whose union is all 130,831 characterized molecules**:

| Partition | Molecules | Role and visibility to HL agents |
|---|---:|---|
| `train_idx` (characterized) | **97,703** | **Only data accessible to HL**. Fitting uses fold-training subsets (~78,162 labels per fold in 5-fold CV). |
| `val_idx` (characterized) | **9,748** | **Sealed and never used by HL** (not even for model selection). Used by external target to validate public checkpoint. |
| `test_idx` (characterized) | **23,380** | **Sealed one-shot test set**. Never decrypted or evaluated before final freeze. |

### 3.3 Label precision, geometry source, and loader consistency

Because figshare download endpoints returned AWS WAF challenges for our egress IP, QM9 was assembled from DeepChem's QM9 mirror (`gdb9.sdf`, `gdb9.sdf.csv`) and cross-verified against PyG's `qm9_v3.zip`:
- `u0` (Hartree) parsed from CSV decimal strings in **float64** and converted with SchNetPack's own `Ha → eV` factor `27.211386024367243` (avoiding PyG's float32 label rounding of up to ~1 meV on large molecules). Stored in a local ASE database (`qm9.db`) built via `schnetpack.data.create_dataset` and read back via `schnetpack.data.load_dataset(..., property_units={'energy_U0':'eV'})`.
- Coordinates come from SDF geometries (4 decimal places in Å, stored as float64). Cross-check against PyG across all 130,831 molecules: `mol_id`/`name`/`z` exact for every molecule, max `|Δpos| = 4.76e-7 Å` (pure float32 representation), max `|ΔU0|` vs PyG float32 labels `0.0017 eV`. Both the target model and HL receive **identical coordinates and labels**, so there is no asymmetric precision advantage. This data-source deviation is documented in `docs/deviations_from_official.md`.

### 3.4 Asymmetric handicap in favor of the target

Route B deliberately gives the target model **more favorable information conditions** than HL:
- Target (public SchNet) has cutoff **10 Å** and was selected using a **10,000-molecule validation set**, and trains on ~97,703 molecules.
- HL may fit parameters **only on the 97,703 training molecules**, and for model/hyperparameter selection receives **only internal 5-fold CV MAE** on that pool. In formal CV, each fold's model is fitted on only **78,162 labels** (20% fewer than target's training pool). HL never sees `val_idx` or `test_idx`.

---

## 4. Information Isolation, Security, and Non-Neural Enforcement

Because the experiment runs as a single Linux user (`uid=1000`) in a restricted container without root namespaces or Docker, we designed layered defenses combining **cryptographic sealing**, **data-minimization on disk**, and **process-level runtime guards**.

### 4.1 Cryptographic sealing and off-machine key custody

1. **AES-256-GCM encrypted evaluation bundle** (`frozen_data/eval_bundle.enc`, 12-byte nonce prepended, associated data `route-b-eval-bundle-v1`): contains all geometries and labels of `val_idx` and `test_idx`, plus the public SchNet target's predictions on `val` and `test` (computed once and immediately re-sealed). The target's **test MAE was never computed or printed in plaintext logs**.
2. **Sealing plaintext raw QM9 assets**: To prevent an HL agent's own shell tools from reading `qm9.db` or `split.npz` and reconstructing test labels, all full-dataset plaintext files (`qm9.db`, SDF/CSV, `trained_schnet_models.zip` containing `test_idx`, original-index mapping, cached raw archives) were packed into a tar archive, encrypted with AES-256-GCM into `frozen_data/raw_assets_sealed.tar.enc` (round-trip SHA-256 verified), and all plaintext copies were overwritten and removed.
3. **Key custody**: Two separate decryption keys were generated temporarily during sealing, handed to the human custodian off-machine (confirmed saved by the user), and then **overwritten with random bytes and deleted** from disk. Pre-flight checks verified zero `.hex` key files remained anywhere on the machine before any HL session started.
4. **Consequence**: While HL agents run on this machine, the **only plaintext QM9 coordinates and labels on disk belong to the 97,703 training molecules**. Decryption of test data is physically impossible without the human custodian supplying the key from off-machine.

### 4.2 Non-neural Python environment and runtime guards

- **Two isolated environments**:
  - `.venvs/nonnn` (Python 3.12.16): NumPy, SciPy, scikit-learn, Numba, ASE, `cryptography` — **`torch` is NOT installed**. All HL candidate code runs only in this interpreter.
  - `.venvs/spk` (CPU PyTorch + SchNetPack): used **only** for initial data conversion and public target inference, never exposed to HL.
- **Runtime audit hooks** (`scripts/hl_guard_runner.py`): Injects a temporary `sitecustomize.py` installing `sys.addaudithook` in each candidate subprocess, denying:
  - file opens under protected paths (`frozen_data/`, raw-data paths, key paths, target model venvs, session logs);
  - network activity (`socket.connect`, `socket.getaddrinfo`, `urllib.Request`);
  - subprocess spawning from candidate code (`subprocess.Popen`, `os.system`).
  Resource limits (`RLIMIT_AS` for virtual memory, CPU affinity to 32 cores per track) and wall-clock timeouts are enforced by the parent process.
  - Adversarial unit tests confirmed the guard blocks protected-file reads, network connections, and subprocess calls while allowing normal NumPy/Numba scientific computing.
  - *Threat-model transparency*: Python audit hooks guard Python-level APIs; they are not a substitute for OS user isolation against a deliberately malicious native-code process. We combine them with cryptographic sealing (key off-machine), AST static audits, human code review of frozen winners, and git integrity checks of shared files.

### 4.3 Label-free outer cross-validation

Formal evaluation (`scripts/run_hl_submission.py`) never passes held-out labels to candidate code:
- For each fold `k` in `0..4`, the outer evaluator writes a training file with labels (`--train-data` passed only to `train.py`) and a geometry-only input file **without `y_u0_ev`** (`--input` passed only to `predict.py`).
- `train.py` fits on fold-training labels only and writes model parameters to `<out>/artifact/`. `predict.py` reads only frozen artifacts and geometry and outputs `predictions.npy`.
- The outer evaluator computes fold MAE/RMSE from its own labels and returns **only aggregate metrics** in a feedback JSON (overall CV MAE, CV RMSE, per-fold MAEs, wall time, inference ms/1000, peak RSS, artifact MB, invariance status). **No per-molecule predictions or residuals are ever returned to HL agents**, preventing residual memorization on validation folds.

### 4.4 Static and physical correctness gates

Every formal submission passes through automated gates before CV results are accepted:
1. **Static non-neural audit** (`scripts/verify_nonnn_audit.py`): AST scan rejecting imports of `torch`, `pytorch_lightning`, `schnetpack`, `tensorflow`, `keras`, `sklearn.neural_network`, and network modules; rejecting `.pt`, `.pth`, `.ckpt`, `.pkl`, `.pickle` files and object-dtype arrays inside `.npz` (model states must be pure numeric arrays).
2. **Symmetry and interface tests**: random atom permutation + random 3D rotation + random translation must preserve predictions within **1e-5 eV**; shuffled molecule input order must permute outputs identically; predictions must be finite and correctly shaped. Measured invariance deviations for accepted HL models are typically **~1e-12 to 1e-14 eV**.
3. **Physical scale sanity guard**: fold holdout MAE above **5.0 eV** triggers `implausible_mae` termination (train-only atom-reference linear baseline alone achieves ~0.87 eV MAE, so >5 eV indicates an energy-offset scaling bug). Failed candidates receive `cv_mae_ev: null` (never a default `0.0` that could masquerade as best) and still count toward formal submission budget.

---

## 5. HL Search Protocol and Lineage

### 5.1 Three tracks from identical fresh starts and filesystem isolation (with later cross-track prompt disclosure)

Following a short **pilot phase** (Stage 3, testing interfaces and runtime budgets with 2–4 pilot submissions per track, recorded with `mode="pilot"` and not counted toward formal budgets), the formal Phase 1 started **three fresh, empty workspaces** (`track1`, `track2`, `track3`) with **byte-identical task specifications**:
- Identical `TASK_SPEC.md` (SHA-256 `58fafc1a6e119a3f86634bd972c4d5d448db6dc849aac854ed51b31da58f3fc5`) and `DATA_API.md` (SHA-256 `711da701fb9aba6e3bb025f2e806cccad2150872eee9dbacd80b4c786863b00b`), plus one minimal, untuned pure-NumPy ridge interface example (pair-distance histograms, ~0.226 eV CV MAE). No tuned BoB or kernel code was provided.
- Independent coding-agent subagent sessions, each working in its own directory, with disjoint 32-core CPU affinity ranges, prohibited from reading other tracks' directories, `search/pilot/`, session logs, or any protected data paths.
- Sessions ran in batches of **up to 5 formal submissions per subagent session**, recording hypotheses, parents, results, and lessons in a per-track `JOURNAL.md` so fresh sessions continued search coherently without unbounded context growth. Tracks ran concurrently.

**Cross-track prompt migration disclosure (post-snapshot rounds only)**: While subagent filesystem and session isolation held throughout, a verbatim prompt audit later found that the outer orchestrator passed three specific feature ideas across tracks in subsequent batch prompts — Track 1 from round `016` (graph-hop topology hint) and round `021` (residual clipping `margin=0.5 eV`), and Track 2 from round `031` (hop-stratified `topo_pair` / global-shape ideas). Track 3 adopted no cross-track feature hints. **Every frozen Phase-1 snapshot model analyzed in this report (`track3_formal_015` at 09:56:34Z, `track1_formal_014` at 13:37:13Z, `track2_formal_022` at 13:37:15Z on 2026-12-29) was completed before the first cross-track prompt (`15:19:57Z`)**, so the snapshot convergence and locked-test comparisons below describe non-communicating trajectories. Post-snapshot search trajectories are described accurately as orchestrated multi-track evolution with documented elite-idea migration. Full evidence: [`docs/formal_cross_track_hint_audit.md`](formal_cross_track_hint_audit.md).

### 5.2 Budget and pre-declared stopping rules (enforced by code)

Frozen in `configs/hl_protocol.yaml` (tag `formal-protocol-v1-freeze`):
- **Maximum formal submissions**: 40 per track (120 total), hard-enforced by counting `mode="formal"` records per track in `lineage/submissions.jsonl` and rejecting excess attempts without recording them.
- **Pre-declared early stop**: a track stops once it has completed at least **15 formal submissions** and its best formal `status="ok"` 5-fold CV MAE has not strictly improved for **8 consecutive formal submissions** (failed formal submissions consume budget and count toward the non-improving streak). Pure function logic (`src/metrics/budget.py`) shared by both a status query script and the outer evaluator gate, unit-tested on synthetic sequences.
- **Sequential IDs**: formal IDs must be strictly consecutive (`trackX_formal_NNN`), verified before snapshot creation so refused submissions cannot consume IDs.
- **Per-candidate resource caps** (read from committed config; CLI flags may only tighten): 32 CPU cores, 64 GiB `RLIMIT_AS`, and 2 hours cumulative CV train+predict wall time (evaluator aborts further folds if exceeded).

### 5.3 Candidate selection rule and snapshot freezing disclosure

Pre-declared selection rule (applied unchanged to the frozen lineage cutoff):
- Per-track winner = formal submission with lowest 5-fold CV MAE among `status == "ok"` records at cutoff.
- Overall primary model = lowest CV MAE among the three per-track winners.

**Snapshot cutoff and freezing**: At **2026-12-29T14:11:16Z UTC** (lineage cutoff `2026-12-29T14:11:16Z`), the then-current CV-best formal snapshots were frozen for this report while the formal HL search on the build machine was deliberately **left running without interruption**:
- **track1_winner** **(overall primary)**: frozen from `track1_formal_014` (ordinal formal submission 14 in its track; 14 formal submissions (13 `ok` + 1 `train_failed` timeout) at lineage cutoff; formal CV MAE **9.3746 meV**; code bundle SHA-256 `dacb9e219bd43d31a7305fa6ce337c2205bc687dc82da3d6e6e449bdee590743`).
- **track2_winner**: frozen from `track2_formal_022` (ordinal formal submission 22 in its track; 22 formal submissions (21 `ok` + 1 `train_failed` timeout) at lineage cutoff; formal CV MAE **9.8134 meV**; code bundle SHA-256 `b2c43176677011c793e70a9dfedc43c82694e66b6ab9d6fe3cd29111d69686e0`).
- **track3_winner**: frozen from `track3_formal_015` (ordinal formal submission 15 in its track; 17 formal submissions (16 `ok` + 1 `train_failed` timeout) at lineage cutoff; formal CV MAE **14.6727 meV**; code bundle SHA-256 `ffa575d281545ba9fef4d8faafa42a419265813565db51a1e6739c566e35eaea`).

Each snapshot's archived `.py` code was verified byte-for-byte against `lineage/snapshots/<id>/` and matched to the `code_sha256` recorded in `lineage/submissions.jsonl` before refitting. Each model was then refitted from scratch (`--seed 0`) on all **97,703** training-pool labels under the runtime audit guard (`hl_guard_runner.py`) on dedicated CPU cores (240-271) non-overlapping with active search jobs. Pre-packaged full-train refit timings: track1_winner 1432 s, track2_winner 649 s, track3_winner 774 s.

**One-shot off-machine unblinding disclosure**: The sealed `test_idx` partition was decrypted and evaluated **only once**, **only on these already-frozen snapshot models**, and on a separate computer using the custodian's `EVAL_KEY`. Plaintext test labels were never returned to the search machine and were never shared with ongoing HL agents. Because the search continued after snapshot cutoff, these test results constitute a confirmatory test **for the frozen snapshot models in Table 3**; they must not be treated as an independent confirmatory test for later candidates selected after this unblinding.

Every formal submission generated an append-only JSON line in `lineage/submissions.jsonl` recording parent ID, UTC timestamp, code bundle SHA-256 (computed before execution and archived in `lineage/snapshots/`), data manifest hash, CV MAE, status, timing, memory, model family, hypothesis notes, and static audit status.

---

### 5.4 LLM Search Budget, Token Consumption, and Compute Cost (Measured)

All formal HL subagents ran on **Kimi K3.2 Flash (`k3.2-flash`, provider `kimi-coding`)**. Unlike systems that rely on manual or second-agent merging of multiple candidate branches, each frozen model in this report is the exact, unmerged code lineage produced by its own track's relayed subagent sessions, selected solely by outer-CV MAE.

**Exact token-accounting protocol (to avoid truncation ambiguity).** We parsed the complete subagent session logs (`session.v4.jsonl.zstd` under the harness session directory) and counted token records only **up to the specified formal submission's completion timestamp in `lineage/submissions.jsonl`**. Relay sessions spanning multiple batches (for example, a track-1 batch-3 session that covered formal submissions 11–15) are truncated at the completion timestamp of the boundary submission: tokens consumed *after* that timestamp on subsequent candidates (e.g., on round 15 after 014 finished) are **excluded**. Each model API call is logged as `totalTokens = inputTokens (non-cached input) + cacheReadTokens (cache-hit input) + outputTokens`. Because cache hits dominate nominal context volume, we report all three components separately rather than quoting a single total. The truncation windows are:

- **Track 1**: up to `track1_formal_014` completion (`2026-12-29T13:37:13Z`), matching the 14 formal submissions present at snapshot lineage freeze.
- **Track 2**: up to `track2_formal_022` completion (`2026-12-29T13:37:15Z`), matching the 22 formal submissions present at snapshot lineage freeze.
- **Track 3**: up to `track3_formal_016` completion (`2026-12-29T11:58:39Z`). This window fully covers the run of the frozen Track 3 CV winner `track3_formal_015` (`09:56:34Z`), and conservatively includes non-improving `016` (14.737 meV) while excluding `track3_formal_017` (completed `14:03:53Z`, CV 14.806 meV, also non-improving) and all post-016 session tokens. At the snapshot lineage freeze cutoff, Track 3 had 17 formal submissions recorded (16 `ok` + 1 `train_failed`).

**Table 2A. Formal HL subagent token and interaction budget (cut off at specified formal submission timestamps).**

| Metric | Track 1 (through `014`) | Track 2 (through `022`) | Track 3 (through `016`) |
|---|---:|---:|---:|
| Formal submissions included (`ok` / `train_failed` timeout) | 14 (13 / 1) | 22 (21 / 1) | 16 (15 / 1) |
| Subagent session count (relay sessions, incl. truncated partial session) | 3 | 5 | 4 |
| LLM inference steps (`assistant/message` records) | 368 | 525 | 437 |
| Tool calls (auxiliary count) | 575 | 768 | 709 |
| Non-cached input tokens (`inputTokens`) | 1,000,334 | 1,417,940 | 1,728,868 |
| Output tokens (`outputTokens`) | 765,941 | 931,319 | 730,643 |
| Non-cached input + output subtotal | **1,766,275** | **2,349,259** | **2,459,511** |
| Cache-hit input tokens (`cacheReadTokens`) | 79,490,314 | 97,053,694 | 82,591,446 |
| Nominal total tokens (`totalTokens`, incl. cache hits) | **81,256,589** | **99,402,953** | **85,050,957** |
| Best formal CV MAE within window (meV) | **9.375** (`014`) | **9.813** (`022`) | **14.673** (`015`; `016` = 14.737) |

Session-level decomposition (verifying truncation correctness):
- Track 1 (81,256,589 nominal tokens): batch-1 session 20.07M (107 steps, 0.55M non-cached+output); batch-2 session 46.24M (167 steps, 0.78M); batch-3 truncated at 014 completion 14.94M (94 steps, 0.44M non-cached+output) — the remaining ~2.75M tokens of that batch-3 session (full-session total 17.69M) were spent on round 15 and are excluded.
- Track 2 (99,402,953 nominal tokens): four full relay sessions of 39.03M, 28.11M, 10.72M, and 15.81M nominal tokens, plus batch-5 truncated at 022 completion at 5.73M (45 steps); the remaining ~3.71M of batch 5 (full-session total 9.44M) are excluded.
- Track 3 (85,050,957 nominal tokens): three full relay sessions of 12.68M, 28.78M, and 37.76M nominal tokens, plus batch-4 truncated at 016 completion at 5.83M (49 steps); the remaining ~5.15M of batch 4 (full-session total 10.98M) are excluded.

**Table 2B. Related non-subagent search costs (listed separately to prevent double counting).**

| Cost item | Track 1 window | Track 2 window | Track 3 window | Accounting note |
|---|---:|---:|---:|---|
| Outer Python `train.py` subprocess cumulative wall time (5-fold CV runs) | 12.16 h | 12.81 h | 12.38 h | Each subprocess allocated 32 CPU cores under concurrent multi-track load; consumes **no LLM tokens** |
| Wall-clock span from first formal submission to token-window cutoff | 24.52 h | 24.52 h | 22.88 h | Most wall time is spent waiting on outer CV; LLM calls happen during hypothesis/code/feedback steps |
| Pilot-stage subagent sessions (pre-formal) | — | 3 sessions total | — | **17.18M nominal tokens** total (**0.82M** non-cached input + output); shared pre-formal phase, not split per track |
| Lead orchestration session (shared across all 3 tracks) | ~62.6M nominal | ~62.6M nominal | ~60.4M nominal | Non-cached input + output ≈ 7.2–7.3M; 96–99 LLM steps. **Shared management cost: counted once, never multiplied by 3** |

Summing across the three subagent windows gives **265,710,499 nominal tokens** (81.26M + 99.40M + 85.05M) of which **6,575,045** are non-cached input plus output tokens (4.15M non-cached input and 2.43M output summed separately: input = 4,147,142, output = 2,427,903). Including pilot sessions brings subagent totals to **282.89M nominal tokens** (**7.40M** non-cached input + output). Adding one copy of the shared Lead orchestration session brings the end-to-end discovery pipeline to approximately **343–345M nominal tokens** (of which **~14.6M** are non-cached input plus output), alongside the outer CV CPU compute listed in Table 2B. Monetary cost is deliberately left as an explicit formula over the three separate token classes rather than an unverified dollar figure, since billing depends on the provider's non-cached-input, cache-read-input, and output unit prices (`cost = P_in × inputTokens + P_cache × cacheReadTokens + P_out × outputTokens`). Note also that LLM token cost and outer CV wall time are incurred concurrently in different phases: during outer Python 5-fold CV runs (each up to tens of minutes), subagents wait with zero LLM inference calls.

## 6. Fixed Non-Neural Reference Baselines (Gate G2)

Both baselines were implemented and frozen **before** formal HL started, using only train-pool data for hyperparameter selection.

### B0: Bag of Bonds + Nystrom Laplacian KRR (`frozen_submissions/baseline_b0/`)
- BoB feature definition: element set from train; diagonal self-term bags (`0.5 Z^2.4`) plus off-diagonal Coulomb bags (`Z_i Z_j / r_ij`) sorted descending, padded with 0.0 and truncated to bag lengths fitted on train only (fixed overflow rule; observed overflow on 97,703 train = 0). Feature dimension = **713** (unit invariance max diff ~`5e-14`).
- Atomic reference energies fitted by least squares on training fold labels only.
- Laplacian kernel `exp(-||x-x'||_1 / sigma)` with **Nystrom approximation using M = 24,000 landmarks** (uniform fixed-seed subset of training-fold rows), custom parallel Numba L1-kernel implementation (avoids slow single-thread `cdist` and POSIX semaphore pools).
- Hyperparameters selected on internal fold 0 (78,162 fit / 19,541 internal val), then evaluated with 5-fold CV: `sigma ≈ 1874.57` (2.67 × median pairwise L1 of 702.96), `reg_lambda = 3e-9` (in SPD system `C^T C + reg*n*W`).
- Results: fold-0 MAE **90.13 meV**; full 5-fold OOF CV MAE **89.842 meV** (RMSE 129.4 meV; fold MAEs 90.13, 90.22, 88.59, 89.50, 90.77 meV). Literature full-KRR BoB is ~65 meV (~1.5 kcal/mol); our 24k Nystrom BoB is somewhat weaker due to sparse approximation and convention.

### B1: FCHL + Nystrom Gaussian KRR (`frozen_submissions/baseline_b1/`)
- Official `qml` package (PyPI sdist `0.4.0.27`, SHA-256 `87ed611c214cf84bded1513243a03a00964578ad611306bbd42c673f88f5bb02`), compiled from source in an isolated non-neural Python 3.11 environment (`.venvs/b1-qml`, NumPy 1.24, SciPy 1.10, `qml`'s Fortran FCHL kernels with OpenMP, **no torch installed**). Installed in its own venv because `qml` requires legacy `numpy.distutils`.
- Fixed FCHL configuration before selection: `cut_distance = 5.0 Å`, `max_size = 29`, `neighbors = 29`, default `qml` kernel widths/powers, **`alchemy="off"`** (chosen for CPU tractability: disabling alchemical interpolation gave ~9× kernel speedup). Nystrom landmarks **M = 2,000** (small approximation scale chosen to fit FCHL CPU kernel cost; recorded explicitly).
- Multi-sigma Fortran kernel batching allowed evaluating 5 kernel widths in one pass with single-thread BLAS solves (avoiding OpenBLAS spin stalls).
- Hyperparameters selected on internal fold-0 holdout (train folds 1–4 fit, fold 0 validation): after one pre-G2 boundary-extension grid (disclosed in `docs/g2_baselines_report.md`), selected `sigma = 8.0` (interior optimum between 4.0 and 16.0), `reg_lambda = 1e-10`, achieving fold-0 holdout MAE **56.308 meV** (RMSE 81.83 meV). Overlap check between two independent runs reproduced MAE with **abs diff = 0.0 eV**.
- Re-fitted on all 97,703 train labels; frozen model artifact verified through standalone `predict.py`. *Note*: B1's 56.31 meV is on fold-0 holdout, not 5-fold CV, and its 2,000-landmark approximation is far smaller than full FCHL KRR (which literature puts near ~11 meV). We therefore treat B1 as a compute-bounded fixed baseline and do not equate it with the literature ceiling of FCHL.

---

## 7. Models Developed by Heuristic Learning

All three tracks were initialized from the same task specification and allowed to choose their own non-neural representations and regressors. In the pre-cross-track phase up to the frozen snapshots (which §5.1 verifies predates all cross-track prompts), **Track 1 and Track 3 independently converged on local additive atomic kernel families (in different parameter/kernel regimes)**, while **Track 2 converged on linear many-body invariant expansions**.

### 7.1 Track 1: Sparse Additive Atomic RBF Kernel + Multi-View Non-Local Global Kernels

**Best formal candidate**: `track1_formal_014` (CV MAE **9.3746 meV**; parent chain `001 → 003 → 006 → 010 → 011 → 012 → 013 → 014`).

**Mathematical form**:
For molecule `M` with atomic numbers `z_i` and positions `r_i`, prediction of raw `energy_U0` (eV) is:
$$\hat{y}(M) = \sum_{e} n_e(M)\,\mu_e + c_0 + \Phi_{\text{local}}(M)\, w_{\text{loc}} + \sum_{v \in \{\text{Gp},\; [\text{Gp},\text{Ga}],\; [\text{Ga},\text{Gt}]\}} \Phi_{\text{global},v}(M)\, w_{\text{global},v} + \mathbf{g}_l(M)^\top w_{l},$$
fitted jointly by a **block-regularized linear ridge solve** with separate regularization per block.

Components:
1. **Atomic reference baseline**: element-count least squares `μ_e` fitted only on the fold's training labels; residual mean `c_0` centered.
2. **Local atomic environment descriptor** (per atom, cutoff `rc = 3.2 Å` with cosine cutoff):
   - 2-body radial: 5 neighbor-element channels × 28 narrow Gaussians on `[0.65, 3.4] Å` (`sigma_r = 0.065 Å`).
   - 3-body angular: 15 neighbor-element-pair channels × `6 × 6 × 10` Gaussian basis on `(r_min, r_max, cos θ)` (`r_min` sorted below `r_max` to ensure permutation symmetry of neighbors), giving base dimension `D = 5,540`.
   - All features depend only on pair distances and cosines (translation, rotation, permutation invariant).
3. **Per-element PCA compression**: PCA fitted on training-fold atomic descriptors only (`64` radial PCs + up to `1024` angular PCs), compressing the kernel metric to ~1,088 dimensions (with negligible truncation loss and large speedup in kernel matrix multiplies).
4. **Local sparse atomic RBF kernel**: for each element `e`, Gaussian kernel `k_e(a, b) = exp(-||a-b||²/(2 σ_e²))` with `σ_e = median_L2_distance × 1.0`. Inducing environments (`landmarks`) total `M ≈ 57,000` selected per element via **60% farthest-point sampling (FPS)** in a low-dimensional PCA view + **40% random sampling**, with **stratified F sampling from F-containing molecules** to cover rare fluorine environments. Molecular local features `Φ_local` sum atomic kernel values over atoms of each element inside the molecule (additive atomic kernel, no `K_MM^{-1/2}` whitening). Fit by `w^T w` ridge with small `reg_w ≈ 4e-7` using **LU decomposition (`dgetrf`/`dgetrs`)** and residual-norm guards (see Section 8.2).
5. **Non-local global feature and multi-view global kernel branches** (the key breakthrough below 10 meV):
   - Global pair-distance fingerprint `Gp` (pair-distance histogram to ~8.2 Å, 555 features plus composition products), and global bond-angle (`Ga`, 450-d: 5 center × 15 neighbor-pair × 6 cos bins within neighbor cutoff 2.2 Å) and torsion (`Gt`, 150-d Chebyshev) descriptors, RMS-normalized from training fold only.
   - Three complementary **global RBF kernel views** on `[Gp]`, `[Gp, Ga]`, and `[Ga, Gt]`, each with `M_g = 2,000` random training-molecule landmarks (total global kernel basis `M_g = 6,000`), bounded kernel values in `[0, 1]` and non-collinear with the local atomic kernel.
6. **Exact blocked Schur-complement solve**: Block A (local atomic kernel + `Gp` linear features) is LU-factorized once in place; global kernel blocks are solved via an exact Schur complement computed block-by-block without materializing a huge combined Gram matrix. Gram accumulation uses BLAS `dsyrk`/`dgemm`, with an internal soft wall-clock guard inside `train.py` to prevent timeouts.

**Physical interpretation**: The tight 3.2 Å local atomic kernel learns high-resolution bond and first/second-shell chemistry. Early iterations showed that simply enlarging local cutoff (to 5.2 Å) diluted bond resolution and hurt accuracy, and scaling landmarks beyond ~40–50k saturated around ~10.1 meV because **purely local additive kernels miss non-additive medium/long-range effects**. Adding small, bounded global molecular kernels on pair-distance, angle, and torsion views captures those residual non-local correlations while leaving the sharp local kernel untouched.

### 7.2 Track 2: Linear Many-Body Power-Spectrum and Ring-Resolved Torsion Basis Ensembles

**Best formal candidate**: `track2_formal_022` (CV MAE **9.8134 meV**; CV RMSE **24.007 meV**).

**Mathematical form**:
Track 2 is an ensemble of `K = 10` **linear-in-features ridge/Huber models** over engineered invariant basis functions (with per-member clipping and trimmed-mean/mean aggregation), with no nonlinear kernel or neural network:
$$\hat{y}(M) = \text{clip}_{[r_{\text{lo}}, r_{\text{hi}}]}\Big( y_{\text{atom}}(M) + c_0 \; \text{via per-member linear scores } s_k(M) \text{ aggregated by } 0.85\,\text{mean} + 0.15\,\text{trimmed\_mean} \Big).$$
More precisely, each member `k` computes `s_k(M) = X_compact(M)_k w_k + b_k` and the ensemble applies train-fitted residual bounds `[min(y_res)-0.5, max(y_res)+0.5]` to residuals before combining.

Components:
1. **Linear power-spectrum / ACE-like base features**: for each center atom, neighbor density expanded in Gaussian radial functions (`n_rad = 8–10`, centers depending on `rc`) and **real spherical harmonics** up to `l_max = 4–5`. Power-spectrum invariants `Σ_{m=-l}^{l} c_{a,l,m} c_{b,l,m}` are summed over atoms per center element (5 element channels), plus `l=0` radial sums. Column subsets (`Top-K`, `K ≈ 11,000–14,500`) selected by training-pilot column standard deviation (`Top-K` variance filter).
2. **Explicit 4-body and topology-aware torsion bases**: multiple complementary torsion descriptors parameterized by dihedral angle `φ` via Chebyshev polynomials `T_n(cos φ)` coupled to central-bond radial Gaussians, outer-bond radial factors, and symmetric bond-angle polynomials, with different smooth flat-top vs cosine cutoffs. Track 2 progressively added:
   - **Improper / out-of-plane (`IM`) bases**: Gram-determinant planar-nonplanarity measures distinguishing planar conjugation from puckered centers;
   - **Bond-order resolved (`BO`) bases**: narrow central-bond Gaussians (`sigma = 0.05–0.055 Å`) separating single, aromatic, and double bonds;
   - **Ring-topology bases** (introduced in later rounds and decisive for crossing 10 meV): BFS on the heavy-atom covalent graph classifies whether a central bond belongs to a ring of size 3–7 (excluding acyclic exocyclic torsions), with **separate channels by ring size** (`RS34` for strained 3–4 rings vs `RS5` for 5-rings vs `RS6` for 6–7 rings) and **ring-path puckering torsions (`RP`, `RP5`)** where both outer atoms lie on the ring's shortest alternative cycle path (true ring-conformation puckering rather than substituent rotations).
3. **Cross-paired 10-member ensemble**: different members pair Top-K ACE blocks with different combinations (1, 2, or 3 concatenated blocks) of torsion bases—combining complementary hypotheses rather than training one giant concatenated model. Column indices/selections determined from training-pilot statistics only.
4. **Huber-IRLS with exact outlier-only Gram correction**: solves Huber loss via 2 IRLS steps (`delta = 0.025 eV`, block-specific regularization `alpha_ace = 0.08`, `alpha_tor = 0.035`). For outlier rows with Huber weight `< 1`, Gram updates recompute only those rows (`A_w = A_0 - X_out^T diag(1-w_out) X_out`), reducing IRLS cost by ~4×.
5. **Bounded extrapolation safety**: per-member predicted residuals are clipped to `[r_lo, r_hi]` learned from the training fold residual range (`min/max ± 0.5 eV`), eliminating rare catastrophic ±20 eV extrapolation spikes observed in earlier unclipped ensembles (which cut CV RMSE from ~82.8 meV to ~24–38 meV).

**Parameter and serialization efficiency**: `track2_formal_022` contains exactly **170,000 learned linear coefficients** (`w` arrays, FP64 = **1.36 MB**, FP32 = **0.68 MB**). Its Python source is ~112.8 KB. Its current saved `.npz` artifact is 13.87 MiB only because dense int64 index maps (`cm_*`, including `-1` placeholders and per-member duplicates of shared bases) are stored uncompressed; lossless compact serialization (selected int32 index lists + deduplication by basis kind) reduces total model state to **~2 MB in FP64 (zero change in predictions)**.

### 7.3 Track 3: Broad Dual-Kernel Local Features with Huber-IRLS and a Notable Self-Debugging Episode

**Best formal candidate**: `track3_formal_015` (CV MAE **14.6727 meV**, CV RMSE 33.33 meV).

Track 3 converged independently to a **local atomic-environment sum kernel** family, using fine 2-body and 3-body radial/angular bases (`d = 7,800`, short-range 2-body `sigma` down to ~0.048 Å, 3-body radial/angular bins) combined with **broad unwhitened Gaussian and Matérn-5/2 kernel features** on FPS-selected inducing centers, followed by **Huber-IRLS ridge regression** with internal holdout selection protected by a ridge `delta=0` fallback and relative regularization floors.

**Self-debugging finding**: In formal round `track3_formal_011`, the track-3 agent inspected its own `model_lib` code from rounds 006–010 and discovered a **sign-clamp bug in its Matérn implementation that caused the Matérn branch to evaluate to a constant 1**—meaning those five earlier submissions had effectively trained on only the Gaussian branch! After fixing the Matérn formula bug and regularizing multi-fluorine channels (plus adding an 880–890 s internal wall-clock budget guard to avoid timeout failures), CV MAE dropped from **18.45 meV** (round 015's predecessor in batch 2) to **16.32 meV** immediately and then **14.67 meV** over subsequent regularization refinements. This episode is a concrete, lineage-verifiable example of HL performing nontrivial numerical code auditing on its own programs.

---

## 8. Results

### 8.1 Train-Internal Cross-Validation and Internal Baseline Results (Measured, Test Set Untouched)

All HL numbers below are **5-fold cross-validation MAEs on the 97,703-molecule training pool** (78,162 training labels per fold; 19,541 validation labels per fold, geometry-only to `predict.py`). They are **not** test-set results.

**Table 2. Internal validation performance at snapshot 2026-12-29T14:05:01Z.**

| Model | Protocol / metric | MAE (meV/molecule) | RMSE (meV) | Per-fold MAE (meV) | 5-fold train wall (s) | Peak RSS (GB) | Current saved artifact | Invariance pass |
|---|---|---:|---:|---|---:|---:|---:|---|
| Public SchNet checkpoint (target) | MAE on its own held-out `val_idx` (9,748 mols; never used by HL) | **11.182** | 21.60 | — | — (public pretrained) | — | 1.89 MB checkpoint | Pass (4.5e-13 eV) |
| **B0**: BoB + Nystrom Laplacian KRR (24k landmarks) | Fixed 5-fold CV on train pool | **89.842** | 129.41 | [90.13, 90.22, 88.59, 89.50, 90.77] | ~690/fold avg | ~15 | large (24k BoB landmarks) | Pass |
| **B1**: FCHL + Nystrom Gaussian KRR (2k landmarks) | Internal fold-0 holdout (19,541 mols; not 5-fold CV) | **56.308** | 81.83 | — (fold 0) | 1,312 s (full-train refit) | — | 67.3 MB | — |
| **HL Track 1 best**: `track1_formal_014` | Fixed 5-fold CV on train pool | **9.375** | 28.95 | [9.255, 9.164, 9.586, 9.287, 9.581] | 3,455.8 | 31.85 | 517.7 MiB (uncompacted) | Pass (7.3e-12 eV) |
| HL Track 1 (`formal_012`, two-view-less Schur RBF) | Fixed 5-fold CV on train pool | 9.479 | 26.84 | [9.400, 9.262, 9.724, 9.429, 9.577] | 3,032.3 | 29.77 | 493.2 MiB | Pass |
| HL Track 1 (`formal_013`) | Fixed 5-fold CV on train pool | 9.406 | 26.21 | [9.291, 9.222, 9.658, 9.388, 9.469] | 3,128.0 | 30.80 | 508.6 MiB | Pass |
| **HL Track 2 best**: `track2_formal_022` | Fixed 5-fold CV on train pool | **9.813** | 24.01 | [9.654, 9.651, 9.916, 9.874, 9.972] | 2,194.3 | 20.34 | 13.87 MiB on disk (**~2 MB lossless compact**); **170,000 weights (1.36 MB FP64)** | Pass (1.8e-12 eV) |
| HL Track 2 (`formal_021`) | Fixed 5-fold CV on train pool | 9.889 | 23.86 | [9.695, 9.729, 10.045, 9.930, 10.045] | 2,131.2 | 20.33 | 13.87 MiB | Pass |
| **HL Track 3 best**: `track3_formal_015` | Fixed 5-fold CV on train pool | **14.673** | 33.33 | [14.583, 14.472, 15.088, 14.494, 14.726] | 4,139.7 | 20.90 | 595.6 MiB | Pass |

*Footnotes on comparability*: B1 is evaluated on internal fold-0 holdout whereas B0 and HL are on 5-fold CV, and public SchNet is evaluated on its own disjoint validation partition. Within HL, all tracks share the exact same fold assignment (`cv_fold` frozen seed 20261228) and identical fold partitions, so CV comparisons among HL tracks are directly paired on the same folds. The primary formal comparison, however, must use the one-shot sealed test partition.

#### Progressive Formal-CV Ablation Chains (Zero Re-Compute, from Archived Lineage)

Because formal submissions build on their `parent_submission_id` and are evaluated on the **identical** 5-fold CV splits of the same 97,703-molecule training pool, the submission chain itself provides a controlled representation ablation record (note that each fold model is trained on 78,162 labels; full-train refits on 97,703 labels are evaluated once on test in Section 8.3).

**Table 2C. Track 1: isolating non-local global-kernel gains over a fixed local atomic-kernel backbone (CV MAE and RMSE in meV).**

| Formal submission | Incremental change over parent | CV MAE (meV) | CV RMSE (meV) | Artifact (MiB) |
|---|---|---:|---:|---:|
| `track1_formal_007` | Raising local inducing count `M` toward ~52k (Cholesky factorization degeneracy -> oversized regularization ladder) | 14.291 | 26.758 | 438.8 |
| `track1_formal_008` | Switching linear solve to LU (`dgetrf`/`dgetrs`) with residual-norm guard and disk-backed Gram restore | 10.305 | 23.849 | 421.2 |
| `track1_formal_010` | Pure local PCA-compressed 2+3-body atomic Gaussian kernel (`64+1024` PCs, `M=57k`), **no global branch** | 10.120 | 23.881 | 484.7 |
| `track1_formal_011` | `010` + 555-column global pair-distance linear branch (`Gp`) | 9.716 | 28.154 | 484.7 |
| `track1_formal_012` | `011` + global RBF kernel view A on `Gp` (`M_g=2000`, joint exact Schur complement) | 9.479 | 26.836 | 493.2 |
| `track1_formal_013` | `012` + second-view global RBF block B on `[Gp, Ga]` | 9.406 | 26.210 | 508.6 |
| **`track1_formal_014` (frozen T1 winner)** | `013` + third-view global RBF block C on `[Ga, Gt]` | **9.375** | **28.953** | **517.7** |

Two lessons stand out from this chain. First, from `010` to `014` the local inducing dictionary stays fixed at `M=57k`; the **0.746 meV** CV gain comes entirely from adding complementary non-local global-kernel views of pair distances, angles, and torsions (Schur-complement solved), supporting the physical hypothesis that narrow-cutoff (3.2 Å) local additive environments miss long-range conjugation/electrostatic contributions. Independent fold-1 controls at matched `M_k` (recorded in lineage notes) confirmed complementarity (`main+Gp = 10.810` -> view A `10.551` -> A+B `10.451` meV). Second, we report transparently that the **CV RMSE rises** from 23.88 meV (`010`) to 28.95 meV (`014`) even as MAE falls—an MAE/RMSE tail trade-off that makes the test-set tail metrics in Table 3B particularly important.

**Table 2D. Track 2: progression of linear many-body basis blocks and ensemble regularization (CV MAE and RMSE in meV).**

| Formal submission | Representation / training change | CV MAE (meV) | CV RMSE (meV) | Artifact (MiB) |
|---|---|---:|---:|---:|
| `track2_formal_001` | Early linear ACE + torsion combination without residual bounding (contains C2F6 tail failure) | 17.148 | 82.804 | 3.16 |
| `track2_formal_008` | Compact multi-torsion basis refinement + bounded residual clipping | 12.828 | 34.065 | 3.22 |
| `track2_formal_019` | Adds BFS ring-topology typing (ring-internal vs acyclic torsions, ring-size splits) | 10.077 | 24.044 | 13.77 |
| `track2_formal_020` | Regularization tuning of ring-typed cross-paired ensemble | 10.007 | 24.147 | 13.77 |
| `track2_formal_021` | Cross-paired linear ACE + ring-topology multi-torsion/improper ensemble | 9.889 | 23.862 | 13.87 |
| **`track2_formal_022` (frozen T2 winner)** | Refined cross-paired ring-resolved ensemble (10 linear members, **170,000 FP64 weights = 1.36 MB**; remaining ~12.5 MiB of `.npz` are dense `-1` padded `int64` column-index maps and deduplicate losslessly to ~1.97 MB total) | **9.813** | **24.007** | **13.87** |

**Table 2E. Track 3: self-discovered kernel-truncation bug and recovery (CV MAE and RMSE in meV).**

| Formal submission | Event | CV MAE (meV) | CV RMSE (meV) |
|---|---|---:|---:|
| `track3_formal_001` | Initial broad-kernel Gaussian/Matérn KRR baseline | 41.825 | 65.152 |
| `track3_formal_007` | Projected-FPS landmarks + local width tuning + Huber-IRLS ridge | 19.607 | 49.640 |
| `track3_formal_009` (and window `006–010`) | Plateau at 18.45–18.55 meV while believing a Gaussian+Matérn mixture was active; `010` hit `train_failed` timeout | 18.448 | 40.762 |
| `track3_formal_011` | **Agent audited its own `model_lib` and found the Matérn scaling truncation had reduced the Matérn term to constant 1 in `006–010`**; fixed kernel formula + multigrain reallocation | 16.322 | 32.830 |
| **`track3_formal_015` (frozen T3 winner)** | Valley-floor Huber `rel_lambda` grid refinement and deep IRLS on fixed Matérn/Gaussian features | **14.673** | **33.328** |

All Track 3 CV MAE and RMSE values above are taken directly from `lineage/submissions.jsonl` and `lineage/runs/<id>/run_record.json`.

### 8.2 Full Search Trajectories (Formal Submissions)

![Formal HL search trajectories](search_trajectory.png)

*X-axis is elapsed wall-clock hours since the first formal CV completion (`2026-12-28T13:06:03Z` UTC), truncated at the Phase-1 snapshot freeze cutoff `2026-12-29T14:11:16Z` UTC (53 formal records — the same window as the tables below). Reproduce via `python scripts/make_search_trajectory_plot.py` (writes `docs/search_trajectory.png` and `docs/search_trajectory.csv`).*

| Track | Formal submissions recorded | Key CV milestones (meV) | Dominant improvement mechanisms |
|---|---:|---|---|
| **Track 1** | **14** | 25.66 → 13.87 → 11.92 → (004 timeout, 12.71) → 10.66 → (14.29 over-smooth, 12.71) → 10.19 → 9.72 → 9.48 → 9.41 → **9.375** | Tight 3.2 Å cutoff & narrow radial basis; landmark density + FPS mixing; PCA metric compression; LU solver fixing Cholesky regularization escalation; non-local linear and multi-view global RBF kernel branches via Schur solve |
| **Track 2** | **22** | 17.15 → 16.21 → (15.75) → 12.83 → 12.08 → 11.24 → 10.66 → 10.08 → **9.81** | Robust residual clipping + trimmed-mean aggregation eliminating tail spikes; 4-body torsion bases; cross-paired multi-torsion ensembles; ring-membership BFS features and ring-size/puckering topology channels |
| **Track 3** | **16** | 41.83 → (44.25) → 29.85 → 21.67 → 18.45 → (self-debug Matérn bug) 16.32 → **14.67** | Unwhitened broad Gaussian+Matérn kernels; Huber-IRLS with holdout fallback; discovering and fixing Matérn constant-clamp bug in own code; F-channel regularization and center budget reallocation |

### 8.3 Final One-Shot Locked-Test Results (Single Unblinded Evaluation After Snapshot Freezing)

Pre-specified statistical protocol (frozen in `configs/benchmark_task.yaml` and `scripts/06_evaluate_frozen.py`):
- Test partition: `test_idx` characterized molecules (**N = 23,380**), never touched by HL training or selection.
- Primary reference: public SchNet target's per-molecule predictions (already sealed inside `eval_bundle.enc`).
- Primary HL model: overall winner chosen by train-internal CV among the three frozen per-track winners.
- Paired error difference: `d_i = |y_i - yhat_i^HL| - |y_i - yhat_i^target|`; negative `mean(d)` favors HL.
- Paired bootstrap: **10,000 repeats**, percentile **95% CI**, fixed bootstrap seed **`20261228`**.
- Pre-specified primary success criterion: (1) HL test MAE < target test MAE, and (2) 95% paired bootstrap CI upper bound < 0.
- All frozen runner-ups and fixed baselines must be reported simultaneously (never cherry-pick test-best as primary).

**Table 3. One-shot locked test results (N = 23,380; single evaluation of CV-frozen snapshots).**

| Model | Role | Test MAE (meV) | Test RMSE (meV) | Paired MAE diff vs target (meV) | 95% Paired bootstrap CI (meV) | Primary criterion supported |
|---|---|---:|---:|---:|---:|---|
| Public SchNet checkpoint | Target reference | 11.540 | 30.068 | 0.000 | — | reference |
| **track1_winner (`track1_formal_014`)** | Pre-specified primary HL | 10.074 | 68.797 | -1.466 | [-2.074, -0.713] | **YES** |
| track2_winner (`track2_formal_022`) | Frozen track CV winner | 10.443 | 57.209 | -1.097 | [-1.570, -0.562] | — |
| track3_winner (`track3_formal_015`) | Frozen track CV winner | 19.426 | 72.688 | +7.886 | [+7.275, +8.625] | — |
| baseline_b0 (`frozen_baseline_b0_artifact`) | Fixed baseline B0 (BoB+KRR) | 89.055 | 132.937 | +77.515 | [+76.371, +78.677] | — |

Baseline B1 (FCHL + sparse KRR) is not included in this off-machine snapshot evaluation because its host-tied `qml` Fortran extension is not portable; its paired test comparison against the same locked target will be reported separately from the host once HL search has finished, clearly labeled as post-unblinding. Primary HL vs B0 paired MAE difference on test: -78.981 meV (95% CI [-80.221, -77.721] meV).

Validation-set reference (context only — public SchNet used `val_idx` to select its checkpoint, HL snapshots were selected by CV, never by val MAE): public SchNet val MAE = **11.182 meV** (RMSE 21.602 meV); track1_winner val MAE = 9.011 meV, track2_winner val MAE = 9.719 meV, track3_winner val MAE = 18.548 meV, baseline_b0 val MAE = 88.574 meV.

**Verification & reproduction of Table 3**: All reported test numbers were computed directly by `evaluate_snapshot.py` from decrypted labels held only in memory and the saved prediction arrays in `results_test/predictions/` (never labels on disk). Any holder of `EVAL_KEY` can re-run `python evaluate_snapshot.py` to reproduce Table 3 bit-for-bit on the same environment. Manifest SHA-256: `51ff419c1d0c1518fa035d56074876723a9fdc55b1a374a1a62cbcc4dfa47c82`.

---

### 8.4 Error Tails and Chemical-Subset Generalization (Automatically Added from One-Shot Results)

A lower mean MAE can in principle hide heavy-tailed failures or uneven performance across chemical classes. The tables below report tail-error statistics and pure-geometry chemical subsets (computed without using labels to define groups). Subset bootstrap intervals use 2,000 paired repeats (overall intervals above use the pre-declared 10,000).

**Table 3B. Absolute-error tail statistics on `test_idx` (all error magnitudes in meV).**

| Model | MAE | RMSE | P95 AE | P99 AE | Max AE | Share >50 meV | Share >100 meV |
|---|---:|---:|---:|---:|---:|---:|---:|
| Public SchNet (target) | 11.540 | 30.068 | 32.41 | 59.84 | 1846.4 | 1.57% | 0.32% |
| track1_winner (primary) | 10.074 | 68.797 | 25.12 | 47.44 | 4724.6 | 0.88% | 0.26% |
| track2_winner | 10.443 | 57.209 | 26.04 | 52.68 | 4738.3 | 1.12% | 0.36% |
| track3_winner | 19.426 | 72.688 | 52.12 | 90.60 | 6154.6 | 5.56% | 0.77% |
| baseline_b0 | 89.055 | 132.937 | 239.39 | 427.66 | 3639.0 | 60.38% | 31.74% |

**Table 3C. Chemical-subset MAE breakdown on `test_idx` (groups defined from `z`, `pos` only).** Primary model paired difference and 95% bootstrap CI (meV) are shown against SchNet. Track 2 test MAE is also shown for comparison.

| Chemical subset | N | SchNet MAE | Primary MAE | Primary − SchNet (95% CI) | Track 2 MAE |
|---|---:|---:|---:|---:|---:|
| All molecules (overall) | 23,380 | 11.540 | 10.074 | -1.466 [-2.065, -0.709] | 10.443 |
| Hydrocarbons only (C, H) | 815 | 10.438 | 8.201 | -2.237 [-4.441, -0.751] | 7.850 |
| Contains N | 14,251 | 12.721 | 11.583 | -1.138 [-1.887, -0.146] | 12.093 |
| Contains O (and no N) | 8,290 | 9.622 | 7.068 | -2.554 [-2.786, -2.316] | 7.657 |
| Contains F | 348 | 8.598 | 24.504 | +15.905 [+1.231, +44.102] | 31.287 |
| H count <= 6 (unsaturated-rich) | 3,848 | 13.273 | 15.969 | +2.695 [-0.316, +6.556] | 17.162 |
| H count 7-11 | 14,373 | 12.116 | 9.689 | -2.427 [-2.890, -1.812] | 10.189 |
| H count >= 12 (saturated-rich) | 5,159 | 8.642 | 6.751 | -1.891 [-2.279, -1.559] | 6.137 |
| <= 8 heavy atoms | 3,911 | 6.608 | 5.839 | -0.769 [-1.063, -0.491] | 6.535 |
| 9 heavy atoms | 19,469 | 12.531 | 10.925 | -1.606 [-2.343, -0.735] | 11.228 |
| Acyclic (0 rings) | 2,337 | 11.569 | 14.115 | +2.546 [-1.366, +8.382] | 12.657 |
| 1 ring | 9,232 | 10.312 | 9.645 | -0.667 [-1.491, +0.442] | 10.435 |
| 2 rings | 7,183 | 10.466 | 8.646 | -1.820 [-2.365, -0.963] | 9.133 |
| >= 3 rings | 4,628 | 15.641 | 11.107 | -4.534 [-5.141, -3.933] | 11.373 |
**Factual summary of one-shot test patterns (auto-computed from `snapshot_test_results.json`):**

1. **Pre-specified primary success PASSED**: primary `track1_formal_014` test MAE 10.074 meV vs public SchNet target 11.540 meV (paired difference -1.466 meV, 95% CI [-2.074, -0.713] meV). The Track 2 winner also achieves a statistically significant MAE reduction on test.
2. **Central accuracy vs. tail trade-off**: The primary model improves body-of-distribution errors (P95 absolute error 25.12 vs 32.41 meV; P99 47.44 vs 59.84 meV) and has lower shares of errors >50 meV (0.88% vs 1.57%) and >100 meV (0.26% vs 0.32%). However, its test RMSE (68.80 vs 30.07 meV) and maximum absolute error (4.725 vs 1.846 eV) are higher: a small number of extreme outlier predictions inflate RMSE despite better typical accuracy.
3. **Where the primary model wins vs. struggles (chemical subsets)**: Subsets where paired 95% CI excludes zero in favor of the primary model: Hydrocarbons only (C, H) (8.201 vs 10.438 meV, diff -2.237 meV); Contains N (11.583 vs 12.721 meV, diff -1.138 meV); Contains O (and no N) (7.068 vs 9.622 meV, diff -2.554 meV); H count 7-11 (9.689 vs 12.116 meV, diff -2.427 meV); H count >= 12 (saturated-rich) (6.751 vs 8.642 meV, diff -1.891 meV); <= 8 heavy atoms (5.839 vs 6.608 meV, diff -0.769 meV); 9 heavy atoms (10.925 vs 12.531 meV, diff -1.606 meV); 2 rings (8.646 vs 10.466 meV, diff -1.820 meV); >= 3 rings (11.107 vs 15.641 meV, diff -4.534 meV). Subsets where the primary model is significantly worse than SchNet (95% CI lower bound > 0): Contains F (24.504 vs 8.598 meV, diff +15.905 meV, 95% CI [+1.231, +44.102] meV). This indicates the HL search, which optimized mean CV MAE, exploited ring/conformational and heteroatom-O environments well while leaving rare chemical environments (notably F-containing molecules) as extrapolation blind spots.
4. **CV-to-test generalization**: track1_winner formal CV 9.375 meV (78,162 fit labels/fold) -> full-train test MAE 10.074 meV (gap +0.700 meV); track2_winner formal CV 9.813 meV (78,162 fit labels/fold) -> full-train test MAE 10.443 meV (gap +0.629 meV); track3_winner formal CV 14.673 meV (78,162 fit labels/fold) -> full-train test MAE 19.426 meV (gap +4.754 meV). By comparison, the public SchNet target moved from val MAE 11.182 meV to test MAE 11.540 meV. Differences between formal CV MAE (trained per fold on 78,162 labels, repeatedly used as the agent's optimization signal over 14–22 formal submissions) and one-shot test MAE (trained once on 97,703 labels) reflect adaptive CV selection, distribution shift across splits, and training-set size effects combined; they are reported without post-hoc selection.
### 8.5 Size, Inference Efficiency, and Compactness: Why Track 2 is Our Featured Model

**Table 3D. Model size vs. measured inference wall time vs. one-shot test accuracy.** Predict wall times are measured subprocess wall times on the custodian's evaluation CPU (Intel dual Xeon E5-2696 v4; OpenBLAS-enabled venv; 16 threads on 16 physical cores of NUMA node 0), and include model loading, feature construction, and prediction through the exact frozen `predict.py` entry point.

| Model | Learned parameter state | `model.npz` on disk | Predict wall: test / val / total | Test MAE (meV) | Test RMSE (meV) |
|---|---|---:|---:|---:|---:|
| Public SchNet target | 455,909 neural parameters (no training prototypes) | 1.89 MB checkpoint | n/a (precomputed target predictions) | 11.540 | 30.068 |
| **Track 2 (featured compact model)** | **170,000 linear weights (1.36 MB FP64; ~0.68 MB FP32)**; lossless compact ~1.97 MB incl. indices; source ~110 KB | 13.87 MiB | 61.7 / 11.5 / 73.2 s | 10.443 | 57.209 |
| `track1_winner` (pre-specified CV primary) | 57k prototype kernels + multi-view global kernels (large prototype dictionary) | 517.89 MiB | 74.1 / 28.0 / 102.1 s | 10.074 | 68.797 |
| `track3_winner` (track CV winner) | broad-kernel landmark model | 595.55 MiB | 153.4 / 65.1 / 218.5 s | 19.426 | 72.688 |
| `baseline_b0` (fixed baseline) | BoB + Nyström KRR (24k landmarks) | 130.74 MiB | 41.2 / 15.7 / 57.0 s | 89.055 | 132.937 |

**Key contrast between the two models beating SchNet**: Track 2's `model.npz` is **37× smaller** than Track 1's even before compacting its padded index maps (and its actual linear weight state is **~400× smaller** than Track 1's full artifact). It also ran **faster** on this evaluation machine (shorter test, validation, and total prediction wall time), achieved **lower test RMSE** than Track 1 (57.21 vs 68.80 meV), and retains only a fixed 170,000-weight linear vector — no prototype dictionary or training geometries are needed at inference (`O(1)` in training set size), with predictions that are explicit weighted sums of many-body radial, power-spectrum, and torsion basis functions. Track 1 attains the slightly lower MAE (10.074 vs 10.443 meV), while Track 2 delivers nearly the same accuracy in a qualitatively lighter, faster, and more interpretable form. Because both models independently beat SchNet with 95% paired bootstrap upper bounds < 0, emphasizing Track 2 as our featured model is a design/engineering narrative choice that does not depend on test-score cherry-picking; the formal pre-specified primary result for Track 1 remains stated verbatim in Abstract and Table 3.

---
## 9. Analysis: Determinism, Numerical Stability, and Model Size

### 9.1 Bit-exact training reproducibility

To test training determinism directly, we took the archived frozen code snapshot of `track1_formal_003` and retrained it twice from scratch in **two fresh independent processes** on an identical 12,000-molecule training subset (fixed `--seed 0`, fixed thread counts, same machine):
- Landmark dictionary (`lm_flat`, ~224 million floats): `np.array_equal == True`.
- Learned linear weights `w` (40,494 coefficients): `np.array_equal == True`, `max |Δw| = 0.0`.
- Atomic reference coefficients: `max |Δ| = 0.0`.
- Predictions on 500 held-out training molecules: `np.array_equal == True`, `max |Δpred| = 0.0 eV`.

By contrast, SchNetPack's default trainer configuration sets `deterministic: False` and trains via stochastic mini-batch gradient descent with learning-rate scheduling and early-stopping checkpoint selection—meaning neural network training outcomes depend on seed and optimization trajectory (requiring pre-registration of reference seed 0). Kernel/ridge models in HL have a **strictly convex quadratic objective** (given features and landmarks) with a unique optimum.

### 9.2 Numerical linear algebra as a model-quality factor

Track 1's lineage illustrates a subtle lesson in large sparse kernel systems: when landmark count `M` exceeded ~44–46k at tiny regularization (`reg ≈ 4e-7`), eigenvalues of the Gram matrix approached the float64 rounding floor. Cholesky (`dpotrf`) failed on such attempts and triggered a fallback ladder that **escalated regularization**, causing over-smoothing and a formal CV regression from 10.66 to 14.29 meV (`formal_007`). Replacing Cholesky retries with **LU factorization (`dgetrf`/`dgetrs`) plus a relative-residual guard and disk-backed Gram restore** (`formal_008` onward) avoided both Gram recomputation and harmful regularization inflation, stabilizing MAE near 10.1 meV before architectural improvements pushed it below 10.

### 9.3 Model size accounting (per Plan §10.5)

We separate source code, learned regression coefficients, normalization/index state, and prototype dictionaries:

| Model | Source code | Learned regression coefficients | Prototype / feature dictionary state | Total inference-necessary state (compact) | Notes |
|---|---:|---:|---:|---:|---|
| Public SchNet | Framework code | **455,909 params** (~1.82 MB FP32; file 1.89 MB) | none (no training prototypes retained) | **1.89 MB** | Fixed size independent of train set size |
| Track 2 (`formal_022`) | **~113 KB** | **170,000 weights = 1.36 MB FP64** (**0.68 MB FP32**) | Selected feature index lists (~0.5–0.6 MB in int32 after deduplication; current `.npz` stores **~11–12 MB of redundant int64 `-1` maps**) | **~1.97 MB (FP64 lossless)** or **~1.29 MB (FP32 weights)** | Pure linear weights; **zero training prototypes or training data needed at inference**; single-model linear weights scale with feature count, not train set size |
| Track 1 (`formal_014`) | ~tens of KB | tens of thousands of weights (~0.5 MB) | **~57,000 local atomic inducing descriptors + ~6,000 global inducing points** (~0.5 GB stored descriptor vectors; dominant part of 517.7 MiB artifact) | **~0.5 GB** | Retains inducing environment dictionary (sparse kernel basis), so model state is much larger than Track 2's |

**Interpretation**: Track 2 demonstrates an unusually compact **accuracy-per-byte** profile for a non-neural predictor: with ~0.17 million linear weights (less than 40% of SchNet's parameter count), it reaches ~9.8 meV CV without storing training molecules. Track 1's sparse kernel basis is substantially larger because of its tens of thousands of prototype atomic descriptors.

**Caveat on runtime**: compact weights do not automatically imply the fastest inference. Track 1's measured `predict.py` throughput (including per-process startup and model file loading) is ~1,258 ms per 1,000 molecules (`inference_ms_per_1000`), and Track 2's is ~458 ms per 1,000 molecules—compared to ~730 ms per 1,000 molecules for public SchNet forward inference on CPU with a preloaded model across threads (different amortization regime). Honest deployment comparisons must report these amortization details explicitly.

---

## 10. Discussion: Positioning, Limitations, and Non-Claims

### 10.1 What the results do (and do not) establish

**If Phase-1 one-shot test confirms the primary criterion (test MAE < target and 95% CI < 0)**:
- It supports: *"Under the frozen task, input geometry, label units, and non-neural constraints of this protocol, a non-neural prediction program developed autonomously by coding agents surpassed the public classic SchNet model on a locked paired test set."*
- It also supports: *"The improvement cannot be reduced to directly applying our fixed B0 (BoB) or fixed sparse B1 (FCHL) baselines."* Both tracks beating SchNet converged on model families (sparse additive atomic kernels with global kernel views; ring-topology-resolved many-body linear expansions) and hyperparameter/solver combinations substantially stronger and structurally different from fixed B0/B1.

**Regardless of whether test beats SchNet, the CV/lineage evidence shows**:
1. Coding agents exploring non-neural program spaces can autonomously discover physically sensible hierarchy: local bond-resolution cutoffs, atomic additivity vs non-local residuals, 4-body torsional and ring-topology corrections, robust Huber losses with bounded residuals.
2. Search produced self-auditing behavior (Track 3 finding its own Matérn clamp bug; Track 1 diagnosing Cholesky numerical instability), which is qualitatively different from blind hyperparameter search.

### 10.2 Important boundaries against overclaiming

1. **Not new mathematical principles**: The components HL selected—RBF atomic kernels (GAP-like additive kernels), real spherical harmonics power spectra (SOAP / linear ACE-like invariants), Chebyshev torsion bases (force-field-like dihedral series), Matérn kernels, Huber IRLS, FPS inducing selection—are all **established concepts from quantum machine learning**. The novelty lies in **autonomous search and novel combinations/configurations discovered by the agent**, not in inventing a new branch of kernel mathematics.
2. **Fixed B0/B1 do not represent the ceiling of non-neural methods**: Our B1 used a compute-bounded 2,000-landmark Nystrom approximation (56.3 meV on fold 0), whereas published FCHL18/19 KRR at 75k training reports ~10.8 meV and Wigner Kernels full KRR reaches ~4.2 meV. Therefore, beating fixed B1 does **not** mean beating expert-tuned full FCHL KRR or state-of-the-art non-neural methods. Similarly, both HL tracks at ~9.4–9.8 meV CV remain roughly **2.2–2.3× higher MAE** than Wigner Kernels (~4.2 meV) and ~3× higher than strong from-scratch pure-geometry reference (GotenNet-L ~3.37 meV).
3. **CV vs test distinction**: Cross-validation MAEs on train-pool folds are not paired with target MAE on the locked test set. Only Section 8.3's one-shot test numbers can substantiate test-based claims.
4. **No extrapolation or physical-PES claims**: Models were trained and evaluated only on QM9 equilibrium geometries at B3LYP/6-31G(2df,p). Performance on stretched bonds, transition states, MD trajectories, larger molecules (>9 heavy atoms), or other functionals is untested.
5. **Same-user container threat model**: Isolation relied on AES-GCM encryption with off-machine keys, data minimization on disk, Python audit hooks, and static/human review rather than hardware VM boundaries or separate OS users.

---

## 11. Reproducibility, Hashes, and Artifacts

### Software and environment versions
- Host Python for environments: CPython **3.12.16** (via `uv`, installed inside workspace); baseline B1 compiler venv: CPython **3.11.18** (NumPy 1.24.4, SciPy 1.10.1, no torch).
- HL environment `.venvs/nonnn`: NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.10.0, Numba 0.68.1, ASE 3.30.0, cryptography 51.0.1 (**torch absent**). Lockfile: `environments/nonnn/requirements-lock.txt`.
- Target environment `.venvs/spk`: PyTorch **2.16.0+cpu**, SchNetPack **2.3.0** (PyPI sdist verified byte-identical on key configs to tag `v2.3.0`, full commit **`f75bd8575fabcb5c33d3c4a52047e1b5ddd178f9`**; tag resolves to that SHA via GitHub API). Lockfile: `environments/schnetpack/requirements-lock.txt`.
- CPU: 2× AMD EPYC 9A85 (192 physical / 384 logical cores, AVX-512), ~251 GiB RAM, Linux x86_64 (Arch container), no CUDA GPU.

### Key frozen hashes
- Public target `best_model` SHA-256: `ca567abbd43b5d0740a558d708761e232cf6d5e732f3ec498bc608e67105c62d`
- Public `split.npz` SHA-256: recorded in `data_manifest/split_manifest.json` (`split.sha256`)
- HL train pack `train_molecules.npz` SHA-256: `613ace93620ce3da703916778986fce271f8d400fef101bf916d2e98e9e9af35`
- Sealed evaluation bundle `eval_bundle.enc` SHA-256: `34c17b44c9d038c36d5a67dea09e801f5d2c16da569284a4cc89bd470647297f`
- `qml` sdist SHA-256: `87ed611c214cf84bded1513243a03a00964578ad611306bbd42c673f88f5bb02`
- Protocol git tags: `protocol-route-b-v1-freeze`, `gate-g2-g3-passed`, `formal-protocol-v1-freeze`
- Best candidate code bundle SHA-256 (at snapshot; snapshot copies in `lineage/snapshots/<id>/`):
  - `track1_formal_014`: `dacb9e219bd43d31a7305fa6ce337c2205bc687dc82da3d6e6e449bdee590743`
  - `track1_formal_013`: `a67857be5811644f727a94bce13c80dbc4606e8ee4d55969139e5b2166ffa61c`
  - `track2_formal_022`: `b2c43176677011c793e70a9dfedc43c82694e66b6ab9d6fe3cd29111d69686e0`
  - `track2_formal_021`: `730d0924eb1043ece42fd1a4085ccf2023b5d52fad53c4faa909538126d0533c`
  - `track3_formal_015`: `ffa575d281545ba9fef4d8faafa42a419265813565db51a1e6739c566e35eaea`

Full-train snapshot artifacts (`--seed 0`, 97,703 train labels) and verification hashes:
- `models/track1_winner` (`track1_formal_014`): `model.npz` SHA-256 `2f19245358c5f6bce45e0f92fe29917e50b59ebb263708afd2b14de66cb838d8` (517.89 MiB)
- `models/track2_winner` (`track2_formal_022`): `model.npz` SHA-256 `06ccff30168d359f0639971a5ef30e18e2707af785701b76a30454ccc92b0417` (13.87 MiB)
- `models/track3_winner` (`track3_formal_015`): `model.npz` SHA-256 `f4ed8d1c97e4e54258a22308e30849827f7c7db49a4f47cd47318669330654d1` (595.55 MiB)
- `models/baseline_b0` (`frozen_baseline_b0_artifact`): `model.npz` SHA-256 `50c9856ef357540808668b9dadadaff8d3dcc1ecd0165e10e3d78332d2a0ad49` (130.74 MiB)
- `snapshot_manifest.json` SHA-256: `51ff419c1d0c1518fa035d56074876723a9fdc55b1a374a1a62cbcc4dfa47c82`
- `snapshot_test_results.json` SHA-256 (on evaluation machine): `19a79cc439f523c0f9d02a69c8f82cd7d23309fb1a54be3531d8599b8d55b4d4`
- Encrypted `eval_bundle.enc` SHA-256: `34c17b44c9d038c36d5a67dea09e801f5d2c16da569284a4cc89bd470647297f`

---

## References

1. Weng, J. (2026). *Beating Neural Nets with Code*. https://trinkle23897.github.io/beating-neural-nets/
2. Wu, X., Wang, Y., Wei, C., & Mireshghallah, N. (2026). *Coding Agents Are Capable Generative Models*. Repository created 2026-12-29. https://github.com/a-little-hoof/beating-neural-nets-in-generation
3. Cranmer, M. (2026). 154-byte MNIST classifier with 95% accuracy (X post, December 28, 2026; also reported in technical press).
4. Schütt, K. T., et al. (2017). SchNet: A continuous-filter convolutional neural network for modeling quantum interactions. *NeurIPS*; and Schütt et al. (2018) *J. Chem. Phys.* 148, 241722; public trained SchNet models: https://www.quantum-machine.org/datasets/trained_schnet_models.zip
5. Ramakrishnan, R., Dral, P. O., Rupp, M., & von Lilienfeld, O. A. (2014). Quantum chemistry structures and properties of 134 kilo molecules. *Scientific Data* 1, 140022.
6. Christensen, A. S., Bratholm, L. A., Faber, F. A., & von Lilienfeld, O. A. (2020/2021). FCHL revisited: faster and more accurate quantum machine learning. *J. Chem. Phys.*; arXiv:1909.01946.
7. Bigi, F., Pozdnyakov, S. N., & Ceriotti, M. (2024). Wigner kernels: body-ordered equivariant machine learning without a basis. *J. Chem. Phys.* 161, 044116; arXiv:2303.04124.
8. Aykent, S., & Xia, T. (2025). GotenNet: Rethinking Efficient 3D Equivariant Graph Neural Networks. *ICLR 2025*. https://proceedings.iclr.cc/paper_files/paper/2025/file/64d4ff4fff788cdffe236f9ce8b09400-Paper-Conference.pdf
9. Simeon, G., & De Fabritiis, G. (2023). TensorNet: Cartesian Tensor Representations for Efficient Learning of Molecular Potentials. *NeurIPS 2023*.
10. Zeni, C., Rossi, K., Glielmo, A., & De Gironcoli, S. (2021). Compact atomic descriptors enable accurate predictions via linear models. *J. Chem. Phys.* 154, 224112; arXiv:2105.11231.
11. Molecular representations review with BoB/BAML KRR table: *Molecular representations for machine learning applications in chemistry*, Int. J. Quantum Chem. (2021), DOI `10.1002/qua.26870`.
12. Bartók, A. P., Payne, M. C., Risi, K., & Csányi, G. (2010). Gaussian approximation potentials: The accuracy of quantum mechanics, without the electrons. *Phys. Rev. Lett.* 104, 136403.
13. Bartók, A. P., Kondor, R., & Csányi, G. (2013). On representing chemical environments. *Phys. Rev. B* 87, 184115 (SOAP).
14. Drautz, R. (2019). Atomic cluster expansion for accurate and transferable interatomic potentials. *Phys. Rev. B* 99, 014104.
