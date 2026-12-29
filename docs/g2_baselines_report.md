# Gate G2 Report — Fixed Non-Neural Reference Baselines

Date: 2026-12-28. Completed BEFORE formal HL (Stage 4) begins.

## Summary metrics (note different evaluation sets — do not confuse CV on train with target's own val)

| Baseline | Method | Model selection data | Selection / CV metric (meV) | Final refit labels | Landmarks | Artifact size (MB) | Non-neural audit |
|---|---|---|---:|---:|---:|---:|---|
| **B0** | BoB (with diagonal self bags, train-only bag lengths) + Nystrom Laplacian KRR | Fixed 5-fold CV on the 97,703 train_idx molecules | **5-fold OOF CV MAE = 89.842 meV** (RMSE 129.405 meV) | 97,703 | 24,000 | 137.1 | PASS |
| **B1** | FCHL (qml 0.4.0.27, cut=5.0 A, alchemy=off, fixed default kernel widths/powers) + Nystrom Gaussian KRR | Internal train CV fold 0 holdout (78,162 fit / 19,541 internal val) | **Fold-0 internal val MAE = 56.308 meV** (RMSE 81.826 meV) | 97,703 | 2,000 | 67.3 | PASS (wrapper note below) |

Reference target context: public SchNet checkpoint's own `val_idx` MAE is **11.182 meV** (not used by B0/B1 for selection or training).

## B0 frozen details
- Selected hyperparameters: `{"sigma": 1874.570355, "reg_lambda": 3.0000000000000004e-09, "n_landmarks": 24000, "landmark_seed": 20261228}` (selected on fold 0; fold MAEs in CV (meV): [90.129, 90.223, 88.588, 89.496, 90.774]).
- Feature dimension: 713; bag lengths fitted on train only; overflow count on all 97,703 train = 0; unit tests pass (`tests/test_bob_and_metrics.py`).
- Final full-train refit wall time: 0.0 s.
- Code bundle SHA-256: `0bb53bdbe6a4b22798e5bd031d71bc2b67b8a4b8890d8dd6ee5f88e1cf1b9534`
- Frozen artifact `model.npz` SHA-256: `50c9856ef357540808668b9dadadaff8d3dcc1ecd0165e10e3d78332d2a0ad49`
- Location: `frozen_submissions/baseline_b0/` (self-contained `train.py`, `predict.py`, `bob_krr.py`).

## B1 frozen details
- Selected fold-0 config: `{"sigma": 8.0, "reg_lambda": 1e-10, "n_landmarks": 2000, "fold0_val_mae_ev": 0.0563084891414899, "fold0_val_rmse_ev": 0.08182615494130917}` (interior optimum in sigma: sigma=4.0 gave 85.45 meV, sigma=8.0 gave 56.31 meV, sigma=16.0 gave 62.69 meV after one pre-G2 grid extension).
- Reproducibility verified: overlap config (sigma=8, reg=1e-8) reproduced MAE across two independent kernel computations with **abs diff = 0.0 eV**.
- Approximation & provenance: Nystrom landmarks M=2,000 sampled uniformly from train indices only (`landmark_seed=20261228`, index list SHA-256 `fca82f8e817e33eaf131b1cf75a2eedce21e61683a59e7ee4ea82a575455c4ca`); qml PyPI sdist 0.4.0.27 SHA-256 `87ed611c214cf84bded1513243a03a00964578ad611306bbd42c673f88f5bb02`; kernel params recorded in `kernel_config` (incl. `alchemy="off"` choice for CPU cost, documented before HL).
- Final full-train refit wall time: 1248.6 s.
- Code bundle SHA-256: `145003522b24606ba80ae2b4b37e70d30abdd9db8ae749d8a0529243d7130161`
- Frozen artifact `model.npz` SHA-256: `a1b326c3e073a67796f2a15a5a80b8031d5824d1e3b50e58a9bd1921d00d5dcb`
- Location: `frozen_submissions/baseline_b1/`.
- **Wrapper / audit note**: B1's frozen `predict.py` (run under `nonnn` Python 3.12) uses stdlib `subprocess` ONLY to call `.venvs/b1-qml/bin/python` on its bundled `predict_core.py` (a non-neural environment with numpy 1.24/scipy/qml compiled Fortran and **no torch**), because `qml`'s compiled extension lives in that Python 3.11 environment. Static audit reports `subprocess` as warning (`auto_audit_passed=True`, `hard_errors=[]`). Independent smoke run through the frozen wrapper produced finite predictions consistent with train-scale accuracy.

## Gate G2 checklist
- [x] B0 completely frozen and reproducible (`freeze_record.json` + hash-locked artifact).
- [x] B1 has frozen config (and frozen artifact) with approximation scale and provenance documented.
- [x] Neither baseline touched sealed public `val_idx` or `test_idx` labels or geometries; hyperparameters chosen only from train pack subsets.
- [x] Actual training sample counts (97,703 final; fold subsets in CV), landmark counts, and runtimes recorded.
