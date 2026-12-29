# Post-G2 Source-Level Verification Note on Frozen B1 Kernel Formula

Date recorded: 2026-12-29 (after Gate G2 tag `gate-g2-g3-passed` and after formal HL started).

## Finding
Inspection of the compiled QML Fortran source (`external/qml-0.4.0.27/qml/ffchl_scalar_kernels.f90`)
showed two distinct FCHL kernel routines:

1. **`qml.fchl.get_local_kernels` → Fortran `fget_kernels_fchl`** (lines 239–248):
   - Computes per-atom squared distances `l2dist_ij = self_i + self_j - 2 scalar(x_i, x_j)` for every
     atom pair `(i in a, j in b)`, then
     `K(a,b) = sum_{i,j} exp(l2dist_ij * (-0.5 / sigma^2))`.
   - This IS the **atomic-decomposition kernel** `K_{ij} = sum_{I in i, J in j} k(q_I, q_J)` of
     Eq. (12) in Christensen et al., *FCHL revisited* (arXiv:1909.01946 / JCP 2020) — the FCHL KRR
     formulation that achieves ~0.25 kcal/mol (~10.8 meV) at N=75,000 in that paper.

2. **`qml.fchl.get_global_kernels` → Fortran `fget_global_kernels_fchl`** (lines 910–913):
   - Sums inner products over all atom pairs to form `mol_dist = self_scalar1 + self_scalar2 - 2 sum(...)`,
     then computes `K(a,b) = exp(mol_dist / (-2 sigma^2))` (i.e. `exp(-||sum_I q_I - sum_J q_J||^2 / (2 sigma^2))`).
   - This is a **single global Gaussian kernel on the summed whole-molecule FCHL vector**, NOT the
     sum of local atomic kernels.

## Implication for frozen baseline B1
- Our frozen B1 (`frozen_submissions/baseline_b1`, used `get_global_kernels` with `M=2,000` landmarks)
  is therefore a **global-kernel KRR on FCHL-derived molecular descriptors**, NOT the atomic-decomposition
  FCHL KRR of Eq. (12). Combined with its coarse Nyström approximation (`M=2,000`), this explains a large
  part of why B1 reached fold-0 internal validation MAE ~56.31 meV rather than literature-level FCHL (~10.8 meV).
- **Protocol rule respected**: B1 was frozen before formal HL began. We do **NOT** modify B1's model,
  hyperparameters, or frozen artifact. B1 remains reported in the main table with its exact formula stated
  as above (global Gaussian on FCHL descriptor sums, Nyström M=2,000).
- The main Phase-1 success criterion (`HL primary` vs `public SchNet` on sealed test, paired bootstrap) is
  completely independent of B1's kernel variant and is unaffected.
- For **post-hoc / side engineering comparisons** (model size, inference throughput, learning curves),
  we additionally include an explicitly labelled reference model **`R-FCHL-atom`** which uses the canonical
  **atomic-decomposition kernel** (`get_local_kernels`) with pre-registered fixed hyperparameters and NO
  iterative tuning (config frozen in `configs/fchl_side_reference.json` before execution).
