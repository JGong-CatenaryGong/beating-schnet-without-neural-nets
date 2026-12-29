# Data API for HL Candidates

Candidates interact with data ONLY through the `.npz` files passed on the command line.

## Reading `--train-data` in `train.py`
```python
import numpy as np

d = np.load(train_data_path, allow_pickle=False)
z_flat = d["z_flat"]          # shape [total_atoms], int16
pos_flat = d["pos_flat"]      # shape [total_atoms, 3], float64, Angstrom
offsets = d["offsets"]        # shape [n_molecules + 1], int64
y_u0 = d["y_u0_ev"]           # shape [n_molecules], float64, eV

n_molecules = len(offsets) - 1
# Molecule i: z = z_flat[offsets[i]:offsets[i+1]], pos = pos_flat[offsets[i]:offsets[i+1]]
```

## Reading `--input` in `predict.py`
Same arrays `z_flat`, `pos_flat`, `offsets`, **without** `y_u0_ev`. Never expect `y_u0_ev` in `predict.py`.

## Output of `predict.py`
Save with `np.save(output_path, preds)` where `preds` is float64 array of shape `(n_molecules,)` containing predicted raw `energy_U0` in eV, aligned with molecule index `0..n_molecules-1`.

## Allowed environment
Run inside `.venvs/nonnn` (Python 3.12.16) with NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.10.0, Numba 0.68.1, ASE 3.30.0. No PyTorch, no GPU. Parallel CPU work: prefer Numba `@njit(parallel=True)` or NumPy/SciPy BLAS (thread env vars already set to 32 by outer runner). Do not use `multiprocessing.Pool` (POSIX semaphores are blocked in this container; use `joblib` with threading backend or Numba parallel loops instead).
