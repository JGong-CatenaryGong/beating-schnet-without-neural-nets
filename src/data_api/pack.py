"""Read-only API for the HL training pack (numpy only; safe to import in nonnn env)."""
from __future__ import annotations

from pathlib import Path
import numpy as np


class TrainPack:
    """Wraps search/shared_data/train_molecules.npz without exposing original QM9 gdb IDs.

    Provides only the 97,703 training molecules from the public SchNet train_idx.
    cv_fold is a frozen 5-fold assignment generated from train data only.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        # uncompressed npz supports mmap_mode='r'
        self._data = np.load(self.path, allow_pickle=False, mmap_mode="r")
        self.n_molecules = int(len(self._data["mol_id"]))
        self.cv_fold = np.asarray(self._data["cv_fold"], dtype=np.int64)
        self._z = self._data["z_flat"]
        self._pos = self._data["pos_flat"]
        self._offsets = self._data["offsets"]
        self._y = self._data["y_u0_ev"]

    def __len__(self) -> int:
        return self.n_molecules

    @property
    def y_u0_ev(self) -> np.ndarray:
        return np.asarray(self._y, dtype=np.float64)

    def get_molecule(self, idx: int):
        s, e = int(self._offsets[idx]), int(self._offsets[idx + 1])
        z = np.array(self._z[s:e], dtype=np.int64)
        pos = np.array(self._pos[s:e], dtype=np.float64)
        y = float(self._y[idx])
        return z, pos, y

    def get_many(self, indices):
        indices = list(indices)
        zs = []
        poss = []
        ys = []
        for i in indices:
            z, p, y = self.get_molecule(int(i))
            zs.append(z)
            poss.append(p)
            ys.append(y)
        return zs, poss, np.array(ys, dtype=np.float64)

    def fold_split(self, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Return (train_indices, val_indices) for internal fold k in 0..4."""
        mask_val = self.cv_fold == int(k)
        val_idx = np.nonzero(mask_val)[0]
        tr_idx = np.nonzero(~mask_val)[0]
        return tr_idx, val_idx

    def invariance_samples(self, n: int = 32, seed: int = 0):
        """Convenience iterator for testing permutation/rotation invariance."""
        rng = np.random.default_rng(seed)
        idxs = rng.choice(self.n_molecules, size=min(n, self.n_molecules), replace=False)
        return [self.get_molecule(int(i)) for i in idxs]
