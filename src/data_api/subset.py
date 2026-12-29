"""Helpers to materialize molecule subsets into flat npz files (numpy only)."""
from __future__ import annotations

from pathlib import Path
import numpy as np


def write_subset_from_pack(pack_path: str | Path, indices, out_path: str | Path, include_labels: bool):
    """Write subset of TrainPack-format npz to out_path.

    If include_labels=False, omit `y_u0_ev` (used for predict.py inputs so no labels are
    ever materialized in candidate-readable files).
    """
    d = np.load(pack_path, allow_pickle=False, mmap_mode="r")
    zf, pf, off = d["z_flat"], d["pos_flat"], d["offsets"]
    indices = np.asarray(indices, dtype=np.int64)
    n = len(indices)
    new_off = np.zeros(n + 1, dtype=np.int64)
    lengths = off[indices + 1] - off[indices]
    new_off[1:] = np.cumsum(lengths)
    total = int(new_off[-1])
    z_out = np.empty(total, dtype=np.int16)
    p_out = np.empty((total, 3), dtype=np.float64)
    pos_in = 0
    for j, i in enumerate(indices.tolist()):
        s, e = int(off[i]), int(off[i + 1])
        ln = e - s
        z_out[pos_in:pos_in + ln] = zf[s:e]
        p_out[pos_in:pos_in + ln] = pf[s:e]
        pos_in += ln
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"z_flat": z_out, "pos_flat": p_out, "offsets": new_off, "mol_id": np.arange(n, dtype=np.int64)}
    if include_labels:
        payload["y_u0_ev"] = np.asarray(d["y_u0_ev"])[indices].astype(np.float64)
    np.savez(out_path, **payload)
    return out_path
