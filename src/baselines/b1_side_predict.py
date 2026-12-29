"""Standalone predict.py for pre-registered R-FCHL-atom model (atomic-decomposition FCHL kernel).

Runs in .venvs/b1-qml (Python 3.11, numpy 1.24). No torch, no labels read.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import qml.fchl as fchl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    art = np.load(Path(args.artifact) / "model.npz", allow_pickle=False)
    landmarks = art["landmarks_fchl"]
    beta = art["beta"]
    sigma = float(art["sigma"])
    y_offset = float(art["y_offset"])
    cut_distance = float(art["cut_distance"])
    atomref = {int(k): float(v) for k, v in zip(art["atomref_elements"], art["atomref_values"])}

    kkwargs = dict(
        two_body_scaling=float(np.sqrt(8.0)), three_body_scaling=1.6, two_body_width=0.2,
        three_body_width=float(np.pi), two_body_power=4.0, three_body_power=2.0,
        cut_start=1.0, cut_distance=cut_distance, fourier_order=1, alchemy="off",
    )

    d = np.load(args.input, allow_pickle=False, mmap_mode="r")
    zf, pf, off = d["z_flat"], d["pos_flat"], d["offsets"]
    n = len(off) - 1
    preds = np.empty(n, dtype=np.float64)
    chunk = 250
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        Rc = np.empty((e - s, 29, 5, 29), dtype=np.float64)
        for j in range(s, e):
            Rc[j - s] = fchl.generate_representation(
                np.asarray(pf[off[j]:off[j + 1]], dtype=np.float64),
                np.asarray(zf[off[j]:off[j + 1]], dtype=np.int64),
                max_size=29, neighbors=29, cut_distance=cut_distance,
            )
        K = fchl.get_local_kernels(Rc, landmarks, [sigma], **kkwargs)[0]
        refs = np.array([sum(atomref[int(v)] for v in zf[off[j]:off[j + 1]]) for j in range(s, e)])
        preds[s:e] = K @ beta + refs + y_offset

    assert preds.shape == (n,) and np.all(np.isfinite(preds))
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, preds)


if __name__ == "__main__":
    main()
