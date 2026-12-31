"""Core FCHL + Nystrom KRR predictor for B1 (runs inside .venvs/b1-qml, Python 3.11, NO torch)."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import qml.fchl as fchl


def fchl_for_mols(zs, ps):
    out = np.empty((len(zs), 29, 5, 29), dtype=np.float64)
    for i, (z, p) in enumerate(zip(zs, ps)):
        out[i] = fchl.generate_representation(p, z, max_size=29, neighbors=29, cut_distance=5.0)
    return out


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
    atomref = {int(k): float(v) for k, v in zip(art["atomref_elements"], art["atomref_values"])}
    cutoff = float(art["cut_distance"])

    d = np.load(args.input, allow_pickle=False, mmap_mode="r")
    zf, pf, off = d["z_flat"], d["pos_flat"], d["offsets"]
    n = len(off) - 1
    preds = np.empty(n, dtype=np.float64)
    chunk = 1000
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        zs = [np.asarray(zf[off[i]:off[i + 1]], dtype=np.int64) for i in range(s, e)]
        ps = [np.asarray(pf[off[i]:off[i + 1]], dtype=np.float64) for i in range(s, e)]
        Rc = fchl_for_mols(zs, ps)
        K = fchl.get_global_kernels(Rc, landmarks, [sigma], alchemy="off", cut_distance=cutoff)[0]
        preds[s:e] = K @ beta + np.array([sum(atomref[int(v)] for v in z) for z in zs]) + y_offset

    assert preds.shape == (n,) and np.all(np.isfinite(preds))
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, preds)


if __name__ == "__main__":
    main()
