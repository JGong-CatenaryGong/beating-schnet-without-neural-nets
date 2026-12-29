"""Unit tests for BoB, Nystrom KRR leak-freedom, metrics, and static nonnn audit.

Run with:
  PYTHONPATH=. .venvs/nonnn/bin/python tests/test_bob_and_metrics.py
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from src.data_api.pack import TrainPack
from src.baselines.bob_krr import (
    BoBTransformer, NystromLaplacianKRR, compute_atomrefs, predict_atomref, bob_from_frozen
)
from src.metrics.regression import paired_bootstrap_ci, mae_ev
from scripts.verify_nonnn_audit import audit_dir


def main():
    root = Path(__file__).resolve().parents[1]
    tp = TrainPack(root / "search/shared_data/train_molecules.npz")

    # 1. BoB invariance
    z32, p32, _ = tp.get_many(np.arange(32))
    bob = BoBTransformer().fit(z32, p32)
    X, over = bob.transform(z32, p32)
    rng = np.random.default_rng(7)
    za, pa = [], []
    for z, p in zip(z32, p32):
        perm = rng.permutation(len(z))
        Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(Q) < 0:
            Q[:, 0] *= -1
        za.append(z[perm])
        pa.append(p[perm] @ Q.T + rng.normal(size=3) * 10.0)
    Xp, _ = bob.transform(za, pa)
    assert np.max(np.abs(X - Xp)) < 1e-10, np.max(np.abs(X - Xp))
    print("[PASS] BoB permutation/rotation/translation invariance")

    # 2. Bag length strictly fit on train: oversized molecule keeps feature dim and reports overflow
    big_z = np.array([6] * 40 + [1] * 50, dtype=np.int64)
    big_p = rng.normal(size=(len(big_z), 3)) * 2.0 + np.arange(len(big_z))[:, None] * 1.5
    Xbig, over_big = bob.transform([big_z], [big_p])
    assert Xbig.shape == (1, bob.feature_dim_)
    assert np.any(over_big > 0), "Expected overflow on oversized synthetic molecule"
    print("[PASS] Bag overflow fixed rule (fixed feature dim, overflow recorded)")

    # 3. Frozen reconstruction produces identical transform
    bob2 = bob_from_frozen(bob.elements, bob.max_diag, bob.max_pair)
    X2, _ = bob2.transform(z32, p32)
    assert np.array_equal(X, X2)
    print("[PASS] BoB frozen parameter serialization/reconstruction")

    # 4. Nystrom KRR does not depend on held-out labels or held-out geometries
    ztr, ptr, ytr = tp.get_many(np.arange(600))
    bob600 = BoBTransformer().fit(ztr, ptr)
    Xtr, _ = bob600.transform(ztr, ptr)
    ar1 = compute_atomrefs(ztr, ytr)
    y_res1 = ytr - predict_atomref(ztr, ar1)
    m1 = NystromLaplacianKRR(sigma=200.0, reg_lambda=1e-5, n_landmarks=200, seed=123).fit(Xtr, y_res1)
    # Train again with the SAME training arrays (deterministic landmark seed)
    m2 = NystromLaplacianKRR(sigma=200.0, reg_lambda=1e-5, n_landmarks=200, seed=123).fit(Xtr, y_res1)
    Xeval, _ = bob600.transform(z32, p32)
    assert np.allclose(m1.predict(Xeval), m2.predict(Xeval), atol=1e-10)
    # Landmarks must only come from training rows
    assert all(any(np.allclose(lm, x, atol=1e-12) for x in Xtr) for lm in m1.landmarks_)
    print("[PASS] Nystrom KRR deterministic reproducibility & landmarks from train-only")

    # 5. Paired bootstrap exact constant difference case
    y_t = np.linspace(-100.0, -50.0, 1000)
    pa = y_t + 0.01
    pb = y_t + 0.05
    res = paired_bootstrap_ci(y_t, pa, pb, n_boot=2000, seed=123)
    assert abs(res["mean_diff_ev"] - (-0.04)) < 1e-12
    assert abs(res["ci_high_ev"] - (-0.04)) < 1e-12 and res["significant_negative"]
    print("[PASS] Paired bootstrap CI correctness")

    # 6. Static nonnn audit positive and negative
    rep_clean = audit_dir(root / "src" / "baselines" / "b0_submission")
    assert rep_clean["auto_audit_passed"], rep_clean
    with tempfile.TemporaryDirectory(dir="/tmp") as td:
        bad = Path(td) / "train.py"
        bad.write_text("import torch\n", encoding="utf-8")
        rep_bad = audit_dir(Path(td))
        assert not rep_bad["auto_audit_passed"], "Audit should catch torch import"
    print("[PASS] Static non-neural audit positive/negative checks")


if __name__ == "__main__":
    main()
