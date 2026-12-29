#!/usr/bin/env python3
"""Independently verify reported metrics from saved per-molecule prediction files.

Does NOT decrypt or access labels from anywhere except the frozen evaluation record's
saved test ground-truth npy (exported by the final evaluator into a restricted audit file
ONLY after final evaluation is complete).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.metrics.regression import mae_ev, rmse_ev, paired_bootstrap_ci  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final-dir", required=True, help="Output directory from 06_evaluate_frozen.py")
    ap.add_argument("--test-labels-npy", required=True, help="y_true test array saved after final unsealing")
    args = ap.parse_args()

    final_dir = Path(args.final_dir)
    metrics = json.loads((final_dir / "final_metrics.json").read_text())
    y_true = np.load(args.test_labels_npy)
    target_pred = np.load(final_dir / "predictions" / "target_test_pred_ev.npy")

    assert np.isclose(metrics["target_primary_mae_ev_test"], mae_ev(y_true, target_pred), atol=1e-15)

    max_mae_discrepancy = 0.0
    for entry in metrics["results"]:
        pred = np.load(final_dir / "predictions" / f"{entry['submission_id']}_test_pred.npy")
        m_mae = mae_ev(y_true, pred)
        m_rmse = rmse_ev(y_true, pred)
        m_ci = paired_bootstrap_ci(
            y_true, pred, target_pred,
            n_boot=int(entry["test_paired_vs_target"]["n_boot"]),
            alpha=0.05,
            seed=int(entry["test_paired_vs_target"]["seed"]),
        )
        max_mae_discrepancy = max(max_mae_discrepancy, abs(m_mae - entry["test_mae_ev"]))
        assert abs(m_rmse - entry["test_rmse_ev"]) < 1e-12
        assert abs(m_ci["ci_low_ev"] - entry["test_paired_vs_target"]["ci_low_ev"]) < 1e-15
        assert abs(m_ci["ci_high_ev"] - entry["test_paired_vs_target"]["ci_high_ev"]) < 1e-15

    assert max_mae_discrepancy < 1e-12
    print(f"VERIFIED: all MAE/RMSE/paired bootstrap numbers recompute consistently (max MAE diff {max_mae_discrepancy:.2e}).")


if __name__ == "__main__":
    main()
