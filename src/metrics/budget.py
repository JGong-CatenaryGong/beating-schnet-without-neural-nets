"""Formal HL track budget and pre-declared early-stop logic (single source of truth)."""
from __future__ import annotations

MAX_FORMAL_PER_TRACK = 40
MIN_FORMAL_BEFORE_EARLY_STOP = 15
EARLY_STOP_PATIENCE = 8


def compute_track_budget_status(track_records: list[dict],
                                max_per_track: int = MAX_FORMAL_PER_TRACK,
                                min_before_early_stop: int = MIN_FORMAL_BEFORE_EARLY_STOP,
                                patience: int = EARLY_STOP_PATIENCE) -> dict:
    """Given formal records for ONE track in chronological append order, compute budget state.

    Improvement = a formal record with status=='ok' and numeric cv_mae_ev strictly lower than
    all previous ok records of this track. Any formal submission (ok or failed) consumes one
    submission of budget and counts toward consecutive non-improving submissions if it did
    not set a new best.
    """
    n = len(track_records)
    best = None
    last_improve_idx = -1
    for i, r in enumerate(track_records):
        if r.get("status") == "ok" and isinstance(r.get("cv_mae_ev"), (int, float)):
            val = float(r["cv_mae_ev"])
            if best is None or val < best - 1e-15:
                best = val
                last_improve_idx = i
    no_improve_streak = n - 1 - last_improve_idx if n > 0 else 0
    # Note: if last_improve_idx == -1 (zero ok submissions so far), streak = n (no best improved)

    budget_exhausted = n >= max_per_track
    early_stop = (n >= min_before_early_stop) and (no_improve_streak >= patience)
    stop = budget_exhausted or early_stop
    reason = "running"
    if budget_exhausted:
        reason = f"max_formal_submissions_per_track ({max_per_track}) reached"
    elif early_stop:
        reason = f"early stop: {no_improve_streak} consecutive formal submissions without new best (>= {patience}) after {n} >= {min_before_early_stop} submissions"

    next_id = f"track_{n+1:03d}"  # caller formats with track name
    return {
        "n_formal": n,
        "max_formal": max_per_track,
        "best_cv_mae_ev": best,
        "consecutive_no_improvement": no_improve_streak,
        "min_before_early_stop": min_before_early_stop,
        "early_stop_patience": patience,
        "stop": stop,
        "stop_reason": reason,
        "next_formal_index": n + 1,
    }
