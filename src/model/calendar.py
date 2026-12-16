"""Calendar method.

- compare_cycle_lengths / cycle_length_agreement: 03_calendar.ipynb
  (cycle length measured between onsets vs reported length).
- calendar_score / calendar_predict: baseline used in 04_logistic_regression.
"""
import pandas as pd
from scipy import stats


def compare_cycle_lengths(diary):
    """One row per participant: measured vs reported cycle length."""
    diary = diary.sort_values(["participant_id", "diary_day"])
    rows = []
    for participant_id, g in diary.groupby("participant_id"):
        onset_days = g.loc[g["is_onset"].astype(bool), "diary_day"]
        cycle_lengths = onset_days.diff().dropna()  # days between 2 onsets
        rows.append(
            {
                "participant_id": participant_id,
                "n_cycles": len(cycle_lengths),
                "calculated_length": cycle_lengths.mean(),
                "calculated_variety": cycle_lengths.std(ddof=1),
                "reported_length": g["menstrual_cycle_length"].iloc[0],
                "reported_variety": g["menstrual_cycle_variety"].iloc[0],
                "added_line": bool(g["added_line"].astype(bool).any()),
            }
        )
    comparison = pd.DataFrame(rows)
    comparison["reported_length"] = pd.to_numeric(
        comparison["reported_length"], errors="coerce"
    )
    return comparison


def cycle_length_agreement(
    comparison, min_cycles=2, tolerances=(1, 2, 3, 5), only_complete=False
):
    """Agreement between measured and reported length (aggregates only).

    Positive bias = missed onsets (2 cycles merged into 1);
    negative bias = false onsets (spotting counted as a period).
    """
    c = comparison[comparison["n_cycles"] >= min_cycles].copy()
    if only_complete:
        c = c[~c["added_line"]]
    c = c.dropna(subset=["calculated_length", "reported_length"])
    diff = c["calculated_length"] - c["reported_length"]

    rho, p_value = stats.spearmanr(c["calculated_length"], c["reported_length"])
    summary = {
        "n_participants": int(len(c)),
        "bias": float(diff.mean()),
        "mean_abs_error": float(diff.abs().mean()),
        "median_abs_error": float(diff.abs().median()),
    }
    for tol in tolerances:
        summary[f"within_{tol}_days"] = float((diff.abs() <= tol).mean())
    summary["spearman_r"] = float(rho)
    summary["spearman_p"] = float(p_value)
    return summary


def calendar_score(X_part):
    """Continuous score: the closer the expected onset, the higher the score."""
    dte = X_part["days_to_expected"]
    return -dte.fillna(dte.max())


def calendar_predict(X_part, horizon):
    """Binary prediction: onset predicted if days_to_expected <= horizon."""
    return (X_part["days_to_expected"] <= horizon).astype(int)
