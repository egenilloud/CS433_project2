"""Evaluation metrics (model-independent).

The "oof" functions expect the DataFrame returned by random_forest.cv_predict:
columns fold, participant_id, y, p_rf, p_cal, is_bleeding, days_since_onset.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


# --------------------------------------------------------------------------
# Cross-validation
# --------------------------------------------------------------------------
def pr_auc_per_fold(oof, score_col="p_rf"):
    """PR AUC of `score_col` for each validation fold (array sorted by fold)."""
    return np.array([average_precision_score(g["y"], g[score_col]) for _, g in oof.groupby("fold")])


def format_scores(name, scores):
    """One readable line: mean ± standard deviation and the score of each fold."""
    return f"{name:<30} PR AUC CV = {np.mean(scores):.3f} ± {np.std(scores):.3f}   per fold : {np.round(scores, 3)}"


def compare_scores(scores_by_model, folds=None):
    """Fold x model table + mean / std rows. `scores_by_model` = {name: scores}."""
    df = pd.DataFrame(scores_by_model)
    df.index = [f"fold {f}" for f in (folds if folds is not None else range(1, len(df) + 1))]
    mean, std = df.mean(), df.std(ddof=0)
    df.loc["mean"], df.loc["std"] = mean, std
    return df


# --------------------------------------------------------------------------
# Evaluation on the test set
# --------------------------------------------------------------------------
def report_binary(name, y_true, score, pred):
    """Print ROC AUC, PR AUC and the classification report; return a dict.

    score : continuous value (probability) -> ROC AUC / PR AUC
    pred  : 0/1 decision (threshold applied) -> precision / recall
    """
    rep = {
        "roc_auc": roc_auc_score(y_true, score),
        "pr_auc": average_precision_score(y_true, score),
        "chance": float(np.mean(y_true)),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
    }
    print(f"=== {name} ===")
    print(f"ROC AUC : {rep['roc_auc']:.3f}")
    print(f"PR AUC  : {rep['pr_auc']:.3f} | chance = {rep['chance']:.3f}")
    print(classification_report(y_true, pred, digits=3, zero_division=0))
    return rep


def recall_at_precision(y_true, score, min_precision):
    """Best recall reachable with a precision >= min_precision (NaN if impossible)."""
    prec, rec, _ = precision_recall_curve(y_true, score)
    ok = prec[:-1] >= min_precision
    return float(rec[:-1][ok].max()) if ok.any() else float("nan")


# --------------------------------------------------------------------------
# Diagnostics on out-of-fold predictions
# --------------------------------------------------------------------------
def per_participant_pr_auc(oof, score_cols=("p_rf",)):
    """PR AUC of each participant (those who have both positive AND negative days).

    Columns: participant_id, prevalence (= PR AUC of a random model for her),
    then ap_rf (and ap_cal if "p_cal" is requested in score_cols).
    """
    names = {"p_rf": "ap_rf", "p_cal": "ap_cal"}
    rows = []
    for pid, g in oof.groupby("participant_id"):
        if g["y"].nunique() == 2:
            row = {"participant_id": pid, "prevalence": g["y"].mean()}
            for c in score_cols:
                row[names.get(c, c)] = average_precision_score(g["y"], g[c])
            rows.append(row)
    return pd.DataFrame(rows)


def masked_comparison(oof, masks=None, score_cols=("p_rf",)):
    """PR AUC on subsets of rows (mask test without retraining).
    Add "p_cal" to score_cols to also compare against the calendar baseline."""
    labels = {"p_rf": "PR AUC RF", "p_cal": "PR AUC calendar"}
    if masks is None:
        masks = {
            "all rows (current)": np.ones(len(oof), dtype=bool),
            "without bleeding days": (oof["is_bleeding"] == 0).to_numpy(),
            "with known days_since_onset": oof["days_since_onset"].notna().to_numpy(),
            "both": ((oof["is_bleeding"] == 0) & oof["days_since_onset"].notna()).to_numpy(),
        }
    rows = []
    for name, m in masks.items():
        s = oof[m]
        row = {"mask": name, "rows": len(s), "positive target": round(s["y"].mean(), 3)}
        for c in score_cols:
            row[labels.get(c, c)] = round(average_precision_score(s["y"], s[c]), 3)
        rows.append(row)
    return pd.DataFrame(rows)
