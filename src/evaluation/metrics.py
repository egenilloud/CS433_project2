"""Evaluation metrics shared by all models.

Two families of metrics:
- ranking metrics (PR AUC, ROC AUC): independent of decision threshold;
- threshold metrics (accuracy, F1, precision, recall): depend on the threshold.

The threshold is never chosen on the data being evaluated:
- in cross-validation, the threshold of a fold is chosen on other folds;
- for the final test, it is chosen on all cross-validation predictions.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def choose_threshold(y_true, score):
    """Threshold that maximises the F1 score on (y_true, score)."""
    precision, recall, thresholds = precision_recall_curve(y_true, score)
    # the last point of the curve has no associated threshold
    precision, recall = precision[:-1], recall[:-1]
    denom = precision + recall
    f1 = np.divide(
        2 * precision * recall, denom, out=np.zeros_like(denom), where=denom > 0
    )
    return float(thresholds[np.argmax(f1)])


def ranking_metrics(y_true, score):
    """Threshold-free metrics, plus the base rate (PR AUC of a random model)."""
    y_true = np.asarray(y_true)
    return {
        "pr_auc": average_precision_score(y_true, score),
        "roc_auc": roc_auc_score(y_true, score),
        "base_rate": float(y_true.mean()),
    }


def threshold_metrics(y_true, score, threshold):
    """Threshold metrics: a day is predicted positive if score >= threshold.

    accuracy_always_0 = accuracy of a model that always answers "no onset";
    report it next to the accuracy (otherwise the accuracy is misleading).
    """
    y_true = np.asarray(y_true)
    pred = (np.asarray(score) >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "accuracy": accuracy_score(y_true, pred),
        "accuracy_always_0": float(1 - y_true.mean()),
        "f1": f1_score(y_true, pred, zero_division=0),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
    }


def evaluate(y_true, score, threshold):
    """All metrics for one dataset and a given threshold."""
    return {
        **ranking_metrics(y_true, score),
        **threshold_metrics(y_true, score, threshold),
    }


def evaluate_cv(fold_results, fixed_threshold=None):
    """Evaluate the cross-validation folds.

    fold_results: list of (y_true, score), one item per validation fold.
    fixed_threshold: imposed threshold (e.g. the calendar rule). Otherwise, the
        threshold of each fold is chosen on the predictions of the OTHER folds
        (no leakage).

    Returns a DataFrame: one row per fold, one column per metric.
    """
    rows = []
    for k, (y_k, s_k) in enumerate(fold_results):
        if fixed_threshold is None:
            others = [j for j in range(len(fold_results)) if j != k]
            y_o = np.concatenate([np.asarray(fold_results[j][0]) for j in others])
            s_o = np.concatenate([np.asarray(fold_results[j][1]) for j in others])
            threshold = choose_threshold(y_o, s_o)
        else:
            threshold = fixed_threshold
        rows.append({"fold": k, **evaluate(y_k, s_k, threshold)})
    return pd.DataFrame(rows).set_index("fold")


def final_threshold(fold_results):
    """Threshold for the final test: chosen on all cross-validation predictions."""
    y_all = np.concatenate([np.asarray(y) for y, _ in fold_results])
    s_all = np.concatenate([np.asarray(s) for _, s in fold_results])
    return choose_threshold(y_all, s_all)


def summarize(cv_table, metrics=("pr_auc", "f1", "accuracy", "roc_auc")):
    """ "mean ± std" summary over the folds, for a report table."""
    out = {}
    for m in metrics:
        values = cv_table[m]
        out[m] = f"{values.mean():.3f} ± {values.std(ddof=0):.3f}"
    return pd.Series(out)


def calendar_threshold(horizon):
    """Calendar rule expressed on the score -days_to_expected:
    onset predicted if days_to_expected <= horizon  <=>  score >= -horizon."""
    return -float(horizon)
