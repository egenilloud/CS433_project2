"""Evaluation plots. Each function displays one figure (plt.show())."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, average_precision_score, precision_recall_curve

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})


def plot_cv_scores(scores_by_model, folds=None, reference=None, reference_label="reference"):
    """PR AUC per fold for several models: one grey line = one fold, red square = mean ± standard deviation."""
    labels = list(scores_by_model)
    data = np.vstack([scores_by_model[k] for k in labels])          # (models, folds)
    folds = folds if folds is not None else range(1, data.shape[1] + 1)
    n = len(labels)

    fig, ax = plt.subplots(figsize=(max(6.5, 1.4 * n), 4.2))
    for i, f in enumerate(folds):
        ax.plot(range(n), data[:, i], "o-", color="lightgray", zorder=1)
        ax.annotate(f"fold {f}", (n - 1, data[-1, i]), xytext=(7, 0), textcoords="offset points",
                    fontsize=8, va="center")
    ax.errorbar(range(n), data.mean(axis=1), yerr=data.std(axis=1), fmt="s", color="C3",
                capsize=5, zorder=3, label="mean ± std")
    if reference is not None:
        ax.axhline(reference, ls="--", color="gray", lw=1, label=reference_label)
    ax.set_xticks(range(n), labels, rotation=20 if n > 3 else 0, ha="right" if n > 3 else "center")
    ax.set_xlim(-0.4, n - 0.3)
    ax.set_ylabel("PR AUC (validation)")
    ax.legend(fontsize=8, loc="lower right")
    plt.tight_layout(); plt.show()


def plot_pr_curves(y_true, scores_by_model, point=None, point_label="chosen threshold"):
    """Precision-recall curves. `point` = (recall, precision) to mark, e.g. the RF's 0.5 threshold."""
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for name, score in scores_by_model.items():
        prec, rec, _ = precision_recall_curve(y_true, score)
        ax.plot(rec, prec, label=f"{name} (PR AUC {average_precision_score(y_true, score):.3f})")
    ax.axhline(np.mean(y_true), ls=":", color="gray", label=f"Chance ({np.mean(y_true):.3f})")
    if point is not None:
        ax.scatter([point[0]], [point[1]], s=60, color="C3", zorder=3, label=point_label)
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_ylim(0, 1.02)
    ax.legend(fontsize=8, loc="lower left")
    plt.tight_layout(); plt.show()


def plot_confusion_matrices(y_true, preds_by_model):
    """Row-normalized confusion matrices (one per model). `preds_by_model` = {name: 0/1 predictions}."""
    labels = ["no period\nwithin 7 d", "period\nwithin 7 d"]
    fig, axes = plt.subplots(1, len(preds_by_model), figsize=(4.5 * len(preds_by_model), 4), squeeze=False)
    for ax, (name, pred) in zip(axes[0], preds_by_model.items()):
        ConfusionMatrixDisplay.from_predictions(y_true, pred, normalize="true", display_labels=labels,
                                                cmap="Blues", values_format=".2f", colorbar=False, ax=ax)
        ax.set_title(name); ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    plt.tight_layout(); plt.show()


def plot_importances(imp_tree, perm, top_n=12):
    """Left: impurity importance. Right: permutation importance (mean ± std across folds)."""
    perm_mean, perm_std = perm.mean(axis=1), perm.std(axis=1)
    top = perm_mean.sort_values().index[-top_n:]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].barh(imp_tree.tail(top_n).index, imp_tree.tail(top_n).values)
    axes[0].set_title("Impurity importance (trained on the whole train set)")
    axes[1].barh(top, perm_mean[top].values, xerr=perm_std[top].values, capsize=3, color="C1")
    axes[1].set_title("Permutation importance (validation, drop in PR AUC)")
    plt.tight_layout(); plt.show()


def plot_cycle_position(oof, max_days=45, min_rows=10):
    """Actual frequency of the target and mean predicted probability, by days since the last period start."""
    d = oof[oof["days_since_onset"].notna()].copy()
    d["dso"] = d["days_since_onset"].clip(upper=max_days)
    g = d.groupby("dso").agg(actual=("y", "mean"), predicted=("p_rf", "mean"), n=("y", "size"))
    g = g[g["n"] >= min_rows]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(g.index, g["actual"], "o-", label="actual frequency (target = 1)")
    ax.plot(g.index, g["predicted"], "s--", label="mean predicted probability (RF)")
    ax.set_xlabel(f"days since the last period start (capped at {max_days})")
    ax.set_ylabel("proportion / probability")
    ax.legend(fontsize=8)
    plt.tight_layout(); plt.show()


def plot_per_participant(pp):
    """RF PR AUC for each participant, as a function of her share of positive days.
    The diagonal = chance level for that participant: above it, the RF does better than chance."""
    xmax = max(0.5, pp["prevalence"].max() * 1.1)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(pp["prevalence"], pp["ap_rf"], alpha=0.7)
    ax.plot([0, xmax], [0, xmax], "k--", lw=1, label="chance level")
    ax.set_xlim(0, xmax); ax.set_ylim(0, 1.02)
    ax.set_xlabel("participant's share of positive days")
    ax.set_ylabel("RF PR AUC")
    ax.legend(fontsize=8, loc="lower right")
    plt.tight_layout(); plt.show()
    print(f"Median PR AUC: {pp['ap_rf'].median():.3f}; "
          f"above chance for {(pp['ap_rf'] > pp['prevalence']).mean():.0%} of the {len(pp)} participants")
