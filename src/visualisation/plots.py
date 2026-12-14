"""Graphiques d'évaluation. Chaque fonction affiche une figure (plt.show())."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, average_precision_score, precision_recall_curve

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})


def plot_cv_scores(scores_by_model, folds=None, reference=None, reference_label="référence"):
    """PR AUC par fold pour plusieurs modèles : une ligne grise = un fold, carré rouge = moyenne ± écart-type."""
    labels = list(scores_by_model)
    data = np.vstack([scores_by_model[k] for k in labels])          # (modèles, folds)
    folds = folds if folds is not None else range(1, data.shape[1] + 1)
    n = len(labels)

    fig, ax = plt.subplots(figsize=(max(6.5, 1.4 * n), 4.2))
    for i, f in enumerate(folds):
        ax.plot(range(n), data[:, i], "o-", color="lightgray", zorder=1)
        ax.annotate(f"fold {f}", (n - 1, data[-1, i]), xytext=(7, 0), textcoords="offset points",
                    fontsize=8, va="center")
    ax.errorbar(range(n), data.mean(axis=1), yerr=data.std(axis=1), fmt="s", color="C3",
                capsize=5, zorder=3, label="moyenne ± écart-type")
    if reference is not None:
        ax.axhline(reference, ls="--", color="gray", lw=1, label=reference_label)
    ax.set_xticks(range(n), labels, rotation=20 if n > 3 else 0, ha="right" if n > 3 else "center")
    ax.set_xlim(-0.4, n - 0.3)
    ax.set_ylabel("PR AUC (validation)")
    ax.legend(fontsize=8, loc="lower right")
    plt.tight_layout(); plt.show()


def plot_pr_curves(y_true, scores_by_model, point=None, point_label="seuil choisi"):
    """Courbes précision-rappel. `point` = (rappel, précision) à marquer, ex. le seuil 0.5 du RF."""
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for name, score in scores_by_model.items():
        prec, rec, _ = precision_recall_curve(y_true, score)
        ax.plot(rec, prec, label=f"{name} (PR AUC {average_precision_score(y_true, score):.3f})")
    ax.axhline(np.mean(y_true), ls=":", color="gray", label=f"Hasard ({np.mean(y_true):.3f})")
    if point is not None:
        ax.scatter([point[0]], [point[1]], s=60, color="C3", zorder=3, label=point_label)
    ax.set_xlabel("Rappel"); ax.set_ylabel("Précision"); ax.set_ylim(0, 1.02)
    ax.legend(fontsize=8, loc="lower left")
    plt.tight_layout(); plt.show()


def plot_confusion_matrices(y_true, preds_by_model):
    """Matrices de confusion normalisées par ligne (une par modèle). `preds_by_model` = {nom: prédictions 0/1}."""
    labels = ["pas de règles\ndans 7 j", "règles\ndans 7 j"]
    fig, axes = plt.subplots(1, len(preds_by_model), figsize=(4.5 * len(preds_by_model), 4), squeeze=False)
    for ax, (name, pred) in zip(axes[0], preds_by_model.items()):
        ConfusionMatrixDisplay.from_predictions(y_true, pred, normalize="true", display_labels=labels,
                                                cmap="Blues", values_format=".2f", colorbar=False, ax=ax)
        ax.set_title(name); ax.set_xlabel("Prédit"); ax.set_ylabel("Réel")
    plt.tight_layout(); plt.show()


def plot_importances(imp_tree, perm, top_n=12):
    """Gauche : importance d'impureté. Droite : importance par permutation (moyenne ± écart-type entre folds)."""
    perm_mean, perm_std = perm.mean(axis=1), perm.std(axis=1)
    top = perm_mean.sort_values().index[-top_n:]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].barh(imp_tree.tail(top_n).index, imp_tree.tail(top_n).values)
    axes[0].set_title("Importance d'impureté (entraîné sur tout le train)")
    axes[1].barh(top, perm_mean[top].values, xerr=perm_std[top].values, capsize=3, color="C1")
    axes[1].set_title("Importance par permutation (validation, baisse de PR AUC)")
    plt.tight_layout(); plt.show()


def plot_cycle_position(oof, max_days=45, min_rows=10):
    """Fréquence réelle de la cible et probabilité moyenne prédite, selon les jours depuis le dernier début de règles."""
    d = oof[oof["days_since_onset"].notna()].copy()
    d["dso"] = d["days_since_onset"].clip(upper=max_days)
    g = d.groupby("dso").agg(reel=("y", "mean"), predit=("p_rf", "mean"), n=("y", "size"))
    g = g[g["n"] >= min_rows]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(g.index, g["reel"], "o-", label="fréquence réelle (cible = 1)")
    ax.plot(g.index, g["predit"], "s--", label="probabilité moyenne prédite (RF)")
    ax.set_xlabel(f"jours depuis le dernier début de règles (plafonné à {max_days})")
    ax.set_ylabel("proportion / probabilité")
    ax.legend(fontsize=8)
    plt.tight_layout(); plt.show()


def plot_per_participant(pp):
    """PR AUC du RF pour chaque participante, selon sa proportion de jours positifs.
    La diagonale = niveau du hasard pour cette participante : au-dessus, le RF fait mieux que le hasard."""
    xmax = max(0.5, pp["prevalence"].max() * 1.1)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(pp["prevalence"], pp["ap_rf"], alpha=0.7)
    ax.plot([0, xmax], [0, xmax], "k--", lw=1, label="niveau du hasard")
    ax.set_xlim(0, xmax); ax.set_ylim(0, 1.02)
    ax.set_xlabel("proportion de jours positifs de la participante")
    ax.set_ylabel("PR AUC du RF")
    ax.legend(fontsize=8, loc="lower right")
    plt.tight_layout(); plt.show()
    print(f"PR AUC médiane : {pp['ap_rf'].median():.3f} ; "
          f"au-dessus du hasard pour {(pp['ap_rf'] > pp['prevalence']).mean():.0%} des {len(pp)} participantes")
