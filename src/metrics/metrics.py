"""Métriques d'évaluation (indépendantes du modèle).

Les fonctions "oof" attendent le DataFrame retourné par random_forest.cv_predict :
colonnes fold, participant_id, y, p_rf, p_cal, is_bleeding, days_since_onset.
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
# Validation croisée
# --------------------------------------------------------------------------
def pr_auc_per_fold(oof, score_col="p_rf"):
    """PR AUC de `score_col` pour chaque fold de validation (tableau trié par fold)."""
    return np.array([average_precision_score(g["y"], g[score_col]) for _, g in oof.groupby("fold")])


def format_scores(name, scores):
    """Une ligne lisible : moyenne ± écart-type et score de chaque fold."""
    return f"{name:<30} PR AUC CV = {np.mean(scores):.3f} ± {np.std(scores):.3f}   par fold : {np.round(scores, 3)}"


def compare_scores(scores_by_model, folds=None):
    """Tableau fold x modèle + lignes moyenne / écart-type. `scores_by_model` = {nom: scores}."""
    df = pd.DataFrame(scores_by_model)
    df.index = [f"fold {f}" for f in (folds if folds is not None else range(1, len(df) + 1))]
    mean, std = df.mean(), df.std(ddof=0)
    df.loc["moyenne"], df.loc["écart-type"] = mean, std
    return df


# --------------------------------------------------------------------------
# Évaluation sur le test
# --------------------------------------------------------------------------
def report_binary(name, y_true, score, pred):
    """Affiche ROC AUC, PR AUC et le rapport de classification ; retourne un dict.

    score : valeur continue (probabilité) -> ROC AUC / PR AUC
    pred  : décision 0/1 (seuil appliqué) -> précision / rappel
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
    print(f"PR AUC  : {rep['pr_auc']:.3f} | hasard = {rep['chance']:.3f}")
    print(classification_report(y_true, pred, digits=3, zero_division=0))
    return rep


def recall_at_precision(y_true, score, min_precision):
    """Meilleur rappel atteignable avec une précision >= min_precision (NaN si impossible)."""
    prec, rec, _ = precision_recall_curve(y_true, score)
    ok = prec[:-1] >= min_precision
    return float(rec[:-1][ok].max()) if ok.any() else float("nan")


# --------------------------------------------------------------------------
# Diagnostics sur les prédictions out-of-fold
# --------------------------------------------------------------------------
def per_participant_pr_auc(oof, score_cols=("p_rf",)):
    """PR AUC de chaque participante (celles qui ont des jours positifs ET négatifs).

    Colonnes : participant_id, prevalence (= PR AUC d'un modèle au hasard pour elle),
    puis ap_rf (et ap_cal si "p_cal" est demandé dans score_cols).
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
    """PR AUC sur des sous-ensembles de lignes (test de masques sans réentraîner).
    Ajoute "p_cal" à score_cols pour comparer aussi au calendrier."""
    labels = {"p_rf": "PR AUC RF", "p_cal": "PR AUC calendrier"}
    if masks is None:
        masks = {
            "toutes les lignes (actuel)": np.ones(len(oof), dtype=bool),
            "sans jours de saignement": (oof["is_bleeding"] == 0).to_numpy(),
            "avec days_since_onset connu": oof["days_since_onset"].notna().to_numpy(),
            "les deux": ((oof["is_bleeding"] == 0) & oof["days_since_onset"].notna()).to_numpy(),
        }
    rows = []
    for name, m in masks.items():
        s = oof[m]
        row = {"masque": name, "lignes": len(s), "cible positive": round(s["y"].mean(), 3)}
        for c in score_cols:
            row[labels.get(c, c)] = round(average_precision_score(s["y"], s[c]), 3)
        rows.append(row)
    return pd.DataFrame(rows)
