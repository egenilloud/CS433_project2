"""Choix du seuil de décision et calibration des probabilités (indépendant du modèle).

Deux idées à ne pas confondre :
- CALIBRER : faire en sorte qu'un score de 0.3 corresponde vraiment à ~30 % de cas positifs.
- CHOISIR LE SEUIL : décider à partir de quel score on déclenche une alerte (compromis précision / rappel).
Les deux se font sur les prédictions out-of-fold (cv_predict), jamais sur le test.
"""

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

GRID = np.round(np.arange(0.01, 1.0, 0.01), 2)      # seuils testés : 0.01, 0.02, ..., 0.99


# --------------------------------------------------------------------------
# Choix du seuil
# --------------------------------------------------------------------------
def threshold_table(y_true, score, thresholds=GRID):
    """Précision, rappel, F1, F2 et nombre d'alertes pour chaque seuil (alerte si score >= seuil)."""
    y = np.asarray(y_true).astype(int)
    s = np.asarray(score, dtype=float)
    n_pos = (y == 1).sum()
    rows = []
    for t in thresholds:
        pred = s >= t
        tp = int((pred & (y == 1)).sum())
        fp = int((pred & (y == 0)).sum())
        precision = tp / (tp + fp) if (tp + fp) else np.nan
        recall = tp / n_pos
        f1 = 2 * precision * recall / (precision + recall) if tp else 0.0
        f2 = 5 * precision * recall / (4 * precision + recall) if tp else 0.0   # le rappel compte 2x plus
        rows.append({"seuil": t, "alertes": tp + fp, "precision": precision,
                     "rappel": recall, "f1": f1, "f2": f2})
    return pd.DataFrame(rows)


def choose_threshold(y_true, score, criterion="f1", min_precision=None, min_recall=None, thresholds=GRID):
    """Seuil qui optimise un critère choisi à l'avance :

    "f1"                  : meilleur équilibre précision / rappel
    "f2"                  : comme F1 mais le rappel compte 2x plus (rater un début est plus grave qu'une fausse alerte)
    "recall_at_precision" : meilleur rappel avec une précision >= min_precision
    "precision_at_recall" : meilleure précision avec un rappel >= min_recall
    """
    tab = threshold_table(y_true, score, thresholds)
    if criterion in ("f1", "f2"):
        best = tab.loc[tab[criterion].idxmax()]
    elif criterion == "recall_at_precision":
        ok = tab[tab["precision"] >= min_precision]
        if ok.empty:
            raise ValueError(f"Aucun seuil n'atteint une précision de {min_precision}")
        best = ok.sort_values(["rappel", "seuil"], ascending=[False, False]).iloc[0]
    elif criterion == "precision_at_recall":
        ok = tab[tab["rappel"] >= min_recall]
        if ok.empty:
            raise ValueError(f"Aucun seuil n'atteint un rappel de {min_recall}")
        best = ok.sort_values(["precision", "seuil"], ascending=[False, True]).iloc[0]
    else:
        raise ValueError(f"critère inconnu : {criterion!r}")
    return {"threshold": float(best["seuil"]), "precision": float(best["precision"]),
            "recall": float(best["rappel"]), "f1": float(best["f1"]), "alertes": int(best["alertes"])}


def threshold_by_fold(oof, score_col="p_rf", **kwargs):
    """Seuil choisi séparément dans chaque fold : s'ils sont très différents, le seuil est instable."""
    out = {}
    for f, g in oof.groupby("fold"):
        try:
            out[f] = choose_threshold(g["y"], g[score_col], **kwargs)["threshold"]
        except ValueError:
            out[f] = np.nan
    return pd.Series(out, name="seuil par fold")


# --------------------------------------------------------------------------
# Calibration des probabilités
# --------------------------------------------------------------------------
def _logit(p, eps=1e-4):
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    return np.log(p / (1 - p))


def fit_calibrator(score, y, method="sigmoid"):
    """Apprend la correspondance « score du modèle -> fréquence réelle » et retourne une fonction.

    À ajuster sur les prédictions out-of-fold, puis à appliquer au test.
    "sigmoid"  : régression logistique sur le logit du score (2 paramètres, stable)
    "isotonic" : fonction en escalier croissante (plus flexible, demande plus de données)
    La calibration ne change pas le classement des jours, donc (presque) pas la PR AUC.
    """
    s = np.asarray(score, dtype=float)
    y = np.asarray(y).astype(int)
    if method == "isotonic":
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(s, y)
        return lambda new: iso.predict(np.asarray(new, dtype=float))
    if method == "sigmoid":
        lr = LogisticRegression(C=1e6).fit(_logit(s).reshape(-1, 1), y)
        return lambda new: lr.predict_proba(_logit(new).reshape(-1, 1))[:, 1]
    raise ValueError(f"méthode inconnue : {method!r}")


def calibration_table(y_true, proba, n_bins=10):
    """Découpe les prédictions en n_bins groupes de même taille (par probabilité croissante) et compare,
    dans chaque groupe, la probabilité moyenne prédite à la fréquence réelle de la cible."""
    df = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(proba, dtype=float)})
    df["bin"] = pd.qcut(df["p"], q=n_bins, duplicates="drop")
    return (df.groupby("bin", observed=True)
              .agg(proba_moyenne=("p", "mean"), frequence_reelle=("y", "mean"), n=("y", "size"))
              .reset_index(drop=True))
