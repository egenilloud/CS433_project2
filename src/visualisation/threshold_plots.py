"""Graphiques pour le choix du seuil et la calibration."""

import matplotlib.pyplot as plt

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})


def plot_threshold_curves(table, chosen=None, default=0.5):
    """Précision, rappel et F1 en fonction du seuil (table = metrics.threshold.threshold_table)."""
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(table["seuil"], table["precision"], label="précision")
    ax.plot(table["seuil"], table["rappel"], label="rappel")
    ax.plot(table["seuil"], table["f1"], "--", color="gray", label="F1")
    if default is not None:
        ax.axvline(default, color="gray", ls=":", lw=1, label=f"seuil par défaut ({default})")
    if chosen is not None:
        ax.axvline(chosen, color="C3", ls="-.", label=f"seuil choisi ({chosen:.2f})")
    ax.set_xlabel("seuil (alerte si score ≥ seuil)")
    ax.set_ylabel("valeur")
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=8, loc="lower center", ncol=3)
    plt.tight_layout(); plt.show()


def plot_calibration(tables_by_name):
    """Courbe de calibration : sur la diagonale, une probabilité prédite de 0.3 correspond à 30 % de cas réels.
    Au-dessus de la diagonale le modèle sous-estime, en dessous il surestime."""
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="calibration parfaite")
    for name, t in tables_by_name.items():
        ax.plot(t["proba_moyenne"], t["frequence_reelle"], "o-", label=name)
    ax.set_xlabel("probabilité moyenne prédite")
    ax.set_ylabel("fréquence réelle de la cible")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.legend(fontsize=8, loc="upper left")
    plt.tight_layout(); plt.show()
