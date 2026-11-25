"""Construction des features et de la cible, à partir de la table nettoyée.

Règle générale : au jour t, une feature n'utilise que des informations
disponibles au jour t (cycles déjà terminés, jours passés).
Ce qui dépend du train (moyenne de population) est calculé APRÈS le split,
avec population_mean() et add_expected().
"""
import numpy as np
import pandas as pd

# Longueur de cycle attendue : paramètres par défaut (⏳ = décision en attente)
CYCLE_PARAMS = dict(
    max_not_reported_frac=0.2,  # ⏳ cycle fiable si <= 20 % de jours "not reported"
    exclude_truncated_first=True,  # 1er cycle non fiable si journal débute en saignant
    agg="mean",  # ⏳ "mean" ou "median" des cycles fiables
    min_reliable_cycles=2,  # ⏳ cycles fiables pour se fier à la mesure seule
    max_diff_reported=4,  # ⏳ sinon : écart max (jours) mesure vs déclarée
)

RECENT_SYMPTOMS = ["cramps", "headache", "tender_breasts"]

BASE_NUM = [
    "days_since_onset",
    "expected_cycle",
    "days_to_expected",  # calculée par add_expected() après le split
    "is_bleeding",
    "added_line",
    "reported_cycle_length_days",
    "age_years",
    "bmi",
]
BASE_CAT = []  # gender_recorded retiré (une seule valeur)


def feature_groups(temp_mask_bad=True):
    """Groupes de features optionnels : nom -> (numériques, catégorielles)."""
    return {
        "temperature": (
            ["temp_valid", "temp_rel", "temp_change_3d"]
            + ([] if temp_mask_bad else ["temperature_bad_num"]),
            [],
        ),
        "symptoms": (RECENT_SYMPTOMS + [f"{c}_last3" for c in RECENT_SYMPTOMS], []),
        "mucus": ([], ["cervical_mucus_quality"]),
        "digestion": ([], ["digestion_quality"]),
        "sleep": (["sleeping_problem"], []),
    }


def select_features(use_groups, temp_mask_bad=True):
    """Renvoie (NUM_FEATURES, CAT_FEATURES) pour les groupes choisis."""
    groups = feature_groups(temp_mask_bad)
    num = BASE_NUM + [f for g in use_groups for f in groups[g][0]]
    cat = BASE_CAT + [f for g in use_groups for f in groups[g][1]]
    return num, cat


def prepare_types(df):
    """Convertit les colonnes booléennes en 0/1 et ajoute not_reported."""
    df = df.sort_values(["participant_id", "diary_day"]).reset_index(drop=True)
    for col in ["is_onset", "is_bleeding", "added_line"]:
        df[col] = df[col].astype(bool).astype(int)
    df["not_reported"] = (df["bleeding_type"] == "not reported").astype(int)
    return df


def add_cycle_features(df, **params):
    """Longueur de cycle attendue (mesurée -> déclarée -> population).

    1. Un cycle (d'un début au suivant) est fiable s'il a peu de jours "not reported"
       et n'est pas le premier cycle tronqué.
    2. Au jour t, seuls les cycles déjà terminés sont utilisés.
    3. Cascade : >= min_reliable_cycles cycles fiables -> mesurée ;
       moins (>= 1) -> mesurée si proche de la déclarée, sinon déclarée,
       sinon population ;
       aucun -> déclarée, sinon population.
    expected_cycle vaut NaN quand il faut la population (remplie après le split).

    Renvoie (df, résumé) ; le résumé ne contient que des agrégats.
    """
    p = {**CYCLE_PARAMS, **params}
    df = df.copy()
    df["cycle_id"] = df.groupby("participant_id")["is_onset"].cumsum()

    cycles = (
        df[df["cycle_id"] >= 1]
        .groupby(["participant_id", "cycle_id"])
        .agg(start_day=("diary_day", "min"), not_reported_frac=("not_reported", "mean"))
        .reset_index()
    )
    first_day = df.groupby("participant_id")["diary_day"].min()
    next_start = cycles.groupby("participant_id")["start_day"].shift(-1)
    cycles["cycle_len"] = next_start - cycles["start_day"]
    cycles["truncated"] = cycles["start_day"].eq(
        cycles["participant_id"].map(first_day)
    )
    cycles["reliable"] = cycles["cycle_len"].notna() & (
        cycles["not_reported_frac"] <= p["max_not_reported_frac"]
    )
    if p["exclude_truncated_first"]:
        cycles["reliable"] &= ~cycles["truncated"]

    by_p = cycles["participant_id"]
    prev_len = cycles["cycle_len"].where(cycles["reliable"]).groupby(by_p).shift(1)
    cycles["n_reliable"] = prev_len.notna().groupby(by_p).cumsum()
    cycles["measured"] = prev_len.groupby(by_p).transform(
        lambda s: getattr(s.expanding(), p["agg"])()
    )

    df = df.merge(
        cycles[["participant_id", "cycle_id", "n_reliable", "measured"]],
        on=["participant_id", "cycle_id"],
        how="left",
    )
    df["n_reliable"] = df["n_reliable"].fillna(0)

    reported = df["reported_cycle_length_days"]
    enough = df["n_reliable"] >= p["min_reliable_cycles"]
    few_agree = (
        (df["n_reliable"] >= 1)
        & ~enough
        & ((df["measured"] - reported).abs() <= p["max_diff_reported"])
    )
    conditions = [enough, few_agree, reported.notna()]
    df["cycle_source"] = np.select(
        conditions,
        ["measured", "measured (vérifiée)", "reported"],
        default="population",
    )
    df["expected_cycle"] = np.select(
        conditions, [df["measured"], df["measured"], reported], default=np.nan
    )

    complete = cycles["cycle_len"].notna()
    too_many_nr = cycles["not_reported_frac"] > p["max_not_reported_frac"]
    sources = df["cycle_source"].value_counts(normalize=True).round(3)
    summary = {
        "cycles_termines": int(complete.sum()),
        "cycles_fiables": int(cycles["reliable"].sum()),
        "cycles_tronques": int((cycles["truncated"] & complete).sum()),
        "cycles_trop_not_reported": int((complete & too_many_nr).sum()),
        "source_longueur": sources.to_dict(),
    }
    return df, summary


def add_signal_features(df, temp_mask_bad=True, recent=RECENT_SYMPTOMS):
    """Température, symptômes récents, mucus et sommeil (infos passées)."""
    df = df.copy()
    by_p = df.groupby("participant_id")

    # Température : mesures fiables, écart à la moyenne passée, variation 3 jours
    bad = df["temperature_bad"].fillna(False).astype(bool)
    forgot = df["temperature_forget_to_measure"].fillna(False).astype(bool)
    df["temperature_bad_num"] = bad.astype(int)
    df["temp_valid"] = df["temperature"].where(~forgot & ~(bad & temp_mask_bad))
    gt = df.groupby("participant_id")["temp_valid"]
    past_mean = gt.transform(lambda s: s.shift(1).expanding().mean())
    df["temp_rel"] = df["temp_valid"] - past_mean
    df["temp_change_3d"] = df["temp_valid"] - gt.transform(
        lambda s: s.shift(1).rolling(3, min_periods=1).mean()
    )

    # Symptômes (échelles 0-4) : maximum sur les 3 derniers jours (jour t inclus)
    for col in recent:
        df[f"{col}_last3"] = by_p[col].transform(
            lambda s: s.rolling(3, min_periods=1).max()
        )

    # Catégories
    mucus = df["cervical_mucus_quality"]
    df["cervical_mucus_quality"] = mucus.replace("forgot", np.nan)
    sleep = df["sleeping_problem"].fillna(False)
    df["sleeping_problem"] = sleep.astype(bool).astype(int)
    return df


def add_target(df, horizon=3):
    """target = 1 s'il y a un début dans les `horizon` prochains jours.

    Les lignes dont le futur n'est pas observé (fin du journal) sont retirées.
    """
    g = df.groupby("participant_id")["is_onset"]
    future = pd.concat([g.shift(-k) for k in range(1, horizon + 1)], axis=1)
    df = df.copy()
    df["target"] = future.max(axis=1, skipna=False)
    df = df[df["target"].notna()].copy()
    df["target"] = df["target"].astype(int)
    return df.reset_index(drop=True)


def complete_participants(df):
    """Masque des participantes sans aucun jour ajouté (journal complet)."""
    return df.groupby("participant_id")["added_line"].transform("max") == 0


def population_mean(rows):
    """Moyenne de population : une valeur par participante (sa dernière estimation),
    calculée uniquement sur les lignes données (= le train)."""
    return rows.groupby("participant_id")["expected_cycle"].last().mean()


def add_expected(X_part, pop_mean):
    """Remplit expected_cycle manquant (population), puis calcule days_to_expected."""
    X_part = X_part.copy()
    X_part["expected_cycle"] = X_part["expected_cycle"].fillna(pop_mean)
    X_part["days_to_expected"] = X_part["expected_cycle"] - X_part["days_since_onset"]
    return X_part


def build_model_table(
    df,
    horizon=3,
    cycle_params=None,
    temp_mask_bad=True,
    only_complete=False,
):
    """Enchaîne toutes les étapes : types -> cycles -> signaux -> cible.

    Renvoie (table prête pour le modèle, résumé des cycles).
    """
    df = prepare_types(df)
    if only_complete:
        df = df[complete_participants(df)].copy()
    df, summary = add_cycle_features(df, **(cycle_params or {}))
    df = add_signal_features(df, temp_mask_bad=temp_mask_bad)
    df = add_target(df, horizon=horizon)
    return df, summary
