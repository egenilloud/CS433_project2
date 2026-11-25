"""Nettoyage des données brutes.

Même que 02_cleaning.ipynb avec des fonctions et ajoute le merge avec metadata.

"""
import numpy as np
import pandas as pd

BLEEDING_CATEGORIES = ["spotting", "light", "intermediate", "heavy"]
NOT_REPORTED = "not reported"

META_COLS = [
    "reported_cycle_length_days",
    "age_years",
    "bmi",
    "gender_recorded",
    "cohort",
    "split",
    "validation_fold",
]


def _drop_unnamed(df):
    """Retire les colonnes d'index sauvegardées par erreur (« Unnamed: 0 »)."""
    return df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed")]


def complete_missing_days(diary):
    """Ajoute une ligne pour chaque jour manquant (du jour 0 au dernier jour).

    Les lignes ajoutées ont bleeding_type = "not reported", added_line = True,
    et NaN pour toutes les autres colonnes.
    """
    df = _drop_unnamed(diary).copy()

    if df.duplicated(["participant_id", "diary_day"]).any():
        raise ValueError("Duplicate participant-day rows found")

    max_day = df.groupby("participant_id")["diary_day"].max()
    full_index = pd.MultiIndex.from_tuples(
        [(pid, day) for pid, last in max_day.items() for day in range(int(last) + 1)],
        names=["participant_id", "diary_day"],
    )
    full = pd.DataFrame(index=full_index).reset_index()

    df["added_line"] = False
    out = full.merge(df, on=["participant_id", "diary_day"], how="left")
    added = out["added_line"].isna()
    out.loc[added, "added_line"] = True
    out.loc[added, "bleeding_type"] = NOT_REPORTED
    out["added_line"] = out["added_line"].astype(bool)

    stats = {
        "n_added_days": int(added.sum()),
        "pct_added_days": round(float(100 * added.mean()), 2),
        "n_participants_with_gaps": int(out.loc[added, "participant_id"].nunique()),
    }
    return out, stats


def normalize_bleeding_type(df):
    """Cases vides (ou espaces) de bleeding_type -> "not reported"."""
    df = df.copy()
    df["bleeding_type"] = (
        df["bleeding_type"].replace(r"^\s*$", np.nan, regex=True).fillna(NOT_REPORTED)
    )
    return df


def add_bleeding_and_onsets(
    df,
    min_cycle_length=14,
    window_before=0,
    window_after=4,
    min_bleeding_in_window=2,
):
    """Ajoute is_bleeding, is_onset et days_since_onset.

    Un début (onset) est un nouvel épisode de saignement :
    - le premier jour du journal s'il saigne (vrai début possiblement plus tôt) ;
    - sinon, s'il y a au moins `min_bleeding_in_window` jours de saignement dans
      [jour - window_before, jour + window_after] et au moins `min_cycle_length`
      jours depuis le début précédent.
    "not reported" compte comme "pas de saignement".
    """
    df = df.sort_values(["participant_id", "diary_day"]).reset_index(drop=True)
    df["is_bleeding"] = df["bleeding_type"].isin(BLEEDING_CATEGORIES)

    is_onset = np.zeros(len(df), dtype=bool)
    days_since = np.full(len(df), np.nan)

    for _, idx in df.groupby("participant_id").indices.items():
        days = df["diary_day"].to_numpy()[idx]
        bleeding = df["is_bleeding"].to_numpy()[idx]
        bleeding_days = set(days[bleeding])

        last_onset = None
        previous = False
        for i, (day, b) in enumerate(zip(days, bleeding)):
            if b and not previous:
                if i == 0:
                    is_onset[idx[i]] = True
                    last_onset = day
                else:
                    window = range(-window_before, window_after + 1)
                    n_bleed = sum((day + k) in bleeding_days for k in window)
                    if n_bleed >= min_bleeding_in_window and (
                        last_onset is None or day - last_onset >= min_cycle_length
                    ):
                        is_onset[idx[i]] = True
                        last_onset = day
            if last_onset is not None:
                days_since[idx[i]] = day - last_onset
            previous = b

    df["is_onset"] = is_onset
    df["days_since_onset"] = days_since
    return df


def merge_metadata(diary, metadata, meta_cols=META_COLS):
    """Ajoute les colonnes de metadata (une ligne par participante) au diary."""
    metadata = _drop_unnamed(metadata)
    cols = [c for c in meta_cols if c in metadata.columns]
    return diary.merge(
        metadata[["participant_id"] + cols],
        on="participant_id",
        how="left",
        validate="many_to_one",  # erreur si une participante apparaît 2x dans metadata
    )


def clean(diary, metadata, onset_params=None):
    """Pipeline complet : jours manquants -> bleeding_type -> débuts -> merge metadata.

    Renvoie (cleaned_diary, merged, stats).
    """
    diary, stats = complete_missing_days(diary)
    diary = normalize_bleeding_type(diary)
    diary = add_bleeding_and_onsets(diary, **(onset_params or {}))
    merged = merge_metadata(diary, metadata)
    stats["n_participants"] = int(diary["participant_id"].nunique())
    stats["n_onsets"] = int(diary["is_onset"].sum())
    return diary, merged, stats
