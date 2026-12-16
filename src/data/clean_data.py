"""Cleaning of the raw data.

Same as 02_cleaning.ipynb, written as functions, plus the merge with metadata.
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
    """Drops index columns saved by mistake ("Unnamed: 0")."""
    return df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed")]


def complete_missing_days(diary):
    """Adds a row for each missing day (from day 0 to the last day).

    Added rows have bleeding_type = "not reported", added_line = True,
    and NaN for all other columns.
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
    """Empty (or whitespace) bleeding_type cells -> "not reported"."""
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
    """Adds is_bleeding, is_onset and days_since_onset.

    An onset is a new bleeding episode:
    - the first day of the diary if bleeding (real onset possibly earlier);
    - otherwise, if there are at least `min_bleeding_in_window` bleeding days in
      [day - window_before, day + window_after] and at least `min_cycle_length`
      days since the previous onset.
    "not reported" counts as "no bleeding".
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


def _to_hour(s):
    """String ('23:30' or '2024-01-01 23:30:00') -> decimal hour (NaN if invalid)."""
    t = pd.to_datetime(s, errors="coerce", format="mixed")
    return t.dt.hour + t.dt.minute / 60


def _to_bool(s):
    """'True'/'False' (text or bool) -> nullable boolean; anything else -> NA."""
    return (
        s.astype(str).str.lower().map({"true": True, "false": False}).astype("boolean")
    )


def clean_sleep(df):
    """Adds sleeping_hours = (end - start) % 24 and drops sleeping_start/end.

    The modulo 24 handles crossing midnight (23h -> 7h = 8h);
    NaN if start or end is missing.
    """
    df = df.copy()
    start = _to_hour(df["sleeping_start"])
    end = _to_hour(df["sleeping_end"])
    df["sleeping_hours"] = (end - start) % 24
    return df.drop(columns=["sleeping_start", "sleeping_end"])


def clean_temperature(df, low=35, high=39):
    """Cleans the temperature.

    - text -> number (decimal comma accepted);
    - temperature_forget_to_measure and temperature_bad -> booleans;
    - "forgot" reported but a temperature is present -> forget set to False;
    - temperature "bad" AND outside [low, high] -> NaN;
    - drops temperature_measured_at.

    Returns (df, stats); stats only contains aggregates.
    """
    df = df.copy()
    df["temperature"] = pd.to_numeric(
        df["temperature"].astype(str).str.replace(",", "."), errors="coerce"
    )

    forget_col = "temperature_forget_to_measure"
    df[forget_col] = _to_bool(df[forget_col])
    forget = df[forget_col].fillna(False).astype(bool)
    has_temp = df["temperature"].notna()
    df.loc[forget & has_temp, forget_col] = False

    df["temperature_bad"] = _to_bool(df["temperature_bad"])
    bad = df["temperature_bad"].fillna(False).astype(bool)
    outlier = has_temp & ~df["temperature"].between(low, high)
    df.loc[bad & outlier, "temperature"] = np.nan

    df = df.drop(columns=["temperature_measured_at"], errors="ignore")
    return df, {"n_temp_outliers_masked": int((bad & outlier).sum())}


def merge_metadata(diary, metadata, meta_cols=META_COLS):
    """Adds the metadata columns (one row per participant) to the diary."""
    metadata = _drop_unnamed(metadata)
    cols = [c for c in meta_cols if c in metadata.columns]
    return diary.merge(
        metadata[["participant_id"] + cols],
        on="participant_id",
        how="left",
        validate="many_to_one",  # error if a participant appears twice in metadata
    )


def clean(diary, metadata, onset_params=None, temp_bounds=(35, 39)):
    """Full pipeline: missing days -> bleeding_type -> onsets
    -> sleep -> temperature -> merge metadata.

    Returns (cleaned_diary, merged, stats).
    """
    diary, stats = complete_missing_days(diary)
    diary = normalize_bleeding_type(diary)
    diary = add_bleeding_and_onsets(diary, **(onset_params or {}))
    diary = clean_sleep(diary)
    diary, temp_stats = clean_temperature(diary, *temp_bounds)
    stats.update(temp_stats)
    merged = merge_metadata(diary, metadata)
    stats["n_participants"] = int(diary["participant_id"].nunique())
    stats["n_onsets"] = int(diary["is_onset"].sum())
    return diary, merged, stats
