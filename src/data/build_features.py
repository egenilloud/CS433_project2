"""Builds the features and the target from the cleaned table.

General rule: on day t, a feature only uses information available on day t
(cycles already completed, past days).
Anything that depends on the train set (population mean) is computed AFTER
the split, with population_mean() and add_expected().
"""
import numpy as np
import pandas as pd

# Expected cycle length: default parameters (TODO = decision pending)
CYCLE_PARAMS = dict(
    max_not_reported_frac=0.2,  # TODO cycle is reliable if <= 20% of days are "not reported"
    exclude_truncated_first=True,  # 1st cycle unreliable if the diary starts mid-bleeding
    agg="mean",  # TODO "mean" or "median" of reliable cycles
    min_reliable_cycles=2,  # TODO reliable cycles needed to trust the measurement alone
    max_diff_reported=4,  # TODO otherwise: max gap (days) measured vs reported
)

RECENT_SYMPTOMS = ["cramps", "headache", "tender_breasts"]

BASE_NUM = [
    "days_since_onset",
    "expected_cycle",
    "days_to_expected",  # computed by add_expected() after the split
    "is_bleeding",
    "added_line",
    "reported_cycle_length_days",
    "age_years",
    "bmi",
]
BASE_CAT = []  # gender_recorded removed (single value)


def feature_groups(temp_mask_bad=True):
    """Optional feature groups: name -> (numerical, categorical)."""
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
    """Returns (NUM_FEATURES, CAT_FEATURES) for the selected groups."""
    groups = feature_groups(temp_mask_bad)
    num = BASE_NUM + [f for g in use_groups for f in groups[g][0]]
    cat = BASE_CAT + [f for g in use_groups for f in groups[g][1]]
    return num, cat


def prepare_types(df):
    """Converts boolean columns to 0/1 and adds not_reported."""
    df = df.sort_values(["participant_id", "diary_day"]).reset_index(drop=True)
    for col in ["is_onset", "is_bleeding", "added_line"]:
        df[col] = df[col].astype(bool).astype(int)
    df["not_reported"] = (df["bleeding_type"] == "not reported").astype(int)
    return df


def add_cycle_features(df, **params):
    """Expected cycle length (measured -> reported -> population).

    1. A cycle (from one onset to the next) is reliable if it has few
       "not reported" days and is not the truncated first cycle.
    2. On day t, only cycles already completed are used.
    3. Cascade: >= min_reliable_cycles reliable cycles -> measured;
       fewer (>= 1) -> measured if close to reported, else reported,
       else population;
       none -> reported, else population.
    expected_cycle is NaN when the population mean is needed (filled after the split).

    Returns (df, summary); the summary only contains aggregates.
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
        ["measured", "measured (verified)", "reported"],
        default="population",
    )
    df["expected_cycle"] = np.select(
        conditions, [df["measured"], df["measured"], reported], default=np.nan
    )

    complete = cycles["cycle_len"].notna()
    too_many_nr = cycles["not_reported_frac"] > p["max_not_reported_frac"]
    sources = df["cycle_source"].value_counts(normalize=True).round(3)
    summary = {
        "completed_cycles": int(complete.sum()),
        "reliable_cycles": int(cycles["reliable"].sum()),
        "truncated_cycles": int((cycles["truncated"] & complete).sum()),
        "cycles_too_many_not_reported": int((complete & too_many_nr).sum()),
        "length_source": sources.to_dict(),
    }
    return df, summary


def add_signal_features(df, temp_mask_bad=True, recent=RECENT_SYMPTOMS):
    """Temperature, recent symptoms, mucus and sleep (past information only)."""
    df = df.copy()
    by_p = df.groupby("participant_id")

    # Temperature: reliable measurements, deviation from past mean, 3-day change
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

    # Symptoms (0-4 scales): max over the last 3 days (day t included)
    for col in recent:
        df[f"{col}_last3"] = by_p[col].transform(
            lambda s: s.rolling(3, min_periods=1).max()
        )

    # Categories
    mucus = df["cervical_mucus_quality"]
    df["cervical_mucus_quality"] = mucus.replace("forgot", np.nan)
    sleep = df["sleeping_problem"].fillna(False)
    df["sleeping_problem"] = sleep.astype(bool).astype(int)
    return df


def add_target(df, horizon=3):
    """target = 1 if there is an onset in the next `horizon` days.

    Rows whose future is not observed (end of the diary) are removed.
    """
    g = df.groupby("participant_id")["is_onset"]
    future = pd.concat([g.shift(-k) for k in range(1, horizon + 1)], axis=1)
    df = df.copy()
    df["target"] = future.max(axis=1, skipna=False)
    df = df[df["target"].notna()].copy()
    df["target"] = df["target"].astype(int)
    return df.reset_index(drop=True)


def complete_participants(df):
    """Mask of participants with no added day (complete diary)."""
    return df.groupby("participant_id")["added_line"].transform("max") == 0


def population_mean(rows):
    """Population mean: one value per participant (her latest estimate),
    computed only on the given rows (= the train set)."""
    return rows.groupby("participant_id")["expected_cycle"].last().mean()


def add_expected(X_part, pop_mean):
    """Fills missing expected_cycle (population), then computes days_to_expected."""
    X_part = X_part.copy()
    X_part["expected_cycle"] = X_part["expected_cycle"].fillna(pop_mean)
    X_part["days_to_expected"] = X_part["expected_cycle"] - X_part["days_since_onset"]
    return X_part


def filter_rows(
    df, drop_bleeding=False, drop_added=False, drop_before_first_onset=False
):
    """Optional row filters (to be discussed, all disabled by default)."""
    mask = pd.Series(True, index=df.index)
    if drop_bleeding:
        mask &= df["is_bleeding"] == 0
    if drop_added:
        mask &= df["added_line"] == 0
    if drop_before_first_onset:
        mask &= df["days_since_onset"].notna()
    return df[mask].reset_index(drop=True)


def make_design_matrix(df_model, num_features, cat_features):
    """Returns (X, y, groups).

    X does not contain days_to_expected yet: it depends on the train
    population mean and is added by add_expected() after the split.
    """
    base_cols = [c for c in num_features if c != "days_to_expected"] + cat_features
    X = df_model[base_cols].copy()
    num_base = [c for c in base_cols if c in num_features]
    X[num_base] = X[num_base].astype(float)
    return X, df_model["target"], df_model["participant_id"]


def split_by_fold(df_model, test_fold=0):
    """Split by participant using the lab folds -> (train_idx, test_idx)."""
    is_test = (df_model["validation_fold"] == test_fold).to_numpy()
    train_idx, test_idx = np.where(~is_test)[0], np.where(is_test)[0]
    if len(test_idx) == 0 or len(train_idx) == 0:
        raise ValueError(f"Empty split for test_fold={test_fold!r}")
    groups = df_model["participant_id"]
    if not set(groups.iloc[train_idx]).isdisjoint(groups.iloc[test_idx]):
        raise ValueError("A participant is in both the train and the test set")
    return train_idx, test_idx


def build_model_table(
    df,
    horizon=3,
    cycle_params=None,
    temp_mask_bad=True,
    only_complete=False,
):
    """Runs all steps: types -> cycles -> signals -> target.

    Returns (model-ready table, cycle summary).
    """
    df = prepare_types(df)
    if only_complete:
        df = df[complete_participants(df)].copy()
    df, summary = add_cycle_features(df, **(cycle_params or {}))
    df = add_signal_features(df, temp_mask_bad=temp_mask_bad)
    df = add_target(df, horizon=horizon)
    return df, summary
