"""Random Forest: predict the start of a period within the next HORIZON days.

This file contains everything related to the MODEL:
    1. split_train_test        -> prepares X / y and the folds (by participant)
    2. make_rf                 -> builds the pipeline (preprocessing + RF)
    3. cv_predict              -> "out-of-fold" predictions in cross-validation
    4. search_hyperparameters  -> random hyperparameter search
    5. importances             -> feature importance (impurity / permutation)
    6. calendar baseline       -> reference score without any learning

The METRICS (PR AUC, reports, tables) are in src/metrics/metrics.py,
the PLOTS in src/visualisation/plots.py.
"""

from dataclasses import dataclass
from functools import partial
from typing import NamedTuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.model_selection import ParameterSampler
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data.build_features import add_expected, population_mean, select_features
from src.metrics.metrics import pr_auc_per_fold

RANDOM_STATE = 0
INT_PARAMS = {"n_estimators", "max_depth", "min_samples_leaf", "min_samples_split", "max_leaf_nodes"}


# --------------------------------------------------------------------------
# 1. Data: split by participant
# --------------------------------------------------------------------------
@dataclass
class CVData:
    """Everything needed to run cross-validation on the train set."""
    df: pd.DataFrame           # train rows of df_model (participant_id, validation_fold, ...)
    X_base: pd.DataFrame       # train features, WITHOUT days_to_expected (added per fold)
    y: pd.Series
    num_features: list
    cat_features: list

    @property
    def folds(self):
        return self.df["validation_fold"].to_numpy()


@dataclass
class Split:
    """Result of split_train_test."""
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    cv: CVData
    num_features: list
    cat_features: list
    pop_mean: float            # mean cycle length of the train set


def split_train_test(df_model, use_groups, temp_mask_bad=True, test_fold=0):
    """Per-participant split using the lab folds: `test_fold` = test, the rest = train.

    days_to_expected depends on the population mean: it is computed on the
    train set only (then recomputed within each CV fold, see iter_folds).
    """
    num_features, cat_features = select_features(use_groups, temp_mask_bad=temp_mask_bad)

    base_cols = [c for c in num_features if c != "days_to_expected"] + cat_features
    X = df_model[base_cols].copy()
    num_base = [c for c in base_cols if c in num_features]
    X[num_base] = X[num_base].astype(float)
    y = df_model["target"]

    is_test = (df_model["validation_fold"] == test_fold).to_numpy()
    train_idx, test_idx = np.where(~is_test)[0], np.where(is_test)[0]

    ids = df_model["participant_id"]
    assert set(ids.iloc[train_idx]).isdisjoint(ids.iloc[test_idx]), "Participant on both sides!"

    df_train = df_model.iloc[train_idx]
    pop_mean = population_mean(df_train)

    cv = CVData(df=df_train, X_base=X.iloc[train_idx], y=y.iloc[train_idx],
                num_features=num_features, cat_features=cat_features)
    return Split(
        X_train=add_expected(X.iloc[train_idx], pop_mean),
        X_test=add_expected(X.iloc[test_idx], pop_mean),
        y_train=y.iloc[train_idx], y_test=y.iloc[test_idx],
        cv=cv, num_features=num_features, cat_features=cat_features, pop_mean=pop_mean,
    )


# --------------------------------------------------------------------------
# 2. The model
# --------------------------------------------------------------------------
def make_rf(num_features, cat_features, select_k=None, pca_components=None,
            random_state=RANDOM_STATE, **rf_params):
    """Pipeline: preprocessing -> [mutual-information selection] -> [PCA] -> RandomForest.

    Everything is inside the Pipeline: at each .fit(), imputation / selection / PCA are
    fitted on the training data only (no leakage into validation).
    `rf_params`: RF hyperparameters (n_estimators, max_depth, min_samples_leaf, ...).
    """
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if pca_components is not None:                       # scaling is only needed for PCA
        num_steps.append(("scale", StandardScaler()))

    preprocess = ColumnTransformer([
        ("num", Pipeline(num_steps), num_features),
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), cat_features),
    ])

    steps = [("preprocess", preprocess)]
    if select_k is not None:
        steps.append(("select", SelectKBest(
            partial(mutual_info_classif, random_state=random_state), k=select_k)))
    if pca_components is not None:
        steps.append(("pca", PCA(n_components=pca_components, random_state=random_state)))

    steps.append(("clf", RandomForestClassifier(
        random_state=random_state, n_jobs=-1, **rf_params)))
    return Pipeline(steps)


def count_model_columns(split, **rf_params):
    """Number of columns after preprocessing (useful to bound `select_k`)."""
    pre = make_rf(split.num_features, split.cat_features, **rf_params).named_steps["preprocess"]
    return pre.fit(split.X_train, split.y_train).get_feature_names_out().size


# --------------------------------------------------------------------------
# 3. Cross-validation
# --------------------------------------------------------------------------
class Fold(NamedTuple):
    fold: int
    X_tr: pd.DataFrame
    X_va: pd.DataFrame
    y_tr: pd.Series
    y_va: pd.Series
    participant_id: pd.Series


def iter_folds(cv):
    """One round per fold: train = the other folds, validation = this fold.

    The population mean is recomputed on the fold's train part (no leakage).
    """
    folds = cv.folds
    for f in np.unique(folds):
        tr, va = np.where(folds != f)[0], np.where(folds == f)[0]
        pop = population_mean(cv.df.iloc[tr])
        yield Fold(
            fold=f,
            X_tr=add_expected(cv.X_base.iloc[tr], pop),
            X_va=add_expected(cv.X_base.iloc[va], pop),
            y_tr=cv.y.iloc[tr], y_va=cv.y.iloc[va],
            participant_id=cv.df["participant_id"].iloc[va],
        )


def cv_predict(cv, extra_cols=("is_bleeding", "days_since_onset"), **model_kwargs):
    """Out-of-fold predictions: each row is predicted by a model that has never seen it.

    Returns a DataFrame (fold, participant_id, y, p_rf, p_cal, + extra_cols):
    - p_rf  = RF probability
    - p_cal = score of the calendar baseline (unused in the RF notebook, kept for the final comparison)
    Per-fold scores are obtained with metrics.pr_auc_per_fold(oof, "p_rf" or "p_cal").
    """
    parts = []
    for fd in iter_folds(cv):
        model = make_rf(cv.num_features, cv.cat_features, **model_kwargs).fit(fd.X_tr, fd.y_tr)
        part = pd.DataFrame({
            "fold": fd.fold,
            "participant_id": fd.participant_id.to_numpy(),
            "y": fd.y_va.to_numpy(),
            "p_rf": model.predict_proba(fd.X_va)[:, 1],
            "p_cal": calendar_score(fd.X_va).to_numpy(),
        })
        for c in extra_cols:
            if c in fd.X_va:
                part[c] = fd.X_va[c].to_numpy()
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


# --------------------------------------------------------------------------
# 4. Hyperparameter search
# --------------------------------------------------------------------------
def search_hyperparameters(cv, space, n_iter=20, random_state=RANDOM_STATE):
    """Random search evaluated with CV. Returns a sorted DataFrame (best first)
    with the hyperparameter columns + mean, std, scores (PR AUC per fold)."""
    rows = []
    for params in ParameterSampler(space, n_iter=n_iter, random_state=random_state):
        scores = pr_auc_per_fold(cv_predict(cv, **params))
        rows.append({**params, "mean": scores.mean(), "std": scores.std(), "scores": scores})
    return pd.DataFrame(rows).sort_values("mean", ascending=False).reset_index(drop=True)


def best_params_from(res, space):
    """Hyperparameters of the 1st row of `res`, as clean Python types
    (max_depth=None becomes NaN in the DataFrame, integers become floats)."""
    row, params = res.iloc[0], {}
    for k in space:
        v = row[k]
        if pd.isna(v):
            v = None
        elif k in INT_PARAMS:
            v = int(v)
        elif isinstance(v, np.floating):
            v = float(v)
        params[k] = v
    return params


# --------------------------------------------------------------------------
# 5. Feature importance
# --------------------------------------------------------------------------
def impurity_importance(model, cat_features):
    """RF feature_importances_ (model WITHOUT PCA or selection). The one-hot columns
    of the same categorical variable are summed."""
    names = model.named_steps["preprocess"].get_feature_names_out()
    imp = pd.Series(model.named_steps["clf"].feature_importances_, index=names)

    def base_name(n):
        n = n.split("__", 1)[1]
        for c in cat_features:
            if n.startswith(c + "_"):
                return c
        return n

    return imp.groupby(base_name).sum().sort_values()


def cv_permutation_importance(cv, n_repeats=10, random_state=RANDOM_STATE, **model_kwargs):
    """Permutation importance on the validation folds (the test set is untouched).
    Returns a DataFrame (variable x fold): drop in PR AUC when the variable is shuffled."""
    cols = []
    for fd in iter_folds(cv):
        model = make_rf(cv.num_features, cv.cat_features, **model_kwargs).fit(fd.X_tr, fd.y_tr)
        r = permutation_importance(model, fd.X_va, fd.y_va, scoring="average_precision",
                                   n_repeats=n_repeats, random_state=random_state)
        cols.append(pd.Series(r.importances_mean, index=fd.X_va.columns, name=f"fold {fd.fold}"))
    return pd.concat(cols, axis=1)


# --------------------------------------------------------------------------
# 6. Calendar baseline (no learning)
# --------------------------------------------------------------------------
def calendar_score(X):
    """The closer the expected period date, the higher the score."""
    dte = X["days_to_expected"]
    return -dte.fillna(dte.max())


def calendar_prediction(X, horizon):
    """1 if the period is expected within `horizon` days or less."""
    return (X["days_to_expected"] <= horizon).astype(int)
