"""Training / evaluation of tabular (sklearn) models.

Taken from 04_logistic_regression.ipynb (sections 7 to 9).
The population mean (for missing expected_cycle) is always computed on the
training part only, to avoid leakage.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    precision_recall_curve,
    roc_auc_score,
)

from src.data.build_features import add_expected, population_mean
from src.model.calendar import calendar_predict, calendar_score
from src.model.logistic import make_logistic_model


def cross_validate(
    df_train, X_train, y_train, num_features, cat_features, **model_params
):
    """Cross-validation on the remaining lab folds (PR AUC).

    Compares the logistic regression to the calendar method on each fold.
    """
    folds = df_train["validation_fold"].to_numpy()
    scores_lr, scores_cal = [], []
    for f in np.unique(folds):
        tr, va = np.where(folds != f)[0], np.where(folds == f)[0]
        pop = population_mean(df_train.iloc[tr])
        X_tr = add_expected(X_train.iloc[tr], pop)
        X_va = add_expected(X_train.iloc[va], pop)
        y_tr, y_va = y_train.iloc[tr], y_train.iloc[va]

        model = make_logistic_model(num_features, cat_features, **model_params)
        model.fit(X_tr, y_tr)
        scores_lr.append(average_precision_score(y_va, model.predict_proba(X_va)[:, 1]))
        scores_cal.append(average_precision_score(y_va, calendar_score(X_va)))

    return {
        "cv_pr_auc_logistic_mean": float(np.mean(scores_lr)),
        "cv_pr_auc_logistic_std": float(np.std(scores_lr)),
        "cv_pr_auc_calendar_mean": float(np.mean(scores_cal)),
        "cv_pr_auc_calendar_std": float(np.std(scores_cal)),
        "cv_pr_auc_logistic_per_fold": [round(float(s), 4) for s in scores_lr],
        "cv_pr_auc_calendar_per_fold": [round(float(s), 4) for s in scores_cal],
    }


def fit_final(
    df_model, X, y, train_idx, test_idx, num_features, cat_features, **model_params
):
    """Trains on the full train set; returns (model, X_train, X_test, pop_mean)."""
    pop_mean = population_mean(df_model.iloc[train_idx])
    X_train = add_expected(X.iloc[train_idx], pop_mean)
    X_test = add_expected(X.iloc[test_idx], pop_mean)
    model = make_logistic_model(num_features, cat_features, **model_params)
    model.fit(X_train, y.iloc[train_idx])
    return model, X_train, X_test, pop_mean


def evaluate_on_test(model, X_test, y_test, horizon, threshold=0.5):
    """Final evaluation: logistic regression vs calendar.

    Returns (metrics, reports): metrics = numbers, reports = sklearn
    classification_report texts.
    """
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)
    cal_score = calendar_score(X_test)
    cal_pred = calendar_predict(X_test, horizon)

    # model recall at a precision at least equal to the calendar's
    cal_precision = float((y_test[cal_pred == 1] == 1).mean())
    prec, rec, _ = precision_recall_curve(y_test, proba)
    ok = prec[:-1] >= cal_precision
    recall_at_cal = float(rec[:-1][ok].max()) if ok.any() else None

    metrics = {
        "test_positive_rate": float(y_test.mean()),
        "test_roc_auc_logistic": float(roc_auc_score(y_test, proba)),
        "test_pr_auc_logistic": float(average_precision_score(y_test, proba)),
        "test_roc_auc_calendar": float(roc_auc_score(y_test, cal_score)),
        "test_pr_auc_calendar": float(average_precision_score(y_test, cal_score)),
        "calendar_precision": cal_precision,
        "logistic_recall_at_calendar_precision": recall_at_cal,
    }
    reports = {
        "logistic": classification_report(y_test, pred, digits=3, zero_division=0),
        "calendar": classification_report(y_test, cal_pred, digits=3, zero_division=0),
    }
    return metrics, reports


def get_coefficients(model):
    """Logistic regression coefficients, sorted, indexed by feature name."""
    names = model.named_steps["preprocess"].get_feature_names_out()
    coefs = pd.Series(model.named_steps["clf"].coef_[0], index=names)
    return coefs.sort_values()
