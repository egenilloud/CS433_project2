"""Run every model on every configuration and save a results table.

Usage (from the project root, environment activated):
    python scripts/prepare_data.py          # only if the cleaned data changed
    python scripts/run_experiments.py       # cross-validation only
    python scripts/run_experiments.py --test   # + final test fold (run ONCE)

Outputs (aggregated metrics only, no participant records):
    outputs/metrics/results_folds.csv     one row per config x model x fold
    outputs/metrics/results_summary.csv   mean and std over the folds

To add a model: add an entry to MODELS (a function returning a fitted-able
scikit-learn estimator with predict_proba, plus its feature groups).
Random forest and neural network settings are read from
src/configs/comparison.yaml (the same values as train.py).
"""
import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.build_features import (  # noqa: E402
    CYCLE_PARAMS,
    add_expected,
    build_model_table,
    population_mean,
    select_features,
)
from src.data.load_data import load_merged  # noqa: E402
from src.evaluation.metrics import (  # noqa: E402
    calendar_threshold,
    evaluate,
    evaluate_cv,
    final_threshold,
)
from src.model.boosting import make_boosting  # noqa: E402
from src.model.logistic import make_logistic_model  # noqa: E402
from src.model.neural_network import NeuralNetwork  # noqa: E402
from src.model.random_forest import make_rf  # noqa: E402

TEST_FOLD = 0
SEED = int(OmegaConf.load(ROOT / "src/configs/logistic.yaml").seed)
COMPARISON = OmegaConf.load(ROOT / "src/configs/comparison.yaml")
RF_PARAMS = OmegaConf.to_container(COMPARISON.rf_params)
NN_PARAMS = OmegaConf.to_container(COMPARISON.nn_params)


class MLPModel:
    """Scikit-learn style wrapper around the MLP, identical to fit_nn in train.py.

    Same preprocessing as the logistic regression (median imputation, scaling,
    one-hot), weighted BCE loss and Adam, trained for a fixed number of epochs.
    As in train.py, the seeds are set before each fit and the mini-batches are
    shuffled with the global torch generator, so the results are the same.
    """

    def __init__(
        self,
        num_features,
        cat_features,
        hidden_dims,
        dropout,
        epochs,
        lr,
        batch_size,
        seed=SEED,
    ):
        self.preprocess = make_logistic_model(num_features, cat_features).named_steps[
            "preprocess"
        ]
        self.params = dict(hidden_dims=tuple(hidden_dims), dropout=dropout)
        self.epochs, self.lr, self.batch_size, self.seed = epochs, lr, batch_size, seed

    @staticmethod
    def _tensor(x):
        if hasattr(x, "toarray"):
            x = x.toarray()
        return torch.tensor(np.asarray(x, dtype=float), dtype=torch.float32)

    def fit(self, X, y):
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        features = self._tensor(self.preprocess.fit_transform(X))
        labels = self._tensor(np.asarray(y))
        self.net = NeuralNetwork(input_dim=features.shape[1], **self.params)
        loader = DataLoader(
            TensorDataset(features, labels), batch_size=self.batch_size, shuffle=True
        )
        optimizer = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        loss_fn = torch.nn.BCEWithLogitsLoss(
            pos_weight=(1 - labels).sum() / labels.sum()
        )
        self.net.train()
        for _ in range(self.epochs):
            for xb, yb in loader:
                optimizer.zero_grad()
                loss_fn(self.net(xb), yb).backward()
                optimizer.step()
        self.net.eval()
        return self

    def predict_proba(self, X):
        with torch.no_grad():
            p = self.net.predict_proba(
                self._tensor(self.preprocess.transform(X))
            ).numpy()
        return np.column_stack([1 - p, p])


# ---- Grid of configurations (requested by the lab) ----
GRID = dict(
    horizon=[3, 4, 5, 6, 7],
    exclude_truncated_first=[True, False],
    only_complete=[True, False],
)

# ---- Models: estimator factory (None = calendar rule) + feature groups ----
MODELS = {
    "calendar": dict(make=None, groups=[]),
    "logistic": dict(make=make_logistic_model, groups=["mucus", "symptoms"]),
    "boosting": dict(make=make_boosting, groups=["mucus", "symptoms"]),
    "random_forest": dict(
        make=lambda num, cat: make_rf(num, cat, **RF_PARAMS),
        groups=["mucus", "symptoms"],
    ),
    "neural_network": dict(
        make=lambda num, cat: MLPModel(num, cat, **NN_PARAMS),
        groups=["mucus", "symptoms"],
    ),
}


def calendar_score(X_part):
    """Higher when the expected onset date is closer (score = -days_to_expected)."""
    dte = X_part["days_to_expected"]
    return -dte.fillna(dte.max())


def feature_matrix(df, groups):
    """Feature columns for the given groups (days_to_expected added after split)."""
    num, cat = select_features(groups)
    base_cols = [c for c in num if c != "days_to_expected"] + cat
    X = df[base_cols].copy()
    num_base = [c for c in base_cols if c in num]
    X[num_base] = X[num_base].astype(float)
    return X, num, cat


def score_model(spec, num, cat, X_fit, y_fit, X_eval):
    """Fit on (X_fit, y_fit) and return scores on X_eval."""
    if spec["make"] is None:
        return calendar_score(X_eval).to_numpy()
    model = spec["make"](num, cat).fit(X_fit, y_fit)
    return model.predict_proba(X_eval)[:, 1]


def run_model(name, spec, train, test, horizon, run_test):
    """Cross-validation on the lab folds (+ optional final test). Returns rows."""
    X, num, cat = feature_matrix(train, spec["groups"])
    y = train["target"].to_numpy()
    folds = train["validation_fold"].to_numpy()

    fold_results = []
    for f in np.unique(folds):
        tr, va = np.where(folds != f)[0], np.where(folds == f)[0]
        pop = population_mean(train.iloc[tr])
        X_tr = add_expected(X.iloc[tr], pop)
        X_va = add_expected(X.iloc[va], pop)
        fold_results.append((y[va], score_model(spec, num, cat, X_tr, y[tr], X_va)))

    fixed = calendar_threshold(horizon) if spec["make"] is None else None
    table = evaluate_cv(fold_results, fixed_threshold=fixed)
    table["fold"] = [f"cv_{f}" for f in np.unique(folds)]
    rows = table.to_dict("records")

    if run_test:
        thr = fixed if fixed is not None else final_threshold(fold_results)
        pop = population_mean(train)
        X_test, _, _ = feature_matrix(test, spec["groups"])
        X_all = add_expected(X, pop)
        X_test = add_expected(X_test, pop)
        scores = score_model(spec, num, cat, X_all, y, X_test)
        rows.append({"fold": "test", **evaluate(test["target"], scores, thr)})

    for r in rows:
        r["model"] = name
        r["groups"] = "+".join(spec["groups"]) or "-"
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--test", action="store_true", help="also evaluate the test fold"
    )
    parser.add_argument("--out-dir", default=ROOT / "outputs" / "metrics")
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw = load_merged()
    all_rows = []
    keys = list(GRID)
    for values in itertools.product(*GRID.values()):
        config = dict(zip(keys, values))
        cycle_params = {
            **CYCLE_PARAMS,
            "exclude_truncated_first": config["exclude_truncated_first"],
        }
        df, _ = build_model_table(
            raw,
            horizon=config["horizon"],
            cycle_params=cycle_params,
            temp_mask_bad=True,
            only_complete=config["only_complete"],
        )
        is_test = df["validation_fold"] == TEST_FOLD
        train = df[~is_test].reset_index(drop=True)
        test = df[is_test].reset_index(drop=True)

        print("Config:", config)
        for name, spec in MODELS.items():
            rows = run_model(name, spec, train, test, config["horizon"], args.test)
            for r in rows:
                r.update(config)
            all_rows += rows
            pr = [r["pr_auc"] for r in rows if str(r["fold"]).startswith("cv_")]
            print(
                f"  {name:14s} PR AUC CV = {np.mean(pr):.4f} ± {np.std(pr, ddof=1):.4f}"
            )

    results = pd.DataFrame(all_rows)
    first = keys + ["model", "groups", "fold"]
    results = results[first + [c for c in results.columns if c not in first]]
    results.to_csv(out_dir / "results_folds.csv", index=False)

    cv = results[results["fold"].str.startswith("cv_")]
    metrics = [
        "pr_auc",
        "f1",
        "accuracy",
        "accuracy_always_0",
        "roc_auc",
        "precision",
        "recall",
    ]
    summary = cv.groupby(keys + ["model", "groups"])[metrics].agg(["mean", "std"])
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    summary.round(4).to_csv(out_dir / "results_summary.csv")
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
