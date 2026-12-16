"""Compare four models using the project's participant folds.

python train.py evaluation.run_test=false
python train.py evaluation.run_test=true
python train.py +models=[rf] evaluation.run_test=false
"""
import json
from pathlib import Path

import hydra
import joblib
import numpy as np
import pandas as pd
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf
from sklearn.metrics import (
    average_precision_score, precision_recall_curve, precision_recall_fscore_support,
    roc_auc_score,
)
from torch.utils.data import DataLoader, TensorDataset

from src.data.build_features import (
    add_expected, build_model_table, filter_rows, make_design_matrix,
    population_mean, select_features, split_by_fold,
)
from src.data.clean_data import clean
from src.data.load_data import load_data, load_merged, save_processed
from src.model.boosting import make_boosting
from src.model.logistic import make_logistic_model
from src.model.neural_network import NeuralNetwork
from src.model.random_forest import make_rf
from src.trainer.tabular import get_coefficients

ROOT = Path(__file__).resolve().parent
MODELS = ("logistic", "boosting", "nn", "rf")


def prepare(cfg):
    data = cfg["data"]
    processed = ROOT / data["processed_dir"]
    if data["from_processed"]:
        merged = load_merged(processed)
    else:
        diary, metadata, calendar = load_data(ROOT / data["raw_dir"], "raw")
        cleaned, merged, _ = clean(
            diary, metadata, onset_params=cfg["cleaning"]["onset"],
            temp_bounds=tuple(cfg["cleaning"]["temp_bounds"]),
        )
        if data["save_processed"]:
            save_processed(processed, cleaned, metadata, calendar, merged)

    feat = cfg["features"]
    frame, _ = build_model_table(
        merged, horizon=feat["horizon"], cycle_params=feat["cycle_params"],
        temp_mask_bad=feat["temp_mask_bad"], only_complete=feat["only_complete"],
    )
    frame = filter_rows(frame, **feat["row_filters"]).reset_index(drop=True)
    nums, cats = select_features(feat["use_groups"], temp_mask_bad=feat["temp_mask_bad"])
    X, y, groups = make_design_matrix(frame, nums, cats)
    if frame[["participant_id", "validation_fold"]].isna().any().any():
        raise ValueError("Missing participant or fold.")
    if frame.groupby("participant_id").validation_fold.nunique().max() != 1:
        raise ValueError("A participant appears in multiple folds.")
    if not y.isin([0, 1]).all():
        raise ValueError("Expected a complete binary target.")
    dev, test = split_by_fold(frame, cfg["split"]["test_fold"])
    if not len(test) or not len(dev) or set(groups.iloc[dev]) & set(groups.iloc[test]):
        raise ValueError("Invalid participant split.")
    return frame, X, y.astype(int), nums, cats, np.asarray(dev), np.asarray(test)


def tensor(matrix):
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()
    return torch.tensor(np.asarray(matrix), dtype=torch.float32)


def fit_nn(X, y, preprocess, params):
    features = tensor(preprocess.fit_transform(X, y))
    labels = tensor(y.to_numpy())
    architecture = dict(input_dim=features.shape[1], hidden_dims=params["hidden_dims"],
                        dropout=params["dropout"])
    net = NeuralNetwork(**architecture)
    loader = DataLoader(TensorDataset(features, labels),
                        batch_size=params["batch_size"], shuffle=True)
    optimizer = torch.optim.Adam(net.parameters(), lr=params["lr"])
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=(1 - labels).sum() / labels.sum())
    net.train()
    for _ in range(params["epochs"]):
        for inputs, targets in loader:
            optimizer.zero_grad()
            loss = loss_fn(net(inputs), targets)
            loss.backward()
            optimizer.step()
    net.eval()
    return preprocess, net, architecture


def fit(name, X, y, nums, cats, cfg):
    if y.nunique() != 2:
        raise ValueError("A training split has only one class.")
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    if name == "rf":
        model = make_rf(nums, cats, **cfg["rf_params"])
    elif name == "boosting":
        model = make_boosting(nums, cats, **cfg.get("boosting_params", {}))
    else:
        model_params = cfg["model"]
        max_iter = model_params.get("max_iter")
        model = make_logistic_model(
            nums,
            cats,
            C=model_params.get("C", 1.0),
            class_weight=model_params.get("class_weight", "balanced"),
        )
        if name == "logistic" and max_iter is not None:
            model.set_params(clf__max_iter=max_iter)
        if name == "nn":
            return fit_nn(X, y, model.named_steps["preprocess"], cfg["nn_params"])
    return model.fit(X, y)


def predict(name, model, X):
    if name == "nn":
        preprocess, net, _ = model
        with torch.no_grad():
            return net.predict_proba(tensor(preprocess.transform(X))).numpy().reshape(-1)
    return model.predict_proba(X)[:, 1]


def best_threshold(y, probabilities):
    precision, recall, thresholds = precision_recall_curve(y, probabilities)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-15)
    return float(thresholds[np.argmax(f1[:-1])])


def calendar_scores(X):
    """Rank days by proximity to the expected onset, with missing dates last."""
    days = X["days_to_expected"].to_numpy(dtype=float, na_value=np.nan)
    return np.where(np.isfinite(days), -days, np.finfo(float).min)


def evaluate(y, probabilities, threshold):
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, probabilities >= threshold, average="binary", zero_division=0,
    )
    return dict(test_ap=average_precision_score(y, probabilities),
                test_roc_auc=roc_auc_score(y, probabilities),
                precision=precision, recall=recall, f1=f1, prevalence=y.mean())


@hydra.main(version_base=None, config_path="src/configs", config_name="comparison")
def main(config):
    cfg = OmegaConf.to_container(config, resolve=True)
    names = cfg.get("models", list(MODELS))
    if not isinstance(names, list) or not names or not set(names) <= set(MODELS):
        raise ValueError(f"Specify a list from {MODELS}")
    cfg["models"] = names
    out = Path(HydraConfig.get().runtime.output_dir)
    OmegaConf.save(OmegaConf.create(cfg), out / "settings.yaml")
    print("Output directory:", out)
    frame, X, y, nums, cats, dev, test = prepare(cfg)
    print("Rows:", len(frame), "Participants:", frame["participant_id"].nunique(),
          "Development participants:", frame.iloc[dev]["participant_id"].nunique(),
          "Test rows:", len(test))
    print("Numeric:", nums, "Categorical:", cats)
    folds = frame.iloc[dev]["validation_fold"].to_numpy()
    if len(np.unique(folds)) < 2:
        raise ValueError("Need at least two development folds.")
    oof = {name: np.full(len(dev), np.nan) for name in names}
    scores = []
    calendar_window_days = float(cfg["features"]["horizon"])
    for fold in np.unique(folds):
        mask = folds == fold
        train, valid = dev[~mask], dev[mask]
        if y.iloc[valid].nunique() != 2:
            raise ValueError(f"Validation fold {fold} needs both classes.")
        mean = population_mean(frame.iloc[train])
        X_train = add_expected(X.iloc[train].copy(), mean)
        X_valid = add_expected(X.iloc[valid].copy(), mean)
        scores.append(dict(
            model="calendar", fold=fold,
            ap=average_precision_score(y.iloc[valid], calendar_scores(X_valid)),
            prevalence=y.iloc[valid].mean(),
        ))
        for name in names:
            model = fit(name, X_train, y.iloc[train], nums, cats, cfg)
            probabilities = predict(name, model, X_valid)
            oof[name][mask] = probabilities
            scores.append(dict(model=name, fold=fold,
                               ap=average_precision_score(y.iloc[valid], probabilities),
                               prevalence=y.iloc[valid].mean()))

    per_fold = pd.DataFrame(scores)
    per_fold.to_csv(out / "fold_scores.csv", index=False)
    summary = per_fold.groupby("model").ap.agg(cv_ap="mean", cv_sd="std")
    summary["threshold"] = pd.Series({
        name: best_threshold(y.iloc[dev], oof[name]) for name in names
    })
    summary.loc["calendar", "threshold"] = calendar_window_days
    summary["threshold_unit"] = "model score"
    summary.loc["calendar", "threshold_unit"] = "days"
    summary = summary.sort_values("cv_ap", ascending=False)
    winner = summary.loc[names, "cv_ap"].idxmax()
    summary["selected"] = summary.index == winner
    summary.to_csv(out / "cv_results.csv")
    print(summary.round(4).to_string())
    print("Selected ML model by mean validation AP:", winner)

    # Refit using all development participants. Test scores never affect selection.
    mean = population_mean(frame.iloc[dev])
    X_dev = add_expected(X.iloc[dev].copy(), mean)
    run_test = cfg["evaluation"]["run_test"]
    if run_test:
        X_test = add_expected(X.iloc[test].copy(), mean)
    results = {}
    if run_test:
        results["calendar"] = evaluate(
            y.iloc[test], calendar_scores(X_test), -calendar_window_days,
        )
    for name in summary.index.drop("calendar"):
        model = fit(name, X_dev, y.iloc[dev], nums, cats, cfg)
        threshold = float(summary.loc[name, "threshold"])
        if name == "nn":
            preprocess, net, architecture = model
            joblib.dump(preprocess, out / "nn_preprocess.joblib")
            torch.save(dict(architecture=architecture, state_dict=net.state_dict()),
                       out / "nn.pt")
        else:
            joblib.dump(model, out / f"{name}_model.joblib")
            if name == "logistic":
                get_coefficients(model).to_csv(out / "coefficients.csv", header=["coef"])
        if run_test:
            results[name] = evaluate(y.iloc[test], predict(name, model, X_test), threshold)

    if run_test:
        summary = summary.join(pd.DataFrame.from_dict(results, orient="index"))
        print(summary.round(4).to_string())
    summary.to_csv(out / "comparison.csv")
    with (out / "metrics.json").open("w") as stream:
        json.dump(dict(selected=winner, population_mean=float(mean), numeric=list(nums),
                       categorical=list(cats), models=summary.to_dict(orient="index")),
                  stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
