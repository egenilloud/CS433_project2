"""Compare four models using the project's participant folds.

# Default pipeline with filtering
python train.py
# Default pipeline including test evaluation
python train.py evaluation.run_test=true
# Without filtering
python train.py onset=all
# Compare filtering strategies
python train.py onset=compare
"""
import json
from pathlib import Path

import hydra
import joblib
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf
from sklearn.metrics import (
    average_precision_score, precision_recall_curve, precision_recall_fscore_support,
    roc_auc_score,
)
from torch.utils.data import DataLoader, TensorDataset
from copy import deepcopy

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
    mode = cfg.get("onset", "all")
    if mode not in ("all", "known", "compare"):
        raise ValueError("Use +onset=all, known or compare")
    if mode != "all":
        known = frame["days_since_onset"].notna()
        print(f"Missing onset: {(~known).sum()} | kept: {known.sum()} of {len(frame)}")
        print(f"Positive rate: {frame.target.mean():.3f} -> {frame.loc[known, 'target'].mean():.3f}")
        if mode == "known":
            frame = frame.loc[known].reset_index(drop=True)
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


def fit_nn(X, y, preprocess, params, seed, validation=None):
    features = tensor(preprocess.fit_transform(X, y))
    labels = tensor(y.to_numpy())
    architecture = dict(
        input_dim=features.shape[1],
        hidden_dims=params["hidden_dims"],
        dropout=params["dropout"],
    )
    net = NeuralNetwork(**architecture)
    loader = DataLoader(
        TensorDataset(features, labels),
        batch_size=params["batch_size"],
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    optimizer = torch.optim.Adam(net.parameters(), lr=params["lr"])
    loss_fn = torch.nn.BCEWithLogitsLoss(
        pos_weight=(1 - labels).sum() / labels.sum()
    )

    if validation is not None:
        X_valid, y_valid = validation
        valid_features = tensor(preprocess.transform(X_valid))

    best_ap = -np.inf
    best_state = None
    net.best_epoch = params["epochs"]

    for epoch in range(1, params["epochs"] + 1):
        net.train()
        for inputs, targets in loader:
            optimizer.zero_grad()
            loss = loss_fn(net(inputs), targets)
            loss.backward()
            optimizer.step()

        if validation is not None:
            net.eval()
            with torch.no_grad():
                probabilities = net.predict_proba(valid_features).numpy().reshape(-1)
            ap = average_precision_score(y_valid, probabilities)
            if ap > best_ap:
                best_ap = ap
                best_state = deepcopy(net.state_dict())
                net.best_epoch = epoch

    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    return preprocess, net, architecture


def fit(name, X, y, nums, cats, cfg, validation=None):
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
            return fit_nn(
                X, y, model.named_steps["preprocess"],
                cfg["nn_params"], cfg["seed"], validation=validation,
            )    
    model.fit(X, y)
    return model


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


def compare_onset(frame, X, y, nums, cats, dev, names, cfg, out):
    """Separate the change in evaluation coverage from the effect of retraining."""
    known = frame.days_since_onset.notna().to_numpy()
    folds = frame.iloc[dev].validation_fold.to_numpy()
    rows = []
    for fold in np.unique(folds):
        train, valid = dev[folds != fold], dev[folds == fold]
        keep = known[valid]
        if y.iloc[valid[keep]].nunique() != 2:
            raise ValueError(f"Fold {fold} needs both classes after filtering.")
        records = {}
        for filtered in (False, True):
            idx = train[known[train]] if filtered else train
            mean = population_mean(frame.iloc[idx])
            Xt = add_expected(X.iloc[idx].copy(), mean)
            Xv = add_expected(X.iloc[valid].copy(), mean)
            for name in ["calendar", *names]:
                if name == "calendar":
                    p = calendar_scores(Xv)
                else:
                    p = np.asarray(predict(name, fit(name, Xt, y.iloc[idx], nums, cats, cfg), Xv))
                key = "filtered" if filtered else "same_days"
                if not filtered:
                    records[name] = dict(model=name, fold=fold, n=len(valid), kept=int(keep.sum()),
                                     original=average_precision_score(y.iloc[valid], p))
                    rows.append(records[name])
                records[name][key] = average_precision_score(y.iloc[valid[keep]], p[keep])
    scores = pd.DataFrame(rows)
    scores["training_gain"] = scores.filtered - scores.same_days
    scores.to_csv(out / "onset_folds.csv", index=False)
    summary = scores.groupby("model")[["original", "same_days", "filtered", "training_gain"]].mean()
    summary.to_csv(out / "onset_comparison.csv")
    print("Mean validation AP")
    print(summary.round(4).to_string())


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
    if cfg.get("onset") == "compare":
        return compare_onset(frame, X, y, nums, cats, dev, names, cfg, out)
    oof = {name: np.full(len(dev), np.nan) for name in names}
    scores = []
    nn_best_epochs = []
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
            validation = (X_valid, y.iloc[valid]) if name == "nn" else None
            model = fit(
                name, X_train, y.iloc[train], nums, cats, cfg,
                validation=validation,
            )
            if name == "nn":
                best_epoch = model[1].best_epoch
                nn_best_epochs.append(best_epoch)
                print(f"NN fold {fold}: best epoch {best_epoch}")            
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
        fit_cfg = cfg
        if name == "nn":
            refit_epochs = int(np.median(nn_best_epochs))
            print(f"NN final refit: {refit_epochs} epochs")
            fit_cfg = {
                **cfg,
                "nn_params": {**cfg["nn_params"], "epochs": refit_epochs},
            }
        model = fit(name, X_dev, y.iloc[dev], nums, cats, fit_cfg)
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
            y_test = y.iloc[test]
            test_scores = predict(name, model, X_test)
            results[name] = evaluate(y_test, test_scores, threshold)

            if name == "rf":
                metrics = results[name]
                fpr, tpr, _ = roc_curve(y_test, test_scores)
                precision, recall, _ = precision_recall_curve(y_test, test_scores)

                fig, (ax_roc, ax_pr) = plt.subplots(
                    1, 2, figsize=(8, 3.4), layout="constrained"
                )

                ax_roc.plot(
                    fpr, tpr, label=f"Random forest (AUC = {metrics['test_roc_auc']:.4f})"
                )
                ax_roc.plot([0, 1], [0, 1], "--", color="0.5", linewidth=1)
                ax_roc.set(
                    title="ROC curve — test set",
                    xlabel="False positive rate",
                    ylabel="True positive rate",
                    xlim=(0, 1),
                    ylim=(0, 1.02),
                )
                ax_roc.legend(loc="lower right", fontsize=8)

                prevalence = metrics["prevalence"]
                ax_pr.plot(
                    recall, precision, label=f"Random forest (AP = {metrics['test_ap']:.4f})"
                )
                ax_pr.axhline(
                    prevalence, linestyle="--", color="0.5", linewidth=1,
                    label=f"Positive fraction = {prevalence:.4f}",
                )
                ax_pr.set(
                    title="Precision–recall curve — test set",
                    xlabel="Recall",
                    ylabel="Precision",
                    xlim=(0, 1),
                    ylim=(0, 1.02),
                )
                ax_pr.legend(loc="lower left", fontsize=8)

                figure_path = out / "roc-pr.png"
                fig.savefig(figure_path, dpi=300, bbox_inches="tight")
                plt.close(fig)
                print(f"Saved ROC and precision–recall curves to {figure_path}")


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
