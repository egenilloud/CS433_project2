"""Single entry point of the project.

TODO: add new changes once implemented
Runs: loading -> cleaning -> calendar analysis -> features
-> logistic regression (cross-validation, test, coefficients).

Usage (from the project root):
    python train.py
    python train.py features.horizon=3 data.from_processed=true

Results (metrics.json, coefficients.csv, model, log) are written to the
Hydra output folder (outputs/<date>/<time>/).
Only aggregates are printed, never participant rows.
"""
import json
import logging
import warnings
from pathlib import Path

import hydra
import joblib
import numpy as np
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf

from src.data.build_features import (
    build_model_table,
    filter_rows,
    make_design_matrix,
    select_features,
    split_by_fold,
)
from src.data.clean_data import clean
from src.data.load_data import load_data, load_merged, save_processed
from src.model.calendar import compare_cycle_lengths, cycle_length_agreement
from src.trainer.tabular import (
    cross_validate,
    evaluate_on_test,
    fit_final,
    get_coefficients,
)
from src.model.train_mlp import run_mlp_pipeline

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parent
log = logging.getLogger(__name__)


def _log_section(title, values):
    log.info("=== %s ===", title)
    for key, value in values.items():
        log.info(
            "  %s : %s", key, round(value, 4) if isinstance(value, float) else value
        )


@hydra.main(version_base=None, config_path="src/configs", config_name="logistic")
def main(config):
    """Runs the full pipeline from the Hydra config (src/configs/logistic.yaml)."""
    np.random.seed(config.seed)
    output_dir = Path(HydraConfig.get().runtime.output_dir)
    cfg = OmegaConf.to_container(config, resolve=True)

    # 1. Loading + cleaning
    if cfg["data"]["from_processed"]:
        merged = load_merged(ROOT / cfg["data"]["processed_dir"])
    else:
        diary, metadata, calendar = load_data(ROOT / cfg["data"]["raw_dir"], "raw")
        cleaned_diary, merged, clean_stats = clean(
            diary,
            metadata,
            onset_params=cfg["cleaning"]["onset"],
            temp_bounds=tuple(cfg["cleaning"]["temp_bounds"]),
        )
        _log_section("Cleaning", clean_stats)
        if cfg["data"]["save_processed"]:
            out = save_processed(
                ROOT / cfg["data"]["processed_dir"],
                cleaned_diary,
                metadata,
                calendar,
                merged,
            )
            log.info("Cleaned tables written to %s", out)

    # 2. Calendar: measured vs reported cycle length
    comparison = compare_cycle_lengths(merged)
    calendar_stats = cycle_length_agreement(comparison, **cfg["calendar_analysis"])
    _log_section("Calendar (measured vs reported)", calendar_stats)

    # 3. Model table: types, cycles, signals, target
    feat = cfg["features"]
    df_model, cycle_summary = build_model_table(
        merged,
        horizon=feat["horizon"],
        cycle_params=feat["cycle_params"],
        temp_mask_bad=feat["temp_mask_bad"],
        only_complete=feat["only_complete"],
    )
    df_model = filter_rows(df_model, **feat["row_filters"])
    _log_section("Cycles", cycle_summary)
    log.info(
        "Model table: %d rows, %d participants, positive target %.3f",
        len(df_model),
        df_model["participant_id"].nunique(),
        df_model["target"].mean(),
    )

    # 4. Features + split by participant
    num_features, cat_features = select_features(
        feat["use_groups"], temp_mask_bad=feat["temp_mask_bad"]
    )
    log.info("Numerical: %s", num_features)
    log.info("Categorical: %s", cat_features)
    X, y, groups = make_design_matrix(df_model, num_features, cat_features)
    train_idx, test_idx = split_by_fold(df_model, cfg["split"]["test_fold"])
    log.info(
        "Participants train / test: %d / %d",
        groups.iloc[train_idx].nunique(),
        groups.iloc[test_idx].nunique(),
    )

    # 5. Cross-validation on the train folds
    model_params = cfg["model"]
    cv_metrics = cross_validate(
        df_model.iloc[train_idx],
        X.iloc[train_idx],
        y.iloc[train_idx],
        num_features,
        cat_features,
        **model_params,
    )
    _log_section("Cross-validation (PR AUC)", cv_metrics)
    metrics = {"calendar_analysis": calendar_stats, "cv": cv_metrics}

    # 6. Final model + evaluation on the test fold
    model, _, X_test, pop_mean = fit_final(
        df_model, X, y, train_idx, test_idx, num_features, cat_features, **model_params
    )
    log.info("Population mean (train): %.1f days", pop_mean)
    if cfg["evaluation"]["run_test"]:
        test_metrics, reports = evaluate_on_test(
            model,
            X_test,
            y.iloc[test_idx],
            horizon=feat["horizon"],
            threshold=cfg["evaluation"]["threshold"],
        )
        _log_section(f"Test (fold {cfg['split']['test_fold']})", test_metrics)
        log.info("Logistic regression:\n%s", reports["logistic"])
        log.info("Calendar (days_to_expected <= horizon):\n%s", reports["calendar"])
        metrics["test"] = test_metrics

    # 7. Coefficients + saving
    coefs = get_coefficients(model)
    log.info("Coefficients:\n%s", coefs.round(3).to_string())
    coefs.to_csv(output_dir / "coefficients.csv", header=["coef"])
    joblib.dump(model, output_dir / "logistic_model.joblib")
    with open(output_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    log.info("Results written to %s", output_dir)


if __name__ == "__main__":
    main()
