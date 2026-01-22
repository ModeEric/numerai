#!/usr/bin/env python3
"""Run experiments with tracking."""

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from src.data.loader import load_data
from src.models.tree import LightGBMModel, XGBoostModel, CatBoostModel
from src.evaluation.backtest import walk_forward_backtest, compare_models
from src.utils.core import set_seed, get_logger, load_config, save_config

logger = get_logger(__name__)

MODEL_CLASSES = {
    "lightgbm": LightGBMModel,
    "xgboost": XGBoostModel,
    "catboost": CatBoostModel,
}


def run_single_experiment(
    name: str,
    model_class: type,
    model_params: dict[str, Any],
    X: pd.DataFrame,
    y: pd.Series,
    eras: pd.Series,
    output_dir: Path,
) -> dict[str, Any]:
    """Run a single experiment and log results."""

    logger.info(f"\n{'='*60}")
    logger.info(f"Experiment: {name}")
    logger.info(f"{'='*60}")

    # Run backtest
    results = walk_forward_backtest(
        model_class=model_class,
        model_params=model_params,
        X=X,
        y=y,
        eras=eras,
        verbose=True,
    )

    # Create experiment record
    experiment = {
        "name": name,
        "timestamp": datetime.now().isoformat(),
        "model_class": model_class.__name__,
        "model_params": model_params,
        "summary": results["summary"],
        "n_splits": results["config"]["n_splits"],
    }

    # Save experiment results
    exp_path = output_dir / f"{name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(exp_path, "w") as f:
        json.dump(experiment, f, indent=2, default=str)

    logger.info(f"Results saved to: {exp_path}")

    return experiment


def main():
    parser = argparse.ArgumentParser(description="Run Numerai experiments")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to experiment config YAML",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data",
        help="Data directory",
    )
    parser.add_argument(
        "--feature-set",
        type=str,
        default="medium",
        choices=["small", "medium", "all"],
        help="Feature set size",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="experiments",
        help="Output directory for results",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )
    parser.add_argument(
        "--compare-all",
        action="store_true",
        help="Compare all model types with default params",
    )

    args = parser.parse_args()
    set_seed(args.seed)

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    logger.info("Loading data...")
    dataset = load_data(
        data_dir=args.data_dir,
        feature_set=args.feature_set,
    )

    # Use validation data for experiments
    data = dataset.validation
    X = dataset.get_features(data)
    y = dataset.get_target(data)
    eras = data["era"]

    logger.info(f"Data shape: {X.shape}")

    if args.compare_all:
        # Quick comparison of all model types
        models = {
            "LightGBM": (LightGBMModel, {"preset": "default"}),
            "XGBoost": (XGBoostModel, {"preset": "default"}),
            "CatBoost": (CatBoostModel, {"preset": "default"}),
        }

        comparison = compare_models(
            models=models,
            X=X,
            y=y,
            eras=eras,
        )

        print("\n" + "=" * 80)
        print("MODEL COMPARISON")
        print("=" * 80)
        print(comparison.to_string())

        # Save comparison
        comparison.to_csv(output_dir / "model_comparison.csv")
        return

    if args.config:
        # Run experiments from config
        config = load_config(args.config)

        for exp_config in config.get("experiments", []):
            name = exp_config["name"]
            model_type = exp_config.get("model", "lightgbm")
            model_params = exp_config.get("params", {})

            model_class = MODEL_CLASSES[model_type]

            run_single_experiment(
                name=name,
                model_class=model_class,
                model_params=model_params,
                X=X,
                y=y,
                eras=eras,
                output_dir=output_dir,
            )
    else:
        # Default: run baseline LightGBM experiment
        run_single_experiment(
            name="baseline_lightgbm",
            model_class=LightGBMModel,
            model_params={"preset": "default"},
            X=X,
            y=y,
            eras=eras,
            output_dir=output_dir,
        )

    logger.info("\nAll experiments complete!")


if __name__ == "__main__":
    main()
