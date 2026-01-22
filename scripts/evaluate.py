#!/usr/bin/env python3
"""Evaluate a trained Numerai model."""

import argparse
from pathlib import Path

import pandas as pd

from src.data.loader import load_data
from src.models.base import BaseModel
from src.evaluation.metrics import evaluate_predictions, format_evaluation_report
from src.evaluation.backtest import walk_forward_backtest
from src.utils.core import get_logger

logger = get_logger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Evaluate Numerai model")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to trained model",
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
        "--target",
        type=str,
        default="target",
        help="Target column name",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="validation",
        choices=["train", "validation"],
        help="Data split to evaluate on",
    )
    parser.add_argument(
        "--backtest",
        action="store_true",
        help="Run walk-forward backtest instead of simple evaluation",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Save predictions to this path",
    )

    args = parser.parse_args()

    # Load model
    logger.info(f"Loading model from: {args.model}")
    model = BaseModel.load(args.model)

    # Load data
    logger.info("Loading data...")
    dataset = load_data(
        data_dir=args.data_dir,
        feature_set=args.feature_set,
        target=args.target,
    )

    if args.split == "validation":
        data = dataset.validation
    else:
        data = dataset.train

    X = dataset.get_features(data)
    y = dataset.get_target(data)
    eras = data["era"]

    logger.info(f"Evaluation data shape: {X.shape}")

    if args.backtest:
        logger.info("Running walk-forward backtest...")
        # For backtest, we need to re-train - use model class and params
        results = walk_forward_backtest(
            model_class=type(model),
            model_params=model.get_params(),
            X=X,
            y=y,
            eras=eras,
            verbose=True,
        )

        # Print summary
        print("\n" + "=" * 60)
        print("WALK-FORWARD BACKTEST RESULTS")
        print("=" * 60)

        summary = results["summary"]
        print(f"\nCORR Mean:      {summary['corr_mean']:.6f}")
        print(f"CORR Std:       {summary['corr_std']:.6f}")
        print(f"CORR Sharpe:    {summary['corr_sharpe']:.3f}")
        print(f"Max Drawdown:   {summary['corr_max_drawdown']:.6f}")
        print(f"% Positive:     {summary['corr_pct_positive']:.1f}%")

    else:
        # Simple evaluation
        logger.info("Generating predictions...")
        predictions = model.predict_proba(X)

        results = evaluate_predictions(
            predictions=pd.Series(predictions),
            targets=y.reset_index(drop=True),
            eras=eras.reset_index(drop=True),
            features=X.reset_index(drop=True),
        )

        print(format_evaluation_report(results))

        # Save predictions if requested
        if args.output:
            output_path = Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)

            pred_df = pd.DataFrame({
                "id": data["id"],
                "prediction": predictions,
            })
            pred_df.to_csv(output_path, index=False)
            logger.info(f"Predictions saved to: {output_path}")

    logger.info("Done!")


if __name__ == "__main__":
    main()
