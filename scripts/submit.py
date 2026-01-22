#!/usr/bin/env python3
"""Submit predictions to Numerai."""

import argparse
from pathlib import Path

import pandas as pd
from numerapi import NumerAPI

from src.data.loader import load_data
from src.models.base import BaseModel
from src.utils.core import get_logger

logger = get_logger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Submit Numerai predictions")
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
        "--model-id",
        type=str,
        required=True,
        help="Numerai model ID to submit to",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate predictions but don't submit",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="predictions.csv",
        help="Path to save predictions",
    )

    args = parser.parse_args()

    # Load model
    logger.info(f"Loading model from: {args.model}")
    model = BaseModel.load(args.model)

    # Load live data
    logger.info("Loading live data...")
    dataset = load_data(
        data_dir=args.data_dir,
        feature_set=args.feature_set,
    )

    live_data = dataset.live
    X_live = dataset.get_features(live_data)

    logger.info(f"Live data shape: {X_live.shape}")

    # Generate predictions
    logger.info("Generating predictions...")
    predictions = model.predict_proba(X_live)

    # Sanity checks
    logger.info("Running sanity checks...")

    if pd.isna(predictions).any():
        raise ValueError("Predictions contain NaN values!")

    if (predictions < 0).any() or (predictions > 1).any():
        raise ValueError("Predictions outside [0, 1] range!")

    pred_std = predictions.std()
    if pred_std < 0.01:
        logger.warning(f"Low prediction variance: {pred_std:.4f}")

    logger.info(f"Prediction stats: min={predictions.min():.4f}, "
                f"max={predictions.max():.4f}, "
                f"mean={predictions.mean():.4f}, "
                f"std={pred_std:.4f}")

    # Create submission dataframe
    submission = pd.DataFrame({
        "id": live_data["id"],
        "prediction": predictions,
    })

    # Save predictions
    output_path = Path(args.output)
    submission.to_csv(output_path, index=False)
    logger.info(f"Predictions saved to: {output_path}")

    if args.dry_run:
        logger.info("Dry run - skipping submission")
        return

    # Submit to Numerai
    logger.info(f"Submitting to model: {args.model_id}")

    api = NumerAPI()
    submission_id = api.upload_predictions(
        file_path=str(output_path),
        model_id=args.model_id,
    )

    logger.info(f"Submission successful! ID: {submission_id}")


if __name__ == "__main__":
    main()
