#!/usr/bin/env python3
"""Train a Numerai model."""

import argparse
from datetime import datetime
from pathlib import Path

from src.data.loader import load_data
from src.data.splits import get_time_series_splits
from src.models.tree import LightGBMModel, XGBoostModel, CatBoostModel
from src.evaluation.metrics import evaluate_predictions, format_evaluation_report
from src.utils.core import set_seed, get_logger, load_config, save_config, timer

logger = get_logger(__name__)

MODEL_CLASSES = {
    "lightgbm": LightGBMModel,
    "xgboost": XGBoostModel,
    "catboost": CatBoostModel,
}


def main():
    parser = argparse.ArgumentParser(description="Train Numerai model")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to config YAML file",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="lightgbm",
        choices=list(MODEL_CLASSES.keys()),
        help="Model type",
    )
    parser.add_argument(
        "--preset",
        type=str,
        default="default",
        choices=["default", "h100"],
        help="Model preset configuration",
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
        "--data-dir",
        type=str,
        default="data",
        help="Data directory",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="models",
        help="Output directory for model",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Run validation after training",
    )

    args = parser.parse_args()

    # Load config if provided
    if args.config:
        config = load_config(args.config)
    else:
        config = vars(args)

    set_seed(config.get("seed", 42))

    # Load data
    logger.info("Loading data...")
    dataset = load_data(
        data_dir=config.get("data_dir", "data"),
        feature_set=config.get("feature_set", "medium"),
        target=config.get("target", "target"),
    )

    # Get training data
    train_df = dataset.train
    X_train = dataset.get_features(train_df)
    y_train = dataset.get_target(train_df)

    logger.info(f"Training data shape: {X_train.shape}")
    logger.info(f"Target stats: mean={y_train.mean():.4f}, std={y_train.std():.4f}")

    # Prepare validation set for early stopping
    val_df = dataset.validation
    X_val = dataset.get_features(val_df)
    y_val = dataset.get_target(val_df)

    # Select last 20% of validation for early stopping
    val_eras = sorted(val_df["era"].unique())
    early_stop_eras = val_eras[-int(len(val_eras) * 0.2):]
    early_stop_mask = val_df["era"].isin(early_stop_eras)

    eval_set = [(X_val[early_stop_mask], y_val[early_stop_mask])]

    # Initialize model
    model_type = config.get("model", "lightgbm")
    preset = config.get("preset", "default")
    model_class = MODEL_CLASSES[model_type]

    logger.info(f"Initializing {model_type} with {preset} preset")
    model = model_class(preset=preset)

    # Train
    logger.info("Training model...")
    with timer("Training", logger):
        model.fit(
            X_train,
            y_train,
            eval_set=eval_set,
            early_stopping_rounds=100,
        )

    # Save model
    output_dir = Path(config.get("output_dir", "models"))
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_name = f"{model_type}_{preset}_{timestamp}"
    model_path = output_dir / f"{model_name}.pkl"

    model.save(model_path)
    logger.info(f"Model saved to: {model_path}")

    # Save training config
    config_path = output_dir / f"{model_name}_config.yaml"
    save_config(config, config_path)

    # Validate if requested
    if args.validate:
        logger.info("\nRunning validation...")

        # Use eras not used for early stopping
        test_eras = [e for e in val_eras if e not in early_stop_eras]
        test_mask = val_df["era"].isin(test_eras)

        predictions = model.predict_proba(X_val[test_mask])

        results = evaluate_predictions(
            predictions=predictions,
            targets=y_val[test_mask].reset_index(drop=True),
            eras=val_df[test_mask]["era"].reset_index(drop=True),
            features=X_val[test_mask].reset_index(drop=True),
        )

        print(format_evaluation_report(results))

    logger.info("Done!")


if __name__ == "__main__":
    main()
