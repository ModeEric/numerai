"""Walk-forward backtesting."""

from typing import Any

import pandas as pd
import numpy as np
from tqdm import tqdm

from src.data.splits import walk_forward_splits
from src.evaluation.metrics import compute_era_scores, compute_summary_stats
from src.models.base import BaseModel
from src.utils.core import get_logger

logger = get_logger(__name__)


def walk_forward_backtest(
    model_class: type[BaseModel],
    model_params: dict[str, Any],
    X: pd.DataFrame,
    y: pd.Series,
    eras: pd.Series,
    train_window: int | None = None,
    test_window: int = 4,
    embargo: int = 4,
    step: int = 4,
    meta_model: pd.Series | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """
    Perform walk-forward backtesting.

    Simulates production usage by training on historical data
    and predicting on future eras, moving forward through time.

    Args:
        model_class: Model class to instantiate
        model_params: Parameters for model initialization
        X: Feature matrix
        y: Target values
        eras: Era labels
        train_window: Fixed training window (None = expanding)
        test_window: Number of test eras per step
        embargo: Eras to exclude between train and test
        step: Eras to advance between iterations
        meta_model: Optional meta model for MMC calculation
        verbose: Whether to show progress

    Returns:
        Dictionary with backtest results
    """
    splits = list(walk_forward_splits(
        eras,
        train_window=train_window,
        test_window=test_window,
        embargo=embargo,
        step=step,
    ))

    if verbose:
        logger.info(f"Running walk-forward backtest with {len(splits)} splits")

    all_predictions = []
    all_targets = []
    all_eras = []
    split_results = []

    iterator = tqdm(splits, desc="Walk-forward") if verbose else splits

    for train_idx, test_idx, test_era in iterator:
        # Train model
        model = model_class(**model_params)
        model.fit(X.loc[train_idx], y.loc[train_idx])

        # Predict
        preds = model.predict_proba(X.loc[test_idx])

        # Store results
        all_predictions.extend(preds)
        all_targets.extend(y.loc[test_idx].values)
        all_eras.extend(eras.loc[test_idx].values)

        # Per-split metrics
        split_corr = pd.Series(preds).corr(y.loc[test_idx].reset_index(drop=True))
        split_results.append({
            "test_era": test_era,
            "train_size": len(train_idx),
            "test_size": len(test_idx),
            "corr": split_corr,
        })

    # Compile all predictions
    predictions = pd.Series(all_predictions)
    targets = pd.Series(all_targets)
    eras_out = pd.Series(all_eras)

    # Compute per-era scores
    meta = None
    if meta_model is not None:
        # Align meta model with backtest eras
        test_indices = pd.concat([pd.Series(idx) for _, idx, _ in splits])
        meta = meta_model.loc[test_indices.values].reset_index(drop=True)

    era_scores = compute_era_scores(predictions, targets, eras_out, meta)

    # Summary statistics
    summary = compute_summary_stats(era_scores)

    # Compile results
    results = {
        "predictions": predictions,
        "targets": targets,
        "eras": eras_out,
        "era_scores": era_scores,
        "split_results": pd.DataFrame(split_results),
        "summary": summary,
        "config": {
            "model_class": model_class.__name__,
            "model_params": model_params,
            "train_window": train_window,
            "test_window": test_window,
            "embargo": embargo,
            "step": step,
            "n_splits": len(splits),
        },
    }

    if verbose:
        logger.info(f"Backtest complete:")
        logger.info(f"  CORR Mean: {summary['corr_mean']:.6f}")
        logger.info(f"  CORR Sharpe: {summary['corr_sharpe']:.3f}")
        if "mmc_mean" in summary:
            logger.info(f"  MMC Mean: {summary['mmc_mean']:.6f}")

    return results


def compare_models(
    models: dict[str, tuple[type[BaseModel], dict[str, Any]]],
    X: pd.DataFrame,
    y: pd.Series,
    eras: pd.Series,
    **backtest_kwargs,
) -> pd.DataFrame:
    """
    Compare multiple models using walk-forward backtesting.

    Args:
        models: Dict of {name: (model_class, model_params)}
        X: Feature matrix
        y: Target values
        eras: Era labels
        **backtest_kwargs: Arguments for walk_forward_backtest

    Returns:
        DataFrame comparing model performance
    """
    results = []

    for name, (model_class, model_params) in models.items():
        logger.info(f"\nBacktesting: {name}")

        backtest = walk_forward_backtest(
            model_class,
            model_params,
            X,
            y,
            eras,
            **backtest_kwargs,
        )

        result = {"model": name}
        result.update(backtest["summary"])
        results.append(result)

    comparison = pd.DataFrame(results).set_index("model")
    return comparison.sort_values("corr_sharpe", ascending=False)
