"""Evaluation metrics for Numerai."""

from typing import Any

import numpy as np
import pandas as pd

from src.utils.numerai import numerai_corr, score_by_era, calculate_mmc


def compute_era_scores(
    predictions: pd.Series,
    targets: pd.Series,
    eras: pd.Series,
    meta_model: pd.Series | None = None,
) -> pd.DataFrame:
    """
    Compute per-era evaluation metrics.

    Args:
        predictions: Model predictions
        targets: True target values
        eras: Era labels
        meta_model: Optional meta model predictions for MMC

    Returns:
        DataFrame with per-era scores
    """
    df = pd.DataFrame({
        "prediction": predictions.values,
        "target": targets.values,
        "era": eras.values,
    })

    if meta_model is not None:
        df["meta_model"] = meta_model.values

    results = []
    for era in sorted(df["era"].unique()):
        era_data = df[df["era"] == era]

        era_result = {
            "era": era,
            "corr": numerai_corr(era_data["prediction"], era_data["target"]),
            "n_samples": len(era_data),
        }

        if meta_model is not None:
            era_result["mmc"] = calculate_mmc(
                era_data["prediction"],
                era_data["target"],
                era_data["meta_model"],
            )

        results.append(era_result)

    return pd.DataFrame(results).set_index("era")


def compute_summary_stats(era_scores: pd.DataFrame) -> dict[str, float]:
    """
    Compute summary statistics from per-era scores.

    Args:
        era_scores: DataFrame with per-era scores

    Returns:
        Dictionary of summary statistics
    """
    stats = {}

    for col in ["corr", "mmc"]:
        if col not in era_scores.columns:
            continue

        series = era_scores[col]

        stats[f"{col}_mean"] = series.mean()
        stats[f"{col}_std"] = series.std()
        stats[f"{col}_median"] = series.median()
        stats[f"{col}_min"] = series.min()
        stats[f"{col}_max"] = series.max()

        # Sharpe ratio (assuming weekly eras, ~52 per year)
        if series.std() > 0:
            stats[f"{col}_sharpe"] = series.mean() / series.std() * np.sqrt(52)
        else:
            stats[f"{col}_sharpe"] = 0.0

        # Maximum drawdown
        cumulative = series.cumsum()
        running_max = cumulative.cummax()
        drawdown = running_max - cumulative
        stats[f"{col}_max_drawdown"] = drawdown.max()

        # Positive era percentage
        stats[f"{col}_pct_positive"] = (series > 0).mean() * 100

    return stats


def evaluate_predictions(
    predictions: pd.Series,
    targets: pd.Series,
    eras: pd.Series,
    meta_model: pd.Series | None = None,
    features: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """
    Full evaluation of predictions.

    Args:
        predictions: Model predictions
        targets: True target values
        eras: Era labels
        meta_model: Optional meta model predictions
        features: Optional features for exposure analysis

    Returns:
        Dictionary with all metrics
    """
    results = {}

    # Per-era scores
    era_scores = compute_era_scores(predictions, targets, eras, meta_model)
    results["era_scores"] = era_scores

    # Summary statistics
    results["summary"] = compute_summary_stats(era_scores)

    # Feature exposures
    if features is not None:
        exposures = predictions.to_frame("pred").corrwith(features)
        results["feature_exposures"] = exposures
        results["max_feature_exposure"] = exposures.abs().max()
        results["mean_feature_exposure"] = exposures.abs().mean()

    return results


def format_evaluation_report(results: dict[str, Any]) -> str:
    """Format evaluation results as readable report."""
    lines = []
    lines.append("=" * 60)
    lines.append("EVALUATION REPORT")
    lines.append("=" * 60)

    summary = results["summary"]

    lines.append("\nCORRELATION METRICS:")
    lines.append(f"  Mean:           {summary.get('corr_mean', 0):.6f}")
    lines.append(f"  Std:            {summary.get('corr_std', 0):.6f}")
    lines.append(f"  Sharpe:         {summary.get('corr_sharpe', 0):.3f}")
    lines.append(f"  Max Drawdown:   {summary.get('corr_max_drawdown', 0):.6f}")
    lines.append(f"  % Positive:     {summary.get('corr_pct_positive', 0):.1f}%")

    if "mmc_mean" in summary:
        lines.append("\nMMC METRICS:")
        lines.append(f"  Mean:           {summary.get('mmc_mean', 0):.6f}")
        lines.append(f"  Std:            {summary.get('mmc_std', 0):.6f}")
        lines.append(f"  Sharpe:         {summary.get('mmc_sharpe', 0):.3f}")
        lines.append(f"  Max Drawdown:   {summary.get('mmc_max_drawdown', 0):.6f}")
        lines.append(f"  % Positive:     {summary.get('mmc_pct_positive', 0):.1f}%")

    if "max_feature_exposure" in results:
        lines.append("\nFEATURE EXPOSURE:")
        lines.append(f"  Max Exposure:   {results['max_feature_exposure']:.4f}")
        lines.append(f"  Mean Exposure:  {results['mean_feature_exposure']:.4f}")

    lines.append("\n" + "=" * 60)

    return "\n".join(lines)
