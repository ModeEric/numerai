"""Feature selection utilities."""

import numpy as np
import pandas as pd

from src.utils.numerai import numerai_corr


def get_feature_stats(
    X: pd.DataFrame,
    y: pd.Series,
    eras: pd.Series,
) -> pd.DataFrame:
    """
    Compute per-feature statistics across eras.

    Args:
        X: Feature matrix
        y: Target values
        eras: Era labels

    Returns:
        DataFrame with feature statistics
    """
    stats = []

    for feature in X.columns:
        era_corrs = []

        for era in eras.unique():
            mask = eras == era
            if mask.sum() > 10:  # Minimum samples
                corr = X.loc[mask, feature].corr(y.loc[mask])
                if not np.isnan(corr):
                    era_corrs.append(corr)

        if era_corrs:
            stats.append({
                "feature": feature,
                "mean_corr": np.mean(era_corrs),
                "std_corr": np.std(era_corrs),
                "min_corr": np.min(era_corrs),
                "max_corr": np.max(era_corrs),
                "pct_positive": np.mean([c > 0 for c in era_corrs]) * 100,
                "n_eras": len(era_corrs),
            })

    return pd.DataFrame(stats).set_index("feature")


def select_stable_features(
    X: pd.DataFrame,
    y: pd.Series,
    eras: pd.Series,
    min_pct_positive: float = 55.0,
    max_std: float = 0.1,
    min_mean_corr: float = 0.0,
) -> list[str]:
    """
    Select features with stable correlation across eras.

    Args:
        X: Feature matrix
        y: Target values
        eras: Era labels
        min_pct_positive: Minimum % of eras with positive correlation
        max_std: Maximum correlation standard deviation
        min_mean_corr: Minimum mean correlation

    Returns:
        List of selected feature names
    """
    stats = get_feature_stats(X, y, eras)

    mask = (
        (stats["pct_positive"] >= min_pct_positive) &
        (stats["std_corr"] <= max_std) &
        (stats["mean_corr"] >= min_mean_corr)
    )

    selected = stats[mask].sort_values("mean_corr", ascending=False)
    return selected.index.tolist()


def select_by_importance(
    importance: pd.Series,
    top_n: int | None = None,
    top_pct: float | None = None,
    min_importance: float | None = None,
) -> list[str]:
    """
    Select features by importance scores.

    Args:
        importance: Feature importance series
        top_n: Select top N features
        top_pct: Select top percentage of features
        min_importance: Minimum importance threshold

    Returns:
        List of selected feature names
    """
    sorted_importance = importance.sort_values(ascending=False)

    if top_n is not None:
        return sorted_importance.head(top_n).index.tolist()

    if top_pct is not None:
        n = int(len(sorted_importance) * top_pct)
        return sorted_importance.head(n).index.tolist()

    if min_importance is not None:
        return sorted_importance[sorted_importance >= min_importance].index.tolist()

    return sorted_importance.index.tolist()


def compute_feature_neutralization_impact(
    X: pd.DataFrame,
    predictions: pd.Series,
    neutralize_fn: callable,
    proportions: list[float] = [0.0, 0.25, 0.5, 0.75, 1.0],
) -> pd.DataFrame:
    """
    Analyze impact of different neutralization levels.

    Args:
        X: Feature matrix
        predictions: Raw predictions
        neutralize_fn: Neutralization function
        proportions: Proportions to test

    Returns:
        DataFrame with exposure stats at each level
    """
    results = []

    for prop in proportions:
        if prop == 0:
            neutralized = predictions
        else:
            neutralized = neutralize_fn(predictions, X, proportion=prop)

        exposures = neutralized.to_frame("pred").corrwith(X)

        results.append({
            "proportion": prop,
            "max_exposure": exposures.abs().max(),
            "mean_exposure": exposures.abs().mean(),
            "prediction_std": neutralized.std(),
        })

    return pd.DataFrame(results)
