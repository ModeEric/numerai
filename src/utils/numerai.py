"""Numerai-specific utility functions."""

import numpy as np
import pandas as pd
from scipy import stats


def numerai_corr(predictions: pd.Series, targets: pd.Series) -> float:
    """
    Calculate Numerai's specific correlation metric.

    Uses rank normalization and Gaussian transformation to compute
    the correlation in Numerai's scoring system.

    Args:
        predictions: Model predictions (0 to 1)
        targets: True target values

    Returns:
        Numerai correlation score
    """
    # Rank and normalize predictions
    ranked_preds = predictions.rank(pct=True, method="average")

    # Gaussian transformation (power 1.5 for predictions)
    gauss_preds = stats.norm.ppf(ranked_preds.clip(0.0001, 0.9999))

    # Center the predictions
    centered_preds = gauss_preds - gauss_preds.mean()

    # Rank and normalize targets
    ranked_targets = targets.rank(pct=True, method="average")
    gauss_targets = stats.norm.ppf(ranked_targets.clip(0.0001, 0.9999))
    centered_targets = gauss_targets - gauss_targets.mean()

    # Pearson correlation on transformed values
    preds_std = centered_preds.std()
    targets_std = centered_targets.std()

    if preds_std == 0 or targets_std == 0:
        return 0.0

    corr = (centered_preds * centered_targets).mean() / (preds_std * targets_std)
    return float(corr)


def neutralize(
    predictions: pd.DataFrame | pd.Series,
    features: pd.DataFrame,
    proportion: float = 1.0,
) -> pd.Series:
    """
    Neutralize predictions with respect to features.

    Removes the linear relationship between predictions and features,
    reducing feature exposure risk.

    Args:
        predictions: Model predictions
        features: Features to neutralize against
        proportion: How much to neutralize (0 to 1)

    Returns:
        Neutralized predictions
    """
    if isinstance(predictions, pd.DataFrame):
        predictions = predictions.iloc[:, 0]

    predictions = predictions.values.reshape(-1, 1)
    features_arr = features.values

    # Add constant for intercept
    features_with_const = np.hstack([
        np.ones((features_arr.shape[0], 1)),
        features_arr
    ])

    # Solve least squares: predictions = features @ coeffs
    coeffs, _, _, _ = np.linalg.lstsq(features_with_const, predictions, rcond=None)

    # Compute feature exposure
    exposure = features_with_const @ coeffs

    # Remove exposure proportionally
    neutralized = predictions - proportion * exposure

    # Normalize to [0, 1] range
    neutralized = neutralized.flatten()
    neutralized = (neutralized - neutralized.min()) / (neutralized.max() - neutralized.min() + 1e-8)

    return pd.Series(neutralized, index=features.index)


def get_feature_exposures(
    predictions: pd.Series,
    features: pd.DataFrame,
) -> pd.Series:
    """
    Calculate correlation of predictions with each feature.

    Args:
        predictions: Model predictions
        features: Feature dataframe

    Returns:
        Series of correlations indexed by feature name
    """
    exposures = {}
    for col in features.columns:
        exposures[col] = predictions.corr(features[col])
    return pd.Series(exposures).sort_values(key=abs, ascending=False)


def score_by_era(
    predictions: pd.Series,
    targets: pd.Series,
    eras: pd.Series,
) -> pd.Series:
    """
    Calculate Numerai correlation per era.

    Args:
        predictions: Model predictions
        targets: True target values
        eras: Era labels for each row

    Returns:
        Series of correlations indexed by era
    """
    df = pd.DataFrame({
        "prediction": predictions,
        "target": targets,
        "era": eras,
    })

    scores = df.groupby("era").apply(
        lambda x: numerai_corr(x["prediction"], x["target"])
    )
    return scores


def calculate_mmc(
    predictions: pd.Series,
    targets: pd.Series,
    meta_model: pd.Series,
) -> float:
    """
    Calculate Meta Model Contribution (MMC).

    MMC measures how much your predictions contribute uniquely
    to the meta model, after accounting for the meta model's predictions.

    Args:
        predictions: Your model predictions
        targets: True target values
        meta_model: Meta model predictions

    Returns:
        MMC score
    """
    # Neutralize predictions to meta model
    neutralized = neutralize(
        predictions,
        meta_model.to_frame(),
        proportion=1.0,
    )

    # Calculate correlation of neutralized predictions with target
    return numerai_corr(neutralized, targets)
