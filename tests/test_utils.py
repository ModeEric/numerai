"""Tests for utility functions."""

import numpy as np
import pandas as pd
import pytest

from src.utils.numerai import numerai_corr, neutralize, get_feature_exposures


def test_numerai_corr_perfect():
    """Test correlation with identical rankings."""
    preds = pd.Series([0.1, 0.2, 0.3, 0.4, 0.5])
    targets = pd.Series([1, 2, 3, 4, 5])

    corr = numerai_corr(preds, targets)
    assert corr > 0.99


def test_numerai_corr_inverse():
    """Test correlation with inverse rankings."""
    preds = pd.Series([0.5, 0.4, 0.3, 0.2, 0.1])
    targets = pd.Series([1, 2, 3, 4, 5])

    corr = numerai_corr(preds, targets)
    assert corr < -0.99


def test_numerai_corr_random():
    """Test correlation with random data."""
    np.random.seed(42)
    preds = pd.Series(np.random.random(1000))
    targets = pd.Series(np.random.random(1000))

    corr = numerai_corr(preds, targets)
    assert -0.2 < corr < 0.2  # Should be close to zero


def test_neutralize_reduces_exposure():
    """Test that neutralization reduces feature exposure."""
    np.random.seed(42)
    n = 1000

    # Create correlated predictions
    feature = np.random.randn(n)
    predictions = pd.Series(feature * 0.5 + np.random.randn(n) * 0.5)
    features = pd.DataFrame({"f1": feature})

    # Get exposure before
    exposure_before = predictions.corr(features["f1"])

    # Neutralize
    neutralized = neutralize(predictions, features, proportion=1.0)

    # Get exposure after
    exposure_after = neutralized.corr(features["f1"])

    assert abs(exposure_after) < abs(exposure_before)


def test_get_feature_exposures():
    """Test feature exposure calculation."""
    np.random.seed(42)
    n = 100

    predictions = pd.Series(np.random.randn(n))
    features = pd.DataFrame({
        "f1": np.random.randn(n),
        "f2": np.random.randn(n),
        "f3": predictions * 0.8 + np.random.randn(n) * 0.2,  # High exposure
    })

    exposures = get_feature_exposures(predictions, features)

    # f3 should have highest exposure
    assert exposures.index[0] == "f3"
    assert abs(exposures["f3"]) > 0.5
