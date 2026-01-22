"""Tests for model implementations."""

import numpy as np
import pandas as pd
import pytest

from src.models.base import BaseModel
from src.models.tree import LightGBMModel


def test_lightgbm_fit_predict():
    """Test basic LightGBM fit and predict."""
    np.random.seed(42)
    n = 1000
    n_features = 10

    X = pd.DataFrame(
        np.random.randn(n, n_features),
        columns=[f"f{i}" for i in range(n_features)]
    )
    y = pd.Series(np.random.randn(n))

    model = LightGBMModel(
        n_estimators=10,
        max_depth=3,
        verbosity=-1,
    )

    model.fit(X, y)
    assert model.is_fitted

    preds = model.predict(X)
    assert len(preds) == n
    assert not np.isnan(preds).any()


def test_lightgbm_predict_proba():
    """Test that predict_proba returns normalized values."""
    np.random.seed(42)
    n = 100
    n_features = 5

    X = pd.DataFrame(
        np.random.randn(n, n_features),
        columns=[f"f{i}" for i in range(n_features)]
    )
    y = pd.Series(np.random.randn(n))

    model = LightGBMModel(n_estimators=10, max_depth=3, verbosity=-1)
    model.fit(X, y)

    proba = model.predict_proba(X)

    assert proba.min() >= 0
    assert proba.max() <= 1
    assert abs(proba.mean() - 0.5) < 0.1  # Should be roughly centered


def test_lightgbm_save_load(tmp_path):
    """Test model serialization."""
    np.random.seed(42)
    n = 100
    n_features = 5

    X = pd.DataFrame(
        np.random.randn(n, n_features),
        columns=[f"f{i}" for i in range(n_features)]
    )
    y = pd.Series(np.random.randn(n))

    model = LightGBMModel(n_estimators=10, max_depth=3, verbosity=-1)
    model.fit(X, y)

    # Save
    model_path = tmp_path / "model.pkl"
    model.save(model_path)

    # Load
    loaded = BaseModel.load(model_path)

    # Compare predictions
    original_preds = model.predict(X)
    loaded_preds = loaded.predict(X)

    np.testing.assert_array_almost_equal(original_preds, loaded_preds)


def test_lightgbm_feature_importance():
    """Test feature importance extraction."""
    np.random.seed(42)
    n = 1000
    n_features = 10

    # Create data where first feature is most predictive
    X = pd.DataFrame(
        np.random.randn(n, n_features),
        columns=[f"f{i}" for i in range(n_features)]
    )
    y = X["f0"] * 0.8 + np.random.randn(n) * 0.2

    model = LightGBMModel(n_estimators=100, max_depth=5, verbosity=-1)
    model.fit(X, y)

    importance = model.get_feature_importance()

    assert len(importance) == n_features
    # f0 should be most important
    assert importance.index[0] == "f0"
