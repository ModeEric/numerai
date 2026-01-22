"""Tree-based model implementations."""

from typing import Any

import numpy as np
import pandas as pd

from src.models.base import BaseModel


class LightGBMModel(BaseModel):
    """LightGBM gradient boosting model."""

    # Default parameters optimized for Numerai
    DEFAULT_PARAMS = {
        "n_estimators": 2000,
        "learning_rate": 0.01,
        "max_depth": 5,
        "num_leaves": 31,
        "colsample_bytree": 0.1,
        "subsample": 0.8,
        "subsample_freq": 1,
        "reg_alpha": 0.1,
        "reg_lambda": 0.1,
        "min_child_samples": 100,
        "objective": "regression",
        "metric": "mse",
        "verbosity": -1,
        "n_jobs": -1,
        "random_state": 42,
    }

    # Higher capacity configuration for H100
    H100_PARAMS = {
        "n_estimators": 20000,
        "learning_rate": 0.001,
        "max_depth": 6,
        "num_leaves": 64,
        "colsample_bytree": 0.1,
        "subsample": 0.8,
        "subsample_freq": 1,
        "reg_alpha": 0.05,
        "reg_lambda": 0.05,
        "min_child_samples": 500,
        "objective": "regression",
        "metric": "mse",
        "verbosity": -1,
        "n_jobs": -1,
        "random_state": 42,
        "device": "gpu",
    }

    def __init__(self, preset: str = "default", **params):
        """
        Initialize LightGBM model.

        Args:
            preset: "default", "h100", or "custom"
            **params: Override parameters
        """
        if preset == "h100":
            base_params = self.H100_PARAMS.copy()
        else:
            base_params = self.DEFAULT_PARAMS.copy()

        base_params.update(params)
        super().__init__(**base_params)

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        eval_set: list[tuple] | None = None,
        early_stopping_rounds: int | None = 100,
        **kwargs,
    ) -> "LightGBMModel":
        """Fit LightGBM model."""
        import lightgbm as lgb

        # Prepare callbacks
        callbacks = []
        if early_stopping_rounds and eval_set:
            callbacks.append(lgb.early_stopping(early_stopping_rounds, verbose=False))
            callbacks.append(lgb.log_evaluation(period=500))

        self.model = lgb.LGBMRegressor(**self.params)

        fit_params = {"callbacks": callbacks} if callbacks else {}
        if eval_set:
            fit_params["eval_set"] = eval_set

        self.model.fit(X, y, **fit_params, **kwargs)
        self.is_fitted = True

        return self

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Generate predictions."""
        if not self.is_fitted:
            raise ValueError("Model not fitted")
        return self.model.predict(X)

    def get_feature_importance(self, importance_type: str = "gain") -> pd.Series:
        """Get feature importance scores."""
        if not self.is_fitted:
            raise ValueError("Model not fitted")

        importance = self.model.booster_.feature_importance(importance_type=importance_type)
        feature_names = self.model.booster_.feature_name()

        return pd.Series(importance, index=feature_names).sort_values(ascending=False)


class XGBoostModel(BaseModel):
    """XGBoost gradient boosting model."""

    DEFAULT_PARAMS = {
        "n_estimators": 2000,
        "learning_rate": 0.01,
        "max_depth": 5,
        "colsample_bytree": 0.1,
        "subsample": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 0.1,
        "min_child_weight": 100,
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "verbosity": 0,
        "n_jobs": -1,
        "random_state": 42,
    }

    H100_PARAMS = {
        "n_estimators": 20000,
        "learning_rate": 0.001,
        "max_depth": 6,
        "colsample_bytree": 0.1,
        "subsample": 0.8,
        "reg_alpha": 0.05,
        "reg_lambda": 0.05,
        "min_child_weight": 500,
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "verbosity": 0,
        "n_jobs": -1,
        "random_state": 42,
        "tree_method": "hist",
        "device": "cuda",
    }

    def __init__(self, preset: str = "default", **params):
        if preset == "h100":
            base_params = self.H100_PARAMS.copy()
        else:
            base_params = self.DEFAULT_PARAMS.copy()

        base_params.update(params)
        super().__init__(**base_params)

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        eval_set: list[tuple] | None = None,
        early_stopping_rounds: int | None = 100,
        **kwargs,
    ) -> "XGBoostModel":
        """Fit XGBoost model."""
        import xgboost as xgb

        self.model = xgb.XGBRegressor(**self.params)

        fit_params = {}
        if early_stopping_rounds:
            fit_params["early_stopping_rounds"] = early_stopping_rounds
        if eval_set:
            fit_params["eval_set"] = eval_set
            fit_params["verbose"] = 500

        self.model.fit(X, y, **fit_params, **kwargs)
        self.is_fitted = True

        return self

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Model not fitted")
        return self.model.predict(X)

    def get_feature_importance(self, importance_type: str = "gain") -> pd.Series:
        if not self.is_fitted:
            raise ValueError("Model not fitted")

        importance = self.model.get_booster().get_score(importance_type=importance_type)
        return pd.Series(importance).sort_values(ascending=False)


class CatBoostModel(BaseModel):
    """CatBoost gradient boosting model."""

    DEFAULT_PARAMS = {
        "iterations": 2000,
        "learning_rate": 0.01,
        "depth": 5,
        "l2_leaf_reg": 3.0,
        "rsm": 0.1,  # colsample equivalent
        "subsample": 0.8,
        "random_seed": 42,
        "verbose": False,
        "thread_count": -1,
    }

    H100_PARAMS = {
        "iterations": 20000,
        "learning_rate": 0.001,
        "depth": 6,
        "l2_leaf_reg": 1.0,
        "rsm": 0.1,
        "subsample": 0.8,
        "random_seed": 42,
        "verbose": 500,
        "thread_count": -1,
        "task_type": "GPU",
    }

    def __init__(self, preset: str = "default", **params):
        if preset == "h100":
            base_params = self.H100_PARAMS.copy()
        else:
            base_params = self.DEFAULT_PARAMS.copy()

        base_params.update(params)
        super().__init__(**base_params)

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        eval_set: list[tuple] | None = None,
        early_stopping_rounds: int | None = 100,
        **kwargs,
    ) -> "CatBoostModel":
        """Fit CatBoost model."""
        from catboost import CatBoostRegressor

        self.model = CatBoostRegressor(**self.params)

        fit_params = {}
        if early_stopping_rounds:
            fit_params["early_stopping_rounds"] = early_stopping_rounds
        if eval_set:
            fit_params["eval_set"] = eval_set

        self.model.fit(X, y, **fit_params, **kwargs)
        self.is_fitted = True

        return self

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Model not fitted")
        return self.model.predict(X)

    def get_feature_importance(self) -> pd.Series:
        if not self.is_fitted:
            raise ValueError("Model not fitted")

        importance = self.model.get_feature_importance()
        feature_names = self.model.feature_names_

        return pd.Series(importance, index=feature_names).sort_values(ascending=False)
