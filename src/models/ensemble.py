"""Ensemble model implementations."""

from typing import Any

import numpy as np
import pandas as pd

from src.models.base import BaseModel


class EnsembleModel(BaseModel):
    """
    Ensemble of multiple models with weighted averaging.

    Supports equal weighting or custom weights based on validation performance.
    """

    def __init__(
        self,
        models: list[BaseModel],
        weights: list[float] | None = None,
        normalize: bool = True,
    ):
        """
        Initialize ensemble.

        Args:
            models: List of model instances
            weights: Weights for each model (default: equal)
            normalize: Whether to normalize predictions
        """
        super().__init__()
        self.models = models
        self.weights = weights or [1.0 / len(models)] * len(models)
        self.normalize = normalize

        if len(self.models) != len(self.weights):
            raise ValueError("Number of models must match number of weights")

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        **kwargs,
    ) -> "EnsembleModel":
        """Fit all models in the ensemble."""
        for i, model in enumerate(self.models):
            print(f"Training model {i + 1}/{len(self.models)}: {model.__class__.__name__}")
            model.fit(X, y, **kwargs)

        self.is_fitted = True
        return self

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Generate weighted average predictions."""
        if not self.is_fitted:
            raise ValueError("Ensemble not fitted")

        predictions = []
        for model, weight in zip(self.models, self.weights):
            if self.normalize:
                pred = model.predict_proba(X)
            else:
                pred = model.predict(X)
            predictions.append(pred * weight)

        combined = np.sum(predictions, axis=0)

        if self.normalize:
            # Rank normalize the final predictions
            combined = pd.Series(combined).rank(pct=True, method="average").values

        return combined

    def set_weights(self, weights: list[float]) -> None:
        """Update ensemble weights."""
        if len(weights) != len(self.models):
            raise ValueError("Number of weights must match number of models")
        self.weights = weights

    def optimize_weights(
        self,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        metric_fn: callable,
    ) -> list[float]:
        """
        Optimize ensemble weights using validation data.

        Uses simple grid search over weight combinations.

        Args:
            X_val: Validation features
            y_val: Validation targets
            metric_fn: Function(predictions, targets) -> score

        Returns:
            Optimized weights
        """
        from itertools import product

        # Get individual predictions
        individual_preds = []
        for model in self.models:
            individual_preds.append(model.predict_proba(X_val))

        # Grid search
        weight_options = [0.0, 0.25, 0.5, 0.75, 1.0]
        best_score = float("-inf")
        best_weights = self.weights

        for weights in product(weight_options, repeat=len(self.models)):
            if sum(weights) == 0:
                continue

            # Normalize weights
            norm_weights = [w / sum(weights) for w in weights]

            # Compute weighted prediction
            combined = sum(
                pred * w for pred, w in zip(individual_preds, norm_weights)
            )
            combined = pd.Series(combined).rank(pct=True, method="average").values

            score = metric_fn(combined, y_val)

            if score > best_score:
                best_score = score
                best_weights = norm_weights

        self.weights = best_weights
        return best_weights


class TargetEnsemble(BaseModel):
    """
    Ensemble trained on multiple targets.

    Each model is trained on a different target (e.g., main target,
    Ender 20D, Jasper 60D), then predictions are combined.
    """

    def __init__(
        self,
        model_class: type[BaseModel],
        targets: list[str],
        model_params: dict[str, Any] | None = None,
        weights: list[float] | None = None,
    ):
        """
        Initialize target ensemble.

        Args:
            model_class: Model class to instantiate for each target
            targets: Target column names to train on
            model_params: Parameters for model initialization
            weights: Weights for each target model
        """
        super().__init__()
        self.model_class = model_class
        self.targets = targets
        self.model_params = model_params or {}
        self.weights = weights or [1.0 / len(targets)] * len(targets)
        self.models: dict[str, BaseModel] = {}

    def fit(
        self,
        X: pd.DataFrame,
        data: pd.DataFrame,  # Full dataframe with all target columns
        **kwargs,
    ) -> "TargetEnsemble":
        """
        Fit a model for each target.

        Args:
            X: Feature matrix
            data: Full dataframe containing target columns
            **kwargs: Additional fit arguments
        """
        for target in self.targets:
            if target not in data.columns:
                raise ValueError(f"Target '{target}' not found in data")

            print(f"Training model for target: {target}")
            model = self.model_class(**self.model_params)

            y = data[target]
            valid_mask = y.notna()

            model.fit(X[valid_mask], y[valid_mask], **kwargs)
            self.models[target] = model

        self.is_fitted = True
        return self

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Generate weighted average predictions across targets."""
        if not self.is_fitted:
            raise ValueError("Target ensemble not fitted")

        predictions = []
        for target, weight in zip(self.targets, self.weights):
            model = self.models[target]
            pred = model.predict_proba(X)
            predictions.append(pred * weight)

        combined = np.sum(predictions, axis=0)
        return pd.Series(combined).rank(pct=True, method="average").values

    def get_individual_predictions(
        self,
        X: pd.DataFrame | np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Get predictions from each target model."""
        if not self.is_fitted:
            raise ValueError("Target ensemble not fitted")

        return {
            target: model.predict_proba(X)
            for target, model in self.models.items()
        }
