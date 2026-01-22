"""Base model interface."""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import cloudpickle
import numpy as np
import pandas as pd


class BaseModel(ABC):
    """Abstract base class for all models."""

    def __init__(self, **params):
        """Initialize with hyperparameters."""
        self.params = params
        self.model = None
        self.is_fitted = False

    @abstractmethod
    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        **kwargs,
    ) -> "BaseModel":
        """
        Fit the model.

        Args:
            X: Feature matrix
            y: Target values
            **kwargs: Additional arguments (e.g., eval_set)

        Returns:
            self
        """
        pass

    @abstractmethod
    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """
        Generate predictions.

        Args:
            X: Feature matrix

        Returns:
            Predictions array
        """
        pass

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """
        Generate probability predictions (for ranking).

        Default implementation normalizes predictions to [0, 1].
        """
        preds = self.predict(X)
        return self._normalize_predictions(preds)

    def _normalize_predictions(self, preds: np.ndarray) -> np.ndarray:
        """Normalize predictions to [0, 1] range using ranking."""
        # Rank-based normalization
        ranks = pd.Series(preds).rank(pct=True, method="average")
        return ranks.values

    def get_params(self) -> dict[str, Any]:
        """Get model parameters."""
        return self.params.copy()

    def set_params(self, **params) -> "BaseModel":
        """Set model parameters."""
        self.params.update(params)
        return self

    def save(self, path: str | Path) -> None:
        """Save model to disk."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, "wb") as f:
            cloudpickle.dump(self, f)

    @classmethod
    def load(cls, path: str | Path) -> "BaseModel":
        """Load model from disk."""
        with open(path, "rb") as f:
            return cloudpickle.load(f)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.params})"
