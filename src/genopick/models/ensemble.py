"""Tree-ensemble models for genomic selection."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from genopick.models.base import GSModel


class RFModel(GSModel):
    """Random forest regression on raw marker dosages."""

    name = "Random Forest"
    abbreviation = "RF"

    def __init__(self, n_estimators: int = 500, random_state: int = 42, n_jobs: int = -1, **kwargs):
        # n_jobs=-1 grows trees on all CPU cores. Each tree is seeded from
        # random_state, so fitting stays deterministic.
        self._model = RandomForestRegressor(
            n_estimators=n_estimators, random_state=random_state, n_jobs=n_jobs, **kwargs
        )

    def fit(self, X_train, y_train):
        self._model.fit(np.asarray(X_train, dtype=float), np.asarray(y_train, dtype=float))
        return self

    def predict(self, X_test) -> np.ndarray:
        # Parallel prediction sums the trees' outputs in thread-completion
        # order, which changes the last bits from run to run. Predict on one
        # thread so a fixed seed gives bit-identical results; it is cheap
        # next to fitting.
        n_jobs = self._model.n_jobs
        self._model.set_params(n_jobs=1)
        try:
            return self._model.predict(np.asarray(X_test, dtype=float))
        finally:
            self._model.set_params(n_jobs=n_jobs)

    def get_params(self) -> dict:
        return self._model.get_params()


try:
    from xgboost import XGBRegressor

    HAS_XGBOOST = True
except Exception:  # ImportError, or OSError etc. from a missing native library (e.g. libomp)
    HAS_XGBOOST = False


class XGBoostModel(GSModel):
    """Gradient-boosted trees via XGBoost. Requires the optional 'full' extra."""

    name = "XGBoost"
    abbreviation = "XGB"

    def __init__(self, **kwargs):
        if not HAS_XGBOOST:
            raise ImportError("xgboost is not installed. Install with 'pip install genopick[full]'.")
        self._model = XGBRegressor(**kwargs)

    def fit(self, X_train, y_train):
        self._model.fit(np.asarray(X_train, dtype=float), np.asarray(y_train, dtype=float))
        return self

    def predict(self, X_test) -> np.ndarray:
        return self._model.predict(np.asarray(X_test, dtype=float))

    def get_params(self) -> dict:
        return self._model.get_params()


try:
    from lightgbm import LGBMRegressor

    HAS_LIGHTGBM = True
except Exception:  # ImportError, or OSError etc. from a missing native library (e.g. libomp)
    HAS_LIGHTGBM = False


class LightGBMModel(GSModel):
    """Gradient-boosted trees via LightGBM. Requires the optional 'full' extra."""

    name = "LightGBM"
    abbreviation = "LGBM"

    def __init__(self, **kwargs):
        if not HAS_LIGHTGBM:
            raise ImportError(
                "lightgbm is not installed. Install with 'pip install genopick[full]'."
            )
        self._model = LGBMRegressor(**kwargs)

    def fit(self, X_train, y_train):
        self._model.fit(np.asarray(X_train, dtype=float), np.asarray(y_train, dtype=float))
        return self

    def predict(self, X_test) -> np.ndarray:
        return self._model.predict(np.asarray(X_test, dtype=float))

    def get_params(self) -> dict:
        return self._model.get_params()
