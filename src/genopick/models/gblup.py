"""GBLUP: genomic best linear unbiased prediction via a genomic-relationship kernel."""

from __future__ import annotations

import numpy as np

from genopick.models._reml import blup_weights, reml_variance_ratio
from genopick.models.base import GSModel


class GBLUP(GSModel):
    """BLUP of genomic values with the genomic relationship matrix G = ZZ'/p.

    The shrinkage parameter alpha = s_e / s_g is estimated by REML on each
    training fold. Pass a number for ``alpha`` to fix it instead.
    """

    name = "GBLUP"
    abbreviation = "GBLUP"

    def __init__(self, alpha: float | None = None):
        self.alpha = alpha
        self._alpha_fitted = None
        self._h2 = None
        self._Z_train = None
        self._marker_means = None
        self._n_markers = None
        self._mu = None
        self._weights = None

    def _relationship(self, Z_a: np.ndarray, Z_b: np.ndarray) -> np.ndarray:
        return (Z_a @ Z_b.T) / self._n_markers

    def fit(self, X_train, y_train):
        X_train = np.asarray(X_train, dtype=float)
        y_train = np.asarray(y_train, dtype=float)

        self._marker_means = X_train.mean(axis=0)
        self._n_markers = X_train.shape[1]
        self._Z_train = X_train - self._marker_means
        G_train = self._relationship(self._Z_train, self._Z_train)

        if self.alpha is None:
            reml = reml_variance_ratio(G_train, y_train)
            self._alpha_fitted, self._h2 = reml.delta, reml.h2
        else:
            self._alpha_fitted, self._h2 = float(self.alpha), None

        self._mu, self._weights = blup_weights(G_train, y_train, self._alpha_fitted)
        return self

    def predict(self, X_test) -> np.ndarray:
        Z_test = np.asarray(X_test, dtype=float) - self._marker_means
        return self._mu + self._relationship(Z_test, self._Z_train) @ self._weights

    def get_params(self) -> dict:
        return {"alpha": self._alpha_fitted, "h2": self._h2, "alpha_fixed": self.alpha}
