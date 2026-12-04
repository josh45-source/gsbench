"""RKHS regression using a Gaussian (RBF) kernel, with REML-estimated shrinkage."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import pairwise_distances

from genopick.models._reml import blup_weights, reml_log_likelihood, reml_variance_ratio
from genopick.models.base import GSModel

# Multipliers applied to the median-heuristic gamma (see _median_heuristic_gamma)
# to build the bandwidth search grid. A fixed absolute grid like
# [0.001, 0.01, 0.1, 1.0] only works for low-dimensional data: with thousands
# of markers, squared distances are large enough that all but the smallest of
# those values collapse the RBF kernel to (near) the identity matrix, leaving
# no similarity structure to generalize from.
_GAMMA_MULTIPLIERS = [0.1, 0.25, 0.5, 1.0, 2.0, 5.0]


def _median_heuristic_gamma(X: np.ndarray) -> float:
    """Data-adaptive RBF bandwidth: gamma = 1 / median(pairwise squared distance)."""
    sq_dists = pairwise_distances(X, metric="sqeuclidean")
    upper = sq_dists[np.triu_indices_from(sq_dists, k=1)]
    upper = upper[upper > 0]
    median_sq_dist = np.median(upper) if upper.size else 1.0
    return 1.0 / median_sq_dist


class RKHS(GSModel):
    """Kernel BLUP with an RBF kernel K = exp(-gamma * ||x - x'||^2).

    For each candidate gamma, the shrinkage alpha = s_e / s_g is estimated by
    REML on the training fold; the (gamma, alpha) pair with the highest REML
    likelihood is used. Pass ``alpha`` to fix the shrinkage, and
    ``gamma_values`` to search a specific bandwidth grid.
    """

    name = "RKHS (Gaussian Kernel)"
    abbreviation = "RKHS"

    def __init__(self, alpha: float | None = None, gamma_values=None):
        self.alpha = alpha
        # None means "derive a data-adaptive grid at fit time".
        self.gamma_values = list(gamma_values) if gamma_values is not None else None
        self._best_gamma = None
        self._alpha_fitted = None
        self._X_train = None
        self._mu = None
        self._weights = None

    @staticmethod
    def _kernel(A: np.ndarray, B: np.ndarray, gamma: float) -> np.ndarray:
        return np.exp(-gamma * pairwise_distances(A, B, metric="sqeuclidean"))

    def fit(self, X_train, y_train):
        X_train = np.asarray(X_train, dtype=float)
        y_train = np.asarray(y_train, dtype=float)

        if self.gamma_values is not None:
            gamma_grid = self.gamma_values
        else:
            base_gamma = _median_heuristic_gamma(X_train)
            gamma_grid = [base_gamma * m for m in _GAMMA_MULTIPLIERS]

        sq_dists = pairwise_distances(X_train, metric="sqeuclidean")
        best = None
        for gamma in gamma_grid:
            K = np.exp(-gamma * sq_dists)
            if self.alpha is None:
                reml = reml_variance_ratio(K, y_train)
                score, alpha = reml.log_likelihood, reml.delta
            else:
                # With alpha fixed, still choose gamma by REML likelihood at that alpha.
                score, alpha = reml_log_likelihood(K, y_train, self.alpha), self.alpha
            if best is None or score > best[0]:
                best = (score, gamma, alpha, K)

        _, self._best_gamma, self._alpha_fitted, K_best = best
        self._X_train = X_train
        self._mu, self._weights = blup_weights(K_best, y_train, self._alpha_fitted)
        return self

    def predict(self, X_test) -> np.ndarray:
        K_test = self._kernel(np.asarray(X_test, dtype=float), self._X_train, self._best_gamma)
        return self._mu + K_test @ self._weights

    def get_params(self) -> dict:
        return {"alpha": self._alpha_fitted, "gamma": self._best_gamma, "alpha_fixed": self.alpha}
