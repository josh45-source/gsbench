"""Bayesian regression models for genomic selection."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import ARDRegression

from genopick.models._reml import blup_weights, reml_variance_ratio
from genopick.models.base import GSModel


class BayesianRidge(GSModel):
    """Bayesian ridge regression (RR-BLUP) on marker dosages.

    Marker effects have a Gaussian prior b ~ N(0, s_b * I); the variance
    ratio alpha = s_e / s_b is estimated by REML on each training fold and
    predictions use the posterior mean of b. This is the marker-effect form
    of GBLUP, so the two give the same predictions; BRR also exposes the
    estimated marker effects as ``coef_``.

    scikit-learn's ``BayesianRidge`` is not used: it maximizes the plain
    (non-restricted) marginal likelihood, which for more markers than samples
    often converges to a degenerate solution with almost no shrinkage, so
    the model interpolates the training data.
    """

    name = "Bayesian Ridge Regression"
    abbreviation = "BRR"

    def __init__(self, alpha: float | None = None):
        self.alpha = alpha
        self._alpha_fitted = None
        self._marker_means = None
        self._mu = None
        self.coef_ = None

    def fit(self, X_train, y_train):
        X_train = np.asarray(X_train, dtype=float)
        y_train = np.asarray(y_train, dtype=float)
        self._marker_means = X_train.mean(axis=0)
        Z = X_train - self._marker_means
        K = Z @ Z.T

        if self.alpha is None:
            self._alpha_fitted = reml_variance_ratio(K, y_train).delta
        else:
            self._alpha_fitted = float(self.alpha)

        self._mu, weights = blup_weights(K, y_train, self._alpha_fitted)
        self.coef_ = Z.T @ weights  # posterior mean of the marker effects
        return self

    def predict(self, X_test) -> np.ndarray:
        Z_test = np.asarray(X_test, dtype=float) - self._marker_means
        return self._mu + Z_test @ self.coef_

    def get_params(self) -> dict:
        return {"alpha": self._alpha_fitted, "alpha_fixed": self.alpha}


class BayesLasso(GSModel):
    """Sparse Bayesian regression via automatic relevance determination (ARD).

    Wraps ``sklearn.linear_model.ARDRegression``: each marker gets its own
    precision hyperparameter, which shrinks most effects towards zero. This
    is not a Bayesian LASSO; the ``BL`` abbreviation is kept for CLI
    compatibility.
    """

    name = "Bayesian ARD (sparse)"
    abbreviation = "BL"

    def __init__(self, **kwargs):
        self._model = ARDRegression(**kwargs)

    def fit(self, X_train, y_train):
        self._model.fit(np.asarray(X_train, dtype=float), np.asarray(y_train, dtype=float))
        return self

    def predict(self, X_test) -> np.ndarray:
        return self._model.predict(np.asarray(X_test, dtype=float))

    def get_params(self) -> dict:
        return self._model.get_params()
