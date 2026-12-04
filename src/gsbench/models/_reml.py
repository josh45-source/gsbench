"""REML variance-component estimation and BLUP for kernel models.

Model, for a training fold of n samples:

    y = 1*mu + g + e,    g ~ N(0, s_g * K),    e ~ N(0, s_e * I)

The variance ratio delta = s_e / s_g sets the amount of shrinkage. It is
estimated by restricted maximum likelihood (REML) on the training fold
only, using the spectral approach of Kang et al. (2008, EMMA): project out
the intercept, eigendecompose the projected kernel once, then maximize the
one-dimensional profile likelihood over log(delta).

REML (unlike plain maximum likelihood) removes the intercept direction
before maximizing. Without that step the likelihood of a centered,
high-dimensional problem has a spurious maximum where s_e -> 0 and the model
interpolates the training data.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar

# Search range for delta, relative to the mean eigenvalue of the projected
# kernel (so it is independent of how K is scaled).
_LOG_DELTA_RANGE = (np.log(1e-5), np.log(1e5))


@dataclass
class REMLFit:
    delta: float  # s_e / s_g
    var_g: float
    var_e: float
    log_likelihood: float  # REML log-likelihood (up to a constant)
    kernel_scale: float  # average genetic variance per unit s_g (mean projected eigenvalue)

    @property
    def h2(self) -> float:
        """Proportion of phenotypic variance explained by g: s_g*k / (s_g*k + s_e)."""
        return 1.0 / (1.0 + self.delta / self.kernel_scale)


def _intercept_complement(n: int) -> np.ndarray:
    """Orthonormal basis (n x n-1) of the space orthogonal to the all-ones vector."""
    q, _ = np.linalg.qr(np.ones((n, 1)), mode="complete")
    return q[:, 1:]


def _spectrum(K: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Eigenvalues of the intercept-projected kernel and squared projected phenotypes."""
    K = np.asarray(K, dtype=float)
    y = np.asarray(y, dtype=float)
    n = y.shape[0]
    if n < 3:
        raise ValueError("REML needs at least 3 training samples.")
    Q = _intercept_complement(n)
    xi, U = np.linalg.eigh(Q.T @ K @ Q)
    eta_sq = (U.T @ (Q.T @ y)) ** 2
    return np.clip(xi, 0.0, None), eta_sq


def _neg_log_lik(xi: np.ndarray, eta_sq: np.ndarray, delta: float) -> float:
    """Negative profile REML log-likelihood (up to a constant) at variance ratio delta."""
    return 0.5 * (len(xi) * np.log(np.sum(eta_sq / (xi + delta))) + np.sum(np.log(xi + delta)))


def reml_log_likelihood(K: np.ndarray, y: np.ndarray, delta: float) -> float:
    """Profile REML log-likelihood (up to a constant) of kernel K at a fixed delta."""
    xi, eta_sq = _spectrum(K, y)
    return -float(_neg_log_lik(xi, eta_sq, delta))


def reml_variance_ratio(K: np.ndarray, y: np.ndarray) -> REMLFit:
    """Estimate delta = s_e / s_g by REML for y = 1*mu + g + e, g ~ N(0, s_g*K)."""
    xi, eta_sq = _spectrum(K, y)
    dof = len(xi)

    scale = xi.mean() if xi.mean() > 0 else 1.0
    if eta_sq.sum() <= 0:
        # Constant phenotype: no genetic signal, shrink fully.
        delta = scale * np.exp(_LOG_DELTA_RANGE[1])
        return REMLFit(delta=delta, var_g=0.0, var_e=0.0, log_likelihood=0.0, kernel_scale=scale)

    def neg_log_lik(log_rel_delta: float) -> float:
        return _neg_log_lik(xi, eta_sq, scale * np.exp(log_rel_delta))

    # Coarse grid to find the right basin, then refine within it.
    grid = np.linspace(*_LOG_DELTA_RANGE, 61)
    values = np.array([neg_log_lik(t) for t in grid])
    best = int(np.argmin(values))
    lo = grid[max(best - 1, 0)]
    hi = grid[min(best + 1, len(grid) - 1)]
    opt = minimize_scalar(neg_log_lik, bounds=(lo, hi), method="bounded")
    log_rel_delta = opt.x if opt.fun <= values[best] else grid[best]

    delta = scale * float(np.exp(log_rel_delta))
    var_g = float(np.sum(eta_sq / (xi + delta)) / dof)
    return REMLFit(
        delta=delta,
        var_g=var_g,
        var_e=delta * var_g,
        log_likelihood=-float(neg_log_lik(log_rel_delta)),
        kernel_scale=float(scale),
    )


def blup_weights(K: np.ndarray, y: np.ndarray, delta: float) -> tuple[float, np.ndarray]:
    """GLS intercept mu and weights a = V^-1 (y - mu), with V = K + delta*I.

    Predictions for new samples are mu + K_new_train @ a.
    """
    K = np.asarray(K, dtype=float)
    y = np.asarray(y, dtype=float)
    n = y.shape[0]
    V = K + delta * np.eye(n)
    solved = np.linalg.solve(V, np.column_stack([y, np.ones(n)]))
    v_inv_y, v_inv_1 = solved[:, 0], solved[:, 1]
    mu = float(v_inv_y.sum() / v_inv_1.sum())
    weights = v_inv_y - mu * v_inv_1
    return mu, weights
