"""Base protocol and result container for parameter estimators."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from nfisac.config import Target


@dataclass
class EstResult:
    """Result returned by an estimator.

    Attributes
    ----------
    targets : list[Target]
        Estimated targets with (r, theta, beta).
    runtime_s : float
        Execution time in seconds.
    extra : dict[str, Any]
        Additional diagnostics, spectra, intermediate outputs.
    """

    targets: list[Target]
    runtime_s: float
    extra: dict[str, Any] = field(default_factory=dict)


class Estimator(Protocol):
    """Protocol for target location estimators."""

    name: str

    def fit(self, Y: np.ndarray, K: int | None = None, X: np.ndarray | None = None) -> EstResult:
        """Estimate parameters from received signal array Y.

        Parameters
        ----------
        Y : np.ndarray
            Received signal matrix of shape (N, T).
        K : int or None, optional
            Number of targets. If None, the algorithm should estimate K (e.g. via MDL).
        X : np.ndarray or None, optional
            Known transmit waveform (N, T).  Ignored by blind estimators (B0/B1/B2);
            required by known-waveform estimators (P1).

        Returns
        -------
        EstResult
        """
        ...


def targets_from_uw(u: np.ndarray, w: np.ndarray) -> list[Target]:
    """Build Target list from normalized coordinates (beta unknown -> NaN)."""
    u = np.clip(np.asarray(u, dtype=np.float64), -1.0, 1.0)
    w = np.asarray(w, dtype=np.float64)
    with np.errstate(divide="ignore"):
        r = np.where(np.isfinite(w), 1.0 / w, np.nan)
    return [
        Target(r=float(ri), theta=float(np.arccos(ui)), beta=complex(np.nan, 0.0))
        for ui, ri in zip(u, r, strict=True)
    ]


def sample_covariance(Y: np.ndarray, loading: float = 0.0) -> np.ndarray:
    """R_hat = Y Y^H / T (+ loading * tr(R)/N * I).  Warns if T < N and loading == 0."""
    N, T = Y.shape
    R = (Y @ Y.conj().T) / T
    if T < N and loading == 0.0:
        import warnings

        warnings.warn(f"T={T} < N={N}: sample covariance is rank deficient", stacklevel=2)
    if loading > 0.0:
        R = R + loading * float(np.real(np.trace(R))) / N * np.eye(N)
    return R


def ls_channel(Y: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Least-squares round-trip channel G_hat = Y X^H (X X^H)^{-1} = sum_k beta_k a_k a_k^T + noise.

    Requires rank(X X^H) = N (so T >= N).  The column space of G_hat is span(A) whatever the
    reflection coefficients, so subspace methods on G_hat G_hat^H do not depend on the rank
    of R_x beyond invertibility.
    """
    N, T = X.shape
    if T < N:
        raise ValueError(f"ls_channel requires T >= N (T={T}, N={N})")
    Rxx = X @ X.conj().T
    return np.linalg.solve(Rxx.T, (Y @ X.conj().T).T).T
