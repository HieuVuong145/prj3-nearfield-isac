"""Number of targets from the known-waveform DML cost (BIC on the residual energy).

For k = 0..K_max the k-target model is fitted by P1 (AP-DML + off-grid refinement), which gives
the residual energy  res_k = ||Y||^2 - g_k.  With unknown noise power the criterion is

    BIC(k) = N T ln(res_k) + 0.5 * 4 k * ln(2 N T),

(4 real parameters per target: u, w, Re beta, Im beta; 2NT real samples) and K_hat = argmin.
A target is therefore kept when it lowers the residual by more than about 2 ln(2NT) = 25 noise
units (N = 257, T = 512), well above the largest noise peak over the whole search region
(about ln(number of cells) = 8-9 units).

MDL works on the eigenvalues of R_y, where a close pair leaves an eigenvalue proportional to
(1 - mu)^2, mu being the coherence; here the pair is separated by the joint cost itself.
"""
from __future__ import annotations

import numpy as np

from nfisac.estimators import P1


class _Fixed:
    """Coarse stage computed once (with K_max) and reused for every k."""

    def __init__(self, res) -> None:
        self.res = res

    def fit(self, Y, K=None, X=None):
        return self.res


def estimate_k_dml(p1: P1, Y: np.ndarray, X: np.ndarray, k_max: int = 4) -> tuple[int, dict]:
    """Return (K_hat, {"bic": [...], "gain": [...], "fits": {k: EstResult}}).

    ``gain[k-1]`` is the residual drop of the k-th target in noise units.
    """
    from nfisac.estimators.refine_dml import KnownXCost

    N, T = Y.shape
    runner = P1(p1.cfg, _Fixed(p1.coarse.fit(Y, k_max)), r_min=p1.r_min, r_max=p1.r_max)
    cost = KnownXCost(p1.cfg, Y, X)
    res = [cost.yy]
    fits = {}
    for k in range(1, k_max + 1):
        fits[k] = est = runner.fit(Y, k, X)
        u = np.array([np.cos(t.theta) for t in est.targets])
        w = np.array([1.0 / t.r for t in est.targets])
        res.append(cost.yy - cost.g(u, w)[0])
    res = np.array(res)
    bic = N * T * np.log(res) + 2.0 * np.arange(k_max + 1) * np.log(2 * N * T)
    sigma2 = res.min() / (N * T)
    return int(np.argmin(bic)), {"bic": bic - bic.min(), "gain": -np.diff(res) / sigma2, "fits": fits}


__all__ = ["estimate_k_dml"]
