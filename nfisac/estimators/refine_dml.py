"""Known-waveform deterministic ML (DML) for the monostatic echo model.

Model:  Y = sum_k beta_k a_k a_k^T X + Z,   vec(Y) = Phi(eta) beta + z,
        Phi_k = vec(a_k a_k^T X),  eta = {(u_k, w_k)}_k,  u = cos(theta), w = 1/r.

With beta concentrated out by least squares, the ML estimate maximises

    g(eta) = b^H M^{-1} b,     b_k  = a_k^H Q a_k^*,                Q = Y X^H   (N x N)
                               M_kl = T (a_k^H a_l)(a_l^T R_x a_k^*),  R_x = X X^H / T

(Phi^H y and Phi^H Phi written with the sufficient statistic Q).  Each evaluation costs
O(N^2 K), independent of T.  The cost minimised here is f = 1 - g / ||Y||_F^2, i.e. the
fraction of echo energy not explained by the K-target model.  beta_hat = M^{-1} b.

Unlike MUSIC on R_y, this uses the transmit-side phase of a a^T and the known X, and it
does not require the equivalent sources to be uncorrelated.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from nfisac.config import ArrayCfg
from nfisac.geometry import steering, steering_grad, uw_to_rt


class KnownXCost:
    """Concentrated known-waveform ML cost with analytical gradient.

    Parameters
    ----------
    cfg : ArrayCfg
    Y : np.ndarray, (N, T)   received echo
    X : np.ndarray, (N, T)   known transmit waveform
    """

    def __init__(self, cfg: ArrayCfg, Y: np.ndarray, X: np.ndarray) -> None:
        if X is None:
            raise ValueError("KnownXCost requires the transmit waveform X")
        self.cfg = cfg
        self.T = Y.shape[1]
        self.Q = Y @ X.conj().T
        self.R = (X @ X.conj().T) / self.T
        self.yy = float(np.real(np.vdot(Y, Y)))

    # ------------------------------------------------------------------ helpers
    def steer(self, u: np.ndarray, w: np.ndarray) -> np.ndarray:
        r, th = uw_to_rt(np.atleast_1d(u), np.atleast_1d(w))
        return steering(self.cfg, r, th)

    def _MG(self, A: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        G = A.conj().T @ A                       # G[k,l] = a_k^H a_l
        H = A.T @ (self.R @ A.conj())            # H[l,k] = a_l^T R a_k^*
        M = self.T * G * H.T
        b = np.sum(A.conj() * (self.Q @ A.conj()), axis=0)
        return M, b, G, H

    # ------------------------------------------------------------------ value
    def g(self, u: np.ndarray, w: np.ndarray) -> tuple[float, np.ndarray]:
        """Return (g(eta), beta_hat) for K targets at (u, w) (arrays of length K)."""
        A = self.steer(u, w)
        M, b, _, _ = self._MG(A)
        c = np.linalg.solve(M, b)
        return float(np.real(np.vdot(b, c))), c

    def f(self, u: np.ndarray, w: np.ndarray) -> float:
        return 1.0 - self.g(u, w)[0] / self.yy

    def f_grad(self, u: np.ndarray, w: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        """f and its gradient w.r.t. u_k and w_k (arrays of length K)."""
        u = np.atleast_1d(np.asarray(u, dtype=np.float64))
        w = np.atleast_1d(np.asarray(w, dtype=np.float64))
        r, th = uw_to_rt(u, w)
        A, Dr, Dth = steering_grad(self.cfg, r, th)
        # chain rule: d/du = -1/sin(theta) d/dtheta ;  d/dw = -r^2 d/dr
        Du = Dth * (-1.0 / np.sin(th))[None, :]
        Dw = Dr * (-(r**2))[None, :]
        M, b, G, H = self._MG(A)
        c = np.linalg.solve(M, b)
        g = float(np.real(np.vdot(b, c)))
        K = u.size
        RAc = self.R @ A.conj()
        gu, gw = np.zeros(K), np.zeros(K)
        for D, out in ((Du, gu), (Dw, gw)):
            for k in range(K):
                d = D[:, k]
                dG = np.zeros((K, K), dtype=complex)
                dG[k, :] += d.conj() @ A
                dG[:, k] += A.conj().T @ d
                dH = np.zeros((K, K), dtype=complex)
                dH[k, :] += d @ RAc                       # a_k as left factor
                dH[:, k] += A.T @ (self.R @ d.conj())     # a_k^* as right factor
                dM = self.T * (dG * H.T + G * dH.T)
                db = (d.conj() @ (self.Q @ A[:, k].conj())) + (A[:, k].conj() @ (self.Q @ d.conj()))
                dg = 2.0 * np.real(np.conj(c[k]) * db) - np.real(np.vdot(c, dM @ c))
                out[k] = -dg / self.yy
        return 1.0 - g / self.yy, gu, gw

    # ------------------------------------------------------------------ AP scan
    def conditional_scan(self, A_fixed: np.ndarray, C: np.ndarray) -> np.ndarray:
        """g([A_fixed, c]) for every candidate column c of C, vectorised (Schur complement).

        Parameters
        ----------
        A_fixed : (N, Ko) steering vectors kept fixed (Ko may be 0)
        C : (N, Gc) candidate steering vectors

        Returns
        -------
        (Gc,) values of g; -inf where the candidate is (numerically) collinear with A_fixed.
        """
        T, R, Q = self.T, self.R, self.Q
        beta = np.sum(C.conj() * (Q @ C.conj()), axis=0)
        mu = T * np.real(np.sum(np.abs(C) ** 2, axis=0) * np.sum(C * (R @ C.conj()), axis=0))
        if A_fixed.shape[1] == 0:
            return np.abs(beta) ** 2 / mu
        Mo, bo, _, _ = self._MG(A_fixed)
        Moi = np.linalg.inv(Mo)
        vo = Moi @ bo
        g_o = float(np.real(np.vdot(bo, vo)))
        # m[o, c] = M_{o,cand} = T (a_o^H c)(c^T R a_o^*)
        m = T * (A_fixed.conj().T @ C) * (C.T @ (R @ A_fixed.conj())).T
        s = mu - np.real(np.sum(m.conj() * (Moi @ m), axis=0))
        t = beta - m.conj().T @ vo
        out = g_o + np.abs(t) ** 2 / np.maximum(s, 1e-300)
        out[s <= 1e-9 * mu] = -np.inf
        return out


def joint_refine(
    cost: KnownXCost,
    u0: np.ndarray,
    w0: np.ndarray,
    cell_u: float,
    cell_w: float,
    max_shift_cells: float = 1.0,
    w_bounds: tuple[float, float] = (1e-3, 1.0),
    maxiter: int = 200,
    history: list | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Joint L-BFGS-B minimisation of the known-X DML cost over all K targets.

    Variables are normalised to cells, x = (u / cell_u, w / cell_w), and bounded to
    +-max_shift_cells around the start (intersected with the physical domain).
    If ``history`` is a list, the cost after each iteration is appended to it.
    """
    K = len(u0)
    x0 = np.concatenate([np.asarray(u0) / cell_u, np.asarray(w0) / cell_w])
    lo_u = np.maximum(-0.999, u0 - max_shift_cells * cell_u) / cell_u
    hi_u = np.minimum(0.999, u0 + max_shift_cells * cell_u) / cell_u
    lo_w = np.maximum(w_bounds[0], w0 - max_shift_cells * cell_w) / cell_w
    hi_w = np.minimum(w_bounds[1], w0 + max_shift_cells * cell_w) / cell_w
    bounds = list(zip(np.r_[lo_u, lo_w], np.r_[hi_u, hi_w], strict=True))

    def fun(x: np.ndarray) -> tuple[float, np.ndarray]:
        f, gu, gw = cost.f_grad(x[:K] * cell_u, x[K:] * cell_w)
        return f, np.concatenate([gu * cell_u, gw * cell_w])

    cb = None
    if history is not None:
        history.append(fun(x0)[0])

        def cb(xk: np.ndarray) -> None:
            history.append(fun(xk)[0])

    res = minimize(fun, x0, jac=True, method="L-BFGS-B", bounds=bounds, callback=cb,
                   options={"maxiter": maxiter, "ftol": 1e-15, "gtol": 1e-12})
    x = res.x
    return x[:K] * cell_u, x[K:] * cell_w, {"nit": res.nit, "f": float(res.fun), "success": res.success}


__all__ = ["KnownXCost", "joint_refine"]
