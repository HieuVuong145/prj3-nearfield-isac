"""P2: sparse recovery on a polar-domain dictionary (SOMP, M-SBL) with l1-SVD reduction
and the same off-grid known-waveform DML refinement as P1.

Multiple-measurement-vector (MMV) model: Y = Psi S + Z, Psi = [a(u_g, w_g)]_g (N x G),
S row-sparse with K non-zero rows (one per target; here s_k[t] = beta_k a_k^T x[t]).

* l1-SVD (Malioutov et al. 2005): replace Y (N x T) by Y_sv = Y V_K = U_K Sigma_K (N x K),
  the K dominant right singular directions; same row support, cost T -> K.
* SOMP: greedy; at each step pick g* = argmax_g ||psi_g^H R||_2 (rows of Psi^H R), then
  least squares on the selected atoms and update the residual R.
* M-SBL (Wipf & Rao 2007) with the N x N Woodbury form
      Sigma_y = sigma^2 I + Psi Gamma Psi^H,   M = Gamma Psi^H Sigma_y^{-1} Y,
      q_g = psi_g^H Sigma_y^{-1} psi_g,        L = number of columns.
  update="em":      gamma_g <- ||M_g||^2 / L + gamma_g - gamma_g^2 q_g
  update="mackay":  gamma_g <- (||M_g||^2 / L) / (gamma_g q_g)      (fixed point, default)
  Both have the same fixed points; the MacKay form converges far faster in practice
  (EM needed > 300 iterations at N = 257).  Atoms with gamma_g < prune * max(gamma) are
  removed, which makes later iterations cheap.  sigma^2 is estimated from the noise
  eigenvalues.
* Refinement ("knownx", default): the refinement stage of P1 on the known-X DML cost,
  started from the selected atoms: AP-DML over local candidate boxes (+-``win`` cells,
  ``ov`` points/cell) around the atoms, then joint L-BFGS.  The AP step is needed: when
  the on-grid support is unresolved (e.g. two atoms between the targets in w, offset in
  u, seen at theta = 60 deg), L-BFGS alone collapses both onto one point.  "none" returns
  the on-grid atoms.
"""
from __future__ import annotations

import time
from functools import lru_cache

import numpy as np

from nfisac.config import ArrayCfg
from nfisac.estimators.ap_dml import ap_dml
from nfisac.estimators.base import EstResult, targets_from_uw
from nfisac.estimators.refine_dml import KnownXCost, joint_refine
from nfisac.geometry import steering, uw_to_rt
from nfisac.grids import box_grid, cell_u, cell_w, polar_dictionary


@lru_cache(maxsize=8)
def _dictionary(cfg: ArrayCfg, region: tuple, mu: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r_min, r_max, th_min, th_max = region
    u, w = polar_dictionary(cfg, r_min, r_max, th_min, th_max, mu)
    r, th = uw_to_rt(u, w)
    return u, w, steering(cfg, r, th)


def l1svd_reduce(Y: np.ndarray, K: int) -> np.ndarray:
    """Y_sv = Y V_K = U_K Sigma_K (N x K)."""
    U, s, _ = np.linalg.svd(Y, full_matrices=False)
    return U[:, :K] * s[:K]


def somp(Psi: np.ndarray, Y: np.ndarray, K: int) -> list[int]:
    """Simultaneous OMP: K greedy atom selections with least-squares residual updates."""
    R = Y.copy()
    sel: list[int] = []
    norms = np.linalg.norm(Psi, axis=0)
    for _ in range(K):
        score = np.linalg.norm(Psi.conj().T @ R, axis=1) / norms
        if sel:
            score[sel] = -np.inf
        sel.append(int(np.argmax(score)))
        As = Psi[:, sel]
        S, *_ = np.linalg.lstsq(As, Y, rcond=None)
        R = Y - As @ S
    return sel


def msbl(
    Psi: np.ndarray,
    Y: np.ndarray,
    sigma2: float,
    max_iter: int = 300,
    tol: float = 1e-6,
    prune: float = 1e-4,
    update: str = "mackay",
) -> tuple[np.ndarray, dict]:
    """M-SBL.  Returns gamma (G,) (zero for pruned atoms) and info."""
    N, G = Psi.shape
    L = Y.shape[1]
    gamma = np.full(G, float(np.mean(np.abs(Y) ** 2)) / N)
    keep = np.arange(G)
    hist = []
    it = 0
    for it in range(1, max_iter + 1):
        P = Psi[:, keep]
        g = gamma[keep]
        Sy = sigma2 * np.eye(N) + (P * g) @ P.conj().T
        Syi_P = np.linalg.solve(Sy, P)                     # Sigma_y^{-1} psi_g
        Syi_Y = np.linalg.solve(Sy, Y)
        M = g[:, None] * (P.conj().T @ Syi_Y)              # (|keep|, L)
        quad = np.real(np.sum(P.conj() * Syi_P, axis=0))   # psi^H Sigma_y^{-1} psi
        m2 = np.sum(np.abs(M) ** 2, axis=1) / L
        if update == "em":
            g_new = m2 + g - g**2 * quad
        else:
            # gamma * q -> 0 for atoms being switched off: send them to 0, not to m2 / 0 = inf
            den = g * quad
            ok = den > 1e-12 * max(float(den.max()), 1e-300)
            g_new = np.where(ok, m2 / np.where(ok, den, 1.0), 0.0)
        g_new = np.where(np.isfinite(g_new), np.maximum(g_new, 0.0), 0.0)
        if g_new.max() <= 0.0:
            gamma[keep] = 0.0
            hist.append(np.inf)
            break
        change = np.max(np.abs(g_new - g)) / max(np.max(g), 1e-300)
        gamma[keep] = g_new
        hist.append(change)
        alive = g_new >= prune * g_new.max()
        gamma[keep[~alive]] = 0.0
        keep = keep[alive]
        if change < tol:
            break
    return gamma, {"iterations": it, "change": hist, "n_active": int(keep.size)}


def _pick_peaks(gamma: np.ndarray, Psi: np.ndarray, K: int, mu_excl: float) -> list[int]:
    """Greedy top-K gamma, skipping atoms with coherence >= mu_excl to an already chosen one."""
    order = np.argsort(gamma)[::-1]
    sel: list[int] = []
    N = Psi.shape[0]
    for g in order[: max(50, 20 * K)]:
        if gamma[g] <= 0:
            break
        if all(abs(np.vdot(Psi[:, s], Psi[:, g])) / N < mu_excl for s in sel):
            sel.append(int(g))
            if len(sel) == K:
                break
    return sel


class SparseEstimator:
    """P2 estimators "SOMP" and "SBL".

    Parameters
    ----------
    cfg : ArrayCfg
    method : {"somp", "sbl"}
    r_min, r_max, theta_min, theta_max : region (m, rad)
    mu : coherence between adjacent dictionary atoms (cs_mu).  Default 0.8: with 0.5 the
        atoms are too far apart for the bounded (+-1 cell) refinement to recover sub-cell
        pairs (DECISIONS #14).
    reduce : {"svd", None}  l1-SVD reduction of the data
    refine : {"knownx", "none"}
    mu_excl : SBL peak picking, exclusion coherence between selected atoms
        (default mu + 0.1: only near-duplicates of a chosen atom are skipped)
    win, ov : half size (cells) and density (points/cell) of the AP candidate boxes
    """

    def __init__(
        self,
        cfg: ArrayCfg,
        method: str = "somp",
        r_min: float = 3.0,
        r_max: float = 60.0,
        theta_min: float = np.pi / 6,
        theta_max: float = 5 * np.pi / 6,
        mu: float = 0.8,
        reduce: str | None = "svd",
        refine: str = "knownx",
        mu_excl: float | None = None,
        sbl_iter: int = 300,
        sbl_update: str = "mackay",
        win: float = 1.5,
        ov: float = 4.0,
    ) -> None:
        if method not in ("somp", "sbl"):
            raise ValueError(method)
        self.cfg = cfg
        self.method = method
        self.region = (r_min, r_max, theta_min, theta_max)
        self.mu = mu
        self.reduce = reduce
        self.refine = refine
        self.mu_excl = min(0.99, mu + 0.1) if mu_excl is None else mu_excl
        self.sbl_iter = sbl_iter
        self.sbl_update = sbl_update
        self.win, self.ov = win, ov
        self.name = method.upper()
        self.u, self.w, self.Psi = _dictionary(cfg, self.region, mu)
        self.cu, self.cw = cell_u(cfg), cell_w(cfg)

    def _candidates(self, u0: np.ndarray, w0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The atoms themselves (first K entries) followed by +-win-cell boxes around them,
        de-duplicated (overlapping boxes would otherwise let AP pick two coincident points,
        making the cost's M matrix singular)."""
        w_lo, w_hi = 1 / self.region[1], 1 / self.region[0]
        us, ws = [u0], [w0]
        for u, w in zip(u0, w0, strict=True):
            g = box_grid(self.cfg, u - self.win * self.cu, u + self.win * self.cu,
                         max(w_lo, w - self.win * self.cw), min(w_hi, w + self.win * self.cw), self.ov, self.ov)
            a, b = g.flat_uw()
            us.append(a)
            ws.append(b)
        uc, wc = np.concatenate(us), np.concatenate(ws)
        key = np.round(np.c_[uc / self.cu, wc / self.cw] * 64).astype(np.int64)
        _, keep = np.unique(key, axis=0, return_index=True)
        keep.sort()  # first occurrences: the K atoms stay at indices 0..K-1
        return uc[keep], wc[keep]

    def fit(self, Y: np.ndarray, K: int | None = None, X: np.ndarray | None = None) -> EstResult:
        if K is None:
            raise ValueError("SparseEstimator requires K")
        t0 = time.perf_counter()
        N, T = Y.shape
        D = l1svd_reduce(Y, K) if self.reduce == "svd" else Y
        info: dict = {}
        if self.method == "somp":
            sel = somp(self.Psi, D, K)
        else:
            ev = np.linalg.eigvalsh(Y @ Y.conj().T / T)  # ascending
            # noise eigenvalues: the non-zero ones (top min(N, T)) minus the K signal ones.
            # With T < N the lowest N - T are exactly zero and must be skipped, and the noise
            # power N sigma^2 is shared by only T eigenvalues (mean sigma^2 N / T): rescale.
            m = min(N, T)
            sigma2 = float(np.mean(ev[N - m: max(N - m + 1, N - K)])) * m / N
            gamma, info = msbl(self.Psi, D, sigma2, max_iter=self.sbl_iter, update=self.sbl_update)
            sel = _pick_peaks(gamma, self.Psi, K, self.mu_excl)
            info["sigma2"] = sigma2
        u, w = self.u[sel], self.w[sel]
        on_grid = targets_from_uw(u, w)
        t_sparse = time.perf_counter() - t0
        if self.refine == "knownx" and len(sel) == K:
            if X is None:
                raise ValueError("refine='knownx' requires the known waveform X")
            cost = KnownXCost(self.cfg, Y, X)
            uc, wc = self._candidates(u, w)
            idx, ap_info = ap_dml(cost, uc, wc, K, init_idx=np.arange(K))
            u, w = uc[idx], wc[idx]
            info["ap"] = ap_info
            try:
                u, w, jinfo = joint_refine(cost, u, w, self.cu, self.cw, max_shift_cells=1.0,
                                           w_bounds=(1 / self.region[1], 1 / self.region[0]))
                info["joint"] = jinfo
            except np.linalg.LinAlgError:  # keep the AP estimate
                info["joint"] = {"failed": True}
        extra = {"on_grid": on_grid, "atoms": sel, "dict_size": int(self.u.size),
                 "t_sparse": t_sparse, **info}
        return EstResult(targets=targets_from_uw(u, w), runtime_s=time.perf_counter() - t0, extra=extra)


__all__ = ["SparseEstimator", "l1svd_reduce", "msbl", "somp"]
