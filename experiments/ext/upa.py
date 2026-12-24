"""Uniform planar array (UPA) prototype: 3-D near-field localisation with the DML idea of P1.

Array in the x-z plane, half-wavelength spacing, centred at the origin.  A target at distance r
in direction (ux, uy, uz), uy = sqrt(1 - ux^2 - uz^2) > 0, is described by (ux, uz, w = 1/r).
With Nz = 1 the model is the ULA of ``nfisac`` with ux = cos(theta).

Orthogonal waveform only (R_x = P/N I).  The sufficient statistic is then
    Q = Y X^H = T rho sum_k beta_k a_k a_k^T + V,   rho = P / N,   V ~ CN(0, sigma^2 T rho) i.i.d.,
so Q is drawn directly (same distribution as simulating Y, much cheaper).  The concentrated cost is
    g = b^H M^-1 b,   b_k = a_k^H Q a_k^*,   M_kl = T rho (a_k^H a_l)^2.
Estimator: AP-DML on a coarse 3-D grid -> AP-DML on fine windows -> joint L-BFGS-B, i.e. P1 with a
plain grid instead of the B3 coarse stage (B3 is specific to a linear array).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.optimize import linear_sum_assignment, minimize

C0 = 299_792_458.0


@dataclass(frozen=True)
class UPA:
    Nx: int
    Nz: int
    fc: float = 28e9

    @property
    def N(self) -> int:
        return self.Nx * self.Nz

    @property
    def lam(self) -> float:
        return C0 / self.fc

    @property
    def aperture(self) -> float:
        """Diagonal (m)."""
        return float(np.hypot(self.Nx - 1, self.Nz - 1) * self.lam / 2)

    @property
    def rayleigh(self) -> float:
        return 2 * self.aperture**2 / self.lam

    @property
    def elements(self) -> np.ndarray:
        """(N, 2) positions (x, z) in metres."""
        x = (np.arange(self.Nx) - (self.Nx - 1) / 2) * self.lam / 2
        z = (np.arange(self.Nz) - (self.Nz - 1) / 2) * self.lam / 2
        X, Z = np.meshgrid(x, z, indexing="ij")
        return np.c_[X.ravel(), Z.ravel()]


def steer(cfg: UPA, eta: np.ndarray, grad: bool = False):
    """Exact spherical steering.  eta: (K, 3) rows (ux, uz, w).  Returns A (N, K) [, dA (3, N, K)]."""
    eta = np.atleast_2d(eta)
    e = cfg.elements
    ux, uz, w = eta.T
    p = e[:, :1] * ux + e[:, 1:] * uz                      # projection on the direction
    e2 = np.sum(e**2, axis=1, keepdims=True)
    s = np.sqrt(1 - 2 * w * p + w**2 * e2)                 # r_n / r
    k = 2 * np.pi / cfg.lam
    diff = (-2 * p + w * e2) / (s + 1)                     # r_n - r without cancellation
    A = np.exp(-1j * k * diff)
    if not grad:
        return A
    d_ux, d_uz = -e[:, :1] / s, -e[:, 1:] / s              # d r_n / d ux, uz
    ds = (-p + w * e2) / s
    d_w = (e2 - diff * ds) / (s + 1)
    return A, np.stack([-1j * k * d * A for d in (d_ux, d_uz, d_w)])


@lru_cache(maxsize=16)
def cells(cfg: UPA, w_ref: float = 1.0) -> tuple[float, float, float]:
    """(2/Nx, 2/Nz, w-cell): the w-cell is where the coherence at broadside falls to 0.5."""
    a0 = steer(cfg, np.array([[0.0, 0.0, w_ref]]))[:, 0]
    dw = np.geomspace(1e-4, 1e3, 4000)
    c = np.abs(a0.conj() @ steer(cfg, np.c_[np.zeros_like(dw), np.zeros_like(dw), w_ref + dw])) / cfg.N
    below = np.flatnonzero(c < 0.5)
    return 2 / cfg.Nx, 2 / cfg.Nz, float(dw[below[0]]) if below.size else np.inf


class Cost:
    def __init__(self, cfg: UPA, Q: np.ndarray, T: int, P: float = 1.0) -> None:
        self.cfg, self.Q, self.Qs, self.Tr = cfg, Q, Q + Q.T, T * P / cfg.N

    def g(self, eta: np.ndarray) -> tuple[float, np.ndarray]:
        A = steer(self.cfg, eta)
        b = np.sum(A.conj() * (self.Q @ A.conj()), axis=0)
        c = np.linalg.solve(self.Tr * (A.conj().T @ A) ** 2, b)
        return float(np.real(np.vdot(b, c))), c

    def g_grad(self, eta: np.ndarray) -> tuple[float, np.ndarray]:
        A, dA = steer(self.cfg, eta, grad=True)
        G = A.conj().T @ A
        QA = self.Q @ A.conj()
        b = np.sum(A.conj() * QA, axis=0)
        c = np.linalg.solve(self.Tr * G**2, b)
        QsA = self.Qs @ A.conj()
        out = np.zeros_like(eta)
        for j in range(3):
            D = dA[j]
            db = np.sum(D.conj() * QsA, axis=0)            # b_k depends on target k only
            E = 2 * self.Tr * G * (D.conj().T @ A)         # dM[k, :] caused by the row factor a_k^H
            # dg/dx_k = 2 Re(c_k^* db_k) - c^H dM c, dM = row k (E) + column k (E^H)
            out[:, j] = 2 * np.real(c.conj() * db) - 2 * np.real(c.conj() * (E @ c))
        return float(np.real(np.vdot(b, c))), out

    def prepare(self, C: np.ndarray) -> np.ndarray:
        # Real products in blocks: on macOS, Accelerate's complex gemm segfaults at random at this
        # size (1024 x 1024 times a wide block).  Only c^H Q c^* is needed.
        out = np.empty(C.shape[1], dtype=complex)
        Qr, Qi = np.ascontiguousarray(self.Q.real), np.ascontiguousarray(self.Q.imag)
        for i in range(0, C.shape[1], 256):
            c = C[:, i:i + 256].conj()
            cr, ci = np.ascontiguousarray(c.real), np.ascontiguousarray(c.imag)
            out[i:i + 256] = np.sum(c * ((Qr @ cr - Qi @ ci) + 1j * (Qr @ ci + Qi @ cr)), axis=0)
        return out

    def scan(self, A: np.ndarray, C: np.ndarray, beta: np.ndarray) -> np.ndarray:
        """g([A, c]) for every candidate column (Schur complement); beta = prepare(C)."""
        mu = self.Tr * self.cfg.N**2
        if A.shape[1] == 0:
            return np.abs(beta) ** 2 / mu
        Mi = np.linalg.inv(self.Tr * (A.conj().T @ A) ** 2)
        b = np.sum(A.conj() * (self.Q @ A.conj()), axis=0)
        v = Mi @ b
        m = self.Tr * (A.conj().T @ C) ** 2
        s = mu - np.real(np.sum(m.conj() * (Mi @ m), axis=0))
        out = np.real(np.vdot(b, v)) + np.abs(beta - m.conj().T @ v) ** 2 / np.maximum(s, 1e-300)
        out[s <= 1e-9 * mu] = -np.inf
        return out


def ap(cost: Cost, C: np.ndarray, K: int, init: list[int] | None = None, cycles: int = 10) -> list[int]:
    beta = cost.prepare(C)
    idx = list(init or [])
    while len(idx) < K:
        idx.append(int(np.argmax(cost.scan(C[:, idx], C, beta))))
    for _ in range(cycles):
        changed = False
        for k in range(K):
            g = cost.scan(C[:, idx[:k] + idx[k + 1:]], C, beta)
            j = int(np.argmax(g))
            if j != idx[k] and g[j] > g[idx[k]] * (1 + 1e-12):
                idx[k], changed = j, True
        if not changed:
            break
    return idx


@lru_cache(maxsize=2)
def coarse_grid(cfg: UPA, u_max: float, w_lo: float, w_hi: float) -> tuple[np.ndarray, np.ndarray]:
    cx, cz, cw = cells(cfg)
    ux = np.linspace(-u_max, u_max, int(np.ceil(4 * u_max / cx)) + 1)
    uz = np.linspace(-u_max, u_max, int(np.ceil(4 * u_max / cz)) + 1)
    w = np.linspace(w_lo, w_hi, int(np.ceil(2 * (w_hi - w_lo) / cw)) + 2)
    g = np.stack(np.meshgrid(ux, uz, w, indexing="ij"), -1).reshape(-1, 3)
    return g, steer(cfg, g)


def estimate(cfg: UPA, Q: np.ndarray, T: int, K: int, u_max: float = 0.5,
             w_lim: tuple[float, float] = (0.2, 2.5)) -> np.ndarray:
    """Return (K, 3) estimates (ux, uz, w)."""
    cost = Cost(cfg, Q, T)
    cell = np.array(cells(cfg))
    grid, C = coarse_grid(cfg, u_max, *w_lim)
    eta = grid[ap(cost, C, K)]
    off = np.linspace(-1, 1, 9)
    box = np.stack(np.meshgrid(off, off, off, indexing="ij"), -1).reshape(-1, 3) * cell
    fine = np.concatenate([eta] + [e + box for e in eta])
    fine = fine[(fine[:, 2] >= w_lim[0]) & (fine[:, 2] <= w_lim[1])]
    eta = fine[ap(cost, steer(cfg, fine), K, init=list(range(K)))]
    lo = np.maximum(eta - cell, [-0.7, -0.7, w_lim[0]]) / cell
    hi = np.minimum(eta + cell, [0.7, 0.7, w_lim[1]]) / cell
    g0 = cost.g(eta)[0]

    def fun(x):
        g, dg = cost.g_grad(x.reshape(K, 3) * cell)
        return -g / g0, (-dg * cell / g0).ravel()

    try:
        sol = minimize(fun, (eta / cell).ravel(), jac=True, method="L-BFGS-B",
                       bounds=list(zip(lo.ravel(), hi.ravel(), strict=True)),
                       options={"maxiter": 200, "ftol": 1e-15, "gtol": 1e-10})
        return sol.x.reshape(K, 3) * cell
    except np.linalg.LinAlgError:
        return eta


def simulate_q(cfg: UPA, eta: np.ndarray, beta: np.ndarray, T: int, snr_db: float,
               rng: np.random.Generator) -> np.ndarray:
    A = steer(cfg, eta)
    Tr = T / cfg.N
    sd = np.sqrt(10 ** (-snr_db / 10) * Tr / 2)
    V = rng.standard_normal((cfg.N, cfg.N)) + 1j * rng.standard_normal((cfg.N, cfg.N))
    return Tr * (A * beta) @ A.T + sd * V


def crb(cfg: UPA, eta: np.ndarray, beta: np.ndarray, T: int, snr_db: float) -> np.ndarray:
    """(K, 3) CRB standard deviations of (ux, uz, w), beta unknown."""
    A, dA = steer(cfg, eta, grad=True)
    K = len(beta)
    cols = [(beta[k] * (np.outer(dA[j][:, k], A[:, k]) + np.outer(A[:, k], dA[j][:, k]))).ravel()
            for k in range(K) for j in range(3)]
    for k in range(K):
        a = np.outer(A[:, k], A[:, k]).ravel()
        cols += [a, 1j * a]
    D = np.stack(cols, 1)
    F = 2 * (T / cfg.N) * 10 ** (snr_db / 10) * np.real(D.conj().T @ D)
    s = 1 / np.sqrt(np.diag(F))                            # scaling for conditioning
    cov = np.linalg.inv(F * np.outer(s, s)) * np.outer(s, s)
    return np.sqrt(np.diag(cov)[: 3 * K]).reshape(K, 3)


def match_errors(est: np.ndarray, true: np.ndarray, cell: np.ndarray) -> np.ndarray:
    """(K, 3) est - true after the best assignment (distance in cells)."""
    d = np.linalg.norm((est[:, None] - true[None]) / cell, axis=-1)
    i, j = linear_sum_assignment(d)
    out = np.empty_like(true)
    out[j] = est[i] - true[j]
    return out
