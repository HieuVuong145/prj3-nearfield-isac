"""B3: FFT-enhanced low-complexity near-field MUSIC (after Wu, Wang, Zeng, arXiv:2411.15532).

Three stages, following the paper's structure (thresholds are our choices, see below):

1. **Angle clusters by FFT.**  The far-field beam power p(u) = a_far(u)^H R a_far(u) equals
   sum_l c_l exp(j 2 pi l (d/lambda) u) with c_l the l-th diagonal sum of R, so all S beams are
   obtained with one S-point FFT (S >= 2N-1, O(N^2 + S log S)).  Angle clusters are the
   connected intervals where p_dB >= floor_dB + delta_theta (floor = 20th percentile) and
   p_dB >= max_dB - dyn_db: a global threshold relative to the floor, as in the paper.
   In the near field each target gives a defocused, rippled plateau (very low for r << d_Ray),
   so thresholds relative to the maximum, or per-peak clustering, miss near targets.
2. **Range interval by near-field beamforming** P(w) = max_u a(u, w)^H R a(u, w) over angles
   sampled every cell across the cluster; the range set is where P_dB >= max_dB - delta_r.
   (The paper beamforms only at the two cluster edges and intersects; with two clusters close
   in angle, leakage of the other target dominated at the edges and gave a wrong interval.)
3. **Local 2D-MUSIC** on the fine (u, w) grid restricted to the union of the regions; the K
   largest local maxima are returned.  If fewer than K are found the regions are padded by
   one cell and stage 3 is repeated (at most ``expand_max`` times).

Differences from the paper: angles in u = cos(theta) from the array axis (paper: theta_b from
broadside, u = sin theta_b); grid in (u, w) cells (paper: 0.1 deg x 0.2 m); thresholds
delta_theta = 6 dB above the floor, delta_r = 3 dB; clusters are padded by ``pad_cells`` cells.
The method stays on-grid (no off-grid refinement) as in the paper.

Robustness change (``denoise=True``, default): stages 1-2 beamform on the noise-free
covariance R_tilde = U_s (Lambda_s - sigma2_hat I) U_s^H.  With the raw R the flat noise floor
N sigma^2 hides defocused near-field targets at low SNR (B3 failed in every trial at -20 dB for
a single target at 15 m, N = 257, while full-grid MUSIC still worked).  This makes the
baseline stronger, never weaker.  Clusters are then {p_dB >= max_dB - dyn_db}.
"""
from __future__ import annotations

import time

import numpy as np

from nfisac.config import ArrayCfg
from nfisac.estimators.base import EstResult, sample_covariance, targets_from_uw
from nfisac.geometry import steering, uw_to_rt
from nfisac.grids import PolarGrid, box_grid, cell_u, cell_w
from nfisac.peaks import pick_peaks_2d
from nfisac.spectrum import music_spectrum, signal_subspace


def fft_angle_spectrum(cfg: ArrayCfg, R: np.ndarray, S: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Far-field beam power over u via one FFT of the diagonal sums of R.

    Returns (u (S',), p (S',)) restricted to |u| <= 1, sorted by u.
    """
    N = cfg.N
    if S is None:
        S = int(2 ** np.ceil(np.log2(4 * N)))
    if S < 2 * N - 1:
        raise ValueError("S must be >= 2N-1")
    c = np.zeros(S, dtype=complex)
    for lag in range(-(N - 1), N):
        c[lag % S] = np.trace(R, offset=lag)  # sum_n R[n, n+lag]
    # p(nu) = sum_l c_l exp(+j 2 pi l nu),  nu = (d/lambda) u, sampled at nu_s = s/S
    p = np.real(np.fft.ifft(c) * S)
    nu = np.fft.fftfreq(S)  # in [-0.5, 0.5)
    u = nu / cfg.d_over_lambda
    keep = np.abs(u) <= 1.0
    order = np.argsort(u[keep])
    return u[keep][order], p[keep][order]


def _interval(mask: np.ndarray, i0: int) -> tuple[int, int]:
    lo = hi = i0
    while lo > 0 and mask[lo - 1]:
        lo -= 1
    while hi < mask.size - 1 and mask[hi + 1]:
        hi += 1
    return lo, hi


def _merge_boxes(boxes: list[list[float]]) -> list[list[float]]:
    boxes = sorted(boxes)
    out: list[list[float]] = []
    for b in boxes:
        for o in out:
            if b[0] <= o[1] and o[0] <= b[1] and b[2] <= o[3] and o[2] <= b[3]:
                o[0], o[1] = min(o[0], b[0]), max(o[1], b[1])
                o[2], o[3] = min(o[2], b[2]), max(o[3], b[3])
                break
        else:
            out.append(list(b))
    return out


class FFTMusic:
    """B3 estimator.  Region of interest r in [r_min, r_max], theta in [theta_min, theta_max] (rad)."""

    name = "B3"

    def __init__(
        self,
        cfg: ArrayCfg,
        r_min: float,
        r_max: float,
        theta_min: float,
        theta_max: float,
        delta_theta_db: float = 6.0,
        delta_r_db: float = 3.0,
        dyn_db: float = 25.0,
        denoise: bool = True,
        n_clusters: int | None = None,
        pad_cells: float = 0.5,
        ov_u: float = 8.0,
        ov_w: float = 8.0,
        expand_max: int = 2,
        loading: float = 0.0,
    ) -> None:
        self.cfg = cfg
        self.r_min, self.r_max = r_min, r_max
        self.u_min, self.u_max = np.cos(theta_max), np.cos(theta_min)
        self.dth, self.dr, self.dyn = delta_theta_db, delta_r_db, dyn_db
        self.denoise = denoise
        self.n_clusters = n_clusters
        self.pad = pad_cells
        self.ov_u, self.ov_w = ov_u, ov_w
        self.expand_max = expand_max
        self.loading = loading
        self.cu, self.cw = cell_u(cfg), cell_w(cfg)
        self._w_scan = np.linspace(1 / r_max, 1 / r_min,
                                   max(8, int(np.ceil((1 / r_min - 1 / r_max) / (self.cw / 2))) + 1))

    # -------------------------------------------------------------- stages 1-2
    def denoised(self, R: np.ndarray, K: int, n_snap: int) -> np.ndarray:
        """R_tilde = U_s (Lambda_s - sigma2_hat) U_s^H, sigma2_hat = mean of the noise eigenvalues."""
        evals, evecs = np.linalg.eigh(R)
        evals, evecs = evals[::-1], evecs[:, ::-1]
        n_end = min(R.shape[0], n_snap)  # eigenvalues beyond T are structurally ~0
        s2 = float(np.mean(evals[K:max(K + 1, n_end)]))
        lam = np.maximum(evals[:K] - s2, 0.0)
        return (evecs[:, :K] * lam) @ evecs[:, :K].conj().T

    def regions(self, R: np.ndarray, K: int) -> list[list[float]]:
        """Boxes [u_lo, u_hi, w_lo, w_hi] from stages 1-2 (R: covariance used for beamforming)."""
        u, p = fft_angle_spectrum(self.cfg, R)
        sel = (u >= self.u_min) & (u <= self.u_max)
        u, p = u[sel], p[sel]
        pdb = 10 * np.log10(np.maximum(p, 1e-12 * np.abs(p).max()))
        # Clusters = connected components above a global threshold.  In the near field each
        # target gives a defocused, rippled plateau, so per-peak clustering would only pick
        # ripples of the strongest target.
        if self.denoise:
            mask = pdb >= pdb.max() - self.dyn
        else:
            floor = np.percentile(pdb, 20)
            mask = (pdb >= floor + self.dth) & (pdb >= pdb.max() - self.dyn)
        edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
        comps = list(zip(edges[::2], edges[1::2] - 1, strict=True))
        if self.n_clusters is not None:
            comps = sorted(comps, key=lambda c: -pdb[c[0]:c[1] + 1].max())[: self.n_clusters]
        boxes = []
        for lo, hi in comps:
            u_lo, u_hi = u[lo] - self.pad * self.cu, u[hi] + self.pad * self.cu
            n_u = max(3, int(np.ceil((u_hi - u_lo) / self.cu)) + 1)
            u_s = np.clip(np.linspace(u_lo, u_hi, n_u), -0.999, 0.999)
            uu, ww = np.meshgrid(u_s, self._w_scan, indexing="ij")
            r, th = uw_to_rt(uu.ravel(), ww.ravel())
            A = steering(self.cfg, r, th)
            P = np.real(np.sum(A.conj() * (R @ A), axis=0)).reshape(uu.shape).max(axis=0)
            Pdb = 10 * np.log10(np.maximum(P, 1e-300))
            ws = self._w_scan[Pdb >= Pdb.max() - self.dr]
            boxes.append([u_lo, u_hi, ws.min() - self.pad * self.cw, ws.max() + self.pad * self.cw])
        return _merge_boxes(boxes)

    # -------------------------------------------------------------- stage 3
    def _local_music(self, Us: np.ndarray, boxes: list[list[float]], K: int):
        cands = []  # (value, u, w)
        grids: list[PolarGrid] = []
        for ulo, uhi, wlo, whi in boxes:
            wlo, whi = max(wlo, 1 / self.r_max), min(whi, 1 / self.r_min)
            g = box_grid(self.cfg, ulo, uhi, wlo, whi, self.ov_u, self.ov_w)
            grids.append(g)
            if min(g.shape) < 3:
                continue
            P = music_spectrum(self.cfg, Us, g)
            for iu, iw in pick_peaks_2d(P, K, edges=False):
                cands.append((P[iu, iw], g.u[iu], g.w[iw]))
        cands.sort(key=lambda t: -t[0])
        return cands[:K], grids

    def fit(self, Y: np.ndarray, K: int | None = None, X: np.ndarray | None = None) -> EstResult:
        if K is None:
            raise ValueError("FFTMusic requires K")
        t0 = time.perf_counter()
        R = sample_covariance(Y, self.loading)
        boxes = self.regions(self.denoised(R, K, Y.shape[1]) if self.denoise else R, K)
        t1 = time.perf_counter()
        Us, evals = signal_subspace(R, K)
        expand = 0
        cands, grids = self._local_music(Us, boxes, K)
        while len(cands) < K and expand < self.expand_max:
            expand += 1
            boxes = _merge_boxes([[b[0] - self.cu, b[1] + self.cu, b[2] - self.cw, b[3] + self.cw]
                                  for b in boxes])
            cands, grids = self._local_music(Us, boxes, K)
        u = np.array([c[1] for c in cands])
        w = np.array([c[2] for c in cands])
        extra = {"boxes": boxes, "grid_points": int(sum(g.size for g in grids)), "expand": expand,
                 "t_stage12": t1 - t0, "evals": evals}
        return EstResult(targets=targets_from_uw(u, w), runtime_s=time.perf_counter() - t0, extra=extra)


__all__ = ["FFTMusic", "fft_angle_spectrum"]
