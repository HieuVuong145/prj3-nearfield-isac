"""P1 (proposed): coarse localisation -> AP-DML -> joint known-waveform DML.

Stages
------
A. Coarse stage (default: B3 / FFT-MUSIC, any estimator with ``fit(Y, K)`` works) gives
   up to K rough positions and, for B3, the search boxes of its beamforming stages 1-2.
B. Candidate set = coarse grid (``ov_box`` points/cell) over the boxes  U  local windows of
   +-win_u x +-win_w cells (``ov`` points/cell) around the coarse positions.  The boxes make
   P1 robust when the local MUSIC of B3 merges a sub-cell pair (it then returns < K peaks).
C. AP-DML (sequential initialisation + cycles) on the known-X cost over the candidate set,
   then a second AP pass on fine windows (+-1 cell, ``ov_fine``) around the AP solution.
   Because AP works on the *joint* cost, it can place two targets inside one coarse peak.
D. Joint L-BFGS-B refinement of all 2K parameters with the analytical gradient
   (off-grid, removes the grid floor).  beta is returned by least squares.

The coarse estimator is blind (uses R_y only); stages C-D use the known waveform X.
"""
from __future__ import annotations

import time

import numpy as np

from nfisac.config import ArrayCfg
from nfisac.estimators.ap_dml import ap_dml
from nfisac.estimators.base import EstResult, targets_from_uw
from nfisac.estimators.refine_dml import KnownXCost, joint_refine
from nfisac.grids import box_grid, cell_u, cell_w


class P1:
    """Proposed estimator.

    Parameters
    ----------
    cfg : ArrayCfg
    coarse : estimator used for stage A (e.g. ``FFTMusic``)
    r_min, r_max : range limits (m) for the candidate windows / bounds
    win_u, win_w : half window sizes in cells
    ov : oversampling of the candidate windows (points per cell)
    joint : run stage D
    """

    name = "P1"

    def __init__(
        self,
        cfg: ArrayCfg,
        coarse,
        r_min: float = 3.0,
        r_max: float = 60.0,
        win_u: float = 2.0,
        win_w: float = 2.0,
        ov: float = 4.0,
        ov_box: float = 2.0,
        ov_fine: float = 8.0,
        use_boxes: bool = True,
        n_cycles: int = 10,
        joint: bool = True,
        max_shift_cells: float = 1.0,
    ) -> None:
        self.cfg = cfg
        self.coarse = coarse
        self.r_min, self.r_max = r_min, r_max
        self.win_u, self.win_w, self.ov = win_u, win_w, ov
        self.ov_box, self.ov_fine, self.use_boxes = ov_box, ov_fine, use_boxes
        self.n_cycles = n_cycles
        self.joint = joint
        self.max_shift = max_shift_cells
        self.cu, self.cw = cell_u(cfg), cell_w(cfg)

    def _box_points(self, u_lo, u_hi, w_lo, w_hi, ov):
        g = box_grid(self.cfg, u_lo, u_hi, max(1 / self.r_max, w_lo), min(1 / self.r_min, w_hi), ov, ov)
        return g.flat_uw()

    def candidates(
        self, u0: np.ndarray, w0: np.ndarray, boxes: list | None = None,
        half: tuple[float, float] | None = None, ov: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Union of windows around (u0, w0) (and of the boxes, if given), de-duplicated."""
        hu, hw = half or (self.win_u, self.win_w)
        ov = ov or self.ov
        us, ws = [], []
        for u, w in zip(u0, w0, strict=True):
            a, b = self._box_points(u - hu * self.cu, u + hu * self.cu, w - hw * self.cw, w + hw * self.cw, ov)
            us.append(a)
            ws.append(b)
        for bx in boxes or []:
            a, b = self._box_points(bx[0], bx[1], bx[2], bx[3], self.ov_box)
            us.append(a)
            ws.append(b)
        uc, wc = np.concatenate(us), np.concatenate(ws)
        key = np.round(np.c_[uc / self.cu, wc / self.cw] * 64).astype(np.int64)
        _, keep = np.unique(key, axis=0, return_index=True)
        keep.sort()
        return uc[keep], wc[keep]

    def fit(self, Y: np.ndarray, K: int | None = None, X: np.ndarray | None = None) -> EstResult:
        if K is None or X is None:
            raise ValueError("P1 requires K and the known waveform X")
        t0 = time.perf_counter()
        coarse = self.coarse.fit(Y, K)
        t_a = time.perf_counter()
        th = np.array([t.theta for t in coarse.targets])
        r = np.array([t.r for t in coarse.targets])
        u0, w0 = np.cos(th), 1.0 / r
        if u0.size == 0:  # nothing found: fall back to the array broadside centre of the region
            u0, w0 = np.array([0.0]), np.array([0.5 * (1 / self.r_min + 1 / self.r_max)])
        boxes = coarse.extra.get("boxes") if self.use_boxes else None
        uc, wc = self.candidates(u0, w0, boxes)
        cost = KnownXCost(self.cfg, Y, X)
        idx, ap_info = ap_dml(cost, uc, wc, K, n_cycles=self.n_cycles)
        u, w = uc[idx], wc[idx]
        # fine AP pass around the solution
        uf, wf = self.candidates(u, w, None, half=(1.0, 1.0), ov=self.ov_fine)
        uf, wf = np.r_[u, uf], np.r_[w, wf]  # keep current points (index 0..K-1)
        idx_f, ap_fine = ap_dml(cost, uf, wf, K, n_cycles=self.n_cycles, init_idx=np.arange(K))
        u, w = uf[idx_f], wf[idx_f]
        ap_info = {"coarse": ap_info, "fine": ap_fine}
        n_cand = int(uc.size + uf.size)
        t_c = time.perf_counter()
        info: dict = {}
        if self.joint:
            try:
                u, w, info = joint_refine(cost, u, w, self.cu, self.cw, self.max_shift,
                                          w_bounds=(1 / self.r_max, 1 / self.r_min))
            except np.linalg.LinAlgError:  # two targets merged, M singular: keep the AP estimate
                info = {"failed": True}
        _, beta = cost.g(u, w)
        tg = targets_from_uw(u, w)
        for t, b in zip(tg, beta, strict=True):
            t.beta = complex(b)
        t_d = time.perf_counter()
        extra = {"coarse": coarse.targets, "ap_uw": (uf[idx_f], wf[idx_f]), "ap": ap_info,
                 "joint": info, "n_candidates": n_cand,
                 "t_coarse": t_a - t0, "t_ap": t_c - t_a, "t_joint": t_d - t_c}
        return EstResult(targets=tg, runtime_s=t_d - t0, extra=extra)


__all__ = ["P1"]
