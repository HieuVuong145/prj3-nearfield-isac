"""Hybrid coarse stage for P1: windows of B3 united with the atoms picked by SOMP.

B3 finds the right region at very low SNR but can miss a weak target next to a strong one;
SOMP does the opposite (its residual exposes the weak target).  Their union is only a larger
*candidate set*: the choice is still made by AP-DML on the joint known-X cost, so P1 is reused
unchanged through its ``coarse`` argument.
"""
from __future__ import annotations

import time

import numpy as np

from nfisac.estimators import P1, FFTMusic
from nfisac.estimators.base import EstResult
from nfisac.estimators.cs import SparseEstimator


class UnionCoarse:
    """fit() returns the B3 targets followed by the SOMP atoms, and the B3 boxes."""

    name = "B3+SOMP"

    def __init__(self, b3: FFTMusic, somp: SparseEstimator) -> None:
        if somp.refine != "none":
            raise ValueError("the SOMP part must be built with refine='none'")
        self.b3, self.somp = b3, somp

    def fit(self, Y: np.ndarray, K: int | None = None, X: np.ndarray | None = None) -> EstResult:
        t0 = time.perf_counter()
        a = self.b3.fit(Y, K)
        b = self.somp.fit(Y, K)
        return EstResult(targets=a.targets + b.targets, runtime_s=time.perf_counter() - t0,
                         extra={"boxes": a.extra["boxes"], "b3": a.targets, "somp": b.targets})


def make_hybrid(cfg, r_min: float, r_max: float, th_min: float, th_max: float) -> P1:
    b3 = FFTMusic(cfg, r_min, r_max, th_min, th_max)
    somp = SparseEstimator(cfg, "somp", r_min, r_max, th_min, th_max, refine="none")
    return P1(cfg, UnionCoarse(b3, somp), r_min=r_min, r_max=r_max)


__all__ = ["UnionCoarse", "make_hybrid"]
