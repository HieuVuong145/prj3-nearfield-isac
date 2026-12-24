"""Static clutter: many weak point scatterers spread over the search region, and its removal.

The clutter obeys the same echo model as the targets, Y_c = sum_m gamma_m c_m c_m^T X.
``scr_db`` is the power of one unit target over the *total* clutter power (sum |gamma_m|^2).

Background subtraction: a reference echo recorded without the targets (same X) is subtracted.
It removes static clutter but doubles the noise power (+3 dB); ``drift`` models clutter that
changed between the two recordings, gamma_m -> gamma_m (1 + drift * CN(0, 1)).
"""
from __future__ import annotations

import numpy as np

from nfisac.config import Target


def draw_clutter(rng: np.random.Generator, scr_db: float, n: int = 20,
                 region: tuple = (3.0, 60.0, 30.0, 150.0)) -> list[Target]:
    """n scatterers, uniform in (u, w) over the region, CN amplitudes scaled to the exact SCR."""
    r0, r1, t0, t1 = region
    u = rng.uniform(np.cos(np.deg2rad(t1)), np.cos(np.deg2rad(t0)), n)
    w = rng.uniform(1 / r1, 1 / r0, n)
    g = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    g *= np.sqrt(10 ** (-scr_db / 10) / np.sum(np.abs(g) ** 2))
    return [Target(1 / wi, float(np.arccos(ui)), complex(gi)) for ui, wi, gi in zip(u, w, g, strict=True)]


def drifted(rng: np.random.Generator, clutter: list[Target], drift: float) -> list[Target]:
    z = (rng.standard_normal(len(clutter)) + 1j * rng.standard_normal(len(clutter))) / np.sqrt(2)
    return [Target(c.r, c.theta, complex(c.beta * (1 + drift * zi))) for c, zi in zip(clutter, z, strict=True)]


__all__ = ["draw_clutter", "drifted"]
