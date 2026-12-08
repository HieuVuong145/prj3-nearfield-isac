"""Computation behind the Streamlit demo (no Streamlit import, so it can be unit-tested).

Everything here calls the public ``nfisac`` API and the experiment builders in
``experiments.common``, so the demo runs exactly the code that produced the report figures.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from experiments.common import (
    REGION,
    build_b3,
    build_music,
    build_p1,
    build_sparse,
    targets_from_spec,
)
from nfisac.config import ArrayCfg, Target
from nfisac.crb import crb, crb_uw
from nfisac.geometry import rt_to_uw, steering, uw_to_rt
from nfisac.grids import cell_u, cell_w
from nfisac.metrics import is_resolved, match, resolution_thresholds, targets_uw
from nfisac.signal import make_waveform, noise_var_from_snr, simulate_echo
from nfisac.spectrum import music_null, signal_subspace

D2R = np.pi / 180
CHUNK = 4096
ALGOS = ("B1-r", "B3", "P1", "SOMP", "SBL")
KNOWN_X = {"P1", "SOMP", "SBL"}


# --------------------------------------------------------------------------- tab 1: focusing
def _steer_chunked(cfg: ArrayCfg, r: np.ndarray, th: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """|a(r_i, th_i)^H ref| / N for many points, in chunks (memory ~ CHUNK * N)."""
    out = np.empty(r.size)
    for s in range(0, r.size, CHUNK):
        A = steering(cfg, r[s:s + CHUNK], th[s:s + CHUNK])
        out[s:s + CHUNK] = np.abs(A.conj().T @ ref) / cfg.N
    return out


def far_steering(cfg: ArrayCfg, theta: float) -> np.ndarray:
    """Planar-wave steering vector [a_far]_n = exp(+j 2pi/lambda n d cos theta)."""
    return steering(cfg, 1.0, theta, mode="far")


def beam_maps(N: int, r0: float, th0_deg: float, extent: float, n: int = 181) -> dict:
    """Normalised gains |a(p)^H w| / N on a Cartesian grid in front of the array.

    The array lies on the x axis centred at the origin; a point at range r and angle theta is
    (x, y) = (r cos theta, r sin theta).  ``w`` is the near-field beam focused at (r0, th0) or
    the far-field beam steered to th0.  Returns x, y axes and the two gain maps (n_y, n_x).
    """
    cfg = ArrayCfg(N)
    th0 = th0_deg * D2R
    x = np.linspace(-extent, extent, n)
    y = np.linspace(0.02 * extent, extent, n)
    X, Y = np.meshgrid(x, y)
    r, th = np.hypot(X, Y).ravel(), np.arctan2(Y, X).ravel()
    near = _steer_chunked(cfg, r, th, steering(cfg, r0, th0)).reshape(X.shape)
    far = _steer_chunked(cfg, r, th, far_steering(cfg, th0)).reshape(X.shape)
    return {"x": x, "y": y, "near": near, "far": far}


def beam_maps_polar(N: int, r0: float, th0_deg: float, r_max: float, half_u_cells: float = 6.0,
                    n: int = 181) -> dict:
    """Same gains on a (theta, r) grid zoomed on +-half_u_cells angle cells around th0.

    Returns theta axis [deg] (ascending), r axis [m] and the maps (n_r, n_theta).
    """
    cfg = ArrayCfg(N)
    th0 = th0_deg * D2R
    u = np.cos(th0) + np.linspace(-half_u_cells, half_u_cells, n) * cell_u(cfg)
    th = np.sort(np.arccos(np.clip(u, -1.0, 1.0)))
    r = np.linspace(1.0, r_max, n)
    TH, R = np.meshgrid(th, r)
    near = _steer_chunked(cfg, R.ravel(), TH.ravel(), steering(cfg, r0, th0)).reshape(R.shape)
    far = _steer_chunked(cfg, R.ravel(), TH.ravel(), far_steering(cfg, th0)).reshape(R.shape)
    return {"theta": np.rad2deg(th), "r": r, "near": near, "far": far}


def range_cut(N: int, r0: float, th0_deg: float, r_axis: np.ndarray) -> dict:
    """Gains along the steering direction th0 as a function of range."""
    cfg = ArrayCfg(N)
    th0 = th0_deg * D2R
    th = np.full_like(r_axis, th0)
    return {"r": r_axis,
            "near": _steer_chunked(cfg, r_axis, th, steering(cfg, r0, th0)),
            "far": _steer_chunked(cfg, r_axis, th, far_steering(cfg, th0))}


def focus_interval(r_axis: np.ndarray, gain: np.ndarray, r0: float, level: float = 0.5) -> tuple:
    """Contiguous range interval around r0 where gain >= level (np.inf if it reaches the end)."""
    i0 = int(np.argmin(np.abs(r_axis - r0)))
    lo = i0
    while lo > 0 and gain[lo - 1] >= level:
        lo -= 1
    hi = i0
    while hi < r_axis.size - 1 and gain[hi + 1] >= level:
        hi += 1
    r_hi = np.inf if hi == r_axis.size - 1 else float(r_axis[hi])
    return float(r_axis[lo]), r_hi


def predicted_focus(N: int, r0: float, th0_deg: float) -> tuple:
    """Interval [1/(w0 + cell_w), 1/(w0 - cell_w)] predicted by the range cell at (r0, th0)."""
    cfg = ArrayCfg(N)
    cw = cell_w(cfg, th0_deg * D2R, r_ref=r0)
    w0 = 1.0 / r0
    return 1.0 / (w0 + cw), (1.0 / (w0 - cw) if w0 > cw else np.inf)


def upsilon(N: int, r: float, th_deg: float) -> float:
    """USW validity Upsilon = min_n |a_n|^2 / max_n |a_n|^2 with |a_n| ∝ 1/r_n (Lu-Zeng)."""
    cfg = ArrayCfg(N)
    nd = cfg.n * cfg.d
    rn = np.sqrt(r**2 + nd**2 - 2 * r * nd * np.cos(th_deg * D2R))
    return float((rn.min() / rn.max()) ** 2)


def array_facts(N: int, r0: float, th0_deg: float) -> dict:
    cfg = ArrayCfg(N)
    cw = cell_w(cfg, th0_deg * D2R, r_ref=r0)
    return {"D": cfg.D, "rayleigh": cfg.rayleigh, "fresnel_min": 1.2 * cfg.D,
            "cell_u": cell_u(cfg), "cell_w": cw, "r_focus_max": 1.0 / cw,
            "upsilon": upsilon(N, r0, th0_deg)}


# --------------------------------------------------------------------------- tab 2: estimation
def scene(kind: str, r0: float, th0_deg: float, d_cells: float, N: int,
          custom: list[tuple[float, float]] | None = None) -> list[tuple]:
    """Target spec [(r, theta_deg, phase)] for the chosen layout.

    "range": two targets at the same angle, d_cells range cells apart (as in F4);
    "angle": two targets at the same range, d_cells angle cells apart (as in F5);
    "custom": the (r, theta_deg) list given.  Cells are cell_u and cell_w(90 deg), the
    convention of every experiment.
    """
    cfg = ArrayCfg(N)
    if kind == "range":
        dw = d_cells * cell_w(cfg)
        return [(1 / (1 / r0 - dw / 2), th0_deg, 0.0), (1 / (1 / r0 + dw / 2), th0_deg, 0.0)]
    if kind == "angle":
        u0, du = np.cos(th0_deg * D2R), d_cells * cell_u(cfg)
        return [(r0, float(np.rad2deg(np.arccos(u0 - du / 2))), 0.0),
                (r0, float(np.rad2deg(np.arccos(u0 + du / 2))), 0.0)]
    if kind == "custom":
        return [(float(r), float(t), 0.0) for r, t in (custom or [])]
    raise ValueError(kind)


def music_grid_spec(targets: list[Target], N: int) -> tuple:
    """Local B1-r window around the targets, the rule of F4/F5 extended to any layout."""
    cfg = ArrayCfg(N)
    cu, cw = cell_u(cfg), cell_w(cfg)
    uw = targets_uw(targets)
    su = (uw[:, 0].max() - uw[:, 0].min()) / cu
    sw = (uw[:, 1].max() - uw[:, 1].min()) / cw
    u_c, w_c = uw.mean(axis=0)
    return ("roi", float(u_c), float(w_c), float(max(8.0, su / 2 + 6)), float(max(3.0, sw / 2 + 3)))


@dataclass
class AlgoOut:
    name: str
    targets: list[Target] = field(default_factory=list)
    runtime_s: float = np.nan
    resolved: bool = False
    err_cells: np.ndarray | None = None   # (K, 2) |du|/cell_u, |dw|/cell_w per true target
    error: str | None = None


@dataclass
class Trial:
    N: int
    T: int
    snr_db: float
    truth: list[Target]
    Y: np.ndarray
    X: np.ndarray
    algos: dict[str, AlgoOut]
    thr_cells: np.ndarray          # (K, 2) resolution thresholds per true target
    crb_cells: np.ndarray          # (K, 2) sqrt CRB of (u, w) in cells
    grid_spec: tuple


def run_trial(N: int, T: int, snr_db: float, spec: list[tuple], algos: tuple, seed: int) -> Trial:
    """One trial with the same simulation chain as experiments.common.trial_algos.

    Reflection phases are redrawn uniformly (spec §1.3), |beta| = 1, orthogonal waveform.
    """
    cfg = ArrayCfg(N)
    rng = np.random.default_rng(seed)
    spec = [(t[0], t[1], float(rng.uniform(0, 2 * np.pi)), *t[3:]) for t in spec]
    truth = targets_from_spec(spec)
    K = len(truth)
    X = make_waveform(cfg, T, kind="orth", rng=rng)
    sigma2 = noise_var_from_snr(snr_db)
    Y = simulate_echo(cfg, truth, X, sigma2, rng)
    cu, cw = cell_u(cfg), cell_w(cfg)
    gspec = music_grid_spec(truth, N)
    out: dict[str, AlgoOut] = {}
    for name in algos:
        o = AlgoOut(name)
        try:
            if name == "B1-r":
                res = build_music(N, gspec, True).fit(Y, K)
            elif name == "B3":
                res = build_b3(N, REGION).fit(Y, K)
            elif name == "P1":
                res = build_p1(N, REGION).fit(Y, K, X)
            elif name in ("SOMP", "SBL"):
                res = build_sparse(N, name.lower(), REGION).fit(Y, K, X)
            else:
                raise ValueError(name)
            o.runtime_s = res.runtime_s      # estimator time only, as in F7 (builders cached)
            o.targets = [t for t in res.targets if np.isfinite(t.r) and np.isfinite(t.theta)]
            o.resolved = bool(is_resolved(o.targets, truth, cu, cw))
            o.err_cells = matched_cells(o.targets, truth, cu, cw)
        except Exception as exc:  # shown in the table instead of crashing the page
            o.error = f"{type(exc).__name__}: {exc}"
        out[name] = o
    cr = crb(cfg, truth, np.eye(N) / N, T, sigma2)
    C = crb_uw(cr, truth)
    sd = np.sqrt(np.clip(np.diag(C), 0, None))
    crb_cells = np.column_stack([sd[:K] / cu, sd[K:] / cw])
    return Trial(N, T, snr_db, truth, Y, X, out, resolution_thresholds(truth, cu, cw), crb_cells, gspec)


def matched_cells(est: list[Target], truth: list[Target], cu: float, cw: float) -> np.ndarray:
    """|du|, |dw| in cells for each true target after Hungarian matching (NaN if unmatched)."""
    err = np.full((len(truth), 2), np.nan)
    it, ie = match(est, truth, cu, cw)
    if it.size:
        d = np.abs(targets_uw([truth[i] for i in it]) - targets_uw([est[j] for j in ie]))
        err[it] = d / np.array([cu, cw])
    return err


def view_window(truth: list[Target], N: int, margin: float = 3.0) -> tuple:
    """Centre (u_c, w_c) and half widths (in cells) of the map shown around the targets."""
    cfg = ArrayCfg(N)
    cu, cw = cell_u(cfg), cell_w(cfg)
    uw = targets_uw(truth)
    u_c, w_c = uw.mean(axis=0)
    hu = max(4.0, (uw[:, 0].max() - uw[:, 0].min()) / cu / 2 + margin)
    hw = max(4.0, (uw[:, 1].max() - uw[:, 1].min()) / cw / 2 + margin)
    hw = min(hw, (w_c - 1 / REGION[1]) / cw)   # keep r <= 60 m (w > 0)
    return float(u_c), float(w_c), hu, hw


def cost_map(trial: Trial, kind: str, n: int = 161) -> dict:
    """Map on a (du, dw) grid in cells around the targets, in dB relative to its maximum.

    kind = "dml":   single-target known-X ML statistic g(u, w) = |a^H Q a*|^2 / (T N a^T R_x a*),
                    the scan P1 starts from (Q = Y X^H, R_x = X X^H / T);
    kind = "music": 2D MUSIC pseudo-spectrum 1 / (N - ||U_s^H a||^2), U_s from Y Y^H / T.
    """
    cfg = ArrayCfg(trial.N)
    cu, cw = cell_u(cfg), cell_w(cfg)
    u_c, w_c, hu, hw = view_window(trial.truth, trial.N)
    du = np.linspace(-hu, hu, n)
    dw = np.linspace(-hw, hw, n)
    U, W = np.meshgrid(u_c + du * cu, w_c + dw * cw, indexing="xy")   # (n_w, n_u)
    U = np.clip(U, -1.0, 1.0)
    r, th = uw_to_rt(U.ravel(), W.ravel())
    K = len(trial.truth)
    vals = np.empty(r.size)
    if kind == "dml":
        Q = trial.Y @ trial.X.conj().T
        R = trial.X @ trial.X.conj().T / trial.T
    elif kind == "music":
        Us, _ = signal_subspace(trial.Y @ trial.Y.conj().T / trial.T, K)
    else:
        raise ValueError(kind)
    for s in range(0, r.size, CHUNK):
        A = steering(cfg, r[s:s + CHUNK], th[s:s + CHUNK])
        if kind == "dml":
            Ac = A.conj()
            b = np.sum(Ac * (Q @ Ac), axis=0)
            h = np.real(np.sum(A * (R @ Ac), axis=0))
            vals[s:s + CHUNK] = np.abs(b) ** 2 / (trial.T * cfg.N * h)
        else:
            vals[s:s + CHUNK] = 1.0 / np.maximum(music_null(Us, A), 1e-12)
    vals = vals.reshape(U.shape)
    db = 10 * np.log10(np.maximum(vals / vals.max(), 1e-6))
    R_m, TH = r.reshape(U.shape), np.rad2deg(th).reshape(U.shape)
    return {"du": du, "dw": dw, "db": db, "r": R_m, "theta": TH, "u_c": u_c, "w_c": w_c,
            "cu": cu, "cw": cw}


def to_cells(targets: list[Target], m: dict) -> np.ndarray:
    """(K, 2) offsets (du, dw) in cells relative to the map centre."""
    uw = targets_uw(targets)
    return np.column_stack([(uw[:, 0] - m["u_c"]) / m["cu"], (uw[:, 1] - m["w_c"]) / m["cw"]])


__all__ = ["ALGOS", "KNOWN_X", "Trial", "array_facts", "beam_maps", "beam_maps_polar", "cost_map", "focus_interval",
           "predicted_focus", "range_cut", "rt_to_uw", "run_trial", "scene", "to_cells", "upsilon"]
