"""Theory audit: the library against the equations of the reference papers, re-implemented
independently here (own geometry, own finite differences, the papers' notation).

  [WML]  Z. Wang, X. Mu, Y. Liu, "Near-field integrated sensing and communications",
         arXiv:2302.01153 (paper/baibao2.pdf): eqs. (1), (4), (5), (7), (25)-(29).
  [HXZ]  H. Hua, J. Xu, R. Zhang, "Near-field ISAC with extremely large-scale antenna
         array", arXiv:2407.17237: echo model (5)-(7).
  [LZ]   H. Lu, Y. Zeng et al., "A tutorial on near-field XL-MIMO communications towards
         6G", arXiv:2310.11044: Fresnel expansion (13), Cui-Dai codebook coherence (81).
  [QGS]  K. Qu, S. Guo, N. Saeed, arXiv:2308.06455: Rayleigh distance (1) = max phase
         error pi/8.
  Slepian-Bangs (Kay, vol. I, eq. 15.52); Wilson interval (scipy.stats.binomtest).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.stats import binomtest

from nfisac.config import ArrayCfg, Target
from nfisac.crb import crb, crb_uw, fim
from nfisac.estimators.refine_dml import KnownXCost
from nfisac.geometry import steering
from nfisac.grids import cell_u, cell_w
from nfisac.metrics import wilson_ci
from nfisac.signal import simulate_echo
from nfisac.spectrum import music_null, signal_subspace

D2R = np.pi / 180


def _paper_distances(cfg: ArrayCfg, r: float, theta: float) -> np.ndarray:
    """[WML] (1): element n at s_n = [n d, 0], target at [r cos(theta), r sin(theta)]."""
    s = np.c_[cfg.n * cfg.d, np.zeros(cfg.N)]
    p = np.array([r * np.cos(theta), r * np.sin(theta)])
    return np.linalg.norm(p[None, :] - s, axis=1)


def test_steering_matches_paper_geometry():
    """[WML] (4) near-field and (5) far-field array responses, from explicit 2-D geometry."""
    cfg = ArrayCfg(129)
    k = 2 * np.pi / cfg.lam
    for r, th in ((3.0, 30 * D2R), (10.0, 60 * D2R), (10.0, 90 * D2R), (40.0, 135 * D2R)):
        a_paper = np.exp(-1j * k * (_paper_distances(cfg, r, th) - r))
        assert np.max(np.abs(steering(cfg, r, th) - a_paper)) < 1e-9
        a_far = np.exp(-1j * k * (-cfg.n * cfg.d * np.cos(th)))
        assert np.max(np.abs(steering(cfg, r, th, mode="far") - a_far)) < 1e-12


def test_rayleigh_distance_is_pi_over_8_phase_error():
    """[QGS] (1): at r = 2 D^2 / lambda the planar-wave model errs by pi/8 at the array edge."""
    cfg = ArrayCfg(257)
    ae = steering(cfg, cfg.rayleigh, np.pi / 2)
    af = steering(cfg, cfg.rayleigh, np.pi / 2, mode="far")
    err = np.max(np.abs(np.angle(ae * af.conj())))
    assert abs(err - np.pi / 8) < 1e-3 * np.pi / 8
    assert abs(cfg.rayleigh - 350.84) < 0.01  # N = 257, 28 GHz, d = lambda/2: D = 1.371 m


def test_fresnel_phase_error_is_third_order():
    """[LZ] (13): the second-order (Fresnel) expansion leaves an O(D^3 / r^2) phase error."""
    cfg = ArrayCfg(257)
    th = 60 * D2R
    e = []
    for r in (5.0, 10.0, 20.0, 40.0):
        ae, af = steering(cfg, r, th), steering(cfg, r, th, mode="fresnel")
        e.append(np.max(np.abs(np.angle(ae * af.conj()))))
    slope = np.polyfit(np.log([5, 10, 20, 40]), np.log(e), 1)[0]
    assert abs(slope + 2.0) < 0.1


def test_echo_model_matches_hua_xu_zhang():
    """[HXZ] (5)-(7) with absolute phases and free-space amplitudes lambda / (4 pi ||l - l_n||)
    equals the library model with amplitude=True up to one complex factor per target, which
    is absorbed in beta ([WML] (2): beta = beta_tilde exp(-j 2 pi r / lambda))."""
    cfg = ArrayCfg(65)
    nu = 2 * np.pi / cfg.lam
    rng = np.random.default_rng(0)
    X = (rng.standard_normal((65, 40)) + 1j * rng.standard_normal((65, 40))) / np.sqrt(2)
    r, th, b = 4.0, 70 * D2R, 0.7 - 0.2j
    dist = _paper_distances(cfg, r, th)
    v = cfg.lam / (4 * np.pi * dist) * np.exp(-1j * nu * dist)   # (6) = (7): monostatic
    Y_paper = b * np.outer(v, v) @ X
    scale = (cfg.lam / (4 * np.pi * r)) ** 2 * np.exp(-2j * nu * r)
    Y_lib = simulate_echo(cfg, [Target(r, th, b * scale)], X, 0.0, amplitude=True)
    assert np.max(np.abs(Y_lib - Y_paper)) < 1e-9 * np.max(np.abs(Y_paper))


def test_round_trip_channel_is_symmetric_a_aT():
    """[WML] (7): G = beta a a^T; with X = I the noiseless echo is G itself (symmetric)."""
    cfg = ArrayCfg(33)
    tg = [Target(6.0, 80 * D2R, 1.0 + 0.5j), Target(9.0, 100 * D2R, -0.3j)]
    G = simulate_echo(cfg, tg, np.eye(33, dtype=complex), 0.0)
    assert np.allclose(G, G.T)
    G_ref = sum(t.beta * np.outer(steering(cfg, t.r, t.theta), steering(cfg, t.r, t.theta)) for t in tg)
    assert np.allclose(G, G_ref)


def test_fim_equals_wang_mu_liu_closed_form():
    """[WML] (25)-(29), K = 1, implemented literally with finite-difference G_tilde derivatives
    and a non-white R_x; then CRB = (J11 - J12 J22^-1 J12^T)^-1 against nfisac.crb."""
    cfg = ArrayCfg(65)
    rng = np.random.default_rng(1)
    T = 80
    X = rng.standard_normal((65, T)) + 1j * rng.standard_normal((65, T))
    X[:5] *= 4.0                                            # coloured transmit covariance
    Rx = X @ X.conj().T / T
    r, th, b, s2 = 7.0, 75 * D2R, 0.6 + 0.8j, 0.3

    def Gt(rr, tt):
        a = steering(cfg, rr, tt)
        return np.outer(a, a)

    hr, ht = 1e-6, 1e-7
    G = Gt(r, th)
    Gd = {"r": (Gt(r + hr, th) - Gt(r - hr, th)) / (2 * hr),
          "t": (Gt(r, th + ht) - Gt(r, th - ht)) / (2 * ht)}
    c = 2 * T / s2

    def tr(A, B):  # tr(A Rx B^H)
        return np.trace(A @ Rx @ B.conj().T)

    J = np.zeros((4, 4))
    for i, li in enumerate("rt"):
        for j, pj in enumerate("rt"):
            J[i, j] = c * abs(b) ** 2 * np.real(tr(Gd[pj], Gd[li]))              # (26)
        J[i, 2] = J[2, i] = c * np.real(np.conj(b) * tr(G, Gd[li]))             # (27)
        J[i, 3] = J[3, i] = c * np.real(1j * np.conj(b) * tr(G, Gd[li]))        # (28)
    J[2, 2] = J[3, 3] = c * np.real(tr(G, G))                                   # (29)

    tg = [Target(r, th, b)]
    J_lib = fim(cfg, tg, Rx, T, s2)
    assert np.max(np.abs(J_lib - J)) < 1e-5 * np.max(np.abs(J))
    J11, J12, J22 = J[:2, :2], J[:2, 2:], J[2:, 2:]
    C_paper = np.linalg.inv(J11 - J12 @ np.linalg.solve(J22, J12.T))
    C_lib = crb(cfg, tg, Rx, T, s2).C_rt[0]
    assert np.allclose(C_lib, C_paper, rtol=1e-5)


def test_fim_equals_slepian_bangs_multi_target():
    """Generic Slepian-Bangs J = (2 / sigma^2) Re(dmu^H dmu), mu = vec(sum beta a a^T X), with a
    numerically differentiated mean, K = 2, T < N, arbitrary X (no R_x shortcut)."""
    cfg = ArrayCfg(33)
    rng = np.random.default_rng(2)
    X = rng.standard_normal((33, 24)) + 1j * rng.standard_normal((33, 24))
    s2 = 0.5
    p0 = np.array([5.0, 6.5, 80 * D2R, 95 * D2R, 1.0, -0.4, 0.3, 0.9])  # r, theta, Re b, Im b

    def mu(p):
        tg = [Target(p[k], p[2 + k], complex(p[4 + k], p[6 + k])) for k in range(2)]
        return simulate_echo(cfg, tg, X, 0.0).ravel()

    h = np.array([1e-6, 1e-6, 1e-7, 1e-7, 1e-6, 1e-6, 1e-6, 1e-6])
    D = np.stack([(mu(p0 + h[i] * np.eye(8)[i]) - mu(p0 - h[i] * np.eye(8)[i])) / (2 * h[i])
                  for i in range(8)], axis=1)
    J_sb = 2 / s2 * np.real(D.conj().T @ D)
    tg = [Target(p0[k], p0[2 + k], complex(p0[4 + k], p0[6 + k])) for k in range(2)]
    J_lib = fim(cfg, tg, X @ X.conj().T / 24, 24, s2)
    assert np.max(np.abs(J_lib - J_sb)) < 1e-5 * np.max(np.abs(J_sb))


def _fresnel_cell_w(cfg: ArrayCfg, theta: float, mu: float = 0.5) -> float:
    """[LZ] (81) on one angle: |1/N sum_n exp(j pi (n d)^2 sin^2(theta) dw / lambda)| = mu."""
    nd2 = (cfg.n * cfg.d) ** 2
    s2 = np.sin(theta) ** 2

    def f(dw):
        return abs(np.mean(np.exp(1j * np.pi * nd2 * s2 * dw / cfg.lam))) - mu

    hi = 1e-5
    while f(hi) > 0:
        hi *= 1.2
    return brentq(f, hi / 1.2, hi, xtol=1e-14)


def test_cells_match_cui_dai_coherence():
    """Range cell (exact-model bisection) vs the Cui-Dai Fresnel coherence [LZ] (81); angle cell
    2/N = first null of the far-field coherence |1/N sum exp(j pi n du)|."""
    for N in (129, 257, 513):
        cfg = ArrayCfg(N)
        for th in (90, 60):
            rel = cell_w(cfg, th * D2R) / _fresnel_cell_w(cfg, th * D2R) - 1
            assert abs(rel) < 0.015, (N, th, rel)
        assert abs(cell_u(cfg) - 2 / N) < 1e-15
        assert abs(np.mean(np.exp(1j * np.pi * cfg.n * cell_u(cfg)))) < 1e-12


def test_resolution_scaling_laws():
    """Theory behind H1/H5: the w-cell does not depend on r0 (so the range cell is r0^2 cell_w),
    cell_w ~ N^-2, and the single-target bounds sqrt(CRB_u) ~ N^-1.5, sqrt(CRB_w) ~ N^-2.5."""
    cfg = ArrayCfg(257)
    cws = [cell_w(cfg, np.pi / 2, r_ref=r) for r in (5.0, 10.0, 15.0, 30.0)]
    assert (max(cws) - min(cws)) / np.mean(cws) < 0.015
    Ns = np.array([129, 257, 513])
    su, sw, cw = [], [], []
    for N in Ns:
        c = ArrayCfg(N)
        tg = [Target(10.0, np.pi / 2, 1.0)]
        C = crb_uw(crb(c, tg, np.eye(N) / N, 512, 1.0), tg)
        su.append(np.sqrt(C[0, 0]))
        sw.append(np.sqrt(C[1, 1]))
        cw.append(cell_w(c))
    slope = {k: np.polyfit(np.log(Ns), np.log(v), 1)[0] for k, v in (("u", su), ("w", sw), ("cw", cw))}
    assert abs(slope["u"] + 1.5) < 0.02
    assert abs(slope["w"] + 2.5) < 0.02
    assert abs(slope["cw"] + 2.0) < 0.02


def test_known_x_ml_cost_is_projection():
    """refine_dml: g = y^H Phi (Phi^H Phi)^-1 Phi^H y and beta_hat = LS, Phi_k = vec(a_k a_k^T X)."""
    cfg = ArrayCfg(17)
    rng = np.random.default_rng(3)
    X = rng.standard_normal((17, 12)) + 1j * rng.standard_normal((17, 12))
    tg = [Target(4.0, 85 * D2R, 1.0), Target(5.0, 95 * D2R, 0.5j)]
    Y = simulate_echo(cfg, tg, X, 0.2, rng)
    u, w = np.array([0.05, -0.1]), np.array([0.24, 0.21])
    A = steering(cfg, 1 / w, np.arccos(u))
    Phi = np.stack([(np.outer(A[:, k], A[:, k]) @ X).ravel() for k in range(2)], axis=1)
    y = Y.ravel()
    b_ls = np.linalg.lstsq(Phi, y, rcond=None)[0]
    g_ref = np.real(np.vdot(y, Phi @ b_ls))
    g, b = KnownXCost(cfg, Y, X).g(u, w)
    assert abs(g - g_ref) < 1e-9 * g_ref
    assert np.allclose(b, b_ls)


def test_music_signal_subspace_is_span_of_steering_vectors():
    """[WML] App. A: noiseless R_y = G R_x G^H has signal subspace span{a_k}, so the null
    spectrum vanishes at the targets, also for a pair 0.5 cell apart."""
    cfg = ArrayCfg(65)
    rng = np.random.default_rng(4)
    from nfisac.signal import make_waveform

    X = make_waveform(cfg, 128, kind="orth", rng=rng)
    w0, dw = 0.1, 0.5 * cell_w(cfg)
    tg = [Target(1 / (w0 - dw / 2), np.pi / 2, 1.0), Target(1 / (w0 + dw / 2), np.pi / 2, np.exp(1j))]
    Y = simulate_echo(cfg, tg, X, 0.0)
    Us, _ = signal_subspace(Y @ Y.conj().T / 128, 2)
    A = steering(cfg, np.array([t.r for t in tg]), np.array([t.theta for t in tg]))
    Qa, _ = np.linalg.qr(A)
    cosines = np.linalg.svd(Us.conj().T @ Qa, compute_uv=False)   # principal angles
    assert np.min(cosines) > 1 - 1e-10
    assert np.max(music_null(Us, A)) < 1e-8 * cfg.N


def test_wilson_interval_matches_scipy():
    for k, n in ((0, 20), (7, 20), (19, 20), (180, 200), (200, 200)):
        ci = binomtest(k, n).proportion_ci(confidence_level=0.95, method="wilson")
        lo, hi = wilson_ci(k, n)
        assert abs(lo - ci.low) < 1e-9 and abs(hi - ci.high) < 1e-9
