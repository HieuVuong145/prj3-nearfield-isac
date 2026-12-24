"""Tests for B3 (#18), known-X DML (#19), AP-DML (#20), P1 (#21) and the LS channel (#22)."""
from __future__ import annotations

import numpy as np
import pytest

from nfisac.config import ArrayCfg, Target
from nfisac.crb import crb
from nfisac.estimators import P1, FFTMusic, Music2D, ls_channel
from nfisac.estimators.ap_dml import ap_dml
from nfisac.estimators.b3_fft import fft_angle_spectrum
from nfisac.estimators.refine_dml import KnownXCost, joint_refine
from nfisac.geometry import steering
from nfisac.grids import cell_u, cell_w, roi_grid
from nfisac.metrics import is_resolved, matched_errors, rmse
from nfisac.signal import make_waveform, noise_var_from_snr, sample_cov, simulate_echo

D2R = np.pi / 180


@pytest.fixture(scope="module")
def cfg() -> ArrayCfg:
    return ArrayCfg(N=129)


@pytest.fixture(scope="module")
def cfg257() -> ArrayCfg:
    return ArrayCfg(N=257)


def _data(cfg, tg, snr, rng, T=256, kind="orth", **kw):
    X = make_waveform(cfg, T, kind=kind, rng=rng, **kw)
    sigma2 = noise_var_from_snr(snr) if snr is not None else 0.0
    return simulate_echo(cfg, tg, X, sigma2, rng), X


# ----------------------------------------------------------------- known-X cost (#19)
def test_knownx_gradient_matches_finite_difference(cfg):
    rng = np.random.default_rng(0)
    tg = [Target(10.0, 1.4, 1.0), Target(13.0, 1.5, np.exp(1j))]
    Y, X = _data(cfg, tg, 0.0, rng, kind="iso")
    c = KnownXCost(cfg, Y, X)
    for _ in range(10):
        u = np.cos(rng.uniform(1.2, 1.9, 2))
        w = 1 / rng.uniform(5, 30, 2)
        _, gu, gw = c.f_grad(u, w)
        for k in range(2):
            for arr, g, h in ((u, gu, 1e-7), (w, gw, 1e-8)):
                e = np.zeros(2)
                e[k] = h
                fp = c.f(u + e, w) if arr is u else c.f(u, w + e)
                fm = c.f(u - e, w) if arr is u else c.f(u, w - e)
                fd = (fp - fm) / (2 * h)
                assert abs(g[k] - fd) <= 1e-5 * max(abs(fd), 1e-3)


def test_knownx_noiseless_exact(cfg):
    """Without noise the true parameters explain all the energy and beta is recovered."""
    tg = [Target(10.0, 1.4, 0.8 + 0.3j), Target(13.0, 1.5, -0.5j)]
    Y, X = _data(cfg, tg, None, np.random.default_rng(1), kind="iso")
    c = KnownXCost(cfg, Y, X)
    u = np.cos([1.4, 1.5])
    w = 1 / np.array([10.0, 13.0])
    assert c.f(u, w) < 1e-10
    np.testing.assert_allclose(c.g(u, w)[1], [0.8 + 0.3j, -0.5j], atol=1e-8)


def test_conditional_scan_matches_direct(cfg):
    rng = np.random.default_rng(2)
    tg = [Target(10.0, 1.4), Target(13.0, 1.5, np.exp(1j))]
    Y, X = _data(cfg, tg, 0.0, rng, kind="iso")
    c = KnownXCost(cfg, Y, X)
    C = steering(cfg, np.array([11.0, 9.0, 20.0]), np.array([1.3, 1.45, 1.6]))
    A1 = steering(cfg, np.array([10.0]), np.array([1.4]))
    direct = [c.g(np.cos([1.4, t]), 1 / np.array([10.0, r]))[0] for r, t in ((11.0, 1.3), (9.0, 1.45), (20.0, 1.6))]
    np.testing.assert_allclose(c.conditional_scan(A1, C), direct, rtol=1e-9)
    single = [c.g(np.cos([t]), 1 / np.array([r]))[0] for r, t in ((11.0, 1.3), (9.0, 1.45), (20.0, 1.6))]
    np.testing.assert_allclose(c.conditional_scan(A1[:, :0], C), single, rtol=1e-9)
    assert c.conditional_scan(A1, A1)[0] == -np.inf  # collinear candidate


def test_joint_refine_monotone(cfg):
    rng = np.random.default_rng(3)
    tg = [Target(10.0, 1.4), Target(12.0, 1.45, np.exp(2j))]
    Y, X = _data(cfg, tg, 0.0, rng)
    c = KnownXCost(cfg, Y, X)
    u0 = np.cos([1.4, 1.45]) + 0.3 * cell_u(cfg)
    w0 = 1 / np.array([10.0, 12.0]) - 0.2 * cell_w(cfg)
    hist: list = []
    u, w, info = joint_refine(c, u0, w0, cell_u(cfg), cell_w(cfg), history=hist)
    assert np.all(np.diff(hist) <= 1e-12)
    assert hist[-1] < hist[0]
    assert np.all(np.abs(u - np.cos([1.4, 1.45])) < 0.1 * cell_u(cfg))


# ----------------------------------------------------------------- AP-DML (#20)
def test_ap_dml_monotone_and_converges(cfg):
    rng = np.random.default_rng(4)
    tg = [Target(10.0, 90 * D2R), Target(12.0, 90 * D2R, np.exp(1j))]
    Y, X = _data(cfg, tg, 0.0, rng)
    c = KnownXCost(cfg, Y, X)
    g = roi_grid(cfg, 0.0, 1 / 11, 2, 2, ov_u=4, ov_w=4)
    uc, wc = g.flat_uw()
    idx, info = ap_dml(c, uc, wc, 2)
    assert info["cycles"] <= 10
    assert np.all(np.diff(info["g_history"]) >= -1e-9 * info["g_history"][0])
    assert len(set(idx.tolist())) == 2


# ----------------------------------------------------------------- B3 (#18)
def test_fft_angle_spectrum_matches_beamforming(cfg):
    rng = np.random.default_rng(5)
    Y, _ = _data(cfg, [Target(10.0, 1.2)], 0.0, rng)
    R = sample_cov(Y)
    u, p = fft_angle_spectrum(cfg, R)
    i = np.array([2, 50, 200, 300])
    A = steering(cfg, np.full(i.size, 1e9), np.arccos(u[i]), mode="far")
    np.testing.assert_allclose(p[i], np.real(np.sum(A.conj() * (R @ A), axis=0)), rtol=1e-9)


def test_b3_reproduces_paper_scenario():
    """B3 scenario K = 4 (M = 512 -> N = 513, 30 GHz): (3 m, 6°), (4 m, 7°), (5 m, 8°), (32 m, 20°)
    from broadside, i.e. theta = 84, 83, 82, 70 deg here.  T = 200 < N as in the paper.
    Note: 3 m lies below 1.2 D ~ 3.07 m (amplitude variation ignored, as in the paper)."""
    cfg = ArrayCfg(513, fc=30e9)
    tg = [Target(3.0, 84 * D2R), Target(4.0, 83 * D2R, np.exp(1j)),
          Target(5.0, 82 * D2R, np.exp(2j)), Target(32.0, 70 * D2R, np.exp(3j))]
    rng = np.random.default_rng(0)
    Y, _ = _data(cfg, tg, 0.0, rng, T=200, kind="iso")
    est = FFTMusic(cfg, 2.0, 40.0, 50 * D2R, 110 * D2R, ov_u=4, ov_w=4)
    with pytest.warns(UserWarning):
        res = est.fit(Y, 4)
    e = matched_errors(res.targets, tg, cell_u(cfg), cell_w(cfg))
    assert e is not None
    assert np.all(np.abs(e[:, 2]) < 0.5 * cell_u(cfg)) and np.all(np.abs(e[:, 3]) < 0.5 * cell_w(cfg))


# ----------------------------------------------------------------- P1 (#21)
def test_p1_single_target_efficient(cfg257):
    """P1 reaches the known-X CRB (RMSE <= 1.5 sqrt(CRB)), unlike blind MUSIC (~1.4)."""
    tg = [Target(15.0, 60 * D2R)]
    p1 = P1(cfg257, FFTMusic(cfg257, 3, 60, 30 * D2R, 150 * D2R))
    errs = []
    for s in range(30):
        Y, X = _data(cfg257, tg, -10.0, np.random.default_rng(s), T=512)
        errs.append(matched_errors(p1.fit(Y, 1, X).targets, tg, cell_u(cfg257), cell_w(cfg257))[0])
    rm = rmse(np.array(errs))
    c = crb(cfg257, tg, np.eye(257) / 257, 512, noise_var_from_snr(-10.0))
    assert rm[0] <= 1.5 * c.sqrt_crb_r[0]
    assert rm[1] <= 1.5 * c.sqrt_crb_theta[0]


def test_p1_resolves_subcell_pair_where_music_fails(cfg257):
    """Same angle, 0.5 range cell apart, SNR -10 dB: P_res(P1) - P_res(B1-r) >= 0.5."""
    cu, cw = cell_u(cfg257), cell_w(cfg257)
    dw = 0.5 * cw
    p1 = P1(cfg257, FFTMusic(cfg257, 3, 60, 30 * D2R, 150 * D2R))
    b1r = Music2D(cfg257, roi_grid(cfg257, 0.0, 0.1, 8, 3.25), refine=True)
    ok_p1 = ok_b1 = 0
    n = 12
    for s in range(n):
        rng = np.random.default_rng(100 + s)
        tg = [Target(1 / (0.1 - dw / 2), np.pi / 2), Target(1 / (0.1 + dw / 2), np.pi / 2, np.exp(1j * rng.uniform(0, 6.3)))]
        Y, X = _data(cfg257, tg, -10.0, rng, T=512)
        ok_p1 += is_resolved(p1.fit(Y, 2, X).targets, tg, cu, cw)
        ok_b1 += is_resolved(b1r.fit(Y, 2).targets, tg, cu, cw)
    assert (ok_p1 - ok_b1) / n >= 0.5


# ----------------------------------------------------------------- LS channel (#22)
def test_ls_channel_and_music_on_g(cfg):
    tg = [Target(10.0, 1.4, 0.8), Target(14.0, 1.7, 0.5j)]
    Y, X = _data(cfg, tg, None, np.random.default_rng(6))
    A = steering(cfg, np.array([10.0, 14.0]), np.array([1.4, 1.7]))
    G = (A * np.array([0.8, 0.5j])) @ A.T
    np.testing.assert_allclose(ls_channel(Y, X), G, atol=1e-9)
    with pytest.raises(ValueError):
        ls_channel(Y[:, :100], X[:, :100])
    # MUSIC on G_hat with an ISAC waveform: one comm beam + 30 % sensing probe
    rng = np.random.default_rng(7)
    Y, X = _data(cfg, tg, 0.0, rng, kind="streams", users=[(20.0, 1.5)], rho=0.3)
    g = roi_grid(cfg, np.cos(1.55), 0.085, 25, 3)
    res = Music2D(cfg, g, refine=True, preproc="ls").fit(Y, 2, X)
    assert is_resolved(res.targets, tg, g.cell_u, g.cell_w)


def test_p1_keeps_ap_estimate_when_refinement_is_singular(monkeypatch):
    """Two targets driven onto one point make M singular; P1 must not crash (DECISIONS #18)."""
    def singular(*args, **kw):
        raise np.linalg.LinAlgError("Singular matrix")

    cfg = ArrayCfg(65)
    tg = [Target(5.0, 80 * D2R, 1.0), Target(8.0, 100 * D2R, 1.0j)]
    X = make_waveform(cfg, 128, kind="orth", rng=np.random.default_rng(0))
    Y = simulate_echo(cfg, tg, X, noise_var_from_snr(10.0), np.random.default_rng(1))
    p1 = P1(cfg, FFTMusic(cfg, 3, 60, 30 * D2R, 150 * D2R))
    monkeypatch.setattr("nfisac.estimators.p1.joint_refine", singular)
    res = p1.fit(Y, 2, X)
    u, w = res.extra["ap_uw"]
    assert res.extra["joint"] == {"failed": True}
    assert np.allclose([np.cos(t.theta) for t in res.targets], u)
    assert np.allclose([1 / t.r for t in res.targets], w)
