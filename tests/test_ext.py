"""Tests of the post-freeze extensions (experiments/ext)."""
import numpy as np
import pytest

from experiments.ext import upa
from experiments.ext.clutter import draw_clutter, drifted
from experiments.ext.hybrid import make_hybrid
from experiments.ext.kdml import estimate_k_dml
from nfisac.config import ArrayCfg, Target
from nfisac.geometry import steering
from nfisac.grids import cell_u, cell_w
from nfisac.metrics import is_resolved
from nfisac.signal import make_waveform, noise_var_from_snr, simulate_echo

CFG = ArrayCfg(65)
REG = (1.0, 20.0, np.pi / 3, 2 * np.pi / 3)


def _echo(targets, snr, seed=0, T=128):
    rng = np.random.default_rng(seed)
    X = make_waveform(CFG, T, kind="orth", rng=rng)
    return simulate_echo(CFG, targets, X, noise_var_from_snr(snr), rng), X


def test_hybrid_resolves_weak_target():
    cw = cell_w(CFG)
    tg = [Target(1 / (0.5 - cw / 2), np.pi / 2, 1.0), Target(1 / (0.5 + cw / 2), np.pi / 2, 0.1j)]
    Y, X = _echo(tg, 20.0)
    est = make_hybrid(CFG, *REG).fit(Y, 2, X)
    assert is_resolved(est.targets, tg, cell_u(CFG), cw)


@pytest.mark.parametrize("K", [0, 1, 2, 3])
def test_k_dml(K):
    tg = [Target(2.0, np.pi / 2, 1.0), Target(3.0, 1.3, 1j), Target(1.6, 1.9, -1.0)][:K]
    Y, X = _echo(tg, 0.0, seed=K)
    k_hat, info = estimate_k_dml(make_hybrid(CFG, *REG), Y, X, k_max=4)
    assert k_hat == K
    assert np.all(info["gain"] > -1.0)


def test_clutter_power_and_drift():
    rng = np.random.default_rng(1)
    c = draw_clutter(rng, scr_db=7.0)
    assert np.isclose(sum(abs(t.beta) ** 2 for t in c), 10 ** -0.7)
    assert all(a.beta == b.beta for a, b in zip(c, drifted(rng, c, 0.0), strict=True))


def test_upa_reduces_to_ula():
    a = upa.steer(upa.UPA(65, 1), np.array([[np.cos(1.2), 0.0, 1 / 2.5]]))[:, 0]
    assert np.allclose(a, steering(CFG, 2.5, 1.2), atol=1e-9)


def test_upa_gradient_and_scan():
    cfg = upa.UPA(8, 6)
    rng = np.random.default_rng(2)
    eta = np.array([[0.1, -0.05, 4.0], [-0.2, 0.15, 6.0]])
    cost = upa.Cost(cfg, upa.simulate_q(cfg, eta, np.array([1, 1j]), 64, 0.0, rng), 64)
    x = eta + 0.02
    _, dg = cost.g_grad(x)
    for i in np.ndindex(2, 3):
        h = np.zeros((2, 3))
        h[i] = 1e-6
        assert dg[i] == pytest.approx((cost.g(x + h)[0] - cost.g(x - h)[0]) / 2e-6, rel=1e-4, abs=1e-3)
    A = upa.steer(cfg, x)
    assert cost.scan(A[:, :1], A[:, 1:], cost.prepare(A[:, 1:]))[0] == pytest.approx(cost.g(x)[0])


def test_upa_localises_in_3d():
    cfg = upa.UPA(16, 16)
    eta = np.array([[0.2, -0.1, 3.0], [-0.15, 0.25, 6.0]])
    beta = np.array([1.0, 1j])
    Q = upa.simulate_q(cfg, eta, beta, 256, 0.0, np.random.default_rng(3))
    est = upa.estimate(cfg, Q, 256, 2, w_lim=(0.5, 12.0))
    err = upa.match_errors(est, eta, np.array(upa.cells(cfg)))
    assert np.all(np.abs(err) < 6 * upa.crb(cfg, eta, beta, 256, 0.0))
