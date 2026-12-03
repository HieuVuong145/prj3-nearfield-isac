"""Tests for P2: polar dictionary (#27), SOMP + l1-SVD (#28), M-SBL (#29)."""
from __future__ import annotations

import time

import numpy as np
import pytest

from nfisac.config import ArrayCfg, Target
from nfisac.crb import crb
from nfisac.estimators.cs import SparseEstimator, l1svd_reduce, msbl, somp
from nfisac.geometry import steering, uw_to_rt
from nfisac.grids import cell_u, cell_w, polar_dictionary
from nfisac.metrics import is_resolved, matched_errors, rmse
from nfisac.signal import make_waveform, noise_var_from_snr, simulate_echo

D2R = np.pi / 180
REGION = (3.0, 60.0, 30 * D2R, 150 * D2R)


@pytest.fixture(scope="module")
def cfg() -> ArrayCfg:
    return ArrayCfg(N=129)


def _data(cfg, tg, snr, rng, T=256):
    X = make_waveform(cfg, T, kind="orth", rng=rng)
    return simulate_echo(cfg, tg, X, noise_var_from_snr(snr), rng), X


# ------------------------------------------------------------------ #27 dictionary
@pytest.mark.parametrize("mu", [0.5, 0.8])
def test_dictionary_adjacent_coherence(cfg, mu):
    """Adjacent atoms along w have coherence mu (exact steering); along u at most ~mu."""
    u, w = polar_dictionary(cfg, *REGION, mu=mu)
    r, th = uw_to_rt(u, w)
    A = steering(cfg, r, th)
    same_u = u[1:] == u[:-1]
    c_w = np.abs(np.sum(A[:, 1:].conj() * A[:, :-1], axis=0))[same_u] / cfg.N
    assert np.all(np.abs(c_w - mu) < 2e-3)
    # angle neighbours: atoms at the same w index on adjacent u columns, near broadside
    ua = np.unique(u)
    k = np.argmin(np.abs(ua))
    a0 = steering(cfg, 10.0, float(np.arccos(ua[k])))
    a1 = steering(cfg, 10.0, float(np.arccos(ua[k + 1])))
    assert abs(np.vdot(a0, a1)) / cfg.N <= mu + 0.02


def test_dictionary_fewer_range_atoms_near_endfire(cfg):
    u, w = polar_dictionary(cfg, *REGION, mu=0.5)
    ua = np.unique(u)
    n_broad = np.sum(u == ua[np.argmin(np.abs(ua))])
    n_end = np.sum(u == ua[-1])
    assert n_end < n_broad


# ------------------------------------------------------------------ #28 SOMP, l1-SVD
def test_somp_exact_on_grid_support(cfg):
    est = SparseEstimator(cfg, "somp", *REGION, mu=0.5, refine="none")
    idx = [60, 300]
    tg = [Target(1 / est.w[k], float(np.arccos(est.u[k])), np.exp(1j * k)) for k in idx]
    Y, X = _data(cfg, tg, 0.0, np.random.default_rng(0))
    assert sorted(est.fit(Y, 2, X).extra["atoms"]) == idx


def test_l1svd_same_support_and_faster(cfg):
    """l1-SVD keeps the support.  For SOMP (K greedy steps) the SVD itself dominates, so the
    gain is small (measured 0.6-1.8x); for SBL, whose every iteration scales with the number
    of data columns, the reduction T -> K gives >= 3x (measured ~13x)."""
    sp = SparseEstimator(cfg, "somp", *REGION, mu=0.8, refine="none")
    idx = [100, 900]
    tg = [Target(1 / sp.w[k], float(np.arccos(sp.u[k])), np.exp(1j * k)) for k in idx]
    Y, _ = _data(cfg, tg, 0.0, np.random.default_rng(1), T=1024)
    assert sorted(somp(sp.Psi, Y, 2)) == sorted(somp(sp.Psi, l1svd_reduce(Y, 2), 2)) == idx

    times = {}
    for red in ("svd", None):
        est = SparseEstimator(cfg, "sbl", *REGION, mu=0.5, refine="none", reduce=red)
        idx = [60, 300]
        tg = [Target(1 / est.w[k], float(np.arccos(est.u[k])), np.exp(1j * k)) for k in idx]
        Y, X = _data(cfg, tg, -10.0, np.random.default_rng(2))
        t0 = time.perf_counter()
        res = est.fit(Y, 2, X)
        times[red] = time.perf_counter() - t0
        assert sorted(res.extra["atoms"]) == idx
    assert times[None] / times["svd"] >= 3.0


def test_sparse_refined_efficient(cfg):
    """SOMP + known-X refinement reaches the CRB for one off-grid target."""
    est = SparseEstimator(cfg, "somp", *REGION)
    tg = [Target(15.0, 60 * D2R)]
    errs = []
    for s in range(25):
        Y, X = _data(cfg, tg, -10.0, np.random.default_rng(s))
        errs.append(matched_errors(est.fit(Y, 1, X).targets, tg, cell_u(cfg), cell_w(cfg))[0])
    rm = rmse(np.array(errs))
    c = crb(cfg, tg, np.eye(cfg.N) / cfg.N, 256, noise_var_from_snr(-10.0))
    assert rm[0] <= 1.5 * c.sqrt_crb_r[0] and rm[1] <= 1.5 * c.sqrt_crb_theta[0]


# ------------------------------------------------------------------ #29 M-SBL
def test_msbl_converges_and_recovers_on_grid(cfg):
    est = SparseEstimator(cfg, "sbl", *REGION, mu=0.5, refine="none")
    idx = [60, 300]
    tg = [Target(1 / est.w[k], float(np.arccos(est.u[k])), np.exp(1j * k)) for k in idx]
    Y, X = _data(cfg, tg, -10.0, np.random.default_rng(2))
    res = est.fit(Y, 2, X)
    assert sorted(res.extra["atoms"]) == idx
    assert res.extra["iterations"] < 300 and res.extra["change"][-1] < 1e-6
    # EM and MacKay updates agree on the support
    D = l1svd_reduce(Y, 2)
    g_em, _ = msbl(est.Psi, D, res.extra["sigma2"], update="em", max_iter=500)
    assert sorted(np.argsort(g_em)[::-1][:2].tolist()) == idx


def test_sbl_beats_somp_on_coherent_dictionary():
    """Spec T9d: with a highly coherent dictionary (cs_mu = 0.8), on-grid SBL resolves a
    0.5-cell same-angle pair more often than greedy SOMP."""
    cfg = ArrayCfg(257)
    cu, cw = cell_u(cfg), cell_w(cfg)
    sbl = SparseEstimator(cfg, "sbl", *REGION, mu=0.8, refine="none")
    sp = SparseEstimator(cfg, "somp", *REGION, mu=0.8, refine="none")
    dw = 0.5 * cw
    ok_sbl = ok_somp = 0
    n = 8
    for s in range(n):
        rng = np.random.default_rng(100 + s)
        tg = [Target(1 / (0.1 - dw / 2), np.pi / 2), Target(1 / (0.1 + dw / 2), np.pi / 2, np.exp(1j * rng.uniform(0, 6.3)))]
        Y, X = _data(cfg, tg, -10.0, rng, T=512)
        ok_sbl += is_resolved(sbl.fit(Y, 2, X).targets, tg, cu, cw)
        ok_somp += is_resolved(sp.fit(Y, 2, X).targets, tg, cu, cw)
    assert (ok_sbl - ok_somp) / n >= 0.3


def test_refine_separates_unresolved_support_off_broadside():
    """At theta = 60 deg a 1-cell same-angle pair often gives an unresolved on-grid support
    (both atoms between the targets in w, offset in u); joint L-BFGS alone then collapsed
    both onto one point.  The local AP-DML step before it must separate them."""
    cfg = ArrayCfg(257)
    cu, cw = cell_u(cfg), cell_w(cfg)
    w0, dw = 0.1, cw
    for method in ("somp", "sbl"):
        est = SparseEstimator(cfg, method, *REGION, mu=0.8)
        for s in range(3):
            rng = np.random.default_rng(s)
            tg = [Target(1 / (w0 - dw / 2), 60 * D2R),
                  Target(1 / (w0 + dw / 2), 60 * D2R, np.exp(1j * rng.uniform(0, 2 * np.pi)))]
            Y, X = _data(cfg, tg, 10.0, rng, T=512)
            assert is_resolved(est.fit(Y, 2, X).targets, tg, cu, cw), (method, s)


def test_ap_candidates_unique_atoms_first(cfg):
    """Overlapping boxes must not yield coincident candidates (singular DML cost)."""
    est = SparseEstimator(cfg, "somp", *REGION, mu=0.8)
    u0, w0 = est.u[[100, 101]], est.w[[100, 101]]  # adjacent atoms: boxes overlap
    uc, wc = est._candidates(u0, w0)
    assert np.array_equal(uc[:2], u0) and np.array_equal(wc[:2], w0)
    key = np.round(np.c_[uc / est.cu, wc / est.cw] * 64)
    assert len(np.unique(key, axis=0)) == len(uc)


def test_sbl_noise_variance_with_few_snapshots(cfg):
    """T < N: the N - T zero eigenvalues of Y Y^H / T must not enter the sigma^2 estimate."""
    est = SparseEstimator(cfg, "sbl", *REGION, mu=0.8)
    tg = [Target(15.0, 70 * D2R)]
    rng = np.random.default_rng(3)
    X = make_waveform(cfg, 32, kind="iso", rng=rng)
    s2 = noise_var_from_snr(0.0)
    res = est.fit(simulate_echo(cfg, tg, X, s2, rng), 1, X)
    assert 0.5 * s2 < res.extra["sigma2"] < 2.0 * s2
    assert matched_errors(res.targets, tg, cell_u(cfg), cell_w(cfg)) is not None
