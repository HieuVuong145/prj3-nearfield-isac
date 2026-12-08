"""demo.core: the numbers the Streamlit demo shows are the library's numbers."""
from __future__ import annotations

import numpy as np
import pytest

from demo import core
from experiments.common import targets_from_spec
from nfisac.config import ArrayCfg
from nfisac.estimators.refine_dml import KnownXCost
from nfisac.grids import cell_u, cell_w
from nfisac.metrics import targets_uw


@pytest.mark.parametrize("N,r0,th", [(257, 8.0, 90.0), (257, 15.0, 60.0), (129, 5.0, 90.0)])
def test_measured_focus_matches_cell_w(N, r0, th):
    """The -6 dB (coherence 0.5) focus interval along theta0 is [1/(w0+cw), 1/(w0-cw)]."""
    r = np.geomspace(1.0, 2000.0, 6000)
    lo, hi = core.focus_interval(r, core.range_cut(N, r0, th, r)["near"], r0)
    plo, phi = core.predicted_focus(N, r0, th)
    assert abs(lo / plo - 1) < 0.01 and abs(hi / phi - 1) < 0.01


def test_focus_reaches_infinity_beyond_one_over_cell_w():
    N, th = 257, 90.0
    r0 = 1.2 * core.array_facts(N, 10.0, th)["r_focus_max"]
    r = np.geomspace(1.0, 2000.0, 4000)
    assert core.predicted_focus(N, r0, th)[1] == np.inf
    assert core.focus_interval(r, core.range_cut(N, r0, th, r)["near"], r0)[1] == np.inf


def test_beam_peaks_at_focus_and_far_beam_loses_gain_in_near_field():
    m = core.beam_maps_polar(257, 8.0, 90.0, 20.0)
    i, j = np.unravel_index(np.argmax(m["near"]), m["near"].shape)
    assert abs(m["r"][i] - 8.0) < 0.2 and abs(m["theta"][j] - 90.0) < 0.1
    assert m["far"].max() < 0.5          # planar beam cannot focus at 8 m with N = 257


@pytest.mark.parametrize("kind,axis", [("range", 1), ("angle", 0)])
def test_scene_separation_in_cells(kind, axis):
    N = 257
    cfg = ArrayCfg(N)
    tg = targets_from_spec(core.scene(kind, 10.0, 90.0, 0.7, N))
    uw = targets_uw(tg)
    sep = np.abs(uw[0] - uw[1]) / np.array([cell_u(cfg), cell_w(cfg)])
    assert abs(sep[axis] - 0.7) < 1e-9 and sep[1 - axis] < 1e-9


@pytest.fixture(scope="module")
def trial():
    spec = core.scene("range", 10.0, 90.0, 1.0, 129)
    return core.run_trial(129, 258, 10.0, spec, ("B1-r", "P1"), seed=3)


def test_trial_high_snr_pair_is_resolved_by_p1(trial):
    assert trial.algos["P1"].resolved and trial.algos["P1"].error is None
    assert np.nanmax(trial.algos["P1"].err_cells) < 0.05


def test_dml_map_equals_library_cost(trial):
    m = core.cost_map(trial, "dml", n=15)
    cost = KnownXCost(ArrayCfg(trial.N), trial.Y, trial.X)
    g = np.array([[cost.g(np.array([m["u_c"] + a * m["cu"]]), np.array([m["w_c"] + b * m["cw"]]))[0]
                   for a in m["du"]] for b in m["dw"]])
    np.testing.assert_allclose(m["db"], 10 * np.log10(g / g.max()), atol=1e-9)
