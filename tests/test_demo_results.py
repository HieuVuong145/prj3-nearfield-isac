"""demo.results: tab 3/4 numbers are derived from the result files, not typed in."""
from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np

from demo import results as res


def _ci(p: float, applicable: bool = True) -> dict:
    return {"p": p, "lo": max(0.0, p - 0.05), "hi": min(1.0, p + 0.05), "applicable": applicable}


def _write(d: Path, name: str, obj: dict) -> None:
    (d / name).write_text(json.dumps(obj))


def _f4(thr_p1: float, thr_b1: float | None, srl: float) -> dict:
    rows = [{"snr": -10.0, "d_cells": dc, **{a: _ci(p) for a, p in ps.items()}}
            for dc, ps in ((0.1, {"B1-r": 0.0, "P1": 0.5}), (0.3, {"B1-r": 0.2, "P1": 0.95}),
                           (1.0, {"B1-r": 0.95, "P1": 1.0}))]
    return {"N": 257, "T": 512, "r0": 10.0, "theta": 90.0, "trials": 10, "rows": rows,
            "srl_cells": {"-10.0": srl},
            "threshold_cells": {"-10.0": {"B1-r": thr_b1, "B3": None, "P1": thr_p1, "SOMP": None,
                                          "SBL": None}}}


def test_threshold_and_curves():
    curves = res.resolution_curves(_f4(0.3, 1.0, 0.08))
    d, p, lo, hi = curves[-10.0]["P1"]
    np.testing.assert_allclose(d, [0.1, 0.3, 1.0])
    assert res.threshold(d, p) == 0.3
    assert res.threshold(*curves[-10.0]["B1-r"][:2]) == 1.0
    assert res.threshold(d, np.zeros(3)) is None
    assert np.all(lo <= p) and np.all(p <= hi)


def test_scorecard_from_files(tmp_path):
    _write(tmp_path, "F4_range_th90.json", _f4(0.3, 1.0, 0.08))
    _write(tmp_path, "F7_complexity.json", {"trials": 2, "rows": [
        {"N": 129, "B1-r": {"time_median": 0.02}, "P1": {"time_median": 0.04}},
        {"N": 513, "B1-r": {"time_median": 12.0}, "P1": {"time_median": 2.0}}]})
    _write(tmp_path, "F8_robustness.json", {"N": 257, "snr": 0.0, "trials": 10, "panels": {
        "a": {"title": "a", "algos": ["P1"], "rows": [{"case": "x", "P1": _ci(0.9)},
                                                     {"case": "y", "P1": _ci(0.1, False)}]},
        "b": {"title": "b", "algos": ["P1"], "rows": [{"case": "z", "P1": _ci(0.7)}]}}})
    sc = res.scorecard(tmp_path)
    assert sc["superres"]["p1_max_threshold"] == 0.3
    assert sc["superres"]["gains"] == [("F4-90", -10.0, 1.0 / 0.3)]
    assert sc["speedup"][-1] == (513, 6.0)
    assert sc["robust_min"] == ("b", "z", 0.7)        # non-applicable cells are ignored
    assert "eff_f2" not in sc                          # missing files are skipped


def test_h2_uses_the_single_beam_row(tmp_path):
    rows = [{"case": c, "B1-r": _ci(pb), "B1-r-LS": _ci(1.0, c != "ρ = 0 (1 búp)"),
             "P1": _ci(pp), "SBL": _ci(pp)}
            for c, pb, pp in (("ρ = 0.3", 1.0, 1.0), ("ρ = 0.1", 1.0, 1.0), ("ρ = 0 (1 búp)", 0.08, 0.74))]
    panel_b = {"title": "b", "algos": ["B1-r", "SBL"], "rows": [
        {"case": "-20 dB", **{a: _ci(p) for a, p in (("B1-r", 0.0), ("B3", 0.0), ("P1", 0.7),
                                                      ("SOMP", 1.0), ("SBL", 1.0))}}]}
    _write(tmp_path, "F8_robustness.json", {"panels": {"a": {"title": "a", "algos": [], "rows": rows},
                                                       "b": panel_b}})
    hs = {h["id"]: h for h in res.hypotheses(tmp_path, None)}
    assert hs["H2"]["status"] == "no" and "P1 0.74" in hs["H2"]["evidence"]
    assert "B1-r-LS không áp dụng" in hs["H2"]["evidence"]
    assert hs["H7"]["status"] == "yes"
    assert hs["H6"]["status"] == "untested"


def test_h1_h5_follow_the_sweep_files(tmp_path):
    vt = {"scaling": {"slope_cell_w": -1.99}}
    status = lambda: {h["id"]: h for h in res.hypotheses(tmp_path, vt)}  # noqa: E731
    assert status()["H1"]["status"] == status()["H5"]["status"] == "partial"   # no sweep file
    (tmp_path / "ext").mkdir()
    for name, s in (("X1_r0", 2.0), ("X2_N", -2.05)):
        slopes = {"HYB -10 dB": {"slope": s, "points": 3}, "P1 -10 dB": {"slope": 0.0, "points": 3}}
        _write(tmp_path / "ext", f"{name}.json", {"slopes": slopes})
    assert status()["H1"]["status"] == status()["H5"]["status"] == "yes"       # P1 is reported apart
    _write(tmp_path / "ext", "X2_N.json", {"slopes": {"HYB -10 dB": {"slope": -3.0, "points": 3}}})
    assert status()["H5"]["status"] == "partial"


def test_theory_table_lists_every_theory_test():
    src = (Path(__file__).parent / "test_theory.py").read_text()
    names = [n.name for n in ast.parse(src).body
             if isinstance(n, ast.FunctionDef) and n.name.startswith("test_")]
    assert names == list(res.THEORY_TESTS)
