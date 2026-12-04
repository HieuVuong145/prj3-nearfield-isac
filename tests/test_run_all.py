"""experiments.run_all: summary.csv construction and stage table."""
from __future__ import annotations

import csv
import json

from experiments.run_all import STAGES, write_summary


def test_summary_from_outputs(tmp_path):
    (tmp_path / "F4_range_th90.json").write_text(json.dumps({
        "theta": 90.0, "srl_cells": {"-10.0": 0.076},
        "threshold_cells": {"-10.0": {"B1-r": 1.0, "P1": 0.3, "SBL": None}}}))
    (tmp_path / "F8_robustness.json").write_text(json.dumps({"panels": {"a": {
        "algos": ["B1-r-LS", "P1"],
        "rows": [{"case": "rho = 0",
                  "B1-r-LS": {"p": 0.0, "lo": 0.0, "hi": 0.0, "applicable": False},
                  "P1": {"p": 0.74, "lo": 0.6, "hi": 0.8, "applicable": True}}]}}}))
    with open(write_summary(tmp_path)) as f:
        rows = list(csv.DictReader(f))
    get = {(r["figure"], r["algo"]): r["value"] for r in rows}
    assert get[("F4", "SRL")] == "0.076"
    assert get[("F4", "P1")] == "0.3"
    assert get[("F4", "SBL")] == ""          # not reached in the sweep
    assert get[("F8", "B1-r-LS")] == ""      # not applicable
    assert get[("F8", "P1")] == "0.74"
    assert {r["figure"] for r in rows} == {"F4", "F8"}  # missing outputs are skipped


def test_stage_names_unique_and_modules_exist():
    import importlib

    names = [s[0] for s in STAGES]
    assert len(names) == len(set(names))
    for _, module, *_ in STAGES:
        assert hasattr(importlib.import_module(f"experiments.{module}"), "main")
