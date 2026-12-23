"""Export everything the static web demo shows into ``web/data/nf_data.js``.

The page is plain HTML/JS (no server), so it cannot call Python.  This script runs the same
code as the Streamlit demo (``demo.core`` / ``demo.results``, which call ``nfisac``) and
writes the results as one JavaScript file that sets ``window.NF_DATA``.  A ``.js`` file (not
``.json``) is used so that the page also works when opened directly from disk (file://),
where browsers block ``fetch``.

The 3D beam simulation is not exported: it is computed live in the browser from the exact
spherical-wave model (see ``web/js/physics.js``).

    python -m web.export_data            # full: results + 18 estimation scenarios (~5 min)
    python -m web.export_data --no-trials   # results only (seconds)
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import time
from pathlib import Path

import numpy as np

from demo import core
from demo import results as dres
from nfisac.config import ArrayCfg
from nfisac.geometry import rt_to_uw
from nfisac.grids import cell_u, cell_w

OUT = Path(__file__).resolve().parent / "data" / "nf_data.js"

# Estimation scenarios shown in the "Ước lượng" section (one Monte-Carlo trial each).
SCEN_N, SCEN_T, SCEN_R0, SCEN_TH0 = 257, 512, 10.0, 90.0
SCEN_LAYOUTS = ("range", "angle")
SCEN_D = (0.3, 0.5, 1.0)
SCEN_SNR = (-20.0, -10.0, 10.0)
MAP_N = 121
MAP_FLOOR_DB = -40.0


def _clean(o):
    """Make numpy / NaN / inf JSON-safe (NaN and inf -> None)."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return None if not math.isfinite(f) else f
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def _u8(db: np.ndarray) -> str:
    """dB map in [MAP_FLOOR_DB, 0] -> uint8 (0 = floor, 255 = 0 dB), base64."""
    q = np.round((np.clip(db, MAP_FLOOR_DB, 0.0) - MAP_FLOOR_DB) / -MAP_FLOOR_DB * 255)
    return base64.b64encode(q.astype(np.uint8).tobytes()).decode()


def _targets(ts) -> list[dict]:
    out = []
    for t in ts:
        u, w = rt_to_uw(t.r, t.theta)
        out.append({"r": float(t.r), "theta_deg": float(np.rad2deg(t.theta)), "u": float(u), "w": float(w)})
    return out


def export_results() -> dict:
    d = dres.RESULTS
    res = {name: dres.load_json(d, f) for name, f in {
        "F3": "F3_three_targets.json", "F4_90": "F4_range_th90.json", "F4_60": "F4_range_th60.json",
        "F5_90": "F5_angle_th90.json", "F6": "F6_rmse_pair.json", "F7": "F7_complexity.json",
        "F8": "F8_robustness.json"}.items()}
    res["F2"] = dres.load_f2(d)
    vt = dres.load_json(d, "verify_theory.json")
    sc = dres.scorecard(d)
    hyp = dres.hypotheses(d, vt)
    print("  pytest tests/test_theory.py ...", flush=True)
    t0 = time.perf_counter()
    pt = dres.run_pytest("tests/test_theory.py")
    tests = [{"name": n, "what": w, "source": s, "status": pt["tests"].get(n, "?")}
             for n, (w, s) in dres.THEORY_TESTS.items()]
    return {"results": res, "verify": vt, "scorecard": sc, "hypotheses": hyp,
            "theory_tests": {"tests": tests, "summary": pt["summary"],
                             "seconds": time.perf_counter() - t0}}


def export_trials() -> list[dict]:
    out = []
    seed = 1000
    for layout in SCEN_LAYOUTS:
        for dc in SCEN_D:
            for snr in SCEN_SNR:
                seed += 1
                t0 = time.perf_counter()
                spec = core.scene(layout, SCEN_R0, SCEN_TH0, dc, SCEN_N)
                tr = core.run_trial(SCEN_N, SCEN_T, snr, spec, core.ALGOS, seed)
                maps = {}
                for kind in ("dml", "music"):
                    m = core.cost_map(tr, kind, n=MAP_N)
                    maps[kind] = _u8(m["db"])
                meta = {k: m[k] for k in ("u_c", "w_c", "cu", "cw")}
                meta.update(du0=float(m["du"][0]), du1=float(m["du"][-1]),
                            dw0=float(m["dw"][0]), dw1=float(m["dw"][-1]), n=MAP_N, floor_db=MAP_FLOOR_DB)
                algos = {}
                for name, o in tr.algos.items():
                    algos[name] = {"targets": _targets(o.targets), "resolved": o.resolved,
                                   "runtime_s": o.runtime_s, "err_cells": o.err_cells, "error": o.error,
                                   "known_x": name in core.KNOWN_X}
                out.append(_clean({
                    "id": f"{layout}-{dc:g}-{snr:+.0f}", "layout": layout, "d_cells": dc, "snr": snr,
                    "N": SCEN_N, "T": SCEN_T, "seed": seed, "truth": _targets(tr.truth),
                    "thr_cells": tr.thr_cells, "crb_cells": tr.crb_cells, "algos": algos,
                    "map": meta, "maps": maps}))
                print(f"  {out[-1]['id']:>16}: {time.perf_counter() - t0:5.1f} s  "
                      + " ".join(f"{a}={'✓' if v['resolved'] else '✗'}" for a, v in algos.items()), flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--no-trials", action="store_true", help="skip the estimation scenarios")
    args = ap.parse_args()
    print("results ...", flush=True)
    data = export_results()
    cfg = ArrayCfg(SCEN_N)
    data["config"] = {"fc_hz": cfg.fc, "lambda_m": cfg.lam, "d_m": cfg.d,
                      "cell_u_257": cell_u(cfg), "cell_w_257": cell_w(cfg)}
    if args.no_trials and OUT.is_file():   # keep previously exported scenarios
        old = json.loads(OUT.read_text().split("=", 1)[1].rstrip().rstrip(";"))
        data["trials"] = old.get("trials", [])
    else:
        print("estimation scenarios ...", flush=True)
        data["trials"] = [] if args.no_trials else export_trials()
    data["exported_at"] = time.strftime("%Y-%m-%d %H:%M")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("window.NF_DATA = " + json.dumps(_clean(data), ensure_ascii=False,
                                                    separators=(",", ":")) + ";\n")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
