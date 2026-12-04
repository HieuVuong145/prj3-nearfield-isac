"""Regenerate every figure of the report and a one-file summary of the key numbers (task #37).

  python -m experiments.run_all             full run (trial counts of the report, ~4 h on
                                            10 cores), outputs in results/
  python -m experiments.run_all --quick     fewer trials and, for F4/F5, 5 of the 9
                                            separations (< 30 min); outputs in results/quick/
                                            (the full results are never overwritten)
  python -m experiments.run_all --only F4,F6     a subset of the stages (names below)
  python -m experiments.run_all --summary-only   rebuild summary.csv from the existing outputs

Each stage runs as ``python -m experiments.<script>`` in a subprocess with NFISAC_RESULTS set
to the output directory (figures in figs/, Monte-Carlo cache in cache/, one log per stage in
logs/).  Cached Monte-Carlo points are reused: the cache key covers the parameters, not the
code, so delete <out>/cache after changing an estimator.  The quick mode's curves are coarser
and noisier (P_res in steps of 1/20) but show the same trends; the numbers of the report come
from the full run.  The decision-gate scripts (gate_baseline, gate_p1) are historical records
and are not part of this run.

summary.csv (long format): figure, case, algo, metric, value
  F2  RMSE(r)/sqrt(CRB) and RMSE(theta)/sqrt(CRB) per SNR
  F3  P_res
  F4/F5  smallest separation (cells) with P_res >= 0.9 per SNR, and the SRL
  F6  RMSE / sqrt(CRB) (full) per SNR, P_res
  F7  median run time (s) per N, grid points and dictionary atoms
  F8  P_res per panel case
An empty value means not reached in the sweep (F4/F5) or not applicable (F8, B1-r-LS with rank-
deficient X X^H).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Quick mode, F4/F5: 5 of the 9 separations.  The time per Monte-Carlo point is dominated by
# the per-call worker start-up (process pool + estimator construction), not by the trials, so
# fewer points is what brings the run under 30 min.
QUICK_SWEEP = ["--sweep", "0.1,0.3,0.5,1,2"]

# name, module, extra args, trials (full, quick) (None = the script has no --trials),
# extra args in quick mode only
STAGES: list[tuple[str, str, list[str], tuple[int, int] | None, list[str]]] = [
    ("F1", "e0_sanity", [], None, []),
    ("SRL", "srl_calibration", [], None, []),
    ("F2", "e1_rmse_snr", [], (100, 20), []),
    ("F3", "e2_three_targets", ["--snr", "0"], (100, 20), []),
    ("F4", "e3_resolution", ["--axis", "range", "--theta", "90"], (200, 20), QUICK_SWEEP),
    ("F5", "e3_resolution", ["--axis", "angle", "--theta", "90"], (200, 20), QUICK_SWEEP),
    ("F4-60", "e3_resolution", ["--axis", "range", "--theta", "60"], (100, 20), QUICK_SWEEP),
    ("F6", "e5_rmse_pair", [], (200, 20), []),
    ("F7", "e6_complexity", [], (5, 2), []),
    ("F8", "e8_robustness", [], (100, 20), []),
]


def run_stage(name: str, module: str, args: list[str], out: Path) -> tuple[bool, float]:
    log = out / "logs" / f"{name}.log"
    env = {**os.environ, "NFISAC_RESULTS": str(out), "MPLBACKEND": "Agg"}
    t0 = time.perf_counter()
    with open(log, "w") as f:
        rc = subprocess.run([sys.executable, "-m", f"experiments.{module}", *args],
                            cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    return rc == 0, time.perf_counter() - t0


# ---------------------------------------------------------------- summary
def _load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def summarize(out: Path) -> list[list]:
    rows: list[list] = []

    def add(fig: str, case: str, algo: str, metric: str, value) -> None:
        rows.append([fig, case, algo, metric, "" if value is None else value])

    f2 = out / "F2_rmse_snr.csv"
    if f2.exists():
        with open(f2) as f:
            for r in csv.DictReader(f):
                case = f"SNR {float(r['snr_db']):+.0f} dB"
                for k in r:
                    if k.startswith("rmse_r_"):
                        add("F2", case, k[7:], "rmse_r/sqrt_crb", float(r[k]) / float(r["sqrt_crb_r"]))
                for k in r:
                    if k.startswith("rmse_th_"):
                        add("F2", case, k[8:-4], "rmse_th/sqrt_crb",
                            float(r[k]) / float(r["sqrt_crb_th_deg"]))

    f3 = _load(out / "F3_three_targets.json")
    if f3:
        for a, v in f3["p_res"].items():
            add("F3", f"SNR {f3['snr']:+.0f} dB", a, "p_res", v["p"])

    for fig, name in (("F4", "F4_range_th90"), ("F5", "F5_angle_th90"), ("F4", "F4_range_th60")):
        d = _load(out / f"{name}.json")
        if not d:
            continue
        for snr, thr in d["threshold_cells"].items():
            case = f"theta {d['theta']:.0f} deg, SNR {float(snr):+.0f} dB"
            add(fig, case, "SRL", "threshold_cells", d["srl_cells"][snr])
            for a, v in thr.items():
                add(fig, case, a, "threshold_cells", v)

    f6 = _load(out / "F6_rmse_pair.json")
    if f6:
        for r in f6["rows"]:
            case = f"SNR {r['snr']:+.0f} dB"
            for a, v in r.items():
                if isinstance(v, dict):
                    add("F6", case, a, "rmse_r/sqrt_crb", v["rmse_r"] / r["crb_r"])
                    add("F6", case, a, "rmse_th/sqrt_crb", v["rmse_th_deg"] / r["crb_th_deg"])
                    add("F6", case, a, "p_res", v["p_res"])

    f7 = _load(out / "F7_complexity.json")
    if f7:
        for r in f7["rows"]:
            case = f"N = {r['N']}"
            add("F7", case, "B1", "grid_points", r["grid_points_B1"])
            add("F7", case, "SOMP/SBL", "dict_atoms", r["dict_atoms"])
            add("F7", case, "SOMP/SBL", "dict_mem_MB", r["dict_mem_MB"])
            for a, v in r.items():
                if isinstance(v, dict):
                    add("F7", case, a, "time_median_s", v["time_median"])

    f8 = _load(out / "F8_robustness.json")
    if f8:
        for key, pan in f8["panels"].items():
            for r in pan["rows"]:
                for a in pan["algos"]:
                    v = r[a]
                    add("F8", f"({key}) {r['case']}", a, "p_res", v["p"] if v["applicable"] else None)
    return rows


def write_summary(out: Path) -> Path:
    path = out / "summary.csv"
    rows = summarize(out)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["figure", "case", "algo", "metric", "value"])
        w.writerows([r[:4] + [f"{r[4]:.4g}" if isinstance(r[4], float) else r[4]] for r in rows])
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true", help="reduced trials, outputs in results/quick/")
    ap.add_argument("--only", default="", help="comma-separated stage names: " + ",".join(s[0] for s in STAGES))
    ap.add_argument("--summary-only", action="store_true", help="only rebuild summary.csv")
    ap.add_argument("--out", type=Path, default=None, help="output directory (overrides the default)")
    args = ap.parse_args()

    out = args.out or (ROOT / "results" / "quick" if args.quick else ROOT / "results")
    out = out.resolve()
    (out / "logs").mkdir(parents=True, exist_ok=True)

    failed: list[str] = []
    if not args.summary_only:
        only = {s.strip() for s in args.only.split(",") if s.strip()}
        unknown = only - {s[0] for s in STAGES}
        if unknown:
            ap.error(f"unknown stage(s): {', '.join(sorted(unknown))}")
        todo = [s for s in STAGES if not only or s[0] in only]
        print(f"{'quick' if args.quick else 'full'} run, {len(todo)} stages -> {out}", flush=True)
        t_all = time.perf_counter()
        for name, module, extra, trials, quick_extra in todo:
            a = list(extra) + (quick_extra if args.quick else [])
            if trials is not None:
                a += ["--trials", str(trials[1] if args.quick else trials[0])]
            print(f"  {name:6s} {module} {' '.join(a)} ...", end=" ", flush=True)
            ok, dt = run_stage(name, module, a, out)
            print(f"{'ok' if ok else 'FAILED'} ({dt / 60:.1f} min)", flush=True)
            if not ok:
                failed.append(name)
        print(f"total {(time.perf_counter() - t_all) / 60:.1f} min", flush=True)

    path = write_summary(out)
    print(f"summary: {path}")
    if failed:
        print(f"FAILED stages (see {out / 'logs'}): {', '.join(failed)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
