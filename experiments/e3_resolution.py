"""F4 / F5 - probability of resolution vs separation (in cells), two targets.

  --axis range : same angle theta, separation Delta w (range cells)   -> F4  (task #30)
  --axis angle : same range r0, separation Delta u (angle cells 2/N)  -> F5  (task #31)

Algorithms: B1-r, B3, P1, SOMP, SBL.  SNR in {-30, -10, +10} dB (DECISIONS #9).  The vertical
dashed line in each panel is the statistical resolution limit from the CRB (median over the
reflection phase): the separation at which |delta| = sqrt(CRB_delta) at that SNR.

Run:  python -m experiments.e3_resolution --axis range --theta 90 [--trials 200] [--sweep 0.1,0.5,1]
Output: results/figs/F4_range_th90.png (or F5_angle_th90.png) and a matching .json
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from experiments.common import CACHE, D2R, FIGS, RESULTS, trial_algos
from experiments.gate_baseline import pair_same_angle, pair_same_range
from experiments.plotstyle import ALGO_COLOR, INK, algo_line, setup
from experiments.srl_calibration import snr_min_angle, snr_min_range
from nfisac.config import ArrayCfg
from nfisac.grids import cell_u, cell_w
from nfisac.mc import run_mc
from nfisac.metrics import p_res

N, T, R0 = 257, 512, 10.0
ALGOS = ("B1-r", "B3", "P1", "SOMP", "SBL")
D_CELLS = (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0)
SNRS = (-30.0, -10.0, 10.0)


def srl_cells(axis: str, theta_deg: float, snr: float) -> float:
    """Separation (cells) where the SRL is met at this SNR (interpolated on a log grid)."""
    d = np.logspace(np.log10(0.02), np.log10(3.0), 40)
    f = snr_min_range if axis == "range" else snr_min_angle
    s = f(N, T, R0, theta_deg, d)  # decreasing in d
    if snr >= s[0]:
        return float(d[0])
    if snr < s[-1]:
        return float("nan")
    return float(np.interp(-snr, -s, d))


def main() -> None:
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser()
    ap.add_argument("--axis", choices=("range", "angle"), default="range")
    ap.add_argument("--theta", type=float, default=90.0)
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("--sweep", default=None,
                    help="comma-separated separations in cells (default: the full D_CELLS sweep)")
    args = ap.parse_args()
    d_cells = tuple(float(v) for v in args.sweep.split(",")) if args.sweep else D_CELLS

    cfg = ArrayCfg(N)
    cu, cw = cell_u(cfg), cell_w(cfg)
    u0 = float(np.cos(args.theta * D2R))
    rows = []
    for snr in SNRS:
        for dc in d_cells:
            if args.axis == "range":
                tg = pair_same_angle(R0, args.theta, dc, cw)
                spec = ("roi", u0, 1 / R0, 8, dc / 2 + 3)
            else:
                tg = pair_same_range(R0, args.theta, dc, cu)
                spec = ("roi", u0, 1 / R0, dc / 2 + 6, 3)
            r = run_mc(trial_algos, dict(N=N, T=T, snr_db=snr, targets=tg, algos=ALGOS, grid_spec=spec),
                       args.trials, seed=40, n_jobs=args.jobs, cache_dir=CACHE,
                       tag=f"F45_{args.axis}_{args.theta:.0f}")
            row = {"snr": snr, "d_cells": dc}
            for a in ALGOS:
                pr = p_res(r[f"res_{a}"])
                row[a] = {"p": pr.p, "lo": pr.lo, "hi": pr.hi, "time_median": float(np.median(r[f"time_{a}"]))}
            rows.append(row)
            print(f"SNR {snr:+.0f} dB  d = {dc:4.2f} cells  "
                  + "  ".join(f"{a} {row[a]['p']:.2f}" for a in ALGOS), flush=True)

    srl = {snr: srl_cells(args.axis, args.theta, snr) for snr in SNRS}
    thr = {}
    for snr in SNRS:
        sub = [row for row in rows if row["snr"] == snr]
        thr[snr] = {}
        for a in ALGOS:
            ok = [row["d_cells"] for row in sub if row[a]["p"] >= 0.9]
            thr[snr][a] = min(ok) if ok else None
    print("\nSeparation threshold (smallest d with P_res >= 0.9), cells:")
    for snr in SNRS:
        print(f"  SNR {snr:+.0f} dB: SRL {srl[snr]:.3f}  " + "  ".join(f"{a} {thr[snr][a]}" for a in ALGOS))

    fig_id = "F4" if args.axis == "range" else "F5"
    name = f"{fig_id}_{args.axis}_th{args.theta:.0f}"
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(
        {"N": N, "T": T, "r0": R0, "theta": args.theta, "axis": args.axis, "trials": args.trials,
         "rows": rows, "srl_cells": srl, "threshold_cells": {str(k): v for k, v in thr.items()}}, indent=1))

    setup()
    fig, axs = plt.subplots(1, len(SNRS), figsize=(12.5, 4.0), sharey=True)
    for ax, snr in zip(axs, SNRS, strict=True):
        sub = [row for row in rows if row["snr"] == snr]
        x = np.array([row["d_cells"] for row in sub])
        for a in ALGOS:
            p = np.array([row[a]["p"] for row in sub])
            algo_line(ax, x, p, a)
            ax.fill_between(x, [row[a]["lo"] for row in sub], [row[a]["hi"] for row in sub],
                            color=ALGO_COLOR[a], alpha=0.10, lw=0)
        if np.isfinite(srl[snr]):
            ax.axvline(srl[snr], color=INK, ls="--", lw=1.2, label="SRL (CRB)")
        ax.set_xscale("log")
        ax.set_ylim(-0.03, 1.03)
        ax.set_title(f"SNR {snr:+.0f} dB", fontsize=10)
        ax.set_xlabel("Độ tách Δw (ô khoảng cách)" if args.axis == "range" else "Độ tách Δu (ô góc 2/N)")
    axs[0].set_ylabel("P_res")
    axs[0].legend(fontsize=8, loc="center right")
    what = (f"cùng góc θ = {args.theta:.0f}°, r₀ = {R0:.0f} m" if args.axis == "range"
            else f"cùng khoảng cách r = {R0:.0f} m, θ = {args.theta:.0f}°")
    fig.suptitle(f"{fig_id}: P_res theo độ tách, 2 mục tiêu {what}; N = {N}, T = {T}, "
                 f"{args.trials} lần MC, dải mờ = Wilson 95%", fontsize=10)
    fig.tight_layout()
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / f"{name}.png")


if __name__ == "__main__":
    main()
