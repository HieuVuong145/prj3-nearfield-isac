"""P1 decision gate (KE_HOACH_4_TUAN.md §5, task #23).

Pass criteria:
  (a) RMSE(P1) <= 1.5 sqrt(CRB) in the asymptotic region (single target);
  (b) P_res(P1) > P_res(B1-r) in at least one separation region.

(a) one target (15 m, 60 deg), SNR in {-20, -10, 0} dB: RMSE / sqrt(CRB) for B1-r, B3, P1.
(b) two co-directional targets (theta = 90 deg, r0 = 10 m), separation Delta w in cells,
    SNR in {-30, -10, +10} dB: P_res for B1-r, B3, P1 (preliminary F4).

Run:  python -m experiments.gate_p1 [--trials 40]
Output: results/gate_p1.json, results/figs/gate_p1.png
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from experiments.common import CACHE, D2R, FIGS, RESULTS, trial_algos
from experiments.gate_baseline import pair_same_angle
from experiments.plotstyle import ALGO_COLOR, algo_line, setup
from nfisac.config import ArrayCfg, Target
from nfisac.crb import crb
from nfisac.grids import cell_w
from nfisac.mc import run_mc
from nfisac.metrics import p_res, rmse
from nfisac.signal import noise_var_from_snr

N, T = 257, 512
ALGOS = ("B1-r", "B3", "P1")
D_CELLS = (0.1, 0.2, 0.3, 0.5, 0.7, 1.0)
SNRS_RES = (-30.0, -10.0, 10.0)


def main() -> None:
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--jobs", type=int, default=-1)
    args = ap.parse_args()
    cfg = ArrayCfg(N)
    cw = cell_w(cfg)
    out: dict = {"N": N, "T": T, "trials": args.trials}

    # (a) efficiency
    eff = []
    u0 = float(np.cos(60 * D2R) + 0.37 * (2 / N) / 8)
    for snr in (-20.0, -10.0, 0.0):
        r = run_mc(trial_algos, dict(N=N, T=T, snr_db=snr, targets=[(15.0, 60.0, 0.0)], algos=ALGOS,
                                     grid_spec=("band", u0, 20, 3.0, 60.0)),
                   args.trials, seed=20, n_jobs=args.jobs, cache_dir=CACHE, tag="gate_p1a")
        c = crb(cfg, [Target(15.0, 60 * D2R)], np.eye(N) / N, T, noise_var_from_snr(snr))
        row = {"snr": snr}
        for a in ALGOS:
            e = rmse(r[f"err_{a}"][:, 0, :])
            row[a] = {"r": float(e[0] / c.sqrt_crb_r[0]), "theta": float(e[1] / c.sqrt_crb_theta[0]),
                      "time": float(np.median(r[f"time_{a}"]))}
        eff.append(row)
        print(f"(a) SNR {snr:+.0f} dB  RMSE/sqrtCRB (r, theta): "
              + "  ".join(f"{a} {row[a]['r']:.2f}/{row[a]['theta']:.2f}" for a in ALGOS)
              + "  | median time " + " ".join(f"{a} {row[a]['time'] * 1e3:.0f}ms" for a in ALGOS))
    out["efficiency"] = eff

    # (b) resolution
    res = []
    for snr in SNRS_RES:
        for dc in D_CELLS:
            tg = pair_same_angle(10.0, 90.0, dc, cw)
            r = run_mc(trial_algos, dict(N=N, T=T, snr_db=snr, targets=tg, algos=ALGOS,
                                         grid_spec=("roi", 0.0, 0.1, 8, dc / 2 + 3)),
                       args.trials, seed=21, n_jobs=args.jobs, cache_dir=CACHE, tag="gate_p1b")
            row = {"snr": snr, "d_cells": dc}
            for a in ALGOS:
                pr = p_res(r[f"res_{a}"])
                row[a] = {"p": pr.p, "lo": pr.lo, "hi": pr.hi}
            res.append(row)
    out["resolution"] = res
    print("\n(b) P_res, same angle, r0 = 10 m, theta = 90 deg   (B1-r / B3 / P1)")
    print("SNR\\d   " + "  ".join(f"{d:>14}" for d in D_CELLS))
    for snr in SNRS_RES:
        cells = [" / ".join(f"{row[a]['p']:.2f}" for a in ALGOS) for row in res if row["snr"] == snr]
        print(f"{snr:+5.0f}   " + "  ".join(f"{c:>14}" for c in cells))

    pass_a = all(row["P1"]["r"] <= 1.5 and row["P1"]["theta"] <= 1.5 for row in eff if row["snr"] >= -10)
    pass_b = any(row["P1"]["p"] > row["B1-r"]["p"] + 0.1 for row in res)
    out["pass"] = {"a_efficiency": pass_a, "b_resolution": pass_b}
    print(f"\nGATE: (a) efficiency {'PASS' if pass_a else 'FAIL'}   (b) resolution {'PASS' if pass_b else 'FAIL'}")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "gate_p1.json").write_text(json.dumps(out, indent=1))

    setup()
    fig, axs = plt.subplots(1, len(SNRS_RES), figsize=(12, 3.8), sharey=True)
    for ax, snr in zip(axs, SNRS_RES, strict=True):
        rows = [row for row in res if row["snr"] == snr]
        x = np.array([row["d_cells"] for row in rows])
        for a in ALGOS:
            p = np.array([row[a]["p"] for row in rows])
            lo = np.array([row[a]["lo"] for row in rows])
            hi = np.array([row[a]["hi"] for row in rows])
            algo_line(ax, x, p, a)
            ax.fill_between(x, lo, hi, color=ALGO_COLOR[a], alpha=0.12, lw=0)
        ax.set_title(f"SNR {snr:+.0f} dB", fontsize=10)
        ax.set_xlabel("Độ tách Δw (ô)")
        ax.set_xscale("log")
    axs[0].set_ylabel("P_res")
    axs[0].legend(fontsize=8)
    fig.suptitle(f"Sơ bộ F4: 2 mục tiêu cùng góc (θ = 90°, r₀ = 10 m), N = {N}, T = {T}, "
                 f"{args.trials} lần MC, dải mờ = Wilson 95%", fontsize=10)
    fig.tight_layout()
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / "gate_p1.png")


if __name__ == "__main__":
    main()
