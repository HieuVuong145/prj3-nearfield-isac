"""F6 - RMSE of two close targets vs SNR, against the full multi-target CRB and the
block-diagonal CRB (inter-target coupling ignored)  (task #32).

Pair: same angle theta = 90 deg, centred at r0 = 10 m, separation 0.5 range cell.
The CRBs are averaged over the (uniform random) relative reflection phase.  RMSE is over
all trials (failures to resolve show up as large errors); P_res is printed alongside.

Run:  python -m experiments.e5_rmse_pair [--trials 200] [--d-cells 0.5]
Output: results/figs/F6_rmse_pair.png, results/F6_rmse_pair.json
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from experiments.common import CACHE, D2R, FIGS, RESULTS, trial_algos
from experiments.gate_baseline import pair_same_angle
from experiments.plotstyle import INK, INK2, algo_line, setup
from nfisac.config import ArrayCfg, Target
from nfisac.crb import crb, crb_blockdiag
from nfisac.grids import cell_w
from nfisac.mc import run_mc
from nfisac.metrics import p_res
from nfisac.signal import noise_var_from_snr

N, T, R0, TH = 257, 512, 10.0, 90.0
ALGOS = ("B1-r", "B3", "P1", "SOMP", "SBL")
SNRS = np.arange(-30.0, 11.0, 5.0)


def mean_crb(spec: list, snr: float, n_phase: int = 16) -> tuple[float, float, float, float]:
    """Phase-averaged CRB (r [m^2], theta [rad^2]) averaged over both targets: full and block-diag."""
    cfg = ArrayCfg(N)
    full_r, full_t, bd_r, bd_t = [], [], [], []
    for ph in np.arange(n_phase) * 2 * np.pi / n_phase:
        tg = [Target(spec[0][0], spec[0][1] * D2R, 1.0), Target(spec[1][0], spec[1][1] * D2R, np.exp(1j * ph))]
        res = crb(cfg, tg, np.eye(N) / N, T, noise_var_from_snr(snr))
        bd = crb_blockdiag(res, tg)
        full_r.append(np.mean(res.crb_r))
        full_t.append(np.mean(res.crb_theta))
        bd_r.append(np.mean([c[0, 0] for c in bd]))
        bd_t.append(np.mean([c[1, 1] for c in bd]))
    return tuple(float(np.mean(v)) for v in (full_r, full_t, bd_r, bd_t))


def main() -> None:
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--d-cells", type=float, default=0.5)
    ap.add_argument("--jobs", type=int, default=-1)
    args = ap.parse_args()
    cw = cell_w(ArrayCfg(N))
    spec = pair_same_angle(R0, TH, args.d_cells, cw)
    grid_spec = ("roi", 0.0, 1 / R0, 8, args.d_cells / 2 + 3)

    rows = []
    for snr in SNRS:
        r = run_mc(trial_algos, dict(N=N, T=T, snr_db=float(snr), targets=spec, algos=ALGOS, grid_spec=grid_spec),
                   args.trials, seed=50, n_jobs=args.jobs, cache_dir=CACHE, tag="F6")
        cr, ct, br, bt = mean_crb(spec, float(snr))
        row = {"snr": float(snr), "crb_r": np.sqrt(cr), "crb_th_deg": np.rad2deg(np.sqrt(ct)),
               "bd_r": np.sqrt(br), "bd_th_deg": np.rad2deg(np.sqrt(bt))}
        for a in ALGOS:
            e = r[f"err_{a}"]  # (trials, K, 4)
            row[a] = {"rmse_r": float(np.sqrt(np.nanmean(e[:, :, 0] ** 2))),
                      "rmse_th_deg": float(np.rad2deg(np.sqrt(np.nanmean(e[:, :, 1] ** 2)))),
                      "p_res": p_res(r[f"res_{a}"]).p,
                      "n_missing": int(np.sum(np.isnan(e[:, 0, 0])))}
        rows.append(row)
        print(f"SNR {snr:+5.0f} dB | sqrtCRB r {row['crb_r']:.4f} (blockdiag {row['bd_r']:.4f}) | "
              + "  ".join(f"{a} {row[a]['rmse_r'] / row['crb_r']:.2f}x P{row[a]['p_res']:.2f}" for a in ALGOS),
              flush=True)

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "F6_rmse_pair.json").write_text(json.dumps(
        {"N": N, "T": T, "r0": R0, "theta": TH, "d_cells": args.d_cells, "trials": args.trials, "rows": rows},
        indent=1))

    setup()
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.3))
    x = np.array([row["snr"] for row in rows])
    for ax, key, crbk, bdk, yl in ((axs[0], "rmse_r", "crb_r", "bd_r", "RMSE(r) (m)"),
                                   (axs[1], "rmse_th_deg", "crb_th_deg", "bd_th_deg", "RMSE(θ) (độ)")):
        for a in ALGOS:
            algo_line(ax, x, [row[a][key] for row in rows], a)
        ax.plot(x, [row[crbk] for row in rows], "--", color=INK, lw=1.5, label="√CRB đầy đủ")
        ax.plot(x, [row[bdk] for row in rows], ":", color=INK2, lw=1.8, label="√CRB chéo khối")
        ax.set_yscale("log")
        ax.set_xlabel("SNR mỗi phần tử, mỗi snapshot (dB)")
        ax.set_ylabel(yl)
    axs[0].legend(fontsize=8)
    fig.suptitle(f"F6: 2 mục tiêu cùng góc θ = {TH:.0f}°, cách {args.d_cells} ô quanh r₀ = {R0:.0f} m; "
                 f"N = {N}, T = {T}, {args.trials} lần MC (RMSE trung bình 2 mục tiêu)", fontsize=10)
    fig.tight_layout()
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / "F6_rmse_pair.png")


if __name__ == "__main__":
    main()
