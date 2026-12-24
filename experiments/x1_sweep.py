"""X1 / X2 - range-resolution threshold vs the target distance r0 (H1) and vs the array size N (H5).

Same trial as F4 (``trial_algos``: two co-directional targets at theta = 90 deg, w0 -/+ delta/2,
delta in broadside range cells, random reflection phases), only r0 or N changes:

  --mode r0 : N = 257, r0 in {5, 10, 20, 30} m            -> X1  (H1: delta_r ~ r0^2)
  --mode N  : r0 = 10 m, N in {129, 257, 513}             -> X2  (H5: delta_r ~ 1/N^2)

The point (N = 257, r0 = 10 m) is exactly F4 (same parameters, seed and trial count), so it is
read back from the F4 cache instead of being recomputed.  Separations that do not fit inside the
search region (r <= 60 m) are skipped (r0 = 30 m stops at 1 cell, N = 129 at 1.5 cells).

T = 512 as in F4, except N = 513 where the orthogonal waveform needs T >= N (T = 514, +0.02 dB).
"HYB" (P1 with the B3 U SOMP coarse stage, experiments/ext/hybrid.py) runs on the same echoes.

N = 513 costs about a minute per trial with every method, so only B1-r (= B3), SOMP (= SBL) and HYB
run there, up to 1 cell (HYB up to 0.5); the omitted ones coincide with a kept one or (P1) contain B3 again.

The threshold d90 is where P_res crosses 0.9 for good: interpolated in log(separation) between the
last tested separation below 0.9 and the next one.  It is an upper bound ("censored") when even the
smallest separation reaches 0.9.  It is given in cells (Delta w / cell_w) and in metres.  With the Fresnel model cell_w does not depend on r0,
so H1 predicts a constant threshold in cells; H5 predicts a threshold in Delta w that falls at
least like cell_w ~ 1/N^2 (faster if the extra array gain also shrinks the threshold in cells).

Run:  python -m experiments.x1_sweep --mode r0 [--trials 100]
      python -m experiments.x1_sweep --mode N  [--trials 100 --jobs 6]
Output: results/ext/X1_r0.json|png, results/ext/X2_N.json|png
"""
from __future__ import annotations

import argparse
import json
from functools import lru_cache

import numpy as np

from experiments.common import CACHE, D2R, REGION, RESULTS, targets_from_spec, trial_algos
from experiments.e3_resolution import ALGOS, D_CELLS, SNRS
from experiments.ext.hybrid import make_hybrid
from experiments.gate_baseline import pair_same_angle
from experiments.plotstyle import INK, INK2, algo_line, setup
from experiments.srl_calibration import snr_min_range
from nfisac.config import ArrayCfg
from nfisac.grids import cell_u, cell_w
from nfisac.mc import run_mc
from nfisac.metrics import is_resolved, p_res
from nfisac.signal import make_waveform, noise_var_from_snr, simulate_echo

THETA, R_MAX = 90.0, 60.0
F4_TRIALS, F4_SEED = 200, 40
EXT = RESULTS / "ext"
ALL = (*ALGOS, "HYB")
ALGOS_513 = ("B1-r", "SOMP")


def n_snap(N: int) -> int:
    return max(512, N + 1) if N > 512 else 512


@lru_cache(maxsize=1)
def build_hybrid(N: int):
    r0, r1, t0, t1 = REGION
    return make_hybrid(ArrayCfg(N), r0, r1, t0 * D2R, t1 * D2R)


def trial_hyb(rng, N: int, T: int, snr_db: float, targets: list) -> dict:
    """HYB on the same echo as ``trial_algos`` (random numbers drawn in the same order)."""
    cfg = ArrayCfg(N)
    tg = targets_from_spec([(t[0], t[1], float(rng.uniform(0, 2 * np.pi))) for t in targets])
    X = make_waveform(cfg, T, kind="orth", rng=rng)
    Y = simulate_echo(cfg, tg, X, noise_var_from_snr(snr_db), rng)
    res = build_hybrid(N).fit(Y, len(tg), X)
    return {"res_HYB": is_resolved(res.targets, tg, cell_u(cfg), cell_w(cfg)), "time_HYB": res.runtime_s}


def d90(d: list[float], p: list[float]) -> tuple[float | None, bool]:
    """(threshold in cells, censored) - see the module docstring."""
    below = [i for i, v in enumerate(p) if v < 0.9]
    if not below:
        return d[0], True
    i = below[-1]
    if i == len(d) - 1:
        return None, False
    x = np.interp(0.9, [p[i], p[i + 1]], np.log([d[i], d[i + 1]]))
    return float(np.exp(x)), False


def feasible(r0: float, dc: float, cw: float) -> bool:
    """Both targets inside the search region (3 m <= r <= R_MAX)."""
    w_lo, w_hi = 1 / r0 - dc * cw / 2, 1 / r0 + dc * cw / 2
    return w_lo >= 1 / R_MAX and w_hi <= 1 / 3.0


def delta_r(r0: float, d_cells: float, cw: float) -> float:
    """Exact range gap (m) of the pair w0 -/+ delta/2 (about delta_w * r0^2)."""
    dw = d_cells * cw
    return 1 / (1 / r0 - dw / 2) - 1 / (1 / r0 + dw / 2)


def gap(mode: str, p: dict, t: float) -> float:
    """Plotted / fitted threshold: Delta r (m) vs r0; Delta w (1/m) vs N.

    At N = 129 the pair is so wide (5.5 to 55 m at 1.5 cells) that Delta r is no longer
    proportional to Delta w, so the N scaling is measured on Delta w = Delta(1/r).
    """
    return delta_r(p["r0"], t, p["cell_w"]) if mode == "r0" else t * p["cell_w"]


def srl_cells(N: int, r0: float, snr: float) -> float:
    d = np.logspace(np.log10(0.02), np.log10(3.0), 40)
    s = snr_min_range(N, n_snap(N), r0, THETA, d)
    if snr >= s[0]:
        return float(d[0])
    if snr < s[-1]:
        return float("nan")
    return float(np.interp(-snr, -s, d))


def run_point(N: int, r0: float, snrs, d_cells, trials: int, jobs: int) -> dict:
    cfg = ArrayCfg(N)
    cw = cell_w(cfg)
    is_f4 = N == 257 and r0 == 10.0
    T = n_snap(N)
    n_tr = F4_TRIALS if is_f4 else trials
    algos = ALGOS if N < 513 else ALGOS_513
    names = (*algos, "HYB")
    rows = []
    for snr in snrs:
        for dc in d_cells:
            if not feasible(r0, dc, cw) or (N >= 513 and dc > 1.0):
                continue
            tg = pair_same_angle(r0, THETA, dc, cw)
            spec = ("roi", float(np.cos(THETA * D2R)), 1 / r0, 8, dc / 2 + 3)  # = F4 exactly
            params = dict(N=N, T=T, snr_db=snr, targets=tg, algos=algos, grid_spec=spec)
            tag = "F45_range_90" if is_f4 else f"X1_N{N}_r{r0:g}"
            r = run_mc(trial_algos, params, n_tr, seed=F4_SEED, n_jobs=jobs, cache_dir=CACHE, tag=tag)
            if N < 513 or dc <= 0.5:  # HYB: P_res = 1.00 from 0.5 cell on at N = 129 and 257
                r |= run_mc(trial_hyb, dict(N=N, T=T, snr_db=snr, targets=tg), n_tr, seed=F4_SEED,
                            n_jobs=jobs, cache_dir=CACHE, tag=f"X1hyb_N{N}_r{r0:g}")
            row = {"snr": snr, "d_cells": dc}
            for a in (a for a in names if f"res_{a}" in r):
                pr = p_res(r[f"res_{a}"])
                row[a] = {"p": pr.p, "lo": pr.lo, "hi": pr.hi, "time_median": float(np.median(r[f"time_{a}"]))}
            rows.append(row)
            print(f"N {N} r0 {r0:g} m  SNR {snr:+.0f} dB  d = {dc:4.2f}  "
                  + "  ".join(f"{a} {row[a]['p']:.2f}" for a in names if a in row), flush=True)
    thr = {}
    for snr in snrs:
        sub = [row for row in rows if row["snr"] == snr]
        tested = max(row["d_cells"] for row in sub)
        thr[str(snr)] = {}
        for a in names:
            thr[str(snr)][a], cens = d90([row["d_cells"] for row in sub if a in row],
                                         [row[a]["p"] for row in sub if a in row])
            if cens:
                thr[str(snr)].setdefault("censored", []).append(a)
        thr[str(snr)]["max_tested"] = tested
    return {"N": N, "T": T, "r0": r0, "cell_w": cw, "trials": n_tr, "rows": rows, "threshold_cells": thr,
            "srl_cells": {str(s): srl_cells(N, r0, s) for s in snrs}}


def slopes(out: dict, mode: str) -> dict:
    """Least-squares slope of log(gap) vs log(r0) or log(N), uncensored thresholds only."""
    res = {}
    for snr in out["snrs"]:
        for a in ALL:
            x, y = [], []
            for p in out["points"]:
                th = p["threshold_cells"][str(snr)]
                if th.get(a) and a not in th.get("censored", []):
                    x.append(np.log(p[mode]))
                    y.append(np.log(gap(mode, p, th[a])))
            if len(x) >= 2:
                res[f"{a} {snr:+.0f} dB"] = {"slope": float(np.polyfit(x, y, 1)[0]), "points": len(x)}
    return res


def plot(out: dict, mode: str, path) -> None:
    import matplotlib.pyplot as plt

    setup()
    pts = out["points"]
    snrs = out["snrs"]
    fig, axs = plt.subplots(1, len(snrs), figsize=(6.2 * len(snrs), 4.2), squeeze=False)
    for ax, snr in zip(axs[0], snrs, strict=True):
        key = str(snr)
        xs = np.array([p["r0"] if mode == "r0" else p["N"] for p in pts], dtype=float)
        for a in ALL:
            y, x_ok = [], []
            for p, xv in zip(pts, xs, strict=True):
                t = p["threshold_cells"][key].get(a)
                if t is None:
                    continue
                y.append(gap(mode, p, t))
                x_ok.append(xv)
            if y:
                ls = "--" if a in ("B3", "SBL") else "-"  # B3 / B1-r and SBL / SOMP nearly coincide
                if a == "HYB":
                    ax.plot(x_ok, y, color="#6250d6", marker="X", label="HYB", markeredgecolor="#fcfcfb")
                else:
                    algo_line(ax, x_ok, y, a, ls=ls)
        # reference slope through the P1 point at the reference configuration
        ref = [p for p in pts if (p["r0"] == 10.0 and p["N"] == 257)]
        t_ref = ref[0]["threshold_cells"][key]["HYB"] if ref else None
        if t_ref is not None:
            y0 = gap(mode, ref[0], t_ref)
            xr = np.linspace(xs.min(), xs.max(), 50)
            if mode == "r0":
                ax.plot(xr, y0 * (xr / 10.0) ** 2, ":", color=INK, lw=1.4, label="∝ r₀² (qua điểm HYB)")
            else:
                ax.plot(xr, y0 * (xr / 257.0) ** -2, ":", color=INK, lw=1.4, label="∝ 1/N² (qua điểm HYB)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(xs, [f"{v:g}" for v in xs])
        ax.minorticks_off()
        ax.set_xlabel("r₀ (m)" if mode == "r0" else "Số phần tử N")
        ax.set_ylabel("Ngưỡng tách " + ("Δr (m)" if mode == "r0" else "Δ(1/r) (1/m)") + ", P_res ≥ 0,9")
        ax.set_title(f"SNR {snr:+.0f} dB", fontsize=10)
        ax.legend(fontsize=8)
    what = "N = 257, θ = 90°" if mode == "r0" else "r₀ = 10 m, θ = 90°"
    fid = "X1" if mode == "r0" else "X2"
    fig.suptitle(f"{fid}: ngưỡng tách theo khoảng cách ({what}); thiếu điểm = chưa đạt 0,9 trong dải độ tách đã quét",
                 fontsize=10, color=INK2)
    fig.tight_layout()
    fig.savefig(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("r0", "N"), required=True)
    ap.add_argument("--values", default=None, help="comma-separated r0 (m) or N values")
    ap.add_argument("--snrs", default="-10,10")
    ap.add_argument("--trials", type=int, default=100)
    ap.add_argument("--jobs", type=int, default=-1)
    args = ap.parse_args()
    snrs = tuple(float(s) for s in args.snrs.split(","))
    snrs = tuple(s for s in SNRS if s in snrs) or snrs
    d_cells = D_CELLS
    if args.mode == "r0":
        vals = [float(v) for v in (args.values or "5,10,20,30").split(",")]
        cfgs = [(257, v) for v in vals]
    else:
        vals = [int(v) for v in (args.values or "129,257,513").split(",")]
        cfgs = [(v, 10.0) for v in vals]
    points = [run_point(N, r0, snrs, d_cells, args.trials, args.jobs) for N, r0 in cfgs]
    out = {"mode": args.mode, "theta": THETA, "snrs": list(snrs), "points": points}
    EXT.mkdir(parents=True, exist_ok=True)
    name = "X1_r0" if args.mode == "r0" else "X2_N"
    (EXT / f"{name}.json").write_text(json.dumps(out, indent=1))
    print("\nThreshold (cells) [and Delta r in m]:")
    for p in points:
        for s in snrs:
            th = p["threshold_cells"][str(s)]
            print(f"  N {p['N']:3d} r0 {p['r0']:4.0f} m SNR {s:+.0f}: SRL {p['srl_cells'][str(s)]:.3f}  " + "  ".join(
                f"{a} " + (f"{'<=' if a in th.get('censored', []) else ''}{th[a]:.3f} [{delta_r(p['r0'], th[a], p['cell_w']):.3f} m]"
                           if th[a] else "-") for a in ALL if a in th))
    out["slopes"] = slopes(out, args.mode)
    print("log-log slope:", json.dumps(out["slopes"], indent=1))
    (EXT / f"{name}.json").write_text(json.dumps(out, indent=1))
    plot(out, args.mode, EXT / f"{name}.png")


if __name__ == "__main__":
    main()
