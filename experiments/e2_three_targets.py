"""F3 - three co-directional targets (10, 25, 40 m at theta = 90 deg), N = 257.

(a) far-field MUSIC spectrum (B0): one angle, no range information;
(b) near-field 2D-MUSIC spectrum (B1) with B1-r and P1 estimates (one realisation);
plus P_res over Monte-Carlo trials for B0 (angle-only criterion), B1-r, B3 and P1.
In cells: w = 0.1, 0.04, 0.025 1/m -> separations 2.2 and 0.55 range cells.

Run:  python -m experiments.e2_three_targets [--trials 100] [--snr 0]
Output: results/figs/F3_three_targets.png, results/F3_three_targets.json
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from experiments.common import (
    CACHE,
    D2R,
    FIGS,
    RESULTS,
    build_b0,
    build_music,
    build_p1,
    trial_algos,
)
from experiments.plotstyle import ALGO_COLOR, INK, SEQ, setup
from nfisac.config import ArrayCfg, Target
from nfisac.mc import run_mc
from nfisac.metrics import p_res
from nfisac.signal import make_waveform, noise_var_from_snr, simulate_echo

N, T = 257, 512
SPEC = [(10.0, 90.0, 0.0), (25.0, 90.0, 0.0), (40.0, 90.0, 0.0)]
GRID = ("band", 0.0, 12, 3.0, 60.0)
ALGOS = ("B0", "B1-r", "B3", "P1")


def main() -> None:
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=100)
    ap.add_argument("--snr", type=float, default=0.0)
    ap.add_argument("--jobs", type=int, default=-1)
    args = ap.parse_args()

    r = run_mc(trial_algos, dict(N=N, T=T, snr_db=args.snr, targets=SPEC, algos=ALGOS, grid_spec=GRID),
               args.trials, seed=30, n_jobs=args.jobs, cache_dir=CACHE, tag="F3")
    pr = {a: p_res(r[f"res_{a}"]).__dict__ for a in ALGOS}
    print(f"SNR {args.snr:+.0f} dB, {args.trials} trials, P_res:",
          {a: f"{v['p']:.2f} [{v['lo']:.2f},{v['hi']:.2f}]" for a, v in pr.items()})

    # one realisation for the spectra
    cfg = ArrayCfg(N)
    rng = np.random.default_rng(7)
    tg = [Target(rr, th * D2R, np.exp(1j * rng.uniform(0, 2 * np.pi))) for rr, th, _ in SPEC]
    X = make_waveform(cfg, T, kind="orth", rng=rng)
    Y = simulate_echo(cfg, tg, X, noise_var_from_snr(args.snr), rng)
    b0 = build_b0(N)
    b0.keep_spectrum = True
    e0 = b0.fit(Y, 3)
    m = build_music(N, GRID, True)
    m.keep_spectrum = True
    e1 = m.fit(Y, 3)
    e_p1 = build_p1(N).fit(Y, 3, X)

    setup()
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.3), gridspec_kw={"width_ratios": [1, 1.25]})
    th0 = np.rad2deg(np.arccos(b0.u))
    P0 = e0.extra["spectrum"]
    axs[0].plot(th0, 10 * np.log10(P0 / P0.max()), color=ALGO_COLOR["B0"], lw=1.5)
    axs[0].axvline(90, color=INK, ls="--", lw=1)
    axs[0].set_xlim(80, 100)
    axs[0].set_xlabel("θ (độ)")
    axs[0].set_ylabel("Phổ MUSIC trường xa (dB)")
    axs[0].set_title("(a) B0: chỉ có góc, 3 mục tiêu chồng lên một hướng", fontsize=10)

    g = m.grid
    P = e1.extra["spectrum"]
    sel = (np.rad2deg(np.arccos(g.u)) > 88.5) & (np.rad2deg(np.arccos(g.u)) < 91.5)
    th = np.rad2deg(np.arccos(g.u[sel]))
    pm = axs[1].pcolormesh(th, 1 / g.w, 10 * np.log10(P[sel] / P.max()).T, cmap=SEQ, vmin=-30, vmax=0,
                           shading="auto")
    plt.colorbar(pm, ax=axs[1], label="Phổ 2D-MUSIC (dB)")
    for t in tg:
        axs[1].plot(np.rad2deg(t.theta), t.r, "o", mfc="none", mec=INK, ms=12, mew=1.5)
    for t in e1.targets:
        axs[1].plot(np.rad2deg(t.theta), t.r, "s", mfc="none", mec=ALGO_COLOR["B1-r"], ms=8, mew=2)
    for t in e_p1.targets:
        axs[1].plot(np.rad2deg(t.theta), t.r, "+", color="#ffffff", ms=13, mew=3.5)
        axs[1].plot(np.rad2deg(t.theta), t.r, "+", color=ALGO_COLOR["P1"], ms=12, mew=2)
    axs[1].set_ylim(5, 60)
    axs[1].set_xlabel("θ (độ)")
    axs[1].set_ylabel("r (m)")
    axs[1].grid(False)
    axs[1].set_title("(b) Phổ B1 (1 lần chạy): ○ thật, □ B1-r, + P1", fontsize=10)
    fig.suptitle(f"3 mục tiêu cùng góc (10, 25, 40 m), N = {N}, T = {T}, SNR {args.snr:+.0f} dB.  "
                 f"P_res ({args.trials} lần MC): "
                 + ", ".join(f"{a} {pr[a]['p']:.2f}" for a in ALGOS), fontsize=10)
    fig.tight_layout()
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / "F3_three_targets.png")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "F3_three_targets.json").write_text(json.dumps(
        {"snr": args.snr, "trials": args.trials, "p_res": pr,
         "example": {"B1-r": [(t.r, np.rad2deg(t.theta)) for t in e1.targets],
                     "P1": [(t.r, np.rad2deg(t.theta)) for t in e_p1.targets]}}, indent=1))


if __name__ == "__main__":
    main()
