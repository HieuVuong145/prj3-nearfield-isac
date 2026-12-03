"""F7 - run time vs array size N in {129, 257, 513}  (task #33).

Scenario: two well-separated targets (10 m, 80 deg) and (20 m, 95 deg), SNR 0 dB, T = 2N,
orthogonal X.  All estimators search the whole region r in [3, 60] m, theta in [30, 150] deg:
B1-r uses the full fine grid (ov = 8), B3/P1 their own coarse-to-fine search, SOMP/SBL the
polar dictionary (cs_mu = 0.8).  Trials run serially (n_jobs = 1) so that timings are
comparable; one-off construction (dictionary, grid) is excluded and reported separately.

Run:  python -m experiments.e6_complexity [--trials 5]
Output: results/figs/F7_complexity.png, results/F7_complexity.json
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from experiments.common import (
    FIGS,
    REGION,
    RESULTS,
    build_music,
    build_p1,
    build_sparse,
    trial_algos,
)
from experiments.plotstyle import algo_line, setup
from nfisac.mc import run_mc

NS = (129, 257, 513)
ALGOS = ("B1-r", "B3", "P1", "SOMP", "SBL")
TARGETS = [(10.0, 80.0, 0.0), (20.0, 95.0, 0.0)]
GRID = ("full", 3.0, 60.0, 30.0, 150.0)


def main() -> None:
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=5)
    args = ap.parse_args()
    rows = []
    for N in NS:
        t0 = time.perf_counter()
        sp = build_sparse(N, "somp", REGION)
        build_sparse(N, "sbl", REGION)
        t_dict = time.perf_counter() - t0
        g = build_music(N, GRID, True).grid
        build_p1(N, REGION)
        r = run_mc(trial_algos, dict(N=N, T=2 * N, snr_db=0.0, targets=TARGETS, algos=ALGOS, grid_spec=GRID),
                   args.trials, seed=60, n_jobs=1)
        row = {"N": N, "grid_points_B1": int(g.size), "dict_atoms": int(sp.u.size), "t_dict_build": t_dict,
               "dict_mem_MB": float(sp.Psi.nbytes / 1e6)}
        for a in ALGOS:
            row[a] = {"time_median": float(np.median(r[f"time_{a}"])), "p_res": float(np.mean(r[f"res_{a}"]))}
        rows.append(row)
        print(f"N {N}: grid {g.size} pts, dict {sp.u.size} atoms ({row['dict_mem_MB']:.0f} MB, built in {t_dict:.1f} s) | "
              + "  ".join(f"{a} {row[a]['time_median'] * 1e3:.0f} ms (P{row[a]['p_res']:.1f})" for a in ALGOS), flush=True)
        # free the large per-N caches before the next N
        build_sparse.cache_clear()
        build_music.cache_clear()

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "F7_complexity.json").write_text(json.dumps({"trials": args.trials, "rows": rows}, indent=1))

    setup()
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.2))
    x = np.array(NS)
    for a in ALGOS:
        algo_line(axs[0], x, [row[a]["time_median"] for row in rows], a)
    axs[0].set_xscale("log", base=2)
    axs[0].set_yscale("log")
    axs[0].set_xticks(x, [str(n) for n in x])
    axs[0].set_xlabel("Số anten N")
    axs[0].set_ylabel("Thời gian mỗi lần ước lượng (s), trung vị")
    axs[0].legend(fontsize=8)
    axs[0].set_title("(a) Thời gian chạy (CPU, tuần tự)", fontsize=10)
    axs[1].plot(x, [row["grid_points_B1"] for row in rows], "-o", color="#1baf7a", label="Điểm lưới B1 (ov = 8)")
    axs[1].plot(x, [row["dict_atoms"] for row in rows], "-v", color="#e87ba4", label="Atom từ điển (μ = 0.8)")
    ref = rows[0]["grid_points_B1"] * (x / x[0]) ** 3
    axs[1].plot(x, ref, ":", color="#52514e", label="∝ N³")
    axs[1].set_xscale("log", base=2)
    axs[1].set_yscale("log")
    axs[1].set_xticks(x, [str(n) for n in x])
    axs[1].set_xlabel("Số anten N")
    axs[1].set_ylabel("Số điểm")
    axs[1].legend(fontsize=8)
    axs[1].set_title("(b) Kích thước lưới / từ điển", fontsize=10)
    fig.suptitle(f"F7: độ phức tạp, 2 mục tiêu, SNR 0 dB, T = 2N, {args.trials} lần mỗi N; toàn miền 3–60 m, 30–150°",
                 fontsize=10)
    fig.tight_layout()
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / "F7_complexity.png")


if __name__ == "__main__":
    main()
