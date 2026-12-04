"""F8 - robustness (task #34).  Two co-directional targets at theta = 90 deg around r0 = 10 m.

(a) transmit covariance rank (ISAC waveform): orthogonal X (full rank) vs one communication
    beam (user at 20 m, 60 deg) plus a sensing probe of power fraction rho in {0.3, 0.1, 0}.
    rho = 0 is a single beam: rank(R_x) = 1, the echoes are coherent.  B1-r-LS = MUSIC on
    G_hat = Y X^H (X X^H)^-1 (only defined when X X^H is invertible).          1 cell, 0 dB
(b) unequal reflection: |beta_2| / |beta_1| in {0, -10, -20} dB (weak target next to a
    strong one).                                                                1 cell, 0 dB
(c) number of snapshots T in {64, 257, 514, 1028} with an i.i.d. Gaussian X (T < N allowed).
                                                                             0.5 cell, 0 dB
(d) model mismatch in the data (estimators keep the exact, uniform-amplitude model):
    Fresnel phase, 1/r_n amplitude, Toeplitz coupling (c1, c2) = (0.2, 0.05), antenna
    position error std 0.05 lambda.                                       0.3 cell, +10 dB
    (at 1 cell, 0 dB every estimator stayed at P_res = 1.00 under every mismatch, so the
    panel probes the sub-cell regime instead, where only the known-X methods resolve)

Run:  python -m experiments.e8_robustness [--trials 100]
Output: results/figs/F8_robustness.png, results/F8_robustness.json
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from experiments.common import CACHE, FIGS, RESULTS, trial_algos
from experiments.gate_baseline import pair_same_angle
from experiments.plotstyle import ALGO_COLOR, setup
from nfisac.config import ArrayCfg
from nfisac.grids import cell_w
from nfisac.mc import run_mc
from nfisac.metrics import p_res

N, R0, TH = 257, 10.0, 90.0
LAM = 299_792_458.0 / 28e9


def panels(cw: float) -> dict:
    p1 = pair_same_angle(R0, TH, 1.0, cw)
    p05 = pair_same_angle(R0, TH, 0.5, cw)
    p03 = pair_same_angle(R0, TH, 0.3, cw)
    g1 = ("roi", 0.0, 1 / R0, 8, 3.5)
    g05 = ("roi", 0.0, 1 / R0, 8, 3.25)
    g03 = ("roi", 0.0, 1 / R0, 8, 3.15)
    d = dict(targets=p03, grid_spec=g03, T=512, snr_db=10.0)
    user = {"users": [(20.0, 60.0)]}
    return {
        "a": {
            "title": "(a) Hạng R_x: 1 búp truyền thông + tỉ lệ dò ρ",
            "algos": ("B1-r", "B1-r-LS", "P1", "SBL"),
            "cases": [
                ("X trực giao", dict(targets=p1, grid_spec=g1, T=512, waveform="orth")),
                ("ρ = 0.3", dict(targets=p1, grid_spec=g1, T=512, waveform="streams", waveform_kw={**user, "rho": 0.3})),
                ("ρ = 0.1", dict(targets=p1, grid_spec=g1, T=512, waveform="streams", waveform_kw={**user, "rho": 0.1})),
                ("ρ = 0 (1 búp)", dict(targets=p1, grid_spec=g1, T=512, waveform="streams", waveform_kw={**user, "rho": 0.0})),
            ],
        },
        "b": {
            "title": "(b) Mục tiêu yếu cạnh mục tiêu mạnh: |β₂|/|β₁|",
            "algos": ("B1-r", "B3", "P1", "SOMP", "SBL"),
            "cases": [
                (f"{db} dB", dict(targets=[(*p1[0][:3], 1.0), (*p1[1][:3], 10 ** (db / 20))], grid_spec=g1, T=512))
                for db in (0, -10, -20)
            ],
        },
        "c": {
            "title": "(c) Số snapshot T (X Gauss i.i.d.), cặp 0.5 ô",
            "algos": ("B1-r", "B3", "P1", "SOMP", "SBL"),
            "cases": [(f"T = {T}", dict(targets=p05, grid_spec=g05, T=T, waveform="iso")) for T in (64, 257, 514, 1028)],
        },
        "d": {
            "title": "(d) Lệch mô hình trong dữ liệu, cặp 0.3 ô, SNR +10 dB",
            "algos": ("B1-r", "B3", "P1", "SOMP", "SBL"),
            "cases": [
                ("chuẩn", d),
                ("Fresnel", {**d, "echo_kw": {"mode": "fresnel"}}),
                ("biên độ 1/rₙ", {**d, "echo_kw": {"amplitude": True}}),
                ("ghép nối", {**d, "echo_kw": {"coupling": (0.2, 0.05)}}),
                ("sai vị trí 0.05λ", {**d, "echo_kw": {"pos_err_std": 0.05 * LAM}}),
            ],
        },
    }


def main() -> None:
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=100)
    ap.add_argument("--snr", type=float, default=0.0)
    ap.add_argument("--jobs", type=int, default=-1)
    args = ap.parse_args()
    cw = cell_w(ArrayCfg(N))
    P = panels(cw)
    out: dict = {"N": N, "snr": args.snr, "trials": args.trials, "panels": {}}
    for key, pan in P.items():
        res_rows = []
        for label, kw in pan["cases"]:
            r = run_mc(trial_algos, {"N": N, "snr_db": args.snr, "algos": pan["algos"], **kw},
                       args.trials, seed=80, n_jobs=args.jobs, cache_dir=CACHE, tag=f"F8{key}")
            row = {"case": label}
            for a in pan["algos"]:
                pr = p_res(r[f"res_{a}"])
                applicable = bool(np.any(np.isfinite(r[f"time_{a}"])))
                row[a] = {"p": pr.p, "lo": pr.lo, "hi": pr.hi, "applicable": applicable}
            res_rows.append(row)
            print(f"[{key}] {label:16s} " + "  ".join(
                f"{a} {row[a]['p']:.2f}" if row[a]["applicable"] else f"{a}  n/a" for a in pan["algos"]), flush=True)
        out["panels"][key] = {"title": pan["title"], "algos": pan["algos"], "rows": res_rows}

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "F8_robustness.json").write_text(json.dumps(out, indent=1))

    setup()
    fig, axs = plt.subplots(2, 2, figsize=(12.5, 8.0))
    for ax, (key, pan) in zip(axs.ravel(), out["panels"].items(), strict=True):
        rows = pan["rows"]
        algos = pan["algos"]
        nA = len(algos)
        width = 0.8 / nA
        xs = np.arange(len(rows))
        for i, a in enumerate(algos):
            p = np.array([row[a]["p"] for row in rows])
            lo = np.array([row[a]["lo"] for row in rows])
            hi = np.array([row[a]["hi"] for row in rows])
            ok = np.array([row[a]["applicable"] for row in rows])
            xpos = xs - 0.4 + width * (i + 0.5)
            ax.bar(xpos[ok], p[ok], width * 0.92, color=ALGO_COLOR[a], label=a)
            # clip: at p = 0 or 1 the Wilson bound can miss p by a rounding error of ~1e-16
            yerr = [np.clip(p[ok] - lo[ok], 0, None), np.clip(hi[ok] - p[ok], 0, None)]
            ax.errorbar(xpos[ok], p[ok], yerr=yerr, fmt="none", ecolor="#52514e",
                        elinewidth=1, capsize=2)
            for xp in xpos[~ok]:
                ax.text(xp, 0.02, "n/a", ha="center", va="bottom", fontsize=7, color="#52514e", rotation=90)
        ax.set_xticks(xs, [row["case"] for row in rows], fontsize=9)
        ax.set_ylim(0, 1.08)
        ax.set_ylabel("P_res")
        ax.set_title(pan["title"], fontsize=10)
        ax.grid(axis="x", visible=False)
        ax.legend(fontsize=7, ncol=nA, loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False)
    fig.suptitle(f"F8: độ bền vững, 2 mục tiêu cùng góc θ = {TH:.0f}° quanh r₀ = {R0:.0f} m, N = {N}, "
                 f"SNR {args.snr:+.0f} dB (trừ khi ghi khác), {args.trials} lần MC (thanh lỗi: Wilson 95%)",
                 fontsize=10)
    fig.tight_layout()
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / "F8_robustness.png")


if __name__ == "__main__":
    main()
