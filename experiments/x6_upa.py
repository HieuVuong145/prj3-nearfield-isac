"""X6 - planar array prototype (experiments/ext/upa.py): 3-D localisation, 32 x 32 = 1024 elements.

(a) two targets in different directions (azimuth and elevation), about 1 m away: RMSE vs SNR
    against the CRB, for the two direction cosines and the range;
(b) two targets in the same 3-D direction around r0 = 1 m: P_res vs separation in range cells.
Also prints aperture / Rayleigh distance / cells of planar and linear arrays.

T = 1024, orthogonal X, random reflection phases.  Short distances are needed because the aperture
of a 32 x 32 array is only 0.23 m (Rayleigh distance 10 m).

Run:  python -m experiments.x6_upa [--trials 100]
Output: results/ext/X6_upa.json|png
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from experiments.common import CACHE, RESULTS
from experiments.ext import upa
from experiments.plotstyle import ALGO_COLOR, INK, INK2, setup
from nfisac.mc import run_mc
from nfisac.metrics import p_res

EXT = RESULTS / "ext"
T, NX = 1024, 32
PAIR = [[0.10, -0.10, 1.25], [-0.20, 0.15, 0.80]]  # (ux, uz, w): r = 0.80 and 1.25 m
SNRS_A = (-30.0, -20.0, -10.0, 0.0, 10.0)
SNRS_B = (-30.0, -10.0)
D_CELLS = (0.1, 0.2, 0.3, 0.5, 0.7, 1.0)


def trial_upa(rng, eta: list, snr_db: float) -> dict:
    cfg = upa.UPA(NX, NX)
    eta = np.array(eta)
    beta = np.exp(1j * rng.uniform(0, 2 * np.pi, len(eta)))
    Q = upa.simulate_q(cfg, eta, beta, T, snr_db, rng)
    est = upa.estimate(cfg, Q, T, len(eta))
    cell = np.array(upa.cells(cfg))
    err = upa.match_errors(est, eta, cell)
    sep = np.abs(eta[0] - eta[1])
    thr = np.where(sep < 1e-9, 0.5 * cell, sep / 2)        # same rule as nfisac.metrics
    i = np.arange(len(eta))
    true_r = 1 / eta[:, 2]
    return {"err": err, "err_r": 1 / (eta[i, 2] + err[:, 2]) - true_r, "res": bool(np.all(np.abs(err) < thr)),
            "crb": upa.crb(cfg, eta, beta, T, snr_db)}


def main() -> None:
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=100)
    ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args()
    out = {"trials": args.trials, "T": T, "arrays": [], "rmse": [], "resolution": []}
    for nx, nz in ((257, 1), (16, 16), (32, 32), (1024, 1)):
        c = upa.UPA(nx, nz)
        cu, cz, cw = upa.cells(c, 0.1)
        out["arrays"].append({"Nx": nx, "Nz": nz, "N": c.N, "aperture": c.aperture, "rayleigh": c.rayleigh,
                              "cell_ux": cu, "cell_uz": cz if nz > 1 else None, "cell_w": cw})
        print(f"{nx} x {nz}: D {c.aperture:.3f} m, Rayleigh {c.rayleigh:.1f} m, cell w {cw:.4f} 1/m")
    r = np.array([1 / e[2] for e in PAIR])
    for snr in SNRS_A:
        m = run_mc(trial_upa, dict(eta=PAIR, snr_db=snr), args.trials, seed=93, n_jobs=args.jobs, cache_dir=CACHE, tag="X6a")
        crb = np.sqrt(np.mean(m["crb"] ** 2, axis=0))
        row = {"snr": snr, "p_res": p_res(m["res"]).p,
               "rmse_ux": float(np.sqrt(np.mean(m["err"][..., 0] ** 2))), "crb_ux": float(np.sqrt(np.mean(crb[:, 0] ** 2))),
               "rmse_uz": float(np.sqrt(np.mean(m["err"][..., 1] ** 2))), "crb_uz": float(np.sqrt(np.mean(crb[:, 1] ** 2))),
               "rmse_r": float(np.sqrt(np.mean(m["err_r"] ** 2))), "crb_r": float(np.sqrt(np.mean((crb[:, 2] * r**2) ** 2)))}
        out["rmse"].append(row)
        print("  ".join(f"{k} {v:.3g}" for k, v in row.items()), flush=True)
    cw = upa.cells(upa.UPA(NX, NX))[2]
    out["cell_w_1m"] = cw
    for snr in SNRS_B:
        for d in D_CELLS:
            eta = [[0.1, 0.1, 1 - d * cw / 2], [0.1, 0.1, 1 + d * cw / 2]]
            m = run_mc(trial_upa, dict(eta=eta, snr_db=snr), args.trials, seed=94, n_jobs=args.jobs, cache_dir=CACHE, tag="X6b")
            pr = p_res(m["res"])
            out["resolution"].append({"snr": snr, "d_cells": d, "dr": 1 / eta[0][2] - 1 / eta[1][2], "p": pr.p, "lo": pr.lo, "hi": pr.hi})
            print(f"SNR {snr:+.0f} d {d:.1f} cells (dr {out['resolution'][-1]['dr']:.2f} m): P_res {pr.p:.2f}", flush=True)
    EXT.mkdir(parents=True, exist_ok=True)
    (EXT / "X6_upa.json").write_text(json.dumps(out, indent=1))

    setup()
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.2))
    blue, green = ALGO_COLOR["P1"], ALGO_COLOR["SOMP"]
    x = SNRS_A
    for k, c, lab in (("ux", blue, "uₓ"), ("uz", green, "u_z")):
        axs[0].semilogy(x, [q[f"rmse_{k}"] for q in out["rmse"]], "o" if k == "ux" else "s", color=c, label=f"RMSE {lab}")
        axs[0].semilogy(x, [q[f"crb_{k}"] for q in out["rmse"]], "--" if k == "ux" else ":", color=INK, lw=1.4, label=f"√CRB {lab}")
    axs[0].set_title("(a) Sai số hướng (cosin chỉ phương)", fontsize=10)
    axs[1].semilogy(x, [q["rmse_r"] for q in out["rmse"]], "o", color=blue, label="RMSE r")
    axs[1].semilogy(x, [q["crb_r"] for q in out["rmse"]], "--", color=INK, lw=1.4, label="√CRB r")
    axs[1].set_title("(a) Sai số khoảng cách (m)", fontsize=10)
    for snr, c, mk in ((-30.0, green, "s"), (-10.0, blue, "o")):
        sub = [q for q in out["resolution"] if q["snr"] == snr]
        axs[2].plot(D_CELLS, [q["p"] for q in sub], color=c, marker=mk, label=f"SNR {snr:+.0f} dB")
        axs[2].fill_between(D_CELLS, [q["lo"] for q in sub], [q["hi"] for q in sub], color=c, alpha=0.1, lw=0)
    axs[2].set_title("(b) P_res, hai mục tiêu cùng hướng quanh 1 m", fontsize=10)
    axs[2].set_xlabel("Độ tách (ô khoảng cách)")
    axs[2].set_ylim(-0.03, 1.03)
    for ax in axs[:2]:
        ax.set_xlabel("SNR (dB)")
    for ax in axs:
        ax.legend(fontsize=8)
    fig.suptitle(f"X6: mảng phẳng 32 × 32, T = {T}, {args.trials} lần MC", fontsize=10, color=INK2)
    fig.tight_layout()
    fig.savefig(EXT / "X6_upa.png")


if __name__ == "__main__":
    main()
