"""Theory audit and requirement scorecard (V1, V2).

V1 - is the theory of the reference papers applied correctly?  (all analytic except panel f)
  (a) field regions: phase error of the planar (far-field) and Fresnel approximations
      against the exact spherical model; Rayleigh distance 2D^2/lambda = pi/8 error [QGS (1)]
  (b) uniform-amplitude (USW) validity: Upsilon = min/max element power, threshold 0.9 [LZ §III]
  (c) resolution cells: exact coherence vs the Cui-Dai Fresnel coherence [LZ (81)]
  (d) FIM of nfisac.crb vs Slepian-Bangs with a numerically differentiated mean and vs the
      closed form of Wang-Mu-Liu (25)-(29)
  (e) scaling with N: sqrt(CRB_u) ~ N^-1.5, sqrt(CRB_w) ~ N^-2.5, cell_w ~ N^-2 (theory of H5)
  (f) Monte-Carlo: does the USW assumption matter at theta = 60 deg (Upsilon = 0.87 < 0.9)?
      Same trials with data generated with the 1/r_n amplitudes, estimators unchanged.
V2 - requirement scorecard from the full-run outputs (F2, F4, F5, F6, F7, F8): no new runs.

Run:  python -m experiments.verify_theory [--trials 100]
Output: results/figs/V1_theory.png, results/figs/V2_scorecard.png, results/verify_theory.json
The independent re-implementations of the paper equations are also in tests/test_theory.py.
"""
from __future__ import annotations

import argparse
import csv
import json

import numpy as np
from scipy.optimize import brentq

from experiments.common import CACHE, D2R, FIGS, RESULTS, trial_algos
from experiments.gate_baseline import pair_same_angle
from experiments.plotstyle import ALGO_COLOR, ALGO_MARKER, INK, INK2, SEQ, SURFACE, algo_line, setup
from nfisac.config import ArrayCfg, Target
from nfisac.crb import crb, crb_uw, fim
from nfisac.geometry import steering
from nfisac.grids import cell_u, cell_w
from nfisac.mc import run_mc
from nfisac.metrics import p_res
from nfisac.signal import simulate_echo

N, T = 257, 512
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"  # palette slots 1-3 (plotstyle)


# ------------------------------------------------------------------ analytic checks
def phase_errors(cfg: ArrayCfg, rs: np.ndarray, th: float) -> tuple[np.ndarray, np.ndarray]:
    far, fre = [], []
    for r in rs:
        a = steering(cfg, r, th)
        far.append(np.max(np.abs(np.angle(a * steering(cfg, r, th, mode="far").conj()))))
        fre.append(np.max(np.abs(np.angle(a * steering(cfg, r, th, mode="fresnel").conj()))))
    return np.array(far), np.array(fre)


def upsilon(cfg: ArrayCfg, r: np.ndarray, th: float) -> np.ndarray:
    x = cfg.n * cfg.d
    rn = np.sqrt(np.asarray(r)[:, None] ** 2 + x**2 - 2 * np.asarray(r)[:, None] * x * np.cos(th))
    return (rn.min(axis=1) / rn.max(axis=1)) ** 2


def coherence_w(cfg: ArrayCfg, th: float, dws: np.ndarray, r0: float = 10.0) -> tuple[np.ndarray, np.ndarray]:
    a0 = steering(cfg, r0, th)
    ex = np.array([abs(np.vdot(a0, steering(cfg, 1 / (1 / r0 + dw), th))) / cfg.N for dw in dws])
    nd2 = (cfg.n * cfg.d) ** 2
    fr = np.array([abs(np.mean(np.exp(1j * np.pi * nd2 * np.sin(th) ** 2 * dw / cfg.lam))) for dw in dws])
    return ex, fr


def fresnel_cell_w(cfg: ArrayCfg, th: float) -> float:
    nd2 = (cfg.n * cfg.d) ** 2

    def f(dw):
        return abs(np.mean(np.exp(1j * np.pi * nd2 * np.sin(th) ** 2 * dw / cfg.lam))) - 0.5

    hi = 1e-5
    while f(hi) > 0:
        hi *= 1.2
    return brentq(f, hi / 1.2, hi, xtol=1e-14)


def fim_checks() -> dict:
    """Entries of the library FIM against two independent computations."""
    rng = np.random.default_rng(2)
    # (i) Slepian-Bangs, K = 2, arbitrary X, T < N
    cfg = ArrayCfg(33)
    X = rng.standard_normal((33, 24)) + 1j * rng.standard_normal((33, 24))
    s2 = 0.5
    p0 = np.array([5.0, 6.5, 80 * D2R, 95 * D2R, 1.0, -0.4, 0.3, 0.9])

    def mu(p):
        tg = [Target(p[k], p[2 + k], complex(p[4 + k], p[6 + k])) for k in range(2)]
        return simulate_echo(cfg, tg, X, 0.0).ravel()

    h = np.array([1e-6, 1e-6, 1e-7, 1e-7, 1e-6, 1e-6, 1e-6, 1e-6])
    E = np.eye(8)
    D = np.stack([(mu(p0 + h[i] * E[i]) - mu(p0 - h[i] * E[i])) / (2 * h[i]) for i in range(8)], axis=1)
    J_sb = 2 / s2 * np.real(D.conj().T @ D)
    tg = [Target(p0[k], p0[2 + k], complex(p0[4 + k], p0[6 + k])) for k in range(2)]
    J_lib = fim(cfg, tg, X @ X.conj().T / 24, 24, s2)
    # (ii) Wang-Mu-Liu (26)-(29), K = 1, coloured R_x
    cfg2 = ArrayCfg(65)
    X2 = rng.standard_normal((65, 80)) + 1j * rng.standard_normal((65, 80))
    X2[:5] *= 4.0
    Rx = X2 @ X2.conj().T / 80
    r, th, b, s2b = 7.0, 75 * D2R, 0.6 + 0.8j, 0.3

    def Gt(rr, tt):
        a = steering(cfg2, rr, tt)
        return np.outer(a, a)

    G = Gt(r, th)
    Gd = [(Gt(r + 1e-6, th) - Gt(r - 1e-6, th)) / 2e-6, (Gt(r, th + 1e-7) - Gt(r, th - 1e-7)) / 2e-7]
    c = 2 * 80 / s2b

    def tr(A, B):
        return np.trace(A @ Rx @ B.conj().T)

    J_w = np.zeros((4, 4))
    for i in range(2):
        for j in range(2):
            J_w[i, j] = c * abs(b) ** 2 * np.real(tr(Gd[j], Gd[i]))
        J_w[i, 2] = J_w[2, i] = c * np.real(np.conj(b) * tr(G, Gd[i]))
        J_w[i, 3] = J_w[3, i] = c * np.real(1j * np.conj(b) * tr(G, Gd[i]))
    J_w[2, 2] = J_w[3, 3] = c * np.real(tr(G, G))
    J_lib2 = fim(cfg2, [Target(r, th, b)], Rx, 80, s2b)

    def rel(a, ref):
        return float(np.max(np.abs(a - ref)) / np.max(np.abs(ref)))

    return {"sb": (J_lib.ravel(), J_sb.ravel(), rel(J_lib, J_sb)),
            "wml": (J_lib2.ravel(), J_w.ravel(), rel(J_lib2, J_w))}


def scaling() -> dict:
    Ns = np.array([65, 129, 257, 513])
    su, sw, cw = [], [], []
    for n in Ns:
        c = ArrayCfg(int(n))
        tg = [Target(10.0, np.pi / 2, 1.0)]
        C = crb_uw(crb(c, tg, np.eye(n) / n, T, 1.0), tg)
        su.append(np.sqrt(C[0, 0]))
        sw.append(np.sqrt(C[1, 1]))
        cw.append(cell_w(c))
    out = {"N": Ns.tolist(), "sqrt_crb_u": su, "sqrt_crb_w": sw, "cell_w": cw}
    for k in ("sqrt_crb_u", "sqrt_crb_w", "cell_w"):
        out[f"slope_{k}"] = float(np.polyfit(np.log(Ns[1:]), np.log(out[k][1:]), 1)[0])
    return out


# ------------------------------------------------------------------ USW Monte-Carlo
USW_ALGOS = ("B1-r", "P1", "SBL")
USW_CASES = ((0.5, -10.0), (0.3, 10.0))  # (separation [cells], SNR [dB]) at the F4-60 thresholds of P1


def usw_mc(trials: int, jobs: int) -> list[dict]:
    cw = cell_w(ArrayCfg(N))
    u0 = float(np.cos(60 * D2R))
    rows = []
    for dc, snr in USW_CASES:
        tg = pair_same_angle(10.0, 60.0, dc, cw)
        spec = ("roi", u0, 1 / 10.0, 8, dc / 2 + 3)
        row = {"d_cells": dc, "snr": snr}
        for model, ekw in (("exact", None), ("amp", {"amplitude": True})):
            kw = dict(N=N, T=T, snr_db=snr, targets=tg, algos=USW_ALGOS, grid_spec=spec)
            if ekw:
                kw["echo_kw"] = ekw
            r = run_mc(trial_algos, kw, trials, seed=40, n_jobs=jobs, cache_dir=CACHE, tag="V1_usw")
            for a in USW_ALGOS:
                pr = p_res(r[f"res_{a}"])
                row[f"{a}_{model}"] = {"p": pr.p, "lo": pr.lo, "hi": pr.hi}
        rows.append(row)
        print(f"USW θ=60°, {dc} ô, {snr:+.0f} dB: " + "  ".join(
            f"{a} {row[f'{a}_exact']['p']:.2f}->{row[f'{a}_amp']['p']:.2f}" for a in USW_ALGOS), flush=True)
    return rows


# ------------------------------------------------------------------ figures
def fig_theory(cfg, res: dict, usw: list[dict]) -> None:
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(2, 3, figsize=(16, 9.2))
    D, rr = cfg.D, cfg.rayleigh

    # (a) phase errors
    ax = axs[0, 0]
    rs = np.geomspace(1.0, 2000, 120)
    for th, ls in ((90, "-"), (60, "--")):
        far, fre = phase_errors(cfg, rs, th * D2R)
        ax.plot(rs, far, ls, color=C1, lw=1.8, label=f"sóng phẳng, θ={th}°")
        ax.plot(rs, fre, ls, color=C2, lw=1.8, label=f"Fresnel, θ={th}°")
    ax.axhline(np.pi / 8, color=INK2, lw=1, ls=":")
    ax.text(1.1, np.pi / 8 * 1.25, "π/8", color=INK2, fontsize=9)
    ax.axvspan(3, 60, color="#e4e3df", alpha=0.6, lw=0)
    ax.text(3.3, 30, "vùng khảo sát 3–60 m", fontsize=8, color=INK2)
    for x, lab in ((1.2 * D, "1.2D"), (rr, "2D²/λ")):
        ax.axvline(x, color=INK2, lw=0.8)
        ax.text(x * 1.08, 30 if x > 10 else 4, lab, fontsize=8, color=INK2)
    ax.plot([rr], [res["rayleigh_phase_err"]], "o", color=INK, ms=6)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(1e-5, 300)
    ax.set_xlabel("Khoảng cách r (m)")
    ax.set_ylabel("Sai pha lớn nhất so với mô hình chính xác (rad)")
    ax.set_title("(a) Vùng trường gần: tại 2D²/λ sai pha sóng phẳng = π/8", fontsize=10)
    ax.legend(fontsize=7.5, loc="lower left")

    # (b) USW validity
    ax = axs[0, 1]
    rs = np.linspace(1.5, 60, 300)
    for th, col in ((90, C1), (60, C2), (30, C3)):
        ax.plot(rs, upsilon(cfg, rs, th * D2R), color=col, label=f"θ = {th}°")
    ax.axhline(0.9, color=INK2, lw=1, ls=":")
    ax.text(45, 0.905, "ngưỡng USW 0.9", fontsize=8, color=INK2)
    for (r, th, lab, txy) in ((10, 90, "F4/F5/F6/F8", (14, 1.02)), (10, 60, "F4 θ=60°", (13, 0.70)),
                              (15, 60, "F2", (27, 0.79))):
        v = upsilon(cfg, np.array([r]), th * D2R)[0]
        ax.plot([r], [v], "o", color=INK, ms=6, markeredgecolor=SURFACE)
        ax.annotate(f"{lab}: Υ = {v:.3f}", (r, v), txy, fontsize=8, color=INK,
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.7))
    ax.set_ylim(0.3, 1.07)
    ax.set_xlabel("Khoảng cách r (m)")
    ax.set_ylabel("Υ = công suất nhỏ nhất / lớn nhất trên mảng")
    ax.set_title("(b) Giả thiết biên độ đều (Lu–Zeng): Υ ≥ 0.9", fontsize=10)
    ax.legend(fontsize=8, loc="lower right")

    # (c) coherence and cells
    ax = axs[0, 2]
    cw90 = cell_w(cfg)
    dws = np.linspace(0, 3 * cw90, 160)
    for th, col in ((90, C1), (60, C2)):
        ex, fr = coherence_w(cfg, th * D2R, dws)
        ax.plot(dws / cw90, ex, color=col, label=f"chính xác (thư viện), θ={th}°")
        ax.plot(dws / cw90, fr, ":", color=INK, lw=1.3, label="Fresnel Cui–Dai (Lu (81))" if th == 90 else None)
        c = res["cells"][f"theta{th}"]
        ax.plot([c["exact"] / cw90], [0.5], "o", color=col, ms=7, markeredgecolor=SURFACE)
        ax.annotate(f"ô θ={th}°: lệch {c['rel_pct']:+.2f}%", (c["exact"] / cw90, 0.5),
                    (c["exact"] / cw90 + 0.25, 0.62 if th == 90 else 0.42), fontsize=8,
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.7))
    ax.axhline(0.5, color=INK2, lw=0.8, ls=":")
    ax.set_xlabel("Δw / cell_w(90°)")
    ax.set_ylabel("Độ kết hợp |aᴴa'|/N")
    ax.set_title(f"(c) Ô khoảng cách: cell_w = {cw90:.4f} m⁻¹ (≈ {cw90 * 100:.2f} m tại 10 m)", fontsize=10)
    ax.legend(fontsize=7.5, loc="upper right")

    # (d) FIM
    ax = axs[1, 0]
    fc = res["_fim"]
    for key, col, lab in (("sb", C1, "Slepian–Bangs số, K=2"), ("wml", C2, "Wang–Mu–Liu (26)–(29), K=1")):
        a, b, e = fc[key]
        m = np.abs(b) > 1e-9 * np.abs(b).max()
        ax.loglog(np.abs(b[m]), np.abs(a[m]), ALGO_MARKER["P1"], color=col, ms=6, alpha=0.85,
                  markeredgecolor=SURFACE, label=f"{lab}: sai số tương đối {e:.1e}")
    lims = ax.get_xlim()
    ax.plot(lims, lims, color=INK2, lw=1)
    ax.set_xlabel("|J_ij| tính độc lập theo bài báo")
    ax.set_ylabel("|J_ij| của nfisac.crb.fim")
    ax.set_title("(d) Ma trận Fisher: thư viện = công thức bài báo", fontsize=10)
    ax.legend(fontsize=8, loc="upper left")

    # (e) scaling
    ax = axs[1, 1]
    sc = res["scaling"]
    Ns = np.array(sc["N"], dtype=float)
    for k, col, th, lab in (("sqrt_crb_u", C1, -1.5, "√CRB(u)"), ("sqrt_crb_w", C2, -2.5, "√CRB(w)"),
                            ("cell_w", C3, -2.0, "cell_w")):
        v = np.array(sc[k]) / sc[k][0]
        ax.loglog(Ns, v, "o-", color=col, label=f"{lab}: dốc {sc['slope_' + k]:.2f} (lý thuyết {th})")
        ax.loglog(Ns, (Ns / Ns[0]) ** th, ":", color=INK2, lw=1)
    ax.set_xticks(Ns, [str(int(n)) for n in Ns])
    ax.minorticks_off()
    ax.set_xlabel("Số anten N")
    ax.set_ylabel("Chuẩn hoá theo N = 65")
    ax.set_title("(e) Tỉ lệ theo N (cơ sở của H5: ô khoảng cách ∝ 1/N²)", fontsize=10)
    ax.legend(fontsize=8, loc="lower left")

    # (f) USW Monte-Carlo
    ax = axs[1, 2]
    labels = [f"{r['d_cells']} ô, {r['snr']:+.0f} dB" for r in usw]
    xs = np.arange(len(usw))
    nA = len(USW_ALGOS)
    width = 0.8 / (2 * nA)
    for i, a in enumerate(USW_ALGOS):
        for j, model in enumerate(("exact", "amp")):
            p = np.array([r[f"{a}_{model}"]["p"] for r in usw])
            lo = np.array([r[f"{a}_{model}"]["lo"] for r in usw])
            hi = np.array([r[f"{a}_{model}"]["hi"] for r in usw])
            xp = xs - 0.4 + width * (2 * i + j + 0.5)
            ax.bar(xp, p, width * 0.9, color=ALGO_COLOR[a], alpha=1.0 if j == 0 else 0.45,
                   hatch=None if j == 0 else "///", edgecolor=SURFACE if j == 0 else ALGO_COLOR[a],
                   label=f"{a} — {'dữ liệu USW' if j == 0 else 'dữ liệu biên độ 1/rₙ'}")
            ax.errorbar(xp, p, yerr=[np.clip(p - lo, 0, None), np.clip(hi - p, 0, None)], fmt="none",
                        ecolor=INK2, elinewidth=1, capsize=2)
    ax.set_xticks(xs, labels)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("P_res (Wilson 95%)")
    ax.set_title("(f) θ = 60°, r₀ = 10 m (Υ = 0.87): ước lượng vẫn giả định USW", fontsize=10)
    ax.legend(fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    ax.grid(axis="x", visible=False)

    fig.suptitle(f"V1: kiểm chứng lý thuyết — N = {cfg.N}, 28 GHz, D = {cfg.D:.3f} m, "
                 f"2D²/λ = {cfg.rayleigh:.1f} m", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIGS / "V1_theory.png")
    plt.close(fig)


def _thr(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text())


def fig_scorecard() -> dict:
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(2, 2, figsize=(14, 9.5))
    sc: dict = {}

    # (a) super-resolution thresholds
    ax = axs[0, 0]
    algos = ("B1-r", "B3", "P1", "SOMP", "SBL")
    panels = (("F4_range_th90", "F4 khoảng cách θ=90°"), ("F5_angle_th90", "F5 góc θ=90°"),
              ("F4_range_th60", "F4 khoảng cách θ=60°"))
    groups, xt = [], []
    x = 0
    for name, lab in panels:
        d = _thr(name)
        for snr in d["threshold_cells"]:
            groups.append((x, name, snr, d))
            xt.append(f"{float(snr):+.0f} dB")
            x += 1
        ax.text(x - 2, 5.6, lab, ha="center", fontsize=8.5, color=INK)
        if x < 9:
            ax.axvline(x - 0.5, color=INK2, lw=0.6)
    TOP = 3.0
    off = np.linspace(-0.3, 0.3, len(algos))
    for i, a in enumerate(algos):
        xs, ys, xm = [], [], []
        for (gx, _, snr, d) in groups:
            v = d["threshold_cells"][snr].get(a)
            (xs if v is not None else xm).append(gx + off[i])
            if v is not None:
                ys.append(v)
        ax.plot(xs, ys, ALGO_MARKER[a], color=ALGO_COLOR[a], ms=8, markeredgecolor=SURFACE, label=a, ls="none")
        ax.plot(xm, [TOP] * len(xm), ALGO_MARKER[a], color=ALGO_COLOR[a], ms=8, mfc="none", ls="none")
    ax.plot([], [], "o", color=INK2, mfc="none", ms=8, ls="none", label="rỗng: không đạt 0.9 tới 2 ô")
    for (gx, _, snr, d) in groups:
        ax.plot([gx - 0.38, gx + 0.38], [d["srl_cells"][snr]] * 2, color=INK, lw=2)
    ax.plot([], [], color=INK, lw=2, label="SRL (giới hạn CRB)")
    ax.axhline(1.0, color=INK2, lw=1, ls=":")
    ax.text(len(groups) - 0.5, 1.07, "1 ô (Rayleigh)", ha="right", fontsize=8, color=INK2)
    ax.set_yscale("log")
    ax.set_ylim(0.015, 8.0)
    ax.set_xlim(-0.5, len(groups) - 0.5)
    ax.set_xticks(range(len(groups)), xt, fontsize=8)
    ax.set_ylabel("Độ tách nhỏ nhất có P_res ≥ 0.9 (ô)")
    ax.set_title("(a) Siêu phân giải: P1 tách dưới 1 ô ở mọi SNR, MUSIC/B3 cần 0.5–1.5 ô", fontsize=10)
    ax.legend(fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.08))
    ax.grid(axis="x", visible=False)
    p1 = [d["threshold_cells"][s]["P1"] for (_, _, s, d) in groups]
    b1 = [d["threshold_cells"][s]["B1-r"] for (_, _, s, d) in groups]
    sc["superres"] = {"P1_max_threshold_cells": max(p1),
                      "gain_vs_B1r": [b / p for p, b in zip(p1, b1, strict=True) if b is not None]}

    # (b) efficiency
    ax = axs[0, 1]
    with open(RESULTS / "F2_rmse_snr.csv") as f:
        f2 = list(csv.DictReader(f))
    s2 = np.array([float(r["snr_db"]) for r in f2])
    for a in ("B1-r", "B3", "P1"):
        v = np.array([float(r[f"rmse_r_{a}"]) / float(r["sqrt_crb_r"]) for r in f2])
        algo_line(ax, s2, v, a, ls="-")
    f6 = _thr("F6_rmse_pair")
    s6 = np.array([r["snr"] for r in f6["rows"]])
    for a in ("B1-r", "B3", "P1", "SBL"):
        v = np.array([r[a]["rmse_r"] / r["crb_r"] for r in f6["rows"]])
        ax.plot(s6, v, "--", color=ALGO_COLOR[a], marker=ALGO_MARKER[a], mfc=SURFACE, lw=1.5,
                label="SBL" if a == "SBL" else None)
    ax.plot([], [], "-", color=INK2, label="F2: 1 mục tiêu (liền)")
    ax.plot([], [], "--", color=INK2, label="F6: cặp 0.5 ô (đứt)")
    ax.axhspan(0.8, 1.25, color="#e4e3df", alpha=0.7, lw=0)
    ax.axhline(1.0, color=INK, lw=1)
    ax.set_yscale("log")
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("RMSE(r) / √CRB(r)")
    ax.set_title("(b) Hiệu suất: P1 bám √CRB (dải xám 0.8–1.25) từ −35 dB (F2), −25 dB (F6)", fontsize=10)
    ax.legend(fontsize=8, ncol=2, loc="upper right")
    eff2 = [float(r["rmse_r_P1"]) / float(r["sqrt_crb_r"]) for r in f2 if float(r["snr_db"]) >= -35]
    eff6 = [r["P1"]["rmse_r"] / r["crb_r"] for r in f6["rows"] if r["snr"] >= -25]
    sc["efficiency"] = {"F2_P1_ratio_range_ge_-35dB": [min(eff2), max(eff2)],
                        "F6_P1_ratio_range_ge_-25dB": [min(eff6), max(eff6)]}

    # (c) complexity
    ax = axs[1, 0]
    f7 = _thr("F7_complexity")["rows"]
    Ns = np.array([r["N"] for r in f7])
    for a in ("B1-r", "B3", "P1", "SOMP", "SBL"):
        algo_line(ax, Ns, [r[a]["time_median"] for r in f7], a)
    sp = [r["B1-r"]["time_median"] / r["P1"]["time_median"] for r in f7]
    ax.annotate(f"B1-r / P1 = {sp[-1]:.1f}×", (Ns[-1], f7[-1]["P1"]["time_median"]),
                (Ns[-2] * 1.05, f7[-1]["P1"]["time_median"] * 3), fontsize=8,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.7))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(Ns, [str(n) for n in Ns])
    ax.minorticks_off()
    ax.set_xlabel("Số anten N")
    ax.set_ylabel("Thời gian trung vị (s)")
    ax.set_title("(c) Độ phức tạp (F7): P1 nhanh hơn MUSIC lưới mịn, lợi thế tăng theo N", fontsize=10)
    ax.legend(fontsize=8, ncol=2, loc="upper left")
    sc["complexity"] = {"N": Ns.tolist(), "speedup_P1_vs_B1r": sp}

    # (d) robustness heatmap
    ax = axs[1, 1]
    f8 = _thr("F8_robustness")["panels"]
    cols = ("B1-r", "B3", "P1", "SOMP", "SBL")
    rows_l, M = [], []
    for key, pan in f8.items():
        for r in pan["rows"]:
            rows_l.append(f"({key}) {r['case']}")
            M.append([r[a]["p"] if a in r and r[a]["applicable"] else np.nan for a in cols])
    M = np.array(M)
    ax.imshow(np.ma.masked_invalid(M), cmap=SEQ, vmin=0, vmax=1, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            ax.text(j, i, "–" if np.isnan(v) else f"{v:.2f}", ha="center", va="center", fontsize=7.5,
                    color=INK if (np.isnan(v) or v < 0.6) else SURFACE)
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(rows_l)), rows_l, fontsize=7.5)
    ax.grid(False)
    ax.set_title("(d) Bền vững (F8), P_res; – = không chạy trong panel", fontsize=10)
    sc["robustness_min_P1"] = float(np.nanmin(M[:, cols.index("P1")]))

    fig.suptitle("V2: đối chiếu yêu cầu — số liệu lượt chạy đầy đủ (N = 257, T = 512, 100–200 lần MC)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(FIGS / "V2_scorecard.png")
    plt.close(fig)
    return sc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=100)
    ap.add_argument("--jobs", type=int, default=-1)
    args = ap.parse_args()
    setup()
    FIGS.mkdir(parents=True, exist_ok=True)
    cfg = ArrayCfg(N)

    ae, af = steering(cfg, cfg.rayleigh, np.pi / 2), steering(cfg, cfg.rayleigh, np.pi / 2, mode="far")
    res: dict = {"rayleigh_m": cfg.rayleigh, "rayleigh_phase_err": float(np.max(np.abs(np.angle(ae * af.conj())))),
                 "aperture_m": cfg.D, "1.2D_m": 1.2 * cfg.D, "cell_u": cell_u(cfg), "cells": {}}
    for th in (90, 60):
        e, f = cell_w(cfg, th * D2R), fresnel_cell_w(cfg, th * D2R)
        res["cells"][f"theta{th}"] = {"exact": e, "fresnel": f, "rel_pct": 100 * (e / f - 1)}
    res["upsilon"] = {lab: float(upsilon(cfg, np.array([r]), th * D2R)[0])
                      for lab, r, th in (("10m_90deg", 10, 90), ("10m_60deg", 10, 60), ("15m_60deg", 15, 60),
                                         ("3m_30deg", 3, 30))}
    res["_fim"] = fim_checks()
    res["fim_rel_err"] = {k: v[2] for k, v in res["_fim"].items()}
    res["scaling"] = scaling()
    usw = usw_mc(args.trials, args.jobs)
    fig_theory(cfg, res, usw)
    score = fig_scorecard()

    out = {k: v for k, v in res.items() if not k.startswith("_")}
    out["usw_mc"] = {"trials": args.trials, "rows": usw}
    out["scorecard"] = score
    (RESULTS / "verify_theory.json").write_text(json.dumps(out, indent=1))
    print(f"Rayleigh {cfg.rayleigh:.2f} m, sai pha {res['rayleigh_phase_err']:.5f} (π/8 = {np.pi / 8:.5f})")
    print("cell_w lệch Fresnel Cui–Dai: " + ", ".join(f"{k} {v['rel_pct']:+.2f}%" for k, v in res["cells"].items()))
    print(f"FIM sai số tương đối: {res['fim_rel_err']}")
    s = res["scaling"]
    print(f"dốc theo N: √CRB_u {s['slope_sqrt_crb_u']:.3f}, √CRB_w {s['slope_sqrt_crb_w']:.3f}, "
          f"cell_w {s['slope_cell_w']:.3f}")
    print(f"Υ: {res['upsilon']}")
    print(f"scorecard: {json.dumps(score)}")


if __name__ == "__main__":
    main()
