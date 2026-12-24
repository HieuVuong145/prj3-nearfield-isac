"""X3 / X4 / X5 - extensions of P1 (written after the code freeze, see experiments/ext).

X3 hybrid  : coarse stage B3 U SOMP ("HYB") against P1 (B3 only) and SOMP
             - weak target: |b2|/|b1| in {0, -10, -20, -30} dB, 1 cell, 0 dB   (as F8b)
             - low SNR: -30 dB, 0.5 / 0.7 / 1 cell                             (as F4)
X4 order   : P(K_hat = K), MDL on the eigenvalues of R_y vs BIC on the DML cost
             - K = 0, 1; K = 2 with a pair 0.1 ... 2 cells apart; K = 3 (10, 25, 40 m, as F3)
X5 clutter : 20 static scatterers over the region, SCR = one target / total clutter power;
             pair 0.5 cell, 0 dB.  "+BG" = after subtracting a target-free reference echo
             (noise +3 dB); the clutter amplitudes drift by 10 % between the two recordings.

All: N = 257, T = 512, orthogonal X, theta = 90 deg, r0 = 10 m, random reflection phases.

Run:  python -m experiments.x3_extensions --part hybrid|order|clutter [--trials 100]
Output: results/ext/X3_hybrid.json, X4_order.json, X5_clutter.json (+ png)
"""
from __future__ import annotations

import argparse
import json
from functools import lru_cache

import numpy as np

from experiments.common import (
    CACHE,
    D2R,
    REGION,
    RESULTS,
    build_b3,
    build_p1,
    build_sparse,
    targets_from_spec,
)
from experiments.ext.clutter import draw_clutter, drifted
from experiments.ext.hybrid import make_hybrid
from experiments.ext.kdml import estimate_k_dml
from experiments.gate_baseline import pair_same_angle
from experiments.plotstyle import ALGO_COLOR, ALGO_MARKER, INK2, SURFACE, setup
from nfisac.config import ArrayCfg
from nfisac.estimators.base import sample_covariance
from nfisac.grids import cell_u, cell_w
from nfisac.mc import run_mc
from nfisac.mdl import mdl_estimate_K
from nfisac.metrics import is_resolved, p_res, wilson_ci
from nfisac.signal import make_waveform, noise_var_from_snr, simulate_echo

N, T, R0, TH = 257, 512, 10.0, 90.0
EXT = RESULTS / "ext"
K_MAX = 4
COLOR = {**ALGO_COLOR, "HYB": "#6250d6", "MDL": "#eb6834", "DML-BIC": "#2a78d6"}
MARKER = {**ALGO_MARKER, "HYB": "X", "MDL": "s", "DML-BIC": "o"}


@lru_cache(maxsize=2)
def build_hybrid(n: int):
    r0, r1, t0, t1 = REGION
    return make_hybrid(ArrayCfg(n), r0, r1, t0 * D2R, t1 * D2R)


def _random_phase(rng, targets):
    return targets_from_spec([(t[0], t[1], float(rng.uniform(0, 2 * np.pi)), *t[3:]) for t in targets])


def _run(name: str, Y, K, X):
    if name == "HYB":
        return build_hybrid(N).fit(Y, K, X)
    if name == "P1":
        return build_p1(N).fit(Y, K, X)
    if name == "B3":
        return build_b3(N).fit(Y, K)
    return build_sparse(N, name.lower()).fit(Y, K, X)


def trial_resolve(rng, snr_db: float, targets: list, algos: tuple, scr_db: float | None = None,
                  drift: float = 0.1) -> dict:
    """P_res of several estimators on the same echo, without / with clutter (and background removal)."""
    cfg = ArrayCfg(N)
    tg = _random_phase(rng, targets)
    s2 = noise_var_from_snr(snr_db)
    X = make_waveform(cfg, T, kind="orth", rng=rng)
    clutter = [] if scr_db is None else draw_clutter(rng, scr_db, region=REGION)
    data = {"": simulate_echo(cfg, tg + clutter, X, s2, rng)}
    if clutter:
        data["+BG"] = data[""] - simulate_echo(cfg, drifted(rng, clutter, drift), X, s2, rng)
    out = {}
    for suffix, Y in data.items():
        for a in algos:
            res = _run(a, Y, len(tg), X)
            out[f"res_{a}{suffix}"] = is_resolved(res.targets, tg, cell_u(cfg), cell_w(cfg))
            out[f"time_{a}{suffix}"] = res.runtime_s
    return out


def trial_order(rng, snr_db: float, targets: list) -> dict:
    cfg = ArrayCfg(N)
    tg = _random_phase(rng, targets)
    X = make_waveform(cfg, T, kind="orth", rng=rng)
    Y = simulate_echo(cfg, tg, X, noise_var_from_snr(snr_db), rng)
    k_dml, info = estimate_k_dml(build_hybrid(N), Y, X, K_MAX)
    ok = k_dml == len(tg) and (k_dml == 0 or is_resolved(info["fits"][k_dml].targets, tg, cell_u(cfg), cell_w(cfg)))
    return {"MDL": mdl_estimate_K(np.linalg.eigvalsh(sample_covariance(Y)), T, 10), "DML-BIC": k_dml,
            "joint_ok": ok, "gain": info["gain"]}


def part_hybrid(trials, jobs):
    cw = cell_w(ArrayCfg(N))
    p = pair_same_angle(R0, TH, 1.0, cw)
    algos = ("P1", "SOMP", "HYB")
    panels = {
        "weak": [(f"{db} dB", dict(snr_db=0.0, targets=[(*p[0][:3], 1.0), (*p[1][:3], 10 ** (db / 20))]))
                 for db in (0, -10, -20, -30)],
        "low_snr": [(f"{d:g} ô", dict(snr_db=-30.0, targets=pair_same_angle(R0, TH, d, cw))) for d in (0.5, 0.7, 1.0)],
    }
    out = {}
    for key, cases in panels.items():
        out[key] = []
        for label, kw in cases:
            r = run_mc(trial_resolve, {**kw, "algos": algos}, trials, seed=90, n_jobs=jobs, cache_dir=CACHE, tag="X3")
            row = {"case": label}
            for a in algos:
                pr = p_res(r[f"res_{a}"])
                row[a] = {"p": pr.p, "lo": pr.lo, "hi": pr.hi, "time": float(np.median(r[f"time_{a}"]))}
            out[key].append(row)
            print(f"[{key}] {label:7s} " + "  ".join(f"{a} {row[a]['p']:.2f} ({row[a]['time']:.2f}s)" for a in algos), flush=True)
    return "X3_hybrid", out


def part_order(trials, jobs):
    cw = cell_w(ArrayCfg(N))
    cases = [("K = 0", 0.0, []), ("K = 1", -10.0, [(10.0, TH, 0.0)]), ("K = 1", 10.0, [(10.0, TH, 0.0)]),
             ("K = 3", 0.0, [(10.0, TH, 0.0), (25.0, TH, 0.0), (40.0, TH, 0.0)])]
    cases += [(f"K = 2, {d:g} ô", s, pair_same_angle(R0, TH, d, cw))
              for s in (-10.0, 10.0) for d in (0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 2.0)]
    rows = []
    for label, snr, tg in cases:
        r = run_mc(trial_order, dict(snr_db=snr, targets=tg), trials, seed=91, n_jobs=jobs, cache_dir=CACHE, tag="X4")
        row = {"case": label, "snr": snr, "K": len(tg), "joint_ok": float(np.mean(r["joint_ok"]))}
        for a in ("MDL", "DML-BIC"):
            k = int(np.sum(r[a] == len(tg)))
            lo, hi = wilson_ci(k, trials)
            row[a] = {"p": k / trials, "lo": lo, "hi": hi, "hist": np.bincount(r[a].astype(int), minlength=6).tolist()}
        row["gain_next_max"] = float(np.max(r["gain"][:, len(tg)])) if len(tg) < K_MAX else None
        rows.append(row)
        print(f"{label:14s} SNR {snr:+.0f}  MDL {row['MDL']['p']:.2f} {row['MDL']['hist']}  DML-BIC {row['DML-BIC']['p']:.2f} "
              f"{row['DML-BIC']['hist']}  K+resolved {row['joint_ok']:.2f}  largest spurious gain {row['gain_next_max']:.1f}", flush=True)
    return "X4_order", {"rows": rows}


def part_clutter(trials, jobs):
    tg = pair_same_angle(R0, TH, 0.5, cell_w(ArrayCfg(N)))
    algos = ("B3", "P1", "SOMP", "HYB")
    rows = []
    for scr in (None, 20.0, 10.0, 5.0, 0.0, -10.0):
        r = run_mc(trial_resolve, dict(snr_db=0.0, targets=tg, algos=algos, scr_db=scr), trials, seed=92,
                   n_jobs=jobs, cache_dir=CACHE, tag="X5")
        row = {"scr": scr}
        for k in r:
            if k.startswith("res_"):
                pr = p_res(r[k])
                row[k[4:]] = {"p": pr.p, "lo": pr.lo, "hi": pr.hi}
        rows.append(row)
        print(f"SCR {scr}: " + "  ".join(f"{a} {v['p']:.2f}" for a, v in row.items() if a != "scr"), flush=True)
    return "X5_clutter", {"rows": rows}


def _line(ax, x, rows, name, key=None, **kw):
    v = [r[key or name] for r in rows]
    ax.plot(x, [q["p"] for q in v], color=COLOR[name], marker=MARKER[name], label=name,
            markeredgecolor=SURFACE, markeredgewidth=1.0, **kw)
    ax.fill_between(x, [q["lo"] for q in v], [q["hi"] for q in v], color=COLOR[name], alpha=0.10, lw=0)


def plot(name: str, out: dict) -> None:
    import matplotlib.pyplot as plt

    setup()
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    if name == "X3_hybrid":
        for ax, key, title in ((axs[0], "weak", "Mục tiêu yếu cạnh mục tiêu mạnh (1 ô, 0 dB)"), (axs[1], "low_snr", "SNR −30 dB")):
            for a in ("P1", "SOMP", "HYB"):
                _line(ax, range(len(out[key])), out[key], a)
            ax.set_xticks(range(len(out[key])), [r["case"] for r in out[key]])
            ax.set_title(title, fontsize=10)
            ax.set_xlabel("|β₂|/|β₁|" if key == "weak" else "Độ tách")
        axs[0].set_ylabel("P_res")
    elif name == "X4_order":
        for ax, snr in zip(axs, (-10.0, 10.0), strict=True):
            sub = [r for r in out["rows"] if r["K"] == 2 and r["snr"] == snr]
            x = [float(r["case"].split(",")[1].split()[0]) for r in sub]
            for a in ("MDL", "DML-BIC"):
                _line(ax, x, sub, a)
            ax.set_xscale("log")
            ax.set_xticks(x, [f"{v:g}" for v in x])
            ax.minorticks_off()
            ax.set_title(f"K = 2, SNR {snr:+.0f} dB", fontsize=10)
            ax.set_xlabel("Độ tách (ô khoảng cách)")
        axs[0].set_ylabel("Xác suất đếm đúng K")
    else:
        sub = [r for r in out["rows"] if r["scr"] is not None]
        x = [r["scr"] for r in sub]
        for ax, suf, title in ((axs[0], "", "Không xử lý clutter"), (axs[1], "+BG", "Sau khi trừ nền (clutter trôi 10%)")):
            for a in ("B3", "P1", "SOMP", "HYB"):
                _line(ax, x, sub, a, a + suf)
            ax.set_title(title, fontsize=10)
            ax.set_xlabel("SCR (dB): một mục tiêu / tổng clutter")
        axs[0].invert_xaxis()
        axs[1].invert_xaxis()
        axs[0].set_ylabel("P_res (cặp 0,5 ô, 0 dB)")
    axs[0].set_ylim(-0.03, 1.03)
    axs[0].legend(fontsize=9)
    fig.suptitle(f"{name.replace('_', ' ')}: N = 257, T = 512, {out['trials']} lần MC, dải mờ = Wilson 95%", fontsize=10, color=INK2)
    fig.tight_layout()
    fig.savefig(EXT / f"{name}.png")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("hybrid", "order", "clutter"), required=True)
    ap.add_argument("--trials", type=int, default=100)
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()
    fn = {"hybrid": part_hybrid, "order": part_order, "clutter": part_clutter}[args.part]
    name, out = fn(args.trials, args.jobs)
    out["trials"] = args.trials
    EXT.mkdir(parents=True, exist_ok=True)
    (EXT / f"{name}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    plot(name, out)


if __name__ == "__main__":
    main()
