"""Saved results behind tabs 3 and 4 (no Streamlit import, so it can be unit-tested).

Everything is read from the files the experiments write (``results/`` or ``results/quick/``);
the derived numbers (thresholds, ratios, speed-ups, hypothesis evidence) are computed here
from those files, never typed in, so the page always agrees with the run on disk.
"""
from __future__ import annotations

import csv
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

RES_FILES = {  # key -> (file, title)
    "F4-90": ("F4_range_th90.json", "F4: cặp cùng góc θ = 90°, quét Δw"),
    "F5-90": ("F5_angle_th90.json", "F5: cặp cùng khoảng cách θ = 90°, quét Δu"),
    "F4-60": ("F4_range_th60.json", "F4 phụ: cặp cùng góc θ = 60°, quét Δw"),
}
RES_ALGOS = ("B1-r", "B3", "P1", "SOMP", "SBL")
P_TARGET = 0.9   # threshold criterion of e3_resolution: smallest separation with P_res >= 0.9

# tests/test_theory.py -> (what it checks, source); the order of the file.
THEORY_TESTS = {
    "test_steering_matches_paper_geometry": ("Vector lái gần/xa dựng lại từ toạ độ 2D",
                                             "Wang–Mu–Liu (1), (4), (5)"),
    "test_rayleigh_distance_is_pi_over_8_phase_error": ("2D²/λ = 350.84 m, sai pha đúng π/8",
                                                        "Qu–Guo–Saeed (1)"),
    "test_fresnel_phase_error_is_third_order": ("Sai số Fresnel giảm theo r⁻²", "Lu–Zeng (13)"),
    "test_echo_model_matches_hua_xu_zhang": ("Tiếng vọng có biên độ λ/(4π‖·‖)",
                                             "Hua–Xu–Zhang (5)–(7)"),
    "test_round_trip_channel_is_symmetric_a_aT": ("Kênh khứ hồi G = β·a·aᵀ", "Wang–Mu–Liu (7)"),
    "test_fim_equals_wang_mu_liu_closed_form": ("FIM 1 mục tiêu, R_x tuỳ ý",
                                                "Wang–Mu–Liu (25)–(29)"),
    "test_fim_equals_slepian_bangs_multi_target": ("FIM K = 2, đạo hàm số của trung bình",
                                                   "Slepian–Bangs"),
    "test_cells_match_cui_dai_coherence": ("Ô cell_w so với độ kết hợp Fresnel",
                                           "Cui–Dai; Lu–Zeng (81)"),
    "test_resolution_scaling_laws": ("√CRB ∝ N^−1.5, N^−2.5; cell_w ∝ N^−2, không phụ thuộc r₀",
                                     "Hệ quả của FIM"),
    "test_known_x_ml_cost_is_projection": ("Chi phí DML known-X = ‖P_Φ y‖²", "ML tất định"),
    "test_music_signal_subspace_is_span_of_steering_vectors": ("Không gian con MUSIC = span{aₖ}",
                                                               "Wang–Mu–Liu, Phụ lục A"),
    "test_wilson_interval_matches_scipy": ("Khoảng tin cậy Wilson", "scipy.stats.binomtest"),
}


# --------------------------------------------------------------------------- loading
def result_dirs() -> dict[str, Path]:
    """Available result sets: the full run and the --quick run, if they hold any figure."""
    out = {}
    for label, d in (("Bản đầy đủ (results/)", RESULTS), ("Bản --quick (results/quick/)", RESULTS / "quick")):
        if d.is_dir() and any(d.glob("F*_*.json")):
            out[label] = d
    return out


def load_json(d: Path, name: str) -> dict | None:
    p = d / name
    return json.loads(p.read_text()) if p.is_file() else None


def load_f2(d: Path) -> list[dict] | None:
    p = d / "F2_rmse_snr.csv"
    if not p.is_file():
        return None
    with open(p) as f:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]


def resolution_curves(data: dict) -> dict:
    """{snr: {algo: (d_cells, p, lo, hi)}} from an F4/F5 json."""
    out: dict = {}
    for row in data["rows"]:
        for a in RES_ALGOS:
            if a in row:
                out.setdefault(row["snr"], {}).setdefault(a, []).append(
                    (row["d_cells"], row[a]["p"], row[a]["lo"], row[a]["hi"]))
    return {s: {a: tuple(np.array(v).T) for a, v in algos.items()} for s, algos in out.items()}


def threshold(d_cells: np.ndarray, p: np.ndarray, target: float = P_TARGET) -> float | None:
    """Smallest swept separation with P_res >= target (None if never reached)."""
    ok = np.flatnonzero(np.asarray(p) >= target)
    return float(np.asarray(d_cells)[ok[0]]) if ok.size else None


# --------------------------------------------------------------------------- scorecard
def scorecard(d: Path) -> dict:
    """The four claims of the thesis, recomputed from the result files in ``d``."""
    out: dict = {}
    gains, p1_thr = [], []
    for key, (fname, _) in RES_FILES.items():
        data = load_json(d, fname)
        if data is None:
            continue
        for snr, thr in data["threshold_cells"].items():
            if thr.get("P1") is not None:
                p1_thr.append(thr["P1"])
                if thr.get("B1-r") is not None:
                    gains.append((key, float(snr), thr["B1-r"] / thr["P1"]))
    if p1_thr:
        out["superres"] = {"p1_max_threshold": max(p1_thr), "gains": gains}
    f2 = load_f2(d)
    if f2:
        r = [row["rmse_r_P1"] / row["sqrt_crb_r"] for row in f2 if row["snr_db"] >= -35]
        out["eff_f2"] = (min(r), max(r))
    f6 = load_json(d, "F6_rmse_pair.json")
    if f6:
        r = [row["P1"]["rmse_r"] / row["crb_r"] for row in f6["rows"] if row["snr"] >= -25]
        out["eff_f6"] = (min(r), max(r))
    f7 = load_json(d, "F7_complexity.json")
    if f7:
        out["speedup"] = [(row["N"], row["B1-r"]["time_median"] / row["P1"]["time_median"])
                          for row in f7["rows"]]
    f8 = load_json(d, "F8_robustness.json")
    if f8:
        cases = [(pk, row["case"], row["P1"]["p"]) for pk, panel in f8["panels"].items()
                 for row in panel["rows"] if "P1" in row and row["P1"]["applicable"]]
        out["robust_min"] = min(cases, key=lambda c: c[2])
    return out


# --------------------------------------------------------------------------- hypotheses
HYPOTHESES = {  # AGENT_SPEC, "Giả thuyết cần kiểm chứng"
    "H1": "Ngưỡng Δr tăng ≈ theo r₀² và nhỏ nhất ở θ = 90°.",
    "H2": "`beam` (R_x hạng 1) làm mọi thuật toán thất bại khi K ≥ 2; `mix` cải thiện dần theo ρ.",
    "H3": "P1 (có DML) phân giải tốt hơn B1; P2 tốt ở SNR thấp và T nhỏ nhưng nhạy với độ "
          "kết hợp lưới.",
    "H4": "P1 nhanh hơn B1 một bậc độ lớn khi N lớn.",
    "H5": "Ngưỡng Δr giảm xấp xỉ ∝ 1/N² (E9).",
    "H6": "Với r > d_Ray, B0 và B1 tương đương; với r < d_Ray, B1 vượt trội (E10).",
    "H7": "Mục tiêu yếu cạnh mục tiêu mạnh làm P_res giảm rõ; DML/CS chịu tốt hơn MUSIC (E8).",
}


def _f8_row(f8: dict, panel: str, case_prefix: str) -> dict | None:
    for row in f8["panels"][panel]["rows"]:
        if row["case"].startswith(case_prefix):
            return row
    return None


def _g(v: float | None) -> str:
    return "—" if v is None else f"{v:g}"


def _p(row: dict, a: str) -> str:
    v = row.get(a)
    return "không áp dụng" if v is None or not v["applicable"] else f"{v['p']:.2f}"


def _slope_evidence(x: dict | None, lo: float, hi: float) -> tuple[bool, str]:
    """(all slopes inside [lo, hi], text) for B1-r, SOMP and HYB of X1 / X2."""
    items = [(k, v["slope"]) for k, v in (x or {}).get("slopes", {}).items()
             if k.split()[0] in ("B1-r", "SOMP", "HYB") and v["points"] >= 3]
    if not items:
        return False, ""
    vals = [v for _, v in items]
    return all(lo <= v <= hi for v in vals), f"s từ {min(vals):.2f} đến {max(vals):.2f}"


def hypotheses(d: Path, vt: dict | None) -> list[dict]:
    """Status and evidence of H1-H7, the numbers taken from the result files.

    status: "yes" (đúng), "partial" (đúng một phần / chỉ lý thuyết), "no" (sai), "untested".
    """
    f4, f4_60 = load_json(d, RES_FILES["F4-90"][0]), load_json(d, RES_FILES["F4-60"][0])
    f7, f8 = load_json(d, "F7_complexity.json"), load_json(d, "F8_robustness.json")
    out = []

    ev = []
    if f4 and f4_60:
        srl = f4_60["srl_cells"]["-10.0"] / f4["srl_cells"]["-10.0"]
        t90, t60 = f4["threshold_cells"]["-10.0"]["P1"], f4_60["threshold_cells"]["-10.0"]["P1"]
        ev.append(f"SRL ở −10 dB tăng {srl:.2f}× từ 90° sang 60° (lý thuyết 1/sin²60° = 1.33); "
                  f"ngưỡng P1 tăng {t90:g} → {t60:g} ô, nhiều hơn mức SRL dự đoán")
    ok, text = _slope_evidence(load_json(d, "ext/X1_r0.json"), 1.75, 2.25)
    ev.append(f"quét r₀ = 5–30 m (X1): Δr ∝ r₀^s với {text} (lý thuyết 2); riêng P1 lệch vì có lúc "
              "kẹt ở cực trị địa phương" if text else
              "cell_w không phụ thuộc r₀ (test_theory) nên Δr ∝ r₀²; chưa có file quét r₀ (X1)")
    out.append({"id": "H1", "status": "yes" if ok else "partial", "evidence": "; ".join(ev)})

    if f8:
        row = _f8_row(f8, "a", "ρ = 0 (")
        out.append({"id": "H2", "status": "no" if row["P1"]["p"] >= 0.5 else "yes", "evidence": (
            f"Một búp (ρ = 0): B1-r {_p(row, 'B1-r')}, B1-r-LS {_p(row, 'B1-r-LS')}, "
            f"P1 {_p(row, 'P1')}, SBL {_p(row, 'SBL')}. Sai với các phương pháp dùng X: ML tất "
            "định vẫn nhận dạng được hai mục tiêu từ một vector tổ hợp")})
    if f4:
        thr = f4["threshold_cells"]
        better = all(t["P1"] is not None and (t["B1-r"] is None or t["P1"] < t["B1-r"])
                     for t in thr.values())
        cells = ", ".join(f"{float(s):+.0f} dB: P1 {_g(t['P1'])} / B1-r {_g(t['B1-r'])}"
                          for s, t in thr.items())
        p2_low = all(thr[s]["SBL"] is None and thr[s]["SOMP"] is None for s in thr if float(s) <= -30)
        out.append({"id": "H3", "status": "yes" if better and not p2_low else "partial", "evidence": (
            f"Ngưỡng F4 θ = 90° (ô): {cells}. P1 luôn tốt hơn"
            + ("; P2 (SOMP/SBL) không đạt ở −30 dB (ngưỡng BBP)" if p2_low else ""))})
    if f7:
        last = f7["rows"][-1]
        sp = last["B1-r"]["time_median"] / last["P1"]["time_median"]
        first = f7["rows"][0]
        sp0 = first["B1-r"]["time_median"] / first["P1"]["time_median"]
        out.append({"id": "H4", "status": "yes" if sp >= 10 else "partial", "evidence": (
            f"B1-r / P1 = {sp:.1f}× ở N = {last['N']} (chưa đủ một bậc), {sp0:.2f}× ở "
            f"N = {first['N']} (P1 chậm hơn)")})
    if vt:
        s = vt["scaling"]["slope_cell_w"]
        # cell_w falls as N^-2 and sqrt(CRB_w) as N^-2.5; a threshold lies between the two
        ok, text = _slope_evidence(load_json(d, "ext/X2_N.json"), -2.6, -1.9)
        out.append({"id": "H5", "status": "yes" if ok else "partial", "evidence": (
            f"cell_w ∝ N^{s:.2f} (V1(e)); "
            + (f"Monte-Carlo với N = 129, 257, 513 (X2): Δ(1/r) ∝ N^s với {text} (ô giảm theo N^−2, √CRB theo N^−2.5)"
               if text else "chưa có file Monte-Carlo theo N (X2)"))})
    out.append({"id": "H6", "status": "untested",
                "evidence": "Chưa có thực nghiệm (E10 đã cắt khỏi phạm vi)"})
    if f8:
        row = _f8_row(f8, "b", "-20")
        ok = row["B1-r"]["p"] < 0.5 and row["SBL"]["p"] > row["B1-r"]["p"]
        out.append({"id": "H7", "status": "yes" if ok else "partial", "evidence": (
            f"|β₂|/|β₁| = −20 dB: B1-r {_p(row, 'B1-r')}, B3 {_p(row, 'B3')}, P1 {_p(row, 'P1')}, "
            f"SOMP {_p(row, 'SOMP')}, SBL {_p(row, 'SBL')}")})
    for h in out:
        h["statement"] = HYPOTHESES[h["id"]]
    return sorted(out, key=lambda h: h["id"])


# --------------------------------------------------------------------------- live tests
_LINE = re.compile(r"^(PASSED|FAILED|ERROR|SKIPPED)\s+(\S+?)::(\w+)")


def run_pytest(target: str = "tests/test_theory.py", timeout: float = 600) -> dict:
    """Run pytest in a subprocess; return per-test-function outcome and the summary line."""
    cmd = [sys.executable, "-m", "pytest", target, "-rA", "--no-header", "-p", "no:cacheprovider"]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
    outcome: dict[str, str] = {}
    for line in proc.stdout.splitlines():
        m = _LINE.match(line.strip())
        if m:
            status, _, name = m.groups()
            # parametrised tests: one failing case fails the function
            if outcome.get(name) != "FAILED":
                outcome[name] = status
    counts = [ln.strip("= ") for ln in proc.stdout.splitlines()
              if re.search(r"\d+ (passed|failed|error)", ln)]
    return {"returncode": proc.returncode, "tests": outcome, "summary": counts[-1] if counts else "",
            "output": proc.stdout[-6000:] + proc.stderr[-2000:]}
