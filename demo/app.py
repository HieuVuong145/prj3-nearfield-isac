"""Interactive demo for the defence: ``streamlit run demo/app.py``.

Tab 1 shows near-field beam focusing; tab 2 runs one simulated trial of the estimators;
tab 3 replays the Monte-Carlo results in results/; tab 4 re-runs the theory checks.
All numbers come from ``nfisac`` (through ``demo.core``) or from the saved results
(through ``demo.results``); nothing is re-implemented here.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # streamlit puts demo/ on the path, not the repo root
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402
from plotly.subplots import make_subplots  # noqa: E402

from demo import core  # noqa: E402
from demo.tabs_results import tab_results, tab_theory  # noqa: E402
from demo.ui import (  # noqa: E402
    ALGO_COLOR,
    ALGO_LABEL,
    FAR_C,
    INK,
    INK2,
    NEAR_C,
    SEQ_BLUE,
    SEQ_GRAY,
    SYMBOL,
    db,
    scale,
    style,
)


@st.cache_data(max_entries=16, show_spinner=False)
def beam_maps(N: int, r0: float, th0: float, extent: float) -> dict:
    return core.beam_maps(N, r0, th0, extent)


@st.cache_data(max_entries=16, show_spinner=False)
def beam_maps_polar(N: int, r0: float, th0: float, r_max: float) -> dict:
    return core.beam_maps_polar(N, r0, th0, r_max)


@st.cache_data(max_entries=16, show_spinner=False)
def range_cut(N: int, r0: float, th0: float) -> dict:
    return core.range_cut(N, r0, th0, np.geomspace(1.0, 2000.0, 4000))


@st.cache_data(max_entries=32, show_spinner=False)
def run_trial(N: int, T: int, snr: float, spec: tuple, algos: tuple, seed: int) -> core.Trial:
    return core.run_trial(N, T, snr, [tuple(t) for t in spec], algos, seed)


@st.cache_data(max_entries=32, show_spinner=False)
def cost_map(N: int, T: int, snr: float, spec: tuple, algos: tuple, seed: int, kind: str) -> dict:
    return core.cost_map(run_trial(N, T, snr, spec, algos, seed), kind)


def fmt_m(x: float) -> str:
    return "∞" if not np.isfinite(x) else f"{x:.2f} m"


def beam_figure(N: int, r0: float, th0: float, extent: float, view: str, facts: dict) -> go.Figure:
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.04,
                        subplot_titles=("Chùm hội tụ trường gần  w = a(r₀, θ₀)",
                                        "Chùm lái trường xa  w = a_far(θ₀)"))
    if view == "polar":
        m = beam_maps_polar(N, r0, th0, extent)
        xs, ys, fx, fy = m["theta"], m["r"], th0, r0
        hov = "θ = %{x:.2f}°<br>r = %{y:.2f} m<br>%{z:.1f} dB<extra></extra>"
    else:
        m = beam_maps(N, r0, th0, extent)
        xs, ys = m["x"], m["y"]
        fx, fy = r0 * np.cos(np.deg2rad(th0)), r0 * np.sin(np.deg2rad(th0))
        hov = "x = %{x:.2f} m<br>y = %{y:.2f} m<br>%{z:.1f} dB<extra></extra>"
    for col, key in ((1, "near"), (2, "far")):
        fig.add_trace(go.Heatmap(x=xs, y=ys, z=db(m[key]), zmin=-30, zmax=0,
                                 colorscale=scale(SEQ_BLUE), showscale=(col == 2),
                                 colorbar=dict(title="dB", len=0.9), hovertemplate=hov),
                      row=1, col=col)
        if view == "xy":
            fig.add_trace(go.Scatter(
                x=[-facts["D"] / 2, facts["D"] / 2], y=[0, 0], mode="lines",
                line=dict(color=INK, width=6), name="Mảng anten", showlegend=(col == 1),
                hoverinfo="name"), row=1, col=col)
        fig.add_trace(go.Scatter(
            x=[fx], y=[fy], mode="markers", name="Tiêu điểm (r₀, θ₀)", showlegend=(col == 1),
            marker=dict(symbol="x-thin", size=14, line=dict(color="#ffffff", width=3)),
            hovertemplate=f"r₀ = {r0:.1f} m, θ₀ = {th0:.0f}°<extra></extra>"), row=1, col=col)
    if view == "polar":
        fig.update_xaxes(title_text="θ (°), ±6 ô góc quanh θ₀", autorange="reversed")
        fig.update_yaxes(title_text="r (m)", range=[1, extent], row=1, col=1)
    else:
        fig.update_xaxes(title_text="x (m), dọc theo mảng", range=[-extent, extent])
        fig.update_yaxes(title_text="y (m), hướng ra xa mảng", range=[0, extent], row=1, col=1)
    fig.update_layout(legend=dict(orientation="h", y=-0.18, x=0))
    return fig


# =========================================================================== tab 1
def tab_focus() -> None:
    st.markdown(
        "Mảng ULA N phần tử, d = λ/2, f = 28 GHz. Chùm **trường gần** dùng vector lái cầu "
        "a(r₀, θ₀) nên hội tụ vào một *điểm*; chùm **trường xa** chỉ lái theo góc θ₀ nên trải dài "
        "theo cả tia. Màu là độ lợi chuẩn hoá |a(p)ᴴ w|² / N² (dB).")
    c1, c2, c3, c4, c5 = st.columns([1, 1, 1, 1, 1.1])
    N = c1.select_slider("Số phần tử N", options=[65, 129, 257, 513], value=257, key="f_N")
    r0 = c2.slider("Khoảng cách tiêu điểm r₀ (m)", 2.0, 60.0, 8.0, 0.5, key="f_r0")
    th0 = c3.slider("Góc tiêu điểm θ₀ (°)", 30.0, 150.0, 90.0, 1.0, key="f_th")
    extent = c4.slider("Phạm vi hiển thị (m)", 5.0, 80.0, 20.0, 1.0, key="f_ext")
    view = c5.radio("Toạ độ", ("polar", "xy"), horizontal=True, key="f_view", format_func=lambda k: {
        "polar": "(θ, r) phóng quanh θ₀", "xy": "(x, y) toàn cảnh"}[k])

    facts = core.array_facts(N, r0, th0)
    cut = range_cut(N, r0, th0)
    meas = core.focus_interval(cut["r"], cut["near"], r0)
    pred = core.predicted_focus(N, r0, th0)

    m = st.columns(5)
    m[0].metric("Khẩu độ D", f"{facts['D']:.2f} m")
    m[1].metric("Khoảng cách Rayleigh 2D²/λ", f"{facts['rayleigh']:.0f} m")
    m[2].metric("Vùng hội tụ đo được (−6 dB)", f"{fmt_m(meas[0])} – {fmt_m(meas[1])}")
    m[3].metric("Dự đoán từ ô cell_w(θ₀)", f"{fmt_m(pred[0])} – {fmt_m(pred[1])}")
    m[4].metric("Hội tụ được tới r ≈ 1/cell_w", f"{facts['r_focus_max']:.1f} m")
    far_at = 20 * np.log10(cut["far"][np.argmin(np.abs(cut["r"] - r0))])
    ups = facts["upsilon"]
    note = "đạt" if ups >= 0.9 else "**dưới ngưỡng 0.9**, biên độ không còn đều"
    st.caption(f"Tại tiêu điểm, chùm trường xa chỉ đạt **{far_at:.1f} dB** so với chùm hội tụ. "
               f"Υ = {ups:.3f} ({note}, Lu–Zeng). Vùng Fresnel bắt đầu từ "
               f"1.2·D = {facts['fresnel_min']:.2f} m. Mức −6 dB ứng với độ kết hợp 0.5, đúng "
               "định nghĩa ô cell_w nên hai cột giữa phải gần bằng nhau.")

    with st.spinner("Đang tính bản đồ chùm…"):
        st.plotly_chart(style(beam_figure(N, r0, th0, extent, view, facts), 520), width="stretch")

    fig2 = go.Figure()
    lg = np.log10   # shapes and annotations on a log axis take log10 coordinates
    if np.isfinite(pred[1]):
        fig2.add_vrect(x0=pred[0], x1=pred[1], fillcolor=NEAR_C, opacity=0.12, line_width=0)
        fig2.add_annotation(x=lg(pred[1]), y=1.5, text="vùng dự đoán từ cell_w", showarrow=False,
                            xanchor="left", font=dict(color=INK2, size=12))
    fig2.add_trace(go.Scatter(x=cut["r"], y=db(cut["near"], -40), name="Chùm trường gần",
                              line=dict(color=NEAR_C, width=2),
                              hovertemplate="r = %{x:.2f} m<br>%{y:.1f} dB<extra>gần</extra>"))
    fig2.add_trace(go.Scatter(x=cut["r"], y=db(cut["far"], -40), name="Chùm trường xa",
                              line=dict(color=FAR_C, width=2),
                              hovertemplate="r = %{x:.2f} m<br>%{y:.1f} dB<extra>xa</extra>"))
    fig2.add_hline(y=-6.02, line=dict(color=INK2, dash="dot", width=1))
    fig2.add_annotation(x=lg(2000), y=-6.02, text="−6 dB (độ kết hợp 0.5)", showarrow=False,
                        xanchor="right", yanchor="top", font=dict(color=INK2, size=12))
    for x, label in ((r0, "r₀"), (facts["rayleigh"], "2D²/λ")):
        fig2.add_vline(x=x, line=dict(color=INK2, dash="dash", width=1))
        fig2.add_annotation(x=lg(x), y=-38, text=label, showarrow=False, xanchor="left",
                            xshift=4, font=dict(color=INK2, size=12))
    fig2.update_layout(title=f"Độ lợi dọc theo tia θ₀ = {th0:.0f}° theo khoảng cách",
                       legend=dict(orientation="h", y=-0.25, x=0),
                       xaxis=dict(type="log", title="r (m), thang log", range=[0, lg(2000)]),
                       yaxis=dict(title="dB", range=[-40, 2]), hovermode="x unified")
    st.plotly_chart(style(fig2, 380), width="stretch")

    with st.expander("Giải thích và công thức"):
        st.markdown(
            "- Vector lái chính xác (Wang–Mu–Liu, (4)): phần tử n ở x = nd, "
            "rₙ = √(r² + n²d² − 2rnd·cosθ), [a]ₙ = exp(−j2π(rₙ − r)/λ).\n"
            "- Trường xa: [a_far]ₙ = exp(+j2π·nd·cosθ/λ), không phụ thuộc r.\n"
            "- Theo w = 1/r, ô khoảng cách cell_w gần như không đổi theo r₀, nên vùng hội tụ "
            "là [1/(w₀ + cell_w), 1/(w₀ − cell_w)] và độ sâu Δr ∝ r₀². Khi w₀ < cell_w "
            "(r₀ > 1/cell_w) vùng hội tụ kéo dài tới vô cùng: chùm không còn phân giải khoảng "
            "cách, dù r₀ vẫn nhỏ hơn nhiều so với 2D²/λ.\n"
            "- cell_w ∝ N⁻² và tỉ lệ với 1/sin²θ: mảng lớn hơn hoặc mục tiêu gần trục chính "
            "thì phân giải khoảng cách tốt hơn (V1(e) và test_theory.py).")


# =========================================================================== tab 2
def tab_estimate() -> None:
    st.markdown(
        "Mô phỏng **một lần thử**: Y = Σ βₖ aₖ aₖᵀ X + Z với dạng sóng trực giao (X Xᴴ / T = I/N), "
        "|βₖ| = 1, pha ngẫu nhiên, SNR theo từng anten. Đây là một mẫu ngẫu nhiên, không phải "
        "kết quả Monte-Carlo trong báo cáo (F4–F6).")
    with st.form("trial"):
        a, b, c = st.columns([1, 1, 1.3])
        N = a.radio("Số phần tử N", (129, 257), index=1, horizontal=True)
        t_mul = a.radio("Số mẫu T", (1, 2, 4), index=1, horizontal=True,
                        format_func=lambda k: f"{k}·N")
        snr = a.slider("SNR mỗi anten (dB)", -40.0, 20.0, -10.0, 1.0)
        seed = a.number_input("Seed (đổi để có lần thử khác)", 0, 10_000, 1, 1)
        layout = b.radio("Bố trí mục tiêu", ("range", "angle", "custom"), format_func=lambda k: {
            "range": "Cặp cùng góc, cách nhau theo khoảng cách (F4)",
            "angle": "Cặp cùng khoảng cách, cách nhau theo góc (F5)",
            "custom": "Tuỳ chỉnh (1–4 mục tiêu)"}[k])
        r0 = b.slider("r₀ (m)", 5.0, 30.0, 10.0, 0.5)
        th0 = b.slider("θ₀ (°)", 40.0, 140.0, 90.0, 1.0)
        d_cells = b.slider("Độ tách Δ (số ô)", 0.1, 3.0, 0.5, 0.05)
        custom = c.data_editor(
            pd.DataFrame({"r (m)": [8.0, 12.0, 10.0], "θ (°)": [80.0, 85.0, 100.0]}),
            num_rows="dynamic", key="custom", width="stretch",
            column_config={"r (m)": st.column_config.NumberColumn(min_value=3.0, max_value=60.0),
                           "θ (°)": st.column_config.NumberColumn(min_value=30.0, max_value=150.0)})
        c.caption("Bảng chỉ dùng khi chọn *Tuỳ chỉnh*. Vùng tìm kiếm: r ∈ [3, 60] m, θ ∈ [30°, 150°].")
        algos = c.multiselect("Thuật toán", core.ALGOS, default=["B1-r", "B3", "P1", "SBL"],
                              format_func=lambda k: ALGO_LABEL[k])
        bg = c.radio("Nền bản đồ", ("dml", "music"), horizontal=True, format_func=lambda k: {
            "dml": "Hàm chi phí known-X (1 mục tiêu)", "music": "Phổ MUSIC 2D"}[k])
        go_run = st.form_submit_button("Chạy một lần thử", type="primary")

    if go_run:
        rows = custom.dropna().values.tolist()[:4]
        if layout == "custom" and not rows:
            st.error("Bảng tuỳ chỉnh đang trống.")
            return
        spec = core.scene(layout, r0, th0, d_cells, N, rows)
        st.session_state["trial_args"] = (N, int(t_mul * N), float(snr),
                                          tuple(tuple(t) for t in spec), tuple(algos), int(seed))
        st.session_state["trial_bg"] = bg
    if "trial_args" not in st.session_state:
        st.info("Chọn tham số rồi bấm **Chạy một lần thử**. Lần chạy đầu mất vài giây để dựng "
                "lưới và từ điển; các lần sau nhanh hơn.")
        return

    args = st.session_state["trial_args"]
    with st.spinner("Đang mô phỏng và ước lượng…"):
        trial = run_trial(*args)
        cmap = cost_map(*args, st.session_state["trial_bg"])
    left, right = st.columns([1.35, 1])
    with left:
        st.plotly_chart(style(estimate_figure(trial, cmap, st.session_state["trial_bg"]), 600),
                        width="stretch")
    with right:
        results_tables(trial)


def estimate_figure(trial: core.Trial, m: dict, bg: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Heatmap(
        x=m["du"], y=m["dw"], z=m["db"], zmin=-30, zmax=0, colorscale=scale(SEQ_GRAY),
        customdata=np.dstack([m["r"], m["theta"]]),
        colorbar=dict(title="dB", len=0.8),
        hovertemplate="Δu = %{x:.2f} ô, Δw = %{y:.2f} ô<br>r = %{customdata[0]:.2f} m, "
                      "θ = %{customdata[1]:.2f}°<br>%{z:.1f} dB<extra></extra>"))
    truth = core.to_cells(trial.truth, m)
    for k, (x, y) in enumerate(truth):     # resolution test region of each true target
        tu, tw = trial.thr_cells[k]
        fig.add_shape(type="rect", x0=x - tu, x1=x + tu, y0=y - tw, y1=y + tw,
                      line=dict(color=INK, width=1, dash="dot"))
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name="Vùng chấp nhận (ngưỡng tách)",
                             line=dict(color=INK, width=1, dash="dot")))
    fig.add_trace(go.Scatter(x=truth[:, 0], y=truth[:, 1], mode="markers", showlegend=False,
                             hoverinfo="skip",
                             marker=dict(symbol="circle-open", size=24, color="#ffffff", line=dict(width=5))))
    fig.add_trace(go.Scatter(
        x=truth[:, 0], y=truth[:, 1], mode="markers", name="Mục tiêu thật",
        marker=dict(symbol="circle-open", size=24, color=INK, line=dict(width=2)),
        customdata=[[t.r, np.rad2deg(t.theta)] for t in trial.truth],
        hovertemplate="Thật: r = %{customdata[0]:.3f} m, θ = %{customdata[1]:.3f}°<extra></extra>"))
    for name, o in trial.algos.items():
        if not o.targets:
            continue
        p = core.to_cells(o.targets, m)
        fig.add_trace(go.Scatter(
            x=p[:, 0], y=p[:, 1], mode="markers", name=name,
            marker=dict(symbol=SYMBOL[name], size=12, color=ALGO_COLOR[name],
                        line=dict(color="#ffffff", width=2)),
            customdata=[[t.r, np.rad2deg(t.theta)] for t in o.targets],
            hovertemplate=f"{name}: " + "r = %{customdata[0]:.3f} m, θ = %{customdata[1]:.3f}°"
                          "<extra></extra>"))
    title = {"dml": "Nền: hàm chi phí known-X cho 1 mục tiêu (P1 khởi đầu từ đây)",
             "music": "Nền: phổ MUSIC 2D từ hiệp phương sai mẫu"}[bg]
    fig.update_layout(
        title=dict(text=title, font=dict(size=14)),
        xaxis=dict(title="Δu = Δcos θ (ô góc, 1 ô = 2/N)", dtick=1, range=[m["du"][0], m["du"][-1]]),
        yaxis=dict(title="Δw = Δ(1/r) (ô khoảng cách); lên trên là gần mảng hơn", dtick=1,
                   range=[m["dw"][0], m["dw"][-1]]),
        legend=dict(orientation="h", y=-0.16, x=0))
    return fig


def results_tables(trial: core.Trial) -> None:
    gain = 10 * np.log10(trial.N * trial.T)
    st.markdown(f"**Kết quả**: N = {trial.N}, T = {trial.T}, SNR = {trial.snr_db:+.0f} dB/anten "
                f"(≈ {trial.snr_db + gain:+.0f} dB sau độ lợi xử lý 10·log₁₀(N·T) = {gain:.0f} dB)")
    rows = []
    for name, o in trial.algos.items():
        if o.error:
            rows.append({"Thuật toán": name, "Dùng X": "có" if name in core.KNOWN_X else "không",
                         "Tách đúng": "lỗi", "max |Δu| (ô)": None, "max |Δw| (ô)": None,
                         "Thời gian (ms)": None})
            continue
        e = o.err_cells
        rows.append({
            "Thuật toán": name, "Dùng X": "có" if name in core.KNOWN_X else "không",
            "Tách đúng": "✓ có" if o.resolved else "✗ không",
            "max |Δu| (ô)": float(np.nanmax(e[:, 0])) if np.isfinite(e).any() else None,
            "max |Δw| (ô)": float(np.nanmax(e[:, 1])) if np.isfinite(e).any() else None,
            "Thời gian (ms)": 1e3 * o.runtime_s})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%.3f")
                                for c in ("max |Δu| (ô)", "max |Δw| (ô)")}
                 | {"Thời gian (ms)": st.column_config.NumberColumn(format="%.0f")})
    for name, o in trial.algos.items():
        if o.error:
            st.warning(f"{name}: {o.error}")
    st.caption("*Tách đúng*: đủ K ước lượng và mỗi mục tiêu thật có một ước lượng nằm trong vùng "
               "chấp nhận (nửa khoảng cách tới mục tiêu gần nhất theo từng trục, hoặc 0.5 ô nếu "
               "trùng trục), như metrics.is_resolved dùng cho F4/F5.")
    st.markdown("**Mục tiêu thật và giới hạn Cramér–Rao**")
    st.dataframe(pd.DataFrame([{
        "#": k + 1, "r (m)": t.r, "θ (°)": np.rad2deg(t.theta),
        "ngưỡng u (ô)": trial.thr_cells[k, 0], "ngưỡng w (ô)": trial.thr_cells[k, 1],
        "√CRB u (ô)": trial.crb_cells[k, 0], "√CRB w (ô)": trial.crb_cells[k, 1]}
        for k, t in enumerate(trial.truth)]), hide_index=True, width="stretch",
        column_config={c: st.column_config.NumberColumn(format="%.3f")
                       for c in ("r (m)", "θ (°)", "ngưỡng u (ô)", "ngưỡng w (ô)")}
        | {c: st.column_config.NumberColumn(format="%.4f") for c in ("√CRB u (ô)", "√CRB w (ô)")})
    st.caption("B1-r tìm trên lưới cục bộ quanh mục tiêu (như F4/F5); B3, P1, SOMP, SBL tìm trên "
               "toàn vùng. Thời gian là của bước ước lượng, không gồm dựng lưới/từ điển (như F7).")


def main() -> None:
    st.set_page_config(page_title="Near-field ISAC: siêu phân giải góc–khoảng cách", layout="wide")
    st.title("Siêu phân giải góc–khoảng cách, ISAC trường gần XL-MIMO")
    t1, t2, t3, t4 = st.tabs(["1 · Hội tụ chùm trường gần", "2 · Ước lượng trực tiếp",
                              "3 · Kết quả Monte-Carlo", "4 · Kiểm chứng lý thuyết"])
    with t1:
        tab_focus()
    with t2:
        tab_estimate()
    with t3:
        tab_results()
    with t4:
        tab_theory()


main()
