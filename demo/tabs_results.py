"""Tabs 3 (Monte-Carlo results) and 4 (theory checks) of the demo.

Numbers come from the files in results/ through ``demo.results``; the theory tests are
re-run live with pytest.  Nothing here recomputes an experiment.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from demo import core
from demo import results as res
from demo.ui import ALGO_COLOR, INK, INK2, NA_FILL, SEQ_BLUE, SYMBOL, scale, style
from experiments.e1_rmse_snr import R0 as E1_R0
from experiments.e1_rmse_snr import TH0 as E1_TH0
from experiments.e2_three_targets import SPEC as F3_SPEC

CAT3 = ("#2a78d6", "#eb6834", "#1baf7a")   # first three categorical slots, fixed order
STATUS = {"yes": "✅ Đúng", "partial": "🟡 Đúng một phần", "no": "❌ Sai",
          "untested": "⚪ Chưa kiểm"}


def _algo_trace(x, y, name: str, show: bool, err=None, **kw) -> go.Scatter:
    return go.Scatter(
        x=x, y=y, name=name, legendgroup=name, showlegend=show, mode="lines+markers",
        line=dict(color=ALGO_COLOR[name], width=2),
        marker=dict(symbol=SYMBOL.get(name, "circle"), size=8, color=ALGO_COLOR[name],
                    line=dict(color="#ffffff", width=1)),
        error_y=err, **kw)


def _ref_trace(x, y, name: str, show: bool, dash: str = "dash", color: str = INK) -> go.Scatter:
    return go.Scatter(x=x, y=y, name=name, legendgroup=name, showlegend=show, mode="lines",
                      line=dict(color=color, width=1.5, dash=dash))


def _legend_below(fig: go.Figure, y: float = -0.22) -> None:
    fig.update_layout(legend=dict(orientation="h", y=y, x=0))


# =========================================================================== tab 3
def tab_results() -> None:
    dirs = res.result_dirs()
    if not dirs:
        st.info("Chưa có kết quả. Chạy `python -m experiments.run_all --quick` (khoảng 28 phút) "
                "hoặc `python -m experiments.run_all` rồi tải lại trang.")
        return
    st.markdown("Đọc lại kết quả Monte-Carlo đã lưu trong `results/`. Trang này không chạy lại "
                "thí nghiệm. Khoảng tin cậy là Wilson 95%. Rê chuột lên đường để xem số, bấm vào "
                "chú giải để ẩn hoặc hiện một thuật toán.")
    label = st.radio("Bộ kết quả", list(dirs), horizontal=True, key="r_src")
    d = dirs[label]
    scorecard_row(res.scorecard(d))
    st.divider()
    figs = {"F4/F5 · Ngưỡng phân giải": fig_resolution, "F2 · RMSE một mục tiêu": fig_f2,
            "F6 · RMSE cặp gần": fig_f6, "F3 · Ba mục tiêu": fig_f3,
            "F7 · Độ phức tạp": fig_f7, "F8 · Độ bền vững": fig_f8}
    pick = st.radio("Hình", list(figs), horizontal=True, key="r_fig")
    figs[pick](d)


def scorecard_row(sc: dict) -> None:
    st.markdown("**Bốn luận điểm, tính lại từ file kết quả**")
    c = st.columns(4)
    if "superres" in sc:
        g = [x[2] for x in sc["superres"]["gains"]]
        c[0].metric("Siêu phân giải: ngưỡng lớn nhất của P1", f"≤ {sc['superres']['p1_max_threshold']:g} ô")
        c[0].caption(f"Trên mọi SNR của F4/F5; nhỏ hơn ngưỡng của B1-r {min(g):.1f}–{max(g):.1f} lần "
                     "ở các SNR mà B1-r đạt được.")
    if "eff_f2" in sc:
        lo, hi = sc["eff_f2"]
        c[1].metric("Hiệu suất: RMSE/√CRB của P1", f"{lo:.2f}–{hi:.2f}")
        extra = ""
        if "eff_f6" in sc:
            extra = f" Cặp cách 0.5 ô (F6, từ −25 dB): {sc['eff_f6'][0]:.2f}–{sc['eff_f6'][1]:.2f}."
        c[1].caption(f"Một mục tiêu (F2, từ −35 dB), theo khoảng cách.{extra}")
    if "speedup" in sc:
        N, sp = sc["speedup"][-1]
        c[2].metric(f"Độ phức tạp: P1 nhanh hơn B1-r ở N = {N}", f"{sp:.1f}×")
        c[2].caption("Theo N: " + ", ".join(f"N = {n}: {s:.2f}×" for n, s in sc["speedup"]) + ".")
    if "robust_min" in sc:
        panel, case, p = sc["robust_min"]
        c[3].metric("Bền vững: P_res thấp nhất của P1", f"{p:.2f}")
        c[3].caption(f"Trong mọi ca của F8; thấp nhất ở F8({panel}) “{case}”.")


def fig_resolution(d) -> None:
    key = st.radio("Thí nghiệm", list(res.RES_FILES), horizontal=True, key="r_res",
                   format_func=lambda k: res.RES_FILES[k][1])
    data = res.load_json(d, res.RES_FILES[key][0])
    if data is None:
        st.info(f"Chưa có `{res.RES_FILES[key][0]}` trong bộ kết quả này.")
        return
    curves = res.resolution_curves(data)
    snrs = sorted(curves)
    fig = make_subplots(rows=1, cols=len(snrs), shared_yaxes=True, horizontal_spacing=0.03,
                        subplot_titles=[f"SNR {s:+.0f} dB" for s in snrs])
    for i, s in enumerate(snrs, start=1):
        for a, (x, p, lo, hi) in curves[s].items():
            fig.add_trace(_algo_trace(x, p, a, i == 1, err=dict(type="data", array=hi - p,
                                      arrayminus=p - lo, thickness=1, width=3, color=ALGO_COLOR[a]),
                          hovertemplate=f"{a}: " + "Δ = %{x} ô<br>P_res = %{y:.3f}<extra></extra>"),
                          row=1, col=i)
        srl = data["srl_cells"].get(f"{s:.1f}")
        if srl:
            fig.add_vline(x=srl, line=dict(color=INK, dash="dash", width=1), row=1, col=i)
            fig.add_annotation(x=np.log10(srl), y=0.04, text=f"SRL {srl:.2f}", showarrow=False,
                               xanchor="left", xshift=3, font=dict(color=INK2, size=11),
                               row=1, col=i)
        fig.add_hline(y=res.P_TARGET, line=dict(color=INK2, dash="dot", width=1), row=1, col=i)
    fig.update_xaxes(type="log", title_text="Độ tách Δ (ô)", tickvals=[0.05, 0.1, 0.2, 0.5, 1, 2])
    fig.update_yaxes(title_text="P_res", range=[-0.03, 1.05], row=1, col=1)
    _legend_below(fig)
    st.plotly_chart(style(fig, 430), width="stretch")
    st.caption(f"N = {data['N']}, T = {data['T']}, r₀ = {data['r0']} m, θ = {data['theta']:g}°, "
               f"{data['trials']} lần thử mỗi điểm. Đường chấm: P_res = {res.P_TARGET}; đường gạch: "
               "SRL từ CRB (giới hạn thống kê, không thuật toán nào vượt được về nguyên tắc).")
    thr = pd.DataFrame({f"{float(s):+.0f} dB": {a: ("—" if v is None else f"{v:g}") for a, v in t.items()}
                        for s, t in data["threshold_cells"].items()})
    thr.loc["SRL (CRB)"] = [f"{data['srl_cells'][s]:.3f}" for s in data["threshold_cells"]]
    st.markdown(f"**Ngưỡng tách (Δ nhỏ nhất có P_res ≥ {res.P_TARGET}, đơn vị ô)**, “—” là không đạt "
                "trong dải quét")
    st.dataframe(thr, width="stretch")
    with st.expander("Bảng số liệu đầy đủ"):
        rows = [{"SNR (dB)": r["snr"], "Δ (ô)": r["d_cells"],
                 **{a: f"{r[a]['p']:.3f} [{r[a]['lo']:.2f}, {r[a]['hi']:.2f}]" for a in res.RES_ALGOS if a in r}}
                for r in data["rows"]]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def fig_f2(d) -> None:
    rows = res.load_f2(d)
    if rows is None:
        st.info("Chưa có `F2_rmse_snr.csv` trong bộ kết quả này.")
        return
    df = pd.DataFrame(rows)
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.08,
                        subplot_titles=("RMSE khoảng cách r (m)", "RMSE góc θ (°)"))
    for col, (q, crb) in enumerate((("rmse_r_{}", "sqrt_crb_r"), ("rmse_th_{}_deg", "sqrt_crb_th_deg")), 1):
        for a in ("B1", "B1-r", "B3", "P1"):
            fig.add_trace(_algo_trace(df["snr_db"], df[q.format(a)], a, col == 1,
                                      hovertemplate=f"{a}: " + "%{x:+.0f} dB → %{y:.4g}<extra></extra>"),
                          row=1, col=col)
        fig.add_trace(_ref_trace(df["snr_db"], df[crb], "√CRB", col == 1), row=1, col=col)
    fig.update_yaxes(type="log", exponentformat="power")
    fig.update_xaxes(title_text="SNR mỗi anten (dB)")
    _legend_below(fig)
    st.plotly_chart(style(fig, 430), width="stretch")
    top = df.iloc[-1]
    ratio = {a: top[f"rmse_r_{a}"] / top["sqrt_crb_r"] for a in ("B1", "B1-r", "B3", "P1")}
    p1_ok = df[(df["rmse_r_P1"] / df["sqrt_crb_r"]).between(0.9, 1.1)]["snr_db"]
    st.caption(f"Một mục tiêu ở r = {E1_R0:g} m, θ = {E1_TH0:g}°, N = 257. RMSE r / √CRB ở "
               f"{top['snr_db']:+.0f} dB: " + ", ".join(f"{a} {v:.2f}" for a, v in ratio.items())
               + ". B1 và B3 dừng ở sàn lưới hoặc sàn của bước thô nên tỉ số tăng theo SNR; B1-r "
               "tiệm cận một hằng số trên √CRB"
               + (f"; P1 nằm trong ±10% của √CRB từ {p1_ok.min():+.0f} dB." if len(p1_ok) else "."))
    with st.expander("Bảng số liệu"):
        st.dataframe(df, hide_index=True, width="stretch")


def fig_f6(d) -> None:
    data = res.load_json(d, "F6_rmse_pair.json")
    if data is None:
        st.info("Chưa có `F6_rmse_pair.json` trong bộ kết quả này.")
        return
    snr = [r["snr"] for r in data["rows"]]
    algos = [a for a in res.RES_ALGOS if a in data["rows"][0]]
    fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.07,
                        subplot_titles=("RMSE r (m)", "RMSE θ (°)", "P_res"))
    for col, (q, crb, bd) in enumerate((("rmse_r", "crb_r", "bd_r"),
                                        ("rmse_th_deg", "crb_th_deg", "bd_th_deg")), 1):
        for a in algos:
            fig.add_trace(_algo_trace(snr, [r[a][q] for r in data["rows"]], a, col == 1,
                                      hovertemplate=f"{a}: " + "%{x:+.0f} dB → %{y:.4g}<extra></extra>"),
                          row=1, col=col)
        fig.add_trace(_ref_trace(snr, [r[crb] for r in data["rows"]], "√CRB đầy đủ", col == 1),
                      row=1, col=col)
        fig.add_trace(_ref_trace(snr, [r[bd] for r in data["rows"]], "√CRB chéo khối", col == 1,
                                 dash="dot", color=INK2), row=1, col=col)
    for a in algos:
        fig.add_trace(_algo_trace(snr, [r[a]["p_res"] for r in data["rows"]], a, False,
                                  hovertemplate=f"{a}: " + "%{x:+.0f} dB → P_res %{y:.3f}<extra></extra>"),
                      row=1, col=3)
    fig.update_yaxes(type="log", exponentformat="power", row=1, col=1)
    fig.update_yaxes(type="log", exponentformat="power", row=1, col=2)
    fig.update_yaxes(range=[-0.03, 1.05], row=1, col=3)
    fig.update_xaxes(title_text="SNR mỗi anten (dB)")
    _legend_below(fig)
    st.plotly_chart(style(fig, 430), width="stretch")
    st.caption(f"Cặp cùng góc cách {data['d_cells']} ô, r₀ = {data['r0']} m, θ = {data['theta']:g}°, "
               f"N = {data['N']}, {data['trials']} lần thử. √CRB chéo khối bỏ qua tương quan giữa hai "
               "mục tiêu; khoảng cách giữa hai đường √CRB là cái giá của việc hai mục tiêu ở gần nhau.")
    with st.expander("Bảng số liệu"):
        st.dataframe(pd.DataFrame([{"SNR": r["snr"], "√CRB r": r["crb_r"],
                                    **{f"RMSE r {a}": r[a]["rmse_r"] for a in algos},
                                    **{f"P_res {a}": r[a]["p_res"] for a in algos}}
                                   for r in data["rows"]]), hide_index=True, width="stretch")


def fig_f3(d) -> None:
    data = res.load_json(d, "F3_three_targets.json")
    if data is None:
        st.info("Chưa có `F3_three_targets.json` trong bộ kết quả này.")
        return
    left, right = st.columns([1, 1])
    algos = list(data["p_res"])
    pr = data["p_res"]
    fig = go.Figure(go.Bar(
        x=[f"{a}<br><b>{pr[a]['p']:.2f}</b>" for a in algos], y=[pr[a]["p"] for a in algos], marker=dict(color=[ALGO_COLOR[a] for a in algos],
                                                           cornerradius=4),
        error_y=dict(type="data", array=[pr[a]["hi"] - pr[a]["p"] for a in algos],
                     arrayminus=[pr[a]["p"] - pr[a]["lo"] for a in algos], color=INK2),
        customdata=algos, hovertemplate="%{customdata}: P_res = %{y:.2f}<extra></extra>"))
    fig.update_layout(title=f"P_res, 3 mục tiêu cùng góc, SNR {data['snr']:+.0f} dB, {data['trials']} lần thử",
                      yaxis=dict(range=[0, 1.08], title="P_res"), showlegend=False, bargap=0.45)
    left.plotly_chart(style(fig, 400), width="stretch")
    left.caption("B0 (MUSIC trường xa) chỉ ước lượng được góc, nên không thể tách ba mục tiêu "
                 "cùng góc.")
    truth = [(t[0], t[1]) for t in F3_SPEC]
    rows = [{"Mục tiêu": f"#{k + 1}", "Thật": f"{r:.1f} m, {th:.1f}°"} for k, (r, th) in enumerate(truth)]
    for a, est in data.get("example", {}).items():
        for k, (r, th) in enumerate(sorted(est)):
            if k < len(rows):
                rows[k][a] = f"{r:.2f} m, {th:.2f}°"
    right.markdown("**Ví dụ một lần thử** (ước lượng sắp theo r)")
    right.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    right.caption("Ba mục tiêu ở w = 0.1, 0.04, 0.025 1/m, nên hai mục tiêu xa cách nhau chỉ 0.55 ô "
                  "khoảng cách. Xem cột B1-r để thấy thuật toán đặt ước lượng ở đâu khi không tách được.")


def fig_f7(d) -> None:
    data = res.load_json(d, "F7_complexity.json")
    if data is None:
        st.info("Chưa có `F7_complexity.json` trong bộ kết quả này.")
        return
    rows = data["rows"]
    Ns = [r["N"] for r in rows]
    algos = [a for a in res.RES_ALGOS if a in rows[0]]
    fig = go.Figure()
    for a in algos:
        fig.add_trace(_algo_trace(Ns, [r[a]["time_median"] for r in rows], a, True,
                                  hovertemplate=f"{a}: " + "N = %{x} → %{y:.3f} s<extra></extra>"))
    sp = rows[-1]["B1-r"]["time_median"] / rows[-1]["P1"]["time_median"]
    fig.add_annotation(x=np.log10(Ns[-1]), y=np.log10(rows[-1]["P1"]["time_median"]),
                       text=f"B1-r / P1 = {sp:.1f}×", showarrow=True, arrowcolor=INK2, ax=-70, ay=-45,
                       font=dict(color=INK, size=12))
    fig.update_layout(xaxis=dict(type="log", title="Số phần tử N", tickvals=Ns),
                      yaxis=dict(type="log", title="Thời gian trung vị mỗi lần ước lượng (s)",
                                 exponentformat="power"),
                      title=f"Thời gian theo N, chạy tuần tự, trung vị {data['trials']} lần")
    _legend_below(fig, -0.25)
    st.plotly_chart(style(fig, 450), width="stretch")
    st.dataframe(pd.DataFrame([{
        "N": r["N"], "Điểm lưới B1": r["grid_points_B1"], "Nguyên tử từ điển P2": r["dict_atoms"],
        "Dựng từ điển (s)": round(r["t_dict_build"], 2), "Bộ nhớ từ điển (MB)": round(r["dict_mem_MB"], 1),
        **{f"{a} (s)": round(r[a]["time_median"], 3) for a in algos}} for r in rows]),
        hide_index=True, width="stretch")
    st.caption("Thời gian phụ thuộc máy (README: Apple M1 Pro). Lưới của B1 tăng ∝ N³ (ô góc ∝ 1/N, "
               "ô khoảng cách ∝ 1/N²), nên B1-r chậm đi nhanh nhất khi N tăng.")


def fig_f8(d) -> None:
    data = res.load_json(d, "F8_robustness.json")
    if data is None:
        st.info("Chưa có `F8_robustness.json` trong bộ kết quả này.")
        return
    panels = data["panels"]
    keys = list(panels)
    fig = make_subplots(rows=2, cols=2, vertical_spacing=0.17, horizontal_spacing=0.12,
                        subplot_titles=[panels[k]["title"] for k in keys])
    for i, k in enumerate(keys):
        p = panels[k]
        cases = [r["case"] for r in p["rows"]]
        z, txt = [], []
        for r in p["rows"]:
            z.append([r[a]["p"] if r[a]["applicable"] else None for a in p["algos"]])
            txt.append([f"{r[a]['p']:.2f}" if r[a]["applicable"] else "—" for a in p["algos"]])
        fig.add_trace(go.Heatmap(
            x=p["algos"], y=cases, z=z, text=txt, texttemplate="%{text}", zmin=0, zmax=1,
            colorscale=scale(SEQ_BLUE), showscale=(i == 0), colorbar=dict(title="P_res", len=0.8),
            xgap=2, ygap=2, customdata=[[f"[{r[a]['lo']:.2f}, {r[a]['hi']:.2f}]" if r[a]["applicable"]
                                         else "không áp dụng" for a in p["algos"]] for r in p["rows"]],
            hovertemplate="%{y} · %{x}<br>P_res = %{text} %{customdata}<extra></extra>"),
            row=i // 2 + 1, col=i % 2 + 1)
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(plot_bgcolor=NA_FILL)
    st.plotly_chart(style(fig, 640).update_layout(plot_bgcolor=NA_FILL), width="stretch")
    st.caption(f"N = {data['N']}, SNR {data['snr']:+.0f} dB (trừ khi tiêu đề ghi khác), "
               f"{data['trials']} lần thử mỗi ô. Ô xám “—”: không áp dụng (B1-r-LS cần X Xᴴ khả "
               "nghịch, một búp thì không có).")


# =========================================================================== tab 4
def tab_theory() -> None:
    st.markdown("Đối chiếu thư viện với công thức trong các bài báo tham khảo. Phần 1 chạy lại "
                "test ngay trên máy này. Phần 2 đọc `results/verify_theory.json` (tạo bằng "
                "`python -m experiments.verify_theory`).")
    theory_tests()
    st.divider()
    vt = res.load_json(res.RESULTS, "verify_theory.json")
    if vt is None:
        st.info("Chưa có `results/verify_theory.json`. Chạy `python -m experiments.verify_theory` "
                "(khoảng 3 phút) rồi tải lại trang.")
    else:
        theory_numbers(vt)
        st.divider()
    hypotheses_table(res.hypotheses(res.RESULTS, vt))
    st.divider()
    caveats(vt)
    figs = [p for p in (res.RESULTS / "figs" / "V1_theory.png", res.RESULTS / "figs" / "V2_scorecard.png")
            if p.is_file()]
    if figs:
        with st.expander("Hình tĩnh V1, V2 (bản dùng cho báo cáo)"):
            for p in figs:
                st.image(str(p), caption=p.name)


def theory_tests() -> None:
    st.subheader("1 · Kiểm thử lý thuyết")
    c1, c2, _ = st.columns([1, 1, 2])
    if c1.button("Chạy 12 test lý thuyết (~1 s)", type="primary"):
        with st.spinner("Đang chạy pytest tests/test_theory.py…"):
            st.session_state["theory_run"] = res.run_pytest("tests/test_theory.py")
    if c2.button("Chạy toàn bộ test (~30 s)"):
        with st.spinner("Đang chạy toàn bộ pytest…"):
            st.session_state["all_run"] = res.run_pytest("tests")
    run = st.session_state.get("theory_run")
    status = {"PASSED": "✅ qua", "FAILED": "❌ lỗi", "ERROR": "❌ lỗi", "SKIPPED": "⚪ bỏ qua"}
    st.dataframe(pd.DataFrame([{
        "Kiểm tra": what, "Nguồn": src, "Test": name,
        "Kết quả": status.get(run["tests"].get(name), "❔ không thấy") if run else "chưa chạy"}
        for name, (what, src) in res.THEORY_TESTS.items()]), hide_index=True, width="stretch",
        height=35 * (len(res.THEORY_TESTS) + 1) + 3)
    for key, label in (("theory_run", "Test lý thuyết"), ("all_run", "Toàn bộ test")):
        r = st.session_state.get(key)
        if r:
            (st.success if r["returncode"] == 0 else st.error)(f"{label}: {r['summary']}")
            if r["returncode"] != 0:
                with st.expander("Đầu ra pytest"):
                    st.code(r["output"])


def theory_numbers(vt: dict) -> None:
    st.subheader("2 · Số đối chiếu")
    m = st.columns(4)
    m[0].metric("Khoảng cách Rayleigh 2D²/λ", f"{vt['rayleigh_m']:.2f} m")
    m[0].caption(f"Sai pha của mô hình phẳng tại đó: {vt['rayleigh_phase_err']:.4f} rad = π/8.")
    m[1].metric("FIM so với Wang–Mu–Liu", f"{vt['fim_rel_err']['wml']:.1e}")
    m[1].caption(f"Sai số tương đối; so với Slepian–Bangs (K = 2): {vt['fim_rel_err']['sb']:.1e}.")
    c90, c60 = vt["cells"]["theta90"], vt["cells"]["theta60"]
    m[2].metric("cell_w so với Cui–Dai (θ = 90°)", f"{c90['rel_pct']:.2f}%")
    m[2].caption(f"θ = 60°: {c60['rel_pct']:.2f}%. Đo bằng vector lái chính xác so với công thức Fresnel.")
    s = vt["scaling"]
    m[3].metric("Độ dốc cell_w theo N", f"{s['slope_cell_w']:.2f}")
    m[3].caption(f"Lý thuyết −2. √CRB(u): {s['slope_sqrt_crb_u']:.2f} (−1.5), "
                 f"√CRB(w): {s['slope_sqrt_crb_w']:.2f} (−2.5).")

    left, right = st.columns(2)
    N = np.array(s["N"], dtype=float)
    fig = go.Figure()
    for (key, slope, name), c in zip((("sqrt_crb_u", "slope_sqrt_crb_u", "√CRB(u)"),
                                      ("sqrt_crb_w", "slope_sqrt_crb_w", "√CRB(w)"),
                                      ("cell_w", "slope_cell_w", "cell_w")), CAT3, strict=True):
        v = np.array(s[key])
        fig.add_trace(go.Scatter(x=N, y=v / v[0], name=f"{name} ∝ N^{s[slope]:.2f}", mode="lines+markers",
                                 line=dict(color=c, width=2), marker=dict(size=8, color=c),
                                 hovertemplate=f"{name}: " + "N = %{x} → %{y:.3g} × giá trị ở N = 65"
                                               "<extra></extra>"))
    fig.update_layout(title="Tỉ lệ theo N (chuẩn hoá về N = 65)",
                      xaxis=dict(type="log", tickvals=s["N"], title="N"),
                      yaxis=dict(type="log", title="so với N = 65", exponentformat="power"))
    _legend_below(fig, -0.3)
    left.plotly_chart(style(fig, 420), width="stretch")

    r = np.geomspace(1.6, 60, 200)
    fig = go.Figure()
    for th, c in zip((90, 60, 30), CAT3, strict=True):
        fig.add_trace(go.Scatter(x=r, y=[core.upsilon(257, x, th) for x in r], name=f"θ = {th}°",
                                 line=dict(color=c, width=2),
                                 hovertemplate=f"θ = {th}°: " + "r = %{x:.1f} m → Υ = %{y:.3f}<extra></extra>"))
    pts = {"10m_90deg": (10, "F4/F5"), "10m_60deg": (10, "F4 θ=60°"), "15m_60deg": (15, "F2"),
           "3m_30deg": (3, "góc vùng khảo sát")}
    for k, (x, lab) in pts.items():
        y = vt["upsilon"][k]
        fig.add_trace(go.Scatter(x=[x], y=[y], mode="markers+text", text=[f"{lab}: {y:.2f}"],
                                 textposition="middle right", showlegend=False,
                                 marker=dict(color=INK, size=9, line=dict(color="#ffffff", width=2)),
                                 textfont=dict(color=INK, size=11), hoverinfo="skip"))
    fig.add_hline(y=0.9, line=dict(color=INK2, dash="dot", width=1))
    fig.add_annotation(x=np.log10(60), y=0.9, text="ngưỡng 0.9 (Lu–Zeng)", showarrow=False,
                       xanchor="right", yanchor="bottom", font=dict(color=INK2, size=11))
    fig.update_layout(title="Υ: phạm vi đúng của giả thiết biên độ đều, N = 257",
                      xaxis=dict(type="log", title="r (m)"), yaxis=dict(title="Υ", range=[0.3, 1.02]))
    _legend_below(fig, -0.3)
    right.plotly_chart(style(fig, 420), width="stretch")

    usw = vt.get("usw_mc")
    if usw:
        st.markdown(f"**Thử lệch mô hình biên độ ở θ = 60°** ({usw['trials']} lần thử): P_res với "
                    "dữ liệu sinh bằng vector lái chuẩn so với dữ liệu có biên độ 1/rₙ.")
        rows = []
        for row in usw["rows"]:
            for a in ("B1-r", "P1", "SBL"):
                rows.append({"Ca": f"Δ = {row['d_cells']} ô, SNR {row['snr']:+.0f} dB", "Thuật toán": a,
                             "Chuẩn": row[f"{a}_exact"]["p"], "Biên độ 1/rₙ": row[f"{a}_amp"]["p"]})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                     column_config={c: st.column_config.ProgressColumn(c, min_value=0, max_value=1,
                                                                       format="%.2f")
                                    for c in ("Chuẩn", "Biên độ 1/rₙ")})
        st.caption("Không thuật toán nào kém đi khi dữ liệu có biên độ 1/rₙ. P_res tăng nhẹ vì các lần "
                   "thất bại ở dữ liệu chuẩn chỉ trượt sát ngưỡng; đây không phải là “biên độ giúp ích”.")


def hypotheses_table(hs: list[dict]) -> None:
    st.subheader("3 · Giả thuyết H1–H7 của đặc tả")
    table = pd.DataFrame([{"Phát biểu": h["statement"].replace("`", ""), "Kết luận": STATUS[h["status"]],
                           "Bằng chứng (từ file kết quả)": h["evidence"]} for h in hs],
                         index=[h["id"] for h in hs])
    st.table(table)
    st.caption("Kết luận ghi nhận cả khi giả thuyết sai, đúng yêu cầu của đặc tả.")


def caveats(vt: dict | None) -> None:
    st.subheader("4 · Lưu ý khi đọc kết quả")
    ups = vt["upsilon"] if vt else {}
    gain = 10 * np.log10(257 * 512)
    items = [
        ("Biên độ đều ở θ = 60°",
         f"Tại kịch bản F4 θ = 60°, Υ = {ups.get('10m_60deg', float('nan')):.2f} < 0.9. Đã thử lại với "
         "dữ liệu biên độ 1/rₙ (bảng ở mục 2): không làm P1, SBL kém đi."),
        ("Góc vùng khảo sát",
         f"Ở (3 m, 30°), Υ = {ups.get('3m_30deg', float('nan')):.2f}: mô hình biên độ đều không còn đúng. "
         "Không thí nghiệm nào đặt mục tiêu ở đó; đây là giới hạn phạm vi."),
        ("Quy ước SNR",
         f"SNR tính trên mỗi anten, trước độ lợi mảng. Với N = 257, T = 512, độ lợi xử lý "
         f"10·log₁₀(N·T) = {gain:.0f} dB, nên −35 dB tương đương khoảng {gain - 35:+.0f} dB sau xử lý."),
        ("Ô góc 2/N", "Chỉ đúng khi d = λ/2; dạng tổng quát là λ/(N·d). Mọi thí nghiệm dùng λ/2."),
        ("Phạm vi giả thuyết", "H6 chưa có thực nghiệm (E10 đã cắt). F4–F8 đo ở r₀ = 10 m; H1 và H5 kiểm thêm ở X1, X2 "
         "(`experiments.x1_sweep`), theo góc mới có 90° và 60°."),
    ]
    for title, text in items:
        st.markdown(f"- **{title}.** {text}")
