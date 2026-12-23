/* Overview, estimation, Monte-Carlo results and theory sections, drawn from window.NF_DATA
 * (written by web/export_data.py from the same files and code as the report).
 */
(function () {
  "use strict";
  const D = window.NF_DATA || {};
  const R = D.results || {};
  const COLOR = { P1: "#2a78d6", "B1-r": "#eb6834", B1: "#1baf7a", B3: "#eda100", SBL: "#e87ba4", SOMP: "#008300", B0: "#6250d6", "B1-r-LS": "#e34948" };
  const MARK = { P1: "circle", "B1-r": "square", B1: "triangle-up", B3: "diamond", SBL: "triangle-down", SOMP: "cross", B0: "x", "B1-r-LS": "star" };
  const LABEL = { "B1-r": "B1-r (MUSIC 2D)", B3: "B3 (FFT-MUSIC)", P1: "P1 (đề xuất)", SOMP: "SOMP", SBL: "M-SBL", B1: "B1 (MUSIC lưới)", B0: "B0 (MUSIC trường xa)", "B1-r-LS": "B1-r-LS" };
  const GRAY = ["#f4f4f2", "#dcdbd7", "#bdbcb7", "#9a9994", "#73726d", "#4b4a46", "#262523"];
  const f = Charts.fmtNum;
  const dbs = (v) => (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(0) + " dB";

  const ICON = {
    good: '<svg viewBox="0 0 16 16"><circle cx="8" cy="8" r="7" fill="currentColor"/><path d="M4.5 8.2l2.3 2.3 4.7-4.9" stroke="#fff" stroke-width="1.8" fill="none"/></svg>',
    warn: '<svg viewBox="0 0 16 16"><path d="M8 1.5l7 13H1z" fill="currentColor"/><path d="M8 6v4M8 11.6v.6" stroke="#fff" stroke-width="1.6"/></svg>',
    bad: '<svg viewBox="0 0 16 16"><circle cx="8" cy="8" r="7" fill="currentColor"/><path d="M5.2 5.2l5.6 5.6M10.8 5.2l-5.6 5.6" stroke="#fff" stroke-width="1.8"/></svg>',
    none: '<svg viewBox="0 0 16 16"><circle cx="8" cy="8" r="6.2" fill="none" stroke="currentColor" stroke-width="1.6" stroke-dasharray="2.4 2"/></svg>',
  };
  const status = (kind, text) => `<span class="status ${kind}">${ICON[kind]}${text}</span>`;

  function segBind(id, onChange) {
    const box = document.getElementById(id);
    box.addEventListener("click", (e) => {
      const b = e.target.closest("button"); if (!b) return;
      box.querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
      onChange(b.dataset.v);
    });
    const on = box.querySelector("button.on") || box.querySelector("button");
    return on ? on.dataset.v : null;
  }
  const tile = (k, v, s) => `<div class="tile"><div class="k">${k}</div><div class="v">${v}</div><div class="s">${s}</div></div>`;

  /* ================================================================== overview */
  function scoreTiles() {
    const sc = D.scorecard || {};
    const out = [];
    const t4 = R.F4_90 && R.F4_90.threshold_cells;
    if (t4) {
      const s = Object.keys(t4).map(Number).sort((a, b) => b - a);
      const g = sc.superres ? sc.superres.gains.reduce((a, x) => Math.max(a, x[2]), 0) : null;
      out.push(tile("Ngưỡng phân giải khoảng cách của P1", `${f(t4[s[0].toFixed(1)].P1)} ô`,
        `Ở ${dbs(s[0])}; ${s.slice(1).map((v) => `${dbs(v)}: ${f(t4[v.toFixed(1)].P1)} ô`).join("; ")} (F4, θ = 90°, P_res ≥ 0,9). ` +
        (g ? `Nhỏ hơn MUSIC 2D tới ${f(g, 1)} lần.` : "")));
    }
    if (sc.eff_f2) out.push(tile("Sát cận Cramér–Rao", `${f(sc.eff_f2[0], 2)}–${f(sc.eff_f2[1], 2)} × √CRB`,
      "RMSE khoảng cách của P1 với một mục tiêu, SNR từ −35 dB trở lên (F2)."));
    if (sc.speedup && sc.speedup.length) {
      const l = sc.speedup[sc.speedup.length - 1];
      out.push(tile("Nhanh hơn MUSIC toàn lưới", `${f(l[1], 1)}×`, `Ở N = ${l[0]} (F7), cùng bậc chi phí với FFT-MUSIC.`));
    }
    if (sc.robust_min) out.push(tile("Bền vững (F8)", `P_res ≥ ${f(sc.robust_min[2], 2)}`,
      `Ca khó nhất với P1: ${sc.robust_min[1]} (bảng ${sc.robust_min[0]}).`));
    return out.join("");
  }

  function overview() {
    document.getElementById("ov-tiles").innerHTML = scoreTiles();
    const c = D.config || {};
    const N = 257, Dap = (N - 1) * (c.d_m || NF.D);
    const rows = [
      ["Tần số sóng mang", "28 GHz (λ = " + f((c.lambda_m || NF.LAM) * 100, 2) + " cm)"],
      ["Số phần tử N, khoảng cách d", `${N}, λ/2`],
      ["Khẩu độ D = (N − 1)d", f(Dap, 2) + " m"],
      ["Khoảng cách Rayleigh 2D²/λ", f(2 * Dap * Dap / (c.lambda_m || NF.LAM), 0) + " m"],
      ["Ô góc 2/N", f(c.cell_u_257 || 2 / N, 4)],
      ["Ô khoảng cách cell_w(90°)", f(c.cell_w_257, 4) + " m⁻¹ (≈ 2,75 m quanh 10 m)"],
      ["Số snapshot T", "512"],
    ];
    document.getElementById("ov-config").innerHTML = rows.map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join("");
    document.getElementById("ov-export").textContent = D.exported_at
      ? `Dữ liệu xuất lúc ${D.exported_at} bằng python -m web.export_data.` : "Chưa có dữ liệu: chạy python -m web.export_data.";
  }

  /* ================================================================== estimation */
  const E = { layout: "range", d: "0.5", snr: "-10", bg: "dml" };
  function trialId() {
    const s = +E.snr;
    return `${E.layout}-${+E.d}-${s >= 0 ? "+" : ""}${s}`;
  }
  function decode(b64) { const s = atob(b64), a = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) a[i] = s.charCodeAt(i); return a; }

  function estimate() {
    const T = (D.trials || []).find((t) => t.id === trialId());
    const map = document.getElementById("est-map"), tab = document.getElementById("est-table");
    if (!T) { map.innerHTML = '<p class="muted">Chưa có kịch bản này. Chạy <code>python -m web.export_data</code>.</p>'; tab.innerHTML = ""; return; }
    const m = T.map;
    const toCell = (t) => ({ x: (t.u - m.u_c) / m.cu, y: (t.w - m.w_c) / m.cw });
    const pts = [];
    T.truth.forEach((t) => pts.push(Object.assign(toCell(t), { ring: true, color: "#0b0b0b" })));
    const order = ["B1-r", "B3", "SOMP", "SBL", "P1"];
    for (const a of order) if (T.algos[a]) for (const t of T.algos[a].targets) pts.push(Object.assign(toCell(t), { marker: MARK[a], color: COLOR[a], size: a === "P1" ? 11 : 9 }));
    const vals = decode(T.maps[E.bg]);
    Charts.heat(map, {
      n: m.n, values: vals, stops: GRAY, maxSide: 540,
      x: { min: m.du0, max: m.du1, label: "Độ lệch góc Δu so với tâm (ô)" },
      y: { min: m.dw0, max: m.dw1, label: "Độ lệch khoảng cách Δw (ô, lên trên = gần trạm hơn)" },
      points: pts,
      tip: (du, dw, v) => {
        const u = m.u_c + du * m.cu, w = m.w_c + dw * m.cw;
        return `<div class="t">Δu ${f(du, 2)} ô, Δw ${f(dw, 2)} ô</div><div class="r">r = ${f(1 / w, 2)} m, θ = ${f(Math.acos(Math.max(-1, Math.min(1, u))) * 180 / Math.PI, 2)}°</div>
          <div class="r">${E.bg === "dml" ? "Chi phí DML" : "Phổ MUSIC"}<span class="v">${f(v / 255 * -m.floor_db + m.floor_db, 1)} dB</span></div>`;
      },
      legendItems: [{ name: "Mục tiêu thật", color: "#0b0b0b", kind: "ring" }].concat(order.filter((a) => T.algos[a]).map((a) => ({ name: LABEL[a], color: COLOR[a], marker: MARK[a], kind: "marker" }))),
    });
    document.getElementById("est-map-note").textContent = (E.bg === "dml"
      ? "Hàm chi phí DML một mục tiêu |aᴴQa*|²/(TN aᵀRₓa*), tức phép quét mà P1 bắt đầu."
      : "Phổ MUSIC 2D 1/(N − ‖U_sᴴa‖²), không dùng dạng sóng đã biết.") +
      ` Thang xám ${m.floor_db} dB đến 0 dB so với cực đại. Một ô góc là 2/N theo u = cos θ; một ô khoảng cách là cell_w(90°) theo w = 1/r.`;

    const K = T.truth.length;
    let rows = "";
    for (const a of order.slice().reverse()) {
      const o = T.algos[a]; if (!o) continue;
      const errs = (o.err_cells || []).map((e) => (e && e[0] != null ? `${f(e[0], 2)} / ${f(e[1], 2)}` : "—"));
      rows += `<tr><td><span class="sw" style="background:${COLOR[a]}"></span>${LABEL[a]}</td>
        <td>${o.error ? status("bad", "lỗi") : o.resolved ? status("good", "tách được") : status("bad", "không tách")}</td>
        ${Array.from({ length: K }, (_, k) => `<td class="num">${errs[k] || "—"}</td>`).join("")}
        <td class="num">${f(o.runtime_s, 2)}</td><td>${o.known_x ? "có" : "không"}</td></tr>`;
    }
    const thr = T.thr_cells.map((t) => `${f(t[0], 2)} / ${f(t[1], 2)}`).join("; ");
    const crb = T.crb_cells.map((t) => `${f(t[0], 3)} / ${f(t[1], 3)}`).join("; ");
    tab.innerHTML = `<table class="dt"><thead><tr><th>Thuật toán</th><th>Kết quả</th>${T.truth.map((t, k) => `<th class="num" title="|Δu| / |Δw| theo ô, sau ghép Hungarian">Sai số MT${k + 1} (ô)</th>`).join("")}<th class="num">Thời gian (s)</th><th>Dùng X</th></tr></thead><tbody>${rows}</tbody></table>
      <p class="hint">Mục tiêu thật: ${T.truth.map((t, k) => `MT${k + 1} ở ${f(t.r, 2)} m, ${f(t.theta_deg, 2)}°`).join("; ")}. Sai số ghi |Δu| / |Δw| theo ô.
      Tiêu chí tách được: mỗi mục tiêu có một ước lượng lệch dưới (${thr}) ô. √CRB theo ô: ${crb}. Seed ${T.seed}.</p>`;
    const ok = order.filter((a) => T.algos[a] && T.algos[a].resolved), no = order.filter((a) => T.algos[a] && !T.algos[a].resolved);
    const ins = [];
    ins.push(`Hai mục tiêu ${E.layout === "range" ? "cùng góc, cách nhau" : "cùng khoảng cách, cách nhau"} ${f(+E.d)} ô ${E.layout === "range" ? "khoảng cách" : "góc"}, SNR ${dbs(+E.snr)} mỗi anten (sau xử lý tăng thêm 10·log₁₀(N·T) = 51 dB).`);
    if (ok.length) ins.push(`Tách được: ${ok.map((a) => LABEL[a]).join(", ")}.`);
    if (no.length) ins.push(`Không tách được: ${no.map((a) => LABEL[a]).join(", ")}. ${no.includes("B1-r") ? "MUSIC chỉ dùng hiệp phương sai mẫu; khi hai mục tiêu gần nhau, trị riêng tín hiệu nhỏ (tỉ lệ (1 − μ)²) chìm dưới tạp âm." : ""}`);
    ins.push("Đây là một lần thử. Xác suất phân giải trên nhiều lần thử nằm ở mục Kết quả Monte-Carlo (F4/F5).");
    document.getElementById("est-insights").innerHTML = ins.map((s) => `<li>${s}</li>`).join("");
  }

  function initEstimate() {
    E.layout = segBind("est-layout", (v) => { E.layout = v; estimate(); });
    E.d = segBind("est-d", (v) => { E.d = v; estimate(); });
    E.snr = segBind("est-snr", (v) => { E.snr = v; estimate(); });
    E.bg = segBind("est-bg", (v) => { E.bg = v; estimate(); });
    Charts.observe(document.getElementById("est-map"));
  }

  /* ================================================================== results */
  const RA = ["B1-r", "B3", "SOMP", "SBL", "P1"];
  const Rs = { ds: "F4_90", snr: null, f2: "r", f6: "r", f8: null };

  function presChart() {
    const data = R[Rs.ds]; const box = document.getElementById("res-pres");
    if (!data) { box.innerHTML = '<p class="muted">Chưa có tệp kết quả.</p>'; return; }
    const snrs = [...new Set(data.rows.map((r) => r.snr))].sort((a, b) => a - b);
    if (Rs.snr == null || !snrs.includes(+Rs.snr)) Rs.snr = snrs.includes(-10) ? -10 : snrs[0];
    const sbox = document.getElementById("res-snr");
    sbox.innerHTML = snrs.map((s) => `<button data-v="${s}" class="${s === +Rs.snr ? "on" : ""}">SNR ${dbs(s)}</button>`).join("");
    const rows = data.rows.filter((r) => r.snr === +Rs.snr).sort((a, b) => a.d_cells - b.d_cells);
    const series = RA.filter((a) => rows[0] && rows[0][a]).map((a) => ({ name: LABEL[a], color: COLOR[a], marker: MARK[a], band: true,
      width: a === "P1" ? 2.6 : 2, data: rows.map((r) => ({ x: r.d_cells, y: r[a].p, lo: r[a].lo, hi: r[a].hi })) }));
    const srl = data.srl_cells && data.srl_cells[(+Rs.snr).toFixed(1)];
    const xmin = Math.min(...rows.map((r) => r.d_cells)), xmax = Math.max(...rows.map((r) => r.d_cells));
    Charts.line(box, {
      height: 360, x: { label: `Độ tách ${data.axis === "range" ? "khoảng cách Δw" : "góc Δu"} (ô)`, log: true, min: xmin * 0.9, max: xmax * 1.1, tipFmt: (v) => f(v, 2) },
      y: { label: "Xác suất phân giải P_res", min: 0, max: 1.02, ticks: [0, 0.2, 0.4, 0.6, 0.8, 0.9, 1], tipFmt: (v) => f(v, 2) },
      series, refs: [{ y: 0.9, label: "tiêu chí 0,9", dash: "4 4" }].concat(srl ? [{ x: srl, label: "SRL", dash: "2 3" }] : []),
      extraLegend: [{ name: "Khoảng tin cậy Wilson 95%", color: "#52514e", kind: "band" }],
    });
    const thr = data.threshold_cells[(+Rs.snr).toFixed(1)] || {};
    document.getElementById("res-pres-note").innerHTML =
      `N = ${data.N}, T = ${data.T}, r₀ = ${data.r0} m, θ = ${data.theta}°, ${data.trials} lần thử mỗi điểm. Ngưỡng (độ tách nhỏ nhất có P_res ≥ 0,9): ` +
      RA.filter((a) => a in thr).map((a) => `${LABEL[a]} <b>${thr[a] == null ? "không đạt" : f(thr[a]) + " ô"}</b>`).join(", ") +
      (srl ? `. SRL (giới hạn phân giải thống kê) ${f(srl, 3)} ô.` : ".");
  }

  function f2Chart() {
    const rows = R.F2; const box = document.getElementById("res-f2");
    if (!rows) { box.innerHTML = '<p class="muted">Chưa có F2.</p>'; return; }
    const q = Rs.f2, key = (a) => (q === "r" ? `rmse_r_${a}` : `rmse_th_${a}_deg`), crb = q === "r" ? "sqrt_crb_r" : "sqrt_crb_th_deg";
    const series = ["B1", "B1-r", "B3", "P1"].map((a) => ({ name: LABEL[a], color: COLOR[a], marker: MARK[a], width: a === "P1" ? 2.6 : 2,
      data: rows.map((r) => ({ x: r.snr_db, y: r[key(a)] })) }));
    series.push({ name: "√CRB", color: "#0b0b0b", dash: "6 4", data: rows.map((r) => ({ x: r.snr_db, y: r[crb] })) });
    const ys = series.flatMap((s) => s.data.map((d) => d.y)).filter((v) => v > 0);
    Charts.line(box, { height: 330, x: { label: "SNR mỗi anten (dB)", min: Math.min(...rows.map((r) => r.snr_db)), max: Math.max(...rows.map((r) => r.snr_db)), tipFmt: (v) => dbs(v) },
      y: { label: q === "r" ? "RMSE khoảng cách (m)" : "RMSE góc (°)", log: true, min: 10 ** Math.floor(Math.log10(Math.min(...ys))), max: 10 ** Math.ceil(Math.log10(Math.max(...ys))), tipFmt: (v) => f(v) },
      series });
  }

  function f6Chart() {
    const d = R.F6; const box = document.getElementById("res-f6");
    if (!d) { box.innerHTML = '<p class="muted">Chưa có F6.</p>'; return; }
    const q = Rs.f6, k = q === "r" ? "rmse_r" : "rmse_th_deg";
    const algos = RA.filter((a) => d.rows[0][a]);
    const series = algos.map((a) => ({ name: LABEL[a], color: COLOR[a], marker: MARK[a], width: a === "P1" ? 2.6 : 2, data: d.rows.map((r) => ({ x: r.snr, y: r[a][k] })) }));
    series.push({ name: "√CRB đầy đủ", color: "#0b0b0b", dash: "6 4", data: d.rows.map((r) => ({ x: r.snr, y: q === "r" ? r.crb_r : r.crb_th_deg })) });
    series.push({ name: "√CRB chéo khối", color: "#52514e", dash: "2 3", data: d.rows.map((r) => ({ x: r.snr, y: q === "r" ? r.bd_r : r.bd_th_deg })) });
    const ys = series.flatMap((s) => s.data.map((p) => p.y)).filter((v) => v > 0);
    Charts.line(box, { height: 330, x: { label: "SNR mỗi anten (dB)", min: Math.min(...d.rows.map((r) => r.snr)), max: Math.max(...d.rows.map((r) => r.snr)), tipFmt: (v) => dbs(v) },
      y: { label: q === "r" ? "RMSE khoảng cách (m)" : "RMSE góc (°)", log: true, min: 10 ** Math.floor(Math.log10(Math.min(...ys))), max: 10 ** Math.ceil(Math.log10(Math.max(...ys))), tipFmt: (v) => f(v) },
      series });
  }

  function f7Chart() {
    const d = R.F7; const box = document.getElementById("res-f7");
    if (!d) { box.innerHTML = '<p class="muted">Chưa có F7.</p>'; return; }
    const algos = RA.filter((a) => d.rows[0][a]);
    const Ns = d.rows.map((r) => r.N);
    const series = algos.map((a) => ({ name: LABEL[a], color: COLOR[a], marker: MARK[a], width: a === "P1" ? 2.6 : 2, data: d.rows.map((r) => ({ x: r.N, y: r[a].time_median })) }));
    const ys = series.flatMap((s) => s.data.map((p) => p.y));
    Charts.line(box, { height: 310, x: { label: "Số phần tử N", log: true, min: Ns[0] * 0.85, max: Ns[Ns.length - 1] * 1.15, ticks: Ns, fmt: (v) => String(v), tipFmt: (v) => String(v) },
      y: { label: "Thời gian trung vị (s)", log: true, min: 10 ** Math.floor(Math.log10(Math.min(...ys))), max: 10 ** Math.ceil(Math.log10(Math.max(...ys))), tipFmt: (v) => f(v, 3) + " s" },
      series });
    const l = d.rows[d.rows.length - 1];
    box.insertAdjacentHTML("beforeend", `<p class="hint">Chạy tuần tự, trung vị ${d.trials} lần, Apple M1 Pro. Ở N = ${l.N}: B1-r / P1 = <b>${f(l["B1-r"].time_median / l.P1.time_median, 1)}×</b>. Lưới của B1 tăng ∝ N³ nên B1-r chậm đi nhanh nhất.</p>`);
  }

  function f3Chart() {
    const d = R.F3; const box = document.getElementById("res-f3");
    if (!d) { box.innerHTML = '<p class="muted">Chưa có F3.</p>'; return; }
    const algos = Object.keys(d.p_res);
    Charts.bars(box, { height: 300, categories: ["P_res"], labels: true, y: { label: "P_res", min: 0, max: 1, ticks: [0, 0.2, 0.4, 0.6, 0.8, 1], tipFmt: (v) => f(v, 2) },
      series: algos.map((a) => ({ name: LABEL[a] || a, color: COLOR[a], values: [d.p_res[a].p], lo: [d.p_res[a].lo], hi: [d.p_res[a].hi] })) });
    box.insertAdjacentHTML("beforeend", `<p class="hint">${d.trials} lần thử, SNR ${dbs(d.snr)}. Ba mục tiêu ở w = 0,1; 0,04; 0,025 m⁻¹, nên hai mục tiêu xa chỉ cách nhau 0,55 ô. B0 chỉ ước lượng được góc nên không thể tách ba mục tiêu cùng góc.</p>`);
  }

  function f8Chart() {
    const d = R.F8; const box = document.getElementById("res-f8");
    if (!d) { box.innerHTML = '<p class="muted">Chưa có F8.</p>'; return; }
    const keys = Object.keys(d.panels);
    if (!Rs.f8) {
      Rs.f8 = keys[0];
      document.getElementById("f8-panel").innerHTML = keys.map((k, i) => `<button data-v="${k}" class="${i ? "" : "on"}">${d.panels[k].title}</button>`).join("");
      segBind("f8-panel", (v) => { Rs.f8 = v; f8Chart(); });
    }
    const p = d.panels[Rs.f8];
    Charts.bars(box, { height: 340, categories: p.rows.map((r) => r.case), y: { label: "P_res", min: 0, max: 1, ticks: [0, 0.2, 0.4, 0.6, 0.8, 1], tipFmt: (v) => f(v, 2) },
      series: p.algos.map((a) => ({ name: LABEL[a] || a, color: COLOR[a], values: p.rows.map((r) => (r[a].applicable ? r[a].p : null)),
        lo: p.rows.map((r) => (r[a].applicable ? r[a].lo : null)), hi: p.rows.map((r) => (r[a].applicable ? r[a].hi : null)) })) });
    box.insertAdjacentHTML("beforeend", `<p class="hint">N = ${d.N}, SNR ${dbs(d.snr)} (trừ khi tên ca ghi khác), ${d.trials} lần thử mỗi ô. Vạch đen là khoảng tin cậy Wilson 95%. "—": không áp dụng (B1-r-LS cần X Xᴴ khả nghịch, một búp thì không có).</p>`);
  }

  function results() {
    document.getElementById("res-tiles").innerHTML = scoreTiles();
    presChart(); f2Chart(); f6Chart(); f7Chart(); f3Chart(); f8Chart();
  }

  function initResults() {
    segBind("res-ds", (v) => { Rs.ds = v; presChart(); });
    document.getElementById("res-snr").addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) { Rs.snr = +b.dataset.v; presChart(); } });
    segBind("f2-q", (v) => { Rs.f2 = v; f2Chart(); });
    segBind("f6-q", (v) => { Rs.f6 = v; f6Chart(); });
    ["res-pres", "res-f2", "res-f6", "res-f7", "res-f3", "res-f8"].forEach((id) => Charts.observe(document.getElementById(id)));
  }

  /* ================================================================== theory */
  function theory() {
    const tt = D.theory_tests || { tests: [] };
    const st = (s) => (s === "PASSED" ? status("good", "qua") : s === "FAILED" || s === "ERROR" ? status("bad", "lỗi") : status("none", s || "?"));
    document.getElementById("th-summary").textContent = tt.summary
      ? `Kết quả chạy tests/test_theory.py lúc xuất dữ liệu (${D.exported_at}): ${tt.summary}. Chạy lại bằng pytest tests/test_theory.py.` : "";
    document.getElementById("th-tests").innerHTML = `<table class="dt"><thead><tr><th>Kiểm tra</th><th>Nguồn</th><th>Test</th><th>Kết quả</th></tr></thead><tbody>${
      tt.tests.map((t) => `<tr><td>${t.what}</td><td>${t.source}</td><td><code>${t.name}</code></td><td>${st(t.status)}</td></tr>`).join("")}</tbody></table>`;
    const v = D.verify;
    if (v) {
      document.getElementById("th-numbers").innerHTML = [
        tile("Khoảng cách Rayleigh 2D²/λ", f(v.rayleigh_m, 2) + " m", `Sai pha của mô hình phẳng tại đó: ${f(v.rayleigh_phase_err, 4)} rad = π/8.`),
        tile("FIM so với Wang–Mu–Liu", f(v.fim_rel_err.wml), `Sai số tương đối. So với Slepian–Bangs (K = 2): ${f(v.fim_rel_err.sb)}.`),
        tile("cell_w so với Cui–Dai (θ = 90°)", f(v.cells.theta90.rel_pct, 2) + "%", `θ = 60°: ${f(v.cells.theta60.rel_pct, 2)}%. Đo bằng vector lái chính xác so với công thức Fresnel.`),
        tile("Giả thiết biên độ đều Υ", f(v.upsilon["10m_90deg"], 3), `Ở 10 m, 90°. Góc khó nhất của vùng khảo sát (3 m, 30°): ${f(v.upsilon["3m_30deg"], 2)}.`),
      ].join("");
    }
    const lab = { yes: ["good", "Đúng"], partial: ["warn", "Đúng một phần"], no: ["bad", "Sai"], untested: ["none", "Chưa kiểm"] };
    document.getElementById("th-hyp").innerHTML = `<table class="dt"><thead><tr><th></th><th>Phát biểu</th><th>Kết luận</th><th>Bằng chứng (từ tệp kết quả)</th></tr></thead><tbody>${
      (D.hypotheses || []).map((h) => `<tr><td><b>${h.id}</b></td><td>${h.statement.replace(/`([^`]+)`/g, "<code>$1</code>")}</td><td>${status(...lab[h.status])}</td><td>${h.evidence}</td></tr>`).join("")}</tbody></table>`;
  }

  window.Sections = {
    init() { overview(); initEstimate(); initResults(); },
    show(sec) {
      if (sec === "estimate") estimate();
      if (sec === "results") results();
      if (sec === "theory") theory();
    },
  };
})();
