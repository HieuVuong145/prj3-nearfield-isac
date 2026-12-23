/* Minimal SVG charts: line (lin/log axes, CI bands, hover crosshair), grouped bars, heatmap.
 * Style follows the report: thin 2 px lines, >= 8 px markers, recessive grid, legend always
 * shown for >= 2 series, text in ink colours, fixed colour per algorithm.
 */
(function () {
  "use strict";
  const NS = "http://www.w3.org/2000/svg";
  const INK = "#0b0b0b", INK2 = "#52514e", GRID = "#e4e3df", SURFACE = "#fcfcfb";
  const tip = () => document.getElementById("tooltip");

  function el(tag, attrs, parent) {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs || {}) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }

  const fmtNum = (v, d) => {
    if (v == null || !isFinite(v)) return "—";
    const a = Math.abs(v);
    let s;
    if (d != null) s = v.toFixed(d);
    else if (a !== 0 && (a < 1e-3 || a >= 1e5)) s = v.toExponential(1);
    else if (a < 1) s = String(parseFloat(v.toPrecision(2)));
    else if (a < 10) s = v.toFixed(2);
    else if (a < 100) s = v.toFixed(1);
    else s = v.toFixed(0);
    return s.replace("-", "−").replace(/\.0+(e|$)/, "$1").replace(".", ",");
  };

  /* ------------------------------------------------------------------ scales */
  function scale(cfg, r0, r1) {
    const log = !!cfg.log;
    const t = (v) => (log ? Math.log10(v) : v);
    const d0 = t(cfg.min), d1 = t(cfg.max);
    const f = (v) => r0 + ((t(v) - d0) / (d1 - d0)) * (r1 - r0);
    f.inv = (p) => { const u = d0 + ((p - r0) / (r1 - r0)) * (d1 - d0); return log ? 10 ** u : u; };
    f.ticks = () => (cfg.ticks ? cfg.ticks : log ? logTicks(cfg.min, cfg.max) : niceTicks(cfg.min, cfg.max, cfg.nticks || 6));
    return f;
  }
  function niceTicks(a, b, n) {
    const span = b - a, step0 = span / Math.max(1, n), mag = 10 ** Math.floor(Math.log10(step0));
    const err = step0 / mag;
    const step = (err >= 7.5 ? 10 : err >= 3.5 ? 5 : err >= 1.5 ? 2 : 1) * mag;
    const out = [];
    for (let v = Math.ceil(a / step - 1e-9) * step; v <= b + 1e-9 * step; v += step) out.push(Math.abs(v) < step * 1e-9 ? 0 : v);
    return out;
  }
  function logTicks(a, b) {
    const out = [], k0 = Math.floor(Math.log10(a)), k1 = Math.ceil(Math.log10(b));
    const few = k1 - k0 <= 2;
    for (let k = k0; k <= k1; k++) for (const m of few ? [1, 2, 5] : [1]) {
      const v = m * 10 ** k; if (v >= a * 0.999 && v <= b * 1.001) out.push(v);
    }
    return out;
  }
  const logFmt = (v) => {
    const k = Math.log10(v);
    if (Math.abs(k - Math.round(k)) < 1e-9) {
      const e = Math.round(k);
      if (e >= -2 && e <= 3) return fmtNum(v);
      return "10" + String(e).replace("-", "⁻").replace(/\d/g, (c) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[c]);
    }
    return fmtNum(v);
  };

  /* ------------------------------------------------------------------ markers */
  function markerPath(shape, s) {
    const h = s / 2;
    switch (shape) {
      case "square": return `M${-h},${-h}h${s}v${s}h${-s}z`;
      case "diamond": return `M0,${-h * 1.25}L${h * 1.25},0L0,${h * 1.25}L${-h * 1.25},0z`;
      case "triangle-up": return `M0,${-h * 1.2}L${h * 1.15},${h * 0.9}L${-h * 1.15},${h * 0.9}z`;
      case "triangle-down": return `M0,${h * 1.2}L${h * 1.15},${-h * 0.9}L${-h * 1.15},${-h * 0.9}z`;
      case "cross": { const t = h * 0.42; return `M${-t},${-h}h${2 * t}v${h - t}h${h - t}v${2 * t}h${-(h - t)}v${h - t}h${-2 * t}v${-(h - t)}h${-(h - t)}v${-2 * t}h${h - t}z`; }
      case "x": { const a = h * 0.95, t = h * 0.32; return `M${-a},${-a + t}L${-t},0L${-a},${a - t}L${-a + t},${a}L0,${t}L${a - t},${a}L${a},${a - t}L${t},0L${a},${-a + t}L${a - t},${-a}L0,${-t}L${-a + t},${-a}z`; }
      case "star": {
        let p = ""; for (let i = 0; i < 10; i++) { const r = i % 2 ? h * 0.5 : h * 1.25, a = -Math.PI / 2 + (i * Math.PI) / 5;
          p += (i ? "L" : "M") + (r * Math.cos(a)).toFixed(2) + "," + (r * Math.sin(a)).toFixed(2); } return p + "z";
      }
      default: return `M${h},0A${h},${h} 0 1,1 ${-h},0A${h},${h} 0 1,1 ${h},0z`;
    }
  }

  function legend(container, items) {
    if (!items.length) return;
    const lg = document.createElement("div");
    lg.className = "legend";
    for (const it of items) {
      const sp = document.createElement("span"); sp.className = "item";
      const sv = document.createElementNS(NS, "svg"); sv.setAttribute("viewBox", "-11 -6 22 12");
      if (it.kind === "box") el("rect", { x: -7, y: -5, width: 14, height: 10, rx: 2, fill: it.color }, sv);
      else if (it.kind === "band") el("rect", { x: -10, y: -5, width: 20, height: 10, rx: 2, fill: it.color, opacity: 0.35 }, sv);
      else if (it.kind === "ring") el("circle", { cx: 0, cy: 0, r: 5, fill: "none", stroke: it.color, "stroke-width": 2 }, sv);
      else if (it.kind === "marker") el("path", { d: markerPath(it.marker, 9), fill: it.color, stroke: SURFACE, "stroke-width": 1 }, sv);
      else {
        el("line", { x1: -10, x2: 10, y1: 0, y2: 0, stroke: it.color, "stroke-width": 2, "stroke-dasharray": it.dash || "" }, sv);
        if (it.marker) el("path", { d: markerPath(it.marker, 8), fill: it.color, stroke: SURFACE, "stroke-width": 1 }, sv);
      }
      sp.appendChild(sv);
      sp.appendChild(document.createTextNode(it.name));
      lg.appendChild(sp);
    }
    container.appendChild(lg);
  }

  function showTip(evt, html) {
    const t = tip(); t.innerHTML = html; t.hidden = false;
    const w = t.offsetWidth, h = t.offsetHeight;
    let x = evt.clientX + 14, y = evt.clientY + 14;
    if (x + w > window.innerWidth - 8) x = evt.clientX - w - 14;
    if (y + h > window.innerHeight - 8) y = evt.clientY - h - 14;
    t.style.left = x + "px"; t.style.top = y + "px";
  }
  const hideTip = () => { tip().hidden = true; };
  const swatch = (c, shape) => `<svg width="12" height="12" viewBox="-6 -6 12 12"><path d="${markerPath(shape || "circle", 9)}" fill="${c}"/></svg>`;

  function frame(container, opts) {
    container.innerHTML = "";
    const W = Math.max(280, container.clientWidth || 600), H = opts.height || 320;
    const m = Object.assign({ l: 58, r: 16, t: 10, b: 44 }, opts.margin || {});
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, height: H });
    return { W, H, m, svg, iw: W - m.l - m.r, ih: H - m.t - m.b };
  }

  function axes(g, f, xs, ys, opts) {
    const { m, iw, ih } = f;
    const xf = opts.x.fmt || (opts.x.log ? logFmt : (v) => fmtNum(v));
    const yf = opts.y.fmt || (opts.y.log ? logFmt : (v) => fmtNum(v));
    for (const v of ys.ticks()) {
      const y = ys(v);
      el("line", { x1: m.l, x2: m.l + iw, y1: y, y2: y, class: "gridline" }, g);
      el("text", { x: m.l - 7, y: y + 4, "text-anchor": "end", class: "tick" }, g).textContent = yf(v);
    }
    for (const v of xs.ticks()) {
      const x = xs(v);
      el("line", { x1: x, x2: x, y1: m.t + ih, y2: m.t + ih + 4, stroke: INK2 }, g);
      el("text", { x, y: m.t + ih + 17, "text-anchor": "middle", class: "tick" }, g).textContent = xf(v);
    }
    el("line", { x1: m.l, x2: m.l + iw, y1: m.t + ih, y2: m.t + ih, class: "domain" }, g);
    el("line", { x1: m.l, x2: m.l, y1: m.t, y2: m.t + ih, class: "domain" }, g);
    if (opts.x.label) el("text", { x: m.l + iw / 2, y: f.H - 6, "text-anchor": "middle", class: "axis-label" }, g).textContent = opts.x.label;
    if (opts.y.label) el("text", { x: 14, y: m.t + ih / 2, "text-anchor": "middle", class: "axis-label",
      transform: `rotate(-90 14 ${m.t + ih / 2})` }, g).textContent = opts.y.label;
  }

  /* ------------------------------------------------------------------ line chart */
  function line(container, opts) {
    container._chart = () => line(container, opts);
    const f = frame(container, opts);
    const { m, iw, ih, svg } = f;
    const xs = scale(opts.x, m.l, m.l + iw), ys = scale(opts.y, m.t + ih, m.t);
    const clampY = (v) => Math.min(Math.max(v, opts.y.min), opts.y.max);
    const g = el("g", {}, svg);
    axes(g, f, xs, ys, opts);
    const clip = "c" + Math.random().toString(36).slice(2);
    el("rect", { x: m.l, y: m.t, width: iw, height: ih }, el("clipPath", { id: clip }, el("defs", {}, svg)));
    const plot = el("g", { "clip-path": `url(#${clip})` }, svg);

    for (const s of opts.shades || []) {
      const x0 = xs(Math.max(s.x0, opts.x.min)), x1 = xs(Math.min(s.x1, opts.x.max));
      el("rect", { x: x0, y: m.t, width: Math.max(0, x1 - x0), height: ih, fill: s.color || "#2a78d6", opacity: s.opacity || 0.1 }, plot);
    }
    for (const rl of opts.refs || []) {
      if (rl.y != null) el("line", { x1: m.l, x2: m.l + iw, y1: ys(rl.y), y2: ys(rl.y), stroke: rl.color || INK2, "stroke-width": 1.2, "stroke-dasharray": rl.dash || "4 4" }, plot);
      if (rl.x != null) el("line", { y1: m.t, y2: m.t + ih, x1: xs(rl.x), x2: xs(rl.x), stroke: rl.color || INK2, "stroke-width": 1.2, "stroke-dasharray": rl.dash || "4 4" }, plot);
      if (rl.label) {
        const t = el("text", { class: "tick", fill: INK2 }, plot);
        if (rl.y != null) { t.setAttribute("x", m.l + iw - 4); t.setAttribute("y", ys(rl.y) - 5); t.setAttribute("text-anchor", "end"); }
        else { t.setAttribute("x", xs(rl.x) + 4); t.setAttribute("y", m.t + 12); }
        t.textContent = rl.label;
      }
    }
    const valid = (p) => p.y != null && isFinite(p.y) && (!opts.y.log || p.y > 0) && (!opts.x.log || p.x > 0);
    for (const s of opts.series) {
      if (s.band) {
        const pts = s.data.filter((p) => p.lo != null && p.hi != null);
        if (pts.length > 1) {
          const d = pts.map((p, i) => (i ? "L" : "M") + xs(p.x) + "," + ys(clampY(p.hi))).join("") +
            pts.slice().reverse().map((p) => "L" + xs(p.x) + "," + ys(clampY(Math.max(p.lo, opts.y.log ? opts.y.min : -Infinity)))).join("") + "z";
          el("path", { d, fill: s.color, opacity: 0.14 }, plot);
        }
      }
    }
    for (const s of opts.series) {
      let d = "", pen = false;
      for (const p of s.data) {
        if (!valid(p)) { pen = false; continue; }
        d += (pen ? "L" : "M") + xs(p.x).toFixed(1) + "," + ys(clampY(p.y)).toFixed(1); pen = true;
      }
      el("path", { d, fill: "none", stroke: s.color, "stroke-width": s.width || 2, "stroke-dasharray": s.dash || "",
        "stroke-linejoin": "round", "stroke-linecap": "round" }, plot);
      if (s.marker) for (const p of s.data) if (valid(p))
        el("path", { d: markerPath(s.marker, s.msize || 8), transform: `translate(${xs(p.x)},${ys(clampY(p.y))})`, fill: s.color, stroke: SURFACE, "stroke-width": 1.2 }, svg);
    }
    for (const pm of opts.points || []) {   // labelled points (e.g. people on a range cut)
      if (pm.x < opts.x.min || pm.x > opts.x.max || pm.y == null) continue;
      const x = xs(pm.x), y = ys(clampY(pm.y));
      el("path", { d: markerPath(pm.marker || "circle", 11), transform: `translate(${x},${y})`, fill: pm.color, stroke: INK, "stroke-width": 1.2 }, svg);
      if (pm.label) el("text", { x, y: y - 10, "text-anchor": "middle", class: "tick", fill: INK }, svg).textContent = pm.label;
    }

    // hover crosshair: snap to the nearest x of the densest series
    const hx = el("line", { y1: m.t, y2: m.t + ih, stroke: INK2, "stroke-width": 1, opacity: 0 }, svg);
    const dots = opts.series.map((s) => el("circle", { r: 4.5, fill: s.color, stroke: SURFACE, "stroke-width": 1.5, opacity: 0 }, svg));
    const hit = el("rect", { x: m.l, y: m.t, width: iw, height: ih, fill: "transparent" }, svg);
    const xf = opts.x.tipFmt || ((v) => fmtNum(v));
    const yf = opts.y.tipFmt || ((v) => fmtNum(v));
    hit.addEventListener("mousemove", (e) => {
      const r = svg.getBoundingClientRect(), px = ((e.clientX - r.left) / r.width) * f.W;
      const xv = xs.inv(px);
      let rows = "", xshow = null;
      opts.series.forEach((s, i) => {
        let best = null, bd = Infinity;
        for (const p of s.data) if (valid(p)) {
          const dd = Math.abs((opts.x.log ? Math.log10(p.x / xv) : p.x - xv)); if (dd < bd) { bd = dd; best = p; }
        }
        if (!best || s.noTip) { dots[i].setAttribute("opacity", 0); return; }
        if (xshow == null) xshow = best.x;
        dots[i].setAttribute("cx", xs(best.x)); dots[i].setAttribute("cy", ys(clampY(best.y))); dots[i].setAttribute("opacity", 1);
        const ci = best.lo != null && s.band ? ` <span class="muted">[${yf(best.lo)}; ${yf(best.hi)}]</span>` : "";
        rows += `<div class="r">${swatch(s.color, s.marker)}${s.name}<span class="v">${yf(best.y)}${ci}</span></div>`;
      });
      if (xshow == null) return;
      hx.setAttribute("x1", xs(xshow)); hx.setAttribute("x2", xs(xshow)); hx.setAttribute("opacity", 0.5);
      showTip(e, `<div class="t">${opts.x.tipLabel || opts.x.label || "x"}: ${xf(xshow)}</div>${rows}`);
    });
    hit.addEventListener("mouseleave", () => { hideTip(); hx.setAttribute("opacity", 0); dots.forEach((d) => d.setAttribute("opacity", 0)); });

    if (opts.legend !== false) {
      const items = opts.series.filter((s) => !s.noLegend).map((s) => ({ name: s.name, color: s.color, dash: s.dash, marker: s.marker }));
      if (items.length >= 2 || opts.legendAlways) legend(container, items.concat(opts.extraLegend || []));
    }
    container.appendChild(svg);
  }

  /* ------------------------------------------------------------------ grouped bars */
  function bars(container, opts) {
    container._chart = () => bars(container, opts);
    const f = frame(container, Object.assign({ margin: { b: opts.rotate ? 70 : 52 } }, opts));
    const { m, iw, ih, svg } = f;
    const cats = opts.categories, S = opts.series.length;
    const ys = scale(opts.y, m.t + ih, m.t);
    const g = el("g", {}, svg);
    axes(g, f, { ticks: () => [] }, ys, Object.assign({}, opts, { x: { label: opts.xLabel } }));
    const band = iw / cats.length, inner = band * 0.78, bw = Math.min(26, (inner - 2 * (S - 1)) / S);
    const gw = S * bw + 2 * (S - 1);
    const yf = opts.y.tipFmt || ((v) => fmtNum(v));
    cats.forEach((c, ci) => {
      const x0 = m.l + ci * band + (band - gw) / 2;
      const words = String(c).split(" ");
      const lines = []; let cur = "";
      for (const w of words) { if ((cur + " " + w).trim().length > Math.max(10, band / 7)) { if (cur) lines.push(cur); cur = w; } else cur = (cur + " " + w).trim(); }
      if (cur) lines.push(cur);
      lines.slice(0, 3).forEach((ln, li) => {
        el("text", { x: m.l + ci * band + band / 2, y: m.t + ih + 16 + li * 13, "text-anchor": "middle", class: "tick" }, g).textContent = ln;
      });
      opts.series.forEach((s, si) => {
        const v = s.values[ci], x = x0 + si * (bw + 2);
        if (v == null) {   // not applicable: hatched stub + label
          el("rect", { x, y: m.t + ih - 14, width: bw, height: 14, fill: "#ecebe7", rx: 2 }, svg);
          el("text", { x: x + bw / 2, y: m.t + ih - 4, "text-anchor": "middle", "font-size": 9, fill: INK2 }, svg).textContent = "—";
        } else {
          const y = ys(Math.max(v, opts.y.min)), h = m.t + ih - y, r = Math.min(4, bw / 2, h);
          el("path", { d: `M${x},${m.t + ih}V${y + r}Q${x},${y} ${x + r},${y}H${x + bw - r}Q${x + bw},${y} ${x + bw},${y + r}V${m.t + ih}z`, fill: s.color }, svg);
          if (opts.labels) el("text", { x: x + bw / 2, y: (s.hi && s.hi[ci] != null ? Math.min(y, ys(s.hi[ci])) : y) - 5, "text-anchor": "middle", class: "tick", fill: INK }, svg).textContent = yf(v);
          if (s.lo && s.lo[ci] != null) {
            const cx = x + bw / 2;
            el("line", { x1: cx, x2: cx, y1: ys(s.lo[ci]), y2: ys(s.hi[ci]), stroke: INK, "stroke-width": 1.1 }, svg);
          }
        }
        const hit = el("rect", { x: x - 1, y: m.t, width: bw + 2, height: ih, fill: "transparent" }, svg);
        hit.addEventListener("mousemove", (e) => showTip(e, `<div class="t">${c}</div><div class="r">${swatch(s.color, "square")}${s.name}<span class="v">${
          v == null ? "không áp dụng" : yf(v) + (s.lo && s.lo[ci] != null ? ` <span class="muted">[${yf(s.lo[ci])}; ${yf(s.hi[ci])}]</span>` : "")}</span></div>`));
        hit.addEventListener("mouseleave", hideTip);
      });
    });
    legend(container, opts.series.map((s) => ({ name: s.name, color: s.color, kind: "box" })));
    container.appendChild(svg);
  }

  /* ------------------------------------------------------------------ heatmap (canvas) + overlay */
  function rampFn(stops) {
    const c = stops.map((h) => [parseInt(h.slice(1, 3), 16), parseInt(h.slice(3, 5), 16), parseInt(h.slice(5, 7), 16)]);
    return (t) => {
      t = Math.min(1, Math.max(0, t)) * (c.length - 1);
      const i = Math.min(c.length - 2, Math.floor(t)), u = t - i;
      return [0, 1, 2].map((k) => Math.round(c[i][k] + (c[i + 1][k] - c[i][k]) * u));
    };
  }

  function heat(container, opts) {
    container._chart = () => heat(container, opts);
    container.innerHTML = "";
    const W = Math.max(280, container.clientWidth || 560);
    const m = { l: 58, r: 16, t: 10, b: 46 };
    const side = Math.min(W - m.l - m.r, opts.maxSide || 520);
    const H = side + m.t + m.b;
    const n = opts.n, ramp = rampFn(opts.stops);
    const cv = document.createElement("canvas"); cv.width = n; cv.height = n;
    const ctx = cv.getContext("2d"), img = ctx.createImageData(n, n);
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
      const v = opts.values[j * n + i], rgb = ramp(v / 255), o = ((n - 1 - j) * n + i) * 4;   // row 0 = bottom
      img.data[o] = rgb[0]; img.data[o + 1] = rgb[1]; img.data[o + 2] = rgb[2]; img.data[o + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
    const svg = el("svg", { viewBox: `0 0 ${m.l + side + m.r} ${H}`, height: H, style: `max-width:${m.l + side + m.r}px` });
    const f = { W: m.l + side + m.r, H, m, iw: side, ih: side, svg };
    el("image", { href: cv.toDataURL(), x: m.l, y: m.t, width: side, height: side, preserveAspectRatio: "none", style: "image-rendering:auto" }, svg);
    const xs = scale(opts.x, m.l, m.l + side), ys = scale(opts.y, m.t + side, m.t);
    axes(el("g", {}, svg), f, xs, ys, opts);
    for (const p of opts.points || []) {
      const x = xs(p.x), y = ys(p.y);
      if (x < m.l - 2 || x > m.l + side + 2 || y < m.t - 2 || y > m.t + side + 2) continue;
      if (p.ring) el("circle", { cx: x, cy: y, r: 9, fill: "none", stroke: p.color, "stroke-width": 2 }, svg);
      else el("path", { d: markerPath(p.marker, p.size || 10), transform: `translate(${x},${y})`, fill: p.color, stroke: "#fff", "stroke-width": 1.3 }, svg);
    }
    const hit = el("rect", { x: m.l, y: m.t, width: side, height: side, fill: "transparent" }, svg);
    hit.addEventListener("mousemove", (e) => {
      const r = svg.getBoundingClientRect(), px = ((e.clientX - r.left) / r.width) * f.W, py = ((e.clientY - r.top) / r.height) * f.H;
      const xv = xs.inv(px), yv = ys.inv(py);
      const i = Math.round(((xv - opts.x.min) / (opts.x.max - opts.x.min)) * (n - 1)), j = Math.round(((yv - opts.y.min) / (opts.y.max - opts.y.min)) * (n - 1));
      const v = opts.values[Math.max(0, Math.min(n - 1, j)) * n + Math.max(0, Math.min(n - 1, i))];
      showTip(e, opts.tip(xv, yv, v));
    });
    hit.addEventListener("mouseleave", hideTip);
    if (opts.legendItems) legend(container, opts.legendItems);
    container.appendChild(svg);
  }

  // re-render on resize
  const ro = new ResizeObserver((entries) => {
    for (const en of entries) if (en.target._chart && en.target.offsetParent !== null) {
      const w = Math.round(en.contentRect.width);
      if (en.target._w !== w) { en.target._w = w; en.target._chart(); }
    }
  });
  function observe(elm) { ro.observe(elm); }

  window.Charts = { line, bars, heat, legend, markerPath, fmtNum, logFmt, rampFn, showTip, hideTip, swatch, observe, INK, INK2, GRID, SURFACE };
})();
