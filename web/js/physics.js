/* Exact spherical-wave model of the ULA, in double precision (the GPU map uses the same formulas).
 *
 * Geometry as in the report: N (odd) elements on the x axis, x_n = n d, n = -(N-1)/2 .. (N-1)/2,
 * d = lambda/2.  A point p = (x, y), y > 0 in front of the array, has range r = |p| and angle
 * theta = atan2(y, x) from the array axis (90 deg = broadside).  The channel from element n is
 * h_n = lambda / (4 pi r_n) * exp(-j 2 pi r_n / lambda); the received field is E = sum_n w_n h_n
 * with ||w|| = 1, so P_rx = P_tx |E|^2.  Phases are taken relative to r (exp(-j k (r_n - r))),
 * which does not change any |E|.
 */
(function () {
  "use strict";
  const C0 = 299792458;
  const FC = 28e9;
  const LAM = C0 / FC;
  const D = LAM / 2;
  const TWO_PI = 2 * Math.PI;
  const K0 = TWO_PI / LAM;
  const NOISE_DBM = -174 + 10 * Math.log10(100e6) + 7;      // 100 MHz, NF 7 dB
  const ECHO_DB = 10 * Math.log10(4 * Math.PI * 1.0 / (LAM * LAM)); // sigma = 1 m^2

  const db10 = (x) => 10 * Math.log10(Math.max(x, 1e-300));

  function elemX(N) {
    const x = new Float64Array(N);
    const h = (N - 1) / 2;
    for (let n = 0; n < N; n++) x[n] = (n - h) * D;
    return x;
  }

  /** r_n - r for all elements, computed stably as (x_n^2 - 2 x x_n) / (r_n + r). */
  function deltaR(xs, px, py) {
    const r = Math.hypot(px, py);
    const out = new Float64Array(xs.length);
    for (let n = 0; n < xs.length; n++) {
      const xn = xs[n];
      const rn = Math.hypot(px - xn, py);
      out[n] = (xn * xn - 2 * px * xn) / (rn + r);
    }
    return out;
  }

  /** Channel vector h (re, im) to point (px, py), relative phase, with 1/r_n amplitude. */
  function channel(xs, px, py) {
    const N = xs.length, re = new Float64Array(N), im = new Float64Array(N);
    const r = Math.hypot(px, py);
    for (let n = 0; n < N; n++) {
      const xn = xs[n];
      const rn = Math.hypot(px - xn, py);
      const dl = (xn * xn - 2 * px * xn) / (rn + r);
      const a = LAM / (4 * Math.PI * rn), ph = -K0 * dl;
      re[n] = a * Math.cos(ph); im[n] = a * Math.sin(ph);
    }
    return { re, im };
  }

  /** Unit-modulus steering vector a(p) (re, im), exp(-j k (r_n - r)); the report's model. */
  function steerNear(xs, px, py) {
    const dl = deltaR(xs, px, py), N = xs.length;
    const re = new Float64Array(N), im = new Float64Array(N);
    for (let n = 0; n < N; n++) { re[n] = Math.cos(-K0 * dl[n]); im[n] = Math.sin(-K0 * dl[n]); }
    return { re, im };
  }

  /** Plane-wave steering vector, exp(+j k x_n cos theta) (r_n - r ~ -x_n cos theta). */
  function steerFar(xs, theta) {
    const N = xs.length, re = new Float64Array(N), im = new Float64Array(N), c = Math.cos(theta);
    for (let n = 0; n < N; n++) { re[n] = Math.cos(K0 * xs[n] * c); im[n] = Math.sin(K0 * xs[n] * c); }
    return { re, im };
  }

  /** Beamformer matched to steering vector a: w = conj(a) / ||a||. */
  function matched(a) {
    const N = a.re.length; let s = 0;
    for (let n = 0; n < N; n++) s += a.re[n] * a.re[n] + a.im[n] * a.im[n];
    const k = 1 / Math.sqrt(s), re = new Float64Array(N), im = new Float64Array(N);
    for (let n = 0; n < N; n++) { re[n] = a.re[n] * k; im[n] = -a.im[n] * k; }
    return { re, im };
  }

  function singleElement(N) {
    const re = new Float64Array(N), im = new Float64Array(N);
    re[(N - 1) / 2] = 1;
    return { re, im };
  }

  /** E = sum w_n h_n. */
  function dot(w, h) {
    let er = 0, ei = 0;
    for (let n = 0; n < w.re.length; n++) {
      er += w.re[n] * h.re[n] - w.im[n] * h.im[n];
      ei += w.re[n] * h.im[n] + w.im[n] * h.re[n];
    }
    return [er, ei];
  }
  const abs2 = (e) => e[0] * e[0] + e[1] * e[1];

  /** Received power relative to P_tx (linear) at (px, py) for beamformer w. */
  function powerRel(xs, w, px, py) { return abs2(dot(w, channel(xs, px, py))); }

  /** Power that a single isotropic antenna at the origin (same P_tx) gives at range r. */
  const singleRef = (r) => (LAM / (4 * Math.PI * r)) ** 2;

  /** Coherence |a(p1)^H a(p2)| / N of the unit-modulus steering vectors. */
  function coherence(xs, p1, p2) {
    const a = deltaR(xs, p1[0], p1[1]), b = deltaR(xs, p2[0], p2[1]);
    let re = 0, im = 0;
    for (let n = 0; n < xs.length; n++) { const ph = K0 * (a[n] - b[n]); re += Math.cos(ph); im += Math.sin(ph); }
    return Math.hypot(re, im) / xs.length;
  }

  /** Range cell cell_w(theta) at r_ref: smallest dw with coherence(w0, w0 + dw) = mu (bisection). */
  function cellW(N, theta, rRef, mu = 0.5) {
    const xs = elemX(N), w0 = 1 / rRef;
    const pt = (w) => [Math.cos(theta) / w, Math.sin(theta) / w];
    const p0 = pt(w0);
    const coh = (dw) => coherence(xs, p0, pt(w0 + dw));
    let lo = 0, hi = 1e-4 * (257 / N) ** 2;
    while (coh(hi) > mu && hi < 1e3) { lo = hi; hi *= 1.6; }
    for (let i = 0; i < 50; i++) { const m = 0.5 * (lo + hi); if (coh(m) > mu) lo = m; else hi = m; }
    return 0.5 * (lo + hi);
  }

  function arrayFacts(N) {
    const Dap = (N - 1) * D;
    return { D: Dap, rayleigh: 2 * Dap * Dap / LAM, cellU: 2 / N };
  }

  /** Predicted focus interval [1/(w0 + cw), 1/(w0 - cw)] around r0 (Infinity if cw >= w0). */
  function focusInterval(N, r0, theta) {
    const cw = cellW(N, theta, r0), w0 = 1 / r0;
    return { lo: 1 / (w0 + cw), hi: w0 > cw ? 1 / (w0 - cw) : Infinity, cw };
  }

  /* ---------------------------------------------------------------- complex K x K helpers */
  function cinv(Ar, Ai) {   // Gauss-Jordan inverse of a small complex matrix (arrays of arrays)
    const K = Ar.length;
    const Mr = Ar.map((r, i) => [...r, ...Array.from({ length: K }, (_, j) => (i === j ? 1 : 0))]);
    const Mi = Ai.map((r) => [...r, ...Array(K).fill(0)]);
    for (let c = 0; c < K; c++) {
      let p = c, best = -1;
      for (let r = c; r < K; r++) { const m = Mr[r][c] ** 2 + Mi[r][c] ** 2; if (m > best) { best = m; p = r; } }
      if (best < 1e-300) return null;
      [Mr[c], Mr[p]] = [Mr[p], Mr[c]]; [Mi[c], Mi[p]] = [Mi[p], Mi[c]];
      const dr = Mr[c][c], di = Mi[c][c], den = dr * dr + di * di, ir = dr / den, ii = -di / den;
      for (let j = 0; j < 2 * K; j++) {
        const xr = Mr[c][j], xi = Mi[c][j];
        Mr[c][j] = xr * ir - xi * ii; Mi[c][j] = xr * ii + xi * ir;
      }
      for (let r = 0; r < K; r++) {
        if (r === c) continue;
        const fr = Mr[r][c], fi = Mi[r][c];
        if (fr === 0 && fi === 0) continue;
        for (let j = 0; j < 2 * K; j++) {
          Mr[r][j] -= fr * Mr[c][j] - fi * Mi[c][j];
          Mi[r][j] -= fr * Mi[c][j] + fi * Mr[c][j];
        }
      }
    }
    return { re: Mr.map((r) => r.slice(K)), im: Mi.map((r) => r.slice(K)) };
  }

  /**
   * Multi-user precoders, one unit-norm column per user, from the *model* channels G (K rows):
   * MRT w_k = conj(g_k)/||g_k||; ZF W = G^H (G G^H)^{-1}, columns normalised.
   * The true channels are evaluated separately, so a plane-wave model shows its mismatch.
   */
  function precoders(G, kind) {
    const K = G.length, N = G[0].re.length;
    if (kind === "mrt" || K === 1) return G.map((g) => matched({ re: g.re, im: g.im.map((v) => v) }));
    // Gram = G G^H
    const Gr = [], Gi = [];
    for (let i = 0; i < K; i++) {
      Gr.push([]); Gi.push([]);
      for (let j = 0; j < K; j++) {
        let sr = 0, si = 0;
        for (let n = 0; n < N; n++) {   // g_i,n * conj(g_j,n)
          sr += G[i].re[n] * G[j].re[n] + G[i].im[n] * G[j].im[n];
          si += G[i].im[n] * G[j].re[n] - G[i].re[n] * G[j].im[n];
        }
        Gr[i].push(sr); Gi[i].push(si);
      }
    }
    const inv = cinv(Gr, Gi);
    if (!inv) return precoders(G, "mrt");
    const W = [];
    for (let k = 0; k < K; k++) {   // column k: sum_i conj(g_i) * inv[i][k]
      const re = new Float64Array(N), im = new Float64Array(N);
      for (let i = 0; i < K; i++) {
        const cr = inv.re[i][k], ci = inv.im[i][k];
        for (let n = 0; n < N; n++) {
          const gr = G[i].re[n], gi = -G[i].im[n];
          re[n] += gr * cr - gi * ci; im[n] += gr * ci + gi * cr;
        }
      }
      let s = 0; for (let n = 0; n < N; n++) s += re[n] * re[n] + im[n] * im[n];
      const nrm = 1 / Math.sqrt(s);
      for (let n = 0; n < N; n++) { re[n] *= nrm; im[n] *= nrm; }
      W.push({ re, im });
    }
    return W;
  }

  window.NF = {
    C0, FC, LAM, D, K0, NOISE_DBM, ECHO_DB, db10, elemX, deltaR, channel, steerNear, steerFar, matched,
    singleElement, dot, abs2, powerRel, singleRef, coherence, cellW, arrayFacts, focusInterval, precoders,
  };
})();
