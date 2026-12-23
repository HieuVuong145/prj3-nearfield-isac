/* 3D scene: base station with an N-element ULA, people standing in front of it, and the exact
 * spherical-wave field on the horizontal plane of the array.
 *
 * The map is computed on the GPU (one fragment = one point, sum over N elements and K beams)
 * into a half-float texture of 10 log10(|E|^2 / P_tx); the plane shader colours it.  All
 * numbers in the table and the range-cut chart are computed in double precision in JS
 * (physics.js) with the same formulas, so the picture and the numbers agree.
 */
(function () {
  "use strict";
  const H = 1.2;                         // array / receiver height (m): the plane of the map
  const MAXN = 513, MAXK = 6;
  const STOPS = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"];
  const PCOL = ["#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6", "#008300"];
  const D2R = Math.PI / 180;
  const pol = (r, thDeg) => ({ x: r * Math.cos(thDeg * D2R), y: r * Math.sin(thDeg * D2R) });

  const PRESETS = {
    depth: { name: "Cùng hướng, khác khoảng cách", N: 257, mode: "near", ext: 16, sel: 1,
      people: [pol(3, 90), pol(5, 90), pol(8, 90), pol(13, 90)],
      note: "Bốn người đứng thẳng trước trạm. Búp hội tụ vào người ở 5 m. Thử đổi sang \"Búp trường xa\" để so sánh." },
    angle: { name: "Cùng khoảng cách, khác hướng", N: 257, mode: "near", ext: 14, sel: 2,
      people: [pol(6, 55), pol(6, 75), pol(6, 90), pol(6, 115)],
      note: "Bốn người cách trạm 6 m ở các hướng khác nhau. Mảng nào cũng chọn được hướng, kể cả búp trường xa." },
    close: { name: "Hai người đứng sát nhau", N: 257, mode: "near", ext: 10, sel: 0,
      people: [pol(5, 90), pol(5.5, 90), pol(5, 85)],
      note: "Hai người cùng hướng cách nhau 0,5 m, nằm trong cùng một ô khoảng cách, nên búp không tách được họ. Người thứ ba lệch 5° thì tách được dễ dàng. Mục \"Ước lượng\" cho thấy thuật toán siêu phân giải vẫn phân biệt được hai người cùng hướng." },
    small: { name: "Mảng nhỏ N = 65 (gần trường xa)", N: 65, mode: "near", ext: 16, sel: 1,
      people: [pol(3, 90), pol(5, 90), pol(8, 90), pol(13, 90)],
      note: "Cùng vị trí như kịch bản đầu, nhưng mảng chỉ dài 34 cm. Khoảng cách Rayleigh còn 22 m và vùng hội tụ kéo dài ra vô cùng: mảng chỉ còn chọn được hướng." },
    far: { name: "Càng xa trạm, búp càng giống trường xa", N: 257, mode: "near", ext: 40, sel: 0,
      people: [pol(10, 90), pol(20, 90), pol(35, 90)],
      note: "Ô khoảng cách cố định theo w = 1/r, nên tính theo mét nó rộng ra tỉ lệ với r². Hội tụ ở 10 m còn rõ, ở 35 m gần như chỉ còn chọn được hướng." },
    multi: { name: "Phục vụ nhiều người cùng lúc", N: 257, mode: "multi", ext: 14, sel: 0, prec: "mrt", model: "near",
      people: [pol(4, 90), pol(9, 90), pol(7, 70)],
      note: "Ba luồng dữ liệu đồng thời, hai người cùng hướng nhưng khác khoảng cách. Với mô hình sóng cầu, búp tách được họ theo khoảng cách. Đổi sang \"Mô hình sóng phẳng\" thì SINR của hai người cùng hướng sụp đổ." },
  };

  const S = { N: 257, mode: "near", prec: "mrt", model: "near", map: "power", range: 40, pt: 30, ext: 16, people: [], sel: 0, preset: "depth" };

  let renderer, scene, camera, controls, heatMat, computeMat, computeScene, computeCam, rt, wTex, floor;
  let arrayGroup, beamLine, focusSeg, personObjs = [], labels = [], arrLabel, view, packed = false;
  let needRender = true, needCompute = true, lowRes = false, topView = false, started = false;

  /* ------------------------------------------------------------------ shaders */
  const computeVS = `varying vec2 vUv; void main(){ vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }`;
  const computeFS = `
    precision highp float; precision highp int;
    uniform sampler2D uW; uniform int uN; uniform int uK; uniform float uD; uniform float uLam;
    uniform vec2 uX; uniform vec2 uY; uniform int uPacked;
    varying vec2 vUv;
    void main(){
      float px = mix(uX.x, uX.y, vUv.x), py = mix(uY.x, uY.y, vUv.y);
      float r = sqrt(px*px + py*py);
      float hN = float(uN - 1) * 0.5;
      float P = 0.0;
      for (int k = 0; k < ${MAXK}; k++) {
        if (k >= uK) break;
        vec2 E = vec2(0.0);
        for (int n = 0; n < ${MAXN}; n++) {
          if (n >= uN) break;
          float xn = (float(n) - hN) * uD;
          float dx = px - xn;
          float rn = sqrt(dx*dx + py*py);
          float dl = (xn*xn - 2.0*px*xn) / (rn + r);          // r_n - r, stable
          float ph = -6.283185307179586 * fract(dl / uLam);
          float a = uLam / (12.566370614359172 * rn);
          vec2 h = a * vec2(cos(ph), sin(ph));
          vec2 w = texelFetch(uW, ivec2(n, k), 0).rg;
          E += vec2(w.x*h.x - w.y*h.y, w.x*h.y + w.y*h.x);
        }
        P += dot(E, E);
      }
      float dB = 4.342944819032518 * log(max(P, 1e-30));
      if (uPacked == 1) { float v = clamp((dB + 250.0) / 300.0, 0.0, 1.0) * 255.0; gl_FragColor = vec4(floor(v) / 255.0, fract(v), 0.0, 1.0); }
      else gl_FragColor = vec4(dB, 0.0, 0.0, 1.0);
    }`;
  const heatVS = `varying vec3 vW; void main(){ vec4 w = modelMatrix * vec4(position, 1.0); vW = w.xyz; gl_Position = projectionMatrix * viewMatrix * w; }`;
  const heatFS = `
    precision highp float;
    uniform sampler2D uP; uniform int uPacked; uniform vec2 uX; uniform vec2 uY;
    uniform float uPt; uniform float uTop; uniform float uRange; uniform float uLam; uniform int uGain;
    uniform vec3 uStops[7];
    varying vec3 vW;
    vec3 ramp(float t){ t = clamp(t, 0.0, 1.0) * 6.0; int i = int(min(floor(t), 5.0)); return mix(uStops[i], uStops[i + 1], t - float(i)); }
    void main(){
      vec2 uv = vec2((vW.x - uX.x) / (uX.y - uX.x), (vW.z - uY.x) / (uY.y - uY.x));
      if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) discard;
      vec4 s = texture2D(uP, uv);
      float v = uPacked == 1 ? (s.r * 255.0 + s.g) / 255.0 * 300.0 - 250.0 : s.r;
      float r = length(vW.xz);
      float val = uGain == 1 ? v - 8.685889638065035 * log(uLam / (12.566370614359172 * r)) : v + uPt;
      float t = (val - (uTop - uRange)) / uRange;
      if (t <= 0.0) discard;
      gl_FragColor = vec4(ramp(t), 0.22 + 0.7 * smoothstep(0.0, 0.4, t));
    }`;

  /* ------------------------------------------------------------------ geometry of the view */
  const W = () => S.ext * 0.75;          // half width of the map (m)
  const Y0 = 0.15, Y1 = () => S.ext;     // depth range of the map (m)
  const xs = () => NF.elemX(S.N);

  function init() {
    view = document.getElementById("sim-view");
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true });
    } catch (e) { return noGL("Trình duyệt không tạo được WebGL."); }
    if (!renderer.capabilities.isWebGL2) return noGL("Mô phỏng cần WebGL 2 (Chrome, Edge, Firefox, Safari 15+).");
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setClearColor(0xeef0f2);
    view.prepend(renderer.domElement);
    packed = !(renderer.extensions.has("EXT_color_buffer_float") || renderer.extensions.has("EXT_color_buffer_half_float"));

    scene = new THREE.Scene();
    camera = new THREE.PerspectiveCamera(45, 1, 0.05, 500);
    controls = new THREE.OrbitControls(camera, renderer.domElement);
    controls.enableDamping = false;
    controls.maxPolarAngle = Math.PI * 0.495;
    controls.addEventListener("change", () => (needRender = true));

    scene.add(new THREE.HemisphereLight(0xffffff, 0xb9b8b2, 0.85));
    const sun = new THREE.DirectionalLight(0xffffff, 0.55); sun.position.set(-6, 14, -8); scene.add(sun);

    floor = new THREE.Mesh(new THREE.PlaneGeometry(400, 400), new THREE.MeshLambertMaterial({ color: 0xe6e5e1 }));
    floor.rotation.x = -Math.PI / 2; scene.add(floor);
    const grid = new THREE.GridHelper(200, 200, 0xcfcec9, 0xd9d8d3); grid.position.y = 0.002; scene.add(grid);

    // weights texture (re, im) per element and beam
    wTex = new THREE.DataTexture(new Float32Array(MAXN * MAXK * 4), MAXN, MAXK, THREE.RGBAFormat, THREE.FloatType);
    wTex.minFilter = wTex.magFilter = THREE.NearestFilter; wTex.needsUpdate = true;

    computeMat = new THREE.ShaderMaterial({ vertexShader: computeVS, fragmentShader: computeFS, uniforms: {
      uW: { value: wTex }, uN: { value: S.N }, uK: { value: 1 }, uD: { value: NF.D }, uLam: { value: NF.LAM },
      uX: { value: new THREE.Vector2() }, uY: { value: new THREE.Vector2() }, uPacked: { value: packed ? 1 : 0 } } });
    computeScene = new THREE.Scene();
    computeScene.add(new THREE.Mesh(new THREE.PlaneGeometry(2, 2), computeMat));
    computeCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);

    heatMat = new THREE.ShaderMaterial({ vertexShader: heatVS, fragmentShader: heatFS, transparent: true, depthWrite: false,
      side: THREE.DoubleSide, uniforms: {
        uP: { value: null }, uPacked: { value: packed ? 1 : 0 }, uX: { value: new THREE.Vector2() }, uY: { value: new THREE.Vector2() },
        uPt: { value: S.pt }, uTop: { value: 0 }, uRange: { value: S.range }, uLam: { value: NF.LAM }, uGain: { value: 0 },
        uStops: { value: STOPS.map((c) => new THREE.Color(c)) } } });
    const heat = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), heatMat);
    heat.rotation.x = -Math.PI / 2; heat.renderOrder = 2; heat.name = "heat";
    scene.add(heat);

    arrayGroup = new THREE.Group(); scene.add(arrayGroup);
    beamLine = new THREE.Line(new THREE.BufferGeometry(), new THREE.LineDashedMaterial({ color: 0x52514e, dashSize: 0.25, gapSize: 0.18 }));
    scene.add(beamLine);
    focusSeg = new THREE.Mesh(new THREE.BoxGeometry(1, 0.04, 0.04), new THREE.MeshBasicMaterial({ color: 0x0b0b0b }));
    scene.add(focusSeg);

    arrLabel = document.createElement("div"); arrLabel.className = "plabel arr";
    document.getElementById("sim-labels").appendChild(arrLabel);

    bindUI();
    const q = (location.hash.split("?")[1] || "");
    const pk = new URLSearchParams(q).get("preset");
    applyPreset(PRESETS[pk] ? pk : "depth");
    bindDrag();
    window.addEventListener("resize", resize);
    new ResizeObserver(resize).observe(view);
    started = true;
    loop();
  }

  function noGL(msg) {
    const d = document.getElementById("sim-nogl"); d.hidden = false; d.textContent = msg;
  }

  /* ------------------------------------------------------------------ scene building */
  function buildArray() {
    arrayGroup.clear();
    const Dap = (S.N - 1) * NF.D;
    const bar = new THREE.Mesh(new THREE.BoxGeometry(Dap, 0.07, 0.05), new THREE.MeshLambertMaterial({ color: 0x262523 }));
    bar.position.set(0, H, 0.0); arrayGroup.add(bar);
    // back plate: the array radiates only forward (y > 0 in the plane)
    const plate = new THREE.Mesh(new THREE.BoxGeometry(Dap + 0.16, 0.36, 0.03), new THREE.MeshLambertMaterial({ color: 0xbdbcb7 }));
    plate.position.set(0, H, -0.045); arrayGroup.add(plate);
    // element ticks (every element if few, otherwise every k-th) on the front face
    const step = Math.max(1, Math.round(S.N / 64));
    const tick = new THREE.BoxGeometry(Math.min(NF.D * 0.8, Dap / 80), 0.05, 0.01);
    const inst = new THREE.InstancedMesh(tick, new THREE.MeshBasicMaterial({ color: 0xeda100 }), Math.ceil(S.N / step));
    const m = new THREE.Matrix4(); let i = 0;
    for (let n = 0; n < S.N; n += step) { m.makeTranslation((n - (S.N - 1) / 2) * NF.D, H, 0.03); inst.setMatrixAt(i++, m); }
    arrayGroup.add(inst);
    const mast = new THREE.Mesh(new THREE.CylinderGeometry(0.035, 0.05, H, 12), new THREE.MeshLambertMaterial({ color: 0x73726d }));
    mast.position.set(0, H / 2, -0.05); arrayGroup.add(mast);
  }

  function personMesh(color) {
    const g = new THREE.Group();
    const mat = new THREE.MeshLambertMaterial({ color });
    const body = new THREE.Mesh(new THREE.CapsuleGeometry(0.17, 1.05, 6, 14), mat);
    body.position.y = 0.17 + 0.525 + 0.02; g.add(body);
    const head = new THREE.Mesh(new THREE.SphereGeometry(0.12, 18, 14), mat);
    head.position.y = 1.62; g.add(head);
    const rx = new THREE.Mesh(new THREE.TorusGeometry(0.2, 0.018, 8, 28), new THREE.MeshBasicMaterial({ color: 0x0b0b0b }));
    rx.rotation.x = Math.PI / 2; rx.position.y = H; g.add(rx);
    const ring = new THREE.Mesh(new THREE.RingGeometry(0.28, 0.36, 36), new THREE.MeshBasicMaterial({ color: 0x0b0b0b, side: THREE.DoubleSide }));
    ring.rotation.x = -Math.PI / 2; ring.position.y = 0.01; ring.name = "selring"; g.add(ring);
    g.traverse((o) => { o.userData.person = true; });
    return g;
  }

  function buildPeople() {
    personObjs.forEach((p) => scene.remove(p));
    labels.forEach((l) => l.remove());
    personObjs = []; labels = [];
    const box = document.getElementById("sim-labels");
    S.people.forEach((p, i) => {
      const g = personMesh(PCOL[i % PCOL.length]);
      g.userData.idx = i; g.traverse((o) => (o.userData.idx = i));
      scene.add(g); personObjs.push(g);
      const lb = document.createElement("div"); lb.className = "plabel"; box.appendChild(lb); labels.push(lb);
    });
    placePeople();
  }

  function placePeople() {
    S.people.forEach((p, i) => {
      const g = personObjs[i];
      g.position.set(p.x, 0, p.y);
      g.getObjectByName("selring").visible = i === S.sel && S.mode !== "single";
    });
  }

  function setCamera(top) {
    const e = S.ext;
    if (top) { camera.position.set(0.001, e * 1.25, e * 0.5); controls.target.set(0, 0, e * 0.5); }
    else { camera.position.set(-0.5 * e, 0.42 * e, -0.22 * e); controls.target.set(0, H * 0.6, e * 0.4); }
    controls.update(); needRender = true;
  }

  /* ------------------------------------------------------------------ beams and metrics */
  function selPerson() { return S.people[Math.min(S.sel, S.people.length - 1)]; }
  const angleOf = (p) => Math.atan2(p.y, p.x);

  /** Unit-norm beamformers (one per stream) and the power share of each stream. */
  function beams() {
    const X = xs(), p = selPerson();
    if (S.mode === "near") return { W: [NF.matched(NF.steerNear(X, p.x, p.y))], share: 1 };
    if (S.mode === "far") return { W: [NF.matched(NF.steerFar(X, angleOf(p)))], share: 1 };
    if (S.mode === "single") return { W: [NF.singleElement(S.N)], share: 1 };
    const G = S.people.map((q) => (S.model === "near" ? NF.channel(X, q.x, q.y) : NF.steerFar(X, angleOf(q))));
    return { W: NF.precoders(G, S.prec), share: 1 / S.people.length };
  }

  function metrics(B) {
    const X = xs(), ptW = 10 ** (S.pt / 10);
    return S.people.map((p, i) => {
      const h = NF.channel(X, p.x, p.y), r = Math.hypot(p.x, p.y);
      const pw = B.W.map((w) => NF.abs2(NF.dot(w, h)) * B.share);   // per stream, relative to P_tx
      const out = { r, th: angleOf(p) / D2R, ref: NF.singleRef(r) };
      if (S.mode === "multi") {
        const sig = pw[i], intf = pw.reduce((a, v, j) => (j === i ? a : a + v), 0);
        const nz = 10 ** (NF.NOISE_DBM / 10) / ptW;
        out.sig = S.pt + NF.db10(sig); out.intf = intf > 0 ? S.pt + NF.db10(intf) : -Infinity;
        out.sinr = NF.db10(sig / (intf + nz)); out.rate = Math.log2(1 + sig / (intf + nz));
        out.total = S.pt + NF.db10(pw.reduce((a, v) => a + v, 0));
      } else {
        const rel = pw[0];
        out.p = S.pt + NF.db10(rel); out.gain = NF.db10(rel / out.ref); out.snr = out.p - NF.NOISE_DBM;
        out.echo = S.pt + 2 * NF.db10(rel) + NF.ECHO_DB;
        out.total = out.p;
      }
      return out;
    });
  }

  function upload(B) {
    const data = wTex.image.data; data.fill(0);
    const sc = Math.sqrt(B.share);
    B.W.forEach((w, k) => {
      for (let n = 0; n < S.N; n++) { const o = (k * MAXN + n) * 4; data[o] = w.re[n] * sc; data[o + 1] = w.im[n] * sc; }
    });
    wTex.needsUpdate = true;
    computeMat.uniforms.uN.value = S.N;
    computeMat.uniforms.uK.value = B.W.length;
  }

  function compute() {
    const B = beams();
    upload(B);
    const K = B.W.length;
    const aspect = (Y1() - Y0) / (2 * W());
    let tex = Math.min(1024 * 1024, 1.1e9 / (S.N * K));
    if (lowRes) tex /= 6;
    const tw = Math.max(128, Math.round(Math.sqrt(tex / aspect))), th = Math.max(96, Math.round(tw * aspect));
    if (!rt || rt.width !== tw || rt.height !== th) {
      if (rt) rt.dispose();
      rt = new THREE.WebGLRenderTarget(tw, th, { type: packed ? THREE.UnsignedByteType : THREE.HalfFloatType,
        minFilter: packed ? THREE.NearestFilter : THREE.LinearFilter, magFilter: packed ? THREE.NearestFilter : THREE.LinearFilter,
        depthBuffer: false });
    }
    computeMat.uniforms.uX.value.set(-W(), W());
    computeMat.uniforms.uY.value.set(Y0, Y1());
    // render in horizontal strips: shorter draws, no GPU watchdog on slow machines
    const strips = Math.max(1, Math.ceil((tw * th * S.N * K) / 1.5e8));
    const sh = Math.ceil(th / strips);
    renderer.setRenderTarget(rt);
    rt.scissorTest = true;
    for (let s = 0; s < strips; s++) {
      rt.scissor.set(0, s * sh, tw, Math.min(sh, th - s * sh));
      renderer.render(computeScene, computeCam);
    }
    rt.scissorTest = false;
    renderer.setRenderTarget(null);

    const heat = scene.getObjectByName("heat");
    heat.scale.set(2 * W(), Y1() - Y0, 1);
    heat.position.set(0, H, (Y0 + Y1()) / 2);
    heatMat.uniforms.uP.value = rt.texture;
    heatMat.uniforms.uX.value.set(-W(), W());
    heatMat.uniforms.uY.value.set(Y0, Y1());

    const M = metrics(B);
    updateScale(M);
    updateBeamGuide();
    updateLabels(M);
    if (!lowRes) { renderTable(M); renderCut(); renderInsights(M); }
    needRender = true;
  }

  function updateScale(M) {
    const top = S.map === "gain" ? Math.ceil(10 * Math.log10(S.N)) : Math.ceil((Math.max(...M.map((m) => m.total)) + 3) / 5) * 5;
    heatMat.uniforms.uTop.value = top;
    heatMat.uniforms.uRange.value = S.range;
    heatMat.uniforms.uPt.value = S.pt;
    heatMat.uniforms.uGain.value = S.map === "gain" ? 1 : 0;
    const cb = document.getElementById("sim-colorbar");
    const unit = S.map === "gain" ? "Độ lợi mảng (dB)" : "Công suất thu (dBm)";
    const t = [top - S.range, top - S.range / 2, top].map((v) => Charts.fmtNum(v, 0));
    cb.innerHTML = `${unit}<div class="bar" style="background:linear-gradient(90deg,rgba(205,226,251,.25),${STOPS.join(",")})"></div>
      <div class="ticks"><span>≤ ${t[0]}</span><span>${t[1]}</span><span>${t[2]}</span></div>`;
  }

  function updateBeamGuide() {
    const p = selPerson(), th = angleOf(p), L = Math.hypot(W(), Y1()) * 1.2;
    const show = S.mode === "near" || S.mode === "far";
    beamLine.visible = show;
    focusSeg.visible = false;
    if (!show) return;
    const pts = [new THREE.Vector3(0, H + 0.01, 0), new THREE.Vector3(L * Math.cos(th), H + 0.01, L * Math.sin(th))];
    beamLine.geometry.setFromPoints(pts); beamLine.computeLineDistances();
    if (S.mode === "near") {
      const fi = NF.focusInterval(S.N, Math.hypot(p.x, p.y), th);
      const hi = Math.min(fi.hi, L);
      focusSeg.visible = true;
      focusSeg.scale.set(hi - fi.lo, 1, 1);
      const mid = (fi.lo + hi) / 2;
      focusSeg.position.set(mid * Math.cos(th), H + 0.02, mid * Math.sin(th));
      focusSeg.rotation.y = -th;
    }
  }

  /* ------------------------------------------------------------------ DOM: labels, table, chart */
  let lastM = [];
  function updateLabels(M) {
    lastM = M;
    M.forEach((m, i) => {
      const v = S.mode === "multi" ? `SINR ${Charts.fmtNum(m.sinr, 1)} dB` : `${Charts.fmtNum(m.p, 1)} dBm`;
      labels[i].innerHTML = `<span class="sw" style="background:${PCOL[i % PCOL.length]}"></span><b>Người ${i + 1}</b> · ${v}`;
      labels[i].classList.toggle("sel", i === S.sel && S.mode !== "single");
    });
    const f = NF.arrayFacts(S.N);
    arrLabel.textContent = `Trạm gốc · ${S.N} phần tử · ${Charts.fmtNum(f.D, 2)} m`;
  }

  function projectLabels() {
    const rect = renderer.domElement.getBoundingClientRect();
    const v = new THREE.Vector3();
    S.people.forEach((p, i) => {
      v.set(p.x, 1.88, p.y).project(camera);
      const vis = v.z < 1 && Math.abs(v.x) < 1.2 && Math.abs(v.y) < 1.2;
      labels[i].style.display = vis ? "" : "none";
      labels[i].style.left = ((v.x + 1) / 2) * rect.width + "px";
      labels[i].style.top = ((1 - v.y) / 2) * rect.height + "px";
    });
    v.set(0, H + 0.25, 0).project(camera);
    arrLabel.style.left = ((v.x + 1) / 2) * rect.width + "px";
    arrLabel.style.top = ((1 - v.y) / 2) * rect.height + "px";
    arrLabel.style.display = v.z < 1 ? "" : "none";
  }

  const f1 = (v) => Charts.fmtNum(v, 1);
  function renderTable(M) {
    const multi = S.mode === "multi";
    const head = multi
      ? `<th>Người</th><th class="num">r (m)</th><th class="num">θ (°)</th><th class="num">Tín hiệu (dBm)</th><th class="num">Nhiễu từ luồng khác (dBm)</th><th class="num">SINR (dB)</th><th class="num">bit/s/Hz</th>`
      : `<th>Người</th><th class="num">r (m)</th><th class="num">θ (°)</th><th class="num">Công suất thu (dBm)</th><th class="num">Độ lợi mảng (dB)</th><th class="num">SNR (dB)</th><th class="num" title="Echo về trạm, tiết diện phản xạ 1 m²">Echo (dBm)</th>`;
    const rows = M.map((m, i) => {
      const sw = `<span class="sw" style="background:${PCOL[i % PCOL.length]}"></span>`;
      const cells = multi
        ? `<td class="num">${f1(m.sig)}</td><td class="num">${isFinite(m.intf) ? f1(m.intf) : "—"}</td><td class="num"><b>${f1(m.sinr)}</b></td><td class="num">${Charts.fmtNum(m.rate, 2)}</td>`
        : `<td class="num"><b>${f1(m.p)}</b></td><td class="num">${f1(m.gain)}</td><td class="num">${f1(m.snr)}</td><td class="num">${f1(m.echo)}</td>`;
      return `<tr data-i="${i}" class="${i === S.sel && S.mode !== "single" ? "sel" : ""}"><td>${sw}Người ${i + 1}</td><td class="num">${Charts.fmtNum(m.r, 2)}</td><td class="num">${f1(m.th)}</td>${cells}</tr>`;
    }).join("");
    const box = document.getElementById("sim-table");
    box.innerHTML = `<div class="tscroll"><table class="dt"><thead><tr>${head}</tr></thead><tbody>${rows}</tbody></table></div>
      <p class="hint">Công suất phát ${S.pt} dBm${multi ? `, chia đều cho ${S.people.length} luồng` : ""}. Tạp âm ${f1(NF.NOISE_DBM)} dBm (100 MHz).
      ${multi ? "" : "Độ lợi mảng so với một anten phát cùng công suất."} Bấm vào một dòng để chọn người.</p>`;
    box.querySelectorAll("tbody tr").forEach((tr) => tr.addEventListener("click", () => select(+tr.dataset.i)));
    document.getElementById("sim-table-title").textContent = multi ? "Từng người nhận được gì (nhiều luồng đồng thời)" : "Từng người nhận được gì";
  }

  function renderCut() {
    const p = selPerson(), th = angleOf(p), r0 = Math.hypot(p.x, p.y), X = xs();
    const rMax = Math.hypot(W(), Y1()) * 1.02, n = 420;
    const gain = S.map === "gain";
    const val = (rel, r) => (gain ? NF.db10(rel / NF.singleRef(r)) : S.pt + NF.db10(rel));
    const rs = Array.from({ length: n }, (_, i) => 0.5 + (i / (n - 1)) * (rMax - 0.5));
    const series = [];
    let shades = [];
    if (S.mode !== "multi") {
      const wN = NF.matched(NF.steerNear(X, p.x, p.y)), wF = NF.matched(NF.steerFar(X, th)), w1 = NF.singleElement(S.N);
      const mk = (w) => rs.map((r) => ({ x: r, y: val(NF.powerRel(X, w, r * Math.cos(th), r * Math.sin(th)), r) }));
      series.push({ name: "Hội tụ trường gần (tại người được chọn)", color: "#2a78d6", data: mk(wN), width: S.mode === "near" ? 2.6 : 1.6 });
      series.push({ name: "Búp trường xa (cùng hướng)", color: "#52514e", dash: "6 4", data: mk(wF), width: S.mode === "far" ? 2.6 : 1.6 });
      series.push({ name: "Một anten", color: "#a3a29d", dash: "2 3", data: mk(w1), width: S.mode === "single" ? 2.6 : 1.6 });
      const fi = NF.focusInterval(S.N, r0, th);
      shades = [{ x0: fi.lo, x1: Math.min(fi.hi, rMax), color: "#2a78d6", opacity: 0.1 }];
    } else {
      const B = beams();
      B.W.forEach((w, k) => series.push({ name: `Luồng cho Người ${k + 1}`, color: PCOL[k % PCOL.length], data:
        rs.map((r) => ({ x: r, y: val(NF.powerRel(X, w, r * Math.cos(th), r * Math.sin(th)) * B.share, r) })) }));
    }
    const ally = series.flatMap((s) => s.data.map((d) => d.y)).filter(isFinite);
    const ymax = Math.ceil((Math.max(...ally) + 3) / 5) * 5;
    const ymin = gain ? Math.min(-10, ymax - 50) : ymax - 70;
    // people on (or near) this direction: |du| < 1/N
    const pts = [];
    S.people.forEach((q, i) => {
      if (Math.abs(Math.cos(angleOf(q)) - Math.cos(th)) < 1 / S.N || i === S.sel) {
        const r = Math.hypot(q.x, q.y);
        const m = lastM[i];
        const yv = S.mode === "multi" ? (gain ? null : m.sig) : gain ? m.gain : m.p;
        pts.push({ x: r, y: yv, color: PCOL[i % PCOL.length], label: `${i + 1}` });
      }
    });
    Charts.line(document.getElementById("sim-cut"), {
      height: 300, x: { label: "Khoảng cách r dọc hướng θ (m)", min: 0.5, max: rMax, tipFmt: (v) => Charts.fmtNum(v, 2) },
      y: { label: gain ? "Độ lợi mảng (dB)" : "Công suất thu (dBm)", min: ymin, max: ymax, tipFmt: (v) => Charts.fmtNum(v, 1) },
      series, shades, points: pts.filter((q) => q.y != null),
      extraLegend: S.mode !== "multi" ? [{ name: "Vùng hội tụ dự đoán (−6 dB)", color: "#2a78d6", kind: "band" }] : [],
    });
    document.getElementById("sim-cut-title").textContent = `Dọc theo hướng của Người ${S.sel + 1} (θ = ${f1(th / D2R)}°)`;
    document.getElementById("sim-cut-note").textContent = S.mode === "multi"
      ? "Mỗi đường là công suất của một luồng dọc hướng này. Luồng của người khác chạm vào người được chọn chính là nhiễu."
      : "Một anten và búp trường xa: công suất chỉ giảm dần theo 1/r² (−6 dB mỗi lần gấp đôi khoảng cách). Búp hội tụ: công suất đạt đỉnh trong vùng hội tụ, sụt nhanh cả phía trước và phía sau.";
  }

  function renderInsights(M) {
    const out = [], p = selPerson(), r0 = Math.hypot(p.x, p.y), th = angleOf(p), f = NF.arrayFacts(S.N), X = xs();
    const sameDir = (q) => Math.abs(Math.cos(angleOf(q)) - Math.cos(th)) < 1 / S.N;
    out.push(`Mảng dài ${Charts.fmtNum(f.D, 2)} m, khoảng cách Rayleigh 2D²/λ = ${Charts.fmtNum(f.rayleigh, 0)} m: ${
      f.rayleigh > Math.hypot(W(), Y1()) ? "mọi điểm trong khung đều ở <b>trường gần</b>." : "phần xa của khung đã ra khỏi trường gần."}`);
    if (S.mode === "near" || S.mode === "far") {
      const fi = NF.focusInterval(S.N, r0, th);
      const wF = NF.matched(NF.steerFar(X, th)), wN = NF.matched(NF.steerNear(X, p.x, p.y));
      if (S.mode === "near") out.push(`Búp hội tụ vào Người ${S.sel + 1} (${Charts.fmtNum(r0, 1)} m). Vùng hội tụ dự đoán: từ ${Charts.fmtNum(fi.lo, 1)} m đến ${
        isFinite(fi.hi) ? Charts.fmtNum(fi.hi, 1) + " m" : "vô cùng (không hội tụ được theo khoảng cách)"}.`);
      S.people.forEach((q, i) => {
        if (i === S.sel) return;
        const m = M[i];
        const pN = S.pt + NF.db10(NF.powerRel(X, wN, q.x, q.y)), pF = S.pt + NF.db10(NF.powerRel(X, wF, q.x, q.y));
        const dir = sameDir(q) ? "cùng hướng" : "khác hướng";
        if (S.mode === "near") {
          const d = pN - pF;
          out.push(`Người ${i + 1} (${dir}, ${Charts.fmtNum(m.r, 1)} m): nhận ${f1(pN)} dBm, ${d < -0.5 ? `<b>yếu hơn ${f1(-d)} dB</b>` : d > 0.5 ? `<b>mạnh hơn ${f1(d)} dB</b>` : "gần như bằng"} so với khi dùng búp trường xa (${f1(pF)} dBm).`);
        } else {
          out.push(`Người ${i + 1} (${dir}, ${Charts.fmtNum(m.r, 1)} m): ${f1(pF)} dBm. ${sameDir(q) ? "Búp trường xa chiếu cả tia nên người này cũng bị chiếu." : ""}`);
        }
      });
    } else if (S.mode === "single") {
      out.push("Một anten phát đều mọi hướng: không có độ lợi mảng. Công suất thu giảm 6 dB mỗi lần khoảng cách tăng gấp đôi và không thể tập trung vào ai.");
    } else {
      const worst = M.reduce((a, m, i) => (m.sinr < M[a].sinr ? i : a), 0);
      out.push(`SINR thấp nhất: Người ${worst + 1}, ${f1(M[worst].sinr)} dB. Tổng ${Charts.fmtNum(M.reduce((a, m) => a + m.rate, 0), 1)} bit/s/Hz.`);
      if (S.model === "far") out.push("Búp tính theo mô hình sóng phẳng chỉ phân biệt được hướng, nên những người cùng hướng nhận luồng của nhau và nhiễu rất lớn.");
      else out.push("Búp tính theo mô hình sóng cầu phân biệt được cả khoảng cách: những người cùng hướng vẫn có luồng riêng. Đây là đa truy nhập theo khoảng cách, chỉ có ở trường gần.");
      if (S.prec === "zf") out.push("ZF triệt nhiễu theo mô hình đã chọn. Nếu mô hình sai (sóng phẳng ở trường gần), nhiễu vẫn còn.");
    }
    out.push(`Echo (dBm) là công suất phản xạ về trạm từ một vật có tiết diện 1 m², thu bằng cùng búp. Nó giảm theo 1/r⁴ nhưng được hưởng độ lợi mảng hai lần (phát và thu).`);
    document.getElementById("sim-insights").innerHTML = out.map((s) => `<li>${s}</li>`).join("");
  }

  /* ------------------------------------------------------------------ interaction */
  function select(i) {
    if (i === S.sel) return;
    S.sel = i; placePeople(); needCompute = true;
  }

  function bindDrag() {
    const ray = new THREE.Raycaster(), ndc = new THREE.Vector2();
    const plane = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0), hit = new THREE.Vector3();
    let drag = -1, down = null, moved = false;
    const setNdc = (e) => { const r = renderer.domElement.getBoundingClientRect(); ndc.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1); };
    renderer.domElement.addEventListener("pointerdown", (e) => {
      if (e.button !== 0) return;
      setNdc(e); ray.setFromCamera(ndc, camera);
      const objs = ray.intersectObjects(personObjs, true);
      if (objs.length) {
        drag = objs[0].object.userData.idx; down = [e.clientX, e.clientY]; moved = false;
        controls.enabled = false; renderer.domElement.setPointerCapture(e.pointerId);
      }
    });
    renderer.domElement.addEventListener("pointermove", (e) => {
      if (drag < 0) {   // hover cursor
        setNdc(e); ray.setFromCamera(ndc, camera);
        renderer.domElement.style.cursor = ray.intersectObjects(personObjs, true).length ? "grab" : "";
        return;
      }
      if (Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 3) moved = true;
      if (!moved) return;
      setNdc(e); ray.setFromCamera(ndc, camera);
      if (ray.ray.intersectPlane(plane, hit)) {
        const p = S.people[drag];
        p.x = Math.max(-W() + 0.2, Math.min(W() - 0.2, hit.x));
        p.y = Math.max(0.6, Math.min(Y1() - 0.2, hit.z));
        placePeople(); lowRes = true; needCompute = true;
      }
    });
    const up = (e) => {
      if (drag < 0) return;
      const i = drag; drag = -1; controls.enabled = true;
      try { renderer.domElement.releasePointerCapture(e.pointerId); } catch (_) { /* ignore */ }
      if (!moved) select(i);
      lowRes = false; needCompute = true;
    };
    renderer.domElement.addEventListener("pointerup", up);
    renderer.domElement.addEventListener("pointercancel", up);
  }

  function seg(id, key, after) {
    const box = document.getElementById(id);
    box.querySelectorAll("button").forEach((b) => b.addEventListener("click", () => {
      const v = isNaN(+b.dataset.v) ? b.dataset.v : +b.dataset.v;
      S[key] = v; syncUI(); if (after) after(); needCompute = true;
    }));
  }

  function syncUI() {
    const on = (id, v) => document.querySelectorAll(`#${id} button`).forEach((b) => b.classList.toggle("on", String(b.dataset.v) === String(v)));
    on("sim-mode", S.mode); on("sim-prec", S.prec); on("sim-model", S.model); on("sim-N", S.N); on("sim-map", S.map);
    document.getElementById("sim-multi-ctl").hidden = S.mode !== "multi";
    document.getElementById("sim-range").value = S.range; document.getElementById("sim-range-val").textContent = S.range + " dB";
    document.getElementById("sim-pt").value = S.pt; document.getElementById("sim-pt-val").textContent = S.pt + " dBm";
    document.getElementById("sim-ext").value = S.ext; document.getElementById("sim-ext-val").textContent = S.ext + " m";
    const f = NF.arrayFacts(S.N);
    document.getElementById("sim-N-val").textContent = `D = ${Charts.fmtNum(f.D, 2)} m`;
    document.getElementById("sim-array-facts").textContent =
      `Rayleigh 2D²/λ = ${Charts.fmtNum(f.rayleigh, 0)} m · ô góc 2/N = ${Charts.fmtNum(f.cellU, 4)} (≈ ${Charts.fmtNum(Math.asin(f.cellU) / D2R, 2)}° ở pháp tuyến)`;
    document.getElementById("sim-del").disabled = S.people.length <= 1;
    document.getElementById("sim-add").disabled = S.people.length >= MAXK;
    placePeople();
  }

  function applyPreset(key) {
    const p = PRESETS[key];
    Object.assign(S, { preset: key, N: p.N, mode: p.mode, ext: p.ext, sel: p.sel, prec: p.prec || "mrt", model: p.model || "near",
      people: p.people.map((q) => ({ x: q.x, y: q.y })) });
    document.getElementById("sim-preset").value = key;
    document.getElementById("sim-preset-note").textContent = p.note;
    buildArray(); buildPeople(); syncUI(); setCamera(false); topView = false;
    needCompute = true;
  }

  function bindUI() {
    const sel = document.getElementById("sim-preset");
    sel.innerHTML = Object.entries(PRESETS).map(([k, p]) => `<option value="${k}">${p.name}</option>`).join("");
    sel.addEventListener("change", () => applyPreset(sel.value));
    seg("sim-mode", "mode", placePeople);
    seg("sim-prec", "prec"); seg("sim-model", "model");
    seg("sim-N", "N", buildArray);
    seg("sim-map", "map");
    const slider = (id, key, unit, after) => {
      const e = document.getElementById(id);
      e.addEventListener("input", () => { S[key] = +e.value; document.getElementById(id + "-val").textContent = e.value + unit; if (after) after(); else needCompute = true; });
    };
    slider("sim-range", "range", " dB", () => { heatMat.uniforms.uRange.value = S.range; needCompute = true; });
    slider("sim-pt", "pt", " dBm");
    slider("sim-ext", "ext", " m", () => {
      S.people.forEach((p) => { p.x = Math.max(-W() + 0.2, Math.min(W() - 0.2, p.x)); p.y = Math.max(0.6, Math.min(Y1() - 0.2, p.y)); });
      placePeople(); lowRes = true; needCompute = true; clearTimeout(slider._t);
      slider._t = setTimeout(() => { lowRes = false; needCompute = true; setCamera(topView); }, 250);
    });
    document.getElementById("sim-add").addEventListener("click", () => {
      if (S.people.length >= MAXK) return;
      const k = S.people.length;
      S.people.push(pol(Math.min(4 + 2.5 * k, Y1() * 0.8), 70 + ((k * 23) % 50)));
      buildPeople(); syncUI(); needCompute = true;
    });
    document.getElementById("sim-del").addEventListener("click", () => {
      if (S.people.length <= 1) return;
      S.people.pop(); S.sel = Math.min(S.sel, S.people.length - 1);
      buildPeople(); syncUI(); needCompute = true;
    });
    document.getElementById("sim-top").addEventListener("click", () => {
      topView = !topView; setCamera(topView);
      document.getElementById("sim-top").textContent = topView ? "Nhìn nghiêng" : "Nhìn từ trên";
    });
  }

  function resize() {
    if (!renderer || !view.clientWidth) return;
    renderer.setSize(view.clientWidth, view.clientHeight);
    camera.aspect = view.clientWidth / view.clientHeight; camera.updateProjectionMatrix();
    needRender = true;
  }

  function loop() {
    requestAnimationFrame(loop);
    if (!view.offsetParent) return;          // section hidden
    if (renderer.domElement.width === 0 || renderer.domElement.clientWidth !== view.clientWidth) resize();
    if (needCompute) {
      needCompute = false;
      const busy = document.getElementById("sim-busy");
      busy.hidden = lowRes;
      try { compute(); } finally { setTimeout(() => (busy.hidden = true), 0); }
    }
    if (needRender) { needRender = false; renderer.render(scene, camera); projectLabels(); }
  }

  window.Sim3D = { init: () => { if (!started) init(); else resize(); }, PRESETS, S };
})();
