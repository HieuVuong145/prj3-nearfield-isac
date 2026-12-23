/* Navigation between sections; the 3D scene is created the first time its section is shown. */
(function () {
  "use strict";
  const nav = document.getElementById("nav");
  function show(sec) {
    nav.querySelectorAll("button").forEach((b) => b.classList.toggle("on", b.dataset.sec === sec));
    document.querySelectorAll(".sec").forEach((s) => s.classList.toggle("on", s.id === "sec-" + sec));
    if (location.hash.split("?")[0] !== "#" + sec) history.replaceState(null, "", "#" + sec);
    window.scrollTo(0, 0);
    if (sec === "sim") Sim3D.init();
    Sections.show(sec);
  }
  nav.addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) show(b.dataset.sec); });
  document.querySelectorAll("[data-go]").forEach((a) => a.addEventListener("click", () => show(a.dataset.go)));
  if (!window.NF_DATA) {
    document.getElementById("ov-export").textContent = "Không tìm thấy data/nf_data.js. Chạy: python -m web.export_data";
  }
  Sections.init();
  const start = (location.hash || "#overview").slice(1).split("?")[0];
  show(["overview", "sim", "estimate", "results", "theory"].includes(start) ? start : "overview");
})();
