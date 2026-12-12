// Explainer page: the interactive mask, the result charts, and the clips.
// Numbers come from data.js (explainer/build_data.py); the hero masks are computed here
// with the FlashMask bounds the authors' harness uses (LTS, LTE, UTS, UTE per key).
(function () {
  "use strict";
  const NS = "http://www.w3.org/2000/svg";
  const D = window.REPRO;
  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
  const COLOR = { flashmask: css("--flashmask"), flex: css("--flex"), magi: css("--magi"), flashmask3: css("--flashmask3") };
  const METHODS = ["flashmask", "flex", "magi", "flashmask3"];
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  function el(tag, attrs, parent) {
    const e = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs || {})) e.setAttribute(k, v);
    if (parent) parent.appendChild(e);
    return e;
  }
  function text(parent, x, y, s, attrs) {
    const t = el("text", Object.assign({ x, y }, attrs || {}), parent);
    t.textContent = s;
    return t;
  }
  const pct = (x) => (x >= 0 ? "+" : "") + (100 * x).toFixed(1) + "%";

  // ------------------------------------------------------------------ hero mask
  const S = 24;
  const MASKS = {
    causal_document: () => {            // documents of 9, 8, 7 tokens; LTS = end of the key's document
      const docs = [9, 8, 7], lts = [];
      let end = 0;
      for (const d of docs) { end += d; for (let i = 0; i < d; i++) lts.push(end); }
      return { causal: true, lts, note: "Causal inside each document. LTS is the end of the key's document: rows from there down are another document." };
    },
    document: () => {
      const docs = [9, 8, 7], lts = [], ute = [];
      let start = 0;
      for (const d of docs) { for (let i = 0; i < d; i++) { lts.push(start + d); ute.push(start); } start += d; }
      return { causal: false, lts, ute, note: "Bidirectional inside each document: LTS hides the documents below, UTE the ones above." };
    },
    sliding_window: () => {
      const w = 6, lts = [];
      for (let j = 0; j < S; j++) lts.push(Math.min(j + w, S));
      return { causal: true, lts, note: "Causal with a window of 6: key j is hidden from row j + 6 on." };
    },
    prefix_lm: () => {
      const p = 8, lts = [], ute = [];
      for (let j = 0; j < S; j++) { lts.push(S); ute.push(j < p ? 0 : j); }
      return { causal: false, lts, ute, note: "Every row sees the 8-token prefix; after it, attention is causal, so UTE hides the rows above the key." };
    },
  };
  function allowed(m, i, j) {
    const lte = m.lte ? m.lte[j] : S;
    if (i >= m.lts[j] && i < lte) return false;
    if (m.causal) return j <= i;
    if (m.ute && i < m.ute[j]) return false;
    return true;
  }
  (function hero() {
    const svg = document.getElementById("mask-svg");
    const cell = 20, pad = 34, size = S * cell;
    svg.setAttribute("viewBox", `0 0 ${size + pad + 2} ${size + pad + 2}`);
    svg.setAttribute("tabindex", "0");
    text(svg, pad + size / 2, 12, "keys", { "text-anchor": "middle" });
    const ql = text(svg, 12, pad + size / 2, "queries", { "text-anchor": "middle" });
    ql.setAttribute("transform", `rotate(-90 12 ${pad + size / 2})`);
    const cells = [];
    for (let i = 0; i < S; i++) for (let j = 0; j < S; j++) {
      cells.push(el("rect", { class: "cell", x: pad + j * cell + 1, y: pad + i * cell + 1, width: cell - 2, height: cell - 2, rx: 2 }, svg));
    }
    const colBox = el("rect", { x: 0, y: pad - 3, width: cell, height: size + 6, fill: "none", stroke: css("--lt"), "stroke-width": 2, rx: 3, opacity: 0 }, svg);
    let mask = MASKS.causal_document(), col = 4;

    function draw() {
      for (let i = 0; i < S; i++) for (let j = 0; j < S; j++) {
        const c = cells[i * S + j], ok = allowed(mask, i, j);
        let fill = ok ? css("--attend") : css("--masked");
        if (!ok && j === col) {
          const lte = mask.lte ? mask.lte[j] : S;
          fill = i >= mask.lts[j] && i < lte ? css("--lt") : css("--ut");
        }
        c.setAttribute("fill", fill);
        c.setAttribute("opacity", j === col || ok ? 1 : 0.55);
      }
      colBox.setAttribute("x", pad + col * cell);
      colBox.setAttribute("opacity", 1);
      document.querySelector("#mask-col strong").textContent = String(col);
      const lte = mask.lte ? mask.lte[col] : S;
      const rows = [
        ["LTS", mask.lts[col], "lt", "first hidden row below the diagonal"],
        ["LTE", mask.lte ? lte : `${S} (end)`, "lt", "rows hidden below end here"],
        ["UTS", mask.ute ? 0 : "unused", "ut", "first hidden row above"],
        ["UTE", mask.ute ? mask.ute[col] : (mask.causal ? "causal" : "unused"), "ut", "rows above this are hidden"],
      ];
      const dl = document.getElementById("mask-bounds");
      dl.innerHTML = "";
      for (const [k, v, cls] of rows) {
        const dt = document.createElement("dt"); dt.textContent = k; dt.className = cls;
        const dd = document.createElement("dd"); dd.textContent = String(v);
        dl.append(dt, dd);
      }
      let hidden = 0;
      for (let i = 0; i < S; i++) if (!allowed(mask, i, col)) hidden++;
      document.getElementById("mask-summary").textContent =
        `${mask.note} Key ${col} is hidden from ${hidden} of ${S} rows; the whole ${S} x ${S} mask is ${S} values per bound.`;
    }
    function pick(evt) {
      const pt = svg.createSVGPoint(); pt.x = evt.clientX; pt.y = evt.clientY;
      const p = pt.matrixTransform(svg.getScreenCTM().inverse());
      const j = Math.floor((p.x - pad) / cell);
      if (j >= 0 && j < S && j !== col) { col = j; draw(); }
    }
    svg.addEventListener("pointermove", pick);
    svg.addEventListener("pointerdown", pick);
    svg.addEventListener("keydown", (e) => {
      if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
        col = Math.max(0, Math.min(S - 1, col + (e.key === "ArrowRight" ? 1 : -1)));
        draw(); e.preventDefault();
      }
    });
    document.querySelectorAll(".mask-controls button").forEach((b) => b.addEventListener("click", () => {
      document.querySelectorAll(".mask-controls button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
      mask = MASKS[b.dataset.mask](); draw();
    }));
    draw();
  })();

  // ------------------------------------------------------------------ clips
  document.querySelectorAll("figure.clip video").forEach((v) => {
    v.removeAttribute("controls");
    const wrap = document.createElement("div");
    wrap.className = "clip-wrap";
    v.parentNode.insertBefore(wrap, v);
    wrap.appendChild(v);
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "clip-btn";
    wrap.appendChild(btn);
    const sync = () => {
      const playing = !v.paused;
      btn.textContent = playing ? "Pause" : "Play";
      btn.setAttribute("aria-label", (playing ? "Pause" : "Play") + " the animation");
      wrap.classList.toggle("is-paused", !playing);
    };
    const toggle = () => {
      if (v.paused) { v.dataset.user = "play"; v.play().catch(() => {}); }
      else { v.dataset.user = "pause"; v.pause(); }
    };
    btn.addEventListener("click", (e) => { e.stopPropagation(); toggle(); });
    v.addEventListener("click", toggle);
    v.addEventListener("play", sync);
    v.addEventListener("pause", sync);
    sync();
    if (!reduce && "IntersectionObserver" in window) {
      new IntersectionObserver((entries) => entries.forEach((e) => {
        if (e.isIntersecting) { if (v.dataset.user !== "pause") v.play().catch(() => {}); }
        else v.pause();
      }), { threshold: 0.5 }).observe(v);
    }
  });

  // Math: KaTeX renders \( \) and \[ \] once its deferred scripts have run.
  document.addEventListener("DOMContentLoaded", () => {
    if (window.renderMathInElement) {
      window.renderMathInElement(document.body, {
        delimiters: [{ left: "\\[", right: "\\]", display: true }, { left: "\\(", right: "\\)", display: false }],
        throwOnError: false,
      });
    }
  });


  // Verdict in brief, under the hero.
  (function strip() {
    document.getElementById("vs-word").textContent = D.formVerdict;
    document.getElementById("vs-form").textContent =
      `Claim-list check: ${D.card.clear} of ${D.card.n} settings (added after measurement). Pre-registered overall: ${D.overall}`;
    const pct = (x) => (x >= 0 ? "+" : "") + (x * 100).toFixed(1) + "%";
    const stats = D.gains.map((g) => [`Gain over ${g.name}`, pct(g.ours), `paper ${pct(g.paper)}, ${g.verdict}`]);
    stats.push(["Table 7, forward vs FlashMask", `${D.verdicts.table7Matches ?? "-"} of 15`, `cells within 0.10, ${D.verdicts.table7}`]);
    document.getElementById("vs-stats").innerHTML = stats.map(([k, v, n]) =>
      `<div><dt>${k}</dt><dd>${v}</dd><dd class="vs-note">${n}</dd></div>`).join("");
  })();


  if (!D || !D.measured) {
    document.getElementById("results-intro").textContent = "The H100 runs have not been committed yet.";
    return;
  }

  // ------------------------------------------------------------------ tooltip helper
  function tooltip(container) {
    const tip = document.createElement("div");
    tip.className = "tip";
    container.appendChild(tip);
    return {
      show(html, x, y) { tip.innerHTML = html; tip.style.left = x + "px"; tip.style.top = y + "px"; tip.classList.add("on"); },
      hide() { tip.classList.remove("on"); },
    };
  }
  function hoverable(svg, mark, tip, html) {
    const target = mark;
    const show = () => {
      const r = target.getBoundingClientRect(), c = svg.parentNode.getBoundingClientRect();
      tip.show(html, r.left - c.left + r.width / 2, r.top - c.top);
    };
    target.addEventListener("pointerenter", show);
    target.addEventListener("pointerleave", () => tip.hide());
    target.addEventListener("focus", show);
    target.addEventListener("blur", () => tip.hide());
    target.setAttribute("tabindex", "0");
  }
  function legend(id, items, ring) {
    const box = document.getElementById(id);
    for (const [name, color] of items) {
      const s = document.createElement("span"); s.textContent = name; s.style.setProperty("--c", color); box.appendChild(s);
    }
    if (ring) { const s = document.createElement("span"); s.className = "ring"; s.textContent = "paper"; box.appendChild(s); }
  }

  // ------------------------------------------------------------------ verdict
  (function verdict() {
    const v = document.getElementById("verdict");
    const add = (html) => { const p = document.createElement("p"); p.innerHTML = html; v.appendChild(p); };
    add(`On the hackathon form: <span class="word">${D.formVerdict}</span>. It is judged on the claim list's claim for this paper: in Table 6, FlashMask-3 leads FlexAttention and MagiAttention by more than the summed std in ${D.card.clear} of ${D.card.n} Sliding Window, Causal Document and Document settings. That check was added after the measurements.`);
    add(`Pre-registered overall: <span class="word">${D.overall}</span>, the weakest of the claims below, by rules committed before the first measurement.`);
    for (const g of D.gains) {
      add(g.ours == null
        ? `Over ${g.name}: <span class="word">${g.verdict}</span> (${g.cells} cells measured).`
        : `Over ${g.name}: ${pct(g.ours)} against the paper's ${pct(g.paper)}, <span class="word">${g.verdict}</span>.`);
    }
    add(`Table 6, ratio to FA3: ${D.verdicts.table6Matches ?? "-"} of 15 cells within 0.07 of the paper, <span class="word">${D.verdicts.table6}</span>.`);
    add(`Table 7, forward ratio to FlashMask: ${D.verdicts.table7Matches ?? "-"} of 15 within 0.10, <span class="word">${D.verdicts.table7}</span>.`);
    document.getElementById("results-intro").textContent =
      "One H100 80GB per method on Modal, head dimension 128, 32 heads, bf16, batch 128K / S, the authors' harnesses, " +
      "10 warm-up and 50 timed iterations each, the mean over the five document samples of each length. " +
      "The verdict rules were committed before the first measurement.";
  })();

  // ------------------------------------------------------------------ gain chart
  (function gains() {
    const box = document.getElementById("gain-chart");
    const W = 900, L = 150, R = 220, rowH = 56, H = 50 + D.gains.length * rowH;
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "FlashMask-3 geometric-mean throughput gain over each baseline, measured and published" }, box);
    const tip = tooltip(box);
    const maxV = Math.max(1.5, ...D.gains.flatMap((g) => [g.oursMax ?? 0, g.paperMax]));
    const x = (v) => L + (v / maxV) * (W - L - R);
    for (let v = 0; v <= maxV + 1e-9; v += 0.25) {
      el("line", { class: "grid", x1: x(v), x2: x(v), y1: 8, y2: H - 32 }, svg);
      text(svg, x(v), H - 12, `${Math.round(v * 100)}%`, { "text-anchor": "middle" });
    }
    D.gains.forEach((g, i) => {
      const y = 30 + i * rowH, c = COLOR[g.baseline];
      text(svg, L - 14, y + 5, `over ${g.name}`, { "text-anchor": "end", class: "label" });
      if (g.ours == null) { text(svg, L, y + 5, `not measured yet (${g.cells})`); return; }
      el("rect", { x: x(g.oursMin), y: y - 2, width: Math.max(2, x(g.oursMax) - x(g.oursMin)), height: 4, rx: 2, fill: c, opacity: 0.55 }, svg);
      el("circle", { cx: x(g.paper), cy: y, r: 9, fill: "none", stroke: css("--ink"), "stroke-width": 2 }, svg);
      const dot = el("circle", { cx: x(g.ours), cy: y, r: 7, fill: c, stroke: css("--bg"), "stroke-width": 2 }, svg);
      text(svg, W - R + 16, y + 5, `${pct(g.ours)} (paper ${pct(g.paper)})`, { class: "label" });
      hoverable(svg, dot, tip, `FlashMask-3 over ${g.name}<br>ours ${pct(g.ours)}, range ${pct(g.oursMin)} to ${pct(g.oursMax)}<br>paper ${pct(g.paper)}, range ${pct(g.paperMin)} to ${pct(g.paperMax)}`);
    });
  })();
  legend("gain-legend", D.gains.map((g) => [`over ${g.name}`, COLOR[g.baseline]]), true);

  // ------------------------------------------------------------------ per-mask chart
  legend("mask-legend", METHODS.map((m) => [D.names[m], COLOR[m]]), true);
  (function maskChart() {
    const box = document.getElementById("mask-chart");
    const filter = document.querySelector("#results .filter");
    const tip = tooltip(box);
    let seq = D.seqs[D.seqs.length - 1];
    D.seqs.forEach((s) => {
      const b = document.createElement("button");
      b.type = "button"; b.textContent = s; b.setAttribute("aria-pressed", String(s === seq));
      b.addEventListener("click", () => { seq = s; filter.querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", String(x === b))); draw(); });
      filter.appendChild(b);
    });
    function draw() {
      box.querySelectorAll("svg").forEach((s) => s.remove());
      const rows = D.fig5.filter((r) => r.seq === seq);
      const W = 900, L = 190, R = 40, barH = 7, gap = 2, groupH = METHODS.length * (barH + gap) + 16, H = 58 + rows.length * groupH;
      const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `Forward plus backward TFLOPs/s per mask at ${seq} tokens for four methods, measured and published` });
      box.insertBefore(svg, box.firstChild);
      const maxV = 700, x = (v) => L + (v / maxV) * (W - L - R);
      for (let v = 0; v <= maxV; v += 100) {
        el("line", { class: "grid", x1: x(v), x2: x(v), y1: 4, y2: H - 48 }, svg);
        text(svg, x(v), H - 30, String(v), { "text-anchor": "middle" });
      }
      text(svg, (L + W - R) / 2, H - 6, "forward + backward TFLOPs/s", { "text-anchor": "middle" });
      rows.forEach((r, gi) => {
        const y0 = 8 + gi * groupH;
        text(svg, L - 12, y0 + groupH / 2 - 4, r.mask.replace(" Mask", ""), { "text-anchor": "end", class: "label" });
        METHODS.forEach((m, k) => {
          const y = y0 + k * (barH + gap), v = r[m].ours, p = r[m].paper;
          if (v != null) {
            const bar = el("rect", { x: x(0), y, width: Math.max(1, x(v) - x(0)), height: barH, rx: 2, fill: COLOR[m] }, svg);
            hoverable(svg, bar, tip, `${D.names[m]}, ${r.mask}, ${seq}<br>ours ${v.toFixed(0)} TFLOPs/s<br>paper ${p != null ? p.toFixed(0) : "-"}`);
          }
          if (p != null) el("circle", { cx: x(p), cy: y + barH / 2, r: 4, fill: "none", stroke: css("--ink"), "stroke-width": 1.5, "pointer-events": "none" }, svg);
        });
      });
    }
    draw();
    // Table view.
    const t = document.createElement("table");
    t.innerHTML = "<thead><tr><th>Seq</th><th>Mask</th>" + METHODS.map((m) => `<th>${D.names[m]} ours / paper</th>`).join("") + "</tr></thead>";
    const tb = document.createElement("tbody");
    for (const r of D.fig5) {
      tb.insertAdjacentHTML("beforeend", `<tr><td>${r.seq}</td><td>${r.mask}</td>` + METHODS.map((m) =>
        `<td>${r[m].ours != null ? r[m].ours.toFixed(0) : "-"} / ${r[m].paper != null ? r[m].paper.toFixed(0) : "-"}</td>`).join("") + "</tr>");
    }
    t.appendChild(tb);
    document.getElementById("mask-table").appendChild(t);
  })();

  // ------------------------------------------------------------------ ratio charts (Tables 6 and 7)
  function ratioChart(boxId, tableId, rows, maxV, aria, label) {
    const box = document.getElementById(boxId);
    const tip = tooltip(box);
    const W = 900, L = 230, R = 40, rowH = 22, H = 40 + rows.length * rowH;
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": aria }, box);
    const x = (v) => L + (v / maxV) * (W - L - R);
    for (let v = 0; v <= maxV + 1e-9; v += 0.25) {
      el("line", { class: v === 1 ? "ref" : "grid", x1: x(v), x2: x(v), y1: 4, y2: H - 30 }, svg);
      text(svg, x(v), H - 12, v.toFixed(2), { "text-anchor": "middle" });
    }
    rows.forEach((r, i) => {
      const y = 14 + i * rowH;
      text(svg, L - 12, y + 4, `${r.seq}  ${r.mask.replace(" Mask", "")}`, { "text-anchor": "end", class: "label" });
      el("circle", { cx: x(r.paper), cy: y, r: 6, fill: "none", stroke: css("--ink"), "stroke-width": 1.5 }, svg);
      if (r.ours != null) {
        const dot = el("circle", { cx: x(r.ours), cy: y, r: 5, fill: COLOR.flashmask3, stroke: css("--bg"), "stroke-width": 2 }, svg);
        hoverable(svg, dot, tip, `${r.seq}, ${r.mask}<br>${label}: ours ${r.ours.toFixed(2)}, paper ${r.paper.toFixed(2)}`);
      }
    });
    const t = document.createElement("table");
    t.innerHTML = `<thead><tr><th>Seq</th><th>Mask</th><th>Paper</th><th>Ours</th></tr></thead><tbody>` +
      rows.map((r) => `<tr><td>${r.seq}</td><td>${r.mask}</td><td>${r.paper.toFixed(2)}</td><td>${r.ours != null ? r.ours.toFixed(2) : "-"}</td></tr>`).join("") + "</tbody>";
    document.getElementById(tableId).appendChild(t);
  }
  ratioChart("t6-chart", "t6-table", D.table6, 1.25,
    "FlashMask-3 throughput divided by FlashAttention-3 throughput on five masks, measured and published", "FlashMask-3 / FA3");
  ratioChart("t7-chart", "t7-table", D.table7, 1.0,
    "FlashMask forward throughput divided by FlashMask-3 forward throughput, measured and published", "FlashMask / FlashMask-3");
})();
