// Small dependency-free SVG charts.
(function () {
  const NS = "http://www.w3.org/2000/svg";
  const COLORS = { m1: "#c3d3d4", m2: "#9ccbc7", m3: "#2f8f8b", m4: "#6f8fb0", pos: "#2f8f8b", neg: "#c98f73", tie: "#a9b9ba" };

  function el(name, attrs, text) {
    const e = document.createElementNS(NS, name);
    for (const k in attrs || {}) e.setAttribute(k, attrs[k]);
    if (text != null) e.textContent = text;
    return e;
  }
  function svg(w, h) {
    const s = el("svg", { viewBox: `0 0 ${w} ${h}`, class: "chart", role: "img" });
    return s;
  }
  function niceMax(v) { return Math.ceil(v / 10) * 10; }

  // Horizontal grouped bars: one row per language, one thin bar per series.
  function barRows(host, rows, series) {
    host.innerHTML = "";
    const W = 980, labelW = 96, padR = 54, top = 8, bar = 13, gap = 3, rowPad = 12;
    const rowH = series.length * (bar + gap) - gap + rowPad;
    const H = top + rows.length * rowH + 30;
    const max = niceMax(Math.max(60, ...rows.flatMap(r => series.map(s => r.values[s.key] || 0))));
    const x = v => labelW + (v / max) * (W - labelW - padR);
    const s = svg(W, H);
    for (let t = 0; t <= max; t += 10) {
      s.appendChild(el("line", { x1: x(t), x2: x(t), y1: top, y2: H - 24, class: "grid" }));
      s.appendChild(el("text", { x: x(t), y: H - 8, "text-anchor": "middle", class: "axis-label" }, t));
    }
    rows.forEach((r, i) => {
      const y0 = top + i * rowH;
      s.appendChild(el("text", { x: labelW - 10, y: y0 + (rowH - rowPad) / 2 + 4, "text-anchor": "end" }, r.label));
      series.forEach((se, j) => {
        const v = r.values[se.key];
        if (v == null) return;
        const y = y0 + j * (bar + gap);
        const rect = el("rect", { x: x(0), y, width: Math.max(0, x(v) - x(0)), height: bar, rx: 4, fill: COLORS[se.key] });
        rect.appendChild(el("title", {}, `${se.label}: ${v.toFixed(1)}`));
        s.appendChild(rect);
        s.appendChild(el("text", { x: x(v) + 6, y: y + bar - 2, class: "val" }, v.toFixed(1)));
      });
    });
    host.appendChild(s);
  }

  // Forest plot: point estimate with confidence interval, zero line.
  function forest(host, items) {
    host.innerHTML = "";
    const W = 500, labelW = 126, padR = 20, top = 10, rowH = 30;
    const H = top + items.length * rowH + 40;
    const lo = Math.min(-1, ...items.map(i => i.lo)) - 0.4;
    const hi = Math.max(1, ...items.map(i => i.hi)) + 0.4;
    const x = v => labelW + ((v - lo) / (hi - lo)) * (W - labelW - padR);
    const s = svg(W, H);
    for (let t = Math.ceil(lo); t <= hi; t++) {
      s.appendChild(el("line", { x1: x(t), x2: x(t), y1: top, y2: H - 30, class: "grid" }));
      s.appendChild(el("text", { x: x(t), y: H - 14, "text-anchor": "middle", class: "axis-label" }, t > 0 ? "+" + t : t));
    }
    s.appendChild(el("line", { x1: x(0), x2: x(0), y1: top, y2: H - 30, stroke: "#4d6b6e", "stroke-width": 1.4 }));
    items.forEach((it, i) => {
      const y = top + i * rowH + rowH / 2;
      const col = it.lo > 0 ? COLORS.pos : it.hi < 0 ? COLORS.neg : COLORS.tie;
      s.appendChild(el("text", { x: labelW - 10, y: y + 4, "text-anchor": "end" }, it.label));
      s.appendChild(el("line", { x1: x(it.lo), x2: x(it.hi), y1: y, y2: y, stroke: col, "stroke-width": 3, "stroke-linecap": "round" }));
      const c = el("circle", { cx: x(it.delta), cy: y, r: 5.5, fill: col });
      c.appendChild(el("title", {}, `${it.label}: ${it.delta > 0 ? "+" : ""}${it.delta.toFixed(2)} [${it.lo.toFixed(2)}, ${it.hi.toFixed(2)}]`));
      s.appendChild(c);
    });
    s.appendChild(el("text", { x: x(0) - 8, y: H - 1, "text-anchor": "end", class: "axis-label" }, "per-language model better"));
    s.appendChild(el("text", { x: x(0) + 8, y: H - 1, class: "axis-label" }, "multilingual model better"));
    host.appendChild(s);
  }

  // Scatter with a log x axis.
  function scatter(host, series) {
    host.innerHTML = "";
    const W = 500, H = 380, l = 44, r = 16, t = 34, b = 44;
    const pts = series.flatMap(s => s.points);
    const xmin = Math.log10(500), xmax = Math.log10(100000);
    const ymin = 20, ymax = Math.ceil(Math.max(...pts.map(p => p.y)) / 10) * 10;
    const x = v => l + ((Math.log10(v) - xmin) / (xmax - xmin)) * (W - l - r);
    const y = v => t + (1 - (v - ymin) / (ymax - ymin)) * (H - t - b);
    const s = svg(W, H);
    for (let v = ymin; v <= ymax; v += 10) {
      s.appendChild(el("line", { x1: l, x2: W - r, y1: y(v), y2: y(v), class: "grid" }));
      s.appendChild(el("text", { x: l - 8, y: y(v) + 4, "text-anchor": "end", class: "axis-label" }, v));
    }
    [1000, 3000, 10000, 30000, 100000].forEach(v => {
      s.appendChild(el("text", { x: x(v), y: H - b + 18, "text-anchor": "middle", class: "axis-label" }, v >= 1000 ? v / 1000 + "k" : v));
    });
    s.appendChild(el("text", { x: (l + W - r) / 2, y: H - 6, "text-anchor": "middle", class: "axis-label" }, "training pairs (log scale)"));
    s.appendChild(el("text", { x: l - 8, y: t - 14, "text-anchor": "end", class: "axis-label" }, "chrF++"));
    series.forEach((se, si) => {
      se.points.forEach(p => {
        const c = el("circle", { cx: x(p.x), cy: y(p.y), r: 6, fill: se.color, stroke: "#fff", "stroke-width": 2, opacity: .95 });
        c.appendChild(el("title", {}, `${p.label} ${se.name}: ${p.y.toFixed(1)} (${p.x.toLocaleString()} pairs)`));
        s.appendChild(c);
        if (si === 0) s.appendChild(el("text", { x: x(p.x) + 9, y: y(p.y) + 4, class: "val", style: "font-size:10.5px" }, p.label));
      });
    });
    // legend: in the empty top-left corner of the plot (no language has few pairs and a high score)
    series.forEach((se, i) => {
      const lx = l + 14, ly = t + 14 + i * 18;
      s.appendChild(el("circle", { cx: lx, cy: ly, r: 5, fill: se.color }));
      s.appendChild(el("text", { x: lx + 12, y: ly + 4 }, se.name));
    });
    host.appendChild(s);
  }

  window.Charts = { barRows, forest, scatter, COLORS };
})();
