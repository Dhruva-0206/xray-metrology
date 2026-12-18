// Progressive enhancement: the page reads without this file. It adds the scene
// explorer and the two charts. No dependencies, no network requests.
(function () {
  "use strict";

  var D = window.DEMO;
  var SVGNS = "http://www.w3.org/2000/svg";

  function $(id) { return document.getElementById(id); }

  function fail(where, message) {
    var box = $(where);
    if (!box) return;
    var p = document.createElement("p");
    p.className = "error";
    p.textContent = message;
    box.parentNode.insertBefore(p, box);
  }

  if (!D || !D.cases || !D.curves) {
    fail("panels", "The interactive data did not load. The summary and the table below are still accurate.");
    return;
  }

  function el(name, attrs, parent) {
    var node = document.createElementNS(SVGNS, name);
    for (var k in attrs) node.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(node);
    return node;
  }

  function text(parent, x, y, s, attrs) {
    var t = el("text", Object.assign({ x: x, y: y }, attrs || {}), parent);
    t.textContent = s;
    return t;
  }

  function pct(v, digits) { return (v * 100).toFixed(digits === undefined ? 1 : digits) + "%"; }

  function signed(v) { return (Math.abs(v) < 0.05 ? "0.0" : (v > 0 ? "+" : "\u2212") + Math.abs(v).toFixed(1)); }

  function clear(node) { while (node.firstChild) node.removeChild(node.firstChild); }

  // ---------- Figure 1: scene explorer ----------
  var form = $("controls");
  var index = {};
  D.cases.forEach(function (c) { index[c.condition + "|" + c.scene + "|" + c.variant] = c; });

  var METHODS = [
    { id: "patch", name: "Patch classifier (new)", swatch: "swatch-new" },
    { id: "combined", name: "Locked feature detector", swatch: "swatch-old" }
  ];

  function selected() {
    var v = form.querySelector('input[name="variant"]:checked');
    return {
      condition: $("condition").value,
      scene: $("scene").value,
      flux: $("flux").value,
      variant: v ? v.value : "bridge"
    };
  }

  function setImage(id, src, alt) {
    var img = $(id);
    if (!img) return;
    img.onerror = function () { img.alt = "Image unavailable: " + alt; };
    img.src = src;
    img.alt = alt;
  }

  function renderExplorer() {
    var s = selected();
    var c = index[s.condition + "|" + s.scene + "|" + s.variant];
    if (!c) return;
    var stem = "img/" + s.condition + "-" + s.scene + "-" + s.variant;
    var what = c.label.toLowerCase();
    setImage("img-truth", stem + "-truth.png", "Ground truth: " + what);
    setImage("zoom-truth", stem + "-truth-zoom.png", "Magnified neck, ground truth: " + what);
    setImage("img-fbp", stem + "-" + s.flux + "-fbp.png", "Raw reconstruction from 15 views: " + what);
    setImage("zoom-fbp", stem + "-" + s.flux + "-fbp-zoom.png", "Magnified neck, raw reconstruction");
    setImage("img-cnn", stem + "-" + s.flux + "-cnn.png", "Denoised reconstruction: " + what);
    setImage("zoom-cnn", stem + "-" + s.flux + "-cnn-zoom.png", "Magnified neck, denoised reconstruction");
    setImage("img-sino", stem + "-" + s.flux + "-sino.png", "Fifteen measured projections: " + what);

    var truth = $("truth-line");
    truth.textContent = "";
    truth.appendChild(document.createTextNode("Truth: "));
    var b = document.createElement("strong");
    b.textContent = c.connected ? "connected" : "not connected";
    truth.appendChild(b);
    truth.appendChild(document.createTextNode(
      " (" + what + "). The joints are " + c.gap.toFixed(1) + " px apart" +
      (c.connected ? ", joined by a bridge " + c.width.toFixed(1) + " px wide." :
       "; every version of this scene has the same total solder.")));

    var body = $("decisions");
    clear(body);
    METHODS.forEach(function (m) {
      var r = c.flux[s.flux][m.id];
      var tr = document.createElement("tr");
      var th = document.createElement("th");
      th.scope = "row";
      var sw = document.createElement("span");
      sw.className = "swatch " + m.swatch;
      sw.setAttribute("aria-hidden", "true");
      th.appendChild(sw);
      th.appendChild(document.createTextNode(m.name));
      tr.appendChild(th);
      [r.score, r.cutoff].map(function (v) { return (v < 0 ? "\u2212" : "") + Math.abs(v).toFixed(3); }).forEach(function (v) {
        var td = document.createElement("td");
        td.textContent = v;
        tr.appendChild(td);
      });
      var td = document.createElement("td");
      td.textContent = r.call ? "Connected" : "Separate";
      td.className = r.call === c.connected ? "call-right" : "call-wrong";
      tr.appendChild(td);
      body.appendChild(tr);
    });
  }

  form.addEventListener("change", renderExplorer);
  form.addEventListener("submit", function (e) { e.preventDefault(); });
  renderExplorer();

  // ---------- shared chart helpers ----------
  function makeTooltip(box) {
    var tip = document.createElement("div");
    tip.className = "tooltip";
    tip.hidden = true;
    box.style.position = "relative";
    box.appendChild(tip);
    return tip;
  }

  function placeTip(tip, box, x, y, lines) {
    clear(tip);
    lines.forEach(function (l, i) {
      var d = document.createElement("div");
      if (l.swatch) {
        var s = document.createElement("span");
        s.className = "swatch " + l.swatch;
        d.appendChild(s);
      }
      d.appendChild(document.createTextNode(l.text));
      if (i === 0 && !l.swatch) d.style.fontWeight = "600";
      tip.appendChild(d);
    });
    tip.hidden = false;
    var w = tip.offsetWidth, bw = box.clientWidth;
    tip.style.left = Math.max(0, Math.min(bw - w, x + 12)) + "px";
    tip.style.top = Math.max(0, y - tip.offsetHeight - 10) + "px";
  }

  function legend(box, items) {
    var l = document.createElement("div");
    l.className = "legend";
    (items || METHODS).forEach(function (m) {
      var span = document.createElement("span");
      var sw = document.createElement("span");
      sw.className = "swatch " + m.swatch;
      span.appendChild(sw);
      span.appendChild(document.createTextNode(m.name));
      l.appendChild(span);
    });
    box.parentNode.insertBefore(l, box);
  }

  // ---------- Figure 2: operating curve ----------
  var curveBox = $("curve");
  var curveSelect = $("curve-condition");
  var slider = $("target");
  D.conditions.forEach(function (c) {
    var o = document.createElement("option");
    o.value = c.id;
    o.textContent = c.title;
    curveSelect.appendChild(o);
  });
  legend(curveBox);
  var curveTip = makeTooltip(curveBox);

  function series(id) { return id === "pooled" ? D.pooled : D.curves[id]; }

  function renderCurve() {
    var id = curveSelect.value;
    var data = series(id);
    var W = Math.max(300, curveBox.clientWidth), H = Math.round(Math.min(380, W * 0.55));
    var m = { l: 46, r: 16, t: 28, b: 40 };
    var iw = W - m.l - m.r, ih = H - m.t - m.b;
    var xs = D.targets;
    var x0 = xs[0], x1 = xs[xs.length - 1];
    var X = function (v) { return m.l + (v - x0) / (x1 - x0) * iw; };
    var Y = function (v) { return m.t + (1 - v) * ih; };
    clear(curveBox);
    curveBox.appendChild(curveTip);
    var svg = el("svg", { viewBox: "0 0 " + W + " " + H, width: W, height: H, "aria-hidden": "true" }, curveBox);
    [0, 0.25, 0.5, 0.75, 1].forEach(function (v) {
      el("line", { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), class: v === 0 ? "axis" : "grid" }, svg);
      text(svg, m.l - 8, Y(v) + 4, pct(v, 0), { "text-anchor": "end" });
    });
    [0.5, 0.6, 0.7, 0.8, 0.9].forEach(function (v) {
      text(svg, X(v), H - m.b + 18, pct(v, 0), { "text-anchor": "middle" });
    });
    text(svg, m.l + iw / 2, H - 4, "Sensitivity to connected pairs", { "text-anchor": "middle" });
    text(svg, 0, 14, "Unseen cracks called bridges", { "text-anchor": "start" });
    [["combined", "series-old"], ["patch", "series-new"]].forEach(function (p) {
      var d = data[p[0]].map(function (r, i) { return (i ? "L" : "M") + X(xs[i]).toFixed(1) + " " + Y(r.held).toFixed(1); }).join("");
      el("path", { d: d, class: p[1], "stroke-linejoin": "round", "stroke-linecap": "round" }, svg);
    });
    var k = +slider.value;
    var cx = X(xs[k]);
    el("line", { x1: cx, x2: cx, y1: m.t, y2: m.t + ih, class: "cursor" }, svg);
    el("circle", { cx: cx, cy: Y(data.combined[k].held), r: 5, class: "dot-old" }, svg);
    el("circle", { cx: cx, cy: Y(data.patch[k].held), r: 5, class: "dot-new" }, svg);
    var hit = el("rect", { x: m.l, y: m.t, width: iw, height: ih, class: "hit" }, svg);
    hit.addEventListener("pointermove", function (e) {
      var r = svg.getBoundingClientRect();
      var px = (e.clientX - r.left) * W / r.width;
      var i = Math.round((px - m.l) / iw * (xs.length - 1));
      i = Math.max(0, Math.min(xs.length - 1, i));
      placeTip(curveTip, curveBox, X(xs[i]) * r.width / W, Y(data.combined[i].held) * r.height / H, [
        { text: "Sensitivity " + pct(xs[i], 0) },
        { text: "New: " + pct(data.patch[i].held) + " of unseen cracks called bridges", swatch: "swatch-new" },
        { text: "Locked: " + pct(data.combined[i].held), swatch: "swatch-old" }
      ]);
    });
    hit.addEventListener("pointerleave", function () { curveTip.hidden = true; });
    var name = id === "pooled" ? "averaged over nine conditions" : "under " + curveSelect.options[curveSelect.selectedIndex].text.toLowerCase();
    $("target-out").textContent = pct(xs[k], 0);
    $("curve-readout").textContent = "At " + pct(xs[k], 0) + " sensitivity, " + name + ": the new classifier calls " +
      pct(data.patch[k].held) + " of unseen cracks bridges, against " + pct(data.combined[k].held) +
      " for the locked detector. Open pairs called bridges: " + pct(data.patch[k].open) + " and " + pct(data.combined[k].open) + ".";
  }

  curveSelect.addEventListener("change", renderCurve);
  slider.addEventListener("input", renderCurve);

  // ---------- Figure 3: conditions ----------
  var dumbBox = $("dumbbell");
  legend(dumbBox);
  var dumbTip = makeTooltip(dumbBox);

  function renderDumbbell() {
    var rows = D.conditions;
    var W = Math.max(300, dumbBox.clientWidth);
    var narrow = W < 560;
    var labelW = narrow ? 0 : 200, rowH = narrow ? 46 : 30;
    var m = { l: labelW + 8, r: 16, t: 8, b: 34 };
    var iw = W - m.l - m.r, H = m.t + rows.length * rowH + m.b;
    var X = function (v) { return m.l + v / 100 * iw; };
    clear(dumbBox);
    dumbBox.appendChild(dumbTip);
    var svg = el("svg", { viewBox: "0 0 " + W + " " + H, width: W, height: H, "aria-hidden": "true" }, dumbBox);
    [0, 25, 50, 75, 100].forEach(function (v) {
      el("line", { x1: X(v), x2: X(v), y1: m.t, y2: H - m.b, class: v === 0 ? "axis" : "grid" }, svg);
      text(svg, X(v), H - m.b + 18, v + "%", { "text-anchor": "middle" });
    });
    rows.forEach(function (c, i) {
      var y = m.t + i * rowH + (narrow ? 30 : rowH / 2);
      var band = el("rect", { x: 0, y: m.t + i * rowH, width: W, height: rowH, class: "hit" }, svg);
      if (narrow) text(svg, m.l, y - 14, c.title, { class: "label-strong" });
      else text(svg, labelW, y + 4, c.title, { "text-anchor": "end", class: "label-strong" });
      el("line", { x1: X(c.patch), x2: X(c.combined), y1: y, y2: y, class: "link-line" }, svg);
      el("circle", { cx: X(c.combined), cy: y, r: 6, class: "dot-old" }, svg);
      el("circle", { cx: X(c.patch), cy: y, r: 6, class: "dot-new" }, svg);
      band.addEventListener("pointermove", function (e) {
        var r = svg.getBoundingClientRect();
        band.setAttribute("class", "row-hover");
        svg.insertBefore(band, svg.firstChild);
        placeTip(dumbTip, dumbBox, (e.clientX - r.left), y * r.height / H, [
          { text: c.title },
          { text: "New: " + c.patch.toFixed(1) + "%", swatch: "swatch-new" },
          { text: "Locked: " + c.combined.toFixed(1) + "%", swatch: "swatch-old" },
          { text: "Change " + signed(c.held[0]) + " points [" + signed(c.held[1]) + ", " + signed(c.held[2]) + "]" }
        ]);
      });
      band.addEventListener("pointerleave", function () { band.setAttribute("class", "hit"); dumbTip.hidden = true; });
    });
  }

  // ---------- Figure 4: extra views ----------
  var angleBox = $("angles");
  var angleSelect = $("angle-domain");
  var angleTip = angleBox ? makeTooltip(angleBox) : null;

  function renderAngles() {
    if (!angleBox || !D.angle) return;
    var rows = D.angle[angleSelect.value];
    var W = Math.max(300, angleBox.clientWidth);
    var narrow = W < 560;
    var labelW = narrow ? 0 : 230, sensW = 92, rowH = narrow ? 46 : 34;
    var m = { l: labelW + 8, r: sensW, t: 22, b: 34 };
    var iw = W - m.l - m.r, H = m.t + rows.length * rowH + m.b;
    var X = function (v) { return m.l + v / 60 * iw; };
    clear(angleBox);
    angleBox.appendChild(angleTip);
    var svg = el("svg", { viewBox: "0 0 " + W + " " + H, width: W, height: H, "aria-hidden": "true" }, angleBox);
    [0, 15, 30, 45, 60].forEach(function (v) {
      el("line", { x1: X(v), x2: X(v), y1: m.t, y2: H - m.b, class: v === 0 ? "axis" : "grid" }, svg);
      text(svg, X(v), H - m.b + 18, v + "%", { "text-anchor": "middle" });
    });
    text(svg, W - 4, 14, "Sensitivity", { "text-anchor": "end" });
    var base = rows[0].held;
    el("line", { x1: X(base), x2: X(base), y1: m.t, y2: H - m.b, class: "cursor" }, svg);
    rows.forEach(function (r, i) {
      var y = m.t + i * rowH + (narrow ? 30 : rowH / 2);
      var band = el("rect", { x: 0, y: m.t + i * rowH, width: W, height: rowH, class: "hit" }, svg);
      if (narrow) text(svg, m.l, y - 14, r.label, { class: "label-strong" });
      else text(svg, labelW, y + 4, r.label, { "text-anchor": "end", class: "label-strong" });
      el("line", { x1: X(0), x2: X(r.held), y1: y, y2: y, class: "link-line" }, svg);
      el("circle", { cx: X(r.held), cy: y, r: 6, class: "dot-new" }, svg);
      text(svg, X(r.held) + 10, y + 4, r.held.toFixed(1) + "%", { class: "label-strong" });
      text(svg, W - 4, y + 4, r.sensitivity.toFixed(1) + "%", { "text-anchor": "end" });
      band.addEventListener("pointermove", function (e) {
        var b = svg.getBoundingClientRect();
        band.setAttribute("class", "row-hover");
        svg.insertBefore(band, svg.firstChild);
        placeTip(angleTip, angleBox, e.clientX - b.left, y * b.height / H, [
          { text: r.label },
          { text: "Unseen cracks called bridges: " + r.held.toFixed(1) + "%" },
          { text: "Sensitivity: " + r.sensitivity.toFixed(1) + "%" },
          { text: "Ideal observer correct: " + r.ideal.toFixed(1) + "%" }
        ]);
      });
      band.addEventListener("pointerleave", function () { band.setAttribute("class", "hit"); angleTip.hidden = true; });
    });
  }
  if (angleSelect) angleSelect.addEventListener("change", renderAngles);

  // ---------- Figure 5: 2D against 3D ----------
  var coneBox = $("cone");
  var coneTip = coneBox ? makeTooltip(coneBox) : null;
  if (coneBox && D.cone) {
    legend(coneBox, [
      { swatch: "swatch-ideal", name: "Ideal observer" },
      { swatch: "swatch-new", name: "Classifier" },
      { swatch: "swatch-old", name: "Density baseline (3D only)" }
    ]);
  }
  function renderCone() {
    if (!coneBox || !D.cone) return;
    var rows = D.cone;
    var W = Math.max(300, coneBox.clientWidth);
    var narrow = W < 560;
    var labelW = narrow ? 0 : 250, gapW = 70, rowH = narrow ? 50 : 38;
    var m = { l: labelW + 10, r: gapW, t: 22, b: 34 };
    var iw = W - m.l - m.r, H = m.t + rows.length * rowH + m.b;
    var X = function (v) { return m.l + (v - 80) / 20 * iw; };
    clear(coneBox);
    coneBox.appendChild(coneTip);
    var svg = el("svg", { viewBox: "0 0 " + W + " " + H, width: W, height: H, "aria-hidden": "true" }, coneBox);
    [80, 85, 90, 95, 100].forEach(function (v) {
      el("line", { x1: X(v), x2: X(v), y1: m.t, y2: H - m.b, class: v === 80 ? "axis" : "grid" }, svg);
      text(svg, X(v), H - m.b + 18, v + "%", { "text-anchor": "middle" });
    });
    text(svg, W - 4, 14, "Gap", { "text-anchor": "end" });
    rows.forEach(function (r, i) {
      var y = m.t + i * rowH + (narrow ? 34 : rowH / 2);
      var band = el("rect", { x: 0, y: m.t + i * rowH, width: W, height: rowH, class: "hit" }, svg);
      if (narrow) text(svg, m.l, y - 16, r.label, { class: "label-strong" });
      else text(svg, labelW, y + 4, r.label, { "text-anchor": "end", class: "label-strong" });
      el("line", { x1: X(r.classifier), x2: X(r.ideal), y1: y, y2: y, class: "link-line" }, svg);
      if (r.placement !== null) el("circle", { cx: X(r.placement), cy: y, r: 5, class: "dot-old" }, svg);
      el("circle", { cx: X(r.classifier), cy: y, r: 6, class: "dot-new" }, svg);
      el("circle", { cx: X(r.ideal), cy: y, r: 5, class: "dot-ideal" }, svg);
      text(svg, W - 4, y + 4, r.gap.toFixed(1), { "text-anchor": "end", class: "label-strong" });
      band.addEventListener("pointermove", function (e) {
        var b = svg.getBoundingClientRect();
        band.setAttribute("class", "row-hover");
        svg.insertBefore(band, svg.firstChild);
        var lines = [
          { text: r.label },
          { text: "Ideal observer: " + r.ideal.toFixed(1) + "%" },
          { text: "Classifier: " + r.classifier.toFixed(1) + "%" }
        ];
        if (r.placement !== null) lines.push({ text: "Density baseline: " + r.placement.toFixed(1) + "%" });
        lines.push({ text: "Unseen cracks called bridges: " + r.called.toFixed(1) + "%" });
        placeTip(coneTip, coneBox, e.clientX - b.left, y * b.height / H, lines);
      });
      band.addEventListener("pointerleave", function () { band.setAttribute("class", "hit"); coneTip.hidden = true; });
    });
  }

  // Redraw charts at the size they are shown, so text stays legible on phones.
  var pending = null;
  function redraw() {
    pending = null;
    renderCurve();
    renderDumbbell();
    renderAngles();
    renderCone();
  }
  redraw();
  if (window.ResizeObserver) {
    var lastW = 0;
    new ResizeObserver(function (entries) {
      var w = Math.round(entries[0].contentRect.width);
      if (w !== lastW && !pending) { lastW = w; pending = requestAnimationFrame(redraw); }
    }).observe(curveBox);
  }
})();
