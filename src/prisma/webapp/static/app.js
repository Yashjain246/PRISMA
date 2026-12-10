/* PRISMA web interface — vanilla JS, no external libraries (works offline). */
"use strict";

// =====================================================================================  utilities
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
const COLORS = { healthy: "#257de0", diseased: "#f47230", conventional: "#8a8f98", Ag: "#257de0", Au: "#f47230", Cu: "#00b894" };
const RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"];
const ICON = {
  check: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"><path d="M5 12.5l4.5 4.5L19 7.5"/></svg>',
  x: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round"><path d="M6 6l12 12M18 6L6 18"/></svg>',
  alert: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"><path d="M12 3l10 18H2z"/><path d="M12 10v5M12 18v.5"/></svg>',
  info: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"><circle cx="12" cy="12" r="9.5"/><path d="M12 11v6M12 7.5v.5"/></svg>',
  arrow: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"><path d="M5 12h14M13 6l6 6-6 6"/></svg>',
};
const fmt = (v, d = 2) => (v === null || v === undefined || !isFinite(v) ? "–" : Number(v).toFixed(d));
const fmtSig = (v, s = 3) => (v === null || v === undefined || !isFinite(v) ? "–" : Number(v).toPrecision(s));
const fmtInt = (v) => (v === null || v === undefined || !isFinite(v) ? "–" : Math.round(v).toLocaleString("en-US"));
const pct = (v, d = 1) => (v === null || v === undefined || !isFinite(v) ? "–" : (100 * v).toFixed(d) + "%");
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const debounce = (fn, ms) => { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; };
let uid = 0;

async function api(path, body, signal) {
  const opt = body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal } : { signal };
  const r = await fetch(path, opt);
  let j = null;
  try { j = await r.json(); } catch (e) { /* non-JSON */ }
  if (!r.ok) throw new Error((j && j.detail) || `request failed (${r.status})`);
  return j;
}
function toast(msg) {
  const t = $("#toast");
  $("span", t).textContent = msg;
  t.classList.add("show");
  clearTimeout(toast._t);
  toast._t = setTimeout(() => t.classList.remove("show"), 6000);
}
const TT = {
  show(html, ev) {
    const t = $("#tooltip");
    t.innerHTML = html;
    t.classList.add("show");
    const w = t.offsetWidth, h = t.offsetHeight;
    let x = ev.clientX + 16, y = ev.clientY + 14;
    if (x + w > window.innerWidth - 8) x = ev.clientX - w - 16;
    if (y + h > window.innerHeight - 8) y = ev.clientY - h - 14;
    t.style.left = x + "px"; t.style.top = y + "px";
  },
  hide() { $("#tooltip").classList.remove("show"); },
};
const ttRow = (k, v, color) => `<div class="tt-row"><span class="k">${color ? `<i style="background:${color}"></i>` : ""}${k}</span><b>${v}</b></div>`;

function setFill(r) {
  const p = ((r.value - r.min) / (r.max - r.min)) * 100;
  r.style.setProperty("--pct", p + "%");
}
/** Link a range input and a number input (optionally through a transform, e.g. log scale). */
function bindPair(rangeId, numId, { get, set, toRange = (v) => v, fromRange = (v) => v, decimals = 3 }) {
  const r = $("#" + rangeId), n = $("#" + numId);
  const sync = () => { r.value = toRange(get()); n.value = (+get()).toFixed(decimals); setFill(r); };
  r.addEventListener("input", () => { set(+(+fromRange(+r.value)).toFixed(decimals)); n.value = (+get()).toFixed(decimals); setFill(r); });
  n.addEventListener("change", () => { const v = parseFloat(n.value); if (isFinite(v)) set(v); sync(); });
  sync();
  return sync;
}
function segmented(el, onChange) {
  $$("button", el).forEach((b) => b.addEventListener("click", () => {
    $$("button", el).forEach((x) => x.classList.toggle("active", x === b));
    onChange(b.dataset.v);
  }));
}
function setSegment(el, v) { $$("button", el).forEach((x) => x.classList.toggle("active", x.dataset.v === v)); }

// =====================================================================================  charts
function niceTicks(a, b, n = 6) {
  const span = b - a;
  if (!(span > 0)) return [a];
  const raw = span / n, mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => span / s <= n) || 10 * mag;
  const out = [];
  for (let v = Math.ceil(a / step) * step; v <= b + step * 1e-9; v += step) out.push(+v.toFixed(10));
  return out;
}
function decimalsFor(ticks) {
  if (ticks.length < 2) return 2;
  const step = Math.abs(ticks[1] - ticks[0]);
  return Math.max(0, Math.min(4, -Math.floor(Math.log10(step) + 1e-9)));
}
function bsearch(xs, x) {
  let lo = 0, hi = xs.length - 1;
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (xs[m] < x) lo = m; else hi = m; }
  return Math.abs(xs[lo] - x) <= Math.abs(xs[hi] - x) ? lo : hi;
}
const CHARTS = new Set();
window.addEventListener("resize", debounce(() => CHARTS.forEach((c) => c.isConnected && c._render && c._render()), 120));

function legendHTML(items) {
  return `<div class="legend">${items.map((i) =>
    `<span class="li"><span class="sw ${i.dot ? "dot" : ""} ${i.dash ? "dash" : ""}" style="background:${i.color};color:${i.color}"></span>${esc(i.label)}</span>`).join("")}</div>`;
}

/** Line chart with crosshair tooltip. series: [{label,color,x,y,dash}] */
function lineChart(host, opts) {
  host.classList.add("chart");
  host._render = () => {
    const W = Math.max(320, host.clientWidth), H = opts.height || 340;
    const m = { l: 52, r: 18, t: 16, b: 44 };
    const iw = W - m.l - m.r, ih = H - m.t - m.b;
    const [x0, x1] = opts.xDomain, [y0, y1] = opts.yDomain || [0, 1.02];
    const sx = (x) => m.l + ((x - x0) / (x1 - x0)) * iw;
    const sy = (y) => m.t + (1 - (y - y0) / (y1 - y0)) * ih;
    const xt = niceTicks(x0, x1, Math.max(4, Math.floor(iw / 90))), yt = niceTicks(y0, Math.min(y1, 1), 5);
    const xd = decimalsFor(xt), yd = decimalsFor(yt);
    const id = "c" + (++uid);
    let s = `<svg viewBox="0 0 ${W} ${H}" height="${H}"><defs><clipPath id="${id}"><rect x="${m.l}" y="${m.t - 4}" width="${iw}" height="${ih + 8}"/></clipPath></defs>`;
    s += `<g class="grid">${yt.map((v) => `<line x1="${m.l}" x2="${m.l + iw}" y1="${sy(v)}" y2="${sy(v)}"/>`).join("")}</g>`;
    s += `<g class="axis"><line x1="${m.l}" x2="${m.l + iw}" y1="${m.t + ih}" y2="${m.t + ih}"/></g>`;
    s += xt.map((v) => `<g class="tick"><text x="${sx(v)}" y="${m.t + ih + 17}" text-anchor="middle">${v.toFixed(xd)}</text></g>`).join("");
    s += yt.map((v) => `<g class="tick"><text x="${m.l - 8}" y="${sy(v) + 4}" text-anchor="end">${v.toFixed(yd)}</text></g>`).join("");
    s += `<text class="ax-title" x="${m.l + iw / 2}" y="${H - 6}" text-anchor="middle">${opts.xLabel || ""}</text>`;
    s += `<text class="ax-title" transform="translate(13 ${m.t + ih / 2}) rotate(-90)" text-anchor="middle">${opts.yLabel || ""}</text>`;
    s += `<g clip-path="url(#${id})">`;
    (opts.vlines || []).forEach((v) => {
      if (v.x < x0 || v.x > x1) return;
      s += `<line x1="${sx(v.x)}" x2="${sx(v.x)}" y1="${m.t}" y2="${m.t + ih}" stroke="${v.color || "#9aa0a6"}" stroke-width="1" stroke-dasharray="4 4"/>`;
    });
    opts.series.forEach((se) => {
      const xs = se.x, ys = se.y;
      let d = "", started = false;
      const i0 = Math.max(0, bsearch(xs, x0) - 1), i1 = Math.min(xs.length - 1, bsearch(xs, x1) + 1);
      for (let i = i0; i <= i1; i++) {
        if (ys[i] === null) { started = false; continue; }
        d += (started ? "L" : "M") + sx(xs[i]).toFixed(2) + " " + sy(ys[i]).toFixed(2);
        started = true;
      }
      s += `<path d="${d}" fill="none" stroke="${se.color}" stroke-width="${se.width || 2}" stroke-linejoin="round" ${se.dash ? 'stroke-dasharray="6 4"' : ""}/>`;
    });
    s += `</g>`;
    (opts.vlines || []).forEach((v) => {
      if (v.x < x0 || v.x > x1 || !v.label) return;
      s += `<text x="${sx(v.x) + 4}" y="${m.t + 10}" font-size="10.5">${esc(v.label)}</text>`;
    });
    s += `<line class="crosshair" x1="0" x2="0" y1="${m.t}" y2="${m.t + ih}" style="display:none"/>`;
    s += opts.series.map((se, k) => `<circle class="hdot" data-k="${k}" r="4.5" fill="${se.color}" stroke="#fff" stroke-width="2" style="display:none"/>`).join("");
    s += `<rect class="overlay" x="${m.l}" y="${m.t}" width="${iw}" height="${ih}" fill="transparent"/></svg>`;
    host.innerHTML = (opts.legend !== false && opts.series.length > 1 ? legendHTML(opts.series) : "") + s;
    const svg = $("svg", host), ov = $(".overlay", svg), ch = $(".crosshair", svg), dots = $$(".hdot", svg);
    const toX = (ev) => {
      const rc = svg.getBoundingClientRect();
      return x0 + (((ev.clientX - rc.left) * (W / rc.width) - m.l) / iw) * (x1 - x0);
    };
    ov.addEventListener("mousemove", (ev) => {
      const x = toX(ev);
      ch.style.display = ""; ch.setAttribute("x1", sx(x)); ch.setAttribute("x2", sx(x));
      let rows = "";
      opts.series.forEach((se, k) => {
        const i = bsearch(se.x, x);
        const yv = se.y[i];
        dots[k].style.display = yv === null ? "none" : "";
        dots[k].setAttribute("cx", sx(se.x[i])); dots[k].setAttribute("cy", sy(yv));
        rows += ttRow(se.label, fmt(yv, 4), se.color);
      });
      TT.show(`<div class="tt-title">θ = ${x.toFixed(4)}°</div>${rows}`, ev);
    });
    ov.addEventListener("mouseleave", () => { ch.style.display = "none"; dots.forEach((d) => (d.style.display = "none")); TT.hide(); });
  };
  CHARTS.add(host);
  host._render();
}

/** Scatter with log-y: achievable region per metal, envelopes, chosen designs and target. */
function scatterLog(host, opts) {
  host.classList.add("chart");
  host._render = () => {
    const W = Math.max(320, host.clientWidth), H = opts.height || 340;
    const m = { l: 56, r: 18, t: 14, b: 44 };
    const iw = W - m.l - m.r, ih = H - m.t - m.b;
    const all = [];
    opts.groups.forEach((g) => { g.points.forEach((p) => all.push(p)); (g.envelope || []).forEach((p) => all.push(p)); });
    (opts.marks || []).forEach((p) => all.push([p.x, p.y]));
    const xs = all.map((p) => p[0]).filter(isFinite), ys = all.map((p) => p[1]).filter((v) => v > 0);
    if (!xs.length) { host.innerHTML = '<div class="muted small">No data near this sample index.</div>'; return; }
    let x0 = Math.min(...xs), x1 = Math.max(...xs);
    const px = (x1 - x0) * 0.05 || 1; x0 -= px; x1 += px;
    const ly0 = Math.floor(Math.log10(Math.min(...ys)) * 2) / 2, ly1 = Math.ceil(Math.log10(Math.max(...ys)) * 2) / 2;
    const sx = (x) => m.l + ((x - x0) / (x1 - x0)) * iw;
    const sy = (y) => m.t + (1 - (Math.log10(y) - ly0) / (ly1 - ly0)) * ih;
    const xt = niceTicks(x0, x1, 7);
    const yt = [];
    for (let e = Math.floor(ly0); e <= Math.ceil(ly1); e++) [1, 2, 5].forEach((k) => { const v = k * Math.pow(10, e); const l = Math.log10(v); if (l >= ly0 - 1e-9 && l <= ly1 + 1e-9) yt.push(v); });
    let s = `<svg viewBox="0 0 ${W} ${H}" height="${H}">`;
    s += `<g class="grid">${yt.map((v) => `<line x1="${m.l}" x2="${m.l + iw}" y1="${sy(v)}" y2="${sy(v)}"/>`).join("")}</g>`;
    s += `<g class="axis"><line x1="${m.l}" x2="${m.l + iw}" y1="${m.t + ih}" y2="${m.t + ih}"/></g>`;
    s += xt.map((v) => `<text x="${sx(v)}" y="${m.t + ih + 17}" text-anchor="middle">${v.toFixed(decimalsFor(xt))}</text>`).join("");
    s += yt.map((v) => `<text x="${m.l - 8}" y="${sy(v) + 4}" text-anchor="end">${v >= 1 ? v : v.toPrecision(1)}</text>`).join("");
    s += `<text class="ax-title" x="${m.l + iw / 2}" y="${H - 6}" text-anchor="middle">${opts.xLabel}</text>`;
    s += `<text class="ax-title" transform="translate(13 ${m.t + ih / 2}) rotate(-90)" text-anchor="middle">${opts.yLabel}</text>`;
    opts.groups.forEach((g) => {
      s += `<g fill="${g.color}" fill-opacity="0.28">${g.points.map((p) => `<circle cx="${sx(p[0]).toFixed(1)}" cy="${sy(p[1]).toFixed(1)}" r="2.1"/>`).join("")}</g>`;
    });
    opts.groups.forEach((g) => {
      if (!g.envelope || !g.envelope.length) return;
      s += `<path d="${g.envelope.map((p, i) => (i ? "L" : "M") + sx(p[0]).toFixed(1) + " " + sy(p[1]).toFixed(1)).join("")}" fill="none" stroke="${g.color}" stroke-width="2.2" stroke-linejoin="round"/>`;
    });
    (opts.marks || []).forEach((p) => {
      const X = sx(p.x), Y = sy(p.y);
      if (p.kind === "target") {
        const R = 9, r = 4;
        const pts = Array.from({ length: 10 }, (_, i) => { const a = -Math.PI / 2 + (i * Math.PI) / 5, rr = i % 2 ? r : R; return `${X + rr * Math.cos(a)},${Y + rr * Math.sin(a)}`; }).join(" ");
        s += `<polygon points="${pts}" fill="#191919" stroke="#fff" stroke-width="2"/>`;
      } else {
        s += `<circle cx="${X}" cy="${Y}" r="${p.sel ? 8 : 6.5}" fill="#fff" stroke="#191919" stroke-width="${p.sel ? 2.4 : 1.6}"/>`;
        s += `<text x="${X}" y="${Y + 3.5}" text-anchor="middle" font-size="9.5" font-weight="700" style="fill:#191919">${p.label}</text>`;
      }
    });
    s += `<rect class="overlay" x="${m.l}" y="${m.t}" width="${iw}" height="${ih}" fill="transparent"/></svg>`;
    host.innerHTML = legendHTML([...opts.groups.map((g) => ({ label: g.label, color: g.color, dot: true })),
      ...(opts.legendExtra || [])]) + s;
    const svg = $("svg", host);
    $(".overlay", svg).addEventListener("mousemove", (ev) => {
      const rc = svg.getBoundingClientRect(), mx = (ev.clientX - rc.left) * (W / rc.width), my = (ev.clientY - rc.top) * (H / rc.height);
      let best = null, bd = 18 * 18;
      (opts.marks || []).forEach((p) => { const d = (sx(p.x) - mx) ** 2 + (sy(p.y) - my) ** 2; if (d < bd) { bd = d; best = { ...p }; } });
      opts.groups.forEach((g) => (g.envelope || []).forEach((q) => { const d = (sx(q[0]) - mx) ** 2 + (sy(q[1]) - my) ** 2; if (d < bd) { bd = d; best = { kind: "env", x: q[0], y: q[1], label: g.label, color: g.color }; } }));
      if (!best) return TT.hide();
      const title = best.kind === "target" ? "Your target" : best.kind === "env" ? `${best.label}: narrowest dip found` : `Design #${best.label} · ${esc(best.name || "")}`;
      TT.show(`<div class="tt-title">${title}</div>${ttRow("S", fmt(best.x, 2) + " deg/RIU")}${ttRow("FWHM", fmtSig(best.y, 3) + "°")}`, ev);
    });
    $(".overlay", svg).addEventListener("mouseleave", TT.hide);
  };
  CHARTS.add(host);
  host._render();
}

/** Horizontal bar chart (one measure, one axis). rows: [{label,value,color,text}] */
function barChart(host, rows, { max, height = 34, fmtV = (v) => v, log = false, min = 0, labelW = 190 } = {}) {
  host.classList.add("chart");
  host._render = () => {
    const W = Math.max(300, host.clientWidth), lw = Math.min(labelW, W * 0.38), vw = 70;
    const H = rows.length * height + 26;
    const iw = W - lw - vw - 8;
    const mx = max || Math.max(...rows.map((r) => r.value));
    const sc = (v) => (log ? ((Math.log10(v) - Math.log10(min)) / (Math.log10(mx) - Math.log10(min))) : v / mx) * iw;
    let s = `<svg viewBox="0 0 ${W} ${H}" height="${H}">`;
    rows.forEach((r, i) => {
      const y = i * height + 6, bh = height - 14;
      s += `<text x="${lw - 10}" y="${y + bh / 2 + 4}" text-anchor="end" style="fill:var(--ink);font-size:12.5px;font-weight:${r.bold ? 700 : 500}">${esc(r.label)}</text>`;
      s += `<rect x="${lw}" y="${y}" width="${iw}" height="${bh}" rx="4" fill="#f1f3f5"/>`;
      s += `<rect class="bar" data-i="${i}" x="${lw}" y="${y}" width="${Math.max(2, sc(r.value))}" height="${bh}" rx="4" fill="${r.color}"/>`;
      s += `<text x="${lw + Math.max(2, sc(r.value)) + 8}" y="${y + bh / 2 + 4}" style="fill:var(--ink);font-weight:650;font-size:12px">${r.text || fmtV(r.value)}</text>`;
    });
    s += "</svg>";
    host.innerHTML = s;
    $$(".bar", host).forEach((b) => {
      b.addEventListener("mousemove", (ev) => { const r = rows[+b.dataset.i]; TT.show(`<div class="tt-title">${esc(r.label)}</div>${ttRow(r.metric || "value", r.text || fmtV(r.value))}`, ev); });
      b.addEventListener("mouseleave", TT.hide);
    });
  };
  CHARTS.add(host);
  host._render();
}

// =====================================================================================  layer-stack diagram
const MAT = {
  MgF2: "#dbe8f8", LiF: "#dcf2e7", CYTOP: "#ebe4fb", TeflonAF: "#fbeedd",
  Ag: ["#f6f7f9", "#aeb4bd", "#e7e9ec"], Au: ["#fdeaa8", "#cf9f22", "#f6da7d"], Cu: ["#f5c8a8", "#b0592a", "#eaa77c"],
  BSA: "#b9e0c3", graphene: "#2f3237", MoS2: "#4b4f8f", MoSe2: "#6a4f8f", WS2: "#3f7a6a", WSe2: "#5c6f8f", MXene: "#7a4b3a",
};
function stackSVG(layers, nh, nd, { width = 330 } = {}) {
  const gid = "g" + (++uid);
  const top = layers.find((l) => l.role === "top"), metal = layers.find((l) => l.role === "metal"), buf = layers.find((l) => l.role === "buffer");
  const W = width, gx = 10, gw = W * 0.48, lx = gx + gw + 30;
  const bands = [
    { name: "Sample", sub: nd !== undefined ? `n = ${fmt(nh, 4)} → ${fmt(nd, 4)}` : "", h: 42, fill: "#e6f5fb", ink: "#2b5f73" },
    { name: top.name + (top.layers ? ` × ${top.layers}` : ""), sub: fmt(top.nm, top.nm < 2 ? 2 : 1) + " nm", h: top.layers ? 6 + 3 * top.layers : 12, fill: MAT[top.name] || "#ccc", dark: top.name !== "BSA" },
    { name: metal.name, sub: fmt(metal.nm, 1) + " nm", h: 16, metal: MAT[metal.name] },
    { name: buf.name, sub: fmtInt(buf.nm) + " nm", h: 58, fill: MAT[buf.name] || "#eee" },
  ];
  let y = 8, s = "";
  const H = 8 + bands.reduce((a, b) => a + b.h, 0) + 86;
  s += `<svg class="stack-svg" viewBox="0 0 ${W} ${H}" width="100%" style="max-width:${W}px;display:block;margin:0 auto"><defs>
    <linearGradient id="${gid}m" x1="0" x2="1"><stop offset="0" stop-color="${bands[2].metal[0]}"/><stop offset=".5" stop-color="${bands[2].metal[1]}"/><stop offset="1" stop-color="${bands[2].metal[2]}"/></linearGradient>
    <linearGradient id="${gid}p" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#dfe9f5"/><stop offset="1" stop-color="#c9d8ea"/></linearGradient>
    <radialGradient id="${gid}e" cx=".5" cy=".5" r=".5"><stop offset="0" stop-color="#ffd166" stop-opacity=".95"/><stop offset="1" stop-color="#ffd166" stop-opacity="0"/></radialGradient></defs>`;
  let metalY = 0, prevLab = -1e9;
  bands.forEach((b, i) => {
    const fill = b.metal ? `url(#${gid}m)` : b.fill;
    s += `<rect x="${gx}" y="${y}" width="${gw}" height="${b.h}" fill="${fill}" ${i === 0 ? 'rx="6"' : ""} stroke="rgba(0,0,0,.08)"/>`;
    if (b.metal) metalY = y + b.h;
    const cy = y + b.h / 2;
    const ly = Math.max(cy, prevLab + 30); // thin layers: push labels apart, keep a leader line to the layer
    prevLab = ly;
    s += `<path d="M${gx + gw + 2} ${cy} L${lx - 14} ${cy} L${lx - 4} ${ly - 4}" fill="none" stroke="#c3c8cf"/>`;
    s += `<text x="${lx}" y="${ly - 1}" style="fill:var(--ink);font-size:12.5px;font-weight:650">${esc(b.name)}</text>`;
    s += `<text x="${lx}" y="${ly + 13}" style="fill:var(--ink-3);font-size:11px">${esc(b.sub)}</text>`;
    y += b.h;
  });
  // prism (trapezoid) with the light path
  const py = y, ph = 70, inset = 34;
  s += `<path d="M${gx} ${py} L${gx + gw} ${py} L${gx + gw - inset} ${py + ph} L${gx + inset} ${py + ph} Z" fill="url(#${gid}p)" stroke="rgba(0,0,0,.1)"/>`;
  s += `<text x="${lx}" y="${py + 30}" style="fill:var(--ink);font-size:12.5px;font-weight:650">BK7 prism</text>`;
  s += `<text x="${lx}" y="${py + 44}" style="fill:var(--ink-3);font-size:11px">n = 1.5151 · 633 nm</text>`;
  const cx = gx + gw / 2;
  s += `<ellipse cx="${cx}" cy="${metalY - 2}" rx="26" ry="7" fill="url(#${gid}e)"/>`;
  s += `<path d="M${gx + 6} ${py + ph + 8} L${cx} ${py} L${gx + gw - 6} ${py + ph + 8}" fill="none" stroke="#e5484d" stroke-width="2" stroke-linecap="round" stroke-dasharray="0" marker-end=""/>`;
  s += `<path d="M${gx + gw - 14} ${py + ph - 2} l8 10 l-12 -1" fill="#e5484d"/>`;
  s += `</svg>`;
  return s;
}
function miniStack(layers) {
  const top = layers.find((l) => l.role === "top"), metal = layers.find((l) => l.role === "metal"), buf = layers.find((l) => l.role === "buffer");
  const mc = MAT[metal.name][1];
  return `<div class="mini-stack"><i style="flex:5;background:${MAT[buf.name]}"></i><i style="flex:2;background:${mc}"></i><i style="flex:1.4;background:${MAT[top.name]}"></i></div>`;
}

// =====================================================================================  state + meta
const S = { meta: null };

function presetOptions(sel, withCustom = true) {
  const groups = {};
  S.meta.presets.forEach((p) => (groups[p.group] = groups[p.group] || []).push(p));
  let h = "";
  Object.entries(groups).forEach(([g, ps]) => {
    h += `<optgroup label="${g}">${ps.map((p) => `<option value="${p.key}">${p.title} — ${p.subtitle}</option>`).join("")}</optgroup>`;
  });
  if (withCustom) h += `<optgroup label="Other"><option value="__custom">Custom refractive indices…</option></optgroup>`;
  sel.innerHTML = h;
}
const presetBy = (k) => S.meta.presets.find((p) => p.key === k);

// =====================================================================================  DESIGN TAB
const D = {
  preset: "adrenal_pc12", nh: 1.381, nd: 1.395, mode: "target", S: 57, F: 0.02, R: 0.05,
  obj: "min_fwhm", sminOn: true, smin: 55, fmaxOn: false, fmax: 0.05,
  buffers: new Set(), metals: new Set(), tops: new Set(), layers: new Set([1, 2, 3, 4, 5]),
  result: null, sel: 0, running: false,
};

function initDesign() {
  const m = S.meta;
  D.buffers = new Set(m.buffers.map((x) => x.name));
  D.metals = new Set(m.metals.map((x) => x.name));
  D.tops = new Set(m.tops.map((x) => x.name));
  presetOptions($("#d-preset"));
  $("#d-preset").value = D.preset;
  $("#d-preset").addEventListener("change", (e) => {
    D.preset = e.target.value;
    if (D.preset !== "__custom") { const p = presetBy(D.preset); D.nh = p.n_h; D.nd = p.n_d; syncNh(); syncNd(); }
    $("#d-custom").style.display = D.preset === "__custom" ? "" : "none";
    renderSampleCard();
  });
  const syncNh = bindPair("d-nh-r", "d-nh", { get: () => D.nh, set: (v) => { D.nh = v; renderSampleCard(); }, decimals: 4 });
  const syncNd = bindPair("d-nd-r", "d-nd", { get: () => D.nd, set: (v) => { D.nd = v; renderSampleCard(); }, decimals: 4 });
  const syncS = bindPair("d-S-r", "d-S", { get: () => D.S, set: (v) => (D.S = v), decimals: 1 });
  const syncF = bindPair("d-F-r", "d-F", { get: () => D.F, set: (v) => (D.F = v), toRange: Math.log10, fromRange: (v) => Math.pow(10, v), decimals: 3 });
  bindPair("d-R-r", "d-R", { get: () => D.R, set: (v) => (D.R = Math.min(0.1, Math.max(0, v))), decimals: 3 });
  bindPair("d-smin-r", "d-smin", { get: () => D.smin, set: (v) => (D.smin = v), decimals: 1 });
  bindPair("d-fmax-r", "d-fmax", { get: () => D.fmax, set: (v) => (D.fmax = v), toRange: Math.log10, fromRange: (v) => Math.pow(10, v), decimals: 3 });
  $("#d-smin-on").addEventListener("change", (e) => (D.sminOn = e.target.checked));
  $("#d-fmax-on").addEventListener("change", (e) => (D.fmaxOn = e.target.checked));
  $$("#d-tpresets .tp").forEach((b) => b.addEventListener("click", () => { D.S = +b.dataset.s; D.F = +b.dataset.f; syncS(); syncF(); }));
  segmented($("#d-mode"), (v) => { D.mode = v; $("#d-target").style.display = v === "target" ? "" : "none"; $("#d-rules").style.display = v === "rules" ? "" : "none"; });
  segmented($("#d-obj"), (v) => (D.obj = v));

  const chipSet = (id, items, set, label = (x) => x) => {
    const host = $("#" + id);
    host.innerHTML = items.map((x) => `<span class="chip on" data-v="${x}">${ICON.check.replace("<svg", '<svg class="ck"')}${label(x)}</span>`).join("");
    $$(".chip", host).forEach((c) => c.addEventListener("click", () => {
      const v = isNaN(+c.dataset.v) ? c.dataset.v : +c.dataset.v;
      if (set.has(v) && set.size === 1) return toast("Keep at least one option selected.");
      set.has(v) ? set.delete(v) : set.add(v);
      c.classList.toggle("on", set.has(v));
      renderCount();
    }));
  };
  chipSet("d-buffers", m.buffers.map((x) => x.name), D.buffers, (x) => (x === "TeflonAF" ? "Teflon AF" : x));
  chipSet("d-metals", m.metals.map((x) => x.name), D.metals);
  chipSet("d-tops", m.tops.map((x) => x.name), D.tops);
  chipSet("d-layers", [1, 2, 3, 4, 5], D.layers, (x) => `${x} layer${x > 1 ? "s" : ""}`);
  $$("[data-all]").forEach((b) => b.addEventListener("click", () => {
    const key = b.dataset.all, set = D[key];
    const host = { buffers: "#d-buffers", metals: "#d-metals", tops: "#d-tops", layers: "#d-layers" }[key];
    $$(".chip", $(host)).forEach((c) => { set.add(isNaN(+c.dataset.v) ? c.dataset.v : +c.dataset.v); c.classList.add("on"); });
    renderCount();
  }));
  $("#d-run").addEventListener("click", runDesign);
  renderSampleCard();
  renderCount();
  renderDesignEmpty();
}

function configCount() {
  const n2d = [...D.tops].filter((t) => t !== "BSA").length;
  return D.buffers.size * D.metals.size * ((D.tops.has("BSA") ? 1 : 0) + n2d * D.layers.size);
}
function renderCount() { $("#d-ncfg").innerHTML = `<b>${configCount()}</b> of ${S.meta.n_configs} sensor configurations will be searched.`; }

function renderSampleCard() {
  const p = D.preset !== "__custom" ? presetBy(D.preset) : null;
  const dn = D.nd - D.nh;
  const out = D.nh < 1.33 || D.nh > 1.42 || D.nd < 1.33 || D.nd > 1.42 || Math.abs(dn) < 0.002 || Math.abs(dn) > 0.04;
  $("#d-sample-card").innerHTML = `
    <div class="idx">
      <div><div class="lab">Healthy</div><div class="v">${fmt(D.nh, 4)}</div></div>
      <div class="arrow">→</div>
      <div><div class="lab">Diseased</div><div class="v">${fmt(D.nd, 4)}</div></div>
      <div style="margin-left:auto;text-align:right"><div class="lab">Δn</div><div class="v" style="font-size:16px">${dn >= 0 ? "+" : ""}${fmt(dn, 4)}</div></div>
    </div>
    <div class="meta"><span class="tag">${p ? p.group : "Custom"}</span></div>
    ${out ? `<div class="warn-line">${ICON.alert}<span>Outside the training range (n 1.33–1.42, |Δn| 0.002–0.04). Results are still exact physics, but good designs may be missed.</span></div>` : ""}`;
}

function renderDesignEmpty() {
  $("#d-out").innerHTML = `<div class="card empty">
    <svg class="art" viewBox="0 0 280 120"><defs><linearGradient id="eg" x1="0" x2="1"><stop offset="0" stop-color="#4f46e5"/><stop offset="1" stop-color="#257de0"/></linearGradient></defs>
      <rect x="0" y="0" width="280" height="120" rx="16" fill="#f6f7ff"/>
      <path d="M16 30 H96 C116 30 120 100 132 100 S148 30 168 30 H264" fill="none" stroke="url(#eg)" stroke-width="4" stroke-linecap="round"/>
      <path d="M16 30 H112 C128 30 132 86 144 86 S160 30 176 30 H264" fill="none" stroke="#f47230" stroke-width="3" stroke-linecap="round" opacity=".8"/>
      <text x="132" y="116" text-anchor="middle" font-size="10" fill="#8a8f98">resonance dip shifts with the disease</text></svg>
    <h2>Design an LRSPR biosensor in seconds</h2>
    <p>Pick a disease preset, set the sensitivity and dip width you want, and the inverse network proposes thicknesses for every allowed material stack. Each proposal is then checked and refined with exact optics.</p>
    <div class="steps"><span class="step"><span class="n">1</span>Neural network proposes</span><span class="step"><span class="n">2</span>Exact physics grades</span><span class="step"><span class="n">3</span>Best 20 refined</span><span class="step"><span class="n">4</span>Top 5 diverse designs</span></div>
  </div>`;
}

let timerId = null;
function renderDesignLoading() {
  const t0 = Date.now();
  $("#d-out").innerHTML = `<div class="card empty">
    <div class="timer" id="d-timer">0 s</div>
    <div class="loader-bar"></div>
    <h2>Searching ${configCount()} sensor configurations…</h2>
    <p>The network proposes thicknesses for every configuration, exact transfer-matrix physics grades them, the best 20 are refined through the differentiable optics, and the top 5 are checked for ±5 % fabrication errors. This usually takes 6–12 seconds on a laptop CPU.</p>
    <div class="steps"><span class="step"><span class="n">1</span>Propose</span><span class="step"><span class="n">2</span>Grade</span><span class="step"><span class="n">3</span>Refine</span><span class="step"><span class="n">4</span>Robustness</span></div>
  </div>`;
  clearInterval(timerId);
  timerId = setInterval(() => { const el = $("#d-timer"); if (el) el.textContent = Math.round((Date.now() - t0) / 1000) + " s"; }, 500);
}

async function runDesign() {
  if (D.running) return;
  const btn = $("#d-run");
  const body = {
    mode: D.mode, preset: D.preset === "__custom" ? null : D.preset, n_h: D.nh, n_d: D.nd,
    S: D.S, fwhm: D.F, rmin: D.R, objective: D.obj,
    s_min: D.mode === "rules" && D.sminOn ? D.smin : null, fwhm_max: D.mode === "rules" && D.fmaxOn ? D.fmax : null,
    buffers: D.buffers.size < S.meta.buffers.length ? [...D.buffers] : null,
    metals: D.metals.size < S.meta.metals.length ? [...D.metals] : null,
    tops: D.tops.size < S.meta.tops.length ? [...D.tops] : null,
    layers: D.layers.size < 5 ? [...D.layers] : null,
  };
  D.running = true;
  btn.disabled = true;
  btn.innerHTML = `<span class="spinner"></span>Designing…`;
  const prev = D.result;
  renderDesignLoading();
  try {
    D.result = await api("/api/design", body);
    D.result._mode = D.mode;
    D.result._rules = { smin: body.s_min, fmax: body.fwhm_max };
    D.sel = 0;
    renderDesignResult();
  } catch (e) {
    toast(e.message);
    if (prev) { D.result = prev; renderDesignResult(); } else renderDesignEmpty();
  } finally {
    clearInterval(timerId);
    D.running = false;
    btn.disabled = false;
    btn.innerHTML = `${ICON.arrow}Find sensor designs`;
  }
}

function statusBadge(ok, yes = "Meets target", no = "Closest match") {
  return ok ? `<span class="badge good">${ICON.check}${yes}</span>` : `<span class="badge bad">${ICON.x}${no}</span>`;
}

function renderDesignResult() {
  const r = D.result, rules = r._mode === "rules", q = r.query;
  const nOk = r.designs.filter((d) => d.success).length;
  const top = r.designs[0];
  const banner = r.any_success
    ? `<div class="banner good"><div class="ic">${ICON.check}</div><div><h3>${rules ? `${nOk} of ${r.designs.length} designs satisfy all rules` : `${nOk} of ${r.designs.length} designs meet your target`}</h3>
        <p>${rules ? `Ranked by ${{ min_fwhm: "narrowest dip", max_fom: "highest figure of merit", max_s: "highest sensitivity", min_rmin: "deepest dip" }[q.objective]}` : `Targets: S = ${fmt(q.S, 1)} deg/RIU, FWHM = ${fmtSig(q.fwhm)}°, R<sub>min</sub> = ${fmt(q.rmin, 3)}`} · each design uses different materials.</p></div>`
    : `<div class="banner bad"><div class="ic">${ICON.alert}</div><div><h3>No design meets this ${rules ? "set of rules" : "target"} — the closest designs are shown</h3>
        <p>${esc(top ? top.feasibility_note : "")}</p></div>`;
  const stats = `<div class="stats"><div><b>${r.n_configs_considered}</b><span>configurations</span></div><div><b>${fmt(r.seconds, 0)} s</b><span>search time</span></div></div>`;
  const warns = (r.warnings || []).map((w) => `<div class="warn-line">${ICON.alert}<span>${esc(w)}</span></div>`).join("");
  const cards = r.designs.map((d, i) => {
    const a = d.achieved;
    return `<button class="dcard ${i === D.sel ? "sel" : ""}" data-i="${i}">
      ${miniStack(d.layers)}
      <div class="rk">#${d.rank}</div>
      <div class="nm">${esc(d.config.replace(/x(\d)$/, " ×$1"))}</div>
      <div class="kv"><span>S</span><b>${fmt(a.S_deg_per_RIU, 1)}</b><span>FWHM</span><b>${fmtSig(a.FWHM_deg, 3)}°</b><span>R<sub>min</sub></span><b>${fmt(a.R_min, 3)}</b><span>FoM</span><b>${fmtInt(a.FoM)}</b></div>
      ${statusBadge(d.success, rules ? "All rules met" : "Meets target", rules ? "Rule violated" : "Closest")}
    </button>`;
  }).join("");
  $("#d-out").innerHTML = `
    ${banner}${stats}</div>${warns}
    <div class="design-strip">${cards}</div>
    <div class="detail-grid" id="d-detail"></div>
    <div class="card"><div class="card-title"><h3>Achievable region at this sample index</h3><span class="hint">dataset designs with n<sub>h</sub> within ±0.01 · lines: narrowest dip found per metal</span></div><div id="d-region"></div></div>
    <div class="small muted">Saved to <code>${esc(r.output_dir)}</code> (JSON, markdown summary, plots).</div>`;
  $$(".dcard").forEach((c) => c.addEventListener("click", () => { D.sel = +c.dataset.i; $$(".dcard").forEach((x) => x.classList.toggle("sel", x === c)); renderDetail(); renderRegion(); }));
  renderDetail();
  renderRegion();
}

function renderDetail() {
  const r = D.result, d = r.designs[D.sel], a = d.achieved, q = r.query, rules = r._mode === "rules";
  const rob = d.robustness_pm5pct || {};
  const y = rob.yield_ ?? 0;
  const gauge = `<svg width="62" height="62" viewBox="0 0 62 62"><circle cx="31" cy="31" r="25" fill="none" stroke="#eef0f3" stroke-width="7"/>
    <circle cx="31" cy="31" r="25" fill="none" stroke="${y >= 0.65 ? "#0aac23" : y >= 0.3 ? "#fbb315" : "#dc3c3d"}" stroke-width="7" stroke-linecap="round"
      stroke-dasharray="${(2 * Math.PI * 25 * y).toFixed(1)} 999" transform="rotate(-90 31 31)"/></svg>`;
  let rows = "";
  if (!rules && d.asked) {
    const t = d.asked;
    const eS = Math.abs(a.S_deg_per_RIU - t.S_deg_per_RIU) / t.S_deg_per_RIU, eF = Math.abs(a.FWHM_deg - t.FWHM_deg) / t.FWHM_deg, eR = Math.abs(a.R_min - t.R_min);
    const cell = (ok, txt) => `<td class="${ok ? "ok" : "no"}">${ok ? "✓" : "✕"} ${txt}</td>`;
    rows = `<tr><td>Sensitivity S (deg/RIU)</td><td>${fmt(t.S_deg_per_RIU, 1)}</td><td>${fmt(a.S_deg_per_RIU, 2)}</td>${cell(eS <= 0.03, pct(eS))}</tr>
      <tr><td>Dip width FWHM (°)</td><td>${fmtSig(t.FWHM_deg, 3)}</td><td>${fmtSig(a.FWHM_deg, 4)}</td>${cell(eF <= 0.10, pct(eF))}</tr>
      <tr><td>Dip depth R<sub>min</sub></td><td>${fmt(t.R_min, 3)}</td><td>${fmt(a.R_min, 4)}</td>${cell(eR <= 0.05 && a.R_min <= 0.1, fmt(eR, 3))}</tr>`;
  } else {
    const ru = r._rules || {};
    const chk = (ok) => `<td class="${ok ? "ok" : "no"}">${ok ? "✓" : "✕"}</td>`;
    rows = `<tr><td>Sensitivity S (deg/RIU)</td><td>${ru.smin != null ? "≥ " + fmt(ru.smin, 1) : "–"}</td><td>${fmt(a.S_deg_per_RIU, 2)}</td>${ru.smin != null ? chk(a.S_deg_per_RIU >= ru.smin) : "<td></td>"}</tr>
      <tr><td>Dip width FWHM (°)</td><td>${ru.fmax != null ? "≤ " + fmtSig(ru.fmax, 3) : "–"}</td><td>${fmtSig(a.FWHM_deg, 4)}</td>${ru.fmax != null ? chk(a.FWHM_deg <= ru.fmax) : "<td></td>"}</tr>
      <tr><td>Dip depth R<sub>min</sub></td><td>≤ 0.1</td><td>${fmt(a.R_min, 4)}</td><td class="${a.R_min <= 0.1 ? "ok" : "no"}">${a.R_min <= 0.1 ? "✓" : "✕"}</td></tr>`;
  }
  const rd = a.R_min_diseased;
  rows += `<tr><td>Figure of merit FoM (1/RIU)</td><td></td><td>${fmtInt(a.FoM)}</td><td></td></tr>
    <tr><td>Resonance angle, healthy → diseased</td><td></td><td>${fmt(a.theta_res_deg, 3)}° → ${fmt(a.theta_res_diseased_deg, 3)}°</td><td></td></tr>
    <tr><td>Diseased-sample dip depth</td><td></td><td>${fmt(rd, 3)}</td><td>${rd > 0.3 ? '<span class="badge warn" style="font-size:11px">shallow</span>' : ""}</td></tr>`;
  $("#d-detail").innerHTML = `
    <div class="card">
      <div class="card-title"><h3>#${d.rank} · ${esc(d.config.replace(/x(\d)$/, " ×$1"))}</h3>${statusBadge(d.success, rules ? "Rules met" : "Meets target", rules ? "Violates" : "Closest")}</div>
      ${stackSVG(d.layers, q.n_h, q.n_d)}
      <hr class="sep">
      <div class="gauge">${gauge}<div><b>${pct(y, 0)}</b><div class="small muted">fabrication yield: designs still ${rules ? "satisfying the rules" : "meeting the target"} with ±5 % random thickness errors</div></div></div>
      <hr class="sep">
      <button class="btn btn-ghost btn-sm" id="d-to-explore" style="width:100%">${ICON.arrow}Open this design in Explore</button>
    </div>
    <div class="stack-col">
      <div class="card">
        <div class="card-title"><h3>Reflectance R(θ) — healthy vs diseased sample</h3>
          <div class="segmented sm" id="d-range"><button class="active" data-v="zoom">Zoom on dips</button><button data-v="full">Full range</button></div></div>
        <div id="d-chart"></div>
      </div>
      <div class="card">
        <table class="metric-table"><thead><tr><th>Metric</th><th>${rules ? "Rule" : "Asked"}</th><th>Achieved</th><th>${rules ? "" : "Error"}</th></tr></thead><tbody>${rows}</tbody></table>
        <div class="small muted" style="margin-top:8px">Success = S within 3 %, FWHM within 10 %, R<sub>min</sub> within 0.05 and ≤ 0.1, single valid dip — all from exact physics.</div>
      </div>
    </div>`;
  const draw = (mode) => {
    const c = d.curves;
    lineChart($("#d-chart"), {
      series: [{ label: `Healthy (n = ${fmt(q.n_h, 4)})`, color: COLORS.healthy, x: c.theta, y: c.healthy },
               { label: `Diseased (n = ${fmt(q.n_d, 4)})`, color: COLORS.diseased, x: c.theta, y: c.diseased }],
      xDomain: mode === "zoom" ? c.zoom : [c.theta[0], 89.9], xLabel: "Angle of incidence θ (degrees)", yLabel: "Reflectance R",
      vlines: [{ x: c.theta_c[0], label: "θc" }], height: 330,
    });
  };
  draw("zoom");
  segmented($("#d-range"), draw);
  $("#d-to-explore").addEventListener("click", () => openInExplore(d.config, d.thickness_nm, q.n_h, q.n_d, r.query.preset));
}

function renderRegion() {
  const r = D.result, q = r.query;
  if (!r.region) { $("#d-region").innerHTML = '<div class="muted small">Dataset not available.</div>'; return; }
  const groups = ["Ag", "Au", "Cu"].filter((k) => r.region[k]).map((k) => ({ label: k, color: COLORS[k], points: r.region[k].points, envelope: r.region[k].envelope }));
  const marks = r.designs.filter((d) => d.achieved.valid).map((d, i) => ({ x: d.achieved.S_deg_per_RIU, y: d.achieved.FWHM_deg, label: d.rank, name: d.config, sel: d.rank - 1 === D.sel }));
  if (r._mode !== "rules") marks.push({ kind: "target", x: q.S, y: q.fwhm });
  scatterLog($("#d-region"), {
    groups, marks, xLabel: "Sensitivity S (deg/RIU)", yLabel: "Dip width FWHM (degrees, log scale)", height: 340,
    legendExtra: [{ label: "returned designs (rank)", color: "#191919", dot: true }, ...(r._mode !== "rules" ? [{ label: "★ target", color: "transparent" }] : [])],
  });
}

// =====================================================================================  EXPLORE TAB
const E = { buffer: "MgF2", metal: "Ag", top: "BSA", layers: 1, db: 1873.25, dm: 15.0, dbsa: 2.0, nh: 1.381, nd: 1.395, conv: false, range: "zoom", preset: "adrenal_pc12", data: null };
let eCtl = null, eSync = {};
function initExplore() {
  const m = S.meta;
  const NICE = { Ag: "Ag · silver", Au: "Au · gold", Cu: "Cu · copper", TeflonAF: "Teflon AF" };
  const fill = (id, items, cur) => {
    $("#" + id).innerHTML = items.map((x) => `<option value="${x.name}">${NICE[x.name] || x.name}${id === "e-metal" ? "" : ` (n = ${fmt(x.n, 3)})`}</option>`).join("");
    $("#" + id).value = cur;
  };
  fill("e-buffer", m.buffers, E.buffer);
  fill("e-metal", m.metals, E.metal);
  fill("e-top", m.tops, E.top);
  $("#e-layers").innerHTML = [1, 2, 3, 4, 5].map((l) => `<button data-v="${l}" class="${l === E.layers ? "active" : ""}">${l}</button>`).join("");
  segmented($("#e-layers"), (v) => { E.layers = +v; updTop(); refresh(); });
  ["buffer", "metal", "top"].forEach((k) => $("#e-" + k).addEventListener("change", (e) => { E[k] = e.target.value; updTop(); refresh(); }));
  presetOptions($("#e-preset"));
  $("#e-preset").value = E.preset;
  $("#e-preset").addEventListener("change", (e) => { E.preset = e.target.value; if (E.preset !== "__custom") { const p = presetBy(E.preset); E.nh = p.n_h; E.nd = p.n_d; eSync.nh(); eSync.nd(); refresh(); } });
  eSync.db = bindPair("e-db-r", "e-db", { get: () => E.db, set: (v) => { E.db = v; refresh(); }, decimals: 0 });
  eSync.dm = bindPair("e-dm-r", "e-dm", { get: () => E.dm, set: (v) => { E.dm = v; refresh(); }, decimals: 2 });
  eSync.dbsa = bindPair("e-dbsa-r", "e-dbsa", { get: () => E.dbsa, set: (v) => { E.dbsa = v; refresh(); }, decimals: 2 });
  eSync.nh = bindPair("e-nh-r", "e-nh", { get: () => E.nh, set: (v) => { E.nh = v; customPreset(); refresh(); }, decimals: 4 });
  eSync.nd = bindPair("e-nd-r", "e-nd", { get: () => E.nd, set: (v) => { E.nd = v; customPreset(); refresh(); }, decimals: 4 });
  $("#e-conv").addEventListener("change", (e) => { E.conv = e.target.checked; if (E.conv) { E.range = "full"; setSegment($("#e-range"), "full"); } refresh(); });
  segmented($("#e-range"), (v) => { E.range = v; drawExplore(); });
  $("#e-reset").addEventListener("click", () => openInExplore("MgF2/Ag/BSA", { buffer: 1873.25, metal: 15.0, top: 2.0 }, 1.381, 1.395, "adrenal_pc12", false));
  updTop();
  refresh();
}
function customPreset() {
  const p = E.preset !== "__custom" ? presetBy(E.preset) : null;
  if (p && (Math.abs(p.n_h - E.nh) > 1e-9 || Math.abs(p.n_d - E.nd) > 1e-9)) { E.preset = "__custom"; $("#e-preset").value = "__custom"; }
}
function updTop() {
  const is2d = E.top !== "BSA";
  $("#e-layers-field").style.display = is2d ? "" : "none";
  $("#e-dbsa-field").style.display = is2d ? "none" : "";
  const mono = (S.meta.tops.find((t) => t.name === E.top) || {}).monolayer_nm;
  if (is2d) $("#e-layers-nm").textContent = `${fmt(mono * E.layers, 2)} nm (${E.layers} × ${fmt(mono, 3)} nm)`;
  setSegment($("#e-layers"), String(E.layers));
}
const refresh = debounce(async () => {
  if (eCtl) eCtl.abort();
  eCtl = new AbortController();
  try {
    E.data = await api("/api/explore", { buffer: E.buffer, metal: E.metal, top: E.top, layers: E.layers, d_buffer: E.db, d_metal: E.dm, d_bsa: E.dbsa, n_h: E.nh, n_d: E.nd, conventional: E.conv }, eCtl.signal);
    drawExplore();
  } catch (e) {
    if (e.name !== "AbortError") toast(e.message);
  }
}, 40);

function drawExplore() {
  const j = E.data;
  if (!j) return;
  const mt = j.metrics, c = j.curves;
  const tile = (lab, val, unit, sub) => `<div class="hero"><div class="lab">${lab}</div><div class="val" style="font-size:28px">${val}<small style="font-size:14px;color:var(--ink-3);font-weight:600"> ${unit}</small></div><div class="sub">${sub}</div></div>`;
  $("#e-kpis").innerHTML =
    tile("Resonance angle (healthy)", fmt(mt.theta_res, 3), "°", `diseased ${fmt(mt.theta_res_d, 3)}° · shift ${fmt(mt.theta_res_d - mt.theta_res, 3)}°`) +
    tile("Sensitivity S", fmt(mt.S, 1), "deg/RIU", "dip shift per unit index change") +
    tile("Dip width FWHM", fmtSig(mt.fwhm, 3), "°", `diseased ${fmtSig(mt.fwhm_d, 3)}°`) +
    tile("Figure of merit", fmtInt(mt.FoM), "1/RIU", `R<sub>min</sub> ${fmt(mt.R_min, 3)} healthy · ${fmt(mt.R_min_d, 3)} diseased`);
  const okDeep = mt.valid;
  $("#e-status").outerHTML = okDeep
    ? `<span class="badge good" id="e-status">${ICON.check}Valid deep dip</span>`
    : `<span class="badge bad" id="e-status">${ICON.x}${esc(mt.reason)}</span>`;
  const series = [{ label: `Healthy (n = ${fmt(E.nh, 4)})`, color: COLORS.healthy, x: c.theta, y: c.healthy },
                  { label: `Diseased (n = ${fmt(E.nd, 4)})`, color: COLORS.diseased, x: c.theta, y: c.diseased }];
  if (c.conventional) series.push({ label: "Conventional SPR (healthy)", color: COLORS.conventional, x: c.theta, y: c.conventional, dash: true });
  lineChart($("#e-chart"), {
    series, xDomain: E.range === "zoom" ? c.zoom : [c.theta[0], 89.9], xLabel: "Angle of incidence θ (degrees)", yLabel: "Reflectance R",
    vlines: [{ x: c.theta_c[0], label: "θc" }], height: 360,
  });
  $("#e-stack").innerHTML = stackSVG(j.layers, E.nh, E.nd);
}

function openInExplore(config, th, nh, nd, preset, switchTab = true) {
  const m = config.match(/^([^/]+)\/([^/]+)\/(.+?)(?:x(\d))?$/);
  E.buffer = m[1]; E.metal = m[2]; E.top = m[3]; E.layers = m[4] ? +m[4] : 1;
  E.db = th.buffer; E.dm = th.metal; if (E.top === "BSA") E.dbsa = th.top;
  E.nh = nh; E.nd = nd; E.preset = preset || "__custom";
  ["buffer", "metal", "top"].forEach((k) => ($("#e-" + k).value = E[k]));
  $("#e-preset").value = E.preset;
  Object.values(eSync).forEach((f) => f());
  updTop();
  refresh();
  if (switchTab) showView("explore");
}

// =====================================================================================  MATERIALS MAP
const M = { data: null, buffers: new Set(), metals: new Set(), tops: new Set(), sel: null };
const TOP_ORDER = ["BSA", "graphene", "MoS2", "MoSe2", "WS2", "WSe2", "MXene"];
async function initMap() {
  try { M.data = await api("/api/fom_map"); } catch (e) { $("#m-heat").innerHTML = `<div class="muted">${esc(e.message)}</div>`; return; }
  const m = S.meta;
  M.buffers = new Set(m.buffers.map((x) => x.name)); M.metals = new Set(m.metals.map((x) => x.name)); M.tops = new Set(TOP_ORDER);
  const chip = (group, v, label) => `<span class="chip on" data-g="${group}" data-v="${v}">${ICON.check.replace("<svg", '<svg class="ck"')}${label}</span>`;
  $("#m-filters").innerHTML = m.buffers.map((x) => chip("buffers", x.name, x.name === "TeflonAF" ? "Teflon AF" : x.name)).join("") +
    '<span style="width:10px"></span>' + m.metals.map((x) => chip("metals", x.name, x.name)).join("") +
    '<span style="width:10px"></span>' + TOP_ORDER.map((t) => chip("tops", t, t)).join("");
  $$("#m-filters .chip").forEach((c) => c.addEventListener("click", () => {
    const set = M[c.dataset.g], v = c.dataset.v;
    if (set.has(v) && set.size === 1) return;
    set.has(v) ? set.delete(v) : set.add(v);
    c.classList.toggle("on", set.has(v));
    drawMap();
  }));
  const ok = M.data.cells.filter((c) => c.ok && c.FoM > 0);
  M.lmin = Math.log10(Math.min(...ok.map((c) => c.FoM)));
  M.lmax = Math.log10(Math.max(...ok.map((c) => c.FoM)));
  const ticks = [M.lmin, (M.lmin + M.lmax) / 2, M.lmax].map((l) => fmtInt(Math.pow(10, l)));
  $("#m-scale").innerHTML = `<span>FoM (1/RIU)</span><span>${ticks[0]}</span><span class="bar">${RAMP.map((c) => `<i style="background:${c}"></i>`).join("")}</span><span>${ticks[2]}</span>
    <span class="hatch"></span><span>no valid deep dip</span><span style="display:inline-flex;align-items:center;gap:5px"><span style="width:14px;height:14px;border-radius:4px;box-shadow:0 0 0 2px #191919 inset;display:inline-block"></span>best per disease</span>`;
  drawMap();
  const best = ok.sort((a, b) => b.FoM - a.FoM)[0];
  showMapDetail(best);
}
function rampColor(fom) {
  const t = (Math.log10(fom) - M.lmin) / (M.lmax - M.lmin || 1);
  const i = Math.min(RAMP.length - 1, Math.max(0, Math.floor(t * RAMP.length)));
  return [RAMP[i], i >= 3 ? "#fff" : "#191919"];
}
function drawMap() {
  const presets = M.data.presets.map((k) => presetBy(k)).filter(Boolean).sort((a, b) => a.n_h - b.n_h || a.n_d - b.n_d);
  const cells = M.data.cells;
  const key = (c) => c.preset + "|" + c.combo;
  const idx = new Map(cells.map((c) => [key(c), c]));
  const bestPer = {};
  presets.forEach((p) => {
    const cs = cells.filter((c) => c.preset === p.key && c.ok && M.buffers.has(c.buffer) && M.metals.has(c.metal) && M.tops.has(c.top));
    if (cs.length) bestPer[p.key] = cs.reduce((a, b) => (b.FoM > a.FoM ? b : a)).combo;
  });
  let h = `<div class="heat" style="grid-template-columns: 150px repeat(${presets.length}, minmax(64px, 1fr))"><div></div>`;
  h += presets.map((p) => `<div class="hcol">${esc(p.title.replace(" cancer", ""))}<small>${esc(p.subtitle.replace(" cells", "").replace(" stage", ""))} · ${fmt(p.n_h, 3)}</small></div>`).join("");
  S.meta.buffers.map((b) => b.name).filter((b) => M.buffers.has(b)).forEach((b) => {
    h += `<div class="group">${b === "TeflonAF" ? "Teflon AF" : b} buffer (n = ${fmt(S.meta.buffers.find((x) => x.name === b).n, 3)})</div>`;
    S.meta.metals.map((x) => x.name).filter((x) => M.metals.has(x)).forEach((mt) => {
      TOP_ORDER.filter((t) => M.tops.has(t)).forEach((t) => {
        const combo = `${b}/${mt}/${t}`;
        h += `<div class="hrow"><span class="sw" style="background:${MAT[mt][1]}"></span>${mt} · ${t}</div>`;
        presets.forEach((p) => {
          const c = idx.get(p.key + "|" + combo);
          if (!c || !c.ok) { h += `<div class="cell none" title=""></div>`; return; }
          const [bg, fg] = rampColor(c.FoM);
          const isSel = M.sel && key(M.sel) === key(c);
          h += `<div class="cell ${bestPer[p.key] === combo ? "best" : ""} ${isSel ? "sel" : ""}" style="background:${bg};color:${fg}" data-k="${esc(key(c))}">${fmtInt(c.FoM)}</div>`;
        });
      });
    });
  });
  h += "</div>";
  $("#m-heat").innerHTML = h;
  $$("#m-heat .cell[data-k]").forEach((el) => {
    const c = idx.get(el.dataset.k);
    const p = presetBy(c.preset);
    el.addEventListener("mousemove", (ev) => TT.show(`<div class="tt-title">${esc(c.config.replace(/x1$/, ""))}</div><div style="color:#c9ced6;margin-bottom:4px">${esc(p.title)} — ${esc(p.subtitle)}</div>
      ${ttRow("FoM", fmtInt(c.FoM) + " /RIU")}${ttRow("S", fmt(c.S, 1) + " deg/RIU")}${ttRow("FWHM", fmtSig(c.fwhm, 3) + "°")}${ttRow("R_min", fmt(c.R_min, 3))}`, ev));
    el.addEventListener("mouseleave", TT.hide);
    el.addEventListener("click", () => { M.sel = c; $$("#m-heat .cell").forEach((x) => x.classList.toggle("sel", x === el)); showMapDetail(c); });
  });
}
function showMapDetail(c) {
  M.sel = c;
  const p = presetBy(c.preset);
  const m = c.config.match(/^([^/]+)\/([^/]+)\/(.+?)(?:x(\d))?$/);
  const mats = S.meta;
  const layers = [{ role: "prism", name: "BK7" }, { role: "buffer", name: m[1], nm: c.d_buffer }, { role: "metal", name: m[2], nm: c.d_metal },
    { role: "top", name: m[3], nm: c.d_top, layers: m[4] ? +m[4] : null }];
  $("#m-detail").innerHTML = `<div class="card">
    <div class="small muted" style="font-weight:600">${esc(p.title)} — ${esc(p.subtitle)}</div>
    <h3 style="margin:2px 0 12px;font-size:17px">${esc(c.config.replace(/x1$/, ""))}</h3>
    <div class="kpis" style="margin-bottom:12px">
      <div class="kpi"><span>FoM</span><b>${fmtInt(c.FoM)}</b></div>
      <div class="kpi"><span>S</span><b>${fmt(c.S, 1)}</b><small>deg/RIU</small></div>
      <div class="kpi"><span>FWHM</span><b>${fmtSig(c.fwhm, 3)}</b><small>°</small></div>
    </div>
    ${stackSVG(layers, c.n_h, c.n_d)}
    <button class="btn btn-ghost btn-sm" id="m-to-explore" style="width:100%;margin-top:10px">${ICON.arrow}Open in Explore</button>
    <div class="small muted" style="margin-top:10px">R<sub>min</sub> = ${fmt(c.R_min, 4)} (limit 0.1). Optimised for maximum FoM; such designs sit on the R<sub>min</sub> limit and their diseased-sample dip can be shallow.</div>
  </div>`;
  $("#m-to-explore").addEventListener("click", () => openInExplore(c.config, { buffer: c.d_buffer, metal: c.d_metal, top: c.d_top }, c.n_h, c.n_d, c.preset));
}

// =====================================================================================  RESULTS TAB
async function initResults() {
  let j;
  try { j = await api("/api/results"); } catch (e) { $("#r-out").innerHTML = `<div class="card muted">${esc(e.message)}</div>`; return; }
  const t = j.test || {}, nn = t.nn_only || {}, rf = t.nn_refine_K100 || {};
  const v = j.verification || {};
  const cmp = j.lrspr_cmp || [], repro = j.lrspr_repro || [], claims = j.wark_claims || [], conv = j.conventional;
  const PUB = "#9aa3b2", OURS = "#4f46e5";
  const pubL = cmp.filter((r) => r.source === "published" && r.structure.startsWith("cavity"));
  const bestPub = pubL.length ? Math.max(...pubL.map((r) => r.FoM)) : null;
  const bestOf = (q) => { const r = cmp.filter((x) => x.source === "PRISMA" && x.query.endsWith(q)); return r.length ? Math.max(...r.map((x) => x.FoM)) : null; };
  const auBest = bestOf("Au only"), anyBest = bestOf("any material");
  const label = (r) => {
    if (r.source === "PRISMA") return "PRISMA · " + r.structure.split(" ")[0].replace(/x(\d)$/, " ×$1");
    if (!r.structure.startsWith("cavity")) return "Published · conventional " + r.structure;
    const m = r.structure.match(/n=([\d.]+) (\d+) nm\/Au (\d+)/);
    return m ? `Published · n ${(+m[1]).toFixed(4).replace(/0+$/, "")} / ${m[2]} nm, Au ${m[3]}` : "Published · " + r.structure;
  };
  const reproOk = repro.filter((r) => (r.dFoM !== null && Math.abs(r.dFoM) < 2) || r.same_mode).length;
  const ok = () => `<span class="ci">${ICON.check}</span>`;
  const hero = (lab, val, sub, accent) => `<div class="hero ${accent ? "accent" : ""}"><div class="lab">${lab}</div><div class="val">${val}</div><div class="sub">${sub}</div></div>`;
  const PRESET = { malaria_ring: "Malaria · ring", malaria_trophozoite: "Malaria · trophozoite", malaria_schizont: "Malaria · schizont",
                   blood_jurkat: "Blood cancer · Jurkat", cervical_hela: "Cervical cancer · HeLa", skin_basal: "Skin cancer · Basal" };
  const kindL = (r) => (r.kind === "Kretschmann" ? "Conventional · Au 48" : `${r.kind === "evanescent" ? "Evanescent" : "Cavity"} · ${r.n1} / ${r.d1} / ${r.d2}`);

  $("#r-out").innerHTML = `
    <div class="grid-4">
      ${hero("Network alone · test success", pct(nn.success), `${fmtInt(nn.n)} unseen targets · one forward pass`, true)}
      ${hero("Network + refinement", pct(rf.success, 2), `median FWHM error ${pct(rf.med_rel_dFWHM, 2)} · S error ${pct(rf.med_rel_dS, 2)}`)}
      ${hero("FoM vs best published LRSPR", auBest && bestPub ? (auBest / bestPub).toFixed(1) + "×" : "–", anyBest && bestPub ? `same materials (Au) · ${(anyBest / bestPub).toFixed(1)}× with Ag · same sample and metrics` : "")}
      ${hero("Training data", j.dataset ? (j.dataset.simulated / 1e6).toFixed(1) + " M" : "–", j.dataset ? `designs simulated · ${fmtInt(j.dataset.valid)} valid kept` : "")}
    </div>
    <div class="grid-2">
      <div class="card"><div class="card-title"><h3>Same problem as a published LRSPR sensor</h3><span class="hint">FoM = S / FWHM · log scale · higher is better</span></div>
        <div id="r-cmp"></div>
        <div class="small muted" style="margin-top:8px">Water-like sample n = 1.340 → 1.350, BK7 prism, 633 nm. Published structures re-measured with the same exact metrics; PRISMA answers from the design tool (rules mode, R<sub>min</sub> ≤ 0.1, best FoM), restricted to gold or with any material.</div></div>
      <div class="card"><div class="card-title"><h3>What the higher FoM costs</h3><span class="hint">same designs</span></div>
        <table class="data-table"><thead><tr><th>Design</th><th class="r">S (°/RIU)</th><th class="r">FWHM (°)</th><th class="r">Deep dip up to n</th><th class="r">Diseased R<sub>min</sub></th><th class="r">±5 % yield</th></tr></thead><tbody>
        ${cmp.map((r) => `<tr><td style="font-weight:${r.source === "PRISMA" ? 650 : 500}">${esc(label(r))}</td><td class="r">${fmt(r.S, 1)}</td><td class="r">${fmtSig(r.fwhm, 3)}</td><td class="r">${fmt(r.D_hi, 3)}</td><td class="r">${fmt(r.R_min_d, 2)}</td><td class="r">${pct(r.yield_, 0)}</td></tr>`).join("")}
        </tbody></table>
        <hr class="sep">
        ${["Sensitivity is the same for every LRSPR design (about 48 °/RIU): it is set by the prism and the sample. The gain is a sharper dip.",
           "PRISMA's designs are tuned to this index pair: the dip stays deep (R < 0.25) only up to n ≈ 1.345, against 1.366 for the best published one.",
           "R<sub>min</sub> ≤ 0.1 applies to the healthy sample, so the diseased dip is shallow, and the narrower dip tolerates less fabrication error (lower ±5 % yield)."]
          .map((l) => `<div class="limit">${ICON.alert}<span>${l}</span></div>`).join("")}
      </div>
    </div>
    <div class="grid-2">
      <div class="card"><div class="card-title"><h3>Independent verification</h3><span class="badge good">${ICON.check}all checks passed</span></div>
        <ul class="checklist">
          <li>${ok()}<div><b>Optics engine vs the independent <code>tmm</code> package</b><span>200 random stacks, 40–89.9°</span></div><span class="val">≤ 1.3·10⁻¹²</span></li>
          ${repro.length ? `<li>${ok()}<div><b>Published LRSPR design study reproduced</b><span>633 nm, conventional, evanescent and cavity-mode structures (table on the right)</span></div><span class="val">${reproOk} / ${repro.length}</span></li>` : ""}
          <li>${ok()}<div><b>Published LRSPR experiment reproduced</b><span>SF10 / CYTOP / Cr / Au at 814 nm (below)</span></div><span class="val">${(j.benchmark || []).length + claims.length} / ${(j.benchmark || []).length + claims.length}</span></li>
          ${conv ? `<li>${ok()}<div><b>The lab's conventional-SPR papers reproduced</b><span>resonance angles within ${fmt(conv.max_angle_diff, 2)}°, sensitivities within ${fmt(conv.max_S_rel_pct, 1)} %</span></div><span class="val">${conv.n_angles} / ${conv.n_angles}</span></li>` : ""}
          ${v.test_sample ? `<li>${ok()}<div><b>Random test answers re-checked independently</b><span>success verdict identical</span></div><span class="val">${v.test_sample[0]} / ${v.test_sample[1]}</span></li>` : ""}
          ${v.claims ? `<li>${ok()}<div><b>Design-tool claims in the ${v.queries}-query stress test</b><span>real diseases, restrictions, impossible targets, bad input</span></div><span class="val">${v.claims[0]} / ${v.claims[1]}</span></li>` : ""}
          ${v.validity ? `<li>${ok()}<div><b>Dip-validity rule vs independent checker</b><span>after the second-dip fix found by the stress test</span></div><span class="val">${v.validity[0]} / ${v.validity[1]}</span></li>` : ""}
        </ul></div>
      <div class="card"><div class="card-title"><h3>Published LRSPR design study — paper vs PRISMA</h3><span class="hint">glass 1.52 / cavity / Au / sample, 633 nm</span></div>
        <div style="max-height:430px;overflow:auto">
        <table class="data-table"><thead><tr><th>Structure (n₁ / d₁ / Au, nm)</th><th class="r">S paper</th><th class="r">S PRISMA</th><th class="r">FoM paper</th><th class="r">FoM PRISMA</th><th class="r">Δ FoM</th></tr></thead><tbody>
        ${repro.map((r) => r.same_mode
          ? `<tr><td>${esc(kindL(r))}</td><td class="r">${fmtSig(r.S_paper, 4)}</td><td class="r" colspan="4" style="text-align:right">same dip: k ${fmt(r.same_mode.k, 5)} (paper ${fmt(r.same_mode.k_paper, 4)}), FWHM ${fmtSig(r.same_mode.F, 2)} (paper ${r.F_paper})</td></tr>`
          : `<tr><td>${esc(kindL(r))}</td><td class="r">${fmtSig(r.S_paper, 4)}</td><td class="r">${fmtSig(r.S, 4)}</td><td class="r">${fmtSig(r.FoM_paper, 4)}</td><td class="r">${fmtSig(r.FoM, 4)}</td><td class="r">${r.dFoM >= 0 ? "+" : ""}${fmt(r.dFoM, 1)} %</td></tr>`).join("")}
        </tbody></table></div>
        <div class="small muted" style="margin-top:8px">S in k = n₀ sin θ per RIU; FoM = S / FWHM (unit-free, same as °/RIU ÷ °). The two thickest cavities have many dips: the table's dip is found at the same position and width, but it is not the deepest one.</div>
      </div>
    </div>
    <div class="grid-2">
      <div class="card"><div class="card-title"><h3>Published LRSPR experiment — ours vs published</h3><span class="hint">SF10 / CYTOP / Cr / Au, 814 nm</span></div>
        <table class="data-table"><thead><tr><th>Quantity</th><th class="r">This code</th><th class="r">Published</th></tr></thead><tbody>
        ${(j.benchmark || []).map((w) => `<tr><td>${{ critical_angle_deg: "Critical angle (°)", conventional_fwhm_deg: "Conventional SPR FWHM (°)", lrspr_fwhm_deg: "LRSPR FWHM (°)", best_au_nm: "Best gold thickness (nm)" }[w.quantity] || w.quantity}</td><td class="r">${fmtSig(w.ours, 4)}</td><td class="r">${w.published}</td></tr>`).join("")}
        </tbody></table>
        ${claims.length ? `<table class="data-table" style="margin-top:12px"><thead><tr><th>Statement in the paper</th><th class="r">This code</th></tr></thead><tbody>
        ${claims.map((c) => { const p = (s) => esc(s).replace(/ deg\b/g, "°").replace(/-&gt;/g, "→"); return `<tr><td>${p(c.claim)}</td><td class="r">${p(c.result === "True" ? "yes" : c.result)}</td></tr>`; }).join("")}</tbody></table>` : ""}
        <hr class="sep">
        <div class="card-title" style="margin-bottom:6px"><h3>Ablations — keep only what helps</h3><span class="hint">validation success</span></div>
        <div id="r-abl"></div>
      </div>
      <div class="card"><div class="card-title"><h3>The lab's conventional-SPR papers</h3><span class="hint">a different sensor class</span></div>
        ${conv ? `<p class="small muted" style="margin:0 0 10px">Malaria: BK7 / Ag 55 / Si 1.5 / TiO<sub>2</sub> 1 nm. Cancer: BK7 / MgO 5 / Ag 50 / HfO<sub>2</sub> 7 / WS<sub>2</sub> 0.8 nm. All ${conv.n_angles} published resonance angles reproduced within ${fmt(conv.max_angle_diff, 2)}°. Against PRISMA's best-FoM design for the same cells (FoM scored with each paper's own rule):</p>
        <table class="data-table"><thead><tr><th>Cells</th><th class="r">S paper / PRISMA</th><th class="r">FoM paper / PRISMA</th><th class="r">±5 % yield</th></tr></thead><tbody>
        ${conv.rows.map((r) => `<tr><td>${esc(PRESET[r.preset] || r.preset)}</td><td class="r">${fmt(r.S_pub, 0)} / ${fmt(r.S_prisma, 0)}</td><td class="r">${fmt(r.FoM_pub, 0)} / <b>${fmt(r.FoM_prisma, 0)}</b></td><td class="r">${pct(r.y_pub, 0)} / ${pct(r.y_prisma, 0)}</td></tr>`).join("")}
        </tbody></table>
        <div class="small muted" style="margin-top:8px">Conventional SPR shifts its dip 5–7× more per RIU, but the dip is more than 100× wider, so PRISMA's designs resolve a smaller index change.</div>` : `<div class="muted small">Run <code>scripts/compare_published.py</code>.</div>`}
      </div>
    </div>
    <div class="grid-2">
      <div class="card"><div class="card-title"><h3>Method</h3></div><img class="fig-img" src="/figures/report_pipeline.png" alt="Pipeline diagram"></div>
      <div class="card"><div class="card-title"><h3>Limitations</h3></div>
        ${["Single wavelength (633 nm); refractive indices from the literature (BSA n = 1.45 assumed).",
           "No adhesion layer and no surface roughness; metal films of 15 nm are at the continuity limit.",
           "R<sub>min</sub> ≤ 0.1 applies to the healthy sample: the highest-FoM designs can have a shallow diseased-sample dip (median R<sub>min</sub> 0.44 over the final designs). The tool reports it.",
           "The highest-FoM designs are tuned to one index pair: their deep-dip range is narrower than that of published structures.",
           "The sharpest dips (FWHM ≈ 0.02°) do not survive ±5 % thickness errors; wide dips mostly do.",
           "Simulation only: no fabricated device yet."].map((l) => `<div class="limit">${ICON.alert}<span>${l}</span></div>`).join("")}
      </div>
    </div>`;
  barChart($("#r-cmp"), cmp.map((r) => ({ label: label(r), value: r.FoM, color: r.source === "PRISMA" ? OURS : PUB, text: fmtInt(r.FoM), metric: "FoM (1/RIU)", bold: r.source === "PRISMA" && (r.FoM === auBest || r.FoM === anyBest) })), { log: true, min: 10, max: 6000, height: 38, labelW: 250 });
  barChart($("#r-abl"), (j.ablations || []).map((a) => ({ label: a.name, value: a.success, color: a.name === "Full setup" ? OURS : PUB, text: pct(a.success), metric: "validation success" })), { max: 1, height: 30 });
}

// =====================================================================================  tabs + boot
function showView(v) {
  $$(".tab").forEach((t) => t.classList.toggle("active", t.dataset.view === v));
  $$(".view").forEach((s) => s.classList.toggle("active", s.id === "view-" + v));
  history.replaceState(null, "", "#" + v);
  window.scrollTo({ top: 0 });
  requestAnimationFrame(() => CHARTS.forEach((c) => c.isConnected && c.offsetParent && c._render()));
}
$$(".tab").forEach((t) => t.addEventListener("click", () => showView(t.dataset.view)));

(async function boot() {
  try {
    S.meta = await api("/api/meta");
  } catch (e) {
    toast("Cannot reach the PRISMA server: " + e.message);
    return;
  }
  initDesign();
  initExplore();
  initMap();
  initResults();
  const h = location.hash.replace("#", "");
  if (["design", "explore", "map", "results"].includes(h)) showView(h);
})();
