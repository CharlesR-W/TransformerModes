// Primer figures: Layer states figures (prefixes, n90).
// Each renderer is `async (figure, body) => ({ draw, pause? })`: build the DOM inside `body` once, and make `draw()`
// lay it out for the current size and theme (it is called again on resize, theme change and when scrolled back into view).
// Data: assets/primer/hk/prefixes.json and n90.json, written by xsite/gen_primer_hk.py from the Layer states pack (hk/).
import { svgElement, loadAsset } from "./util.js";

const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const hexRgb = h => { const s = h.replace("#", ""); const v = parseInt(s.length === 3 ? s.replace(/./g, c => c + c) : s, 16); return [v >> 16 & 255, v >> 8 & 255, v & 255]; };
const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const tokText = s => s.replace(/\n/g, "↵").replace(/\t/g, "⇥");
const pct = v => { const p = 100 * v; return (p < 10 ? p.toFixed(1) : p.toFixed(0)) + "%"; };
const el = (tag, cls, html) => { const n = document.createElement(tag); if (cls) n.className = cls; if (html != null) n.innerHTML = html; return n; };
function tex(node, src) {
  if (node.dataset.done) return;
  if (!window.katex) { node.innerHTML = src.replace(/\$n_\{90\}\$/g, "<i>n</i><sub>90</sub>"); return; }
  node.innerHTML = "";
  for (const part of src.split(/(\$[^$]+\$)/)) {
    if (part.startsWith("$")) { const s = document.createElement("span"); window.katex.render(part.slice(1, -1), s, { throwOnError: false }); node.append(s); }
    else node.insertAdjacentHTML("beforeend", part);
  }
  node.dataset.done = "1";
}
// sequential prefix-length colour: the same ramp as the Layer states tab (--seq-2 … --seq-7)
function ramp() {
  const s = [2, 3, 4, 5, 6, 7].map(i => hexRgb(css(`--seq-${i}`)));
  return t => { const x = Math.max(0, Math.min(1, t)) * (s.length - 1), i = Math.min(s.length - 2, Math.floor(x)), f = x - i;
    return s[i].map((v, j) => Math.round(v + (s[i + 1][j] - v) * f)); };
}

// ------------------------------------------------------------------ figure 1: a dot is a prefix
async function prefixes(figure, body) {
  const D = await loadAsset("hk/prefixes.json");
  const N = D.rows.documents.length, docs = D.rows.documents, cuts = D.rows.cuts;
  const lo = Math.min(...cuts), hi = Math.max(...cuts);
  const byDoc = new Map();
  for (let i = 0; i < N; i++) { if (!byDoc.has(docs[i])) byDoc.set(docs[i], []); byDoc.get(docs[i]).push(i); }
  for (const rows of byDoc.values()) rows.sort((a, b) => cuts[a] - cuts[b]);
  const docIds = [...byDoc.keys()].sort((a, b) => a - b);
  const order = [...Array(N).keys()].sort((a, b) => ((a * 7919) % N) - ((b * 7919) % N));
  const P0 = D.panels[0];
  const st = { pinned: docIds[0], active: null };

  body.innerHTML = "";
  const root = el("div", "phk-pre");
  const head = el("div", "phk-head");
  head.append(el("p", "phk-title", `Each dot is one <b>prefix</b>: the opening of a document, from ${lo} to ${hi} tokens long. `
    + `${N.toLocaleString("en")} prefixes (${docIds.length} documents × ${new Set(cuts).size} lengths) at ${esc(P0.name)}'s middle block, block ${P0.block} of 0–${P0.n_blocks - 1}. `
    + `A prefix's place comes from how the block answers the same ${D.probes} test inputs put after it (the same positions in both panels, each recorded in its own model). `
    + `<span class="phk-mute">Each panel has its own axes (that model's two leading modes): compare the shapes, not positions across panels.</span>`));
  const key = el("div", "phk-key");
  const rampKey = el("span", "phk-keyitem", `<span class="phk-keylab">prefix length</span> ${lo} <i class="phk-ramp"></i> ${hi} tokens`);
  const pathKey = el("span", "phk-keyitem", `<svg width="34" height="12" aria-hidden="true"><path class="phk-path" d="M2 9 L12 3 L22 8 L32 4"/></svg> one document, growing prefix (its ${new Set(cuts).size} prefixes joined from shortest to longest)`);
  key.append(rampKey, pathKey);
  head.append(key);
  const grid = el("div", "phk-grid");
  const panels = D.panels.map(p => {
    const box = el("div", "phk-panel");
    const title = el("p", "phk-ptitle", p.key === "trained"
      ? `<b>Trained weights</b>`
      : `<b>Random weights</b> <span class="phk-mute">· same architecture, freshly sampled</span>`);
    const sub = el("p", "phk-psub", `modes 1 and 2 hold ${pct(p.share[0] + p.share[1])} of the variation; holding 90% takes ${p.modes_90.toLocaleString("en")} modes`);
    const plot = el("div", "phk-plot");
    plot.tabIndex = 0;
    plot.setAttribute("role", "img");
    plot.setAttribute("aria-label", `${p.name}, ${p.weights}, block ${p.block}: ${N} prefixes on modes 1 and 2. Arrow keys: left and right step through one document's prefix lengths, up and down change document.`);
    const cv = document.createElement("canvas");
    const svg = svgElement("svg", { class: "phk-svg", "aria-hidden": "true" });
    plot.append(cv, svg);
    box.append(title, sub, plot);
    grid.append(box);
    const xy = new Float64Array(2 * N);
    for (let i = 0; i < N; i++) { xy[2 * i] = p.xy[2 * i] * p.scale[0]; xy[2 * i + 1] = p.xy[2 * i + 1] * p.scale[1]; }
    return { p, box, plot, cv, svg, xy, scr: new Float32Array(2 * N), r: 2.5 };
  });
  const note = el("p", "phk-note", `Origin (cross-hairs): the mean answer over prefixes. Each panel is scaled to fit its own points, with equal units across and up. Two modes are only part of the picture: the distances between prefixes use all of them.`);
  const readout = el("div", "phk-readout");
  readout.setAttribute("aria-live", "polite");
  root.append(head, grid, readout, note);
  body.append(root);

  function showReadout() {
    if (st.active == null) {
      const d = st.pinned, sub = D.documents[d].subset;
      readout.innerHTML = `<p class="phk-rmeta">The joined line is document ${d} (${esc(sub)}). <span class="phk-mute">Point at a dot, tap it, or focus a plot and use the arrow keys, to see which prefix it is; a click or tap makes the line follow that document.</span></p>`;
      return;
    }
    const i = st.active, d = docs[i], t = cuts[i], toks = D.documents[d].tokens, a = Math.max(0, t - D.tail);
    let ctx = a > 0 ? "…" : "";
    for (let q = a; q < t; q++) { const s = esc(tokText(toks[q])); ctx += q === t - 1 ? `<mark>${s}</mark>` : `<span>${s}</span>`; }
    readout.innerHTML = `<p class="phk-rmeta"><b>Document ${d}</b> <span class="phk-mute">(${esc(D.documents[d].subset)})</span>, prefix of <b>${t} tokens</b>, ending:</p><p class="phk-ctx">${ctx}</p>`;
  }

  function layout(q, W, H) {
    const m = 16;
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (let i = 0; i < N; i++) { const x = q.xy[2 * i], y = q.xy[2 * i + 1]; x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
    const k = Math.min((W - 2 * m) / (x1 - x0), (H - 2 * m - 14) / (y1 - y0));
    const cx = W / 2 - k * (x0 + x1) / 2, cy = (H + 8) / 2 + k * (y0 + y1) / 2;
    q.sx = v => cx + k * v; q.sy = v => cy - k * v;
    for (let i = 0; i < N; i++) { q.scr[2 * i] = q.sx(q.xy[2 * i]); q.scr[2 * i + 1] = q.sy(q.xy[2 * i + 1]); }
    q.W = W; q.H = H;
  }

  function paintDots(q, colour) {
    const dpr = devicePixelRatio || 1, { W, H } = q;
    q.cv.width = Math.round(W * dpr); q.cv.height = Math.round(H * dpr);
    q.cv.style.width = W + "px"; q.cv.style.height = H + "px";
    const g = q.cv.getContext("2d");
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, W, H);
    for (const i of order) {
      const c = colour[i];
      g.fillStyle = `rgba(${c[0]},${c[1]},${c[2]},0.85)`;
      g.beginPath(); g.arc(q.scr[2 * i], q.scr[2 * i + 1], q.r, 0, 7); g.fill();
    }
  }

  // the overlay: axes, the followed document's path, the active prefix
  function paintOverlay(q, colour) {
    const svg = q.svg, { W, H } = q, p = q.p;
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.setAttribute("width", W); svg.setAttribute("height", H);
    svg.replaceChildren();
    const ox = q.sx(0), oy = q.sy(0);
    svg.append(svgElement("line", { class: "phk-axis", x1: 0, x2: W, y1: oy, y2: oy }), svgElement("line", { class: "phk-axis", x1: ox, x2: ox, y1: 0, y2: H }));
    const t1 = svgElement("text", { class: "phk-axlab", x: W - 6, y: oy - 5, "text-anchor": "end" });
    t1.textContent = `mode 1 → (${pct(p.share[0])})`;
    const t2 = svgElement("text", { class: "phk-axlab", x: ox + 5, y: 12 });
    t2.textContent = `↑ mode 2 (${pct(p.share[1])})`;
    svg.append(t1, t2);
    const shown = st.active != null ? docs[st.active] : st.pinned;
    const rows = byDoc.get(shown);
    const pts = rows.map(i => `${q.scr[2 * i].toFixed(1)},${q.scr[2 * i + 1].toFixed(1)}`).join(" ");
    svg.append(svgElement("polyline", { class: "phk-path", points: pts }));
    for (const i of rows) {
      const c = colour[i];
      svg.append(svgElement("circle", { class: "phk-pdot", cx: q.scr[2 * i], cy: q.scr[2 * i + 1], r: q.r + 1.2, fill: `rgb(${c})` }));
    }
    const ends = [[rows[0], `${cuts[rows[0]]} tokens`], [rows[rows.length - 1], `${cuts[rows[rows.length - 1]]} tokens`]];
    for (const [i, label] of ends) {
      const x = q.scr[2 * i], y = q.scr[2 * i + 1], right = x < W - 80;
      svg.append(svgElement("circle", { class: "phk-end", cx: x, cy: y, r: q.r + 2.5 }));
      const t = svgElement("text", { class: "phk-endlab", x: right ? x + 8 : x - 8, y: Math.max(12, Math.min(H - 4, y - 6)), "text-anchor": right ? "start" : "end" });
      t.textContent = label;
      svg.append(t);
    }
    if (st.active != null) {
      const i = st.active;
      svg.append(svgElement("circle", { class: "phk-ring", cx: q.scr[2 * i], cy: q.scr[2 * i + 1], r: q.r + 6 }));
    }
  }

  let colour = null;
  function paintAll() {
    for (const q of panels) paintOverlay(q, colour);
    showReadout();
  }
  function draw() {
    const width = body.clientWidth || 700, two = width >= 700;
    grid.classList.toggle("phk-two", two);
    const W = Math.floor(two ? (width - 20) / 2 : width), H = Math.round(Math.min(two ? W * 0.78 : W * 0.86, two ? 420 : 340));
    const r = ramp(); colour = cuts.map(t => r((t - lo) / (hi - lo)));
    rampKey.querySelector(".phk-ramp").style.background = `linear-gradient(90deg, ${[0, .25, .5, .75, 1].map(t => `rgb(${r(t)})`).join(",")})`;
    for (const q of panels) { q.r = Math.max(1.8, Math.min(2.7, W / 190)); layout(q, W, H); paintDots(q, colour); }
    paintAll();
  }

  function nearest(q, ev) {
    const b = q.plot.getBoundingClientRect(), x = ev.clientX - b.left, y = ev.clientY - b.top;
    let best = -1, bd = (ev.pointerType === "touch" ? 22 : 14) ** 2;
    for (let i = 0; i < N; i++) { const d = (q.scr[2 * i] - x) ** 2 + (q.scr[2 * i + 1] - y) ** 2; if (d < bd) { bd = d; best = i; } }
    return best < 0 ? null : best;
  }
  for (const q of panels) {
    q.plot.addEventListener("pointermove", ev => { const i = nearest(q, ev); if (i !== st.active) { st.active = i; paintAll(); } });
    q.plot.addEventListener("pointerleave", ev => { if (ev.pointerType !== "touch" && st.active != null) { st.active = null; paintAll(); } });
    let down = null;
    q.plot.addEventListener("pointerdown", ev => { down = [ev.clientX, ev.clientY]; const i = nearest(q, ev); if (i !== st.active) { st.active = i; paintAll(); } });
    q.plot.addEventListener("pointerup", ev => {
      if (!down || Math.hypot(ev.clientX - down[0], ev.clientY - down[1]) > 8) { down = null; return; }
      down = null; const i = nearest(q, ev); st.active = i; if (i != null) st.pinned = docs[i]; paintAll();
    });
    q.plot.addEventListener("pointercancel", () => { down = null; });
    q.plot.addEventListener("keydown", ev => {
      const moves = { ArrowLeft: [0, -1], ArrowRight: [0, 1], ArrowUp: [-1, 0], ArrowDown: [1, 0] };
      if (ev.key === "Escape") { st.active = null; paintAll(); return; }
      if (!moves[ev.key]) return;
      ev.preventDefault();
      const [dd, dt] = moves[ev.key];
      const cur = st.active ?? byDoc.get(st.pinned)[byDoc.get(st.pinned).length - 1];
      const di = Math.max(0, Math.min(docIds.length - 1, docIds.indexOf(docs[cur]) + dd));
      const rows = byDoc.get(docIds[di]), ti = Math.max(0, Math.min(rows.length - 1, byDoc.get(docs[cur]).indexOf(cur) + dt));
      st.active = rows[ti]; st.pinned = docs[st.active]; paintAll();
    });
    q.plot.addEventListener("blur", () => { if (st.active != null) { st.active = null; paintAll(); } });
  }
  return { draw };
}

// ------------------------------------------------------------------ figure 2: n90, trained against random weights
async function n90(figure, body) {
  const D = await loadAsset("hk/n90.json");
  const nd = D.ticks.length;
  const series = [];
  for (const m of D.models) for (const w of ["trained", "random"]) series.push({ m, w, id: `${m.key}-${w}` });
  const panelsSpec = [
    { key: "n90", title: "Modes needed to hold 90% of the variation, $n_{90}$ <span class=\"phk-mute\">(log scale)</span>",
      log: true, lo: 10, hi: 2000, ticks: [10, 30, 100, 300, 1000], fmt: v => v.toLocaleString("en"), get: (s, j) => s.m.n90[s.w][j] },
    { key: "doc", title: "Share of the variation that lies between documents <span class=\"phk-mute\">(each document's answers averaged over its 64 prefix lengths)</span>",
      log: false, lo: 0, hi: 1, ticks: [0, .25, .5, .75, 1], fmt: v => Math.round(100 * v) + "%", get: (s, j) => s.m.docshare[s.w][j] },
  ];
  body.innerHTML = "";
  const root = el("div", "phk-n90");
  const grid = el("div", "phk-ngrid");
  const panels = panelsSpec.map(spec => {
    const box = el("div", "phk-npanel");
    const title = el("p", "phk-ptitle");
    tex(title, spec.title);
    const svg = svgElement("svg", { class: "phk-nsvg", role: "group", "aria-label": spec.title.replace(/<[^>]+>/g, "").replace(/\$n_\{90\}\$/, "n90") });
    box.append(title, svg);
    grid.append(box);
    return { spec, box, title, svg };
  });
  const readout = el("p", "phk-nread");
  readout.setAttribute("aria-live", "polite");
  const foot = el("p", "phk-note", `Five blocks of each model were recorded: the first, the last and three spread evenly between. `
    + `Trained: the published checkpoint. Random weights: the same architecture with freshly sampled weights (one sample).`
    + (D.left_out.length ? ` ${D.left_out.join(" and ")} is not shown: it has trained weights only (its random-weights run failed a correctness check).` : ""));
  root.append(grid, readout, foot);
  body.append(root);
  const idle = "Point at, tap or tab to a point to read its value.";
  readout.textContent = idle;

  let active = null;
  function setActive(a) {
    active = a;
    for (const q of panels) for (const c of q.svg.querySelectorAll(".phk-npt")) c.toggleAttribute("data-on", !!a && c.dataset.s === a.id && +c.dataset.j === a.j);
    if (!a) { readout.textContent = idle; return; }
    const s = series.find(x => x.id === a.id), m = s.m, j = a.j;
    readout.innerHTML = `<b>${esc(m.name)}, ${s.w === "trained" ? "trained" : "random weights"}</b>, block ${m.blocks[j]} of 0–${m.n_blocks - 1} (${esc(D.depth_words[j])}): `
      + `${m.n90[s.w][j].toLocaleString("en")} modes hold 90% of the variation; ${pct(m.docshare[s.w][j])} of the variation lies between document means.`;
  }

  function drawPanel(q, W, H, withBlocks) {
    const { spec, svg } = q;
    tex(q.title, spec.title);
    const LM = 44, RM = Math.min(112, W * 0.32), TM = 10, BM = withBlocks ? 64 : 40;
    const pw = W - LM - RM, ph = H - TM - BM;
    const xs = j => LM + (j + 0.5) * pw / nd;
    const f = spec.log ? v => Math.log10(v) : v => v;
    const ys = v => TM + ph - (f(v) - f(spec.lo)) / (f(spec.hi) - f(spec.lo)) * ph;
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.setAttribute("width", W); svg.setAttribute("height", H);
    svg.replaceChildren();
    const add = (tag, attrs, text) => { const n = svgElement(tag, attrs); if (text != null) n.textContent = text; svg.append(n); return n; };
    for (const t of spec.ticks) {
      add("line", { class: "phk-gl", x1: LM, x2: LM + pw, y1: ys(t), y2: ys(t) });
      add("text", { class: "phk-tick", x: LM - 6, y: ys(t) + 4, "text-anchor": "end" }, spec.fmt(t));
    }
    add("line", { class: "phk-base", x1: LM, x2: LM + pw, y1: TM + ph, y2: TM + ph });
    D.ticks.forEach((t, j) => add("text", { class: "phk-xtick", x: xs(j), y: TM + ph + 16, "text-anchor": "middle" }, t));
    if (withBlocks) {
      add("text", { class: "phk-xname", x: LM + pw / 2, y: TM + ph + 30, "text-anchor": "middle" }, "where the block sits in the model");
      D.models.forEach((m, k) => {
        const y = TM + ph + 45 + 13 * k;
        add("text", { class: "phk-blk", x: LM - 6, y, "text-anchor": "end" }, "block");
        m.blocks.forEach((b, j) => add("text", { class: `phk-blk phk-m-${m.key}`, x: xs(j), y, "text-anchor": "middle" }, String(b)));
        add("text", { class: `phk-blk phk-m-${m.key}`, x: LM + pw + 6, y }, `${m.name} (0–${m.n_blocks - 1})`);
      });
    } else {
      add("text", { class: "phk-xname", x: LM + pw / 2, y: TM + ph + 30, "text-anchor": "middle" }, "where the block sits in the model");
    }
    if (spec.key === "n90") {
      add("line", { class: "phk-ref", x1: LM, x2: LM + pw, y1: ys(D.ceiling), y2: ys(D.ceiling) });
      add("text", { class: "phk-reflab", x: LM + 4, y: ys(D.ceiling) - 4 }, `rank ceiling: ${D.ceiling.toLocaleString("en")} modes in total (prefixes − 1)`);
    } else {
      add("line", { class: "phk-ref", x1: LM, x2: LM + pw, y1: ys(D.unstructured), y2: ys(D.unstructured) });
      add("text", { class: "phk-reflab", x: LM + 4, y: ys(D.unstructured) - 4 }, `chance level (prefixes grouped at random): ${pct(D.unstructured)}`);
    }
    // lines, points
    const dodge = s => (series.indexOf(s) - (series.length - 1) / 2) * 3.2;
    for (const s of series) {
      const pts = [...Array(nd).keys()].map(j => [xs(j) + dodge(s), ys(spec.get(s, j))]);
      add("polyline", { class: `phk-line phk-w-${s.w} phk-m-${s.m.key}`, points: pts.map(p => p.map(v => v.toFixed(1)).join(",")).join(" ") });
    }
    for (const s of series) for (let j = 0; j < nd; j++) {
      const v = spec.get(s, j), m = s.m;
      add("circle", { class: "phk-hit", cx: xs(j) + dodge(s), cy: ys(v), r: 9, "data-s": s.id, "data-j": j });
      const c = add("circle", { class: `phk-npt phk-w-${s.w}`, cx: xs(j) + dodge(s), cy: ys(v), r: 4.2, tabindex: spec.key === "n90" ? 0 : -1, "data-s": s.id, "data-j": j,
        "aria-label": `${m.name}, ${s.w === "trained" ? "trained" : "random weights"}, block ${m.blocks[j]}: ${spec.fmt(v)}` });
      if (active && active.id === s.id && active.j === j) c.setAttribute("data-on", "");
    }
    // direct labels at the line ends, grouped by weights; spread apart so none overlap
    const labs = series.map(s => ({ s, y: ys(spec.get(s, nd - 1)) }));
    const groups = ["trained", "random"].map(w => labs.filter(l => l.s.w === w).sort((a, b) => a.y - b.y));
    const items = [];
    for (const g of groups) { items.push({ head: true, w: g[0].s.w, y: g[0].y - 13 }); for (const l of g) items.push({ ...l }); }
    items.sort((a, b) => a.y - b.y);
    const gap = 13;
    for (let pass = 0; pass < 30; pass++) {
      for (let k = 1; k < items.length; k++) if (items[k].y - items[k - 1].y < gap) { const d = (gap - (items[k].y - items[k - 1].y)) / 2; items[k].y += d; items[k - 1].y -= d; }
      const top = TM + 8, bot = TM + ph + 4;
      if (items[0].y < top) items[0].y = top; if (items[items.length - 1].y > bot) items[items.length - 1].y = bot;
    }
    const lx = LM + pw - pw / nd / 2 + 9;
    for (const it of items) {
      if (it.head) add("text", { class: `phk-dlab phk-head phk-w-${it.w}`, x: lx, y: it.y + 4 }, it.w === "trained" ? "trained" : "random weights");
      else {
        add("line", { class: `phk-line phk-w-${it.s.w} phk-m-${it.s.m.key}`, x1: lx, x2: lx + 16, y1: it.y, y2: it.y });
        add("text", { class: `phk-dlab phk-w-${it.s.w}`, x: lx + 20, y: it.y + 4 }, it.s.m.name);
      }
    }
  }

  function draw() {
    const width = body.clientWidth || 700, two = width >= 640;
    grid.classList.toggle("phk-two", two);
    const W0 = two ? Math.floor((width - 24) * 0.56) : width, W1 = two ? width - 24 - W0 : width;
    drawPanel(panels[0], W0, 330, true);
    drawPanel(panels[1], W1, two ? 330 : 280, false);
  }

  // the pointer picks the nearest visible mark in screen pixels: hit circles of neighbouring series overlap, and the one
  // painted last would otherwise win even at the centre of another mark
  const nearestMark = ev => {
    const svg = ev.target.closest?.(".phk-nsvg");
    if (!svg) return null;
    let best = null, bd = (ev.pointerType === "touch" ? 22 : 12) ** 2;
    for (const c of svg.querySelectorAll(".phk-npt")) {
      const b = c.getBoundingClientRect(), d = (b.left + b.width / 2 - ev.clientX) ** 2 + (b.top + b.height / 2 - ev.clientY) ** 2;
      if (d < bd) { bd = d; best = c; }
    }
    return best;
  };
  const markOf = c => (c ? { id: c.dataset.s, j: +c.dataset.j } : null);
  root.addEventListener("pointermove", ev => { const c = nearestMark(ev); if (c && !(active && active.id === c.dataset.s && active.j === +c.dataset.j)) setActive(markOf(c)); });
  root.addEventListener("pointerdown", ev => setActive(markOf(nearestMark(ev))));
  root.addEventListener("focusin", ev => { const c = ev.target.closest(".phk-npt, .phk-hit"); if (c) setActive({ id: c.dataset.s, j: +c.dataset.j }); });
  root.addEventListener("pointerleave", ev => { if (ev.pointerType !== "touch" && !root.contains(document.activeElement)) setActive(null); });
  root.addEventListener("focusout", () => setTimeout(() => { if (!root.contains(document.activeElement)) setActive(null); }));
  return { draw };
}

export const figures = { prefixes, n90 };
