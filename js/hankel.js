// "Layer states" tab: the three checkpoints' embeddings of the same prefixes, side by side, at one relative depth.
// Data: hk/meta.json (rows, documents, units, mode tables, int16 scales) and hk/emb/<unit>.bin, written by
// exp1/pack_hankel.py: int16, shape (blocks, 2 origins [given, average], rows, 16 modes); x = q * scale.
const HK = "hk/";
const $ = id => document.getElementById(id);
const esc = t => String(t).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const cssv = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
function hexRgb(h) { h = (h || "#888888").replace("#", ""); if (h.length === 3) h = [...h].map(c => c + c).join(""); return [0, 2, 4].map(o => parseInt(h.slice(o, o + 2), 16)); }
const rgba = (c, a) => `rgba(${c[0]},${c[1]},${c[2]},${a})`;
const minus = s => s.replace(/^-/, "−");
function num(x, d = 3) { if (!Number.isFinite(x)) return "n/a"; const a = Math.abs(x); return minus(a !== 0 && (a < 1e-3 || a >= 1e4) ? x.toExponential(2) : (+x.toPrecision(d)).toString()); }
const pct = v => v == null ? "n/a" : v >= 0.1 ? `${Math.round(100 * v)}%` : `${(100 * v).toFixed(1)}%`;
const tokText = s => s.replace(/\n/g, "↵").replace(/\t/g, "⇥");
const MAXCOL = 8, QUANT = 0.99;
const ORIGIN_LABEL = { given: "separator-only state", average: "average prefix" };
const WEIGHT_LABEL = { trained: "trained", init: "random weights" };

function quantile(sorted, q) { return sorted.length ? sorted[Math.min(sorted.length - 1, Math.max(0, Math.round(q * (sorted.length - 1))))] : 0; }

export class LayersView {
  constructor(root) {
    this.root = root;
    this.st = { b: 2, w: "trained", o: "average", x: 1, y: 2, c: "doc", p: "", sel: null };
    this.panels = []; this.hover = null; this.lastHash = null;
    this.ready = this.init().catch(e => { console.error(e); $("hk-status").textContent = `The layer-states data could not be loaded: ${e.message}`; this.failed = true; });
  }

  async init() {
    const r = await fetch(HK + "meta.json"); if (!r.ok) throw new Error(`meta.json: HTTP ${r.status}`);
    const m = this.meta = await r.json();
    this.N = m.rows.documents.length; this.M = m.modes;
    this.docIds = [...new Set(m.rows.documents)].sort((a, b) => a - b);
    this.unitBy = Object.fromEntries(m.units.map(u => [u.key, u]));
    // every unit's coordinates, decoded once (int16 x scale): coords[unit][block][origin] = Float32Array(rows * modes)
    this.coords = {};
    await Promise.all(m.units.map(async u => {
      const res = await fetch(HK + u.file); if (!res.ok) throw new Error(`${u.file}: HTTP ${res.status}`);
      const buf = await res.arrayBuffer(), B = u.blocks.length, n = this.N * this.M;
      if (buf.byteLength !== B * 2 * n * 2) throw new Error(`${u.file}: ${buf.byteLength} bytes, expected ${B * 2 * n * 2}`);
      const q = new Int16Array(buf);
      this.coords[u.key] = u.blocks.map((_, bi) => m.origins.map((_, oi) => {
        const out = new Float32Array(n), off = (bi * 2 + oi) * n, sc = u.scales[bi][oi];
        for (let i = 0; i < this.N; i++) for (let k = 0; k < this.M; k++) out[i * this.M + k] = q[off + i * this.M + k] * sc[k];
        return out;
      }));
    }));
    this.st.sel = this.docIds.slice(0, MAXCOL);
    if (!m.weights.includes(this.st.w)) this.st.w = m.weights[0];
    this.buildControls(); this.bind(); this.layoutPanels();
    $("hk-status").textContent = "";
    this.root.dataset.state = "ready";
  }

  // ------------------------------------------------ state <-> hash
  async show(query) {
    await this.ready; if (this.failed) return;
    if (query && [...query.keys()].length && location.hash !== this.lastHash) this.applyParams(query);
    this.syncControls(); this.drawAll();
  }
  applyParams(q) {
    const st = this.st, int = (k, lo, hi) => { const v = parseInt(q.get(k), 10); return Number.isFinite(v) && v >= lo && v <= hi ? v : null; };
    const b = int("b", 0, 4); if (b != null) st.b = b;
    if (this.meta.weights.includes(q.get("w"))) st.w = q.get("w");
    if (["given", "average"].includes(q.get("o"))) st.o = q.get("o");
    const x = int("x", 1, this.M), y = int("y", 1, this.M); if (x) st.x = x; if (y) st.y = y;
    if (["doc", "cut"].includes(q.get("c"))) st.c = q.get("c");
    const p = q.get("p"); st.p = p != null && this.docIds.includes(+p) && p !== "" ? String(+p) : "";
    const sel = (q.get("sel") || "").split(",").filter(s => s !== "").map(Number).filter(d => this.docIds.includes(d));
    if (sel.length) st.sel = sel.slice(0, MAXCOL);
  }
  saveHash() {
    const st = this.st, q = new URLSearchParams({ b: st.b, w: st.w, o: st.o, x: st.x, y: st.y, c: st.c });
    if (st.p !== "") q.set("p", st.p);
    if (this.docIds.length > MAXCOL) q.set("sel", st.sel.join(","));
    const h = `#layers?${q.toString()}`;
    this.lastHash = h;
    if (location.hash !== h) history.replaceState(null, "", h);
  }

  // ------------------------------------------------ controls
  seg(el, name, items, value) {
    el.replaceChildren(...items.map(it => {
      const l = document.createElement("label"), i = document.createElement("input"), s = document.createElement("span");
      i.type = "radio"; i.name = name; i.value = it.value; i.checked = it.value === value; i.disabled = !!it.disabled;
      s.textContent = it.label; if (it.title) l.title = it.title; l.append(i, s); return l;
    }));
  }
  buildControls() {
    const m = this.meta, st = this.st;
    this.seg($("hk-weights"), "hk-weights", ["trained", "init"].map(w => ({ value: w, label: WEIGHT_LABEL[w], disabled: !m.weights.includes(w),
      title: m.weights.includes(w) ? "" : "not in this data (the pilot ran trained checkpoints only)" })), st.w);
    const named = cs => cs.map(c => this.modelName(c)).join(" and ");
    const have = m.checkpoints.filter(c => this.unitBy[`${c}_init`]), gone = (m.excluded_units || []).filter(e => e.weights === "init");
    $("hk-weights-hint").textContent = !m.weights.includes("init") ? "Random weights: not in this data (the pilot ran trained checkpoints only)."
      : `Random weights: each model's configuration initialised with seed 0 (this seed only), for ${named(have)}.`
        + gone.map(e => ` ${this.modelName(e.checkpoint)} with random weights is excluded: its run failed a frozen check in blocks ${e.blocks_failed.join(", ")}.`).join("");
    this.seg($("hk-origin"), "hk-origin", ["given", "average"].map(o => ({ value: o, label: ORIGIN_LABEL[o] })), st.o);
    this.seg($("hk-colour"), "hk-colour", [{ value: "doc", label: "document" }, { value: "cut", label: "cut position" }], st.c);
    for (const id of ["hk-ax", "hk-ay"]) $(id).replaceChildren(...[...Array(this.M).keys()].map(k => new Option(String(k + 1), String(k + 1))));
    $("hk-path").replaceChildren(new Option("none", ""), ...this.docIds.map(d => new Option(`document ${d} · ${m.documents[d].subset}`, String(d))));
  }
  syncControls() {
    const st = this.st;
    for (const [id, v] of [["hk-weights", st.w], ["hk-origin", st.o], ["hk-colour", st.c]]) $(id).querySelectorAll("input").forEach(i => { i.checked = i.value === v; });
    $("hk-ax").value = String(st.x); $("hk-ay").value = String(st.y); $("hk-path").value = st.p; $("hk-depth").value = String(st.b);
  }
  bind() {
    const st = this.st, redraw = () => { this.saveHash(); this.drawAll(); };
    $("hk-weights").addEventListener("change", e => { st.w = e.target.value; redraw(); });
    $("hk-origin").addEventListener("change", e => { st.o = e.target.value; redraw(); });
    $("hk-colour").addEventListener("change", e => { st.c = e.target.value; redraw(); });
    $("hk-ax").addEventListener("change", e => { st.x = +e.target.value; redraw(); });
    $("hk-ay").addEventListener("change", e => { st.y = +e.target.value; redraw(); });
    $("hk-path").addEventListener("change", e => { st.p = e.target.value; redraw(); });
    $("hk-depth").addEventListener("input", e => { st.b = +e.target.value; redraw(); });
    document.addEventListener("keydown", e => {
      if (document.body.dataset.tab !== "layers" || e.target.closest("input, select, textarea")) return;
      if (e.key === "ArrowRight" || e.key === "ArrowLeft") { st.b = Math.max(0, Math.min(4, st.b + (e.key === "ArrowRight" ? 1 : -1))); e.preventDefault(); this.syncControls(); redraw(); }
    });
    let t = null;
    new ResizeObserver(() => { clearTimeout(t); t = setTimeout(() => { if (document.body.dataset.tab === "layers") this.drawAll(); }, 60); }).observe($("hk-plots"));
    matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => this.drawAll());
  }
  layoutPanels() {
    const host = $("hk-plots");
    host.style.setProperty("--n", this.meta.checkpoints.length);
    this.panels = this.meta.checkpoints.map(c => {
      const fig = document.createElement("figure"); fig.className = "hk-panel";
      fig.innerHTML = `<p class="hk-ptitle"></p><p class="hk-psub"></p><canvas></canvas><p class="hk-pcap"></p><svg class="hk-bars" aria-hidden="true"></svg>`;
      host.append(fig);
      const p = { c, fig, cv: fig.querySelector("canvas"), title: fig.querySelector(".hk-ptitle"), sub: fig.querySelector(".hk-psub"), cap: fig.querySelector(".hk-pcap"), bars: fig.querySelector(".hk-bars") };
      this.bindPlot(p);
      return p;
    });
  }

  // ------------------------------------------------ colours
  palette() {
    this.pal = { surface: cssv("--surface"), line: cssv("--line"), mute: cssv("--mute"), fg: cssv("--fg"), accent: cssv("--accent"), grey: hexRgb(cssv("--mute-2")),
      cat: [...Array(MAXCOL).keys()].map(i => hexRgb(cssv(`--hk-cat-${i + 1}`))), seq: [...Array(8).keys()].map(i => hexRgb(cssv(`--seq-${i}`))) };
  }
  ramp(t) { const s = this.pal.seq.slice(2), x = Math.max(0, Math.min(1, t)) * (s.length - 1), i = Math.min(s.length - 2, Math.floor(x)), f = x - i; return s[i].map((v, j) => v + (s[i + 1][j] - v) * f); }
  rowColour(i) {
    const d = this.meta.rows.documents[i], t = this.meta.rows.cuts[i];
    if (this.st.c === "cut") { const lo = this.meta.rows.cuts[0], hi = Math.max(...this.meta.rows.cuts); return this.ramp((t - lo) / Math.max(1, hi - lo)); }
    const j = this.st.sel.indexOf(d);
    return j >= 0 ? this.pal.cat[j] : this.pal.grey;
  }
  faded(i) { const st = this.st, d = this.meta.rows.documents[i]; return st.p !== "" && d !== +st.p; }

  // ------------------------------------------------ drawing
  unitFor(c) { return this.unitBy[`${c}_${this.st.w}`] || null; }
  modelName(c) { const u = this.unitBy[`${c}_trained`] || this.unitBy[`${c}_init`]; return u ? u.name : c; }
  excluded(c, w) { return (this.meta.excluded_units || []).find(e => e.checkpoint === c && e.weights === w) || null; }
  drawAll() {
    if (document.body.dataset.tab !== "layers" || !this.panels.length) return;
    this.palette(); this.legend();
    const st = this.st, depth = this.meta.depths[st.b];
    $("hk-blockhead").textContent = `Depth ${depth}: ${this.meta.depth_words[st.b]}`;
    $("hk-blocksub").textContent = this.meta.checkpoints.map(c => { const u = this.unitFor(c) || this.unitBy[`${c}_trained`]; return `${u.name} block ${u.blocks[st.b]}` + (this.unitFor(c) ? "" : " (not shown)"); }).join(" · ");
    for (const p of this.panels) this.drawPanel(p);
  }
  fit(cv) {
    const dpr = Math.min(2, window.devicePixelRatio || 1), w = cv.clientWidth || 300, h = cv.clientHeight || w;
    if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); }
    const g = cv.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0); return { g, w, h };
  }
  limits(arr, k) {
    const v = []; for (let i = 0; i < this.N; i++) v.push(arr[i * this.M + k]);
    v.sort((a, b) => a - b);
    let lo = quantile(v, (1 - QUANT) / 2), hi = quantile(v, 1 - (1 - QUANT) / 2);
    if (hi - lo < 1e-12 * (Math.abs(hi) + 1)) { lo -= 1; hi += 1; }
    const pad = (hi - lo) * 0.06; return [lo - pad, hi + pad];
  }
  drawPanel(p) {
    const st = this.st, u = this.unitFor(p.c), P = this.pal;
    const base = this.unitBy[`${p.c}_trained`] || u;
    p.title.textContent = base.name + (st.w === "init" ? ", random weights" : "");
    if (!u) {
      const ex = this.excluded(p.c, st.w);
      p.sub.textContent = ex ? "excluded from every result" : ""; p.bars.replaceChildren(); p.rec = null;
      const { g, w, h } = this.fit(p.cv); g.fillStyle = P.surface; g.fillRect(0, 0, w, h);
      g.strokeStyle = P.line; g.setLineDash([4, 4]); g.strokeRect(10.5, 18.5, w - 21, h - 49); g.setLineDash([]);
      g.textAlign = "center"; g.fillStyle = P.fg; g.font = "600 13px Inter, system-ui, sans-serif";
      g.fillText(ex ? "Excluded: failed a run check" : `${WEIGHT_LABEL[st.w]}: not in this data`, w / 2, h / 2 - 8);
      g.fillStyle = P.mute; g.font = "12px Inter, system-ui, sans-serif";
      if (ex) g.fillText(`in blocks ${ex.blocks_failed.join(", ")} · nothing is plotted`, w / 2, h / 2 + 12);
      if (ex) {
        const worst = {}; for (const f of ex.failed) if (Number.isFinite(f.value) && (!worst[f.gate] || f.value > worst[f.gate].value)) worst[f.gate] = f;
        const word = { R: "raw output", W: "write", D: "change from the separator" };
        p.cap.textContent = `This run's one-block replay disagreed with an independent check on the whole model by more than the limit fixed before the run: `
          + Object.values(worst).map(f => `${word[f.gate] || f.gate} ${f.value.toExponential(1)} against ${f.limit.toExponential(0)}`).join(", ")
          + `. The limit was not loosened; the cause is not established. See the Experiments entry.`;
      } else p.cap.textContent = "";
      return;
    }
    const bi = st.b, b = u.blocks[bi], oi = this.meta.origins.indexOf(st.o), arr = this.coords[u.key][bi][oi];
    const mt = this.meta.mode_table[`${u.key}/${b}/${st.o}`], kx = st.x - 1, ky = st.y - 1;
    p.rec = { u, arr };
    p.sub.textContent = `block ${b} of 0–${u.n_blocks - 1} · width ${u.width.toLocaleString("en")} · origin: ${ORIGIN_LABEL[st.o]}`;
    const { g, w, h } = this.fit(p.cv);
    g.fillStyle = P.surface; g.fillRect(0, 0, w, h);
    const FT = 18, FB = 30, FS = 10, [x0, x1] = this.limits(arr, kx), [y0, y1] = this.limits(arr, ky);
    const L = FS + 6, R = w - FS - 6, T = FT + 6, B = h - FB - 6;
    const sx = v => L + (Math.max(x0, Math.min(x1, v)) - x0) / (x1 - x0) * (R - L), sy = v => B - (Math.max(y0, Math.min(y1, v)) - y0) / (y1 - y0) * (B - T);
    g.strokeStyle = P.line; g.lineWidth = 1; g.strokeRect(FS + 0.5, FT + 0.5, w - 2 * FS - 1, h - FT - FB - 1);
    g.beginPath(); if (x0 < 0 && x1 > 0) { g.moveTo(sx(0), FT); g.lineTo(sx(0), h - FB); } if (y0 < 0 && y1 > 0) { g.moveTo(FS, sy(0)); g.lineTo(w - FS, sy(0)); } g.stroke();
    g.fillStyle = P.mute; g.font = "11px Inter, system-ui, sans-serif"; g.textAlign = "left"; g.fillText(`↑ mode ${st.y}`, FS + 2, FT - 5);
    g.textAlign = "right"; g.fillText(`mode ${st.x} →`, w - FS, FT - 5);
    const r = Math.max(2, Math.min(3.4, w / 140));
    p.scr = new Float32Array(this.N * 2); p.clip = new Uint8Array(this.N);
    for (let i = 0; i < this.N; i++) {
      const vx = arr[i * this.M + kx], vy = arr[i * this.M + ky];
      p.scr[2 * i] = sx(vx); p.scr[2 * i + 1] = sy(vy); p.clip[i] = vx < x0 || vx > x1 || vy < y0 || vy > y1 ? 1 : 0;
    }
    // the chosen document's path, in reading order
    const pathRows = st.p === "" ? [] : [...Array(this.N).keys()].filter(i => this.meta.rows.documents[i] === +st.p).sort((a, b) => this.meta.rows.cuts[a] - this.meta.rows.cuts[b]);
    // draw order: faded, then grey, then coloured, so colour sits on top; a fixed scramble within each
    const order = [...Array(this.N).keys()].sort((a, b) => ((a * 7919) % this.N) - ((b * 7919) % this.N));
    const rank = i => this.faded(i) ? 0 : (st.c === "doc" && !st.sel.includes(this.meta.rows.documents[i])) ? 1 : 2;
    order.sort((a, b) => rank(a) - rank(b));
    for (const i of order) {
      const col = this.rowColour(i), f = this.faded(i), a = f ? 0.1 : rank(i) === 1 ? 0.45 : 0.85;
      g.beginPath(); g.arc(p.scr[2 * i], p.scr[2 * i + 1], p.clip[i] ? r + 0.4 : r, 0, 7);
      if (p.clip[i]) { g.strokeStyle = rgba(col, Math.max(a, 0.5)); g.lineWidth = 1.2; g.stroke(); } else { g.fillStyle = rgba(col, a); g.fill(); }
    }
    if (pathRows.length > 1) {
      g.strokeStyle = P.fg; g.lineWidth = 1.1; g.globalAlpha = 0.7; g.beginPath();
      pathRows.forEach((i, j) => { const X = p.scr[2 * i], Y = p.scr[2 * i + 1]; if (j) g.lineTo(X, Y); else g.moveTo(X, Y); }); g.stroke(); g.globalAlpha = 1;
      const s = pathRows[0], e = pathRows[pathRows.length - 1];
      g.fillStyle = P.fg; g.font = "10.5px Inter, system-ui, sans-serif"; g.textAlign = "left";
      g.fillText(`t=${this.meta.rows.cuts[s]}`, p.scr[2 * s] + 5, p.scr[2 * s + 1] - 5); g.fillText(`t=${this.meta.rows.cuts[e]}`, p.scr[2 * e] + 5, p.scr[2 * e + 1] - 5);
    }
    const nClip = p.clip.reduce((t, v) => t + v, 0);
    g.fillStyle = P.mute; g.font = "11px Inter, system-ui, sans-serif"; g.textAlign = "left";
    g.fillText(`x ${num(x0, 2)} to ${num(x1, 2)} · y ${num(y0, 2)} to ${num(y1, 2)}`, FS, h - FB + 13);
    if (nClip) { g.fillStyle = P.fg; g.fillText(`${nClip} of ${this.N} beyond the frame: open circles on its edge`, FS, h - 5); }
    // the hovered prefix, here and in the other plots
    if (this.hover != null) {
      const i = this.hover.i; g.strokeStyle = this.hover.panel === p ? P.fg : P.accent; g.lineWidth = 2;
      g.beginPath(); g.arc(p.scr[2 * i], p.scr[2 * i + 1], r + 4, 0, 7); g.stroke();
    }
    // caption: the share each plotted mode holds, flags
    const flag = k => mt.flag[k] === "tie" ? ` <span class="hk-flag" title="within ${Math.round((this.meta.tie - 1) * 100)}% of a neighbouring mode: modes in a near-tied group can mix within the space the group spans, so this axis alone is not meaningful">near-tied</span>`
      : mt.flag[k] === "null" ? ` <span class="hk-flag" title="numerically zero">zero</span>` : "";
    p.cap.innerHTML = `mode ${st.x} holds ${pct(mt.share[kx])}${flag(kx)}, mode ${st.y} ${pct(mt.share[ky])}${flag(ky)} of the total`
      + ` · ${mt.modes_90} modes hold 90%` + (st.o === "given" && mt.common != null ? ` · ${pct(mt.common)} lies along the average prefix's direction` : "");
    this.drawBars(p, mt);
  }
  drawBars(p, mt) {
    const svg = p.bars, W = svg.clientWidth || 300, H = 30, n = this.M, bw = (W - 2) / n, mx = Math.max(...mt.share.filter(Number.isFinite), 1e-12);
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    let s = "";
    for (let k = 0; k < n; k++) {
      const v = mt.share[k] || 0, hh = Math.max(1, Math.sqrt(v / mx) * (H - 12)), cls = [k === this.st.x - 1 ? "x" : "", k === this.st.y - 1 ? "y" : "", mt.flag[k] === "tie" ? "" : ""].join(" ").trim();
      s += `<rect class="${cls}" x="${1 + k * bw + 1}" y="${H - 10 - hh}" width="${Math.max(1, bw - 2)}" height="${hh}"><title>mode ${k + 1}: ${pct(v)} of the total${mt.flag[k] === "tie" ? " (near-tied)" : ""}</title></rect>`;
      if (mt.flag[k] === "tie") s += `<rect class="tie" x="${1 + k * bw + 0.5}" y="${H - 10 - hh - 0.5}" width="${Math.max(1, bw - 1)}" height="${hh + 1}"/>`;
    }
    s += `<text x="1" y="${H - 1}">modes 1–${n}: share of the total (square-root height; outlined: near-tied)</text>`;
    svg.innerHTML = s;
  }
  legend() {
    const st = this.st, el = $("hk-legend"), P = this.pal, m = this.meta;
    const items = [];
    if (st.c === "cut") {
      const lo = m.rows.cuts[0], hi = Math.max(...m.rows.cuts), g = [0, .5, 1].map(t => rgba(this.ramp(t), 1)).join(",");
      items.push(`<span class="hk-leg static">cut t = ${lo} <i class="hk-ramp" style="background:linear-gradient(90deg,${g})"></i> ${hi} tokens</span>`);
    } else {
      for (const d of this.docIds) {
        const j = st.sel.indexOf(d), c = j >= 0 ? P.cat[j] : P.grey;
        items.push(`<button type="button" class="hk-leg${j < 0 ? " off" : ""}" data-doc="${d}" aria-pressed="${j >= 0}" title="${esc(m.documents[d].subset)}${this.docIds.length > MAXCOL ? " · click to colour or grey" : ""}"><i style="background:${rgba(c, 1)}"></i>document ${d}</button>`);
      }
      if (this.docIds.length > MAXCOL) items.push(`<span class="hk-legnote">At most ${MAXCOL} documents in colour at once; click a name to colour it (the oldest choice turns grey) or to grey it.</span>`);
    }
    items.push(`<span class="hk-leg static"><i class="hk-ringkey"></i>the hovered prefix in the other plots</span>`);
    items.push(`<span class="hk-legnote">Axes are not matched between models: each plot uses its own modes, and mode numbers and signs do not correspond.</span>`);
    el.innerHTML = items.join("");
    el.querySelectorAll("button[data-doc]").forEach(bt => bt.addEventListener("click", () => {
      const d = +bt.dataset.doc, s = st.sel, j = s.indexOf(d);
      if (j >= 0) { if (s.length > 1) s.splice(j, 1); } else { s.push(d); if (s.length > MAXCOL) s.shift(); }
      this.saveHash(); this.drawAll();
    }));
  }

  // ------------------------------------------------ hover
  bindPlot(p) {
    const cv = p.cv, at = e => { const r = cv.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
    cv.addEventListener("pointermove", e => { if (e.pointerType === "mouse") this.hoverAt(p, ...at(e), e); });
    cv.addEventListener("pointerup", e => { if (e.pointerType !== "mouse") this.hoverAt(p, ...at(e), e); });
    cv.addEventListener("pointerleave", e => { if (e.pointerType === "mouse" && this.hover) { this.hover = null; $("hk-tip").style.display = "none"; this.drawAll(); } });
  }
  hoverAt(p, x, y, e) {
    if (!p.rec) return;
    let best = -1, bd = 14 * 14;
    for (let i = 0; i < this.N; i++) { if (this.faded(i)) continue; const q = (p.scr[2 * i] - x) ** 2 + (p.scr[2 * i + 1] - y) ** 2; if (q < bd) { bd = q; best = i; } }
    const prev = this.hover;
    if (best < 0) { this.hover = null; $("hk-tip").style.display = "none"; if (prev) this.drawAll(); return; }
    this.hover = { i: best, panel: p };
    if (!prev || prev.i !== best || prev.panel !== p) for (const q of this.panels) this.drawPanel(q);
    this.showTip(p, best, e);
  }
  showTip(p, i, e) {
    const m = this.meta, st = this.st, d = m.rows.documents[i], t = m.rows.cuts[i], doc = m.documents[d], a = Math.max(0, t - m.tail);
    let ctx = "";
    for (let q = a; q < t; q++) { const s = esc(tokText(doc.tokens[q])); ctx += q === t - 1 ? `<mark>${s}</mark>` : `<span>${s}</span>`; }
    const coords = this.panels.filter(q => q.rec).map(q => `${esc(q.rec.u.name)}: mode ${st.x} = ${num(q.rec.arr[i * this.M + st.x - 1])}, mode ${st.y} = ${num(q.rec.arr[i * this.M + st.y - 1])}${q.clip?.[i] ? " (beyond the frame)" : ""}`);
    const tip = $("hk-tip");
    tip.innerHTML = `<div class="hk-tipctx">${a > 0 ? "…" : ""}${ctx}</div>`
      + `<div class="hk-tipmeta"><b>document ${d}</b> · ${esc(doc.subset)} · cut t = ${t} (the prefix ends at its token ${t}, marked)</div>`
      + `<div class="hk-tipmeta hk-tipco">${coords.join("<br>")}</div>`;
    tip.style.display = "block";
    const host = tip.offsetParent?.getBoundingClientRect() || { left: 0, top: 0, width: innerWidth };
    const tw = Math.min(360, host.width - 8);
    tip.style.left = Math.max(4, Math.min(host.width - tw - 4, e.clientX - host.left + 14)) + "px"; tip.style.top = (e.clientY - host.top + 16) + "px";
  }
}
