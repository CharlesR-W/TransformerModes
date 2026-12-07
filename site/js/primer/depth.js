// Primer figures: Depth embedding figures (hero, depth-stills, overlap).
// Each renderer is `async (figure, body) => ({ draw, pause? })`: build the DOM inside `body` once, and make `draw()`
// lay it out for the current size and theme (it is called again on resize, theme change and when scrolled back into view).
//
// Data (made at build time by site/xsite/gen_primer_depth.py, under assets/primer/depth/):
//   set.json      the eight-text construction set: texts, rows, snippets, axis limits, what the rotation fit records
//   xy.bin        int16 (model, layer, row, axis): Pythia-1b's two plotted modes and OLMo-1B's fitted onto them
//   overlap.json  per construction set, the two models' 16-mode overlap under three ways of matching tokens
// The scatter follows the Depth tab (site/js/depth.js): the same coordinates and rotation (taken at full precision in
// the generator) and straight-line interpolation between layers while the picture moves. The frame is the primer's own: fixed, common to
// both models, and wide enough for every dot at every layer (set.json limits); a dot beyond it, should the frame rule
// change, is drawn on its edge as an open circle and counted, as the tab does.
import { svgElement, linearScale, loadAsset } from "./util.js";

const LAYERS_PER_SECOND = 2.2;          // the Depth tab's playback speed
const STEP_MS = 700;                    // one whole layer per step when the reader prefers reduced motion
const HIT_MOUSE = 18, HIT_TOUCH = 30;   // how near (CSS px) a pointer must be to a dot to select it

const el = (tag, cls, text) => {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text != null) node.textContent = text;
  return node;
};
const int = n => n.toLocaleString("en");
const num = (v, d = 2) => v.toFixed(d);
const pct = v => `${Math.round(100 * v)}%`;
// a token string as the Depth tab shows it: newlines and tabs made visible, nothing else changed
const tokText = s => s.replace(/\n/g, "↵").replace(/\t/g, "⇥");
const reducedMotion = () => matchMedia("(prefers-reduced-motion: reduce)").matches;

// ---------------------------------------------------------------------------------------------- the set's data
class SetData {
  constructor(set, buffer) {
    const [M, L, N, A] = set.xy.shape;
    if (buffer.byteLength !== 2 * M * L * N * A || A !== 2) throw new Error("depth/xy.bin: not the size set.json describes");
    Object.assign(this, { set, M, L, N });
    this.q = new Int16Array(buffer);
    this.unit = set.xy.scale / 32767;
    this.text = set.rows.text;
    this.slot = set.texts.map(text => text.colour - 1);          // each text's slot in the tab's palette (--dp-cat-1..8)
    this.position = set.rows.position;
    // rows of each text in reading order (for the keyboard), and each row's rank there
    this.byText = set.texts.map((_, t) => [...this.text.keys()].filter(i => this.text[i] === t).sort((a, b) => this.position[a] - this.position[b]));
    this.rank = new Int32Array(N);
    for (const list of this.byText) list.forEach((i, r) => { this.rank[i] = r; });
    // a fixed shuffled drawing order, so that no text is always painted over the others
    this.order = Uint32Array.from({ length: N }, (_, i) => i);
    let seed = 20261207;
    for (let i = N - 1; i > 0; i--) {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      const j = seed % (i + 1);
      [this.order[i], this.order[j]] = [this.order[j], this.order[i]];
    }
  }
  // coordinate `axis` of row i in model m at a (possibly fractional) layer: straight line between the two layers
  at(m, layer, i, axis) {
    const l0 = Math.max(0, Math.min(this.L - 1, Math.floor(layer))), l1 = Math.min(this.L - 1, l0 + 1), a = layer - l0;
    const v0 = this.q[((m * this.L + l0) * this.N + i) * 2 + axis];
    return (a > 0 ? (1 - a) * v0 + a * this.q[((m * this.L + l1) * this.N + i) * 2 + axis] : v0) * this.unit;
  }
}

let setPromise;
function loadSet() {
  if (!setPromise) {
    setPromise = Promise.all([loadAsset("depth/set.json"), loadAsset("depth/xy.bin", "binary")])
      .then(([set, buffer]) => new SetData(set, buffer));
    setPromise.catch(() => { setPromise = null; });
  }
  return setPromise;
}

// colours as the canvas needs them, read from the page's tokens (so both themes work); text colours are the Depth
// tab's own eight (css/depth.css --dp-cat-1..8), assigned to texts in the same order as the tab assigns them
function readPalette(host) {
  const probe = el("span");
  probe.style.display = "none";
  host.append(probe);
  const read = name => { probe.style.color = `var(${name})`; return getComputedStyle(probe).color; };
  const palette = {
    cat: [1, 2, 3, 4, 5, 6, 7, 8].map(i => read(`--dp-cat-${i}`)),
    fg: read("--fg"), mute: read("--mute"), axis: read("--axis"), surface: read("--surface"),
  };
  probe.remove();
  return palette;
}

// ---------------------------------------------------------------------------------------------- one scatter panel
class Scatter {
  // options: { model, label (aria), axisLabels: bool, count: bool }
  constructor(data, options) {
    Object.assign(this, { data, ...options });
    this.canvas = el("canvas", "pd-canvas");
    this.canvas.tabIndex = 0;
    this.canvas.setAttribute("role", "img");
    this.screen = new Float32Array(2 * data.N);
  }
  // state: { layer, selected, highlight (text index or null), trailTo (layer up to which the selected token's path is drawn) }
  render(state, palette) {
    const { data, canvas } = this, { set, N } = data;
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return;
    const dpr = window.devicePixelRatio || 1;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    const g = canvas.getContext("2d");
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, w, h);
    const small = w < 260, pad = small ? 10 : 18, radius = small ? 1.25 : w < 420 ? 1.6 : 1.9;
    const [[xLow, xHigh], [yLow, yHigh]] = set.limits, sx = (w - 2 * pad) / (xHigh - xLow), sy = (h - 2 * pad) / (yHigh - yLow);
    const slack = data.unit / 2;                                  // half a step of the int16 coordinates
    const project = (x, y) => [pad + sx * (Math.max(xLow, Math.min(xHigh, x)) - xLow), h - pad - sy * (Math.max(yLow, Math.min(yHigh, y)) - yLow),
      x < xLow - slack || x > xHigh + slack || y < yLow - slack || y > yHigh + slack];
    const [cx, cy] = project(0, 0);

    // the two zero lines, and (large panels) the axis names
    g.strokeStyle = palette.axis; g.lineWidth = 1; g.globalAlpha = 0.7;
    g.beginPath(); g.moveTo(pad, Math.round(cy) + 0.5); g.lineTo(w - pad, Math.round(cy) + 0.5);
    g.moveTo(Math.round(cx) + 0.5, pad); g.lineTo(Math.round(cx) + 0.5, h - pad); g.stroke();
    g.globalAlpha = 1;
    if (this.axisLabels) {
      g.fillStyle = palette.mute; g.font = `${small ? 10 : 11.5}px ${getComputedStyle(canvas).fontFamily}`;
      g.textBaseline = "bottom"; g.textAlign = "right";
      g.fillText(`mode ${set.axes[0]} →`, w - 8, cy - 4);
      g.textBaseline = "top"; g.textAlign = "left";
      g.fillText(`↑ mode ${set.axes[1]}`, cx + 6, 6);
    }

    let beyond = 0;
    const fade = state.highlight != null;
    for (let pass = 0; pass < (fade ? 2 : 1); pass++) {           // with a text picked out, the others go underneath
      for (let o = 0; o < N; o++) {
        const i = data.order[o], t = data.text[i], picked = !fade || t === state.highlight;
        if (fade && picked !== (pass === 1)) continue;
        const [px, py, out] = project(data.at(this.model, state.layer, i, 0), data.at(this.model, state.layer, i, 1));
        this.screen[2 * i] = px; this.screen[2 * i + 1] = py;
        if (out) beyond++;
        g.globalAlpha = picked ? 0.78 : 0.13;
        g.beginPath(); g.arc(px, py, out ? radius + 0.6 : radius, 0, 6.2832);
        if (out) { g.strokeStyle = palette.cat[data.slot[t]]; g.lineWidth = 1; g.stroke(); }
        else { g.fillStyle = palette.cat[data.slot[t]]; g.fill(); }
      }
    }
    g.globalAlpha = 1;

    // the selected token: the path it has taken through the layers, and a ring where it is now
    const i = state.selected;
    if (i != null) {
      const until = state.trailTo ?? state.layer, last = Math.floor(until + 1e-9), stops = [];
      for (let l = 0; l <= last; l++) stops.push(project(data.at(this.model, l, i, 0), data.at(this.model, l, i, 1)));
      if (until - last > 1e-9) stops.push(project(data.at(this.model, until, i, 0), data.at(this.model, until, i, 1)));
      const [px, py] = project(data.at(this.model, state.layer, i, 0), data.at(this.model, state.layer, i, 1));
      const stroke = (style, width) => {
        g.strokeStyle = style; g.lineWidth = width; g.lineJoin = "round"; g.lineCap = "round";
        g.beginPath(); stops.forEach(([x, y], k) => (k ? g.lineTo(x, y) : g.moveTo(x, y))); g.stroke();
      };
      if (stops.length > 1) { g.globalAlpha = 0.85; stroke(palette.surface, small ? 3 : 4); g.globalAlpha = 1; stroke(palette.fg, small ? 1 : 1.4); }
      g.fillStyle = palette.fg;
      for (let l = 1; l <= last; l++) { g.beginPath(); g.arc(stops[l][0], stops[l][1], small ? 1.3 : 1.9, 0, 6.2832); g.fill(); }
      // where the path starts (layer 0): an open square
      const side = small ? 5 : 7;
      g.fillStyle = palette.surface; g.strokeStyle = palette.fg; g.lineWidth = small ? 1.2 : 1.5;
      g.beginPath(); g.rect(stops[0][0] - side / 2, stops[0][1] - side / 2, side, side); g.fill(); g.stroke();
      const ring = small ? 5.5 : 7.5;
      g.beginPath(); g.arc(px, py, ring, 0, 6.2832);
      g.strokeStyle = palette.surface; g.lineWidth = small ? 4 : 5; g.stroke();
      g.strokeStyle = palette.fg; g.lineWidth = small ? 1.8 : 2.2; g.stroke();
      g.beginPath(); g.arc(px, py, small ? 2.4 : 3.2, 0, 6.2832); g.fillStyle = palette.cat[data.slot[data.text[i]]]; g.fill();
    }

    if (this.count && beyond) {
      g.fillStyle = palette.mute; g.font = `11px ${getComputedStyle(canvas).fontFamily}`;
      g.textBaseline = "top"; g.textAlign = "right";
      g.fillText(`${int(beyond)} dots beyond the frame, drawn on its edge`, w - pad, 6);
    }
  }
  // the row whose dot is nearest the pointer, or -1 when none is within `limit` CSS pixels
  nearest(event, limit) {
    const rect = this.canvas.getBoundingClientRect(), mx = event.clientX - rect.left, my = event.clientY - rect.top;
    let best = -1, bestD = limit * limit;
    for (let i = 0; i < this.data.N; i++) {
      const dx = this.screen[2 * i] - mx, dy = this.screen[2 * i + 1] - my, d = dx * dx + dy * dy;
      if (d < bestD) { bestD = d; best = i; }
    }
    return best;
  }
}

// pointer and keyboard selection on a set of panels that share one selected token
function bindSelection(data, panels, state, changed) {
  const select = i => { if (i >= 0 && i !== state.selected) { state.selected = i; changed(); } };
  for (const panel of panels) {
    const canvas = panel.canvas;
    canvas.addEventListener("pointermove", event => { if (event.pointerType === "mouse") select(panel.nearest(event, HIT_MOUSE)); });
    canvas.addEventListener("pointerdown", event => select(panel.nearest(event, event.pointerType === "mouse" ? HIT_MOUSE : HIT_TOUCH)));
    canvas.addEventListener("keydown", event => {
      const t = data.text[state.selected], list = data.byText[t], r = data.rank[state.selected], T = data.byText.length;
      let next;
      if (event.key === "ArrowRight") next = list[Math.min(list.length - 1, r + 1)];
      else if (event.key === "ArrowLeft") next = list[Math.max(0, r - 1)];
      else if (event.key === "ArrowDown" || event.key === "ArrowUp") {
        const other = data.byText[(t + (event.key === "ArrowDown" ? 1 : T - 1)) % T];
        next = other[Math.min(other.length - 1, r)];
      } else return;
      event.preventDefault();
      select(next);
    });
  }
}

// the selected token in words: its snippet, and which text and position it is
function tokenReadout(data) {
  const node = el("p", "pd-read"), swatch = el("i", "pd-sw"), snippet = el("span", "pd-snip"), meta = el("span", "pd-meta");
  node.setAttribute("aria-live", "polite");
  node.append(swatch, snippet, meta);
  return {
    node,
    show(i) {
      const [before, token, after] = data.set.snippets[i], t = data.text[i], text = data.set.texts[t];
      swatch.style.background = `var(--dp-cat-${text.colour})`;
      snippet.replaceChildren(document.createTextNode(tokText(before)), el("mark", "", tokText(token)), document.createTextNode(tokText(after)));
      meta.textContent = `token ${int(data.position[i])} of the ${int(text.tokens)} in its text (${text.label})`;
    },
  };
}

// what the colours are: one swatch per text, grouped under a plain name for the kind of text; pointing at a swatch
// picks that text out, a click keeps it picked out
function textLegend(data, state, changed) {
  const { set } = data, node = el("div", "pd-legend");
  node.append(el("span", "pd-legend-lead", `Each dot is one token, coloured by which of the ${set.texts.length} texts it is in:`));
  const buttons = [];
  let locked = null, group, groupLabel;
  const apply = t => { if (state.highlight !== t) { state.highlight = t; changed(); } };
  for (const t of set.legend) {
    const text = set.texts[t];
    if (text.label !== groupLabel) {
      group = el("span", "pd-legend-group");
      group.append(el("span", "pd-legend-name", text.label));
      node.append(group);
      groupLabel = text.label;
    }
    const button = el("button", "pd-chip");
    button.type = "button";
    button.style.setProperty("--c", `var(--dp-cat-${text.colour})`);
    button.title = `From the Pile's “${text.subset}”. It begins: ${tokText(text.opening)}…`;
    button.setAttribute("aria-label", `Pick out one text (${text.label}), which begins: ${tokText(text.opening)}`);
    button.setAttribute("aria-pressed", "false");
    button.addEventListener("pointerenter", () => apply(t));
    button.addEventListener("pointerleave", () => apply(locked));
    button.addEventListener("focus", () => apply(t));
    button.addEventListener("blur", () => apply(locked));
    button.addEventListener("click", () => {
      locked = locked === t ? null : t;
      buttons.forEach(([b, k]) => b.setAttribute("aria-pressed", String(k === locked)));
      apply(locked ?? t);
    });
    buttons.push([button, t]);
    group.append(button);
  }
  return node;
}

// a layer in words; between two layers the picture is interpolated, and says so (as the Depth tab does)
function layerWords(layer, blocks) {
  const l = Math.round(layer), between = Math.abs(layer - l) > 0.02;
  if (between) return { head: `Layer ${Math.floor(layer)} → ${Math.floor(layer) + 1}`, sub: "drawn in between, for the eye only" };
  return { head: `Layer ${l}`, sub: l === 0 ? "after the embedding, before block 1" : `after block ${l} of ${blocks}` };
}

// ---------------------------------------------------------------------------------------------- hero
async function hero(figure, body) {
  const data = await loadSet(), { set } = data, last = set.layers - 1, fit = set.fit;
  const state = { layer: set.default_layer, selected: set.preselect, highlight: null };
  body.textContent = "";
  body.classList.add("pd", "pd-hero");

  // play / scrub bar
  const bar = el("div", "pd-bar"), play = el("button", "pf-btn", "Play"), track = el("div", "pd-track");
  play.type = "button";
  const range = el("input", "pf-range");
  Object.assign(range, { type: "range", min: "0", max: String(last), step: "0.01" });
  range.setAttribute("aria-label", "Layer");
  const ticks = el("div", "pd-ticks");
  ticks.setAttribute("aria-hidden", "true");
  for (let l = 0; l <= last; l += 4) {
    const tick = el("span", "", l === 0 ? "embedding" : `block ${l}`);
    tick.style.setProperty("--at", l / last);
    tick.dataset.short = String(l);
    ticks.append(tick);
  }
  track.append(range, ticks);
  const where = el("p", "pd-where");
  where.setAttribute("aria-live", "off");
  bar.append(play, track, where);

  // the two panels
  const plots = el("div", "pd-pair");
  const panels = set.models.map((model, m) => {
    const panel = new Scatter(data, { model: m, axisLabels: true, count: true });
    const wrap = el("div", "pd-panel"), head = el("p", "pd-head");
    head.append(el("b", "", model.name));
    if (m === 0) head.append(el("span", "", ` the first two axes of its own map (modes ${set.axes[0]} and ${set.axes[1]})`));
    else {
      head.append(el("span", "", ` turned onto ${set.models[0].name}'s axes by one fitted rotation`));
      if (fit.weak || fit.cuts_band) {
        // the cue the Depth tab shows on a turned plot; what it means is spelled out in the note under the figure
        head.append(" ", el("span", "pd-cue", [fit.weak ? `weak in ${fit.weak_directions} of ${fit.k} directions` : "", fit.cuts_band ? "unstable fit" : ""].filter(Boolean).join(" · ")));
      }
    }
    panel.canvas.setAttribute("aria-label", `${model.name}: ${int(set.n)} token positions of ${set.texts.length} texts as dots, coloured by text. Arrow keys move the selected token.`);
    wrap.append(head, panel.canvas);
    plots.append(wrap);
    return panel;
  });

  const readout = tokenReadout(data);
  const legend = textLegend(data, state, () => paint());
  const note = el("p", "pd-note");
  const caveats = [fit.weak ? `${fit.weak_directions} of the ${fit.k} fitted directions ${fit.weak_directions === 1 ? "has" : "have"} almost no counterpart in the other model, so that part of the rotation is poorly determined` : "",
    fit.cuts_band ? `the first ${fit.k} modes cut a group of near-tied modes, so the rotation is not stable` : ""].filter(Boolean);
  note.textContent = `The ring is the same token in both maps; the line is its path from layer 0 (the open square). `
    + `Point at or tap any dot to follow that token (keyboard: arrow keys on a map). `
    + `What the rotation leaves on tokens held out from its fit: ${num(fit.held_out)}, where 0 would be identical maps and tokens matched at random give ${num(fit.random)}${caveats.length ? `; ${caveats.join("; ")}` : ""}. `
    + `Between layers the dots slide in straight lines, for the eye only.`;
  body.append(bar, legend, plots, readout.node, note);

  let palette = readPalette(body), frame = 0, timer = 0, untouched = true;
  function paint() {
    for (const panel of panels) panel.render(state, palette);
    readout.show(state.selected);
    const words = layerWords(state.layer, set.blocks);
    where.replaceChildren(el("b", "", words.head), el("span", "", words.sub));
    range.value = String(state.layer);
    range.setAttribute("aria-valuetext", `${words.head}, ${words.sub}`);
  }
  function pause() {
    cancelAnimationFrame(frame); clearInterval(timer);
    frame = timer = 0;
    play.textContent = "Play";
    play.setAttribute("aria-label", "Play through the layers");
  }
  function setLayer(layer) { state.layer = Math.max(0, Math.min(last, layer)); paint(); }
  play.addEventListener("click", () => {
    if (frame || timer) { pause(); setLayer(Math.round(state.layer)); return; }
    if (untouched || state.layer >= last) setLayer(0);            // the first Play shows the whole depth, not its tail
    untouched = false;
    play.textContent = "Pause";
    play.setAttribute("aria-label", "Pause");
    if (reducedMotion()) {
      timer = setInterval(() => { setLayer(Math.round(state.layer) + 1); if (state.layer >= last) pause(); }, STEP_MS);
      return;
    }
    const start = performance.now() - state.layer / LAYERS_PER_SECOND * 1000;
    const tick = now => {
      setLayer((now - start) / 1000 * LAYERS_PER_SECOND);
      if (state.layer < last) frame = requestAnimationFrame(tick);
      else pause();
    };
    frame = requestAnimationFrame(tick);
  });
  range.addEventListener("input", () => { pause(); untouched = false; setLayer(range.valueAsNumber); });
  range.addEventListener("change", () => setLayer(Math.round(range.valueAsNumber)));       // rest on a measured layer
  range.addEventListener("keydown", event => {
    const step = { ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1 }[event.key];
    if (!step) return;
    event.preventDefault(); pause(); untouched = false;
    setLayer(Math.round(state.layer) + step);
  });
  bindSelection(data, panels, state, paint);
  pause();
  return { draw() { palette = readPalette(body); paint(); }, pause };
}

// ---------------------------------------------------------------------------------------------- depth-stills
async function depthStills(figure, body) {
  const data = await loadSet(), { set } = data;
  const state = { selected: set.preselect, highlight: null };
  body.textContent = "";
  body.classList.add("pd", "pd-stills");
  const title = el("p", "pd-title");
  title.append(el("b", "", set.models[0].name), ` · the same ${int(set.n)} token positions at five of its ${set.layers} layers · the same two axes (modes ${set.axes[0]} and ${set.axes[1]}) in every panel`);
  const grid = el("div", "pd-grid");
  const panels = set.still_layers.map((layer, k) => {
    const panel = new Scatter(data, { model: 0, axisLabels: k === 0, count: false });
    panel.layer = layer;
    const wrap = el("div", "pd-panel"), head = el("p", "pd-head");
    head.append(el("b", "", `Layer ${layer}`), el("span", "", layer === 0 ? " after the embedding" : ` after block ${layer}`));
    panel.canvas.setAttribute("aria-label", `${set.models[0].name} at layer ${layer}: ${int(set.n)} token positions as dots, coloured by text. Arrow keys move the selected token.`);
    wrap.append(head, panel.canvas);
    grid.append(wrap);
    return panel;
  });
  const readout = tokenReadout(data);
  grid.append(readout.node);
  const legend = textLegend(data, state, () => paint());
  const note = el("p", "pd-note", "The ring marks one token in all five panels; the line is its whole path, from layer 0 (the open square) to the last layer. Point at or tap any dot to follow that token instead.");
  body.append(title, legend, grid, note);
  let palette = readPalette(body);
  function paint() {
    for (const panel of panels) panel.render({ ...state, layer: panel.layer, trailTo: set.layers - 1 }, palette);
    readout.show(state.selected);
  }
  bindSelection(data, panels, state, paint);
  return { draw() { palette = readPalette(body); paint(); } };
}

// ---------------------------------------------------------------------------------------------- overlap
// three marks per construction set on a 0-to-1 line: the two models' tokens paired correctly, each token paired with a
// random occurrence of the same word piece, and tokens paired at random (entry D1's question 3)
async function overlap(figure, body) {
  const record = await loadAsset("depth/overlap.json");
  const lead = record.rows.find(row => row.set === record.lead);
  const bySize = (a, b) => a.texts - b.texts;
  // the document sets first; then, marked, a set whose cutoff is flagged and the set of random tokens
  const drawn = [...record.rows.filter(row => row.documents && !row.flagged && row !== lead).sort(bySize),
    ...record.rows.filter(row => row.documents && row.flagged).sort(bySize), ...record.rows.filter(row => !row.documents)];
  const mark = row => (row.flagged ? " †" : "") + (row.documents ? "" : " ‡");
  const count = row => (row.documents ? `${row.texts} text${row.texts === 1 ? "" : "s"}` : "random tokens");
  const kinds = row => (row.documents && row.texts <= 2 ? ` · ${row.kinds.map(kind => kind.replace(/^a /, "")).join(", ")}` : "");
  body.textContent = "";
  body.classList.add("po");
  const title = el("p", "po-title", "How much overlap survives if we change which occurrences are matched?");
  const sub = el("p", "po-sub", `To compare two models' maps, each token occurrence in one is paired with an occurrence in the other. Plotted: the overlap of the maps' first ${record.k} modes, all layers together; 0 = nothing in common, 1 = the same ${record.k}-dimensional space.`);
  const stage = el("div", "po-stage"), svg = svgElement("svg", { class: "po-svg", role: "group" });
  svg.setAttribute("aria-label", `For the ${count(lead)} of the map at the top: overlap ${num(lead.matched)} with each token paired with itself, ${num(lead.same_piece.mean)} with each token paired with a random occurrence of the same word piece, ${num(lead.random.mean, 3)} with tokens paired at random.`);
  const labels = [
    { key: "matched", cls: "po-lab po-matched", value: num(lead.matched), words: "each token paired with itself in the other model" },
    { key: "same", cls: "po-lab po-same", value: num(lead.same_piece.mean), words: "paired with a random occurrence of the same word piece", more: `${pct(lead.in_place)} of tokens end up paired with themselves anyway` },
    { key: "random", cls: "po-lab po-random", value: num(lead.random.mean, 3), words: "paired with any token, at random" },
  ].map(spec => {
    const node = el("div", spec.cls);
    node.append(el("b", "", spec.value), el("span", "", spec.words));
    if (spec.more) node.append(el("small", "", spec.more));
    stage.append(node);
    return { ...spec, node };
  });
  stage.prepend(svg);
  const readout = el("p", "po-read");
  readout.setAttribute("aria-live", "polite");
  const idle = "Point at or tap a fainter row for its three values.";
  let chosen = null;                                              // the set whose values the readout shows; it stays until another row is picked
  const flagNote = `its cutoff at ${record.k} modes splits a group of near-tied modes in one model, so its values are not stable`;
  const randomNote = row => `the word-piece pairing leaves ${pct(row.in_place)} of its tokens paired with themselves, so its diamond says little`;
  const describe = row => `${count(row)}${kinds(row)}: ${num(row.matched)} paired with itself · ${num(row.same_piece.mean)} with the same word piece (${num(row.same_piece.min)} to ${num(row.same_piece.max)} over the re-pairings; ${pct(row.in_place)} of tokens end up paired with themselves) · ${num(row.random.mean, 3)} at random`
    + (row.flagged ? `. † ${flagNote[0].toUpperCase()}${flagNote.slice(1)}.` : "") + (row.documents ? "" : `. ‡ ${randomNote(row)[0].toUpperCase()}${randomNote(row).slice(1)}.`);
  const notes = [`Diamonds and squares are means of ${record.draws} random re-pairings; a short line through a diamond is their range where it is wider than the mark (for the ${count(lead)}: ${num(lead.same_piece.min)} to ${num(lead.same_piece.max)}).`,
    "Fainter rows: the other sets of tokens that maps were built from, compared the same way."];
  if (drawn.some(row => row.flagged)) notes.push(`† ${flagNote}.`);
  for (const row of drawn.filter(row => !row.documents)) notes.push(`‡ a set of random tokens: ${randomNote(row)}.`);
  const note = el("p", "pd-note", notes.join(" "));
  body.append(title, sub, stage, readout, note);

  let drawnWidth = 0, restoring = false;
  function draw() {
    const W = stage.clientWidth;
    if (!W || W === drawnWidth) return;                           // colours follow the theme through CSS; only a new width needs a new layout
    drawnWidth = W;
    const focused = svg.contains(document.activeElement) ? document.activeElement.dataset.set : null;
    const narrow = W < 520, x0 = narrow ? 104 : 196, x1 = W - (narrow ? 14 : 24), x = linearScale(0, 1, x0, x1);
    const yLead = narrow ? 104 : 72, yRows = yLead + (narrow ? 132 : 108), rowH = 22, yAxis = yRows + drawn.length * rowH + 6, H = yAxis + 34;
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    svg.style.height = `${H}px`;
    svg.replaceChildren();
    const add = (tag, attributes, text) => { const node = svgElement(tag, attributes); if (text != null) node.textContent = text; svg.append(node); return node; };
    for (const v of [0, 0.25, 0.5, 0.75, 1]) {
      add("line", { class: "po-grid", x1: x(v), x2: x(v), y1: yLead - 12, y2: yAxis });
      add("text", { class: "po-tick", x: x(v), y: yAxis + 16, "text-anchor": "middle" }, String(v));
    }
    add("text", { class: "po-axis", x: x(0.5), y: yAxis + 31, "text-anchor": "middle" }, "overlap");
    const marks = (row, y, big) => {
      const group = svgElement("g", { class: `po-row${big ? " po-lead" : ""}${row.flagged || !row.documents ? " po-open" : ""}` });
      const r = big ? 6.5 : 3.6, at = x(row.same_piece.mean), far = x(row.random.mean);
      group.append(svgElement("line", { class: "po-rule", x1: x0, x2: x1, y1: y, y2: y }),
        svgElement("line", { class: "po-range", x1: x(row.same_piece.min), x2: x(row.same_piece.max), y1: y, y2: y }),
        svgElement("rect", { class: "po-m-random", x: far - r * 0.85, y: y - r * 0.85, width: r * 1.7, height: r * 1.7 }),
        svgElement("circle", { class: "po-m-matched", cx: x(row.matched), cy: y, r }),
        svgElement("rect", { class: "po-m-same", x: at - r * 0.9, y: y - r * 0.9, width: r * 1.8, height: r * 1.8, transform: `rotate(45 ${at} ${y})` }));
      return group;
    };
    // the lead row, with its three direct labels (HTML over the drawing, so the text wraps)
    svg.append(marks(lead, yLead, true));
    add("text", { class: "po-name po-name-lead", x: 0, y: yLead - 2 }, count(lead));
    add("text", { class: "po-name-sub", x: 0, y: yLead + 14 }, narrow ? "the top map" : "the map at the top");
    const place = (label, centre, width, side, alignLeft) => {
      const l = alignLeft ? centre - 6 : Math.max(0, Math.min(W - width, centre - width / 2));
      label.node.style.cssText = `left:${l}px;width:${width}px;${side === "above" ? `bottom:calc(100% - ${yLead - 14}px)` : `top:${yLead + 14}px`};text-align:${alignLeft ? "left" : "center"}`;
      add("line", { class: "po-lead-line", x1: centre, x2: centre, y1: side === "above" ? yLead - 13 : yLead + 13, y2: side === "above" ? yLead - 9 : yLead + 9 });
    };
    const by = Object.fromEntries(labels.map(label => [label.key, label]));
    place(by.matched, x(lead.matched), narrow ? 118 : 190, "above", false);
    place(by.random, x(lead.random.mean), narrow ? 96 : 150, "above", true);
    place(by.same, x(lead.same_piece.mean), narrow ? 176 : 250, "below", false);
    add("text", { class: "po-name-sub po-others", x: 0, y: yRows - 14 }, "other sets of tokens");
    drawn.forEach((row, k) => {
      const y = yRows + k * rowH + rowH / 2 - 4, group = marks(row, y, false);
      group.setAttribute("tabindex", "0");
      group.dataset.set = row.set;
      group.setAttribute("role", "img");
      group.setAttribute("aria-label", describe(row));
      group.prepend(svgElement("rect", { class: "po-hit", x: 0, y: y - rowH / 2, width: W, height: rowH }));
      const label = svgElement("text", { class: "po-name", x: 0, y: y + 4 });
      label.textContent = count(row) + (narrow ? "" : kinds(row)) + mark(row);
      group.append(label);
      if (row.set === chosen) group.setAttribute("data-active", "");
      const show = () => {
        if (restoring) return;                                    // focus put back after a redraw is not a new choice
        chosen = row.set;
        for (const other of svg.querySelectorAll(".po-row[data-active]")) other.removeAttribute("data-active");
        group.setAttribute("data-active", "");
        readout.textContent = describe(row);
      };
      group.addEventListener("pointerenter", show);
      group.addEventListener("pointerdown", show);
      group.addEventListener("focus", show);
      svg.append(group);
      if (row.set === focused) { restoring = true; group.focus(); restoring = false; }
    });
    if (!chosen) readout.textContent = idle;
  }
  return { draw };
}

export const figures = { hero, "depth-stills": depthStills, overlap };
