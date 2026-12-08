// Primer figures: schematics and the toys (network, fork, toy-graph, stack, lags, probe).
// Each renderer is `async (figure, body) => ({ draw, pause? })`: build the DOM inside `body` once, and make `draw()`
// lay it out for the current size (it is called again on resize, theme change and when scrolled back into view).
//
// Colours are CSS classes on design tokens (css/primer-fig-diagrams.css), so a theme change needs no redraw.
// Numbers that appear as text are never typed here: they are read from a `data-` attribute of the <figure> when the
// page supplies one, otherwise from the build's own fact files (assets/x/*.facts.json), and the toys' numbers come
// from assets/primer/toys.json (site/primer/make_toys.py).
import { svgElement as S, loadAsset, sharedMemory } from "./util.js";

// ------------------------------------------------------------------ small helpers
const el = (tag, cls, html) => { const e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; };
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));

// KaTeX is loaded by a deferred script; wait for it (briefly) so labels are typeset, not left as source
async function ready() { for (let i = 0; i < 60 && !window.katex; i++) await new Promise(r => setTimeout(r, 50)); }
function tex(src, display = false) {
  if (!window.katex) return `<span class="dg-texraw">${src.replace(/[&<>]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]))}</span>`;
  return window.katex.renderToString(src, { displayMode: display, throwOnError: false, trust: true, strict: "ignore" });
}
// text with $maths$ in it -> HTML (the text parts are this file's own strings)
const rich = s => { const parts = String(s).split(/\$([^$]+)\$/); return parts.map((part, i) => {
  if (i % 2 === 0) return i && /^[.,;:)]/.test(part) ? part.slice(1) : part;
  const next = parts[i + 1] || ""; return /^[.,;:)]/.test(next) ? `<span class="dg-nw">${tex(part)}${next[0]}</span>` : tex(part);
}).join(""); };
const texNum = s => String(s).replace(/,/g, "{,}");          // 2,048 inside maths

// a number for a figure: the page's data- attribute if it gives one, else a build fact (assets/x/<file>.facts.json)
async function fact(figure, attr, file, key) {
  if (figure.dataset[attr]) return figure.dataset[attr];
  try { const f = await loadAsset(`../x/${file}.facts.json`); return f[key]?.text ?? null; } catch (e) { console.warn(`primer diagrams: fact ${file}.${key} unavailable`, e); return null; }
}
const int = s => s == null ? null : parseInt(String(s).replace(/[^\d]/g, ""), 10);

// a seeded generator for marks that are only illustrative (clouds, miniature scatters)
function rng(seed) { let a = seed >>> 0; return () => { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
function gauss(r) { return Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(6.2832 * r()); }

// An SVG with HTML labels laid over it. `px` stages are drawn at one unit per CSS pixel and rebuilt when the width
// changes; scaled stages keep their viewBox and stretch, with labels placed in percent.
function stage(parent, cls = "") {
  const wrap = el("div", `dg-stage ${cls}`.trim()), svg = S("svg", { class: "dg-svg" }), labs = el("div", "dg-labs");
  wrap.append(svg, labs); parent.append(wrap);
  const st = {
    wrap, svg, labs, w: 0, h: 0, scaled: false,
    reset(w, h, scaled = false) {
      st.w = w; st.h = h; st.scaled = scaled; svg.replaceChildren(); labs.replaceChildren();
      svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
      if (scaled) { svg.removeAttribute("width"); svg.removeAttribute("height"); wrap.style.height = ""; wrap.style.aspectRatio = `${w} / ${h}`; }
      else { svg.setAttribute("width", w); svg.setAttribute("height", h); wrap.style.height = `${h}px`; wrap.style.aspectRatio = ""; }
    },
    add(tag, attrs = {}, parentNode = svg) { const n = S(tag, attrs); parentNode.append(n); return n; },
    // align: c centre, l left-middle, r right-middle, t centred below the point, b centred above it, lt, rt, lb, rb
    label(x, y, html, cls = "", align = "c") {
      const s = el("span", `dg-lab dg-${align} ${cls}`.trim(), rich(html)); st.place(s, x, y); labs.append(s); return s;
    },
    place(node, x, y) { node.style.left = st.scaled ? `${100 * x / st.w}%` : `${x}px`; node.style.top = st.scaled ? `${100 * y / st.h}%` : `${y}px`; },
    // pointer position in viewBox units
    at(e) { const r = svg.getBoundingClientRect(); return [(e.clientX - r.left) * st.w / r.width, (e.clientY - r.top) * st.h / r.height]; },
  };
  return st;
}
const arrowHead = (st, x, y, dir, cls = "dg-arrowhead", s = 4.5) => {       // a small filled head at (x, y) pointing up/down/left/right
  const d = { up: [[-s, s * 1.4], [s, s * 1.4]], down: [[-s, -s * 1.4], [s, -s * 1.4]], right: [[-s * 1.4, -s], [-s * 1.4, s]], left: [[s * 1.4, -s], [s * 1.4, s]] }[dir];
  return st.add("path", { class: cls, d: `M${x} ${y}L${x + d[0][0]} ${y + d[0][1]}L${x + d[1][0]} ${y + d[1][1]}Z` });
};
// nearest of `pts` ([x, y] in viewBox units) to a pointer event, within `reach` CSS pixels
function nearest(st, pts, e, reach = 22) {
  const [mx, my] = st.at(e), k = st.w / st.svg.getBoundingClientRect().width; let best = -1, bd = (reach * k) ** 2;
  pts.forEach((p, i) => { if (!p) return; const d = (p[0] - mx) ** 2 + (p[1] - my) ** 2; if (d < bd) { bd = d; best = i; } });
  return best;
}
// point at, tap or use the arrow keys to choose one of n things; `pts()` gives their current positions
function choose(st, pts, n, get, set, label, which = i => i) {
  const pick = e => { const i = nearest(st, pts(), e); if (i >= 0 && which(i) !== get()) set(which(i)); };
  st.svg.addEventListener("pointermove", e => { if (e.pointerType === "mouse") pick(e); });
  st.svg.addEventListener("pointerdown", pick);
  st.svg.setAttribute("tabindex", "0"); st.svg.setAttribute("role", "group"); st.svg.setAttribute("aria-label", label);
  st.svg.addEventListener("keydown", e => {
    const step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key];
    if (!step) return; e.preventDefault(); set((get() + step + n) % n);
  });
}
const diverge = v => {                // -1..1 -> a CSS colour between the theme's negative, middle and positive tokens
  const t = Math.round(100 * Math.pow(clamp(Math.abs(v), 0, 1), 0.8));
  return `color-mix(in oklab, var(${v < 0 ? "--neg" : "--pos"}) ${t}%, var(--dg-mid))`;
};
function segmented(parent, labels, onPick, picked, name) {
  const seg = el("div", "dg-seg"); seg.setAttribute("role", "group"); seg.setAttribute("aria-label", name);
  const bs = labels.map((l, i) => {
    const b = el("button", "dg-segb", l); b.type = "button"; b.setAttribute("aria-pressed", String(i === picked));
    b.addEventListener("click", () => { bs.forEach((x, j) => x.setAttribute("aria-pressed", String(j === i))); onPick(i); });
    seg.append(b); return b;
  });
  parent.append(seg); return seg;
}
// a figure whose pixel layout depends on its width: `layout(w)` rebuilds, `update()` restyles for the current state
function widthDriven(body, layout, update) {
  let last = -1;
  return { draw() { const w = Math.round(body.clientWidth); if (!w) return; if (w !== last) { last = w; layout(w); } update(); } };
}

// ================================================================== 1 · the network, and one position's vector at three layers
async function network(figure, body) {
  await ready();
  const blocks = int(await fact(figure, "blocks", "depth", "blocks"));
  const arch = await fact(figure, "arch", "viewer", "arch");
  const width = figure.dataset.width || (arch && (/width\s+([\d,]+)/.exec(arch) || [])[1]) || null;
  if (!blocks) throw new Error("network: the number of blocks is not available");
  const TOK = ["The", "cat", "sat", "on", "the"], NEXT = ["cat", "sat", "on", "the", "mat"], n = TOK.length;
  const reads = [blocks, Math.round(blocks / 2), 0];                               // top to bottom
  const dim = width ? `\\mathbb{R}^{${texNum(width)}}` : "\\mathbb{R}^{d}";
  // illustrative clouds: a few blobs each, and where the five drawn positions sit in them
  const clouds = reads.map((_, c) => {
    const r = rng(11 + 7 * c), cs = Array.from({ length: 3 + c % 2 }, () => [1.3 * (r() - .5), 1.3 * (r() - .5), .16 + .16 * r()]);
    const pt = () => { const k = cs[Math.floor(r() * cs.length)]; return [clamp(k[0] + k[2] * gauss(r), -.92, .92), clamp(k[1] + k[2] * gauss(r), -.92, .92)]; };
    return { bg: Array.from({ length: 70 }, pt), tok: Array.from({ length: n }, pt) };
  });
  let sel = 2, parts = null;

  body.replaceChildren(); body.classList.add("dg-plain");
  const root = el("div", "dg dg-net"); body.append(root);
  root.append(el("p", "dg-title", rich(`A language model with ${blocks} blocks. After every block $\\ell$, each token position $i$ holds a vector $x^{(\\ell)}_i \\in ${dim}$.`)));
  const st = stage(root);
  const key = el("p", "dg-key"); root.append(key);
  key.innerHTML = `<span><i class="dg-sw dg-sw-stream"></i>residual stream: one vector per position, which every block reads and adds to</span><span><i class="dg-sw dg-sw-cloud"></i>clouds: every position of every text at that layer</span><span>A schematic: the words, the predictions and the clouds’ shapes are illustrative, not model output.</span>`;
  const out = el("p", "dg-readout"); out.setAttribute("aria-live", "polite"); root.append(out);

  function layout(W) {
    const wide = W >= 690, mL = wide ? 104 : 70, netW = wide ? clamp(W * 0.44, 280, 350) : Math.min(W - mL - 4, 440), cs = netW / n;
    const pitch = wide ? 15 : 12, bh = pitch - 4, row = wide ? 32 : 28, half = blocks - reads[1];
    const xc = j => mL + cs * (j + .5);
    const yPred = 17, yUn = 36, yR16 = yUn + 14 + row / 2, yB1 = yUn + 14 + row;                    // top group of blocks starts at yB1
    const yR8 = yB1 + half * pitch + row / 2, yB2 = yB1 + half * pitch + row;
    const yR0 = yB2 + reads[1] * pitch + row / 2, yEm = yB2 + reads[1] * pitch + row, yTok = yEm + 14 + 20, hNet = yTok + 32;
    const rowY = [yR16, yR8, yR0];
    const cz = wide ? Math.min(112, (hNet - 40) / 3) : Math.min(124, (W - 12 - 24) / 3);
    const H = wide ? hNet : hNet + 20 + cz + 46;
    st.reset(W, H);
    const g = { bands: st.add("g"), lines: st.add("g"), marks: st.add("g"), hit: st.add("g") };
    // embedding and unembedding (outlined), the blocks (filled slabs across all positions)
    for (const [y, name] of [[yUn, "final norm, unembedding"], [yEm, "embedding"]]) {
      st.add("rect", { class: "dg-slab dg-slab-io", x: mL, y, width: netW, height: 14, rx: 4 }, g.bands);
      st.label(mL + netW / 2, y + 7, name, "dg-tiny dg-onslab dg-slabname");
    }
    for (let b = blocks; b >= 1; b--) {
      const y = b > reads[1] ? yB1 + (blocks - b) * pitch : yB2 + (reads[1] - b) * pitch;
      st.add("rect", { class: "dg-slab", x: mL, y, width: netW, height: bh, rx: 3 }, g.bands);
      if (b === blocks || b === reads[1] + 1 || b === reads[1] || b === 1) st.label(mL - 8, y + bh / 2, `block ${b}`, "dg-mute dg-small", "r");
    }
    // one line per position (the residual stream), tokens below, predictions above
    const cols = TOK.map((t, j) => {
      const x = xc(j), line = st.add("path", { class: "dg-stream", d: `M${x} ${yTok - 12}V${yPred + 15}` }, g.lines);
      const head = arrowHead(st, x, yPred + 12, "up", "dg-streamhead");
      const dots = rowY.map(y => st.add("circle", { class: "dg-vec", cx: x, cy: y, r: 3.2 }, g.marks));
      const chip = st.label(x, yTok, t, "dg-chip"), pred = st.label(x, yPred, NEXT[j], "dg-chip dg-chip-out");
      const hit = st.add("rect", { class: "dg-hit", x: x - cs / 2, y: 0, width: cs, height: hNet, tabindex: 0, role: "button", "aria-label": `Position ${j + 1} of ${n}: the token “${t}”` }, g.hit);
      hit.addEventListener("pointerenter", () => pick(j)); hit.addEventListener("pointerdown", () => pick(j)); hit.addEventListener("focus", () => pick(j));
      hit.addEventListener("keydown", e => {
        const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
        if (step) { e.preventDefault(); parts.cols[(j + step + n) % n].hit.focus(); } else if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(j); }
      });
      return { x, line, head, dots, chip, pred, hit };
    });
    st.label(mL - 8, yTok, "tokens in", "dg-mute dg-small", "r");
    st.label(mL - 8, yPred, wide ? "next token,<br>predicted" : "next<br>token", "dg-mute dg-small dg-ral", "r");
    const posLab = st.label(0, yTok + 13, "position $i$", "dg-acc dg-small", "t");
    // read points: rows of vectors, and the cloud each row is
    reads.forEach((l, c) => st.label(mL - 8, rowY[c], `layer ${l}`, "dg-strong", "r"));
    const vecLab = reads.map(l => st.label(0, 0, `$x^{(${l})}_i$`, "dg-acc dg-math", "l"));
    const cl = reads.map((l, c) => {
      const cx = mL + netW + 58 + cz / 2, cy = wide ? clamp(rowY[c], cz / 2 + 2, H - cz / 2 - 2) : hNet + 20 + cz / 2;
      const span = Math.min(W - 12, 3 * cz + 60), kx = wide ? cx : (W - span) / 2 + cz / 2 + (2 - c) * ((span - cz) / 2);                       // on a phone: layer 0 on the left
      st.add("rect", { class: "dg-panel", x: kx - cz / 2, y: cy - cz / 2, width: cz, height: cz, rx: 8 });
      if (wide) { st.add("path", { class: "dg-leader", d: `M${mL + netW + 6} ${rowY[c]}H${kx - cz / 2 - 8}` }); arrowHead(st, kx - cz / 2 - 3, rowY[c], "right", "dg-leaderhead", 3.5); }
      const P = p => [kx + p[0] * cz * .46, cy - p[1] * cz * .46];
      for (const p of clouds[c].bg) { const [x, y] = P(p); st.add("circle", { class: "dg-clouddot", cx: x, cy: y, r: 1.7 }); }
      const tok = clouds[c].tok.map(p => { const [x, y] = P(p); return st.add("circle", { class: "dg-clouddot", cx: x, cy: y, r: 1.7 }); });
      const lab = st.label(0, 0, `$x^{(${l})}_i$`, "dg-acc dg-math dg-pill", "l");
      const where = l === 0 ? "after the embedding" : `after block ${l}`;
      if (wide) { st.label(kx + cz / 2 + 12, cy - 9, `layer ${l}`, "dg-strong", "l"); st.label(kx + cz / 2 + 12, cy + 9, where, "dg-mute dg-small", "l"); }
      else { st.label(kx, cy + cz / 2 + 6, `layer ${l}`, "dg-strong", "t"); st.label(kx, cy + cz / 2 + 24, where, "dg-mute dg-tiny", "t"); }
      return { tok, lab, P, kx, cz };
    });
    parts = { cols, posLab, vecLab, cl, rowY, st, cs };
  }
  function pick(j) { if (j === sel) return; sel = j; update(); }
  function update() {
    if (!parts) return;
    const { cols, posLab, vecLab, cl, rowY } = parts;
    cols.forEach((c, j) => {
      const on = j === sel;
      c.line.classList.toggle("dg-on", on); c.head.classList.toggle("dg-on", on); c.chip.classList.toggle("dg-on", on); c.hit.setAttribute("aria-pressed", String(on));
      c.dots.forEach(d => { d.classList.toggle("dg-on", on); d.setAttribute("r", on ? 5 : 3.2); });
    });
    parts.st.place(posLab, cols[sel].x, parseFloat(posLab.style.top));
    vecLab.forEach((lab, c) => { const right = sel < cols.length - 1; lab.className = `dg-lab dg-acc dg-math dg-halo ${right ? "dg-l" : "dg-r"}`; parts.st.place(lab, cols[sel].x + (right ? 9 : -9), rowY[c] - 1); });
    cl.forEach((c, k) => {
      c.tok.forEach((d, j) => { const on = j === sel; d.setAttribute("class", on ? "dg-cloudsel" : "dg-clouddot"); d.setAttribute("r", on ? 5 : 1.7); if (on) d.parentNode.append(d); });
      const [x, y] = c.P(clouds[k].tok[sel]), right = x < c.kx + c.cz * .1;
      c.lab.className = `dg-lab dg-acc dg-math dg-pill ${right ? "dg-l" : "dg-r"}`; parts.st.place(c.lab, x + (right ? 9 : -9), y - 1);
    });
    out.innerHTML = rich(`Position $i$ is token ${sel + 1} of ${n}, “${TOK[sel]}”: one vector at every layer, the same position in each cloud. Point at another token to move it.`);
  }
  return widthDriven(body, layout, update);
}

// ================================================================== 2 · one model, three pictures
async function fork(figure, body) {
  await ready();
  const [blocks, probes] = await Promise.all([fact(figure, "blocks", "depth", "blocks"), fact(figure, "probes", "hk", "probes")]);
  const knn = figure.dataset.knn || null, near = figure.dataset.near || null, last = int(blocks);
  const nearestN = knn ? `its ${knn} nearest` : "its nearest tokens";
  const tests = probes ? `each of ${probes} test inputs` : "each of many test inputs";
  body.replaceChildren(); body.classList.add("dg-plain");
  const root = el("div", "dg dg-fork"); body.append(root);

  // the source: a small picture of the model, and three lines down to the branches
  const top = el("div", "dg-forktop"), icon = stage(top, "dg-forkicon"); root.append(top);
  icon.reset(92, 60, true);
  for (let k = 0; k < 4; k++) icon.add("rect", { class: "dg-slab", x: 3, y: 10 + k * 11, width: 86, height: 7, rx: 2 });
  for (let j = 0; j < 5; j++) icon.add("path", { class: "dg-stream", d: `M${13 + j * 16.5} 56V6` });
  for (let j = 0; j < 5; j++) for (const y of [8, 30, 52]) icon.add("circle", { class: "dg-vec", cx: 13 + j * 16.5, cy: y, r: 2.2 });
  top.append(el("p", "dg-forklab", "<b>A language model reading text</b><br>its vectors at every layer and position"));
  const tines = stage(root, "dg-forktines"); tines.reset(1100, 30, true);
  for (const x of [176, 550, 924]) { tines.add("path", { class: "dg-forkline", d: `M550 0V10H${x}V25` }); arrowHead(tines, x, 29, "down", "dg-forkhead", 4); }
  const grid = el("div", "dg-forkgrid"); root.append(grid);

  const scatter = (m, x0, y0, w, h, count, seed) => { const r = rng(seed), pts = []; for (let i = 0; i < count; i++) { const p = [x0 + w * (.5 + .2 * gauss(r)), y0 + h * (.5 + .2 * gauss(r))]; p[0] = clamp(p[0], x0 + 9, x0 + w - 9); p[1] = clamp(p[1], y0 + 9, y0 + h - 9); pts.push(p); m.add("circle", { class: "dg-clouddot", cx: p[0], cy: p[1], r: 1.8 }); } return pts; };
  const mini = (parent, h = 104) => { const m = stage(parent, "dg-mini"); m.reset(300, h, true); return m; };

  // ---- drawings of the Depth embedding branch: three layer planes, the same seven tokens on each
  const PX = 96, PW = 124, PH = 19, SK = 30, planeY = k => 76 - k * 31;
  const nodes = [[.2, .3], [.38, .72], [.55, .25], [.7, .6], [.86, .3], [.3, .5], [.62, .82]];
  const drift = [[0, 0], [.05, -.06], [.1, -.1]];
  const nodeXY = (k, i) => { const u = clamp(nodes[i][0] + drift[k][0] * (i % 2 ? 1 : -1), .08, .92), v = clamp(nodes[i][1] + drift[k][1] * (i % 3 - 1), .12, .88); return [PX + PW * u + SK * (1 - v), planeY(k) + PH * v]; };
  const planeEdges = [[0, 5], [5, 1], [1, 3], [2, 3], [3, 4], [2, 0], [3, 6], [1, 6]];
  function planes(m, withLinks) {
    for (let k = 0; k < 3; k++) {
      const y = planeY(k);
      if (withLinks && k > 0) nodes.forEach((_, i) => { const p = nodeXY(k - 1, i), q = nodeXY(k, i); m.add("path", { class: `dg-thread${i === 3 ? " dg-on" : ""}`, d: `M${p[0]} ${p[1]}L${q[0]} ${q[1]}` }); });
      m.add("path", { class: "dg-plane", d: `M${PX + SK} ${y}H${PX + SK + PW}L${PX + PW} ${y + PH}H${PX}Z` });
      if (withLinks) for (const [a, b] of planeEdges.filter((_, q) => (q + k) % 4 !== 3)) { const p = nodeXY(k, a), q = nodeXY(k, b); m.add("path", { class: "dg-within", d: `M${p[0]} ${p[1]}L${q[0]} ${q[1]}` }); }
      nodes.forEach((_, i) => { const p = nodeXY(k, i); m.add("circle", { class: `dg-node${i === 3 ? " dg-on" : ""}`, cx: p[0], cy: p[1], r: i === 3 ? 3.8 : 2.5 }); });
      m.label(PX - 4, y + PH / 2 + 1, ["layer $\\ell - 1$", "layer $\\ell$", "layer $\\ell + 1$"][k], "dg-mute dg-tiny", "r");
    }
  }
  // ---- drawings of the census branch: two texts as rows of token boxes
  const rowsOf = (count, seed) => { const r = rng(seed), xs = []; let x = 8; for (let i = 0; i < count; i++) { const w = 9 + Math.round(r() * 12); if (x + w > 292) break; xs.push([x, w]); x += w + 3; } return xs; };
  const textA = rowsOf(22, 3), textB = rowsOf(22, 9);
  function texts(m, withLinks) {
    const yA = withLinks ? 40 : 28, yB = withLinks ? 78 : 66, q = 13;
    m.label(8, yA - 9, "one text", "dg-mute dg-tiny", "lb"); m.label(8, yB - 9, "another text", "dg-mute dg-tiny", "lb");
    textA.forEach(([x, w], i) => m.add("rect", { class: `dg-tok${withLinks && i === q ? " dg-on" : ""}`, x, y: yA - 6, width: w, height: 12, rx: 2 }));
    textB.forEach(([x, w]) => m.add("rect", { class: "dg-tok", x, y: yB - 6, width: w, height: 12, rx: 2 }));
    if (!withLinks) return;
    const cx = (T, i) => T[i][0] + T[i][1] / 2, x0 = cx(textA, q);
    for (const [i, kind] of [[q - 1, "near"], [q - 3, "near"], [2, "far"], [5, "far"]]) { const x1 = cx(textA, i), lift = 8 + Math.abs(x1 - x0) * .13; m.add("path", { class: `dg-nb dg-nb-${kind}`, d: `M${x0} ${yA - 7}C${x0} ${yA - 7 - lift} ${x1} ${yA - 7 - lift} ${x1} ${yA - 7}` }); m.add("rect", { class: `dg-tokfill dg-nb-${kind}`, x: textA[i][0], y: yA - 6, width: textA[i][1], height: 12, rx: 2 }); }
    for (const i of [4, 9, 12]) { const x1 = cx(textB, i); m.add("path", { class: "dg-nb dg-nb-other", d: `M${x0} ${yA + 7}L${x1} ${yB - 7}` }); m.add("rect", { class: "dg-tokfill dg-nb-other", x: textB[i][0], y: yB - 6, width: textB[i][1], height: 12, rx: 2 }); }
  }
  // ---- drawings of the Layer states branch
  function prefixes(m) {
    [3, 5, 7, 10].forEach((len, r) => { for (let i = 0; i < len; i++) m.add("rect", { class: `dg-in${i === 0 ? " dg-sep" : ""}${r === 2 ? " dg-on" : ""}`, x: 60 + i * 19, y: 12 + r * 21, width: 15, height: 13, rx: 2 }); });
    m.label(52, 60, "prefix $p$", "dg-acc dg-small", "r");
    m.label(60 + 10 * 19 + 6, 81, "…", "dg-mute", "l");
  }
  function asking(m) {
    // prefix inputs and one test input enter one block; its answer; a row of answers; the comparison table
    m.add("rect", { class: "dg-slab dg-slab-f", x: 6, y: 42, width: 104, height: 20, rx: 4 }); m.label(46, 52, "one block", "dg-tiny dg-onslab");
    for (let i = 0; i < 4; i++) { const x = 12 + i * 18; m.add("rect", { class: `dg-in${i === 0 ? " dg-sep" : ""}`, x, y: 80, width: 14, height: 12, rx: 2 }); m.add("path", { class: "dg-flow", d: `M${x + 7} 78V65` }); }
    m.add("rect", { class: "dg-probe", x: 90, y: 80, width: 14, height: 12, rx: 2 }); m.add("path", { class: "dg-flow", d: "M97 78V65" }); m.add("path", { class: "dg-flow", d: "M97 40V28" }); arrowHead(m, 97, 26, "up", "dg-flowhead", 3);
    for (let c = 0; c < 4; c++) m.add("rect", { class: "dg-cell dg-on", x: 92, y: 2 + c * 6, width: 10, height: 6 });
    m.label(97, 96, "test input", "dg-tiny dg-mute", "t"); m.label(12, 96, "prefix", "dg-tiny dg-mute", "lt");
    m.add("path", { class: "dg-flow", d: "M116 14H136" }); arrowHead(m, 138, 14, "right", "dg-flowhead", 3);
    for (let a = 0; a < 5; a++) for (let c = 0; c < 4; c++) m.add("rect", { class: "dg-cell dg-on", x: 144 + a * 13, y: 2 + c * 6, width: 10, height: 6 });
    m.label(212, 14, "…", "dg-mute", "l");
    m.label(176, 30, "its answers", "dg-tiny dg-mute", "t");
    m.add("path", { class: "dg-flow", d: "M176 48V58" }); arrowHead(m, 176, 60, "down", "dg-flowhead", 3);
    for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) m.add("rect", { class: `dg-kcell${r === 1 || c === 1 ? " dg-on" : ""}`, x: 152 + c * 12, y: 62 + r * 9.5, width: 12, height: 9.5 });
    m.label(206, 81, "prefixes compared<br>by their answers", "dg-tiny dg-mute dg-lal", "l");
  }
  // ---- what you see
  function seeDepth(m) {
    m.add("rect", { class: "dg-panel", x: 60, y: 4, width: 180, height: 96, rx: 8 });
    scatter(m, 60, 4, 180, 96, 60, 31);
    const path = [[96, 76], [128, 44], [176, 36], [206, 62]];
    m.add("path", { class: "dg-trail", d: `M${path[0]}C${path[1]} ${path[2]} ${path[3]}` });
    m.add("circle", { class: "dg-ghost", cx: 96, cy: 76, r: 4 }); m.add("circle", { class: "dg-ghost", cx: 151, cy: 46, r: 4 }); m.add("circle", { class: "dg-node dg-on", cx: 206, cy: 62, r: 5 });
    if (last != null) { m.label(96, 88, "layer 0", "dg-tiny dg-acc dg-halo", "t"); m.label(213, 62, `layer ${last}`, "dg-tiny dg-acc dg-halo", "l"); }
  }
  function seeText(m) {
    // token boxes tinted by where a token's neighbours sit (illustrative shares, the Viewer's three tints)
    const r = rng(41); let run = 0;
    [14, 38, 62, 86].forEach(y => { let x = 22; while (x < 262) { const w = 12 + Math.round(r() * 22); if (x + w > 278) break; if (r() < .3) run = Math.floor(r() * 3); const share = .25 + .6 * r(); m.add("rect", { class: "dg-word", x, y: y - 8, width: w, height: 16, rx: 2, style: `fill: color-mix(in oklab, var(${["--t-paper", "--t-far", "--t-near"][run]}) ${run ? Math.round(100 * share) : 100}%, var(--t-paper))` }); m.add("path", { class: "dg-wordink", d: `M${x + 3} ${y}H${x + w - 3}` }); x += w + 3; } });
  }
  function seeStates(m) {
    m.add("rect", { class: "dg-panel", x: 60, y: 2, width: 180, height: 90, rx: 8 });
    scatter(m, 60, 2, 180, 90, 54, 77);
    const tr = [[92, 76], [104, 58], [124, 48], [146, 52], [164, 38], [190, 30], [214, 36]];
    m.add("path", { class: "dg-trail", d: "M" + tr.map(p => p.join(" ")).join("L") });
    tr.forEach((p, i) => m.add("circle", { class: `dg-node${i === 4 ? " dg-on" : ""}`, cx: p[0], cy: p[1], r: i === 4 ? 5 : 3 }));
    m.label(172, 44, "prefix $p$", "dg-tiny dg-acc dg-halo", "lt");
    m.label(150, 95, "a line joins one document’s growing prefixes", "dg-tiny dg-mute", "t");
  }

  const branches = [
    { name: "Depth embedding", step: "#primer/p-neighbours", stepName: "step 2", tab: "#depth", tabName: "Depth embedding",
      alike: "Alike: neighbours in a layer’s cloud of vectors, followed through the layers.",
      rows: [[m => planes(m, false), "<b>Points:</b> selected token positions of a set of texts, repeated at every layer."],
        [m => planes(m, true), `Link each token to its nearest neighbours <span class="dg-k dg-k-within">within a layer</span> and to <span class="dg-k dg-k-thread">itself at the next layer</span>. Take as coordinates the smoothest functions on that graph whose values average to zero at each layer.`],
        [seeDepth, "<b>You see:</b> a map in which a token is a dot that moves with depth."]] },
    { name: "Neighbour census", step: "#primer/p-census", stepName: "step 3", tab: "#viewer", tabName: "Viewer",
      alike: "Alike: similar vectors at one layer, with or without their recent pasts.",
      rows: [[m => texts(m, false), "<b>Points:</b> the tokens of all the texts, at one layer."],
        [m => texts(m, true), `Rank all the other tokens by similarity to one token, optionally comparing their recent pasts too. Count where ${nearestN} sit: <span class="dg-k dg-k-other">other texts</span>, <span class="dg-k dg-k-far">same text, further away</span>, <span class="dg-k dg-k-near">same text, ${near ? `within ${near} tokens` : "nearby"}</span>.`],
        [seeText, "<b>You see:</b> the text, each token coloured by the mix of those three counts. No map is built."]] },
    { name: "Layer states", step: "#primer/p-probes", stepName: "step 4", tab: "#layers", tabName: "Layer states",
      alike: "Alike: one block gives similar answers to the same test inputs placed next.",
      rows: [[prefixes, "<b>Points:</b> prefixes, the openings of a document."],
        [asking, `Put a test input after the recorded prefix and run one block again, for ${tests}. Compare prefixes by the block’s answers; take the leading eigenvectors of that comparison table.`],
        [seeStates, "<b>You see:</b> a map in which a dot is a prefix."]] },
  ];
  const kick = ["The points", "What is done", "What you see"];
  for (const b of branches) {
    const card = el("section", "dg-branch");
    card.append(el("h3", "dg-bname", `<a href="${b.step}">${b.name}</a>`), el("p", "dg-alike", b.alike));
    b.rows.forEach(([drawIt, text], r) => {
      const row = el("div", `dg-brow dg-brow-${r}`); row.append(el("p", "dg-kick", kick[r]));
      drawIt(mini(row, 112)); row.append(el("p", "dg-btext", rich(text))); card.append(row);
    });
    card.append(el("p", "dg-blinks", `<a href="${b.step}" aria-label="How it is made: ${b.stepName} of this page">How it is made <span aria-hidden="true">↓</span></a><a href="${b.tab}" aria-label="Open the ${b.tabName} tab">Open the tab <span aria-hidden="true">→</span></a>`));
    grid.append(card);
  }
  root.append(el("p", "dg-sketchnote", "The small pictures are sketches of each step and of what each tab shows; they are not data. The three studies use overlapping but different models."));
  return { draw() { root.classList.toggle("dg-narrow", body.clientWidth < 860); } };
}

// ================================================================== 3 · a toy: neighbour graph -> smoothest functions -> map
async function toyGraph(figure, body) {
  await ready();
  const T = (await loadAsset("toys.json")).strip, n = T.n, knnStudy = await fact(figure, "knn", "depth", "knn");
  const nb = Array.from({ length: n }, () => []); for (const [i, j] of T.edges) { nb[i].push(j); nb[j].push(i); }
  const amp = [0, 1].map(k => Math.max(...T.phi[k].map(Math.abs))), ampMap = Math.max(...amp);      // one scale for both axes of the map
  let sel = T.u.findIndex(u => u > 0.045);
  body.replaceChildren(); body.classList.add("dg-plain");
  const root = el("div", "dg dg-toy"); body.append(root);
  root.append(el("p", "dg-title", rich(`<span class="dg-tag">A toy, not model data</span> ${n} points on a strip bent into a horseshoe. Its two ends are close together on the page, but no link joins them.`)));
  const grid = el("div", "dg-toygrid"); root.append(grid);
  const VB = 240, flat = p => [VB / 2 + p[0] * VB * .47, VB / 2 - p[1] * VB * .47];
  const mapXY = i => [VB / 2 + T.phi[0][i] / ampMap * VB * .4, VB / 2 - T.phi[1][i] / ampMap * VB * .4 + 4];
  const P = { flat: T.xy.map(flat), map: Array.from({ length: n }, (_, i) => mapXY(i)) };
  const panels = [
    { id: "a", title: `<b>1 · Link each point to its nearest neighbours</b> (either one among the other’s ${T.k} nearest)`, pos: P.flat, links: true, colour: null },
    { id: "b1", title: "<b>2 · The smoothest non-constant function on the graph,</b> $\\phi_1$", pos: P.flat, links: false, colour: 0 },
    { id: "b2", title: "<b>and the second smoothest,</b> $\\phi_2$", pos: P.flat, links: false, colour: 1 },
    { id: "c", title: "<b>3 · Use them as coordinates:</b> point $i$ goes to $(\\phi_1(i),\\ \\phi_2(i))$", pos: P.map, links: true, colour: 0 },
  ].map(p => {
    const box = el("div", `dg-tpanel dg-tp-${p.id}`); box.append(el("p", "dg-ptitle", rich(p.title)));
    const st = stage(box, "dg-plot"); st.reset(VB, VB, true); grid.append(box);
    if (p.id === "c") { st.add("path", { class: "dg-axisline", d: `M${VB / 2} 8V${VB - 8}M8 ${VB / 2 + 4}H${VB - 8}` }); st.label(VB - 8, VB / 2 + 4 - 9, "$\\phi_1$ →", "dg-mute dg-small", "r"); st.label(VB / 2 + 6, 13, "$\\phi_2$ ↑", "dg-mute dg-small", "l"); }
    const gL = st.add("g"), gH = st.add("g"), gP = st.add("g"), gS = st.add("g");
    if (p.links) for (const [i, j] of T.edges) st.add("path", { class: "dg-edge", d: `M${p.pos[i][0]} ${p.pos[i][1]}L${p.pos[j][0]} ${p.pos[j][1]}` }, gL);
    const dots = p.pos.map((q, i) => st.add("circle", { class: p.colour == null ? "dg-pt" : "dg-pt dg-pt-val", cx: q[0], cy: q[1], r: p.id.startsWith("b") ? 4.6 : 3.6, style: p.colour == null ? "" : `fill: ${diverge(T.phi[p.colour][i] / amp[p.colour])}` }, gP));
    choose(st, () => p.pos, n, () => sel, i => { sel = i; update(); }, "Points of the toy: use the arrow keys to move along the strip");
    return { ...p, st, gH, gS, dots };
  });
  { const a = panels[0].st, gapY = Math.min(...P.flat.filter((_, i) => T.u[i] < .04 || T.u[i] > .96).map(p => p[1]));
    a.label(VB / 2, gapY - 6, "ends not linked", "dg-mute dg-tiny dg-halo", "b"); }
  const ramp = el("p", "dg-key"); ramp.innerHTML = rich(`<span><i class="dg-sw dg-sw-ramp"></i>colour: the function’s value at each point, negative to positive (smooth: linked points get nearly equal values)</span><span><i class="dg-sw dg-sw-sel"></i>the chosen point</span><span><i class="dg-sw dg-sw-nb"></i>the points it is linked to</span>`); root.append(ramp);
  const out = el("p", "dg-readout"); out.setAttribute("aria-live", "polite"); root.append(out);
  root.append(el("p", "dg-fine", rich(`How the toy differs from the Depth study: each point is a 3-D unit vector (the drawing lifted onto a patch of a sphere, so that cosine distance ranks pairs almost as distance on the page does), and a point’s ${T.k} nearest are used${knnStudy ? `, where the study uses ${knnStudy}` : ""}. Only the links are drawn; as in the study, unlinked pairs also carry a very small weight.`)));
  const fmt = v => v.toFixed(2).replace("-", "−");
  function update() {
    for (const p of panels) {
      p.gH.replaceChildren(); p.gS.replaceChildren();
      const q = p.pos[sel];
      if (p.links) for (const j of nb[sel]) p.st.add("path", { class: "dg-edge dg-on", d: `M${q[0]} ${q[1]}L${p.pos[j][0]} ${p.pos[j][1]}` }, p.gH);
      for (const j of nb[sel]) p.st.add("circle", { class: "dg-ring-nb", cx: p.pos[j][0], cy: p.pos[j][1], r: p.id.startsWith("b") ? 6.6 : 5.6 }, p.gS);
      p.st.add("circle", { class: "dg-ring-sel", cx: q[0], cy: q[1], r: p.id.startsWith("b") ? 8 : 7 }, p.gS);
    }
    out.innerHTML = rich(`The chosen point (number ${sel + 1} of ${n} along the strip) is linked to ${nb[sel].length} others; they stay beside it in every panel. Its values: $\\phi_1 = ${fmt(T.phi[0][sel])}$, $\\phi_2 = ${fmt(T.phi[1][sel])}$. Point at any dot to choose another.`);
  }
  return { draw() { root.classList.toggle("dg-narrow", body.clientWidth < 760); update(); } };
}

// ================================================================== 4 · the layer graphs, stacked and threaded
async function stack(figure, body) {
  await ready();
  const T = (await loadAsset("toys.json")).stack, n = T.n, K = T.xy.length;
  const layers = await fact(figure, "layers", "depth", "layers");
  let sel = Math.min(5, n - 1), parts = null;
  body.replaceChildren(); body.classList.add("dg-plain");
  const root = el("div", "dg dg-stack"); body.append(root);
  root.append(el("p", "dg-title", rich(`<span class="dg-tag">A sketch, not model data</span> ${n} toy tokens at ${K} neighbouring layers${layers ? ` (the Depth study has ${layers})` : ""}. The joint operator $L_\\tau$ adds up two kinds of link.`)));
  const st = stage(root);
  const key = el("div", "dg-terms"); root.append(key);
  const t1 = `<b>First term</b> $\\operatorname{blockdiag}_\\ell\\big[(I - M_\\ell)/c_\\ell\\big]$<br>Links inside a layer, between a token and its nearest neighbours there. $M_\\ell$ is a random walk along layer $\\ell$’s links, $c_\\ell$ a scale for that layer.`;
  const t2 = `<b>Second term</b> $\\tau\\,(D_{\\text{path}}\\otimes I_N)$<br>A thread from every token to itself at the next layer. $D_{\\text{path}}$ is the chain of layers, $N$ the number of tokens, $\\tau$ the strength of the threads.`;
  const out = el("p", "dg-readout"); out.setAttribute("aria-live", "polite"); root.append(out);
  choose(st, () => parts ? parts.pos.flat() : [], n, () => sel, i => { sel = i; update(); }, "Tokens in three layers: use the arrow keys to choose one", i => i % n);

  function layout(W) {
    const side = W >= 700, dw = side ? W - 244 : W, H = Math.round(clamp(dw * 0.86, 330, 470));
    st.reset(W, H);
    const pw = Math.min((dw - 84) / 2.72, 190), sh = pw * 0.36, ph = pw * 0.25, gapY = (H - 2 * ph - 34) / (K - 1), cx = 78 + pw + sh;
    const proj = (k, p) => [cx + pw * p[0] + sh * p[1], H - 22 - ph - k * gapY - ph * p[1]];
    const pos = T.xy.map((L, k) => L.map(p => proj(k, [p[0] * .86, p[1] * .86])));
    const threads = [], rings = [], nodes = [];
    for (let k = 0; k < K; k++) {
      const c = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(p => proj(k, p));
      if (k > 0) threads.push(Array.from({ length: n }, (_, i) => st.add("path", { class: "dg-thread", d: `M${pos[k - 1][i][0]} ${pos[k - 1][i][1]}L${pos[k][i][0]} ${pos[k][i][1]}` })));
      st.add("path", { class: "dg-plane", d: "M" + c.map(p => `${p[0]} ${p[1]}`).join("L") + "Z" });
      for (const [i, j] of T.edges[k]) st.add("path", { class: "dg-within", "data-a": i, "data-b": j, d: `M${pos[k][i][0]} ${pos[k][i][1]}L${pos[k][j][0]} ${pos[k][j][1]}` });
      nodes.push(pos[k].map(p => st.add("circle", { class: "dg-node", cx: p[0], cy: p[1], r: 4.6 })));
      rings.push(st.add("circle", { class: "dg-ring-sel", r: 9 }));
      st.label(c[0][0] - 10, c[0][1] - 2, ["layer $\\ell - 1$", "layer $\\ell$", "layer $\\ell + 1$"][k], "dg-strong dg-small", "r");
    }
    // the highlighted thread is drawn again on top of the planes it passes behind
    const top = st.add("path", { class: "dg-thread dg-on dg-over" });
    for (const r of rings) st.svg.append(r);
    key.replaceChildren(); key.className = `dg-terms${side ? " dg-side" : ""}`;
    const a = el("p", "dg-term dg-term-1", rich(t1)), b = el("p", "dg-term dg-term-2", rich(t2));
    if (side) {
      // direct labels beside the drawing, each with a leader to one of its links
      // the first term's leader ends on the rightmost link of the top layer, the second's on the rightmost thread below it
      const mid = (k, e) => [(pos[k][e[0]][0] + pos[k][e[1]][0]) / 2, (pos[k][e[0]][1] + pos[k][e[1]][1]) / 2];
      const m2 = T.edges[2].map(e => mid(2, e)).sort((p, q) => q[0] - p[0])[0];
      let far = 0; for (let i = 1; i < n; i++) if (pos[0][i][0] + pos[1][i][0] > pos[0][far][0] + pos[1][far][0]) far = i;
      const m1 = [(pos[0][far][0] + pos[1][far][0]) / 2, (pos[0][far][1] + pos[1][far][1]) / 2];
      const x = dw + 6, y1 = H * 0.5, y2 = H * 0.08;
      st.add("path", { class: "dg-leader dg-l1", d: `M${m2[0]} ${m2[1]}L${x - 4} ${y2 + 10}` }); st.add("path", { class: "dg-leader dg-l2", d: `M${m1[0]} ${m1[1]}L${x - 4} ${y1 + 10}` });
      a.style.cssText = `position:absolute;left:${x}px;top:${y2}px;width:${W - x}px`; b.style.cssText = `position:absolute;left:${x}px;top:${y1}px;width:${W - x}px`;
      st.labs.append(a, b);
    } else key.append(a, b);
    parts = { pos, threads, rings, nodes, top };
  }
  function update() {
    if (!parts) return;
    const { pos, threads, rings, nodes, top } = parts;
    threads.forEach(row => row.forEach((t, i) => t.classList.toggle("dg-dim", i === sel)));
    top.setAttribute("d", "M" + pos.map(L => `${L[sel][0]} ${L[sel][1]}`).join("L"));
    rings.forEach((r, k) => { r.setAttribute("cx", pos[k][sel][0]); r.setAttribute("cy", pos[k][sel][1]); });
    nodes.forEach(row => row.forEach((d, i) => d.classList.toggle("dg-on", i === sel)));
    for (const w of st.svg.querySelectorAll(".dg-within")) w.classList.toggle("dg-on", +w.dataset.a === sel || +w.dataset.b === sel);
    const sets = T.edges.map(E => E.filter(e => e[0] === sel || e[1] === sel).map(e => e[0] === sel ? e[1] : e[0]).sort((p, q) => p - q).join(","));
    const same = sets.every(x => x === sets[0]);
    out.innerHTML = rich(`Token ${sel + 1} of ${n}, ringed in each layer and joined by its thread. ${same ? "Here it happens to have the same neighbours in all three layers" : "Its neighbours inside a layer change from layer to layer"}; the thread is what makes it one path. Point at another node to choose it.`);
  }
  return widthDriven(body, layout, update);
}

// ================================================================== 5 · comparing two pasts lag by lag
async function lags(figure, body) {
  await ready();
  // the Viewer's memory settings, read from the census facts' own keys (…mem_none, mem_2, …) unless the page lists them
  let mems = (figure.dataset.memories || "").split(",").map(s => s.trim()).filter(Boolean);
  if (!mems.length) { const f = await loadAsset("../x/e1-neighbours.facts.json"); mems = [...new Set(Object.keys(f).map(k => (/^m1\.layermean\.mem_(\w+)\.near$/.exec(k) || [])[1]).filter(Boolean))]; }
  if (!mems.length) throw new Error("lags: the memory settings are not available");
  const decay = m => m === "none" ? 0 : m === "whole" ? 1 : 1 - 1 / Number(m);
  const A = ["…", "said", "that", "the", "old", "cat", "sat", "on", "the", "mat"], B = ["…", "saw", "how", "a", "big", "dog", "lay", "on", "the", "rug"];
  let pick = Math.max(0, mems.indexOf(sharedMemory.value)), parts = null;      // linked to the passage figure below
  body.replaceChildren(); body.classList.add("dg-plain");
  const root = el("div", "dg dg-lags"); body.append(root);
  root.append(el("p", "dg-title", rich(`Two passages, lined up at their last tokens. Tokens the same number of steps back (lag $s$) are compared by a dot product, with a weight that fades with the lag.`)));
  const bar = el("div", "dg-ctl"); bar.append(el("span", "dg-ctlname", "Memory $m$".replace("$m$", tex("m")))); root.append(bar);
  const seg = segmented(bar, mems.map(m => m === "none" ? "none" : m === "whole" ? "whole past" : `about ${m}`), i => setPick(i, true), pick, "Memory");
  // one memory setting for this sketch and the passage figure below (census.js): each announces a change, the other follows
  function setPick(i, announce) {
    pick = i; seg.querySelectorAll("button").forEach((b, j) => b.setAttribute("aria-pressed", String(j === i))); update();
    if (announce) sharedMemory.set(mems[i], root);
  }
  sharedMemory.follow(root, m => { const i = mems.indexOf(m); if (i >= 0 && i !== pick) setPick(i, false); });
  const st = stage(root);
  const sum = el("p", "dg-sum"); root.append(sum);
  const out = el("p", "dg-readout"); out.setAttribute("aria-live", "polite"); root.append(out);
  root.append(el("p", "dg-fine", rich(`The passages are made up; the weights are those of each setting, rounded to two decimals. This switch also sets the passage below. Neighbours are ranked by $K_a(t,t')\\big/\\sqrt{K_a(t,t)\\,K_a(t',t')}$.`)));

  function layout(W) {
    const wide = W >= 600, mL = wide ? 178 : 8, nL = clamp(Math.floor((W - mL - 10) / (wide ? 66 : 56)), 4, 8), cw = (W - mL - 10) / (nL + .6);
    const yTop = wide ? 62 : 84, yBot = yTop + 128, H = yBot + (wide ? 50 : 72);
    st.reset(W, H);
    const xs = s => W - 10 - cw * (s + .5), links = [];
    for (let s = nL - 1; s >= 0; s--) {
      const x = xs(s);
      st.label(x, yTop - 38, s === 0 ? "$s = 0$" : `$${s}$`, "dg-mute dg-small");
      st.label(x, yTop - 21, `$y_{${s ? `t-${s}` : "t"}}$`, "dg-math dg-small");
      st.label(x, yTop, A[A.length - 1 - s], "dg-chip dg-chip-mono");
      st.label(x, yBot, B[B.length - 1 - s], "dg-chip dg-chip-mono");
      st.label(x, yBot + 21, `$y_{${s ? `t'-${s}` : "t'"}}$`, "dg-math dg-small");
      const line = st.add("path", { class: "dg-lag", d: `M${x} ${yTop + 14}V${yBot - 14}` });
      const w = st.label(x, (yTop + yBot) / 2, "", "dg-weight");
      links.push({ s, line, w });
    }
    st.label(xs(nL - 1) - cw * .62, yTop, "…", "dg-mute", "r"); st.label(xs(nL - 1) - cw * .62, yBot, "…", "dg-mute", "r");
    st.label(xs(nL - 1) - cw * .5, yTop - 38, "lag", "dg-mute dg-small", "r");
    if (wide) { st.label(mL - 34, yTop, "one passage,<br>ending at position $t$", "dg-small dg-ral", "r"); st.label(mL - 34, yBot, "another passage,<br>ending at position $t'$", "dg-small dg-ral", "r"); st.label(mL - 34, (yTop + yBot) / 2, "weight $a^s$", "dg-acc dg-small dg-ral", "r"); }
    else { st.label(W - 10, yTop - 62, "one passage, ending at position $t$", "dg-small", "r"); st.label(W - 10, yBot + 46, "another passage, ending at position $t'$", "dg-small", "r"); st.label(xs(nL - 1) - cw * .5, (yTop + yBot) / 2, "$a^s$", "dg-acc dg-small", "r"); }
    parts = { links, nL, wide };
  }
  const f2 = v => v === 1 ? "1" : v === 0 ? "0" : v.toFixed(2), exact = v => Math.abs(v * 100 - Math.round(v * 100)) < 1e-9;
  function update() {
    if (!parts) return;
    const m = mems[pick], a = decay(m);
    for (const { s, line, w } of parts.links) {
      const wt = s === 0 ? 1 : Math.pow(a, s);
      line.style.strokeWidth = `${wt === 0 ? 1 : 1.2 + 6.8 * wt}`; line.style.opacity = `${wt === 0 ? .35 : .18 + .82 * wt}`; line.classList.toggle("dg-off", wt === 0);
      w.textContent = f2(wt); w.classList.toggle("dg-off", wt === 0);
    }
    const terms = Array.from({ length: parts.wide ? 3 : 2 }, (_, s) => `${s ? `\\htmlClass{dg-pickc}{${f2(Math.pow(a, s))}}` : "\\htmlClass{dg-pickc}{1}"}\\,(y_{${s ? `t-${s}` : "t"}}\\!\\cdot y_{${s ? `t'-${s}` : "t'"}})`);
    const lhs = `\\sum_{s\\ge 0} \\htmlClass{dg-pickc}{a^{s}}\\; y_{t-s}\\!\\cdot y_{t'-s}`, rhs = `${terms.join(" + ")} + \\dots`;
    const eq = Array.from({ length: parts.wide ? 3 : 2 }, (_, s) => Math.pow(a, s)).every(exact) ? "=" : "\\approx";
    sum.innerHTML = tex(parts.wide ? `K_a(t,t') \\;=\\; ${lhs} \\;${eq}\\; ${rhs}` : `\\begin{aligned} K_a(t,t') &= ${lhs} \\\\ &${eq} ${rhs} \\end{aligned}`, true);
    const half = a > 0 && a < 1 ? Math.log(.5) / Math.log(a) : null;
    out.innerHTML = rich(m === "none" ? `No memory: $a = 0$. Only the two current tokens are compared, $K_0(t,t') = y_t\\cdot y_{t'}$.`
      : m === "whole" ? `Whole past: $a = 1$. Every lag counts the same, back to the start of the shorter prefix ($y = 0$ before a text starts). With vectors of length 1, tokens at positions $t < t'$ are then at most $\\sqrt{t/t'}$ alike: this setting favours similar positions in any text.`
      : `Memory $m = ${m}$: $a = 1 - 1/m ${Math.abs(a * 1000 - Math.round(a * 1000)) < 1e-9 ? "=" : "\\approx"} ${(+a.toFixed(3))}$. The weight halves ${Number.isInteger(half) ? "" : "about "}every ${half < 10 ? +half.toFixed(1) : Math.round(half)} token${half === 1 ? "" : "s"} back.`);
  }
  return widthDriven(body, layout, update);
}

// ================================================================== 6 · Layer states: ask one block, tabulate, compare
async function probe(figure, body) {
  await ready();
  const T = (await loadAsset("toys.json")).probe, nP = T.doc.length, nA = T.probes, d = T.d;
  const [probes, rows] = await Promise.all([fact(figure, "probes", "hk", "probes"), fact(figure, "prefixes", "hk", "rows")]);
  let sel = 2;
  body.replaceChildren(); body.classList.add("dg-plain");
  const root = el("div", "dg dg-hk"); body.append(root);
  const study = probes && rows ? ` The study itself has ${rows} prefixes and ${probes} probes, and $d$ is the model’s width.` : "";
  root.append(el("p", "dg-title", rich(`<span class="dg-tag">Shading and dot positions: a made-up example</span> ${nP} prefixes (${T.docs} documents at ${T.lengths} lengths), ${nA} probes and $d = ${d}$. The answers $R$ are invented numbers (no block was run); the table, $K$ and the map are computed from them by the formulas below.${study}`)));
  const flow = el("div", "dg-flow3"); root.append(flow);
  const card = (step, eq, note) => { const c = el("section", "dg-stagecard"); c.append(el("p", "dg-kick", step)); const st = stage(c, "dg-draw"); c.append(el("p", "dg-eq", tex(eq, true)), el("p", "dg-note", rich(note))); flow.append(c); return st; };
  const VW = 320, VH = 200;
  const dmax = Math.max(...T.delta.flat(2).map(Math.abs)), kmax = Math.max(...T.K.flat().map(Math.abs));

  // (a) one block, a prefix and a probe
  const a = card("1 · Ask one block", "R_{p,a} = F(x_0,\\dots,x_t,\\;a)",
    `A prefix $p$ is the opening of a document: a separator $x_0$ and the first $t$ tokens, as the inputs one block $F$ received. A probe $a$ is one more input, recorded at the same block in another document. $R_{p,a}$ is the block’s output at the probe’s position.`);
  // (b) the table of answers
  const b = card("2 · Tabulate the answers", "\\delta_{p,a} = R_{p,a} - \\operatorname*{mean}_{q}\\, R_{q,a}",
    `One row per prefix, one column per probe; every entry is a vector in $\\mathbb{R}^d$. Row $\\delta_p$: how the block’s answers after $p$ differ from its mean answer to the same probe over all prefixes. The study’s primary origin is the answer after the separator alone; changing the origin keeps every distance between whole rows but can change the leading axes.`);
  // (c) the comparison table and its eigenvectors
  const c = card("3 · Compare the rows", "K_{pq} = \\operatorname*{mean}_{a}\\; \\delta_{p,a}\\cdot\\delta_{q,a}, \\qquad K = U\\Lambda U^{\\top}",
    `A dot product, averaged over the probes; nothing is trained. The leading eigenvectors give each prefix its coordinates, $U\\sqrt{\\Lambda}$: one dot per prefix.`);

  // ---- (b)
  b.reset(VW, VH, true);
  const tx = 92, ty = 28, cwid = 32, rh = 17.5, vw = 6, rowY = r => ty + r * rh + (T.doc[r] ? 6 : 0);
  b.label(tx + nA * cwid / 2, 7, `${nA} probes $a$ →`, "dg-small dg-mute");
  b.label(10, ty - 14, `${nP} prefixes $p$ ↓`, "dg-small dg-mute", "l");
  const bRows = [], bHit = [];
  for (let r = 0; r < nP; r++) {
    const y = rowY(r), g = b.add("g", { class: "dg-trow" });
    // the prefix, as a bar of inputs: one more box per length step
    for (let i = 0; i <= T.length[r] + 1; i++) b.add("rect", { class: `dg-in${i === 0 ? " dg-sep" : ""}`, x: tx - 12 - (T.lengths + 1 - i) * 9, y: y + 3.5, width: 7, height: 8, rx: 1.5 }, g);
    for (let k = 0; k < nA; k++) {
      b.add("rect", { class: "dg-tcell", x: tx + k * cwid, y, width: cwid - 2, height: rh - 2.5 }, g);
      for (let j = 0; j < d; j++) b.add("rect", { class: "dg-comp", x: tx + k * cwid + 3 + j * vw, y: y + 3, width: vw, height: rh - 8.5, style: `fill: ${diverge(T.delta[r][k][j] / dmax)}` }, g);
    }
    bRows.push(g); for (let k = -1; k <= nA; k++) bHit.push([tx + (k + .5) * cwid, y + rh / 2]);
  }
  for (let q = 0; q < T.docs; q++) b.label(8, (rowY(q * T.lengths) + rowY(q * T.lengths + T.lengths - 1) + rh) / 2, `document ${q + 1}`, "dg-tiny dg-mute dg-vert");
  b.label(tx + nA * cwid / 2, rowY(nP - 1) + rh + 3, "each cell: the $d$ numbers of $\\delta_{p,a}$<br>blue negative, red positive", "dg-tiny dg-mute dg-cal", "t");
  const bOutline = b.add("rect", { class: "dg-rowsel", x: tx - 2, width: nA * cwid + 2, height: rh + 1.5, rx: 2 });
  const bLab = b.label(tx + nA * cwid + 8, 0, "$\\delta_p$", "dg-acc dg-math", "l");
  // ---- (c)
  c.reset(VW, VH, true);
  const kx = 14, ky = 36, kc = 13.5, mx0 = 178, my0 = 22, mw = 128, mh = 128;
  c.label(kx + nP * kc / 2, ky - 12, "$K$: prefixes × prefixes", "dg-small dg-mute"); c.label(kx + nP * kc / 2, ky + nP * kc + 6, "blue negative, red positive", "dg-tiny dg-mute", "t");
  for (let r = 0; r < nP; r++) for (let q = 0; q < nP; q++) c.add("rect", { class: "dg-kcell", x: kx + q * kc, y: ky + r * kc, width: kc, height: kc, style: `fill: ${diverge(T.K[r][q] / kmax)}` });
  const kRow = c.add("rect", { class: "dg-rowsel", x: kx - 1, width: nP * kc + 2, height: kc, rx: 1.5 }), kCol = c.add("rect", { class: "dg-rowsel", y: ky - 1, width: kc, height: nP * kc + 2, rx: 1.5 });
  c.add("path", { class: "dg-flow", d: `M${kx + nP * kc + 8} ${ky + nP * kc / 2}H${mx0 - 16}` }); arrowHead(c, mx0 - 13, ky + nP * kc / 2, "right", "dg-flowhead", 3.5);
  c.label((kx + nP * kc + mx0) / 2 - 2, ky + nP * kc / 2 - 14, "$U\\sqrt{\\Lambda}$", "dg-small dg-math"); c.label((kx + nP * kc + mx0) / 2 - 2, ky + nP * kc / 2 + 12, "first two<br>columns", "dg-tiny dg-mute dg-cal", "t");
  c.add("rect", { class: "dg-panel", x: mx0, y: my0, width: mw, height: mh, rx: 6 });
  c.add("path", { class: "dg-axisline", d: `M${mx0 + mw / 2} ${my0 + 5}V${my0 + mh - 5}M${mx0 + 5} ${my0 + mh / 2}H${mx0 + mw - 5}` });
  c.label(mx0 + mw - 4, my0 + mh + 8, "mode 1 →", "dg-tiny dg-mute", "r"); c.label(mx0 + 2, my0 - 8, "mode 2 ↑", "dg-tiny dg-mute", "l");
  const cmax = Math.max(...T.coords.flat().map(Math.abs)) * 1.18, M = p => [mx0 + mw / 2 + p[0] / cmax * mw / 2, my0 + mh / 2 - p[1] / cmax * mh / 2], pts = T.coords.map(M);
  for (let q = 0; q < T.docs; q++) c.add("path", { class: "dg-trail", d: "M" + pts.filter((_, r) => T.doc[r] === q).map(p => p.join(" ")).join("L") });
  const cDots = pts.map(p => c.add("circle", { class: "dg-node", cx: p[0], cy: p[1], r: 3.6 }));
  const cRing = c.add("circle", { class: "dg-ring-sel", r: 7.5 }), cLab = c.label(0, 0, "prefix $p$", "dg-acc dg-tiny dg-halo", "l");
  c.label(mx0 + mw / 2, my0 + mh + 18, "a line joins one document’s<br>prefixes, shortest to longest", "dg-tiny dg-mute dg-cal", "t");
  const kHit = Array.from({ length: nP * nP }, (_, k) => [kx + (k % nP + .5) * kc, ky + (Math.floor(k / nP) + .5) * kc]);
  const set = i => { sel = i; update(); };
  choose(b, () => bHit, nP, () => sel, set, "Rows of the answer table: use the arrow keys to choose a prefix", i => Math.floor(i / (nA + 2)));
  choose(c, () => [...pts, ...kHit], nP, () => sel, set, "Prefixes in the comparison table and the map: use the arrow keys to choose one", i => i < nP ? i : Math.floor((i - nP) / nP));
  const out = el("p", "dg-readout"); out.setAttribute("aria-live", "polite"); root.append(out);

  function drawAsk() {
    a.reset(VW, VH, true);
    const t = T.length[sel] + 1, x0 = 30, step = 30, px = x0 + (t + 1) * step + 12, top = 84;
    a.add("rect", { class: "dg-slab dg-slab-f", x: 14, y: top, width: Math.max(px + 28 - 14, 230), height: 30, rx: 6 });
    a.label(14 + 16, top + 15, "one block $F$", "dg-small dg-onslab", "l");
    for (let i = 0; i <= t; i++) { const x = x0 + i * step; a.add("rect", { class: `dg-in${i === 0 ? " dg-sep" : ""}`, x, y: 146, width: 20, height: 20, rx: 3 }); a.add("path", { class: "dg-flow", d: `M${x + 10} 144V${top + 34}` }); arrowHead(a, x + 10, top + 32, "up", "dg-flowhead", 3); a.label(x + 10, 156, i === 0 ? "$x_0$" : i === t ? "$x_t$" : i === 1 && t > 2 ? "$x_1$" : "", `dg-tiny dg-math${i === 0 ? " dg-onsep" : ""}`); }
    a.add("rect", { class: "dg-probe", x: px, y: 146, width: 20, height: 20, rx: 3 }); a.add("path", { class: "dg-flow", d: `M${px + 10} 144V${top + 34}` }); arrowHead(a, px + 10, top + 32, "up", "dg-flowhead", 3);
    a.label(px + 10, 156, "$a$", "dg-tiny dg-math dg-onprobe");
    a.add("path", { class: "dg-flow", d: `M${px + 10} ${top - 2}V58` }); arrowHead(a, px + 10, 56, "up", "dg-flowhead", 3.5);
    for (let j = 0; j < d; j++) a.add("rect", { class: "dg-cell dg-on", x: px + 1, y: 6 + j * 11.5, width: 18, height: 11.5 });
    a.label(px - 6, 28, "$R_{p,a}\\in\\mathbb{R}^d$", "dg-math dg-small", "r");
    a.add("path", { class: "dg-brace", d: `M${x0} 172v5H${x0 + t * step + 20}v-5` });
    a.label(x0 + (t * step + 20) / 2, 180, "prefix $p = (x_0,\\dots,x_t)$", "dg-small dg-acc", "t");
    a.label(px + 26, 156, "probe $a$", "dg-small", "l");
  }
  function update() {
    drawAsk();
    bRows.forEach((g, r) => g.classList.toggle("dg-on", r === sel));
    bOutline.setAttribute("y", rowY(sel) - 1.5); b.place(bLab, tx + nA * cwid + 8, rowY(sel) + rh / 2 - 1.5);
    kRow.setAttribute("y", ky + sel * kc); kCol.setAttribute("x", kx + sel * kc);
    cDots.forEach((dot, r) => dot.classList.toggle("dg-on", r === sel));
    cRing.setAttribute("cx", pts[sel][0]); cRing.setAttribute("cy", pts[sel][1]);
    const right = pts[sel][0] < mx0 + mw * .55; cLab.className = `dg-lab dg-acc dg-tiny dg-halo ${right ? "dg-l" : "dg-r"}`; c.place(cLab, pts[sel][0] + (right ? 10 : -10), pts[sel][1] - 1);
    out.innerHTML = rich(`The chosen prefix $p$: document ${T.doc[sel] + 1}, length step ${T.length[sel] + 1} of ${T.lengths}. It is one row of the answer table, one row and column of $K$, and one dot. Point at a row or a dot to choose another.`);
  }
  return { draw() { root.classList.toggle("dg-narrow", body.clientWidth < 900); update(); } };
}

export const figures = { network, fork, "toy-graph": toyGraph, stack, lags, probe };
