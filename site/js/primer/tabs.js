// Primer figures: annotated screenshots of the three interactive tabs (tabs, slide p-tabs).
// The screenshots, the boxes of the controls the callouts point at, and the text those controls show come from
// assets/primer/tabs/ (made by site/primer/export_tabs.py from a served build, run by hand). Numbered pins and
// outlines are drawn over the image here, so they stay sharp and follow the theme; a numbered list beside (or, on a
// narrow screen, under) each image carries the same content in words. Pointing at a pin or a list item outlines its
// control on the image and dims the rest.
import { loadAsset, svgElement } from "./util.js";

const asset = name => new URL(`../../assets/primer/tabs/${name}`, import.meta.url).href;
const el = (tag, cls, html) => { const e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; };
const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const dark = () => {
  const t = document.documentElement.dataset.theme;
  return t ? t === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
};
const on = (list, v) => list.find(o => o.v === v)?.label ?? v;

// One entry per tab, in the order of the nav. `boxes` names the recorded boxes a callout outlines; `at` places its
// pin relative to the first of them ([0, 0] its top-left corner, [1, 1] its bottom-right), moved by `off` pixels.
// When the outlined controls are small, an inset shows them at the screenshot's own pixel size, so their labels can
// be read although the thumbnail is shrunk.
const TABS = [
  {
    key: "depth", name: "Depth embedding",
    mark: "<b>A dot is one token</b> (a word or piece of a word) of one text, at one layer of the model. The same token is the same dot at every layer.",
    alt: L => `Screenshot of the Depth embedding tab at ${L.layer.toLowerCase()}: a Play button and layer slider across the top, two scatter plots of coloured dots (Pythia-1b on the left; OLMo-1B on the right, marked FIT), and on the right the controls for Model (${L.model}), Construction set and Match axes.`,
    state: L => `Shown: ${L.layer} (${L.layer_sub}), both models, construction set ${L.set.split(" ·")[0]}, axes modes ${L.x} and ${L.y}, OLMo-1B turned ${L.fit}.`,
    callouts: L => [
      { boxes: ["plot"], at: [0.06, 0.06], title: "A dot is a token.",
        text: `Its place is two of its coordinates in the map (here modes ${L.x} and ${L.y}). Point at a dot to read the token in its sentence; the same token is ringed in the other model's plot.` },
      { boxes: ["track", "play"], at: [1, 0.7], off: [14, 0], title: "Play and the layer slider.",
        text: "Layer 0 is the token's input; each later layer is the output of one more block. <i>Play</i> moves every dot through the layers; ← and → step one layer." },
      { boxes: ["fit", "model"], at: [0, 0.5], off: [-16, 0], title: "Model, and Match axes.",
        text: `<i>${esc(L.model)}</i> puts the two models side by side. <i>Match axes</i> turns OLMo-1B's map onto Pythia-1b's by one rotation fitted on the same tokens (that plot is marked <i>FIT</i>), so the two can be read together; <i>off</i> shows each on its own axes.` },
      { boxes: ["set"], at: [0, 0.5], off: [-16, 0], title: "Construction set: the tokens the map is built from.",
        text: `Here <i>${esc(L.set.split(" ·")[0])}</i>: ${esc(L.set_hint.replace(/\.$/, ""))}. Each set is a separate map.` },
    ],
    gloss: "<b>t*</b> in a plot's title: the default strength of the tie between neighbouring layers. <b>≈</b> beside a mode: modes with nearly equal eigenvalues, of which only the group as a whole means something.",
  },
  {
    key: "viewer", name: "Viewer",
    mark: L => `<b>A coloured span is one token</b>; its colour says where its ${L.k} most similar tokens sit.`,
    alt: L => `Screenshot of the Viewer tab: a bar of controls (Text, Model, Layer, Memory, Settings) above a text whose every token is shaded blue, orange or grey; the token “${L.token}” is selected, a triangular colour key is on the right, and below it a card lists that token's nearest neighbours.`,
    state: L => `Shown: text ${L.text.split(" · ").slice(0, 2).join(", ")}, ${L.model}, layer ${L.layer}, memory ${L.memory}, ${L.settings.toLowerCase()}; the token “${L.token}” (position ${L.position.toLocaleString("en")}) selected.`,
    callouts: L => [
      { boxes: ["token"], at: [0.5, 0], off: [0, -16], title: "A span is a token.",
        text: `Its colour mixes three places its ${L.k} most similar tokens (by the model's state at this layer) can be: in other texts, in the same text far away, or in the same text nearby.` },
      { boxes: ["key"], at: [0, 0.12], off: [-14, 0], title: "The colour key.",
        text: `Its corners: <i>${esc(L.corners[0])}</i> (plain), <i>${esc(L.corners[1])}</i> (blue), <i>${esc(L.corners[2])}</i>, meaning within ${L.k} positions (orange). A token whose neighbours are split between places gets a mixed colour.` },
      { boxes: ["memory"], at: [1, 0.5], off: [16, 0], title: "Memory.",
        text: `How far back each comparison looks: <i>${esc(L.memories[0])}</i> compares only the two tokens' own states; ${L.memories.slice(1, -1).map(m => `<i>${esc(m)}</i>`).join(", ")} also compare roughly that many tokens before each, older ones counting less; <i>${esc(L.memories.at(-1))}</i> uses the whole past.` },
      { boxes: ["card"], at: [0, 0.06], off: [-14, 0], title: "Click a token to see its neighbours.",
        text: `The card lists its nearest neighbours as text, with their similarity and where each sits. For “${esc(L.token)}”: ${esc(L.counts)}` },
    ],
    gloss: L => `<b>≈</b> in a neighbour list: a tie at the last place. <b>Settings</b>: what is subtracted from every state before comparing, and whether tokens within ${L.k} positions in the same text may count as neighbours at all (here: <i>${esc(L.settings.toLowerCase())}</i>${/barred/.test(L.settings) ? "" : ", nothing barred"}).`,
  },
  {
    key: "layers", name: "Layer states",
    mark: "<b>A dot is a prefix</b>: the opening of a document, cut after some number of tokens.",
    alt: L => `Screenshot of the Layer states tab: controls for Weights, Origin, Axes, Colour and Path across the top, a depth slider (${L.depth}), a key of document colours, and three scatter plots of coloured dots, one per model (${L.plots.join(", ")}).`,
    state: L => `Shown: ${L.depth.replace(/:.*/, "")} (${L.blocks}), ${on(L.weights, "trained")} weights, origin ${L.origin.find(o => o.on).label}, axes modes ${L.x} and ${L.y}, coloured by ${L.colour.find(o => o.on).label}.`,
    callouts: L => [
      { boxes: ["plot"], at: [0.06, 0.06], title: "A dot is a prefix.",
        text: `Its place comes from how one block of the model responds, after reading that prefix, to a fixed set of test inputs. The same prefixes in all three models (${esc(L.plots.join(", "))}); point at one to ring it in the other two.` },
      { boxes: ["track"], at: [0, 0.4], off: [-16, 0], title: "The slider: where the block sits in the model.",
        text: `From the first block (<i>${esc(L.ticks[0])}</i>) through ${L.ticks.slice(1, -1).map(t => `<i>${esc(t)}</i>`).join(", ")} of the way to the <i>${esc(L.ticks.at(-1))}</i>. All three models move together, each at its own block number.` },
      { boxes: ["weights"], at: [1, 0], off: [6, -8], title: "Weights.",
        text: `<i>${esc(on(L.weights, "trained"))}</i>, or <i>${esc(on(L.weights, "init"))}</i>: the same models with untrained weights, as a reference.` },
      { boxes: ["colour"], at: [1, 0], off: [6, -8], title: "Colour.",
        text: `By <i>${esc(on(L.colour, "doc"))}</i>, or by <i>${esc(on(L.colour, "cut"))}</i>, which is the prefix's length in tokens.` },
    ],
    gloss: L => `<b>cut</b>: a prefix's length in tokens. <b>Origin</b> sets where zero is: <i>${esc(on(L.origin, "given"))}</i> is the block's response after the empty prefix (the separator token alone); <i>${esc(on(L.origin, "average"))}</i> is the average of all the prefixes.`,
  },
];

const val = (v, L) => typeof v === "function" ? v(L) : v;

function row(spec, rec, uid) {
  const L = { ...rec.labels };
  if (spec.key === "viewer") {
    L.k = (/Its (\d+) nearest/.exec(L.card_counts) || [])[1] || "";
    L.counts = L.card_counts.replace(/^Its \d+ nearest neighbours:\s*/, "");
  }
  const callouts = spec.callouts(L);
  const sec = el("section", "tb-row");
  sec.dataset.tab = spec.key;
  const head = el("header", "tb-head");
  head.append(el("h3", "tb-name", esc(spec.name)), el("p", "tb-mark", val(spec.mark, L)));

  const shot = el("div", "tb-shot");
  shot.style.aspectRatio = `${rec.width} / ${rec.height}`;
  const img = el("img");
  img.alt = spec.alt(L); img.width = rec.width; img.height = rec.height; img.loading = "lazy"; img.decoding = "async";
  const svg = svgElement("svg", { class: "tb-over", viewBox: `0 0 ${rec.width} ${rec.height}`, preserveAspectRatio: "none", "aria-hidden": "true" });
  const mask = svgElement("path", { class: "tb-dim", "fill-rule": "evenodd" });
  const rings = svgElement("g", { class: "tb-rings" });
  svg.append(mask, rings);
  const zoom = el("div", "tb-zoom");
  zoom.setAttribute("aria-hidden", "true");
  zoom.hidden = true;
  shot.append(img, svg, zoom);
  const detail = el("div", "tb-detail"), lens = el("div", "tb-lens"), hint = el("p", "tb-hint");
  detail.setAttribute("aria-hidden", "true");
  detail.hidden = lens.hidden = true;
  detail.append(lens, hint);

  const list = el("ol", "tb-list");
  const pins = [];
  callouts.forEach((c, i) => {
    const n = String(i + 1);
    const b = rec.boxes[c.boxes[0]];
    const x = b.x + c.at[0] * b.w, y = b.y + c.at[1] * b.h;
    const pin = el("button", "tb-pin", n);
    pin.type = "button";
    pin.dataset.n = n;
    pin.setAttribute("aria-label", `${n}: ${c.title}`);
    const [dx, dy] = c.off || [0, 0];
    pin.style.left = `clamp(12px, calc(${(100 * x).toFixed(2)}% + ${dx}px), calc(100% - 12px))`;
    pin.style.top = `clamp(12px, calc(${(100 * y).toFixed(2)}% + ${dy}px), calc(100% - 12px))`;
    shot.append(pin); pins.push(pin);
    const li = el("li", null, `<b>${c.title}</b> ${c.text}`);
    li.dataset.n = n; li.tabIndex = 0;
    li.id = `${uid}-${spec.key}-${n}`;
    pin.setAttribute("aria-describedby", li.id);
    list.append(li);
  });

  // outline the active callout's control(s) and dim the rest of the image
  const W = rec.width, H = rec.height;
  let active = null, src = "";
  function show(n, force = false) {
    if (n === active && !force) return;
    active = n;
    sec.querySelectorAll("[data-n]").forEach(e => e.toggleAttribute("data-on", e.dataset.n === n));
    rings.replaceChildren();
    if (!n) { mask.setAttribute("d", ""); sec.removeAttribute("data-active"); inset(null); return; }
    sec.setAttribute("data-active", "");
    const pad = 5, c = callouts[+n - 1];
    let d = `M0 0H${W}V${H}H0Z`;
    for (const name of c.boxes) {
      const b = rec.boxes[name];
      const x = Math.max(0, b.x * W - pad), y = Math.max(0, b.y * H - pad);
      const w = Math.min(W - x, b.w * W + 2 * pad), h = Math.min(H - y, b.h * H + 2 * pad);
      d += `M${x} ${y}h${w}v${h}h${-w}Z`;
      rings.append(svgElement("rect", { x, y, width: w, height: h, rx: 7 }));
    }
    mask.setAttribute("d", d);
    inset(rec.boxes[c.zoom || c.boxes[0]]);
  }
  // the callout's main control at up to the screenshot's own pixel size: beside it on the image when the image is
  // wide; on a narrow screen in a strip under the image whose height is reserved for the largest crop of the row, so
  // nothing below it moves when the active callout changes (the pins stay visible above it). Not shown when it would
  // gain too little over the thumbnail itself.
  const narrowAt = 560, pad = 8;
  function crop(b, narrow) {
    const D = shot.clientWidth, Dh = shot.clientHeight, w = b.w * W + 2 * pad, h = b.h * H + 2 * pad;
    const s = narrow ? Math.min(1, (D - 4) / w, 0.5 * D / h) : Math.min(1, 0.62 * D / w, 0.5 * Dh / h);
    return s < (narrow ? 1.3 : 1.5) * D / W ? null : { s, zw: w * s, zh: h * s };
  }
  function layout() {
    const narrow = shot.clientWidth < narrowAt;
    detail.hidden = !narrow;
    if (narrow) {
      const hs = callouts.map(c => crop(rec.boxes[c.zoom || c.boxes[0]], true)?.zh || 0);
      detail.style.height = `${Math.max(44, ...hs) + 8}px`;
    }
    return narrow;
  }
  function inset(b) {
    const narrow = layout(), D = shot.clientWidth, Dh = shot.clientHeight, z = b && crop(b, narrow);
    const box = narrow ? lens : zoom;
    zoom.hidden = true;
    hint.hidden = !narrow || !!z;
    if (!z) { lens.hidden = true; hint.textContent = b ? "Too large to enlarge here: its description is below, and the tab shows it full size." : "Tap a number to see that control up close."; return; }
    const { s, zw, zh } = z;
    Object.assign(box.style, {
      width: `${zw}px`, height: `${zh}px`, backgroundImage: `url("${src || img.currentSrc || img.src}")`,
      backgroundSize: `${W * s}px ${H * s}px`, backgroundPosition: `${-(b.x * W - pad) * s}px ${-(b.y * H - pad) * s}px`,
    });
    if (!narrow) {
      const x0 = b.x, x1 = b.x + b.w, y0 = b.y, y1 = b.y + b.h, cx = (x0 + x1) / 2 * D, cy = (y0 + y1) / 2 * Dh;
      // beside the outlined area, on the side with more room, inside the image
      let left = cx > D / 2 ? x0 * D - zw - 14 : x1 * D + 14, top = cy - zh / 2;
      if (left < 6 || left + zw > D - 6) {
        left = Math.min(Math.max(6, cx - zw / 2), D - zw - 6);
        top = (y1 * Dh + 14 + zh < Dh - 6) ? y1 * Dh + 14 : y0 * Dh - zh - 14;
      }
      top = Math.min(Math.max(6, top), Dh - zh - 6);
      Object.assign(box.style, { left: `${left}px`, top: `${top}px` });
    }
    box.hidden = false;
  }
  const pick = e => e.target.closest?.("[data-n]")?.dataset.n ?? null;
  sec.addEventListener("pointerover", e => show(pick(e)));
  sec.addEventListener("pointerleave", () => show(sec.contains(document.activeElement) ? pick({ target: document.activeElement }) : null));
  sec.addEventListener("focusin", e => show(pick(e)));
  sec.addEventListener("focusout", e => { if (!sec.contains(e.relatedTarget)) show(null); });
  pins.forEach(p => p.addEventListener("click", () => show(p.dataset.n)));

  const side = el("div", "tb-side");
  const gloss = el("p", "tb-gloss", `<span class="tb-gloss-h">Labels you will see</span> ${val(spec.gloss, L)}`);
  const open = el("p", "tb-open");
  const a = el("a", null, `Open ${esc(spec.name)} in this view <span aria-hidden="true">→</span>`);
  a.href = rec.link;
  open.append(a);
  side.append(list, gloss, el("p", "tb-state", esc(spec.state(L))), open);
  sec.append(head, shot, detail, side);
  // after a theme change or a resize: the theme's image, and the open inset redrawn at the new size
  function refresh(theme) {
    src = asset(rec.images[theme]);
    if (img.src !== src) img.src = src;
    if (active) show(active, true); else inset(null);
  }
  return { sec, refresh };
}

export const figures = {
  tabs: async (figure, body) => {
    const data = await loadAsset("tabs/tabs.json");
    const uid = `tb${Math.random().toString(36).slice(2, 7)}`;
    const wrap = el("div", "tb");
    const rows = TABS.filter(t => data.tabs[t.key]).map(t => row(t, data.tabs[t.key], uid));
    if (!rows.length) throw new Error("tabs.json lists no tabs");
    wrap.append(...rows.map(r => r.sec));
    body.replaceChildren(wrap);
    return {
      draw() {
        const theme = dark() ? "dark" : "light";
        for (const r of rows) r.refresh(theme);
      },
    };
  },
};
