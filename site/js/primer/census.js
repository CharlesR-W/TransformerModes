// Primer figures: the neighbour census (census-strip, census-memory). One renderer; census-memory adds the memory switch.
// Data: assets/primer/census/census.json, made by site/xsite/gen_primer_census.py from the Viewer's export (d/).
// Colour code: the Viewer's own (js/viewer.js): each token's background is the paper colour moved towards the "far" tint
// and the "near" tint by the shares of its 64 nearest neighbours that sit in its own text far away / within 64 tokens.
import { loadAsset, sharedMemory } from "./util.js";

const MEM_WORDS = { none: "none", "2": "about 2", "8": "about 8", "64": "about 64", whole: "whole past" };
const MEM_LONG = {
  none: "no memory: each token compared on its own vector",
  "2": "memory about 2: the last few tokens, fading fast",
  "8": "memory about 8: roughly the last 8 tokens, fading",
  "64": "memory about 64: roughly the last 64 tokens, fading slowly",
  whole: "whole past: every earlier token, equally",
};
// what is ranked at each memory: with none, the cosine of the angle between the two current vectors; with memory, the
// normalised inner product of the two weighted pasts, K_a(t,t') / sqrt(K_a(t,t) K_a(t',t')) (SPEC.md, memory kernel)
const SIMILARITY = m => m === "none" ? "similarity: cosine of the angle between the two token vectors"
  : "similarity: cosine of the angle between the two weighted pasts (lag by lag, as in the sketch above)";
const nf = new Intl.NumberFormat("en");
const pct = v => `${Math.round(100 * v)}%`;
const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const showTok = s => s.replace(/\n/g, "↵").replace(/\t/g, "⇥");

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else node.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) if (c != null && c !== false) node.append(c);
  return node;
}

// ------------------------------------------------------------ the Viewer's colour mix (OKLab), from js/viewer.js
const toLin = c => (c <= .04045 ? c / 12.92 : ((c + .055) / 1.055) ** 2.4);
const fromLin = c => (c <= .0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - .055);
function hexLab(hex) {
  const v = parseInt(hex.replace("#", ""), 16), [r, g, b] = [(v >> 16) & 255, (v >> 8) & 255, v & 255].map(x => toLin(x / 255));
  const l = Math.cbrt(.4122214708 * r + .5363325363 * g + .0514459929 * b), m = Math.cbrt(.2119034982 * r + .6806995451 * g + .1073969566 * b),
    s = Math.cbrt(.0883024619 * r + .2817188376 * g + .6299787005 * b);
  return [.2104542553 * l + .7936177850 * m - .0040720468 * s, 1.9779984951 * l - 2.4285922050 * m + .4505937099 * s, .0259040371 * l + .7827717662 * m - .8086757660 * s];
}
function labRgb([L, A, B]) {
  const l = (L + .3963377774 * A + .2158037573 * B) ** 3, m = (L - .1055613458 * A - .0638541728 * B) ** 3, s = (L - .0894841775 * A - 1.2914855480 * B) ** 3;
  const rgb = [4.0767416621 * l - 3.3077115913 * m + .2309699292 * s, -1.2684380046 * l + 2.6097574011 * m - .3413193965 * s, -.0041960863 * l - .7034186147 * m + 1.7076147010 * s];
  return `rgb(${rgb.map(c => Math.round(255 * Math.min(1, Math.max(0, fromLin(c))))).join(",")})`;
}
function palette() {
  const paper = hexLab(css("--t-paper") || "#fcfcfb"), far = hexLab(css("--t-far") || "#92b9eb"), near = hexLab(css("--t-near") || "#f69b7a");
  return (f, n) => labRgb(paper.map((x, i) => x + f * (far[i] - x) + n * (near[i] - x)));
}

// ------------------------------------------------------------ the figure
async function census(figure, body, { memoryControl }) {
  const data = await loadAsset("census/census.json");
  const { setting, passage, all, texts, snippets } = data;
  const mems = setting.memories, N = passage.tokens.length, first = passage.first;
  const preset = passage.default - passage.first;
  const state = { memory: memoryControl ? sharedMemory.value : "none", pinned: preset, shown: preset };
  const subset = t => texts[String(t)]?.subset || "";
  const passageLabel = `text ${passage.text}${passage.subset ? ` (${passage.subset})` : ""}, tokens ${nf.format(passage.first)}–${nf.format(passage.last)}`;

  // header, legend
  const sub = el("p", { class: "cz-sub" });
  const subText = () => `${setting.model}, layer ${setting.layer}, one average removed · ${SIMILARITY(state.memory)} · the 64 are searched for among the other ${nf.format(all.tokens - 1)} analysed tokens of ${setting.texts} texts`;
  const head = el("div", { class: "cz-head" },
    el("p", { class: "cz-title", text: memoryControl ? "The same passage, now with memory: where are a token's 64 most similar tokens?" : "Where are a token's 64 most similar tokens?" }), sub);
  const chip = (cls, word) => el("span", { class: `cz-chip ${cls}`, text: word });
  const blendChip = chip("blend", "word");
  const key = el("div", { class: "cz-key", role: "list", "aria-label": "Colour key" },
    el("span", { class: "cz-key-lab", text: "Colour of a token: its 64 most similar tokens are" }),
    el("span", { class: "cz-key-item", role: "listitem" }, chip("other", "word"), el("span", { text: "mostly in other texts" })),
    el("span", { class: "cz-key-item", role: "listitem" }, chip("far", "word"), el("span", { text: "mostly in the same text, more than 64 tokens away" })),
    el("span", { class: "cz-key-item", role: "listitem" }, chip("near", "word"), el("span", { text: "mostly in the same text, within 64 tokens" })),
    el("span", { class: "cz-key-item", role: "listitem" }, blendChip, el("span", { text: "half of each of the last two" })),
    el("span", { class: "cz-key-note", text: "Other mixtures blend in proportion: the further a token's colour is from the page background, the more of the 64 are in its own text." }));

  // memory switch
  let memSeg = null;
  if (memoryControl) {
    memSeg = el("div", { class: "cz-seg", role: "radiogroup", "aria-label": "Memory" });
    for (const m of mems) {
      const b = el("button", { type: "button", role: "radio", "aria-checked": "false", "data-m": m, text: MEM_WORDS[m] });
      b.addEventListener("click", () => setMemory(m));
      memSeg.append(b);
    }
    memSeg.addEventListener("keydown", e => {
      const i = mems.indexOf(state.memory), d = e.key === "ArrowRight" || e.key === "ArrowDown" ? 1 : e.key === "ArrowLeft" || e.key === "ArrowUp" ? -1 : 0;
      if (!d) return;
      e.preventDefault();
      const m = mems[Math.max(0, Math.min(mems.length - 1, i + d))];
      setMemory(m);
      memSeg.querySelector(`[data-m="${m}"]`).focus();
    });
  }
  // the weights of each memory are spelled out by the lag sketch above, which this switch is linked to
  const memBar = memoryControl ? el("div", { class: "cz-membar" }, el("span", { class: "cz-mem-lab", text: "Memory" }), memSeg,
    el("span", { class: "cz-mem-desc", "aria-live": "polite" }, el("span", { class: "cz-mem-words" }))) : null;

  // the passage
  const textBox = el("div", { class: "cz-text", tabindex: "0", role: "group",
    "aria-label": `The passage, one coloured span per token. Point at a token, or use the arrow keys, to see where its most similar tokens are.` });
  const spans = passage.tokens.map((s, i) => {
    const span = el("span", { class: "cz-tk", "data-i": String(i) });
    if (s.includes("\n")) {
      const parts = s.split("\n");
      parts.forEach((part, k) => { if (part) span.append(part); if (k < parts.length - 1) span.append(el("span", { class: "cz-nl", text: "↵" }), "\n"); });
    } else span.textContent = s;
    textBox.append(span);
    return span;
  });
  const card = el("div", { class: "cz-card", "aria-live": "polite" });
  const passagePanel = el("section", { class: "cz-panel cz-passage" },
    el("h4", { class: "cz-ph" }, el("span", { class: "cz-scope", text: "One passage" }), el("span", { text: passageLabel })),
    textBox,
    el("p", { class: "cz-hint", text: `Point at or tap a token to see its own 64. Of its ${setting.marked} closest, those in this passage have a dashed outline.` }),
    card);

  // all tokens
  const allPanel = el("section", { class: "cz-panel cz-all" },
    el("h4", { class: "cz-ph" }, el("span", { class: "cz-scope all", text: "All tokens" }),
      el("span", { text: `all ${nf.format(all.tokens)} analysed tokens of the ${setting.texts} texts, not just this passage` })),
    el("p", { class: "cz-all-lab", text: memoryControl ? "Average share of a token's 64 most similar tokens, at each memory" : "Average share of a token's 64 most similar tokens" }));
  const rows = new Map();
  const chanceOwn = 1 - all.chance[0];
  for (const m of memoryControl ? mems : ["none"]) {
    const v = all.shares[m];
    const bar = el("div", { class: "cz-agg", role: "img",
      "aria-label": `${memoryControl ? `Memory ${MEM_WORDS[m]}: ` : ""}${pct(v[0])} in other texts, ${pct(v[1])} in the same text more than 64 tokens away, ${pct(v[2])} within 64 tokens` },
      el("i", { class: "other", style: `flex-grow:${v[0]}` }), el("i", { class: "far", style: `flex-grow:${v[1]}` }), el("i", { class: "near", style: `flex-grow:${v[2]}` }),
      el("b", { class: "cz-chance", style: `left:${100 * all.chance[0]}%` }));
    const vals = el("div", { class: "cz-agg-vals" },
      el("span", {}, el("i", { class: "sw other" }), `other texts ${pct(v[0])}`),
      el("span", {}, el("i", { class: "sw far" }), `same text, far ${pct(v[1])}`),
      el("span", {}, el("i", { class: "sw near" }), `same text, within 64 ${pct(v[2])}`));
    const row = el(memoryControl ? "button" : "div", { class: "cz-agg-row", "data-m": m, ...(memoryControl ? { type: "button", "aria-label": `Show memory ${MEM_WORDS[m]}` } : {}) },
      memoryControl ? el("span", { class: "cz-agg-m", text: MEM_WORDS[m] }) : null, el("div", { class: "cz-agg-bar" }, bar, vals));
    if (memoryControl) row.addEventListener("click", () => setMemory(m));
    rows.set(m, row);
    allPanel.append(row);
  }
  allPanel.append(el("p", { class: "cz-chance-lab" }, el("b", { class: "cz-chance-key" }),
    `Chance: if the 64 were picked at random from all other tokens, only ${pct(chanceOwn)} would be in the token's own text; everything left of the dashed line would be "other texts".`));

  const grid = el("div", { class: "cz-grid" }, passagePanel, allPanel);
  const root = el("div", { class: "cz" + (memoryControl ? " cz-withmem" : "") }, head, memBar, key, grid);
  body.replaceChildren(root);

  // ---------------------------------------------------------------- painting
  let mix = palette(), themeKey = "";
  function paint() {
    sub.textContent = subText();
    const rec = passage.memories[state.memory];
    rec.counts.forEach(([o, f, n], i) => {
      const s = o + f + n;
      spans[i].style.backgroundColor = s ? mix(f / s, n / s) : "";
      spans[i].setAttribute("aria-label", `${showTok(passage.tokens[i])}: ${n} within 64 tokens, ${f} same text further away, ${o} other texts`);
    });
    for (const [m, row] of rows) {
      row.classList.toggle("on", m === state.memory);
      if (memoryControl) row.setAttribute("aria-pressed", String(m === state.memory));
    }
    if (memSeg) {
      memSeg.querySelectorAll("button").forEach(b => {
        const on = b.dataset.m === state.memory;
        b.setAttribute("aria-checked", String(on));
        b.tabIndex = on ? 0 : -1;
      });
      memBar.querySelector(".cz-mem-words").textContent = MEM_LONG[state.memory] + ".";
    }
    showCard(state.shown);
  }

  function where(t, p, q) {
    if (t === passage.text) {
      const d = p - q, near = Math.abs(d) <= setting.near;
      return { cls: near ? "near" : "far", words: `same text, ${nf.format(Math.abs(d))} token${Math.abs(d) === 1 ? "" : "s"} ${d < 0 ? "earlier" : "later"}` };
    }
    return { cls: "other", words: `text ${t}${subset(t) ? ` (${subset(t)})` : ""}` };
  }

  function showCard(i) {
    state.shown = i;
    textBox.querySelectorAll(".sel, .nb").forEach(s => s.classList.remove("sel", "nb", "pin"));
    const rec = passage.memories[state.memory], q = first + i;
    spans[i].classList.add("sel");
    if (i === state.pinned) spans[i].classList.add("pin");
    const [o, f, n] = rec.counts[i], total = o + f + n;
    const nbs = rec.neighbours[i];
    for (const [t, p] of nbs) if (t === passage.text && p >= first && p <= passage.last) spans[p - first].classList.add("nb");
    // 64 squares, in the order other / far / near
    const waffle = el("div", { class: "cz-waffle", role: "img", "aria-label": `${o} in other texts, ${f} in the same text more than 64 tokens away, ${n} within 64 tokens` });
    for (const [c, cls] of [[o, "other"], [f, "far"], [n, "near"]]) for (let k = 0; k < c; k++) waffle.append(el("i", { class: cls }));
    const list = el("ol", { class: "cz-nbs" });
    for (const [r, [t, p, sim]] of nbs.slice(0, setting.shown).entries()) {
      const w = where(t, p, q), snip = snippets[`${t}:${p}`] || [];
      const sn = el("span", { class: "cz-snip" }, el("span", { class: "cz-ell", text: "…" }),
        ...snip.slice(0, -1).map(s => showTok(s)).join(""), el("mark", { class: w.cls, text: showTok(snip[snip.length - 1] || "") }));
      list.append(el("li", {}, el("span", { class: "cz-rank", text: String(r + 1) }),
        el("span", { class: "cz-where" }, el("i", { class: `sw ${w.cls}` }), w.words),
        el("span", { class: "cz-sim", title: "cosine similarity", text: sim == null ? "" : `similarity ${sim.toFixed(2)}` }), sn));
    }
    const pinNote = i === state.pinned ? (i === preset ? "preselected token" : "selected token") : "pointed token";
    card.replaceChildren(
      el("div", { class: "cz-card-head" },
        el("span", { class: "cz-scope tok", text: "One token" }),
        el("b", { class: "cz-tok", text: `“${showTok(passage.tokens[i])}”` }),
        el("span", { class: "cz-pos", text: `position ${nf.format(q)} · ${pinNote}` })),
      el("div", { class: "cz-card-body" },
        el("div", { class: "cz-card-left" }, waffle,
          el("p", { class: "cz-counts" }, el("b", { text: `Its ${total} most similar tokens: ` }),
            `${o} in other texts, ${f} in this text more than 64 tokens away, ${n} within 64 tokens.`)),
        el("div", { class: "cz-card-right" },
          el("p", { class: "cz-nbs-lab", text: state.memory === "none" ? `The ${setting.shown} most similar, ending at the neighbour:` : `The ${setting.shown} most similar (comparing the two weighted pasts), ending at the neighbour:` }),
          list)));
  }

  // one memory setting for this figure and the lag sketch above it (diagrams.js): each announces a change, the other follows
  function setMemory(m, announce = true) {
    if (m === state.memory || !passage.memories[m]) return;
    state.memory = m;
    paint();
    if (announce) sharedMemory.set(m, root);
  }
  if (memoryControl) sharedMemory.follow(root, m => setMemory(m, false));

  // ---------------------------------------------------------------- interaction: hover shows, click/tap pins, arrows step
  const tokenAt = e => e.target.closest?.(".cz-tk");
  textBox.addEventListener("pointerover", e => { const s = tokenAt(e); if (s && e.pointerType !== "touch") showCard(+s.dataset.i); });
  textBox.addEventListener("pointerleave", e => { if (e.pointerType !== "touch" && state.shown !== state.pinned) showCard(state.pinned); });
  textBox.addEventListener("click", e => { const s = tokenAt(e); if (s) { state.pinned = +s.dataset.i; showCard(state.pinned); } });
  textBox.addEventListener("keydown", e => {
    const d = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
    if (!d) return;
    e.preventDefault();
    state.pinned = Math.max(0, Math.min(N - 1, state.pinned + d));
    showCard(state.pinned);
  });

  paint();
  return {
    draw() {
      const k = [css("--t-paper"), css("--t-far"), css("--t-near")].join();
      if (k !== themeKey) { themeKey = k; mix = palette(); blendChip.style.backgroundColor = mix(.5, .5); paint(); }
    },
  };
}

export const figures = {
  "census-strip": (figure, body) => census(figure, body, { memoryControl: false }),
  "census-memory": (figure, body) => census(figure, body, { memoryControl: true }),
};
