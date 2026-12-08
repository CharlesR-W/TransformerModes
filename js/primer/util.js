// Shared helpers for the Primer's figure modules (js/primer/*.js).
export function svgElement(tag, attributes = {}) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
  return node;
}

export function linearScale(from, to, first, last) {
  return value => first + (last - first) * (value - from) / (to - from);
}

export function bindPointReadout(plot, readout) {
  let active;
  const focused = () => plot.contains(document.activeElement) ? document.activeElement : null;
  function show(point) {
    if (point === active) return;
    active?.removeAttribute("data-active");
    active = point;
    active?.setAttribute("data-active", "");
    readout.textContent = active?.getAttribute("aria-label") || "";
  }
  const dot = event => event.target.closest(".pf-point");
  plot.addEventListener("pointerover", event => show(dot(event) || focused()));
  plot.addEventListener("pointerdown", event => show(dot(event)));
  plot.addEventListener("pointerleave", () => show(focused()));
  plot.addEventListener("focusin", event => show(dot(event)));
  plot.addEventListener("focusout", () => show(null));
}

// A normalized playhead for figures with a scrubber. Playback starts only on request and pauses offscreen.
export function playback(duration, drawAt) {
  const bar = document.createElement("div");
  bar.className = "pf-bar";
  const button = document.createElement("button");
  button.className = "pf-btn";
  button.type = "button";
  const range = document.createElement("input");
  range.className = "pf-range";
  range.type = "range";
  range.min = "0";
  range.max = "1";
  range.step = "0.01";
  range.setAttribute("aria-label", "Figure progress");
  bar.append(button, range);

  let frame = 0, position = 0;
  function update(value) {
    position = value;
    range.value = String(value);
    drawAt(value);
  }
  function pause() {
    cancelAnimationFrame(frame);
    frame = 0;
    button.textContent = "Play";
  }
  button.addEventListener("click", () => {
    if (frame) { pause(); return; }
    if (position === 1) update(0);
    const start = performance.now() - position * duration;
    function tick(now) {
      update(Math.min(1, (now - start) / duration));
      if (position < 1) frame = requestAnimationFrame(tick);
      else pause();
    }
    button.textContent = "Pause";
    frame = requestAnimationFrame(tick);
  });
  range.addEventListener("input", () => { pause(); update(range.valueAsNumber); });
  range.value = "0";
  pause();
  return { bar, pause };
}


// Fetch a JSON or binary asset under assets/primer/ once; `path` is relative to that directory.
const cache = new Map();
export function loadAsset(path, kind = "json") {
  const url = new URL(`../../assets/primer/${path}`, import.meta.url);
  if (!cache.has(url.href)) cache.set(url.href, fetch(url).then(r => {
    if (!r.ok) throw new Error(`${url.pathname}: HTTP ${r.status}`);
    return kind === "json" ? r.json() : r.arrayBuffer();
  }).catch(e => { cache.delete(url.href); throw e; }));
  return cache.get(url.href);
}

// The memory setting shared by slide 7's lag sketch (diagrams.js) and passage figure (census.js): both start from it,
// and a change in either is announced so that the other follows.
export const sharedMemory = {
  value: "64",
  set(memory, from) {
    this.value = memory;
    dispatchEvent(new CustomEvent("primer-memory", { detail: { memory, from } }));
  },
  follow(from, apply) {
    addEventListener("primer-memory", event => { if (event.detail.from !== from) apply(event.detail.memory); });
  },
};
