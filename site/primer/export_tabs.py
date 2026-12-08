"""Screenshots of the three interactive tabs for the Primer's last figure ("tabs", slide p-tabs).

Run by hand against a served full build (Depth embedding, Procrustes fit and Layer states included); the outputs are
committed under site/assets/primer/tabs/ and copied by the build like the rest of assets/primer/. Nothing here is
run by the build.

    cd /data/tmp/TransformerModes-primer
    python3 -m http.server 8846 --bind 127.0.0.1 --directory <build> &
    uv run --with playwright --with pillow python site/primer/export_tabs.py http://127.0.0.1:8846/

For each tab it opens a fresh page at the state below (through the tab's own URL state), waits until the tab says
it has drawn that state, scrolls to the tab's main area, and writes, per theme (the page's light and dark colour
schemes, emulated), one WebP of the area under the site's sticky tab bar. It also writes tabs.json: the image size,
the box of every control a callout points at (as fractions of the image, so the figure can place its numbered pins
and outlines over the image at any size), the text the controls show in that state (read from the page, so the
figure quotes what the reader will see), and the link that opens the tab in the same state.

The states (what each screenshot shows):
  depth   Depth embedding: both models (Pythia-1b and OLMo-1B), construction set d32, coupling strength t*, x = mode 1,
          y = mode 2, colour by text, no placed tokens, axis limits "99% of each mode" fixed across layers, linear
          scale, layer 8 (output of block 8 of 16), Match axes: OLMo-1B turned onto Pythia-1b with the first 16 modes.
  viewer  Viewer: text 15 (Wikipedia, the incompleteness theorems), Pythia-1b, layer 8, memory 8, one average
          removed, token " Neumann" at position 1,336 selected (its card open). The same text, model, layer and
          token as the Primer's neighbour-census figure; memory is the tab's own default.
  layers  Layer states: depth 1/2 (Pythia-160m block 6, Mamba-130m block 12, OLMo-1B block 8), trained weights,
          origin "average prefix", x = mode 1, y = mode 2, colour by document with documents 0-7 in colour (the
          tab's default; given explicitly so the link restores it after a reader has changed the selection), no path.
The Depth tab's own choice of which texts are in colour is not in its URL state, so its link cannot restore it after a
reader has changed it in the same visit (by default c00-c07 are in colour, as in the screenshot).
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from datetime import date
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

SITE = Path(__file__).resolve().parents[1]
OUT = SITE / "assets" / "primer" / "tabs"
VIEWPORT = {"width": 1440, "height": 1000}
QUALITY = 78
THEMES = ("light", "dark")

DEPTH_Q = "m=both&s=d32&t=tstar&x=1&y=2&c=text&o=none&fix=1&sq=0&lim=q&l=8.00&fit=pythia&fk=16"
VIEWER_Q = "text=15&model=pythia&layer=8&memory=8&acc=C-none&pos=1336"
LAYERS_Q = "b=2&w=trained&o=average&x=1&y=2&c=doc&p=&sel=0,1,2,3,4,5,6,7"   # sel: the documents in colour

# Each tab: the hash that sets its state, the link the figure gives (the same state, plus an anchor where the router
# needs one to land on the plots rather than on the tab's own primer), the element whose box frames the screenshot,
# how to scroll, a JavaScript test that the state has been drawn, the callout targets (CSS selectors, unioned), and
# the visible text to record.
TABS = {
    "depth": {
        "hash": f"#depth?{DEPTH_Q}",
        "link": f"#depth/dp-what?{DEPTH_Q}",
        "frame": ".dp-grid",
        "bottom": "#dp-plots",
        "scroll": "frame",
        "ready": """() => { const d = window.__depth, r = document.getElementById('dp');
            return d && r.dataset.state === 'ready' && d.panels.length === 2 && !d.playing && d.st.m === 'both'
              && d.st.s === 'd32' && d.st.t === 'tstar' && +d.st.l === 8 && d.st.fit === 'pythia' && +d.st.fk === 16
              && !/loading/.test(document.getElementById('dp-status').textContent)
              && !document.getElementById('dp-fit-row').hidden; }""",
        "targets": {
            "plot": [".dp-plots canvas"],
            "play": ["#dp-play"],
            "track": [".dp-track"],
            "model": ["#dp-model"],
            "fit": ["#dp-fit", "#dp-fk"],
            "set": ["#dp-set"],
        },
        "first_only": {"plot"},
        "labels": """() => {
            const t = id => document.getElementById(id).textContent.trim().replace(/\\s+/g, ' ');
            const on = id => [...document.querySelectorAll(`#${id} input:checked`)].map(i => i.nextSibling.textContent).join(', ');
            const sel = id => { const s = document.getElementById(id); return s.options[s.selectedIndex].text; };
            return { layer: t('dp-layerhead'), layer_sub: t('dp-layersub'), model: on('dp-model'), set: sel('dp-set'),
                     set_hint: t('dp-set-hint'), fit: on('dp-fit'), fit_modes: on('dp-fk'), strength: on('dp-strength'),
                     x: sel('dp-ax'), y: sel('dp-ay'), colour: sel('dp-color'), placed: sel('dp-over'),
                     limits: sel('dp-lim') }; }""",
    },
    "viewer": {
        "hash": f"#viewer?{VIEWER_Q}",
        "link": f"#viewer?{VIEWER_Q}",
        "frame": "#vw",
        "bottom": None,
        "scroll": "landing",          # the tab itself centres the selected token; keep the reader's landing view
        "ready": """() => { const v = window.__viewer, r = document.getElementById('vw'), c = document.querySelector('.vw-card');
            const s = document.querySelector('.vw-text .tk.sel');
            return v && r.dataset.state === 'ready' && v.state && v.state.pos === 1336 && c && !c.hidden
              && !c.querySelector('.vw-card-loading') && s && /Neumann/.test(s.textContent); }""",
        "targets": {
            "token": [".vw-text .tk.sel"],
            "key": [".vw-legend"],
            "memory": [".vw-field:nth-child(4)"],
            "card": [".vw-card"],
        },
        "first_only": set(),
        "labels": """() => {
            const t = e => (e ? e.textContent.trim().replace(/\\s+/g, ' ') : '');
            const on = i => t(document.querySelectorAll('.vw-controls .vw-field')[i].querySelector('[aria-checked=true]'));
            const st = document.querySelector('.vw-text-select');
            return { text: st.options[st.selectedIndex].text, model: on(1), layer: on(2), memory: on(3),
                     memories: [...document.querySelectorAll('.vw-controls .vw-field')[3].querySelectorAll('button[role=radio]')].map(t),
                     settings: (s => s.options[s.selectedIndex].text)(document.querySelector('.vw-controls select[aria-label=Settings]')),
                     token: t(document.querySelector('.vw-text .tk.sel')), position: window.__viewer.state.pos,
                     corners: [...document.querySelectorAll('.vw-corner')].map(t),
                     card_counts: t(document.querySelector('.vw-card p b')?.parentElement) }; }""",
    },
    "layers": {
        "hash": f"#layers?{LAYERS_Q}",
        "link": f"#layers/hk-controls?{LAYERS_Q}",
        "frame": ".hk-grid",
        "bottom": "#hk-plots canvas",
        "scroll": "frame",
        "ready": """() => { const l = window.__layers, r = document.getElementById('hk');
            return l && r.dataset.state === 'ready' && l.st.b === 2 && l.st.w === 'trained' && l.st.o === 'average'
              && l.st.c === 'doc' && l.st.p === '' && (l.st.sel || []).join(',') === '0,1,2,3,4,5,6,7' && document.querySelectorAll('#hk-plots canvas').length === 3
              && document.getElementById('hk-status').textContent.trim() === ''; }""",
        "targets": {
            "plot": ["#hk-plots canvas"],
            "track": [".hk-track"],
            "weights": ["#hk-weights"],
            "colour": ["#hk-colour"],
        },
        "first_only": {"plot"},
        "labels": """() => {
            const t = e => (e ? e.textContent.trim().replace(/\\s+/g, ' ') : '');
            const on = id => [...document.querySelectorAll(`#${id} input`)].map(i => ({ v: i.value, label: t(i.nextSibling || i.parentElement), on: i.checked }));
            return { depth: t(document.getElementById('hk-blockhead')), blocks: t(document.getElementById('hk-blocksub')),
                     weights: on('hk-weights'), origin: on('hk-origin'), colour: on('hk-colour'),
                     x: document.getElementById('hk-ax').value, y: document.getElementById('hk-ay').value,
                     plots: [...document.querySelectorAll('#hk-plots .hk-ptitle')].map(t),
                     ticks: [...document.querySelectorAll('.hk-ticks span')].map(t) }; }""",
    },
}

MEASURE = """([frame, bottom, targets, firstOnly]) => {
  // the screenshot: the tab's main area from just above its top (or the foot of the sticky tab bar) down to just
  // below `bottom` (or the foot of the window), with a 14 px margin at the sides
  const tabsH = document.querySelector('.tabs').getBoundingClientRect().bottom;
  const f = document.querySelector(frame).getBoundingClientRect();
  const top = Math.ceil(Math.max(tabsH, f.top - 12));
  const foot = bottom ? Math.min(innerHeight, document.querySelector(bottom).getBoundingClientRect().bottom + 6) : innerHeight;
  if (bottom && document.querySelector(bottom).getBoundingClientRect().bottom > innerHeight) throw new Error(`${bottom} runs past the window`);
  const clip = { x: Math.max(0, Math.round(f.left - 14)), y: top,
                 w: Math.round(Math.min(innerWidth, f.right + 14) - Math.max(0, f.left - 14)), h: Math.floor(foot - top) };
  const boxes = {};
  for (const [name, sels] of Object.entries(targets)) {
    let els = sels.flatMap(s => [...document.querySelectorAll(s)]).filter(e => e.offsetParent !== null || e.getClientRects().length);
    if (firstOnly.includes(name)) els = els.slice(0, 1);
    if (!els.length) throw new Error(`no element for callout ${name}: ${sels}`);
    const r = els.map(e => e.getBoundingClientRect());
    const x0 = Math.min(...r.map(b => b.left)), y0 = Math.min(...r.map(b => b.top));
    const x1 = Math.max(...r.map(b => b.right)), y1 = Math.max(...r.map(b => b.bottom));
    const cx0 = Math.max(x0, clip.x), cy0 = Math.max(y0, clip.y), cx1 = Math.min(x1, clip.x + clip.w), cy1 = Math.min(y1, clip.y + clip.h);
    if (cx1 - cx0 < 8 || cy1 - cy0 < 8) throw new Error(`callout ${name} is outside the screenshot`);
    boxes[name] = { x: (cx0 - clip.x) / clip.w, y: (cy0 - clip.y) / clip.h, w: (cx1 - cx0) / clip.w, h: (cy1 - cy0) / clip.h,
                    clipped: cx0 !== x0 || cy0 !== y0 || cx1 !== x1 || cy1 !== y1 };
  }
  return { clip, boxes, scrollY };
}"""


def settle(page, spec):
    page.wait_for_function(spec["ready"], timeout=120_000)
    page.evaluate("async () => { await document.fonts.ready; }")
    page.wait_for_timeout(400)
    page.wait_for_function(spec["ready"], timeout=10_000)


def capture(browser, base, key, spec, theme):
    ctx = browser.new_context(viewport=VIEWPORT, color_scheme=theme, device_scale_factor=1, reduced_motion="reduce")
    page = ctx.new_page()
    errors = []
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(base + spec["hash"], wait_until="domcontentloaded")
    settle(page, spec)
    if spec["scroll"] == "frame":
        page.evaluate("""frame => { const tabsH = document.querySelector('.tabs').getBoundingClientRect().bottom;
            scrollTo(0, document.querySelector(frame).getBoundingClientRect().top + scrollY - tabsH - 14); }""", spec["frame"])
    page.wait_for_timeout(600)          # sticky elements and scroll-driven redraws (the Viewer's strip)
    settle(page, spec)
    m = page.evaluate(MEASURE, [spec["frame"], spec["bottom"], spec["targets"], sorted(spec["first_only"])])
    labels = page.evaluate(spec["labels"])
    c = m["clip"]
    png = page.screenshot(clip={"x": c["x"], "y": c["y"], "width": c["w"], "height": c["h"]}, animations="disabled")
    hash_now = page.evaluate("location.hash")
    ctx.close()
    errors = [e for e in errors if "willReadFrequently" not in e]
    if errors:
        raise RuntimeError(f"{key}/{theme}: console errors: {errors}")
    return png, m, labels, hash_now


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("base", nargs="?", default="http://127.0.0.1:8846/", help="URL of a served full build")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--chrome", default="/usr/bin/google-chrome")
    args = ap.parse_args()
    base = args.base if args.base.endswith("/") else args.base + "/"
    args.out.mkdir(parents=True, exist_ok=True)
    record = {"made_by": "site/primer/export_tabs.py", "date": date.today().isoformat(), "viewport": VIEWPORT,
              "tabs": {}}
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=args.chrome)
        for key, spec in TABS.items():
            shots = {}
            for theme in THEMES:
                png, m, labels, hash_now = capture(browser, base, key, spec, theme)
                shots[theme] = (png, m, labels)
                print(f"{key}/{theme}: {m['clip']['w']}x{m['clip']['h']} at scrollY {m['scrollY']:.0f}; {hash_now[:70]}")
            (_, ml, ll), (_, md, ld) = shots["light"], shots["dark"]
            if ml["clip"] != md["clip"] or any(abs(ml["boxes"][n][k] - md["boxes"][n][k]) > 2e-3
                                               for n in ml["boxes"] for k in "xywh"):
                raise RuntimeError(f"{key}: the light and dark layouts differ: {ml} vs {md}")
            if ll != ld:
                raise RuntimeError(f"{key}: the light and dark pages show different text: {ll} vs {ld}")
            images = {}
            for theme, (png, m, _) in shots.items():
                name = f"{key}-{theme}.webp"
                Image.open(io.BytesIO(png)).convert("RGB").save(args.out / name, quality=QUALITY, method=6)
                images[theme] = name
                print(f"  wrote {name}: {(args.out / name).stat().st_size:,} bytes")
            record["tabs"][key] = {"state_hash": spec["hash"], "link": spec["link"], "width": ml["clip"]["w"],
                                   "height": ml["clip"]["h"], "images": images,
                                   "boxes": {n: {k: round(v, 4) if isinstance(v, float) else v for k, v in b.items()}
                                             for n, b in ml["boxes"].items()},
                                   "labels": ll}
        browser.close()
    (args.out / "tabs.json").write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {args.out / 'tabs.json'}")


if __name__ == "__main__":
    sys.exit(main())
