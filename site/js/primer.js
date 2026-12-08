// The Primer tab: figures are registered by data-fig (in js/primer/*.js) and draw into the slide's .pfig-body.
import { figures as diagramFigures } from "./primer/diagrams.js";
import { figures as depthFigures } from "./primer/depth.js";
import { figures as censusFigures } from "./primer/census.js";
import { figures as hkFigures } from "./primer/hk.js";
import { figures as tabsFigures } from "./primer/tabs.js";

const FIGURES = new Map(Object.entries({ ...diagramFigures, ...depthFigures, ...censusFigures, ...hkFigures, ...tabsFigures }));

export function mount(root) {
  const figures = new Map();
  async function start(figure) {
    const state = { visible: true };
    figures.set(figure, state);
    const body = figure.querySelector(".pfig-body");
    const name = figure.dataset.fig;
    body.textContent = "Loading…";
    try {
      const render = FIGURES.get(name);
      if (!render) throw new Error(`Unknown figure: ${name}`);
      state.renderer = await render(figure, body);
      if (state.visible) state.renderer.draw();
    } catch (error) {
      console.error(`Primer figure ${name}:`, error);
      body.textContent = "This figure could not be loaded.";
    }
  }

  const observer = new IntersectionObserver(entries => {
    for (const { target, isIntersecting } of entries) {
      const state = figures.get(target);
      if (!state) {
        if (isIntersecting) start(target);
        continue;
      }
      state.visible = isIntersecting;
      if (isIntersecting) state.renderer?.draw();
      else state.renderer?.pause?.();
    }
  });
  for (const figure of root.querySelectorAll("figure.pfig[data-fig]:has(.pfig-body)")) observer.observe(figure);

  // Derive the active slide from the rail's deep links so new slides only require markup.
  const slides = [...root.querySelectorAll('.p-rail a[href^="#primer/"]')].map(link => ({
    link, slide: document.getElementById(link.hash.slice("#primer/".length)),
  })).filter(({ slide }) => root.contains(slide));
  let railFrame = 0;
  function updateRail() {
    if (railFrame) return;
    railFrame = requestAnimationFrame(() => {
      railFrame = 0;
      if (!root.getClientRects().length) return;
      let current = slides[0];
      for (const item of slides) {
        if (item.slide.getBoundingClientRect().top > innerHeight / 2) break;
        current = item;
      }
      for (const item of slides) {
        if (item === current) item.link.setAttribute("aria-current", "step");
        else item.link.removeAttribute("aria-current");
      }
    });
  }
  addEventListener("scroll", updateRail, { passive: true });
  updateRail();

  // a new width redraws every started figure, offscreen ones too, so none keeps a layout wider than the page
  let drawFrame = 0, drawnWidth = 0;
  function redraw() {
    if (drawFrame) return;
    drawFrame = requestAnimationFrame(() => {
      drawFrame = 0;
      const width = root.clientWidth, all = width !== drawnWidth;
      drawnWidth = width;
      for (const { renderer, visible } of figures.values()) if (visible || all) renderer?.draw();
      updateRail();
    });
  }
  new ResizeObserver(redraw).observe(root);
  addEventListener("resize", redraw);
  addEventListener("themechange", redraw);
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", redraw);
  new MutationObserver(redraw).observe(document.documentElement, { attributeFilter: ["data-theme"] });
}
