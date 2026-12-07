// Primer figures: schematics and the toy (network, fork, toy-graph, stack, lags, probe, tabs).
// Each renderer is `async (figure, body) => ({ draw, pause? })`: build the DOM inside `body` once, and make `draw()`
// lay it out for the current size and theme (it is called again on resize, theme change and when scrolled back into view).
export const figures = {};
