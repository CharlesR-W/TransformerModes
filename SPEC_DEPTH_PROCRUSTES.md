# Procrustes fits for the Depth embedding tab: spec v1 (2026-11-29)

Owner's request: "for the depth-embedding already present, please add the Procrustes fits as in the original
DepthEmbedding." This adds a readout to the release of `SPEC_DEPTH.md` v3.1 (+ `SPEC_DEPTH_ADDENDUM.md`). It changes
no embedding, no unit, no published byte of the audited depth pack, and nothing in `SPEC_DEPTH.md` (whose hash the
units record). Every quantity here is a **fit**, a readout of finished embeddings; pages call it a fit.

## 1. What DepthEmbedding does (read from its code)

- **Between networks, in the viewer** (`site/js/embedding.js` `recompute`, `polar`; `site/content/method.html`
  "Comparing networks"): each non-reference network gets one orthogonal K x K matrix `R` onto the reference
  network, the polar factor `U V'` of `M = sum_a X_B(a)' X_ref(a)` summed over all matched sites `a` and all probe
  images. Rotation and reflection, no scaling, no shift; the same `R` at every depth. `X(a)` is the site's (images
  x K) mode coordinates, raw or divided by the site's Frobenius norm (a viewer option; default per site). Shown:
  the relative residual `sum |X_B R - X_ref|^2 / sum |X_ref|^2` overall (plot caption) and per reference site (a
  chart), a "weak fit" mark when `sigma_min / sigma_max` of `M` is under 0.05, a switch to turn the rotation off,
  and, as an option (side by side is the default), all networks overlaid in the reference's coordinates. Depth is matched first (fractional depth or DTW),
  because the networks have different numbers of sites.
- **Held out, in its X1 experiment** (`xp/stage_compare.py` `site_share`): the same orthogonal fit on raw
  coordinates of a random half of the probe (a seed-0 generator, after its two permutation draws), scored per site
  on the other half as `1 - sum |a - b R|^2 / sum |a|^2` (and as a cosine), beside free and within-class
  permutation nulls.
- **Along depth, for per-site baselines only**: per-site PCA and UMAP coordinates chained by Procrustes, each site
  onto the already rotated previous one; and a "shape-aligned" k-means readout (`spacetime.aligned_rows`). The
  through-depth modes themselves are never chained: a mode is one function over all sites.

## 2. What is built here

Models `A` = Pythia-1b, `B` = OLMo-1B (the viewer can swap which one is the reference). For each construction set
`S` (11), strength `t` (`t*`, `t*/16`) and `k` in {8, 16, 64}:

- `X_A, X_B`: shape (17, N, k), the first `k` modes of the release's float32 coordinates (`units/<model>/<S>/<t>/
  modes.npy`), cast to float64, the set's own tokens in manifest order (the same token occurrences in both
  models). Raw coordinates, as DepthEmbedding's held-out statistic uses (its viewer's per-site division is not
  offered: this tab shows raw coordinates, and per-layer division inflates layers where a mode is nearly absent).
  No centring: every mode has mean zero at every layer over the set's tokens by construction.
- **Depth matching** is the identity: both models have 17 layers, where DepthEmbedding's fractional depth is the
  identity. DTW is not offered.
- **The fit:** `M = sum_l X_B,l' X_A,l` (k x k), SVD `M = U diag(s) V'`, `R = U V'`: the orthogonal matrix that
  minimises `sum_l |X_B,l R - X_A,l|^2`. Reflections allowed, as in DepthEmbedding. Pythia onto OLMo is `R'`.
- **Reported, all from float64 of the release:**
  - in-sample residual, stacked and per layer, normalised by either model (`.../ sum|X_A|^2` when Pythia is the
    reference, `.../ sum|X_B|^2` when OLMo is). Because each mode has unit norm over all entries and the modes are
    orthonormal, `s` are the cosines of the principal angles between the two k-mode spaces stacked over layers,
    and the stacked residual equals `2 - 2 mean(s)`: 0 = identical coordinates, 2 = unrelated, at most 4. (The
    published stacked overlap is `mean(s^2)` of the same `s`; the audit checks both identities.)
  - `s` itself, `s_min / s_max`, and DepthEmbedding's "weak fit" mark (`s_min / s_max < 0.05`), with the number of
    directions whose cosine is under 0.05 of the largest (their part of `R` is set by small numbers).
  - **held out from the rotation fit** (only from the fit: both embeddings were built from every token, and the two
    halves share texts and neighbouring positions; pages use this wording), DepthEmbedding's X1 protocol made two-fold: the set's N tokens split at random into halves
    (`default_rng(20261130).permutation(N)`, first `N // 2` = half 1, sorted); `R` fitted on one half (all layers),
    residual on the other, both ways; reported per layer and stacked as the two-fold total
    `(sum of both held-out numerators) / (sum of both denominators)`.
  - **two references** for the held-out residual, as X1 and the existing overlap charts have (one permutation of
    OLMo's token rows for all layers, the same two-fold protocol and halves; mean, minimum, maximum over 20 draws;
    the same draws for both strengths, every `k` and both reference directions within a set):
    (a) **same token id**: occurrences permuted within token id (`default_rng(20261132)`; for each id in ascending
    order with more than one occurrence, its rows in ascending order get `rng.permutation`), with the share of
    tokens that can move (id occurs more than once) and the mean share actually moved; pages warn where under half
    of the tokens move, since most matches are then kept; (b) **free**: rows permuted freely
    (`default_rng(20261131).permutation(N)` per draw).
  - **placed tokens:** the in-sample `R` applied unchanged to each panel's placed coordinates (`panels/<kind>.npz`),
    residual stacked and per layer for each panel and cohort (cohorts as in `rows.json`). Tokens of the "in set"
    cohort are construction tokens inside the fit and are labelled so. Unavailable, never recomputed with other
    modes, where any of the first `k` modes is withheld (condition number above 1e8) in either model.
  - **flags:** `cuts_band` when the `k` cutoff cuts a near-tied band in either model at this strength (the
    release's `cuts_band[k]`); then the fitted `R` is not stable and every page says so. A band wholly inside the
    first `k` does not affect the fitted space or its residual, but the reference's individual axes inside it are
    still not individually meaningful: the rotated plot shows the reference model's axis flags, not its own.
- `k = 64` is computed and charted; the viewer rotates with `k` = 8 or 16 only (it carries 16 modes).

Not reproduced, with the reason: chaining along depth (DepthEmbedding uses it only for per-site baselines, which
this tab has none of; the through-depth modes are never chained there either); the k-means shape-aligned readout
(no k-means here); DTW (equal depths); the per-site normalised fit (above).

## 3. Site, viewer, audit

- **Release file** `procrustes.json` in the release root (`/data/tm_depth_modal/`), written by
  `exp1/procrustes_depth.py compute`, with its inputs' hashes (each unit file checked against its `done.json`).
- **Site pack** `site_procrustes/` (`procrustes_depth.py pack`): `procrustes.json` (compact records and `R` for
  k = 8, 16 at full float64 precision), `facts.json` (every number the pages quote), `meta.json` (inventory with
  sha256, and the sha256 of the depth pack's `meta.json` the fit is paired with). The audited `site_depth/` pack is
  untouched. A release build refuses unless the depth pack it publishes is that paired pack.
- **Viewer** (both models side by side): "Match axes" = OLMo rotated onto Pythia (default, as DepthEmbedding's
  rotation is on by default) / Pythia rotated onto OLMo / off; fit on the first 8 or 16 modes. The rotated plot is
  badged "fit", uses the reference plot's axis limits, takes axes from the first `k`, labels its axes as the
  reference's mode axes with the reference's flags, says that the fit uses raw coordinates, and states the fit's residual (in sample and held out) and flags in its caption. Its
  overlays are rotated with the same `R`. The browser applies `R` to the 8-bit site coordinates, so drawn
  positions carry the site encoding's error; every number shown comes from the float64 fit. Below, a chart of the
  residual by layer (in sample, held out, random-matching reference) and the placed-token residuals.
- **Audit** by a different model family, own code, numpy only, from the release float32 modes, panel files,
  manifest and unit facts: every number in `procrustes.json` and `site_procrustes/` (tolerance `1e-9 + 1e-6
  |value|`), `R` orthogonal and optimal, the two identities above, splits and draws re-derived from the seeds,
  flags, and the sha256 inventory of `site_procrustes/`; and that the fit matches the paired depth pack: the pack's
  rows equal the manifest's, and `R` applied to the pack's decoded 8-bit set coordinates reproduces the fit's
  residual to within the encoding's error; the depth pack's own audit (`audit_depth/report.json`) passed and its
  inventory holds that exact `meta.json`; and re-encoding the release's float32 set coordinates (both models, both
  strengths, modes 1 to 16) by the pack's rule reproduces the pack's set bytes and scales exactly, so row order and
  signs are those the fit used. The report records both packs' `meta.json` hashes. A release build
  refuses unless that audit passed, its inventory matches the published fit files, and its recorded depth-pack
  hash is the published depth pack's.
