# Review 1 of SPEC_DEPTH_PROCRUSTES.md v1 (GPT-6.2 Sol, plan-reviewer, 2026-11-29)

Verdict: needs revision. The core fit judged faithful to DepthEmbedding (one orthogonal map over all matched
layers, reflections allowed, no chaining of the joint modes); identity depth matching and raw coordinates judged
defensible. Findings and what was done:

1. **[P1] Bind the fit audit to the exact depth pack the viewer uses.** A fit checked against the raw units could be
   published beside a different depth pack whose coordinates it no longer matches (a sign flip leaves overlaps
   intact but makes R wrong). *Done:* the fit pack's `meta.json` records the sha256 of `site_depth/meta.json`; the
   audit decodes the pack's 8-bit set coordinates, applies R as the browser does and compares with the fit, checks
   row order, and records the depth-pack hash; `site/build_site.py procrustes_problems` refuses a mismatch in
   either; `exp1/test_procrustes_depth.py` has the negative test.
2. **[P1] The free shuffle alone overstates agreement; add the same-token-id reference.** On `rand` (t*, k = 16)
   the reviewer measured 0.588 matched, 1.999 free, 0.587 with a within-id shuffle that moves only about 19% of
   tokens. *Done:* both references, the same draws and halves across strengths, k and directions; movable and moved
   shares reported; pages warn where under half of the tokens move.
3. **[P2] "Held out" overstates what was held out.** *Done:* labelled "held out from the fit" everywhere, with the
   note that both embeddings were built from every token and halves share texts.
4. **[P2] Keep reference-axis warnings for bands inside the first k.** *Done:* the rotated plot shows the reference
   model's mode flags, and the axes hint says both plots use the reference's axes.

Corrections to section 1 (taken): DepthEmbedding defaults to side by side with the overlay optional; X1's split
comes from the seed-0 generator after its permutation draws and also reports a held-out cosine. The departure from
the per-site normalised default is stated (the tab says the fit uses coordinates as drawn).

## Re-checks (same reviewer, 2026-11-29)

- Re-check 1: findings 2 to 4 resolved. One remaining P1: an aggregate residual is not a coordinate check, and the
  gate's top-level file listing could miss a nested file. *Done:* the fit audit also requires the depth pack's own
  passing audit with that exact `meta.json` and an exact re-encoding of the set coordinates (both models, both
  strengths, modes 1 to 16); the gate compares recursive paths and hashes and checks the published facts copy;
  negative test added.
- Re-check 2: "Approved for execution, not yet for release ... No material objection remains; release still
  requires the independent fit audit to pass."
