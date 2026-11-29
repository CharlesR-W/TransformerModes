# Review 1 of SPEC_HANKEL v0.1

Reviewer: GPT-6.2 Astra (high effort), read-only, 2026-11-29. Recorded by the coordinating agent from the
reviewer's report (the reviewer session could not write files); condensed, findings and tags as given.

Verdict: revise before the pilot. The core experiment is worth doing.

1. Material. The spectrum is the linear dimension of the sampled response table, not of the memory (invisible
   directions; nonlinear readout of a scalar state gives high rank).
2. Material. R, W, D differ per probe by a row-constant vector: identical pairwise distances under the plain dot
   product, different uncentred spectra. E = y_t − x_t is the current write, not the empty continuation y_t.
   The 50:50 view mixture is a choice, not intrinsic.
3. Material. ‖D‖²/‖W‖² is not a share (cross term; can exceed 1). Use the between-prefix variance share.
4. Minor. Eigenvalues of HHᵀ/P are σ²/P; C1 as written cannot fail usefully (check Gram entries, add an invisible
   direction and a probe-by-state interaction fixture).
5. Fine with conditions. One-block backbone replay is valid in transformers 4.57.6: eval, use_cache=False, no
   padding, pre-block inputs, capture the block's own return (NeoX returns a tuple; OLMo and Mamba tensors).
   Pythia has parallel residuals, OLMo sequential; Mamba block = norm, mixer, residual. Probe sits at t+1.
6. Material. The shift check and batch independence do not certify the intervention; add an independent oracle
   (pre-hook replacing the last input of the block in the intact model); judge W and D, not only R; subtract in
   float32 before float16 storage.
7. Material. Separator ids differ (0 for Pythia and Mamba, 50279 for OLMo); ordinary ids match on all 32 texts
   (checked against public tokenizer files). The manifest kind is "pool".
8. Material. The dense document is 60% of pilot rows; keep it out of primary kernels; origin is a reference.
9. Material. An unrestricted row shuffle credits shared position as agreement; permute whole document
   trajectories at matching cuts.
10. Material. Probes are imposed controls; use document-disjoint banks; stability alone is satisfied by a
    probe-ignoring response, so measure probe dependence.
11. Material. Fix the primary setting (D, dot, balanced rows) instead of selecting by stability.
12. Material for interpretation. A random-weights whole model is a reference, not the effect of training a layer.
13. Material for feasibility. A shared prefix is still recomputed P times: about 55 million token positions per
    block for the full grid; Mamba's library scan needs about 6 GiB per tensor at batch 128 × 514. Measure first.
