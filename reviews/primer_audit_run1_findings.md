# Audit run 1 (GPT-6.2 Astra): failing checks, observations, limits

## Failing checks

- **page_numbers / census.single_round_similarity**: 100 of 2580 interactive similarity labels differ from a single rounding of source 1−distance to the displayed decimal places (gen_primer_census.py:139; census.js:201). memory none, text 15, position 1230, rank 1: 0.575399518 should display 0.58, displays 0.57
memory none, text 15, position 1242, rank 2: 0.394649327 should display 0.39, displays 0.40
memory none, text 15, position 1243, rank 2: 0.444646776 should display 0.44, displays 0.45
memory none, text 15, position 1245, rank 1: 0.774791047 should display 0.77, displays 0.78
memory none, text 15, position 1245, rank 4: 0.754955217 should display 0.75, displays 0.76
memory none, text 15, position 1248, rank 4: 0.605106294 should display 0.61, displays 0.60
memory none, text 15, position 1249, rank 4: 0.605106294 should display 0.61, displays 0.60
memory none, text 15, position 1251, rank 3: 0.534519076 should display 0.53, displays 0 …(list continues in report.json)

- **facts / census.chance_denominator_description**: gen_primer_census.py:198, chance.own source: analysis/geometry/pythia/cosine_C.json (d/ figures/e1) input site08, mask none, 1 − chance_origin[0]: share of a token's neighbours in its own text if they were drawn at random from all 57,344 tokens. Each query has exactly 57,343 eligible candidates in the 57,344-token pool (SPEC.md §§4–5).

- **page_numbers / depth.overlap.populations**: site/content/primer.html, slide 5 finding: D1 own includes the stable random-token set, sameid covers the nine stable document sets, fixed covers ten document sets including doc00. The endpoints happen to agree. Use population-specific Primer facts or explain all three populations.

- **page_numbers / depth.overlap.fixed_interpretation**: site/content/primer.html, slide 5 finding: matches can include the original occurrence. The fixed fraction is an expectation, independent of the sampled permutations.

- **page_numbers / depth.js.expected_fixed.428**: site/js/primer/depth.js:428: name the theoretical expectation. d08 expectation 39.404%; observed mean over the actual 20 draws 39.519%.

- **page_numbers / depth.js.expected_fixed.443**: site/js/primer/depth.js:443: name the theoretical expectation. d08 expectation 39.404%; observed mean over the actual 20 draws 39.519%.

- **page_numbers / depth.js.expected_fixed.444**: site/js/primer/depth.js:444: name the theoretical expectation. d08 expectation 39.404%; observed mean over the actual 20 draws 39.519%.

- **page_numbers / hk.scope.finite_bank**: site/content/primer.html:279: Only the finite imposed probe bank was measured, not arbitrary future inputs.

- **page_numbers / hk.scope.row_document_scope**: site/content/primer.html:392: 24 counts prefix documents only. Eight disjoint documents also supply the probes (SPEC_HANKEL §3).

- **page_numbers / hk.scope.rank_ceiling**: site/js/primer/hk.js:273: 1,535 is the rank upper bound, not a measured mode count; n90 can be at most 1,382 for a nonnegative spectrum.

- **page_numbers / memory.passage_scope**: site/content/primer.html:252–255. Nearby is a distance of ≤64 positions. At memories 2 and 8 only 16.5% and 26.0% are nearby; 50.8% at memory 64. Qualify the conclusion.

- **page_numbers / depth.held_out_fit_identity**: site/content/primer.html:211–215. The displayed rotation uses all 2,048 tokens. The held-out residual evaluates two different half-sample fits; each is scored on the other half (SPEC_DEPTH_PROCRUSTES.md:49–55).

- **page_numbers / lags.rounding_disclosure**: site/js/primer/diagrams.js:470,494–501. At memory 64 the lag-one weight is 63/64 = 0.984375; its label reads 0.98. The computation is exact at this lag, the displayed weights are rounded.

- **page_numbers / probe.average_prefix**: site/js/primer/diagrams.js:535. The subtracted vector is the mean of the individual responses to this probe. There is no run following an average prefix.

- **page_numbers / census.similarity_definition**: site/js/primer/census.js:64. The no-memory score is the cosine of the angle. With memory it is the normalized inner product of weighted histories.

- **page_numbers / census.chance_sampling_scope**: site/js/primer/census.js:139. The uniform null draws from all OTHER eligible tokens, not all tokens. This difference disappears when displayed as a whole percent.

- **page_numbers / census.highlight_scope**: site/js/primer/census.js:112,190–195. Only the first eight identities are shipped for marking; counts cover 64 and four snippets are shown.


## Observations (not failures)

- **depth.rest_selection**: site/xsite/gen_primer_depth.py:37–40 calls layer 16 widest without specifying a width or a population. Peak layers (Pythia, OLMo), farthest pair of category centroids: [16, 14]; mean pair distance: [15, 16]. Selected token's between-model distance is at percentile 63.7 within its text at the final layer.

- **depth.fixed_share_definition**: Analytical E[fixed fraction] = #distinct IDs/N (one fixed point per ID group in expectation); empirical means from the actual 20 deterministic draws: doc00=0.339155, doc01=0.243454, doc02=0.428872, doc04=0.353737, pairA=0.360059, pairB=0.447852, d04=0.453223, d08=0.395190, d16=0.456030, d32=0.515723, rand=0.902734

- **depth.selection_conventions**: site/xsite/gen_primer_depth.py:32–50 selects d08, t*, Pythia axes 1–2, a 16-mode fit, layer 16, stills 0/4/8/12/16, and c01 position 1297 after looking at renders. These are illustrative choices. Lines 188–190 share one signed-int16 scale across both models, then bound each axis by its decoded extrema. Line 210 uses 14 opening tokens; lines 224–229 take six tokens either side of a one-based position. site/js/primer/depth.js:56–60 linearly interpolates between measured layers; lines 113–115 scale axes independently in screen pixels. Coloured texts follow the Primer's subset palette, despite the source comment at site/js/primer/depth.js:74–75 describing the Depth tab's different colour ordering.

- **depth.overlap_label_scope**: site/xsite/gen_primer_depth.py:43 and :303 differ: unmapped natural subsets receive the generic label 'natural' in overlap.json, including FreeLaw, ArXiv, HackerNews, StackExchange and Wikipedia (en). site/js/primer/depth.js:419 displays kinds only in the one- and two-text rows, which have mapped labels. Lines 415–416 draw 11 sets including the flagged and synthetic rows; overlap.sets_shown = 9 at site/xsite/gen_primer_depth.py:340–341 counts the unflagged document sets, a narrower population.

- **hk.presentation_conventions**: site/xsite/gen_primer_hk.py:23–39 selects Pythia block 6, average origin, leading two modes, and scales each to 32767. The formatter called two significant figures actually shows one decimal below 10% and whole percentages above. Lines 75–77 use 0.002 relative tolerance for the squared norms and 0.001 times maximum column norm for centering; the checks here instead use the quantization step. exp1/hankel_analyze.py:177 orients eigenvectors by column sum; a centered mode has zero sum in exact arithmetic. Absolute sign and cross-panel direction are arbitrary. site/js/primer/hk.js:41,49,75 selects document zero and scales the two panels separately.


## Limits

- Stage A release retains the top eight neighbour identities and counts over 64; original activations and full distance rows were not rerun.

- The local Hankel analysis releases 64 relative singular values and the full trace. Crossings beyond the saved spectrum and full-kernel document shares are verified against the recorded release measurements, not recomputed from raw responses.

- The screenshot files are verified against the six static exports. Their control states and numeric labels were independently checked. The original capture pixels cannot be derived from the arrays.

- The citation metadata was checked against the supplied project citation sheet offline. The bibliography was not independently retrieved.
