# SPEC_HANKEL v0.3: a past–future (Hankel) response embedding of one layer

Exploratory side study. Status: revised after reviews 1 and 2 (`reviews/hankel_spec_review{1,2}.md`); nothing run. Owner's
go-ahead (2026-11-29): small version first, three models, up to $10–20 on Modal "to play around and find the best
settings". This spec holds itself to **$15**, pilot at most **$2** (raised from $1 on 2026-11-29: the first pilot attempt failed on import before doing any work and keeps its $0.95 reservation in the ledger).

## 1. Question

Treat one layer as a controlled system: input activation `x_t`, memory `m_t` (everything the layer keeps from
`x_0..x_t`: an attention layer's keys and values, or Mamba's recurrent state and convolution buffer), output
`y_t = F(m_{t-1}, x_t)`, update `m_t = T(m_{t-1}, x_t)`.

Two prefixes are *observably the same state at one step* if the layer answers every next input the same way. We
record how a layer answers a fixed bank of imposed next inputs after different prefixes, and embed the prefixes by
those answers. Questions:

1. How many directions account for the change in the layer's one-step response away from its response at the
   separator-only state, by layer and checkpoint, and how many for the variation among ordinary prefixes (the
   spectrum with the origin at the average prefix)? (These are linear dimensions of the sampled response table,
   not the dimension of the memory: directions that cannot affect the very next output are invisible, and a nonlinear readout of a small
   state can give many directions.)
2. Is this geometry stable in the choice of next inputs, and do the three checkpoints arrange the same prefixes
   alike, beyond what shared position in the text explains?
3. Does it differ from the geometry of the layer's current output on the same prefixes?

It replaces Stage A's decaying-context kernel, where the weight of the past was a hand-set decay: here the layer
decides what in the past matters, through its response to next inputs.

## 2. The measured object

Indices: `p` a prefix (a document and a cut `t`: the layer inputs `x_0..x_t`, `x_0` being the model's own
separator token); `a` a probe (one recorded input activation of the same layer, from a different document); `c`
an output channel.

- **Raw table** `R[p,a,:] = F(m_p, a)`: the block's output at the last position when its input sequence is
  `x_0..x_t, a`. Upstream layers are not recomputed; no logits. This is a finite piece of the Hankel table
  `f(ps)`; the cut-shift identity holds on `R`.
- **Origin.** `p0` is the separator alone. `D[p,a,:] = R[p,a,:] − R[p0,a,:]`. The origin is a reference, not a
  row of the kernel. `W[p,a,:] = R[p,a,:] − a` (the block's write) is the alternative origin (zero write).
- **Fact used throughout:** for a fixed probe, `R`, `W` and `D` differ by a vector that is the same for every
  prefix. Under the plain dot product all three give *identical distances between prefixes*; they differ only in
  where zero is, which changes the uncentred spectrum and embedding. So the origin is reported, not hidden: the
  share of `‖H‖²` lying in the common row direction (the average row) is stated for each, and the spectrum is
  also given with the origin at the average prefix as a named sensitivity. The construction itself removes no
  mean.

Population kernel (sample-estimable; probes are a Monte Carlo sample from the declared probe distribution):
`K(p,p') = E_a ⟨D[p,a,:], D[p',a,:]⟩`, estimated by the mean over P probes. With `H` = `D` flattened to
`N × (P·d)`, `K = H Hᵀ / P`; `K = U Λ Uᵀ`; plotted singular values are `√Λ` (those of `H/√P`); the embedding is
`U_r √Λ_r`. Nothing is trained.

**Primary setting, fixed on principle and not chosen by results:** `D`, plain dot product, balanced rows (§3),
one-step probes. **Named sensitivities**, reported beside it: origin `W`; origin at the average prefix;
probe-equalised (each probe's block divided by its root-mean-square norm over rows); cosine (each `(p,a)` block
scaled to unit norm; blocks under a stated numerical floor stay zero and are counted).

**Comparison views on the same rows** (dot product, zero origin): `K_out` from the recorded block output `y_t`
(the literal "empty continuation"), and `K_write` from `y_t − x_t`. They are compared with the primary kernel;
they are not mixed into it. (A trace-weighted mixture is a choice of view weights with nothing in the Hankel
structure to fix it; it is not part of this spec.)

**How `F(m_p, a)` is computed.** The model's block list is replaced by the one block and `[x_0..x_t, a]` is fed
as `inputs_embeds`, in eval mode, `use_cache=False`, no padding, so the library supplies causal mask and rotary
positions (the probe sits at position `t+1`, not its donor position). `x` are the recorded *pre-block* residual
inputs. The block's own return is captured by a forward hook (hidden-state element where the block returns a
tuple), before the backbone's final norm. Probes are run in microbatches. `D` and `W` are formed in float32
before any float16 storage; Gram matrices are accumulated in float64 on the GPU from the float32 values.

What the block is in each checkpoint (transformers 4.57.6, verified in review 1): Pythia-160m, parallel residual
(its MLP sees only the input, so it cancels in `D`); OLMo-1B, sequential (its MLP sees the attention update, so
`D` includes it); Mamba-130m, norm → selective mixer with causal convolution → residual. The same measurement is
applied to all; it does not isolate the same mechanism in each. The origin contrast includes prefix length and
position as well as content.

## 3. Checkpoints, text, rows, probes

- `EleutherAI/pythia-160m` (12 blocks, width 768), `state-spaces/mamba-130m-hf` (24, 768),
  `allenai/OLMo-1B-0724-hf` (16, 2048; the checkpoint Stage A's frozen texts were matched to). Revisions pinned and recorded. Blocks at relative
  depth 0, ¼, ½, ¾, last: Pythia 0,3,6,9,11; Mamba 0,6,12,18,23; OLMo 0,4,8,12,15. Conclusions are about these
  checkpoints; width, scale, training data and block type are confounded.
- Text: the 32 frozen Stage A pool texts (`probe.json`, `kind = "pool"`), separator + first 512 tokens. The run
  asserts that each checkpoint's tokenizer reproduces the frozen *ordinary* ids, and prepends each checkpoint's
  own separator (id 0 for Pythia and Mamba, 50279 for OLMo): the separator's role is matched, not its id.
- **Rows (balanced):** cuts `t = 8, 16, …, 512` in each row document, 64 per document. Every primary kernel uses
  exactly these. **Locality rows** (not in any primary kernel): the first two row documents at every `t = 1..256`, so
  every within-document pair of cuts has a different-document pair at the same two cuts.
- **Probes:** two banks A and B from disjoint sets of documents, none a row document; positions drawn uniformly
  without replacement from `t ∈ [16, 512]` of the bank's documents, seed 20261129; each checkpoint's probe is
  its own block-input activation at that position. The primary kernel pools both banks (equal sizes); each bank
  alone, and its first 8, 16, 32 probes, are kept for M3. Donor documents and distinct token ids per bank are reported.
- **Pilot:** documents 0–3 rows (256 rows), documents 24–27 bank A, 28–31 bank B, 32 probes per bank; trained
  checkpoints only. **Full:** documents 0–23 rows (1,536 rows), same bank documents, 64 probes per bank; trained
  and random-weights. The full run happens only if the pilot's gates pass and its timing fits §8.

## 4. Gates (must pass) and references (no pass mark)

Gates:
- **G1 analytic fixtures (unit tests, CPU).** (a) Linear system `m⁺ = Am + Bx`, `y = Cm + Dx`: the Gram matrix
  equals the analytic `(m_p − m_0)ᵀCᵀC(m_{p'} − m_0)` entry by entry; a state direction with `C = 0` on it is
  invisible at one step and visible with a two-step probe. (b) A bilinear fixture `y = (m·a) v + …` with a known
  probe-by-state interaction, so a harness that returns the same answer for every probe fails.
- **G2 intervention oracle (each checkpoint and block, on the run).** Independently of the one-block replay: run
  the intact model on a prefix plus a dummy token, replace only the last input to the target block by a foreign
  probe with a pre-hook, capture that block's last output. The replay must match it for 6 probes at the
  shortest, middle and longest cut of the first row document and at the origin. Error is the relative Frobenius
  norm `‖replay − oracle‖/‖oracle‖` over those probes; limits, frozen before any checkpoint was run: 1e-4 in `R`,
  2e-3 in `W`, 2e-3 in `D` (the shortest cut is the small-`D` case), and 2e-3 between a batched replay and the
  same probes run one at a time in permuted order. Observed errors are recorded, not only pass or fail.
- **G3 shift identity:** with the true next input `x_{t+1}` as probe, the replay equals the recorded `y_{t+1}`
  (for `t ≤ 511`, on every ~1/12th row): relative error of the write at most 2e-3.
- **G4 storage:** one probe's Gram matrix from `D` re-read from float16 matches float32 to 2e-3 relative.

References:
- **Random-weights twin:** the same Hugging Face configuration initialised with seed 0, same texts. It changes the
  upstream inputs, the probes and the block at once: "trained checkpoint against this seed of its configuration",
  not the effect of training this layer.
- **Document-trajectory null** for cross-checkpoint agreement: in one checkpoint, whole documents are permuted at
  matching cuts (the row for document i, cut t takes document π(i), cut t). This keeps the shared clock and each
  trajectory's internal structure, and asks whether matching the *right* document adds agreement. (Pilot: only 4
  documents, so the null is listed exhaustively and is not a test; full: 1,000 draws.) An unrestricted row
  shuffle is reported only as a labelled arbitrary-pairing reference.

## 5. Measures (descriptive; many layers, ranks and settings, so no selected maximum is tested)

`overlap_r(U, U') = ‖U_rᵀ U'_r‖²_F / r`. If, for either member, `σ_r/σ_{r+1} < 1.05` or `λ_r < 1e-10 λ_1`
(numerical null space), the overlap at r is flagged and not interpreted. Cosine: blocks with norm under 1e-6 of
the median block norm stay zero. Probe-equalised: a probe with zero RMS norm is dropped and counted.

- M1 spectrum; participation ratio `(Σλ)² / Σλ²`; number of modes holding 90% of `Σλ`; ceiling `min(N, P·d)`;
  share of energy in the common row direction.
- M2 between-prefix share of the write: `E_{a,p,p'} ‖W[p,a] − W[p',a]‖² / (2 E_{a,p} ‖W[p,a]‖²)`, p, p'
  independent rows drawn with replacement (so it equals `1 − mean(G_W)/mean(diag G_W)`); in [0, 1]; undefined
  at zero write energy; also within equal-cut groups (text rather than length). Plus the plain ratio
  `‖D‖²/‖W‖²` named "change from the separator relative to the write" (not a share).
- M3 probe stability: `overlap_r` between the kernels of the two document-disjoint banks, r = 4, 8, 16, and
  between their first k probes (`A_k` against `B_k`, k = 8, 16, 32) for convergence.
- M3b probe dependence, two readouts. Of the departure from the separator:
  `1 − Σ_p ‖mean_a D[p,a]‖² / Σ_p mean_a ‖D[p,a]‖²`. Of the differences between prefixes (the one that says
  whether different probes draw different distinctions): the same ratio on `D[p,a] − D[p',a]` over pairs of
  rows. (Stability alone would also be perfect if the answer ignored the probe.)
- M4 locality (two documents, a case study): normalised kernel against offset `|t − t'|`, beside the
  different-document pair at the same two cuts. Zero-norm rows are not normalised. Shown, not corrected.
- M5 view difference: `overlap_r` of the primary kernel with `K_out` and `K_write`, plus the correlation of
  their pairwise distances.
- M6 cross-checkpoint: `overlap_r` for every pair of checkpoints and chosen blocks, against the
  document-trajectory null; and the overlap of the kernels of the 64 per-cut average responses
  (agreement of the average trajectories; a description, not a share explained).

- M7 (added 2026-11-29 after the pilot, before the full run; descriptive): of the variation among prefixes
  (origin at the average prefix), the share between cuts and the share between documents, for the primary kernel
  and the two comparison views, beside the share unstructured rows would give, (groups − 1)/(rows − 1).

## 6. Figures (one sentence each a reader should be able to say)

1. Spectra by block, three checkpoints, trained beside random weights: "n modes hold 90% of the one-step response
   differences here".
2. Between-prefix share by block: "this much of what the block writes depends on which prefix came before".
3. Locality curves: "states a few tokens apart are / are not nearly the same".
4. Probe stability and probe dependence: "the geometry does / does not depend on which next inputs are used".
5. Cross-checkpoint overlap grid against the document null: "the checkpoints do / do not arrange the same
   prefixes alike beyond position".
6. Viewer: the three embeddings side by side, block slider, coloured by document or cut.

## 7. Decisions made on the owner's behalf

- Origin at the separator-only state; alternatives computed and shown, since distances do not depend on it.
- One-block replay through the library rather than key/value-cache surgery (slower, but one code path for all
  architectures, checked by G2).
- Sparse cuts in many documents rather than every position of a few; one dense document measures locality.
- Probes are imposed inputs from other documents, not natural continuations of the prefix.
- Continuations of length one only; longer ones are a later extension.

## 8. Running and spend

One Modal L4 function per (checkpoint, trained or random). Saved per block: Gram matrices; `D` in float16; and,
in float32, what an auditor needs to rebuild every kernel and measure without this code: the per-probe origin
writes `W[p0,a]`, the probe vectors, the recorded block input and output at every row's last position, row and
probe keys, and the oracle sample of G2. Analysis runs from the Gram matrices on the VPS. Replay cost is rows × probes × prefix length per block (about 55 million token
positions per block for the full grid), and Mamba's library scan is slow and memory-heavy, so microbatch size and
time per row are **measured in the pilot** on the longest rows before the full run is sized. Launcher caps: pilot
$2, total $15; it refuses to launch beyond them. Projected: pilot ≈ $0.3; full ≈ $3–6 pending the pilot timing.
Spend recorded in README Status.

Publication: site tab and Experiments entry only after an independent audit by a different model family with a
matching file inventory, per the project rules.

## 9. As run (2026-11-29): departures from the text above

- **G3 covered balanced rows only.** Section 4 says the shift identity is checked "on every ~1/12th row". The code
  took every 12th *balanced* row with `t ≤ 511`: 126 of 1,512 per block in the full run. No locality-only row
  (the extra cuts of the two dense documents) had a G3 check, and the saved files cannot supply one afterwards.
  Locality rows were covered only by G2 at the shortest cut of the first dense document. Found by the independent
  audit; the limits were not changed. M4 (locality) is the only measure that uses those rows.
- **Random-weights Mamba failed G2** in its three deepest blocks (raw output up to 3.85e-4 against 1e-4; write up to
  2.3e-3 against 2e-3) and is excluded from every result. Cause not established.
- **Pilot cap** raised from $1 to $2 after a first attempt that failed on import (section header).
- **Rank ceilings** in the first analysis output were wrong for the single-vector kernels (output, write,
  probe-averaged response: `d` features, not `P·d`) and ignored the one dimension removed by the average origin.
  Corrected in `hankel_analyze.py` and the analysis re-run; no measured value changed.
- **M7** was added after the pilot and before the full run (section 5).

## 10. M8: whole-kernel comparisons (added 2026-11-30, after the full run was seen)

Reason: most top-r overlaps in M3, M5 and M6 are flagged, because the cutoff r falls between near-equal modes. That
is a property of the cutoff, not of the kernels. M8 compares whole kernels, every mode weighted by its eigenvalue,
with no cutoff. It is post hoc: chosen after the results of sections 5 and 6 were known, and labelled so on the
pages. Larger modes get more weight individually in both (alignment weights a shared direction by the product of the
two eigenvalues, the Procrustes cosine by its square root, so many small modes can still add up in the latter); a
high value alone does not show agreement in every direction.

On the balanced rows, origin at the average prefix (kernel `K` centred to `Kc`):
- **Alignment** (linear CKA): `⟨Kc_a, Kc_b⟩ / (‖Kc_a‖ ‖Kc_b‖)`, Frobenius inner product and norm.
- **Procrustes cosine**: `Σ singular values of X_aᵀ X_b / √(tr Kc_a · tr Kc_b)`, with `X = U √Λ` from `Kc = U Λ Uᵀ`.
  It is 1 exactly when one embedding is a rotation or reflection of the other up to one positive overall scale
  (an embedding and twice itself give 1).

Computed for: the two probe banks (per block); the primary kernel against the block's output view (per block); and
every pair of checkpoints at matched relative depth, for the primary kernel and for the output view. Cross-checkpoint
values come with the document-trajectory null of section 4 (1,000 draws, `default_rng(1)`, none the identity):
alignment exactly; the Procrustes cosine on the leading 128 weighted modes of each kernel, normalised by the energy
those modes hold (the share is reported for each kernel: `leading_energy_primary`, `leading_energy_output`), because a full-rank value per draw is too slow here. The null on the leading modes is compared with the observed value on the same leading modes
(`procrustes_leading`), never with the full-rank value. The full-rank
Procrustes cosine is reported without a null. Kernels: pooled primary = mean of the two banks' `D_dot`; output view =
`out`. Code: `hankel_analyze.py kernels` then `whole`.

Numerical convention (recorded at the auditor's request): the output-view Gram matrices are stored in float32, so a
centred kernel can have tiny negative eigenvalues. They are set to zero before `X = U √Λ` is formed, and the trace
in the Procrustes cosine and in the leading-mode energy share is the sum of the remaining non-negative eigenvalues,
not the literal `tr Kc`. The effect is of the order of 1e-8; for example about 4e-8 for Mamba trained against Pythia trained, block 0,
output view, full-rank Procrustes cosine (an example, not a maximum: the audit report gives the largest). Alignment uses `Kc` as stored, with no projection.
