# TransformerModes

Spectral pictures of what language models do to text: token positions are the points, a similarity between tokens'
recent pasts makes a graph at every layer, and one operator ties the layers together. Split out of
[CoherentModes](https://github.com/CharlesR-W/CoherentModes) on 2026-11-23; it reuses the through-depth operator of
[DepthEmbedding](https://github.com/CharlesR-W/DepthEmbedding).

**Site:** <https://charlesr-w.github.io/TransformerModes/> (viewer, experiments and method for Stage A). Build it
with `uv run --with numpy python site/build_site.py <fetched data dir>`; a release build refuses unless the
independent audit's report passes and its file inventory matches the data.

## Status

- **Experiment 1, Stage A** (`SPEC.md` v3.2, code in `exp1/`, site in `site/`): the neighbour census on Pythia-1b and
  OLMo-1B over the same 32 Pile texts is complete and passed its independent audit (1,242 checks, 32 full rows
  recomputed from raw activations). The spec went through four rounds of independent review (`reviews/`).
- **Stage B** (independent chunks through depth, with the model's next-token prediction as a second view) is
  designed and reviewed (`SPEC_B.md` v3.3) and its gate code is written and tested, but nothing has been run or
  spent. Work paused here for the owner's review: see `HANDOFF.md`.
- `deprecated/`: the earlier Pythia-160m, Mamba and DINO studies, copied from CoherentModes for reference. Not
  maintained; see `deprecated/README.md`.

### Stage A run log (Modal app and Volume `tm-exp1`, 2026-11-23)

Spend figures are the ledger's estimates from runtimes and published rates, not reconciled against Modal's bill. The
ledger's total is about $10.31. The cap was $8 at approval, raised by the owner to $11 after the timing pilot and to
$13 for the re-run after the audit's finding.

| Stage | Run id | Outcome |
|---|---|---|
| probe | `20261123-190845-ad04be6d` | done: 180,378 documents streamed, 23,350 eligible, 32 pool texts and 4 stitched contexts; token-identity check passed |
| extract | `20261123-192555-9ff86eda` | Pythia done; OLMo failed before any model work (a Hugging Face downloader log file left open on the Volume blocked `volume.reload()` in a reused container) |
| extract | `20261123-193404-7017cd5b` | OLMo done after disabling that downloader; hook equality exact and causal check passed for both models |
| A-pilot | `20261123-200736-7e80ef52` | done: 63 s per census pass on an A100 (the estimate was about 20 s), 5.9 GB peak; one audit row 4.3 s |
| census | `20261123-201624-a982d428` | stopped after 27 minutes: the Modal workspace reached its billing-cycle spend limit and every container was terminated; five of eight groups were saved. The two worker attempts were charged by hand for their elapsed time |
| census | `20261123-225108-bbdc3492` | done: resumed from the saved groups; all four settings groups for both models |
| readout | `20261123-231754-192a4b7e` | failed: a 40-minute limit expired inside the synthetic census (100 runs, about 34 minutes, which the pilot had not timed) |
| readout | `20261124-000059-65414cee` | failed: the worker was restarted 20 minutes in and repeated the synthetic census; the coordinator's 65-minute limit expired first. Charged by hand |
| readout | `20261124-011236-1cc2737b` | done: steps made resumable, synthetic census reduced to the first group (cosine, corpus mean: 25 runs). Selection 7 min, synthetic 10 min, packing 2 min |
| audit | `20261124-013611-6d8af28f` | failed: finished every check, then hit a 30-minute limit while hashing the published files, so no report was written |
| audit | `20261124-021002-ef20273f` | **audit failed**: 8 of 1,242 checks, all `readout.document_contributions`. Cause: an int32 overflow in `readout.Predictions.overlap` zeroed the top-20 prediction overlap for neighbours and controls at pool indices above 42,713 |
| readout | `20261124-033722-05537416` | done: prediction readout recomputed with the one-line fix (int64 keys); concordance scores rose about 1.4x, top-1 rates and the selection unchanged |
| audit | `20261124-034712-f75d9d17` | **audit passed**: 1,242 checks, none failed; inventory of 4,423 published files |

Two things the run taught that are not in the spec: the app's own `fetch` downloads one file at a time and takes
over 25 minutes for the viewer data (use `modal volume get tm-exp1 <dir>` instead, 27 seconds); and the
participation-ratio rows have very flat tails on these activations, so "walk weight" and "the 64 nearest" give very
different pictures of the same graph.

### Depth embedding of tokens (2026-11-26)

DepthEmbedding's construction on tokens, for 11 construction sets in both models, with Nystrom placement of three
fixed panels into every embedding. Spec `SPEC_DEPTH.md` v3.1 (three reviews in `reviews/depth_spec_review*.md`) plus
`SPEC_DEPTH_ADDENDUM.md` (site encoding; solves moved to Modal). Published: the "Depth embedding" tab and
Experiments entry D1.

- Code: `exp1/depth.py`, `depth_dm.py` (pipeline), `depth_inputs.py`, `extract_depth.py`, `modal_depth.py`
  (synthetic sequences), `modal_depth_run.py` (Modal CPU run), `pack_depth.py` (site data), `audit_depth.py`
  (independent audit, own code), `site/xsite/gen_d1.py` (entry D1's numbers).
- Run: extractions 2 L4 units, 86 s and 96 s; 22 units plus `cross` and `controls` on Modal CPU. Estimated spend
  from run time at the recorded rates, never reconciled against Modal's bill: $0.11 + $0.74 = $0.85 (maximum
  approved: $1 and $5). Ledgers on the Volume: `ledger/depth.json`, `ledger/depth_run.json`.
- Data: Volume `tm-exp1`, `acts_depth/` and `depth/`; fetched copy and pack at `/data/tm_depth_modal/` (pack
  `site_depth/`, audit `audit_depth/report.json`: 13,287 required checks, none failed).
- **The local copy `/data/tm_acts/depth_acts/` is corrupt** (zero-filled rows in s1 to s3 and a bad hash for
  OLMo's s0, from downloads made while the VPS was overloaded). The release never used it. Refetch from the
  Volume before any local recomputation; good copies of those 8 files are in
  `/data/tm_depth_modal/audit_depth/acts_fetch/`.
- Release build: `python site/build_site.py <Stage A dir> --depth /data/tm_depth_modal/site_depth
  --depth-release /data/tm_depth_modal`.
- **Procrustes fits between the models** (2026-11-29; `SPEC_DEPTH_PROCRUSTES.md`, review in
  `reviews/depth_procrustes_review*.md`): DepthEmbedding's fit between networks, here between Pythia and OLMo: one
  orthogonal rotation of one model's first k modes onto the other's, the same at every layer, fitted on the set's
  own tokens; a readout that changes no embedding. Code `exp1/procrustes_depth.py` (`compute` writes
  `/data/tm_depth_modal/procrustes.json`, `pack` writes `site_procrustes/`), audit `exp1/audit_procrustes.py`
  (report `/data/tm_depth_modal/audit_procrustes/report.json`). In the tab: "Match axes" with both models shown, and
  the fit's chart (residual by layer, held out from the fit, same-id and free references, placed panels). The
  release build picks up `site_procrustes/` beside `--depth` and refuses unless its audit passed and is paired
  with that depth pack. No Modal spend; computed locally from the release (about 3 minutes). Independent audit
  (GPT-6.2 Sol, own code) passed 2026-11-29: 51 check groups over 66 fits, none failed; published the same day.
  Building the site needs the Stage A data, now at `/data/tmp/var-tmp-archive-2026-11-28/tm_release`.
- Known gaps: one sample of each set (no variation across fresh samples measured); the within-id permutation
  reference leaves many tokens matched to their own occurrence (the "uninformative" flag only catches a movable
  share under 10%); standalone per-layer curves carry no near-tie flags; the final D1 text was not re-read by the
  reviewer of its draft; unspecified conventions the auditor had to infer are listed in its report.

### Layer states: past–future response of one block (site part, 2026-11-29)

The study is specified in `SPEC_HANKEL.md` (measurement `exp1/hankel.py`, runner `exp1/hankel_modal.py`, measures
`exp1/hankel_analyze.py`). Its site part: `exp1/pack_hankel.py` packs an analysis directory (results.json,
embeddings.npz, `<unit>.npz`) and the probe's token strings into site data (`meta.json`, `emb/<unit>.bin`,
`charts.json`, `facts.json`); `site/hankel_tab.html` + `js/hankel.js` + `css/hankel.css` are the "Layer states" tab
(the three checkpoints' embeddings of the same prefixes side by side, block slider by relative depth);
`site/content/experiments/h1-layer-states.html` + `xsite/gen_h1.py` are entry H1 (figures from `charts.json`, every
qualitative sentence checked against the facts at build time). Tests: `exp1/test_pack_hankel.py`.

```bash
OPENBLAS_NUM_THREADS=3 uv run --with numpy python exp1/pack_hankel.py <analysis dir> /data/tm_acts/probe/probe.json <pack dir>
TMPDIR=/data/tmp uv run --with numpy python site/build_site.py /data/tmp/var-tmp-archive-2026-11-28/tm_release --dev \
  --depth /data/tm_depth_modal/site_depth --hankel <pack dir> --out <out dir>
```

A release build refuses the study unless the pack is the complete full run made from the current code and spec and
an independent audit (`<pack dir>/../audit_hankel/report.json`, check groups in `build_site.HK_AUDIT_GROUPS`) passed
with matching sources and inventory; a `--dev` build marks the tab and entry "unaudited". Not audited or published yet.

## Later (owner's list)

- **A retrieval-style baseline.** Embed the same contexts with a sentence-embedding model (SentenceTransformers or
  the embedding model behind a vector database) and run the same graph construction on those vectors, as an outside
  reference for what a similarity between contexts usually means.
- **Hankel / predictive-state construction.** Compare each token's history by what it predicts about the future, in
  the manner of Golowich, Liu and Shetty, *Sequences of Logits Reveal the Low Rank Structure of Language Models*
  (the "lingen" paper): the extended logit matrix of histories against continuations.
