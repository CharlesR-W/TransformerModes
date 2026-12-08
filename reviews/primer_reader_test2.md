# Reader test 2: the Primer as a newcomer

Reader: Claude Opus 5.5 (test sub-agent), 2026-12-07, about 16:50–17:10 PST. I used only the page at
http://127.0.0.1:8850/#primer in headless Chrome at 1440×900, plus a phone-width check (390×844) of the hero and
step 1. I pressed Play, pointed at dots, switched the memory buttons in step 3, opened all six footnotes and followed
every hand-over link. Screenshots are in `/data/tmp/TransformerModes-primer-work/shots_reader2/`.

**Server outages.** The server stopped answering twice: from about 16:55 to 17:03 (connection refused; it was still
down after the first 5-minute wait and back after about 3 more minutes), and again from about 17:07. The first
outage hit my first click to the Depth embedding tab: blank controls, and I landed at the bottom of the page. I
repeated that click after the server came back and it worked. The second outage hit the Experiments entries, so their
lead charts showed "Chart not drawn: Failed to fetch". The console shows `ERR_CONNECTION_REFUSED`, so I count that
as the server, not the page. **I never saw the Experiments lead charts.**

Answers marked **(guess)** are my inferences, not things the page showed me.

---

## 1. The constructions, in my words

The page builds three constructions. All three use the same input: the activation vectors a language model computes
at every layer for every position of some texts. Slide 1 shows this as a schematic: a column of vectors per token,
with a cloud of points at each layer.

**Depth embedding (step 2, slides 3–5).**
- *In:* a set of token positions (for example 256 from each of 8 texts), with their vectors at all 17 layers.
- *Computed:* At each layer, each token is linked to its nearest neighbours by angle. The toy horseshoe (slide 3)
  makes this clear: the smoothest functions on that graph become coordinates, and a bent strip unrolls into a
  U-shape that keeps its order. Then each token is tied to itself at the next layer (slide 4 sketch), and a single
  eigenproblem is solved over all layers together. Result: each "mode" is one function of token and layer.
- *Out:* coordinates for every token at every layer. Each token traces a path through the layers.
- *Comparing models (slide 5):* take the space spanned by the first 16 modes in each model, then measure their
  overlap between 0 and 1. To get a baseline, pair the tokens differently between the two models and see how much
  the overlap falls.

**Neighbour census (step 3, slides 6–7).**
- *In:* the layer-8 vectors of all 57,344 tokens, with one average removed and scaled to length 1.
- *Computed:* for each token, its 64 most similar tokens, sorted into three bins: another text, the same text far
  away, or the same text within 64 tokens. An optional "memory" compares two tokens' recent pasts lag by lag, with
  weights that fade.
- *Out:* no map. Each token in the text is coloured by its mix of bins, and there is a share bar for all tokens.

**Layer states (step 4, slides 8–10).**
- *In:* prefixes (openings of documents, 8–512 tokens long), one block of the model, and 128 "probe" inputs taken
  from other documents.
- *Computed:* each probe is placed after each prefix, the block is run once, and its output is recorded. Subtract
  each probe's mean answer, then take a prefix × prefix table of dot products averaged over probes. Its leading
  eigenvectors give the coordinates.
- *Out:* a map where each dot is a prefix. One document's growing prefixes can be joined into a trail. There is
  also a count of how many modes hold 90% of the variation, for trained versus freshly sampled weights.

## 2. What one mark means

- **First figure (hero):** one dot is one token occurrence (256 tokens from each of 8 texts) at the layer chosen
  with the slider. Its position is its mode 1 and mode 2 coordinates in that model's map. Its colour is the text it
  came from, for the reader only. The ring is one chosen token, shown in both maps, and the black line is its path
  from layer 0 (open square). In the right panel, OLMo-1B's map has been rotated onto Pythia-1b's axes.
- **Slide 1:** the orange dot is one position (the token "sat") at one layer.
- **Slide 3 (toy):** a dot is one of 81 points on a bent strip. Colour is the value of φ1 or φ2.
- **Slide 4 (five panels):** the same as the hero, at layers 0/4/8/12/16 for Pythia-1b only.
- **Slide 5 (overlap chart):** each row is a set of tokens used to build a pair of maps. The square is the overlap
  when tokens are paired at random (about 0). The diamond is the overlap when each token is paired with a random
  other occurrence of the same word piece (mean of 20). The dot is the overlap when each token is paired with
  itself. The x axis runs from 0 to 1.
- **Slides 6–7 (census):** a coloured word is one token. Its colour mixes where its 64 nearest tokens are. Each
  little square in the "ONE TOKEN" grid is one of those 64 neighbours.
- **Slide 8 (made-up example):** a row of the table is one prefix, a cell is the block's answer to one probe, and a
  dot in the small map is a prefix.
- **Slide 9:** a dot is one prefix (24 documents × 64 lengths) at Pythia-160m's block 6. Colour is the prefix
  length, and the line is one document's prefixes from short to long.
- **Slide 10:** a point is one (model, block, weights) combination. Left: the number of modes needed for 90% of the
  variation. Right: the share of variation that lies between documents.

## 3. Why each step is needed, and how strong the results are

**Why each step (as the page argues it):**
- *Neighbour graph instead of distances (slide 3):* the page says "who is near whom" can be trusted more than raw
  distances in many dimensions. (guess) Without the graph, a curved cloud would come out folded or squashed. The toy
  shows the graph keeps the strip's order.
- *Solving all layers at once (slide 4):* if each layer is solved separately, the axes don't line up, because signs
  are arbitrary and near-tied modes swap. You could not follow a token through the layers.
- *Comparing spans and re-pairing (slide 5):* mode-by-mode comparison would be broken by sign flips and mixing. The
  re-pairing gives a baseline, so a high overlap isn't taken at face value.
- *Counting before mapping (slide 6):* you need to know where neighbours sit before you build a map with memory. If
  most of them are next door, a memory-based map would just be a map of position. Slide 7 bears this out.
- *Lag-weighted memory (slide 7):* a way to let the past count. Its finding is that hand-set long memory mostly
  finds nearby tokens, and this motivates step 4.
- *Probes (step 4):* "Instead of choosing how the past should count, ask the block." The model decides what about
  the past matters, rather than a hand-set weight.
- *Random weights (slide 10):* a reference showing which structure comes from training and which comes from the
  architecture alone.

**Presented as strong (or at least clean):**
- The hero's three arms (code, maths, prose) in both models. The figure shows this clearly, but it comes with no
  number.
- A token's neighbours come from its own text: 59%, against about 3% by chance.
- Memory makes neighbours local: 51% within 64 tokens at memory 64, against 9% with random vectors per token id.
  The second number is in a footnote.
- After the first block, trained weights need 94–749 modes, while random weights need 22–32.

**Presented as weak, negative or uncertain:**
- Cross-model agreement (slide 5): overlap is 0.62–0.72, but the word-piece re-pairing keeps 25–52% of tokens in
  place, so the page says it "cannot say how much of the agreement word identity explains". The map also "depends
  strongly on which tokens it is built from".
- The hero's rotation is "weak in 1 of 16 directions". The footnote gives a held-out residual of 0.48, on a scale
  where 0 means identical and 2 means random.
- In slide 10, why random weights behave as they do "is not known". There is one random sample, and the Mamba
  random-weights run failed a check.
- Memory at "whole past": the footnote says the formula alone already gives 34%.
- Everything is exploratory, with one run per model. The three techniques use different models and "nothing yet
  combines them". Stage B has not been run.

**How I could tell:** the FINDING boxes use hedged wording ("cannot say", "not known", "one random sample"). There
are "weak" chips, † and ‡ marks on rows, "A TOY / A SKETCH / MADE-UP EXAMPLE" badges, and closing lines saying
"Everything here is exploratory" and "Three techniques, not one". The strong results have no such hedges and a
chance baseline beside them. The page does not say in one place which result it rates most strongly.

## 4. The hand-over to the other tabs

- **Depth embedding** ("Open Depth embedding in this view"): I arrived on the tab with the hero's view: both models,
  layer 16, OLMo-1B matched onto Pythia-1b, set d08. The page was scrolled about 360 px, so the site header was
  hidden. That was a minor surprise, but the map was visible at once.
  - *A dot:* one token at one layer, as promised.
  - *What matched:* the arrangement matched the hero. The FIT badge and "weak fit (1 of 16 directions)" also
    matched.
  - *What didn't:* the colours are different. In the hero the arm to the right was red (maths); here it is green and
    red, and the upper arm is orange-red and purple. The primer warned that the tab colours texts by id (c00–c07).
    Even so, I could not tell which arm is code and which is maths without hovering.
  - *Unexplained:* each model's title shows its own t* (12.7 versus 23.1), which the primer did not prepare me for.
    The first attempt during the outage failed (see top).
- **Viewer** ("Open Viewer in this view" / "open the passage of step 3"): I arrived scrolled to the same Wikipedia
  passage, with "Neumann" selected, Pythia-1b, layer 8, memory none.
  - *A coloured word:* one token, coloured by where its 64 neighbours sit. Its counts (3 / 28 / 33) and similarities
    (0.355 …) match the primer.
  - *Different legend:* the Viewer's legend is a triangle and the bar uses grey for "other texts", while the primer
    used white. The tab also adds next-token predictions and underlines for memory weight, which the primer did not
    show. It was sensible; no hunting needed.
- **Layer states** ("Open Layer states in this view"): I arrived at the controls with trained weights, average
  prefix, colour by cut position, depth ½.
  - *A dot:* one prefix, and hovering rings it in the other plots.
  - *Different layout:* the primer's slide 9 put trained and random side by side for Pythia-160m. The tab instead
    shows three models side by side (Pythia-160m, Mamba-130m, OLMo-1B) with trained weights only, and PATH set to
    "none", so no document trail is drawn. The Pythia-160m panel looks like slide 9's trained panel.
  - *Verdict:* sensible, but it did not reproduce the slide-9 picture I expected. I had to find the
    Weights toggle myself.
- **Experiments D1 / E1–E3 / H1:** each link landed at the top of the right entry.
  - D1 "Depth embedding of tokens" opens with a dense grey "Tested:" paragraph and then a long prose block.
  - E1's bold headline (59% / 62%, 51% / 57%, 9%, 34%) matches the primer.
  - H1's headline (22–32 versus 94–749 modes) matches slide 10, and its 3-panel diagram is the same as slide 8's.
  - The lead charts did not draw because of the server outage, so I can't say what a mark is in them.
- **Method:** landed at the top. It opens with a plain summary (Stage A is this site; Stage B is designed but not
  run) and a list of contents. Sensible.

## 5. Where I guessed, got lost, or wanted less text

**Where I got lost or guessed:**
- **Steps versus slides.** There are 4 steps plus "Finally", spread over 11 slides. The hero cards link "step 2"
  and "slide 5", and footnote 6 says "Slide 10". I had to work out that the counter "5 / 11" is the slide number.
- **Block numbering changes in step 4.** Before step 4, "layer ℓ = after block ℓ, blocks 1–16". In step 4, blocks
  are counted from 0, so "OLMo-1B's block 8 … is its ninth block" and "block 6 of 0–11". It is explained, but I had
  to reread it.
- **Slide 4's remark** "Early layers sit near the centre … That is not the vectors' length: they are compared by
  angle." I couldn't see from the figure why the modes are small early on. (guess) The eigenvectors put little
  weight on early layers.
- **Slide 5** was the hardest. I needed the caption to know the square, diamond and dot are three pairings. I also
  needed it for "expected to leave 39% of tokens paired with themselves" and the † and ‡ marks. I still don't know
  what overlap value would count as "good".
- **Slide 8's** sentence "Another origin … keeps every distance between prefixes but changes K's eigenvalues and the
  axes" went past me.
- **The hero chip** "weak in 1 of 16 directions" shows nothing on hover. Its meaning is only in footnote 4 and on the
  Depth tab.
- **The hero card** "Drawn together by a fit … (slide 5)": slide 5 is about overlap, not the fit. The fit is
  explained only in slide 5's footnote.
- **Census legend colours:** the primer uses white for "other texts" and the Viewer uses grey. Minor.

**Slides with more text than I wanted:**
- Slide 2: three tall cards, each with points / what is done / what you see, in small type. It was useful as a map,
  but long.
- Slide 5: chart, long caption, and footnotes.
- Slide 8: three panels, each with a paragraph.
- Slide 11: four numbered callouts per tab, plus "labels you will see".

**Figures I could not read without the text:**
- slide 5 (overlap chart)
- slide 8 (answer table and K)
- slide 10 left (n90 needs the formula and the "most modes possible" line)
- slide 4's two-term operator sketch: I understood the drawing, but not the formula.

**Figures that worked on their own:**
- the hero (with Play)
- slide 1
- slide 3 (horseshoe), the best figure on the page
- the census passage with its memory buttons
- slide 9 (trained blob versus random radial streaks)

**One-minute takeaways:**
1. From activations alone, with no labels, two different models lay tokens out in the same three arms: code, maths
   and prose.
2. What "near" means matters a great deal. Neighbours mostly come from a token's own text (59% versus 3% by chance),
   long hand-set memory makes them mostly local, and trained blocks spread their answers over far more directions
   than random ones (94–749 versus 22–32 modes).

The hero makes the first easy to find. The second is spread across FINDING boxes in slides 6, 7 and 10, with no
summary of findings at the top or the end. The page's closing lines summarise its caveats, not its results.

**Phone width (390 px):** the hero, the legend, both maps stacked, and slide 1's schematic all fit with no sideways
scroll. I did not check the later slides at phone width.
