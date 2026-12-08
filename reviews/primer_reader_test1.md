# Reader test 1: Primer (http://127.0.0.1:8850/#primer)

Read on 2026-12-07 as a newcomer, at 1440×900 and 390×844, in headless Chrome. I pressed Play, pointed at dots, opened every footnote and followed each tab link. I did not open the source code. Screenshots are in `/data/tmp/TransformerModes-primer-work/shots_reader/`. **[guess]** marks an answer I inferred rather than read off the page.

**Incident:** partway through, the server on :8850 refused connections for more than 2 minutes (`ERR_CONNECTION_REFUSED` on `js/depth.js`, `viewer.js`, `hankel.js`). I did not stop it. While it was down, the tab links opened at the bottom of empty pages that said "loading…". Once it came back, I repeated the hand-over and report that second run below.

## 1. The constructions, in my own words

**The common starting point (slide 1).** A model reads a text. After every block, each token position has a vector of 2,048 numbers; layer 0 is the embedding. Each technique uses only those vectors, compared by dot products, with no labels and nothing trained.

**A. Depth embedding (slides 3–5, hero)**
- **In:** a fixed set of tokens (for example 256 from each of 8 texts, 2,048 in all) and their vectors at all 17 layers of one model.
- **Computed:** within each layer, each token is linked to its nearest neighbours by angle (15, says a footnote). The graph is balanced into a random walk. Each token is also tied to itself at the next layer by a "thread" of strength τ. One eigenproblem over all layers gives the smoothest patterns ("modes"): numbers that change little across links and from layer to layer.
- **Out:** each token gets a few coordinates at every layer, on axes shared by all layers, so a token is a path through depth. To compare two models, the page measures whether their first 16 modes span the same space ("overlap", from 0 to 1). The hero also uses one fitted rotation to draw OLMo on Pythia's axes.

**B. Neighbour census (slides 6–7)**
- **In:** the layer-8 vector of every token in 32 texts (57,344 tokens). One average is removed and each vector is scaled to length 1.
- **Computed:** for each token, its 64 most similar tokens, sorted into three bins: another text, the same text more than 64 tokens away, or the same text within 64 tokens. "Memory" replaces the one-token comparison with a lag-by-lag comparison of the two pasts, with weights that fade (aˢ, a = 1 − 1/m).
- **Out:** counts, shown as colours on the text. No map is built.

**C. Layer states (slides 8–10)**
- **In:** prefixes (the openings of documents, cut at 64 lengths from 8 to 512 tokens), one block of a model, and 128 "probes". A probe is a recorded input to that same block, taken from other documents.
- **Computed:** each probe is placed after each prefix and the block is run once. Its output at the probe's position is the "answer". Each answer has the average prefix's answer subtracted. Two prefixes are compared by the dot product of their answers, averaged over probes, which gives the table K. K's leading eigenvectors give each prefix coordinates.
- **Out:** a map in which a dot is a prefix. Also n₉₀, the number of modes needed to hold 90% of K's variation, and the share of variation that lies between documents. Both are measured for trained and for freshly sampled random weights.

## 2. What one mark means

- **Hero:** one dot is one token, in one of 8 texts, at the layer the slider shows. Its colour is its text: two blues are code, orange and red are maths, and the rest are prose. Its position is modes 1 and 2 of that model's depth embedding. The ring is one chosen token; the line is its path from layer 0 (the open square). The right panel is OLMo-1B rotated onto Pythia's axes. This was clear.
- **Slide 3 (toy):** one dot is a point on a horseshoe-shaped strip. Its colour is the value of φ₁ or φ₂; the right panel plots (φ₁, φ₂). Clear.
- **Slide 4:** in the sketch, a dot is a toy token at one of three layers. In the five real panels, a dot is a Pythia token at layer 0, 4, 8, 12 or 16, on shared axes. Clear.
- **Slide 5:** each row is a set of tokens the maps were built from. The black dot is the overlap when each token is paired with itself. The diamond is the overlap when each token is paired with a random occurrence of the same word piece. The square is the overlap with random pairing. Clear, though it took one read of the notes.
- **Slides 6–7:** a coloured span is one token of the passage. Its colour mixes where its 64 nearest tokens sit. The 64-square grid shows those 64 for one token. A bar shows the average shares over all tokens. Clear.
- **Slide 8 (made-up example):** a row is a prefix and a cell is the answer to one probe. In the small map, a dot is a prefix. Clear.
- **Slide 9:** a dot is a prefix (one of 24 documents × 64 lengths) at Pythia-160m block 6. Its shade is the prefix length. The line joins one document's prefixes. Clear.
- **Slide 10:** a point is one block (first, ¼, ½, ¾, last) of one model, trained or random. The y value is n₉₀ in the left chart and the between-document share in the right. Clear.

## 3. Why each step, and how strong each result is

**Why each step, as the page argues it:**
- *Neighbours rather than distances:* the author trusts "who is near whom" more than distances in high dimension.
- *Solving all layers together:* maps made one layer at a time have arbitrary signs and tied modes that swap, so they share no axes and a token could not be followed through depth.
- *Comparing spans:* single modes are not stable enough to match one by one.
- *Re-pairing as a test:* it shows how much of the overlap needs the exact same occurrence.
- *Census before memory:* it checks what a hand-set memory does to neighbours before building a map with it. The answer is that memory mostly finds "the same passage".
- *Layer states:* instead of choosing by hand how the past counts, it lets the block's answers decide.
- *Random weights:* they show what training changes.

**Presented as strong:**
- The three arms in both models (hero headline).
- Self-pairing gives the most overlap, 0.62–0.72, against about 0 at random.
- Neighbours come from the same text 59% of the time, against about 3% by chance.
- Memory raises the nearby share from 13% to 51%. The footnote adds that random token vectors reach only 9%, so the model, not just the formula, pulls neighbours next door.
- Trained weights need 94–749 modes, random weights 22–32.

**Presented as weak, uncertain or negative:**
- The "weak in 1 of 16 directions" badge on the hero's fitted rotation. Its footnote gives a held-out residual of 0.48 on a scale where random matching gives 2.00.
- The word-piece re-pairing leaves 25–52% of tokens in place, "so it cannot say how much word identity explains".
- "The map depends strongly on which tokens it is built from (entry D1)."
- The "same passage" result is framed as a limitation of hand-set memory.
- For random weights: "why … is not known", there is one random sample, and the sample changes the inputs, the probes and the block all at once.
- The banner says everything is exploratory: one run of each model, and the three techniques use different models and are not combined.

I could tell strength from the FINDING boxes, the badge, and the hedged words "cannot say" and "not known".

## 4. The hand-over to the tabs (repeated after the server came back)

- **Depth embedding** (link on slide 11): lands about 1,500 px down the page, on the Play bar and the two plots. It is set as promised: both models, d08, axes matched, with the same "weak fit (1 of 16 directions)" note. One dot is one token at one layer. But it opens at **layer 0**, where every dot is crowded at the centre, so the first view shows nothing like the hero. I had to press Play to see the arms. The legend names texts **c00–c07** rather than code, maths and prose, so I could not tell which colour is which kind of text without the hero. **[guess]** The colours seem to match the hero's (c00 and c06 code, c01 and c07 maths).
- **Viewer:** lands on the right passage (text 15, Wikipedia), with "Neumann" selected, memory "none" and the card open. One coloured token is one position, coloured by where its 64 neighbours sit. Sensible. The card says 3 / 28 / 33, the same as slide 6. To follow the slide's "step the memory to 64", the Memory buttons are in the sticky bar at the top.
- **Layer states:** lands at the top of the tab, with its own primer folded, trained weights, colour by cut position, and depth ½ (Pythia-160m block 6, as on slide 9). One dot is one prefix; the three models are side by side. Sensible, but the plots begin below the fold.
- **Experiments** ("The measurements, in the Experiments tab") opens the Stage A intro at the top. Its framing is different from the primer's: "similar tokens… memory… Stage B not run". It does not mention three techniques. One card or figure there is about neighbour counts; I did not explore further.
- **Entry D1** (link on slide 5) opens "Depth embedding of tokens, 4 of 5" at the top. It is a dense paragraph, but the right place.
- **Method** opens at the top. It describes only the neighbour and memory study and Stage B, not depth embedding or layer states. A reader coming from "The full construction, on the Method page" might expect all three.

## 5. Where I guessed, got lost, or found too much text

- **Slide 11's "Try first: this link opens…":** "this link" points at nothing obvious in the card. I worked out that the card's title ("Depth embedding →") is the link.
- **Slide 11's tab screenshots** show different settings from the "Try first" links: d32 rather than the hero's d08, and memory 8 rather than none. The Viewer annotation's Neumann counts (26 / 34 / 4) therefore do not match slide 6's (3 / 28 / 33) or slide 7's. This is not wrong, but I had to notice it.
- **Block numbering changes between steps.** Slide 1 numbers blocks 1–16 with layer 0 as the embedding. Steps 4 and 10 number blocks from 0 ("block 6 of 0–11", "OLMo-1B 0–15"). Is OLMo "block 8" in step 4 the same as "layer 8" in steps 2 and 3? **[guess]** It is off by one.
- **Slide 8's footnote title** asks "what does one step ahead measure?", but the slide never uses the phrase "one step ahead". Only the footnote explains it.
- **Slide 10's finding** says "the 8 paired blocks after the first" without saying why the first block is set aside. **[guess]** Random-weight OLMo's first block (about 290 modes) breaks the pattern.
- **Slide 4's last caption** says "these modes weigh the later layers more". I could not see that in the figure, though it does explain why layer 0 is crowded at the centre.
- **Hero at 1440×900:** after pressing Play, the arms appear below the fold. Only the top of the plots is visible next to the slider, so I had to scroll while it played.
- **Hero badge:** "weak in 1 of 16 directions" shows nothing when pointed at, and it is not a link. Its explanation is in slide 5's footnote.
- **Slides with more text than I wanted:**
  - Slide 5's notes under the chart (four lines of daggers and footnote marks).
  - Slide 7, the longest slide: a toy diagram, a formula, a full census panel and the finding.
  - Slide 11: three cards, three annotated screenshots with numbered callouts, a glossary and closing notes. It is close to a second page.
  - Slide 4's formula definitions.
- **Figures I could not read without the text:**
  - Slide 5: the meaning of diamond versus square needs the caption.
  - Slide 8: the made-up example needs its three-panel captions to explain δ and K.
  - Slide 10: "paired blocks" and why OLMo random starts high.
  - Slides 1, 3, 6 and 9 read well from the figure alone.
- **Phone width (390 px):** it reads well and the plots stack. `scrollWidth` is 1,120 against a 390 px viewport: chips and a KaTeX label in the slide-4 sketch extend past the edge (`dg-chip`, `dg-pill` with math, right edge at about 610 px). Body `overflow-x: hidden` hides them, so there is no horizontal scroll, but those labels are probably clipped. I did not see this clipping myself.
