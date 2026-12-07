"""Entry H1 ("Layer states", SPEC_HANKEL.md): chart payloads and sentence checks, from the copied layer-states pack.

run_hankel(hk, out) reads OUT/hk/charts.json and hk/facts.json (written by exp1/pack_hankel.py; nothing is recomputed)
and writes out/h1-layer-states.json (the live figures' payloads, under the keys the entry's data-src names) and
out/h1-layer-states.facts.json (the counts and words the sentence checks fix). The sentences are written for the full
run; a pilot pack fails the first check (build the pilot without H1 by leaving out --hankel). Each qualitative sentence of
content/experiments/h1-layer-states.html has a check here: if a rebuild with other data no longer supports it, the
build fails and names the sentence, so the text is revised rather than left wrong.
"""
from __future__ import annotations

import json
from pathlib import Path

from xlib import Out

ID = "h1-layer-states"


class ClaimError(ValueError):
    pass


def claim(ok, what):
    if not ok:
        raise ClaimError(f"H1: the entry says {what}, and the data no longer show it; revise content/experiments/{ID}.html")


# The pack's chart labels use the study's working vocabulary. The entry's prose uses plainer words, so the labels are
# reworded here to match it (wording only: no value, series or order changes). Substring rules apply to every label
# string; exact rules only to a table's column label. Every rule must match something, so a stale rule fails the build.
RELABEL = (
    ("hollow: cuts through near-equal modes (not interpreted)", "hollow: not read (mode-cutoff rule)"),
    ("flagged: cuts through near-equal modes", "not read (mode-cutoff rule)"),
    ("flagged: not interpreted", "not read"),
    ("the two checkpoints, same prefixes", "the two models, same prefixes"),
    ("documents permuted: ", "re-pairings: "),
    ("documents re-paired: ", "re-pairings: "),
    ("rows shuffled freely", "prefixes shuffled freely"),
    ("documents permuted, largest", "largest re-pairing"),
    ("block's write (output − input)", "what the block adds (output − input)"),
    ("share of the write that differs between prefixes", "share of what the block adds that differs between prefixes"),
    ("other document, same cuts", "other document, same two lengths"),
    ("Prefixes with the same cut", "Prefixes of the same length"),
    ("tokens between the two cuts", "tokens between the two prefix lengths"),
    ("share of the variation between cuts", "share of the variation between prefix lengths"),
    ("probes of each bank", "probes of each set"),
    ("The two probe banks", "The two probe sets"),
    ("bank A's kernel against bank B's", "set A's comparison table against set B's"),
    ("two banks", "two probe sets"),
    ("alignment of the whole kernels", "alignment of the whole comparison tables"),
    ("origin at the average prefix", "measured from the average prefix"),
    ("average origin", "from the average prefix"),
    ("separator origin", "from the empty prefix"),
    ("primary (any of the three origins)", "main table (any of the three reference points)"),
    ("origin: separator-only state", "from the empty prefix"),
    ("origin: zero write", "from zero added (output = input)"),
    ("origin: raw output", "from the raw output"),
    ("Of the change from the separator-only state", "Of the change from the empty prefix"),
    ("separator-only state", "empty prefix"),
    ("its random-weights twin", "its random-weights version"),
    ("no structure", "random grouping"),
    ("block's output", "end-of-prefix output"),
)
RELABEL_COLUMN = {"checkpoint": "model", "kernel": "compared on", "origin": "measured from"}
LABEL_KEYS = {"title", "sub", "name", "xlabel", "ylabel", "zlabel", "label", "hollowLabel", "hollowText", "markLabel", "text", "small"}


def relabel(obj, used, key=None, column=False):
    """A copy of a chart payload with its label strings reworded by RELABEL; `used` collects the rules that matched.
    The exact rules apply only to a table's column labels (columns[*].label)."""
    if isinstance(obj, dict):
        if key == "extra":   # a heatmap cell's tooltip lines: {label: value}
            lines = {relabel(k, used, "name"): v for k, v in obj.items()}
            if len(lines) != len(obj):
                raise ClaimError(f"H1: two tooltip lines of a chart cell were reworded to the same label: {sorted(obj)}")
            return lines
        return {k: relabel(v, used, k, column=key == "columns") for k, v in obj.items()}
    if isinstance(obj, list):
        return [relabel(v, used, key, column) for v in obj]
    if not isinstance(obj, str) or key not in LABEL_KEYS:
        return obj
    if column and key == "label" and obj in RELABEL_COLUMN:
        used.add(obj)
        return RELABEL_COLUMN[obj]
    for old, new in RELABEL:
        if old in obj:
            used.add(old)
            obj = obj.replace(old, new)
    return obj


DEPTHS = ("0", "¼", "½", "¾", "last")
# one colour grammar in every figure of the entry that sets trained beside random weights: hue for the weights; the
# comparison quantity (the end-of-prefix output) in grey. Colours are roles of js/live.js.
SERIES_COLOUR = {"answer table, trained": "far", "answer table, random weights": "near", "answer table (this study)": "far",
                 "end-of-prefix output, trained": "mute", "end-of-prefix output, random weights": "mute"}


def recolour(obj):
    for p in obj.get("panels", []) if isinstance(obj, dict) else []:
        for x in p.get("series", []) if isinstance(p, dict) else []:
            if x.get("name") in SERIES_COLOUR:
                x["color"] = SERIES_COLOUR[x["name"]]
    return obj


def key_charts(charts):
    """The entry's three lead figures: one quantity each, trained beside random weights, a panel per model. Every value
    is taken from a chart of the pack (spectra_table, m7_document, m3b); nothing is computed here but the regrouping."""
    def pair(trained, random):
        return [dict(name="trained", short="trained", color="far", values=trained),
                dict(name="random weights", short="random", color="near", marker="diamond", values=random or [None] * len(DEPTHS))]

    def base(**kw):
        return dict(categories=["first", *DEPTHS[1:]], cols=3, mobile_stack=True, interval=False, connect=True, dodge=7, direct=True, r=5,
                    xname="depth ", xlabel="depth of the block in its model", **kw)

    def sub(random):
        return None if random else "random-weights run excluded"

    # modes holding 90% of the variation, measured from the average prefix (spectra_table, fourth column)
    table = charts["spectra_table"]
    labels = [c["label"] + "|" + c.get("sub", "") for c in table["columns"]]
    col = labels.index("modes for 90%|from the average prefix")
    counts = {}
    for row in table["rows"]:
        name, block = row["cells"][0]["text"], row["cells"][1]["text"]
        depth = block[block.index("(") + 1:block.index(")")]
        counts.setdefault(name, {})[depth] = int(row["cells"][col]["text"].replace(",", ""))
    models = [n for n in counts if not n.endswith(", random weights")]
    panels = []
    for m in models:
        rnd = counts.get(m + ", random weights")
        claim(set(counts[m]) == set(DEPTHS) and (rnd is None or set(rnd) == set(DEPTHS)), "the five depths of every model in the table of mode counts")
        panels.append(dict(title=m, sub=sub(rnd), series=pair([counts[m][d] for d in DEPTHS], rnd and [rnd[d] for d in DEPTHS])))
    out = {"key_modes": base(panels=panels, yscale="log", yrange=[10, 1600], yticks=[10, 30, 100, 300, 1000], fmt="int",
                             ylabel="modes for 90%")}

    # share of the variation between documents, answer table (m7_document, its first two series)
    src = charts["m7_document"]
    panels = []
    for p in src["panels"]:
        by = {x["name"]: x["values"] for x in p["series"]}
        rnd = by["answer table, random weights"]
        rnd = rnd if any(v is not None for v in rnd) else None
        panels.append(dict(title=p["title"], sub=sub(rnd), series=pair(by["answer table, trained"], rnd),
                           refline=dict(y=p["refline"]["y"], label=p["sub"].split(" · ")[0].replace("line: ", ""), above=True, align="end")))
    claim([p["title"] for p in panels] == models and src["categories"] == list(DEPTHS), "the models and depths of the document-share figure")
    out["key_docshare"] = base(panels=panels, yrange=[0, 1], fmt="pct", ylabel="share between documents")

    # share of the variation between prefixes that depends on the probe (m3b, second panel)
    src = charts["m3b"]
    right = [p for p in src["panels"] if p["title"] == "Of the differences between prefixes"]
    claim(len(right) == 1 and src["categories"] == list(DEPTHS), "the panel of probe dependence between prefixes")
    by = {x["name"]: x["values"] for x in right[0]["series"]}
    panels = [dict(title=m, sub=sub(by.get(m + ", random weights")), series=pair(by[m], by.get(m + ", random weights"))) for m in models]
    out["key_probe"] = base(panels=panels, yrange=[0, 1], fmt="pct", ylabel="share that depends on the probe")
    return out


def run_hankel(hk: Path, out: Path):
    hk = Path(hk)
    charts = json.loads((hk / "charts.json").read_text(encoding="utf-8"))
    F = json.loads((hk / "facts.json").read_text(encoding="utf-8"))
    v = lambda name: F[name]["value"]
    o = Out(ID, out)
    used = set()
    shown = {key: recolour(relabel(obj, used)) for key, obj in charts.items()}
    for key, obj in {**shown, **key_charts(shown)}.items():
        o.chart(key, obj)
    stale = [r for r in [old for old, _ in RELABEL] + list(RELABEL_COLUMN) if r not in used]
    if stale:
        raise ClaimError(f"H1: chart label rules that match nothing in charts.json: {stale}")
    weights = sorted({k.rsplit("_", 1)[1] for k in charts if k.startswith("m6grid_")})
    o.fact("random_present", "yes" if "init" in weights else "no", source="charts.json m6grid_*")
    n = lambda name: v(name) if v(name) is not None else float("nan")
    claim(v("stage") == "full", "what the full run found (this pack is the pilot; the entry is written for the full run only)")
    # scope: random weights for Pythia and OLMo; the one exclusion is random-weights Mamba
    claim(v("random.models") == f"{v('model.pythia')} and {v('model.olmo')}" and v("random.blocks") == 10,
          "that the random-weights comparison covers Pythia and OLMo, ten blocks")
    claim(v("excluded.n") == 1 and "excluded.mamba_init.blocks_failed" in F and v("excluded.mamba_init.n_failed") >= 1,
          "that random-weights Mamba is the one excluded unit, with the blocks that failed")
    claim("e" in v("excluded.mamba_init.R.worst") and float(v("excluded.mamba_init.R.worst")) > float(v("excluded.mamba_init.R.limit"))
          and float(v("excluded.mamba_init.W.worst")) > float(v("excluded.mamba_init.W.limit")),
          "that the excluded unit's output and write errors exceed their limits")
    claim(float(v("excluded.mamba_init.shift.largest")) < 1e-5, "that the excluded unit's next-step check passed with a small error")
    # the answer: documents far above the unstructured level and above the output; random weights higher; length near its level
    claim(n("m7.document.D_dot.min") > 3 * v("m7.document.unstructured"),
          "that every trained block's answer table separates documents far above the unstructured level")
    claim(v("m7.doc_above_out") == v("blocks_trained"), "that the answer table separates documents more than the block's output in every trained block")
    claim(v("m7.doc_random_above_trained") == v("random.blocks"),
          "that random weights separate documents more than the trained block in every block where both were run")
    claim(n("m7r.document.D_dot.min") > 3 * v("m7.document.unstructured"), "that random weights also separate documents far above the unstructured level")
    claim(n("m7.cut.D_dot.max") <= 3 * v("m7.cut.unstructured") and n("m7.cut.D_dot.min") >= v("m7.cut.unstructured") / 3,
          "that length separates prefixes about as much as no structure would (within a factor of three of that level)")
    claim(n("m7.cut.first.min") > v("m7.cut.unstructured") and v("m7.cut.last_below") == 3 and n("m7.cut.last.max") < v("m7.cut.unstructured"),
          "that the cut share is above its unstructured level in each model's first block and below it in each model's last")
    claim(v("m7.cut.first_over_unstructured") <= 3, "that the cut share is at most about three times its unstructured level")
    # 1. directions: many in trained, fewer in random weights at every matched block; far fewer after the first block
    claim(v("m1r.trained_more") == v("random.blocks"), "that trained blocks need more modes for 90% than random weights in every matched block")
    claim(n("m1r.after_first.random.max") * 2 < n("m1r.after_first.trained.min"),
          "that after the first block random weights need far fewer modes than trained (less than half the fewest trained)")
    claim(abs(v("m1r.first.olmo.trained") - v("m1r.first.olmo.random")) <= 0.1 * v("m1r.first.olmo.trained"),
          "that in OLMo's first block trained and random weights need about as many modes (within 10%)")
    claim(n("m1.average.modes_90.min") >= 10, "that trained blocks need tens to hundreds of modes for 90%")
    claim(n("m1.given.common.min") >= 0.25, "that with the separator origin a large share lies along one common direction in every trained block")
    claim(v("sens.same_average") == v("sens.blocks"), "that the three origins give the same count of modes at the average origin in every block")
    claim(n("sens.eq.ratio.min") >= 0.75 and n("sens.eq.ratio.max") <= 1.34 and n("sens.cos.ratio.min") >= 0.75 and n("sens.cos.ratio.max") <= 1.34,
          "that probe-equalising and cosine change the count of modes by modest factors (shown as ranges)")
    claim(n("sens.common.R.min") >= n("m1.given.common.min"), "that the raw-output origin puts at least as much along the common direction")
    claim(v("checks.g2_locality_cuts") == "1" and v("checks.g2_n_cuts") == 4 and v("checks.g3_cases") < v("checks.g3_eligible"),
          "that the checks are samples and one whole-model sample (cut 1) fell on the extra locality cuts")
    # 2. the write
    claim(v("m2.below_1pct") == 2 and v("m2.below_1pct_where") == f"{v('model.pythia')} block 11; {v('model.mamba')} block 23",
          "that under 1% of the write depends on the prefix in exactly the last blocks of Pythia and Mamba")
    claim(n("m2.share.max") > 0.5, "that in some block more than half of the write depends on the prefix")
    # 3. locality (case study)
    claim(v("m4.within_above_other") == v("m4.comparisons"), "that in every trained comparison the same document is the more alike")
    claim(v("m4r.within_above_other") == v("m4r.comparisons"), "that with random weights the same document is also the more alike in every comparison")
    claim(v("m4r.above_trained") >= 0.9 * v("m4r.comparisons") and v("m4r.above_trained") < v("m4r.comparisons") + 1,
          "that the random-weights answers mostly (at least 90% of comparisons) change more slowly along the text than trained")
    claim(n("m4.within_1.min") >= 0.6, "that prefixes one token apart are very similar")
    # 4. probes
    claim(v("m3b.trained_half") >= 0.75 * v("blocks_trained"), "that in most trained blocks half or more of the differences depend on the probe")
    claim(v("m3b.trained_above_random") == v("random.blocks"), "that the probe matters less with random weights in every matched block")
    claim(n("m3b.random.pythia.max") < 0.1, "that in random-weights Pythia the differences between prefixes hardly depend on the probe")
    claim(n("m3.first8.unflagged.min") < n("m3.unflagged.min"), "that with the first 8 probes the readable bank overlaps are lower")
    claim(v("m3r.where") == v("model.pythia"), "that the readable random-weights bank comparisons are all Pythia's")
    claim(n("m3r.unflagged.min") >= 0.999, "that readable random-weights bank overlaps are essentially 1")
    claim(v("m3.unflagged.n") == 0 or n("m3.unflagged.min") >= 0.7, "that where readable the two probe banks give similar spaces (trained)")
    claim(v("m3r.unflagged.n") == 0 or n("m3r.unflagged.min") >= 0.99, "that where readable the random-weights banks agree almost exactly")
    claim(v("m3.flagged") > v("m3.total") / 2, "that most bank comparisons are flagged")
    # 5. views
    claim(n("m5.distcorr.max") < 0.4, "that in trained weights distances in the answer table barely follow the output's")
    claim(n("m5.random.olmo.distcorr.min") > 0.8 and n("m5.random.pythia.distcorr.max") < 0.4,
          "that with random weights OLMo's distances follow the output's closely and Pythia's do not")
    claim(v("m5.flagged") >= 0.75 * v("blocks_trained"), "that the overlap with the output is flagged in most trained blocks and not read")
    # 6. cross-model, matched depth and every block pair: readable trained agreement above the re-pairing; random pair too
    claim(v("m6s.TT.average.unflagged") > 0 and v("m6s.TT.average.above_max") == v("m6s.TT.average.unflagged"),
          "that every readable trained-pair comparison at matched depth (average origin) lies above the largest re-pairing")
    claim(v("m6s.TT.average.unflagged") < v("m6s.TT.average.cells") / 2, "that most trained-pair comparisons cannot be read")
    claim(v("m6s.RR.average.unflagged") == 0, "that none of the random pair's comparisons at the average origin can be read")
    claim(v("m6s.RR.given.unflagged") == 2 and v("m6s.RR.given.above_max") == 2,
          "that the random pair has two readable comparisons at the separator origin, both above the largest re-pairing")
    claim(v("m6s.TR.average.above_max") < v("m6s.TR.average.unflagged"), "that trained-random pairs lie above the re-pairing less often than all")
    claim(v("m6g.RR.above_max") >= 0.75 * v("m6g.RR.unflagged") and v("m6g.TT.above_max") >= 0.9 * v("m6g.TT.unflagged"),
          "that over every pair of blocks, readable random-pair and trained-pair comparisons mostly lie above the re-pairing")
    claim(n("m6.null_mean.min") > 3 * n("m6.row_shuffle.max"), "that the re-pairings stay far above freely shuffled prefixes")
    claim(v("m6s.RR.given.readable_list").count(" against ") == v("m6s.RR.given.unflagged"), "the list of the random pair's readable comparisons")
    claim(n("m6.cut_average.min") >= 0.5 and v("m6.cut_average.n") >= 0.75 * v("m6.cut_average.cells")
          and v("m6.cut_average.pairs_unreadable") == 0 and n("m6.cut_average.pair_min") >= 0.5,
          "that the average paths through the cuts are alike in every pair")
    claim(v("documents") > 5 and v("null_exhaustive") == "no", "that the document null is 1,000 random re-pairings, not a listing")
    # M8 (SPEC_HANKEL section 10, post hoc): whole kernels, no cutoff
    claim("m8.draws" in F and v("m8.draws") == v("null_draws") and v("m8.modes") == 128,
          "that the whole-kernel comparisons use 1,000 re-pairings of the same kind as the earlier comparison and a 128-mode Procrustes null")
    # question 4: the two banks
    claim(n("m8.bank.trained.min") > 0.5 and v("m8.bank.trained_lowest_where") == f"{v('model.olmo')} block 0"
          and n("m8.bank.trained_second") > n("m8.bank.trained.min"), "that the banks' lowest whole-kernel alignment (trained) is OLMo's block 0")
    claim(n("m8.bank.random.min") >= 0.995, "that with random weights the two banks' whole kernels align almost exactly")
    # question 5: the answer table against the output
    claim(v("m8.olmo_middle.blocks") == "4, 8 and 12" and n("m8.out.olmo_middle.max") < 0.05,
          "that trained OLMo's answer table and output align near zero in its blocks 4, 8 and 12")
    claim(n("m8.out.random.olmo.min") > n("m8.out.random.pythia.max"),
          "that with random weights OLMo's answer table aligns with its output more than Pythia's (the order of the distance correlations)")
    claim(n("m5.random.olmo.distcorr.min") > n("m5.random.pythia.distcorr.max"), "the same order for the distance correlations")
    # question 6: answer table, matched depth
    claim(v("m8.D.TT.cells") == 15 and v("m8.D.TT.above") == v("m8.D.TT.cells"),
          "that every trained pair at every matched depth lies above its largest re-pairing (whole kernels)")
    claim(v("m8.D.RR.cells") == 5 and v("m8.D.RR.above") == v("m8.D.RR.cells"),
          "that the random-weights pair also lies above its largest re-pairing at every depth, so the agreement cannot be credited to training")
    claim(v("m8.D.RR.models") == f"random-weights {v('model.pythia')} and random-weights {v('model.olmo')}", "which models form the random pair")
    claim(n("m8.D.RR.null_mean.min") > 0.4 and n("m8.D.TT.null_mean.max") > 0.4 and n("m8.D.TT.null_mean.min") < n("m8.D.RR.null_mean.max"),
          "that the re-pairings can already align highly, and that the random pair's re-pairings align highly")
    claim(v("m8.D.TR.first.above") == v("m8.D.TR.first.cells") == 6 and v("m8.D.TR.after.above") < v("m8.D.TR.after.cells") / 2
          and n("m8.D.TR.after.excess.max") < n("m8.D.TT.excess.min") and abs(n("m8.D.TR.after.gap.min")) < n("m8.D.TT.excess.min")
          and n("m8.D.TR.after.excess.max") < n("m8.D.TR.first.excess.min"),
          "that a trained and a random-weights model clearly exceed the re-pairings only in the first block (after it: fewer than half, "
          "and within less than the smallest trained-pair excess either way)")
    claim(v("m8.D.same.pythia_olmo.depths") == 5 and v("m8.D.same.pythia_olmo.random_higher") == 5
          and v("m8.D.same.pythia_olmo.trained_further") == 5,
          "that for Pythia with OLMo the random pair aligns higher at every depth but the trained pair is further above its re-pairings at every depth")
    claim(v("m8.D.TT.procrustes_above") == v("m8.D.TT.cells") and v("m8.D.RR.procrustes_above") == v("m8.D.RR.cells")
          and v("m8.D.TR.procrustes_above") < v("m8.D.TR.cells"),
          "that the leading-mode Procrustes cosine agrees with the alignment for trained pairs and the random pair")
    claim(v("m8.D.TR.procrustes_above") != v("m8.D.TR.above"),
          "that for trained with random the leading-mode Procrustes cosine and the alignment give different counts")
    # question 6: the output view, an observation
    claim(v("m8.out_x.olmo_mid_others.cells") == 9 and n("m8.out_x.olmo_mid_others.max") < 0.05,
          "that trained OLMo's middle blocks align near zero with the other three units in the output view")
    claim(v("m8.out_x.olmo_mid_others.names") == f"random-weights {v('model.pythia')}, trained {v('model.mamba')} and random-weights {v('model.olmo')}",
          "which units trained OLMo's middle blocks align near zero with")
    claim(v("m8.out_x.olmo_pythia.equal_2dp") == 3 and n("m8.out_x.olmo_pythia.null_mean.max") < 0.1 and n("m8.out_x.olmo_pythia.obs.min") > 0.4,
          "that trained OLMo with trained Pythia (output view, middle depths) equals its largest re-pairing to two decimals, far above the re-pairing average")
    claim(v("m8.out_x.olmo_pythia.reach").count(" and ") == 1 and all(int(x) < 10 for x in v("m8.out_x.olmo_pythia.reach").replace(" and ", ", ").split(", ")),
          "that only a few re-pairings reach the observed value at those depths")
    claim(v("m8.out.TT.above") < v("m8.out.TT.cells") and v("m8.out.TT.procrustes_above") == v("m8.out.TT.cells") and v("m8.out.RR.above") == v("m8.out.RR.cells"),
          "the output view's counts (alignment not above at some trained-pair depths; Procrustes on the leading modes above at all)")
    # spend
    claim(v("spend.total") <= v("spend.cap") and v("spend.pilot.idle_calls") >= 1, "the spend sentence (within the cap; an idle first pilot attempt)")
    o.write()
