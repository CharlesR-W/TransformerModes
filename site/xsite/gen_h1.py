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


def run_hankel(hk: Path, out: Path):
    hk = Path(hk)
    charts = json.loads((hk / "charts.json").read_text(encoding="utf-8"))
    F = json.loads((hk / "facts.json").read_text(encoding="utf-8"))
    v = lambda name: F[name]["value"]
    o = Out(ID, out)
    for key, obj in charts.items():
        o.chart(key, obj)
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
    # spend
    claim(v("spend.total") <= v("spend.cap") and v("spend.pilot.idle_calls") >= 1, "the spend sentence (within the cap; an idle first pilot attempt)")
    o.write()
