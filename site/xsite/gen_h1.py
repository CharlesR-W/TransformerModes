"""Entry H1 ("Layer states", SPEC_HANKEL.md): chart payloads and sentence checks, from the copied layer-states pack.

run_hankel(hk, out) reads OUT/hk/charts.json and hk/facts.json (written by exp1/pack_hankel.py; nothing is recomputed)
and writes out/h1-layer-states.json (the live figures' payloads, under the keys the entry's data-src names) and
out/h1-layer-states.facts.json (the counts and words the sentence checks fix). Each qualitative sentence of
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
    # the answer: documents are separated well above the unstructured level, cuts not
    claim(v("m7.document.D_dot.min") > 3 * v("m7.document.unstructured"),
          "that every block's answer table separates documents well above the unstructured level")
    claim(v("m7.cut.D_dot.max") <= 1.1 * v("m7.cut.unstructured"),
          "that prefix length separates prefixes no more than about what unstructured prefixes would (largest share at most 1.1 times that level)")
    claim(v("m7.doc_above_out") >= 0.75 * v("blocks_trained"),
          "that in most blocks the answer table separates documents more than the block's output does")
    # spectra: not concentrated in a handful of modes once the origin is the average prefix
    claim(v("m1.average.modes_90.min") >= 10, "that with the origin at the average prefix no block needs fewer than about ten modes for 90%")
    claim(v("m1.given.common.min") >= 0.25, "that with the separator origin a large share lies along one common direction in every block")
    # views: a different arrangement from the block's output
    claim(v("m5.distcorr.max") < 0.8 and (v("m5.overlap_unflagged.n") == 0 or v("m5.overlap_unflagged.max") < 0.7),
          "that the answer table arranges prefixes differently from the block's own output")
    # locality: same-document prefixes are more alike than other-document prefixes at the same cuts
    claim(v("m4.within_above_other") >= 0.9 * v("m4.comparisons"),
          "that prefixes of the same document are nearly always more alike than prefixes of another document at the same cuts")
    claim(v("m4.within_1.min") >= 0.6, "that prefixes one token apart are very similar")
    # probes: stability of unflagged comparisons, and probe dependence present
    claim(v("m3.unflagged.n") == 0 or v("m3.unflagged.min") >= 0.7, "that where the comparison is readable the two probe banks give similar spaces")
    claim(v("m3b.differences.max") >= 0.3, "that in some blocks a large share of the differences between prefixes depends on the probe")
    # cross-checkpoint: "not established" (many flags, too few documents, or not above the re-paired maximum)
    claim(v("m6.flagged") >= v("m6.cells") / 3 or v("documents") <= 5 or v("m6.above_null_max") < v("m6.unflagged"),
          "that agreement between the models beyond the document null is not established")
    # pilot wording of the cross-checkpoint null
    o.fact("null_is_test", "no" if v("documents") <= 5 else "yes", source="facts documents")
    o.write()
