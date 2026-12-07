"""Primer tab, hk part (Layer states): see gen_primer.py for the contract.

Reads only what the build copied into OUT/hk/ (the audited Layer states pack written by exp1/pack_hankel.py):
  meta.json   rows, documents (token strings), units (blocks, int16 scales), the mode table per unit/block/origin
  emb/<unit>.bin  int16, C order, shape (blocks, 2 origins [given, average], rows, 16 modes); x = q * scale
  charts.json the entry's chart payloads (spectra_table, m7_document), used to cross-check what is read here
  facts.json  the pack's facts, used to cross-check the scoped ranges the text quotes

Writes
  OUT/assets/primer/hk/prefixes.json  figure "prefixes": modes 1 and 2 of the middle block of Pythia-160m, trained and
                                      random weights, origin at the average prefix; the rows and the token strings
  OUT/assets/primer/hk/n90.json       figure "n90": modes holding 90% of the variation, and the share of the variation
                                      between document means, per block, trained and random weights
  XDIR/primer_hk.facts.json           {key: {"text": ...}} for the captions

Nothing is recomputed from activations: every value is read from the pack, or is a ratio or a sum of values read there.
"""
import json
from pathlib import Path

import numpy as np

MODEL = "pythia"          # figure "prefixes": this checkpoint's middle block
MIDDLE = 2                # index into the five blocks a unit records (0, 1/4, 1/2, 3/4, last): the middle one
ORIGIN = "average"        # the origin both figures use: the average prefix
PAIRED = ("pythia", "olmo")   # checkpoints with both trained and random-weights units
DEPTH_TICKS = ("first", "¼", "½", "¾", "last")
DISPLAY = 32767           # coordinates are shipped as integers scaled so the largest |value| per mode is this


def claim(ok, what):
    if not ok:
        raise ValueError(f"gen_primer_hk: could not confirm {what}")


def pct(v):
    """A share as a percentage with two significant figures (9.9%, 11%)."""
    p = 100 * v
    return f"{p:.1f}%" if p < 10 else f"{p:.0f}%"


def decode(hk, meta, unit):
    """(blocks, origins, rows, modes) float64 coordinates, decoded as js/hankel.js does: q * scale[block][origin][mode]."""
    rows, modes = len(meta["rows"]["documents"]), meta["modes"]
    shape = (len(unit["blocks"]), len(meta["origins"]), rows, modes)
    raw = (hk / unit["file"]).read_bytes()
    claim(len(raw) == 2 * int(np.prod(shape)), f"the size of {unit['file']}")
    q = np.frombuffer(raw, dtype="<i2").reshape(shape).astype(np.float64)
    return q * np.asarray(unit["scales"], dtype=np.float64)[:, :, None, :]


def run(out: Path, xdir: Path, assets: Path):
    assets.mkdir(parents=True, exist_ok=True)
    hk = Path(out) / "hk"
    meta = json.loads((hk / "meta.json").read_text())
    charts = json.loads((hk / "charts.json").read_text())
    pack_facts = json.loads((hk / "facts.json").read_text())
    units = {u["key"]: u for u in meta["units"]}
    oi = meta["origins"].index(ORIGIN)
    docs, cuts = meta["rows"]["documents"], meta["rows"]["cuts"]
    N = len(docs)
    facts = {}

    def fact(key, text):
        facts[key] = {"text": text}

    # ---------------------------------------------------------------- figure "prefixes"
    panels = []
    for weights in ("trained", "init"):
        u = units[f"{MODEL}_{weights}"]
        block = u["blocks"][MIDDLE]
        mt = meta["mode_table"][f"{u['key']}/{block}/{ORIGIN}"]
        x = decode(hk, meta, u)[MIDDLE, oi]                                 # (rows, 16)
        # the coordinates are U sqrt(lambda): each column's squared norm is its eigenvalue (int16 rounding: 1e-3 relative)
        sq = (x ** 2).sum(axis=0)
        claim(np.allclose(sq[:2], mt["lam"][:2], rtol=2e-3), f"that modes 1-2 of {u['key']} block {block} match the mode table")
        claim(abs(x[:, :2].mean(axis=0)).max() < 1e-3 * np.sqrt(sq[:2]).max(), "that the origin is the average prefix")
        # the figure labels modes 1 and 2 as separate axes, which is meaningful only if neither is near-tied or null
        claim(mt["flag"][0] is None and mt["flag"][1] is None, f"that modes 1 and 2 of {u['key']} block {block} are not near-tied")
        xy = x[:, :2]
        scale = np.abs(xy).max(axis=0) / DISPLAY
        word = "trained" if weights == "trained" else "random"
        panels.append(dict(
            key=word, name=u["name"], weights="trained" if weights == "trained" else "random weights",
            block=block, n_blocks=u["n_blocks"], width=u["width"],
            share=[mt["share"][0], mt["share"][1]], flag=[mt["flag"][0], mt["flag"][1]], modes_90=mt["modes_90"],
            scale=scale.tolist(), xy=np.rint(xy / scale).astype(int).ravel().tolist()))
        fact(f"prefixes.{word}.m1", pct(mt["share"][0]))
        fact(f"prefixes.{word}.m2", pct(mt["share"][1]))
        fact(f"prefixes.{word}.m12", pct(mt["share"][0] + mt["share"][1]))
        fact(f"prefixes.{word}.modes_90", f"{mt['modes_90']:,}")
    claim(panels[0]["block"] == panels[1]["block"], "that both panels show the same block")
    u = units[f"{MODEL}_trained"]
    fact("prefixes.model", u["name"])
    fact("prefixes.block", str(u["blocks"][MIDDLE]))
    fact("prefixes.last_block", str(u["n_blocks"] - 1))
    fact("prefixes.n", f"{N:,}")
    fact("prefixes.documents", str(len(set(docs))))
    fact("prefixes.lengths", str(len(set(cuts))))
    fact("prefixes.shortest", str(min(cuts)))
    fact("prefixes.longest", str(max(cuts)))
    fact("prefixes.tail", str(meta["tail"]))
    documents = [dict(subset=meta["documents"][str(d)]["subset"], tokens=meta["documents"][str(d)]["tokens"][:max(cuts)])
                 for d in sorted(set(docs))]
    claim([int(k) for k in sorted(meta["documents"], key=int)] == sorted(set(docs)), "that the documents are numbered 0..n-1")
    claim(all(len(d["tokens"]) >= max(cuts) for d in documents), "that every document holds its longest prefix's tokens")
    claim(sorted(set(docs)) == list(range(len(documents))), "that the document numbers are 0..n-1 (the figure indexes documents by number)")
    claim(len(set(zip(docs, cuts))) == N, "that every (document, prefix length) pair occurs once")
    probes = int(pack_facts["probes"]["value"])
    fact("prefixes.probes", f"{probes:,}")
    prefixes = dict(origin=ORIGIN, rows=dict(documents=docs, cuts=cuts), tail=meta["tail"], probes=probes, documents=documents, panels=panels)
    (assets / "prefixes.json").write_text(json.dumps(prefixes, separators=(",", ":"), ensure_ascii=False))

    # ---------------------------------------------------------------- figure "n90"
    # modes for 90% from the mode table; cross-checked against the entry's table (spectra_table, average origin)
    table = charts["spectra_table"]
    labels = [c["label"] + "|" + c.get("sub", "") for c in table["columns"]]
    col = labels.index("modes for 90%|average origin")
    published = {}
    for row in table["rows"]:
        published[(row["cells"][0]["text"], row["cells"][1]["text"].split(" ")[0])] = int(row["cells"][col]["text"].replace(",", ""))
    docshare = {p["title"]: {s["name"]: s["values"] for s in p["series"]} for p in charts["m7_document"]["panels"]}
    claim(charts["m7_document"]["categories"] == meta["depths"], "the depths of the document-share chart")
    unstructured = {p["refline"]["y"] for p in charts["m7_document"]["panels"]}
    claim(len(unstructured) == 1, "a single no-structure level for the document share")
    models = []
    for c in PAIRED:
        tr, rn = units[f"{c}_trained"], units[f"{c}_init"]
        claim(tr["blocks"] == rn["blocks"], f"that {c}'s trained and random-weights units record the same blocks")
        n90 = {w: [meta["mode_table"][f"{v['key']}/{b}/{ORIGIN}"]["modes_90"] for b in v["blocks"]] for w, v in (("trained", tr), ("random", rn))}
        for w, v in (("trained", tr), ("random", rn)):
            name = v["name"] + ("" if w == "trained" else ", random weights")
            claim(n90[w] == [published[(name, str(b))] for b in v["blocks"]], f"that {name}'s counts match the entry's table")
        share = docshare[tr["name"]]
        models.append(dict(key=c, name=tr["name"], blocks=tr["blocks"], n_blocks=tr["n_blocks"],
                           n90=n90, docshare=dict(trained=share["answer table, trained"], random=share["answer table, random weights"])))
    claim(all(v is not None for m in models for w in ("trained", "random") for v in m["docshare"][w]), "a document share at every paired block")

    # the scoped ranges the text quotes, recomputed here and checked against the pack's own facts
    after = {w: [v for m in models for v in m["n90"][w][1:]] for w in ("trained", "random")}
    for w in ("trained", "random"):
        claim(pack_facts[f"m1r.after_first.{w}.min"]["value"] == min(after[w]) and pack_facts[f"m1r.after_first.{w}.max"]["value"] == max(after[w]),
              f"the {w} range after the first block against the pack's facts")
    ds = {w: [v for m in models for v in m["docshare"][w]] for w in ("trained", "random")}
    claim(pct(min(ds["random"])) == pack_facts["m7r.document.D_dot.min"]["text"] and pct(max(ds["random"])) == pack_facts["m7r.document.D_dot.max"]["text"],
          "the random-weights document share against the pack's facts")
    claim(pct(min(ds["trained"])) == pack_facts["m7.matched.document.D_dot.min"]["text"] and pct(max(ds["trained"])) == pack_facts["m7.matched.document.D_dot.max"]["text"],
          "the trained document share (paired models) against the pack's facts")
    ceiling = int(pack_facts["m1.ceiling_average"]["value"])
    # the comparison table, centred on the average prefix, has at most N - 1 modes with a nonzero share; the chart marks
    # that total (not the most n90 could be, which is smaller)
    claim(ceiling == N - 1, "that the most modes possible from the average prefix is one fewer than the prefixes")
    excluded = [e for e in meta.get("excluded_units", [])]
    claim(all(e["checkpoint"] not in PAIRED for e in excluded), "that no excluded unit belongs to a plotted model")
    left_out = [units[f"{e['checkpoint']}_trained"]["name"] for e in excluded if f"{e['checkpoint']}_trained" in units]
    n90 = dict(origin=ORIGIN, ticks=list(DEPTH_TICKS), depth_words=meta["depth_words"], ceiling=ceiling, rows=N,
               unstructured=unstructured.pop(), models=models, left_out=left_out)
    (assets / "n90.json").write_text(json.dumps(n90, separators=(",", ":")))

    for m in models:
        for w in ("trained", "random"):
            fact(f"n90.{m['key']}.{w}.first", f"{m['n90'][w][0]:,}")
            fact(f"n90.{m['key']}.{w}.min", f"{min(m['n90'][w]):,}")
            fact(f"n90.{m['key']}.{w}.max", f"{max(m['n90'][w]):,}")
            fact(f"n90.{m['key']}.{w}.last", f"{m['n90'][w][-1]:,}")
        fact(f"n90.{m['key']}.blocks", ", ".join(map(str, m["blocks"])))
    fact("n90.ceiling", f"{ceiling:,}")
    fact("n90.left_out", " and ".join(left_out))
    fact("n90.unstructured", pct(n90["unstructured"]))
    (xdir / "primer_hk.facts.json").write_text(json.dumps(facts, indent=1, ensure_ascii=False))
