"""Primer tab, census part (figures census-strip and census-memory): see gen_primer.py for the contract.

Reads only what the build has already copied to OUT/d/ (the Viewer's Stage A export, format in exp1/pack_site.py):
the manifest, the passage's text, its per-token neighbour records at the five memories, the token strings of the texts
its nearest neighbours sit in, and the E1 figure summaries (figures/e1.json.gz: the census rows over all analysed
tokens). Writes one file, OUT/assets/primer/census/census.json, holding just what the two figures draw, and
XDIR/primer_census.facts.json. Nothing is recomputed except means and differences of stored values.

Setting (fixed): Pythia-1b ("pythia"), layer 8 (hidden state after block 8), compared by angle (cosine), one average
removed (centring "C"), no tokens barred (mask "none"), every analysed token of every text as candidates ("corpus").

The passage. Chosen by looking (2026-12-07): among windows of about 130-180
tokens after position 255, those whose mean shares at memory "none" and memory "64" are both within a few points of
the all-token means; of those, one of readable prose (most close windows are code or LaTeX). Text 15 (Wikipedia, on
the incompleteness theorems), positions 1230-1358: one paragraph from its heading "Consistency" to the end of the
paragraph after it. Its shares against the all-token means are computed below and written as facts, so the caption
can say how typical it is.
"""
import gzip
import json
from pathlib import Path

import numpy as np

from xlib import fmt

MODEL, SITE, CENTRING, MASK, POOL = "pythia", 8, "C", "none", "corpus"
MEMORIES = ("none", "2", "8", "64", "whole")
PASSAGE_TEXT, PASSAGE_FIRST, PASSAGE_LAST = 15, 1230, 1358       # positions, 1-based, inclusive
DEFAULT_TOKEN = 1336    # " Neumann": preselected so the figure reads without interaction; its shares with no memory are
                        # near the passage's mean, and its nearest neighbours (other surnames in the article) show
                        # what "similar" means here
SHOWN = 4               # neighbours listed with a snippet, per token and memory (the export stores the nearest 8)
MARKED = 8              # neighbours whose positions are kept, to ring the ones that fall inside the passage
SNIPPET = 8             # tokens in a snippet, ending at the neighbour itself
NEAR = 64               # "within 64 positions" (the census's own definition of near)


class Export:
    """The Viewer's export in OUT/d/: planar typed arrays in gzip files, described by manifest.json."""

    def __init__(self, d: Path):
        self.d = d
        self.m = json.loads((d / "manifest.json").read_text())
        if self.m.get("schema") != "stage-a-viewer-v1" or self.m.get("byte_order") != "little":
            raise ValueError("unexpected Viewer export in d/")
        self.root = d / self.m["data_directory"]
        self.cache = {}

    def raw(self, path):
        spec = self.m["files"][path]
        data = gzip.decompress((self.root / path).read_bytes())
        if len(data) != spec["decoded_bytes"]:
            raise ValueError(f"{path}: decoded size differs from the manifest")
        return spec, data

    def json(self, path):
        if path not in self.cache:
            self.cache[path] = json.loads(self.raw(path)[1])
        return self.cache[path]

    def arrays(self, path):
        spec, data = self.raw(path)
        n, off, out = spec["shape"][0], 0, {}
        for field in self.m["layouts"][spec["dtype"]]:
            dt = np.dtype(field["dtype"])
            off = -(-off // dt.itemsize) * dt.itemsize
            cols = field.get("columns", 1)
            a = np.frombuffer(data, dt, n * cols, off)
            out[field["name"]] = a.reshape(n, cols) if "columns" in field else a
            off += n * cols * dt.itemsize
        if off != len(data):
            raise ValueError(f"{path}: trailing bytes")
        return out

    def text(self, t):
        row = next(x for x in self.m["texts"] if x["id"] == t)
        return self.json(row["text_file"])


def model_name(meta_id, fallback):
    s = str(meta_id or fallback).split("/")[-1]
    return "Pythia-" + s[7:] if s.lower().startswith("pythia-") else s


def similarity(d):
    """1 − the stored distance, kept to 6 decimals, so that the figure's two-decimal label is a single rounding of
    the source value; where 6 decimals would round to a different two-decimal label, the value is kept in full."""
    exact = 1 - float(d)
    kept = round(exact, 6)
    return kept if f"{kept:.2f}" == f"{exact:.2f}" else exact


def pool_locator(ranges):
    starts, off = [], 0
    for _, a, b in ranges:
        starts.append(off)
        off += b - a

    def locate(j):
        i = int(np.searchsorted(starts, j, side="right")) - 1
        t, a, _ = ranges[i]
        return int(t), int(a + j - starts[i])
    by_text = {int(t): (starts[i], int(a), int(b)) for i, (t, a, b) in enumerate(ranges)}
    return locate, by_text, off


def run(out: Path, xdir: Path, assets: Path):
    assets.mkdir(parents=True, exist_ok=True)
    ex = Export(Path(out) / "d")
    m = ex.m
    settings = {s["memory"]: s for s in m["settings"]
                if (s["model"], s["site"], s["reading"], s["centring"], s["mask"], s["candidate_pool"])
                == (MODEL, SITE, "cosine", CENTRING, MASK, POOL)}
    if set(settings) != set(MEMORIES):
        raise ValueError(f"census setting incomplete in d/: memories {sorted(settings)}")
    locate, by_text, pool_size = pool_locator(m["candidate_pools"][POOL])
    _, start, stop = by_text[PASSAGE_TEXT]
    if not start <= PASSAGE_FIRST <= PASSAGE_LAST < stop:
        raise ValueError("passage outside the analysed positions")
    if not PASSAGE_FIRST <= DEFAULT_TOKEN <= PASSAGE_LAST:
        raise ValueError("default token outside the passage")
    rows = slice(PASSAGE_FIRST - start, PASSAGE_LAST + 1 - start)
    passage = ex.text(PASSAGE_TEXT)
    tokens = passage["token_strings"][PASSAGE_FIRST - 1:PASSAGE_LAST]

    # per token and memory: counts by origin, the nearest neighbours as [text, position, similarity]
    snippets, per_memory, passage_mean = {}, {}, {}
    for mem in MEMORIES:
        s = settings[mem]
        planes = ex.arrays(s["files"][str(PASSAGE_TEXT)])
        if len(planes["origin_counts"]) != stop - start:
            raise ValueError("neighbour rows do not match the text's analysed range")
        counts = planes["origin_counts"][rows].astype(int)
        index = planes["index"][rows]
        dist = planes.get("distance")
        dist = dist[rows] if dist is not None else None
        missing = m["layouts"]["neighbours"][0]["missing"]
        nbs = []
        for i in range(len(tokens)):
            row = []
            for r in range(min(MARKED, index.shape[1])):
                j = int(index[i, r])
                if j == missing:
                    continue
                t, p = locate(j)
                sim = None if dist is None or not np.isfinite(dist[i, r]) else similarity(dist[i, r])
                row.append([t, p, sim])
                if r < SHOWN:
                    snippets.setdefault(f"{t}:{p}", None)
            nbs.append(row)
        shares = counts / counts.sum(1, keepdims=True)
        passage_mean[mem] = shares.mean(0)
        per_memory[mem] = dict(counts=counts.tolist(), neighbours=nbs, alpha=s["alpha"], source=s["source"])

    for key in snippets:
        t, p = map(int, key.split(":"))
        strings = ex.text(t)["token_strings"]
        snippets[key] = strings[max(0, p - SNIPPET):p]

    # all analysed tokens: the census summary rows (E1 figure data), means over all queries of each token's shares
    e1 = ex.json(m["figures"]["e1"])
    geo = next(g for g in e1["geometry"] if g["kind"] == "pool" and g["model"] == MODEL
               and g["reading"] == "cosine" and g["centring"] == CENTRING)
    row_of = {(r["input"], r["memory"], r["mask"]): r for r in geo["rows"]}
    allrows = {mem: row_of[(f"site{SITE:02d}", mem, MASK)] for mem in MEMORIES}
    rand = {mem: row_of.get(("random", mem, MASK)) for mem in MEMORIES}
    for mem, r in allrows.items():
        if r["queries"] != pool_size:
            raise ValueError(f"memory {mem}: {r['queries']} queries, pool has {pool_size}")
    chance = allrows["none"]["chance_origin"]
    if any(r["chance_origin"] != chance for r in allrows.values()):
        raise ValueError("chance shares differ between memories")
    # spread over texts of the own-text share, memory none (share_sums / queries per text)
    bydoc = allrows["none"]["origin_by_document"]
    own_by_text = [(s[1] + s[2]) / q for s, q in zip(bydoc["share_sums"], bydoc["queries_with_neighbours"])]

    texts_meta = {}
    for t in sorted({int(k.split(":")[0]) for k in snippets} | {PASSAGE_TEXT}):
        texts_meta[str(t)] = dict(subset=ex.text(t).get("subset") or "")
    meta = m.get("model_metadata", {}).get(MODEL, {})
    data = dict(
        setting=dict(model=model_name(meta.get("id"), MODEL), layer=SITE, compared="cosine", centring="one average removed",
                     barred="none", candidates=pool_size, texts=len(m["candidate_pools"][POOL]), near=NEAR, shown=SHOWN,
                     marked=min(MARKED, max(len(row) for mem in MEMORIES for row in per_memory[mem]["neighbours"])),
                     memories=list(MEMORIES), alpha={mem: settings[mem]["alpha"] for mem in MEMORIES}),
        passage=dict(text=PASSAGE_TEXT, subset=passage.get("subset") or "", first=PASSAGE_FIRST, last=PASSAGE_LAST,
                     default=DEFAULT_TOKEN, tokens=tokens, memories=per_memory,
                     mean={mem: [round(float(x), 4) for x in v] for mem, v in passage_mean.items()}),
        all=dict(tokens=pool_size, shares={mem: [round(float(x), 4) for x in allrows[mem]["origin"]] for mem in MEMORIES},
                 random={mem: (None if rand[mem] is None else [round(float(x), 4) for x in rand[mem]["origin"]]) for mem in MEMORIES},
                 chance=[round(float(x), 4) for x in chance]),
        texts=texts_meta, snippets=snippets,
        sources=dict(passage=f"d/ texts/c{PASSAGE_TEXT:02d} and neighbours/{MODEL}/c{PASSAGE_TEXT:02d}/cosine_{CENTRING}/site{SITE:02d}/*_{MASK}",
                     all=f"d/ figures/e1: {geo['source']}, input site{SITE:02d}, mask {MASK}, field origin; chance_origin"),
    )
    path = assets / "census.json"
    path.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False))

    # facts
    facts = {}

    def fact(key, value, source, pct=False, digits=None):
        facts[key] = dict(value=value, text=fmt(value, digits=digits, pct=pct), source=source)

    src_all = f"{geo['source']} (d/ figures/e1) input site{SITE:02d}, mask {MASK}"
    fact("chance.own", 1 - chance[0], f"{src_all}, 1 − chance_origin[0]: share of a token's neighbours in its own text if they were drawn at random from the {pool_size - 1:,} other tokens of the {pool_size:,}", pct=True)
    fact("chance.own_1dp", 1 - chance[0], f"{src_all}, 1 − chance_origin[0]", pct=True, digits=1)
    fact("chance.near", chance[2], f"{src_all}, chance_origin[2]", pct=True, digits=1)
    own0 = allrows["none"]["origin"][1] + allrows["none"]["origin"][2]
    fact("own_over_chance", own0 / (1 - chance[0]), f"{src_all}, memory none: (origin[1] + origin[2]) / (1 − chance_origin[0])", digits=0)
    for mem in MEMORIES:
        o = allrows[mem]["origin"]
        fact(f"all.mem_{mem}.far", o[1], f"{src_all}, memory {mem}, origin[1]", pct=True)
    fact("own_by_text.min", min(own_by_text), f"{src_all}, memory none, origin_by_document: min over texts of (share_sums[1] + share_sums[2]) / queries", pct=True)
    fact("own_by_text.max", max(own_by_text), f"{src_all}, memory none, origin_by_document: max over texts", pct=True)
    fact("passage.text", PASSAGE_TEXT, "gen_primer_census.py PASSAGE_TEXT")
    fact("passage.subset", passage.get("subset") or "", f"d/ texts/c{PASSAGE_TEXT:02d} subset")
    fact("passage.first", PASSAGE_FIRST, "gen_primer_census.py PASSAGE_FIRST")
    fact("passage.last", PASSAGE_LAST, "gen_primer_census.py PASSAGE_LAST")
    fact("passage.tokens", len(tokens), "PASSAGE_LAST − PASSAGE_FIRST + 1")
    for mem in MEMORIES:
        v = passage_mean[mem]
        src = f"d/ neighbours/{MODEL}/c{PASSAGE_TEXT:02d}/cosine_{CENTRING}/site{SITE:02d}/{mem}_{MASK}: mean over the passage's tokens of origin_counts / their sum"
        for name, x in (("other", v[0]), ("far", v[1]), ("near", v[2]), ("own", v[1] + v[2])):
            fact(f"passage.mem_{mem}.{name}", float(x), src, pct=True)
    ks = {int(k) for mem in MEMORIES for k in np.asarray(per_memory[mem]["counts"]).sum(1)}
    if len(ks) != 1:
        raise ValueError(f"tokens of the passage have different numbers of counted neighbours: {sorted(ks)}")
    fact("knn", ks.pop(), "d/ neighbours: the sum of a token's origin_counts (the same for every token of the passage at every memory)")
    fact("near", NEAR, "gen_primer_census.py NEAR: the census's definition of 'near' in positions (SPEC.md), the cutoff between origins same_text_near and same_text_far")
    fact("asset_kb", round(path.stat().st_size / 1024), "size of assets/primer/census/census.json")
    (xdir / "primer_census.facts.json").write_text(json.dumps(facts, indent=1, ensure_ascii=False))
