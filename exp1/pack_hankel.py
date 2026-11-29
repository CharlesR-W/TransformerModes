"""Site data for the "Layer states" tab and Experiments entry H1 (SPEC_HANKEL.md), from an analysis directory written
by exp1/hankel_analyze.py (`unit` for each unit, then `cross`). NumPy only; nothing is recomputed except display
encodings and summaries (ranges, counts) of numbers the analyser wrote.

    OPENBLAS_NUM_THREADS=3 uv run --with numpy python exp1/pack_hankel.py ANALYSIS_DIR PROBE_JSON OUT_DIR

ANALYSIS_DIR holds results.json, embeddings.npz and <unit>.npz (read: `<block>/D_dot|<origin>/lam` only). PROBE_JSON is
the frozen Stage A probe (contexts of kind "pool": id = document number, token_strings). Checkpoint names, blocks,
stages and probe banks are read from exp1/hankel.py by parsing its source (no torch import). OUT_DIR is replaced:

  meta.json    schema, stage, units, rows, documents (subset and the token strings the hovers show), per unit/block/
               origin the mode table (eigenvalue, share of the kernel's trace, near-tie and null flags) and the int16
               scales, the source hashes, and the inventory {path: {bytes, sha256}} of every other file
  emb/<unit>.bin  int16, C order, shape (blocks, 2 origins [given, average], rows, 16 modes); x = q * scale, with
               scale[block][origin][mode] = max |x| / 32767 over the rows (0 when the mode is all zero)
  charts.json  payloads of the entry's figures (js/live.js kinds), every value read from results.json
  facts.json   {name: {value, text, source}}: every number the tab and entry quote ({{fact:x.hk.<name>}})

The embedding of a unit, block and origin is the analyser's U_r sqrt(lambda_r) (16 columns); each column's squared norm
must equal its eigenvalue (checked here, relative 1e-4), which ties the coordinates to the mode table.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SPEC = ROOT / "SPEC_HANKEL.md"
CODE = ("pack_hankel.py", "hankel_analyze.py", "hankel.py")
SCHEMA = "hankel-site-v1"
MODES = 16
ORIGINS = ("given", "average")
DEPTHS = ("0", "¼", "½", "¾", "last")
DEPTH_WORDS = ("first block", "a quarter of the way", "half way", "three quarters", "last block")
RANK = "8"            # the rank the lead overlap figures use (also listed: 4, 16)
TIE = 1.05            # SPEC_HANKEL.md section 5: sigma_r / sigma_r+1 below this is a near tie
NULL = 1e-10          # lambda_r below this times lambda_1 is the numerical null space
TAIL = 12             # tokens of the prefix the hover shows
ROLE = {"pythia": "pythia", "mamba": "mamba", "olmo": "olmo"}
WEIGHT_WORD = {"trained": "trained", "init": "random weights"}


class PackError(ValueError):
    pass


def need(cond, msg):
    if not cond:
        raise PackError(msg)


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def code_hash():
    return hashlib.sha256(json.dumps({p: file_hash(HERE / p) for p in CODE}, sort_keys=True).encode()).hexdigest()


def _literal(node):
    """A literal, or tuple(...)/list(...)/range(...)/dict(...) of literals: the forms exp1/hankel.py uses."""
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("tuple", "list", "range", "dict"):
        args = [_literal(a) for a in node.args]
        if node.func.id == "dict":
            need(not args, "dict(...) with positional arguments")
            return {kw.arg: _literal(kw.value) for kw in node.keywords}
        need(not node.keywords, f"{node.func.id}(...) with keywords")
        return {"tuple": tuple, "list": list, "range": lambda *a: tuple(range(*a))}[node.func.id](*args)
    if isinstance(node, ast.Dict):
        return {_literal(k): _literal(v) for k, v in zip(node.keys, node.values)}
    if isinstance(node, (ast.Tuple, ast.List)):
        vals = [_literal(x) for x in node.elts]
        return tuple(vals) if isinstance(node, ast.Tuple) else vals
    return ast.literal_eval(node)


def hankel_constants(path=HERE / "hankel.py"):
    """CHECKPOINTS, STAGES, BANK_DOCS, LENGTH from exp1/hankel.py's source (literal assignments only, no import)."""
    want, out = {"CHECKPOINTS", "STAGES", "BANK_DOCS", "LENGTH"}, {}
    for node in ast.parse(Path(path).read_text()).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and getattr(node.targets[0], "id", None) in want:
            out[node.targets[0].id] = _literal(node.value)
    need(want <= set(out), f"exp1/hankel.py: could not read {sorted(want - set(out))}")
    return out


def model_name(hf_id):
    s = hf_id.split("/")[-1]
    for pre, name in (("pythia-", "Pythia-"), ("mamba-", "Mamba-"), ("OLMo-", "OLMo-")):
        if s.lower().startswith(pre.lower()):
            rest = s[len(pre):]
            for suf in ("-0724-hf", "-hf"):
                rest = rest[:-len(suf)] if rest.endswith(suf) else rest
            return name + rest
    return s


def mode_flags(lam):
    """Per mode k = 1..16: 'tie' if it sits in a near tie with a neighbour (either side), 'null' if in the numerical
    null space, else None. lam holds at least 17 leading eigenvalues (descending, >= 0)."""
    lam = np.asarray(lam, dtype=np.float64)
    out = []
    for k in range(MODES):
        if lam[0] <= 0 or lam[k] < NULL * lam[0]:
            out.append("null")
            continue
        ratio = lambda i: math.sqrt(lam[i] / lam[i + 1]) if lam[i + 1] > 0 else math.inf
        tie = ratio(k) < TIE or (k > 0 and ratio(k - 1) < TIE)
        out.append("tie" if tie else None)
    return out


# ------------------------------------------------------------------------------------------------ facts
def fmt(value, digits=None, pct=False):
    if isinstance(value, str):
        return value
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise PackError(f"not a finite number: {value!r}")
    if isinstance(value, int) and digits is None and not pct:
        return f"{value:,}"
    number = value * 100 if pct else value
    if pct and digits is None:          # shares: whole percent, one decimal below 10%
        digits = 1 if abs(number) < 9.95 else 0
    text = f"{number:,.{3 if digits is None else digits}f}"
    if float(text.replace(",", "")) == 0:
        text = text.lstrip("-")
    return text + ("%" if pct else "")


class Facts(dict):
    def add(self, name, value, digits=None, pct=False, *, source):
        need(name not in self, f"repeated fact {name}")
        if isinstance(value, (np.floating, np.integer)):
            value = value.item()
        self[name] = {"value": value, "text": fmt(value, digits, pct), "source": source}
        return value

    def span(self, name, values, digits=2, pct=False, *, source):
        """name.min, name.max (and name.n) of a non-empty list of finite numbers."""
        vals = [float(v) for v in values if v is not None and math.isfinite(v)]
        if not vals:            # e.g. every comparison flagged: recorded as missing (the page shows "n/a"); n = 0
            for k in ("min", "max"):
                self[f"{name}.{k}"] = {"value": None, "text": "n/a", "source": source}
            self.add(f"{name}.n", 0, source=source)
            return
        self.add(f"{name}.min", min(vals), digits, pct, source=source)
        self.add(f"{name}.max", max(vals), digits, pct, source=source)
        self.add(f"{name}.n", len(vals), source=source)


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(x) if math.isfinite(x) else None
    return x


def write_json(path, obj, compact=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(obj), ensure_ascii=False, allow_nan=False,
                               separators=(",", ":") if compact else None, indent=None if compact else 1) + "\n", encoding="utf-8")


# ------------------------------------------------------------------------------------------------ reading
class Analysis:
    def __init__(self, src: Path, probe_path: Path):
        self.src = Path(src)
        self.results = json.loads((self.src / "results.json").read_text())
        self.const = hankel_constants()
        cps = self.const["CHECKPOINTS"]
        units = self.results["units"]
        need(units, "results.json has no units")
        order = list(cps)
        self.units = sorted(units, key=lambda u: (order.index(units[u]["checkpoint"]), ["trained", "init"].index(units[u]["weights"])))
        first = units[self.units[0]]
        self.docs, self.cuts = list(first["documents"]), list(first["cuts"])
        for u in self.units:
            U = units[u]
            need(U.get("passed") is True, f"{u}: the unit's gates did not pass")
            need(U["documents"] == self.docs and U["cuts"] == self.cuts, f"{u}: rows differ from {self.units[0]}")
            need(u == f"{U['checkpoint']}_{U['weights']}", f"{u}: name does not match checkpoint and weights")
            need([int(b) for b in U["blocks"]] == list(cps[U["checkpoint"]]["blocks"]),
                 f"{u}: blocks {list(U['blocks'])} are not exp1/hankel.py's {cps[U['checkpoint']]['blocks']}")
        self.row_docs = sorted(set(self.docs))
        stages = [s for s, c in self.const["STAGES"].items() if sorted(c["row_docs"]) == self.row_docs]
        need(len(stages) == 1, f"row documents {self.row_docs} match no stage of exp1/hankel.py")
        self.stage = stages[0]
        self.cfg = self.const["STAGES"][self.stage]
        need({units[u]["weights"] for u in self.units} <= set(self.cfg["weights"]), "weights outside the stage's")
        self.checkpoints = [c for c in order if any(units[u]["checkpoint"] == c for u in self.units)]
        self.weights = [w for w in ("trained", "init") if any(units[u]["weights"] == w for u in self.units)]
        self.emb = np.load(self.src / "embeddings.npz")
        self.lam = {}
        for u in self.units:
            z = np.load(self.src / f"{u}.npz")
            for b in units[u]["blocks"]:
                for o in ORIGINS:
                    self.lam[(u, b, o)] = np.asarray(z[f"{b}/D_dot|{o}/lam"], dtype=np.float64)
        probe = json.loads(Path(probe_path).read_text())
        pool = {int(c["id"]): c for c in probe["contexts"] if c["kind"] == "pool"}
        need(set(self.row_docs) <= set(pool), "probe.json lacks a row document")
        self.pool = pool
        self.probe_path = Path(probe_path)

    def unit(self, u):
        return self.results["units"][u]

    def blocks(self, u):
        return list(self.unit(u)["blocks"])

    def find(self, checkpoint, weights):
        u = f"{checkpoint}_{weights}"
        return u if u in self.results["units"] else None


# ------------------------------------------------------------------------------------------------ the pack
def pack(src: Path, probe: Path, out: Path):
    A = Analysis(src, probe)
    cps, R = A.const["CHECKPOINTS"], A.results
    n = len(A.docs)
    if out.exists():
        need((out / "meta.json").is_file() and json.loads((out / "meta.json").read_text()).get("schema") == SCHEMA,
             f"{out} exists and is not a previous pack; refusing to replace it")
        shutil.rmtree(out)
    (out / "emb").mkdir(parents=True)
    facts = Facts()
    units_meta, modes = [], {}
    for u in A.units:
        U = A.unit(u)
        cp = cps[U["checkpoint"]]
        blocks = A.blocks(u)
        arr = np.zeros((len(blocks), 2, n, MODES), dtype="<i2")
        scales = []
        for bi, b in enumerate(blocks):
            row = []
            for oi, o in enumerate(ORIGINS):
                X = np.asarray(A.emb[f"{u}/{b}/{o}"], dtype=np.float64)
                need(X.shape == (n, MODES), f"{u}/{b}/{o}: embedding shape {X.shape}, expected {(n, MODES)}")
                lam = A.lam[(u, b, o)]
                norms = (X ** 2).sum(0)
                need(np.allclose(norms, lam[:MODES], rtol=1e-4, atol=1e-6 * max(lam[0], 1e-300)),
                     f"{u}/{b}/{o}: embedding column norms do not match the eigenvalues")
                s = np.abs(X).max(0) / 32767.0
                q = np.where(s > 0, np.rint(X / np.where(s > 0, s, 1)), 0)
                arr[bi, oi] = np.clip(q, -32767, 32767).astype("<i2")
                row.append([float(x) for x in s])
                trace = U["blocks"][b][f"D_dot|{o}"]["trace"]
                modes[f"{u}/{b}/{o}"] = dict(
                    lam=[float(x) for x in lam[:MODES]],
                    share=[float(x / trace) if trace > 0 else None for x in lam[:MODES]],
                    flag=mode_flags(lam),
                    modes_90=U["blocks"][b][f"D_dot|{o}"]["modes_90"],
                    common=U["blocks"][b][f"D_dot|{o}"]["common_direction_share"])
            scales.append(row)
        (out / "emb" / f"{u}.bin").write_bytes(arr.tobytes(order="C"))
        units_meta.append(dict(key=u, checkpoint=U["checkpoint"], weights=U["weights"], name=model_name(cp["id"]),
                               model_id=cp["id"], revision=cp["revision"], blocks=[int(b) for b in blocks],
                               n_blocks=cp["shape"][0], width=cp["shape"][1], attempt=U["attempt"], scales=scales,
                               file=f"emb/{u}.bin"))
    cut_max = max(A.cuts)
    documents = {}
    for d in A.row_docs:
        c = A.pool[d]
        toks = c["token_strings"]
        need(len(toks) >= cut_max, f"document {d}: {len(toks)} tokens, fewer than the largest cut {cut_max}")
        documents[str(d)] = dict(subset=c["subset"], tokens=toks[:cut_max])
    charts = build_charts(A, facts)
    write_json(out / "charts.json", charts)
    describe(A, facts)
    write_json(out / "facts.json", facts, compact=False)
    sources = {"results.json": file_hash(A.src / "results.json"), "embeddings.npz": file_hash(A.src / "embeddings.npz"),
               **{f"{u}.npz": file_hash(A.src / f"{u}.npz") for u in A.units}, "probe.json": file_hash(A.probe_path)}
    files = {p.relative_to(out).as_posix(): dict(bytes=p.stat().st_size, sha256=file_hash(p))
             for p in sorted(out.rglob("*")) if p.is_file()}
    meta = dict(schema=SCHEMA, stage=A.stage, source_dir=str(A.src), sources=sources, code_sha256=code_hash(),
                spec_sha256=file_hash(SPEC), modes=MODES, origins=list(ORIGINS), depths=list(DEPTHS),
                depth_words=list(DEPTH_WORDS), tail=TAIL, tie=TIE, null=NULL,
                checkpoints=A.checkpoints, weights=A.weights, units=units_meta,
                rows=dict(documents=A.docs, cuts=A.cuts), documents=documents, mode_table=modes,
                null_kind=R["null"]["kind"], null_exhaustive=R["null"]["exhaustive"], null_draws=R["null"]["draws"],
                files=files)
    meta.update(completeness(A))
    write_json(out / "meta.json", meta)
    return meta


def completeness(A):
    """What a complete pack of this stage holds: every checkpoint of exp1/hankel.py with every weight of the stage, all
    their blocks, both origins, and every cross-checkpoint grid. Missing parts are listed (a release refuses them)."""
    cps, R = A.const["CHECKPOINTS"], A.results
    want = [f"{c}_{w}" for c in cps for w in A.cfg["weights"]]
    missing = [u for u in want if u not in R["units"]]
    pairs = ["~".join(sorted(p)) for i, a in enumerate(A.units) for p in [(a, b) for b in A.units[i + 1:]]]
    absent = [f"{k}/{p}" for k in ("D_dot|given", "D_dot|average", "out|given", "out|average", "cut_average")
              for p in pairs if p not in R["cross"].get(k, {})]
    gates = [f"{u}/{b}" for u in A.units for b in A.blocks(u) if A.unit(u)["blocks"][b]["gates"].get("passed") is not True]
    return dict(expected_units=want, missing_units=missing, missing_cross=absent, failed_gates=gates,
                complete=not (missing or absent or gates))


# ------------------------------------------------------------------------------------------------ figures
def depth_cats():
    return list(DEPTHS)


def series_name(A, u):
    U = A.unit(u)
    name = model_name(A.const["CHECKPOINTS"][U["checkpoint"]]["id"])
    return name if U["weights"] == "trained" else f"{name}, random weights"


def points_series(A, value, *, hollow=None, weights=None):
    """One series per unit (trained circles, random weights diamonds): value(u, b) at each relative depth."""
    out = []
    for u in A.units:
        U = A.unit(u)
        if weights and U["weights"] != weights:
            continue
        vals = [value(u, b) for b in A.blocks(u)]
        s = dict(name=series_name(A, u), color=ROLE[U["checkpoint"]], values=vals,
                 marker="diamond" if U["weights"] == "init" else "circle")
        if hollow:
            s["hollow"] = [bool(hollow(u, b)) for b in A.blocks(u)]
        out.append(s)
    return out


def blocks_note(A):
    return " · ".join(f"{model_name(A.const['CHECKPOINTS'][c]['id'])}: blocks {', '.join(map(str, A.const['CHECKPOINTS'][c]['blocks']))}"
                      f" of 0–{A.const['CHECKPOINTS'][c]['shape'][0] - 1}" for c in A.checkpoints)


def build_charts(A, facts):
    R = A.results
    blk = lambda u, b: R["units"][u]["blocks"][b]
    charts = {}
    xname = "depth "
    seqroles = ["seq2", "seq3", "seq5", "seq6", "seq7"]
    # 1. spectra: sigma_k / sigma_1 (first 64), one panel per checkpoint and origin, one line per block
    for o in ORIGINS:
        panels = []
        for c in A.checkpoints:
            series = []
            for w in A.weights:
                u = A.find(c, w)
                if not u:
                    continue
                for i, b in enumerate(A.blocks(u)):
                    rel = blk(u, b)[f"D_dot|{o}"]["relative_singular_values"]
                    if rel is None:
                        continue
                    series.append(dict(name=f"depth {DEPTHS[i]}" + ("" if w == "trained" else ", random weights"),
                                       y=rel, color=seqroles[i], dash=None if w == "trained" else True, width=1.6))
            k = max(len(s["y"]) for s in series)
            for s in series:
                s["y"] = s["y"] + [None] * (k - len(s["y"]))
            panels.append(dict(title=model_name(A.const["CHECKPOINTS"][c]["id"]),
                               sub=f"blocks {', '.join(map(str, A.const['CHECKPOINTS'][c]['blocks']))} of 0–{A.const['CHECKPOINTS'][c]['shape'][0] - 1}" + (" · dashed: random weights" if "init" in A.weights else ""),
                               x=list(range(1, k + 1)), series=series))
        charts[f"spectra_{o}"] = dict(panels=panels, cols=3, mobile_stack=True, yscale="log", xlabel="mode k",
                                      ylabel="singular value, as a share of the largest", xname="mode ", fmt="3g")
    # spectrum table: modes holding 90%, participation, common direction share, both origins
    rows = []
    for u in A.units:
        for i, b in enumerate(A.blocks(u)):
            g, a = blk(u, b)["D_dot|given"], blk(u, b)["D_dot|average"]
            cell = lambda v, d=None, pct=False: {"text": "n/a" if v is None else fmt(v, d, pct)}
            rows.append(dict(cells=[{"text": series_name(A, u)}, {"text": f"{b} ({DEPTHS[i]})"},
                                    cell(g["modes_90"]), cell(a["modes_90"]), cell(g["participation"], 1), cell(a["participation"], 1),
                                    cell(g["common_direction_share"], None, True), {"text": fmt(g["rank_ceiling"])}]))
    charts["spectra_table"] = dict(columns=[{"label": "checkpoint"}, {"label": "block", "sub": "(depth)"},
                                            {"label": "modes for 90%", "sub": "separator origin"}, {"label": "modes for 90%", "sub": "average origin"},
                                            {"label": "participation", "sub": "separator origin"}, {"label": "participation", "sub": "average origin"},
                                            {"label": "common direction", "sub": "share of the total"}, {"label": "ceiling", "sub": "most modes possible"}],
                                   rows=rows)
    # 2. between-prefix share of the write (M2), overall and within equal cuts
    top = max(v for u in A.units for b in A.blocks(u) for v in (blk(u, b)["M2_between_prefix_share"], blk(u, b)["M2_within_cut_share"]) if v is not None)
    charts["m2"] = dict(yrange=[0, min(1, math.ceil(top * 10 + 0.5) / 10)], panels=[
        dict(title="All prefixes", sub="share of the write that differs between prefixes",
             series=points_series(A, lambda u, b: blk(u, b)["M2_between_prefix_share"])),
        dict(title="Prefixes with the same cut", sub="the same share, only between prefixes of equal length",
             series=points_series(A, lambda u, b: blk(u, b)["M2_within_cut_share"]))],
        categories=depth_cats(), interval=False, cols=2, mobile_stack=True, ylabel="share", fmt="pct", xname=xname, xlabel="relative depth of the block")
    # 3. locality (M4): within the document vs another document at the same two cuts
    offs = list(blk(A.units[0], A.blocks(A.units[0])[0])["M4_locality"]["within_document"])
    panels = []
    for c in A.checkpoints:
        u = A.find(c, "trained") or A.find(c, "init")
        series = []
        for i in (0, 2, 4):
            b = A.blocks(u)[i]
            L = blk(u, b)["M4_locality"]
            series.append(dict(name=f"depth {DEPTHS[i]}: same document", y=[L["within_document"][k] for k in offs], color=seqroles[i], dots=True))
            series.append(dict(name=f"depth {DEPTHS[i]}: other document, same cuts", y=[L["other_document_same_cuts"][k] for k in offs], color=seqroles[i], dash="dot"))
        panels.append(dict(title=series_name(A, u), sub=f"blocks {', '.join(A.blocks(u)[i] for i in (0, 2, 4))}", x=list(range(len(offs))), series=series))
    charts["m4"] = dict(panels=panels, cols=3, mobile_stack=True, xticklabels=offs, xlabel="tokens between the two cuts",
                        ylabel="similarity (cosine of the two answer rows)", xname="offset ", fmt="2f")
    # 4. probe stability (M3) and probe dependence (M3b)
    stab = lambda o, key=None, r=RANK: (lambda u, b: (blk(u, b)["M3_bank_stability"][o][key] if key else blk(u, b)["M3_bank_stability"][o])[r])
    firsts = sorted({k for u in A.units for b in A.blocks(u) for k in blk(u, b)["M3_bank_stability"]["average"] if k.startswith("first_")},
                    key=lambda k: int(k[6:]))
    per_bank = A.cfg["per_bank"]
    panels = []
    for c in A.checkpoints:
        u = A.find(c, "trained") or A.find(c, "init")
        series = []
        for j, key in enumerate(firsts + [None]):
            get = stab("average", key)
            label = f"first {key[6:]} probes of each bank" if key else f"all {per_bank} probes of each bank"
            series.append(dict(name=label, values=[get(u, b)["overlap"] for b in A.blocks(u)],
                               hollow=[get(u, b)["flag"] for b in A.blocks(u)], color=["mute2", "mute", "ink", "ink"][min(j, 3)] if key else "accent"))
        panels.append(dict(title=series_name(A, u), series=series))
    charts["m3"] = dict(panels=panels, categories=depth_cats(), interval=False, cols=3, mobile_stack=True, ylabel=f"overlap of the first {RANK} modes",
                        yrange=[0, 1.02], fmt="2f", xname=xname, xlabel="relative depth of the block",
                        hollowLabel="hollow: cuts through near-equal modes (not interpreted)", hollowText="flagged: not interpreted")
    charts["m3b"] = dict(panels=[
        dict(title="Of the change from the separator-only state", series=points_series(A, lambda u, b: blk(u, b)["M3b_probe_share_of_departure"])),
        dict(title="Of the differences between prefixes", series=points_series(A, lambda u, b: blk(u, b)["M3b_probe_share_of_differences"]))],
        categories=depth_cats(), interval=False, cols=2, mobile_stack=True, ylabel="share that depends on the probe", yrange=[0, 1], fmt="pct",
        xname=xname, xlabel="relative depth of the block")
    # 5. views (M5): overlap with the block's own output, and the correlation of pairwise distances
    charts["m5"] = dict(panels=[
        dict(title=f"Overlap with the block's output, first {RANK} modes", sub="origin at the average prefix",
             series=points_series(A, lambda u, b: blk(u, b)["M5_out|average"][RANK]["overlap"], hollow=lambda u, b: blk(u, b)["M5_out|average"][RANK]["flag"])),
        dict(title="Correlation of distances between prefixes", sub="answer table against the block's output",
             series=points_series(A, lambda u, b: blk(u, b)["M5_out_distance_correlation"]))],
        categories=depth_cats(), interval=False, cols=2, mobile_stack=True, ylabel="overlap / correlation", yrange=[0, 1], fmt="2f", xname=xname,
        xlabel="relative depth of the block", hollowLabel="hollow: cuts through near-equal modes (not interpreted)", hollowText="flagged: not interpreted")
    # 6. cross-checkpoint (M6), average origin, matched relative depth, against the document null
    for key in ("D_dot|average", "D_dot|given", "out|average"):
        for w in A.weights:
            panels = []
            for ca, cb in [(a, b) for i, a in enumerate(A.checkpoints) for b in A.checkpoints[i + 1:]]:
                ua, ub = A.find(ca, w), A.find(cb, w)
                if not ua or not ub:
                    continue
                pair = "~".join(sorted([ua, ub]))
                first, second = pair.split("~")
                grid = R["cross"][key][pair]
                cells = [grid[f"{ba if first == ua else bb}x{bb if first == ua else ba}"][RANK]
                         for ba, bb in zip(A.blocks(ua), A.blocks(ub))]
                panels.append(dict(title=f"{series_name(A, ua)} and {series_name(A, ub)}",
                                   sub=f"blocks {', '.join(A.blocks(ua))} and {', '.join(A.blocks(ub))}", series=[
                    dict(name="the two checkpoints, same prefixes", color="accent", values=[x["overlap"] for x in cells], hollow=[x["flag"] for x in cells]),
                    dict(name="documents permuted: average", color="mute", marker="diamond", values=[x["document_null_mean"] for x in cells]),
                    dict(name="documents permuted: largest", color="mute2", marker="diamond", values=[x["document_null_max"] for x in cells]),
                    dict(name="rows shuffled freely: average", color="mute2", values=[x["row_shuffle_mean"] for x in cells])]))
            charts[f"m6_{key.replace('|', '_')}_{w}"] = dict(
                panels=panels, categories=depth_cats(), interval=False, cols=3, mobile_stack=True, ylabel=f"overlap of the first {RANK} modes",
                yrange=[0, 1.02], fmt="2f", xname=xname, xlabel="relative depth of both blocks",
                hollowLabel="hollow: cuts through near-equal modes (not interpreted)", hollowText="flagged: not interpreted")
    # the full block-by-block grids, flagged cells marked
    for w in A.weights:
        panels = []
        for ca, cb in [(a, b) for i, a in enumerate(A.checkpoints) for b in A.checkpoints[i + 1:]]:
            ua, ub = A.find(ca, w), A.find(cb, w)
            if not ua or not ub:
                continue
            pair = "~".join(sorted([ua, ub]))
            first = pair.split("~")[0]
            grid = R["cross"]["D_dot|average"][pair]
            cell = lambda ba, bb: grid[f"{ba}x{bb}" if first == ua else f"{bb}x{ba}"][RANK]
            panels.append(dict(title=f"{series_name(A, ua)} (rows) and {series_name(A, ub)} (columns)",
                               rows=[f"{b} ({DEPTHS[i]})" for i, b in enumerate(A.blocks(ua))], cols=[f"{b} ({DEPTHS[i]})" for i, b in enumerate(A.blocks(ub))],
                               z=[[cell(ba, bb)["overlap"] for bb in A.blocks(ub)] for ba in A.blocks(ua)],
                               marks=[[bool(cell(ba, bb)["flag"]) for bb in A.blocks(ub)] for ba in A.blocks(ua)],
                               extra=[[{"documents permuted, largest": fmt(cell(ba, bb)["document_null_max"], 2)} for bb in A.blocks(ub)] for ba in A.blocks(ua)]))
        charts[f"m6grid_{w}"] = dict(panels=panels, cols=3, mobile_stack=True, zrange=[0, 1], zlabel=f"overlap of the first {RANK} modes",
                                     fmt="2f", rowlabel="block", collabel="block", markLabel="flagged: cuts through near-equal modes")
    # 7. M7: shares of the variation between documents and between cuts, against the unstructured level
    for label, word in (("document", "documents"), ("cut", "cuts")):
        panels = []
        for c in A.checkpoints:
            u = A.find(c, "trained") or A.find(c, "init")
            g = lambda name: [blk(u, b)["M7_group_shares"][name][label]["share"] for b in A.blocks(u)]
            unstr = blk(u, A.blocks(u)[0])["M7_group_shares"]["D_dot"][label]["unstructured"]
            panels.append(dict(title=series_name(A, u), sub=f"line: no structure, {fmt(unstr, None, True)}", refline={"y": unstr}, series=[
                dict(name="answer table (this study)", color="ink", values=g("D_dot")),
                dict(name="block's output", color="mute", marker="diamond", values=g("out")),
                dict(name="block's write (output − input)", color="mute2", marker="diamond", values=g("write"))]))
        charts[f"m7_{label}"] = dict(panels=panels, categories=depth_cats(), interval=False, cols=3, mobile_stack=True,
                                     ylabel=f"share of the variation between {word}", yrange=[0, 1], fmt="pct", xname=xname,
                                     xlabel="relative depth of the block")
    return charts


# ------------------------------------------------------------------------------------------------ facts quoted by the pages
def describe(A, f: Facts):
    R, cps = A.results, A.const["CHECKPOINTS"]
    blk = lambda u, b: R["units"][u]["blocks"][b]
    tr = [u for u in A.units if A.unit(u)["weights"] == "trained"]
    src = "results.json"
    f.add("stage", A.stage, source="exp1/hankel.py STAGES, matched to the row documents")
    f.add("stage_word", "pilot" if A.stage == "pilot" else "full run", source="stage")
    f.add("documents", len(A.row_docs), source=f"{src} units.*.documents")
    f.add("cuts_per_document", len(A.cuts) // len(A.row_docs), source=f"{src} units.*.cuts")
    f.add("rows", len(A.docs), source=f"{src} units.*.documents")
    f.add("cut_step", A.cuts[1] - A.cuts[0], source=f"{src} units.*.cuts")
    f.add("cut_first", min(A.cuts), source=f"{src} units.*.cuts")
    f.add("cut_last", max(A.cuts), source=f"{src} units.*.cuts")
    f.add("probes_per_bank", A.cfg["per_bank"], source="exp1/hankel.py STAGES")
    f.add("probes", 2 * A.cfg["per_bank"], source="exp1/hankel.py STAGES")
    bank = A.const["BANK_DOCS"]
    f.add("bank_a_docs", f"{min(bank['A'])}–{max(bank['A'])}", source="exp1/hankel.py BANK_DOCS")
    f.add("bank_b_docs", f"{min(bank['B'])}–{max(bank['B'])}", source="exp1/hankel.py BANK_DOCS")
    f.add("row_docs", f"{min(A.row_docs)}–{max(A.row_docs)}", source=f"{src} units.*.documents")
    f.add("modes", MODES, source="embeddings.npz")
    f.add("units", len(A.units), source=src)
    f.add("has_random", "yes" if "init" in A.weights else "no", source=src)
    f.add("tail", TAIL, source="pack_hankel.TAIL")
    f.add("rank", int(RANK), source="pack_hankel.RANK")
    f.add("tie_pct", round((TIE - 1) * 100), source="SPEC_HANKEL.md section 5")
    f.add("null_draws", R["null"]["draws"], source=f"{src} null.draws")
    f.add("null_exhaustive", "yes" if R["null"]["exhaustive"] else "no", source=f"{src} null.exhaustive")
    D, draws = len(A.row_docs), R["null"]["draws"]
    f.add("null_note", (f"With only {D} documents, all {draws} other ways of pairing them are listed; that is a description, not a test."
                        if R["null"]["exhaustive"] else f"{draws:,} random ways of pairing the {D} documents."), source=f"{src} null")
    f.add("random_note", ("The random-weights twin is in this data." if "init" in A.weights else
                          "The random-weights twin is not in this data: the pilot ran trained checkpoints only."), source=src)
    f.add("dense_max", blk(A.units[0], A.blocks(A.units[0])[0])["M4_locality"]["max_cut"], source=f"{src} M4_locality.max_cut")
    for c in A.checkpoints:
        cp = cps[c]
        f.add(f"model.{c}", model_name(cp["id"]), source="exp1/hankel.py CHECKPOINTS")
        f.add(f"model.{c}.blocks", cp["shape"][0], source="exp1/hankel.py CHECKPOINTS")
        f.add(f"model.{c}.width", cp["shape"][1], source="exp1/hankel.py CHECKPOINTS")
        f.add(f"model.{c}.chosen", ", ".join(map(str, cp["blocks"])), source="exp1/hankel.py CHECKPOINTS")
        f.add(f"model.{c}.last", cp["shape"][0] - 1, source="exp1/hankel.py CHECKPOINTS")
    tok = {w: sorted({A.unit(u)["bank_distinct_token_ids"][s] for u in A.units if A.unit(u)["weights"] == w for s in "AB"}) for w in A.weights}
    f.add("bank_distinct_ids", ", ".join(map(str, sorted({v for vs in tok.values() for v in vs}))), source=f"{src} units.*.bank_distinct_token_ids")
    # gates
    errs = [v for u in A.units for b in A.blocks(u) for k, v in blk(u, b)["gates"].items() if k in ("R", "W", "D", "permuted", "shift")]
    f.add("gate_max_error", f"{max(errs):.0e}".replace("e-0", "e-"), source=f"{src} blocks.*.gates")
    # M1: spectra
    for o in ORIGINS:
        f.span(f"m1.{o}.modes_90", [blk(u, b)[f"D_dot|{o}"]["modes_90"] for u in tr for b in A.blocks(u)], 0, source=f"{src} D_dot|{o}.modes_90 (trained)")
        if o == "given":
            f.span(f"m1.{o}.common", [blk(u, b)[f"D_dot|{o}"]["common_direction_share"] for u in tr for b in A.blocks(u)], None, True,
                   source=f"{src} D_dot|{o}.common_direction_share (trained)")
    f.add("m1.ceiling", min(blk(u, b)["D_dot|given"]["rank_ceiling"] for u in A.units for b in A.blocks(u)), source=f"{src} D_dot|given.rank_ceiling")
    # M2
    m2 = {u: [blk(u, b)["M2_between_prefix_share"] for b in A.blocks(u)] for u in A.units}
    f.span("m2.share", [v for u in tr for v in m2[u]], None, True, source=f"{src} M2_between_prefix_share (trained)")
    f.span("m2.within_cut", [blk(u, b)["M2_within_cut_share"] for u in tr for b in A.blocks(u)], None, True, source=f"{src} M2_within_cut_share (trained)")
    f.add("m2.below_1pct", sum(v is not None and v < 0.01 for u in tr for v in m2[u]), source=f"{src} M2_between_prefix_share < 1% (trained)")
    f.add("m2.below_1pct_where", "; ".join(f"{series_name(A, u)} block {b}" for u in tr for b, v in zip(A.blocks(u), m2[u]) if v is not None and v < 0.01) or "none",
          source=f"{src} M2_between_prefix_share < 1% (trained)")
    for u in tr:
        c = A.unit(u)["checkpoint"]
        i = int(np.nanargmax([np.nan if v is None else v for v in m2[u]]))
        f.add(f"m2.{c}.max", m2[u][i], None, True, source=f"{src} {u} M2_between_prefix_share, largest")
        f.add(f"m2.{c}.max_block", int(A.blocks(u)[i]), source=f"{src} {u} M2_between_prefix_share, block of the largest")
    # M3, M3b
    st = [(blk(u, b)["M3_bank_stability"]["average"][RANK]) for u in tr for b in A.blocks(u)]
    f.span("m3.unflagged", [x["overlap"] for x in st if not x["flag"]], 2, source=f"{src} M3_bank_stability.average.{RANK}, unflagged (trained)")
    f.add("m3.flagged", sum(x["flag"] for x in st), source=f"{src} M3_bank_stability.average.{RANK}.flag (trained)")
    f.add("m3.total", len(st), source=f"{src} M3_bank_stability (trained)")
    f.span("m3b.departure", [blk(u, b)["M3b_probe_share_of_departure"] for u in tr for b in A.blocks(u)], None, True, source=f"{src} M3b_probe_share_of_departure (trained)")
    f.span("m3b.differences", [blk(u, b)["M3b_probe_share_of_differences"] for u in tr for b in A.blocks(u)], None, True, source=f"{src} M3b_probe_share_of_differences (trained)")
    # M4 locality at offsets 1 and the largest
    offs = list(blk(tr[0], A.blocks(tr[0])[0])["M4_locality"]["within_document"])
    big = offs[-1]
    f.add("m4.offset_max", int(big), source=f"{src} M4_locality offsets")
    f.span("m4.within_1", [blk(u, b)["M4_locality"]["within_document"]["1"] for u in tr for b in A.blocks(u)], 2, source=f"{src} M4_locality.within_document.1 (trained)")
    f.span("m4.within_max", [blk(u, b)["M4_locality"]["within_document"][big] for u in tr for b in A.blocks(u)], 2, source=f"{src} M4_locality.within_document.{big} (trained)")
    f.span("m4.other_max", [blk(u, b)["M4_locality"]["other_document_same_cuts"][big] for u in tr for b in A.blocks(u)], 2,
           source=f"{src} M4_locality.other_document_same_cuts.{big} (trained)")
    f.add("m4.within_above_other", sum(blk(u, b)["M4_locality"]["within_document"][k] > blk(u, b)["M4_locality"]["other_document_same_cuts"][k]
                                       for u in tr for b in A.blocks(u) for k in offs if k != "0"),
          source=f"{src} M4_locality: within > other, offsets > 0 (trained)")
    f.add("m4.comparisons", sum(1 for u in tr for b in A.blocks(u) for k in offs if k != "0"), source=f"{src} M4_locality offsets > 0 (trained)")
    # M5
    m5 = [blk(u, b)["M5_out|average"][RANK] for u in tr for b in A.blocks(u)]
    f.span("m5.overlap_unflagged", [x["overlap"] for x in m5 if not x["flag"]], 2, source=f"{src} M5_out|average.{RANK}, unflagged (trained)")
    f.add("m5.flagged", sum(x["flag"] for x in m5), source=f"{src} M5_out|average.{RANK}.flag (trained)")
    f.span("m5.distcorr", [blk(u, b)["M5_out_distance_correlation"] for u in tr for b in A.blocks(u)], 2, source=f"{src} M5_out_distance_correlation (trained)")
    # M7
    for label in ("document", "cut"):
        for name in ("D_dot", "out", "write"):
            f.span(f"m7.{label}.{name}", [blk(u, b)["M7_group_shares"][name][label]["share"] for u in tr for b in A.blocks(u)], None, True,
                   source=f"{src} M7_group_shares.{name}.{label}.share (trained)")
        u0 = tr[0]
        f.add(f"m7.{label}.unstructured", blk(u0, A.blocks(u0)[0])["M7_group_shares"]["D_dot"][label]["unstructured"], 1, True,
              source=f"{src} M7_group_shares.D_dot.{label}.unstructured")
    f.add("m7.doc_above_out", sum(blk(u, b)["M7_group_shares"]["D_dot"]["document"]["share"] > blk(u, b)["M7_group_shares"]["out"]["document"]["share"]
                                  for u in tr for b in A.blocks(u)), source=f"{src} M7 document share: D_dot > out (trained)")
    f.add("blocks_trained", sum(len(A.blocks(u)) for u in tr), source=src)
    # M6 at matched relative depth (average origin, rank RANK), trained pairs
    cells = []
    for i, ca in enumerate(A.checkpoints):
        for cb in A.checkpoints[i + 1:]:
            ua, ub = A.find(ca, "trained"), A.find(cb, "trained")
            if not ua or not ub:
                continue
            pair = "~".join(sorted([ua, ub]))
            first = pair.split("~")[0]
            for ba, bb in zip(A.blocks(ua), A.blocks(ub)):
                cells.append(R["cross"]["D_dot|average"][pair][f"{ba}x{bb}" if first == ua else f"{bb}x{ba}"][RANK])
    if cells:
        f.add("m6.cells", len(cells), source=f"{src} cross.D_dot|average, matched depth (trained)")
        f.add("m6.flagged", sum(x["flag"] for x in cells), source=f"{src} cross.D_dot|average.*.{RANK}.flag")
        ok = [x for x in cells if not x["flag"]]
        f.add("m6.unflagged", len(ok), source=f"{src} cross.D_dot|average.*.{RANK}.flag")
        f.span("m6.overlap_unflagged", [x["overlap"] for x in ok], 2, source=f"{src} cross.D_dot|average.*.{RANK}.overlap, unflagged")
        f.span("m6.null_max_unflagged", [x["document_null_max"] for x in ok], 2, source=f"{src} cross.D_dot|average.*.{RANK}.document_null_max, unflagged")
        f.add("m6.above_null_max", sum(x["overlap"] > x["document_null_max"] for x in ok), source=f"{src} overlap > document_null_max, unflagged")
        f.span("m6.null_mean", [x["document_null_mean"] for x in cells], 2, source=f"{src} cross.D_dot|average.*.{RANK}.document_null_mean")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("analysis", type=Path)
    ap.add_argument("probe", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    try:
        meta = pack(a.analysis, a.probe, a.out)
    except PackError as e:
        sys.exit(f"pack_hankel: {e}")
    total = sum(v["bytes"] for v in meta["files"].values())
    print(f"pack_hankel: {meta['stage']}, {len(meta['units'])} units, {len(meta['rows']['documents'])} rows, "
          f"{total / 1e6:.2f} MB in {len(meta['files']) + 1} files -> {a.out}")


if __name__ == "__main__":
    main()
