"""Site data for the "Layer states" tab and Experiments entry H1 (SPEC_HANKEL.md), from an analysis directory written
by exp1/hankel_analyze.py (`unit` for each unit, then `cross`). NumPy only; nothing is recomputed except display
encodings and summaries (ranges, counts) of numbers the analyser wrote.

    OPENBLAS_NUM_THREADS=3 uv run --with numpy python exp1/pack_hankel.py ANALYSIS_DIR PROBE_JSON OUT_DIR \
        [--excluded RUN_DIR/<unit> ...] [--run-dir RUN_DIR] [--ledger exp1/runs/hankel_ledger.json]

--excluded names a unit whose run gates failed (its own manifest.json): it is recorded in meta.json "excluded_units" with
the gate values that exceeded exp1/hankel.py's limits, and is then not counted as missing. --run-dir (the fetched run, one
<unit>/manifest.json per unit) supplies what the run checks sampled; --ledger the spend. The pack is written to
OUT_DIR.partial and moved into place only when complete.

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


def dirty():
    """The pack's code files and the spec with uncommitted changes (git), so a pack cannot quietly pair results made by one
    revision of the analyser with the hash of another; None when git is unavailable."""
    import subprocess
    try:
        r = subprocess.run(["git", "status", "--porcelain", "--", *[f"exp1/{c}" for c in CODE], "SPEC_HANKEL.md"],
                           cwd=ROOT, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return sorted(line[3:] for line in r.stdout.splitlines() if line.strip())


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
    """CHECKPOINTS, STAGES, BANK_DOCS, LENGTH, TOL from exp1/hankel.py's source (literal assignments only, no import)."""
    want, out = {"CHECKPOINTS", "STAGES", "BANK_DOCS", "LENGTH", "TOL"}, {}
    for node in ast.parse(Path(path).read_text()).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and getattr(node.targets[0], "id", None) in want:
            out[node.targets[0].id] = _literal(node.value)
        if isinstance(node, ast.FunctionDef) and node.name == "run_unit":   # run_unit(..., gate_probes=6, ...)
            for arg, default in zip(node.args.kwonlyargs, node.args.kw_defaults):
                if arg.arg == "gate_probes":
                    out["GATE_PROBES"] = _literal(default)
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
        wk = self.src / "whole_kernel.json"       # M8 (SPEC_HANKEL section 10, post hoc); a pack without it is incomplete
        self.whole = json.loads(wk.read_text()) if wk.is_file() else None
        if self.whole is not None:
            check_whole(self.whole)

    def unit(self, u):
        return self.results["units"][u]

    def blocks(self, u):
        return list(self.unit(u)["blocks"])

    def find(self, checkpoint, weights):
        u = f"{checkpoint}_{weights}"
        return u if u in self.results["units"] else None


# ------------------------------------------------------------------------------------------------ M8: whole kernels
# SPEC_HANKEL section 10 (added after the full run was seen): exp1/hankel_analyze.py `whole` writes whole_kernel.json.
WHOLE_VIEWS = ("D", "out")
WHOLE_UNIT_KEYS = ("bank_alignment", "bank_procrustes", "output_alignment", "output_procrustes", "leading_energy_primary",
                   "leading_energy_output")   # leading_energy_*: share of each view's kernel in the modes the Procrustes null keeps
WHOLE_CELL_KEYS = ("alignment", "alignment_null_mean", "alignment_null_max", "alignment_null_at_or_above", "procrustes",
                   "procrustes_leading", "procrustes_leading_null_mean", "procrustes_leading_null_max",
                   "procrustes_leading_null_at_or_above")


M8_NULL = dict(draws=1000, seed=1)   # SPEC_HANKEL section 10: 1,000 draws, default_rng(1)
M8_MODES = 128                        # SPEC_HANKEL section 10: the Procrustes null uses the leading 128 weighted modes


def check_whole(W):
    """Refuse a whole_kernel.json whose values cannot be what hankel_analyze.py `whole` writes under SPEC_HANKEL section
    10: the specified null (draws, seed) and truncation; every value finite; alignments, cosines and energy shares in
    [0, 1] (1e-9 slack: both kernels are positive semidefinite); null counts integers in [0, draws]; null mean at most
    null max; and a count of zero exactly when the unrounded observation is above the largest draw (both statistics)."""
    nul = W.get("null", {})
    need(nul.get("draws") == M8_NULL["draws"] and nul.get("seed") == M8_NULL["seed"],
         f"whole_kernel.json: null {nul.get('draws')} draws, seed {nul.get('seed')}; SPEC_HANKEL section 10 says {M8_NULL}")
    need(W.get("procrustes_null_modes") == M8_MODES, f"whole_kernel.json: procrustes_null_modes is not {M8_MODES}")
    draws = nul["draws"]
    eps = 1e-9
    for u, blocks in W.get("units", {}).items():
        for b, x in blocks.items():
            need(all(isinstance(x.get(k), (int, float)) and math.isfinite(x[k]) for k in WHOLE_UNIT_KEYS), f"whole_kernel.json: {u}/{b} lacks a value")
            need(all(-eps <= x[k] <= 1 + eps for k in WHOLE_UNIT_KEYS),
                 f"whole_kernel.json: {u}/{b} has a value out of range")
    for view, table in W.get("cross", {}).items():
        for pair, row in table.items():
            for bb, c in row.items():
                where = f"whole_kernel.json: {view}/{pair}/{bb}"
                need(all(k in c and isinstance(c[k], (int, float)) and math.isfinite(c[k]) for k in WHOLE_CELL_KEYS), f"{where} lacks a value")
                for k in ("alignment_null_at_or_above", "procrustes_leading_null_at_or_above"):
                    need(isinstance(c[k], int) and 0 <= c[k] <= draws, f"{where}: {k} is not a count of the {draws} draws")
                for k in ("alignment", "alignment_null_mean", "alignment_null_max", "procrustes", "procrustes_leading",
                          "procrustes_leading_null_mean", "procrustes_leading_null_max"):
                    need(-eps <= c[k] <= 1 + eps, f"{where}: {k} out of range")
                need(c["alignment_null_mean"] <= c["alignment_null_max"] + eps
                     and c["procrustes_leading_null_mean"] <= c["procrustes_leading_null_max"] + eps, f"{where}: null mean above null max")
                need((c["alignment_null_at_or_above"] == 0) == (c["alignment"] > c["alignment_null_max"])
                     and (c["procrustes_leading_null_at_or_above"] == 0) == (c["procrustes_leading"] > c["procrustes_leading_null_max"]),
                     f"{where}: a null count disagrees with its null max")


def whole_cells(A, ua, ub, view):
    """M8 cells of two units at matched relative depth (block i of one against block i of the other); [] when absent."""
    if A.whole is None:
        return []
    pair = "~".join(sorted([ua, ub]))
    row = A.whole["cross"].get(view, {}).get(pair)
    if row is None:
        return []
    first = pair.split("~")[0]
    keys = [f"{ba}x{bb}" if first == ua else f"{bb}x{ba}" for ba, bb in zip(A.blocks(ua), A.blocks(ub))]
    return [row[k] for k in keys] if all(k in row for k in keys) else []


def whole_missing(A):
    """What a complete M8 file lacks for this analysis: every analysed unit and block, and every pair of analysed units
    in both views at every matched relative depth."""
    if A.whole is None:
        return ["whole_kernel.json"]
    W, out = A.whole, []
    # exact key sets: no unit, block, view, pair or block pair missing, and none that is not this analysis's
    if set(W.get("units", {})) != set(A.units):
        out.append(f"units (whole_kernel.json has {sorted(W.get('units', {}))}, the analysis {sorted(A.units)})")
    out += [f"units/{u} blocks" for u in A.units if u in W.get("units", {}) and set(W["units"][u]) != set(A.blocks(u))]
    if set(W.get("cross", {})) != set(WHOLE_VIEWS):
        out.append(f"cross views {sorted(W.get('cross', {}))}, not {list(WHOLE_VIEWS)}")
    pairs = {"~".join(sorted([a, b])): (a, b) for i, a in enumerate(A.units) for b in A.units[i + 1:]}
    for view in WHOLE_VIEWS:
        table = W.get("cross", {}).get(view, {})
        out += [f"cross/{view}/{p} (not a pair of analysed units)" for p in sorted(set(table) - set(pairs))]
        for p, (a, b) in pairs.items():
            first, second = p.split("~")
            want = {f"{x}x{y}" for x, y in zip(A.blocks(first), A.blocks(second))}
            if set(table.get(p, {})) != want:
                out.append(f"cross/{view}/{p}")
    if A.whole.get("null", {}).get("kind") != A.results["null"]["kind"]:
        out.append("null.kind (not the document-trajectory null of results.json)")
    return out


# ------------------------------------------------------------------------------------------------ excluded units
# Which of hankel.py's TOL entries limits each recorded gate value (exp1/hankel.py, measure_unit: `limits = dict(...)`).
GATE_LIMIT = {"R": "R", "W": "W", "D": "D", "origin_W": "W", "permuted": "D", "shift": "shift", "store": "store"}
GATE_WORD = {"R": "replay against the intervention oracle, raw output", "W": "replay against the intervention oracle, write",
             "D": "replay against the intervention oracle, change from the separator",
             "origin_W": "replay against the oracle at the separator-only state", "permuted": "batched against one-at-a-time replay",
             "shift": "replay against the model's own next step", "store": "16-bit storage",
             "all_saved_finite": "every saved value finite"}


def exclusion(unit_dir: Path, tol: dict, stage: str):
    """The record of a unit whose run gates failed, from its own manifest.json: which gate values exceeded which limits
    (exp1/hankel.py's TOL), block by block, and the largest value of every gate that passed. Refuses a manifest that
    passed, or whose pass flags do not follow from its values and limits."""
    unit_dir = Path(unit_dir)
    path = unit_dir / "manifest.json"
    need(path.is_file(), f"--excluded {unit_dir}: no manifest.json")
    m = json.loads(path.read_text())
    unit = f"{m['checkpoint']}_{m['weights']}"
    need(m.get("passed") is False, f"--excluded {unit}: its manifest says the run gates passed; only a failed unit can be excluded")
    need(m.get("stage") == stage, f"--excluded {unit}: manifest stage {m.get('stage')!r}, not {stage!r}")
    failed, good, blocks_failed = [], {}, []
    for b in sorted(m["blocks"], key=int):
        g = m["blocks"][b]["gates"]
        bad = []
        for k, t in GATE_LIMIT.items():
            need(k in g, f"--excluded {unit}: block {b} has no gate value {k}")
            v, lim = float(g[k]), float(tol[t])
            if not (math.isfinite(v) and v <= lim):
                bad.append(dict(block=int(b), gate=k, what=GATE_WORD[k], value=v, limit=lim))
            else:
                good[k] = dict(gate=k, what=GATE_WORD[k], largest=max(v, good.get(k, {}).get("largest", 0.0)), limit=lim)
        if g.get("all_saved_finite") is not True:
            bad.append(dict(block=int(b), gate="all_saved_finite", what=GATE_WORD["all_saved_finite"], value=None, limit=None))
        need(bool(bad) == (g.get("passed") is False),
             f"--excluded {unit}: block {b}'s pass flag does not follow from its values and the limits in exp1/hankel.py")
        failed += bad
        if bad:
            blocks_failed.append(int(b))
    need(failed, f"--excluded {unit}: no gate value exceeds its limit")
    # gates that passed in every block, with their largest value over blocks
    passed_everywhere = [dict(good[k], blocks=len(m["blocks"])) for k in GATE_LIMIT if k in good and not any(f["gate"] == k for f in failed)]
    return dict(unit=unit, checkpoint=m["checkpoint"], weights=m["weights"], attempt=m["attempt"], model_id=m["model_id"],
                manifest=str(path), manifest_sha256=file_hash(path), blocks=sorted(int(b) for b in m["blocks"]),
                blocks_failed=blocks_failed, failed=failed, passed_everywhere=passed_everywhere,
                shift_cases=max(int(m["blocks"][b]["gates"].get("shift_cases", 0)) for b in m["blocks"]))


# ------------------------------------------------------------------------------------------------ what the run checks sampled
def run_checks(A, run_dir: Path):
    """From each analysed unit's own manifest (RUN_DIR/<unit>/manifest.json, the same attempt as results.json, gate values
    equal to results.json's): which cuts the intervention check (G2) sampled, and how many rows the next-step check (G3)
    sampled out of how many it could have. Both are samples; the locality-only rows had no G3 sample."""
    out, hashes = None, {}
    for u in A.units:
        path = Path(run_dir) / u / "manifest.json"
        need(path.is_file(), f"--run-dir: no {path}")
        m = json.loads(path.read_text())
        need(m["attempt"] == A.unit(u)["attempt"], f"--run-dir: {u} manifest is attempt {m['attempt']}, results.json has {A.unit(u)['attempt']}")
        hashes[u] = file_hash(path)
        for b in A.blocks(u):
            g = m["blocks"][b]["gates"]
            need(all(g[k] == A.unit(u)["blocks"][b]["gates"][k] for k in GATE_LIMIT),
                 f"--run-dir: {u} block {b} gate values differ from results.json")
            rec = dict(cuts=[c["cut"] for c in g["cases"]], shift_cases=g["shift_cases"])
            need(out is None or rec == out, f"--run-dir: {u} block {b} sampled other checks than the first unit")
            out = rec
    dense = m["plan"]["dense_docs"]
    eligible = sum(1 for t in A.cuts if t + 1 < A.const["LENGTH"] + 1)   # balanced rows with a recorded next input
    return dict(manifests=hashes, g2_cuts=[c for c in out["cuts"] if c > 0], g2_origin=0 in out["cuts"], g2_document=dense[0],
                g2_probes=A.const["GATE_PROBES"], g3_cases=out["shift_cases"], g3_eligible=eligible,
                locality_only_cuts=sorted({t for t in range(1, max(A.cuts) + 1)} - set(A.cuts)))


# ------------------------------------------------------------------------------------------------ spend
def spend(ledger: Path):
    """Totals from the launcher's ledger (estimates from container time at an assumed rate, not a bill)."""
    L = json.loads(Path(ledger).read_text())
    out = dict(path=str(ledger), sha256=file_hash(ledger), cap_total=float(L["caps"]["total"]), stages={})
    for c in L["calls"]:
        s = out["stages"].setdefault(c["stage"], dict(estimated=0.0, reserved_unused=0.0, units_passed=0, units_failed=0, calls_without_work=0))
        r = c.get("result")
        if r and r.get("estimated_usd") is not None:
            s["estimated"] += float(r["estimated_usd"])
            s["units_passed" if r.get("passed") else "units_failed"] += 1
        else:          # a call that never did work keeps its reservation in the ledger
            s["reserved_unused"] += float(c["reserved_usd"])
            s["calls_without_work"] += 1
    out["total_held"] = sum(s["estimated"] + s["reserved_unused"] for s in out["stages"].values())
    return out


# ------------------------------------------------------------------------------------------------ the pack
def pack(src: Path, probe: Path, out: Path, excluded=(), ledger: Path | None = None, run_dir: Path | None = None):
    A = Analysis(src, probe)
    A.excluded = [exclusion(d, A.const["TOL"], A.stage) for d in excluded]
    for e in A.excluded:
        need(e["unit"] not in A.results["units"], f"--excluded {e['unit']}: the unit is also in the analysis")
        need(e["unit"] in [f"{c}_{w}" for c in A.const["CHECKPOINTS"] for w in A.cfg["weights"]],
             f"--excluded {e['unit']}: not a unit of the {A.stage} stage")
    need(len({e["unit"] for e in A.excluded}) == len(A.excluded), "a unit is excluded twice")
    A.spend = spend(ledger) if ledger else None
    if ledger:   # every analysed unit and every excluded one is the ledger's record of this stage's run of it
        calls = json.loads(Path(ledger).read_text())["calls"]
        ran = {(c["unit"], c.get("attempt")): c.get("result") or {} for c in calls if c["stage"] == A.stage}
        for u in A.units:
            need(ran.get((u, A.unit(u)["attempt"]), {}).get("passed") is True,
                 f"{u}: attempt {A.unit(u)['attempt']} is not a passed {A.stage} run in {ledger}")
        for e in A.excluded:
            need(ran.get((e["unit"], e["attempt"]), {}).get("passed") is False,
                 f"--excluded {e['unit']}: attempt {e['attempt']} is not a failed {A.stage} run in {ledger}")
    A.code_dirty = dirty()
    A.checks = run_checks(A, run_dir) if run_dir else None
    cps, R = A.const["CHECKPOINTS"], A.results
    n = len(A.docs)
    final = Path(out)
    if final.exists():
        need((final / "meta.json").is_file() and json.loads((final / "meta.json").read_text()).get("schema") == SCHEMA,
             f"{final} exists and is not a previous pack; refusing to replace it")
    out = final.parent / (final.name + ".partial")       # written here, moved into place only when complete
    if out.exists():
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
               **{f"{u}.npz": file_hash(A.src / f"{u}.npz") for u in A.units}, "probe.json": file_hash(A.probe_path),
               **({"whole_kernel.json": file_hash(A.src / "whole_kernel.json")} if A.whole is not None else {})}
    files = {p.relative_to(out).as_posix(): dict(bytes=p.stat().st_size, sha256=file_hash(p))
             for p in sorted(out.rglob("*")) if p.is_file()}
    meta = dict(schema=SCHEMA, stage=A.stage, source_dir=str(A.src), sources=sources, code_sha256=code_hash(),
                spec_sha256=file_hash(SPEC), modes=MODES, origins=list(ORIGINS), depths=list(DEPTHS),
                depth_words=list(DEPTH_WORDS), tail=TAIL, tie=TIE, null=NULL,
                checkpoints=A.checkpoints, weights=A.weights, units=units_meta,
                rows=dict(documents=A.docs, cuts=A.cuts), documents=documents, mode_table=modes,
                null_kind=R["null"]["kind"], null_exhaustive=R["null"]["exhaustive"], null_draws=R["null"]["draws"],
                excluded_units=A.excluded, spend=A.spend, code_dirty=A.code_dirty,
                run_checks={k: v for k, v in (A.checks or {}).items() if k != "locality_only_cuts"} or None, files=files)
    meta.update(completeness(A))
    write_json(out / "meta.json", meta)
    if final.exists():
        shutil.rmtree(final)
    out.rename(final)
    return meta


def completeness(A):
    """What a complete pack of this stage holds: every checkpoint of exp1/hankel.py with every weight of the stage, all
    their blocks, both origins, and every cross-checkpoint grid. Missing parts are listed (a release refuses them)."""
    cps, R = A.const["CHECKPOINTS"], A.results
    want = [f"{c}_{w}" for c in cps for w in A.cfg["weights"]]
    excluded = [e["unit"] for e in A.excluded]
    missing = [u for u in want if u not in R["units"] and u not in excluded]   # absent with no record of a failed run
    pairs = ["~".join(sorted(p)) for i, a in enumerate(A.units) for p in [(a, b) for b in A.units[i + 1:]]]
    absent = [f"{k}/{p}" for k in ("D_dot|given", "D_dot|average", "out|given", "out|average", "cut_average")
              for p in pairs if p not in R["cross"].get(k, {})]
    gates = [f"{u}/{b}" for u in A.units for b in A.blocks(u) if A.unit(u)["blocks"][b]["gates"].get("passed") is not True]
    whole = whole_missing(A)
    return dict(expected_units=want, missing_units=missing, missing_cross=absent, failed_gates=gates, missing_whole=whole,
                complete=not (missing or absent or gates or whole))   # excluded units (excluded_units) do not count as missing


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


def pairs_of(A, cls):
    """Unordered pairs of present units of one kind: TT (both trained), TR (one of each), RR (both random weights)."""
    kind = lambda u: "T" if A.unit(u)["weights"] == "trained" else "R"
    return [(a, b) for i, a in enumerate(A.units) for b in A.units[i + 1:] if "".join(sorted(kind(a) + kind(b))) == "".join(sorted(cls))]


def matched(A, ua, ub, key, r):
    """The cross-checkpoint cells of two units at matched relative depth (block i of one against block i of the other)."""
    pair = "~".join(sorted([ua, ub]))
    first = pair.split("~")[0]
    grid = A.results["cross"][key].get(pair)
    if grid is None:          # absent grid (an incomplete pack; listed in missing_cross)
        return []
    return [grid[f"{ba}x{bb}" if first == ua else f"{bb}x{ba}"][r] for ba, bb in zip(A.blocks(ua), A.blocks(ub))]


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
    # 7. M7: shares of the variation between documents and between cuts, against the unstructured level. Lead figures:
    # the answer table and the block's output, trained beside random weights; the three views (trained) in a detail.
    excl = {e["checkpoint"]: e for e in A.excluded if e["weights"] == "init"}
    for label, word in (("document", "documents"), ("cut", "cuts")):
        share = lambda u, name: [blk(u, b)["M7_group_shares"][name][label]["share"] for b in A.blocks(u)] if u else [None] * 5
        tops = [v for u in A.units for name in ("D_dot", "out", "write") for v in share(u, name) if v is not None]
        yr = [0, 1] if label == "document" else [0, min(1, math.ceil(max(tops) * 20 + 0.5) / 20)]
        panels, views = [], []
        for c in A.checkpoints:
            ut, ui = A.find(c, "trained"), A.find(c, "init")
            u = ut or ui
            unstr = blk(u, A.blocks(u)[0])["M7_group_shares"]["D_dot"][label]["unstructured"]
            name = model_name(A.const["CHECKPOINTS"][c]["id"])
            note = (" · random weights: excluded (failed a run check)" if c in excl else
                    " · random weights: not in this data" if not ui else "")
            panels.append(dict(title=name, sub=f"line: no structure, {fmt(unstr, None, True)}{note}", refline={"y": unstr}, series=[
                dict(name="answer table, trained", color="ink", values=share(ut, "D_dot")),
                dict(name="answer table, random weights", color="ink", marker="diamond", values=share(ui, "D_dot")),
                dict(name="block's output, trained", color="mute", values=share(ut, "out")),
                dict(name="block's output, random weights", color="mute", marker="diamond", values=share(ui, "out"))]))
            if ut:
                views.append(dict(title=series_name(A, ut), sub=f"line: no structure, {fmt(unstr, None, True)}", refline={"y": unstr}, series=[
                    dict(name="answer table (this study)", color="ink", values=share(ut, "D_dot")),
                    dict(name="block's output", color="mute", marker="diamond", values=share(ut, "out")),
                    dict(name="block's write (output − input)", color="mute2", marker="diamond", values=share(ut, "write"))]))
        common = dict(categories=depth_cats(), interval=False, cols=3, mobile_stack=True, ylabel=f"share of the variation between {word}",
                      yrange=yr, fmt="pct", xname=xname, xlabel="relative depth of the block")
        charts[f"m7_{label}"] = dict(panels=panels, **common)
        charts[f"m7_{label}_views"] = dict(panels=views, **common)
    # 3b. locality in random weights (same layout as m4)
    panels = []
    for c in A.checkpoints:
        u = A.find(c, "init")
        if not u:
            continue
        series = []
        for i in (0, 2, 4):
            b = A.blocks(u)[i]
            L = blk(u, b)["M4_locality"]
            series.append(dict(name=f"depth {DEPTHS[i]}: same document", y=[L["within_document"][k] for k in offs], color=seqroles[i], dots=True))
            series.append(dict(name=f"depth {DEPTHS[i]}: other document, same cuts", y=[L["other_document_same_cuts"][k] for k in offs], color=seqroles[i], dash="dot"))
        panels.append(dict(title=series_name(A, u), sub=f"blocks {', '.join(A.blocks(u)[i] for i in (0, 2, 4))}", x=list(range(len(offs))), series=series))
    if panels:
        charts["m4_init"] = dict(charts["m4"], panels=panels)
    # 6b. each model against its own random-weights twin, at matched depth (lead rank, average origin)
    panels = []
    for c in A.checkpoints:
        ut, ui = A.find(c, "trained"), A.find(c, "init")
        if not ut or not ui:
            continue
        cells = matched(A, ut, ui, "D_dot|average", RANK)
        if not cells:
            continue
        panels.append(dict(title=f"{series_name(A, ut)} and its random-weights twin", sub=f"blocks {', '.join(A.blocks(ut))}", series=[
            dict(name="the two checkpoints, same prefixes", color="accent", values=[x["overlap"] for x in cells], hollow=[x["flag"] for x in cells]),
            dict(name="documents permuted: average", color="mute", marker="diamond", values=[x["document_null_mean"] for x in cells]),
            dict(name="documents permuted: largest", color="mute2", marker="diamond", values=[x["document_null_max"] for x in cells]),
            dict(name="rows shuffled freely: average", color="mute2", values=[x["row_shuffle_mean"] for x in cells])]))
    if panels:
        charts["m6_twin"] = dict(charts["m6_D_dot_average_trained"], panels=panels, cols=2)
    # 6c. the summary of every matched-depth comparison, by kind of pair, rank and origin
    rows = []
    for cls, word in (("TT", "trained and trained"), ("TR", "trained and random weights"), ("RR", "random weights and random weights")):
        for key, oword in (("D_dot|average", "average prefix"), ("D_dot|given", "separator-only state")):
            cells = []
            for r in ("4", "8", "16"):
                cs = [x for ua, ub in pairs_of(A, cls) for x in matched(A, ua, ub, key, r)]
                ok = [x for x in cs if not x["flag"]]
                up = sum(x["overlap"] > x["document_null_max"] for x in ok)
                cells.append({"text": f"{len(ok)} of {len(cs)}" if cs else "n/a",
                              "small": (f"{up} above the largest re-pairing" if ok else "none readable") if cs else None, "muted": not ok})
            if any(c["text"] != "n/a" for c in cells):
                rows.append(dict(cells=[{"text": word}, {"text": oword}, *cells]))
    # the named sensitivities of SPEC_HANKEL section 2, beside the primary kernel (D, dot product)
    srows = []
    for u in A.units:
        for i, b in enumerate(A.blocks(u)):
            m = blk(u, b)
            cell = lambda v, d=None, pct=False: {"text": "n/a" if v is None else fmt(v, d, pct)}
            srows.append(dict(cells=[{"text": series_name(A, u)}, {"text": f"{b} ({DEPTHS[i]})"},
                                    cell(m["D_dot|average"]["modes_90"]), cell(m["D_eq|average"]["modes_90"]), cell(m["D_cos|average"]["modes_90"]),
                                    cell(m["D_dot|given"]["common_direction_share"], None, True), cell(m["W_dot|given"]["common_direction_share"], None, True),
                                    cell(m["R_dot|given"]["common_direction_share"], None, True)]))
    charts["sensitivity_table"] = dict(columns=[
        {"label": "checkpoint"}, {"label": "block", "sub": "(depth)"},
        {"label": "modes for 90%", "sub": "primary (any of the three origins)"}, {"label": "modes for 90%", "sub": "probe-equalised"},
        {"label": "modes for 90%", "sub": "cosine"}, {"label": "common direction", "sub": "origin: separator-only state"},
        {"label": "common direction", "sub": "origin: zero write"}, {"label": "common direction", "sub": "origin: raw output"}], rows=srows)
    charts["m6_summary"] = dict(columns=[{"label": "pair of models"}, {"label": "origin"}, {"label": "rank 4", "sub": "readable"},
                                         {"label": "rank 8", "sub": "readable"}, {"label": "rank 16", "sub": "readable"}], rows=rows)
    if A.whole is not None and not whole_missing(A):     # an incomplete M8 file is listed in missing_whole, not charted
        charts.update(m8_charts(A))
    return charts


CLASS_WORD = {"TT": "trained and trained", "TR": "trained and random weights", "RR": "random weights and random weights"}
VIEW_WORD = {"D": "answer table", "out": "block's output"}


def m8_charts(A):
    """M8 figures and tables, every value read from whole_kernel.json."""
    W, charts = A.whole, {}
    wu = lambda u, b: W["units"][u][b]

    def panel(ua, ub, view):
        cells = whole_cells(A, ua, ub, view)
        return dict(title=f"{series_name(A, ua)} and {series_name(A, ub)}", sub=f"blocks {', '.join(A.blocks(ua))} and {', '.join(A.blocks(ub))}",
                    series=[dict(name="the two models, same prefixes", color="accent", values=[c["alignment"] for c in cells]),
                            dict(name="documents re-paired: average", color="mute", marker="diamond", values=[c["alignment_null_mean"] for c in cells]),
                            dict(name="documents re-paired: largest", color="mute2", marker="diamond", values=[c["alignment_null_max"] for c in cells])])
    common = dict(categories=depth_cats(), interval=False, mobile_stack=True, ylabel="alignment of the whole kernels", yrange=[0, 1],
                  fmt="2f", xname="depth ", xlabel="relative depth of both blocks")
    charts["m8_cross_D"] = dict(panels=[panel(a, b, "D") for a, b in pairs_of(A, "TT") + pairs_of(A, "RR")], cols=4, **common)
    charts["m8_cross_D_TR"] = dict(panels=[panel(a, b, "D") for a, b in pairs_of(A, "TR")], cols=3, **common)
    charts["m8_cross_out"] = dict(panels=[panel(a, b, "out") for cls in ("TT", "RR", "TR") for a, b in pairs_of(A, cls)], cols=4, **common)
    charts["m8_units"] = dict(panels=[
        dict(title="The two probe banks", sub="bank A's kernel against bank B's",
             series=points_series(A, lambda u, b: wu(u, b)["bank_alignment"])),
        dict(title="Answer table against the block's output", sub="on the same prefixes",
             series=points_series(A, lambda u, b: wu(u, b)["output_alignment"]))],
        categories=depth_cats(), interval=False, cols=2, mobile_stack=True, ylabel="alignment of the whole kernels", yrange=[0, 1], fmt="2f",
        xname="depth ", xlabel="relative depth of the block")
    rows = []
    for u in A.units:
        for i, b in enumerate(A.blocks(u)):
            x = wu(u, b)
            rows.append(dict(cells=[{"text": series_name(A, u)}, {"text": f"{b} ({DEPTHS[i]})"}, {"text": fmt(x["bank_alignment"], 3)},
                                    {"text": fmt(x["bank_procrustes"], 3)}, {"text": fmt(x["output_alignment"], 3)},
                                    {"text": fmt(x["output_procrustes"], 3)}, {"text": fmt(x["leading_energy_primary"], None, True)},
                                    {"text": fmt(x["leading_energy_output"], None, True)}]))
    charts["m8_units_table"] = dict(columns=[
        {"label": "checkpoint"}, {"label": "block", "sub": "(depth)"}, {"label": "two banks", "sub": "alignment"},
        {"label": "two banks", "sub": "Procrustes cosine"}, {"label": "against the output", "sub": "alignment"},
        {"label": "against the output", "sub": "Procrustes cosine"},
        {"label": f"leading {W['procrustes_null_modes']} modes", "sub": "share of the answer table's variation"},
        {"label": f"leading {W['procrustes_null_modes']} modes", "sub": "share of the output's variation"}], rows=rows)
    rows = []
    rng = lambda xs, d=2: f"{fmt(min(xs), d)} to {fmt(max(xs), d)}" if xs else "n/a"
    for view in WHOLE_VIEWS:
        for cls in ("TT", "TR", "RR"):
            cs = [c for a, b in pairs_of(A, cls) for c in whole_cells(A, a, b, view)]
            if not cs:
                continue
            up = [c for c in cs if c["alignment"] > c["alignment_null_max"]]
            pu = sum(c["procrustes_leading"] > c["procrustes_leading_null_max"] for c in cs)
            rows.append(dict(cells=[{"text": VIEW_WORD[view]}, {"text": CLASS_WORD[cls]}, {"text": f"{len(up)} of {len(cs)}"},
                                    {"text": rng([c["alignment"] for c in cs])}, {"text": rng([c["alignment_null_mean"] for c in cs])},
                                    {"text": rng([c["alignment_null_max"] for c in cs])},
                                    {"text": rng([c["alignment"] - c["alignment_null_max"] for c in up], 3)},
                                    {"text": f"{pu} of {len(cs)}"}]))
    charts["m8_summary"] = dict(columns=[
        {"label": "kernel"}, {"label": "pair of models"}, {"label": "above the largest re-pairing", "sub": "alignment, matched depths"},
        {"label": "alignment", "sub": "the two models"}, {"label": "re-pairings", "sub": "average"}, {"label": "re-pairings", "sub": "largest"},
        {"label": "excess", "sub": "over the largest, where above"},
        {"label": "above the largest re-pairing", "sub": f"Procrustes cosine on the leading {W['procrustes_null_modes']} modes, against its own re-pairings"}],
        rows=rows)
    # every pair and depth: alignment with its re-pairings; Procrustes on the leading modes with its own re-pairings;
    # Procrustes over all modes (no re-pairing computed)
    rows = []
    for view in WHOLE_VIEWS:
        for cls in ("TT", "RR", "TR"):
            for a, b in pairs_of(A, cls):
                for i, c in enumerate(whole_cells(A, a, b, view)):
                    rows.append(dict(cells=[{"text": VIEW_WORD[view]}, {"text": f"{series_name(A, a)} and {series_name(A, b)}"},
                                            {"text": f"{A.blocks(a)[i]} and {A.blocks(b)[i]} ({DEPTHS[i]})"},
                                            {"text": fmt(c["alignment"], 3)}, {"text": fmt(c["alignment_null_mean"], 3)},
                                            {"text": fmt(c["alignment_null_max"], 3)}, {"text": fmt(c["alignment_null_at_or_above"])},
                                            {"text": fmt(c["procrustes_leading"], 3)}, {"text": fmt(c["procrustes_leading_null_mean"], 3)},
                                            {"text": fmt(c["procrustes_leading_null_max"], 3)},
                                            {"text": fmt(c["procrustes_leading_null_at_or_above"])}, {"text": fmt(c["procrustes"], 3)}]))
    d = W["null"]["draws"]
    charts["m8_cells_table"] = dict(columns=[
        {"label": "kernel"}, {"label": "pair of models"}, {"label": "blocks", "sub": "(depth)"},
        {"label": "alignment"}, {"label": "re-pairings", "sub": "average"}, {"label": "re-pairings", "sub": "largest"},
        {"label": "re-pairings at or above", "sub": f"of {d:,}"},
        {"label": "Procrustes cosine", "sub": f"leading {W['procrustes_null_modes']} modes"}, {"label": "its re-pairings", "sub": "average"}, {"label": "its re-pairings", "sub": "largest"},
        {"label": "its re-pairings at or above", "sub": f"of {d:,}"}, {"label": "Procrustes cosine", "sub": "all modes (no re-pairing)"}], rows=rows)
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
    f.add("m1.ceiling_average", min(blk(u, b)["D_dot|average"]["rank_ceiling"] for u in A.units for b in A.blocks(u)), source=f"{src} D_dot|average.rank_ceiling")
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
        f.span("m6.row_shuffle", [x["row_shuffle_mean"] for x in cells], 3, source=f"{src} cross.D_dot|average.*.{RANK}.row_shuffle_mean")
    describe_more(A, f)


def describe_more(A, f: Facts):
    """Facts for the full run: random weights beside trained, the cut share against its level, the cross-checkpoint
    summary by kind of pair, the excluded unit and the spend."""
    R, src = A.results, "results.json"
    blk = lambda u, b: R["units"][u]["blocks"][b]
    tr = [u for u in A.units if A.unit(u)["weights"] == "trained"]
    rw = [u for u in A.units if A.unit(u)["weights"] == "init"]
    name = lambda c: model_name(A.const["CHECKPOINTS"][c]["id"])
    both = [c for c in A.checkpoints if A.find(c, "trained") and A.find(c, "init")]
    twins = [(A.find(c, "trained"), A.find(c, "init")) for c in both]
    words = lambda xs: " and ".join([", ".join(xs[:-1]), xs[-1]] if len(xs) > 1 else xs) if xs else "none"
    f.add("random.models", words([name(c) for c in both]), source=f"{src} units (checkpoints with both weights)")
    f.add("random.n_models", len(both), source=f"{src} units")
    f.add("random.blocks", sum(len(A.blocks(ui)) for _, ui in twins), source=f"{src} units (random weights)")
    m7 = lambda u, b, name, label: blk(u, b)["M7_group_shares"][name][label]["share"]
    # M7, random weights beside trained (matched blocks: the same block of the same checkpoint)
    for label in ("document", "cut"):
        for view in ("D_dot", "out"):
            f.span(f"m7r.{label}.{view}", [m7(u, b, view, label) for u in rw for b in A.blocks(u)], None, True,
                   source=f"{src} M7_group_shares.{view}.{label}.share (random weights)")
    f.add("m7.doc_random_above_trained", sum(m7(ui, b, "D_dot", "document") > m7(ut, b, "D_dot", "document") for ut, ui in twins for b in A.blocks(ut)),
          source=f"{src} M7 document share, random weights > trained, same block")
    f.span("m7.matched.document.D_dot", [m7(ut, b, "D_dot", "document") for ut, _ in twins for b in A.blocks(ut)], None, True,
           source=f"{src} M7 document share (trained, checkpoints with a random-weights twin)")
    # cut share against its unstructured level, trained
    unstr = blk(tr[0], A.blocks(tr[0])[0])["M7_group_shares"]["D_dot"]["cut"]["unstructured"]
    cut = [(u, i, b, m7(u, b, "D_dot", "cut")) for u in tr for i, b in enumerate(A.blocks(u))]
    f.add("m7.cut.above_unstructured", sum(v > unstr for *_, v in cut), source=f"{src} M7 cut share > unstructured (trained)")
    f.span("m7.cut.first", [v for _, i, _, v in cut if i == 0], None, True, source=f"{src} M7 cut share, first block (trained)")
    f.span("m7.cut.last", [v for _, i, _, v in cut if i == 4], None, True, source=f"{src} M7 cut share, last block (trained)")
    f.add("m7.cut.last_below", sum(v < unstr for _, i, _, v in cut if i == 4), source=f"{src} M7 cut share < unstructured, last block (trained)")
    f.add("m7.cut.first_over_unstructured", max(v for _, i, _, v in cut if i == 0) / unstr, 1,
          source=f"{src} largest first-block cut share / unstructured (trained)")
    # M1: modes for 90%, average origin; trained beside random weights
    m90 = lambda u, b: blk(u, b)["D_dot|average"]["modes_90"]
    f.span("m1r.average.modes_90", [m90(u, b) for u in rw for b in A.blocks(u)], 0, source=f"{src} D_dot|average.modes_90 (random weights)")
    f.span("m1r.after_first.trained", [m90(ut, b) for ut, _ in twins for b in A.blocks(ut)[1:]], 0,
           source=f"{src} D_dot|average.modes_90, blocks after the first (trained, checkpoints with a twin)")
    f.span("m1r.after_first.random", [m90(ui, b) for _, ui in twins for b in A.blocks(ui)[1:]], 0,
           source=f"{src} D_dot|average.modes_90, blocks after the first (random weights)")
    for ut, ui in twins:
        c = A.unit(ut)["checkpoint"]
        f.add(f"m1r.first.{c}.trained", m90(ut, A.blocks(ut)[0]), source=f"{src} {ut} first block D_dot|average.modes_90")
        f.add(f"m1r.first.{c}.random", m90(ui, A.blocks(ui)[0]), source=f"{src} {ui} first block D_dot|average.modes_90")
    f.add("m1r.trained_more", sum(m90(ut, b) > m90(ui, b) for ut, ui in twins for b in A.blocks(ut)), source=f"{src} modes_90 trained > random, same block")
    f.span("m1.mamba_trained.average.modes_90", [m90(u, b) for u in tr if A.unit(u)["checkpoint"] == "mamba" for b in A.blocks(u)], 0,
           source=f"{src} mamba_trained D_dot|average.modes_90")
    # M3b: probe dependence of the differences between prefixes
    d3 = lambda u, b: blk(u, b)["M3b_probe_share_of_differences"]
    f.add("m3b.trained_half", sum(d3(u, b) >= 0.5 for u in tr for b in A.blocks(u)), source=f"{src} M3b_probe_share_of_differences >= 50% (trained)")
    f.add("m3b.trained_above_random", sum(d3(ut, b) > d3(ui, b) for ut, ui in twins for b in A.blocks(ut)), source=f"{src} M3b differences trained > random, same block")
    for _, ui in twins:
        c = A.unit(ui)["checkpoint"]
        f.span(f"m3b.random.{c}", [d3(ui, b) for b in A.blocks(ui)], None, True, source=f"{src} {ui} M3b_probe_share_of_differences")
        f.span(f"m3b.random.{c}.after_first", [d3(ui, b) for b in A.blocks(ui)[1:]], None, True, source=f"{src} {ui} M3b differences, blocks after the first")
        f.span(f"m5.random.{c}.distcorr", [blk(ui, b)["M5_out_distance_correlation"] for b in A.blocks(ui)], 2, source=f"{src} {ui} M5_out_distance_correlation")
        f.span(f"m2.random.{c}", [blk(ui, b)["M2_between_prefix_share"] for b in A.blocks(ui)], None, True, source=f"{src} {ui} M2_between_prefix_share")
    low = [(u, b) for u in tr for b in A.blocks(u) if d3(u, b) < 0.5]
    f.add("m3b.trained_below_half_where", "; ".join(f"{series_name(A, u)} block {b} ({fmt(d3(u, b), None, True)})" for u, b in low) or "none",
          source=f"{src} M3b_probe_share_of_differences < 50% (trained)")
    # M3: bank agreement in random weights, and the lead rank's readable count over every rank (trained)
    st = [blk(u, b)["M3_bank_stability"]["average"][RANK] for u in rw for b in A.blocks(u)]
    f.span("m3r.unflagged", [x["overlap"] for x in st if not x["flag"]], 3, source=f"{src} M3_bank_stability.average.{RANK}, unflagged (random weights)")
    f.add("m3r.flagged", sum(x["flag"] for x in st), source=f"{src} M3_bank_stability.average.{RANK}.flag (random weights)")
    st8 = [blk(u, b)["M3_bank_stability"]["average"]["first_8"][RANK] for u in tr for b in A.blocks(u)]
    f.span("m3.first8.unflagged", [x["overlap"] for x in st8 if not x["flag"]], 2, source=f"{src} M3_bank_stability.average.first_8.{RANK}, unflagged (trained)")
    f.add("m3r.where", " and ".join(sorted({model_name(A.const["CHECKPOINTS"][A.unit(u)["checkpoint"]]["id"]) for u in rw for b in A.blocks(u)
                                            if not blk(u, b)["M3_bank_stability"]["average"][RANK]["flag"]})) or "none",
          source=f"{src} M3_bank_stability.average.{RANK}, unflagged (random weights): checkpoints")
    f.add("m3.r16_unflagged", sum(not blk(u, b)["M3_bank_stability"]["average"]["16"]["flag"] for u in tr for b in A.blocks(u)),
          source=f"{src} M3_bank_stability.average.16, unflagged (trained)")
    # M4: locality in random weights
    offs = list(blk(A.units[0], A.blocks(A.units[0])[0])["M4_locality"]["within_document"])
    big = offs[-1]
    f.span("m4r.within_max", [blk(u, b)["M4_locality"]["within_document"][big] for u in rw for b in A.blocks(u)], 2, source=f"{src} M4_locality.within_document.{big} (random weights)")
    f.span("m4r.other_max", [blk(u, b)["M4_locality"]["other_document_same_cuts"][big] for u in rw for b in A.blocks(u)], 2, source=f"{src} M4_locality.other_document_same_cuts.{big} (random weights)")
    f.add("m4r.within_above_other", sum(blk(u, b)["M4_locality"]["within_document"][k] > blk(u, b)["M4_locality"]["other_document_same_cuts"][k]
                                        for u in rw for b in A.blocks(u) for k in offs if k != "0"), source=f"{src} M4_locality within > other (random weights)")
    loc = lambda u, b, k: blk(u, b)["M4_locality"]["within_document"][k]
    f.add("m4r.above_trained", sum(loc(ui, b, k) > loc(ut, b, k) for ut, ui in twins for b in A.blocks(ut) for k in offs if k != "0"),
          source=f"{src} M4 within-document similarity, random weights > trained, same block and offset")
    f.add("m4r.comparisons", sum(1 for u in rw for b in A.blocks(u) for k in offs if k != "0"), source=f"{src} M4_locality offsets > 0 (random weights)")
    # M5: overlap with the output, lead rank, random weights
    m5 = [blk(u, b)["M5_out|average"][RANK] for u in rw for b in A.blocks(u)]
    f.add("m5r.flagged", sum(x["flag"] for x in m5), source=f"{src} M5_out|average.{RANK}.flag (random weights)")
    f.add("m5r.cells", len(m5), source=f"{src} M5_out|average (random weights)")
    # M6: every matched-depth comparison by kind of pair, over ranks 4, 8, 16, for each origin
    for cls in ("TT", "TR", "RR"):
        for key, o in (("D_dot|average", "average"), ("D_dot|given", "given")):
            cs = [x for ua, ub in pairs_of(A, cls) for r in ("4", "8", "16") for x in matched(A, ua, ub, key, r)]
            ok = [x for x in cs if not x["flag"]]
            tag = f"m6s.{cls}.{o}"
            f.add(f"{tag}.cells", len(cs), source=f"{src} cross.{key}, matched depth, ranks 4/8/16 ({cls})")
            f.add(f"{tag}.unflagged", len(ok), source=f"{src} cross.{key} flag ({cls})")
            f.add(f"{tag}.above_max", sum(x["overlap"] > x["document_null_max"] for x in ok), source=f"{src} cross.{key} overlap > document_null_max, unflagged ({cls})")
            f.span(f"{tag}.overlap", [x["overlap"] for x in ok], 2, source=f"{src} cross.{key} overlap, unflagged ({cls})")
            f.span(f"{tag}.null_max", [x["document_null_max"] for x in ok], 2, source=f"{src} cross.{key} document_null_max, unflagged ({cls})")
        cells = [(ua, ub, i, r, x) for ua, ub in pairs_of(A, cls) for r in ("4", "8", "16")
                 for i, x in enumerate(matched(A, ua, ub, "D_dot|given", r)) if not x["flag"]]
        f.add(f"m6s.{cls}.given.readable_list", "; ".join(
            f"{fmt(x['overlap'], 2)} against {fmt(x['document_null_max'], 2)} (depth {DEPTHS[i]}, rank {r})" for _, _, i, r, x in cells) or "none",
            source=f"{src} cross.D_dot|given, matched depth, unflagged: overlap against its own document_null_max ({cls})")
        lead = [x for ua, ub in pairs_of(A, cls) for x in matched(A, ua, ub, "D_dot|average", RANK)]
        f.add(f"m6s.{cls}.lead.cells", len(lead), source=f"{src} cross.D_dot|average.*.{RANK}, matched depth ({cls})")
        f.add(f"m6s.{cls}.lead.flagged", sum(x["flag"] for x in lead), source=f"{src} cross.D_dot|average.*.{RANK}.flag ({cls})")
    f.add("m6s.ranks", "4, 8 and 16", source="hankel_analyze.RANKS")
    for cls in ("TT", "TR", "RR"):   # every pair of blocks (not only matched depth), both origins, ranks 4/8/16
        cs = [c[r] for ua, ub in pairs_of(A, cls) for key in ("D_dot|average", "D_dot|given")
              for c in R["cross"][key].get("~".join(sorted([ua, ub])), {}).values() for r in ("4", "8", "16")]
        ok = [x for x in cs if not x["flag"]]
        f.add(f"m6g.{cls}.cells", len(cs), source=f"{src} cross.D_dot|*, every block pair ({cls})")
        f.add(f"m6g.{cls}.unflagged", len(ok), source=f"{src} cross.D_dot|* flag, every block pair ({cls})")
        f.add(f"m6g.{cls}.above_max", sum(x["overlap"] > x["document_null_max"] for x in ok), source=f"{src} cross.D_dot|* overlap > document_null_max ({cls})")
    ca = [x for i, a in enumerate(A.units) for b in A.units[i + 1:] if "~".join(sorted([a, b])) in R["cross"]["cut_average"] for x in
          [R["cross"]["cut_average"]["~".join(sorted([a, b]))][f"{ba}x{bb}" if sorted([a, b])[0] == a else f"{bb}x{ba}"]["4"]
           for ba, bb in zip(A.blocks(a), A.blocks(b))]]
    f.span("m6.cut_average", [x["overlap"] for x in ca if not x["flag"]], 2, source=f"{src} cross.cut_average.*.4, matched depth, unflagged (every pair)")
    f.add("m6.cut_average.flagged", sum(x["flag"] for x in ca), source=f"{src} cross.cut_average.*.4.flag")
    f.add("m6.cut_average.cells", len(ca), source=f"{src} cross.cut_average, matched depth")
    per = {}
    for i, a in enumerate(A.units):          # per pair of units: readable comparisons and their smallest overlap
        for b in A.units[i + 1:]:
            key = "~".join(sorted([a, b]))
            if key in R["cross"]["cut_average"]:
                g = R["cross"]["cut_average"][key]
                per[key] = [x["4"]["overlap"] for x in (g[f"{ba}x{bb}" if sorted([a, b])[0] == a else f"{bb}x{ba}"]
                                                         for ba, bb in zip(A.blocks(a), A.blocks(b))) if not x["4"]["flag"]]
    f.add("m6.cut_average.pairs", len(per), source=f"{src} cross.cut_average: pairs of units")
    f.add("m6.cut_average.pairs_unreadable", sum(not v for v in per.values()), source=f"{src} cross.cut_average: pairs with no readable comparison")
    f.add("m6.cut_average.pair_min", min((min(v) for v in per.values() if v), default=0.0), 2, source=f"{src} cross.cut_average: smallest readable overlap of any pair")
    # sensitivities (SPEC_HANKEL section 2): other origins, probe-equalised, cosine
    every = [(u, b) for u in A.units for b in A.blocks(u)]
    same = lambda u, b, k: all(blk(u, b)[f"{x}|average"][k] == blk(u, b)[f"D_dot|average"][k] for x in ("W_dot", "R_dot"))
    f.add("sens.same_average", sum(same(u, b, "modes_90") and abs(blk(u, b)["W_dot|average"]["trace"] - blk(u, b)["D_dot|average"]["trace"])
                                   <= 1e-4 * blk(u, b)["D_dot|average"]["trace"] for u, b in every), source=f"{src} W_dot, R_dot, D_dot |average: modes_90 equal, trace equal to 1e-4")
    f.add("sens.blocks", len(every), source=src)
    for k, short in (("W_dot", "W"), ("R_dot", "R")):
        f.span(f"sens.common.{short}", [blk(u, b)[f"{k}|given"]["common_direction_share"] for u in tr for b in A.blocks(u)], None, True,
               source=f"{src} {k}|given.common_direction_share (trained)")
    for k, short in (("D_eq", "eq"), ("D_cos", "cos")):
        f.span(f"sens.{short}.modes_90", [blk(u, b)[f"{k}|average"]["modes_90"] for u in tr for b in A.blocks(u)], 0, source=f"{src} {k}|average.modes_90 (trained)")
        f.span(f"sens.{short}.ratio", [blk(u, b)[f"{k}|average"]["modes_90"] / blk(u, b)["D_dot|average"]["modes_90"] for u, b in every], 2,
               source=f"{src} {k}|average.modes_90 / D_dot|average.modes_90 (every unit)")
    f.add("sens.eq_dropped", sum(sum((blk(u, b)["eq_dropped_probes"] or {}).values()) for u, b in every), source=f"{src} eq_dropped_probes")
    # what the run checks sampled
    if A.checks:
        C = A.checks
        f.add("checks.g2_cuts", words([str(t) for t in C["g2_cuts"]]), source="<unit>/manifest.json blocks.*.gates.cases[].cut")
        f.add("checks.g2_n_cuts", len(C["g2_cuts"]), source="<unit>/manifest.json gates.cases")
        f.add("checks.g2_document", C["g2_document"], source="<unit>/manifest.json plan.dense_docs[0]")
        f.add("checks.g2_probes", C["g2_probes"], source="exp1/hankel.py run_unit(gate_probes=...)")
        f.add("checks.g2_locality_cuts", words([str(t) for t in C["g2_cuts"] if t not in A.cuts]) or "none",
              source="G2 cuts that are not balanced cuts")
        f.add("checks.g3_cases", C["g3_cases"], source=f"{src} blocks.*.gates.shift_cases")
        f.add("checks.g3_eligible", C["g3_eligible"], source=f"{src} cuts: balanced rows with a next input")
        f.add("checks.g3_every", round(C["g3_eligible"] / C["g3_cases"]), source="g3_eligible / g3_cases")
    # the excluded units, from their manifests
    f.add("excluded.n", len(A.excluded), source="meta.json excluded_units")
    f.add("excluded.units", words([f"{name(e['checkpoint'])} with {WEIGHT_WORD[e['weights']]}" for e in A.excluded]), source="meta.json excluded_units")
    for e in A.excluded:
        tag = f"excluded.{e['unit']}"
        f.add(f"{tag}.blocks_failed", words([str(b) for b in e["blocks_failed"]]), source=f"{e['unit']} manifest.json gates")
        f.add(f"{tag}.n_failed", len(e["blocks_failed"]), source=f"{e['unit']} manifest.json gates")
        for g in ("R", "W", "D"):
            vals = [x["value"] for x in e["failed"] if x["gate"] == g]
            f.add(f"{tag}.{g}.worst", f"{max(vals):.1e}".replace("e-0", "e-") if vals else "none", source=f"{e['unit']} manifest.json gates.{g}, largest failing")
            f.add(f"{tag}.{g}.limit", f"{A.const['TOL'][g]:.0e}".replace("e-0", "e-"), source="exp1/hankel.py TOL")
        ok = {x["gate"]: x for x in e["passed_everywhere"]}
        for g in ("shift", "permuted"):
            f.add(f"{tag}.{g}.largest", f"{ok[g]['largest']:.1e}".replace("e-0", "e-") if g in ok else "n/a", source=f"{e['unit']} manifest.json gates.{g}, largest")
        f.add(f"{tag}.shift_cases", e["shift_cases"], source=f"{e['unit']} manifest.json gates.shift_cases")
        f.add(f"{tag}.blocks", words([str(b) for b in e["blocks"]]), source=f"{e['unit']} manifest.json blocks")
    # spend (the launcher's ledger: estimates from container time at an assumed rate, not a bill)
    if A.spend:
        S = A.spend
        f.add("spend.total", S["total_held"], 2, source="exp1/runs/hankel_ledger.json, every call")
        f.add("spend.cap", S["cap_total"], 0, source="exp1/runs/hankel_ledger.json caps.total")
        for st, v in S["stages"].items():
            f.add(f"spend.{st}.estimated", v["estimated"], 2, source=f"exp1/runs/hankel_ledger.json {st} results.estimated_usd")
            f.add(f"spend.{st}.unused", v["reserved_unused"], 2, source=f"exp1/runs/hankel_ledger.json {st} calls that did no work, reserved_usd")
            f.add(f"spend.{st}.idle_calls", v["calls_without_work"], source=f"exp1/runs/hankel_ledger.json {st} calls that did no work")
    if A.whole is not None and not whole_missing(A):
        describe_m8(A, f)


def describe_m8(A, f: Facts):
    """Facts of M8 (SPEC_HANKEL section 10, post hoc), every one read from whole_kernel.json."""
    W, src = A.whole, "whole_kernel.json"
    wu = lambda u, b: W["units"][u][b]
    tr = [u for u in A.units if A.unit(u)["weights"] == "trained"]
    rw = [u for u in A.units if A.unit(u)["weights"] == "init"]
    every = [(u, b) for u in A.units for b in A.blocks(u)]
    f.add("m8.draws", W["null"]["draws"], source=f"{src} null.draws")
    f.add("m8.modes", W["procrustes_null_modes"], source=f"{src} procrustes_null_modes")
    for k, short in (("leading_energy_primary", "D"), ("leading_energy_output", "out")):
        f.span(f"m8.energy.{short}", [wu(u, b)[k] for u, b in every], None, True, source=f"{src} units.*.{k} (every unit)")
    # the two probe banks, and the answer table against the block's output (per block)
    f.span("m8.bank.trained", [wu(u, b)["bank_alignment"] for u in tr for b in A.blocks(u)], 3, source=f"{src} units.*.bank_alignment (trained)")
    f.span("m8.bank.procrustes.trained", [wu(u, b)["bank_procrustes"] for u in tr for b in A.blocks(u)], 2, source=f"{src} units.*.bank_procrustes (trained)")
    f.span("m8.bank.random", [wu(u, b)["bank_alignment"] for u in rw for b in A.blocks(u)], 3, source=f"{src} units.*.bank_alignment (random weights)")
    lo = min(((u, b) for u in tr for b in A.blocks(u)), key=lambda x: wu(*x)["bank_alignment"])
    f.add("m8.bank.trained_lowest_where", f"{series_name(A, lo[0])} block {lo[1]}", source=f"{src} units.*.bank_alignment, smallest (trained)")
    nxt = sorted(wu(u, b)["bank_alignment"] for u in tr for b in A.blocks(u))[1]
    f.add("m8.bank.trained_second", nxt, 3, source=f"{src} units.*.bank_alignment, second smallest (trained)")
    f.span("m8.out.trained", [wu(u, b)["output_alignment"] for u in tr for b in A.blocks(u)], 3, source=f"{src} units.*.output_alignment (trained)")
    f.span("m8.out.procrustes.trained", [wu(u, b)["output_procrustes"] for u in tr for b in A.blocks(u)], 2, source=f"{src} units.*.output_procrustes (trained)")
    for u in rw:
        c = A.unit(u)["checkpoint"]
        f.span(f"m8.out.random.{c}", [wu(u, b)["output_alignment"] for b in A.blocks(u)], 2, source=f"{src} units.{u}.*.output_alignment")
    olmo, pyt = A.find("olmo", "trained"), A.find("pythia", "trained")
    mid = A.blocks(olmo)[1:-1] if olmo else []
    if olmo:
        f.add("m8.olmo_middle.blocks", " and ".join([", ".join(mid[:-1]), mid[-1]]) if len(mid) > 1 else ", ".join(mid), source="olmo_trained blocks between its first and last")
        f.span("m8.out.olmo_middle", [wu(olmo, b)["output_alignment"] for b in mid], 3, source=f"{src} units.olmo_trained.<middle blocks>.output_alignment")
    # cross-checkpoint, matched relative depth, by kind of pair (alignment against its largest re-pairing)
    for view in WHOLE_VIEWS:
        for cls in ("TT", "TR", "RR"):
            cs = [(i, c) for a, b in pairs_of(A, cls) for i, c in enumerate(whole_cells(A, a, b, view))]
            up = [c for _, c in cs if c["alignment"] > c["alignment_null_max"]]
            tag, where = f"m8.{view}.{cls}", f"{src} cross.{view}, matched depth ({cls})"
            f.add(f"{tag}.cells", len(cs), source=where)
            f.add(f"{tag}.above", len(up), source=f"{where}: alignment > alignment_null_max")
            f.span(f"{tag}.obs", [c["alignment"] for _, c in cs], 2, source=f"{where}: alignment")
            f.span(f"{tag}.null_mean", [c["alignment_null_mean"] for _, c in cs], 2, source=f"{where}: alignment_null_mean")
            f.span(f"{tag}.null_max", [c["alignment_null_max"] for _, c in cs], 2, source=f"{where}: alignment_null_max")
            f.span(f"{tag}.excess", [c["alignment"] - c["alignment_null_max"] for c in up], 2, source=f"{where}: alignment − alignment_null_max, where above")
            f.add(f"{tag}.procrustes_above", sum(c["procrustes_leading"] > c["procrustes_leading_null_max"] for _, c in cs),
                  source=f"{where}: procrustes_leading > procrustes_leading_null_max")
            f.span(f"{tag}.procrustes", [c["procrustes"] for _, c in cs], 2, source=f"{where}: procrustes (full rank, no null)")
            for part, sel in (("first", lambda i: i == 0), ("after", lambda i: i > 0)):
                ps = [c for i, c in cs if sel(i)]
                pu = [c for c in ps if c["alignment"] > c["alignment_null_max"]]
                f.add(f"{tag}.{part}.cells", len(ps), source=f"{where}, {part} block")
                f.add(f"{tag}.{part}.above", len(pu), source=f"{where}, {part} block: alignment > alignment_null_max")
                f.span(f"{tag}.{part}.excess", [c["alignment"] - c["alignment_null_max"] for c in pu], 2,
                       source=f"{where}, {part} block: alignment − alignment_null_max, where above")
                f.span(f"{tag}.{part}.gap", [c["alignment"] - c["alignment_null_max"] for c in ps], 2,
                       source=f"{where}, {part} block: alignment − alignment_null_max, every cell")
    # like for like: the same two checkpoints trained and with random weights (answer table, matched depth)
    ex = lambda c: c["alignment"] - c["alignment_null_max"]
    for ca, cb in [(a, b) for i, a in enumerate(A.checkpoints) for b in A.checkpoints[i + 1:]]:
        t = [A.find(ca, "trained"), A.find(cb, "trained")]
        r = [A.find(ca, "init"), A.find(cb, "init")]
        if all(t) and all(r):
            T, Rr = whole_cells(A, *t, "D"), whole_cells(A, *r, "D")
            tag = f"m8.D.same.{ca}_{cb}"
            f.add(f"{tag}.depths", len(T), source=f"{src} cross.D, {ca} and {cb}, matched depth")
            f.add(f"{tag}.random_higher", sum(y["alignment"] > x["alignment"] for x, y in zip(T, Rr)),
                  source=f"{src} cross.D: alignment, random-weights pair > trained pair, same depth")
            f.add(f"{tag}.trained_further", sum(ex(x) > ex(y) for x, y in zip(T, Rr)),
                  source=f"{src} cross.D: alignment − null max, trained pair > random-weights pair, same depth")
    lab = lambda u: ("trained " if A.unit(u)["weights"] == "trained" else "random-weights ") + model_name(A.const["CHECKPOINTS"][A.unit(u)["checkpoint"]]["id"])
    f.add("m8.D.RR.models", " and ".join(lab(u) for u in (pairs_of(A, "RR") or [()])[0]) or "none", source="units (random weights)")
    # the output view around trained OLMo's middle blocks: with every other model, and with trained Pythia
    if not (olmo and pyt and len(mid) > 1):     # a partial analysis: these facts are absent (the pack is incomplete anyway)
        return
    others = [u for u in A.units if u not in (olmo, pyt)]
    if not others:                            # a partial analysis: no third unit to compare with
        return
    f.add("m8.out_x.olmo_mid_others.names", " and ".join([", ".join(lab(u) for u in others[:-1]), lab(others[-1])]),
          source="units other than olmo_trained and pythia_trained")
    oc = [whole_cells(A, olmo, u, "out")[i] for u in others for i in range(1, len(A.blocks(olmo)) - 1)]
    f.add("m8.out_x.olmo_mid_others.cells", len(oc), source=f"{src} cross.out, olmo_trained middle blocks against every unit but pythia_trained")
    f.add("m8.out_x.olmo_mid_others.models", len(others), source="units other than olmo_trained and pythia_trained")
    f.span("m8.out_x.olmo_mid_others", [c["alignment"] for c in oc], 3, source=f"{src} cross.out alignment, olmo_trained middle blocks, other units")
    pc = whole_cells(A, olmo, pyt, "out")[1:-1]
    f.span("m8.out_x.olmo_pythia.obs", [c["alignment"] for c in pc], 2, source=f"{src} cross.out.olmo_trained~pythia_trained, middle depths: alignment")
    f.span("m8.out_x.olmo_pythia.null_mean", [c["alignment_null_mean"] for c in pc], 2, source=f"{src} cross.out.olmo_trained~pythia_trained, middle depths: null mean")
    f.span("m8.out_x.olmo_pythia.null_max", [c["alignment_null_max"] for c in pc], 2, source=f"{src} cross.out.olmo_trained~pythia_trained, middle depths: null max")
    f.add("m8.out_x.olmo_pythia.equal_2dp", sum(fmt(c["alignment"], 2) == fmt(c["alignment_null_max"], 2) for c in pc),
          source=f"{src} cross.out.olmo_trained~pythia_trained, middle depths: alignment and null max equal to two decimals")
    f.add("m8.out_x.olmo_pythia.not_above", sum(c["alignment"] <= c["alignment_null_max"] for c in pc),
          source=f"{src} cross.out.olmo_trained~pythia_trained, middle depths: alignment at or below null max")
    f.add("m8.out_x.olmo_pythia.reach", " and ".join([", ".join(str(c["alignment_null_at_or_above"]) for c in pc[:-1]),
                                                       str(pc[-1]["alignment_null_at_or_above"])]),
          source=f"{src} cross.out.olmo_trained~pythia_trained, middle depths: alignment_null_at_or_above")
    f.add("m8.out_x.olmo_pythia.depths", ", ".join(DEPTHS[1:-1][:-1]) + " and " + DEPTHS[1:-1][-1], source="pack_hankel.DEPTHS, middle depths")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("analysis", type=Path)
    ap.add_argument("probe", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--excluded", type=Path, action="append", default=[],
                    help="the fetched directory (with manifest.json) of a unit whose run gates failed; it is recorded as excluded")
    ap.add_argument("--run-dir", type=Path, help="the fetched run directory holding <unit>/manifest.json (what the checks sampled)")
    ap.add_argument("--ledger", type=Path, default=ROOT / "exp1" / "runs" / "hankel_ledger.json", help="the launcher's ledger (spend)")
    a = ap.parse_args()
    try:
        meta = pack(a.analysis, a.probe, a.out, a.excluded, a.ledger, a.run_dir)
    except PackError as e:
        sys.exit(f"pack_hankel: {e}")
    total = sum(v["bytes"] for v in meta["files"].values())
    print(f"pack_hankel: {meta['stage']}, {len(meta['units'])} units, {len(meta['rows']['documents'])} rows, "
          f"{total / 1e6:.2f} MB in {len(meta['files']) + 1} files -> {a.out}")


if __name__ == "__main__":
    main()
