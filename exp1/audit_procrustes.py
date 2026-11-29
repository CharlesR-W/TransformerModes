"""Independent NumPy audit of SPEC_DEPTH_PROCRUSTES.md and its release/site pairing.

Run from the repository with OPENBLAS_NUM_THREADS=3 nice uv run --with numpy
python exp1/audit_procrustes.py (on one command line). No pipeline imports.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import sys

# Set before loading NumPy, also when invoked without environment flags.
os.environ["OPENBLAS_NUM_THREADS"] = "3"
os.environ["OMP_NUM_THREADS"] = "3"
os.environ["MKL_NUM_THREADS"] = "3"
import numpy as np

REPO = Path(__file__).resolve().parents[1]
SPEC = REPO / "SPEC_DEPTH_PROCRUSTES.md"
PIPE = REPO / "exp1/procrustes_depth.py"
TAB = REPO / "site/depth_tab.html"
JS = REPO / "site/js/depth.js"
GATE = REPO / "site/build_site.py"
MODELS = ("pythia", "olmo")
SETS = ("doc00", "doc01", "doc02", "doc04", "pairA", "pairB", "d04", "d08", "d16", "d32", "rand")
STRENGTHS = ("tstar", "tstar_div16")
PANELS = ("natural", "random", "shuffled")
COHORTS = ("in_set", "seen_sequence_new_position", "unseen_sequence")
KS = (8, 16, 64)
DRAWN_K = (8, 16)
L = 17
DRAWS = 20
SPLIT, FREE, SAME = 20261130, 20261131, 20261132
WEAK = .05
ABS_TOL, REL_TOL = 1e-9, 1e-6
# Independent identities allow the order of two float32 roundings, not a
# user-facing residual tolerance. k <= 64, with measured Gram errors also
# reported. This is a few float32 eps, rather than a float64 equality test.
F32_TOL = 5e-7
ORTH_TOL = 5e-13
SCHEMA = "depth-procrustes-v1"
FIT_FILES = ("facts.json", "meta.json", "procrustes.json")


def digest(b):
    return hashlib.sha256(b).hexdigest()


def file_sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def canonical(obj):
    return digest(json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii"))


def parse(raw):
    def strict(pairs):
        out = dict(pairs)
        if len(out) != len(pairs):
            raise ValueError("duplicate JSON key")
        return out

    def bad(constant):
        raise ValueError(f"invalid JSON constant {constant}")

    return json.loads(raw, object_pairs_hook=strict, parse_constant=bad)


def read(p):
    return parse(p.read_bytes())


class Checks:
    def __init__(self):
        self.groups = {}

    def row(self, name):
        return self.groups.setdefault(name, dict(name=name, passed=True, compared=0, failures=0, examples=[]))

    def require(self, name, ok, path, detail=None):
        row = self.row(name)
        row["compared"] += 1
        if not ok:
            row["passed"] = False
            row["failures"] += 1
            if len(row["examples"]) < 12:
                row["examples"].append(dict(path=path, detail=detail))

    def error(self, name, value, limit, path):
        row = self.row(name)
        finite = math.isfinite(value) and math.isfinite(limit)
        if finite and ("max_abs_error" not in row or value > row["max_abs_error"]):
            row.update(max_abs_error=value, max_abs_error_at=path)
        if finite and limit > 0 and value / limit > row.get("max_fraction_of_tolerance", -1):
            row.update(max_fraction_of_tolerance=value / limit, closest_to_limit_at=path, limit_there=limit)
        self.require(name, finite and value <= limit, path, f"error {value:.16g}, limit {limit:.16g}")

    def compare(self, name, actual, expected, path, *, exact=False):
        if isinstance(expected, dict):
            self.require(name, type(actual) is dict, path, "not an object")
            if type(actual) is not dict:
                return
            self.require(name, actual.keys() == expected.keys(), path,
                         {"missing": sorted(expected.keys() - actual.keys()), "extra": sorted(actual.keys() - expected.keys())})
            for key in expected:
                if key in actual:
                    self.compare(name, actual[key], expected[key], f"{path}/{key}", exact=exact)
        elif isinstance(expected, list):
            self.require(name, type(actual) is list and len(actual) == len(expected), path, "array type/length")
            if type(actual) is list:
                for i, (a, e) in enumerate(zip(actual, expected)):
                    self.compare(name, a, e, f"{path}/{i}", exact=exact)
        elif type(expected) is float and not exact:
            if type(actual) not in (float, int):
                self.require(name, False, path, f"not a number: {actual!r}")
            else:
                self.error(name, abs(actual - expected), ABS_TOL + REL_TOL * abs(expected), path)
        else:
            self.require(name, type(actual) is type(expected) and actual == expected, path,
                         f"actual {actual!r}, expected {expected!r}")


class Inputs:
    """Authenticate and parse the same bytes, opening one unit file at a time."""
    def __init__(self, root, audit):
        self.root, self.audit, self.done, self.used = root, audit, {}, {}

    def bytes(self, path, unit=None):
        rel = path if unit is None else f"{unit}/{path}"
        raw = (self.root / rel).read_bytes()
        sha = digest(raw)
        self.used[rel] = sha
        if unit is not None:
            if unit not in self.done:
                self.done[unit] = read(self.root / unit / "done.json")
                d = self.done[unit]
                # Unlike the fit audit inventory, depth unit digests include
                # a trailing newline in their compact JSON representation.
                serialized = json.dumps(d["files"], sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
                self.audit.require("unit_done_inventory", digest(serialized.encode()) == d["outputs_sha256"], unit)
            self.audit.require("unit_file_hashes", self.done[unit]["files"].get(path) == sha, rel)
        return raw

    def data(self, path, unit=None):
        return parse(self.bytes(path, unit))

    def array(self, path, unit, n, fmt):
        buf = io.BytesIO(self.bytes(path, unit))
        with buf:
            if fmt == "modes":
                a = np.load(buf, allow_pickle=False)
                self.audit.require("source_types_and_shapes", a.shape == (L, n, 64) and a.dtype == np.float32, f"{unit}/{path}")
                self.audit.require("source_types_and_shapes", np.isfinite(a).all(), f"{unit}/{path}:finite")
                return np.ascontiguousarray(a, dtype=np.float64)
            with np.load(buf, allow_pickle=False) as z:
                self.audit.require("source_types_and_shapes", set(STRENGTHS) <= set(z.files), f"{unit}/{path}:coordinate keys")
                out = {t: z[t] for t in STRENGTHS}
            for t, a in out.items():
                self.audit.require("source_types_and_shapes", a.shape == (L, n, 64) and a.dtype == np.float32, f"{unit}/{path}:{t}")
            return out


def permutations(ids, audit, tag):
    n = len(ids)
    p = np.random.default_rng(SPLIT).permutation(n)
    halves = tuple(np.sort(x) for x in (p[:n // 2], p[n // 2:]))
    rows = np.arange(n)
    audit.require("derived_splits_and_permutations", np.array_equal(np.sort(p), rows), tag + "/split")
    groups = defaultdict(list)
    for i, token in enumerate(ids):
        groups[int(token)].append(i)
    repeated = [np.array(v) for _, v in sorted(groups.items()) if len(v) > 1]
    r_free, r_same = np.random.default_rng(FREE), np.random.default_rng(SAME)
    free, same = [], []
    for draw in range(DRAWS):
        free.append(r_free.permutation(n))
        within = rows.copy()
        for g in repeated:
            within[g] = g[r_same.permutation(g.size)]
        same.append(within)
        audit.require("derived_splits_and_permutations", np.array_equal(np.sort(free[-1]), rows), f"{tag}/free/{draw}")
        audit.require("derived_splits_and_permutations",
                      np.array_equal(np.sort(within), rows) and np.array_equal(ids[within], ids), f"{tag}/same/{draw}")
    moves = int(np.count_nonzero(np.asarray(same) != rows))
    return halves, free, same, sum(map(len, repeated)) / n, moves / (DRAWS * n)


def power(x):
    return np.sum(x * x, axis=1)  # layer, mode


def solve(m):
    left, s, right_h = np.linalg.svd(m, full_matrices=False)
    return left @ right_h, s, left, right_h


def ratios(num, da, db):
    def normalized(p):
        return dict(layers=[float(a / b) if b > 0 else None for a, b in zip(num, p)],
                    stacked=float(num.sum() / p.sum()) if p.sum() > 0 else None)
    return {"ref_pythia": normalized(da), "ref_olmo": normalized(db)}


def differences(a, b, r):
    err = b @ r - a
    return np.sum(err * err, axis=(1, 2))


def fold_residuals(a_folds, a_pow, b, perm, halves, den):
    # Accumulate layerwise Gram cross blocks once at k=64. Every smaller k
    # is a leading block of exactly the same cross product. The evaluation
    # uses ||BR-A||² = ||A||² + ||B||² - 2 * <R, B' A>.
    m, energies_b = [], []
    for i, half in enumerate(halves):
        xb = np.take(b, perm[half], axis=1)
        m.append(xb.transpose(0, 2, 1) @ a_folds[i])
        energies_b.append(power(xb))
    out = {}
    for k in KS:
        numerator = np.zeros(L)
        for train, test in ((0, 1), (1, 0)):
            r, *_ = solve(m[train].sum(axis=0)[:k, :k])
            matched = (m[test][:, :k, :k] * r[None, :, :]).sum(axis=(1, 2))
            numerator += (a_pow[test][:, :k] + energies_b[test][:, :k]).sum(axis=1) - 2 * matched
        out[k] = ratios(numerator, *den[k])
    return out


def null_stats(draws, k):
    out = {}
    for ref in ("ref_pythia", "ref_olmo"):
        v = np.asarray([d[k][ref]["layers"] + [d[k][ref]["stacked"]] for d in draws])
        out[ref] = {}
        for key, stat in (("mean", np.mean), ("minimum", np.amin), ("maximum", np.amax)):
            s = stat(v, axis=0).tolist()
            out[ref][key] = dict(layers=s[:-1], stacked=s[-1])
    return out


def quantize_decode(audit, depth, model, s, t, x):
    unit = f"u/{model}/{s}/{t}"
    f = read(depth / f"{unit}.json")["files"]["set"]
    n = x.shape[1]
    audit.require("depth_set_schema", f["path"] == f"{unit}/set.bin" and f["shape"] == [L, n, 16]
                  and f["rows"] == n and f["withheld_modes"] == [], unit)
    q = np.fromfile(depth / f["path"], dtype=np.int8).reshape(L, n, 16)
    sc = np.asarray(f["scales"], dtype=np.float64)[:, None, :]
    abs_x = np.abs(x[:, :, :16])
    audit.require("depth_set_scales_and_encoding", np.array_equal(sc[:, 0, :], abs_x.max(axis=1)), unit + "/scales")
    frac = np.divide(abs_x, sc, out=np.zeros_like(abs_x), where=sc > 0)
    q_expected = np.sign(x[:, :, :16]) * np.rint(127 * np.sqrt(frac))
    audit.require("depth_set_scales_and_encoding", np.array_equal(q, q_expected), unit + "/all bytes")
    precast = np.sign(q) * q.astype(np.int32) ** 2 * (sc / (127 * 127))
    dec = precast.astype(np.float32)  # Coords.column() writes to a Float32Array
    # Bound chosen from the half-width of a quantization bin, not residuals:
    # |sqrt(|x|/sc)-|q|/127| <= 0.5/127, so squaring gives
    # 2*d*sqrt(|x|*sc)+d²*sc. Add single-storage roundoff and numerical slack.
    d = .5 / 127
    err = 2 * d * np.sqrt(abs_x * sc) + d * d * sc
    err += (2.0 ** -24 + 4 * np.finfo(float).eps) * np.abs(precast) + 2.0 ** -150
    return dec, err


def js_rotate(x, r):
    out = np.zeros(x.shape, dtype=np.float32)
    for j, row in enumerate(r):
        # JS uses a double product and addition, then rounds on each store.
        out = (out + x[:, :, j, None].astype(np.float64) * row).astype(np.float32)
    return out.astype(np.float64)


def browser_residuals(audit, tag, ab, eb, r, saved, info):
    a, b = ab
    for src, target, err_src, err_tgt, matrix, ref in (
        (b, a, eb[1], eb[0], r, "ref_pythia"), (a, b, eb[0], eb[1], r.T, "ref_olmo")
    ):
        y = js_rotate(src, matrix)
        x = target.astype(np.float64)
        num = np.square(y - x).sum(axis=(1, 2))
        den = np.square(x).sum(axis=(1, 2))
        # A float32 multiply-accumulate here rounds only stores. Bound absolute
        # accumulated roundoff by gamma_k times the sum of absolute terms;
        # its Frobenius norm is <= gamma_k * sqrt(k) * ||decoded source||_F.
        k = r.shape[0]
        gamma = k * 2.0 ** -24 / (1 - k * 2.0 ** -24)
        src_norm = np.sqrt(np.square(src.astype(np.float64)).sum(axis=(1, 2)))
        es = np.sqrt(np.square(err_src).sum(axis=(1, 2)))
        et = np.sqrt(np.square(err_tgt).sum(axis=(1, 2)))
        en = es + et + gamma * np.sqrt(k) * src_norm
        # Work backward from decoded norms: ||z+e||²-||z||² is bounded by
        # ||e||*(2||z||+||e||). For r_full=N_full/D_full, combine bounds as
        # |r_dec-r_full| <= (|N_dec-N_full|+r_full |D_dec-D_full|)/D_dec.
        for index in [None, *range(L)]:
            p = f"{tag}/{ref}/" + ("stacked" if index is None else str(index))
            if index is None:
                nn, dd = num.sum(), den.sum()
                e_n, e_d = np.linalg.norm(en), np.linalg.norm(et)
                expected = saved[ref]["stacked"]
                group = "browser_stacked_residual"
            else:
                nn, dd, e_n, e_d = num[index], den[index], en[index], et[index]
                expected = saved[ref]["layers"][index]
                group = "browser_layer_residual"
            observed = nn / dd
            limit = (e_n * (2 * np.sqrt(nn) + e_n) + expected * e_d * (2 * np.sqrt(dd) + e_d)) / dd + 1e-12
            diff = abs(observed - expected)
            audit.error(group, float(diff), float(limit), p)
            if index is None and diff > info.get("max_abs_error", -1):
                info.update(max_abs_error=float(diff), at=p, tolerance_there=float(limit),
                            decoded=float(observed), full_precision=expected)
            if index is not None and diff > info.get("max_layer_abs_error", -1):
                info.update(max_layer_abs_error=float(diff), layer_at=p, layer_tolerance_there=float(limit),
                            layer_decoded=float(observed), layer_full_precision=expected)
        clipped = np.count_nonzero((np.abs(y[:, :, 0]) > np.abs(x[:, :, 0]).max()) |
                                   (np.abs(y[:, :, 1]) > np.abs(x[:, :, 1]).max()))
        if clipped > info.get("max_clip_all_axis_limits", 0):
            info.update(max_clip_all_axis_limits=int(clipped), clipped_at=f"{tag}/{ref}")


def independent_facts(rel):
    """Rebuild the fact schema from release paths and display rules, not the pack."""
    table = {}

    def fact(name, value, source, style="number"):
        if style == "number":
            text = format(value, ".2f")
        elif style == "percent":
            text = format(value * 100, ".0f")
        elif style == "or":
            text = " or ".join(str(v) for v in value)
        elif style == "names":
            text = ", ".join(value) if value else "none"
        else:
            text = str(value)
        table[name] = dict(value=value, source=source, text=text)

    fact("k_view", rel["view_ks"], "view_ks", "or")
    fact("k_view_max", max(rel["view_ks"]), "view_ks", "plain")
    fact("n_draws", rel["n_draws"], "n_draws", "plain")
    fact("weak", rel["weak_threshold"], "weak_threshold")
    fact("sets", len(rel["sets"]), "sets", "plain")
    by = {(r["strength"], r["k"], r["set"]): r for r in rel["records"]}
    for t in STRENGTHS:
        for k in KS:
            prefix = f"{t}.k{k}."
            recs = [by[t, k, s] for s in rel["sets"]]
            for short, field in (("in_sample", "in_sample"), ("held_out", "held_out"),
                                 ("random", "random_matching"), ("same_id", "same_id")):
                is_measured = field == short and short != "same_id"
                subpath = "ref_pythia.stacked" if is_measured else "ref_pythia.mean.stacked"
                fullpath = field + "." + subpath
                scores = {}
                for r in recs:
                    value = r
                    for part in fullpath.split("."):
                        value = value[part]
                    s = r["set"]
                    scores[s] = value
                    if is_measured:
                        fact(prefix + s + "." + short, value, f"{s} {t} k={k} {fullpath}")
                for bound, reducer in (("min", min), ("max", max)):
                    which = reducer(scores, key=scores.get)
                    name = prefix + short + "." + bound
                    fact(name, scores[which], f"{bound} over sets of {fullpath}")
                    if is_measured:
                        fact(name + "_set", which, f"arg{bound} over sets of {fullpath}", "plain")
            gap = max(r["held_out"]["ref_pythia"]["stacked"] - r["in_sample"]["ref_pythia"]["stacked"] for r in recs)
            fact(prefix + "gap.max", gap, "max over sets of held_out - in_sample (ref_pythia, stacked)")
            for key, field in (("cuts", "cuts_band_any"), ("weak", "weak")):
                fact(prefix + key, sum(r[field] for r in recs), "count of sets with " + field, "plain")
    moved = {s: by["tstar", 8, s]["same_id"]["moved_share"] for s in rel["sets"]}
    for bound, reducer in (("min", min), ("max", max)):
        fact("moved." + bound, reducer(moved.values()), f"{bound} over sets of same_id.moved_share (percent)", "percent")
    few = [s for s, v in moved.items() if v < .5]
    fact("moved.few", len(few), "count of sets where same_id.moved_share < 0.5", "plain")
    fact("moved.few_sets", few, "sets where same_id.moved_share < 0.5", "names")
    rec = by["tstar", 16, "d32"]
    cohort = "seen_sequence_new_position"
    val = next(p for p in rec["placed"] if (p["panel"], p["cohort"]) == ("natural", cohort))
    fact("d32.natural_placed", val["residual"]["ref_pythia"]["stacked"],
         f"d32 tstar k=16 placed natural {cohort} ref_pythia.stacked")
    return table


def index(records, keys, audit, name):
    out = {}
    for r in records:
        key = tuple(r[k] for k in keys)
        audit.require(name, key not in out, str(key), "uniqueness")
        out[key] = r
    return out


def audit_pack(root, rel, fit_hashes, depth_meta_sha, audit, report):
    p = root / "site_procrustes"
    pack, facts, meta = (read(p / n) for n in ("procrustes.json", "facts.json", "meta.json"))
    audit.require("fit_pack_inventory_and_links", {f.name for f in p.iterdir()} == set(FIT_FILES), str(p))
    link = dict(release_sha256=file_sha(root / "procrustes.json"), depth_pack_meta_sha256=depth_meta_sha)
    source = {k: rel[k] for k in ("schema", "models", "reference_default", "ks", "view_ks", "split_seed",
                                  "perm_seed", "n_draws", "weak_threshold", "layers")}
    want = dict(source, **link, records=[{k: v for k, v in r.items() if k != "identities"} for r in rel["records"]])
    audit.compare("fit_pack_exact_release_projection", pack, want, "site_procrustes/procrustes.json", exact=True)
    listing = {n: dict(bytes=(p / n).stat().st_size, sha256=fit_hashes[f"site_procrustes/{n}"])
               for n in FIT_FILES if n != "meta.json"}
    audit.compare("fit_pack_inventory_and_links", meta,
                  dict(schema=SCHEMA, **link, spec_sha256=file_sha(SPEC), code_sha256=file_sha(PIPE), files=listing),
                  "site_procrustes/meta.json", exact=True)
    wanted_facts = independent_facts(rel)
    audit.compare("fit_pack_facts", facts, wanted_facts, "site_procrustes/facts.json", exact=True)
    src = TAB.read_text()
    names = re.findall(r"\{\{fact:x\.depthfit\.([^{}]*)\}\}", src)
    audit.require("tab_fact_placeholders", bool(names) and len(names) == src.count("{{fact:x.depthfit."), str(TAB),
                  "no placeholders or a malformed placeholder")
    for name in names:
        audit.require("tab_fact_placeholders", name in facts, name)
    report["coverage"].update(facts=len(wanted_facts), tab_placeholder_uses=len(names), tab_distinct_placeholders=len(set(names)))
    return pack


def audit_depth_pack(root, manifest, audit, report):
    depth = root / "site_depth"
    meta = read(depth / "meta.json")
    previous = read(root / "audit_depth/report.json")
    inv = previous["inventory"]
    actual = {"site_depth/" + p.relative_to(depth).as_posix(): file_sha(p) for p in depth.rglob("*") if p.is_file()}
    audit.require("paired_depth_prior_audit_inventory", previous["passed"] is True and bool(previous["checks"]), "prior audit")
    audit.compare("paired_depth_prior_audit_inventory", inv, dict(algorithm="sha256", files=actual, count=len(actual),
                  digest=canonical(actual)), "prior audit inventory", exact=True)
    listing = {name.removeprefix("site_depth/"): dict(sha256=sha, bytes=(root / name).stat().st_size)
               for name, sha in actual.items() if name != "site_depth/meta.json"}
    audit.compare("paired_depth_meta_inventory", meta["files"], listing, "paired depth inventory", exact=True)
    audit.require("paired_depth_meta_inventory", meta["manifest_sha256"] == file_sha(root / "manifest.json"), "manifest hash")
    rows, texts = read(depth / "rows.json"), read(depth / "texts.json")
    # Manifest uses integers for original texts and string keys for synthetic
    # ones. The site gives both kinds positional indices into rows.contexts.
    ctx = sorted(manifest["contexts"], key=lambda k: (k[0], int(k[1:])))
    context_values = [manifest["contexts"][k]["context"] for k in ctx]
    audit.compare("paired_depth_row_order", rows["contexts"], ctx, "context indices", exact=True)
    for kind in ("sets", "panels"):
        audit.require("paired_depth_row_order", rows[kind].keys() == manifest[kind].keys(), kind)
        for key, refs in manifest[kind].items():
            packed = rows[kind][key]
            retrieved = [[context_values[i], pos, texts["contexts"][ctx[i]]["ids"][pos - 1]] for i, pos in packed]
            audit.require("paired_depth_row_order", retrieved == refs, f"{kind}/{key}")
            report["coverage"]["depth_" + kind + "_rows"] += len(refs)
    cohort_code = {c: i for i, c in enumerate(rows["cohort_labels"])}
    audit.compare("paired_depth_row_order", rows["cohorts"],
                  {s: {p: [cohort_code[c] for c in cs] for p, cs in v.items()} for s, v in manifest["cohorts"].items()},
                  "cohort rows", exact=True)
    return depth


def audit_numbers(root, audit, report, fit_hashes):
    rd = Inputs(root, audit)
    rel = read(root / "procrustes.json")
    report["release_sha256"] = file_sha(root / "procrustes.json")
    coverage = report["coverage"]
    manifest, cross_raw = rd.data("manifest.json"), rd.data("cross.json")
    audit.require("release_schema", set(manifest["sets"]) == set(SETS) and set(manifest["panels"]) == set(PANELS), "manifest keys")
    want_header = dict(schema=SCHEMA, spec=SPEC.name, spec_sha256=file_sha(SPEC), code_sha256=file_sha(PIPE),
                       models=list(MODELS), reference_default="pythia", sets=list(SETS), strengths=list(STRENGTHS),
                       ks=list(KS), view_ks=list(DRAWN_K), split_seed=SPLIT, perm_seed=FREE, n_draws=DRAWS,
                       weak_threshold=WEAK, layers=L)
    audit.compare("release_schema", {k: v for k, v in rel.items() if k not in ("inputs", "records", "identity_worst")},
                  want_header, "release header", exact=True)
    pack = audit_pack(root, rel, fit_hashes, report["depth_pack_meta_sha256"], audit, report)
    depth = audit_depth_pack(root, manifest, audit, report)
    keys = ("set", "strength", "k")
    recs = index(rel["records"], keys, audit, "release_record_keys")
    packed = index(pack["records"], keys, audit, "fit_pack_record_keys")
    audit.require("release_record_keys", set(recs) == {(s, t, k) for s in SETS for t in STRENGTHS for k in KS}, "coverage")
    coverage["fit_records"] = len(recs)
    def model_construction(obj):
        return [r for r in obj["records"] if r["kind"] == "models" and r["panel"] == "construction"]

    pair_keys = ("set", "strength")
    cross = index(model_construction(cross_raw), pair_keys, audit, "cross_construction_records")
    shown_cross = index(model_construction(read(depth / "aggregates.json")["cross"]), pair_keys, audit, "cross_construction_records")
    audit.require("cross_construction_records", set(cross) == set(shown_cross) == {(s, t) for s in SETS for t in STRENGTHS}, "coverage")
    for key in cross:
        # The previously audited pack may add display fields; check the actual
        # published construction overlap, rank and flags in both sources.
        left, right = cross[key], shown_cross[key]
        for k in KS:
            p, q = left["scores"][str(k)]["stacked"], right["scores"][str(k)]
            audit.compare("cross_construction_records", {"overlap": p["overlap"], "cuts_band": p["cuts_band"]},
                          {"overlap": q["stacked"], "cuts_band": q["cuts_band"]}, f"{key}/k{k}", exact=True)
    worst = dict(identity=0., overlap=0., gram=0.)
    trial_rng = np.random.default_rng(998012)
    weakest = report["conditioning"]
    moved_by_set = {}
    for s in SETS:
        set_rows = manifest["sets"][s]
        n = len(set_rows)
        ids = np.asarray([r[2] for r in set_rows])
        halves, free, same, movable, moved = permutations(ids, audit, s)
        moved_by_set[s] = dict(movable_share=movable, moved_share=moved)
        units = {m: f"units/{m}/{s}" for m in MODELS}
        panel = {}
        for m in MODELS:
            panel[m] = {p: rd.array(f"panels/{p}.npz", units[m], len(manifest["panels"][p]), "panel") for p in PANELS}
        for t in STRENGTHS:
            tag = f"{s}/{t}"
            coord, cuts, withheld, dec, err = {}, {}, {}, {}, {}
            for m in MODELS:
                f = rd.data(f"{t}/facts.json", units[m])
                cuts[m] = f["cuts_band"]
                withheld[m] = f["extension"]["withheld"]
                audit.require("source_flag_consistency", len(withheld[m]) == 64 and all(type(w) is bool for w in withheld[m]),
                              f"{tag}/{m}/withheld")
                for k in KS:
                    band_cuts = any(b["first"] <= k < b["last"] for b in f["bands"])
                    audit.compare("source_flag_consistency", cuts[m][str(k)], band_cuts, f"{tag}/{m}/cut{k}", exact=True)
                for p in PANELS:
                    x = panel[m][p][t]
                    w = np.asarray(withheld[m], dtype=bool)
                    audit.require("source_flag_consistency", np.isnan(x[..., w]).all() and np.isfinite(x[..., ~w]).all(), f"{tag}/{m}/{p}")
                x = coord[m] = rd.array(f"{t}/modes.npy", units[m], n, "modes")
                dec[m], err[m] = quantize_decode(audit, depth, m, s, t, x)
            xa, xb = (coord[m] for m in MODELS)
            a_folds = [np.take(xa, half, axis=1) for half in halves]
            a_pow = list(map(power, a_folds))
            pa, pb = power(xa), power(xb)
            den = {k: (pa[:, :k].sum(axis=1), pb[:, :k].sum(axis=1)) for k in KS}
            perm_test = [fold_residuals(a_folds, a_pow, xb, p, halves, den) for p in [np.arange(n), *free, *same]]
            cross_all = xb.reshape(-1, 64).T @ xa.reshape(-1, 64)
            gram = [x.reshape(-1, 64).T @ x.reshape(-1, 64) for x in (xa, xb)]
            for k in KS:
                label = f"{tag}/k{k}"
                saved = recs[s, t, k]
                a, b = xa[..., :k], xb[..., :k]
                m = cross_all[:k, :k]
                r, sv, u, vh = solve(m)
                condition = float(sv[-1] / sv[0])
                if condition < weakest.get("min_conditioning", 1.):
                    weakest.update(min_conditioning=condition, min_conditioning_at=label)
                if sv[-1] < weakest.get("min_singular_value", 1.):
                    weakest.update(min_singular_value=float(sv[-1]), min_singular_value_at=label)
                coverage["weak_fits"] += condition < WEAK
                use_r = np.asarray(saved["R"]) if k in DRAWN_K else r
                audit.error("orthogonal_rotation", float(np.max(np.abs(use_r.T @ use_r - np.eye(k)))), ORTH_TOL, label)
                audit.require("full_rank_cross", sv[-1] > 64 * np.finfo(float).eps * sv[0], label,
                              "cross-product numerically rank deficient")
                opt_sse = float(sum(map(np.sum, den[k])) - 2 * sv.sum())
                calc_sse = float(differences(a, b, use_r).sum())
                audit.error("least_squares_optimum", abs(calc_sse - opt_sse), 1e-11, label)
                # Include an SVD-coordinate flip of the weakest direction: it
                # is nearly an equally good solution when sigma_min is small.
                signs = np.ones(k)
                signs[-1] = -1
                trials = [np.eye(k), (u * signs) @ vh]
                trials += [np.linalg.qr(trial_rng.standard_normal((k, k)))[0] for _ in range(12)]
                for i, candidate in enumerate(trials):
                    obj = float(sum(map(np.sum, den[k])) - 2 * np.sum(m * candidate))
                    audit.error("orthogonal_competitors", max(0., calc_sse - obj), 1e-11, f"{label}/{i}")
                alternative = 4 * float(sv[-1])
                if alternative < weakest.get("min_weakest_flip_sse_cost", 4.):
                    weakest.update(min_weakest_flip_sse_cost=alternative, min_weakest_flip_at=label)
                ins = ratios(differences(a, b, r), *den[k])
                limit_case = {m_name: cuts[m_name][str(k)] for m_name in MODELS}
                block = {m_name: [i + 1 for i, w in enumerate(withheld[m_name][:k]) if w] for m_name in MODELS}
                coverage["band_cut_fits"] += any(limit_case.values())
                coverage["withheld_fits"] += any(block.values())
                placed = []
                for p in PANELS:
                    cs = manifest["cohorts"][s][p]
                    for c in COHORTS:
                        ind = [i for i, name in enumerate(cs) if name == c]
                        if not ind:
                            continue
                        item = dict(panel=p, cohort=c, count=len(ind), in_fit=c == "in_set")
                        if any(block.values()):
                            item["unavailable"] = "withheld_mode"
                        else:
                            ap, bp = [np.take(panel[z][p][t][..., :k], ind, axis=1).astype(np.float64) for z in MODELS]
                            item["residual"] = ratios(differences(ap, bp, r), power(ap).sum(axis=1), power(bp).sum(axis=1))
                        placed.append(item)
                coverage["placed_panel_cohorts"] += len(placed)
                null_free, null_same = null_stats(perm_test[1:1 + DRAWS], k), null_stats(perm_test[1 + DRAWS:], k)
                null_same.update(movable_share=movable, moved_share=moved)
                ov = cross[s, t]["scores"][str(k)]["stacked"]
                audit.require("cross_construction_records", ov["rank_a"] == ov["rank_b"] == k
                              and ov["cuts_band"] is any(limit_case.values()), label)
                theory = 2 - 2 * float(sv.mean())
                m2 = float(np.mean(np.square(sv)))
                gram_errors = [float(np.max(np.abs(q[:k, :k] - np.eye(k)))) for q in gram]
                id_err = ins["ref_pythia"]["stacked"] - theory
                audit.error("identity_stacked_residual_pythia", abs(id_err), F32_TOL, label)
                audit.error("identity_stacked_residual_olmo", abs(ins["ref_olmo"]["stacked"] - theory), F32_TOL, label)
                audit.error("identity_stacked_overlap", abs(m2 - ov["overlap"]), F32_TOL, label)
                audit.error("stacked_gram_orthonormality", max(gram_errors), F32_TOL, label)
                worst["identity"] = max(worst["identity"], abs(id_err))
                worst["overlap"] = max(worst["overlap"], abs(m2 - ov["overlap"]))
                worst["gram"] = max(worst["gram"], *gram_errors)
                expected = dict(set=s, strength=t, k=k, n=n, conditioning=condition, singular_values=sv.tolist(),
                                weak=condition < WEAK, n_weak_directions=int(np.count_nonzero(sv < WEAK * sv[0])),
                                cuts_band=limit_case, cuts_band_any=any(limit_case.values()), withheld=block,
                                in_sample=ins, held_out=perm_test[0][k], random_matching=null_free, same_id=null_same,
                                placed=placed, identities=dict(residual_minus_2_2mean_s=id_err, mean_s2=m2,
                                    cross_overlap=ov["overlap"], gram_a_err=gram_errors[0], gram_b_err=gram_errors[1]))
                if k in DRAWN_K:
                    expected["R"] = r.tolist()
                    published_r = np.asarray(packed[s, t, k]["R"], dtype=np.float64)
                    browser_residuals(audit, label, [dec[m][..., :k] for m in MODELS], [err[m][..., :k] for m in MODELS],
                                      published_r, saved["in_sample"], report["browser_quantization"])
                audit.require("release_record_keys", saved.keys() == expected.keys(), label, "record fields differ")
                for field, v in expected.items():
                    audit.compare("release_" + field, saved[field], v, label)
            print(f"Audited {tag} (k=8,16,64)", flush=True)
    audit.compare("release_identity_worst", rel["identity_worst"], worst, "release summary")
    audit.compare("release_input_inventory", rel["inputs"], rd.used, "input inventory", exact=True)
    coverage.update(release_input_files=len(rd.used), done_units=len(rd.done),
                    free_permutations=len(SETS) * DRAWS, same_id_permutations=len(SETS) * DRAWS,
                    reencoded_set_arrays=len(SETS) * len(MODELS) * len(STRENGTHS),
                    reencoded_int8_bytes=coverage["depth_sets_rows"] * len(MODELS) * len(STRENGTHS) * L * max(DRAWN_K),
                    reencoded_scales=len(SETS) * len(MODELS) * len(STRENGTHS) * L * max(DRAWN_K))
    report["same_id_by_set"] = moved_by_set


def audit_viewer_source(audit, report):
    src = JS.read_text()
    tab = TAB.read_text()
    # Tie the numerical emulation above to the audited browser implementation.
    fragments = {
        "row-vector right multiplication": "out[q] += r * v[q]",
        "forward and transpose access": 'return this.fitRef() === "pythia" ? (j, c) => R[j][c] : (j, c) => R[c][j]',
        "rotate non-reference set and overlay": "rot.set.rotated(kx, K, at); rot.sy = rot.set.rotated(ky, K, at)",
        "rotate both overlay axes": "rot.over.rotated(kx, K, at) : null; rot.oy = rot.over ? rot.over.rotated(ky, K, at)",
        "float32 display and per-step storage": "out = new Float32Array(L * M)",
        "companding scale": "f.scales[l][k] / (127 * 127)",
        "signed-square decode": "(v < 0 ? -v * v : v * v) * this.f[l * this.K + k]",
        "reference limits": "rot.limX = ref.limX; rot.limY = ref.limY",
        "reference caption axis flags": "const axRec = p.fitRot ? this.panels.find(q => q.model === p.fitRot.ref).rec : p.rec",
    }
    for description, sub in fragments.items():
        audit.require("viewer_rotation_source", sub in src, description)
    # Check prose separately from the numerical payload. The rotated plot's
    # caption, not just a source comment, must explain the fit uses raw coords.
    cap = re.search(r"fitCap\s*=\s*`(.*?)`;", src, re.S)
    audit.require("viewer_raw_coordinate_disclosure", cap is not None and bool(re.search(r"\b(raw|full[- ]precision)\b", cap[1], re.I)),
                  "rotated plot caption", "spec section 3 requires disclosure that the fit uses raw coordinates")
    audit.require("viewer_raw_coordinate_disclosure", not re.search(r"(?:coordinates|tokens) as drawn", tab),
                  "depth tab primer/table", "the fit is computed on full-precision release coordinates, not those drawn")
    if "part of the rotation is arbitrary" in src:
        report["findings"].append("The weak-fit tooltip/chart says the rotation is arbitrary under the 0.05 threshold. A nonzero smallest singular value still gives a unique optimum; weak directions are perturbation-sensitive, not arbitrary.")
    if "a residual above 2 means those tokens sit much farther out" in src:
        report["findings"].append("The placed-token chart attributes a residual above 2 solely to scale. A negative aligned dot product can also cause this, even at equal norms.")
    if re.search(r"const rec = this\.panels\.find\(p => p\.rec\)\?\.rec", src):
        report["findings"].append("The axis selectors take their near-tie/withheld flags from the first loaded model even when that model is rotated onto OLMo. Plot captions correctly use the reference flags.")
    if "fit every token, each axis to its own mode" in src and report["browser_quantization"].get("max_clip_all_axis_limits"):
        report["findings"].append("The 'fit every token' axis-limit option uses the reference plot's range and can clip rotated coordinates. Shared limits are intentional; the option/plot label overpromises.")
    if "each token swapped with another occurrence of the same id" in src.split("  drawFit() {", 1)[0]:
        report["findings"].append("The older agreement charts outside this fit still label the same-id control as if every token were swapped, though some groups have fixed points and singleton ids cannot move.")
    if re.search(r"among the other occurrences of its id", tab):
        report["findings"].append("The primer's phrase 'among the other occurrences' can suggest only nonself matches; the operation shuffles within a token id and can leave original matches even for repeated ids.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("/data/tm_depth_modal"))
    args = ap.parse_args()
    root = args.root.resolve()
    if os.nice(0) < 10:
        os.nice(10 - os.nice(0))
    out = root / "audit_procrustes"
    out.mkdir(exist_ok=True)
    audit = Checks()
    watched = {p: file_sha(p) for p in (SPEC, PIPE, TAB, JS, GATE)}
    hashes = {f"site_procrustes/{n}": file_sha(root / "site_procrustes" / n) for n in FIT_FILES}
    report = dict(auditor="OpenAI GPT-6.2 Sol", audit_code_sha256=file_sha(Path(__file__)), spec_sha256=watched[SPEC],
                  depth_pack_meta_sha256=file_sha(root / "site_depth/meta.json"), site_procrustes_meta_sha256=hashes["site_procrustes/meta.json"],
                  checked_source_sha256={str(p.relative_to(REPO)): h for p, h in watched.items()},
                  numpy=np.__version__, inventory=dict(algorithm="sha256", files=hashes, count=len(hashes), digest=canonical(hashes)),
                  coverage=dict(depth_sets_rows=0, depth_panels_rows=0, weak_fits=0, band_cut_fits=0, withheld_fits=0, placed_panel_cohorts=0),
                  conditioning={}, browser_quantization={}, findings=[],
                  tolerances=dict(release_abs=ABS_TOL, release_rel=REL_TOL, identity_absolute=F32_TOL,
                                  orthogonality_absolute=ORTH_TOL,
                                  browser="half-bin sqrt bound propagated to each residual through Frobenius norms, plus float32 storage/accumulation and 1e-12 slack"),
                  conventions=["Fresh RNG per set for each seed; one draw stream per reference, same permutation indices across layers, strengths, k, and directions. Shuffle indices into fixed halves, not halves into original OLMo occurrences.",
                               "Manifest contexts are integers for original texts, string keys for synthetic texts; the site uses integer indices for both. Token positions and withheld mode numbers are one-based. Placed cohorts with zero rows are omitted; panel archives also carry unused auxiliary members.",
                               "Outputs preserve the release's record/set/strength order and rendering for tied extrema (first set in release order), two decimal places for scores and whole percent without a percent sign for moved-share facts.",
                               "The done.json files are hash manifests, not self-hashed entries or inputs named by the fit. Their compact inventory serialization ends in a newline, unlike the fit audit inventory. Checked every consumed listed file; did not open unused unit payloads.",
                               "Treat Pythia as A and OLMo as B; orthogonal includes reflections, no determinant constraint. Both references use the same full-precision numerator; browser Float32Array rounding is separately modeled in each direction.",
                               "Ratios use sums at each layer or across all layers; zero-energy references would yield null. No fit or placed panel in this release exercised withheld outputs."],
                  scope_limitations=["Float32 release and its placement coordinates are the source of truth; no original-model extraction, eigensolver, or Nyström solve rerun.",
                                     "Re-encoded set coordinates, not panel/path browser coordinates (covered by prior depth-pack inventory). No browser layout/accessibility test or site deployment.",
                                     "The release does not record the same-id seed as a separate metadata field; it is fixed by the hashed spec."])
    try:
        audit_numbers(root, audit, report, hashes)
        audit_viewer_source(audit, report)
        for p, initial in watched.items():
            audit.require("source_stability", file_sha(p) == initial, str(p), "source changed during audit; rerun")
        for p, initial in hashes.items():
            audit.require("source_stability", file_sha(root / p) == initial, p, "fit pack changed during audit; rerun")
        audit.require("source_stability", file_sha(root / "procrustes.json") == report["release_sha256"], "procrustes.json")
        audit.require("source_stability", file_sha(root / "site_depth/meta.json") == report["depth_pack_meta_sha256"], "site_depth/meta.json")
    except Exception as e:
        audit.require("completed", False, "audit", f"{type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
    report["checks"] = list(audit.groups.values())
    report["failed_checks"] = [r["name"] for r in report["checks"] if not r["passed"]]
    report["passed"] = bool(report["checks"]) and not report["failed_checks"]
    tmp = out / "report.json.tmp"
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(out / "report.json")
    print(f"{'PASS' if report['passed'] else 'FAIL'}: {len(report['checks'])} groups; failed: {report['failed_checks']}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
