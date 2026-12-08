"""Primer tab, depth part: see gen_primer.py for the contract.

Figures (js/primer/depth.js): `hero`, `depth-stills`, `overlap`. This writes, under OUT/assets/primer/depth/:

  set.json       the hero's construction set: its texts, its rows (text, position), a short snippet for each row, the
                 axis limits, what the released rotation fit records, and the layout of xy.bin
  xy.bin         int16, little-endian, C order (model, layer, row, axis) = (2, 17, N, 2): the two models' coordinates on
                 the two plotted axes; OLMo-1B's are its first 16 modes turned onto Pythia-1b's axes by the released fit
  overlap.json   per construction set, the two models' 16-mode overlap under three ways of matching tokens

The dots are the Depth tab's dots with "Match axes" on (site/js/depth.js `Coords.rotated`, `fitAt`), drawn from the
release's own float32 coordinates (units/<model>/<set>/tstar/modes.npy, each file checked against its unit's done.json
and the pack's record of it), which are the numbers the fit was computed from. The tab draws the pack's 8-bit copy of
the same coordinates; its rounding is coarsest far from zero and shows as rows and columns of dots at the ends of the
arms, which the primer's picture does not have. The generator checks that the two agree to within that rounding, and
that the turned coordinates reproduce the residual the fit records. The frame differs from the tab's (see `frame`).
Every number offered as a fact is read from the release's own full-precision records (dd/aggregates.json, which is the
pack's copy of cross.json and permutations.json, and procrustes.json).

The design choices (which set, which two axes, the layer shown at rest, the preselected token) are the constants below.
They were chosen by looking at renders; they are choices of view, not measurements.
"""
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from xlib import fmt

SET = "d08"                    # the hero's construction set (storyboard, "Decision after looking at candidate renders")
STRENGTH = "tstar"             # the tab's default tie between layers
FIT_K = 16                     # the tab's default "Match axes": OLMo-1B's first 16 modes onto Pythia-1b's
AXES = (1, 2)                  # the two fitted axes drawn (1-based mode numbers of the reference model, Pythia-1b)
REFERENCE, TURNED = "pythia", "olmo"
DEFAULT_LAYER = 16             # the hero rests on the last layer, chosen by looking. Where the arms are widest depends on
                               # the measure: the farthest pair of kind centroids peaks at layer 16 in Pythia-1b and 14 in
                               # OLMo-1B, the mean pair distance at 15 and 16 (audit run 1), so no page says "widest"
STILL_LAYERS = (0, 4, 8, 12, 16)
PRESELECT = ("c01", 1297)      # (text, position) of the token ringed at rest: "cleanup" in "curl_global_cleanup()", a
                               # code token whose two positions are about as far apart as is usual for its text
SNIPPET_TOKENS = 6             # tokens of context on each side of a token in its snippet
OVERLAP_K = "16"               # entry D1's comparison: the first 16 modes
# plain words for the Pile subsets the pack names (texts.json contexts[*].subset); an unknown subset keeps its name
SUBSET_WORDS = {"Github": "code", "DM Mathematics": "maths exercises", "Pile-CC": "web pages",
                "USPTO Backgrounds": "a patent", "PubMed Central": "a science paper"}
SUBSET_ORDER = ("Github", "DM Mathematics", "Pile-CC", "USPTO Backgrounds", "PubMed Central")
# Colours are slots 1..8 of the Depth tab's categorical palette (css/depth.css --dp-cat-N). The tab gives them to texts
# in order; here the two code texts get the two blue-violet slots and the two maths texts the orange and the red, so
# that the hues hardest to tell apart fall on texts of one kind (which lie together anyway), and the rest go in order.
SUBSET_SLOTS = {"Github": (1, 7), "DM Mathematics": (2, 8)}
OTHER_SLOTS = (3, 6, 4, 5)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def read_checked(root: Path, inventory: dict, relative: str) -> bytes:
    """A pack file, refused unless it is the file the pack's meta.json lists."""
    data = (root / relative).read_bytes()
    want = inventory[relative]
    if len(data) != want["bytes"] or sha(data) != want["sha256"]:
        raise ValueError(f"primer depth: {root / relative} is not the file its meta.json lists")
    return data


def one(records, what, **where):
    hit = [r for r in records if all(r.get(k) == v for k, v in where.items())]
    if len(hit) != 1:
        raise ValueError(f"primer depth: {len(hit)} {what} records for {where}")
    return hit[0]


def canon(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def released_modes(release: Path, meta: dict, model: str, n_rows: int, layers: int, modes: int) -> np.ndarray:
    """(layer, row, mode) float64: the first `modes` modes of the release's float32 coordinates of the set's own tokens.

    The file is refused unless it is the one its unit's done.json lists and that done.json is the one the Depth pack
    was made from (the same chain gen_d1.py checks for the placement facts).
    """
    udir = release / "units" / model / SET
    done = json.loads((udir / "done.json").read_bytes())
    if sha(canon(done["files"])) != done.get("outputs_sha256") or done["outputs_sha256"] != meta["units"][f"{model}/{SET}"]["done_outputs_sha256"]:
        raise ValueError(f"primer depth: {udir}/done.json is not the unit output the depth pack was made from")
    raw = (udir / STRENGTH / "modes.npy").read_bytes()
    if sha(raw) != done["files"].get(f"{STRENGTH}/modes.npy"):
        raise ValueError(f"primer depth: {udir}/{STRENGTH}/modes.npy differs from its done.json")
    full = np.load(io.BytesIO(raw), allow_pickle=False)
    if full.dtype != np.float32 or full.ndim != 3 or full.shape[:2] != (layers, n_rows) or full.shape[2] < modes:
        raise ValueError(f"primer depth: {udir}/{STRENGTH}/modes.npy has shape {full.shape}, type {full.dtype}")
    values = full[:, :, :modes].astype(np.float64)
    if not np.isfinite(values).all():
        raise ValueError(f"primer depth: {model}/{SET} has withheld coordinates among its first {modes} modes")
    return values


def packed_modes(dd: Path, inventory: dict, model: str, n_rows: int, layers: int, modes: int):
    """The pack's 8-bit copy of the same coordinates, decoded as depth.js Coords.get does, with its scales and unit record."""
    unit = json.loads(read_checked(dd, inventory, f"u/{model}/{SET}/{STRENGTH}.json"))
    spec = unit["files"]["set"]
    if tuple(spec["shape"]) != (layers, n_rows, modes):
        raise ValueError(f"primer depth: {model}/{SET} has shape {spec['shape']}")
    q = np.frombuffer(read_checked(dd, inventory, spec["path"]), dtype=np.int8).reshape(spec["shape"]).astype(np.int64)
    if (q == -128).any() or spec.get("withheld_modes"):
        raise ValueError(f"primer depth: {model}/{SET} has withheld coordinates among its first {modes} modes")
    scales = np.asarray(spec["scales"], dtype=np.float64)
    return (np.sign(q) * q * q) * (scales / (127 * 127))[:, None, :], scales, unit


def coordinates(dd: Path, release: Path, meta: dict, model: str, n_rows: int, layers: int, modes: int):
    """The release's coordinates, checked against the pack's 8-bit copy (the tab's dots), and the pack's unit record."""
    full = released_modes(release, meta, model, n_rows, layers, modes)
    packed, scales, unit = packed_modes(dd, meta["files"], model, n_rows, layers, modes)
    # square-root companding to 127 levels: with u = sqrt(|x| / scale) <= 1 rounded to within e = 1 / (2 * 127), the
    # decoded value differs from x by at most scale * (2 u e + e^2) <= scale * (1 / 127 + 1 / (4 * 127^2))
    if (np.abs(packed - full) > (1 / 127 + 1 / (4 * 127 * 127)) * scales[:, None, :] * (1 + 1e-6) + 1e-12).any():
        raise ValueError(f"primer depth: {model}/{SET}: the release's coordinates are not the ones the pack rounds")
    return full, unit


def frame(xy: np.ndarray) -> list:
    """Axis limits [[x low, x high], [y low, y high]]: the range of both models' coordinates over all layers.

    The tab's default frame (site/js/depth.js axisLimits) is symmetric about zero and holds 99% of the reference
    model's coordinates pooled over layers; on this set that clips the far ends of two arms at the later layers and
    leaves a third of each panel empty, because both plotted modes are lopsided. The primer's frame is fixed, common to
    both panels and holds every dot at every layer, so nothing is drawn on the edge.
    """
    flat = xy.reshape(-1, xy.shape[-1]).astype(np.float64)
    return [[float(lo), float(hi)] for lo, hi in zip(flat.min(axis=0), flat.max(axis=0))]


def run(out: Path, xdir: Path, assets: Path, depth_release: Path):
    dd = Path(out) / "dd"
    assets.mkdir(parents=True, exist_ok=True)
    facts = {}

    def fact(key, value, digits=None, pct=False, *, source):
        if key in facts:
            raise ValueError(f"primer depth: fact {key} written twice")
        facts[key] = {"text": fmt(value, digits, pct), "value": value, "source": source}

    # ------------------------------------------------------------------ the pack and the fit, checked against each other
    meta_bytes = (dd / "meta.json").read_bytes()
    meta = json.loads(meta_bytes)
    inventory = meta["files"]
    layers, modes = meta["layers"], meta["modes_shown"]
    rows_file = json.loads(read_checked(dd, inventory, "rows.json"))
    texts_file = json.loads(read_checked(dd, inventory, "texts.json"))
    agg = json.loads(read_checked(dd, inventory, "aggregates.json"))
    fit_meta = json.loads((dd / "procrustes" / "meta.json").read_bytes())
    fits = json.loads(read_checked(dd / "procrustes", fit_meta["files"], "procrustes.json"))
    if fits["depth_pack_meta_sha256"] != sha(meta_bytes):
        raise ValueError("primer depth: the Procrustes fit was made for a different Depth pack")
    names = {m["key"]: m["name"] for m in meta["models"]}
    if fits["reference_default"] != REFERENCE or set(names) != {REFERENCE, TURNED} or FIT_K not in fits["view_ks"]:
        raise ValueError("primer depth: the fit's models or mode counts are not the ones this figure assumes")
    set_info = one(meta["sets"], "set", key=SET)
    rows = rows_file["sets"][SET]
    n = len(rows)
    if n != set_info["n"]:
        raise ValueError(f"primer depth: rows.json has {n} rows for {SET}, meta.json says {set_info['n']}")

    # ------------------------------------------------------------------ coordinates: the tab's dots, at full precision
    ref, ref_unit = coordinates(dd, depth_release, meta, REFERENCE, n, layers, modes)
    oth, _ = coordinates(dd, depth_release, meta, TURNED, n, layers, modes)
    rec = one(fits["records"], "fit", set=SET, strength=STRENGTH, k=FIT_K)
    # the pack's fit record must be the release's own (procrustes.json in the release root)
    released = one(json.loads((depth_release / "procrustes.json").read_bytes())["records"], "released fit", set=SET, strength=STRENGTH, k=FIT_K)
    for field in ("R", "singular_values", "in_sample", "held_out", "weak", "n_weak_directions", "cuts_band_any"):
        if released[field] != rec[field]:
            raise ValueError(f"primer depth: the pack's fit record differs from the release's procrustes.json in {field}")
    R = np.asarray(rec["R"], dtype=np.float64)                    # minimises |X_olmo R - X_pythia| (exp1/procrustes_depth.py)
    if R.shape != (FIT_K, FIT_K) or not np.allclose(R.T @ R, np.eye(FIT_K), atol=1e-6):
        raise ValueError("primer depth: the fit's matrix is not a 16 x 16 rotation or reflection")
    ax = [a - 1 for a in AXES]
    turned = oth[:, :, :FIT_K] @ R                                 # X_olmo R: OLMo-1B on Pythia-1b's axes (depth.js fitAt)
    xy = np.stack([ref[:, :, ax], turned[:, :, ax]])               # (model, layer, row, axis)
    # the direction of the rotation, checked against the release: the turned coordinates must reproduce the residual
    # the fit records (a transposed matrix gives about 2, not about 0.5)
    residual = rec["in_sample"][f"ref_{REFERENCE}"]["stacked"]
    residual_here = float(((turned - ref[:, :, :FIT_K]) ** 2).sum() / (ref[:, :, :FIT_K] ** 2).sum())
    if abs(residual_here - residual) > 1e-6:
        raise ValueError(f"primer depth: the turned coordinates give residual {residual_here:.6f}, the fit records {residual:.6f}")
    scale = float(np.abs(xy).max())
    quantised = np.round(xy.astype(np.float64) / scale * 32767).astype("<i2")
    limits = frame(quantised.astype(np.float64) * (scale / 32767))           # of the values the page will decode
    (assets / "xy.bin").write_bytes(quantised.tobytes())

    # the plotted axes must be modes that stand on their own in the reference model (not in a near-tied band, not withheld)
    for a in AXES:
        mode = one(ref_unit["modes"], "mode", k=a)
        if mode["band"] is not None or mode["withheld"]:
            raise ValueError(f"primer depth: mode {a} of {REFERENCE}/{SET} is in a near-tied band or withheld; choose other axes")

    # ------------------------------------------------------------------ texts, rows and snippets
    vocab = texts_file["vocab"]
    context_keys = rows_file["contexts"]
    used = sorted({c for c, _ in rows})
    if [context_keys[c] for c in used] != set_info["contexts"]:
        raise ValueError(f"primer depth: {SET}'s rows use other texts than meta.json lists")
    slot = {c: i for i, c in enumerate(used)}                     # the tab's colour slot: texts in ascending order
    texts = []
    for c in used:
        ctx = texts_file["contexts"][context_keys[c]]
        subset = ctx["subset"]
        opening = "".join(vocab[str(i)] for i in ctx["ids"][:14])
        texts.append({"key": context_keys[c], "subset": subset, "label": SUBSET_WORDS.get(subset, subset),
                      "tokens": len(ctx["ids"]), "opening": opening})
    free_slots, family = list(OTHER_SLOTS), {k: list(v) for k, v in SUBSET_SLOTS.items()}
    for t in texts:
        pool = family.get(t["subset"]) or free_slots
        if not pool:
            raise ValueError("primer depth: more texts than colour slots; revise SUBSET_SLOTS and OTHER_SLOTS")
        t["colour"] = pool.pop(0)
    if len({t["colour"] for t in texts}) != len(texts):
        raise ValueError("primer depth: two texts were given one colour")
    order = {s: i for i, s in enumerate(SUBSET_ORDER)}
    legend = sorted(range(len(texts)), key=lambda i: (order.get(texts[i]["subset"], len(order)), i))

    def snippet(c, pos):
        ids = texts_file["contexts"][context_keys[c]]["ids"]
        a, b = max(1, pos - SNIPPET_TOKENS), min(len(ids), pos + SNIPPET_TOKENS)
        word = lambda p: vocab[str(ids[p - 1])]                   # positions are 1-based
        return [("…" if a > 1 else "") + "".join(word(p) for p in range(a, pos)), word(pos),
                "".join(word(p) for p in range(pos + 1, b + 1)) + ("…" if b < len(ids) else "")]

    pre = [i for i, (c, p) in enumerate(rows) if context_keys[c] == PRESELECT[0] and p == PRESELECT[1]]
    if len(pre) != 1:
        raise ValueError(f"primer depth: the preselected token {PRESELECT} is not one row of {SET}")
    weak_flags = []
    if rec["weak"]:
        weak_flags.append("weak")
    if rec["cuts_band_any"]:
        weak_flags.append("cuts_band")
    held_out = rec["held_out"][f"ref_{REFERENCE}"]["stacked"]
    set_json = {
        "set": SET, "strength": STRENGTH, "n": n, "layers": layers, "blocks": layers - 1,
        "models": [{"key": REFERENCE, "name": names[REFERENCE]}, {"key": TURNED, "name": names[TURNED]}],
        "axes": list(AXES), "limits": limits,
        "xy": {"file": "xy.bin", "dtype": "int16le", "shape": list(quantised.shape), "scale": scale},
        "default_layer": DEFAULT_LAYER, "still_layers": list(STILL_LAYERS), "preselect": pre[0],
        "texts": texts, "legend": legend,
        "rows": {"text": [slot[c] for c, _ in rows], "position": [p for _, p in rows]},
        "snippets": [snippet(c, p) for c, p in rows],
        "fit": {"k": FIT_K, "residual": residual, "held_out": held_out,
                "random": rec["random_matching"][f"ref_{REFERENCE}"]["mean"]["stacked"], "weak": bool(rec["weak"]),
                "weak_directions": rec["n_weak_directions"], "weak_threshold": fits["weak_threshold"],
                "cuts_band": bool(rec["cuts_band_any"]), "smallest_cosine": rec["singular_values"][-1],
                "largest_cosine": rec["singular_values"][0]},
    }
    (assets / "set.json").write_text(json.dumps(set_json, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")

    fsrc = f"procrustes.json records[set={SET}, strength={STRENGTH}, k={FIT_K}]"
    fact("hero.set", SET, source="gen_primer_depth.py SET (the construction set drawn)")
    fact("hero.tokens", n, source=f"dd/meta.json sets[{SET}].n")
    fact("hero.texts", len(texts), source=f"dd/meta.json sets[{SET}].contexts, count")
    fact("hero.tokens_per_text", n // len(texts), source=f"dd/meta.json sets[{SET}].n / number of texts")
    if any(sum(1 for c, _ in rows if c == u) * len(texts) != n for u in used):
        raise ValueError("primer depth: the set's texts do not contribute equal numbers of tokens")
    fact("hero.layers", layers, source="dd/meta.json layers")
    fact("hero.blocks", layers - 1, source="dd/meta.json layers - 1")
    fact("hero.fit_k", FIT_K, source="gen_primer_depth.py FIT_K (the tab's default)")
    fact("hero.axis_x", AXES[0], source="gen_primer_depth.py AXES")
    fact("hero.axis_y", AXES[1], source="gen_primer_depth.py AXES")
    fact("hero.default_layer", DEFAULT_LAYER, source="gen_primer_depth.py DEFAULT_LAYER")
    fact("hero.fit.residual", residual, 2, source=f"{fsrc}.in_sample.ref_{REFERENCE}.stacked (0 = identical coordinates, 2 = unrelated)")
    fact("hero.fit.held_out", held_out, 2, source=f"{fsrc}.held_out.ref_{REFERENCE}.stacked")
    fact("hero.fit.random", rec["random_matching"][f"ref_{REFERENCE}"]["mean"]["stacked"], 2,
         source=f"{fsrc}.random_matching.ref_{REFERENCE}.mean.stacked (tokens matched at random, mean of {fits['n_draws']} draws; the held-out protocol, so compare it with hero.fit.held_out, not with hero.fit.residual)")
    per_layer = rec["in_sample"][f"ref_{REFERENCE}"]["layers"]
    fact("hero.fit.residual_layer0", per_layer[0], 2, source=f"{fsrc}.in_sample.ref_{REFERENCE}.layers[0]")
    fact("hero.fit.residual_default_layer", per_layer[DEFAULT_LAYER], 2, source=f"{fsrc}.in_sample.ref_{REFERENCE}.layers[{DEFAULT_LAYER}]")
    fact("hero.fit.residual_min", min(per_layer), 2, source=f"{fsrc}.in_sample.ref_{REFERENCE}.layers, minimum")
    fact("hero.fit.residual_min_layer", int(np.argmin(per_layer)), source=f"{fsrc}.in_sample.ref_{REFERENCE}.layers, layer of the minimum")
    fact("hero.fit.weak_directions", rec["n_weak_directions"], source=f"{fsrc}.n_weak_directions")
    fact("hero.fit.flags", ", ".join(weak_flags) or "none", source=f"{fsrc}.weak and .cuts_band_any")
    fact("hero.fit.smallest_cosine", rec["singular_values"][-1], 2, source=f"{fsrc}.singular_values[-1]")
    fact("hero.fit.second_smallest_cosine", rec["singular_values"][-2], 2, source=f"{fsrc}.singular_values[-2]")
    fact("hero.fit.largest_cosine", rec["singular_values"][0], 2, source=f"{fsrc}.singular_values[0]")

    # ------------------------------------------------------------------ overlap under three matchings (entry D1, question 3)
    perms, cross = agg["permutations"], agg["cross"]["records"]
    kinds = {k: v["kind"] for k, v in texts_file["contexts"].items()}
    overlap_rows = []
    for s in meta["sets"]:
        key = s["key"]
        p = one(perms["records"], "permutation", set=key, panel="construction", cohort="in_set", strength=STRENGTH)
        c = one(cross, "cross-model", kind="models", set=key, panel="construction", cohort="in_set", strength=STRENGTH)
        sc = p["scores"][OVERLAP_K]
        if "unavailable" in sc or "unavailable" in c["scores"][OVERLAP_K]:
            raise ValueError(f"primer depth: the overlap of {key} at {OVERLAP_K} modes is unavailable")
        matched = c["scores"][OVERLAP_K]["stacked"]
        if matched != sc["matched"]["stacked"]:
            raise ValueError(f"primer depth: cross.json and permutations.json disagree on {key}'s overlap")
        ids = [texts_file["contexts"][context_keys[ci]]["ids"][pos - 1] for ci, pos in rows_file["sets"][key]]
        last = lambda name, stat: sc[name][stat][-1]              # the last entry of each list is all layers stacked
        overlap_rows.append({
            "set": key, "texts": len(s["contexts"]), "tokens": s["n"],
            "kinds": [SUBSET_WORDS.get(texts_file["contexts"][k].get("subset"), texts_file["contexts"][k]["kind"]) for k in s["contexts"]],
            "documents": all(kinds[k] == "natural" for k in s["contexts"]),
            "matched": matched,
            "same_piece": {"mean": last("within_id_and_cohort", "mean"), "min": last("within_id_and_cohort", "minimum"), "max": last("within_id_and_cohort", "maximum")},
            "random": {"mean": last("free", "mean"), "min": last("free", "minimum"), "max": last("free", "maximum")},
            # a random reordering within a group leaves one of its tokens in place on average (entry D1's derivation)
            "in_place": len(set(ids)) / len(ids),
            "can_move": p["movable_share"],
            "flagged": bool(sc["matched"]["cuts_band"]),
        })
    lead = one(overlap_rows, "overlap row", set=SET)
    # the pack's summary of the lead set must be the release's own (permutations.json in the release root, which also
    # holds the single draws the pack leaves out)
    released_perm = one(json.loads((depth_release / "permutations.json").read_bytes())["records"], "released permutation",
                        set=SET, panel="construction", cohort="in_set", strength=STRENGTH)["scores"][OVERLAP_K]
    drawn = np.asarray(released_perm["within_id_and_cohort"]["draws"], dtype=np.float64)       # (draw, 17 layers then all layers stacked)
    if (released_perm["matched"]["stacked"]["overlap"], released_perm["within_id_and_cohort"]["mean"][-1], released_perm["free"]["mean"][-1]) != (
            lead["matched"], lead["same_piece"]["mean"], lead["random"]["mean"]):
        raise ValueError("primer depth: the pack's overlap summary differs from the release's permutations.json")
    if drawn.shape != (perms["n_draws"], layers + 1) or abs(drawn[:, -1].mean() - lead["same_piece"]["mean"]) > 1e-12:
        raise ValueError("primer depth: the word-piece value is not the mean of the release's draws, all layers stacked")
    if not (lead["matched"] > lead["same_piece"]["max"] and lead["same_piece"]["min"] > lead["random"]["max"]):
        raise ValueError("primer depth: the three matchings are no longer in the order the figure's labels assume")
    if lead["flagged"] or not lead["documents"]:
        raise ValueError(f"primer depth: {SET}'s overlap is flagged; the figure cannot lead with it")
    (assets / "overlap.json").write_text(json.dumps({"k": int(OVERLAP_K), "draws": perms["n_draws"], "lead": SET, "rows": overlap_rows},
                                                    separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    psrc = f"dd/aggregates.json permutations.records[set={SET}, panel=construction, cohort=in_set, strength={STRENGTH}]"
    fact("overlap.lead.matched", lead["matched"], 2, source=f"{psrc}.scores.{OVERLAP_K}.matched.stacked")
    fact("overlap.lead.same_piece", lead["same_piece"]["mean"], 2, source=f"{psrc}.scores.{OVERLAP_K}.within_id_and_cohort.mean[-1] (all layers stacked; mean of {perms['n_draws']} draws)")
    fact("overlap.lead.same_piece_min", lead["same_piece"]["min"], 2, source=f"{psrc}.scores.{OVERLAP_K}.within_id_and_cohort.minimum[-1]")
    fact("overlap.lead.same_piece_max", lead["same_piece"]["max"], 2, source=f"{psrc}.scores.{OVERLAP_K}.within_id_and_cohort.maximum[-1]")
    fact("overlap.lead.random", lead["random"]["mean"], 3, source=f"{psrc}.scores.{OVERLAP_K}.free.mean[-1] (mean of {perms['n_draws']} draws)")
    fact("overlap.lead.in_place", lead["in_place"], pct=True,
         source=f"rows.json sets.{SET} with texts.json ids: distinct word pieces / tokens (the expected share a reordering within word pieces leaves in place; entry D1's q3.fixed derivation)")
    fact("overlap.lead.can_move", lead["can_move"], pct=True, source=f"{psrc}.movable_share (tokens whose word piece occurs more than once)")
    fact("overlap.draws", perms["n_draws"], source="dd/aggregates.json permutations.n_draws")
    shown = [r for r in overlap_rows if r["documents"] and not r["flagged"]]
    fact("overlap.sets_shown", len(shown), source="document sets whose 16-mode cutoff is not flagged (scores.16.matched.cuts_band false)")
    fact("overlap.flagged_sets", ", ".join(r["set"] for r in overlap_rows if r["flagged"]) or "none", source="sets with scores.16.matched.cuts_band true")
    fact("overlap.shown.matched_min", min(r["matched"] for r in shown), 2, source="matched.stacked, minimum over the document sets shown")
    fact("overlap.shown.matched_max", max(r["matched"] for r in shown), 2, source="matched.stacked, maximum over the document sets shown")
    fact("overlap.shown.same_piece_min", min(r["same_piece"]["mean"] for r in shown), 2, source="within_id_and_cohort.mean[-1], minimum over the document sets shown")
    fact("overlap.shown.same_piece_max", max(r["same_piece"]["mean"] for r in shown), 2, source="within_id_and_cohort.mean[-1], maximum over the document sets shown")
    fact("overlap.shown.in_place_min", min(r["in_place"] for r in shown), pct=True, source="distinct word pieces / tokens, minimum over the document sets shown")
    fact("overlap.shown.in_place_max", max(r["in_place"] for r in shown), pct=True, source="distinct word pieces / tokens, maximum over the document sets shown")

    (xdir / "primer_depth.facts.json").write_text(json.dumps(facts, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
