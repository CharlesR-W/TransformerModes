"""Procrustes fits between the two models' depth embeddings (SPEC_DEPTH_PROCRUSTES.md): a readout of the finished
release of SPEC_DEPTH.md, never part of the construction. NumPy only.

    OPENBLAS_NUM_THREADS=3 uv run --with numpy python exp1/procrustes_depth.py compute [--root /data/tm_depth_modal]
    OPENBLAS_NUM_THREADS=3 uv run --with numpy python exp1/procrustes_depth.py pack    [--root /data/tm_depth_modal]

compute reads ROOT/manifest.json, ROOT/cross.json and, for both models, every set and both strengths,
units/<model>/<set>/{done.json, <strength>/modes.npy, <strength>/facts.json, panels/<kind>.npz}; every file read is
checked against the sha256 its unit's done.json lists (or, for the two root files, recorded). It writes
ROOT/procrustes.json (float64, every number; schema below). pack writes ROOT/site_procrustes/ = procrustes.json
(the site's compact copy, with R for k = 8 and 16), facts.json (every number the pages quote) and meta.json (sha256
inventory). Nothing in site_depth/ or units/ is touched.

The fit, per set S, strength t and k (8, 16, 64), A = Pythia-1b, B = OLMo-1B, X (17, N, k) = the first k modes of
the release's float32 coordinates of S's own tokens, cast to float64, manifest order:
  M = sum_l X_B,l' X_A,l;  M = U diag(s) V';  R = U V'  (orthogonal; minimises sum_l |X_B,l R - X_A,l|^2;
  reflections allowed, no scale, no shift; the same R at every layer). Pythia onto OLMo is R'.
Residuals keep numerator and both denominators: num_l = |X_B,l R - X_A,l|^2, den_A,l = |X_A,l|^2,
den_B,l = |X_B,l|^2. "ref A" = num / den_A (Pythia the reference), "ref B" = num / den_B. Stacked = sums over l.
Held out: h = default_rng(SPLIT_SEED).permutation(N) (a fresh generator per set), half 1 = sorted h[:N // 2],
half 2 = sorted h[N // 2:]; R fitted on one half, num and den summed on the other, both ways, then added.
References: X_B's token rows reordered by a permutation p (all layers alike) and scored by the held-out protocol
with the same halves (rows of the half index both A and the reordered B); N_DRAWS draws per set, the same for both
strengths and every k. Free: a fresh default_rng(PERM_SEED) per set, p = rng.permutation(N) per draw. Same token id:
a fresh default_rng(SAME_ID_SEED) per set; per draw p = arange(N), then for each token id in ascending order with
more than one occurrence, p[idx] = idx[rng.permutation(len(idx))] (idx its rows, ascending).
Placed tokens: the in-sample R applied to panels/<kind>.npz[<strength>][:, :, :k] of both models, scored per cohort
of manifest.json cohorts[S][kind]; unavailable where a mode among the first k is withheld in either model.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent / "SPEC_DEPTH_PROCRUSTES.md"
SCHEMA = "depth-procrustes-v1"
MODELS = ("pythia", "olmo")                       # A, B
MODEL_NAMES = {"pythia": "Pythia-1b", "olmo": "OLMo-1B"}
STRENGTHS = ("tstar", "tstar_div16")
SETS = ("doc00", "doc01", "doc02", "doc04", "pairA", "pairB", "d04", "d08", "d16", "d32", "rand")
PANELS = ("natural", "random", "shuffled")
COHORTS = ("in_set", "seen_sequence_new_position", "unseen_sequence")
KS = (8, 16, 64)
VIEW_KS = (8, 16)                                  # the viewer carries 16 modes and rotates with these
SPLIT_SEED = 20261130
PERM_SEED = 20261131                               # free reference
SAME_ID_SEED = 20261132                            # same-token-id reference
N_DRAWS = 20
WEAK = 0.05                                        # DepthEmbedding's "weak fit": s_min / s_max under this


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def file_hash(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


class Reader:
    """Reads release files once, checking each against its unit's done.json; records every hash."""

    def __init__(self, root: Path):
        self.root, self.read = root, {}

    def verified(self, rel: str) -> bytes:
        p = self.root / rel
        b = p.read_bytes()
        h = sha256_bytes(b)
        parts = rel.split("/")
        if parts[0] == "units":
            unit = "/".join(parts[:3])
            done = json.loads((self.root / unit / "done.json").read_bytes())
            inner = "/".join(parts[3:])
            if done["files"].get(inner) != h:
                raise RuntimeError(f"{rel}: sha256 {h} differs from {unit}/done.json")
        self.read[rel] = h
        return b

    def json(self, rel):
        return json.loads(self.verified(rel))

    def npy(self, rel):
        import io
        return np.load(io.BytesIO(self.verified(rel)), allow_pickle=False)

    def npz(self, rel):
        import io
        z = np.load(io.BytesIO(self.verified(rel)), allow_pickle=False)
        return {k: z[k] for k in z.files}


def polar(XB, XA):
    """R = U V' from M = sum_l XB_l' XA_l, and the singular values s (descending)."""
    M = np.einsum("lnk,lnj->kj", XB, XA)
    U, s, Vt = np.linalg.svd(M)
    return U @ Vt, s


def parts(XB, XA, R):
    """Per layer: numerator |XB R - XA|^2 and the two denominators."""
    return (((XB @ R - XA) ** 2).sum((1, 2)), (XA ** 2).sum((1, 2)), (XB ** 2).sum((1, 2)))


def ratios(num, den_a, den_b):
    """Per-layer and stacked residuals for both references; None where a denominator is 0."""
    def r(n, d):
        return float(n / d) if d > 0 else None
    return {"ref_pythia": {"layers": [r(n, d) for n, d in zip(num, den_a)], "stacked": r(num.sum(), den_a.sum())},
            "ref_olmo": {"layers": [r(n, d) for n, d in zip(num, den_b)], "stacked": r(num.sum(), den_b.sum())}}


def halves(n):
    h = np.random.default_rng(SPLIT_SEED).permutation(n)
    return np.sort(h[: n // 2]), np.sort(h[n // 2:])


def held_out(XB, XA, h1, h2):
    num = np.zeros(XA.shape[0]); da = np.zeros_like(num); db = np.zeros_like(num)
    for tr, te in ((h1, h2), (h2, h1)):
        R, _ = polar(XB[:, tr], XA[:, tr])
        n, a, b = parts(XB[:, te], XA[:, te], R)
        num += n; da += a; db += b
    return num, da, db


def summarise(draws):
    """draws: list of ratios() dicts -> mean, minimum, maximum per reference, per layer and stacked."""
    out = {}
    for ref in ("ref_pythia", "ref_olmo"):
        lay = np.array([[np.nan if v is None else v for v in d[ref]["layers"]] for d in draws])
        st = np.array([d[ref]["stacked"] for d in draws], dtype=float)
        out[ref] = {q: {"layers": [float(x) for x in f(lay, 0)], "stacked": float(f(st))}
                    for q, f in (("mean", np.mean), ("minimum", np.min), ("maximum", np.max))}
    return out


def same_id_perms(ids):
    """N_DRAWS permutations within token id (see the module docstring), and the share of tokens that can move."""
    rng = np.random.default_rng(SAME_ID_SEED)
    groups = [np.flatnonzero(ids == u) for u in np.unique(ids)]
    groups = [g for g in groups if len(g) > 1]
    out = []
    for _ in range(N_DRAWS):
        p = np.arange(len(ids))
        for g in groups:
            p[g] = g[rng.permutation(len(g))]
        out.append(p)
    return out, float(sum(len(g) for g in groups) / len(ids))


def compute(root: Path, out_dir: Path):
    rd = Reader(root)
    man = rd.json("manifest.json")
    cross = rd.json("cross.json")
    records, checks = [], []
    for S in SETS:
        units = {m: f"units/{m}/{S}" for m in MODELS}
        n = len(man["sets"][S])
        h1, h2 = halves(n)
        rng = np.random.default_rng(PERM_SEED)
        perms = [rng.permutation(n) for _ in range(N_DRAWS)]
        same_id, movable = same_id_perms(np.array([r[2] for r in man["sets"][S]]))
        moved = float(np.mean([(p != np.arange(n)).mean() for p in same_id]))
        panels = {m: {kind: rd.npz(f"{units[m]}/panels/{kind}.npz") for kind in PANELS} for m in MODELS}
        for t in STRENGTHS:
            modes = {m: rd.npy(f"{units[m]}/{t}/modes.npy") for m in MODELS}
            facts = {m: rd.json(f"{units[m]}/{t}/facts.json") for m in MODELS}
            for m in MODELS:
                if modes[m].shape != (17, n, 64) or modes[m].dtype != np.float32:
                    raise RuntimeError(f"{units[m]}/{t}/modes.npy: shape {modes[m].shape} {modes[m].dtype}")
            for k in KS:
                XA = modes["pythia"][:, :, :k].astype(np.float64)
                XB = modes["olmo"][:, :, :k].astype(np.float64)
                R, s = polar(XB, XA)
                ins = ratios(*parts(XB, XA, R))
                ho = ratios(*held_out(XB, XA, h1, h2))
                null = summarise([ratios(*held_out(XB[:, p], XA, h1, h2)) for p in perms])
                null_id = summarise([ratios(*held_out(XB[:, p], XA, h1, h2)) for p in same_id])
                null_id.update(movable_share=movable, moved_share=moved)
                cuts = {m: bool(facts[m]["cuts_band"][str(k)]) for m in MODELS}
                withheld = {m: [i + 1 for i, w in enumerate(facts[m]["extension"]["withheld"][:k]) if w] for m in MODELS}
                placed = []
                for kind in PANELS:
                    cohorts = np.array(man["cohorts"][S][kind])
                    for c in COHORTS:
                        idx = np.flatnonzero(cohorts == c)
                        if not len(idx):
                            continue
                        rec = dict(panel=kind, cohort=c, count=int(len(idx)), in_fit=c == "in_set")
                        if withheld["pythia"] or withheld["olmo"]:
                            rec["unavailable"] = "withheld_mode"
                        else:
                            PA = panels["pythia"][kind][t][:, idx, :k].astype(np.float64)
                            PB = panels["olmo"][kind][t][:, idx, :k].astype(np.float64)
                            if not (np.isfinite(PA).all() and np.isfinite(PB).all()):
                                raise RuntimeError(f"{S} {t} {kind}: non-finite placed coordinates with no withheld mode")
                            rec["residual"] = ratios(*parts(PB, PA, R))
                        placed.append(rec)
                # the two identities of SPEC_DEPTH_PROCRUSTES.md section 2 (exact for orthonormal modes; float32 here)
                ov = next(r for r in cross["records"] if r["kind"] == "models" and r["set"] == S and r["strength"] == t
                          and r["panel"] == "construction")["scores"][str(k)]["stacked"]
                ident = dict(residual_minus_2_2mean_s=ins["ref_pythia"]["stacked"] - (2 - 2 * s.mean()),
                             mean_s2=float((s ** 2).mean()), cross_overlap=ov.get("overlap"),
                             gram_a_err=float(np.abs(XA.reshape(-1, k).T @ XA.reshape(-1, k) - np.eye(k)).max()),
                             gram_b_err=float(np.abs(XB.reshape(-1, k).T @ XB.reshape(-1, k) - np.eye(k)).max()))
                checks.append(dict(set=S, strength=t, k=k, **ident))
                rec = dict(set=S, strength=t, k=k, n=n, singular_values=[float(x) for x in s],
                           conditioning=float(s[-1] / s[0]), weak=bool(s[-1] / s[0] < WEAK),
                           n_weak_directions=int((s < WEAK * s[0]).sum()),
                           cuts_band=cuts, cuts_band_any=any(cuts.values()), withheld=withheld,
                           in_sample=ins, held_out=ho, random_matching=null, same_id=null_id, placed=placed,
                           identities=ident)
                if k in VIEW_KS:
                    rec["R"] = [[float(x) for x in row] for row in R]
                records.append(rec)
                print(f"{S:6s} {t:11s} k={k:2d}: residual {ins['ref_pythia']['stacked']:.3f}, held out "
                      f"{ho['ref_pythia']['stacked']:.3f}, random {null['ref_pythia']['mean']['stacked']:.3f}"
                      f"{' (cuts a band)' if any(cuts.values()) else ''}", flush=True)
    worst = dict(identity=max(abs(c["residual_minus_2_2mean_s"]) for c in checks),
                 overlap=max(abs(c["mean_s2"] - c["cross_overlap"]) for c in checks if c["cross_overlap"] is not None),
                 gram=max(max(c["gram_a_err"], c["gram_b_err"]) for c in checks))
    for name, v in worst.items():
        if v > 1e-5:
            raise RuntimeError(f"identity check {name} fails by {v}")
    out = dict(schema=SCHEMA, spec="SPEC_DEPTH_PROCRUSTES.md", spec_sha256=file_hash(SPEC),
               code_sha256=file_hash(Path(__file__)), models=list(MODELS), reference_default="pythia",
               sets=list(SETS), strengths=list(STRENGTHS), ks=list(KS), view_ks=list(VIEW_KS), split_seed=SPLIT_SEED,
               perm_seed=PERM_SEED, n_draws=N_DRAWS, weak_threshold=WEAK, layers=17, identity_worst=worst,
               inputs=dict(sorted(rd.read.items())), records=records)
    write_json(out_dir / "procrustes.json", out, compact=False)
    print(f"wrote {out_dir / 'procrustes.json'}: {len(records)} records; identities worst {worst}")


def write_json(path: Path, obj, compact=True):
    text = json.dumps(obj, separators=(",", ":") if compact else None, indent=None if compact else 1, allow_nan=False)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        f.write(text)
    os.chmod(tmp, 0o644)
    os.replace(tmp, path)


# ------------------------------------------------------------------ site pack
def fmt(x, d=2):
    return f"{x:.{d}f}"


def facts(rel):
    """Every number the pages quote, from the release records: {name: {value, text, source}}."""
    F = {}

    def add(name, value, text, source):
        F[name] = dict(value=value, text=text, source=source)

    by = {(r["set"], r["strength"], r["k"]): r for r in rel["records"]}
    add("k_view", list(rel["view_ks"]), " or ".join(map(str, rel["view_ks"])), "view_ks")
    add("k_view_max", max(rel["view_ks"]), str(max(rel["view_ks"])), "view_ks")
    add("n_draws", rel["n_draws"], str(rel["n_draws"]), "n_draws")
    add("weak", rel["weak_threshold"], fmt(rel["weak_threshold"]), "weak_threshold")
    add("sets", len(rel["sets"]), str(len(rel["sets"])), "sets")
    for t in rel["strengths"]:
        for k in rel["ks"]:
            recs = [by[(S, t, k)] for S in rel["sets"]]
            for what in ("in_sample", "held_out"):
                v = [r[what]["ref_pythia"]["stacked"] for r in recs]
                lo, hi = recs[int(np.argmin(v))], recs[int(np.argmax(v))]
                add(f"{t}.k{k}.{what}.min", min(v), fmt(min(v)), f"min over sets of {what}.ref_pythia.stacked")
                add(f"{t}.k{k}.{what}.max", max(v), fmt(max(v)), f"max over sets of {what}.ref_pythia.stacked")
                add(f"{t}.k{k}.{what}.min_set", lo["set"], lo["set"], f"argmin over sets of {what}.ref_pythia.stacked")
                add(f"{t}.k{k}.{what}.max_set", hi["set"], hi["set"], f"argmax over sets of {what}.ref_pythia.stacked")
            v = [r["random_matching"]["ref_pythia"]["mean"]["stacked"] for r in recs]
            add(f"{t}.k{k}.random.min", min(v), fmt(min(v)), "min over sets of random_matching.ref_pythia.mean.stacked")
            add(f"{t}.k{k}.random.max", max(v), fmt(max(v)), "max over sets of random_matching.ref_pythia.mean.stacked")
            v = [r["same_id"]["ref_pythia"]["mean"]["stacked"] for r in recs]
            add(f"{t}.k{k}.same_id.min", min(v), fmt(min(v)), "min over sets of same_id.ref_pythia.mean.stacked")
            add(f"{t}.k{k}.same_id.max", max(v), fmt(max(v)), "max over sets of same_id.ref_pythia.mean.stacked")
            gap = [r["held_out"]["ref_pythia"]["stacked"] - r["in_sample"]["ref_pythia"]["stacked"] for r in recs]
            add(f"{t}.k{k}.gap.max", max(gap), fmt(max(gap)), "max over sets of held_out - in_sample (ref_pythia, stacked)")
            cuts = [r["set"] for r in recs if r["cuts_band_any"]]
            add(f"{t}.k{k}.cuts", len(cuts), str(len(cuts)), "count of sets with cuts_band_any")
            weak = [r for r in recs if r["weak"]]
            add(f"{t}.k{k}.weak", len(weak), str(len(weak)), "count of sets with weak")
            for S in rel["sets"]:
                r = by[(S, t, k)]
                add(f"{t}.k{k}.{S}.in_sample", r["in_sample"]["ref_pythia"]["stacked"],
                    fmt(r["in_sample"]["ref_pythia"]["stacked"]), f"{S} {t} k={k} in_sample.ref_pythia.stacked")
                add(f"{t}.k{k}.{S}.held_out", r["held_out"]["ref_pythia"]["stacked"],
                    fmt(r["held_out"]["ref_pythia"]["stacked"]), f"{S} {t} k={k} held_out.ref_pythia.stacked")
    rk = [by[(S, rel["strengths"][0], rel["ks"][0])] for S in rel["sets"]]
    mv = [r["same_id"]["moved_share"] for r in rk]
    add("moved.min", min(mv), fmt(100 * min(mv), 0), "min over sets of same_id.moved_share (percent)")
    add("moved.max", max(mv), fmt(100 * max(mv), 0), "max over sets of same_id.moved_share (percent)")
    few = [r["set"] for r in rk if r["same_id"]["moved_share"] < 0.5]
    add("moved.few", len(few), str(len(few)), "count of sets where same_id.moved_share < 0.5")
    add("moved.few_sets", few, ", ".join(few) or "none", "sets where same_id.moved_share < 0.5")
    # natural panel placed into d32 (the tokens a set never solved for), t*, k = 16
    r = by[("d32", "tstar", 16)]
    nat = next(p for p in r["placed"] if p["panel"] == "natural" and p["cohort"] == "seen_sequence_new_position")
    add("d32.natural_placed", nat["residual"]["ref_pythia"]["stacked"], fmt(nat["residual"]["ref_pythia"]["stacked"]),
        "d32 tstar k=16 placed natural seen_sequence_new_position ref_pythia.stacked")
    return F


def pack(root: Path, out_dir: Path):
    rel_path = out_dir / "procrustes.json"
    rel = json.loads(rel_path.read_bytes())
    if rel.get("schema") != SCHEMA:
        raise RuntimeError(f"{rel_path}: schema {rel.get('schema')}")
    keep = ("set", "strength", "k", "n", "singular_values", "conditioning", "weak", "n_weak_directions", "cuts_band",
            "cuts_band_any", "withheld", "in_sample", "held_out", "random_matching", "same_id", "placed", "R")
    depth_meta = root / "site_depth" / "meta.json"
    site = dict(schema=SCHEMA, models=rel["models"], reference_default=rel["reference_default"], ks=rel["ks"],
                view_ks=rel["view_ks"], split_seed=rel["split_seed"], perm_seed=rel["perm_seed"],
                n_draws=rel["n_draws"], weak_threshold=rel["weak_threshold"], layers=rel["layers"],
                release_sha256=file_hash(rel_path), depth_pack_meta_sha256=file_hash(depth_meta),
                records=[{k: r[k] for k in keep if k in r} for r in rel["records"]])
    out = out_dir / "site_procrustes"
    out.mkdir(exist_ok=True)
    for stale in out.iterdir():
        stale.unlink()
    write_json(out / "procrustes.json", site)
    write_json(out / "facts.json", facts(rel))
    inv = {p.name: dict(bytes=p.stat().st_size, sha256=file_hash(p)) for p in sorted(out.iterdir())}
    write_json(out / "meta.json", dict(schema=SCHEMA, release_sha256=site["release_sha256"],
                                       depth_pack_meta_sha256=site["depth_pack_meta_sha256"],
                                       code_sha256=file_hash(Path(__file__)), spec_sha256=file_hash(SPEC), files=inv),
               compact=False)
    print(f"wrote {out}: " + ", ".join(f"{k} {v['bytes']:,} B" for k, v in inv.items()))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=("compute", "pack"))
    ap.add_argument("--root", type=Path, default=Path("/data/tm_depth_modal"))
    ap.add_argument("--out", type=Path, default=None, help="where procrustes.json and site_procrustes/ go (default ROOT)")
    a = ap.parse_args(argv)
    (compute if a.step == "compute" else pack)(a.root, a.out or a.root)


if __name__ == "__main__":
    sys.exit(main())
