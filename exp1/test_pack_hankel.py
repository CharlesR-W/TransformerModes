"""Tests of exp1/pack_hankel.py and of the Layer states release gate in site/build_site.py.

Runs on the pilot analysis output (read only; copied into tmp where a test changes it). Skips when it is absent.

    OPENBLAS_NUM_THREADS=3 uv run --with numpy --with pytest python -m pytest -q exp1/test_pack_hankel.py \
        --basetemp=/data/tmp/TransformerModes-hankel-site/pytest
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "site"))
sys.path.insert(0, str(HERE.parent / "site" / "xsite"))
import pack_hankel as ph  # noqa: E402

PILOT = Path("/data/tmp/TransformerModes-hankel/pilot_out")
FULL = Path("/data/tmp/TransformerModes-hankel/full_out")
FAILED = Path("/data/tmp/TransformerModes-hankel/full/mamba_init")      # the full run's unit whose gates failed
PROBE = Path("/data/tm_acts/probe/probe.json")
LEDGER = HERE / "runs" / "hankel_ledger.json"
needs_pilot = pytest.mark.skipif(not (PILOT / "results.json").is_file() or not PROBE.is_file(), reason="pilot data absent")
needs_full = pytest.mark.skipif(not (FULL / "results.json").is_file() or not (FAILED / "manifest.json").is_file() or not PROBE.is_file(),
                                reason="full-run data absent")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def test_constants_read_from_the_actual_source():
    c = ph.hankel_constants()
    assert c["CHECKPOINTS"]["olmo"]["blocks"] == (0, 4, 8, 12, 15)
    assert c["CHECKPOINTS"]["mamba"]["shape"] == (24, 768)
    assert c["STAGES"]["full"]["row_docs"] == tuple(range(24)) and c["STAGES"]["pilot"]["per_bank"] == 32
    assert c["BANK_DOCS"]["A"] == (24, 25, 26, 27) and c["LENGTH"] == 512


def test_mode_flags():
    lam = np.array([100.0, 50, 49.5, 10, 1, 1e-13] + [1e-14] * 12)
    f = ph.mode_flags(lam)
    assert f[0] is None and f[1] == "tie" and f[2] == "tie" and f[3] is None
    assert f[5] == "null" and f[15] == "null"
    assert ph.mode_flags(np.zeros(17)) == ["null"] * 16


def test_fmt():
    assert ph.fmt(0.0012, None, True) == "0.1%" and ph.fmt(0.52, None, True) == "52%" and ph.fmt(2048) == "2,048"
    assert ph.fmt(0.4567, 2) == "0.46" and ph.fmt(-0.0001, 2) == "0.00"
    with pytest.raises(ph.PackError):
        ph.fmt(float("nan"))


@pytest.fixture(scope="module")
def packed(tmp_path_factory):
    out = tmp_path_factory.mktemp("pack") / "pack_pilot"
    meta = ph.pack(PILOT, PROBE, out)
    return out, meta


@needs_pilot
def test_pack_round_trip(packed):
    out, meta = packed
    R = json.loads((PILOT / "results.json").read_text())
    emb = np.load(PILOT / "embeddings.npz")
    n = len(meta["rows"]["documents"])
    assert meta["stage"] == "pilot" and n == 256
    assert not meta["complete"] and meta["missing_whole"] == ["whole_kernel.json"]   # the pilot has no M8 file
    assert meta["rows"]["documents"] == R["units"]["pythia_trained"]["documents"]
    for u in meta["units"]:
        q = np.fromfile(out / u["file"], dtype="<i2").reshape(len(u["blocks"]), 2, n, ph.MODES)
        for bi, b in enumerate(u["blocks"]):
            for oi, o in enumerate(ph.ORIGINS):
                X = emb[f"{u['key']}/{b}/{o}"]
                s = np.array(u["scales"][bi][oi])
                assert np.all(np.abs(q[bi, oi] * s - X) <= s / 2 + 1e-12)
                mt = meta["mode_table"][f"{u['key']}/{b}/{o}"]
                assert np.allclose((X.astype(np.float64) ** 2).sum(0), mt["lam"], rtol=1e-4)
    # the inventory lists every file but meta.json, with its hash
    files = {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()} - {"meta.json"}
    assert set(meta["files"]) == files and all(meta["files"][k]["sha256"] == sha(out / k) for k in files)
    # the hover tokens are the probe's: a prefix with cut t ends at token_strings[t - 1]
    probe = {int(c["id"]): c for c in json.loads(PROBE.read_text())["contexts"] if c["kind"] == "pool"}
    assert meta["documents"]["2"]["tokens"][:512] == probe[2]["token_strings"][:512]


@needs_pilot
def test_facts_read_the_intended_fields(packed):
    out, _ = packed
    F = json.loads((out / "facts.json").read_text())
    R = json.loads((PILOT / "results.json").read_text())
    blocks = [m for u in R["units"].values() for m in u["blocks"].values()]
    assert F["m2.share.max"]["value"] == max(m["M2_between_prefix_share"] for m in blocks)
    assert F["m7.document.D_dot.min"]["value"] == min(m["M7_group_shares"]["D_dot"]["document"]["share"] for m in blocks)
    assert F["m1.average.modes_90.max"]["value"] == max(m["D_dot|average"]["modes_90"] for m in blocks)
    assert F["m3.flagged"]["value"] == sum(m["M3_bank_stability"]["average"]["8"]["flag"] for m in blocks)
    assert F["rows"]["value"] == 256 and F["probes"]["value"] == 64 and F["null_draws"]["value"] == 23
    charts = json.loads((out / "charts.json").read_text())
    pan = charts["m6_D_dot_average_trained"]["panels"][0]
    cell = R["cross"]["D_dot|average"]["mamba_trained~pythia_trained"]["0x0"]["8"]
    assert pan["title"].startswith("Pythia") and pan["series"][0]["values"][0] == cell["overlap"]
    assert pan["series"][0]["hollow"][0] == cell["flag"]


@needs_pilot
def test_incomplete_and_mismatched(tmp_path):
    src = tmp_path / "an"
    shutil.copytree(PILOT, src)
    R = json.loads((src / "results.json").read_text())
    del R["units"]["olmo_trained"]
    (src / "results.json").write_text(json.dumps(R))
    meta = ph.pack(src, PROBE, tmp_path / "p1")
    assert not meta["complete"] and meta["missing_units"] == ["olmo_trained"]
    R["units"]["mamba_trained"]["cuts"] = R["units"]["mamba_trained"]["cuts"][::-1]
    (src / "results.json").write_text(json.dumps(R))
    with pytest.raises(ph.PackError, match="rows differ"):
        ph.pack(src, PROBE, tmp_path / "p2")


@needs_pilot
def test_release_gate(packed, tmp_path):
    import build_site as bs
    out, _ = packed
    pack = tmp_path / "site_hankel"
    shutil.copytree(out, pack)
    audit = tmp_path / "audit_hankel" / "report.json"
    problems, _ = bs.hankel_problems(pack, audit)
    assert any("pilot" in p for p in problems) and any("report" in p and "missing" in p for p in problems)
    # a complete "full" pack with a passing, matching report has no problems (meta edited to stand in for one)
    meta = json.loads((pack / "meta.json").read_text())
    assert not meta["complete"] and meta["missing_whole"] == ["whole_kernel.json"]   # the pilot has no M8 file
    meta["stage"] = "full"                       # stand-in for a full pack: complete, with an M8 source hash
    meta.update(complete=True, missing_whole=[], sources={**meta["sources"], "whole_kernel.json": "4" * 64})
    (pack / "meta.json").write_text(json.dumps(meta))

    def report(**over):
        files = {f"{pack.name}/{p.relative_to(pack).as_posix()}": sha(p) for p in pack.rglob("*") if p.is_file()}
        r = dict(passed=True, checks=[{"group": g, "name": g, "passed": True} for g in bs.HK_AUDIT_GROUPS],
                 presentation_sha256=bs.hk_presentation_sha256(),
                 sources=meta["sources"], pack_meta_sha256=sha(pack / "meta.json"),
                 inventory={"algorithm": "sha256", "files": files, "count": len(files), "digest": bs.canonical_digest(files)},
                 excluded_units={})
        r.update(over)
        audit.parent.mkdir(exist_ok=True)
        audit.write_text(json.dumps(r))
    report()
    assert any("uncommitted" in p for p in bs.hankel_problems(pack, audit)[0]) or not ph.dirty()   # the packing tree's state
    import pack_hankel
    meta["code_dirty"] = []
    (pack / "meta.json").write_text(json.dumps(meta))
    report()
    real_dirty, real_const = pack_hankel.dirty, pack_hankel.hankel_constants
    pack_hankel.dirty = lambda: []
    const = real_const()

    def weights(*w):   # the pilot pack stands in for the full run: the stage's units are what the gate expects
        stages = {**const["STAGES"], "full": dict(const["STAGES"]["full"], weights=w)}
        pack_hankel.hankel_constants = lambda: {**const, "STAGES": stages}
    weights("trained")
    try:
        _gate_cases(bs, pack, audit, meta, report, weights)
    finally:
        pack_hankel.dirty, pack_hankel.hankel_constants = real_dirty, real_const


def _gate_cases(bs, pack, audit, meta, report, weights):
    assert bs.hankel_problems(pack, audit)[0] == []
    report(checks=[{"group": "measures", "passed": True}])
    assert any("no checks in group" in p for p in bs.hankel_problems(pack, audit)[0])
    report(presentation_sha256="0" * 64)          # a report made before a sentence or its check changed
    assert any("presentation_sha256" in p for p in bs.hankel_problems(pack, audit)[0])
    report(sources={**meta["sources"], "probe.json": "0" * 64})
    assert any("other source files" in p for p in bs.hankel_problems(pack, audit)[0])
    report()
    (pack / "facts.json").write_text((pack / "facts.json").read_text() + " ")
    probs = bs.hankel_problems(pack, audit)[0]
    assert any("own inventory" in p for p in probs) and any("not as the audit verified" in p for p in probs)
    meta["complete"], meta["missing_units"] = False, ["olmo_init"]
    (pack / "meta.json").write_text(json.dumps(meta))
    assert any("units missing" in p for p in bs.hankel_problems(pack, audit)[0])
    # a unit absent with a record of its failed run: accepted when the audit vouches for that record, refused otherwise
    (pack / "facts.json").write_text((pack / "facts.json").read_text()[:-1])
    rec = dict(unit="olmo_init", checkpoint="olmo", weights="init", attempt="A1", manifest_sha256="1" * 64,
               failed=[dict(block=15, gate="R", value=3e-4, limit=1e-4)], blocks_failed=[15])
    weights("trained", "init")       # now every checkpoint has a random-weights unit: two present (stand-ins), one excluded
    meta["units"] += [dict(meta["units"][0], key=k, weights="init") for k in ("pythia_init", "mamba_init")]
    meta.update(complete=True, missing_units=[], expected_units=meta["expected_units"] + ["pythia_init", "mamba_init", "olmo_init"],
                excluded_units=[rec])
    saved_units = json.loads(json.dumps(meta["units"]))
    (pack / "meta.json").write_text(json.dumps(meta))
    vouch = {"olmo_init": {"attempt": "A1", "manifest_sha256": "1" * 64, "passed": True}}
    report(excluded_units=vouch)
    assert bs.hankel_problems(pack, audit)[0] == []
    report()                                   # an otherwise matching report that vouches for no exclusion
    assert any("excluded units" in p for p in bs.hankel_problems(pack, audit)[0])
    report(excluded_units={"olmo_init": dict(vouch["olmo_init"], manifest_sha256="2" * 64)})
    assert any("excluded units" in p for p in bs.hankel_problems(pack, audit)[0])
    for bad in (dict(rec, failed=[dict(rec["failed"][0], value=5e-5)]),     # "failed" below its limit
                dict(rec, failed=[]), dict(rec, unit="pythia_trained"), dict(rec, unit="nonesuch_init")):
        meta["excluded_units"] = [bad]
        (pack / "meta.json").write_text(json.dumps(meta))
        report(excluded_units={bad["unit"]: vouch["olmo_init"]})
        assert any("malformed" in p for p in bs.hankel_problems(pack, audit)[0]), bad
    meta["excluded_units"] = []                 # a unit silently dropped while the pack still says it is complete
    meta["units"] = [u for u in meta["units"] if u["key"] != "olmo_trained"]
    (pack / "meta.json").write_text(json.dumps(meta))
    report(excluded_units={})
    assert any("cover exactly" in p and "olmo_init" in p and "olmo_trained" in p for p in bs.hankel_problems(pack, audit)[0])
    meta["units"] = json.loads(json.dumps(saved_units))
    meta["excluded_units"] = [rec]
    meta["spend"] = {"sha256": "3" * 64}
    (pack / "meta.json").write_text(json.dumps(meta))
    report(excluded_units=vouch)
    assert any("ledger" in p for p in bs.hankel_problems(pack, audit)[0])
    report(excluded_units=vouch, ledger_sha256="3" * 64)
    assert bs.hankel_problems(pack, audit)[0] == []
    meta["code_dirty"] = ["exp1/hankel_analyze.py"]
    (pack / "meta.json").write_text(json.dumps(meta))
    report(excluded_units=vouch, ledger_sha256="3" * 64)
    assert any("uncommitted" in p for p in bs.hankel_problems(pack, audit)[0])
    meta["code_dirty"] = []
    # M8: a pack (and a matching report) without the whole-kernel source; contradictory completeness records
    for edit, words in ((lambda m: m.update(sources={k: v for k, v in m["sources"].items() if k != "whole_kernel.json"}), "without whole_kernel.json"),
                        (lambda m: m.update(missing_whole=["cross/out/mamba_trained~olmo_trained"]), "whole-kernel comparisons (M8) missing"),
                        (lambda m: m.pop("missing_whole"), "does not record itself as complete"),
                        (lambda m: m.update(complete="yes"), "does not record itself as complete")):
        m = json.loads(json.dumps(meta))
        edit(m)
        (pack / "meta.json").write_text(json.dumps(m))
        report(excluded_units=vouch, ledger_sha256="3" * 64, sources=m["sources"])
        assert any(words in p for p in bs.hankel_problems(pack, audit)[0]), words
    (pack / "meta.json").write_text(json.dumps(meta))
    report(excluded_units=vouch, ledger_sha256="3" * 64)
    assert bs.hankel_problems(pack, audit)[0] == []


@needs_full
def test_exclusion_record_from_a_failed_manifest(tmp_path):
    tol = ph.hankel_constants()["TOL"]
    e = ph.exclusion(FAILED, tol, "full")
    m = json.loads((FAILED / "manifest.json").read_text())
    assert e["unit"] == "mamba_init" and e["blocks_failed"] == [b for b in (0, 6, 12, 18, 23) if not m["blocks"][str(b)]["gates"]["passed"]]
    assert all(x["value"] > x["limit"] for x in e["failed"]) and e["manifest_sha256"] == sha(FAILED / "manifest.json")
    assert {x["gate"] for x in e["passed_everywhere"]} >= {"shift", "permuted", "store"}
    with pytest.raises(ph.PackError, match="stage"):
        ph.exclusion(FAILED, tol, "pilot")

    def variant(edit):
        d = tmp_path / f"v{len(list(tmp_path.iterdir()))}"
        d.mkdir()
        mm = json.loads(json.dumps(m))
        edit(mm)
        (d / "manifest.json").write_text(json.dumps(mm))
        return d
    with pytest.raises(ph.PackError, match="passed"):                       # a passing unit cannot be excluded
        ph.exclusion(variant(lambda mm: mm.update(passed=True)), tol, "full")
    def under(mm):                                                          # values under the limits but flagged failed
        for b in mm["blocks"].values():
            b["gates"].update(R=1e-6, W=1e-6, D=1e-6)
    with pytest.raises(ph.PackError, match="pass flag"):
        ph.exclusion(variant(under), tol, "full")


@needs_full
def test_full_pack_records_the_exclusion_and_refuses_without_it(tmp_path):
    import build_site as bs
    meta = ph.pack(FULL, PROBE, tmp_path / "with", [FAILED], LEDGER, FAILED.parent)
    assert meta["complete"] and meta["missing_units"] == [] and [e["unit"] for e in meta["excluded_units"]] == ["mamba_init"]
    F = json.loads((tmp_path / "with" / "facts.json").read_text())
    assert F["excluded.mamba_init.blocks_failed"]["text"] == "12, 18 and 23" and F["random.models"]["text"] == "Pythia-160m and OLMo-1B"
    C = json.loads((tmp_path / "with" / "charts.json").read_text())
    assert [r["cells"][0]["text"] for r in C["m6_summary"]["rows"]][::2] == ["trained and trained", "trained and random weights",
                                                                           "random weights and random weights"]
    assert len(C["m6_summary"]["rows"]) == 6 and [c["label"] for c in C["m6_summary"]["columns"]] == ["pair of models", "origin", "rank 4", "rank 8", "rank 16"]
    assert all(len(r["cells"]) == 5 for r in C["m6_summary"]["rows"])
    assert len(C["sensitivity_table"]["rows"]) == 25 and len(C["sensitivity_table"]["columns"]) == 8
    assert all(len(r["cells"]) == 8 for r in C["sensitivity_table"]["rows"]) and "m6_twin" in C and "m4_init" in C
    assert F["checks.g3_cases"]["value"] == 126 and F["checks.g2_cuts"]["text"] == "1, 8, 264 and 512"
    import gen_h1                                       # every sentence check of the entry holds on the full data
    gen_h1.run_hankel(tmp_path / "with", tmp_path / "x")
    bare = ph.pack(FULL, PROBE, tmp_path / "without", [], LEDGER)
    assert not bare["complete"] and bare["missing_units"] == ["mamba_init"] and bare["excluded_units"] == []
    assert any("units missing: mamba_init" in p for p in bs.hankel_problems(tmp_path / "without", tmp_path / "none.json")[0])
    fake = tmp_path / "pythia_init"                     # a failed manifest naming a unit that is in the analysis
    fake.mkdir()
    m = json.loads((FAILED / "manifest.json").read_text())
    m.update(checkpoint="pythia")
    (fake / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(ph.PackError, match="also in the analysis"):
        ph.pack(FULL, PROBE, tmp_path / "x", [fake], LEDGER)
    with pytest.raises(ph.PackError, match="not a failed full run"):   # the ledger must record that attempt as failed
        L = json.loads(LEDGER.read_text())
        for c in L["calls"]:
            if c["unit"] == "mamba_init":
                c["attempt"] = "other"
        (tmp_path / "ledger.json").write_text(json.dumps(L))
        ph.pack(FULL, PROBE, tmp_path / "y", [FAILED], tmp_path / "ledger.json")



@needs_pilot
def test_random_weights_units_are_packed_and_charted(tmp_path, monkeypatch):
    """The full run adds <checkpoint>_init units; stand them in by relabelling the pilot's trained units."""
    src = tmp_path / "an"
    shutil.copytree(PILOT, src)
    R = json.loads((src / "results.json").read_text())
    emb = dict(np.load(src / "embeddings.npz"))
    for u in list(R["units"]):
        v = u.replace("_trained", "_init")
        R["units"][v] = dict(R["units"][u], weights="init")
        shutil.copy(src / f"{u}.npz", src / f"{v}.npz")
        emb.update({k.replace(u, v): x for k, x in emb.items() if k.startswith(u + "/")})
    for key, table in R["cross"].items():
        for pair in list(table):
            table[pair.replace("_trained", "_init")] = table[pair]
    (src / "results.json").write_text(json.dumps(R))
    np.savez(src / "embeddings.npz", **emb)
    real = ph.hankel_constants()
    stages = {**real["STAGES"], "pilot": dict(real["STAGES"]["pilot"], weights=("trained", "init"))}
    monkeypatch.setattr(ph, "hankel_constants", lambda: {**real, "STAGES": stages})
    meta = ph.pack(src, PROBE, tmp_path / "pack")
    assert meta["weights"] == ["trained", "init"] and len(meta["units"]) == 6
    assert not meta["complete"] and meta["missing_cross"]          # mixed trained~init grids absent in this stand-in
    charts = json.loads((tmp_path / "pack" / "charts.json").read_text())
    assert "m6_D_dot_average_init" in charts and "m6grid_init" in charts
    assert any("random weights" in s["name"] for s in charts["m2"]["panels"][0]["series"])
    import gen_h1
    with pytest.raises(gen_h1.ClaimError):            # the entry's sentences are written for the full run, not this stand-in
        gen_h1.run_hankel(tmp_path / "pack", tmp_path / "x")


@needs_full
def test_m8_whole_kernel_is_packed_and_required(tmp_path):
    """M8 (SPEC_HANKEL section 10): facts and charts read whole_kernel.json; a pack without it, or with a pair or a key
    missing or extra, is not complete; impossible values are refused."""
    src = tmp_path / "an"
    src.mkdir()
    for p in FULL.iterdir():
        (src / p.name).symlink_to(p)
    W = json.loads((FULL / "whole_kernel.json").read_text())
    for u in W["units"].values():           # the file before the re-run had one energy key (primary view only)
        for x in u.values():
            if "energy_in_leading_modes" in x:
                x["leading_energy_primary"] = x.pop("energy_in_leading_modes")
                x.setdefault("leading_energy_output", 0.5)

    def write(w):
        (src / "whole_kernel.json").unlink()
        (src / "whole_kernel.json").write_text(json.dumps(w))
    write(W)
    meta = ph.pack(src, PROBE, tmp_path / "p", [FAILED], LEDGER, FAILED.parent)
    assert meta["complete"] and meta["missing_whole"] == [] and meta["sources"]["whole_kernel.json"] == sha(src / "whole_kernel.json")
    F = json.loads((tmp_path / "p" / "facts.json").read_text())
    C = json.loads((tmp_path / "p" / "charts.json").read_text())
    tt = [c for p, row in W["cross"]["D"].items() if p.count("trained") == 2 for c in row.values()]
    assert F["m8.D.TT.cells"]["value"] == len(tt) == 15
    assert F["m8.D.TT.above"]["value"] == sum(c["alignment"] > c["alignment_null_max"] for c in tt)
    assert F["m8.D.TT.obs.min"]["value"] == min(c["alignment"] for c in tt)
    assert F["m8.bank.trained.min"]["value"] == min(x["bank_alignment"] for u, b in W["units"].items() if u.endswith("trained") for x in b.values())
    pan = C["m8_cross_D"]["panels"][0]
    cell = W["cross"]["D"]["mamba_trained~pythia_trained"]["0x0"]
    assert pan["title"] == "Pythia-160m and Mamba-130m" and pan["series"][0]["values"][0] == cell["alignment"]
    assert pan["series"][2]["values"][0] == cell["alignment_null_max"] and len(C["m8_cells_table"]["rows"]) == 100
    import gen_h1
    gen_h1.run_hankel(tmp_path / "p", tmp_path / "x")
    # incomplete: a pair absent, an extra block pair, a unit absent, or no file at all
    for edit, words in ((lambda w: w["cross"]["out"].pop("olmo_init~olmo_trained"), "cross/out/olmo_init~olmo_trained"),
                        (lambda w: w["cross"]["D"]["mamba_trained~olmo_trained"].update({"0x4": w["cross"]["D"]["mamba_trained~olmo_trained"]["0x0"]}),
                         "cross/D/mamba_trained~olmo_trained"),
                        (lambda w: w["units"].pop("pythia_init"), "units")):
        w = json.loads(json.dumps(W))
        edit(w)
        write(w)
        m = ph.pack(src, PROBE, tmp_path / "q", [FAILED], LEDGER, FAILED.parent)
        assert not m["complete"] and any(x.startswith(words) for x in m["missing_whole"]), (words, m["missing_whole"])
    (src / "whole_kernel.json").unlink()
    m = ph.pack(src, PROBE, tmp_path / "q", [FAILED], LEDGER, FAILED.parent)
    assert not m["complete"] and m["missing_whole"] == ["whole_kernel.json"] and "whole_kernel.json" not in m["sources"]
    # refused: values no whole-kernel run can give
    cellpath = lambda w: w["cross"]["D"]["mamba_trained~olmo_trained"]["0x0"]
    for edit, words in ((lambda w: w["null"].update(draws=999), "draws"),
                        (lambda w: cellpath(w).update(alignment=1.5), "out of range"),
                        (lambda w: cellpath(w).update(alignment_null_at_or_above=3), "null count disagrees"),
                        (lambda w: cellpath(w).update(procrustes_leading_null_at_or_above=5), "null count disagrees"),
                        (lambda w: w["units"]["olmo_trained"]["0"].pop("leading_energy_output"), "lacks a value")):
        w = json.loads(json.dumps(W))
        edit(w)
        (src / "whole_kernel.json").write_text(json.dumps(w))
        with pytest.raises(ph.PackError, match=words):
            ph.pack(src, PROBE, tmp_path / "r", [FAILED], LEDGER, FAILED.parent)
        (src / "whole_kernel.json").unlink()


@needs_full
def test_m8_partial_analysis_gives_the_usual_diagnostics(tmp_path):
    """A whole_kernel.json that exactly covers a partial analysis (trained OLMo or Pythia absent) must not stop the packer
    from writing an incomplete pack with missing_units."""
    W0 = json.loads((FULL / "whole_kernel.json").read_text())
    R0 = json.loads((FULL / "results.json").read_text())
    others = [u for u in R0["units"] if u not in ("olmo_trained", "pythia_trained")]
    for drop in (["olmo_trained"], ["pythia_trained"], others):      # the last keeps only trained OLMo and Pythia
        gone = "+".join(drop)
        src = tmp_path / gone
        src.mkdir()
        for p in FULL.iterdir():
            if p.name not in ("results.json", "whole_kernel.json"):
                (src / p.name).symlink_to(p)
        R = json.loads(json.dumps(R0))
        for d in drop:
            del R["units"][d]
            for table in R["cross"].values():
                for pair in [p for p in table if d in p.split("~")]:
                    del table[pair]
        W = json.loads(json.dumps(W0))
        for d in drop:
            del W["units"][d]
            for table in W["cross"].values():
                for pair in [p for p in table if d in p.split("~")]:
                    del table[pair]
        for u in W["units"].values():
            for x in u.values():
                if "energy_in_leading_modes" in x:
                    x["leading_energy_primary"] = x.pop("energy_in_leading_modes")
                    x.setdefault("leading_energy_output", 0.5)
        (src / "results.json").write_text(json.dumps(R))
        (src / "whole_kernel.json").write_text(json.dumps(W))
        meta = ph.pack(src, PROBE, tmp_path / f"p_{gone}", [FAILED], LEDGER, FAILED.parent)
        assert not meta["complete"] and set(meta["missing_units"]) >= set(drop) and meta["missing_whole"] == []
