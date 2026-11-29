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
PROBE = Path("/data/tm_acts/probe/probe.json")
needs_pilot = pytest.mark.skipif(not (PILOT / "results.json").is_file() or not PROBE.is_file(), reason="pilot data absent")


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
    assert meta["stage"] == "pilot" and meta["complete"] and n == 256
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
    meta["stage"] = "full"
    (pack / "meta.json").write_text(json.dumps(meta))

    def report(**over):
        files = {f"{pack.name}/{p.relative_to(pack).as_posix()}": sha(p) for p in pack.rglob("*") if p.is_file()}
        r = dict(passed=True, checks=[{"group": g, "name": g, "passed": True} for g in bs.HK_AUDIT_GROUPS],
                 presentation_sha256=bs.hk_presentation_sha256(),
                 sources=meta["sources"], pack_meta_sha256=sha(pack / "meta.json"),
                 inventory={"algorithm": "sha256", "files": files, "count": len(files), "digest": bs.canonical_digest(files)})
        r.update(over)
        audit.parent.mkdir(exist_ok=True)
        audit.write_text(json.dumps(r))
    report()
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
    gen_h1.run_hankel(tmp_path / "pack", tmp_path / "x")
    assert json.loads((tmp_path / "x" / "h1-layer-states.facts.json").read_text())["random_present"]["value"] == "yes"
