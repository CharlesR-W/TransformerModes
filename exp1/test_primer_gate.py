"""The Primer release gate, against a fabricated report in the auditor's format."""
import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "site"))
import build_site as bs  # noqa: E402


def write(path, contents):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(contents, encoding="utf-8")


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def audit_case(tmp_path, monkeypatch):
    site, out, data, depth, fit, hankel = (tmp_path / p for p in ("site", "build", "data", "depth", "fit", "hankel"))
    audit = tmp_path / "audit_primer" / "report.json"
    monkeypatch.setattr(bs, "HERE", site)
    sources = {
        "depth_meta_sha256": depth / "meta.json", "fit_meta_sha256": fit / "meta.json",
        "hankel_meta_sha256": hankel / "meta.json", "stage_a_audit_sha256": data / "audit_a" / "report.json",
    }
    for name, path in sources.items():
        write(path, json.dumps({"source": name}))
    for name in bs.PRIMER_PRESENTATION:
        write(site / name, name)
    presentation = {p: file_hash(site / p) for p in bs.PRIMER_PRESENTATION}
    assets = ("assets/primer/hk/prefixes.json", "assets/primer/tabs/tabs.json", "assets/x/primer_hk.facts.json",
              "assets/x/primer_depth.facts.json", "assets/x/primer_census.facts.json")
    for name in (*assets, *(f"assets/x/{n}" for n in bs.PRIMER_SHARED_FACTS)):
        write(out / name, "{}")
    shared = {n: file_hash(out / "assets" / "x" / n) for n in bs.PRIMER_SHARED_FACTS}
    files = {p: file_hash(out / p) for p in assets}
    report = dict(
        audit="primer", passed=True,
        checks=[dict(group=group, name="test check", passed=True, detail="fixture")
                for group in ("facts", "figure_data", "page_numbers", "static")],
        inventory=dict(algorithm="sha256", count=len(files), files=files, digest=hashlib.sha256(
            json.dumps(files, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()),
        presentation_sha256=hashlib.sha256(json.dumps(presentation, sort_keys=True).encode()).hexdigest(),
        sources={name: file_hash(path) for name, path in sources.items()},
        shared_facts_sha256=hashlib.sha256(json.dumps(shared, sort_keys=True).encode()).hexdigest(),
    )
    write(audit, json.dumps(report))
    return (out, audit, data, depth, fit, hankel), report


def test_gate_accepts_matching_report(audit_case):
    args, _ = audit_case
    assert bs.primer_problems(*args) == []


def test_gate_requires_a_report(audit_case):
    args, _ = audit_case
    args[1].unlink()
    assert any("report" in p and "missing" in p for p in bs.primer_problems(*args))


@pytest.mark.parametrize(("field", "value", "expected"), [
    ("passed", False, "did not pass"),
    ("checks", [dict(group="facts", passed=True)], "no checks in group(s) figure_data, page_numbers, static"),
    ("checks", [dict(group="facts", passed=False)], "checks failed in group(s) facts"),
])
def test_gate_requires_passed_groups(audit_case, field, value, expected):
    args, report = audit_case
    report[field] = value
    write(args[1], json.dumps(report))
    assert any(expected in p for p in bs.primer_problems(*args))


@pytest.mark.parametrize("name", ("assets/primer/hk/prefixes.json", "assets/x/primer_depth.facts.json"))
def test_gate_refuses_changed_output(audit_case, name):
    args, _ = audit_case
    write(args[0] / name, '{"changed": true}')
    assert any(name in p for p in bs.primer_problems(*args))


def test_gate_refuses_changed_presentation(audit_case):
    args, _ = audit_case
    write(bs.HERE / "js/primer/diagrams.js", "// Changed")
    assert any("presentation_sha256 differs" in p for p in bs.primer_problems(*args))


@pytest.mark.parametrize("name", ("viewer.facts.json", "hk.facts.json"))
def test_gate_refuses_changed_shared_facts(audit_case, name):
    args, _ = audit_case
    write(args[0] / "assets" / "x" / name, '{"changed": true}')
    assert any("shared_facts_sha256 differs" in p for p in bs.primer_problems(*args))


@pytest.mark.parametrize("source", ("depth_meta_sha256", "fit_meta_sha256", "hankel_meta_sha256", "stage_a_audit_sha256"))
def test_gate_refuses_different_sources(audit_case, source):
    args, report = audit_case
    report["sources"][source] = "0" * 64
    write(args[1], json.dumps(report))
    assert any("sources differ" in p for p in bs.primer_problems(*args))


@pytest.mark.parametrize("field", ("count", "digest"))
def test_gate_requires_consistent_inventory(audit_case, field):
    args, report = audit_case
    del report["inventory"][field]
    write(args[1], json.dumps(report))
    assert any(f"inventory's {field} does not match" in p for p in bs.primer_problems(*args))


def test_gate_refuses_added_and_removed_assets(audit_case):
    args, _ = audit_case
    added, removed = "assets/primer/tabs/extra.png", "assets/primer/tabs/tabs.json"
    write(args[0] / added, "extra")
    (args[0] / removed).unlink()
    assert any(added in p and removed in p for p in bs.primer_problems(*args))
