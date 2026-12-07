"""Primer tab, census part: see gen_primer.py for the contract."""
import json
from pathlib import Path


def run(out: Path, xdir: Path, assets: Path):
    assets.mkdir(parents=True, exist_ok=True)
    facts = {}
    (xdir / "primer_census.facts.json").write_text(json.dumps(facts, indent=1))
