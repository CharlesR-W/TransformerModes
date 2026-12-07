"""Primer tab, depth part: see gen_primer.py for the contract."""
import json
from pathlib import Path


def run(out: Path, xdir: Path, assets: Path, depth_release: Path):
    assets.mkdir(parents=True, exist_ok=True)
    facts = {}
    (xdir / "primer_depth.facts.json").write_text(json.dumps(facts, indent=1))
