"""Primer tab: figure assets and facts, made at build time from the studies' published data.

Called by build_site.py only when the Depth pack, its Procrustes fit and the Layer states pack are all part of the
build. Each part reads what the build has already copied into OUT (d/, dd/, hk/) plus, for Depth, the full-precision
release, and writes
  OUT/assets/primer/<part>/...          small JSON or binary files its figures fetch (js/primer/<part>.js)
  XDIR/primer_<part>.facts.json         {key: {"text": "..."}}, used in content/primer.html as {{fact:x.primer_<part>.<key>}}
Nothing here is typed by hand: every number is read or derived from those inputs.
"""
from pathlib import Path

import gen_primer_census
import gen_primer_depth
import gen_primer_hk


def run(out: Path, xdir: Path, depth_release: Path):
    assets = Path(out) / "assets" / "primer"
    gen_primer_depth.run(Path(out), Path(xdir), assets / "depth", Path(depth_release))
    gen_primer_census.run(Path(out), Path(xdir), assets / "census")
    gen_primer_hk.run(Path(out), Path(xdir), assets / "hk")
