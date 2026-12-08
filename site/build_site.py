"""Build the static TransformerModes site from a fetched Stage A data directory.

    TMPDIR=/var/tmp uv run --with numpy python site/build_site.py exp1/out            # release: needs a passing audit
    TMPDIR=/var/tmp uv run --with numpy python site/build_site.py data/fixture --dev  # development fixture
    python3 -m http.server 8765 --bind 127.0.0.1 -d build/site

DATA_DIR has the layout `exp1/modal_app.py fetch` writes: analysis/, audit_a/report.json, ledger/, site/ (the viewer
export of exp1/pack_site.py: manifest.json and one stage-a-data-*/ directory). Writes OUT (default build/site),
replaced on every build: index.html, css/, js/, vendor/, d/ (the viewer export, unchanged), assets/x/ (chart payloads
and facts written by xsite/gen_*.py from DATA_DIR).

Release builds (no --dev) fail unless the independent audit report is present, passed, and was run with the spec's
parameters; the data are not the development fixture; both models are present; the manifest's file inventory matches
the files on disk; and no answer placeholder is left (--allow-placeholders lifts only the last). With --dev every
page carries a "development fixture, not results" banner and these problems are listed in it instead.

The Procrustes fits between the two models (SPEC_DEPTH_PROCRUSTES.md; --procrustes, default DEPTH_DIR's sibling
site_procrustes/ when it exists) are copied to OUT/dd/procrustes/ and their facts to assets/x/depthfit.facts.json
({{fact:x.depthfit.<name>}}); a release refuses unless their audit (audit_procrustes/report.json beside them) passed,
verified exactly those files, and was run against the same depth pack. Without them the tab's fit markup is removed.

Entry D1 of the Experiments tab (content/experiments/d1-depth.html, facts and charts by xsite/gen_d1.py) is built with the
tab, from the copied pack and from the placement measures in the release (--depth-release, default DEPTH_DIR's parent:
units/<model>/<set>/tstar/facts.json, each checked against its done.json and the outputs hash meta.json records).

The "Depth embedding" tab is built only with --depth DEPTH_DIR, the output of exp1/pack_depth.py (for example
/data/tm_depth/site_depth). It is copied to OUT/dd/ and its facts.json becomes assets/x/depth.facts.json
({{fact:x.depth.<name>}}). Any build refuses if what the tab adds (dd/ plus depth_tab.html, js/depth.js,
css/depth.css) exceeds the cap the pack records (150 MB). A release build also refuses unless the pack is complete
(all 22 units, every panel, path and aggregate), was made from the current pipeline code and spec, matches its own
inventory, and the depth audit report (--depth-audit, default DEPTH_DIR/../audit_depth/report.json) has passed is
true, a non-empty checks list, and an sha256 inventory whose files are exactly the pack's, keyed
"<DEPTH_DIR name>/<path>" (for example "site_depth/u/pythia/d32/tstar/set.bin"), with the same hashes.

    TMPDIR=/var/tmp uv run --with numpy python site/build_site.py /var/tmp/tm_release --dev --depth /data/tm_depth/site_depth

The "Layer states" tab and Experiments entry H1 (SPEC_HANKEL.md) are built only with --hankel PACK, the output of
exp1/pack_hankel.py. PACK is copied to OUT/hk/, its facts.json becomes assets/x/hk.facts.json ({{fact:x.hk.<name>}}),
and xsite/gen_h1.py writes the entry's chart payloads and checks its sentences against the data. A release build
refuses unless the pack is the full run (not the pilot), complete (every unit, block, origin and cross-checkpoint grid,
every run gate passed, and the whole-kernel comparisons of SPEC_HANKEL section 10 for exactly these units), matches its own inventory, was made from the current exp1/pack_hankel.py, hankel_analyze.py,
hankel.py and SPEC_HANKEL.md, and its independent audit report (--hankel-audit, default PACK/../audit_hankel/report.json)
passed with every required check group (HK_AUDIT_GROUPS), records the same source hashes (results.json, embeddings.npz,
each unit's .npz, probe.json, whole_kernel.json) and the sha256 of the pack's meta.json, and holds a sha256 inventory keyed
"<PACK name>/<path>" equal to the pack's files (the full list of what the report must carry is beside HK_AUDIT_GROUPS).
A unit whose run gates failed is accepted as absent only with an exclusion record made from its manifest (pack_hankel.py
--excluded) that the audit vouches for; the pack's code must be committed. A --dev build includes an unaudited pack, lists these problems in the
banner, and marks the tab and the entry "unaudited" (and "pilot data" for the pilot).

The Primer is built when all three studies are included. Its audit (--primer-audit, default
DEPTH_RELEASE/audit_primer/report.json) must cover the generated assets, presentation files and source hashes of
this build. A --dev build lists audit problems in the banner and marks the tab "unaudited".
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "xsite"))

import build_x  # noqa: E402
from build_x import BuildError, require  # noqa: E402

GENERATORS = ("gen_viewer", "gen_e1", "gen_e2", "gen_e3", "gen_method")
EXPECTED_MODELS = {"pythia", "olmo"}


def log(*a):
    print("[site]", *a, flush=True)


def tokens_css(pal):
    def block(mode):
        p = pal[mode]
        lines = [f"  --{k}: {v};" for k, v in p.items() if not isinstance(v, list)]
        lines += [f"  --seq-{i}: {c};" for i, c in enumerate(p["seq"])]
        return "\n".join(lines)
    return (f"/* generated by build_site.py from palette.json */\n:root {{\n  color-scheme: light;\n{block('light')}\n}}\n"
            f"@media (prefers-color-scheme: dark) {{\n  :root:not([data-theme=\"light\"]) {{\n  color-scheme: dark;\n{block('dark')}\n  }}\n}}\n"
            f":root[data-theme=\"dark\"] {{\n  color-scheme: dark;\n{block('dark')}\n}}\n")


PUBLISHED = ("analysis", "site")      # everything the build reads or copies from DATA_DIR, apart from audit_a/ and ledger/


def sha256_file(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_digest(files):
    import hashlib
    return hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()


def inventory_problems(data: Path, report):
    """The audit must have verified exactly the files this build publishes: every file under analysis/ and site/ is
    hashed here, independently of the audit's own helper, and compared with the report's inventory."""
    if report.get("inventory_error"):
        return [f"the audit could not record its file inventory ({report['inventory_error']})"]
    inv = report.get("inventory")
    if not isinstance(inv, dict) or inv.get("algorithm") != "sha256" or not isinstance(inv.get("files"), dict):
        return ["the audit report has no sha256 inventory of the files it verified, so it cannot vouch for these files"]
    listed = inv["files"]
    problems = []
    if inv.get("count") is not None and inv["count"] != len(listed):
        problems.append(f"the audit inventory says {inv['count']} files but lists {len(listed)}")
    if inv.get("digest") is not None and inv["digest"] != canonical_digest(listed):
        problems.append("the audit inventory's digest does not match its own file list")
    on_disk = {p.relative_to(data).as_posix(): p for part in PUBLISHED for p in sorted((data / part).rglob("*")) if p.is_file()}
    unlisted = sorted(k for k in on_disk if k not in listed)
    changed = sorted(k for k, p in on_disk.items() if k in listed and sha256_file(p) != listed[k])
    missing = sorted(k for k in listed if k.split("/")[0] in PUBLISHED and k not in on_disk)
    for label, paths in (("not verified by the audit (absent from its inventory)", unlisted),
                         ("changed since the audit (hash differs)", changed), ("verified by the audit but missing here", missing)):
        if paths:
            problems.append(f"{len(paths)} file(s) {label}: {', '.join(paths[:5])}{' …' if len(paths) > 5 else ''}")
    try:                                     # the audit's own helper, as a second opinion when it is available
        sys.path.insert(0, str(ROOT / "exp1"))
        from audit_a import verify_inventory  # noqa: PLC0415
        differ = verify_inventory(report, data)
        if differ:
            problems.append(f"audit_a.verify_inventory reports {len(differ)} problem(s): {', '.join(map(str, differ[:5]))}")
    except ImportError:
        problems.append("exp1/audit_a.py has no verify_inventory, so the audit's own inventory check could not run")
    except Exception as e:                   # noqa: BLE001 - report, do not crash the check
        problems.append(f"audit_a.verify_inventory failed: {type(e).__name__}: {e}")
    finally:
        if sys.path and sys.path[0] == str(ROOT / "exp1"):
            sys.path.pop(0)
    return problems


def release_problems(data: Path):
    """Everything that makes DATA_DIR unfit to publish as results. Empty list = fit."""
    problems = []
    if (data / "FIXTURE.json").exists():
        problems.append("this is the development fixture (FIXTURE.json), not fetched results")
    report_path = data / "audit_a" / "report.json"
    if not report_path.is_file():
        problems.append("the independent audit report audit_a/report.json is missing")
    else:
        report = build_x.read_json(report_path)
        if report.get("passed") is not True or not report.get("checks"):
            failed = sorted({c["name"] for c in report.get("checks", []) if not c.get("passed")})
            scopes = sum(not c.get("passed") for c in report.get("checks", []))
            problems.append("the independent audit did not pass" + (f": {', '.join(failed)} failed in {scopes} scope(s)" if failed else
                                                                    f" ({report.get('error', 'no checks recorded')})"))
        if report.get("spec_parameters") is not True:
            problems.append("the audit was not run with the spec's parameters (spec_parameters is not true)")
        problems += inventory_problems(data, report)
    if not (data / "analysis" / "probe_summary.json").is_file():
        problems.append("analysis/probe_summary.json is missing (document table, rejection counts, stitched sources)")
    manifest = build_x.read_json(data / "site" / "manifest.json")
    if set(manifest.get("models", [])) != EXPECTED_MODELS:
        problems.append(f"models are {manifest.get('models')}, expected Pythia and OLMo")
    folder = data / "site" / manifest["data_directory"]
    on_disk = {p.relative_to(folder).as_posix(): p.stat().st_size for p in folder.rglob("*") if p.is_file()}
    listed = {k: v["bytes"] for k, v in manifest["files"].items()}
    if on_disk != listed:
        problems.append(f"viewer export inventory differs from its manifest ({len(set(on_disk) ^ set(listed))} paths, "
                        f"{sum(on_disk.get(k) != v for k, v in listed.items())} sizes)")
    return problems


DEPTH_ASSETS = ("depth_tab.html", "js/depth.js", "css/depth.css")
DEPTH_CAP_BYTES = 150_000_000      # SPEC_DEPTH.md section 8: what the Depth embedding tab adds to the site


def depth_problems(depth: Path, audit_path: Path):
    """Everything that makes the packed depth data unfit to publish (empty list = fit), and the audit report read."""
    problems = []
    meta = build_x.read_json(depth / "meta.json")
    if not meta.get("complete"):
        miss = meta.get("missing_units", [])
        problems.append(f"the depth pack is partial: {len(miss)} of {len(meta.get('units', {}))} embeddings missing"
                        + (f" ({', '.join(miss[:4])}{' …' if len(miss) > 4 else ''})" if miss else ""))
        if meta.get("incomplete_units"):
            problems.append(f"depth units packed without some panels or paths: {', '.join(meta['incomplete_units'])}")
        if meta.get("stale_units"):
            problems.append(f"depth units built with other pipeline code or spec than the current: {', '.join(meta['stale_units'])}")
        absent = [k for k, v in meta.get("aggregates", {}).items() if not v]
        if absent:
            problems.append(f"depth aggregates not computed yet: {', '.join(absent)}")
    try:
        sys.path.insert(0, str(ROOT / "exp1"))
        import pack_depth  # noqa: PLC0415
        if meta.get("code_sha256") != pack_depth.code_hash() or meta.get("spec_sha256") != pack_depth.file_hash(pack_depth.SPEC):
            problems.append("the depth pack was made from other pipeline code or another SPEC_DEPTH.md than the current ones")
    finally:
        if sys.path and sys.path[0] == str(ROOT / "exp1"):
            sys.path.pop(0)
    listed = meta.get("files", {})
    on_disk = {p.relative_to(depth).as_posix(): p for p in sorted(depth.rglob("*")) if p.is_file() and p.name != "meta.json"}
    bad = sorted(set(on_disk) ^ set(listed)) + sorted(k for k in on_disk if k in listed and sha256_file(on_disk[k]) != listed[k]["sha256"])
    if bad:
        problems.append(f"{len(bad)} depth file(s) differ from the pack's own inventory: {', '.join(bad[:5])}")
    if not audit_path.is_file():
        problems.append(f"the independent depth audit report {audit_path} is missing")
        return problems, None
    report = build_x.read_json(audit_path)
    if report.get("passed") is not True or not report.get("checks"):
        problems.append("the independent depth audit did not pass")
    inv = report.get("inventory")
    if not isinstance(inv, dict) or inv.get("algorithm") != "sha256" or not isinstance(inv.get("files"), dict):
        problems.append("the depth audit report has no sha256 inventory, so it cannot vouch for the site data")
        return problems, report
    prefix = depth.name + "/"
    audited = {k[len(prefix):]: v for k, v in inv["files"].items() if k.startswith(prefix)}
    everything = {**{k: sha256_file(p) for k, p in on_disk.items()}, "meta.json": sha256_file(depth / "meta.json")}
    diff = sorted(set(everything) ^ set(audited)) + sorted(k for k in everything if k in audited and audited[k] != everything[k])
    if diff:
        problems.append(f"{len(diff)} depth site file(s) not as the audit verified them: {', '.join(diff[:5])}")
    if inv.get("digest") is not None and inv["digest"] != canonical_digest(inv["files"]):
        problems.append("the depth audit inventory's digest does not match its own file list")
    return problems, report


FIT_FILES = ("facts.json", "meta.json", "procrustes.json")      # exp1/procrustes_depth.py pack


def procrustes_problems(fit: Path, audit_path: Path, depth: Path):
    """Everything that makes the Procrustes fit pack (SPEC_DEPTH_PROCRUSTES.md) unfit to publish beside the depth pack
    DEPTH (empty list = fit), and the audit report read. The fit must be paired with exactly this depth pack (the
    sha256 of its meta.json), its files must be the pack's own inventory, and its independent audit must have passed,
    verified exactly these files under "<FIT name>/<file>", and recorded the same depth pack."""
    problems = []
    on_disk = sorted(p.relative_to(fit).as_posix() for p in fit.rglob("*") if not p.is_dir())
    if on_disk != sorted(FIT_FILES):
        problems.append(f"the fit pack holds {on_disk}, not {list(FIT_FILES)}")
        return problems, None
    meta = build_x.read_json(fit / "meta.json")
    listed = meta.get("files", {})
    bad = sorted(k for k in FIT_FILES if k != "meta.json" and listed.get(k, {}).get("sha256") != sha256_file(fit / k))
    if bad or set(listed) != set(FIT_FILES) - {"meta.json"}:
        problems.append(f"fit file(s) differ from the fit pack's own inventory: {', '.join(bad) or 'file list'}")
    depth_meta = sha256_file(depth / "meta.json")
    if meta.get("depth_pack_meta_sha256") != depth_meta:
        problems.append("the fit pack was made for another depth pack (depth meta.json hash differs)")
    try:
        sys.path.insert(0, str(ROOT / "exp1"))
        import procrustes_depth  # noqa: PLC0415
        if meta.get("code_sha256") != procrustes_depth.file_hash(Path(procrustes_depth.__file__)) or \
                meta.get("spec_sha256") != procrustes_depth.file_hash(procrustes_depth.SPEC):
            problems.append("the fit pack was made from other code or another SPEC_DEPTH_PROCRUSTES.md than the current ones")
    finally:
        if sys.path and sys.path[0] == str(ROOT / "exp1"):
            sys.path.pop(0)
    if not audit_path.is_file():
        problems.append(f"the independent fit audit report {audit_path} is missing")
        return problems, None
    report = build_x.read_json(audit_path)
    if report.get("passed") is not True or not report.get("checks"):
        problems.append("the independent fit audit did not pass")
    if report.get("depth_pack_meta_sha256") != depth_meta:
        problems.append("the fit audit was run against another depth pack (its recorded depth meta.json hash differs)")
    inv = report.get("inventory")
    if not isinstance(inv, dict) or inv.get("algorithm") != "sha256" or not isinstance(inv.get("files"), dict):
        problems.append("the fit audit report has no sha256 inventory, so it cannot vouch for the fit files")
        return problems, report
    prefix = fit.name + "/"
    audited = {k[len(prefix):]: v for k, v in inv["files"].items() if k.startswith(prefix)}
    everything = {k: sha256_file(fit / k) for k in FIT_FILES}
    diff = sorted(set(everything) ^ set(audited)) + sorted(k for k in everything if k in audited and audited[k] != everything[k])
    if diff:
        problems.append(f"{len(diff)} fit file(s) not as the fit audit verified them: {', '.join(diff[:5])}")
    if inv.get("digest") is not None and inv["digest"] != canonical_digest(inv["files"]):
        problems.append("the fit audit inventory's digest does not match its own file list")
    return problems, report


HK_ASSETS = ("hankel_tab.html", "js/hankel.js", "css/hankel.css")
HK_CAP_BYTES = 40_000_000          # what the Layer states tab and entry H1 add to the site (the full pack is about 6 MB)
HK_SCHEMA = "hankel-site-v1"
# The independent audit of the layer-states pack must report checks in each of these groups, all passed:
#   inputs      the source files (results.json, embeddings.npz, <unit>.npz, probe.json) hash to the recorded values, and
#               the unit directories' gates and manifests are the ones the analysis read
#   measures    M1 to M7 recomputed from the saved Gram matrices with the auditor's own code
#   embeddings  every coordinate decoded from emb/*.bin against the eigenvectors of the auditor's own kernels
#   rows_tokens each row's document, cut and the hover's token strings against probe.json
#   charts      every plotted value in charts.json against the recomputed measures
#   facts       every number in facts.json, and each sentence check in xsite/gen_h1.py, against the recomputed measures
#   whole_kernel  M8 (SPEC_HANKEL section 10, post hoc), recomputed from the saved Gram matrices with the auditor's own
#               code: per unit and block the two banks' alignment and Procrustes cosine, the answer table against the
#               output view, and both leading-mode energy shares (leading_energy_primary, leading_energy_output); per view
#               (D, out), pair of units and matched-depth block pair the alignment, the full-rank Procrustes cosine and the
#               leading-128-mode Procrustes cosine, each null's mean, maximum and at-or-above count under the specified
#               permutations (1,000 draws, default_rng(1)); that whole_kernel.json holds exactly the analysed units,
#               blocks, views, pairs and block pairs; and every m8_* chart value and table cell, with the labels naming
#               each view, pair and block, against the recomputed values. The leading-mode null is compared only with
#               the leading-mode observation (procrustes_leading), never with the full-rank value.
HK_AUDIT_GROUPS = ("inputs", "measures", "embeddings", "rows_tokens", "charts", "facts", "whole_kernel")
# Besides the groups, the report must carry (all checked in hankel_problems below; this is the one place they are listed):
#   passed: true; checks: [{group, name, passed}, ...] with every group above present and passing
#   sources            equal to meta.json "sources" (results.json, embeddings.npz, <unit>.npz, probe.json and
#                      whole_kernel.json sha256); a release also refuses a pack whose sources lack whole_kernel.json
#   pack_meta_sha256   sha256 of the pack's meta.json
#   presentation_sha256  hk_presentation_sha256() of the page files (HK_PRESENTATION)
#   inventory          {algorithm: "sha256", files: {"<PACK name>/<path>": sha256, ...}, digest?} equal to the pack's files
#   excluded_units     {unit: {attempt, manifest_sha256, passed: true}} with exactly the units in meta.json
#                      "excluded_units": the auditor read each excluded unit's own manifest (independently fetched), found
#                      its attempt to be that stage's failed call in the launcher's ledger, and re-derived from the frozen
#                      limits in exp1/hankel.py (TOL) that the recorded gate values fail; {} when nothing is excluded
#   ledger_sha256      equal to meta.json "spend.sha256" (the ledger the spend facts were read from) when the pack has spend
# The "facts" group is expected to cover every fact in facts.json, including the M8 facts (m8.*, read from
# whole_kernel.json), those read from the ledger (spend.*), from
# the excluded unit's manifest (excluded.*) and from the analysed units' manifests (checks.*: the cuts the intervention
# check sampled and the next-step check's sample size; their sha256 are in meta.json "run_checks.manifests").
# A unit of the stage that is absent from the analysis is accepted only with such an exclusion record (exp1/pack_hankel.py
# --excluded, written from the unit's manifest); absent without one, the release refuses ("units missing").


# What turns the audited data into what readers see; the audit must record the hash of exactly these files, so a
# passing report is not reused after a sentence, a sentence check or the tab's text changes.
HK_PRESENTATION = ("xsite/gen_h1.py", "content/experiments/h1-layer-states.html", "content/experiments/_lede_hk.html",
                   "hankel_tab.html", "js/hankel.js")


def hk_presentation_sha256():
    import hashlib
    return hashlib.sha256(json.dumps({p: sha256_file(HERE / p) for p in HK_PRESENTATION}, sort_keys=True).encode()).hexdigest()


def hankel_problems(pack: Path, audit_path: Path):
    """Everything that makes the layer-states pack unfit to publish (empty list = fit), and the audit report read."""
    problems = []
    meta = build_x.read_json(pack / "meta.json")
    if meta.get("schema") != HK_SCHEMA:
        return [f"the pack's schema is {meta.get('schema')!r}, not {HK_SCHEMA!r}"], None
    if meta.get("stage") != "full":
        problems.append(f"this is the {meta.get('stage')} ({len(set(meta['rows']['documents']))} documents), not the full run")
    lists = (("missing_units", "units missing"), ("missing_cross", "cross-checkpoint grids missing"),
             ("failed_gates", "blocks whose run gates did not pass"), ("missing_whole", "whole-kernel comparisons (M8) missing"))
    for key, label in lists:
        if meta.get(key):
            problems.append(f"{label}: {', '.join(meta[key][:6])}{' …' if len(meta[key]) > 6 else ''}")
    if meta.get("complete") is not True or any(not isinstance(meta.get(k), list) for k, _ in lists) or any(meta[k] for k, _ in lists):
        problems.append("the pack does not record itself as complete (complete is true and every missing-list present and empty)")
    if not (meta.get("sources") or {}).get("whole_kernel.json"):
        problems.append("the pack was made without whole_kernel.json (M8, exp1/hankel_analyze.py whole)")
    present = {u["key"] for u in meta.get("units", [])}
    for e in meta.get("excluded_units", []):
        fails = e.get("failed") or []
        real = [x for x in fails if (x.get("gate") == "all_saved_finite" and x.get("value") is None)
                or (isinstance(x.get("value"), (int, float)) and isinstance(x.get("limit"), (int, float)) and not x["value"] <= x["limit"])]
        if e.get("unit") in present or e.get("unit") not in meta.get("expected_units", []) or not fails or len(real) != len(fails) \
                or not e.get("manifest_sha256") or not e.get("attempt"):
            problems.append(f"the exclusion record of {e.get('unit')} is not a failed run of a unit of this stage (malformed)")
    try:
        sys.path.insert(0, str(ROOT / "exp1"))
        import pack_hankel  # noqa: PLC0415
        if meta.get("code_sha256") != pack_hankel.code_hash() or meta.get("spec_sha256") != pack_hankel.file_hash(pack_hankel.SPEC):
            problems.append("the pack was made from other code (pack_hankel.py, hankel_analyze.py, hankel.py) or another SPEC_HANKEL.md than the current ones")
        const = pack_hankel.hankel_constants()
        stage = const["STAGES"].get(meta.get("stage"))
        if stage:   # every unit of the stage is analysed or excluded with a record, never both, nothing else
            want = {f"{c}_{w}" for c in const["CHECKPOINTS"] for w in stage["weights"]}
            got = [u["key"] for u in meta.get("units", [])]
            gone = [e.get("unit") for e in meta.get("excluded_units", []) if isinstance(e, dict)]
            if set(got) | set(gone) != want or set(got) & set(gone) or len(got) + len(gone) != len(want):
                lost = sorted(want - set(got) - set(gone))
                problems.append("the pack's units and exclusion records do not cover exactly the stage's units"
                                + (f" (no record of: {', '.join(lost)})" if lost else ""))
        dirty = meta.get("code_dirty"), pack_hankel.dirty()
        if dirty[0] is None or dirty[1] is None or dirty[0] or dirty[1]:
            problems.append("the pack's code or spec had uncommitted changes when packed or has them now ("
                            + (", ".join(sorted(set((dirty[0] or []) + (dirty[1] or [])))) or "git status unavailable")
                            + "), so the code hash does not name a committed revision")
    finally:
        if sys.path and sys.path[0] == str(ROOT / "exp1"):
            sys.path.pop(0)
    listed = meta.get("files", {})
    on_disk = {p.relative_to(pack).as_posix(): p for p in sorted(pack.rglob("*")) if p.is_file() and p.name != "meta.json"}
    bad = sorted(set(on_disk) ^ set(listed)) + sorted(k for k in on_disk if k in listed and sha256_file(on_disk[k]) != listed[k]["sha256"])
    if bad:
        problems.append(f"{len(bad)} file(s) differ from the pack's own inventory: {', '.join(bad[:5])}")
    if not audit_path.is_file():
        problems.append(f"the independent layer-states audit report {audit_path} is missing")
        return problems, None
    report = build_x.read_json(audit_path)
    checks = report.get("checks")
    if report.get("passed") is not True or not isinstance(checks, list) or not checks:
        problems.append("the independent layer-states audit did not pass")
    else:
        groups = {}
        for c in checks:
            groups.setdefault(c.get("group"), []).append(c.get("passed") is True)
        absent = [g for g in HK_AUDIT_GROUPS if g not in groups]
        failed = sorted(str(g) for g, v in groups.items() if not all(v))
        if absent:
            problems.append(f"the audit has no checks in group(s) {', '.join(absent)}")
        if failed:
            problems.append(f"audit checks failed in group(s) {', '.join(failed)}")
    want = {e["unit"]: {"attempt": e["attempt"], "manifest_sha256": e["manifest_sha256"], "passed": True}
            for e in meta.get("excluded_units", []) if isinstance(e, dict) and "unit" in e}
    if report.get("excluded_units") != want:
        problems.append("the audit does not vouch for exactly the pack's excluded units (excluded_units: "
                        + (", ".join(want) or "none expected") + ")")
    if meta.get("spend") and report.get("ledger_sha256") != meta["spend"].get("sha256"):
        problems.append("the audit did not check the spend against the same ledger (ledger_sha256 differs)")
    if report.get("sources") != meta.get("sources"):
        problems.append("the audit checked other source files than the pack was made from (sources differ)")
    if report.get("presentation_sha256") != hk_presentation_sha256():
        problems.append("the audit checked other page text or sentence checks than these (presentation_sha256 differs: "
                        + ", ".join(HK_PRESENTATION) + ")")
    if report.get("pack_meta_sha256") != sha256_file(pack / "meta.json"):
        problems.append("the audit was run against another pack (its recorded meta.json hash differs)")
    inv = report.get("inventory")
    if not isinstance(inv, dict) or inv.get("algorithm") != "sha256" or not isinstance(inv.get("files"), dict):
        problems.append("the layer-states audit report has no sha256 inventory, so it cannot vouch for the files")
        return problems, report
    prefix = pack.name + "/"
    audited = {k[len(prefix):]: v for k, v in inv["files"].items() if k.startswith(prefix)}
    everything = {**{k: sha256_file(p) for k, p in on_disk.items()}, "meta.json": sha256_file(pack / "meta.json")}
    diff = sorted(set(everything) ^ set(audited)) + sorted(k for k in everything if k in audited and audited[k] != everything[k])
    if diff:
        problems.append(f"{len(diff)} layer-states file(s) not as the audit verified them: {', '.join(diff[:5])}")
    if inv.get("digest") is not None and inv["digest"] != canonical_digest(inv["files"]):
        problems.append("the layer-states audit inventory's digest does not match its own file list")
    return problems, report


PRIMER_AUDIT_GROUPS = ("facts", "figure_data", "page_numbers", "static")
PRIMER_PRESENTATION = (
    "content/primer.html", "js/primer.js", "js/primer/util.js", "js/primer/diagrams.js", "js/primer/depth.js",
    "js/primer/census.js", "js/primer/hk.js", "js/primer/tabs.js", "xsite/gen_primer.py", "xsite/gen_primer_depth.py",
    "xsite/gen_primer_census.py", "xsite/gen_primer_hk.py", "primer/make_toys.py",
)
PRIMER_FACTS = ("assets/x/primer_census.facts.json", "assets/x/primer_depth.facts.json", "assets/x/primer_hk.facts.json")
# Other studies' fact files whose records the Primer's text also quotes; the audit records their hash, so a passing
# report is not reused after one of them changes.
PRIMER_SHARED_FACTS = ("viewer.facts.json", "depth.facts.json", "d1-depth.facts.json", "e1-neighbours.facts.json",
                       "hk.facts.json")


def primer_problems(out: Path, audit_path: Path, data: Path, depth: Path, fit: Path, hankel: Path):
    """Check that the independent audit covers this build's Primer files and inputs."""
    import hashlib

    if not audit_path.is_file():
        return [f"the independent Primer audit report {audit_path} is missing"]
    try:
        report = build_x.read_json(audit_path)
    except BuildError as e:
        return [f"could not read the independent Primer audit report: {e}"]
    if not isinstance(report, dict) or report.get("audit") != "primer":
        return [f"{audit_path} is not a Primer audit report"]

    problems = []
    if report.get("passed") is not True:
        problems.append("the independent Primer audit did not pass")
    checks = report.get("checks")
    if not isinstance(checks, list) or any(not isinstance(c, dict) or not isinstance(c.get("group"), str)
                                           or not c["group"] for c in checks):
        problems.append("the Primer audit report has invalid checks")
    else:
        present = {c["group"] for c in checks}
        absent = [g for g in PRIMER_AUDIT_GROUPS if g not in present]
        failed = sorted({c["group"] for c in checks if c.get("passed") is not True})
        if absent:
            problems.append(f"the Primer audit has no checks in group(s) {', '.join(absent)}")
        if failed:
            problems.append(f"Primer audit checks failed in group(s) {', '.join(failed)}")

    presentation = {p: sha256_file(HERE / p) for p in PRIMER_PRESENTATION}
    if report.get("presentation_sha256") != hashlib.sha256(json.dumps(presentation, sort_keys=True).encode()).hexdigest():
        problems.append("the Primer presentation differs from what the audit checked (presentation_sha256 differs)")
    source_paths = {
        "depth_meta_sha256": depth / "meta.json", "fit_meta_sha256": fit / "meta.json",
        "hankel_meta_sha256": hankel / "meta.json", "stage_a_audit_sha256": data / "audit_a" / "report.json",
    }
    missing = [str(p) for p in source_paths.values() if not p.is_file()]
    if missing:
        problems.append(f"Primer source file(s) missing: {', '.join(missing)}")
    elif report.get("sources") != {k: sha256_file(p) for k, p in source_paths.items()}:
        problems.append("the Primer audit checked different source files (sources differ)")

    shared = [out / "assets" / "x" / name for name in PRIMER_SHARED_FACTS]
    missing = [p.name for p in shared if not p.is_file()]
    if missing:
        problems.append(f"fact file(s) the Primer quotes are missing from the build: {', '.join(missing)}")
    elif report.get("shared_facts_sha256") != hashlib.sha256(
            json.dumps({p.name: sha256_file(p) for p in shared}, sort_keys=True).encode()).hexdigest():
        problems.append("the other studies' facts the Primer quotes differ from what the audit checked "
                        "(shared_facts_sha256 differs)")

    inv = report.get("inventory")
    if not isinstance(inv, dict) or inv.get("algorithm") != "sha256" or not isinstance(inv.get("files"), dict):
        problems.append("the Primer audit report has no sha256 inventory")
        return problems
    listed = inv["files"]
    if inv.get("count") != len(listed):
        problems.append("the Primer audit inventory's count does not match its own file list")
    if inv.get("digest") != canonical_digest(listed):
        problems.append("the Primer audit inventory's digest does not match its own file list")
    missing = [p for p in PRIMER_FACTS if not (out / p).is_file()]
    if missing:
        problems.append(f"Primer facts file(s) missing from the build: {', '.join(missing)}")
    paths = [*(out / "assets" / "primer").rglob("*"), *(out / p for p in PRIMER_FACTS)]
    built = {p.relative_to(out).as_posix(): sha256_file(p) for p in paths if p.is_file()}
    diff = sorted(built.keys() ^ listed.keys()) + sorted(p for p in built.keys() & listed.keys() if built[p] != listed[p])
    if diff:
        problems.append(f"{len(diff)} Primer file(s) not as the audit verified them: {', '.join(diff[:5])}")
    return problems


def strip_fit(text: str, keep: bool) -> str:
    """The tab's markup about the fit sits between <!--FIT--> and <!--/FIT-->: kept (markers dropped) or removed."""
    if keep:
        return text.replace("<!--FIT-->", "").replace("<!--/FIT-->", "")
    return re.sub(r"<!--FIT-->.*?<!--/FIT-->", "", text, flags=re.S)


def depth_sets_table(meta):
    """The primer's table of construction sets, from the pack's meta.json (never typed)."""
    esc = build_x.html.escape
    rows = []
    for s in meta["sets"]:
        ctx = s["contexts"]
        texts = ctx[0] if len(ctx) == 1 else f"{ctx[0]}–{ctx[-1]}" if len(ctx) > 2 else f"{ctx[0]}, {ctx[1]}"
        per = s["n"] // len(ctx)
        rows.append(f'<tr><td>{esc(s["key"])}</td><td>{esc(texts)}</td><td class="n">{len(ctx)}</td><td class="n">{per:,}</td><td class="n">{s["n"]:,}</td></tr>')
    return ('<table class="dp-sets"><thead><tr><th>set</th><th>texts</th><th>count</th><th>each</th><th>tokens</th></tr></thead><tbody>'
            + "".join(rows) + "</tbody></table>")


class Builder:
    def __init__(self, data: Path, out: Path, dev: bool, allow_placeholders: bool, note: str | None = None,
                 depth: Path | None = None, depth_audit: Path | None = None, depth_release: Path | None = None,
                 fit: Path | None = None, fit_audit: Path | None = None, hankel: Path | None = None,
                 hankel_audit: Path | None = None, primer_audit: Path | None = None):
        self.data, self.dev, self.allow, self.note = data.resolve(), dev, allow_placeholders, note
        self.depth = depth.resolve() if depth else None
        self.depth_audit = (depth_audit or (self.depth.parent / "audit_depth" / "report.json")) if self.depth else None
        if self.depth:
            require((self.depth / "meta.json").is_file(), self.depth, "no meta.json: not the output of exp1/pack_depth.py")
            self.depth_release = (depth_release or self.depth.parent).resolve()
            default_fit = self.depth.parent / "site_procrustes"
            self.fit = (fit or (default_fit if default_fit.is_dir() else None))
            self.fit = self.fit.resolve() if self.fit else None
            self.fit_audit = (fit_audit or (self.fit.parent / "audit_procrustes" / "report.json")) if self.fit else None
            require((self.depth_release / "units").is_dir(), self.depth_release,
                    "no units/: not the release exp1/depth.py wrote (entry D1 reads its placement measures; pass --depth-release)")
        else:
            self.fit = self.fit_audit = None
        self.hk = hankel.resolve() if hankel else None
        self.hk_audit = (hankel_audit or (self.hk.parent / "audit_hankel" / "report.json")) if self.hk else None
        self.primer = bool(self.depth and self.fit and self.hk)      # the Primer draws on all three studies
        self.primer_audit = (primer_audit or (self.depth_release / "audit_primer" / "report.json")) if self.primer else None
        if self.hk:
            require((self.hk / "meta.json").is_file(), self.hk, "no meta.json: not the output of exp1/pack_hankel.py")
        requested = out.absolute()
        self.out = out.resolve()
        if (requested.is_symlink() or self.out in (ROOT, HERE) or self.out in ROOT.parents or self.out.is_file()
                or (self.out.is_dir() and any(self.out.iterdir()) and not (self.out / ".nojekyll").is_file())):
            raise BuildError(f"unsafe output directory {out} (expected empty, absent, or a previous site build)")
        require((self.data / "site" / "manifest.json").is_file(), self.data, "no site/manifest.json: not a fetched Stage A directory")

    def run(self):
        t0 = time.time()
        problems = release_problems(self.data)
        self.depth_report = None
        if self.depth:
            dp, self.depth_report = depth_problems(self.depth, self.depth_audit)
            problems += [f"Depth embedding: {p}" for p in dp]
            self.fit_report = None
            if self.fit:
                fp, self.fit_report = procrustes_problems(self.fit, self.fit_audit, self.depth)
                problems += [f"Depth embedding, Procrustes fits: {p}" for p in fp]
        self.hk_report, self.hk_problems = None, []
        if self.hk:
            self.hk_problems, self.hk_report = hankel_problems(self.hk, self.hk_audit)
            problems += [f"Layer states: {p}" for p in self.hk_problems]
        if problems and not self.dev:
            raise BuildError("not fit for a release build:\n  - " + "\n  - ".join(problems) + "\n(use --dev for a development build)")
        self.problems = problems
        if self.out.exists():
            shutil.rmtree(self.out)
        self.out.mkdir(parents=True)
        (self.out / ".nojekyll").write_text("")
        for name in ("css", "js", "vendor"):
            shutil.copytree(HERE / name, self.out / name)
        (self.out / "css" / "tokens.css").write_text(tokens_css(json.loads((HERE / "palette.json").read_text())))
        self.version = self.stamp()
        manifest = build_x.read_json(self.data / "site" / "manifest.json")
        (self.out / "d").mkdir()
        shutil.copy2(self.data / "site" / "manifest.json", self.out / "d" / "manifest.json")
        shutil.copytree(self.data / "site" / manifest["data_directory"], self.out / "d" / manifest["data_directory"])
        self.check_copies(manifest)
        xdir = self.out / "assets" / "x"
        xdir.mkdir(parents=True)
        self.primer_problems = []
        if self.primer:
            shutil.copytree(HERE / "assets" / "primer", self.out / "assets" / "primer")
        if self.depth:
            self.copy_depth(xdir)
        else:
            for name in DEPTH_ASSETS[1:]:
                (self.out / name).unlink()
        if self.hk:
            self.copy_hankel(xdir)
        else:
            for name in HK_ASSETS[1:]:
                (self.out / name).unlink()
        for name in GENERATORS:
            t = time.time()
            module = __import__(name)
            module.run(self.data, xdir)
            log(f"{name}: {time.time() - t:.1f} s")
        if self.depth:
            t = time.time()
            import gen_d1  # noqa: PLC0415
            try:
                gen_d1.run_depth(self.out / "dd", self.depth_release, xdir)
            except gen_d1.ClaimError as e:
                raise BuildError(str(e)) from e
            log(f"gen_d1 (Experiments entry D1, from dd/ and {self.depth_release}): {time.time() - t:.1f} s")
        if self.hk:
            t = time.time()
            import gen_h1  # noqa: PLC0415
            try:
                gen_h1.run_hankel(self.out / "hk", xdir)
            except gen_h1.ClaimError as e:
                raise BuildError(str(e)) from e
            log(f"gen_h1 (Experiments entry H1, from hk/): {time.time() - t:.1f} s")
        if self.primer:
            t = time.time()
            import gen_primer  # noqa: PLC0415
            gen_primer.run(self.out, xdir, self.depth_release)
            log(f"gen_primer (Primer tab figures and facts, from d/, dd/ and hk/): {time.time() - t:.1f} s")
            self.primer_problems = primer_problems(self.out, self.primer_audit, self.data, self.depth, self.fit, self.hk)
            problems += [f"Primer: {p}" for p in self.primer_problems]
            if self.primer_problems and not self.dev:
                raise BuildError("not fit for a release build:\n  - " + "\n  - ".join(problems) + "\n(use --dev for a development build)")
        self.assemble(xdir)
        if self.depth:
            self.check_depth_size()
        if self.hk:
            self.check_hankel_size()
        for css in (self.out / "css").rglob("*.css"):
            build_x.check_css(css.read_text(encoding="utf-8"), css)
        files = [p for p in self.out.rglob("*") if p.is_file()]
        log(f"wrote {self.out}: {sum(p.stat().st_size for p in files) / 1e6:.1f} MB in {len(files)} files ({time.time() - t0:.0f} s)")

    def check_copies(self, manifest):
        """Release builds: what was copied into d/ must hash to what the audit verified."""
        if self.dev:
            return
        listed = build_x.read_json(self.data / "audit_a" / "report.json")["inventory"]["files"]
        bad = [rel for p in sorted((self.out / "d").rglob("*")) if p.is_file()
               for rel in ["site/" + p.relative_to(self.out / "d").as_posix()] if listed.get(rel) != sha256_file(p)]
        if bad:
            raise BuildError(f"{len(bad)} copied viewer file(s) do not match the audit inventory: {', '.join(bad[:5])}")

    def copy_depth(self, xdir):
        """Copy the pack to dd/; a release checks the copy (not the source) against the one passing report read
        before the build, and the page is then made from the copy only."""
        shutil.copytree(self.depth, self.out / "dd")
        dd = self.out / "dd"
        if not self.dev:
            report = self.depth_report
            require(report is not None and report.get("passed") is True and report.get("checks"), self.depth_audit, "depth audit did not pass")
            prefix = self.depth.name + "/"
            audited = {k[len(prefix):]: v for k, v in report["inventory"]["files"].items() if k.startswith(prefix)}
            copied = {p.relative_to(dd).as_posix(): sha256_file(p) for p in sorted(dd.rglob("*")) if p.is_file()}
            bad = sorted(set(copied) ^ set(audited)) + sorted(k for k in copied if k in audited and audited[k] != copied[k])
            if bad:
                raise BuildError(f"{len(bad)} copied depth file(s) do not match the depth audit inventory: {', '.join(bad[:5])}")
        self.depth_meta = build_x.read_json(dd / "meta.json")
        shutil.copy2(dd / "facts.json", xdir / "depth.facts.json")
        if self.fit:
            shutil.copytree(self.fit, dd / "procrustes")
            if not self.dev:
                report = self.fit_report
                require(report is not None and report.get("passed") is True, self.fit_audit, "fit audit did not pass")
                prefix = self.fit.name + "/"
                audited = {k[len(prefix):]: v for k, v in report["inventory"]["files"].items() if k.startswith(prefix)}
                copied = {p.relative_to(dd / "procrustes").as_posix(): (sha256_file(p) if p.is_file() else None)
                          for p in sorted((dd / "procrustes").rglob("*")) if not p.is_dir()}
                if copied != audited:
                    raise BuildError("the copied fit files do not match the fit audit inventory")
            shutil.copy2(dd / "procrustes" / "facts.json", xdir / "depthfit.facts.json")
            if not self.dev and sha256_file(xdir / "depthfit.facts.json") != audited["facts.json"]:
                raise BuildError("the published fit facts differ from the audited facts.json")

    def check_depth_size(self):
        """The bytes the tab adds to the published site, measured on the output: dd/, the facts copy, its script and
        style, and its markup in index.html."""
        page = (self.out / "index.html").read_text(encoding="utf-8")
        a = page.index('<section class="tab-panel" id="tab-depth"')
        b = page.index('<section class="tab-panel"', a + 10)
        parts = {"dd/": sum(p.stat().st_size for p in (self.out / "dd").rglob("*") if p.is_file()),
                 "assets/x/depth.facts.json": (self.out / "assets" / "x" / "depth.facts.json").stat().st_size,
                 "assets/x/depthfit.facts.json": (self.out / "assets" / "x" / "depthfit.facts.json").stat().st_size if self.fit else 0,
                 "js/depth.js": (self.out / "js" / "depth.js").stat().st_size, "css/depth.css": (self.out / "css" / "depth.css").stat().st_size,
                 "index.html (tab markup)": len(page[a:b].encode("utf-8"))}
        added = sum(parts.values())
        if added > DEPTH_CAP_BYTES:
            raise BuildError(f"the Depth embedding tab adds {added / 1e6:.1f} MB, above the {DEPTH_CAP_BYTES / 1e6:g} MB cap")
        m = self.depth_meta
        log(f"depth: the tab adds {added:,} bytes ({added / 1e6:.2f} MB; cap {DEPTH_CAP_BYTES / 1e6:g} MB); "
            f"{sum(u['status'] == 'packed' for u in m['units'].values())} of {len(m['units'])} embeddings packed")

    def copy_hankel(self, xdir):
        """Copy the pack to hk/; a release checks the copy against the passing report read before the build."""
        shutil.copytree(self.hk, self.out / "hk")
        hk = self.out / "hk"
        if not self.dev:
            report = self.hk_report
            require(report is not None and report.get("passed") is True, self.hk_audit, "layer-states audit did not pass")
            prefix = self.hk.name + "/"
            audited = {k[len(prefix):]: v for k, v in report["inventory"]["files"].items() if k.startswith(prefix)}
            copied = {p.relative_to(hk).as_posix(): sha256_file(p) for p in sorted(hk.rglob("*")) if p.is_file()}
            if copied != audited:
                raise BuildError("the copied layer-states files do not match the layer-states audit inventory")
        self.hk_meta = build_x.read_json(hk / "meta.json")
        shutil.copy2(hk / "facts.json", xdir / "hk.facts.json")

    def check_hankel_size(self):
        page = (self.out / "index.html").read_text(encoding="utf-8")
        a = page.index('<section class="tab-panel" id="tab-layers"')
        b = page.index('<section class="tab-panel"', a + 10)
        added = (sum(p.stat().st_size for p in (self.out / "hk").rglob("*") if p.is_file())
                 + sum((self.out / n).stat().st_size for n in HK_ASSETS[1:]) + len(page[a:b].encode("utf-8"))
                 + sum((self.out / "assets" / "x" / n).stat().st_size for n in ("hk.facts.json", "h1-layer-states.json", "h1-layer-states.facts.json")))
        if added > HK_CAP_BYTES:
            raise BuildError(f"the Layer states tab adds {added / 1e6:.1f} MB, above the {HK_CAP_BYTES / 1e6:g} MB cap")
        log(f"layer states: the tab and entry add {added:,} bytes ({added / 1e6:.2f} MB; cap {HK_CAP_BYTES / 1e6:g} MB); "
            f"{self.hk_meta['stage']} data, {len(self.hk_meta['units'])} units, {'audited' if not self.hk_problems else 'NOT audited'}")

    def hk_watermark(self):
        """The visible mark on the tab and the entry when the pack is not an audited release (dev builds only)."""
        if not self.hk or not self.hk_problems:
            return ""
        pilot = self.hk_meta.get("stage") == "pilot"
        esc = build_x.html.escape
        lead = ("Unaudited pilot data, not results." if pilot else "Unaudited data, not results.")
        why = (f"This is the pilot ({len(set(self.hk_meta['rows']['documents']))} documents, trained weights only), built for "
               "development; no independent audit has checked it." if pilot else "No passing independent audit covers these files.")
        items = "".join(f"<li>{esc(p)}</li>" for p in self.hk_problems)
        return (f'<div class="hk-watermark" role="note"><b>{esc(lead)}</b> {esc(why)}'
                f'<details><summary>Why this is not publishable</summary><ul>{items}</ul></details></div>')

    def stamp(self):
        """Version the site's own scripts and styles so a browser never mixes a cached old module with new HTML."""
        import hashlib
        h = hashlib.sha256()
        for p in sorted([*(self.out / "js").glob("*.js"), *(self.out / "css").glob("*.css")]):
            h.update(p.read_bytes())
        v = h.hexdigest()[:10]
        for p in (self.out / "js").glob("*.js"):
            t = p.read_text(encoding="utf-8")
            t = re.sub(r'(from\s+"\./[a-z]+\.js)(")', rf'\1?v={v}\2', t)
            t = re.sub(r'(import\("\./[a-z]+\.js)("\))', rf'\1?v={v}\2', t)
            p.write_text(t, encoding="utf-8")
        return v

    def banner(self):
        if not self.dev:
            return ""
        esc = build_x.html.escape
        items = "".join(f"<li>{esc(p)}</li>" for p in self.problems)
        if (self.data / "FIXTURE.json").exists():
            lead = ('<b>Development fixture, not results.</b> Built with --dev from '
                    f'<code>{esc(self.data.name)}</code>; every number on this page comes from a tiny test case.')
        else:
            lead = f'<b>Development build, not a release.</b> {esc(self.note or "This build is not fit to publish.")}'
        return (f'<div class="dev-banner" role="alert">{lead}<details><summary>Why this is not a release build</summary>'
                f'<ul>{items}</ul></details></div>')

    def assemble(self, xdir):
        facts = build_x.load_facts(xdir)
        experiments, _ = build_x.experiments_html(xdir, facts)
        page = (HERE / "index.html").read_text(encoding="utf-8")
        if self.depth:
            panel = strip_fit((HERE / "depth_tab.html").read_text(encoding="utf-8"), bool(self.fit)).replace("{{DEPTH_SETS}}", depth_sets_table(self.depth_meta))
            depth = (('{{DEPTH_PANEL}}', f'  <section class="tab-panel" id="tab-depth" data-tab="depth" hidden>\n{panel}  </section>\n'),
                     ('{{DEPTH_TAB_LINK}}', '      <a role="tab" href="#depth" data-tab="depth"><span class="tab-long">Depth embedding</span><span class="tab-short">Depth</span></a>\n'),
                     ('{{DEPTH_CSS}}', '<link rel="stylesheet" href="css/depth.css">\n'))
        else:
            depth = (("{{DEPTH_PANEL}}", ""), ("{{DEPTH_TAB_LINK}}", ""), ("{{DEPTH_CSS}}", ""))
        if self.hk:
            hk_panel = (HERE / "hankel_tab.html").read_text(encoding="utf-8")
            hk = (('{{HK_PANEL}}', f'  <section class="tab-panel" id="tab-layers" data-tab="layers" hidden>\n{hk_panel}  </section>\n'),
                  ('{{HK_TAB_LINK}}', '      <a role="tab" href="#layers" data-tab="layers"><span class="tab-long">Layer states</span><span class="tab-short">Layers</span></a>\n'),
                  ('{{HK_CSS}}', '<link rel="stylesheet" href="css/hankel.css">\n'))
        else:
            hk = (("{{HK_PANEL}}", ""), ("{{HK_TAB_LINK}}", ""), ("{{HK_CSS}}", ""))
        if self.primer:
            watermark = ('      <div class="hk-watermark" role="note"><b>Unaudited Primer.</b> '
                         'No passing independent audit covers this build.</div>\n') if self.primer_problems else ""
            primer = (('{{PRIMER_PANEL}}', '  <section class="tab-panel" id="tab-primer" data-tab="primer" hidden>\n'
                       + '    <article id="primer-root">\n' + watermark
                       + (HERE / "content" / "primer.html").read_text(encoding="utf-8") + '    </article>\n  </section>\n'),
                      ('{{PRIMER_TAB_LINK}}', '      <a role="tab" href="#primer" data-tab="primer">Primer</a>\n'))
        else:
            primer = (("{{PRIMER_PANEL}}", ""), ("{{PRIMER_TAB_LINK}}", ""))
        for key, val in (*primer, *depth, *hk, ("{{VIEWER}}", (HERE / "viewer_tab.html").read_text(encoding="utf-8")),
                         ("{{CONTENT_EXPERIMENTS}}", experiments),
                         ("{{CONTENT_METHOD}}", (HERE / "content" / "method.html").read_text(encoding="utf-8")),
                         ("{{DEV_BANNER}}", self.banner()),
                         ("{{BUILD_DATE}}", dt.date.today().isoformat()), ("{{HK_WATERMARK}}", self.hk_watermark())):
            page = page.replace(key, val)
        page = re.sub(r'((?:href|src)="(?:css/[a-z-]+\.css|js/main\.js))"', rf'\1?v={self.version}"', page)
        page = build_x.fact_sub(page, facts, "index.html")
        left = re.findall(r"\{\{[^}]*\}\}", page)
        require(not left, "index.html", f"unresolved placeholders {sorted(set(left))}")
        build_x.Markup(page, "index.html")
        holders = len(re.findall(r'class="x-placeholder"', page))
        if holders and not (self.dev or self.allow):
            raise BuildError(f"{holders} answer placeholders remain; write the answers (or pass --allow-placeholders)")
        if holders:
            log(f"note: {holders} answer placeholders remain")
        (self.out / "index.html").write_text(page, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("data", type=Path, help="fetched Stage A directory (or data/fixture with --dev)")
    ap.add_argument("--out", type=Path, default=ROOT / "build" / "site", help="output directory, replaced (default build/site)")
    ap.add_argument("--dev", action="store_true", help="development build: banner on every page, release checks become notes")
    ap.add_argument("--allow-placeholders", action="store_true", help="release build with answer placeholders left in")
    ap.add_argument("--dev-note", help="with --dev on fetched data: one plain sentence for the banner saying why this is not a release")
    ap.add_argument("--depth", type=Path, help="packed Depth embedding data (exp1/pack_depth.py output); adds the tab")
    ap.add_argument("--depth-audit", type=Path, help="depth audit report (default DEPTH/../audit_depth/report.json)")
    ap.add_argument("--depth-release", type=Path, help="the release exp1/depth.py wrote (units/<model>/<set>/), read for entry D1's "
                    "placement measures, each file checked against the hashes the pack recorded (default: DEPTH's parent)")
    ap.add_argument("--procrustes", type=Path, help="the Procrustes fit pack (exp1/procrustes_depth.py pack; default DEPTH's "
                    "sibling site_procrustes/ when it exists); a release needs its passing audit, paired with DEPTH")
    ap.add_argument("--procrustes-audit", type=Path, help="fit audit report (default PROCRUSTES/../audit_procrustes/report.json)")
    ap.add_argument("--hankel", type=Path, help="packed Layer states data (exp1/pack_hankel.py output); adds the tab and entry H1")
    ap.add_argument("--hankel-audit", type=Path, help="layer-states audit report (default HANKEL/../audit_hankel/report.json)")
    ap.add_argument("--primer-audit", type=Path, help="Primer audit report (default DEPTH_RELEASE/audit_primer/report.json)")
    a = ap.parse_args()
    try:
        Builder(a.data, a.out, a.dev, a.allow_placeholders, a.dev_note, a.depth, a.depth_audit, a.depth_release,
                a.procrustes, a.procrustes_audit, a.hankel, a.hankel_audit, a.primer_audit).run()
    except (BuildError, OSError, KeyError, ValueError) as e:
        ap.exit(1, f"build failed: {e}\n")


if __name__ == "__main__":
    main()
