"""Independent offline audit of the Primer. See --help for release inputs.

The presentation review is deliberately fail-closed. After editing a quantitative claim
or its renderer, review its meaning and calculation before updating a reviewed digest.
A digest establishes which wording was read. The checks below it establish the values.
Toy regeneration requires SciPy. The contracted NumPy-only command reuses SciPy
from the local uv cache offline; an environment containing both packages works directly.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import html
from html.parser import HTMLParser
import importlib.util
import json
import math
from decimal import Decimal, ROUND_HALF_UP
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from urllib.parse import parse_qsl

# A four-CPU machine is shared with builders. These arrays need no parallel BLAS.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

PRESENTATION = (
    "content/primer.html", "js/primer.js", "js/primer/util.js", "js/primer/diagrams.js",
    "js/primer/depth.js", "js/primer/census.js", "js/primer/hk.js", "js/primer/tabs.js",
    "xsite/gen_primer.py", "xsite/gen_primer_depth.py", "xsite/gen_primer_census.py",
    "xsite/gen_primer_hk.py", "primer/make_toys.py",
)
STUDIES = ("census", "depth", "hk")
SHARED_FACT_FILES = ("viewer.facts.json", "depth.facts.json", "d1-depth.facts.json",
                     "e1-neighbours.facts.json", "hk.facts.json")
FACT = re.compile(r"\{\{\s*fact\s*:\s*([^{}]+?)\s*\}\}")
NUMBER = re.compile(r"\d+(?:[.,]\d+)*%?|[¼½¾]|\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|(?:thir|four|fif|six|seven|eigh|nine)teen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million|billion|half|quarter|double|triple|dozen|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|once|twice|thrice|\w+fold)\b", re.I)


def read_json(path):
    with Path(path).open(encoding="utf-8") as source:
        return json.load(source)


def sha(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def hash_text(text):
    return hashlib.sha256(text.encode()).hexdigest()


def walk_files(root):
    return sorted(p for p in root.rglob("*") if p.is_file())


def static_checks(a, add):
    # make_toys.py locates its destination relative to its own source. Regenerate
    # in a small disposable tree, never over the checked-in file being tested.
    with tempfile.TemporaryDirectory(dir=a.out, prefix="toys-") as temp:
        root = Path(temp)
        for source in [a.site / "primer/make_toys.py",
                       *(a.site.parent / "exp1" / name for name in ("depth_dm.py", "spacetime.py"))]:
            dest = root / source.relative_to(a.site.parent)
            dest.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(source, dest)
        cmd = [sys.executable]
        if importlib.util.find_spec("scipy") is None:
            cmd = ["uv", "run", "--offline", "--with", "numpy", "--with", "scipy", "python"]
        run = subprocess.run(cmd + [str(root / "site/primer/make_toys.py")], cwd=root,
                             capture_output=True, text=True, timeout=120, check=False)
        toy = "assets/primer/toys.json"
        add("static", "toys.regeneration", run.returncode == 0 and
            sha(root / "site" / toy) == sha(a.site / toy) == sha(a.build / toy),
            "Exact bytes, including the deterministic sign convention and rounded fields. " +
            (run.stderr[-1200:] if run.returncode else run.stdout.strip()))
    src = a.site / "assets/primer/tabs"
    dst = a.build / "assets/primer/tabs"
    tabfiles = {p.relative_to(src).as_posix() for p in walk_files(src)}
    add("static", "tabs.file_set", tabfiles == {p.relative_to(dst).as_posix() for p in walk_files(dst)}
        and tabfiles == {"tabs.json", *(f"{tab}-{theme}.webp" for tab in ("depth", "viewer", "layers")
                                      for theme in ("light", "dark"))}, str(sorted(tabfiles)))
    for name in sorted(tabfiles):
        add("static", f"tabs.copy.{name}", (dst / name).is_file() and sha(src / name) == sha(dst / name),
            "Exact checked-in export. Screenshot pixels cannot be independently regenerated from the release arrays."
            if name.endswith(".webp") else "Exact checked-in export; label meanings checked in page_numbers.")


def section_texts(source):
    # Preserve claims, figure attributes, links and fact placement together. Whitespace
    # reflow and comments are immaterial. Include text outside <section> too.
    source = re.sub(r"<!--.*?-->", lambda m: "\n" * m[0].count("\n"), source, flags=re.S)
    sections = re.split(r'(?=<section\b)', source)
    line = 1
    for part in sections:
        label = re.search(r'<section[^>]*\bid="([^"]+)"', part)
        yield (label[1] if label else "navigation"), line, part
        line += part.count("\n")


class QuantitativeText(HTMLParser):
    """Bind each number to its whole paragraph, figure attributes and slide headings.

    Inline emphasis, CSS classes and source reflow can change without invalidating
    a scientific reading. Keep all prose: new comparative wording can quantify a
    result without a numeral or a fact token. Include every data attribute
    and link, which can select different inputs even if no caption changes.
    """
    boundaries = {"p", "div", "li", "dt", "dd", "h1", "h2", "h3", "summary", "figcaption", "section"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.paragraph = []
        self.entries = []

    def flush(self):
        value = " ".join("".join(self.paragraph).split())
        if value:
            self.entries.append(value)
        self.paragraph.clear()

    def handle_starttag(self, tag, attrs):
        if tag in self.boundaries:
            self.flush()
        for name, value in attrs:
            if name.startswith("data-") or name in ("href", "title", "alt", "aria-label"):
                self.paragraph.append(f" [{tag}.{name}={value}] ")
                self.entries.append(f"{tag}.{name}={value}")

    def handle_endtag(self, tag):
        if tag in self.boundaries:
            self.flush()

    def handle_data(self, data):
        self.paragraph.append(data)


def slide_signature(part):
    reader = QuantitativeText()
    reader.feed(part)
    reader.close()
    reader.flush()
    return hash_text(json.dumps(reader.entries, ensure_ascii=True))


# Independent reading of each slide and each source of dynamic labels. Changing a
# known fact into a different *valid* fact in the same paragraph must require review.
# One entry per slide makes a failed review locatable. The separate number inventory
# reports actual literals, text and source locations; do not refresh hashes blindly.
REVIEWED_SLIDES = {
    "navigation": "5df9620643acb3213c429156d937e3b48c99394e3d63a03ad13a42e6c5611924",
    "p-hero": "a3e948d525ccd5689aa4e36cfcc0c8d261bf1af2815d2d59a81206d5d5f3c05e",
    "p-network": "3a06ed0ef59238486bbad5d65cfb6c54afc110c0a70b3c07c231c1895c7ad03f",
    "p-three": "6da8dceba732a686798a193e76af0cd325d06f5407aeb4697e3020b962f6a655",
    "p-neighbours": "e4030f451fa65095e2a7d9e8b2f583b4206cac55d370bf26f3561cbefe448afc",
    "p-through-depth": "dd05e806afe82b1bb44d0f2007429da6aca679134f520f779f69434ff8b740db",
    "p-two-models": "91497630550a8dc1024740c3deda16ceab389b5c2aa08f2d38152d6d2e861831",
    "p-census": "29044cbfcf77b9118eb8aa3ab75c1c392e537397ab53afd5abe38038a320f5d9",
    "p-memory": "548d103e91c8cdf987918bbba226e6d38e5b7dea7db51f83f0d94e31c6259b07",
    "p-probes": "d515f0c2e63adcadeec07c6e0a242223f7cdfd3b656b28a2c4feba7133766df7",
    "p-prefixes": "a49f5c9b3b31d1d5335b4dea11d0cb4ef8680275485340caf7f9a6c198715126",
    "p-random": "2d75f66acbef7d90eda5fa87d7974defde22ee98590afe76c0b1c687a6db1d70",
    "p-tabs": "2e35866618a81ee6b63d79b8329e8cf8bf292e84d1fc07fb5460490b99e2054b",
    "p-refs": "23efc52985b2d7679be02688dd670a9655603d92c9d636e052bf4ca73368f9c2",
}
REVIEWED_JS = {
    "js/primer.js": "3843ff813e74eff4f0884dc8672ba26e054a4f83ff6be937f6feea8a6d01d589",
    "js/primer/util.js": "0430464c7ac2fe3157d1c7f41e3b3b61dbfac7f2034617c9f38765fc9bf5140e",
    "js/primer/diagrams.js": "06096c962fd3d49fe7e0d84c8acc5ee545a3146b36870807c8e21715a80779e7",
    "js/primer/depth.js": "b75c0dd8bf9f1f72ce3a64dcff8527b5c563f8f8593aef3e31e425e5bc5e338d",
    "js/primer/census.js": "c595f9f0dba412034ba4862788727deb16d20364bf0d1162284da43a96c0abd9",
    "js/primer/hk.js": "e71b0559565db8210fbf040726fc076874e2c8453be9b89e7be8671bf6eec56d",
    "js/primer/tabs.js": "7982a2a00eaae0200b96ccf74137a1301ccd7aead8f853c3cb97a59ccc0d0a1e",
}


# These readings identify rejected contexts ONLY to distinguish a reviewed
# literal inventory from an unread one. They can never pass a context check.
# Even a spelling change in one of them requires another independent reading.
WITHHELD = {
    "57cb3b56b3b5d56453007759a5b731be9d78be632b8d3db878e415656f0a4f5f": "depth.overlap.fixed_interpretation",
    "286c01d0c801f436a85281017701632f3416d73991563e378f55a438fce26875": "memory.random_reference_scope",
    "23beb0294eb4109b8ec7a94e86eda2445bc0873548cdd29c4998e11672a06af4": "hk.scope.realization_theorem",
    "a0ce8fa6fa0c72072bc29fbcf5b3ed50db3d180a9d4d9e70c8206a637178b413": "hk.scope.prefix_identity_across_blocks",
    "442651410830a76de27c9ace63085635976d606f9e3ba7bbdd4d43c9b317d846": "census.colour_distance_legend",
    "f76d5c80c10c0b271f86508d013fce78a9450bc46622501002cef5068cf30daa": "tabs.layers.alt_colour_key, tabs.layers.weights_scope",
}

SLIDE_EVIDENCE = {
    "navigation": "Navigation numbering follows the four step starts and eleven numbered slides.",
    "p-hero": "d08 has eight sampled texts. Row counts, layer count, projected axes and fitted dimension are in depth checks.",
    "p-network": "Stage A manifest supplies texts and token positions; SPEC.md §2 supplies both widths. Hankel checkpoints are separate.",
    "p-three": "Three branches. Graph and prefix kernel have eigenvectors; census counts neighbours. Stage B remains deferred.",
    "p-neighbours": "SPEC_DEPTH.md within-layer construction: unit-length vectors, kth radius, symmetric union, lazy walk with factor 1/2; first nonconstant mode.",
    "p-through-depth": "SPEC_DEPTH.md scale uses first eight non-zero eigenvalues; release has tstar and tstar_div16. Colours and layer choices are checked in depth.",
    "p-two-models": "Overlap is squared Frobenius overlap divided by k, from 0 to 1. See separate cohort, expected fixed-point and fit-residual checks.",
    "p-census": "Layer-8 Pythia, globally centred, normalized cosine. E1 per-query origin shares and chance conditional on self exclusion.",
    "p-memory": "Modeled and random-vector controls at the same memory, same layer setting for modeled values, same near radius; see scope check.",
    "p-probes": "Finite imposed inputs at one block; the real balanced design and schematic probe dimensions are checked separately.",
    "p-prefixes": "One chosen projected trail at one block. Independent block maps have no shared basis across depth.",
    "p-random": "90% trace threshold. Eight post-first pairs for n90; ten pairs including first for document-share ranges.",
    "p-tabs": "Step and slide references, deep-link states, set labels, corpus sizes and screenshot measurements. See donor-text scope check.",
    "p-refs": "Typed bibliography, cross-read against the supplied citation sheet and the cited records in the project notes. Volumes, years and persistent identifiers are bibliographic, not measurements.",
}
JS_EVIDENCE = {
    "primer.js": "Figure registration and error feedback; no scientific numeric readouts.",
    "util.js": "Playback controls and asset loader. Shared memory starts at 64; the lag sketch and empirical passage read it and follow each other's changes.",
    "diagrams.js": "Schematic positions 1–5; layers 0, middle and last. Branch/operation numbers 1–4 and mode indices 1,2. Strip points, eigenfunctions and degrees; stack layer/point indices; invented probe rows and dimensions in toys check. Memory settings, decay powers, half-lives and equality/approximation labels in lags check.",
    "depth.js": "Displayed axes and one-based token positions; 0 is embedding; block ticks every 4; intermediate slider positions are linear interpolation. Five stills; overlap and fixed-point readouts draw on per-set records, axis 0, .25, .5, .75, 1.",
    "census.js": "Top count 64, near distance 64, memories 2, 8, 64; ranks start at 1. Readouts show raw counts, same-query totals, origin shares to integer percent and neighbour similarities. Census checks include final display rounding.",
    "hk.js": "Axis indices 1,2; 90% threshold, 64 cut lengths, five relative-depth labels, one initialization. Log ticks 10,30,100,300,1000 on 10…2000; document-share ticks 0,25,50,75,100%. Coordinates, counts, rank, shares, text and lengths checked against Hankel release.",
    "tabs.js": "Layer 0 is input. Models and insets use recorded labels, pins are numbered 1 through the number of callouts; geometry constants position insets and pins.",
}


def shared_values(a, facts, add):
    manifest = read_json(a.data / "site/manifest.json")
    dm = read_json(a.depth / "meta.json")
    docs = [row for row in manifest["texts"] if row["kind"] == "pool"]
    sizes = {hi - lo for lo, hi in (r["positions"] for r in docs)}
    n = sum(stop - first for _, first, stop in manifest["candidate_pools"]["corpus"])
    arch = re.search(r"\| Shape \| (\d+ blocks, width [\d,]+) \| (.*?) \|",
                     (a.site.parent / "SPEC.md").read_text())
    if not arch or arch[1] != arch[2] or len(sizes) != 1:
        raise ValueError("the compared models or document lengths have different shapes")
    for key, value in {"depth.knn": dm["parameters"]["knn"], "depth.layers": dm["layers"],
                       "depth.blocks": dm["layers"] - 1, "viewer.arch": arch[1],
                       "viewer.texts": len(docs), "viewer.text_tokens": sizes.pop(), "viewer.pool_tokens": n}.items():
        rec = facts.get("x." + key, {})
        display = f"{value:,}" if isinstance(value, int) else value
        add("page_numbers", "shared." + key, rec.get("value") == value and rec.get("text") == display,
            f"{key} = {display}; depth/meta.json, Stage A manifest or SPEC.md §2 Shape row.")
    return manifest


def review_page(a, add):
    source = (a.site / "content/primer.html").read_text()
    index = (a.build / "index.html").read_text()
    facts = {}
    origin_files = {}
    for path in sorted((a.build / "assets/x").glob("*.facts.json")):
        prefix = "x." + path.name.removesuffix(".facts.json") + "."
        for name, value in read_json(path).items():
            key = prefix + name
            facts[key] = value
            origin_files.setdefault(key, []).append(path.name)
    checked_refs = set()

    def resolve(match):
        key = match[1].strip()
        line = source.count("\n", 0, match.start()) + 1
        rec = facts.get(key, {})
        value = rec.get("text") if isinstance(rec, dict) else None
        add("page_numbers", f"html:{line}.{key}", isinstance(value, str) and bool(value),
            f"site/content/primer.html:{line} {key} → {value!r}")
        checked_refs.add(key)
        return html.escape(value) if isinstance(value, str) else match[0]

    rendered = FACT.sub(resolve, source)
    watermark = ('      <div class="hk-watermark" role="note"><b>Unaudited Primer.</b> '
                 'No passing independent audit covers this build.</div>\n')
    roots = ['<article id="primer-root">\n' + notice + rendered + '    </article>' for notice in ("", watermark)]
    add("page_numbers", "built.page", sum(index.count(root) for root in roots) == 1 and index.count('id="primer-root"') == 1
        and "{{fact" not in rendered,
        "The inspected source with independently escaped fact text occurs verbatim in the fresh build.")
    covered = {f"primer_{s}.facts.json" for s in STUDIES} | set(SHARED_FACT_FILES)
    unbound = [key for key in checked_refs if len(origin_files.get(key, [])) != 1
               or origin_files[key][0] not in covered]
    add("page_numbers", "facts.bound_files", not unbound,
        f"All quoted fact files are in the data inventory or shared-fact digest; unbound references {sorted(unbound)}.")
    seen = []
    for key, line, part in section_texts(source):
        seen.append(key)
        digest = slide_signature(part)
        issue = WITHHELD.get(digest)
        section_reviewed = digest == REVIEWED_SLIDES.get(key) and issue is None
        add("page_numbers", "review." + key,
            section_reviewed,
            (f"Withheld: see {issue}. " if issue else "") +
            f"site/content/primer.html:{line} {SLIDE_EVIDENCE.get(key, 'New slide requires review.')} "
            "A changed sentence or placement needs independent review even when all its keys already exist.")
        for number, row in enumerate(part.splitlines(), line):
            other = FACT.sub("", row)
            other = re.sub(r'<[^>]*>', lambda m: " ".join(re.findall(r'(?:title|alt|aria-label|href|data-[\w-]+)="([^"]*)"', m[0])), other)
            nums = NUMBER.findall(html.unescape(other))
            if nums:
                add("page_numbers", f"html.typed.{number}", key in SLIDE_EVIDENCE and
                    (section_reviewed or issue is not None),
                    f"typed by hand, site/content/primer.html:{number}: {', '.join(nums)} | {row.strip()}")
    add("page_numbers", "html.slide_inventory", seen == list(REVIEWED_SLIDES), str(seen))
    actual_js = {str(p.relative_to(a.site)) for p in (a.site / "js/primer").glob("*.js")} | {"js/primer.js"}
    add("page_numbers", "js.module_inventory", actual_js == set(REVIEWED_JS), str(sorted(actual_js)))
    for name in sorted(actual_js):
        js = a.site / name
        body = js.read_text()
        digest = sha(js)
        issue = WITHHELD.get(digest)
        reviewed = digest == REVIEWED_JS.get(name) and issue is None
        add("page_numbers", "review." + name, reviewed and (a.build / name).is_file()
            and digest == sha(a.build / name),
            (f"Withheld: see {issue}. " if issue else "") +
            f"site/{name}: {JS_EVIDENCE.get(js.name, 'Unknown renderer.')} Includes computed values with no literal in their label.")
        inventory = []
        for line, code in enumerate(body.splitlines(), 1):
            if code.strip().startswith("//"):
                continue
            # Over-include geometry constants: arbitrary JS can compute a visible
            # number on a different line or without using any literal at all.
            nums = NUMBER.findall(code)
            if nums:
                inventory.append(f"{line}: {', '.join(nums)} | {code.strip()}")
            for _, file, key in re.findall(r'fact\(figure, "(\w+)", "([\w-]+)", "([\w.-]+)"\)', code):
                ref = f"x.{file}.{key}"
                add("page_numbers", f"js:{line}.{ref}", ref in checked_refs and ref in facts,
                    f"site/{name}:{line} dataset fallback {ref} = {facts.get(ref, {}).get('text')}")
        add("page_numbers", "js.typed." + name, reviewed or issue is not None,
            "typed by hand, site/" + name + "; line numbers include formatting, math and drawing constants.\n" +
            "\n".join(inventory))
    manifest = shared_values(a, facts, add)
    mem = {k.removeprefix("x.e1-neighbours.m1.layermean.mem_").removesuffix(".near")
           for k in facts if re.fullmatch(r"x\.e1-neighbours\.m1\.layermean\.mem_\w+\.near", k)}
    add("page_numbers", "lags.memory_fact_lookup", mem == {s["memory"] for s in manifest["settings"]},
        f"site/js/primer/diagrams.js:457 discovers the available memories from E1 keys {sorted(mem)}.")
    template = " ".join(source.split())
    slides = {key: part for key, _, part in section_texts(source)}
    add("page_numbers", "depth.hero_fit_note_link",
        'href="#primer/p-fit-note"' in slides["p-hero"] and index.count('id="p-fit-note"') == 1
        and '<p id="p-fit-note"><b>The hero\'s fit</b>' in slides["p-two-models"],
        "site/content/primer.html:44 links to the fit explanation at :208 on slide 5.")
    add("page_numbers", "memory.passage_scope",
        "a majority only at 64" in template and "and the whole past" in template,
        "site/content/primer.html:251–256 restricts the majority to the two longest memory settings. "
        "The external E1 records are compared with the measured census separately.")
    add("page_numbers", "depth.held_out_fit_identity",
        all(phrase in template for phrase in ("fitted on all the set's tokens",
            "Refitted on a random half of the tokens and scored on the other half, both ways",
            "total squared mismatch over total squared Pythia-1b coordinates")),
        "site/content/primer.html:208–215. The displayed rotation uses all 2,048 tokens. "
        "The two half-sample fits are each scored on the other half; depth.fitted_map reproduces both residuals.")
    diagram = (a.site / "js/primer/diagrams.js").read_text()
    add("page_numbers", "depth.fork_constraints",
        "selected token positions" in diagram and "values average to zero at each layer" in diagram,
        "site/js/primer/diagrams.js:309–310, SPEC_DEPTH §§3–4: sampled layer-token pairs, "
        "restricted at each layer to exclude the depth-only eigenspace.")
    add("page_numbers", "lags.rounding_disclosure",
        "rounded to two decimals" in diagram and "v.toFixed(2)" in diagram,
        "site/js/primer/diagrams.js:476,500–511. For example, at memory 64 the lag-one weight "
        "is 63/64 = 0.984375 and its label is 0.98.")
    add("page_numbers", "probe.average_prefix",
        all(text in diagram for text in ("mean answer to the same probe over all prefixes",
            "primary origin is the answer after the separator alone",
            "keeps every distance between whole rows but can change the leading axes")),
        "site/js/primer/diagrams.js:541. SPEC_HANKEL §2: the toy subtracts each probe's mean response. "
        "The primary origin subtracts its separator-only response. A common row translation cancels "
        "in every pairwise difference in full response space but can change the uncentred Gram spectrum.")
    census_js = (a.site / "js/primer/census.js").read_text()
    add("page_numbers", "census.similarity_definition",
        all(t in census_js for t in ("cosine of the angle between the two token vectors",
                                     "cosine of the angle between the two weighted pasts", "SIMILARITY(state.memory)")),
        "site/js/primer/census.js:17–18,69. No memory compares single vectors. Other settings use "
        "the normalized inner product of weighted histories (SPEC.md §4).")
    add("page_numbers", "census.chance_sampling_scope",
        "picked at random from all other tokens" in census_js and "all.tokens - 1" in census_js,
        "site/js/primer/census.js:69,145. The uniform null excludes its query from the candidate pool.")
    add("page_numbers", "census.highlight_scope",
        "setting.marked" in census_js and "setting.shown" in census_js,
        "site/js/primer/census.js:117–118,196–207. Of 64 counted, eight identities can mark "
        "visible neighbours and four provide snippets; verified against the exported passage rows.")


def tab_checks(a, add):
    """Reconstruct the numeric labels of the photographed states independently of the exporter."""
    src = a.data / "site"
    manifest = read_json(src / "manifest.json")
    depth = read_json(a.depth / "meta.json")
    depth_rows = read_json(a.depth / "rows.json")
    hk = read_json(a.hankel / "meta.json")
    chart = read_json(a.build / "assets/primer/census/census.json")
    shotfile = "assets/primer/tabs/tabs.json"
    tabs = read_json(a.build / shotfile)["tabs"]
    photographed = {
        "depth": "m=both&s=d08&t=tstar&x=1&y=2&c=text&o=none&fix=1&sq=0&lim=all&l=16.00&fit=pythia&fk=16",
        "viewer": "text=15&model=pythia&layer=8&memory=none&acc=C-none&pos=1336",
        "layers": "b=2&w=trained&o=average&x=1&y=2&c=cut&p=",
    }
    anchors = {"depth": "/dp-what", "viewer": "", "layers": "/hk-controls"}
    # A different photograph or pin location needs visual review even if the accompanying labels did not change.
    reviewed_images = {
        "depth": "f298153702c731546563b23e97d7412a57bc81ea337156cf2442893d7ee667d9",
        "viewer": "da6401001c4c848f98b6e9c5f13691a33caa3acaeeebfc51148ea330964a6d75",
        "layers": "3d8d450425a9ab9b46c87f7f315452324df34167fb9b9b39928a16f0c222ba0d",
    }
    index = (a.build / "index.html").read_text()
    closing = index.split('id="p-tabs">', 1)[1].split("</section>", 1)[0]
    hrefs = [html.unescape(href) for href in re.findall(r'<a\s+[^>]*href="([^"]+)"', closing)]
    study_links = ["#experiments/x-d1-depth", "#experiments/x-e1-neighbours", "#method",
                   "#experiments/x-h1-layer-states"]
    add("page_numbers", "tabs.study_links", hrefs[-4:] == study_links and all(
        f'id="{target}"' in index for target in ("x-d1-depth", "x-e1-neighbours", "x-e2-concordance",
                                                  "x-e3-selection", "tab-method", "x-h1-layer-states")),
        "Closing links land on D1, E1 (next entries E2 and E3), Method, H1.")
    tabs_js = (a.site / "js/primer/tabs.js").read_text()
    layers_copy = tabs_js.split('key: "layers", name: "Layer states"', 1)[1].split("const val", 1)[0]
    add("page_numbers", "tabs.capture_inventory", tabs.keys() == photographed.keys(),
        "The three photographed states are set in site/primer/export_tabs.py:54–56.")
    lines = (a.site / shotfile).read_text().splitlines()
    labels_at = [i + 1 for i, s in enumerate(lines) if '"labels":' in s]
    for i, (key, entry) in enumerate(tabs.items()):
        loc = f"site/{shotfile}:{labels_at[i] if i < len(labels_at) else 1}"
        values = entry["labels"]
        if key not in photographed:
            add("page_numbers", "tabs.unknown", False, f"{loc} no review for {key}")
            continue
        capture = f"#{key}?{photographed[key]}"
        link = f"#{key}{anchors[key]}?{photographed[key]}"
        state = dict(parse_qsl(photographed[key], keep_blank_values=True))
        add("page_numbers", "tabs.state." + key, entry["state_hash"] == capture and entry["link"] == link,
            f"{loc} expected captured state {capture} and annotated figure link {link}.")
        add("page_numbers", "tabs.html_links." + key, [h for h in hrefs if h.startswith(f"#{key}")] == [capture, link]
            and (not anchors[key] or f'id="{anchors[key][1:]}"' in index),
            f"Resolved heading and Try first links, including all controls and the landing anchor: {capture}, {link}.")
        image_record = {k: entry[k] for k in ("width", "height", "boxes")}
        image_record["images"] = {theme: sha((a.build / shotfile).parent / file)
                                  for theme, file in entry["images"].items()}
        add("static", "tabs.reviewed_images." + key,
            hash_text(json.dumps(image_record, sort_keys=True)) == reviewed_images[key],
            f"{loc} light/dark exports, dimensions and callout boxes match the independently inspected screenshots.")
        if key == "depth":
            hero = index.split('id="p-hero">', 1)[1].split("</section>", 1)[0]
            hero_links = [html.unescape(href) for href in re.findall(r'href="(#depth[^"]*)"', hero)]
            add("page_numbers", "tabs.hero_link", hero_links == [link],
                f"site/content/primer.html:50, built hero opens the verified Depth state: {link}.")
            rows = depth_rows["sets"][state["s"]]
            counts = Counter(doc for doc, _ in rows)
            n_docs, n = len(counts), len(rows)
            ids = [depth_rows["contexts"][j] for j in sorted(counts)]
            layer, blocks = int(float(state["l"])), depth["layers"] - 1
            title = f"{state['s']} · {n_docs} texts, {n:,} tokens"
            note = f"{n // n_docs} tokens from each of {n_docs} texts ({ids[0]}–{ids[-1]}), {n:,} in all."
            expected = dict(layer=f"Layer {layer}", layer_sub=f"output of block {layer} of {blocks}",
                            model="Both", set=title, set_hint=note, fit="onto Pythia-1b", fit_modes=f"first {int(state['fk'])} modes",
                            strength="t*", x=state["x"], y=state["y"], colour="text (document or sequence)",
                            placed="none (construction set only)",
                            limits="fit every token, each axis to its own mode")
            valid = (len(set(counts.values())) == 1 and list(sorted(counts)) == list(range(n_docs)) and
                     state["m"] == "both" and state["fit"] == "pythia" and state["t"] == "tstar" and
                     state["lim"] == "all" and state["o"] == "none" and state["c"] == "text" and
                     0 < layer <= blocks and 1 <= int(state["x"]) <= int(state["fk"]) and
                     1 <= int(state["y"]) <= int(state["fk"]) <= depth["modes_shown"])
        elif key == "viewer":
            text_id, pos = int(state["text"]), int(state["pos"])
            text = next(r for r in manifest["texts"] if r["id"] == text_id)
            with gzip.open(src / manifest["data_directory"] / text["text_file"], "rt") as f:
                doc = json.load(f)
            p = chart["passage"]
            idx = pos - p["first"]
            setting = next(s for s in manifest["settings"] if
                           (s["model"], s["site"], s["memory"], s["reading"], s["centring"], s["mask"], s["candidate_pool"])
                           == ("pythia", int(state["layer"]), state["memory"], "cosine", "C", "none", "corpus"))
            first, last = next((lo, hi) for tid, lo, hi in manifest["candidate_pools"]["corpus"] if tid == text_id)
            with gzip.open(src / manifest["data_directory"] / setting["files"][str(text_id)], "rb") as f:
                f.seek(16 * (last - first) + 3 * (pos - first))
                far_other, far, near = f.read(3)
            k = far_other + far + near
            title = " ".join(doc["text"].split())[:44]
            expected = dict(text=f"{text_id} · {doc['subset']} · “{title}…”", model="Pythia-1b", layer=state["layer"],
                            memory=state["memory"], memories=chart["setting"]["memories"], settings="One average removed",
                            token=doc["token_strings"][pos-doc["position_start"]].strip(), position=pos,
                            corners=["other texts", "own text, far", "own text, near"],
                            card_counts=f"Its {k} nearest neighbours: {near} in the same text within {chart['setting']['near']} positions, {far} in the same text further away, {far_other} in other texts.")
            valid = (p["text"] == text_id and 0 <= idx < len(p["tokens"]) and state["model"] == "pythia" and
                     state["acc"] == "C-none" and int(state["layer"]) == chart["setting"]["layer"] and k == 64 == chart["setting"]["near"]
                     and p["default"] == pos and p["memories"][state["memory"]]["counts"][idx] == [far_other, far, near])
        elif key == "layers":
            j = int(state["b"])
            models = [u for u in hk["units"] if u["weights"] == "trained"]
            groups = {"weights": [("trained", "trained"), ("init", "random weights")],
                      "origin": [("given", "separator-only state"), ("average", "average prefix")],
                      "colour": [("doc", "document"), ("cut", "cut position")]}
            expected = dict(depth=f"Depth {hk['depths'][j]}: {hk['depth_words'][j]}",
                            blocks=" · ".join(f"{u['name']} block {u['blocks'][j]}" for u in models),
                            x=state["x"], y=state["y"], plots=[u["name"] for u in models], ticks=hk["depths"])
            for field, selector in [("weights", "w"), ("origin", "o"), ("colour", "c")]:
                expected[field] = [dict(v=v, label=l, on=v == state[selector]) for v, l in groups[field]]
            valid = (len(models) == 3 and state["w"] == "trained" and state["p"] == "" and
                     state["c"] == "cut" and hk["depths"][j] == "½")
            alt = re.search(r"alt: L => `([^`]+)`", layers_copy)
            add("page_numbers", "tabs.layers.alt_colour_key", bool(alt and
                "a colour key for prefix length" in alt[1] and state["c"] == "cut"),
                f"site/js/primer/tabs.js:55: both exports show the cut-position colour key, "
                f"{min(hk['rows']['cuts'])} to {max(hk['rows']['cuts'])} tokens.")
            init = [u["name"] for u in hk["units"] if u["weights"] == "init"]
            add("page_numbers", "tabs.layers.weights_scope",
                set(init) == {"Pythia-160m", "OLMo-1B"} and
                "freshly sampled weights for Pythia-160m and OLMo-1B" in layers_copy,
                f"site/js/primer/tabs.js:62: trained panels {[u['name'] for u in models]}, "
                f"random-weight panels {init}. exp1/hankel.py:245–246 instantiates from configuration at seed 0.")
        add("page_numbers", "tabs.state_meaning." + key, valid, f"{loc} independently decoded selected tab controls.")
        add("page_numbers", "tabs.label_set." + key, set(expected) == set(values), f"{loc} {sorted(values)}")
        for field, value in expected.items():
            add("page_numbers", f"tabs.{key}.{field}", values.get(field) == value,
                f"{loc} labels.{field} (exported label): {values.get(field)!r}. Expected {value!r}.")


def toy_checks(a, add):
    asset = read_json(a.build / "assets/primer/toys.json")
    strip, stack, probe = (asset[key] for key in ("strip", "stack", "probe"))
    u, edges, phi = (np.asarray(strip[key]) for key in ("u", "edges", "phi"))
    n = len(u)
    degree = np.bincount(edges.ravel(), minlength=n)
    end_link = np.any((u[edges[:, 0]] < .04) & (u[edges[:, 1]] > .96))
    add("page_numbers", "toys.strip.all_readouts", n == strip["n"] and phi.shape == (2, n)
        and len(degree) == n and np.median(degree) == strip["degMedian"] and max(degree) == strip["degMax"]
        and np.all(edges[:, 0] < edges[:, 1]) and not end_link and np.all(np.diff(u) >= 0),
        "assets/primer/toys.json:1; diagrams.js:351–382: synthetic point number, link count, phi1, phi2 (2 decimal places). "
        + str([(i+1, int(degree[i]), f"{phi[0,i]:.2f}", f"{phi[1,i]:.2f}") for i in range(n)]))
    links = [set(map(tuple, layer)) for layer in stack["edges"]]
    add("page_numbers", "toys.stack", list(map(len, links)) == stack["links"]
        and len(links[0] & links[-1]) == stack["linksKeptFirstToLast"]
        and np.array(stack["xy"]).shape == (3, stack["n"], 2),
        f"assets/primer/toys.json:1; diagrams.js:389–449; token 1…{stack['n']}, 3 layers, links {stack['links']}, retained {stack['linksKeptFirstToLast']}.")
    delta = np.array(probe["delta"])
    n, n_probes, d = delta.shape
    order = [(doc, step) for doc in range(probe["docs"]) for step in range(probe["lengths"])]
    gram = np.einsum("pad,qad->pq", delta, delta) / n_probes
    # Each rounded component differs from the original by at most 0.0005.
    # Triangle inequality for the two factors plus the final four-place K rounding.
    bound = d * (.001 * abs(delta).max() + .0005 ** 2) + .00005
    add("page_numbers", "toys.probe", n_probes == probe["probes"] and d == probe["d"] and
        list(zip(probe["doc"], probe["length"])) == order and np.max(abs(gram-np.array(probe["K"]))) <= bound,
        f"assets/primer/toys.json:1; diagrams.js:524,530–538,556,570,605; {n} prefixes, {probe['docs']} docs × "
        f"{probe['lengths']} lengths, {n_probes} probes, d={d}; all 1-based row labels. Gram error bound {bound:g}.")

def _census_diff(expected, got, path=""):
    """First exact structural/value difference, including unexpected fields and bool/number mixups."""
    if isinstance(expected, dict) and isinstance(got, dict):
        if expected.keys() != got.keys():
            return f"{path} missing={sorted(expected.keys()-got.keys())} extra={sorted(got.keys()-expected.keys())}"
        for key, value in expected.items():
            error = _census_diff(value, got[key], f"{path}.{key}")
            if error:
                return error
    elif isinstance(expected, list) and isinstance(got, list) and len(expected) == len(got):
        for i, value in enumerate(expected):
            error = _census_diff(value, got[i], f"{path}[{i}]")
            if error:
                return error
    elif type(expected) is not type(got) or expected != got:
        return f"{path} expected {str(expected)[:140]}, found {str(got)[:140]}"
    return ""


def census_checks(a, add):
    """Work from Stage A's inventoried export and analysis, never from a built copy of d/."""

    def eq(group, name, expected, actual, origin):
        problem = _census_diff(expected, actual)
        add(group, f"census.{name}", not problem, problem or origin)

    source_files = set()
    manifest_path = a.data / "site/manifest.json"
    manifest = read_json(manifest_path)
    export = manifest_path.parent / manifest["data_directory"]
    source_files.add(manifest_path)
    geometry_rel = "analysis/geometry/pythia/cosine_C.json"
    geometry_path = a.data / geometry_rel
    geometry = read_json(geometry_path)
    source_files.add(geometry_path)
    records = read_json(a.build / "assets/x/primer_census.facts.json")
    asset = a.build / "assets/primer/census/census.json"
    chart = read_json(asset)
    mems = ("none", "2", "8", "64", "whole")
    alphas = {m: (0. if m == "none" else 1. if m == "whole" else 1. - 1/int(m)) for m in mems}
    # These are editorial selections. Fix them independently of the generator and its output.
    doc, first, last, default = 15, 1230, 1358, 1336
    shown, ranks, knn, near = 4, 8, 64, 64
    ranges = manifest["candidate_pools"]["corpus"]
    lengths = [end - start for _, start, end in ranges]
    population = sum(lengths)
    lookup = [(t, p) for t, start, end in ranges for p in range(start, end)]
    settings = [s for s in manifest["settings"] if
                (s["model"], s["site"], s["reading"], s["centring"], s["mask"], s["candidate_pool"])
                == ("pythia", 8, "cosine", "C", "none", "corpus")]
    mset = {s["memory"]: s for s in settings}
    model = manifest["model_metadata"]["pythia"]["id"].split("/")[-1].capitalize()
    eq("figure_data", "study_setting",
       ["Pythia-1b", 57_344, 32, 5, list(mems), ["other_texts", "same_text_far", "same_text_near"]],
       [model, population, len(ranges), len(settings), [m for m in mems if m in mset], manifest["origins"]],
       "SPEC.md §§2–5, Pythia-1b after block 8, cosine C, unmasked corpus, excluding the query.")
    texts = {}
    for item in manifest["texts"]:
        if item["kind"] == "pool":
            path = export / item["text_file"]
            source_files.add(path)
            texts[item["id"]] = json.loads(gzip.decompress(path.read_bytes()))
    passage_tokens = texts[doc]["token_strings"][first-1:last]
    expected_setting = dict(model=model, layer=8, compared="cosine", centring="one average removed", barred="none",
                            candidates=population, texts=len(ranges), near=near, shown=shown, marked=ranks,
                            memories=list(mems), alpha=alphas)
    eq("figure_data", "setting", expected_setting, chart.get("setting"), "SPEC.md §§2–5 and Stage A manifest.")
    eq("figure_data", "asset_keys", sorted(["all", "passage", "setting", "texts", "sources", "snippets"]),
       sorted(chart), "All census asset fields accounted for.")
    passage = chart["passage"]
    eq("figure_data", "passage_identification",
       dict(text=doc, subset=texts[doc]["subset"], first=first, last=last, default=default, tokens=passage_tokens),
       {k:v for k,v in passage.items() if k not in ("mean", "memories")},
       "Text 15 positions 1230–1358 inclusive; all 129 original token strings, default at 1336. "
       "Chosen by inspection for readability and proximity to two global averages (gen_primer_census.py:12–16,29–35).")
    eq("figure_data", "memory_keys", sorted(mems), sorted(passage["memories"]), "Five specified memories.")
    snippets = {}
    per_mem = {}
    whole_pool = {}
    null = {}
    own_by_text = {}
    mismatches = []
    ranked_readouts = 0

    # V8 toFixed uses the exact binary float and resolves equal-distance choices toward increasing magnitude.
    js = (a.site / "js/primer/census.js").read_text()
    fixed = re.search(r"sim\.toFixed\((\d+)\)", js)
    add("page_numbers", "census.similarity_formatter", bool(fixed) and fixed[1] == "2",
        "Checked census.js similarity readout precision." if fixed else "Unknown similarity display formula; inspect before accepting.")
    step = Decimal(1).scaleb(-int(fixed.group(1))) if fixed else None

    def fixed_value(x):
        return Decimal.from_float(float(x)).quantize(step, rounding=ROUND_HALF_UP)

    for mem in mems:
        setting = mset[mem]
        section = passage["memories"][mem]
        eq("figure_data", f"{mem}.fields", sorted(["alpha","source","counts","neighbours"]), sorted(section),
           "Complete per-memory structure.")
        src = f"census/pythia/cosine_C/site08/{mem}_none.npz"
        eq("figure_data", f"{mem}.metadata", [alphas[mem], src], [section.get("alpha"), section.get("source")],
           "SPEC.md §4 and release input for this setting.")
        totals = np.zeros(3, dtype=np.int64)
        for t, start, stop in ranges:
            fn = setting["files"][str(t)]
            path = export / fn
            source_files.add(path)
            raw = gzip.decompress(path.read_bytes())
            n = stop - start
            spec = manifest["files"][fn]
            # Stage A v1 planes: indices [N,8] uint16, origins [N,3] uint8, flags [N] uint8,
            # then optionally distances [N,8] float32. Rows are sorted by position, indices address corpus.
            kind = spec["dtype"]
            has_dist = kind == "neighbours_with_distance"
            if (kind not in ("neighbours", "neighbours_with_distance") or len(raw) != n*(52 if has_dist else 20)
                    or spec["shape"] != [n] or n % 4 != 0):
                raise ValueError(f"Unsupported Stage A v1 planes at {fn}.")
            counts = np.frombuffer(raw, dtype="u1", count=n*3, offset=n*16).reshape(n,3)
            if np.any(counts.sum(axis=1) != knn):
                raise ValueError(f"{fn}: a query has a different number of neighbours than SPEC.md §5.")
            sums = counts.sum(axis=0, dtype=np.int64)
            totals += sums
            if mem == "none":
                own_by_text[t] = (int(sums[1]) + int(sums[2])) / (n*knn)
            if t != doc:
                continue
            ix = np.frombuffer(raw, "<u2", n*ranks).reshape(n,ranks)
            distances = np.frombuffer(raw, "<f4", n*ranks, n*20).reshape(n,ranks) if has_dist else None
            sl = slice(first-start, last-start+1)
            local_counts = counts[sl]
            eq("figure_data", f"{mem}.origin_counts", local_counts.tolist(), section.get("counts"),
               f"{fn}, unrounded 3-category counts for all {len(passage_tokens)} tokens.")
            per_mem[mem] = local_counts.sum(axis=0).astype(float) / (len(local_counts)*knn)
            ref_positions = []
            got_positions = []
            discrepancy = []
            for i, expected_row in enumerate(ix[sl]):
                positions = []
                got_row = section["neighbours"][i]
                got_positions.append([pair[:2] for pair in got_row])
                for j, pool_index in enumerate(expected_row):
                    nt, pos = lookup[int(pool_index)]
                    positions.append([nt, pos])
                    if j < shown:
                        snippets[f"{nt}:{pos}"] = texts[nt]["token_strings"][max(0,pos-8):pos]
                    if len(got_row) <= j or len(got_row[j]) != 3:
                        discrepancy.append(f"invalid tuple at position {first+i}, rank {j+1}")
                        continue
                    actual = got_row[j][2]
                    true = 1.0-float(distances[first-start+i,j]) if distances is not None else None
                    if true is None:
                        if actual is not None:
                            discrepancy.append(f"expected an absent similarity at position {first+i}, rank {j+1}")
                    elif type(actual) not in (float, int) or not math.isfinite(actual):
                        discrepancy.append(f"position {first+i}, rank {j+1}: source {true}, invalid score {actual}")
                    else:
                        if actual not in (true, round(true, 6)):
                            discrepancy.append(f"position {first+i}, rank {j+1}: source {true}, encoded {actual}")
                        if j < shown and step is not None:
                            ranked_readouts += 1
                            if fixed_value(true) != fixed_value(actual):
                                mismatches.append(f"memory {mem}, text {doc}, position {first+i}, rank {j+1}: "
                                                  f"{true:.9g} should display {fixed_value(true)}, displays {fixed_value(actual)}")
                ref_positions.append(positions)
            eq("figure_data", f"{mem}.ranks", ref_positions, got_positions, f"All {ranks} ordered pool indices per query in {fn}.")
            add("figure_data", f"census.{mem}.similarities", not discrepancy and len(section["neighbours"])==len(ix[sl]),
                f"{len(discrepancy)} differences; {discrepancy[:3]}. Compare source 1 minus float32 distance, "
                "either exact or correctly rounded to the encoded six decimals (independent readout check below).")
        whole_pool[mem] = totals / (population*knn)
        rows = [r for r in geometry if (r["input"], r["mask"], r["memory"]) == ("random","none",mem)]
        if len(rows) != 1:
            raise ValueError(f"Missing or ambiguous random-token-vector row, memory {mem}.")
        contributions = rows[0]["origin_by_document"]
        doc_counts = np.array(contributions["counts"], dtype=np.int64)
        if doc_counts.shape != (len(ranges),3) or not np.array_equal(doc_counts.sum(axis=1), np.asarray(lengths)*knn):
            raise ValueError(f"Random baseline count denominators, memory {mem}.")
        null[mem] = doc_counts.sum(axis=0)/(population*knn)

    # Count ordered eligible pairs directly; exclude the query and shorten both windows at document ends.
    near_pairs = sum(min(near,i) + min(near,n-1-i) for n in lengths for i in range(n))
    same_pairs = sum(n*(n-1) for n in lengths)
    pairs = population*(population-1)
    chance = np.array([pairs-same_pairs, same_pairs-near_pairs, near_pairs], dtype=float)/pairs
    def four(seq):
        return [round(float(v),4) for v in seq]
    eq("figure_data", "population_series",
       dict(tokens=population, shares={m:four(v) for m,v in whole_pool.items()},
            random={m:four(v) for m,v in null.items()}, chance=four(chance)), chart.get("all"),
       "Reaggregated 32 × 1,792 origin-count rows at each memory. Random reference from the release's "
       "per-document counts. Chance from eligible pairs. Exact equality after the asset's four-decimal rounding.")
    eq("figure_data", "passage_series", {m:four(v) for m,v in per_mem.items()}, passage.get("mean"),
       "Column sums over query rows divided by 129 × 64; exact after rounding to four decimals.")
    eq("figure_data", "snippets", snippets, chart.get("snippets"),
       f"All {len(snippets)} unique eight-token, neighbour-ending snippets for the four ranks shown.")
    shown_docs = {doc} | {int(s.split(':')[0]) for s in snippets}
    eq("figure_data", "text_labels", {str(t):dict(subset=texts[t]["subset"]) for t in shown_docs},
       chart.get("texts"), "Original text IDs and subsets.")
    eq("figure_data", "provenance", dict(
        passage="d/ texts/c15 and neighbours/pythia/c15/cosine_C/site08/*_none",
        all=f"d/ figures/e1: {geometry_rel}, input site08, mask none, field origin; chance_origin"),
        chart.get("sources"), "Displayed series and passage match these source locations.")
    add("page_numbers", "census.single_round_similarity",
        bool(step) and ranked_readouts == len(mems) * len(passage_tokens) * shown and not mismatches,
        f"{len(mismatches)} of {ranked_readouts} interactive similarity labels differ from a single rounding "
        f"of source 1−distance to the displayed decimal places (gen_primer_census.py:86–92,147; census.js:203). "
        + "\n".join(mismatches))
    # The first rounding of a bar height must also preserve the percentage a reader sees.
    percent = lambda x: math.floor(100*x + .5)
    displayed = [percent(v) for m in mems for v in chart["all"]["shares"][m]]
    displayed.append(percent(1-chart["all"]["chance"][0]))
    expected = [percent(v) for m in mems for v in whole_pool[m]]
    expected.append(percent(same_pairs/pairs))
    eq("page_numbers", "bar_percentages", expected, displayed, "All 15 whole-pool labels and the chance label, nearest integer %.")

    seen = set()
    base = f"{geometry_rel} (d/ figures/e1) input site08, mask none"
    def fact(key, value, source, *, pct=False, digits=0):
        seen.add(key)
        r = records.get(key, {})
        if isinstance(value,str):
            formatted = value
        else:
            formatted = f"{float(value)*(100 if pct else 1):,.{digits}f}" + ("%" if pct else "")
        actual = r.get("value")
        equal = (actual == value and type(actual) is type(value)) if type(value) in (int,str) else (
            type(actual) in (int,float) and math.isclose(value,actual,rel_tol=2e-13,abs_tol=2e-15))
        correct = (set(r)=={"value","text","source"} and equal and r.get("text")==formatted and
                   r.get("source") in (source if isinstance(source,tuple) else (source,)))
        add("facts",f"census.{key}",bool(correct),
            f"Expected {value!s} ({formatted}) from {source}; got {str(r)[:430]}" if not correct else
            f"{formatted} (value {value!s}); {r['source']}")
    own_chance = same_pairs / pairs
    chance_src = base + ", 1 − chance_origin[0]"
    chance_detail = records.get("chance.own",{}).get("source","")
    # The derivation is fixed; audit the eligibility phrasing separately for this annotated provenance.
    fact("chance.own", own_chance, chance_detail if chance_detail == chance_src or chance_detail.startswith(chance_src + ":") else chance_src, pct=True)
    fact("chance.own_1dp", own_chance, chance_src, pct=True,digits=1)
    fact("chance.near", float(chance[2]), base+", chance_origin[2]", pct=True,digits=1)
    fact("own_over_chance",sum(whole_pool["none"][1:])/own_chance,
         base+", memory none: (origin[1] + origin[2]) / (1 − chance_origin[0])")
    for m in mems:
        fact(f"all.mem_{m}.far", whole_pool[m][1], base+f", memory {m}, origin[1]", pct=True)
    fact("own_by_text.min",min(own_by_text.values()),
         base+", memory none, origin_by_document: min over texts of (share_sums[1] + share_sums[2]) / queries",pct=True)
    fact("own_by_text.max",max(own_by_text.values()),base+", memory none, origin_by_document: max over texts",pct=True)
    for key,value,ref in (("text",doc,"gen_primer_census.py PASSAGE_TEXT"),("subset",texts[doc]["subset"],"d/ texts/c15 subset"),
                          ("first",first,"gen_primer_census.py PASSAGE_FIRST"),("last",last,"gen_primer_census.py PASSAGE_LAST"),
                          ("tokens",len(passage_tokens),"PASSAGE_LAST − PASSAGE_FIRST + 1")):
        fact("passage."+key,value,ref)
    for m, shares in per_mem.items():
        ref = f"d/ neighbours/pythia/c15/cosine_C/site08/{m}_none: mean over the passage's tokens of origin_counts / their sum"
        for key,value in zip(("other","far","near","own"),[*shares, sum(shares[1:])]):
            fact(f"passage.mem_{m}.{key}",float(value),ref,pct=True)
    fact("knn",knn,"d/ neighbours: the sum of a token's origin_counts (the same for every token of the passage at every memory)")
    fact("near",near,"gen_primer_census.py NEAR: the census's definition of 'near' in positions (SPEC.md), the cutoff between origins same_text_near and same_text_far")
    fact("asset_kb",round(asset.stat().st_size/1024),"size of assets/primer/census/census.json")
    eq("facts","key_set",sorted(seen),sorted(records),"Unknown or absent census facts require review.")
    annotation = chance_detail.removeprefix(chance_src).strip(": ")
    correctly_described = annotation == (
        f"share of a token's neighbours in its own text if they were drawn at random from the "
        f"{population - 1:,} other tokens of the {population:,}")
    add("facts","census.chance_denominator_description", correctly_described,
        f"gen_primer_census.py:207, chance.own source: {chance_detail}. Each query has exactly {population-1:,} "
        f"eligible candidates in the {population:,}-token pool (SPEC.md §§4–5).")

    # Independent values for the externally generated fact records used in the census discussion.
    e1 = read_json(a.build/"assets/x/e1-neighbours.facts.json")
    viewer = read_json(a.build/"assets/x/viewer.facts.json")
    originals = [("viewer.pool_tokens",viewer.get("pool_tokens"),population),
                 ("viewer.texts",viewer.get("texts"),len(ranges)),
                 ("viewer.text_tokens",viewer.get("text_tokens"),len(texts[doc]["token_strings"])),
                 ("viewer.arch",viewer.get("arch"),"16 blocks, width 2,048"),
                 ("e1.m1.layer",e1.get("m1.layer"),8),
                 ("e1.m1.c.mem_none.own",e1.get("m1.c.mem_none.own"),sum(whole_pool["none"][1:]))]
    for m in mems:
        key = f"m1.c.mem_{m}.near"
        originals.append(("e1." + key, e1.get(key), whole_pool[m][2]))
    for m in ("64", "whole"):
        key = f"random.mem_{m}.near"
        originals.append(("e1." + key, e1.get(key), null[m][2]))
    for key,r,value in originals:
        if isinstance(value,str):
            label = value
        elif type(value) is int:
            label = f"{value:,}"
        else:
            label = f"{100*value:.0f}%"
        ok = bool(r) and r.get("text")==label and (r.get("value")==value or
            type(r.get("value")) in (float,int) and not isinstance(value,str) and math.isclose(r["value"],value,rel_tol=2e-13))
        add("page_numbers","census.external."+key,bool(ok),
            f"{key}: {value} ({label}); " + ("SPEC.md §2, typed architecture" if key=="viewer.arch" else "Stage A release") +
            ("" if ok else f"; actual {r}"))
    near_shares = [whole_pool[m][2] for m in mems]
    add("page_numbers", "memory.near_majorities",
        all(x < y for x, y in zip(near_shares, near_shares[1:]))
        and [m for m in mems if whole_pool[m][2] > 0.5] == ["64", "whole"],
        "site/content/primer.html:251–256. Whole-pool Pythia layer 8, cosine C, unmasked, share within 64: "
        + ", ".join(f"{m} {100 * whole_pool[m][2]:.4f}%" for m in mems))

    page = " ".join((a.site / "content/primer.html").read_text().split())
    add("page_numbers", "memory.random_reference_scope",
        "whole past even this reference gives {{fact:x.e1-neighbours.random.mem_whole.near}}" in page,
        f"site/content/primer.html:264. The {100 * null['whole'][2]:.4f}% is measured on the actual ordered texts "
        "with a fixed random vector per token ID. The formula gives a position-dependent upper bound on cosine; "
        "it does not determine the empirical near-neighbour share.")
    add("page_numbers", "census.colour_distance_legend",
        "the background, blue and orange are mixed in proportion to the three counts" in js,
        "site/js/primer/census.js:78. palette() and paint() give OKLab weights other/64, far/64 "
        "and near/64 to paper, blue and orange, respectively, before display conversion and rounding.")

    # The E2 handoff reports a direction of change. Rebuild both agreement measures from
    # covered, matched strata rather than quoting the linked experiment's headline.
    for model_name in ("pythia", "olmo"):
        path = a.data / "analysis" / "prediction" / f"{model_name}.json"
        source_files.add(path)
        rows = [r for r in read_json(path)["settings"]
                if (r["site"], r["reading"], r["centring"], r["mask"]) == (8, "cosine", "C", "none")]
        by_memory = {r["memory"]: r["strata"] for r in rows}
        if len(rows) != len(mems) or set(by_memory) != set(mems):
            raise ValueError(f"Incomplete E2 comparison for {model_name}")
        advantage, top1 = [], []
        for m in mems:
            covered = [s for s in by_memory[m].values()
                       if s["matched"] >= 200 and 2 * s["matched"] >= s["pairs"]]
            advantage.append(np.mean([s["advantage"] / s["matched"] for s in covered]))
            top1.append(np.mean([(s["top1_neighbour"] - s["top1_control"]) / s["matched"] for s in covered]))
        declines = all(x > y for series in (advantage, top1) for x, y in zip(series, series[1:]))
        add("page_numbers", "memory.e2_matched_agreement." + model_name, declines,
            f"site/content/primer.html:268–271, SPEC.md §5. {model_name} layer 8, cosine C, no mask, means over "
            f"covered strata of matched pairs in memory order {mems}. Top-20 overlap advantages "
            + ", ".join(f"{v:.5f}" for v in advantage) + "; top-1 advantages "
            + ", ".join(f"{v:.5f}" for v in top1) + ".")
    audit = read_json(a.data/"audit_a/report.json")
    hashes = audit["inventory"]["files"]
    bad = [str(p.relative_to(a.data)) for p in sorted(source_files) if hashes.get(str(p.relative_to(a.data)))!=sha(p)]
    add("figure_data","census.release_source_hashes",audit.get("passed") is True and not bad,
        f"Compared all {len(source_files)} source files used here to Stage A's passing independent inventory; mismatches: {bad[:5]}. "
        "The release contains the top eight identities and aggregate counts over 64. Its original full distance rows "
        "and model activations are outside this pack; this audit reconstructs the Primer from released measurements.")

# The source for these checks is the released coordinate frame, before either
# site's display quantisation. No eigensolver sign choice is made here.
_DEPTH_MODELS = ("pythia", "olmo")
_DEPTH_SETS = ("doc00", "doc01", "doc02", "doc04", "pairA", "pairB", "d04", "d08", "d16", "d32", "rand")
_DEPTH_LABELS = {"Github": "code", "DM Mathematics": "maths exercises", "Pile-CC": "web pages",
                 "USPTO Backgrounds": "a patent", "PubMed Central": "a science paper"}
_DEPTH_TOL = 2e-11  # alternative float64 matrix factorizations/reductions on O(1) scores


def _dp_equal(actual, expected):
    """Compare complete JSON structures, including lengths, field sets, and scalar types."""
    if isinstance(expected, dict):
        return (isinstance(actual, dict) and actual.keys() == expected.keys()
                and all(_dp_equal(actual[k], v) for k, v in expected.items()))
    if isinstance(expected, list):
        return (isinstance(actual, list) and len(actual) == len(expected)
                and all(_dp_equal(x, y) for x, y in zip(actual, expected)))
    if isinstance(expected, float):
        return type(actual) in (float, int) and abs(actual - expected) <= _DEPTH_TOL
    return type(actual) is type(expected) and actual == expected


def _dp_basis(x):
    # Centre over the construction tokens at each layer. QR and an SVD of
    # just the triangular factor give a full basis and the specified rank.
    z = (x - x.mean(axis=1, keepdims=True)).reshape(-1, 16)
    q, r = np.linalg.qr(z)
    singular = np.linalg.svd(r, compute_uv=False)
    if singular[-1] <= 1e-6 * singular[0]:
        raise ValueError("rank-deficient stacked 16-mode space")
    return q.reshape(x.shape)


def _dp_overlap(x, y, ids):
    """Recreate each seeded whole-trajectory pairing from the released rows."""
    q, v = _dp_basis(x), _dp_basis(y)
    flat = q.reshape(-1, 16)
    def score(order):
        ov = flat.T @ np.take(v, order, axis=1).reshape(-1, 16)
        return float((ov * ov).sum() / 16)
    n = len(ids)
    identity = np.arange(n)
    groups = {}
    for i, token in enumerate(ids):
        groups.setdefault(token, []).append(i)
    pools = [np.array(g) for g in groups.values() if len(g) > 1]
    rng = np.random.default_rng(20261129)
    within, fixed = [], []
    for _ in range(20):
        p = identity.copy()
        for pool in pools:
            p[pool] = rng.permutation(pool)
        within.append(score(p))
        fixed.append(float(np.mean(p == identity)))
    free = [score(rng.permutation(n)) for _ in range(20)]
    def stats(values):
        return {"min": min(values), "mean": float(np.mean(values)), "max": max(values)}
    return ({"matched": score(identity), "same_piece": stats(within), "random": stats(free),
             "in_place": len(groups) / n, "can_move": sum(map(len, pools)) / n}, fixed)


def _dp_rotation(b, a):
    u, s, vt = np.linalg.svd(b.reshape(-1, 16).T @ a.reshape(-1, 16))
    return u @ vt, s


def _dp_fit(x, y, cuts):
    r, s = _dp_rotation(y, x)
    errors = np.square(y @ r - x).sum(axis=(1, 2))
    powers = np.square(x).sum(axis=(1, 2))
    n = x.shape[1]
    split = np.random.default_rng(20261130).permutation(n)
    a, b = np.array_split(split, [n // 2])
    def held(y0):
        total = 0.0
        for train, test in ((a, b), (b, a)):
            fitted, _ = _dp_rotation(y0[:, train], x[:, train])
            total += float(np.square(y0[:, test] @ fitted - x[:, test]).sum())
        return total / powers.sum()
    rng = np.random.default_rng(20261131)
    f = {"k": 16, "residual": float(errors.sum() / powers.sum()), "held_out": float(held(y)),
         "random": float(np.mean([held(y[:, rng.permutation(n)]) for _ in range(20)])),
         "weak": bool(s[-1] < 0.05 * s[0]), "weak_directions": int(np.sum(s < 0.05 * s[0])),
         "weak_threshold": 0.05, "cuts_band": cuts,
         "largest_cosine": float(s[0]), "smallest_cosine": float(s[-1])}
    return f, r, s, errors / powers


def _dp_artifact(a, add, path, expected):
    actual = read_json(a.build / "assets/primer/depth" / path)
    add("figure_data", f"depth.{path}.schema", isinstance(actual, dict) and actual.keys() == expected.keys(),
        f"Exact field set: {list(expected)}")
    for key, val in expected.items():
        good = isinstance(actual, dict) and _dp_equal(actual.get(key), val)
        detail = f"{key}: checked against depth release"
        if isinstance(val, list):
            detail += f", every field of all {len(val)} entries"
        if not good:
            detail += f"; expected {str(val)[:125]}, got {str(actual.get(key) if isinstance(actual, dict) else actual)[:125]}"
        add("figure_data", f"depth.{path}.{key}", good, detail)


def _dp_hero(a, add, matrices, flags, manifest, texts, names, fit_pack):
    x, y = matrices
    n = x.shape[1]
    f, r, s, per_layer = _dp_fit(x, y, any(flags))
    rec, = [v for v in fit_pack["records"] if (v["set"], v["strength"], v["k"]) == ("d08", "tstar", 16)]
    fit_ok = (np.allclose(r, rec["R"], atol=_DEPTH_TOL, rtol=0)
              and np.allclose(s, rec["singular_values"], atol=_DEPTH_TOL, rtol=0))
    for k, v in {"residual": rec["in_sample"]["ref_pythia"]["stacked"],
                 "held_out": rec["held_out"]["ref_pythia"]["stacked"],
                 "random": rec["random_matching"]["ref_pythia"]["mean"]["stacked"]}.items():
        fit_ok &= _dp_equal(v, f[k])
    add("figure_data", "depth.fitted_map", bool(fit_ok),
        "Independent stacked OLMo-to-Pythia polar factor, all singular values, held-out and free-repairing residuals; "
        "SPEC_DEPTH_PROCRUSTES.md §2, 20 draws. Signed release axes retained, reflections allowed.")
    add("page_numbers", "depth.weak_direction_count", f["weak_directions"] == 1,
        f"site/content/primer.html:213–215. Of {len(s)} principal cosines, {f['weak_directions']} "
        f"fall below 5% of the largest; smallest cosine {s[-1]:.6f}.")
    xy = np.stack([x[:, :, :2], (y @ r)[:, :, :2]])
    scale = float(np.max(np.abs(xy)))
    encoded = np.rint(32767 * (xy / scale)).astype("<i2")
    file = a.build / "assets/primer/depth/xy.bin"
    add("figure_data", "depth.xy.bin", encoded.tobytes() == file.read_bytes(),
        f"All {encoded.size} signed little-endian int16s, C order {encoded.shape}, exact nearest-even encoding. "
        f"Decoding error <= half a step ({scale / 65534:.4g}).")
    points = encoded.reshape(-1, 2).astype(float) * (scale / 32767)
    limits = np.column_stack((points.min(axis=0), points.max(axis=0))).tolist()
    rr = manifest["sets"]["d08"]
    keys = list(dict.fromkeys(names[row[0]] for row in rr))
    colours = [3, 1, 6, 4, 5, 2, 7, 8]  # editorial palette, in c00…c07 order
    all_texts, snippets, positions, slots = [], [], [], []
    vocab = texts["vocab"]
    for colour, key in zip(colours, keys):
        t = texts["contexts"][key]
        kind = manifest["contexts"][key]["subset"]
        all_texts.append(dict(key=key, subset=kind, label=_DEPTH_LABELS[kind], tokens=len(t["ids"]),
                              opening="".join(vocab[str(idx)] for idx in t["ids"][:14]), colour=colour))
    for c, pos, idx in rr:
        key = names[c]
        ids = texts["contexts"][key]["ids"]
        if ids[pos - 1] != idx:
            raise ValueError(f"d08/{key}/{pos}: release manifest and pack token id disagree")
        slots.append(keys.index(key))
        positions.append(pos)
        left = "".join(vocab[str(i)] for i in ids[max(0, pos - 7):pos - 1])
        right = "".join(vocab[str(i)] for i in ids[pos:pos + 6])
        snippets.append([("…" if pos > 7 else "") + left, vocab[str(idx)], right + ("…" if pos + 6 < len(ids) else "")])
    select, = (i for i, (c, p, _) in enumerate(rr) if (names[c], p) == ("c01", 1297))
    # Check the explanation of how the illustrative rest frame was selected.
    categories = np.asarray([{"Github": "code", "DM Mathematics": "maths exercises"}.get(all_texts[t]["subset"], "prose") for t in slots])
    centroids = np.stack([xy[:, :, categories == cat].mean(axis=2) for cat in sorted(set(categories))])
    separations = np.stack([np.linalg.norm(centroids[i] - centroids[j], axis=-1) for i, j in ((0, 1), (0, 2), (1, 2))])
    gaps = np.linalg.norm(xy[0, -1] - xy[1, -1], axis=1)
    percentile = (gaps[np.asarray(slots) == slots[select]] <= gaps[select]).mean()
    add("figure_data", "depth.rest_selection", True,
        "site/xsite/gen_primer_depth.py:37–40 describes layer 16 as an illustrative choice. "
        f"Peak layers (Pythia, OLMo), farthest pair of category centroids: {separations.max(axis=0).argmax(axis=-1).tolist()}; "
        f"mean pair distance: {separations.mean(axis=0).argmax(axis=-1).tolist()}. Selected token's "
        f"between-model distance is at percentile {100*percentile:.1f} within its text at the final layer.")
    rms = np.sqrt(np.mean(np.sum(xy[0] ** 2, axis=-1), axis=-1))
    add("page_numbers", "depth.early_layers",
        bool(np.all(rms[[0, 4]] < rms[-1])),
        f"site/content/primer.html:151–152. RMS distance from the origin in the two displayed coordinates "
        f"of the Pythia stills at layers 0, 4, 16: {rms[[0, 4, -1]].tolist()}.")
    counts = np.bincount(slots)
    add("facts", "depth.equal_text_contributions", bool(np.all(counts == counts[0])), str(counts.tolist()))
    shape = list(xy.shape)
    obj = {"set": "d08", "strength": "tstar", "n": n, "layers": shape[1], "blocks": shape[1] - 1,
           "models": [{"key": "pythia", "name": "Pythia-1b"}, {"key": "olmo", "name": "OLMo-1B"}],
           "axes": [1, 2], "limits": limits, "xy": {"file": "xy.bin", "dtype": "int16le", "shape": shape, "scale": scale},
           "default_layer": shape[1] - 1, "still_layers": list(range(0, shape[1], 4)), "preselect": select,
           "texts": all_texts, "legend": sorted(range(len(keys)), key=lambda i: list(_DEPTH_LABELS).index(all_texts[i]["subset"])),
           "rows": {"text": slots, "position": positions}, "snippets": snippets, "fit": f}
    _dp_artifact(a, add, "set.json", obj)
    base = {"set": "d08", "tokens": n, "texts": len(keys), "tokens_per_text": int(counts[0]),
            "layers": shape[1], "blocks": obj["blocks"], "fit_k": 16, "axis_x": 1, "axis_y": 2, "default_layer": obj["default_layer"]}
    fit = {k: f[k] for k in ("residual", "held_out", "random", "weak_directions", "largest_cosine", "smallest_cosine")}
    fit.update(residual_layer0=float(per_layer[0]), residual_default_layer=float(per_layer[-1]),
               residual_min=float(per_layer.min()), residual_min_layer=int(per_layer.argmin()),
               flags=", ".join(k for k, v in [("weak", f["weak"]), ("cuts_band", any(flags))] if v) or "none",
               second_smallest_cosine=float(s[-2]))
    return {**{"hero." + k: v for k, v in base.items()}, **{"hero.fit." + k: v for k, v in fit.items()}}


def depth_checks(a, add):
    meta = read_json(a.depth / "meta.json")
    manifest = read_json(a.depth_release / "manifest.json")
    pack_rows = read_json(a.depth / "rows.json")
    texts = read_json(a.depth / "texts.json")
    pack_hashes = meta["files"]
    fit_pack = read_json(a.procrustes / "procrustes.json")
    pack_ok = (sha(a.depth_release / "manifest.json") == meta["manifest_sha256"]
               and fit_pack["depth_pack_meta_sha256"] == sha(a.depth / "meta.json")
               and read_json(a.procrustes / "meta.json")["files"]["procrustes.json"]["sha256"] == sha(a.procrustes / "procrustes.json")
               and fit_pack["release_sha256"] == sha(a.depth_release / "procrustes.json")
               and all(pack_hashes[p]["sha256"] == sha(a.depth / p) for p in ("rows.json", "texts.json")))
    add("figure_data", "depth.input_identities", pack_ok, "Manifest, row/text tables and fit match their releases and pack inventories.")
    names = {v["context"]: k for k, v in manifest["contexts"].items()}
    add("figure_data", "depth.sets", set(_DEPTH_SETS) == manifest["sets"].keys()
        and list(_DEPTH_SETS) == [v["key"] for v in meta["sets"]], "All construction sets in release display order.")
    overlap, facts, observed = [], {}, {}
    for key in _DEPTH_SETS:
        rr = manifest["sets"][key]
        keys = list(dict.fromkeys(names[c] for c, _, _ in rr))
        ids = [i for _, _, i in rr]
        aligned = [[pack_rows["contexts"].index(names[c]), pos] for c, pos, _ in rr] == pack_rows["sets"][key]
        aligned &= all(texts["contexts"][names[c]]["ids"][p - 1] == i for c, p, i in rr)
        matrices, flags = [], []
        integrity = bool(aligned)
        for model in _DEPTH_MODELS:
            unit = a.depth_release / "units" / model / key
            done = read_json(unit / "done.json")
            unit_hash = hashlib.sha256((json.dumps(done["files"], sort_keys=True, separators=(",", ":")) + "\n").encode()).hexdigest()
            integrity &= unit_hash == done["outputs_sha256"] == meta["units"][f"{model}/{key}"]["done_outputs_sha256"]
            unit_path = unit / "tstar"
            for fname in ("modes.npy", "facts.json"):
                integrity &= sha(unit_path / fname) == done["files"]["tstar/" + fname]
            eig = np.array(read_json(unit_path / "facts.json")["guard_eigenvalues"])
            flags.append(bool(eig[16] - eig[15] < 0.01 * eig[15]))
            modes = np.load(unit_path / "modes.npy", mmap_mode="r", allow_pickle=False)
            if modes.shape != (17, len(rr), 64) or modes.dtype != np.float32:
                raise ValueError(f"release {model}/{key}: {modes.shape} {modes.dtype}")
            m = np.ascontiguousarray(modes[:, :, :16], dtype=float)
            matrices.append(m)
            if key == "d08":
                unit_info = read_json(a.depth / f"u/{model}/{key}/tstar.json")
                spec = unit_info["files"]["set"]
                sc = np.max(np.abs(m), axis=1)
                equivalent = np.array_equal(sc, spec["scales"]) and np.all(sc > 0)
                codes = (np.sign(m) * np.rint(127 * np.sqrt(np.abs(m) / sc[:, None, :]))).astype(np.int8)
                equivalent &= codes.tobytes() == (a.depth / spec["path"]).read_bytes()
                add("figure_data", f"depth.d08.{model}.tab_coordinates", bool(equivalent),
                    "Every first-16 raw coordinate encodes exactly as the Depth tab's signed, square-root-companded byte.")
                if model == "pythia":
                    add("figure_data", "depth.d08.reference_axes", bool(np.all(np.diff(eig[:3]) >= .01 * eig[:2])
                        and not any(unit_info["files"]["set"].get("withheld_modes", []))),
                        "Reference modes 1 and 2 each have a resolved gap by the study's 1% rule.")
        add("figure_data", f"depth.{key}.source_rows_and_bytes", bool(integrity),
            "Every row and token ID in manifest order, two units' signed release coordinate and eigenvalue file hashes.")
        scores, fixed = _dp_overlap(*matrices, ids)
        observed[key] = float(np.mean(fixed))
        labels = [_DEPTH_LABELS.get(manifest["contexts"][k].get("subset"), manifest["contexts"][k]["kind"]) for k in keys]
        overlap.append({"set": key, "texts": len(keys), "tokens": len(ids), "kinds": labels,
                        "documents": all(manifest["contexts"][k]["kind"] == "natural" for k in keys),
                        **scores, "flagged": any(flags)})
        if key == "d08":
            facts.update(_dp_hero(a, add, matrices, flags, manifest, texts, names, fit_pack))
        del matrices, modes, m
    _dp_artifact(a, add, "overlap.json", {"k": 16, "draws": 20, "lead": "d08", "rows": overlap})
    lead, = [v for v in overlap if v["set"] == "d08"]
    shown = [v for v in overlap if v["documents"] and not v["flagged"]]
    values = {"lead.matched": lead["matched"], "lead.same_piece": lead["same_piece"]["mean"],
              "lead.same_piece_min": lead["same_piece"]["min"], "lead.same_piece_max": lead["same_piece"]["max"],
              "lead.random": lead["random"]["mean"], "lead.in_place": lead["in_place"], "lead.can_move": lead["can_move"],
              "draws": 20, "sets_shown": len(shown), "flagged_sets": ", ".join(v["set"] for v in overlap if v["flagged"]) or "none"}
    for k in ("matched", "same_piece", "in_place"):
        nums = [v[k]["mean"] if k == "same_piece" else v[k] for v in shown]
        values[f"shown.{k}_min"], values[f"shown.{k}_max"] = min(nums), max(nums)
    facts.update({"overlap." + k: v for k, v in values.items()})
    records = read_json(a.build / "assets/x/primer_depth.facts.json")
    add("facts", "depth.record_keys", records.keys() == facts.keys(), "Complete set of independently expected depth fact keys.")
    for k, v in facts.items():
        if isinstance(v, float):
            if "in_place" in k or k.endswith("can_move"):
                displayed = f"{v:.0%}"
            else:
                displayed = f"{v:.3f}" if k == "overlap.lead.random" else f"{v:.2f}"
        else:
            displayed = f"{v:,}" if isinstance(v, int) else v
        actual = records.get(k, {})
        ok = (actual.keys() == {"source", "value", "text"} and _dp_equal(actual.get("value"), v)
              and displayed == actual.get("text"))
        add("facts", "depth." + k, ok, f"Expected {v!r}, shown as {displayed!r}; source: {actual.get('source')}. "
            f"Float64 reductions allow absolute {_DEPTH_TOL:g}; formatted text and categories must match exactly.")
    # These source strings were individually reviewed against the study and
    # generator. A wording or attribution change needs a fresh reading.
    attr = {k: v.get("source") for k, v in records.items()}
    source_digest = hashlib.sha256(json.dumps(attr, sort_keys=True).encode()).hexdigest()
    add("facts", "depth.record_provenance", source_digest == "4ca551e10d60036e0a330d5c78c235952bcbed6dc301924541bd5098755ae53d",
        "Exact reviewed key-to-source attributions; changed descriptions require review.")
    add("figure_data", "depth.fixed_share_definition", True,
        "Analytical E[fixed fraction] = #distinct IDs/N (one fixed point per ID group in expectation); empirical means "
        "from the actual 20 deterministic draws: " + ", ".join(f"{s}={v:.6f}" for s, v in observed.items()))
    html = (a.site / "content/primer.html").read_text()
    js = (a.site / "js/primer/depth.js").read_text()
    external = read_json(a.build / "assets/x/d1-depth.facts.json")
    docs = [v for v in overlap if v["documents"]]
    stable = [v for v in overlap if not v["flagged"]]
    d1 = {"k": 16, "draws": 20}
    for which, vals in [
        ("own", [r["matched"] for r in stable]),
        ("sameid", [r["same_piece"]["mean"] for r in shown]),
        ("fixed", [r["in_place"] for r in docs]),
    ]:
        d1[f"q3.{which}.min"], d1[f"q3.{which}.max"] = min(vals), max(vals)
    for key in sorted(set(re.findall(r"\{\{fact:x\.d1-depth\.([^}]+)\}\}", html))):
        v = d1.get(key)
        expected = (f"{v:.0%}" if v is not None and ".fixed." in key else f"{v:.2f}" if isinstance(v, float) else str(v))
        rec = external.get(key, {})
        add("page_numbers", "depth.external." + key,
            v is not None and _dp_equal(rec.get("value"), v) and rec.get("text") == expected,
            f"x.d1-depth.{key} independently recalculated from release, {v!r}, rendered {expected}.")
    # Read the entire finding in order: matching endpoints on differently
    # filtered populations cannot establish the comparison.
    slide = next(part for key, _, part in section_texts(html) if key == "p-two-models")
    finding = re.search(r'<p class="p-found">(.*?)</p>', slide, re.S)
    claim = " ".join(finding[1].split()) if finding else ""
    ranges = [f"x.primer_depth.overlap.shown.{measure}_{end}"
              for measure in ("matched", "same_piece", "in_place") for end in ("min", "max")]
    add("page_numbers", "depth.overlap.populations",
        FACT.findall(claim) == ["x.primer_depth.overlap.sets_shown", *ranges]
        and "sets of documents without a mark" in claim
        and all(r["matched"] > max(r["same_piece"]["mean"], r["random"]["mean"]) for r in shown),
        f"site/content/primer.html:188–194. All six endpoints are calculated on "
        f"the same {len(shown)} unflagged document sets: {', '.join(r['set'] for r in shown)}. "
        "For every set, matched overlap exceeds both shuffled means.")
    add("page_numbers", "depth.overlap.fixed_interpretation",
        "expected to leave" in claim and "a random occurrence of the same word piece" in claim,
        "site/content/primer.html:191. Within-ID permutations include each token's original occurrence. "
        "A group of size m contributes m × (1/m) = 1 expected fixed point. "
        f"For d08 the expected fixed fraction is {lead['in_place']:.3%}.")
    for i, line in enumerate(js.splitlines(), 1):
        if "pct(" in line and ".in_place)" in line:
            add("page_numbers", f"depth.js.expected_fixed.{i}",
                "expect" in line.lower() or "on average" in line.lower(),
                f"site/js/primer/depth.js:{i}: name the theoretical expectation. d08 expectation {lead['in_place']:.3%}; "
                f"observed mean over the actual 20 draws {observed['d08']:.3%}.")
    add("figure_data", "depth.selection_conventions", True,
        "site/xsite/gen_primer_depth.py:32–50 selects d08, t*, Pythia axes 1–2, a 16-mode fit, layer 16, "
        "stills 0/4/8/12/16, and c01 position 1297 after looking at renders. These are illustrative choices. "
        "Lines 188–190 share one signed-int16 scale across both models, then bound each axis by its decoded extrema. "
        "Line 210 uses 14 opening tokens; lines 224–229 take six tokens either side of a one-based position. "
        "site/js/primer/depth.js:56–60 linearly interpolates between measured layers; lines 113–115 scale axes "
        "independently in screen pixels. The Primer assigns colours by subset; depth.js:74–77 acknowledges the "
        "difference from the Depth tab's order.")
    add("figure_data", "depth.overlap_label_scope", True,
        "site/xsite/gen_primer_depth.py:43 and :303 differ: unmapped natural subsets receive the generic label "
        "'natural' in overlap.json, including FreeLaw, ArXiv, HackerNews, StackExchange and Wikipedia (en). "
        "site/js/primer/depth.js:419 displays kinds only in the one- and two-text rows, which have mapped labels. "
        "Lines 415–416 draw 11 sets including the flagged and synthetic rows; overlap.sets_shown = 9 at "
        "site/xsite/gen_primer_depth.py:340–341 counts the unflagged document sets, a narrower population.")


def _hk_equal(add, group, name, actual, expected, source):
    """JSON type, shape, key set and every leaf. Keep long token/coordinate arrays out of the report."""
    differences = []

    def visit(got, want, path):
        if type(got) is not type(want):
            differences.append(f"{path}: expected {type(want).__name__}, got {type(got).__name__}")
        elif isinstance(want, dict):
            if set(got) != set(want):
                differences.append(f"{path}: keys differ {sorted(set(got) ^ set(want))}")
            for key in got.keys() & want.keys():
                visit(got[key], want[key], f"{path}.{key}")
        elif isinstance(want, list):
            if len(got) != len(want):
                differences.append(f"{path}: {len(got)} versus {len(want)} elements")
            for i, (g, w) in enumerate(zip(got, want)):
                visit(g, w, f"{path}[{i}]")
        elif got != want:
            differences.append(f"{path}: {got!r} versus expected {want!r}")

    visit(actual, expected, name)
    add(group, name, not differences, source + (
        f"; {len(differences)} differences: " + "; ".join(differences[:5]) if differences else "; exact match"))


def _hk_pct(value):
    return format(value * 100, ".1f" if value < .1 else ".0f") + "%"


def hankel_checks(a, add):
    """Independent extraction on balanced rows, with pre-pack analysis checks when available."""

    meta = read_json(a.hankel / "meta.json")
    failed_sources = [name for name, spec in meta["files"].items()
                      if not (a.hankel / name).is_file() or sha(a.hankel / name) != spec["sha256"]]
    add("figure_data", "hk.pack_sources", not failed_sources,
        f"Every input listed by Hankel meta.json checked against its SHA-256; mismatches {failed_sources}.")
    charts = read_json(a.hankel / "charts.json")
    units = {u["key"]: u for u in meta["units"]}
    # These are the design parameters, not numbers picked from a Primer output.
    # SPEC_HANKEL §§3, 9. Failed Mamba twin is deliberately absent.
    architecture = {"pythia": ("Pythia-160m", 12, 768), "olmo": ("OLMo-1B", 16, 2048),
                    "mamba": ("Mamba-130m", 24, 768)}
    docs, cuts = range(24), range(8, 513, 8)
    rows = [(doc, cut) for doc in docs for cut in cuts]
    n = len(rows)
    probes = 2 * 64
    doc_indices = [d for d, _ in rows]
    cut_indices = [t for _, t in rows]
    row_data = {"documents": doc_indices, "cuts": cut_indices}
    _hk_equal(add, "figure_data", "hk.balanced_design", meta["rows"], row_data, "SPEC_HANKEL §3 full design and ordering")
    release = Path(meta["source_dir"])
    results = None
    if (release / "results.json").is_file():
        results = read_json(release / "results.json")["units"]
        for path in ["results.json", "pythia_trained.npz", "pythia_init.npz"]:
            add("figure_data", "hk.release." + path, sha(release / path) == meta["sources"][path],
                "Analysis input bound by pack meta.json sources.")
    add("figure_data", "hk.presentation_conventions", True,
        "site/xsite/gen_primer_hk.py:23–39 selects Pythia block 6, average origin, leading two modes, and scales each to 32767. "
        "The formatter called two significant figures actually shows one decimal below 10% and whole percentages above. "
        "Lines 75–77 use 0.002 relative tolerance for the squared norms and 0.001 times maximum column norm for centering; "
        "the checks here instead use the quantization step. exp1/hankel_analyze.py:177 orients eigenvectors by column sum; "
        "a centered mode has zero sum in exact arithmetic. Absolute sign and cross-panel direction are arbitrary. "
        "site/js/primer/hk.js:41,49,75 selects document zero and scales the two panels separately.")
    # Stage A stores the same frozen documents with more ordinary tokens. Read its own index.
    stage_site = a.data / "site"
    stage = read_json(stage_site / "manifest.json")
    stage_rows = {item["id"]: item for item in stage["texts"] if item["kind"] == "pool"}
    displayed_docs = []
    for doc in docs:
        path = stage_site / stage["data_directory"] / stage_rows[doc]["text_file"]
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            record = json.load(stream)
        displayed_docs.append({"subset": record["subset"], "tokens": record["token_strings"][:max(cuts)]})

    models = []
    panels = []
    facts = {}
    shared = {f"model.{k}": v[0] for k, v in architecture.items()}
    shared.update(documents=len(docs), rows=n, probes=probes)
    chosen_tracks = {}
    page_source = (a.site / "content/primer.html").read_text()
    slides = {key: " ".join(part.split()) for key, _, part in section_texts(page_source)}
    js_source = (a.site / "js/primer/hk.js").read_text()
    # Reconstruction of the full-run design (SPEC_HANKEL §3). The published run
    # manifests retain the actual donor positions separately from the response table.
    design_rng = np.random.default_rng(20261129)
    donors = []
    for first in (24, 28):
        eligible = [(d, t) for d in range(first, first + 4) for t in range(16, 513)]
        donors.extend(eligible[i] for i in design_rng.choice(len(eligible), 64, replace=False))
    manifest_root = release.parent / "full"
    manifests = meta["run_checks"]["manifests"]
    add("figure_data", "hk.prefix_probe_manifest_inventory", manifests.keys() == units.keys(),
        f"Expected a signed run manifest for every measured unit: {sorted(units)}; found {sorted(manifests)}.")
    for key in units:
        path = manifest_root / key / "manifest.json"
        if not path.is_file():
            add("figure_data", "hk.prefix_probe_design." + key, False,
                f"Missing {path}; cannot verify which prefix and donor positions were used.")
            continue
        plan = read_json(path)["plan"]
        balanced = [tuple(row) for row, keep in zip(plan["rows"], plan["balanced"], strict=True) if keep]
        add("figure_data", "hk.prefix_probe_design." + key,
            sha(path) == manifests.get(key) and balanced == rows and list(map(tuple, plan["probes"])) == donors,
            "Replayed the seeded donor selection; all 128 (document, cut) pairs are the same across "
            "the recorded units, with disjoint row/probe documents, 24/8. The model supplies its own activations.")
    table = charts["spectra_table"]
    count_column = next(i for i, c in enumerate(table["columns"]) if c.get("sub") == "average origin" and c["label"] == "modes for 90%")
    count_lookup = {(row["cells"][0]["text"], int(row["cells"][1]["text"].split()[0])):
                    int(row["cells"][count_column]["text"].replace(",", "")) for row in table["rows"]}
    shares = {panel["title"]: {s["name"]: s["values"] for s in panel["series"]} for panel in charts["m7_document"]["panels"]}
    for cp in ("pythia", "olmo"):
        model, blocks_n, width = architecture[cp]
        blocks = [0, blocks_n // 4, blocks_n // 2, 3 * blocks_n // 4, blocks_n - 1]
        counts, document_shares = {}, {}
        for weight, key in [("trained", cp + "_trained"), ("random", cp + "_init")]:
            unit = units[key]
            label = model + (", random weights" if weight == "random" else "")
            count_values = [count_lookup[label, b] for b in blocks]
            ds = shares[model]["answer table, " + ("random weights" if weight == "random" else "trained")]
            if results is not None:
                raw = results[key]
                count_values = []
                ds = []
                for i, b in enumerate(blocks):
                    block = raw["blocks"][str(b)]
                    spec = block["D_dot|average"]
                    # The release saves 64 singular values and the full trace. Compute each crossing
                    # within this range. For censored crossings only the full-run summary is available.
                    eig = (np.asarray(spec["relative_singular_values"]) * spec["largest_singular_value"]) ** 2
                    crossings = np.flatnonzero(np.cumsum(eig) >= .9 * spec["trace"])
                    rank = int(crossings[0]) + 1 if len(crossings) else spec["modes_90"]
                    share = block["M7_group_shares"]["D_dot"]["document"]["share"]
                    add("figure_data", f"hk.analysis.{key}.{b}",
                        rank == spec["modes_90"] == count_lookup[label, b] and
                        (len(crossings) > 0 or rank > len(eig)) and
                        share == shares[model]["answer table, " + ("random weights" if weight == "random" else "trained")][i],
                        (f"90% crossing {rank} from first {len(eig)} eigenvalues" if len(crossings) else
                         f"90% crossing above saved {len(eig)} eigenvalues; full-run analysis reports {rank}") +
                        f"; M7 between-document share {share:.9g} from full-run analysis; checked against pack.")
                    count_values.append(rank)
                    ds.append(share)
            counts[weight], document_shares[weight] = count_values, ds
            if cp == "olmo":
                shared[f"m1r.first.olmo.{weight}"] = count_values[0]
            text_key = f"n90.{cp}.{weight}."
            for k, value in zip(("first", "last", "min", "max"),
                                (count_values[0], count_values[-1], min(count_values), max(count_values))):
                facts[text_key + k] = f"{value:,}"
            if cp != "pythia":
                continue
            block = blocks_n // 2
            j, o = unit["blocks"].index(block), meta["origins"].index("average")
            mode = meta["mode_table"][f"{key}/{block}/average"]
            shape = (len(unit["blocks"]), len(meta["origins"]), n, meta["modes"])
            packed = np.memmap(a.hankel / unit["file"], mode="r", dtype="<i2", shape=shape)
            codes = np.array(packed[j, o, :, :2], dtype=int)
            del packed
            steps = np.array(unit["scales"][j][o][:2])
            # No second rounding is required: these columns already reach signed 32767.
            add("figure_data", "hk.quantizer." + key, bool(np.all(np.abs(codes).max(axis=0) == 32767)),
                "Symmetric signed quantizer, one scale per mode; expect original packed integer codes exactly.")
            pair = mode["share"][:2]
            lam = np.asarray(mode["lam"][:3])
            if results is not None:
                trace = results[key]["blocks"][str(block)]["D_dot|average"]["trace"]
                with np.load(release / (key + ".npz"), allow_pickle=False) as basis:
                    lam = basis[f"{block}/D_dot|average/lam"][:3]
                    eigenvectors = basis[f"{block}/D_dot|average/U"][:, :2]
                floating = eigenvectors * np.sqrt(lam[:2])
                # Compare up to a column sign (arbitrary for a centered eigenvector). Then
                # require the Primer to preserve exactly the published pack's orientation.
                decoded = codes * steps
                sign = np.sign((floating * decoded).sum(axis=0))
                floating *= sign
                max_error = np.max(np.abs(floating - decoded), axis=0)
                bound = steps / 2 + np.finfo(np.float32).eps * np.abs(floating).max(axis=0)
                add("figure_data", "hk.prequantization." + key, bool(np.all(max_error <= bound)),
                    f"Against U sqrt(lambda), per-axis max errors {max_error.tolist()}, bounds {bound.tolist()}: "
                    "half one int16 step plus one float32 relative rounding allowance before encoding.")
                pair = [float(v / trace) for v in lam[:2]]
            flags = []
            for i in range(2):
                neighbours = ([i - 1] if i else []) + [i]
                near = any(lam[k] < (1.05 ** 2) * lam[k + 1] for k in neighbours)
                flags.append("null" if lam[i] < lam[0] * 1e-10 else ("tie" if near else None))
            # Average origin: rounding each originally centered coordinate by half a code
            # bounds the mean too, with float32 error more than covered by a single extra ulp.
            add("figure_data", "hk.center." + key,
                bool(np.all(np.abs(codes.mean(axis=0)) < .5 + np.finfo(np.float32).eps * 32767)),
                "Average-origin columns must have zero mean within the input quantization error.")
            panels.append(dict(key=weight, name=model, weights=("trained" if weight == "trained" else "random weights"),
                               block=block, n_blocks=blocks_n, width=width, share=pair, flag=flags,
                               modes_90=count_values[j], scale=steps.tolist(), xy=codes.ravel().tolist()))
            for k, v in zip(("m1", "m2", "m12"), [*pair, sum(pair)]):
                facts[f"prefixes.{weight}.{k}"] = _hk_pct(v)
            facts[f"prefixes.{weight}.modes_90"] = f"{count_values[j]:,}"
            cloud = (codes * steps).reshape(len(docs), len(cuts), 2)
            # Normalise trail length across the independently fit panels, as the renderer does.
            chosen_tracks[weight] = np.linalg.norm(np.diff(cloud, axis=1), axis=2).sum(axis=1) / np.linalg.norm(np.ptp(cloud.reshape(-1, 2), axis=0))

        models.append(dict(key=cp, name=model, blocks=blocks, n_blocks=blocks_n, n90=counts, docshare=document_shares))
        facts[f"n90.{cp}.blocks"] = ", ".join(map(str, blocks))

    ceiling, null = n - 1, (len(docs) - 1) / (n - 1)
    c_name, c_blocks, _ = architecture["pythia"]
    for key, value in dict(model=c_name, block=c_blocks // 2, last_block=c_blocks - 1, n=f"{n:,}",
                           documents=len(docs), lengths=len(cuts), shortest=min(cuts), longest=max(cuts),
                           tail=meta["tail"], probes=probes).items():
        facts["prefixes." + key] = str(value)
    excluded = [architecture[e["checkpoint"]][0] for e in meta["excluded_units"] if e["weights"] == "init" and e["failed"]]
    facts.update({"n90.ceiling": f"{ceiling:,}", "n90.left_out": " and ".join(excluded), "n90.unstructured": _hk_pct(null)})
    actual_facts = read_json(a.build / "assets/x/primer_hk.facts.json")
    add("facts", "hk.record_keys", facts.keys() == actual_facts.keys(),
        "Every Primer HK record; differing keys: " + str(sorted(facts.keys() ^ actual_facts.keys())))
    for key, value in facts.items():
        _hk_equal(add, "facts", "hk." + key, actual_facts.get(key), {"text": value},
                  "Full balanced design, paired spectra, centered middle-block Pythia modes, pack/source metadata. "
                  "Percentages use 0.1 percentage point below 10%, whole points otherwise.")
    fig = a.build / "assets/primer/hk"
    prefix_data = read_json(fig / "prefixes.json")
    expected_prefix = dict(origin="average", rows=row_data, probes=probes, tail=meta["tail"], documents=displayed_docs, panels=panels)
    _hk_equal(add, "figure_data", "hk.prefixes", prefix_data, expected_prefix,
              "Every coordinate integer, scale, flag, label, row ID, cut, document subset and token; "
              "Stage A frozen texts, HK packed coordinates, SPEC_HANKEL §§3/5 and source eigenvalues.")
    expected_n90 = dict(origin="average", ticks=["first", "¼", "½", "¾", "last"], depth_words=meta["depth_words"],
                        ceiling=ceiling, rows=n, unstructured=null, models=models, left_out=excluded)
    _hk_equal(add, "figure_data", "hk.n90", read_json(fig / "n90.json"), expected_n90,
              "All four paired series on average-origin D_dot, blocks, labels, excluded unit, analytic rank upper "
              "bound and reference (documents-1)/(prefixes-1). M7 uses the full kernel, not the displayed axes.")

    olmo = units["olmo_trained"]
    same_olmo = stage["model_metadata"]["olmo"]
    block = 8
    add("page_numbers", "hk.page.block_numbering",
        (olmo["model_id"], olmo["revision"]) == (same_olmo["id"], same_olmo["revision"]) and
        olmo["blocks"][2] == block and block in stage["viewer_sites"] and
        "block 8 reads layer 8 and is its ninth block" in slides["p-probes"],
        "Same OLMo checkpoint and revision in Stage A and H1. exp1/extract.py:115–118 numbers the "
        "embedding 0 and block outputs from 1; exp1/hankel.py:73–79 takes the pre-hook on layers[b]. "
        "Zero-based block 8 is the ninth block and reads residual layer 8.")
    prefix_slide = slides["p-prefixes"]
    add("page_numbers", "hk.page.two_mode_shares",
        "they hold {{fact:x.primer_hk.prefixes.random.m12}} of the variation with random weights, "
        "{{fact:x.primer_hk.prefixes.trained.m12}} with trained" in prefix_slide and
        all(actual_facts.get(k, {}).get("text") == facts[k] for k in
            ("prefixes.random.m12", "prefixes.trained.m12")),
        "Pythia-160m, block 6, average origin, (lambda1 + lambda2)/full trace. Random "
        f"{facts['prefixes.random.m12']}, trained {facts['prefixes.trained.m12']}.")
    add("page_numbers", "hk.page.more_modes_after_first",
        all(t > r for m in models for t, r in zip(m["n90"]["trained"][1:], m["n90"]["random"][1:])),
        "Paired, not pooled: the trained 90% trace crossing is larger in every measured block after "
        "block 0 of both checkpoints that have a valid random twin.")
    for weight, scope in [("trained", "m7.matched"), ("random", "m7r")]:
        after = [v for m in models for v in m["n90"][weight][1:]]
        docshares = [v for m in models for v in m["docshare"][weight]]
        for values, prefix in [(after, f"m1r.after_first.{weight}"), (docshares, f"{scope}.document.D_dot")]:
            for stat, value in [("min", min(values)), ("max", max(values)), ("n", len(values))]:
                shared[prefix + "." + stat] = value
    visible = set(re.findall(r"\{\{fact:x\.hk\.([^{}]+)\}\}", page_source))
    site_facts = read_json(a.build / "assets/x/hk.facts.json")
    for key in sorted(visible):
        source_record = site_facts.get(key, {})
        if key not in shared:
            add("page_numbers", "hk.page." + key, False, "New x.hk page fact lacks an independent quantity/scope check.")
            continue
        value = shared[key]
        display = _hk_pct(value) if isinstance(value, float) else format(value, ",") if isinstance(value, int) else value
        # The upstream pack records minima/maxima of integer-valued ranges as JSON floats.
        # Value and units matter here; permit 32 and 32.0, never booleans, fractions or strings.
        reported = source_record.get("value")
        if type(value) is int and type(reported) is float and reported.is_integer():
            reported = int(reported)
        _hk_equal(add, "page_numbers", "hk.page." + key, [reported, source_record.get("text")],
                  [value, display], "Independent value and formatted text, spectral ranges after the first recorded "
                  "block; document-share ranges over ALL paired blocks; full-run population/architecture otherwise.")
    if "short, smooth trail" in page_source:
        _random, _trained = chosen_tracks["random"], chosen_tracks["trained"]
        add("page_numbers", "hk.page.projected_trail", bool(np.all(_random < _trained)),
            "Projected lengths in units of each panel's bounding-box diagonal; doc 0 random/trained "
            f"{_random[0]:.3f}/{_trained[0]:.3f}; same ordering for every document. Descriptive in two displayed axes only.")
    add("page_numbers", "hk.scope.finite_bank",
        len(donors) == probes and "alike to the sampled next inputs" in slides["p-probes"] and
        "{{fact:x.hk.probes}} sampled next inputs, one step ahead" in slides["p-probes"],
        "site/content/primer.html:281–282,301. Only the imposed bank of 128 one-step probes was measured.")
    donor_docs = {d for d, _ in donors}
    add("page_numbers", "hk.scope.row_document_scope",
        donor_docs == set(stage_rows) - set(docs) and donor_docs.isdisjoint(docs) and
        "{{fact:x.hk.documents}} of them supply the prefixes and the rest the test inputs" in slides["p-tabs"],
        f"site/content/primer.html:376–378. {len(docs)} prefix documents, {len(donor_docs)} other "
        "documents supplying the probes, verified against Stage A's complete pool and the full-run design.")
    add("page_numbers", "hk.scope.rank_ceiling",
        'rank ceiling: ${D.ceiling.toLocaleString("en")} modes in total (prefixes − 1)' in js_source and
        all(max(series) <= (9 * ceiling + 9) // 10 for m in models for series in m["n90"].values()),
        f"site/js/primer/hk.js:273. {ceiling:,} is the centered rank upper bound. The label now "
        f"distinguishes it from n90, which can be at most {(9 * ceiling + 9) // 10:,}.")
    add("page_numbers", "hk.scope.realization_theorem",
        "For a finite-dimensional linear time-invariant system, the Hankel matrix of its delayed impulse responses"
        in slides["p-probes"] and "measure how these answers vary, not a minimal state's size" in slides["p-probes"],
        "site/content/primer.html:296–302. The system's Hankel matrix has blocks C A^(i+j) B, i,j >= 0. "
        "It factors into observability and reachability matrices and has the minimal realization's dimension "
        "as its rank. Direct feedthrough is excluded. The sampled one-step response table has a separate interpretation.")
    add("page_numbers", "hk.scope.prefix_identity_across_blocks",
        "the same prefix can be found at every block, but each block has its own axes" in prefix_slide,
        "site/content/primer.html:319–320. The same document/cut identifies a row at every block. "
        "site/js/hankel.js:118 changes blocks and :241–243 rings the same hovered row. Each block supplies its own axes.")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("build", type=Path, help="finished independent build, with the Primer included")
    for key in ("data", "depth", "depth-release", "procrustes", "hankel", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--site", type=Path, default=Path(__file__).resolve().parents[1] / "site")
    a = cli.parse_args()
    for key, path in vars(a).items():
        setattr(a, key, path.resolve())
    a.out.mkdir(parents=True, exist_ok=True)
    checks = []
    observations = []
    note_names = {"depth.fixed_share_definition", "depth.selection_conventions", "depth.overlap_label_scope",
                  "depth.rest_selection", "hk.presentation_conventions"}

    def add(group, name, passed, detail):
        if name in note_names and passed:
            observations.append(dict(name=name, detail=str(detail)))
        else:
            checks.append(dict(name=name, group=group, passed=bool(passed), detail=str(detail)))

    def run(group, task):
        try:
            task(a, add)
        except Exception as exc:
            add(group, task.__name__ + ".incomplete", False, f"{type(exc).__name__}: {exc}. Remaining checks in this section were not performed.")

    def checked_hash(path, group):
        try:
            return sha(path)
        except OSError as exc:
            add(group, "unreadable." + str(path), False, str(exc))
            return None

    def identity():
        assets = walk_files(a.build / "assets/primer")
        files = {p.relative_to(a.build).as_posix(): checked_hash(p, "figure_data")
                 for p in assets + [a.build / "assets/x" / f"primer_{s}.facts.json" for s in STUDIES]}
        presentation = {name: checked_hash(a.site / name, "page_numbers") for name in PRESENTATION}
        sources = {name: checked_hash(path, "figure_data") for name, path in (
            ("depth_meta_sha256", a.depth / "meta.json"), ("fit_meta_sha256", a.procrustes / "meta.json"),
            ("hankel_meta_sha256", a.hankel / "meta.json"), ("stage_a_audit_sha256", a.data / "audit_a/report.json"))}
        shared = {name: checked_hash(a.build / "assets/x" / name, "page_numbers") for name in SHARED_FACT_FILES}
        return files, hash_text(json.dumps(presentation, sort_keys=True)), sources, hash_text(json.dumps(shared, sort_keys=True))

    files, pres, sources, shared_hash = identity()
    expected = {f"assets/x/primer_{s}.facts.json" for s in STUDIES} | {
        "assets/primer/" + p for p in ["census/census.json", "depth/set.json", "depth/overlap.json", "depth/xy.bin",
                                       "hk/n90.json", "hk/prefixes.json", "toys.json", "tabs/tabs.json"]} | {
        f"assets/primer/tabs/{tab}-{theme}.webp" for tab in ("depth", "viewer", "layers") for theme in ("light", "dark")}
    marker = "assets/primer/.gitkeep"
    if marker in files and files[marker] == hash_text(""):
        expected.add(marker)  # optional empty, checked-in directory marker still bound by the inventory
    add("figure_data", "inventory.scope", files.keys() == expected and all(files.values()),
        f"Expected {len(expected)} audited files, missing {sorted(expected - files.keys())}, extra {sorted(files.keys() - expected)}.")
    for group, task in [("facts", census_checks), ("facts", depth_checks), ("facts", hankel_checks),
                        ("page_numbers", review_page), ("page_numbers", tab_checks),
                        ("page_numbers", toy_checks), ("static", static_checks)]:
        run(group, task)
    add("figure_data", "inventory.stable", identity() == (files, pres, sources, shared_hash),
        "Rehashed the assets, presentation and source identities after running all checks.")
    counts = {group: dict(passed=sum(c["passed"] for c in checks if c["group"] == group),
                          total=sum(c["group"] == group for c in checks)) for group in ("facts", "figure_data", "page_numbers", "static")}
    ok = all(c["passed"] for c in checks) and all(v["total"] for v in counts.values())
    report = dict(audit="primer", passed=bool(ok), checks=checks, counts=counts, sources=sources,
                  observations=observations, shared_facts_sha256=shared_hash,
                  limits=[
                      "Stage A release retains the top eight neighbour identities and counts over 64; original activations and full distance rows were not rerun.",
                      "The local Hankel analysis releases 64 relative singular values and the full trace. Crossings beyond the saved spectrum and full-kernel document shares are verified against the recorded release measurements, not recomputed from raw responses.",
                      "The screenshot files are verified against the six static exports. Their control states and numeric labels were independently checked. The original capture pixels cannot be derived from the arrays.",
                      "The citation metadata was checked against the supplied project citation sheet offline. The bibliography was not independently retrieved.",
                  ],
                  presentation_sha256=pres, inventory=dict(algorithm="sha256", count=len(files), files=files,
                  digest=hash_text(json.dumps(files, sort_keys=True, separators=(",", ":"), ensure_ascii=True))))
    with tempfile.NamedTemporaryFile(mode="w", dir=a.out, delete=False, encoding="utf8") as tmp:
        json.dump(report, tmp, indent=2, ensure_ascii=False, allow_nan=False)
        tmp.write("\n")
    Path(tmp.name).replace(a.out / "report.json")
    print("PASS" if ok else "FAIL", counts, a.out / "report.json")
    for c in checks:
        if not c["passed"]:
            print(c["group"], c["name"], c["detail"].splitlines()[0][:300])
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
