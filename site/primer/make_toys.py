"""Toy examples for the Primer tab's diagrams (js/primer/diagrams.js). Run by hand; the build only copies the output.

    uv run --with numpy --with scipy python site/primer/make_toys.py      # writes site/assets/primer/toys.json

Three toys. None of them is data from a language model, and the figures say so.

strip   81 points on a strip bent into a horseshoe, with the project's own within-layer recipe
        (exp1/depth_dm.py: unit_vectors, radius_kernel; exp1/spacetime.py: site_eigs): cosine distance between unit
        vectors, a link if either point is within the other's k-th-nearest distance (ties kept, a tiny background
        weight elsewhere), symmetric Sinkhorn balancing to a doubly stochastic P, lazy walk M = (I + P) / 2, and the
        eigenvectors of I - M at its two smallest non-zero eigenvalues. Two things differ from the Depth study and
        are stated under the figure: k is 6, not 15 (81 points, not thousands), and the "activations" are 3-D unit
        vectors: the flat drawing (x, y) is lifted to (x, y, LIFT) / norm, a patch of a sphere, so that cosine
        distance orders pairs almost as the drawing's straight-line distance does.
stack   10 points at three "layers" (the points drift between layers), each layer's links by the same rule with
        k = 3. Only the links are used: the diagram shows which links belong to which term of the joint operator.
probe   Made-up answers R[p, a] in R^4 for 8 prefixes (2 documents x 4 lengths) and 6 probes, and from them exactly
        the Layer states construction: delta = R - mean over prefixes, K[p, q] = mean over probes of
        delta[p, a] . delta[q, a], K = U diag(lam) U^T, coordinates U sqrt(lam).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "exp1"))
import depth_dm as dm  # noqa: E402
import spacetime as st  # noqa: E402

LIFT = 4.0          # height of the drawing plane above the sphere's centre, in drawing units
K_STRIP = 6
K_STACK = 3


def rnd(a, nd=4):
    return np.round(np.asarray(a, float), nd).tolist()


def lift(xy: np.ndarray) -> np.ndarray:
    """Flat drawing coordinates -> unit vectors on a patch of a sphere (no mean removed, as in the study)."""
    return dm.unit_vectors(np.column_stack([xy, np.full(len(xy), LIFT)]))


def links(xy: np.ndarray, k: int):
    """The study's radius-union walk on the lifted points: (P, hard links as index pairs i < j)."""
    x = lift(xy)
    ker = dm.radius_kernel(x, k=k)
    d, rk = dm.canonical_distances(x, k=k)
    hard = d <= rk[:, None]
    hard |= hard.T
    np.fill_diagonal(hard, False)
    i, j = np.nonzero(np.triu(hard))
    return ker, np.column_stack([i, j])


# ---------------------------------------------------------------------------------------------------- strip
def strip(seed: int = 7, cols: int = 27, rows: int = 3, width: float = 0.46, turn: float = 318.0):
    """A strip of length ~5 and width 0.46 bent round a circle of radius 1, leaving a gap between its two ends."""
    rng = np.random.default_rng(seed)
    n = cols * rows
    u = (np.repeat(np.arange(cols), rows) + rng.uniform(.18, .82, n)) / cols          # along the strip, 0..1
    v = (np.tile(np.arange(rows), cols) + rng.uniform(.2, .8, n)) / rows - .5         # across it, -.5..+.5
    order = np.argsort(u)
    u, v = u[order], v[order]
    th = np.deg2rad(90 + (360 - turn) / 2 + turn * u)                                 # the gap is at the top
    r = 1 + width * v
    xy = np.column_stack([r * np.cos(th), r * np.sin(th)])

    ker, edges = links(xy, K_STRIP)
    p = ker["P"]
    lam, vec = st.site_eigs(((np.eye(n) + p) / 2)[None])                              # eigenpairs of M, descending
    lam, vec = lam[0], vec[0]
    assert abs(lam[0] - 1) < 1e-9 and np.ptp(vec[:, 0]) < 1e-6, "the first eigenvector of M should be constant"
    phi = vec[:, 1:3] * np.sqrt(n)                                                    # unit root-mean-square
    if phi[u > .8, 0].mean() < 0:                                                     # sign is arbitrary: fix it
        phi[:, 0] *= -1
    if phi[(u < .15) | (u > .85), 1].mean() < 0:
        phi[:, 1] *= -1
    # how well cosine distance on the lifted points follows the drawing: rank agreement of each point's 6 nearest
    x = lift(xy)
    flat = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1)); np.fill_diagonal(flat, np.inf)
    cosd = 1 - x @ x.T; np.fill_diagonal(cosd, np.inf)
    same = np.mean([len(set(np.argsort(flat[i])[:K_STRIP]) & set(np.argsort(cosd[i])[:K_STRIP])) for i in range(n)])
    ends = float(np.hypot(*(xy[u < .04].mean(0) - xy[u > .96].mean(0))))
    deg = np.bincount(edges.ravel(), minlength=n)
    return dict(n=n, k=K_STRIP, lift=LIFT, xy=rnd(xy / 1.3, 4), u=rnd(u, 4), edges=edges.tolist(),
                phi=rnd(phi.T, 4), eig=rnd(1 - lam[1:3], 5), eig3=round(float(1 - lam[3]), 5),
                degMedian=float(np.median(deg)), degMax=int(deg.max()), sinkhornErr=float(ker["err"]),
                nnSameAsFlat=round(float(same), 2), endGap=round(ends, 3), kthRadiusFlat=round(float(np.median(
                    np.sort(flat, 1)[:, K_STRIP - 1])), 3))


# ---------------------------------------------------------------------------------------------------- stack
def stack(seed: int = 4, n: int = 10):
    """The same n points at three layers: two loose groups that pull apart, so some links change between layers."""
    rng = np.random.default_rng(seed)
    side = np.where(np.arange(n) < n // 2, -1.0, 1.0)
    best: tuple[float, np.ndarray] | None = None
    for _ in range(400):                                   # rejection: keep points apart so the drawing is legible
        z = rng.uniform(-1, 1, (n, 2)) * [0.95, 0.8]
        d = np.sqrt(((z[:, None] - z[None]) ** 2).sum(-1)); np.fill_diagonal(d, np.inf)
        if best is None or d.min() > best[0]:
            best = (d.min(), z)
    assert best is not None
    z = best[1]
    layers, edges = [], []
    for s in (0.0, 0.5, 1.0):
        x = z * [1 - 0.35 * s, 1.0] + np.column_stack([0.45 * s * side, 0.12 * s * side * z[:, 0]])
        x = x + 0.05 * s * rng.standard_normal((n, 2))
        x = x / np.abs(x).max(0)                           # fill the plane it is drawn on (only the links are used)
        _, e = links(x, K_STACK)
        layers.append(x); edges.append(e.tolist())
    kept = len(set(map(tuple, edges[0])) & set(map(tuple, edges[2])))
    return dict(n=n, k=K_STACK, xy=rnd(layers, 3), edges=edges, linksKeptFirstToLast=kept,
                links=[len(e) for e in edges])


# ---------------------------------------------------------------------------------------------------- probe
def probe(seed: int = 11, docs: int = 2, lengths: int = 4, probes: int = 6, d: int = 4):
    """Made-up answers with a document effect, a prefix-length effect that depends on the probe, and noise."""
    rng = np.random.default_rng(seed)
    doc = np.repeat(np.arange(docs), lengths)
    length = np.tile(np.arange(lengths), docs)
    base = rng.standard_normal((probes, d))                               # what every prefix answers to probe a
    doc_dir = rng.standard_normal((docs, d)) * 1.5
    len_dir = rng.standard_normal((probes, d)) * 0.55                     # the length effect differs by probe
    r = (base[None] + doc_dir[doc][:, None] + (length[:, None, None] - (lengths - 1) / 2) * len_dir[None]
         + 0.25 * rng.standard_normal((docs * lengths, probes, d)))
    delta = r - r.mean(0, keepdims=True)                                  # minus the average prefix, probe by probe
    k = np.einsum("pad,qad->pq", delta, delta) / probes
    lam, u = np.linalg.eigh(k)
    lam, u = lam[::-1], u[:, ::-1]
    lam = np.clip(lam, 0, None)
    coords = u[:, :2] * np.sqrt(lam[:2])
    for c in range(2):                                                    # sign is arbitrary: fix it
        if coords[0, c] < 0:
            coords[:, c] *= -1
    assert np.allclose(k, (u * lam) @ u.T, atol=1e-9)
    return dict(docs=docs, lengths=lengths, probes=probes, d=d, doc=doc.tolist(), length=length.tolist(),
                delta=rnd(delta, 3), K=rnd(k, 4), coords=rnd(coords, 4), lam=rnd(lam, 4),
                share=rnd(lam[:2] / lam.sum(), 3))


def main():
    out = dict(strip=strip(), stack=stack(), probe=probe())
    dst = ROOT / "site" / "assets" / "primer" / "toys.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, separators=(",", ":")))
    s, k, p = out["strip"], out["stack"], out["probe"]
    print(f"{dst}  {dst.stat().st_size / 1e3:.1f} kB")
    print(f"strip: n {s['n']}, {len(s['edges'])} links, degree median {s['degMedian']} max {s['degMax']}, "
          f"eig {s['eig']} next {s['eig3']}, 6-NN shared with flat distance {s['nnSameAsFlat']} of {K_STRIP}, "
          f"end gap {s['endGap']} vs k-th radius {s['kthRadiusFlat']}, Sinkhorn err {s['sinkhornErr']:.1e}")
    print(f"stack: links per layer {k['links']}, kept first to last {k['linksKeptFirstToLast']}")
    print(f"probe: shares of modes 1, 2: {p['share']}")


if __name__ == "__main__":
    main()
