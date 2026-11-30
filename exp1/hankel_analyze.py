"""Measures M1 to M7 of SPEC_HANKEL.md from the saved Gram matrices (numpy only; one block in memory at a time).

  python hankel_analyze.py unit <fetched unit dir> <out dir>     # writes <out>/<unit>.json and <unit>.npz
  python hankel_analyze.py cross <out dir>                       # writes <out>/results.json, embeddings.npz
  python hankel_analyze.py kernels <fetched unit dir> <kernel dir>   # keeps each block's balanced kernels
  python hankel_analyze.py whole <kernel dir> <out dir>          # M8: writes <out>/whole_kernel.json

A unit dir holds manifest.json and blockNN.npz. `unit` can be run and the fetched Grams deleted before the next.
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np

RANKS = (4, 8, 16)
KERNELS = ('D_dot', 'W_dot', 'R_dot', 'D_eq', 'D_cos', 'D_mean')  # pooled over the two probe banks
VIEWS = ('out', 'write')
CROSS = ('D_dot', 'out')  # kernels compared between checkpoints
OFFSETS = (0, 1, 2, 4, 8, 16, 32, 64, 128)
WIDTH = dict(pythia=768, mamba=768, olmo=2048)
EMBED = 16
TOP = max(RANKS) + 1


def centre(K):
    """The same kernel with the origin moved to the average row (distances between rows unchanged)."""
    return K - K.mean(0, keepdims=True) - K.mean(1, keepdims=True) + K.mean()


def eig(K, vectors=True):
    K = (K + K.T) / 2
    if not vectors:
        return np.clip(np.linalg.eigvalsh(K)[::-1], 0, None), None
    lam, U = np.linalg.eigh(K)
    return np.clip(lam[::-1], 0, None), U[:, ::-1][:, :TOP].copy()


def degenerate(lam, r):
    """True if rank r cuts a near-tie or reaches the numerical null space (SPEC section 5)."""
    return bool(r >= len(lam) or lam[0] <= 0 or lam[r - 1] < 1e-10 * lam[0]
                or np.sqrt(lam[r - 1] / max(lam[r], 1e-300)) < 1.05)


def overlap(Ua, Ub, r):
    return float(np.linalg.norm(Ua[:, :r].T @ Ub[:, :r]) ** 2 / r)


def pair(ea, eb, ranks=RANKS):
    return {str(r): dict(overlap=overlap(ea[1], eb[1], r), flag=degenerate(ea[0], r) or degenerate(eb[0], r))
            for r in ranks}


def ratio(a, b):
    return float(a / b) if b > 0 else None


def spectrum(K, ceiling, vectors=False):
    lam, U = eig(K, vectors)
    total = lam.sum()
    rec = dict(largest_singular_value=float(np.sqrt(lam[0])), relative_singular_values=None, trace=float(total),
               participation=None, modes_90=None, common_direction_share=ratio(K.sum(), len(K) * np.trace(K)),
               rank_ceiling=int(ceiling), degenerate={str(r): degenerate(lam, r) for r in RANKS})
    if total > 0:
        rec.update(relative_singular_values=np.sqrt(lam[:64] / lam[0]).tolist(),
                   participation=float(total ** 2 / (lam ** 2).sum()),
                   modes_90=int(np.searchsorted(np.cumsum(lam) / total, 0.9) + 1))
    return rec, lam, U


def distances(K):
    d = np.diag(K)
    return np.sqrt(np.clip(d[:, None] + d[None] - 2 * K, 0, None))[np.triu_indices(len(K), 1)]


class Unit:
    def __init__(self, path):
        self.path = Path(path)
        self.manifest = json.loads((self.path / 'manifest.json').read_text())
        assert self.manifest['passed'], f'{self.path.name}: gates did not pass'
        self.plan = self.manifest['plan']
        self.name = self.path.name
        self.blocks = sorted(int(b) for b in self.manifest['blocks'])
        self.rows = [tuple(r) for r in self.plan['rows']]
        self.bal = np.flatnonzero(self.plan['balanced'])
        self.docs = np.array([self.rows[i][0] for i in self.bal])
        self.cuts = np.array([self.rows[i][1] for i in self.bal])
        self.G = self.block = None

    def open(self, b):
        self.G, self.block = np.load(self.path / f'block{b:02d}.npz'), b

    def bank(self, key):
        K = self.G[key]
        return (K if len(K) == len(self.bal) else K[np.ix_(self.bal, self.bal)]).astype(np.float64)

    def kernel(self, name, bank=None):
        """On the balanced rows. Pooled over the banks unless one is named."""
        if name in VIEWS:
            return self.bank(name)
        if bank:
            return self.bank(f'{bank}/{name}')
        if name == 'D_mean':  # the Gram of the mean over all probes is not the mean of the banks' Grams
            return self.bank('pooled/D_mean')
        w = {s: len(self.plan['banks'][s]) for s in 'AB'}
        if name == 'D_eq':  # each bank's Gram is a mean over its surviving probes: weight by how many survived
            dropped = self.manifest['blocks'][str(self.block)]['stats'].get('eq_dropped_probes', {})
            w = {s: w[s] - dropped.get(s, 0) for s in 'AB'}
        return (w['A'] * self.bank(f'A/{name}') + w['B'] * self.bank(f'B/{name}')) / (w['A'] + w['B'])


def unit_measures(u, b):
    u.open(b)
    out, keep = {}, {}
    n = len(u.bal)
    width = WIDTH[u.manifest['checkpoint']]
    # rank ceilings: P*d features for the probe tables, d for the single-vector ones (probe-averaged response, output,
    # write); moving the origin to the average row removes one more
    features = {k: sum(len(v) for v in u.plan['banks'].values()) * width for k in KERNELS}
    features.update(D_mean=width, out=width, write=width)
    GD = u.kernel('D_dot')
    for name in KERNELS + VIEWS:
        K = GD if name == 'D_dot' else u.kernel(name)
        for origin in ('given', 'average'):
            want = name in CROSS or name in VIEWS
            ceiling = min(n - 1, features[name]) if origin == 'average' else min(n, features[name])
            rec, lam, U = spectrum(centre(K) if origin == 'average' else K, ceiling, vectors=want)
            out[f'{name}|{origin}'] = rec
            if want:
                keep[f'{name}|{origin}'] = (lam[:TOP + 1], U)
        if name == 'W_dot':  # M2: between-prefix share of the write, overall and within equal cuts
            energy = np.diag(K).mean()
            out['M2_between_prefix_share'] = ratio(energy - K.mean(), energy)
            num = den = 0.0
            for t in np.unique(u.cuts):
                i = np.flatnonzero(u.cuts == t)
                num, den = num + K[np.ix_(i, i)].mean(), den + np.diag(K)[i].mean()
            out['M2_within_cut_share'] = ratio(den - num, den)
            out['M2_change_from_separator_over_write'] = ratio(np.trace(GD), np.trace(K))  # not a share
        if name == 'D_mean':  # M3b: how much of the response varies with the probe
            out['M3b_probe_share_of_departure'] = ratio(np.trace(GD) - np.trace(K), np.trace(GD))
            out['M3b_probe_share_of_differences'] = ratio(np.trace(centre(GD)) - np.trace(centre(K)), np.trace(centre(GD)))
        if name in VIEWS:  # M5: against the block's recorded output and write on the same rows
            for origin in ('given', 'average'):
                out[f'M5_{name}|{origin}'] = pair(keep[f'D_dot|{origin}'], keep[f'{name}|{origin}'])
            out[f'M5_{name}_distance_correlation'] = float(np.corrcoef(distances(GD), distances(K))[0, 1])
        if name in ('D_dot', 'out', 'write'):  # M7: shares between cuts and between documents (average origin)
            Kc, rec = centre(K), {}
            for label, lab in (('cut', u.cuts), ('document', u.docs)):
                Q = np.stack([(lab == v) / np.sqrt((lab == v).sum()) for v in np.unique(lab)])
                rec[label] = dict(share=ratio(np.trace(Q @ Kc @ Q.T), np.trace(Kc)), unstructured=(len(Q) - 1) / (n - 1))
            out.setdefault('M7_group_shares', {})[name] = rec
    # M3: the two document-disjoint probe banks, and their first k probes (flagged alike)
    stab = {}
    firsts = sorted(int(k[1:].split('/')[0]) for k in u.G.files if k[0] == 'A' and k[1].isdigit())
    for origin, f in (('given', lambda K: K), ('average', centre)):
        stab[origin] = pair(eig(f(u.kernel('D_dot', 'A'))), eig(f(u.kernel('D_dot', 'B'))))
        for k in firsts:
            stab[origin][f'first_{k}'] = pair(eig(f(u.bank(f'A{k}/D_dot'))), eig(f(u.bank(f'B{k}/D_dot'))))
    out['M3_bank_stability'] = stab
    # cut averages: the kernel of the per-cut average response (for the cross-checkpoint description)
    A = np.stack([(u.cuts == t) / (u.cuts == t).sum() for t in np.unique(u.cuts)])
    keep['cut_average'] = eig(A @ GD @ A.T)
    keep['cut_average'] = (keep['cut_average'][0][:TOP + 1], keep['cut_average'][1])
    out['M4_locality'] = locality(u)
    info = u.manifest['blocks'][str(b)]
    out['gates'] = {k: v for k, v in info['gates'].items() if k != 'cases'}
    out['replay_seconds'] = info['replay_seconds']
    out['eq_dropped_probes'] = info['stats'].get('eq_dropped_probes')
    emb = {}
    for origin in ('given', 'average'):
        lam, U = keep[f'D_dot|{origin}']
        X = U[:, :EMBED] * np.sqrt(lam[:EMBED])
        emb[origin] = (X * np.where(X.sum(0) < 0, -1, 1)).astype(np.float32)
    for name in VIEWS:  # only D_dot and out are compared between checkpoints
        for origin in ('given', 'average'):
            if name not in CROSS:
                keep.pop(f'{name}|{origin}')
    u.G.close()
    return out, keep, emb


def locality(u):
    """M4, in the two dense documents, on the pooled primary kernel over every row (not corrected, not centred)."""
    K = (u.G['A/D_dot'] + u.G['B/D_dot']) / 2
    n = np.sqrt(np.diag(K))
    d0, d1 = u.plan['dense_docs']
    where = {r: i for i, r in enumerate(u.rows)}
    T = max(t for d, t in u.rows if d == d0 and (d0, t - 1) in where and t <= 256)
    within, across, counts = {}, {}, {}
    for off in OFFSETS:
        w, a = [], []
        for t in range(1, T - off + 1):
            for x, y in ((d0, d1), (d1, d0)):
                i, j, k = where[(x, t)], where[(x, t + off)], where[(y, t + off)]
                if n[i] > 0 and n[j] > 0 and n[k] > 0:
                    w.append(K[i, j] / (n[i] * n[j]))
                    a.append(K[i, k] / (n[i] * n[k]))
        within[str(off)], across[str(off)], counts[str(off)] = float(np.mean(w)), float(np.mean(a)), len(w)
    return dict(within_document=within, other_document_same_cuts=across, pairs=counts, max_cut=int(T))


def do_unit(src, dst):
    u, dst = Unit(src), Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    res = dict(passed=True, attempt=u.manifest['attempt'], checkpoint=u.manifest['checkpoint'],
               weights=u.manifest['weights'], documents=u.docs.tolist(), cuts=u.cuts.tolist(),
               bank_distinct_token_ids=u.manifest.get('bank_distinct_token_ids'), blocks={})
    arrays = {}
    for b in u.blocks:
        m, keep, emb = unit_measures(u, b)
        res['blocks'][str(b)] = m
        for key, (lam, U) in keep.items():
            arrays[f'{b}/{key}/lam'], arrays[f'{b}/{key}/U'] = lam, U
        for origin, X in emb.items():
            arrays[f'{b}/embedding/{origin}'] = X
        print(u.name, 'block', b, 'done', flush=True)
    (dst / f'{u.name}.json').write_text(json.dumps(res))
    np.savez(dst / f'{u.name}.npz', **arrays)


def unit_results(dst):
    """The per-unit result files in an output directory (named <checkpoint>_<weights>.json), and nothing else."""
    return {p.stem: json.loads(p.read_text()) for p in sorted(Path(dst).glob('*_*.json'))
            if p.stem.split('_')[0] in WIDTH and p.stem.split('_')[-1] in ('trained', 'init')}


def do_cross(dst, draws=1000):
    """M6: every pair of checkpoints and blocks, against permuting whole documents at matching cuts."""
    dst = Path(dst)
    units = unit_results(dst)
    eigs = {name: dict(np.load(dst / f'{name}.npz')) for name in units}
    first = next(iter(units.values()))
    docs, cuts = np.array(first['documents']), np.array(first['cuts'])
    assert all(u['documents'] == first['documents'] and u['cuts'] == first['cuts'] for u in units.values())
    rng = np.random.default_rng(0)
    ids = np.unique(docs)
    exhaustive = len(ids) <= 5
    perms = list(itertools.permutations(range(len(ids)))) if exhaustive else \
        [tuple(range(len(ids)))] + [tuple(rng.permutation(len(ids))) for _ in range(draws)]
    order = {(d, t): i for i, (d, t) in enumerate(zip(docs, cuts))}
    maps = [np.array([order[(ids[p[np.searchsorted(ids, d)]], t)] for d, t in zip(docs, cuts)]) for p in perms]
    shuffles = [rng.permutation(len(docs)) for _ in range(100)]
    results = dict(units=units, cross={}, null=dict(kind='whole documents permuted at matching cuts',
                                                    exhaustive=exhaustive, draws=len(perms) - 1,
                                                    permutations=[list(map(int, p)) for p in perms] if exhaustive else None))
    for key in [f'{n}|{o}' for n in CROSS for o in ('given', 'average')]:
        table = {}
        for ua, ub in itertools.combinations(sorted(units), 2):
            grid = {}
            for ba, bb in itertools.product(units[ua]['blocks'], units[ub]['blocks']):
                la, Ua = eigs[ua][f'{ba}/{key}/lam'], eigs[ua][f'{ba}/{key}/U']
                lb, Ub = eigs[ub][f'{bb}/{key}/lam'], eigs[ub][f'{bb}/{key}/U']
                cell = {}
                for r in RANKS:
                    Ubr = Ub[:, :r]
                    seen = overlap(Ua, Ubr, r)
                    null = np.array([overlap(Ua, Ubr[m], r) for m in maps[1:]])  # maps[0] is the true pairing
                    free = np.array([overlap(Ua, Ubr[s], r) for s in shuffles])
                    cell[str(r)] = dict(overlap=seen, flag=degenerate(la, r) or degenerate(lb, r),
                                        document_null_mean=float(null.mean()), document_null_max=float(null.max()),
                                        document_null_share_at_or_above=float((null >= seen).mean()),
                                        document_null_values=null.tolist() if exhaustive else None,
                                        row_shuffle_mean=float(free.mean()))
                grid[f'{ba}x{bb}'] = cell
            table[f'{ua}~{ub}'] = grid
        results['cross'][key] = table
    results['cross']['cut_average'] = {
        f'{ua}~{ub}': {f'{ba}x{bb}': pair((eigs[ua][f'{ba}/cut_average/lam'], eigs[ua][f'{ba}/cut_average/U']),
                                         (eigs[ub][f'{bb}/cut_average/lam'], eigs[ub][f'{bb}/cut_average/U']), (4, 8))
                       for ba, bb in itertools.product(units[ua]['blocks'], units[ub]['blocks'])}
        for ua, ub in itertools.combinations(sorted(units), 2)}
    (dst / 'results.json').write_text(json.dumps(results))
    np.savez(dst / 'embeddings.npz', **{f'{n}/{k.split("/")[0]}/{k.split("/")[2]}': v
                                        for n in units for k, v in eigs[n].items() if '/embedding/' in k})
    return results


# ---------------------------------------------------------------------------------------------------------------
# M8 (SPEC_HANKEL section 10, added after the full run): comparisons of whole kernels, with no rank cutoff.

TRUNC = 128  # leading weighted modes used for the Procrustes null only


def do_kernels(src, dst):
    """Keep, from a fetched unit dir, each block's balanced kernels: bank A, bank B, output view (float64)."""
    u, dst = Unit(src), Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for b in u.blocks:
        u.open(b)
        np.savez(dst / f'{u.name}_{b:02d}.npz', A=u.bank('A/D_dot'), B=u.bank('B/D_dot'), out=u.bank('out'))
        u.G.close()


def _prep(K):
    K = centre(K)
    lam, U = np.linalg.eigh((K + K.T) / 2)
    lam, U = np.clip(lam[::-1], 0, None), U[:, ::-1]
    return dict(K=K, norm=float(np.linalg.norm(K)), trace=float(lam.sum()), root=U * np.sqrt(lam),
                kept=float(lam[:TRUNC].sum() / lam.sum()))


def alignment(a, b, rows=None):
    """Linear CKA: the cosine between two centred kernels as vectors."""
    Kb = b['K'] if rows is None else b['K'][np.ix_(rows, rows)]
    return float((a['K'] * Kb).sum() / (a['norm'] * b['norm']))


def procrustes_cosine(a, b, rows=None, r=None):
    """Sum of singular values of Xa' Xb over sqrt(tr Ka tr Kb), X = U sqrt(lam): 1 iff one embedding is a rotation
    of the other. With r, only the leading r weighted modes of each (normalised by the energy they hold)."""
    Xa, Xb = a['root'][:, :r], (b['root'] if rows is None else b['root'][rows])[:, :r]
    scale = np.sqrt(a['trace'] * b['trace'] * (a['kept'] * b['kept'] if r else 1.0))
    return float(np.linalg.svd(Xa.T @ Xb, compute_uv=False).sum() / scale)


def do_whole(kernels, dst, draws=1000):
    kernels, dst = Path(kernels), Path(dst)
    units = unit_results(dst)
    first = next(iter(units.values()))
    docs, cuts = np.array(first['documents']), np.array(first['cuts'])
    ids = np.unique(docs)
    rng = np.random.default_rng(1)
    order = {(d, t): i for i, (d, t) in enumerate(zip(docs, cuts))}
    maps = [np.array([order[(ids[p[np.searchsorted(ids, d)]], t)] for d, t in zip(docs, cuts)])
            for p in (rng.permutation(len(ids)) for _ in range(draws))]
    assert not any((m == np.arange(len(m))).all() for m in maps)
    P = {}
    out = dict(null=dict(kind='whole documents permuted at matching cuts', draws=draws, seed=1),
               procrustes_null_modes=TRUNC, units={}, cross={})
    for name, u in units.items():
        out['units'][name] = {}
        for b in u['blocks']:
            G = np.load(kernels / f'{name}_{int(b):02d}.npz')
            p = dict(D=_prep((G['A'] + G['B']) / 2), A=_prep(G['A']), B=_prep(G['B']), out=_prep(G['out']))
            out['units'][name][b] = dict(
                bank_alignment=alignment(p['A'], p['B']), bank_procrustes=procrustes_cosine(p['A'], p['B']),
                output_alignment=alignment(p['D'], p['out']), output_procrustes=procrustes_cosine(p['D'], p['out']),
                leading_energy_primary=p['D']['kept'], leading_energy_output=p['out']['kept'])
            P[name, b] = dict(D=p['D'], out=p['out'])
        print('prepared', name, flush=True)
    for view in ('D', 'out'):
        out['cross'][view] = {}
        for ua, ub in itertools.combinations(sorted(units), 2):
            row = {}
            for ba, bb in zip(units[ua]['blocks'], units[ub]['blocks']):  # matched relative depth
                a, b = P[ua, ba][view], P[ub, bb][view]
                seen = alignment(a, b)
                null = np.array([alignment(a, b, m) for m in maps])
                seen_r = procrustes_cosine(a, b, r=TRUNC)
                null_r = np.array([procrustes_cosine(a, b, m, TRUNC) for m in maps])
                row[f'{ba}x{bb}'] = dict(
                    alignment=seen, alignment_null_mean=float(null.mean()), alignment_null_max=float(null.max()),
                    alignment_null_at_or_above=int((null >= seen).sum()),
                    procrustes=procrustes_cosine(a, b), procrustes_leading=seen_r,
                    procrustes_leading_null_mean=float(null_r.mean()), procrustes_leading_null_max=float(null_r.max()),
                    procrustes_leading_null_at_or_above=int((null_r >= seen_r).sum()))
            out['cross'][view][f'{ua}~{ub}'] = row
            print(view, ua, ub, flush=True)
    (dst / 'whole_kernel.json').write_text(json.dumps(out))


if __name__ == '__main__':
    if sys.argv[1] == 'kernels':
        do_kernels(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == 'whole':
        do_whole(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == 'unit':
        do_unit(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == 'cross':
        do_cross(sys.argv[2])
    else:
        raise SystemExit(__doc__)
