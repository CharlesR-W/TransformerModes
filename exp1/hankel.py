"""Past-future (Hankel) response table of one block. See SPEC_HANKEL.md.

R[p, a, :] = F(m_p, a): the block's output at the last position for the input sequence x_0..x_t, a.
D = R - R[origin] (origin = separator alone); W = R - a (the block's write) = D + W0.
Nothing here is trained; every kernel is a Gram matrix of recorded responses.
"""
from __future__ import annotations

import time

import numpy as np
import torch

CHECKPOINTS = {
    'pythia': dict(id='EleutherAI/pythia-160m', revision='50f5173d932e8e61f858120bcb800b97af589f46', sep=0,
                   blocks=(0, 3, 6, 9, 11), path=('gpt_neox', 'layers'), shape=(12, 768), token_budget=24000),
    'mamba': dict(id='state-spaces/mamba-130m-hf', revision='1e76775f628fbf1350fbe4dbb3d971ba64af25a1', sep=0,
                  blocks=(0, 6, 12, 18, 23), path=('backbone', 'layers'), shape=(24, 768), token_budget=8000),
    'olmo': dict(id='allenai/OLMo-1B-0724-hf', revision='d7cbab742d80589e714b1a2d7f838dcd21cbe143', sep=50279,
                 blocks=(0, 4, 8, 12, 15), path=('model', 'layers'), shape=(16, 2048), token_budget=24000),
}
LENGTH = 512  # ordinary tokens per text; the separator is position 0
SEED = 20261129
STAGES = {
    'pilot': dict(row_docs=tuple(range(4)), per_bank=32, weights=('trained',)),
    'full': dict(row_docs=tuple(range(24)), per_bank=64, weights=('trained', 'init')),
}
BANK_DOCS = {'A': (24, 25, 26, 27), 'B': (28, 29, 30, 31)}
NESTED = (8, 16, 32)  # first-k probe counts kept for each bank
TOL = dict(R=1e-4, W=2e-3, D=2e-3, shift=2e-3, store=2e-3)  # relative Frobenius errors (float32)


def design(stage, *, length=LENGTH, cut_step=8, dense_to=256, probe_from=16, bank_docs=BANK_DOCS):
    """Rows and probes as (document, t) pairs; t is the position of the last input (separator = 0)."""
    cfg = STAGES[stage] if isinstance(stage, str) else stage
    cuts = list(range(cut_step, length + 1, cut_step))
    rows = [(d, t) for d in cfg['row_docs'] for t in cuts]
    balanced = [True] * len(rows)
    dense_docs = list(cfg['row_docs'][:2])
    extra = [(d, t) for d in dense_docs for t in range(1, min(dense_to, length) + 1) if t % cut_step]
    rows += extra
    balanced += [False] * len(extra)
    rng = np.random.default_rng(SEED)
    banks, probes = {}, []
    for name, docs in bank_docs.items():
        pool = [(d, t) for d in docs for t in range(probe_from, length + 1)]
        pick = rng.choice(len(pool), size=cfg['per_bank'], replace=False)
        banks[name] = list(range(len(probes), len(probes) + len(pick)))
        probes += [pool[i] for i in pick]
    if set(cfg['row_docs']) & {d for docs in bank_docs.values() for d in docs}:
        raise ValueError('a probe document is also a row document')
    return dict(rows=rows, balanced=balanced, probes=probes, banks=banks, length=length, cut_step=cut_step,
                dense_docs=dense_docs, row_docs=list(cfg['row_docs']), bank_docs={k: list(v) for k, v in bank_docs.items()})


# ---------------------------------------------------------------------------------------------------------------
# Model access: record block inputs/outputs in the intact model, replay one block, and an independent oracle.

def _layers(model, meta):
    backbone = getattr(model, meta['path'][0])
    return backbone, meta['path'][1]


def _hidden(out):
    return out[0] if isinstance(out, tuple) else out


@torch.inference_mode()
def record(model, meta, ids, blocks):
    """Inputs and outputs of the chosen blocks for one token sequence [T] in the intact model: {block: [T, d]}."""
    backbone, attr = _layers(model, meta)
    layers, X, Y, hooks = getattr(backbone, attr), {}, {}, []
    for b in blocks:
        def pre(mod, args, kwargs, b=b):
            X[b] = (args[0] if args else kwargs['hidden_states'])[0].detach().float().clone()  # pre-block residual input

        def post(mod, args, out, b=b):
            Y[b] = _hidden(out)[0].detach().float().clone()
        hooks += [layers[b].register_forward_pre_hook(pre, with_kwargs=True), layers[b].register_forward_hook(post)]
    try:
        backbone(input_ids=ids[None], use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    return X, Y


class OneBlock:
    """Replay: the backbone with its block list replaced by one block, fed recorded block inputs as embeddings."""

    def __init__(self, model, meta, block):
        self.backbone, self.attr = _layers(model, meta)
        self.all = getattr(self.backbone, self.attr)
        self.block = self.all[block]
        self.only = torch.nn.ModuleList([self.block])

    @torch.inference_mode()
    def __call__(self, seqs):
        """seqs [B, T, d] of block inputs -> the block's output at the last position [B, d]."""
        got = {}
        hook = self.block.register_forward_hook(lambda mod, args, out: got.__setitem__('y', _hidden(out)))
        setattr(self.backbone, self.attr, self.only)
        try:
            self.backbone(inputs_embeds=seqs, use_cache=False)
        finally:
            setattr(self.backbone, self.attr, self.all)
            hook.remove()
        return got['y'][:, -1].float().clone()


@torch.inference_mode()
def oracle(model, meta, block, prefix_ids, probes):
    """Independent of OneBlock: intact model on prefix + a dummy token, with only the last input of the target
    block replaced by each probe. Returns that block's last output [B, d]."""
    backbone, attr = _layers(model, meta)
    layer = getattr(backbone, attr)[block]
    ids = torch.cat([prefix_ids, prefix_ids[-1:]])[None].expand(len(probes), -1)
    got = {}

    def pre(mod, args, kwargs):
        if args:
            h = args[0].clone()
            h[:, -1] = probes.to(h.dtype)
            return (h, *args[1:]), kwargs
        h = kwargs['hidden_states'].clone()
        h[:, -1] = probes.to(h.dtype)
        return args, {**kwargs, 'hidden_states': h}
    hooks = [layer.register_forward_pre_hook(pre, with_kwargs=True),
             layer.register_forward_hook(lambda mod, args, out: got.__setitem__('y', _hidden(out)))]
    try:
        backbone(input_ids=ids, use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    return got['y'][:, -1].float().clone()


# ---------------------------------------------------------------------------------------------------------------
# The response table and its Gram matrices. `replay` is any callable [B, T, d] -> [B, d].

def response_table(replay, prefix_of, rows, probes, *, token_budget, origin):
    """D [N, P, d] and W0 [P, d]. prefix_of(row) -> [t+1, d] block inputs; origin [1, d] is the separator's input.
    Rows of equal length share microbatches; a microbatch holds at most token_budget token positions."""
    P, d = probes.shape
    R0 = _replay_pairs(replay, [origin] * P, probes, list(range(P)), token_budget)
    D = torch.empty(len(rows), P, d, dtype=torch.float32, device=probes.device)
    by_len = {}
    for i, row in enumerate(rows):
        by_len.setdefault(row[1], []).append(i)
    for t in sorted(by_len):
        idx = by_len[t]
        prefixes = [prefix_of(rows[i]) for i in idx]
        pair_row = [k for k in range(len(idx)) for _ in range(P)]
        pair_probe = list(range(P)) * len(idx)
        R = _replay_pairs(replay, [prefixes[k] for k in pair_row], probes, pair_probe, token_budget)
        D[idx] = (R - R0[pair_probe]).view(len(idx), P, d).float()
    return D, (R0 - probes).float()


def _replay_pairs(replay, prefixes, probes, probe_index, token_budget):
    T = prefixes[0].shape[0] + 1
    step = max(1, token_budget // T)
    out = []
    for s in range(0, len(prefixes), step):
        pre = torch.stack(prefixes[s:s + step])
        a = probes[probe_index[s:s + step]]
        out.append(replay(torch.cat([pre, a[:, None]], dim=1)))
    return torch.cat(out)


def grams(D, W0, probes, banks, balanced, *, nested=NESTED, floor=1e-6):
    """Gram matrices over rows, each a mean over a bank's probes, accumulated in float64.

    D_dot (primary), W_dot, R_dot (raw output), D_eq (each probe's block divided by its RMS norm over balanced
    rows; a probe with zero RMS is dropped and counted), D_cos (each (row, probe) block at unit norm; blocks under
    floor x the median balanced block norm stay zero), D_mean (Gram of the probe-averaged response: what a
    probe-ignoring layer would give; also pooled over both banks). Each bank's first-k probes too (D_dot).
    """
    N, P, d = D.shape
    if not (torch.isfinite(D).all() and torch.isfinite(W0).all()):
        raise FloatingPointError('non-finite response')
    bal = torch.as_tensor(balanced, device=D.device)
    norms = torch.stack([D[:, a].double().norm(dim=1) for a in range(P)], dim=1)  # [N, P], float64
    cut = floor * float(np.median(norms[bal].cpu().numpy()))
    out = {}
    stats = dict(cos_floor=cut, cos_zero_blocks_balanced=int((norms[bal] <= cut).sum()), blocks_balanced=int(bal.sum()) * P,
                 eq_dropped_probes={})
    pooled_mean = torch.zeros(N, d, dtype=torch.float64, device=D.device)
    for name, idx in banks.items():
        acc = {k: torch.zeros(N, N, dtype=torch.float64, device=D.device)
               for k in ('D_dot', 'W_dot', 'R_dot', 'D_eq', 'D_cos')}
        mean = torch.zeros(N, d, dtype=torch.float64, device=D.device)
        kept = 0
        for j, a in enumerate(idx, 1):
            H = D[:, a].double()
            G = H @ H.T
            acc['D_dot'] += G
            Wa = H + W0[a].double()
            acc['W_dot'] += Wa @ Wa.T
            Ra = Wa + probes[a].double()
            acc['R_dot'] += Ra @ Ra.T
            ms = norms[bal, a].pow(2).mean()
            if ms > 0:
                acc['D_eq'] += G / ms
                kept += 1
            n = norms[:, a]
            Hc = torch.where((n > cut)[:, None], H / n.clamp_min(1e-300)[:, None], torch.zeros_like(H))
            acc['D_cos'] += Hc @ Hc.T
            mean += H
            if j in nested and j < len(idx):
                out[f'{name}{j}/D_dot'] = (acc['D_dot'] / j).cpu().numpy()
        stats['eq_dropped_probes'][name] = len(idx) - kept
        acc['D_eq'] *= len(idx) / max(kept, 1)
        for k, v in acc.items():
            out[f'{name}/{k}'] = (v / len(idx)).cpu().numpy()
        pooled_mean += mean
        mean /= len(idx)
        out[f'{name}/D_mean'] = (mean @ mean.T).cpu().numpy()
    pooled_mean /= sum(len(i) for i in banks.values())
    out['pooled/D_mean'] = (pooled_mean @ pooled_mean.T).cpu().numpy()
    out['norms'] = norms.cpu().numpy()
    out['w0_norms'] = W0.double().norm(dim=1).cpu().numpy()
    if not all(np.isfinite(v).all() for v in out.values()):
        raise FloatingPointError('non-finite Gram matrix')
    return out, stats


def rel(a, b):
    """Relative Frobenius error; infinite if anything is non-finite, so a NaN can never pass a gate."""
    a, b = a.double(), b.double()
    if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
        return float('inf')
    return float((a - b).norm() / b.norm().clamp_min(1e-300))


# ---------------------------------------------------------------------------------------------------------------
# One unit of work: a checkpoint (trained, or its configuration at seed 0), every chosen block.

def load(meta, weights, *, cache_dir=None, device='cuda', config=None):
    from transformers import AutoConfig, AutoModelForCausalLM
    kw = dict(revision=meta['revision'], cache_dir=cache_dir, trust_remote_code=False, token=False)
    if weights == 'trained':
        model = AutoModelForCausalLM.from_pretrained(meta['id'], torch_dtype=torch.float32, **kw)
    elif weights == 'init':
        torch.manual_seed(0)
        model = AutoModelForCausalLM.from_config(config or AutoConfig.from_pretrained(meta['id'], **kw))
    else:
        raise ValueError(weights)
    model = model.float().to(device).eval()  # some pinned configurations declare float16; everything here is float32
    assert all(p.dtype == torch.float32 for p in model.parameters())
    return model


def check_tokens(meta, documents, *, cache_dir=None):
    """The checkpoint's tokenizer must reproduce the frozen ordinary ids; the separator is the checkpoint's own."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(meta['id'], revision=meta['revision'], cache_dir=cache_dir, use_fast=True,
                                        token=False)
    if tok.eos_token_id != meta['sep']:
        raise ValueError(f"separator id {tok.eos_token_id} is not the pinned {meta['sep']}")
    for doc in documents:
        if tok(doc['text'], add_special_tokens=False)['input_ids'][:len(doc['token_ids'])] != doc['token_ids']:
            raise ValueError(f"document {doc['id']}: tokenizer does not reproduce the frozen ids")
    return tok


def run_unit(model, meta, documents, plan, *, save, reload, log=print, blocks=None, gate_probes=6, device='cuda',
             after_block=lambda: None):
    """documents: {doc: [length] ordinary ids}. save(name, arrays) stores arrays; reload(name) reads them back.
    Returns the manifest."""
    length = plan['length']
    docs = sorted({d for d, _ in plan['rows']} | {d for d, _ in plan['probes']})
    ids = {d: torch.tensor([meta['sep'], *documents[d][:length]], device=device) for d in docs}
    blocks = list(meta['blocks'] if blocks is None else blocks)
    rec = {d: record(model, meta, ids[d], blocks) for d in docs}
    rows, probes_at = plan['rows'], plan['probes']
    manifest = dict(blocks={}, n_rows=len(rows), n_probes=len(probes_at),
                    bank_distinct_token_ids={k: len({documents[probes_at[i][0]][probes_at[i][1] - 1] for i in v})
                                             for k, v in plan['banks'].items()})
    longest = max(t for _, t in rows)
    for b in blocks:
        t0 = time.monotonic()
        if device == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        X = {d: rec[d][0][b] for d in docs}
        Y = {d: rec[d][1][b] for d in docs}
        origin = X[docs[0]][:1]
        sep_spread = max(float((X[d][0] - origin[0]).abs().max()) for d in docs)
        probes = torch.stack([X[d][t] for d, t in probes_at])
        replay = OneBlock(model, meta, b)
        t1 = time.monotonic()  # one longest row with every probe: the unit the full run is sized by
        _replay_pairs(replay, [X[rows[0][0]][:longest + 1]] * len(probes), probes, list(range(len(probes))),
                      meta['token_budget'])
        if device == 'cuda':
            torch.cuda.synchronize()
        longest_seconds = time.monotonic() - t1
        D, W0 = response_table(replay, lambda r: X[r[0]][:r[1] + 1], rows, probes,
                               token_budget=meta['token_budget'], origin=origin)
        if device == 'cuda':
            torch.cuda.synchronize()
        seconds = time.monotonic() - t0
        gates, sample = _gates(model, meta, b, replay, ids, X, Y, plan, probes, D, W0, gate_probes)
        gates['separator_input_spread'] = sep_spread
        G, stats = grams(D, W0, probes, plan['banks'], plan['balanced'])
        Yr = torch.stack([Y[d][t] for d, t in rows])
        Xr = torch.stack([X[d][t] for d, t in rows])
        G['out'] = (Yr.double() @ Yr.double().T).cpu().numpy()
        G['write'] = ((Yr - Xr).double() @ (Yr - Xr).double().T).cpu().numpy()
        # Storage: the two banks' primary Grams keep every row in float64 (locality needs the extra rows); every
        # other Gram is kept on the balanced rows only, in float32.
        keep = np.flatnonzero(plan['balanced'])
        for key in list(G):
            if G[key].ndim == 2 and G[key].shape[0] == G[key].shape[1] and key not in ('A/D_dot', 'B/D_dot'):
                G[key] = G[key][np.ix_(keep, keep)].astype(np.float32)
        # float32 inputs an auditor needs besides D: origin writes, probes, endpoint input/output, oracle sample
        audit = dict(W0=W0.cpu().numpy(), probes=probes.cpu().numpy(), x_end=Xr.cpu().numpy(), y_end=Yr.cpu().numpy(),
                     origin=origin.cpu().numpy(), **sample)
        D16 = D.half().cpu().numpy()
        finite = bool(np.isfinite(D16).all() and all(np.isfinite(v).all() for v in G.values())
                      and all(np.isfinite(v).all() for v in audit.values()))
        save(f'block{b:02d}', G)
        save(f'block{b:02d}_D', dict(D=D16))
        save(f'block{b:02d}_audit', audit)
        # G4 on the persisted float16 payload, not on a copy in memory
        a = plan['banks']['A'][0]
        H16 = torch.as_tensor(reload(f'block{b:02d}_D')['D'][:, a].astype(np.float64), device=D.device)
        H32 = D[:, a].double()
        gates['store'] = rel(H16 @ H16.T, H32 @ H32.T)
        limits = dict(R=TOL['R'], W=TOL['W'], D=TOL['D'], origin_W=TOL['W'], permuted=TOL['D'], shift=TOL['shift'],
                      store=TOL['store'])
        gates['all_saved_finite'] = finite  # every Gram, the whole float16 table and the audit inputs
        gates['passed'] = bool(finite and all(np.isfinite(gates[k]) and gates[k] <= v for k, v in limits.items()))
        manifest['blocks'][b] = dict(gates=gates, stats=stats, replay_seconds=seconds, longest_row_seconds=longest_seconds,
                                     total_seconds=time.monotonic() - t0,
                                     cuda_peak_bytes=torch.cuda.max_memory_allocated() if device == 'cuda' else None)
        save(f'block{b:02d}_done', dict(passed=np.array(gates['passed'])))
        after_block()
        log(f'block {b}: {seconds:.0f}s replay ({longest_seconds:.2f}s longest row), gates {gates}')
        del D, G
    manifest['passed'] = all(v['gates']['passed'] for v in manifest['blocks'].values())
    return manifest


def _gates(model, meta, b, replay, ids, X, Y, plan, probes, D, W0, k):
    """G2 (oracle against replay in R, W, D and at the origin; one-at-a-time permuted replay) and G3 (shift
    identity, judged on the write). Worst case over the listed cases; every case is kept in `cases`."""
    rows, bal = plan['rows'], plan['balanced']
    sel = torch.linspace(0, len(probes) - 1, k).long().to(probes.device)
    a = probes[sel]
    doc = plan['dense_docs'][0]
    cuts = sorted({t for (d, t), f in zip(rows, bal) if f})
    pick = sorted({min(t for d, t in rows if d == doc), cuts[0], cuts[len(cuts) // 2], cuts[-1]})
    o0 = oracle(model, meta, b, ids[doc][:1], a)
    r0 = W0[sel] + a
    cases = [dict(cut=0, R=rel(r0, o0), W=rel(W0[sel], o0 - a))]
    r0_single = torch.cat([replay(torch.cat([X[doc][:1], a[j][None]])[None]) for j in range(k)])
    worst = dict(R=cases[0]['R'], W=0.0, D=0.0, origin_W=cases[0]['W'], permuted=rel(r0_single - a, r0 - a))
    sample = dict(oracle_probe_index=sel.cpu().numpy(), oracle_cuts=np.array(pick), oracle_origin=o0.cpu().numpy(),
                  oracle_R=[])
    for t in pick:
        i = rows.index((doc, t))
        o = oracle(model, meta, b, ids[doc][:t + 1], a)
        sample['oracle_R'].append(o.cpu().numpy())
        r = D[i, sel] + r0
        perm = torch.randperm(k, generator=torch.Generator().manual_seed(t)).to(a.device)
        pre = X[doc][:t + 1]
        r1 = torch.cat([replay(torch.cat([pre, a[j][None]])[None]) for j in perm])
        case = dict(cut=t, R=rel(r, o), W=rel(r - a, o - a), D=rel(D[i, sel], o - o0),
                    permuted=rel(r1 - a[perm], r[perm] - a[perm]))
        cases.append(case)
        for key in ('R', 'W', 'D', 'permuted'):
            worst[key] = max(worst[key], case[key]) if np.isfinite(case[key]) else float('inf')
    shift, n_shift = 0.0, 0
    eligible = [r for r, f in zip(rows, bal) if f and r[1] + 1 < len(X[r[0]])]
    for d, t in eligible[::12]:
        y = replay(X[d][None, :t + 2])[0]
        e = rel(y - X[d][t + 1], Y[d][t + 1] - X[d][t + 1])
        shift, n_shift = (max(shift, e) if np.isfinite(e) else float('inf')), n_shift + 1
    sample['oracle_R'] = np.stack(sample['oracle_R'])
    return dict(worst, shift=shift, shift_cases=n_shift, cases=cases), sample
