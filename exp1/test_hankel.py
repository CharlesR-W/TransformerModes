"""Gates G1 (analytic fixtures) and the harness checks on tiny random checkpoints of the three architectures."""
import numpy as np
import pytest
import torch

import hankel


def linear_system(k=5, d=7, seed=0):
    g = torch.Generator().manual_seed(seed)
    A = 0.5 * torch.randn(k, k, generator=g, dtype=torch.float64)
    B = torch.randn(k, d, generator=g, dtype=torch.float64)
    C = torch.randn(d, k, generator=g, dtype=torch.float64)
    Dm = torch.randn(d, d, generator=g, dtype=torch.float64)
    return A, B, C, Dm


def states(A, B, seq):  # memory after each input, zero start
    m, out = torch.zeros(A.shape[0], dtype=torch.float64), []
    for x in seq:
        m = A @ m + B @ x
        out.append(m)
    return torch.stack(out)


def linear_replay(A, B, C, Dm):
    def replay(seqs):
        return torch.stack([C @ states(A, B, s[:-1])[-1] + Dm @ s[-1] for s in seqs])
    return replay


def fixture_table(replay, d=7, n_rows=9, P=6, seed=1):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(3, 12, d, generator=g, dtype=torch.float64)
    X[:, 0] = X[0, 0]  # shared separator input
    rows = [(doc, t) for doc in range(3) for t in (2, 5, 9)][:n_rows]
    probes = torch.randn(P, d, generator=g, dtype=torch.float64)
    D, W0 = hankel.response_table(replay, lambda r: X[r[0]][:r[1] + 1], rows, probes, token_budget=40, origin=X[0, :1])
    return X, rows, probes, D.double(), W0


def test_linear_gram_is_analytic_and_blind_direction_needs_two_steps():
    A, B, C, Dm = linear_system()
    v = torch.zeros(5, dtype=torch.float64)
    v[0] = 1.0
    C[:, 0] = 0  # state direction 0 is invisible at one step ...
    A[1, 0] = 1.3  # ... and feeds direction 1, so C A v != 0: visible at two steps
    assert (C @ v).abs().max() == 0 and (C @ A @ v).abs().max() > 0.1
    X, rows, probes, D, _ = fixture_table(linear_replay(A, B, C, Dm))
    M = torch.stack([states(A, B, X[d][:t + 1])[-1] for d, t in rows])
    m0 = states(A, B, X[0][:1])[-1]
    want = (M - m0) @ C.T @ C @ (M - m0).T  # identical for every probe
    G, _ = hankel.grams(D.float(), torch.zeros(len(probes), 7), probes.float(), {'A': list(range(6))}, [True] * len(rows))
    assert np.allclose(G['A/D_dot'], want.numpy(), rtol=1e-4, atol=1e-4)
    assert np.linalg.matrix_rank(G['A/D_dot'], tol=1e-6 * G['A/D_dot'].max()) <= 4  # one of five directions unseen
    # every probe gives the same D in a linear system: the probe-averaged Gram equals the full one
    assert np.allclose(G['A/D_mean'], G['A/D_dot'], rtol=1e-4, atol=1e-4)


def test_bilinear_fixture_has_probe_by_state_interaction():
    A, B, C, Dm = linear_system()
    v = torch.arange(1.0, 8.0, dtype=torch.float64)
    Q = torch.randn(5, 7, generator=torch.Generator().manual_seed(3), dtype=torch.float64)

    def replay(seqs):  # y = (m^T Q a) v + a
        return torch.stack([(states(A, B, s[:-1])[-1] @ Q @ s[-1]) * v + s[-1] for s in seqs])
    X, rows, probes, D, W0 = fixture_table(replay)
    M = torch.stack([states(A, B, X[d][:t + 1])[-1] for d, t in rows])
    m0 = states(A, B, X[0][:1])[-1]
    coef = (M - m0) @ Q @ probes.T  # [N, P]
    want = (coef @ coef.T) * (v @ v) / len(probes)
    G, _ = hankel.grams(D.float(), W0.float(), probes.float(), {'A': list(range(6))}, [True] * len(rows))
    assert np.allclose(G['A/D_dot'], want.numpy(), rtol=1e-4, atol=1e-4)
    assert not np.allclose(G['A/D_mean'], G['A/D_dot'], rtol=0.05)  # a probe-ignoring harness would fail here
    assert torch.allclose(W0.double(), (m0 @ Q @ probes.T)[:, None] * v, atol=1e-5)


def test_design_is_balanced_and_disjoint():
    for stage in ('pilot', 'full'):
        plan = hankel.design(stage)
        bal = [r for r, b in zip(plan['rows'], plan['balanced']) if b]
        assert len(bal) == 64 * len(plan['row_docs']) and len(set(plan['rows'])) == len(plan['rows'])
        assert not {d for d, _ in plan['probes']} & set(plan['row_docs'])
        assert len(set(plan['probes'])) == len(plan['probes']) and min(t for _, t in plan['probes']) >= 16
        assert not set(plan['banks']['A']) & set(plan['banks']['B'])
        assert {d for d, _ in [plan['probes'][i] for i in plan['banks']['A']]} <= {24, 25, 26, 27}
    assert hankel.design('pilot')['probes'] == hankel.design('pilot')['probes']


def tiny(kind):
    from transformers import GPTNeoXConfig, MambaConfig, OlmoConfig, AutoModelForCausalLM
    torch.manual_seed(0)
    cfg = dict(
        pythia=lambda: GPTNeoXConfig(vocab_size=97, hidden_size=32, num_hidden_layers=3, num_attention_heads=4,
                                     intermediate_size=64, max_position_embeddings=64, use_parallel_residual=True),
        olmo=lambda: OlmoConfig(vocab_size=97, hidden_size=32, num_hidden_layers=3, num_attention_heads=4,
                                intermediate_size=64, max_position_embeddings=64),
        mamba=lambda: MambaConfig(vocab_size=97, hidden_size=32, num_hidden_layers=3, state_size=4),
    )[kind]()
    model = AutoModelForCausalLM.from_config(cfg).eval()
    return model, dict(hankel.CHECKPOINTS[kind], sep=0, blocks=(0, 2), token_budget=300)


@pytest.mark.parametrize('kind', ['pythia', 'olmo', 'mamba'])
def test_run_unit_passes_gates_on_tiny_checkpoint(kind):
    model, meta = tiny(kind)
    g = np.random.default_rng(0)
    docs = {d: g.integers(1, 97, size=24).tolist() for d in range(4)}
    cfg = dict(row_docs=(0, 1), per_bank=6, weights=('init',))
    plan = hankel.design(cfg, length=24, cut_step=4, dense_to=12, probe_from=3, bank_docs={'A': (2,), 'B': (3,)})
    saved = {}
    m = hankel.run_unit(model, meta, docs, plan, save=lambda name, arrays: saved.__setitem__(name, arrays),
                        reload=saved.__getitem__, log=lambda *a: None, device='cpu')
    for b, info in m['blocks'].items():
        assert info['gates']['passed'], (kind, b, info['gates'])
        assert info['gates']['separator_input_spread'] < 1e-5
        assert info['gates']['shift_cases'] >= 1 and {c['cut'] for c in info['gates']['cases']} >= {0, 1, 4, 24}
    assert set(m['bank_distinct_token_ids']) == {'A', 'B'}
    G = saved['block02']
    N = len(plan['rows'])
    assert G['A/D_dot'].shape == (N, N) and np.isfinite(G['A/D_dot']).all()
    # the Gram matrix is rebuilt from the stored float16 D
    D = saved['block02_D']['D'].astype(np.float64)
    A = plan['banks']['A']
    want = np.einsum('pad,qad->pq', D[:, A], D[:, A]) / len(A)
    assert np.allclose(G['A/D_dot'], want, rtol=5e-3, atol=1e-3 * want.max())
    # W = D + W0; the write Gram follows from the audit inputs alone
    keep = np.flatnonzero(plan['balanced'])
    W = D[keep][:, A] + saved['block02_audit']['W0'][A][None]
    assert G['A/W_dot'].shape == (len(keep), len(keep)) and G['A/W_dot'].dtype == np.float32
    assert np.allclose(G['A/W_dot'], np.einsum('pad,qad->pq', W, W) / len(A), rtol=5e-3, atol=1e-3 * want.max())
    # the response really depends on the prefix and on the probe
    assert G['norms'].min() > 0 and not np.allclose(G['A/D_mean'], G['A/D_dot'][np.ix_(keep, keep)], rtol=0.01)


def test_harness_fails_when_replay_is_wrong():
    model, meta = tiny('pythia')
    ids = torch.arange(1, 9)
    X, Y = hankel.record(model, meta, ids, [2])
    replay = hankel.OneBlock(model, meta, 1)  # the wrong block
    y = replay(X[2][None, :5])[0]
    assert hankel.rel(y - X[2][4], Y[2][4] - X[2][4]) > 0.1


def run_tiny(kind='pythia', **patch):
    model, meta = tiny(kind)
    g = np.random.default_rng(0)
    docs = {d: g.integers(1, 97, size=24).tolist() for d in range(4)}
    plan = hankel.design(dict(row_docs=(0, 1), per_bank=6, weights=('init',)), length=24, cut_step=4, dense_to=12,
                         probe_from=3, bank_docs={'A': (2,), 'B': (3,)})
    saved = {}
    save = patch.get('save', lambda name, arrays: saved.__setitem__(name, arrays))
    return hankel.run_unit(model, meta, docs, plan, save=lambda n, a: save(n, a, saved) if 'save' in patch else save(n, a),
                           reload=saved.__getitem__, log=lambda *a: None, device='cpu', blocks=[2])


def test_gates_fail_on_nan_oracle(monkeypatch):
    real = hankel.oracle
    monkeypatch.setattr(hankel, 'oracle', lambda *a, **k: real(*a, **k) * float('nan'))
    assert not run_tiny()['passed']


def test_gates_fail_on_wrong_origin(monkeypatch):
    real = hankel.oracle

    def off(model, meta, block, prefix_ids, probes):  # a 10% error in the origin write only
        y = real(model, meta, block, prefix_ids, probes)
        return y + 0.1 * (y - probes) if len(prefix_ids) == 1 else y
    monkeypatch.setattr(hankel, 'oracle', off)
    m = run_tiny()
    assert not m['passed'] and m['blocks'][2]['gates']['origin_W'] > 0.05


def test_storage_gate_reads_what_was_saved():
    def save(name, arrays, saved):
        saved[name] = {k: np.zeros_like(v) for k, v in arrays.items()} if name.endswith('_D') else arrays
    m = run_tiny(save=save)
    assert not m['passed'] and m['blocks'][2]['gates']['store'] > 0.5


def test_nonfinite_response_is_refused():
    D = torch.ones(3, 2, 4)
    D[1, 1, 0] = float('nan')
    with pytest.raises(FloatingPointError):
        hankel.grams(D, torch.zeros(2, 4), torch.zeros(2, 4), {'A': [0, 1]}, [True] * 3)


def test_dead_probe_is_dropped_from_equalised_kernel():
    D = torch.zeros(2, 2, 3)
    D[0, 0, 0] = D[1, 0, 1] = 2.0  # probe 1 gives no response at all
    G, stats = hankel.grams(D, torch.zeros(2, 3), torch.zeros(2, 3), {'A': [0, 1]}, [True, True])
    assert stats['eq_dropped_probes'] == {'A': 1} and np.allclose(np.diag(G['A/D_eq']), 1.0)


def test_init_load_is_float32_even_if_config_declares_half():
    from transformers import GPTNeoXConfig
    cfg = GPTNeoXConfig(vocab_size=97, hidden_size=32, num_hidden_layers=2, num_attention_heads=4, intermediate_size=64,
                        torch_dtype='float16')
    model = hankel.load(hankel.CHECKPOINTS['pythia'], 'init', device='cpu', config=cfg)
    meta = dict(hankel.CHECKPOINTS['pythia'], blocks=(1,))
    X, Y = hankel.record(model, meta, torch.arange(1, 9), [1])
    y = hankel.OneBlock(model, meta, 1)(X[1][None, :5])[0]
    assert hankel.rel(y, Y[1][4]) < 1e-5
