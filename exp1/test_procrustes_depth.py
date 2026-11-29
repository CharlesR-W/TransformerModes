"""Tests of exp1/procrustes_depth.py (SPEC_DEPTH_PROCRUSTES.md) and of the release gate for its pack.

    cd exp1 && uv run --with numpy --with pytest python -m pytest -q --basetemp=/data/tmp/<dir> test_procrustes_depth.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "site"))
import procrustes_depth as pd  # noqa: E402


def orthonormal_modes(rng, L=5, N=40, k=4):
    """(L, N, k) with mean zero at every layer and orthonormal columns over all entries, like the release's modes."""
    X = rng.standard_normal((L, N, k))
    X -= X.mean(1, keepdims=True)
    q, _ = np.linalg.qr(X.reshape(-1, k))
    return q.reshape(L, N, k)


def random_orthogonal(rng, k, reflect=False):
    q, r = np.linalg.qr(rng.standard_normal((k, k)))
    q = q * np.sign(np.diag(r))
    if reflect and np.linalg.det(q) > 0:
        q[:, 0] *= -1
    return q


@pytest.mark.parametrize("reflect", [False, True])
def test_polar_recovers_a_planted_rotation_or_reflection(reflect):
    rng = np.random.default_rng(1)
    XA = orthonormal_modes(rng)
    Q = random_orthogonal(rng, 4, reflect)
    XB = XA @ Q.T                      # so XB Q = XA
    R, s = pd.polar(XB, XA)
    assert np.allclose(R, Q, atol=1e-10)
    assert np.allclose(s, 1, atol=1e-10)
    num, da, db = pd.parts(XB, XA, R)
    assert num.sum() < 1e-20
    ho = pd.ratios(*pd.held_out(XB, XA, *pd.halves(XA.shape[1])))
    assert ho["ref_pythia"]["stacked"] < 1e-18


def test_polar_is_the_least_squares_optimum():
    rng = np.random.default_rng(2)
    XA, XB = orthonormal_modes(rng), orthonormal_modes(rng)
    R, _ = pd.polar(XB, XA)
    best = pd.parts(XB, XA, R)[0].sum()
    for _ in range(200):
        Q = random_orthogonal(rng, 4, reflect=bool(rng.integers(2)))
        assert pd.parts(XB, XA, Q)[0].sum() >= best - 1e-12


def test_identities_with_orthonormal_modes():
    rng = np.random.default_rng(3)
    XA, XB = orthonormal_modes(rng), orthonormal_modes(rng)
    R, s = pd.polar(XB, XA)
    res = pd.ratios(*pd.parts(XB, XA, R))
    assert res["ref_pythia"]["stacked"] == pytest.approx(2 - 2 * s.mean(), abs=1e-12)
    assert res["ref_olmo"]["stacked"] == pytest.approx(2 - 2 * s.mean(), abs=1e-12)
    # mean(s^2) is the stacked subspace overlap |A'B|_F^2 / k
    a, b = XA.reshape(-1, 4), XB.reshape(-1, 4)
    assert (s ** 2).mean() == pytest.approx(np.linalg.norm(a.T @ b) ** 2 / 4, abs=1e-12)
    # the reverse fit is the transpose, with the same numerator
    R2, _ = pd.polar(XA, XB)
    assert np.allclose(R2, R.T, atol=1e-10)


def test_halves_are_disjoint_sorted_and_cover():
    h1, h2 = pd.halves(101)
    assert len(h1) == 50 and len(h2) == 51
    assert np.all(np.diff(h1) > 0) and np.all(np.diff(h2) > 0)
    assert sorted(np.concatenate([h1, h2]).tolist()) == list(range(101))
    assert np.array_equal(h1, pd.halves(101)[0])


def test_same_id_permutations_keep_ids_and_are_deterministic():
    ids = np.array([5, 7, 5, 9, 7, 5, 11, 7])
    perms, movable = pd.same_id_perms(ids)
    assert movable == pytest.approx(6 / 8)
    assert len(perms) == pd.N_DRAWS
    for p in perms:
        assert np.array_equal(ids[p], ids)
        assert sorted(p.tolist()) == list(range(len(ids)))
        assert p[3] == 3 and p[6] == 6            # ids occurring once never move
    again, _ = pd.same_id_perms(ids)
    assert all(np.array_equal(a, b) for a, b in zip(perms, again))


def test_ratios_handle_empty_layers():
    num, da, db = np.array([1.0, 0.0]), np.array([2.0, 0.0]), np.array([4.0, 1.0])
    r = pd.ratios(num, da, db)
    assert r["ref_pythia"]["layers"] == [0.5, None] and r["ref_pythia"]["stacked"] == 0.5
    assert r["ref_olmo"]["layers"] == [0.25, 0.0] and r["ref_olmo"]["stacked"] == pytest.approx(0.2)


# ------------------------------------------------------------------ the release gate (site/build_site.py)
def make_fit_pack(tmp, depth_meta_bytes=b'{"x": 1}'):
    import build_site as bs
    depth = tmp / "site_depth"; depth.mkdir()
    (depth / "meta.json").write_bytes(depth_meta_bytes)
    fit = tmp / "site_procrustes"; fit.mkdir()
    (fit / "procrustes.json").write_text("{}")
    (fit / "facts.json").write_text("{}")
    files = {k: dict(bytes=(fit / k).stat().st_size, sha256=bs.sha256_file(fit / k)) for k in ("facts.json", "procrustes.json")}
    meta = dict(depth_pack_meta_sha256=bs.sha256_file(depth / "meta.json"), files=files,
                code_sha256=pd.file_hash(Path(pd.__file__)), spec_sha256=pd.file_hash(pd.SPEC))
    (fit / "meta.json").write_text(json.dumps(meta))
    inv = {f"site_procrustes/{k}": bs.sha256_file(fit / k) for k in bs.FIT_FILES}
    audit = tmp / "audit_procrustes"; audit.mkdir()
    report = dict(passed=True, checks=[{"name": "x", "passed": True}], depth_pack_meta_sha256=meta["depth_pack_meta_sha256"],
                  inventory=dict(algorithm="sha256", files=inv, digest=bs.canonical_digest(inv)))
    (audit / "report.json").write_text(json.dumps(report))
    return bs, fit, audit / "report.json", depth


def test_gate_accepts_a_matching_pair(tmp_path):
    bs, fit, audit, depth = make_fit_pack(tmp_path)
    problems, _ = bs.procrustes_problems(fit, audit, depth)
    assert problems == []


def test_gate_refuses_another_depth_pack(tmp_path):
    bs, fit, audit, depth = make_fit_pack(tmp_path)
    (depth / "meta.json").write_bytes(b'{"x": 2}')           # a different (even if separately audited) depth pack
    problems, _ = bs.procrustes_problems(fit, audit, depth)
    assert any("another depth pack" in p for p in problems)
    assert any("fit audit was run against another depth pack" in p for p in problems)


def test_gate_refuses_a_changed_fit_file_or_failed_audit(tmp_path):
    bs, fit, audit, depth = make_fit_pack(tmp_path)
    (fit / "facts.json").write_text('{"changed": 1}')
    problems, _ = bs.procrustes_problems(fit, audit, depth)
    assert any("inventory" in p or "not as the fit audit verified" in p for p in problems)
    r = json.loads(audit.read_text()); r["passed"] = False; audit.write_text(json.dumps(r))
    problems, _ = bs.procrustes_problems(fit, audit, depth)
    assert any("did not pass" in p for p in problems)


def test_strip_fit():
    import build_site as bs
    t = "a<!--FIT-->b {{fact:x.depthfit.y}}<!--/FIT-->c<!--FIT-->d<!--/FIT-->"
    assert bs.strip_fit(t, False) == "ac"
    assert bs.strip_fit(t, True) == "ab {{fact:x.depthfit.y}}cd"


def test_gate_refuses_an_extra_nested_file(tmp_path):
    bs, fit, audit, depth = make_fit_pack(tmp_path)
    (fit / "sub").mkdir()
    (fit / "sub" / "extra.json").write_text("{}")
    problems, _ = bs.procrustes_problems(fit, audit, depth)
    assert any("sub/extra.json" in p for p in problems)
