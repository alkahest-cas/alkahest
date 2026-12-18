"""Calogero–Sutherland (N particles on a ring of length 2π, pair potential
``λ(λ−1)c²/sin²(c r)`` with ``c = 1/2``) found by FEX itself.

The Jastrow factor ``∏|sin(c r_ij)|^λ`` is a pooled pair leaf with an inner
scale, ``Ps[logsin]``: ``v = λ Σ log|sin(c r_ij)| + β`` with ``λ`` and ``c``
both fitted. ``finalize_many_body`` proves it at fixed ``N`` (the pooled
symbolic-``N`` check, with the periodic boundary condition and the
coincidence condition decided by the symbolic verifier), and
``lift_many_body`` proves it for every ``N``. Near misses (a wrong scale, the
singular branch ``λ → 1 − λ``) must not be claimed.
"""

from __future__ import annotations

import math
from fractions import Fraction
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")

import alkahest as ak  # noqa: E402
from alkahest import fex  # noqa: E402  (needs numpy)

UNARY = [*fex.MANY_BODY_UNARY, "logsin"]
C = Fraction(1, 2)


def sutherland(n, lam=2):
    # c = 1/2: g c² / sin²(c r) with g = λ(λ − 1)
    g = lam * (lam - 1)
    return fex.Problem.many_body(n, 1, pair=lambda r: g * ak.sin(r / 2) ** -2 / 4)


def ring_points(k, n, rng, gap=0.15):
    out = []
    while len(out) < k:
        x = rng.uniform(0.0, 2 * math.pi, n)
        r = np.abs(x[:, None] - x[None, :])[np.triu_indices(n, 1)]
        if np.all(np.abs(np.sin(float(C) * r)) > gap):
            out.append(x)
    return np.array(out)


def energy(n, lam=2):
    return Fraction(lam * lam * n * (n * n - 1)) * C**2 / 6


def _finalize(prob, e, theta, n, shape="Ps", **kw):
    tpl = fex.Template.many_body(shape, n, 1, unary=UNARY)
    pts = ring_points(60, n, np.random.default_rng(1))
    res = SimpleNamespace(e=e, theta=np.asarray(theta, dtype=float))
    return fex.finalize_many_body(res, prob, template=tpl, points=pts, **kw)


def _conds(out):
    v = out["verification"]
    return {c["kind"]: c["status"] for c in v.get("conditions", [])}


@pytest.mark.parametrize("n", [3, 5, 12])
def test_sutherland_ground_state_is_proved_at_fixed_n(n):
    out = _finalize(sutherland(n), [UNARY.index("logsin")], [2.0, 0.0, 0.5], n)
    v = out["verification"]
    assert v["status"] == "exactly_verified", v
    assert v["method"] == "pooled_symbolic_n"
    assert str(out["energy"]) == str(energy(n))
    assert _conds(out) == {"coincidence": "proved", "boundary": "proved"}
    assert "ring" in v["domain"]


def test_sutherland_near_misses_are_not_claimed():
    n = 4
    ls = UNARY.index("logsin")
    # a wrong inner scale: not an eigenfunction at all
    out = _finalize(sutherland(n), [ls], [2.0, 0.0, 0.25], n)
    assert out["verification"]["status"] != "exactly_verified"
    assert out["energy"] is None
    # the singular branch lambda -> 1 - lambda = -1: the identity holds but
    # psi is not locally square integrable at coincidences
    out = _finalize(sutherland(n), [ls], [-1.0, 0.0, 0.5], n)
    v = out["verification"]
    assert v["status"] == "identity_verified", v
    assert v["identity"] == "exactly_verified"
    assert any(m.startswith("coincidence") for m in v["missing"])


def test_fex_finds_the_sutherland_ground_state():
    n = 4
    prob = sutherland(n)
    tpl = fex.Template.many_body("Ps", n, 1, unary=UNARY)
    rng = np.random.default_rng(7)
    pts = ring_points(120, n, rng)
    res = fex.solve_many_body(tpl, prob, pts, rng=rng)
    out = fex.finalize_many_body(res, prob, template=tpl, points=pts)
    assert out["verification"]["status"] == "exactly_verified", out["verification"]
    assert str(out["energy"]) == str(energy(n))


def test_sutherland_lifts_to_every_n():
    results = []
    for n in (3, 4, 5):
        prob = sutherland(n)
        out = _finalize(prob, [UNARY.index("logsin")], [2.0, 0.0, 0.5], n)
        assert out["verification"]["status"] == "exactly_verified"
        results.append((prob, out))
    lifted = fex.lift_many_body(results)
    assert lifted["status"] == "exactly_verified", lifted["verification"]
    conds = {c["kind"]: c["status"] for c in lifted["verification"]["conditions"]}
    assert conds["boundary"] == "proved"
