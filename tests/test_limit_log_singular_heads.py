"""Limits through heads evaluated at their own singular points.

``lim_{x→1} k·(Ei(2·log x) − Ei(log x))`` came back as ``0``: plain
substitution gives ``Ei(0) − Ei(0)``, which folds to ``0`` as ``a − a``. The
true value is ``k·log 2`` (``Ei(w) = γ + log|w| + A(w)`` near ``w = 0``). The
same fold turned ``ψ(2x) − ψ(x)`` and ``Γ(2x) − Γ(x)`` at ``0⁺`` (true ``±∞``)
and ``ζ(1+x) − ζ(1+2x)`` at ``0`` (divergent) into ``0``.

Every answer here is checked against mpmath, evaluated close to the point at
high precision. ``MUST_ANSWER`` cases are the exact regrouping
``Σ cᵢ·f(qᵢ·w) = Σ cᵢ·log qᵢ`` for ``f`` in ``Ei, li, Ci, Chi``; the rest may
be refused, but a returned value must be right.
"""

from __future__ import annotations

import alkahest as ak
import pytest

mpmath = pytest.importorskip("mpmath")
mp = mpmath.mp

TIMEOUT = 300

# (expression, point, direction, numeric reference as a function of x)
MUST_ANSWER = [
    ("Ei(2*log(x)) - Ei(log(x))", 1, None, lambda x: mp.ei(2 * mp.log(x)) - mp.ei(mp.log(x))),
    ("Ei(2*x) - Ei(x)", 0, None, lambda x: mp.ei(2 * x) - mp.ei(x)),
    ("Ei(3*x) - Ei(x)", 0, "+", lambda x: mp.ei(3 * x) - mp.ei(x)),
    ("li(x) - Ei(2*log(x))", 1, None, lambda x: mp.li(x) - mp.ei(2 * mp.log(x))),
    ("Ei(-x) - Ei(x)", 0, None, lambda x: mp.ei(-x) - mp.ei(x)),
    ("Ci(2*x) - Ci(x)", 0, "+", lambda x: mp.ci(2 * x) - mp.ci(x)),
    ("Chi(x/2) - Chi(x) + x", 0, "+", lambda x: mp.chi(x / 2) - mp.chi(x) + x),
]

VALUE_OR_REFUSE = [
    ("li(x^2) - li(x)", 1, "+", lambda x: mp.li(x**2) - mp.li(x)),
    ("digamma(2*x) - digamma(x)", 0, "+", lambda x: mp.digamma(2 * x) - mp.digamma(x)),
    ("digamma(2*x) - digamma(x)", 0, "-", lambda x: mp.digamma(2 * x) - mp.digamma(x)),
    ("gamma(2*x) - gamma(x)", 0, "+", lambda x: mp.gamma(2 * x) - mp.gamma(x)),
    ("zeta(1+x) - zeta(1+2*x)", 0, "+", lambda x: mp.zeta(1 + x) - mp.zeta(1 + 2 * x)),
    ("x*gamma(x)", 0, "+", lambda x: x * mp.gamma(x)),
    ("x*digamma(x)", 0, "+", lambda x: x * mp.digamma(x)),
    ("loggamma(2*x) - loggamma(x)", 0, "+", lambda x: mp.loggamma(2 * x) - mp.loggamma(x)),
    ("log(sin(x)) - log(x)", 0, "+", lambda x: mp.log(mp.sin(x)) - mp.log(x)),
    ("atanh(1-x) - atanh(1-2*x)", 0, "+", lambda x: mp.atanh(1 - x) - mp.atanh(1 - 2 * x)),
]


def _limit(src, point, direction):
    p = ak.ExprPool()
    x = p.symbol("x")
    k = p.symbol("k")
    e = ak.parse(src, p, {"x": x, "k": k})
    pt = point if not isinstance(point, int) else p.integer(point)
    args = (e, x, pt) + ((direction,) if direction else ())
    return p, ak.limit(*args).value


def _reference(f, point, direction):
    """``f`` near the point, at 60 digits; the two one-sided values must agree
    for a two-sided limit. Returns a float, ``inf`` or ``-inf``."""
    mp.dps = 60
    try:
        sides = {"+": [1], "-": [-1], None: [1, -1]}[direction]
        vals = []
        for s in sides:
            near, nearer = (f(mp.mpf(point) + s * mp.mpf(h)) for h in ("1e-25", "1e-40"))
            if abs(nearer) > 1e8 and abs(nearer) > 10 * abs(near):
                vals.append(mp.inf if nearer > 0 else -mp.inf)
            else:
                assert abs(nearer - near) < 1e-12 * (1 + abs(near)), (near, nearer)
                vals.append(nearer)
        assert all(v == vals[0] or abs(v - vals[0]) < 1e-12 for v in vals), vals
        return float(vals[0]) if mp.isfinite(vals[0]) else vals[0]
    finally:
        mp.dps = 15


def _value(p, v):
    if v == p.pos_infinity():
        return mp.inf
    if str(v) in ("-∞", "(-1 * ∞)"):
        return -mp.inf
    return ak.eval_expr(v, {})


def _check(src, point, direction, f, must):
    want = _reference(f, point, direction)
    try:
        p, v = _limit(src, point, direction)
    except ak.AlkahestError:
        assert not must, f"{src} at {point}{direction or ''} was refused"
        return
    got = _value(p, v)
    if not mp.isfinite(want) or not mp.isfinite(got):
        assert got == want, f"{src} at {point}{direction or ''}: {v} vs {want}"
    else:
        assert abs(got - want) < 1e-10, f"{src} at {point}{direction or ''}: {v} vs {want}"


@pytest.mark.timeout(TIMEOUT)
@pytest.mark.parametrize(("src", "point", "direction", "f"), MUST_ANSWER)
def test_log_singular_regrouping_is_exact(src, point, direction, f):
    _check(src, point, direction, f, must=True)


@pytest.mark.timeout(TIMEOUT)
@pytest.mark.parametrize(("src", "point", "direction", "f"), VALUE_OR_REFUSE)
def test_singular_heads_give_the_value_or_a_refusal(src, point, direction, f):
    _check(src, point, direction, f, must=False)


@pytest.mark.timeout(TIMEOUT)
def test_symbolic_coefficient_is_k_log_2():
    p, v = _limit("k*(Ei(2*log(x)) - Ei(log(x)))", 1, None)
    k = p.symbol("k")
    got = ak.eval_expr(v, {k: 3.0})
    assert abs(got - 3 * float(mp.log(2))) < 1e-12, str(v)


# Review of the first version: a free parameter in the argument hid the
# singular point (the substituted `2·w·0` has no numeric value), and every row
# below came back as 0. `w` is declared positive, `y` is any real; the value is
# checked with w = 0.7, y = 1.3 (and k = 3). A refusal is allowed.
W, Y, K = 0.7, 1.3, 3.0
PARAMETRIC = [
    ("Ei(2*w*x) - Ei(w*x)", 0, "+", lambda x: mp.ei(2 * W * x) - mp.ei(W * x)),
    ("Ei(2*y*x) - Ei(y*x)", 0, "+", lambda x: mp.ei(2 * Y * x) - mp.ei(Y * x)),
    ("Ci(2*w*x) - Ci(w*x)", 0, "+", lambda x: mp.ci(2 * W * x) - mp.ci(W * x)),
    ("gamma(2*y*x) - gamma(y*x)", 0, "+", lambda x: mp.gamma(2 * Y * x) - mp.gamma(Y * x)),
    ("digamma(2*y*x) - digamma(y*x)", 0, "+", lambda x: mp.digamma(2 * Y * x) - mp.digamma(Y * x)),
    ("Ei(2*x + y*x) - Ei(x + y*x)", 0, "+", lambda x: mp.ei(2 * x + Y * x) - mp.ei(x + Y * x)),
    (
        "k*(Ei(2*y*log(x)) - Ei(y*log(x)))",
        1,
        None,
        lambda x: K * (mp.ei(2 * Y * mp.log(x)) - mp.ei(Y * mp.log(x))),
    ),
    (
        "hurwitz_zeta(2, x) - hurwitz_zeta(2, 2*x)",
        0,
        "+",
        lambda x: mp.zeta(2, x) - mp.zeta(2, 2 * x),
    ),
]


@pytest.mark.timeout(TIMEOUT)
@pytest.mark.parametrize(("src", "point", "direction", "f"), PARAMETRIC)
def test_a_parameter_does_not_hide_a_singular_point(src, point, direction, f):
    want = _reference(f, point, direction)
    p = ak.ExprPool()
    x, k = p.symbol("x"), p.symbol("k")
    w, y = p.symbol("w", "positive"), p.symbol("y")
    e = ak.parse(src, p, {"x": x, "k": k, "w": w, "y": y})
    args = (e, x, p.integer(point)) + ((direction,) if direction else ())
    try:
        v = ak.limit(*args).value
    except ak.AlkahestError:
        return
    if v == p.pos_infinity() or str(v) in ("-∞", "(-1 * ∞)"):
        got = mp.inf if v == p.pos_infinity() else -mp.inf
        assert got == want, f"{src}: {v} vs {want}"
        return
    got = ak.eval_expr(v, {w: W, y: Y, k: K})
    assert mp.isfinite(want), f"{src}: {v} vs {want}"
    assert abs(got - want) < 1e-10, f"{src}: {v} vs {want}"


@pytest.mark.timeout(TIMEOUT)
def test_tan_poles_do_not_cancel():
    p = ak.ExprPool()
    x = p.symbol("x")
    e = ak.parse("tan(x) - tan(2*x - pi/2)", p, {"x": x})
    half_pi = ak.parse("pi/2", p, {})
    try:
        v = ak.limit(e, x, half_pi, "-").value
    except ak.AlkahestError:
        return
    assert v == p.pos_infinity(), str(v)


@pytest.mark.timeout(TIMEOUT)
def test_lambert_wm1_difference_at_zero():
    # W₋₁(x) − W₋₁(2x) → −log 2 as x → 0⁻, but only like 1/log|x| — too
    # slowly for the numeric reference above, so the exact value is checked.
    p = ak.ExprPool()
    x = p.symbol("x")
    e = ak.parse("lambert_wm1(x) - lambert_wm1(2*x)", p, {"x": x})
    try:
        v = ak.limit(e, x, p.integer(0), "-").value
    except ak.AlkahestError:
        return
    assert abs(ak.eval_expr(v, {}) + float(mp.log(2))) < 1e-12, str(v)
