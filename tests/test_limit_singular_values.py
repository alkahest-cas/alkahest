"""Limits whose "value" was a singular node, a whole-period shift, and the
negative-ratio ``Ei`` identity with a real parameter.

Every answer is checked against mpmath at 60 digits near the point; a refusal
is allowed where noted, a wrong value never is.
"""

from __future__ import annotations

import alkahest as ak
import pytest

mpmath = pytest.importorskip("mpmath")
mp = mpmath.mp

TIMEOUT = 300
W = 0.7  # the value `w` (declared positive) takes in the references


def _limit(src, point, direction, **domains):
    p = ak.ExprPool()
    x = p.symbol("x")
    syms = {"x": x}
    for name, dom in domains.items():
        syms[name] = p.symbol(name, dom) if dom else p.symbol(name)
    e = ak.parse(src, p, syms)
    pt = ak.parse(str(point), p, {})
    args = (e, x, pt) + ((direction,) if direction else ())
    return p, syms, ak.limit(*args).value


def _reference(f, point, direction):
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
        assert all(v == vals[0] for v in vals) or all(
            mp.isfinite(v) and abs(v - vals[0]) < 1e-12 for v in vals
        ), vals
        return vals[0]
    finally:
        mp.dps = 15


def _number(p, syms, v):
    if v == p.pos_infinity():
        return mp.inf
    if str(v) in ("-∞", "(-1 * ∞)"):
        return -mp.inf
    env = {syms[k]: W for k in syms if k == "w"}
    return ak.eval_expr(v, env)


# `0^w` for `w > 0` is `0`; `simplify` keeps it, and the singular-point check
# took `Ei(0^w)` for an unknown argument. Each of these returned the
# substituted form itself as the "limit" (`Ei(0^w)`, `gamma(0^w)`, ...).
ZERO_POWER = [
    ("Ei(x^w)", lambda x: mp.ei(x**W)),
    ("gamma(x^w)", lambda x: mp.gamma(x**W)),
    ("digamma(x^w)", lambda x: mp.digamma(x**W)),
    ("log(x^w)", lambda x: mp.log(x**W)),
    ("Ei(2*x^w)", lambda x: mp.ei(2 * x**W)),
    ("li(1 + x^w)", lambda x: mp.li(1 + x**W)),
    ("Ei(sin(x)^w)", lambda x: mp.ei(mp.sin(x) ** W)),
    ("gamma(x^w) - gamma(2*x^w)", lambda x: mp.gamma(x**W) - mp.gamma(2 * x**W)),
    ("x^(-w)", lambda x: x ** (-W)),
]


@pytest.mark.timeout(TIMEOUT)
@pytest.mark.parametrize(("src", "f"), ZERO_POWER)
def test_a_zero_power_is_not_hidden_from_the_singular_check(src, f):
    want = _reference(f, 0, "+")
    try:
        p, syms, v = _limit(src, 0, "+", w="positive")
    except ak.AlkahestError:
        return
    assert "0^" not in str(v), f"{src}: {v} is not a value"
    got = _number(p, syms, v)
    if not mp.isfinite(want) or not mp.isfinite(got):
        assert got == want, f"{src}: {v} vs {want}"
    else:
        assert abs(got - want) < 1e-10, f"{src}: {v} vs {want}"


@pytest.mark.timeout(TIMEOUT)
def test_a_zero_power_folds_only_for_a_positive_exponent():
    p, _, v = _limit("x^w", 0, "+", w="positive")
    assert v == p.integer(0), str(v)
    p, _, v = _limit("3*x^w + 1", 0, "+", w="positive")
    assert v == p.integer(1), str(v)
    # `0^n` with `n >= 0` is `1` at `n = 0`; with `y` real it may be a pole.
    # Neither is a value until the sign is stated.
    for src, name, dom in [
        ("x^n", "n", "nonnegative"),
        ("x^y", "y", None),
        ("Ei(x^y)", "y", None),
    ]:
        with pytest.raises(ak.AlkahestError):
            _limit(src, 0, "+", **{name: dom})


# A whole-period shift is an identity: `tan(x + kπ) = tan x`,
# `sec(x + π) = −sec x`. Substitution sees two poles; the limit is 0.
PERIOD = [
    ("tan(x) - tan(x + pi)", "pi/2", None),
    ("tan(x) - tan(x - pi)", "pi/2", "+"),
    ("tan(x) - tan(x - 2*pi)", "pi/2", "-"),
    ("cot(x) - cot(x + pi)", "0", "+"),
    ("sec(x) + sec(x + pi)", "pi/2", "-"),
    ("csc(x) + csc(x + 3*pi)", "0", "+"),
]


@pytest.mark.timeout(TIMEOUT)
@pytest.mark.parametrize(("src", "point", "direction"), PERIOD)
def test_a_period_shift_cancels(src, point, direction):
    p, _, v = _limit(src, point, direction)
    assert v == p.integer(0), f"{src}: {v}"


# Near misses: half a period is not a period, and `sec` changes sign.
PERIOD_NEAR_MISS = [
    ("tan(x) - tan(x + pi/2)", "pi/2", "-", lambda x: mp.tan(x) - mp.tan(x + mp.pi / 2)),
    ("sec(x) - sec(x + pi)", "pi/2", "-", lambda x: mp.sec(x) - mp.sec(x + mp.pi)),
    ("tan(x) + tan(x - 2*pi)", "pi/2", "-", lambda x: mp.tan(x) + mp.tan(x - 2 * mp.pi)),
]


@pytest.mark.timeout(TIMEOUT)
@pytest.mark.parametrize(("src", "point", "direction", "f"), PERIOD_NEAR_MISS)
def test_a_shift_that_is_not_a_period_does_not_cancel(src, point, direction, f):
    mp.dps = 60
    want = _reference(f, mp.pi / 2, direction)
    try:
        p, syms, v = _limit(src, point, direction)
    except ak.AlkahestError:
        return
    assert v != p.integer(0), src
    assert _number(p, syms, v) == want, f"{src}: {v} vs {want}"


@pytest.mark.timeout(TIMEOUT)
@pytest.mark.parametrize("direction", ["+", "-", None])
def test_negative_ratio_ei_with_a_positive_parameter(direction):
    # `w·x` is real, and Ei = γ + log|·| + A on both sides of 0.
    _, _, v = _limit("Ei(-w*x) - Ei(w*x)", 0, direction, w="positive")
    assert ak.eval_expr(v, {}) == 0.0, str(v)
    want = _reference(lambda x: mp.ei(-2 * W * x) - mp.ei(W * x), 0, direction)
    p, syms, v = _limit("Ei(-2*w*x) - Ei(w*x)", 0, direction, w="positive")
    assert abs(_number(p, syms, v) - want) < 1e-10, str(v)


@pytest.mark.timeout(TIMEOUT)
@pytest.mark.parametrize(
    ("src", "dom"),
    [
        ("Ei(-w*x) - Ei(w*x)", "nonzero"),  # may be non-real
        ("Ei(-w*x) - Ei(w*x)", None),  # may be 0: undefined everywhere
        ("Ci(-w*x) - Ci(w*x)", "positive"),  # Ci is complex for a negative argument
    ],
)
def test_negative_ratio_declines_without_a_real_nonzero_parameter(src, dom):
    with pytest.raises(ak.AlkahestError):
        _limit(src, 0, "+", w=dom)
