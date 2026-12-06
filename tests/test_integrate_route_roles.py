"""Integrator routing: exact rewrites keep the caller's standing; divergence is a verdict.

* ``exp(c·log u) = u**c`` and ``log(exp u) = u`` are identities, so an integrand
  spelled with them must integrate exactly as its normal form does.  The
  normal form used to be integrated as an anonymous sub-problem, which skips
  the passes that run only on the caller's integrand (pre-normalisation, the
  radical-pair and sine substitutions, the composite special-function pass),
  so every case below came back ``E-INT-001`` while its normal form solved.
* A definite integral that provably diverges is reported as ``E-INT-005``,
  not as ``E-INT-001`` ("no method could decide it — try an equivalent form").

Antiderivatives are checked by central differences, never by their spelling.
"""

from __future__ import annotations

import alkahest as ak
import pytest


def _check_antiderivative(F, f, var, env, xs=(0.37, 0.91, 1.42, 2.17)):
    for xv in xs:
        h = 1e-6
        e1, e0, ex = dict(env), dict(env), dict(env)
        e1[var], e0[var], ex[var] = xv + h, xv - h, xv
        d = (ak.eval_expr(F, e1) - ak.eval_expr(F, e0)) / (2 * h)
        fv = ak.eval_expr(f, ex)
        assert abs(d - fv) <= 1e-5 * (1 + abs(fv)), (str(F), xv, d, fv)


@pytest.fixture
def P():
    return ak.ExprPool()


def test_exp_log_spelling_reaches_the_parametric_closed_form(P):
    k, m = P.symbol("k"), P.symbol("m")
    f = 1 / (ak.exp(2 * ak.log(k)) + m**2)
    F = ak.integrate(f, k).value
    _check_antiderivative(F, f, k, {m: 1.3})


def test_exp_log_spelling_reaches_prenormalisation(P):
    x = P.symbol("x")
    f = ak.exp(2 * ak.log(x)) * ak.exp(x) * ak.sin(x) ** 2
    F = ak.integrate(f, x).value
    _check_antiderivative(F, f, x, {})


def test_log_exp_spelling_reaches_prenormalisation(P):
    x = P.symbol("x")
    f = ak.log(ak.exp(x)) ** 2 * ak.exp(x) * ak.sin(x) ** 2
    F = ak.integrate(f, x).value
    _check_antiderivative(F, f, x, {})


def test_log_exp_spelling_reaches_the_radical_pair(P):
    x = P.symbol("x")
    f = ak.asin(ak.sqrt(ak.log(ak.exp(x))) - ak.sqrt(x + 1))
    F = ak.integrate(f, x).value
    _check_antiderivative(F, f, x, {}, xs=(0.21, 0.55, 1.3))


def test_a_proved_divergence_is_e_int_005(P):
    x = P.symbol("x")
    pos = P.pos_infinity()
    with pytest.raises(ak.IntegrationError) as excinfo:
        ak.integrate(1 / x**2, x, P.integer(-1) * pos, pos)
    assert excinfo.value.code == "E-INT-005"
    assert "diverges" in str(excinfo.value)
    assert "principal value" in (excinfo.value.remediation or "")


_ENDPOINT_CASES = [
    # (integrand, lower, upper, mpmath integrand)
    ("(exp(-x) - exp(-2*x))/x", "0", "oo", lambda m, x: (m.exp(-x) - m.exp(-2 * x)) / x),
    ("(exp(-x) - exp(-3*x))/x", "0", "oo", lambda m, x: (m.exp(-x) - m.exp(-3 * x)) / x),
    ("(exp(-x) - exp(-x^2))/x", "0", "oo", lambda m, x: (m.exp(-x) - m.exp(-(x**2))) / x),
    (
        "x^(-3/2)*(exp(-x) - exp(-2*x))",
        "0",
        "oo",
        lambda m, x: x**-1.5 * (m.exp(-x) - m.exp(-2 * x)),
    ),
    (
        "atan(x)/x + x^(-3/2)*sqrt(1-x) - x^(-3/2)",
        "0",
        "1",
        lambda m, x: m.atan(x) / x + x**-1.5 * (m.sqrt(1 - x) - 1),
    ),
    ("(exp(-x) - exp(-2*x))/x", "0", "1", lambda m, x: (m.exp(-x) - m.exp(-2 * x)) / x),
    ("(exp(-x) - exp(-2*x))/x", "0", "t", lambda m, x: (m.exp(-x) - m.exp(-2 * x)) / x),
    ("(x - 1)/log(x)", "0", "1", lambda m, x: (x - 1) / m.log(x)),
    ("(x - 1)/log(x)", "1/2", "1", lambda m, x: (x - 1) / m.log(x)),
    ("(cos(x) - cos(2*x))/x", "0", "1", lambda m, x: (m.cos(x) - m.cos(2 * x)) / x),
]


@pytest.mark.parametrize(("src", "lo", "hi", "mp_f"), _ENDPOINT_CASES)
def test_termwise_endpoint_singularities_give_the_value_or_a_refusal(P, src, lo, hi, mp_f):
    """Convergent integrals whose antiderivative is singular term by term at an
    endpoint: the right value, or a refusal — never ``E-INT-005`` and never the
    termwise endpoint values cancelled to a wrong number.  A symbolic upper
    bound ``t`` is checked at ``t = 1``."""
    mpmath = pytest.importorskip("mpmath")
    x, t = P.symbol("x"), P.symbol("t")
    f = ak.parse(src, P)
    bound = {"oo": P.pos_infinity(), "t": t}
    a = bound.get(lo) or ak.parse(lo, P)
    b = bound.get(hi) or ak.parse(hi, P)
    try:
        value = ak.integrate(f, x, a, b).value
    except ak.IntegrationError as e:
        code = e.code
        assert code != "E-INT-005", src
        return
    got = ak.eval_expr(value, {t: 1.0}) if hi == "t" else ak.eval_expr(value, {})
    upper = mpmath.inf if hi == "oo" else (1 if hi == "t" else mpmath.mpf(ak.eval_expr(b, {})))
    want = mpmath.quad(lambda s: mp_f(mpmath, s), [mpmath.mpf(ak.eval_expr(a, {})), upper])
    assert abs(got - float(want)) < 1e-8, (src, str(value), got, float(want))


def test_log_of_zero_at_an_endpoint_is_not_a_value(P):
    """``∫₀ᵗ dx/x`` used to return ``log(t) − log(0)``."""
    x, t = P.symbol("x"), P.symbol("t")
    with pytest.raises(ak.AlkahestError):
        ak.integrate(1 / x, x, P.integer(0), t)


@pytest.mark.parametrize(
    ("src", "lo", "hi", "mp_f"),
    [
        ("log(x*(1-x))", 0, 1, lambda m, x: m.log(x * (1 - x))),
        ("(exp(x) - exp(-x))/x", 0, 1, lambda m, x: (m.exp(x) - m.exp(-x)) / x),
    ],
)
def test_singular_endpoint_with_a_regroupable_limit_is_answered(P, src, lo, hi, mp_f):
    """Each antiderivative term is singular at an endpoint but their sum has a
    limit there: ``∫₀¹ log(x(1−x)) dx = −2``, ``∫₀¹ (eˣ − e^{−x})/x dx = 2·Shi(1)``."""
    mpmath = pytest.importorskip("mpmath")
    x = P.symbol("x")
    value = ak.integrate(ak.parse(src, P), x, P.integer(lo), P.integer(hi)).value
    want = mpmath.quad(lambda s: mp_f(mpmath, s), [lo, hi])
    assert abs(ak.eval_expr(value, {}) - float(want)) < 1e-8, (src, str(value))


@pytest.mark.parametrize("src", ["k*(x - 1)/log(x)", "a*(x - 1)/log(x)", "(x - 1)/(k*log(x))"])
def test_factored_endpoint_singularity_gives_the_value_or_a_refusal(P, src):
    """``k·(Ei(log 1) − Ei(2·log 1))`` is singular inside a product; main
    returned ``k·(Ei(log ½) − Ei(2·log ½))`` ≈ −0.26k for ``∫_{1/2}^1``
    (true ≈ 0.433k).  Checked at ``k = a = 3``."""
    mpmath = pytest.importorskip("mpmath")
    x = P.symbol("x")
    k = P.symbol("k")
    a = P.symbol("a")
    f = ak.parse(src, P)
    try:
        value = ak.integrate(f, x, P.rational(1, 2), P.integer(1)).value
    except ak.IntegrationError as e:
        code = e.code
        assert code != "E-INT-005", src
        return
    base = mpmath.quad(lambda s: (s - 1) / mpmath.log(s), [0.5, 1])
    want = base / 3 if "k*log" in src else 3 * base
    got = ak.eval_expr(value, {k: 3.0, a: 3.0})
    assert abs(got - float(want)) < 1e-8, (src, str(value))


@pytest.mark.parametrize("domain", ["complex", "nonzero"])
def test_a_complex_coefficient_is_not_regrouped_on_the_real_line(P, domain):
    """``Ei(w) = γ + log|w| + A(w)`` is a real-line identity: at ``c = i`` the
    integral is ``2i·Si(1)``, and the regrouping would be off by ``iπ``."""
    x = P.symbol("x")
    c = P.symbol("c", domain)
    f = (ak.exp(c * x) - ak.exp(-c * x)) / x
    with pytest.raises(ak.IntegrationError):
        ak.integrate(f, x, P.integer(0), P.integer(1))
