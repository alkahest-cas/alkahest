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


@pytest.mark.parametrize(
    ("src", "hi"),
    [
        ("(exp(-x) - exp(-2*x))/x", "oo"),
        ("(exp(-x) - exp(-3*x))/x", "oo"),
        ("(exp(-x) - exp(-x^2))/x", "oo"),
        ("x^(-3/2)*(exp(-x) - exp(-2*x))", "oo"),
        ("atan(x)/x + x^(-3/2)*sqrt(1-x) - x^(-3/2)", "1"),
    ],
)
def test_a_divergent_term_of_a_convergent_sum_is_not_e_int_005(P, src, hi):
    """Each converges; a term diverging at 0 proves nothing about the sum."""
    x = P.symbol("x")
    f = ak.parse(src, P)
    upper = P.pos_infinity() if hi == "oo" else P.integer(int(hi))
    code = None
    try:
        ak.integrate(f, x, P.integer(0), upper)
    except ak.IntegrationError as e:
        code = e.code
    assert code != "E-INT-005", src


def test_log_of_zero_at_an_endpoint_is_not_a_value(P):
    """``∫₀ᵗ dx/x`` used to return ``log(t) − log(0)``."""
    x, t = P.symbol("x"), P.symbol("t")
    with pytest.raises(ak.AlkahestError):
        ak.integrate(1 / x, x, P.integer(0), t)
