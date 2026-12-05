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
