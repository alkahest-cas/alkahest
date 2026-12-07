"""Smoke tests: one test per major subsystem so a broken build fails fast."""

import contextlib
import warnings

import alkahest
import pytest
from alkahest import (
    HAS_EGRAPH,
    ArbBall,
    ExprPool,
    MultiPoly,
    RationalFunction,
    UniPoly,
    compile_expr,
    cos,
    diff,
    eval_expr,
    exp,
    integrate,
    interval_eval,
    jit_is_available,
    latex,
    limit,
    log,
    parse,
    simplify,
    sin,
    to_lean,
    unicode_str,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def pool():
    return ExprPool()


# ---------------------------------------------------------------------------
# Core import and version
# ---------------------------------------------------------------------------


def test_import():
    assert alkahest is not None


def test_version():
    v = alkahest.version()
    assert isinstance(v, str)
    assert len(v) > 0


# ---------------------------------------------------------------------------
# Differentiation
# ---------------------------------------------------------------------------


def test_diff_sin():
    p = pool()
    x = p.symbol("x")
    r = diff(sin(x), x)
    # d/dx sin(x) = cos(x)
    assert r is not None
    assert r.value is not None
    assert len(r.steps) > 0


def test_diff_polynomial():
    p = pool()
    x = p.symbol("x")
    # d/dx x^3 = 3*x^2
    r = diff(x**3, x)
    assert r is not None
    assert r.value is not None


# ---------------------------------------------------------------------------
# Integration
# ---------------------------------------------------------------------------


def test_integrate_exp():
    p = pool()
    x = p.symbol("x")
    r = integrate(exp(x), x)
    assert r is not None
    assert r.value is not None


def test_integrate_constant():
    p = pool()
    x = p.symbol("x")
    five = p.integer(5)
    r = integrate(five, x)
    assert r is not None
    assert r.value is not None


def test_integrate_exact_verification_metadata():
    p = pool()
    x = p.symbol("x")
    r = integrate(x**2, x)

    assert r.verification["status"] == "exactly_verified"
    assert r.verification["evidence"] == "antiderivative_derivative_identity"
    assert r.verification["method"] == "in_kernel_symbolic_residual"
    assert r.verification["externally_verified"] is False


def test_non_integration_retains_derivation_verification_metadata():
    p = pool()
    x = p.symbol("x")

    verification = diff(x**2, x).verification
    assert verification["status"] == "certificate_available"
    assert verification["method"] == "derivation_log"


# ---------------------------------------------------------------------------
# Simplification (rule-based)
# ---------------------------------------------------------------------------


def test_simplify_zero():
    p = pool()
    x = p.symbol("x")
    zero = p.integer(0)
    r = simplify(x + zero)
    assert r.value == x


def test_simplify_trig_identity():
    """sin^2 + cos^2 = 1 via rule-based simplifier (or e-graph if available)."""
    p = pool()
    x = p.symbol("x")
    expr = sin(x) ** 2 + cos(x) ** 2
    if HAS_EGRAPH:
        from alkahest import simplify_egraph

        r = simplify_egraph(expr)
        # The e-graph should collapse this to 1
        assert r.value == p.integer(1)
    else:
        # Without e-graph, at least check that simplify runs without error
        r = simplify(expr)
        assert r.value is not None


# ---------------------------------------------------------------------------
# Expression parsing and pretty-printing
# ---------------------------------------------------------------------------


def test_parse_roundtrip():
    p = pool()
    x = p.symbol("x")
    e = parse("x^2 + 2*x + 1", p, {"x": x})
    assert e is not None


def test_latex_output():
    p = pool()
    x = p.symbol("x")
    out = latex(sin(x))
    assert "sin" in out.lower()


def test_unicode_output():
    p = pool()
    x = p.symbol("x")
    out = unicode_str(x**2)
    assert out is not None
    assert len(out) > 0


# ---------------------------------------------------------------------------
# JIT compiled evaluation / interpreter
# ---------------------------------------------------------------------------


def test_jit_is_available_returns_bool():
    assert isinstance(jit_is_available(), bool)


def test_compile_expr_constant():
    p = pool()
    five = p.integer(5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        f = compile_expr(five, [])
    assert abs(f([]) - 5.0) < 1e-10


def test_compile_expr_variable():
    p = pool()
    x = p.symbol("x")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        f = compile_expr(x**2, [x])
    assert abs(f([3.0]) - 9.0) < 1e-10


def test_eval_expr_basic():
    p = pool()
    x = p.symbol("x")
    result = eval_expr(x**2 + p.integer(1), {x: 3.0})
    assert abs(result - 10.0) < 1e-10


def test_compile_warns_when_jit_unavailable():
    """When JIT is not compiled in, compile_expr should emit a RuntimeWarning."""
    if jit_is_available():
        pytest.skip("JIT is available in this build — no fallback warning expected")
    p = pool()
    x = p.symbol("x")
    with pytest.warns(RuntimeWarning, match="not available"):
        compile_expr(x, [x])


# ---------------------------------------------------------------------------
# Polynomial subsystem
# ---------------------------------------------------------------------------


def test_unipoly_degree():
    p = pool()
    x = p.symbol("x")
    poly = UniPoly.from_symbolic(x**3 + p.integer(-2) * x + p.integer(1), x)
    assert poly.degree == 3


def test_unipoly_gcd():
    p = pool()
    x = p.symbol("x")
    a = UniPoly.from_symbolic(x**2 + p.integer(-1), x)
    b = UniPoly.from_symbolic(x + p.integer(-1), x)
    g = a.gcd(b)
    assert g is not None


def test_multipoly_total_degree():
    p = pool()
    x = p.symbol("x")
    y = p.symbol("y")
    mp = MultiPoly.from_symbolic(x**2 * y + x * y**2, [x, y])
    assert mp.total_degree == 3


def test_rational_function_normalization():
    p = pool()
    x = p.symbol("x")
    rf = RationalFunction.from_symbolic(x**2 + p.integer(-1), x + p.integer(-1), [x])
    # (x^2 - 1)/(x - 1) = x + 1
    assert rf is not None


# ---------------------------------------------------------------------------
# Ball arithmetic (Arb)
# ---------------------------------------------------------------------------


def test_arb_ball_construction():
    b = ArbBall(1.0, 1e-10)
    s = str(b)
    assert s is not None


def test_interval_eval_sin():
    p = pool()
    x = p.symbol("x")
    result = interval_eval(sin(x), {x: ArbBall(1.0, 1e-10)})
    assert result is not None


# ---------------------------------------------------------------------------
# Polynomial system solver (Gröbner; optional)
# ---------------------------------------------------------------------------


def test_solver_linear_system():
    try:
        from alkahest import solve
    except ImportError:
        pytest.skip("groebner feature not available")
    p = pool()
    x = p.symbol("x")
    y = p.symbol("y")
    neg_one = p.integer(-1)
    # x + y - 1 = 0,  x - y = 0  →  x = y = 0.5
    r = solve([x + y + neg_one, x + p.integer(-1) * y], [x, y])
    assert r is not None


# ---------------------------------------------------------------------------
# Lean 4 certificate export
# ---------------------------------------------------------------------------


def test_lean_export():
    p = pool()
    x = p.symbol("x")
    # to_lean takes an Expr, not a DerivedResult. A bare Expr whose default
    # simplification does real work (here `x + 0 → x` via add_zero) emits a
    # certificate of that derivation.
    lean = to_lean(x + p.integer(0))
    assert isinstance(lean, str)
    assert len(lean) > 0
    assert "add_zero" in lean or "simp" in lean


def test_lean_export_withholds_vacuous_identity():
    """Part C: a bare Expr the default simplifier leaves untouched has no
    derivation, so `to_lean` must not present `example : e = e := rfl` (which
    reads as a proven theorem). It refuses with E-CERT-001 instead."""
    p = pool()
    x = p.symbol("x")
    # `x**2` is already canonical (empty derivation log). The rewrite that would
    # touch `exp(log(x))` lives in `simplify_log_exp`, not the default set, so
    # the default simplifier also leaves it untouched.
    for expr in (x**2, exp(log(x))):
        with pytest.raises(alkahest.CertificateUnavailableError) as info:
            to_lean(expr)
        assert info.value.code == "E-CERT-001"


def test_lean_diff_export():
    p = pool()
    x = p.symbol("x")
    result = diff(x**3, x)
    lean = to_lean(result)
    assert "deriv (fun" in lean
    assert "deriv_pow" in lean
    assert "MeasureTheory" not in lean
    assert "sorry" not in lean
    assert "admit" not in lean
    # A monomial takes the power rule; the dense ℤ-polynomial fast path is for
    # a whole-input polynomial that is not a monomial.
    assert any(step["rule"] == "power_rule" for step in result.steps)
    poly = diff(x**3 + p.integer(2) * x, x)
    assert any(step["rule"] == "diff_univariate_poly" for step in poly.steps)
    lean = to_lean(poly)
    assert "deriv (fun" in lean
    assert "sorry" not in lean


def test_lean_integrate_certifies_via_ftc_derivative():
    """∫ f dx = F certifies via the derivative relation
    `HasDerivAt (fun x => F) f x`, never the false unwrapped equality `f = F`
    (e.g. `sin x = -cos x`)."""
    p = pool()
    x = p.symbol("x")
    r = integrate(sin(x), x)
    cert = r.certificate
    assert isinstance(cert, str)
    assert cert
    assert to_lean(r) == cert
    # The sound statement is the derivative relation, not `sin x = -cos x`.
    assert "HasDerivAt (fun" in cert
    assert "sorry" not in cert
    assert "admit" not in cert
    # Must never assert the false unwrapped integration equality.
    assert "Real.sin ((x : ℝ)) = " not in cert
    # Residual check still labels the antiderivative as exact.
    assert r.verification["status"] == "exactly_verified"


def test_lean_integrate_log_certifies_via_ftc():
    """∫ log x dx = x log x − x certifies via the FTC derivative of F."""
    p = pool()
    x = p.symbol("x")
    r = integrate(log(x), x)
    cert = r.certificate
    assert isinstance(cert, str)
    assert cert
    assert to_lean(r) == cert
    assert "HasDerivAt (fun" in cert
    assert "sorry" not in cert
    assert "admit" not in cert
    # `Real.log` differentiates wherever its argument is nonzero.
    assert "(h1 : (x : ℝ) ≠ 0)" in cert


def test_lean_integrate_cos_two_x_certifies_via_ftc():
    """∫ cos(2x) dx certifies: F = (1/2) sin(2x) is differentiated by
    `HasDerivAt.sin` of the linear inner argument."""
    p = pool()
    x = p.symbol("x")
    r = integrate(cos(2 * x), x)
    cert = r.certificate
    assert isinstance(cert, str)
    assert cert
    assert to_lean(r) == cert
    assert "HasDerivAt (fun" in cert
    assert "sorry" not in cert
    assert "admit" not in cert
    assert ".sin)" in cert


@contextlib.contextmanager
def _tactic_certificates():
    """Pin the tactic emitter: definite integrals default to the reflective
    kernel (`defint_sound`), and these tests check the tactic interval-FTC proof."""
    previous = alkahest.lean_certificate_mode()
    alkahest.set_lean_certificate_mode("tactic")
    try:
        yield
    finally:
        alkahest.set_lean_certificate_mode(previous)


def test_lean_definite_integral_cos_two_x_certificate():
    """∫₀¹ cos(2x) certifies via the interval FTC with HasDerivAt.sin of a
    linear inner, scaled by 1/2."""
    p = pool()
    x = p.symbol("x")
    r = integrate(cos(2 * x), x, p.integer(0), p.integer(1))
    with _tactic_certificates():
        cert = r.certificate
        assert to_lean(r) == cert
    assert isinstance(cert, str)
    assert cert
    assert "sorry" not in cert
    assert "admit" not in cert
    assert "intervalIntegral.integral_eq_sub_of_hasDerivAt" in cert


def test_lean_definite_log_positive_bounds_certificate():
    """∫_1^2 log x certifies via the interval FTC under 0 < 1, 0 < 2."""
    p = pool()
    x = p.symbol("x")
    r = integrate(log(x), x, p.integer(1), p.integer(2))
    with _tactic_certificates():
        cert = r.certificate
        assert to_lean(r) == cert
    assert isinstance(cert, str)
    assert cert
    assert "sorry" not in cert
    assert "admit" not in cert
    assert "intervalIntegral.integral_eq_sub_of_hasDerivAt" in cert
    assert "hasDerivAt_mul_log" in cert
    assert "intervalIntegrable_log" in cert


def test_lean_definite_log_certifies_integrable_zero_endpoint():
    """∫_0^1 log x is singular at 0 but integrable: `defint_open_sound` (F
    continuous at 0, log x ≤ 0 on (0, 1)). ∫_0^1 1/x is not, and withholds."""
    p = pool()
    x = p.symbol("x")
    r = integrate(log(x), x, p.integer(0), p.integer(1))
    assert r.certificate is not None
    assert "defint_open_sound" in r.certificate
    try:
        r = integrate(p.integer(1) / x, x, p.integer(0), p.integer(1))
    except Exception:  # integrate may itself refuse the divergent integral
        return
    with pytest.raises(alkahest.CertificateUnavailableError):
        to_lean(r)


def test_lean_int_x_log_x_certifies_but_diff_of_its_F_withholds():
    """∫ x log x certifies through the `HasDerivAt` emitter, whose final
    identity (`x² · x⁻¹ · ½ = x · ½`) is a `linear_combination` over
    `x * x⁻¹ = 1`. The rewrite-log certificate for d/dx of the same F still
    withholds: its n-ary inverse cancellation is beyond the step emitter.
    """
    p = pool()
    x = p.symbol("x")
    r = integrate(x * log(x), x)
    assert r.certificate
    assert "HasDerivAt (fun" in r.certificate
    dF = diff(r.value, x)
    assert dF.certificate is None
    with pytest.raises(alkahest.CertificateUnavailableError):
        to_lean(dF)


def test_lean_withholds_non_elementary_integrate_certificate():
    """An antiderivative with a special function no checker defines (here
    `∫ √(1+x³) dx`, an `EllipticF` answer) stays withheld rather than emitting
    an admission, and says why."""
    from alkahest import sqrt

    p = pool()
    x = p.symbol("x")
    r = integrate(sqrt(1 + x**3), x)
    assert r.certificate is None
    assert r.certificate_status["detail"] == "withheld_special_function"
    with pytest.raises(alkahest.CertificateUnavailableError):
        to_lean(r)


def test_lean_integrate_inv_x_via_log():
    """∫ x⁻¹ dx = log x certifies via `HasDerivAt.log` on `x ≠ 0`."""
    p = pool()
    x = p.symbol("x")
    r = integrate(x**-1, x)
    cert = r.certificate
    assert isinstance(cert, str)
    assert cert
    assert "sorry" not in cert
    assert to_lean(r) == cert
    # Default: the reflective kernel certificate on `x ≠ 0`.
    assert r.certificate_status["path"] == "kernel"
    assert "(h1 : (x : ℝ) ≠ 0)" in cert
    assert "integral_sound" in cert
    # The tactic emitter: `HasDerivAt.log` on the same hypothesis.
    alkahest.set_lean_certificate_mode("tactic")
    try:
        assert ".log h1" in r.certificate
        assert r.certificate_status["path"] == "tactic"
    finally:
        alkahest.set_lean_certificate_mode("auto")


def test_lean_integrate_x_neg_two_via_ftc():
    """∫ x⁻² dx = -x⁻¹ certifies via `HasDerivAt.inv` on `x ≠ 0`."""
    p = pool()
    x = p.symbol("x")
    r = integrate(x**-2, x)
    cert = r.certificate
    assert isinstance(cert, str)
    assert cert
    assert "sorry" not in cert
    assert "(h1 : (x : ℝ) ≠ 0)" in cert
    assert to_lean(r) == cert
    alkahest.set_lean_certificate_mode("tactic")
    try:
        assert ".inv h1" in r.certificate
    finally:
        alkahest.set_lean_certificate_mode("auto")


def test_lean_diff_tanh_certificate():
    """Pointwise d/dx tanh(x) certifies via sinh/cosh; tanh(x²) stays withheld."""
    from alkahest import tanh

    p = pool()
    x = p.symbol("x")
    r = diff(tanh(x), x)
    cert = r.certificate
    assert isinstance(cert, str)
    assert cert
    assert "sorry" not in cert
    assert "hasDerivAt_sinh" in cert
    assert "hasDerivAt_cosh" in cert
    assert "tanh_eq_sinh_div_cosh" in cert
    assert "cosh_sq_sub_sinh_sq" in cert
    assert "(hne : Real.cosh" not in cert
    assert r.verification["status"] == "certificate_available"

    assert diff(tanh(x**2), x).certificate is None


def test_lean_diff_sin_certificate_has_no_sorry():
    """B3: simple d/dx sin(x) emits Real.deriv_sin, not sorry."""
    p = pool()
    x = p.symbol("x")
    r = diff(sin(x), x)
    cert = r.certificate
    assert isinstance(cert, str)
    assert cert
    assert "sorry" not in cert
    assert "Real.deriv_sin" in cert
    assert r.verification["status"] == "certificate_available"


def test_lean_emits_chain_rule_composite_certificate():
    """Chain rule for f(x^n), f in {sin, cos, exp}, now emits a compiling cert."""
    p = pool()
    x = p.symbol("x")
    r = diff(sin(x**2), x)
    cert = r.certificate
    assert isinstance(cert, str)
    assert cert
    assert "sorry" not in cert
    assert "hasDerivAt_pow" in cert
    assert "(hg.sin).deriv" in cert
    assert r.verification["status"] == "certificate_available"


def test_lean_emits_chain_rule_linear_and_primitive_inners():
    """Chain rule for f(c*x), f(-x), f(g x) with g a pointwise primitive."""
    p = pool()
    x = p.symbol("x")

    cos_2x = diff(cos(2 * x), x)
    cert = cos_2x.certificate
    assert isinstance(cert, str)
    assert cert
    assert "sorry" not in cert
    assert "(hg.cos).deriv" in cert
    assert "const_mul" in cert or "mul_const" in cert

    exp_neg = diff(exp(-x), x)
    cert = exp_neg.certificate
    assert isinstance(cert, str)
    assert cert
    assert "sorry" not in cert
    assert "(hg.exp).deriv" in cert
    assert "hasDerivAt_neg" not in cert

    sin_cos = diff(sin(cos(x)), x)
    cert = sin_cos.certificate
    assert isinstance(cert, str)
    assert cert
    assert "sorry" not in cert
    assert "Real.hasDerivAt_cos" in cert
    assert "(hg.sin).deriv" in cert


def test_lean_withholds_chain_rule_log_composite():
    """Composite log(x^n) still routes through diff_log and stays withheld."""
    p = pool()
    x = p.symbol("x")
    r = diff(log(x**2), x)
    assert r.certificate is None
    assert r.verification["status"] == "unverified"


def test_lean_diff_x_squared_certificate():
    """d/dx x² must close coeff order (`2*x` vs `x*2`) without sorry."""
    p = pool()
    x = p.symbol("x")
    r = diff(x**2, x)
    cert = r.certificate
    assert isinstance(cert, str)
    assert cert
    assert "sorry" not in cert
    assert "deriv (fun" in cert


def test_lean_diff_x_inv_certificate():
    """d/dx x⁻¹ emits hasDerivAt_inv with an explicit x ≠ 0 binder."""
    p = pool()
    x = p.symbol("x")
    r = diff(x**-1, x)
    cert = r.certificate
    assert isinstance(cert, str)
    assert cert
    assert "sorry" not in cert
    assert "(hx : x ≠ 0)" in cert
    assert "hasDerivAt_inv" in cert
    assert r.verification["status"] == "certificate_available"


def test_lean_diff_x_neg_two_certificate():
    """d/dx x⁻² emits hasDerivAt_inv + HasDerivAt.pow with x ≠ 0."""
    p = pool()
    x = p.symbol("x")
    r = diff(x**-2, x)
    cert = r.certificate
    assert isinstance(cert, str)
    assert cert
    assert "sorry" not in cert
    assert "(hx : x ≠ 0)" in cert
    assert "hasDerivAt_inv" in cert
    assert "hinv.fun_pow 2" in cert
    assert r.verification["status"] == "certificate_available"


def test_lean_sum_and_product_rule_certificates():
    """Sum/product of unary trig/exp diffs should emit, not withhold."""
    p = pool()
    x = p.symbol("x")
    sum_r = diff(sin(x) + cos(x), x)
    assert sum_r.certificate
    assert "sorry" not in sum_r.certificate
    assert any(s["rule"] == "sum_rule" for s in sum_r.steps)

    prod_r = diff(sin(x) * exp(x), x)
    assert prod_r.certificate
    assert "sorry" not in prod_r.certificate
    assert any(s["rule"] == "product_rule" for s in prod_r.steps)
    assert "(hx : 0 < x)" not in prod_r.certificate


def test_lean_log_sqrt_combine_certificates():
    """log/sqrt inside product/sum certify with a positivity binder."""
    from alkahest import sqrt

    p = pool()
    x = p.symbol("x")

    x_log = diff(x * log(x), x)
    assert x_log.certificate
    assert "sorry" not in x_log.certificate
    assert "(hx : 0 < x)" in x_log.certificate
    assert any(s["rule"] == "product_rule" for s in x_log.steps)

    exp_log = diff(exp(x) * log(x), x)
    assert exp_log.certificate
    assert "sorry" not in exp_log.certificate
    assert "(hx : 0 < x)" in exp_log.certificate

    log_plus_x = diff(log(x) + x, x)
    assert log_plus_x.certificate
    assert "sorry" not in log_plus_x.certificate
    assert any(s["rule"] == "sum_rule" for s in log_plus_x.steps)

    x_sqrt = diff(x * sqrt(x), x)
    assert x_sqrt.certificate
    assert "sorry" not in x_sqrt.certificate
    assert "hasDerivAt_sqrt" in x_sqrt.certificate


def test_lean_withholds_log_nested_composite():
    """log(sqrt(x²−1)+x) is a chain composite and stays withheld."""
    from alkahest import sqrt

    p = pool()
    x = p.symbol("x")
    r = diff(log(sqrt(x**2 - 1) + x), x)
    assert r.certificate is None
    with pytest.raises(alkahest.CertificateUnavailableError):
        to_lean(r)


def test_lean_log_exp_parens_and_exp_log_certifies_with_positivity_hyp():
    """Nested log/exp must parenthesize; exp∘log certifies under x > 0."""
    from alkahest import Assumptions, simplify_log_exp

    p = pool()
    x = p.symbol("x")
    log_exp = simplify_log_exp(log(exp(x)))
    assert log_exp.certificate
    assert "Real.log (Real.exp" in log_exp.certificate
    assert "sorry" not in log_exp.certificate

    # exp(log(x)) needs `0 < x`; gate via Assumptions so the colored rewrite
    # records positivity and the Lean exporter emits `(hx : 0 < x)`.
    assumptions = Assumptions(p)
    assumptions.refine(p.gt(x, p.integer(0)))
    exp_log = simplify_log_exp(exp(log(x)), assumptions)
    assert exp_log.certificate is not None
    assert "(hx : 0 < x)" in exp_log.certificate
    assert "Real.exp_log hx" in exp_log.certificate
    assert "sorry" not in exp_log.certificate
    assert to_lean(exp_log) != ""


def test_lean_tan_expand_certificate():
    from alkahest import simplify_trig, tan

    p = pool()
    x = p.symbol("x")
    r = simplify_trig(tan(x))
    assert r.certificate
    assert "div_eq_mul_inv" in r.certificate
    assert "Real.tan" in r.certificate
    assert "sorry" not in r.certificate


def test_lean_definite_integral_sum_certificate():
    """∫ (sin x + cos x) certifies via HasDerivAt.add / IntervalIntegrable.add
    composed on top of the interval FTC — the linear-combination fragment."""
    p = pool()
    x = p.symbol("x")
    r = integrate(sin(x) + cos(x), x, p.integer(0), p.integer(1))
    with _tactic_certificates():
        cert = r.certificate
        assert to_lean(r) == cert
    assert isinstance(cert, str)
    assert cert
    assert "sorry" not in cert
    assert "admit" not in cert
    assert "intervalIntegral.integral_eq_sub_of_hasDerivAt" in cert
    assert ".add" in cert


def test_lean_definite_integral_constant_multiple_certificate():
    """∫ 3*cos(x) certifies via HasDerivAt.const_mul / .mul_const."""
    p = pool()
    x = p.symbol("x")
    r = integrate(3 * cos(x), x, p.integer(0), p.integer(1))
    with _tactic_certificates():
        cert = r.certificate
        assert to_lean(r) == cert
    assert isinstance(cert, str)
    assert cert
    assert "sorry" not in cert
    assert "admit" not in cert
    assert "const_mul" in cert or "mul_const" in cert


def test_lean_definite_integral_negative_coefficient_certificate():
    """∫ -exp(x) (i.e. -1 * exp(x)) also certifies via the same scaling path."""
    p = pool()
    x = p.symbol("x")
    r = integrate(-exp(x), x, p.integer(0), p.integer(1))
    cert = r.certificate
    assert isinstance(cert, str)
    assert cert
    assert "sorry" not in cert
    assert "admit" not in cert


def test_lean_definite_integral_rational_coefficient_certificate():
    """A Rational-literal coefficient (not just Integer) must also certify."""
    p = pool()
    x = p.symbol("x")
    half = p.rational(1, 2)
    r = integrate(half * x**2, x, p.integer(0), p.integer(1))
    cert = r.certificate
    assert isinstance(cert, str)
    assert cert
    assert "sorry" not in cert
    assert "admit" not in cert


def test_lean_definite_integral_three_term_linear_combination_certificate():
    """A three-term sum mixing a bare power, a bare trig term, and a scaled
    trig term must certify as a single linear-combination certificate."""
    p = pool()
    x = p.symbol("x")
    r = integrate(x**2 + sin(x) + 3 * cos(x), x, p.integer(0), p.integer(1))
    cert = r.certificate
    assert isinstance(cert, str)
    assert cert
    assert "sorry" not in cert
    assert "admit" not in cert


def test_lean_definite_integral_withholds_sum_with_unsupported_term():
    """One non-certifiable addend (log x) must withhold the WHOLE certificate,
    not silently drop that term."""
    p = pool()
    x = p.symbol("x")
    r = integrate(cos(x) + log(x), x, p.integer(1), p.integer(2))
    with _tactic_certificates():
        assert r.certificate is None
        with pytest.raises(alkahest.CertificateUnavailableError):
            to_lean(r)
    # The reflective kernel certifies the whole sum (`x ≠ 0` on [1, 2]).
    assert r.certificate_status["path"] == "kernel"
    assert "defint_sound" in r.certificate


def test_lean_definite_integral_withholds_symbolic_coefficient():
    """A non-literal (symbolic) coefficient must not be mistaken for a
    constant multiple: `y * cos(x)` withholds rather than fabricating an
    unsound `HasDerivAt.const_mul` proof."""
    p = pool()
    x = p.symbol("x")
    y = p.symbol("y")
    r = integrate(y * cos(x), x, p.integer(0), p.integer(1))
    with _tactic_certificates():
        assert r.certificate is None
        with pytest.raises(alkahest.CertificateUnavailableError):
            to_lean(r)
    # The kernel derives `y · sin x` itself and quantifies over `y`.
    assert r.certificate_status["path"] == "kernel"
    assert "theorem alkahest_definite_integral (y : ℝ) :" in r.certificate


def test_lean_tendsto_exp_neg_x_certificate():
    """lim_{x→+∞} exp(-x) = 0 emits Filter.Tendsto via tendsto_exp_neg_atTop_nhds_zero."""
    p = pool()
    x = p.symbol("x")
    r = limit(exp(-x), x, p.pos_infinity())
    cert = r.certificate
    assert isinstance(cert, str)
    assert cert
    assert "sorry" not in cert
    assert "admit" not in cert
    assert "tendsto_exp_neg_atTop_nhds_zero" in cert
    assert to_lean(r) == cert


def test_lean_tendsto_exp_x_certificate():
    """lim_{x→+∞} exp(x) = +∞ emits Filter.Tendsto via tendsto_exp_atTop."""
    p = pool()
    x = p.symbol("x")
    r = limit(exp(x), x, p.pos_infinity())
    cert = r.certificate
    assert isinstance(cert, str)
    assert cert
    assert "sorry" not in cert
    assert "admit" not in cert
    assert "tendsto_exp_atTop" in cert
    assert to_lean(r) == cert


def test_lean_tendsto_sin_over_x_certificate():
    """lim_{x→0} sin(x)/x = 1 emits Filter.Tendsto via hasDerivAt_sin / slope."""
    p = pool()
    x = p.symbol("x")
    r = limit(sin(x) / x, x, p.integer(0))
    cert = r.certificate
    assert isinstance(cert, str)
    assert cert
    assert "sorry" not in cert
    assert "admit" not in cert
    assert "hasDerivAt_iff_tendsto_slope" in cert
    assert "nhdsWithin" in cert
    assert to_lean(r) == cert


def test_lean_tendsto_one_plus_inv_pow_certificate():
    """lim_{x→+∞} (1+1/x)^x = e emits Filter.Tendsto via Real.tendsto_one_add_div_rpow_exp."""
    p = pool()
    x = p.symbol("x")
    r = limit((1 + 1 / x) ** x, x, p.pos_infinity())
    cert = r.certificate
    assert isinstance(cert, str)
    assert cert
    assert "sorry" not in cert
    assert "Real.tendsto_one_add_div_rpow_exp" in cert
    assert to_lean(r) == cert


def test_lean_tendsto_inv_at_infinity_certificate():
    """lim_{x→+∞} 1/x = 0 emits Filter.Tendsto via tendsto_inv_atTop_zero."""
    p = pool()
    x = p.symbol("x")
    r = limit(1 / x, x, p.pos_infinity())
    cert = r.certificate
    assert isinstance(cert, str)
    assert cert
    assert "sorry" not in cert
    assert "tendsto_inv_atTop_zero" in cert
    assert to_lean(r) == cert


def test_lean_tendsto_withholds_unrecognised_finite():
    """Finite limits without a Mathlib one-liner stay withheld — no invented Tendsto proof."""
    p = pool()
    x = p.symbol("x")
    r = limit((1 - alkahest.cos(x)) / x**2, x, p.integer(0))
    assert r.certificate is None
    with pytest.raises(alkahest.CertificateUnavailableError):
        to_lean(r)
    # (1+x)^{1/x} → e as x → 0 has no Mathlib one-liner (the Mathlib lemma is at +∞).
    r2 = limit((1 + x) ** (1 / x), x, p.integer(0))
    assert r2.certificate is None
    with pytest.raises(alkahest.CertificateUnavailableError):
        to_lean(r2)
    # 1/x at 0 is a different Tendsto statement than 1/x at +∞.
    r3 = limit(1 / x, x, p.integer(0), dir="+")
    assert r3.certificate is None


def test_lean_diff_sinh_cosh_atan_asin_certificates():
    """Pointwise hyperbolic / inverse-trig diffs emit, with asin carrying
    the |x| < 1 binder. Composites stay withheld."""
    from alkahest import asin, atan, cosh, sinh

    p = pool()
    x = p.symbol("x")

    sinh_r = diff(sinh(x), x)
    assert sinh_r.certificate
    assert "sorry" not in sinh_r.certificate
    assert "Real.deriv_sinh" in sinh_r.certificate

    cosh_r = diff(cosh(x), x)
    assert cosh_r.certificate
    assert "Real.deriv_cosh" in cosh_r.certificate

    sum_r = diff(sinh(x) + cosh(x), x)
    assert sum_r.certificate
    assert "sorry" not in sum_r.certificate

    prod_r = diff(exp(x) * sinh(x), x)
    assert prod_r.certificate
    assert "sorry" not in prod_r.certificate

    atan_r = diff(atan(x), x)
    assert atan_r.certificate
    assert "sorry" not in atan_r.certificate
    assert "hasDerivAt_arctan'" in atan_r.certificate
    assert "Real.arctan" in atan_r.certificate

    asin_r = diff(asin(x), x)
    assert asin_r.certificate
    assert "sorry" not in asin_r.certificate
    assert "(hx : -1 < x ∧ x < 1)" in asin_r.certificate
    assert "hasDerivAt_arcsin" in asin_r.certificate

    assert diff(asin(x**2), x).certificate is None


def test_lean_integrate_inv_one_plus_x_squared():
    """∫ (1+x²)⁻¹ dx certifies via d/dx atan(x). The definite form proves
    F(b)−F(a) = arctan 1 − arctan 0, not π/4."""
    p = pool()
    x = p.symbol("x")
    integrand = 1 / (1 + x**2)

    r = integrate(integrand, x)
    assert r.certificate
    assert "sorry" not in r.certificate
    assert "HasDerivAt (fun" in r.certificate
    assert "Real.arctan" in r.certificate
    # Residual check still labels the antiderivative as exact.
    assert "atan" in str(r.value)

    definite = integrate(integrand, x, p.integer(0), p.integer(1))
    for tactic in (True, False):
        with _tactic_certificates() if tactic else contextlib.nullcontext():
            cert = definite.certificate
        assert cert
        assert "sorry" not in cert
        if tactic:
            assert "intervalIntegral.integral_eq_sub_of_hasDerivAt" in cert
        else:
            assert "defint_sound" in cert
        assert "Real.arctan" in cert
        assert "π / 4" not in cert
        assert "Real.pi" not in cert


def test_lean_gosper_sum_k_certificate():
    """Σ_{k=1}^{n} k emits a Finset.Icc telescope, not the false rewrite k = G."""
    p = pool()
    k = p.symbol("k")
    n = p.symbol("n")
    r = alkahest.sum_definite(k, k, p.integer(1), n)
    cert = r.certificate
    assert isinstance(cert, str)
    assert cert
    assert "sorry" not in cert
    assert "admit" not in cert
    assert "Finset" in cert or "Icc" in cert
    assert "sum_range_sub" in cert or "sum_Ico_eq_sum_range" in cert
    assert to_lean(r) == cert


def test_lean_gosper_indefinite_certificate():
    """Indefinite Gosper states G(k+1)−G(k)=F(k), then a range telescope."""
    p = pool()
    k = p.symbol("k")
    r = alkahest.sum_indefinite(k, k)
    cert = r.certificate
    assert isinstance(cert, str)
    assert cert
    assert "sorry" not in cert
    assert "sum_range_sub" in cert
    assert to_lean(r) == cert


def test_lean_gosper_withholds_basel():
    """Σ 1/k² = π²/6 stays withheld — no table-lookup Lean."""
    p = pool()
    k = p.symbol("k")
    r = alkahest.sum_definite(k ** p.integer(-2), k, p.integer(1), p.pos_infinity())
    assert r.certificate is None
    with pytest.raises(alkahest.CertificateUnavailableError):
        to_lean(r)


def test_lean_product_factorial_certificate():
    """∏_{k=1}^{n} k = n! via Mathlib prod_Ico_id_eq_factorial, not Gamma."""
    p = pool()
    k = p.symbol("k")
    n = p.symbol("n")
    r = alkahest.product_definite(k, k, p.integer(1), n)
    cert = r.certificate
    assert isinstance(cert, str)
    assert cert
    assert "sorry" not in cert
    assert "prod_Ico_id_eq_factorial" in cert
    assert "Nat.factorial" in cert
    assert "Gamma" not in cert
    assert to_lean(r) == cert


# ---------------------------------------------------------------------------
# StableHLO / XLA bridge
# ---------------------------------------------------------------------------


def test_stablehlo_export():
    p = pool()
    x = p.symbol("x")
    mlir = alkahest.to_stablehlo(x**2 + p.integer(1), [x])
    assert isinstance(mlir, str)
    assert "stablehlo" in mlir.lower() or "func" in mlir.lower()
