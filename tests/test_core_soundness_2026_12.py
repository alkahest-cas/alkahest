"""Regressions for the 2026-12 core soundness fixes.

Each test pins a case that returned a wrong answer (or a silent ``NaN``)
before the fix:

* the matrix zero test sampled named constants such as ``GoldenRatio`` as free
  variables, so ``Matrix([[log(GoldenRatio) - asinh(1/2)]]).rank()`` was ``1``;
* ``compile_expr`` accepted a ``RootSum`` and returned a function that was
  ``NaN`` at every point;
* ``lim x·exp(z)`` (complex ``z``) was ``+∞``;
* ``log(exp(hankel1(0, x)))`` folded to ``hankel1(0, x)`` (``hankel1`` is
  complex-valued on the reals).
"""

import alkahest as ak
import pytest
from alkahest import ExprPool, compile_expr


def test_matrix_rank_does_not_sample_named_constants():
    p = ExprPool()
    # log(φ) = asinh(1/2) exactly, so this entry is 0.
    e = ak.parse("log(GoldenRatio) - asinh(1/2)", p)
    # A refusal (undecided zero test) is acceptable; a wrong rank is not.
    with pytest.raises(Exception) as info:
        ak.Matrix([[e]]).rank()
    assert info.value.code == "E-LINALG-010"
    # A genuinely non-zero constant entry still has rank 1.
    assert ak.Matrix([[ak.parse("GoldenRatio - 1", p)]]).rank() == 1


def test_compile_expr_refuses_root_sum_instead_of_nan():
    p = ExprPool()
    x = p.symbol("x")
    f = ak.parse("1/(x^5+x+1)", p)
    F = ak.integrate(f, x).value
    if "RootSum" not in str(F):
        pytest.skip("antiderivative has no RootSum term in this build")
    with pytest.raises(ak.JitError) as info:
        compile_expr(F, [x])
    assert info.value.code == "E-JIT-006"
    assert "RootSum" in str(info.value)


def test_log_of_exp_does_not_fold_a_complex_valued_function():
    p = ExprPool()
    x = p.symbol("x")
    h = ak.parse("hankel1(0, x)", p)
    e = ak.log(ak.exp(h))
    for simp in (ak.simplify, ak.simplify_log_exp):
        assert str(simp(e).value) != str(h), simp.__name__
    # A real-on-reals argument still folds.
    s = ak.sin(x)
    assert str(ak.simplify_log_exp(ak.log(ak.exp(s))).value) == str(s)


def test_limit_does_not_assume_exp_of_complex_is_positive():
    # exp(z) for complex z has no sign; lim x·exp(z) as x → ∞ used to be +∞.
    p = ExprPool()
    x = p.symbol("x")
    z = p.symbol("z", "complex")
    with pytest.raises(Exception) as info:
        ak.limit(ak.exp(z) * x, x, ak.parse("oo", p))
    assert info.value.code == "E-LIMIT-006"
