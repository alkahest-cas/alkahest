"""Out-of-band channels describe the call that just returned, on every path.

Several results carry what they rest on beside the value: ``solve`` and the
matrix, transform, ``apart`` and probability routines publish the hypotheses
they assumed, ``solve`` its proof status, and an engine whose error type is
exhaustive leaves the budget trip behind its "gave up" variant. Each of those
is a per-thread slot, and a slot can only describe *the call that just
returned* if every call writes it — including a call refused before it reaches
the core (an over-deep argument, a bad option) — and if nothing that runs later
can change what it reports.

Every test here sets the slot with one call, then makes a call that must not
inherit it, and checks what the slot says.
"""

from __future__ import annotations

import alkahest as ak
import pytest
from alkahest import experimental as ex

#: Mirrors ``alkahest_core::kernel::depth::MAX_EXPR_DEPTH``.
MAX_EXPR_DEPTH = 2048


def too_deep(x: ak.Expr) -> ak.Expr:
    """One level past the depth ceiling: refused before the core runs."""
    e = x
    for _ in range(MAX_EXPR_DEPTH):
        e = ak.sin(e)
    return e


@pytest.fixture(autouse=True)
def _no_cancel():
    ak.clear_cancel()
    yield
    ak.clear_cancel()


# ---------------------------------------------------------------------------
# Budget trips
# ---------------------------------------------------------------------------


def test_a_budget_stop_is_not_reported_by_a_later_unrelated_refusal():
    pool = ak.ExprPool()
    x = pool.symbol("x")
    big = pool.integer(0)
    for i in range(400):
        big = big + pool.integer((i * 37) % 19 - 9) * x**i
    big = big + x**400
    with pytest.raises(ak.BudgetExceededError), ak.context(budget=ak.Budget(max_steps=20)):
        ak.real_roots(big, x)
    # The LP length cap is a structural refusal with no budget cause; it used
    # to raise the stale trip above as `BudgetExceededError`.
    with pytest.raises(ak.AlkahestError) as ei:
        ex.delsarte_lp_bound(200, 3, 2)
    assert not isinstance(ei.value, ak.BudgetExceededError), ei.value
    assert ei.value.code == "E-CODE-005"


# ---------------------------------------------------------------------------
# solve
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not hasattr(ak, "solve_proof_status"), reason="needs the groebner feature")
def test_a_refused_solve_reports_no_earlier_status_or_hypotheses():
    pool = ak.ExprPool()
    x, y, a, b = (pool.symbol(n) for n in "xyab")
    one = pool.integer(1)
    ak.solve([x**2 + y**2 - one, x - y], [x, y])
    assert ak.solve_proof_status() == "probabilistic"
    with pytest.raises(ValueError):
        ak.solve([x - one], [x], domain="quaternion")
    assert ak.solve_proof_status() == "proved"

    ak.solve([a * x - b], [x])
    assert ak.solve_side_conditions() == ["a ≠ 0"]
    with pytest.raises(ak.DepthLimitError):
        ak.solve([too_deep(x)], [x])
    assert ak.solve_side_conditions() == []
    assert ak.solve_proof_status() == "proved"


# ---------------------------------------------------------------------------
# Matrix channels
# ---------------------------------------------------------------------------


def test_a_refused_matrix_call_reports_no_earlier_hypotheses():
    pool = ak.ExprPool()
    a, b, c, d, x = (pool.symbol(n) for n in "abcdx")
    one, two = pool.integer(1), pool.integer(2)
    deep = ak.Matrix([[too_deep(x)]])

    ak.Matrix([[a, b], [c, d]]).inverse()
    assert ak.matrix_inverse_side_conditions() != []
    with pytest.raises(ak.DepthLimitError):
        deep.inverse()
    assert ak.matrix_inverse_side_conditions() == []

    ak.Matrix([[a]]).rank()
    assert ak.matrix_rank_side_conditions() == ["a ≠ 0"]
    with pytest.raises(ak.DepthLimitError):
        deep.rank()
    assert ak.matrix_rank_side_conditions() == []
    ak.Matrix([[a]]).rref()
    assert ak.matrix_rank_side_conditions() == ["a ≠ 0"]
    with pytest.raises(ak.DepthLimitError):
        deep.rref()
    assert ak.matrix_rank_side_conditions() == []

    ak.Matrix([[one, a], [pool.integer(0), two]]).matrix_exp()
    assert ak.matrix_exp_side_conditions() != []
    with pytest.raises(ak.DepthLimitError):
        deep.matrix_exp()
    assert ak.matrix_exp_side_conditions() == []


# ---------------------------------------------------------------------------
# Transforms, apart, probability
# ---------------------------------------------------------------------------


def test_a_refused_transform_or_apart_reports_no_earlier_hypotheses():
    pool = ak.ExprPool()
    s, t, w, ka, ke = (pool.symbol(n) for n in ("s", "t", "w", "ka", "ke"))
    ex.inverse_laplace_transform(1 / (s**2 + w**2), s, t)
    assert ex.transform_side_conditions() == ["w ≠ 0"]
    with pytest.raises(ak.DepthLimitError):
        ex.inverse_laplace_transform(too_deep(s), s, t)
    assert ex.transform_side_conditions() == []

    ak.apart(1 / ((s + ka) * (s + ke)), s)
    assert len(ex.apart_side_conditions()) == 1
    with pytest.raises(ak.DepthLimitError):
        ak.apart(too_deep(s), s)
    assert ex.apart_side_conditions() == []


def test_a_refused_probability_call_reports_no_earlier_hypotheses():
    pool = ak.ExprPool()
    x = pool.symbol("x")
    law = ex.Gamma(pool.integer(3), pool.integer(2))
    law.cdf(x)
    assert ex.prob_side_conditions() != []
    with pytest.raises(ak.DepthLimitError):
        law.cdf(too_deep(x))
    assert ex.prob_side_conditions() == []

    ex.expectation(x, x, law)
    law.cdf(x)
    assert ex.prob_side_conditions() != []
    with pytest.raises(ak.DepthLimitError):
        ex.expectation(too_deep(x), x, law)
    assert ex.prob_side_conditions() == []
