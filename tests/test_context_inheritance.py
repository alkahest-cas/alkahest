"""Nested ``alkahest.context()`` frames inherit their parent's settings.

Each frame used to start from ``{}``, so an inner block that set one key
(``precision=128``) dropped the outer pool, domain, ``require_certificate``,
budget and assumptions from the Python view — while the Rust-side budget and
assumption frames the outer block pushed stayed in force. These pin the
``_overlay`` rule (inherit, then override only what is given), the unwinding
of a frame whose native push raises, and the hand-off of the whole context to
``batch_map(parallel=True)`` / ``run_with_wall_fallback`` workers.
"""

from __future__ import annotations

import alkahest as ak
import pytest
from alkahest import _context
from alkahest._certificates import certificate_required


def _stack_depth() -> int:
    return len(getattr(_context._state, "stack", []))


def test_inner_block_inherits_pool_and_domain():
    p2 = ak.ExprPool()
    with ak.context(pool=p2):
        with ak.context(domain="positive"):
            assert ak.active_pool() is p2
            assert ak.active_domain() == "positive"
            q = ak.symbol("q")
            # Lives in p2 (mixing pools raises E-POOL-001) and is positive.
            q + p2.symbol("r")
            assert ak.simplify(ak.sqrt(q**2)).value == q
        with ak.context(domain="integer"):
            assert ak.active_pool() is p2


def test_inner_block_keeps_require_certificate():
    with ak.context(require_certificate=True), ak.context(precision=128):
        assert certificate_required() is True
        with ak.context(require_certificate=False):
            assert certificate_required() is False
        assert certificate_required() is True
    assert certificate_required() is False


def test_inner_block_reports_the_enforced_budget():
    b = ak.Budget(max_steps=10_000, seed=3)
    with ak.context(budget=b), ak.context(precision=64):
        assert ak.is_budget_active()
        assert ak.active_budget() is b
        assert ak.budget_seed() == 3
    assert ak.active_budget() is None


def test_inner_block_keeps_assumptions():
    p = ak.ExprPool()
    x = p.symbol("x")
    a = ak.Assumptions(p)
    a.refine(p.gt(x, p.integer(0)))
    with ak.context(pool=p, assumptions=a), ak.context(precision=64):
        assert ak.active_assumptions() is a
        # The Python-side simplify and the Rust-side frame agree.
        assert ak.simplify(ak.sqrt(x**2)).value == x


def test_simplify_flag_inherits_and_can_be_switched_off():
    with ak.context(simplify=True):
        with ak.context(precision=64):
            assert ak.simplify_enabled() is True
        with ak.context(simplify=False):
            assert ak.simplify_enabled() is False
    assert ak.simplify_enabled() is False


def test_extra_keys_inherit():
    with ak.context(tag="outer"), ak.context(precision=64):
        assert ak.get_context_value("tag") == "outer"


def test_frame_whose_native_push_raises_does_not_leak():
    depth = _stack_depth()
    with pytest.raises(TypeError), ak.context(budget=ak.Budget(max_steps=10), assumptions="bad"):
        pass  # pragma: no cover - entering raises
    # The budget pushed before the assumptions failed is popped again, and so
    # is the Python frame.
    assert not ak.is_budget_active()
    assert _stack_depth() == depth
    assert ak.active_budget() is None


def test_parallel_batch_map_carries_the_context_into_workers():
    p = ak.ExprPool()
    x = p.symbol("x")
    a = ak.Assumptions(p)
    a.refine(p.gt(x, p.integer(0)))

    def probe(_):
        return (
            certificate_required(),
            ak.active_assumptions() is a,
            ak.active_pool() is p,
            # Needs both the assumption (x > 0) and a certificate: the
            # `abs_of_positive` step is certified with an explicit `0 < x`
            # binder. (`sqrt(x**2)` used to serve, but its certificate was the
            # unchecked `Real.sqrt (x ^ 2) = x := by ring_nf; simp`, false
            # without the hypothesis, and is now withheld.)
            str(ak.simplify(ak.abs(x)).value),
        )

    with ak.context(pool=p, assumptions=a, require_certificate=True):
        out = ak.batch_map(probe, range(4), parallel=True, max_workers=4)
        streamed = list(ak.batch_map_iter(probe, range(4), parallel=True, max_workers=4))
    for item in out + streamed:
        assert item.ok, item.error
        assert item.value == (True, True, True, "x")
    # Nothing is left behind on the calling thread.
    assert certificate_required() is False


def test_integrate_many_parallel_honours_require_certificate():
    p = ak.ExprPool()
    x = p.symbol("x")
    # Uncertifiable under require_certificate on the calling thread ...
    f = ak.sqrt(x**4 + p.integer(1))
    with ak.context(require_certificate=True):
        try:
            ak.integrate(f, x)
        except ak.CertificateUnavailableError:
            pass
        else:  # pragma: no cover - depends on the certifiable fragment
            pytest.skip("this integrand became certifiable; pick another")
        seq = ak.integrate_many([f], x)
        par = ak.integrate_many([f, f], x, parallel=True, max_workers=2)
    # ... so it must not come back ok=True from a worker either.
    assert not seq[0].ok
    for item in par:
        assert not item.ok
        assert item.error["code"] == seq[0].error["code"] == "E-CERT-001"


def test_run_with_wall_fallback_carries_the_context():
    b = ak.Budget(wall_ms=60_000)
    with ak.context(require_certificate=True, tag="t"):
        got = ak.run_with_wall_fallback(
            lambda: (certificate_required(), ak.get_context_value("tag"), ak.active_budget()),
            budget=b,
        )
    assert got == (True, "t", b)


def test_switching_pools_drops_the_outer_pools_assumptions():
    p = ak.ExprPool()
    x = p.symbol("x")
    a = ak.Assumptions(p)
    a.refine(p.gt(x, p.integer(0)))
    assert a.pool is p
    p2 = ak.ExprPool()
    y = p2.symbol("y")
    with ak.context(pool=p, assumptions=a):
        with ak.context(pool=p2):
            assert ak.active_assumptions() is None
            assert str(ak.simplify(ak.sqrt(y**2)).value) == "sqrt(y^2)"
        with ak.context(pool=p):  # same pool: inherited
            assert ak.active_assumptions() is a
