"""``pdsolve``'s ``series`` tier: truncated Cauchy–Kovalevskaya series.

A series answer is honest about what it is: ``kind == "series"``,
``verified`` is false, and the verification status is
``"verified_to_order"`` (the residual's Taylor coefficients up to the
stated order are proved zero, the data hold exactly).  A series that
terminates is an exact solution and comes back as ``"particular"``.
"""

from __future__ import annotations

import alkahest as ak
import pytest

akx = pytest.importorskip("alkahest.experimental")
if "series" not in [h[0] for h in akx.pdsolve_hints()]:  # pragma: no cover - old extension
    pytest.skip("extension built without the series tier", allow_module_level=True)

D = akx.D


@pytest.fixture
def xy():
    p = ak.ExprPool()
    x, y = p.symbol("x"), p.symbol("y")
    U = akx.Function("u")
    return p, x, y, U, U(x, y)


def _equal(a, b):
    return str(ak.simplify(ak.expand(a - b)).value) == "0"


def test_series_is_the_last_hint():
    names = [h[0] for h in akx.pdsolve_hints()]
    assert names[-1] == "series"


def test_sideways_heat_polynomial_data_terminates(xy):
    # u_y = u_xx with u(0, y) = y, u_x(0, y) = 0: Kovalevskaya form in x;
    # the series terminates at u = y + x²/2 and verifies exactly.
    p, x, y, U, u = xy
    sol = akx.pdsolve(
        D(u, y) - D(u, x, 2),
        u,
        hint="series",
        ics=[(U(0, y), y), (ak.subs(D(u, x), {x: p.integer(0)}), p.integer(0))],
    )
    assert sol.method == "series"
    assert sol.kind == "particular"
    assert sol.verified
    assert sol.verification["status"] == "exactly_verified"
    assert sol.series_order is None
    assert _equal(sol.value, y + x**2 / 2)


def test_wave_sine_data_series_matches_closed_form(xy):
    # u_yy = u_xx, u(x, 0) = sin x, u_y(x, 0) = 0  ⇒  sin x cos y.
    p, x, y, U, u = xy
    zero = p.integer(0)
    sol = akx.pdsolve(
        D(u, y, 2) - D(u, x, 2),
        u,
        hint="series",
        series_order=6,
        ics=[(U(x, 0), ak.sin(x)), (ak.subs(D(u, y), {y: zero}), zero)],
    )
    assert sol.kind == "series"
    assert not sol.verified
    v = sol.verification
    assert v["status"] == "verified_to_order"
    assert v["evidence"] == "series_coefficients"
    assert sol.series_order == 6
    assert sol.residual_order == 5
    assert len(v["pde"]) == 5
    assert all(c["status"] == "proved_zero" for c in v["pde"] + v["ic"])
    want = ak.sin(x) * (1 - y**2 / 2 + y**4 / 24 - y**6 / 720)
    assert _equal(sol.value, want), sol.value
    # As a closed form it is (rightly) refuted.
    assert akx.verify_pde_solution(akx.PDE(D(u, y, 2) - D(u, x, 2), u), sol.value)[
        "status"
    ] in ("refuted", "unverified")


def test_transport_exp_data_series_matches_closed_form(xy):
    # u_y + u_x = 0, u(x, 0) = e^x  ⇒  e^(x − y).
    p, x, y, U, u = xy
    sol = akx.pdsolve(
        D(u, y) + D(u, x), u, hint="series", series_order=4, ics=[(U(x, 0), ak.exp(x))]
    )
    assert sol.kind == "series"
    assert sol.series_order == 4
    want = ak.exp(x) * (1 - y + y**2 / 2 - y**3 / 6 + y**4 / 24)
    assert _equal(sol.value, want), sol.value
    # Without a hint the exact first-order answer wins; no series is offered.
    sols = akx.pdsolve(D(u, y) + D(u, x), u, ics=[(U(x, 0), ak.exp(x))], all=True)
    assert all(s.kind != "series" and s.verified for s in sols)


def test_heat_with_data_in_time_is_not_kovalevskaya(xy):
    # u_y = u_xx with u(x, 0) = 1/(1 + x²): the classical example whose formal
    # series diverges.  Refused, not returned as a series.
    p, x, y, U, u = xy
    with pytest.raises(akx.PdeError) as ei:
        akx.pdsolve(D(u, y) - D(u, x, 2), u, hint="series", ics=[(U(x, 0), 1 / (1 + x**2))])
    assert "Kovalevskaya" in str(ei.value)


def test_characteristic_data_refused(xy):
    p, x, y, U, u = xy
    zero = p.integer(0)
    # y u_yy = u_xx: the coefficient of u_yy vanishes on y = 0.
    with pytest.raises(akx.PdeError) as ei:
        akx.pdsolve(
            y * D(u, y, 2) - D(u, x, 2),
            u,
            hint="series",
            ics=[(U(x, 0), x), (ak.subs(D(u, y), {y: zero}), p.integer(1))],
        )
    assert "vanishes on the data" in str(ei.value)
    # First order, data on a characteristic: still E-PDE-052.
    with pytest.raises(akx.PdeError) as ei:
        akx.pdsolve(D(u, x), u, ics=[(U(x, 0), x)])
    assert ei.value.code == "E-PDE-052"


def test_nonlinear_cauchy_problem_gets_a_series_by_default(xy):
    # u_yy = u_xx + u², u(x, 0) = 1, u_y(x, 0) = 0: no closed-form tier
    # answers; the series is u = 1 + y²/2 + y⁴/12 + …  (the ODE u'' = u²).
    p, x, y, U, u = xy
    zero = p.integer(0)
    sol = akx.pdsolve(
        D(u, y, 2) - D(u, x, 2) - u**2,
        u,
        series_order=4,
        ics=[(U(x, 0), p.integer(1)), (ak.subs(D(u, y), {y: zero}), zero)],
    )
    assert sol.method == "series"
    assert sol.kind == "series"
    assert not sol.verified
    assert _equal(sol.value, 1 + y**2 / 2 + y**4 / 12), sol.value
