"""``fex.finalize_many_body`` at a fixed particle number: the coincidence and
boundary conditions, and the pooled (symbolic-``N``) exact check.

The log-form equation ``−½(Δv + |∇v|²) + V = E`` is also solved by functions
that are not eigenfunctions (Calogero–Moser with ``λ → 1 − λ``, the
sign-flipped modes of coupled oscillators). ``exactly_verified`` is reported
only when the identity *and* both conditions are proved; each near miss below
must come back as ``identity_verified`` with the missing items named.
"""

from __future__ import annotations

import time
from fractions import Fraction
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")

from alkahest import fex  # noqa: E402  (needs numpy)

U = fex.MANY_BODY_UNARY


def calogero(n, g=2):
    return fex.Problem.many_body(n, 1, one_body=lambda r: r**2 / 2, pair=lambda r: g / r**2)


def oscillators(n, d):
    return fex.Problem.many_body(n, d, one_body=lambda r: r**2 / 2, pair=lambda r: r**2 / 2)


def _finalize(prob, shape, e, theta, n, d, **kw):
    tpl = fex.Template.many_body(shape, n, d)
    pts = fex.sample_particles(
        60, n, d, scale=max(1.0, n**0.5 / 1.5), min_distance=0.01, rng=np.random.default_rng(1)
    )
    res = SimpleNamespace(e=e, theta=np.asarray(theta, dtype=float))
    return fex.finalize_many_body(res, prob, template=tpl, points=pts, **kw)


def _cal(n, lam, gauss, g=2, prob=None, **kw):
    # (P[log] + R2[id]): log psi = lam Σ log r_ij + gauss Σ x_m²
    prob = prob if prob is not None else calogero(n, g)
    return _finalize(
        prob, "B(P,R2)", [U.index("log"), 0, U.index("id")], [lam, 0.0, gauss, 0.0], n, 1, **kw
    )


def _status(out):
    v = out["verification"]
    return v["status"], {c["kind"]: c["status"] for c in v.get("conditions", [])}


def test_calogero_ground_state_is_an_eigenfunction():
    out = _cal(5, 2.0, -0.5)
    st, conds = _status(out)
    assert st == "exactly_verified"
    assert conds == {"coincidence": "proved", "boundary": "proved"}
    assert out["verification"]["missing"] == []
    assert str(out["energy"]) == "45/2"


def test_singular_branch_is_not_exactly_verified():
    # λ → 1 − λ = −1: same g = 2, Hψ = Eψ holds off coincidences with E = N/2 − N(N−1)/2
    out = _cal(5, -1.0, -0.5)
    st, conds = _status(out)
    assert st == "identity_verified"
    assert out["verification"]["identity"] == "exactly_verified"
    assert out["verification"]["verified"] is False
    assert conds == {"coincidence": "sectors_only", "boundary": "refuted"}
    assert str(out["energy"]) == "-15/2"
    assert out["exact"]  # the closed form and its energy are exact


def test_growing_gaussian_branch_is_refuted():
    out = _cal(5, 2.0, 0.5)
    st, conds = _status(out)
    assert st == "identity_verified"
    assert conds == {"coincidence": "proved", "boundary": "refuted"}


def test_exponent_one_is_only_a_sector_solution():
    # g = 0 with λ = 1: |∏(x_i − x_j)| e^{−Σx²/2}, a kink at coincidences
    out = _cal(4, 1.0, -0.5, g=0)
    st, conds = _status(out)
    assert st == "identity_verified"
    assert conds["coincidence"] == "sectors_only"
    assert conds["boundary"] == "proved"


@pytest.mark.parametrize(("n", "d"), [(2, 1), (3, 1), (5, 3), (7, 1)])
def test_oscillators_physical_and_sign_flipped_modes(n, d):
    s = (n + 1) ** 0.5
    w_pair = (1 - s) / (2 * n)
    e = [U.index("id"), 0, U.index("id")]
    good = _finalize(oscillators(n, d), "B(P2,R2)", e, [w_pair, 0, -0.5, 0], n, d)
    assert _status(good) == ("exactly_verified", {"coincidence": "proved", "boundary": "proved"})
    # the relative modes flipped: a + bN = −1/2 + N(1 + √(N+1))/(2N) > 0
    bad = _finalize(oscillators(n, d), "B(P2,R2)", e, [(1 + s) / (2 * n), 0, -0.5, 0], n, d)
    st, conds = _status(bad)
    assert st == "identity_verified"
    assert conds["boundary"] == "refuted"


def test_exact_constants_read_as_surds():
    from alkahest._fex_finalize import Const
    from alkahest._fex_many_body_conditions import _num

    # 1/4 − √3/4 (N = 2 oscillators) is a two-term Const over the snapping basis
    c = Const(((Fraction(1, 4), ()), (Fraction(-1, 4), (("sqrt3", 1),))))
    assert _num(c).sign() < 0
    assert _num(Const(((Fraction(1), (("pi", 1),)),))) is None  # π: not read


def test_exact_quadratic_surd_signs():
    from alkahest._fex_many_body_conditions import _Num

    assert _Num(Fraction(1, 10), Fraction(-1, 10), 6).sign() < 0  # (1 − √6)/10
    assert _Num(-5, 2, 6).sign() < 0  # 2√6 ≈ 4.899 < 5
    assert _Num(-4, 2, 4).sign() == 0  # 2·√4 = 4
    assert _Num(-2, 1, 5).sign() > 0
    assert (_Num(0, 1, 2) + _Num(0, 1, 3)) is None  # mixed surds: undecided


@pytest.mark.parametrize("n", [64, 120])
def test_pooled_check_scales_with_n(n):
    t0 = time.perf_counter()
    out = _cal(n, 2.0, -0.5)
    v = out["verification"]
    assert v["status"] == "exactly_verified"
    assert v["method"] == "pooled_symbolic_n"
    assert str(out["energy"]) == str(Fraction(n * n) - Fraction(n, 2))  # E = N² − N/2
    assert time.perf_counter() - t0 < 60


def test_pooled_check_does_not_prove_a_near_miss():
    # λ = 3 against g = 2 at N = 64: the pooled route does not prove it, and
    # the expanded check is beyond the term cap: nothing is claimed
    out = _cal(64, 3.0, -0.5)
    v = out["verification"]
    assert v["status"] == "not_attempted"
    assert v["pooled"]["status"] == "unverified"
    assert out["energy"] is None
    assert not out["exact"]


def test_pooled_check_agrees_with_expanded_check_at_small_n():
    from alkahest._fex_many_body import verify_log_form, verify_pooled

    for lam, gauss, g in ((2.0, -0.5, 2), (3.0, -0.5, 6), (1.5, -0.5, 0.75)):
        prob = calogero(6, g)
        out = _cal(6, lam, gauss, prob=prob, verify=False)
        pooled = verify_pooled(out, prob)
        expanded = verify_log_form(out["expr"], prob, None)
        assert pooled["status"] == expanded["status"] == "exactly_verified"
        assert str(pooled["energy"]) == str(expanded["energy"])
    # wrong Gaussian: neither proves it
    prob = calogero(6)
    out = _cal(6, 2.0, -0.25, prob=prob, verify=False)
    assert verify_pooled(out, prob)["status"] == "unverified"
    assert verify_log_form(out["expr"], prob, None)["status"] != "exactly_verified"


def test_default_tolerance_is_relative_and_selects_the_physical_branch():
    # D6 G11: at N = 80 the physical solution's round-off loss (~4e-19) is
    # above the old absolute 1e-20 while the singular λ = −1 branch (~3e-20,
    # smaller energies) was the only "exact" one; the relative default sees
    # all four exact branches and selects E = 6360.
    from alkahest._fex_many_body import default_target_loss, select_physical

    n = 80
    prob = calogero(n)
    tpl = fex.Template.many_body("B(P,R2)", n, 1)
    rng = np.random.default_rng(5080)
    pts = fex.sample_particles(300, n, 1, scale=4.0, min_distance=0.005, rng=rng)
    ev = fex.Evaluator(tpl, prob, pts)
    e = [U.index("log"), 0, U.index("id")]
    tol = default_target_loss(prob, pts)
    assert tol > 1e-20
    phys = np.array([2.0, 0.0, -0.5, 0.0])
    assert 1e-20 < ev.loss(e, phys) <= tol / 10
    start = np.array([-1.0, 0.0, -0.5, 0.0])
    sel = select_physical(ev, e, start, target_loss=tol, restarts=2, rng=rng)
    assert sel["physical"]
    assert abs(sel["energy"] - 6360) < 1e-6 * 6360
    energies = sorted(round(s["energy"]) for s in sel["solutions"])
    assert energies == [-6360, -3120, 3120, 6360]
    # the old absolute tolerance: only the lower-energy branches count as exact
    old = select_physical(ev, e, start, target_loss=1e-20, restarts=2, rng=rng)
    assert not old["physical"]
