"""Rigorous energy bounds for trial wavefunctions (alkahest.experimental).

Covers the three tiers (exact, validated quadrature, Monte Carlo), Temple and
Weinstein lower bounds, and the validation ladder: harmonic oscillator,
hydrogen, helium (screened hydrogenic), Hooke's atom and Calogero–Moser.
"""

from __future__ import annotations

import math
from fractions import Fraction

import alkahest as ak
import pytest
from alkahest.experimental import (
    derive_e1_lower,
    energy_moments,
    rayleigh_bound,
    temple_bound,
    weinstein_bound,
)

HE_EXACT = -2.903724377034119598  # Hylleraas/Pekeris-quality reference


def _half(pool):
    return pool.rational(1, 2)


def test_harmonic_oscillator_exact_and_temple():
    pool = ak.ExprPool()
    x = pool.symbol("x")
    v = _half(pool) * x**2
    psi = ak.exp(-_half(pool) * x**2)
    b = rayleigh_bound(psi, [x], v)
    assert b.kind == "rayleigh_upper"
    assert b.tier == "exact"
    assert b.rigorous
    assert b.exact_upper == "1/2"
    t = temple_bound(psi, [x], v)
    assert t.exact_lower == "1/2"
    assert t.exact_upper == "1/2"
    assert "harmonic" in t.e1_source


def test_harmonic_oscillator_tightens_as_trial_improves():
    pool = ak.ExprPool()
    x = pool.symbol("x")
    v = _half(pool) * x**2
    widths = []
    for a in [Fraction(1, 5), Fraction(2, 5), Fraction(9, 20), Fraction(1, 2)]:
        psi = ak.exp(-pool.rational(a.numerator, a.denominator) * x**2)
        t = temple_bound(psi, [x], v)
        assert t.lower <= 0.5 <= t.upper
        widths.append(t.width)
        expect = Fraction(a / 2) + Fraction(1, 1) / (8 * a)
        assert t.exact_upper == str(expect)
    assert widths == sorted(widths, reverse=True)
    assert widths[-1] == 0.0


def test_hydrogen_radial():
    pool = ak.ExprPool()
    r = pool.symbol("r")
    v = -(r**-1)
    for a, expect in [(1, Fraction(-1, 2)), (Fraction(9, 10), Fraction(81, 200) - Fraction(9, 10))]:
        a = Fraction(a)
        psi = ak.exp(-pool.rational(a.numerator, a.denominator) * r)
        t = temple_bound(psi, [r], v, coords="radial", dim=3)
        assert t.exact_upper == str(expect)
        assert t.lower <= -0.5 <= t.upper
    w = weinstein_bound(ak.exp(-pool.rational(9, 10) * r), [r], v, coords="radial", dim=3)
    assert w.kind == "weinstein"
    assert w.lower <= -0.5 <= w.upper
    assert "not by itself say" in w.statement


def test_hydrogen_gaussian_trial_closed_form():
    pool = ak.ExprPool()
    r = pool.symbol("r")
    m = energy_moments(ak.exp(-pool.rational(1, 4) * r**2), [r], -(r**-1), coords="radial", dim=3)
    assert m.tier == "exact"
    assert m.exact_h_mean is None
    expect = 0.375 - 2 * math.sqrt(0.5 / math.pi)
    lo, hi = m.h_mean
    assert lo <= expect <= hi
    assert hi - lo < 1e-14
    assert "π" in m.closed_form


def test_helium_screened_hydrogenic_27_16():
    pool = ak.ExprPool()
    r1, r2, r12 = pool.symbol("r1"), pool.symbol("r2"), pool.symbol("r12")
    v = -2 * r1**-1 - 2 * r2**-1 + r12**-1
    psi = ak.exp(-pool.rational(27, 16) * (r1 + r2))
    b = rayleigh_bound(psi, [r1, r2, r12], v, coords="hylleraas")
    assert b.exact_upper == "-729/256"  # -(27/16)^2
    assert b.upper == pytest.approx(-2.84765625)
    t = temple_bound(psi, [r1, r2, r12], v, coords="hylleraas")
    assert t.lower <= HE_EXACT <= t.upper
    # the trial is exchange-symmetric, so eps1 comes from Bazley's
    # intermediate problem: above the comparison value -5/2, below the true
    # 2^1S level -2.145974
    assert -2.5 < t.e1_lower[0] <= -2.145974
    assert t.lower > -4.2  # was -5.43 with eps1 = -5/2


def test_helium_hylleraas_correlated_trial_improves():
    pool = ak.ExprPool()
    r1, r2, r12 = pool.symbol("r1"), pool.symbol("r2"), pool.symbol("r12")
    v = -2 * r1**-1 - 2 * r2**-1 + r12**-1
    a = pool.rational(27, 16)
    plain = rayleigh_bound(ak.exp(-a * (r1 + r2)), [r1, r2, r12], v, coords="hylleraas")
    corr = (1 + pool.rational(1, 4) * r12) * ak.exp(-pool.rational(9, 5) * (r1 + r2))
    better = temple_bound(corr, [r1, r2, r12], v, coords="hylleraas")
    assert better.upper < plain.upper
    assert better.lower <= HE_EXACT <= better.upper


def test_hooke_atom_relative_and_cm():
    # omega = 1/2 (spring constant k = omega^2 = 1/4): E = 2 hartree
    # (Kais, Herschbach & Levine 1989; Taut 1993).
    pool = ak.ExprPool()
    r = pool.symbol("r")
    rel = rayleigh_bound(
        (1 + _half(pool) * r) * ak.exp(-pool.rational(1, 8) * r**2),
        [r],
        pool.rational(1, 16) * r**2 + r**-1,
        coords="radial",
        dim=3,
        mass=Fraction(1, 2),
    )
    cm = rayleigh_bound(
        ak.exp(-_half(pool) * r**2),
        [r],
        pool.rational(1, 4) * r**2,
        coords="radial",
        dim=3,
        mass=2,
    )
    assert cm.exact_upper == "3/4"
    assert rel.lower == -math.inf
    total = rel.upper + cm.upper
    assert total == pytest.approx(2.0, abs=1e-14)
    t = temple_bound(
        (1 + _half(pool) * r) * ak.exp(-pool.rational(1, 8) * r**2),
        [r],
        pool.rational(1, 16) * r**2 + r**-1,
        coords="radial",
        dim=3,
        mass="1/2",
    )
    assert t.lower <= 1.25 <= t.upper
    assert t.width < 1e-60


@pytest.mark.parametrize("n", [2, 3])
def test_calogero_moser_ground_state(n):
    pool = ak.ExprPool()
    xs = [pool.symbol(f"x{i}") for i in range(n)]
    s2 = sum((x**2 for x in xs[1:]), xs[0] ** 2)
    psi = ak.exp(-_half(pool) * s2)
    v = _half(pool) * s2
    for i in range(n):
        for j in range(i + 1, n):
            d = xs[i] - xs[j]
            psi = psi * d**2
            v = v + 2 * d**-2
    m = energy_moments(psi, xs, v)
    e0 = Fraction(n, 2) + Fraction(2 * n * (n - 1), 2)  # omega N/2 + omega lambda N(N-1)/2
    assert m.exact_h_mean == str(e0)
    assert m.variance == (0.0, 0.0)
    # E1 = E0 + omega (centre-of-mass excitation): Temple is exact here
    t = temple_bound(psi, xs, v, e1_lower=e0 + 1)
    assert t.exact_lower == str(e0)


def test_particle_in_a_box_and_boundary_refusal():
    pool = ak.ExprPool()
    x = pool.symbol("x")
    zero = pool.integer(0)
    t = temple_bound(x * (1 - x), [x], zero, domain=[(0.0, 1.0)], e1_lower=19)
    assert t.exact_upper == "5"
    assert t.lower <= math.pi**2 / 2 <= t.upper
    with pytest.raises(ak.ValidatedError) as ei:
        rayleigh_bound(x, [x], zero, domain=[(0.0, 1.0)])
    assert ei.value.code == "E-MB-203"


def test_validated_quadrature_1d_2d_radial():
    pool = ak.ExprPool()
    x, y, r = pool.symbol("x"), pool.symbol("y"), pool.symbol("r")
    b = rayleigh_bound(ak.exp(-_half(pool) * x**2), [x], _half(pool) * x**2, tier="quadrature")
    assert b.tier == "validated_quadrature"
    assert b.rigorous
    assert 0.5 <= b.upper < 0.5 + 1e-5
    s2 = x**2 + y**2
    b2 = rayleigh_bound(
        ak.exp(-_half(pool) * s2), [x, y], _half(pool) * s2, tier="quadrature", tol=1e-4
    )
    assert 1.0 <= b2.upper < 1.0 + 1e-3
    t = temple_bound(ak.exp(-r), [r], -(r**-1), coords="radial", tier="quadrature")
    assert t.lower <= -0.5 <= t.upper < -0.5 + 1e-6
    assert any("cut-off trial" in a for a in t.assumptions)


def test_auto_uses_quadrature_for_non_closed_form_and_never_monte_carlo():
    pool = ak.ExprPool()
    x = pool.symbol("x")
    psi = (1 + x**2) ** -1 * ak.exp(-(x**2))
    b = rayleigh_bound(psi, [x], x**4)
    assert b.tier == "validated_quadrature"
    zs = [pool.symbol(f"z{i}") for i in range(5)]
    s2 = sum((z**2 for z in zs[1:]), zs[0] ** 2)
    with pytest.raises(ak.ValidatedError) as ei:
        rayleigh_bound((1 + s2) ** -1 * ak.exp(-s2), zs, s2)
    assert ei.value.code == "E-MB-207"


def test_monte_carlo_is_statistical():
    pool = ak.ExprPool()
    xs = [pool.symbol(f"x{i}") for i in range(3)]
    s2 = xs[0] ** 2 + xs[1] ** 2 + xs[2] ** 2
    b = rayleigh_bound(
        ak.exp(-pool.rational(2, 5) * s2),
        xs,
        _half(pool) * s2,
        tier="monte_carlo",
        samples=40000,
        burn_in=5000,
    )
    assert not b.rigorous
    assert b.tier == "monte_carlo"
    assert "NOT A BOUND" in b.statement
    lo, hi = b.moments.h_mean
    assert abs(0.5 * (lo + hi) - 1.5375) < 0.02


def test_temple_refuses_without_gap():
    pool = ak.ExprPool()
    x = pool.symbol("x")
    psi = ak.exp(-(x**2)) * (1 + x**2) ** -1
    with pytest.raises(ak.ValidatedError) as ei:
        temple_bound(psi, [x], x**4)
    assert ei.value.code == "E-MB-205"
    with pytest.raises(ak.ValidatedError) as ei:
        temple_bound(ak.exp(-(x**2)), [x], x**2 / 2, e1_lower=Fraction(1, 2))
    assert ei.value.code == "E-MB-205"


def test_derive_e1_lower():
    pool = ak.ExprPool()
    r1, r2, r12 = pool.symbol("r1"), pool.symbol("r2"), pool.symbol("r12")
    d = derive_e1_lower(-2 * r1**-1 - 2 * r2**-1 + r12**-1, [r1, r2, r12], coords="hylleraas")
    assert d["exact"] == "-5/2"
    x = pool.symbol("x")
    assert derive_e1_lower(x**4, [x]) is None


def test_certificate_dict():
    pool = ak.ExprPool()
    x = pool.symbol("x")
    t = temple_bound(ak.exp(-(x**2)), [x], _half(pool) * x**2)
    d = t.to_dict()
    for k in ["kind", "lower", "upper", "tier", "rigorous", "assumptions", "log", "e1_source"]:
        assert k in d
    assert d["tier"] == "exact"


def _helium_hylleraas(pool):
    r1, r2, r12 = pool.symbol("r1"), pool.symbol("r2"), pool.symbol("r12")
    return r1, r2, r12, -2 * r1**-1 - 2 * r2**-1 + r12**-1


def test_eckart_open_shell_temple():
    # Eckart's trial: <H^2> needs log and dilogarithm terms (unequal exponents)
    pool = ak.ExprPool()
    r1, r2, r12, v = _helium_hylleraas(pool)
    a, b = pool.rational(109, 50), pool.rational(119, 100)
    psi = ak.exp(-a * r1 - b * r2) + ak.exp(-b * r1 - a * r2)
    m = energy_moments(psi, [r1, r2, r12], v, coords="hylleraas", tier="exact")
    lo, hi = m.h2_mean
    assert hi - lo < 1e-12
    assert "Li2" in m.closed_form or "ln" in m.closed_form
    t = temple_bound(psi, [r1, r2, r12], v, coords="hylleraas")
    assert t.rigorous
    assert t.tier == "exact"
    assert t.lower <= HE_EXACT <= t.upper
    assert t.upper == pytest.approx(-2.8756583, abs=1e-6)
    assert t.lower > -3.6


def test_derive_e1_lower_bazley_needs_symmetric_trial():
    pool = ak.ExprPool()
    r1, r2, r12, v = _helium_hylleraas(pool)
    sym = ak.exp(-2 * (r1 + r2))
    d = derive_e1_lower(v, [r1, r2, r12], coords="hylleraas", psi=sym)
    assert -2.5 < d["lower"] <= -2.145974
    assert "Bazley" in d["source"]
    asym = ak.exp(-2 * r1 - r2)
    d2 = derive_e1_lower(v, [r1, r2, r12], coords="hylleraas", psi=asym)
    assert d2["exact"] == "-5/2"


def test_cartesian_gaussian_coulomb_boys():
    # psi = exp(-a (r1^2 + r2^2)) for helium in 6 Cartesian coordinates:
    # E(a) = 3a - 4Z sqrt(2a/pi) + 2 sqrt(a/pi)
    pool = ak.ExprPool()
    x1, y1, z1, x2, y2, z2 = (pool.symbol(n) for n in ("x1", "y1", "z1", "x2", "y2", "z2"))
    a = pool.rational(3, 5)
    psi = ak.exp(-a * (x1**2 + y1**2 + z1**2 + x2**2 + y2**2 + z2**2))
    v = (
        -2 / ak.sqrt(x1**2 + y1**2 + z1**2)
        - 2 / ak.sqrt(x2**2 + y2**2 + z2**2)
        + 1 / ak.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2 + (z1 - z2) ** 2)
    )
    b = rayleigh_bound(psi, [x1, y1, z1, x2, y2, z2], v)
    af = 0.6
    want = 3 * af - 8 * math.sqrt(2 * af / math.pi) + 2 * math.sqrt(af / math.pi)
    assert b.tier == "exact"
    assert b.rigorous
    assert want <= b.upper < want + 1e-14
    assert "F_" in b.moments.closed_form
    with pytest.raises(ak.ValidatedError) as ei:
        temple_bound(psi, [x1, y1, z1, x2, y2, z2], v, e1_lower=Fraction(-2), tier="exact")
    assert ei.value.code == "E-MB-200"  # <H^2> with Coulomb terms: refused, not guessed


def test_quadrature_3d_rotation_invariant_is_fast_and_tight():
    pool = ak.ExprPool()
    x, y, z = pool.symbol("x"), pool.symbol("y"), pool.symbol("z")
    s = x**2 + y**2 + z**2
    b = rayleigh_bound(
        ak.exp(-pool.rational(2, 5) * s), [x, y, z], _half(pool) * s, tier="quadrature"
    )
    assert b.tier == "validated_quadrature"
    assert 1.5 <= b.upper < 1.5376
    assert any("rotation invariant" in line for line in b.log)
