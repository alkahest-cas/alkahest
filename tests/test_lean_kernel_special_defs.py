"""Numeric validation of the special functions ``Alkahest.Kernel.Special`` defines.

Mathlib v4.36 has no ``erf``, ``Si``, ``Ci``, ``Ei``, ``li``, ``Li₂`` or Fresnel
integrals, so the reflective kernel defines each by an integral
(``lean/Alkahest/Kernel/Special.lean``), and kernel certificates are theorems
about those definitions. These tests evaluate each definition *literally* (its
integrand, its limits and its constants such as ``γ`` and the Fresnel ``π/2``,
by quadrature in plain Python) and check that it is the function alkahest
means by the same name:

* against reference values computed with mpmath at 30 digits (embedded below,
  so the test needs no optional dependency), on the real domain the kernel
  uses for that function;
* against alkahest's own numeric evaluator (``eval_expr``) at the same points;
* against mpmath directly, when it is installed (the nightly extras shard).

A wrong normalisation (unnormalised Fresnel ``sin t²``, ``Ci`` without ``γ``,
``Ei`` with the wrong constant) changes the values far beyond the tolerance.
"""

from __future__ import annotations

import math

import alkahest as ak
import pytest

EULER_GAMMA = 0.57721566490153286061  # Real.eulerMascheroniConstant


def _simpson(f, b: float, n: int = 4000) -> float:
    """``∫₀ᵇ f`` by composite Simpson; every integrand here is smooth on ``[0, b]``."""
    h = b / n
    acc = f(0.0) + f(b)
    for k in range(1, n):
        acc += (4 if k % 2 else 2) * f(k * h)
    return acc * h / 3


def _dslope(g, g0: float, dg0: float):
    """Mathlib's ``dslope g 0``: ``(g t - g 0) / t``, and ``g' 0`` at ``t = 0``."""
    return lambda t: (g(t) - g0) / t if t != 0 else dg0


def _sinc(t: float) -> float:  # Real.sinc
    return math.sin(t) / t if t != 0 else 1.0


# The Lean definitions, transcribed (see Special.lean for the source of each).
def lean_erf(x):
    return 2 / math.sqrt(math.pi) * _simpson(lambda t: math.exp(-(t**2)), x)


def lean_erfc(x):
    return 1 - lean_erf(x)


def lean_erfi(x):
    return 2 / math.sqrt(math.pi) * _simpson(lambda t: math.exp(t**2), x)


def lean_si(x):
    return _simpson(_sinc, x)


def lean_shi(x):
    return _simpson(_dslope(math.sinh, 0.0, 1.0), x)


def _log_int(g, g0, dg0, x):
    """``γ + Real.log x + ∫₀ˣ dslope g 0``."""
    return EULER_GAMMA + math.log(abs(x)) + _simpson(_dslope(g, g0, dg0), x)


def lean_ci(x):
    return _log_int(math.cos, 1.0, 0.0, x)


def lean_chi(x):
    return _log_int(math.cosh, 1.0, 0.0, x)


def lean_ei(x):
    return _log_int(math.exp, 1.0, 1.0, x)


def lean_li(x):
    return lean_ei(math.log(abs(x)))


def lean_dilog(x):
    return -_simpson(_dslope(lambda s: math.log(1 - s), 0.0, -1.0), x)


def lean_fresnel_s(x):
    return _simpson(lambda t: math.sin(math.pi * t**2 / 2), x)


def lean_fresnel_c(x):
    return _simpson(lambda t: math.cos(math.pi * t**2 / 2), x)


# (alkahest name, Lean definition, mpmath name, [(x, value from mpmath at 30 digits)])
# The sample points lie in the domain the kernel's derivative rule uses.
CASES = [
    ("erf", lean_erf, "erf",
     [(-1.3, -0.93400794494065245), (0.4, 0.42839235504666848), (2.1, 0.99702053334366702)]),
    ("erfc", lean_erfc, "erfc",
     [(-0.7, 1.6778011938374184), (0.5, 0.47950012218695346), (1.9, 0.0072095707647425328)]),
    ("erfi", lean_erfi, "erfi",
     [(-0.8, -1.1386707899473708), (0.3, 0.34894933875893617), (1.4, 3.6569574831625341)]),
    ("Si", lean_si, "si",
     [(-2.5, -1.7785201734438266), (0.6, 0.58812880960808005), (4.0, 1.7582031389490531)]),
    ("Shi", lean_shi, "shi",
     [(-1.2, -1.300250361022057), (0.5, 0.5069967498196672), (2.2, 2.8849029184331569)]),
    ("Ci", lean_ci, "ci",
     [(0.3, -0.64917293297116178), (1.7, 0.46696836417695463), (5.0, -0.19002974965664388)]),
    ("Chi", lean_chi, "chi",
     [(0.2, -1.0222055660431466), (1.1, 0.99069368751368147), (2.6, 3.7771322739917585)]),
    ("Ei", lean_ei, "ei",
     [(0.25, -0.54254326466191373), (1.0, 1.8951178163559368), (3.3, 12.161041373622853)]),
    ("li", lean_li, "li",
     [(0.4, -0.25294941921262132), (2.5, 1.667294667506324), (10.0, 6.1655995047872979)]),
    ("dilog", lean_dilog, "dilog",
     [(-3.0, -1.939375420766709), (-0.5, -0.4484142069236462), (0.7, 0.88937762428603866)]),
    ("fresnels", lean_fresnel_s, "fresnels",
     [(-1.1, -0.53649791109682052), (0.8, 0.24934139305391782), (2.3, 0.55315164156070196)]),
    ("fresnelc", lean_fresnel_c, "fresnelc",
     [(-0.6, -0.58109544699165231), (1.2, 0.71543772292307342), (2.9, 0.56237645022582389)]),
]  # fmt: skip

IDS = [c[0] for c in CASES]


def _close(a: float, b: float, tol: float = 1e-9) -> bool:
    return abs(a - b) <= tol * max(1.0, abs(b))


@pytest.mark.parametrize(("name", "lean", "mp_name", "points"), CASES, ids=IDS)
def test_lean_definition_matches_reference_values(name, lean, mp_name, points):
    for x, want in points:
        got = lean(x)
        assert _close(got, want), f"{name}({x}): Lean definition {got}, reference {want}"


@pytest.mark.parametrize(("name", "lean", "mp_name", "points"), CASES, ids=IDS)
def test_lean_definition_is_alkahests_function(name, lean, mp_name, points):
    x = ak.symbol("x")
    f = ak.parse(f"{name}(x)")
    for v, _ in points:
        got = complex(ak.eval_expr(f, {x: v}))
        assert abs(got.imag) < 1e-12, (name, v, got)
        assert _close(got.real, lean(v), 1e-8), f"{name}({v}): alkahest {got}, Lean {lean(v)}"


@pytest.mark.parametrize(("name", "lean", "mp_name", "points"), CASES, ids=IDS)
def test_lean_definition_matches_mpmath(name, lean, mp_name, points):
    mpmath = pytest.importorskip("mpmath")
    fn = (lambda t: mpmath.polylog(2, t)) if mp_name == "dilog" else getattr(mpmath, mp_name)
    for x, _ in points:
        assert _close(lean(x), float(mpmath.re(fn(x)))), (name, x)


def test_wrong_normalisations_are_caught():
    # the unnormalised Fresnel integral ∫ sin t², and Ci without γ, are far off
    s1 = _simpson(lambda t: math.sin(t**2), 0.8)
    assert not _close(s1, 0.24934139305391782, 1e-3)
    assert not _close(lean_ci(1.7) - EULER_GAMMA, 0.46696836417695463, 1e-3)


def test_roots_are_rpow_on_the_positive_axis_only():
    """Kernel roots are `x ^ ((1 : ℝ) / q)` (`Real.rpow`), used only under `0 < x`.

    alkahest's `x^(1/3)` is the principal power: for `x < 0` it is not real,
    and `Real.rpow` there is not the real cube root either, so the kernel
    states nothing about negative bases.
    """
    x = ak.symbol("x")
    f = ak.parse("x^(1/3)")
    for v in (0.3, 2.0, 27.0):
        assert _close(complex(ak.eval_expr(f, {x: v})).real, v ** (1 / 3))
    with pytest.raises(ak.DomainError):  # not real-valued there
        ak.eval_expr(f, {x: -8.0})
    r = ak.integrate(ak.parse("x^(1/3)"), x)
    assert r.certificate_status["path"] == "kernel"
    assert "(h1 : 0 < (x : ℝ))" in r.certificate
