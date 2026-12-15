"""Definite-integral certificates through the reflective kernel (``defint_sound``).

``integrate(f, x, a, b).certificate`` is, by default, ``∫ x in a..b, f = F b - F a``
proved by ``defint_sound _ (by decide +kernel)``: the checker proves every side
condition on the whole of ``[a, b]`` with rational interval enclosures. An
integrable endpoint singularity uses ``defint_open_sound`` and an integral over
``(a, ∞)`` uses ``defint_top_sound``. These
tests check the Python surface; the Lean CI job compiles the certificates
(``tests/lean_definite_corpus.py``).
"""

from __future__ import annotations

import alkahest as ak
import pytest
from lean_definite_corpus import REFUSED


@pytest.fixture(autouse=True)
def _default_mode():
    ak.set_lean_certificate_mode("auto")
    yield
    ak.set_lean_certificate_mode("auto")


def _definite(f_src, a, b):
    pool = ak.ExprPool()
    syms = {n: pool.symbol(n) for n in ("x", "y", "a", "b")}

    def bound(s):
        return pool.pos_infinity() if s == "oo" else ak.parse(s, pool, syms)

    return ak.integrate(ak.parse(f_src, pool, syms), syms["x"], bound(a), bound(b))


@pytest.mark.parametrize(
    ("f", "a", "b"),
    [
        ("x^2", "0", "1"),
        ("1/x", "1", "2"),
        ("1/x", "-3", "-1"),
        ("log(x)", "1", "2"),
        ("1/(x^2-4)", "-1", "1"),
        ("sin(x)", "0", "pi"),
        ("tan(x)", "0", "pi/4"),
        ("1/sqrt(1-x^2)", "-1/2", "1/2"),
        ("x*exp(x)", "0", "1"),
        ("cos(x)", "0", "y"),
    ],
)
def test_definite_integrals_take_the_kernel_path(f, a, b):
    r = _definite(f, a, b)
    st = r.certificate_status
    assert st["path"] == "kernel", st
    src = r.certificate
    assert "defint_sound" in src
    assert "by decide +kernel" in src
    assert "∫ x in" in src
    for token in ("sorry", "admit", "native_decide"):
        assert token not in src


def test_interval_conditions_carry_a_subdivision():
    src = _definite("1/x", "1", "2").certificate
    assert "(X := [(.ne (.var (nat_lit 0)))])" in src
    assert "(pts := [(Int.ofNat (nat_lit 1), nat_lit 1)" in src


@pytest.mark.parametrize(
    ("f", "a", "b", "theorem", "statement"),
    [
        # integrable endpoint singularities: F continuous at the endpoints, f of one sign
        ("sqrt(x)", "0", "4", "defint_open_sound", "∫ x in"),
        ("log(x)", "0", "1", "defint_open_sound", "∫ x in"),
        ("1/sqrt(x)", "0", "1", "defint_open_sound", "∫ x in"),
        # improper integrals over (a, ∞): the limit of F at +∞ by the kernel's rules
        ("1/x^2", "1", "oo", "defint_top_sound", "Set.Ioi"),
        ("exp(-x)", "0", "oo", "defint_top_sound", "Set.Ioi"),
        ("1/(1+x^2)", "0", "oo", "defint_top_sound", "Set.Ioi"),
    ],
)
def test_singular_endpoints_and_improper_integrals_take_the_kernel_path(
    f, a, b, theorem, statement
):
    r = _definite(f, a, b)
    st = r.certificate_status
    assert st["path"] == "kernel", st
    src = r.certificate
    assert theorem in src
    assert statement in src
    for token in ("sorry", "admit", "native_decide"):
        assert token not in src


@pytest.mark.parametrize("mode", ["auto", "kernel_native", "tactic"])
@pytest.mark.parametrize(("f", "a", "b"), REFUSED)
def test_divergent_and_singular_integrals_get_no_certificate(f, a, b, mode):
    # The corpus's REFUSED list (interior poles, non-integrable endpoints,
    # divergent improper integrals): no certificate on any path, in any mode.
    # Checking only `path not in ("kernel", "kernel_native")` would let a tactic
    # fallback certificate through.
    ak.set_lean_certificate_mode(mode)
    try:
        r = _definite(f, a, b)
    except Exception:  # integrate itself may refuse
        return
    assert r.certificate is None, (r.certificate_status, r.certificate)
    assert r.certificate_status["path"] is None, r.certificate_status


def test_tactic_mode_still_uses_the_interval_ftc_emitter():
    ak.set_lean_certificate_mode("tactic")
    r = _definite("x^2", "0", "1")
    assert r.certificate_status["path"] == "tactic"
    assert "intervalIntegral.integral_eq_sub_of_hasDerivAt" in r.certificate


def test_native_mode_closes_with_native_decide():
    ak.set_lean_certificate_mode("kernel_native")
    r = _definite("1/x", "1", "2")
    assert r.certificate_status["path"] == "kernel_native"
    assert "by native_decide" in r.certificate
