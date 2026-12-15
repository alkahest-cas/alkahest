#!/usr/bin/env python3
"""Lean corpus of definite-integral certificates ``∫ x in a..b, f = F b - F a``.

Integrates a fixed list of definite integrals (polynomials, trig and exp,
logarithms and reciprocals on intervals away from their singularities,
rational functions whose poles lie outside the interval, inverse trig,
algebraic integrands, ``π``-multiple and symbolic endpoints) and writes every
certificate ``alkahest.integrate(f, x, a, b)`` emits to
``OUTPUT/defint_<n>.lean``. The Lean CI job compiles each file with
``-DwarningAsError=true -DautoImplicit=false``.

Usage::

    python tests/lean_definite_corpus.py --output /tmp/lean_definite/
    python tests/lean_definite_corpus.py --mode tactic --output /tmp/lean_definite_tactic/

``--mode`` is passed to :func:`alkahest.set_lean_certificate_mode`: ``auto``
(the default) emits reflective ``Alkahest.Kernel`` certificates
(``defint_sound``) and falls back to the tactic interval-FTC emitter.

Integrable endpoint singularities (``∫₀¹ log x``) are certified by
``defint_open_sound`` and improper integrals over ``(a, ∞)`` by
``defint_top_sound``. Interior singularities, non-integrable endpoint
singularities and divergent improper integrals are listed in ``REFUSED`` and
must not be certified at all, in any mode. The script fails when too few
integrals are certified, or when any certificate is emitted for a refused one.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import alkahest

# (integrand, lower, upper) in `alkahest.parse` syntax, variable `x`.
INTEGRALS = [
    # polynomials and the tactic emitter's base family
    ("x^2", "0", "1"),
    ("x^3 - 2*x + 1", "-1", "2"),
    ("sin(x)", "0", "pi"),
    ("cos(x)", "0", "pi/2"),
    ("exp(x)", "0", "1"),
    ("cos(2*x)", "0", "1"),
    ("x^2 + sin(x) + 3*cos(x)", "0", "1"),
    # products: integration by parts
    ("x*exp(x)", "0", "1"),
    ("x^2*sin(x)", "0", "pi"),
    ("x*cos(x)", "0", "pi/2"),
    ("exp(x)*sin(x)", "0", "1"),
    # logarithms and reciprocals away from 0
    ("1/x", "1", "2"),
    ("1/x", "-3", "-1"),
    ("log(x)", "1", "2"),
    ("x*log(x)", "1", "3"),
    ("log(x)^2", "1", "2"),
    ("1/(x*log(x))", "2", "3"),
    # rational functions, poles outside the interval
    ("1/(x^2+1)", "0", "1"),
    ("1/(x^2+1)", "-1", "1"),
    ("1/(x+2)", "0", "1"),
    ("1/(x^2-4)", "-1", "1"),
    ("x/(x^2+1)", "0", "2"),
    ("1/(x^2+2*x+5)", "0", "1"),
    ("(x^4+1)/(x^4-1)", "2", "3"),
    ("1/(x^3+1)", "0", "1"),
    # exp / log towers
    ("exp(x)/(1+exp(x))", "0", "1"),
    ("x*exp(x^2)", "0", "1"),
    ("log(x^2+1)", "0", "1"),
    # inverse trig and algebraic
    ("atan(x)", "0", "1"),
    ("1/sqrt(1-x^2)", "-1/2", "1/2"),
    ("asin(x)", "0", "1/2"),
    ("sqrt(x)", "1", "4"),
    ("x*sqrt(x^2+1)", "0", "1"),
    ("sqrt(1-x^2)", "0", "1/2"),
    ("1/sqrt(x)", "1", "9"),
    # trigonometric
    ("sin(x)^2", "0", "pi"),
    ("sin(x)*cos(x)", "0", "pi/4"),
    ("tan(x)", "0", "pi/4"),
    ("cos(x)^(-2)", "0", "1"),
    ("1/sin(x)", "1", "2"),
    ("sinh(x)", "0", "1"),
    ("cosh(x)", "-1", "1"),
    # special functions and rational powers (`Alkahest.Kernel.Special`)
    ("exp(-x^2)", "0", "1"),
    ("x*exp(-x^2)", "0", "2"),
    ("sin(x)/x", "1", "2"),
    ("exp(x)/x", "1", "2"),
    ("x^(1/3)", "1", "8"),
    ("x^(2/3)", "1/8", "1"),
    # hyperbolic functions and far trigonometric intervals inside conditions
    ("1/cosh(x)", "-1", "1"),
    ("1/sin(x)", "7", "8"),
    ("1/(1+sinh(x)^2)", "0", "1"),
    # integrable endpoint singularities (`defint_open_sound`)
    ("log(x)", "0", "1"),
    ("x*log(x)", "0", "1"),
    ("sqrt(x)", "0", "4"),
    ("1/sqrt(x)", "0", "1"),
    ("log(1-x)", "0", "1"),
    # improper integrals (`defint_top_sound`)
    ("exp(-x)", "0", "oo"),
    ("1/x^2", "1", "oo"),
    ("1/(1+x^2)", "0", "oo"),
    ("exp(-2*x)", "1", "oo"),
    # symbolic endpoints (no side condition on x)
    ("cos(x)", "0", "y"),
    ("x^2", "a", "b"),
    ("exp(x)", "-y", "y"),
]

# An interior singularity, a non-integrable endpoint singularity or a divergent
# improper integral: never a kernel certificate.
REFUSED = [
    ("1/x", "-1", "1"),
    ("1/x^2", "-1", "1"),
    ("1/(x^2-1)", "0", "2"),
    ("1/x", "0", "1"),
    ("1/x^2", "0", "1"),
    ("1/x", "1", "oo"),
    ("exp(x)", "0", "oo"),
    # symbolic endpoints around a pole: `integrate` answers (`-2/y`), but the
    # integral diverges for every `y`, so no certificate may be emitted
    ("1/x^2", "-y", "y"),
    ("1/x^4", "-y", "y"),
]

# Below this many certificates the emitter is considered broken.
MIN_CERTIFIED = 30


def results(cases):
    """Yield ``((f, a, b), result or None)`` for each case."""
    pool = alkahest.ExprPool()
    syms = {n: pool.symbol(n) for n in ("x", "y", "a", "b")}
    for f_src, a_src, b_src in cases:
        f = alkahest.parse(f_src, pool, syms)
        lo = pool.pos_infinity() if a_src == "oo" else alkahest.parse(a_src, pool, syms)
        hi = pool.pos_infinity() if b_src == "oo" else alkahest.parse(b_src, pool, syms)
        try:
            r = alkahest.integrate(f, syms["x"], lo, hi)
        except Exception:  # a refused integral has no certificate
            r = None
        yield (f_src, a_src, b_src), r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True)
    ap.add_argument("--mode", default="auto", choices=["auto", "kernel_native", "tactic"])
    args = ap.parse_args()
    os.makedirs(args.output, exist_ok=True)
    alkahest.set_lean_certificate_mode(args.mode)
    n = 0
    withheld = []
    paths = {}
    for i, (case, r) in enumerate(results(INTEGRALS)):
        cert = None if r is None else r.certificate
        if cert is None:
            why = "integrate refused" if r is None else r.certificate_status
            if r is not None:
                why = why.get("kernel_detail") or why.get("detail") or why["reason"]
            withheld.append((case, why))
            continue
        for token in ("sorry", "admit", "axiom"):
            if token in cert:
                raise SystemExit(f"{case}: certificate contains {token!r}")
        with open(os.path.join(args.output, f"defint_{i:03d}.lean"), "w", encoding="utf-8") as fh:
            fh.write(cert)
        path = r.certificate_status["path"]
        paths[path] = paths.get(path, 0) + 1
        n += 1
    for case, r in results(REFUSED):
        # Whatever the mode: neither the kernel nor the tactic fallback may emit a
        # certificate for one of these (checking only the kernel path let a tactic
        # certificate of a divergent integral through unnoticed).
        if r is not None and r.certificate is not None:
            raise SystemExit(
                f"{case}: a certificate was emitted for an improper or singular integral "
                f"(path {r.certificate_status['path']!r})"
            )
    print(f"wrote {n} definite-integral certificates to {args.output} (by path: {paths})")
    for case, why in withheld:
        print(f"  withheld: {case}  ({why})")
    if n < MIN_CERTIFIED and args.mode != "tactic":
        raise SystemExit(f"only {n} definite-integral certificates (expected >= {MIN_CERTIFIED})")


if __name__ == "__main__":
    main()
