"""Lift a many-body FEX solution to symbolic particle number ``N`` and prove it.

**Experimental**, like the rest of :mod:`alkahest.fex`.

:func:`alkahest.fex.finalize_many_body` gives, at each fitted ``N``, exact
leaf weights and an exact energy, proved at that ``N``. This module turns a
set of such results (the same skeleton at several ``N``) into a statement
for every ``N``:

1. **Families.** Each parameter and the energy, as exact values at the
   fitted ``N``, is matched to ``(P(N) + σ√S(N)) / N^k`` with polynomials
   ``P`` (degree ≤ 2) and ``S`` (degree ≤ 4), ``k ∈ {0, 1, 2}`` and a fixed
   sign ``σ``, found by exact interpolation over the rationals on part of the
   data and *checked* on the rest (at least one more point than unknowns, so
   a family is never an interpolation of every point). Constants are the
   ``P``-only, ``k = 0`` case. A guessed family is a hypothesis: what makes
   the result a theorem is step 3.
2. **The symbolic wave function.** A skeleton whose root is a sum of pooled
   leaves lifts leaf by leaf: ``P[log]`` with weight ``λ`` becomes the
   Jastrow product ``∏_{i<j} |x_i − x_j|^λ``, any other pooled leaf
   ``α Σ φ`` becomes ``exp(α Σ φ)`` over ``Σ_{i<j}`` or ``Σ_m``. The
   potential is lifted from the problem's ``one_body`` / ``pair``
   functions.
3. **The proof for every N** is
   :func:`alkahest.experimental.verify_many_body` (workstream A's
   symbolic-``N`` pair-sum verifier): ``exactly_verified`` only for a
   symbolic identity in ``N``.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any

import alkahest as _ak

__all__ = ["guess_family", "lift_many_body"]


# ---------------------------------------------------------------------------
# families in N
# ---------------------------------------------------------------------------


def _parts(c: Any) -> tuple[Fraction, Fraction, int] | None:
    """``c = p + q√m`` with rationals ``p, q`` and square-free ``m`` (``m = 1``
    when ``c`` is rational); ``None`` for any other constant."""
    if c is None:
        return None
    if hasattr(c, "m") and hasattr(c, "q"):
        return Fraction(c.p), Fraction(c.q), int(c.m)
    fr = c.as_fraction() if hasattr(c, "as_fraction") else None
    if fr is not None:
        return Fraction(fr), Fraction(0), 1
    # Const terms over the basis: r·√2, r·√3 (and r₀ + r₁√2 …)
    terms = getattr(c, "terms", None)
    if terms is None:
        return None
    p, q, m = Fraction(0), Fraction(0), 1
    for r, mono in terms:
        if not mono:
            p += r
        elif len(mono) == 1 and mono[0][0] in ("sqrt2", "sqrt3") and mono[0][1] == 1:
            mm = 2 if mono[0][0] == "sqrt2" else 3
            if m not in (1, mm):
                return None
            m = mm
            q += r
        else:
            return None
    return p, q, m


def _interp(xs: list[int], ys: list[Fraction], deg: int) -> list[Fraction] | None:
    """Coefficients (low to high) of the polynomial of degree ≤ ``deg``
    through the first ``deg + 1`` points, if it also fits every other point
    and there is at least one other point."""
    if len(xs) < deg + 2:
        return None
    n = deg + 1
    # Solve the Vandermonde system exactly.
    A = [[Fraction(x) ** k for k in range(n)] + [ys[r]] for r, x in enumerate(xs[:n])]
    for col in range(n):
        piv = next((r for r in range(col, n) if A[r][col] != 0), None)
        if piv is None:
            return None
        A[col], A[piv] = A[piv], A[col]
        for r in range(n):
            if r != col and A[r][col] != 0:
                f = A[r][col] / A[col][col]
                A[r] = [a - f * b for a, b in zip(A[r], A[col])]
    coef = [A[k][n] / A[k][k] for k in range(n)]
    for x, y in zip(xs, ys):
        if sum(c * Fraction(x) ** k for k, c in enumerate(coef)) != y:
            return None
    return coef


def _poly_fit(xs: list[int], ys: list[Fraction], max_deg: int) -> list[Fraction] | None:
    for deg in range(max_deg + 1):
        c = _interp(xs, ys, deg)
        if c is not None:
            while len(c) > 1 and c[-1] == 0:
                c.pop()
            return c
    return None


def guess_family(values: dict[int, Any]) -> dict | None:
    """``{"P": coeffs, "S": coeffs, "sign": ±1, "k": k}`` with
    ``value(N) = (P(N) + sign·√S(N)) / N^k`` at every given ``N`` (the
    coefficients rational, low degree first), or ``None``. See the module
    documentation for the shapes tried and why the data must
    overdetermine them."""
    maybe = {n: _parts(c) for n, c in values.items()}
    parts: dict[int, tuple[Fraction, Fraction, int]] = {}
    for n, v in maybe.items():
        if v is None:
            return None
        parts[n] = v
    ns = sorted(parts)
    # Where the surd is irrational its rational and irrational parts are
    # separate data; where N makes it rational (√(N+1) at N = 3, 8) only
    # their sum is seen. Fit on the irrational points, check on all.
    irr = [n for n in ns if parts[n][1] != 0]
    signs = {(1 if parts[n][1] > 0 else -1) for n in irr}
    if len(signs) > 1:
        return None
    sign = signs.pop() if signs else 1
    for k in range(3):
        if irr:
            P = _poly_fit(irr, [parts[n][0] * Fraction(n) ** k for n in irr], 2)
            S = _poly_fit(
                irr, [parts[n][1] ** 2 * parts[n][2] * Fraction(n) ** (2 * k) for n in irr], 4
            )
        else:
            P = _poly_fit(ns, [parts[n][0] * Fraction(n) ** k for n in ns], 2)
            S = [Fraction(0)]
        if P is None or S is None:
            continue
        fam = {"P": P, "S": S, "sign": sign, "k": k}
        if all(_family_matches(fam, n, parts[n]) for n in ns):
            return fam
    return None


def _peval(c: list[Fraction], n: int) -> Fraction:
    return sum((a * Fraction(n) ** k for k, a in enumerate(c)), Fraction(0))


def _rational_sqrt(q: Fraction) -> Fraction | None:
    from math import isqrt

    if q < 0:
        return None
    a, b = isqrt(q.numerator), isqrt(q.denominator)
    if a * a == q.numerator and b * b == q.denominator:
        return Fraction(a, b)
    return None


def _family_matches(fam: dict, n: int, part: tuple[Fraction, Fraction, int]) -> bool:
    """Exactly: ``p + q√m == (P(n) + σ√S(n)) / n^k``."""
    p, q, m = part
    scale = Fraction(n) ** fam["k"]
    Pn, Sn = _peval(fam["P"], n), _peval(fam["S"], n)
    if q == 0 or m == 1:
        root = _rational_sqrt(Sn)
        return root is not None and (p + q) * scale == Pn + fam["sign"] * root
    # irrational: rational parts equal and (q·scale)²·m == S(n) with the sign
    return p * scale == Pn and (q * scale) ** 2 * m == Sn and (q > 0) == (fam["sign"] > 0)


def _int_roots(c: list[int]) -> list[int]:
    """Integer roots of the integer polynomial ``c`` (low degree first)."""
    from math import isqrt  # noqa: F401  (kept local)

    while c and c[-1] == 0:
        c = c[:-1]
    if len(c) < 2:
        return []
    k = next(i for i, a in enumerate(c) if a != 0)
    roots = [0] if k > 0 else []
    a0 = abs(c[k])
    cands = {d for d in range(1, min(a0, 10_000) + 1) if a0 % d == 0}
    for d in sorted(cands):
        for r in (d, -d):
            if sum(a * r**i for i, a in enumerate(c)) == 0:
                roots.append(r)
    return roots


def _divide_linear(c: list[Fraction], r: int) -> list[Fraction]:
    """``c / (N − r)`` by synthetic division (low degree first; exact when
    ``c(r) = 0``)."""
    n = len(c) - 1
    b = [Fraction(0)] * n
    b[n - 1] = Fraction(c[n])
    for k in range(n - 1, 0, -1):
        b[k - 1] = c[k] + r * b[k]
    return b


def _square_free_int(n: int) -> tuple[int, int]:
    k, m, f = 1, n, 2
    while f * f <= m:
        while m % (f * f) == 0:
            m //= f * f
            k *= f
        f += 1
    return k, m


def _radical(S: list[Fraction], ns: list[int]) -> tuple[Fraction, list[int], list[Fraction]] | None:
    """``√S(N) = a · T(N) · √R(N)`` with rational ``a``, ``T`` a product of
    integer linear factors ``N − r`` (listed by ``r``) positive at every
    fitted ``N``, and ``R`` free of them; ``None`` when ``S`` is negative or
    the split fails."""
    from math import lcm

    den = lcm(*(a.denominator for a in S)) if S else 1
    ints = [int(a * den) for a in S]
    rest = [Fraction(a) for a in ints]
    tf: list[int] = []
    changed = True
    while changed:
        changed = False
        for r in _int_roots([int(a) for a in rest]):
            q = _divide_linear(rest, r)
            if len(q) >= 2 and _peval(q, r) == 0:
                rest = _divide_linear(q, r)
                tf.append(r)
                changed = True
                break
    if any(any(n - r <= 0 for r in tf) for n in ns):
        return None
    lead_den = Fraction(1, den)
    # pull the integer content of `rest` out as k²·m
    from math import gcd

    g = 0
    for a in rest:
        g = gcd(g, int(a))
    g = g or 1
    sign = 1 if rest[-1] > 0 else -1
    g *= sign
    rest = [a / g for a in rest]
    num = g * lead_den.numerator * lead_den.denominator  # √(g/den) = √(g·den)/den
    if num <= 0:
        return None
    k, m = _square_free_int(num)
    a = Fraction(k, lead_den.denominator)
    rest = [x * m for x in rest]
    return a, tf, rest


def family_expr(fam: dict, N: Any, pool: Any, ns: list[int] | None = None) -> Any:
    """The family as an expression in the symbol ``N``; the square root is
    written ``a·T(N)·√R(N)`` with square factors pulled out when they are
    integer linear factors (``√(9/4 (N−1)²(N+1)) = 3/2 (N−1) √(N+1)``)."""

    def q(a: Fraction) -> Any:
        return (
            pool.integer(a.numerator)
            if a.denominator == 1
            else pool.rational(a.numerator, a.denominator)
        )

    def mono(a: Fraction, k: int) -> Any:
        p = N if k == 1 else N**k
        if k == 0:
            return q(a)
        return p if a == 1 else q(a) * p

    def poly(c: list[Fraction]) -> Any:
        terms = [mono(a, k) for k, a in enumerate(c) if a != 0]
        if not terms:
            return pool.integer(0)
        out = terms[0]
        for t in terms[1:]:
            out = out + t
        return out

    e = poly(fam["P"])
    root = None
    if any(c != 0 for c in fam["S"]):
        rad = _radical(fam["S"], ns) if ns else None
        if rad is None:
            root = _ak.sqrt(poly(fam["S"]))
        else:
            a, tf, rest = rad
            parts = [] if a == 1 else [q(a)]
            parts += [N - r for r in tf]
            if len(rest) > 1 or rest[0] != 1:
                parts.append(_ak.sqrt(poly(rest)))
            root = parts[0] if parts else pool.integer(1)
            for t in parts[1:]:
                root = root * t
    if root is not None:
        if all(c == 0 for c in fam["P"]):
            e = root if fam["sign"] > 0 else -root
        else:
            e = e + root if fam["sign"] > 0 else e - root
    if fam["k"]:
        e = e / (N if fam["k"] == 1 else N ** fam["k"])
    return e


# ---------------------------------------------------------------------------
# the lift
# ---------------------------------------------------------------------------


def _err(message: str) -> Exception:
    from .alkahest import FexError

    exc = FexError(
        f"[E-FEX-009] {message}\nRemediation: the symbolic-N lift needs results of one "
        "skeleton at several N (each from fex.finalize_many_body, exact) whose root is a "
        "sum of pooled leaves (R, R2, P, P2)"
    )
    exc.code = "E-FEX-009"
    return exc


def _root_leaves(shape: str, e: list[int], binary: list[str]) -> list[tuple[int, int]] | None:
    """``[(slot, ±1)]`` when the skeleton is a ``+``/``−`` tree of leaves."""
    from .fex import _shape_tree

    tree = _shape_tree(shape)
    root = next(i for i, nd in enumerate(tree) if nd["depth"] == 0)
    out: list[tuple[int, int]] = []

    def go(i: int, sign: int) -> bool:
        nd = tree[i]
        if nd["kind"] == "leaf":
            out.append((i, sign))
            return True
        if nd["kind"] != "binary":
            return False
        op = binary[e[i]]
        if op not in ("+", "-"):
            return False
        a, b = nd["children"]
        return go(a, sign) and go(b, sign if op == "+" else -sign)

    return out if go(root, 1) else None


def leaf_signature(out: dict) -> tuple[tuple, list, list]:
    """The pooled leaves ``((kind, phi), …)`` of a ``finalize_many_body``
    result whose skeleton is a ``+``/``−`` tree of leaves, sorted, with their
    exact signed weights and inner scales (``None`` except for ``Ps``;
    constant leaves dropped). Raises ``E-FEX-009`` otherwise."""
    from .fex import Template

    n_p, dd_p = out["particles"]
    t = Template(out["shape"], out["unary"], out["binary"], particles=(n_p, dd_p))
    lv = _root_leaves(out["shape"], out["e"], out["binary"])
    if lv is None:
        raise _err("the skeleton is not a sum of leaves")
    sig = []
    weights = []
    scales = []
    for slot, sign in lv:
        kind = t.leaf_kinds[slot]
        phi = out["unary"][out["e"][slot]]
        if kind in (None, "L"):
            raise _err("a coordinate leaf L does not lift to symbolic N")
        if phi in ("0", "1"):
            continue  # a constant: normalisation of ψ
        w = out["params_exact"][t.param_offsets[slot]]
        if w is None:
            raise _err("a leaf weight is not exact")
        c = None
        if kind == "Ps":
            c = out["params_exact"][t.param_offsets[slot] + 2]
            if c is None:
                raise _err("a leaf scale is not exact")
        sig.append((kind, phi))
        weights.append(w if sign > 0 else _negate(w))
        scales.append(c)
    order = sorted(range(len(sig)), key=lambda k: sig[k])
    return (
        tuple(sig[k] for k in order),
        [weights[k] for k in order],
        [scales[k] for k in order],
    )


def symbolic_system(
    signature: tuple,
    weights: list,
    prob: Any,
    x: Any,
    N: Any,
    dd: int,
    scales: list | None = None,
) -> tuple:
    """``(ψ, V)`` in symbolic-``N`` form: ``ψ`` the product over the pooled
    leaves ``signature`` with the given weight expressions (a Jastrow
    product for ``P[log]`` and, in one dimension, ``Ps[logsin]`` —
    ``∏|sin(c(x_i − x_j))|^w`` —, ``exp(w Σ φ)`` otherwise; ``scales`` are
    the ``Ps`` leaves' inner scales as expressions), ``V`` from the
    problem's one-body and pair functions of ``r``."""
    from . import experimental as akx
    from ._fex_finalize import _unary
    from ._fex_many_body import exact_expr

    pool = prob.jet.pool
    i, j, m = pool.symbol("i"), pool.symbol("j"), pool.symbol("m")

    def coord(p: Any, c: int) -> Any:
        return akx.particle(x, p) if dd == 1 else akx.particle(x, p, c + 1)

    def dist(a: Any, b: Any | None, squared: bool) -> Any:
        if dd == 1:
            d = coord(a, 0) - coord(b, 0) if b is not None else coord(a, 0)
            return d**2 if squared else _ak.abs(d)
        s = None
        for c in range(dd):
            d = coord(a, c) - coord(b, c) if b is not None else coord(a, c)
            s = d**2 if s is None else s + d**2
        return s if squared else _ak.sqrt(s)

    psi = None
    scales = scales if scales is not None else [None] * len(signature)
    for (kind, phi), w, c in zip(signature, weights, scales):
        pair = kind in ("P", "P2", "Ps")
        sq = kind in ("R2", "P2")
        if pair and phi == "log" and kind != "Ps":
            factor = akx.pair_product(dist(i, j, sq) ** w, i, j, N)
        elif kind == "Ps" and phi == "logsin":
            if dd != 1:
                raise _err("Ps[logsin] lifts in one dimension only")
            g = _ak.sin(c * (coord(i, 0) - coord(j, 0)))
            factor = akx.pair_product(_ak.abs(g) ** w, i, j, N)
        else:
            arg = dist(i, j, sq) if pair else dist(m, None, sq)
            if kind == "Ps":
                arg = c * arg
            body = _unary(phi, arg, pool)
            total = akx.pair_sum(body, i, j, N) if pair else akx.Sum(body, m, 1, N)
            factor = _ak.exp(w * total)
        psi = factor if psi is None else psi * factor
    if psi is None:
        raise _err("the wave function is constant")
    # the potential, from the problem's one-body / pair functions of r
    # (r = |x_i − x_j| in D = 1, √(Σ_c (x_ic − x_jc)²) otherwise)
    mb = prob.spec["many_body"]
    r = mb["r"]
    V = pool.integer(0)
    if mb["one_body"] is not None:
        f1 = exact_expr(mb["one_body"], pool)
        V = V + akx.Sum(_ak.subs(f1, {r: dist(m, None, False)}), m, 1, N)
    if mb["pair"] is not None:
        f2 = exact_expr(mb["pair"], pool)
        V = V + akx.pair_sum(_ak.subs(f2, {r: dist(i, j, False)}), i, j, N)
    if mb.get("extra") is not None:
        raise _err("an extra potential term does not lift to symbolic N")
    return psi, V


def lift_many_body(results: list[tuple[Any, dict]], *, concrete: tuple = (2, 3, 4)) -> dict:
    """Lift ``[(problem, finalize_many_body output), …]`` (one skeleton,
    several ``N``) to symbolic ``N`` and prove it with
    :func:`alkahest.experimental.verify_many_body`.

    Returns ``{"psi", "potential", "energy", "families", "verification",
    "status"}``; ``status`` is the verifier's (``exactly_verified`` is a
    proof for every ``N``). Raises :class:`FexError` ``E-FEX-009`` when the
    results do not lift (different skeletons, inexact values, a family
    that the data do not determine, or a skeleton that is not a sum of
    pooled leaves).
    """
    try:
        from . import experimental as akx

        verify = akx.verify_many_body
        akx.pair_sum  # noqa: B018  (the symbolic-N pair-sum layer is present)
    except (ImportError, AttributeError) as exc:
        raise _err(f"the symbolic-N pair-sum layer is not available ({exc})") from None
    if len(results) < 2:
        raise _err("need results at two or more N")

    # Each result as its pooled leaves with signed weights: a `+` and a `−`
    # tree with the sign absorbed in the weight are the same function.
    per_n: dict[int, dict] = {}
    signature = None
    for prob, out in results:
        if not out.get("exact") or out.get("energy") is None:
            raise _err("a result is not exact (finalize_many_body did not prove it)")
        n_p, dd_p = out["particles"]
        sig, weights, scales = leaf_signature(out)
        if signature is None:
            signature = sig
        elif sig != signature:
            raise _err("the results use different skeletons")
        per_n[n_p] = {"prob": prob, "out": out, "weights": weights, "scales": scales, "D": dd_p}
    dims = {v["D"] for v in per_n.values()}
    if len(dims) != 1:
        raise _err("the results have different particle dimensions D")
    dd = dims.pop()
    prob0 = results[0][0]
    pool = prob0.jet.pool
    x = pool.symbol("x")
    N = pool.symbol("N")
    families: dict[str, Any] = {}

    def fam_of(name: str, vals: dict[int, Any]) -> Any:
        f = guess_family(vals)
        if f is None:
            # a common transcendental factor (π for a ring scale π/L, π² in
            # its energy): fit the rational cofactor
            split = _common_monomial(vals)
            if split is not None:
                mono, rest = split
                f = guess_family(rest)
                if f is not None:
                    families[name] = {**f, "factor": str(mono)}
                    return family_expr(f, N, pool, sorted(vals)) * mono.to_expr(pool)
            raise _err(f"no family in N fits {name} at N = {sorted(vals)}")
        families[name] = f
        return family_expr(f, N, pool, sorted(vals))

    weights = [
        fam_of(f"{kind}[{phi}] weight", {n: v["weights"][k] for n, v in per_n.items()})
        for k, (kind, phi) in enumerate(signature or ())
    ]
    scales = []
    for k, (kind, phi) in enumerate(signature or ()):
        if kind != "Ps":
            scales.append(None)
            continue
        scales.append(fam_of(f"{kind}[{phi}] scale", {n: v["scales"][k] for n, v in per_n.items()}))
    psi, V = symbolic_system(signature or (), weights, prob0, x, N, dd, scales)
    from ._fex_many_body import _snap

    energy = fam_of("energy", {n: _snap_back(v["out"]["energy"], _snap) for n, v in per_n.items()})
    ver = verify(psi, V, energy, x, N, dim=dd, concrete=tuple(concrete))
    if ver.get("status") == "unverified" and ver.get("residual") is not None:
        # The verifier's residual is Hψ/ψ − E in body-sum form. Its N-dependent
        # coefficients can hold √a^(2k) (from √(1+N) in a family) that its
        # canonical form leaves alone; fold them to a^k (exact) and run the
        # symbolic-N zero test again.
        post = _fold_sqrt_powers(ver["residual"])
        z = akx.many_body_is_zero(post, x, N, dim=dd)
        ver["post_simplify"] = {"residual": post, **z}
        if z.get("proved"):
            ver["status"] = "exactly_verified"
            ver["verified"] = True
            ver["method"] = "verifier residual, simplified, then many_body_is_zero"
    return {
        "psi": psi,
        "potential": V,
        "energy": energy,
        "families": families,
        "verification": ver,
        "status": ver.get("status"),
        "fitted_n": sorted(per_n),
        "symbols": {"x": x, "N": N, "dim": dd},
    }


def _common_monomial(vals: dict[int, Any]) -> tuple[Any, dict[int, Any]] | None:
    """``(M, {n: r_n})`` when every value is a rational ``r_n`` times one
    common basis monomial ``M`` (a ``Const`` such as ``π`` or ``π²``)."""
    from ._fex_finalize import Const

    mono = None
    rest: dict[int, Any] = {}
    for n, c in vals.items():
        terms = getattr(c, "terms", None)
        if not isinstance(c, Const) or terms is None or len(terms) != 1:
            return None
        r, m = terms[0]
        if not m or (mono is not None and m != mono):
            return None
        mono = m
        rest[n] = Const.rational(r)
    return (Const(((Fraction(1), mono),)), rest) if mono is not None else None


def _snap_back(expr: Any, snap: Any) -> Any:
    """The exact constant an energy expression stands for, as a snap object
    (its value is exact; the snap recovers the ``p + q√m`` structure)."""
    v = float(_ak.eval_expr(expr, {}))
    c = snap(v, 10**6, 1e-12)
    return c


def _negate(c: Any) -> Any:
    from ._fex_finalize import Const
    from ._fex_many_body import QuadraticConst

    if isinstance(c, QuadraticConst):
        return QuadraticConst(-c.p, -c.q, c.m)
    if isinstance(c, Const):
        return c.scaled(Fraction(-1))
    raise TypeError(c)


def _fold_sqrt_powers(e: Any) -> Any:
    """``√a^(2k)`` → ``a^k`` everywhere in ``e`` (an exact rewrite)."""
    from ._fex_expr import _number_value, _rebuild

    def f(node: Any, kids: list) -> Any:
        if node.node()[0] != "pow" or len(kids) != 2:
            return None
        base, ex = kids
        nv = _number_value(ex)
        bn = base.node()
        if (
            bn[0] == "func"
            and bn[1] == "sqrt"
            and nv is not None
            and nv == int(nv)
            and int(nv) % 2 == 0
        ):
            (arg,) = bn[2] if isinstance(bn[2], list) else [bn[2]]
            return arg ** (int(nv) // 2)
        return None

    return _rebuild(e, f)
