"""Coincidence and boundary conditions of a fitted many-body ``ψ = e^v`` at a
fixed particle number ``N`` (used by :func:`alkahest.fex.finalize_many_body`).

The exact check in ``finalize_many_body`` proves ``−½(Δv + |∇v|²) + V = E``
wherever ``v`` is smooth, i.e. away from particle coincidences. That alone
does not make ``ψ`` an eigenfunction: the log-form equation is also solved
by functions that are singular at coincidences or grow at infinity
(Calogero–Moser with ``λ → 1 − λ``; the sign-flipped modes of coupled
oscillators). This module reads ``v`` from the template tree and the exact
parameters — never from samples — and states, as items with a status:

* ``coincidence`` — whether ``Hψ = Eψ`` extends across the points where
  ``v`` is not smooth (pair coincidences, and the origin for one-body
  ``|x_m|`` leaves) as a distributional identity on all of ``R^{ND}``.
  ``D = 1``: ``proved`` when ``ψ = (smooth, positive) · ∏|x_i − x_j|^e``
  with a rational ``e > 1`` (``ψ`` is ``C¹`` and ``ψ''`` is locally
  integrable, the criterion of :func:`alkahest.experimental.verify_many_body`),
  or when ``ψ`` is smooth; ``sectors_only`` for a kink or ``e ≤ 1``.
  ``D ≥ 2``: ``proved`` when every factor of ``ψ`` is locally Lipschitz with
  a Laplacian ``O(1/dist)`` near the singular set (Jastrow exponent ``0``
  or ``≥ 1``, distances, logarithms of positive affine forms in pooled
  distances): the singular set has codimension ``D ≥ 2`` (zero capacity),
  ``ψ ∈ W^{1,∞}_loc`` and ``Vψ = Eψ + Δψ/2 ∈ L¹_loc``, so test functions
  can be cut off near it.
* ``boundary`` — square-integrability. ``proved`` when the quadratic part
  ``a Σ|x_m|² + b Σ_{i<j}|x_i − x_j|²`` of ``v`` is negative definite —
  its eigenvalues are ``a`` (centre of mass) and ``a + bN`` (relative
  motion), decided exactly — every other term grows at most linearly or
  logarithmically, and the Jastrow exponent is ``≥ 0``. ``refuted`` when
  ``ψ`` is not square-integrable: a Jastrow exponent ``e`` with
  ``2e + D ≤ 0`` (``ψ² ~ r^{2e}`` near a pair coincidence), or a strictly
  positive eigenvalue of the quadratic part with every other term of at
  most linear growth.

A term the analysis does not recognise makes the item ``not_analysed`` /
``unknown``: nothing is assumed.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any

# ---------------------------------------------------------------------------
# exact numbers p + q·√m (m = 1: rational)
# ---------------------------------------------------------------------------


class _Num:
    __slots__ = ("m", "p", "q")

    def __init__(self, p: Any, q: Any = 0, m: int = 1) -> None:
        self.p, self.q, self.m = Fraction(p), Fraction(q), int(m)
        if self.m == 1:  # √1 = 1
            self.p, self.q = self.p + self.q, Fraction(0)
        elif self.q == 0:
            self.m = 1

    def _join(self, o: _Num) -> int | None:
        if self.m == 1:
            return o.m
        if o.m == 1 or o.m == self.m:
            return self.m
        return None

    def __add__(self, o: _Num) -> _Num | None:
        m = self._join(o)
        return None if m is None else _Num(self.p + o.p, self.q + o.q, m)

    def scale(self, k: Any) -> _Num | None:
        if not isinstance(k, _Num):
            k = _Num(k)
        m = self._join(k)
        if m is None:
            return None
        # (p + q√m)(r + s√m) = pr + qs·m + (ps + qr)√m
        return _Num(self.p * k.p + self.q * k.q * m, self.p * k.q + self.q * k.p, m)

    def sign(self) -> int:
        sp = (self.p > 0) - (self.p < 0)
        sq = (self.q > 0) - (self.q < 0)
        if sq == 0:
            return sp
        if sp == 0 or sp == sq:
            return sq
        # opposite signs: compare p² with q²·m
        d = self.p * self.p - self.q * self.q * self.m
        return sp if d > 0 else (sq if d < 0 else 0)

    def rational(self) -> Fraction | None:
        return self.p if self.q == 0 else None

    def __str__(self) -> str:
        if self.q == 0:
            return str(self.p)
        return f"{self.p} + {self.q}*sqrt({self.m})" if self.p else f"{self.q}*sqrt({self.m})"


def _num(c: Any) -> _Num | None:
    """An exact parameter (``Const`` / ``QuadraticConst``) as a :class:`_Num`,
    or ``None`` when it is neither rational nor a quadratic surd."""
    from ._fex_finalize import Const
    from ._fex_many_body import QuadraticConst

    if isinstance(c, QuadraticConst):
        return _Num(c.p, c.q, c.m)
    if isinstance(c, Const):
        f = c.as_fraction()
        if f is not None:
            return _Num(f)
        # r₀ + r₁·√2 or r₀ + r₁·√3
        out = _Num(0)
        for r, mono in c.terms:
            if not mono:
                t = _Num(r)
            elif len(mono) == 1 and mono[0][1] == 1 and mono[0][0] in ("sqrt2", "sqrt3"):
                t = _Num(0, r, 2 if mono[0][0] == "sqrt2" else 3)
            else:
                return None
            out = out + t
            if out is None:
                return None
        return out
    if isinstance(c, (int, Fraction)):
        return _Num(c)
    return None


# ---------------------------------------------------------------------------
# v as an affine combination of pooled sums (abstract interpretation of the
# template tree)
# ---------------------------------------------------------------------------
#
# A value is ``{"const": _Num | None, "terms": {key: _Num}}`` with keys
# ``("sum", leaf, phi)`` for ``Σ φ(arg)`` over the leaf's particles / pairs and
# ``("log", inner)`` for ``log(inner)`` with ``inner`` an affine value (frozen);
# ``None`` is a node the analysis does not read. ``const`` is ``None`` when
# the constant is not an exact number (it only matters inside a ``log``).


def _aff(const: _Num | None, terms: dict | None = None) -> dict:
    return {"const": const, "terms": dict(terms or {})}


def _add(a: dict | None, b: dict | None, sign: int = 1) -> dict | None:
    if a is None or b is None:
        return None
    out = dict(a["terms"])
    for k, c in b["terms"].items():
        c2 = c if sign > 0 else c.scale(-1)
        if c2 is None:
            return None
        if k in out:
            s = out[k] + c2
            if s is None:
                return None
            if s.sign() == 0:
                del out[k]
            else:
                out[k] = s
        else:
            out[k] = c2
    if a["const"] is None or b["const"] is None:
        const = None
    else:
        bc = b["const"] if sign > 0 else b["const"].scale(-1)
        const = None if bc is None else a["const"] + bc
    return _aff(const, out)


def _scale(a: dict | None, k: _Num | None) -> dict | None:
    if a is None or k is None:
        return None
    if k.sign() == 0:
        return _aff(_Num(0))
    terms = {}
    for key, c in a["terms"].items():
        s = c.scale(k)
        if s is None:
            return None
        terms[key] = s
    const = None if a["const"] is None else a["const"].scale(k)
    return _aff(const, terms)


def _freeze(a: dict) -> tuple:
    return (
        str(a["const"]) if a["const"] is not None else None,
        tuple(sorted((k, str(c)) for k, c in a["terms"].items())),
    )


def _read_v(out: dict) -> tuple[dict | None, dict]:
    """``v`` of a ``finalize_many_body`` result as an affine value, and the
    inner affine forms of its ``log`` terms (by frozen key)."""
    from .fex import _shape_tree

    tree = _shape_tree(out["shape"])
    unary, binary, e = out["unary"], out["binary"], out["e"]
    params = [_num(c) if c is not None else None for c in out["params_exact"]]
    from .fex import Template

    n, dd = out["particles"]
    tpl = Template(out["shape"], unary, binary, particles=(n, dd))
    kinds, offs = tpl.leaf_kinds, tpl.param_offsets
    logs: dict = {}
    vals: list[dict | None] = [None] * len(tree)

    def p(k: int) -> _Num | None:
        return params[k] if 0 <= k < len(params) else None

    def node(i: int) -> dict | None:
        nd = tree[i]
        op_i = e[i]
        if nd["kind"] == "leaf":
            kind = kinds[i]
            if kind in (None, "L"):
                return None
            phi = unary[op_i]
            w, b = p(offs[i]), p(offs[i] + 1)
            if w is None or b is None:
                return None
            if phi == "0" or w.sign() == 0:
                return _aff(b)
            if phi == "1":
                return _aff(None)  # w·(number of particles or pairs) + b
            return _aff(b, {("sum", kind, phi): w})
        if nd["kind"] == "unary":
            child = node(nd["children"][0])
            a, b = p(offs[i]), p(offs[i] + 1)
            if a is None or b is None:
                return None
            op = unary[op_i]
            if op == "0" or a.sign() == 0:
                return _aff(b)
            if child is None:
                return None
            if op == "id":
                inner = child
            elif op == "log":
                if not child["terms"]:
                    return None  # log of a constant: not an exact number here
                key = ("log", _freeze(child))
                logs[key] = child
                inner = _aff(_Num(0), {key: _Num(1)})
            elif not child["terms"]:
                return _aff(None)  # op(constant): a constant, not exact
            else:
                return None
            return _add(_scale(inner, a), _aff(b))
        # binary
        left, right = (node(c) for c in nd["children"])
        op = binary[op_i]
        if op == "+":
            return _add(left, right)
        if op == "-":
            return _add(left, right, -1)
        if op == "*" and left is not None and right is not None:
            for k_, other in ((left, right), (right, left)):
                if not k_["terms"] and k_["const"] is not None:
                    return _scale(other, k_["const"])
        return None

    root = next(i for i, nd in enumerate(tree) if nd["depth"] == 0)
    vals[root] = node(root)
    return vals[root], logs


# ---------------------------------------------------------------------------
# the conditions
# ---------------------------------------------------------------------------

# pooled sums: class and quadratic contribution
#   smooth: a polynomial in the coordinates
#   lipschitz: |x_m| or r_ij (a kink on a set of codimension D)
_ONE_BODY = ("R", "R2")


def _sum_class(kind: str, phi: str) -> str | None:
    if phi == "id":
        return "smooth" if kind in ("R2", "P2") else "lipschitz"
    if phi == "sq":
        return "smooth"
    return None


def _quadratic_slot(kind: str, phi: str) -> str | None:
    """``'a'`` for ``Σ|x_m|²``, ``'b'`` for ``Σ r_ij²``; ``None`` otherwise."""
    if (kind, phi) in (("R2", "id"), ("R", "sq")):
        return "a"
    if (kind, phi) in (("P2", "id"), ("P", "sq")):
        return "b"
    return None


def _positive_affine(a: dict) -> str | None:
    """``'smooth'`` / ``'lipschitz'`` when ``a = c₀ + Σ cₖ Sₖ`` with ``c₀ > 0``
    and every ``cₖ ≥ 0``, ``Sₖ ≥ 0`` of polynomial growth (so ``a ≥ c₀ > 0``
    everywhere); else ``None``."""
    c0 = a["const"]
    if c0 is None or c0.sign() <= 0:
        return None
    cls = "smooth"
    for key, c in a["terms"].items():
        if key[0] != "sum" or c.sign() < 0:
            return None
        k = _sum_class(key[1], key[2])
        if k is None:
            return None
        if k == "lipschitz":
            cls = "lipschitz"
    return cls


def _item(kind: str, status: str, detail: str) -> dict:
    return {"kind": kind, "status": status, "detail": detail}


def fixed_n_conditions(out: dict, symbolic: list | None = None) -> list[dict]:
    """The ``coincidence`` and ``boundary`` items for the ``ψ = e^v`` of a
    ``finalize_many_body`` result (see the module docstring).

    A scaled pair leaf ``Ps`` (``Σ φ(c·r_ij)``, e.g. the Sutherland factor
    ``log|sin(c r_ij)|``) makes ``ψ`` periodic rather than decaying; its
    items are ``symbolic``, the ones :func:`alkahest.experimental.verify_many_body`
    states for the same ``ψ`` and ``V`` written over a symbolic ``N``
    (periodicity of ``ψ`` and ``V`` decided exactly), which hold at every
    ``N`` and so at this one. Without them such a ``ψ`` is not analysed."""
    n, dd = out["particles"]
    try:
        v, logs = _read_v(out)
    except Exception as exc:  # a template the reader does not know
        v, logs = None, {}
        why = f"the template could not be read ({type(exc).__name__})"
    else:
        why = (
            "log psi has a term this analysis does not read (only pooled id/sq/log leaves, "
            "sums, and logarithms of positive affine forms in them)"
        )
    if v is None:
        return [_item("coincidence", "not_analysed", why), _item("boundary", "unknown", why)]
    if any(key[0] == "sum" and key[1] == "Ps" for key in v["terms"]):
        if symbolic:
            return [dict(c) for c in symbolic]
        why = "a scaled pair leaf Ps: only the symbolic-N conditions apply, and none are available"
        return [_item("coincidence", "not_analysed", why), _item("boundary", "unknown", why)]
    jastrow = _Num(0)
    quad = {"a": _Num(0), "b": _Num(0)}
    lipschitz: list[str] = []
    other: list[str] = []  # terms of polynomial growth that are not quadratic
    opaque: list[str] = []
    for key, c in v["terms"].items():
        if key[0] == "sum":
            _, kind, phi = key
            name = f"{kind}[{phi}]"
            if phi == "log" and kind in ("P", "P2"):
                s = jastrow + (c if kind == "P" else c.scale(2))
                if s is None:
                    opaque.append(name)
                else:
                    jastrow = s
                continue
            slot = _quadratic_slot(kind, phi)
            if slot is not None:
                s = quad[slot] + c
                if s is None:
                    opaque.append(name)
                else:
                    quad[slot] = s
                continue
            cls = _sum_class(kind, phi)
            if cls == "lipschitz":
                lipschitz.append(name)
            elif cls == "smooth":
                other.append(name)  # quartic: smooth, but not of controlled growth
            else:
                opaque.append(name)
        else:
            inner = logs.get(key)
            cls = _positive_affine(inner) if inner is not None else None
            if cls is None:
                opaque.append("log(...)")
            elif cls == "lipschitz":
                lipschitz.append("log(positive affine form in distances)")
    if opaque:
        why = f"log psi has terms this analysis does not read: {', '.join(sorted(set(opaque)))}"
        return [_item("coincidence", "not_analysed", why), _item("boundary", "unknown", why)]
    items = [_coincidence(n, dd, jastrow, lipschitz), _boundary(n, dd, jastrow, quad, other)]
    return items


def _coincidence(n: int, dd: int, e: _Num, lipschitz: list[str]) -> dict:
    es = str(e)
    if e.sign() == 0 and not lipschitz:
        return _item(
            "coincidence",
            "proved",
            "psi = exp(v) with v a polynomial plus logarithms of positive polynomials: psi is "
            "smooth and positive, so H psi = E psi off coincidences extends to all of R^(ND) "
            "(V psi = E psi + Laplacian psi / 2 is continuous)",
        )
    if dd == 1:
        if lipschitz:
            return _item(
                "coincidence",
                "sectors_only",
                f"{', '.join(lipschitz)}: psi has a kink where a distance |x_i - x_j| or |x_m| "
                "vanishes, so H psi carries a delta-function term there; H psi = E psi holds on "
                "each ordered sector only",
            )
        if n < 2:
            return _item("coincidence", "not_applicable", "one particle: no coincidences")
        if (e + _Num(-1)).sign() > 0:
            return _item(
                "coincidence",
                "proved",
                f"psi = (smooth, positive) * prod |x_i - x_j|^{es} with {es} > 1: psi is C^1 with "
                "zero derivative at coincidences and psi'' is locally integrable; with "
                "H psi = E psi off coincidences, V psi = E psi + psi''/2 is locally integrable, so "
                "H psi = E psi holds as a distributional identity on all of R^N",
            )
        if e.sign() > 0:
            return _item(
                "coincidence",
                "sectors_only",
                f"psi ~ |x_i - x_j|^{es} with 0 < {es} <= 1 (a kink or a singular derivative): "
                "H psi = E psi holds on each ordered sector with psi = 0 at its walls, not on R^N",
            )
        return _item(
            "coincidence",
            "sectors_only",
            f"psi ~ |x_i - x_j|^{es} with {es} < 0 is singular at coincidences "
            "(the lambda -> 1 - lambda branch of a Jastrow factor); the identity holds on each "
            "ordered sector only",
        )
    # D >= 2: codimension-D singular set
    if e.sign() == 0 or (e + _Num(-1)).sign() >= 0:
        what = f"prod r_ij^{es} with {es} >= 1" if e.sign() != 0 else "no Jastrow factor"
        return _item(
            "coincidence",
            "proved",
            f"D = {dd}: {what}; every factor of psi is locally Lipschitz with a Laplacian "
            "O(1/r) near the set where a distance vanishes (codimension D >= 2, zero capacity): "
            "psi is in W^{1,inf}_loc and V psi = E psi + Laplacian psi / 2 is locally integrable, "
            "so H psi = E psi holds as a distributional identity on all of R^(ND)",
        )
    return _item(
        "coincidence",
        "not_analysed",
        f"D = {dd}: psi ~ r_ij^{es} with {es} < 1 is not locally Lipschitz at coincidences; "
        "the extension across them is not analysed",
    )


def _boundary(n: int, dd: int, e: _Num, quad: dict, other: list[str]) -> dict:
    es = str(e)
    if n >= 2 and (e.scale(2) + _Num(dd)).sign() <= 0:
        return _item(
            "boundary",
            "refuted",
            f"psi ~ r_ij^{es} near a pair coincidence with 2*({es}) + D <= 0 (D = {dd}): psi^2 is "
            "not integrable there, so psi is not square-integrable (not a bound state)",
        )
    a = quad["a"]
    # eigenvalues of a Σ|x_m|² + b Σ_{i<j} |x_i − x_j|²: a (centre of mass),
    # a + bN (relative motion, N ≥ 2)
    eig = [("centre of mass", a)]
    if n >= 2:
        rel = a + quad["b"].scale(n)
        if rel is None:
            return _item("boundary", "unknown", "the quadratic form's eigenvalues mix surds")
        eig.append(("relative motion", rel))
    form = f"({a}) sum_m |x_m|^2 + ({quad['b']}) sum_(i<j) |x_i - x_j|^2"
    if other:
        return _item(
            "boundary",
            "unknown",
            f"log psi has the higher-degree terms {', '.join(other)}; decay is not analysed",
        )
    pos = [(name, lam) for name, lam in eig if lam.sign() > 0]
    if pos:
        name, lam = pos[0]
        return _item(
            "boundary",
            "refuted",
            f"the quadratic part {form} of log psi has the positive eigenvalue {lam} "
            f"({name}) and every other term grows at most linearly or logarithmically, so psi "
            "grows like a Gaussian along that mode: not square-integrable",
        )
    if any(lam.sign() == 0 for _n, lam in eig):
        return _item(
            "boundary",
            "unknown",
            f"the quadratic part {form} of log psi is only negative semi-definite; decay is not "
            "proved",
        )
    if e.sign() < 0:
        return _item(
            "boundary",
            "unknown",
            f"psi ~ r_ij^{es} with {es} < 0: integrability at multiple coincidences is not "
            "analysed",
        )
    lam = ", ".join(f"{lam} ({name})" for name, lam in eig)
    return _item(
        "boundary",
        "proved",
        f"decay: the quadratic part {form} of log psi is negative definite (eigenvalues {lam}, "
        "decided exactly), the Jastrow exponent is >= 0 and every other term grows at most "
        "linearly or logarithmically, so psi is bounded by a polynomial times "
        "exp(-c |x|^2 + C |x|) with c > 0 and is square-integrable",
    )
