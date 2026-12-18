"""Many-body problems for ``alkahest.fex``: Hamiltonians ``−½ΣΔ_m + V₁ + V₂``,
their energies, and the exact closed form of a fitted ground state.

**Experimental**, like the rest of :mod:`alkahest.fex`.

The templates are ordinary :class:`~alkahest.fex.Template` objects with a
particle layout (``particles=(N, D)``) and the pooled leaves ``R``, ``R2``,
``P``, ``P2``; the fused evaluator handles them (see the Rust module
``alkahest_core::fex``). This module adds:

* :func:`many_body_problem` (``fex.Problem.many_body``): the log form
  ``−½(Δv + |∇v|²) + V = E`` for ``v = log ψ`` with the centred loss, or the
  Rayleigh quotient of ``2H``;
* :func:`many_body_energy` (``fex.many_body_energy``): the energy of a fitted
  candidate, as a sample mean with its spread — a statistical estimate, not
  a bound;
* :func:`finalize_many_body` (``fex.finalize_many_body``): snaps the
  parameters and the energy to exact constants under a loss gate, verifies
  the log-form residual exactly at the fitted ``N`` (a symbolic zero test;
  nothing is sampled), and reports the pooled structure of ``v`` (which
  leaves, with which exact weights) for the symbolic-``N`` lift.
"""

from __future__ import annotations

import math
import time
from fractions import Fraction
from typing import Any

import numpy as np

import alkahest as _ak

__all__ = ["finalize_many_body", "many_body_energy", "many_body_problem"]


def _simp(e: Any) -> Any:
    r = _ak.simplify(e)
    return getattr(r, "value", r)


def _is_expr(v: Any) -> bool:
    return type(v).__name__ == "Expr"


def _of_r(f: Any, r: Any) -> Any:
    """A callable of the distance, a number, an expression in ``r``, or None."""
    if f is None:
        return None
    return f(r) if callable(f) else f


def _sq_norm(parts: list[Any]) -> Any:
    out = parts[0] ** 2
    for p in parts[1:]:
        out = out + p**2
    return out


def particle_distances(x: list[Any], n: int, dd: int) -> tuple[list[Any], list[Any]]:
    """``|x_m|²`` per particle and ``r_ij²`` per pair ``i < j`` (lexicographic),
    as expressions in the coordinate symbols ``x`` (particle-major)."""
    rad = [_sq_norm([x[m * dd + a] for a in range(dd)]) for m in range(n)]
    pairs = [
        _sq_norm([x[i * dd + a] - x[j * dd + a] for a in range(dd)])
        for i in range(n)
        for j in range(i + 1, n)
    ]
    return rad, pairs


def many_body_problem(
    cls: Any,
    n_particles: int,
    particle_dim: int,
    *,
    one_body: Any = None,
    pair: Any = None,
    potential: Any = None,
    form: str = "log",
    exact: Any = None,
    loss: str = "centered",
) -> Any:
    """See :meth:`alkahest.fex.Problem.many_body`."""
    from . import fex as _fex

    n, dd = int(n_particles), int(particle_dim)
    if n < 1 or dd < 1:
        raise ValueError("n_particles and particle_dim must be at least 1")
    if form not in ("log", "rayleigh"):
        raise ValueError(f"unknown form {form!r}; use 'log' or 'rayleigh'")
    if loss not in ("centered", "vmc"):
        raise ValueError(f"unknown loss {loss!r}; use 'centered' or 'vmc'")
    if loss == "vmc" and form != "log":
        raise ValueError("loss='vmc' needs form='log'")
    jet = _fex.Jet(n * dd)
    pool = jet.pool
    x = jet.x
    r = pool.symbol("r")
    v1 = _of_r(one_body, r)
    v2 = _of_r(pair, r)
    rad, prs = particle_distances(x, n, dd)
    terms: list[Any] = []
    for f, ss in ((v1, rad), (v2, prs)):
        if f is None:
            continue
        if not _is_expr(f):
            if float(f) != 0.0:
                terms.extend(pool.integer(0) + f for _ in ss)
            continue
        for s in ss:
            terms.append(_simp(_ak.subs(f, {r: _ak.sqrt(s)})))
    extra = potential(x) if callable(potential) else potential
    if extra is not None:
        terms.append(extra)
    V = terms[0] if terms else pool.integer(0)
    for t in terms[1:]:
        V = V + t
    mb = {
        "n": n,
        "D": dd,
        "r": r,
        "one_body": v1,
        "pair": v2,
        "extra": extra,
        "potential": V,
        "form": form,
        "energy_scale": 1.0 if form == "log" else 0.5,
        "loss": loss,
    }
    if form == "log":
        grad2 = jet.grad[0] ** 2
        for g in jet.grad[1:]:
            grad2 = grad2 + g**2
        op = -(jet.lap + grad2) / 2 + V
        prob = cls._make(
            n * dd,
            "expr",
            jet,
            0.0,
            None,
            None,
            exact,
            operator=op,
            u=jet.u,
            lap=jet.lap,
            grad=jet.grad,
            ut=None,
            time=None,
            bc_weight=0.0,
            loss="centered",
            power=3.0,
            particles=(n, dd),
        )
    else:
        prob = cls._make(
            n * dd,
            "poisson",
            jet,
            None,
            None,
            2 * V,
            exact,
            loss="rayleigh",
            bc_weight=0.0,
            particles=(n, dd),
        )
    prob.spec["many_body"] = mb
    return prob


def _mb_spec(problem: Any) -> dict:
    mb = (getattr(problem, "spec", None) or {}).get("many_body")
    if mb is None:
        from .alkahest import FexError

        exc = FexError(
            "[E-FEX-009] not a many-body problem\n"
            "Remediation: build the problem with fex.Problem.many_body"
        )
        exc.code = "E-FEX-009"
        raise exc
    return mb


def _potential_values(problem: Any, pts: np.ndarray) -> np.ndarray:
    mb = _mb_spec(problem)
    V = mb["potential"]
    if not _is_expr(V):
        return np.full(pts.shape[0], float(V))
    f = _ak.compile_expr(V, list(problem.x))
    return np.asarray(
        _ak.numpy_eval(f, *[pts[:, i].copy() for i in range(pts.shape[1])]), dtype=np.float64
    ).ravel()


def many_body_energy(evaluator: Any, e: Any, theta: Any, points: Any = None) -> dict:
    """See :func:`alkahest.fex.many_body_energy`."""
    problem = evaluator.problem
    mb = _mb_spec(problem)
    pts = evaluator.points if points is None else np.asarray(points, dtype=np.float64)
    pts = pts.reshape(-1, evaluator.template.dim)
    u, g, lap = evaluator.jets(e, theta, pts)
    V = _potential_values(problem, pts)
    if mb["form"] == "log":
        el = -0.5 * (lap + (g * g).sum(axis=1)) + V
        ok = np.isfinite(el)
        if not ok.all():
            return {"energy": math.inf, "std": math.inf, "n": int(ok.sum())}
        return {"energy": float(el.mean()), "std": float(el.std()), "n": len(el)}
    num = ((g * g).sum(axis=1) + 2 * V * u * u).mean()
    den = (u * u).mean()
    return {"energy": float(0.5 * num / den), "std": math.nan, "n": len(u)}


# ---------------------------------------------------------------------------
# finalize
# ---------------------------------------------------------------------------


class QuadraticConst:
    """``(p + q·√m)/1`` with rationals ``p, q`` and a square-free ``m > 1``:
    a real root of an integer quadratic ``a + b c + d c² = 0``."""

    def __init__(self, p: Any, q: Any, m: int) -> None:
        self.p, self.q, self.m = p, q, m

    def value(self) -> float:
        return float(self.p) + float(self.q) * math.sqrt(self.m)

    def to_expr(self, pool: Any) -> Any:
        from ._fex_finalize import _qexpr

        return _qexpr(self.p, pool) + _qexpr(self.q, pool) * _ak.sqrt(pool.integer(self.m))

    def __str__(self) -> str:
        return f"{self.p} + {self.q}*sqrt({self.m})"


def _squarefree(n: int) -> tuple[int, int]:
    """``n = k²·m`` with ``m`` square-free; returns ``(k, m)``."""
    k, m, f = 1, n, 2
    while f * f <= m:
        while m % (f * f) == 0:
            m //= f * f
            k *= f
        f += 1
    return k, m


def _snap_quadratic(value: float, max_coeff: int = 10_000, rel_tol: float = 1e-11) -> Any:
    """A quadratic surd ``p + q√m`` near ``value``, found as a small integer
    relation ``a + b·value + d·value² = 0`` by LLL; accepted only within
    ``rel_tol`` (the relation's coefficients are bounded by ``max_coeff``,
    so a chance match at that tolerance is unlikely). ``None`` otherwise."""
    from fractions import Fraction

    from .lattice import lll_reduce_rows

    if not math.isfinite(value) or value == 0.0:
        return None
    K = 10**13
    rows = [
        [1, 0, 0, K],
        [0, 1, 0, round(K * value)],
        [0, 0, 1, round(K * value * value)],
    ]
    try:
        red = lll_reduce_rows(rows)
    except Exception:
        return None
    for a, b, d, _ in red:
        if d == 0 or max(abs(a), abs(b), abs(d)) > max_coeff:
            continue
        disc = b * b - 4 * a * d
        if disc <= 0:
            continue
        k, m = _squarefree(disc)
        if m == 1:
            continue
        for sign in (1, -1):
            p = Fraction(-b, 2 * d)
            q = Fraction(sign * k, 2 * d)
            c = QuadraticConst(p, q, m)
            if abs(c.value() - value) <= rel_tol * max(1.0, abs(value)):
                return c
    return None


def _snap(value: float, max_den: int, rel_tol: float) -> Any:
    """The simplest exact constant near ``value`` (``Const``, or a
    :class:`QuadraticConst`), or None."""
    from ._fex_finalize import Const, _exact_float, snap_candidates

    if value == 0.0:
        return Const.rational(0)
    from fractions import Fraction

    q = Fraction(value).limit_denominator(max_den)
    if abs(float(q) - value) <= 1e-3 * rel_tol * max(1.0, abs(value)):
        return Const.rational(q)
    ex = _exact_float(value)
    if ex is not None:
        return ex
    cands = snap_candidates(value, max_den=max_den, rel_tol=rel_tol)
    if cands and cands[0][0].is_rational():
        return cands[0][0]
    quad = _snap_quadratic(value)
    if quad is not None:
        return quad
    return cands[0][0] if cands else None


def _snap_options(value: float, max_den: int, rel_tol: float) -> list:
    """Every exact candidate near ``value``, simplest first (the first is
    :func:`_snap`'s choice)."""
    from ._fex_finalize import snap_candidates

    out = []
    first = _snap(value, max_den, rel_tol)
    if first is not None:
        out.append(first)
    for c, _how in snap_candidates(value, max_den=max_den, rel_tol=rel_tol)[:6]:
        if str(c) not in {str(o) for o in out}:
            out.append(c)
    quad = _snap_quadratic(value)
    if quad is not None and str(quad) not in {str(o) for o in out}:
        out.append(quad)
    return out


def _residual_rows(ev: Any, e: list[int], th: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r, j = ev.residual_and_jacobian(e, th)
    return r, j


def finalize_many_body(
    result: Any,
    problem: Any,
    *,
    template: Any = None,
    points: Any = None,
    max_den: int = 1000,
    snap_tol: float = 1e-7,
    loss_gate: float | None = None,
    verify: bool = True,
    verify_max_terms: int = 20000,
) -> dict:
    """Exact closed form of a fitted ``form="log"`` many-body candidate.

    1. Parameters the loss does not see (a zero column of the residual
       Jacobian, e.g. the additive constant of ``v = log ψ``) are set to 0.
    2. Every other parameter is snapped to the simplest exact constant
       within ``snap_tol`` (rationals with denominator ``≤ max_den``, and
       the constants of :func:`alkahest.fex.snap_candidates`); the snapped
       candidate is kept only if its loss stays within the gate
       (``max(1e-20, 100·loss₀)`` unless ``loss_gate`` is given).
    3. The energy (the mean local energy) is snapped the same way.
    4. With ``verify``, ``−½(Δv + |∇v|²) + V`` is proved to be the
       constant ``E`` exactly at the fitted ``N`` (nothing is sampled):
       first on the pooled representation (:func:`verify_pooled`, a cost
       independent of ``N``), else by expansion (:func:`verify_log_form`;
       more than ``verify_max_terms`` pieces → ``not_attempted``).
    5. A proved identity holds away from particle coincidences. The
       ``coincidence`` and ``boundary`` conditions
       (:mod:`alkahest._fex_many_body_conditions`) are then attached as
       ``verification["conditions"]``; ``status`` is ``exactly_verified``
       only when both are proved (``ψ`` is a square-integrable
       eigenfunction), else ``identity_verified`` with ``missing`` naming
       what is not proved (e.g. the singular ``λ → 1 − λ`` branch).

    Returns ``{"exact", "expr", "energy", "energy_float", "loss",
    "loss_initial", "params", "leaves", "verification", "log",
    "seconds"}``; ``leaves`` lists each many-body leaf as
    ``(slot, token, phi, weight)`` with the exact weight — the pooled
    structure the symbolic-``N`` lift reads.
    """
    from . import fex as _fex
    from ._fex_finalize import Const

    t0 = time.perf_counter()
    mb = _mb_spec(problem)
    if mb["form"] != "log":
        raise ValueError("finalize_many_body needs a form='log' problem")
    tpl = template if template is not None else getattr(result, "template", None)
    if tpl is None:
        raise ValueError("pass template= (the result does not carry one)")
    pts = points if points is not None else getattr(result, "points", None)
    if pts is None:
        raise ValueError("pass points= (the result does not carry them)")
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, tpl.dim)
    e = [int(v) for v in result.e]
    th0 = np.asarray(result.theta, dtype=np.float64).copy()
    ev = _fex.Evaluator(tpl, problem, pts)
    log: list[str] = []
    loss0 = float(ev.loss(e, th0))
    gate = loss_gate if loss_gate is not None else max(1e-20, 100.0 * loss0)
    # 1. invisible parameters -> 0
    th = th0.copy()
    _r, J = _residual_rows(ev, e, th)
    col = np.sqrt((J * J).sum(axis=0))
    scale = max(float(col.max()), 1e-300)
    free = [k for k in range(len(th)) if col[k] <= 1e-12 * scale]
    for k in free:
        th[k] = 0.0
    if free:
        log.append(f"parameters {free} do not change the loss: set to 0")
    # 2. snap the rest, all at once, then one at a time on failure
    exact: dict[int, Any] = {k: Const.rational(0) for k in free}
    for k in range(len(th)):
        if k in exact:
            continue
        c = _snap(float(th[k]), max_den, snap_tol)
        if c is not None:
            exact[k] = c
    trial = th.copy()
    for k, c in exact.items():
        trial[k] = c.value()
    lt = float(ev.loss(e, trial))
    if lt <= gate:
        th = trial
        log.append(f"snapped every parameter (loss {lt:.3g})")
    else:
        log.append(f"joint snap rejected (loss {lt:.3g} > gate {gate:.3g}); snapping one at a time")
        keep: dict[int, Any] = {k: Const.rational(0) for k in free}
        for k in range(len(th)):
            if k in keep:
                continue
            for c in _snap_options(float(th[k]), max_den, snap_tol):
                t2 = th.copy()
                for kk, cc in keep.items():
                    t2[kk] = cc.value()
                t2[k] = c.value()
                if float(ev.loss(e, t2)) <= gate:
                    keep[k] = c
                    break
        exact = keep
        for k, c in exact.items():
            th[k] = c.value()
    all_exact = len(exact) == len(th)
    loss = float(ev.loss(e, th))
    en = many_body_energy(ev, e, th)
    jet = problem.jet
    pool = jet.pool
    x = list(jet.x)
    params = [
        exact[k].to_expr(pool) if k in exact else pool.integer(0) + float(th[k])
        for k in range(len(th))
    ]
    expr = _simp(tpl.instantiate_symbolic(e, params, x))
    kinds = tpl.leaf_kinds
    offs = tpl.param_offsets
    leaves = []
    for s, kd in enumerate(kinds):
        if kd is not None and kd != "L":
            w = exact.get(offs[s])
            leaves.append((s, kd, tpl.unary[e[s]], str(w) if w is not None else float(th[offs[s]])))
    out: dict[str, Any] = {
        "exact": bool(all_exact),
        "expr": expr,
        "energy": None,
        "energy_float": en["energy"],
        "energy_std": en["std"],
        "loss": loss,
        "loss_initial": loss0,
        "params": [str(exact[k]) if k in exact else float(th[k]) for k in range(len(th))],
        "leaves": leaves,
        "e": e,
        "shape": tpl.shape,
        "unary": list(tpl.unary),
        "binary": list(tpl.binary),
        "particles": tpl.particles,
        "params_exact": [exact.get(k) for k in range(len(th))],
        "verification": {"status": "not_attempted"},
        "log": log,
    }
    if verify and out["exact"]:
        # The energy is not snapped from the sample mean: the exact check
        # reduces −½(Δv + |∇v|²) + V to a constant, and that constant is E.
        ver = verify_pooled(out, problem)
        if ver.get("status") == "exactly_verified":
            ev_e = float(_ak.eval_expr(ver["energy"], {}))
            if not math.isclose(ev_e, en["energy"], rel_tol=1e-6, abs_tol=1e-6):
                # never expected; the expanded check decides instead
                ver = {**ver, "status": "unverified", "verified": False, "energy": None}
                log.append(f"pooled energy {ev_e} differs from the sample mean; not used")
        if ver.get("status") != "exactly_verified":
            expanded = verify_log_form(expr, problem, None, verify_max_terms)
            if ver.get("status") != "not_applicable":
                expanded["pooled"] = ver
            ver = expanded
        if ver.get("status") == "exactly_verified":
            ver = _with_conditions(ver, out)
        out["verification"] = ver
        out["energy"] = ver.get("energy")
        if out["energy"] is not None:
            ev_e = float(_ak.eval_expr(out["energy"], {}))
            if not math.isclose(ev_e, en["energy"], rel_tol=1e-8, abs_tol=1e-8):
                log.append(f"exact energy {ev_e} differs from the sample mean {en['energy']}")
    out["exact"] = bool(out["exact"] and out["energy"] is not None)
    out["seconds"] = time.perf_counter() - t0
    return out


def _with_conditions(ver: dict, out: dict) -> dict:
    """Attach the coincidence and boundary items to a proved identity, and
    keep ``exactly_verified`` only when both are proved: otherwise the status
    is ``identity_verified`` (``Hψ = Eψ`` holds away from coincidences) and
    ``missing`` names what is not proved."""
    from ._fex_many_body_conditions import fixed_n_conditions

    conds = fixed_n_conditions(out, ver.get("symbolic_conditions"))
    missing = [
        f"{c['kind']}: {c['status']}"
        for c in conds
        if c["status"] not in ("proved", "not_applicable")
    ]
    ver = dict(ver)
    ver["conditions"] = conds
    ver["missing"] = missing
    ver["identity"] = "exactly_verified"
    if missing:
        ver["status"] = "identity_verified"
        ver["verified"] = False
        ver["domain"] = (
            "H psi = E psi is proved away from the points where log psi is not smooth "
            "(particle coincidences); psi is not proved to be an eigenfunction ("
            + "; ".join(missing)
            + ")"
        )
    elif any(
        c["kind"] == "boundary" and str(c.get("detail", "")).startswith("periodic") for c in conds
    ):
        ver["domain"] = (
            "H psi = E psi as a distributional identity, with psi and V periodic in every "
            "coordinate (see the boundary item): an eigenfunction on the ring of that "
            "length, not a square-integrable state on R^(ND)"
        )
    else:
        ver["domain"] = (
            "H psi = E psi on all of R^(ND) as a distributional identity, and psi is "
            "square-integrable: an eigenfunction"
        )
    return ver


def exact_expr(v: Any, pool: Any, notes: list | None = None) -> Any:
    """``v`` with each float constant replaced by the exact constant it stands
    for (``2.0`` → ``2``, ``0.785…`` → ``π/4``), accepted only to near machine
    precision; raises ``ValueError`` when a float has no exact form."""
    from ._fex_finalize import _exact_float, _number_value, _rebuild

    if v is None or not _is_expr(v):
        if isinstance(v, float):
            c = _exact_float(v)
            if c is None:
                raise ValueError(f"constant {v!r}")
            return c.to_expr(pool)
        return v

    def f(node: Any, _kids: list) -> Any:
        nv = _number_value(node)
        if isinstance(nv, float):
            c = _exact_float(nv)
            if c is None:
                raise ValueError(f"constant {nv!r}")
            if notes is not None:
                notes.append(f"{nv!r} read as {c}")
            return c.to_expr(pool)
        return None

    return _rebuild(v, f)


def log_form_residual(v: Any, problem: Any, energy: Any) -> Any:
    """``−½(Δv + |∇v|²) + V − E`` as an expression in the coordinates, with
    the potential's float constants read as the exact constants they stand
    for."""
    mb = _mb_spec(problem)
    x = list(problem.x)
    grads = [_ak.diff(v, xi) for xi in x]
    grads = [getattr(g, "value", g) for g in grads]
    zero = problem.jet.pool.integer(0)
    lap: Any = zero
    g2: Any = zero
    for xi, g in zip(x, grads):
        h = _ak.diff(g, xi)
        lap = lap + getattr(h, "value", h)
        g2 = g2 + g * g
    return -(lap + g2) / 2 + exact_expr(mb["potential"], problem.jet.pool) - energy


def _flat_terms(e: Any) -> list[Any]:
    """The summands of ``e``: nested sums flattened, and a numeric factor
    times a sum distributed over it (``2·(a + b)`` → ``2a, 2b``)."""
    from ._fex_expr import _children, _number_value

    if not _is_expr(e):
        return [e]
    kind = e.node()[0]
    if kind == "add":
        out: list[Any] = []
        for c in _children(e):
            out.extend(_flat_terms(c))
        return out
    if kind == "mul":
        kids = _children(e)
        nums = [c for c in kids if _number_value(c) is not None]
        rest = [c for c in kids if _number_value(c) is None]
        if len(rest) == 1 and rest[0].node()[0] == "add":
            coef = nums[0] if nums else None
            for c in nums[1:]:
                coef = coef * c
            inner = _flat_terms(rest[0])
            return inner if coef is None else [coef * t for t in inner]
    return [e]


def _support(e: Any) -> frozenset:
    from ._fex_expr import _symbols_in

    return frozenset(_symbols_in(e)) if _is_expr(e) else frozenset()


# ---------------------------------------------------------------------------
# Distances under square roots: exact reduction modulo ρ² = Q
# ---------------------------------------------------------------------------
#
# A pair or radial leaf puts `√Q` (Q = |x_i − x_j|² or |x_m|²) into the
# residual, where the generic simplifier cannot use `(√Q)² = Q`. Here every
# `√Q` becomes a fresh symbol `ρ`, the group is put over one denominator, and
# numerator and denominator are reduced in `Q[x][ρ_1, …]/(ρ_k² − Q_k)`
# (multilinear in the ρ's). Each `ρ_k` is then cleared from the denominator
# with its conjugate `d₀ − d₁ρ_k` (so the new denominator `d₀² − d₁²Q_k` is a
# polynomial; it must not be the zero polynomial). The group is the constant
# `c` exactly when the reduced numerator is free of ρ and equals `c` times the
# denominator. Every step is an identity of functions (only `ρ_k² = Q_k` is
# used), so `c` is proved; anything else answers `None` (never a refutation).

_Poly = dict  # exponent tuple -> Fraction


def _padd(a: _Poly, b: _Poly, s: int = 1) -> _Poly:
    out = dict(a)
    for m, c in b.items():
        v = out.get(m, 0) + s * c
        if v:
            out[m] = v
        else:
            out.pop(m, None)
    return out


def _pmul(a: _Poly, b: _Poly) -> _Poly:
    out: _Poly = {}
    for ma, ca in a.items():
        for mb, cb in b.items():
            m = tuple(x + y for x, y in zip(ma, mb))
            v = out.get(m, 0) + ca * cb
            if v:
                out[m] = v
            else:
                out.pop(m, None)
    return out


def _preduce(p: _Poly, rho: list[tuple[int, _Poly]]) -> _Poly:
    """Reduce every ``ρ_k^e`` (``e ≥ 2``) to ``ρ_k^{e mod 2} Q_k^{⌊e/2⌋}``."""
    out: _Poly = {}
    work = list(p.items())
    while work:
        m, c = work.pop()
        hit = next(((i, q) for i, q in rho if m[i] >= 2), None)
        if hit is None:
            v = out.get(m, 0) + c
            if v:
                out[m] = v
            else:
                out.pop(m, None)
            continue
        i, q = hit
        base = list(m)
        base[i] -= 2
        for mq, cq in q.items():
            work.append((tuple(x + y for x, y in zip(base, mq)), c * cq))
    return out


def _poly_of(e: Any, index: dict) -> _Poly | None:
    """An expanded polynomial expression in the symbols of ``index`` as a
    sparse dict with exact coefficients (``None`` for anything else)."""
    from ._fex_expr import _children, _number_value

    n = len(index)
    terms = _children(e) if e.node()[0] == "add" else [e]
    out: _Poly = {}
    for t in terms:
        coef = Fraction(1)
        mono = [0] * n
        factors = _children(t) if t.node()[0] == "mul" else [t]
        for f in factors:
            nv = _number_value(f)
            if nv is not None:
                if not isinstance(nv, Fraction):
                    return None
                coef *= nv
                continue
            kind = f.node()[0]
            if kind == "symbol" and f in index:
                mono[index[f]] += 1
            elif kind == "pow":
                b, ex = _children(f)
                k = _number_value(ex)
                if (
                    b.node()[0] != "symbol"
                    or b not in index
                    or not isinstance(k, Fraction)
                    or k.denominator != 1
                    or k < 0
                ):
                    return None
                mono[index[b]] += int(k)
            else:
                return None
        m = tuple(mono)
        v = out.get(m, 0) + coef
        if v:
            out[m] = v
        else:
            out.pop(m, None)
    return out


def _radical_constant(g: Any, coords: list[Any], pool: Any) -> Fraction | None:
    """The constant value of ``g`` when it is proved constant by reduction
    modulo ``(√Q)² = Q`` (see above); otherwise ``None``."""
    from ._fex_expr import _children, _number_value, _rebuild

    atoms: dict[Any, Any] = {}

    from ._fex_expr import _symbols_in

    # fresh names: never one of g's own symbols
    taken = {str(sym) for sym in _symbols_in(g)}

    def atom(q: Any) -> Any:
        key = _ak.expand(q)
        if key not in atoms:
            k = len(atoms)
            name = f"__rho_sqrt_reduce_{k}"
            while name in taken:
                k += 1000
                name = f"__rho_sqrt_reduce_{k}"
            taken.add(name)
            atoms[key] = pool.symbol(name, "positive")
        return atoms[key]

    def f(node: Any, kids: list) -> Any:
        nd = node.node()
        if nd[0] == "func" and nd[1] == "sqrt" and len(kids) == 1:
            return atom(kids[0])
        if nd[0] == "pow" and len(kids) == 2:
            k = _number_value(kids[1])
            if isinstance(k, Fraction) and k.denominator == 2:
                return atom(kids[0]) ** int(2 * k)
        return None

    try:
        h = _rebuild(g, f)
        if not atoms:
            return None
        syms = list(coords) + list(atoms.values())
        index = {s: i for i, s in enumerate(syms)}
        rho = []
        for q, s in atoms.items():
            qp = _poly_of(q, index)
            if qp is None or any(m[len(coords) :] != (0,) * len(atoms) for m in qp):
                return None
            rho.append((index[s], qp))
        tog = _ak.together(h)
        num, den = [], []
        facs = _children(tog) if tog.node()[0] == "mul" else [tog]
        for fc in facs:
            if fc.node()[0] == "pow":
                b, ex = _children(fc)
                k = _number_value(ex)
                if isinstance(k, Fraction) and k.denominator == 1 and k < 0:
                    den.append(b ** int(-k))
                    continue
            num.append(fc)
        one = pool.integer(1)
        ne = one
        for x in num:
            ne = ne * x
        de = one
        for x in den:
            de = de * x
        n_p = _poly_of(_ak.expand(ne), index)
        d_p = _poly_of(_ak.expand(de), index)
        if n_p is None or d_p is None:
            return None
        n_p = _preduce(n_p, rho)
        d_p = _preduce(d_p, rho)
        for i, _q in rho:
            d0 = {m: c for m, c in d_p.items() if m[i] == 0}
            d1 = {m: c for m, c in d_p.items() if m[i] == 1}
            if not d1:
                continue
            conj = _padd(d0, d1, -1)
            n_p = _preduce(_pmul(n_p, conj), rho)
            d_p = _preduce(_pmul(d_p, conj), rho)
        if not d_p or any(any(m[len(coords) :]) for m in d_p):
            return None
        if any(any(m[len(coords) :]) for m in n_p):
            return None
        m0, c0 = next(iter(d_p.items()))
        c = n_p.get(m0, Fraction(0)) / c0
        if _padd(n_p, {m: c * v for m, v in d_p.items()}, -1):
            return None
        return c
    except Exception:
        return None


def _grouped_zero(
    terms: list[Any], pool: Any, want_constant: bool = False, coords: list[Any] | None = None
) -> tuple[Any, list[str]]:
    """Decide ``Σ terms ≡ 0`` by grouping the summands by the coordinates
    they involve, simplifying each group exactly, regrouping by the support
    of the simplified results until nothing changes, and summing the
    constant groups. ``True`` only when every group simplifies to a number
    and the numbers add up to 0 (each step is an exact rewrite; nothing is
    sampled). ``False`` when every group is a number but the sum is not 0.
    ``None`` otherwise (a group the simplifier could not reduce)."""
    from ._fex_expr import _number_value

    groups: dict[frozenset, list[Any]] = {}
    for t in terms:
        groups.setdefault(_support(t), []).append(t)
    for _round in range(8):
        new: dict[frozenset, list[Any]] = {}
        changed = False
        for key, ts in groups.items():
            s = ts[0]
            for t in ts[1:]:
                s = s + t
            r = _simp(s)
            k2 = _support(r)
            changed |= k2 != key or len(ts) > 1
            new.setdefault(k2, []).append(r)
        groups = new
        if not changed:
            break
    leftovers = [k for k in groups if k]
    const = pool.integer(0)
    for t in groups.get(frozenset(), []):
        const = const + t
    notes: list[str] = []
    if leftovers and coords is not None:
        # a group the simplifier could not reduce may still be a constant
        # once (√Q)² = Q is used for the distances under square roots
        still = []
        for k in leftovers:
            gs = groups[k][0]
            for t in groups[k][1:]:
                gs = gs + t
            c = _radical_constant(gs, coords, pool)
            if c is None:
                still.append(k)
            else:
                const = const + pool.rational(c.numerator, c.denominator)
        if len(still) < len(leftovers):
            notes.append(
                f"{len(leftovers) - len(still)} group(s) proved constant by reduction "
                "modulo (sqrt Q)^2 = Q"
            )
        leftovers = still
    cv = _number_value(_simp(const))
    if leftovers:
        notes.append(f"{len(leftovers)} non-constant groups left")
    if leftovers:
        return None, notes
    if want_constant:
        c = _simp(const)
        return (c if not _support(c) else None), notes
    if cv is None:
        return None, ["the constant part did not reduce to a number"]
    return cv == 0, notes


def _grouped_constant(
    terms: list[Any], pool: Any, coords: list[Any] | None = None
) -> tuple[Any, list[str]]:
    """``Σ terms`` as an exact constant when :func:`_grouped_zero`'s grouping
    reduces every group to a number (else ``None``)."""
    verdict, notes = _grouped_zero(terms, pool, want_constant=True, coords=coords)
    return verdict, notes


def verify_pooled(out: dict, problem: Any) -> dict:
    """Decide ``−½(Δv + |∇v|²) + V = E`` at the fitted ``N`` on the pooled
    representation, without expanding the ``N(N−1)/2`` pair terms.

    Applies when the skeleton is a ``+``/``−`` tree of pooled leaves (the
    form :func:`alkahest.fex.lift_many_body` lifts) and the potential is
    one-body plus pair. ``ψ`` and ``V`` are written with particle sums and
    products over a symbolic ``N`` (the weights are the exact constants
    fitted at this ``N``), and the symbolic-``N`` verifier
    (:func:`alkahest.experimental.verify_many_body`, ``E = 0``) returns
    ``Hψ/ψ`` in canonical body-sum form, an identity valid for every ``N``.
    That form is evaluated at ``N = n``: each particle sum whose summand
    simplifies to 0 at ``N = n`` vanishes, and the coordinate-free part is
    the energy. ``exactly_verified`` only when every summand vanishes (each
    step is exact; nothing is sampled); otherwise ``unverified`` (never a
    refutation: the caller falls back to the expanded check)."""
    t0 = time.perf_counter()
    mb = _mb_spec(problem)
    n = mb["n"]
    base = {"n": n, "method": "pooled_symbolic_n"}
    try:
        from . import experimental as akx
        from ._fex_many_body_lift import leaf_signature, symbolic_system

        sig, weights, scales = leaf_signature(out)
        pool = problem.jet.pool
        x, N = pool.symbol("x"), pool.symbol("N")
        psi, V = symbolic_system(
            sig,
            [w.to_expr(pool) for w in weights],
            problem,
            x,
            N,
            mb["D"],
            [c.to_expr(pool) if c is not None else None for c in scales],
        )
    except Exception as exc:
        return {**base, "status": "not_applicable", "verified": False, "note": str(exc)}
    try:
        ver = akx.verify_many_body(psi, V, pool.integer(0), x, N, dim=mb["D"], concrete=())
    except Exception as exc:
        return {
            **base,
            "status": "unverified",
            "verified": False,
            "note": f"symbolic-N verifier: {type(exc).__name__}: {exc}",
            "seconds": time.perf_counter() - t0,
        }
    res = ver.get("residual")
    energy, why = (None, "no residual") if res is None else _pooled_at(res, x, N, n, pool)
    ok = energy is not None
    return {
        **base,
        "status": "exactly_verified" if ok else "unverified",
        "verified": ok,
        "energy": energy,
        "note": why,
        "symbolic_conditions": ver.get("conditions"),
        "seconds": time.perf_counter() - t0,
    }


def _pooled_at(res: Any, x: Any, N: Any, n: int, pool: Any) -> tuple[Any, str]:
    """``(E, note)``: the constant value at ``N = n`` of a canonical body-sum
    expression whose particle sums all have summands that vanish at
    ``N = n``; ``(None, why)`` otherwise."""
    from ._fex_expr import _children, _number_value, _symbols_in

    at = {N: pool.integer(n)}

    def has_coords(e: Any) -> bool:
        return x in _symbols_in(e)

    def vanishes(e: Any) -> bool:
        nd = e.node()
        if nd[0] == "func" and nd[1] == "Sum":
            return vanishes(_children(e)[0])
        if nd[0] == "add":
            return all(vanishes(c) for c in _children(e))
        if nd[0] == "mul" and "Sum" in str(e):
            # c(N)·S with one particle sum S: zero when c(n) = 0 or S vanishes
            kids = _children(e)
            inner = [k for k in kids if has_coords(k)]
            if len(inner) != 1:
                return False
            coef = pool.integer(1)
            for k in kids:
                if k is not inner[0] and not has_coords(k):
                    coef = coef * k
            c = _simp(_ak.subs(coef, at))
            return (_is_expr(c) and _number_value(c) == 0) or vanishes(inner[0])
        if "Sum" in str(e):
            return False
        z = _simp(_ak.expand(_ak.subs(e, at)))
        return _is_expr(z) and _number_value(z) == 0

    const = pool.integer(0)
    terms = _children(res) if res.node()[0] == "add" else [res]
    for t in terms:
        if not has_coords(t):
            if "Sum" in str(t):
                return None, "a particle sum of a coordinate-free summand"
            const = const + t
        elif not vanishes(t):
            return None, f"a summand does not vanish at N = {n}"
    e = _simp(_ak.subs(const, at))
    if _symbols_in(e):
        return None, "the coordinate-free part is not a number"
    return e, f"every particle-sum summand vanishes at N = {n}"


def verify_log_form(v: Any, problem: Any, energy: Any = None, max_terms: int = 200_000) -> dict:
    """Decide ``−½(Δv + |∇v|²) + V − E ≡ 0`` exactly at the problem's ``N``.

    With ``energy=None`` the energy is derived: the check proves that
    ``−½(Δv + |∇v|²) + V`` is a constant and returns it as ``"energy"``
    (``status`` ``exactly_verified``: ``e^v`` is an eigenfunction with that
    eigenvalue).

    The residual is assembled summand by summand — ``∂ₖv`` and ``∂ₖ²v`` per
    summand of ``v``, ``|∇v|²`` as the products of those summands — and each
    piece is simplified on its own; the pieces are then grouped by the
    coordinates they involve and decided by :func:`_grouped_zero`. For pair
    and one-body ansätze the groups involve at most three particles, so the
    cost grows like ``N³`` instead of the size of one common denominator.
    A ``True`` is a proof at this ``N``; no sampling. Falls back to the zero
    test on the whole residual when grouping is undecided and it is small."""
    from ._fex_finalize import _decide_zero

    t0 = time.perf_counter()
    mb = _mb_spec(problem)
    pool = problem.jet.pool
    base = {"n": mb["n"], "max_terms": max_terms}
    try:
        V = exact_expr(mb["potential"], pool)
    except ValueError as exc:
        return {
            **base,
            "status": "unverified",
            "verified": False,
            "method": f"the potential has no exact form: {exc}",
            "seconds": time.perf_counter() - t0,
        }
    x = list(problem.x)
    vt = [_simp(t) for t in _flat_terms(v)]
    pieces: list[Any] = []
    half = pool.rational(-1, 2)
    n_pieces = 0
    for xk in x:
        gk = []
        for t in vt:
            if xk not in _support(t):
                continue
            g = _simp(getattr(_ak.diff(t, xk), "value", _ak.diff(t, xk)))
            if _number_value_or_none(g) == 0:
                continue
            gk.append(g)
            h = _simp(getattr(_ak.diff(g, xk), "value", _ak.diff(g, xk)))
            pieces.append(half * h)
        for a in range(len(gk)):
            pieces.append(_simp(half * gk[a] * gk[a]))
            for b in range(a + 1, len(gk)):
                pieces.append(_simp(-(gk[a] * gk[b])))
        n_pieces = len(pieces)
        if n_pieces > max_terms:
            return {
                **base,
                "status": "not_attempted",
                "verified": False,
                "method": f"term cap: more than {max_terms} pieces",
                "seconds": time.perf_counter() - t0,
            }
    pieces.extend(_flat_terms(V))
    # Expand each piece into monomial-like summands, so that cancellations
    # between pieces with different particle supports (x_j·x_l from
    # (x_k − x_j)(x_k − x_l) against the same monomial from a pair term) meet
    # in one group.
    flat: list[Any] = []
    for pc in pieces:
        try:
            flat.extend(_flat_terms(_ak.expand(pc)))
        except Exception:
            flat.append(pc)
    pieces = flat
    derived = None
    if energy is None:
        const, notes = _grouped_constant(pieces, pool, x)
        if const is not None:
            derived = const
            energy = const
        verdict = True if const is not None else None
    else:
        pieces.append(-energy)
        verdict, notes = _grouped_zero(pieces, pool, coords=x)
    method = "grouped_by_support"
    if verdict is None and mb["n"] <= 4 and energy is not None:
        try:
            verdict = _decide_zero(log_form_residual(v, problem, energy))
            method = "zero_test"
        except Exception:
            pass
    status = {True: "exactly_verified", False: "refuted", None: "unverified"}[verdict]
    return {
        **base,
        "status": status,
        "verified": verdict is True,
        "method": method,
        "pieces": len(pieces),
        "notes": notes,
        "energy": derived if derived is not None else (energy if verdict else None),
        "seconds": time.perf_counter() - t0,
    }


def _number_value_or_none(e: Any) -> Any:
    from ._fex_expr import _number_value

    return _number_value(e) if _is_expr(e) else e


# ---------------------------------------------------------------------------
# choosing the physical solution
# ---------------------------------------------------------------------------


def physical_check(evaluator: Any, e: Any, theta: Any, points: Any = None) -> dict:
    """Whether ``ψ = e^v`` looks like a bound state: ``v`` falls when every
    particle is pushed outwards (``x → 30x → 300x``) or all are translated
    together (``x_m + 30u``, ``x_m + 300u``), and does not grow when two
    particles are brought together (``r_12 = 10⁻², 10⁻⁴, 10⁻⁶``) like a
    negative power of ``r``.

    The log-form equation is also solved by growing and singular functions
    (Calogero–Moser with ``λ → 1 − λ``, the sign-flipped modes of coupled
    oscillators), all with zero residual. This check only *selects* among
    exact solutions; it is a heuristic on sample points, not a proof of
    normalisability.

    A skeleton whose only non-constant leaves are ``Ps[logsin]`` (the
    Sutherland factor ``Σ log|sin(c r_ij)|``) is periodic in every
    coordinate: a state on a ring, which does not decay, so only the
    coincidence test applies to it."""
    tpl = evaluator.template
    n, dd = tpl.particles
    pts = evaluator.points if points is None else np.asarray(points, dtype=np.float64)
    pts = pts[:32].reshape(-1, tpl.dim)
    v0 = evaluator.jets(e, theta, pts)[0]
    if _periodic_skeleton(tpl, e):
        regular = bool(np.all(np.isfinite(v0)))
        if regular and n > 1:
            regular = _coincidence_regular(evaluator, e, theta, pts, n, dd)
        return {"physical": regular, "decays": None, "regular": regular, "periodic": True}
    # Outwards along the sample points, and the collective translation of
    # every particle (x_m → x_m + t·u): a growing centre-of-mass mode is
    # invisible along generic directions.
    shift = np.zeros(tpl.dim)
    shift[0::dd] = 1.0
    decays = True
    for far1, far2 in ((30.0 * pts, 300.0 * pts), (pts + 30.0 * shift, pts + 300.0 * shift)):
        v1 = evaluator.jets(e, theta, far1)[0]
        v2 = evaluator.jets(e, theta, far2)[0]
        decays &= bool(
            np.all(np.isfinite(v1))
            and np.all(np.isfinite(v2))
            and np.all(v2 < v1)
            and np.all(v1 < v0)
        )
    regular = _coincidence_regular(evaluator, e, theta, pts, n, dd) if n > 1 else True
    return {"physical": decays and regular, "decays": decays, "regular": regular}


def _coincidence_regular(evaluator: Any, e: Any, theta: Any, pts: Any, n: int, dd: int) -> bool:
    series = []
    for eps in (1e-2, 1e-4, 1e-6):
        q = pts.reshape(-1, n, dd).copy()
        unit = np.zeros(dd)
        unit[0] = 1.0
        q[:, 1, :] = q[:, 0, :] + eps * unit
        series.append(evaluator.jets(e, theta, q.reshape(len(pts), -1))[0])
    s = np.array(series)
    # Growing without bound towards the coincidence (log ψ rising by a
    # similar amount per factor 100 in r, as for r^{-α}) is singular; a
    # smooth or vanishing ψ changes ever less, or falls.
    d1, d2 = s[1] - s[0], s[2] - s[1]
    grows = (d2 > 1e-6) & (d2 >= 0.5 * np.abs(d1))
    return bool(np.all(np.isfinite(s)) and not np.any(grows))


def _periodic_skeleton(template: Any, e: Any) -> bool:
    """Every leaf of ``e`` is constant or ``Ps[logsin]``, and one is not
    constant."""
    kinds = template.leaf_kinds
    periodic = False
    for slot, kind in enumerate(template.slot_kinds):
        if kind != "leaf":
            continue
        name = template.unary[int(e[slot])]
        if name == "0":
            continue
        if kinds[slot] != "Ps" or name != "logsin":
            return False
        periodic = True
    return periodic


def select_physical(
    evaluator: Any,
    e: Any,
    theta: Any,
    *,
    target_loss: float = 1e-20,
    restarts: int = 16,
    rng: Any = None,
) -> dict:
    """Refit skeleton ``e`` from sign-flipped and random starts, collect the
    exact solutions (loss ``≤ target_loss``), and return the physical one
    (:func:`physical_check`) of lowest energy: ``{"theta", "loss", "energy",
    "physical", "solutions"}`` (``physical`` False when none passes; then
    the lowest-loss solution is returned)."""
    rng = rng if rng is not None else np.random.default_rng(0)
    tpl = evaluator.template
    th = np.asarray(theta, dtype=np.float64)
    starts = [th.copy()]
    weights = [tpl.param_offsets[s] for s, k in enumerate(tpl.slot_kinds) if k != "binary"]
    weights = weights[:4]
    for mask in range(1, 2 ** len(weights)):
        t2 = th.copy()
        for b, k in enumerate(weights):
            if mask >> b & 1:
                t2[k] = -t2[k]
        starts.append(t2)
    starts.extend(tpl.init_params(restarts, rng, scale=0.5))
    es = np.tile(np.asarray(e, dtype=np.int64), (len(starts), 1))
    fits = evaluator.fit(es, np.array(starts), method="lm", max_iter=200)
    sols: list[dict] = []
    for f in fits:
        if not f.loss <= target_loss:
            continue
        en = many_body_energy(evaluator, e, f.theta)["energy"]
        # Parameters the loss does not see (the additive constant of v)
        # differ between fits of the same solution: compare energies.
        if any(abs(en - s["energy"]) <= 1e-8 * max(1.0, abs(en)) for s in sols):
            continue
        chk = physical_check(evaluator, e, f.theta)
        sols.append({"theta": f.theta, "loss": f.loss, "energy": en, **chk})
    phys = [s for s in sols if s["physical"]]
    if phys:
        best = min(phys, key=lambda s: s["energy"])
    elif sols:
        best = min(sols, key=lambda s: s["loss"])
    else:
        return {
            "theta": th,
            "loss": float(evaluator.loss(e, th)),
            "energy": math.nan,
            "physical": False,
            "solutions": [],
        }
    return {
        "theta": best["theta"],
        "loss": best["loss"],
        "energy": best["energy"],
        "physical": best["physical"],
        "solutions": [
            {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in s.items()}
            for s in sols
        ],
    }


def default_target_loss(problem: Any, points: Any) -> float:
    """``max(10⁻²⁰, (3·10⁻¹⁴·⟨|V|⟩)²)`` with ``⟨|V|⟩`` the mean absolute
    potential on ``points``. An exact solution's centred loss is round-off,
    ``(1…5·10⁻¹⁵·⟨|V|⟩)²`` for Calogero–Moser at N = 10…120 (so about 45×
    below this tolerance), while the floor keeps small problems at the
    previous absolute 10⁻²⁰. Only *selects* candidates: exactness is
    decided by :func:`finalize_many_body`."""
    try:
        pts = np.asarray(points, dtype=np.float64)
        vals = _potential_values(problem, pts.reshape(pts.shape[0], -1))
        scale = float(np.mean(np.abs(vals[np.isfinite(vals)])))
    except Exception:
        return 1e-20
    if not math.isfinite(scale):
        return 1e-20
    return max(1e-20, (3e-14 * scale) ** 2)


def solve_many_body(
    template: Any,
    problem: Any,
    points: Any,
    *,
    target_loss: float | None = None,
    max_param: float = 1e4,
    exhaustive_limit: int = 20_000,
    rng: Any = None,
    **search_kw: Any,
) -> Any:
    """:func:`alkahest.fex.search` on a many-body problem, then
    :func:`select_physical` on the best skeleton. Returns the
    :class:`~alkahest.fex.SearchResult` with ``theta`` / ``loss`` replaced by
    the physical solution and ``attempts`` holding the selection record.

    ``target_loss`` (the loss below which a fit counts as exact) defaults to
    :func:`default_target_loss`, relative to the potential's scale on the
    points: the round-off floor of the centred loss grows with the energy
    scale (about ``N⁴`` for pair potentials), and an absolute tolerance
    would admit the lower-energy singular branches while rejecting the
    physical one.

    Candidates with a parameter above ``max_param`` are not accepted as
    exact: with parameters of order 10¹⁵ the centred loss can cancel to 0 in
    floating point. If the search found nothing else, every canonical
    skeleton is fitted (templates with at most ``exhaustive_limit``
    skeletons)."""
    from . import fex as _fex

    rng = rng if rng is not None else np.random.default_rng(0)
    t0 = time.perf_counter()
    if target_loss is None and points is not None:
        target_loss = default_target_loss(problem, points)
    elif target_loss is None:
        target_loss = 1e-20
    res = _fex.search(template, problem, points, target_loss=target_loss, rng=rng, **search_kw)
    # A candidate with enormous parameters can reach a "zero" centred loss
    # by cancellation in floating point (e.g. a constant times 10¹⁵): take
    # the best candidate whose parameters stay below max_param.
    cands = [res, *sorted(res.pool or [], key=lambda f: f.loss)]
    ok = [c for c in cands if c.loss <= target_loss and np.max(np.abs(c.theta)) <= max_param]
    if not ok and template.n_skeletons <= exhaustive_limit:
        # The search stopped on such a candidate: score every canonical
        # skeleton of the (small) template instead.
        ev = _fex.Evaluator(template, problem, points)
        sks = [sk for _key, sk in template.canonical_skeletons(exhaustive_limit)]
        es = np.repeat(np.asarray(sks, dtype=np.int64), 4, axis=0)
        fits = ev.fit(es, template.init_params(len(es), rng), method="lm", max_iter=100)
        ok = sorted(
            (f for f in fits if f.loss <= target_loss and np.max(np.abs(f.theta)) <= max_param),
            key=lambda f: f.loss,
        )
    if ok:
        best = ok[0]
        ev = _fex.Evaluator(template, problem, points)
        sel = select_physical(ev, best.e, best.theta, target_loss=target_loss, rng=rng)
        res.e = [int(v) for v in best.e]
        res.theta = np.asarray(sel["theta"])
        res.loss = float(sel["loss"])
        res.attempts = [{"selection": sel, "target_loss": target_loss}]
    elif res.loss <= target_loss:
        res.loss = float("inf")
        res.attempts = [{"selection": None, "note": f"every exact candidate has |θ| > {max_param}"}]
    res.seconds = time.perf_counter() - t0
    res.template = template
    res.points = np.asarray(points, dtype=np.float64)
    return res
