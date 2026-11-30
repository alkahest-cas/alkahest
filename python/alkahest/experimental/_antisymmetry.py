"""Fermionic antisymmetry and permutation symmetry as exact, checkable
structure (experimental; Rust core ``alkahest_core::many_body``).

* :func:`exchange_symmetry` — is ``ψ(r_1, …, r_N)`` symmetric / antisymmetric
  under particle exchange (optionally within spin blocks)?  Each claim is
  ``"proved"`` (an exact identity), ``"refuted"`` (an exact rational point
  where a rigorous enclosure of ``ψ(τx) ∓ ψ(x)`` excludes zero) or
  ``"undecided"``.  Never a guess.
* :func:`exchange_symmetry_symbolic` — the same claims for **every** ``N``,
  proved structurally for one-body sums / products, pair sums / products
  (the Vandermonde ``∏_{i<j}(x_i − x_j)`` is antisymmetric) and
  :func:`SlaterDet`; refuted by a counterexample at ``N = 2, 3, 4``.
* :class:`SlaterDeterminant` — ``det[φ_a(r_b)]`` with closed forms
  (Vandermonde; polynomial × common factor), the log-determinant derivatives
  ``tr(A⁻¹ ∂A)`` and ``Δ det / det``, and :meth:`~SlaterDeterminant.verify_eigenstate`.
* :class:`SlaterJastrow` — ``det↑ · det↓ · exp(U)``: spin-resolved exchange
  check and the exact local energy.
* :func:`verify_eigenstate` — ``Hψ = Eψ`` for ``ψ = P·exp(Q)`` decided as a
  polynomial identity (proved for every value of any parameter).
* :class:`SlaterJastrowEvaluator` — float64 ``ψ``, ``∇ψ/ψ`` and ``Δψ/ψ`` at a
  batch of points (LU + inverse), for variational Monte Carlo.  Statistical
  input only: a float is never a certificate.

Refusals raise :class:`ManyBodyError` (``E-MB-100`` … ``E-MB-106``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

import alkahest as _ak
from alkahest import alkahest as _native

ManyBodyError = _native.ManyBodyError

__all__ = [
    "ClaimResult",
    "EigenCheck",
    "ExchangeReport",
    "IndexedProduct",
    "ManyBodyError",
    "SlaterDet",
    "SlaterDeterminant",
    "SlaterJastrow",
    "SlaterJastrowEvaluator",
    "SlaterJastrowValues",
    "exchange_symmetry",
    "exchange_symmetry_symbolic",
    "verify_eigenstate",
]


def _pool_of(*objs):
    for o in objs:
        if isinstance(o, _ak.Expr):
            return o._pool
    return None


def _as_expr(v, pool):
    if isinstance(v, _ak.Expr):
        return v
    if pool is None:
        raise TypeError(f"cannot tell which ExprPool {v!r} belongs to: pass at least one Expr")
    if isinstance(v, bool):
        raise TypeError("a bool is not an expression")
    if isinstance(v, int):
        return pool.integer(v)
    if isinstance(v, Fraction):
        return pool.rational(v.numerator, v.denominator)
    raise TypeError(f"expected an Expr, an int or a Fraction, got {type(v).__name__}")


def _particles(particles):
    out = []
    for p in particles:
        out.append([p] if isinstance(p, _ak.Expr) else list(p))
    return out


@dataclass(frozen=True)
class ClaimResult:
    """One exchange claim: ``status`` is ``"proved"``, ``"refuted"`` or
    ``"undecided"``; a refutation carries ``witness`` — a dict with
    ``swap`` (0-based particle pair), ``point`` (``[(symbol, Fraction)]``),
    ``n_particles``, and ``(mid, rad)`` enclosures ``psi``, ``psi_swapped``
    and ``defect`` (``ψ(τx) ∓ ψ(x)``, which excludes zero)."""

    status: str
    witness: dict | None = None

    @property
    def proved(self) -> bool:
        return self.status == "proved"

    @property
    def refuted(self) -> bool:
        return self.status == "refuted"

    def __bool__(self) -> bool:  # truthiness = proved; undecided is falsy
        return self.proved


@dataclass(frozen=True)
class ExchangeReport:
    """Result of :func:`exchange_symmetry` / :func:`exchange_symmetry_symbolic`.

    ``swaps`` lists the generating transpositions checked as
    ``((i, j), sign, method)`` with ``sign`` in ``+ - 0 neither unknown``;
    ``lemmas`` is the structural argument of a symbolic-``N`` proof."""

    symmetric: ClaimResult
    antisymmetric: ClaimResult
    swaps: list = field(default_factory=list)
    lemmas: list = field(default_factory=list)

    @property
    def kind(self) -> str:
        """``"symmetric"``, ``"antisymmetric"``, ``"zero"`` (both: ``ψ ≡ 0``),
        ``"trivial"`` (both, vacuously: no exchange to check),
        ``"neither"`` (both refuted) or ``"undecided"``."""
        s, a = self.symmetric.status, self.antisymmetric.status
        if s == "proved" and a == "proved":
            # No exchange to check (blocks of one particle), or ψ ≡ 0.
            return "trivial" if not self.swaps else "zero"
        if s == "proved":
            return "symmetric"
        if a == "proved":
            return "antisymmetric"
        if s == "refuted" and a == "refuted":
            return "neither"
        return "undecided"


def _report(d) -> ExchangeReport:
    return ExchangeReport(
        symmetric=ClaimResult(d["symmetric"]["status"], d["symmetric"]["witness"]),
        antisymmetric=ClaimResult(d["antisymmetric"]["status"], d["antisymmetric"]["witness"]),
        swaps=list(d["swaps"]),
        lemmas=list(d["lemmas"]),
    )


def exchange_symmetry(psi, particles, blocks=None) -> ExchangeReport:
    """Decide exchange symmetry of ``psi`` at concrete ``N``, exactly.

    ``particles`` is a list with one entry per particle: a coordinate symbol
    (1D) or a list of ``D`` symbols.  ``blocks`` (a partition of the particle
    indices, e.g. ``[[0, 1], [2]]`` for ``(N↑, N↓) = (2, 1)``) restricts the
    exchanges to within each block — the fermionic requirement for a
    spin-resolved wavefunction.

    Proofs check the adjacent transpositions (they generate ``S_N``) by
    structural sign rules, exact polynomial identities and the sound zero
    test; refutations carry an exact rational witness.
    """
    blocks = None if blocks is None else [list(map(int, b)) for b in blocks]
    return _report(_native._mb_check_exchange(psi, _particles(particles), blocks))


def exchange_symmetry_symbolic(psi, bases, n, dim=None) -> ExchangeReport:
    """Decide exchange symmetry of a symbolic-``N`` expression for every
    ``N``: particle ``i`` is ``(Indexed(b, i) for b in bases)``, ``i = 1..n``,
    or with ``dim=D`` the three-argument form ``(Indexed(b, i, c) for c in
    1..D)``.

    Recognised forms: ``Sum`` / :func:`IndexedProduct` over ``i = 1..n`` of
    a one-body body; pair forms ``Sum(Sum(g, j, i + 1, n), i, 1, n)`` and the
    product analogue with ``g`` (anti)symmetric in the two particles (checked
    exactly); :func:`SlaterDet`; and products, powers, ``abs`` and functions
    of these.  An unproved claim is tried at ``N = 2, 3, 4`` and refuted by a
    counterexample there, or left ``"undecided"``.
    """
    if isinstance(bases, _ak.Expr):
        bases = [bases]
    return _report(
        _native._mb_check_exchange_symbolic(psi, list(bases), n, None if dim is None else int(dim))
    )


def IndexedProduct(body, k, lo, hi):
    """``∏_{k=lo}^{hi} body`` — the product binder, the twin of
    :func:`alkahest.experimental.Sum` (the same ``Product`` node as the
    pair-sum layer's ``Prod``).  ``IndexedProduct(IndexedProduct(x[i] - x[j],
    j, i + 1, N), i, 1, N)`` is the Vandermonde product."""
    pool = _pool_of(k, body, lo, hi)
    return _native._mb_product(_as_expr(body, pool), k, _as_expr(lo, pool), _as_expr(hi, pool))


def SlaterDet(body, a, i, n):
    """``det[body]_{a, i = 1..n}`` for symbolic ``n``: rows indexed by the
    orbital index ``a``, columns by the particle index ``i`` (``body`` uses
    ``Indexed(x, i)`` for the particle's coordinates).  Antisymmetric for
    every ``n`` (:func:`exchange_symmetry_symbolic`)."""
    pool = _pool_of(body, a, i, n)
    return _native._mb_slater_det_node(_as_expr(body, pool), a, i, _as_expr(n, pool))


@dataclass(frozen=True)
class EigenCheck:
    """Result of an exact eigenstate check: ``status`` is ``"proved"`` or
    ``"refuted"``; ``residual`` is ``(Hψ − Eψ)·e^{−Q}`` (a polynomial, ``0``
    when proved); a refutation gives ``witness`` (``[(symbol, Fraction)]``)
    and the exact non-zero ``witness_value``."""

    status: str
    residual: Any
    witness: list | None = None
    witness_value: Any = None

    @property
    def proved(self) -> bool:
        return self.status == "proved"

    def __bool__(self) -> bool:
        return self.proved


def _eigen(d) -> EigenCheck:
    return EigenCheck(d["status"], d["residual"], d["witness"], d["witness_value"])


def verify_eigenstate(psi, coords, potential, energy) -> EigenCheck:
    """Decide ``−½ Σ_c ∂²ψ/∂c² + V ψ = E ψ`` exactly, for ``ψ`` a product of
    polynomial factors and ``exp(polynomial)`` factors, with ``V`` and ``E``
    polynomials.  Other symbols (``ω``) are parameters: a proof holds for
    every value of them.  Raises :class:`ManyBodyError` ``E-MB-106`` for any
    other form."""
    pool = _pool_of(psi, *coords)
    return _eigen(
        _native._mb_verify_eigenstate(
            psi, list(coords), _as_expr(potential, pool), _as_expr(energy, pool)
        )
    )


class SlaterDeterminant:
    """``det[φ_a(r_b)]_{a,b=1..N}``: ``orbitals`` are expressions in
    ``orbital_vars`` (``D`` symbols), ``particles`` one coordinate symbol (1D)
    or ``D`` symbols per particle.  ``A_{ab} = φ_a(r_b)``: rows are orbitals,
    columns are particles.
    """

    __slots__ = ("_inner", "_pool")

    def __init__(self, orbitals, orbital_vars, particles):
        if isinstance(orbital_vars, _ak.Expr):
            orbital_vars = [orbital_vars]
        orbital_vars = list(orbital_vars)
        self._pool = orbital_vars[0]._pool if orbital_vars else None
        orbitals = [_as_expr(o, self._pool) for o in orbitals]
        self._inner = _native._SlaterDeterminant(orbitals, orbital_vars, _particles(particles))

    @property
    def n(self) -> int:
        return self._inner.n

    @property
    def dim(self) -> int:
        return self._inner.dim

    @property
    def particles(self):
        return self._inner.particles()

    def matrix(self):
        """The entries ``φ_a(r_b)`` as a list of rows."""
        return self._inner.matrix()

    def expand(self):
        """The determinant: the closed form when one applies, otherwise the
        cofactor expansion."""
        return self._inner.expand()

    def closed_form(self) -> dict:
        """``{kind, coefficient, polynomial, prefactor, value}`` with ``value
        = coefficient · polynomial · prefactor``: ``kind`` is
        ``"vandermonde"`` (1D, polynomial parts of degrees ``0..N-1``;
        ``polynomial = ∏_{i<j}(x_j − x_i)``) or
        ``"polynomial_times_common_factor"`` (``det[p_a(r_b)] · ∏_b g(r_b)``).
        Raises ``E-MB-102`` when the orbitals are not polynomials times one
        common factor."""
        return dict(self._inner.closed_form())

    def grad_log(self, b: int, k: int = 0):
        """``∂ log det / ∂ r_{b,k} = tr(A⁻¹ ∂_{b,k} A)``, exactly."""
        return self._inner.grad_log(int(b), int(k))

    def laplacian_ratio(self, b: int):
        """``Δ_b det / det = Σ_a (A⁻¹)_{ba} Δφ_a(r_b)``, exactly."""
        return self._inner.laplacian_ratio(int(b))

    def verify_eigenstate(self, potential, energy) -> EigenCheck:
        """Exact check of ``H det = E det`` for ``H = −½Δ + V`` through the
        closed form (orbitals: polynomials × one common ``exp(polynomial)``)."""
        return _eigen(
            self._inner.verify_eigenstate(
                _as_expr(potential, self._pool), _as_expr(energy, self._pool)
            )
        )

    def __repr__(self) -> str:
        return f"SlaterDeterminant(N={self.n}, D={self.dim})"


class SlaterJastrow:
    """``ψ = det↑ · det↓ · exp(U)``; particles are ordered up, then down.

    ``up`` / ``down`` are :class:`SlaterDeterminant` (or ``None``);
    ``jastrow_exponent`` is ``U`` (an expression in all coordinates; ``0``
    for none)."""

    __slots__ = ("down", "jastrow_exponent", "up")

    def __init__(self, up, down, jastrow_exponent=0):
        self.up = up
        self.down = down
        pool = (up or down)._pool
        self.jastrow_exponent = _as_expr(jastrow_exponent, pool)

    def _call(self, potential=None):
        return _native._mb_slater_jastrow(
            None if self.up is None else self.up._inner,
            None if self.down is None else self.down._inner,
            self.jastrow_exponent,
            potential,
        )

    @property
    def value(self):
        """``det↑ · det↓ · exp(U)`` as an expression."""
        return self._call()["value"]

    @property
    def blocks(self):
        return self._call()["blocks"]

    def exchange(self) -> ExchangeReport:
        """Spin-resolved exchange check (antisymmetric within each block is
        the fermionic requirement)."""
        return _report(self._call()["exchange"])

    def local_energy(self, potential):
        """The exact ``E_L = Hψ/ψ`` for ``H = −½Σ_i Δ_i + V`` from the
        log-determinant identities ``Δ_iψ/ψ = Δ_i D/D + 2∇_i log D·∇_i U +
        Δ_i U + |∇_i U|²``."""
        pool = self.jastrow_exponent._pool
        return self._call(_as_expr(potential, pool))["local_energy"]


@dataclass(frozen=True)
class SlaterJastrowValues:
    """Float64 values at a batch of ``B`` points: ``sign`` and ``log_abs``
    (shape ``(B,)``; ``psi = sign·exp(log_abs)``), ``grad_log`` = ``∇ψ/ψ``
    (``(B, N, D)``) and ``lap_over_psi`` = ``Δψ/ψ`` (``(B,)``).  A point on a
    node has ``sign = 0``, ``log_abs = -inf`` and NaN derivatives."""

    sign: Any
    log_abs: Any
    grad_log: Any
    lap_over_psi: Any

    @property
    def psi(self):
        import numpy as np

        return self.sign * np.exp(self.log_abs)

    def local_energy(self, potential):
        """``E_L = −½ Δψ/ψ + V`` given ``V`` at the same points (shape ``(B,)``)."""
        return -0.5 * self.lap_over_psi + potential


class SlaterJastrowEvaluator:
    """Compiled float64 evaluator of ``ψ = det[φ↑_a(r_b)] · det[φ↓_a(r_b)] ·
    exp(Σ_{i<j} u_{σ_iσ_j}(r_ij))`` for VMC.

    ``orbitals_up`` / ``orbitals_down`` are expressions in ``orbital_vars``
    (``D`` symbols; one orbital per particle of that spin).  ``pair_same`` /
    ``pair_opp`` are Jastrow pair functions ``u(r)`` of the distance variable
    ``r`` for equal / opposite spins (either may be omitted).  Orbital
    gradients and Laplacians and ``u′, u″`` are derived symbolically once.
    Per point: one LU factorisation and inverse per spin block (``O(N³)``),
    ``O(N²)`` for the Jastrow part.  Needs NumPy.
    """

    __slots__ = ("_inner",)

    def __init__(
        self,
        orbitals_up,
        orbitals_down=(),
        orbital_vars=None,
        *,
        pair_same=None,
        pair_opp=None,
        r=None,
    ):
        if orbital_vars is None:
            raise TypeError("orbital_vars is required")
        if isinstance(orbital_vars, _ak.Expr):
            orbital_vars = [orbital_vars]
        self._inner = _native._SlaterJastrowEvaluator(
            list(orbitals_up), list(orbitals_down), list(orbital_vars), pair_same, pair_opp, r
        )

    @property
    def n_particles(self) -> int:
        return self._inner.n_particles

    @property
    def dim(self) -> int:
        return self._inner.dim

    @property
    def spins(self):
        return self._inner.spins

    def evaluate(self, points) -> SlaterJastrowValues:
        """Evaluate at ``points`` of shape ``(B, N, D)`` (or ``(N, D)`` for a
        single point); returns :class:`SlaterJastrowValues`."""
        import numpy as np

        x = np.ascontiguousarray(points, dtype="<f8")
        n, d = self.n_particles, self.dim
        single = x.ndim == 2
        if single:
            x = x[None]
        if x.ndim != 3 or x.shape[1:] != (n, d):
            raise ValueError(f"points must have shape (B, {n}, {d}); got {np.shape(points)}")
        b = x.shape[0]
        sg, la, gr, lp = self._inner.evaluate(x.tobytes())
        out = SlaterJastrowValues(
            sign=np.frombuffer(sg, dtype="<f8").copy(),
            log_abs=np.frombuffer(la, dtype="<f8").copy(),
            grad_log=np.frombuffer(gr, dtype="<f8").copy().reshape(b, n, d),
            lap_over_psi=np.frombuffer(lp, dtype="<f8").copy(),
        )
        if single:
            out = SlaterJastrowValues(
                out.sign[0], out.log_abs[0], out.grad_log[0], out.lap_over_psi[0]
            )
        return out

    def __repr__(self) -> str:
        nu, nd = self.spins
        return f"SlaterJastrowEvaluator(N↑={nu}, N↓={nd}, D={self.dim})"
