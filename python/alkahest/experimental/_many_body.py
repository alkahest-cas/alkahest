"""Many-body sums over a symbolic particle number ``N``: pair sums, Jastrow
products, their calculus, and proofs of ``Hψ = Eψ`` **for every** ``N``.

Particles are indexed symbols — ``Indexed(x, i)`` for one coordinate per
particle, ``Indexed(x, i, c)`` (``c = 1 … D``) for ``D``-dimensional ones
(:func:`particle`).  Sums are the :func:`~alkahest.experimental.Sum` head,
products the reserved head :func:`Prod` (``Product(body, k, lo, hi)``, a
binder like ``Sum``), and an unordered pair sum is a nested sum with a
dependent bound::

    pair_sum(φ, i, j, N)       Σ_{1≤i<j≤N} φ  = Sum(Sum(φ, j, i + 1, N), i, 1, N)
    pair_product(J, i, j, N)   ∏_{1≤i<j≤N} J

Every function below converts its input to a *body form* — sums over ordered
tuples of distinct particle labels — on which differentiation by ``x_m`` for a
symbolic ``m`` (the Kronecker-delta collapse), products of sums (the source of
three-body terms), relabelling and symmetrisation of dummy indices are exact.
An identity is **proved for all N** only when every symmetrised summand is
proved identically zero; a non-zero normal form is never reported as a
refutation.  :func:`verify_many_body_concrete` is the independent exact check
at one ``N``, and the only source of refutations.

Wavefunctions are handled through ``U = log ψ``; ``log |u|`` and ``log u``
have the same derivatives wherever ``u ≠ 0``, so results hold away from
coincident points — on each ordered sector ``x_1 < … < x_N`` in one
dimension.  Refusals raise :class:`PairSumError` (``E-MB-001 … E-MB-049``).
"""

from __future__ import annotations

import alkahest as _ak
from alkahest import alkahest as _native
from alkahest.experimental._pde import IndexedBase, _as_expr, _pool_of

PairSumError = _native.PairSumError

__all__ = [
    "PairSumError",
    "ParticleSystem",
    "Prod",
    "expand_finite",
    "local_laplacian",
    "many_body_diff",
    "many_body_is_zero",
    "many_body_laplacian",
    "many_body_simplify",
    "pair_product",
    "pair_sum",
    "particle",
    "verify_many_body",
    "verify_many_body_concrete",
]


def _base(x):
    return x.symbol if isinstance(x, IndexedBase) else x


def Prod(body, k, lo, hi):
    """``∏_{k=lo}^{hi} body`` — the reserved ``Product`` head, a binder like
    :func:`~alkahest.experimental.Sum` (``subs`` does not reach the bound
    ``k``).  Raises :class:`PairSumError` ``E-MB-002`` when malformed."""
    pool = _pool_of(k, body, lo, hi)
    return _native._mb_product(_as_expr(body, pool), k, _as_expr(lo, pool), _as_expr(hi, pool))


def particle(x, i, c=None):
    """The coordinate of particle ``i``: ``Indexed(x, i)``, or
    ``Indexed(x, i, c)`` (component ``c = 1 … D``) when ``c`` is given."""
    x = _base(x)
    pool = x._pool
    if c is None:
        return _native._mb_particle(x, _as_expr(i, pool))
    return _native._mb_particle(x, _as_expr(i, pool), _as_expr(c, pool))


def pair_sum(body, i, j, n, lo=1):
    """``Σ_{lo≤i<j≤n} body`` as ``Sum(Sum(body, j, i + 1, n), i, lo, n)``."""
    pool = _pool_of(i, j, body, n)
    return _native._mb_pair(
        _as_expr(body, pool), i, j, _as_expr(lo, pool), _as_expr(n, pool), False
    )


def pair_product(body, i, j, n, lo=1):
    """``∏_{lo≤i<j≤n} body`` — a Jastrow factor, e.g.
    ``pair_product(abs(x[i] - x[j])**lam, i, j, N)``."""
    pool = _pool_of(i, j, body, n)
    return _native._mb_pair(_as_expr(body, pool), i, j, _as_expr(lo, pool), _as_expr(n, pool), True)


def expand_finite(expr):
    """``expr`` with every ``Sum`` / ``Product`` whose bounds evaluate to
    integers expanded (outer first, so dependent bounds expand too) — e.g.
    after substituting ``N = 4``."""
    return _native._mb_expand_finite(expr)


class ParticleSystem:
    """``N`` particles with ``dim`` coordinates each on the base ``x`` — a
    convenience bundle for the functions of this module::

        S = ParticleSystem(x, N, dim=3)
        S.coord(i, 2)            # Indexed(x, i, 2)
        S.laplacian(expr)        # many_body_laplacian(expr, x, N, dim=3)
    """

    __slots__ = ("dim", "n", "x")

    def __init__(self, x, n, dim: int = 1):
        self.x = _base(x)
        self.n = n
        self.dim = int(dim)

    def coord(self, i, c=None):
        """``Indexed(x, i)`` (``dim = 1``) or ``Indexed(x, i, c)``."""
        if self.dim == 1:
            return particle(self.x, i)
        return particle(self.x, i, 1 if c is None else c)

    def simplify(self, expr):
        return many_body_simplify(expr, self.x, self.n, self.dim)

    def diff(self, expr, m, component: int = 1):
        return many_body_diff(expr, self.x, self.n, m, component, self.dim)

    def laplacian(self, expr):
        return many_body_laplacian(expr, self.x, self.n, self.dim)

    def local_laplacian(self, psi):
        return local_laplacian(psi, self.x, self.n, self.dim)

    def is_zero(self, expr):
        return many_body_is_zero(expr, self.x, self.n, self.dim)

    def verify(self, psi, potential, energy, **kw):
        return verify_many_body(psi, potential, energy, self.x, self.n, dim=self.dim, **kw)

    def __repr__(self) -> str:
        return f"ParticleSystem({self.x}, {self.n}, dim={self.dim})"


def _sys(expr, x, n):
    x = _base(x)
    pool = x._pool
    return _as_expr(expr, pool), x, _as_expr(n, pool)


def many_body_simplify(expr, x, n, dim: int = 1):
    """The canonical form of a symbolic-``N`` expression: each ``k``-body part
    written once as ``k!·Σ_{i_1<…<i_k} Sym f`` (summand symmetrised over its
    dummy indices), with indices the summand ignores folded into factors of
    ``N`` — e.g. ``Σ_{i<j}(x_i + x_j)² → (N − 1)·Σ x_i² + 2·Σ_{i<j} x_i x_j``."""
    e, x, n = _sys(expr, x, n)
    return _native._mb_op("simplify", e, x, n, int(dim))


def many_body_diff(expr, x, n, m, component: int = 1, dim: int = 1):
    """``∂ expr / ∂x_{m,component}`` for a symbolic particle label ``m``, with
    the Kronecker-delta collapse: ``∂/∂x_m Σ_{i<j} φ(x_i − x_j)`` is
    ``Σ_{j≠m} φ'(x_m − x_j)``, written as ``Σ_{j=1}^{m−1} + Σ_{j=m+1}^{N}``.
    ``component`` counts from 1 (as in ``Indexed(x, i, c)``)."""
    e, x, n = _sys(expr, x, n)
    return _native._mb_op("diff", e, x, n, int(dim), m, int(component) - 1)


def many_body_laplacian(expr, x, n, dim: int = 1):
    """``Σ_{m=1}^{N} Δ_m expr`` (every coordinate of every particle) for every
    ``N``."""
    e, x, n = _sys(expr, x, n)
    return _native._mb_op("laplacian", e, x, n, int(dim))


def local_laplacian(psi, x, n, dim: int = 1):
    """``Σ_m Δ_m ψ / ψ = Σ_m (Δ_m U + |∇_m U|²)``, ``U = log ψ``, for a
    wavefunction in product form (Jastrow products, exponentials of pair
    sums); valid away from coincident points."""
    e, x, n = _sys(psi, x, n)
    return _native._mb_op("local_laplacian", e, x, n, int(dim))


def many_body_is_zero(expr, x, n, dim: int = 1):
    """Decide ``expr ≡ 0`` for every ``N``: ``{"status": "proved_zero" |
    "unknown", "proved": bool, "method": …}``.  ``unknown`` is not a
    refutation."""
    e, x, n = _sys(expr, x, n)
    return _native._mb_zero_test(e, x, n, int(dim))


def verify_many_body(psi, potential, energy, x, n, dim=1, kinetic=None, concrete=(2, 3, 4)):
    """Verify ``Hψ = Eψ`` for **every** particle number ``N``, where
    ``H = −c Σ_m Δ_m + V`` (``c = kinetic``, default ``1/2``).

    ``potential`` is a closed symbolic-``N`` expression (one-body sums, pair
    sums, …); ``energy`` may depend on ``N`` and parameters; ``psi`` is a
    product form.  Returns a dict: ``status`` is ``"exactly_verified"`` only
    for a symbolic identity, ``"refuted"`` only when an exact concrete check
    proves the residual non-zero, ``"unverified"`` otherwise; ``residual`` is
    ``Hψ/ψ − E`` in canonical body-sum form (``0`` when proved); ``concrete``
    lists the exact checks at each ``N`` in ``concrete``; ``domain`` states
    where the claim holds; ``conditions`` lists the behaviour at coincident
    points and the boundary condition (periodic ring, decay at infinity) as
    explicit items with a status (``proved``, ``sectors_only``,
    ``assumed``, ``not_analysed``, ``unknown``, ``not_applicable``) instead
    of assuming them.

    ``dim`` may be a **symbol** ``D``: then coordinates are written
    ``Indexed(x, i, c)`` inside component sums ``Sum(q, c, 1, D)`` with ``q``
    a homogeneous quadratic in the components (``|x_i|²``, ``x_i·x_j``,
    ``|x_i − x_j|²``), and the claim is proved for every ``N`` **and every
    ``D``** from exact symbolic-``N`` proofs at ``degree_in_d + 1`` concrete
    dimensions ``D ≥ body_points`` (see ``argument`` in the result:
    ``dims``, ``per_dim``, ``body_points``, ``degree_in_d``).
    """
    pool = _base(x)._pool
    kin = None if kinetic is None else _as_expr(kinetic, pool)
    if isinstance(dim, _ak.Expr):
        return _native._mb_verify_symbolic_dim(
            _as_expr(psi, pool),
            _as_expr(potential, pool),
            _as_expr(energy, pool),
            _base(x),
            _as_expr(n, pool),
            dim,
            kin,
            [int(v) for v in concrete],
        )
    out = _native._mb_verify(
        _as_expr(psi, pool),
        _as_expr(potential, pool),
        _as_expr(energy, pool),
        _base(x),
        _as_expr(n, pool),
        int(dim),
        kin,
        [int(v) for v in concrete],
    )
    out["conditions"] = _native._mb_conditions(
        _as_expr(psi, pool), _as_expr(potential, pool), _base(x), _as_expr(n, pool), int(dim)
    )
    return out


def verify_many_body_concrete(
    psi, potential, energy, x, n, n_value: int, dim: int = 1, kinetic=None
):
    """The exact check of ``Hψ = Eψ`` at ``N = n_value``: every sum and
    product is expanded and ``Hψ/ψ − E`` formed explicitly in the ``N·D``
    coordinates, independently of the body-form algebra.  ``status`` is the
    zero test's: ``"proved_nonzero"`` refutes the claim at this ``N``."""
    pool = _base(x)._pool
    kin = None if kinetic is None else _as_expr(kinetic, pool)
    return _native._mb_verify_concrete(
        _as_expr(psi, pool),
        _as_expr(potential, pool),
        _as_expr(energy, pool),
        _base(x),
        _as_expr(n, pool),
        int(n_value),
        int(dim),
        kin,
    )
