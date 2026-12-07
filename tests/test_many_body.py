"""Pair sums over a symbolic particle number N, and proofs of Hψ = Eψ for
every N (``alkahest.experimental`` many-body layer, ``E-MB-001…049``).

Every symbolic-N verdict is cross-checked three ways: the exact concrete-N
checker (an independent expansion; N = 2…5 for Calogero–Moser, 2…4 for
Calogero–Sutherland, 2, 3 for the oscillators), a floating-point evaluation of
Hψ − Eψ from ψ itself — with ``|·|`` left in and fourth-order finite
differences, so it shares nothing with the symbolic route — and negative
controls (a wrong exponent or energy must not verify).
"""

from __future__ import annotations

import math
import random

import alkahest as ak
import alkahest.experimental as akx
import pytest

pytestmark = pytest.mark.skipif(
    not hasattr(akx, "verify_many_body"), reason="build without the many-body layer"
)


@pytest.fixture
def S():
    p = ak.ExprPool()

    class NS:
        pass

    s = NS()
    s.p = p
    s.x = p.symbol("x")
    s.N = p.symbol("N")
    s.i, s.j, s.m = p.symbol("i"), p.symbol("j"), p.symbol("m")
    s.lam, s.om = p.symbol("lambda"), p.symbol("omega")
    s.X = lambda k: akx.particle(s.x, k)
    return s


def calogero(s, lam=None):
    """ψ = ∏_{i<j}|x_i − x_j|^λ · exp(−ω Σ x²/2); V with g = λ(λ − 1);
    E0 = ω N/2 + ω λ N(N − 1)/2."""
    lam = s.lam if lam is None else lam
    xi, xj = s.X(s.i), s.X(s.j)
    psi = akx.pair_product(ak.abs(xi - xj) ** lam, s.i, s.j, s.N) * ak.exp(
        -s.om * akx.Sum(xi**2, s.i, 1, s.N) / 2
    )
    g = s.lam * (s.lam - 1)
    V = s.om**2 / 2 * akx.Sum(xi**2, s.i, 1, s.N) + g * akx.pair_sum((xi - xj) ** -2, s.i, s.j, s.N)
    E0 = s.om * s.N / 2 + s.om * s.lam * s.N * (s.N - 1) / 2
    return psi, V, E0


def sutherland(s):
    """Ring of length L: ψ = ∏|sin(π(x_i − x_j)/L)|^λ, V = g (π/L)² Σ 1/sin²,
    E0 = (π/L)² λ² N (N² − 1)/6."""
    L = s.p.symbol("L")
    kappa = s.p.pi() / L
    xi, xj = s.X(s.i), s.X(s.j)
    sn = ak.sin(kappa * (xi - xj))
    psi = akx.pair_product(ak.abs(sn) ** s.lam, s.i, s.j, s.N)
    g = s.lam * (s.lam - 1)
    V = g * kappa**2 * akx.pair_sum(sn**-2, s.i, s.j, s.N)
    E0 = kappa**2 * s.lam**2 * s.N * (s.N**2 - 1) / 6
    return psi, V, E0, L


def moshinsky(s, dim):
    """N coupled oscillators: confinement ω, harmonic pair coupling
    k = (Ω² − ω²)/N; E = D(ω/2 + (N − 1)Ω/2)."""
    Om = s.p.symbol("Omega")
    P = akx.ParticleSystem(s.x, s.N, dim)
    c = (lambda k, a: P.coord(k, a)) if dim > 1 else (lambda k, a: s.X(k))
    n2 = lambda k: sum(c(k, a) ** 2 for a in range(1, dim + 1))  # noqa: E731
    r2 = lambda a_, b_: sum((c(a_, a) - c(b_, a)) ** 2 for a in range(1, dim + 1))  # noqa: E731
    a = (Om - s.om) / s.N
    k = (Om**2 - s.om**2) / s.N
    psi = ak.exp(
        -s.om / 2 * akx.Sum(n2(s.i), s.i, 1, s.N)
        - a / 2 * akx.pair_sum(r2(s.i, s.j), s.i, s.j, s.N)
    )
    V = s.om**2 / 2 * akx.Sum(n2(s.i), s.i, 1, s.N) + k / 2 * akx.pair_sum(
        r2(s.i, s.j), s.i, s.j, s.N
    )
    E = dim * (s.om / 2 + (s.N - 1) * Om / 2)
    return psi, V, E, Om


# ---------------------------------------------------------------------------
# numeric cross-check: Hψ − Eψ from ψ itself, finite differences
# ---------------------------------------------------------------------------


def numeric_residual(s, psi, V, E, n, env, point, dim=1):
    """|(Hψ − Eψ)/ψ| at `point` (a list of coordinates), H = −½ΣΔ + V, by
    fourth-order central differences of ψ evaluated in floating point."""
    psi_n = akx.expand_finite(ak.subs(psi, {s.N: s.p.integer(n)}))
    V_n = akx.expand_finite(ak.subs(V, {s.N: s.p.integer(n)}))
    E_n = ak.subs(E, {s.N: s.p.integer(n)})
    if dim == 1:
        coords = [s.X(s.p.integer(k)) for k in range(1, n + 1)]
    else:
        coords = [
            akx.particle(s.x, s.p.integer(k), s.p.integer(a))
            for k in range(1, n + 1)
            for a in range(1, dim + 1)
        ]
    # plain symbols for the numeric evaluator
    ys = [s.p.symbol(f"y{q}") for q in range(len(coords))]
    to_y = dict(zip(coords, ys))
    psi_n, V_n = ak.subs(psi_n, to_y), ak.subs(V_n, to_y)

    def f(pt):
        b = dict(env)
        b.update(zip(ys, pt))
        return ak.eval_expr(psi_n, b)

    base = dict(env)
    base.update(zip(ys, point))
    h = 1e-3
    lap = 0.0
    f0 = f(point)
    for q in range(len(ys)):
        vals = []
        for d in (-2, -1, 1, 2):
            pt = list(point)
            pt[q] += d * h
            vals.append(f(pt))
        lap += (-vals[0] + 16 * vals[1] - 30 * f0 + 16 * vals[2] - vals[3]) / (12 * h * h)
    hpsi = -0.5 * lap + ak.eval_expr(V_n, base) * f0
    return abs(hpsi - ak.eval_expr(E_n, base) * f0) / abs(f0)


def sector_point(n, rng, lo=-1.5, hi=1.5):
    """An ordered point x_1 < … < x_n with gaps of at least 40 % of the
    average spacing, so the finite differences stay accurate."""
    gap = (hi - lo) / n
    return [lo + gap * (k + 0.5) + rng.uniform(-0.3, 0.3) * gap for k in range(n)]


# ---------------------------------------------------------------------------
# Calogero–Moser
# ---------------------------------------------------------------------------


def test_calogero_moser_proved_for_every_n(S):
    psi, V, E0 = calogero(S)
    r = akx.verify_many_body(psi, V, E0, S.x, S.N, concrete=(2, 3, 4, 5))
    assert r["status"] == "exactly_verified"
    assert r["verified"]
    assert str(r["residual"]) == "0"
    assert [c["n"] for c in r["concrete"]] == [2, 3, 4, 5]
    assert all(c["status"] == "proved_zero" for c in r["concrete"])
    assert "coincident" in r["domain"]


@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_calogero_moser_numerically(S, n):
    psi, V, E0 = calogero(S)
    rng = random.Random(n)
    env = {S.lam: 1.7, S.om: 0.9}
    for _ in range(2):
        assert numeric_residual(S, psi, V, E0, n, env, sector_point(n, rng)) < 1e-5
    # a wrong energy is visibly wrong numerically
    assert numeric_residual(S, psi, V, E0 + S.om, n, env, sector_point(n, rng)) > 0.1


def test_calogero_wrong_exponent_and_energy_do_not_verify(S):
    psi, V, E0 = calogero(S)
    # ψ with exponent λ + 1 against the coupling λ(λ − 1)
    bad_psi, _, _ = calogero(S, lam=S.lam + 1)
    r = akx.verify_many_body(bad_psi, V, E0, S.x, S.N, concrete=(2, 3))
    assert r["status"] == "refuted"
    assert not r["verified"]
    assert str(r["residual"]) != "0"
    assert any(c["status"] == "proved_nonzero" for c in r["concrete"])
    r = akx.verify_many_body(psi, V, E0 * 2, S.x, S.N, concrete=(3,))
    assert r["status"] == "refuted"
    # with no concrete check a failed proof is "unverified", never "refuted"
    r = akx.verify_many_body(psi, V, E0 * 2, S.x, S.N, concrete=())
    assert r["status"] == "unverified"


def test_three_body_term_vanishes_for_every_n(S):
    """Σ_m (Σ_{j≠m} 1/(x_m − x_j))² = 2 Σ_{i<j} 1/(x_i − x_j)² — the cyclic
    three-body sum behind Calogero's solution is identically zero."""
    f = (S.X(S.m) - S.X(S.j)) ** -1
    inner = akx.Sum(f, S.j, 1, S.m - 1) + akx.Sum(f, S.j, S.m + 1, S.N)
    lhs = akx.Sum(inner**2, S.m, 1, S.N)
    rhs = 2 * akx.pair_sum((S.X(S.i) - S.X(S.j)) ** -2, S.i, S.j, S.N)
    assert akx.many_body_is_zero(lhs - rhs, S.x, S.N)["proved"]
    assert not akx.many_body_is_zero(lhs - 3 * rhs / 2, S.x, S.N)["proved"]


def test_kronecker_collapse_and_laplacian(S):
    xi, xj = S.X(S.i), S.X(S.j)
    u = akx.pair_sum((xi - xj) ** 2, S.i, S.j, S.N)
    d = akx.many_body_diff(u, S.x, S.N, S.m)
    body = 2 * (S.X(S.m) - xj)
    expect = akx.Sum(body, S.j, 1, S.m - 1) + akx.Sum(body, S.j, S.m + 1, S.N)
    assert akx.many_body_is_zero(d - expect, S.x, S.N)["proved"]
    lap = akx.many_body_laplacian(u, S.x, S.N)
    assert ak.is_zero(lap - 2 * S.N * (S.N - 1))


def test_local_laplacian_of_a_jastrow_factor(S):
    # Σ Δψ/ψ for ψ = ∏|x_i − x_j|^λ: 2λ(λ − 1) Σ_{i<j} 1/(x_i − x_j)²
    xi, xj = S.X(S.i), S.X(S.j)
    psi = akx.pair_product(ak.abs(xi - xj) ** S.lam, S.i, S.j, S.N)
    ll = akx.local_laplacian(psi, S.x, S.N)
    want = 2 * S.lam * (S.lam - 1) * akx.pair_sum((xi - xj) ** -2, S.i, S.j, S.N)
    assert akx.many_body_is_zero(ll - want, S.x, S.N)["proved"]


# ---------------------------------------------------------------------------
# Calogero–Sutherland and coupled oscillators
# ---------------------------------------------------------------------------


def test_calogero_sutherland_proved_for_every_n(S):
    psi, V, E0, _L = sutherland(S)
    r = akx.verify_many_body(psi, V, E0, S.x, S.N, concrete=(2, 3, 4))
    assert r["status"] == "exactly_verified", r["residual"]
    assert all(c["status"] == "proved_zero" for c in r["concrete"])
    r = akx.verify_many_body(psi, V, E0 + 1, S.x, S.N, concrete=(2,))
    assert r["status"] == "refuted"


@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_calogero_sutherland_numerically(S, n):
    psi, V, E0, L = sutherland(S)
    rng = random.Random(10 + n)
    env = {S.lam: 2.3, L: 2 * math.pi}
    assert numeric_residual(S, psi, V, E0, n, env, sector_point(n, rng, 0.0, 6.0)) < 1e-5


@pytest.mark.parametrize("dim", [1, 3])
def test_coupled_oscillators(S, dim):
    psi, V, E, Om = moshinsky(S, dim)
    r = akx.verify_many_body(psi, V, E, S.x, S.N, dim=dim, concrete=(2, 3))
    assert r["status"] == "exactly_verified", r["residual"]
    r = akx.verify_many_body(psi, V, E + S.om, S.x, S.N, dim=dim, concrete=(2,))
    assert r["status"] == "refuted"
    rng = random.Random(dim)
    env = {S.om: 0.7, Om: 1.3}
    for n in (2, 3):
        pt = [rng.uniform(-1, 1) for _ in range(n * dim)]
        assert numeric_residual(S, psi, V, E, n, env, pt, dim) < 1e-5


@pytest.mark.parametrize("n", [4, 5])
def test_concrete_checker_alone(S, n):
    psi, V, E0 = calogero(S)
    c = akx.verify_many_body_concrete(psi, V, E0, S.x, S.N, n)
    assert c["n"] == n
    assert c["status"] == "proved_zero"
    c = akx.verify_many_body_concrete(psi, V, E0 + 1, S.x, S.N, n)
    assert c["status"] == "proved_nonzero"


# ---------------------------------------------------------------------------
# construction and refusals
# ---------------------------------------------------------------------------


def test_heads_and_expansion(S):
    xi, xj = S.X(S.i), S.X(S.j)
    pp = akx.pair_product(xi - xj, S.i, S.j, S.N)
    assert str(pp).startswith("Product(Product(")
    assert ak.subs(pp, {S.i: S.p.integer(2)}) == pp  # a binder
    e = akx.expand_finite(
        ak.subs(akx.pair_sum(S.p.integer(1), S.i, S.j, S.N), {S.N: S.p.integer(4)})
    )
    assert ak.is_zero(e - 6)
    x3 = akx.particle(S.x, S.i, 2)
    assert str(x3) == "Indexed(x, i, 2)"
    assert str(ak.parse(str(pp), S.p, {"x": S.x, "i": S.i, "j": S.j, "N": S.N})) == str(pp)


def code(e):
    return getattr(e.value, "code", None) or str(e.value)[:12]


def test_refusals(S):
    xi, xj = S.X(S.i), S.X(S.j)
    with pytest.raises(akx.PairSumError) as e:
        akx.many_body_simplify(akx.pair_sum(xj - xi, S.i, S.j, S.N), S.x, S.N)
    assert "E-MB-004" in code(e)
    with pytest.raises(akx.PairSumError) as e:
        akx.many_body_simplify(ak.sin(akx.Sum(xi, S.i, 1, S.N)), S.x, S.N)
    assert "E-MB-003" in code(e)
    inner = akx.Sum((xi - xj) ** -1, S.j, 1, S.N)
    with pytest.raises(akx.PairSumError) as e:
        akx.many_body_simplify(akx.Sum(inner, S.i, 1, S.N), S.x, S.N)
    assert "E-MB-005" in code(e)
    with pytest.raises(akx.PairSumError) as e:
        akx.local_laplacian(1 + akx.Sum(xi, S.i, 1, S.N), S.x, S.N)
    assert "E-MB-006" in code(e)
    with pytest.raises(akx.PairSumError) as e:
        akx.verify_many_body_concrete(S.x, S.x, S.x, S.x, S.N, 0)
    assert "E-MB-009" in code(e)
    assert issubclass(akx.PairSumError, ak.AlkahestError) if hasattr(ak, "AlkahestError") else True


def test_absolute_and_radial_pair_distances_are_exchange_symmetric(S):
    """Regression: |x_i − x_j|^-2 was refused as not exchange-symmetric
    (E-MB-004) while (x_i − x_j)^-2 was accepted."""
    xi, xj = S.X(S.i), S.X(S.j)
    a = akx.pair_sum(ak.abs(xi - xj) ** -2, S.i, S.j, S.N)
    b = akx.pair_sum((xi - xj) ** -2, S.i, S.j, S.N)
    assert akx.many_body_is_zero(a - b, S.x, S.N)["proved"]
    psi, _, E0 = calogero(S)
    V = S.om**2 / 2 * akx.Sum(xi**2, S.i, 1, S.N) + S.lam * (S.lam - 1) * a
    r = akx.verify_many_body(psi, V, E0, S.x, S.N, concrete=(2, 3))
    assert r["status"] == "exactly_verified"
    # D = 3: |x_i − x_j| = sqrt(Σ_k (x_ik − x_jk)²), written in either order
    P = akx.ParticleSystem(S.x, S.N, 3)

    def rij(p, q):
        return ak.sqrt(sum((P.coord(p, c) - P.coord(q, c)) ** 2 for c in (1, 2, 3)))

    d = akx.pair_sum(1 / rij(S.i, S.j), S.i, S.j, S.N) - akx.pair_sum(
        1 / rij(S.j, S.i), S.i, S.j, S.N
    )
    assert P.is_zero(d)["proved"]
    lap = P.laplacian(akx.pair_sum(rij(S.i, S.j), S.i, S.j, S.N))
    assert P.is_zero(lap - 4 * akx.pair_sum(rij(S.i, S.j) ** -1, S.i, S.j, S.N))["proved"]


# ---------------------------------------------------------------------------
# a symbolic dimension D, and the coincidence / boundary conditions
# ---------------------------------------------------------------------------


def _dsys(S):
    D = S.p.symbol("D")
    c = S.p.symbol("c")

    def co(k):
        return akx.particle(S.x, k, c)

    def n2(k):
        return akx.Sum(co(k) ** 2, c, 1, D)

    def r2(a, b):
        return akx.Sum((co(a) - co(b)) ** 2, c, 1, D)

    def dot(m, a, b):
        return akx.Sum((co(m) - co(a)) * (co(m) - co(b)), c, 1, D)

    return D, n2, r2, dot


def test_coupled_oscillators_every_n_and_every_d(S):
    D, n2, r2, _dot = _dsys(S)
    Om = S.p.symbol("Omega")
    a = (Om - S.om) / S.N
    k = (Om**2 - S.om**2) / S.N
    psi = ak.exp(
        -S.om / 2 * akx.Sum(n2(S.i), S.i, 1, S.N)
        - a / 2 * akx.pair_sum(r2(S.i, S.j), S.i, S.j, S.N)
    )
    V = S.om**2 / 2 * akx.Sum(n2(S.i), S.i, 1, S.N) + k / 2 * akx.pair_sum(
        r2(S.i, S.j), S.i, S.j, S.N
    )
    E = D * (S.om / 2 + (S.N - 1) * Om / 2)
    r = akx.verify_many_body(psi, V, E, S.x, S.N, dim=D, concrete=(2,))
    assert r["status"] == "exactly_verified", r
    assert r["degree_in_d"] == 1
    assert r["dims"] == [3, 4]
    assert all(v["status"] == "exactly_verified" for v in r["per_dim"])
    # a wrong D-dependence is refuted at a concrete dimension
    bad = akx.verify_many_body(psi, V, E + S.om * (D - 3), S.x, S.N, dim=D, concrete=(2,))
    assert bad["status"] == "refuted"


def test_calogero_type_model_in_d_dimensions(S):
    # psi = prod r_ij^lam exp(-om sum |x|^2 / 2) in D dimensions is an eigenstate
    # of V = om^2/2 sum |x|^2 + lam(lam + D - 2) sum 1/r_ij^2 + (lam^2/2) T,
    # T = sum over ordered distinct (m, j, k) of (x_m-x_j).(x_m-x_k)/(r_mj^2 r_mk^2),
    # E = om D N/2 + lam om N(N-1)/2 (T = 0 in D = 1: the Calogero model).
    D, n2, r2, dot = _dsys(S)
    lam = S.p.integer(2)
    i, j, k = S.i, S.j, S.p.symbol("k")
    psi = akx.pair_product(r2(i, j) ** (lam / 2), i, j, S.N) * ak.exp(
        -S.om / 2 * akx.Sum(n2(i), i, 1, S.N)
    )

    def f(m, a, b):
        return dot(m, a, b) * r2(m, a) ** -1 * r2(m, b) ** -1

    tri = f(i, j, k) + f(j, i, k) + f(k, i, j)
    T = 2 * akx.Sum(akx.Sum(akx.Sum(tri, k, j + 1, S.N), j, i + 1, S.N), i, 1, S.N)
    V = (
        S.om**2 / 2 * akx.Sum(n2(i), i, 1, S.N)
        + lam * (lam + D - 2) * akx.pair_sum(r2(i, j) ** -1, i, j, S.N)
        + lam**2 / 2 * T
    )
    E = S.om * D * S.N / 2 + lam * S.om * S.N * (S.N - 1) / 2
    r = akx.verify_many_body(psi, V, E, S.x, S.N, dim=D, concrete=(2,))
    assert r["status"] == "exactly_verified", r
    assert r["body_points"] == 3


def test_symbolic_dimension_refuses_non_invariant_input(S):
    D, n2, _r2, _dot = _dsys(S)
    c = S.p.symbol("c")
    quartic = ak.exp(-akx.Sum(akx.Sum(akx.particle(S.x, S.i, c) ** 4, c, 1, D), S.i, 1, S.N))
    with pytest.raises(akx.PairSumError) as ei:
        akx.verify_many_body(quartic, 0, 0, S.x, S.N, dim=D)
    assert ei.value.code == "E-MB-003"
    loose = ak.exp(-akx.Sum(akx.particle(S.x, S.i, S.p.integer(1)) ** 2, S.i, 1, S.N))
    with pytest.raises(akx.PairSumError) as ei:
        akx.verify_many_body(loose, 0, 0, S.x, S.N, dim=D)
    assert ei.value.code == "E-MB-003"
    nonpoly = ak.exp(-akx.Sum(n2(S.i), S.i, 1, S.N))
    with pytest.raises(akx.PairSumError) as ei:
        akx.verify_many_body(nonpoly, 0, ak.exp(D), S.x, S.N, dim=D)
    assert ei.value.code == "E-MB-003"


def test_conditions_are_explicit_items(S):
    psi, V, E0 = calogero(S, lam=S.p.integer(2))
    r = akx.verify_many_body(psi, V, E0, S.x, S.N, concrete=(2,))
    kinds = {(c["kind"], c["status"]) for c in r["conditions"]}
    assert ("coincidence", "proved") in kinds  # lambda = 2 > 1
    assert ("boundary", "assumed") in kinds  # decay needs omega > 0
    psi1, V1, E1 = calogero(S, lam=S.p.integer(1))
    r1 = akx.verify_many_body(psi1, V1, E1, S.x, S.N, concrete=(2,))
    assert ("coincidence", "sectors_only") in {(c["kind"], c["status"]) for c in r1["conditions"]}
    psis, Vs, Es, _L = sutherland(S)
    rs = akx.verify_many_body(psis, Vs, Es, S.x, S.N, concrete=(2,))
    cs = {(c["kind"], c["status"]) for c in rs["conditions"]}
    assert ("boundary", "proved") in cs  # periodic ring
    assert ("coincidence", "assumed") in cs  # symbolic lambda


def test_periodicity_is_not_assumed(S):
    # sin-Jastrow with a confining x^2 potential: not periodic, so not proved
    psis, Vs, Es, _L = sutherland(S)
    Vc = Vs + akx.Sum(S.X(S.i) ** 2, S.i, 1, S.N)
    r = akx.verify_many_body(psis, Vc, Es, S.x, S.N, concrete=(2,))
    assert r["status"] != "exactly_verified"
    assert ("boundary", "proved") not in {(c["kind"], c["status"]) for c in r["conditions"]}


def _moshinsky_d(S):
    D, n2, r2, _dot = _dsys(S)
    Om = S.p.symbol("Omega")
    a = (Om - S.om) / S.N
    k = (Om**2 - S.om**2) / S.N
    psi = ak.exp(
        -S.om / 2 * akx.Sum(n2(S.i), S.i, 1, S.N)
        - a / 2 * akx.pair_sum(r2(S.i, S.j), S.i, S.j, S.N)
    )
    V = S.om**2 / 2 * akx.Sum(n2(S.i), S.i, 1, S.N) + k / 2 * akx.pair_sum(
        r2(S.i, S.j), S.i, S.j, S.N
    )
    return D, psi, V, D * (S.om / 2 + (S.N - 1) * Om / 2)


@pytest.mark.parametrize("kind", ["sqrt", "abs"])
def test_symbolic_dimension_refuses_non_polynomial_d(S, kind):
    # sqrt((D-5)^2) + D - 5 is 0 for D <= 5 and 2(D - 5) above: a degree
    # test by differentiation would call it linear and "prove" every D
    D, psi, V, E = _moshinsky_d(S)
    bump = ak.sqrt((D - 5) ** 2) if kind == "sqrt" else ak.abs(D - 5)
    with pytest.raises(akx.PairSumError) as ei:
        akx.verify_many_body(psi, V, E + bump + D - 5, S.x, S.N, dim=D, concrete=(2,))
    assert ei.value.code == "E-MB-003"


def test_symbolic_dimension_refuses_non_polynomial_component_summand(S):
    D, _n2, _r2, _dot = _dsys(S)
    c = S.p.symbol("c")
    absum = ak.exp(-akx.Sum(akx.Sum(ak.abs(akx.particle(S.x, S.i, c)), c, 1, D), S.i, 1, S.N))
    with pytest.raises(akx.PairSumError) as ei:
        akx.verify_many_body(absum, 0, 0, S.x, S.N, dim=D)
    assert ei.value.code == "E-MB-003"


def test_periodicity_checks_psi_itself(S):
    # an extra exp(sum x_i) leaves H psi / psi a constant but makes psi
    # non-periodic: psi gains e^L under x_i -> x_i + L
    _psis, Vs, Es, L = sutherland(S)
    xi, xj = S.X(S.i), S.X(S.j)
    sn = ak.sin(S.p.pi() / L * (xi - xj))
    psi = akx.pair_product(ak.abs(sn) ** 2, S.i, S.j, S.N) * ak.exp(akx.Sum(xi, S.i, 1, S.N))
    two = {S.lam: S.p.integer(2)}
    V2, E2 = ak.subs(Vs, two), ak.subs(Es, two)
    r = akx.verify_many_body(psi, V2, E2 - S.N / 2, S.x, S.N, concrete=(2,))
    assert r["status"] == "exactly_verified"
    assert ("boundary", "proved") not in {(c["kind"], c["status"]) for c in r["conditions"]}


def test_decay_needs_the_whole_quadratic_form(S):
    # log psi = -1/2 sum x^2 + 2 sum_{i<j} x_i x_j is not normalisable for N >= 2
    xi, xj = S.X(S.i), S.X(S.j)
    psi = ak.exp(-akx.Sum(xi**2, S.i, 1, S.N) / 2 + 2 * akx.pair_sum(xi * xj, S.i, S.j, S.N))
    items = akx._many_body._native._mb_conditions(psi, S.p.integer(0), S.x, S.N, 1)
    dec = [c for c in items if c["kind"] == "boundary"]
    assert dec
    assert dec[0]["status"] != "proved"
    # a plain Gaussian with a rational coefficient is proved
    ok = akx._many_body._native._mb_conditions(
        ak.exp(-akx.Sum(xi**2, S.i, 1, S.N) / 2), S.p.integer(0), S.x, S.N, 1
    )
    assert [c["status"] for c in ok if c["kind"] == "boundary"] == ["proved"]


def test_coincidence_order_and_sign(S):
    xi, xj = S.X(S.i), S.X(S.j)
    om = ak.exp(-akx.Sum(xi**2, S.i, 1, S.N) / 2)
    # |x_i - x_j|^(3/4) vanishes to order 1: exponent 3/4 -> sectors only
    a = akx.pair_product(ak.abs(xi - xj) ** S.p.rational(3, 4), S.i, S.j, S.N) * om
    st = [
        c["status"]
        for c in akx._many_body._native._mb_conditions(a, S.p.integer(0), S.x, S.N, 1)
        if c["kind"] == "coincidence"
    ]
    assert st == ["sectors_only"]
    # |(x_i - x_j)^2|^(3/4): order 2, exponent 3/2 -> proved
    b = akx.pair_product(ak.abs((xi - xj) ** 2) ** S.p.rational(3, 4), S.i, S.j, S.N) * om
    st = [
        c["status"]
        for c in akx._many_body._native._mb_conditions(b, S.p.integer(0), S.x, S.N, 1)
        if c["kind"] == "coincidence"
    ]
    assert st == ["proved"]
    # (x_i - x_j)^(3/2) without |.|: not real across the coincidence
    c_ = akx.pair_product((xi - xj) ** S.p.rational(3, 2), S.i, S.j, S.N) * om
    st = [
        c["status"]
        for c in akx._many_body._native._mb_conditions(c_, S.p.integer(0), S.x, S.N, 1)
        if c["kind"] == "coincidence"
    ]
    assert st == ["sectors_only"]


def test_unreadable_pair_factors_are_reported_not_dropped(S):
    xi, xj = S.X(S.i), S.X(S.j)
    om = ak.exp(-akx.Sum(xi**2, S.i, 1, S.N) / 2)
    for body in (
        ak.abs((xi - xj) ** S.p.rational(1, 3)) ** 3,
        ak.abs(xi - xj) ** S.p.rational(9, 2),
        ak.sqrt(ak.abs(xi - xj)) ** 3,
    ):
        psi = akx.pair_product(body, S.i, S.j, S.N) * om
        items = akx._many_body._native._mb_conditions(psi, S.p.integer(0), S.x, S.N, 1)
        st = [c["status"] for c in items if c["kind"] == "coincidence"]
        assert len(st) == 1, (body, items)
        assert st[0] in ("proved", "sectors_only", "not_analysed")
