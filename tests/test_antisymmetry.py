"""Many-body antisymmetry layer (alkahest.experimental): exchange symmetry,
Slater determinants, exact eigenstates and the Slater–Jastrow evaluator."""

from __future__ import annotations

from fractions import Fraction

import alkahest as ak
import pytest
from alkahest.experimental import (
    Indexed,
    IndexedProduct,
    ManyBodyError,
    SlaterDet,
    SlaterDeterminant,
    SlaterJastrow,
    SlaterJastrowEvaluator,
    Sum,
    exchange_symmetry,
    exchange_symmetry_symbolic,
    verify_eigenstate,
)

HERMITE_HE = {
    0: lambda x: 1,
    1: lambda x: x,
    2: lambda x: x**2 - 1,
    3: lambda x: x**3 - 3 * x,
    4: lambda x: x**4 - 6 * x**2 + 3,
    5: lambda x: x**5 - 10 * x**3 + 15 * x,
}


def _ho_det(pool, n):
    x = pool.symbol("x")
    g = ak.exp(pool.rational(-1, 2) * x**2)
    orbs = [HERMITE_HE[a](x) * g for a in range(n)]
    orbs = [o if isinstance(o, ak.Expr) else pool.integer(o) * g for o in orbs]
    xs = [pool.symbol(f"x{k}") for k in range(1, n + 1)]
    return x, orbs, xs, SlaterDeterminant(orbs, [x], xs)


@pytest.mark.parametrize("n", [2, 3, 4, 5, 6])
def test_free_fermions_1d_trap_exact(n):
    pool = ak.ExprPool()
    _, _, xs, det = _ho_det(pool, n)
    cf = det.closed_form()
    assert cf["kind"] == "vandermonde"
    v = pool.rational(1, 2) * sum(x**2 for x in xs)
    ok = det.verify_eigenstate(v, pool.rational(n * n, 2))
    assert ok.proved
    bad = det.verify_eigenstate(v, pool.rational(n * n + 1, 2))
    assert bad.status == "refuted"
    assert bad.witness_value != 0
    rep = exchange_symmetry(cf["value"], xs)
    assert rep.kind == "antisymmetric"


def test_symbolic_omega_and_product_form():
    pool = ak.ExprPool()
    w = pool.symbol("omega", "positive")
    xs = [pool.symbol(f"x{k}") for k in range(1, 4)]
    vdm = (xs[0] - xs[1]) * (xs[0] - xs[2]) * (xs[1] - xs[2])
    psi = vdm * ak.exp(-w / 2 * sum(x**2 for x in xs))
    v = w**2 / 2 * sum(x**2 for x in xs)
    assert verify_eigenstate(psi, xs, v, pool.rational(9, 2) * w).proved
    assert not verify_eigenstate(psi, xs, v, 4 * w).proved
    with pytest.raises(ManyBodyError) as e:
        verify_eigenstate(ak.sin(xs[0]), xs, v, w)
    assert e.value.code == "E-MB-106"


@pytest.mark.parametrize(("n", "energy"), [(3, 5), (6, 14)])
def test_closed_shell_2d_oscillator(n, energy):
    pool = ak.ExprPool()
    x, y = pool.symbol("x"), pool.symbol("y")
    g = ak.exp(pool.rational(-1, 2) * (x**2 + y**2))
    monos = [pool.integer(1), x, y, x**2, x * y, y**2][:n]
    ps = [[pool.symbol(f"x{k}"), pool.symbol(f"y{k}")] for k in range(1, n + 1)]
    det = SlaterDeterminant([m * g for m in monos], [x, y], ps)
    assert det.closed_form()["kind"] == "polynomial_times_common_factor"
    v = pool.rational(1, 2) * sum(c**2 for p in ps for c in p)
    assert det.verify_eigenstate(v, energy).proved
    assert det.verify_eigenstate(v, energy - 1).status == "refuted"


def test_negative_symmetric_claimed_antisymmetric():
    pool = ak.ExprPool()
    x1, x2, x3 = (pool.symbol(f"x{i}") for i in (1, 2, 3))
    psi = (x1 * x2 + x1 * x3 + x2 * x3) * ak.exp(-(x1**2 + x2**2 + x3**2))
    rep = exchange_symmetry(psi, [x1, x2, x3])
    assert rep.symmetric.proved
    assert rep.antisymmetric.refuted
    w = rep.antisymmetric.witness
    assert w["swap"] == (0, 1)
    assert all(isinstance(v, Fraction) for _, v in w["point"])
    mid, rad = w["defect"]
    assert abs(mid) > rad


def test_spin_blocks_and_errors():
    pool = ak.ExprPool()
    x1, x2, x3 = (pool.symbol(f"x{i}") for i in (1, 2, 3))
    psi = (x2 - x1) * ak.exp(-(x1**2 + x2**2 + x3**2))
    assert exchange_symmetry(psi, [x1, x2, x3], blocks=[[0, 1], [2]]).kind == "antisymmetric"
    assert exchange_symmetry(psi, [x1, x2, x3]).antisymmetric.refuted
    with pytest.raises(ManyBodyError) as e:
        exchange_symmetry(psi, [x1, x2, x3], blocks=[[0, 1]])
    assert e.value.code == "E-MB-100"


def test_helium_singlet_spatial_symmetric():
    pool = ak.ExprPool()
    o = [pool.symbol(s) for s in ("x", "y", "z")]
    r1 = [pool.symbol(s) for s in ("x1", "y1", "z1")]
    r2 = [pool.symbol(s) for s in ("x2", "y2", "z2")]
    phi = ak.exp(-2 * ak.sqrt(sum(c**2 for c in o)))
    r12 = ak.sqrt(sum((p - q) ** 2 for p, q in zip(r1, r2)))
    sj = SlaterJastrow(
        SlaterDeterminant([phi], o, [r1]), SlaterDeterminant([phi], o, [r2]), r12 / 2
    )
    assert sj.exchange().antisymmetric.proved
    assert exchange_symmetry(sj.value, [r1, r2]).kind == "symmetric"


def test_symbolic_n():
    pool = ak.ExprPool()
    x = pool.symbol("x")
    n, i, j, a = (pool.symbol(s, "integer") for s in ("N", "i", "j", "a"))
    vdm = IndexedProduct(IndexedProduct(Indexed(x, i) - Indexed(x, j), j, i + 1, n), i, 1, n)
    gauss = ak.exp(pool.rational(-1, 2) * Sum(Indexed(x, i) ** 2, i, 1, n))
    rep = exchange_symmetry_symbolic(vdm * gauss, [x], n)
    assert rep.antisymmetric.proved
    assert rep.symmetric.refuted
    assert rep.lemmas
    det = SlaterDet(Indexed(x, i) ** (a - 1), a, i, n)
    assert exchange_symmetry_symbolic(det, x, n).kind == "antisymmetric"
    bad = Sum(i * Indexed(x, i), i, 1, n)
    assert exchange_symmetry_symbolic(bad, [x], n).kind == "neither"
    # D-vector particles as separate bases (x_i, y_i).
    y = pool.symbol("y")
    r_ij = ak.sqrt((Indexed(x, i) - Indexed(x, j)) ** 2 + (Indexed(y, i) - Indexed(y, j)) ** 2)
    jas = ak.exp(Sum(Sum(r_ij / (1 + r_ij), j, i + 1, n), i, 1, n))
    assert exchange_symmetry_symbolic(jas, [x, y], n).kind == "symmetric"


def test_log_det_derivatives_and_local_energy():
    pool = ak.ExprPool()
    _, _, xs, det = _ho_det(pool, 3)
    psi = det.expand()
    env = {xs[0]: 0.3, xs[1]: -0.7, xs[2]: 1.1}
    pv = ak.eval_expr(psi, env)
    for b in range(3):
        d1 = ak.diff(psi, xs[b]).value
        d2 = ak.diff(d1, xs[b]).value
        assert ak.eval_expr(det.grad_log(b), env) == pytest.approx(ak.eval_expr(d1, env) / pv)
        assert ak.eval_expr(det.laplacian_ratio(b), env) == pytest.approx(
            ak.eval_expr(d2, env) / pv
        )
    sj = SlaterJastrow(det, None, 0)
    el = sj.local_energy(pool.rational(1, 2) * sum(x**2 for x in xs))
    assert ak.eval_expr(el, env) == pytest.approx(4.5)


def test_evaluator_free_fermions_and_finite_differences():
    np = pytest.importorskip("numpy")
    pool = ak.ExprPool()
    x, orbs, _, _ = _ho_det(pool, 4)
    ev = SlaterJastrowEvaluator(orbs, [], [x])
    pts = np.random.default_rng(1).normal(size=(256, 4, 1))
    vals = ev.evaluate(pts)
    e = vals.local_energy(0.5 * (pts**2).sum(axis=(1, 2)))
    assert np.allclose(e, 8.0, atol=1e-7)
    assert vals.grad_log.shape == (256, 4, 1)

    # 3D, (2, 1) spins, Padé Jastrow: compare with finite differences of ψ.
    o = [pool.symbol(s) for s in ("x", "y", "z")]
    g = ak.exp(pool.rational(-1, 2) * sum(c**2 for c in o))
    r = pool.symbol("r", "positive")
    u_same = r / (4 * (1 + r / 2))
    u_opp = r / (2 * (1 + r / 3))
    ev3 = SlaterJastrowEvaluator([g, o[0] * g], [g], o, pair_same=u_same, pair_opp=u_opp, r=r)
    x0 = np.random.default_rng(2).uniform(-1, 1, size=(3, 3))
    base = ev3.evaluate(x0)
    h = 1e-4
    lap = 0.0
    for p in range(3):
        for k in range(3):
            xp, xm = x0.copy(), x0.copy()
            xp[p, k] += h
            xm[p, k] -= h
            fp, fm, f0 = ev3.evaluate(xp).psi, ev3.evaluate(xm).psi, base.psi
            assert (fp - fm) / (2 * h) / f0 == pytest.approx(base.grad_log[p, k], abs=1e-5)
            lap += (fp - 2 * f0 + fm) / h**2 / f0
    assert lap == pytest.approx(base.lap_over_psi, rel=1e-3, abs=1e-3)
    with pytest.raises(ValueError):
        ev3.evaluate(np.zeros((2, 4, 3)))


def test_free_fermions_trap_every_n():
    """Hψ = (N²/2)ψ for ψ = ∏_{i<j}(x_i − x_j)·e^{−Σx²/2}, proved for every N
    (pair-sum layer), and the same ψ antisymmetric for every N."""
    import alkahest.experimental as akx

    p = ak.ExprPool()
    x = p.symbol("x")
    n = p.symbol("N", "integer")
    i, j = p.symbol("i", "integer"), p.symbol("j", "integer")
    xi, xj = akx.particle(x, i), akx.particle(x, j)
    psi = akx.pair_product(xi - xj, i, j, n) * ak.exp(-Sum(xi**2, i, 1, n) / 2)
    v = Sum(xi**2, i, 1, n) / 2
    r = akx.verify_many_body(psi, v, n**2 / 2, x, n, concrete=(2, 3, 4))
    assert r["status"] == "exactly_verified"
    assert akx.verify_many_body(psi, v, n**2 / 2 + 1, x, n, concrete=(2,))["status"] == "refuted"
    w = p.symbol("omega", "positive")
    psi_w = akx.pair_product(xi - xj, i, j, n) * ak.exp(-w * Sum(xi**2, i, 1, n) / 2)
    r = akx.verify_many_body(psi_w, w**2 * v, w * n**2 / 2, x, n, concrete=(2, 3))
    assert r["status"] == "exactly_verified"
    assert exchange_symmetry_symbolic(psi, [x], n).kind == "antisymmetric"
