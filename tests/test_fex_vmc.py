"""Variational Monte Carlo for FEX many-body candidates (``alkahest.fex.vmc_*``).

Everything sampled here is statistical. The tests check the parts that are
exact (local energies of exact eigenfunctions, gradient identities on fixed
samples, cusp coefficients and symbolic cusp checks) exactly, and the
statistical parts against known energies within a few error bars.
"""

from __future__ import annotations

import math
from fractions import Fraction

import pytest

np = pytest.importorskip("numpy")

import alkahest as ak  # noqa: E402
from alkahest import _fex_vmc as V  # noqa: E402
from alkahest import fex  # noqa: E402


def calogero(n, lam=2.0, loss="centered"):
    return fex.Problem.many_body(
        n, 1, one_body=lambda r: r**2 / 2, pair=lambda r: lam * (lam - 1) / r**2, loss=loss
    )


def calogero_exact(n, lam=2.0):
    prob = calogero(n, lam)
    tpl = fex.Template.many_body("B(P,R2)", n)  # P[log] + R2[id]
    return prob, fex.FexAnsatz(tpl, [4, 0, 1], [lam, 0.0, -0.5, 0.0], prob)


def hooke():
    # Hooke's atom with spring constant k = omega^2 = 1/4 (Kais, Herschbach &
    # Levine 1989; Taut 1993): psi = (1 + r12/2) exp(-(r1^2 + r2^2)/4), E = 2.
    return fex.Problem.many_body(2, 3, one_body=lambda r: r**2 / 8, pair=lambda r: 1 / r)


# ---------------------------------------------------------------------------
# local energy and exact eigenfunctions
# ---------------------------------------------------------------------------


def test_exact_calogero_has_constant_local_energy():
    n, lam = 4, 2.0
    prob, fa = calogero_exact(n, lam)
    rng = np.random.default_rng(0)
    est = fex.vmc_energy(fa, prob, walkers=64, burn_in=50, steps=40, rng=rng)
    e0 = n / 2 + lam * n * (n - 1) / 2  # Calogero (1971), omega = 1
    assert abs(est.energy - e0) < 1e-9
    assert est.variance < 1e-18
    assert est.status == "statistical"
    assert "statistical" in str(est)


def test_exact_hooke_has_constant_local_energy():
    prob = hooke()
    tpl = fex.Template.many_body("B(U(P),R2)", 2, 3)  # log(P[id]) + R2[id]
    fa = fex.FexAnsatz(tpl, [1, 4, 0, 1], [0.5, 1.0, 1.0, 0.0, -0.25, 0.0], prob)
    x = fex.sample_particles(200, 2, 3, rng=np.random.default_rng(1))
    el = fex.local_energy(fa, prob, x)
    assert np.allclose(el, 2.0, atol=1e-10)


def test_rayleigh_form_matches_log_form():
    # psi = exp(-|x|^2/2) written as u = psi (Rayleigh form) and v = log psi.
    p_log = fex.Problem.many_body(2, 3, one_body=lambda r: r**2 / 2)
    p_ray = fex.Problem.many_body(2, 3, one_body=lambda r: r**2 / 2, form="rayleigh")
    t_log = fex.Template.many_body("R2", 2, 3)
    t_ray = fex.Template.many_body("U(R2)", 2, 3)
    a = fex.FexAnsatz(t_log, [1], [-0.4, 0.0], p_log)
    b = fex.FexAnsatz(t_ray, [1, 3], [-0.4, 0.0, 1.0, 0.0], p_ray, pin_redundant=False)
    x = fex.sample_particles(50, 2, 3, rng=np.random.default_rng(2))
    for u, w in zip(a.jets(x), b.jets(x), strict=True):
        assert np.allclose(u, w, rtol=1e-10, atol=1e-10)


def test_pade_jastrow_jets_match_finite_differences():
    pj = fex.PadeJastrow(3, 3, b=0.7, spins=[1, 1, -1])
    x = np.random.default_rng(3).normal(size=(4, 9))
    v, g, lap = pj.jets(x)
    h = 1e-5
    eye = np.eye(9)
    gfd = np.stack(
        [(pj.log_psi(x + h * eye[k]) - pj.log_psi(x - h * eye[k])) / (2 * h) for k in range(9)], 1
    )
    lfd = sum(
        (pj.log_psi(x + 1e-3 * eye[k]) - 2 * v + pj.log_psi(x - 1e-3 * eye[k])) / 1e-6
        for k in range(9)
    )
    assert np.allclose(g, gfd, atol=1e-7)
    assert np.allclose(lap, lfd, atol=1e-4)
    # cusp-fixed amplitudes: 1/2 for the opposite-spin pairs, 1/4 for the equal-spin pair
    assert sorted(pj.a.tolist()) == [0.25, 0.5, 0.5]


# ---------------------------------------------------------------------------
# gradients (exact identities on fixed samples)
# ---------------------------------------------------------------------------


def _reweighted(ans, vfn, x, th, weight):
    v0 = ans.log_psi(x)
    a = ans.with_params(th)
    w = np.exp(2 * (a.log_psi(x) - v0))
    e = V.local_energy(a, vfn, x)
    m = (w * e).sum() / w.sum()
    var = (w * (e - m) ** 2).sum() / w.sum()
    return (1 - weight) * m + weight * var


@pytest.mark.parametrize("which", ["fex", "pade_product", "rayleigh_product"])
def test_gradients_match_finite_differences(which):
    rng = np.random.default_rng(4)
    if which == "fex":
        prob = calogero(3)
        tpl = fex.Template.many_body("B(P,R2)", 3)
        ans = fex.FexAnsatz(tpl, [4, 0, 1], [1.6, 0.1, -0.65, 0.0], prob)
        x = rng.normal(size=(500, 3))
    else:
        form = "log" if which == "pade_product" else "rayleigh"
        prob = fex.Problem.many_body(
            3, 3, one_body=lambda r: r**2 / 2, pair=lambda r: 1 / r, form=form
        )
        if form == "log":
            tpl = fex.Template.many_body("B(R2,P)", 3, 3)
            fa = fex.FexAnsatz(tpl, [1, 0, 1], [-0.4, 0.0, 0.2, 0.0], prob, pin_redundant=False)
        else:
            tpl = fex.Template.many_body("U(R2)", 3, 3)
            fa = fex.FexAnsatz(tpl, [1, 3], [-0.4, 0.1, 1.2, 0.3], prob, pin_redundant=False)
        ans = fa * fex.PadeJastrow(3, 3, b=0.7, cusp=False, a=(0.3,))
        x = rng.normal(size=(500, 9))
    vfn = V._potential_fn(prob)
    th0 = ans.params
    el = V.local_energy(ans, vfn, x)
    _, gv, _ = ans.jets(x)
    m = x.shape[0]
    mean_del = ans.jet_vjp(x, np.zeros(m), np.full(m, -0.5 / m), -gv / m)  # <dE_L/dtheta>
    for weight in (0.0, 1.0, 0.3):
        g, _, _ = V.vmc_gradient(ans, x, el, weight)
        if weight < 1.0:
            # The energy estimator drops <dE_L/dtheta> (zero in expectation
            # under |psi|^2 by hermiticity); on fixed samples add it back.
            g = g + (1 - weight) * mean_del
        h = 1e-6
        fd = np.array(
            [
                (
                    _reweighted(ans, vfn, x, th0 + h * u, weight)
                    - _reweighted(ans, vfn, x, th0 - h * u, weight)
                )
                / (2 * h)
                for u in np.eye(len(th0))
            ]
        )
        assert np.allclose(g, fd, rtol=1e-5, atol=1e-6 * max(1.0, np.abs(fd).max()))


# ---------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------


def test_reblock_recovers_ar1_error():
    rng = np.random.default_rng(5)
    phi, n = 0.9, 2**16
    eps = rng.normal(size=n)
    y = np.empty(n)
    y[0] = eps[0]
    for k in range(1, n):
        y[k] = phi * y[k - 1] + eps[k]
    rb = fex.reblock(y)
    # AR(1): var = 1/(1-phi^2), tau_int = (1+phi)/(2(1-phi)) = 9.5
    true_err = math.sqrt((1 / (1 - phi**2)) * (1 + phi) / (1 - phi) / n)
    assert rb["converged"]
    assert 0.7 * true_err < rb["error"] < 1.3 * true_err
    assert 6 < rb["tau"] < 14
    naive = y.std(ddof=1) / math.sqrt(n)
    assert rb["error"] > 3 * naive


def test_reblock_refuses_one_sample():
    with pytest.raises(fex.FexError) as ei:
        fex.reblock([1.0])
    assert ei.value.code == "E-MB-150"


# ---------------------------------------------------------------------------
# sampling and optimisation (statistical, checked within error bars)
# ---------------------------------------------------------------------------


def moshinsky(lam=4.0):
    # Moshinsky (1968): V = (r1^2 + r2^2)/2 + lam r12^2/2; normal modes give
    # E = 3/2 (1 + sqrt(1 + 2 lam)) = 6 at lam = 4, psi = exp(-(R^2 + 3 r^2)/2)
    # with R, r = (r1 +- r2)/sqrt(2), i.e. v = -sum|x_m|^2/2 - r12^2/2.
    return fex.Problem.many_body(2, 3, one_body=lambda r: r**2 / 2, pair=lambda r: lam * r**2 / 2)


@pytest.mark.parametrize("method", ["metropolis", "langevin"])
def test_samplers_reproduce_a_non_eigenstate_energy(method):
    # Trial psi = exp(-a sum|x|^2) for the 3D oscillator V = sum|x|^2/2:
    # <E> = N D (a/2 + 1/(8a)) per the virial-free closed form (D = 3).
    prob = fex.Problem.many_body(2, 3, one_body=lambda r: r**2 / 2)
    tpl = fex.Template.many_body("R2", 2, 3)
    a = 0.35
    fa = fex.FexAnsatz(tpl, [1], [-a, 0.0], prob)
    est = fex.vmc_energy(
        fa, prob, walkers=400, burn_in=100, steps=100, method=method, rng=np.random.default_rng(6)
    )
    exact = 2 * 3 * (a / 2 + 1 / (8 * a))
    assert abs(est.energy - exact) < 5 * est.error + 1e-12
    assert est.error > 0
    assert est.variance > 0
    assert 0.3 < est.acceptance < 0.9


def test_energy_optimisation_reaches_moshinsky_ground_state():
    prob = moshinsky()
    tpl = fex.Template.many_body("B(R2,P2)", 2, 3)
    fa = fex.FexAnsatz(tpl, [1, 0, 1], [-0.3, 0.0, -0.8, 0.0], prob)
    fit = fex.vmc_optimize(
        fa, prob, iterations=40, walkers=256, steps=8, final_steps=60, rng=np.random.default_rng(7)
    )
    assert abs(fit.energy - 6.0) < max(5 * fit.error, 1e-6)
    assert fit.estimate.variance < 1e-3
    assert fit.status == "statistical"
    th = fit.ansatz.full_theta
    assert abs(th[0] + 0.5) < 0.02
    assert abs(th[2] + 0.5) < 0.02


def test_vmc_search_finds_and_finalize_proves_calogero():
    n, lam = 3, 2.0
    prob = calogero(n, lam, loss="vmc")
    tpl = fex.Template.many_body("B(P,R2)", n)
    res = fex.solve_many_body(
        tpl, prob, rounds=2, walkers=128, steps=30, rng=np.random.default_rng(8)
    )
    assert tpl.describe(res.e) == "(P[log] + R2[id])"
    assert abs(res.vmc.energy - (n / 2 + lam * n * (n - 1) / 2)) < 1e-8
    fin = fex.finalize_many_body(res, prob)
    assert fin["verification"]["status"] == "exactly_verified"
    assert str(fin["energy"]) == "15/2"


def test_hooke_search_recovers_exact_closed_form():
    prob = fex.Problem.many_body(
        2, 3, one_body=lambda r: r**2 / 8, pair=lambda r: 1 / r, loss="vmc"
    )
    tpl = fex.Template.many_body("B(U(P),R2)", 2, 3, unary=["id", "sq", "exp", "log"], binary=["+"])
    res = fex.solve_many_body(
        tpl, prob, rounds=2, walkers=128, steps=30, rng=np.random.default_rng(9)
    )
    assert tpl.describe(res.e) == "(log(P[id]) + R2[id])"
    assert abs(res.vmc.energy - 2.0) < 1e-8
    fin = fex.finalize_many_body(res, prob, verify=False)
    assert str(fin["expr"]).startswith("(log((1 + (1/2 *")
    # the exact check proves H psi = 2 psi: the pair group is reduced modulo
    # (sqrt Q)^2 = Q for the distance r12 = sqrt(Q)
    fin = fex.finalize_many_body(res, prob)
    assert fin["verification"]["status"] == "exactly_verified"
    assert fin["exact"]
    assert str(fin["energy"]) == "2"


def test_hooke_log_form_radical_reduction_is_sound():
    from alkahest._fex_many_body import verify_log_form

    prob = fex.Problem.many_body(2, 3, one_body=lambda r: r**2 / 8, pair=lambda r: 1 / r)
    x = list(prob.x)
    r12 = ak.sqrt(sum((x[i] - x[i + 3]) ** 2 for i in range(3)))
    gauss = sum(xi**2 for xi in x) / 4
    good = verify_log_form(ak.log(1 + r12 / 2) - gauss, prob)
    assert good["status"] == "exactly_verified"
    assert str(good["energy"]) == "2"
    assert verify_log_form(ak.log(1 + r12 / 2) - gauss, prob, 2)["status"] == "exactly_verified"
    # a wrong cusp (1/3 instead of 1/2) is not an eigenfunction: never proved
    bad = verify_log_form(ak.log(1 + r12 / 3) - gauss, prob)
    assert bad["status"] != "exactly_verified"
    assert bad["energy"] is None
    # a wrong energy is not proved either
    assert verify_log_form(ak.log(1 + r12 / 2) - gauss, prob, 3)["status"] != "exactly_verified"


def test_cusp_penalty_drives_orbital_exponent_to_nuclear_charge():
    he = fex.Problem.many_body(2, 3, one_body=lambda r: -2 / r, pair=lambda r: 1 / r)
    tr = fex.Template.many_body("R", 2, 3)
    ans = fex.FexAnsatz(tr, [1], [-1.6, 0.0], he) * fex.PadeJastrow(2, 3, b=0.5)
    fit = fex.vmc_optimize(
        ans,
        he,
        iterations=30,
        walkers=256,
        steps=5,
        final_steps=20,
        rng=np.random.default_rng(10),
        cusps=[("nucleus", 0, (0, 0, 0), -2.0), ("nucleus", 1, (0, 0, 0), -2.0)],
        cusp_weight=50.0,
    )
    assert abs(fit.ansatz.factors[0].full_theta[0] + 2.0) < 0.05


# ---------------------------------------------------------------------------
# Kato cusps
# ---------------------------------------------------------------------------


def test_cusp_coefficients():
    c = fex.cusp_coefficient
    assert c("pair", 3) == Fraction(1, 2)
    assert c("pair", 3, same_spin=True) == Fraction(1, 4)
    assert c("pair", 2) == 1
    assert c("pair", 2, same_spin=True) == Fraction(1, 3)
    assert c("nucleus", 3, Z=2) == -2
    assert c("nucleus", 2, Z=1) == -2
    with pytest.raises(fex.FexError) as ei:
        c("pair", 1)
    assert ei.value.code == "E-MB-154"


@pytest.mark.parametrize("dim", [2, 3, 4])
@pytest.mark.parametrize("l", [0, 1])
def test_cusp_coefficient_cancels_the_coulomb_singularity(dim, l):  # noqa: E741
    # Radial equation of a pair (reduced mass mu = 1/2, interaction +1/r):
    # -(1/2mu)(R'' + (2l + D - 1) R'/r) + R/r = E R with R = 1 + c r + ...
    # The 1/r terms cancel iff c = cusp_coefficient.
    pool = ak.ExprPool()
    r = pool.symbol("r", ak.Domain.Positive)
    c = fex.cusp_coefficient("pair", dim, same_spin=bool(l))
    cc = pool.integer(c.numerator) / pool.integer(c.denominator)
    R = pool.integer(1) + cc * r
    dR = ak.diff(R, r)
    dR = getattr(dR, "value", dR)
    ddR = ak.diff(dR, r)
    ddR = getattr(ddR, "value", ddR)
    lhs = -(ddR + pool.integer(2 * l + dim - 1) * dR / r) + R / r
    lim = ak.limit(r * lhs, r, pool.integer(0), dir="+").value
    assert str(lim) == "0"


def _he_coords():
    pool = ak.ExprPool()
    x = [pool.symbol(f"x{i}") for i in range(6)]
    r1 = ak.sqrt(x[0] ** 2 + x[1] ** 2 + x[2] ** 2)
    r2 = ak.sqrt(x[3] ** 2 + x[4] ** 2 + x[5] ** 2)
    r12 = ak.sqrt((x[0] - x[3]) ** 2 + (x[1] - x[4]) ** 2 + (x[2] - x[5]) ** 2)
    return pool, x, r1, r2, r12


def test_cusp_conditions_exact():
    pool, x, r1, r2, r12 = _he_coords()
    half = pool.integer(1) / pool.integer(2)
    # Hooke: log(1 + r12/2) - (r1^2 + r2^2)/4 satisfies the e-e cusp
    v = ak.log(pool.integer(1) + r12 * half) - sum(
        (xi**2 for xi in x[1:]), x[0] ** 2
    ) / pool.integer(4)
    (rec,) = fex.cusp_conditions(v, x, (2, 3))
    assert rec["status"] == "satisfied"
    assert rec["exact"]
    # Helium Slater-Jastrow with Z = 2 and a Pade pair factor: all three cusps
    v2 = -2 * (r1 + r2) + r12 / (2 * (1 + r12 * pool.integer(3) / pool.integer(10)))
    recs = fex.cusp_conditions(v2, x, (2, 3), nuclei=[((0, 0, 0), 2)])
    assert [r["status"] for r in recs] == ["satisfied"] * 3
    # Screened hydrogenic: both kinds violated, with the exact actual values
    v3 = -pool.integer(27) / pool.integer(16) * (r1 + r2)
    recs = fex.cusp_conditions(v3, x, (2, 3), nuclei=[((0, 0, 0), 2)])
    assert [r["status"] for r in recs] == ["violated"] * 3
    assert str(recs[1]["actual"]) == "-27/16"
    # Same-spin pair needs 1/4, not 1/2
    (rec,) = fex.cusp_conditions(v2, x, (2, 3), spins=[1, 1])
    assert rec["status"] == "violated"
    assert rec["required"] == Fraction(1, 4)


def test_cusp_conditions_refuse_bad_input():
    _pool, x, *_ = _he_coords()
    with pytest.raises(fex.FexError) as ei:
        fex.cusp_conditions(x[0], x, (2, 3), pairs=[(1, 0)])
    assert ei.value.code == "E-MB-154"
    with pytest.raises(fex.FexError) as ei:
        fex.cusp_conditions(x[0], x[:5], (2, 3))
    assert ei.value.code == "E-MB-154"


# ---------------------------------------------------------------------------
# refusals and plumbing
# ---------------------------------------------------------------------------


def test_bad_options_refused():
    prob, fa = calogero_exact(3)
    for kw, code in (
        ({"method": "gibbs"}, "E-MB-150"),
        ({"walkers": 0}, "E-MB-150"),
        ({"target_acceptance": 1.5}, "E-MB-150"),
    ):
        with pytest.raises(fex.FexError) as ei:
            fex.vmc_energy(fa, prob, **kw)
        assert ei.value.code == code
    with pytest.raises(fex.FexError) as ei:
        fex.vmc_optimize(fa, prob, loss="entropy")
    assert ei.value.code == "E-MB-150"
    with pytest.raises(fex.FexError) as ei:
        fex.vmc_optimize(fa, prob, optimizer="lbfgs")
    assert ei.value.code == "E-MB-150"
    with pytest.raises(ValueError):
        fex.Problem.many_body(2, 1, loss="bogus")
    with pytest.raises(ValueError):
        fex.Problem.many_body(2, 1, loss="vmc", form="rayleigh")


def test_ansatz_mismatch_refused():
    prob = calogero(3)
    tpl = fex.Template.many_body("B(P,R2)", 4)
    with pytest.raises(fex.FexError) as ei:
        fex.FexAnsatz(tpl, [4, 0, 1], [2.0, 0.0, -0.5, 0.0], prob)
    assert ei.value.code == "E-MB-151"
    with pytest.raises(fex.FexError) as ei:
        fex.PadeJastrow(2, 3) * fex.PadeJastrow(3, 3)
    assert ei.value.code == "E-MB-151"


def test_sampler_refuses_unstartable_wavefunction():
    dead = fex.FixedFactor(
        lambda p: (np.full(p.shape[0], -np.inf), np.zeros(p.shape), np.zeros(p.shape[0])), 2, 3
    )
    with pytest.raises(fex.FexError) as ei:
        fex.Sampler(dead, 8)
    assert ei.value.code == "E-MB-152"


def test_fixed_factor_from_a_slater_jastrow_style_evaluator():
    # Anything with .evaluate(points (B, N, D)) -> log_abs, grad_log, lap_over_psi.
    class Vals:
        def __init__(self, p):
            self.log_abs = -0.5 * (p**2).sum(axis=(1, 2))
            self.grad_log = -p
            self.lap_over_psi = (p**2).sum(axis=(1, 2)) - p.shape[1] * p.shape[2]

    class Ev:
        n_particles, dim = 2, 3

        def evaluate(self, p):
            return Vals(p)

    ff = fex.FixedFactor.from_slater_jastrow(Ev())
    x = np.random.default_rng(11).normal(size=(5, 6))
    _v, g, lap = ff.jets(x)
    assert np.allclose(g, -x)
    assert np.allclose(lap, -6.0)
    prob = fex.Problem.many_body(2, 3, one_body=lambda r: r**2 / 2)
    assert np.allclose(fex.local_energy(ff, prob, x), 3.0)


# ---------------------------------------------------------------------------
# Fermions through the compiled Slater–Jastrow evaluator
# ---------------------------------------------------------------------------


def _sj_evaluator():
    try:
        from alkahest.experimental import SlaterJastrowEvaluator
    except ImportError:  # pragma: no cover - build without the many-body layer
        pytest.skip("build without SlaterJastrowEvaluator")
    return SlaterJastrowEvaluator


def test_fermions_in_a_trap_through_slater_jastrow_evaluator():
    # N spinless fermions in a 1-D harmonic trap: the Slater determinant of
    # the N lowest oscillator orbitals is exact, E0 = N^2/2.
    sje = _sj_evaluator()
    pool = ak.ExprPool()
    x = pool.symbol("x")
    g = ak.exp(-(x**2) / 2)
    herm = [pool.integer(1), 2 * x, 4 * x**2 - 2, 8 * x**3 - 12 * x]
    ff = fex.FixedFactor.from_slater_jastrow(sje([h * g for h in herm], [], [x]))
    prob = fex.Problem.many_body(4, 1, one_body=lambda r: r**2 / 2)
    pts = np.random.default_rng(3).normal(size=(64, 4))
    assert np.allclose(fex.local_energy(ff, prob, pts), 8.0, atol=1e-9)
    est = fex.vmc_energy(ff, prob, walkers=64, burn_in=20, steps=10, rng=np.random.default_rng(4))
    assert est.energy == pytest.approx(8.0, abs=1e-9)
    assert est.variance < 1e-18


def test_slater_jastrow_factor_agrees_with_fex_ansatz_for_helium():
    # The same helium trial e^{-2(r1+r2)} x Pade-Jastrow, once through the
    # compiled Slater-Jastrow evaluator and once through a FEX R-leaf: the
    # local energies agree pointwise (a deterministic check, no sampling).
    sje = _sj_evaluator()
    pool = ak.ExprPool()
    o = [pool.symbol(s) for s in ("x", "y", "z")]
    phi = ak.exp(-2 * ak.sqrt(o[0] ** 2 + o[1] ** 2 + o[2] ** 2))
    he = fex.Problem.many_body(2, 3, one_body=lambda r: -2 / r, pair=lambda r: 1 / r)
    jas = fex.PadeJastrow(2, 3, b=0.4, spins=[1, -1])
    sj = fex.FixedFactor.from_slater_jastrow(sje([phi], [phi], o)) * jas
    tr = fex.Template.many_body("R", 2, 3)
    fx = fex.FexAnsatz(tr, [1], [-2.0, 0.0], he, fixed={0: -2.0}) * jas
    pts = np.random.default_rng(5).normal(size=(200, 6))
    a, b = fex.local_energy(sj, he, pts), fex.local_energy(fx, he, pts)
    assert np.allclose(a, b, rtol=1e-10, atol=1e-10)
