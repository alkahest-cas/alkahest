"""FEX many-body leaves: ``R``, ``R2`` (``Σ_m φ(|x_m|)``, ``Σ_m φ(|x_m|²)``) and
``P``, ``P2`` (``Σ_{i<j} φ(r_ij)``, ``Σ_{i<j} φ(r_ij²)``) for ``N`` particles
in ``D`` dimensions.

Checks:

* the template API (``particles=``, ``Template.many_body``, ``leaf_kinds``,
  parameter layout, refusals);
* fused ``u, ∇u, Δu`` against finite differences, and permutation / rotation
  invariance;
* ``Problem.many_body``: the Calogero–Moser and Moshinsky ground states are
  exact zeros of the log form, with the closed-form energies; a search
  recovers Calogero–Moser and ``finalize_many_body`` snaps and verifies it
  at the fitted ``N``;
* the Rayleigh form gives ``2E``;
* coincident particles score ``+inf``;
* the per-point hooks (``jet_vjp``, ``value_jacobian``);
* the PyTorch evaluator agrees with the Rust one (skipped without torch).
"""

from __future__ import annotations

import math

import pytest

np = pytest.importorskip("numpy")

from alkahest import fex  # noqa: E402  (needs numpy)


def _rng(seed=0):
    return np.random.default_rng(seed)


def calogero(n, omega=1.0, lam=2.0, form="log"):
    g = lam * (lam - 1)
    return fex.Problem.many_body(
        n,
        1,
        one_body=lambda r: omega**2 * r**2 / 2,
        pair=lambda r: g / r**2,
        form=form,
    )


def calogero_energy(n, omega=1.0, lam=2.0):
    return omega * n / 2 + omega * lam * n * (n - 1) / 2


def test_template_api():
    t = fex.Template.many_body("B(P,R2)", 5, 3)
    assert t.dim == 15
    assert t.particles == (5, 3)
    assert t.leaf_kinds == ["P", None, "R2"]
    assert t.n_params == 4
    assert t.describe([fex.MANY_BODY_UNARY.index("log"), 0, 1]) == "(P[log] + R2[id])"
    t2 = fex.Template("B(L,P2)", ["0", "id"], ["+"], particles=(3, 2))
    assert t2.dim == 6
    assert t2.param_offsets == [0, 7, 7]
    assert "particles=(3, 2)" in repr(t2)
    with pytest.raises(fex.FexError) as ei:
        fex.Template("B(P,L)", ["0", "id"], ["+"], dim=4)
    assert ei.value.code == "E-FEX-001"
    with pytest.raises(fex.FexError):
        fex.Template("P", ["id"], ["+"], dim=5, particles=(2, 2))
    # the existing default still works
    assert fex.Template("depth2_sub").dim == 1


def test_jets_match_finite_differences_and_invariance():
    n, d = 4, 3
    t = fex.Template.many_body("U(B(P,R2))", n, d, unary=["0", "id", "sq", "exp", "sin", "tanh"])
    rng = _rng(1)
    x = fex.sample_particles(3, n, d, min_distance=0.3, rng=rng)
    prob = fex.Problem.many_body(n, d, one_body=lambda r: r**2 / 2)
    ev = fex.Evaluator(t, prob, x)
    e = [3, 0, 4, 5]  # tanh(P[exp] + R2[sin])
    th = np.array([0.3, 0.1, -0.2, 0.4, 0.9, 0.05])
    u, g, lap = ev.jets(e, th, x)
    h = 1e-4
    for p in range(len(x)):
        gfd = np.zeros(n * d)
        lfd = 0.0
        for i in range(n * d):
            xp, xm = x[p].copy(), x[p].copy()
            xp[i] += h
            xm[i] -= h
            up = ev.jets(e, th, xp[None])[0][0]
            um = ev.jets(e, th, xm[None])[0][0]
            gfd[i] = (up - um) / (2 * h)
            lfd += (up - 2 * u[p] + um) / h**2
        assert np.allclose(g[p], gfd, atol=1e-7)
        assert abs(lap[p] - lfd) < 1e-5
    # permutation and rotation invariance
    q = x[0].reshape(n, d)
    perm = q[[2, 0, 3, 1]].ravel()
    a = 0.7
    rot = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    rotated = (q @ rot.T).ravel()
    u2 = ev.jets(e, th, np.stack([perm, rotated]))[0]
    assert np.allclose(u2, u[0], rtol=1e-13)


@pytest.mark.parametrize("n", [3, 6, 10])
def test_calogero_ground_state_exact_zero(n):
    prob = calogero(n)
    t = fex.Template.many_body("B(P,R2)", n, 1, unary=["0", "id", "log"], binary=["+"])
    x = fex.sample_particles(400, n, 1, scale=1.0, min_distance=0.05, rng=_rng(n))
    ev = fex.Evaluator(t, prob, x)
    e = [2, 0, 1]
    th = [2.0, 0.0, -0.5, 0.0]
    assert ev.loss(e, th) < 1e-20
    en = fex.many_body_energy(ev, e, th)
    assert abs(en["energy"] - calogero_energy(n)) < 1e-9 * calogero_energy(n)
    assert en["std"] < 1e-8
    res = fex.fit(ev, e, [1.5, 0.3, -0.2, 0.1], rng=_rng(0))
    assert res.loss < 1e-20
    assert abs(res.theta[0] - 2.0) < 1e-9
    assert abs(res.theta[2] + 0.5) < 1e-9


def test_moshinsky_ground_state_exact_zero():
    n, d, omega, k = 4, 3, 1.0, 0.5
    prob = fex.Problem.many_body(
        n, d, one_body=lambda r: omega**2 * r**2 / 2, pair=lambda r: k * r**2 / 2
    )
    big = math.sqrt(omega**2 + k * n)
    t = fex.Template.many_body("B(P2,R2)", n, d, unary=["0", "id"], binary=["+"])
    x = fex.sample_particles(300, n, d, rng=_rng(2))
    ev = fex.Evaluator(t, prob, x)
    th = [-(big - omega) / (2 * n), 0.0, -omega / 2, 0.0]
    assert ev.loss([1, 0, 1], th) < 1e-20
    en = fex.many_body_energy(ev, [1, 0, 1], th)
    assert abs(en["energy"] - d / 2 * (omega + (n - 1) * big)) < 1e-10


def test_rayleigh_form_gives_twice_the_energy():
    n = 3
    prob = calogero(n, form="rayleigh")
    assert prob.loss == "rayleigh"
    # u = Π r_ij^λ e^{−Σx²/2} = exp(λ P[log] − ½ R2[id]): an exp root.
    t = fex.Template.many_body("U(B(P,R2))", n, 1, unary=["0", "id", "log", "exp"], binary=["+"])
    x = fex.sample_particles(4000, n, 1, scale=1.2, min_distance=0.02, rng=_rng(3))
    ev = fex.Evaluator(t, prob, x)
    th = [2.0, 0.0, -0.5, 0.0, 1.0, 0.0]
    e = [2, 0, 1, 3]
    q = ev.loss(e, th)
    # The Monte Carlo quotient is not exact, but the local energy is
    # constant for the true ground state, so E_L(x) = E at every point and
    # the quotient's value is E·2 up to the sampling of ∫|∇u|² vs ∫u²·E_L.
    en = fex.many_body_energy(ev, e, th)
    assert math.isfinite(q)
    assert abs(en["energy"] - q / 2) < 1e-12
    assert abs(en["energy"] - calogero_energy(n)) / calogero_energy(n) < 0.2


def test_coincident_particles_score_infinity():
    n = 3
    prob = calogero(n)
    t = fex.Template.many_body("B(P,R2)", n, 1, unary=["0", "id", "log"], binary=["+"])
    x = fex.sample_particles(20, n, 1, min_distance=0.1, rng=_rng(4))
    x[7, 2] = x[7, 0]
    ev = fex.Evaluator(t, prob, x)
    assert ev.loss([2, 0, 1], [2.0, 0.0, -0.5, 0.0]) == math.inf
    loss, grad = ev.loss_and_grad([2, 0, 1], [2.0, 0.0, -0.5, 0.0])
    assert loss == math.inf
    assert not grad.any()


def test_per_point_hooks():
    n, d = 3, 2
    t = fex.Template.many_body("U(B(P,R2))", n, d, unary=["0", "id", "exp", "sin"])
    x = fex.sample_particles(50, n, d, min_distance=0.2, rng=_rng(5))
    prob = fex.Problem.many_body(n, d, one_body=lambda r: r**2 / 2)
    ev = fex.Evaluator(t, prob, x)
    e = [2, 0, 1, 3]
    th = np.array([0.2, 0.1, -0.3, 0.05, 0.7, 0.1])
    vj = ev.value_jacobian(e, th, x)
    assert vj.shape == (50, 6)
    h = 1e-6
    for k in range(6):
        tp, tm = th.copy(), th.copy()
        tp[k] += h
        tm[k] -= h
        fd = (ev.jets(e, tp, x)[0] - ev.jets(e, tm, x)[0]) / (2 * h)
        assert np.allclose(vj[:, k], fd, atol=1e-7)

    # local-energy gradient: seeds (0, −½, −∇v), against finite differences
    def mean_el(t_):
        return fex.many_body_energy(ev, e, t_)["energy"]

    _u, g, _lap = ev.jets(e, th, x)
    seeds = np.concatenate([np.zeros((50, 1)), np.full((50, 1), -0.5), -g], axis=1) / 50
    got = ev.jet_vjp(e, th, x, seeds)
    for k in range(6):
        tp, tm = th.copy(), th.copy()
        tp[k] += h
        tm[k] -= h
        fd = (mean_el(tp) - mean_el(tm)) / (2 * h)
        assert abs(got[k] - fd) < 1e-6 * (1 + abs(fd))


def test_search_recovers_and_finalize_verifies_calogero():
    n = 4
    prob = calogero(n)
    t = fex.Template.many_body("B(P,R2)", n, 1)
    x = fex.sample_particles(400, n, 1, min_distance=0.05, rng=_rng(6))
    res = fex.solve_many_body(t, prob, x, epochs=30, batch=64, rng=_rng(7))
    assert res.loss < 1e-20
    u = fex.MANY_BODY_UNARY
    assert t.canonical_key(res.e) == t.canonical_key([u.index("log"), 0, u.index("id")])
    out = fex.finalize_many_body(res, prob, template=t, points=x)
    assert out["exact"]
    assert str(out["energy"]) == str(int(calogero_energy(n)))
    assert out["verification"]["status"] == "exactly_verified"


def test_torch_evaluator_matches_rust():
    torch = pytest.importorskip("torch")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    n, d = 4, 2
    t = fex.Template.many_body(
        "B(U(B(P,R2)),L)", n, d, unary=["0", "id", "sq", "exp", "log", "tanh"]
    )
    prob = fex.Problem.many_body(n, d, one_body=lambda r: r**2 / 2, pair=lambda r: 1 / (1 + r**2))
    x = fex.sample_particles(200, n, d, min_distance=0.2, rng=_rng(8))
    ev = fex.Evaluator(t, prob, x)
    tev = fex.TorchEvaluator(t, prob, x, device=device)
    rng = _rng(9)
    es = t.random_skeletons(64, rng)
    th = t.init_params(64, rng, scale=0.3)
    a = ev.loss(es, th)
    b = tev.loss(es, th)
    fin = np.isfinite(a)
    assert fin.sum() > 10
    assert np.array_equal(fin, np.isfinite(b))
    assert np.allclose(a[fin], b[fin], rtol=1e-10, atol=1e-12)
    ga = ev.loss_and_grad(es, th)[1]
    gb = tev.loss_and_grad(es, th)[1]
    for i in np.where(fin)[0]:
        scale = max(1.0, float(np.abs(ga[i]).max()))
        assert np.abs(ga[i] - gb[i]).max() <= 1e-8 * scale, t.describe(es[i])


def test_solve_skips_exact_by_cancellation_candidates():
    # With this seed the search stops on (P[id] * R2[0]) with parameters of
    # order 1e15, whose centred loss cancels to 0.0 in floating point.
    n = 6
    prob = calogero(n)
    tpl = fex.Template.many_body("B(P,R2)", n, 1)
    rng = np.random.default_rng(n)
    pts = fex.sample_particles(400, n, 1, min_distance=0.05, rng=rng)
    res = fex.solve_many_body(tpl, prob, pts, epochs=30, batch=32, rng=rng)
    assert np.max(np.abs(res.theta)) <= 1e4
    out = fex.finalize_many_body(res, prob, template=tpl, points=pts)
    assert out["exact"]
    assert str(out["energy"]) == "33"


def _finalized(mk, shape, d, ns):
    out = []
    for n in ns:
        prob = mk(n)
        tpl = fex.Template.many_body(shape, n, d)
        rng = np.random.default_rng(100 + n)
        pts = fex.sample_particles(300, n, d, min_distance=0.05, rng=rng)
        res = fex.solve_many_body(tpl, prob, pts, epochs=30, batch=32, rng=rng)
        out.append((prob, fex.finalize_many_body(res, prob, template=tpl, points=pts)))
    return out


def test_lift_proves_calogero_for_every_n():
    akx = pytest.importorskip("alkahest.experimental")
    if not hasattr(akx, "verify_many_body"):
        pytest.skip("build without the symbolic-N many-body layer")
    lifted = fex.lift_many_body(_finalized(calogero, "B(P,R2)", 1, range(3, 7)))
    assert lifted["status"] == "exactly_verified"
    assert lifted["families"]["P[log] weight"]["P"] == [2]
    assert lifted["families"]["energy"]["P"] == [0, -0.5, 1]  # E = N² − N/2
    # negative control: the same ψ and V with E + 1 is not proved
    sy = lifted["symbols"]
    bad = akx.verify_many_body(
        lifted["psi"], lifted["potential"], lifted["energy"] + 1, sy["x"], sy["N"], dim=sy["dim"]
    )
    assert bad["status"] != "exactly_verified"


def test_lift_proves_coupled_oscillators_for_every_n():
    akx = pytest.importorskip("alkahest.experimental")
    if not hasattr(akx, "verify_many_body"):
        pytest.skip("build without the symbolic-N many-body layer")

    def osc(n):
        return fex.Problem.many_body(n, 3, one_body=lambda r: r**2 / 2, pair=lambda r: r**2 / 2)

    # E₀ = 3/2 + 3/2 (N−1)√(N+1): S has degree 3, and √(N+1) is rational at
    # N = 3, so N = 2…7 gives the five irrational points a cubic needs.
    lifted = fex.lift_many_body(_finalized(osc, "B(P2,R2)", 3, range(2, 8)))
    assert lifted["status"] == "exactly_verified"
    fam = lifted["families"]["P2[id] weight"]  # (1/2 − ½√(N+1))/N
    assert fam["k"] == 1
    assert fam["sign"] == -1
    assert fam["S"] == [0.25, 0.25]


def test_lift_refuses_mixed_skeletons_and_too_few_points():
    from fractions import Fraction

    from alkahest._fex_finalize import Const
    from alkahest._fex_many_body_lift import guess_family

    # three points cannot confirm a quadratic: no family
    vals = {n: Const.rational(Fraction(n * n + 1)) for n in (3, 4, 5)}
    assert guess_family(vals) is None
    vals[6] = Const.rational(Fraction(37))
    assert guess_family(vals)["P"] == [1, 0, 1]
    vals[7] = Const.rational(Fraction(51))  # 7² + 1 = 50
    assert guess_family(vals) is None
