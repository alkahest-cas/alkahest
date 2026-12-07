use super::closed::{Basis, Closed};
use super::exact_hylleraas::{test_i_region, test_y, test_y_unequal};
use super::*;
use crate::kernel::{Domain, ExprId, ExprPool};

fn q(n: i64, d: i64) -> Rational {
    Rational::from((n, d))
}

fn r(pool: &ExprPool, n: i64, d: i64) -> ExprId {
    pool.rational(n, d)
}

fn exp(pool: &ExprPool, e: ExprId) -> ExprId {
    pool.func("exp", vec![e])
}

fn neg(pool: &ExprPool, e: ExprId) -> ExprId {
    pool.mul(vec![pool.integer(-1), e])
}

fn sq(pool: &ExprPool, e: ExprId) -> ExprId {
    pool.pow(e, pool.integer(2))
}

fn exact_opts() -> EnergyOptions {
    EnergyOptions {
        tier: TierRequest::Exact,
        ..EnergyOptions::default()
    }
}

fn contains(b: &EnergyBound, e: f64) -> bool {
    b.lower <= e && e <= b.upper
}

#[test]
fn closed_exact_ratio() {
    let mut a = Closed::zero();
    a.add_term(Basis::SqrtPiOver(q(1, 2)), q(3, 1));
    let b = a.scale(&q(2, 1));
    assert_eq!(a.exact_ratio(&b), Some(q(1, 2)));
}

#[test]
fn harmonic_oscillator_1d_exact() {
    let pool = ExprPool::new();
    let x = pool.symbol("x", Domain::Real);
    let psi = exp(
        &pool,
        neg(&pool, pool.mul(vec![r(&pool, 1, 2), sq(&pool, x)])),
    );
    let v = pool.mul(vec![r(&pool, 1, 2), sq(&pool, x)]);
    let p = TrialProblem::new(psi, vec![x], v);
    let m = energy_moments(&pool, &p, &exact_opts()).unwrap();
    assert_eq!(m.exact_h_mean, Some(q(1, 2)));
    assert_eq!(m.exact_h2_mean, Some(q(1, 4)));
    let t = temple_bound(&pool, &p, None, &exact_opts()).unwrap();
    assert_eq!(t.exact_lower, Some(q(1, 2)));
    assert_eq!(t.e1.as_ref().unwrap().exact, Some(q(3, 2)));
    let w = weinstein_bound(&pool, &p, &exact_opts()).unwrap();
    assert!(w.width() < 1e-60);
}

#[test]
fn harmonic_oscillator_wrong_width() {
    let pool = ExprPool::new();
    let x = pool.symbol("x", Domain::Real);
    // psi = exp(-(2/5) x^2): R = a/2 + 1/(8a) = 41/80
    let psi = exp(
        &pool,
        neg(&pool, pool.mul(vec![r(&pool, 2, 5), sq(&pool, x)])),
    );
    let v = pool.mul(vec![r(&pool, 1, 2), sq(&pool, x)]);
    let p = TrialProblem::new(psi, vec![x], v);
    let up = rayleigh_bound(&pool, &p, &exact_opts()).unwrap();
    assert_eq!(up.exact_upper, Some(q(41, 80)));
    let t = temple_bound(&pool, &p, None, &exact_opts()).unwrap();
    assert!(contains(&t, 0.5), "{} {}", t.lower, t.upper);
    let w = weinstein_bound(&pool, &p, &exact_opts()).unwrap();
    assert!(contains(&w, 0.5));
}

#[test]
fn hydrogen_radial_exact() {
    let pool = ExprPool::new();
    let rr = pool.symbol("r", Domain::Real);
    let v = neg(&pool, pool.pow(rr, pool.integer(-1)));
    for (a, expect) in [(q(1, 1), q(-1, 2)), (q(9, 10), q(81, 200) - q(9, 10))] {
        let psi = exp(
            &pool,
            neg(
                &pool,
                pool.mul(vec![
                    r(
                        &pool,
                        a.numer().to_i64().unwrap(),
                        a.denom().to_i64().unwrap(),
                    ),
                    rr,
                ]),
            ),
        );
        let mut p = TrialProblem::new(psi, vec![rr], v);
        p.coords = Coordinates::Radial { dim: 3 };
        let m = energy_moments(&pool, &p, &exact_opts()).unwrap();
        assert_eq!(m.exact_h_mean, Some(expect.clone()));
        let t = temple_bound(&pool, &p, None, &exact_opts()).unwrap();
        assert!(contains(&t, -0.5), "a={a}: [{}, {}]", t.lower, t.upper);
    }
    // Gaussian trial: E(c) = 3c/2 - 2 sqrt(2c/pi); c = 8/(9 pi) is irrational, use c = 1/4
    let psi = exp(
        &pool,
        neg(&pool, pool.mul(vec![r(&pool, 1, 4), sq(&pool, rr)])),
    );
    let mut p = TrialProblem::new(psi, vec![rr], v);
    p.coords = Coordinates::Radial { dim: 3 };
    let m = energy_moments(&pool, &p, &exact_opts()).unwrap();
    let expect = 0.375 - 2.0 * (0.5f64 / std::f64::consts::PI).sqrt();
    assert!((m.h_mean.mid_f64() - expect).abs() < 1e-14);
    assert!(m.exact_h_mean.is_none());
}

#[test]
fn helium_screened_hydrogenic() {
    let pool = ExprPool::new();
    let r1 = pool.symbol("r1", Domain::Real);
    let r2 = pool.symbol("r2", Domain::Real);
    let r12 = pool.symbol("r12", Domain::Real);
    let inv = |e: ExprId| pool.pow(e, pool.integer(-1));
    let v = pool.add(vec![
        pool.mul(vec![pool.integer(-2), inv(r1)]),
        pool.mul(vec![pool.integer(-2), inv(r2)]),
        inv(r12),
    ]);
    let a = r(&pool, 27, 16);
    let psi = exp(&pool, neg(&pool, pool.mul(vec![a, pool.add(vec![r1, r2])])));
    let mut p = TrialProblem::new(psi, vec![r1, r2, r12], v);
    p.coords = Coordinates::Hylleraas;
    let m = energy_moments(&pool, &p, &exact_opts()).unwrap();
    assert_eq!(m.exact_h_mean, Some(q(-729, 256)));
    let t = temple_bound(&pool, &p, None, &exact_opts()).unwrap();
    let e_he = -2.903724377034;
    assert!(contains(&t, e_he), "[{}, {}]", t.lower, t.upper);
    // the symmetric trial gets Bazley's intermediate-problem eps1, which
    // lies above the comparison value -5/2 and below the true 2^1S -2.14597
    let e1 = t.e1.as_ref().unwrap().exact.clone().unwrap();
    assert!(e1 > q(-5, 2) && e1.to_f64() <= -2.145974, "{e1}");
    eprintln!(
        "bazley eps1 = {} ; temple [{}, {}]",
        e1.to_f64(),
        t.lower,
        t.upper
    );
    // <1/r12> = 5 alpha / 8
    let mut p2 = p.clone();
    p2.potential = inv(r12);
    p2.mass = Rational::from(1_000_000_000);
    let mut o = exact_opts();
    o.want_h2 = false;
    let m2 = energy_moments(&pool, &p2, &o).unwrap();
    let h = m2.exact_h_mean.unwrap();
    // kinetic part alpha^2 / mass, potential 5 alpha / 8
    let alpha = q(27, 16);
    let kin = Rational::from(&alpha * &alpha) / Rational::from(1_000_000_000);
    assert_eq!(h - kin, (5 * alpha) / 8);
}

#[test]
fn y_method_agrees_with_region_method() {
    for (p, qq, s) in [(1, 1, 1), (2, 0, 3), (0, 3, 0), (2, 2, 2), (1, 0, 4)] {
        let a = q(3, 2);
        let reg = test_i_region(p, qq, s, &a, &a);
        let nn = p + qq + s + 2;
        let fact = Rational::from(rug::Integer::from(rug::Integer::factorial(nn)));
        let y =
            test_y(p as i32, qq as i32, s as i32).scale(&(fact / super::poly::rpow(&a, nn + 1)));
        let mut c = Closed::zero();
        c.add_term(Basis::One, reg);
        assert_eq!(y, c, "p={p} q={qq} s={s}");
    }
}

/// `∫₀¹ f` by tanh–sinh quadrature (handles integrable endpoint
/// singularities such as `ln x`); test-only, used as an independent check.
fn tanh_sinh(f: impl Fn(f64) -> f64, a: f64, b: f64) -> f64 {
    let h = 1.0 / 64.0;
    let mut s = 0.0;
    for k in -400..=400 {
        let t = k as f64 * h;
        let u = std::f64::consts::FRAC_PI_2 * t.sinh();
        let x = u.tanh();
        let w = std::f64::consts::FRAC_PI_2 * t.cosh() / u.cosh().powi(2);
        // x in (−1, 1) → [a, b]; distances to the ends kept accurate
        let dl = (b - a) * 0.5 * (1.0 + x);
        let dr = (b - a) * 0.5 * (1.0 - x);
        if dl <= 0.0 || dr <= 0.0 {
            continue;
        }
        let xx = if dl < dr { a + dl } else { b - dr };
        let v = f(xx);
        if v.is_finite() {
            s += w * v;
        }
    }
    s * h * (b - a) * 0.5
}

#[test]
fn unequal_exponents_agree_with_region_method() {
    for (p, qq, s) in [
        (1, 1, 1),
        (2, 0, 3),
        (0, 3, 0),
        (2, 2, 2),
        (1, 0, 4),
        (0, 0, 0),
    ] {
        for (a, b) in [(q(4, 1), q(12, 5)), (q(1, 3), q(7, 2)), (q(5, 2), q(2, 1))] {
            let reg = test_i_region(p, qq, s, &a, &b);
            let nn = p + qq + s + 2;
            let fact = Rational::from(rug::Integer::from(rug::Integer::factorial(nn)));
            let y = test_y_unequal(p as i32, qq as i32, s as i32, &a, &b).scale(&fact);
            let got = y.eval(256).unwrap();
            let want = ArbBall::from_rational(&reg, 256);
            let diff = (got.clone() - want).mid_f64().abs();
            assert!(
                diff < 1e-40 * (1.0 + reg.to_f64().abs()),
                "p={p} q={qq} s={s} a={a} b={b}: {} vs {reg}",
                y.display()
            );
            assert!(got.rad_f64() < 1e-50, "{}", got.rad_f64());
        }
    }
}

#[test]
fn unequal_exponents_singular_terms_match_quadrature() {
    // Y = ∫₀¹ x^p (1−x)^q j_s(x) (β + (α−β)x)^{−(N+1)} dx with j_s(x) =
    // ∫_{|2x−1|}^1 v^s dv, against tanh–sinh on [0, 1/2] and [1/2, 1].
    let cases = [
        (-1, 0, 0),
        (0, -1, 0),
        (-1, -1, 1),
        (0, 0, -1),
        (-1, 2, -1),
        (1, -1, -1),
        (2, 1, -1),
        (-1, -1, 0),
        (0, 1, 2),
    ];
    for (p, qq, s) in cases {
        for (a, b) in [
            (q(4, 1), q(12, 5)),
            (q(1, 2), q(3, 1)),
            (q(37, 10), q(37, 11)),
        ] {
            let y = test_y_unequal(p, qq, s, &a, &b);
            let got = y.eval(128).unwrap().mid_f64();
            let (af, bf) = (a.to_f64(), b.to_f64());
            let nn1 = p + qq + s + 3;
            let f = |x: f64| {
                let u = (2.0 * x - 1.0).abs();
                let j = if s == -1 {
                    -u.ln()
                } else {
                    let n = (s + 1) as f64;
                    (1.0 - u.powi(s + 1)) / n
                };
                x.powi(p) * (1.0 - x).powi(qq) * j / (bf + (af - bf) * x).powi(nn1)
            };
            let want = tanh_sinh(f, 0.0, 0.5) + tanh_sinh(f, 0.5, 1.0);
            assert!(
                (got - want).abs() < 1e-11 * (1.0 + want.abs()),
                "p={p} q={qq} s={s} a={a} b={b}: closed {got} vs quadrature {want} ({})",
                y.display()
            );
        }
    }
}

#[test]
fn hooke_atom_separated() {
    // omega = 1/2 (spring constant 1/4): relative motion -Laplacian + r^2/16 + 1/r,
    // psi_rel = (1 + r/2) exp(-r^2/8), E_rel = 5/4; centre of mass 3/4; total 2.
    let pool = ExprPool::new();
    let rr = pool.symbol("r", Domain::Real);
    let psi = pool.mul(vec![
        pool.add(vec![pool.integer(1), pool.mul(vec![r(&pool, 1, 2), rr])]),
        exp(
            &pool,
            neg(&pool, pool.mul(vec![r(&pool, 1, 8), sq(&pool, rr)])),
        ),
    ]);
    let v = pool.add(vec![
        pool.mul(vec![r(&pool, 1, 16), sq(&pool, rr)]),
        pool.pow(rr, pool.integer(-1)),
    ]);
    let mut p = TrialProblem::new(psi, vec![rr], v);
    p.coords = Coordinates::Radial { dim: 3 };
    p.mass = q(1, 2);
    let m = energy_moments(&pool, &p, &exact_opts()).unwrap();
    assert!(
        (m.h_mean.mid_f64() - 1.25).abs() < 1e-60,
        "{}",
        m.h_mean.mid_f64()
    );
    let var = m.variance().unwrap();
    assert!(var.rad_f64() < 1e-60 && var.mid_f64().abs() < 1e-60);
    let t = temple_bound(&pool, &p, None, &exact_opts()).unwrap();
    assert!(contains(&t, 1.25));
}

#[test]
fn calogero_moser_n2_n3() {
    for nn in [2usize, 3] {
        let pool = ExprPool::new();
        let xs: Vec<ExprId> = (0..nn)
            .map(|i| pool.symbol(format!("x{i}"), Domain::Real))
            .collect();
        let mut jas = Vec::new();
        let mut inter = Vec::new();
        for i in 0..nn {
            for j in i + 1..nn {
                let d = pool.add(vec![xs[i], neg(&pool, xs[j])]);
                jas.push(sq(&pool, d));
                inter.push(pool.mul(vec![pool.integer(2), pool.pow(d, pool.integer(-2))]));
            }
        }
        let s2 = pool.add(xs.iter().map(|&x| sq(&pool, x)).collect());
        jas.push(exp(&pool, neg(&pool, pool.mul(vec![r(&pool, 1, 2), s2]))));
        let psi = pool.mul(jas);
        inter.push(pool.mul(vec![r(&pool, 1, 2), s2]));
        let v = pool.add(inter);
        let p = TrialProblem::new(psi, xs.clone(), v);
        let m = energy_moments(&pool, &p, &exact_opts()).unwrap();
        let n = nn as i64;
        let e0 = q(n, 2) + q(2 * n * (n - 1), 2);
        assert_eq!(m.exact_h_mean, Some(e0.clone()));
        assert_eq!(m.variance().unwrap().mid_f64(), 0.0);
    }
}

#[test]
fn particle_in_box_polynomial() {
    let pool = ExprPool::new();
    let x = pool.symbol("x", Domain::Real);
    let psi = pool.mul(vec![x, pool.add(vec![pool.integer(1), neg(&pool, x)])]);
    let mut p = TrialProblem::new(psi, vec![x], pool.integer(0));
    p.domain = SpatialDomain::DirichletBox(vec![(0.0, 1.0)]);
    let m = energy_moments(&pool, &p, &exact_opts()).unwrap();
    assert_eq!(m.exact_h_mean, Some(q(5, 1)));
    // E1 of the box is 2 pi^2 ≈ 19.74; Temple must contain pi^2/2
    let t = temple_from_moments(m, E1Bound::supplied(q(19, 1), 256)).unwrap();
    let e0 = std::f64::consts::PI.powi(2) / 2.0;
    assert!(contains(&t, e0), "[{}, {}]", t.lower, t.upper);
    // wrong boundary condition is refused
    let mut p2 = TrialProblem::new(x, vec![x], pool.integer(0));
    p2.domain = SpatialDomain::DirichletBox(vec![(0.0, 1.0)]);
    let e = energy_moments(&pool, &p2, &exact_opts()).unwrap_err();
    assert_eq!(e.code(), "E-MB-203");
}

#[test]
fn quadrature_harmonic_1d_and_2d() {
    let pool = ExprPool::new();
    let x = pool.symbol("x", Domain::Real);
    let y = pool.symbol("y", Domain::Real);
    let opts = EnergyOptions {
        tier: TierRequest::Quadrature,
        quad_tol: 1e-6,
        ..EnergyOptions::default()
    };
    let psi = exp(
        &pool,
        neg(&pool, pool.mul(vec![r(&pool, 1, 2), sq(&pool, x)])),
    );
    let v = pool.mul(vec![r(&pool, 1, 2), sq(&pool, x)]);
    let p = TrialProblem::new(psi, vec![x], v);
    let b = rayleigh_bound(&pool, &p, &opts).unwrap();
    assert_eq!(b.tier, Tier::ValidatedQuadrature);
    assert!(b.upper >= 0.5 && b.upper < 0.5 + 1e-5, "{}", b.upper);
    let s2 = pool.add(vec![sq(&pool, x), sq(&pool, y)]);
    let psi2 = exp(&pool, neg(&pool, pool.mul(vec![r(&pool, 1, 2), s2])));
    let v2 = pool.mul(vec![r(&pool, 1, 2), s2]);
    let mut o2 = opts.clone();
    o2.quad_tol = 1e-4;
    o2.want_h2 = false;
    let p2 = TrialProblem::new(psi2, vec![x, y], v2);
    let b2 = rayleigh_bound(&pool, &p2, &o2).unwrap();
    assert!(b2.upper >= 1.0 && b2.upper < 1.0 + 1e-3, "{}", b2.upper);
}

#[test]
fn quadrature_hydrogen_radial() {
    let pool = ExprPool::new();
    let rr = pool.symbol("r", Domain::Real);
    let psi = exp(&pool, neg(&pool, rr));
    let v = neg(&pool, pool.pow(rr, pool.integer(-1)));
    let mut p = TrialProblem::new(psi, vec![rr], v);
    p.coords = Coordinates::Radial { dim: 3 };
    let opts = EnergyOptions {
        tier: TierRequest::Quadrature,
        quad_tol: 1e-8,
        ..EnergyOptions::default()
    };
    let t = temple_bound(&pool, &p, None, &opts).unwrap();
    assert!(contains(&t, -0.5), "[{}, {}]", t.lower, t.upper);
    assert!(t.upper < -0.5 + 1e-6);
}

#[test]
fn auto_falls_back_to_quadrature_not_monte_carlo() {
    let pool = ExprPool::new();
    let x = pool.symbol("x", Domain::Real);
    // V = x^4: exact tier handles it; psi with 1/(1+x^2) prefactor does not.
    let psi = pool.mul(vec![
        pool.pow(
            pool.add(vec![pool.integer(1), sq(&pool, x)]),
            pool.integer(-1),
        ),
        exp(&pool, neg(&pool, sq(&pool, x))),
    ]);
    let v = pool.pow(x, pool.integer(4));
    let p = TrialProblem::new(psi, vec![x], v);
    let o = EnergyOptions {
        want_h2: false,
        ..EnergyOptions::default()
    };
    let b = rayleigh_bound(&pool, &p, &o).unwrap();
    assert_eq!(b.tier, Tier::ValidatedQuadrature);
    // 5 coordinates and no closed form: Auto refuses rather than sampling.
    let xs: Vec<ExprId> = (0..5)
        .map(|i| pool.symbol(format!("z{i}"), Domain::Real))
        .collect();
    let s2 = pool.add(xs.iter().map(|&z| sq(&pool, z)).collect());
    let psi5 = pool.mul(vec![
        pool.pow(pool.add(vec![pool.integer(1), s2]), pool.integer(-1)),
        exp(&pool, neg(&pool, s2)),
    ]);
    let p5 = TrialProblem::new(psi5, xs, s2);
    let e = rayleigh_bound(&pool, &p5, &o).unwrap_err();
    assert_eq!(e.code(), "E-MB-207");
}

#[test]
fn monte_carlo_is_labelled_statistical() {
    let pool = ExprPool::new();
    let xs: Vec<ExprId> = (0..3)
        .map(|i| pool.symbol(format!("x{i}"), Domain::Real))
        .collect();
    let s2 = pool.add(xs.iter().map(|&z| sq(&pool, z)).collect());
    let psi = exp(&pool, neg(&pool, pool.mul(vec![r(&pool, 2, 5), s2])));
    let v = pool.mul(vec![r(&pool, 1, 2), s2]);
    let p = TrialProblem::new(psi, xs, v);
    let opts = EnergyOptions {
        tier: TierRequest::MonteCarlo,
        mc_samples: 40_000,
        mc_burn_in: 5_000,
        ..EnergyOptions::default()
    };
    let b = rayleigh_bound(&pool, &p, &opts).unwrap();
    assert!(!b.rigorous);
    assert!(b.statement.contains("NOT A BOUND"));
    // exact value 3 * 41/80 = 1.5375
    assert!((b.moments.h_mean.mid_f64() - 1.5375).abs() < 0.02);
}

#[test]
fn errors_are_registered() {
    let codes = [
        "E-MB-200", "E-MB-201", "E-MB-202", "E-MB-203", "E-MB-204", "E-MB-205", "E-MB-206",
        "E-MB-207",
    ];
    for c in codes {
        let spec = crate::errors::codes::REGISTRY
            .iter()
            .find(|s| s.code == c)
            .unwrap_or_else(|| panic!("{c} missing from REGISTRY"));
        assert_eq!(spec.class, "EnergyBoundError");
        assert!(spec.remediation.is_some());
    }
}

#[test]
fn quadrature_hooke_relative_with_sum_potential() {
    // V = r^2/16 + 1/r: the 1/r term must cancel against the measure r^2.
    let pool = ExprPool::new();
    let rr = pool.symbol("r", Domain::Real);
    let psi = pool.mul(vec![
        pool.add(vec![pool.integer(1), pool.mul(vec![r(&pool, 1, 2), rr])]),
        exp(
            &pool,
            neg(&pool, pool.mul(vec![r(&pool, 1, 8), sq(&pool, rr)])),
        ),
    ]);
    let v = pool.add(vec![
        pool.mul(vec![r(&pool, 1, 16), sq(&pool, rr)]),
        pool.pow(rr, pool.integer(-1)),
    ]);
    let mut p = TrialProblem::new(psi, vec![rr], v);
    p.coords = Coordinates::Radial { dim: 3 };
    p.mass = q(1, 2);
    let opts = EnergyOptions {
        tier: TierRequest::Quadrature,
        ..EnergyOptions::default()
    };
    let t = temple_bound(&pool, &p, None, &opts).unwrap();
    assert!(contains(&t, 1.25), "[{}, {}]", t.lower, t.upper);
    assert!(t.upper < 1.25 + 1e-5);
}

fn inv_sqrt(pool: &ExprPool, e: ExprId) -> ExprId {
    pool.pow(e, pool.rational(-1, 2))
}

fn ssq(pool: &ExprPool, xs: &[ExprId]) -> ExprId {
    pool.add(xs.iter().map(|&x| sq(pool, x)).collect())
}

fn ray_exact(pool: &ExprPool, p: &TrialProblem) -> EnergyMoments {
    let mut o = exact_opts();
    o.want_h2 = false;
    energy_moments(pool, p, &o).unwrap()
}

#[test]
fn boys_function_enclosures() {
    use super::closed::boys_ball;
    // F_0(T) = √π erf(√T) / (2√T); F_k(0) = 1/(2k+1); downward recursion
    // F_k = (2T F_{k+1} + e^{−T})/(2k+1)
    for t in [q(1, 10), q(1, 1), q(7, 2), q(30, 1), q(200, 1)] {
        let tf = t.to_f64();
        let f0 = boys_ball(0, &t, 128).unwrap();
        let want = std::f64::consts::PI.sqrt() * libm_erf(tf.sqrt()) / (2.0 * tf.sqrt());
        assert!((f0.mid_f64() - want).abs() < 1e-14 * want, "T={t}");
        assert!(f0.rad_f64() < 1e-30 * want);
        for k in 0..6u32 {
            let a = boys_ball(k, &t, 128).unwrap().mid_f64();
            let b = boys_ball(k + 1, &t, 128).unwrap().mid_f64();
            let rec = (2.0 * tf * b + (-tf).exp()) / (2 * k + 1) as f64;
            assert!((a - rec).abs() < 1e-13 * a, "k={k} T={t}");
        }
    }
    assert_eq!(boys_ball(3, &q(0, 1), 64).unwrap().mid_f64(), 1.0 / 7.0);
}

/// erf by its Taylor series / continued fraction (test-only).
fn libm_erf(x: f64) -> f64 {
    if x < 3.0 {
        let mut s = 0.0;
        let mut term = x;
        let mut k = 0.0;
        while term.abs() > 1e-18 {
            s += term / (2.0 * k + 1.0);
            k += 1.0;
            term *= -x * x / k;
        }
        2.0 / std::f64::consts::PI.sqrt() * s
    } else {
        // erfc continued fraction
        let mut f = 0.0;
        for n in (1..60).rev() {
            f = (n as f64 / 2.0) / (x + f);
        }
        1.0 - (-x * x).exp() / std::f64::consts::PI.sqrt() / (x + f)
    }
}

#[test]
fn cartesian_gaussian_hydrogen_by_boys() {
    let pool = ExprPool::new();
    let xs: Vec<ExprId> = ["x", "y", "z"]
        .iter()
        .map(|n| pool.symbol(*n, Domain::Real))
        .collect();
    let r2 = ssq(&pool, &xs);
    let a = q(1, 4);
    let psi = exp(&pool, neg(&pool, pool.mul(vec![r(&pool, 1, 4), r2])));
    let v = pool.mul(vec![pool.integer(-1), inv_sqrt(&pool, r2)]);
    let p = TrialProblem::new(psi, xs.clone(), v);
    let m = ray_exact(&pool, &p);
    // <H> = 3a/2 − 2√(2a/π)
    let af = a.to_f64();
    let want = 1.5 * af - 2.0 * (2.0 * af / std::f64::consts::PI).sqrt();
    assert!(
        (m.h_mean.mid_f64() - want).abs() < 1e-14,
        "{} vs {want}",
        m.h_mean.mid_f64()
    );
    assert!(m.h_mean.rad_f64() < 1e-40);
    // agrees with the radial exact tier (the same trial as psi(r))
    let rr = pool.symbol("r", Domain::Real);
    let mut pr = TrialProblem::new(
        exp(
            &pool,
            neg(&pool, pool.mul(vec![r(&pool, 1, 4), sq(&pool, rr)])),
        ),
        vec![rr],
        pool.mul(vec![pool.integer(-1), pool.pow(rr, pool.integer(-1))]),
    );
    pr.coords = Coordinates::Radial { dim: 3 };
    let mr = ray_exact(&pool, &pr);
    assert!((mr.h_mean.mid_f64() - m.h_mean.mid_f64()).abs() < 1e-30);
    // ⟨H²⟩ with a Coulomb term is refused, not guessed
    let e = energy_moments(&pool, &p, &exact_opts()).unwrap_err();
    assert_eq!(e.code(), "E-MB-200");

    // nucleus off the Gaussian centre: <1/|r − R|> = erf(√(2a) R)/R
    let rz = r(&pool, 3, 2);
    let shifted = pool.add(vec![
        sq(&pool, xs[0]),
        sq(&pool, xs[1]),
        sq(&pool, pool.add(vec![xs[2], neg(&pool, rz)])),
    ]);
    let mut p2 = p.clone();
    p2.potential = inv_sqrt(&pool, shifted);
    p2.mass = Rational::from(1_000_000_000_000i64);
    let m2 = ray_exact(&pool, &p2);
    let kin = 1.5 * af / 1.0e12;
    let want = libm_erf((2.0 * af).sqrt() * 1.5) / 1.5;
    assert!((m2.h_mean.mid_f64() - kin - want).abs() < 1e-14);

    // p-type prefactor: <x e^{−a r²}| 1/r |x e^{−a r²}> / norm = (4/3)√(2a/π)
    let mut p3 = p2.clone();
    p3.psi = pool.mul(vec![xs[0], p.psi]);
    p3.potential = inv_sqrt(&pool, r2);
    let m3 = ray_exact(&pool, &p3);
    let kin3 = 2.5 * af / 1.0e12;
    let want = 4.0 / 3.0 * (2.0 * af / std::f64::consts::PI).sqrt();
    assert!((m3.h_mean.mid_f64() - kin3 - want).abs() < 1e-14);
}

#[test]
fn cartesian_gaussian_helium_by_boys() {
    // ψ = e^{−a(r₁² + r₂²)}: E(a) = 3a − 4Z√(2a/π) + 2√(a/π)
    let pool = ExprPool::new();
    let names = ["x1", "y1", "z1", "x2", "y2", "z2"];
    let xs: Vec<ExprId> = names
        .iter()
        .map(|n| pool.symbol(*n, Domain::Real))
        .collect();
    let a = q(3, 5);
    let psi = exp(
        &pool,
        neg(&pool, pool.mul(vec![r(&pool, 3, 5), ssq(&pool, &xs)])),
    );
    let d12: Vec<ExprId> = (0..3)
        .map(|i| pool.add(vec![xs[i], neg(&pool, xs[i + 3])]))
        .collect();
    let v = pool.add(vec![
        pool.mul(vec![
            pool.integer(-2),
            inv_sqrt(&pool, ssq(&pool, &xs[..3])),
        ]),
        pool.mul(vec![
            pool.integer(-2),
            inv_sqrt(&pool, ssq(&pool, &xs[3..])),
        ]),
        inv_sqrt(&pool, ssq(&pool, &d12)),
    ]);
    let p = TrialProblem::new(psi, xs.clone(), v);
    let b = rayleigh_bound(&pool, &p, &exact_opts()).unwrap();
    let af = a.to_f64();
    let pi = std::f64::consts::PI;
    let want = 3.0 * af - 8.0 * (2.0 * af / pi).sqrt() + 2.0 * (af / pi).sqrt();
    assert!((b.upper - want).abs() < 1e-14, "{} vs {want}", b.upper);
    assert!(b.upper >= want);
    assert!(b.rigorous);

    // an anisotropic Gaussian against a Coulomb term is refused
    let aniso = exp(
        &pool,
        neg(
            &pool,
            pool.add(vec![
                sq(&pool, xs[0]),
                pool.mul(vec![pool.integer(2), sq(&pool, xs[1])]),
                sq(&pool, xs[2]),
            ]),
        ),
    );
    let p2 = TrialProblem::new(
        aniso,
        xs[..3].to_vec(),
        inv_sqrt(&pool, ssq(&pool, &xs[..3])),
    );
    let e = rayleigh_bound(&pool, &p2, &exact_opts()).unwrap_err();
    assert_eq!(e.code(), "E-MB-200");
    // a softened Coulomb term is refused
    let soft = inv_sqrt(&pool, pool.add(vec![ssq(&pool, &xs[..3]), pool.integer(1)]));
    let p3 = TrialProblem::new(p.psi, xs.clone(), soft);
    let e = rayleigh_bound(&pool, &p3, &exact_opts()).unwrap_err();
    assert_eq!(e.code(), "E-MB-200");
}

#[test]
fn eckart_helium_temple_with_bazley_eps1() {
    // Eckart's open-shell trial e^{−a r₁ − b r₂} + e^{−b r₁ − a r₂}
    let pool = ExprPool::new();
    let r1 = pool.symbol("r1", Domain::Real);
    let r2 = pool.symbol("r2", Domain::Real);
    let r12 = pool.symbol("r12", Domain::Real);
    let inv = |e: ExprId| pool.pow(e, pool.integer(-1));
    let v = pool.add(vec![
        pool.mul(vec![pool.integer(-2), inv(r1)]),
        pool.mul(vec![pool.integer(-2), inv(r2)]),
        inv(r12),
    ]);
    let ea = |a: ExprId, b: ExprId| {
        exp(
            &pool,
            neg(
                &pool,
                pool.add(vec![pool.mul(vec![a, r1]), pool.mul(vec![b, r2])]),
            ),
        )
    };
    let (a, b) = (r(&pool, 109, 50), r(&pool, 119, 100));
    let psi = pool.add(vec![ea(a, b), ea(b, a)]);
    let mut p = TrialProblem::new(psi, vec![r1, r2, r12], v);
    p.coords = Coordinates::Hylleraas;
    let m = energy_moments(&pool, &p, &exact_opts()).unwrap();
    let h = m.exact_h_mean.clone().unwrap().to_f64();
    assert!((h - (-2.8756614)).abs() < 1e-5, "{h}");
    let h2 = m.h2_mean.as_ref().unwrap();
    assert!(h2.rad_f64() < 1e-40);
    let var = h2.mid_f64() - h * h;
    assert!(var > 0.0 && var < 1.0, "{var}");
    let e1 = derive_e1_lower(&pool, &p, 256).unwrap();
    let e1v = e1.exact.clone().unwrap().to_f64();
    // Bazley's bound lies between the comparison value −5/2 and the true
    // 2¹S level −2.14597
    assert!(e1v > -2.5 && e1v <= -2.145974, "{e1v}");
    assert!(e1.source.contains("Bazley"));
    let t = temple_bound(&pool, &p, None, &exact_opts()).unwrap();
    let e_he = -2.903724377034;
    assert!(contains(&t, e_he), "[{}, {}]", t.lower, t.upper);
    eprintln!(
        "eckart: <H> = {h}, var = {var}, eps1 = {e1v}, temple [{}, {}]",
        t.lower, t.upper
    );
    // the comparison ε₁ = −5/2 gives a strictly weaker interval
    let weak = temple_from_moments(m, E1Bound::supplied(q(-5, 2), 256)).unwrap();
    assert!(t.lower > weak.lower);
    // an asymmetric trial does not get the symmetric-sector bound
    let mut pa = p.clone();
    pa.psi = ea(a, b);
    let e1a = derive_e1_lower(&pool, &pa, 256).unwrap();
    assert_eq!(e1a.exact, Some(q(-5, 2)));
}

#[test]
fn quadrature_symmetry_reductions() {
    let pool = ExprPool::new();
    let xs: Vec<ExprId> = ["x", "y", "z"]
        .iter()
        .map(|n| pool.symbol(*n, Domain::Real))
        .collect();
    let mut o = EnergyOptions {
        tier: TierRequest::Quadrature,
        want_h2: false,
        ..EnergyOptions::default()
    };
    // rotation-invariant 3-D oscillator: reduced to one radial integral
    let psi = exp(
        &pool,
        neg(&pool, pool.mul(vec![r(&pool, 2, 5), ssq(&pool, &xs)])),
    );
    let v = pool.mul(vec![r(&pool, 1, 2), ssq(&pool, &xs)]);
    let p = TrialProblem::new(psi, xs.clone(), v);
    let t0 = std::time::Instant::now();
    let b = rayleigh_bound(&pool, &p, &o).unwrap();
    // E0 = 3/2 (variational), and the uncut trial's quotient is
    // 3(a/2 + 1/(8a)) = 1.5375; the cut-off trial differs negligibly
    assert!(
        b.upper >= 1.5 && (b.upper - 1.5375).abs() < 1e-4,
        "{}",
        b.upper
    );
    assert!(b.log.iter().any(|l| l.contains("rotation invariant")));
    assert!(t0.elapsed().as_secs() < 60);
    // anisotropic 2-D oscillator: not rotation invariant, but even in x and y
    let psi2 = exp(
        &pool,
        neg(
            &pool,
            pool.add(vec![
                pool.mul(vec![r(&pool, 2, 5), sq(&pool, xs[0])]),
                pool.mul(vec![r(&pool, 4, 5), sq(&pool, xs[1])]),
            ]),
        ),
    );
    let v2 = pool.add(vec![
        pool.mul(vec![r(&pool, 1, 2), sq(&pool, xs[0])]),
        pool.mul(vec![pool.integer(2), sq(&pool, xs[1])]),
    ]);
    let p2 = TrialProblem::new(psi2, xs[..2].to_vec(), v2);
    o.quad_tol = 1e-5;
    let b2 = rayleigh_bound(&pool, &p2, &o).unwrap();
    // exact: (a/2 + 1/(8a)) + (2b/2... ) per axis: x: a=2/5, k=1/2 → 0.5125;
    // y: a=4/5, k=2 → a/2 + 2/(4a) = 0.4 + 0.625 = 1.025
    let exact = 0.5125 + 1.025;
    assert!(
        b2.upper >= 1.5 && (b2.upper - exact).abs() < 2e-3,
        "{}",
        b2.upper
    );
    assert!(b2.log.iter().any(|l| l.contains("reflection symmetry")));
    assert!(!b2.log.iter().any(|l| l.contains("rotation invariant")));
}
