use super::closed::{Basis, Closed};
use super::exact_hylleraas::{test_i_region, test_y};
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
    assert_eq!(t.e1.as_ref().unwrap().exact, Some(q(-5, 2)));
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
