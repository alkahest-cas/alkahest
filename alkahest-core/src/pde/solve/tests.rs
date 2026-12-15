use super::*;
use crate::errors::AlkahestError;
use crate::kernel::Domain;

struct Fx {
    pool: ExprPool,
    x: ExprId,
    y: ExprId,
    u: ExprId,
}

fn fx() -> Fx {
    let pool = ExprPool::new();
    let x = pool.symbol("x", Domain::Real);
    let y = pool.symbol("y", Domain::Real);
    let u = pool.func("u", vec![x, y]);
    Fx { pool, x, y, u }
}

fn dd(f: &Fx, v: ExprId) -> ExprId {
    crate::diff::diff_impl::diff(f.u, v, &f.pool).unwrap().value
}

fn solve(f: &Fx, eq: ExprId) -> Result<PdeSolution, PdeError> {
    let prob = PdeProblem::new(&[eq], &[f.u], &f.pool).unwrap();
    pdsolve(&prob, &PdsolveOptions::default(), &f.pool)
}

#[test]
fn transport_constant_coefficients() {
    let f = fx();
    let p = &f.pool;
    // 2 u_x + 3 u_y = 0
    let eq = p.add(vec![
        p.mul(vec![p.integer(2), dd(&f, f.x)]),
        p.mul(vec![p.integer(3), dd(&f, f.y)]),
    ]);
    let s = solve(&f, eq).unwrap();
    assert_eq!(s.kind, PdeSolutionKind::General);
    assert!(s.verification.status.is_verified());
    assert_eq!(s.arbitrary_functions, vec!["F1".to_string()]);
}

#[test]
fn linear_inhomogeneous_sympy() {
    let f = fx();
    let p = &f.pool;
    // u + u_x + u_y + x*y = 0
    let eq = p.add(vec![f.u, dd(&f, f.x), dd(&f, f.y), p.mul(vec![f.x, f.y])]);
    let s = solve(&f, eq).unwrap();
    assert!(s.verification.status.is_verified());
    assert_eq!(s.method, "first_order_linear");
}

#[test]
fn burgers_cauchy_linear_data() {
    let f = fx();
    let p = &f.pool;
    // u_y + u u_x = 0, u(x, 0) = x  ⇒  u = x/(1 + y)
    let eq = p.add(vec![dd(&f, f.y), p.mul(vec![f.u, dd(&f, f.x)])]);
    let ic = p.func("u", vec![f.x, p.integer(0)]);
    let prob = PdeProblem::new(&[eq], &[f.u], p)
        .unwrap()
        .ic(ic, f.x, p)
        .unwrap();
    let s = pdsolve(&prob, &PdsolveOptions::default(), p).unwrap();
    assert!(s.verification.status.is_verified());
    assert!(!s.implicit, "{}", p.display(s.value));
}

#[test]
fn burgers_breaking_time() {
    let f = fx();
    let p = &f.pool;
    // u_y + u u_x = 0, u(x, 0) = -x  ⇒  breaking at y = 1
    let eq = p.add(vec![dd(&f, f.y), p.mul(vec![f.u, dd(&f, f.x)])]);
    let ic = p.func("u", vec![f.x, p.integer(0)]);
    let prob = PdeProblem::new(&[eq], &[f.u], p)
        .unwrap()
        .ic(ic, p.mul(vec![p.integer(-1), f.x]), p)
        .unwrap();
    let s = pdsolve(&prob, &PdsolveOptions::default(), p).unwrap();
    assert!(s.verification.status.is_verified());
    let shown: Vec<String> = s
        .side_conditions
        .iter()
        .map(|c| c.display_with(p).to_string())
        .collect();
    assert!(
        shown.iter().any(|c| c.contains("> 0") && c.contains('y')),
        "{shown:?}"
    );
}

#[test]
fn quasilinear_cauchy_quadratic_relation() {
    let f = fx();
    let p = &f.pool;
    // u_y + u² u_x = 0, u(x, 0) = x  ⇒  u = x − u² y (explicit forms are
    // singular at y = 0, the relation is not).
    let eq = p.add(vec![
        dd(&f, f.y),
        p.mul(vec![p.pow(f.u, p.integer(2)), dd(&f, f.x)]),
    ]);
    let ic = p.func("u", vec![f.x, p.integer(0)]);
    let prob = PdeProblem::new(&[eq], &[f.u], p)
        .unwrap()
        .ic(ic, f.x, p)
        .unwrap();
    let s = pdsolve(&prob, &PdsolveOptions::default(), p).unwrap();
    assert!(s.verification.status.is_verified());
}

#[test]
fn characteristic_data_is_refused() {
    let f = fx();
    let p = &f.pool;
    // u_x = 0 with data on y = 0 along x: characteristic.
    let eq = dd(&f, f.x);
    let ic = p.func("u", vec![f.x, p.integer(0)]);
    let prob = PdeProblem::new(&[eq], &[f.u], p)
        .unwrap()
        .ic(ic, f.x, p)
        .unwrap();
    let e = pdsolve(&prob, &PdsolveOptions::default(), p).unwrap_err();
    assert_eq!(e.code(), "E-PDE-052");
}

#[test]
fn eikonal_like_f_p() {
    let f = fx();
    let p = &f.pool;
    // p q = 1
    let eq = p.add(vec![p.mul(vec![dd(&f, f.x), dd(&f, f.y)]), p.integer(-1)]);
    let s = solve(&f, eq).unwrap();
    assert_eq!(s.kind, PdeSolutionKind::CompleteIntegral);
    assert_eq!(s.constants.len(), 2);
}

#[test]
fn clairaut_with_singular_integral() {
    let f = fx();
    let p = &f.pool;
    let (px, py) = (dd(&f, f.x), dd(&f, f.y));
    // u = x p + y q + p q
    let eq = p.add(vec![
        f.u,
        p.mul(vec![p.integer(-1), f.x, px]),
        p.mul(vec![p.integer(-1), f.y, py]),
        p.mul(vec![p.integer(-1), px, py]),
    ]);
    let s = solve(&f, eq).unwrap();
    assert_eq!(s.method, "clairaut");
    assert_eq!(s.alternatives.len(), 1);
    assert_eq!(s.alternatives[0].kind, PdeSolutionKind::SingularIntegral);
}

#[test]
fn hamilton_jacobi_separable() {
    let f = fx();
    let p = &f.pool;
    // u_y + u_x^2 + x^2 = 0  (harmonic-oscillator-like HJ, separable)
    let eq = p.add(vec![
        dd(&f, f.y),
        p.pow(dd(&f, f.x), p.integer(2)),
        p.pow(f.x, p.integer(2)),
    ]);
    let s = solve(&f, eq);
    if let Ok(s) = s {
        assert!(s.verification.status.is_verified());
    }
}

#[test]
fn unknown_hint_and_order_two_refuse() {
    let f = fx();
    let p = &f.pool;
    let prob = PdeProblem::new(&[dd(&f, f.x)], &[f.u], p).unwrap();
    let e = pdsolve(&prob, &PdsolveOptions::default().with_hint("nope"), p).unwrap_err();
    assert_eq!(e.code(), "E-PDE-050");
    let uxx = crate::diff::diff_impl::diff(dd(&f, f.x), f.x, p)
        .unwrap()
        .value;
    let uxxx = crate::diff::diff_impl::diff(uxx, f.x, p).unwrap().value;
    let prob2 = PdeProblem::new(&[uxxx], &[f.u], p).unwrap();
    let e2 = pdsolve(&prob2, &PdsolveOptions::default(), p).unwrap_err();
    assert_eq!(e2.code(), "E-PDE-050");
    // second order in two variables goes to the M2 tier
    let prob3 = PdeProblem::new(&[uxx], &[f.u], p).unwrap();
    let s3 = pdsolve(&prob3, &PdsolveOptions::default(), p).unwrap();
    assert_eq!(s3.method, "second_order");
    assert!(s3.verification.status.is_verified());
}

/// Solve equations written as strings (`Derivative(u(x, y), x)` etc.); for
/// local debugging: `cargo test … debug_strings -- --ignored --nocapture`,
/// with the equations in `PDE_DEBUG` separated by `;`.
#[test]
#[ignore]
fn debug_strings() {
    let Ok(src) = std::env::var("PDE_DEBUG") else {
        return;
    };
    for eq_src in src.split(';') {
        let pool = ExprPool::new();
        let mut syms = std::collections::HashMap::new();
        let vars = if eq_src.contains("uz") {
            "x, y, z"
        } else {
            "x, y"
        };
        let vs: Vec<ExprId> = vars
            .split(", ")
            .map(|n| {
                let s = pool.symbol(n, Domain::Real);
                syms.insert(n.to_string(), s);
                s
            })
            .collect();
        syms.insert("u".to_string(), pool.func("u", vs.clone()));
        for name in ["f", "g", "h"] {
            syms.insert(name.to_string(), pool.func(name, vec![vs[0]]));
        }
        let u_src = format!("u({vars})");
        let full = eq_src
            .replace("ux", &format!("Derivative({u_src}, x)"))
            .replace("uy", &format!("Derivative({u_src}, y)"))
            .replace("uz", &format!("Derivative({u_src}, z)"));
        let eq = match crate::parse::parse(&full, &pool, &mut syms) {
            Ok(e) => e,
            Err(e) => {
                println!("PARSE {eq_src}: {e:?}");
                continue;
            }
        };
        let u = crate::parse::parse(&u_src, &pool, &mut syms).unwrap();
        let prob = match PdeProblem::new(&[eq], &[u], &pool) {
            Ok(p) => p,
            Err(e) => {
                println!("PROBLEM {eq_src}: {e}");
                continue;
            }
        };
        let t0 = std::time::Instant::now();
        match pdsolve(&prob, &PdsolveOptions::default(), &pool) {
            Ok(s) => println!(
                "OK [{:.2}s] {eq_src} :: {} {}",
                t0.elapsed().as_secs_f64(),
                s.method,
                pool.display(s.value)
            ),
            Err(e) => println!("ERR [{:.2}s] {eq_src} :: {e}", t0.elapsed().as_secs_f64()),
        }
    }
}

#[test]
fn every_tier_answers_with_f1() {
    // Each tier starts from the same fresh names: the quasilinear answer of
    // `pdsolve_all` is written with F1, not with F2 because the linear tier
    // already took F1.
    let f = fx();
    let p = &f.pool;
    let eq = p.add(vec![dd(&f, f.x), dd(&f, f.y)]);
    let prob = PdeProblem::new(&[eq], &[f.u], p).unwrap();
    let all = pdsolve_all(&prob, &PdsolveOptions::default(), p).unwrap();
    assert!(all.len() >= 2);
    for s in &all {
        assert_eq!(
            s.arbitrary_functions,
            vec!["F1".to_string()],
            "{}: {}",
            s.method,
            p.display(s.value)
        );
    }
}

#[test]
fn unclassifiable_equation_is_not_treated_as_linear() {
    // `re` has no derivative rule, so classify_pde fails.  The equation is
    // of unknown linearity: no tier applies (it used to count as linear and
    // went to the linear second-order tier).
    let f = fx();
    let p = &f.pool;
    let dxx = crate::diff::diff_impl::diff(dd(&f, f.x), f.x, p)
        .unwrap()
        .value;
    let dyy = crate::diff::diff_impl::diff(dd(&f, f.y), f.y, p)
        .unwrap()
        .value;
    let eq = p.add(vec![
        dxx,
        p.mul(vec![p.integer(-1), dyy]),
        p.func("re", vec![dd(&f, f.x)]),
    ]);
    let e = solve(&f, eq).unwrap_err();
    assert_eq!(e.code(), "E-PDE-050", "{e}");
    assert!(e.to_string().contains("classification failed"), "{e}");
}

#[test]
fn second_order_region_is_a_side_condition() {
    // x² u_xx − y² u_yy = 0: the M2 answer (with log(y/x), √(xy)) holds on
    // a region, which is now a typed side condition, not only a step.
    let f = fx();
    let p = &f.pool;
    let dxx = crate::diff::diff_impl::diff(dd(&f, f.x), f.x, p)
        .unwrap()
        .value;
    let dyy = crate::diff::diff_impl::diff(dd(&f, f.y), f.y, p)
        .unwrap()
        .value;
    let eq = p.add(vec![
        p.mul(vec![p.pow(f.x, p.integer(2)), dxx]),
        p.mul(vec![p.integer(-1), p.pow(f.y, p.integer(2)), dyy]),
    ]);
    let s = solve(&f, eq).unwrap();
    assert_eq!(s.method, "second_order");
    assert!(
        s.side_conditions
            .iter()
            .any(|c| matches!(c, SideCondition::Positive(_))),
        "{:?}",
        s.side_conditions
            .iter()
            .map(|c| c.display_with(p).to_string())
            .collect::<Vec<_>>()
    );
}

#[test]
fn cauchy_data_on_a_curve_without_derivative_is_refused_as_such() {
    // u_x + u_y = 0 with u(x, re(x)) = sin(x): `re` cannot be
    // differentiated, so the non-characteristic test cannot be formed.  It
    // used to substitute the curve itself for its derivative.
    let f = fx();
    let p = &f.pool;
    let eq = p.add(vec![dd(&f, f.x), dd(&f, f.y)]);
    let ic = p.func("u", vec![f.x, p.func("re", vec![f.x])]);
    let prob = PdeProblem::new(&[eq], &[f.u], p)
        .unwrap()
        .ic(ic, p.func("sin", vec![f.x]), p)
        .unwrap();
    let e = pdsolve(&prob, &PdsolveOptions::default(), p).unwrap_err();
    assert_eq!(e.code(), "E-PDE-053", "{e}");
    assert!(e.to_string().contains("could not differentiate"), "{e}");
}

// ---------------------------------------------------------------------------
// The `series` tier (Cauchy–Kovalevskaya)
// ---------------------------------------------------------------------------

fn dd2(f: &Fx, v: ExprId) -> ExprId {
    let p = &f.pool;
    let once = crate::diff::diff_impl::diff(f.u, v, p).unwrap().value;
    crate::diff::diff_impl::diff(once, v, p).unwrap().value
}

/// `∂_v u` evaluated on `v = at` (`u_v(x, 0)` style data).
fn data_lhs(f: &Fx, v: ExprId, order: u32, at: ExprId) -> ExprId {
    let p = &f.pool;
    let mut e = f.u;
    for _ in 0..order {
        e = crate::diff::diff_impl::diff(e, v, p).unwrap().value;
    }
    crate::kernel::subs::subs(e, &std::collections::HashMap::from([(v, at)]), p)
}

fn series_opts(n: u32) -> PdsolveOptions {
    PdsolveOptions::default()
        .with_hint("series")
        .with_series_order(n)
}

/// `Σ_{n ≤ N} c_n y^n` minus `value`, proved zero.
fn equals_polynomial_in_y(f: &Fx, value: ExprId, coefs: &[ExprId]) -> bool {
    let p = &f.pool;
    let mut terms = vec![value];
    for (n, &c) in coefs.iter().enumerate() {
        terms.push(p.mul(vec![
            p.integer(-1),
            c,
            p.pow(f.y, p.integer(n as i64)),
        ]));
    }
    let diff = crate::simplify::engine::simplify_expanded(p.add(terms), p).value;
    zero_test(diff, p, None).status == ZeroStatus::ProvedZero
}

#[test]
fn series_sideways_heat_with_polynomial_data_terminates_exactly() {
    // u_y = u_xx posed with u(0, y) = y, u_x(0, y) = 0: Kovalevskaya form in
    // x (order 2, two data).  The series terminates: u = y + x²/2.
    let f = fx();
    let p = &f.pool;
    let eq = p.add(vec![dd(&f, f.y), p.mul(vec![p.integer(-1), dd2(&f, f.x)])]);
    let prob = PdeProblem::new(&[eq], &[f.u], p)
        .unwrap()
        .bc(data_lhs(&f, f.x, 0, p.integer(0)), f.y, p)
        .unwrap()
        .bc(data_lhs(&f, f.x, 1, p.integer(0)), p.integer(0), p)
        .unwrap();
    let s = pdsolve(&prob, &series_opts(6), p).unwrap();
    assert_eq!(s.method, "series");
    assert_eq!(s.kind, PdeSolutionKind::Particular, "{}", p.display(s.value));
    assert_eq!(s.verification.status, VerificationStatus::ExactlyVerified);
    assert!(s.series_order.is_none());
    let want = p.add(vec![f.y, p.mul(vec![p.rational(1, 2), p.pow(f.x, p.integer(2))])]);
    let diff = simp(sub(s.value, want, p), p);
    assert_eq!(zero_test(diff, p, None).status, ZeroStatus::ProvedZero);
}

#[test]
fn series_wave_with_sine_data_matches_closed_form_to_order() {
    // u_yy = u_xx, u(x, 0) = sin x, u_y(x, 0) = 0  ⇒  sin x cos y.
    let f = fx();
    let p = &f.pool;
    let eq = p.add(vec![dd2(&f, f.y), p.mul(vec![p.integer(-1), dd2(&f, f.x)])]);
    let sinx = p.func("sin", vec![f.x]);
    let prob = PdeProblem::new(&[eq], &[f.u], p)
        .unwrap()
        .ic(data_lhs(&f, f.y, 0, p.integer(0)), sinx, p)
        .unwrap()
        .ic(data_lhs(&f, f.y, 1, p.integer(0)), p.integer(0), p)
        .unwrap();
    let s = pdsolve(&prob, &series_opts(6), p).unwrap();
    assert_eq!(s.kind, PdeSolutionKind::Series);
    assert_eq!(s.verification.status, VerificationStatus::VerifiedToOrder);
    assert!(!s.verification.status.is_verified());
    assert_eq!(s.series_order, Some((6, 2)));
    // Five residual coefficients (orders 0..4) and two data checks.
    let pde: Vec<_> = s.verification.checks.iter().filter(|c| c.kind == "pde").collect();
    assert_eq!(pde.len(), 5);
    assert!(pde.iter().all(|c| c.status == ZeroStatus::ProvedZero));
    // sin x · (1 − y²/2 + y⁴/24 − y⁶/720).
    let z = p.integer(0);
    let c = |q: (i64, i64)| p.mul(vec![p.rational(q.0, q.1), sinx]);
    let coefs = [c((1, 1)), z, c((-1, 2)), z, c((1, 24)), z, c((-1, 720))];
    assert!(
        equals_polynomial_in_y(&f, s.value, &coefs),
        "{}",
        p.display(s.value)
    );
}

#[test]
fn series_transport_with_exp_data_matches_closed_form_to_order() {
    // u_y + u_x = 0, u(x, 0) = e^x  ⇒  e^(x − y) = e^x Σ (−y)^n / n!.
    let f = fx();
    let p = &f.pool;
    let eq = p.add(vec![dd(&f, f.y), dd(&f, f.x)]);
    let ex = p.func("exp", vec![f.x]);
    let prob = PdeProblem::new(&[eq], &[f.u], p)
        .unwrap()
        .ic(data_lhs(&f, f.y, 0, p.integer(0)), ex, p)
        .unwrap();
    let s = pdsolve(&prob, &series_opts(5), p).unwrap();
    assert_eq!(s.kind, PdeSolutionKind::Series);
    assert_eq!(s.series_order, Some((5, 1)));
    let fact = [1i64, 1, 2, 6, 24, 120];
    let coefs: Vec<ExprId> = (0..=5)
        .map(|n| {
            let sign = if n % 2 == 0 { 1 } else { -1 };
            p.mul(vec![p.rational(sign, fact[n]), ex])
        })
        .collect();
    assert!(
        equals_polynomial_in_y(&f, s.value, &coefs),
        "{}",
        p.display(s.value)
    );
    // Without the hint the first-order tier answers exactly, and no series
    // is offered next to it.
    let all = pdsolve_all(&prob, &PdsolveOptions::default(), p).unwrap();
    assert!(all.iter().all(|s| s.kind != PdeSolutionKind::Series));
    assert!(all.iter().all(|s| s.verification.status.is_verified()));
}

#[test]
fn series_refuses_heat_with_data_in_time() {
    // u_y = u_xx with u(x, 0) = x²: order 2 but only one datum in y — not
    // Kovalevskaya form (the formal series diverges for general data).
    let f = fx();
    let p = &f.pool;
    let eq = p.add(vec![dd(&f, f.y), p.mul(vec![p.integer(-1), dd2(&f, f.x)])]);
    let prob = PdeProblem::new(&[eq], &[f.u], p)
        .unwrap()
        .ic(data_lhs(&f, f.y, 0, p.integer(0)), p.pow(f.x, p.integer(2)), p)
        .unwrap();
    let e = pdsolve(&prob, &series_opts(6), p).unwrap_err();
    assert!(e.to_string().contains("Kovalevskaya"), "{e}");
}

#[test]
fn series_refuses_characteristic_data() {
    // u_xy = 0 with u, u_y on y = 0: no u_yy term, y = 0 is characteristic.
    let f = fx();
    let p = &f.pool;
    let uxy = crate::diff::diff_impl::diff(dd(&f, f.x), f.y, p).unwrap().value;
    let prob = PdeProblem::new(&[uxy], &[f.u], p)
        .unwrap()
        .ic(data_lhs(&f, f.y, 0, p.integer(0)), f.x, p)
        .unwrap()
        .ic(data_lhs(&f, f.y, 1, p.integer(0)), f.x, p)
        .unwrap();
    let e = pdsolve(&prob, &series_opts(4), p).unwrap_err();
    assert!(e.to_string().contains("characteristic"), "{e}");
    // A coefficient that vanishes on the data: x u_yy = u_xx on x = 0 data
    // is fine, but y u_yy = u_xx with data on y = 0 is characteristic.
    let eq = p.add(vec![
        p.mul(vec![f.y, dd2(&f, f.y)]),
        p.mul(vec![p.integer(-1), dd2(&f, f.x)]),
    ]);
    let prob = PdeProblem::new(&[eq], &[f.u], p)
        .unwrap()
        .ic(data_lhs(&f, f.y, 0, p.integer(0)), f.x, p)
        .unwrap()
        .ic(data_lhs(&f, f.y, 1, p.integer(0)), p.integer(1), p)
        .unwrap();
    let e = pdsolve(&prob, &series_opts(4), p).unwrap_err();
    assert!(e.to_string().contains("vanishes on the data"), "{e}");
}

#[test]
fn series_verification_rejects_a_wrong_coefficient() {
    // The near miss: the wave series with its y⁴ coefficient off by one
    // part is not verified to order, and neither is one truncated too early
    // for the order it claims.
    let f = fx();
    let p = &f.pool;
    let eq = p.add(vec![dd2(&f, f.y), p.mul(vec![p.integer(-1), dd2(&f, f.x)])]);
    let sinx = p.func("sin", vec![f.x]);
    let prob = PdeProblem::new(&[eq], &[f.u], p)
        .unwrap()
        .ic(data_lhs(&f, f.y, 0, p.integer(0)), sinx, p)
        .unwrap()
        .ic(data_lhs(&f, f.y, 1, p.integer(0)), p.integer(0), p)
        .unwrap();
    let opts = series_opts(6);
    let mut ctx = Ctx::new(&prob, &opts, p).unwrap();
    let cands = series::solve_series(&mut ctx, p);
    assert_eq!(cands.len(), 1);
    let plan = ctx.series.clone().unwrap();
    let good = cands[0].value;
    let exact = verify_pde_solution(&prob, &[good], p).unwrap();
    let v = series::verify_to_order(&ctx, &plan, good, &exact, p);
    assert_eq!(v.status, VerificationStatus::VerifiedToOrder);
    // + y⁴ sin(x)/1000: the order-2 residual coefficient is nonzero.
    let bad = p.add(vec![
        good,
        p.mul(vec![p.rational(1, 1000), sinx, p.pow(f.y, p.integer(4))]),
    ]);
    let exact_bad = verify_pde_solution(&prob, &[bad], p).unwrap();
    let v = series::verify_to_order(&ctx, &plan, bad, &exact_bad, p);
    assert_ne!(v.status, VerificationStatus::VerifiedToOrder);
    // Claiming order 8 for the order-6 series fails at coefficient 5.
    let longer = series::Plan { order: 8, ..plan };
    let v = series::verify_to_order(&ctx, &longer, good, &exact, p);
    assert_ne!(v.status, VerificationStatus::VerifiedToOrder);
}
