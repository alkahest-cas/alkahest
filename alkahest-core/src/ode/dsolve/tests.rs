//! Tests for the classical `dsolve` solver.  Each solving test exercises the
//! substitution verification gate implicitly (a returned solution has already
//! passed it); declines assert `Err`, never a wrong answer.

use super::*;
use crate::deriv::SideCondition;
use crate::errors::AlkahestError;
use crate::integrate::special::basis_functions_used;
use crate::kernel::{Domain, ExprPool};
use crate::simplify::assumptions::AssumptionContext;

fn setup() -> (ExprPool, ExprId, ExprId) {
    let p = ExprPool::new();
    let x = p.symbol("x", Domain::Real);
    let y = p.symbol("y", Domain::Real);
    (p, x, y)
}

/// Every verified branch, explicit or implicit.
struct Branches {
    solutions: Vec<DsolveBranch>,
}

/// Solve and keep *both* forms.
///
/// [`dsolve`] hands back [`DsolveSolution`], which is explicit by construction,
/// so an implicit answer is not visible through it; these tests assert on the
/// branch list [`dsolve_with`] reports, where an implicit relation is a
/// first-class outcome.  `solve_all` therefore covers strictly more than
/// `dsolve` does — see [`implicit_only_answer_is_not_an_explicit_solution`] for
/// the seam between the two.
fn solve_all(input: &OdeInput, pool: &ExprPool) -> Result<Branches, DsolveError> {
    dsolve_with(input, &AssumptionContext::new(), pool).map(|r| Branches {
        solutions: r.branches,
    })
}

/// Confirm a returned solution truly verifies (independent of the internal gate).
fn assert_verifies(input: &OdeInput, sol: &DsolveBranch, pool: &ExprPool) {
    solution_is_verified(input, sol, pool)
        .unwrap_or_else(|e| panic!("returned solution failed verification: {e}"));
}

/// The explicit `y(x)` of a solution that must be explicit.
fn explicit_of(sol: &DsolveBranch) -> ExprId {
    sol.y_of_x()
        .expect("expected an explicit y(x), got an implicit relation")
}

// ---------------------------------------------------------------------------
// First order
// ---------------------------------------------------------------------------

#[test]
fn separable_logistic() {
    // y' = y(1 - y)
    let (p, x, y) = setup();
    let (input, yp) = OdeInput::first_order(x, y, &p);
    let one = p.integer(1_i32);
    let one_minus_y = p.add(vec![one, p.mul(vec![p.integer(-1_i32), y])]);
    let rhs = p.mul(vec![y, one_minus_y]);
    // equation: y' - y(1-y) = 0
    let eq = p.add(vec![yp, p.mul(vec![p.integer(-1_i32), rhs])]);
    let input = input.with_equation(eq);
    let res = solve_all(&input, &p).expect("logistic should solve");
    assert!(!res.solutions.is_empty());
    assert_verifies(&input, &res.solutions[0], &p);
}

#[test]
fn separable_exponential() {
    // y' = y  → y = C e^x
    let (p, x, y) = setup();
    let (input, yp) = OdeInput::first_order(x, y, &p);
    let eq = p.add(vec![yp, p.mul(vec![p.integer(-1_i32), y])]);
    let input = input.with_equation(eq);
    let res = solve_all(&input, &p).expect("y'=y should solve");
    assert_verifies(&input, &res.solutions[0], &p);
}

#[test]
fn linear_first_order() {
    // y' - 3y = x   →  y' = 3y + x
    let (p, x, y) = setup();
    let (input, yp) = OdeInput::first_order(x, y, &p);
    // equation: y' - 3y - x = 0
    let eq = p.add(vec![
        yp,
        p.mul(vec![p.integer(-3_i32), y]),
        p.mul(vec![p.integer(-1_i32), x]),
    ]);
    let input = input.with_equation(eq);
    let res = solve_all(&input, &p).expect("linear first order should solve");
    assert_verifies(&input, &res.solutions[0], &p);
}

#[test]
fn bernoulli_first_order() {
    // y' + y = y^2   (n = 2)  →  equation: y' + y - y^2 = 0
    let (p, x, y) = setup();
    let (input, yp) = OdeInput::first_order(x, y, &p);
    let y2 = p.pow(y, p.integer(2_i32));
    let eq = p.add(vec![yp, y, p.mul(vec![p.integer(-1_i32), y2])]);
    let input = input.with_equation(eq);
    let res = solve_all(&input, &p).expect("Bernoulli should solve");
    assert_verifies(&input, &res.solutions[0], &p);
}

#[test]
fn exact_first_order() {
    // (2xy) dx + (x^2) dy = 0  →  y' = -2xy/x^2 = -2y/x ; exact with M=2xy, N=x^2
    // Express directly as exact via y' = -M/N with M=2x+y handled as M dx+N dy.
    // Use a genuinely exact example: (2x + y) + (x + 2y) y' = 0  (M=2x+y, N=x+2y)
    // ∂M/∂y = 1 = ∂N/∂x ✓.  F = x^2 + xy + y^2 = C.
    let (p, x, y) = setup();
    let (input, yp) = OdeInput::first_order(x, y, &p);
    let m = p.add(vec![p.mul(vec![p.integer(2_i32), x]), y]); // 2x + y
    let n = p.add(vec![x, p.mul(vec![p.integer(2_i32), y])]); // x + 2y
                                                              // equation: M + N y' = 0
    let eq = p.add(vec![m, p.mul(vec![n, yp])]);
    let input = input.with_equation(eq);
    let res = solve_all(&input, &p).expect("exact should solve");
    assert_verifies(&input, &res.solutions[0], &p);
}

#[test]
fn homogeneous_first_order() {
    // y' = (x + y)/x = 1 + y/x  (homogeneous deg 0) → y = x(C + log x)
    let (p, x, y) = setup();
    let (input, yp) = OdeInput::first_order(x, y, &p);
    let rhs = p.add(vec![p.integer(1_i32), div(y, x, &p)]);
    let eq = p.add(vec![yp, p.mul(vec![p.integer(-1_i32), rhs])]);
    let input = input.with_equation(eq);
    let res = solve_all(&input, &p).expect("homogeneous should solve");
    assert_verifies(&input, &res.solutions[0], &p);
}

#[test]
fn clairaut_first_order() {
    // y = x y' + (y')^2.  General solution y = C x + C^2.
    let (p, x, y) = setup();
    let (input, yp) = OdeInput::first_order(x, y, &p);
    let yp2 = p.pow(yp, p.integer(2_i32));
    // equation: y - x y' - (y')^2 = 0
    let eq = p.add(vec![
        y,
        p.mul(vec![p.integer(-1_i32), x, yp]),
        p.mul(vec![p.integer(-1_i32), yp2]),
    ]);
    let input = input.with_equation(eq);
    let res = solve_all(&input, &p).expect("Clairaut should solve");
    assert_eq!(res.solutions[0].method, "clairaut");
    assert_verifies(&input, &res.solutions[0], &p);
}

#[test]
fn riccati_with_polynomial_particular() {
    // y' = y^2 - x^2 + 1 has particular solution y_p = x.
    // (y_p' = 1 = x^2 - x^2 + 1 ✓)
    let (p, x, y) = setup();
    let (input, yp) = OdeInput::first_order(x, y, &p);
    let y2 = p.pow(y, p.integer(2_i32));
    let x2 = p.pow(x, p.integer(2_i32));
    let rhs = p.add(vec![
        y2,
        p.mul(vec![p.integer(-1_i32), x2]),
        p.integer(1_i32),
    ]);
    let eq = p.add(vec![yp, p.mul(vec![p.integer(-1_i32), rhs])]);
    let input = input.with_equation(eq);
    match solve_all(&input, &p) {
        Ok(res) => assert_verifies(&input, &res.solutions[0], &p),
        // Acceptable to decline if the linear reduction integral does not close,
        // but it must never return a wrong answer — and the decline has to say
        // *which* integral, which here is the genuinely non-elementary
        // `∫ e^{x²} dx` the `y = y_p + 1/v` reduction runs into.
        Err(ref e) if e.is_quadrature_failure() => {
            assert_eq!(e.code(), "E-ODE-013");
            let m = e.to_string();
            assert!(
                m.contains("riccati"),
                "decline does not name the class: {m}"
            );
            assert!(
                m.contains("exp(x^2)"),
                "decline does not name the integral: {m}"
            );
        }
        Err(DsolveError::Unsupported(_)) => {}
        Err(e) => panic!("unexpected error: {e}"),
    }
}

#[test]
fn riccati_declined_without_particular() {
    // A Riccati with no low-degree polynomial particular solution must decline.
    // y' = y^2 + x  (no polynomial particular solution of degree ≤ 2)
    let (p, x, y) = setup();
    let (input, yp) = OdeInput::first_order(x, y, &p);
    let y2 = p.pow(y, p.integer(2_i32));
    let rhs = p.add(vec![y2, x]);
    let eq = p.add(vec![yp, p.mul(vec![p.integer(-1_i32), rhs])]);
    let input = input.with_equation(eq);
    assert!(
        solve_all(&input, &p).is_err(),
        "should decline Riccati w/o particular"
    );
}

// ---------------------------------------------------------------------------
// Second order constant coefficient
// ---------------------------------------------------------------------------

#[test]
fn harmonic_oscillator() {
    // y'' + y = 0  → y = C1 cos x + C2 sin x
    let (p, x, y) = setup();
    let (input, _yp, ypp) = OdeInput::second_order(x, y, &p);
    let eq = p.add(vec![ypp, y]);
    let input = input.with_equation(eq);
    let res = solve_all(&input, &p).expect("harmonic oscillator should solve");
    assert_eq!(res.solutions[0].constants.len(), 2);
    assert_verifies(&input, &res.solutions[0], &p);
}

#[test]
fn real_distinct_roots() {
    // y'' - 3y' + 2y = 0  → roots 1,2 → y = C1 e^x + C2 e^{2x}
    let (p, x, y) = setup();
    let (input, yp, ypp) = OdeInput::second_order(x, y, &p);
    let eq = p.add(vec![
        ypp,
        p.mul(vec![p.integer(-3_i32), yp]),
        p.mul(vec![p.integer(2_i32), y]),
    ]);
    let input = input.with_equation(eq);
    let res = solve_all(&input, &p).expect("distinct roots should solve");
    assert_verifies(&input, &res.solutions[0], &p);
}

#[test]
fn repeated_root() {
    // y'' - 2y' + y = 0  → double root 1 → y = (C1 + C2 x) e^x
    let (p, x, y) = setup();
    let (input, yp, ypp) = OdeInput::second_order(x, y, &p);
    let eq = p.add(vec![ypp, p.mul(vec![p.integer(-2_i32), yp]), y]);
    let input = input.with_equation(eq);
    let res = solve_all(&input, &p).expect("repeated root should solve");
    assert_verifies(&input, &res.solutions[0], &p);
}

#[test]
fn complex_roots() {
    // y'' + 2y' + 5y = 0  → roots -1 ± 2i
    let (p, x, y) = setup();
    let (input, yp, ypp) = OdeInput::second_order(x, y, &p);
    let eq = p.add(vec![
        ypp,
        p.mul(vec![p.integer(2_i32), yp]),
        p.mul(vec![p.integer(5_i32), y]),
    ]);
    let input = input.with_equation(eq);
    let res = solve_all(&input, &p).expect("complex roots should solve");
    assert_verifies(&input, &res.solutions[0], &p);
}

#[test]
fn undetermined_coefficients_x_exp_x() {
    // y'' - y = x e^x.  RHS = x·e^x (resonance: e^x is homogeneous).
    let (p, x, y) = setup();
    let (input, _yp, ypp) = OdeInput::second_order(x, y, &p);
    let xex = p.mul(vec![x, p.func("exp", vec![x])]);
    // equation: y'' - y - x e^x = 0
    let eq = p.add(vec![
        ypp,
        p.mul(vec![p.integer(-1_i32), y]),
        p.mul(vec![p.integer(-1_i32), xex]),
    ]);
    let input = input.with_equation(eq);
    let res = solve_all(&input, &p).expect("undetermined coefficients should solve");
    assert_verifies(&input, &res.solutions[0], &p);
}

#[test]
fn variation_of_parameters_tan() {
    // y'' + y = tan(x).  Variation of parameters; integrate may or may not close.
    let (p, x, y) = setup();
    let (input, _yp, ypp) = OdeInput::second_order(x, y, &p);
    let tanx = p.func("tan", vec![x]);
    let eq = p.add(vec![ypp, y, p.mul(vec![p.integer(-1_i32), tanx])]);
    let input = input.with_equation(eq);
    match solve_all(&input, &p) {
        Ok(res) => assert_verifies(&input, &res.solutions[0], &p),
        Err(DsolveError::Unsupported(_)) => {} // acceptable decline if integral doesn't close
        Err(e) => panic!("must decline, not error wrongly: {e}"),
    }
}

#[test]
fn nonhomogeneous_polynomial_rhs() {
    // y'' - y = x^2 + 1.  Undetermined coefficients (polynomial RHS).
    let (p, x, y) = setup();
    let (input, _yp, ypp) = OdeInput::second_order(x, y, &p);
    let rhs = p.add(vec![p.pow(x, p.integer(2_i32)), p.integer(1_i32)]);
    let eq = p.add(vec![
        ypp,
        p.mul(vec![p.integer(-1_i32), y]),
        p.mul(vec![p.integer(-1_i32), rhs]),
    ]);
    let input = input.with_equation(eq);
    let res = solve_all(&input, &p).expect("polynomial RHS should solve");
    assert_verifies(&input, &res.solutions[0], &p);
}

#[test]
fn nonhomogeneous_nonresonant_exp() {
    // y'' - y = e^{2x}.  Undetermined coefficients (non-resonant exp).
    let (p, x, y) = setup();
    let (input, _yp, ypp) = OdeInput::second_order(x, y, &p);
    let e2x = p.func("exp", vec![p.mul(vec![p.integer(2_i32), x])]);
    let eq = p.add(vec![
        ypp,
        p.mul(vec![p.integer(-1_i32), y]),
        p.mul(vec![p.integer(-1_i32), e2x]),
    ]);
    let input = input.with_equation(eq);
    let res = solve_all(&input, &p).expect("non-resonant exp RHS should solve");
    assert_verifies(&input, &res.solutions[0], &p);
}

#[test]
fn fourth_order_constant_coeff() {
    // y'''' - y = 0  → roots ±1, ±i → e^x, e^{-x}, cos x, sin x
    let (p, x, y) = setup();
    let (input, derivs) = OdeInput::higher_order(x, y, 4, &p);
    let eq = p.add(vec![derivs[3], p.mul(vec![p.integer(-1_i32), y])]);
    let input = input.with_equation(eq);
    let res = solve_all(&input, &p).expect("fourth order should solve");
    assert_eq!(res.solutions[0].constants.len(), 4);
    assert_verifies(&input, &res.solutions[0], &p);
}

// ---------------------------------------------------------------------------
// Euler–Cauchy
// ---------------------------------------------------------------------------

#[test]
fn euler_cauchy_distinct() {
    // x^2 y'' + 2x y' - 2y = 0  → indicial m^2 + m - 2 = 0 → m = 1, -2
    let (p, x, y) = setup();
    let (input, yp, ypp) = OdeInput::second_order(x, y, &p);
    let x2 = p.pow(x, p.integer(2_i32));
    let eq = p.add(vec![
        p.mul(vec![x2, ypp]),
        p.mul(vec![p.integer(2_i32), x, yp]),
        p.mul(vec![p.integer(-2_i32), y]),
    ]);
    let input = input.with_equation(eq);
    let res = solve_all(&input, &p).expect("Euler-Cauchy should solve");
    assert_eq!(res.solutions[0].method, "euler_cauchy");
    assert_verifies(&input, &res.solutions[0], &p);
}

#[test]
fn euler_cauchy_repeated() {
    // x^2 y'' - x y' + y = 0  → m^2 - 2m + 1 = 0 → double root m=1
    let (p, x, y) = setup();
    let (input, yp, ypp) = OdeInput::second_order(x, y, &p);
    let x2 = p.pow(x, p.integer(2_i32));
    let eq = p.add(vec![
        p.mul(vec![x2, ypp]),
        p.mul(vec![p.integer(-1_i32), x, yp]),
        y,
    ]);
    let input = input.with_equation(eq);
    let res = solve_all(&input, &p).expect("Euler-Cauchy repeated should solve");
    assert_verifies(&input, &res.solutions[0], &p);
}

// ---------------------------------------------------------------------------
// Higher order
// ---------------------------------------------------------------------------

#[test]
fn third_order_constant_coeff() {
    // y''' - 6y'' + 11y' - 6y = 0  → roots 1,2,3
    let (p, x, y) = setup();
    let (input, derivs) = OdeInput::higher_order(x, y, 3, &p);
    let (yp, ypp, yppp) = (derivs[0], derivs[1], derivs[2]);
    let eq = p.add(vec![
        yppp,
        p.mul(vec![p.integer(-6_i32), ypp]),
        p.mul(vec![p.integer(11_i32), yp]),
        p.mul(vec![p.integer(-6_i32), y]),
    ]);
    let input = input.with_equation(eq);
    let res = solve_all(&input, &p).expect("third order should solve");
    assert_eq!(res.solutions[0].constants.len(), 3);
    assert_verifies(&input, &res.solutions[0], &p);
}

#[test]
fn fresh_constants_avoid_user_symbols() {
    // If the equation mentions a symbol "C1", the generator must skip it.
    let p = ExprPool::new();
    let x = p.symbol("x", Domain::Real);
    let y = p.symbol("y", Domain::Real);
    let c1 = p.symbol("C1", Domain::Real);
    let (input, _yp, ypp) = OdeInput::second_order(x, y, &p);
    // y'' + y = 0 but with a stray C1 multiplier in a vanishing term so it is
    // recorded as used.  (C1 - C1) * x adds zero but registers the name.
    let zero_term = p.mul(vec![p.add(vec![c1, p.mul(vec![p.integer(-1_i32), c1])]), x]);
    let eq = p.add(vec![ypp, y, zero_term]);
    let input = input.with_equation(eq);
    let res = solve_all(&input, &p).expect("should still solve");
    for c in &res.solutions[0].constants {
        assert_ne!(*c, c1, "fresh constant collided with user symbol C1");
    }
}

// ---------------------------------------------------------------------------
// Variation of parameters, Euler–Cauchy forcing, reduction of order
//
// Each case is stated in source form and solved through the normal entry
// point; the solution is then re-substituted into the *original* equation,
// independently of the gate inside `dsolve`.
// ---------------------------------------------------------------------------

/// Solve `src = 0` (in `x`, `y`, `yp`, `ypp`, …) and return the pool, input
/// and the first solution, asserting it verifies by substitution.
fn solve_src(order: usize, src: &str) -> (ExprPool, OdeInput, DsolveBranch) {
    let pool = ExprPool::new();
    let input = super::corpus::build_ode(order, src, &pool).expect("corpus source parses");
    let res = solve_all(&input, &pool).unwrap_or_else(|e| panic!("`{src}` should solve: {e}"));
    let sol = res.solutions[0].clone();
    solution_is_verified(&input, &sol, &pool)
        .unwrap_or_else(|e| panic!("`{src}` returned an unverified solution: {e}"));
    (pool, input, sol)
}

/// Assert `src` declines cleanly — an `Unsupported`, never a wrong answer and
/// never an unevaluated integral.
fn assert_declines(order: usize, src: &str) {
    let pool = ExprPool::new();
    let input = super::corpus::build_ode(order, src, &pool).expect("corpus source parses");
    match solve_all(&input, &pool) {
        Err(DsolveError::Unsupported(_)) => {}
        Err(e) => panic!("`{src}` should decline as Unsupported, got {e}"),
        Ok(res) => panic!(
            "`{src}` should decline, but returned {}",
            res.solutions[0].render(&pool)
        ),
    }
}

#[test]
fn vop_forcing_no_ansatz_can_express() {
    // Forcing terms outside every undetermined-coefficients ansatz
    // (poly × exp × sin/cos).  These reach a closed form only through
    // variation of parameters.
    for src in [
        "ypp + y - 1/cos(x)",        // sec x
        "ypp + y - tan(x)",          // tan x
        "ypp + y - 1/sin(x)",        // csc x
        "ypp + y - tan(x)/cos(x)",   // sec x tan x
        "ypp + y - 1/(1 + sin(x))",  // rational in sin
        "ypp - 2*yp + y - exp(x)/x", // e^x/x with a resonant basis
        "ypp - y - 1/(1 + exp(x))",  // logistic forcing
        "ypp - y - exp(x)/(1 + exp(x))",
    ] {
        let (_, _, sol) = solve_src(2, src);
        assert_eq!(sol.constants.len(), 2, "`{src}`: wrong constant count");
    }
}

#[test]
fn vop_generalises_above_second_order() {
    // Third order with a forcing no ansatz covers: the Wronskian is 3×3 and
    // the particular solution needs Cramer's rule, not the 2×2 formula.
    for src in ["yppp + yp - 1/cos(x)", "yppp + yp - tan(x)"] {
        let (_, _, sol) = solve_src(3, src);
        assert_eq!(sol.constants.len(), 3, "`{src}`: wrong constant count");
    }
}

#[test]
fn euler_cauchy_nonhomogeneous() {
    // Euler–Cauchy with forcing: basis {x^m₁, x^m₂} then variation of
    // parameters.  Previously declined for every non-zero right-hand side.
    for src in [
        "x^2*ypp + x*yp - y - x^2",
        "x^2*ypp - 2*x*yp + 2*y - x^3",
        "x^2*ypp + x*yp - y - log(x)",
        "x^2*ypp - x*yp + y - x",
    ] {
        let (_, _, sol) = solve_src(2, src);
        assert_eq!(sol.method, "euler_cauchy");
        assert_eq!(sol.constants.len(), 2, "`{src}`: wrong constant count");
    }
}

#[test]
fn reduction_of_order_variable_coefficients() {
    // Second order with genuinely variable coefficients — neither
    // constant-coefficient nor Euler–Cauchy.  One solution by ansatz, the
    // second by y₂ = y₁∫e^{−∫P}/y₁², the forcing by variation of parameters.
    for src in [
        "ypp - (2/x)*yp + (2/x^2)*y",   // y₁ = x
        "(1 - x^2)*ypp - 2*x*yp + 2*y", // Legendre, y₁ = x
        "x*ypp - (x + 1)*yp + y",       // y₁ = e^x
        "ypp - yp/x - x",               // y₁ = 1, forced
    ] {
        let (_, _, sol) = solve_src(2, src);
        // `x` and `x²` both solve the first: two polynomial solutions are a
        // fundamental system without any quadrature.
        assert!(
            ["reduction_of_order", "polynomial_solutions"].contains(&sol.method),
            "`{src}`: {}",
            sol.method
        );
        assert_eq!(sol.constants.len(), 2, "`{src}`: wrong constant count");
    }
}

#[test]
fn integrating_factor_folds_logarithms() {
    // μ = e^{∫p dx} used to be emitted as a literal `exp(−log x)`, and the
    // integration engine was then asked for ∫q·e^{−log x} dx.  These all need
    // the fold to reach an elementary integrand.
    for src in [
        "yp - y/x - x*log(x)",
        "yp + y*tan(x) - sin(x)",
        "yp + y/(x*log(x)) - 1",
        "yp + y/x - cos(x)/x",
        "yp - 2*x*y - exp(x^2)*sin(x)",
        "yp + y - x*exp(-x)",
    ] {
        let (_, _, sol) = solve_src(1, src);
        assert_eq!(sol.constants.len(), 1, "`{src}`: wrong constant count");
    }
}

#[test]
fn quadrature_over_the_special_function_basis_closes() {
    // These declined until the special-function emitters became reachable from
    // the integrator: variation of parameters needs `∫ e^{∓x}/x dx` for the
    // first and `∫ sin(x)/x dx`, `∫ cos(x)/x dx` for the second, none of which
    // is elementary.  They are all in `integrate::special::SPECIAL_BASIS`, so
    // the answer is `Ei` for the first and `Si`/`Ci` for the second.
    //
    // Solving is only half of it: `dsolve` found these answers before and its
    // gate threw them away, because the residual cancels only over *rational*
    // coefficients (`1/(2x) − 1/(2x)`), which `collect_add_terms` could not do
    // until it carried `rug::Rational`.  `solve_src` re-substitutes into the
    // original equation independently of that gate.
    //
    // Which half of the gate certifies them is asserted, not assumed.  It is
    // tempting to reason that `verify::eval_func` has no `f64` kernel for
    // `Ei`/`Si`/`Ci`, so the numeric fallback cannot fire and these must pass
    // on an exact symbolic `residual ≡ 0`.  That is wrong, and measurably so:
    // the special functions cancel *out of the residual* when the candidate is
    // substituted, leaving an elementary expression — `x⁻¹·eˣ·e⁻ˣ − x⁻¹` for
    // the first.  Until G4 nothing in the default rule set collapsed `eˣ·e⁻ˣ`
    // and these were certified by the numeric fallback; the exponential
    // cancellation and the exact zero test now close them symbolically.
    for (src, basis) in [
        ("ypp - y - 1/x", &["Ei"] as &[&str]),
        // `basis_functions_used` returns the names sorted.
        ("ypp + y - 1/x", &["Ci", "Si"]),
    ] {
        let (pool, input, sol) = solve_src(2, src);
        assert_eq!(sol.constants.len(), 2, "`{src}`: wrong constant count");
        assert!(
            super::verify::certifies_symbolically(&input, explicit_of(&sol), &pool),
            "`{src}`: no longer certified symbolically",
        );
        assert_eq!(
            basis_functions_used(explicit_of(&sol), &pool),
            basis,
            "`{src}`: wrong special-function vocabulary in {}",
            pool.display(explicit_of(&sol))
        );
        for c in &sol.constants {
            assert!(
                super::contains(explicit_of(&sol), *c, &pool),
                "`{src}`: constant {} does not appear in the solution",
                pool.display(*c)
            );
        }
    }
}

#[test]
fn declines_when_the_quadrature_leaves_the_special_function_basis() {
    // `y'' + y = x/(1+x²)`.  Variation of parameters asks for
    // `∫ x·sin(x)/(1+x²) dx` and `∫ x·cos(x)/(1+x²) dx`.  Neither is
    // elementary, and — unlike `∫ sin(x)/x dx` above — neither is anything
    // Alkahest can *name*.  Over ℝ the denominator is irreducible; over ℂ,
    // `x/(1+x²) = ½·[1/(x−i) + 1/(x+i)]`, so the closed form is `Si`/`Ci` at
    // the complex arguments `x ± i`.  Two things put that out of reach:
    //
    //   * every kernel in `primitive::expint` is real-argument only and
    //     refuses (`None`) off the real axis, on purpose — see its module
    //     docs; there is no complex-argument `Ei`/`Si`/`Ci` primitive to emit.
    //   * `integrate::special`'s emitter table covers `c·f(g)/d` only for `g`
    //     and `d` *linear* with `d ∝ g`, so a quadratic denominator never
    //     matches, whatever the arguments.
    //
    // So the honest answer is a decline — an `Unsupported`, not an
    // unevaluated integral and not a claim about the ODE.  (`integrate` may
    // legitimately certify the *integral* non-elementary; what must never
    // happen is that verdict being re-read as a statement about `dsolve`.)
    //
    // **This test's premise expires** the moment either bullet above stops
    // holding: a complex-argument expint primitive, or a partial-fraction
    // route in `integrate::special` that handles `f(g)/q` for `deg q > 1`.
    // If it then fails with a *solved* equation rather than a decline, that is
    // the premise expiring and not a regression — check the returned solution
    // by differentiation, move this source up into
    // `quadrature_over_the_special_function_basis_closes`, and pick a fresh
    // integrand for this test.  The decline path is what is worth keeping
    // here; the integrand is only the current way of reaching it.
    assert_declines(2, "ypp + y - x/(1 + x^2)");
}

// ---------------------------------------------------------------------------
// First-order classes: the standard cascade
// ---------------------------------------------------------------------------

/// Solve `src` and return `(pool, input, solution)` without asserting the form,
/// re-verifying independently of the gate inside `dsolve`.
fn solve1(src: &str) -> (ExprPool, OdeInput, DsolveBranch) {
    solve_src(1, src)
}

#[test]
fn michaelis_menten_elimination() {
    // `(Kₘ + y)·y' + Vₘ·y = 0` — saturable elimination, the workhorse of
    // pharmacokinetics, and until now `no implemented first-order class
    // matched`.  It separates to `Kₘ·log y + y = C − Vₘ·x`, which the Lambert
    // inversion turns into `y = Kₘ·W(e^{(C − Vₘx)/Kₘ}/Kₘ)` — SymPy's answer.
    //
    // Both spellings are checked: the equation as a chemist writes it, and the
    // `y' = −Vₘy/(Kₘ+y)` form a modeller types.
    for src in ["(Km + y)*yp + Vm*y", "yp + Vm*y/(Km + y)"] {
        let (pool, _, sol) = solve1(src);
        assert_eq!(sol.method, "separable", "`{src}`");
        let y_of_x = explicit_of(&sol);
        assert!(
            pool.display(y_of_x).to_string().contains("lambert_w"),
            "`{src}`: expected a Lambert-W form, got {}",
            pool.display(y_of_x)
        );
        assert_eq!(sol.constants.len(), 1, "`{src}`");
        assert!(super::contains(y_of_x, sol.constants[0], &pool), "`{src}`");
    }
}

#[test]
fn logistic_growth_with_symbolic_parameters() {
    // `y' = r·y·(1 − y/K)`.  The textbook `r = K = 1` case solved before; with
    // symbolic parameters it did not, for two independent reasons that both had
    // to go: the `∫ dy/h(y)` inversion insisted on literal `±1` log
    // coefficients, and the verification gate had nothing to bind `r` and `K`
    // to, so the numeric half could not run at all.
    for src in ["yp - r*y*(1 - y/K)", "yp - k*y*(1 - y/K)"] {
        let (pool, _, sol) = solve1(src);
        assert_eq!(sol.constants.len(), 1, "`{src}`");
        let y_of_x = explicit_of(&sol);
        for name in ["K", "exp"] {
            assert!(
                pool.display(y_of_x).to_string().contains(name),
                "`{src}`: expected `{name}` in {}",
                pool.display(y_of_x)
            );
        }
    }
    // The numeric-parameter logistic still solves, explicitly.
    let (_, _, sol) = solve1("yp - y*(1 - y)");
    assert!(sol.is_explicit());
}

#[test]
fn linear_handles_symbolic_and_variable_coefficients() {
    // `p` and `q` constant but symbolic, then genuinely non-constant.
    for (src, want) in [
        ("yp + p*y - q", "p"),
        ("yp + ke*y", "ke"),
        ("yp + y/x - x^2", "x"),
        ("yp - y/x - x*log(x)", "log"),
    ] {
        let (pool, _, sol) = solve1(src);
        let y_of_x = explicit_of(&sol);
        assert!(
            pool.display(y_of_x).to_string().contains(want),
            "`{src}`: expected `{want}` in {}",
            pool.display(y_of_x)
        );
        assert_eq!(sol.constants.len(), 1, "`{src}`");
    }
}

#[test]
fn bernoulli_and_riccati_still_close() {
    for src in ["yp + y - y^2", "yp - y - x*y^2", "yp - exp(x)*y^2"] {
        let (_, _, sol) = solve1(src);
        assert!(sol.is_explicit(), "`{src}`");
    }
    // Riccati with `y_p = x`.
    let (_, _, sol) = solve1("yp - y^2 + 2*x*y - x^2 - 1");
    assert_eq!(sol.method, "riccati");
}

#[test]
fn exact_integrating_factor_rescues() {
    // Near-exact equations: `M dx + N dy` is fixed only up to a common factor
    // by `y' = f(x, y)`, and the arbitrary choice is almost never the exact
    // one.  Each of these needs one of the two standard rescues.
    for (src, method) in [
        // μ(y) = y⁻⁴
        ("(2*x*y) + (y^2 - 3*x^2)*yp", "exact_integrating_factor_y"),
        // μ(x) = x.  Also Bernoulli (n = −1): `y' + y/x = −(x+1)/y`.
        ("(x^2 + y^2 + x) + x*y*yp", "exact_integrating_factor_x"),
        // μ(y) = y
        ("y + (2*x - y*exp(y))*yp", "exact_integrating_factor_y"),
    ] {
        let (_, _, sol) = solve1(src);
        // A near-exact equation that is also Bernoulli may be answered by
        // that earlier class (G4 closes its residual exactly).
        assert!(
            sol.method == method || sol.method == "bernoulli",
            "`{src}`: {}",
            sol.method
        );
        assert_eq!(sol.constants.len(), 1, "`{src}`");
    }
    // And a genuinely exact one still goes through the plain route.
    let (_, _, sol) = solve1("(2*x + y) + (x + 2*y)*yp");
    assert_eq!(sol.method, "exact");
}

#[test]
fn homogeneous_quotients_are_recognised() {
    // `(x+y)/(x−y)` is homogeneous of degree zero, but substituting `y = v·x`
    // leaves an `x` that no rule set cancels — the reciprocal wraps a *sum*.
    // The class used to decline two equations out of its own chapter.
    for src in ["yp - (x + y)/(x - y)", "yp - (x + 3*y)/(x - y)"] {
        let (_, _, sol) = solve1(src);
        assert_eq!(sol.method, "homogeneous", "`{src}`");
    }
    // `(x² + y²)/(x·y) = x/y + y/x` is also Bernoulli (n = −1), the earlier
    // class; since G4 closes its residual exactly it is answered there.
    let (_, _, sol) = solve1("yp - (x^2 + y^2)/(x*y)");
    assert!(
        matches!(sol.method, "homogeneous" | "bernoulli"),
        "{}",
        sol.method
    );
    // The same equation with the quotient cleared is solved too — by the exact
    // class, which comes first and also handles it.  What matters is that it
    // is answered and verified, not which of the two overlapping classes wins.
    let (_, _, sol) = solve1("yp*y*x - y^2 - x^2");
    assert!(sol.is_explicit());
}

#[test]
fn implicit_solutions_are_labelled_rather_than_disguised() {
    // Separable and exact equations often have no closed form for `y`.  The
    // answer is then the relation, and the API must make that impossible to
    // misread: `y_of_x()` is `None` and the relation is somewhere else.
    for src in [
        // ∫ dy/sin y = log tan(y/2): no inverse this code can write down.
        "yp - sin(x)*sin(y)",
        // exact, potential eˣ·sin y = C.
        "exp(x)*sin(y) + exp(x)*cos(y)*yp",
        // near-exact, rescued by μ(y) = y; the potential mixes `y²eʸ` with
        // `x·y²` and is not solvable for `y` by anything here.
        "y + (2*x - y*exp(y))*yp",
    ] {
        let (pool, input, sol) = solve1(src);
        assert!(!sol.is_explicit(), "`{src}`: expected an implicit answer");
        assert!(sol.y_of_x().is_none(), "`{src}`: y_of_x must be None");
        let rel = sol
            .implicit_relation()
            .expect("an implicit solution carries a relation");
        assert!(super::contains(rel, input.y, &pool), "`{src}`");
        assert!(super::contains(rel, sol.constants[0], &pool), "`{src}`");
        // The relation verifies as a relation, through the implicit gate.
        implicit_relation_is_zero(&input, rel, &sol.constants, &pool)
            .unwrap_or_else(|e| panic!("`{src}`: relation does not verify: {e}"));
    }
}

#[test]
fn implicit_only_answer_is_not_an_explicit_solution() {
    // The seam between the two entry points.  `DsolveSolution::y_of_x` is an
    // `ExprId`, not an `Option`, so there is nothing honest to put in it for a
    // relation `G(x, y) = 0`; `dsolve` therefore declines and says where the
    // answer is, rather than handing back an empty `DsolveResult` (which reads
    // as "no solution") or a relation dressed as `y(x)` (which is wrong).
    let pool = ExprPool::new();
    let input = super::corpus::build_ode(1, "exp(x)*sin(y) + exp(x)*cos(y)*yp", &pool)
        .expect("corpus source parses");

    let report = dsolve_with(&input, &AssumptionContext::new(), &pool)
        .expect("dsolve_with reports the relation");
    assert_eq!(report.branches.len(), 1);
    assert!(!report.branches[0].is_explicit());

    match dsolve(&input, &pool) {
        Ok(res) => panic!(
            "dsolve must not report an implicit relation as y(x); got {} branch(es)",
            res.solutions.len()
        ),
        Err(e) => {
            let m = e.to_string();
            assert!(m.contains("implicit"), "decline does not say why: {m}");
            assert!(m.contains("dsolve_with"), "decline does not say where: {m}");
        }
    }

    // An explicit answer still comes through `dsolve` unchanged.
    let lin = super::corpus::build_ode(1, "yp - y", &pool).expect("corpus source parses");
    let res = dsolve(&lin, &pool).expect("y' = y is explicit");
    assert_eq!(res.solutions.len(), 1);
    residual_is_zero(
        &lin,
        res.solutions[0].y_of_x,
        &res.solutions[0].constants,
        &pool,
    )
    .expect("dsolve's explicit answer verifies");
}

#[test]
fn an_explicit_answer_wins_over_an_implicit_one() {
    // `y' = eˣ·y²` separates to `−1/y = eˣ + C`, which this code does not
    // invert and would hand back as a relation; Bernoulli solves it for `y`.
    // The cascade must not stop at the first class that merely *answers*.
    let (pool, _, sol) = solve1("yp - exp(x)*y^2");
    assert!(sol.is_explicit());
    assert_eq!(sol.method, "bernoulli");
    // …and the constant is `C1`, not `C2`: a class that tried and did not
    // answer must not leave its footprint in the answer.
    assert_eq!(sol.constants.len(), 1);
    assert_eq!(pool.display(sol.constants[0]).to_string(), "C1");
}

/// Build `y' = y` and a relation in `x`, `y`, `C1`, for the implicit-gate
/// tests.  Returns `(pool, input, relation, c1)`.
fn implicit_fixture(relation_src: &str) -> (ExprPool, OdeInput, ExprId, ExprId) {
    use crate::parse::parse;
    use std::collections::HashMap;
    let pool = ExprPool::new();
    let input = super::corpus::build_ode(1, "yp - y", &pool).expect("parses");
    let c1 = pool.symbol("C1", Domain::Real);
    let mut syms: HashMap<String, ExprId> = HashMap::new();
    syms.insert("x".to_owned(), input.x);
    syms.insert("y".to_owned(), input.y);
    syms.insert("C1".to_owned(), c1);
    let rel = parse(relation_src, &pool, &mut syms).expect("relation parses");
    let rel = simp(rel, &pool);
    (pool, input, rel, c1)
}

#[test]
fn the_implicit_gate_certifies_a_relation_and_refuses_a_wrong_one() {
    // `y' = y` has the general solution `log y − x = C`.
    let (pool, input, rel, c1) = implicit_fixture("log(y) - x - C1");
    implicit_relation_is_zero(&input, rel, &[c1], &pool).expect("the true relation must certify");

    // Every one of these is wrong for `y' = y`, and each is wrong in a way the
    // gate has to catch on its own terms: a rescaled slope field, a relation
    // belonging to a different equation, and one that is not a family at all.
    for src in [
        "log(y) - 2*x - C1", // slope 2y, not y
        "y^2 + x^2 - C1",    // the circle: y' = −x/y
        "log(y) - x",        // no constant — a single curve, not a general solution
        "x - C1",            // no y at all
    ] {
        let (pool, input, rel, c1) = implicit_fixture(src);
        assert!(
            implicit_relation_is_zero(&input, rel, &[c1], &pool).is_err(),
            "`{src}` must not certify as a general solution of y' = y"
        );
    }
}

#[test]
fn the_implicit_gate_refuses_a_slope_field_that_mentions_the_constant() {
    // `y − C·eˣ = 0` *is* a general solution of `y' = y`, and the gate refuses
    // it anyway: `−Gₓ/G_y = C·eˣ` is only the right slope *on* that curve, so
    // the free-`(x, y)` sampling the gate is built on cannot be run.  Refusing
    // is the conservative direction — no wrong answer is returned, the class
    // simply falls through to a form that can be checked (here `y = C·eˣ`,
    // which the explicit gate takes).  Pinned so the precondition is not
    // quietly dropped later.
    let (pool, input, rel, c1) = implicit_fixture("y - C1*exp(x)");
    let err = implicit_relation_is_zero(&input, rel, &[c1], &pool)
        .expect_err("a constant-dependent slope field must be refused");
    assert!(
        format!("{err}").contains("integration constant"),
        "refusal does not say why: {err}"
    );
}

#[test]
fn riccati_without_a_particular_solution_refuses_by_name() {
    // `y' = y² + x` is the Airy equation in disguise.  Refusing is correct;
    // refusing with "no implemented first-order class matched" is not, because
    // the class *was* recognised and the missing piece is nameable.
    let pool = ExprPool::new();
    let input = super::corpus::build_ode(1, "yp - y^2 - x", &pool).expect("parses");
    match solve_all(&input, &pool) {
        Err(ref e) if e.is_missing_particular_solution() => {
            assert_eq!(e.code(), "E-ODE-014");
            let m = e.to_string();
            assert!(
                m.contains("riccati"),
                "decline does not name the class: {m}"
            );
            assert!(
                m.contains("particular solution"),
                "decline does not name what is missing: {m}"
            );
        }
        Err(e) => panic!("expected a named Riccati refusal, got {e}"),
        Ok(res) => panic!("expected a refusal, got {}", res.solutions[0].render(&pool)),
    }
}

#[test]
fn a_failed_inner_integral_is_reported_as_such() {
    // The decline has to say *which* integral did not close.  `y' = 2xy + …`
    // needs `∫ e^{x²}` through the Riccati reduction; the class is named and
    // the integrand quoted, so the report points at the integration engine
    // rather than at the classifier.
    //
    // Premise: `∫ e^{x²} dx` is not elementary and Alkahest emits no `erfi`.
    // If that changes the equation will *solve*, and this test should be
    // rewritten around whatever the integrator then declines — the decline
    // path is what is worth keeping, not this particular integrand.
    let pool = ExprPool::new();
    let input = super::corpus::build_ode(1, "yp - y^2 + x^2 - 1", &pool).expect("parses");
    match solve_all(&input, &pool) {
        Err(ref e) if e.is_quadrature_failure() => {
            assert_eq!(e.code(), "E-ODE-013");
            let m = e.to_string();
            assert!(m.contains('∫'), "decline does not quote an integral: {m}");
        }
        Err(e) => panic!("expected a quadrature decline, got {e}"),
        Ok(_) => {}
    }
}

#[test]
fn general_solution_has_exactly_order_many_constants() {
    // Variation of parameters must not allocate a constant of its own: the
    // particular solution contributes none, so the count is the order.
    for (order, src) in [
        (2_usize, "ypp + y - 1/cos(x)"),
        (2, "x^2*ypp + x*yp - y - log(x)"),
        (2, "ypp - yp/x - x"),
        (3, "yppp + yp - tan(x)"),
    ] {
        let (pool, _, sol) = solve_src(order, src);
        assert_eq!(sol.constants.len(), order, "`{src}`");
        for c in &sol.constants {
            assert!(
                super::contains(explicit_of(&sol), *c, &pool),
                "`{src}`: constant {} does not appear in the solution",
                pool.display(*c)
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Constant coefficients that are *symbolic*
// ---------------------------------------------------------------------------

/// Solve `src = 0` through [`dsolve_with`] and return the report, asserting the
/// first branch verifies independently.
fn report_src(order: usize, src: &str) -> (ExprPool, OdeInput, DsolveReport) {
    let pool = ExprPool::new();
    let input = super::corpus::build_ode(order, src, &pool).expect("source parses");
    let rep = dsolve_with(&input, &AssumptionContext::new(), &pool)
        .unwrap_or_else(|e| panic!("`{src}` should solve: {e}"));
    let sol = &rep.branches[0];
    residual_is_zero(
        &input,
        sol.y_of_x().expect("an explicit solution"),
        &sol.constants,
        &pool,
    )
    .unwrap_or_else(|e| panic!("`{src}` returned an unverified solution: {e}"));
    (pool, input, rep)
}

fn nonzero_conditions(rep: &DsolveReport, pool: &ExprPool) -> Vec<String> {
    rep.side_conditions
        .iter()
        .map(|c| match c {
            SideCondition::NonZero(id) => pool.display(*id).to_string(),
            other => format!("{other:?}"),
        })
        .collect()
}

/// The damped harmonic oscillator — the case 3.9.0 refused outright.
#[test]
fn damped_oscillator_with_symbolic_zeta_and_omega() {
    let (pool, _, rep) = report_src(2, "ypp + 2*z*w*yp + w^2*y");
    let sol = &rep.branches[0];
    assert_eq!(sol.constants.len(), 2);
    assert_eq!(sol.method, "constant_coefficient_symbolic");
    // Both exponentials must be present and must involve both parameters.
    let y = pool
        .display(sol.y_of_x().expect("an explicit solution"))
        .to_string();
    assert_eq!(
        y.matches("exp(").count(),
        2,
        "expected two exponentials: {y}"
    );
    // The critically-damped branch is stated, not assumed away.
    assert_eq!(
        rep.side_conditions.len(),
        1,
        "expected exactly the discriminant condition, got {:?}",
        nonzero_conditions(&rep, &pool)
    );
    assert!(matches!(rep.side_conditions[0], SideCondition::NonZero(_)));
    assert!(
        rep.notes.iter().any(|n| n.contains("discriminant")),
        "the repeated-root case must be named in prose, got {:?}",
        rep.notes
    );
}

/// A discriminant that is *provably* zero takes the confluent branch and
/// carries no condition at all.
#[test]
fn a_provable_double_root_gets_the_secular_solution() {
    let (pool, _, rep) = report_src(2, "ypp + 2*a*yp + a^2*y");
    let sol = &rep.branches[0];
    assert_eq!(sol.method, "constant_coefficient_symbolic_repeated_root");
    assert!(
        rep.side_conditions.is_empty(),
        "nothing is undecided here: {:?}",
        nonzero_conditions(&rep, &pool)
    );
    // The second basis function must carry the secular factor `x`.
    let y = pool
        .display(sol.y_of_x().expect("an explicit solution"))
        .to_string();
    assert!(
        y.contains("x * exp") || y.contains("exp(") && y.contains("x *"),
        "expected an x·e^{{−ax}} term, got {y}"
    );
}

/// A symbolic *leading* coefficient is an assumption about the equation's
/// order, and is reported as one.
#[test]
fn a_symbolic_leading_coefficient_is_a_stated_assumption() {
    let (pool, _, rep) = report_src(2, "a*ypp + b*yp + c*y");
    let conds = nonzero_conditions(&rep, &pool);
    assert!(
        conds.iter().any(|c| c == "a"),
        "`a ≠ 0` must be stated — at a = 0 the equation is first order, not \
         second — got {conds:?}"
    );
    assert_eq!(
        conds.len(),
        2,
        "leading coefficient and discriminant: {conds:?}"
    );
}

/// A caller who rules out the confluence gets an unconditional answer.
#[test]
fn an_asserted_nonzero_discriminant_removes_the_condition() {
    let pool = ExprPool::new();
    let input = super::corpus::build_ode(2, "ypp + 2*z*w*yp + w^2*y", &pool).expect("parses");
    // The solver forms D = 4ζ²ω² − 4ω²; the caller states 4ω²(ζ²−1) ≠ 0 in the
    // equivalent spelling ζ²ω² − ω² ≠ 0, which differs by the factor 4.
    let z = pool.symbol("z", Domain::Real);
    let w = pool.symbol("w", Domain::Real);
    let w2 = pool.pow(w, pool.integer(2_i32));
    let d = pool.add(vec![
        pool.mul(vec![pool.pow(z, pool.integer(2_i32)), w2]),
        pool.mul(vec![pool.integer(-1_i32), w2]),
    ]);
    let mut assumptions = AssumptionContext::new();
    assumptions
        .refine(pool.pred_ne(d, pool.integer(0_i32)), &pool)
        .expect("satisfiable");
    let rep = dsolve_with(&input, &assumptions, &pool).expect("solves");
    assert!(
        rep.side_conditions.is_empty(),
        "the caller settled the branch, got {:?}",
        nonzero_conditions(&rep, &pool)
    );
    assert_eq!(
        rep.branches[0].method,
        "constant_coefficient_symbolic_distinct_roots"
    );
}

/// A stated *negative* discriminant selects the real oscillatory form rather
/// than complex exponentials.
#[test]
fn an_asserted_negative_discriminant_gives_the_real_oscillatory_form() {
    let pool = ExprPool::new();
    let input = super::corpus::build_ode(2, "ypp + 2*z*w*yp + w^2*y", &pool).expect("parses");
    let z = pool.symbol("z", Domain::Real);
    let w = pool.symbol("w", Domain::Real);
    let w2 = pool.pow(w, pool.integer(2_i32));
    // −D/4 = ω² − ζ²ω² > 0, i.e. the underdamped region.
    let neg_d = pool.add(vec![
        w2,
        pool.mul(vec![
            pool.integer(-1_i32),
            pool.pow(z, pool.integer(2_i32)),
            w2,
        ]),
    ]);
    let mut assumptions = AssumptionContext::new();
    assumptions
        .refine(pool.pred_gt(neg_d, pool.integer(0_i32)), &pool)
        .expect("satisfiable");
    let rep = dsolve_with(&input, &assumptions, &pool).expect("solves");
    let sol = &rep.branches[0];
    assert_eq!(sol.method, "constant_coefficient_symbolic_oscillatory");
    let y = pool
        .display(sol.y_of_x().expect("an explicit solution"))
        .to_string();
    assert!(y.contains("cos(") && y.contains("sin("), "got {y}");
    residual_is_zero(
        &input,
        sol.y_of_x().expect("an explicit solution"),
        &sol.constants,
        &pool,
    )
    .expect("the oscillatory form must verify too");
    assert!(rep.side_conditions.is_empty());
}

/// The `λᵏ` factor is peeled off, so a symbolic third-order equation with no
/// `y` term still reduces to a quadratic.
#[test]
fn a_lambda_factor_reduces_the_symbolic_degree() {
    let (pool, _, rep) = report_src(3, "yppp + 2*z*w*ypp + w^2*yp");
    let sol = &rep.branches[0];
    assert_eq!(sol.constants.len(), 3);
    let y = pool
        .display(sol.y_of_x().expect("an explicit solution"))
        .to_string();
    assert_eq!(
        y.matches("exp(").count(),
        2,
        "one constant mode + two exponentials: {y}"
    );
}

/// Beyond degree two there is no closed form, and none is invented.
#[test]
fn a_symbolic_cubic_characteristic_polynomial_is_refused() {
    let pool = ExprPool::new();
    let input = super::corpus::build_ode(3, "yppp + a*ypp + b*yp + c*y", &pool).expect("parses");
    match solve_all(&input, &pool) {
        Err(DsolveError::Unsupported(m)) => {
            assert!(
                m.contains("degree"),
                "the message must name the degree: {m}"
            );
        }
        Err(e) => panic!("expected an Unsupported decline, got {e}"),
        Ok(r) => panic!(
            "expected a decline, got {}",
            pool.display(r.solutions[0].y_of_x().expect("an explicit solution"))
        ),
    }
}

/// A numeric equation is untouched by the symbolic route: same method label,
/// same real cos/sin output, no conditions.
#[test]
fn numeric_coefficients_still_take_the_rational_route() {
    let (pool, _, rep) = report_src(2, "ypp + 2*yp + 5*y");
    let sol = &rep.branches[0];
    assert_eq!(sol.method, "constant_coefficient");
    assert!(rep.side_conditions.is_empty());
    let y = pool
        .display(sol.y_of_x().expect("an explicit solution"))
        .to_string();
    assert!(y.contains("cos(") && y.contains("sin("), "got {y}");
}

/// Every symbolic corpus entry solves *and* verifies independently.
#[test]
fn symbolic_corpus_entries_all_verify() {
    for (class, name, order, src) in super::corpus::CORPUS {
        if *class != "cc-sym" {
            continue;
        }
        let pool = ExprPool::new();
        let input = super::corpus::build_ode(*order, src, &pool).expect("parses");
        let res = solve_all(&input, &pool).unwrap_or_else(|e| panic!("`{name}` should solve: {e}"));
        let sol = &res.solutions[0];
        assert_eq!(sol.constants.len(), *order, "`{name}` constant count");
        residual_is_zero(
            &input,
            sol.y_of_x().expect("an explicit solution"),
            &sol.constants,
            &pool,
        )
        .unwrap_or_else(|e| panic!("`{name}` returned an unverified solution: {e}"));
    }
}

/// The parametric gate must **refuse** a candidate that is wrong in the
/// parameters even though it is right at one convenient value of them.
#[test]
fn a_candidate_right_at_one_parameter_value_only_is_refused() {
    let pool = ExprPool::new();
    let input = super::corpus::build_ode(2, "ypp + 2*z*w*yp + w^2*y", &pool).expect("parses");
    // y = C1·e^{−ωx}: a solution exactly when ζ = 1, not in general.
    let w = pool.symbol("w", Domain::Real);
    let c1 = pool.symbol("C1", Domain::Real);
    let arg = pool.mul(vec![pool.integer(-1_i32), w, input.x]);
    let bogus = pool.mul(vec![c1, pool.func("exp", vec![arg])]);
    assert!(
        residual_is_zero(&input, bogus, &[c1], &pool).is_err(),
        "a candidate that only works at ζ = 1 must not be certified"
    );
}

// ---------------------------------------------------------------------------
// Global validity: no sawtooth particular solutions
// ---------------------------------------------------------------------------

fn eval_at(e: ExprId, x: ExprId, v: f64, pool: &ExprPool) -> f64 {
    let mut env = HashMap::new();
    env.insert(x, v);
    crate::jit::eval_interp(e, &env, pool).expect("evaluable")
}

/// `y'' + y = cos³x` used to come back with `sin x·atan(tan(x/2))` in its
/// particular solution: `y′` jumped by 2.36 at every odd multiple of π.
#[test]
fn cos_cubed_forcing_gives_a_global_solution() {
    let (p, x, y) = setup();
    let (input, _yp, ypp) = OdeInput::second_order(x, y, &p);
    let cos3 = p.pow(p.func("cos", vec![x]), p.integer(3_i32));
    let input = input.with_equation(p.add(vec![ypp, y, p.mul(vec![p.integer(-1_i32), cos3])]));
    let res = solve_all(&input, &p).expect("y'' + y = cos³x should solve");
    let sol = &res.solutions[0];
    assert_verifies(&input, sol, &p);
    let mut zero = HashMap::new();
    for &c in &sol.constants {
        zero.insert(c, p.integer(0_i32));
    }
    let yp = crate::kernel::subs(explicit_of(sol), &zero, &p);
    let d = ddx(yp, x, &p).unwrap();
    for k in [-3.0, -1.0, 1.0, 3.0] {
        let at = k * std::f64::consts::PI;
        let jump = (eval_at(d, x, at + 1e-8, &p) - eval_at(d, x, at - 1e-8, &p)).abs();
        assert!(jump < 1e-5, "y′ jumps by {jump} at {k}π: {}", p.display(yp));
    }
    // (3/8)·x·sin x is the resonant part: y_p(x)/x → (3/8)·sin x for large x.
    let big = 1000.0 * std::f64::consts::PI + std::f64::consts::FRAC_PI_2;
    assert!((eval_at(yp, x, big, &p) / big - 0.375).abs() < 1e-3);
}

/// The gate itself: `atan(tan(x/2))` has derivative `1/2` wherever it is
/// defined, so it passes every residual sample of `y′ = 1/2` — and is still
/// not a solution on any interval containing π.
#[test]
fn sawtooth_candidate_is_refused() {
    let (p, x, y) = setup();
    let (input, yp) = OdeInput::first_order(x, y, &p);
    let input = input.with_equation(p.add(vec![yp, p.rational(-1_i32, 2_i32)]));
    let half_x = p.mul(vec![p.rational(1_i32, 2_i32), x]);
    let sawtooth = p.func("atan", vec![p.func("tan", vec![half_x])]);
    let err = residual_is_zero(&input, sawtooth, &[], &p).expect_err("piecewise candidate");
    assert!(err.to_string().contains("jumps"), "{err}");
    // The global solution is still accepted.
    residual_is_zero(&input, half_x, &[], &p).expect("x/2 solves y′ = 1/2");
}

/// A candidate that agrees near the origin and nowhere else is refused by the
/// wide-range residual check.
#[test]
fn candidate_wrong_away_from_origin_is_refused() {
    let (p, x, y) = setup();
    let (input, yp) = OdeInput::first_order(x, y, &p);
    // y′ = cos x; candidate sin x + x⁹/10⁹: its residual 9x⁸/10⁹ is below the
    // gate's tolerance on (0, 1).
    let input = input.with_equation(p.add(vec![
        yp,
        p.mul(vec![p.integer(-1_i32), p.func("cos", vec![x])]),
    ]));
    let cand = p.add(vec![
        p.func("sin", vec![x]),
        p.mul(vec![
            p.rational(1_i32, 1_000_000_000_i32),
            p.pow(x, p.integer(9_i32)),
        ]),
    ]);
    assert!(residual_is_zero(&input, cand, &[], &p).is_err());
}

// ---------------------------------------------------------------------------
// Airy, Bessel and y-absent second order (special_linear)
// ---------------------------------------------------------------------------

/// Solve `build(x, y, y', y'') = 0`, assert one verified explicit branch whose
/// text mentions `needle`, with two constants.
fn special_case(
    build: impl Fn(&ExprPool, ExprId, ExprId, ExprId, ExprId) -> ExprId,
    needle: &str,
    method: &str,
) {
    let (p, x, y) = setup();
    let (input, yp, ypp) = OdeInput::second_order(x, y, &p);
    let input = input.with_equation(build(&p, x, y, yp, ypp));
    let res = solve_all(&input, &p).expect("solves");
    let sol = &res.solutions[0];
    assert_verifies(&input, sol, &p);
    let text = p.display(explicit_of(sol)).to_string();
    assert!(text.contains(needle), "{text}");
    assert_eq!(sol.method, method);
    assert_eq!(sol.constants.len(), 2);
}

#[test]
fn airy_equation() {
    // y'' − x y = 0
    special_case(
        |p, x, y, _yp, ypp| p.add(vec![ypp, p.mul(vec![p.integer(-1_i32), x, y])]),
        "airy_ai",
        "airy",
    );
}

#[test]
fn airy_equation_scaled_and_shifted_with_damping() {
    // y'' + 2y' − (8x + 1) y = 0
    special_case(
        |p, x, y, yp, ypp| {
            let q = p.add(vec![p.mul(vec![p.integer(8_i32), x]), p.integer(1_i32)]);
            p.add(vec![
                ypp,
                p.mul(vec![p.integer(2_i32), yp]),
                p.mul(vec![p.integer(-1_i32), q, y]),
            ])
        },
        "airy_bi",
        "airy",
    );
}

#[test]
fn bessel_order_zero() {
    // x² y'' + x y' + x² y = 0
    special_case(
        |p, x, y, yp, ypp| {
            let x2 = p.pow(x, p.integer(2_i32));
            p.add(vec![
                p.mul(vec![x2, ypp]),
                p.mul(vec![x, yp]),
                p.mul(vec![x2, y]),
            ])
        },
        "bessel_j",
        "bessel",
    );
}

#[test]
fn modified_bessel_scaled_argument() {
    // x² y'' + x y' − (4x² + 1) y = 0  →  I_1(2x), K_1(2x)
    special_case(
        |p, x, y, yp, ypp| {
            let x2 = p.pow(x, p.integer(2_i32));
            let q = p.add(vec![p.mul(vec![p.integer(4_i32), x2]), p.integer(1_i32)]);
            p.add(vec![
                p.mul(vec![x2, ypp]),
                p.mul(vec![x, yp]),
                p.mul(vec![p.integer(-1_i32), q, y]),
            ])
        },
        "bessel_k",
        "bessel",
    );
}

#[test]
fn bessel_family_with_power_prefactor() {
    // x y'' + 2 y' + x y = 0  →  x^{−1/2} J_{1/2}(x), x^{−1/2} Y_{1/2}(x)
    special_case(
        |p, x, y, yp, ypp| {
            p.add(vec![
                p.mul(vec![x, ypp]),
                p.mul(vec![p.integer(2_i32), yp]),
                p.mul(vec![x, y]),
            ])
        },
        "bessel_y",
        "bessel",
    );
}

#[test]
fn y_absent_nonlinear_second_order() {
    // y'' − y'² = 0
    special_case(
        |p, _x, _y, yp, ypp| {
            p.add(vec![
                ypp,
                p.mul(vec![p.integer(-1_i32), p.pow(yp, p.integer(2_i32))]),
            ])
        },
        "log",
        "reduction_of_order_y_absent",
    );
}

#[test]
fn imaginary_bessel_order_is_not_claimed() {
    // x² y'' + x y' + (x² + 1) y = 0 has ν² = −1: whatever is returned must
    // verify, and it is not a real-order Bessel basis.
    let (p, x, y) = setup();
    let (input, yp, ypp) = OdeInput::second_order(x, y, &p);
    let x2 = p.pow(x, p.integer(2_i32));
    let eq = p.add(vec![
        p.mul(vec![x2, ypp]),
        p.mul(vec![x, yp]),
        p.mul(vec![p.add(vec![x2, p.integer(1_i32)]), y]),
    ]);
    let input = input.with_equation(eq);
    if let Ok(res) = solve_all(&input, &p) {
        for sol in &res.solutions {
            assert_verifies(&input, sol, &p);
            assert_ne!(sol.method, "bessel");
        }
    }
}

// ---------------------------------------------------------------------------
// Exact characteristic roots, Euler of any order, x-absent, polynomial
// solutions, symbolic Bernoulli
// ---------------------------------------------------------------------------

/// No `Float` node anywhere in `e`.
fn has_float(e: ExprId, p: &ExprPool) -> bool {
    match p.get(e) {
        ExprData::Float(_) => true,
        ExprData::Add(xs) | ExprData::Mul(xs) | ExprData::Func { args: xs, .. } => {
            xs.iter().any(|&a| has_float(a, p))
        }
        ExprData::Pow { base, exp } => has_float(base, p) || has_float(exp, p),
        _ => false,
    }
}

/// Solve `build(x, y, derivs) = 0` of the given order and return the branch.
fn solve_order(
    order: usize,
    build: impl Fn(&ExprPool, ExprId, ExprId, &[ExprId]) -> ExprId,
) -> (ExprPool, OdeInput, DsolveBranch) {
    let (p, x, y) = setup();
    let (input, ds) = OdeInput::higher_order(x, y, order, &p);
    let eq = build(&p, x, y, &ds);
    let input = input.with_equation(eq);
    let res = solve_all(&input, &p).expect("solves");
    let sol = res.solutions[0].clone();
    (p, input, sol)
}

#[test]
fn third_order_cube_roots_of_unity_are_exact() {
    // y''' − y = 0: e^x, e^{−x/2}cos(√3x/2), e^{−x/2}sin(√3x/2) — no floats.
    let (p, input, sol) = solve_order(3, |p, _x, y, d| {
        p.add(vec![d[2], p.mul(vec![p.integer(-1_i32), y])])
    });
    assert_verifies(&input, &sol, &p);
    let y = explicit_of(&sol);
    assert!(!has_float(y, &p), "{}", p.display(y));
    assert!(
        p.display(y).to_string().contains("sqrt(3)"),
        "{}",
        p.display(y)
    );
}

#[test]
fn quartic_x4_plus_1_characteristic() {
    // y'''' + y = 0: λ⁴ + 1 is irreducible over ℚ; roots (±1 ± i)/√2.
    let (p, input, sol) = solve_order(4, |p, _x, y, d| p.add(vec![d[3], y]));
    assert_verifies(&input, &sol, &p);
    assert!(!has_float(explicit_of(&sol), &p));
    assert_eq!(sol.constants.len(), 4);
}

#[test]
fn irreducible_cubic_with_one_real_root() {
    // y''' − 2y = 0: λ = ∛2 and a complex pair.
    let (p, input, sol) = solve_order(3, |p, _x, y, d| {
        p.add(vec![d[2], p.mul(vec![p.integer(-2_i32), y])])
    });
    assert_verifies(&input, &sol, &p);
    assert!(!has_float(explicit_of(&sol), &p));
}

#[test]
fn repeated_complex_roots_with_resonant_forcing() {
    // y'''' + 2y'' + y = sin x: (λ² + 1)², forcing resonant twice.
    let (p, input, sol) = solve_order(4, |p, x, y, d| {
        p.add(vec![
            d[3],
            p.mul(vec![p.integer(2_i32), d[1]]),
            y,
            p.mul(vec![p.integer(-1_i32), p.func("sin", vec![x])]),
        ])
    });
    assert_verifies(&input, &sol, &p);
    assert!(!has_float(explicit_of(&sol), &p));
}

#[test]
fn sqrt_two_roots_are_radicals() {
    // y'' − 2y = 0: e^{±√2 x}.
    let (p, input, sol) = solve_order(2, |p, _x, y, d| {
        p.add(vec![d[1], p.mul(vec![p.integer(-2_i32), y])])
    });
    assert_verifies(&input, &sol, &p);
    let y = explicit_of(&sol);
    assert!(!has_float(y, &p));
    assert!(p.display(y).to_string().contains("sqrt(2)"));
}

#[test]
fn third_order_euler_cauchy() {
    // x³y''' + xy' − y = 0: indicial (m − 1)³, basis x, x log x, x log² x.
    let (p, input, sol) = solve_order(3, |p, x, y, d| {
        p.add(vec![
            p.mul(vec![p.pow(x, p.integer(3_i32)), d[2]]),
            p.mul(vec![x, d[0]]),
            p.mul(vec![p.integer(-1_i32), y]),
        ])
    });
    assert_verifies(&input, &sol, &p);
    assert_eq!(sol.method, "euler_cauchy");
    assert_eq!(sol.constants.len(), 3);
}

#[test]
fn autonomous_reduction_gives_an_explicit_solution() {
    // y·y'' − y'² = 0  →  y = C·e^{Kx}.
    let (p, input, sol) = solve_order(2, |p, _x, y, d| {
        p.add(vec![
            p.mul(vec![y, d[1]]),
            p.mul(vec![p.integer(-1_i32), p.pow(d[0], p.integer(2_i32))]),
        ])
    });
    assert_verifies(&input, &sol, &p);
    assert_eq!(sol.method, "autonomous_x_absent");
    assert_eq!(sol.constants.len(), 2);
}

#[test]
fn autonomous_reduction_implicit_answer_verifies() {
    // y'' = 2y³: ∫dy/√(y⁴ + C₁) is elliptic; whatever comes back is verified,
    // explicit or implicit (second-order implicit gate).
    let (p, x, y) = setup();
    let (input, ds) = OdeInput::higher_order(x, y, 2, &p);
    let eq = p.add(vec![
        ds[1],
        p.mul(vec![p.integer(-2_i32), p.pow(y, p.integer(3_i32))]),
    ]);
    let input = input.with_equation(eq);
    if let Ok(res) = solve_all(&input, &p) {
        let sol = &res.solutions[0];
        match sol.form {
            SolutionForm::Explicit(e) => {
                residual_is_zero(&input, e, &sol.constants, &p).expect("verifies")
            }
            SolutionForm::Implicit(g) => {
                special_linear::second_order_implicit_is_zero(&input, g, &sol.constants, &p)
                    .expect("verifies")
            }
        }
    }
}

#[test]
fn second_order_implicit_gate_rejects_a_wrong_relation() {
    // y'' = y with the (wrong) relation y² − x − C₂ = 0.
    let (p, x, y) = setup();
    let (input, ds) = OdeInput::higher_order(x, y, 2, &p);
    let input = input.with_equation(p.add(vec![ds[1], p.mul(vec![p.integer(-1_i32), y])]));
    let c2 = p.symbol("C2", Domain::Real);
    let g = p.add(vec![
        p.pow(y, p.integer(2_i32)),
        p.mul(vec![p.integer(-1_i32), x]),
        p.mul(vec![p.integer(-1_i32), c2]),
    ]);
    assert!(special_linear::second_order_implicit_is_zero(&input, g, &[c2], &p).is_err());
}

#[test]
fn legendre_two_polynomial_or_reduced_basis() {
    // (1 − x²)y'' − 2xy' + 6y = 0: P₂ plus a second solution.
    let (p, input, sol) = solve_order(2, |p, x, y, d| {
        let x2 = p.pow(x, p.integer(2_i32));
        p.add(vec![
            p.mul(vec![
                p.add(vec![p.integer(1_i32), p.mul(vec![p.integer(-1_i32), x2])]),
                d[1],
            ]),
            p.mul(vec![p.integer(-2_i32), x, d[0]]),
            p.mul(vec![p.integer(6_i32), y]),
        ])
    });
    assert_verifies(&input, &sol, &p);
    assert_eq!(sol.constants.len(), 2);
}

#[test]
fn bernoulli_with_a_symbolic_exponent() {
    // y' + y − yⁿ = 0
    let (p, x, y) = setup();
    let n = p.symbol("n", Domain::Real);
    let (input, yp) = OdeInput::first_order(x, y, &p);
    let eq = p.add(vec![yp, y, p.mul(vec![p.integer(-1_i32), p.pow(y, n)])]);
    let input = input.with_equation(eq);
    let res = solve_all(&input, &p).expect("solves");
    assert_eq!(res.solutions[0].method, "bernoulli");
    assert_verifies(&input, &res.solutions[0], &p);
}

#[test]
fn riccati_with_a_reciprocal_particular_solution() {
    // y' + y² − 2/x² = 0, particular 2/x.
    let (p, x, y) = setup();
    let (input, yp) = OdeInput::first_order(x, y, &p);
    let eq = p.add(vec![
        yp,
        p.pow(y, p.integer(2_i32)),
        p.mul(vec![p.integer(-2_i32), p.pow(x, p.integer(-2_i32))]),
    ]);
    let input = input.with_equation(eq);
    let res = solve_all(&input, &p).expect("solves");
    assert_verifies(&input, &res.solutions[0], &p);
}

// ---------------------------------------------------------------------------
// Autonomous y'' = f(y): elliptic inversions and Liouville
// ---------------------------------------------------------------------------

/// `y'' = f(y)` solved, verified, with the expected method and head.
fn autonomous_case(f: impl Fn(&ExprPool, ExprId) -> ExprId, method: &str, head: &str) {
    let (p, input, sol) = solve_order(2, |p, _x, y, d| {
        p.add(vec![d[1], p.mul(vec![p.integer(-1_i32), f(p, y)])])
    });
    assert_verifies(&input, &sol, &p);
    assert_eq!(sol.method, method, "{}", sol.render(&p));
    assert_eq!(sol.constants.len(), 2);
    let shown = p.display(explicit_of(&sol)).to_string();
    assert!(shown.contains(head), "{shown}");
    // `erfi` is the real primitive, not `−i·erf(i·z)`.
    if head == "erfi(" {
        assert!(!shown.contains("erf("), "{shown}");
    }
}

#[test]
fn autonomous_quadratic_is_weierstrass_p() {
    // y'' = 6y²  →  y = ℘(x + C₂; 0, C₁)
    autonomous_case(
        |p, y| p.mul(vec![p.integer(6_i32), p.pow(y, p.integer(2_i32))]),
        "autonomous_weierstrass",
        "WeierstrassP",
    );
    // y'' = 3y² − 2y + 1: shifted and scaled ℘ with g₂ ≠ 0.
    autonomous_case(
        |p, y| {
            p.add(vec![
                p.mul(vec![p.integer(3_i32), p.pow(y, p.integer(2_i32))]),
                p.mul(vec![p.integer(-2_i32), y]),
                p.integer(1_i32),
            ])
        },
        "autonomous_weierstrass",
        "WeierstrassP",
    );
}

#[test]
fn autonomous_cubic_is_jacobi() {
    // y'' = 2y³ → nc(…|½); y'' = −2y³ → cn(…|½); y'' = ±y ± y³ → cn.
    autonomous_case(
        |p, y| p.mul(vec![p.integer(2_i32), p.pow(y, p.integer(3_i32))]),
        "autonomous_jacobi",
        "JacobiCN",
    );
    autonomous_case(
        |p, y| p.mul(vec![p.integer(-2_i32), p.pow(y, p.integer(3_i32))]),
        "autonomous_jacobi",
        "JacobiCN",
    );
    for (c1, c3) in [(1, -1), (-1, 1), (-1, -1)] {
        autonomous_case(
            |p, y| {
                p.add(vec![
                    p.mul(vec![p.integer(c1), y]),
                    p.mul(vec![p.integer(c3), p.pow(y, p.integer(3_i32))]),
                ])
            },
            "autonomous_jacobi",
            "JacobiCN",
        );
    }
}

#[test]
fn pendulum_is_jacobi_amplitude() {
    // y'' + sin y = 0 and the inverted pendulum y'' = sin y.
    for k in [-1, 1] {
        autonomous_case(
            |p, y| p.mul(vec![p.integer(k), p.func("sin", vec![y])]),
            "autonomous_pendulum",
            "JacobiAmplitude",
        );
    }
}

#[test]
fn liouville_exponential_nonlinearity() {
    // y'' = e^y (cos form) and y'' = −2e^{3y} (cosh form).
    autonomous_case(|p, y| p.func("exp", vec![y]), "autonomous_liouville", "cos");
    autonomous_case(
        |p, y| {
            p.mul(vec![
                p.integer(-2_i32),
                p.func("exp", vec![p.mul(vec![p.integer(3_i32), y])]),
            ])
        },
        "autonomous_liouville",
        "cosh",
    );
}

#[test]
fn ermakov_pinney_inverse_cube() {
    // y'' = 1/y³  →  y = √(C₁(x + C₂)² + 1/C₁)
    autonomous_case(
        |p, y| p.pow(y, p.integer(-3_i32)),
        "autonomous_ermakov",
        "C1",
    );
}

#[test]
fn autonomous_wrong_elliptic_candidate_is_refused() {
    // ℘ with the wrong invariant g₂ does not solve y'' = 6y²: the gate must
    // refuse it even though it has the right head and shape.
    let (p, x, y) = setup();
    let (input, ds) = OdeInput::higher_order(x, y, 2, &p);
    let eq = p.add(vec![
        ds[1],
        p.mul(vec![p.integer(-6_i32), p.pow(y, p.integer(2_i32))]),
    ]);
    let input = input.with_equation(eq);
    let c1 = p.symbol("C1", Domain::Real);
    let c2 = p.symbol("C2", Domain::Real);
    let wrong = p.func(
        "WeierstrassP",
        vec![p.add(vec![x, c2]), p.integer(1_i32), c1],
    );
    assert!(residual_is_zero(&input, wrong, &[c1, c2], &p).is_err());
    // …and a bare cn with the wrong scaling for y'' = y − y³ likewise.
    let eq2 = p.add(vec![
        ds[1],
        p.mul(vec![p.integer(-1_i32), y]),
        p.pow(y, p.integer(3_i32)),
    ]);
    let input2 = input.clone().with_equation(eq2);
    let wrong2 = p.func("JacobiCN", vec![p.add(vec![x, c2]), c1]);
    assert!(residual_is_zero(&input2, wrong2, &[c1, c2], &p).is_err());
}

// ---------------------------------------------------------------------------
// Special second solutions (erf/erfi/Ei) by reduction of order
// ---------------------------------------------------------------------------

/// `a₂ y'' + a₁ y' + a₀ y = 0` with polynomial coefficients given as
/// `(a2, a1, a0)` builders; returns the rendered solution after verifying it.
fn special_second_solution(
    build: impl Fn(&ExprPool, ExprId) -> (ExprId, ExprId, ExprId),
    head: &str,
) {
    let (p, input, sol) = solve_order(2, |p, x, y, d| {
        let (a2, a1, a0) = build(p, x);
        p.add(vec![
            p.mul(vec![a2, d[1]]),
            p.mul(vec![a1, d[0]]),
            p.mul(vec![a0, y]),
        ])
    });
    assert_verifies(&input, &sol, &p);
    assert_eq!(sol.constants.len(), 2);
    let shown = p.display(explicit_of(&sol)).to_string();
    assert!(shown.contains(head), "{shown}");
    // `erfi` is the real primitive, not `−i·erf(i·z)`.
    if head == "erfi(" {
        assert!(!shown.contains("erf("), "{shown}");
    }
}

#[test]
fn hermite_second_solution_uses_erfi() {
    // y'' − 2x y' + 4y = 0 (H₂) and y'' − 2x y' + 6y = 0 (H₃).
    for n in [4, 6] {
        special_second_solution(
            |p, x| {
                (
                    p.integer(1_i32),
                    p.mul(vec![p.integer(-2_i32), x]),
                    p.integer(n),
                )
            },
            "erfi(",
        );
    }
}

#[test]
fn laguerre_second_solution_uses_ei() {
    // x y'' + (1 − x) y' + n y = 0, n = 1, 2.
    for n in [1, 2] {
        special_second_solution(
            |p, x| {
                (
                    x,
                    p.add(vec![p.integer(1_i32), p.mul(vec![p.integer(-1_i32), x])]),
                    p.integer(n),
                )
            },
            "Ei",
        );
    }
}

#[test]
fn gaussian_first_solution_gives_an_erfi_second() {
    // y'' + x y' + y = 0: y₁ = e^{−x²/2}, y₂ = e^{−x²/2}·∫e^{x²/2}.
    special_second_solution(|p, x| (p.integer(1_i32), x, p.integer(1_i32)), "erfi(");
}

// ---------------------------------------------------------------------------
// Lagrange (d'Alembert) equations, parametric
// ---------------------------------------------------------------------------

#[test]
fn lagrange_equation_parametric_solution_and_singular_line() {
    // y = 2x y' + y'²: x = C/p² − 2p/3, y = 2C/p − p²/3; singular y = 0.
    let (p, x, y) = setup();
    let (input, yp) = OdeInput::first_order(x, y, &p);
    let eq = p.add(vec![
        y,
        p.mul(vec![p.integer(-2_i32), x, yp]),
        p.mul(vec![p.integer(-1_i32), p.pow(yp, p.integer(2_i32))]),
    ]);
    let input = input.with_equation(eq);
    // Not an explicit/implicit class: dsolve declines …
    assert!(dsolve_with(&input, &AssumptionContext::new(), &p).is_err());
    // … and the parametric solver answers.
    let rep = dsolve_parametric(&input, &p).expect("parametric");
    let br = &rep.branches[0];
    assert_eq!(br.method, "lagrange_parametric");
    assert_eq!(br.constants.len(), 1);
    lagrange::parametric_is_verified(
        &input,
        br.parameter,
        br.x_of_p,
        br.y_of_p,
        &br.constants,
        &p,
    )
    .expect("verifies");
    assert_eq!(rep.singular, vec![p.integer(0_i32)]);
    // A wrong curve is refused.
    let wrong_y = p.add(vec![br.y_of_p, p.integer(1_i32)]);
    assert!(lagrange::parametric_is_verified(
        &input,
        br.parameter,
        br.x_of_p,
        wrong_y,
        &br.constants,
        &p
    )
    .is_err());
}

#[test]
fn lagrange_with_nonlinear_f() {
    // y = x y'² + y'  (f = p², g = p): singular lines at p = 0 and p = 1.
    let (p, x, y) = setup();
    let (input, yp) = OdeInput::first_order(x, y, &p);
    let eq = p.add(vec![
        y,
        p.mul(vec![p.integer(-1_i32), x, p.pow(yp, p.integer(2_i32))]),
        p.mul(vec![p.integer(-1_i32), yp]),
    ]);
    let input = input.with_equation(eq);
    let rep = dsolve_parametric(&input, &p).expect("parametric");
    let br = &rep.branches[0];
    lagrange::parametric_is_verified(
        &input,
        br.parameter,
        br.x_of_p,
        br.y_of_p,
        &br.constants,
        &p,
    )
    .expect("verifies");
    assert_eq!(rep.singular.len(), 2, "{:?}", rep.singular);
}

#[test]
fn clairaut_is_not_reported_parametrically() {
    let (p, x, y) = setup();
    let (input, yp) = OdeInput::first_order(x, y, &p);
    let eq = p.add(vec![
        y,
        p.mul(vec![p.integer(-1_i32), x, yp]),
        p.mul(vec![p.integer(-1_i32), p.pow(yp, p.integer(2_i32))]),
    ]);
    let input = input.with_equation(eq);
    assert!(dsolve_parametric(&input, &p).is_err());
}

// ---------------------------------------------------------------------------
// Second-order cascade: declines carry their reason, one route's failure does
// not end the cascade, failed routes release their constants
// ---------------------------------------------------------------------------

fn decline_of(order: usize, src: &str) -> DsolveError {
    let pool = ExprPool::new();
    let input = super::corpus::build_ode(order, src, &pool).expect("corpus source parses");
    match solve_all(&input, &pool) {
        Ok(r) => panic!(
            "`{src}` was expected to decline, got {}",
            r.solutions[0].render(&pool)
        ),
        Err(e) => e,
    }
}

/// Euler–Cauchy recognises `x²y'' − 2y = e^{x²}`, but variation of parameters
/// on its basis needs `∫ e^{x²}/x³`, which is not elementary. That `Err` used
/// to end the whole second-order solve; it is now one route's decline, and the
/// weighted-polynomial route closes the equation. Its constants are `C1, C2`:
/// the two Euler–Cauchy spent are released.
#[test]
fn a_failed_route_does_not_end_the_second_order_cascade() {
    let (pool, input, sol) = solve_src(2, "x^2*ypp - 2*y - exp(x^2)");
    assert_eq!(sol.method, "weighted_polynomial_solution");
    let names: Vec<String> = sol
        .constants
        .iter()
        .map(|c| pool.display(*c).to_string())
        .collect();
    assert_eq!(names, ["C1", "C2"], "{}", sol.render(&pool));
    assert_verifies(&input, &sol, &pool);
}

/// A nonlinear equation whose `y`-absent reduction is recognised and then
/// fails on its quadrature used to report only "not linear in y and its
/// derivatives". The route that recognised it is named, with its reason.
#[test]
fn nonlinear_second_order_decline_names_the_route() {
    let e = decline_of(2, "ypp - exp(x^2)*yp^2");
    let msg = e.to_string();
    assert!(msg.contains("y_absent:"), "{msg}");
    assert!(msg.contains("did not close"), "{msg}");
}

/// Linear, variable-coefficient, no route closes: every recognising route's
/// reason is in the error, instead of "no first solution was found for
/// reduction of order" — which was false whenever one had been.
#[test]
fn second_order_linear_decline_lists_each_route() {
    let e = decline_of(2, "x^2*ypp - 2*y - exp(x)*sin(x)");
    let msg = e.to_string();
    assert!(msg.contains("euler_cauchy:"), "{msg}");
    assert!(msg.contains("reduction_of_order:"), "{msg}");
    assert!(!msg.contains("no first solution was found"), "{msg}");
}

/// A higher-order Euler–Cauchy equation whose forcing does not integrate was
/// told it is "supported only in Euler–Cauchy form" — it is in that form.
#[test]
fn higher_order_euler_cauchy_decline_says_why() {
    let e = decline_of(3, "x^3*yppp - exp(x^2)");
    let msg = e.to_string();
    assert!(msg.contains("euler_cauchy:"), "{msg}");
    assert!(!msg.contains("supported only in Euler"), "{msg}");
}

/// The cascade releases what a declining class allocated, and keeps what the
/// answering class allocated.
#[test]
fn cascade_attempt_rolls_back_a_declined_class() {
    use super::cascade::{Cascade, Outcome};
    let (p, x, y) = setup();
    let (input, _, _) = OdeInput::second_order(x, y, &p);
    let mut gen = ConstGen::new(&input, &p);
    let mut cascade = Cascade::new("none", "declined");
    let declined = cascade.attempt("first", &mut gen, &p, |gen| {
        let _ = (gen.fresh(&p), gen.fresh(&p));
        Outcome::Declined(DsolveError::Unsupported("no".into()))
    });
    assert!(declined.is_none());
    let solved = cascade
        .attempt("second", &mut gen, &p, |gen| {
            let c = gen.fresh(&p);
            Outcome::Solved(DsolveBranch::explicit(c, vec![c], "second"))
        })
        .expect("second class answers");
    assert_eq!(p.display(solved[0].constants[0]).to_string(), "C1");
}

// ---------------------------------------------------------------------------
// Proof status
// ---------------------------------------------------------------------------

#[test]
fn proof_status_reports_a_symbolic_certificate() {
    let (pool, input, sol) = solve_src(2, "ypp + y");
    assert_eq!(sol.proof(&input, &pool), DsolveProof::Symbolic);
    let plain = dsolve(&input, &pool).expect("solves");
    assert_eq!(
        plain.solutions[0].proof(&input, &pool),
        DsolveProof::Symbolic
    );
}

/// The status is exactly the symbolic half of the gate on the returned
/// expression: `Symbolic` if and only if that residual simplifies to `0`.
/// `y'' + y = tan x` is the corpus case it currently separates (its residual
/// does not close and the gate accepted it on samples); the assertion is the
/// equivalence, not the verdict, so a stronger simplifier that closes it later
/// does not break the test.
#[test]
fn proof_status_is_the_symbolic_half_of_the_gate() {
    for src in ["ypp + y - tan(x)", "ypp + y", "ypp - y - 1/x"] {
        let (pool, input, sol) = solve_src(2, src);
        let symbolic = super::verify::certifies_symbolically(&input, explicit_of(&sol), &pool);
        assert_eq!(
            sol.proof(&input, &pool) == DsolveProof::Symbolic,
            symbolic,
            "{src}"
        );
    }
}
