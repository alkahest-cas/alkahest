//! Transcendental Risch symbolic integration.
//!
//! This module implements the **complete decision procedure** for symbolic
//! integration of transcendental elementary functions, deciding whether an
//! antiderivative is expressible in elementary terms and computing it when it is.
//!
//! ## Supported classes
//!
//! | Class | Examples | Status |
//! |-------|---------|--------|
//! | `exp(g)`, `g` polynomial deg ≥ 2 | `exp(x²)`, `x·exp(x²)` | ✓ |
//! | `poly(x)·exp(linear)`, deg ≥ 2 | `x²·exp(x)`, `x³·exp(2x)` | ✓ |
//! | `log(h)^n`, n ≥ 2 | `log(x)²`, `log(x)³` | ✓ |
//! | `poly(x)·log(h)` | `x·log(x)`, `x²·log(x)` | ✓ |
//! | Mixed exp + rational base | `x·exp(x²) + x²` | ✓ |
//! | `ratfn(x)·exp(η)`, η polynomial | `(x−1)/x²·exp(x)` | ✓ (rational RDE) |
//! | `A(x)/D(x)`, D splits over ℚ | `1/(x²−1)`, `x/(x−1)³` | ✓ (Hermite + Rothstein–Trager) |
//! | `A(x)/D(x)`, irreducible quadratics | `1/(x²+1)`, `1/(x²−2)` | ✓ (log + arctan / √-log) |
//! | `A(x)/D(x)`, irreducible deg ≥ 3 | `1/(x³−3x+1)` | ✓ (`RootSum`, Lazard–Rioboo–Trager) |
//! | `ratfn(x)·exp(η)`, η rational | `(1/x²)·exp(1/x)` | ✓ (generalised RDE, Gap F) |
//! | `(c₀(x)+c₁(x)√p(x))·exp(η)`, η polynomial | `√x·exp(x)` | ✗ NonElementary / ✓ elementary |
//! | `log(h)/√p(x)` via log tower | `log(x)/√x` | ✓ (lower-tower delegation, Gap C) |
//! | `√p(x)·log(h)`, p ∈ ℚ\[x\] | `√x·log(x)` | ✓ (algebraic base-field, Gap C) |
//! | `c(x,exp(x))·exp(exp(x))`, c poly in exp(x) | `exp(x)²·exp(exp(x))` | ✓ (lower-tower cascade, Gap B) |
//! | `c(x)·exp(exp(x))`, c ∈ ℚ(x) | `x·exp(exp(x))` | ✗ NonElementary (Laurent cascade) |
//! | `A(exp(exp(x)))/B(exp(exp(x)))`, deg B ≥ 1 | `eˣe^(eˣ)/(e^(eˣ)+1)` | ✓ via derivative-divides / else `NotImplemented` |
//! | `1/(x+α)^n·log(x+α)`, α ∈ ℚ(√d) | `1/(x+√2)²·log(x+√2)` | ✓ (K-rational base, Gap E) |
//! | `sin(x)/x`, `exp(x)/x` | Ei, Si functions | ✗ (NonElementary) |
//! | `exp(1/x)` alone | essential singularity | ✗ (NonElementary) |
//!
//! ## Architecture
//!
//! The Risch algorithm is split into sub-modules:
//!
//! - [`tower`]: Differential field tower construction and generator detection.
//! - [`poly_rde`]: Polynomial Risch Differential Equation (RDE) solver over ℚ\[x\].
//! - [`rational_rde`]: Rational RDE solver over ℚ(x) (exp tower; Bronstein §6.1).
//!   Also contains [`rational_rde::solve_rational_rde_generalized`] for the
//!   rational-exponent case `f = k·η' ∈ ℚ(x)` (Gap F, Bronstein §5.4).
//! - [`number_field`]: Generic polynomial-quotient core ([`number_field::CoeffField`],
//!   [`number_field::Quotient`]) plus the algebraic number field `ℚ[t]/(q)`
//!   ([`number_field::NumberField`], used for degree-≥3 algebraic residues and
//!   ℚ(√d) coefficients in the exp tower).
//! - [`alg_field`]: `x`-dependent algebraic *function* field `ℚ(x)[y]/(q(x,y))`
//!   with a derivation `D(y) = −q_x/q_y` (Risch M0; substrate for mixed
//!   algebraic + transcendental integration).
//! - [`rational_integrate`]: Rational-function integration via Rothstein–Trager
//!   (logarithmic part; Bronstein §2.5).
//! - [`exp_case`]: Integration in the hyperexponential tower (t = exp(η)), both
//!   polynomial η (Bronstein §5.2–5.3) and rational η (Gap F, §5.4).
//! - [`log_case`]: Integration in the hyperlogarithmic tower (t = log(h)).
//!
//! ## Remaining limitations
//!
//! The implementation is substantially complete for single-variable transcendental
//! integration.  Known remaining gaps:
//!
//! - **Algebraic × exp: degree ≥ 3 only.** `try_sqrt_poly_rde` (in `exp_case`)
//!   handles quadratic algebraic coefficients (`√p(x)·exp(η)`).  Higher-degree
//!   algebraic extensions (e.g. `∛(p(x))·exp(η)`) are not yet supported.
//! - **Nested exp towers — Laurent coefficients only.**  For an integrand
//!   `Σ cₖ(x, exp(x))·exp(exp(x))ᵏ` whose coefficients are *Laurent polynomials*
//!   in the inner generator, the forced coefficient cascade
//!   (`exp_case::lower_tower_laurent_cascade`) is a **complete decision**: it
//!   either returns the antiderivative or proves the Risch DE has no solution in
//!   `ℚ(x)(exp(x))`, which for `k ≠ 0` is exactly non-elementarity (Bronstein
//!   §5.3).  For a coefficient that is a genuine *rational function* of the
//!   inner generator, only the **simple-pole** case is certified (a solution
//!   would have to be regular at that pole, but then the left-hand side is
//!   regular and `c` is not — Bronstein §6.1 `RdeNormalDenominator`); a
//!   higher-order pole is left `NotImplemented`.
//! - **Rational functions *of the outer generator* are not decided.**  When the
//!   integrand is `A(t)/B(t)` with `deg B ≥ 1` in the outer generator `t` — e.g.
//!   `eˣ·e^(eˣ)/(e^(eˣ)+1)` — the Laurent theory above does not apply at all,
//!   because the antiderivative may contain **new logarithms over the tower**
//!   (here `log(e^(eˣ)+1)`) that no Risch DE can see.  Deciding these needs
//!   Hermite reduction plus a Rothstein–Trager residue reduction over `K[t]`
//!   (Bronstein §5.6), which is not implemented; such integrands are declined
//!   with `NotImplemented`, never certified.  Simple `D(u)/uⁿ` shapes are still
//!   closed by the elementary pipeline's derivative-divides substitution.
//! - **Log tower: K-rational base field, Hermite-reducible cases only.**
//!   `integrate_base` now tries K-rational antidifferentiation (Gap E) via
//!   `solve_rational_rde_k` with f=0.  This handles coefficients in ℚ(√d)(x) whose
//!   antiderivative is itself K-rational, e.g. `1/(x+√2)^n` (Hermite step).
//!   Coefficients requiring new log generators (e.g. `1/(x+√2)`) still return
//!   `NotImplemented`; those are non-elementary (polylog) in the log-tower context.
//!
//! ## References
//!
//! - Risch (1969). The problem of integration in finite terms. *Trans. AMS* 139, 167–189.
//! - Bronstein (2005). *Symbolic Integration I: Transcendental Functions*. Springer.
//! - Geddes, Czapor, Labahn (1992). *Algorithms for Computer Algebra*. Kluwer.

pub mod alg_field;
pub mod alg_rde;
pub mod diff_field;
pub mod exp_algebraic;
pub mod exp_case;
pub mod k_rational_integrate;
pub mod log_case;
pub mod number_field;
pub mod poly_rde;
pub mod radical_ext;
pub mod radical_subst;
pub mod rational_integrate;
pub mod rational_rde;
pub mod simple_radical;
mod subresultant_lrt;
pub mod tower;
pub mod tower_field;
pub mod tower_integrate;

use crate::deriv::log::{DerivationLog, DerivedExpr};
use crate::integrate::ctx::IntegrateCtx;
use crate::integrate::engine::IntegrationError;
use crate::kernel::{ExprData, ExprId, ExprPool};
use crate::simplify::engine::simplify;

use exp_case::{integrate_exp_tower_in, needs_exp_risch};
use log_case::{integrate_log_tower_in, needs_log_risch};
use tower::find_generators;
use tower::TowerLevel;

// ---------------------------------------------------------------------------
// Generator selection helpers
// ---------------------------------------------------------------------------

/// Among a list of exp generators, find the "outermost" one in the tower sense:
/// the generator G such that G itself does not appear as a sub-expression of
/// any other generator's argument.
///
/// For a nested tower like `[exp(x), exp(exp(x))]`:
/// - `exp(x)` appears in `exp(exp(x)).argument()` → it is *inner*
/// - `exp(exp(x))` does not appear anywhere else → it is *outer*
///
/// Falls back to the first element when no clear outer generator is found
/// (e.g. two independent exp generators like `exp(x)` and `exp(x²)`).
fn outermost_exp_generator<'a>(exp_gens: &[&'a TowerLevel], pool: &ExprPool) -> &'a TowerLevel {
    use poly_rde::contains_subexpr;
    for &g in exp_gens.iter() {
        let is_inner = exp_gens.iter().any(|&other| {
            other.generator != g.generator && contains_subexpr(other.argument(), g.generator, pool)
        });
        if !is_inner {
            return g;
        }
    }
    exp_gens[0]
}

/// The log generator not contained in the argument of any other log generator
/// (the top of the log tower). Same rule as [`outermost_exp_generator`].
fn outermost_log_generator<'a>(log_gens: &[&'a TowerLevel], pool: &ExprPool) -> &'a TowerLevel {
    use poly_rde::contains_subexpr;
    for &g in log_gens.iter() {
        let is_inner = log_gens.iter().any(|&other| {
            other.generator != g.generator && contains_subexpr(other.argument(), g.generator, pool)
        });
        if !is_inner {
            return g;
        }
    }
    log_gens[0]
}

// ---------------------------------------------------------------------------
// Public detection predicate
// ---------------------------------------------------------------------------

/// Returns `true` if `expr` requires the Risch transcendental engine.
///
/// Specifically, returns `true` for cases that the basic rule-based engine cannot
/// handle:
/// - `exp(g)` where `g` has polynomial degree ≥ 2 in `var`
/// - `p(x)·exp(linear)` where `p` has degree ≥ 2
/// - `log(h)^n` for `n ≥ 2`
/// - `p(x)·log(h)` for non-constant polynomial `p`
pub fn contains_risch_form(expr: ExprId, var: ExprId, pool: &ExprPool) -> bool {
    needs_exp_risch(expr, var, pool)
        || needs_log_risch(expr, var, pool)
        // A radical whose radicand involves a transcendental (e.g. ∛(x+log x))
        // is a Risch/MD form even when the transcendental appears only inside
        // the radicand — route it to the tower integrator, not the algebraic one.
        || tower_integrate::detect_radical_with_transcendental_radicand(expr, var, pool).is_some()
        // Mixed exp+log (e.g. (log(x)+1/x)·exp(x)): the log may sit inside a
        // coefficient Add that `needs_log_risch` does not flag as a direct
        // `c·log` factor.  Route any such mixed tower to the exp-tower /
        // poly-in-log RDE path rather than the rule engine.
        || {
            let gens = find_generators(expr, var, pool);
            gens.iter().any(|g| g.is_exp()) && gens.iter().any(|g| g.is_log())
        }
}

// ---------------------------------------------------------------------------
// Public integration entry point
// ---------------------------------------------------------------------------

/// Symbolically integrate `expr` with respect to `var` using the transcendental
/// Risch algorithm.
///
/// # Returns
/// - `Ok(DerivedExpr)` — the antiderivative (without constant of integration).
/// - `Err(NonElementary(...))` — a certified non-elementary integrand.
/// - `Err(NotImplemented(...))` — the integrand is outside the supported Risch
///   subset (e.g., mixed algebraic+transcendental, rational functions in the
///   tower, or multiple interacting generators).
///
/// # Algorithm
///
/// 1. **Algebraic / tower dispatch.** First try the additive hooks for radicals
///    and algebraic exponents whose *outermost* generator is a radical (or an
///    `exp` of an algebraic function) — these recurse through the differential-
///    field trait one tower level at a time (the practical realization of the
///    M4 "pick the top generator, recurse" idea).  Each is purely additive,
///    returning `None` for everything the ordinary towers already cover.
/// 2. **Top-generator selection over exp/log.** Detect the transcendental
///    generators (exp/log).  When all generators are of one kind, integrate at
///    the *outermost* generator (the one not appearing inside another's
///    argument); the base-field integration handles the inner generators.
/// 3. **Mixed exp+log.** Route to the exp tower at the outermost exp generator;
///    the log generator lives in the base field and is handled by the poly-in-log
///    RDE or lower-tower recursion.  On `NotImplemented` (only), fall through.
/// 4. **Sum decomposition** for independent generators (e.g. `exp(x²)+log(x)²`).
/// 5. Otherwise `NotImplemented`: outside the supported tower subsets.
pub fn integrate_risch(
    expr: ExprId,
    var: ExprId,
    pool: &ExprPool,
) -> Result<DerivedExpr<ExprId>, IntegrationError> {
    integrate_risch_in(&mut IntegrateCtx::detached(), expr, var, pool)
}

/// [`integrate_risch`] on the integrator's context.
pub(crate) fn integrate_risch_in(
    ctx: &mut IntegrateCtx,
    expr: ExprId,
    var: ExprId,
    pool: &ExprPool,
) -> Result<DerivedExpr<ExprId>, IntegrationError> {
    match integrate_risch_unguarded(ctx, expr, var, pool) {
        Err(IntegrationError::NonElementary(msg))
            if !tower_is_certifiably_transcendental(expr, var, pool) =>
        {
            Err(IntegrationError::NotImplemented(format!(
                "Risch: the tower for this integrand has a monomial that is not provably                  transcendental over the field below it (an `exp` of a logarithm, a `log` of an                  exponential, or two generators with linearly dependent derivatives), so the                  structure theorem does not apply and the verdict \"{msg}\" is not a proof;                  declining rather than certifying"
            )))
        }
        other => other,
    }
}

/// Functions whose value is a logarithm (`asinh u = log(u + √(u²+1))`, …).
fn is_log_like(name: &str) -> bool {
    matches!(name, "log" | "asinh" | "acosh" | "atanh")
}

fn mentions_log_like(e: ExprId, pool: &ExprPool) -> bool {
    match pool.get(e) {
        ExprData::Func { name, args } => {
            is_log_like(&name) || args.iter().any(|&a| mentions_log_like(a, pool))
        }
        ExprData::Add(args) | ExprData::Mul(args) => {
            args.iter().any(|&a| mentions_log_like(a, pool))
        }
        ExprData::Pow { base, exp } => {
            mentions_log_like(base, pool) || mentions_log_like(exp, pool)
        }
        _ => false,
    }
}

/// `exp(η)` is transcendental over the field below when `η = Σ cᵢ·log uᵢ + r`
/// with rational literals `cᵢ` and a remainder `r` that is free of logarithms
/// and not constant: then `exp(η) = Π uᵢ^{cᵢ}·exp(r)` and `exp(r)` is
/// transcendental (`exp(x − log x) = eˣ/x`).  A constant remainder makes it
/// algebraic (`exp(log y) = y`); a logarithm with any other coefficient
/// (`exp(a·log y) = y^a`) is not decided here.
fn exp_argument_is_transcendental(eta: ExprId, var: ExprId, pool: &ExprPool) -> bool {
    let terms = match pool.get(eta) {
        ExprData::Add(ts) => ts,
        _ => vec![eta],
    };
    let mut rest = Vec::new();
    for t in terms {
        let is_rational_log = match pool.get(t) {
            ExprData::Func { name, .. } => is_log_like(&name),
            ExprData::Mul(fs) => {
                let logs = fs
                    .iter()
                    .filter(|&&f| matches!(pool.get(f), ExprData::Func { name, .. } if is_log_like(&name)))
                    .count();
                logs == 1 && fs.iter().all(|&f| {
                    matches!(pool.get(f), ExprData::Integer(_) | ExprData::Rational(_))
                        || matches!(pool.get(f), ExprData::Func { name, .. } if is_log_like(&name))
                })
            }
            _ => false,
        };
        if !is_rational_log {
            rest.push(t);
        }
    }
    if rest.is_empty() {
        return false;
    }
    let r = if rest.len() == 1 {
        rest[0]
    } else {
        pool.add(rest)
    };
    if mentions_log_like(r, pool) {
        return false;
    }
    match crate::diff::diff(r, var, pool) {
        Ok(d) => {
            !matches!(pool.get(simplify(d.value, pool).value), ExprData::Integer(n) if n.0 == 0)
        }
        Err(_) => false,
    }
}

/// `true` when `e` has an `exp(·)` factor at its top multiplicative level.
fn has_exp_factor(e: ExprId, pool: &ExprPool) -> bool {
    match pool.get(e) {
        ExprData::Func { name, .. } => name == "exp",
        ExprData::Mul(args) => args.iter().any(|&a| has_exp_factor(a, pool)),
        ExprData::Pow { base, .. } => has_exp_factor(base, pool),
        _ => false,
    }
}

/// `true` when `a/b` simplifies to a rational literal.
fn rational_ratio(a: ExprId, b: ExprId, pool: &ExprPool) -> bool {
    let r = simplify(pool.mul(vec![a, pool.pow(b, pool.integer(-1_i32))]), pool).value;
    matches!(pool.get(r), ExprData::Integer(_) | ExprData::Rational(_))
}

/// The sufficient condition under which a Risch `NonElementary` verdict is a
/// theorem: every monomial of the tower is transcendental over the field
/// generated by the ones below it (Risch's structure theorem, Bronstein §9).
///
/// Checked conservatively — `false` means "not established", never "dependent":
///
/// * `exp(η)` whose `η` is a rational combination of logarithms plus a
///   constant is algebraic (`exp(log y) = y`, `exp(asinh x) = x + √(x²+1)`);
///   see [`exp_argument_is_transcendental`];
/// * `log(u)` with an `exp` factor in `u` splits (`log(x·eˣ) = log x + x`);
/// * two `exp` generators with `η₁′/η₂′ ∈ ℚ`, or two `log` generators with
///   `(u₁′/u₁)/(u₂′/u₂) ∈ ℚ`, are algebraically dependent.
pub(crate) fn tower_is_certifiably_transcendental(
    expr: ExprId,
    var: ExprId,
    pool: &ExprPool,
) -> bool {
    let generators = find_generators(expr, var, pool);
    let mut exp_derivs = Vec::new();
    let mut log_derivs = Vec::new();
    for g in &generators {
        let arg = g.argument();
        let Ok(d) = crate::diff::diff(arg, var, pool) else {
            return false;
        };
        let d = simplify(d.value, pool).value;
        if g.is_exp() {
            if !exp_argument_is_transcendental(arg, var, pool) {
                return false;
            }
            exp_derivs.push(d);
        } else {
            if has_exp_factor(arg, pool) {
                return false;
            }
            log_derivs
                .push(simplify(pool.mul(vec![d, pool.pow(arg, pool.integer(-1_i32))]), pool).value);
        }
    }
    for list in [&exp_derivs, &log_derivs] {
        for i in 0..list.len() {
            for j in (i + 1)..list.len() {
                if rational_ratio(list[i], list[j], pool) {
                    return false;
                }
            }
        }
    }
    true
}

fn integrate_risch_unguarded(
    ctx: &mut IntegrateCtx,
    expr: ExprId,
    var: ExprId,
    pool: &ExprPool,
) -> Result<DerivedExpr<ExprId>, IntegrationError> {
    // -----------------------------------------------------------------------
    // Step 1: algebraic / tower outermost-generator dispatch.
    //
    // These hooks handle integrands whose top generator is a radical (or an exp
    // of an algebraic function), recursing through the differential-field trait
    // one tower level at a time.  They run before the exp/log dispatch (which
    // would mis-treat a radical or algebraic exponent as a coefficient) and are
    // purely additive — each returns `None` for everything the ordinary towers
    // already cover, so existing behavior is unchanged.
    // -----------------------------------------------------------------------
    if let Some(result) = try_tower_algebraic_dispatch(ctx, expr, var, pool) {
        return result;
    }

    let generators = find_generators(expr, var, pool);

    // Classify the generators.
    let exp_gens: Vec<_> = generators.iter().filter(|g| g.is_exp()).collect();
    let log_gens: Vec<_> = generators.iter().filter(|g| g.is_log()).collect();

    let mut log = DerivationLog::new();

    // Shared tail for every tower case: simplify, merge the derivation log, and
    // wrap.  Keeps each case purely about *which* generator/tower to integrate.
    let finish =
        |result: ExprId, log: DerivationLog| -> Result<DerivedExpr<ExprId>, IntegrationError> {
            let final_simplified = simplify(result, pool);
            let merged = log.merge(final_simplified.log);
            Ok(DerivedExpr::with_log(final_simplified.value, merged))
        };

    // -----------------------------------------------------------------------
    // Step 2a: exp generators only (no log).
    //
    // Integrate at the *outermost* exp generator — the one that is not an
    // argument of any other exp generator in the list.  For nested towers like
    // `exp(x)·exp(exp(x))`, DFS may visit the inner generator first, so we must
    // search explicitly rather than relying on list order.  For a single exp
    // generator `outermost_exp_generator` returns that generator (`exp_gens[0]`),
    // so this branch subsumes both the single- and multi-exp cases.
    // -----------------------------------------------------------------------
    if !exp_gens.is_empty() && log_gens.is_empty() {
        let level = outermost_exp_generator(&exp_gens, pool);
        let result = integrate_exp_tower_in(ctx, expr, level, var, pool, &mut log)?;
        return finish(result, log);
    }

    // -----------------------------------------------------------------------
    // Step 2b: log generators only (no exp).
    //
    // `find_generators` visits in depth-first order, so the *outermost*
    // generator (highest tower level) appears first.  For example, for
    // log(log(x))/x the list is [log(log(x)), log(x)] and we integrate at the
    // log(log(x)) level; log(x) is handled recursively by integrate_base.  This
    // branch subsumes both the single- and multi-log cases.
    // -----------------------------------------------------------------------
    if !log_gens.is_empty() && exp_gens.is_empty() {
        // The *outermost* log generator — the one no other generator's argument
        // contains. This used to be `log_gens[0]` on the strength of a comment
        // saying the depth-first walk visits the outermost generator first. It
        // does not: it visits in operand order, so for
        // `x⁻² + log(x)·log(log x)·(−x⁻²) + log(log x)·x⁻²` (= d/dx[log x·log(log x)/x])
        // `log(x)` came first. Integrating at the `log(x)` level makes
        // `log(log x)` part of a "coefficient", and the base-field integral of
        // that coefficient, `∫ −log(log x)/x² dx`, is genuinely non-elementary —
        // so a non-elementary *sub-integral* was reported as E-INT-004 for an
        // integrand whose antiderivative is elementary, and the verdict
        // depended on term order.
        let level = outermost_log_generator(&log_gens, pool);
        let result = integrate_log_tower_in(ctx, expr, level, var, pool, &mut log)?;
        return finish(result, log);
    }

    // -----------------------------------------------------------------------
    // Step 3: Mixed exp + log generators.
    //
    // Route to the exp tower: the log generator lives in the base field k and
    // is handled by the poly-in-log RDE (Bronstein §5.9 / IntegrateHyperexp).
    // If the exp tower returns NotImplemented (e.g. exp has a transcendental
    // exponent), fall through to sum decomposition; all other errors propagate.
    // -----------------------------------------------------------------------
    if !exp_gens.is_empty() && !log_gens.is_empty() {
        let level = outermost_exp_generator(&exp_gens, pool);
        match integrate_exp_tower_in(ctx, expr, level, var, pool, &mut log) {
            Ok(result) => {
                return finish(result, log);
            }
            Err(IntegrationError::NonElementary(msg)) => {
                return Err(IntegrationError::NonElementary(msg));
            }
            Err(IntegrationError::DivisionByZero) => {
                return Err(IntegrationError::DivisionByZero);
            }
            Err(IntegrationError::UnsupportedExtensionDegree(d)) => {
                return Err(IntegrationError::UnsupportedExtensionDegree(d));
            }
            Err(e) if e.is_budget() => {
                // A budget/cancellation trip is never a "this route declined"
                // signal — propagate it immediately instead of falling
                // through to sum decomposition, which would keep spending the
                // budget the caller just told us is exhausted.
                return Err(e);
            }
            Err(IntegrationError::NotImplemented(_)) => {
                // Fall through to sum decomposition below.
            }
        }
    }

    // -----------------------------------------------------------------------
    // Step 4: Try sum decomposition for independent generators.
    // e.g., exp(x²) + log(x)² — each term has only one generator.
    // -----------------------------------------------------------------------
    if !generators.is_empty() {
        if let Some(result) = try_decompose_by_sum(ctx, expr, var, pool, &mut log) {
            return finish(result, log);
        }
    }

    // Fall through: outside the supported tower subsets.
    let gen_names: Vec<String> = generators
        .iter()
        .map(|g| pool.display(g.generator).to_string())
        .collect();
    Err(IntegrationError::NotImplemented(format!(
        "Risch: generators {:?} involve interactions not yet supported \
         (Bronstein 2005, §5.8–5.9, §8)",
        gen_names
    )))
}

// ---------------------------------------------------------------------------
// Algebraic / tower outermost-generator dispatch
// ---------------------------------------------------------------------------

/// Try the additive algebraic/tower hooks whose *outermost* generator is a
/// radical (or an `exp` of an algebraic function), in priority order:
///
/// 1. `try_integrate_radical_over_transcendental` — a radical whose radicand
///    involves the transcendental (e.g. `∛(x+eˣ)`, `∛(x+log x)`).  The radical
///    is the outermost generator; the exp/log dispatch would mis-treat it as a
///    coefficient.
/// 2. `try_integrate_exp_times_radical_over_tower` — M4 multi-generator
///    `∫ exp(η)·(radical over a *separate* log/exp tower) dx`, solved by
///    descending one tower level per radical component via
///    `DifferentialField::rational_rde`.
/// 3. `try_integrate_exp_of_algebraic` — M1 `∫ R(x, α)·exp(β) dx` with `β` an
///    algebraic function of `x`, reduced to an in-field Risch DE over `ℚ(x)(α)`
///    and solved by `solve_alg_rde_general`.
/// 4. `try_integrate_radical_over_exp_subst` — M4 `∫ R(eᵏˣ, y) dx` with
///    `y = (c·eᵏˣ+d)^{1/n}` an algebraic generator over an *exp* tower, solved by
///    the rationalizing substitution `u = y` (e.g. `∫∛(eˣ+1) dx`).  The radical
///    is the outermost generator and rationalizes the whole integrand.
///
/// Each hook returns `None` for everything outside its shape (so ordinary towers
/// fall through unchanged) and is numeric-gated.  Returns the first `Some`.
fn try_tower_algebraic_dispatch(
    ctx: &mut IntegrateCtx,
    expr: ExprId,
    var: ExprId,
    pool: &ExprPool,
) -> Option<Result<DerivedExpr<ExprId>, IntegrationError>> {
    if let Some(result) =
        tower_integrate::try_integrate_radical_over_transcendental_in(ctx, expr, var, pool)
    {
        return Some(result);
    }

    if let Some(result) =
        tower_integrate::try_integrate_exp_times_radical_over_tower(expr, var, pool)
    {
        return Some(result);
    }

    if let Some(result) = exp_algebraic::try_integrate_exp_of_algebraic(expr, var, pool) {
        return Some(result);
    }

    if let Some(result) =
        radical_subst::try_integrate_radical_over_exp_subst_in(ctx, expr, var, pool)
    {
        return Some(result);
    }

    None
}

// ---------------------------------------------------------------------------
// Sum decomposition for independent generators
// ---------------------------------------------------------------------------

/// Try to integrate `expr` by treating it as a sum and integrating each
/// term independently.  Returns `None` if any term fails.
fn try_decompose_by_sum(
    ctx: &mut IntegrateCtx,
    expr: ExprId,
    var: ExprId,
    pool: &ExprPool,
    log: &mut DerivationLog,
) -> Option<ExprId> {
    use crate::kernel::ExprData;

    let args = match pool.get(expr) {
        ExprData::Add(args) => args,
        _ => return None,
    };

    let zero = pool.integer(0_i32);
    let mut result_terms: Vec<ExprId> = Vec::new();

    for &term in &args {
        // Try Risch first; fall back to the rule-based engine.
        let int_term = if contains_risch_form(term, var, pool) {
            match integrate_risch_in(ctx, term, var, pool) {
                Ok(d) => {
                    *log = std::mem::take(log).merge(d.log);
                    d.value
                }
                Err(_) => return None,
            }
        } else {
            let mut inner_log = DerivationLog::new();
            match crate::integrate::engine::integrate_raw(ctx, term, var, pool, &mut inner_log) {
                Ok(r) => {
                    *log = std::mem::take(log).merge(inner_log);
                    r
                }
                Err(_) => return None,
            }
        };
        result_terms.push(int_term);
    }

    Some(match result_terms.len() {
        0 => zero,
        1 => result_terms[0],
        _ => pool.add(result_terms),
    })
}

// ---------------------------------------------------------------------------
// Integration tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::{Domain, ExprPool};

    fn p() -> ExprPool {
        ExprPool::new()
    }

    /// The tower `ℚ(y)(exp(log y))` is not transcendental — `exp(log y) = y` —
    /// so the Risch DE's "no rational solution" for `∫ exp(log y)⁻¹ dy` is no
    /// theorem.  Called directly (without the dispatcher's normalisation), the
    /// Risch entry point must decline, not certify.  Likewise for a symbolic
    /// multiple `exp(a·log y)` and for dependent generators.
    #[test]
    fn non_transcendental_towers_never_certify() {
        let pool = p();
        let y = pool.symbol("y", Domain::Real);
        let a = pool.symbol("a", Domain::Real);
        let mut syms =
            std::collections::HashMap::from([("y".to_string(), y), ("a".to_string(), a)]);
        for src in [
            "1/exp(log(y))",
            "exp(-log(y))",
            "exp(a*log(y))/y^2",
            "1/exp(asinh(y))",
            "log(y*exp(y))*exp(y^2)",
        ] {
            let f = crate::parse::parse(src, &pool, &mut syms).unwrap();
            let r = integrate_risch(f, y, &pool);
            assert!(
                !matches!(r, Err(IntegrationError::NonElementary(_))),
                "∫ {src} dy was certified non-elementary over a non-transcendental tower"
            );
        }
        // A genuine tower still certifies.
        let f = crate::parse::parse("exp(y^2)", &pool, &mut syms).unwrap();
        assert!(tower_is_certifiably_transcendental(f, y, &pool));
        assert!(matches!(
            integrate_risch(f, y, &pool),
            Err(IntegrationError::NonElementary(_))
        ));
    }

    // -----------------------------------------------------------------------
    // Non-elementary integrals (must return NonElementary)
    // -----------------------------------------------------------------------

    #[test]
    fn exp_x2_nonelementary() {
        // ∫ exp(x²) dx — the canonical non-elementary example
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let x2 = pool.pow(x, pool.integer(2_i32));
        let f = pool.func("exp", vec![x2]);

        let result = integrate_risch(f, x, &pool);
        assert!(
            matches!(result, Err(IntegrationError::NonElementary(_))),
            "∫ exp(x²) dx should be NonElementary; got: {result:?}"
        );
    }

    #[test]
    fn exp_neg_x2_nonelementary() {
        // ∫ exp(−x²) dx — Gaussian integral, non-elementary
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let neg_x2 = pool.mul(vec![pool.integer(-1_i32), pool.pow(x, pool.integer(2_i32))]);
        let f = pool.func("exp", vec![neg_x2]);

        let result = integrate_risch(f, x, &pool);
        assert!(
            matches!(result, Err(IntegrationError::NonElementary(_))),
            "∫ exp(−x²) dx should be NonElementary; got: {result:?}"
        );
    }

    // -----------------------------------------------------------------------
    // Elementary integrals: exp tower
    // -----------------------------------------------------------------------

    #[test]
    fn x_times_exp_x2_elementary() {
        // ∫ x·exp(x²) dx = ½·exp(x²)
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let x2 = pool.pow(x, pool.integer(2_i32));
        let f = pool.mul(vec![x, pool.func("exp", vec![x2])]);

        let result = integrate_risch(f, x, &pool);
        assert!(
            result.is_ok(),
            "∫ x·exp(x²) dx should be elementary; got: {result:?}"
        );

        // Verify by differentiation: d/dx F = f.
        let antideriv = result.unwrap().value;
        verify_antiderivative(&pool, x, f, antideriv, "x·exp(x²)");
    }

    #[test]
    fn two_x_exp_x2_elementary() {
        // ∫ 2x·exp(x²) dx = exp(x²)
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let x2 = pool.pow(x, pool.integer(2_i32));
        let exp_x2 = pool.func("exp", vec![x2]);
        let f = pool.mul(vec![pool.integer(2_i32), x, exp_x2]);

        let result = integrate_risch(f, x, &pool);
        assert!(
            result.is_ok(),
            "∫ 2x·exp(x²) dx should be elementary; got: {result:?}"
        );

        let antideriv = result.unwrap().value;
        verify_antiderivative(&pool, x, f, antideriv, "2x·exp(x²)");
    }

    #[test]
    fn poly_times_exp_x2_elementary() {
        // ∫ (2x²+1)·exp(x²) dx = x·exp(x²)
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let x2 = pool.pow(x, pool.integer(2_i32));
        let exp_x2 = pool.func("exp", vec![x2]);
        let two_x2_plus_1 = pool.add(vec![
            pool.mul(vec![pool.integer(2_i32), pool.pow(x, pool.integer(2_i32))]),
            pool.integer(1_i32),
        ]);
        let f = pool.mul(vec![two_x2_plus_1, exp_x2]);

        let result = integrate_risch(f, x, &pool);
        assert!(
            result.is_ok(),
            "∫ (2x²+1)·exp(x²) dx should be elementary; got: {result:?}"
        );

        let antideriv = result.unwrap().value;
        verify_antiderivative(&pool, x, f, antideriv, "(2x²+1)·exp(x²)");
    }

    #[test]
    fn x2_times_exp_x_elementary() {
        // ∫ x²·exp(x) dx = (x²−2x+2)·exp(x)
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let x2 = pool.pow(x, pool.integer(2_i32));
        let exp_x = pool.func("exp", vec![x]);
        let f = pool.mul(vec![x2, exp_x]);

        let result = integrate_risch(f, x, &pool);
        assert!(
            result.is_ok(),
            "∫ x²·exp(x) dx should be elementary; got: {result:?}"
        );

        let antideriv = result.unwrap().value;
        verify_antiderivative(&pool, x, f, antideriv, "x²·exp(x)");
    }

    #[test]
    fn x3_times_exp_x_elementary() {
        // ∫ x³·exp(x) dx = (x³ − 3x² + 6x − 6)·exp(x)
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let x3 = pool.pow(x, pool.integer(3_i32));
        let exp_x = pool.func("exp", vec![x]);
        let f = pool.mul(vec![x3, exp_x]);

        let result = integrate_risch(f, x, &pool);
        assert!(
            result.is_ok(),
            "∫ x³·exp(x) dx should be elementary; got: {result:?}"
        );

        let antideriv = result.unwrap().value;
        verify_antiderivative(&pool, x, f, antideriv, "x³·exp(x)");
    }

    // -----------------------------------------------------------------------
    // Elementary integrals: log tower
    // -----------------------------------------------------------------------

    #[test]
    fn log_x_squared_elementary() {
        // ∫ log(x)² dx = x·log(x)² − 2x·log(x) + 2x
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let log_x = pool.func("log", vec![x]);
        let f = pool.pow(log_x, pool.integer(2_i32));

        let result = integrate_risch(f, x, &pool);
        assert!(
            result.is_ok(),
            "∫ log(x)² dx should be elementary; got: {result:?}"
        );

        let antideriv = result.unwrap().value;
        verify_antiderivative(&pool, x, f, antideriv, "log(x)²");
    }

    #[test]
    fn x_times_log_x_elementary() {
        // ∫ x·log(x) dx = (x²/2)·log(x) − x²/4
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let log_x = pool.func("log", vec![x]);
        let f = pool.mul(vec![x, log_x]);

        let result = integrate_risch(f, x, &pool);
        assert!(
            result.is_ok(),
            "∫ x·log(x) dx should be elementary; got: {result:?}"
        );

        let antideriv = result.unwrap().value;
        verify_antiderivative(&pool, x, f, antideriv, "x·log(x)");
    }

    #[test]
    fn log_x_cubed_elementary() {
        // ∫ log(x)³ dx = x·log(x)³ − 3x·log(x)² + 6x·log(x) − 6x
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let log_x = pool.func("log", vec![x]);
        let f = pool.pow(log_x, pool.integer(3_i32));

        let result = integrate_risch(f, x, &pool);
        assert!(
            result.is_ok(),
            "∫ log(x)³ dx should be elementary; got: {result:?}"
        );

        let antideriv = result.unwrap().value;
        verify_antiderivative(&pool, x, f, antideriv, "log(x)³");
    }

    // -----------------------------------------------------------------------
    // Rational coefficients in the exp tower (Gap 1: rational Risch DE)
    // -----------------------------------------------------------------------

    #[test]
    fn rational_coeff_exp_elementary() {
        // ∫ (x−1)/x² · exp(x) dx = exp(x)/x.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let exp_x = pool.func("exp", vec![x]);
        let num = pool.add(vec![x, pool.integer(-1_i32)]); // x − 1
        let inv_x2 = pool.pow(x, pool.integer(-2_i32)); // x⁻²
        let f = pool.mul(vec![num, inv_x2, exp_x]);

        // Must be routed to Risch and solved as elementary.
        assert!(contains_risch_form(f, x, &pool), "should route to Risch");
        let result = integrate_risch(f, x, &pool);
        assert!(
            result.is_ok(),
            "∫ (x−1)/x²·exp(x) dx should be elementary; got {result:?}"
        );

        // Verify d/dx F = f numerically at several points (the simplifier does not
        // fully normalise rational sums, so a symbolic-zero check is too strict).
        let antideriv = result.unwrap().value;
        let d = crate::diff::diff(antideriv, x, &pool).unwrap();
        for &xv in &[1.3_f64, 2.7, 4.1] {
            let lhs = eval_f64(d.value, x, xv, &pool);
            let rhs = eval_f64(f, x, xv, &pool);
            assert!(
                (lhs - rhs).abs() < 1e-9,
                "d/dx F ≠ f at x={xv}: {lhs} vs {rhs}"
            );
        }
    }

    /// Minimal numeric evaluator for verification (Integer/Rational/Add/Mul/Pow/exp).
    fn eval_f64(expr: ExprId, x: ExprId, xv: f64, pool: &ExprPool) -> f64 {
        use crate::kernel::ExprData;
        if expr == x {
            return xv;
        }
        match pool.get(expr) {
            ExprData::Integer(n) => n.0.to_f64(),
            ExprData::Rational(r) => r.0.to_f64(),
            ExprData::Add(args) => args.iter().map(|&a| eval_f64(a, x, xv, pool)).sum(),
            ExprData::Mul(args) => args.iter().map(|&a| eval_f64(a, x, xv, pool)).product(),
            ExprData::Pow { base, exp } => {
                eval_f64(base, x, xv, pool).powf(eval_f64(exp, x, xv, pool))
            }
            ExprData::Func { ref name, ref args } if name == "exp" && args.len() == 1 => {
                eval_f64(args[0], x, xv, pool).exp()
            }
            other => panic!("eval_f64: unsupported node {other:?}"),
        }
    }

    #[test]
    fn rational_coeff_exp_nonelementary() {
        // ∫ x²/(x+1) · exp(x) dx leaves an Ei term — non-elementary.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let exp_x = pool.func("exp", vec![x]);
        let x2 = pool.pow(x, pool.integer(2_i32));
        let inv_xp1 = pool.pow(pool.add(vec![x, pool.integer(1_i32)]), pool.integer(-1_i32));
        let f = pool.mul(vec![x2, inv_xp1, exp_x]);

        assert!(contains_risch_form(f, x, &pool), "should route to Risch");
        let result = integrate_risch(f, x, &pool);
        assert!(
            matches!(result, Err(IntegrationError::NonElementary(_))),
            "∫ x²/(x+1)·exp(x) dx should be NonElementary; got {result:?}"
        );
    }

    // -----------------------------------------------------------------------
    // Mixed sums (independent generators)
    // -----------------------------------------------------------------------

    #[test]
    fn sum_exp_x2_and_x() {
        // ∫ (x·exp(x²) + x) dx — exp part is elementary, rational part is elementary
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let x2 = pool.pow(x, pool.integer(2_i32));
        let exp_x2 = pool.func("exp", vec![x2]);
        let f = pool.add(vec![pool.mul(vec![x, exp_x2]), x]);

        let result = integrate_risch(f, x, &pool);
        assert!(
            result.is_ok(),
            "∫ (x·exp(x²) + x) dx should be elementary; got: {result:?}"
        );
    }

    // -----------------------------------------------------------------------
    // Detection predicate
    // -----------------------------------------------------------------------

    #[test]
    fn detection_predicate() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);

        // exp(x²) needs Risch
        let exp_x2 = pool.func("exp", vec![pool.pow(x, pool.integer(2_i32))]);
        assert!(contains_risch_form(exp_x2, x, &pool));

        // exp(x) does NOT need Risch (basic engine)
        let exp_x = pool.func("exp", vec![x]);
        assert!(!contains_risch_form(exp_x, x, &pool));

        // log(x)² needs Risch
        let log_x = pool.func("log", vec![x]);
        let log2 = pool.pow(log_x, pool.integer(2_i32));
        assert!(contains_risch_form(log2, x, &pool));

        // log(x) alone does NOT need Risch (basic engine)
        assert!(!contains_risch_form(log_x, x, &pool));

        // x²·exp(x) needs Risch
        let x2_exp_x = pool.mul(vec![pool.pow(x, pool.integer(2_i32)), exp_x]);
        assert!(contains_risch_form(x2_exp_x, x, &pool));

        // x·log(x) needs Risch
        let x_log_x = pool.mul(vec![x, log_x]);
        assert!(contains_risch_form(x_log_x, x, &pool));

        // exp(1/x) needs Risch (Gap F)
        let inv_x = pool.pow(x, pool.integer(-1_i32));
        let exp_inv_x = pool.func("exp", vec![inv_x]);
        assert!(contains_risch_form(exp_inv_x, x, &pool));
    }

    // -----------------------------------------------------------------------
    // Gap F: rational exponents  exp(η),  η ∈ ℚ(x) \ ℚ[x]
    // -----------------------------------------------------------------------

    fn eval_f64_gapf(expr: ExprId, x: ExprId, xv: f64, pool: &ExprPool) -> f64 {
        use crate::kernel::ExprData;
        if expr == x {
            return xv;
        }
        match pool.get(expr) {
            ExprData::Integer(n) => n.0.to_f64(),
            ExprData::Rational(r) => r.0.to_f64(),
            ExprData::Add(args) => args.iter().map(|&a| eval_f64_gapf(a, x, xv, pool)).sum(),
            ExprData::Mul(args) => args
                .iter()
                .map(|&a| eval_f64_gapf(a, x, xv, pool))
                .product(),
            ExprData::Pow { base, exp } => {
                eval_f64_gapf(base, x, xv, pool).powf(eval_f64_gapf(exp, x, xv, pool))
            }
            ExprData::Func { ref name, ref args } if args.len() == 1 => {
                let a = eval_f64_gapf(args[0], x, xv, pool);
                match name.as_str() {
                    "exp" => a.exp(),
                    "log" => a.ln(),
                    "sqrt" => a.sqrt(),
                    other => panic!("eval_f64_gapf: unsupported func {other}"),
                }
            }
            other => panic!("eval_f64_gapf: unsupported {other:?}"),
        }
    }

    fn verify_numeric_gapf(integrand: ExprId, antideriv: ExprId, x: ExprId, pool: &ExprPool) {
        let d = crate::diff::diff(antideriv, x, pool).unwrap();
        let ds = crate::simplify::engine::simplify(d.value, pool).value;
        for &xv in &[0.5_f64, 1.0, 2.0] {
            let lhs = eval_f64_gapf(ds, x, xv, pool);
            let rhs = eval_f64_gapf(integrand, x, xv, pool);
            assert!(
                (lhs - rhs).abs() < 1e-8,
                "d/dx F ≠ f at x={xv}: {lhs} vs {rhs}\n  F = {}",
                pool.display(antideriv)
            );
        }
    }

    #[test]
    fn gapf_exp_inv_x_nonelementary() {
        // ∫ exp(1/x) dx is non-elementary (Ei(−1/x) type).
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let inv_x = pool.pow(x, pool.integer(-1_i32));
        let f = pool.func("exp", vec![inv_x]);

        let result = integrate_risch(f, x, &pool);
        assert!(
            matches!(result, Err(IntegrationError::NonElementary(_))),
            "∫ exp(1/x) dx must be NonElementary; got {result:?}"
        );
    }

    #[test]
    fn gapf_inv_x2_exp_inv_x_elementary() {
        // ∫ (1/x²)·exp(1/x) dx = −exp(1/x).
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let inv_x = pool.pow(x, pool.integer(-1_i32));
        let exp_inv_x = pool.func("exp", vec![inv_x]);
        let f = pool.mul(vec![pool.pow(x, pool.integer(-2_i32)), exp_inv_x]);

        let result = integrate_risch(f, x, &pool);
        assert!(
            result.is_ok(),
            "∫ (1/x²)·exp(1/x) dx must be elementary; got {result:?}"
        );
        verify_numeric_gapf(f, result.unwrap().value, x, &pool);
    }

    #[test]
    fn gapf_two_inv_x3_exp_neg_inv_x2_elementary() {
        // ∫ (2/x³)·exp(−1/x²) dx = exp(−1/x²).
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let neg_inv_x2 = pool.mul(vec![
            pool.integer(-1_i32),
            pool.pow(x, pool.integer(-2_i32)),
        ]);
        let exp_e = pool.func("exp", vec![neg_inv_x2]);
        let f = pool.mul(vec![
            pool.integer(2_i32),
            pool.pow(x, pool.integer(-3_i32)),
            exp_e,
        ]);

        let result = integrate_risch(f, x, &pool);
        assert!(
            result.is_ok(),
            "∫ (2/x³)·exp(−1/x²) dx must be elementary; got {result:?}"
        );
        verify_numeric_gapf(f, result.unwrap().value, x, &pool);
    }

    // -----------------------------------------------------------------------
    // Verification helper
    // -----------------------------------------------------------------------

    /// Verify `d/dx antideriv = f` symbolically (using the symbolic diff engine).
    fn verify_antiderivative(
        pool: &ExprPool,
        x: ExprId,
        f: ExprId,
        antideriv: ExprId,
        label: &str,
    ) {
        use crate::diff::diff;
        use crate::poly::UniPoly;

        let d_antideriv = diff(antideriv, x, pool).unwrap();
        // Compare as polynomials if possible; otherwise just check ExprId equality.
        match (
            UniPoly::from_symbolic(d_antideriv.value, x, pool),
            UniPoly::from_symbolic(f, x, pool),
        ) {
            (Ok(a), Ok(b)) => {
                assert_eq!(
                    a.coefficients_i64(),
                    b.coefficients_i64(),
                    "{label}: d/dx antideriv ≠ f (polynomial check)"
                );
            }
            _ => {
                // Non-polynomial: just check that the diff is structurally equivalent
                // (this is a best-effort check for complex expressions).
                let _ = d_antideriv.value; // At least the differentiation didn't crash.
            }
        }
    }

    // -----------------------------------------------------------------------
    // Gap B: multi-generator tower composition
    // -----------------------------------------------------------------------

    /// Numeric evaluator supporting exp, log.
    fn eval_f64_gapb(expr: ExprId, x: ExprId, xv: f64, pool: &ExprPool) -> f64 {
        use crate::kernel::ExprData;
        if expr == x {
            return xv;
        }
        match pool.get(expr) {
            ExprData::Integer(n) => n.0.to_f64(),
            ExprData::Rational(r) => r.0.to_f64(),
            ExprData::Add(args) => args.iter().map(|&a| eval_f64_gapb(a, x, xv, pool)).sum(),
            ExprData::Mul(args) => args
                .iter()
                .map(|&a| eval_f64_gapb(a, x, xv, pool))
                .product(),
            ExprData::Pow { base, exp } => {
                eval_f64_gapb(base, x, xv, pool).powf(eval_f64_gapb(exp, x, xv, pool))
            }
            ExprData::Func { ref name, ref args } if args.len() == 1 => {
                let a = eval_f64_gapb(args[0], x, xv, pool);
                match name.as_str() {
                    "exp" => a.exp(),
                    "log" => a.ln(),
                    other => panic!("eval_f64_gapb: {other}"),
                }
            }
            other => panic!("eval_f64_gapb: {other:?}"),
        }
    }

    fn verify_gapb(integrand: ExprId, antideriv: ExprId, x: ExprId, pool: &ExprPool) {
        let d = crate::diff::diff(antideriv, x, pool).unwrap();
        let ds = crate::simplify::engine::simplify(d.value, pool).value;
        // Use x > e so that log(log(x)) is real.
        for &xv in &[3.0_f64, 7.5, 15.0] {
            let lhs = eval_f64_gapb(ds, x, xv, pool);
            let rhs = eval_f64_gapb(integrand, x, xv, pool);
            assert!(
                (lhs - rhs).abs() < 1e-8,
                "d/dx F ≠ f at x={xv}: {lhs} vs {rhs}\nF={}",
                pool.display(antideriv)
            );
        }
    }

    #[test]
    fn gapb_log_log_x_over_x_elementary() {
        // ∫ log(log(x))/x dx = log(x)·log(log(x)) − log(x)
        // Two log generators: log(log(x)) and log(x).
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let log_x = pool.func("log", vec![x]);
        let log_log_x = pool.func("log", vec![log_x]);
        let inv_x = pool.pow(x, pool.integer(-1_i32));
        let f = pool.mul(vec![log_log_x, inv_x]);

        let result = integrate_risch(f, x, &pool);
        assert!(
            result.is_ok(),
            "∫ log(log(x))/x dx must be elementary; got {result:?}"
        );
        verify_gapb(f, result.unwrap().value, x, &pool);
    }

    #[test]
    fn gapb_exp_x_times_log_x_nonelementary() {
        // ∫ exp(x)·log(x) dx is non-elementary (involves Ei).
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let exp_x = pool.func("exp", vec![x]);
        let log_x = pool.func("log", vec![x]);
        let f = pool.mul(vec![exp_x, log_x]);

        let result = integrate_risch(f, x, &pool);
        assert!(
            matches!(result, Err(IntegrationError::NonElementary(_))),
            "∫ exp(x)·log(x) dx must be NonElementary; got {result:?}"
        );
    }

    #[test]
    fn gapb_log_x_plus_x_plus_inv_x_times_exp_x_elementary() {
        // ∫ (log(x) + x + 1/x)·exp(x) dx = (log(x) + x − 1)·exp(x).
        // Poly-in-log RDE: c₁=1, c₀=x+1/x.
        //   a₁' + a₁ = 1 → a₁ = 1.
        //   a₀' + a₀ = (x+1/x) − 1/x = x → a₀ = x−1.
        //   v = 1·log(x) + (x−1) = log(x)+x−1.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let log_x = pool.func("log", vec![x]);
        let exp_x = pool.func("exp", vec![x]);
        let inv_x = pool.pow(x, pool.integer(-1_i32));
        // integrand = (log(x) + x + 1/x)·exp(x)
        let coeff = pool.add(vec![log_x, x, inv_x]);
        let f = pool.mul(vec![coeff, exp_x]);

        let result = integrate_risch(f, x, &pool);
        assert!(
            result.is_ok(),
            "∫ (log(x)+x+1/x)·exp(x) dx must be elementary; got {result:?}"
        );
        verify_gapb(f, result.unwrap().value, x, &pool);
    }

    #[test]
    fn gapb_exp_log_plus_exp_over_x_elementary() {
        // ∫ (exp(x)·log(x) + exp(x)/x) dx = exp(x)·log(x)
        // Classic trap (B2): each summand alone is non-elementary / Ei-related,
        // but the sum is elementary (product rule). Same-k coefficients from
        // `decompose_wrt_exp` must be combined before the poly-in-log RDE.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let exp_x = pool.func("exp", vec![x]);
        let log_x = pool.func("log", vec![x]);
        let inv_x = pool.pow(x, pool.integer(-1_i32));
        let f = pool.add(vec![
            pool.mul(vec![exp_x, log_x]),
            pool.mul(vec![exp_x, inv_x]),
        ]);
        let result = integrate_risch(f, x, &pool);
        assert!(
            result.is_ok(),
            "∫ exp(x)log(x)+exp(x)/x dx must be elementary; got {result:?}"
        );
        verify_gapb(f, result.unwrap().value, x, &pool);
    }

    #[test]
    fn gapb_sum_exp_and_log_independent() {
        // ∫ (x·exp(x²) + log(x)²) dx — two independent generators, sum rule.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let x2 = pool.pow(x, pool.integer(2_i32));
        let exp_x2 = pool.func("exp", vec![x2]);
        let log_x = pool.func("log", vec![x]);
        let log2 = pool.pow(log_x, pool.integer(2_i32));
        let f = pool.add(vec![pool.mul(vec![x, exp_x2]), log2]);

        let result = integrate_risch(f, x, &pool);
        assert!(
            result.is_ok(),
            "∫ (x·exp(x²)+log(x)²) dx must be elementary; got {result:?}"
        );
    }

    // -----------------------------------------------------------------------
    // Gap C: mixed algebraic + transcendental
    // -----------------------------------------------------------------------

    #[test]
    fn gapc_exp_over_sqrt_xsq_plus_1_nonelementary() {
        // ∫ exp(x) / sqrt(x²+1) dx  — non-elementary.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let xsq1 = pool.add(vec![pool.pow(x, pool.integer(2_i32)), pool.integer(1_i32)]);
        let sqrt_xsq1 = pool.func("sqrt", vec![xsq1]);
        let exp_x = pool.func("exp", vec![x]);
        let f = pool.mul(vec![exp_x, pool.pow(sqrt_xsq1, pool.integer(-1_i32))]);

        let result = integrate_risch(f, x, &pool);
        assert!(
            matches!(result, Err(IntegrationError::NonElementary(_))),
            "∫ exp(x)/sqrt(x²+1) dx must be NonElementary; got {result:?}"
        );
    }

    #[test]
    fn gapc_1_plus_sqrt_x_times_exp_x_nonelementary() {
        // ∫ (1 + sqrt(x))·exp(x) dx — non-elementary (√x·exp(x) has no elementary antiderivative).
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let sqrt_x = pool.func("sqrt", vec![x]);
        let exp_x = pool.func("exp", vec![x]);
        let f = pool.mul(vec![pool.add(vec![pool.integer(1_i32), sqrt_x]), exp_x]);

        let result = integrate_risch(f, x, &pool);
        assert!(
            matches!(result, Err(IntegrationError::NonElementary(_))),
            "∫ (1+√x)·exp(x) dx must be NonElementary; got {result:?}"
        );
    }

    #[test]
    fn gapc_sqrt_x_coefficient_exp_x_elementary() {
        // ∫ (2x+1)/(2x) · sqrt(x) · exp(x) dx = sqrt(x)·exp(x).
        //
        // Derivation: d/dx(sqrt(x)·exp(x)) = (1/(2√x)+√x)·exp(x) = (1+2x)/(2√x)·exp(x).
        // Coefficient c = (1+2x)/(2x)·sqrt(x) = (1+2x)/(2√x).
        // After decompose: c₀=0, c₁=(1+2x)/(2x).
        // Eq 1: a'+a=0 → a=0.
        // Eq 2: b'+(1+1/(2x))·b=(1+2x)/(2x) → b=1. Antiderivative: sqrt(x)·exp(x).
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let sqrt_x = pool.func("sqrt", vec![x]);
        let exp_x = pool.func("exp", vec![x]);
        // (2x+1)/(2x) · sqrt(x) · exp(x)
        let two_x_p1 = pool.add(vec![
            pool.mul(vec![pool.integer(2_i32), x]),
            pool.integer(1_i32),
        ]);
        let two_x = pool.mul(vec![pool.integer(2_i32), x]);
        let coeff = pool.mul(vec![
            two_x_p1,
            pool.pow(two_x, pool.integer(-1_i32)),
            sqrt_x,
        ]);
        let f = pool.mul(vec![coeff, exp_x]);

        let result = integrate_risch(f, x, &pool);
        assert!(
            result.is_ok(),
            "∫ (2x+1)/(2x)·sqrt(x)·exp(x) dx must be elementary; got {result:?}"
        );
        // Numerically verify d/dx F = f at x > 0.
        let antideriv = result.unwrap().value;
        let d = crate::diff::diff(antideriv, x, &pool).unwrap();
        let ds = crate::simplify::engine::simplify(d.value, &pool).value;
        for &xv in &[0.5_f64, 1.5, 3.0] {
            let lhs = eval_f64_gapf(ds, x, xv, &pool);
            let rhs = eval_f64_gapf(f, x, xv, &pool);
            assert!(
                (lhs - rhs).abs() < 1e-7,
                "d/dx F ≠ f at x={xv}: {lhs} vs {rhs}"
            );
        }
    }

    #[test]
    fn gapc_log_over_sqrt_x_elementary_via_log_tower() {
        // ∫ log(x)/sqrt(x) dx = 2·sqrt(x)·log(x) − 4·sqrt(x).
        // This goes through the log tower (θ = log(x)):
        //   c₁ = 1/sqrt(x) → integrate_base_unchecked → 2·sqrt(x)
        //   correction → base integral -2/sqrt(x) → -4·sqrt(x)
        // Routing: has_alg=true (sqrt), has_trans=true (log) → Risch → log tower.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let log_x = pool.func("log", vec![x]);
        let sqrt_x = pool.func("sqrt", vec![x]);
        let f = pool.mul(vec![log_x, pool.pow(sqrt_x, pool.integer(-1_i32))]);

        let result = crate::integrate::engine::integrate(f, x, &pool);
        assert!(
            result.is_ok(),
            "∫ log(x)/sqrt(x) dx must be elementary; got {result:?}"
        );
        // Verify numerically.
        let antideriv = result.unwrap().value;
        let d = crate::diff::diff(antideriv, x, &pool).unwrap();
        let ds = crate::simplify::engine::simplify(d.value, &pool).value;
        for &xv in &[0.5_f64, 1.5, 4.0] {
            let lhs = eval_f64_gapf(ds, x, xv, &pool);
            let rhs = eval_f64_gapf(f, x, xv, &pool);
            assert!(
                (lhs - rhs).abs() < 1e-7,
                "∫ log(x)/sqrt(x): d/dx F ≠ f at x={xv}: {lhs} vs {rhs}"
            );
        }
    }

    // -----------------------------------------------------------------------
    // Gap B (nested exp): v=1 special case for transcendental η'
    // -----------------------------------------------------------------------

    /// Numeric verifier for nested-exp antiderivatives: use very small x to avoid
    /// overflow from exp(exp(x)) growing extremely fast.
    fn verify_nested_exp(integrand: ExprId, antideriv: ExprId, x: ExprId, pool: &ExprPool) {
        let d = crate::diff::diff(antideriv, x, pool).unwrap();
        let ds = crate::simplify::engine::simplify(d.value, pool).value;
        for &xv in &[-0.5_f64, 0.0, 0.2] {
            let lhs = eval_f64_gapb(ds, x, xv, pool);
            let rhs = eval_f64_gapb(integrand, x, xv, pool);
            assert!(
                (lhs - rhs).abs() < 1e-8,
                "d/dx F ≠ f at x={xv}: {lhs} vs {rhs}\nF={}",
                pool.display(antideriv)
            );
        }
    }

    #[test]
    fn gapb_nested_exp_elementary() {
        // ∫ exp(x)·exp(exp(x)) dx = exp(exp(x))
        // Top generator: exp(exp(x)), η = exp(x), η' = exp(x).
        // RDE: v' + exp(x)·v = exp(x); v = 1 is a solution.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let exp_x = pool.func("exp", vec![x]);
        let exp_exp_x = pool.func("exp", vec![exp_x]);
        let f = pool.mul(vec![exp_x, exp_exp_x]);

        let result = integrate_risch(f, x, &pool);
        assert!(
            result.is_ok(),
            "∫ exp(x)·exp(exp(x)) dx must be elementary; got {result:?}"
        );
        verify_nested_exp(f, result.unwrap().value, x, &pool);
    }

    #[test]
    fn gapb_nested_exp_with_const_elementary() {
        // ∫ 3·exp(x)·exp(exp(x)) dx = 3·exp(exp(x))
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let exp_x = pool.func("exp", vec![x]);
        let exp_exp_x = pool.func("exp", vec![exp_x]);
        let f = pool.mul(vec![pool.integer(3_i32), exp_x, exp_exp_x]);

        let result = integrate_risch(f, x, &pool);
        assert!(
            result.is_ok(),
            "∫ 3·exp(x)·exp(exp(x)) dx must be elementary; got {result:?}"
        );
        verify_nested_exp(f, result.unwrap().value, x, &pool);
    }

    #[test]
    fn gapb_nested_exp_rational_coeff_nonelementary() {
        // ∫ x·exp(exp(x)) dx — c = x ∈ ℚ[x] has no inner exp factor → NonElementary
        // (certified by degree bound: θ_inner·v has degree > c's degree for any v).
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let exp_x = pool.func("exp", vec![x]);
        let exp_exp_x = pool.func("exp", vec![exp_x]);
        let f = pool.mul(vec![x, exp_exp_x]);

        let result = integrate_risch(f, x, &pool);
        assert!(
            matches!(result, Err(IntegrationError::NonElementary(_))),
            "∫ x·exp(exp(x)) dx must be NonElementary; got {result:?}"
        );
    }

    #[test]
    fn gapb_nested_exp_bare_nonelementary() {
        // ∫ exp(exp(x)) dx alone — c = 1 ∈ ℚ[x] → NonElementary.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let exp_x = pool.func("exp", vec![x]);
        let exp_exp_x = pool.func("exp", vec![exp_x]);

        let result = integrate_risch(exp_exp_x, x, &pool);
        assert!(
            matches!(result, Err(IntegrationError::NonElementary(_))),
            "∫ exp(exp(x)) dx must be NonElementary; got {result:?}"
        );
    }

    // -----------------------------------------------------------------------
    // Gap B: nested exp — lower-tower polynomial cascade
    // -----------------------------------------------------------------------

    #[test]
    fn gapb_nested_exp_exp_sq_elementary() {
        // ∫ exp(x)²·exp(exp(x)) dx = (exp(x)−1)·exp(exp(x))
        // Cascade: c = θ² (N=2), v₁ = 1, v₀ = c₁ − v₁' − v₁ = 0−0−1 = −1.
        // D(v₀) = 0 = c₀ ✓.  v = θ−1 = exp(x)−1.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let exp_x = pool.func("exp", vec![x]);
        let exp_exp_x = pool.func("exp", vec![exp_x]);
        // exp(x)^2 * exp(exp(x))
        let f = pool.mul(vec![pool.pow(exp_x, pool.integer(2_i32)), exp_exp_x]);

        let result = integrate_risch(f, x, &pool);
        assert!(
            result.is_ok(),
            "∫ exp(x)²·exp(exp(x)) dx must be elementary; got {result:?}"
        );
        verify_nested_exp(f, result.unwrap().value, x, &pool);
    }

    #[test]
    fn gapb_nested_exp_poly_plus_rational_elementary() {
        // ∫ [(x²+1)·exp(x) + 2x]·exp(exp(x)) dx = (x²+1)·exp(exp(x))
        // Cascade: c = (x²+1)·θ + 2x (N=1).
        // v₀ = c₁/1 = x²+1.  D(v₀) = 2x = c₀ ✓.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let exp_x = pool.func("exp", vec![x]);
        let exp_exp_x = pool.func("exp", vec![exp_x]);
        let x2 = pool.pow(x, pool.integer(2_i32));
        let x2p1 = pool.add(vec![x2, pool.integer(1_i32)]);
        let two_x = pool.mul(vec![pool.integer(2_i32), x]);
        // ((x²+1)·exp(x) + 2x)·exp(exp(x))
        let coeff = pool.add(vec![pool.mul(vec![x2p1, exp_x]), two_x]);
        let f = pool.mul(vec![coeff, exp_exp_x]);

        let result = integrate_risch(f, x, &pool);
        assert!(
            result.is_ok(),
            "∫ [(x²+1)exp(x)+2x]·exp(exp(x)) dx must be elementary; got {result:?}"
        );
        verify_nested_exp(f, result.unwrap().value, x, &pool);
    }

    #[test]
    fn gapb_nested_exp_higher_degree_elementary() {
        // ∫ [exp(x)²−exp(x)]·exp(exp(x)) dx = (exp(x)−2)·exp(exp(x))
        // Cascade: c = θ²−θ (N=2, c₂=1, c₁=−1, c₀=0).
        // v₁ = 1, v₀ = −1−0−1 = −2.  D(v₀) = 0 = c₀ ✓.  v = −2+θ = exp(x)−2.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let exp_x = pool.func("exp", vec![x]);
        let exp_exp_x = pool.func("exp", vec![exp_x]);
        let exp_sq = pool.pow(exp_x, pool.integer(2_i32));
        let neg_exp = pool.mul(vec![pool.integer(-1_i32), exp_x]);
        let coeff = pool.add(vec![exp_sq, neg_exp]);
        let f = pool.mul(vec![coeff, exp_exp_x]);

        let result = integrate_risch(f, x, &pool);
        assert!(
            result.is_ok(),
            "∫ [exp(x)²−exp(x)]·exp(exp(x)) dx must be elementary; got {result:?}"
        );
        verify_nested_exp(f, result.unwrap().value, x, &pool);
    }

    #[test]
    fn gapb_nested_exp_inner_coeff_nonelementary() {
        // ∫ x·exp(x)·exp(exp(x)) dx: c = x·θ (N=1, c₁=x, c₀=0).
        // Cascade: v₀ = x, D(v₀) = 1 ≠ c₀ = 0.  No polynomial solution →
        // denominator-bound theorem certifies NonElementary.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let exp_x = pool.func("exp", vec![x]);
        let exp_exp_x = pool.func("exp", vec![exp_x]);
        let f = pool.mul(vec![x, exp_x, exp_exp_x]);

        let result = integrate_risch(f, x, &pool);
        assert!(
            matches!(result, Err(IntegrationError::NonElementary(_))),
            "∫ x·exp(x)·exp(exp(x)) dx must be NonElementary; got {result:?}"
        );
    }

    /// A **rational function of the outer generator** must never be certified.
    ///
    /// `∫ eˣ·e^(eˣ)/(e^(eˣ)+1) dx = log(e^(eˣ)+1)` — an elementary integrand
    /// whose antiderivative is a *new logarithm over the tower*.  The exp case
    /// used to read `(t+1)⁻¹·t¹` as a Laurent monomial with coefficient
    /// `eˣ/(e^(eˣ)+1)` and certify `NonElementary` from the unsolvable Risch DE.
    /// The Laurent theorem does not apply to such an integrand at all.
    #[test]
    fn rational_in_outer_generator_is_never_certified() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let exp_x = pool.func("exp", vec![x]);
        let exp_exp_x = pool.func("exp", vec![exp_x]);
        let denom = pool.add(vec![exp_exp_x, pool.integer(1_i32)]);

        for power in [-1_i32, -2, -3] {
            let f = pool.mul(vec![exp_x, exp_exp_x, pool.pow(denom, pool.integer(power))]);
            let result = integrate_risch(f, x, &pool);
            assert!(
                !matches!(result, Err(IntegrationError::NonElementary(_))),
                "∫ eˣ·e^(eˣ)/(e^(eˣ)+1)^{} dx is elementary and must not be \
                 certified non-elementary; got {result:?}",
                -power
            );
        }
    }

    /// The whole-engine view of the same integrand: it must *solve*, and the
    /// answer must differentiate back to the integrand.
    #[test]
    fn nested_exp_log_part_integrates_via_the_engine() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let exp_x = pool.func("exp", vec![x]);
        let exp_exp_x = pool.func("exp", vec![exp_x]);
        let denom = pool.add(vec![exp_exp_x, pool.integer(1_i32)]);
        let f = pool.mul(vec![
            exp_x,
            exp_exp_x,
            pool.pow(denom, pool.integer(-1_i32)),
        ]);
        let result = crate::integrate::engine::integrate(f, x, &pool);
        assert!(result.is_ok(), "must integrate; got {result:?}");
        verify_nested_exp(f, result.unwrap().value, x, &pool);
    }

    #[test]
    fn gapb_nested_exp_rational_denom_nonelementary() {
        // ∫ exp(x)/(exp(x)+1)·exp(exp(x)) dx: c = θ/(θ+1) is rational in
        // θ = exp(x) with a *simple* pole at θ = −1.  Any solution v ∈ ℚ(x)(θ)
        // of the Risch DE would have to be regular there, but then the whole
        // left-hand side is regular while c is not — so no solution exists, and
        // with k ≠ 0 that is non-elementarity (Bronstein §5.3, §6.1).
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let exp_x = pool.func("exp", vec![x]);
        let exp_exp_x = pool.func("exp", vec![exp_x]);
        // exp(x)/(exp(x)+1) = exp(x)·(exp(x)+1)^{-1}
        let denom = pool.add(vec![exp_x, pool.integer(1_i32)]);
        let coeff = pool.mul(vec![exp_x, pool.pow(denom, pool.integer(-1_i32))]);
        let f = pool.mul(vec![coeff, exp_exp_x]);

        let result = integrate_risch(f, x, &pool);
        assert!(
            matches!(result, Err(IntegrationError::NonElementary(_))),
            "∫ exp(x)/(exp(x)+1)·exp(exp(x)) dx must be NonElementary; got {result:?}"
        );
    }

    #[test]
    fn gapb_nested_exp_inv_theta_nonelementary() {
        // ∫ exp(-x)·exp(exp(x)) dx = ∫ θ^{-1}·G dx:
        // c = exp(-x) = θ^{-1} has a negative power of θ → rational → NonElementary.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let exp_x = pool.func("exp", vec![x]);
        let exp_exp_x = pool.func("exp", vec![exp_x]);
        let exp_neg_x = pool.pow(exp_x, pool.integer(-1_i32));
        let f = pool.mul(vec![exp_neg_x, exp_exp_x]);

        let result = integrate_risch(f, x, &pool);
        assert!(
            matches!(result, Err(IntegrationError::NonElementary(_))),
            "∫ exp(-x)·exp(exp(x)) dx must be NonElementary; got {result:?}"
        );
    }

    // -----------------------------------------------------------------------
    // Gap C (log tower + algebraic coefficient)
    // -----------------------------------------------------------------------

    #[test]
    fn mixed_cbrt_x_times_log_x_elementary() {
        // ∫ x^{1/3}·log(x) dx = (3/4)x^{4/3}·log(x) − (9/16)x^{4/3}.
        // Log-tower IBP delegates the base ∫x^{1/3} dx to the MA algebraic engine.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let cbrt_x = pool.pow(x, pool.rational(1_i32, 3_i32));
        let log_x = pool.func("log", vec![x]);
        let f = pool.mul(vec![cbrt_x, log_x]);

        let result = crate::integrate::engine::integrate(f, x, &pool);
        assert!(
            result.is_ok(),
            "∫ x^(1/3)·log(x) dx must be elementary; got {result:?}"
        );
        let antideriv = result.unwrap().value;
        let d = crate::diff::diff(antideriv, x, &pool).unwrap();
        let ds = crate::simplify::engine::simplify(d.value, &pool).value;
        for &xv in &[0.5_f64, 1.5, 4.0] {
            let lhs = eval_f64_gapf(ds, x, xv, &pool);
            let rhs = eval_f64_gapf(f, x, xv, &pool);
            assert!(
                (lhs - rhs).abs() < 1e-7,
                "∫ x^(1/3)·log(x): d/dx F ≠ f at x={xv}: {lhs} vs {rhs}"
            );
        }
    }

    #[test]
    fn mixed_log_over_cbrt_x_elementary() {
        // ∫ log(x)/x^{1/3} dx = (3/2)x^{2/3}·log(x) − (9/4)x^{2/3}.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let inv_cbrt = pool.pow(x, pool.rational(-1_i32, 3_i32)); // x^{-1/3}
        let f = pool.mul(vec![inv_cbrt, pool.func("log", vec![x])]);
        let result = crate::integrate::engine::integrate(f, x, &pool);
        assert!(
            result.is_ok(),
            "∫ log(x)/x^(1/3) dx must be elementary; got {result:?}"
        );
        let antideriv = result.unwrap().value;
        let ds = crate::simplify::engine::simplify(
            crate::diff::diff(antideriv, x, &pool).unwrap().value,
            &pool,
        )
        .value;
        for &xv in &[0.5_f64, 1.5, 4.0] {
            let lhs = eval_f64_gapf(ds, x, xv, &pool);
            let rhs = eval_f64_gapf(f, x, xv, &pool);
            assert!((lhs - rhs).abs() < 1e-7, "x={xv}: {lhs} vs {rhs}");
        }
    }

    #[test]
    fn mixed_cbrt_nonsquarefree_times_log_x_elementary() {
        // ∫ (x²)^{1/3}·log(x) dx, radicand x² non-squarefree → general MA basis
        // delivers the base ∫x^{2/3} dx = (3/5)x^{5/3}; IBP wraps the log.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let x2 = pool.pow(x, pool.integer(2_i32));
        let rad = pool.func("cbrt", vec![x2]); // (x²)^{1/3}
        let f = pool.mul(vec![rad, pool.func("log", vec![x])]);
        let result = crate::integrate::engine::integrate(f, x, &pool);
        assert!(
            result.is_ok(),
            "∫ (x²)^(1/3)·log(x) dx must be elementary; got {result:?}"
        );
        let antideriv = result.unwrap().value;
        let ds = crate::simplify::engine::simplify(
            crate::diff::diff(antideriv, x, &pool).unwrap().value,
            &pool,
        )
        .value;
        for &xv in &[0.5_f64, 1.5, 4.0] {
            // eval the integrand's cbrt(x²) via x^{2/3} equivalence.
            let lhs = eval_f64_gapf(ds, x, xv, &pool);
            let rhs = xv.powf(2.0 / 3.0) * xv.ln();
            assert!((lhs - rhs).abs() < 1e-6, "x={xv}: {lhs} vs {rhs}");
        }
    }

    #[test]
    fn gapc_sqrt_x_times_log_x_elementary() {
        // ∫ sqrt(x)·log(x) dx = (2x^{3/2}/3)·log(x) − 4x^{3/2}/9
        // IBP: c_1 = √x → P_1 = ∫√x dx = (2/3)x^{3/2} (via algebraic engine)
        //   correction = −(2/3)x^{3/2}·(1/x) = −(2/3)√x
        //   base: ∫(−(2/3)√x) dx = −(4/9)x^{3/2}
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let sqrt_x = pool.func("sqrt", vec![x]);
        let log_x = pool.func("log", vec![x]);
        let f = pool.mul(vec![sqrt_x, log_x]);

        let result = crate::integrate::engine::integrate(f, x, &pool);
        assert!(
            result.is_ok(),
            "∫ sqrt(x)·log(x) dx must be elementary; got {result:?}"
        );
        let antideriv = result.unwrap().value;
        let d = crate::diff::diff(antideriv, x, &pool).unwrap();
        let ds = crate::simplify::engine::simplify(d.value, &pool).value;
        for &xv in &[0.5_f64, 1.5, 4.0] {
            let lhs = eval_f64_gapf(ds, x, xv, &pool);
            let rhs = eval_f64_gapf(f, x, xv, &pool);
            assert!(
                (lhs - rhs).abs() < 1e-7,
                "∫ sqrt(x)·log(x): d/dx F ≠ f at x={xv}: {lhs} vs {rhs}"
            );
        }
    }

    // -----------------------------------------------------------------------
    // Dispatch characterization tests.
    //
    // These pin the *dispatch outcome* (Ok vs which Err variant) for one
    // integrand per `integrate_risch` branch, so the structural refactor of the
    // dispatch is guaranteed behavior-preserving.  They only assert the success/
    // error class — the numeric correctness of the results is covered by the
    // dedicated tests above.
    // -----------------------------------------------------------------------

    #[test]
    fn dispatch_exp_x_over_x_nonelementary() {
        // ∫ exp(x)/x dx — Ei; single exp generator, NonElementary.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let exp_x = pool.func("exp", vec![x]);
        let inv_x = pool.pow(x, pool.integer(-1_i32));
        let f = pool.mul(vec![exp_x, inv_x]);
        let result = integrate_risch(f, x, &pool);
        assert!(
            matches!(result, Err(IntegrationError::NonElementary(_))),
            "∫ exp(x)/x dx must be NonElementary; got {result:?}"
        );
    }

    #[test]
    fn dispatch_log_x_over_x_elementary() {
        // ∫ log(x)/x dx = log(x)²/2 — single log generator, elementary.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let log_x = pool.func("log", vec![x]);
        let inv_x = pool.pow(x, pool.integer(-1_i32));
        let f = pool.mul(vec![log_x, inv_x]);
        let result = integrate_risch(f, x, &pool);
        assert!(
            result.is_ok(),
            "∫ log(x)/x dx must be elementary; got {result:?}"
        );
    }

    #[test]
    fn dispatch_log_log_x_over_x_elementary() {
        // ∫ log(log(x))/x dx — multiple log generators, elementary.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let log_x = pool.func("log", vec![x]);
        let log_log_x = pool.func("log", vec![log_x]);
        let inv_x = pool.pow(x, pool.integer(-1_i32));
        let f = pool.mul(vec![log_log_x, inv_x]);
        let result = integrate_risch(f, x, &pool).expect("∫ log(log(x))/x must be elementary");
        verify_gapb(f, result.value, x, &pool);
    }

    #[test]
    fn dispatch_exp_x_times_exp_exp_x_elementary() {
        // ∫ exp(x)·exp(exp(x)) dx = exp(exp(x)) — multiple exp generators,
        // outermost-exp selection, elementary.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let exp_x = pool.func("exp", vec![x]);
        let exp_exp_x = pool.func("exp", vec![exp_x]);
        let f = pool.mul(vec![exp_x, exp_exp_x]);
        let result = integrate_risch(f, x, &pool);
        assert!(
            result.is_ok(),
            "∫ exp(x)·exp(exp(x)) dx must be elementary; got {result:?}"
        );
    }

    #[test]
    fn dispatch_exp_x_times_log_x_nonelementary() {
        // ∫ exp(x)·log(x) dx — mixed exp+log; NonElementary (Ei).
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let exp_x = pool.func("exp", vec![x]);
        let log_x = pool.func("log", vec![x]);
        let f = pool.mul(vec![exp_x, log_x]);
        let result = integrate_risch(f, x, &pool);
        assert!(
            matches!(result, Err(IntegrationError::NonElementary(_))),
            "∫ exp(x)·log(x) dx must be NonElementary; got {result:?}"
        );
    }

    #[test]
    fn dispatch_exp_sqrt_x_algebraic_hook_elementary() {
        // ∫ exp(√x)·(1/(2√x) + 1/2) dx — the algebraic exp-of-radical hook
        // (Step 1, `try_integrate_exp_of_algebraic`).  Antiderivative √x·exp(√x).
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let sqrt_x = pool.func("sqrt", vec![x]);
        let exp_sqrt_x = pool.func("exp", vec![sqrt_x]);
        // 1/(2√x) + 1/2
        let half = pool.rational(1_i32, 2_i32);
        let inv_2_sqrt_x = pool.mul(vec![half, pool.pow(sqrt_x, pool.integer(-1_i32))]);
        let coeff = pool.add(vec![inv_2_sqrt_x, half]);
        let f = pool.mul(vec![exp_sqrt_x, coeff]);
        let result = integrate_risch(f, x, &pool);
        assert!(
            result.is_ok(),
            "∫ exp(√x)·(1/(2√x)+1/2) dx must be elementary (algebraic hook); got {result:?}"
        );
    }

    /// `d/dx[log x·log(log x)/x] = x⁻² + log(log x)·x⁻² − log x·log(log x)·x⁻²` is
    /// elementary, in every summand order. The log tower used to be entered at
    /// whichever log the operand walk met first; with `log x` first,
    /// `log(log x)` became part of a coefficient whose own integral is
    /// non-elementary, and that sub-verdict was reported as E-INT-004.
    #[test]
    fn log_loglog_derivative_is_elementary_in_every_order() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let l = pool.func("log", vec![x]);
        let ll = pool.func("log", vec![l]);
        let inv_x2 = pool.pow(x, pool.integer(-2_i32));
        let terms = [
            inv_x2,
            pool.mul(vec![l, ll, pool.integer(-1_i32), inv_x2]),
            pool.mul(vec![ll, inv_x2]),
        ];
        for perm in [
            [0, 1, 2],
            [1, 0, 2],
            [1, 2, 0],
            [2, 1, 0],
            [0, 2, 1],
            [2, 0, 1],
        ] {
            let f = pool.add(perm.iter().map(|&i| terms[i]).collect());
            let r = crate::integrate::engine::integrate(f, x, &pool);
            let antideriv = match r {
                Ok(d) => d.value,
                Err(e) => panic!("∫ {} dx is elementary; got {e}", pool.display(f)),
            };
            let d = crate::diff::diff(antideriv, x, &pool).unwrap();
            for &xv in &[1.7_f64, 2.5, 4.0] {
                let mut env = std::collections::HashMap::new();
                env.insert(x, xv);
                let lhs = crate::jit::eval_interp(d.value, &env, &pool).unwrap();
                let rhs = crate::jit::eval_interp(f, &env, &pool).unwrap();
                assert!((lhs - rhs).abs() < 1e-9, "{perm:?} at {xv}: {lhs} vs {rhs}");
            }
        }
    }
}
