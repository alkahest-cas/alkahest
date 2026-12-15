use super::ctx::{IntegrateCtx, IntegrateOptions, Role, RootSumUse};
use super::route::{RouteOutcome, Stop};
use crate::calculus::trig_pole::Side;
/// Symbolic integration — rule-based Risch subset.
///
/// Handles:
/// - Constants: `∫ c dx = c·x`
/// - Power rule: `∫ x^n dx = x^(n+1)/(n+1)` (`n ≠ -1`)
/// - Logarithm: `∫ x^(-1) dx = ln(x)`  (`∫ 1/x dx`)
/// - Sum rule: `∫ (f + g) dx = ∫f dx + ∫g dx`
/// - Constant-multiple rule: `∫ c·f dx = c · ∫f dx`
/// - Known functions: sin, cos, exp, 1/x
/// - Inverse-trig / inverse-hyperbolic via integration by parts: atan, asin,
///   acos, asinh, acosh, atanh (bare and `rest(x)·f(x)`)
///
/// Everything else returns `Err(IntegrationError::NotImplemented)`.
///
/// The result is simplified with the rule-based simplifier before returning.
use crate::deriv::log::{DerivationLog, DerivedExpr, RewriteStep};
use crate::kernel::{ExprData, ExprId, ExprPool};
use crate::simplify::engine::{simplify, simplify_expanded};
use std::collections::{HashMap, HashSet};
use std::fmt;

// ---------------------------------------------------------------------------
// Error type
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IntegrationError {
    /// The expression is outside the supported Risch subset.
    ///
    /// Also used as a **semver-safe carrier** for budget/cancellation trips
    /// (see [`IntegrationError::from`] for [`crate::budget::BudgetError`]):
    /// adding a dedicated `Budget` variant would be a major break on this
    /// exhaustive enum. Encoded messages start with the internal `[[budget]]`
    /// marker; use [`IntegrationError::is_budget`] /
    /// [`IntegrationError::budget_code`] to distinguish them from genuine
    /// "not implemented" declines. Python maps these to `BudgetExceededError`
    /// (`E-BUDGET-*`).
    NotImplemented(String),
    /// Division by zero would occur (e.g. power-rule with n=-1 on a non-x base).
    DivisionByZero,
    /// The algebraic extension has degree > 2 (v1.1 supports only sqrt / degree-2).
    UnsupportedExtensionDegree(u32),
    /// The integrand provably has no elementary antiderivative (e.g. elliptic integrals).
    NonElementary(String),
}

/// Prefix for [`IntegrationError::NotImplemented`] messages that encode a
/// [`crate::budget::BudgetError`]. Invisible to casual grepping of user-facing
/// "not implemented" strings; stripped from [`Display`].
const BUDGET_MARKER: &str = "[[budget]]";

/// Prefix for [`IntegrationError::NotImplemented`] messages that report a
/// *proved* divergence of a definite integral (`E-INT-005`).  Like
/// [`BUDGET_MARKER`], a carrier on the frozen enum: stripped from [`Display`],
/// read by `code()` and `remediation()`.
const DIVERGENT_MARKER: &str = "[[divergent]]";

impl fmt::Display for IntegrationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            IntegrationError::NotImplemented(msg) => {
                if let Some(rest) = msg.strip_prefix(BUDGET_MARKER) {
                    write!(f, "integrate: {rest}")
                } else if let Some(rest) = msg.strip_prefix(DIVERGENT_MARKER) {
                    write!(f, "integrate: the integral diverges: {rest}")
                } else {
                    write!(f, "integrate: not implemented: {msg}")
                }
            }
            IntegrationError::DivisionByZero => write!(f, "integrate: division by zero"),
            IntegrationError::UnsupportedExtensionDegree(q) => write!(
                f,
                "integrate: algebraic extension of degree {q} is not supported \
                 (v1.1 supports only degree-2 / sqrt extensions)"
            ),
            IntegrationError::NonElementary(msg) => {
                write!(f, "integrate: no elementary antiderivative exists: {msg}")
            }
        }
    }
}

impl std::error::Error for IntegrationError {}

impl From<crate::budget::BudgetError> for IntegrationError {
    fn from(e: crate::budget::BudgetError) -> Self {
        use crate::errors::AlkahestError;
        // Encode code + Display body so Python/callers keep E-BUDGET-* without
        // a new exhaustive-enum variant (cargo-semver-checks major).
        IntegrationError::NotImplemented(format!("{BUDGET_MARKER}[{}] {e}", e.code()))
    }
}

impl IntegrationError {
    /// A proved divergence (`E-INT-005`), carried as a marked `NotImplemented`.
    pub(crate) fn divergent(reason: String) -> Self {
        IntegrationError::NotImplemented(format!("{DIVERGENT_MARKER}{reason}"))
    }

    /// `true` when this error reports that the definite integral provably
    /// diverges (`E-INT-005`) rather than that no method could decide it.
    pub fn is_divergent(&self) -> bool {
        matches!(self, IntegrationError::NotImplemented(msg) if msg.starts_with(DIVERGENT_MARKER))
    }

    /// `true` when this error encodes a budget/cancellation trip rather than a
    /// genuine "outside the Risch subset" decline.
    pub fn is_budget(&self) -> bool {
        matches!(self, IntegrationError::NotImplemented(msg) if msg.starts_with(BUDGET_MARKER))
    }

    /// The `E-BUDGET-*` code when [`is_budget`](Self::is_budget), else `None`.
    pub fn budget_code(&self) -> Option<&'static str> {
        let IntegrationError::NotImplemented(msg) = self else {
            return None;
        };
        let rest = msg.strip_prefix(BUDGET_MARKER)?;
        if rest.starts_with("[E-BUDGET-001]") {
            Some("E-BUDGET-001")
        } else if rest.starts_with("[E-BUDGET-002]") {
            Some("E-BUDGET-002")
        } else if rest.starts_with("[E-BUDGET-003]") {
            Some("E-BUDGET-003")
        } else {
            None
        }
    }

    /// A human-readable remediation hint for the user.
    pub fn remediation(&self) -> Option<&'static str> {
        if let Some(code) = self.budget_code() {
            return match code {
                "E-BUDGET-001" => Some(
                    "raise Budget(wall_ms=...), or accept a heuristic/numeric result for this \
                     candidate instead of an exact one",
                ),
                "E-BUDGET-002" => Some(
                    "raise Budget(max_steps=...), or accept a partial/heuristic result for this \
                     candidate instead of an exact one",
                ),
                "E-BUDGET-003" => Some(
                    "call alkahest.clear_cancel() (Python) or budget::clear_cancel() (Rust) before \
                     starting the next candidate",
                ),
                _ => None,
            };
        }
        if self.is_divergent() {
            return Some(
                "the integral diverges, so it has no value; a Cauchy principal value, where one \
                 exists, is a different quantity — check the bounds against the integrand's \
                 poles and its decay at infinity",
            );
        }
        match self {
            IntegrationError::NotImplemented(_) => Some(
                "no integration method here could decide this integrand (rule engine, Risch \
                 transcendental and algebraic cases, Risch–Norman, special functions, \
                 integration by parts); this is a refusal, not a proof that no closed form \
                 exists — try an equivalent form of the integrand, or integrate numerically",
            ),
            IntegrationError::DivisionByZero => None,
            IntegrationError::UnsupportedExtensionDegree(_) => Some(
                "v1.1 supports sqrt(P(x)) only; higher-degree radicals (cbrt, nth-root) \
                 are planned for v2.0",
            ),
            IntegrationError::NonElementary(_) => Some(
                "this integrand has no closed-form antiderivative in terms of elementary \
                 functions; use a numeric integrator or elliptic-integral library",
            ),
        }
    }

    /// Optional source span `(start_byte, end_byte)` within the input text.
    pub fn span(&self) -> Option<(usize, usize)> {
        None
    }
}

impl crate::errors::AlkahestError for IntegrationError {
    fn code(&self) -> &'static str {
        if let Some(code) = self.budget_code() {
            return code;
        }
        if self.is_divergent() {
            return "E-INT-005";
        }
        match self {
            IntegrationError::NotImplemented(_) => "E-INT-001",
            IntegrationError::DivisionByZero => "E-INT-002",
            IntegrationError::UnsupportedExtensionDegree(_) => "E-INT-003",
            IntegrationError::NonElementary(_) => "E-INT-004",
        }
    }

    fn remediation(&self) -> Option<&'static str> {
        IntegrationError::remediation(self)
    }
}

// ---------------------------------------------------------------------------
// Logarithmic-derivative rule:  ∫ (h'/h)·log(h)^n dx
// ---------------------------------------------------------------------------

/// Integrate `∫ (h'/h)·log(h)^n dx` for an integer `n`.
///
/// With `θ = log(h)` the derivation gives `Dθ = h'/h`, so the integrand
/// `(h'/h)·θ^n = Dθ·θ^n` has antiderivative `θ^{n+1}/(n+1)` for `n ≠ −1` and
/// `log(θ) = log(log(h))` for `n = −1`.  This is the single-generator
/// logarithmic case of the Risch algorithm; it covers elementary integrands the
/// rule engine cannot reduce, e.g. `∫ 1/(x·log x) dx = log(log x)` and
/// `∫ 1/(x·log(x)^2) dx = −1/log(x)`.
///
/// Returns `Some(F)` only when the integrand matches the template exactly (the
/// coefficient equals `h'/h` as a rational function), so the result is always a
/// sound, differentiation-verifiable antiderivative; otherwise `None`.
fn try_log_derivative(expr: ExprId, var: ExprId, pool: &ExprPool) -> Option<ExprId> {
    use super::risch::poly_rde::{poly_mul, rational_to_expr, trim};
    use super::risch::rational_rde::expr_to_qrational;
    use super::risch::tower::find_generators;

    // The integrand must involve exactly one transcendental generator, log(h).
    let gens = find_generators(expr, var, pool);
    if gens.len() != 1 || !gens[0].is_log() {
        return None;
    }
    let theta = gens[0].generator; // log(h)
    let h = gens[0].argument(); // h

    // Write expr = coeff · θ^n with a nonzero integer n.
    let (coeff, n) = extract_log_power(expr, theta, pool)?;
    if n == 0 {
        return None;
    }

    // coeff must be a rational function of `var` (no θ inside).
    let (cn, cd) = expr_to_qrational(coeff, var, pool)?;

    // Require coeff == λ·(h'/h) for a rational constant λ.  Demanding λ = 1
    // exactly made the rule spelling-sensitive: `∫ dx/(x·log²x)` matched but
    // `∫ −dx/(x·log²x)` did not, and the latter then fell through to the `li`
    // pre-check and came back *certified* non-elementary — a false E-INT-004 for
    // an integrand whose antiderivative is `1/log x`.
    let hp = crate::diff::diff(h, var, pool).ok()?.value;
    let (hpn, hpd) = expr_to_qrational(hp, var, pool)?;
    let (hn, hd) = expr_to_qrational(h, var, pool)?;
    // h'/h = (hpn·hd) / (hpd·hn);  coeff == λ·h'/h  ⇔  cn·(hpd·hn) == λ·(hpn·hd)·cd.
    let rn = poly_mul(&hpn, &hd);
    let rd = poly_mul(&hpd, &hn);
    let lhs = trim(poly_mul(&cn, &rd));
    let rhs = trim(poly_mul(&rn, &cd));
    let lambda = poly_ratio_constant(&lhs, &rhs)?;

    // Antiderivative: λ·log(log h) for n = −1, else λ/(n+1)·log(h)^{n+1}.
    let (factor, body) = if n == -1 {
        (lambda, pool.func("log", vec![theta]))
    } else {
        let np1 = n + 1;
        (
            lambda / rug::Rational::from(np1),
            pool.pow(theta, pool.integer(np1)),
        )
    };
    if factor == 1 {
        Some(body)
    } else {
        Some(pool.mul(vec![rational_to_expr(&factor, pool), body]))
    }
}

/// `λ` such that `a = λ·b` for both polynomials, or `None` when no such rational
/// constant exists (including when exactly one of them is zero).
fn poly_ratio_constant(a: &[rug::Rational], b: &[rug::Rational]) -> Option<rug::Rational> {
    if a.is_empty() || b.is_empty() || a.len() != b.len() {
        return None;
    }
    let lambda = a[a.len() - 1].clone() / b[b.len() - 1].clone();
    for (ai, bi) in a.iter().zip(b.iter()) {
        if *ai != bi.clone() * lambda.clone() {
            return None;
        }
    }
    Some(lambda)
}

/// Decompose `expr` as `coeff · theta^n` for an integer `n`, returning
/// `(coeff, n)`.  `coeff` collects every factor other than integer powers of
/// `theta`.  Returns `None` if `theta` does not appear (or appears only with a
/// non-integer exponent).
///
/// The decomposition is **spelling-independent**: an integer power of a product
/// is distributed (`(x·log x)^(-1)` reads as `x^(-1)·log(x)^(-1)`) and an
/// exponent left unevaluated by a caller (`-1` as `1 · -1`) is folded, so
/// `1/(x·log x)`, `(x·log x)^(-1)` and `x^(-1)·log(x)^(-1)` all decompose to the
/// same `(coeff, n)`.  Both rewrites are exact identities for integer exponents.
fn extract_log_power(expr: ExprId, theta: ExprId, pool: &ExprPool) -> Option<(ExprId, i64)> {
    use super::risch::tower::{literal_integer, pow_integer};

    if expr == theta {
        return Some((pool.integer(1_i32), 1));
    }
    match pool.get(expr) {
        ExprData::Pow { base, exp } => {
            let n = literal_integer(exp, pool)?;
            if base == theta {
                return Some((pool.integer(1_i32), n));
            }
            // `(c · θ^m)^n = c^n · θ^{m·n}`, and likewise `(θ^m)^n`.
            match pool.get(base) {
                ExprData::Mul(_) | ExprData::Pow { .. } => {
                    let (inner_coeff, m) = extract_log_power(base, theta, pool)?;
                    Some((pow_integer(inner_coeff, n, pool), m.checked_mul(n)?))
                }
                _ => None,
            }
        }
        ExprData::Mul(args) => {
            let mut n: i64 = 0;
            let mut rest: Vec<ExprId> = Vec::new();
            for &a in &args {
                if a == theta {
                    n = n.checked_add(1)?;
                } else if let Some((c, m)) = extract_log_power(a, theta, pool) {
                    n = n.checked_add(m)?;
                    if as_integer(c, pool) != Some(1) {
                        rest.push(c);
                    }
                } else {
                    rest.push(a);
                }
            }
            if n == 0 {
                return None;
            }
            let coeff = match rest.len() {
                0 => pool.integer(1_i32),
                1 => rest[0],
                _ => pool.mul(rest),
            };
            Some((coeff, n))
        }
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Return the i64 value of an integer expression, or None.
fn as_integer(expr: ExprId, pool: &ExprPool) -> Option<i64> {
    pool.with(expr, |data| match data {
        ExprData::Integer(n) => n.0.to_i64(),
        _ => None,
    })
}

/// Return `true` if `expr` does not involve `var` (is a constant w.r.t. `var`).
///
/// Descends into **every** node kind — `Piecewise` branches and conditions,
/// `Predicate` arguments, a `RootSum`'s polynomial and body, `BigO`, and
/// quantifier bodies — with bound variables shadowing (see
/// [`crate::kernel::subs::mentions_var`]).  It used to look only through
/// `Add`/`Mul`/`Pow`/`Func` and call every other node free, so the
/// constant-multiple and constant rules pulled a `var`-dependent `Piecewise`
/// or `RootSum` out of the integral: `∫ y·Piecewise((x>0, x), 0) dx` came back
/// as `x·y·Piecewise(…)` and `∫ sin(Piecewise(…)) dx` as `x·sin(Piecewise(…))`.
///
/// Linear in the number of distinct nodes (visited set), so DAG-shared inputs
/// cost what their size says.
pub(crate) fn is_free_of(expr: ExprId, var: ExprId, pool: &ExprPool) -> bool {
    !crate::kernel::subs::mentions_var(expr, var, pool)
}

/// If `expr = a*var + b` where `a`, `b` are free of `var`, return `Some((a, b))`.
/// Returns `Some((1, 0))` when `expr == var`.
pub(crate) fn is_linear_in(expr: ExprId, var: ExprId, pool: &ExprPool) -> Option<(ExprId, ExprId)> {
    if expr == var {
        return Some((pool.integer(1_i32), pool.integer(0_i32)));
    }
    match pool.get(expr) {
        ExprData::Mul(args) => {
            let var_pos = args.iter().position(|&a| a == var)?;
            let others: Vec<ExprId> = args
                .iter()
                .enumerate()
                .filter(|&(i, _)| i != var_pos)
                .map(|(_, &a)| a)
                .collect();
            let a = match others.len() {
                0 => pool.integer(1_i32),
                1 => others[0],
                _ => pool.mul(others),
            };
            if is_free_of(a, var, pool) {
                Some((a, pool.integer(0_i32)))
            } else {
                None
            }
        }
        ExprData::Add(args) => {
            let mut a_opt: Option<ExprId> = None;
            let mut b_parts: Vec<ExprId> = vec![];
            for &arg in &args {
                if arg == var {
                    if a_opt.is_some() {
                        return None;
                    }
                    a_opt = Some(pool.integer(1_i32));
                } else {
                    match pool.get(arg) {
                        ExprData::Mul(margs) => {
                            let vpos = margs.iter().position(|&m| m == var);
                            if let Some(vp) = vpos {
                                if a_opt.is_some() {
                                    return None;
                                }
                                let others: Vec<ExprId> = margs
                                    .iter()
                                    .enumerate()
                                    .filter(|&(i, _)| i != vp)
                                    .map(|(_, &m)| m)
                                    .collect();
                                let coeff = match others.len() {
                                    0 => pool.integer(1_i32),
                                    1 => others[0],
                                    _ => pool.mul(others),
                                };
                                if is_free_of(coeff, var, pool) {
                                    a_opt = Some(coeff);
                                } else {
                                    b_parts.push(arg);
                                }
                            } else if is_free_of(arg, var, pool) {
                                b_parts.push(arg);
                            } else {
                                return None;
                            }
                        }
                        _ if is_free_of(arg, var, pool) => b_parts.push(arg),
                        _ => return None,
                    }
                }
            }
            let a = a_opt?;
            let b = match b_parts.len() {
                0 => pool.integer(0_i32),
                1 => b_parts[0],
                _ => pool.add(b_parts),
            };
            Some((a, b))
        }
        _ => None,
    }
}

/// Match `∫ c * x * exp(x) dx = c * exp(x) * (x - 1)`.
///
/// Recognises any `Mul` containing exactly one `exp(var)` factor, exactly one
/// `var` factor, and zero or more constant (free-of-var) factors.
fn try_x_times_func(
    expr: ExprId,
    var: ExprId,
    pool: &ExprPool,
    log: &mut DerivationLog,
) -> Option<ExprId> {
    let args = match pool.get(expr) {
        ExprData::Mul(v) => v,
        _ => return None,
    };

    let exp_pos = args.iter().position(|&a| {
        pool.with(a, |d| match d {
            ExprData::Func { name, args } => name == "exp" && args.len() == 1 && args[0] == var,
            _ => false,
        })
    })?;

    let var_pos = args.iter().position(|&a| a == var)?;

    let others: Vec<ExprId> = args
        .iter()
        .enumerate()
        .filter(|&(i, _)| i != exp_pos && i != var_pos)
        .map(|(_, &a)| a)
        .collect();
    if !others.iter().all(|&a| is_free_of(a, var, pool)) {
        return None;
    }

    // ∫ c * x * exp(x) dx = c * exp(x) * (x - 1)
    let exp_x = args[exp_pos];
    let x_minus_1 = pool.add(vec![var, pool.integer(-1_i32)]);
    let mut factors = vec![exp_x, x_minus_1];
    factors.extend_from_slice(&others);
    let result = pool.mul(factors);
    log.push(RewriteStep::simple("int_x_exp", expr, result));
    Some(result)
}

// ---------------------------------------------------------------------------
// Inverse-trigonometric integration by parts
// ---------------------------------------------------------------------------

/// `true` if `name` is one of the inverse-trigonometric or inverse-hyperbolic
/// functions handled by the IBP path (`atan`, `asin`, `acos`, `asinh`, `acosh`,
/// `atanh`).  All six have algebraic (rational-or-√-quadratic) derivatives, so
/// the IBP residual `∫ P·f'` closes through the existing rational/√-quadratic
/// engines.
fn is_inverse_trig(name: &str) -> bool {
    matches!(name, "atan" | "asin" | "acos" | "asinh" | "acosh" | "atanh")
}

/// `true` if `expr` contains an inverse-trigonometric or inverse-hyperbolic
/// function anywhere in its tree.  Used to guarantee the IBP residual is
/// inverse-trig-free, so the IBP branch cannot re-enter itself (termination).
fn contains_inverse_trig(expr: ExprId, pool: &ExprPool) -> bool {
    match pool.get(expr) {
        ExprData::Func { name, args } => {
            is_inverse_trig(&name) || args.iter().any(|&a| contains_inverse_trig(a, pool))
        }
        ExprData::Add(args) | ExprData::Mul(args) => {
            args.iter().any(|&a| contains_inverse_trig(a, pool))
        }
        ExprData::Pow { base, exp } => {
            contains_inverse_trig(base, pool) || contains_inverse_trig(exp, pool)
        }
        _ => false,
    }
}

/// Derivative `f'(var)` for an inverse-trigonometric or inverse-hyperbolic `f`:
/// `atan'(x) = 1/(1+x²)`, `asin'(x) = 1/√(1−x²)`, `acos'(x) = −1/√(1−x²)`,
/// `asinh'(x) = 1/√(x²+1)`, `acosh'(x) = 1/√(x²−1)`, `atanh'(x) = 1/(1−x²)`.
fn inverse_trig_derivative(name: &str, var: ExprId, pool: &ExprPool) -> Option<ExprId> {
    let x2 = pool.pow(var, pool.integer(2_i32));
    match name {
        "atan" => {
            // 1/(1 + x²)
            let denom = pool.add(vec![pool.integer(1_i32), x2]);
            Some(pool.pow(denom, pool.integer(-1_i32)))
        }
        "atanh" => {
            // 1/(1 − x²)
            let neg_x2 = pool.mul(vec![pool.integer(-1_i32), x2]);
            let denom = pool.add(vec![pool.integer(1_i32), neg_x2]);
            Some(pool.pow(denom, pool.integer(-1_i32)))
        }
        "asin" | "acos" => {
            // ±1/√(1 − x²)
            let neg_x2 = pool.mul(vec![pool.integer(-1_i32), x2]);
            let one_minus_x2 = pool.add(vec![pool.integer(1_i32), neg_x2]);
            let sqrt = pool.func("sqrt", vec![one_minus_x2]);
            let inv = pool.pow(sqrt, pool.integer(-1_i32));
            if name == "asin" {
                Some(inv)
            } else {
                Some(pool.mul(vec![pool.integer(-1_i32), inv]))
            }
        }
        "asinh" => {
            // 1/√(x² + 1)
            let x2_plus_one = pool.add(vec![x2, pool.integer(1_i32)]);
            let sqrt = pool.func("sqrt", vec![x2_plus_one]);
            Some(pool.pow(sqrt, pool.integer(-1_i32)))
        }
        "acosh" => {
            // 1/√(x² − 1)
            let x2_minus_one = pool.add(vec![x2, pool.integer(-1_i32)]);
            let sqrt = pool.func("sqrt", vec![x2_minus_one]);
            Some(pool.pow(sqrt, pool.integer(-1_i32)))
        }
        _ => None,
    }
}

/// Largest integer power `k` of an inverse-trig factor the IBP reduction will
/// attempt.  Each IBP step lowers `k` by one, so recursion always terminates;
/// this cap only bounds expression blow-up for pathological inputs (powers above
/// it decline cleanly rather than expanding a huge intermediate form).
const MAX_INVERSE_TRIG_POWER: i64 = 12;

/// Maximum re-entry depth for [`try_inverse_trig_ibp`]
/// (`IntegrateCtx::inverse_trig_ibp_depth`).  Needed because a `k ≥ 2` residual
/// of a *rational*-derivative inverse function (atan/atanh) is
/// `∫ log(1∓x²)/(1∓x²) dx`, which the Risch log-case integrates by parts back
/// into `∫ atan(x)·(…) dx` — a product that re-enters this branch, forming a
/// mutual-recursion cycle with no elementary fixed point.  The elementary
/// (asin/acos/asinh/acosh) reductions enter exactly once, so `1` suffices.
const INVERSE_TRIG_IBP_MAX_DEPTH: u32 = 1;

/// If `a` is `f(var)` or `f(var)^k` for an inverse-trig `f` and integer `k ≥ 1`,
/// return `(fname, k)`.  A bare function is treated as `k = 1`.  Non-integer,
/// zero, or negative exponents, and any other shape, return `None`.
fn as_inverse_trig_power(a: ExprId, var: ExprId, pool: &ExprPool) -> Option<(String, i64)> {
    match pool.get(a) {
        ExprData::Func { name, args }
            if args.len() == 1 && args[0] == var && is_inverse_trig(&name) =>
        {
            Some((name, 1))
        }
        ExprData::Pow { base, exp } => {
            let k = as_integer(exp, pool)?;
            if k < 1 {
                return None;
            }
            match pool.get(base) {
                ExprData::Func { name, args }
                    if args.len() == 1 && args[0] == var && is_inverse_trig(&name) =>
                {
                    Some((name, k))
                }
                _ => None,
            }
        }
        _ => None,
    }
}

/// Identify the shape `∫ rest(x)·f(x)^k dx`: a single inverse-trig factor `f`
/// (argument exactly `var`) raised to an integer power `k ≥ 1`, times an
/// inverse-trig-free polynomial/rational `rest` (or `1`).  Returns
/// `(fname, k, rest)`, or `None` when the integrand is not of this form (no
/// inverse-trig factor, two of them, a non-integer power, or a `rest` that still
/// contains an inverse-trig subterm).
fn match_inverse_trig_power(
    expr: ExprId,
    var: ExprId,
    pool: &ExprPool,
) -> Option<(String, i64, ExprId)> {
    match pool.get(expr) {
        // Bare ∫ f(x)^k dx (including the k = 1 function node).
        ExprData::Func { .. } | ExprData::Pow { .. } => {
            let (name, k) = as_inverse_trig_power(expr, var, pool)?;
            Some((name, k, pool.integer(1_i32)))
        }
        // Product ∫ rest(x)·f(x)^k dx with exactly one inverse-trig factor.
        ExprData::Mul(args) => {
            let mut found: Option<(usize, String, i64)> = None;
            for (i, &a) in args.iter().enumerate() {
                if let Some((name, k)) = as_inverse_trig_power(a, var, pool) {
                    if found.is_some() {
                        return None; // two inverse-trig factors — out of scope
                    }
                    found = Some((i, name, k));
                }
            }
            let (pos, name, k) = found?;
            let rest_factors: Vec<ExprId> = args
                .iter()
                .enumerate()
                .filter(|&(i, _)| i != pos)
                .map(|(_, &a)| a)
                .collect();
            let rest = match rest_factors.len() {
                0 => pool.integer(1_i32),
                1 => rest_factors[0],
                _ => pool.mul(rest_factors),
            };
            // `rest` must be inverse-trig-free (any remaining inverse-trig factor
            // would be a second one, or nested — out of scope for this branch).
            if contains_inverse_trig(rest, pool) {
                return None;
            }
            Some((name, k, rest))
        }
        _ => None,
    }
}

/// Integrate `∫ coeff(x)·f(x)^k dx` for integer `k ≥ 0` by repeated integration
/// by parts on the inverse-trig power, where `coeff` is inverse-trig-free:
///
/// ```text
/// ∫ coeff·f^k dx = C·f^k − k·∫ (C·f')·f^{k−1} dx,   C = ∫ coeff dx.
/// ```
///
/// Each step lowers the power of `f` by one, so the recursion terminates; the
/// new coefficient `C·f'` is again inverse-trig-free (`f'` is rational or
/// algebraic-√).  At `k = 0` this is the base case `∫ coeff dx`, resolved
/// through the full [`integrate`] engine (rational, algebraic-√, or a clean
/// decline when the residual is non-elementary — e.g. the `atan²`/`atanh²`
/// residual `∫ log(1∓x²)/(1∓x²) dx`).  Returns `None` if any sub-integral
/// declines.
fn integrate_inverse_trig_power(
    ctx: &mut IntegrateCtx,
    coeff: ExprId,
    fname: &str,
    k: i64,
    var: ExprId,
    pool: &ExprPool,
) -> Option<ExprId> {
    // Base case: pure ∫ coeff dx (coeff is inverse-trig-free ⇒ no re-entry).
    if k <= 0 {
        return integrate_additive(ctx, coeff, var, pool);
    }

    let fprime = inverse_trig_derivative(fname, var, pool)?;

    // C = ∫ coeff dx (full engine, so rational/algebraic-√ residuals resolve).
    let cap = simplify(integrate_additive(ctx, coeff, var, pool)?, pool).value;

    // Main term C·f^k.
    let f = pool.func(fname, vec![var]);
    let fk = if k == 1 {
        f
    } else {
        pool.pow(f, pool.integer(k))
    };
    let main = pool.mul(vec![cap, fk]);

    // Residual −k·∫ (C·f')·f^{k−1} dx.  `C·f'` may reintroduce `f` (e.g.
    // `∫ x²/√(1−x²)` contributes an `asin` term), so it is not assumed
    // inverse-trig-free; the reduction is still valid and the recursion still
    // lowers the tracked power of `f` by one.
    // Expand so a reintroduced-`f` term separates from the algebraic part into a
    // top-level sum (e.g. `(asin − x√)/(2√) → asin/(2√) − x/2`); the base case
    // then integrates each summand independently through the full pipeline.
    let new_coeff = simplify_expanded(pool.mul(vec![cap, fprime]), pool).value;
    let residual = integrate_inverse_trig_power(ctx, new_coeff, fname, k - 1, var, pool)?;
    let neg = pool.mul(vec![pool.integer(-k), residual]);

    Some(pool.add(vec![main, neg]))
}

/// Integrate `∫ expr dx` term-by-term over a top-level sum, sending each summand
/// through the full [`integrate`] pipeline (rule engine → rational fallback →
/// derivative-divides u-substitution).  The plain [`Node::Add`] sum-rule only
/// runs the rule engine on each term, so an `f(x)·f'(x)` summand produced by the
/// inverse-trig IBP reduction (which needs the u-substitution fallback to close)
/// would be missed; splitting here routes each term through the fallback.
/// Returns `None` if any summand declines.
fn integrate_additive(
    ctx: &mut IntegrateCtx,
    expr: ExprId,
    var: ExprId,
    pool: &ExprPool,
) -> Option<ExprId> {
    if let ExprData::Add(args) = pool.get(expr) {
        let mut terms = Vec::with_capacity(args.len());
        for a in args {
            terms.push(integrate_additive(ctx, a, var, pool)?);
        }
        return Some(pool.add(terms));
    }
    integrate_sub(ctx, expr, var, pool).ok().map(|d| d.value)
}

/// Integrate `∫ rest(x)·f(x)^k dx` by parts, where `f ∈ {atan, asin, acos,
/// asinh, acosh, atanh}` (argument exactly `var`), `k ≥ 1` is an integer, and
/// `rest` is an inverse-trig-free polynomial/rational factor (or `1`):
///
/// ```text
/// ∫ rest·f^k dx = P·f^k − k·∫ (P·f')·f^{k−1} dx,   P = ∫ rest dx.
/// ```
///
/// The reduction ([`integrate_inverse_trig_power`]) recurses, lowering the power
/// of `f` by one each step until the pure `∫ … dx` base case, and terminates.
/// Whether the whole thing closes depends on the derivative of `f`:
/// asin/acos/asinh/acosh have **algebraic** derivatives (`1/√(1∓x²)` /
/// `1/√(x²±1)`), so every residual resolves and powers such as `∫ asin(x)² dx`
/// are elementary; atan/atanh have **rational** derivatives (`1/(1±x²)`), and
/// for `k ≥ 2` the final residual is the non-elementary `∫ log(1∓x²)/(1∓x²) dx`,
/// so `∫ atan(x)² dx` / `∫ atanh(x)² dx` decline cleanly (the sub-integral
/// returns `None`).  The final antiderivative is soundness-gated by
/// [`verify_antiderivative`]: it is returned only if `d/dx result = integrand`,
/// so a wrong integral is never emitted.  Returns `None` (decline) when the
/// shape does not match or any sub-integral declines.
fn try_inverse_trig_ibp(
    ctx: &mut IntegrateCtx,
    expr: ExprId,
    var: ExprId,
    pool: &ExprPool,
    log: &mut DerivationLog,
) -> Option<ExprId> {
    let (fname, k, rest) = match_inverse_trig_power(expr, var, pool)?;

    // Bound intermediate blow-up; powers above the cap decline cleanly.
    if k > MAX_INVERSE_TRIG_POWER {
        return None;
    }

    // Break the atan²/atanh² mutual-recursion cycle with the Risch log-case.
    if ctx.inverse_trig_ibp_depth >= INVERSE_TRIG_IBP_MAX_DEPTH {
        return None;
    }
    let result = ctx.scoped(
        |c| c.inverse_trig_ibp_depth += 1,
        |ctx| integrate_inverse_trig_power(ctx, rest, &fname, k, var, pool),
    )?;

    // Soundness gate: only emit when d/dx result equals the integrand.
    if !verify_antiderivative(result, expr, var, pool) {
        return None;
    }

    log.push(RewriteStep::simple("int_inverse_trig_ibp", expr, result));
    Some(result)
}

// ---------------------------------------------------------------------------
// Products of polynomial/exponential with a trigonometric factor (IBP)
// ---------------------------------------------------------------------------

/// Match `∫ p(x)·sin(a·x+b) dx` / `∫ p(x)·cos(a·x+b) dx` where `p` is a genuine
/// polynomial in `var` and the trig argument is linear (`a·x+b`, `a ≠ 0`), and
/// build the antiderivative by repeated integration by parts (each step lowers
/// `deg p` by one and terminates at a constant `p`).  Soundness-gated: the result
/// is returned only when its derivative equals the integrand.
///
/// Declines (returns `None`) on non-polynomial coefficients, a non-linear trig
/// argument, or two trig factors (product-of-trigs linearization is out of
/// scope), so nothing already handled elsewhere regresses.
fn try_poly_trig_ibp(
    expr: ExprId,
    var: ExprId,
    pool: &ExprPool,
    log: &mut DerivationLog,
) -> Option<ExprId> {
    let args = match pool.get(expr) {
        ExprData::Mul(v) => v,
        _ => return None,
    };

    // Exactly one sin/cos factor whose argument is linear (non-constant) in var.
    let mut found: Option<(usize, bool, ExprId)> = None; // (pos, is_sin, arg)
    for (i, &a) in args.iter().enumerate() {
        if let ExprData::Func { name, args: fargs } = pool.get(a) {
            if fargs.len() == 1 && (name == "sin" || name == "cos") {
                let arg = fargs[0];
                if is_linear_in(arg, var, pool).is_some() {
                    if found.is_some() {
                        return None; // two trig factors — out of scope
                    }
                    found = Some((i, name == "sin", arg));
                }
            }
        }
    }
    let (pos, is_sin, arg) = found?;

    // Remaining factors form the polynomial coefficient p.
    let rest_factors: Vec<ExprId> = args
        .iter()
        .enumerate()
        .filter(|&(i, _)| i != pos)
        .map(|(_, &a)| a)
        .collect();
    let p = match rest_factors.len() {
        0 => pool.integer(1_i32),
        1 => rest_factors[0],
        _ => pool.mul(rest_factors),
    };
    // Require a genuine polynomial coefficient (decline e.g. `exp(x)·sin(x)`,
    // which the exp·trig fast-path handles instead).
    if !is_polynomial_in(p, var, pool) {
        return None;
    }

    let result = integrate_poly_trig(p, is_sin, arg, var, pool)?;

    // Soundness gate: only emit when d/dx result equals the integrand.
    if !verify_antiderivative(result, expr, var, pool) {
        return None;
    }
    log.push(RewriteStep::simple("int_poly_trig_ibp", expr, result));
    Some(result)
}

/// Recursive integration-by-parts kernel for `∫ p·sin(arg)` / `∫ p·cos(arg)`
/// with `arg = a·x+b` linear in `var`.  Uses `∫ p·f = p·v − ∫ v·p'` where `v`
/// is the antiderivative of the trig part; each recursion differentiates `p`
/// (lowering its degree) and swaps sin↔cos, terminating once `p` is constant.
fn integrate_poly_trig(
    p: ExprId,
    is_sin: bool,
    arg: ExprId,
    var: ExprId,
    pool: &ExprPool,
) -> Option<ExprId> {
    let (a, _b) = is_linear_in(arg, var, pool)?;
    let a_inv = pool.pow(a, pool.integer(-1_i32));
    let neg_one = pool.integer(-1_i32);

    // v = antiderivative of the trig part:
    //   sin(arg) -> -cos(arg)/a ,  cos(arg) -> sin(arg)/a
    let v = if is_sin {
        let cos_arg = pool.func("cos", vec![arg]);
        pool.mul(vec![neg_one, a_inv, cos_arg])
    } else {
        let sin_arg = pool.func("sin", vec![arg]);
        pool.mul(vec![a_inv, sin_arg])
    };
    let pv = pool.mul(vec![p, v]);

    // Base case: p constant ⇒ p' = 0 ⇒ ∫ v·p' = 0.
    if is_free_of(p, var, pool) {
        return Some(pv);
    }

    // p' via differentiation (degree strictly decreases ⇒ termination).
    let dp = crate::diff::diff(p, var, pool).ok()?.value;
    let dp = simplify(dp, pool).value;

    // ∫ v·p':  v = -cos(arg)/a (sin case) ⇒ -a_inv·∫ p'·cos(arg);
    //          v =  sin(arg)/a (cos case) ⇒  a_inv·∫ p'·sin(arg).
    let inner = integrate_poly_trig(dp, !is_sin, arg, var, pool)?;
    let coeff = if is_sin {
        pool.mul(vec![neg_one, a_inv])
    } else {
        a_inv
    };
    let vp_integral = pool.mul(vec![coeff, inner]);

    // result = p·v − ∫ v·p'.
    let neg_vp = pool.mul(vec![neg_one, vp_integral]);
    Some(pool.add(vec![pv, neg_vp]))
}

/// Match `∫ exp(a·x+c)·sin(b·x+d) dx` / `∫ exp(a·x+c)·cos(b·x+d) dx` (constant
/// `a`, `b`) and build the cyclic integration-by-parts closed form directly:
///
/// ```text
/// ∫ exp(g)·sin(h) dx = exp(g)·(a·sin h − b·cos h)/(a² + b²)
/// ∫ exp(g)·cos(h) dx = exp(g)·(b·sin h + a·cos h)/(a² + b²)
/// ```
///
/// with `g = a·x+c`, `h = b·x+d`.  Constant extra factors are carried through.
/// Soundness-gated; declines anything outside this exact shape (e.g. a leftover
/// polynomial factor — triple products are out of scope).
fn try_exp_trig_ibp(
    expr: ExprId,
    var: ExprId,
    pool: &ExprPool,
    log: &mut DerivationLog,
) -> Option<ExprId> {
    let args = match pool.get(expr) {
        ExprData::Mul(v) => v,
        _ => return None,
    };

    let mut exp_factor: Option<(usize, ExprId)> = None; // (pos, g)
    let mut trig_factor: Option<(usize, bool, ExprId)> = None; // (pos, is_sin, h)
    for (i, &a) in args.iter().enumerate() {
        if let ExprData::Func { name, args: fargs } = pool.get(a) {
            if fargs.len() == 1 {
                let inner = fargs[0];
                if name == "exp" && is_linear_in(inner, var, pool).is_some() {
                    if exp_factor.is_some() {
                        return None;
                    }
                    exp_factor = Some((i, inner));
                    continue;
                }
                if (name == "sin" || name == "cos") && is_linear_in(inner, var, pool).is_some() {
                    if trig_factor.is_some() {
                        return None;
                    }
                    trig_factor = Some((i, name == "sin", inner));
                    continue;
                }
            }
        }
    }
    let (epos, g) = exp_factor?;
    let (tpos, is_sin, h) = trig_factor?;

    // Every other factor must be constant (free of var) — no leftover polynomial.
    let const_factors: Vec<ExprId> = args
        .iter()
        .enumerate()
        .filter(|&(i, _)| i != epos && i != tpos)
        .map(|(_, &a)| a)
        .collect();
    if !const_factors.iter().all(|&a| is_free_of(a, var, pool)) {
        return None;
    }

    let (a, _c) = is_linear_in(g, var, pool)?;
    let (b, _d) = is_linear_in(h, var, pool)?;

    // Denominator a² + b².
    let two = pool.integer(2_i32);
    let a2 = pool.pow(a, two);
    let b2 = pool.pow(b, two);
    let denom = pool.add(vec![a2, b2]);
    let denom_inv = pool.pow(denom, pool.integer(-1_i32));

    let neg_one = pool.integer(-1_i32);
    let exp_g = pool.func("exp", vec![g]);
    let sin_h = pool.func("sin", vec![h]);
    let cos_h = pool.func("cos", vec![h]);

    let numerator = if is_sin {
        // a·sin h − b·cos h
        let a_sin = pool.mul(vec![a, sin_h]);
        let neg_b_cos = pool.mul(vec![neg_one, b, cos_h]);
        pool.add(vec![a_sin, neg_b_cos])
    } else {
        // b·sin h + a·cos h
        let b_sin = pool.mul(vec![b, sin_h]);
        let a_cos = pool.mul(vec![a, cos_h]);
        pool.add(vec![b_sin, a_cos])
    };

    let mut factors = vec![exp_g, numerator, denom_inv];
    factors.extend_from_slice(&const_factors);
    let result = pool.mul(factors);

    // Soundness gate: only emit when d/dx result equals the integrand.
    if !verify_antiderivative(result, expr, var, pool) {
        return None;
    }
    log.push(RewriteStep::simple("int_exp_trig_ibp", expr, result));
    Some(result)
}

// ---------------------------------------------------------------------------
// Trigonometric powers and products via Fourier linearization
// ---------------------------------------------------------------------------

/// Maximum combined trig degree (number of `sin`/`cos` factors) the Fourier
/// linearizer will expand.  The term count grows as `2^degree`, so this bounds
/// the work; beyond it the fast-path declines and the integrand falls through.
pub(super) const MAX_TRIG_LINEARIZE_DEGREE: usize = 8;

/// A single term of a finite Fourier expansion: `coeff · f(arg)` with
/// `f ∈ {sin, cos}` and `arg` linear in the integration variable.
pub(super) struct FourierTerm {
    pub(super) coeff: ExprId,
    pub(super) is_sin: bool,
    pub(super) arg: ExprId,
}

/// Fast-path for `∫ sin^m(a·x+b)·cos^n(c·x+d) dx` (nonnegative integer powers,
/// linear arguments) — covering `sin²`, `cos²`, `sin³`, `sin²·cos²`,
/// different-frequency products like `sin(2x)·cos(x)`, … — plus the small
/// reciprocal-square family `∫ 1/cos² = tan`, `∫ 1/sin² = −cot`,
/// `∫ tan² = tan − x`.
///
/// The product/power case is rewritten into a linear combination of
/// `sin(k·x)`/`cos(k·x)`/constant via product-to-sum identities (a finite
/// Fourier expansion), then each term is integrated with the elementary
/// `∫ sin(k·x) = −cos(k·x)/k`, `∫ cos(k·x) = sin(k·x)/k`, `∫ c = c·x` rules.
/// Every emitted antiderivative is soundness-gated by [`verify_antiderivative`],
/// so a wrong result is never returned; unmatched shapes decline cleanly.
///
/// Terminates without recursing into [`integrate_raw`]: each linearized term is
/// a bare `sin`/`cos` of a linear argument, integrated in closed form here.
fn try_trig_power_product(
    expr: ExprId,
    var: ExprId,
    pool: &ExprPool,
    log: &mut DerivationLog,
) -> Option<ExprId> {
    // Small reciprocal-square / tan² table first (not Fourier-linearizable).
    if let Some(result) = trig_reciprocal_square_antiderivative(expr, var, pool) {
        if verify_antiderivative(result, expr, var, pool) {
            log.push(RewriteStep::simple("int_trig_reciprocal_sq", expr, result));
            return Some(result);
        }
    }

    // Product/power of sin/cos with linear arguments → Fourier linearization.
    let (coeff, factors) = collect_trig_product(expr, var, pool)?;
    // Require genuine linearization work (combined degree ≥ 2): bare `sin(x)` /
    // `cos(x)` keep their existing dedicated rules and are not intercepted here.
    if factors.len() < 2 || factors.len() > MAX_TRIG_LINEARIZE_DEGREE {
        return None;
    }

    let terms = fourier_expand(coeff, &factors, pool);
    let parts: Vec<ExprId> = terms
        .iter()
        .map(|t| integrate_fourier_term(t, var, pool))
        .collect();
    let result = pool.add(parts);

    // Soundness gate: only emit when d/dx result equals the integrand.
    if !verify_antiderivative(result, expr, var, pool) {
        return None;
    }
    log.push(RewriteStep::simple("int_trig_linearize", expr, result));
    Some(result)
}

/// Maximum power `n` for the reciprocal-trig reductions `∫ secⁿ` / `∫ cscⁿ`.
/// Caps the reduction-formula recursion so a pathological exponent cannot blow
/// up the emitted expression; higher powers decline cleanly.
const MAX_RECIP_TRIG_POWER: i64 = 8;

/// Fast-path for `∫ secⁿ` / `∫ cscⁿ` — integrands that are a **negative integer
/// power** of `sin`/`cos` of a linear argument `u = a·x + b`.
///
/// Because `sec`/`csc` desugar to reciprocals at parse time, the integrand
/// arrives as `cos(u)^(-n)` / `sin(u)^(-n)` (flattened) or as the *nested*
/// `(cos(u)^(-1))^m` shape produced by `sec(u)^m`. Both are recognized here; the
/// exponent is flattened (`(g^p)^q → g^(p·q)`) before dispatch.
///
/// Closed forms (`u = a·x + b`, each divided by `a` for the chain rule):
///   - `n = 1`: `∫ sec = log((1+sin)/cos)`, `∫ csc = log((1−cos)/sin)` — real
///     forms of `log|sec+tan|` and `log|tan(u/2)|`.
///   - `n = 2`: `∫ sec² = tan`, `∫ csc² = −cot`.
///   - `n ≥ 3`: the standard reduction formula, recursing down to the `n∈{1,2}`
///     base cases (capped at [`MAX_RECIP_TRIG_POWER`]).
///
/// Every emitted antiderivative is soundness-gated by [`verify_antiderivative`],
/// so a wrong result is never returned; positive powers (owned by the trig
/// linearization path) and non-linear arguments decline cleanly here.
fn try_reciprocal_trig_power(
    expr: ExprId,
    var: ExprId,
    pool: &ExprPool,
    log: &mut DerivationLog,
) -> Option<ExprId> {
    let (is_sin, u, n) = detect_reciprocal_trig_power(expr, pool)?;
    let (a, _b) = is_linear_in(u, var, pool)?;

    let u_integral = reciprocal_trig_u_integral(is_sin, u, n, pool)?;
    // Chain rule: ∫ f(a·x+b) dx = (1/a) · [∫ f(u) du].
    let a_inv = pool.pow(a, pool.integer(-1_i32));
    let result = pool.mul(vec![a_inv, u_integral]);

    // Soundness gate: only emit when d/dx result equals the integrand.
    if !verify_antiderivative(result, expr, var, pool) {
        return None;
    }
    log.push(RewriteStep::simple(
        "int_reciprocal_trig_power",
        expr,
        result,
    ));
    Some(result)
}

/// Detect a negative-integer power of `sin`/`cos`, flattening one optional level
/// of nesting `(g^p)^q → g^(p·q)`. Returns `(is_sin, arg, n)` with `n = −exp ≥ 1`,
/// or `None` for any other shape (including zero/positive exponents, which are
/// owned by other paths).
fn detect_reciprocal_trig_power(expr: ExprId, pool: &ExprPool) -> Option<(bool, ExprId, i64)> {
    let ExprData::Pow { base, exp } = pool.get(expr) else {
        return None;
    };
    let outer = as_integer(exp, pool)?;
    // Flatten one optional level of nesting: (g^p)^q → g^(p·q).
    let (fname, arg, total) = match pool.get(base) {
        ExprData::Func { name, args } if args.len() == 1 => (name, args[0], outer),
        ExprData::Pow {
            base: inner_base,
            exp: inner_exp,
        } => {
            let inner = as_integer(inner_exp, pool)?;
            let ExprData::Func { name, args } = pool.get(inner_base) else {
                return None;
            };
            if args.len() != 1 {
                return None;
            }
            (name, args[0], inner.checked_mul(outer)?)
        }
        _ => return None,
    };
    if fname != "sin" && fname != "cos" {
        return None;
    }
    // Only negative powers (the reciprocal family); positive/zero exponents are
    // handled by the trig linearization path.
    if total >= 0 {
        return None;
    }
    Some((fname == "sin", arg, -total))
}

/// Antiderivative of `secⁿ(u)` / `cscⁿ(u)` **with respect to `u`** (the caller
/// applies the chain-rule `1/a` factor). Returns `None` above the recursion cap.
fn reciprocal_trig_u_integral(is_sin: bool, u: ExprId, n: i64, pool: &ExprPool) -> Option<ExprId> {
    if !(1..=MAX_RECIP_TRIG_POWER).contains(&n) {
        return None;
    }
    Some(if is_sin {
        csc_u_integral(u, n, pool)
    } else {
        sec_u_integral(u, n, pool)
    })
}

/// `∫ secⁿ(u) du` via the reduction formula (`sec = 1/cos`), recursing to the
/// `n∈{1,2}` base cases. Assumes `1 ≤ n ≤ MAX_RECIP_TRIG_POWER`.
fn sec_u_integral(u: ExprId, n: i64, pool: &ExprPool) -> ExprId {
    let cos_u = pool.func("cos", vec![u]);
    match n {
        // ∫ sec(u) du = log((1+sin u)/cos u) = log|sec u + tan u|.
        1 => {
            let num = pool.add(vec![pool.integer(1_i32), pool.func("sin", vec![u])]);
            let inv_cos = pool.pow(cos_u, pool.integer(-1_i32));
            let arg = pool.mul(vec![num, inv_cos]);
            pool.func("log", vec![arg])
        }
        // ∫ sec²(u) du = tan(u).
        2 => pool.func("tan", vec![u]),
        // ∫ secⁿ = secⁿ⁻²·tan/(n−1) + (n−2)/(n−1)·∫secⁿ⁻².
        _ => {
            let sec_pow = pool.pow(cos_u, pool.integer(-((n - 2) as i32)));
            let tan_u = pool.func("tan", vec![u]);
            let term1 = pool.mul(vec![pool.rational(1_i32, (n - 1) as i32), sec_pow, tan_u]);
            let rec = sec_u_integral(u, n - 2, pool);
            let term2 = pool.mul(vec![pool.rational((n - 2) as i32, (n - 1) as i32), rec]);
            pool.add(vec![term1, term2])
        }
    }
}

/// `∫ cscⁿ(u) du` via the reduction formula (`csc = 1/sin`, `cot = cos/sin`),
/// recursing to the `n∈{1,2}` base cases. Assumes `1 ≤ n ≤ MAX_RECIP_TRIG_POWER`.
fn csc_u_integral(u: ExprId, n: i64, pool: &ExprPool) -> ExprId {
    let sin_u = pool.func("sin", vec![u]);
    let cos_u = pool.func("cos", vec![u]);
    match n {
        // ∫ csc(u) du = log((1−cos u)/sin u) = log|tan(u/2)| = −log|csc u + cot u|.
        1 => {
            let neg_cos = pool.mul(vec![pool.integer(-1_i32), cos_u]);
            let num = pool.add(vec![pool.integer(1_i32), neg_cos]);
            let inv_sin = pool.pow(sin_u, pool.integer(-1_i32));
            let arg = pool.mul(vec![num, inv_sin]);
            pool.func("log", vec![arg])
        }
        // ∫ csc²(u) du = −cot(u) = −cos(u)/sin(u).
        2 => {
            let inv_sin = pool.pow(sin_u, pool.integer(-1_i32));
            pool.mul(vec![pool.integer(-1_i32), cos_u, inv_sin])
        }
        // ∫ cscⁿ = −cscⁿ⁻²·cot/(n−1) + (n−2)/(n−1)·∫cscⁿ⁻².
        _ => {
            let csc_pow = pool.pow(sin_u, pool.integer(-((n - 2) as i32)));
            let inv_sin = pool.pow(sin_u, pool.integer(-1_i32));
            let cot_u = pool.mul(vec![cos_u, inv_sin]);
            let term1 = pool.mul(vec![pool.rational(-1_i32, (n - 1) as i32), csc_pow, cot_u]);
            let rec = csc_u_integral(u, n - 2, pool);
            let term2 = pool.mul(vec![pool.rational((n - 2) as i32, (n - 1) as i32), rec]);
            pool.add(vec![term1, term2])
        }
    }
}

/// Collect the constant coefficient and the list of `sin`/`cos` factors (with
/// linear arguments) making up a pure trig product/power.  Returns `None` if any
/// `var`-dependent factor is not a nonnegative integer power of `sin`/`cos` of a
/// linear argument, so polynomial·trig, exp·trig, `tan`, negative powers, etc.
/// are left to their dedicated paths.
fn collect_trig_product(
    expr: ExprId,
    var: ExprId,
    pool: &ExprPool,
) -> Option<(ExprId, Vec<(bool, ExprId)>)> {
    let factors: Vec<ExprId> = match pool.get(expr) {
        ExprData::Mul(args) => args,
        ExprData::Pow { .. } => vec![expr],
        _ => return None,
    };

    let mut coeff_factors: Vec<ExprId> = Vec::new();
    let mut trig: Vec<(bool, ExprId)> = Vec::new();
    for f in factors {
        if is_free_of(f, var, pool) {
            coeff_factors.push(f);
            continue;
        }
        if !push_trig_factor(f, var, pool, &mut trig) {
            return None;
        }
        // Guard the `2^degree` blow-up early on a large explicit power.
        if trig.len() > MAX_TRIG_LINEARIZE_DEGREE {
            return None;
        }
    }

    let coeff = match coeff_factors.len() {
        0 => pool.integer(1_i32),
        1 => coeff_factors[0],
        _ => pool.mul(coeff_factors),
    };
    Some((coeff, trig))
}

/// Push one `var`-dependent factor onto `trig` when it is `sin`/`cos` of a
/// linear argument raised to a nonnegative integer power; return `false`
/// otherwise (so the caller declines the whole integrand).
pub(super) fn push_trig_factor(
    f: ExprId,
    var: ExprId,
    pool: &ExprPool,
    trig: &mut Vec<(bool, ExprId)>,
) -> bool {
    match pool.get(f) {
        ExprData::Func { name, args } if args.len() == 1 => {
            let is_sin = name == "sin";
            if (is_sin || name == "cos") && is_linear_in(args[0], var, pool).is_some() {
                trig.push((is_sin, args[0]));
                true
            } else {
                false
            }
        }
        ExprData::Pow { base, exp } => {
            let Some(n) = as_integer(exp, pool) else {
                return false;
            };
            if !(1..=MAX_TRIG_LINEARIZE_DEGREE as i64).contains(&n) {
                return false;
            }
            match pool.get(base) {
                ExprData::Func { name, args } if args.len() == 1 => {
                    let is_sin = name == "sin";
                    if (is_sin || name == "cos") && is_linear_in(args[0], var, pool).is_some() {
                        for _ in 0..n {
                            trig.push((is_sin, args[0]));
                        }
                        true
                    } else {
                        false
                    }
                }
                _ => false,
            }
        }
        _ => false,
    }
}

/// Expand `coeff · Π f_i(arg_i)` (each `f_i ∈ {sin, cos}`, `arg_i` linear) into a
/// finite Fourier sum `Σ c_j · g_j(θ_j)` via product-to-sum identities.  Every
/// output argument stays linear in the integration variable, so each term
/// integrates in closed form.
pub(super) fn fourier_expand(
    coeff: ExprId,
    factors: &[(bool, ExprId)],
    pool: &ExprPool,
) -> Vec<FourierTerm> {
    let neg_one = pool.integer(-1_i32);
    let half = pool.rational(1_i32, 2_i32);
    // Seed with `coeff · cos(0)` (= coeff), the multiplicative identity.
    let mut terms = vec![FourierTerm {
        coeff,
        is_sin: false,
        arg: pool.integer(0_i32),
    }];

    for &(g_sin, u) in factors {
        let mut next: Vec<FourierTerm> = Vec::with_capacity(terms.len() * 2);
        for t in &terms {
            let hc = pool.mul(vec![half, t.coeff]);
            let neg_hc = pool.mul(vec![neg_one, hc]);
            let a = t.arg;
            let neg_a = pool.mul(vec![neg_one, a]);
            let neg_u = pool.mul(vec![neg_one, u]);
            let u_plus_a = simplify(pool.add(vec![u, a]), pool).value;
            let u_minus_a = simplify(pool.add(vec![u, neg_a]), pool).value;
            let a_minus_u = simplify(pool.add(vec![a, neg_u]), pool).value;
            match (g_sin, t.is_sin) {
                // sin(u)·cos(A) = ½[sin(u+A) + sin(u−A)]
                (true, false) => {
                    next.push(FourierTerm {
                        coeff: hc,
                        is_sin: true,
                        arg: u_plus_a,
                    });
                    next.push(FourierTerm {
                        coeff: hc,
                        is_sin: true,
                        arg: u_minus_a,
                    });
                }
                // sin(u)·sin(A) = ½[cos(u−A) − cos(u+A)]
                (true, true) => {
                    next.push(FourierTerm {
                        coeff: hc,
                        is_sin: false,
                        arg: u_minus_a,
                    });
                    next.push(FourierTerm {
                        coeff: neg_hc,
                        is_sin: false,
                        arg: u_plus_a,
                    });
                }
                // cos(u)·cos(A) = ½[cos(u−A) + cos(u+A)]
                (false, false) => {
                    next.push(FourierTerm {
                        coeff: hc,
                        is_sin: false,
                        arg: u_minus_a,
                    });
                    next.push(FourierTerm {
                        coeff: hc,
                        is_sin: false,
                        arg: u_plus_a,
                    });
                }
                // cos(u)·sin(A) = ½[sin(A+u) + sin(A−u)]
                (false, true) => {
                    next.push(FourierTerm {
                        coeff: hc,
                        is_sin: true,
                        arg: u_plus_a,
                    });
                    next.push(FourierTerm {
                        coeff: hc,
                        is_sin: true,
                        arg: a_minus_u,
                    });
                }
            }
        }
        terms = next;
    }
    terms
}

/// Integrate one Fourier term `c · f(arg)` (arg linear in `var`) in closed form:
/// `∫ c·sin(k·x+φ) = −c·cos(k·x+φ)/k`, `∫ c·cos(k·x+φ) = c·sin(k·x+φ)/k`, and
/// `∫ c·f(const) dx = c·f(const)·x` when `arg` is free of `var`.
fn integrate_fourier_term(t: &FourierTerm, var: ExprId, pool: &ExprPool) -> ExprId {
    match is_linear_in(t.arg, var, pool) {
        Some((a, _b)) => {
            let a_inv = pool.pow(a, pool.integer(-1_i32));
            if t.is_sin {
                // ∫ c·sin(arg) = −c·cos(arg)/a
                let cos_arg = pool.func("cos", vec![t.arg]);
                pool.mul(vec![pool.integer(-1_i32), t.coeff, a_inv, cos_arg])
            } else {
                // ∫ c·cos(arg) = c·sin(arg)/a
                let sin_arg = pool.func("sin", vec![t.arg]);
                pool.mul(vec![t.coeff, a_inv, sin_arg])
            }
        }
        None => {
            // arg free of var ⇒ f(arg) is constant ⇒ ∫ c·f(arg) dx = c·f(arg)·x.
            let name = if t.is_sin { "sin" } else { "cos" };
            let f = pool.func(name, vec![t.arg]);
            pool.mul(vec![t.coeff, f, var])
        }
    }
}

/// True when `expr` contains at least one `sin`/`cos`/`tan` applied to exactly
/// `var`.  Cheap pre-filter for the Weierstrass path so it never allocates the
/// half-angle symbol for a non-trig integrand.
fn contains_trig_of_var(expr: ExprId, var: ExprId, pool: &ExprPool) -> bool {
    match pool.get(expr) {
        ExprData::Func { name, args } if args.len() == 1 => {
            (matches!(name.as_str(), "sin" | "cos" | "tan") && args[0] == var)
                || contains_trig_of_var(args[0], var, pool)
        }
        ExprData::Add(args) | ExprData::Mul(args) => {
            args.iter().any(|&a| contains_trig_of_var(a, var, pool))
        }
        ExprData::Pow { base, exp } => {
            contains_trig_of_var(base, var, pool) || contains_trig_of_var(exp, var, pool)
        }
        _ => false,
    }
}

/// True when `expr` contains a genuine rational-trig denominator: a negative
/// integer power of an `Add` node that itself contains a trig function of `var`
/// (e.g. `(2+cos x)^(-1)`, `(sin x + cos x)^(-1)`, `(1+sin x)^(-2)`).
///
/// This is the trigger for the Weierstrass path.  It deliberately excludes bare
/// `sin`/`cos`/`tan`, pure powers/products of trig, and `secⁿ`/`cscⁿ`
/// (reciprocal powers of a single trig *function*, whose base is a `Func`, not an
/// `Add`) — all of which the dedicated fast-paths and rules already handle with
/// nicer closed forms.
fn has_rational_trig_denominator(expr: ExprId, var: ExprId, pool: &ExprPool) -> bool {
    match pool.get(expr) {
        ExprData::Pow { base, exp } => {
            let negative = as_integer(exp, pool).map(|n| n < 0).unwrap_or(false);
            if negative
                && matches!(pool.get(base), ExprData::Add(_))
                && contains_trig_of_var(base, var, pool)
            {
                return true;
            }
            has_rational_trig_denominator(base, var, pool)
                || has_rational_trig_denominator(exp, var, pool)
        }
        ExprData::Add(args) | ExprData::Mul(args) => args
            .iter()
            .any(|&a| has_rational_trig_denominator(a, var, pool)),
        ExprData::Func { args, .. } => args
            .iter()
            .any(|&a| has_rational_trig_denominator(a, var, pool)),
        _ => false,
    }
}

/// Structurally rewrite `expr` — a rational function of `sin(var)`, `cos(var)`,
/// and `tan(var)` (argument exactly `var`) — into the half-angle variable `t`,
/// using `sin x = 2t/(1+t²)`, `cos x = (1−t²)/(1+t²)`, `tan x = 2t/(1−t²)`.
///
/// Returns `None` when `expr` is not rational in those trig functions of `var`:
/// e.g. it contains a bare `var`, an `exp(x)`/`log(x)`/inverse-trig call, a
/// power with a `var`-dependent exponent, or a trig call whose argument is not
/// exactly `var` (`sin(2x)`, `cos(x²)`, …).  Constants (free of `var`) pass
/// through unchanged.
fn weierstrass_rewrite(expr: ExprId, var: ExprId, t: ExprId, pool: &ExprPool) -> Option<ExprId> {
    if is_free_of(expr, var, pool) {
        return Some(expr);
    }
    if expr == var {
        // A bare occurrence of the integration variable is not rational-in-trig.
        return None;
    }

    let one = pool.integer(1_i32);
    let two = pool.integer(2_i32);
    let neg_one = pool.integer(-1_i32);
    let t2 = pool.pow(t, two);
    let one_plus_t2 = pool.add(vec![one, t2]);
    let one_minus_t2 = pool.add(vec![one, pool.mul(vec![neg_one, t2])]);

    match pool.get(expr) {
        ExprData::Add(args) => {
            let mut out = Vec::with_capacity(args.len());
            for a in args {
                out.push(weierstrass_rewrite(a, var, t, pool)?);
            }
            Some(pool.add(out))
        }
        ExprData::Mul(args) => {
            let mut out = Vec::with_capacity(args.len());
            for a in args {
                out.push(weierstrass_rewrite(a, var, t, pool)?);
            }
            Some(pool.mul(out))
        }
        ExprData::Pow { base, exp } => {
            // The exponent must be a constant (free of `var`) — e.g. the `−1` in
            // a denominator, or a positive integer power of sin/cos.
            if !is_free_of(exp, var, pool) {
                return None;
            }
            let new_base = weierstrass_rewrite(base, var, t, pool)?;
            Some(pool.pow(new_base, exp))
        }
        ExprData::Func { name, args } if args.len() == 1 && args[0] == var => match name.as_str() {
            "sin" => Some(pool.mul(vec![two, t, pool.pow(one_plus_t2, neg_one)])),
            "cos" => Some(pool.mul(vec![one_minus_t2, pool.pow(one_plus_t2, neg_one)])),
            "tan" => Some(pool.mul(vec![two, t, pool.pow(one_minus_t2, neg_one)])),
            _ => None,
        },
        _ => None,
    }
}

/// Integrate a rational function of `sin(var)`/`cos(var)`/`tan(var)` (single
/// frequency, argument exactly `var`) via the Weierstrass half-angle
/// substitution `t = tan(x/2)`:
///
/// ```text
/// sin x = 2t/(1+t²),  cos x = (1−t²)/(1+t²),  tan x = 2t/(1−t²),  dx = 2/(1+t²) dt.
/// ```
///
/// The integrand is rewritten as a rational function of `t`, integrated through
/// the full elementary pipeline (partial fractions / Rothstein–Trager / atan /
/// log), and back-substituted `t ↦ tan(x/2)`.
///
/// Placed *after* the dedicated trig fast-paths in [`integrate_raw`], so it only
/// catches genuinely rational-in-trig integrands those decline (e.g.
/// `1/(2+cos x)`); the nicer closed forms for `∫sin²`, `∫sec²`, `∫sin(2x)cos(x)`
/// are untouched.  Soundness-gated by [`verify_antiderivative`]: the candidate
/// is returned only when `d/dx result = integrand`, so a wrong antiderivative is
/// never produced.  Declines cleanly (`Ok(None)`) when the integrand is not
/// rational in trig or the `t`-integral does not close.
///
/// # Why this returns a `Result`
///
/// The `t`-integral is a *whole nested `integrate` call*, and the half-angle
/// substitution doubles the degree — `∫ 1/(sin⁹x + sin x + 1) dx` becomes a
/// degree-18 rational function, which measured **110 s** end to end. That inner
/// call has cooperative checkpoints of its own, but `.ok()?` threw their verdict
/// away exactly as `try_u_substitution` did, so the budget could not stop the
/// single most expensive route in the elementary integrator. A budget error now
/// propagates; a genuine decline still returns `Ok(None)`.
fn try_weierstrass_rational_trig(
    ctx: &mut IntegrateCtx,
    expr: ExprId,
    var: ExprId,
    pool: &ExprPool,
    log: &mut DerivationLog,
) -> Result<Option<ExprId>, IntegrationError> {
    // Only fire on genuine rational-trig integrands (a trig-containing sum in a
    // denominator); bare/product/power trig keep their nicer dedicated forms.
    if !has_rational_trig_denominator(expr, var, pool) {
        return Ok(None);
    }

    // A trig *polynomial* spelled over a Pythagorean denominator —
    // `cos⁴x/(cos²x + sin²x)`, which is what variation of parameters hands over
    // after dividing by the Wronskian of `{cos, sin}` — is not a rational-trig
    // integrand at all. Substituting `t = tan(x/2)` into it manufactured an
    // antiderivative with `atan(tan(x/2))` in it, which equals `x/2` only on
    // `(−π, π)`. Normalise first, and if the denominator disappears integrate
    // the polynomial directly: power reduction gives a closed form that is
    // continuous on ℝ.
    if let Some(found) = try_trig_normal_form_first(ctx, expr, var, pool, log)? {
        return Ok(Some(found));
    }

    // Fresh half-angle variable t = tan(x/2).
    let t = pool.symbol("__weierstrass_t", crate::kernel::Domain::Real);

    // Rewrite the integrand as a rational function of t.
    let Some(g_body) = weierstrass_rewrite(expr, var, t, pool) else {
        return Ok(None);
    };

    // Jacobian: dx = 2/(1+t²) dt.
    let one = pool.integer(1_i32);
    let t2 = pool.pow(t, pool.integer(2_i32));
    let one_plus_t2 = pool.add(vec![one, t2]);
    let jac = pool.mul(vec![
        pool.integer(2_i32),
        pool.pow(one_plus_t2, pool.integer(-1_i32)),
    ]);
    let g = simplify(pool.mul(vec![g_body, jac]), pool).value;

    // Integrate the rational function in t through the full elementary pipeline.
    // `g` is rational in `t` with no trig of `t`, so this path cannot re-fire and
    // recursion is bounded.
    // A `RootSum` here would have to survive the back-substitution and the
    // gate below, and building one costs the Lazard–Rioboo–Trager number-field
    // GCD that dominates this route; `RootSumUse::Discard` declines before
    // paying it (a cost decision, see `RootSumUse`).
    let inner = match ctx.with_root_sum(RootSumUse::Discard, |ctx| integrate_sub(ctx, g, t, pool)) {
        Ok(inner) => inner,
        // Not this route declining — the caller wants out.
        Err(e) if e.is_budget() => return Err(e),
        // `P′/(P² + k)`, whose real form the suppressed `RootSum` would
        // have carried: `atan(P/√k)/√k` (gated below with the rest).
        Err(_) => match super::rational_atan::atan_of_polynomial(g, t, pool) {
            Some(f) => DerivedExpr::new(f),
            None => return Ok(None),
        },
    };

    // Back-substitute t = tan(x/2), rewriting every `atan(a·t + b)` into a
    // form that is continuous across the odd multiples of π first (see
    // [`continuous_atan_of_half_angle`]); a bare `atan(a·tan(x/2) + b)` jumps
    // by `±π` there.
    let half = pool.rational(1_i32, 2_i32);
    let half_x = pool.mul(vec![half, var]);
    let tan_half = pool.func("tan", vec![half_x]);
    let mut back = HashMap::new();
    back.insert(t, tan_half);
    let continuous = crate::kernel::subs(
        continuous_half_angle(inner.value, t, var, pool),
        &back,
        pool,
    );
    let mut result = simplify(continuous, pool).value;
    // The `−log(1 + cos x)` halves of the rewritten quadratic logs cancel only
    // once their coefficients are distributed; plain `simplify` leaves
    // `c·(log h − log(1 + cos x))` alone. Expand when that is what it takes.
    let pole_log = pool.func(
        "log",
        vec![pool.add(vec![pool.integer(1_i32), pool.func("cos", vec![var])])],
    );
    if contains_subexpr(result, pole_log, pool) {
        let expanded = simplify_expanded(continuous, pool).value;
        if !contains_subexpr(expanded, pole_log, pool) {
            result = expanded;
        }
    }

    // Soundness gate: d/dx(result) must equal the original integrand.
    if !verify_antiderivative(result, expr, var, pool) {
        return Ok(None);
    }
    // Every term the rewrite above could not reach (an `atan` of a non-linear
    // function of `t`, a slope whose sign is unknown) still jumps at `x = π`.
    // The result is then an antiderivative on `(−π, π)` only, and its log step
    // says so — side condition `π − |x| > 0` — instead of presenting as global.
    if half_angle_result_jumps(result, expr, var, pool) {
        // Cancel the jumps exactly where they can be sized (one-sided limits
        // at the odd multiples of π); only what resists keeps the local label.
        if !ctx.options.raw_antiderivative {
            if let Some(fixed) =
                super::continuity::periodic_step_correction(result, expr, var, pool)
            {
                log.push(RewriteStep::simple("int_weierstrass_trig", expr, result));
                log.push(RewriteStep::simple(
                    super::continuity::STEP_CORRECTION_RULE,
                    result,
                    fixed,
                ));
                return Ok(Some(fixed));
            }
        }
        let pi = pool.symbol("pi", crate::kernel::Domain::Real);
        let window = pool.add(vec![
            pi,
            pool.mul(vec![pool.integer(-1_i32), pool.func("abs", vec![var])]),
        ]);
        log.push(RewriteStep::with_conditions(
            WEIERSTRASS_LOCAL_RULE,
            expr,
            result,
            vec![crate::deriv::log::SideCondition::Positive(window)],
        ));
        return Ok(Some(result));
    }
    log.push(RewriteStep::simple("int_weierstrass_trig", expr, result));
    Ok(Some(result))
}

/// Rule name of a half-angle antiderivative that is valid on `(−π, π)` only.
///
/// The step carries the side condition `π − |x| > 0`. A caller that needs an
/// antiderivative on all of ℝ — `dsolve` building a particular solution —
/// looks for this name and treats the result as not good enough.
pub(crate) const WEIERSTRASS_LOCAL_RULE: &str = "int_weierstrass_trig_local";

/// Integrate the trig normal form of `expr` instead, when normalising removes
/// every rational-trig denominator (`cos⁴x/(cos²x + sin²x) → cos⁴x`).
///
/// `Ok(None)` when normalising changes nothing useful or the normal form does
/// not close; a budget error propagates. The candidate is gated against the
/// *original* integrand.
fn try_trig_normal_form_first(
    ctx: &mut IntegrateCtx,
    expr: ExprId,
    var: ExprId,
    pool: &ExprPool,
    log: &mut DerivationLog,
) -> Result<Option<ExprId>, IntegrationError> {
    let normal = crate::simplify::engine::simplify_trig_normal_form(expr, pool).value;
    if normal == expr || has_rational_trig_denominator(normal, var, pool) {
        return Ok(None);
    }
    // `normal` has no rational-trig denominator, so the half-angle route
    // cannot fire again on it: the recursion is one level deep.
    let found = match integrate_sub(ctx, normal, var, pool) {
        Ok(found) => found,
        Err(e) if e.is_budget() => return Err(e),
        Err(_) => return Ok(None),
    };
    if !verify_antiderivative(found.value, expr, var, pool) {
        return Ok(None);
    }
    log.push(RewriteStep::simple(
        "int_trig_normal_form",
        expr,
        found.value,
    ));
    Ok(Some(found.value))
}

/// Numeric value of a closed constant (no free symbol but `pi`), if any.
/// Does `e` contain `log(1 + cos x)` — `pole_log`, matched up to the order of
/// the two summands?
fn contains_subexpr(e: ExprId, pole_log: ExprId, pool: &ExprPool) -> bool {
    let same = |a: ExprId| -> bool {
        if a == pole_log {
            return true;
        }
        let (ExprData::Func { name, args }, ExprData::Func { args: pargs, .. }) =
            (pool.get(a), pool.get(pole_log))
        else {
            return false;
        };
        if name != "log" || args.len() != 1 {
            return false;
        }
        match (pool.get(args[0]), pool.get(pargs[0])) {
            (ExprData::Add(x), ExprData::Add(y)) => {
                x.len() == y.len() && x.iter().all(|t| y.contains(t))
            }
            _ => false,
        }
    };
    if same(e) {
        return true;
    }
    match pool.get(e) {
        ExprData::Add(args) | ExprData::Mul(args) | ExprData::Func { args, .. } => {
            args.iter().any(|&a| contains_subexpr(a, pole_log, pool))
        }
        ExprData::Pow { base, exp } => {
            contains_subexpr(base, pole_log, pool) || contains_subexpr(exp, pole_log, pool)
        }
        _ => false,
    }
}

fn closed_constant_value(e: ExprId, pool: &ExprPool) -> Option<f64> {
    crate::jit::eval_interp(e, &HashMap::new(), pool).filter(|v| v.is_finite())
}

/// Rewrite each `atan(a·t + b)` in `f` (`t = tan(x/2)`, `a`, `b` real
/// constants, `a ≠ 0`) into a form that is continuous on all of ℝ.
///
/// With `θ = x/2` and `a > 0`, `atan(a·tan θ + b) − θ` tends to `0` at both
/// ends of `(−π/2, π/2)`, so it extends to a continuous `π`-periodic function
/// of `θ`. Its sine and cosine are positive multiples of
///
/// ```text
/// N = (a − 1)·sin x + b·(1 + cos x),   D = (1 + a) + (1 − a)·cos x + b·sin x,
/// ```
///
/// and it lies strictly inside `(−π, π)`, so it is exactly `atan2(N, D)`:
///
/// ```text
/// atan(a·tan(x/2) + b) = x/2 + atan2(N, D)       on (−π, π),
/// ```
///
/// and the right-hand side is continuous on ℝ. When `4a > b²` `D` never
/// vanishes and `atan2(N, D)` is the plain `atan(N/D)`, which is what is
/// emitted then. A negative slope goes through `atan(u) = −atan(−u)`.
/// `atan(tan(x/2))` itself becomes `x/2`.
///
/// Terms it cannot rewrite are left alone; [`half_angle_result_jumps`] catches
/// what remains.
fn continuous_half_angle_atans(f: ExprId, t: ExprId, var: ExprId, pool: &ExprPool) -> ExprId {
    if is_free_of(f, t, pool) {
        return f;
    }
    match pool.get(f) {
        ExprData::Func { name, args } if name == "atan" && args.len() == 1 => {
            continuous_atan_of_half_angle(args[0], t, var, pool).unwrap_or(f)
        }
        ExprData::Func { name, args } if name == "log" && args.len() == 1 => {
            continuous_log_of_half_angle(args[0], t, var, pool).unwrap_or(f)
        }
        ExprData::Add(args) => pool.add(
            args.iter()
                .map(|&a| continuous_half_angle_atans(a, t, var, pool))
                .collect(),
        ),
        ExprData::Mul(args) => pool.mul(
            args.iter()
                .map(|&a| continuous_half_angle_atans(a, t, var, pool))
                .collect(),
        ),
        _ => f,
    }
}

/// `log(A·t² + B·t + C)` with `t = tan(x/2)`, spelled without `tan`.
///
/// `cos²(x/2)·(A·tan²(x/2) + B·tan(x/2) + C) = (A(1 − cos x) + B sin x +
/// C(1 + cos x))/2` and `cos²(x/2) = (1 + cos x)/2`, so
///
/// ```text
/// log(A·t² + B·t + C) = log(A(1 − cos x) + B·sin x + C(1 + cos x)) − log(1 + cos x).
/// ```
///
/// The first term is a trig polynomial, finite across `x = π` when the
/// quadratic has no real root. The `−log(1 + cos x)` terms each blow up there,
/// but a half-angle antiderivative of an integrand finite at π has finite
/// limits as `t → ±∞`, so the weights of its quadratic logs sum to zero and
/// these terms cancel once `simplify` collects them — leaving no `tan(x/2)` and
/// no pole for the definite-integration path to take a limit through. When
/// they do not cancel, the result is no worse than the `tan` form, and
/// [`half_angle_result_jumps`] still judges it.
fn continuous_log_of_half_angle(
    u: ExprId,
    t: ExprId,
    var: ExprId,
    pool: &ExprPool,
) -> Option<ExprId> {
    let d1 = simplify(crate::diff::diff(u, t, pool).ok()?.value, pool).value;
    let d2 = simplify(crate::diff::diff(d1, t, pool).ok()?.value, pool).value;
    if !is_free_of(d2, t, pool) || is_zero(d2, pool) {
        return None;
    }
    let mut at_zero = HashMap::new();
    at_zero.insert(t, pool.integer(0_i32));
    let c = simplify(crate::kernel::subs(u, &at_zero, pool), pool).value;
    let b = simplify(crate::kernel::subs(d1, &at_zero, pool), pool).value;
    let a = simplify(pool.mul(vec![pool.rational(1_i32, 2_i32), d2]), pool).value;
    let one = pool.integer(1_i32);
    let neg = |e: ExprId| pool.mul(vec![pool.integer(-1_i32), e]);
    let cos_x = pool.func("cos", vec![var]);
    let one_plus_cos = pool.add(vec![one, cos_x]);
    let h = simplify(
        pool.add(vec![
            pool.mul(vec![a, pool.add(vec![one, neg(cos_x)])]),
            pool.mul(vec![b, pool.func("sin", vec![var])]),
            pool.mul(vec![c, one_plus_cos]),
        ]),
        pool,
    )
    .value;
    Some(pool.add(vec![
        pool.func("log", vec![h]),
        neg(pool.func("log", vec![one_plus_cos])),
    ]))
}

/// The continuous replacement for `atan(u)`, `u = a·t + b`; see
/// [`continuous_half_angle_atans`]. `None` when `u` is not linear in `t` with
/// a real, numerically signed slope.
fn continuous_atan_of_half_angle(
    u: ExprId,
    t: ExprId,
    var: ExprId,
    pool: &ExprPool,
) -> Option<ExprId> {
    let slope = simplify(crate::diff::diff(u, t, pool).ok()?.value, pool).value;
    if !is_free_of(slope, t, pool) {
        return None;
    }
    let mut at_zero = HashMap::new();
    at_zero.insert(t, pool.integer(0_i32));
    let intercept = simplify(crate::kernel::subs(u, &at_zero, pool), pool).value;
    let a_num = closed_constant_value(slope, pool)?;
    let b_num = closed_constant_value(intercept, pool)?;
    if a_num == 0.0 {
        return None;
    }
    let sign = if a_num > 0.0 { 1_i32 } else { -1_i32 };
    let s = pool.integer(sign);
    let a = simplify(pool.mul(vec![s, slope]), pool).value;
    let b = simplify(pool.mul(vec![s, intercept]), pool).value;
    let (a_num, b_num) = (a_num.abs(), b_num * f64::from(sign));

    let one = pool.integer(1_i32);
    let neg = |e: ExprId| pool.mul(vec![pool.integer(-1_i32), e]);
    let sin_x = pool.func("sin", vec![var]);
    let cos_x = pool.func("cos", vec![var]);
    let n = simplify(
        pool.add(vec![
            pool.mul(vec![pool.add(vec![a, neg(one)]), sin_x]),
            pool.mul(vec![b, pool.add(vec![one, cos_x])]),
        ]),
        pool,
    )
    .value;
    let d = simplify(
        pool.add(vec![
            one,
            a,
            pool.mul(vec![pool.add(vec![one, neg(a)]), cos_x]),
            pool.mul(vec![b, sin_x]),
        ]),
        pool,
    )
    .value;
    // `D > 0` everywhere iff `(1 + a)² > (1 − a)² + b²`, i.e. `4a > b²`. Keep a
    // margin so a rounding-level tie takes the `atan2` branch, which is right
    // either way.
    let angle = if 4.0 * a_num - b_num * b_num > 1e-12 * (1.0 + 4.0 * a_num) {
        pool.func(
            "atan",
            vec![pool.mul(vec![n, pool.pow(d, pool.integer(-1_i32))])],
        )
    } else {
        pool.func("atan2", vec![n, d])
    };
    let half_x = pool.mul(vec![pool.rational(1_i32, 2_i32), var]);
    Some(pool.mul(vec![s, pool.add(vec![half_x, angle])]))
}

/// Does the half-angle antiderivative `f` of `integrand` jump at `x = π`
/// although the integrand is finite there?
///
/// `t = tan(x/2)` runs off to `±∞` at every odd multiple of π, so that is the
/// only place a term [`continuous_half_angle_atans`] did not rewrite can jump.
/// Undecidable (free parameters, an `f` the interpreter cannot evaluate, an
/// integrand singular at π) is reported as *no jump*; the definite-integration
/// path has its own jump scan.
fn half_angle_result_jumps(f: ExprId, integrand: ExprId, var: ExprId, pool: &ExprPool) -> bool {
    let at = |e: ExprId, xv: f64| -> Option<f64> {
        let mut env = HashMap::new();
        env.insert(var, xv);
        crate::jit::eval_interp(e, &env, pool).filter(|v| v.is_finite())
    };
    let pi = std::f64::consts::PI;
    if at(integrand, pi).is_none() {
        return false;
    }
    let h = 1e-7;
    match (at(f, pi - h), at(f, pi + h)) {
        (Some(l), Some(r)) => (r - l).abs() > 1e-4 * (1.0 + l.abs().max(r.abs())),
        _ => false,
    }
}

/// [`continuous_half_angle_atans`], plus the *rational* part of a tangent
/// substitution's antiderivative rewritten without the tangent.
///
/// `t = tan θ` with `θ = angle/2`. A term `P(t)/Q(t)` with `deg P ≤ deg Q = n`
/// equals `P̃(sin θ, cos θ)/Q̃(sin θ, cos θ)` with both sides homogenised by
/// `cos^n θ`; the denominator is `lc(Q)·sin^n θ ≠ 0` where `cos θ = 0`, so the
/// rewritten term is finite and continuous across the poles of `tan θ` — where
/// the `tan` form is a `∞/∞` the endpoint machinery cannot evaluate
/// (`∫_0^{10} dx/(2 + cos x)²` was refused at `x = π` for exactly that).
fn continuous_half_angle(f: ExprId, t: ExprId, angle: ExprId, pool: &ExprPool) -> ExprId {
    let terms = match pool.get(f) {
        ExprData::Add(xs) => xs,
        _ => vec![f],
    };
    let (rational, rest): (Vec<ExprId>, Vec<ExprId>) = terms
        .into_iter()
        .partition(|&e| !is_free_of(e, t, pool) && is_rational_in(e, t, pool));
    let mut out: Vec<ExprId> = rest
        .iter()
        .map(|&e| continuous_half_angle_atans(e, t, angle, pool))
        .collect();
    if !rational.is_empty() {
        let r = pool.add(rational);
        out.push(half_angle_rational(r, t, angle, pool).unwrap_or(r));
    }
    pool.add(out)
}

/// `e` built from `t`, `t`-free constants, `+`, `·` and integer powers only.
fn is_rational_in(e: ExprId, t: ExprId, pool: &ExprPool) -> bool {
    if is_free_of(e, t, pool) || e == t {
        return true;
    }
    match pool.get(e) {
        ExprData::Add(xs) | ExprData::Mul(xs) => xs.iter().all(|&x| is_rational_in(x, t, pool)),
        ExprData::Pow { base, exp } => {
            as_integer(exp, pool).is_some() && is_rational_in(base, t, pool)
        }
        _ => false,
    }
}

/// Degree in `t` of an expanded polynomial expression, `None` if it is not one.
fn poly_degree_in(e: ExprId, t: ExprId, pool: &ExprPool) -> Option<i64> {
    if is_free_of(e, t, pool) {
        return Some(0);
    }
    if e == t {
        return Some(1);
    }
    match pool.get(e) {
        ExprData::Add(xs) => xs
            .iter()
            .map(|&x| poly_degree_in(x, t, pool))
            .try_fold(0_i64, |m, d| d.map(|d| m.max(d))),
        ExprData::Mul(xs) => xs
            .iter()
            .map(|&x| poly_degree_in(x, t, pool))
            .try_fold(0_i64, |m, d| d.map(|d| m + d)),
        ExprData::Pow { base, exp } => {
            let k = as_integer(exp, pool)?;
            if k < 0 {
                return None;
            }
            Some(poly_degree_in(base, t, pool)? * k)
        }
        _ => None,
    }
}

/// Does `e` contain `base^k` with `k < 0` (or `base` under a non-integer power)?
fn has_inverse_power_of(e: ExprId, base: ExprId, pool: &ExprPool) -> bool {
    match pool.get(e) {
        ExprData::Pow { base: b, exp } => {
            (b == base && !matches!(as_integer(exp, pool), Some(k) if k >= 0))
                || has_inverse_power_of(b, base, pool)
        }
        ExprData::Add(xs) | ExprData::Mul(xs) => {
            xs.iter().any(|&x| has_inverse_power_of(x, base, pool))
        }
        ExprData::Func { args, .. } => args.iter().any(|&x| has_inverse_power_of(x, base, pool)),
        _ => false,
    }
}

/// The rewrite of [`continuous_half_angle`] for one rational term; `None` when
/// the numerator outgrows the denominator (the term is then unbounded at the
/// pole and the integrand singular there) or the homogenisation does not
/// clear.
fn half_angle_rational(r: ExprId, t: ExprId, angle: ExprId, pool: &ExprPool) -> Option<ExprId> {
    let (n, d) = crate::poly::cancel::together_parts(r, vec![t], pool).ok()?;
    let (dn, dd) = (poly_degree_in(n, t, pool)?, poly_degree_in(d, t, pool)?);
    if dd == 0 || dn > dd {
        return None;
    }
    let theta = simplify(pool.mul(vec![pool.rational(1_i32, 2_i32), angle]), pool).value;
    let sin_t = pool.func("sin", vec![theta]);
    let cos_t = pool.func("cos", vec![theta]);
    // Σ cₖ·tᵏ ↦ Σ cₖ·sinᵏθ·cos^{n−k}θ, monomial by monomial (`simplify` does
    // not distribute a power over a product, so substituting `t = sin/cos`
    // and expanding would leave `(sin·cos⁻¹)ᵏ` behind).
    let homogenise = |p: ExprId| -> Option<ExprId> {
        let monomials = match pool.get(p) {
            ExprData::Add(xs) => xs,
            _ => vec![p],
        };
        let mut out = Vec::with_capacity(monomials.len());
        for m in monomials {
            let (coef, k) = monomial_in(m, t, pool)?;
            if k > dd {
                return None;
            }
            out.push(pool.mul(vec![
                coef,
                pool.pow(sin_t, pool.integer(k)),
                pool.pow(cos_t, pool.integer(dd - k)),
            ]));
        }
        let h = simplify(pool.add(out), pool).value;
        (!has_inverse_power_of(h, cos_t, pool) && is_free_of(h, t, pool)).then_some(h)
    };
    let (nh, dh) = (homogenise(n)?, homogenise(d)?);
    Some(pool.mul(vec![nh, pool.pow(dh, pool.integer(-1_i32))]))
}

/// `(c, k)` with `m = c·tᵏ`, `c` free of `t`; `None` if `m` is not a monomial.
fn monomial_in(m: ExprId, t: ExprId, pool: &ExprPool) -> Option<(ExprId, i64)> {
    if is_free_of(m, t, pool) {
        return Some((m, 0));
    }
    let power = |f: ExprId| -> Option<i64> {
        if f == t {
            return Some(1);
        }
        match pool.get(f) {
            ExprData::Pow { base, exp } if base == t => as_integer(exp, pool).filter(|&k| k >= 0),
            _ => None,
        }
    };
    if let Some(k) = power(m) {
        return Some((pool.integer(1_i32), k));
    }
    let ExprData::Mul(xs) = pool.get(m) else {
        return None;
    };
    let mut k = 0;
    let mut coef = Vec::new();
    for x in xs {
        if is_free_of(x, t, pool) {
            coef.push(x);
        } else {
            k += power(x)?;
        }
    }
    Some((pool.mul(coef), k))
}

/// Rewrite `expr`, a rational function of `sin(var)`, `cos(var)`, `tan(var)`,
/// under `sin ↦ t·c`, `cos ↦ c`, `tan ↦ t` (`t = tan x`, `c = cos x`).
fn bioche_rewrite(
    expr: ExprId,
    var: ExprId,
    t: ExprId,
    c: ExprId,
    pool: &ExprPool,
) -> Option<ExprId> {
    if is_free_of(expr, var, pool) {
        return Some(expr);
    }
    match pool.get(expr) {
        ExprData::Add(args) => Some(
            pool.add(
                args.iter()
                    .map(|&a| bioche_rewrite(a, var, t, c, pool))
                    .collect::<Option<Vec<_>>>()?,
            ),
        ),
        ExprData::Mul(args) => Some(
            pool.mul(
                args.iter()
                    .map(|&a| bioche_rewrite(a, var, t, c, pool))
                    .collect::<Option<Vec<_>>>()?,
            ),
        ),
        ExprData::Pow { base, exp } => {
            as_integer(exp, pool)?;
            Some(pool.pow(bioche_rewrite(base, var, t, c, pool)?, exp))
        }
        ExprData::Func { name, args } if args.len() == 1 && args[0] == var => match name.as_str() {
            "sin" => Some(pool.mul(vec![t, c])),
            "cos" => Some(c),
            "tan" => Some(t),
            _ => None,
        },
        _ => None,
    }
}

/// Parity of the degree in `c` shared by every monomial of the expanded
/// polynomial `e`; `None` when the monomials disagree.
fn c_parity(e: ExprId, c: ExprId, pool: &ExprPool) -> Option<i64> {
    if is_free_of(e, c, pool) {
        return Some(0);
    }
    if e == c {
        return Some(1);
    }
    match pool.get(e) {
        ExprData::Add(xs) => {
            let mut parity = None;
            for x in xs {
                let p = c_parity(x, c, pool)?;
                if parity.is_some_and(|q| q != p) {
                    return None;
                }
                parity = Some(p);
            }
            parity
        }
        ExprData::Mul(xs) => xs
            .iter()
            .map(|&x| c_parity(x, c, pool))
            .try_fold(0_i64, |m, p| p.map(|p| (m + p).rem_euclid(2))),
        ExprData::Pow { base, exp } => {
            let k = as_integer(exp, pool)?;
            Some((c_parity(base, c, pool)? * k).rem_euclid(2))
        }
        _ => None,
    }
}

/// Replace every even power `c^{2j}` by `w^j`; `None` on an odd power.
fn even_c_powers(e: ExprId, c: ExprId, w: ExprId, pool: &ExprPool) -> Option<ExprId> {
    if is_free_of(e, c, pool) {
        return Some(e);
    }
    if e == c {
        return None;
    }
    match pool.get(e) {
        ExprData::Add(xs) => Some(
            pool.add(
                xs.iter()
                    .map(|&x| even_c_powers(x, c, w, pool))
                    .collect::<Option<Vec<_>>>()?,
            ),
        ),
        ExprData::Mul(xs) => Some(
            pool.mul(
                xs.iter()
                    .map(|&x| even_c_powers(x, c, w, pool))
                    .collect::<Option<Vec<_>>>()?,
            ),
        ),
        ExprData::Pow { base, exp } if base == c => {
            let k = as_integer(exp, pool)?;
            (k % 2 == 0).then(|| pool.pow(w, pool.integer(k / 2)))
        }
        _ => None,
    }
}

/// Rule name of the `t = tan x` route (Bioche's rule for integrands invariant
/// under `x ↦ x + π`).
const BIOCHE_RULE: &str = "int_bioche_tan_trig";

/// `∫ R(sin x, cos x) dx` with `R(−s, −c) = R(s, c)` — invariant under
/// `x ↦ x + π` — by `t = tan x` (Bioche's rule): `sin² = t²/(1+t²)`,
/// `cos² = 1/(1+t²)`, `sin·cos = t/(1+t²)`, `dx = dt/(1+t²)`.
///
/// Behind the half-angle route, for the integrands it declines: half-angle
/// doubles the degree, and `∫ dx/(1 + sin²x)` becomes a quartic in
/// `tan(x/2)` with no rational roots, while `tan x` makes it `1/(1 + 2t²)`.
/// The back-substitution uses the same continuous forms as the half-angle
/// route with `θ = x`, and any jump left at `π/2 + kπ` is cancelled exactly by
/// [`super::continuity::periodic_step_correction`] (or, failing that, the
/// result is labelled valid on `(−π/2, π/2)` only).
fn try_bioche_tan_rational_trig(
    ctx: &mut IntegrateCtx,
    expr: ExprId,
    var: ExprId,
    pool: &ExprPool,
    log: &mut DerivationLog,
) -> Result<Option<ExprId>, IntegrationError> {
    if !has_rational_trig_denominator(expr, var, pool) {
        return Ok(None);
    }
    let t = pool.symbol("__bioche_t", crate::kernel::Domain::Real);
    let c = pool.symbol("__bioche_c", crate::kernel::Domain::Real);
    let Some(body) = bioche_rewrite(expr, var, t, c, pool) else {
        return Ok(None);
    };
    // dx = cos²x dt.
    let g = pool.mul(vec![body, pool.pow(c, pool.integer(2_i32))]);
    let Ok((n, d)) = crate::poly::cancel::together_parts(g, vec![t, c], pool) else {
        return Ok(None);
    };
    let (Some(pn), Some(pd)) = (c_parity(n, c, pool), c_parity(d, c, pool)) else {
        return Ok(None);
    };
    if pn != pd {
        // Not invariant under x ↦ x + π.
        return Ok(None);
    }
    let (n, d) = if pn == 1 {
        (
            simplify_expanded(pool.mul(vec![n, c]), pool).value,
            simplify_expanded(pool.mul(vec![d, c]), pool).value,
        )
    } else {
        (n, d)
    };
    let one_plus_t2 = pool.add(vec![pool.integer(1_i32), pool.pow(t, pool.integer(2_i32))]);
    let w = pool.pow(one_plus_t2, pool.integer(-1_i32));
    let (Some(n), Some(d)) = (even_c_powers(n, c, w, pool), even_c_powers(d, c, w, pool)) else {
        return Ok(None);
    };
    let quotient = pool.mul(vec![n, pool.pow(d, pool.integer(-1_i32))]);
    let Ok(g_t) = crate::poly::cancel::cancel(quotient, vec![t], pool) else {
        return Ok(None);
    };
    let g_t = simplify(g_t, pool).value;
    if !is_free_of(g_t, c, pool) || !is_free_of(g_t, var, pool) {
        return Ok(None);
    }
    let inner = match ctx.with_root_sum(RootSumUse::Discard, |ctx| integrate_sub(ctx, g_t, t, pool))
    {
        Ok(inner) => inner,
        Err(e) if e.is_budget() => return Err(e),
        Err(_) => match super::rational_atan::atan_of_polynomial(g_t, t, pool) {
            Some(f) => DerivedExpr::new(f),
            None => return Ok(None),
        },
    };
    let two_x = pool.mul(vec![pool.integer(2_i32), var]);
    let mut back = HashMap::new();
    back.insert(t, pool.func("tan", vec![var]));
    let continuous = crate::kernel::subs(
        continuous_half_angle(inner.value, t, two_x, pool),
        &back,
        pool,
    );
    let mut result = simplify(continuous, pool).value;
    let pole_log = pool.func(
        "log",
        vec![pool.add(vec![pool.integer(1_i32), pool.func("cos", vec![two_x])])],
    );
    let pole_log = simplify(pole_log, pool).value;
    if contains_subexpr(result, pole_log, pool) {
        let expanded = simplify_expanded(continuous, pool).value;
        if !contains_subexpr(expanded, pole_log, pool) {
            result = expanded;
        }
    }
    if !verify_antiderivative(result, expr, var, pool) {
        return Ok(None);
    }
    if !ctx.options.raw_antiderivative {
        if let Some(fixed) = super::continuity::periodic_step_correction(result, expr, var, pool) {
            log.push(RewriteStep::simple(BIOCHE_RULE, expr, result));
            log.push(RewriteStep::simple(
                super::continuity::STEP_CORRECTION_RULE,
                result,
                fixed,
            ));
            return Ok(Some(fixed));
        }
    }
    let half_pi = std::f64::consts::FRAC_PI_2;
    let jumps = {
        let at = |xv: f64| {
            let mut env = HashMap::new();
            env.insert(var, xv);
            crate::jit::eval_interp(result, &env, pool).filter(|v| v.is_finite())
        };
        let mut env = HashMap::new();
        env.insert(var, half_pi);
        let regular = crate::jit::eval_interp(expr, &env, pool).is_some_and(|v| v.is_finite());
        regular
            && match (at(half_pi - 1e-7), at(half_pi + 1e-7)) {
                (Some(l), Some(r)) => (r - l).abs() > 1e-4 * (1.0 + l.abs().max(r.abs())),
                _ => false,
            }
    };
    if jumps {
        let half_pi_e = pool.mul(vec![
            pool.rational(1_i32, 2_i32),
            pool.symbol("pi", crate::kernel::Domain::Real),
        ]);
        let window = pool.add(vec![
            half_pi_e,
            pool.mul(vec![pool.integer(-1_i32), pool.func("abs", vec![var])]),
        ]);
        log.push(RewriteStep::with_conditions(
            WEIERSTRASS_LOCAL_RULE,
            expr,
            result,
            vec![crate::deriv::log::SideCondition::Positive(window)],
        ));
        return Ok(Some(result));
    }
    log.push(RewriteStep::simple(BIOCHE_RULE, expr, result));
    Ok(Some(result))
}

/// `sin ↦ s`, `cos ↦ c`, `tan ↦ s/c` (argument exactly `var`); `None` when
/// `expr` is not rational in those.
fn sincos_rewrite(
    expr: ExprId,
    var: ExprId,
    s: ExprId,
    c: ExprId,
    pool: &ExprPool,
) -> Option<ExprId> {
    if is_free_of(expr, var, pool) {
        return Some(expr);
    }
    match pool.get(expr) {
        ExprData::Add(args) => Some(
            pool.add(
                args.iter()
                    .map(|&a| sincos_rewrite(a, var, s, c, pool))
                    .collect::<Option<Vec<_>>>()?,
            ),
        ),
        ExprData::Mul(args) => Some(
            pool.mul(
                args.iter()
                    .map(|&a| sincos_rewrite(a, var, s, c, pool))
                    .collect::<Option<Vec<_>>>()?,
            ),
        ),
        ExprData::Pow { base, exp } => {
            as_integer(exp, pool)?;
            Some(pool.pow(sincos_rewrite(base, var, s, c, pool)?, exp))
        }
        ExprData::Func { name, args } if args.len() == 1 && args[0] == var => match name.as_str() {
            "sin" => Some(s),
            "cos" => Some(c),
            "tan" => Some(pool.mul(vec![s, pool.pow(c, pool.integer(-1_i32))])),
            _ => None,
        },
        _ => None,
    }
}

/// Rule name of the `u = cos x` / `u = sin x` routes (Bioche's rules for
/// integrands odd under `x ↦ −x` / `x ↦ π − x`).
const BIOCHE_SINCOS_RULE: &str = "int_bioche_sincos_trig";

/// `∫ R(sin x, cos x) dx` by Bioche's other two rules.
///
/// * `R(−s, c) = −R(s, c)` (the form `R dx` is invariant under `x ↦ −x`):
///   `R = s·S(s², c)` and `u = cos x` gives `−∫ S(1 − u², u) du`.
/// * `R(s, −c) = −R(s, c)` (invariant under `x ↦ π − x`): `R = c·S(s, c²)`
///   and `u = sin x` gives `∫ S(u, 1 − u²) du`.
///
/// The substituted integrand is a rational function of `u` of the integrand's
/// own degree, and back-substitution `u ↦ cos x` (or `sin x`) introduces no
/// pole the integrand does not have, so the antiderivative is continuous
/// wherever the integrand is.  Gated against the original integrand.
fn try_bioche_sincos_rational_trig(
    ctx: &mut IntegrateCtx,
    expr: ExprId,
    var: ExprId,
    pool: &ExprPool,
    log: &mut DerivationLog,
) -> Result<Option<ExprId>, IntegrationError> {
    if !has_rational_trig_denominator(expr, var, pool) {
        return Ok(None);
    }
    let s = pool.symbol("__bioche_s", crate::kernel::Domain::Real);
    let c = pool.symbol("__bioche_c", crate::kernel::Domain::Real);
    let u = pool.symbol("__bioche_u", crate::kernel::Domain::Real);
    let Some(body) = sincos_rewrite(expr, var, s, c, pool) else {
        return Ok(None);
    };
    let Ok((n, d)) = crate::poly::cancel::together_parts(body, vec![s, c], pool) else {
        return Ok(None);
    };
    let one_minus_u2 = pool.add(vec![
        pool.integer(1_i32),
        pool.mul(vec![pool.integer(-1_i32), pool.pow(u, pool.integer(2_i32))]),
    ]);
    // (odd generator, other generator, back-substitution, sign of du)
    let routes = [
        (s, c, pool.func("cos", vec![var]), -1_i32),
        (c, s, pool.func("sin", vec![var]), 1_i32),
    ];
    for (odd, other, back_to, sign) in routes {
        crate::budget::check()?;
        let (Some(pn), Some(pd)) = (c_parity(n, odd, pool), c_parity(d, odd, pool)) else {
            continue;
        };
        if pn == pd {
            continue; // even in `odd`: this rule does not apply
        }
        // R/odd = n/(d·odd) with even powers of `odd` only: when `n` is the
        // odd part, multiply both by `odd` once more.
        let (num, den) = if pn == 1 {
            (
                simplify_expanded(pool.mul(vec![n, odd]), pool).value,
                simplify_expanded(pool.mul(vec![d, pool.pow(odd, pool.integer(2_i32))]), pool)
                    .value,
            )
        } else {
            (n, simplify_expanded(pool.mul(vec![d, odd]), pool).value)
        };
        let (Some(num), Some(den)) = (
            even_c_powers(num, odd, one_minus_u2, pool),
            even_c_powers(den, odd, one_minus_u2, pool),
        ) else {
            continue;
        };
        let mut to_u = HashMap::new();
        to_u.insert(other, u);
        let num = crate::kernel::subs(num, &to_u, pool);
        let den = crate::kernel::subs(den, &to_u, pool);
        let quotient = pool.mul(vec![
            pool.integer(sign),
            num,
            pool.pow(den, pool.integer(-1_i32)),
        ]);
        let Ok(g_u) = crate::poly::cancel::cancel(quotient, vec![u], pool) else {
            continue;
        };
        let g_u = simplify(g_u, pool).value;
        if !is_free_of(g_u, s, pool) || !is_free_of(g_u, c, pool) || !is_free_of(g_u, var, pool) {
            continue;
        }
        let inner =
            match ctx.with_root_sum(RootSumUse::Discard, |ctx| integrate_sub(ctx, g_u, u, pool)) {
                Ok(inner) => inner,
                Err(e) if e.is_budget() => return Err(e),
                Err(_) => continue,
            };
        let mut back = HashMap::new();
        back.insert(u, back_to);
        let result = simplify(crate::kernel::subs(inner.value, &back, pool), pool).value;
        if !verify_antiderivative(result, expr, var, pool) {
            continue;
        }
        // `log(2cos x − 2√2)` is negative on all of ℝ: give the real branch.
        let result = super::real_log::realify_logs(result, expr, var, pool);
        log.push(RewriteStep::simple(BIOCHE_SINCOS_RULE, expr, result));
        return Ok(Some(result));
    }
    Ok(None)
}

/// `∫ R(cot u) dx` through a radical, by the reflection `cot u = tan(π/2 − u)`.
///
/// `cot` parses as `tan(u)^{-1}`, and the routes that see `(tan(u)^{-1})^{3/2}`
/// rewrite it with `(1/a)^{1/2} ↦ 1/a^{1/2}`, which is wrong by a sign where
/// `tan u < 0`; the answer is then refused by the complex-branch check (and
/// `∫_{1/5}^{1} cot(x)^{3/2} dx = 2.172…` with it). Reflecting first hands the
/// `tan`-radical routes the integrand they handle exactly: with `y = π/2 − u`,
/// `tan(u)^{-1} = tan y` *as numbers*, so `R(tan(u)^{-1}) = R(tan y)` on every
/// branch, and `F(x) = −G(π/2 − u)/u′` for `G = ∫R(tan y)dy`. `G`'s `tan y` is
/// written back as `tan(u)^{-1}` (the same value).
fn try_cot_reflection(
    ctx: &mut IntegrateCtx,
    expr: ExprId,
    var: ExprId,
    pool: &ExprPool,
) -> Result<Option<DerivedExpr<ExprId>>, IntegrationError> {
    // Every var-dependent function is the same `tan(u)`, `u` linear.
    fn tan_args(e: ExprId, var: ExprId, pool: &ExprPool, out: &mut Vec<ExprId>) -> bool {
        if is_free_of(e, var, pool) {
            return true;
        }
        match pool.get(e) {
            ExprData::Func { name, args } if name == "tan" && args.len() == 1 => {
                if !out.contains(&args[0]) {
                    out.push(args[0]);
                }
                true
            }
            ExprData::Add(xs) | ExprData::Mul(xs) => {
                xs.iter().all(|&x| tan_args(x, var, pool, out))
            }
            ExprData::Pow { base, exp } => {
                is_free_of(exp, var, pool) && tan_args(base, var, pool, out)
            }
            _ => false,
        }
    }
    // A reciprocal tangent under a fractional power: the shape the radical
    // routes mishandle.
    fn reciprocal_under_radical(e: ExprId, tan_u: ExprId, under: bool, pool: &ExprPool) -> bool {
        match pool.get(e) {
            ExprData::Pow { base, exp } => {
                let frac = as_integer(exp, pool).is_none();
                if under && base == tan_u && as_integer(exp, pool).is_some_and(|k| k < 0) {
                    return true;
                }
                reciprocal_under_radical(base, tan_u, under || frac, pool)
            }
            ExprData::Add(xs) | ExprData::Mul(xs) => xs
                .iter()
                .any(|&x| reciprocal_under_radical(x, tan_u, under, pool)),
            _ => false,
        }
    }
    let mut args = Vec::new();
    if !tan_args(expr, var, pool, &mut args) || args.len() != 1 {
        return Ok(None);
    }
    let u = args[0];
    let Some((a, _b)) = is_linear_in(u, var, pool) else {
        return Ok(None);
    };
    let tan_u = pool.func("tan", vec![u]);
    if !reciprocal_under_radical(expr, tan_u, false, pool) {
        return Ok(None);
    }
    let y = pool.symbol("__cot_reflection_y", crate::kernel::Domain::Real);
    let tan_y = pool.func("tan", vec![y]);
    let mut to_y = HashMap::new();
    to_y.insert(tan_u, pool.pow(tan_y, pool.integer(-1_i32)));
    let g = simplify(crate::kernel::subs(expr, &to_y, pool), pool).value;
    if !is_free_of(g, var, pool) {
        return Ok(None);
    }
    let big_g = match integrate_sub(ctx, g, y, pool) {
        Ok(r) => r,
        Err(e) if e.is_budget() => return Err(e),
        Err(_) => return Ok(None),
    };
    let reflected = pool.add(vec![
        pool.mul(vec![
            pool.rational(1_i32, 2_i32),
            pool.symbol("pi", crate::kernel::Domain::Real),
        ]),
        pool.mul(vec![pool.integer(-1_i32), u]),
    ]);
    let scale = pool.mul(vec![
        pool.integer(-1_i32),
        pool.pow(a, pool.integer(-1_i32)),
    ]);
    let candidates = {
        // Preferred: `tan y` written back as `tan(u)^{-1}`.
        let mut back = HashMap::new();
        back.insert(tan_y, pool.pow(tan_u, pool.integer(-1_i32)));
        let first = crate::kernel::subs(big_g.value, &back, pool);
        let mut back_y = HashMap::new();
        back_y.insert(y, reflected);
        let cot_form = crate::kernel::subs(first, &back_y, pool);
        let tan_form = crate::kernel::subs(big_g.value, &back_y, pool);
        [cot_form, tan_form]
    };
    for cand in candidates {
        if !is_free_of(cand, y, pool) {
            continue;
        }
        let f = simplify(pool.mul(vec![scale, cand]), pool).value;
        if verify_antiderivative(f, expr, var, pool)
            && super::branch_check::complex_branch_mismatch(f, expr, var, pool).is_none()
        {
            let mut log = DerivationLog::new();
            log.push(RewriteStep::simple("int_cot_reflection", expr, f));
            return Ok(Some(DerivedExpr::with_log(f, big_g.log.merge(log))));
        }
    }
    Ok(None)
}

/// Small explicit table for `∫ 1/cos²(u) = tan(u)/a`, `∫ 1/sin²(u) = −cot(u)/a`
/// (emitted as `−cos(u)/(a·sin(u))` so the result differentiates through the
/// registered primitives), and `∫ tan²(u) = tan(u)/a − x`, with `u = a·x+b`
/// linear in `var`.  Returns an unverified candidate; the caller gates it with
/// [`verify_antiderivative`].
fn trig_reciprocal_square_antiderivative(
    expr: ExprId,
    var: ExprId,
    pool: &ExprPool,
) -> Option<ExprId> {
    let ExprData::Pow { base, exp } = pool.get(expr) else {
        return None;
    };
    let mut n = as_integer(exp, pool)?;
    // `cot(u)²` parses as the nested `(tan(u)²)^(-1)`: flatten integer powers.
    let mut base = base;
    if let ExprData::Pow {
        base: inner,
        exp: k,
    } = pool.get(base)
    {
        n = n.checked_mul(as_integer(k, pool)?)?;
        base = inner;
    }
    let ExprData::Func { name, args } = pool.get(base) else {
        return None;
    };
    if args.len() != 1 {
        return None;
    }
    let u = args[0];
    let (a, _b) = is_linear_in(u, var, pool)?;
    let a_inv = pool.pow(a, pool.integer(-1_i32));
    let neg_one = pool.integer(-1_i32);

    match (name.as_str(), n) {
        // ∫ sec²(u) dx = tan(u)/a
        ("cos", -2) => {
            let tan_u = pool.func("tan", vec![u]);
            Some(pool.mul(vec![a_inv, tan_u]))
        }
        // ∫ csc²(u) dx = −cot(u)/a, written as −cos(u)/(a·sin(u)).
        ("sin", -2) => {
            let cos_u = pool.func("cos", vec![u]);
            let sin_inv = pool.pow(pool.func("sin", vec![u]), neg_one);
            Some(pool.mul(vec![neg_one, a_inv, cos_u, sin_inv]))
        }
        // ∫ tan²(u) dx = tan(u)/a − x
        ("tan", 2) => {
            let tan_u = pool.func("tan", vec![u]);
            let first = pool.mul(vec![a_inv, tan_u]);
            let neg_x = pool.mul(vec![neg_one, var]);
            Some(pool.add(vec![first, neg_x]))
        }
        // ∫ cot²(u) dx = −cot(u)/a − x, written with cos/sin: continuous
        // wherever the integrand is (the `u = tan x` route leaves an
        // `atan(tan x)` that jumps at the regular points π/2 + kπ).
        ("tan", -2) => {
            let cos_u = pool.func("cos", vec![u]);
            let sin_inv = pool.pow(pool.func("sin", vec![u]), neg_one);
            let first = pool.mul(vec![neg_one, a_inv, cos_u, sin_inv]);
            let neg_x = pool.mul(vec![neg_one, var]);
            Some(pool.add(vec![first, neg_x]))
        }
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Known non-elementary pre-check (Risch Gap 6)
// ---------------------------------------------------------------------------

/// Transcendental functions `f` for which `∫ f(linear)/poly dx` is a classic
/// non-elementary special function (Liouville's theorem):
///   - `exp` → exponential integral `Ei`
///   - `sin` → sine integral `Si`
///   - `cos` → cosine integral `Ci`
///   - `sinh` → hyperbolic sine integral `Shi`
///   - `cosh` → hyperbolic cosine integral `Chi`
pub(crate) fn special_integral_name(func: &str) -> Option<&'static str> {
    match func {
        "exp" => Some("Ei"),
        "sin" => Some("Si"),
        "cos" => Some("Ci"),
        "sinh" => Some("Shi"),
        "cosh" => Some("Chi"),
        _ => None,
    }
}

/// Return `true` if `exp` is a negative integer literal.
fn is_negative_integer(exp: ExprId, pool: &ExprPool) -> bool {
    as_integer(exp, pool).is_some_and(|n| n < 0)
}

/// Return `true` if `expr` is a polynomial in `var` (integer powers only).
fn is_polynomial_in(expr: ExprId, var: ExprId, pool: &ExprPool) -> bool {
    if expr == var || is_free_of(expr, var, pool) {
        return true;
    }
    match pool.get(expr) {
        ExprData::Add(args) | ExprData::Mul(args) => {
            args.iter().all(|&a| is_polynomial_in(a, var, pool))
        }
        ExprData::Pow { base, exp } => {
            is_polynomial_in(base, var, pool) && as_integer(exp, pool).is_some_and(|n| n >= 0)
        }
        _ => false,
    }
}

/// Return `true` if `base` is a non-constant polynomial in `var` that can appear
/// as a denominator in a known non-elementary form.  Dividing a special
/// transcendental `f(linear)` by *any* non-constant polynomial yields an
/// Ei/Si/Ci/Shi/Chi-family integral, so this is a sound `NonElementary`
/// certificate (Liouville's theorem), not a guess.
fn is_simple_denominator_base(base: ExprId, var: ExprId, pool: &ExprPool) -> bool {
    !is_free_of(base, var, pool) && is_polynomial_in(base, var, pool)
}

/// Structural pre-check certifying that `expr` is a provably non-elementary
/// integrand of one of the classic special-function families.  Returns a
/// human-readable description (used in the `NonElementary` message) on a match.
///
/// Recognised forms (with `g`, `D` linear and non-constant in `var`, and every
/// other factor free of `var`):
///   - `c · f(g) · D^(-n)` with `f ∈ {exp, sin, cos, sinh, cosh}` → `Ei/Si/Ci/Shi/Chi`
///   - `c · log(g)^(-n)` → logarithmic integral `li`
///
/// These are non-elementary by Liouville's theorem (Bronstein 2005, §1.2).  The
/// matcher is intentionally narrow: the *only* `var`-dependent factors allowed
/// are the transcendental numerator and the polynomial denominator, so it never
/// fires on cancelling cases such as `x²·sin(x)/x = x·sin(x)` (elementary).
fn known_nonelementary(expr: ExprId, var: ExprId, pool: &ExprPool) -> Option<String> {
    // A single `log(g)^(-n)` factor (not wrapped in a Mul) is the bare `li` case.
    if let Some((msg, _)) = match_log_denominator(expr, var, pool) {
        return Some(msg);
    }

    let args = match pool.get(expr) {
        ExprData::Mul(args) => args,
        _ => return None,
    };

    let mut special: Option<String> = None; // f(g) with f a special transcendental
    let mut has_poly_denom = false; // a D^(-n) factor
    let mut poly_denoms: Vec<ExprId> = Vec::new(); // the D^n of each D^(-n) factor
    let mut log_denom: Option<(String, ExprId)> = None; // a log(h)^(-n) factor (li), with h

    for &a in &args {
        // Constant factor — always allowed.
        if is_free_of(a, var, pool) {
            continue;
        }

        // Transcendental numerator f(g), f special, g linear non-constant.
        if let ExprData::Func { ref name, ref args } = pool.get(a) {
            if args.len() == 1
                && special_integral_name(name).is_some()
                && is_linear_in(args[0], var, pool).is_some()
            {
                if special.is_some() {
                    return None; // two interacting specials — out of scope
                }
                special = Some(crate::kernel::render_unicode(a, pool));
                continue;
            }
        }

        // Denominator factor D^(-n).
        if let ExprData::Pow { base, exp } = pool.get(a) {
            if is_negative_integer(exp, pool) {
                if let Some(msg) = match_log_denominator(a, var, pool) {
                    if log_denom.is_some() {
                        return None;
                    }
                    log_denom = Some(msg);
                    continue;
                }
                if is_simple_denominator_base(base, var, pool) {
                    has_poly_denom = true;
                    if let Some(n) = as_integer(exp, pool) {
                        poly_denoms.push(pool.pow(base, pool.integer(-n as i32)));
                    }
                    continue;
                }
            }
        }

        // Any other factor involving `var` breaks the recognised shape.
        return None;
    }

    if let (Some(f), true) = (&special, has_poly_denom) {
        return Some(format!(
            "{f} divided by a polynomial gives a special-function integral \
             (Ei/Si/Ci/Shi/Chi), which is not elementary (Liouville's theorem)"
        ));
    }

    if let Some((msg, h)) = log_denom {
        // Soundness guard.  `c · Q(x)^(-1) · log(h)^(-n)` is **elementary**
        // exactly when `Q` is a constant multiple of `h`: then the integrand is
        // `c'·(h'/h)·log(h)^(-n)` (h linear ⇒ h' constant), whose antiderivative
        // is `c'·log(log h)` for n = 1 and `c'·log(h)^(1-n)/(1-n)` for n ≥ 2.
        // `try_log_derivative` normally catches those first, but it only sees
        // the shapes it can normalise — `∫ -1/(x·log(x)²) dx = 1/log x` used to
        // slip past it and get certified `li` here.  Never certify that family.
        if !poly_denoms.is_empty() {
            let q = if poly_denoms.len() == 1 {
                poly_denoms[0]
            } else {
                pool.mul(poly_denoms.clone())
            };
            let ratio = simplify(pool.mul(vec![q, pool.pow(h, pool.integer(-1_i32))]), pool).value;
            if is_free_of(ratio, var, pool) {
                return None; // Q = λ·h ⇒ elementary, not li
            }
        }
        return Some(msg);
    }

    None
}

/// Match a `log(linear)^(-n)` factor (`1/log` family → logarithmic integral `li`).
///
/// Returns the diagnostic together with the log's argument `h`, which the caller
/// needs in order to rule out the *elementary* `h'/h · log(h)^(-n)` family.
fn match_log_denominator(expr: ExprId, var: ExprId, pool: &ExprPool) -> Option<(String, ExprId)> {
    let ExprData::Pow { base, exp } = pool.get(expr) else {
        return None;
    };
    if !is_negative_integer(exp, pool) {
        return None;
    }
    let ExprData::Func { ref name, ref args } = pool.get(base) else {
        return None;
    };
    if name == "log" && args.len() == 1 && is_linear_in(args[0], var, pool).is_some() {
        Some((
            format!(
                "the reason is the factor 1/{}: this is an integral of logarithmic-integral \
                 (li) type, which is not elementary (Liouville's theorem)",
                crate::kernel::render_unicode(base, pool)
            ),
            args[0],
        ))
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// Core integration (no simplification yet)
// ---------------------------------------------------------------------------

/// Crate-internal entry to the rule-based integrator (no algebraic dispatch).
/// Used by the algebraic engine to integrate the rational part A(x).
pub(crate) fn integrate_raw(
    ctx: &mut IntegrateCtx,
    expr: ExprId,
    var: ExprId,
    pool: &ExprPool,
    log: &mut DerivationLog,
) -> Result<ExprId, IntegrationError> {
    // Cooperative checkpoint. This is the rule engine's dispatcher: it recurses
    // per summand (sum rule) and per non-constant factor (constant-multiple
    // rule), and several of the route helpers it tries below — the Weierstrass
    // half-angle substitution in particular — run a whole nested `integrate`.
    // Without a check here the only checkpoints on the elementary route were the
    // two at depth 0, so `∫ f₁ + … + f₈` of eight hard rational terms could not
    // be stopped between terms at all.
    crate::budget::check()?;

    // Fast-path: ∫ c * x * exp(x) dx = c * exp(x) * (x - 1)
    if let Some(result) = try_x_times_func(expr, var, pool, log) {
        return Ok(result);
    }

    // Inverse-trigonometric integration by parts:
    //   ∫ rest(x)·f(x) dx with f ∈ {atan, asin, acos} and arg == var.
    // Handles both the bare case (∫ atan(x) dx) and the product case
    // (∫ x·atan(x) dx). Soundness-gated inside the helper.
    if let Some(result) = try_inverse_trig_ibp(ctx, expr, var, pool, log) {
        return Ok(result);
    }

    // Polynomial × trig product via repeated integration by parts:
    //   ∫ p(x)·sin(a·x+b) dx, ∫ p(x)·cos(a·x+b) dx  (p polynomial, linear arg).
    // Soundness-gated inside the helper.
    if let Some(result) = try_poly_trig_ibp(expr, var, pool, log) {
        return Ok(result);
    }

    // Exponential × trig product via the cyclic IBP closed form:
    //   ∫ exp(a·x+c)·sin(b·x+d) dx, ∫ exp(a·x+c)·cos(b·x+d) dx.
    // Soundness-gated inside the helper.
    if let Some(result) = try_exp_trig_ibp(expr, var, pool, log) {
        return Ok(result);
    }

    // Powers and products of sin/cos (and the small 1/cos², 1/sin², tan² family):
    //   ∫ sin^m(a·x+b)·cos^n(c·x+d) dx via Fourier linearization + termwise
    //   integration, ∫ 1/cos² = tan, ∫ 1/sin² = −cot, ∫ tan² = tan − x.
    // Soundness-gated inside the helper; does not recurse into integrate_raw.
    if let Some(result) = try_trig_power_product(expr, var, pool, log) {
        return Ok(result);
    }

    // Negative integer powers of sin/cos (i.e. ∫ secⁿ / ∫ cscⁿ), which arrive as
    // reciprocal-power expressions because sec/csc desugar at parse time:
    //   ∫ 1/cos = log((1+sin)/cos), ∫ 1/sin = log((1−cos)/sin), ∫ sec² = tan,
    //   ∫ csc² = −cot, and ∫ secⁿ / ∫ cscⁿ (n ≥ 3) via the reduction formula.
    // Recognizes both the flattened `cos(x)^(-n)` and the nested `(cos(x)^(-1))^m`
    // shapes. Soundness-gated inside the helper.
    if let Some(result) = try_reciprocal_trig_power(expr, var, pool, log) {
        return Ok(result);
    }

    // Rational functions of sin/cos/tan (single frequency, argument `var`) via
    // the Weierstrass half-angle substitution t = tan(x/2).  Placed AFTER the
    // dedicated trig fast-paths so it only catches genuinely rational-in-trig
    // integrands they decline (e.g. 1/(2+cos x), 1/(1+sin x)); the nicer closed
    // forms for ∫sin², ∫sec², ∫sin(2x)cos(x) are preserved.  Soundness-gated in
    // the helper.
    if let Some(result) = try_weierstrass_rational_trig(ctx, expr, var, pool, log)? {
        return Ok(result);
    }
    // What half-angle declines, `t = tan x` may still close when the integrand
    // is invariant under `x ↦ x + π` (`1/(1 + sin²x)`).
    if let Some(result) = try_bioche_tan_rational_trig(ctx, expr, var, pool, log)? {
        return Ok(result);
    }
    // And `u = cos x` / `u = sin x` when the integrand is odd under `x ↦ −x`
    // / `x ↦ π − x` (`sin x/(1 + sin²x)`): the substituted integrand has no
    // doubled degree and no tangent poles, so the answer is continuous.
    if let Some(result) = try_bioche_sincos_rational_trig(ctx, expr, var, pool, log)? {
        return Ok(result);
    }

    // Snapshot node type without holding the lock during recursive calls.
    enum Node {
        IsVar,
        Constant,
        Add(Vec<ExprId>),
        Mul(Vec<ExprId>),
        Pow { base: ExprId, exp: ExprId },
        Func { name: String, arg: ExprId },
        Unknown,
    }

    let node = pool.with(expr, |data| match data {
        ExprData::Symbol { .. } if expr == var => Node::IsVar,
        ExprData::Symbol { .. }
        | ExprData::Integer(_)
        | ExprData::Rational(_)
        | ExprData::Float(_) => Node::Constant,
        ExprData::Add(args) => Node::Add(args.clone()),
        ExprData::Mul(args) => Node::Mul(args.clone()),
        ExprData::Pow { base, exp } => Node::Pow {
            base: *base,
            exp: *exp,
        },
        ExprData::Func { name, args } if args.len() == 1 => Node::Func {
            name: name.clone(),
            arg: args[0],
        },
        _ => Node::Unknown,
    });

    match node {
        // ∫ x dx = x²/2
        Node::IsVar => {
            let two = pool.integer(2_i32);
            let inv_two = pool.pow(two, pool.integer(-1_i32));
            let result = pool.mul(vec![pool.pow(var, two), inv_two]);
            log.push(RewriteStep::simple("int_power_rule", expr, result));
            Ok(result)
        }

        // ∫ c dx = c*x  (c free of var)
        Node::Constant => {
            let result = pool.mul(vec![expr, var]);
            log.push(RewriteStep::simple("int_constant_rule", expr, result));
            Ok(result)
        }

        // Sum rule: ∫(f + g + …) = ∫f + ∫g + …
        Node::Add(args) => {
            let mut int_args = Vec::with_capacity(args.len());
            for a in &args {
                let ia = integrate_raw(ctx, *a, var, pool, log)?;
                int_args.push(ia);
            }
            let result = pool.add(int_args);
            log.push(RewriteStep::simple("int_sum_rule", expr, result));
            Ok(result)
        }

        // Constant-multiple / power rule for Mul
        Node::Mul(args) => {
            // Partition args into constants (free of var) and non-constants
            let (consts, non_consts): (Vec<ExprId>, Vec<ExprId>) =
                args.iter().partition(|&&a| is_free_of(a, var, pool));

            if non_consts.is_empty() {
                // All factors are constants — treat whole expression as constant
                let result = pool.mul(vec![expr, var]);
                log.push(RewriteStep::simple("int_constant_rule", expr, result));
                return Ok(result);
            }

            // Build the non-constant part
            let inner = match non_consts.len() {
                1 => non_consts[0],
                _ => pool.mul(non_consts.clone()),
            };

            // Build the constant factor
            let const_factor = match consts.len() {
                0 => None,
                1 => Some(consts[0]),
                _ => Some(pool.mul(consts.clone())),
            };

            // Guard against self-recursion: if no constant factor was split off,
            // `inner` is the same product we started with, and recursing would loop
            // forever (this previously crashed the process with a stack overflow on
            // inputs like `sin(x)/x` or `exp(x)/x`).  Bail out cleanly instead.
            if inner == expr {
                return Err(IntegrationError::NotImplemented(format!(
                    "∫ {} — irreducible product of var-dependent factors",
                    pool.display(expr)
                )));
            }

            // Integrate the non-constant part
            let int_inner = integrate_raw(ctx, inner, var, pool, log)?;

            let result = match const_factor {
                None => int_inner,
                Some(c) => {
                    let r = pool.mul(vec![c, int_inner]);
                    log.push(RewriteStep::simple("int_constant_multiple_rule", expr, r));
                    r
                }
            };
            Ok(result)
        }

        // Power rule: ∫ f^n dx
        Node::Pow { base, exp } => {
            // Check if exponent is a constant integer
            let n_opt = as_integer(exp, pool);

            if let Some(n) = n_opt {
                if base == var {
                    if n == -1 {
                        // ∫ x^(-1) dx = ln(x)
                        let result = pool.func("log", vec![var]);
                        log.push(RewriteStep::simple("log_rule", expr, result));
                        return Ok(result);
                    }
                    // ∫ x^n dx = x^(n+1) / (n+1)
                    let np1 = pool.integer(n + 1);
                    let inv_np1 = pool.pow(np1, pool.integer(-1_i32));
                    let result = pool.mul(vec![pool.pow(var, np1), inv_np1]);
                    log.push(RewriteStep::simple("int_power_rule", expr, result));
                    return Ok(result);
                }

                // ∫ 1/(a*x + b) dx = log(a*x + b) / a
                if n == -1 {
                    if let Some((a, _b)) = is_linear_in(base, var, pool) {
                        let log_base = pool.func("log", vec![base]);
                        let a_inv = pool.pow(a, pool.integer(-1_i32));
                        let result = pool.mul(vec![a_inv, log_base]);
                        log.push(RewriteStep::simple("int_linear_inv", expr, result));
                        return Ok(result);
                    }
                }

                // base is free of var: ∫ c^n dx = c^n * x
                if is_free_of(base, var, pool) {
                    let result = pool.mul(vec![expr, var]);
                    log.push(RewriteStep::simple("int_constant_rule", expr, result));
                    return Ok(result);
                }
            }

            Err(IntegrationError::NotImplemented(
                "∫ (expr)^(exp) where base or exp is non-trivial".to_string(),
            ))
        }

        // Named single-argument functions
        Node::Func { name, arg } => {
            if arg != var {
                // Only handle f(x) directly; chain rule is out of scope
                if is_free_of(arg, var, pool) {
                    // ∫ f(c) dx = f(c) * x
                    let result = pool.mul(vec![expr, var]);
                    log.push(RewriteStep::simple("int_constant_rule", expr, result));
                    return Ok(result);
                }
                // ∫ exp(a*x + b) dx = exp(a*x + b) / a
                if name == "exp" {
                    if let Some((a, _b)) = is_linear_in(arg, var, pool) {
                        let exp_expr = pool.func("exp", vec![arg]);
                        let a_inv = pool.pow(a, pool.integer(-1_i32));
                        let result = pool.mul(vec![a_inv, exp_expr]);
                        log.push(RewriteStep::simple("int_exp_linear", expr, result));
                        return Ok(result);
                    }
                }
                // The *rule engine* has no chain rule, which is all this
                // message may claim.  It is a decline, and `integrate` carries
                // on to Risch–Norman, the special-function emitter and general
                // integration by parts — the last of which takes `u = f(g(x))`,
                // `dv = dx` and closes Charlwood #12, #47, #48, #49 and #50 from
                // exactly here.  The wording used to say "chain rule not
                // implemented" full stop, which read as a verdict on the
                // integral rather than on this rule table, and sent a reader of
                // the log to the wrong subsystem.
                return Err(IntegrationError::NotImplemented(format!(
                    "∫ {name}(non-trivial arg) — no rule-engine chain rule; \
                     later tiers declined too"
                )));
            }
            match name.as_str() {
                // ∫ sin(x) dx = -cos(x)
                "sin" => {
                    let neg_one = pool.integer(-1_i32);
                    let result = pool.mul(vec![neg_one, pool.func("cos", vec![var])]);
                    log.push(RewriteStep::simple("int_sin", expr, result));
                    Ok(result)
                }
                // ∫ cos(x) dx = sin(x)
                "cos" => {
                    let result = pool.func("sin", vec![var]);
                    log.push(RewriteStep::simple("int_cos", expr, result));
                    Ok(result)
                }
                // ∫ exp(x) dx = exp(x)
                "exp" => {
                    let result = pool.func("exp", vec![var]);
                    log.push(RewriteStep::simple("int_exp", expr, result));
                    Ok(result)
                }
                // ∫ log(x) dx = x*log(x) - x  (integration by parts)
                "log" => {
                    let log_x = pool.func("log", vec![var]);
                    let x_log_x = pool.mul(vec![var, log_x]);
                    let neg_x = pool.mul(vec![pool.integer(-1_i32), var]);
                    let result = pool.add(vec![x_log_x, neg_x]);
                    log.push(RewriteStep::simple("int_log", expr, result));
                    Ok(result)
                }
                "sqrt" => Err(IntegrationError::NotImplemented(
                    "∫ sqrt(x) — not in the supported Risch subset".to_string(),
                )),
                other => Err(IntegrationError::NotImplemented(format!("∫ {other}(x)"))),
            }
        }

        Node::Unknown => Err(IntegrationError::NotImplemented(
            "unsupported expression node".to_string(),
        )),
    }
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Symbolically integrate `expr` with respect to `var`.
///
/// Returns the antiderivative (without the constant of integration) after
/// applying the rule-based simplifier.  The derivation log records every
/// rule applied.
///
/// # Routing
///
/// Each frame tries the routes of the crate-private `ROUTES` table in this
/// order (the list is checked against the table by a test; the order is
/// semantic, see the table's docs).  An answer, a `NonElementary` proof or a
/// budget trip ends the frame; a decline falls through, except from a route
/// that owns the integrand (marked *owner*).  Routes marked *caller* run only
/// on the caller's integrand, not on the sub-problems the other routes
/// integrate recursively.  If every route declines, the error is the first
/// engine diagnostic recorded (algebraic / Risch tower / rule engine).
///
/// 1. `exp_log_normal` — integrate the `exp(c·log u) = u^c`, `log(exp u) = u`
///    normal form instead.
/// 2. `piecewise` (*owner*) — `Piecewise`/`abs`/`min`/`max`: split and glue.
/// 3. `undefined_function` (*owner*) — undefined functions: exact derivatives.
/// 4. `elliptic_legendre` — `∫ (A + B·sin²u)^{∓1/2}` as `EllipticF`/`EllipticE`.
/// 5. `cot_reflection` — `R(cot u)` under a radical, reflected to `tan`.
/// 6. `algebraic` — Trager/Risch algebraic engine (no exp/log generator).
/// 7. `risch_tower` — transcendental Risch over exp/log towers.
/// 8. `algebraic_after_tower` — the algebraic engine on a mixed integrand the
///    tower declined (answers only).
/// 9. `log_derivative` — `∫ (h'/h)·log(h)^n`.
/// 10. `special_nonelementary` — Ei/Si/Ci/Shi/Chi/li shapes: emit or certify.
/// 11. `rule_engine` — rule table, Rothstein–Trager, u-substitution.
/// 12. `risch_norman` — parallel Risch.
/// 13. `special_functions` — table of named special-function antiderivatives.
/// 14. `exp_rational` — rational function of one exponential.
/// 15. `by_parts` — general integration by parts.
/// 16. `rationalize_cofactor` — rationalise a radical cofactor, then termwise.
/// 17. `hyperbolic_as_exp` — hyperbolic functions rewritten into exponentials.
/// 18. `trig_single_angle` — commensurable angles reduced to one.
/// 19. `prenormalise` (*caller*) — expand/merge, termwise closed forms.
/// 20. `radical_pair` (*caller*) — `s = √(αx+β₁) + √(αx+β₂)`.
/// 21. `sine_substitution` (*caller*) — `s = sin θ` for radicals of `sin θ`.
/// 22. `special_composite` — special functions of a composite argument.
///
/// Every answer a route returns has been checked against the integrand: by
/// the route's own gate (`verify_antiderivative_status` or an exact
/// derivative), or — for the rule table, whose rules are differentiation
/// identities — by construction.
///
/// # Supported operations (rule-based)
///
/// | Input              | Result                      | Rule                    |
/// |--------------------|-----------------------------|-------------------------|
/// | `c` (constant)     | `c·x`                       | `constant_rule`         |
/// | `x^n` (n≠-1)      | `x^(n+1)/(n+1)`             | `power_rule`            |
/// | `x^(-1)`           | `ln(x)`                     | `log_rule`              |
/// | `f + g`            | `∫f + ∫g`                   | `sum_rule`              |
/// | `c · f`            | `c · ∫f`                    | `constant_multiple_rule`|
/// | `sin(x)`           | `-cos(x)`                   | `int_sin`               |
/// | `cos(x)`           | `sin(x)`                    | `int_cos`               |
/// | `exp(x)`           | `exp(x)`                    | `int_exp`               |
/// | `exp(a*x + b)`     | `exp(a*x+b) / a`            | `int_exp_linear`        |
/// | `log(x)`           | `x*log(x) - x`              | `int_log`               |
/// | `x * exp(x)`       | `exp(x)*(x-1)`              | `int_x_exp`             |
/// | `1/(a*x + b)`      | `log(a*x+b) / a`            | `int_linear_inv`        |
/// | `atan(x)`          | `x*atan(x) - ½log(1+x²)`   | `int_inverse_trig_ibp`  |
/// | `asin(x)`          | `x*asin(x) + √(1-x²)`      | `int_inverse_trig_ibp`  |
/// | `acos(x)`          | `x*acos(x) - √(1-x²)`      | `int_inverse_trig_ibp`  |
/// | `asinh(x)`         | `x*asinh(x) - √(x²+1)`     | `int_inverse_trig_ibp`  |
/// | `acosh(x)`         | `x*acosh(x) - √(x²-1)`     | `int_inverse_trig_ibp`  |
/// | `atanh(x)`         | `x*atanh(x) + ½log(1-x²)`  | `int_inverse_trig_ibp`  |
/// | `rest(x)*atan(x)`  | IBP: `P*atan - ∫P·f'`      | `int_inverse_trig_ibp`  |
/// | `p(x)*sin(a·x+b)`  | repeated IBP (tabular)      | `int_poly_trig_ibp`     |
/// | `p(x)*cos(a·x+b)`  | repeated IBP (tabular)      | `int_poly_trig_ibp`     |
/// | `exp(a·x)*sin(b·x)`| cyclic IBP closed form      | `int_exp_trig_ibp`      |
/// | `exp(a·x)*cos(b·x)`| cyclic IBP closed form      | `int_exp_trig_ibp`      |
///
/// # Transcendental Risch (Risch engine)
///
/// | Input                      | Result                      | Condition              |
/// |----------------------------|-----------------------------|------------------------|
/// | `exp(g)`, deg(g) ≥ 2      | `v·exp(g)` (if elementary)  | Risch DE solvable      |
/// | `exp(g)`, deg(g) ≥ 2      | `NonElementary`             | Risch DE unsolvable    |
/// | `p(x)·exp(a·x+b)`, deg≥1  | polynomial · exp            | RDE / undetermined coeff. (`x·exp(x)` itself stays in the rule-based `int_x_exp` table) |
/// | `log(h)^n`, n ≥ 2         | polynomial in log           | IBP reduction          |
/// | `p(x)·log(h)`              | polynomial · log            | IBP reduction          |
///
/// # Verification
///
/// For all supported inputs, `diff(integrate(f, x), x)` should simplify to
/// `f` (modulo simplification of the constant rule).  The property tests in
/// this module verify this on random polynomials.
///
/// That includes the **complex branch**: where the integrand is not real — the
/// principal `√(tan³x)` for `tan x < 0` — the answer must still differentiate
/// back to it. The route-level gates only sample where the integrand is real,
/// so the outermost call checks the rest (the crate-private `branch_check`
/// module) and
/// declines an answer that is right on one half of the line and off by a sign
/// on the other.
pub fn integrate(
    expr: ExprId,
    var: ExprId,
    pool: &ExprPool,
) -> Result<DerivedExpr<ExprId>, IntegrationError> {
    integrate_with_options(IntegrateOptions::default(), expr, var, pool)
}

/// [`integrate`] with caller-chosen [`IntegrateOptions`].
pub(crate) fn integrate_with_options(
    options: IntegrateOptions,
    expr: ExprId,
    var: ExprId,
    pool: &ExprPool,
) -> Result<DerivedExpr<ExprId>, IntegrationError> {
    integrate_in(
        &mut IntegrateCtx::new(options),
        Role::Caller,
        expr,
        var,
        pool,
    )
}

/// [`integrate`] keeping principal-branch logarithms (`log x`, not `log|x|`),
/// for a caller whose antiderivative feeds an expression with a free constant
/// that absorbs the difference — `dsolve`'s `exp(∫p dx)` is `x`, not `|x|`, for
/// `p = 1/x`, and `C·x` is the same family as `C·|x|`.
pub(crate) fn integrate_principal_logs(
    expr: ExprId,
    var: ExprId,
    pool: &ExprPool,
) -> Result<DerivedExpr<ExprId>, IntegrationError> {
    let options = IntegrateOptions {
        principal_logs: true,
        ..IntegrateOptions::default()
    };
    integrate_with_options(options, expr, var, pool)
}

/// [`integrate`] of a sub-problem a route invented, on the route's context.
pub(crate) fn integrate_sub(
    ctx: &mut IntegrateCtx,
    expr: ExprId,
    var: ExprId,
    pool: &ExprPool,
) -> Result<DerivedExpr<ExprId>, IntegrationError> {
    integrate_in(ctx, Role::Sub, expr, var, pool)
}

/// One frame of the integrator: [`integrate_dispatch`], then — in the frame
/// whose answer the caller receives — the certificate wording, the complex
/// branch check, real-valued logarithms and the step correction.
pub(crate) fn integrate_in(
    ctx: &mut IntegrateCtx,
    role: Role,
    expr: ExprId,
    var: ExprId,
    pool: &ExprPool,
) -> Result<DerivedExpr<ExprId>, IntegrationError> {
    let _memos = (!ctx.has_frame()).then(|| MemoScope::enter(pool));
    ctx.frame(role, |ctx| {
        let outermost = ctx.is_outermost();
        let result = match integrate_dispatch(ctx, expr, var, pool) {
            Ok(r) => r,
            // A certificate is a claim about the *caller's* integrand, so it
            // names that integrand: the engines that prove non-elementarity
            // describe the obstruction they found, often on a sub-integrand or
            // coefficient (`1/log(x)` for `∫ sin(x)/log(x) dx`).
            Err(IntegrationError::NonElementary(msg)) if outermost => {
                return Err(IntegrationError::NonElementary(format!(
                    "∫ {} d{} — {msg}",
                    crate::kernel::render_unicode(expr, pool),
                    crate::kernel::render_unicode(var, pool),
                )));
            }
            Err(e) => return Err(e),
        };
        if outermost {
            finish_caller_answer(ctx, result, expr, var, pool)
        } else {
            Ok(result)
        }
    })
}

/// The post-processing of the answer the caller receives.
fn finish_caller_answer(
    ctx: &IntegrateCtx,
    mut result: DerivedExpr<ExprId>,
    expr: ExprId,
    var: ExprId,
    pool: &ExprPool,
) -> Result<DerivedExpr<ExprId>, IntegrationError> {
    if let Some(at) = super::branch_check::complex_branch_mismatch(result.value, expr, var, pool) {
        return Err(IntegrationError::NotImplemented(format!(
            "the antiderivative found, {}, differentiates back to the integrand where the \
             integrand is real but not on its complex (principal) branch — it disagrees at \
             {} = {at} — so it is wrong by a branch on part of the line; declining rather \
             than returning it",
            pool.display(result.value),
            pool.display(var),
        )));
    }
    // Real-valued logarithms, whichever route produced the answer: a `log(a)`
    // with `a < 0` somewhere on the integrand's real domain is an
    // antiderivative there only up to an imaginary constant, so it becomes
    // `log(−a)`, `log|a|` or `½·log(a²)` (see `real_log`, which checks the
    // rewrite against the answer just verified).
    if !ctx.options.principal_logs {
        if let Some(real) = super::real_log::realify_answer(result.value, expr, var, pool) {
            let mut log = DerivationLog::new();
            log.push(RewriteStep::simple(
                super::real_log::REAL_LOG_RULE,
                result.value,
                real,
            ));
            result = DerivedExpr::with_log(real, result.log.merge(log));
        }
    }
    // A substitution antiderivative (`t = tan(x/2)`, `t = tan x`, …) can jump
    // by a constant where the substituted tangent has a pole although the
    // integrand is regular there. Cancel those jumps exactly, so the answer is
    // an antiderivative on every interval where the integrand is continuous
    // rather than only between consecutive poles.
    if !ctx.options.raw_antiderivative {
        if let Some(fixed) =
            super::continuity::periodic_step_correction(result.value, expr, var, pool)
        {
            let mut log = DerivationLog::new();
            log.push(RewriteStep::simple(
                super::continuity::STEP_CORRECTION_RULE,
                result.value,
                fixed,
            ));
            result = DerivedExpr::with_log(fixed, result.log.merge(log));
        }
    }
    Ok(result)
}

/// The memos of one outermost call: the gate's verdicts and the [`simplify`]
/// and `cancel` memos (see `SimplifyMemoScope`, `CancelMemoScope`).  Each is
/// installed only when no enclosing call owns one already.
struct MemoScope {
    gate_owner: bool,
    _memos: (
        crate::simplify::engine::SimplifyMemoScope,
        crate::poly::cancel::CancelMemoScope,
    ),
}

impl MemoScope {
    fn enter(pool: &ExprPool) -> Self {
        let gate_owner = GATE_MEMO.with(|m| {
            let mut m = m.borrow_mut();
            if m.is_some() {
                return false;
            }
            *m = Some((pool_key(pool), HashMap::new()));
            true
        });
        MemoScope {
            gate_owner,
            _memos: (
                crate::simplify::engine::SimplifyMemoScope::enter(pool),
                crate::poly::cancel::CancelMemoScope::enter(pool),
            ),
        }
    }
}

impl Drop for MemoScope {
    fn drop(&mut self) {
        if self.gate_owner {
            GATE_MEMO.with(|m| *m.borrow_mut() = None);
        }
    }
}

// ---------------------------------------------------------------------------
// Dispatch: the route table
// ---------------------------------------------------------------------------

/// When a route is tried, and what its decline means.
#[derive(Clone, Copy)]
pub(crate) enum Scope {
    /// In every frame; a decline falls through to the next route.
    Any,
    /// Only in a frame that integrates the caller's integrand (or an exact
    /// rewrite of it): these passes start several full integrations of their
    /// own, so they run once per caller rather than once per sub-integral, and
    /// a residual they close can steer by-parts off the split that gives the
    /// principal-branch answer (`∫dx/(√x·√(1+x))`).
    CallerOnly,
    /// Only when the predicate holds, and then the route's verdict is final:
    /// the integrand is outside every other route's input language.
    Owner(fn(ExprId, ExprId, &ExprPool) -> bool),
}

/// One route of [`integrate_dispatch`].
pub(crate) struct Route {
    /// Stable name: the order of [`ROUTES`] is pinned by these, and
    /// `integrate`'s docs list them.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) name: &'static str,
    pub(crate) scope: Scope,
    pub(crate) run: fn(&mut IntegrateCtx, &mut Dispatch<'_>) -> RouteOutcome<DerivedExpr<ExprId>>,
}

/// The integrand of one [`integrate_dispatch`] frame and what the routes have
/// learned about it so far.
pub(crate) struct Dispatch<'p> {
    expr: ExprId,
    var: ExprId,
    pool: &'p ExprPool,
    /// `(has_algebraic, has_transcendental, algebraic_applies)`, computed by
    /// the first route that needs them (see [`Dispatch::facts`]).
    facts: Option<(bool, bool, bool)>,
    /// Scope of the tower Risch-DE work bound (audit C5), opened with the
    /// facts and held for the rest of the frame.
    _rde_work: Option<super::risch::tower_field::RdeWorkFrame>,
    /// The first decline worth reporting if every route declines: the Risch /
    /// algebraic engines' own diagnostic ("coefficient … is not a polynomial
    /// …") says far more than the rule engine's generic one.
    declined: Option<String>,
}

impl Dispatch<'_> {
    fn facts(&mut self) -> (bool, bool, bool) {
        if let Some(f) = self.facts {
            return f;
        }
        let (expr, var, pool) = (self.expr, self.var, self.pool);
        self._rde_work = Some(super::risch::tower_field::RdeWorkFrame::enter());
        let has_algebraic = super::algebraic::contains_algebraic_subterm(expr, pool)
            || super::algebraic::contains_algebraic_func_of_var(expr, var, pool);
        let has_transcendental = super::risch::contains_risch_form(expr, var, pool);
        // An inverse-trig factor (atan/asin/…·√…) is outside the pure-algebraic
        // engine's scope — it rejects such `B(x)·√(quadratic)` integrands — so
        // those fall through to the rule engine and u-substitution.
        let algebraic_applies = has_algebraic && !contains_inverse_trig(expr, pool);
        let f = (has_algebraic, has_transcendental, algebraic_applies);
        self.facts = Some(f);
        f
    }

    fn record(&mut self, msg: String) {
        if self.declined.is_none() {
            self.declined = Some(msg);
        }
    }

    fn derived(&self, rule: &'static str, value: ExprId) -> DerivedExpr<ExprId> {
        let mut log = DerivationLog::new();
        log.push(RewriteStep::simple(rule, self.expr, value));
        DerivedExpr::with_log(value, log)
    }

    /// `value` simplified, logged under `rule`.
    fn simplified(&self, rule: &'static str, value: ExprId) -> DerivedExpr<ExprId> {
        let s = simplify(value, self.pool);
        let mut log = DerivationLog::new();
        log.push(RewriteStep::simple(rule, self.expr, s.value));
        DerivedExpr::with_log(s.value, log.merge(s.log))
    }
}

/// The routes of one integrator frame, **in order**.  The order is semantic
/// (pinned by `route_order_is_pinned`):
///
/// * Exact rewrites and the routes that own an input language come first.
/// * Then the decision procedures, ordered by **verification strength**, not
///   cost: rules / Rothstein–Trager / the Risch tower prove their answers;
///   Risch–Norman verifies exactly; special-function emission is gate-verified;
///   integration by parts may verify only numerically.  A route that can only
///   sample must not pre-empt one that proves (`∫` would return the weaker
///   answer), and Risch–Norman in front would add milliseconds to every
///   integral for no coverage.  Everything after `rule_engine` runs only on
///   the decline path.
/// * The heuristic rewrites last, so every integral the routes above solve
///   keeps its answer and its cost.
///
/// A route's `Solved`, `Impossible` and `Stopped` end the frame; a `Declined`
/// falls through (unless the route owns the integrand).  A `NonElementary`
/// verdict is never overturned by a later route: the routes that can prove one
/// first offer the integrand to the special-function emitter
/// ([`emit_or_keep`]), which answers the strictly weaker question "can it be
/// named".
pub(crate) const ROUTES: &[Route] = &[
    Route {
        name: "exp_log_normal",
        scope: Scope::Any,
        run: route_exp_log_normal,
    },
    Route {
        name: "piecewise",
        scope: Scope::Owner(super::piecewise::owns),
        run: route_piecewise,
    },
    Route {
        name: "undefined_function",
        scope: Scope::Owner(super::derivative::owns),
        run: route_undefined_function,
    },
    Route {
        name: "elliptic_legendre",
        scope: Scope::Any,
        run: route_elliptic_legendre,
    },
    Route {
        name: "cot_reflection",
        scope: Scope::Any,
        run: route_cot_reflection,
    },
    Route {
        name: "algebraic",
        scope: Scope::Any,
        run: route_algebraic,
    },
    Route {
        name: "risch_tower",
        scope: Scope::Any,
        run: route_risch_tower,
    },
    Route {
        name: "algebraic_after_tower",
        scope: Scope::Any,
        run: route_algebraic_after_tower,
    },
    Route {
        name: "log_derivative",
        scope: Scope::Any,
        run: route_log_derivative,
    },
    Route {
        name: "special_nonelementary",
        scope: Scope::Any,
        run: route_special_nonelementary,
    },
    Route {
        name: "rule_engine",
        scope: Scope::Any,
        run: route_rule_engine,
    },
    Route {
        name: "risch_norman",
        scope: Scope::Any,
        run: route_risch_norman,
    },
    Route {
        name: "special_functions",
        scope: Scope::Any,
        run: route_special_functions,
    },
    Route {
        name: "exp_rational",
        scope: Scope::Any,
        run: route_exp_rational,
    },
    Route {
        name: "by_parts",
        scope: Scope::Any,
        run: route_by_parts,
    },
    Route {
        name: "rationalize_cofactor",
        scope: Scope::Any,
        run: route_rationalize_cofactor,
    },
    Route {
        name: "hyperbolic_as_exp",
        scope: Scope::Any,
        run: route_hyperbolic_as_exp,
    },
    Route {
        name: "trig_single_angle",
        scope: Scope::Any,
        run: route_trig_single_angle,
    },
    Route {
        name: "prenormalise",
        scope: Scope::CallerOnly,
        run: route_prenormalise,
    },
    Route {
        name: "radical_pair",
        scope: Scope::CallerOnly,
        run: route_radical_pair,
    },
    Route {
        name: "sine_substitution",
        scope: Scope::CallerOnly,
        run: route_sine_substitution,
    },
    Route {
        name: "special_composite",
        scope: Scope::Any,
        run: route_special_composite,
    },
];

/// One frame of the integrator: try [`ROUTES`] in order.
fn integrate_dispatch(
    ctx: &mut IntegrateCtx,
    expr: ExprId,
    var: ExprId,
    pool: &ExprPool,
) -> Result<DerivedExpr<ExprId>, IntegrationError> {
    let mut d = Dispatch {
        expr,
        var,
        pool,
        facts: None,
        _rde_work: None,
        declined: None,
    };
    for route in ROUTES {
        let owner = match route.scope {
            Scope::Any => false,
            Scope::CallerOnly if !ctx.is_caller_like() => continue,
            Scope::CallerOnly => false,
            Scope::Owner(owns) if !owns(expr, var, pool) => continue,
            Scope::Owner(_) => true,
        };
        // Cooperative checkpoint ahead of every route, so a fan-out loop over
        // many candidates can bound wall-clock / step cost or request
        // cancellation between routes (see `crate::budget`).
        crate::budget::check()?;
        match (route.run)(ctx, &mut d) {
            RouteOutcome::Declined(msg) if owner => {
                return Err(IntegrationError::NotImplemented(msg))
            }
            RouteOutcome::Declined(_) => {}
            done => return done.into_result(),
        }
    }
    // A trip inside a route that could only decline must not leave as
    // `E-INT-001` — "no method here found an antiderivative" is a
    // mathematical statement the budget did not license.
    crate::budget::check()?;
    Err(IntegrationError::NotImplemented(d.declined.unwrap_or_else(
        || "no integration route applies".to_string(),
    )))
}

/// `exp(c·log u) = u^c` and `log(exp u) = u` are algebraic dependencies the
/// Risch tower must not see as fresh transcendental monomials — that is how
/// `∫ dy/exp(log y)` was certified non-elementary (its answer is `log y`).
/// Rewrite them first (exact identities; see `exp_log_normal`) and integrate
/// the normal form, gated against the caller's integrand.  The rewrite is an
/// identity, so a certificate for the normal form is a certificate for `expr`.
fn route_exp_log_normal(
    ctx: &mut IntegrateCtx,
    d: &mut Dispatch<'_>,
) -> RouteOutcome<DerivedExpr<ExprId>> {
    let (expr, var, pool) = (d.expr, d.var, d.pool);
    let normal = super::exp_log_normal::normalize_exp_log(expr, pool);
    if normal == expr {
        return RouteOutcome::Declined("already in exp/log normal form".into());
    }
    match integrate_in(ctx, Role::Rewrite, normal, var, pool).into() {
        // The parametric gate: the normal form may have been closed with free
        // parameters (`1/(k² + m²)`), which the `var`-only grid cannot bind.
        RouteOutcome::Solved(r)
            if verify_antiderivative_status_parametric(r.value, expr, var, pool).is_some() =>
        {
            let mut log = DerivationLog::new();
            log.push(RewriteStep::simple("exp_log_normalisation", expr, normal));
            RouteOutcome::Solved(DerivedExpr::with_log(r.value, log.merge(r.log)))
        }
        RouteOutcome::Solved(_) => {
            RouteOutcome::Declined("the normal form's antiderivative did not verify".into())
        }
        other => other,
    }
}

/// `Piecewise` / `abs` / `min` / `max` integrands: split at the roots of the
/// conditions, integrate each smooth piece, glue continuously.
fn route_piecewise(
    ctx: &mut IntegrateCtx,
    d: &mut Dispatch<'_>,
) -> RouteOutcome<DerivedExpr<ExprId>> {
    super::piecewise::integrate_piecewise(ctx, d.expr, d.var, d.pool).into()
}

/// Undefined functions and their `Derivative` nodes: only exact derivatives
/// (chain-rule reversal, polynomial-by-parts) integrate.
fn route_undefined_function(
    ctx: &mut IntegrateCtx,
    d: &mut Dispatch<'_>,
) -> RouteOutcome<DerivedExpr<ExprId>> {
    super::derivative::integrate_undefined(ctx, d.expr, d.var, d.pool).into()
}

/// Exact Legendre forms `∫ (A + B·sin²u)^{∓1/2} dx = A^{∓1/2}·F/E(u | −B/A)/u′`
/// (and the `cos²`, `cos u`, `sin u` variants), ahead of the algebraic engine,
/// whose `t = tan x` substitution reaches the same integrands only through an
/// `f64` elliptic reduction.  These forms are definitions, verified by the
/// exact derivative rule of `EllipticF`/`EllipticE`.
fn route_elliptic_legendre(
    _: &mut IntegrateCtx,
    d: &mut Dispatch<'_>,
) -> RouteOutcome<DerivedExpr<ExprId>> {
    let f = super::elliptic_trig::try_elliptic_trig(d.expr, d.var, d.pool);
    RouteOutcome::from_option(
        f.map(|f| d.derived("elliptic_legendre_form", f)),
        "not a Legendre form",
    )
}

/// `∫ R(cot u)` through a radical: reflect to `tan` before the algebraic
/// engine sees `(tan(u)^{-1})^{p/q}` and loses its branch.
fn route_cot_reflection(
    ctx: &mut IntegrateCtx,
    d: &mut Dispatch<'_>,
) -> RouteOutcome<DerivedExpr<ExprId>> {
    try_cot_reflection(ctx, d.expr, d.var, d.pool).into()
}

/// A Risch engine's verdict: answers and stops end the frame; a certificate is
/// first offered to the special-function emitter; a decline is remembered as
/// the diagnostic of last resort.
fn engine_verdict(
    ctx: &mut IntegrateCtx,
    d: &mut Dispatch<'_>,
    r: Result<DerivedExpr<ExprId>, IntegrationError>,
) -> RouteOutcome<DerivedExpr<ExprId>> {
    match RouteOutcome::from(r) {
        RouteOutcome::Declined(msg) => {
            d.record(msg.clone());
            RouteOutcome::Declined(msg)
        }
        RouteOutcome::Impossible(msg) => emit_or_keep(
            ctx,
            IntegrationError::NonElementary(msg),
            d.expr,
            d.var,
            d.pool,
        )
        .into(),
        other => other,
    }
}

/// Trager / Risch algebraic engine, for integrands with an algebraic generator
/// and no transcendental (exp/log) one.  For *mixed* integrands the Risch tower
/// handles the transcendental level and delegates base-field integrals back.
fn route_algebraic(
    ctx: &mut IntegrateCtx,
    d: &mut Dispatch<'_>,
) -> RouteOutcome<DerivedExpr<ExprId>> {
    let (_, has_transcendental, algebraic_applies) = d.facts();
    if !algebraic_applies || has_transcendental {
        return RouteOutcome::Declined("not a purely algebraic integrand".into());
    }
    let r = super::algebraic::integrate_algebraic_in(ctx, d.expr, d.var, d.pool);
    engine_verdict(ctx, d, r)
}

/// Transcendental Risch: exp/log towers, including mixed algebraic-over-
/// transcendental integrands.
fn route_risch_tower(
    ctx: &mut IntegrateCtx,
    d: &mut Dispatch<'_>,
) -> RouteOutcome<DerivedExpr<ExprId>> {
    let (_, has_transcendental, _) = d.facts();
    if !has_transcendental {
        return RouteOutcome::Declined("no exp/log generator".into());
    }
    let r = super::risch::integrate_risch_in(ctx, d.expr, d.var, d.pool);
    engine_verdict(ctx, d, r)
}

/// The algebraic engine again when the tower declined a mixed integrand: its
/// generator substitution reduces `∫eˣ·√(1+e⁴ˣ) dx` in one step (`exp′ = exp`).
/// Only an answer is accepted — the algebraic engine's `NonElementary`
/// reasoning presumes a purely algebraic integrand, so a routing change must
/// not be able to create a certificate here.
fn route_algebraic_after_tower(
    ctx: &mut IntegrateCtx,
    d: &mut Dispatch<'_>,
) -> RouteOutcome<DerivedExpr<ExprId>> {
    let (_, has_transcendental, algebraic_applies) = d.facts();
    if !(has_transcendental && algebraic_applies && d.declined.is_some()) {
        return RouteOutcome::Declined("not a mixed integrand the tower declined".into());
    }
    match super::algebraic::integrate_algebraic_in(ctx, d.expr, d.var, d.pool).into() {
        RouteOutcome::Impossible(msg) => RouteOutcome::Declined(msg),
        other => other,
    }
}

/// `∫ (h'/h)·log(h)^n dx` (single-generator log case, `∫ 1/(x·log x) dx =
/// log(log x)`).  Ahead of the `li` recogniser, which would otherwise
/// mis-certify `∫ 1/(x·log x) dx`; it fires only on an exact `h'/h` match.
fn route_log_derivative(
    _: &mut IntegrateCtx,
    d: &mut Dispatch<'_>,
) -> RouteOutcome<DerivedExpr<ExprId>> {
    match try_log_derivative(d.expr, d.var, d.pool) {
        Some(f) => RouteOutcome::Solved(d.simplified("log_derivative_rule", f)),
        None => RouteOutcome::Declined("not (h'/h)·log(h)^n".into()),
    }
}

/// The classic special-function integrands (Ei/Si/Ci/Shi/Chi/li): offered to
/// the emitter first, and certified non-elementary (Liouville) only when it
/// declines.  The certificate does not claim "not expressible over the
/// registered basis either": `∫sin(x)/x² dx` is non-elementary but
/// `−sin(x)/x + Ci(x)`.
fn route_special_nonelementary(
    ctx: &mut IntegrateCtx,
    d: &mut Dispatch<'_>,
) -> RouteOutcome<DerivedExpr<ExprId>> {
    match known_nonelementary(d.expr, d.var, d.pool) {
        Some(reason) => emit_or_keep(
            ctx,
            IntegrationError::NonElementary(reason),
            d.expr,
            d.var,
            d.pool,
        )
        .into(),
        None => RouteOutcome::Declined("not a classic special-function shape".into()),
    }
}

/// The rule engine, then Rothstein–Trager, then derivative-divides
/// u-substitution ([`integrate_inner`]).
fn route_rule_engine(
    ctx: &mut IntegrateCtx,
    d: &mut Dispatch<'_>,
) -> RouteOutcome<DerivedExpr<ExprId>> {
    match integrate_inner(ctx, d.expr, d.var, d.pool, 0).into() {
        RouteOutcome::Declined(msg) => {
            d.record(msg.clone());
            RouteOutcome::Declined(msg)
        }
        RouteOutcome::Impossible(msg) => emit_or_keep(
            ctx,
            IntegrationError::NonElementary(msg),
            d.expr,
            d.var,
            d.pool,
        )
        .into(),
        other => other,
    }
}

/// Risch–Norman (parallel Risch).  Measured: 3.7× the tower's median on the
/// cases both solve, and 0.01 ms to reject an out-of-ring integrand
/// structurally, so it sits behind the tower with no dispatch guard.  It
/// verifies its answers exactly and has no path to `NonElementary`.
fn route_risch_norman(
    _: &mut IntegrateCtx,
    d: &mut Dispatch<'_>,
) -> RouteOutcome<DerivedExpr<ExprId>> {
    match super::norman::integrate_parallel_risch(d.expr, d.var, d.pool) {
        super::norman::ParallelRischOutcome::Solved { antiderivative, .. } => {
            RouteOutcome::Solved(d.simplified("risch_norman", antiderivative))
        }
        _ => RouteOutcome::nothing("Risch–Norman declined"),
    }
}

/// Named special functions (`∫exp(−x²)`, `∫sin(x²)`, `∫log x/(1+x)`): shapes
/// with no elementary antiderivative, so this cannot pre-empt an elementary
/// answer; every emission is gate-verified.
fn route_special_functions(
    _: &mut IntegrateCtx,
    d: &mut Dispatch<'_>,
) -> RouteOutcome<DerivedExpr<ExprId>> {
    let r = super::special::try_special_derived(d.expr, d.var, d.pool);
    RouteOutcome::from_option(r, "no special-function table entry")
}

/// A rational function of one exponential (after rewriting hyperbolic
/// functions and `bˣ`): decided by the rational integrator in `u = e^{g·x}`,
/// before by-parts can reach a roundabout form of the same answer.
fn route_exp_rational(
    ctx: &mut IntegrateCtx,
    d: &mut Dispatch<'_>,
) -> RouteOutcome<DerivedExpr<ExprId>> {
    let stage = super::exp_subst::ExpStage::Rational;
    super::exp_subst::try_exp_substitution(ctx, d.expr, d.var, d.pool, stage).into()
}

/// General integration by parts.  Late for soundness rather than cost: its
/// gate accepts numeric agreement as well as an exact identity, so ahead of
/// the routes above a `SampledOnly` answer could displace a `Proven` one.
fn route_by_parts(
    ctx: &mut IntegrateCtx,
    d: &mut Dispatch<'_>,
) -> RouteOutcome<DerivedExpr<ExprId>> {
    let mut bp = DerivationLog::new();
    match super::by_parts::try_by_parts_in(ctx, d.expr, d.var, d.pool, &mut bp) {
        Some(f) => {
            let s = simplify(f, d.pool);
            RouteOutcome::Solved(DerivedExpr::with_log(s.value, bp.merge(s.log)))
        }
        None => RouteOutcome::nothing("no by-parts split closed the integral"),
    }
}

/// Rationalise a radical denominator in the algebraic cofactor
/// (`asin(x)/(1+√(1−x²))`), then integrate termwise; re-verified against the
/// integrand, not re-entrant.
fn route_rationalize_cofactor(
    ctx: &mut IntegrateCtx,
    d: &mut Dispatch<'_>,
) -> RouteOutcome<DerivedExpr<ExprId>> {
    let r = super::algebraic::try_rationalized_cofactor(ctx, d.expr, d.var, d.pool);
    RouteOutcome::from_option(r, "no radical cofactor to rationalise")
}

/// Hyperbolic functions rewritten into exponentials, handed to the full
/// integrator (the Risch tower sees plain exponentials).
fn route_hyperbolic_as_exp(
    ctx: &mut IntegrateCtx,
    d: &mut Dispatch<'_>,
) -> RouteOutcome<DerivedExpr<ExprId>> {
    let stage = super::exp_subst::ExpStage::Rewrite;
    super::exp_subst::try_exp_substitution(ctx, d.expr, d.var, d.pool, stage).into()
}

/// Rational trig at several commensurable angles, or with only monomial
/// denominators: one angle, then the full integrator.
fn route_trig_single_angle(
    ctx: &mut IntegrateCtx,
    d: &mut Dispatch<'_>,
) -> RouteOutcome<DerivedExpr<ExprId>> {
    super::trig_angle::try_trig_angle_reduction(ctx, d.expr, d.var, d.pool).into()
}

/// Pre-normalisation + parametric closed forms: expand powers of sums, merge
/// `exp(a)·exp(b)`, combine powers of a common base, then integrate termwise
/// with closed forms that take symbolic parameters (`x^n·e^{αx}·sin(ωx)`,
/// `1/(ax²+bx+c)` with its discriminant's sign as a side condition).  Checked
/// against the integrand and its complex branch (see `super::prenorm`).
fn route_prenormalise(
    ctx: &mut IntegrateCtx,
    d: &mut Dispatch<'_>,
) -> RouteOutcome<DerivedExpr<ExprId>> {
    super::prenorm::try_prenormalised(ctx, d.expr, d.var, d.pool).into()
}

/// Two square roots of linear radicands, rationalised together by
/// `s = √(αx+β₁) + √(αx+β₂)` (`∫asin(√x − √(x+1))`).
fn route_radical_pair(
    ctx: &mut IntegrateCtx,
    d: &mut Dispatch<'_>,
) -> RouteOutcome<DerivedExpr<ExprId>> {
    let r = super::radical_pair::try_radical_pair(ctx, d.expr, d.var, d.pool);
    RouteOutcome::from_option(r, "not a pair of linear radicals")
}

/// A radical function of one `sin θ` (or `cos θ`) alone: `s = sin θ` with the
/// sign of `cos θ` kept explicitly.
fn route_sine_substitution(
    ctx: &mut IntegrateCtx,
    d: &mut Dispatch<'_>,
) -> RouteOutcome<DerivedExpr<ExprId>> {
    let r = super::sine_subst::try_sine_substitution(ctx, d.expr, d.var, d.pool);
    RouteOutcome::from_option(r, "not a radical function of sin θ")
}

/// Special functions of a non-trivial argument (`Ei(x/(x²+2))`, `Si(eˣ)`) and
/// derivative-divides substitutions closed by the full integrator.
fn route_special_composite(
    ctx: &mut IntegrateCtx,
    d: &mut Dispatch<'_>,
) -> RouteOutcome<DerivedExpr<ExprId>> {
    let r = super::special::try_special_composite_derived(ctx, d.expr, d.var, d.pool);
    RouteOutcome::from_option(r, "no composite special-function candidate")
}

/// Offer a `NonElementary` verdict to the special-function emitter before it
/// reaches the caller.
///
/// **This function is the reason the emission is reachable at all.** Every
/// exponential-family target — `∫eˣ/x`, `∫exp(−x²)` — is decided by the Risch
/// tower, which returns `NonElementary` and *short-circuits*: `NonElementary`
/// is a verdict, so the router (correctly) refuses to let any downstream
/// heuristic overturn it, and the emitter downstream never ran. The verdict is
/// true and stays true; what was missing is that "no elementary antiderivative
/// exists" and "no antiderivative can be named" are different statements, and
/// only the first is what the tower proved.
///
/// So this does not *overturn* anything. It answers a strictly weaker question
/// than the verdict settled, and it may only do so by exhibiting an `F` with
/// `d/dx F = f` — gate-verified in [`super::special`] before it gets here. A
/// decline leaves the verdict exactly as it was, in wording and in strength.
///
/// Non-`NonElementary` errors pass through untouched, and a budget trip
/// short-circuits ahead of the emitter rather than through it: the emitter
/// declines when the budget is spent, and a decline here would be
/// indistinguishable from "no closed form".
fn emit_or_keep(
    ctx: &mut IntegrateCtx,
    err: IntegrationError,
    expr: ExprId,
    var: ExprId,
    pool: &ExprPool,
) -> Result<DerivedExpr<ExprId>, IntegrationError> {
    if !matches!(err, IntegrationError::NonElementary(_)) {
        return Err(err);
    }
    crate::budget::check()?;
    if let Some(result) = super::special::try_special_derived(expr, var, pool) {
        return Ok(result);
    }
    // The emitters also end their budget checks with `.ok()?`, so re-check
    // before handing back the verdict: a trip must not be delivered as a
    // mathematical answer of any kind, certificate included.
    crate::budget::check()?;
    if let Some(result) = super::special::try_special_composite_derived(ctx, expr, var, pool) {
        return Ok(result);
    }
    crate::budget::check()?;
    Err(err)
}

/// [`integrate`], with the answer split into the two shapes of success.
///
/// `planning/risch.md` §4.3 asks for a three-valued answer so that "Alkahest
/// returned `erf`" and "Alkahest returned `x²/2`" stop being the same event.
/// This is that split, as an **additive** entry point: [`IntegrationError`] is
/// an exhaustive public enum and growing a variant on it would be a major
/// semver break, so the classification lives on the `Ok` side — where it
/// belongs, since both variants are answers and both are gate-verified.
///
/// The third value, [`IntegrationError::NonElementary`], is unchanged in
/// wording and in strength.  See [`crate::integrate::special`]'s module docs
/// for why it was **not** re-read as the stronger "and not expressible over the
/// registered basis either" claim: nothing in this codebase decides that, so
/// asserting it would manufacture a new false certificate rather than a
/// stronger true one.
///
/// ```
/// use alkahest_cas::kernel::{Domain, ExprPool};
/// use alkahest_cas::integrate::{integrate_classified, IntegrationAnswer};
///
/// let pool = ExprPool::new();
/// let x = pool.symbol("x", Domain::Real);
/// // ∫ x dx = x²/2 — elementary.
/// assert!(matches!(
///     integrate_classified(x, x, &pool),
///     Ok(IntegrationAnswer::Elementary(_))
/// ));
/// ```
pub fn integrate_classified(
    expr: ExprId,
    var: ExprId,
    pool: &ExprPool,
) -> Result<super::special::IntegrationAnswer, IntegrationError> {
    integrate(expr, var, pool).map(|d| super::special::classify(d, pool))
}

/// Internal entry point that runs the full elementary pipeline — rule engine,
/// then the rational-function fallback, then the non-linear u-substitution
/// fallback — threading a recursion `depth` so u-substitution can recurse on the
/// reduced integrand without risking unbounded recursion.
///
/// `depth == 0` is the top-level call from [`integrate`]; u-substitution
/// increments it for the inner integral and only recurses while
/// `depth < U_SUBST_MAX_DEPTH`.
fn integrate_inner(
    ctx: &mut IntegrateCtx,
    expr: ExprId,
    var: ExprId,
    pool: &ExprPool,
    depth: u32,
) -> Result<DerivedExpr<ExprId>, IntegrationError> {
    // Cooperative budget checkpoint at the recursion boundary: u-substitution
    // re-enters `integrate_inner` (see `try_u_substitution` below), so this
    // one call site also bounds the recursive fallback chain, not just the
    // initial call. See `crate::budget` — P1 search plumbing item 4.
    crate::budget::check()?;

    let mut log = DerivationLog::new();
    match integrate_raw(ctx, expr, var, pool, &mut log) {
        Ok(raw) => {
            let simplified = simplify(raw, pool);
            let final_log = log.merge(simplified.log);
            Ok(DerivedExpr::with_log(simplified.value, final_log))
        }
        // A budget trip travels *as* a `NotImplemented` (see `IntegrationError`'s
        // carrier note), so it has to be split off ahead of the decline arm —
        // otherwise the fallbacks below read "the caller wants out" as "the rule
        // engine declined" and carry on spending the time the caller just asked
        // to stop spending.
        Err(e) if e.is_budget() => Err(e),
        Err(IntegrationError::NotImplemented(msg)) => {
            // Risch Gap 3: rational-function integration via Rothstein–Trager.
            // Tried as a fallback so simple cases keep their existing rules.
            //
            // **Gated, like every other route here.**  Rothstein–Trager is a
            // decision procedure and its answers are believed correct, but
            // "the algorithm is correct so its output must be" is the shape of
            // every false certificate this codebase has had to remove: it reads
            // a *method's* soundness as a claim about a *result* that was never
            // checked.  This was the one route in `integrate` whose answer
            // reached the caller with no check at all.
            //
            // The gate can only say something about an answer it can evaluate,
            // and the answers this route produces for algebraic residues are
            // `RootSum`s — which is why `crate::eval`'s `root_sum` module had to
            // land with this gate rather than after it.  Without it, adding the
            // gate would have deleted the entire degree-≥3 residue capability
            // instead of checking it.
            if let Some(result) = super::risch::rational_integrate::try_integrate_rational_with(
                ctx.root_sum,
                expr,
                var,
                pool,
            ) {
                let simplified = simplify(result, pool);
                if verify_antiderivative(simplified.value, expr, var, pool) {
                    let mut rlog = DerivationLog::new();
                    rlog.push(RewriteStep::simple(
                        "rothstein_trager",
                        expr,
                        simplified.value,
                    ));
                    let final_log = rlog.merge(simplified.log);
                    return Ok(DerivedExpr::with_log(simplified.value, final_log));
                }
                // Falling through, not erroring: an unverifiable candidate is a
                // failure of *this* route, so the remaining fallbacks still get
                // their turn and the final verdict stays the honest
                // `NotImplemented` the rule engine already produced.  It is
                // never upgraded to `NonElementary` — nothing here decides that.
            }
            // `try_integrate_rational` returns a bare `None` both for "not a
            // rational function" and for "the budget tripped part-way" — it is
            // public API and cannot grow a `Result` without a major semver break.
            // Asking here is what turns the second into an honest `E-BUDGET-*`
            // instead of letting it fall through as a mathematical decline.
            crate::budget::check()?;
            // Non-linear substitution (derivative-divides heuristic):
            // ∫ f(g(x))·g'(x) dx = ∫ f(u) du with u = g(x).  Tried only after
            // the rules and the rational path have declined, so anything they
            // already solve is untouched.  The result is soundness-gated: it is
            // returned only when its derivative matches the integrand, so a
            // wrong antiderivative is never produced (a clean decline falls
            // through to the existing error).
            if let Some(result) = try_u_substitution(ctx, expr, var, pool, depth)? {
                let simplified = simplify(result, pool);
                let mut rlog = DerivationLog::new();
                rlog.push(RewriteStep::simple(
                    "u_substitution",
                    expr,
                    simplified.value,
                ));
                let final_log = rlog.merge(simplified.log);
                return Ok(DerivedExpr::with_log(simplified.value, final_log));
            }
            Err(IntegrationError::NotImplemented(msg))
        }
        Err(other) => Err(other),
    }
}

/// Definite integral `∫_lower^upper f dx` via the fundamental theorem of
/// calculus: `F(upper) − F(lower)` where `F = ∫ f dx`.
///
/// This is the elementary FTC wrapper: it computes an antiderivative with
/// [`integrate`], substitutes the bounds, and simplifies the difference.  It
/// handles only the case where the antiderivative exists and is finite at both
/// bounds.
///
/// It deliberately does **not** evaluate improper integrals or take the
/// residue-theorem route.  Where the integrand is a rational function, a pole on
/// `[lower, upper]` is *detected* and reported as an error rather than being
/// pushed through the FTC difference, which would yield a finite-looking but
/// wrong value (`∫_{-1}^{1} x^{-2} dx` would otherwise "evaluate" to `-2`, while
/// the integral diverges).  Non-polynomial denominators (`1/sin(x)`) are not
/// analysed and still fall through unchecked.
///
/// # Errors
///
/// Returns the same errors as [`integrate`]: [`IntegrationError::NonElementary`]
/// when no elementary antiderivative exists, or
/// [`IntegrationError::NotImplemented`] when the integrand is outside the
/// supported subset — including when a detected pole makes the integral
/// improper.
pub fn integrate_definite(
    expr: ExprId,
    var: ExprId,
    lower: ExprId,
    upper: ExprId,
    pool: &ExprPool,
) -> Result<DerivedExpr<ExprId>, IntegrationError> {
    integrate_definite_in(&mut IntegrateCtx::detached(), expr, var, lower, upper, pool)
}

/// [`integrate_definite`] on a route's context.
pub(crate) fn integrate_definite_in(
    ctx: &mut IntegrateCtx,
    expr: ExprId,
    var: ExprId,
    lower: ExprId,
    upper: ExprId,
    pool: &ExprPool,
) -> Result<DerivedExpr<ExprId>, IntegrationError> {
    // A pole of the integrand strictly inside (or at an endpoint of) the
    // interval makes the integral improper: `F` is discontinuous there, so the
    // FTC difference `F(b) - F(a)` is not the integral and is often a clean,
    // plausible, wrong number (`∫_{-1}^{1} x^{-2} dx` "=" `-1 - 1` = `-2`,
    // while the integral diverges). Detect that before substituting, so the
    // caller gets an error instead of a fabricated value.
    // Normalise the bounds first: a caller-supplied bound may be an unreduced
    // expression (the Python binding lifts a scalar as `var·0 + n`), and every
    // check below reasons about the bound's *value*.
    let lower = simplify(lower, pool).value;
    let upper = simplify(upper, pool).value;

    // `Piecewise` / `abs` / `min` / `max` integrand: cut `[lower, upper]` at the
    // breakpoints and integrate each smooth piece.
    if let Some(r) = super::piecewise::try_definite(ctx, expr, var, lower, upper, pool) {
        return r;
    }

    if let Some(r) = super::derivative::try_definite(ctx, expr, var, lower, upper, pool) {
        return r;
    }

    // `∫₀^∞ Σ cᵢ·x^{pᵢ}·e^{−aᵢx} dx = Σ cᵢ·Γ(pᵢ+1)/aᵢ^{pᵢ+1}` — the Gamma
    // family, termwise, when every `aᵢ > 0` and `pᵢ > −1` is established.
    // Ahead of the FTC because `x^{−1/2}·e^{−x/2}` (the chi-square
    // normaliser) has no elementary antiderivative, and because a sum of
    // decays is exactly the case whose limit at `∞` the limit engine could
    // not take as a whole. A missing sign declines here, and the FTC route
    // below then reports which assumption it needed.
    if is_zero(lower, pool) && upper == pool.pos_infinity() {
        if let Some(r) = super::prenorm::try_gamma_family(expr, var, pool) {
            return Ok(r);
        }
    }

    // An even rational integrand over a half-line: half the residue value.
    if (is_zero(lower, pool) && upper == pool.pos_infinity())
        || (is_negative_infinity(lower, pool) && is_zero(upper, pool))
    {
        if let Some(value) = even_rational_half_line(expr, var, pool) {
            let mut log = DerivationLog::new();
            log.push(RewriteStep::simple(
                "residue_theorem_even_half_line",
                expr,
                value,
            ));
            return Ok(DerivedExpr::with_log(value, log));
        }
    }

    // F11: Beta-family integrals (`∫₀¹ xᵃ(1−x)ᵇ`, `∫₀^∞ xᵖ/(c+dx)ʳ`,
    // `∫₀^{π/2} sinᵖ cosᑫ`), incomplete-gamma integrals from a nonzero bound
    // and Feynman-parameter integrals of `log Q` / `Q^{−n}` for a quadratic
    // `Q`. See [`super::beta_family`] and [`super::feynman`].
    if let Some(r) = super::beta_family::try_definite(expr, var, lower, upper, pool) {
        return r;
    }

    // `∫_a^b R(x)/√P(x) dx` with `P` a cubic/quartic that splits over ℚ: an
    // exact Legendre reduction.  Ahead of the FTC, whose antiderivative for
    // these comes from the numeric elliptic reduction and is refused as
    // float-lifted.  See [`super::elliptic_exact`].
    if let Some(v) = super::elliptic_exact::try_definite(expr, var, lower, upper, pool) {
        let mut log = DerivationLog::new();
        log.push(RewriteStep::simple("elliptic_legendre_reduction", expr, v));
        return Ok(DerivedExpr::with_log(v, log));
    }

    // Classical non-elementary integrals with known values (Catalan's
    // constant: `∫₀¹ atan(x)/x`, `∫₀¹ log(x)/(1+x²)`, `∫₀^{π/4} log tan x`, …):
    // their antiderivatives (`Ti₂`, Clausen) are not elementary, so the FTC
    // below refuses them. See [`super::classics`].
    if let Some(r) = super::classics::try_definite(ctx, expr, var, lower, upper, pool) {
        return r;
    }

    // `∫_{-∞}^{∞}` of a rational function is not an FTC problem: the
    // antiderivative is a `RootSum` or a sum of logs and arctangents whose
    // limits at `±∞` the limit engine cannot establish. Take the residue
    // theorem instead — it decides convergence exactly and cross-checks every
    // value it emits against a rigorous enclosure. See
    // [`crate::integrate::residue_theorem`].
    if is_negative_infinity(lower, pool) && upper == pool.pos_infinity() {
        use crate::integrate::residue_theorem::{integrate_rational_over_real_line, LineIntegral};
        match integrate_rational_over_real_line(expr, var, pool) {
            LineIntegral::Value { value, enclosure } => {
                // The route only ever returns a value it has already bracketed
                // by a rigorous enclosure of the same integral; the assertion
                // records that contract rather than re-checking it.
                debug_assert!(
                    enclosure.0 <= enclosure.1,
                    "residue route returned an inverted enclosure {enclosure:?}"
                );
                let mut log = DerivationLog::new();
                log.push(RewriteStep::simple("residue_theorem", expr, value));
                return Ok(DerivedExpr::with_log(value, log));
            }
            LineIntegral::Divergent(reason) => {
                return Err(FtcFailure::Divergent(reason).into());
            }
            // Not a rational function, or a shape the residue route does not
            // cover: fall through to the ordinary fundamental-theorem path,
            // which has its own (now strict) guards. Keep the reason: when the
            // FTC path *also* declines, "the residue route did not apply
            // because …" is the more useful half of the answer, and dropping it
            // is how a caller ends up unable to tell an unsupported shape from
            // an unsupported antiderivative.
            LineIntegral::OutOfScope(reason) => {
                // `∫ R(x)·cos(ax) dx`, `∫ R(x)·sin(ax) dx`: Jordan's lemma.
                // Ahead of the FTC, whose antiderivative for these is
                // non-elementary (`∫ cos x/(1+x²) dx` involves `Ci`/`Si` of
                // complex arguments) and was reported as E-INT-004 for an
                // integral whose value is `π/e`.
                use crate::integrate::residue_theorem::integrate_rational_trig_over_real_line;
                if let LineIntegral::Value { value, .. } =
                    integrate_rational_trig_over_real_line(expr, var, pool)
                {
                    let mut log = DerivationLog::new();
                    log.push(RewriteStep::simple("residue_theorem_jordan", expr, value));
                    return Ok(DerivedExpr::with_log(value, log));
                }
                let also = |msg: String| {
                    format!("{msg} (the residue-theorem route did not apply: {reason})")
                };
                return definite_via_ftc(ctx, expr, var, lower, upper, pool).map_err(|e| match e {
                    FtcFailure::DomainHole(msg)
                    | FtcFailure::Other(IntegrationError::NotImplemented(msg)) => {
                        IntegrationError::NotImplemented(also(msg))
                    }
                    other => other.into(),
                });
            }
        }
    }

    definite_via_ftc(ctx, expr, var, lower, upper, pool).map_err(IntegrationError::from)
}

/// Why `F(b) − F(a)` is not the integral: what [`antiderivative_jump_on`] saw.
enum Jump {
    /// `F` is undefined across part of the interval where the integrand is an
    /// ordinary function — often a principal-branch antiderivative whose real
    /// form exists (the definite path's first attempt keeps principal logs).
    DomainHole(String),
    /// `F` jumps inside the interval.
    Discontinuity(String),
}

impl Jump {
    fn failure(self) -> FtcFailure {
        match self {
            Jump::DomainHole(r) => FtcFailure::DomainHole(r),
            Jump::Discontinuity(r) => FtcFailure::Other(IntegrationError::NotImplemented(r)),
        }
    }
}

/// A refusal of the definite path that says nothing more specific.
fn declined(msg: String) -> FtcFailure {
    FtcFailure::Other(IntegrationError::NotImplemented(msg))
}

/// Why the definite path produced no value.
enum FtcFailure {
    /// The antiderivative found has a domain hole on the interval: retried once
    /// with real-valued logarithms (see [`definite_via_ftc`]).
    DomainHole(String),
    /// The integral provably diverges (`E-INT-005`).
    Divergent(String),
    /// The caller's budget ran out.
    Budget(Stop),
    /// Any other refusal or verdict, as the public error.
    Other(IntegrationError),
}

impl From<IntegrationError> for FtcFailure {
    fn from(e: IntegrationError) -> Self {
        match Stop::from_error(&e) {
            Some(stop) => FtcFailure::Budget(stop),
            None => FtcFailure::Other(e),
        }
    }
}

impl From<FtcFailure> for IntegrationError {
    fn from(f: FtcFailure) -> Self {
        match f {
            FtcFailure::DomainHole(r) => IntegrationError::NotImplemented(r),
            FtcFailure::Divergent(r) => IntegrationError::divergent(r),
            FtcFailure::Budget(stop) => stop.into(),
            FtcFailure::Other(e) => e,
        }
    }
}

/// The fundamental-theorem path of [`integrate_definite`]: antiderivative,
/// endpoint values, difference — with the pole, jump and finiteness guards.
///
/// The antiderivative is taken with principal-branch logarithms first (the
/// limit engine reasons about `log(a)` at `±∞`, not about `log|a|`).  Only
/// when that one is refused for a **domain hole** — a `log` of a negative
/// number across the interval, `½·log(x²−1)` for `∫atanh` — is the real-log
/// antiderivative tried, which has no hole there.
///
/// Bounds arrive already simplified.
fn definite_via_ftc(
    ctx: &mut IntegrateCtx,
    expr: ExprId,
    var: ExprId,
    lower: ExprId,
    upper: ExprId,
    pool: &ExprPool,
) -> Result<DerivedExpr<ExprId>, FtcFailure> {
    retry_on_domain_hole(
        ctx,
        |ctx| {
            ctx.scoped(
                |c| c.options.principal_logs = true,
                |ctx| definite_via_ftc_once(ctx, expr, var, lower, upper, pool),
            )
        },
        |ctx| definite_via_ftc_once(ctx, expr, var, lower, upper, pool),
    )
}

/// `first`, and `second` only when `first` was refused for a domain hole.
fn retry_on_domain_hole<T>(
    ctx: &mut IntegrateCtx,
    first: impl FnOnce(&mut IntegrateCtx) -> Result<T, FtcFailure>,
    second: impl FnOnce(&mut IntegrateCtx) -> Result<T, FtcFailure>,
) -> Result<T, FtcFailure> {
    match first(ctx) {
        Err(FtcFailure::DomainHole(msg)) => match second(ctx) {
            Ok(v) => Ok(v),
            // A trip in the second attempt is a trip, not the first attempt's
            // refusal.
            Err(stop @ FtcFailure::Budget(_)) => Err(stop),
            // Otherwise the first attempt's diagnosis explains the refusal.
            Err(_) => Err(FtcFailure::DomainHole(msg)),
        },
        other => other,
    }
}

fn definite_via_ftc_once(
    ctx: &mut IntegrateCtx,
    expr: ExprId,
    var: ExprId,
    lower: ExprId,
    upper: ExprId,
    pool: &ExprPool,
) -> Result<DerivedExpr<ExprId>, FtcFailure> {
    // The pole scans look at the integrand with its `var`-free summands and
    // factors removed: a constant adds no pole, and a *non-real* constant made
    // every check below blind. `∫_{-1}^{2} (1/x + tanh(i)) dx` came back finite
    // — the exact check needs a single quotient and got a sum, and the numeric
    // scans evaluate in `f64` and got `NaN` for `tanh(i)` at every sample.
    let scan = pole_scan_form(expr, var, pool);
    if let Some(reason) = interior_singularity(scan, var, lower, upper, pool) {
        return Err(declined(reason));
    }

    // The exact check above only sees rational integrands.  `1/cos(x)^2` on
    // `[0, 2]` has a pole at `π/2` that no polynomial root isolation can find,
    // and the FTC difference `tan(2) - tan(0) = -2.185…` is a clean, plausible,
    // *negative* number for an integrand that is positive everywhere and whose
    // integral diverges.  Confirm blow-up numerically instead.
    if let Some(reason) = numeric_interior_singularity(scan, var, lower, upper, pool) {
        return Err(declined(reason));
    }

    // Both checks above bind only `var`, so a free *parameter* in the integrand
    // turns each of them off — `interior_singularity` cannot build an integer
    // polynomial from a parametric denominator, and every numeric sample fails
    // with an unbound symbol. The FTC difference was then returned as though it
    // held for all parameter values, when for some of them the integral
    // diverges.
    if let Some(reason) = parametric_interior_singularity(scan, var, lower, upper, pool) {
        return Err(declined(reason));
    }

    // The raw antiderivative: the interval is split at substitution poles
    // below and each piece is evaluated with one-sided limits, which is the
    // exact form of the global step correction `integrate` would otherwise add.
    let antideriv = ctx.scoped(
        |c| c.options.raw_antiderivative = true,
        |ctx| integrate_sub(ctx, expr, var, pool),
    )?;
    let f = antideriv.value;

    // The antiderivative may hold only away from a parameter value the
    // declarations still allow (`a⁻¹·atan(x/a)` needs `a ≠ 0`, and `a` was
    // declared `NonNegative`, or not at all). Where the integral itself is
    // improper at that value, `F(b) − F(a)` is not its value there.
    if let Some(reason) =
        excluded_parameter_divergence(&antideriv.log, expr, var, lower, upper, pool)
    {
        return Err(declined(reason));
    }

    // An antiderivative carrying `f64`-derived constants (`…/2⁵²` rationals,
    // what the numeric elliptic reduction emits when it cannot recognise a
    // closed form) is only *numerically* an antiderivative: its derivative
    // matches the integrand to sampling tolerance, not exactly. The indefinite
    // result says so in its verification status; a definite value has no such
    // channel and would be read as exact. `∫_0^1 dx/√(1 − sin²x/4)` came back
    // 2e-9 away from `F(1 | 1/4)` that way. Refuse instead.
    if let Some(c) = float_lifted_constant(f, expr, pool) {
        return Err(declined(format!(
            "the antiderivative found, {}, carries the floating-point constant {} (a binary \
             fraction lifted from an f64 computation, not an exact value), so F(b) - F(a) \
             would only approximate the integral while presenting itself as exact; declining",
            pool.display(f),
            pool.display(c),
        )));
    }

    // Poles of `tan`/`cot`/`sec`/`csc` *inside* `F` (not the integrand — that
    // was checked above) are where substitution antiderivatives jump: every
    // Weierstrass `∫ dx/(a + b·cos x)` carries a `tan(x/2)`. Where those
    // points can be located exactly, split the interval there and evaluate
    // each piece with one-sided limits — the FTC on each open piece, which is
    // what the integral is.
    let numeric_bounds = (numeric_bound(lower, pool), numeric_bound(upper, pool));
    let splits = match numeric_bounds {
        (Some(a), Some(b)) if a != b => substitution_pole_points(f, var, a.min(b), a.max(b), pool),
        _ => Vec::new(),
    };
    // Side from which each bound is approached from inside the interval.
    let (upper_side, lower_side) = match numeric_bounds {
        (Some(a), Some(b)) if a < b => (Some(Side::Below), Some(Side::Above)),
        (Some(a), Some(b)) if a > b => (Some(Side::Above), Some(Side::Below)),
        _ => (None, None),
    };

    let diff_expr = if splits.is_empty() {
        // The FTC needs `F` continuous on `[lower, upper]`, and none of the checks
        // above look at `F` at all — they look at the integrand. A bounded, smooth,
        // strictly positive integrand can still have an antiderivative that jumps
        // inside the interval, and then `F(b) - F(a)` is not the integral. The
        // Weierstrass substitution manufactures exactly that: every
        // `∫ dx/(a + b·cos x)` picks up a `tan(x/2)`, which jumps at `x = π`.
        let mut branch_correction: Option<ExprId> = None;
        if let Some(jump) = antiderivative_jump(f, expr, var, lower, upper, pool) {
            // Jeffrey's repair: every jump of an `atan` term is a branch
            // crossing of exactly `±π` times its coefficient, so the integral
            // is `F(b) − F(a)` minus the crossings — exact, whatever the
            // crossing points are.
            let (Some(a), Some(b)) = numeric_bounds else {
                return Err(jump.failure());
            };
            let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
            match super::continuity::definite_jump_correction(f, expr, var, lo, hi, pool) {
                Some(c) if a <= b => branch_correction = Some(c),
                Some(c) => branch_correction = Some(pool.mul(vec![pool.integer(-1_i32), c])),
                None => return Err(jump.failure()),
            }
        }
        // `antiderivative_jump` samples `F` where it is real. Where the integrand is
        // *not* real on part of the interval (`cot(x)^{3/2}` past `π/2`) a
        // substitution through a pole of the substituted function leaves `F`
        // continuous on each side and jumping between them, and nothing above
        // looked there.
        if let (Some(a), Some(b)) = numeric_bounds {
            let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
            if let Some(reason) =
                super::branch_check::complex_antiderivative_jump(f, expr, var, lo, hi, pool)
            {
                return Err(declined(reason));
            }
        }

        // F(upper) and F(lower). For a finite bound this is plain substitution; for
        // `±∞` (V2-16's canonical pos_infinity, or its negation) substitution would
        // silently treat `∞` as an ordinary free symbol and fabricate a
        // finite-looking but meaningless expression (e.g. `exp(-k·∞)`). Instead the
        // bound value is the *limit* of `F` as `var → bound`, computed via
        // [`crate::calculus::limit`]. If that limit cannot be determined, the
        // integral errors rather than returning a wrong answer.
        let f_upper = eval_bound(f, var, upper, upper_side, pool)?;
        let f_lower = eval_bound(f, var, lower, lower_side, pool)?;
        let neg_lower = pool.mul(vec![pool.integer(-1_i32), f_lower]);
        match branch_correction {
            None => pool.add(vec![f_upper, neg_lower]),
            Some(c) => {
                let value = simplify(
                    pool.add(vec![
                        f_upper,
                        neg_lower,
                        pool.mul(vec![pool.integer(-1_i32), c]),
                    ]),
                    pool,
                )
                .value;
                let (Some(a), Some(b)) = numeric_bounds else {
                    unreachable!("a correction is only computed for numeric bounds")
                };
                let (lo, hi, oriented) = if a <= b {
                    (a, b, value)
                } else {
                    (b, a, pool.mul(vec![pool.integer(-1_i32), value]))
                };
                if !super::continuity::quadrature_agrees(expr, var, lo, hi, oriented, pool) {
                    return Err(declined(format!(
                        "the antiderivative {} jumps inside [{lo}, {hi}], and the value \
                         corrected for its branch crossings, {}, does not agree with \
                         quadrature of the integrand; declining",
                        pool.display(f),
                        pool.display(value),
                    )));
                }
                value
            }
        }
    } else {
        let (Some(a), Some(b)) = numeric_bounds else {
            unreachable!("splits are only computed for numeric bounds")
        };
        let (lo_e, hi_e, lo, hi) = if a < b {
            (lower, upper, a, b)
        } else {
            (upper, lower, b, a)
        };
        let mut points = vec![(lo_e, lo)];
        points.extend(splits.iter().copied());
        points.push((hi_e, hi));
        let mut terms = Vec::with_capacity(2 * points.len());
        for w in points.windows(2) {
            let ((p_e, p), (q_e, q)) = (w[0], w[1]);
            // Each piece must be free of any *other* discontinuity. Its ends are
            // poles of `F`'s substitution, so keep the scans a hair inside them.
            let nudge = (q - p) * 1e-9;
            let (sp, sq) = (p + nudge, q - nudge);
            let mut piece_correction = None;
            if let Some(jump) = antiderivative_jump_on(f, expr, var, sp, sq, pool) {
                match super::continuity::definite_jump_correction(f, expr, var, sp, sq, pool) {
                    Some(c) => piece_correction = Some(c),
                    None => return Err(jump.failure()),
                }
            }
            if let Some(reason) =
                super::branch_check::complex_antiderivative_jump(f, expr, var, sp, sq, pool)
            {
                return Err(declined(reason));
            }
            let at_q = eval_bound(f, var, q_e, Some(Side::Below), pool)?;
            let at_p = eval_bound(f, var, p_e, Some(Side::Above), pool)?;
            let neg_p = pool.mul(vec![pool.integer(-1_i32), at_p]);
            if let Some(c) = piece_correction {
                let value = simplify(
                    pool.add(vec![at_q, neg_p, pool.mul(vec![pool.integer(-1_i32), c])]),
                    pool,
                )
                .value;
                if !super::continuity::quadrature_agrees(expr, var, p, q, value, pool) {
                    return Err(declined(format!(
                        "the antiderivative {} jumps inside [{p}, {q}], and the value \
                         corrected for its branch crossings does not agree with quadrature \
                         of the integrand; declining",
                        pool.display(f),
                    )));
                }
                terms.push(value);
            } else {
                terms.push(at_q);
                terms.push(neg_p);
            }
        }
        let total = pool.add(terms);
        if a < b {
            total
        } else {
            pool.mul(vec![pool.integer(-1_i32), total])
        }
    };

    let simplified = simplify(diff_expr, pool);

    // Last gate: for numeric bounds the answer is a closed numeric expression,
    // so it must denote a finite real.  `∫_{-1}^{1} x^{-1} dx` reduces to
    // `-log(-1)` and `∫_0^1 x^{-3/2} dx` to `-2 + 2·(0^{1/2})^{-1}`: both look
    // like values but denote nothing real, and both come from applying the FTC
    // where its hypotheses fail.  Refuse rather than hand back an expression
    // the evaluator itself rejects.
    // Two unconditional safety nets, applied whatever the bounds look like.
    //
    // 1. A definite integral's value cannot mention the integration variable.
    //    If it does, some substitution or limit silently failed and what is
    //    about to be returned is not a number at all.
    // 2. It cannot be `±∞` or an unresolved `0^{negative}` pole artifact.
    //    `∫_0^∞ x^{-2} dx` diverges, and used to be *returned* as the
    //    expression `0^{-1}` — a successful result the evaluator itself
    //    rejects. The `non_real_closed_form` gate below could not catch it
    //    because it only ran for two finite bounds.
    if mentions_var(simplified.value, var, pool) {
        return Err(declined(format!(
            "the fundamental-theorem difference F(b) - F(a) = {} still depends on {}, so the \
             endpoint values were not established; declining rather than returning it",
            pool.display(simplified.value),
            pool.display(var),
        )));
    }
    if expr_is_non_finite(simplified.value, pool) {
        return Err(declined(format!(
            "the fundamental-theorem difference F(b) - F(a) = {} is not finite (it contains ∞ \
             or an unresolved pole), so the integral diverges or converges only as a principal \
             value over [{}, {}]",
            pool.display(simplified.value),
            pool.display(lower),
            pool.display(upper),
        )));
    }

    // The reality gate presumes a real integrand. A non-real *constant* part
    // (`∫ (1/x + tanh(i)) dx`) makes a non-real FTC value the right answer;
    // the pole scans above already look past such constants.
    if extended_numeric_bound(lower, pool).is_some()
        && extended_numeric_bound(upper, pool).is_some()
        && !has_non_real_constant_part(expr, var, pool)
    {
        if let Some(reason) = non_real_closed_form(simplified.value, pool) {
            return Err(declined(format!(
                "improper integral: the fundamental-theorem difference F(b) - F(a) = {} {reason}, \
                 so the antiderivative is not real and finite across [{}, {}] and the FTC does \
                 not apply (the integral diverges, or converges only as a principal value)",
                pool.display(simplified.value),
                pool.display(lower),
                pool.display(upper),
            )));
        }
    }

    // The gates above have passed, so this is a final closed value: fold the
    // `0^(1/2)` / `sqrt(0)` an endpoint substitution leaves behind
    // (`∫₀¹ x^(-1/2) dx` printed as `2 + (−2·0^(1/2))`, `∫₀¹ √(1−x²) dx` as
    // `π/4 + ½·sqrt(0)`). The default `simplify` keeps them on purpose; see
    // `simplify::full::fold_zero_radicals`.
    let simplified = match crate::simplify::full::fold_zero_radicals(simplified.value, pool) {
        Some(folded) => DerivedExpr::with_log(folded.value, simplified.log.merge(folded.log)),
        None => simplified,
    };
    // Powers of one base merged (`t·(4πt)^{−1/2}·√(4πt)` → `t`): exact on the
    // principal branch wherever the base is nonzero, and the gates above have
    // already established that the value is finite.
    let merged = simplify(merge_like_powers(simplified.value, pool), pool).value;
    // F11: re-collect exponents for display (`e^{−bt + t(b−a)}` → `e^{−at}`).
    let value = super::beta_family::tidy_exponents(merged, pool);
    let mut log = DerivationLog::new();
    log.push(RewriteStep::simple(
        "fundamental_theorem_of_calculus",
        expr,
        value,
    ));
    let final_log = antideriv.log.merge(log).merge(simplified.log);
    Ok(DerivedExpr::with_log(value, final_log))
}

/// Describe why a *closed* (symbol-free) numeric expression does not denote a
/// finite real, or `None` when it does — or when the question cannot be decided
/// (unbound symbols, functions the evaluator does not implement), in which case
/// the caller must not reject.
fn non_real_closed_form(expr: ExprId, pool: &ExprPool) -> Option<&'static str> {
    use crate::eval::UnsupportedReason;
    match crate::eval::eval_f64(expr, pool, &HashMap::new()) {
        Ok(_) => None,
        Err(e) => match e.reason {
            UnsupportedReason::NonFiniteResult => Some("is not a finite real number"),
            UnsupportedReason::ZeroToNegativePower => {
                Some("contains a division by zero (an unresolved pole)")
            }
            UnsupportedReason::UnsupportedExpression { kind: "branch_cut" } => {
                Some("leaves the real branch of a logarithm or root")
            }
            _ => None,
        },
    }
}

/// Whether some `var`-free summand of `expr`, or `var`-free factor of a
/// summand, is a closed form that [`non_real_closed_form`] reports as not a
/// finite real (a non-real constant such as `tanh(√−1)`).
fn has_non_real_constant_part(expr: ExprId, var: ExprId, pool: &ExprPool) -> bool {
    let simplified = simplify(expr, pool).value;
    let terms = match pool.get(simplified) {
        ExprData::Add(xs) => xs,
        _ => vec![simplified],
    };
    terms.into_iter().any(|t| {
        let parts = match pool.get(t) {
            ExprData::Mul(fs) => fs,
            _ => vec![t],
        };
        parts
            .into_iter()
            .any(|f| !mentions_var(f, var, pool) && non_real_closed_form(f, pool).is_some())
    })
}

/// Number of grid samples used to look for a blow-up of the integrand.
const POLE_SCAN_SAMPLES: usize = 257;
/// Bisection refinements applied to a candidate blow-up.
const POLE_SCAN_REFINEMENTS: usize = 60;
/// The refined magnitude must exceed this before a pole is declared.
///
/// It cannot be much higher. `1/x` reaches only `1e16` before the nearest
/// probe runs out of `f64` resolution, so a threshold of `1e30` — the value
/// this held until 3.8 — is unreachable for every *simple* pole and the scan
/// could only ever see double poles. `∫_1^5 tan x dx` was returned as
/// `0.644` (its Cauchy principal value) for a divergent integral because of it.
const POLE_SCAN_MAGNITUDE: f64 = 1e13;
/// …and must exceed this multiple of the integrand's *typical* magnitude, so an
/// integrand that is merely large everywhere is never mistaken for a pole.
///
/// The baseline is the **median** of the coarse samples, not their maximum.
/// With the maximum, a grid point landing essentially on the pole defeats the
/// test — the "growth" has already happened before refinement starts. That is
/// not a corner case: on `[0, π]` sample 128 of 257 falls within `1e-5` of
/// `π/2`, which is exactly why `∫_0^π tan²x dx` came back as `-π`, a negative
/// number for a non-negative integrand.
const POLE_SCAN_GROWTH: f64 = 1e12;
/// Fraction of the interval width excluded at each end.  Endpoint singularities
/// are a different (and often convergent) story — `∫_0^1 log x dx = -1` is
/// perfectly well defined — and are handled by [`non_real_closed_form`] on the
/// resulting closed form, not here.
const POLE_SCAN_MARGIN: f64 = 1e-3;

/// Numerically confirm a singularity of `integrand` **strictly inside**
/// `(lower, upper)`.
///
/// This complements [`interior_singularity`], which is exact but only sees
/// rational integrands.  Here the integrand is sampled on a grid, the largest
/// magnitude is refined by repeated bracket shrinking, and a pole is reported
/// only when the magnitude both exceeds [`POLE_SCAN_MAGNITUDE`] and has grown by
/// a factor of [`POLE_SCAN_GROWTH`] over the refinement.  No function that is
/// bounded on the interval can pass that test, so a proper integral is never
/// rejected; an integrand the evaluator cannot handle numerically simply falls
/// through with `None`, exactly as before.
// The negated comparisons below (`!(width > 0.0)`, `!(lo_b < hi_b)`, …) are
// deliberate: they are NaN-safe bail-outs.  `!(width > 0.0)` is true when
// `width` is NaN and correctly abandons the scan, whereas clippy's suggested
// `width <= 0.0` is false for NaN and would let a degenerate interval through
// into the sampling loop.  Since this function's whole job is to decide whether
// an integral is safe to evaluate, failing open on NaN is exactly the bug it
// exists to prevent.
fn numeric_interior_singularity(
    integrand: ExprId,
    var: ExprId,
    lower: ExprId,
    upper: ExprId,
    pool: &ExprPool,
) -> Option<String> {
    numeric_interior_singularity_at(integrand, var, lower, upper, &HashMap::new(), pool)
}

/// [`numeric_interior_singularity`] with the integrand's free *parameters*
/// pinned to concrete values by `params`.
///
/// The scan itself is unchanged; only the environment the integrand is
/// evaluated in gains the extra bindings. See
/// [`parametric_interior_singularity`] for why a pole found at one parameter
/// value is enough to refuse an answer returned for all of them.
#[allow(clippy::neg_cmp_op_on_partial_ord)]
fn numeric_interior_singularity_at(
    integrand: ExprId,
    var: ExprId,
    lower: ExprId,
    upper: ExprId,
    params: &HashMap<ExprId, f64>,
    pool: &ExprPool,
) -> Option<String> {
    let (a, b) = (numeric_bound(lower, pool)?, numeric_bound(upper, pool)?);
    let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
    let width = hi - lo;
    if !(width > 0.0) || !width.is_finite() {
        return None;
    }
    let (scan_lo, scan_hi) = (lo + POLE_SCAN_MARGIN * width, hi - POLE_SCAN_MARGIN * width);
    if !(scan_lo < scan_hi) {
        return None;
    }

    // Sample through the tree-walking interpreter, not `eval::eval_f64`: the
    // latter knows only `sin`, `cos`, `exp`, `log` and `sqrt`, so every sample
    // of an integrand mentioning `tan` (or `abs`, `sinh`, `atan`, …) failed and
    // the scan reported "no opinion" for the whole family. `∫_0^2 sec²x dx` was
    // refused while `∫_0^2 tan²x dx` — the same function minus 1 — returned
    // `tan 2 - 2 = -4.19`, a negative number for a non-negative integrand whose
    // integral diverges. `eval_interp` covers the primitive vocabulary the
    // integrator itself works over.
    //
    // Several hundred samples of one expression: compile it once (same values
    // as `eval_interp`, see `jit::Sampler`).
    let sampler = crate::jit::Sampler::new(integrand, var, params, pool);
    let at = |t: f64| -> Option<f64> { sampler.eval(t).filter(|v| v.is_finite()) };

    // Coarse scan for the largest magnitude on the grid.
    let scan_width = scan_hi - scan_lo;
    let mut magnitudes: Vec<f64> = Vec::with_capacity(POLE_SCAN_SAMPLES);
    let mut center = f64::NAN;
    let mut m0 = 0.0f64;
    for i in 0..POLE_SCAN_SAMPLES {
        let t = scan_lo + scan_width * (i as f64 + 0.5) / POLE_SCAN_SAMPLES as f64;
        if let Some(v) = at(t) {
            magnitudes.push(v.abs());
            if v.abs() > m0 {
                m0 = v.abs();
                center = t;
            }
        }
    }
    // Nothing evaluated: the integrand is outside the numeric evaluator's
    // vocabulary, so this check has no opinion.
    if magnitudes.is_empty() || !center.is_finite() || m0 <= 0.0 {
        return None;
    }
    // Typical magnitude on the interval — the baseline the blow-up has to beat.
    magnitudes.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let baseline = magnitudes[magnitudes.len() / 2].max(f64::MIN_POSITIVE);

    // Refine: keep shrinking a bracket around the running maximum.
    let mut half = scan_width / POLE_SCAN_SAMPLES as f64;
    let mut peak = m0;
    let mut peak_at = center;
    for _ in 0..POLE_SCAN_REFINEMENTS {
        let (mut lo_b, mut hi_b) = (peak_at - half, peak_at + half);
        lo_b = lo_b.max(scan_lo);
        hi_b = hi_b.min(scan_hi);
        if !(lo_b < hi_b) {
            break;
        }
        let step = (hi_b - lo_b) / 6.0;
        if !(step > 0.0) {
            break;
        }
        for j in 1..=5 {
            let t = lo_b + step * j as f64;
            if let Some(v) = at(t) {
                if v.abs() > peak {
                    peak = v.abs();
                    peak_at = t;
                }
            }
        }
        // Always shrink, even when this round found nothing bigger: once the
        // bracket is narrower than six times the distance to the pole none of
        // the probes can beat the incumbent, and stopping there would abandon
        // the search a few rounds before the blow-up becomes visible.
        half = step;
    }

    if peak > POLE_SCAN_MAGNITUDE && peak > POLE_SCAN_GROWTH * baseline {
        return Some(format!(
            "improper integral: the integrand blows up at {} ≈ {}, strictly inside the \
             interval of integration [{}, {}] (|integrand| exceeds {:e} there). The \
             fundamental-theorem difference F(b) - F(a) is not the value of this integral \
             — it diverges, or converges only as a principal value",
            pool.display(var),
            peak_at,
            lo,
            hi,
            peak,
        ));
    }
    None
}

/// A side condition `p ≠ 0` of the antiderivative that the declarations do
/// not establish, at which the *integral* is improper — the reason to decline.
///
/// `∫₀¹ dx/(x² + a²)` came back as `a⁻¹·atan(a⁻¹)` for an `a` declared
/// `NonNegative` (or not declared at all): the arctangent antiderivative was
/// found with the stated side condition `a ≠ 0`, and the definite value was
/// returned as though it held for every admissible `a`. At `a = 0` the
/// integrand is `x⁻²` and the integral diverges; the value is not a value of
/// the integral there, merely undefined. This is the parameter analogue of
/// `∫₀¹ xⁿ dx` with the sign of `n + 1` not established (see [`eval_bound`]):
/// the caller must say `a > 0` (declare it `Positive`, or `NonZero`, or assume
/// it), and then the side condition is discharged and this never fires.
///
/// Only conditions whose zero set is one symbol at `0` are judged: `p` a
/// symbol `s`, or a product of a nonzero literal and positive integer powers
/// of `s` (`a²`, `2a`). The integrand at `s = 0` is improper on the interval
/// when it is not finite at an endpoint, or has a pole inside (the exact and
/// numeric scans of [`definite_via_ftc_once`]). An integral that stays proper
/// at `s = 0` (`∫₀¹ a/(x² + a²) dx`: the integrand is `0` there) is left as
/// before, its side condition stated.
fn excluded_parameter_divergence(
    log: &crate::deriv::log::DerivationLog,
    integrand: ExprId,
    var: ExprId,
    lower: ExprId,
    upper: ExprId,
    pool: &ExprPool,
) -> Option<String> {
    use crate::deriv::log::SideCondition;
    /// The symbol `s` when `p = c·s^k` (`c` a nonzero literal, `k ≥ 1`).
    fn zero_symbol(p: ExprId, pool: &ExprPool) -> Option<ExprId> {
        let factors = match pool.get(p) {
            ExprData::Mul(xs) => xs,
            _ => vec![p],
        };
        let mut sym = None;
        for f in factors {
            let s = match pool.get(f) {
                ExprData::Integer(n) if n.0 != 0 => continue,
                ExprData::Rational(r) if r.0 != 0 => continue,
                ExprData::Symbol { .. } => f,
                ExprData::Pow { base, exp }
                    if matches!(pool.get(exp), ExprData::Integer(n) if n.0 > 0)
                        && matches!(pool.get(base), ExprData::Symbol { .. }) =>
                {
                    base
                }
                _ => return None,
            };
            match sym {
                None => sym = Some(s),
                Some(t) if t == s => {}
                Some(_) => return None,
            }
        }
        sym
    }
    let mut seen = Vec::new();
    for step in log.steps() {
        for cond in &step.side_conditions {
            let SideCondition::NonZero(p) = cond else {
                continue;
            };
            if mentions_var(*p, var, pool) {
                continue;
            }
            let Some(s) = zero_symbol(*p, pool) else {
                continue;
            };
            if seen.contains(&s) || mentions_var(s, var, pool) {
                continue;
            }
            seen.push(s);
            // Established non-zero: the condition holds for every admissible
            // value, and nothing is excluded.
            if matches!(
                pool.get(s),
                ExprData::Symbol {
                    domain: crate::kernel::Domain::Positive | crate::kernel::Domain::NonZero,
                    ..
                }
            ) || matches!(
                crate::simplify::assumed_sign(s, pool),
                Some(crate::simplify::Sign::Positive | crate::simplify::Sign::Negative)
            ) {
                continue;
            }
            if crate::eval::symbols::constant_value_f64(&match pool.get(s) {
                ExprData::Symbol { name, .. } => name,
                _ => continue,
            })
            .is_some()
            {
                continue;
            }
            let at_zero = simplify(subs_var(integrand, s, pool.integer(0_i32), pool), pool).value;
            let endpoint = [lower, upper].into_iter().find(|&b| {
                b != pool.pos_infinity()
                    && !is_negative_infinity(b, pool)
                    && expr_is_non_finite(simplify(subs_var(at_zero, var, b, pool), pool).value, pool)
            });
            let interior = interior_singularity(at_zero, var, lower, upper, pool)
                .or_else(|| numeric_interior_singularity(at_zero, var, lower, upper, pool));
            let where_ = match (endpoint, interior) {
                (Some(b), _) => format!("at the endpoint {} = {}", pool.display(var), pool.display(b)),
                (None, Some(_)) => "inside the interval".to_string(),
                (None, None) => continue,
            };
            return Some(format!(
                "the antiderivative holds only for {} ≠ 0, which is not established, and at {} = 0 \
                 the integrand {} is singular {} — the integral is improper there, so F(b) - F(a) \
                 is not its value for every admissible {}; declare {} Positive or NonZero, or \
                 assume it",
                pool.display(s),
                pool.display(s),
                pool.display(at_zero),
                where_,
                pool.display(s),
                pool.display(s),
            ));
        }
    }
    None
}

/// Maximum number of free parameters a parametric pole scan will handle.
///
/// Beyond this the assignment grid is not worth its cost, and the scan simply
/// has no opinion — exactly as it does for an integrand the evaluator cannot
/// handle.
const POLE_SCAN_MAX_PARAMS: usize = 4;

/// Number of assignments tried per parameter in a parametric pole scan.
const POLE_SCAN_PARAM_VALUES: usize = 11;

/// Free symbols of `expr` other than `var`, in first-seen order.
///
/// `∞` is excluded: it is the canonical bound marker, not a parameter, and it
/// is never a value the numeric evaluator could bind.
fn free_parameters(expr: ExprId, var: ExprId, pool: &ExprPool) -> Vec<ExprId> {
    fn walk(e: ExprId, var: ExprId, inf: ExprId, pool: &ExprPool, out: &mut Vec<ExprId>) {
        if e == var || e == inf {
            return;
        }
        match pool.get(e) {
            // `π`, `EulerGamma`, … are constants every evaluator resolves
            // without a binding, not parameters. Counting them made every scan
            // keyed off this function stand down whenever an antiderivative
            // mentioned `π` — `x/2 + atan2(…)` corrections included.
            ExprData::Symbol { name, .. }
                if crate::eval::symbols::constant_value_f64(&name).is_some() => {}
            ExprData::Symbol { .. } if !out.contains(&e) => {
                out.push(e);
            }
            ExprData::Add(xs) | ExprData::Mul(xs) => {
                for x in xs {
                    walk(x, var, inf, pool, out);
                }
            }
            ExprData::Pow { base, exp } => {
                walk(base, var, inf, pool, out);
                walk(exp, var, inf, pool, out);
            }
            ExprData::Func { args, .. } => {
                for a in args {
                    walk(a, var, inf, pool, out);
                }
            }
            _ => {}
        }
    }
    let mut out = Vec::new();
    walk(expr, var, pool.pos_infinity(), pool, &mut out);
    out
}

/// Candidate values for a free parameter when scanning `[lo, hi]` for a pole.
///
/// Poles whose *location* is set by a parameter (`1/(x-a)²`, `1/(a·x-1)²`) sit
/// inside the interval only for parameter values related to the interval
/// itself, so the grid mixes points spread across `[lo, hi]` with a handful of
/// generic small magnitudes. The offsets are deliberately not round fractions:
/// a parameter landing *exactly* on a grid sample makes the integrand
/// non-finite there, which the scan discards rather than reports.
fn pole_scan_parameter_values(lo: f64, hi: f64) -> Vec<f64> {
    let width = hi - lo;
    let mut values = vec![
        lo + 0.137 * width,
        lo + 0.371 * width,
        lo + 0.613 * width,
        lo + 0.859 * width,
    ];
    values.extend_from_slice(&[-2.13, -1.07, -0.43, 0.43, 1.07, 2.13, 3.71]);
    debug_assert_eq!(values.len(), POLE_SCAN_PARAM_VALUES);
    values
}

/// Detect an interior pole that appears for *some* real value of the
/// integrand's free parameters.
///
/// [`numeric_interior_singularity`] binds only the integration variable, so an
/// integrand carrying any other free symbol evaluates to nothing at every
/// sample and the scan silently switches itself off. `∫_0^2 sec²x dx` is
/// correctly refused, while `∫_0^2 a·sec²x dx` returned `a·tan 2` — a
/// *negative* number, at `a = 1`, for the very integrand the plain scan exists
/// to catch. `∫_{-1}^{1} (x-a)^{-2} dx` is the same failure through the exact
/// route: `interior_singularity` needs integer coefficients, so a parametric
/// denominator falls through and the FTC difference is returned as if it held
/// for every `a`, including the `|a| < 1` where the integral diverges.
///
/// The result is reported for *all* parameter values, so exhibiting one real
/// value at which the integral is improper is enough to refuse it: the answer
/// carries no side condition that would exclude that value. Refusal is
/// therefore justified by the same blow-up evidence the plain scan uses — the
/// magnitude and growth thresholds mean no bounded integrand can trigger it —
/// and finding nothing simply falls through to the previous behaviour.
fn parametric_interior_singularity(
    integrand: ExprId,
    var: ExprId,
    lower: ExprId,
    upper: ExprId,
    pool: &ExprPool,
) -> Option<String> {
    let params = free_parameters(integrand, var, pool);
    if params.is_empty() || params.len() > POLE_SCAN_MAX_PARAMS {
        return None;
    }
    let (a, b) = (numeric_bound(lower, pool)?, numeric_bound(upper, pool)?);
    let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
    let grid = pole_scan_parameter_values(lo, hi);

    // The assignment set is deliberately linear, not the full product: the
    // *diagonal* (every parameter at the same grid value, which is what finds
    // the pole of `1/(x-a-b)²`), plus each parameter swept alone with the
    // others held at a fixed non-degenerate value (which finds the pole of
    // `1/(x-a)²` however many other parameters ride along). A full grid would
    // be `11^n` scans for no extra coverage of the shapes that actually occur.
    const HELD: f64 = 1.07;
    let n = params.len();
    let mut assignments: Vec<Vec<f64>> = grid.iter().map(|v| vec![*v; n]).collect();
    if n > 1 {
        for i in 0..n {
            for v in &grid {
                let mut row = vec![HELD; n];
                row[i] = *v;
                assignments.push(row);
            }
        }
    }

    for assignment in assignments {
        let bindings: HashMap<ExprId, f64> = params
            .iter()
            .copied()
            .zip(assignment.iter().copied())
            .collect();
        if let Some(reason) =
            numeric_interior_singularity_at(integrand, var, lower, upper, &bindings, pool)
        {
            let at = params
                .iter()
                .zip(assignment.iter())
                .map(|(p, v)| format!("{} = {}", pool.display(*p), v))
                .collect::<Vec<_>>()
                .join(", ");
            return Some(format!(
                "{reason}. This holds at {at}; the answer would be returned for every value \
                 of {}, so it is refused rather than stated without the side condition that \
                 keeps the pole outside [{}, {}]",
                params
                    .iter()
                    .map(|p| pool.display(*p).to_string())
                    .collect::<Vec<_>>()
                    .join(", "),
                lo,
                hi,
            ));
        }
    }
    None
}

/// Cells the antiderivative is sampled over when looking for a jump.
const JUMP_SCAN_CELLS: usize = 257;
/// Sub-samples per cell used to estimate `sup |f|` on that cell.
const JUMP_SCAN_SUBSAMPLES: usize = 9;
/// A cell is *suspicious* once `|ΔF|` exceeds this multiple of `h·sup|f|`.
///
/// The mean value theorem gives `|ΔF| = h·|f(ξ)| ≤ h·sup|f|` wherever `F` is
/// differentiable, so the true value is `≤ 1`; the margin absorbs `sup|f|`
/// being *sampled* rather than computed.
const JUMP_SUSPICION_RATIO: f64 = 8.0;
/// Bisections applied to the most suspicious cell.
const JUMP_REFINEMENTS: usize = 50;
/// A jump is declared only once the ratio has grown past this.
///
/// This is what separates a genuine discontinuity from a narrow spike. Around
/// a jump, `|ΔF|` tends to the jump height while `h·sup|f|` tends to zero, so
/// the ratio grows like `1/h`. Around a spike — however tall — `F` is still
/// continuous, `|ΔF|` shrinks with the cell, and the ratio stays bounded.
const JUMP_CONFIRM_RATIO: f64 = 1e6;

/// Detect a *discontinuity* of the antiderivative `F` on `[lower, upper]`,
/// which makes `F(b) − F(a)` not the value of the integral.
///
/// Two shapes are looked for, because `F` can fail to be continuous on the
/// interval in two different ways and only one of them is a jump:
///
/// 1. **A hole** — `F` is not defined at all across a sub-interval on which
///    the integrand is an ordinary finite real.  [`antiderivative_domain_hole`]
///    goes first, because a hole makes every ratio below undecidable and so
///    silences the scan that would otherwise have to answer.
/// 2. **A jump** — `F` is finite either side of a point, and the increment
///    across a shrinking bracket does not shrink with it.  This is the ratio
///    scan below.
///
/// This is the failure the other two guards structurally cannot see: they look
/// at the *integrand*, and here the integrand is perfectly well behaved.
/// `∫_0^{3.2} dx/(cos x − 3)` — integrand between `1/16` and `1/4`, so the
/// integral is between `0.2` and `0.8` — returned `−0.413`, because the
/// half-angle antiderivative carries a `tan(x/2)` that jumps at `x = π`. Over a
/// full period the same mechanism returns `0`: `∫_0^{2π} dx/(2 + cos x)` came
/// back as `−8e-17` where the value is `2π/√3 ≈ 3.63`.
///
/// Returns `None` — no opinion — whenever the question cannot be decided:
/// symbolic bounds, free parameters, or an `F` the interpreter cannot
/// evaluate. Refusal requires positive evidence, never absence of it.
// `!(width > 0.0)` and `!(bound > 0.0)` are NaN-safe bail-outs, exactly as in
// `numeric_interior_singularity`: they are *true* for NaN and correctly abandon
// the scan, whereas clippy's suggested `width <= 0.0` is false for NaN and would
// let a degenerate cell through into the ratio test.
#[allow(clippy::neg_cmp_op_on_partial_ord)]
fn antiderivative_jump(
    f: ExprId,
    integrand: ExprId,
    var: ExprId,
    lower: ExprId,
    upper: ExprId,
    pool: &ExprPool,
) -> Option<Jump> {
    if !free_parameters(f, var, pool).is_empty()
        || !free_parameters(integrand, var, pool).is_empty()
    {
        return None;
    }
    let (a, b) = (numeric_bound(lower, pool)?, numeric_bound(upper, pool)?);
    let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
    antiderivative_jump_on(f, integrand, var, lo, hi, pool)
}

/// [`antiderivative_jump`] on the numeric interval `[lo, hi]`.
#[allow(clippy::neg_cmp_op_on_partial_ord)]
fn antiderivative_jump_on(
    f: ExprId,
    integrand: ExprId,
    var: ExprId,
    lo: f64,
    hi: f64,
    pool: &ExprPool,
) -> Option<Jump> {
    if !free_parameters(f, var, pool).is_empty()
        || !free_parameters(integrand, var, pool).is_empty()
    {
        return None;
    }
    let width = hi - lo;
    if !(width > 0.0) || !width.is_finite() {
        return None;
    }

    // Shape 1 first: an `F` that is not defined across part of the interval
    // makes every ratio below undecidable, which is exactly how this class used
    // to escape.
    if let Some(reason) = antiderivative_domain_hole(f, integrand, var, lo, hi, pool) {
        return Some(Jump::DomainHole(reason));
    }

    // Both expressions are sampled hundreds of times: compile each once (same
    // values as `eval_interp`, see `jit::Sampler`).
    let no_params = HashMap::new();
    let f_sampler = crate::jit::Sampler::new(f, var, &no_params, pool);
    let integrand_sampler = crate::jit::Sampler::new(integrand, var, &no_params, pool);
    let at_f = |t: f64| f_sampler.eval(t).filter(|v| v.is_finite());
    let at_g = |t: f64| integrand_sampler.eval(t).filter(|v| v.is_finite());
    let (at, best) = jump_scan(&at_f, &at_g, lo, hi)?;
    Some(Jump::Discontinuity(format!(
        "improper application of the fundamental theorem: the antiderivative {} is \
         discontinuous at {} ≈ {}, strictly inside [{}, {}] (its increment there exceeds \
         the integrand's own bound by a factor of {:.3e}, and grows as the bracket \
         shrinks). F(b) - F(a) therefore skips the jump and is not the value of this \
         integral",
        pool.display(f),
        pool.display(var),
        at,
        lo,
        hi,
        best,
    )))
}

/// The jump scan of [`antiderivative_jump_on`] over sampled functions: `big_f`
/// is the antiderivative and `small_f` the integrand, each `None` where it
/// does not evaluate to a finite real.
///
/// Returns the location of a confirmed jump and the ratio that confirmed it,
/// or `None` when no jump is established. Closure-based so a *corrected*
/// antiderivative (see [`super::continuity`]) can be scanned without building
/// an expression for its step terms.
#[allow(clippy::neg_cmp_op_on_partial_ord)]
pub(super) fn jump_scan(
    big_f: &dyn Fn(f64) -> Option<f64>,
    small_f: &dyn Fn(f64) -> Option<f64>,
    lo: f64,
    hi: f64,
) -> Option<(f64, f64)> {
    let width = hi - lo;
    if !(width > 0.0) || !width.is_finite() {
        return None;
    }
    // `sup |integrand|` over `[c0, c1]`, sampled. `None` when nothing on the
    // cell evaluates, which makes the cell undecidable rather than suspicious.
    let sup_f = |c0: f64, c1: f64| -> Option<f64> {
        let mut m: Option<f64> = None;
        for j in 0..JUMP_SCAN_SUBSAMPLES {
            let t = c0 + (c1 - c0) * (j as f64) / ((JUMP_SCAN_SUBSAMPLES - 1) as f64);
            if let Some(v) = small_f(t) {
                m = Some(m.map_or(v.abs(), |cur: f64| cur.max(v.abs())));
            }
        }
        m
    };
    // `|ΔF| / (h · sup|f|)` on `[c0, c1]`, together with `|ΔF|`.
    let ratio = |c0: f64, c1: f64| -> Option<(f64, f64)> {
        let (f0, f1) = (big_f(c0)?, big_f(c1)?);
        let jump = (f1 - f0).abs();
        let bound = (c1 - c0).abs() * sup_f(c0, c1)?;
        if !(bound > 0.0) || !bound.is_finite() || !jump.is_finite() {
            return None;
        }
        Some((jump / bound, jump))
    };

    // Coarse pass: find the most suspicious cell.
    let mut worst = 0.0_f64;
    let mut cell = (f64::NAN, f64::NAN);
    for i in 0..JUMP_SCAN_CELLS {
        let c0 = lo + width * (i as f64) / (JUMP_SCAN_CELLS as f64);
        let c1 = lo + width * ((i + 1) as f64) / (JUMP_SCAN_CELLS as f64);
        if let Some((r, _)) = ratio(c0, c1) {
            if r > worst {
                worst = r;
                cell = (c0, c1);
            }
        }
    }
    if worst < JUMP_SUSPICION_RATIO || !cell.0.is_finite() {
        return None;
    }

    // Refine: keep the half carrying the larger `|ΔF|`. A jump keeps its
    // height while the cell shrinks; a spike does not.
    let (mut c0, mut c1) = cell;
    let mut best = worst;
    for _ in 0..JUMP_REFINEMENTS {
        let mid = 0.5 * (c0 + c1);
        if !(c0 < mid && mid < c1) {
            break;
        }
        let left = ratio(c0, mid);
        let right = ratio(mid, c1);
        let take_left = match (&left, &right) {
            (Some((_, jl)), Some((_, jr))) => jl >= jr,
            (Some(_), None) => true,
            (None, Some(_)) => false,
            (None, None) => break,
        };
        let (nc0, nc1) = if take_left { (c0, mid) } else { (mid, c1) };
        let Some((r, _)) = ratio(nc0, nc1) else { break };
        c0 = nc0;
        c1 = nc1;
        best = best.max(r);
    }

    (best > JUMP_CONFIRM_RATIO).then_some((0.5 * (c0 + c1), best))
}

/// Consecutive hole samples needed before a hole is declared.
///
/// Two adjacent points of the [`JUMP_SCAN_CELLS`] grid, plus the midpoint
/// between them, bracket a whole cell — `width / 257` of the interval, a set of
/// positive measure — rather than one isolated point.  The distinction matters:
/// an `F` written with a *removable* singularity (`x²·g(x)/x`) is non-finite at
/// exactly one point and is still a perfectly good antiderivative, so a
/// single-sample rule would refuse correct answers.
const HOLE_MIN_RUN: usize = 2;

/// Detect a **domain hole** of the antiderivative `F` inside `[lo, hi]`: a
/// sub-interval on which `F` is undefined while the integrand is an ordinary
/// finite real.
///
/// # Why this is a refusal and not a skip
///
/// The FTC needs `F` continuous on `[a, b]` and differentiable inside it.  If
/// `F` is not even *defined* across a sub-interval where `f` is finite, then
/// `F` is not that function, and `F(b) − F(a)` is not the integral — whatever
/// the two endpoint values happen to come out as.  The scan in
/// [`antiderivative_jump`] structurally cannot see this: every one of its cells
/// needs `F` at both ends to form a ratio, so a hole makes each cell
/// *undecidable* and the whole scan silent.  That silence used to be read as
/// "no evidence against the candidate" and the difference was returned anyway.
///
/// It is the definite-integral sibling of the indefinite-path rule PR #344 put
/// into [`classify_sample`], and it is what that rule cannot reach: the
/// indefinite gate samples a fixed grid on the whole real line and asks about
/// `F′`, while the question here is about `F` itself on the caller's interval.
/// Measured, this class is large and every member of it returned `Solved`:
/// `∫_{0.1}^{1.4} dx/(1 + tan x)` came back as
/// `½·log(tan²(x/2) − 2·tan(x/2) − 1) − …`, whose logarithm is `log` of a
/// negative number for every `x` in `(−π/4, 3π/4)` — the answer is undefined
/// across the entire interval of integration, while the integrand runs
/// smoothly from `0.909` down to `0.147` and the value is `0.677`.
/// `∫_{-3}^{-2} dx/(x⁴−1)`, `∫_{-1/2}^{1/2} atanh(x) dx`,
/// `∫_{1/5}^{4/5} asin(x)/x² dx` and `∫_{-4}^{-2} dx/(1+x³)` are the same
/// shape.  The last endpoint gate, [`non_real_closed_form`], does not catch
/// them: it asks [`crate::eval::eval_f64`], which does not implement `tan`,
/// `atan`, `asin`, `atanh` or `EllipticF`, so it reports "cannot decide" and
/// correctly declines to reject.  The registry-backed interpreter used here
/// does implement them.
///
/// # These answers are not *wrong*, and the refusal is still right
///
/// Stated precisely, because the distinction matters: on the principal complex
/// branch every one of those differences is numerically correct — the `±iπ`
/// each endpoint picks up crossing the cut cancels, and the `1/(1 + tan x)`
/// case comes to `0.6769275912524469`, matching quadrature to 25 digits.  They
/// are right values in a form [`crate::eval::eval_f64`] rejects, not wrong
/// values.  Two reasons that is still a refusal:
///
/// * The agreement is **unverified luck of the branch**.  It holds because
///   both endpoints land on the same side of every cut crossed between them.
///   Nothing establishes that; an odd number of crossings would leave a wrong
///   real part and no guard here or downstream would notice.  A `Solved`
///   verdict has to mean the FTC's hypotheses were checked, and `F` not being
///   real-valued on `[a, b]` is those hypotheses failing.
/// * The value is unusable as returned — a caller asking for a number gets
///   `E-EVAL-009` out of a call that reported success.  A coded refusal naming
///   the reason is strictly more information.
///
/// Recovering them needs the real branch (`log|·|` rather than `log`, `acoth`
/// rather than `atanh` outside `(−1, 1)`), not a laxer gate.
///
/// # The three classifications, and why they are not symmetric
///
/// | integrand | `F` | verdict |
/// |---|---|---|
/// | finite | finite | fine |
/// | finite | non-finite | **hole** — evidence, refuse |
/// | non-finite | either | no information |
///
/// The last row keeps genuine improper integrals working.  `∫_0^1 log x dx` has
/// an integrand that is `−∞` at `0` and an `F = x·log x − x` that is `NaN`
/// there; `∫_0^1 x^{-1/2} dx` has an integrand that blows up at `0`.  Neither
/// is this defect, and both must stay with whatever machinery handles them
/// today, so a point outside the *integrand's* domain is never held against
/// `F`.  Symmetrically, this is why the rule is stated on `F` and the integrand
/// rather than on `F′`: #344's asymmetry — `F′` is routinely defined on a
/// strictly larger set than `f` — is about the derivative and does not arise
/// here.
///
/// # What it deliberately does not decide
///
/// A sample where the interpreter returns *no value at all* (`RootSum`, an
/// unregistered head) is a property of the expression, not of the point, so it
/// is no information — the same call PR #344 made.  That leaves one known gap:
/// [`crate::primitive::PrimitiveRegistry::numeric_f64`] answers `None`, not
/// `NaN`, for an out-of-domain `EllipticF`, so a branch-limited elliptic answer
/// evaluated off its branch (`∫_{-0.9}^{-0.1} dx/√(x³−x)`, whose `F` is real
/// only for `x ≥ 1`) is indistinguishable here from a `RootSum` and is still
/// returned.  Leaving it is the right call rather than a compromise: those
/// answers are correct on the complex continuation (`1.5300082013845898`
/// against quadrature's `1.5300082013845897`), so a rule that refused on
/// *unevaluable* would be discarding right answers on the strength of an
/// evaluator limitation.  Making them usable is a registry question — "outside
/// my domain" versus "not implemented" — plus a real-valued reduction, not a
/// change to this rule.
fn antiderivative_domain_hole(
    f: ExprId,
    integrand: ExprId,
    var: ExprId,
    lo: f64,
    hi: f64,
    pool: &ExprPool,
) -> Option<String> {
    use crate::jit::InterpEvalError;

    // `true` when the integrand is an ordinary finite real at `t` and `F` is
    // *defined but not finite* there — the middle row of the table above.
    let is_hole = |t: f64| -> bool {
        let mut bindings = HashMap::new();
        bindings.insert(var, t);
        if crate::jit::eval_interp_checked(integrand, &bindings, pool).is_err() {
            return false; // outside the integrand's domain: no claim to check
        }
        matches!(
            crate::jit::eval_interp_checked(f, &bindings, pool),
            Err(InterpEvalError::NonFinite)
        )
    };

    let point = |i: usize| lo + (hi - lo) * (i as f64) / (JUMP_SCAN_CELLS as f64);
    let mut run = 0_usize;
    for i in 0..=JUMP_SCAN_CELLS {
        if !is_hole(point(i)) {
            run = 0;
            continue;
        }
        run += 1;
        // Confirm the cell just closed is a hole *throughout*, not two
        // coincident isolated points.
        if run >= HOLE_MIN_RUN && is_hole(0.5 * (point(i - 1) + point(i))) {
            return Some(format!(
                "improper application of the fundamental theorem: the antiderivative {} is \
                 undefined across [{}, {}] ⊆ [{}, {}], where the integrand {} is an ordinary \
                 finite real. F is therefore not continuous on the interval of integration, \
                 and F(b) - F(a) is not the value of this integral",
                pool.display(f),
                point(i - 1),
                point(i),
                lo,
                hi,
                pool.display(integrand),
            ));
        }
    }
    None
}

/// Split `expr` into `(numerator, denominator)` by collecting factors carrying a
/// negative integer power into the denominator.
fn split_numer_denom(expr: ExprId, pool: &ExprPool) -> (ExprId, ExprId) {
    let factors = match pool.get(expr) {
        ExprData::Mul(xs) => xs,
        _ => vec![expr],
    };
    let mut nums = Vec::new();
    let mut dens = Vec::new();
    for factor in factors {
        if let ExprData::Pow { base, exp } = pool.get(factor) {
            if let ExprData::Integer(n) = pool.get(exp) {
                if n.0 < 0 {
                    let positive = simplify(pool.mul(vec![pool.integer(-1_i32), exp]), pool).value;
                    dens.push(pool.pow(base, positive));
                    continue;
                }
            }
        }
        nums.push(factor);
    }
    let numer = if nums.is_empty() {
        pool.integer(1_i32)
    } else {
        simplify(pool.mul(nums), pool).value
    };
    let denom = if dens.is_empty() {
        pool.integer(1_i32)
    } else {
        simplify(pool.mul(dens), pool).value
    };
    (numer, denom)
}

/// Interpret `bound` as a concrete `f64`, if it is a numeric constant.
///
/// The bound is simplified first.  Callers do not always hand in a bare
/// literal: the Python binding lifts a plain `int`/`float` into the pool as
/// `var·0 + n`, which still *mentions* the integration variable.  Evaluating
/// that unsimplified fails with an unbound symbol, and every singularity check
/// keyed off this function would then silently switch itself off for every
/// Python caller.
fn numeric_bound(bound: ExprId, pool: &ExprPool) -> Option<f64> {
    let bound = simplify(bound, pool).value;
    let value = crate::eval::eval_f64(bound, pool, &std::collections::HashMap::new()).ok()?;
    value.is_finite().then_some(value)
}

/// [`numeric_bound`] extended to the two infinite bounds: `+∞` maps to
/// [`f64::INFINITY`] and `-∞` (`(-1)·(+∞)`) to [`f64::NEG_INFINITY`].
///
/// Only for checks that *compare* the bound against a finite location (pole
/// detection). Anything that samples or substitutes must keep using
/// [`numeric_bound`], which still refuses an infinite bound.
fn extended_numeric_bound(bound: ExprId, pool: &ExprPool) -> Option<f64> {
    let bound = simplify(bound, pool).value;
    if bound == pool.pos_infinity() {
        return Some(f64::INFINITY);
    }
    if is_infinite_bound(bound, pool) {
        return Some(f64::NEG_INFINITY);
    }
    numeric_bound(bound, pool)
}

/// `expr` with every summand and factor free of `var` dropped — the form the
/// pole scans in [`definite_via_ftc`] look at.
///
/// A constant summand adds no pole; a constant factor `c` leaves the poles of
/// the rest unchanged unless `c = 0`, in which case reporting one is a refusal
/// of a zero integral — the safe direction. What the stripping buys is that a
/// constant the scans cannot handle (a non-real `tanh(i)`, which is `NaN` to
/// every `f64` evaluator) no longer switches them off.
fn pole_scan_form(expr: ExprId, var: ExprId, pool: &ExprPool) -> ExprId {
    let simplified = simplify(expr, pool).value;
    let strip_factors = |e: ExprId| -> ExprId {
        let ExprData::Mul(xs) = pool.get(e) else {
            return e;
        };
        let kept: Vec<ExprId> = xs
            .iter()
            .copied()
            .filter(|&f| mentions_var(f, var, pool))
            .collect();
        match kept.len() {
            0 => e,
            1 => kept[0],
            _ => pool.mul(kept),
        }
    };
    match pool.get(simplified) {
        ExprData::Add(xs) => {
            let kept: Vec<ExprId> = xs
                .iter()
                .copied()
                .filter(|&t| mentions_var(t, var, pool))
                .map(strip_factors)
                .collect();
            match kept.len() {
                0 => simplified,
                1 => kept[0],
                _ => pool.add(kept),
            }
        }
        _ => strip_factors(simplified),
    }
}

/// Detect a singularity of `integrand` on the closed interval `[lower, upper]`.
///
/// Returns a human-readable description when a pole is found, or `None` when
/// there is none *or* when the question cannot be decided — the check must never
/// reject an integral that is actually proper, so every uncertain case falls
/// through to the previous behaviour.
///
/// Scope: rational integrands, whose poles are the real roots of the reduced
/// denominator. Common factors shared with the numerator are divided out first,
/// so removable singularities (`(x²-1)/(x-1)` at `x = 1`) are correctly *not*
/// reported. Non-polynomial denominators (`1/sin(x)`, `1/log(x)`) are not
/// analysed and still fall through.
fn interior_singularity(
    integrand: ExprId,
    var: ExprId,
    lower: ExprId,
    upper: ExprId,
    pool: &ExprPool,
) -> Option<String> {
    // Symbolic bounds cannot be compared against root locations. An *infinite*
    // bound can be: `±∞` compares against a finite isolating interval perfectly
    // well. Reading it as "no numeric bound" switched this check off for every
    // improper integral, and `∫_0^∞ dx/(x-3)²` — divergent, pole at `x = 3`
    // strictly inside — came back as a clean, plausible, wrong `-1/3`.
    let (a, b) = (
        extended_numeric_bound(lower, pool)?,
        extended_numeric_bound(upper, pool)?,
    );
    let (lo, hi) = if a <= b { (a, b) } else { (b, a) };

    let simplified = simplify(integrand, pool).value;
    let (numer, denom) = split_numer_denom(simplified, pool);

    // A denominator free of the integration variable has no poles in `var`.
    let denom_poly = crate::poly::UniPoly::from_symbolic(denom, var, pool).ok()?;
    if denom_poly.degree() == 0 {
        return None;
    }

    // Divide out factors shared with the numerator: those singularities are
    // removable and must not be reported.
    // The pseudo-quotient has the same roots as the exact quotient (they differ
    // only by a constant factor), which is all this check needs.
    let numer_poly = crate::poly::UniPoly::from_symbolic(numer, var, pool).ok();
    let numer_is_poly = numer_poly.is_some();
    let reduced = numer_poly
        .and_then(|numer_poly| denom_poly.gcd(&numer_poly))
        .filter(|common| common.degree() > 0)
        .and_then(|common| denom_poly.pseudo_divrem(&common))
        .filter(|(_, remainder)| remainder.is_zero())
        .map(|(quotient, _)| quotient)
        .unwrap_or_else(|| denom_poly.clone());
    if reduced.degree() == 0 {
        return None;
    }

    for interval in crate::poly::real_roots(&reduced).ok()? {
        // `real_roots` isolates one root per interval. Report only when the
        // whole bracket lies inside `[lo, hi]`, so the root is *certainly*
        // inside; a partially overlapping bracket is ambiguous and is skipped
        // rather than risking a false rejection.
        if interval.lo_f64() >= lo && interval.hi_f64() <= hi {
            let location = if interval.lo_f64() == interval.hi_f64() {
                format!("{}", interval.lo_f64())
            } else {
                format!("in [{}, {}]", interval.lo_f64(), interval.hi_f64())
            };
            // A root of the denominator is a *pole* only when the numerator
            // does not vanish there. With a polynomial numerator the gcd above
            // has already divided every shared root out, so what is left is a
            // genuine pole of a rational function and the integral diverges.
            // With any other numerator nothing was divided out: `sin(x)/x` at
            // 0, `log(1+x)/x` at 0 and `sin(x)²/x²` at 0 are removable, and
            // `√x/x` at 0 is an integrable `x^{-1/2}` — all of which were
            // refused with "the integral does not converge".
            if !numer_is_poly {
                match classify_denominator_root(simplified, numer, var, &interval, lo, hi, pool) {
                    DenominatorRoot::Removable => continue,
                    DenominatorRoot::Pole => {}
                    DenominatorRoot::Undecided => {
                        return Some(format!(
                            "improper integral: the denominator of the integrand vanishes at \
                             {} = {}, inside the interval of integration [{}, {}], and whether \
                             the integrand is integrable there (a removable or integrable \
                             singularity) or not could not be established; declining rather \
                             than applying the fundamental theorem across it",
                            pool.display(var),
                            location,
                            lo,
                            hi,
                        ));
                    }
                }
            }
            return Some(format!(
                "improper integral: the integrand has a pole at {} = {}, inside the \
                 interval of integration [{}, {}]. The integral does not converge \
                 (or converges only as a principal value), so the \
                 fundamental-theorem difference F(b) - F(a) is not its value",
                pool.display(var),
                location,
                lo,
                hi,
            ));
        }
    }
    None
}

/// `lim_{x→±∞}` of `Σ cᵢ·log(pᵢ(x)) + rest` with rational `cᵢ`, polynomial
/// `pᵢ ∈ ℚ[x]` and every term of `rest` having a finite limit.
///
/// This is the shape of every Lazard–Rioboo–Trager antiderivative of a rational
/// function: `∫ dx/(1+x³) = ⅓log(x+1) − ⅙log(x²−x+1) + atan((2x−1)/√3)/√3`.
/// Each log runs to `∞` on its own, so the general engine has to cancel
/// infinities and gave up ("limit refinement depth exceeded"). Read off
/// directly instead: `log pᵢ(x) = log|lcᵢ| + dᵢ·log|x| + o(1)` once `pᵢ` has
/// the sign of its leading term, so the sum of the logs tends to
/// `Σ cᵢ·log|lcᵢ|` exactly when `Σ cᵢ·dᵢ = 0` (and to `±∞` otherwise, which is
/// left to the caller's refusal). Every `pᵢ` must be eventually *positive* —
/// a log of an eventually negative polynomial is not real there — or the
/// rule declines.
fn log_polynomial_limit(f: ExprId, var: ExprId, bound: ExprId, pool: &ExprPool) -> Option<ExprId> {
    use super::risch::poly_rde::{expr_to_qpoly_expanded, rational_to_expr, trim};
    let toward_pos = if bound == pool.pos_infinity() {
        true
    } else if is_negative_infinity(bound, pool) {
        false
    } else {
        return None;
    };
    let terms = match pool.get(f) {
        ExprData::Add(args) => args,
        _ => vec![f],
    };
    let mut degree_sum = rug::Rational::from(0);
    let mut log_values: Vec<ExprId> = Vec::new();
    let mut rest: Vec<ExprId> = Vec::new();
    for t in terms {
        if is_free_of(t, var, pool) {
            rest.push(t);
            continue;
        }
        // c·log(p): constant factors times exactly one var-dependent log.
        let factors = match pool.get(t) {
            ExprData::Mul(xs) => xs,
            _ => vec![t],
        };
        let (consts, dep): (Vec<ExprId>, Vec<ExprId>) =
            factors.iter().partition(|&&a| is_free_of(a, var, pool));
        let log_arg = match dep.as_slice() {
            [single] => match pool.get(*single) {
                ExprData::Func { name, args } if name == "log" && args.len() == 1 => Some(args[0]),
                _ => None,
            },
            _ => None,
        };
        let coeff = match consts.len() {
            0 => Some(rug::Rational::from(1)),
            _ => {
                let c = simplify(pool.mul(consts.clone()), pool).value;
                match pool.get(c) {
                    ExprData::Integer(n) => Some(rug::Rational::from(n.0.clone())),
                    ExprData::Rational(r) => Some(r.0.clone()),
                    _ => None,
                }
            }
        };
        let poly = log_arg.and_then(|a| expr_to_qpoly_expanded(a, var, pool).map(trim));
        match (coeff, poly) {
            (Some(c), Some(p)) if p.len() >= 2 => {
                let d = p.len() - 1;
                let lc = p[d].clone();
                // Sign of p(x) as x → ±∞.
                let eventual_sign_positive = if toward_pos || d % 2 == 0 {
                    lc > 0
                } else {
                    lc < 0
                };
                if !eventual_sign_positive {
                    return None;
                }
                degree_sum += c.clone() * rug::Rational::from(d as u64);
                let abs_lc = rug::Rational::from(lc.abs_ref());
                log_values.push(pool.mul(vec![
                    rational_to_expr(&c, pool),
                    pool.func("log", vec![rational_to_expr(&abs_lc, pool)]),
                ]));
            }
            _ => rest.push(t),
        }
    }
    if log_values.is_empty() || degree_sum != 0 {
        return None;
    }
    let mut out = log_values;
    for t in rest {
        if is_free_of(t, var, pool) {
            out.push(t);
            continue;
        }
        let l = crate::calculus::limit(
            t,
            var,
            bound,
            crate::calculus::LimitDirection::Bidirectional,
            pool,
        )
        .ok()?;
        if mentions_var(l, var, pool) || expr_is_non_finite(l, pool) {
            return None;
        }
        out.push(l);
    }
    Some(simplify(pool.add(out), pool).value)
}

/// `∫₀^∞ R(x) dx` (or `∫_{-∞}^0`) for an **even** rational `R`, as half of the
/// residue-theorem value over the whole line.
///
/// The antiderivative of `1/(x⁴+1)` is a `RootSum` over a quartic irreducible
/// over ℚ, whose limit at `∞` the limit engine cannot take, so the FTC route
/// refused `∫₀^∞ dx/(x⁴+1)`. For an even integrand the half-line integral is
/// exactly half the line integral, which the residue route computes exactly
/// and cross-checks against a rigorous enclosure. Anything else (not rational,
/// not even, divergent, out of the residue route's scope) declines and the
/// FTC path runs as before.
fn even_rational_half_line(expr: ExprId, var: ExprId, pool: &ExprPool) -> Option<ExprId> {
    use super::risch::poly_rde::trim;
    use super::risch::rational_rde::expr_to_qrational;
    use crate::integrate::residue_theorem::{integrate_rational_over_real_line, LineIntegral};
    let (num, den) = expr_to_qrational(expr, var, pool).or_else(|| {
        let normalised = simplify(expr, pool).value;
        expr_to_qrational(normalised, var, pool)
    })?;
    let (num, den) = (trim(num), trim(den));
    if den.is_empty() || num.is_empty() {
        return None;
    }
    // Parity of a polynomial: Some(true) even, Some(false) odd, None neither.
    let parity = |p: &[rug::Rational]| -> Option<bool> {
        let even = p.iter().enumerate().all(|(i, c)| i % 2 == 0 || *c == 0);
        let odd = p.iter().enumerate().all(|(i, c)| i % 2 == 1 || *c == 0);
        match (even, odd) {
            (true, _) => Some(true),
            (_, true) => Some(false),
            _ => None,
        }
    };
    if parity(&num)? != parity(&den)? {
        return None;
    }
    match integrate_rational_over_real_line(expr, var, pool) {
        LineIntegral::Value { value, .. } => {
            Some(simplify(pool.mul(vec![pool.rational(1, 2), value]), pool).value)
        }
        _ => None,
    }
}

/// `Si(0)`, `Shi(0)`, `S(0)`, `C(0)` ↦ `0` (odd functions finite at 0) after
/// substituting a bound. `simplify` leaves them alone, so `∫₀^∞ sin(x)/x dx`
/// came back as `π/2 − Si(0)`.
fn fold_odd_special_at_zero(expr: ExprId, pool: &ExprPool) -> ExprId {
    match pool.get(expr) {
        ExprData::Func { name, args }
            if args.len() == 1
                && matches!(name.as_str(), "Si" | "Shi" | "fresnels" | "fresnelc")
                && is_zero(simplify(args[0], pool).value, pool) =>
        {
            pool.integer(0_i32)
        }
        ExprData::Func { name, args } => pool.func(
            name,
            args.iter()
                .map(|&a| fold_odd_special_at_zero(a, pool))
                .collect(),
        ),
        ExprData::Add(xs) => pool.add(
            xs.iter()
                .map(|&a| fold_odd_special_at_zero(a, pool))
                .collect(),
        ),
        ExprData::Mul(xs) => pool.mul(
            xs.iter()
                .map(|&a| fold_odd_special_at_zero(a, pool))
                .collect(),
        ),
        ExprData::Pow { base, exp } => pool.pow(
            fold_odd_special_at_zero(base, pool),
            fold_odd_special_at_zero(exp, pool),
        ),
        _ => expr,
    }
}

/// What a root of the integrand's denominator is, for a non-polynomial
/// numerator. See [`interior_singularity`].
enum DenominatorRoot {
    /// The integrand has a finite limit there, or is bounded by `C·|x − r|^{−β}`
    /// with `β < 1` (an integrable singularity); either way `F` is continuous at
    /// `r` and the FTC applies.
    Removable,
    /// The numerator has a finite non-zero limit there, so the integrand
    /// behaves like `c/(x−a)^k` with `k ≥ 1` and the integral diverges.
    Pole,
    /// Neither could be established.
    Undecided,
}

/// Classify the denominator root isolated by `interval` (only exact rational
/// roots are decided; an irrational root is `Undecided`).
#[allow(clippy::too_many_arguments)]
fn classify_denominator_root(
    integrand: ExprId,
    numer: ExprId,
    var: ExprId,
    interval: &crate::poly::RootInterval,
    lo: f64,
    hi: f64,
    pool: &ExprPool,
) -> DenominatorRoot {
    use crate::calculus::LimitDirection;
    if interval.lo != interval.hi {
        return DenominatorRoot::Undecided;
    }
    let r = interval.lo.to_f64();
    let point = super::risch::poly_rde::rational_to_expr(&interval.lo, pool);
    // Approach from inside the interval at an endpoint.
    let direction = if r <= lo {
        LimitDirection::Plus
    } else if r >= hi {
        LimitDirection::Minus
    } else {
        LimitDirection::Bidirectional
    };
    let finite_value = |e: ExprId| -> Option<f64> {
        let l = crate::calculus::limit(e, var, point, direction, pool).ok()?;
        if mentions_var(l, var, pool) || expr_is_non_finite(l, pool) {
            return None;
        }
        crate::eval::eval_f64(l, pool, &HashMap::new())
            .ok()
            .filter(|v| v.is_finite())
    };
    if finite_value(integrand).is_some() {
        return DenominatorRoot::Removable;
    }
    // Integrable: `|x − r|^β·f` stays bounded for some `β < 1` on every side
    // the interval approaches `r` from, so `|f| ≤ C·|x − r|^{−β}` there
    // (`√x/x = x^{−1/2}` at 0). The FTC then applies: `F` is continuous at `r`.
    let one_side = |dir: LimitDirection| -> bool {
        let dist = match dir {
            LimitDirection::Minus => {
                pool.add(vec![point, pool.mul(vec![pool.integer(-1_i32), var])])
            }
            _ => pool.add(vec![var, pool.mul(vec![pool.integer(-1_i32), point])]),
        };
        [(1, 2), (2, 3), (3, 4)].iter().any(|&(p, q)| {
            let weighted = pool.mul(vec![pool.pow(dist, pool.rational(p, q)), integrand]);
            crate::calculus::limit(weighted, var, point, dir, pool)
                .ok()
                .filter(|l| !mentions_var(*l, var, pool) && !expr_is_non_finite(*l, pool))
                .and_then(|l| crate::eval::eval_f64(l, pool, &HashMap::new()).ok())
                .is_some_and(|v| v.is_finite())
        })
    };
    let integrable = match direction {
        LimitDirection::Bidirectional => {
            one_side(LimitDirection::Plus) && one_side(LimitDirection::Minus)
        }
        d => one_side(d),
    };
    if integrable {
        return DenominatorRoot::Removable;
    }
    match finite_value(numer) {
        Some(v) if v != 0.0 => DenominatorRoot::Pole,
        _ => DenominatorRoot::Undecided,
    }
}

/// Evaluate the antiderivative `f` at `bound` for the FTC difference.
///
/// For a finite `bound`, this is plain substitution. For `bound == +∞` (or
/// `-∞`, represented as `(-1)·(+∞)` per [`ExprPool::pos_infinity`]'s
/// documented convention), the value is `lim_{var→bound} f`, computed via
/// [`crate::calculus::limit`]. A limit that cannot be determined (or one that
/// is itself non-finite, i.e. the integral diverges) is reported as
/// [`IntegrationError::NotImplemented`] — never silently substituted as if `∞`
/// were an ordinary symbol.
///
/// # Why the "still mentions `var`" check exists
///
/// [`crate::calculus::limit`] is not total: for shapes no rule matches it can
/// return `Ok(expr)` with the input **unchanged** rather than erroring. For a
/// [`ExprData::RootSum`] antiderivative — what Lazard–Rioboo–Trager produces
/// for an irreducible denominator of degree ≥ 3, e.g. `∫ dx/(x⁴+1)` — that is
/// exactly what happened: `lim_{x→+∞} RootSum(…, x)` and
/// `lim_{x→−∞} RootSum(…, x)` both came back as the *same* expression, still
/// containing `x`, so the FTC difference `F(+∞) − F(−∞)` cancelled
/// syntactically to a confident, silent, wrong `0`
/// (`∫_{-∞}^{∞} dx/(x⁴+1)` "=" `0`, true value `π/√2`).
///
/// A limit whose value still depends on the variable being sent to infinity is
/// not a limit; it is an unevaluated request. It must never be substituted
/// into the FTC difference.
/// `abs(c)` → `±c` for every `abs` whose argument evaluates to a non-zero
/// real number (no free symbol): the bound values of a `log|a|` antiderivative.
fn fold_abs_of_constants(e: ExprId, pool: &ExprPool) -> ExprId {
    fn walk(e: ExprId, pool: &ExprPool, changed: &mut bool) -> ExprId {
        match pool.get(e) {
            ExprData::Func { name, args } if name == "abs" && args.len() == 1 => {
                let a = walk(args[0], pool, changed);
                match crate::jit::eval_interp(a, &HashMap::new(), pool) {
                    Some(v) if v.is_finite() && v.abs() > 1e-12 => {
                        *changed = true;
                        if v > 0.0 {
                            a
                        } else {
                            pool.mul(vec![pool.integer(-1_i32), a])
                        }
                    }
                    _ => pool.func("abs", vec![a]),
                }
            }
            ExprData::Func { name, args } => {
                pool.func(name, args.iter().map(|&a| walk(a, pool, changed)).collect())
            }
            ExprData::Add(args) => pool.add(args.iter().map(|&a| walk(a, pool, changed)).collect()),
            ExprData::Mul(args) => pool.mul(args.iter().map(|&a| walk(a, pool, changed)).collect()),
            ExprData::Pow { base, exp } => {
                pool.pow(walk(base, pool, changed), walk(exp, pool, changed))
            }
            _ => e,
        }
    }
    let mut changed = false;
    let out = walk(e, pool, &mut changed);
    if changed {
        simplify(out, pool).value
    } else {
        e
    }
}

fn eval_bound(
    f: ExprId,
    var: ExprId,
    bound: ExprId,
    side: Option<Side>,
    pool: &ExprPool,
) -> Result<ExprId, IntegrationError> {
    if is_infinite_bound(bound, pool) {
        let lim = crate::calculus::limit(
            f,
            var,
            bound,
            crate::calculus::LimitDirection::Bidirectional,
            pool,
        )
        // The limit of a sum is the sum of the limits when every one of them
        // exists and is finite. `e^{−k_e t}/k_e − e^{−k_a t}/k_a` (the Bateman
        // AUC) failed as a whole with E-LIMIT-005 while each decay alone is
        // routine; `termwise_limit` accepts only the all-finite case.
        .or_else(|e| super::prenorm::termwise_limit(f, var, bound, pool).ok_or(e))
        .or_else(|e| log_polynomial_limit(f, var, bound, pool).ok_or(e))
        .map(|l| super::prenorm::resolve_zero_powers(l, pool))
        .map_err(|e| {
            // When the limit failed for want of a stated fact about a free
            // parameter, say which one: "no rule applies" sends the caller off
            // to rewrite an integral that is already in the right form.
            let missing = match crate::calculus::limits::last_missing_assumption() {
                Some(m) => format!(" — {m}"),
                None => String::new(),
            };
            IntegrationError::NotImplemented(format!(
                "improper integral with an infinite bound: lim_{{{}→{}}} {} : {e}{missing}",
                pool.display(var),
                pool.display(bound),
                pool.display(f),
            ))
        })?;
        // The limit was not *established*: `limit` handed the expression back
        // with `var` still in it. Substituting that into `F(b) - F(a)` makes
        // the two ends cancel to `0` — a wrong answer with no warning. Decline.
        if mentions_var(lim, var, pool) {
            return Err(IntegrationError::NotImplemented(format!(
                "improper integral with an infinite bound: lim_{{{}→{}}} {} could not be \
                 established — it reduced to {}, which still depends on {}. An unevaluated \
                 limit must not be substituted into the fundamental-theorem difference \
                 (both ends would cancel to a finite-looking but meaningless value)",
                pool.display(var),
                pool.display(bound),
                pool.display(f),
                pool.display(lim),
                pool.display(var),
            )));
        }
        // The antiderivative diverges at this bound (the limit is itself `±∞`,
        // or — for forms `limit` cannot fully reduce — contains a residual
        // `0^{negative}` pole artifact). Either way the *definite* integral is
        // divergent or beyond what can be certified here: error rather than
        // feeding `∞`/an unresolved pole into the FTC subtraction, which would
        // simplify into a finite-looking (but meaningless) value.
        if expr_is_non_finite(lim, pool) {
            return Err(IntegrationError::NotImplemented(format!(
                "improper integral with an infinite bound: lim_{{{}→{}}} {} = {} is not finite (the improper integral may diverge)",
                pool.display(var),
                pool.display(bound),
                pool.display(f),
                pool.display(lim),
            )));
        }
        return Ok(lim);
    }
    // `0^{n+1}` at a bound of `x^{n+1}/(n+1)` is `0` once `n + 1 > 0` is
    // established; left alone it reads as an unresolved pole downstream.
    let substituted = fold_odd_special_at_zero(
        super::prenorm::resolve_zero_powers(subs_var(f, var, bound, pool), pool),
        pool,
    );
    // `log|x|` at `x = 2` is `log(abs(2))`: fold `|c|` of a numeric constant.
    let substituted = fold_abs_of_constants(substituted, pool);
    // What is left is a `0^e` whose exponent's sign is not established: `0` for
    // `e > 0`, a pole for `e < 0`. `∫₀¹ xⁿ dx` with nothing known about `n`
    // used to come back carrying `0^{n+1}` as though it were a value.
    if let Some(e) = super::prenorm::unresolved_zero_power(substituted, pool) {
        return Err(IntegrationError::NotImplemented(format!(
            "the antiderivative {} at the endpoint {} = {} contains 0^({}), which is 0 when {} > 0 \
             and a pole otherwise; the sign of the exponent is not established — declare the \
             parameter Positive or assume it",
            pool.display(f),
            pool.display(var),
            pool.display(bound),
            pool.display(e),
            pool.display(e),
        )));
    }
    // An antiderivative with a removable singularity at the endpoint —
    // `σ·(4πσ)^{−1/2}·√(4πσ)`, which is `σ` — substitutes to a `0^{negative}`
    // artifact (`0·0^{−1/2}`), which is not a value, and which the finiteness
    // gates downstream do not see when the other bound is symbolic. The
    // endpoint value is the limit from inside the interval (two-sided when the
    // side is not known); a limit that is not established, or not finite, is a
    // refusal.
    if !expr_is_non_finite(f, pool) && endpoint_value_is_singular(substituted, pool) {
        let dir = match side {
            Some(Side::Above) => crate::calculus::LimitDirection::Plus,
            Some(Side::Below) => crate::calculus::LimitDirection::Minus,
            None => crate::calculus::LimitDirection::Bidirectional,
        };
        // `b^p·b^q = b^{p+q}` on the principal branch for `b ≠ 0`, so merging
        // powers of one base changes nothing near the endpoint and lets the
        // limit see `σ·(4πσ)^0 = σ`.
        let merged = simplify(merge_like_powers(f, pool), pool).value;
        // The limit engine is not trusted with `Ei`/`Ci`/`Chi`/`li` at their
        // logarithmic singular points (it takes `k·(Ei(2·log x) − Ei(log x))`
        // to `0` at `x → 1`; the limit is `k·log 2`): only the exact
        // regrouping below may evaluate those.
        let lim = if special_singular_node(substituted, pool) {
            singular_part_limit(f, var, bound, dir, pool)
                .ok_or(crate::calculus::LimitError::Unsupported)
        } else {
            crate::calculus::limit(f, var, bound, dir, pool)
                .or_else(|e| crate::calculus::limit(merged, var, bound, dir, pool).map_err(|_| e))
                .or_else(|e| singular_part_limit(f, var, bound, dir, pool).ok_or(e))
        };
        // A trip inside `limit` is a trip, not a failed limit.
        if let Some(stop) = crate::budget::tripped() {
            return Err(stop.into());
        }
        let lim = lim.map(|l| super::prenorm::resolve_zero_powers(l, pool));
        return match lim {
            // The checks the substituted value gets below apply to a limit
            // too: it must not still mention `var` (the `RootSum` no-op
            // substitution), must be finite, and must not sit on a pole of
            // `tan`/`cot`/`sec`/`csc`.
            Ok(l)
                if !mentions_var(l, var, pool)
                    && !expr_is_non_finite(l, pool)
                    && !crate::calculus::trig_pole::contains_trig_pole(l, pool) =>
            {
                Ok(l)
            }
            Ok(l) => Err(IntegrationError::NotImplemented(format!(
                "the antiderivative {} is singular at the endpoint {} = {} (substitution gives \
                 {}) and its limit there, {}, is not a finite value; declining",
                pool.display(f),
                pool.display(var),
                pool.display(bound),
                pool.display(substituted),
                pool.display(l),
            ))),
            Err(e) => Err(IntegrationError::NotImplemented(format!(
                "the antiderivative {} is singular at the endpoint {} = {} (substitution gives \
                 {}), and its limit there could not be established ({e}); declining rather \
                 than returning the substituted form",
                pool.display(f),
                pool.display(var),
                pool.display(bound),
                pool.display(substituted),
            ))),
        };
    }
    // `kernel::subs` does not descend into a `RootSum` node: its `poly`/`body`
    // children are not visited, so substituting into a `RootSum` antiderivative
    // is a **silent no-op**. `F(b)` and `F(a)` then come back as the *same*
    // expression and their difference is `0` for any bounds at all —
    // `∫_0^1 dx/(x⁴+1)` "=" 0, true value ≈ 0.8669. Catch it here: after
    // substituting for `var`, the value cannot still mention `var`.
    if !mentions_var(bound, var, pool) && mentions_var(substituted, var, pool) {
        return Err(IntegrationError::NotImplemented(format!(
            "the antiderivative {} could not be evaluated at {} = {}: the substituted value {} \
             still depends on {}, so F(b) - F(a) would cancel to a finite-looking but \
             meaningless number",
            pool.display(f),
            pool.display(var),
            pool.display(bound),
            pool.display(substituted),
            pool.display(var),
        )));
    }
    // Substitution that lands on a pole of `tan`/`cot`/`sec`/`csc` (the
    // `tan(x/2)` of a Weierstrass antiderivative at `x = π`, the `tan x` of a
    // `t = tan x` reduction at `π/2`) is not a value — `tan(π/2)` evaluates in
    // `f64` to `1.6e16` and so passes for finite. The endpoint value is the
    // one-sided limit from inside the interval; when that cannot be
    // established, refuse.
    if crate::calculus::trig_pole::contains_trig_pole(substituted, pool) {
        let value =
            side.and_then(|s| crate::calculus::trig_pole::one_sided_value(f, var, bound, s, pool));
        return match value {
            Some(v) => Ok(super::elliptic_trig::reduce_elliptic_amplitudes(v, pool)),
            None => Err(IntegrationError::NotImplemented(format!(
                "the antiderivative {} is singular at the endpoint {} = {} (substitution gives \
                 {}, a pole of a trigonometric function), and its one-sided limit from inside \
                 the interval could not be established; declining rather than evaluating it \
                 at the pole",
                pool.display(f),
                pool.display(var),
                pool.display(bound),
                pool.display(substituted),
            ))),
        };
    }
    Ok(super::elliptic_trig::reduce_elliptic_amplitudes(
        substituted,
        pool,
    ))
}

/// A rational constant in `f` that can only have come from lifting an `f64`
/// (`rug::Rational::from_f64`): a power-of-two denominator above `2³²` — or a
/// float node — that the integrand itself does not contain.
fn float_lifted_constant(f: ExprId, integrand: ExprId, pool: &ExprPool) -> Option<ExprId> {
    fn collect(e: ExprId, pool: &ExprPool, out: &mut Vec<ExprId>, seen: &mut HashSet<ExprId>) {
        if !seen.insert(e) {
            return;
        }
        match pool.get(e) {
            ExprData::Rational(r) => {
                let d = r.0.denom();
                if d.is_power_of_two() && d.significant_bits() > 32 {
                    out.push(e);
                }
            }
            ExprData::Float(_) => out.push(e),
            ExprData::Add(xs) | ExprData::Mul(xs) | ExprData::Func { args: xs, .. } => {
                for x in xs {
                    collect(x, pool, out, seen);
                }
            }
            ExprData::Pow { base, exp } => {
                collect(base, pool, out, seen);
                collect(exp, pool, out, seen);
            }
            ExprData::RootSum { poly, body, .. } => {
                collect(poly, pool, out, seen);
                collect(body, pool, out, seen);
            }
            ExprData::Piecewise { branches, default } => {
                for (c, v) in branches {
                    collect(c, pool, out, seen);
                    collect(v, pool, out, seen);
                }
                collect(default, pool, out, seen);
            }
            _ => {}
        }
    }
    let mut in_f = Vec::new();
    collect(f, pool, &mut in_f, &mut HashSet::new());
    if in_f.is_empty() {
        return None;
    }
    let mut in_integrand = Vec::new();
    collect(integrand, pool, &mut in_integrand, &mut HashSet::new());
    if !in_integrand.is_empty() {
        // The caller brought binary fractions (or floats) of their own; the
        // antiderivative's are then not evidence of a lift.
        return None;
    }
    in_f.first().copied()
}

/// Points strictly inside `(lo, hi)` where a `tan`/`cot`/`sec`/`csc` inside
/// `f` has a pole, as exact expressions with their numeric values, sorted.
///
/// Only arguments linear in `var` with a numeric slope and offset are located;
/// an argument this cannot place leaves the list empty, and the caller falls
/// back to the whole-interval checks, which refuse a jump they detect.
fn substitution_pole_points(
    f: ExprId,
    var: ExprId,
    lo: f64,
    hi: f64,
    pool: &ExprPool,
) -> Vec<(ExprId, f64)> {
    const MAX_POINTS: usize = 64;
    fn args_of(e: ExprId, var: ExprId, pool: &ExprPool, out: &mut Vec<(String, ExprId)>) {
        match pool.get(e) {
            ExprData::Func { name, args } => {
                if args.len() == 1
                    && matches!(name.as_str(), "tan" | "cot" | "sec" | "csc")
                    && mentions_var(args[0], var, pool)
                {
                    out.push((name.clone(), args[0]));
                }
                for a in args {
                    args_of(a, var, pool, out);
                }
            }
            ExprData::Add(xs) | ExprData::Mul(xs) => {
                for x in xs {
                    args_of(x, var, pool, out);
                }
            }
            ExprData::Pow { base, exp } => {
                args_of(base, var, pool, out);
                args_of(exp, var, pool, out);
            }
            _ => {}
        }
    }
    let mut found = Vec::new();
    args_of(f, var, pool, &mut found);
    found.sort();
    found.dedup();
    let pi = pool.symbol("pi", crate::kernel::Domain::Real);
    let num =
        |e: ExprId| crate::jit::eval_interp(e, &HashMap::new(), pool).filter(|v| v.is_finite());
    let pi_f = std::f64::consts::PI;
    let tol = 1e-12 * (hi - lo);
    let mut points: Vec<(ExprId, f64)> = Vec::new();
    for (name, u) in found {
        // u = α·var + β with α, β numeric.
        let Ok(d) = crate::diff::diff(u, var, pool) else {
            return Vec::new();
        };
        let alpha_e = simplify(d.value, pool).value;
        let beta_e = simplify(subs_var(u, var, pool.integer(0_i32), pool), pool).value;
        if mentions_var(alpha_e, var, pool) {
            return Vec::new();
        }
        let (Some(alpha), Some(beta)) = (num(alpha_e), num(beta_e)) else {
            return Vec::new();
        };
        if alpha == 0.0 {
            return Vec::new();
        }
        // Poles at u = (j + c)·π: c = 1/2 for tan/sec, 0 for cot/csc.
        let half = matches!(name.as_str(), "tan" | "sec");
        let c = if half { 0.5 } else { 0.0 };
        let (p, q) = (alpha * lo + beta, alpha * hi + beta);
        let (u_lo, u_hi) = (p.min(q), p.max(q));
        let j_lo = (u_lo / pi_f - c).floor() as i64;
        let j_hi = (u_hi / pi_f - c).ceil() as i64;
        if j_hi - j_lo > MAX_POINTS as i64 {
            return Vec::new();
        }
        for j in j_lo..=j_hi {
            let x_f = ((c + j as f64) * pi_f - beta) / alpha;
            if !(x_f > lo + tol && x_f < hi - tol) {
                continue;
            }
            if points.iter().any(|&(_, p)| (p - x_f).abs() <= tol) {
                continue;
            }
            let twice = rug::Integer::from(2 * j + i64::from(half));
            let pole = pool.mul(vec![pool.rational(twice, 2), pi]);
            let x_e = simplify(
                pool.mul(vec![
                    pool.add(vec![pole, pool.mul(vec![pool.integer(-1_i32), beta_e])]),
                    pool.pow(alpha_e, pool.integer(-1_i32)),
                ]),
                pool,
            )
            .value;
            points.push((x_e, x_f));
        }
        if points.len() > MAX_POINTS {
            return Vec::new();
        }
    }
    points.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
    points
}

/// True when `expr` is (or contains) `±∞` (the canonical [`ExprPool::pos_infinity`]
/// symbol) or an unresolved `0^{negative integer}` pole artifact — i.e. is not a
/// finite value, so it must not be used as an endpoint in the FTC subtraction.
/// Merge, in every product, the powers of one base with rational exponents
/// (`sqrt(b)` read as `b^{1/2}`): `b^p·b^q → b^{p+q}`.  Exact on the principal
/// branch wherever `b ≠ 0`, since both sides are `exp((p+q)·Log b)`.  Only
/// non-numeric bases that occur more than once in one product are touched;
/// every other factor keeps its spelling.
fn merge_like_powers(e: ExprId, pool: &ExprPool) -> ExprId {
    match pool.get(e) {
        ExprData::Mul(orig) => {
            let args: Vec<ExprId> = orig.iter().map(|&a| merge_like_powers(a, pool)).collect();
            // (base, summed exponent, the original factors) in first-seen order.
            let mut groups: Vec<(ExprId, rug::Rational, Vec<ExprId>)> = Vec::new();
            let mut rest = Vec::new();
            for &a in &args {
                let (base, exp) = match pool.get(a) {
                    ExprData::Pow { base, exp } => match pool.get(exp) {
                        ExprData::Integer(n) => (base, rug::Rational::from(n.0.clone())),
                        ExprData::Rational(r) => (base, r.0.clone()),
                        _ => {
                            rest.push(a);
                            continue;
                        }
                    },
                    ExprData::Func { name, args } if name == "sqrt" && args.len() == 1 => {
                        (args[0], rug::Rational::from((1, 2)))
                    }
                    _ => (a, rug::Rational::from(1)),
                };
                // Numeric bases are left as written (`√2·2⁻¹ᐟ²` is a spelling
                // choice, not a removable singularity), and a literal `0`
                // base is never nonzero: `0^{-1/2}·√0` is a pole artifact.
                if matches!(pool.get(base), ExprData::Integer(_) | ExprData::Rational(_)) {
                    rest.push(a);
                    continue;
                }
                match groups.iter_mut().find(|(b, _, _)| *b == base) {
                    Some(slot) => {
                        slot.1 += exp;
                        slot.2.push(a);
                    }
                    None => groups.push((base, exp, vec![a])),
                }
            }
            if groups.iter().all(|(_, _, f)| f.len() == 1) {
                // Nothing to merge here: keep the product as written.
                return if args == orig { e } else { pool.mul(args) };
            }
            for (b, q, factors) in groups {
                if factors.len() == 1 {
                    rest.extend(factors);
                    continue;
                }
                if q == 0 {
                    continue;
                }
                let exp = if *q.denom() == 1 {
                    pool.integer(q.numer().clone())
                } else {
                    pool.rational(q.numer().clone(), q.denom().clone())
                };
                rest.push(if q == 1 { b } else { pool.pow(b, exp) });
            }
            pool.mul(rest)
        }
        ExprData::Add(orig) => {
            let args: Vec<ExprId> = orig.iter().map(|&a| merge_like_powers(a, pool)).collect();
            if args == orig {
                e
            } else {
                pool.add(args)
            }
        }
        _ => e,
    }
}

/// The endpoint value of `f` when its whole limit is out of the limit
/// engine's reach but its singular part is not.  `f` is expanded into
/// summands (an exact rewrite); the summands that are finite at `bound` are
/// substituted; the singular ones are regrouped and only their combination is
/// handed to the limit engine:
///
/// * summands `cᵢ·L` sharing one singular factor `L` become `(Σcᵢ)·L`
///   (`−log(x(1−x)) + x·log(x(1−x)) = (x − 1)·log(x(1−x))` at `x → 1`);
/// * `c·Ei(w)` with a constant (`var`-free) `c` and `w → 0`, both provably
///   real — on the real line
///   `Ei(w) = γ + log|w| + A(w)` with `A` entire and `A(0) = 0` — becomes
///   `c·log|w|` when the constants `c` sum to zero (the `γ` terms cancel and
///   the `A` terms vanish), and `li(w) = Ei(log w)` with `w → 1` likewise
///   (`Ei(x) − Ei(−x) → log|x| − log|−x| = 0`).  `Ci`/`Chi` are not treated
///   so: off the positive axis they carry an `iπ` that need not cancel.
///
/// `None` unless the limit engine establishes the regrouped limit.
fn singular_part_limit(
    f: ExprId,
    var: ExprId,
    bound: ExprId,
    dir: crate::calculus::LimitDirection,
    pool: &ExprPool,
) -> Option<ExprId> {
    let expanded = simplify_expanded(f, pool).value;
    let terms = match pool.get(expanded) {
        ExprData::Add(ts) => ts,
        _ => vec![expanded],
    };
    let at = |e: ExprId| subs_var(e, var, bound, pool);
    let mut finite = Vec::new();
    // (singular factor, coefficients) in first-seen order.
    let mut by_factor: Vec<(ExprId, Vec<ExprId>)> = Vec::new();
    let mut log_parts = Vec::new();
    let mut log_terms: Vec<(ExprId, ExprId)> = Vec::new();
    let mut other = Vec::new();
    for t in terms {
        if !endpoint_value_is_singular(at(t), pool) {
            finite.push(at(t));
            continue;
        }
        let factors = match pool.get(t) {
            ExprData::Mul(fs) => fs,
            _ => vec![t],
        };
        let (sing, coeff): (Vec<ExprId>, Vec<ExprId>) = factors
            .iter()
            .partition(|&&g| endpoint_value_is_singular(at(g), pool));
        if sing.len() != 1 {
            other.push(t);
            continue;
        }
        let c = match coeff.len() {
            0 => pool.integer(1_i32),
            1 => coeff[0],
            _ => pool.mul(coeff.clone()),
        };
        let l = sing[0];
        // `Ei`/`li` singular factor with a constant (`var`-free) coefficient.
        // The identity `Ei(w) = γ + log|w| + A(w)` holds for *real* `w` only
        // (`Ei(iy) − Ei(−iy) → iπ`, not `0`), so `w` — for `li(u)`, `u`, which
        // is near `1 > 0` at the endpoint; for a `log u` factor of `w`, `u`
        // real with a positive endpoint value — and `c` must be provably real;
        // otherwise the factor stays in the group and the route refuses.
        let real = |e: ExprId| crate::simplify::rules::is_provably_real(e, pool, 32);
        // `log u` is real near the endpoint when `u` is provably real and its
        // endpoint value is a positive number (`Ei(2·log x)` at `x = 1`).
        let real_log = |u: ExprId| {
            real(u)
                && match pool.get(simplify(at(u), pool).value) {
                    ExprData::Integer(n) => n.0 > 0,
                    ExprData::Rational(r) => r.0 > 0,
                    _ => false,
                }
        };
        let real_near = |w: ExprId| {
            real(w)
                || match pool.get(w) {
                    ExprData::Func { name, args } if name == "log" && args.len() == 1 => {
                        real_log(args[0])
                    }
                    ExprData::Mul(fs) => fs.iter().all(|&g| {
                        real(g)
                            || matches!(pool.get(g), ExprData::Func { name, args }
                                if name == "log" && args.len() == 1 && real_log(args[0]))
                    }),
                    _ => false,
                }
        };
        let log_arg = match pool.get(l) {
            ExprData::Func { name, args } if args.len() == 1 => match name.as_str() {
                "Ei" if real_near(args[0]) => Some(args[0]),
                "li" if real(args[0]) => Some(pool.func("log", vec![args[0]])),
                _ => None,
            },
            _ => None,
        };
        if let Some(w) = log_arg.filter(|_| is_free_of(c, var, pool) && real(c)) {
            if simplify(at(w), pool).value == pool.integer(0_i32) {
                log_terms.push((c, w));
                log_parts
                    .push(pool.mul(vec![c, pool.func("log", vec![pool.func("abs", vec![w])])]));
                continue;
            }
        }
        match by_factor.iter_mut().find(|(g, _)| *g == l) {
            Some(slot) => slot.1.push(c),
            None => by_factor.push((l, vec![c])),
        }
    }
    if !log_terms.is_empty() {
        let weight = simplify(pool.add(log_terms.iter().map(|&(c, _)| c).collect()), pool).value;
        if weight != pool.integer(0_i32) {
            return None;
        }
    }
    // `Σ cᵢ·log|wᵢ|` with every `wᵢ = qᵢ·w₀` for rational `qᵢ` and `Σ cᵢ = 0`
    // is the constant `Σ cᵢ·log|qᵢ|` — exactly, with no limit to take
    // (`li(x²) − li(x)` at `x = 1`: `log 2`).
    let mut singular = match log_constant(&log_terms, pool) {
        Some(c) => {
            finite.push(c);
            Vec::new()
        }
        None => log_parts,
    };
    singular.extend(other);
    for (l, cs) in by_factor {
        singular.push(pool.mul(vec![simplify(pool.add(cs), pool).value, l]));
    }
    // What is left for the limit engine must not hold a special function at
    // its singular point (see `eval_bound`).
    if singular.iter().any(|&g| special_singular_node(at(g), pool)) {
        return None;
    }
    let lim = if singular.is_empty() {
        pool.integer(0_i32)
    } else {
        let group = simplify(pool.add(singular), pool).value;
        crate::calculus::limit(group, var, bound, dir, pool).ok()?
    };
    let value = simplify(pool.add(vec![pool.add(finite), lim]), pool).value;
    (!mentions_var(value, var, pool) && !expr_is_non_finite(value, pool)).then_some(value)
}

/// Whether `e` holds `Ei`, `Ci`, `Chi` or `li` at its logarithmic singular
/// point (argument simplifying to `0`, resp. `1` for `li`).
fn special_singular_node(e: ExprId, pool: &ExprPool) -> bool {
    match pool.get(e) {
        ExprData::Func { name, args } => {
            (args.len() == 1
                && matches!(name.as_str(), "Ei" | "Ci" | "Chi" | "li")
                && expr_is_non_finite(pool.func(&name, vec![simplify(args[0], pool).value]), pool))
                || args.iter().any(|&a| special_singular_node(a, pool))
        }
        ExprData::Add(ts) | ExprData::Mul(ts) => ts.iter().any(|&t| special_singular_node(t, pool)),
        ExprData::Pow { base, exp } => {
            special_singular_node(base, pool) || special_singular_node(exp, pool)
        }
        _ => false,
    }
}

/// `Σ cᵢ·log|wᵢ|` as a constant when every `wᵢ` is a rational multiple
/// `qᵢ·w₀` of the first and `Σ cᵢ = 0`: then it is `Σ cᵢ·log|qᵢ|`.
fn log_constant(terms: &[(ExprId, ExprId)], pool: &ExprPool) -> Option<ExprId> {
    let &(_, w0) = terms.first()?;
    let mut parts = Vec::new();
    for (c, w) in terms {
        let q = simplify(pool.mul(vec![*w, pool.pow(w0, pool.integer(-1_i32))]), pool).value;
        let q = match pool.get(q) {
            ExprData::Integer(n) => rug::Rational::from(n.0.clone()),
            ExprData::Rational(r) => r.0.clone(),
            _ => return None,
        };
        if q == 0 {
            return None;
        }
        let q = q.abs();
        if q != 1 {
            let qe = pool.rational(q.numer().clone(), q.denom().clone());
            parts.push(pool.mul(vec![*c, pool.func("log", vec![qe])]));
        }
    }
    Some(match parts.len() {
        0 => pool.integer(0_i32),
        _ => simplify(pool.add(parts), pool).value,
    })
}

/// Whether some summand of an endpoint substitution, simplified on its own, is
/// not a finite value.  Termwise and before the summands are combined: in
/// `Ei(0) − Ei(0)` (`F(0)` of `Ei(−x) − Ei(−2x)`) each term is `−∞` and the
/// simplified sum is a meaningless `0`.
fn endpoint_value_is_singular(substituted: ExprId, pool: &ExprPool) -> bool {
    expr_is_non_finite(simplify(substituted, pool).value, pool) || singular_node(substituted, pool)
}

/// [`endpoint_value_is_singular`] on every node: each summand of every sum
/// (wherever it is nested — `k·(Ei(log 1) − Ei(2·log 1))`) simplified on its
/// own, and every logarithmic-singular function whose simplified argument is
/// its singular point (`Ei(log 1)` is `Ei(0)`).
fn singular_node(e: ExprId, pool: &ExprPool) -> bool {
    match pool.get(e) {
        ExprData::Add(ts) => ts
            .iter()
            .any(|&t| expr_is_non_finite(simplify(t, pool).value, pool) || singular_node(t, pool)),
        ExprData::Mul(ts) => ts.iter().any(|&t| singular_node(t, pool)),
        ExprData::Pow { base, exp } => {
            is_zero_power_pole(simplify(base, pool).value, exp, pool)
                || singular_node(base, pool)
                || singular_node(exp, pool)
        }
        ExprData::Func { name, args } => {
            let at_point = args.len() == 1
                && matches!(name.as_str(), "log" | "Ei" | "Ci" | "Chi" | "li")
                && expr_is_non_finite(pool.func(&name, vec![simplify(args[0], pool).value]), pool);
            at_point || args.iter().any(|&a| singular_node(a, pool))
        }
        _ => false,
    }
}

/// `0^e` with a literal negative exponent, integer or rational: a pole, not a
/// value (`0^(−1/2)` as much as `0^(−1)`).
fn is_zero_power_pole(base: ExprId, exp: ExprId, pool: &ExprPool) -> bool {
    let zero_base = matches!(pool.get(base), ExprData::Integer(b) if b.0 == 0);
    zero_base
        && match pool.get(exp) {
            ExprData::Integer(n) => n.0 < 0,
            ExprData::Rational(r) => r.0 < 0,
            _ => false,
        }
}

fn expr_is_non_finite(expr: ExprId, pool: &ExprPool) -> bool {
    if expr == pool.pos_infinity() {
        return true;
    }
    match pool.get(expr) {
        ExprData::Pow { base, exp } => {
            if is_zero_power_pole(base, exp, pool) {
                return true;
            }
            expr_is_non_finite(base, pool) || expr_is_non_finite(exp, pool)
        }
        ExprData::Add(xs) | ExprData::Mul(xs) => xs.iter().any(|x| expr_is_non_finite(*x, pool)),
        // Logarithmic singularities at a literal point: `log(0)`, `Ei(0)`,
        // `Ci(0)`, `Chi(0)` are `−∞` and `li(1)` is `−∞` — what `F(a)` of such an
        // antiderivative substitutes to (`∫₀ᵗ dx/x` came back as
        // `log(t) − log(0)`). `Si(0)`, `Shi(0)` and `li(0)` are finite (`0`).
        ExprData::Func { name, args }
            if args.len() == 1
                && match (name.as_str(), pool.get(args[0])) {
                    ("log" | "Ei" | "Ci" | "Chi", ExprData::Integer(z)) => z.0 == 0,
                    ("li", ExprData::Integer(z)) => z.0 == 1,
                    _ => false,
                } =>
        {
            true
        }
        ExprData::Func { args, .. } => args.iter().any(|a| expr_is_non_finite(*a, pool)),
        // `RootSum` and `Piecewise` bind or branch over sub-expressions that
        // the arms above never reach. Not descending here let an `∞` hide
        // inside a `RootSum` body and reach the FTC subtraction.
        ExprData::RootSum { poly, body, .. } => {
            expr_is_non_finite(poly, pool) || expr_is_non_finite(body, pool)
        }
        ExprData::Piecewise { branches, default } => {
            branches
                .iter()
                .any(|(c, v)| expr_is_non_finite(*c, pool) || expr_is_non_finite(*v, pool))
                || expr_is_non_finite(default, pool)
        }
        _ => false,
    }
}

/// True when `expr` mentions `var` anywhere, **including** inside binding and
/// branching nodes (`RootSum`, `Piecewise`, `Predicate`, `Forall`/`Exists`,
/// `BigO`) — the negation of [`is_free_of`], which now shares its walker.
///
/// Used on the improper-integral path, where "does the value still depend on
/// the variable?" decides between a real answer and a silent wrong one, so it
/// must never under-report a dependence. Bound variables shadow: a `RootSum`
/// whose own root variable happens to be `var` does not count as a dependence
/// in its body (only in its defining polynomial).
fn mentions_var(expr: ExprId, var: ExprId, pool: &ExprPool) -> bool {
    crate::kernel::subs::mentions_var(expr, var, pool)
}

/// True when `bound` is exactly `-∞` — `(-1)·(+∞)`, the documented convention.
fn is_negative_infinity(bound: ExprId, pool: &ExprPool) -> bool {
    bound != pool.pos_infinity() && is_infinite_bound(bound, pool)
}

/// True when `bound` is `+∞` (canonical [`ExprPool::pos_infinity`] symbol) or
/// `-∞` (`(-1)·(+∞)`, the documented convention for limits at minus infinity).
fn is_infinite_bound(bound: ExprId, pool: &ExprPool) -> bool {
    let pos_inf = pool.pos_infinity();
    if bound == pos_inf {
        return true;
    }
    if let ExprData::Mul(args) = pool.get(bound) {
        if args.len() == 2 {
            let m_one = pool.integer(-1_i32);
            return (args[0] == m_one && args[1] == pos_inf)
                || (args[1] == m_one && args[0] == pos_inf);
        }
    }
    false
}

/// Substitute `value` for `var` everywhere in `expr`.
fn subs_var(expr: ExprId, var: ExprId, value: ExprId, pool: &ExprPool) -> ExprId {
    let mut map = HashMap::new();
    map.insert(var, value);
    crate::kernel::subs(expr, &map, pool)
}

// ---------------------------------------------------------------------------
// Non-linear integration by substitution (u-substitution / derivative-divides)
// ---------------------------------------------------------------------------

/// Maximum recursion depth for nested u-substitutions.  The reduced integrand is
/// structurally simpler at each step, but the cap is the hard guarantee against
/// pathological inputs.
const U_SUBST_MAX_DEPTH: u32 = 3;

/// The substitution variable of nesting level `depth`.  Distinct per level: at
/// `depth ≥ 1` the integration variable *is* the outer level's `u`, and reusing
/// its symbol would make every inner `u = g(var)` replace `g` by `var` itself,
/// so no nested substitution could ever apply.
fn usub_symbol(depth: u32, pool: &ExprPool) -> ExprId {
    pool.symbol(format!("__usub_u{depth}"), crate::kernel::Domain::Real)
}

/// Maximum number of candidate inner functions `g` tried per call, so degenerate
/// inputs cannot cause combinatorial blow-up.
const U_SUBST_MAX_CANDIDATES: usize = 12;

/// Recognise `∫ f(g(x))·g'(x) dx` and solve it by `u = g(x)` (the
/// derivative-divides heuristic).
///
/// For each non-trivial inner function `g` (arguments of `Func` nodes, bases of
/// `Pow` nodes, and non-constant factors of a top-level `Mul`), divide the
/// integrand by `g'(x)`.  If the quotient depends on `x` only through `g`, the
/// integral reduces to `∫ (quotient with g↦u) du`, which is integrated
/// recursively and back-substituted (`u ↦ g`).
///
/// Every candidate result is **soundness-gated**: it is returned only when its
/// derivative equals the original integrand (structurally, or to ~1e-7 over
/// several real sample points).  A failing candidate is skipped; if none passes,
/// the function declines with `Ok(None)` and the caller reports its existing
/// error.
///
/// # Why this returns a `Result` and not just an `Option`
///
/// A failing candidate is skipped — but a *budget trip* is not a failing
/// candidate, it is the caller asking the whole call to stop. This loop used to
/// throw both away identically (`let Ok(inner) = … else { continue }`), which
/// silently defeated every cooperative checkpoint below the top level: with
/// `max_steps=2` — enough to clear the two depth-0 checks — a `request_cancel()`
/// or an exhausted wall clock was discarded and the search moved on to the next
/// of up to 12 candidates, each of which could take seconds. `integrate` was
/// therefore only interruptible in its first instants, whatever the binding did
/// about the GIL. A budget error now propagates; everything else still skips.
fn try_u_substitution(
    ctx: &mut IntegrateCtx,
    expr: ExprId,
    var: ExprId,
    pool: &ExprPool,
    depth: u32,
) -> Result<Option<ExprId>, IntegrationError> {
    if depth >= U_SUBST_MAX_DEPTH {
        return Ok(None);
    }

    // Try the integrand as written, and a trig-expanded form (tan → sin·cos⁻¹,
    // etc.) so that `∫ tan x dx` exposes the inner function `g = cos x`.  The
    // soundness gate always checks against the original `expr`.
    let mut variants = vec![expr];
    let expanded = trig_expand(expr, pool);
    if expanded != expr {
        variants.push(expanded);
    }

    // `(g, reduced integrand)` pairs already attempted. The two variants
    // (`expr` and its trig-expanded form) very often reduce to the *same* inner
    // integral under the same `g` — `∫ cos x·sin¹²x/(sin¹⁷x + sin x + 1) dx`
    // reaches `∫ u¹²/(u¹⁷ + u + 1) du` from both — and since `u` is
    // hash-consed, that is literally the same `ExprId`, integrated twice for the
    // same verdict (measured: 5.6 s + 5.5 s of an 11.1 s call). The pair is the
    // key rather than the integrand alone because a different `g` back-
    // substitutes to a different candidate.
    let mut attempted: std::collections::HashSet<(ExprId, ExprId)> =
        std::collections::HashSet::new();

    for &form in &variants {
        let candidates = collect_usub_candidates(form, var, pool);

        for g in candidates.into_iter().take(U_SUBST_MAX_CANDIDATES) {
            // Cooperative checkpoint at the granularity that actually costs
            // something: each surviving candidate runs a full recursive
            // `integrate`, which can take seconds. Checking only at the
            // recursion boundary below is too late — once a budget has tripped,
            // `simplify` stops rewriting, so the candidate's quotient no longer
            // reduces, `is_free_of` rejects it, and it `continue`s without ever
            // reaching that boundary. The search would then run out of
            // candidates and report a *decline* for what is really a
            // cancellation.
            crate::budget::check()?;

            // g must contain var, must not be var itself, and must not be constant.
            if g == var || is_free_of(g, var, pool) {
                continue;
            }

            // g'(x)
            let Ok(dg_raw) = crate::diff::diff(g, var, pool) else {
                continue;
            };
            let dg = simplify(dg_raw.value, pool).value;
            if is_zero(dg, pool) {
                continue;
            }

            // quotient = form / g'.  Distribute the reciprocal over the factors
            // of `dg` (so `x · (2·x)⁻¹` becomes `x · 2⁻¹ · x⁻¹`, which the
            // simplifier cancels to `1/2`; a bare `(2·x)⁻¹` Pow node is not
            // cancelled factor-by-factor).
            let inv = reciprocal(dg, pool);
            let quotient = simplify(pool.mul(vec![form, inv]), pool).value;

            // Replace g with a fresh symbol u and check the quotient depends on
            // x only through g.
            let u = usub_symbol(depth, pool);
            let mut fwd = HashMap::new();
            fwd.insert(g, u);
            let replaced = crate::kernel::subs(quotient, &fwd, pool);
            if !is_free_of(replaced, var, pool) {
                continue;
            }
            if !attempted.insert((g, replaced)) {
                continue; // identical reduced integral, identical verdict
            }

            // Integrate the reduced integrand in u (full pipeline, deeper level).
            // As in the Weierstrass route, a `RootSum` is not worth its
            // Lazard–Rioboo–Trager cost on one of many candidates
            // (`RootSumUse::Discard`, a cost decision).
            let inner = match ctx.with_root_sum(RootSumUse::Discard, |ctx| {
                integrate_inner(ctx, replaced, u, pool, depth + 1)
            }) {
                Ok(inner) => inner,
                // Not this candidate declining — the caller wants out.
                Err(e) if e.is_budget() => return Err(e),
                Err(_) => continue,
            };

            // Back-substitute u ↦ g.
            let mut back = HashMap::new();
            back.insert(u, g);
            let result = simplify(crate::kernel::subs(inner.value, &back, pool), pool).value;

            // Soundness gate: d/dx(result) must equal the original integrand.
            if verify_antiderivative(result, expr, var, pool) {
                return Ok(Some(result));
            }
        }
    }

    Ok(None)
}

/// Rewrite trigonometric functions in terms of `sin`/`cos` (e.g. `tan → sin·cos⁻¹`)
/// using the simplifier's `trig_rules` ruleset, so the derivative-divides search
/// can find inner functions such as `g = cos x` for `∫ tan x dx`.  Returns the
/// rewritten expression (equal to the input when no rule fires).
fn trig_expand(expr: ExprId, pool: &ExprPool) -> ExprId {
    use crate::simplify::engine::{simplify_with, SimplifyConfig};
    use crate::simplify::rulesets::trig_rules;
    let rules = trig_rules();
    simplify_with(expr, pool, &rules, SimplifyConfig::default()).value
}

/// Build `1/expr`, distributing the reciprocal over the factors of a `Mul` and
/// over an existing `Pow` exponent.  This produces a form the simplifier can
/// cancel against the numerator (a bare `Pow{Mul[..], -1}` node is not cancelled
/// factor-by-factor by the rule simplifier).
fn reciprocal(expr: ExprId, pool: &ExprPool) -> ExprId {
    let neg_one = pool.integer(-1_i32);
    match pool.get(expr) {
        ExprData::Mul(args) => {
            let inv_args: Vec<ExprId> = args.iter().map(|&a| reciprocal(a, pool)).collect();
            pool.mul(inv_args)
        }
        ExprData::Pow { base, exp } => {
            let neg_exp = pool.mul(vec![neg_one, exp]);
            pool.pow(base, neg_exp)
        }
        _ => pool.pow(expr, neg_one),
    }
}

/// Collect candidate inner functions `g` for u-substitution, in priority order
/// (larger / more composite candidates first).
fn collect_usub_candidates(expr: ExprId, var: ExprId, pool: &ExprPool) -> Vec<ExprId> {
    let mut out: Vec<ExprId> = Vec::new();
    let mut seen: std::collections::HashSet<ExprId> = std::collections::HashSet::new();

    // Top-level Mul factors (lower priority, appended after structural ones).
    let mut factor_candidates: Vec<ExprId> = Vec::new();
    if let ExprData::Mul(args) = pool.get(expr) {
        for &a in &args {
            if a != var && !is_free_of(a, var, pool) && seen.insert(a) {
                factor_candidates.push(a);
            }
        }
    }

    collect_usub_inner(expr, var, pool, &mut out, &mut seen);

    // Hyperexponential generators `exp(η)` as substitution candidates.
    //
    // `collect_usub_inner` offers `Func` *arguments* and `Pow` *bases*, so an
    // `exp(η)` that is not itself a top-level `Mul` factor is never tried.  That
    // is the whole reason `∫ exp(x)/(exp(x)+1) dx` (where `exp(x)` *is* a
    // top-level factor) and `∫ 1/(1+exp(-x)) dx` (where it is not) behaved
    // differently for what is, up to `t ↦ 1/t`, the same integral.
    //
    // Substituting `t = exp(η)` is the change of variable Bronstein §5.2 makes
    // to turn `∫ R(x, t) dx` into `∫ R(x, t)/(η'·t) dt`; offering the generator
    // here closes the sub-case where that reduced integrand is free of `x`, i.e.
    // a rational function of the generator alone.  It is *not* the full
    // Hermite-reduction path — see the module note in `risch::exp_case`.
    //
    // Appended after the structural candidates so the existing search order (and
    // therefore every answer the search already found) is unchanged.
    for level in super::risch::tower::find_generators(expr, var, pool) {
        if level.is_exp() && seen.insert(level.generator) {
            factor_candidates.push(level.generator);
        }
    }

    // Larger candidates (more nodes) first so we prefer the most composite inner
    // function (e.g. x²+1 over x²).
    out.sort_by_key(|&c| std::cmp::Reverse(node_count(c, pool)));
    out.extend(factor_candidates);
    out
}

/// Recursively gather `Func` arguments and `Pow` bases that contain `var`.
fn collect_usub_inner(
    expr: ExprId,
    var: ExprId,
    pool: &ExprPool,
    out: &mut Vec<ExprId>,
    seen: &mut std::collections::HashSet<ExprId>,
) {
    match pool.get(expr) {
        ExprData::Func { args, .. } => {
            for a in args {
                if a != var && !is_free_of(a, var, pool) && seen.insert(a) {
                    out.push(a);
                }
                collect_usub_inner(a, var, pool, out, seen);
            }
        }
        ExprData::Pow { base, exp } => {
            if base != var && !is_free_of(base, var, pool) && seen.insert(base) {
                out.push(base);
            }
            collect_usub_inner(base, var, pool, out, seen);
            collect_usub_inner(exp, var, pool, out, seen);
        }
        ExprData::Add(args) | ExprData::Mul(args) => {
            for a in args {
                collect_usub_inner(a, var, pool, out, seen);
            }
        }
        _ => {}
    }
}

/// Number of nodes in `expr` (a cheap structural-size proxy), used to order
/// candidates largest-first.
fn node_count(expr: ExprId, pool: &ExprPool) -> usize {
    1 + pool.with(expr, |data| match data {
        ExprData::Add(args) | ExprData::Mul(args) | ExprData::Func { args, .. } => {
            args.iter().map(|&a| node_count(a, pool)).sum::<usize>()
        }
        ExprData::Pow { base, exp } => node_count(*base, pool) + node_count(*exp, pool),
        _ => 0,
    })
}

/// `true` if `expr` is the integer `0`.
fn is_zero(expr: ExprId, pool: &ExprPool) -> bool {
    as_integer(expr, pool) == Some(0)
}

/// Verify exactly that `d/dx(candidate) == integrand` after symbolic
/// simplification.
///
/// This is an in-kernel symbolic check. It does not use numeric sampling and
/// therefore returns `false` when equality cannot be established structurally.
pub fn verify_antiderivative_exact(
    candidate: ExprId,
    integrand: ExprId,
    var: ExprId,
    pool: &ExprPool,
) -> bool {
    let Ok(d_raw) = crate::diff::diff(candidate, var, pool) else {
        return false;
    };
    let d = simplify(d_raw.value, pool).value;
    let neg = pool.mul(vec![pool.integer(-1_i32), integrand]);
    is_zero(simplify(pool.add(vec![d, neg]), pool).value, pool)
}

/// Evidence established by the antiderivative soundness gate.
///
/// Numeric sampling is a useful acceptance screen, but is deliberately distinct
/// from an in-kernel symbolic derivative identity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AntiderivativeVerification {
    /// The symbolic residual `d/dx(candidate) - integrand` simplified to zero.
    Exact,
    /// Several finite floating-point samples agreed, but no exact identity was found.
    Numeric,
}

/// Soundness gate: verify `d/dx(candidate) == integrand`.
///
/// Accepts when `d/dx(candidate) − integrand` simplifies structurally to zero,
/// **or** when a numeric check agrees to ~1e-7 over several real sample points.
/// A `candidate` whose derivative cannot be confirmed equal is rejected, so the
/// integrator never returns a wrong antiderivative.
///
/// The claim being checked is `F′ = f` **wherever `f` is defined**, and each
/// sample is classified against that claim rather than simply dropped when a
/// number fails to come out — see the private `SampleVerdict` enum.
pub fn verify_antiderivative_status(
    candidate: ExprId,
    integrand: ExprId,
    var: ExprId,
    pool: &ExprPool,
) -> Option<AntiderivativeVerification> {
    let key = (candidate, integrand, var);
    // Ambient assumptions change what `simplify` proves, and a route could
    // enter a scope mid-call: under any, the gate is not memoised.
    let memo_pool = |m: &GateMemo| {
        m.as_ref().is_some_and(|(p, _)| *p == pool_key(pool))
            && !crate::simplify::assumptions::ambient_assumptions_active(pool)
    };
    if let Some(hit) = GATE_MEMO.with(|m| {
        let m = m.borrow();
        if memo_pool(&m) {
            m.as_ref().and_then(|(_, m)| m.get(&key).copied())
        } else {
            None
        }
    }) {
        return hit;
    }
    let verdict = verify_antiderivative_status_uncached(candidate, integrand, var, pool);
    // A verdict reached after the budget tripped may be a refusal for want of
    // time rather than a fact about the pair: never remember it.
    if crate::budget::tripped().is_none() {
        GATE_MEMO.with(|m| {
            let mut m = m.borrow_mut();
            if memo_pool(&m) {
                if let Some((_, m)) = m.as_mut() {
                    m.insert(key, verdict);
                }
            }
        });
    }
    verdict
}

/// The gate memo of one outermost [`integrate`] call: the address of that
/// call's pool (which outlives the call, so the address cannot be reused while
/// the memo exists; a route's scratch pool never matches it) and its verdicts.
type GateMemo = Option<(
    usize,
    HashMap<(ExprId, ExprId, ExprId), Option<AntiderivativeVerification>>,
)>;

fn pool_key(pool: &ExprPool) -> usize {
    pool as *const ExprPool as usize
}

thread_local! {
    /// The gate's verdicts within one outermost [`integrate`] call, keyed by
    /// `(candidate, integrand, var)` in that call's pool; `None` outside such
    /// a call.
    ///
    /// The routes re-verify the same pair many times over — every by-parts
    /// residual re-integrates `∫eˣ·sin x` through `try_exp_trig_ibp`, which
    /// gates the same closed form again, at some 0.2 ms a time for the exact
    /// `d/dx`-and-simplify — and the gate is a pure function of the pair: a
    /// repeat computes the same verdict and interns no new node, so answering
    /// it from here changes neither the verdict nor any later answer. Cleared
    /// when the outermost call starts and ends.
    static GATE_MEMO: std::cell::RefCell<GateMemo> = const { std::cell::RefCell::new(None) };
}

fn verify_antiderivative_status_uncached(
    candidate: ExprId,
    integrand: ExprId,
    var: ExprId,
    pool: &ExprPool,
) -> Option<AntiderivativeVerification> {
    if verify_antiderivative_exact(candidate, integrand, var, pool) {
        return Some(AntiderivativeVerification::Exact);
    }

    // Numeric check at several sample points (irrational, to dodge poles).
    //
    // **The grid is two-sided on purpose.**  It used to be positive-only, which
    // made the gate blind to a candidate that is right on one branch and wrong
    // on the other — and that is not hypothetical: by-parts closed Charlwood
    // #22, `∫x³·acos(1/x)/√(x⁴−1) dx`, with an answer whose derivative is the
    // integrand for `x > 1` and off by ≈1.1 for `x < −1`.  Six positive samples
    // agreed six times and the wrong answer was admitted.  A sign lost in a
    // `√` or a `log` is exactly the error a one-sided grid cannot see, so the
    // negative mirror of each point is now checked too.
    //
    // Widening the grid was only half the fix, though: a *hole* in the
    // candidate's domain still walked through it.  See [`classify_sample`].
    //
    // This still does not reject a different branch constant — the comparison
    // is between derivatives, where an additive constant has already
    // differentiated away.
    let Ok(d_raw) = crate::diff::diff(candidate, var, pool) else {
        return None;
    };
    let d = simplify(d_raw.value, pool).value;

    // Require at least a couple of usable samples so an all-singular set cannot
    // vacuously pass.
    match sweep_var_grid(d, integrand, var, &HashMap::new(), pool) {
        Some(checked) if checked >= 2 => Some(AntiderivativeVerification::Numeric),
        _ => None,
    }
}

/// The `f64` grid both antiderivative gates sample on.
///
/// Irrational-looking values dodge the poles of textbook integrands, and the
/// grid is two-sided so a sign lost inside a `√` or a `log` cannot hide on the
/// positive half — see [`verify_antiderivative_status`].
pub(super) const GATE_X_SAMPLES: [f64; 12] = [
    0.3719, 0.9137, 1.4231, 2.1719, 2.8123, 3.6411, -0.3719, -0.9137, -1.4231, -2.1719, -2.8123,
    -3.6411,
];

/// Run [`classify_sample`] over [`GATE_X_SAMPLES`] with `fixed` already bound.
///
/// `None` is a **refutation** — some sample disagreed. `Some(n)` reports how
/// many samples agreed; the caller decides whether `n` clears its quorum.
fn sweep_var_grid(
    d: ExprId,
    integrand: ExprId,
    var: ExprId,
    fixed: &HashMap<ExprId, f64>,
    pool: &ExprPool,
) -> Option<usize> {
    let mut checked = 0_usize;
    for &xv in &GATE_X_SAMPLES {
        let mut env = fixed.clone();
        env.insert(var, xv);
        match classify_sample(d, integrand, &env, pool) {
            SampleVerdict::Agrees => checked += 1,
            SampleVerdict::NoInformation => continue,
            SampleVerdict::Disagrees => return None,
        }
    }
    Some(checked)
}

/// The most parameters [`verify_antiderivative_status_parametric`] will sweep.
///
/// Three values per parameter, so two parameters is nine `d/dx F` grids and a
/// third would be twenty-seven. The cases this gate exists for
/// (`∫exp(−a·x²) dx`, `∫exp(−(x−b)²) dx`) carry one.
const GATE_MAX_PARAMS: usize = 2;

/// [`verify_antiderivative_status`], extended to integrands carrying **free
/// parameters**.
///
/// # Why the ordinary gate is not enough
///
/// [`verify_antiderivative_status`]'s numeric tier binds `var` and nothing
/// else, so a symbol like the `a` of `∫exp(−a·x²) dx` is an unbound symbol to
/// [`crate::jit::eval_interp`], every sample is `NoInformation`, the quorum is
/// never met and the candidate is declined. The symbolic tier does not rescue
/// it either: `d/dx erf` now carries an exact `2/√π`, which is enough for
/// `(√π/2)·erf(x)` to reduce to a syntactic zero, but `√π/(2√a)·erf(√a·x)`
/// still needs `√a·√b = √(ab)` to finish, and `simplify` has no such rule.
/// Without this gate a parameterised answer is unreachable however right it is.
///
/// # What this gate establishes, and what it does not
///
/// The claim `d/dx F = f` is quantified over the parameters as well as over
/// `var`, so the evidence has to be too: each parameter is bound to three
/// values **drawn from its declared [`crate::kernel::Domain`]**, and the full
/// `var` grid is swept once per combination. The verdict is
/// [`AntiderivativeVerification::Numeric`] — sampled evidence at finitely many
/// points of a product grid, not an identity. It is exactly as strong (and as
/// weak) as the single-parameter-free screen it generalises.
///
/// # The domain of the parameter is load-bearing
///
/// `classify_sample` counts "`f` is an ordinary finite real and `d/dx F` is
/// not" as a **disagreement**, not as a skip, and that rule is what makes the
/// parameter sweep honest rather than convenient. `√π/(2√a)·erf(√a·x)` is a
/// perfectly good antiderivative of `exp(−a·x²)` for `a > 0` and is not a real
/// number at all for `a < 0` (the real answer there needs `erfi`, which is not
/// a registered primitive). So:
///
/// * `a` declared [`crate::kernel::Domain::Positive`] is sampled at positive
///   values only, every sample agrees, and the answer is emitted;
/// * `a` declared [`crate::kernel::Domain::Real`] is sampled on both sides of
///   zero, the negative samples are a hole of exactly the shape 3.9.0's
///   `antiderivative_domain_hole` refuses, and the candidate is **declined**.
///
/// That asymmetry is deliberate. A caller who knows the sign says so; a caller
/// who does not gets a refusal rather than an expression that evaluates to
/// `NaN` on half its parameter range.
///
/// `pi` and the imaginary unit are not swept: they are already numbers, and the
/// module docs of `alkahest-core/src/eval/symbols.rs` spell out why binding them
/// to samples is a false-refusal machine.  Resolving `pi` to `π` is the
/// *evaluator's* job ([`crate::jit::eval_interp`] does it), so this gate only
/// has to decline to invent a value for it.
///
/// # Stated limitations
///
/// * A [`crate::kernel::Domain::Complex`] parameter is sampled on the **real
///   line only**. Real samples are still evidence, and the alternative is no
///   evidence at all, but the verdict says nothing about the rest of the
///   complex plane — as with every other `Numeric` verdict in this file, it is
///   a statement about the points that were tried.
/// * At most `GATE_MAX_PARAMS` parameters; beyond that the sweep declines
///   rather than growing the product grid.
/// * Three values per parameter is a screen, not a proof. A candidate that is
///   wrong only on a measure-zero set of parameter values would survive it —
///   which is the same weakness the `var` grid has always had, and the reason
///   the verdict is `Numeric` rather than `Exact`.
pub fn verify_antiderivative_status_parametric(
    candidate: ExprId,
    integrand: ExprId,
    var: ExprId,
    pool: &ExprPool,
) -> Option<AntiderivativeVerification> {
    if verify_antiderivative_exact(candidate, integrand, var, pool) {
        return Some(AntiderivativeVerification::Exact);
    }

    let mut params: Vec<ExprId> = Vec::new();
    collect_gate_parameters(candidate, var, pool, &mut params);
    collect_gate_parameters(integrand, var, pool, &mut params);

    if params.is_empty() {
        return verify_antiderivative_status(candidate, integrand, var, pool);
    }
    if params.len() > GATE_MAX_PARAMS {
        return None;
    }

    let Ok(d_raw) = crate::diff::diff(candidate, var, pool) else {
        return None;
    };
    let d = simplify(d_raw.value, pool).value;

    let grids: Vec<[f64; 3]> = params.iter().map(|&p| parameter_samples(p, pool)).collect();
    let combinations = grids.iter().map(|g| g.len()).product::<usize>();
    for index in 0..combinations {
        let mut env: HashMap<ExprId, f64> = HashMap::new();
        let mut rest = index;
        for (slot, grid) in grids.iter().enumerate() {
            env.insert(params[slot], grid[rest % grid.len()]);
            rest /= grid.len();
        }
        // Every combination has to carry its own quorum. A combination that
        // produced nothing usable is not a pass on the strength of the others:
        // it is the case this gate could not check, and an unchecked corner of
        // the parameter space is a decline.
        match sweep_var_grid(d, integrand, var, &env, pool) {
            Some(checked) if checked >= 2 => {}
            _ => return None,
        }
    }
    Some(AntiderivativeVerification::Numeric)
}

/// Collect the symbols of `expr`, other than `var`, that this gate is allowed
/// to sweep.
///
/// Two kinds are excluded:
///
/// * **Named constants** — `pi` and the imaginary unit. They already denote a
///   number; [`crate::eval::symbols::is_named_constant`] is the predicate and
///   its module docs are the argument. Nothing has to be bound here for them:
///   `eval_interp` resolves `π` itself, and `I` has no real value to sample.
/// * **`∞`** — a sentinel symbol that can only appear in a bound, and binding
///   it to a float would be a fiction. Its presence makes the expression
///   unsweepable, which the caller sees as an empty agreement count.
pub(super) fn collect_gate_parameters(
    expr: ExprId,
    var: ExprId,
    pool: &ExprPool,
    params: &mut Vec<ExprId>,
) {
    match pool.get(expr) {
        ExprData::Symbol { name, .. } => {
            if expr == var
                || name == crate::kernel::pool::POS_INFINITY_SYMBOL
                || crate::eval::symbols::is_named_constant(expr, pool)
            {
                return;
            }
            if !params.contains(&expr) {
                params.push(expr);
            }
        }
        ExprData::Add(args) | ExprData::Mul(args) | ExprData::Func { args, .. } => {
            for a in args {
                collect_gate_parameters(a, var, pool, params);
            }
        }
        ExprData::Pow { base, exp } => {
            collect_gate_parameters(base, var, pool, params);
            collect_gate_parameters(exp, var, pool, params);
        }
        _ => {}
    }
}

/// Three sample values for a parameter, drawn from its declared domain.
///
/// The values are irrational-looking for the same reason the `var` grid is —
/// they must not sit on the special points (`0`, `±1`) where a wrong candidate
/// can agree by accident.
fn parameter_samples(param: ExprId, pool: &ExprPool) -> [f64; 3] {
    match pool.get(param) {
        ExprData::Symbol { domain, .. } => match domain {
            crate::kernel::Domain::Positive | crate::kernel::Domain::NonNegative => {
                [0.6131, 1.3719, 2.8123]
            }
            crate::kernel::Domain::Integer => [-2.0, 1.0, 3.0],
            _ => [-1.7231, 0.6131, 2.8123],
        },
        _ => [-1.7231, 0.6131, 2.8123],
    }
}

/// What one sample point of the antiderivative gate's grid establishes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum SampleVerdict {
    /// Both sides produced the same finite real. Counts towards the quorum.
    Agrees,
    /// The sample says nothing about `F′ = f`, and is neither counted nor held
    /// against the candidate.
    NoInformation,
    /// The sample is positive evidence that `F` is not an antiderivative of `f`
    /// there. One is enough to refuse the candidate.
    Disagrees,
}

/// Classify one grid point of [`verify_antiderivative_status`]'s numeric check.
///
/// The claim under test is `F′ = f` **on the domain of `f`**, so what a sample
/// establishes depends on which of the two sides produced a finite real:
///
/// | `f` | `F′` | verdict | why |
/// |---|---|---|---|
/// | finite | finite | compare | the ordinary case |
/// | finite | non-finite | **`Disagrees`** | `F` is not differentiable — not even defined — at a point where `f` is an ordinary real, so it is not an antiderivative of `f` there |
/// | non-finite | either | `NoInformation` | outside `f`'s domain there is no claim to check |
///
/// The middle row is the one this function exists for, and it used to be
/// treated as the third.  Charlwood #35, `∫x·asec(x)/√(x²−1) dx`, came back as
/// `√(x²−1)·acos(1/x) − log(x + √(x²))`.  `√(x²)` is `|x|`, so that logarithm
/// is `log(0)` for every `x < −1` — a whole component of the integrand's domain
/// on which the answer is undefined, while the integrand itself is an ordinary
/// finite real (`−2.418…` at `x = −2`).  Skipping those samples left the
/// candidate admitted on the six positive points alone, which is behaviourally
/// the one-sided grid PR #328 removed for #22: a domain hole clearing a grid
/// built to catch a sign error.
///
/// The bottom row is deliberately *not* symmetric with the middle one, and the
/// asymmetry is the whole reason the obvious "any non-finite is a
/// disagreement" fix over-tightens.  `F′` is `simplify(diff(F))`, so it is
/// routinely defined on a strictly larger set than `f` is: `∫ x·√(x−1)/√(x−1)`
/// has `F = x²/2` with `F′ = x` finite everywhere, while the integrand is
/// undefined for `x < 1`.  Nothing is wrong with that answer — it satisfies
/// `F′ = f` at every point where `f` means anything — and counting the samples
/// below `1` against it would turn a correct antiderivative into a decline.
/// Symmetrically, `∫dx/x = log|x|` has a genuine pole at `0` in both, which is
/// the top-left-empty case: both sides non-finite, still no information.
pub(super) fn classify_sample(
    d: ExprId,
    integrand: ExprId,
    env: &HashMap<ExprId, f64>,
    pool: &ExprPool,
) -> SampleVerdict {
    // `None` — an unbound symbol or a node the interpreter does not implement —
    // is a property of the *expression*, not of this point, so it cannot be
    // evidence against the candidate. It makes the whole numeric channel
    // useless, and the caller's quorum requirement is what declines then.
    classify_values(
        crate::jit::eval_interp(d, env, pool),
        crate::jit::eval_interp(integrand, env, pool),
    )
}

/// The rule of [`classify_sample`] applied to already-evaluated values
/// (`dv = F′(x)`, `fv = f(x)`), shared with the routes' internal gates through
/// [`super::gate::sampled_antiderivative_check`] so that the two cannot drift
/// apart again.
pub(super) fn classify_values(dv: Option<f64>, fv: Option<f64>) -> SampleVerdict {
    let (Some(dv), Some(fv)) = (dv, fv) else {
        return SampleVerdict::NoInformation;
    };
    if !fv.is_finite() {
        return SampleVerdict::NoInformation;
    }
    if !dv.is_finite() {
        return SampleVerdict::Disagrees;
    }
    let tol = 1e-7 * (1.0 + dv.abs().max(fv.abs()));
    if (dv - fv).abs() > tol {
        SampleVerdict::Disagrees
    } else {
        SampleVerdict::Agrees
    }
}

fn verify_antiderivative(
    candidate: ExprId,
    integrand: ExprId,
    var: ExprId,
    pool: &ExprPool,
) -> bool {
    verify_antiderivative_status(candidate, integrand, var, pool).is_some()
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::diff::diff;
    use crate::kernel::{Domain, ExprPool};
    use crate::poly::UniPoly;

    fn p() -> ExprPool {
        ExprPool::new()
    }

    /// An exact exp/log rewrite of the caller's integrand reaches the routes
    /// that run only on the caller's integrand, and a parametric answer for
    /// the normal form is accepted for the original spelling.
    #[test]
    fn an_exp_log_rewrite_keeps_the_caller_standing() {
        let pool = p();
        let k = pool.symbol("k", Domain::Real);
        let m = pool.symbol("m", Domain::Real);
        let two = pool.integer(2_i32);
        let k2 = pool.func("exp", vec![pool.mul(vec![two, pool.func("log", vec![k])])]);
        let f = pool.pow(pool.add(vec![k2, pool.pow(m, two)]), pool.integer(-1_i32));
        let r = integrate(f, k, &pool).expect("1/(exp(2·log k) + m²) integrates");
        assert!(verify_antiderivative_status_parametric(r.value, f, k, &pool).is_some());
    }

    /// A nested derivative-divides step integrates in the outer level's `u`;
    /// its own substitution variable must be a different symbol, or the
    /// reduced integrand never loses `var` and every nested step is dead.
    #[test]
    fn nested_u_substitution_uses_a_fresh_variable() {
        let pool = p();
        let u0 = usub_symbol(0, &pool);
        assert_ne!(usub_symbol(1, &pool), u0);
        // ∫ 2·u0·cos(u0²) du0 at depth 1, as a depth-0 substitution hands it on.
        let sq = pool.pow(u0, pool.integer(2_i32));
        let f = pool.mul(vec![pool.integer(2_i32), u0, pool.func("cos", vec![sq])]);
        let mut ctx = IntegrateCtx::detached();
        let r = try_u_substitution(&mut ctx, f, u0, &pool, 1)
            .expect("no budget")
            .expect("u1 = u0² closes it");
        assert!(verify_antiderivative(r, f, u0, &pool));
    }

    /// The definite path's second attempt (after a domain hole) reports a
    /// budget trip as a trip; it used to be replaced by the first attempt's
    /// `E-INT-001` refusal.
    #[test]
    fn a_trip_in_the_second_definite_attempt_is_a_trip() {
        let mut ctx = IntegrateCtx::detached();
        let hole = |_: &mut IntegrateCtx| -> Result<(), FtcFailure> {
            Err(FtcFailure::DomainHole("hole".into()))
        };
        let r = retry_on_domain_hole(&mut ctx, hole, |_| {
            Err(FtcFailure::from(IntegrationError::from(
                crate::budget::BudgetError::Cancelled,
            )))
        });
        let e = IntegrationError::from(r.unwrap_err());
        assert_eq!(e.budget_code(), Some("E-BUDGET-003"), "{e}");
        let r = retry_on_domain_hole(&mut ctx, hole, |_| Err(declined("other".into())));
        assert_eq!(
            IntegrationError::from(r.unwrap_err()),
            IntegrationError::NotImplemented("hole".into())
        );
    }

    /// A proved divergence carries its own code and remediation, not
    /// `E-INT-001`'s "try an equivalent form".
    #[test]
    fn a_proved_divergence_is_e_int_005() {
        use crate::errors::AlkahestError;
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let f = pool.pow(x, pool.integer(-2_i32));
        let ninf = pool.mul(vec![pool.integer(-1_i32), pool.pos_infinity()]);
        let e = integrate_definite(f, x, ninf, pool.pos_infinity(), &pool)
            .expect_err("∫ x⁻² over ℝ diverges");
        assert!(e.is_divergent(), "{e}");
        assert_eq!(e.code(), "E-INT-005");
        assert!(!e.is_budget());
        assert!(
            e.to_string()
                .starts_with("integrate: the integral diverges: "),
            "{e}"
        );
        assert!(e.remediation().unwrap().contains("principal value"));
    }

    /// `∫₀ᵗ (4πσ)^{−1/2}·√(4πσ) dσ` (the source term of the heat kernel's
    /// Duhamel integral): an antiderivative of the form `σ·(4πσ)^{−1/2}·√(4πσ)`
    /// substitutes to `0·0^{−1/2}` at `σ = 0`.  That artifact must not be
    /// returned as part of a value: the endpoint value is the limit, or the
    /// definite integral is refused.
    #[test]
    fn a_removable_endpoint_singularity_is_a_limit_not_a_value() {
        let pool = p();
        // σ and t positive, as `pde::green` builds them.
        let sg = pool.symbol("sg", Domain::Positive);
        let t = pool.symbol("t", Domain::Positive);
        let pi = pool.symbol("pi", Domain::Real);
        let w = pool.mul(vec![pool.integer(4_i32), pi, sg]);
        let f = pool.mul(vec![
            pool.pow(w, pool.rational(-1, 2)),
            pool.func("sqrt", vec![w]),
        ]);
        let anti = pool.mul(vec![sg, f]);
        // `0^q`, `q < 0`, anywhere in the simplified expression (checked
        // independently of the gate under test).
        fn pole(e: ExprId, pool: &ExprPool) -> bool {
            match pool.get(e) {
                ExprData::Pow { base, exp } => {
                    let neg = match pool.get(exp) {
                        ExprData::Integer(n) => n.0 < 0,
                        ExprData::Rational(r) => r.0 < 0,
                        _ => false,
                    };
                    (neg && matches!(pool.get(base), ExprData::Integer(b) if b.0 == 0))
                        || pole(base, pool)
                }
                ExprData::Add(xs) | ExprData::Mul(xs) | ExprData::Func { args: xs, .. } => {
                    xs.iter().any(|&x| pole(x, pool))
                }
                _ => false,
            }
        }
        // The endpoint value is the limit, `0`; never the substituted artifact.
        let at_zero = eval_bound(anti, sg, pool.integer(0_i32), None, &pool)
            .expect("lim σ·(4πσ)^(-1/2)·√(4πσ) = 0 at σ = 0");
        let at_zero = simplify(at_zero, &pool).value;
        assert!(!pole(at_zero, &pool), "{}", pool.display(at_zero));
        assert_eq!(at_zero, pool.integer(0_i32), "{}", pool.display(at_zero));
        // The definite integral: a value without a pole artifact, or a refusal.
        if let Ok(v) = integrate_definite(f, sg, pool.integer(0_i32), t, &pool) {
            let v = simplify(v.value, &pool).value;
            assert!(!pole(v, &pool), "{}", pool.display(v));
        }
        assert!(expr_is_non_finite(
            pool.pow(pool.integer(0_i32), pool.rational(-1, 2)),
            &pool
        ));
    }

    /// Convergent integrals whose antiderivative is singular term by term at
    /// an endpoint (`Ei(0) − Ei(0)`, `li(1) − li(1)`, a term of a sum with
    /// `s ≤ 0`): each must come out as its value or be refused — never as a
    /// divergence claim, and never as the termwise endpoint values cancelled
    /// to a wrong number.  Expected values by quadrature (mpmath, 30 digits).
    #[test]
    fn termwise_endpoint_singularities_give_the_value_or_a_refusal() {
        let pool = p();
        let mut syms = HashMap::new();
        let x = pool.symbol("x", Domain::Real);
        let t = pool.symbol("t", Domain::Real);
        syms.insert("x".to_string(), x);
        let int = |n: i64| pool.integer(n);
        let inf = pool.pos_infinity();
        let half = pool.rational(1, 2);
        let cases: [(&str, ExprId, ExprId, f64); 10] = [
            (
                "(exp(-x) - exp(-2*x))/x",
                int(0),
                inf,
                std::f64::consts::LN_2,
            ),
            ("(exp(-x) - exp(-3*x))/x", int(0), inf, 3f64.ln()),
            ("(exp(-x) - exp(-x^2))/x", int(0), inf, -0.288_607_832_451),
            (
                "x^(-3/2)*(exp(-x) - exp(-2*x))",
                int(0),
                inf,
                1.468_348_847_451,
            ),
            (
                "atan(x)/x + x^(-3/2)*sqrt(1-x) - x^(-3/2)",
                int(0),
                int(1),
                -0.225_627_059_413,
            ),
            ("(exp(-x) - exp(-2*x))/x", int(0), int(1), 0.522_663_756_872),
            ("(exp(-x) - exp(-2*x))/x", int(0), t, 0.522_663_756_872),
            ("(x - 1)/log(x)", int(0), int(1), std::f64::consts::LN_2),
            ("(x - 1)/log(x)", half, int(1), 0.433_138_193_946),
            ("(cos(x) - cos(2*x))/x", int(0), int(1), 0.607_570_274_686),
        ];
        for (src, lo, hi, want) in cases {
            let f = crate::parse::parse(src, &pool, &mut syms).expect("parses");
            match integrate_definite(f, x, lo, hi, &pool) {
                Ok(v) => {
                    // A symbolic upper bound `t` is checked at `t = 1`.
                    let v = simplify(subs_var(v.value, t, int(1), &pool), &pool).value;
                    let got =
                        crate::jit::eval_interp(v, &HashMap::new(), &pool).unwrap_or_else(|| {
                            panic!("{src}: value {} does not evaluate", pool.display(v))
                        });
                    assert!(
                        (got - want).abs() < 1e-8,
                        "{src} over [{}, {}]: {} = {got}, want {want}",
                        pool.display(lo),
                        pool.display(hi),
                        pool.display(v)
                    );
                }
                Err(e) => assert!(!e.is_divergent(), "{src}: {e}"),
            }
        }
    }

    /// `∫₀ᵗ dx/x` substituted `log(0)` into the difference and returned
    /// `log(t) − log(0)`.  `log(0)` is a pole like `0^{−1}`.
    #[test]
    fn log_of_zero_at_an_endpoint_is_not_a_value() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let t = pool.symbol("t", Domain::Real);
        let f = pool.pow(x, pool.integer(-1_i32));
        if let Ok(v) = integrate_definite(f, x, pool.integer(0_i32), t, &pool) {
            panic!("∫₀ᵗ dx/x returned {}", pool.display(v.value));
        }
        assert!(expr_is_non_finite(
            pool.func("log", vec![pool.integer(0_i32)]),
            &pool
        ));
    }

    /// Endpoint singularities inside a product (`k·(Ei(log 1) − Ei(2·log 1))`)
    /// are seen, and a singular endpoint whose regrouped singular part has a
    /// limit is answered: `∫₀¹ log(x(1−x)) dx = −2` and
    /// `∫₀¹ (eˣ − e^{−x})/x dx = 2·Shi(1)` (both answered on main by luck of
    /// cancellation, refused after termwise checking).  Expected values by
    /// quadrature (mpmath, 30 digits); `k`, `a` are checked at `k = a = 3`.
    #[test]
    fn regrouped_endpoint_limits_and_factored_singularities() {
        let pool = p();
        let mut syms = HashMap::new();
        let x = pool.symbol("x", Domain::Real);
        let k = pool.symbol("k", Domain::Positive);
        let a = pool.symbol("a", Domain::Real);
        for (n, s) in [("x", x), ("k", k), ("a", a)] {
            syms.insert(n.to_string(), s);
        }
        let half = pool.rational(1, 2);
        let (zero, one) = (pool.integer(0_i32), pool.integer(1_i32));
        let at3 = |v: ExprId| {
            let v = subs_var(
                subs_var(v, k, pool.integer(3_i32), &pool),
                a,
                pool.integer(3_i32),
                &pool,
            );
            crate::jit::eval_interp(simplify(v, &pool).value, &HashMap::new(), &pool)
        };
        // (integrand, lower, upper, value at k = a = 3, must answer)
        let cases: [(&str, ExprId, ExprId, f64, bool); 6] = [
            ("(x - 1)/log(x)", half, one, 0.433_138_193_946, true),
            ("log(x*(1-x))", zero, one, -2.0, true),
            ("(exp(x) - exp(-x))/x", zero, one, 2.114_501_750_751, true),
            (
                "k*(x - 1)/log(x)",
                half,
                one,
                3.0 * 0.433_138_193_946,
                false,
            ),
            (
                "a*(x - 1)/log(x)",
                half,
                one,
                3.0 * 0.433_138_193_946,
                false,
            ),
            (
                "(x - 1)/(k*log(x))",
                half,
                one,
                0.433_138_193_946 / 3.0,
                false,
            ),
        ];
        for (src, lo, hi, want, must) in cases {
            let f = crate::parse::parse(src, &pool, &mut syms).expect("parses");
            match integrate_definite(f, x, lo, hi, &pool) {
                Ok(v) => {
                    let got = at3(v.value).unwrap_or_else(|| {
                        panic!("{src}: {} does not evaluate", pool.display(v.value))
                    });
                    assert!(
                        (got - want).abs() < 1e-8,
                        "{src}: {} = {got}, want {want}",
                        pool.display(v.value)
                    );
                }
                Err(e) => {
                    assert!(!must, "{src} must be answered: {e}");
                    assert!(!e.is_divergent(), "{src}: {e}");
                }
            }
        }
    }

    /// `Ei(w) = γ + log|w| + A(w)` holds for real `w` only: with a complex `c`,
    /// `∫₀¹ (e^{cx} − e^{−cx})/x dx` is `2i·Si(1)` at `c = i`, and the regrouping
    /// would have answered `Ei`-differences off by `iπ`.  A complex or
    /// merely nonzero `c` must be refused.
    #[test]
    fn a_complex_coefficient_keeps_the_ei_regrouping_out() {
        for domain in [Domain::Complex, Domain::NonZero] {
            let pool = p();
            let x = pool.symbol("x", Domain::Real);
            let c = pool.symbol("c", domain);
            let mut syms = HashMap::new();
            syms.insert("x".to_string(), x);
            syms.insert("c".to_string(), c);
            let f =
                crate::parse::parse("(exp(c*x) - exp(-c*x))/x", &pool, &mut syms).expect("parses");
            let r = integrate_definite(f, x, pool.integer(0_i32), pool.integer(1_i32), &pool);
            assert!(
                r.is_err(),
                "{domain:?}: {:?}",
                r.map(|v| pool.display(v.value).to_string())
            );
        }
    }

    /// The route order is semantic (verification strength, ownership, cost of
    /// the heuristic tail): changing it changes answers.  Pin it, and keep the
    /// list in `integrate`'s docs equal to the table.
    #[test]
    fn route_order_is_pinned() {
        let names: Vec<&str> = ROUTES.iter().map(|r| r.name).collect();
        assert_eq!(
            names,
            [
                "exp_log_normal",
                "piecewise",
                "undefined_function",
                "elliptic_legendre",
                "cot_reflection",
                "algebraic",
                "risch_tower",
                "algebraic_after_tower",
                "log_derivative",
                "special_nonelementary",
                "rule_engine",
                "risch_norman",
                "special_functions",
                "exp_rational",
                "by_parts",
                "rationalize_cofactor",
                "hyperbolic_as_exp",
                "trig_single_angle",
                "prenormalise",
                "radical_pair",
                "sine_substitution",
                "special_composite",
            ]
        );
        let src = include_str!("engine.rs");
        let start = src.find("/// # Routing").expect("routing docs");
        let end = start
            + src[start..]
                .find("/// # Supported operations")
                .expect("end of routing docs");
        let documented: Vec<&str> = src[start..end]
            .lines()
            .filter_map(|l| {
                let item = l.trim_start_matches("///").trim_start();
                let (num, rest) = item.split_once(". `")?;
                num.parse::<usize>().ok()?;
                rest.split('`').next()
            })
            .collect();
        assert_eq!(
            documented, names,
            "integrate's routing docs drifted from ROUTES"
        );
    }

    /// The gate and `simplify` memos live exactly as long as the outermost
    /// `integrate` call, and a memoised run gives the answer an unmemoised
    /// gate does: `∫x²·eˣ·sin x` re-verifies the same sub-antiderivatives many
    /// times inside its nested by-parts search.
    #[test]
    fn gate_memo_is_scoped_to_the_outermost_call() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let f = pool.mul(vec![
            pool.pow(x, pool.integer(2_i32)),
            pool.func("exp", vec![x]),
            pool.func("sin", vec![x]),
        ]);
        let first = integrate(f, x, &pool)
            .expect("x²·eˣ·sin x integrates")
            .value;
        assert!(GATE_MEMO.with(|m| m.borrow().is_none()));
        let second = integrate(f, x, &pool).expect("and again").value;
        assert_eq!(first, second);
        assert_eq!(
            verify_antiderivative_status(first, f, x, &pool),
            verify_antiderivative_status_uncached(first, f, x, &pool)
        );
        assert!(verify_antiderivative_status(first, f, x, &pool).is_some());
        // Outside a call nothing is remembered, so a wrong pair stays wrong.
        let wrong = pool.func("exp", vec![x]);
        assert!(verify_antiderivative_status(wrong, f, x, &pool).is_none());
        assert!(GATE_MEMO.with(|m| m.borrow().is_none()));
    }

    /// `is_free_of` must see `var` inside every node kind.  It used to walk only
    /// `Add`/`Mul`/`Pow`/`Func` and call anything else free.
    #[test]
    fn is_free_of_descends_into_every_node_kind() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let y = pool.symbol("y", Domain::Real);
        let c = pool.symbol("c", Domain::Real);
        let zero = pool.integer(0_i32);
        let quad = pool.add(vec![pool.pow(c, pool.integer(2_i32)), pool.integer(-2_i32)]);
        let depends = [
            pool.piecewise(vec![(pool.pred_gt(x, zero), y)], zero), // condition only
            pool.piecewise(vec![(pool.pred_gt(y, zero), x)], zero), // branch value
            pool.piecewise(vec![(pool.pred_gt(y, zero), y)], x),    // default
            pool.pred_gt(x, zero),
            pool.root_sum(quad, c, pool.add(vec![x, c])),
            pool.big_o(x),
            pool.forall(y, pool.pred_gt(x, y)),
        ];
        for e in depends {
            assert!(!is_free_of(e, x, &pool), "{} depends on x", pool.display(e));
        }
        // Bound occurrences are not free occurrences.
        let free = [
            pool.root_sum(quad, c, pool.add(vec![y, c])),
            pool.forall(x, pool.pred_gt(x, y)),
            pool.exists(x, pool.pred_gt(x, y)),
            pool.piecewise(vec![(pool.pred_gt(y, zero), y)], zero),
        ];
        for e in free {
            assert!(is_free_of(e, x, &pool), "{} is free of x", pool.display(e));
        }
    }

    /// Integrands whose `x`-dependence sits inside a `Piecewise` or `RootSum`
    /// were integrated as constants: `∫ y·Piecewise((x>0, x), 0) dx` returned
    /// `x·y·Piecewise(…)`, whose derivative is `2xy` on `x > 0`, and
    /// `∫ y·RootSum(c²−2, c ↦ x + c) dx` returned `x·y·RootSum(…)` (derivative
    /// `4xy`, integrand `2xy`).  Declining is fine; a wrong antiderivative is not.
    #[test]
    fn piecewise_and_root_sum_are_not_integrated_as_constants() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let y = pool.symbol("y", Domain::Real);
        let c = pool.symbol("c", Domain::Real);
        let zero = pool.integer(0_i32);
        let quad = pool.add(vec![pool.pow(c, pool.integer(2_i32)), pool.integer(-2_i32)]);
        let pw = |v: ExprId, d: ExprId| pool.piecewise(vec![(pool.pred_gt(x, zero), v)], d);
        let integrands = [
            pool.mul(vec![y, pw(x, zero)]),
            pool.mul(vec![
                pool.integer(3_i32),
                pw(pool.pow(x, pool.integer(2_i32)), x),
            ]),
            pool.func("sin", vec![pw(x, zero)]),
            pool.pow(pw(x, pool.integer(1_i32)), pool.integer(2_i32)),
            pool.mul(vec![y, pool.root_sum(quad, c, pool.add(vec![x, c]))]),
        ];
        for f in integrands {
            let Ok(r) = integrate(f, x, &pool) else {
                continue;
            };
            // Any answer must differentiate back to the integrand, checked at
            // points on both sides of the breakpoint.
            let df = diff(r.value, x, &pool)
                .expect("antiderivative differentiates")
                .value;
            let mut env = HashMap::new();
            env.insert(y, 1.3);
            for xv in [-1.7, -0.4, 0.6, 2.1] {
                env.insert(x, xv);
                let lhs = crate::eval_f64(df, &pool, &env);
                let rhs = crate::eval_f64(f, &pool, &env);
                match (lhs, rhs) {
                    (Ok(a), Ok(b)) => assert!(
                        (a - b).abs() < 1e-9 * (1.0 + b.abs()),
                        "∫ {} dx = {} is wrong at x = {xv}: F' = {a}, f = {b}",
                        pool.display(f),
                        pool.display(r.value)
                    ),
                    _ => panic!(
                        "∫ {} dx = {} could not be checked at x = {xv}",
                        pool.display(f),
                        pool.display(r.value)
                    ),
                }
            }
        }
    }

    /// `is_free_of` on a DAG with ~3n distinct nodes but ~fib(n) paths (the
    /// Chebyshev recurrence in `y`), reached through the constant-multiple
    /// rule.  The tree walk took 1.8 s at n = 24 and 11.9 s at n = 28.
    #[test]
    fn is_free_of_is_linear_on_a_shared_dag() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let y = pool.symbol("y", Domain::Real);
        let (two, m1) = (pool.integer(2_i32), pool.integer(-1_i32));
        let (mut a, mut b) = (pool.integer(1_i32), y);
        for _ in 1..40 {
            let c = pool.add(vec![pool.mul(vec![two, y, b]), pool.mul(vec![m1, a])]);
            a = b;
            b = c;
        }
        let t0 = std::time::Instant::now();
        assert!(is_free_of(b, x, &pool));
        assert!(!is_free_of(pool.mul(vec![b, x]), y, &pool));
        assert!(
            t0.elapsed() < crate::test_time::limit_secs(10),
            "is_free_of on a 40-level shared DAG took {:?}",
            t0.elapsed()
        );
    }

    /// `∫ cos(x)·sinⁿ(x)/(sin^d(x) + sin x + 1) dx` — declined by every rule, so
    /// it goes to the two searches that cost real time: the Weierstrass
    /// half-angle route and, failing that, derivative-divides u-substitution.
    fn hard_trig_integrand(pool: &ExprPool, x: ExprId, n: i32, d: i32) -> ExprId {
        let s = pool.func("sin", vec![x]);
        let c = pool.func("cos", vec![x]);
        let den = pool.add(vec![pool.pow(s, pool.integer(d)), s, pool.integer(1_i32)]);
        pool.mul(vec![
            c,
            pool.pow(s, pool.integer(n)),
            pool.pow(den, pool.integer(-1_i32)),
        ])
    }

    /// A budget trip inside the u-substitution search must reach the caller.
    ///
    /// `try_u_substitution` used to discard every error from its recursive
    /// `integrate_inner` call — budget trips included — and move on to the next
    /// of up to twelve candidates, so the checkpoint at the recursion boundary
    /// did nothing.
    ///
    /// Called directly rather than through `integrate`, because which route
    /// `integrate` picks for a given integrand is not this test's business: the
    /// claim is about the search, so the search is what gets called.
    #[test]
    fn a_budget_trip_inside_u_substitution_propagates() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let e = hard_trig_integrand(&pool, x, 6, 3);

        let _guard = crate::budget::enter(crate::budget::Budget::new().with_max_steps(0));
        let err = try_u_substitution(&mut IntegrateCtx::detached(), e, x, &pool, 0)
            .expect_err("the budget must stop the search");
        assert!(err.is_budget(), "expected a budget trip, got {err:?}");
        assert_eq!(err.budget_code(), Some("E-BUDGET-002"));
    }

    /// Same claim for the Weierstrass half-angle route, which is where a hard
    /// rational-trig integrand actually spends its seconds: it runs a whole
    /// nested `integrate` on a doubled-degree rational function, and used to
    /// throw that call's budget verdict away with `.ok()?`.
    #[test]
    fn a_budget_trip_inside_the_weierstrass_route_propagates() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let e = hard_trig_integrand(&pool, x, 6, 3);
        let mut log = DerivationLog::new();

        let _guard = crate::budget::enter(crate::budget::Budget::new().with_max_steps(0));
        let err =
            try_weierstrass_rational_trig(&mut IntegrateCtx::detached(), e, x, &pool, &mut log)
                .expect_err("the budget must stop the route");
        assert!(err.is_budget(), "expected a budget trip, got {err:?}");
    }

    /// End to end: a wall budget on the integrand that used to overshoot it by
    /// more than 10× must come back as a budget trip, not as a mathematical
    /// decline.
    ///
    /// The failure this pins is subtle and was live until the checkpoints went
    /// in: every route that gave up part-way reported `NotImplemented`, and
    /// because `NotImplemented` is *also* the budget carrier, a trip could be
    /// consumed by the next fallback and the caller would be told the integral
    /// is unsupported when in fact it was never finished. No wall-clock
    /// assertion here — only which verdict comes back.
    ///
    /// `(n, d)` was raised from `(12, 9)` to `(40, 31)` for 3.8: suppressing the
    /// `RootSum` the two verify-gated routes cannot use took `(12, 9)` from
    /// 3.7 s to 12 ms, which is inside the 50 ms budget, so the trip this test
    /// asserts stopped happening for the good reason. `(40, 31)` still costs
    /// about 5 s unbudgeted.
    #[test]
    fn a_wall_budget_stops_the_weierstrass_route_honestly() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let e = hard_trig_integrand(&pool, x, 40, 31);

        let _guard = crate::budget::enter(
            crate::budget::Budget::new().with_wall(std::time::Duration::from_millis(50)),
        );
        let err = integrate(e, x, &pool).expect_err("the budget must stop this call");
        assert!(
            err.is_budget(),
            "a wall-clock trip must be reported as one, not as a decline; got {err:?}"
        );
        assert_eq!(err.budget_code(), Some("E-BUDGET-001"));
    }

    /// The control: the propagation must not turn a *declining* candidate into
    /// an error. With no budget active the search still runs to its own verdict.
    #[test]
    fn u_substitution_still_declines_without_erroring() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let two_x = pool.mul(vec![pool.integer(2_i32), x]);
        let inner = pool.add(vec![pool.pow(x, pool.integer(2_i32)), pool.integer(1_i32)]);
        // ∫ 2x·cos(x²) dx = sin(x²): u-substitution's bread and butter, and the
        // path where earlier candidates decline before the right one is found.
        let e = pool.mul(vec![two_x, pool.func("cos", vec![inner])]);
        let got = integrate(e, x, &pool).expect("u-substitution must still solve this");
        let expected = pool.func("sin", vec![inner]);
        assert_eq!(
            simplify(got.value, &pool).value,
            simplify(expected, &pool).value
        );
    }

    #[test]
    fn antiderivative_verification_distinguishes_numeric_evidence() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);

        // `∫dx = √(x²)` is the branch trap, and this assertion used to run the
        // other way.  `d/dx √(x²)` is `x/|x|`, which is `1` for `x > 0` and
        // `−1` for `x < 0`; against the six positive samples the gate used to
        // take, it agreed six times out of six.  A one-sided grid cannot see a
        // lost sign, so the grid is two-sided and this must now be refused.
        let branch_trap = pool.func("sqrt", vec![pool.pow(x, pool.integer(2_i32))]);
        let one = pool.integer(1_i32);
        assert_eq!(
            verify_antiderivative_status(branch_trap, one, x, &pool),
            None,
            "√(x²) is an antiderivative of 1 only on x > 0"
        );

        // And the control: a genuinely two-sided answer is accepted.
        // `log(√(1+x²)+x)` is `asinh x`, real and correct on the whole line.
        // Until G4 the symbolic half could not close it and it earned
        // `Numeric`; the exact zero test (the radicand `1+x²` is provably
        // non-negative, so `√(1+x²)² = 1+x²` is used) now proves it.
        let root = pool.func(
            "sqrt",
            vec![pool.add(vec![pool.integer(1_i32), pool.pow(x, pool.integer(2_i32))])],
        );
        let asinh = pool.func("log", vec![pool.add(vec![root, x])]);
        let integrand = pool.pow(root, pool.integer(-1_i32));
        assert_eq!(
            verify_antiderivative_status(asinh, integrand, x, &pool),
            Some(AntiderivativeVerification::Exact)
        );
    }

    /// `true` if `expr` contains a `RootSum` anywhere.
    fn contains_root_sum(expr: ExprId, pool: &ExprPool) -> bool {
        pool.with(expr, |data| match data {
            ExprData::RootSum { .. } => true,
            ExprData::Add(args) | ExprData::Mul(args) | ExprData::Func { args, .. } => {
                args.iter().any(|&a| contains_root_sum(a, pool))
            }
            ExprData::Pow { base, exp } => {
                contains_root_sum(*base, pool) || contains_root_sum(*exp, pool)
            }
            _ => false,
        })
    }

    /// `1/x` as a rational function of a denominator with degree-≥3 algebraic
    /// residues: the Rothstein–Trager answer is a `RootSum`.
    fn reciprocal_of(pool: &ExprPool, den: ExprId) -> ExprId {
        pool.pow(den, pool.integer(-1_i32))
    }

    /// The Rothstein–Trager route is gated like every other route in this
    /// module, and its `RootSum` answers pass that gate.
    ///
    /// This is one assertion doing two jobs, and both matter.
    ///
    /// * **The answers still ship.**  `∫dx/(x⁵−x−1)` and `∫x¹²/(x⁹+x+1) dx`
    ///   have residues that are algebraic numbers of degree 5 and 9, so the
    ///   answer is a `RootSum` over the residue minimal polynomial.  Gating the
    ///   route without teaching a verification tier to read a `RootSum` would
    ///   have deleted that whole capability.
    /// * **They ship because they were checked.**  Until the gate went in, this
    ///   route returned its result directly — the only route in `integrate`
    ///   whose answer reached the caller with no check at all — and no tier
    ///   could evaluate what it returned.  `Numeric` (not `Exact`) is the
    ///   honest strength: `simplify` still treats a `RootSum` as an opaque atom,
    ///   so the symbolic arm cannot close the residual.
    #[test]
    fn rothstein_trager_root_sum_answers_are_gate_verified() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);

        // 1/(x⁵ − x − 1)
        let quintic = pool.add(vec![
            pool.pow(x, pool.integer(5_i32)),
            pool.mul(vec![pool.integer(-1_i32), x]),
            pool.integer(-1_i32),
        ]);
        // x¹²/(x⁹ + x + 1)
        let nonic = pool.add(vec![
            pool.pow(x, pool.integer(9_i32)),
            x,
            pool.integer(1_i32),
        ]);
        let cases = [
            reciprocal_of(&pool, quintic),
            pool.mul(vec![
                pool.pow(x, pool.integer(12_i32)),
                reciprocal_of(&pool, nonic),
            ]),
        ];

        for f in cases {
            let got = integrate(f, x, &pool)
                .unwrap_or_else(|e| panic!("{} must still be solved; got {e:?}", pool.display(f)));
            assert!(
                contains_root_sum(got.value, &pool),
                "{} should reach the RootSum arm; got {}",
                pool.display(f),
                pool.display(got.value)
            );
            assert_eq!(
                verify_antiderivative_status(got.value, f, x, &pool),
                Some(AntiderivativeVerification::Numeric),
                "the answer to {} must be numerically checkable, not taken on trust",
                pool.display(f)
            );
        }
    }

    /// `∫ (x⁷+3x²−1)/(x¹⁵+x⁴+2x+1)² dx` (report 10-9 §4.5): the log part is a
    /// `RootSum` over a degree-15 residue field.  Its log argument used to be a
    /// Euclidean gcd over that field (minutes); it is now read off the
    /// subresultant chain over `ℚ[t]` (Lazard–Rioboo–Trager).
    #[test]
    fn degree_fifteen_log_part_uses_the_subresultant_chain() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let den = pool.add(vec![
            pool.pow(x, pool.integer(15_i32)),
            pool.pow(x, pool.integer(4_i32)),
            pool.mul(vec![pool.integer(2_i32), x]),
            pool.integer(1_i32),
        ]);
        let num = pool.add(vec![
            pool.pow(x, pool.integer(7_i32)),
            pool.mul(vec![pool.integer(3_i32), pool.pow(x, pool.integer(2_i32))]),
            pool.integer(-1_i32),
        ]);
        let f = pool.mul(vec![num, pool.pow(den, pool.integer(-2_i32))]);
        let got = integrate(f, x, &pool).expect("degree-15 rational integral is solved");
        assert!(contains_root_sum(got.value, &pool));
        assert_eq!(
            verify_antiderivative_status(got.value, f, x, &pool),
            Some(AntiderivativeVerification::Numeric),
        );
    }

    /// The class this change does **not** cover, stated as a test rather than
    /// left to be discovered.
    ///
    /// `crate::eval`'s `root_sum` module refuses a minimal polynomial above
    /// degree 24, so a residue of degree 25 is a candidate the gate has no
    /// opinion about — and "no opinion" has to read as *reject*, because the
    /// alternative is the thing this whole change removes.  The candidate below
    /// is `∫dx/(x²⁵−1)` written as a `RootSum` over a degree-25 minimal
    /// polynomial: mathematically correct, and refused anyway.
    ///
    /// Built directly rather than reached through `integrate`, because a
    /// degree-25 denominator costs the Lazard–Rioboo–Trager number-field GCD
    /// minutes before the gate is ever consulted, and the claim under test is
    /// about the gate.
    #[test]
    fn a_root_sum_above_the_evaluable_degree_is_refused_by_the_gate() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let r = pool.symbol("$root$", Domain::Real);

        // ∫dx/(x²⁵−1) = Σ_{a²⁵=1} (a/25)·log(x−a), i.e. with c = a/25:
        //   RootSum(c²⁵ − 1/25²⁵, c . c·log(x − 25c)).
        let scale = <rug::Integer as rug::ops::Pow<u32>>::pow(rug::Integer::from(25), 25);
        let minimal = pool.add(vec![
            pool.pow(r, pool.integer(25_i32)),
            pool.rational(rug::Integer::from(-1), scale),
        ]);
        let arg = pool.add(vec![x, pool.mul(vec![pool.integer(-25_i32), r])]);
        let body = pool.mul(vec![r, pool.func("log", vec![arg])]);
        let candidate = pool.root_sum(minimal, r, body);

        let integrand = pool.pow(
            pool.add(vec![
                pool.pow(x, pool.integer(25_i32)),
                pool.integer(-1_i32),
            ]),
            pool.integer(-1_i32),
        );
        assert_eq!(
            verify_antiderivative_status(candidate, integrand, x, &pool),
            None,
            "above the degree ceiling the gate must decline, not wave it through"
        );
    }

    fn coeffs_equal(a: ExprId, b: ExprId, x: ExprId, pool: &ExprPool) -> bool {
        let ap = UniPoly::from_symbolic(a, x, pool);
        let bp = UniPoly::from_symbolic(b, x, pool);
        match (ap, bp) {
            (Ok(a), Ok(b)) => a.coefficients_i64() == b.coefficients_i64(),
            _ => a == b,
        }
    }

    // Verify the antiderivative: diff(∫f) should equal f (mod simplification).
    fn verify(expr: ExprId, x: ExprId, pool: &ExprPool) {
        let integral = integrate(expr, x, pool).unwrap();
        let deriv = diff(integral.value, x, pool).unwrap();
        assert!(
            coeffs_equal(deriv.value, expr, x, pool),
            "diff(integrate(f)) ≠ f for f = {}",
            pool.display(expr)
        );
    }

    #[test]
    fn integrate_constant() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        // ∫ 5 dx = 5x
        let r = integrate(pool.integer(5_i32), x, &pool).unwrap();
        let expected = pool.mul(vec![pool.integer(5_i32), x]);
        assert!(coeffs_equal(r.value, expected, x, &pool));
    }

    #[test]
    fn integrate_x() {
        // ∫ x dx = x²/2
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        verify(x, x, &pool);
    }

    #[test]
    fn integrate_x_squared() {
        // ∫ x² dx = x³/3
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let x2 = pool.pow(x, pool.integer(2_i32));
        verify(x2, x, &pool);
    }

    #[test]
    fn integrate_polynomial() {
        // ∫ (x² + 2x) dx = x³/3 + x²
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let expr = pool.add(vec![
            pool.pow(x, pool.integer(2_i32)),
            pool.mul(vec![pool.integer(2_i32), x]),
        ]);
        let r = integrate(expr, x, &pool).unwrap();
        // Verify by differentiation
        let d = diff(r.value, x, &pool).unwrap();
        assert!(
            coeffs_equal(d.value, expr, x, &pool),
            "diff(∫(x²+2x)) ≠ x²+2x; got {}",
            pool.display(d.value)
        );
    }

    #[test]
    fn integrate_one_over_x() {
        // ∫ x^(-1) dx = log|x|: the rule gives `log(x)`, complex for x < 0,
        // and the final real-log pass makes it `log|x|`.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let x_inv = pool.pow(x, pool.integer(-1_i32));
        let r = integrate(x_inv, x, &pool).unwrap();
        assert_eq!(r.value, pool.func("log", vec![pool.func("abs", vec![x])]));
        assert!(r
            .log
            .steps()
            .iter()
            .any(|s| s.rule_name == super::super::real_log::REAL_LOG_RULE));
        assert!(r.log.steps().iter().any(|s| s.rule_name == "log_rule"));
    }

    #[test]
    fn integrate_sin() {
        // ∫ sin(x) dx = -cos(x)
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let sin_x = pool.func("sin", vec![x]);
        let r = integrate(sin_x, x, &pool).unwrap();
        let neg_one = pool.integer(-1_i32);
        let expected = pool.mul(vec![neg_one, pool.func("cos", vec![x])]);
        assert_eq!(r.value, expected);
        assert!(r.log.steps().iter().any(|s| s.rule_name == "int_sin"));
    }

    #[test]
    fn integrate_cos() {
        // ∫ cos(x) dx = sin(x)
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let r = integrate(pool.func("cos", vec![x]), x, &pool).unwrap();
        assert_eq!(r.value, pool.func("sin", vec![x]));
    }

    #[test]
    fn integrate_exp() {
        // ∫ exp(x) dx = exp(x)
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let r = integrate(pool.func("exp", vec![x]), x, &pool).unwrap();
        assert_eq!(r.value, pool.func("exp", vec![x]));
    }

    #[test]
    fn integrate_constant_multiple() {
        // ∫ 3*x² dx = 3 * x³/3 = x³
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let expr = pool.mul(vec![pool.integer(3_i32), pool.pow(x, pool.integer(2_i32))]);
        verify(expr, x, &pool);
    }

    #[test]
    fn integrate_not_implemented() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        // `∫sin(x²)·log(x) dx` is outside every supported subset: no
        // elementary antiderivative, no closed form over the registered basis,
        // and no premise for a certificate — so the honest answer is a decline.
        // (`∫sin(x²) dx` alone is now the Fresnel `S`; see
        // `gaussian_emits_erf_and_fresnel_is_scaled`.)
        let x2 = pool.pow(x, pool.integer(2_i32));
        let f = pool.mul(vec![pool.func("sin", vec![x2]), pool.func("log", vec![x])]);
        let err = integrate(f, x, &pool);
        assert!(
            matches!(err, Err(IntegrationError::NotImplemented(_))),
            "{err:?}"
        );
    }

    // --- New rules (v0.5 Risch extension) ---

    #[test]
    fn integrate_log_x() {
        // ∫ log(x) dx = x*log(x) - x
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let log_x = pool.func("log", vec![x]);
        let r = integrate(log_x, x, &pool).unwrap();
        assert!(
            r.log.steps().iter().any(|s| s.rule_name == "int_log"),
            "should have logged int_log step"
        );
        // Structural check: result contains log(x)
        let result_str = pool.display(r.value).to_string();
        assert!(
            result_str.contains("log"),
            "result should contain log: {result_str}"
        );
    }

    #[test]
    fn integrate_exp_linear_arg() {
        // ∫ exp(2*x) dx = exp(2*x) / 2
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let two = pool.integer(2_i32);
        let two_x = pool.mul(vec![two, x]);
        let expr = pool.func("exp", vec![two_x]);
        let r = integrate(expr, x, &pool).unwrap();
        assert!(
            r.log
                .steps()
                .iter()
                .any(|s| s.rule_name == "int_exp_linear"),
            "should fire int_exp_linear"
        );
        // Structural check: result is 2^(-1) * exp(2*x)
        let result_str = pool.display(r.value).to_string();
        assert!(
            result_str.contains("exp"),
            "result should contain exp: {result_str}"
        );
    }

    #[test]
    fn integrate_x_times_exp_x() {
        // ∫ x * exp(x) dx = exp(x) * (x - 1)
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let expr = pool.mul(vec![x, pool.func("exp", vec![x])]);
        let r = integrate(expr, x, &pool).unwrap();
        assert!(
            r.log.steps().iter().any(|s| s.rule_name == "int_x_exp"),
            "should fire int_x_exp"
        );
        let result_str = pool.display(r.value).to_string();
        assert!(
            result_str.contains("exp"),
            "result should contain exp: {result_str}"
        );
    }

    #[test]
    fn integrate_const_times_x_times_exp_x() {
        // ∫ 3 * x * exp(x) dx  — constant factor should be preserved
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let three = pool.integer(3_i32);
        let expr = pool.mul(vec![three, x, pool.func("exp", vec![x])]);
        let r = integrate(expr, x, &pool).unwrap();
        assert!(
            r.log.steps().iter().any(|s| s.rule_name == "int_x_exp"),
            "should fire int_x_exp for 3*x*exp(x)"
        );
    }

    /// Numeric evaluator supporting exp/sin/cos/tan and `log(abs(.))` (the
    /// `int_x_exp`-family / trig-substitution antiderivatives use these).
    fn eval_exp_trig(expr: ExprId, x: ExprId, xv: f64, pool: &ExprPool) -> f64 {
        if expr == x {
            return xv;
        }
        match pool.get(expr) {
            ExprData::Integer(n) => n.0.to_f64(),
            ExprData::Rational(r) => r.0.to_f64(),
            ExprData::Add(args) => args.iter().map(|&a| eval_exp_trig(a, x, xv, pool)).sum(),
            ExprData::Mul(args) => args
                .iter()
                .map(|&a| eval_exp_trig(a, x, xv, pool))
                .product(),
            ExprData::Pow { base, exp } => {
                eval_exp_trig(base, x, xv, pool).powf(eval_exp_trig(exp, x, xv, pool))
            }
            ExprData::Func { ref name, ref args } if args.len() == 1 => {
                let a = eval_exp_trig(args[0], x, xv, pool);
                match name.as_str() {
                    "exp" => a.exp(),
                    "sin" => a.sin(),
                    "cos" => a.cos(),
                    "tan" => a.tan(),
                    "sec" => 1.0 / a.cos(),
                    "log" => a.ln(),
                    "abs" => a.abs(),
                    other => panic!("eval_exp_trig: unsupported func {other}"),
                }
            }
            other => panic!("eval_exp_trig: unsupported node {other:?}"),
        }
    }

    /// Integrate and assert `d/dx F = f` numerically at a few sample points.
    fn verify_exp_trig(f: ExprId, x: ExprId, pool: &ExprPool) {
        let r = integrate(f, x, pool).unwrap_or_else(|e| panic!("expected elementary: {e:?}"));
        let d = diff(r.value, x, pool).unwrap();
        let ds = simplify(d.value, pool).value;
        for &xv in &[0.3_f64, 0.7, 1.1] {
            let lhs = eval_exp_trig(ds, x, xv, pool);
            let rhs = eval_exp_trig(f, x, xv, pool);
            assert!(
                (lhs - rhs).abs() < 1e-6,
                "d/dx F ≠ f at x={xv}: {lhs} vs {rhs}\n  F = {}",
                pool.display(r.value)
            );
        }
    }

    #[test]
    fn integrate_x_times_exp_neg3x() {
        // ∫ x·exp(-3x) dx — Bug #1 (PR #153 dsolve fallback): the engine
        // previously declined this with "irreducible product of var-dependent
        // factors" because `try_x_times_func` only matches `exp(var)` exactly
        // (a=1) and `needs_exp_risch` only routes `poly·exp(linear)` to Risch
        // when the surrounding polynomial has degree ≥ 2.  For a≠1, x·exp(a·x)
        // (degree-1 poly) fell into neither path.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let neg3 = pool.integer(-3_i32);
        let neg3x = pool.mul(vec![neg3, x]);
        let expr = pool.mul(vec![x, pool.func("exp", vec![neg3x])]);
        verify_exp_trig(expr, x, &pool);
    }

    #[test]
    fn integrate_x_times_exp_2x_plus_1() {
        // ∫ x·exp(2x+1) dx — non-unit rate AND nonzero additive constant; also
        // outside `try_x_times_func` (eta = 2x+1 ≠ x).
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let two_x = pool.mul(vec![pool.integer(2_i32), x]);
        let two_x_plus_1 = pool.add(vec![two_x, pool.integer(1_i32)]);
        let expr = pool.mul(vec![x, pool.func("exp", vec![two_x_plus_1])]);
        verify_exp_trig(expr, x, &pool);
    }

    #[test]
    fn integrate_x_squared_times_exp_neg_x() {
        // ∫ x²·exp(-x) dx — degree-2 poly with non-unit rate (already routed to
        // Risch before this fix; regression check that it still works).
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let neg_x = pool.mul(vec![pool.integer(-1_i32), x]);
        let expr = pool.mul(vec![
            pool.pow(x, pool.integer(2_i32)),
            pool.func("exp", vec![neg_x]),
        ]);
        verify_exp_trig(expr, x, &pool);
    }

    #[test]
    fn integrate_x_times_exp_x_unaffected() {
        // ∫ x·exp(x) dx still goes through `int_x_exp` (basic engine), not Risch.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let expr = pool.mul(vec![x, pool.func("exp", vec![x])]);
        let r = integrate(expr, x, &pool).unwrap();
        assert!(
            r.log.steps().iter().any(|s| s.rule_name == "int_x_exp"),
            "x*exp(x) should still fire int_x_exp"
        );
        verify_exp_trig(expr, x, &pool);
    }

    // -- Polynomial × trig products (int_poly_trig_ibp) -----------------------

    #[test]
    fn integrate_x_times_sin() {
        // ∫ x·sin(x) dx = sin(x) − x·cos(x)
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let expr = pool.mul(vec![x, pool.func("sin", vec![x])]);
        let r = integrate(expr, x, &pool).unwrap();
        assert!(
            r.log
                .steps()
                .iter()
                .any(|s| s.rule_name == "int_poly_trig_ibp"),
            "x·sin(x) should fire int_poly_trig_ibp"
        );
        verify_exp_trig(expr, x, &pool);
    }

    #[test]
    fn integrate_x_times_cos() {
        // ∫ x·cos(x) dx = cos(x) + x·sin(x)
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let expr = pool.mul(vec![x, pool.func("cos", vec![x])]);
        verify_exp_trig(expr, x, &pool);
    }

    #[test]
    fn integrate_x_squared_times_sin() {
        // ∫ x²·sin(x) dx (repeated IBP)
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let expr = pool.mul(vec![
            pool.pow(x, pool.integer(2_i32)),
            pool.func("sin", vec![x]),
        ]);
        verify_exp_trig(expr, x, &pool);
    }

    #[test]
    fn integrate_x_squared_times_cos() {
        // ∫ x²·cos(x) dx (repeated IBP)
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let expr = pool.mul(vec![
            pool.pow(x, pool.integer(2_i32)),
            pool.func("cos", vec![x]),
        ]);
        verify_exp_trig(expr, x, &pool);
    }

    #[test]
    fn integrate_poly_times_sin() {
        // ∫ (x²+1)·sin(x) dx
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let poly = pool.add(vec![pool.pow(x, pool.integer(2_i32)), pool.integer(1_i32)]);
        let expr = pool.mul(vec![poly, pool.func("sin", vec![x])]);
        verify_exp_trig(expr, x, &pool);
    }

    #[test]
    fn integrate_x_times_sin_linear_arg() {
        // ∫ x·sin(2x+1) dx — linear (non-unit) trig argument.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let arg = pool.add(vec![
            pool.mul(vec![pool.integer(2_i32), x]),
            pool.integer(1_i32),
        ]);
        let expr = pool.mul(vec![x, pool.func("sin", vec![arg])]);
        verify_exp_trig(expr, x, &pool);
    }

    // -- Exponential × trig products (int_exp_trig_ibp) -----------------------

    #[test]
    fn integrate_exp_times_sin() {
        // ∫ exp(x)·sin(x) dx = ½·exp(x)·(sin(x) − cos(x))
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let expr = pool.mul(vec![pool.func("exp", vec![x]), pool.func("sin", vec![x])]);
        let r = integrate(expr, x, &pool).unwrap();
        assert!(
            r.log
                .steps()
                .iter()
                .any(|s| s.rule_name == "int_exp_trig_ibp"),
            "exp(x)·sin(x) should fire int_exp_trig_ibp"
        );
        verify_exp_trig(expr, x, &pool);
    }

    #[test]
    fn integrate_exp_times_cos() {
        // ∫ exp(x)·cos(x) dx = ½·exp(x)·(sin(x) + cos(x))
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let expr = pool.mul(vec![pool.func("exp", vec![x]), pool.func("cos", vec![x])]);
        verify_exp_trig(expr, x, &pool);
    }

    #[test]
    fn integrate_exp2x_times_cos3x() {
        // ∫ exp(2x)·cos(3x) dx = exp(2x)·(3·sin(3x) + 2·cos(3x))/13
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let two_x = pool.mul(vec![pool.integer(2_i32), x]);
        let three_x = pool.mul(vec![pool.integer(3_i32), x]);
        let expr = pool.mul(vec![
            pool.func("exp", vec![two_x]),
            pool.func("cos", vec![three_x]),
        ]);
        verify_exp_trig(expr, x, &pool);
    }

    // -- Regressions: existing paths untouched by the new fast-paths ----------

    #[test]
    fn integrate_x_times_exp_x_still_int_x_exp() {
        // ∫ x·exp(x) dx still routes through int_x_exp (not the new trig paths).
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let expr = pool.mul(vec![x, pool.func("exp", vec![x])]);
        let r = integrate(expr, x, &pool).unwrap();
        assert!(
            r.log.steps().iter().any(|s| s.rule_name == "int_x_exp"),
            "x·exp(x) should still fire int_x_exp"
        );
    }

    #[test]
    fn integrate_log_still_works() {
        // ∫ log(x) dx = x·log(x) − x
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        verify_exp_trig(pool.func("log", vec![x]), x, &pool);
    }

    #[test]
    fn integrate_x_times_log_still_works() {
        // ∫ x·log(x) dx = x²·log(x)/2 − x²/4
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let expr = pool.mul(vec![x, pool.func("log", vec![x])]);
        verify_exp_trig(expr, x, &pool);
    }

    #[test]
    #[ignore = "Bug #2 (PR #153 follow-up): ∫ tan(x)·sin(x) dx = ln|sec(x)+tan(x)| - sin(x) \
                requires a Pythagorean-identity rewrite (sin² = 1 - cos² to split \
                sin²/cos into sec - cos) plus `sec` integration support, neither of \
                which exist yet. Out of scope for the contained routing fix in this \
                PR; tracked separately."]
    fn integrate_tan_times_sin() {
        // ∫ tan(x)·sin(x) dx = ln|sec(x) + tan(x)| − sin(x) — Bug #2.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let expr = pool.mul(vec![pool.func("tan", vec![x]), pool.func("sin", vec![x])]);
        verify_exp_trig(expr, x, &pool);
    }

    #[test]
    fn integrate_one_over_linear() {
        // ∫ 1/(2*x + 3) dx = log(2*x + 3) / 2
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let two = pool.integer(2_i32);
        let three = pool.integer(3_i32);
        let linear = pool.add(vec![pool.mul(vec![two, x]), three]);
        let expr = pool.pow(linear, pool.integer(-1_i32));
        let r = integrate(expr, x, &pool).unwrap();
        assert!(
            r.log
                .steps()
                .iter()
                .any(|s| s.rule_name == "int_linear_inv"),
            "should fire int_linear_inv"
        );
        let result_str = pool.display(r.value).to_string();
        assert!(
            result_str.contains("log"),
            "result should contain log: {result_str}"
        );
    }

    #[test]
    fn integrate_x_cubed_plus_2x() {
        // ∫ (x³ + 2x) dx — antiderivative check
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let expr = pool.add(vec![
            pool.pow(x, pool.integer(3_i32)),
            pool.mul(vec![pool.integer(2_i32), x]),
        ]);
        verify(expr, x, &pool);
    }

    #[test]
    fn integrate_derivation_log_nonempty() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let r = integrate(pool.pow(x, pool.integer(2_i32)), x, &pool).unwrap();
        assert!(
            !r.log.is_empty(),
            "integration should produce a derivation log"
        );
        assert!(r
            .log
            .steps()
            .iter()
            .any(|s| s.rule_name == "int_power_rule"));
    }

    #[test]
    fn integrate_sqrt_x() {
        // ∫ sqrt(x) dx  should succeed (linear P)
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let sqrt_x = pool.func("sqrt", vec![x]);
        let result = integrate(sqrt_x, x, &pool);
        match &result {
            Ok(r) => println!("sqrt(x) integral = {}", pool.display(r.value)),
            Err(e) => println!("ERROR: {e}"),
        }
        assert!(result.is_ok(), "∫ sqrt(x) dx failed: {:?}", result);
    }

    #[test]
    fn integrate_inv_sqrt_x() {
        // ∫ 1/sqrt(x) dx = 2·sqrt(x)
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let sqrt_x = pool.func("sqrt", vec![x]);
        let inv_sqrt_x = pool.pow(sqrt_x, pool.integer(-1_i32));
        let result = integrate(inv_sqrt_x, x, &pool);
        match &result {
            Ok(r) => println!("1/sqrt(x) integral = {}", pool.display(r.value)),
            Err(e) => println!("ERROR: {e}"),
        }
        assert!(result.is_ok(), "∫ 1/sqrt(x) dx failed: {:?}", result);
    }

    #[test]
    fn integrate_sqrt_x2_plus_1() {
        // ∫ sqrt(x²+1) dx  should succeed (quadratic P)
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let p_expr = pool.add(vec![pool.pow(x, pool.integer(2_i32)), pool.integer(1_i32)]);
        let sqrt_p = pool.func("sqrt", vec![p_expr]);
        let result = integrate(sqrt_p, x, &pool);
        match &result {
            Ok(r) => println!("sqrt(x^2+1) integral = {}", pool.display(r.value)),
            Err(e) => println!("ERROR: {e}"),
        }
        assert!(result.is_ok(), "∫ sqrt(x²+1) dx failed: {:?}", result);
    }

    // -----------------------------------------------------------------------
    // Risch Gap 6: crash fix + known-non-elementary certification
    // -----------------------------------------------------------------------

    /// Build `f(arg) / denom` as `Mul([f(arg), denom^(-1)])`.
    fn over(pool: &ExprPool, num: ExprId, denom: ExprId) -> ExprId {
        let inv = pool.pow(denom, pool.integer(-1_i32));
        pool.mul(vec![num, inv])
    }

    /// Assert `∫src dx` comes back as a gate-verified answer naming exactly
    /// `basis`.  Verification is by differentiation against the *original*
    /// integrand, never by comparing printed forms.
    ///
    /// The *parametric* gate, because that is the gate the emitter itself used:
    /// it binds `π` to its value instead of treating it as a free symbol, and
    /// an exact Gaussian or Fresnel constant names `π`.  The plain gate would
    /// hand `eval_interp` an unbound symbol and report a decline that says
    /// nothing about the answer.
    fn assert_emits(f: ExprId, x: ExprId, pool: &ExprPool, basis: &[&str]) -> ExprId {
        let r = integrate(f, x, pool)
            .unwrap_or_else(|e| panic!("∫ {} dx should emit {basis:?}; got {e}", pool.display(f)));
        assert_eq!(
            super::super::special::basis_functions_used(r.value, pool),
            basis,
            "∫ {} dx = {}",
            pool.display(f),
            pool.display(r.value)
        );
        assert!(
            verify_antiderivative_status_parametric(r.value, f, x, pool).is_some(),
            "emitted {} for ∫ {} dx but d/dx F ≠ f",
            pool.display(r.value),
            pool.display(f)
        );
        r.value
    }

    #[test]
    fn sin_over_x_emits_si() {
        // ∫ sin(x)/x dx = Si(x).  This used to be refused with `E-INT-004`
        // *by a matcher that already knew the name of the answer*.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let f = over(&pool, pool.func("sin", vec![x]), x);
        assert_emits(f, x, &pool, &["Si"]);
    }

    #[test]
    fn cos_over_x_emits_ci() {
        // ∫ cos(x)/x dx = Ci(x).
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let f = over(&pool, pool.func("cos", vec![x]), x);
        assert_emits(f, x, &pool, &["Ci"]);
    }

    #[test]
    fn exp_over_x_emits_ei() {
        // ∫ exp(x)/x dx = Ei(x).
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let f = over(&pool, pool.func("exp", vec![x]), x);
        assert_emits(f, x, &pool, &["Ei"]);
    }

    #[test]
    fn gaussian_emits_erf_and_fresnel_is_scaled() {
        // Reached from the *cascade* arm, not the `known_nonelementary`
        // pre-check: neither shape is in that matcher's table.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let x2 = pool.pow(x, pool.integer(2_i32));

        let gauss = pool.func("exp", vec![pool.mul(vec![pool.integer(-1_i32), x2])]);
        assert_emits(gauss, x, &pool, &["erf"]);

        // The Fresnel scaling is the content of the reduction, and the gate is
        // what enforces it: `∫sin(x²)dx = √(π/2)·S(x√(2/π))`, not `S(x)`.
        let s = pool.func("sin", vec![x2]);
        let f = assert_emits(s, x, &pool, &["fresnels"]);
        let unscaled = pool.func("fresnels", vec![x]);
        assert_ne!(f, unscaled);
        assert!(
            verify_antiderivative_status(unscaled, s, x, &pool).is_none(),
            "unscaled S(x) must not verify against sin(x²)"
        );

        let c = pool.func("cos", vec![x2]);
        assert_emits(c, x, &pool, &["fresnelc"]);
    }

    #[test]
    fn log_over_one_plus_x_emits_dilog() {
        // ∫ log(x)/(1+x) dx = log(x)log(1+x) + Li₂(−x).
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let den = pool.add(vec![pool.integer(1_i32), x]);
        let f = over(&pool, pool.func("log", vec![x]), den);
        assert_emits(f, x, &pool, &["dilog"]);
    }

    /// The emitter must not be able to manufacture a certificate, and an
    /// elementary integrand must not be captured by it.
    #[test]
    fn emission_never_displaces_an_elementary_answer() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        // ∫2x·exp(−x²) dx = −exp(−x²): elementary, and the Gaussian matcher
        // must not turn it into an `erf`.
        let arg = pool.mul(vec![pool.integer(-1_i32), pool.pow(x, pool.integer(2_i32))]);
        let f = pool.mul(vec![pool.integer(2_i32), x, pool.func("exp", vec![arg])]);
        let r = integrate(f, x, &pool).expect("elementary");
        assert!(
            super::super::special::basis_functions_used(r.value, &pool).is_empty(),
            "∫2x·exp(−x²) dx must stay elementary; got {}",
            pool.display(r.value)
        );
    }

    #[test]
    fn cos_over_linear_is_nonelementary() {
        // ∫ cos(x)/(2x+1) dx is a shifted Ci — non-elementary.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let denom = pool.add(vec![
            pool.mul(vec![pool.integer(2_i32), x]),
            pool.integer(1_i32),
        ]);
        let f = over(&pool, pool.func("cos", vec![x]), denom);
        let r = integrate(f, x, &pool);
        assert!(
            matches!(r, Err(IntegrationError::NonElementary(_))),
            "∫ cos(x)/(2x+1) dx should be NonElementary; got {r:?}"
        );
    }

    #[test]
    fn one_over_log_emits_li() {
        // ∫ 1/log(x) dx = li(x).
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let f = pool.pow(pool.func("log", vec![x]), pool.integer(-1_i32));
        assert_emits(f, x, &pool, &["li"]);
    }

    #[test]
    fn exp_over_x_squared_reduces_onto_ei() {
        // ∫ exp(x)/x² dx = Ei(x) − eˣ/x.  This asserted `NonElementary` until
        // the by-parts reduction for `n ≥ 2` existed: still non-elementary, but
        // no longer a refusal, because the reduction onto `∫eˣ/x dx` is one
        // integration by parts and the answer is gate-verified.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let x2 = pool.pow(x, pool.integer(2_i32));
        let f = over(&pool, pool.func("exp", vec![x]), x2);
        assert_emits(f, x, &pool, &["Ei"]);
    }

    #[test]
    fn exp_of_a_negative_square_over_x_is_ei_of_a_square() {
        // ∫ exp(−x²)/x dx is `Ei(−x²)/2` — non-elementary, expressible over the
        // basis, and *not* in the table, because the reduction needs a quadratic
        // argument rather than a linear one.  It was the witness of a sound
        // "not elementary" certificate that would be false if re-read as "not
        // expressible over the basis either"; the composite pass after the
        // verdict now answers it, still classified non-elementary.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let arg = pool.mul(vec![pool.integer(-1_i32), pool.pow(x, pool.integer(2_i32))]);
        let f = over(&pool, pool.func("exp", vec![arg]), x);
        let r = integrate_classified(f, x, &pool).expect("∫ exp(−x²)/x dx = Ei(−x²)/2");
        assert_eq!(r.basis(), ["Ei"], "∫ exp(−x²)/x dx");
        assert!(verify_antiderivative_status(r.antiderivative(), f, x, &pool).is_some());
    }

    #[test]
    fn log_over_x_is_elementary_not_misclassified() {
        // ∫ log(x)/x dx = log(x)²/2 is ELEMENTARY — the pre-check must NOT fire
        // (log is not in the special set; only 1/log triggers the li case).
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let f = over(&pool, pool.func("log", vec![x]), x);
        let r = integrate(f, x, &pool);
        assert!(
            !matches!(r, Err(IntegrationError::NonElementary(_))),
            "∫ log(x)/x dx must not be flagged NonElementary; got {r:?}"
        );
    }

    #[test]
    fn x_times_sin_over_x_not_flagged() {
        // x·sin(x)/x = sin(x) is elementary; the extra `var` factor must block
        // the (otherwise tempting) Si pattern match.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let num = pool.mul(vec![x, pool.func("sin", vec![x])]);
        let f = over(&pool, num, x);
        // After construction this may auto-simplify, but the matcher itself must
        // not certify NonElementary on the raw structural form.
        assert!(
            known_nonelementary(f, x, &pool).is_none(),
            "x·sin(x)/x must not be certified NonElementary"
        );
    }

    #[test]
    fn rational_integration_via_fallback() {
        // ∫ 1/(x²−1) dx is solved by the Rothstein–Trager fallback (rule engine
        // returns NotImplemented first).
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let den = pool.add(vec![pool.pow(x, pool.integer(2_i32)), pool.integer(-1_i32)]);
        let f = pool.pow(den, pool.integer(-1_i32));
        let r = integrate(f, x, &pool);
        assert!(
            r.is_ok(),
            "∫ 1/(x²−1) dx should integrate via fallback; got {r:?}"
        );
        // Result should contain logarithms.
        assert!(
            pool.display(r.unwrap().value).to_string().contains("log"),
            "expected log terms in the antiderivative"
        );
    }

    #[test]
    fn power_rule_not_regressed_by_fallback() {
        // ∫ x⁻² dx = −x⁻¹ must still come from the power rule, not the fallback.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let f = pool.pow(x, pool.integer(-2_i32));
        let r = integrate(f, x, &pool).unwrap();
        // d/dx result == x⁻².
        let d = diff(r.value, x, &pool).unwrap();
        for &xv in &[1.5_f64, 2.5] {
            let lhs = eval_simple(d.value, x, xv, &pool);
            assert!(
                (lhs - xv.powi(-2)).abs() < 1e-9,
                "power rule regressed at {xv}"
            );
        }
    }

    #[test]
    fn arctan_case_via_fallback() {
        // ∫ 1/(x²+1) dx = atan(x), via the Rothstein–Trager / arctan fallback.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let den = pool.add(vec![pool.pow(x, pool.integer(2_i32)), pool.integer(1_i32)]);
        let f = pool.pow(den, pool.integer(-1_i32));
        let r = integrate(f, x, &pool);
        assert!(r.is_ok(), "∫ 1/(x²+1) dx should integrate; got {r:?}");
        assert!(pool.display(r.unwrap().value).to_string().contains("atan"));
    }

    fn eval_simple(expr: ExprId, x: ExprId, xv: f64, pool: &ExprPool) -> f64 {
        if expr == x {
            return xv;
        }
        match pool.get(expr) {
            ExprData::Integer(n) => n.0.to_f64(),
            ExprData::Rational(r) => r.0.to_f64(),
            ExprData::Add(args) => args.iter().map(|&a| eval_simple(a, x, xv, pool)).sum(),
            ExprData::Mul(args) => args.iter().map(|&a| eval_simple(a, x, xv, pool)).product(),
            ExprData::Pow { base, exp } => {
                eval_simple(base, x, xv, pool).powf(eval_simple(exp, x, xv, pool))
            }
            other => panic!("eval_simple: unsupported {other:?}"),
        }
    }

    #[test]
    fn plain_sin_not_flagged() {
        // ∫ sin(x) dx = -cos(x): a bare special function (no denominator) is fine.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let f = pool.func("sin", vec![x]);
        assert!(integrate(f, x, &pool).is_ok());
        assert!(known_nonelementary(f, x, &pool).is_none());
    }

    // -----------------------------------------------------------------------
    // Logarithmic-derivative rule: ∫ (h'/h)·log(h)^n dx
    // -----------------------------------------------------------------------

    /// Numeric evaluator supporting log (the rule emits log/log-of-log terms).
    fn eval_log(expr: ExprId, x: ExprId, xv: f64, pool: &ExprPool) -> f64 {
        if expr == x {
            return xv;
        }
        match pool.get(expr) {
            ExprData::Integer(n) => n.0.to_f64(),
            ExprData::Rational(r) => r.0.to_f64(),
            ExprData::Add(args) => args.iter().map(|&a| eval_log(a, x, xv, pool)).sum(),
            ExprData::Mul(args) => args.iter().map(|&a| eval_log(a, x, xv, pool)).product(),
            ExprData::Pow { base, exp } => {
                eval_log(base, x, xv, pool).powf(eval_log(exp, x, xv, pool))
            }
            ExprData::Func { ref name, ref args } if args.len() == 1 => {
                let a = eval_log(args[0], x, xv, pool);
                match name.as_str() {
                    "log" => a.ln(),
                    other => panic!("eval_log: unsupported func {other}"),
                }
            }
            other => panic!("eval_log: unsupported node {other:?}"),
        }
    }

    /// Integrate and assert `d/dx F = integrand` numerically at a few points > 1
    /// (so all logs are positive).
    fn verify_log(f: ExprId, x: ExprId, pool: &ExprPool) {
        let r = integrate(f, x, pool).unwrap_or_else(|e| panic!("expected elementary: {e:?}"));
        let d = diff(r.value, x, pool).unwrap();
        let ds = simplify(d.value, pool).value;
        for &xv in &[1.3_f64, 2.1, 3.4] {
            let lhs = eval_log(ds, x, xv, pool);
            let rhs = eval_log(f, x, xv, pool);
            assert!(
                (lhs - rhs).abs() < 1e-7,
                "d/dx F ≠ f at x={xv}: {lhs} vs {rhs}\n  F = {}",
                pool.display(r.value)
            );
        }
    }

    #[test]
    fn log_derivative_one_over_x_log_x() {
        // ∫ 1/(x·log x) dx = log(log x)   (n = −1)
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let logx = pool.func("log", vec![x]);
        let f = pool.mul(vec![
            pool.pow(x, pool.integer(-1)),
            pool.pow(logx, pool.integer(-1)),
        ]);
        verify_log(f, x, &pool);
        let r = integrate(f, x, &pool).unwrap();
        assert!(
            pool.display(r.value).to_string().contains("log(log"),
            "expected log(log(x)); got {}",
            pool.display(r.value)
        );
    }

    #[test]
    fn log_derivative_negative_powers() {
        // ∫ 1/(x·log(x)^2) dx = −1/log(x)   (n = −2)
        // ∫ 1/(x·log(x)^3) dx = −1/(2·log(x)^2)   (n = −3)
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let logx = pool.func("log", vec![x]);
        for m in [2_i32, 3] {
            let f = pool.mul(vec![
                pool.pow(x, pool.integer(-1)),
                pool.pow(logx, pool.integer(-m)),
            ]);
            verify_log(f, x, &pool);
        }
    }

    #[test]
    fn log_derivative_polynomial_argument() {
        // ∫ (2x/(x²+1))·1/log(x²+1) dx = log(log(x²+1))   (h = x²+1, n = −1)
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let h = pool.add(vec![pool.pow(x, pool.integer(2_i32)), pool.integer(1_i32)]);
        let logh = pool.func("log", vec![h]);
        let dh_over_h = pool.mul(vec![pool.integer(2_i32), x, pool.pow(h, pool.integer(-1))]);
        let f = pool.mul(vec![dh_over_h, pool.pow(logh, pool.integer(-1))]);
        verify_log(f, x, &pool);
    }

    #[test]
    fn log_derivative_does_not_misfire() {
        // The rule must fire ONLY when the coefficient is exactly h'/h.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let logx = pool.func("log", vec![x]);

        // ∫ 1/log(x) dx: coefficient 1 ≠ 1/x, so the log-derivative rule must
        // not fire.  The answer comes from the `li` emitter instead, and the
        // point of the assertion is that it is *not* elementary.
        let f = pool.pow(logx, pool.integer(-1));
        assert!(try_log_derivative(f, x, &pool).is_none(), "1 ≠ 1/x");
        let r = integrate(f, x, &pool).expect("∫dx/log x = li(x)");
        assert_eq!(
            super::super::special::basis_functions_used(r.value, &pool),
            ["li"],
            "∫ 1/log(x) dx must stay non-elementary; got {}",
            pool.display(r.value)
        );

        // ∫ x/log(x) dx: coefficient x ≠ 1/x → the rule must not produce a
        // result.  The answer is `Ei(2·log x)`, from the `li`-part pass, and it
        // must not be elementary.
        let f = pool.mul(vec![x, pool.pow(logx, pool.integer(-1))]);
        assert!(try_log_derivative(f, x, &pool).is_none(), "x ≠ 1/x");
        let r = integrate(f, x, &pool).expect("∫ x/log(x) dx = Ei(2·log x)");
        assert_eq!(
            super::super::special::basis_functions_used(r.value, &pool),
            ["Ei"],
            "∫ x/log(x) dx must stay non-elementary; got {}",
            pool.display(r.value)
        );
    }

    // -----------------------------------------------------------------------
    // Definite integration (FTC wrapper)
    // -----------------------------------------------------------------------

    /// Minimal numeric evaluator for closed-form definite-integral results
    /// (Integer/Rational/Add/Mul/Pow/log/atan/sqrt; no free symbols expected).
    fn eval_num(expr: ExprId, pool: &ExprPool) -> f64 {
        match pool.get(expr) {
            // `atan(1)` folds to `π/4` (G4 special values).
            ExprData::Symbol { ref name, .. } if name == "pi" => std::f64::consts::PI,
            ExprData::Integer(n) => n.0.to_f64(),
            ExprData::Rational(r) => r.0.to_f64(),
            ExprData::Add(args) => args.iter().map(|&a| eval_num(a, pool)).sum(),
            ExprData::Mul(args) => args.iter().map(|&a| eval_num(a, pool)).product(),
            ExprData::Pow { base, exp } => {
                let b = eval_num(base, pool);
                if let ExprData::Integer(n) = pool.get(exp) {
                    if let Some(k) = n.0.to_i32() {
                        return b.powi(k);
                    }
                }
                b.powf(eval_num(exp, pool))
            }
            ExprData::Func { ref name, ref args } if args.len() == 1 => {
                let a = eval_num(args[0], pool);
                match name.as_str() {
                    "log" => a.ln(),
                    "atan" => a.atan(),
                    "sqrt" => a.sqrt(),
                    other => panic!("eval_num: unsupported func {other}"),
                }
            }
            other => panic!("eval_num: unsupported {other:?}"),
        }
    }

    fn assert_num(result: ExprId, expected: f64, pool: &ExprPool) {
        let got = eval_num(result, pool);
        assert!(
            (got - expected).abs() < 1e-9,
            "definite integral = {got}, expected {expected}"
        );
    }

    #[test]
    fn definite_x_squared_0_1() {
        // ∫_0^1 x² dx = 1/3.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let f = pool.pow(x, pool.integer(2_i32));
        let r = integrate_definite(f, x, pool.integer(0_i32), pool.integer(1_i32), &pool).unwrap();
        assert_num(r.value, 1.0 / 3.0, &pool);
    }

    #[test]
    fn definite_two_x_0_1() {
        // ∫_0^1 2x dx = 1.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let f = pool.mul(vec![pool.integer(2_i32), x]);
        let r = integrate_definite(f, x, pool.integer(0_i32), pool.integer(1_i32), &pool).unwrap();
        assert_num(r.value, 1.0, &pool);
    }

    #[test]
    fn definite_one_over_x_1_2() {
        // ∫_1^2 1/x dx = log(2).
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let f = pool.pow(x, pool.integer(-1_i32));
        let r = integrate_definite(f, x, pool.integer(1_i32), pool.integer(2_i32), &pool).unwrap();
        assert_num(r.value, 2.0_f64.ln(), &pool);
    }

    // ── The antiderivative gate's non-finite-sample rule ─────────────────────
    //
    // Three rows, three verdicts — see `classify_sample`.  Each test states the
    // row it pins, because getting any one of them wrong either admits a wrong
    // answer or declines a right one.

    /// **Row 2 — `f` finite, `F′` non-finite ⇒ refuse.**  Charlwood #35, pinned
    /// at the gate rather than at the route that produced it.
    ///
    /// `∫x·asec(x)/√(x²−1) dx` was closed with
    /// `√(x²−1)·acos(1/x) − log(x + √(x²))`.  `√(x²)` is `|x|`, so the
    /// logarithm is `log(0)` for every `x < −1`; the answer is undefined on an
    /// entire component of the integrand's domain, and the integrand there is
    /// an ordinary finite real (`−2.418…` at `x = −2`).  The gate used to
    /// `continue` past exactly those samples and admit the candidate on the
    /// positive six alone.
    #[test]
    fn gate_refuses_an_antiderivative_with_a_domain_hole() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let x2 = pool.pow(x, pool.integer(2_i32));
        let one = pool.integer(1_i32);
        let neg1 = pool.integer(-1_i32);

        // f = x·acos(1/x)/√(x²−1)
        let radicand = pool.add(vec![x2, neg1]);
        let root = pool.func("sqrt", vec![radicand]);
        let acos_inv = pool.func("acos", vec![pool.pow(x, neg1)]);
        let f = pool.mul(vec![x, acos_inv, pool.pow(root, neg1)]);

        // F = √(x²−1)·acos(1/x) − log(x + √(x²))   — the answer with the hole.
        let abs_like = pool.func("sqrt", vec![x2]);
        let log_term = pool.func("log", vec![pool.add(vec![x, abs_like])]);
        let holed = pool.add(vec![
            pool.mul(vec![root, acos_inv]),
            pool.mul(vec![neg1, log_term]),
        ]);

        // The premise: at x = −2 the integrand is finite and F′ is not.
        let mut env = HashMap::new();
        env.insert(x, -2.0_f64);
        let d = simplify(crate::diff::diff(holed, x, &pool).unwrap().value, &pool).value;
        assert!(
            crate::jit::eval_interp(f, &env, &pool).is_some_and(|v| v.is_finite()),
            "premise: the integrand must be finite at x = −2"
        );
        assert!(
            crate::jit::eval_interp(d, &env, &pool).map_or(true, |v| !v.is_finite()),
            "premise: the candidate's derivative must be undefined at x = −2"
        );

        assert!(
            verify_antiderivative_status(holed, f, x, &pool).is_none(),
            "an antiderivative undefined where the integrand is finite must not verify"
        );

        // And the gate is not merely refusing everything for this integrand.
        // The two-branch answer is `√(x²−1)·acos(1/x) − sgn(x)·log|x|` —
        // spelled here with `√(x²)` for `|x|` and `x/√(x²)` for `sgn(x)`,
        // because the kernel has no differentiation rule for `abs`.  (Note the
        // `sgn`: `d/dx acos(1/x)` is `1/(|x|√(x²−1))`, not `1/(x√(x²−1))`, so
        // plain `−log|x|` is right only on `x > 1` and is off by `−2/x` below
        // `−1`.)  It is defined on both components and it verifies.
        let sgn = pool.mul(vec![x, pool.pow(abs_like, neg1)]);
        let correct = pool.add(vec![
            pool.mul(vec![root, acos_inv]),
            pool.mul(vec![neg1, sgn, pool.func("log", vec![abs_like])]),
        ]);
        assert!(
            verify_antiderivative_status(correct, f, x, &pool).is_some(),
            "the branch-correct answer must still verify"
        );
        let _ = one;
    }

    /// **Row 3 — both sides non-finite ⇒ no information.**  `∫x/√(1−x²) dx` is
    /// `−√(1−x²)`; outside `[−1, 1]` the radical is imaginary in the integrand
    /// *and* in the derivative, and the eight grid points that land there must
    /// be skipped rather than held against a correct answer.
    #[test]
    fn gate_skips_a_singularity_shared_by_both_sides() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let neg1 = pool.integer(-1_i32);
        let radicand = pool.add(vec![
            pool.integer(1_i32),
            pool.mul(vec![neg1, pool.pow(x, pool.integer(2_i32))]),
        ]);
        let root = pool.func("sqrt", vec![radicand]);
        let f = pool.mul(vec![x, pool.pow(root, neg1)]);
        let cand = pool.mul(vec![neg1, root]);

        // Premise: at x = 2.1719 neither side is a finite real.
        let mut env = HashMap::new();
        env.insert(x, 2.1719_f64);
        let d = simplify(crate::diff::diff(cand, x, &pool).unwrap().value, &pool).value;
        for (name, e) in [("integrand", f), ("derivative", d)] {
            assert!(
                crate::jit::eval_interp(e, &env, &pool).map_or(true, |v| !v.is_finite()),
                "premise: the {name} must be undefined at x = 2.1719"
            );
        }

        assert!(
            verify_antiderivative_status(cand, f, x, &pool).is_some(),
            "−√(1−x²) is the antiderivative of x/√(1−x²) and must verify"
        );
    }

    /// **Row 3 again — `f` non-finite, `F′` finite ⇒ no information.**
    ///
    /// This is the asymmetry that keeps the rule from over-tightening.
    /// `∫ x·√(x−1)/√(x−1) dx` is `x²/2`, whose derivative `x` is finite on all
    /// of `ℝ` while the integrand is undefined below `1`.  The answer is
    /// correct — `F′ = f` wherever `f` means anything — and the six negative
    /// samples, where only the integrand fails, must not be evidence against
    /// it.
    #[test]
    fn gate_ignores_samples_outside_the_integrands_domain() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let root = pool.func("sqrt", vec![pool.add(vec![x, pool.integer(-1_i32)])]);
        let f = pool.mul(vec![x, root, pool.pow(root, pool.integer(-1_i32))]);
        let big = pool.mul(vec![pool.rational(1, 2), pool.pow(x, pool.integer(2_i32))]);

        // Premise: at x = −2.1719 the integrand is undefined and F′ is not.
        let mut env = HashMap::new();
        env.insert(x, -2.1719_f64);
        let d = simplify(crate::diff::diff(big, x, &pool).unwrap().value, &pool).value;
        assert!(
            crate::jit::eval_interp(f, &env, &pool).map_or(true, |v| !v.is_finite()),
            "premise: the integrand must be undefined at x = −2.1719"
        );
        assert!(
            crate::jit::eval_interp(d, &env, &pool).is_some_and(|v| v.is_finite()),
            "premise: the candidate's derivative must be finite at x = −2.1719"
        );

        assert!(
            verify_antiderivative_status(big, f, x, &pool).is_some(),
            "a correct antiderivative defined beyond the integrand's domain must verify"
        );
    }

    // ── Interior-pole detection ──────────────────────────────────────────────
    //
    // Before this guard existed, each of these returned a clean, plausible,
    // wrong value via the FTC difference instead of erroring: `∫_{-1}^{1} x^{-2}`
    // gave `-2`, and the two log cases gave residuals containing `log(-1)`.

    fn assert_improper(r: Result<DerivedExpr<ExprId>, IntegrationError>, what: &str) {
        match r {
            Err(IntegrationError::NotImplemented(msg)) => {
                assert!(
                    msg.contains("pole"),
                    "{what}: expected a pole diagnostic, got: {msg}"
                );
            }
            Err(other) => panic!("{what}: expected NotImplemented, got {other:?}"),
            Ok(value) => panic!("{what}: expected an error, got {:?}", value.value),
        }
    }

    #[test]
    fn definite_pole_at_origin_inverse_square_is_rejected() {
        // ∫_{-1}^{1} x^{-2} dx diverges; naive FTC gives F(1) − F(−1) = −2.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let f = pool.pow(x, pool.integer(-2_i32));
        assert_improper(
            integrate_definite(f, x, pool.integer(-1_i32), pool.integer(1_i32), &pool),
            "1/x^2 over [-1, 1]",
        );
    }

    #[test]
    fn definite_pole_at_origin_inverse_is_rejected() {
        // ∫_{-1}^{1} x^{-1} dx diverges; naive FTC gives −log(−1).
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let f = pool.pow(x, pool.integer(-1_i32));
        assert_improper(
            integrate_definite(f, x, pool.integer(-1_i32), pool.integer(1_i32), &pool),
            "1/x over [-1, 1]",
        );
    }

    #[test]
    fn definite_interior_pole_away_from_origin_is_rejected() {
        // ∫_0^2 1/(x²−1) dx has a pole at x = 1, strictly inside.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let den = pool.add(vec![pool.pow(x, pool.integer(2_i32)), pool.integer(-1_i32)]);
        let f = pool.pow(den, pool.integer(-1_i32));
        assert_improper(
            integrate_definite(f, x, pool.integer(0_i32), pool.integer(2_i32), &pool),
            "1/(x^2-1) over [0, 2]",
        );
    }

    #[test]
    fn definite_pole_at_endpoint_is_rejected() {
        // ∫_0^1 x^{-1} dx is improper at the lower endpoint.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let f = pool.pow(x, pool.integer(-1_i32));
        assert_improper(
            integrate_definite(f, x, pool.integer(0_i32), pool.integer(1_i32), &pool),
            "1/x over [0, 1]",
        );
    }

    #[test]
    fn definite_pole_outside_interval_still_integrates() {
        // The guard must not reject a proper integral: the pole of 1/(x²−1) at
        // x = ±1 lies outside [2, 3].
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let den = pool.add(vec![pool.pow(x, pool.integer(2_i32)), pool.integer(-1_i32)]);
        let f = pool.pow(den, pool.integer(-1_i32));
        let r = integrate_definite(f, x, pool.integer(2_i32), pool.integer(3_i32), &pool)
            .expect("pole outside the interval must not be rejected");
        // ∫_2^3 dx/(x²−1) = ½·ln((x−1)/(x+1)) |_2^3 = ½·(ln(1/2) − ln(1/3)).
        let expected = 0.5 * ((1.0_f64 / 2.0).ln() - (1.0_f64 / 3.0).ln());
        assert_num(r.value, expected, &pool);
    }

    // ── The antiderivative's *domain* over the interval ──────────────────────
    //
    // `antiderivative_domain_hole`. Three tests: the defect, the control that
    // keeps genuine improper integrals working, and the control that keeps a
    // removable singularity from being mistaken for a hole.

    /// The defect. `∫_{-1/2}^{1/2} atanh(x) dx` was answered
    /// `x·atanh x + ½·log(x²−1)`, whose logarithm is `log` of a negative number
    /// for every `|x| < 1` — i.e. on the whole interval of integration, and
    /// exactly where `atanh` is defined. The FTC difference is not a real
    /// number, and the definite path returned it as a solved value: the jump
    /// scan needs `F` at both ends of a cell to form its ratio, so a hole makes
    /// every cell undecidable and the scan silent.
    ///
    /// The hole rule refuses that antiderivative.  `integrate` itself now
    /// returns the correct branch `x·atanh x + ½·log(1−x²)` (its final
    /// real-log pass), so the definite integral is the real value `0`.
    #[test]
    fn definite_domain_hole_across_the_whole_interval_is_refused() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let f = pool.func("atanh", vec![x]);
        let (lo, hi) = (pool.rational(-1_i32, 2_i32), pool.rational(1_i32, 2_i32));

        // The old answer has a hole across the whole interval.
        let x2m1 = pool.add(vec![pool.pow(x, pool.integer(2_i32)), pool.integer(-1_i32)]);
        let old = pool.add(vec![
            pool.mul(vec![x, f]),
            pool.mul(vec![pool.rational(1, 2), pool.func("log", vec![x2m1])]),
        ]);
        let msg = antiderivative_domain_hole(old, f, x, -0.5, 0.5, &pool)
            .expect("the log of a negative number across the interval is a hole");
        assert!(msg.contains("undefined across"), "{msg}");

        // The antiderivative `integrate` returns is real at x = 0 …
        let anti = integrate(f, x, &pool).expect("atanh integrates").value;
        let mut env = HashMap::new();
        env.insert(x, 0.0_f64);
        assert!(
            crate::jit::eval_interp(anti, &env, &pool).is_some_and(|v| v.is_finite()),
            "the antiderivative must be real at x = 0, got {}",
            pool.display(anti)
        );
        // … and the odd integrand integrates to 0 over the symmetric interval.
        let r = integrate_definite(f, x, lo, hi, &pool).expect("proper integral");
        assert_num(r.value, 0.0, &pool);
    }

    /// The control that matters most: a **genuine improper integral** has an
    /// integrand that is itself non-finite at an endpoint, and must keep going
    /// through whatever machinery handles it today. `∫_0^1 x^{-1/2} dx = 2`
    /// converges; its integrand blows up at `0` and its `F = 2√x` does not, so
    /// the hole rule must have no opinion about it.
    #[test]
    fn definite_endpoint_singularity_of_the_integrand_is_not_a_hole() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let f = pool.pow(x, pool.rational(-1_i32, 2_i32));
        let r = integrate_definite(f, x, pool.integer(0_i32), pool.integer(1_i32), &pool)
            .expect("a convergent improper integral must not be refused as a domain hole");
        assert_num(r.value, 2.0, &pool);
    }

    /// A candidate written with a **removable** singularity is non-finite at
    /// one isolated point and is still a perfectly good antiderivative, so a
    /// single non-finite sample must not refuse it — hence `HOLE_MIN_RUN`.
    ///
    /// `F = x·(x−c)/(x−c)` with `c` placed exactly on grid point 1 of
    /// `[0, 1]`: `0/0` is `NaN` there and `x` everywhere else. Asserted against
    /// the helper directly, because `simplify` would cancel the factor before
    /// `integrate_definite` ever saw it — the point is the rule, not this
    /// spelling of it.
    #[test]
    fn definite_removable_singularity_of_the_antiderivative_is_not_a_hole() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let c = pool.rational(1_i32, JUMP_SCAN_CELLS as i32);
        let shifted = pool.add(vec![x, pool.mul(vec![pool.integer(-1_i32), c])]);
        let holed = pool.mul(vec![x, shifted, pool.pow(shifted, pool.integer(-1_i32))]);
        let integrand = pool.integer(1_i32);

        // The premise: exactly one grid point is non-finite.
        let non_finite = (0..=JUMP_SCAN_CELLS)
            .filter(|i| {
                let mut env = HashMap::new();
                env.insert(x, (*i as f64) / (JUMP_SCAN_CELLS as f64));
                crate::jit::eval_interp(holed, &env, &pool).map_or(true, |v| !v.is_finite())
            })
            .count();
        assert_eq!(non_finite, 1, "premise: exactly one grid sample is NaN");

        assert!(
            antiderivative_domain_hole(holed, integrand, x, 0.0, 1.0, &pool).is_none(),
            "one isolated non-finite point is a removable singularity, not a hole"
        );

        // …and widening it to a whole cell *is* a hole: `√(c − x)` is undefined
        // on all of `(c, 1]`, where the integrand is an ordinary finite real.
        let flipped = pool.add(vec![c, pool.mul(vec![pool.integer(-1_i32), x])]);
        let genuine = pool.func("sqrt", vec![flipped]);
        assert!(
            antiderivative_domain_hole(genuine, integrand, x, 0.0, 1.0, &pool).is_some(),
            "a hole spanning a positive-measure sub-interval must be refused"
        );
    }

    #[test]
    fn removable_singularity_is_not_reported_as_a_pole() {
        // (x²−1)/(x−1) reduces to x+1, so x = 1 is removable. The guard must not
        // fire even though the raw denominator vanishes at 1.
        //
        // Asserted against `interior_singularity` directly rather than through
        // `integrate_definite`, because the integrator independently declines
        // this unsimplified product form ("irreducible product of var-dependent
        // factors"). What matters here is only that the guard stays silent.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let numer = pool.add(vec![pool.pow(x, pool.integer(2_i32)), pool.integer(-1_i32)]);
        let denom = pool.add(vec![x, pool.integer(-1_i32)]);
        let f = pool.mul(vec![numer, pool.pow(denom, pool.integer(-1_i32))]);
        assert_eq!(
            interior_singularity(f, x, pool.integer(0_i32), pool.integer(2_i32), &pool),
            None,
            "a removable singularity must not be reported as a pole"
        );
    }

    #[test]
    fn non_polynomial_denominator_falls_through() {
        // 1/sin(x) has poles, but the denominator is not polynomial so the check
        // cannot analyse it. It must fall through silently rather than guess.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let f = pool.pow(pool.func("sin", vec![x]), pool.integer(-1_i32));
        assert_eq!(
            interior_singularity(f, x, pool.integer(-1_i32), pool.integer(1_i32), &pool),
            None
        );
    }

    #[test]
    fn definite_polynomial_unaffected_by_pole_check() {
        // A pole-free integrand must be untouched: ∫_0^1 x² dx = 1/3.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let f = pool.pow(x, pool.integer(2_i32));
        let r = integrate_definite(f, x, pool.integer(0_i32), pool.integer(1_i32), &pool).unwrap();
        assert_num(r.value, 1.0 / 3.0, &pool);
    }

    #[test]
    fn definite_symbolic_bounds_are_not_rejected() {
        // Bounds that are not numeric cannot be compared against root
        // locations; the check must fall through rather than guess.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let a = pool.symbol("a", Domain::Real);
        let f = pool.pow(x, pool.integer(2_i32));
        assert!(integrate_definite(f, x, pool.integer(0_i32), a, &pool).is_ok());
    }

    #[test]
    fn definite_sin_arctan_bounds() {
        // ∫_0^1 1/(x²+1) dx = atan(1) − atan(0) = π/4.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let den = pool.add(vec![pool.pow(x, pool.integer(2_i32)), pool.integer(1_i32)]);
        let f = pool.pow(den, pool.integer(-1_i32));
        let r = integrate_definite(f, x, pool.integer(0_i32), pool.integer(1_i32), &pool).unwrap();
        assert_num(r.value, std::f64::consts::FRAC_PI_4, &pool);
    }

    #[test]
    fn definite_nonelementary_propagates() {
        // ∫_0^1 exp(x³) dx — non-elementary antiderivative outside the
        // special-function basis ⇒ must error, not a (wrong) number.  (`exp(x²)`
        // was the witness until `erfi` joined the basis.)
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let f = pool.func("exp", vec![pool.pow(x, pool.integer(3_i32))]);
        let r = integrate_definite(f, x, pool.integer(0_i32), pool.integer(1_i32), &pool);
        assert!(
            r.is_err(),
            "∫_0^1 exp(x³) dx must propagate the integration error, got {r:?}"
        );
    }

    #[test]
    fn definite_unsupported_propagates() {
        // ∫ x·exp(x²)/log(x) dx has no antiderivative this engine can build —
        // elementary or otherwise — and the definite form must propagate that
        // rather than invent a number.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let mut syms = HashMap::from([("x".to_owned(), x)]);
        let f = crate::parse::parse("x*exp(x^2)/log(x)", &pool, &mut syms).expect("parse");
        let r = integrate_definite(f, x, pool.integer(2_i32), pool.integer(3_i32), &pool);
        assert!(
            r.is_err(),
            "an unsupported integrand must error in definite form"
        );
    }

    #[test]
    fn definite_nonelementary_closed_form_evaluates() {
        // The counterpart: `∫₁² sin(x)/x dx` has no *elementary* antiderivative,
        // but `Si` is a registered primitive with an `f64` kernel, so the
        // definite form is now a number.  Checked against the value.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let f = pool.mul(vec![
            pool.func("sin", vec![x]),
            pool.pow(x, pool.integer(-1_i32)),
        ]);
        let r = integrate_definite(f, x, pool.integer(1_i32), pool.integer(2_i32), &pool)
            .expect("Si(2) − Si(1)");
        let env = HashMap::new();
        let got = crate::jit::eval_interp(r.value, &env, &pool).expect("numeric");
        assert!(
            (got - 0.659_329_906_435_511_8).abs() < 1e-9,
            "∫₁² sin(x)/x dx = {got}"
        );
    }

    // -----------------------------------------------------------------------
    // Infinite bounds (V2-16 pos_infinity): never substitute `∞` as an
    // ordinary symbol — evaluate via `limit`, or error.
    // -----------------------------------------------------------------------

    #[test]
    fn definite_exp_neg_x_0_to_infinity() {
        // ∫_0^∞ exp(-x) dx = 1.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let neg_x = pool.mul(vec![pool.integer(-1_i32), x]);
        let f = pool.func("exp", vec![neg_x]);
        let r = integrate_definite(f, x, pool.integer(0_i32), pool.pos_infinity(), &pool)
            .unwrap_or_else(|e| panic!("∫_0^∞ exp(-x) dx should evaluate, got error: {e}"));
        assert_eq!(
            r.value,
            pool.integer(1_i32),
            "∫_0^∞ exp(-x) dx = 1, got {}",
            pool.display(r.value)
        );
    }

    #[test]
    fn definite_one_over_x_squared_one_to_infinity() {
        // ∫_1^∞ 1/x² dx = 1 (lim_{x→∞} -1/x = 0, so F(∞) - F(1) = 0 - (-1) = 1).
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let f = pool.pow(x, pool.integer(-2_i32));
        let r = integrate_definite(f, x, pool.integer(1_i32), pool.pos_infinity(), &pool)
            .unwrap_or_else(|e| panic!("∫_1^∞ 1/x² dx should evaluate, got error: {e}"));
        assert_eq!(
            r.value,
            pool.integer(1_i32),
            "∫_1^∞ 1/x² dx = 1, got {}",
            pool.display(r.value)
        );
    }

    #[test]
    fn definite_one_over_x_diverges_at_infinity_errors() {
        // ∫_1^∞ 1/x dx = log(x)|_1^∞ diverges (log(x) → ∞). Must NOT fabricate
        // a finite-looking expression by substituting ∞ for x in log(x); must
        // error instead.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let f = pool.pow(x, pool.integer(-1_i32));
        let r = integrate_definite(f, x, pool.integer(1_i32), pool.pos_infinity(), &pool);
        match r {
            Err(IntegrationError::NotImplemented(_)) => {}
            other => {
                panic!("∫_1^∞ 1/x dx diverges; expected NotImplemented, got {other:?}")
            }
        }
    }

    #[test]
    fn definite_polynomial_diverges_at_infinity_errors() {
        // ∫_0^∞ x dx diverges (lim_{x→∞} x²/2 = ∞). Must error, not return ∞
        // or a finite-looking value from naive substitution.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let r = integrate_definite(x, x, pool.integer(0_i32), pool.pos_infinity(), &pool);
        assert!(
            matches!(r, Err(IntegrationError::NotImplemented(_))),
            "∫_0^∞ x dx diverges; expected NotImplemented, got {r:?}"
        );
    }

    #[test]
    fn definite_exp_neg_x_neg_infinity_to_zero() {
        // ∫_{-∞}^0 exp(x) dx = 1 — exercises the `-∞` (lower) bound.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let f = pool.func("exp", vec![x]);
        let neg_inf = pool.mul(vec![pool.integer(-1_i32), pool.pos_infinity()]);
        let r = integrate_definite(f, x, neg_inf, pool.integer(0_i32), &pool)
            .unwrap_or_else(|e| panic!("∫_{{-∞}}^0 exp(x) dx should evaluate, got error: {e}"));
        assert_eq!(
            r.value,
            pool.integer(1_i32),
            "∫_{{-∞}}^0 exp(x) dx = 1, got {}",
            pool.display(r.value)
        );
    }

    // -----------------------------------------------------------------------
    // Improper-integral safety: an *unestablished* limit at an infinite bound
    // must never become a number.
    // -----------------------------------------------------------------------

    /// `∫_{-∞}^{∞} f dx` for `f` parsed-free (built from the pool).
    fn over_the_line(
        f: ExprId,
        x: ExprId,
        pool: &ExprPool,
    ) -> Result<DerivedExpr<ExprId>, IntegrationError> {
        let pos = pool.pos_infinity();
        let neg = pool.mul(vec![pool.integer(-1_i32), pos]);
        integrate_definite(f, x, neg, pos, pool)
    }

    /// `1/(x^n + 1)`.
    fn recip_x_pow_plus_one(n: i32, x: ExprId, pool: &ExprPool) -> ExprId {
        let den = pool.add(vec![pool.pow(x, pool.integer(n)), pool.integer(1_i32)]);
        pool.pow(den, pool.integer(-1_i32))
    }

    #[test]
    fn unevaluated_root_sum_limit_is_never_a_number() {
        // The regression that motivated the guard. `∫ dx/(x⁴+1)` gets a
        // `RootSum` antiderivative; `limit` has no rule for it and hands the
        // expression back *unchanged*, still containing `x`. Substituting that
        // at both ends made `F(+∞) − F(−∞)` cancel syntactically to `0`, and
        // `∫_{-∞}^{∞} dx/(x⁴+1)` was returned as `0` (true value `π/√2`).
        //
        // Whatever else happens, the answer must not be `0`.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let n = 4_i32;
        let f = recip_x_pow_plus_one(n, x, &pool);
        if let Ok(r) = over_the_line(f, x, &pool) {
            // The answer is `π/√2`; `eval_f64` resolves the `π` itself.
            let v = crate::eval::eval_f64(r.value, &pool, &HashMap::new())
                .unwrap_or_else(|e| panic!("returned a non-evaluable value: {e}"));
            let want = std::f64::consts::PI / 2.0_f64.sqrt();
            assert!(
                (v - want).abs() < 1e-9,
                "∫_{{-∞}}^{{∞}} dx/(x^{n}+1) = π/√2 = {want}; got {v} from {}",
                pool.display(r.value)
            );
        }
    }

    #[test]
    fn eval_bound_rejects_a_limit_that_still_mentions_the_variable() {
        // Direct unit test of the guard, independent of which antiderivative
        // the engine happens to produce today: a `RootSum` in `x` is exactly
        // the shape `limit` returns unchanged.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let a = pool.symbol("a", Domain::Real);
        let poly = pool.add(vec![pool.pow(a, pool.integer(2_i32)), pool.integer(1_i32)]);
        let body = pool.mul(vec![a, pool.func("log", vec![pool.add(vec![a, x])])]);
        let rs = pool.root_sum(poly, a, body);
        let err = eval_bound(rs, x, pool.pos_infinity(), None, &pool)
            .expect_err("an unevaluated limit must not be accepted as an endpoint value");
        // Since `subs` descends into a `RootSum`, `limit` rewrites the summand
        // instead of handing it back untouched, and what comes back carries the
        // `0^-1` pole artifact — caught by the non-finite guard rather than
        // the still-mentions-`x` one.  Either refusal is the point.
        let msg = format!("{err}");
        assert!(
            msg.contains("still depends on") || msg.contains("is not finite"),
            "unexpected error: {err}"
        );
    }

    /// Report 10-9 W3: `∫_0^{π/2} dx/√(1 − sin²x/4)` came back built from
    /// `f64`-lifted rationals and `tan(π/2)`, 3e-9 from `K(1/4)`.
    #[test]
    fn complete_elliptic_integral_is_exact() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let pi = pool.symbol("pi", Domain::Real);
        let sin2 = pool.pow(pool.func("sin", vec![x]), pool.integer(2_i32));
        let rad = pool.add(vec![
            pool.integer(1_i32),
            pool.mul(vec![pool.rational(-1, 4), sin2]),
        ]);
        let f = pool.pow(pool.func("sqrt", vec![rad]), pool.integer(-1_i32));
        let half_pi = pool.mul(vec![pool.rational(1, 2), pi]);
        let r = integrate_definite(f, x, pool.integer(0_i32), half_pi, &pool).unwrap();
        assert_eq!(r.value, pool.func("EllipticK", vec![pool.rational(1, 4)]));
    }

    /// The endpoint value of a Weierstrass antiderivative at its `tan(x/2)`
    /// pole is a one-sided limit, and an interior pole splits the interval.
    #[test]
    fn substitution_poles_are_limits_not_values() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let pi = pool.symbol("pi", Domain::Real);
        let val = |e: ExprId| crate::jit::eval_interp(e, &HashMap::new(), &pool).unwrap();
        let has_pole = |e: ExprId| crate::calculus::trig_pole::contains_trig_pole(e, &pool);
        // ∫_0^π dx/(5 − 4cos x) = π/3 (pole of tan(x/2) at the upper bound).
        let den = pool.add(vec![
            pool.integer(5_i32),
            pool.mul(vec![pool.integer(-4_i32), pool.func("cos", vec![x])]),
        ]);
        let f = pool.pow(den, pool.integer(-1_i32));
        let r = integrate_definite(f, x, pool.integer(0_i32), pi, &pool).unwrap();
        assert!(!has_pole(r.value), "{}", pool.display(r.value));
        assert!((val(r.value) - std::f64::consts::FRAC_PI_3).abs() < 1e-14);
        // ∫_0^{2π} dx/(2 + cos x) = 2π/√3 (pole inside); it used to be refused.
        let den = pool.add(vec![pool.integer(2_i32), pool.func("cos", vec![x])]);
        let f = pool.pow(den, pool.integer(-1_i32));
        let two_pi = pool.mul(vec![pool.integer(2_i32), pi]);
        let r = integrate_definite(f, x, pool.integer(0_i32), two_pi, &pool).unwrap();
        let want = 2.0 * std::f64::consts::PI / 3f64.sqrt();
        assert!(
            (val(r.value) - want).abs() < 1e-13,
            "{}",
            pool.display(r.value)
        );
        // Reversed bounds negate.
        let r = integrate_definite(f, x, two_pi, pool.integer(0_i32), &pool).unwrap();
        assert!(
            (val(r.value) + want).abs() < 1e-13,
            "{}",
            pool.display(r.value)
        );
    }

    #[test]
    fn float_lifted_constants_are_detected() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let lifted = pool.rational(
            rug::Integer::from(4_503_599_618_403_511_i64),
            rug::Integer::from(4_503_599_627_370_496_i64),
        );
        let f = pool.mul(vec![lifted, x]);
        assert_eq!(
            float_lifted_constant(f, pool.integer(1_i32), &pool),
            Some(lifted)
        );
        // Brought in by the integrand itself: not evidence of a lift.
        assert_eq!(float_lifted_constant(f, lifted, &pool), None);
        // An ordinary binary fraction is exact input, not a lift.
        let g = pool.mul(vec![pool.rational(3, 1024), x]);
        assert_eq!(float_lifted_constant(g, pool.integer(1_i32), &pool), None);
    }

    #[test]
    fn divergent_integral_with_an_interior_pole_and_an_infinite_bound_errors() {
        // ∫_0^∞ dx/(x-3)² diverges (double pole at x = 3, strictly inside).
        // The pole check used to switch itself off whenever a bound was
        // infinite, and the FTC difference returned a clean, wrong `-1/3`.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let shifted = pool.add(vec![x, pool.integer(-3_i32)]);
        let f = pool.pow(shifted, pool.integer(-2_i32));
        let r = integrate_definite(f, x, pool.integer(0_i32), pool.pos_infinity(), &pool);
        assert!(
            r.is_err(),
            "∫_0^∞ dx/(x-3)² diverges; got {}",
            r.map(|v| pool.display(v.value).to_string())
                .unwrap_or_default()
        );
    }

    #[test]
    fn divergent_power_integral_is_not_returned_as_a_pole_artifact() {
        // ∫_0^∞ x^{-2} dx diverges. It used to be *returned* as the expression
        // `0^{-1}`: a successful result that the evaluator itself rejects.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let f = pool.pow(x, pool.integer(-2_i32));
        let r = integrate_definite(f, x, pool.integer(0_i32), pool.pos_infinity(), &pool);
        assert!(
            r.is_err(),
            "∫_0^∞ x^{{-2}} dx diverges; got {}",
            r.map(|v| pool.display(v.value).to_string())
                .unwrap_or_default()
        );
    }

    // -----------------------------------------------------------------------
    // Non-linear u-substitution (derivative-divides heuristic)
    // -----------------------------------------------------------------------

    /// Numeric verification of an antiderivative for transcendental integrands
    /// (the `coeffs_equal` helper only handles polynomials).  Checks
    /// `d/dx(F) == f` to ~1e-7 over several non-singular real samples.
    fn verify_numeric(integrand: ExprId, x: ExprId, pool: &ExprPool) {
        let integral = integrate(integrand, x, pool)
            .unwrap_or_else(|e| panic!("integrate failed for {}: {e}", pool.display(integrand)));
        let deriv = diff(integral.value, x, pool).unwrap();
        let d = simplify(deriv.value, pool).value;
        let samples = [0.41_f64, 0.93, 1.37, 2.11, 2.83];
        let mut checked = 0;
        for &xv in &samples {
            let mut env = std::collections::HashMap::new();
            env.insert(x, xv);
            let (Some(dv), Some(fv)) = (
                crate::jit::eval_interp(d, &env, pool),
                crate::jit::eval_interp(integrand, &env, pool),
            ) else {
                continue;
            };
            if !dv.is_finite() || !fv.is_finite() {
                continue;
            }
            assert!(
                (dv - fv).abs() <= 1e-7 * (1.0 + dv.abs().max(fv.abs())),
                "diff(∫f) ≠ f at x={xv}: got {dv}, want {fv}, for f = {}, F = {}",
                pool.display(integrand),
                pool.display(integral.value),
            );
            checked += 1;
        }
        assert!(checked >= 2, "no usable samples to verify antiderivative");
    }

    #[test]
    fn usub_x_sin_x2() {
        // ∫ x·sin(x²) dx = −cos(x²)/2
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let x2 = pool.pow(x, pool.integer(2_i32));
        let f = pool.mul(vec![x, pool.func("sin", vec![x2])]);
        verify_numeric(f, x, &pool);
    }

    #[test]
    fn usub_2x_exp_x2() {
        // ∫ 2x·e^(x²) dx = e^(x²)
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let x2 = pool.pow(x, pool.integer(2_i32));
        let f = pool.mul(vec![pool.integer(2_i32), x, pool.func("exp", vec![x2])]);
        verify_numeric(f, x, &pool);
    }

    #[test]
    fn usub_x_exp_x2() {
        // ∫ x·e^(x²) dx = e^(x²)/2
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let x2 = pool.pow(x, pool.integer(2_i32));
        let f = pool.mul(vec![x, pool.func("exp", vec![x2])]);
        verify_numeric(f, x, &pool);
    }

    #[test]
    fn usub_lnx_over_x() {
        // ∫ (ln x)/x dx = (ln x)²/2
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let f = pool.mul(vec![
            pool.func("log", vec![x]),
            pool.pow(x, pool.integer(-1_i32)),
        ]);
        verify_numeric(f, x, &pool);
    }

    #[test]
    fn usub_tan_x() {
        // ∫ tan(x) dx = −ln(cos x)  (g = cos x)
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let f = pool.func("tan", vec![x]);
        verify_numeric(f, x, &pool);
    }

    #[test]
    fn usub_exp_cos_exp() {
        // ∫ e^x·cos(e^x) dx = sin(e^x)
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let ex = pool.func("exp", vec![x]);
        let f = pool.mul(vec![ex, pool.func("cos", vec![ex])]);
        verify_numeric(f, x, &pool);
    }

    #[test]
    fn usub_x_cos_x2_plus_1() {
        // ∫ x·cos(x²+1) dx = sin(x²+1)/2
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let inner = pool.add(vec![pool.pow(x, pool.integer(2_i32)), pool.integer(1_i32)]);
        let f = pool.mul(vec![x, pool.func("cos", vec![inner])]);
        verify_numeric(f, x, &pool);
    }

    #[test]
    fn usub_nonelementary_still_errors() {
        // ∫ e^(x³) dx has no elementary antiderivative and none over the
        // special-function basis — must NOT be fabricated.  (`e^(x²)` is
        // `erfi` now.)
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let x3 = pool.pow(x, pool.integer(3_i32));
        let f = pool.func("exp", vec![x3]);
        let r = integrate(f, x, &pool);
        assert!(
            r.is_err(),
            "∫ e^(x³) dx must error, got {:?}",
            r.map(|d| pool.display(d.value))
        );
    }

    #[test]
    fn usub_does_not_disturb_basic_rules() {
        // Pre-existing cases must still be solved (by the rules, not u-subst).
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        // ∫ sin x dx
        let sinx = pool.func("sin", vec![x]);
        verify_numeric(sinx, x, &pool);
        // ∫ x² dx
        let x2 = pool.pow(x, pool.integer(2_i32));
        verify(x2, x, &pool);
        // ∫ e^x dx
        let ex = pool.func("exp", vec![x]);
        verify_numeric(ex, x, &pool);
        // ∫ 1/x dx
        let inv = pool.pow(x, pool.integer(-1_i32));
        verify_numeric(inv, x, &pool);
    }

    // --- Inverse-trigonometric integration by parts (atan / asin / acos) ---

    #[test]
    fn integrate_atan() {
        // ∫ atan(x) dx = x·atan(x) − ½·log(1+x²)
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let f = pool.func("atan", vec![x]);
        let r = integrate(f, x, &pool).unwrap();
        assert!(
            r.log
                .steps()
                .iter()
                .any(|s| s.rule_name == "int_inverse_trig_ibp"),
            "should fire int_inverse_trig_ibp"
        );
        verify_numeric(f, x, &pool);
    }

    #[test]
    fn integrate_x_times_atan() {
        // ∫ x·atan(x) dx = ½(x²+1)·atan(x) − x/2
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let f = pool.mul(vec![x, pool.func("atan", vec![x])]);
        verify_numeric(f, x, &pool);
    }

    #[test]
    fn integrate_x_squared_times_atan() {
        // ∫ x²·atan(x) dx
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let x2 = pool.pow(x, pool.integer(2_i32));
        let f = pool.mul(vec![x2, pool.func("atan", vec![x])]);
        verify_numeric(f, x, &pool);
    }

    #[test]
    fn integrate_atan_over_x_squared() {
        // ∫ atan(x)/x² dx = −atan(x)/x + log(x) − ½·log(1+x²)
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let x_inv2 = pool.pow(x, pool.integer(-2_i32));
        let f = pool.mul(vec![pool.func("atan", vec![x]), x_inv2]);
        verify_numeric(f, x, &pool);
    }

    #[test]
    fn integrate_asin() {
        // ∫ asin(x) dx = x·asin(x) + √(1−x²)
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let f = pool.func("asin", vec![x]);
        let r = integrate(f, x, &pool).unwrap();
        assert!(
            r.log
                .steps()
                .iter()
                .any(|s| s.rule_name == "int_inverse_trig_ibp"),
            "should fire int_inverse_trig_ibp"
        );
        verify_numeric(f, x, &pool);
    }

    #[test]
    fn integrate_x_times_asin() {
        // ∫ x·asin(x) dx
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let f = pool.mul(vec![x, pool.func("asin", vec![x])]);
        verify_numeric(f, x, &pool);
    }

    #[test]
    fn integrate_acos() {
        // ∫ acos(x) dx = x·acos(x) − √(1−x²)
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let f = pool.func("acos", vec![x]);
        verify_numeric(f, x, &pool);
    }

    #[test]
    fn integrate_x_times_acos() {
        // ∫ x·acos(x) dx
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let f = pool.mul(vec![x, pool.func("acos", vec![x])]);
        verify_numeric(f, x, &pool);
    }

    // --- Inverse-hyperbolic integration by parts (asinh / acosh / atanh) ---

    #[test]
    fn integrate_asinh() {
        // ∫ asinh(x) dx = x·asinh(x) − √(x²+1)
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let f = pool.func("asinh", vec![x]);
        let r = integrate(f, x, &pool).unwrap();
        assert!(
            r.log
                .steps()
                .iter()
                .any(|s| s.rule_name == "int_inverse_trig_ibp"),
            "should fire int_inverse_trig_ibp"
        );
        verify_numeric(f, x, &pool);
    }

    #[test]
    fn integrate_acosh() {
        // ∫ acosh(x) dx = x·acosh(x) − √(x²−1)
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let f = pool.func("acosh", vec![x]);
        let r = integrate(f, x, &pool).unwrap();
        assert!(
            r.log
                .steps()
                .iter()
                .any(|s| s.rule_name == "int_inverse_trig_ibp"),
            "should fire int_inverse_trig_ibp"
        );
        verify_numeric(f, x, &pool);
    }

    #[test]
    fn integrate_atanh() {
        // ∫ atanh(x) dx = x·atanh(x) + ½·log(1−x²)
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let f = pool.func("atanh", vec![x]);
        let r = integrate(f, x, &pool).unwrap();
        assert!(
            r.log
                .steps()
                .iter()
                .any(|s| s.rule_name == "int_inverse_trig_ibp"),
            "should fire int_inverse_trig_ibp"
        );
        verify_numeric(f, x, &pool);
    }

    #[test]
    fn integrate_x_times_asinh() {
        // ∫ x·asinh(x) dx (residual ∫ x²/√(x²+1) resolves via the √-quadratic engine)
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let f = pool.mul(vec![x, pool.func("asinh", vec![x])]);
        verify_numeric(f, x, &pool);
    }

    #[test]
    fn integrate_x_times_atanh() {
        // ∫ x·atanh(x) dx (residual ∫ x²/(1−x²) resolves via the rational engine)
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let f = pool.mul(vec![x, pool.func("atanh", vec![x])]);
        verify_numeric(f, x, &pool);
    }

    #[test]
    fn integrate_inverse_hyperbolic_diff_table_ok() {
        // Regression: d/dx of each inverse-hyperbolic function is non-zero.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        for name in ["asinh", "acosh", "atanh"] {
            let d = diff(pool.func(name, vec![x]), x, &pool).unwrap();
            assert_ne!(
                d.value,
                pool.integer(0_i32),
                "d/dx {name}(x) must be non-zero"
            );
        }
    }

    // --- Integer powers of inverse functions (IBP reduction) ---

    #[test]
    fn integrate_asin_squared() {
        // ∫ asin(x)² dx = x·asin(x)² + 2√(1−x²)·asin(x) − 2x (algebraic derivative
        // ⇒ elementary).
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let f = pool.pow(pool.func("asin", vec![x]), pool.integer(2_i32));
        let r = integrate(f, x, &pool).unwrap();
        assert!(
            r.log
                .steps()
                .iter()
                .any(|s| s.rule_name == "int_inverse_trig_ibp"),
            "should fire int_inverse_trig_ibp"
        );
        verify_numeric(f, x, &pool);
    }

    #[test]
    fn integrate_acos_squared() {
        // ∫ acos(x)² dx — elementary (algebraic derivative).
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let f = pool.pow(pool.func("acos", vec![x]), pool.integer(2_i32));
        verify_numeric(f, x, &pool);
    }

    #[test]
    fn integrate_asinh_squared() {
        // ∫ asinh(x)² dx — elementary (algebraic derivative).
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let f = pool.pow(pool.func("asinh", vec![x]), pool.integer(2_i32));
        verify_numeric(f, x, &pool);
    }

    #[test]
    fn integrate_acosh_squared() {
        // ∫ acosh(x)² dx — elementary (algebraic derivative).
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let f = pool.pow(pool.func("acosh", vec![x]), pool.integer(2_i32));
        verify_numeric(f, x, &pool);
    }

    #[test]
    fn integrate_x_times_asin_squared() {
        // ∫ x·asin(x)² dx — elementary (algebraic derivative, polynomial factor).
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let asin2 = pool.pow(pool.func("asin", vec![x]), pool.integer(2_i32));
        let f = pool.mul(vec![x, asin2]);
        verify_numeric(f, x, &pool);
    }

    #[test]
    fn integrate_asin_cubed() {
        // ∫ asin(x)³ dx — elementary (deeper IBP recursion, still algebraic).
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let f = pool.pow(pool.func("asin", vec![x]), pool.integer(3_i32));
        verify_numeric(f, x, &pool);
    }

    #[test]
    fn integrate_atan_squared_declines() {
        // ∫ atan(x)² dx is NON-elementary — must decline cleanly (no panic, no
        // wrong closed form).  The IBP residual ∫ log(1+x²)/(1+x²) dx is a
        // dilog-type non-elementary integral (rational derivative 1/(1+x²)).
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let f = pool.pow(pool.func("atan", vec![x]), pool.integer(2_i32));
        let r = integrate(f, x, &pool);
        assert!(
            r.is_err(),
            "∫ atan(x)² dx should decline, got {:?}",
            r.map(|d| pool.display(d.value))
        );
    }

    #[test]
    fn integrate_atanh_squared_declines() {
        // ∫ atanh(x)² dx is NON-elementary — the residual ∫ log(1−x²)/(1−x²) dx
        // is non-elementary (rational derivative 1/(1−x²)).  Decline cleanly.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let f = pool.pow(pool.func("atanh", vec![x]), pool.integer(2_i32));
        let r = integrate(f, x, &pool);
        assert!(
            r.is_err(),
            "∫ atanh(x)² dx should decline, got {:?}",
            r.map(|d| pool.display(d.value))
        );
    }

    #[test]
    fn integrate_atan_diff_table_ok() {
        // Regression: d/dx atan(x) = 1/(1+x²), asin/acos non-zero (diff-table sanity).
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        for name in ["atan", "asin", "acos"] {
            let d = diff(pool.func(name, vec![x]), x, &pool).unwrap();
            assert_ne!(
                d.value,
                pool.integer(0_i32),
                "d/dx {name}(x) must be non-zero"
            );
        }
    }

    // ---------------------------------------------------------------------
    // Trigonometric powers and products (Fourier linearization fast-path)
    // ---------------------------------------------------------------------

    fn sinp(x: ExprId, n: i32, pool: &ExprPool) -> ExprId {
        pool.pow(pool.func("sin", vec![x]), pool.integer(n))
    }
    fn cosp(x: ExprId, n: i32, pool: &ExprPool) -> ExprId {
        pool.pow(pool.func("cos", vec![x]), pool.integer(n))
    }

    #[test]
    fn integrate_sin_squared() {
        // ∫ sin²(x) dx = x/2 − sin(2x)/4
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        verify_numeric(sinp(x, 2, &pool), x, &pool);
    }

    #[test]
    fn integrate_cos_squared() {
        // ∫ cos²(x) dx = x/2 + sin(2x)/4
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        verify_numeric(cosp(x, 2, &pool), x, &pool);
    }

    #[test]
    fn integrate_sin_cubed() {
        // ∫ sin³(x) dx = cos³(x)/3 − cos(x)
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        verify_numeric(sinp(x, 3, &pool), x, &pool);
    }

    #[test]
    fn integrate_cos_cubed() {
        // ∫ cos³(x) dx = sin(x) − sin³(x)/3
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        verify_numeric(cosp(x, 3, &pool), x, &pool);
    }

    #[test]
    fn integrate_sin_squared_cos_squared() {
        // ∫ sin²(x)·cos²(x) dx = x/8 − sin(4x)/32
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let f = pool.mul(vec![sinp(x, 2, &pool), cosp(x, 2, &pool)]);
        verify_numeric(f, x, &pool);
    }

    #[test]
    fn integrate_sin_2x_times_cos_x() {
        // ∫ sin(2x)·cos(x) dx  (product-to-sum of different frequencies)
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let two_x = pool.mul(vec![pool.integer(2_i32), x]);
        let f = pool.mul(vec![
            pool.func("sin", vec![two_x]),
            pool.func("cos", vec![x]),
        ]);
        verify_numeric(f, x, &pool);
    }

    #[test]
    fn integrate_sin_x_times_sin_2x() {
        // ∫ sin(x)·sin(2x) dx  (product-to-sum, cos family)
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let two_x = pool.mul(vec![pool.integer(2_i32), x]);
        let f = pool.mul(vec![
            pool.func("sin", vec![x]),
            pool.func("sin", vec![two_x]),
        ]);
        verify_numeric(f, x, &pool);
    }

    #[test]
    fn integrate_cos_x_times_cos_3x() {
        // ∫ cos(x)·cos(3x) dx  (product-to-sum, cos family)
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let three_x = pool.mul(vec![pool.integer(3_i32), x]);
        let f = pool.mul(vec![
            pool.func("cos", vec![x]),
            pool.func("cos", vec![three_x]),
        ]);
        verify_numeric(f, x, &pool);
    }

    #[test]
    fn integrate_sec_squared() {
        // ∫ 1/cos²(x) dx = tan(x)
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        verify_numeric(cosp(x, -2, &pool), x, &pool);
    }

    #[test]
    fn integrate_csc_squared() {
        // ∫ 1/sin²(x) dx = −cot(x)
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        verify_numeric(sinp(x, -2, &pool), x, &pool);
    }

    #[test]
    fn integrate_tan_squared() {
        // ∫ tan²(x) dx = tan(x) − x
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let f = pool.pow(pool.func("tan", vec![x]), pool.integer(2_i32));
        verify_numeric(f, x, &pool);
    }

    #[test]
    fn integrate_sin_squared_linear_arg() {
        // ∫ sin²(2x+1) dx  (linear argument a·x+b)
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let arg = pool.add(vec![
            pool.mul(vec![pool.integer(2_i32), x]),
            pool.integer(1_i32),
        ]);
        let f = pool.pow(pool.func("sin", vec![arg]), pool.integer(2_i32));
        verify_numeric(f, x, &pool);
    }

    #[test]
    fn integrate_trig_powers_do_not_regress_basics() {
        // The new fast-path must not disturb the already-working simple cases.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        // ∫ sin(x), ∫ cos(x)
        verify_numeric(pool.func("sin", vec![x]), x, &pool);
        verify_numeric(pool.func("cos", vec![x]), x, &pool);
        // ∫ tan(x) = −log(cos x)
        verify_numeric(pool.func("tan", vec![x]), x, &pool);
        // ∫ sin(x)·cos(x)
        let sc = pool.mul(vec![pool.func("sin", vec![x]), pool.func("cos", vec![x])]);
        verify_numeric(sc, x, &pool);
        // ∫ x·sin(x)  (poly·trig IBP path still owns this)
        let xsin = pool.mul(vec![x, pool.func("sin", vec![x])]);
        verify_numeric(xsin, x, &pool);
    }

    #[test]
    fn integrate_unsupported_trig_shape_declines_cleanly() {
        // ∫ sin(x)/x is non-elementary; must decline (no panic), not fabricate.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let f = pool.mul(vec![
            pool.func("sin", vec![x]),
            pool.pow(x, pool.integer(-1_i32)),
        ]);
        // `∫sin(x)/x dx` is answered by the special-function emitter now, so
        // the trig routes' decline is asserted where it happens rather than at
        // the top level; what must hold here is that they do not fabricate.
        assert!(try_trig_power_product(f, x, &pool, &mut DerivationLog::new()).is_none());
        // ∫ 1/cos¹⁰(x): the reciprocal-trig reduction is capped at n ≤ 8, so a
        // power above the cap must decline cleanly rather than blow up.
        let sec10 = cosp(x, -10, &pool);
        assert!(
            integrate(sec10, x, &pool).is_err(),
            "∫ 1/cos¹⁰(x) is above the reduction cap — should decline, not panic"
        );
    }

    // ---------------------------------------------------------------------
    // Reciprocal trig powers: ∫ secⁿ / ∫ cscⁿ (negative sin/cos powers)
    // ---------------------------------------------------------------------

    /// `sec(x)^m` as it parses after desugaring: the nested `(cos(x)^(-1))^m`.
    fn nested_sec(x: ExprId, m: i32, pool: &ExprPool) -> ExprId {
        let sec = pool.pow(pool.func("cos", vec![x]), pool.integer(-1_i32));
        pool.pow(sec, pool.integer(m))
    }
    fn nested_csc(x: ExprId, m: i32, pool: &ExprPool) -> ExprId {
        let csc = pool.pow(pool.func("sin", vec![x]), pool.integer(-1_i32));
        pool.pow(csc, pool.integer(m))
    }

    #[test]
    fn integrate_sec_squared_nested() {
        // ∫ sec(x)² dx — the nested (cos(x)^(-1))^2 spelling must close to tan(x).
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        verify_numeric(nested_sec(x, 2, &pool), x, &pool);
    }

    #[test]
    fn integrate_csc_squared_nested() {
        // ∫ csc(x)² dx — nested (sin(x)^(-1))^2 spelling must close to −cot(x).
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        verify_numeric(nested_csc(x, 2, &pool), x, &pool);
    }

    #[test]
    fn integrate_sec_squared_flattened() {
        // ∫ 1/cos(x)² dx = tan(x) (flattened spelling still closes).
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        verify_numeric(cosp(x, -2, &pool), x, &pool);
    }

    #[test]
    fn integrate_sec() {
        // ∫ sec(x) dx = log((1+sin x)/cos x).
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        verify_numeric(nested_sec(x, 1, &pool), x, &pool);
        verify_numeric(cosp(x, -1, &pool), x, &pool);
    }

    #[test]
    fn integrate_csc() {
        // ∫ csc(x) dx = log((1−cos x)/sin x).
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        verify_numeric(nested_csc(x, 1, &pool), x, &pool);
        verify_numeric(sinp(x, -1, &pool), x, &pool);
    }

    #[test]
    fn integrate_sec_cubed() {
        // ∫ sec(x)³ dx via the reduction formula.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        verify_numeric(nested_sec(x, 3, &pool), x, &pool);
        verify_numeric(cosp(x, -3, &pool), x, &pool);
    }

    #[test]
    fn integrate_csc_cubed() {
        // ∫ csc(x)³ dx via the reduction formula.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        verify_numeric(nested_csc(x, 3, &pool), x, &pool);
        verify_numeric(sinp(x, -3, &pool), x, &pool);
    }

    #[test]
    fn integrate_sec_quartic() {
        // ∫ sec(x)⁴ dx (even power, recurses to the tan base case).
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        verify_numeric(nested_sec(x, 4, &pool), x, &pool);
    }

    #[test]
    fn integrate_sec_linear_arg() {
        // ∫ sec(2x+1) dx — the chain-rule 1/a factor must be applied.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let arg = pool.add(vec![
            pool.mul(vec![pool.integer(2_i32), x]),
            pool.integer(1_i32),
        ]);
        let f = pool.pow(pool.func("cos", vec![arg]), pool.integer(-1_i32));
        verify_numeric(f, x, &pool);
    }

    // -----------------------------------------------------------------------
    // Weierstrass half-angle substitution: rational functions of sin/cos.
    // -----------------------------------------------------------------------

    /// True when the derivation log for `∫ integrand dx` contains the Weierstrass
    /// rule step (i.e. the half-angle path is what closed the integral).
    fn weierstrass_fired(integrand: ExprId, x: ExprId, pool: &ExprPool) -> bool {
        let integral = integrate(integrand, x, pool).unwrap();
        integral
            .log
            .steps()
            .iter()
            .any(|s| s.rule_name == "int_weierstrass_trig")
    }

    #[test]
    fn weierstrass_one_over_2_plus_cos() {
        // ∫ 1/(2+cos x) dx = (2/√3)·atan(tan(x/2)/√3)
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let denom = pool.add(vec![pool.integer(2_i32), pool.func("cos", vec![x])]);
        let f = pool.pow(denom, pool.integer(-1_i32));
        verify_numeric(f, x, &pool);
        assert!(weierstrass_fired(f, x, &pool));
    }

    #[test]
    fn weierstrass_one_over_1_plus_sin() {
        // ∫ 1/(1+sin x) dx = −2/(1+tan(x/2))
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let denom = pool.add(vec![pool.integer(1_i32), pool.func("sin", vec![x])]);
        let f = pool.pow(denom, pool.integer(-1_i32));
        verify_numeric(f, x, &pool);
        assert!(weierstrass_fired(f, x, &pool));
    }

    #[test]
    fn weierstrass_one_over_5_plus_4cos() {
        // ∫ 1/(5+4cos x) dx = (2/3)·atan(tan(x/2)/3)
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let denom = pool.add(vec![
            pool.integer(5_i32),
            pool.mul(vec![pool.integer(4_i32), pool.func("cos", vec![x])]),
        ]);
        let f = pool.pow(denom, pool.integer(-1_i32));
        verify_numeric(f, x, &pool);
        assert!(weierstrass_fired(f, x, &pool));
    }

    #[test]
    fn weierstrass_one_over_sin_plus_cos() {
        // ∫ 1/(sin x + cos x) dx
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let denom = pool.add(vec![pool.func("sin", vec![x]), pool.func("cos", vec![x])]);
        let f = pool.pow(denom, pool.integer(-1_i32));
        verify_numeric(f, x, &pool);
        assert!(weierstrass_fired(f, x, &pool));
    }

    #[test]
    fn weierstrass_sin_over_1_plus_sin() {
        // ∫ sin x/(1+sin x) dx
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let sinx = pool.func("sin", vec![x]);
        let denom = pool.add(vec![pool.integer(1_i32), sinx]);
        let f = pool.mul(vec![sinx, pool.pow(denom, pool.integer(-1_i32))]);
        verify_numeric(f, x, &pool);
        assert!(weierstrass_fired(f, x, &pool));
    }

    #[test]
    fn weierstrass_one_over_2_plus_sin() {
        // ∫ 1/(2+sin x) dx = (2/√3)·atan((2·tan(x/2)+1)/√3)
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let denom = pool.add(vec![pool.integer(2_i32), pool.func("sin", vec![x])]);
        let f = pool.pow(denom, pool.integer(-1_i32));
        verify_numeric(f, x, &pool);
        assert!(weierstrass_fired(f, x, &pool));
    }

    // Regression: the dedicated trig fast-paths keep their nicer closed forms —
    // the Weierstrass path must NOT intercept them.

    #[test]
    fn weierstrass_does_not_intercept_sin() {
        // ∫ sin x dx stays −cos(x), not a half-angle form.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let f = pool.func("sin", vec![x]);
        let r = integrate(f, x, &pool).unwrap();
        let expected = pool.mul(vec![pool.integer(-1_i32), pool.func("cos", vec![x])]);
        assert!(coeffs_equal(r.value, expected, x, &pool));
        assert!(!weierstrass_fired(f, x, &pool));
    }

    #[test]
    fn weierstrass_does_not_intercept_cos() {
        // ∫ cos x dx stays sin(x).
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let f = pool.func("cos", vec![x]);
        let r = integrate(f, x, &pool).unwrap();
        assert_eq!(r.value, pool.func("sin", vec![x]));
        assert!(!weierstrass_fired(f, x, &pool));
    }

    #[test]
    fn weierstrass_does_not_intercept_sin_squared() {
        // ∫ sin²x dx keeps the Fourier-linearized form (no half-angle).
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let f = sinp(x, 2, &pool);
        verify_numeric(f, x, &pool);
        assert!(!weierstrass_fired(f, x, &pool));
    }

    #[test]
    fn weierstrass_does_not_intercept_sec_squared() {
        // ∫ sec²x dx keeps the tan(x) closed form.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let f = pool.pow(pool.func("cos", vec![x]), pool.integer(-2_i32));
        verify_numeric(f, x, &pool);
        assert!(!weierstrass_fired(f, x, &pool));
    }

    #[test]
    fn weierstrass_does_not_intercept_tan() {
        // ∫ tan x dx = −log(cos x) via u-substitution, not half-angle.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let f = pool.func("tan", vec![x]);
        verify_numeric(f, x, &pool);
        assert!(!weierstrass_fired(f, x, &pool));
    }

    #[test]
    fn weierstrass_does_not_intercept_sin2x_cos_x() {
        // ∫ sin(2x)·cos(x) dx keeps the Fourier-linearized form.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let two_x = pool.mul(vec![pool.integer(2_i32), x]);
        let f = pool.mul(vec![
            pool.func("sin", vec![two_x]),
            pool.func("cos", vec![x]),
        ]);
        verify_numeric(f, x, &pool);
        assert!(!weierstrass_fired(f, x, &pool));
    }

    #[test]
    fn weierstrass_declines_non_rational_trig() {
        // ∫ sin(x)/x dx is not a rational function of the trig generators: the
        // Weierstrass rewrite hits a bare `x` and must decline cleanly (no
        // panic, no answer).  Asserted against the route itself rather than
        // against `integrate`, which now answers this integral with `Si(x)`
        // from the special-function emitter.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let f = pool.mul(vec![
            pool.func("sin", vec![x]),
            pool.pow(x, pool.integer(-1_i32)),
        ]);
        let mut log = DerivationLog::new();
        assert!(matches!(
            try_weierstrass_rational_trig(&mut IntegrateCtx::detached(), f, x, &pool, &mut log),
            Ok(None)
        ));
    }

    // -----------------------------------------------------------------------
    // Router fall-through: a sub-engine `NotImplemented` is a decline, not a
    // verdict — but a `NonElementary` proof and a budget trip still short-circuit
    // -----------------------------------------------------------------------

    /// Parse `src` (with `x` bound) and integrate it.
    fn integrate_src(src: &str, x: ExprId, pool: &ExprPool) -> Result<ExprId, IntegrationError> {
        let mut syms = HashMap::from([("x".to_owned(), x)]);
        let f = crate::parse::parse(src, pool, &mut syms).expect("parse");
        integrate(f, x, pool).map(|r| r.value)
    }

    #[test]
    fn nonelementary_is_never_downgraded_by_the_fall_through() {
        // The router falls through to the elementary pipeline when the Risch /
        // algebraic engine returns `NotImplemented`.  A `NonElementary` *proof*
        // must not take that path: the fallbacks would run out of options and
        // report the weaker `E-INT-001`, turning a theorem into a shrug.
        use crate::errors::AlkahestError;
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        // `exp(x)/x^2` and `sin(x)/x^2` were on this list until the by-parts
        // reduction for `n ≥ 2` closed them.  The list is *repopulated* rather
        // than shortened: what it pins is the downgrade, and that needs live
        // examples.
        for src in [
            // `exp(x^2)` (now `erfi`) and `exp(-x^2)/x` (now `Ei(−x²)/2`)
            // were here until those emitters landed.
            "exp(x^3)",         // an incomplete gamma function, not in the basis
            "exp(x)/(x^2+1)",   // `Ei` at complex shifts, not in the table
            "sin(2*x+3)/(x+1)", // needs an angle-addition split, not in the table
            "cos(x)/(2*x+1)",   // denominator not proportional to the argument
        ] {
            match integrate_src(src, x, &pool) {
                Ok(v) => panic!(
                    "∫ {src} dx must stay non-elementary, got {}",
                    pool.display(v)
                ),
                Err(e) => assert_eq!(
                    e.code(),
                    "E-INT-004",
                    "∫ {src} dx should certify NonElementary, got: {e}"
                ),
            }
        }
    }

    #[test]
    fn emitted_answers_are_still_non_elementary() {
        // The counterpart of the test above.  These six *were* `E-INT-004` and
        // are now answered — but the answer names a special function, so the
        // mathematical content ("not elementary") is preserved rather than
        // discarded.  `integrate_classified` is where a caller reads it.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        for (src, basis) in [
            ("exp(x)/x", "Ei"),
            ("sin(x)/x", "Si"),
            ("cos(x)/x", "Ci"),
            ("1/log(x)", "li"),
            ("exp(-x^2)", "erf"),
            ("sin(x^2)", "fresnels"),
            ("exp(x^2)", "erfi"),
            ("exp(-x^2)/x", "Ei"),
            ("sin(exp(x))", "Si"),
            ("(2 - x^2)*exp(x/(x^2 + 2))/(x^3 + 2*x)", "Ei"),
        ] {
            let mut syms = HashMap::from([("x".to_owned(), x)]);
            let f = crate::parse::parse(src, &pool, &mut syms).expect("parse");
            let answer = integrate_classified(f, x, &pool)
                .unwrap_or_else(|e| panic!("∫ {src} dx should now be answered: {e}"));
            assert!(
                answer.is_non_elementary_closed_form(),
                "∫ {src} dx must be reported as a non-elementary closed form"
            );
            assert_eq!(answer.basis(), [basis], "∫ {src} dx");
            assert!(
                verify_antiderivative_status_parametric(answer.antiderivative(), f, x, &pool)
                    .is_some(),
                "∫ {src} dx emitted an answer that does not differentiate back"
            );
        }
    }

    // -----------------------------------------------------------------------
    // The three hooks on the decline path are actually reachable from the
    // public entry point.  Each of these fails if its tier is unwired.
    // -----------------------------------------------------------------------

    #[test]
    fn risch_norman_is_reachable_from_integrate() {
        // `∫exp(2x)/(exp(x)+1) dx` is one of the eight integrals only
        // Risch–Norman closes: the tower declines ("normalised onto one
        // generator" is not done), the rule engine declines, and the parallel
        // ansatz solves it.  Verified by differentiation, not by shape.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        for src in ["exp(2*x)/(exp(x)+1)", "exp(3*x)/(exp(x)+1)"] {
            let mut syms = HashMap::from([("x".to_owned(), x)]);
            let f = crate::parse::parse(src, &pool, &mut syms).expect("parse");
            let r = integrate(f, x, &pool)
                .unwrap_or_else(|e| panic!("∫ {src} dx should reach Risch–Norman: {e}"));
            assert!(
                verify_antiderivative_status(r.value, f, x, &pool).is_some(),
                "∫ {src} dx = {} does not differentiate back",
                pool.display(r.value)
            );
        }
    }

    #[test]
    fn by_parts_is_reachable_from_integrate() {
        // Charlwood #2, `∫asin(x)·log(x) dx`-adjacent: a by-parts-only shape
        // that no other tier closes.  `∫x·atan(x)² dx` needs the chained
        // reduction, so it exercises the hook rather than a table rule.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let mut syms = HashMap::from([("x".to_owned(), x)]);
        let f = crate::parse::parse("x*atan(x)^2", &pool, &mut syms).expect("parse");
        let r = integrate(f, x, &pool).expect("∫x·atan(x)² dx should reach by-parts");
        assert!(
            verify_antiderivative_status(r.value, f, x, &pool).is_some(),
            "∫x·atan(x)² dx = {} does not differentiate back",
            pool.display(r.value)
        );
    }

    #[test]
    fn algebraic_engine_is_reachable_behind_a_transcendental_generator() {
        // `contains_risch_form` is true for *any* integrand mentioning `exp`,
        // and the algebraic engine was gated on `!has_transcendental` — so the
        // whole algebraic engine was unreachable for these two, which are the
        // `exp` analogues of Charlwood #6 and #43 and reduce in one step under
        // `u = exp(x)`.  Both must now solve, and both must verify.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        for src in ["exp(x)*sqrt(1+exp(4*x))", "exp(x)/sqrt(1+exp(4*x))"] {
            let mut syms = HashMap::from([("x".to_owned(), x)]);
            let f = crate::parse::parse(src, &pool, &mut syms).expect("parse");
            let r = integrate(f, x, &pool)
                .unwrap_or_else(|e| panic!("∫ {src} dx should reach the algebraic engine: {e}"));
            assert!(
                verify_antiderivative_status(r.value, f, x, &pool).is_some(),
                "∫ {src} dx = {} does not differentiate back",
                pool.display(r.value)
            );
        }
    }

    #[test]
    fn a_budget_trip_inside_the_cascade_is_reported_as_a_budget_trip() {
        // Every tier on the decline path is an `Option`-returning proposer, so
        // the only thing it can do with a budget trip is decline.  If the
        // engine then reports that decline, "the caller asked to stop spending"
        // has been laundered into "no method found an antiderivative" — a
        // mathematical statement the budget did not license.
        //
        // `∫asin(x)·log(x)²·eˣ dx` is the witness: three variable-dependent
        // factors, so by-parts has splits to chew through, and no tier closes
        // it.  Under a budget the only acceptable outcomes are "finished" and
        // `E-BUDGET-*`.
        use crate::budget::{enter, Budget};
        use crate::errors::AlkahestError;
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let mut syms = HashMap::from([("x".to_owned(), x)]);
        let f = crate::parse::parse("asin(x)*log(x)^2*exp(x)", &pool, &mut syms).expect("parse");
        for steps in [1_u64, 4, 16, 64, 256] {
            let _guard = enter(Budget::new().with_max_steps(steps));
            match integrate(f, x, &pool) {
                Ok(_) => {}
                Err(err) => assert!(
                    err.is_budget(),
                    "a {steps}-step budget produced {} instead of an E-BUDGET-* trip: {err}",
                    err.code()
                ),
            }
        }
    }

    #[test]
    fn the_fall_through_cannot_manufacture_a_certificate() {
        // Every tier on the decline path returns `Solved`/`Declined` only.  A
        // decline from any of them must reach the caller as `E-INT-001`, never
        // as a proof — this is the property eight false-certificate families
        // were traced to violating.
        use crate::errors::AlkahestError;
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        for src in [
            "exp(x)*sqrt(1+log(x))",
            "sqrt(exp(x)+x)",
            "log(log(log(x)))",
            "exp(x)*atan(exp(x))/x",
        ] {
            if let Err(e) = integrate_src(src, x, &pool) {
                assert_ne!(
                    e.code(),
                    "E-INT-004",
                    "∫ {src} dx: a decline became a certificate"
                );
            }
        }
    }

    #[test]
    fn budget_trip_is_not_read_as_a_sub_engine_decline() {
        // A budget trip travels *as* a `NotImplemented` (see the carrier note on
        // `IntegrationError`).  Both places the router now inspects a
        // sub-engine's error have to split it off first: otherwise "the caller
        // asked to stop spending" is read as "the Risch engine declined" and the
        // whole fallback pipeline runs anyway — and, worse, the trip surfaces as
        // a *mathematical* verdict.
        //
        // `∫ eˣ/(eˣ+1) dx` is the shape that exercises it end to end: the Risch
        // exp tower declines, the decline is remembered, and the answer is then
        // found by the budget-checking u-substitution search.  Under a budget the
        // only two acceptable outcomes are "finished" and "E-BUDGET-*".
        use crate::budget::{enter, Budget};
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let e = pool.func("exp", vec![x]);
        let f = pool.mul(vec![
            e,
            pool.pow(pool.add(vec![e, pool.integer(1_i32)]), pool.integer(-1_i32)),
        ]);
        assert!(
            integrate(f, x, &pool).is_ok(),
            "unbudgeted control must succeed"
        );
        for steps in 1_u64..=24 {
            let _guard = enter(Budget::new().with_max_steps(steps));
            if let Err(err) = integrate(f, x, &pool) {
                assert!(
                    err.is_budget(),
                    "a {steps}-step budget produced a mathematical verdict instead \
                     of an E-BUDGET-* trip: {err}"
                );
            }
        }
    }

    // -----------------------------------------------------------------------
    // Input-form robustness: `a/b`, `a·b^(-1)` and `(a^(-1)·b)^(-1)` are the
    // same function and must give the same answer
    // -----------------------------------------------------------------------

    /// The three spellings of `a/b` this integrator has historically routed
    /// differently: the `/` operator (literal `-1` exponent), an explicit
    /// `^(-1)` (which the parser used to leave as the unevaluated `1 · -1`, and
    /// which any *builder* caller can still produce — see
    /// `a_hand_built_unevaluated_exponent_routes_like_a_folded_one`), and a
    /// reciprocal of a *product* (which no detector used to distribute).
    fn three_spellings(a: &str, b: &str) -> [String; 3] {
        [
            format!("{a}/({b})"),
            format!("({a})*({b})^(-1)"),
            format!("(({a})^(-1)*({b}))^(-1)"),
        ]
    }

    /// Integrate `src` and assert `d/dx F = f` (exactly, or numerically at real
    /// sample points).  Returns `F`.
    fn integrate_and_verify(src: &str, x: ExprId, pool: &ExprPool) -> ExprId {
        let mut syms = HashMap::from([("x".to_owned(), x)]);
        let f = crate::parse::parse(src, pool, &mut syms).expect("parse");
        let r = integrate(f, x, pool)
            .unwrap_or_else(|e| panic!("∫ {src} dx should be elementary, got: {e}"));
        assert!(
            verify_antiderivative_status(r.value, f, x, pool).is_some(),
            "∫ {src} dx = {} does not differentiate back to the integrand",
            pool.display(r.value)
        );
        r.value
    }

    /// Two antiderivatives of the same integrand agree up to an additive
    /// constant.  Checked structurally first, then numerically (the display
    /// forms are equal in practice, but pinning the *string* would be brittle).
    fn assert_same_antiderivative(a: ExprId, b: ExprId, x: ExprId, pool: &ExprPool, what: &str) {
        let delta = simplify(
            pool.add(vec![a, pool.mul(vec![pool.integer(-1_i32), b])]),
            pool,
        )
        .value;
        if is_free_of(delta, x, pool) {
            return;
        }
        // `simplify` does not know `log(exp x) = x`, so fall back to sampling
        // the difference: it must be the *same* constant at every point.
        let samples = [1.3_f64, 2.1, 3.4, 4.7];
        let mut values: Vec<f64> = Vec::new();
        for &xv in &samples {
            let mut env = HashMap::new();
            env.insert(x, xv);
            if let Some(v) = crate::jit::eval_interp(delta, &env, pool) {
                if v.is_finite() {
                    values.push(v);
                }
            }
        }
        assert!(
            values.len() >= 2,
            "{what}: could not evaluate the difference of the two antiderivatives"
        );
        let first = values[0];
        for v in &values {
            assert!(
                (v - first).abs() < 1e-7,
                "{what}: the two spellings gave antiderivatives differing by a \
                 non-constant ({} vs {})",
                pool.display(a),
                pool.display(b)
            );
        }
    }

    #[test]
    fn integration_is_insensitive_to_how_the_quotient_is_spelled() {
        // Every row is one integral written three ways.  Before the router
        // learned to fall through and the detectors learned to distribute an
        // integer power over a product, the *spelling* decided the answer:
        // `x^(-1)·log(x)^(-1)` returned `log(log x)` while the identical
        // `1/(x·log x)` raised `E-INT-001`.
        let cases: &[(&str, &str)] = &[
            // ∫ 1/(x·log x) dx = log(log x)  — the log-derivative family.
            ("1", "x*log(x)"),
            ("1", "x*log(x)^2"),
            ("1", "x*log(x)^3"),
            ("2*x", "(x^2+1)*log(x^2+1)"),
            ("log(x)", "x"),
            // ∫ exp(x)/(exp(x)+1) dx = log(exp(x)+1) — rational in the exp
            // generator.
            ("exp(x)", "exp(x)+1"),
            ("exp(x)", "(exp(x)+1)^2"),
            // Plain rational integrands, as a control: these already agreed.
            ("x", "x^2+1"),
            ("1", "x*(x+1)"),
        ];
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        for (a, b) in cases {
            let spellings = three_spellings(a, b);
            let first = integrate_and_verify(&spellings[0], x, &pool);
            for other in &spellings[1..] {
                let f = integrate_and_verify(other, x, &pool);
                assert_same_antiderivative(
                    first,
                    f,
                    x,
                    &pool,
                    &format!("{} vs {other}", spellings[0]),
                );
            }
        }
    }

    #[test]
    fn the_ei_verdict_does_not_depend_on_the_spelling() {
        // `∫ eˣ/x dx` is the exponential integral `Ei`.  `exp(x)*x^(-1)` is the
        // same integrand; before the exponent was folded, it never reached the
        // exp tower at all and came back with the weaker `E-INT-001`.  The
        // verdict is now an answer, and the property under test is unchanged:
        // three spellings of one function must agree, and none may come back
        // elementary.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        for src in ["exp(x)/x", "exp(x)*x^(-1)", "exp(x)*(x)^(-1)"] {
            let v = integrate_src(src, x, &pool)
                .unwrap_or_else(|e| panic!("∫ {src} dx = Ei(x); got {e}"));
            assert_eq!(
                super::super::special::basis_functions_used(v, &pool),
                ["Ei"],
                "∫ {src} dx = {}",
                pool.display(v)
            );
        }
    }

    /// Newly reachable once `^(-n)` carries a literal exponent: a reciprocal
    /// written as a power now meets the same detectors the `/` spelling did.
    ///
    /// Each is verified by differentiating the answer back, never by matching a
    /// display string — a newly *solved* case is only progress if it is right.
    #[test]
    fn a_reciprocal_written_as_a_power_reaches_the_same_engines() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        for src in [
            "cos(x)^(-2)",        // = tan x
            "sin(x)^(-1)",        // = log(csc x − cot x)
            "(1+sin(x))^(-1)",    // Weierstrass
            "(2+cos(x))^(-1)",    // Weierstrass
            "(1+exp(-1*x))^(-1)", // logistic, via t = exp(η)
        ] {
            integrate_and_verify(src, x, &pool);
        }
    }

    /// `∫ dx/log x` is the logarithmic integral li(x) and is non-elementary.
    ///
    /// This is the one *verdict* the `-<literal>` parser fold moves. Before it,
    /// `log(x)^(-1)` carried the unevaluated `1 · -1` exponent, never reached
    /// the certifier, and came back with the weaker `E-INT-001` while the
    /// identical `1/log(x)` certified `E-INT-004`. A verdict moving **into**
    /// `E-INT-004` deserves suspicion — a false non-elementary proof is the
    /// worst thing this engine can emit — so note what makes this one sound:
    /// li is non-elementary by Liouville, and the spelling it moved onto is the
    /// verdict the `/` spelling already had (and still has, checked here in the
    /// same loop). It is a convergence, not a new claim.
    #[test]
    fn the_li_verdict_does_not_depend_on_the_spelling() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        // The verdict is now an *answer* — `li(x)` — but the property under
        // test is unchanged: three spellings of one function must not get three
        // different verdicts, and none of them may come back elementary.
        for src in ["1/log(x)", "log(x)^(-1)", "(log(x))^(-1)"] {
            let v = integrate_src(src, x, &pool)
                .unwrap_or_else(|e| panic!("∫ {src} dx = li(x); got {e}"));
            assert_eq!(
                super::super::special::basis_functions_used(v, &pool),
                ["li"],
                "∫ {src} dx = {}",
                pool.display(v)
            );
        }
    }

    #[test]
    fn one_over_x_log_x_in_every_spelling() {
        // ∫ 1/(x·log x) dx = log(log x).  `try_log_derivative`'s doc comment has
        // always advertised this case, but before the fall-through landed it was
        // unreachable from `integrate()` for any spelling that `contains_risch_form`
        // happened to claim.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        for src in [
            "1/(x*log(x))",
            "x^(-1)*log(x)^(-1)",
            "(x*log(x))^(-1)",
            "1/x*1/log(x)",
            "1/x/log(x)",
        ] {
            let f = integrate_and_verify(src, x, &pool);
            assert!(
                pool.display(f).to_string().contains("log(log"),
                "∫ {src} dx should be log(log x); got {}",
                pool.display(f)
            );
        }
    }

    // -----------------------------------------------------------------------
    // Rational functions of a hyperexponential generator, via the `t = exp(η)`
    // substitution
    // -----------------------------------------------------------------------

    #[test]
    fn rational_functions_of_exp_are_integrable_in_every_spelling() {
        // ∫ dx/(1+eˣ) and ∫ dx/(1+e⁻ˣ) are `∫ R(t) dt/(η'·t)` with `t = exp(η)`.
        // `exp(η)` only became reachable as a substitution candidate once it was
        // offered explicitly — before that, `∫ exp(x)/(exp(x)+1) dx` worked
        // (there `exp(x)` is a top-level `Mul` factor) while the equal
        // `∫ 1/(1+exp(-x)) dx` did not.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        for src in [
            "1/(1+exp(-x))",
            "(1+exp(-x))^(-1)",
            "1/(exp(x)+1)",
            "(exp(x)+1)^(-1)",
            "1/(1+exp(x))",
            "1/(exp(x)-1)",
        ] {
            integrate_and_verify(src, x, &pool);
        }
    }

    #[test]
    fn exp_over_exp_plus_one_in_every_spelling() {
        // ∫ eˣ/(eˣ+1) dx = log(eˣ+1).  The `/` spelling used to die inside the
        // exp tower ("coefficient (exp(x) + 1)^-1 … is not a polynomial or
        // rational function") while `exp(x)·(1+exp(x))^(-1)` succeeded — only
        // because its unevaluated `(1 · -1)` exponent made `contains_risch_form`
        // decline, letting it reach the u-substitution.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        for src in [
            "exp(x)/(exp(x)+1)",
            "exp(x)*(1+exp(x))^(-1)",
            "((exp(x))^(-1)*(exp(x)+1))^(-1)",
            "exp(x)/(1+exp(x))",
        ] {
            let f = integrate_and_verify(src, x, &pool);
            assert!(
                pool.display(f).to_string().contains("log("),
                "∫ {src} dx should be log(exp(x)+1); got {}",
                pool.display(f)
            );
        }
    }

    // -----------------------------------------------------------------------
    // Defence in depth: the parser is not the only way in
    // -----------------------------------------------------------------------

    /// `crate::parse` now folds `-<literal>` into the literal, so the parser
    /// can no longer produce an exponent spelled `1 · -1`.  The **pool builder
    /// API is public**, though, and `Expr.__neg__`, the RL generators and any
    /// library caller can hand the integrator that shape directly.  If the
    /// detectors' `literal_integer` view were dropped as "no longer needed",
    /// every parser test would still pass while every non-parser caller
    /// regressed — so pin the builder path on its own.
    #[test]
    fn a_hand_built_unevaluated_exponent_routes_like_a_folded_one() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        // The exact shape the parser used to emit for `^(-1)`.
        let unevaluated_neg_one = pool.mul(vec![pool.integer(1_i32), pool.integer(-1_i32)]);
        assert_ne!(
            unevaluated_neg_one,
            pool.integer(-1_i32),
            "this test is only meaningful while `1 · -1` is a distinct node"
        );

        // ∫ x^(1·-1) dx = log x — the case that used to fail outright.
        let one_over_x = pool.pow(x, unevaluated_neg_one);
        let f = integrate(one_over_x, x, &pool)
            .expect("a hand-built 1/x must integrate")
            .value;
        assert!(
            verify_antiderivative_status(f, one_over_x, x, &pool).is_some(),
            "∫ x^(1·-1) dx = {} does not differentiate back",
            pool.display(f)
        );

        // ∫ (x·log x)^(1·-1) dx = log(log x) — needs the *distribution* half of
        // the normalising view as well as the folding half.
        let x_log_x = pool.mul(vec![x, pool.func("log", vec![x])]);
        let g = pool.pow(x_log_x, unevaluated_neg_one);
        let gf = integrate(g, x, &pool)
            .expect("a hand-built 1/(x·log x) must integrate")
            .value;
        assert!(
            verify_antiderivative_status(gf, g, x, &pool).is_some(),
            "∫ (x·log x)^(1·-1) dx = {} does not differentiate back",
            pool.display(gf)
        );
        assert!(
            pool.display(gf).to_string().contains("log(log"),
            "∫ (x·log x)^(1·-1) dx should be log(log x); got {}",
            pool.display(gf)
        );

        // And the non-elementary route must be reached from the builder path
        // too: the weaker `E-INT-001` is what this shape used to produce, and
        // `Ei` is what it produces now.  A hand-built unevaluated exponent must
        // not route to a different answer than the folded one.
        let ei = pool.mul(vec![
            pool.func("exp", vec![x]),
            pool.pow(x, unevaluated_neg_one),
        ]);
        let f = integrate(ei, x, &pool).expect("∫ eˣ/x dx = Ei(x)").value;
        assert_eq!(
            super::super::special::basis_functions_used(f, &pool),
            ["Ei"],
            "∫ eˣ/x dx = {}",
            pool.display(f)
        );
        assert!(verify_antiderivative_status(f, ei, x, &pool).is_some());
    }

    // ── the parametric gate ─────────────────────────────────────────────────

    /// With no free parameter the parametric gate *is* the ordinary gate.
    #[test]
    fn parametric_gate_agrees_with_the_plain_gate_when_there_is_nothing_to_sweep() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let f = pool.mul(vec![
            pool.func("exp", vec![x]),
            pool.pow(x, pool.integer(-1_i32)),
        ]);
        let cand = pool.func("Ei", vec![x]);
        assert_eq!(
            verify_antiderivative_status(cand, f, x, &pool),
            verify_antiderivative_status_parametric(cand, f, x, &pool)
        );
    }

    /// `√π/(2√p)·erf(√p·x)` verifies against `exp(−p·x²)` when `p` is declared
    /// positive: the sweep binds `p` to three positive values and the `var`
    /// grid agrees at every one.  The plain gate cannot do this — `p` is an
    /// unbound symbol to the interpreter, so every sample is uninformative and
    /// the quorum is never met.
    #[test]
    fn parametric_gate_sweeps_a_positive_parameter() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let pp = pool.symbol("p", Domain::Positive);
        let f = pool.func(
            "exp",
            vec![pool.mul(vec![
                pool.integer(-1_i32),
                pp,
                pool.pow(x, pool.integer(2_i32)),
            ])],
        );
        let root = pool.func("sqrt", vec![pp]);
        let cand = pool.mul(vec![
            pool.float(std::f64::consts::PI.sqrt() / 2.0, 53),
            pool.pow(root, pool.integer(-1_i32)),
            pool.func("erf", vec![pool.mul(vec![root, x])]),
        ]);
        assert_eq!(
            verify_antiderivative_status_parametric(cand, f, x, &pool),
            Some(AntiderivativeVerification::Numeric)
        );
        assert!(
            verify_antiderivative_status(cand, f, x, &pool).is_none(),
            "the var-only grid cannot bind `p` and must not claim it verified"
        );
    }

    /// The same candidate with the same integrand, differing only in the
    /// *declaration* of the parameter, is refused: an unrestricted real `a` is
    /// swept on both sides of zero, and for `a < 0` the candidate is `NaN`
    /// where the integrand is an ordinary finite real.
    #[test]
    fn parametric_gate_refuses_a_parameter_whose_sign_is_not_declared() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let a = pool.symbol("a", Domain::Real);
        let f = pool.func(
            "exp",
            vec![pool.mul(vec![
                pool.integer(-1_i32),
                a,
                pool.pow(x, pool.integer(2_i32)),
            ])],
        );
        let root = pool.func("sqrt", vec![a]);
        let cand = pool.mul(vec![
            pool.float(std::f64::consts::PI.sqrt() / 2.0, 53),
            pool.pow(root, pool.integer(-1_i32)),
            pool.func("erf", vec![pool.mul(vec![root, x])]),
        ]);
        assert!(verify_antiderivative_status_parametric(cand, f, x, &pool).is_none());
    }

    /// A wrong candidate stays wrong under the sweep — the extra reach is in
    /// what can be *checked*, not in what is accepted.
    #[test]
    fn parametric_gate_still_refutes_a_wrong_candidate() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let b = pool.symbol("b", Domain::Real);
        // ∫exp(−(x−b)²) dx is (√π/2)·erf(x−b); the unshifted `erf(x)` is not.
        let shifted = pool.add(vec![x, pool.mul(vec![pool.integer(-1_i32), b])]);
        let f = pool.func(
            "exp",
            vec![pool.mul(vec![
                pool.integer(-1_i32),
                pool.pow(shifted, pool.integer(2_i32)),
            ])],
        );
        let wrong = pool.mul(vec![
            pool.float(std::f64::consts::PI.sqrt() / 2.0, 53),
            pool.func("erf", vec![x]),
        ]);
        assert!(verify_antiderivative_status_parametric(wrong, f, x, &pool).is_none());
    }

    /// `∫_{-∞}^{∞} exp(−x²/2) dx = √(2π)`.  The indefinite answer is
    /// `(√(2π)/2)·erf(x/√2)`; what was missing was `lim_{x→±∞} erf = ±1`,
    /// without which `eval_bound` (correctly) refuses to substitute an
    /// unestablished limit into the FTC difference.
    ///
    /// The answer is now the *exact* `√(2π)` rather than `2.5066…`, so `π` has
    /// to be bound before it is a number — as everywhere else in the crate, it
    /// is an ordinary symbol that already denotes one.  Both halves are
    /// checked: the number, and that it did not arrive as a decimal.
    #[test]
    fn the_gaussian_integral_over_the_line_is_root_two_pi() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let arg = pool.mul(vec![pool.rational(-1, 2), pool.pow(x, pool.integer(2_i32))]);
        let f = pool.func("exp", vec![arg]);
        let pos = pool.pos_infinity();
        let neg = pool.mul(vec![pool.integer(-1_i32), pos]);
        let value = integrate_definite(f, x, neg, pos, &pool)
            .expect("√(2π)")
            .value;
        let pi = pool.symbol("pi", Domain::Real);
        let two_pi = pool.mul(vec![pool.integer(2_i32), pi]);
        assert_eq!(
            value,
            simplify(pool.func("sqrt", vec![two_pi]), &pool).value,
            "∫_{{-∞}}^{{∞}} exp(−x²/2) dx should be the exact √(2π), got {}",
            pool.display(value)
        );
        let got = crate::eval::eval_f64(value, &pool, &HashMap::new())
            .unwrap_or_else(|e| panic!("{} did not evaluate: {e}", pool.display(value)));
        let want = (2.0 * std::f64::consts::PI).sqrt();
        assert!(
            (got - want).abs() < 1e-9,
            "∫_{{-∞}}^{{∞}} exp(−x²/2) dx = √(2π) = {want}; got {got} from {}",
            pool.display(value)
        );
    }
}

/// The half-angle route must hand back antiderivatives that are continuous on
/// ℝ, not on `(−π, π)` only.
#[cfg(test)]
mod half_angle_continuity_tests {
    use super::*;
    use crate::kernel::Domain;

    fn at(f: ExprId, x: ExprId, v: f64, pool: &ExprPool) -> f64 {
        let mut env = HashMap::new();
        env.insert(x, v);
        crate::jit::eval_interp(f, &env, pool).expect("evaluable")
    }

    fn contains_func(e: ExprId, name: &str, pool: &ExprPool) -> bool {
        match pool.get(e) {
            ExprData::Func { name: n, args } => {
                n == name || args.iter().any(|&a| contains_func(a, name, pool))
            }
            ExprData::Add(args) | ExprData::Mul(args) => {
                args.iter().any(|&a| contains_func(a, name, pool))
            }
            ExprData::Pow { base, exp } => {
                contains_func(base, name, pool) || contains_func(exp, name, pool)
            }
            _ => false,
        }
    }

    /// `F` is continuous at the odd multiples of π and `F(b) − F(a)` matches a
    /// composite Simpson rule over an interval crossing several of them.
    fn assert_global(f: ExprId, x: ExprId, pool: &ExprPool) -> ExprId {
        let big_f = integrate(f, x, pool).expect("closes").value;
        for k in [-3.0, -1.0, 1.0, 3.0] {
            let p = k * std::f64::consts::PI;
            let jump = (at(big_f, x, p + 1e-9, pool) - at(big_f, x, p - 1e-9, pool)).abs();
            assert!(
                jump < 1e-6,
                "{} jumps by {jump} at {k}π",
                pool.display(big_f)
            );
        }
        let (a, b, n) = (-4.0_f64, 9.5_f64, 4000);
        let h = (b - a) / n as f64;
        let mut s = at(f, x, a, pool) + at(f, x, b, pool);
        for i in 1..n {
            let w = if i % 2 == 1 { 4.0 } else { 2.0 };
            s += w * at(f, x, a + h * i as f64, pool);
        }
        let quad = s * h / 3.0;
        let ftc = at(big_f, x, b, pool) - at(big_f, x, a, pool);
        assert!(
            (quad - ftc).abs() < 1e-8,
            "F(b) − F(a) = {ftc}, quadrature {quad}: {}",
            pool.display(big_f)
        );
        big_f
    }

    #[test]
    fn one_over_two_plus_cos_is_continuous() {
        let pool = ExprPool::new();
        let x = pool.symbol("x", Domain::Real);
        let f = pool.pow(
            pool.add(vec![pool.integer(2_i32), pool.func("cos", vec![x])]),
            pool.integer(-1_i32),
        );
        let big_f = assert_global(f, x, &pool);
        // One full period: 2π/√3.
        let period = at(big_f, x, 2.0 * std::f64::consts::PI, &pool) - at(big_f, x, 0.0, &pool);
        assert!((period - 2.0 * std::f64::consts::PI / 3f64.sqrt()).abs() < 1e-12);
    }

    /// `1/(101/100 + sin x)`: the `atan` argument is `a·t + b` with `4a < b²`,
    /// so the continuous form needs `atan2` (its `D` changes sign).
    #[test]
    fn lopsided_quadratic_takes_the_atan2_form() {
        let pool = ExprPool::new();
        let x = pool.symbol("x", Domain::Real);
        let f = pool.pow(
            pool.add(vec![
                pool.rational(101_i32, 100_i32),
                pool.func("sin", vec![x]),
            ]),
            pool.integer(-1_i32),
        );
        let big_f = assert_global(f, x, &pool);
        assert!(
            contains_func(big_f, "atan2", &pool),
            "{}",
            pool.display(big_f)
        );
    }

    #[test]
    fn shifted_and_negative_slopes_are_continuous() {
        let pool = ExprPool::new();
        let x = pool.symbol("x", Domain::Real);
        let (s, c) = (pool.func("sin", vec![x]), pool.func("cos", vec![x]));
        let neg = |e: ExprId| pool.mul(vec![pool.integer(-1_i32), e]);
        for den in [
            pool.add(vec![c, pool.integer(-3_i32)]),
            pool.add(vec![
                pool.integer(3_i32),
                c,
                pool.mul(vec![pool.integer(2_i32), s]),
            ]),
            pool.add(vec![pool.integer(2_i32), neg(s), c]),
        ] {
            assert_global(pool.pow(den, pool.integer(-1_i32)), x, &pool);
        }
    }

    /// The `dsolve` repro's integrand: a trig polynomial over the Wronskian
    /// `cos² + sin²`. It must not go through `t = tan(x/2)` at all.
    #[test]
    fn trig_polynomial_over_pythagorean_denominator_avoids_half_angle() {
        let pool = ExprPool::new();
        let x = pool.symbol("x", Domain::Real);
        let (s, c) = (pool.func("sin", vec![x]), pool.func("cos", vec![x]));
        let two = pool.integer(2_i32);
        let f = pool.mul(vec![
            pool.pow(c, pool.integer(4_i32)),
            pool.pow(
                pool.add(vec![pool.pow(c, two), pool.pow(s, two)]),
                pool.integer(-1_i32),
            ),
        ]);
        let big_f = assert_global(f, x, &pool);
        assert!(
            !contains_func(big_f, "atan", &pool) && !contains_func(big_f, "tan", &pool),
            "{}",
            pool.display(big_f)
        );
    }

    /// `∫ sin x/(2 + cos x) = log(1 + t²) − log(3 + t²)` in the half-angle
    /// variable; the quadratic logs are rewritten without `tan(x/2)`, so the
    /// definite path has no pole to take a limit through.
    #[test]
    fn half_angle_logs_lose_their_tan() {
        let pool = ExprPool::new();
        let x = pool.symbol("x", Domain::Real);
        let f = pool.mul(vec![
            pool.func("sin", vec![x]),
            pool.pow(
                pool.add(vec![pool.integer(2_i32), pool.func("cos", vec![x])]),
                pool.integer(-1_i32),
            ),
        ]);
        let big_f = assert_global(f, x, &pool);
        assert!(
            !contains_func(big_f, "tan", &pool),
            "{}",
            pool.display(big_f)
        );
    }

    #[test]
    fn atan_of_tan_half_becomes_half_x() {
        let pool = ExprPool::new();
        let x = pool.symbol("x", Domain::Real);
        let t = pool.symbol("__weierstrass_t", Domain::Real);
        let e = continuous_half_angle_atans(pool.func("atan", vec![t]), t, x, &pool);
        let e = simplify(e, &pool).value;
        for v in [-7.0, -2.0, 0.5, 3.0, 9.0] {
            assert!(
                (at(e, x, v, &pool) - v / 2.0).abs() < 1e-12,
                "{}",
                pool.display(e)
            );
        }
    }

    /// What the rewrite cannot reach is detected, so the result is labelled
    /// valid on `(−π, π)` only.
    #[test]
    fn remaining_jump_is_detected() {
        let pool = ExprPool::new();
        let x = pool.symbol("x", Domain::Real);
        let half_x = pool.mul(vec![pool.rational(1_i32, 2_i32), x]);
        let sawtooth = pool.func("atan", vec![pool.func("tan", vec![half_x])]);
        let half = pool.rational(1_i32, 2_i32);
        assert!(half_angle_result_jumps(sawtooth, half, x, &pool));
        assert!(!half_angle_result_jumps(half_x, half, x, &pool));
    }
}

/// Definite integrals across a removable singularity, over a half-line, and of
/// Fourier type — each value checked against an independent `f64` reference.
#[cfg(test)]
mod launch_definite_tests {
    use super::*;
    use crate::kernel::Domain;

    fn value(f: ExprId, x: ExprId, a: ExprId, b: ExprId, pool: &ExprPool) -> f64 {
        let r = integrate_definite(f, x, a, b, pool)
            .unwrap_or_else(|e| panic!("∫ {} refused: {e}", pool.display(f)));
        crate::jit::eval_interp(r.value, &HashMap::new(), pool)
            .unwrap_or_else(|| panic!("{} does not evaluate", pool.display(r.value)))
    }

    #[test]
    fn removable_and_half_line_and_fourier() {
        let pool = ExprPool::new();
        let x = pool.symbol("x", Domain::Real);
        let (zero, one) = (pool.integer(0_i32), pool.integer(1_i32));
        let inf = pool.pos_infinity();
        let ninf = pool.mul(vec![pool.integer(-1_i32), inf]);
        let inv = |e: ExprId| pool.pow(e, pool.integer(-1_i32));
        let x2p1 = pool.add(vec![pool.pow(x, pool.integer(2_i32)), one]);
        let pi = std::f64::consts::PI;
        // ∫₀^∞ sin(x)/x dx = π/2 (removable singularity at 0).
        let sinc = pool.mul(vec![pool.func("sin", vec![x]), inv(x)]);
        assert!((value(sinc, x, zero, inf, &pool) - pi / 2.0).abs() < 1e-12);
        // ∫₀¹ log(1+x)/x dx = π²/12.
        let f = pool.mul(vec![pool.func("log", vec![pool.add(vec![one, x])]), inv(x)]);
        assert!((value(f, x, zero, one, &pool) - pi * pi / 12.0).abs() < 1e-12);
        // ∫₀^∞ dx/(1+x²) = π/2 (atan limit).
        assert!((value(inv(x2p1), x, zero, inf, &pool) - pi / 2.0).abs() < 1e-12);
        // ∫₀^∞ dx/(x⁴+1) = π/(2√2) (even: half the residue value).
        let q4 = pool.add(vec![pool.pow(x, pool.integer(4_i32)), one]);
        assert!((value(inv(q4), x, zero, inf, &pool) - pi / (2.0 * 2f64.sqrt())).abs() < 1e-12);
        // ∫₀^∞ dx/(1+x³) = 2π/(3√3) (log/atan limit at ∞).
        let q3 = pool.add(vec![pool.pow(x, pool.integer(3_i32)), one]);
        let want = 2.0 * pi / (3.0 * 3f64.sqrt());
        assert!((value(inv(q3), x, zero, inf, &pool) - want).abs() < 1e-12);
        // ∫ℝ cos(x)/(1+x²) dx = π/e (Jordan's lemma).
        let f = pool.mul(vec![pool.func("cos", vec![x]), inv(x2p1)]);
        assert!((value(f, x, ninf, inf, &pool) - pi / 1f64.exp()).abs() < 1e-12);
    }

    #[test]
    fn genuine_poles_are_still_refused() {
        let pool = ExprPool::new();
        let x = pool.symbol("x", Domain::Real);
        let (zero, one) = (pool.integer(0_i32), pool.integer(1_i32));
        let inv_x = pool.pow(x, pool.integer(-1_i32));
        for f in [
            pool.mul(vec![pool.func("cos", vec![x]), inv_x]),
            pool.mul(vec![pool.func("exp", vec![x]), inv_x]),
            pool.mul(vec![
                pool.func("sin", vec![x]),
                pool.pow(x, pool.integer(-2_i32)),
            ]),
        ] {
            assert!(
                integrate_definite(f, x, zero, one, &pool).is_err(),
                "∫₀¹ {} dx diverges",
                pool.display(f)
            );
        }
    }
}
