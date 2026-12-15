//! Symbolic limits towards finite points or ±∞ via local expansions (`Series`),
//! L'Hôpital iterations, algebraic transforms, and the Gruntz comparability-graph
//! algorithm for exp-log combinations (V2-16/V2-17).

use crate::budget::BudgetError;
use crate::calculus::asymptotic::regularize_at_zero;
use crate::calculus::gruntz::try_gruntz;
use crate::calculus::limit_ctx::LimitCtx;
use crate::calculus::series::{local_expansion_with, LocalExpansion};
use crate::diff::{diff, DiffError};
use crate::kernel::pool::POS_INFINITY_SYMBOL;
use crate::kernel::{subs, ExprData, ExprId, ExprPool};
use crate::poly::{poly_normal, RationalFunction};
use crate::simplify::{
    ambient_assumptions_active, ambient_equalities, assumed_sign, simplify, simplify_expanded, Sign,
};
use crate::SeriesError;
use std::cell::RefCell;
use std::collections::HashMap;
use std::fmt;

/// Approach direction toward `point` (real-axis ordering).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LimitDirection {
    /// Ordinary two-sided limit.
    Bidirectional,
    /// Limits with `var > point` (approach from the right on the usual number line picture).
    Plus,
    /// Limits with `var < point`.
    Minus,
}

#[derive(Debug)]
pub enum LimitError {
    /// Sub-problem rejected by [`mod@crate::calculus::series`].
    Series(SeriesError),
    /// Derivative unavailable for L'Hôpital.
    Diff(DiffError),
    /// Odd-order pole requires a one-sided direction.
    NeedsOneSided,
    /// The search ran out of room: the L'Hôpital / recursion depth cap, the
    /// internal work ceiling ([`limit`]'s termination guard), or the ambient
    /// [`crate::budget`] — see [`last_budget_trip`] to tell a budget trip from
    /// the engine's own limits.
    DepthExceeded,
    /// No implemented rule applies (non-comparable growth, oscillation, …).
    Unsupported,
}

impl fmt::Display for LimitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LimitError::Series(e) => write!(f, "{e}"),
            LimitError::Diff(e) => write!(f, "{e}"),
            LimitError::NeedsOneSided => {
                write!(
                    f,
                    "two-sided limit undefined at this pole; pass direction Plus or Minus"
                )
            }
            LimitError::DepthExceeded => write!(f, "limit refinement depth exceeded"),
            LimitError::Unsupported => write!(f, "limit could not be computed with current rules"),
        }
    }
}

impl std::error::Error for LimitError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            LimitError::Series(e) => Some(e),
            LimitError::Diff(e) => Some(e),
            _ => None,
        }
    }
}

impl crate::errors::AlkahestError for LimitError {
    fn code(&self) -> &'static str {
        match self {
            LimitError::Series(_) => "E-LIMIT-001",
            LimitError::Diff(_) => "E-LIMIT-002",
            LimitError::NeedsOneSided => "E-LIMIT-003",
            LimitError::DepthExceeded => "E-LIMIT-004",
            LimitError::Unsupported => "E-LIMIT-005",
        }
    }

    fn remediation(&self) -> Option<&'static str> {
        Some(match self {
            LimitError::Series(_) => {
                "increase truncation order indirectly by simplifying the expression, or rewrite using standard limits"
            }
            LimitError::Diff(_) => {
                "ensure primitives have differentiation rules, or simplify before taking the limit"
            }
            LimitError::NeedsOneSided => "use LimitDirection::Plus or Minus matching the desired one-sided approach",
            LimitError::DepthExceeded => {
                "try manual algebra (quotient form, cancellations) or split into simpler sub-expressions"
            }
            LimitError::Unsupported => {
                "limit could not be computed — try manual algebra, or the expression may involve oscillation or non-comparable growth not yet handled"
            }
        })
    }
}

impl From<SeriesError> for LimitError {
    fn from(e: SeriesError) -> Self {
        LimitError::Series(e)
    }
}

impl From<DiffError> for LimitError {
    fn from(e: DiffError) -> Self {
        LimitError::Diff(e)
    }
}

// ---------------------------------------------------------------------------
// Termination guard — cooperative budget checkpoints plus an internal work
// ceiling, so no search path in this engine can run unboundedly.
// ---------------------------------------------------------------------------

/// How many *new* expression nodes one top-level [`limit`] call may intern
/// before the engine gives up with [`LimitError::DepthExceeded`].
///
/// The pathological shape this bounds is repeated symbolic differentiation:
/// [`crate::calculus::series`] builds Taylor coefficients by differentiating
/// without re-simplifying, so an expression whose derivatives do not close
/// (nested radicals, in particular) grows by a constant factor per
/// coefficient. Thirty-two coefficients of `√(x²+x)` rewritten at `t → 0⁺`
/// is not a slow computation, it is an unfinishable one — the loop ran for
/// hours with no output. Counting interned nodes rather than iterations
/// catches that directly, is `O(1)` per checkpoint ([`ExprPool::len`] is a
/// lock-free counter), and is monotone, so no path can evade it.
///
/// Sized with an order of magnitude of headroom: the heaviest limit in the
/// Rust and Python suites interns ~9k nodes (`x·sin(1/x)` at 0; most are under
/// 300), while a runaway radical expansion reaches this ceiling in a few
/// hundred milliseconds.
const MAX_LIMIT_POOL_GROWTH: usize = 100_000;

/// What the most recent public [`limit`] call on this thread reported out of
/// band: the budget behind a [`LimitError::DepthExceeded`], and the sign it
/// needed and did not have. Written once, as `limit` returns — every rule in
/// between works on the call's own [`LimitCtx`].
#[derive(Default)]
struct Published {
    budget_trip: Option<BudgetError>,
    missing: Option<MissingAssumption>,
}

thread_local! {
    static PUBLISHED: RefCell<Published> = RefCell::new(Published::default());
}

/// The [`BudgetError`] that stopped the most recent [`limit`] call on
/// this thread, or `None` if that call was not stopped by a budget.
///
/// [`LimitError`] is an exhaustive public enum, so it cannot grow a `Budget`
/// variant without a major semver break (the same constraint
/// [`mod@crate::integrate`] works around by encoding budget trips inside
/// `NotImplemented`). Limit budget trips are reported as
/// [`LimitError::DepthExceeded`] — an honest "gave up" — and this function
/// tells a caller *why* it gave up, so bindings can raise a dedicated
/// budget-exceeded error carrying the `E-BUDGET-*` code.
///
/// Written by every `limit` call as it returns, so it only ever describes
/// the call that just returned.
pub fn last_budget_trip() -> Option<BudgetError> {
    PUBLISHED.with(|c| c.borrow().budget_trip)
}

// ---------------------------------------------------------------------------
// Missing-assumption reporting
// ---------------------------------------------------------------------------

/// A fact about a free parameter that the limit engine needed and did not have.
///
/// `lim_{t→∞} e^{-k·t}` is `0` for `k > 0`, `+∞` for `k < 0` and `1` for
/// `k = 0`. With nothing said about `k` there is no answer, and the useful
/// refusal is not "no rule applies" but "state the sign of `k`". This carries
/// that, together with the `E-LIMIT-006` code.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MissingAssumption {
    /// Name of the parameter whose sign decides the limit.
    pub parameter: String,
    /// Rendering of the quantity whose sign was needed (often the parameter
    /// itself, sometimes a coefficient built from it).
    pub quantity: String,
}

impl fmt::Display for MissingAssumption {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "the sign of `{}` is unknown, and the limit depends on it (the sign of `{}` decides \
             it); assume `{} > 0` or `{} < 0`",
            self.parameter, self.quantity, self.parameter, self.parameter
        )
    }
}

impl std::error::Error for MissingAssumption {}

impl crate::errors::AlkahestError for MissingAssumption {
    fn code(&self) -> &'static str {
        "E-LIMIT-006"
    }

    fn remediation(&self) -> Option<&'static str> {
        Some(
            "state the sign of the parameter — `Assumptions.refine(pool.gt(k, pool.integer(0)))`, \
             or declare it with `Domain.Positive` — and retry inside \
             `alkahest.context(assumptions=…)`",
        )
    }
}

/// The assumption the most recent [`limit`] call on this thread
/// needed and did not have, if that is why it failed.
///
/// Reported out of band for the same reason [`last_budget_trip`] is:
/// [`LimitError`] is an exhaustive enum on this crate's semver-stable surface,
/// so it cannot grow a variant to carry this without a major break. There is a
/// second reason here, which is that the failure is often *swallowed* on the
/// way out — [`crate::calculus::gruntz`] treats a sub-limit it cannot compute
/// as "this candidate does not diverge" and carries on — so even a richer
/// error type would not reach the caller. A thread-local does.
///
/// Written by every `limit` call as it returns, so it only ever describes
/// the call that just returned.
pub fn last_missing_assumption() -> Option<MissingAssumption> {
    PUBLISHED.with(|c| c.borrow().missing.clone())
}

/// Record that the sign of `quantity` decided a limit and was not established.
///
/// Keeps the *first* report of a call: the engine retries a failed limit
/// through several rules, and the first miss is the innermost, most specific
/// one. Silent when `quantity` names no free parameter — a coefficient of
/// genuinely unknown sign with nothing for the user to assume is an ordinary
/// `Unsupported`, and telling them to "assume the sign of `sin(x)`" would be
/// worse than saying nothing.
pub(crate) fn note_missing_assumption(
    quantity: ExprId,
    var: ExprId,
    pool: &ExprPool,
    ctx: &mut LimitCtx,
) {
    if ctx.missing.is_some() {
        return;
    }
    let Some(parameter) = first_free_parameter(quantity, var, pool) else {
        return;
    };
    ctx.missing = Some(MissingAssumption {
        parameter,
        quantity: format!("{}", pool.display(quantity)),
    });
}

/// Name of the first symbol in `expr` that is neither `var` nor `∞`.
fn first_free_parameter(expr: ExprId, var: ExprId, pool: &ExprPool) -> Option<String> {
    if expr == var {
        return None;
    }
    match pool.get(expr) {
        ExprData::Symbol { name, .. } => {
            if name == POS_INFINITY_SYMBOL {
                None
            } else {
                Some(name.to_string())
            }
        }
        ExprData::Add(xs) | ExprData::Mul(xs) | ExprData::Func { args: xs, .. } => {
            xs.iter().find_map(|&x| first_free_parameter(x, var, pool))
        }
        ExprData::Pow { base, exp } => {
            first_free_parameter(base, var, pool).or_else(|| first_free_parameter(exp, var, pool))
        }
        _ => None,
    }
}

/// The sign of `coeff`, from structure, the ambient assumptions, or — when it
/// is a closed constant — its own numeric value.
///
/// This is [`crate::simplify::assumed_sign`] plus one extra source the sign
/// algebra cannot see: a coefficient like `exp(1)` or `acos(1)` has no
/// structural sign and no stated one, but the interpreter can just evaluate
/// it. Without that fallback, tightening the old `unwrap_or(1)` guess into a
/// refusal would refuse limits that are perfectly determinate.
pub(crate) fn coefficient_sign(coeff: ExprId, pool: &ExprPool) -> Option<Sign> {
    if let Some(s) = factor_sign(coeff, pool) {
        return Some(s);
    }
    // `assumed_sign` will not call `b²` positive for a `b` whose sign it does
    // not know, because `b` might be `0`. Here it cannot be: this is the
    // *leading* coefficient of an expansion, selected precisely because it is
    // the first non-zero one, so an even power of it is strictly positive.
    // (`factor_sign`, which is asked about arbitrary factors, must not take
    // this step — `lim_{x→∞} b²·x` really is `0` when `b` is `0`.)
    if let ExprData::Pow { exp, .. } = pool.get(coeff) {
        if matches!(pool.get(exp), ExprData::Integer(n) if n.0.is_even()) {
            return Some(Sign::Positive);
        }
    }
    None
}

/// [`factor_sign`] for the Gruntz leading-term analysis, which compares
/// symbolic powers of ω (`k₂/k₁ − 1`) against zero.
pub(crate) fn quantity_sign(value: ExprId, pool: &ExprPool) -> Option<Sign> {
    factor_sign(value, pool)
}

/// The sign of an arbitrary quantity: structure, the ambient assumptions, or —
/// when it is a closed constant — its own numeric value.
///
/// Strictly weaker than [`coefficient_sign`] and deliberately so: it assumes
/// nothing about the quantity being non-zero.
fn factor_sign(value: ExprId, pool: &ExprPool) -> Option<Sign> {
    if let Some(s) = assumed_sign(value, pool) {
        return Some(s);
    }
    let numeric = constant_f64(value, pool)?;
    if numeric > 0.0 {
        Some(Sign::Positive)
    } else if numeric < 0.0 {
        Some(Sign::Negative)
    } else {
        Some(Sign::Zero)
    }
}

/// `limit(expr, var, point, dir)` — see [`LimitDirection`].
///
/// `point` may be finite or [`ExprPool::pos_infinity`]. Limits at `-∞` use
/// `pool.mul(pool.integer(-1), pool.pos_infinity())`.
///
/// # Termination
///
/// The search is bounded: it honours [`crate::budget`] (wall clock, steps,
/// [`crate::budget::request_cancel`]) and, with no budget active, an internal
/// work ceiling. Either way an unsolvable case returns
/// [`LimitError::DepthExceeded`] rather than running unboundedly; use
/// [`last_budget_trip`] to tell the two apart.
pub fn limit(
    expr: ExprId,
    var: ExprId,
    point: ExprId,
    direction: LimitDirection,
    pool: &ExprPool,
) -> Result<ExprId, LimitError> {
    let mut ctx = LimitCtx::for_limit(pool, MAX_LIMIT_POOL_GROWTH);
    let out = limit_entry(expr, var, point, direction, pool, &mut ctx);
    PUBLISHED.with(|c| {
        *c.borrow_mut() = Published {
            budget_trip: ctx.stop().and_then(|s| s.budget()),
            missing: ctx.missing.take(),
        }
    });
    out
}

/// The body of [`limit`], on its context.
fn limit_entry(
    expr: ExprId,
    var: ExprId,
    point: ExprId,
    direction: LimitDirection,
    pool: &ExprPool,
    ctx: &mut LimitCtx,
) -> Result<ExprId, LimitError> {
    // An undefined function of `var` (`f(t)`, `Derivative(f(t), t)`) is opaque:
    // no rule here may treat it as continuous or differentiable. Use
    // `calculus::limit_with_continuous` to state the one fact that makes it
    // meaningful.
    if !crate::diff::undefined::var_dependent_nodes(expr, var, pool).is_empty() {
        return Err(LimitError::Unsupported);
    }
    let expr = substitute_assumed_equalities(expr, var, pool);
    // An expression with an undefined *constant* in it — `0⁻¹`, `log 0`,
    // `1/(1−1)` — is undefined at every `x`, so there is no limit to take.
    // Worse, the engine could not tell: `0⁻¹` stays unevaluated (it is not
    // `∞`), every rule treats it as an opaque constant, and differentiating it
    // for a Taylor coefficient produces `0·(−1)·0⁻²`, whose derivatives triple
    // in size each order without ever simplifying. `lim_{x→1} (0⁻¹ + x)` ran
    // for hours and `lim_{x→1} x·0⁻¹` exhausted memory (audit C4). Refuse up
    // front, before any rule runs.
    if has_undefined_constant(expr, var, pool) {
        return Err(LimitError::Unsupported);
    }
    limit_body(expr, var, point, direction, pool, ctx, 0).map_err(|e| ctx.conclude(e, pool))
}

/// A limit taken *inside* another limit call (Gruntz's growth comparisons and
/// sub-limits), on the caller's context: the same work allowance, the same
/// stop and missing-sign record, and nothing published.
pub(crate) fn limit_nested(
    expr: ExprId,
    var: ExprId,
    point: ExprId,
    direction: LimitDirection,
    pool: &ExprPool,
    ctx: &mut LimitCtx,
) -> Result<ExprId, LimitError> {
    let expr = substitute_assumed_equalities(expr, var, pool);
    let depth = ctx.depth + 1;
    limit_body(expr, var, point, direction, pool, ctx, depth).map_err(|e| ctx.conclude(e, pool))
}

/// [`try_gruntz`] from a `limit_inner` frame at `depth`: the Gruntz sub-limits
/// continue the recursion count from this frame (through
/// [`LimitCtx::depth`]) rather than restarting it, so the depth cap bounds the
/// whole call as it does every other rewrite.
fn try_gruntz_at(
    expr: ExprId,
    var: ExprId,
    pool: &ExprPool,
    ctx: &mut LimitCtx,
    depth: u32,
) -> Result<Option<ExprId>, LimitError> {
    let outer = std::mem::replace(&mut ctx.depth, depth);
    let r = try_gruntz(expr, var, pool, ctx);
    ctx.depth = outer;
    r
}

/// True when `expr` contains a subterm free of `var` that denotes no number:
/// a power of a constant equal to `0` with a negative exponent, or the `log`
/// of one.
///
/// "Equal to `0`" is decided by the interpreter returning exactly `0.0` for a
/// closed subterm, which is positive evidence (`1 − 1`, `sin 0`, `0`), never a
/// guess: a constant that is merely tiny, or that the interpreter cannot
/// evaluate, is left alone.
fn has_undefined_constant(expr: ExprId, var: ExprId, pool: &ExprPool) -> bool {
    fn is_exact_zero_constant(e: ExprId, var: ExprId, pool: &ExprPool) -> bool {
        if depends_on(e, var, pool) {
            // A `var`-dependent subterm that is *identically* zero — `x − x`,
            // `x·0`, `sin²x + cos²x − 1` once spelled so the rule engine sees
            // it — is just as undefined under a negative power: `1/(x − x)`
            // has no value at any `x`. Without this the engine took it for an
            // ordinary pole and `lim sin(x)/(x − x)` ran L'Hôpital on a
            // vanishing denominator for minutes (16 s past a 5 s budget).
            // Only the exact rule-engine result counts: `simplify` returning
            // the literal `0` is a proof, not a numerical guess.
            return pool.with(
                simplify(e, pool).value,
                |d| matches!(d, ExprData::Integer(n) if n.0 == 0),
            );
        }
        crate::jit::eval_interp(e, &HashMap::new(), pool) == Some(0.0)
    }
    fn is_negative_constant(e: ExprId, var: ExprId, pool: &ExprPool) -> bool {
        match pool.get(e) {
            ExprData::Integer(n) => n.0 < 0,
            ExprData::Rational(r) => r.0 < 0,
            _ => {
                !depends_on(e, var, pool)
                    && crate::jit::eval_interp(e, &HashMap::new(), pool).is_some_and(|v| v < 0.0)
            }
        }
    }
    fn walk(
        e: ExprId,
        var: ExprId,
        pool: &ExprPool,
        seen: &mut std::collections::HashSet<ExprId>,
    ) -> bool {
        if !seen.insert(e) {
            return false;
        }
        match pool.get(e) {
            ExprData::Pow { base, exp } => {
                (is_negative_constant(exp, var, pool) && is_exact_zero_constant(base, var, pool))
                    || walk(base, var, pool, seen)
                    || walk(exp, var, pool, seen)
            }
            ExprData::Func { name, args } => {
                (name == "log" && args.len() == 1 && is_exact_zero_constant(args[0], var, pool))
                    || args.iter().any(|&a| walk(a, var, pool, seen))
            }
            ExprData::Add(xs) | ExprData::Mul(xs) => xs.iter().any(|&x| walk(x, var, pool, seen)),
            _ => false,
        }
    }
    walk(expr, var, pool, &mut std::collections::HashSet::new())
}

/// Replace every symbol the ambient assumption scope pins to a literal by that
/// literal.
///
/// This is the `k = 0` arm of "the sign of `k` decides `lim_{t→∞} e^{-k·t}`":
/// with `k` asserted zero the expression is not `e^{-k·t}` at all, it is `e⁰`,
/// and no amount of sign reasoning downstream recovers that — the leading
/// coefficient of the expansion is `-k`, which is *zero*, so every rule
/// correctly declines. Substituting first turns the whole question into an
/// ordinary constant limit.
///
/// Sound unconditionally: the caller asserted the symbol *is* that number.
/// Costs one thread-local read when no assumptions are active, which is the
/// overwhelmingly common case.
fn substitute_assumed_equalities(expr: ExprId, var: ExprId, pool: &ExprPool) -> ExprId {
    if !ambient_assumptions_active(pool) {
        return expr;
    }
    // The variable being sent to a limit is never a candidate, however the
    // caller has constrained it elsewhere: substituting it is not "using a
    // fact", it is deleting the question.
    let map: HashMap<ExprId, ExprId> = ambient_equalities(pool)
        .into_iter()
        .filter(|&(symbol, _)| symbol != var)
        .collect();
    if map.is_empty() {
        return expr;
    }
    simplify(subs(expr, &map, pool), pool).value
}

fn limit_body(
    expr: ExprId,
    var: ExprId,
    point: ExprId,
    direction: LimitDirection,
    pool: &ExprPool,
    ctx: &mut LimitCtx,
    depth: u32,
) -> Result<ExprId, LimitError> {
    let r = limit_inner(expr, var, point, direction, pool, ctx, depth)?;
    let r_simp = simplify(r, pool).value;
    let r_fold = fold_known_reals(r_simp, pool);
    let result = simplify(r_fold, pool).value;
    // `0^w` is `0` once `w > 0` is established (`lim_{x→0⁺} x^w` for a
    // positive `w`); `simplify` folds it only for a literal `w`. With `w` of
    // unknown sign it is `0`, `1` or a pole, and the answer depends on what
    // the caller has not said.
    let folded = super::singular_points::fold_positive_zero_powers(result, pool);
    let result = if folded == result {
        result
    } else {
        simplify(folded, pool).value
    };
    if let Some(e) = super::singular_points::undecided_zero_power(result, pool) {
        note_missing_assumption(e, var, pool, ctx);
        return Err(LimitError::Unsupported);
    }
    // A residual `0^{negative}` is not a value: it is what is left over when the
    // substitution `x ↦ 1/t`, `t → 0` never resolved.  Returning it produces
    // confident nonsense for limits that do not exist — `lim_{x→∞} sin x` came
    // back as `sin(0^{-1})` and `lim_{x→0} exp(1/x)` as `exp(0^{-1})`, neither
    // flagged as an error.  Report the honest failure instead.  Genuine
    // infinities use the canonical `∞` symbol and are unaffected.
    // The `0^{negative}` test above generalised to every other way a rule can
    // hand back an expression that is not a value: `sqrt(0)^-1`, `abs(0)^-1`,
    // `sqrt(0)·log(0)` (`NaN`), `log(sqrt(0))`. Checked here as well as inside
    // the individual rules so that a rule added later cannot reintroduce the
    // class through a different door — this is the one point every answer
    // passes through. See [`is_usable_limit_value`].
    if !is_usable_limit_value(result, pool) {
        return Err(LimitError::Unsupported);
    }
    if approach_side_is_outside_the_domain(expr, var, point, direction, pool) {
        return Err(LimitError::Unsupported);
    }
    if numeric_evidence_contradicts(expr, var, point, direction, result, pool) {
        return Err(LimitError::Unsupported);
    }
    Ok(result)
}

/// True when `expr` takes no real value anywhere on the side the caller asked
/// about, so the one-sided limit does not exist over ℝ.
///
/// `lim_{x→0⁻} √x` came back as `0`. It is not that the value is hard to pin
/// down: `√x` is undefined at *every* point of every left neighbourhood of `0`,
/// so there is no sequence to take a limit along and the question has no answer
/// over the reals. Same for `lim_{x→1⁺} arccos x`. A `0` there is the kind of
/// answer a loop reasoning about domains of definition inherits and cannot
/// audit — it looks exactly like the (correct) `lim_{x→0⁺} √x = 0`.
///
/// The evidence required is positive and cheap:
///
/// * every sampled offset on the approach side evaluates to `NaN` — the
///   interpreter *ran* and the result was not a real number, as opposed to
///   returning `None` because it did not recognise the expression; and
/// * the mirror point on the opposite side evaluates to a finite real, which
///   witnesses that this expression is within the interpreter's vocabulary and
///   that the `NaN`s are therefore facts about the function's domain.
///
/// `±inf` deliberately does **not** count: `lim_{x→0⁻} 1/x = −∞` is a pole, not
/// a domain boundary, and the answer `−∞` is correct.
///
/// Two-sided limits are left alone. There the usual convention takes the limit
/// relative to the domain, under which `lim_{x→0} √x = 0` is defensible; a
/// caller who writes `dir="-"` has asked a question that convention does not
/// cover.
fn approach_side_is_outside_the_domain(
    expr: ExprId,
    var: ExprId,
    point: ExprId,
    direction: LimitDirection,
    pool: &ExprPool,
) -> bool {
    let sign = match direction {
        LimitDirection::Plus => 1.0,
        LimitDirection::Minus => -1.0,
        LimitDirection::Bidirectional => return false,
    };
    // A polynomial is defined on the whole line; so is anything whose samples
    // would be meaningless because a second symbol is unbound.
    if is_polynomial_in(expr, var, pool) || has_free_symbol_besides(expr, var, pool) {
        return false;
    }
    let Some(at) = constant_f64(point, pool) else {
        return false;
    };

    let mut env: HashMap<ExprId, f64> = HashMap::with_capacity(1);
    let mut sample = |offset: f64| -> Option<f64> {
        env.insert(var, at + offset);
        crate::jit::eval_interp(expr, &env, pool)
    };

    for offset in APPROACH_OFFSETS {
        match sample(sign * offset) {
            Some(v) if v.is_nan() => {}
            // Evaluable and real, or not evaluable at all: no verdict.
            _ => return false,
        }
    }
    // The witness that the expression itself is evaluable.
    APPROACH_OFFSETS
        .iter()
        .any(|&offset| sample(-sign * offset).is_some_and(|v| v.is_finite()))
}

/// Offsets used to sample a function as it approaches a finite point.
///
/// Deliberately stops at `1e-4`: closer in, catastrophic cancellation in
/// expressions like `(cos x - 1)/x²` dominates the signal and the sampler
/// would start manufacturing disagreements that are artifacts of binary
/// floating point rather than facts about the function.
const APPROACH_OFFSETS: [f64; 4] = [1e-1, 1e-2, 1e-3, 1e-4];

/// True unless a double-precision sample of `expr` at `var = t` is provably
/// dominated by rounding error.
///
/// [`APPROACH_OFFSETS`] stops at `1e-4` to keep cancellation out of the
/// samples, which is enough for `(cos x − 1)/x²` and not for a higher-order
/// one: in `(sin(tan x) − tan(sin x))/x⁷` the numerator is `−x⁷/30`, far below
/// one ulp of either term at `x = 10⁻³`, so both round to the same double and
/// the samples *settle* — on `0`. [`numeric_evidence_contradicts`] then
/// refuted the correct `−1/30`, turning a right answer into a refusal, which
/// is the one thing a refutation check must not do.
///
/// The test re-evaluates at the same point with a rigorous 53-bit ball: a
/// result whose radius exceeds `1e-7` of its magnitude is noise at the scale
/// the comparison uses (tolerance `1e-6`), and the sample is dropped. Only
/// positive evidence counts — when the ball evaluator does not support a head,
/// or loses the value entirely (an infinite radius), the sample is kept, as it
/// was before this check existed.
fn sample_is_resolved(expr: ExprId, var: ExprId, t: f64, pool: &ExprPool) -> bool {
    const PREC: u32 = 53;
    let mut ev = crate::ball::IntervalEval::new(PREC);
    ev.bind(var, crate::ball::ArbBall::from_f64(t, PREC));
    let Some(ball) = ev.eval(expr, pool) else {
        return true;
    };
    let (mid, rad) = (ball.mid_f64(), ball.rad_f64());
    if !mid.is_finite() || !rad.is_finite() {
        return true;
    }
    rad <= 1e-7 * (1.0 + mid.abs())
}

/// A one-sided numeric estimate, kept only when the samples have settled.
struct SideEstimate {
    /// Value at the closest offset.
    value: f64,
    /// How far the estimate still moved over the last refinement — the scale
    /// below which a disagreement is not yet meaningful.
    movement: f64,
}

/// Sample `expr` approaching `at` from one side, returning an estimate only
/// when the samples converge.
///
/// `sign` is `+1.0` to approach from above, `-1.0` from below. Returns `None`
/// when the function cannot be evaluated, or when the samples are still moving
/// enough that no honest verdict can be drawn from them — an oscillating
/// integrand such as `x·sin(1/x)` must fall in the second bucket, so that this
/// check stays silent rather than guessing.
fn side_estimate(
    expr: ExprId,
    var: ExprId,
    at: f64,
    sign: f64,
    pool: &ExprPool,
) -> Option<SideEstimate> {
    let mut samples = Vec::with_capacity(APPROACH_OFFSETS.len());
    let mut env: HashMap<ExprId, f64> = HashMap::with_capacity(1);
    for offset in APPROACH_OFFSETS {
        let t = at + sign * offset;
        env.insert(var, t);
        match crate::jit::eval_interp(expr, &env, pool) {
            Some(v) if v.is_finite() && sample_is_resolved(expr, var, t, pool) => samples.push(v),
            // A single unevaluable or non-finite sample is not evidence of
            // anything; it just means this offset landed on a hole. Nor is
            // one that is all rounding error (see `sample_is_resolved`).
            _ => continue,
        }
    }
    if samples.len() < 3 {
        return None;
    }
    let last = samples[samples.len() - 1];
    let prev = samples[samples.len() - 2];
    let movement = (last - prev).abs();
    let scale = 1.0 + last.abs();
    // Still moving by more than 1% of its own magnitude: not converged.
    if movement > 0.01 * scale {
        return None;
    }
    Some(SideEstimate {
        value: last,
        movement,
    })
}

/// True when numeric sampling clearly contradicts the symbolic `result`.
///
/// The symbolic machinery can return a confident value that the function never
/// approaches. `lim_{x→0} x/|x|` came back as `0` in all three directions, when
/// the one-sided limits are `∓1` and the two-sided limit does not exist —
/// a plausible finite number with nothing to distinguish it from a correct one.
/// (The algebraically identical `|x|/x` was refused, so argument order alone
/// decided whether the caller got a refusal or a wrong answer.)
///
/// This is a *refutation* check, not a verification one: it fires only on a
/// clear contradiction and stays silent whenever the evidence is weak, so it
/// can turn a wrong answer into a refusal but never a right answer into one.
/// Every guard below is a reason to say nothing.
fn numeric_evidence_contradicts(
    expr: ExprId,
    var: ExprId,
    point: ExprId,
    direction: LimitDirection,
    result: ExprId,
    pool: &ExprPool,
) -> bool {
    // Checked first, and in this order, because both are whole-expression
    // walks and polynomials are the common case in hot paths.
    //
    // A polynomial is continuous on the whole line: its limit at a finite point
    // is just its value there, and none of the failure modes this check hunts —
    // poles, branch cuts, sign discontinuities, one-sided divergence — can
    // occur. Sampling it can only confirm what substitution already settled.
    // `is_polynomial_in` also rejects any symbol other than `var`, so passing it
    // subsumes the free-parameter check below.
    if is_polynomial_in(expr, var, pool) {
        return false;
    }
    // A free parameter besides `var` makes the samples meaningless.
    if has_free_symbol_besides(expr, var, pool) {
        return false;
    }
    // Only finite approach points; `∞` is not a place to sample around.
    let Some(at) = constant_f64(point, pool) else {
        return false;
    };

    let claimed = constant_f64(result, pool);

    // Cheap probe before the full analysis. The convergence test below costs up
    // to eight evaluations, and the overwhelming majority of calls are limits
    // that are simply correct — one sample per relevant side is enough to see
    // that and leave. Escalating only on a whiff of disagreement keeps the
    // common path at two evaluations instead of eight.
    //
    // Skipping here can only make the check stay *silent*, never fire wrongly,
    // which is the direction a refutation check is allowed to be wrong in.
    if !probe_looks_suspicious(expr, var, at, direction, claimed, pool) {
        return false;
    }

    let left = side_estimate(expr, var, at, -1.0, pool);
    let right = side_estimate(expr, var, at, 1.0, pool);

    // Two-sided: settled but disagreeing sides mean the limit does not exist,
    // whatever value the symbolic route produced.
    if direction == LimitDirection::Bidirectional {
        if let (Some(l), Some(r)) = (&left, &right) {
            let tol = 1e-6 + 20.0 * (l.movement + r.movement);
            if (l.value - r.value).abs() > tol {
                return true;
            }
        }
    }

    // Any direction: compare the symbolic answer against the side(s) it claims
    // to describe. Only meaningful when the answer is itself a finite number —
    // `∞` and symbolic results are left alone.
    let Some(claimed) = claimed else {
        return false;
    };
    let sides: [&Option<SideEstimate>; 2] = match direction {
        LimitDirection::Plus => [&right, &None],
        LimitDirection::Minus => [&left, &None],
        LimitDirection::Bidirectional => [&left, &right],
    };
    for side in sides.into_iter().flatten() {
        let tol = 1e-6 * (1.0 + claimed.abs()) + 20.0 * side.movement;
        if (side.value - claimed).abs() > tol {
            return true;
        }
    }
    false
}

/// True when `expr` is a polynomial in `var` — sums and products of `var`,
/// constants, and non-negative integer powers thereof.
///
/// Conservative: anything it does not recognise (a `Func`, a negative or
/// non-integer exponent, a symbolic exponent) returns `false`, which merely
/// costs the caller the sampling it was trying to avoid.
fn is_polynomial_in(expr: ExprId, var: ExprId, pool: &ExprPool) -> bool {
    if expr == var {
        return true;
    }
    match pool.get(expr) {
        ExprData::Integer(_) | ExprData::Rational(_) | ExprData::Float(_) => true,
        ExprData::Symbol { .. } => false,
        ExprData::Add(xs) | ExprData::Mul(xs) => xs.iter().all(|&x| is_polynomial_in(x, var, pool)),
        ExprData::Pow { base, exp } => {
            matches!(pool.get(exp), ExprData::Integer(n) if n.0 >= 0)
                && is_polynomial_in(base, var, pool)
        }
        _ => false,
    }
}

/// One sample per relevant side, to decide whether the full convergence
/// analysis is worth running.
///
/// Returns `true` when the closest sample already disagrees with `claimed`
/// (or, for a two-sided limit with no numeric `claimed`, when the two sides
/// disagree with each other). A `false` here ends the check, so this is
/// deliberately biased toward escalating: a needless escalation costs six more
/// evaluations, while a missed one costs a silent error.
fn probe_looks_suspicious(
    expr: ExprId,
    var: ExprId,
    at: f64,
    direction: LimitDirection,
    claimed: Option<f64>,
    pool: &ExprPool,
) -> bool {
    // Two offsets a hundredfold apart, so the *trend* is visible.
    //
    // Comparing a single sample against `claimed` does not work: a function
    // approaching its limit is legitimately still some distance away at a
    // finite offset — `(x⁸−1)/(x−1)` is 8.0028 at `x = 1.0001`, not 8 — so an
    // absolute-tolerance probe escalates for essentially every non-constant
    // function and saves nothing. What distinguishes a correct limit is that
    // the samples *close in on* the claimed value as the offset shrinks.
    let far = APPROACH_OFFSETS[1];
    let near = APPROACH_OFFSETS[APPROACH_OFFSETS.len() - 1];
    // One map, rewritten per sample. Allocating a fresh `HashMap` per
    // evaluation costs more than the evaluation does on small expressions.
    let mut env: HashMap<ExprId, f64> = HashMap::with_capacity(1);
    let mut sample = |sign: f64, offset: f64| -> Option<f64> {
        env.insert(var, at + sign * offset);
        crate::jit::eval_interp(expr, &env, pool).filter(|v| v.is_finite())
    };

    let mut side_is_suspicious = |sign: f64| -> bool {
        let (Some(f_far), Some(f_near)) = (sample(sign, far), sample(sign, near)) else {
            // Cannot see the trend here. The full analysis needs three samples
            // on a side, so it would not reach a verdict either — stay silent.
            return false;
        };
        match claimed {
            // Converging toward the claimed value: nothing to investigate. The
            // 0.75 factor is deliberately lenient — linear convergence shrinks
            // the gap a hundredfold over this range, so anything genuinely
            // heading for `claimed` clears it easily, while `x/|x|` (gap 1 at
            // both offsets) does not.
            Some(c) => (f_near - c).abs() > 0.75 * (f_far - c).abs(),
            None => false,
        }
    };

    let left_bad = direction != LimitDirection::Plus && side_is_suspicious(-1.0);
    let right_bad = direction != LimitDirection::Minus && side_is_suspicious(1.0);
    if left_bad || right_bad {
        return true;
    }

    // No numeric answer to compare against: only the two-sided
    // does-not-exist check can fire, and it needs both sides.
    if claimed.is_none() && direction == LimitDirection::Bidirectional {
        if let (Some(l), Some(r)) = (sample(-1.0, near), sample(1.0, near)) {
            return (l - r).abs() > 1e-6 * (1.0 + l.abs().max(r.abs()));
        }
    }
    false
}

/// Evaluate a closed-form expression to `f64`, or `None` if it is not a
/// constant this interpreter can reduce to a finite number.
fn constant_f64(expr: ExprId, pool: &ExprPool) -> Option<f64> {
    let env = HashMap::new();
    crate::jit::eval_interp(expr, &env, pool).filter(|v| v.is_finite())
}

/// True when `expr` mentions a symbol other than `var`.
fn has_free_symbol_besides(expr: ExprId, var: ExprId, pool: &ExprPool) -> bool {
    if expr == var {
        return false;
    }
    match pool.get(expr) {
        ExprData::Symbol { .. } => true,
        ExprData::Add(xs) | ExprData::Mul(xs) => {
            xs.iter().any(|&x| has_free_symbol_besides(x, var, pool))
        }
        ExprData::Pow { base, exp } => {
            has_free_symbol_besides(base, var, pool) || has_free_symbol_besides(exp, var, pool)
        }
        ExprData::Func { args, .. } => args.iter().any(|&a| has_free_symbol_besides(a, var, pool)),
        _ => false,
    }
}

/// True when `expr` contains a `0^n` node with `n` a negative integer — the
/// unresolved-pole artifact described in [`limit`].
fn contains_zero_to_negative_power(expr: ExprId, pool: &ExprPool) -> bool {
    match pool.get(expr) {
        ExprData::Pow { base, exp } => {
            let zero_base = matches!(pool.get(base), ExprData::Integer(n) if n.0 == 0);
            let negative_exp = match pool.get(exp) {
                ExprData::Integer(n) => n.0 < 0,
                ExprData::Rational(r) => r.0 < 0,
                _ => false,
            };
            (zero_base && negative_exp)
                || contains_zero_to_negative_power(base, pool)
                || contains_zero_to_negative_power(exp, pool)
        }
        ExprData::Add(xs) | ExprData::Mul(xs) => {
            xs.iter().any(|&x| contains_zero_to_negative_power(x, pool))
        }
        ExprData::Func { args, .. } => args
            .iter()
            .any(|&a| contains_zero_to_negative_power(a, pool)),
        _ => false,
    }
}

/// True when `value` contains a node that denotes no number, however its free
/// parameters are later chosen: a negative power of something that is exactly
/// zero, the `log` of one, or any head at one of its poles or logarithmic
/// singularities ([`super::singular_points`]) — `Ei(2·log 1)`, `ψ(0)`, `ζ(1)`.
///
/// The last class matters most when the node *cancels*: `Ei(2·log 1) − Ei(log 1)`
/// folds to `0` as `a − a`, and that `0` was returned as
/// `lim_{x→1} k·(Ei(2·log x) − Ei(log x))` (true `k·log 2`); `ψ(2x) − ψ(x)` and
/// `Γ(2x) − Γ(x)` at `0⁺` (true `±∞`) and `ζ(x) − ζ(2x−1)` at `1` (divergent)
/// came back as `0` the same way.
///
/// [`contains_zero_to_negative_power`] sees only a literal `0` base. A rule
/// that substitutes the point into an expression with a parameter in it leaves
/// the zero *inside* a product instead — the Black–Scholes price at `T → 0`
/// came back as `erf(log(S/K)·(σ·√0)⁻¹)`, and the numeric half of
/// [`is_usable_limit_value`] cannot evaluate that (it has `σ` in it) to find
/// out. "Exactly zero" is a literal zero, a closed subterm the interpreter
/// evaluates to exactly `0.0` (`√0`, `sin 0`, `1 − 1`), a product with such a
/// factor, or a positive power of one — positive evidence, never a guess.
pub(crate) fn has_unusable_node(value: ExprId, pool: &ExprPool) -> bool {
    fn is_exact_zero(e: ExprId, pool: &ExprPool) -> bool {
        match pool.get(e) {
            ExprData::Integer(n) => n.0 == 0,
            ExprData::Rational(r) => r.0 == 0,
            ExprData::Mul(xs) => xs.iter().any(|&x| is_exact_zero(x, pool)),
            ExprData::Pow { base, exp } => {
                is_negative_or_positive(exp, pool) == Some(true) && is_exact_zero(base, pool)
            }
            _ => {
                is_closed_arithmetic(e, pool)
                    && crate::jit::eval_interp(e, &HashMap::new(), pool) == Some(0.0)
            }
        }
    }
    /// `Some(true)` for an exponent established positive, `Some(false)` for
    /// one established negative — a constant, or a parameter by its declared
    /// sign (`0^w`, `0^{−w}` for `w > 0`) — `None` otherwise.
    fn is_negative_or_positive(e: ExprId, pool: &ExprPool) -> Option<bool> {
        match pool.get(e) {
            ExprData::Integer(n) if n.0 != 0 => Some(n.0 > 0),
            ExprData::Rational(r) if r.0 != 0 => Some(r.0 > 0),
            _ if is_closed_arithmetic(e, pool) => {
                let v = crate::jit::eval_interp(e, &HashMap::new(), pool)?;
                if v > 0.0 {
                    Some(true)
                } else if v < 0.0 {
                    Some(false)
                } else {
                    None
                }
            }
            _ => match crate::simplify::assumed_sign(e, pool)? {
                Sign::Positive => Some(true),
                Sign::Negative => Some(false),
                Sign::Zero => None,
            },
        }
    }
    fn walk(e: ExprId, pool: &ExprPool, seen: &mut std::collections::HashSet<ExprId>) -> bool {
        if !seen.insert(e) {
            return false;
        }
        match pool.get(e) {
            ExprData::Pow { base, exp } => {
                (is_negative_or_positive(exp, pool) == Some(false) && is_exact_zero(base, pool))
                    || walk(base, pool, seen)
                    || walk(exp, pool, seen)
            }
            ExprData::Func { name, args } => {
                (matches!(name.as_str(), "log" | "ln")
                    && args.len() == 1
                    && is_exact_zero(args[0], pool))
                    || super::singular_points::lands_on_singularity(&name, &args, |a| {
                        super::singular_points::ArgValue::closed(a, pool)
                    })
                    || args.iter().any(|&a| walk(a, pool, seen))
            }
            ExprData::Add(xs) | ExprData::Mul(xs) => xs.iter().any(|&x| walk(x, pool, seen)),
            _ => false,
        }
    }
    walk(value, pool, &mut std::collections::HashSet::new())
}

/// `true` when `expr` contains `log(…var…)`.
fn mentions_log_of(expr: ExprId, var: ExprId, pool: &ExprPool) -> bool {
    match pool.get(expr) {
        ExprData::Func { name, args } => {
            (matches!(name.as_str(), "log" | "ln")
                && args.iter().any(|&a| depends_on(a, var, pool)))
                || args.iter().any(|&a| mentions_log_of(a, var, pool))
        }
        ExprData::Add(xs) | ExprData::Mul(xs) => xs.iter().any(|&x| mentions_log_of(x, var, pool)),
        ExprData::Pow { base, exp } => {
            mentions_log_of(base, var, pool) || mentions_log_of(exp, var, pool)
        }
        _ => false,
    }
}

/// `lim_{x→∞} f(x) = lim_{s→∞} f(eˢ)` — Gruntz's "move up a level".
///
/// Every scale in an exp-log expression rises one step under `x ↦ eˢ`: `log x`
/// becomes `s`, `x` becomes the exponential `eˢ` the Gruntz step understands.
/// Taken only after the plain `x ↦ 1/t` route failed and only for expressions
/// with a `log` of the variable, which that route's Taylor expansion cannot
/// see through: `(x − log x)/x` becomes `(eˢ − s)/eˢ → 1`. Bounded by the
/// recursion depth like every other rewrite here.
fn try_log_scale_up(
    expr: ExprId,
    var: ExprId,
    pool: &ExprPool,
    ctx: &mut LimitCtx,
    depth: u32,
) -> Result<Option<ExprId>, LimitError> {
    const MAX_SCALE_UPS: usize = 2;
    let level = ctx.scale_ups;
    if level >= MAX_SCALE_UPS || depth > 24 {
        return Ok(None);
    }
    let s = pool.symbol(format!("__lt_up{level}"), crate::kernel::Domain::Real);
    let mut m = HashMap::new();
    m.insert(var, pool.func("exp".to_string(), vec![s]));
    let lifted = simplify(subs(expr, &m, pool), pool).value;
    ctx.scale_ups = level + 1;
    let r = limit_inner(
        lifted,
        s,
        pool.pos_infinity(),
        LimitDirection::Bidirectional,
        pool,
        ctx,
        depth + 1,
    );
    ctx.scale_ups = level;
    match r {
        Ok(v) if !depends_on(v, s, pool) => Ok(Some(v)),
        Ok(_) => Ok(None),
        Err(LimitError::DepthExceeded) => Err(LimitError::DepthExceeded),
        Err(_) => Ok(None),
    }
}

/// True when `expr` holds a negative power of a literal `0` (a pole left by
/// substituting the expansion point) outside every head that tames it: a
/// bounded function (`sin`, `cos`, `tanh`, `atan`, `erf`) or `log`, which grows
/// slower than every power. Such a pole times a vanishing factor is
/// indeterminate, whatever `simplify` makes of `0·0⁻¹`.
pub(crate) fn has_untamed_pole(expr: ExprId, pool: &ExprPool) -> bool {
    match pool.get(expr) {
        ExprData::Pow { base, exp } => {
            let negative = match pool.get(exp) {
                ExprData::Integer(n) => n.0 < 0,
                ExprData::Rational(r) => r.0 < 0,
                _ => false,
            };
            // The substituted point need not be a literal: `ξ ↦ 0` in `0 + ξ`
            // leaves `0 + 0`, which only the interpreter calls zero.
            let zero_base = matches!(pool.get(base), ExprData::Integer(n) if n.0 == 0)
                || (is_closed_arithmetic(base, pool)
                    && crate::jit::eval_interp(base, &HashMap::new(), pool) == Some(0.0));
            (negative && zero_base) || has_untamed_pole(base, pool) || has_untamed_pole(exp, pool)
        }
        ExprData::Func { name, args } => {
            if matches!(name.as_str(), "sin" | "cos" | "tanh" | "atan" | "erf") {
                return false;
            }
            // `log` of a power-like pole grows slower than the pole, but `log`
            // of an exponential one (`log(2^{0⁻¹} + 3^{0⁻¹})`) is a pole itself.
            if matches!(name.as_str(), "log" | "ln") {
                return args.iter().any(|&a| has_exponential_pole(a, pool));
            }
            args.iter().any(|&a| has_untamed_pole(a, pool))
        }
        ExprData::Add(xs) | ExprData::Mul(xs) => xs.iter().any(|&x| has_untamed_pole(x, pool)),
        _ => false,
    }
}

/// True when `expr` holds a head at one of its singular points
/// ([`super::singular_points`]) that a vanishing factor does not beat — so a
/// coefficient that folds to "zero" is not zero, only a cancelled `∞ − ∞`.
///
/// A logarithmic singularity (`log`, `Ei`, `Ci`, `Chi`, `li`, `atanh`,
/// `acoth`) grows slower than every power, so under a product with an exactly
/// zero factor (`0·Ei(0)`, the constant term of `x·Ei(x)`) it is beaten, as
/// [`has_untamed_pole`] treats `log`. A pole (`Γ(0)`, `ψ(0)`, `ζ(1)`, …) is
/// never beaten that way: `x·Γ(x) → 1`.
///
/// A bare `log` is left out, as before this check existed: every derivative
/// of `log(a) − log(b)` with `a, b → 0` carries `a⁻¹`, `b⁻¹` poles that
/// [`has_untamed_pole`] already stops at, and the constant term alone being
/// skipped is what gives `lim_{x→0⁺} (log(sin x) − log x) = 0`.
fn has_cancelled_singularity(expr: ExprId, pool: &ExprPool) -> bool {
    use super::singular_points::{lands_on_singularity, ArgValue};
    fn is_log_type(name: &str) -> bool {
        matches!(
            name,
            "log" | "ln" | "Ei" | "Ci" | "Chi" | "li" | "atanh" | "acoth" | "lambert_wm1"
        )
    }
    fn is_closed_zero(e: ExprId, pool: &ExprPool) -> bool {
        matches!(pool.get(e), ExprData::Integer(n) if n.0 == 0)
            || (is_closed_arithmetic(e, pool)
                && crate::jit::eval_interp(e, &HashMap::new(), pool) == Some(0.0))
    }
    fn walk(e: ExprId, pool: &ExprPool, under_zero: bool) -> bool {
        match pool.get(e) {
            ExprData::Func { name, args } => {
                (!matches!(name.as_str(), "log" | "ln")
                    && lands_on_singularity(&name, &args, |a| ArgValue::closed(a, pool))
                    && !(under_zero && is_log_type(&name)))
                    || args.iter().any(|&a| walk(a, pool, false))
            }
            ExprData::Mul(xs) => {
                let zero = under_zero || xs.iter().any(|&x| is_closed_zero(x, pool));
                xs.iter().any(|&x| walk(x, pool, zero))
            }
            ExprData::Add(xs) => xs.iter().any(|&x| walk(x, pool, under_zero)),
            ExprData::Pow { base, exp } => walk(base, pool, under_zero) || walk(exp, pool, false),
            _ => false,
        }
    }
    walk(expr, pool, false)
}

/// `true` when a pole sits in an exponent: `a^{(…0⁻¹…)}` or `exp(…0⁻¹…)`.
fn has_exponential_pole(expr: ExprId, pool: &ExprPool) -> bool {
    match pool.get(expr) {
        ExprData::Pow { base, exp } => {
            has_untamed_pole(exp, pool) || has_exponential_pole(base, pool)
        }
        ExprData::Func { name, args } => {
            (name == "exp" && args.iter().any(|&a| has_untamed_pole(a, pool)))
                || args.iter().any(|&a| has_exponential_pole(a, pool))
        }
        ExprData::Add(xs) | ExprData::Mul(xs) => xs.iter().any(|&x| has_exponential_pole(x, pool)),
        _ => false,
    }
}

/// `(g^m)^n ↦ g^{m n}` when `m,n ∈ ℤ`, so substitutions like `(1/t)^k` become `t^{-k}` Laurent heads.
fn flatten_nested_integer_pow(expr: ExprId, pool: &ExprPool) -> ExprId {
    match pool.get(expr) {
        ExprData::Pow { base, exp } => {
            let base = flatten_nested_integer_pow(base, pool);
            let exp_fl = flatten_nested_integer_pow(exp, pool);
            if let (
                ExprData::Pow {
                    base: b2,
                    exp: inner_exp,
                },
                ExprData::Integer(outer_e),
            ) = (pool.get(base), pool.get(exp_fl))
            {
                if let ExprData::Integer(inner_e) = pool.get(inner_exp) {
                    let prod = inner_e.0.clone() * outer_e.0.clone();
                    return pool.pow(flatten_nested_integer_pow(b2, pool), pool.integer(prod));
                }
            }
            // `(a·b)^n ↦ a^n·b^n` for an integer `n`: the `x ↦ −1/t`
            // substitution at `−∞` turns every `x⁻¹` into `(−1·t⁻¹)⁻¹`, which
            // `simplify` leaves as it is, so `sin(x)/x` at `−∞` reached the
            // `t → 0⁺` rules as `sin(−t⁻¹)·(−1·t⁻¹)⁻¹` and none of them
            // matched — `lim_{x→−∞} sin(x)/x` was refused while the `+∞` side
            // returned `0`.
            if let (ExprData::Mul(factors), ExprData::Integer(_)) =
                (pool.get(base), pool.get(exp_fl))
            {
                return pool.mul(
                    factors
                        .iter()
                        .map(|&f| flatten_nested_integer_pow(pool.pow(f, exp_fl), pool))
                        .collect(),
                );
            }
            pool.pow(base, exp_fl)
        }
        ExprData::Mul(xs) => pool.mul(
            xs.iter()
                .map(|x| flatten_nested_integer_pow(*x, pool))
                .collect(),
        ),
        ExprData::Add(xs) => pool.add(
            xs.iter()
                .map(|x| flatten_nested_integer_pow(*x, pool))
                .collect(),
        ),
        ExprData::Func { name, args } => {
            let na: Vec<ExprId> = args
                .iter()
                .map(|a| flatten_nested_integer_pow(*a, pool))
                .collect();
            pool.func(name.clone(), na)
        }
        _ => expr,
    }
}

/// After ``x ↦ 1/t``, common forms are ``Mul(numer, denom^{-1})`` with ``Pow(t,-1)``
/// sprinkled through both.  Clear those poles by multiplying by ``t^k`` until
/// numerator and denominator describe an honest polynomial quotient in ``t``.
fn canonical_polynomial_quotient_in_var(
    expr: ExprId,
    t: ExprId,
    pool: &ExprPool,
    ctx: &mut LimitCtx,
) -> Result<ExprId, LimitError> {
    let (n_raw, d_raw) = numerator_denominator(expr, pool);
    let has_trivial_denom = d_raw == pool.integer(1_i32);
    // When d_raw == 1 the expr might still have negative powers of t in a sum (e.g. 1 + t^{-1}).
    // Skip k=0 in that case to avoid an infinite loop, but still try higher k values.
    for k in 0_i64..=40 {
        if has_trivial_denom && k == 0 {
            continue;
        }
        // Each pass runs `simplify_expanded` twice on the whole expression, so
        // a 41-iteration sweep over a large input is long enough to need to be
        // interruptible even though the loop count itself is bounded.
        ctx.checkpoint(pool)?;
        let tk = pool.pow(t, pool.integer(k));
        let n = simplify_expanded(pool.mul(vec![tk, n_raw]), pool).value;
        let d = simplify_expanded(pool.mul(vec![tk, d_raw]), pool).value;
        let (n, d) = match (poly_normal(n, vec![t], pool), poly_normal(d, vec![t], pool)) {
            (Ok(nn), Ok(dd)) => (nn, dd),
            _ => continue,
        };
        if let Ok(rf) = RationalFunction::from_symbolic(n, d, vec![t], pool) {
            let nx = rf.numer.to_expr(pool);
            let dx = rf.denom.to_expr(pool);
            return Ok(
                simplify(pool.mul(vec![nx, pool.pow(dx, pool.integer(-1_i32))]), pool).value,
            );
        }
    }
    Ok(expr)
}

fn limit_inner(
    expr: ExprId,
    var: ExprId,
    point: ExprId,
    direction: LimitDirection,
    pool: &ExprPool,
    ctx: &mut LimitCtx,
    depth: u32,
) -> Result<ExprId, LimitError> {
    const MAX_DEPTH: u32 = 48;
    const SERIES_ORDER: u32 = 32;
    if depth > MAX_DEPTH {
        return Err(LimitError::DepthExceeded);
    }
    ctx.checkpoint(pool)?;

    if !depends_on(expr, var, pool) {
        if substitution_is_singular(expr, pool) {
            return Err(LimitError::Unsupported);
        }
        return Ok(fold_known_reals(simplify(expr, pool).value, pool));
    }

    if let Some(r) = try_special_function_limits(expr, var, point, direction, pool)? {
        return Ok(r);
    }

    if let Some(r) = try_stirling_limit(expr, var, point, pool, ctx, depth)? {
        return Ok(r);
    }

    // The special-function basis the integrator emits over. Placed with the
    // other table lookups and ahead of the `x ↦ 1/t` substitution, which would
    // hand `erf(1/t)` to a Taylor expansion that cannot see through it.
    if let Some(r) = try_special_basis_limit(expr, var, point, direction, pool, ctx, depth)? {
        return Ok(r);
    }
    if let Some(r) = try_special_basis_algebra(expr, var, point, direction, pool, ctx, depth)? {
        return Ok(r);
    }
    if let Some(r) = try_continuous_composition(expr, var, point, direction, pool, ctx, depth)? {
        return Ok(r);
    }

    // Indeterminate power f^g (1^∞, 0^0, ∞^0): rewrite to exp(g·log f).
    // Runs for finite points as well as ±∞ so textbook forms like
    // `(1+x)^(1/x) → e` as `x → 0` are not lost to the `1^anything → 1` fold.
    if let Some(r) = try_indeterminate_power(expr, var, point, direction, pool, ctx, depth)? {
        return Ok(r);
    }
    if let Some(r) = try_parameter_base_power(expr, var, point, direction, pool, ctx, depth)? {
        return Ok(r);
    }

    // `Σ cᵢ·x^{rᵢ}` with radicals: read off the top-degree term.
    if is_pos_infinity(point, pool) {
        if let Some(r) = crate::calculus::gruntz::generalized_polynomial_limit(expr, var, pool) {
            return Ok(r);
        }
    }

    // Gruntz algorithm — best for exp/log expressions at +∞ (runs before the 1/t substitution
    // so the exp structure is still visible in the original variable).
    if is_pos_infinity(point, pool) {
        if let Some(r) = try_gruntz_at(expr, var, pool, ctx, depth)? {
            return Ok(r);
        }
    }

    // Leading-order route at ±∞ for algebraic/analytic scales, tried before the
    // plain `x ↦ 1/t` substitution below: that substitution hands the result to
    // a Taylor expansion, which cannot see through a radical and instead
    // differentiates it thirty-two times.
    if is_pos_infinity(point, pool) || is_neg_infinity(point, pool) {
        let toward_pos = is_pos_infinity(point, pool);
        if let Some(r) = try_regularized_infinity_limit(expr, var, toward_pos, pool, ctx)? {
            return Ok(r);
        }
    }

    if is_pos_infinity(point, pool) {
        let t = pool.symbol("__lt_inf", crate::kernel::Domain::Real);
        let inv_t = pool.pow(t, pool.integer(-1_i32));
        let mut m = HashMap::new();
        m.insert(var, inv_t);
        let after_subs = subs(expr, &m, pool);
        let after_flatten = flatten_nested_integer_pow(after_subs, pool);
        let after_canon = canonical_polynomial_quotient_in_var(after_flatten, t, pool, ctx)?;
        let e2 = simplify(after_canon, pool).value;
        let substituted = limit_inner(
            e2,
            t,
            pool.integer(0_i32),
            LimitDirection::Plus,
            pool,
            ctx,
            depth + 1,
        );
        if let Err(e) = &substituted {
            if !matches!(e, LimitError::DepthExceeded) && mentions_log_of(expr, var, pool) {
                if let Some(v) = try_log_scale_up(expr, var, pool, ctx, depth)? {
                    return Ok(v);
                }
            }
        }
        return substituted;
    }

    if is_neg_infinity(point, pool) {
        let t = pool.symbol("__lt_ninf", crate::kernel::Domain::Real);
        let rep = pool.mul(vec![
            pool.integer(-1_i32),
            pool.pow(t, pool.integer(-1_i32)),
        ]);
        let mut m = HashMap::new();
        m.insert(var, rep);
        let canon = canonical_polynomial_quotient_in_var(
            flatten_nested_integer_pow(subs(expr, &m, pool), pool),
            t,
            pool,
            ctx,
        )?;
        let e2 = simplify(canon, pool).value;
        let substituted = limit_inner(
            e2,
            t,
            pool.integer(0_i32),
            LimitDirection::Plus,
            pool,
            ctx,
            depth + 1,
        );
        // **Reflection fallback**, on the unresolved path only.
        //
        // `lim_{x→−∞} f(x) = lim_{y→+∞} f(−y)` is an identity, and the `+∞`
        // side of this function is strictly better equipped: the Gruntz
        // algorithm runs there and nowhere else. The `x ↦ −1/t` substitution
        // above turns `x·exp(−x²)` into `−exp(−t⁻²)/t`, which has no Taylor
        // expansion at `0` — the recursive call comes back with a residual
        // `0^{negative}` rather than an error, and `limit_body` is what
        // eventually rejects it. Gruntz answers `lim_{y→+∞} −y·exp(−y²) = 0`
        // immediately, and that limit is exactly what
        // `∫_{-∞}^{∞} x²·exp(−x²) dx` needs at its lower bound.
        //
        // "Unresolved" therefore has to mean the same thing `limit_body` means
        // by it: an error, a residual `0^{negative}`, or a value that still
        // mentions the substitution variable. In every one of those cases the
        // original outcome is returned unchanged if the reflection also fails,
        // so nothing that resolves today can resolve differently.
        let unresolved = match &substituted {
            Err(_) => true,
            Ok(v) => contains_zero_to_negative_power(*v, pool) || depends_on(*v, t, pool),
        };
        if unresolved {
            if let Ok(v) = reflected_limit(expr, var, direction, pool, ctx, depth) {
                return Ok(v);
            }
        }
        return substituted;
    }

    if let Some(r) = try_direct_substitution(expr, var, point, pool) {
        return Ok(r);
    }

    // `tan(x) − tan(x + π)` at `π/2` substitutes to two poles that cancel
    // only once the arguments agree: shift every circular argument by its
    // whole multiples of `π` (an identity) and start again.
    if let Some(reduced) = super::trig_pole::reduce_period_shifts(expr, pool) {
        let reduced = simplify(reduced, pool).value;
        if reduced != expr {
            return limit_inner(reduced, var, point, direction, pool, ctx, depth + 1);
        }
    }

    if let Some(r) = try_log_singular_regrouping(expr, var, point, direction, pool, ctx, depth)? {
        return Ok(r);
    }

    if let Some(r) = try_trig_pole_limit(expr, var, point, direction, pool) {
        return Ok(r);
    }

    if let Some(r) = try_x_log_x_at_zero(expr, var, point, direction, pool, ctx, depth)? {
        return Ok(r);
    }

    if let Some(r) = try_log_factor_split(expr, var, point, direction, pool, ctx, depth)? {
        return Ok(r);
    }
    if let Some(r) = try_log_term_sum(expr, var, point, direction, pool, ctx, depth)? {
        return Ok(r);
    }

    // Ahead of L'Hôpital and the integer-power expansion: both work in integer
    // powers, and on a fractional power (`(√x + x)/x^{1/3}`) they spend the
    // whole work allowance differentiating radicals before this exact
    // substitution gets its turn.
    if let Some(r) = try_puiseux_substitution(expr, var, point, direction, pool, ctx, depth)? {
        return Ok(r);
    }

    if let Some(r) = try_lhopital(expr, var, point, direction, pool, ctx, depth)? {
        return Ok(r);
    }

    if let Some(r) = try_expansion_limit(expr, var, point, direction, pool, ctx, SERIES_ORDER)? {
        return Ok(r);
    }

    if let Some(r) = try_constant_factor(expr, var, point, direction, pool, ctx, depth)? {
        return Ok(r);
    }

    Err(LimitError::Unsupported)
}

/// `gamma` / `loggamma` / `digamma` / `polygamma` at `+∞`: replace each by an
/// asymptotically equivalent elementary expression (Stirling) where that is
/// sound, and take the limit of the result. See
/// [`crate::calculus::limit_stirling`] for which shapes qualify; anything
/// else is `Ok(None)` and falls through to the other rules.
fn try_stirling_limit(
    expr: ExprId,
    var: ExprId,
    point: ExprId,
    pool: &ExprPool,
    ctx: &mut LimitCtx,
    depth: u32,
) -> Result<Option<ExprId>, LimitError> {
    use crate::calculus::limit_stirling::{mentions_gamma_family, Rewriter};
    if !is_pos_infinity(point, pool) || !mentions_gamma_family(expr, var, pool) {
        return Ok(None);
    }
    let mut rw = Rewriter {
        var,
        pool,
        goes_to_infinity: |u: ExprId| {
            !mentions_gamma_family(u, var, pool)
                && matches!(
                    limit_inner(u, var, point, LimitDirection::Bidirectional, pool, ctx, depth + 1),
                    Ok(v) if is_pos_infinity(v, pool)
                )
        },
    };
    let Some(rewritten) = rw.top(expr) else {
        return Ok(None);
    };
    let rewritten = simplify(rewritten, pool).value;
    // Stirling leaves a product of `exp(·)` factors whose exponents cancel to
    // leading order; handing the product to Gruntz as is makes it rediscover
    // that cancellation (and run out of depth). Take the limit of the
    // collected exponent instead when every other factor is a positive
    // constant or a constant power of something tending to `+∞`.
    if let Some((exponent, constant)) = exp_log_form(rewritten, var, point, pool, ctx, depth) {
        let exponent = simplify_expanded(
            crate::calculus::limit_stirling::split_polynomial_logs(exponent, var, pool),
            pool,
        )
        .value;
        match limit_inner(
            exponent,
            var,
            point,
            LimitDirection::Bidirectional,
            pool,
            ctx,
            depth + 1,
        ) {
            Ok(l) if is_pos_infinity(l, pool) => return Ok(Some(pool.pos_infinity())),
            Ok(l) if is_neg_infinity(l, pool) => return Ok(Some(pool.integer(0_i32))),
            Ok(l) if !depends_on(l, var, pool) && is_finite_limit_value(l, pool) => {
                let v = pool.mul(vec![constant, pool.func("exp", vec![l])]);
                return Ok(Some(simplify(v, pool).value));
            }
            Err(LimitError::DepthExceeded) => return Err(LimitError::DepthExceeded),
            _ => {}
        }
    }
    match limit_inner(
        rewritten,
        var,
        point,
        LimitDirection::Bidirectional,
        pool,
        ctx,
        depth + 1,
    ) {
        Ok(v) => Ok(Some(v)),
        Err(LimitError::DepthExceeded) => Err(LimitError::DepthExceeded),
        Err(_) => Ok(None),
    }
}

/// `f = C · exp(E)` read off a product: `exp(a)^c` contributes `c·a`, a
/// factor `b^c` (or `b`) with `b → +∞` and `c` constant contributes
/// `c·log b`, and positive rational constants go into `C`. `None` unless at
/// least one `exp` factor is present and every factor is accounted for.
fn exp_log_form(
    expr: ExprId,
    var: ExprId,
    point: ExprId,
    pool: &ExprPool,
    ctx: &mut LimitCtx,
    depth: u32,
) -> Option<(ExprId, ExprId)> {
    // Flatten products and constant powers of products: `(a·b)^c → a^c, b^c`.
    let mut work = vec![(expr, pool.integer(1_i32))];
    let mut factors: Vec<ExprId> = Vec::new();
    while let Some((e, c)) = work.pop() {
        if factors.len() > 64 {
            return None;
        }
        match pool.get(e) {
            ExprData::Mul(xs) => work.extend(xs.iter().map(|&x| (x, c))),
            // Every base kept below is `exp(·)`, a positive constant or tends
            // to `+∞`, so `(b^e)^c = b^{e·c}` holds for it.
            ExprData::Pow { base, exp } if !depends_on(exp, var, pool) => {
                work.push((base, simplify(pool.mul(vec![c, exp]), pool).value));
            }
            ExprData::Func { name, args } if name == "sqrt" && args.len() == 1 => {
                let half = pool.rational(1, 2);
                work.push((args[0], simplify(pool.mul(vec![c, half]), pool).value));
            }
            _ => factors.push(if c == pool.integer(1_i32) {
                e
            } else {
                pool.pow(e, c)
            }),
        }
    }
    let mut exponent = Vec::new();
    let mut constant = Vec::new();
    let mut saw_exp = false;
    let mut to_infinity = |b: ExprId| {
        matches!(
            limit_inner(b, var, point, LimitDirection::Bidirectional, pool, ctx, depth + 1),
            Ok(v) if is_pos_infinity(v, pool)
        )
    };
    for f in factors {
        if !depends_on(f, var, pool) {
            let positive = match pool.get(f) {
                ExprData::Integer(n) => n.0 > 0,
                ExprData::Rational(r) => r.0 > 0,
                _ => quantity_sign(f, pool) == Some(Sign::Positive),
            };
            if !positive {
                return None;
            }
            constant.push(f);
            continue;
        }
        let (base, c) = match pool.get(f) {
            ExprData::Pow { base, exp } if !depends_on(exp, var, pool) => (base, exp),
            _ => (f, pool.integer(1_i32)),
        };
        if let ExprData::Func { name, args } = pool.get(base) {
            if name == "exp" && args.len() == 1 {
                saw_exp = true;
                exponent.push(pool.mul(vec![c, args[0]]));
                continue;
            }
        }
        if !to_infinity(base) {
            return None;
        }
        exponent.push(pool.mul(vec![c, pool.func("log", vec![base])]));
    }
    if !saw_exp {
        return None;
    }
    Some((pool.add(exponent), pool.mul(constant)))
}

/// `lim (c · g) = c · lim g` when `c` does not depend on `var`.
///
/// The rule every other route in this engine assumes has already happened, and
/// which nothing was actually doing for a *symbolic* `c`.
/// [`crate::calculus::series::local_expansion`] handles a pole by pushing the
/// expression through `RationalFunction::from_symbolic` in the single variable
/// it is expanding in; a second free symbol is not a polynomial in that
/// variable, the construction fails, and the fallback is a plain Taylor loop —
/// which for `k/ξ` produces the coefficient `k·0⁻¹` and a claimed valuation of
/// `0`. That is caught downstream (`contains_zero_to_negative_power`) and
/// reported as "no rule applies", so `lim_{x→∞} k·x` and every improper
/// integral of `e^{-k·t}` failed for a reason that had nothing to do with `k`.
///
/// Splitting the constant off first sidesteps that entirely: `lim g` is a
/// one-symbol problem the existing machinery already solves, and multiplying
/// the answer back is arithmetic — *except* against an infinite `lim g`, where
/// `c·(+∞)` needs `c`'s sign and there is no honest default. That is the one
/// place a stated assumption is load-bearing, and the one place this refuses
/// without one.
fn try_constant_factor(
    expr: ExprId,
    var: ExprId,
    point: ExprId,
    direction: LimitDirection,
    pool: &ExprPool,
    ctx: &mut LimitCtx,
    depth: u32,
) -> Result<Option<ExprId>, LimitError> {
    let ExprData::Mul(args) = pool.get(expr) else {
        return Ok(None);
    };
    let (constant, varying): (Vec<ExprId>, Vec<ExprId>) =
        args.iter().partition(|&&a| !depends_on(a, var, pool));
    if constant.is_empty() || varying.is_empty() {
        return Ok(None);
    }
    // `pool.mul(vec![x])` interns a one-child `Mul`, which `simplify` leaves
    // alone and which every structural matcher downstream (`try_exp_of_anything`
    // first among them) fails to recognise. Rebuild singletons as themselves.
    let regroup = |factors: Vec<ExprId>| match factors.len() {
        1 => factors[0],
        _ => simplify(pool.mul(factors), pool).value,
    };
    let coefficient = regroup(constant);
    if !is_usable_limit_value(coefficient, pool) {
        return Ok(None);
    }
    let rest = regroup(varying);
    // `rest` is a strict sub-product of `expr` whose every factor depends on
    // `var`, so this rule cannot fire on it again and the recursion is one deep.
    let rest_limit = match limit_inner(rest, var, point, direction, pool, ctx, depth + 1) {
        Ok(l) => l,
        Err(LimitError::Unsupported) => return Ok(None),
        Err(e) => return Err(e),
    };

    let infinite = if is_pos_infinity(rest_limit, pool) {
        Some(1_i8)
    } else if is_neg_infinity(rest_limit, pool) {
        Some(-1_i8)
    } else {
        None
    };
    let Some(rest_sign) = infinite else {
        // Finite: ordinary arithmetic, no sign question to answer.
        return Ok(Some(
            simplify(pool.mul(vec![coefficient, rest_limit]), pool).value,
        ));
    };

    match factor_sign(coefficient, pool) {
        Some(Sign::Positive) => Ok(Some(signed_infinity(pool, rest_sign))),
        Some(Sign::Negative) => Ok(Some(signed_infinity(pool, -rest_sign))),
        // An exactly-zero coefficient makes the product identically zero, so
        // there is nothing indeterminate about `0 · ∞` here: the function whose
        // limit was asked for is the constant `0`.
        Some(Sign::Zero) => Ok(Some(pool.integer(0_i32))),
        None => {
            note_missing_assumption(coefficient, var, pool, ctx);
            Ok(None)
        }
    }
}

/// Clear a *fractional* power of `var − point` by substituting
/// `var = point ± hᑫ` with `h → 0⁺`.
///
/// Everything upstream of here expands in integer powers.
/// [`LocalExpansion::valuation`] is an `i32`, [`regularize_at_zero`] returns an
/// `i64`, and neither can represent the `−1/2` that `1/√x` has at `0`, so the
/// whole Laurent route declines and the engine used to fall back on plain
/// substitution — which is how `lim_{x→0} 1/√x` came back as the unusable
/// `sqrt(0)^-1`. Meanwhile `lim_{x→0} 1/x`, the same pole with an integer
/// exponent, was correctly refused for want of a direction. Two spellings of
/// one question, two different kinds of answer.
///
/// `t ↦ point + t^q` is a continuous, strictly increasing bijection from
/// `(0, ε)` onto `(point, point + εᑫ)`, so `lim_{h→0⁺} f(point + hᑫ)` *is*
/// `lim_{x→point⁺} f(x)`, and likewise on the left with `point − hᑫ`. Nothing
/// is approximated: with `q` the lcm of the exponent denominators every
/// fractional power of `(x − point)` becomes an integer power of `h`, and the
/// ordinary machinery takes it from there. `√x ↦ √(h²) = h` needs `h > 0`,
/// which is why `h` is interned in [`Domain::Positive`] — the same device
/// [`try_regularized_infinity_limit`] uses.
///
/// Two-sided limits are decided by agreement: both sides equal gives that
/// value, both sides different is [`LimitError::NeedsOneSided`] (exactly what
/// `1/x` reports), and a side that is *outside the domain* — `√x` has no left
/// neighbourhood — is not a disagreement, so the surviving side wins. That
/// last rule is the convention already documented on
/// [`approach_side_is_outside_the_domain`], and it is what makes
/// `lim_{x→0} 1/√x = +∞` rather than a refusal.
fn try_puiseux_substitution(
    expr: ExprId,
    var: ExprId,
    point: ExprId,
    direction: LimitDirection,
    pool: &ExprPool,
    ctx: &mut LimitCtx,
    depth: u32,
) -> Result<Option<ExprId>, LimitError> {
    if is_pos_infinity(point, pool) || is_neg_infinity(point, pool) {
        return Ok(None);
    }
    let Some(q) = fractional_power_denominator(expr, var, pool) else {
        return Ok(None);
    };
    ctx.checkpoint(pool)?;

    let mut one_side = |toward_plus: bool| -> Result<Option<ExprId>, LimitError> {
        let h = pool.symbol(
            if toward_plus {
                "__lt_puiseux_p"
            } else {
                "__lt_puiseux_m"
            },
            crate::kernel::Domain::Positive,
        );
        let h_q = pool.pow(h, pool.integer(i64::from(q)));
        let offset = if toward_plus {
            h_q
        } else {
            pool.mul(vec![pool.integer(-1_i32), h_q])
        };
        let mut m = HashMap::new();
        m.insert(var, pool.add(vec![point, offset]));
        let substituted = simplify(subs(expr, &m, pool), pool).value;
        // `(h⁶)^{1/3}`, `√(h⁶)`: the simplifier does not merge a power of a
        // power with a fractional outer exponent, which is right in general
        // and safe here, where `h > 0`.
        let substituted = simplify(collapse_positive_powers(substituted, h, pool), pool).value;
        // Termination: this rule may not hand itself back a problem of the
        // same shape. If a fractional power survived the substitution (it can,
        // for a nested radical such as `√(x + √x)`), decline rather than
        // recurse — `q` would not shrink and nothing bounds the descent.
        if fractional_power_denominator(substituted, h, pool).is_some() {
            return Ok(None);
        }
        match limit_inner(
            substituted,
            h,
            pool.integer(0_i32),
            LimitDirection::Plus,
            pool,
            ctx,
            depth + 1,
        ) {
            Ok(r) => Ok(Some(r)),
            // A side this rule cannot settle is not an error for the caller:
            // the rule simply does not apply. `NeedsOneSided` cannot escape
            // from a `Plus` sub-limit.
            Err(LimitError::Unsupported) | Err(LimitError::Series(_)) => Ok(None),
            Err(e) => Err(e),
        }
    };

    match direction {
        LimitDirection::Plus => one_side(true),
        LimitDirection::Minus => one_side(false),
        LimitDirection::Bidirectional => {
            let right = one_side(true)?;
            let left = one_side(false)?;
            match (left, right) {
                (Some(l), Some(r)) if l == r => Ok(Some(l)),
                (Some(_), Some(_)) => Err(LimitError::NeedsOneSided),
                // One side settled and the other is not merely hard but
                // *empty*: there is no left neighbourhood of `0` on which `√x`
                // is real, so there is no sequence to disagree along.
                (None, Some(r))
                    if approach_side_is_outside_the_domain(
                        expr,
                        var,
                        point,
                        LimitDirection::Minus,
                        pool,
                    ) =>
                {
                    Ok(Some(r))
                }
                (Some(l), None)
                    if approach_side_is_outside_the_domain(
                        expr,
                        var,
                        point,
                        LimitDirection::Plus,
                        pool,
                    ) =>
                {
                    Ok(Some(l))
                }
                _ => Ok(None),
            }
        }
    }
}

/// The lcm of the denominators of every fractional exponent applied to
/// something that depends on `var`, or `None` when they are all integers.
///
/// `sqrt`/`cbrt` count as the exponents `1/2` and `1/3`. Capped at
/// [`MAX_PUISEUX_INDEX`]: a substitution `x = h^60` is a sixtyfold blow-up in
/// the degree of everything downstream, and no useful limit needs one.
fn fractional_power_denominator(expr: ExprId, var: ExprId, pool: &ExprPool) -> Option<u32> {
    /// `false` means "give up on this expression" — an index too large to
    /// substitute, or a denominator that does not fit in a `u32`.
    fn walk(expr: ExprId, var: ExprId, pool: &ExprPool, acc: &mut u32) -> bool {
        if !depends_on(expr, var, pool) {
            return true;
        }
        let absorb = |index: u32, acc: &mut u32| match lcm_small(*acc, index) {
            Some(l) => {
                *acc = l;
                true
            }
            None => false,
        };
        match pool.get(expr) {
            ExprData::Func { name, args } => {
                let index = match name.as_str() {
                    "sqrt" => Some(2_u32),
                    "cbrt" => Some(3_u32),
                    _ => None,
                };
                if let Some(index) = index {
                    if !absorb(index, acc) {
                        return false;
                    }
                }
                args.iter().all(|&a| walk(a, var, pool, acc))
            }
            ExprData::Pow { base, exp } => {
                if let ExprData::Rational(r) = pool.get(exp) {
                    match r.0.denom().to_u32() {
                        Some(denom) if absorb(denom, acc) => {}
                        _ => return false,
                    }
                }
                walk(base, var, pool, acc) && walk(exp, var, pool, acc)
            }
            ExprData::Add(xs) | ExprData::Mul(xs) => xs.iter().all(|&x| walk(x, var, pool, acc)),
            _ => true,
        }
    }
    let mut acc = 1_u32;
    if !walk(expr, var, pool, &mut acc) {
        return None;
    }
    (acc > 1).then_some(acc)
}

/// `(hᵃ)ᵇ ↦ h^{ab}`, `√(hᵃ) ↦ h^{a/2}`, `∛(hᵃ) ↦ h^{a/3}` for rational
/// `a`, `b`, everywhere in `expr`. Sound only because `h > 0`: for a positive
/// base every real power is the principal one and the exponents multiply.
fn collapse_positive_powers(expr: ExprId, h: ExprId, pool: &ExprPool) -> ExprId {
    fn exponent_of_h(e: ExprId, h: ExprId, pool: &ExprPool) -> Option<rug::Rational> {
        if e == h {
            return Some(rug::Rational::from(1));
        }
        let ExprData::Pow { base, exp } = pool.get(e) else {
            return None;
        };
        if base != h {
            return None;
        }
        match pool.get(exp) {
            ExprData::Integer(n) => Some(rug::Rational::from(n.0.clone())),
            ExprData::Rational(r) => Some(r.0.clone()),
            _ => None,
        }
    }
    fn h_pow(h: ExprId, q: rug::Rational, pool: &ExprPool) -> ExprId {
        let (n, d) = q.into_numer_denom();
        if d == 1 {
            pool.pow(h, pool.integer(n))
        } else {
            pool.pow(h, pool.rational(n, d))
        }
    }
    if !depends_on(expr, h, pool) {
        return expr;
    }
    match pool.get(expr) {
        ExprData::Pow { base, exp } => {
            let base = collapse_positive_powers(base, h, pool);
            let outer = match pool.get(exp) {
                ExprData::Integer(n) => Some(rug::Rational::from(n.0.clone())),
                ExprData::Rational(r) => Some(r.0.clone()),
                _ => None,
            };
            if let (Some(a), Some(b)) = (exponent_of_h(base, h, pool), outer) {
                return h_pow(h, a * b, pool);
            }
            pool.pow(base, collapse_positive_powers(exp, h, pool))
        }
        ExprData::Func { name, args } => {
            let args: Vec<ExprId> = args
                .iter()
                .map(|&a| collapse_positive_powers(a, h, pool))
                .collect();
            let root = match name.as_str() {
                "sqrt" => Some(2),
                "cbrt" => Some(3),
                _ => None,
            };
            if let (Some(k), [a]) = (root, args.as_slice()) {
                if let Some(e) = exponent_of_h(*a, h, pool) {
                    return h_pow(h, e / rug::Rational::from(k), pool);
                }
            }
            pool.func(name, args)
        }
        ExprData::Add(xs) => pool.add(
            xs.iter()
                .map(|&x| collapse_positive_powers(x, h, pool))
                .collect(),
        ),
        ExprData::Mul(xs) => pool.mul(
            xs.iter()
                .map(|&x| collapse_positive_powers(x, h, pool))
                .collect(),
        ),
        _ => expr,
    }
}

/// Largest Puiseux index [`try_puiseux_substitution`] will substitute.
const MAX_PUISEUX_INDEX: u32 = 12;

fn lcm_small(a: u32, b: u32) -> Option<u32> {
    fn gcd(mut a: u32, mut b: u32) -> u32 {
        while b != 0 {
            let t = b;
            b = a % b;
            a = t;
        }
        a
    }
    if b == 0 {
        return None;
    }
    // Checked: `a / g * b` wrapped in `u32`, so `lcm_small(2, 2^31 + 1)` was
    // `Some(2)` — `√x + x^(1/2147483649)` passed the index screen as `2`.
    let l = (a / gcd(a, b)).checked_mul(b)?;
    (l <= MAX_PUISEUX_INDEX).then_some(l)
}

/// True when `expr` contains an algebraic (non-integer-power) head — `sqrt`,
/// `cbrt`, or a `Pow` with a fractional exponent.
fn contains_radical(expr: ExprId, pool: &ExprPool) -> bool {
    match pool.get(expr) {
        ExprData::Func { name, args } => {
            name == "sqrt" || name == "cbrt" || args.iter().any(|&a| contains_radical(a, pool))
        }
        ExprData::Pow { base, exp } => {
            matches!(pool.get(exp), ExprData::Rational(_))
                || contains_radical(base, pool)
                || contains_radical(exp, pool)
        }
        ExprData::Add(xs) | ExprData::Mul(xs) => xs.iter().any(|&x| contains_radical(x, pool)),
        _ => false,
    }
}

/// Leading-order limit of an *algebraic* expression at `±∞`.
///
/// Substitutes `x ↦ ±1/t` (`t → 0⁺`), regularizes the result structurally as
/// `f(±1/t) = t^v · u(t)` with `u` analytic and non-vanishing at `t = 0`
/// ([`regularize_at_zero`], the same valuation calculus
/// [`crate::calculus::asymptotic`] expands with), and reads the limit off the
/// leading Taylor coefficient of `u`.
///
/// The generic route below — substitute, clear poles, Taylor-expand the whole
/// thing — cannot see through a radical: for `√(x²+x) − x` it hands
/// `√(t⁻² + t⁻¹) − t⁻¹` to a 32-term Taylor expansion, and each successive
/// derivative of a nested radical is a constant factor larger than the last,
/// so the call never returns. Pulling the pole out of the radical first
/// (`√(t⁻²(1+t)) = t⁻¹√(1+t)`) leaves `t⁻¹·(√(1+t) − 1)`, whose analytic part
/// has bounded derivatives — the expansion is then immediate and exact, and
/// the ∞−∞ cancellation resolves to `1/2` instead of hanging.
///
/// Restricted to expressions that actually contain a radical: everything else
/// is already served by the existing routes, and this keeps their answers
/// untouched.
fn try_regularized_infinity_limit(
    expr: ExprId,
    var: ExprId,
    toward_pos: bool,
    pool: &ExprPool,
    ctx: &mut LimitCtx,
) -> Result<Option<ExprId>, LimitError> {
    // Escalated rather than fixed: only the first nonzero coefficient of `u`
    // decides the limit, and every further coefficient costs one more symbolic
    // derivative. Stopping at the first order that resolves keeps the common
    // case at three derivatives instead of thirty-two.
    const ORDERS: [u32; 3] = [4, 10, 24];

    if !contains_radical(expr, pool) {
        return Ok(None);
    }

    // `Domain::Positive`: the substituted variable approaches 0 from above, and
    // `regularize_at_zero`'s `(t^v·u)^e = t^{v·e}·u^e` step is only valid for
    // `t > 0`.
    let t = pool.symbol("__lt_reg", crate::kernel::Domain::Positive);
    let inv_t = pool.pow(t, pool.integer(-1_i32));
    let rep = if toward_pos {
        inv_t
    } else {
        pool.mul(vec![pool.integer(-1_i32), inv_t])
    };
    let mut m = HashMap::new();
    m.insert(var, rep);
    let f_of_t = simplify(subs(expr, &m, pool), pool).value;

    let Some((val, analytic)) = regularize_at_zero(f_of_t, t, pool) else {
        return Ok(None);
    };
    let Ok(val) = i32::try_from(val) else {
        return Ok(None);
    };

    let zero = pool.integer(0_i32);
    for order in ORDERS {
        ctx.checkpoint(pool)?;
        let Ok(exp) = local_expansion_with(analytic, t, zero, order, pool, ctx) else {
            return Ok(None);
        };
        let LocalExpansion {
            valuation,
            coeffs,
            h_expr,
        } = exp;
        let Some(total) = val.checked_add(valuation) else {
            return Ok(None);
        };
        let shifted = LocalExpansion {
            valuation: total,
            coeffs,
            h_expr,
        };
        // `t → 0⁺`, so even an odd-order pole has a determinate sign.
        //
        // An `Unsupported` here means the pole's sign turned on a fact nobody
        // stated. That is this *rule* declining, not the limit failing: the
        // routes below may still settle it by other means, and the missing
        // fact has already been recorded for the refusal message if they do
        // not. Every other error still propagates.
        match expansion_to_limit(shifted, t, pool, ctx, LimitDirection::Plus) {
            Ok(Some(r)) => return Ok(Some(r)),
            Ok(None) => {}
            Err(LimitError::Unsupported) => return Ok(None),
            Err(e) => return Err(e),
        }
    }
    Ok(None)
}

fn try_x_log_x_at_zero(
    expr: ExprId,
    var: ExprId,
    point: ExprId,
    direction: LimitDirection,
    pool: &ExprPool,
    ctx: &mut LimitCtx,
    depth: u32,
) -> Result<Option<ExprId>, LimitError> {
    if direction == LimitDirection::Minus {
        return Ok(None);
    }
    if !matches!(pool.get(point), ExprData::Integer(n) if n.0 == 0) {
        return Ok(None);
    }
    let ExprData::Mul(args) = pool.get(expr) else {
        return Ok(None);
    };
    if args.len() != 2 {
        return Ok(None);
    }
    let (a, b) = (args[0], args[1]);
    let log_of_var = |u: ExprId| {
        matches!(
            pool.get(u),
            ExprData::Func { name, args: av } if name == "log" && av.len() == 1 && av[0] == var
        )
    };
    let is_var = |u: ExprId| u == var;
    let ok = (is_var(a) && log_of_var(b)) || (is_var(b) && log_of_var(a));
    if !ok {
        return Ok(None);
    }
    // L'Hôpital on log(x) / x^{-1}: (1/x) / (-1/x^2) = -x  → 0 as x→0+.
    let f = pool.func("log", vec![var]);
    let g = pool.pow(var, pool.integer(-1_i32));
    let fp = diff(f, var, pool)?.value;
    let gp = diff(g, var, pool)?.value;
    let ratio = rational_quotient(fp, gp, pool);
    Ok(Some(limit_inner(
        ratio,
        var,
        point,
        LimitDirection::Plus,
        pool,
        ctx,
        depth + 1,
    )?))
}

/// `false` when the parts of a sum or product have no real values in common
/// on the approach: one part is undefined on the approach side
/// (`log x + √(−x)` at `0⁺`), or, two-sided, one part is undefined on each
/// side. Splitting such an expression into separate limits would combine
/// limits taken over disjoint sets and answer a question the whole expression
/// does not pose. Positive evidence only, as for
/// [`approach_side_is_outside_the_domain`].
fn real_domains_meet(
    parts: &[ExprId],
    var: ExprId,
    point: ExprId,
    direction: LimitDirection,
    pool: &ExprPool,
) -> bool {
    let outside = |side: LimitDirection| {
        parts
            .iter()
            .any(|&t| approach_side_is_outside_the_domain(t, var, point, side, pool))
    };
    match direction {
        LimitDirection::Bidirectional => {
            !(outside(LimitDirection::Plus) && outside(LimitDirection::Minus))
        }
        side => !outside(side),
    }
}

/// `lim Σ tᵢ = Σ lim tᵢ` for a sum with a logarithmic term, when every term
/// has a limit and no two of them are infinities of opposite sign.
///
/// The counterpart of [`try_log_factor_split`] for sums: `log x + 1` at `0⁺`
/// has no Laurent expansion and no quotient form, and every general route
/// declined it, although it is `−∞ + 1`. Finite terms add; one-signed
/// infinities absorb the finite terms; `∞ − ∞` declines.
fn try_log_term_sum(
    expr: ExprId,
    var: ExprId,
    point: ExprId,
    direction: LimitDirection,
    pool: &ExprPool,
    ctx: &mut LimitCtx,
    depth: u32,
) -> Result<Option<ExprId>, LimitError> {
    let ExprData::Add(terms) = pool.get(expr) else {
        return Ok(None);
    };
    if !terms.iter().any(|&t| mentions_log_of(t, var, pool))
        || !real_domains_meet(&terms, var, point, direction, pool)
    {
        return Ok(None);
    }
    let mut finite = Vec::with_capacity(terms.len());
    let mut infinity: Option<i8> = None;
    for &t in &terms {
        let l = match limit_inner(t, var, point, direction, pool, ctx, depth + 1) {
            Ok(l) => l,
            Err(LimitError::DepthExceeded) => return Err(LimitError::DepthExceeded),
            Err(_) => return Ok(None),
        };
        let sign = if is_pos_infinity(l, pool) {
            1
        } else if is_neg_infinity(l, pool) {
            -1
        } else if is_finite_limit_value(l, pool) && is_usable_limit_value(l, pool) {
            finite.push(l);
            continue;
        } else {
            return Ok(None);
        };
        match infinity {
            Some(s) if s != sign => return Ok(None),
            _ => infinity = Some(sign),
        }
    }
    if let Some(sign) = infinity {
        return Ok(Some(signed_infinity(pool, sign)));
    }
    Ok(Some(simplify(pool.add(finite), pool).value))
}

/// `lim f·g = lim f · lim g` for a product split into its logarithmic factors
/// `g` and the rest `f`, when `f` tends to a **finite non-zero** limit of known
/// sign.
///
/// A logarithm is what the integer-power machinery cannot expand: neither the
/// Laurent route nor L'Hôpital's quotient form sees through `log x` at `0`, so
/// `(x − sin x)·log(x)/x³` (`= (x − sin x)/x³ · log x → ⅙ · (−∞)`) and
/// `xˣ·(log x + 1)` (L'Hôpital's step for `(xˣ − 1)/x`) were refused or ran
/// out of room although each factor's limit is elementary. With `lim f = c`,
/// `c ≠ 0` finite, the product has limit `c · lim g` whether `lim g` is finite
/// or `±∞` (the sign of `c` decides which infinity), so no indeterminate form
/// is ever multiplied out: a zero or infinite `lim f` declines.
fn try_log_factor_split(
    expr: ExprId,
    var: ExprId,
    point: ExprId,
    direction: LimitDirection,
    pool: &ExprPool,
    ctx: &mut LimitCtx,
    depth: u32,
) -> Result<Option<ExprId>, LimitError> {
    let ExprData::Mul(args) = pool.get(expr) else {
        return Ok(None);
    };
    let (logs, rest): (Vec<ExprId>, Vec<ExprId>) =
        args.iter().partition(|&&a| mentions_log_of(a, var, pool));
    if logs.is_empty()
        || rest.is_empty()
        || !rest.iter().any(|&a| depends_on(a, var, pool))
        || !real_domains_meet(&args, var, point, direction, pool)
    {
        return Ok(None);
    }
    let regroup = |factors: Vec<ExprId>| match factors.len() {
        1 => factors[0],
        _ => pool.mul(factors),
    };
    let (g, f) = (regroup(logs), regroup(rest));
    let declined = |e: LimitError| match e {
        LimitError::DepthExceeded => Err(LimitError::DepthExceeded),
        _ => Ok(None),
    };
    let c = match limit_inner(f, var, point, direction, pool, ctx, depth + 1) {
        Ok(c) => simplify(c, pool).value,
        Err(e) => return declined(e),
    };
    if !is_finite_limit_value(c, pool) || !is_usable_limit_value(c, pool) {
        return Ok(None);
    }
    let c_sign = match factor_sign(c, pool) {
        Some(Sign::Positive) => 1_i8,
        Some(Sign::Negative) => -1_i8,
        _ => return Ok(None),
    };
    let l = match limit_inner(g, var, point, direction, pool, ctx, depth + 1) {
        Ok(l) => l,
        Err(e) => return declined(e),
    };
    if is_pos_infinity(l, pool) {
        return Ok(Some(signed_infinity(pool, c_sign)));
    }
    if is_neg_infinity(l, pool) {
        return Ok(Some(signed_infinity(pool, -c_sign)));
    }
    if !is_finite_limit_value(l, pool) {
        return Ok(None);
    }
    Ok(Some(simplify(pool.mul(vec![c, l]), pool).value))
}

/// Detect an indeterminate power `base^exp` as `var → ±∞` and rewrite it to
/// `exp(exp · log(base))`, feeding that through the recursive limit machinery
/// (Gruntz collects the resulting `exp(h)` and gets the right answer).
///
/// Only the genuinely indeterminate exponential forms are rewritten:
///   * `1^∞`  (base → 1, exp → ±∞)
///   * `∞^0`  (base → ±∞, exp → 0)
///   * `0^0`  (base → 0, exp → 0)  — only when `base` is structurally positive
///
/// Non-indeterminate powers (e.g. `2^x → ∞`, `x^2 → ∞`, or `base → c ≠ 1` with
/// `exp → ∞`) are left untouched so the existing fast paths still apply and no
/// new silent-wrong answers are introduced.  `log(base)` is only formed when we
/// can establish `base > 0` near the limit.
fn try_indeterminate_power(
    expr: ExprId,
    var: ExprId,
    point: ExprId,
    direction: LimitDirection,
    pool: &ExprPool,
    ctx: &mut LimitCtx,
    depth: u32,
) -> Result<Option<ExprId>, LimitError> {
    let ExprData::Pow { base, exp } = pool.get(expr) else {
        return Ok(None);
    };
    // A constant base (e.g. exp(...) form is already handled, and 2^x is not
    // indeterminate) — only proceed when the base genuinely varies with `var`.
    if !depends_on(base, var, pool) {
        return Ok(None);
    }

    // Limits of the base and exponent (independently).
    let base_lim = match limit_inner(base, var, point, direction, pool, ctx, depth + 1) {
        Ok(b) => b,
        Err(_) => return Ok(None),
    };

    // When `base → 1`, the classic `1^∞` rewrite `exp(g·log f)` is licensed even
    // if `lim g` itself needs a one-sided approach (e.g. `(1+x)^(1/x)` as
    // `x → 0`): `lim (g·log f) = lim log(1+x)/x = 1` exists bidirectionally.
    if is_one_like(base_lim, pool) {
        let log_base = pool.func("log", vec![base]);
        let inner = simplify(pool.mul(vec![exp, log_base]), pool).value;
        if let Ok(inner_lim) = limit_inner(inner, var, point, direction, pool, ctx, depth + 1) {
            if is_pos_infinity(inner_lim, pool) {
                return Ok(Some(pool.pos_infinity()));
            }
            if is_neg_infinity(inner_lim, pool) {
                return Ok(Some(pool.integer(0_i32)));
            }
            let result = simplify(pool.func("exp", vec![inner_lim]), pool).value;
            return Ok(Some(result));
        }
    }

    let exp_lim = match limit_inner(exp, var, point, direction, pool, ctx, depth + 1) {
        Ok(e) => e,
        Err(_) => return Ok(None),
    };

    let base_is_one = is_one_like(base_lim, pool);
    let base_is_zero = is_zero_like(base_lim, pool);
    let base_is_inf = is_pos_infinity(base_lim, pool) || is_neg_infinity(base_lim, pool);
    let exp_is_zero = is_zero_like(exp_lim, pool);
    let exp_is_inf = is_pos_infinity(exp_lim, pool) || is_neg_infinity(exp_lim, pool);

    // Classify the indeterminate exponential forms.
    let indeterminate = (base_is_one && exp_is_inf)            // 1^∞
        || (base_is_inf && exp_is_zero)                       // ∞^0
        || (base_is_zero && exp_is_zero); // 0^0
    if !indeterminate {
        return Ok(None);
    }

    // `log(base)` must be valid: require base > 0 near the limit.  base → 1 or
    // base → +∞ are positive; base → 0 only qualifies if structurally positive.
    let base_positive = base_is_one
        || is_pos_infinity(base_lim, pool)
        || (base_is_zero && structurally_positive(base, pool));
    if !base_positive {
        return Ok(None);
    }

    // Rewrite f^g → exp(g · log f).  Compute the inner limit `L = lim(g · log f)`
    // via the existing (correct) machinery, then map it through exp:
    //   L finite → exp(L),   L = +∞ → +∞,   L = -∞ → 0.
    // Computing L directly (rather than recursing on `exp(g·log f)`) avoids the
    // Gruntz `exp(finite)` path, which only retains the leading order and would
    // give e.g. exp(1) for (1+2/x)^x instead of exp(2).
    let log_base = pool.func("log", vec![base]);
    let inner = simplify(pool.mul(vec![exp, log_base]), pool).value;
    let inner_lim = match limit_inner(inner, var, point, direction, pool, ctx, depth + 1) {
        Ok(l) => l,
        Err(_) => return Ok(None),
    };
    if is_pos_infinity(inner_lim, pool) {
        return Ok(Some(pool.pos_infinity()));
    }
    if is_neg_infinity(inner_lim, pool) {
        return Ok(Some(pool.integer(0_i32)));
    }
    // Finite inner limit ⇒ exp(L).
    let result = simplify(pool.func("exp", vec![inner_lim]), pool).value;
    Ok(Some(result))
}

/// `r^g` with a base `r` free of `var` that the assumptions make positive
/// (`Domain::Positive`, or `r > 0` stated in `alkahest.context`), anywhere in
/// `expr`: rewritten to `exp(g·log r)`, whose limit the exponential machinery
/// decides once the sign of `log r` is known — `lim_{n→∞} r^n = 0` under
/// `0 < r < 1`, and `(r^n − 1)/(r − 1) → 1/(1 − r)`. A literal base is left to
/// the existing paths, and a base of unknown sign is not touched: `r^n` for a
/// negative `r` is not real-valued.
fn try_parameter_base_power(
    expr: ExprId,
    var: ExprId,
    point: ExprId,
    direction: LimitDirection,
    pool: &ExprPool,
    ctx: &mut LimitCtx,
    depth: u32,
) -> Result<Option<ExprId>, LimitError> {
    let rewritten = rewrite_parameter_powers(expr, var, pool, 0);
    if rewritten == expr {
        return Ok(None);
    }
    // Not re-simplified: that could fold `exp(g·log r)` straight back to `r^g`.
    match limit_inner(rewritten, var, point, direction, pool, ctx, depth + 1) {
        Ok(l) => Ok(Some(l)),
        Err(_) => Ok(None),
    }
}

fn rewrite_parameter_powers(expr: ExprId, var: ExprId, pool: &ExprPool, level: u32) -> ExprId {
    if level > 64 || !depends_on(expr, var, pool) {
        return expr;
    }
    match pool.get(expr) {
        ExprData::Pow { base, exp } => {
            let exp2 = rewrite_parameter_powers(exp, var, pool, level + 1);
            if !depends_on(base, var, pool)
                && !matches!(
                    pool.get(base),
                    ExprData::Integer(_) | ExprData::Rational(_) | ExprData::Float(_)
                )
                && assumed_sign(base, pool) == Some(Sign::Positive)
            {
                let log_base = pool.func("log", vec![base]);
                return pool.func("exp", vec![pool.mul(vec![exp2, log_base])]);
            }
            let base2 = rewrite_parameter_powers(base, var, pool, level + 1);
            if base2 == base && exp2 == exp {
                expr
            } else {
                pool.pow(base2, exp2)
            }
        }
        ExprData::Add(xs) => {
            let ys: Vec<ExprId> = xs
                .iter()
                .map(|&x| rewrite_parameter_powers(x, var, pool, level + 1))
                .collect();
            if ys.iter().zip(xs.iter()).all(|(a, b)| a == b) {
                expr
            } else {
                pool.add(ys)
            }
        }
        ExprData::Mul(xs) => {
            let ys: Vec<ExprId> = xs
                .iter()
                .map(|&x| rewrite_parameter_powers(x, var, pool, level + 1))
                .collect();
            if ys.iter().zip(xs.iter()).all(|(a, b)| a == b) {
                expr
            } else {
                pool.mul(ys)
            }
        }
        _ => expr,
    }
}

/// Conservative structural test that `e > 0` everywhere it is defined — used to
/// license `log(e)` for `0^0` rewrites.  `1 + h` with positive constant part,
/// positive constants, even powers, and products/sums of positives qualify.
fn structurally_positive(e: ExprId, pool: &ExprPool) -> bool {
    match pool.get(e) {
        ExprData::Integer(n) => n.0 > 0,
        ExprData::Rational(r) => r.0 > 0,
        ExprData::Func { name, .. } if name == "exp" || name == "cosh" => true,
        ExprData::Pow { base, exp } => {
            if let ExprData::Integer(n) = pool.get(exp) {
                if n.0.clone() % 2 == 0 {
                    return true;
                }
            }
            structurally_positive(base, pool)
        }
        // A sum of positive terms: `e^{-2t} + e^{-3t}` in `(e^{-2t} + e^{-3t})^{1/t}`.
        ExprData::Mul(xs) | ExprData::Add(xs) => xs.iter().all(|x| structurally_positive(*x, pool)),
        _ => false,
    }
}

fn try_special_function_limits(
    expr: ExprId,
    var: ExprId,
    point: ExprId,
    direction: LimitDirection,
    pool: &ExprPool,
) -> Result<Option<ExprId>, LimitError> {
    let ExprData::Func { name, args } = pool.get(expr) else {
        return Ok(None);
    };
    if args.len() != 1 || args[0] != var {
        return Ok(None);
    }
    match name.as_str() {
        "exp" => {
            if is_pos_infinity(point, pool) {
                return Ok(Some(pool.pos_infinity()));
            }
            if is_neg_infinity(point, pool) {
                return Ok(Some(pool.integer(0_i32)));
            }
            if matches!(pool.get(point), ExprData::Integer(n) if n.0 == 0) {
                return Ok(Some(pool.integer(1_i32)));
            }
        }
        "log" => {
            if is_pos_infinity(point, pool) {
                return Ok(Some(pool.pos_infinity()));
            }
            if matches!(pool.get(point), ExprData::Integer(n) if n.0 == 0) {
                if direction == LimitDirection::Plus {
                    return Ok(Some(neg_infinity(pool)));
                }
                return Err(LimitError::NeedsOneSided);
            }
        }
        _ => {}
    }
    Ok(None)
}

/// Endpoint values of a function that is continuous on the whole line and has
/// a determinate value at each of `±∞`: `(name, value at −∞, value at +∞)`.
///
/// `None` in a slot means `+∞`. No entry needs `−∞` yet, and rather than
/// encode a value nothing uses, a function that diverges *downwards* at an
/// endpoint must not be added until this pair grows a third case — silently
/// reading `None` as "whichever infinity the argument went to" would be right
/// for an increasing function and wrong for a decreasing one.
///
/// Restricted to endpoints that are *exact rationals*, which is why `atan` and
/// `Si` are absent: `±π/2` needs a canonical π, and this crate spells π as an
/// ordinary symbol whose declared domain varies between call sites, so an
/// answer written with one would be a fresh symbol as often as not.
///
/// The functions listed are total and continuous on ℝ, so the *finite* case is
/// plain substitution and needs no side condition either.
const CONTINUOUS_ENDPOINTS: [(&str, Option<i32>, Option<i32>); 3] = [
    // exp: −∞ ↦ 0, +∞ ↦ +∞.
    ("exp", Some(0), None),
    // erf: −∞ ↦ −1, +∞ ↦ 1. The value a definite Gaussian integral needs.
    ("erf", Some(-1), Some(1)),
    ("tanh", Some(-1), Some(1)),
];

/// `lim f(g) = f(lim g)` for the `f` in [`CONTINUOUS_ENDPOINTS`].
///
/// `exp` is continuous and strictly increasing on the whole line and its two
/// endpoint values are known, so this composition is unconditional: `+∞ ↦ +∞`,
/// `−∞ ↦ 0`, and a finite `L ↦ exp(L)`. No side condition, no direction to
/// worry about, nothing to sample. The same holds of `erf` and `tanh`.
///
/// [`try_special_function_limits`] already did the `exp` half, but only for
/// the literal `exp(var)`. Everything else went to
/// [`crate::calculus::gruntz`], which for `exp(h)` with `h → +∞` builds
/// `ω = exp(−h)` and rewrites `exp(h)` as `ω⁻¹` — and `simplify` promptly
/// folds `exp(−h)⁻¹` straight back to `exp(h)`, so the rewrite is the identity
/// and the algorithm makes no progress. `lim_{x→∞} e^{2x}` and
/// `lim_{t→∞} e^{-k·t}` for `k < 0` both landed there. Answering the easy case
/// here leaves Gruntz the job it exists for: *cancelling* comparable
/// exponentials.
fn try_continuous_composition(
    expr: ExprId,
    var: ExprId,
    point: ExprId,
    direction: LimitDirection,
    pool: &ExprPool,
    ctx: &mut LimitCtx,
    depth: u32,
) -> Result<Option<ExprId>, LimitError> {
    let ExprData::Func { name, args } = pool.get(expr) else {
        return Ok(None);
    };
    if args.len() != 1 {
        return Ok(None);
    }
    let Some(&(_, at_neg_inf, at_pos_inf)) = CONTINUOUS_ENDPOINTS
        .iter()
        .find(|(known, _, _)| *known == name)
    else {
        return Ok(None);
    };
    let inner = args[0];
    if !depends_on(inner, var, pool) {
        return Ok(None);
    }
    // A failed inner limit is this rule declining, not the limit failing:
    // `lim_{x→0} e^{1/x}` has no two-sided inner limit, and Gruntz and the
    // expansion routes below may still know something.
    let Ok(inner_limit) = limit_inner(inner, var, point, direction, pool, ctx, depth + 1) else {
        return Ok(None);
    };
    for (matches_end, value) in [
        (is_pos_infinity(inner_limit, pool), at_pos_inf),
        (is_neg_infinity(inner_limit, pool), at_neg_inf),
    ] {
        if !matches_end {
            continue;
        }
        return Ok(Some(match value {
            Some(v) => pool.integer(v),
            None => pool.pos_infinity(),
        }));
    }
    if !is_usable_limit_value(inner_limit, pool) {
        return Ok(None);
    }
    Ok(Some(
        simplify(pool.func(name, vec![inner_limit]), pool).value,
    ))
}

/// Limits at `±∞` of the special functions the integrator now **emits**.
///
/// # Why this exists
///
/// `∫exp(−x²/2) dx` has been answered as `1.2533…·erf(0.7071…·x)` since the
/// special-function emitter landed, but `∫_{-∞}^{∞} exp(−x²/2) dx` still
/// refused: the fundamental theorem needs `lim_{x→±∞} F`, `limit` had no rule
/// for `erf`, and `eval_bound` (correctly) will not substitute an unevaluated
/// limit into `F(b) − F(a)`. The indefinite answer was useless to the definite
/// question. Every entry below is the standard value of a function this
/// codebase already defines to a pinned convention — DLMF §6.2 for the
/// exponential-integral family, DLMF §7.2(iii) for the normalised Fresnel
/// integrals — not a new claim.
///
/// # The argument is taken to its own limit first
///
/// [`try_special_function_limits`] only fires on `f(var)` literally. That is
/// too narrow here, because the emitter's answers carry a *scaled* argument
/// (`erf(0.7071·x)`, `Si(2·x)`): the limit of the argument is computed
/// recursively, and only a `±∞` there is dispatched on. A finite inner limit is
/// left to [`try_direct_substitution`], which is continuity and needs no table.
///
/// # `Ci`, `Chi` and `li` are `+∞` only
///
/// All three have a branch cut along the negative reals — `Ci(−x) = Ci(x) ± iπ`
/// — so they have **no real value** for a negative argument, which is exactly
/// why [`crate::primitive`]'s kernels refuse there. There is therefore no real
/// limit at `−∞` to report, and returning one would be inventing a real part of
/// a complex number. `None` here surfaces as a refusal upstream, which is the
/// honest answer.
fn try_special_basis_limit(
    expr: ExprId,
    var: ExprId,
    point: ExprId,
    direction: LimitDirection,
    pool: &ExprPool,
    ctx: &mut LimitCtx,
    depth: u32,
) -> Result<Option<ExprId>, LimitError> {
    let ExprData::Func { name, args } = pool.get(expr) else {
        return Ok(None);
    };
    if args.len() != 1 {
        return Ok(None);
    }
    if !matches!(
        name.as_str(),
        "erf"
            | "erfc"
            | "Si"
            | "Ci"
            | "Shi"
            | "Chi"
            | "Ei"
            | "li"
            | "fresnels"
            | "fresnelc"
            | "atan"
    ) {
        return Ok(None);
    }
    let Some(toward_pos) =
        argument_runs_to_infinity(args[0], var, point, direction, pool, ctx, depth)
    else {
        return Ok(None);
    };

    let half_pi = || {
        pool.mul(vec![
            pool.symbol("pi", crate::kernel::Domain::Real),
            pool.rational(1, 2),
        ])
    };
    let value = match (name.as_str(), toward_pos) {
        // erf(±∞) = ±1, erfc = 1 − erf.
        ("erf", true) => pool.integer(1_i32),
        ("erf", false) => pool.integer(-1_i32),
        ("erfc", true) => pool.integer(0_i32),
        ("erfc", false) => pool.integer(2_i32),
        // Si is odd with Si(∞) = π/2 (DLMF 6.2.9); Ci(∞) = 0 (DLMF 6.2.11).
        ("Si", true) => half_pi(),
        ("Si", false) => pool.mul(vec![pool.integer(-1_i32), half_pi()]),
        // atan is odd, increasing, with atan(±∞) = ±π/2 (DLMF 4.24.2 with the
        // principal branch). `lim_{x→∞} atan(x)` used to be refused outright
        // (E-LIMIT-005), and with it every `∫₀^∞` whose antiderivative is an
        // arctangent — `∫₀^∞ dx/(1+x²)` among them.
        ("atan", true) => half_pi(),
        ("atan", false) => pool.mul(vec![pool.integer(-1_i32), half_pi()]),
        ("Ci", true) => pool.integer(0_i32),
        // Shi is odd and grows like eˣ/x; Chi and Ei diverge at +∞ and Ei
        // decays to 0 at −∞ (DLMF 6.2.5: Ei(x) = ⨍_{-∞}^{x} eᵗ/t dt).
        ("Shi" | "Chi" | "Ei" | "li", true) => pool.pos_infinity(),
        ("Shi", false) => neg_infinity(pool),
        ("Ei", false) => pool.integer(0_i32),
        // Normalised Fresnel integrals: odd, with S(∞) = C(∞) = 1/2.
        ("fresnels" | "fresnelc", true) => pool.rational(1, 2),
        ("fresnels" | "fresnelc", false) => pool.rational(-1, 2),
        // `Ci`, `Chi`, `li` at −∞: no real value — see the doc comment.
        _ => return Ok(None),
    };
    Ok(Some(value))
}

/// Which infinity the argument of a special function runs to, or `None`.
///
/// The recursive [`limit_inner`] call is the general answer and is tried first.
/// The **linear fallback** behind it is not redundant: `limit` cannot currently
/// resolve `lim_{x→∞} 0.7071·x` at all (`lim_{x→∞} 2·x` is fine — the
/// difference is that a `Float` coefficient makes `poly_normal` decline, so the
/// `x ↦ 1/t` route hands `0.7071·t⁻¹` to a series expansion with nothing to say
/// about it). That is a pre-existing gap in the engine, unrelated to special
/// functions, but it lands squarely on this path because the emitted
/// antiderivatives carry exactly such coefficients: `∫exp(−x²/2) dx` is
/// `1.2533…·erf(0.7071…·x)`. Reading `c·x + d` off structurally, with `c` a
/// non-zero finite `f64` and `d` a finite constant, covers it without touching
/// the general engine.
///
/// A symbolic coefficient (`erf(√p·x)`) is **not** covered: its sign is a
/// question about `p`, and this function does not answer questions about `p`.
fn argument_runs_to_infinity(
    arg: ExprId,
    var: ExprId,
    point: ExprId,
    direction: LimitDirection,
    pool: &ExprPool,
    ctx: &mut LimitCtx,
    depth: u32,
) -> Option<bool> {
    if let Ok(inner) = limit_inner(arg, var, point, direction, pool, ctx, depth + 1) {
        if is_pos_infinity(inner, pool) {
            return Some(true);
        }
        if is_neg_infinity(inner, pool) {
            return Some(false);
        }
    }
    let point_pos = if is_pos_infinity(point, pool) {
        true
    } else if is_neg_infinity(point, pool) {
        false
    } else {
        return None;
    };
    let c = linear_coefficient_f64(arg, var, pool)?;
    Some((c > 0.0) == point_pos)
}

/// `Some(c)` when `arg` is `c·var + d` with `c` a non-zero finite `f64` and `d`
/// a finite `var`-free constant.
fn linear_coefficient_f64(arg: ExprId, var: ExprId, pool: &ExprPool) -> Option<f64> {
    if arg == var {
        return Some(1.0);
    }
    if !depends_on(arg, var, pool) {
        return None;
    }
    match pool.get(arg) {
        ExprData::Mul(xs) => {
            let mut coeff = 1.0_f64;
            let mut seen_var = false;
            for x in xs {
                if x == var {
                    if seen_var {
                        return None;
                    }
                    seen_var = true;
                    continue;
                }
                if depends_on(x, var, pool) {
                    return None;
                }
                coeff *= constant_f64(x, pool).filter(|v| v.is_finite())?;
            }
            (seen_var && coeff != 0.0 && coeff.is_finite()).then_some(coeff)
        }
        ExprData::Add(xs) => {
            let mut coeff: Option<f64> = None;
            for x in xs {
                if depends_on(x, var, pool) {
                    if coeff.is_some() {
                        return None;
                    }
                    coeff = Some(linear_coefficient_f64(x, var, pool)?);
                } else {
                    constant_f64(x, pool).filter(|v| v.is_finite())?;
                }
            }
            coeff
        }
        _ => None,
    }
}

/// Name prefix of every variable this module substitutes in for the original
/// one (`__lt_inf`, `__lt_ninf`, `__lt_refl`).  Seeing one in a *result* means
/// the sub-problem it was introduced for was never solved.
const LIMIT_SUBSTITUTION_PREFIX: &str = "__lt_";

/// The heads [`try_special_basis_limit`] has a table for.
const SPECIAL_BASIS_HEADS: [&str; 11] = [
    "erf", "erfc", "Si", "Ci", "Shi", "Chi", "Ei", "li", "fresnels", "fresnelc", "atan",
];

/// `true` when `expr` mentions one of [`SPECIAL_BASIS_HEADS`].
fn mentions_special_basis(expr: ExprId, pool: &ExprPool) -> bool {
    match pool.get(expr) {
        ExprData::Func { name, args } => {
            SPECIAL_BASIS_HEADS.contains(&name.as_str())
                || args.iter().any(|&a| mentions_special_basis(a, pool))
        }
        ExprData::Add(args) | ExprData::Mul(args) => {
            args.iter().any(|&a| mentions_special_basis(a, pool))
        }
        ExprData::Pow { base, exp } => {
            mentions_special_basis(base, pool) || mentions_special_basis(exp, pool)
        }
        _ => false,
    }
}

/// `true` when a computed limit is an ordinary finite value — no `∞`, and none
/// of this module's internal substitution variables, anywhere.
///
/// The second half is not hypothetical.  [`limit_inner`] hands a `±∞` point to
/// a `x ↦ ±1/t` substitution and returns whatever the recursive call on `t`
/// produced; when no rule fires, that is the substituted expression itself,
/// still written in `t`.  `limit_body` rejects the one shape of that it knows
/// (`0^{negative}`) and `eval_bound` rejects a value still mentioning the
/// *original* variable, but neither looks for `__lt_inf`.  A rule that
/// *combines* child limits — as [`try_special_basis_algebra`] does — must not
/// be the thing that launders an unsolved sub-problem into a finite-looking
/// product.
fn is_finite_limit_value(expr: ExprId, pool: &ExprPool) -> bool {
    match pool.get(expr) {
        ExprData::Symbol { name, .. } => {
            name != POS_INFINITY_SYMBOL && !name.starts_with(LIMIT_SUBSTITUTION_PREFIX)
        }
        ExprData::Add(args) | ExprData::Mul(args) | ExprData::Func { args, .. } => {
            args.iter().all(|&a| is_finite_limit_value(a, pool))
        }
        ExprData::Pow { base, exp } => {
            is_finite_limit_value(base, pool) && is_finite_limit_value(exp, pool)
        }
        _ => true,
    }
}

/// The algebra of limits, applied to sums and products that mention a
/// special-function head.
///
/// `∫exp(−x²/2) dx` is returned as `1.2533…·erf(0.7071…·x)`, a **product**, so
/// the table in [`try_special_basis_limit`] never sees it: the top node is a
/// `Mul`, and every general route below fails on it (`x ↦ 1/t` hands
/// `erf(0.7071/t)` to a Taylor expansion with no rule for `erf`). The limit of
/// a product whose factors all have finite limits is the product of those
/// limits — elementary, and the one step needed to make the emitted
/// antiderivatives usable under the fundamental theorem.
///
/// Two restrictions keep this from being a general-purpose rule that could
/// change unrelated answers:
///
/// * it runs **only** on expressions mentioning [`SPECIAL_BASIS_HEADS`], which
///   before this commit had no limit rule at all and so can have no behaviour
///   to regress; and
/// * every child limit must be **finite**. `∞ · 0` and `∞ − ∞` are exactly the
///   indeterminate forms this identity does not cover, and a child that came
///   back infinite (or that still mentions `var`, which is `limit`'s way of
///   saying it did not solve the sub-problem) makes the whole rule decline
///   rather than guess.
fn try_special_basis_algebra(
    expr: ExprId,
    var: ExprId,
    point: ExprId,
    direction: LimitDirection,
    pool: &ExprPool,
    ctx: &mut LimitCtx,
    depth: u32,
) -> Result<Option<ExprId>, LimitError> {
    let args = match pool.get(expr) {
        ExprData::Add(args) | ExprData::Mul(args) => args,
        _ => return Ok(None),
    };
    if !mentions_special_basis(expr, pool) {
        return Ok(None);
    }
    let is_sum = matches!(pool.get(expr), ExprData::Add(_));

    let mut parts = Vec::with_capacity(args.len());
    for a in args {
        let Ok(v) = limit_inner(a, var, point, direction, pool, ctx, depth + 1) else {
            return Ok(None);
        };
        if !is_finite_limit_value(v, pool) || depends_on(v, var, pool) {
            return Ok(None);
        }
        parts.push(v);
    }
    let combined = if is_sum {
        pool.add(parts)
    } else {
        pool.mul(parts)
    };
    Ok(Some(fold_known_reals(simplify(combined, pool).value, pool)))
}

/// `lim_{x→−∞} f(x)` computed as `lim_{y→+∞} f(−y)`.
///
/// A one-sided approach flips with the reflection — coming at `−∞` "from the
/// right" (larger `x`) is coming at `+∞` "from the left" (smaller `y`) — but at
/// an infinite point every rule in this engine treats the three directions
/// alike, so the flip is recorded for correctness rather than because anything
/// downstream reads it.
fn reflected_limit(
    expr: ExprId,
    var: ExprId,
    direction: LimitDirection,
    pool: &ExprPool,
    ctx: &mut LimitCtx,
    depth: u32,
) -> Result<ExprId, LimitError> {
    let y = pool.symbol("__lt_refl", crate::kernel::Domain::Real);
    let mut m = HashMap::new();
    m.insert(var, pool.mul(vec![pool.integer(-1_i32), y]));
    let reflected = simplify(subs(expr, &m, pool), pool).value;
    let flipped = match direction {
        LimitDirection::Plus => LimitDirection::Minus,
        LimitDirection::Minus => LimitDirection::Plus,
        LimitDirection::Bidirectional => LimitDirection::Bidirectional,
    };
    limit_inner(
        reflected,
        y,
        pool.pos_infinity(),
        flipped,
        pool,
        ctx,
        depth + 1,
    )
}

fn neg_infinity(pool: &ExprPool) -> ExprId {
    pool.mul(vec![pool.integer(-1_i32), pool.pos_infinity()])
}

fn is_pos_infinity(e: ExprId, pool: &ExprPool) -> bool {
    matches!(
        pool.get(e),
        ExprData::Symbol {
            name,
            domain: crate::kernel::Domain::Positive,
            ..
        } if name == POS_INFINITY_SYMBOL
    ) || matches!(
        pool.get(e),
        ExprData::Symbol {
            name,
            domain: crate::kernel::Domain::Real,
            ..
        } if name == POS_INFINITY_SYMBOL
    )
}

fn is_neg_infinity(e: ExprId, pool: &ExprPool) -> bool {
    let ExprData::Mul(args) = pool.get(e) else {
        return false;
    };
    if args.len() != 2 {
        return false;
    }
    let (a, b) = (args[0], args[1]);
    let m_one = pool.integer(-1_i32);
    (a == m_one && is_pos_infinity(b, pool)) || (b == m_one && is_pos_infinity(a, pool))
}

fn depends_on(expr: ExprId, var: ExprId, pool: &ExprPool) -> bool {
    // Shared memoised walker: linear on DAG-shared inputs, and it descends into
    // `Piecewise`/`Predicate`/`RootSum`/`BigO`/quantifiers (bound variables shadow).
    crate::kernel::subs::mentions_var(expr, var, pool)
}

fn try_direct_substitution(
    expr: ExprId,
    var: ExprId,
    point: ExprId,
    pool: &ExprPool,
) -> Option<ExprId> {
    if quotient_is_zero_over_zero(expr, var, point, pool) {
        return None;
    }
    let mut m = HashMap::new();
    m.insert(var, point);
    let raw = subs(expr, &m, pool);
    if is_zero_times_pole_indeterminate(raw, pool) {
        return None;
    }
    // A pole in the substituted form is not removed by `simplify` folding it
    // away: `(e^{-1/u} − e^{-2/u})^u` at `u = 0` is `(e^{-1·0⁻¹} − …)⁰`, which
    // the power rule `a⁰ = 1` turned into a confident `1` for
    // `lim_{t→∞} (e^{-t} − e^{-2t})^{1/t}` (true `e^{-1}`).
    if substitution_is_singular(raw, pool) || has_unusable_node(raw, pool) {
        return None;
    }
    let sub = fold_known_reals(simplify(raw, pool).value, pool);
    let dep = depends_on(sub, var, pool);
    let sing = substitution_is_singular(sub, pool);
    // `tan(π/2)` is not a value: it is a `Func` node the `f64` interpreter
    // evaluates to the tangent of the nearest double (`1.6e16`), so
    // `is_usable_limit_value` waves it through. `lim_{x→π/2⁻} atan(2·tan x)`
    // came back as `atan(2·tan(π/2))`. See `try_trig_pole_limit`.
    let pole = super::trig_pole::contains_trig_pole(sub, pool);
    if dep || sing || pole || !is_usable_limit_value(sub, pool) {
        None
    } else {
        Some(sub)
    }
}

/// Which logarithmic-singularity family a head belongs to, for
/// [`try_log_singular_regrouping`]: the head, and the point its (possibly
/// rewritten) argument must tend to.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum LogSingularFamily {
    /// `Ei(w) = γ + log|w| + A(w)`, `A` entire with `A(0) = 0` (DLMF 6.6.1);
    /// `li(w) = Ei(log w)` joins it through its argument `log w`.
    Ei,
    /// `Ci(w) = γ + log w + Σ (−w²)ⁿ/(2n·(2n)!)` (DLMF 6.6.6), real for `w > 0`.
    Ci,
    /// `Chi(w) = γ + log w + Σ w²ⁿ/(2n·(2n)!)` (DLMF 6.6.5), real for `w > 0`.
    Chi,
}

/// `lim Σ cᵢ·f(qᵢ·w)` for a logarithmically singular `f` (`Ei`, `li`, `Ci`,
/// `Chi`) whose arguments all run into the singular point together.
///
/// Near the singular point each of these is `γ + log w + A(w)` with `A`
/// continuous and `A(0) = 0`. With `w → 0`, `cᵢ` free of the variable,
/// arguments `wᵢ = qᵢ·w₀` for exact rationals `qᵢ > 0` and `Σ cᵢ = 0`, the `γ`s
/// and the `log w₀`s cancel and what is left is the exact constant
/// `Σ cᵢ·log qᵢ`. `lim_{x→1} k·(Ei(2·log x) − Ei(log x)) = k·log 2`.
///
/// Why each condition is there:
///
/// * `qᵢ > 0`: then `qᵢ·w₀` and `w₀` have the same argument, so whichever
///   branch convention a complex `w₀` puts them on (`Ei(iy) = γ + log y + iπ/2
///   + …`) it is the same one and cancels. A negative `qᵢ` puts them on
///   opposite sides (`Ei(iy) − Ei(−iy) → iπ`) and is accepted only for `Ei`
///   with `w₀` real by construction, where `log|qᵢ·w₀| − log|w₀| = log|qᵢ|`.
/// * `Σ cᵢ = 0` exactly: otherwise `(Σ cᵢ)·log w₀` diverges and this rule says
///   nothing about how.
/// * `Ci`, `Chi`: real only for a positive argument, so the rule also needs
///   `w₀ > 0` on the approach, read off the sign of its leading Taylor term.
/// * `li(wᵢ)` with `wᵢ → 1` is `Ei(log wᵢ)` and joins the `Ei` group through
///   its argument `log wᵢ` — still needing an exact rational ratio.
///
/// The remaining summands are handed back to [`limit_inner`]; anything that
/// does not fit — a ratio that does not simplify to a rational, an unknown
/// sign, a rest whose limit fails — declines.
fn try_log_singular_regrouping(
    expr: ExprId,
    var: ExprId,
    point: ExprId,
    direction: LimitDirection,
    pool: &ExprPool,
    ctx: &mut LimitCtx,
    depth: u32,
) -> Result<Option<ExprId>, LimitError> {
    if !matches!(pool.get(expr), ExprData::Add(_) | ExprData::Mul(_)) {
        return Ok(None);
    }
    // Summands `c·t` with `c` free of `var`, distributing constant factors over
    // nested sums: `k·(Ei(2·log x) − Ei(log x))`.
    fn summands(
        e: ExprId,
        c: ExprId,
        var: ExprId,
        pool: &ExprPool,
        out: &mut Vec<(ExprId, ExprId)>,
    ) {
        match pool.get(e) {
            ExprData::Add(xs) => {
                for x in xs {
                    summands(x, c, var, pool, out);
                }
            }
            ExprData::Mul(xs) => {
                let (free, bound): (Vec<ExprId>, Vec<ExprId>) =
                    xs.iter().partition(|&&x| !depends_on(x, var, pool));
                let c2 = if free.is_empty() {
                    c
                } else {
                    let mut f = free;
                    f.push(c);
                    pool.mul(f)
                };
                match bound.as_slice() {
                    [single] if matches!(pool.get(*single), ExprData::Add(_)) => {
                        summands(*single, c2, var, pool, out)
                    }
                    _ => out.push((c2, pool.mul(bound))),
                }
            }
            _ => out.push((c, e)),
        }
    }
    let mut terms = Vec::new();
    summands(expr, pool.integer(1_i32), var, pool, &mut terms);

    let tends_to = |arg: ExprId, target: i64, ctx: &mut LimitCtx| -> Result<bool, LimitError> {
        match limit_inner(arg, var, point, direction, pool, ctx, depth + 1) {
            Ok(v) => Ok(
                matches!(pool.get(simplify(v, pool).value), ExprData::Integer(n) if n.0 == target),
            ),
            Err(LimitError::DepthExceeded) => Err(LimitError::DepthExceeded),
            Err(_) => Ok(false),
        }
    };

    // (family, coefficient, argument tending to 0)
    let mut singular: Vec<(LogSingularFamily, ExprId, ExprId)> = Vec::new();
    let mut rest: Vec<ExprId> = Vec::new();
    for (c, t) in terms {
        let candidate = match pool.get(t) {
            ExprData::Func { name, args } if args.len() == 1 => match name.as_str() {
                "Ei" => Some((LogSingularFamily::Ei, args[0], 0)),
                "Ci" => Some((LogSingularFamily::Ci, args[0], 0)),
                "Chi" => Some((LogSingularFamily::Chi, args[0], 0)),
                "li" => Some((LogSingularFamily::Ei, args[0], 1)),
                _ => None,
            },
            _ => None,
        };
        match candidate {
            Some((family, arg, target)) if tends_to(arg, target, ctx)? => {
                let w = if target == 1 {
                    pool.func("log", vec![arg])
                } else {
                    arg
                };
                singular.push((family, c, w));
            }
            _ => rest.push(pool.mul(vec![c, t])),
        }
    }
    if singular.is_empty() {
        return Ok(None);
    }

    let mut value = Vec::new();
    for family in [
        LogSingularFamily::Ei,
        LogSingularFamily::Ci,
        LogSingularFamily::Chi,
    ] {
        let group: Vec<(ExprId, ExprId)> = singular
            .iter()
            .filter(|(f, _, _)| *f == family)
            .map(|&(_, c, w)| (c, w))
            .collect();
        let Some(&(_, w0)) = group.first() else {
            continue;
        };
        // A parameter that may be 0 can make every argument identically 0
        // (`Ei(2·y·x) − Ei(y·x)` at `y = 0` is undefined everywhere), so
        // the identity is used only when every other symbol in `w₀` is
        // declared positive or nonzero.
        if has_possibly_zero_parameter(w0, var, pool) {
            return Ok(None);
        }
        let coeff_sum = simplify(pool.add(group.iter().map(|&(c, _)| c).collect()), pool).value;
        if !matches!(pool.get(coeff_sum), ExprData::Integer(n) if n.0 == 0) {
            return Ok(None);
        }
        if family != LogSingularFamily::Ei
            && log_singular_argument_sign(w0, var, point, direction, pool, ctx)
                != Some(Sign::Positive)
        {
            return Ok(None);
        }
        for &(c, w) in &group {
            let ratio = simplify(pool.mul(vec![w, pool.pow(w0, pool.integer(-1_i32))]), pool).value;
            let q = match pool.get(ratio) {
                ExprData::Integer(n) if n.0 != 0 => rug::Rational::from(n.0.clone()),
                ExprData::Rational(r) if r.0 != 0 => r.0.clone(),
                _ => return Ok(None),
            };
            // A negative ratio puts `qᵢ·w₀` and `w₀` on opposite sides of 0.
            // On the real line `Ei` takes `log|w|` on both, so the identity
            // still holds with `log|qᵢ|`; off it they are on opposite sides
            // of the cut and it does not. Only a `w₀` that is real by
            // construction — a polynomial with literal coefficients in a real
            // variable — qualifies.
            if q < 0 && !(family == LogSingularFamily::Ei && real_polynomial_in(w0, var, pool)) {
                return Ok(None);
            }
            let q = q.abs();
            // `log q`, written `−log(1/q)` for `q < 1` so the answer reads
            // `log 2` rather than `−log(1/2)`.
            let term = if q < 1 {
                let inv = rug::Rational::from(q.recip_ref());
                pool.mul(vec![
                    pool.integer(-1_i32),
                    c,
                    pool.func("log", vec![crate::orthopoly::rat_node(pool, &inv)]),
                ])
            } else {
                pool.mul(vec![
                    c,
                    pool.func("log", vec![crate::orthopoly::rat_node(pool, &q)]),
                ])
            };
            value.push(term);
        }
    }

    let rest_limit = if rest.is_empty() {
        pool.integer(0_i32)
    } else {
        match limit_inner(pool.add(rest), var, point, direction, pool, ctx, depth + 1) {
            Ok(v) => v,
            Err(LimitError::DepthExceeded) => return Err(LimitError::DepthExceeded),
            Err(_) => return Ok(None),
        }
    };
    if is_pos_infinity(rest_limit, pool) || is_neg_infinity(rest_limit, pool) {
        return Ok(Some(rest_limit));
    }
    if depends_on(rest_limit, var, pool) || !is_finite_limit_value(rest_limit, pool) {
        return Ok(None);
    }
    value.push(rest_limit);
    let v = fold_known_reals(simplify(pool.add(value), pool).value, pool);
    Ok(is_usable_limit_value(v, pool).then_some(v))
}

/// `true` when `w` mentions a symbol other than `var` that is not declared
/// `Positive` or `NonZero` (named constants such as `pi` excepted).
fn has_possibly_zero_parameter(w: ExprId, var: ExprId, pool: &ExprPool) -> bool {
    use crate::kernel::Domain;
    let mut stack = vec![w];
    let mut seen = std::collections::HashSet::new();
    while let Some(n) = stack.pop() {
        if !seen.insert(n) || n == var {
            continue;
        }
        let bad = pool.with(n, |d| match d {
            ExprData::Symbol { name, domain, .. } => {
                !matches!(domain, Domain::Positive | Domain::NonZero)
                    && crate::eval::symbols::constant_value_f64(name).is_none()
            }
            ExprData::Add(xs) | ExprData::Mul(xs) | ExprData::Func { args: xs, .. } => {
                stack.extend_from_slice(xs);
                false
            }
            ExprData::Pow { base, exp } => {
                stack.push(*base);
                stack.push(*exp);
                false
            }
            _ => false,
        });
        if bad {
            return true;
        }
    }
    false
}

/// `true` when `w` is a polynomial in `var` whose coefficients are built from
/// literals, named real constants and parameters declared real (`Real`,
/// `Integer`, `Positive`, `NonNegative`) by `+`, `·` and integer powers, and
/// `var` is declared real — so `w` is real wherever `var` is. A `NonZero` or
/// `Complex` parameter does not qualify: it may be non-real.
fn real_polynomial_in(w: ExprId, var: ExprId, pool: &ExprPool) -> bool {
    use crate::kernel::Domain;
    fn real_domain(d: &Domain) -> bool {
        matches!(
            d,
            Domain::Real | Domain::Integer | Domain::Positive | Domain::NonNegative
        )
    }
    fn real_poly(e: ExprId, var: ExprId, pool: &ExprPool) -> bool {
        if e == var {
            return true;
        }
        match pool.get(e) {
            ExprData::Integer(_) | ExprData::Rational(_) => true,
            ExprData::Float(f) => f.inner.is_finite(),
            ExprData::Symbol { name, domain, .. } => {
                name != POS_INFINITY_SYMBOL
                    && (real_domain(&domain)
                        || crate::eval::symbols::constant_value_f64(&name).is_some())
            }
            ExprData::Add(xs) | ExprData::Mul(xs) => xs.iter().all(|&x| real_poly(x, var, pool)),
            ExprData::Pow { base, exp } => {
                matches!(pool.get(exp), ExprData::Integer(n) if n.0 >= 0)
                    && real_poly(base, var, pool)
            }
            _ => false,
        }
    }
    matches!(pool.get(var), ExprData::Symbol { domain, .. } if real_domain(&domain))
        && real_poly(w, var, pool)
}

/// The sign of `w` on the approach to `point`, read off the leading term of its
/// Taylor expansion there; `None` when that term's sign is not a decided
/// number or the approach is two-sided across an odd power.
fn log_singular_argument_sign(
    w: ExprId,
    var: ExprId,
    point: ExprId,
    direction: LimitDirection,
    pool: &ExprPool,
    ctx: &mut LimitCtx,
) -> Option<Sign> {
    let exp = local_expansion_with(w, var, point, 6, pool, ctx).ok()?;
    let mut idx = 0usize;
    while idx < exp.coeffs.len() && is_zero_like(exp.coeffs[idx], pool) {
        if has_untamed_pole(exp.coeffs[idx], pool)
            || has_cancelled_singularity(exp.coeffs[idx], pool)
        {
            return None;
        }
        idx += 1;
    }
    let lead = *exp.coeffs.get(idx)?;
    let c = match constant_f64(lead, pool) {
        Some(c) => c,
        // A symbolic leading coefficient (`w·x` with `w > 0`): its declared sign.
        None => match coefficient_sign(simplify(lead, pool).value, pool)? {
            Sign::Positive => 1.0,
            Sign::Negative => -1.0,
            Sign::Zero => return None,
        },
    };
    if c == 0.0 {
        return None;
    }
    let power = exp.valuation + idx as i32;
    let side: f64 = if power % 2 == 0 {
        1.0
    } else {
        match direction {
            LimitDirection::Plus => 1.0,
            LimitDirection::Minus => -1.0,
            LimitDirection::Bidirectional => return None,
        }
    };
    Some(if c * side > 0.0 {
        Sign::Positive
    } else {
        Sign::Negative
    })
}

/// The limit at a point where substitution lands on a pole of `tan`, `cot`,
/// `sec` or `csc` *inside* a function that tames it — `atan(2·tan x)` at
/// `π/2`, the shape every `tan(x/2)` (Weierstrass) antiderivative has.
///
/// One-sided limits are computed by [`super::trig_pole::one_sided_value`]; a
/// two-sided limit is returned only when both sides exist and agree
/// structurally. Anything else — a divergent side, an indeterminate form —
/// declines and the remaining rules get their turn.
fn try_trig_pole_limit(
    expr: ExprId,
    var: ExprId,
    point: ExprId,
    direction: LimitDirection,
    pool: &ExprPool,
) -> Option<ExprId> {
    use super::trig_pole::{contains_trig_pole, one_sided_value, Side};
    if depends_on(point, var, pool) || is_pos_infinity(point, pool) || is_neg_infinity(point, pool)
    {
        return None;
    }
    let mut m = HashMap::new();
    m.insert(var, point);
    if !contains_trig_pole(subs(expr, &m, pool), pool) {
        return None;
    }
    let side = |s| one_sided_value(expr, var, point, s, pool);
    match direction {
        LimitDirection::Minus => side(Side::Below),
        LimitDirection::Plus => side(Side::Above),
        LimitDirection::Bidirectional => {
            let (below, above) = (side(Side::Below)?, side(Side::Above)?);
            (below == above).then_some(below)
        }
    }
}

/// True when `value` is something a caller can actually use as the answer.
///
/// [`substitution_is_singular`] is a *syntactic* pole test: it fires on
/// `Pow(0, −n)` and nothing else. Any pole reached through a function head
/// slips past it, because `sqrt(0)`, `cbrt(0)`, `abs(0)`, `log(0)`, `acos(1)`
/// and `Ei(0)` are all `Func` nodes that no rule folds to a literal. So
/// `lim_{x→0} 1/√x` was answered `sqrt(0)^-1` — `Ok`, reported as success, and
/// `E-EVAL-009` the instant anyone evaluates it — while the structurally
/// identical `lim_{x→0} 1/x` was correctly refused for want of a direction.
/// An audit of 200 limits found 29 results in that shape (`abs(0)^-1`,
/// `sqrt(0)·log(0)` = `NaN`, `log(sqrt(0))` = `−∞`, `gamma(0)`, `Ei(0)`, …).
///
/// The test is semantic and therefore catches the class rather than the
/// instances: hand the value to the interpreter and require a finite real.
///
/// Three things deliberately pass:
///
/// * anything mentioning a free parameter — `lim_{x→2} a·x = 2a` is a fine
///   answer and there is nothing to evaluate;
/// * `±∞` itself, which is the engine's canonical, *established* divergence
///   and a different claim from an accidental `Pow(0,−1)`;
/// * a value that evaluates to a finite number by any route, including
///   `gamma(0)^-1 = 0`, which is both unlovely and correct.
///
/// A value the interpreter cannot evaluate at all (`cbrt(0)^-1` — `cbrt` has
/// no interpreter entry) fails. That is the conservative direction: the
/// library cannot claim a constant as its answer when it cannot turn that
/// constant into a number.
fn is_usable_limit_value(value: ExprId, pool: &ExprPool) -> bool {
    // The syntactic half, kept because it is the only one that can see through
    // a free parameter: `k·0⁻¹` is unusable however unknown `k` is, and the
    // numeric test below cannot evaluate it to find out.
    if contains_zero_to_negative_power(value, pool)
        || has_unusable_node(value, pool)
        || super::singular_points::undecided_zero_power(value, pool).is_some()
    {
        return false;
    }
    if is_pos_infinity(value, pool) || is_neg_infinity(value, pool) {
        return true;
    }
    if !is_closed_arithmetic(value, pool) {
        return true;
    }
    constant_f64(value, pool).is_some()
}

/// True when `expr` is built only from literals and the arithmetic and
/// function heads the check knows how to judge.
///
/// The gate on [`is_usable_limit_value`]'s numeric test, and the reason it can
/// only ever *withhold* a verdict. A symbol makes the expression unevaluable
/// for a reason that has nothing to do with whether it is a value —
/// `lim_{x→2} a·x = 2a` is a fine answer. So does a node kind this module does
/// not model: a [`ExprData::RootSum`] antiderivative is what
/// Lazard–Rioboo–Trager hands back for `∫dx/(x⁴+1)`, `limit` returns it
/// unchanged, and it is
/// [`crate::integrate::engine`]'s "still depends on the variable" guard's job
/// to reject it — with its own, much better, message.
fn is_closed_arithmetic(expr: ExprId, pool: &ExprPool) -> bool {
    match pool.get(expr) {
        ExprData::Integer(_) | ExprData::Rational(_) | ExprData::Float(_) => true,
        ExprData::Symbol { .. } => false,
        ExprData::Add(xs) | ExprData::Mul(xs) | ExprData::Func { args: xs, .. } => {
            xs.iter().all(|&x| is_closed_arithmetic(x, pool))
        }
        ExprData::Pow { base, exp } => {
            is_closed_arithmetic(base, pool) && is_closed_arithmetic(exp, pool)
        }
        _ => false,
    }
}

/// True when ``expr`` is a product quotient `n/d` with `n,d → 0` at substitution (classic `0/0`).
fn quotient_is_zero_over_zero(expr: ExprId, var: ExprId, point: ExprId, pool: &ExprPool) -> bool {
    let (n, d) = numerator_denominator(expr, pool);
    if d == pool.integer(1_i32) {
        return false;
    }
    let n0 = substitute_fully(n, var, point, pool);
    let d0 = substitute_fully(d, var, point, pool);
    is_zero_like(n0, pool) && is_zero_like(d0, pool)
}

/// `0 · (pole at 0)` style indeterminate — must not simplify to misleading `0`.
fn is_zero_times_pole_indeterminate(expr: ExprId, pool: &ExprPool) -> bool {
    let factors: Vec<ExprId> = if matches!(pool.get(expr), ExprData::Mul(_)) {
        flatten_mul(expr, pool)
    } else {
        vec![expr]
    };
    let mut any_zero_factor = false;
    let mut any_pole = false;
    for f in factors {
        if substitution_is_singular(f, pool) {
            any_pole = true;
        }
        if matches!(pool.get(f), ExprData::Integer(z) if z.0 == 0) {
            any_zero_factor = true;
        }
        if let ExprData::Func { name, args } = pool.get(f) {
            if args.len() == 1
                && matches!(name.as_str(), "sin" | "sinh" | "tan")
                && matches!(pool.get(args[0]), ExprData::Integer(z) if z.0 == 0)
            {
                any_zero_factor = true;
            }
        }
    }
    any_zero_factor && any_pole
}

/// `true` after substitution if some sub-expression is ``0^{-n}`` (possibly nested via ``(0^{-1})^e``).
fn substitution_is_singular(expr: ExprId, pool: &ExprPool) -> bool {
    match pool.get(expr) {
        ExprData::Pow { base, exp } => {
            if let ExprData::Integer(nn) = pool.get(exp) {
                if nn.0 < 0 {
                    let b = simplify(base, pool).value;
                    if matches!(pool.get(b), ExprData::Integer(z) if z.0 == 0) {
                        return true;
                    }
                }
            }
            substitution_is_singular(base, pool) || substitution_is_singular(exp, pool)
        }
        ExprData::Add(xs) | ExprData::Mul(xs) => {
            xs.iter().any(|a| substitution_is_singular(*a, pool))
        }
        ExprData::Func { args, .. } => args.iter().any(|a| substitution_is_singular(*a, pool)),
        _ => false,
    }
}

fn try_lhopital(
    expr: ExprId,
    var: ExprId,
    point: ExprId,
    direction: LimitDirection,
    pool: &ExprPool,
    ctx: &mut LimitCtx,
    depth: u32,
) -> Result<Option<ExprId>, LimitError> {
    let (nume, deno) = numerator_denominator(expr, pool);
    if simplify(nume, pool).value == simplify(deno, pool).value {
        return Ok(None);
    }
    // No quotient, no L'Hôpital — and the sub-limit below would be the
    // problem itself.
    if deno == pool.integer(1_i32) || nume == expr || deno == expr {
        return Ok(None);
    }
    for part in [deno, nume] {
        if !tends_to_zero(part, var, point, direction, pool, ctx, depth)? {
            return Ok(None);
        }
    }

    // A failed sub-problem means "this rule does not apply", as for every
    // other rule here (see [`LimitCtx::conclude`]): the cascade's later rules
    // still get their turn. Two failures are conclusions rather than
    // non-applicability and still propagate — running out of room
    // (`DepthExceeded`, or any failure once the budget / work ceiling has
    // tripped), and `NeedsOneSided`: L'Hôpital holds for one-sided limits,
    // infinite ones included, so when `f'/g'` tends to different infinities
    // from the two sides so does `f/g`.
    let (Ok(dn), Ok(dd)) = (diff(nume, var, pool), diff(deno, var, pool)) else {
        return Ok(None);
    };
    let (dn, dd) = (dn.value, dd.value);
    if dn == nume && dd == deno {
        return Ok(None);
    }
    let quot = rational_quotient(dn, dd, pool);
    match limit_inner(quot, var, point, direction, pool, ctx, depth + 1) {
        Ok(v) => Ok(Some(v)),
        Err(e @ (LimitError::DepthExceeded | LimitError::NeedsOneSided)) => Err(e),
        Err(e) if ctx.budget_reported_or_work_exhausted(pool) => Err(e),
        Err(_) => Ok(None),
    }
}

/// `true` when `expr → 0` as `var → point`, as L'Hôpital needs of both parts.
///
/// Plain substitution decides it when the substituted form is a value. When
/// it is not — `log 0`, `0⁻¹` — `simplify` can still fold it to `0`:
/// `log(2t) − log t` at `t = 0` is `log 0 − log 0`, which cancels as `a − a`.
/// L'Hôpital then read `(log(2t) − log t)/t` as `0/0`, differentiated the
/// numerator to `1/t − 1/t = 0` and answered `lim_{t→0⁺} = 0` — and, through
/// `x ↦ 1/t`, `lim_{x→∞} x·(log(2/x) − log(1/x)) = 0` — where the numerator
/// tends to `log 2` and the true limit is `+∞`. Such a part is decided by its
/// own limit instead (`t·log t → 0` still qualifies).
fn tends_to_zero(
    expr: ExprId,
    var: ExprId,
    point: ExprId,
    direction: LimitDirection,
    pool: &ExprPool,
    ctx: &mut LimitCtx,
    depth: u32,
) -> Result<bool, LimitError> {
    let mut m = HashMap::new();
    m.insert(var, point);
    let raw = subs(expr, &m, pool);
    if !(substitution_is_singular(raw, pool) || has_unusable_node(raw, pool)) {
        return Ok(is_zero_like(
            fold_known_reals(simplify(raw, pool).value, pool),
            pool,
        ));
    }
    match limit_inner(expr, var, point, direction, pool, ctx, depth + 1) {
        Ok(l) => Ok(is_zero_like(l, pool)),
        Err(LimitError::DepthExceeded) => Err(LimitError::DepthExceeded),
        Err(_) => Ok(false),
    }
}

fn substitute_fully(expr: ExprId, var: ExprId, point: ExprId, pool: &ExprPool) -> ExprId {
    let mut m = HashMap::new();
    m.insert(var, point);
    let s = simplify(subs(expr, &m, pool), pool).value;
    fold_known_reals(s, pool)
}

fn rational_quotient(n: ExprId, d: ExprId, pool: &ExprPool) -> ExprId {
    simplify(pool.mul(vec![n, pool.pow(d, pool.integer(-1_i32))]), pool).value
}

fn is_zero_like(e: ExprId, pool: &ExprPool) -> bool {
    let e = simplify(e, pool).value;
    if matches!(pool.get(e), ExprData::Integer(n) if n.0 == 0) {
        return true;
    }
    if let ExprData::Rational(r) = pool.get(e) {
        if r.0 == 0 {
            return true;
        }
    }
    if let ExprData::Func { name, args } = pool.get(e) {
        if args.len() == 1 && matches!(name.as_str(), "sin" | "tan" | "sinh") {
            return is_zero_like(args[0], pool);
        }
    }
    false
}

fn is_one_like(e: ExprId, pool: &ExprPool) -> bool {
    let e = simplify(e, pool).value;
    if matches!(pool.get(e), ExprData::Integer(n) if n.0 == 1) {
        return true;
    }
    if let ExprData::Rational(r) = pool.get(e) {
        return r.0 == 1;
    }
    false
}

/// Constant-fold `sin`, `cos`, `exp`, … after limits (`sin(0) → 0`, `cos(0) → 1`).
fn fold_known_reals(expr: ExprId, pool: &ExprPool) -> ExprId {
    let e = simplify(expr, pool).value;
    match pool.get(e) {
        ExprData::Add(xs) => {
            let ys: Vec<ExprId> = xs.iter().map(|x| fold_known_reals(*x, pool)).collect();
            simplify(pool.add(ys), pool).value
        }
        ExprData::Mul(xs) => {
            let ys: Vec<ExprId> = xs.iter().map(|x| fold_known_reals(*x, pool)).collect();
            simplify(pool.mul(ys), pool).value
        }
        ExprData::Pow { base, exp } => {
            let b = fold_known_reals(base, pool);
            let xp = fold_known_reals(exp, pool);
            // `1^∞` / `1^(singular)` must not collapse to 1 — that silently
            // turns `(1+x)^(1/x)|_{x=0}` into 1 before the indeterminate-power
            // rewrite can recover `e`.
            if is_one_like(b, pool) {
                if substitution_is_singular(xp, pool)
                    || is_pos_infinity(xp, pool)
                    || is_neg_infinity(xp, pool)
                {
                    return simplify(pool.pow(b, xp), pool).value;
                }
                return pool.integer(1_i32);
            }
            simplify(pool.pow(b, xp), pool).value
        }
        ExprData::Func { name, args } if args.len() == 1 => {
            let inner = fold_known_reals(args[0], pool);
            if is_zero_like(inner, pool) {
                match name.as_str() {
                    "sin" | "tan" | "sinh" => return pool.integer(0_i32),
                    "cos" | "cosh" => return pool.integer(1_i32),
                    "exp" => return pool.integer(1_i32),
                    _ => {}
                }
            }
            simplify(pool.func(name, vec![inner]), pool).value
        }
        ExprData::Func { name, args } => {
            let ys: Vec<ExprId> = args.iter().map(|x| fold_known_reals(*x, pool)).collect();
            simplify(pool.func(name, ys), pool).value
        }
        _ => e,
    }
}

fn flatten_mul(expr: ExprId, pool: &ExprPool) -> Vec<ExprId> {
    match pool.get(expr) {
        ExprData::Mul(xs) => xs.iter().flat_map(|a| flatten_mul(*a, pool)).collect(),
        _ => vec![expr],
    }
}

fn numerator_denominator(expr: ExprId, pool: &ExprPool) -> (ExprId, ExprId) {
    let fac = flatten_mul(expr, pool);
    let mut nums = Vec::new();
    let mut dens = Vec::new();
    for f in fac {
        match pool.get(f) {
            ExprData::Pow { base, exp } => {
                if let ExprData::Integer(n) = pool.get(exp) {
                    let nn = &n.0;
                    if *nn == 0 {
                        nums.push(pool.integer(1_i32));
                    } else if *nn > 0 {
                        nums.push(f);
                    } else {
                        let m = nn
                            .clone()
                            .abs()
                            .to_u64()
                            .and_then(|u| u32::try_from(u).ok())
                            .map(|mag| pool.pow(base, pool.integer(mag as i64)));
                        if let Some(p) = m {
                            dens.push(p);
                        } else {
                            nums.push(f);
                        }
                    }
                } else {
                    nums.push(f);
                }
            }
            _ => nums.push(f),
        }
    }
    let n = if nums.is_empty() {
        pool.integer(1_i32)
    } else if nums.len() == 1 {
        nums[0]
    } else {
        pool.mul(nums)
    };
    let d = if dens.is_empty() {
        pool.integer(1_i32)
    } else if dens.len() == 1 {
        dens[0]
    } else {
        pool.mul(dens)
    };
    (n, d)
}

fn try_expansion_limit(
    expr: ExprId,
    var: ExprId,
    point: ExprId,
    direction: LimitDirection,
    pool: &ExprPool,
    ctx: &mut LimitCtx,
    order: u32,
) -> Result<Option<ExprId>, LimitError> {
    if has_essential_singularity(expr, var, point, pool) {
        return Ok(None);
    }
    let exp = match local_expansion_with(expr, var, point, order, pool, ctx) {
        Ok(e) => e,
        Err(_) => {
            ctx.checkpoint(pool)?;
            return Ok(None);
        }
    };
    let r = expansion_to_limit(exp, var, pool, ctx, direction)?;
    if r.is_none() {
        // The expansion resolved nothing. If that is because the coefficient
        // loop hit the work ceiling (or a budget) part-way, say so rather than
        // letting the caller report `Unsupported`.
        ctx.checkpoint(pool)?;
    }
    Ok(r)
}

/// True when `expr` has an **essential** singularity at `point`: an unbounded
/// transcendental head applied to something that blows up there.
///
/// A Taylor expansion is a statement about a function that is analytic at the
/// point, and `e^{1/s}` is not analytic at `s = 0` in the strongest possible
/// sense — every derivative is an `0^{-n}` form, `simplify` folds each of them
/// to `0`, and [`local_expansion`] duly reports a series that is identically
/// zero. `lim_{s→0⁺} s·e^{1/s}` then came out as `0` (from a positive
/// valuation), confidently and silently, against a true value of `+∞`.
///
/// The test is deliberately restricted to *unbounded* heads. `x·sin(1/x)` has
/// the same shape and the same all-zero expansion, and there the answer `0` is
/// correct — `sin` is bounded, so the `0` factor really does win. The
/// difference is not visible in the expansion; it is a property of the head,
/// so it is read off the head.
fn has_essential_singularity(expr: ExprId, var: ExprId, point: ExprId, pool: &ExprPool) -> bool {
    /// Heads that outgrow every power near an infinite argument.
    ///
    /// Two kinds of head are deliberately absent. A *bounded* one (`sin`,
    /// `cos`, `tanh`, `erf`, `atan`) cannot turn a vanishing factor into a
    /// divergence. Neither can `log`, which is unbounded but slower than every
    /// power: `lim_{s→0⁺} s·log(1/s) = 0`, and the expansion route gets that
    /// right. Only a head that beats `s⁻¹` can make a `0·∞` come out
    /// divergent, which is the case the expansion cannot see.
    const OUTGROWS_EVERY_POWER: [&str; 3] = ["exp", "gamma", "Ei"];

    match pool.get(expr) {
        ExprData::Func { name, args } => {
            if OUTGROWS_EVERY_POWER.contains(&name.as_str())
                && args.iter().any(|&a| {
                    let mut m = HashMap::with_capacity(1);
                    m.insert(var, point);
                    substitution_is_singular(subs(a, &m, pool), pool)
                })
            {
                return true;
            }
            args.iter()
                .any(|&a| has_essential_singularity(a, var, point, pool))
        }
        ExprData::Add(xs) | ExprData::Mul(xs) => xs
            .iter()
            .any(|&x| has_essential_singularity(x, var, point, pool)),
        ExprData::Pow { base, exp } => {
            // `a^{g}` with a singular exponent is `exp(g·log a)` in disguise:
            // `2^{1/t}` at `t = 0` is as essential as `e^{1/t}`.
            let singular_exponent = depends_on(exp, var, pool) && {
                let mut m = HashMap::with_capacity(1);
                m.insert(var, point);
                substitution_is_singular(subs(exp, &m, pool), pool)
            };
            singular_exponent
                || has_essential_singularity(base, var, point, pool)
                || has_essential_singularity(exp, var, point, pool)
        }
        _ => false,
    }
}

fn expansion_to_limit(
    exp: LocalExpansion,
    var: ExprId,
    pool: &ExprPool,
    ctx: &mut LimitCtx,
    direction: LimitDirection,
) -> Result<Option<ExprId>, LimitError> {
    let LocalExpansion {
        valuation,
        coeffs,
        h_expr: _,
    } = exp;

    let mut idx = 0usize;
    while idx < coeffs.len() && is_zero_like(coeffs[idx], pool) {
        // A coefficient that is "zero" only because `simplify` folded
        // `0·(pole)` to `0` is not zero: `t·(√(1/t) − 1/t)` at `t = 0` has
        // the constant term `0·(√(0⁻¹) − 0⁻¹)`, and skipping it as zero made
        // `lim_{x→∞} (√x − x)/x` come back `0` (true −1), and with it
        // `(x − log x)/x`. Only a pole inside a bounded or slower-than-every-
        // power head (`x·sin(1/x)`, `s·log(1/s)`) is genuinely beaten by the
        // vanishing factor.
        //
        // The same goes for a head at one of its singular points that the
        // fold *cancelled*: `Ei(2·log x) − Ei(log x)` at `x = 1` has the
        // constant term `Ei(2·log 1) − Ei(log 1)`, "zero" as `a − a`, and
        // skipping it made `lim_{x→1}` come back `0` (true `log 2`).
        if has_untamed_pole(coeffs[idx], pool) || has_cancelled_singularity(coeffs[idx], pool) {
            return Ok(None);
        }
        idx += 1;
    }
    if idx >= coeffs.len() {
        // Truncation hit all zeros — indeterminate within this order.
        return Ok(None);
    }
    let power = valuation + idx as i32;
    let coeff = coeffs[idx];

    if power > 0 {
        return Ok(Some(pool.integer(0_i32)));
    }
    if power == 0 {
        // The expansion "converged" on a coefficient that is not a value.
        // `local_expansion` differentiates without re-simplifying, so for
        // `x^{-1/2}` at `0` it produces the constant term `sqrt(0)^-1` and
        // reports valuation 0 — a confident `Ok` carrying `inf`. Declining
        // lets the Puiseux route below have it, which is where a fractional
        // valuation belongs.
        if !is_usable_limit_value(coeff, pool) {
            return Ok(None);
        }
        return Ok(Some(coeff));
    }

    // Polar — power < 0. Which infinity it is is decided entirely by the sign
    // of the leading coefficient, so an unknown sign is an unknown answer.
    //
    // This used to be `structural_sign(coeff).unwrap_or(1)`, i.e. "when in
    // doubt, `+∞`". The doubt is not rare and the guess is not harmless:
    // `structural_sign` gives up on any symbol, so `lim_{x→∞} k·x` and
    // `lim_{x→∞} −k·x` both came back `+∞` for a free `k`, one of which is
    // wrong for every `k` of the wrong sign, with no diagnostic and no
    // downstream guard — `numeric_evidence_contradicts` declines to sample an
    // expression with a free parameter in it. Refusing instead, and naming the
    // parameter, is the whole of this rule's contract with the caller.
    let pole_order = (-power) as u32;
    let sgn_c = match coefficient_sign(coeff, pool) {
        Some(Sign::Positive) => 1_i8,
        Some(Sign::Negative) => -1_i8,
        // A leading coefficient that is *zero* contradicts its own selection
        // above (`is_zero_like` skipped the zeros), so it can only mean the
        // coefficient is zero for a reason the structural test cannot see — an
        // assumption pinning a parameter to 0. There is no pole of this order.
        Some(Sign::Zero) | None => {
            note_missing_assumption(coeff, var, pool, ctx);
            return Err(LimitError::Unsupported);
        }
    };
    if pole_order % 2 == 0 {
        return Ok(Some(signed_infinity(pool, sgn_c)));
    }
    let Some(hdir) = sign_from_h(direction, power) else {
        return Err(LimitError::NeedsOneSided);
    };
    Ok(Some(signed_infinity(pool, sgn_c * hdir)))
}

/// For odd pole: sign of `h^power` with `power < 0` as `h → 0` from one side.
fn sign_from_h(direction: LimitDirection, power: i32) -> Option<i8> {
    if power >= 0 {
        return Some(1);
    }
    let odd = (-power) % 2 != 0;
    if !odd {
        return Some(1);
    }
    match direction {
        LimitDirection::Plus => Some(1),
        LimitDirection::Minus => Some(-1),
        LimitDirection::Bidirectional => None,
    }
}

fn signed_infinity(pool: &ExprPool, sign: i8) -> ExprId {
    if sign < 0 {
        neg_infinity(pool)
    } else {
        pool.pos_infinity()
    }
}

#[cfg(test)]
mod lcm_small_tests {
    use super::lcm_small;

    #[test]
    fn lcm_small_does_not_wrap() {
        assert_eq!(lcm_small(2, 3), Some(6));
        assert_eq!(lcm_small(4, 6), Some(12));
        assert_eq!(lcm_small(5, 3), None); // 15 > 12
        assert_eq!(lcm_small(1, 0), None);
        // 2 · (2^31 + 1) = 2^32 + 2: wrapped to 2 before.
        assert_eq!(lcm_small(2, 2_147_483_649), None);
        assert_eq!(lcm_small(1, 2_147_483_649), None);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::Domain;

    /// A failed L'Hôpital sub-limit means "this rule does not apply", so the
    /// cascade's later rules still run. `(x + x²·sin(1/x))/x` at `0` is `0/0`,
    /// and `f'/g' = 1 + 2x·sin(1/x) − cos(1/x)` has no limit: the rule must
    /// decline (`Ok(None)`), where it used to abort the whole limit with that
    /// sub-limit's `Unsupported`.
    #[test]
    fn lhopital_declines_when_its_sub_limit_fails() {
        let pool = ExprPool::new();
        let x = pool.symbol("x", Domain::Real);
        let wiggle = pool.mul(vec![
            pool.pow(x, pool.integer(2)),
            pool.func("sin", vec![pool.pow(x, pool.integer(-1))]),
        ]);
        let expr = pool.mul(vec![
            pool.add(vec![x, wiggle]),
            pool.pow(x, pool.integer(-1)),
        ]);
        let r = try_lhopital(
            expr,
            x,
            pool.integer(0),
            LimitDirection::Plus,
            &pool,
            &mut LimitCtx::for_limit(&pool, MAX_LIMIT_POOL_GROWTH),
            0,
        );
        assert!(matches!(r, Ok(None)), "{r:?}");
    }

    /// report10-21 N12: `(σ·√0)⁻¹` is not a value however `σ` is chosen, and
    /// the numeric half of the usability check cannot see it (it has `σ` in
    /// it). Neither can `log(σ·0)`. A nonzero product is still fine.
    #[test]
    fn a_zero_inside_a_product_is_not_a_value() {
        let p = ExprPool::new();
        let s = p.symbol("sigma", Domain::Positive);
        let sqrt0 = p.func("sqrt".to_string(), vec![p.integer(0)]);
        let bad = p.pow(p.mul(vec![s, sqrt0]), p.integer(-1));
        assert!(has_unusable_node(bad, &p));
        assert!(!is_usable_limit_value(
            p.func("erf".to_string(), vec![bad]),
            &p
        ));
        let bad_log = p.func("log".to_string(), vec![p.mul(vec![s, p.integer(0)])]);
        assert!(has_unusable_node(bad_log, &p));
        let fine = p.pow(p.mul(vec![s, p.integer(2)]), p.integer(-1));
        assert!(!has_unusable_node(fine, &p));
        assert!(is_usable_limit_value(fine, &p));
    }

    /// A singular node that cancels is not a value. Each of these substituted
    /// to `f(a) − f(a)` at a singular point `a` of `f` and came back as `0`.
    /// The true limits are `k·log 2`, `+∞`, `−∞` and divergent: the first is
    /// now computed exactly, and none may be `0`.
    #[test]
    fn a_cancelled_singular_node_is_not_a_limit() {
        let p = ExprPool::new();
        let x = p.symbol("x", Domain::Real);
        let k = p.symbol("k", Domain::Real);
        let f = |n: &str, a: ExprId| p.func(n.to_string(), vec![a]);
        let two = |e: ExprId| p.mul(vec![p.integer(2), e]);
        let diff = |a: ExprId, b: ExprId| p.add(vec![a, p.mul(vec![p.integer(-1), b])]);
        let logx = f("log", x);
        let cases: Vec<(&str, ExprId, ExprId, LimitDirection)> = vec![
            (
                "k*(Ei(2 log x) - Ei(log x)) @1",
                p.mul(vec![k, diff(f("Ei", two(logx)), f("Ei", logx))]),
                p.integer(1),
                LimitDirection::Bidirectional,
            ),
            (
                "digamma(2x) - digamma(x) @0+",
                diff(f("digamma", two(x)), f("digamma", x)),
                p.integer(0),
                LimitDirection::Plus,
            ),
            (
                "gamma(2x) - gamma(x) @0+",
                diff(f("gamma", two(x)), f("gamma", x)),
                p.integer(0),
                LimitDirection::Plus,
            ),
            (
                "zeta(x) - zeta(2x-1) @1",
                diff(f("zeta", x), f("zeta", p.add(vec![two(x), p.integer(-1)]))),
                p.integer(1),
                LimitDirection::Bidirectional,
            ),
        ];
        for (label, e, at, dir) in cases {
            let r = limit(e, x, at, dir, &p);
            if let Ok(v) = &r {
                assert_ne!(
                    *v,
                    p.integer(0),
                    "{label}: a cancelled singular node returned 0"
                );
            }
        }
        // The constructive half: `Σ cᵢ·f(qᵢ·w)` with `Σ cᵢ = 0` is the exact
        // `Σ cᵢ·log qᵢ` (f64 values from mpmath).
        let half = p.rational(1, 2);
        let valued: Vec<(&str, ExprId, ExprId, LimitDirection, f64)> = vec![
            (
                "Ei(2 log x) - Ei(log x) @1",
                diff(f("Ei", two(logx)), f("Ei", logx)),
                p.integer(1),
                LimitDirection::Bidirectional,
                std::f64::consts::LN_2,
            ),
            (
                "Ei(2x) - Ei(x) @0",
                diff(f("Ei", two(x)), f("Ei", x)),
                p.integer(0),
                LimitDirection::Bidirectional,
                std::f64::consts::LN_2,
            ),
            (
                "li(x) - Ei(2 log x) @1",
                diff(f("li", x), f("Ei", two(logx))),
                p.integer(1),
                LimitDirection::Bidirectional,
                -std::f64::consts::LN_2,
            ),
            (
                "Ei(-x) - Ei(x) @0, real x",
                diff(f("Ei", p.mul(vec![p.integer(-1), x])), f("Ei", x)),
                p.integer(0),
                LimitDirection::Bidirectional,
                0.0,
            ),
            (
                "Ci(x/2) - Ci(x) + x @0+",
                p.add(vec![diff(f("Ci", p.mul(vec![half, x])), f("Ci", x)), x]),
                p.integer(0),
                LimitDirection::Plus,
                -std::f64::consts::LN_2,
            ),
            (
                "Chi(3x) - Chi(x) @0+",
                diff(f("Chi", p.mul(vec![p.integer(3), x])), f("Chi", x)),
                p.integer(0),
                LimitDirection::Plus,
                1.0986122886681098,
            ),
        ];
        for (label, e, at, dir, want) in valued {
            let v = limit(e, x, at, dir, &p).unwrap_or_else(|err| panic!("{label}: {err:?}"));
            let got = constant_f64(v, &p).unwrap_or_else(|| panic!("{label}: {}", p.display(v)));
            assert!((got - want).abs() < 1e-12, "{label}: {got} vs {want}");
        }
        // `k·(Ei(2·log x) − Ei(log x))` is exactly `k·log 2`.
        let v = limit(
            p.mul(vec![k, diff(f("Ei", two(logx)), f("Ei", logx))]),
            x,
            p.integer(1),
            LimitDirection::Bidirectional,
            &p,
        )
        .unwrap();
        let mut at_k = HashMap::new();
        at_k.insert(k, p.integer(3));
        let got = constant_f64(subs(v, &at_k, &p), &p);
        assert!(
            got.is_some_and(|g| (g - 3.0 * std::f64::consts::LN_2).abs() < 1e-12),
            "{}",
            p.display(v)
        );
        // Declined, never guessed: a negative ratio off a real polynomial
        // (`Ei(−z) − Ei(z)` for complex `z` is `iπ` off the real line), a
        // non-cancelling sum (diverges), `Ci` from the left (no real value)
        // and two-sided (an odd leading power).
        let neg = |e: ExprId| p.mul(vec![p.integer(-1), e]);
        let z = p.symbol("z", Domain::Complex);
        let mut ctx = LimitCtx::for_limit(&p, MAX_LIMIT_POOL_GROWTH);
        let r = try_log_singular_regrouping(
            diff(f("Ei", neg(z)), f("Ei", z)),
            z,
            p.integer(0),
            LimitDirection::Plus,
            &p,
            &mut ctx,
            0,
        );
        assert!(matches!(r, Ok(None)), "Ei(-z) - Ei(z), complex z: {r:?}");
        for (label, e, dir) in [
            (
                "Ei(2x) - 2 Ei(x)",
                diff(f("Ei", two(x)), two(f("Ei", x))),
                LimitDirection::Plus,
            ),
            (
                "Ci(2x) - Ci(x) @0-",
                diff(f("Ci", two(x)), f("Ci", x)),
                LimitDirection::Minus,
            ),
            (
                "Ci(2x) - Ci(x) @0",
                diff(f("Ci", two(x)), f("Ci", x)),
                LimitDirection::Bidirectional,
            ),
        ] {
            let mut ctx = LimitCtx::for_limit(&p, MAX_LIMIT_POOL_GROWTH);
            let r = try_log_singular_regrouping(e, x, p.integer(0), dir, &p, &mut ctx, 0);
            assert!(matches!(r, Ok(None)), "{label}: {r:?}");
        }

        // The predicate itself, on the substituted forms.
        let log1 = f("log", p.integer(1));
        let raw = diff(f("Ei", two(log1)), f("Ei", log1));
        assert!(has_unusable_node(raw, &p));
        assert!(has_unusable_node(f("digamma", p.integer(0)), &p));
        assert!(has_unusable_node(f("li", p.integer(1)), &p));
        assert!(has_unusable_node(f("Ci", p.integer(-2)), &p));
        assert!(!has_unusable_node(f("li", p.integer(0)), &p));
        assert!(!has_unusable_node(f("Ei", p.integer(-1)), &p));
    }

    /// Review of #652: a free parameter in the argument hid the singular point
    /// (`2·w·0` has no numeric value), so the cancelled form still folded to
    /// `0`. Each of these must now be its true value or a refusal.
    #[test]
    fn a_parameter_does_not_hide_a_singular_point() {
        let p = ExprPool::new();
        let x = p.symbol("x", Domain::Real);
        let w = p.symbol("w", Domain::Positive);
        let y = p.symbol("y", Domain::Real);
        let k = p.symbol("k", Domain::Real);
        let f = |n: &str, a: ExprId| p.func(n.to_string(), vec![a]);
        let m = |a: ExprId, b: ExprId| p.mul(vec![a, b]);
        let two = |e: ExprId| p.mul(vec![p.integer(2), e]);
        let diff = |a: ExprId, b: ExprId| p.add(vec![a, p.mul(vec![p.integer(-1), b])]);
        let (wx, yx) = (m(w, x), m(y, x));
        let ylog = m(y, f("log", x));
        let z0 = p.integer(0);
        let cases: Vec<(&str, ExprId, ExprId, LimitDirection)> = vec![
            (
                "Ei(2wx)-Ei(wx)",
                diff(f("Ei", two(wx)), f("Ei", wx)),
                z0,
                LimitDirection::Plus,
            ),
            (
                "Ei(2yx)-Ei(yx)",
                diff(f("Ei", two(yx)), f("Ei", yx)),
                z0,
                LimitDirection::Plus,
            ),
            (
                "Ci(2wx)-Ci(wx)",
                diff(f("Ci", two(wx)), f("Ci", wx)),
                z0,
                LimitDirection::Plus,
            ),
            (
                "gamma(2yx)-gamma(yx)",
                diff(f("gamma", two(yx)), f("gamma", yx)),
                z0,
                LimitDirection::Plus,
            ),
            (
                "digamma(2yx)-digamma(yx)",
                diff(f("digamma", two(yx)), f("digamma", yx)),
                z0,
                LimitDirection::Plus,
            ),
            (
                "Ei(2x+yx)-Ei(x+yx)",
                diff(
                    f("Ei", p.add(vec![two(x), yx])),
                    f("Ei", p.add(vec![x, yx])),
                ),
                z0,
                LimitDirection::Plus,
            ),
            (
                "k(Ei(2y log x)-Ei(y log x)) @1",
                m(k, diff(f("Ei", two(ylog)), f("Ei", ylog))),
                p.integer(1),
                LimitDirection::Bidirectional,
            ),
        ];
        for (label, e, at, dir) in cases {
            if let Ok(v) = limit(e, x, at, dir, &p) {
                assert_ne!(v, p.integer(0), "{label}: returned 0");
                if label.starts_with("Ei(2wx)") || label.starts_with("Ci(2wx)") {
                    let got = constant_f64(v, &p);
                    assert!(
                        got.is_some_and(|g| (g - std::f64::consts::LN_2).abs() < 1e-12),
                        "{label}: {}",
                        p.display(v)
                    );
                }
            }
        }
        // The positive-parameter rows are answered, not just not-wrong.
        for e in [
            diff(f("Ei", two(wx)), f("Ei", wx)),
            diff(f("Ci", two(wx)), f("Ci", wx)),
        ] {
            assert!(limit(e, x, z0, LimitDirection::Plus, &p).is_ok());
        }
        // Table rows added in review: ζ(s, a) at a = 0 for s = 2, W₋₁ at 0,
        // and trigonometric poles.
        let pi = p.symbol("pi", Domain::Real);
        let half_pi = p.mul(vec![p.rational(1, 2), pi]);
        for (label, e, at, dir) in [
            (
                "hurwitz_zeta(2,x)-hurwitz_zeta(2,2x)",
                diff(
                    p.func("hurwitz_zeta".to_string(), vec![p.integer(2), x]),
                    p.func("hurwitz_zeta".to_string(), vec![p.integer(2), two(x)]),
                ),
                z0,
                LimitDirection::Plus,
            ),
            (
                "lambert_wm1(x)-lambert_wm1(2x)",
                diff(f("lambert_wm1", x), f("lambert_wm1", two(x))),
                z0,
                LimitDirection::Minus,
            ),
            (
                "tan(x)-tan(2x-pi/2)",
                diff(
                    f("tan", x),
                    f(
                        "tan",
                        p.add(vec![two(x), p.mul(vec![p.integer(-1), half_pi])]),
                    ),
                ),
                half_pi,
                LimitDirection::Minus,
            ),
        ] {
            if let Ok(v) = limit(e, x, at, dir, &p) {
                assert_ne!(v, p.integer(0), "{label}: returned 0");
            }
        }
    }

    /// `0^w` for a positive parameter `w` is `0`, but `simplify` keeps it, so
    /// the singular-point check saw `Ei(0^w)` as an unknown argument and the
    /// substitution came back as the "limit" `Ei(0^w)` (true `−∞`); likewise
    /// `Γ(0^w)`, `log(0^w)`, `0^{−w}`. With `w` of unknown sign `0^w` is `0`,
    /// `1` or a pole, and is not a value either.
    #[test]
    fn a_zero_power_with_a_positive_exponent_is_zero() {
        let p = ExprPool::new();
        let x = p.symbol("x", Domain::Real);
        let w = p.symbol("w", Domain::Positive);
        let y = p.symbol("y", Domain::Real);
        let n = p.symbol("n", Domain::NonNegative);
        let f = |h: &str, a: ExprId| p.func(h.to_string(), vec![a]);
        let xw = p.pow(x, w);
        let z0 = p.integer(0);
        let diff = |a: ExprId, b: ExprId| p.add(vec![a, p.mul(vec![p.integer(-1), b])]);
        let cases = [
            f("Ei", xw),
            f("gamma", xw),
            f("digamma", xw),
            f("log", xw),
            f("Ei", p.mul(vec![p.integer(2), xw])),
            f("li", p.add(vec![p.integer(1), xw])),
            f("Ei", p.pow(f("sin", x), w)),
            diff(f("gamma", xw), f("gamma", p.mul(vec![p.integer(2), xw]))),
            p.pow(x, p.mul(vec![p.integer(-1), w])),
            f("Ei", p.pow(x, y)),
            f("Ei", p.pow(x, n)),
            p.pow(x, y),
        ];
        for e in cases {
            if let Ok(v) = limit(e, x, z0, LimitDirection::Plus, &p) {
                let s = p.display(v).to_string();
                assert!(
                    !s.contains("0^"),
                    "{}: returned {s}, which is not a value",
                    p.display(e)
                );
                assert!(
                    is_pos_infinity(v, &p) || is_neg_infinity(v, &p) || constant_f64(v, &p).is_some(),
                    "{}: returned {s}",
                    p.display(e)
                );
            }
        }
        // The value itself is folded: `x^w → 0` for `w > 0`, and a positive
        // literal multiple of it too; `x^n` with `n ≥ 0` (possibly `0`) is not.
        assert_eq!(limit(xw, x, z0, LimitDirection::Plus, &p).ok(), Some(z0));
        assert_eq!(
            limit(p.mul(vec![p.integer(3), xw]), x, z0, LimitDirection::Plus, &p).ok(),
            Some(z0)
        );
        assert!(limit(p.pow(x, n), x, z0, LimitDirection::Plus, &p).is_err());
        // Near miss: a literal positive exponent was always fine.
        let x2 = p.pow(x, p.integer(2));
        assert_eq!(
            limit(f("cos", x2), x, z0, LimitDirection::Plus, &p).ok(),
            Some(p.integer(1))
        );
    }

    /// `tan(x) − tan(x ± π)` substitutes to two poles at `π/2`; the shift by
    /// a whole period is an identity, and the limit is `0`.
    #[test]
    fn a_period_shift_cancels() {
        let p = ExprPool::new();
        let x = p.symbol("x", Domain::Real);
        let pi = p.symbol("pi", Domain::Real);
        let half_pi = p.mul(vec![p.rational(1, 2), pi]);
        let f = |h: &str, a: ExprId| p.func(h.to_string(), vec![a]);
        let shift = |k: i64| p.add(vec![x, p.mul(vec![p.integer(k), pi])]);
        let diff = |a: ExprId, b: ExprId| p.add(vec![a, p.mul(vec![p.integer(-1), b])]);
        let z0 = p.integer(0);
        for (e, at, dir) in [
            (diff(f("tan", x), f("tan", shift(1))), half_pi, LimitDirection::Bidirectional),
            (diff(f("tan", x), f("tan", shift(-1))), half_pi, LimitDirection::Plus),
            (diff(f("tan", x), f("tan", shift(-2))), half_pi, LimitDirection::Minus),
            (diff(f("cot", x), f("cot", shift(1))), z0, LimitDirection::Plus),
            (p.add(vec![f("sec", x), f("sec", shift(1))]), half_pi, LimitDirection::Minus),
            (p.add(vec![f("csc", x), f("csc", shift(3))]), z0, LimitDirection::Plus),
        ] {
            assert_eq!(limit(e, x, at, dir, &p).ok(), Some(z0), "{}", p.display(e));
        }
        // Near misses: a shift by half a period is not a period (`tan(x + π/2)
        // = −cot x`), and `sec` changes sign under `π` (`sec x − sec(x + π)
        // = 2·sec x → ∓∞`). Neither may come back as `0`.
        let half_shift = p.add(vec![x, half_pi]);
        for (e, dir) in [
            (diff(f("tan", x), f("tan", half_shift)), LimitDirection::Minus),
            (diff(f("sec", x), f("sec", shift(1))), LimitDirection::Minus),
            (diff(f("tan", x), f("tan", shift(1))), LimitDirection::Minus),
        ] {
            if let Ok(v) = limit(e, x, half_pi, dir, &p) {
                assert!(
                    is_pos_infinity(v, &p) || v == z0 && dir == LimitDirection::Minus,
                    "{}: {}",
                    p.display(e),
                    p.display(v)
                );
            }
        }
    }

    /// The negative-ratio `Ei` regrouping with a real parameter in the
    /// argument: `Ei(−w·x) − Ei(w·x) → 0` and `Ei(−2wx) − Ei(wx) → log 2` for
    /// `w > 0`, since `w·x` is real and `Ei = γ + log|·| + A`. A parameter that
    /// may be non-real (`NonZero`) or zero (`Real`) still declines.
    #[test]
    fn a_negative_ratio_with_a_real_parameter() {
        let p = ExprPool::new();
        let x = p.symbol("x", Domain::Real);
        let w = p.symbol("w", Domain::Positive);
        let v = p.symbol("v", Domain::NonZero);
        let y = p.symbol("y", Domain::Real);
        let f = |h: &str, a: ExprId| p.func(h.to_string(), vec![a]);
        let m = |c: i64, a: ExprId, b: ExprId| p.mul(vec![p.integer(c), a, b]);
        let diff = |a: ExprId, b: ExprId| p.add(vec![a, p.mul(vec![p.integer(-1), b])]);
        let z0 = p.integer(0);
        let e = diff(f("Ei", m(-1, w, x)), f("Ei", p.mul(vec![w, x])));
        for dir in [
            LimitDirection::Plus,
            LimitDirection::Minus,
            LimitDirection::Bidirectional,
        ] {
            let got = limit(e, x, z0, dir, &p).ok().and_then(|r| constant_f64(r, &p));
            assert_eq!(got, Some(0.0), "{dir:?}");
        }
        let e2 = diff(f("Ei", m(-2, w, x)), f("Ei", p.mul(vec![w, x])));
        let got = limit(e2, x, z0, LimitDirection::Minus, &p)
            .ok()
            .and_then(|r| constant_f64(r, &p));
        assert!(
            got.is_some_and(|g| (g - std::f64::consts::LN_2).abs() < 1e-12),
            "{got:?}"
        );
        for q in [v, y] {
            let e = diff(f("Ei", m(-1, q, x)), f("Ei", p.mul(vec![q, x])));
            assert!(limit(e, x, z0, LimitDirection::Plus, &p).is_err());
        }
        // Ci is complex on the negative side: still declined with w.
        let ci = diff(f("Ci", m(-1, w, x)), f("Ci", p.mul(vec![w, x])));
        if let Ok(r) = limit(ci, x, z0, LimitDirection::Plus, &p) {
            panic!("Ci(−wx) − Ci(wx) gave {}", p.display(r));
        }
    }

    /// Audit C4: an undefined constant makes the expression undefined at every
    /// point, and differentiating the unevaluated `0⁻¹` for Taylor
    /// coefficients grew without bound (hours; out of memory). Refused before
    /// any rule runs.
    #[test]
    fn an_undefined_constant_is_refused_up_front() {
        let p = ExprPool::new();
        let x = p.symbol("x", Domain::Real);
        let zero = p.integer(0);
        let one = p.integer(1);
        let inv_zero = p.pow(zero, p.integer(-1));
        let log_zero = p.func("log", vec![zero]);
        let one_minus_one = p.add(vec![one, p.integer(-1)]);
        let cases = [
            (p.add(vec![inv_zero, x]), one),
            (p.mul(vec![x, inv_zero]), one),
            (p.add(vec![log_zero, x]), one),
            (
                p.add(vec![p.pow(one_minus_one, p.integer(-1)), x]),
                p.pos_infinity(),
            ),
        ];
        for (expr, point) in cases {
            let t = std::time::Instant::now();
            let r = limit(expr, x, point, LimitDirection::Bidirectional, &p);
            assert!(
                matches!(r, Err(LimitError::Unsupported)),
                "{}: {r:?}",
                p.display(expr)
            );
            assert!(
                t.elapsed() < crate::test_time::limit_secs(30),
                "{} took {:?}",
                p.display(expr),
                t.elapsed()
            );
        }
    }

    /// The control: a symbol that merely *could* be zero is not an undefined
    /// constant, and a genuinely removable `0/0` in the limit is not one either.
    #[test]
    fn a_parameter_is_not_an_undefined_constant() {
        let p = ExprPool::new();
        let x = p.symbol("x", Domain::Real);
        let a = p.symbol("a", Domain::Real);
        let expr = p.mul(vec![x, p.pow(a, p.integer(-1))]);
        assert!(!has_undefined_constant(expr, x, &p));
        let sinc = p.mul(vec![p.func("sin", vec![x]), p.pow(x, p.integer(-1))]);
        assert!(!has_undefined_constant(sinc, x, &p));
    }

    #[test]
    fn limit_sin_over_x_zero() {
        let p = ExprPool::new();
        let x = p.symbol("x", Domain::Real);
        let ex = simplify(
            p.mul(vec![p.func("sin", vec![x]), p.pow(x, p.integer(-1_i32))]),
            &p,
        )
        .value;
        let r = limit(ex, x, p.integer(0_i32), LimitDirection::Bidirectional, &p).unwrap();
        assert_eq!(r, p.integer(1_i32));
    }

    #[test]
    fn one_sided_limit_off_the_domain_is_refused() {
        // √x is undefined at every point of every left neighbourhood of 0, so
        // there is no sequence along which to take `lim_{x→0⁻} √x` and the
        // question has no answer over ℝ. It used to return `√0 = 0` —
        // indistinguishable from the correct `lim_{x→0⁺} √x = 0`.
        let p = ExprPool::new();
        let x = p.symbol("x", Domain::Real);
        let ex = simplify(p.func("sqrt", vec![x]), &p).value;
        assert!(
            limit(ex, x, p.integer(0_i32), LimitDirection::Minus, &p).is_err(),
            "√x has no left-hand limit at 0 over ℝ"
        );
        // The control: from the right the limit exists and is 0.
        let r = limit(ex, x, p.integer(0_i32), LimitDirection::Plus, &p).unwrap();
        assert_eq!(constant_f64(r, &p), Some(0.0), "got {}", p.display(r));

        // arccos is undefined to the right of 1, for the same reason.
        let ac = simplify(p.func("acos", vec![x]), &p).value;
        assert!(
            limit(ac, x, p.integer(1_i32), LimitDirection::Plus, &p).is_err(),
            "arccos has no right-hand limit at 1 over ℝ"
        );

        // …and a pole is *not* a domain boundary: 1/x is perfectly well
        // defined to the left of 0 and the one-sided limit is −∞.
        let inv = simplify(p.pow(x, p.integer(-1_i32)), &p).value;
        assert!(
            limit(inv, x, p.integer(0_i32), LimitDirection::Minus, &p).is_ok(),
            "lim_{{x→0⁻}} 1/x = −∞ must survive"
        );
        // √(x²) is defined on both sides; nothing to refuse.
        let sq = simplify(p.func("sqrt", vec![p.pow(x, p.integer(2_i32))]), &p).value;
        let r = limit(sq, x, p.integer(0_i32), LimitDirection::Minus, &p).unwrap();
        assert_eq!(constant_f64(r, &p), Some(0.0), "got {}", p.display(r));
    }

    #[test]
    fn limit_x_log_x_zero_plus() {
        let p = ExprPool::new();
        let x = p.symbol("x", Domain::Real);
        let ex = simplify(p.mul(vec![x, p.func("log", vec![x])]), &p).value;
        let r = limit(ex, x, p.integer(0_i32), LimitDirection::Plus, &p).unwrap();
        assert_eq!(r, p.integer(0_i32));
    }

    /// `log 0 − log 0` is not a zero numerator. L'Hôpital used to read
    /// `(log(2t) − log t)/t` at `t = 0` as `0/0` (the substituted numerator
    /// cancels as `a − a`), differentiate the numerator to `1/t − 1/t = 0` and
    /// answer `0`; the numerator tends to `log 2` and the limit is `+∞`.
    #[test]
    fn log_difference_over_t_is_not_lhopital_zero() {
        let p = ExprPool::new();
        let t = p.symbol("t", Domain::Real);
        let inv_t = p.pow(t, p.integer(-1_i32));
        let num = p.add(vec![
            p.func("log", vec![p.mul(vec![p.integer(2_i32), t])]),
            p.mul(vec![p.integer(-1_i32), p.func("log", vec![t])]),
        ]);
        let ex = simplify(p.mul(vec![num, inv_t]), &p).value;
        if let Ok(r) = limit(ex, t, p.integer(0_i32), LimitDirection::Plus, &p) {
            assert_eq!(r, p.pos_infinity(), "got {}", p.display(r));
        }
        // …and its image at +∞ under t ↦ 1/x: x·(log(2/x) − log(1/x)) = x·log 2.
        let x = p.symbol("x", Domain::Real);
        let inv_x = p.pow(x, p.integer(-1_i32));
        let num = p.add(vec![
            p.func("log", vec![p.mul(vec![p.integer(2_i32), inv_x])]),
            p.mul(vec![p.integer(-1_i32), p.func("log", vec![inv_x])]),
        ]);
        let ex = simplify(p.mul(vec![x, num]), &p).value;
        if let Ok(r) = limit(ex, x, p.pos_infinity(), LimitDirection::Bidirectional, &p) {
            assert_eq!(r, p.pos_infinity(), "got {}", p.display(r));
        }
        // The control: a genuine 0/0 still goes through L'Hôpital.
        let ex = simplify(
            p.mul(vec![
                p.func("log", vec![p.add(vec![p.integer(1_i32), t])]),
                inv_t,
            ]),
            &p,
        )
        .value;
        let r = limit(ex, t, p.integer(0_i32), LimitDirection::Bidirectional, &p).unwrap();
        assert_eq!(r, p.integer(1_i32));
        // …including one whose numerator only vanishes as a limit (`0·log 0`).
        let ex = p.mul(vec![
            p.pow(t, p.integer(2_i32)),
            p.func("log", vec![t]),
            inv_t,
        ]);
        let r = limit(ex, t, p.integer(0_i32), LimitDirection::Plus, &p).unwrap();
        assert_eq!(r, p.integer(0_i32));
    }

    #[test]
    fn limit_exp_inf() {
        let p = ExprPool::new();
        let x = p.symbol("x", Domain::Real);
        let ex = p.func("exp", vec![x]);
        let r = limit(ex, x, p.pos_infinity(), LimitDirection::Bidirectional, &p).unwrap();
        assert_eq!(r, p.pos_infinity());
    }

    #[test]
    fn limit_x_squared_at_positive_infinity() {
        let p = ExprPool::new();
        let x = p.symbol("x", Domain::Real);
        let ex = simplify(p.pow(x, p.integer(2_i32)), &p).value;
        let r = limit(ex, x, p.pos_infinity(), LimitDirection::Bidirectional, &p).unwrap();
        assert_eq!(r, p.pos_infinity(), "{}", p.display(r));
    }

    /// `lim_{x→∞} (1 + 1/x)^x = e = exp(1)`  (the silent-wrong-answer regression).
    #[test]
    fn limit_compound_interest_is_e() {
        let p = ExprPool::new();
        let x = p.symbol("x", Domain::Real);
        // (1 + 1/x)^x
        let base = p.add(vec![p.integer(1), p.pow(x, p.integer(-1))]);
        let ex = simplify(p.pow(base, x), &p).value;
        let r = limit(ex, x, p.pos_infinity(), LimitDirection::Bidirectional, &p).unwrap();
        let expected = simplify(p.func("exp", vec![p.integer(1)]), &p).value;
        assert_eq!(r, expected, "got {}", p.display(r));
    }

    /// `lim_{x→∞} (1 + a/x)^x = exp(a)` for a concrete integer `a = 2`.
    #[test]
    fn limit_one_plus_a_over_x_pow_x_is_exp_a() {
        let p = ExprPool::new();
        let x = p.symbol("x", Domain::Real);
        // (1 + 2/x)^x
        let two_over_x = p.mul(vec![p.integer(2), p.pow(x, p.integer(-1))]);
        let base = p.add(vec![p.integer(1), two_over_x]);
        let ex = simplify(p.pow(base, x), &p).value;
        let r = limit(ex, x, p.pos_infinity(), LimitDirection::Bidirectional, &p).unwrap();
        let expected = simplify(p.func("exp", vec![p.integer(2)]), &p).value;
        assert_eq!(r, expected, "got {}", p.display(r));
    }

    /// Non-regression: `2^x` has a constant base (not the indeterminate `1^∞`
    /// form), so the new rewrite must NOT fire and must NOT fabricate a finite
    /// value.  The engine declines it (as it did before this fix); the key point
    /// is that it never returns a wrong finite limit.
    #[test]
    fn limit_two_pow_x_not_rewritten_to_finite() {
        let p = ExprPool::new();
        let x = p.symbol("x", Domain::Real);
        let ex = simplify(p.pow(p.integer(2), x), &p).value;
        let r = limit(ex, x, p.pos_infinity(), LimitDirection::Bidirectional, &p);
        // Either it stays unsupported or returns +∞ — but never a finite number.
        if let Ok(v) = r {
            assert_eq!(
                v,
                p.pos_infinity(),
                "2^x must not be a finite value: {}",
                p.display(v)
            );
        }
    }

    /// `lim_{x→0} (1 + x)^(1/x) = e` — the finite-point twin of the compound-interest form.
    #[test]
    fn limit_one_plus_x_to_one_over_x_is_e() {
        let p = ExprPool::new();
        let x = p.symbol("x", Domain::Real);
        let base = p.add(vec![p.integer(1), x]);
        let ex = simplify(p.pow(base, p.pow(x, p.integer(-1))), &p).value;
        let r = limit(ex, x, p.integer(0_i32), LimitDirection::Bidirectional, &p).unwrap();
        let expected = simplify(p.func("exp", vec![p.integer(1)]), &p).value;
        assert_eq!(r, expected, "got {}", p.display(r));
    }

    /// Non-regression: `lim_{x→∞} (1 + 1/x) = 1` (not a power; sanity that the
    /// helper does not perturb the simple base limit).
    #[test]
    fn limit_one_plus_one_over_x_is_one() {
        let p = ExprPool::new();
        let x = p.symbol("x", Domain::Real);
        let ex = simplify(p.add(vec![p.integer(1), p.pow(x, p.integer(-1))]), &p).value;
        let r = limit(ex, x, p.pos_infinity(), LimitDirection::Bidirectional, &p).unwrap();
        assert_eq!(r, p.integer(1), "got {}", p.display(r));
    }

    #[test]
    fn rational_x_over_x_plus_one_after_inf_subst() {
        let p = ExprPool::new();
        let t = p.symbol("__lt_inf", Domain::Real);
        let inv = p.pow(t, p.integer(-1));
        let ex = p.mul(vec![
            inv,
            p.pow(p.add(vec![p.integer(1), inv]), p.integer(-1)),
        ]);
        let folded = flatten_nested_integer_pow(ex, &p);
        let canon = canonical_polynomial_quotient_in_var(
            folded,
            t,
            &p,
            &mut LimitCtx::for_limit(&p, MAX_LIMIT_POOL_GROWTH),
        )
        .unwrap();
        let r = simplify(canon, &p).value;
        let mut m = HashMap::new();
        m.insert(t, p.integer(0));
        let sub = fold_known_reals(simplify(subs(r, &m, &p), &p).value, &p);
        assert_eq!(sub, p.integer(1), "canonical={}", p.display(canon));
    }
}

/// Termination: the engine must always come back, with a value or a coded
/// refusal, and must stop when the ambient budget says so.
#[cfg(test)]
mod termination_tests {
    use super::*;
    use crate::budget::{self, Budget, BudgetError};
    use crate::errors::AlkahestError;
    use crate::kernel::Domain;

    /// `√(x²+x) − x` at `+∞`: an `∞−∞` cancellation whose conjugate is
    /// `x/(√(x²+x)+x) → 1/2`.
    ///
    /// This call did not return at all — the `x ↦ 1/t` substitution handed
    /// `√(t⁻²+t⁻¹)` to a 32-term Taylor expansion, and each derivative of a
    /// nested radical is a constant factor larger than the last.
    #[test]
    fn sqrt_x_squared_plus_x_minus_x_at_infinity_is_one_half() {
        let p = ExprPool::new();
        let x = p.symbol("x", Domain::Real);
        let root = p.func("sqrt", vec![p.add(vec![p.pow(x, p.integer(2)), x])]);
        let ex = simplify(p.add(vec![root, p.mul(vec![p.integer(-1), x])]), &p).value;
        let r = limit(ex, x, p.pos_infinity(), LimitDirection::Bidirectional, &p).unwrap();
        assert_eq!(r, p.rational(1, 2), "got {}", p.display(r));
    }

    /// The same cancellation with other coefficients, and its mirror at `−∞`.
    #[test]
    fn algebraic_cancellations_at_infinity() {
        let p = ExprPool::new();
        let x = p.symbol("x", Domain::Real);
        let neg_inf = p.mul(vec![p.integer(-1), p.pos_infinity()]);

        // √(x²+3x) − x → 3/2
        let root = p.func(
            "sqrt",
            vec![p.add(vec![p.pow(x, p.integer(2)), p.mul(vec![p.integer(3), x])])],
        );
        let ex = simplify(p.add(vec![root, p.mul(vec![p.integer(-1), x])]), &p).value;
        let r = limit(ex, x, p.pos_infinity(), LimitDirection::Bidirectional, &p).unwrap();
        assert_eq!(r, p.rational(3, 2), "√(x²+3x)−x: {}", p.display(r));

        // √(x²+1) − x → 0
        let root = p.func(
            "sqrt",
            vec![p.add(vec![p.pow(x, p.integer(2)), p.integer(1)])],
        );
        let ex = simplify(p.add(vec![root, p.mul(vec![p.integer(-1), x])]), &p).value;
        let r = limit(ex, x, p.pos_infinity(), LimitDirection::Bidirectional, &p).unwrap();
        assert_eq!(r, p.integer(0), "√(x²+1)−x: {}", p.display(r));

        // As x → −∞ there is no cancellation: √(x²+x) ~ |x| = −x, so the sum
        // is ~ −2x → +∞.
        let root = p.func("sqrt", vec![p.add(vec![p.pow(x, p.integer(2)), x])]);
        let ex = simplify(p.add(vec![root, p.mul(vec![p.integer(-1), x])]), &p).value;
        let r = limit(ex, x, neg_inf, LimitDirection::Bidirectional, &p).unwrap();
        assert_eq!(r, p.pos_infinity(), "√(x²+x)−x at −∞: {}", p.display(r));
    }

    /// A radical limit the engine cannot solve must still come back — with
    /// `E-LIMIT-004`, not by running forever — when no budget is active.
    #[test]
    fn unsolvable_radical_limit_refuses_within_the_work_ceiling() {
        let p = ExprPool::new();
        let x = p.symbol("x", Domain::Real);
        // √(√(x²+x) + x): a half-integer scale the regularizer declines, so
        // this falls through to the expansion route that used to run away.
        let inner = p.func("sqrt", vec![p.add(vec![p.pow(x, p.integer(2)), x])]);
        let ex = p.func("sqrt", vec![p.add(vec![inner, x])]);
        // No wall-clock assertion here on purpose. Termination *is* the property
        // under test, and this call returning at all already proves it: before
        // the work ceiling existed this expression ran effectively forever, so a
        // regression hangs the test rather than failing a timing bound. An
        // elapsed() budget would only add flakiness — the AddressSanitizer job
        // builds with -Z build-std and runs many times slower than a normal
        // build, and a 30s bound that held locally failed there while the
        // refusal itself worked correctly.
        let err = limit(ex, x, p.pos_infinity(), LimitDirection::Bidirectional, &p).unwrap_err();
        assert!(
            matches!(err, LimitError::DepthExceeded),
            "expected a bounded refusal, got {err:?}"
        );
        assert_eq!(err.code(), "E-LIMIT-004");
        // Not a budget trip — the internal ceiling stopped it.
        assert_eq!(last_budget_trip(), None);
    }

    /// A step budget stops the search and is reported as a budget trip, so a
    /// binding can raise `E-BUDGET-002` rather than "this limit is too hard".
    ///
    /// Steps and wall clock live on the thread-local budget stack, so this is
    /// safe to run in parallel with the rest of the suite (unlike the
    /// process-wide cancellation flag, which `budget`'s own tests serialize).
    #[test]
    fn step_budget_stops_a_hard_limit_and_is_attributed() {
        let p = ExprPool::new();
        let x = p.symbol("x", Domain::Real);
        let inner = p.func("sqrt", vec![p.add(vec![p.pow(x, p.integer(2)), x])]);
        let ex = p.func("sqrt", vec![p.add(vec![inner, x])]);

        let _guard = budget::enter(Budget::new().with_max_steps(3));
        let err = limit(ex, x, p.pos_infinity(), LimitDirection::Bidirectional, &p).unwrap_err();
        assert!(matches!(err, LimitError::DepthExceeded), "{err:?}");
        assert!(
            matches!(last_budget_trip(), Some(BudgetError::Steps { .. })),
            "budget trip not recorded: {:?}",
            last_budget_trip()
        );
    }

    /// A limit that *succeeds* under a generous budget must not be reported as
    /// a budget trip, and must not leave a stale trip behind for the next call.
    #[test]
    fn a_solved_limit_leaves_no_budget_trip() {
        let p = ExprPool::new();
        let x = p.symbol("x", Domain::Real);
        {
            let _guard = budget::enter(Budget::new().with_max_steps(3));
            let inner = p.func("sqrt", vec![p.add(vec![p.pow(x, p.integer(2)), x])]);
            let ex = p.func("sqrt", vec![p.add(vec![inner, x])]);
            assert!(limit(ex, x, p.pos_infinity(), LimitDirection::Bidirectional, &p).is_err());
            assert!(last_budget_trip().is_some());
        }
        let root = p.func("sqrt", vec![p.add(vec![p.pow(x, p.integer(2)), x])]);
        let ex = simplify(p.add(vec![root, p.mul(vec![p.integer(-1), x])]), &p).value;
        let r = limit(ex, x, p.pos_infinity(), LimitDirection::Bidirectional, &p).unwrap();
        assert_eq!(r, p.rational(1, 2));
        assert_eq!(last_budget_trip(), None, "stale trip left behind");
    }

    fn parse_x(src: &str, p: &ExprPool) -> (ExprId, ExprId) {
        let x = p.symbol("x", Domain::Real);
        let mut syms = HashMap::from([("x".to_string(), x)]);
        (crate::parse::parse(src, p, &mut syms).unwrap(), x)
    }

    /// Limits the engine used to give up on (review leftovers): a product
    /// with a logarithmic factor, a product with a logarithmic sum (the step
    /// L'Hôpital takes for `(xˣ − 1)/x`), and a quotient of fractional powers
    /// that ran out of room before the exact `x = h^q` substitution got its
    /// turn.
    #[test]
    fn leftover_limits_at_zero_from_the_right() {
        for (src, want) in [
            ("(x-sin(x))*log(x)/x^3", "-inf"),
            ("x^x*(log(x)+1)", "-inf"),
            ("(sqrt(x)+x)/x^(1/3)", "0"),
        ] {
            let p = ExprPool::new();
            let (e, x) = parse_x(src, &p);
            let r = limit(e, x, p.integer(0), LimitDirection::Plus, &p)
                .unwrap_or_else(|err| panic!("{src}: {err}"));
            let want = match want {
                "-inf" => neg_infinity(&p),
                "0" => p.integer(0),
                _ => unreachable!(),
            };
            assert_eq!(r, want, "{src}: {}", p.display(r));
        }
    }

    /// The sum/product splits decline when the parts have no real values in
    /// common on the approach (`√(−x)` is not real for `x > 0`).
    #[test]
    fn log_splits_decline_over_disjoint_real_domains() {
        let p = ExprPool::new();
        for src in ["log(x)+sqrt(-x)", "log(x)*sqrt(-x)"] {
            let (e, x) = parse_x(src, &p);
            assert!(
                limit(e, x, p.integer(0), LimitDirection::Plus, &p).is_err(),
                "{src}"
            );
        }
    }

    /// A claimed infinity is not refuted by sampling: at offsets `≥ 10⁻⁴`
    /// a correct divergence with a small coefficient or a large offset looks
    /// settled (`log(x)/10⁴`, `1/(10⁸·x)`, `10⁸ + 1/x`), and a refutation
    /// that fired on those would turn right answers into refusals. These stay
    /// answered.
    #[test]
    fn small_coefficient_divergences_are_not_refuted() {
        let p = ExprPool::new();
        let zero = p.integer(0);
        for (src, dir, want_pos) in [
            ("log(x)/10000", LimitDirection::Plus, false),
            ("log(x)/5000", LimitDirection::Plus, false),
            ("1/(10^8*x)", LimitDirection::Plus, true),
            ("-1/(10^8*x)", LimitDirection::Minus, true),
            ("10^8+1/x", LimitDirection::Plus, true),
            ("x^x*(log(x)+1)/10000", LimitDirection::Plus, false),
            ("(x-sin(x))*log(x)/(1000*x^3)", LimitDirection::Plus, false),
        ] {
            let (e, x) = parse_x(src, &p);
            let r = limit(e, x, zero, dir, &p).unwrap_or_else(|err| panic!("{src}: {err}"));
            let want = if want_pos {
                p.pos_infinity()
            } else {
                neg_infinity(&p)
            };
            assert_eq!(r, want, "{src}: {}", p.display(r));
        }
    }

    /// Gruntz's sub-limits continue the recursion count of the frame that
    /// called Gruntz instead of restarting at 0 (they used to go through the
    /// public `limit`, which reset it), so the depth cap bounds them too.
    #[test]
    fn gruntz_sub_limits_continue_the_callers_depth() {
        let p = ExprPool::new();
        let x = p.symbol("x", Domain::Real);
        let ex = p.mul(vec![p.func("exp", vec![x]), p.pow(x, p.integer(-1))]);
        let mut ctx = LimitCtx::for_limit(&p, MAX_LIMIT_POOL_GROWTH);
        ctx.depth = 48;
        let r = limit_nested(
            ex,
            x,
            p.pos_infinity(),
            LimitDirection::Bidirectional,
            &p,
            &mut ctx,
        );
        assert!(matches!(r, Err(LimitError::DepthExceeded)), "{r:?}");
        let mut ctx = LimitCtx::for_limit(&p, MAX_LIMIT_POOL_GROWTH);
        let r = limit_nested(
            ex,
            x,
            p.pos_infinity(),
            LimitDirection::Bidirectional,
            &p,
            &mut ctx,
        );
        assert_eq!(r.unwrap(), p.pos_infinity());
    }

    /// The work ceiling bounds a whole `limit` call, not each re-entry: Gruntz
    /// sub-limits run on the caller's context, so an allowance the call has
    /// already spent is spent for them too (a per-call baseline would reset
    /// the ceiling every time and never trip).
    #[test]
    fn nested_limits_share_the_callers_work_allowance() {
        let p = ExprPool::new();
        let x = p.symbol("x", Domain::Real);
        let ex = p.mul(vec![x, p.func("sin", vec![p.pow(x, p.integer(-1))])]);
        let mut ctx = LimitCtx::for_limit(&p, 0);
        // Spend the (empty) allowance.
        let _ = p.func("cos", vec![p.add(vec![x, p.integer(7)])]);
        let r = limit_nested(ex, x, p.integer(0), LimitDirection::Plus, &p, &mut ctx);
        assert!(matches!(r, Err(LimitError::DepthExceeded)), "{r:?}");
        // A fresh public call has its own allowance.
        assert!(limit(ex, x, p.integer(0), LimitDirection::Plus, &p).is_ok());
    }
}

#[cfg(test)]
mod numeric_refutation_tests {
    use super::*;
    use crate::kernel::Domain;
    use crate::simplify::AssumptionContext;

    /// `x/|x|` is `sign(x)`: it never takes the value 0, yet the symbolic
    /// route returned 0 in all three directions.
    ///
    /// The algebraically identical `|x|/x` was already refused, so before this
    /// guard the *order of the operands* decided whether a caller got an honest
    /// refusal or a confident wrong answer.
    #[test]
    fn sign_function_limit_is_refused_in_every_direction() {
        for direction in [
            LimitDirection::Bidirectional,
            LimitDirection::Plus,
            LimitDirection::Minus,
        ] {
            let p = ExprPool::new();
            let x = p.symbol("x", Domain::Real);
            let ex = p.mul(vec![x, p.pow(p.func("abs", vec![x]), p.integer(-1_i32))]);
            let got = limit(ex, x, p.integer(0_i32), direction, &p);
            assert!(
                got.is_err(),
                "x/|x| at 0 ({direction:?}) should refuse, got {}",
                p.display(got.unwrap())
            );
        }
    }

    /// The guard must not fire on limits that genuinely exist, including ones
    /// that need cancellation to evaluate.
    #[test]
    fn ordinary_limits_survive_the_guard() {
        let p = ExprPool::new();
        let x = p.symbol("x", Domain::Real);
        let one = p.integer(1_i32);

        let sinc = simplify(
            p.mul(vec![p.func("sin", vec![x]), p.pow(x, p.integer(-1_i32))]),
            &p,
        )
        .value;
        assert_eq!(
            limit(sinc, x, p.integer(0_i32), LimitDirection::Bidirectional, &p).unwrap(),
            one
        );

        // (1 - cos x)/x² = 1/2 — the case that would break if the sampler
        // pushed closer than 1e-4 and hit catastrophic cancellation.
        let half = p.mul(vec![
            p.add(vec![
                one,
                p.mul(vec![p.integer(-1_i32), p.func("cos", vec![x])]),
            ]),
            p.pow(x, p.integer(-2_i32)),
        ]);
        let got = limit(
            simplify(half, &p).value,
            x,
            p.integer(0_i32),
            LimitDirection::Bidirectional,
            &p,
        )
        .unwrap();
        assert_eq!(got, p.rational(1, 2));
    }

    /// An oscillating factor has no settled one-sided estimate, so the guard
    /// must stay silent rather than refuse a correct answer.
    ///
    /// `x·sin(1/x) → 0` at 0 by squeeze, and the samples swing wildly, so this
    /// pins that "no verdict" is distinct from "contradiction".
    #[test]
    fn oscillation_does_not_trigger_a_false_refusal() {
        let p = ExprPool::new();
        let x = p.symbol("x", Domain::Real);
        let ex = p.mul(vec![x, p.func("sin", vec![p.pow(x, p.integer(-1_i32))])]);
        let got = limit(ex, x, p.integer(0_i32), LimitDirection::Bidirectional, &p);
        assert_eq!(got.unwrap(), p.integer(0_i32));
    }

    /// A free parameter makes sampling meaningless, so the guard abstains.
    #[test]
    fn symbolic_parameter_abstains() {
        let p = ExprPool::new();
        let x = p.symbol("x", Domain::Real);
        let a = p.symbol("a", Domain::Real);
        assert!(has_free_symbol_besides(p.mul(vec![a, x]), x, &p));
        assert!(!has_free_symbol_besides(
            p.mul(vec![x, p.func("sin", vec![x])]),
            x,
            &p
        ));
    }

    // -----------------------------------------------------------------------
    // Stated assumptions
    // -----------------------------------------------------------------------

    /// `exp(-ke·t)`, plus the variable and the rate parameter.
    fn decay(p: &ExprPool) -> (ExprId, ExprId, ExprId) {
        let t = p.symbol("t", Domain::Real);
        let k = p.symbol("ke", Domain::Real);
        let inner = simplify(p.mul(vec![p.integer(-1_i32), k, t]), p).value;
        let e = simplify(p.func("exp", vec![inner]), p).value;
        (e, t, k)
    }

    fn assume(
        p: &ExprPool,
        kind: crate::kernel::expr::PredicateKind,
        k: ExprId,
    ) -> AssumptionContext {
        let mut a = AssumptionContext::new();
        a.refine(p.predicate(kind, vec![k, p.integer(0_i32)]), p)
            .expect("the assumption is consistent");
        a
    }

    #[test]
    fn a_stated_rate_sign_decides_the_exponential_limit() {
        use crate::kernel::expr::PredicateKind;
        use crate::simplify::enter_assumptions;
        let p = ExprPool::new();
        let (e, t, k) = decay(&p);
        let oo = p.pos_infinity();

        // ke > 0: the decay wins and the limit is 0 — the fact
        // `∫_0^∞ e^{-ke·t} dt` needs and could not previously get.
        let positive = assume(&p, PredicateKind::Gt, k);
        {
            let _scope = enter_assumptions(&positive, &p);
            assert_eq!(
                limit(e, t, oo, LimitDirection::Bidirectional, &p).unwrap(),
                p.integer(0_i32)
            );
        }

        // ke < 0: it is `e^{|ke|·t}` and diverges.
        let negative = assume(&p, PredicateKind::Lt, k);
        {
            let _scope = enter_assumptions(&negative, &p);
            assert_eq!(
                limit(e, t, oo, LimitDirection::Bidirectional, &p).unwrap(),
                p.pos_infinity()
            );
        }

        // ke = 0: the exponent is identically zero, so the function is the
        // constant 1 and so is its limit.
        let zero = assume(&p, PredicateKind::Eq, k);
        {
            let _scope = enter_assumptions(&zero, &p);
            assert_eq!(
                limit(e, t, oo, LimitDirection::Bidirectional, &p).unwrap(),
                p.integer(1_i32)
            );
        }

        // Outside every scope the fact is gone again, and so is the answer.
        assert!(limit(e, t, oo, LimitDirection::Bidirectional, &p).is_err());
    }

    #[test]
    fn an_unstated_sign_is_refused_and_the_refusal_names_the_parameter() {
        let p = ExprPool::new();
        let (e, t, _k) = decay(&p);
        let oo = p.pos_infinity();

        let err = limit(e, t, oo, LimitDirection::Bidirectional, &p)
            .expect_err("nothing establishes the sign of ke, so there is no answer");
        assert!(matches!(err, LimitError::Unsupported), "got {err:?}");

        let missing = last_missing_assumption().expect("the refusal must name the missing fact");
        assert_eq!(missing.parameter, "ke");
        let rendered = missing.to_string();
        assert!(rendered.contains("ke > 0"), "unhelpful message: {rendered}");
        assert!(rendered.contains("ke < 0"), "unhelpful message: {rendered}");
        assert_eq!(crate::errors::AlkahestError::code(&missing), "E-LIMIT-006");
    }

    #[test]
    fn a_parameter_sign_is_never_guessed_for_a_pole() {
        use crate::kernel::expr::PredicateKind;
        use crate::simplify::enter_assumptions;
        // `lim_{x→∞} k·x` and `lim_{x→∞} −k·x` cannot both be `+∞`, which is
        // what the old `structural_sign(…).unwrap_or(1)` said they were.
        let p = ExprPool::new();
        let x = p.symbol("x", Domain::Real);
        let k = p.symbol("k", Domain::Real);
        let oo = p.pos_infinity();
        let kx = simplify(p.mul(vec![k, x]), &p).value;
        let neg_kx = simplify(p.mul(vec![p.integer(-1_i32), k, x]), &p).value;

        assert!(limit(kx, x, oo, LimitDirection::Bidirectional, &p).is_err());
        assert!(limit(neg_kx, x, oo, LimitDirection::Bidirectional, &p).is_err());

        let positive = assume(&p, PredicateKind::Gt, k);
        let _scope = enter_assumptions(&positive, &p);
        assert_eq!(
            limit(kx, x, oo, LimitDirection::Bidirectional, &p).unwrap(),
            p.pos_infinity()
        );
        assert_eq!(
            limit(neg_kx, x, oo, LimitDirection::Bidirectional, &p).unwrap(),
            neg_infinity(&p)
        );
    }

    #[test]
    fn a_positive_domain_symbol_carries_its_own_assumption() {
        // No context, no `Assumptions`: the domain a symbol was declared with
        // is a stated fact too.
        let p = ExprPool::new();
        let t = p.symbol("t", Domain::Real);
        let k = p.symbol("k", Domain::Positive);
        let e = simplify(
            p.func("exp", vec![p.mul(vec![p.integer(-1_i32), k, t])]),
            &p,
        )
        .value;
        assert_eq!(
            limit(e, t, p.pos_infinity(), LimitDirection::Bidirectional, &p).unwrap(),
            p.integer(0_i32)
        );
    }

    #[test]
    fn assumptions_do_not_leak_out_of_their_scope_or_pool() {
        use crate::kernel::expr::PredicateKind;
        use crate::simplify::enter_assumptions;
        let p = ExprPool::new();
        let (e, t, k) = decay(&p);
        let oo = p.pos_infinity();
        let positive = assume(&p, PredicateKind::Gt, k);

        // A frame entered for one pool says nothing about another, even though
        // its `ExprId`s would happily index into it.
        let other = ExprPool::new();
        let (other_e, other_t, _) = decay(&other);
        let _scope = enter_assumptions(&positive, &p);
        assert!(limit(
            other_e,
            other_t,
            other.pos_infinity(),
            LimitDirection::Bidirectional,
            &other
        )
        .is_err());
        assert!(limit(e, t, oo, LimitDirection::Bidirectional, &p).is_ok());
    }

    // -----------------------------------------------------------------------
    // No success may return a value that is not a value
    // -----------------------------------------------------------------------

    #[test]
    fn the_sqrt_pole_takes_the_same_path_as_the_reciprocal_pole() {
        let p = ExprPool::new();
        let x = p.symbol("x", Domain::Real);
        let zero = p.integer(0_i32);
        let inv_sqrt = simplify(p.pow(p.func("sqrt", vec![x]), p.integer(-1_i32)), &p).value;

        // `1/√x` used to return `sqrt(0)^-1` — reported as success, `E-EVAL-009`
        // the moment anyone evaluated it — while `1/x` was correctly refused.
        assert_eq!(
            limit(inv_sqrt, x, zero, LimitDirection::Plus, &p).unwrap(),
            p.pos_infinity()
        );
        // Two-sided, taken relative to the domain: `√x` has no left
        // neighbourhood, so the right-hand value is the whole story.
        assert_eq!(
            limit(inv_sqrt, x, zero, LimitDirection::Bidirectional, &p).unwrap(),
            p.pos_infinity()
        );
        assert!(limit(inv_sqrt, x, zero, LimitDirection::Minus, &p).is_err());

        // The control: `1/x` still asks for a direction rather than picking one.
        let inv = simplify(p.pow(x, p.integer(-1_i32)), &p).value;
        assert!(matches!(
            limit(inv, x, zero, LimitDirection::Bidirectional, &p),
            Err(LimitError::NeedsOneSided)
        ));
    }

    #[test]
    fn registered_primitives_have_their_endpoint_values_at_infinity() {
        // `erf(±∞) = ±1` is what a definite Gaussian integral needs, and both
        // it and `tanh` used to refuse: neither is in the `exp`/`log` table and
        // neither has a Laurent expansion at `∞`.
        let p = ExprPool::new();
        let x = p.symbol("x", Domain::Real);
        let oo = p.pos_infinity();
        let noo = neg_infinity(&p);
        for name in ["erf", "tanh"] {
            let e = simplify(p.func(name, vec![x]), &p).value;
            assert_eq!(
                limit(e, x, oo, LimitDirection::Bidirectional, &p).unwrap(),
                p.integer(1_i32),
                "lim_{{x→∞}} {name}(x)"
            );
            assert_eq!(
                limit(e, x, noo, LimitDirection::Bidirectional, &p).unwrap(),
                p.integer(-1_i32),
                "lim_{{x→−∞}} {name}(x)"
            );
        }
        // A scaled argument too, which is the shape a Gaussian substitution
        // leaves behind.
        let scaled = simplify(
            p.func(
                "erf",
                vec![p.mul(vec![x, p.pow(p.integer(2_i32), p.integer(-1_i32))])],
            ),
            &p,
        )
        .value;
        assert_eq!(
            limit(scaled, x, oo, LimitDirection::Bidirectional, &p).unwrap(),
            p.integer(1_i32)
        );
    }

    #[test]
    fn no_successful_limit_returns_a_value_that_is_not_a_value() {
        // The audit that found the `sqrt(0)^-1` class, kept as a test. Every
        // `Ok` must be `±∞`, or something that still mentions a symbol, or a
        // finite real — never `NaN`, `inf`, or an expression the interpreter
        // cannot evaluate at all.
        let p = ExprPool::new();
        let x = p.symbol("x", Domain::Real);
        let i = |n: i32| p.integer(n);
        let f = |n: &str, a: Vec<ExprId>| p.func(n, a);
        let inv = |e: ExprId| p.pow(e, i(-1));
        let neg = |e: ExprId| p.mul(vec![i(-1), e]);
        let sqrt = |e: ExprId| f("sqrt", vec![e]);
        let log = |e: ExprId| f("log", vec![e]);

        let cases: Vec<(&str, ExprId, ExprId)> = vec![
            ("1/sqrt(x) @0", inv(sqrt(x)), i(0)),
            ("1/cbrt(x) @0", inv(f("cbrt", vec![x])), i(0)),
            ("1/abs(x) @0", inv(f("abs", vec![x])), i(0)),
            ("sqrt(x)*log(x) @0", p.mul(vec![sqrt(x), log(x)]), i(0)),
            ("log(x)/sqrt(x) @0", p.mul(vec![log(x), inv(sqrt(x))]), i(0)),
            ("log(sqrt(x)) @0", log(sqrt(x)), i(0)),
            ("gamma(x) @0", f("gamma", vec![x]), i(0)),
            ("Ei(x) @0", f("Ei", vec![x]), i(0)),
            ("1/acos(x) @1", inv(f("acos", vec![x])), i(1)),
            ("x^(-1/2) @0", p.pow(x, p.rational(-1, 2)), i(0)),
            ("1/gamma(x) @0", inv(f("gamma", vec![x])), i(0)),
            ("sqrt(x) @0", sqrt(x), i(0)),
            ("1/x @0", inv(x), i(0)),
            ("1/x^2 @0", p.pow(x, i(-2)), i(0)),
            ("exp(-x) @oo", f("exp", vec![neg(x)]), p.pos_infinity()),
        ];
        let dirs = [
            LimitDirection::Bidirectional,
            LimitDirection::Plus,
            LimitDirection::Minus,
        ];
        for (name, e, point) in cases {
            let e = simplify(e, &p).value;
            for dir in dirs {
                let Ok(r) = limit(e, x, point, dir, &p) else {
                    continue;
                };
                if is_pos_infinity(r, &p) || is_neg_infinity(r, &p) || !is_closed_arithmetic(r, &p)
                {
                    continue;
                }
                assert!(
                    constant_f64(r, &p).is_some(),
                    "{name} ({dir:?}) reported success with {}, which is not a finite real",
                    p.display(r)
                );
            }
        }
    }

    // ── the special-function basis at ±∞ ────────────────────────────────────

    fn at_infinity(src_fn: &str, sign: i32) -> (ExprPool, Result<ExprId, LimitError>) {
        let p = ExprPool::new();
        let x = p.symbol("x", Domain::Real);
        let e = p.func(src_fn, vec![x]);
        let point = if sign > 0 {
            p.pos_infinity()
        } else {
            neg_infinity(&p)
        };
        let r = limit(e, x, point, LimitDirection::Bidirectional, &p);
        (p, r)
    }

    /// The table itself, at both ends where both ends are real.
    #[test]
    fn special_basis_limits_match_dlmf() {
        for (name, sign, want) in [
            ("erf", 1, 1.0),
            ("erf", -1, -1.0),
            ("erfc", 1, 0.0),
            ("erfc", -1, 2.0),
            ("Si", 1, std::f64::consts::FRAC_PI_2),
            ("Si", -1, -std::f64::consts::FRAC_PI_2),
            ("Ci", 1, 0.0),
            ("Ei", -1, 0.0),
            ("fresnels", 1, 0.5),
            ("fresnels", -1, -0.5),
            ("fresnelc", 1, 0.5),
            ("fresnelc", -1, -0.5),
        ] {
            let (p, r) = at_infinity(name, sign);
            let v = r.unwrap_or_else(|e| panic!("lim {name} at {sign}∞: {e}"));
            // No binding for `pi`: `eval_f64` resolves it (Si(±∞) = ±π/2).
            let got = crate::eval::eval_f64(v, &p, &HashMap::new())
                .unwrap_or_else(|e| panic!("{} did not evaluate: {e}", p.display(v)));
            assert!(
                (got - want).abs() < 1e-12,
                "lim_{{x→{sign}∞}} {name}(x) = {want}, got {got}"
            );
        }
    }

    /// `Ci`, `Chi` and `li` have a branch cut on the negative reals and no real
    /// value there, so there is no real limit at `−∞` to report.  Inventing one
    /// would be reporting the real part of a complex number as if it were the
    /// answer.
    #[test]
    fn the_cut_functions_have_no_limit_at_minus_infinity() {
        for name in ["Ci", "Chi", "li"] {
            let (_, r) = at_infinity(name, -1);
            assert!(
                r.is_err(),
                "{name} has no real value on the negative reals; a limit at −∞ must not be invented"
            );
        }
    }

    /// The emitted antiderivatives are *products* — `1.2533…·erf(0.7071…·x)` —
    /// so the table alone is not enough; the algebra of limits has to reach
    /// through the `Mul`, and the `f64` coefficient inside the `erf` has to be
    /// read structurally (`lim 0.7071·x` is a case the general engine still
    /// cannot do).
    #[test]
    fn a_scaled_erf_product_reaches_its_limit() {
        let p = ExprPool::new();
        let x = p.symbol("x", Domain::Real);
        let inner = p.mul(vec![p.float(std::f64::consts::FRAC_1_SQRT_2, 53), x]);
        let outer = (std::f64::consts::PI / 2.0).sqrt();
        let e = p.mul(vec![p.float(outer, 53), p.func("erf", vec![inner])]);
        let v = limit(e, x, p.pos_infinity(), LimitDirection::Bidirectional, &p).expect("limit");
        let got = crate::eval::eval_f64(v, &p, &HashMap::new()).expect("value");
        assert!((got - outer).abs() < 1e-12, "got {got}");
    }

    /// `lim_{x→−∞} x·exp(−x²) = 0`.  The `x ↦ −1/t` substitution cannot do
    /// this — it produces `−exp(−t⁻²)/t`, which has no Taylor expansion at `0`
    /// — and it is the limit `∫_{-∞}^{∞} x²·exp(−x²) dx` needs at its lower
    /// bound.  The reflection to `+∞`, where Gruntz runs, settles it.
    #[test]
    fn the_reflection_fallback_reaches_a_gruntz_only_limit_at_minus_infinity() {
        let p = ExprPool::new();
        let x = p.symbol("x", Domain::Real);
        let e = p.mul(vec![
            x,
            p.func(
                "exp",
                vec![p.mul(vec![p.integer(-1_i32), p.pow(x, p.integer(2_i32))])],
            ),
        ]);
        let v = limit(e, x, neg_infinity(&p), LimitDirection::Bidirectional, &p).expect("0");
        assert_eq!(v, p.integer(0_i32));
    }

    /// The fallback must not turn a limit that does not exist into one that
    /// does: `lim_{x→−∞} sin x` has no value, from either direction of
    /// approach, and the reflection is the identity on it.
    #[test]
    fn the_reflection_fallback_does_not_invent_a_missing_limit() {
        let p = ExprPool::new();
        let x = p.symbol("x", Domain::Real);
        let e = p.func("sin", vec![x]);
        assert!(limit(e, x, neg_infinity(&p), LimitDirection::Bidirectional, &p).is_err());
    }

    /// `∞ − ∞` and `∞ · 0` are exactly what the finiteness requirement in
    /// `try_special_basis_algebra` exists to refuse: `Ei(x) − Shi(x)` has both
    /// terms diverging at `+∞` and the rule must decline rather than subtract
    /// two infinities.
    #[test]
    fn the_algebra_rule_declines_an_indeterminate_difference() {
        let p = ExprPool::new();
        let x = p.symbol("x", Domain::Real);
        let e = p.add(vec![
            p.func("Ei", vec![x]),
            p.mul(vec![p.integer(-1_i32), p.func("Shi", vec![x])]),
        ]);
        assert!(try_special_basis_algebra(
            e,
            x,
            p.pos_infinity(),
            LimitDirection::Bidirectional,
            &p,
            &mut LimitCtx::for_limit(&p, MAX_LIMIT_POOL_GROWTH),
            0
        )
        .unwrap()
        .is_none());
    }

    /// `(sin(tan x) − tan(sin x))/x⁷ → −1/30`. Both symbolic routes found it;
    /// the numeric refutation check then sampled the quotient at `x = 10⁻³`,
    /// `10⁻⁴`, where the numerator `−x⁷/30` is far below one ulp of either
    /// term, saw it settle on `0.0`, and refused the right answer.
    #[test]
    fn a_cancellation_below_one_ulp_does_not_refute_the_limit() {
        let p = ExprPool::new();
        let x = p.symbol("x", Domain::Real);
        let st = p.func("sin", vec![p.func("tan", vec![x])]);
        let ts = p.func("tan", vec![p.func("sin", vec![x])]);
        let num = p.add(vec![st, p.mul(vec![p.integer(-1), ts])]);
        let e = p.mul(vec![num, p.pow(x, p.integer(-7))]);
        for dir in [
            LimitDirection::Bidirectional,
            LimitDirection::Plus,
            LimitDirection::Minus,
        ] {
            let l = limit(e, x, p.integer(0), dir, &p).unwrap();
            assert_eq!(l, p.rational(-1, 30), "{dir:?}: {}", p.display(l));
        }
        // The guard drops only samples that are provably noise.
        assert!(!sample_is_resolved(e, x, 1e-3, &p));
        assert!(sample_is_resolved(e, x, 1e-1, &p));
        let c = p.add(vec![p.func("cos", vec![x]), p.integer(-1)]);
        let q = p.mul(vec![c, p.pow(x, p.integer(-2))]);
        assert!(sample_is_resolved(q, x, 1e-4, &p));
    }

    /// The guard must not blunt the check it guards: `x/|x|` has no two-sided
    /// limit, and its samples are exact.
    #[test]
    fn the_refutation_check_still_refutes_a_sign_jump() {
        let p = ExprPool::new();
        let x = p.symbol("x", Domain::Real);
        let e = p.mul(vec![x, p.pow(p.func("abs", vec![x]), p.integer(-1))]);
        assert!(numeric_evidence_contradicts(
            e,
            x,
            p.integer(0),
            LimitDirection::Bidirectional,
            p.integer(0),
            &p
        ));
    }
}

// ---------------------------------------------------------------------------
// Kani bounded model checking (see TESTING.md § 7)
// ---------------------------------------------------------------------------

#[cfg(kani)]
mod verification {
    use super::{lcm_small, MAX_PUISEUX_INDEX};

    /// Every accumulator `a` the caller can hold (`1 <= a <= 12`) and every
    /// `u32` root index `b`: a `Some(l)` is a genuine common multiple within
    /// the Puiseux cap — no wrapped product passes the screen.
    #[kani::proof]
    #[kani::unwind(8)]
    fn lcm_small_no_wrap_full_width() {
        let a: u32 = kani::any_where(|a: &u32| *a >= 1 && *a <= MAX_PUISEUX_INDEX);
        let b: u32 = kani::any();
        if let Some(l) = lcm_small(a, b) {
            assert!(l <= MAX_PUISEUX_INDEX);
            assert!(l >= 1 && l % a == 0 && l % b == 0);
        }
    }
}

/// G6: `r^n` with a parameter base whose sign and size the assumptions fix.
#[cfg(test)]
mod parameter_base_power_tests {
    use super::*;
    use crate::kernel::expr::PredicateKind;
    use crate::kernel::Domain;
    use crate::simplify::{enter_assumptions, AssumptionContext};

    #[test]
    fn geometric_partial_sum_tends_to_its_steady_state() {
        let pool = ExprPool::new();
        let r = pool.symbol("r", Domain::Real);
        let n = pool.symbol("n", Domain::Real);
        let (zero, one, m1) = (pool.integer(0), pool.integer(1), pool.integer(-1));
        let r_n = pool.pow(r, n);
        // Unknown sign: still refused (the value depends on r).
        assert!(limit(
            r_n,
            n,
            pool.pos_infinity(),
            LimitDirection::Bidirectional,
            &pool
        )
        .is_err());
        let mut ctx = AssumptionContext::new();
        ctx.refine(pool.predicate(PredicateKind::Gt, vec![r, zero]), &pool)
            .unwrap();
        ctx.refine(pool.predicate(PredicateKind::Lt, vec![r, one]), &pool)
            .unwrap();
        let _g = enter_assumptions(&ctx, &pool);
        let l = limit(
            r_n,
            n,
            pool.pos_infinity(),
            LimitDirection::Bidirectional,
            &pool,
        )
        .unwrap();
        assert_eq!(l, zero);
        // (r^n − 1)/(r − 1) → 1/(1 − r)
        let partial = pool.mul(vec![
            pool.add(vec![r_n, m1]),
            pool.pow(pool.add(vec![r, m1]), m1),
        ]);
        let l = limit(
            partial,
            n,
            pool.pos_infinity(),
            LimitDirection::Bidirectional,
            &pool,
        )
        .unwrap();
        let mut env = std::collections::HashMap::new();
        env.insert(r, 0.25);
        let got = crate::jit::eval_interp(l, &env, &pool).unwrap();
        assert!((got - 1.0 / 0.75).abs() < 1e-12, "{}", pool.display(l));
    }

    #[test]
    fn atan_at_infinity_is_half_pi() {
        let pool = ExprPool::new();
        let x = pool.symbol("x", crate::kernel::Domain::Real);
        let inf = pool.pos_infinity();
        let ninf = pool.mul(vec![pool.integer(-1_i32), inf]);
        let env = std::collections::HashMap::new();
        for (arg, point, want) in [
            (x, inf, std::f64::consts::FRAC_PI_2),
            (x, ninf, -std::f64::consts::FRAC_PI_2),
            (
                pool.add(vec![
                    pool.mul(vec![pool.integer(2_i32), x]),
                    pool.integer(1_i32),
                ]),
                inf,
                std::f64::consts::FRAC_PI_2,
            ),
            (
                pool.mul(vec![pool.integer(-3_i32), x]),
                inf,
                -std::f64::consts::FRAC_PI_2,
            ),
        ] {
            let e = pool.func("atan", vec![arg]);
            let l = limit(e, x, point, LimitDirection::Bidirectional, &pool).unwrap();
            let v = crate::eval::eval_f64(l, &pool, &env).unwrap();
            assert!(
                (v - want).abs() < 1e-15,
                "{} → {}",
                pool.display(e),
                pool.display(l)
            );
        }
    }
}
