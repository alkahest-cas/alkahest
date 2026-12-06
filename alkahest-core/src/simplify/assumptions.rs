//! Explicit, conservative assumptions for condition-gated simplification.

use super::idmap::IdSet;
use crate::deriv::SideCondition;
use crate::errors::AlkahestError;
use crate::kernel::expr::PredicateKind;
use crate::kernel::{Domain, ExprData, ExprId, ExprPool};
use crate::logic::{satisfiable, Satisfiability};
use crate::simplify::{rules_for_config, simplify_with, SimplifyConfig};
use crate::DerivedExpr;

/// A contradiction in an explicit assumption context.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AssumptionError {
    /// The asserted predicate contradicts the context's supported arithmetic facts.
    Contradiction,
}

impl std::fmt::Display for AssumptionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Contradiction => write!(f, "assumption contradicts the current context"),
        }
    }
}

impl std::error::Error for AssumptionError {}

impl AlkahestError for AssumptionError {
    fn code(&self) -> &'static str {
        "E-SIMPLIFY-001"
    }

    fn remediation(&self) -> Option<&'static str> {
        Some("remove the conflicting refinement or create a separate AssumptionContext")
    }
}

/// User-provided predicates plus the small set of facts safe to use in rewrites.
///
/// Only positivity and non-zero facts are normalized. Other predicates are
/// retained for contradiction checks but do not authorize a simplification.
#[derive(Debug, Clone, Default)]
pub struct AssumptionContext {
    predicates: Vec<ExprId>,
    facts: Vec<SideCondition>,
}

impl AssumptionContext {
    /// Create an empty context.
    pub fn new() -> Self {
        Self::default()
    }

    /// All predicates explicitly supplied to this context.
    pub fn predicates(&self) -> &[ExprId] {
        &self.predicates
    }

    /// Facts that the conditional simplifier may use.
    pub fn facts(&self) -> &[SideCondition] {
        &self.facts
    }

    /// Add a predicate atomically.
    ///
    /// A definitive `Unsat` result rejects the predicate and leaves this context
    /// unchanged. `Unknown` is retained as provenance but grants no rewrite fact.
    pub fn refine(&mut self, predicate: ExprId, pool: &ExprPool) -> Result<(), AssumptionError> {
        let mut predicates = self.predicates.clone();
        predicates.push(predicate);
        let conjunction = if predicates.len() == 1 {
            predicate
        } else {
            pool.predicate(PredicateKind::And, predicates.clone())
        };
        if matches!(satisfiable(conjunction, pool), Satisfiability::Unsat) {
            return Err(AssumptionError::Contradiction);
        }

        self.predicates = predicates;
        for fact in normalize_predicate(predicate, pool) {
            push_unique(&mut self.facts, fact);
        }
        Ok(())
    }

    /// Simplify under this explicit context.
    ///
    /// Static symbol domains in the expression are added as facts for this call.
    pub fn simplify(&self, expr: ExprId, pool: &ExprPool) -> DerivedExpr<ExprId> {
        let mut facts = self.facts.clone();
        collect_static_domain_facts(expr, pool, &mut facts);
        let config = SimplifyConfig {
            assumptions: facts,
            ..SimplifyConfig::default()
        };
        let rules = rules_for_config(&config);
        simplify_with(expr, pool, &rules, config)
    }
}

/// Simplify using explicit assumptions without exposing the context internals.
pub fn simplify_with_assumptions(
    expr: ExprId,
    pool: &ExprPool,
    assumptions: &AssumptionContext,
) -> DerivedExpr<ExprId> {
    assumptions.simplify(expr, pool)
}

// ---------------------------------------------------------------------------
// Ambient assumption scope
// ---------------------------------------------------------------------------
//
// An [`AssumptionContext`] is a value the caller threads into the one call that
// wants it, which works for [`AssumptionContext::simplify`] and for `solve`,
// because the caller talks to those directly. It does not work for a fact that
// only a *sub*-engine needs: `integrate(exp(-k·t), t, 0, ∞)` bottoms out in
// `lim_{t→∞}` sixteen frames down, and threading an `&AssumptionContext`
// through every intermediate signature would be a breaking change to most of
// this crate's public surface for the benefit of one leaf.
//
// So the scope is ambient and thread-local, exactly like [`crate::budget`]:
// `alkahest.context(assumptions=…)` pushes a frame for the duration of its
// `with` block and every engine on that thread can consult it. The asymmetry
// noted in ARCHITECTURE.md applies here too — the stack is per-thread, so a
// `rayon` worker does not inherit its parent's assumptions and will simply
// refuse for want of a fact rather than answer with one it cannot see.
//
// # Why the frame records a pool address
//
// An `ExprId` is an index into one `ExprPool` and means something different in
// another. A frame therefore records the address of the pool its predicates
// were interned in, and a query against any other pool ignores it. The address
// is never dereferenced — it is compared, and nothing else — and
// [`enter_assumptions`] borrows the pool for the guard's lifetime, so the
// address cannot be recycled while a frame that mentions it is live.

use std::cell::RefCell;
use std::marker::PhantomData;

/// A sign established by the ambient assumptions (or by structure).
///
/// Deliberately three-valued and wrapped in an `Option` at every use site:
/// `None` means *unknown*, which is a different claim from
/// [`Sign::Zero`], and conflating the two is how a limit engine ends up
/// guessing `+∞` for `lim_{x→∞} k·x`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sign {
    /// Strictly less than zero.
    Negative,
    /// Exactly zero.
    Zero,
    /// Strictly greater than zero.
    Positive,
}

impl Sign {
    /// `-1`, `0`, `1` — the encoding the older `structural_sign` helpers use.
    pub fn to_i8(self) -> i8 {
        match self {
            Sign::Negative => -1,
            Sign::Zero => 0,
            Sign::Positive => 1,
        }
    }

    fn of_ordering(ord: std::cmp::Ordering) -> Sign {
        match ord {
            std::cmp::Ordering::Less => Sign::Negative,
            std::cmp::Ordering::Equal => Sign::Zero,
            std::cmp::Ordering::Greater => Sign::Positive,
        }
    }

    fn negate(self) -> Sign {
        match self {
            Sign::Negative => Sign::Positive,
            Sign::Zero => Sign::Zero,
            Sign::Positive => Sign::Negative,
        }
    }
}

struct AmbientFrame {
    /// Identifies the frame to the [`AssumptionScope`] that pushed it.
    id: u64,
    /// Address of the pool `predicates` were interned in. Compared, never read.
    pool: usize,
    /// Shared, so handing the frame to a worker thread copies a pointer.
    predicates: std::sync::Arc<[ExprId]>,
}

thread_local! {
    static AMBIENT: RefCell<Vec<AmbientFrame>> = const { RefCell::new(Vec::new()) };
    static NEXT_FRAME_ID: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

fn next_frame_id() -> u64 {
    NEXT_FRAME_ID.with(|n| {
        let id = n.get();
        n.set(id + 1);
        id
    })
}

/// RAII handle for one ambient assumption frame.
///
/// Not `Send`: the frame lives on a thread-local stack and must be dropped on
/// the thread that pushed it, the same contract [`crate::budget::BudgetGuard`]
/// carries. Dropping it removes the frame it pushed, even when scopes are
/// dropped out of order.
pub struct AssumptionScope {
    id: u64,
    _not_send: PhantomData<*const ()>,
}

impl Drop for AssumptionScope {
    fn drop(&mut self) {
        AMBIENT.with(|s| {
            let mut s = s.borrow_mut();
            if let Some(i) = s.iter().rposition(|f| f.id == self.id) {
                s.remove(i);
            }
        });
    }
}

/// Every ambient frame of the current thread, for a thread it hands work to
/// (see [`crate::thread_context`]).
#[derive(Clone, Default)]
pub(crate) struct AmbientSnapshot {
    frames: Vec<(usize, std::sync::Arc<[ExprId]>)>,
}

/// The ambient stack an [`AmbientSnapshot::enter`] replaced; put back on drop.
pub(crate) struct AmbientScope {
    saved: Vec<AmbientFrame>,
    _not_send: PhantomData<*const ()>,
}

impl AmbientSnapshot {
    pub(crate) fn capture() -> Self {
        AmbientSnapshot {
            frames: AMBIENT.with(|s| {
                s.borrow()
                    .iter()
                    .map(|f| (f.pool, f.predicates.clone()))
                    .collect()
            }),
        }
    }

    /// Make the captured frames the current thread's *whole* ambient stack —
    /// an empty capture included — until the returned scope is dropped. A
    /// worker may be running another call's job underneath (rayon work
    /// stealing), and that call's assumptions must not show through.
    pub(crate) fn enter(&self) -> AmbientScope {
        let frames: Vec<AmbientFrame> = self
            .frames
            .iter()
            .map(|(pool, predicates)| AmbientFrame {
                id: next_frame_id(),
                pool: *pool,
                predicates: predicates.clone(),
            })
            .collect();
        AmbientScope {
            saved: AMBIENT.with(|s| std::mem::replace(&mut *s.borrow_mut(), frames)),
            _not_send: PhantomData,
        }
    }
}

impl Drop for AmbientScope {
    fn drop(&mut self) {
        let saved = std::mem::take(&mut self.saved);
        AMBIENT.with(|s| *s.borrow_mut() = saved);
    }
}

/// Make `assumptions` visible to every engine on this thread until the
/// returned guard is dropped.
///
/// `pool` must be the pool `assumptions`' predicates were interned in; queries
/// made against a different pool ignore this frame.
pub fn enter_assumptions(assumptions: &AssumptionContext, pool: &ExprPool) -> AssumptionScope {
    let id = next_frame_id();
    AMBIENT.with(|s| {
        s.borrow_mut().push(AmbientFrame {
            id,
            pool: pool as *const ExprPool as usize,
            predicates: assumptions.predicates().into(),
        })
    });
    AssumptionScope {
        id,
        _not_send: PhantomData,
    }
}

/// `true` when some ambient frame on this thread was entered with `pool`.
///
/// The hot-path escape hatch: every query below is a no-op without one, and
/// this is a single thread-local read.
pub fn ambient_assumptions_active(pool: &ExprPool) -> bool {
    let addr = pool as *const ExprPool as usize;
    AMBIENT.with(|s| s.borrow().iter().any(|f| f.pool == addr))
}

/// Symbols the ambient scope asserts are exactly equal to a numeric constant.
///
/// Returned as `(symbol, value)` pairs so a caller can substitute them before
/// doing any analysis. Only equalities against a literal are reported: they are
/// the only ones for which substitution is unconditionally sound and
/// terminating.
pub fn ambient_equalities(pool: &ExprPool) -> Vec<(ExprId, ExprId)> {
    let addr = pool as *const ExprPool as usize;
    let mut out: Vec<(ExprId, ExprId)> = Vec::new();
    AMBIENT.with(|s| {
        for frame in s.borrow().iter().filter(|f| f.pool == addr) {
            for &p in frame.predicates.iter() {
                collect_equalities(p, pool, &mut out);
            }
        }
    });
    out
}

fn collect_equalities(predicate: ExprId, pool: &ExprPool, out: &mut Vec<(ExprId, ExprId)>) {
    let ExprData::Predicate { kind, args } = pool.get(predicate) else {
        return;
    };
    match kind {
        PredicateKind::And => {
            for &part in &args {
                collect_equalities(part, pool, out);
            }
        }
        PredicateKind::Eq if args.len() == 2 => {
            let is_sym = |e: ExprId| matches!(pool.get(e), ExprData::Symbol { .. });
            let is_num = |e: ExprId| {
                matches!(
                    pool.get(e),
                    ExprData::Integer(_) | ExprData::Rational(_) | ExprData::Float(_)
                )
            };
            if is_sym(args[0]) && is_num(args[1]) {
                out.push((args[0], args[1]));
            } else if is_num(args[0]) && is_sym(args[1]) {
                out.push((args[1], args[0]));
            }
        }
        _ => {}
    }
}

/// The sign of `expr`, as far as structure and the ambient assumptions
/// establish it. `None` means *not established* — never *zero*.
///
/// Composition is the usual sign algebra, and every rule is conservative: a
/// factor of unknown sign makes the product unknown, and a sum is only decided
/// when every summand agrees. Callers that used to fall back to a guess when
/// this returns `None` must refuse instead; that guess is the defect this
/// function exists to remove.
pub fn assumed_sign(expr: ExprId, pool: &ExprPool) -> Option<Sign> {
    assumed_sign_at(expr, pool, 0)
}

/// Bound on how deep the sign algebra recurses. A sign is decided by the
/// leading structure of an expression; anything this far down is a coefficient
/// the caller is better off refusing than exploring.
const MAX_SIGN_DEPTH: u32 = 24;

fn assumed_sign_at(expr: ExprId, pool: &ExprPool, depth: u32) -> Option<Sign> {
    if depth > MAX_SIGN_DEPTH {
        return None;
    }
    // A stated fact about this exact expression wins outright: the user said so.
    if let Some(s) = stated_sign(expr, pool) {
        return Some(s);
    }
    match pool.get(expr) {
        ExprData::Integer(n) => Some(Sign::of_ordering(n.0.cmp(&rug::Integer::ZERO))),
        ExprData::Rational(r) => Some(Sign::of_ordering(r.0.cmp0())),
        // The sign of the `rug` value itself: `to_f64` flushes a float past
        // the `f64` exponent range (`1e-400` at any precision) to zero, and
        // this used to report such a float as `Sign::Zero`.
        ExprData::Float(f) => {
            if !f.inner.is_finite() {
                return None;
            }
            Some(Sign::of_ordering(f.inner.cmp0()?))
        }
        ExprData::Symbol {
            domain: Domain::Positive,
            ..
        } => Some(Sign::Positive),
        ExprData::Symbol { .. } => None,
        ExprData::Mul(xs) => {
            let mut sign = Sign::Positive;
            for x in xs {
                match assumed_sign_at(x, pool, depth + 1)? {
                    Sign::Zero => return Some(Sign::Zero),
                    Sign::Negative => sign = sign.negate(),
                    Sign::Positive => {}
                }
            }
            Some(sign)
        }
        ExprData::Add(xs) => {
            let mut sign: Option<Sign> = None;
            let mut decided = true;
            for &x in &xs {
                let Some(s) = assumed_sign_at(x, pool, depth + 1) else {
                    decided = false;
                    break;
                };
                match (sign, s) {
                    (_, Sign::Zero) => {}
                    (None, s) => sign = Some(s),
                    (Some(a), b) if a == b => {}
                    _ => {
                        decided = false;
                        break;
                    }
                }
            }
            if decided {
                return sign.or(Some(Sign::Zero));
            }
            // `c + t` with `c` a literal: decided by a stated numeric bound on
            // `t` — `1 − r` is positive under `r < 1` although neither summand
            // has a sign of its own.
            offset_sign(&xs, pool)
        }
        ExprData::Pow { base, exp } => {
            let base_sign = assumed_sign_at(base, pool, depth + 1);
            // An even integer power is non-negative whatever the base is, and
            // strictly positive once the base is known non-zero.
            if let ExprData::Integer(n) = pool.get(exp) {
                if n.0.is_even() {
                    return match base_sign {
                        Some(Sign::Zero) => Some(Sign::Zero),
                        Some(_) => Some(Sign::Positive),
                        // A base of unknown sign may still be *zero*, and `0² = 0`
                        // is not positive. `≥ 0` is not a sign, so say nothing. A
                        // caller that separately knows the base is non-zero can
                        // take the stronger step itself.
                        None => None,
                    };
                }
                // An odd power preserves the base's sign; `x^{-1}` too.
                return base_sign;
            }
            // A positive base raised to anything real stays positive — and
            // only to something real: `2^i` is not a positive number.
            match base_sign {
                Some(Sign::Positive) if provably_real(exp, pool, depth + 1) => Some(Sign::Positive),
                _ => None,
            }
        }
        ExprData::Func { name, args } => match name.as_str() {
            // Positive on the real line only: `exp(iπ) = −1`, `cosh(iπ) = −1`.
            "exp" | "cosh" if args.len() == 1 && provably_real(args[0], pool, depth + 1) => {
                Some(Sign::Positive)
            }
            // `log x` has the sign of `x − 1`, for a real `x > 0`.
            "log" | "ln" if args.len() == 1 => {
                let shifted = pool.add(vec![args[0], pool.integer(-1_i32)]);
                match assumed_sign_at(shifted, pool, depth + 1)? {
                    // `x > 1` already makes the argument positive.
                    Sign::Positive => Some(Sign::Positive),
                    Sign::Zero => Some(Sign::Zero),
                    Sign::Negative => match assumed_sign_at(args[0], pool, depth + 1)? {
                        Sign::Positive => Some(Sign::Negative),
                        _ => None,
                    },
                }
            }
            "abs" if args.len() == 1 => match assumed_sign_at(args[0], pool, depth + 1) {
                Some(Sign::Zero) => Some(Sign::Zero),
                Some(_) => Some(Sign::Positive),
                None => None,
            },
            "sqrt" | "cbrt" if args.len() == 1 => assumed_sign_at(args[0], pool, depth + 1),
            _ => None,
        },
        _ => None,
    }
}

/// Whether `expr` is certainly a real number (`false` = not established).
///
/// A decided sign is a proof of reality; otherwise the structure has to show
/// it: real literals, real-domain symbols, sums and products of reals, a real
/// base to an integer power, a positive base to a real power, and functions
/// that map the whole real line into ℝ.
fn provably_real(expr: ExprId, pool: &ExprPool, depth: u32) -> bool {
    if depth > MAX_SIGN_DEPTH {
        return false;
    }
    match pool.get(expr) {
        ExprData::Integer(_) | ExprData::Rational(_) => true,
        ExprData::Float(f) => f.inner.is_finite(),
        ExprData::Symbol { domain, .. } => {
            matches!(
                domain,
                Domain::Real | Domain::Integer | Domain::Positive | Domain::NonNegative
            ) || stated_sign(expr, pool).is_some()
        }
        ExprData::Add(xs) | ExprData::Mul(xs) => {
            xs.iter().all(|&x| provably_real(x, pool, depth + 1))
        }
        ExprData::Pow { base, exp } => {
            let int_exp = matches!(pool.get(exp), ExprData::Integer(_));
            (int_exp && provably_real(base, pool, depth + 1))
                || (assumed_sign_at(base, pool, depth + 1) == Some(Sign::Positive)
                    && provably_real(exp, pool, depth + 1))
        }
        ExprData::Func { name, args } => {
            matches!(
                name.as_str(),
                "exp" | "sin" | "cos" | "sinh" | "cosh" | "tanh" | "atan" | "abs" | "erf"
            ) && args.len() == 1
                && provably_real(args[0], pool, depth + 1)
        }
        _ => false,
    }
}

/// Non-strict sign facts about `expr` stated by the ambient frames or its
/// static domain: `(≥ 0 established, ≤ 0 established)`.
///
/// [`assumed_sign`] reports only *strict* signs, which is right for its
/// callers; the real-form rewrite also needs `a ≥ 0` (to write `√(a²) = a`),
/// and reads it here. Only literal bounds are consulted, exactly as for the
/// strict case.
pub(crate) fn assumed_weak_sign(expr: ExprId, pool: &ExprPool) -> (bool, bool) {
    let (lower, upper) = numeric_bounds(expr, pool, 0);
    let nonneg = lower.is_some_and(|(l, _)| l >= 0);
    let nonpos = upper.is_some_and(|(u, _)| u <= 0);
    (nonneg, nonpos)
}

/// A literal-valued bound: `(value, strict)`.
type Bound = (rug::Rational, bool);

/// The tightest lower and upper bounds the ambient frames (and `subject`'s
/// static domain) state for `subject` against **numeric literals**.
///
/// Only `subject OP c` / `c OP subject` with `c` an integer or rational
/// literal is read, plus `a·s` for a literal `a` (bounds of `s`, scaled and
/// flipped when `a < 0`). Each such reading is exact, so the bounds are facts;
/// anything else contributes nothing.
fn numeric_bounds(subject: ExprId, pool: &ExprPool, depth: u32) -> (Option<Bound>, Option<Bound>) {
    let mut lower: Option<Bound> = None;
    let mut upper: Option<Bound> = None;
    if depth > MAX_SIGN_DEPTH {
        return (lower, upper);
    }
    let tighten_lower = |cur: &mut Option<Bound>, b: Bound| {
        let better = match cur {
            None => true,
            Some((v, strict)) => b.0 > *v || (b.0 == *v && b.1 && !*strict),
        };
        if better {
            *cur = Some(b);
        }
    };
    let tighten_upper = |cur: &mut Option<Bound>, b: Bound| {
        let better = match cur {
            None => true,
            Some((v, strict)) => b.0 < *v || (b.0 == *v && b.1 && !*strict),
        };
        if better {
            *cur = Some(b);
        }
    };
    if let ExprData::Symbol { domain, .. } = pool.get(subject) {
        match domain {
            Domain::Positive => tighten_lower(&mut lower, (rug::Rational::new(), true)),
            Domain::NonNegative => tighten_lower(&mut lower, (rug::Rational::new(), false)),
            _ => {}
        }
    }
    let addr = pool as *const ExprPool as usize;
    let mut stated: Vec<(PredicateKind, rug::Rational)> = Vec::new();
    AMBIENT.with(|s| {
        for frame in s.borrow().iter().filter(|f| f.pool == addr) {
            for &p in frame.predicates.iter() {
                collect_literal_comparisons(p, subject, pool, &mut stated);
            }
        }
    });
    for (kind, c) in stated {
        match kind {
            PredicateKind::Gt => tighten_lower(&mut lower, (c, true)),
            PredicateKind::Ge => tighten_lower(&mut lower, (c, false)),
            PredicateKind::Lt => tighten_upper(&mut upper, (c, true)),
            PredicateKind::Le => tighten_upper(&mut upper, (c, false)),
            PredicateKind::Eq => {
                tighten_lower(&mut lower, (c.clone(), false));
                tighten_upper(&mut upper, (c, false));
            }
            _ => {}
        }
    }
    // `a·s` with a literal `a`: scale the bounds of `s`.
    if let ExprData::Mul(xs) = pool.get(subject) {
        if xs.len() == 2 {
            let (a, s) = match (literal_rational(xs[0], pool), literal_rational(xs[1], pool)) {
                (Some(a), None) => (a, xs[1]),
                (None, Some(a)) => (a, xs[0]),
                _ => return (lower, upper),
            };
            if a != 0 {
                let (lo_s, hi_s) = numeric_bounds(s, pool, depth + 1);
                let scale = |b: Bound| (b.0 * a.clone(), b.1);
                if a > 0 {
                    if let Some(b) = lo_s {
                        tighten_lower(&mut lower, scale(b));
                    }
                    if let Some(b) = hi_s {
                        tighten_upper(&mut upper, scale(b));
                    }
                } else {
                    if let Some(b) = hi_s {
                        tighten_lower(&mut lower, scale(b));
                    }
                    if let Some(b) = lo_s {
                        tighten_upper(&mut upper, scale(b));
                    }
                }
            }
        }
    }
    (lower, upper)
}

fn literal_rational(e: ExprId, pool: &ExprPool) -> Option<rug::Rational> {
    match pool.get(e) {
        ExprData::Integer(n) => Some(rug::Rational::from(n.0.clone())),
        ExprData::Rational(r) => Some(r.0.clone()),
        _ => None,
    }
}

/// `subject OP c` comparisons (oriented with `subject` on the left) that
/// `predicate` states against a numeric literal `c`.
fn collect_literal_comparisons(
    predicate: ExprId,
    subject: ExprId,
    pool: &ExprPool,
    out: &mut Vec<(PredicateKind, rug::Rational)>,
) {
    let ExprData::Predicate { kind, args } = pool.get(predicate) else {
        return;
    };
    if matches!(kind, PredicateKind::And) {
        for &part in &args {
            collect_literal_comparisons(part, subject, pool, out);
        }
        return;
    }
    if args.len() != 2 {
        return;
    }
    if args[0] == subject {
        if let Some(c) = literal_rational(args[1], pool) {
            out.push((kind, c));
        }
    } else if args[1] == subject {
        if let Some(c) = literal_rational(args[0], pool) {
            let flipped = match kind {
                PredicateKind::Lt => PredicateKind::Gt,
                PredicateKind::Le => PredicateKind::Ge,
                PredicateKind::Gt => PredicateKind::Lt,
                PredicateKind::Ge => PredicateKind::Le,
                other => other,
            };
            out.push((flipped, c));
        }
    }
}

/// The sign of `c + t` (the summands `xs`, exactly one literal `c` among
/// them) from a stated numeric bound on `t`: `t > −c` (or `t ≥ −c` with
/// `c ≠ …` strictness carried through) is positive, `t < −c` negative.
fn offset_sign(xs: &[ExprId], pool: &ExprPool) -> Option<Sign> {
    let mut c: Option<rug::Rational> = None;
    let mut rest: Vec<ExprId> = Vec::new();
    for &x in xs {
        match literal_rational(x, pool) {
            Some(v) if c.is_none() => c = Some(v),
            Some(_) => return None,
            None => rest.push(x),
        }
    }
    let c = c?;
    let t = match rest.len() {
        0 => return None,
        1 => rest[0],
        _ => pool.add(rest),
    };
    let (lower, upper) = numeric_bounds(t, pool, 0);
    if let Some((l, strict)) = lower {
        let v = l + c.clone();
        if v > 0 || (v == 0 && strict) {
            return Some(Sign::Positive);
        }
    }
    if let Some((u, strict)) = upper {
        let v = u + c;
        if v < 0 || (v == 0 && strict) {
            return Some(Sign::Negative);
        }
    }
    None
}

/// A sign asserted directly about `expr` by some ambient frame, or implied by
/// `expr`'s static [`Domain`].
fn stated_sign(expr: ExprId, pool: &ExprPool) -> Option<Sign> {
    if matches!(
        pool.get(expr),
        ExprData::Symbol {
            domain: Domain::Positive,
            ..
        }
    ) {
        return Some(Sign::Positive);
    }
    let addr = pool as *const ExprPool as usize;
    AMBIENT
        .with(|s| {
            for frame in s.borrow().iter().rev().filter(|f| f.pool == addr) {
                for &p in frame.predicates.iter() {
                    if let Some(sign) = sign_from_predicate(p, expr, pool) {
                        return Some(sign);
                    }
                }
            }
            None
        })
        .or_else(|| {
            // `r > 1/2` says `r` is positive although it is not a comparison
            // with zero; a literal bound on the right side of zero is a sign.
            if !ambient_assumptions_active(pool) {
                return None;
            }
            let (lower, upper) = numeric_bounds(expr, pool, 0);
            if let Some((l, strict)) = lower {
                if l > 0 || (l == 0 && strict) {
                    return Some(Sign::Positive);
                }
            }
            if let Some((u, strict)) = upper {
                if u < 0 || (u == 0 && strict) {
                    return Some(Sign::Negative);
                }
            }
            None
        })
}

/// The sign `predicate` states for `subject`, if it states one.
///
/// Only comparisons against literal zero are read. `a > b` with `b` non-zero
/// says nothing about `a`'s sign without also knowing `b`'s, and a partial
/// implementation of that inference is a worse answer than none.
fn sign_from_predicate(predicate: ExprId, subject: ExprId, pool: &ExprPool) -> Option<Sign> {
    let ExprData::Predicate { kind, args } = pool.get(predicate) else {
        return None;
    };
    if matches!(kind, PredicateKind::And) {
        return args
            .iter()
            .find_map(|&part| sign_from_predicate(part, subject, pool));
    }
    if args.len() != 2 {
        return None;
    }
    let (lhs, rhs) = (args[0], args[1]);
    // Orient the comparison so `subject` is on the left, mirroring the operator.
    let mirrored = |kind| match kind {
        PredicateKind::Lt => PredicateKind::Gt,
        PredicateKind::Le => PredicateKind::Ge,
        PredicateKind::Gt => PredicateKind::Lt,
        PredicateKind::Ge => PredicateKind::Le,
        other => other,
    };
    let kind = if lhs == subject && is_zero(rhs, pool) {
        kind
    } else if rhs == subject && is_zero(lhs, pool) {
        mirrored(kind)
    } else if is_difference_of(subject, lhs, rhs, pool) {
        // `a > b` says `a − b > 0`: the form a comparison of two rates takes
        // once it reaches the sign algebra (`k₂ − k₁` for `k₂ > k₁`).
        kind
    } else if is_difference_of(subject, rhs, lhs, pool) {
        mirrored(kind)
    } else {
        return None;
    };
    match kind {
        PredicateKind::Gt => Some(Sign::Positive),
        PredicateKind::Lt => Some(Sign::Negative),
        PredicateKind::Eq => Some(Sign::Zero),
        // `≥ 0` and `≤ 0` do not establish a *strict* sign, and `≠ 0` does not
        // establish a direction. Reporting one would be a guess.
        _ => None,
    }
}

fn normalize_predicate(predicate: ExprId, pool: &ExprPool) -> Vec<SideCondition> {
    let ExprData::Predicate { kind, args } = pool.get(predicate) else {
        return vec![];
    };
    match kind {
        PredicateKind::And => args
            .iter()
            .flat_map(|&part| normalize_predicate(part, pool))
            .collect(),
        PredicateKind::Gt if args.len() == 2 && is_zero(args[1], pool) => {
            vec![SideCondition::Positive(args[0])]
        }
        PredicateKind::Lt if args.len() == 2 && is_zero(args[0], pool) => {
            vec![SideCondition::Positive(args[1])]
        }
        PredicateKind::Ne if args.len() == 2 && is_zero(args[1], pool) => {
            vec![SideCondition::NonZero(args[0])]
        }
        PredicateKind::Ne if args.len() == 2 && is_zero(args[0], pool) => {
            vec![SideCondition::NonZero(args[1])]
        }
        _ => vec![],
    }
}

fn is_zero(expr: ExprId, pool: &ExprPool) -> bool {
    match pool.get(expr) {
        ExprData::Integer(value) => value.0 == 0,
        ExprData::Rational(value) => value.0 == 0,
        _ => false,
    }
}

/// `true` when `subject` is literally `a − b`: a two-term sum of `a` and
/// `−1·b`, in either order. Structural only — no `simplify` here, because
/// this runs inside the sign algebra that `simplify` itself consults.
fn is_difference_of(subject: ExprId, a: ExprId, b: ExprId, pool: &ExprPool) -> bool {
    if is_zero(a, pool) || is_zero(b, pool) {
        return false;
    }
    let ExprData::Add(xs) = pool.get(subject) else {
        return false;
    };
    if xs.len() != 2 {
        return false;
    }
    let is_neg_b = |e: ExprId| match pool.get(e) {
        ExprData::Mul(fs) if fs.len() == 2 => {
            let m1 = |f: ExprId| matches!(pool.get(f), ExprData::Integer(n) if n.0 == -1);
            (m1(fs[0]) && fs[1] == b) || (m1(fs[1]) && fs[0] == b)
        }
        _ => false,
    };
    (xs[0] == a && is_neg_b(xs[1])) || (xs[1] == a && is_neg_b(xs[0]))
}

fn push_unique(facts: &mut Vec<SideCondition>, fact: SideCondition) {
    if !facts.contains(&fact) {
        facts.push(fact);
    }
}

/// Walk `expr` and record rewrite facts implied by static symbol domains.
///
/// Only [`Domain::Positive`] (→ Positive + NonZero) and [`Domain::NonZero`] are
/// collected. Other domains do not authorize conditional rewrites.
///
/// # Why this is a worklist and not a recursion
///
/// [`super::engine::simplify_with`] calls this on the *result* of every
/// simplification, so it sees whatever the rules left behind — including an
/// expression the rules could not shrink, at whatever depth the caller built
/// it. As a recursion it descended one stack frame per level with nothing
/// bounding the descent, and running out of stack aborts the process rather
/// than raising anything a caller could catch. That put an abort back on the
/// path `crate::simplify::stack` exists to keep off it, one function later.
///
/// A walk that only *collects* has nothing to compose on the way back up, so
/// it needs no stack at all: the pending nodes live on the heap and depth
/// costs memory instead of stack. `pending` stays empty for an atom and never
/// allocates for one.
///
/// Children are pushed in reverse so popping yields them left to right: the
/// order facts land in `facts` is exactly what the recursion produced, and
/// this is a behaviour-preserving change rather than merely an equivalent one.
///
/// # Why each interior node is expanded once
///
/// The pool is a DAG, and a walk that re-enters a shared subtree every time a
/// parent reaches it visits it once per *path* rather than once per node — a
/// Chebyshev-style recurrence `T(n+1) = 2x·T(n) − T(n−1)`, where every `T(k)`
/// has two parents, has `O(n)` nodes and `O(fib(n))` paths.  Every `simplify`
/// ends here, so re-simplifying an already-simplified 104-node expression of
/// that shape took 726 ms at `n = 34`, nearly all of it in this walk.
/// `expanded` makes the walk linear in the number of distinct nodes.
///
/// Skipping a revisit cannot change `facts`: a node's facts depend on the node
/// alone, its first visit already pushed them, and [`push_unique`] would have
/// discarded a second copy — so the order is still the first-occurrence
/// pre-order the recursion produced.  Only interior nodes are recorded: a leaf
/// is cheaper to re-read than to hash.
///
/// # Why most calls return immediately
///
/// The pool records, per node, whether its subtree holds any `Positive` or
/// `NonZero` symbol at all ([`ExprPool::has_static_domain_fact`]).  A subtree
/// without one contributes no fact, so it is skipped whole — and for the
/// common expression with no such symbol anywhere the walk ends at the root.
pub(crate) fn collect_static_domain_facts(
    expr: ExprId,
    pool: &ExprPool,
    facts: &mut Vec<SideCondition>,
) {
    let mut pending: Vec<ExprId> = Vec::new();
    let mut expanded = IdSet::default();
    let mut current = expr;
    loop {
        pool.with(current, |data| match data {
            _ if !pool.has_static_domain_fact(current) => {}
            ExprData::Integer(_) | ExprData::Rational(_) | ExprData::Float(_) => {}
            ExprData::Symbol { domain, .. } => match domain {
                Domain::Positive => {
                    push_unique(facts, SideCondition::Positive(current));
                    push_unique(facts, SideCondition::NonZero(current));
                }
                Domain::NonZero => push_unique(facts, SideCondition::NonZero(current)),
                _ => {}
            },
            // Already expanded: every child is queued or done, so nothing
            // below it can add a fact the first visit did not.
            _ if !expanded.insert(current) => {}
            ExprData::Add(args)
            | ExprData::Mul(args)
            | ExprData::Func { args, .. }
            | ExprData::Predicate { args, .. } => pending.extend(args.iter().rev()),
            ExprData::Pow { base, exp } => pending.extend([*exp, *base]),
            ExprData::Piecewise { branches, default } => {
                pending.push(*default);
                for (condition, value) in branches.iter().rev() {
                    pending.extend([*value, *condition]);
                }
            }
            ExprData::Forall { var, body } | ExprData::Exists { var, body } => {
                pending.extend([*body, *var]);
            }
            ExprData::BigO(arg) => pending.push(*arg),
            ExprData::RootSum { poly, var, body } => {
                pending.extend([*body, *var, *poly]);
            }
        });
        match pending.pop() {
            Some(next) => current = next,
            None => return,
        }
    }
}

/// [`collect_static_domain_facts`] as it was before it kept a visited set —
/// one visit per *path* — kept as the oracle for the differential tests.
#[cfg(test)]
pub(crate) fn collect_static_domain_facts_reference(
    expr: ExprId,
    pool: &ExprPool,
    facts: &mut Vec<SideCondition>,
) {
    let mut pending: Vec<ExprId> = Vec::new();
    let mut current = expr;
    loop {
        pool.with(current, |data| match data {
            ExprData::Symbol { domain, .. } => match domain {
                Domain::Positive => {
                    push_unique(facts, SideCondition::Positive(current));
                    push_unique(facts, SideCondition::NonZero(current));
                }
                Domain::NonZero => push_unique(facts, SideCondition::NonZero(current)),
                _ => {}
            },
            ExprData::Add(args)
            | ExprData::Mul(args)
            | ExprData::Func { args, .. }
            | ExprData::Predicate { args, .. } => pending.extend(args.iter().rev()),
            ExprData::Pow { base, exp } => pending.extend([*exp, *base]),
            ExprData::Piecewise { branches, default } => {
                pending.push(*default);
                for (condition, value) in branches.iter().rev() {
                    pending.extend([*value, *condition]);
                }
            }
            ExprData::Forall { var, body } | ExprData::Exists { var, body } => {
                pending.extend([*body, *var]);
            }
            ExprData::BigO(arg) => pending.push(*arg),
            ExprData::RootSum { poly, var, body } => {
                pending.extend([*body, *var, *poly]);
            }
            ExprData::Integer(_) | ExprData::Rational(_) | ExprData::Float(_) => {}
        });
        match pending.pop() {
            Some(next) => current = next,
            None => return,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `exp`, `cosh` and `b^e` (`b > 0`) are positive only on real arguments:
    /// `exp(iπ) = cosh(iπ) = −1` and `2^i` is not real. These used to be
    /// reported `Positive` whatever the argument.
    #[test]
    fn exp_and_cosh_are_positive_only_on_real_arguments() {
        let pool = ExprPool::new();
        let x = pool.symbol("x", Domain::Real);
        let z = pool.symbol("z", Domain::Complex);
        let w = pool.symbol("w", Domain::NonZero);
        let i = pool.imaginary_unit();
        for f in ["exp", "cosh"] {
            assert_eq!(
                assumed_sign(pool.func(f, vec![x]), &pool),
                Some(Sign::Positive)
            );
            let real_arg = pool.add(vec![
                pool.func("sin", vec![x]),
                pool.pow(x, pool.integer(2_i32)),
            ]);
            assert_eq!(
                assumed_sign(pool.func(f, vec![real_arg]), &pool),
                Some(Sign::Positive)
            );
            for bad in [
                z,
                w,
                i,
                pool.mul(vec![i, x]),
                pool.func("hankel1", vec![pool.integer(0_i32), x]),
            ] {
                assert_eq!(assumed_sign(pool.func(f, vec![bad]), &pool), None, "{f}");
            }
        }
        let two = pool.integer(2_i32);
        assert_eq!(assumed_sign(pool.pow(two, x), &pool), Some(Sign::Positive));
        assert_eq!(assumed_sign(pool.pow(two, z), &pool), None);
        assert_eq!(assumed_sign(pool.pow(two, i), &pool), None);
        // A product with such a factor is undecided, not positive.
        assert_eq!(
            assumed_sign(pool.mul(vec![pool.func("exp", vec![z]), two]), &pool),
            None
        );
    }

    #[test]
    fn positive_refinement_enables_conditional_rewrites() {
        let pool = ExprPool::new();
        let x = pool.symbol("x", Domain::Real);
        let zero = pool.integer(0_i32);
        let mut assumptions = AssumptionContext::new();
        assumptions
            .refine(pool.predicate(PredicateKind::Gt, vec![x, zero]), &pool)
            .unwrap();

        let squared = pool.pow(x, pool.integer(2_i32));
        assert_eq!(
            assumptions
                .simplify(pool.func("sqrt", vec![squared]), &pool)
                .value,
            x
        );
        assert_eq!(
            assumptions
                .simplify(pool.func("exp", vec![pool.func("log", vec![x])]), &pool)
                .value,
            x
        );
    }

    #[test]
    fn nonzero_refinement_enables_cancellation() {
        let pool = ExprPool::new();
        let x = pool.symbol("x", Domain::Real);
        let zero = pool.integer(0_i32);
        let mut assumptions = AssumptionContext::new();
        assumptions
            .refine(pool.predicate(PredicateKind::Ne, vec![x, zero]), &pool)
            .unwrap();

        assert_eq!(
            assumptions.simplify(pool.pow(x, zero), &pool).value,
            pool.integer(1_i32)
        );
        let inverse = pool.pow(x, pool.integer(-1_i32));
        assert_eq!(
            assumptions
                .simplify(pool.mul(vec![x, inverse]), &pool)
                .value,
            pool.integer(1_i32)
        );
    }

    #[test]
    fn contradiction_is_rejected_without_mutating_context() {
        let pool = ExprPool::new();
        let x = pool.symbol("x", Domain::Real);
        let zero = pool.integer(0_i32);
        let positive = pool.predicate(PredicateKind::Gt, vec![x, zero]);
        let nonpositive = pool.predicate(PredicateKind::Le, vec![x, zero]);
        let mut assumptions = AssumptionContext::new();
        assumptions.refine(positive, &pool).unwrap();

        assert_eq!(
            assumptions.refine(nonpositive, &pool),
            Err(AssumptionError::Contradiction)
        );
        assert_eq!(assumptions.predicates(), &[positive]);
    }

    #[test]
    fn positive_refinement_enables_abs_of_positive() {
        let pool = ExprPool::new();
        let x = pool.symbol("x", Domain::Real);
        let zero = pool.integer(0_i32);
        let mut assumptions = AssumptionContext::new();
        assumptions
            .refine(pool.predicate(PredicateKind::Gt, vec![x, zero]), &pool)
            .unwrap();

        assert_eq!(
            assumptions.simplify(pool.func("abs", vec![x]), &pool).value,
            x
        );
    }

    #[test]
    fn abs_without_positive_fact_unchanged() {
        let pool = ExprPool::new();
        let x = pool.symbol("x", Domain::Real);
        let expr = pool.func("abs", vec![x]);
        assert_eq!(AssumptionContext::new().simplify(expr, &pool).value, expr);
    }

    #[test]
    fn static_positive_domain_is_available_without_refinement() {
        let pool = ExprPool::new();
        let x = pool.symbol("x", Domain::Positive);
        let squared = pool.pow(x, pool.integer(2_i32));

        assert_eq!(
            AssumptionContext::new()
                .simplify(pool.func("sqrt", vec![squared]), &pool)
                .value,
            x
        );
    }

    /// Chebyshev recurrence `T(k+1) = 2y·T(k) − T(k−1)`: every `T(k)` has two
    /// parents, so the expression has `O(n)` nodes and `O(fib(n))` paths.
    fn chebyshev(pool: &ExprPool, y: ExprId, n: usize) -> ExprId {
        let two = pool.integer(2_i32);
        let minus_one = pool.integer(-1_i32);
        let (mut a, mut b) = (pool.integer(1_i32), y);
        for _ in 1..n {
            let c = pool.add(vec![
                pool.mul(vec![two, y, b]),
                pool.mul(vec![minus_one, a]),
            ]);
            a = b;
            b = c;
        }
        b
    }

    /// The walk visits each shared node once.  One visit per path is
    /// `fib(60) ≈ 1.5·10¹²` visits here, which never finishes.
    #[test]
    fn static_domain_facts_on_a_shared_dag_are_linear() {
        let pool = ExprPool::new();
        let y = pool.symbol("y", Domain::Positive);
        let e = chebyshev(&pool, y, 60);
        let start = std::time::Instant::now();
        let mut facts = Vec::new();
        collect_static_domain_facts(e, &pool, &mut facts);
        assert!(start.elapsed() < crate::test_time::limit_secs(10));
        assert_eq!(
            facts,
            vec![SideCondition::Positive(y), SideCondition::NonZero(y)]
        );
    }

    /// The intern-time flag the walk prunes on sees a fact-bearing symbol
    /// anywhere the walk would, piecewise conditions and binders included.
    #[test]
    fn static_domain_fact_flag_tracks_the_walk() {
        let pool = ExprPool::new();
        let x = pool.symbol("x", Domain::Real);
        let p = pool.symbol("p", Domain::Positive);
        let n = pool.symbol("n", Domain::NonZero);
        let plain = pool.add(vec![x, pool.func("sin", vec![x])]);
        assert!(!pool.has_static_domain_fact(plain));
        assert!(pool.has_static_domain_fact(p));
        assert!(pool.has_static_domain_fact(pool.pow(x, n)));
        let cond = pool.pred_gt(p, pool.integer(0_i32));
        let pw = pool.piecewise(vec![(cond, x)], x);
        assert!(pool.has_static_domain_fact(pw));
        let bound = pool.forall(n, x);
        assert!(pool.has_static_domain_fact(bound));
        for e in [plain, pw, bound] {
            let (mut fast, mut slow) = (Vec::new(), Vec::new());
            collect_static_domain_facts(e, &pool, &mut fast);
            collect_static_domain_facts_reference(e, &pool, &mut slow);
            assert_eq!(fast, slow);
        }
    }

    /// Every `simplify` ends in the fact walk, so re-simplifying an
    /// already-simplified shared DAG was exponential too: 726 ms at `n = 34`
    /// (release), ~13 s extrapolated at `n = 40`.
    #[test]
    fn simplify_of_a_simplified_shared_dag_is_linear() {
        let pool = ExprPool::new();
        let x = pool.symbol("x", Domain::Real);
        let (mut a, mut b) = (pool.integer(1_i32), x);
        for _ in 1..40 {
            let c = pool.add(vec![pool.mul(vec![x, b]), a]);
            a = b;
            b = c;
        }
        let once = crate::simplify::simplify(b, &pool).value;
        let start = std::time::Instant::now();
        let twice = crate::simplify::simplify(once, &pool);
        assert!(start.elapsed() < crate::test_time::limit_secs(10));
        assert_eq!(twice.value, once);
        assert!(twice.log.is_empty());
    }
}

/// A float whose magnitude is past the `f64` exponent range (`±1e-400`).
#[cfg(test)]
fn tiny_float(pool: &ExprPool, negative: bool) -> ExprId {
    let mut f = rug::Float::with_val(64, rug::Float::i_exp(1, -1400));
    if negative {
        f = -f;
    }
    assert_eq!(f.to_f64(), 0.0, "the premise: f64 flushes it to zero");
    pool.intern(ExprData::Float(crate::kernel::BigFloat {
        inner: f,
        prec: 64,
    }))
}

/// Audit A4 sweep: the sign of a float was read through `to_f64`.
#[cfg(test)]
mod float_sign_tests {
    use super::*;

    #[test]
    fn a_float_below_f64_range_is_not_zero() {
        let pool = ExprPool::new();
        assert_eq!(
            assumed_sign(tiny_float(&pool, false), &pool),
            Some(Sign::Positive)
        );
        assert_eq!(
            assumed_sign(tiny_float(&pool, true), &pool),
            Some(Sign::Negative)
        );
        assert_eq!(assumed_sign(pool.float(0.0, 53), &pool), Some(Sign::Zero));
    }
}

/// G6: literal bounds (`r < 1`, `r > 1/2`) are signs of `c + r`, and of `log r`.
#[cfg(test)]
mod literal_bound_tests {
    use super::*;

    fn ctx_with(pool: &ExprPool, preds: Vec<ExprId>) -> AssumptionContext {
        let mut ctx = AssumptionContext::new();
        for p in preds {
            ctx.refine(p, pool).unwrap();
        }
        ctx
    }

    #[test]
    fn unit_interval_signs() {
        let pool = ExprPool::new();
        let r = pool.symbol("r", Domain::Real);
        let (zero, one) = (pool.integer(0_i32), pool.integer(1_i32));
        let one_minus_r = pool.add(vec![one, pool.mul(vec![pool.integer(-1_i32), r])]);
        let r_minus_one = pool.add(vec![r, pool.integer(-1_i32)]);
        let log_r = pool.func("log", vec![r]);
        // Nothing stated: nothing decided.
        assert_eq!(assumed_sign(one_minus_r, &pool), None);
        assert_eq!(assumed_sign(log_r, &pool), None);
        let ctx = ctx_with(
            &pool,
            vec![
                pool.predicate(PredicateKind::Gt, vec![r, zero]),
                pool.predicate(PredicateKind::Lt, vec![r, one]),
            ],
        );
        let _g = enter_assumptions(&ctx, &pool);
        assert_eq!(assumed_sign(one_minus_r, &pool), Some(Sign::Positive));
        assert_eq!(assumed_sign(r_minus_one, &pool), Some(Sign::Negative));
        assert_eq!(assumed_sign(log_r, &pool), Some(Sign::Negative));
    }

    #[test]
    fn non_strict_bound_at_the_offset_decides_nothing() {
        let pool = ExprPool::new();
        let r = pool.symbol("r", Domain::Real);
        let one = pool.integer(1_i32);
        let ctx = ctx_with(&pool, vec![pool.predicate(PredicateKind::Le, vec![r, one])]);
        let _g = enter_assumptions(&ctx, &pool);
        // r ≤ 1 leaves 1 − r ≥ 0, which is not a strict sign.
        let one_minus_r = pool.add(vec![one, pool.mul(vec![pool.integer(-1_i32), r])]);
        assert_eq!(assumed_sign(one_minus_r, &pool), None);
        // ... but r ≤ 1 does make r − 2 negative.
        let r_minus_two = pool.add(vec![r, pool.integer(-2_i32)]);
        assert_eq!(assumed_sign(r_minus_two, &pool), Some(Sign::Negative));
    }

    #[test]
    fn a_positive_literal_lower_bound_is_a_sign() {
        let pool = ExprPool::new();
        let r = pool.symbol("r", Domain::Real);
        let ctx = ctx_with(
            &pool,
            vec![pool.predicate(PredicateKind::Gt, vec![r, pool.rational(1, 2)])],
        );
        let _g = enter_assumptions(&ctx, &pool);
        assert_eq!(assumed_sign(r, &pool), Some(Sign::Positive));
        // log r with r > 1/2 is undecided: it straddles r = 1.
        assert_eq!(assumed_sign(pool.func("log", vec![r]), &pool), None);
    }

    /// `a > b` decides the sign of `a − b` (and of `b − a`): the comparison of
    /// two rates the Gruntz leading-term analysis needs for `e^{-at} − e^{-bt}`.
    #[test]
    fn a_comparison_of_two_symbols_signs_their_difference() {
        let pool = ExprPool::new();
        let a = pool.symbol("a", Domain::Positive);
        let b = pool.symbol("b", Domain::Positive);
        let neg = |e| pool.mul(vec![pool.integer(-1_i32), e]);
        let a_minus_b = pool.add(vec![a, neg(b)]);
        let b_minus_a = pool.add(vec![b, neg(a)]);
        assert_eq!(assumed_sign(a_minus_b, &pool), None);
        let ctx = ctx_with(&pool, vec![pool.predicate(PredicateKind::Gt, vec![a, b])]);
        let _g = enter_assumptions(&ctx, &pool);
        assert_eq!(assumed_sign(a_minus_b, &pool), Some(Sign::Positive));
        assert_eq!(assumed_sign(b_minus_a, &pool), Some(Sign::Negative));
    }
}
