//! Rational-function `cancel` / `together` normalization.
//!
//! These routines take an expression built from `+`, `-`, `*`, `/` and
//! **integer**-power nodes of polynomials in `vars`, combine it over a common
//! denominator, and divide the numerator and denominator by their polynomial
//! GCD (via [`RationalFunction::new`], which performs the GCD reduction).
//!
//! Any sub-expression that is *not* a polynomial in `vars` — a function call
//! such as `sin(x)`, a symbol that is not in `vars`, or a base raised to a
//! non-integer / negative exponent that is not otherwise reducible — is treated
//! as an **opaque generator**: a fresh polynomial variable. This lets `cancel`
//! operate on expressions like `(sin(x)**2 - 1) / (sin(x) - 1)` and on matrix
//! entries containing unrelated symbols, collapsing common factors structurally.
//!
//! ## Limitations
//! * Generators are matched **structurally**: `sin(x)` and `sin(2*x/2)` are
//!   distinct generators (no simplification of arguments is performed first).
//! * A base raised to a *symbolic* exponent (e.g. `x**n`) is opaque as a whole.
//! * Negative integer powers of opaque generators are supported (they go into
//!   the denominator), but a negative power of a *non-atomic* opaque base
//!   (e.g. `sin(x)**-2`) is handled by treating `sin(x)` as a generator and
//!   inverting it.

use super::error::ConversionError;
use super::multipoly::MultiPoly;
use super::rational::RationalFunction;
use crate::kernel::{ExprData, ExprId, ExprPool};

/// Convert *expr* into a single normalized rational function over *vars*
/// (plus any opaque generators discovered inside it), returning the cancelled
/// `(numerator, denominator)` expression pair.
///
/// The numerator and denominator are returned as separate `ExprId`s so callers
/// can decide how to present the quotient; see [`cancel`] for the combined form.
pub fn together_parts(
    expr: ExprId,
    vars: Vec<ExprId>,
    pool: &ExprPool,
) -> Result<(ExprId, ExprId), ConversionError> {
    let (rf, _gens) = rational_over_generators(expr, vars, pool)?;
    let numer = rf.numer.to_expr(pool);
    let denom = rf.denom.to_expr(pool);
    Ok((numer, denom))
}

/// *expr* as one normalized [`RationalFunction`] over ℤ in *vars* plus any
/// opaque generators (`sin(x)`, a foreign symbol, `x**n`) it mentions — the
/// conversion [`cancel`] performs, with the numerator and denominator kept as
/// polynomials so a caller can factor them.
pub fn rational_function_of(
    expr: ExprId,
    vars: Vec<ExprId>,
    pool: &ExprPool,
) -> Result<RationalFunction, ConversionError> {
    rational_over_generators(expr, vars, pool).map(|(rf, _)| rf)
}

/// Convert *expr* to a normalized [`RationalFunction`] **and** report the
/// generator list it is expressed over.
///
/// `vars` is placed at the front of the generator list, in the given order, so
/// a caller that wants to read the result as a polynomial in `vars[0]` can
/// slice each exponent key at index 0.  Everything else `expr` mentions — a
/// foreign symbol, `sin(x)`, `x**n` — is appended as an opaque generator, which
/// is exactly the treatment that makes ℚ(params) arithmetic possible: a
/// parameter is a transcendental constant, so it is *already* a polynomial
/// variable as far as this conversion is concerned.
///
/// [`together_parts`] is this function with the generator list discarded.
pub(crate) fn rational_over_generators(
    expr: ExprId,
    vars: Vec<ExprId>,
    pool: &ExprPool,
) -> Result<(RationalFunction, Vec<ExprId>), ConversionError> {
    // Discover opaque generators and build the full generator list.
    let mut gens: Vec<ExprId> = vars.clone();
    collect_generators(expr, &vars, pool, &mut gens);

    let rf = expr_to_rational(expr, &gens, pool)?;
    Ok((rf, gens))
}

/// How many polynomial variables [`cancel`] would work over for `expr`: the
/// `vars` plus every opaque generator (`sin(x)`, `√(x+1)`, a foreign symbol).
///
/// The cost of the multivariate GCDs behind `cancel` grows steeply with this
/// number, so a caller for whom `cancel` is an optional clean-up can consult
/// it first. One structural walk; no arithmetic.
pub(crate) fn generator_count(expr: ExprId, vars: &[ExprId], pool: &ExprPool) -> usize {
    let mut gens: Vec<ExprId> = vars.to_vec();
    collect_generators(expr, vars, pool, &mut gens);
    gens.len()
}

/// Combine *expr* over a common denominator and cancel common polynomial
/// factors, returning a single symbolic expression.
///
/// If the resulting denominator is the constant `1`, the bare numerator is
/// returned; otherwise `numerator / denominator` (i.e. `numerator *
/// denominator**-1`) is returned.
///
/// Because [`RationalFunction::new`] already divides out the numerator/
/// denominator GCD, `cancel` and [`together`] share this implementation; they
/// differ only in intent (`cancel` emphasises factor removal). `together`
/// is provided as a thin alias.
pub fn cancel(expr: ExprId, vars: Vec<ExprId>, pool: &ExprPool) -> Result<ExprId, ConversionError> {
    let addr = pool as *const ExprPool as usize;
    let memo_on = CANCEL_MEMO.with(|m| m.borrow().as_ref().is_some_and(|(p, _)| *p == addr))
        && !crate::simplify::assumptions::ambient_assumptions_active(pool);
    if memo_on {
        let hit = CANCEL_MEMO.with(|m| {
            m.borrow()
                .as_ref()
                .and_then(|(_, m)| m.get(&(expr, vars.clone())).cloned())
        });
        if let Some(hit) = hit {
            return hit;
        }
    }
    let key = memo_on.then(|| (expr, vars.clone()));
    let result = together_parts(expr, vars, pool).map(|(numer, denom)| combine(numer, denom, pool));
    // A trip is reported as an ordinary `ConversionError`: never remember it.
    if let Some(key) = key {
        if crate::budget::tripped().is_none() {
            CANCEL_MEMO.with(|m| {
                if let Some((_, m)) = m.borrow_mut().as_mut() {
                    m.insert(key, result.clone());
                }
            });
        }
    }
    result
}

/// Memo of [`cancel`] for one pool: that pool's address and the results.
type CancelMemo = Option<(
    usize,
    std::collections::HashMap<(ExprId, Vec<ExprId>), Result<ExprId, ConversionError>>,
)>;

thread_local! {
    /// Results of [`cancel`] while a [`CancelMemoScope`] is alive.
    static CANCEL_MEMO: std::cell::RefCell<CancelMemo> = const { std::cell::RefCell::new(None) };
}

/// While alive, [`cancel`] on `pool` answers a repeated `(expr, vars)` from a
/// memo instead of redoing the rational-function arithmetic.
///
/// `cancel` is a pure function of its arguments: a repeat reaches the same
/// result and interns no node the first run did not, so the memo changes only
/// the time taken.  The integrator's by-parts route cancels the same residual
/// forms many times over in one call, and enters one for that call.  Scopes do
/// not nest: an inner one is a no-op.
pub(crate) struct CancelMemoScope {
    owner: bool,
}

impl CancelMemoScope {
    pub(crate) fn enter(pool: &ExprPool) -> Self {
        let addr = pool as *const ExprPool as usize;
        let owner = CANCEL_MEMO.with(|m| {
            let mut m = m.borrow_mut();
            if m.is_some() {
                return false;
            }
            *m = Some((addr, std::collections::HashMap::new()));
            true
        });
        CancelMemoScope { owner }
    }
}

impl Drop for CancelMemoScope {
    fn drop(&mut self) {
        if self.owner {
            CANCEL_MEMO.with(|m| *m.borrow_mut() = None);
        }
    }
}

/// [`cancel`] for a caller that throws the error away: `None` on failure.
///
/// A budget stop inside `cancel` records its trip for the bindings (see
/// [`poll_budget`]). A caller that discards the error must discard that record
/// too, or a later, unrelated call that consults [`crate::budget::take_trip`]
/// reports this stop as its own cause. A trip that was already pending when
/// this was called is left as it was.
///
/// Only a trip `cancel` itself recorded is cleared, and clearing it loses no
/// stop. `cancel` records one only through [`poll_budget`], i.e. only when the
/// active budget is already exhausted (wall clock, step count or
/// cancellation). That condition does not go away: the caller's next
/// [`crate::budget::check`] reports it again, and an armed caller's next
/// [`crate::budget::interrupted`] poll re-detects it through
/// [`crate::budget::check_all`] and records it afresh — attributed to the
/// computation that actually stops.
pub(crate) fn cancel_or_none(expr: ExprId, vars: Vec<ExprId>, pool: &ExprPool) -> Option<ExprId> {
    let prior = crate::budget::take_trip();
    let out = cancel(expr, vars, pool).ok();
    match prior {
        Some(trip) => crate::budget::record_trip(trip),
        None if out.is_none() => crate::budget::clear_trip(),
        None => {}
    }
    out
}

/// Alias of [`cancel`]: combine over a common denominator with GCD reduction.
pub fn together(
    expr: ExprId,
    vars: Vec<ExprId>,
    pool: &ExprPool,
) -> Result<ExprId, ConversionError> {
    cancel(expr, vars, pool)
}

/// Budget checkpoint for the rational-function arithmetic below.
///
/// Every `+`/`*` here ends in a multivariate GCD, and on an expression with a
/// few opaque generators (`atan(x)`, `log(x)`, `√(x+1)`) those GCDs grow with
/// every summand folded in: `∫ d/dx[atan x + atan x·log x·√(x+1)] dx` spent
/// over a minute in one `cancel` called from the by-parts route under a 4 s wall
/// budget, because nothing in this module ever looked at the clock.
///
/// [`ConversionError`] is a public exhaustive enum and cannot grow a budget
/// variant, so a trip is reported as `ExponentTooLarge` (the variant a memory
/// budget already uses here) with the real cause left in
/// [`crate::budget::take_trip`] for the bindings. Uses
/// [`crate::budget::tripped`], which charges no step: polling here must not
/// shift a `max_steps` caller's accounting.
pub(crate) fn poll_budget() -> Result<(), ConversionError> {
    match crate::budget::tripped() {
        None => Ok(()),
        Some(e) => {
            crate::budget::record_trip(crate::budget::BudgetTrip::Budget(e));
            Err(ConversionError::ExponentTooLarge)
        }
    }
}

/// `a + b`, exactly as `RationalFunction`'s `Add`, with a budget checkpoint
/// between its three products and the GCD reduction: on large operands each
/// is a FLINT call of tens of milliseconds, and the reduction more.
fn rf_add(a: RationalFunction, b: RationalFunction) -> Result<RationalFunction, ConversionError> {
    let ad = a.numer.checked_mul(&b.denom)?;
    poll_budget()?;
    let cb = b.numer.checked_mul(&a.denom)?;
    poll_budget()?;
    let denom = a.denom.checked_mul(&b.denom)?;
    poll_budget()?;
    RationalFunction::new(ad + cb, denom)
}

/// `a · b`, exactly as `RationalFunction`'s `Mul`, polling like [`rf_add`].
fn rf_mul(a: RationalFunction, b: RationalFunction) -> Result<RationalFunction, ConversionError> {
    let numer = a.numer.checked_mul(&b.numer)?;
    poll_budget()?;
    let denom = a.denom.checked_mul(&b.denom)?;
    poll_budget()?;
    RationalFunction::new(numer, denom)
}

/// Build `numer / denom` as a symbolic expression, simplifying `denom == 1`.
fn combine(numer: ExprId, denom: ExprId, pool: &ExprPool) -> ExprId {
    // A zero numerator collapses the whole quotient to 0 (denom is non-zero by
    // RationalFunction's invariant).
    let numer_is_zero = pool.with(numer, |n| matches!(n, ExprData::Integer(z) if z.0 == 0));
    if numer_is_zero {
        return pool.integer(0_i32);
    }
    let denom_is_one = pool.with(denom, |d| matches!(d, ExprData::Integer(n) if n.0 == 1));
    if denom_is_one {
        return numer;
    }
    let inv = pool.pow(denom, pool.integer(-1_i32));
    pool.mul(vec![numer, inv])
}

/// Walk *expr*, appending any opaque generator atoms (not already present in
/// `acc`) to `acc`. A node is opaque when it is a symbol outside `vars`, a
/// function call, or a power whose exponent is not a constant integer.
fn collect_generators(expr: ExprId, vars: &[ExprId], pool: &ExprPool, acc: &mut Vec<ExprId>) {
    enum Kind {
        Var,
        Opaque,
        Recurse(Vec<ExprId>),
        PowIntExp(ExprId),
        Skip,
    }

    let kind = pool.with(expr, |data| match data {
        ExprData::Symbol { .. } => {
            if vars.contains(&expr) {
                Kind::Var
            } else {
                Kind::Opaque
            }
        }
        ExprData::Integer(_) => Kind::Skip,
        ExprData::Rational(_) | ExprData::Float(_) => Kind::Skip,
        ExprData::Add(args) | ExprData::Mul(args) => Kind::Recurse(args.clone()),
        ExprData::Pow { base, exp } => {
            let int_exp = pool.with(*exp, |e| matches!(e, ExprData::Integer(_)));
            if int_exp {
                Kind::PowIntExp(*base)
            } else {
                Kind::Opaque
            }
        }
        ExprData::Func { .. } => Kind::Opaque,
        _ => Kind::Opaque,
    });

    match kind {
        Kind::Var | Kind::Skip => {}
        Kind::Opaque => {
            if !acc.contains(&expr) {
                acc.push(expr);
            }
        }
        Kind::Recurse(args) => {
            for a in args {
                collect_generators(a, vars, pool, acc);
            }
        }
        Kind::PowIntExp(base) => collect_generators(base, vars, pool, acc),
    }
}

/// Recursively convert *expr* into a [`RationalFunction`] over generator list
/// `gens`. Division and negative integer powers are honoured; opaque atoms in
/// `gens` are treated as polynomial variables.
fn expr_to_rational(
    expr: ExprId,
    gens: &[ExprId],
    pool: &ExprPool,
) -> Result<RationalFunction, ConversionError> {
    // If this whole node is one of our generators, emit it directly. This
    // short-circuits opaque atoms (functions, foreign symbols, symbolic
    // powers) before we try to interpret their internal structure.
    if gens.contains(&expr) {
        return generator_rf(expr, gens, pool);
    }
    poll_budget()?;

    enum Node {
        Poly,
        /// A literal `p/q` with `q != 1`.
        Rational(rug::Integer, rug::Integer),
        Add(Vec<ExprId>),
        Mul(Vec<ExprId>),
        Pow {
            base: ExprId,
            exp_i64: Option<i64>,
        },
    }

    let node = pool.with(expr, |data| match data {
        // `MultiPoly` is a polynomial over ℤ, so a genuine fraction cannot be
        // a coefficient in it — `from_symbolic` rejects one with
        // `NonIntegerCoefficient`.  But a `RationalFunction` represents `p/q`
        // exactly, as the constant polynomial `p` over the constant
        // polynomial `q`, and every caller of this function is building one.
        // Routing the literal here instead of through `poly_rf` is what lets
        // `cancel` accept `¾·sin(x) − ¾·sin(x)` at all.
        ExprData::Rational(r) if *r.0.denom() != 1 => {
            Node::Rational(r.0.numer().clone(), r.0.denom().clone())
        }
        ExprData::Integer(_) | ExprData::Rational(_) | ExprData::Symbol { .. } => Node::Poly,
        ExprData::Add(args) => Node::Add(args.clone()),
        ExprData::Mul(args) => Node::Mul(args.clone()),
        ExprData::Pow { base, exp } => {
            // An integer beyond i64 saturates, so `pow_rf` refuses it as too
            // large rather than as a non-constant exponent.
            let exp_i64 = pool.with(*exp, |e| match e {
                ExprData::Integer(n) => {
                    Some(
                        n.0.to_i64()
                            .unwrap_or(if n.0 < 0 { i64::MIN } else { i64::MAX }),
                    )
                }
                _ => None,
            });
            Node::Pow {
                base: *base,
                exp_i64,
            }
        }
        _ => Node::Poly,
    });

    match node {
        // A polynomial leaf/atom: convert directly to a poly-over-1 rational.
        Node::Poly => poly_rf(expr, gens, pool),
        Node::Rational(numer, denom) => RationalFunction::new(
            big_constant_poly(gens, numer),
            big_constant_poly(gens, denom),
        ),
        Node::Add(args) => {
            let mut acc = const_rf(0, gens);
            for a in args {
                let r = expr_to_rational(a, gens, pool)?;
                poll_budget()?;
                acc = rf_add(acc, r)?;
            }
            Ok(acc)
        }
        Node::Mul(args) => {
            let mut acc = const_rf(1, gens);
            for a in args {
                let r = expr_to_rational(a, gens, pool)?;
                poll_budget()?;
                acc = rf_mul(acc, r)?;
            }
            Ok(acc)
        }
        Node::Pow { base, exp_i64 } => {
            let n = exp_i64.ok_or(ConversionError::NonConstantExponent)?;
            let base_rf = expr_to_rational(base, gens, pool)?;
            pow_rf(base_rf, n, gens)
        }
    }
}

/// Build the rational function `g / 1` for a single generator `g`.
fn generator_rf(
    g: ExprId,
    gens: &[ExprId],
    _pool: &ExprPool,
) -> Result<RationalFunction, ConversionError> {
    let idx = gens
        .iter()
        .position(|&v| v == g)
        .expect("generator present");
    let mut exp = vec![0u32; idx + 1];
    exp[idx] = 1;
    let mut terms = std::collections::BTreeMap::new();
    terms.insert(exp, rug::Integer::from(1));
    let numer = MultiPoly {
        vars: gens.to_vec(),
        terms,
    };
    let denom = MultiPoly::constant(gens.to_vec(), 1);
    RationalFunction::new(numer, denom)
}

/// Convert a polynomial expression (no division, only integer powers) over
/// `gens` into a `poly / 1` rational function.
fn poly_rf(
    expr: ExprId,
    gens: &[ExprId],
    pool: &ExprPool,
) -> Result<RationalFunction, ConversionError> {
    let numer = MultiPoly::from_symbolic(expr, gens.to_vec(), pool)?;
    let denom = MultiPoly::constant(gens.to_vec(), 1);
    RationalFunction::new(numer, denom)
}

/// The constant polynomial `c` over `gens`, for a `c` too big for `i64`.
///
/// [`MultiPoly::constant`] takes an `i64`; a rational literal's numerator or
/// denominator is a `rug::Integer` and need not fit.
fn big_constant_poly(gens: &[ExprId], c: rug::Integer) -> MultiPoly {
    let mut terms = std::collections::BTreeMap::new();
    if c != 0 {
        terms.insert(Vec::<u32>::new(), c);
    }
    MultiPoly {
        vars: gens.to_vec(),
        terms,
    }
}

/// The constant rational function `c / 1`.
fn const_rf(c: i64, gens: &[ExprId]) -> RationalFunction {
    RationalFunction {
        numer: MultiPoly::constant(gens.to_vec(), c),
        denom: MultiPoly::constant(gens.to_vec(), 1),
    }
}

/// Raise a rational function to an integer power `n` (negative inverts).
///
/// `|n|` above `u32::MAX` is refused with `ExponentTooLarge`; so is any
/// intermediate exponent past it. The power is formed by repeated squaring —
/// it used to be `|n|` successive products, a hang for `x^(2^40)`.
fn pow_rf(
    base: RationalFunction,
    n: i64,
    gens: &[ExprId],
) -> Result<RationalFunction, ConversionError> {
    if n == 0 {
        return Ok(const_rf(1, gens));
    }
    let exp = u32::try_from(n.unsigned_abs()).map_err(|_| ConversionError::ExponentTooLarge)?;
    let b = if n < 0 {
        // Invert: (num/den)^-1 = den/num.
        if base.numer.is_zero() {
            return Err(ConversionError::ZeroDenominator);
        }
        RationalFunction::new(base.denom.clone(), base.numer.clone())?
    } else {
        base
    };
    let mut acc = const_rf(1, gens);
    let mut cur = b;
    let mut rem = exp;
    while rem > 0 {
        poll_budget()?;
        if rem & 1 == 1 {
            acc = rf_mul(acc, cur.clone())?;
        }
        rem >>= 1;
        // No square past the top bit: it can overflow when the power does not.
        if rem > 0 {
            cur = rf_mul(cur.clone(), cur)?;
        }
    }
    Ok(acc)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::{Domain, ExprPool};
    use crate::matrix::Matrix;

    /// Inside a [`CancelMemoScope`] `cancel` answers what it answers outside
    /// one, for the scope's pool only, and the memo goes with the scope.
    #[test]
    fn cancel_memo_scope_changes_no_result() {
        let pool = ExprPool::new();
        let x = pool.symbol("x", Domain::Real);
        // (x² − 1)/(x − 1) = x + 1
        let e = pool.mul(vec![
            pool.add(vec![pool.pow(x, pool.integer(2_i32)), pool.integer(-1_i32)]),
            pool.pow(
                pool.add(vec![x, pool.integer(-1_i32)]),
                pool.integer(-1_i32),
            ),
        ]);
        let plain = cancel(e, vec![x], &pool).unwrap();
        {
            let _outer = CancelMemoScope::enter(&pool);
            let _inner = CancelMemoScope::enter(&pool);
            assert_eq!(cancel(e, vec![x], &pool).unwrap(), plain);
            assert_eq!(cancel(e, vec![x], &pool).unwrap(), plain);
            let other = ExprPool::new();
            let y = other.symbol("y", Domain::Real);
            assert_eq!(cancel(y, vec![y], &other).unwrap(), y);
            drop(_inner);
            assert!(CANCEL_MEMO.with(|m| m.borrow().is_some()));
        }
        assert!(CANCEL_MEMO.with(|m| m.borrow().is_none()));
    }

    fn is_int(pool: &ExprPool, e: ExprId, val: i64) -> bool {
        pool.with(e, |d| matches!(d, ExprData::Integer(n) if n.0 == val))
    }

    #[test]
    fn cancels_difference_of_squares() {
        // (x^2 - 1)/(x - 1) -> x + 1
        let p = ExprPool::new();
        let x = p.symbol("x", Domain::Real);
        let num = p.add(vec![p.pow(x, p.integer(2_i32)), p.integer(-1_i32)]);
        let den = p.add(vec![x, p.integer(-1_i32)]);
        let expr = p.mul(vec![num, p.pow(den, p.integer(-1_i32))]);
        let out = cancel(expr, vec![x], &p).unwrap();
        // Expect x + 1 (denominator gone). Normalize via poly_normal-style check.
        let mp = MultiPoly::from_symbolic(out, vec![x], &p).unwrap();
        assert_eq!(mp.terms.get(&vec![1]).cloned(), Some(rug::Integer::from(1)));
        assert_eq!(mp.terms.get(&vec![]).cloned(), Some(rug::Integer::from(1)));
        assert_eq!(mp.terms.len(), 2, "should be exactly x + 1: {mp:?}");
    }

    #[test]
    fn sum_of_two_fractions() {
        // 1/x + 1/(x+1) -> (2x + 1) / (x^2 + x)
        let p = ExprPool::new();
        let x = p.symbol("x", Domain::Real);
        let inv_x = p.pow(x, p.integer(-1_i32));
        let xp1 = p.add(vec![x, p.integer(1_i32)]);
        let inv_xp1 = p.pow(xp1, p.integer(-1_i32));
        let expr = p.add(vec![inv_x, inv_xp1]);
        let (numer, denom) = together_parts(expr, vec![x], &p).unwrap();
        let n = MultiPoly::from_symbolic(numer, vec![x], &p).unwrap();
        let d = MultiPoly::from_symbolic(denom, vec![x], &p).unwrap();
        // numerator 2x + 1
        assert_eq!(n.terms.get(&vec![1]).cloned(), Some(rug::Integer::from(2)));
        assert_eq!(n.terms.get(&vec![]).cloned(), Some(rug::Integer::from(1)));
        // denominator x^2 + x
        assert_eq!(d.terms.get(&vec![2]).cloned(), Some(rug::Integer::from(1)));
        assert_eq!(d.terms.get(&vec![1]).cloned(), Some(rug::Integer::from(1)));
        assert_eq!(d.terms.len(), 2, "denominator should be x^2 + x: {d:?}");
    }

    #[test]
    fn constant_quotient_collapses() {
        // x / x -> 1
        let p = ExprPool::new();
        let x = p.symbol("x", Domain::Real);
        let expr = p.mul(vec![x, p.pow(x, p.integer(-1_i32))]);
        let out = cancel(expr, vec![x], &p).unwrap();
        assert!(is_int(&p, out, 1), "x/x should cancel to 1");
    }

    #[test]
    fn opaque_generator_cancellation() {
        // (sin(x)^2 - 1)/(sin(x) - 1) -> sin(x) + 1, with vars = [x].
        // sin(x) is opaque (a function), so it becomes a generator.
        let p = ExprPool::new();
        let x = p.symbol("x", Domain::Real);
        let s = p.func("sin", vec![x]);
        let num = p.add(vec![p.pow(s, p.integer(2_i32)), p.integer(-1_i32)]);
        let den = p.add(vec![s, p.integer(-1_i32)]);
        let expr = p.mul(vec![num, p.pow(den, p.integer(-1_i32))]);
        let out = cancel(expr, vec![x], &p).unwrap();
        // Result should be sin(x) + 1: a poly in the opaque generator sin(x).
        // Re-run cancel treating sin(x) as a generator to extract numer/denom,
        // since MultiPoly::from_symbolic does not recognise composite generators.
        let (numer, denom) = together_parts(out, vec![x], &p).unwrap();
        // denominator should be 1
        assert!(
            is_int(&p, denom, 1),
            "denominator should collapse to 1: {}",
            p.display(denom)
        );
        // numerator is sin(x) + 1 — confirm structurally via display.
        let s_disp = p.display(numer).to_string();
        assert!(
            s_disp.contains("sin") && s_disp.contains("1"),
            "numerator should be sin(x) + 1, got {s_disp}"
        );
    }

    #[test]
    fn foreign_symbol_is_opaque() {
        // (y^2 - 1)/(y - 1) with vars = [x] -> y + 1 (y opaque).
        let p = ExprPool::new();
        let x = p.symbol("x", Domain::Real);
        let y = p.symbol("y", Domain::Real);
        let num = p.add(vec![p.pow(y, p.integer(2_i32)), p.integer(-1_i32)]);
        let den = p.add(vec![y, p.integer(-1_i32)]);
        let expr = p.mul(vec![num, p.pow(den, p.integer(-1_i32))]);
        let out = cancel(expr, vec![x], &p).unwrap();
        let mp = MultiPoly::from_symbolic(out, vec![y], &p).unwrap();
        assert_eq!(mp.terms.get(&vec![1]).cloned(), Some(rug::Integer::from(1)));
        assert_eq!(mp.terms.get(&vec![]).cloned(), Some(rug::Integer::from(1)));
    }

    #[test]
    fn matrix_inverse_product_is_identity() {
        // For a symbolic 2x2 A, cancel applied entrywise to A * A^-1 yields I.
        let p = ExprPool::new();
        let a = p.symbol("a", Domain::Real);
        let b = p.symbol("b", Domain::Real);
        let c = p.symbol("c", Domain::Real);
        let d = p.symbol("d", Domain::Real);
        let m = Matrix::new(vec![vec![a, b], vec![c, d]]).unwrap();
        let inv = m.inverse(&p).unwrap();
        let prod = m.mul(&inv, &p).unwrap();
        let vars = vec![a, b, c, d];
        for r in 0..2 {
            for col in 0..2 {
                let entry = prod.get(r, col);
                let reduced = cancel(entry, vars.clone(), &p).unwrap();
                let expect = if r == col { 1 } else { 0 };
                assert!(
                    is_int(&p, reduced, expect),
                    "entry ({r},{col}) should cancel to {expect}, got {}",
                    p.display(reduced)
                );
            }
        }
    }

    /// A genuine fraction as a literal coefficient used to be refused outright
    /// with `NonIntegerCoefficient`, because `MultiPoly` is a polynomial over
    /// ℤ.  A `RationalFunction` can hold `p/q` exactly, so there is nothing to
    /// refuse.
    #[test]
    fn cancels_over_rational_coefficients() {
        let p = ExprPool::new();
        let x = p.symbol("x", Domain::Real);
        let s = p.func("sin", vec![x]);
        let expr = p.add(vec![
            p.mul(vec![s, p.rational(3, 4)]),
            p.mul(vec![s, p.rational(-3, 4)]),
        ]);
        let out = cancel(expr, vec![x], &p).unwrap();
        assert!(is_int(&p, out, 0), "expected 0, got {}", p.display(out));
    }

    /// The fraction survives when it does not cancel: `x/2 + x/3 = 5x/6`.
    #[test]
    fn rational_coefficients_combine_over_a_common_denominator() {
        let p = ExprPool::new();
        let x = p.symbol("x", Domain::Real);
        let expr = p.add(vec![
            p.mul(vec![x, p.rational(1, 2)]),
            p.mul(vec![x, p.rational(1, 3)]),
        ]);
        let (numer, denom) = together_parts(expr, vec![x], &p).unwrap();
        // 5x / 6, up to the shared unit the GCD reduction may factor out.
        let ratio = p.mul(vec![numer, p.pow(denom, p.integer(-1_i32))]);
        let want = p.mul(vec![p.rational(5, 6), x]);
        let diff = p.add(vec![ratio, p.mul(vec![p.integer(-1_i32), want])]);
        let reduced = cancel(diff, vec![x], &p).unwrap();
        assert!(
            is_int(&p, reduced, 0),
            "expected 5x/6, got {}",
            p.display(ratio)
        );
    }

    /// A spent wall budget stops `cancel` at its next checkpoint, as an
    /// `ExponentTooLarge` whose real cause — the wall-clock trip — is left in
    /// `budget::take_trip` for the bindings. Before, nothing in this module
    /// polled the budget, and one `cancel` inside `integrate` ran for minutes
    /// under a 4 s budget.
    #[test]
    fn spent_budget_stops_cancel_and_records_the_trip() {
        let p = ExprPool::new();
        let x = p.symbol("x", Domain::Real);
        let a = p.func("atan", vec![x]);
        let l = p.func("log", vec![x]);
        let expr = p.add(vec![
            p.mul(vec![a, p.pow(x, p.integer(-1_i32))]),
            p.mul(vec![
                l,
                p.pow(p.add(vec![x, p.integer(1_i32)]), p.integer(-1_i32)),
            ]),
        ]);
        crate::budget::clear_trip();
        {
            let _g = crate::budget::enter(
                crate::budget::Budget::new().with_wall(std::time::Duration::ZERO),
            );
            assert_eq!(
                cancel(expr, vec![x], &p).err(),
                Some(ConversionError::ExponentTooLarge)
            );
            assert!(matches!(
                crate::budget::take_trip(),
                Some(crate::budget::BudgetTrip::Budget(
                    crate::budget::BudgetError::WallClock { .. }
                ))
            ));
        }
        // No budget: the same expression cancels, and no trip is left behind.
        assert!(cancel(expr, vec![x], &p).is_ok());
        assert_eq!(crate::budget::take_trip(), None);
        // A step-only budget is not charged by these polls.
        let _g = crate::budget::enter(crate::budget::Budget::new().with_max_steps(1));
        assert!(cancel(expr, vec![x], &p).is_ok());
    }

    /// `.ok()` on a budget-stopped `cancel` used to leave the trip recorded, so
    /// the next binding call that consulted it raised `BudgetExceededError`
    /// for work that never ran under that budget.
    #[test]
    fn a_discarded_cancel_leaves_no_budget_trip_behind() {
        let pool = ExprPool::new();
        let x = pool.symbol("x", Domain::Real);
        let one = pool.integer(1_i32);
        // 1/(x+1) + 1/(x−1): needs the rational arithmetic that polls.
        let e = pool.add(vec![
            pool.pow(pool.add(vec![x, one]), pool.integer(-1_i32)),
            pool.pow(
                pool.add(vec![x, pool.integer(-1_i32)]),
                pool.integer(-1_i32),
            ),
        ]);
        crate::budget::clear_trip();
        {
            let _b = crate::budget::enter(crate::budget::Budget::new().with_max_steps(0));
            let _ = crate::budget::check();
            assert!(
                cancel(e, vec![x], &pool).is_err(),
                "the budget must stop it"
            );
            assert!(
                crate::budget::take_trip().is_some(),
                "cancel records its trip"
            );
            assert_eq!(cancel_or_none(e, vec![x], &pool), None);
        }
        assert_eq!(
            crate::budget::take_trip(),
            None,
            "a discarded stop left its trip"
        );
    }
}
