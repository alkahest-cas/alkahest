//! Many-body sums over a symbolic particle number `N`: pair sums, Jastrow
//! products, their calculus, and proofs of `Hψ = Eψ` **for every `N`**.
//!
//! # Expressions
//!
//! Particles are indexed symbols: `Indexed(x, i)` for one coordinate per
//! particle (`dim = 1`), `Indexed(x, i, c)` — particle `i`, component
//! `c = 1 … D` — for `D`-dimensional particles.  Sums are the existing
//! [`Sum`](mod@super::sum) head, products the reserved head `Product(body, k, lo,
//! hi)` (a binder, exactly like `Sum`), and an unordered pair sum is a nested
//! `Sum` with a dependent bound:
//!
//! ```text
//! Σ_{1≤i<j≤N} φ(x_i, x_j)   =  Sum(Sum(φ, j, i + 1, N), i, 1, N)      pair_sum
//! ∏_{1≤i<j≤N} J(x_i, x_j)   =  Product(Product(J, j, i + 1, N), i, 1, N)
//! ```
//!
//! # The body-form algebra
//!
//! Every recognised expression is converted to a *body form*: a linear
//! combination of terms
//!
//! ```text
//! Σ_{(i_1, …, i_k) distinct, all ∉ M}  f(x_M; x_{i_1}, …, x_{i_k})
//! ```
//!
//! over ordered tuples of `k` pairwise distinct particle labels that avoid a
//! set `M` of *marked* labels (free indices such as the `m` of `∂/∂x_m`).
//! The summand `f` is an ordinary expression in per-slot coordinate symbols;
//! `N` and parameters may occur in it.  On this representation the operations
//! of symbolic-`N` calculus are exact and finite:
//!
//! * **differentiation** by `x_{m,c}` for a symbolic `m` splits each tuple
//!   slot into "slot = m" and "slot ≠ m" — the Kronecker-delta collapse
//!   `∂/∂x_m Σ_{i<j} φ(x_i − x_j) = Σ_{j≠m} φ'(x_m − x_j)`;
//! * a **product** of two sums is a sum over the partial matchings of their
//!   slots — `(Σ_{j≠m} f(x_m, x_j))² = Σ_{j≠m} f² + Σ_{j≠l, both ≠m} f f`,
//!   which is where the three-body terms of a Jastrow Laplacian come from;
//! * **summing a marked label** turns it into a new slot;
//! * a slot the summand does not depend on is **removed** with the factor
//!   `N − |M| − (k − 1)` (the number of labels it ranges over);
//! * the summand of each `(M, k)` group is **symmetrised** over its `k` slots
//!   (relabelling of dummy indices) and brought to a rational normal form.
//!
//! An identity is **proved for all `N`** when every group's symmetrised
//! summand is proved identically zero by [`zero_test`].  That is sufficient:
//! a sum over distinct tuples of an identically-zero symmetric summand is
//! zero for every `N`, and every step above is an exact identity.  It is not
//! claimed to be necessary — a non-zero group is reported as `unknown`, never
//! as a refutation; refutations come only from the exact concrete-`N` check
//! ([`verify_many_body_concrete`]), whose residual is an explicit function of
//! `N·D` coordinates.
//!
//! Trigonometric summands (the Calogero–Sutherland ring, `1/sin²`) are
//! decided after the exact substitution `t = tan(κ y / 2)` per coordinate,
//! which makes `sin(κ (y_a − y_b))`, `cot`, `csc²` rational; three-body
//! identities such as `Σ_cyc cot(a − b) cot(a − c) = −1` then fall to the
//! rational normal form.
//!
//! # Wavefunctions
//!
//! For `ψ = ∏ … · exp(…)` the local energy is computed from `U = log ψ`:
//! `Σ_m Δ_m ψ / ψ = Σ_m (Δ_m U + |∇_m U|²)`.  `log` of a product, power,
//! `exp`, `Product` or `|u|` is expanded; `log |u|` is replaced by `log u`,
//! which differs from it by a locally constant `iπ` and so has the same
//! derivatives wherever `u ≠ 0` — for **real** `u` (a possibly complex
//! argument of `|·|` is refused).  The results therefore hold **away from
//! coincident points**, i.e. on each ordered sector `x_{σ(1)} < … < x_{σ(N)}`
//! (for `D = 1`) — the domain on which a Jastrow product `∏ |x_i − x_j|^λ` is
//! smooth.  `Hψ = Eψ ⟺ Hψ/ψ − E = 0` there, since `ψ ≠ 0`.
//!
//! # Scope
//!
//! Free (unbound) particle indices are taken to be pairwise distinct.  An
//! ordered chain `Σ_{i<j}` (or `Σ_{i<j<l}`) must have a summand symmetric
//! under exchange of its indices (for a Jastrow factor: an exchange-symmetric
//! gradient of its logarithm), and must not depend on outer indices; bounds
//! are `1 … N`.  Function heads other than `+`, `·` and positive integer
//! powers may not be applied to a symbolic-`N` sum.  Anything outside this
//! fragment is refused with an `E-MB-0xx` error, never approximated.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;

use crate::errors::AlkahestError;
use crate::kernel::{Domain, ExprData, ExprId, ExprPool};
use crate::simplify::engine::{simplify, simplify_expanded};
use crate::simplify::zero::{zero_test, ZeroStatus};

use super::sum::{fresh_index, indexed_parts, sum_parts, INDEXED, SUM};
use super::verify::VerificationStatus;

/// Head of a `Product(body, k, lo, hi)` node: `∏_{k=lo}^{hi} body`.
pub const PRODUCT: &str = "Product";

/// Largest number of tuple slots (body order) a term may carry.
pub const MAX_BODY_ORDER: usize = 6;

/// Largest particle number [`verify_many_body_concrete`] expands to.
pub const MAX_CONCRETE_N: u32 = 12;

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Failure of a many-body (pair-sum) operation, `E-MB-001 … E-MB-049`.
/// Branch on [`AlkahestError::code`], never on the prose.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum PairSumError {
    /// `E-MB-001` — a malformed particle system: the coordinate base or the
    /// particle number is not a symbol, or the dimension is zero.
    InvalidSystem(String),
    /// `E-MB-002` — a malformed `Product(body, k, lo, hi)` node or
    /// `Indexed(x, i, c)` particle coordinate.
    Malformed(String),
    /// `E-MB-003` — the expression is outside the symbolic-`N` fragment: a
    /// sum with bounds other than `1 … N`, a function of a sum, a summand that
    /// depends on a particle label itself, a coordinate of the wrong shape.
    Unsupported(String),
    /// `E-MB-004` — an ordered chain `Σ_{i<j}` whose summand is not symmetric
    /// under exchange of the chain indices, so it is not a sum over unordered
    /// pairs.
    NotSymmetric(String),
    /// `E-MB-005` — the diagonal term of a full double sum `Σ_i Σ_j` is
    /// undefined (`1/(x_i − x_j)` at `i = j`).
    SingularDiagonal(String),
    /// `E-MB-006` — a wavefunction is not a product of powers, exponentials,
    /// `Product`s and absolute values, so `log ψ` cannot be expanded.
    NotProductForm(String),
    /// `E-MB-007` — a term would have more than [`MAX_BODY_ORDER`] slots.
    BodyOrderExceeded(String),
    /// `E-MB-008` — a summand could not be differentiated.
    Differentiation(String),
    /// `E-MB-009` — a concrete particle number is zero or larger than
    /// [`MAX_CONCRETE_N`].
    ConcreteN(String),
    /// `E-MB-010` — a body form with several marked labels and tuple slots
    /// has no single nested-`Sum` rendering (the relative order of the marks
    /// is unknown).
    NotRenderable(String),
}

impl fmt::Display for PairSumError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (what, detail) = match self {
            PairSumError::InvalidSystem(s) => ("invalid particle system", s),
            PairSumError::Malformed(s) => ("malformed many-body node", s),
            PairSumError::Unsupported(s) => ("outside the symbolic-N fragment", s),
            PairSumError::NotSymmetric(s) => ("ordered sum is not exchange-symmetric", s),
            PairSumError::SingularDiagonal(s) => ("singular diagonal term", s),
            PairSumError::NotProductForm(s) => ("wavefunction is not a product form", s),
            PairSumError::BodyOrderExceeded(s) => ("body order exceeded", s),
            PairSumError::Differentiation(s) => ("cannot differentiate", s),
            PairSumError::ConcreteN(s) => ("bad concrete particle number", s),
            PairSumError::NotRenderable(s) => ("cannot render as nested sums", s),
        };
        write!(f, "{what}: {detail}")
    }
}

impl std::error::Error for PairSumError {}

impl AlkahestError for PairSumError {
    fn code(&self) -> &'static str {
        match self {
            PairSumError::InvalidSystem(_) => "E-MB-001",
            PairSumError::Malformed(_) => "E-MB-002",
            PairSumError::Unsupported(_) => "E-MB-003",
            PairSumError::NotSymmetric(_) => "E-MB-004",
            PairSumError::SingularDiagonal(_) => "E-MB-005",
            PairSumError::NotProductForm(_) => "E-MB-006",
            PairSumError::BodyOrderExceeded(_) => "E-MB-007",
            PairSumError::Differentiation(_) => "E-MB-008",
            PairSumError::ConcreteN(_) => "E-MB-009",
            PairSumError::NotRenderable(_) => "E-MB-010",
        }
    }

    fn remediation(&self) -> Option<&'static str> {
        crate::errors::codes::REGISTRY
            .iter()
            .find(|s| s.code == self.code())
            .and_then(|s| s.remediation)
    }
}

type R<T> = Result<T, PairSumError>;

// ---------------------------------------------------------------------------
// Constructors
// ---------------------------------------------------------------------------

fn is_symbol(e: ExprId, pool: &ExprPool) -> bool {
    pool.with(e, |d| matches!(d, ExprData::Symbol { .. }))
}

fn mentions(e: ExprId, v: ExprId, pool: &ExprPool) -> bool {
    crate::kernel::subs::mentions_var(e, v, pool)
}

fn int_literal(e: ExprId, pool: &ExprPool) -> Option<i64> {
    pool.with(e, |d| match d {
        ExprData::Integer(n) => n.0.to_i64(),
        ExprData::Rational(q) if *q.0.denom() == 1 => q.0.numer().to_i64(),
        _ => None,
    })
}

/// `∏_{k=lo}^{hi} body` — a binder like `Sum`.
///
/// # Errors
///
/// `E-MB-002` when `k` is not a symbol or a bound mentions `k`.
pub fn product(body: ExprId, k: ExprId, lo: ExprId, hi: ExprId, pool: &ExprPool) -> R<ExprId> {
    if !is_symbol(k, pool) {
        return Err(PairSumError::Malformed(format!(
            "the product variable {} is not a symbol",
            pool.display(k)
        )));
    }
    if mentions(lo, k, pool) || mentions(hi, k, pool) {
        return Err(PairSumError::Malformed(format!(
            "a bound of the product over {} mentions it",
            pool.display(k)
        )));
    }
    Ok(pool.func(PRODUCT, vec![body, k, lo, hi]))
}

/// `(body, k, lo, hi)` of a well-formed `Product` node.
pub fn product_parts(e: ExprId, pool: &ExprPool) -> Option<(ExprId, ExprId, ExprId, ExprId)> {
    let args = pool.with(e, |d| match d {
        ExprData::Func { name, args } if name == PRODUCT && args.len() == 4 => Some(args.clone()),
        _ => None,
    })?;
    is_symbol(args[1], pool).then_some((args[0], args[1], args[2], args[3]))
}

/// The coordinate of particle `i`: `Indexed(x, i)` when `component` is
/// `None`, `Indexed(x, i, c)` otherwise.
///
/// # Errors
///
/// `E-MB-002` when `x` is not a symbol.
pub fn particle(x: ExprId, i: ExprId, component: Option<ExprId>, pool: &ExprPool) -> R<ExprId> {
    if !is_symbol(x, pool) {
        return Err(PairSumError::Malformed(format!(
            "the coordinate base {} is not a symbol",
            pool.display(x)
        )));
    }
    Ok(match component {
        None => pool.func(INDEXED, vec![x, i]),
        Some(c) => pool.func(INDEXED, vec![x, i, c]),
    })
}

fn plus_one(i: ExprId, pool: &ExprPool) -> ExprId {
    pool.add(vec![i, pool.integer(1)])
}

/// `Σ_{lo ≤ i < j ≤ hi} body` as `Sum(Sum(body, j, i + 1, hi), i, lo, hi)`.
///
/// # Errors
///
/// `E-MB-002` ([`PairSumError::Malformed`]) for a malformed sum, or when
/// `i == j`.
pub fn pair_sum(
    body: ExprId,
    i: ExprId,
    j: ExprId,
    lo: ExprId,
    hi: ExprId,
    pool: &ExprPool,
) -> R<ExprId> {
    if i == j {
        return Err(PairSumError::Malformed(
            "a pair sum needs two distinct indices".into(),
        ));
    }
    let err = |e: super::error::PdeError| PairSumError::Malformed(e.to_string());
    let inner = super::sum::sum(body, j, plus_one(i, pool), hi, pool).map_err(err)?;
    super::sum::sum(inner, i, lo, hi, pool).map_err(err)
}

/// `∏_{lo ≤ i < j ≤ hi} body` as `Product(Product(body, j, i + 1, hi), i,
/// lo, hi)` — a Jastrow factor.
///
/// # Errors
///
/// `E-MB-002` for a malformed product, or when `i == j`.
pub fn pair_product(
    body: ExprId,
    i: ExprId,
    j: ExprId,
    lo: ExprId,
    hi: ExprId,
    pool: &ExprPool,
) -> R<ExprId> {
    if i == j {
        return Err(PairSumError::Malformed(
            "a pair product needs two distinct indices".into(),
        ));
    }
    let inner = product(body, j, plus_one(i, pool), hi, pool)?;
    product(inner, i, lo, hi, pool)
}

/// Most terms one range of [`expand_finite`] may produce.
const MAX_RANGE_TERMS: i128 = 100_000;

/// Most terms one [`expand_finite`] call may produce over all its ranges.
///
/// The per-range cap alone does not bound the work: two nested ranges of
/// `100 000` terms whose inner body uses both indices (`Indexed(x, i·j)`) make
/// a different inner sum for each outer term, which the memo cannot share —
/// ten billion substitutions, each within the per-range cap.
///
/// The check is made when a literal range is entered, charging its own terms
/// plus `count × m`, where `m` is the largest literal range inside its body
/// that depends on its index ([`dependent_inner_terms`]). That is a lower
/// bound of what the nest will produce: it takes the largest inner range, not
/// the product over deeper levels, and an inner range whose bounds become
/// literal only after substitution is charged when it is entered — such nests
/// are refused part-way rather than up front. Nests of about a million terms
/// or more are refused; the main branch expanded them (slowly), e.g.
/// `Σᵢ Σⱼ (i + j + k)` over `1000 × 1000`, or three levels of `80 × 100 × 150`.
const MAX_EXPANSION_TERMS: i128 = 1_000_000;

/// `expr` with every `Sum` and `Product` whose bounds evaluate to integers
/// expanded into explicit sums and products — outer first, so dependent
/// bounds (`Sum(…, j, i + 1, 4)` inside a sum over `i`) expand too.  Sums and
/// products with symbolic bounds are left in place (their bodies are still
/// expanded).  The result is simplified.
///
/// # Errors
///
/// `E-MB-009` for a range longer than `100 000` terms, or for an expansion
/// producing more than `1 000 000` terms over all its ranges.
pub fn expand_finite(expr: ExprId, pool: &ExprPool) -> R<ExprId> {
    Ok(simplify(expand_finite_raw(expr, pool)?, pool).value)
}

/// How a node is rebuilt from its expanded children, once they are done.
enum Rebuild {
    /// A finite range: the children are its terms.
    Range { is_sum: bool },
    /// A range with symbolic bounds: the one child is its body.
    Symbolic {
        is_sum: bool,
        k: ExprId,
        lo: ExprId,
        hi: ExprId,
    },
    /// Any other node: the children are its operands.
    Node,
}

/// The largest literal range directly or indirectly inside `body` whose own
/// body mentions `k` — the terms one substitution of `k` will make it
/// produce afresh (the memo cannot share them). `0` when there is none.
fn dependent_inner_terms(body: ExprId, k: ExprId, pool: &ExprPool) -> i128 {
    let mut most = 0;
    let mut stack = vec![body];
    let mut seen = std::collections::HashSet::new();
    while let Some(n) = stack.pop() {
        if !seen.insert(n) {
            continue;
        }
        if let Some((b, _, lo, hi)) = sum_parts(n, pool).or_else(|| product_parts(n, pool)) {
            if let (Some(a), Some(z)) = (int_literal(lo, pool), int_literal(hi, pool)) {
                if crate::kernel::subs::mentions_var(b, k, pool) {
                    most = most.max((i128::from(z) - i128::from(a) + 1).max(0));
                }
            }
        }
        pool.with(n, |d| match d {
            ExprData::Add(xs) | ExprData::Mul(xs) => stack.extend_from_slice(xs),
            ExprData::Func { args, .. } => stack.extend_from_slice(args),
            ExprData::Pow { base, exp } => {
                stack.push(*base);
                stack.push(*exp);
            }
            _ => {}
        });
    }
    most
}

/// [`expand_finite`] before simplification.
///
/// An explicit work stack, not recursion: a deep expression (a long chain of
/// nested function calls) would otherwise overflow the native stack, which in
/// the Python binding terminates the interpreter instead of raising.
fn expand_finite_raw(expr: ExprId, pool: &ExprPool) -> R<ExprId> {
    enum Step {
        Enter(ExprId),
        Exit(ExprId, Rebuild, Vec<ExprId>),
    }
    let mut memo: HashMap<ExprId, ExprId> = HashMap::new();
    let mut produced: i128 = 0;
    let mut stack = vec![Step::Enter(expr)];
    while let Some(step) = stack.pop() {
        match step {
            Step::Enter(e) => {
                if memo.contains_key(&e) {
                    continue;
                }
                let head = sum_parts(e, pool)
                    .map(|p| (p, true))
                    .or_else(|| product_parts(e, pool).map(|p| (p, false)));
                let (rebuild, kids) = if let Some(((body, k, lo, hi), is_sum)) = head {
                    let lo_v = int_literal(simplify(lo, pool).value, pool);
                    let hi_v = int_literal(simplify(hi, pool).value, pool);
                    match (lo_v, hi_v) {
                        (Some(a), Some(b)) => {
                            let count = (i128::from(b) - i128::from(a) + 1).max(0);
                            if count > MAX_RANGE_TERMS {
                                return Err(PairSumError::ConcreteN(format!(
                                    "{count} terms is more than the cap of {MAX_RANGE_TERMS}"
                                )));
                            }
                            // An inner range whose body uses this index is a
                            // different sum for every term here; charge its
                            // terms now, so a nest too large in total is
                            // refused before it is expanded rather than after
                            // a million substitutions.
                            let inner = dependent_inner_terms(body, k, pool);
                            produced += count;
                            if produced.saturating_add(count.saturating_mul(inner))
                                > MAX_EXPANSION_TERMS
                            {
                                // Name the range by its index and bounds only:
                                // displaying the input (or the range body)
                                // recurses, and the input may be deep.
                                return Err(PairSumError::ConcreteN(format!(
                                    "the range over {} from {a} to {b} nests ranges that \
                                     need more than {MAX_EXPANSION_TERMS} terms in total",
                                    pool.display(k)
                                )));
                            }
                            let terms = (a..=b)
                                .map(|v| {
                                    let mut m = HashMap::new();
                                    m.insert(k, pool.integer(v));
                                    crate::kernel::subs::subs(body, &m, pool)
                                })
                                .collect();
                            (Rebuild::Range { is_sum }, terms)
                        }
                        _ => (Rebuild::Symbolic { is_sum, k, lo, hi }, vec![body]),
                    }
                } else {
                    let kids: Vec<ExprId> = match pool.get(e) {
                        ExprData::Add(xs) | ExprData::Mul(xs) => xs,
                        ExprData::Func { args, .. } => args,
                        ExprData::Pow { base, exp } => vec![base, exp],
                        _ => vec![],
                    };
                    (Rebuild::Node, kids)
                };
                let pending: Vec<ExprId> = kids.iter().rev().copied().collect();
                stack.push(Step::Exit(e, rebuild, kids));
                stack.extend(pending.into_iter().map(Step::Enter));
            }
            Step::Exit(e, rebuild, kids) => {
                let new: Vec<ExprId> = kids.iter().map(|k| memo[k]).collect();
                let out = match rebuild {
                    Rebuild::Range { is_sum } => match (new.len(), is_sum) {
                        (0, true) => pool.integer(0),
                        (0, false) => pool.integer(1),
                        (1, _) => new[0],
                        (_, true) => pool.add(new),
                        (_, false) => pool.mul(new),
                    },
                    Rebuild::Symbolic { is_sum, k, lo, hi } => {
                        pool.func(if is_sum { SUM } else { PRODUCT }, vec![new[0], k, lo, hi])
                    }
                    Rebuild::Node if new == kids => e,
                    Rebuild::Node => match pool.get(e) {
                        ExprData::Add(_) => pool.add(new),
                        ExprData::Mul(_) => pool.mul(new),
                        ExprData::Func { name, .. } => pool.func(name, new),
                        ExprData::Pow { .. } => pool.pow(new[0], new[1]),
                        _ => e,
                    },
                };
                memo.insert(e, out);
            }
        }
    }
    Ok(memo[&expr])
}

// ---------------------------------------------------------------------------
// Particle systems and options
// ---------------------------------------------------------------------------

/// `N` particles with `dim` coordinates each: particle `i`'s coordinates are
/// `Indexed(x, i)` (`dim = 1`) or `Indexed(x, i, c)`, `c = 1 … dim`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ParticleSystem {
    /// The coordinate base symbol `x`.
    pub x: ExprId,
    /// The particle number, a symbol (`N`).
    pub n: ExprId,
    /// Coordinates per particle (`D`), at least 1.
    pub dim: usize,
}

impl ParticleSystem {
    /// A system of `n` particles in `dim` dimensions with coordinates on the
    /// base `x`.
    ///
    /// # Errors
    ///
    /// `E-MB-001` when `x` or `n` is not a symbol or `dim` is zero.
    pub fn new(x: ExprId, n: ExprId, dim: usize, pool: &ExprPool) -> R<Self> {
        if !is_symbol(x, pool) || !is_symbol(n, pool) {
            return Err(PairSumError::InvalidSystem(format!(
                "the coordinate base {} and particle number {} must be symbols",
                pool.display(x),
                pool.display(n)
            )));
        }
        if dim == 0 {
            return Err(PairSumError::InvalidSystem(
                "the dimension must be at least 1".into(),
            ));
        }
        if x == n {
            return Err(PairSumError::InvalidSystem(
                "the coordinate base and the particle number must differ".into(),
            ));
        }
        Ok(ParticleSystem { x, n, dim })
    }

    /// The coordinate `c` (0-based) of particle `i` as an expression.
    pub fn coordinate(&self, i: ExprId, c: usize, pool: &ExprPool) -> ExprId {
        if self.dim == 1 {
            pool.func(INDEXED, vec![self.x, i])
        } else {
            pool.func(INDEXED, vec![self.x, i, pool.integer(c as i64 + 1)])
        }
    }
}

/// Options of [`verify_many_body`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ManyBodyOptions {
    /// The kinetic coefficient `c` of `H = −c Σ_m Δ_m + V` (`None`: `1/2`).
    pub kinetic: Option<ExprId>,
    /// Particle numbers for the exact concrete-`N` cross-check.
    pub concrete: Vec<u32>,
}

impl Default for ManyBodyOptions {
    fn default() -> Self {
        ManyBodyOptions {
            kinetic: None,
            concrete: vec![2, 3, 4],
        }
    }
}

impl ManyBodyOptions {
    /// The defaults: kinetic coefficient `1/2`, concrete checks at `N = 2, 3, 4`.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the kinetic coefficient.
    pub fn with_kinetic(mut self, c: ExprId) -> Self {
        self.kinetic = Some(c);
        self
    }

    /// Set the concrete particle numbers (empty: none).
    pub fn with_concrete(mut self, ns: Vec<u32>) -> Self {
        self.concrete = ns;
        self
    }
}

// ---------------------------------------------------------------------------
// Body forms
// ---------------------------------------------------------------------------

/// `Σ_{distinct k-tuples ∉ marks} f`.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Term {
    /// Sorted, distinct marked labels (index symbols).
    marks: Vec<ExprId>,
    /// Number of tuple slots.
    slots: usize,
    /// The summand, in slot / mark coordinate symbols.
    f: ExprId,
}

type Form = Vec<Term>;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Loc {
    Slot(usize),
    Mark(ExprId),
}

struct Ctx<'a> {
    sys: ParticleSystem,
    pool: &'a ExprPool,
    marks: RefCell<Vec<ExprId>>,
}

impl<'a> Ctx<'a> {
    fn new(sys: ParticleSystem, pool: &'a ExprPool) -> Self {
        Ctx {
            sys,
            pool,
            marks: RefCell::new(Vec::new()),
        }
    }

    fn mark_no(&self, m: ExprId) -> usize {
        let mut ms = self.marks.borrow_mut();
        if let Some(p) = ms.iter().position(|&x| x == m) {
            return p;
        }
        ms.push(m);
        ms.len() - 1
    }

    fn sym(&self, name: String) -> ExprId {
        self.pool.symbol(name, Domain::Real)
    }

    /// Coordinate symbol of `loc`, component `c`; `t` selects the
    /// half-angle variable.
    fn coord(&self, loc: Loc, c: usize, t: bool) -> ExprId {
        let p = if t { "t" } else { "" };
        match loc {
            Loc::Slot(r) => self.sym(format!("__mb_{p}s{r}_{c}")),
            Loc::Mark(m) => {
                let no = self.mark_no(m);
                self.sym(format!("__mb_{p}m{no}_{c}"))
            }
        }
    }

    fn rename_map(&self, pairs: &[(Loc, Loc)]) -> HashMap<ExprId, ExprId> {
        let mut m = HashMap::new();
        for &(a, b) in pairs {
            for c in 0..self.sys.dim {
                for t in [false, true] {
                    m.insert(self.coord(a, c, t), self.coord(b, c, t));
                }
            }
        }
        m
    }

    fn rename(&self, f: ExprId, pairs: &[(Loc, Loc)]) -> ExprId {
        if pairs.is_empty() {
            return f;
        }
        crate::kernel::subs::subs(f, &self.rename_map(pairs), self.pool)
    }

    fn uses(&self, syms: &BTreeSet<ExprId>, loc: Loc) -> bool {
        (0..self.sys.dim).any(|c| {
            syms.contains(&self.coord(loc, c, false)) || syms.contains(&self.coord(loc, c, true))
        })
    }

    fn int(&self, v: i64) -> ExprId {
        self.pool.integer(v)
    }

    fn scale(&self, f: ExprId, c: ExprId) -> ExprId {
        self.pool.mul(vec![c, f])
    }

    /// `N − a`.
    fn n_minus(&self, a: usize) -> ExprId {
        if a == 0 {
            self.sys.n
        } else {
            self.pool.add(vec![self.sys.n, self.int(-(a as i64))])
        }
    }
}

fn add_terms(a: &mut Form, b: Form) {
    a.extend(b);
}

fn scale_form(ctx: &Ctx, form: Form, c: ExprId) -> Form {
    form.into_iter()
        .map(|t| Term {
            f: ctx.scale(t.f, c),
            ..t
        })
        .collect()
}

fn check_order(k: usize) -> R<()> {
    if k > MAX_BODY_ORDER {
        return Err(PairSumError::BodyOrderExceeded(format!(
            "{k} slots is more than the cap of {MAX_BODY_ORDER}"
        )));
    }
    Ok(())
}

/// Remove slot `r` (renumbering the slots above it down by one) after
/// renaming slot `r` to `to` in `f`.
fn collapse_slot(ctx: &Ctx, f: ExprId, slots: usize, r: usize, to: Loc) -> ExprId {
    let mut pairs = vec![(Loc::Slot(r), to)];
    for q in r + 1..slots {
        pairs.push((Loc::Slot(q), Loc::Slot(q - 1)));
    }
    ctx.rename(f, &pairs)
}

/// `t` rewritten with the marks `target ⊇ t.marks`: each slot either avoids
/// a new mark or equals it.
fn lift(ctx: &Ctx, t: &Term, target: &[ExprId]) -> Form {
    let mut cur = vec![t.clone()];
    for &mu in target {
        if t.marks.contains(&mu) {
            continue;
        }
        let mut next = Vec::new();
        for s in cur {
            let mut marks = s.marks.clone();
            marks.push(mu);
            marks.sort();
            for r in 0..s.slots {
                next.push(Term {
                    marks: marks.clone(),
                    slots: s.slots - 1,
                    f: collapse_slot(ctx, s.f, s.slots, r, Loc::Mark(mu)),
                });
            }
            next.push(Term {
                marks,
                slots: s.slots,
                f: s.f,
            });
        }
        cur = next;
    }
    cur
}

fn union(a: &[ExprId], b: &[ExprId]) -> Vec<ExprId> {
    let mut v: Vec<ExprId> = a.iter().chain(b).copied().collect();
    v.sort();
    v.dedup();
    v
}

/// All partial injections from `0..a` into `0..b`, as `m[p] = Some(q)`.
fn matchings(a: usize, b: usize) -> Vec<Vec<Option<usize>>> {
    fn go(
        p: usize,
        a: usize,
        b: usize,
        used: &mut Vec<bool>,
        cur: &mut Vec<Option<usize>>,
        out: &mut Vec<Vec<Option<usize>>>,
    ) {
        if p == a {
            out.push(cur.clone());
            return;
        }
        cur.push(None);
        go(p + 1, a, b, used, cur, out);
        cur.pop();
        for q in 0..b {
            if !used[q] {
                used[q] = true;
                cur.push(Some(q));
                go(p + 1, a, b, used, cur, out);
                cur.pop();
                used[q] = false;
            }
        }
    }
    let mut out = Vec::new();
    go(0, a, b, &mut vec![false; b], &mut Vec::new(), &mut out);
    out
}

fn mul_forms(ctx: &Ctx, a: &Form, b: &Form) -> R<Form> {
    let mut out = Vec::new();
    for ta in a {
        for tb in b {
            let marks = union(&ta.marks, &tb.marks);
            for la in lift(ctx, ta, &marks) {
                for lb in lift(ctx, tb, &marks) {
                    for m in matchings(la.slots, lb.slots) {
                        // B slot q ↦ result slot.
                        let mut target: Vec<Option<usize>> = vec![None; lb.slots];
                        for (p, mq) in m.iter().enumerate() {
                            if let Some(q) = mq {
                                target[*q] = Some(p);
                            }
                        }
                        let mut next = la.slots;
                        let mut pairs = Vec::new();
                        for (q, tq) in target.iter().enumerate() {
                            let to = match tq {
                                Some(p) => *p,
                                None => {
                                    next += 1;
                                    next - 1
                                }
                            };
                            if to != q {
                                pairs.push((Loc::Slot(q), Loc::Slot(to)));
                            }
                        }
                        check_order(next)?;
                        let fb = ctx.rename(lb.f, &pairs);
                        out.push(Term {
                            marks: marks.clone(),
                            slots: next,
                            f: ctx.pool.mul(vec![la.f, fb]),
                        });
                    }
                }
            }
        }
    }
    Ok(out)
}

/// `∂/∂x_{m,c}` of a body form (each slot splits into `= m` / `≠ m`).
fn diff_mark(ctx: &Ctx, form: &Form, m: ExprId, c: usize) -> R<Form> {
    let var = ctx.coord(Loc::Mark(m), c, false);
    let mut out = Vec::new();
    for t in form {
        let target = union(&t.marks, &[m]);
        for l in lift(ctx, t, &target) {
            let d = crate::diff::diff(l.f, var, ctx.pool)
                .map_err(|e| PairSumError::Differentiation(e.to_string()))?
                .value;
            if d != ctx.int(0) {
                out.push(Term { f: d, ..l });
            }
        }
    }
    Ok(out)
}

/// `Σ_{k ∉ others} form`, where `form` was built for `k` distinct from the
/// marks `others` (which all its terms are lifted to).
fn sum_mark_into_slot(ctx: &Ctx, form: &Form, k: ExprId, others: &[ExprId]) -> R<Form> {
    let mut out = Vec::new();
    for t in form {
        if !t.marks.contains(&k) {
            out.push(Term {
                f: ctx.scale(t.f, ctx.n_minus(others.len())),
                ..t.clone()
            });
            continue;
        }
        let mut target: Vec<ExprId> = others.to_vec();
        target.push(k);
        target.sort();
        target.dedup();
        for l in lift(ctx, t, &target) {
            let marks: Vec<ExprId> = l.marks.iter().copied().filter(|&x| x != k).collect();
            check_order(l.slots + 1)?;
            out.push(Term {
                marks,
                slots: l.slots + 1,
                f: ctx.rename(l.f, &[(Loc::Mark(k), Loc::Slot(l.slots))]),
            });
        }
    }
    Ok(out)
}

fn swap_marks(ctx: &Ctx, form: &Form, a: ExprId, b: ExprId) -> Form {
    form.iter()
        .map(|t| {
            let mut marks: Vec<ExprId> = t
                .marks
                .iter()
                .map(|&x| {
                    if x == a {
                        b
                    } else if x == b {
                        a
                    } else {
                        x
                    }
                })
                .collect();
            marks.sort();
            Term {
                marks,
                slots: t.slots,
                f: ctx.rename(
                    t.f,
                    &[(Loc::Mark(a), Loc::Mark(b)), (Loc::Mark(b), Loc::Mark(a))],
                ),
            }
        })
        .collect()
}

fn neg_form(ctx: &Ctx, form: &Form) -> Form {
    scale_form(ctx, form.clone(), ctx.int(-1))
}

// ---------------------------------------------------------------------------
// Expression → body form
// ---------------------------------------------------------------------------

fn is_binder_head(e: ExprId, pool: &ExprPool) -> bool {
    pool.with(e, |d| matches!(d, ExprData::Func { name, args } if (name == SUM || name == PRODUCT) && args.len() == 4))
}

fn contains_binder(e: ExprId, pool: &ExprPool) -> bool {
    let mut stack = vec![e];
    let mut seen = std::collections::HashSet::new();
    while let Some(n) = stack.pop() {
        if !seen.insert(n) {
            continue;
        }
        if is_binder_head(n, pool) {
            return true;
        }
        pool.with(n, |d| match d {
            ExprData::Add(xs) | ExprData::Mul(xs) => stack.extend_from_slice(xs),
            ExprData::Func { args, .. } => stack.extend_from_slice(args),
            ExprData::Pow { base, exp } => {
                stack.push(*base);
                stack.push(*exp);
            }
            _ => {}
        });
    }
    false
}

/// Every particle coordinate node of base `x` in `e`, with its index and
/// 0-based component.
fn coordinate_nodes(ctx: &Ctx, e: ExprId) -> R<Vec<(ExprId, ExprId, usize)>> {
    let pool = ctx.pool;
    let mut out = Vec::new();
    let mut stack = vec![e];
    let mut seen = std::collections::HashSet::new();
    while let Some(n) = stack.pop() {
        if !seen.insert(n) {
            continue;
        }
        let data = pool.get(n);
        if let ExprData::Func { name, args } = &data {
            if name == INDEXED && !args.is_empty() && args[0] == ctx.sys.x {
                let c = match (args.len(), ctx.sys.dim) {
                    (2, 1) => 0,
                    (3, d) if d > 1 => match int_literal(args[2], pool) {
                        Some(c) if c >= 1 && c as usize <= d => c as usize - 1,
                        _ => {
                            return Err(PairSumError::Unsupported(format!(
                                "{}: the component must be an integer 1 … {d} (expand component sums first)",
                                pool.display(n)
                            )))
                        }
                    },
                    _ => {
                        return Err(PairSumError::Unsupported(format!(
                            "{}: particles have {} coordinate(s); write {}",
                            pool.display(n),
                            ctx.sys.dim,
                            if ctx.sys.dim == 1 { "Indexed(x, i)" } else { "Indexed(x, i, c)" }
                        )))
                    }
                };
                out.push((n, args[1], c));
                continue;
            }
        }
        match data {
            ExprData::Add(xs) | ExprData::Mul(xs) => stack.extend(xs),
            ExprData::Func { args, .. } => stack.extend(args),
            ExprData::Pow { base, exp } => {
                stack.push(base);
                stack.push(exp);
            }
            _ => {}
        }
    }
    Ok(out)
}

/// The free particle labels of `e`: indices of coordinates of base `x` not
/// bound by an enclosing `Sum` / `Product` inside `e`.
///
/// Computed bottom-up, once per distinct node: a node's free labels are its
/// children's, minus the index a binder binds. A walk that carried the bound
/// labels down instead revisited every shared subexpression once per path to
/// it — `e₀ = x`, `eₙ₊₁ = sin eₙ + cos eₙ` has `2ⁿ` paths to `x`, a billion
/// at depth 30 for an input of ninety nodes.
fn free_labels(ctx: &Ctx, e: ExprId) -> R<Vec<ExprId>> {
    let pool = ctx.pool;
    let mut memo: HashMap<ExprId, BTreeSet<ExprId>> = HashMap::new();
    let mut stack: Vec<(ExprId, bool)> = vec![(e, false)];
    while let Some((n, children_done)) = stack.pop() {
        if memo.contains_key(&n) {
            continue;
        }
        if let Some((base, idx)) = indexed_parts(n, pool).or_else(|| {
            pool.with(n, |d| match d {
                ExprData::Func { name, args } if name == INDEXED && args.len() == 3 => {
                    Some((args[0], args[1]))
                }
                _ => None,
            })
        }) {
            if base == ctx.sys.x {
                if !is_symbol(idx, pool) {
                    return Err(PairSumError::Unsupported(format!(
                        "{}: particle labels must be symbols for symbolic N",
                        pool.display(n)
                    )));
                }
                memo.insert(n, BTreeSet::from([idx]));
                continue;
            }
        }
        let binder = sum_parts(n, pool).or_else(|| product_parts(n, pool));
        let kids: Vec<ExprId> = match binder {
            Some((body, _, lo, hi)) => vec![lo, hi, body],
            None => match pool.get(n) {
                ExprData::Add(xs) | ExprData::Mul(xs) => xs,
                ExprData::Func { args, .. } => args,
                ExprData::Pow { base, exp } => vec![base, exp],
                _ => vec![],
            },
        };
        if !children_done {
            stack.push((n, true));
            stack.extend(kids.iter().rev().map(|&k| (k, false)));
            continue;
        }
        let mut free = BTreeSet::new();
        match binder {
            Some((body, k, lo, hi)) => {
                free.extend(memo[&lo].iter().copied());
                free.extend(memo[&hi].iter().copied());
                free.extend(memo[&body].iter().copied().filter(|&l| l != k));
            }
            None => {
                for k in &kids {
                    free.extend(memo[k].iter().copied());
                }
            }
        }
        memo.insert(n, free);
    }
    Ok(memo.remove(&e).unwrap_or_default().into_iter().collect())
}

/// A binder-free expression as a 0-slot term.
fn leaf(ctx: &Ctx, e: ExprId, bound: &[ExprId]) -> R<Term> {
    let pool = ctx.pool;
    let nodes = coordinate_nodes(ctx, e)?;
    let mut map = HashMap::new();
    let mut marks = Vec::new();
    for (node, idx, c) in nodes {
        if !is_symbol(idx, pool) {
            return Err(PairSumError::Unsupported(format!(
                "{}: particle labels must be symbols for symbolic N",
                pool.display(node)
            )));
        }
        map.insert(node, ctx.coord(Loc::Mark(idx), c, false));
        marks.push(idx);
    }
    marks.sort();
    marks.dedup();
    let f = crate::kernel::subs::subs(e, &map, pool);
    for &lab in marks.iter().chain(bound) {
        if mentions(f, lab, pool) {
            return Err(PairSumError::Unsupported(format!(
                "{} depends on the particle label {} itself, not only through coordinates",
                pool.display(e),
                pool.display(lab)
            )));
        }
    }
    let zero_div = crate::simplify::find_division_by_zero(f, pool)
        .or_else(|| crate::simplify::find_division_by_zero(simplify(f, pool).value, pool));
    if let Some(z) = zero_div {
        return Err(PairSumError::SingularDiagonal(format!(
            "{} divides by {} = 0",
            pool.display(e),
            pool.display(z)
        )));
    }
    Ok(Term { marks, slots: 0, f })
}

fn is_one(e: ExprId, pool: &ExprPool) -> bool {
    int_literal(e, pool) == Some(1)
}

fn same(a: ExprId, b: ExprId, pool: &ExprPool) -> bool {
    a == b
        || simplify(pool.add(vec![a, pool.mul(vec![pool.integer(-1), b])]), pool).value
            == pool.integer(0)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SymMode {
    /// The chain summand must be exchange-symmetric.
    Value,
    /// Only the gradient must be (a `log` of a Jastrow factor).
    Gradient,
}

fn conv(ctx: &Ctx, e: ExprId, bound: &mut Vec<ExprId>, mode: SymMode) -> R<Form> {
    let pool = ctx.pool;
    if !contains_binder(e, pool) {
        let t = leaf(ctx, e, bound)?;
        return Ok(if t.f == ctx.int(0) { vec![] } else { vec![t] });
    }
    if let Some((body, k, lo, hi)) = sum_parts(e, pool) {
        return conv_sum(ctx, body, k, lo, hi, bound, mode);
    }
    if product_parts(e, pool).is_some() {
        return Err(PairSumError::Unsupported(
            "a Product is only allowed as a factor of a wavefunction".into(),
        ));
    }
    match pool.get(e) {
        ExprData::Add(xs) => {
            let mut out = Vec::new();
            // Sums over sorted labels avoiding a free label m, split into the
            // regions below / above m (the rendering of a marked term).
            let mut regions: BTreeMap<(ExprId, usize, ExprId), (Vec<usize>, ExprId)> =
                BTreeMap::new();
            let mut others = Vec::new();
            for &x in &xs {
                match parse_region(ctx, x) {
                    Some(r) => {
                        let canon_labels: Vec<ExprId> = (0..r.labels.len())
                            .map(|q| pool.symbol(format!("__mb_lab{q}"), Domain::Integer))
                            .collect();
                        let map: HashMap<ExprId, ExprId> = r
                            .labels
                            .iter()
                            .copied()
                            .zip(canon_labels.iter().copied())
                            .collect();
                        let body = crate::kernel::subs::subs(r.body, &map, pool);
                        regions
                            .entry((r.m, r.labels.len(), body))
                            .or_insert_with(|| (Vec::new(), body))
                            .0
                            .push(r.below);
                    }
                    None => others.push(x),
                }
            }
            for ((m, k, _), (mut belows, body)) in regions {
                belows.sort_unstable();
                if belows != (0..=k).collect::<Vec<_>>() {
                    return Err(PairSumError::Unsupported(format!(
                        "a sum ordered relative to the free label {} without its other regions \
                         (Σ_{{j<m}} needs Σ_{{j>m}} with the same summand)",
                        pool.display(m)
                    )));
                }
                add_terms(&mut out, conv_avoiding(ctx, body, m, k, bound, mode)?);
            }
            let xs = others;
            let (plain, rest): (Vec<ExprId>, Vec<ExprId>) =
                xs.iter().partition(|&&x| !contains_binder(x, pool));
            if !plain.is_empty() {
                let p = if plain.len() == 1 {
                    plain[0]
                } else {
                    pool.add(plain)
                };
                add_terms(&mut out, conv(ctx, p, bound, mode)?);
            }
            for x in rest {
                add_terms(&mut out, conv(ctx, x, bound, mode)?);
            }
            Ok(out)
        }
        ExprData::Mul(xs) => {
            let (plain, rest): (Vec<ExprId>, Vec<ExprId>) =
                xs.iter().partition(|&&x| !contains_binder(x, pool));
            let mut acc: Form = if plain.is_empty() {
                vec![Term {
                    marks: vec![],
                    slots: 0,
                    f: ctx.int(1),
                }]
            } else {
                let p = if plain.len() == 1 {
                    plain[0]
                } else {
                    pool.mul(plain)
                };
                conv(ctx, p, bound, mode)?
            };
            for x in rest {
                let f = conv(ctx, x, bound, mode)?;
                acc = mul_forms(ctx, &acc, &f)?;
            }
            Ok(acc)
        }
        ExprData::Pow { base, exp } => match int_literal(exp, pool) {
            Some(n) if (1..=8).contains(&n) => {
                let b = conv(ctx, base, bound, mode)?;
                let mut acc = b.clone();
                for _ in 1..n {
                    acc = mul_forms(ctx, &acc, &b)?;
                }
                Ok(acc)
            }
            _ => Err(PairSumError::Unsupported(format!(
                "{}: only positive integer powers (≤ 8) of a symbolic-N sum are supported",
                pool.display(e)
            ))),
        },
        _ => Err(PairSumError::Unsupported(format!(
            "{}: a function of a symbolic-N sum has no body-sum form",
            pool.display(e)
        ))),
    }
}

/// The ordered chain `k = i_1 < i_2 < …` (or `>`) starting at `Sum(body, k,
/// 1, N)`: the indices and the innermost body.
fn chain(ctx: &Ctx, body: ExprId, k: ExprId) -> (Vec<ExprId>, ExprId) {
    let pool = ctx.pool;
    let mut idx = vec![k];
    let mut cur = body;
    let mut dir = 0i8;
    while let Some((b2, k2, lo2, hi2)) = sum_parts(cur, pool) {
        let last = *idx.last().expect("non-empty");
        let up = same(hi2, ctx.sys.n, pool) && same(lo2, plus_one(last, pool), pool);
        let down = is_one(lo2, pool) && same(hi2, pool.add(vec![last, pool.integer(-1)]), pool);
        let d = if up {
            1
        } else if down {
            -1
        } else {
            break;
        };
        if dir != 0 && d != dir {
            break;
        }
        dir = d;
        idx.push(k2);
        cur = b2;
    }
    (idx, cur)
}

fn conv_sum(
    ctx: &Ctx,
    body: ExprId,
    k: ExprId,
    lo: ExprId,
    hi: ExprId,
    bound: &mut Vec<ExprId>,
    mode: SymMode,
) -> R<Form> {
    let pool = ctx.pool;
    if !is_one(lo, pool) || !same(hi, ctx.sys.n, pool) {
        return Err(PairSumError::Unsupported(format!(
            "a sum over {} from {} to {}: symbolic-N sums run over 1 … {} (or form an ordered chain i < j)",
            pool.display(k),
            pool.display(lo),
            pool.display(hi),
            pool.display(ctx.sys.n)
        )));
    }
    let (idx, inner) = chain(ctx, body, k);
    if idx.len() == 1 {
        // Σ_k body over all k: k ∉ F gives a new slot, k = μ ∈ F a diagonal.
        let all_free = free_labels(ctx, body)?;
        let others: Vec<ExprId> = all_free.iter().copied().filter(|&x| x != k).collect();
        bound.push(k);
        let b = conv(ctx, body, bound, mode);
        bound.pop();
        let mut out = sum_mark_into_slot(ctx, &b?, k, &others)?;
        for &mu in &others {
            let mut map = HashMap::new();
            map.insert(k, mu);
            let diag = crate::kernel::subs::subs(body, &map, pool);
            add_terms(&mut out, conv(ctx, diag, bound, mode)?);
        }
        return Ok(out);
    }
    // An ordered chain: Σ_{i_1 < … < i_p} B = (1/p!) Σ_{distinct} B for an
    // exchange-symmetric B.
    let p = idx.len();
    check_order(p)?;
    let free = free_labels(ctx, inner)?;
    if let Some(&bad) = free.iter().find(|x| !idx.contains(x)) {
        return Err(PairSumError::Unsupported(format!(
            "an ordered sum over {} depends on the outer index {}; write it with full sums",
            pool.display(k),
            pool.display(bad)
        )));
    }
    bound.extend(idx.iter().copied());
    let b = conv(ctx, inner, bound, mode);
    for _ in 0..p {
        bound.pop();
    }
    let mut sorted = idx.clone();
    sorted.sort();
    let b: Form = b?.iter().flat_map(|t| lift(ctx, t, &sorted)).collect();
    let b = symmetric_chain_body(ctx, b, &idx, mode)?;
    let mut cur = b;
    for t in (0..p).rev() {
        let others: Vec<ExprId> = idx[..t].to_vec();
        cur = sum_mark_into_slot(ctx, &cur, idx[t], &others)?;
    }
    let fact: i64 = (1..=p as i64).product();
    Ok(scale_form(ctx, cur, pool.rational(1, fact)))
}

/// A sorted-label sum `Σ_{l_1 < … < l_k, all ≠ m}` split into the regions
/// below / above the free label `m`.
struct Region {
    m: ExprId,
    labels: Vec<ExprId>,
    below: usize,
    body: ExprId,
}

fn parse_region(ctx: &Ctx, e: ExprId) -> Option<Region> {
    let pool = ctx.pool;
    let mut ranges = Vec::new();
    let mut cur = e;
    while let Some((b, k, lo, hi)) = sum_parts(cur, pool) {
        ranges.push((k, lo, hi));
        cur = b;
    }
    if ranges.is_empty() {
        return None;
    }
    let labels: Vec<ExprId> = ranges.iter().map(|r| r.0).collect();
    let sym_of = |v: ExprId| -> Option<ExprId> {
        let s = simplify(v, pool).value;
        (is_symbol(s, pool) && !labels.contains(&s) && s != ctx.sys.n).then_some(s)
    };
    let (_, lo0, hi0) = ranges[0];
    let m = sym_of(pool.add(vec![hi0, pool.integer(1)]))
        .filter(|_| is_one(lo0, pool))
        .or_else(|| sym_of(pool.add(vec![lo0, pool.integer(-1)])))?;
    let m_minus = pool.add(vec![m, pool.integer(-1)]);
    let below = ranges
        .iter()
        .take_while(|r| same(r.2, m_minus, pool))
        .count();
    for (r, &(_, lo, hi)) in ranges.iter().enumerate() {
        let want_lo = if r == below {
            plus_one(m, pool)
        } else if r == 0 {
            pool.integer(1)
        } else {
            plus_one(labels[r - 1], pool)
        };
        let want_hi = if r < below { m_minus } else { ctx.sys.n };
        if !same(lo, want_lo, pool) || !same(hi, want_hi, pool) {
            return None;
        }
    }
    Some(Region {
        m,
        labels,
        below,
        body: cur,
    })
}

/// `Σ_{l_1 < … < l_k, all ≠ m} body` (labels `__mb_lab0 …` in `body`).
fn conv_avoiding(
    ctx: &Ctx,
    body: ExprId,
    m: ExprId,
    k: usize,
    bound: &mut Vec<ExprId>,
    mode: SymMode,
) -> R<Form> {
    let pool = ctx.pool;
    check_order(k)?;
    let idx: Vec<ExprId> = (0..k)
        .map(|q| pool.symbol(format!("__mb_lab{q}"), Domain::Integer))
        .collect();
    let free = free_labels(ctx, body)?;
    if let Some(&bad) = free.iter().find(|x| !idx.contains(x) && **x != m) {
        return Err(PairSumError::Unsupported(format!(
            "a sum avoiding {} depends on the further index {}",
            pool.display(m),
            pool.display(bad)
        )));
    }
    bound.extend(idx.iter().copied());
    let b = conv(ctx, body, bound, mode);
    for _ in 0..k {
        bound.pop();
    }
    let mut all = idx.clone();
    all.push(m);
    all.sort();
    let b: Form = b?.iter().flat_map(|t| lift(ctx, t, &all)).collect();
    let b = symmetric_chain_body(ctx, b, &idx, mode)?;
    let mut cur = b;
    for t in (0..k).rev() {
        let mut others: Vec<ExprId> = idx[..t].to_vec();
        others.push(m);
        cur = sum_mark_into_slot(ctx, &cur, idx[t], &others)?;
    }
    let fact: i64 = (1..=k as i64).product();
    Ok(scale_form(ctx, cur, pool.rational(1, fact)))
}

/// The body of an ordered chain over `idx`, checked exchange-symmetric (or,
/// in gradient mode, replaced by its symmetrisation when only its gradient
/// is symmetric).
fn symmetric_chain_body(ctx: &Ctx, b: Form, idx: &[ExprId], mode: SymMode) -> R<Form> {
    let pool = ctx.pool;
    let p = idx.len();
    let mut b = b;
    let mut sym_needed = false;
    for w in 0..p - 1 {
        let sw = swap_marks(ctx, &b, idx[w], idx[w + 1]);
        let mut d = b.clone();
        add_terms(&mut d, neg_form(ctx, &sw));
        if decide(ctx, &d)?.0 == ZeroStatus::ProvedZero {
            continue;
        }
        let grad_ok = mode == SymMode::Gradient && {
            let mut ok = true;
            'outer: for &mu in &[idx[w], idx[w + 1]] {
                for c in 0..ctx.sys.dim {
                    let g = diff_mark(ctx, &d, mu, c)?;
                    if decide(ctx, &g)?.0 != ZeroStatus::ProvedZero {
                        ok = false;
                        break 'outer;
                    }
                }
            }
            ok
        };
        if !grad_ok {
            return Err(PairSumError::NotSymmetric(format!(
                "the summand of the ordered sum over {} is not symmetric under {} <-> {}",
                idx.iter()
                    .map(|&x| pool.display(x).to_string())
                    .collect::<Vec<_>>()
                    .join(" < "),
                pool.display(idx[w]),
                pool.display(idx[w + 1])
            )));
        }
        sym_needed = true;
    }
    if sym_needed {
        // Replace B by its average over the relabellings of the chain (same
        // gradient, exchange-symmetric value).
        let perms = permutations(p);
        let mut acc = Vec::new();
        for perm in &perms {
            let mut cur = b.clone();
            // Apply the permutation as a simultaneous relabelling.
            let pairs: Vec<(Loc, Loc)> = (0..p)
                .filter(|&a| perm[a] != a)
                .map(|a| (Loc::Mark(idx[a]), Loc::Mark(idx[perm[a]])))
                .collect();
            cur = cur
                .into_iter()
                .map(|t| Term {
                    f: ctx.rename(t.f, &pairs),
                    ..t
                })
                .collect();
            add_terms(&mut acc, cur);
        }
        b = scale_form(ctx, acc, pool.rational(1, perms.len() as i64));
    }
    Ok(b)
}

fn permutations(p: usize) -> Vec<Vec<usize>> {
    fn go(cur: &mut Vec<usize>, used: &mut Vec<bool>, out: &mut Vec<Vec<usize>>) {
        if cur.len() == used.len() {
            out.push(cur.clone());
            return;
        }
        for i in 0..used.len() {
            if !used[i] {
                used[i] = true;
                cur.push(i);
                go(cur, used, out);
                cur.pop();
                used[i] = false;
            }
        }
    }
    let mut out = Vec::new();
    go(&mut Vec::new(), &mut vec![false; p], &mut out);
    out
}

/// Heads whose derivatives hold only off a set this layer does not track.
const NONSMOOTH: &[&str] = &[
    "floor",
    "ceiling",
    "ceil",
    "round",
    "frac",
    "mod",
    "sign",
    "signum",
    "Heaviside",
    "heaviside",
    "DiracDelta",
    "min",
    "max",
    "Piecewise",
];

/// Refuse inputs this layer would mishandle: symbols named like its internal
/// coordinates (`__mb_…`, which would alias them), conditional and logical
/// nodes (whose branches the coordinate scan does not see), and non-smooth
/// heads (whose derivatives hold only off a set that is not reported).
fn check_input(e: ExprId, pool: &ExprPool) -> R<()> {
    let mut stack = vec![e];
    let mut seen = std::collections::HashSet::new();
    while let Some(n) = stack.pop() {
        if !seen.insert(n) {
            continue;
        }
        match pool.get(n) {
            ExprData::Symbol { name, .. } => {
                if name.starts_with("__mb_") {
                    return Err(PairSumError::Unsupported(format!(
                        "the symbol {name} uses the prefix reserved for internal coordinates"
                    )));
                }
            }
            ExprData::Integer(_) | ExprData::Rational(_) | ExprData::Float(_) => {}
            ExprData::Add(xs) | ExprData::Mul(xs) => stack.extend(xs),
            ExprData::Pow { base, exp } => {
                stack.push(base);
                stack.push(exp);
            }
            ExprData::Func { name, args } => {
                if NONSMOOTH.contains(&name.as_str()) {
                    return Err(PairSumError::Unsupported(format!(
                        "{name} is not smooth: its derivatives hold only off a set this layer does not track"
                    )));
                }
                stack.extend(args);
            }
            _ => {
                return Err(PairSumError::Unsupported(format!(
                    "{}: conditional, logical and other special nodes are not supported",
                    pool.display(n)
                )))
            }
        }
    }
    Ok(())
}

fn to_form(ctx: &Ctx, e: ExprId, mode: SymMode) -> R<Form> {
    check_input(e, ctx.pool)?;
    let e = expand_finite_raw(e, ctx.pool)?;
    conv(ctx, e, &mut Vec::new(), mode)
}

// ---------------------------------------------------------------------------
// log ψ
// ---------------------------------------------------------------------------

fn has_coords(ctx: &Ctx, e: ExprId) -> bool {
    mentions(e, ctx.sys.x, ctx.pool) || contains_binder(e, ctx.pool)
}

/// Whether every symbol of `u` outside the particle coordinates (which are
/// real) has a real domain — so `u` is real.
fn real_apart_from_coordinates(ctx: &Ctx, u: ExprId) -> bool {
    let pool = ctx.pool;
    let mut stack = vec![u];
    let mut seen = std::collections::HashSet::new();
    while let Some(n) = stack.pop() {
        if !seen.insert(n) {
            continue;
        }
        match pool.get(n) {
            ExprData::Func { name, args }
                if name == INDEXED && args.first() == Some(&ctx.sys.x) => {}
            ExprData::Symbol { domain, .. } => {
                if !matches!(
                    domain,
                    Domain::Real | Domain::Integer | Domain::Positive | Domain::NonNegative
                ) {
                    return false;
                }
            }
            ExprData::Add(xs) | ExprData::Mul(xs) => stack.extend(xs),
            ExprData::Func { args, .. } => stack.extend(args),
            ExprData::Pow { base, exp } => {
                stack.push(base);
                stack.push(exp);
            }
            ExprData::Integer(_) | ExprData::Rational(_) | ExprData::Float(_) => {}
            _ => return false,
        }
    }
    true
}

/// `log ψ` up to locally constant terms, with products, powers, `exp`,
/// `Product` and `|·|` expanded (see the module documentation).
fn log_expr(ctx: &Ctx, e: ExprId) -> R<ExprId> {
    let pool = ctx.pool;
    if !has_coords(ctx, e) {
        return Ok(pool.integer(0));
    }
    if let Some((body, k, lo, hi)) = product_parts(e, pool) {
        let inner = log_expr(ctx, body)?;
        return Ok(pool.func(SUM, vec![inner, k, lo, hi]));
    }
    match pool.get(e) {
        ExprData::Mul(xs) => {
            let parts = xs
                .iter()
                .map(|&x| log_expr(ctx, x))
                .collect::<R<Vec<_>>>()?;
            Ok(pool.add(parts))
        }
        ExprData::Pow { base, exp } => {
            if has_coords(ctx, exp) {
                return Err(PairSumError::NotProductForm(format!(
                    "{}: an exponent depends on the coordinates",
                    pool.display(e)
                )));
            }
            Ok(pool.mul(vec![exp, log_expr(ctx, base)?]))
        }
        ExprData::Func { name, args } if name == "exp" && args.len() == 1 => Ok(args[0]),
        ExprData::Func { name, args } if name == "abs" && args.len() == 1 => {
            // `log |u|` and `log u` have the same derivatives only for real
            // `u`: refuse a possibly complex argument (`|exp(I x)|`).
            if !real_apart_from_coordinates(ctx, args[0]) {
                return Err(PairSumError::NotProductForm(format!(
                    "{}: the argument of |·| may be complex; only real arguments are supported",
                    pool.display(e)
                )));
            }
            log_expr(ctx, args[0])
        }
        _ if contains_binder(e, pool) => Err(PairSumError::NotProductForm(format!(
            "{}: ψ must be a product of powers, exponentials and Products",
            pool.display(e)
        ))),
        _ => Ok(pool.func("log", vec![e])),
    }
}

// ---------------------------------------------------------------------------
// Normal form and decision
// ---------------------------------------------------------------------------

fn split_add(e: ExprId, pool: &ExprPool) -> Vec<ExprId> {
    match pool.get(e) {
        ExprData::Add(xs) => xs,
        _ if e == pool.integer(0) => vec![],
        _ => vec![e],
    }
}

/// `(marks, slots, f)` with the slots `f` does not use removed.
fn reduce_unused(ctx: &Ctx, marks: &[ExprId], slots: usize, f: ExprId) -> (usize, ExprId) {
    let mut k = slots;
    let mut f = f;
    loop {
        let syms = super::jet::symbols_of(f, ctx.pool);
        let Some(r) = (0..k).find(|&r| !ctx.uses(&syms, Loc::Slot(r))) else {
            return (k, f);
        };
        // Σ over a slot the summand ignores: N − |M| − (k − 1) labels.
        let count = ctx.n_minus(marks.len() + k - 1);
        let pairs: Vec<(Loc, Loc)> = (r + 1..k)
            .map(|q| (Loc::Slot(q), Loc::Slot(q - 1)))
            .collect();
        f = ctx.scale(ctx.rename(f, &pairs), count);
        k -= 1;
    }
}

/// The rational normal form of `f` in its coordinate symbols, or a plain
/// simplification when it is not rational in them.
fn canon(ctx: &Ctx, f: ExprId) -> ExprId {
    let pool = ctx.pool;
    let s = simplify(canon_atoms(f, pool, &mut HashMap::new()), pool).value;
    let vars: Vec<ExprId> = super::jet::symbols_of(s, pool)
        .into_iter()
        .filter(|&v| {
            pool.with(
                v,
                |d| matches!(d, ExprData::Symbol { name, .. } if name.starts_with("__mb_")),
            )
        })
        .collect();
    if vars.is_empty() || crate::poly::cancel::generator_count(s, &vars, pool) > 24 {
        return s;
    }
    match crate::poly::cancel::cancel(s, vars, pool) {
        Ok(c) => simplify(canon_atoms(c, pool, &mut HashMap::new()), pool).value,
        Err(_) => s,
    }
}

fn symmetrize(ctx: &Ctx, f: ExprId, k: usize) -> ExprId {
    if k < 2 {
        return f;
    }
    let perms = permutations(k);
    let n = perms.len() as i64;
    let parts: Vec<ExprId> = perms
        .iter()
        .map(|perm| {
            let pairs: Vec<(Loc, Loc)> = (0..k)
                .filter(|&a| perm[a] != a)
                .map(|a| (Loc::Slot(a), Loc::Slot(perm[a])))
                .collect();
            ctx.rename(f, &pairs)
        })
        .collect();
    ctx.pool
        .mul(vec![ctx.pool.rational(1, n), ctx.pool.add(parts)])
}

type GroupKey = (Vec<ExprId>, usize);

/// Canonical body form: summands split and expanded, unused slots removed,
/// each `(marks, slots)` group symmetrised and normalised.
fn normalize(ctx: &Ctx, form: &Form) -> R<Form> {
    let pool = ctx.pool;
    let mut pending = form.clone();
    for _round in 0..(MAX_BODY_ORDER + 3) {
        let mut groups: BTreeMap<GroupKey, Vec<ExprId>> = BTreeMap::new();
        for t in &pending {
            check_order(t.slots)?;
            let ex = simplify_expanded(t.f, pool).value;
            for piece in split_add(ex, pool) {
                let (k, f) = reduce_unused(ctx, &t.marks, t.slots, piece);
                groups.entry((t.marks.clone(), k)).or_default().push(f);
            }
        }
        let mut changed = false;
        let mut next = Vec::new();
        for ((marks, k), fs) in groups {
            let sum = if fs.len() == 1 { fs[0] } else { pool.add(fs) };
            let g = canon(ctx, symmetrize(ctx, sum, k));
            if g == ctx.int(0) {
                continue;
            }
            let syms = super::jet::symbols_of(g, pool);
            if (0..k).any(|r| !ctx.uses(&syms, Loc::Slot(r))) {
                changed = true;
            } else if k > 0 {
                let ex = simplify_expanded(g, pool).value;
                for piece in split_add(ex, pool) {
                    let ps = super::jet::symbols_of(piece, pool);
                    if (0..k).any(|r| !ctx.uses(&ps, Loc::Slot(r))) {
                        changed = true;
                        break;
                    }
                }
            }
            next.push(Term {
                marks,
                slots: k,
                f: g,
            });
        }
        pending = next;
        if !changed {
            break;
        }
    }
    Ok(pending)
}

/// Coordinates `(y, t)` of every slot and mark `form` mentions.
fn coordinate_pairs(ctx: &Ctx, form: &Form) -> Vec<(ExprId, ExprId)> {
    let mut out = Vec::new();
    let max_slots = form.iter().map(|t| t.slots).max().unwrap_or(0);
    let mut locs: Vec<Loc> = (0..max_slots).map(Loc::Slot).collect();
    let marks: BTreeSet<ExprId> = form.iter().flat_map(|t| t.marks.iter().copied()).collect();
    locs.extend(marks.into_iter().map(Loc::Mark));
    for loc in locs {
        for c in 0..ctx.sys.dim {
            out.push((ctx.coord(loc, c, false), ctx.coord(loc, c, true)));
        }
    }
    out
}

/// Whether every symbol of `e` is real (so `|u|^(2k) = u^(2k)`).
fn all_real(e: ExprId, pool: &ExprPool) -> bool {
    super::jet::symbols_of(e, pool).into_iter().all(|v| {
        pool.with(v, |d| {
            matches!(
                d,
                ExprData::Symbol {
                    domain: Domain::Real | Domain::Integer | Domain::Positive | Domain::NonNegative,
                    ..
                }
            )
        })
    })
}

/// `e` with exchange-invariant atoms written canonically, so that a summand
/// and its image under a relabelling of particles become the same node:
///
/// * `|u|` → `|c|` with `c` the canonical one of `±u` (expanded; `|u| = |−u|`);
/// * `|u|^(2k)` → `u^(2k)` for real `u` (coordinates are real);
/// * a half-integer power `B^(k/2)` becomes `sqrt(B)^k`, so a radial
///   distance `√(Σ_c (x_{i,c} − x_{j,c})²)` and its powers are one atom
///   whichever of `B^(1/2)`, `sqrt(B)` they were written with.
///
/// Every rewrite is an identity on real coordinates.
fn canon_atoms(e: ExprId, pool: &ExprPool, memo: &mut HashMap<ExprId, ExprId>) -> ExprId {
    if let Some(&d) = memo.get(&e) {
        return d;
    }
    let out = match pool.get(e) {
        ExprData::Add(xs) => {
            let v: Vec<ExprId> = xs.iter().map(|&x| canon_atoms(x, pool, memo)).collect();
            if v == xs {
                e
            } else {
                pool.add(v)
            }
        }
        ExprData::Mul(xs) => {
            let v: Vec<ExprId> = xs.iter().map(|&x| canon_atoms(x, pool, memo)).collect();
            if v == xs {
                e
            } else {
                pool.mul(v)
            }
        }
        ExprData::Func { name, args } if name == "abs" && args.len() == 1 => {
            let u = canon_atoms(args[0], pool, memo);
            let pos = simplify_expanded(u, pool).value;
            let neg = simplify_expanded(pool.mul(vec![pool.integer(-1), u]), pool).value;
            pool.func("abs", vec![pos.min(neg)])
        }
        ExprData::Func { name, args } => {
            let v: Vec<ExprId> = args.iter().map(|&x| canon_atoms(x, pool, memo)).collect();
            if v == args {
                e
            } else {
                pool.func(name, v)
            }
        }
        ExprData::Pow { base, exp } => {
            let b = canon_atoms(base, pool, memo);
            match int_literal(exp, pool) {
                Some(k) if k % 2 == 0 => {
                    let inner = pool.with(b, |d| match d {
                        ExprData::Func { name, args } if name == "abs" && args.len() == 1 => {
                            Some(args[0])
                        }
                        _ => None,
                    });
                    match inner {
                        Some(u) if all_real(u, pool) => pool.pow(u, exp),
                        _ => pool.pow(b, exp),
                    }
                }
                Some(_) => pool.pow(b, exp),
                None => {
                    // `B^(k/2)` → `sqrt(B)^k`: one root atom for every
                    // half-integer power, which the normal form needs to
                    // combine `r`, `1/r` and `1/r³` (radial distances).
                    let half = pool.with(exp, |d| match d {
                        ExprData::Rational(q) if *q.0.denom() == 2 => q.0.numer().to_i64(),
                        _ => None,
                    });
                    match half {
                        Some(k) => pool.pow(pool.func("sqrt", vec![b]), pool.integer(k)),
                        None => pool.pow(b, exp),
                    }
                }
            }
        }
        _ => e,
    };
    memo.insert(e, out);
    out
}

fn canon_form(form: &Form, pool: &ExprPool) -> Form {
    let mut memo = HashMap::new();
    form.iter()
        .map(|t| Term {
            f: canon_atoms(t.f, pool, &mut memo),
            ..t.clone()
        })
        .collect()
}

/// Decide whether `form` is identically zero for every `N`:
/// `(status, method, normalised form)`.  `ProvedZero` is a proof;
/// anything else is `Unknown` (never a refutation).
fn decide(ctx: &Ctx, form: &Form) -> R<(ZeroStatus, &'static str, Form)> {
    let pool = ctx.pool;
    let form = &canon_form(form, pool);
    let coords = coordinate_pairs(ctx, form);
    let fs: Vec<ExprId> = form.iter().map(|t| t.f).collect();
    let plan = trig_plan(&fs, &coords, pool);
    let mut method = "body_normal_form";
    let work: Form = match &plan {
        Some(p) => {
            method = "body_normal_form+half_angle";
            form.iter()
                .map(|t| Term {
                    f: apply_trig_plan(p, t.f, pool),
                    ..t.clone()
                })
                .collect()
        }
        None => form.clone(),
    };
    let nf = normalize(ctx, &work)?;
    for t in &nf {
        if zero_test(t.f, pool, None).status != ZeroStatus::ProvedZero {
            return Ok((ZeroStatus::Unknown, method, nf));
        }
    }
    Ok((ZeroStatus::ProvedZero, method, vec![]))
}

// ---------------------------------------------------------------------------
// Trigonometric summands: exact half-angle substitution
// ---------------------------------------------------------------------------

/// A common angular scale `κ`: every trig argument is `κ · Σ n_v y_v` with
/// small integers `n_v`.
struct TrigPlan {
    kappa: ExprId,
    coords: Vec<(ExprId, ExprId)>,
}

const MAX_MULTIPLE: i64 = 6;

fn trig_nodes(e: ExprId, pool: &ExprPool) -> Vec<(ExprId, String, ExprId)> {
    let mut out = Vec::new();
    let mut stack = vec![e];
    let mut seen = std::collections::HashSet::new();
    while let Some(n) = stack.pop() {
        if !seen.insert(n) {
            continue;
        }
        match pool.get(n) {
            ExprData::Func { name, args } => {
                if matches!(name.as_str(), "sin" | "cos" | "tan") && args.len() == 1 {
                    out.push((n, name.clone(), args[0]));
                }
                stack.extend(args);
            }
            ExprData::Add(xs) | ExprData::Mul(xs) => stack.extend(xs),
            ExprData::Pow { base, exp } => {
                stack.push(base);
                stack.push(exp);
            }
            _ => {}
        }
    }
    out
}

/// Integer multiples `n_v` of `κ` in `arg`, with `κ` fixed by the first
/// non-zero coefficient when `kappa` is `None`.
fn linear_multiples(
    arg: ExprId,
    coords: &[(ExprId, ExprId)],
    kappa: &mut Option<ExprId>,
    pool: &ExprPool,
) -> Option<Vec<(usize, i64)>> {
    let ys: Vec<ExprId> = coords.iter().map(|p| p.0).collect();
    let mut zero = HashMap::new();
    for &y in &ys {
        zero.insert(y, pool.integer(0));
    }
    let rest = simplify(crate::kernel::subs::subs(arg, &zero, pool), pool).value;
    if rest != pool.integer(0) {
        return None;
    }
    let mut out = Vec::new();
    for (v, &y) in ys.iter().enumerate() {
        if !mentions(arg, y, pool) {
            continue;
        }
        let c = crate::diff::diff(arg, y, pool).ok()?.value;
        if ys.iter().any(|&w| mentions(c, w, pool)) {
            return None;
        }
        let k = *kappa.get_or_insert(c);
        let ratio = simplify(pool.mul(vec![c, pool.pow(k, pool.integer(-1))]), pool).value;
        let n = int_literal(ratio, pool)?;
        if n.unsigned_abs() > MAX_MULTIPLE.unsigned_abs() {
            return None;
        }
        out.push((v, n));
    }
    // The argument must be exactly κ Σ n_v y_v.
    let k = (*kappa)?;
    let rebuilt = pool.mul(vec![
        k,
        pool.add(
            out.iter()
                .map(|&(v, n)| pool.mul(vec![pool.integer(n), ys[v]]))
                .chain(std::iter::once(pool.integer(0)))
                .collect(),
        ),
    ]);
    let d = simplify_expanded(
        pool.add(vec![arg, pool.mul(vec![pool.integer(-1), rebuilt])]),
        pool,
    )
    .value;
    (d == pool.integer(0)).then_some(out)
}

fn trig_plan(exprs: &[ExprId], coords: &[(ExprId, ExprId)], pool: &ExprPool) -> Option<TrigPlan> {
    let ys: Vec<ExprId> = coords.iter().map(|p| p.0).collect();
    let mut kappa = None;
    let mut any = false;
    for &e in exprs {
        for (_, _, arg) in trig_nodes(e, pool) {
            if !ys.iter().any(|&y| mentions(arg, y, pool)) {
                continue;
            }
            linear_multiples(arg, coords, &mut kappa, pool)?;
            any = true;
        }
    }
    if !any {
        return None;
    }
    Some(TrigPlan {
        kappa: kappa?,
        coords: coords.to_vec(),
    })
}

/// `(sin, cos)` of `n θ` from those of `θ`.
fn multiple_angle(s: ExprId, c: ExprId, n: i64, pool: &ExprPool) -> (ExprId, ExprId) {
    let (mut sn, mut cn) = (pool.integer(0), pool.integer(1));
    for _ in 0..n.abs() {
        let s2 = pool.add(vec![pool.mul(vec![sn, c]), pool.mul(vec![cn, s])]);
        let c2 = pool.add(vec![
            pool.mul(vec![cn, c]),
            pool.mul(vec![pool.integer(-1), sn, s]),
        ]);
        sn = s2;
        cn = c2;
    }
    if n < 0 {
        sn = pool.mul(vec![pool.integer(-1), sn]);
    }
    (sn, cn)
}

fn apply_trig_plan(plan: &TrigPlan, e: ExprId, pool: &ExprPool) -> ExprId {
    let mut map = HashMap::new();
    for (node, name, arg) in trig_nodes(e, pool) {
        let mut kappa = Some(plan.kappa);
        let Some(ns) = linear_multiples(arg, &plan.coords, &mut kappa, pool) else {
            continue;
        };
        let (mut s, mut c) = (pool.integer(0), pool.integer(1));
        for (v, n) in ns {
            let t = plan.coords[v].1;
            let den = pool.pow(
                pool.add(vec![pool.integer(1), pool.pow(t, pool.integer(2))]),
                pool.integer(-1),
            );
            let s1 = pool.mul(vec![pool.integer(2), t, den]);
            let c1 = pool.mul(vec![
                pool.add(vec![
                    pool.integer(1),
                    pool.mul(vec![pool.integer(-1), pool.pow(t, pool.integer(2))]),
                ]),
                den,
            ]);
            let (sv, cv) = multiple_angle(s1, c1, n, pool);
            let s2 = pool.add(vec![pool.mul(vec![s, cv]), pool.mul(vec![c, sv])]);
            let c2 = pool.add(vec![
                pool.mul(vec![c, cv]),
                pool.mul(vec![pool.integer(-1), s, sv]),
            ]);
            s = s2;
            c = c2;
        }
        let rep = match name.as_str() {
            "sin" => s,
            "cos" => c,
            _ => pool.mul(vec![s, pool.pow(c, pool.integer(-1))]),
        };
        map.insert(node, rep);
    }
    if map.is_empty() {
        return e;
    }
    crate::kernel::subs::subs(e, &map, pool)
}

// ---------------------------------------------------------------------------
// Exact rational zero test with factored denominators
// ---------------------------------------------------------------------------

use crate::poly::{LazyMultiPoly, MultiPoly};

/// Largest number of terms an intermediate numerator may reach in
/// [`rational_zero`].
const MAX_RATIONAL_TERMS: usize = 2_000_000;

/// A rational function `num / ∏ base^e`, the denominator kept factored into
/// the polynomials it was built from (sign-normalised), so that a sum is
/// brought over the product of the distinct bases to their largest powers
/// without any polynomial GCD.
struct FactoredRf {
    num: LazyMultiPoly,
    den: Vec<(MultiPoly, u32)>,
}

fn normalize_base(p: MultiPoly) -> (MultiPoly, bool) {
    let negative = p.terms.iter().next_back().is_some_and(|(_, c)| *c < 0);
    if negative {
        (-p, true)
    } else {
        (p, false)
    }
}

fn lazy_pow(p: &MultiPoly, e: u32, vars: &[ExprId]) -> Option<LazyMultiPoly> {
    let mut acc = LazyMultiPoly::new(MultiPoly::constant(vars.to_vec(), 1));
    let base = LazyMultiPoly::new(p.clone());
    for _ in 0..e {
        acc = acc.checked_mul(&base).ok()?;
        if acc.num_terms() > MAX_RATIONAL_TERMS {
            return None;
        }
    }
    Some(acc)
}

fn den_product(den: &[(MultiPoly, u32)], vars: &[ExprId]) -> Option<LazyMultiPoly> {
    let mut acc = LazyMultiPoly::new(MultiPoly::constant(vars.to_vec(), 1));
    for (b, e) in den {
        acc = acc.checked_mul(&lazy_pow(b, *e, vars)?).ok()?;
    }
    Some(acc)
}

fn frf(
    e: ExprId,
    vars: &[ExprId],
    pool: &ExprPool,
    memo: &mut HashMap<ExprId, std::rc::Rc<FactoredRf>>,
) -> Option<std::rc::Rc<FactoredRf>> {
    if let Some(r) = memo.get(&e) {
        return Some(r.clone());
    }
    let one = || LazyMultiPoly::new(MultiPoly::constant(vars.to_vec(), 1));
    let out = match pool.get(e) {
        ExprData::Symbol { .. } | ExprData::Integer(_) => FactoredRf {
            num: LazyMultiPoly::new(MultiPoly::from_symbolic(e, vars.to_vec(), pool).ok()?),
            den: vec![],
        },
        ExprData::Rational(q) => {
            let n = pool.integer(q.0.numer().clone());
            let d = pool.integer(q.0.denom().clone());
            FactoredRf {
                num: LazyMultiPoly::new(MultiPoly::from_symbolic(n, vars.to_vec(), pool).ok()?),
                den: vec![(MultiPoly::from_symbolic(d, vars.to_vec(), pool).ok()?, 1)],
            }
        }
        ExprData::Add(xs) => {
            let parts = xs
                .iter()
                .map(|&x| frf(x, vars, pool, memo))
                .collect::<Option<Vec<_>>>()?;
            let mut lcm: Vec<(MultiPoly, u32)> = Vec::new();
            for p in &parts {
                for (b, k) in &p.den {
                    match lcm.iter_mut().find(|(c, _)| c == b) {
                        Some(entry) => entry.1 = entry.1.max(*k),
                        None => lcm.push((b.clone(), *k)),
                    }
                }
            }
            let mut num = LazyMultiPoly::new(MultiPoly::zero(vars.to_vec()));
            for p in &parts {
                let missing: Vec<(MultiPoly, u32)> = lcm
                    .iter()
                    .map(|(b, k)| {
                        let have = p.den.iter().find(|(c, _)| c == b).map_or(0, |x| x.1);
                        (b.clone(), k - have)
                    })
                    .filter(|(_, k)| *k > 0)
                    .collect();
                let t = p.num.checked_mul(&den_product(&missing, vars)?).ok()?;
                num = num.add(&t);
                if num.num_terms() > MAX_RATIONAL_TERMS {
                    return None;
                }
            }
            FactoredRf { num, den: lcm }
        }
        ExprData::Mul(xs) => {
            let mut num = one();
            let mut den: Vec<(MultiPoly, u32)> = Vec::new();
            for &x in &xs {
                let p = frf(x, vars, pool, memo)?;
                num = num.checked_mul(&p.num).ok()?;
                if num.num_terms() > MAX_RATIONAL_TERMS {
                    return None;
                }
                for (b, k) in &p.den {
                    match den.iter_mut().find(|(c, _)| c == b) {
                        Some(entry) => entry.1 += k,
                        None => den.push((b.clone(), *k)),
                    }
                }
            }
            FactoredRf { num, den }
        }
        ExprData::Pow { base, exp } => {
            let k = int_literal(exp, pool)?;
            let b = frf(base, vars, pool, memo)?;
            let k32 = u32::try_from(k.unsigned_abs()).ok().filter(|&k| k <= 64)?;
            if k >= 0 {
                let mut num = one();
                for _ in 0..k32 {
                    num = num.checked_mul(&b.num).ok()?;
                    if num.num_terms() > MAX_RATIONAL_TERMS {
                        return None;
                    }
                }
                FactoredRf {
                    num,
                    den: b.den.iter().map(|(c, e)| (c.clone(), e * k32)).collect(),
                }
            } else {
                if b.num.is_zero() {
                    return None;
                }
                let (nb, flipped) = normalize_base(b.num.as_multipoly().clone());
                let mut num = den_product(
                    &b.den
                        .iter()
                        .map(|(c, e)| (c.clone(), e * k32))
                        .collect::<Vec<_>>(),
                    vars,
                )?;
                if flipped && k32 % 2 == 1 {
                    num = num.neg();
                }
                FactoredRf {
                    num,
                    den: vec![(nb, k32)],
                }
            }
        }
        _ => return None,
    };
    let r = std::rc::Rc::new(out);
    memo.insert(e, r.clone());
    Some(r)
}

/// Exact decision of `expr ≡ 0` for an expression built from symbols and
/// rational numbers by `+`, `·` and integer powers: the numerator over the
/// product of its (factored) denominators is expanded and compared with zero.
/// `Some(true)` / `Some(false)` are proofs (a non-zero numerator over a
/// non-zero denominator is a non-zero rational function); `None` when the
/// expression has other atoms or grows past the caps.
fn rational_zero(expr: ExprId, pool: &ExprPool) -> Option<bool> {
    let vars: Vec<ExprId> = super::jet::symbols_of(expr, pool).into_iter().collect();
    // The imaginary unit is a symbol with a relation (i² = −1) this
    // polynomial arithmetic does not know.
    if vars.iter().any(|&v| {
        pool.with(
            v,
            |d| matches!(d, ExprData::Symbol { name, .. } if name == "I" || name == "i"),
        )
    }) {
        return None;
    }
    let mut memo = HashMap::new();
    let r = frf(expr, &vars, pool, &mut memo)?;
    if r.den.iter().any(|(b, _)| b.is_zero()) {
        return None;
    }
    Some(r.num.is_zero())
}

// ---------------------------------------------------------------------------
// Body form → expression
// ---------------------------------------------------------------------------

/// The coordinate expression of `loc` with labels `slot_labels` for slots.
fn loc_map(ctx: &Ctx, slot_labels: &[ExprId], marks: &[ExprId]) -> HashMap<ExprId, ExprId> {
    let mut m = HashMap::new();
    for (r, &lab) in slot_labels.iter().enumerate() {
        for c in 0..ctx.sys.dim {
            m.insert(
                ctx.coord(Loc::Slot(r), c, false),
                ctx.sys.coordinate(lab, c, ctx.pool),
            );
        }
    }
    for &mk in marks {
        for c in 0..ctx.sys.dim {
            m.insert(
                ctx.coord(Loc::Mark(mk), c, false),
                ctx.sys.coordinate(mk, c, ctx.pool),
            );
        }
    }
    m
}

fn nested(ctx: &Ctx, body: ExprId, ranges: &[(ExprId, ExprId, ExprId)]) -> ExprId {
    let mut cur = body;
    for &(k, lo, hi) in ranges.iter().rev() {
        cur = ctx.pool.func(SUM, vec![cur, k, lo, hi]);
    }
    cur
}

fn to_expr(ctx: &Ctx, form: &Form) -> R<ExprId> {
    let pool = ctx.pool;
    let mut parts = Vec::new();
    // Labels to avoid: the marks and the system symbols.
    let mut avoid: Vec<ExprId> = vec![ctx.sys.x, ctx.sys.n];
    for t in form {
        avoid.extend(t.marks.iter().copied());
        avoid.push(t.f);
    }
    for t in form {
        if t.slots == 0 {
            parts.push(crate::kernel::subs::subs(
                t.f,
                &loc_map(ctx, &[], &t.marks),
                pool,
            ));
            continue;
        }
        if t.marks.len() > 1 {
            return Err(PairSumError::NotRenderable(format!(
                "a {}-body sum avoiding {} marked labels",
                t.slots,
                t.marks.len()
            )));
        }
        let k = t.slots;
        let fact: i64 = (1..=k as i64).product();
        let g = simplify(
            pool.mul(vec![pool.integer(fact), symmetrize(ctx, t.f, k)]),
            pool,
        )
        .value;
        let mut labels = Vec::new();
        let names = ["i", "j", "l", "p", "q", "r"];
        for r in 0..k {
            let probe = pool.symbol(names[r % names.len()], Domain::Integer);
            let mut av = avoid.clone();
            av.extend(labels.iter().copied());
            let lab = if av.iter().any(|&a| a == probe || mentions(a, probe, pool)) {
                fresh_index(probe, &av, pool)
            } else {
                probe
            };
            labels.push(lab);
        }
        let body = crate::kernel::subs::subs(g, &loc_map(ctx, &labels, &t.marks), pool);
        let one = pool.integer(1);
        match t.marks.first() {
            None => {
                let mut ranges = vec![(labels[0], one, ctx.sys.n)];
                for r in 1..k {
                    ranges.push((labels[r], plus_one(labels[r - 1], pool), ctx.sys.n));
                }
                parts.push(nested(ctx, body, &ranges));
            }
            Some(&m) => {
                // Sorted labels avoiding m: m falls after the first `below`.
                let m_minus = pool.add(vec![m, pool.integer(-1)]);
                for below in 0..=k {
                    let mut ranges = Vec::new();
                    for r in 0..k {
                        let lo = if r == 0 {
                            one
                        } else if r == below {
                            plus_one(m, pool)
                        } else {
                            plus_one(labels[r - 1], pool)
                        };
                        let lo = if r == 0 && below == 0 {
                            plus_one(m, pool)
                        } else {
                            lo
                        };
                        let hi = if r < below { m_minus } else { ctx.sys.n };
                        ranges.push((labels[r], lo, hi));
                    }
                    parts.push(nested(ctx, body, &ranges));
                }
            }
        }
    }
    Ok(match parts.len() {
        0 => pool.integer(0),
        1 => parts[0],
        _ => pool.add(parts),
    })
}

// ---------------------------------------------------------------------------
// Public symbolic-N operations
// ---------------------------------------------------------------------------

fn fresh_mark(ctx: &Ctx, avoid: &[ExprId]) -> ExprId {
    let probe = ctx.pool.symbol("m", Domain::Integer);
    let mut av = avoid.to_vec();
    av.push(ctx.sys.x);
    av.push(ctx.sys.n);
    if av
        .iter()
        .any(|&a| a == probe || mentions(a, probe, ctx.pool))
    {
        fresh_index(probe, &av, ctx.pool)
    } else {
        probe
    }
}

fn require_closed(ctx: &Ctx, e: ExprId, what: &str) -> R<()> {
    let free = free_labels(ctx, e)?;
    if let Some(&f) = free.first() {
        return Err(PairSumError::Unsupported(format!(
            "{what} has the free particle index {}; bind every index",
            ctx.pool.display(f)
        )));
    }
    Ok(())
}

/// Simplify a symbolic-`N` many-body expression: pair (and higher) sums are
/// brought to the canonical form `Σ_k k!·Σ_{i_1<…<i_k} Sym f`, with slots the
/// summand does not use folded into factors of `N`.
///
/// # Errors
///
/// `E-MB-0xx` for an expression outside the fragment (see the module docs).
pub fn many_body_simplify(expr: ExprId, sys: &ParticleSystem, pool: &ExprPool) -> R<ExprId> {
    let ctx = Ctx::new(*sys, pool);
    let f = to_form(&ctx, expr, SymMode::Value)?;
    to_expr(&ctx, &normalize(&ctx, &f)?)
}

/// `∂ expr / ∂x_{m,c}` for a symbolic particle label `m` (`component` is
/// 0-based, so it must be `0` for `dim = 1`), with the Kronecker-delta collapse:
/// the result is written with sums over `j ≠ m` split as `1 … m−1` and
/// `m+1 … N`.
///
/// # Errors
///
/// `E-MB-003` when `expr` has free particle indices or is outside the
/// fragment; `E-MB-001` when `m` is not a symbol.
pub fn many_body_diff(
    expr: ExprId,
    sys: &ParticleSystem,
    m: ExprId,
    component: usize,
    pool: &ExprPool,
) -> R<ExprId> {
    if !is_symbol(m, pool) {
        return Err(PairSumError::InvalidSystem(format!(
            "the particle label {} is not a symbol",
            pool.display(m)
        )));
    }
    if component >= sys.dim {
        return Err(PairSumError::InvalidSystem(format!(
            "component {component} of a {}-dimensional particle",
            sys.dim
        )));
    }
    let ctx = Ctx::new(*sys, pool);
    require_closed(&ctx, expr, "the expression")?;
    let f = to_form(&ctx, expr, SymMode::Value)?;
    let d = diff_mark(&ctx, &f, m, component)?;
    to_expr(&ctx, &normalize(&ctx, &d)?)
}

fn laplacian_form(ctx: &Ctx, f: &Form, avoid: &[ExprId]) -> R<Form> {
    let m = fresh_mark(ctx, avoid);
    let mut acc = Vec::new();
    for c in 0..ctx.sys.dim {
        let d1 = diff_mark(ctx, f, m, c)?;
        let d2 = diff_mark(ctx, &d1, m, c)?;
        add_terms(&mut acc, d2);
    }
    sum_mark_into_slot(ctx, &acc, m, &[])
}

/// The many-body Laplacian `Σ_{m=1}^{N} Δ_m expr` (all coordinates of every
/// particle) of a closed symbolic-`N` expression, for every `N`.
///
/// # Errors
///
/// As [`many_body_diff`].
pub fn many_body_laplacian(expr: ExprId, sys: &ParticleSystem, pool: &ExprPool) -> R<ExprId> {
    let ctx = Ctx::new(*sys, pool);
    require_closed(&ctx, expr, "the expression")?;
    let f = to_form(&ctx, expr, SymMode::Value)?;
    let l = laplacian_form(&ctx, &f, &[expr])?;
    to_expr(&ctx, &normalize(&ctx, &l)?)
}

/// `Σ_m Δ_m ψ / ψ = Σ_m (Δ_m U + |∇_m U|²)` with `U = log ψ` as a body form.
fn local_laplacian_form(ctx: &Ctx, psi: ExprId) -> R<Form> {
    require_closed(ctx, psi, "the wavefunction")?;
    let u = log_expr(ctx, psi)?;
    let uf = to_form(ctx, u, SymMode::Gradient)?;
    let m = fresh_mark(ctx, &[psi]);
    let mut acc = Vec::new();
    for c in 0..ctx.sys.dim {
        let g = diff_mark(ctx, &uf, m, c)?;
        let h = diff_mark(ctx, &g, m, c)?;
        add_terms(&mut acc, h);
        add_terms(&mut acc, mul_forms(ctx, &g, &g)?);
    }
    sum_mark_into_slot(ctx, &acc, m, &[])
}

/// `Σ_m Δ_m ψ / ψ` for a wavefunction in product form (Jastrow products,
/// exponentials of pair sums, …), valid away from coincident points.  This
/// is the kinetic part of the local energy, `−½ Σ Δψ/ψ`.
///
/// # Errors
///
/// `E-MB-006` when `ψ` is not a product form; otherwise as
/// [`many_body_diff`].
pub fn local_laplacian(psi: ExprId, sys: &ParticleSystem, pool: &ExprPool) -> R<ExprId> {
    let ctx = Ctx::new(*sys, pool);
    let f = local_laplacian_form(&ctx, psi)?;
    to_expr(&ctx, &normalize(&ctx, &f)?)
}

/// Verdict of [`many_body_zero_test`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ManyBodyZero {
    /// `ProvedZero` (for every `N`) or `Unknown`; never `ProvedNonzero`,
    /// since a non-zero normal form is not a refutation.
    pub status: ZeroStatus,
    /// `"body_normal_form"` or `"body_normal_form+half_angle"`.
    pub method: &'static str,
}

/// Decide whether a symbolic-`N` expression is identically zero for every
/// `N` (free particle indices are taken pairwise distinct).
///
/// # Errors
///
/// `E-MB-0xx` for an expression outside the fragment.
pub fn many_body_zero_test(expr: ExprId, sys: &ParticleSystem, pool: &ExprPool) -> R<ManyBodyZero> {
    let ctx = Ctx::new(*sys, pool);
    let f = to_form(&ctx, expr, SymMode::Value)?;
    let (status, method, _) = decide(&ctx, &f)?;
    Ok(ManyBodyZero { status, method })
}

// ---------------------------------------------------------------------------
// Verification of Hψ = Eψ
// ---------------------------------------------------------------------------

/// One exact concrete-`N` check.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ConcreteCheck {
    /// The particle number.
    pub n: u32,
    /// The zero-test verdict of `Hψ/ψ − E` at this `N` (`ProvedNonzero` is
    /// an exact refutation).
    pub status: ZeroStatus,
    /// The zero test's method.
    pub method: &'static str,
    /// The residual `Hψ/ψ − E`, in the coordinates `Indexed(x, i[, c])`
    /// with integer `i`.
    pub residual: ExprId,
}

/// Result of [`verify_many_body`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ManyBodyVerification {
    /// `ExactlyVerified` only when `Hψ/ψ − E` is proved zero for every `N`;
    /// `Refuted` only when a concrete check proves it non-zero; otherwise
    /// `Unverified`.
    pub status: VerificationStatus,
    /// The symbolic-`N` residual `Hψ/ψ − E` in canonical body-sum form
    /// (`0` when proved).
    pub residual: ExprId,
    /// How the symbolic verdict was reached.
    pub method: &'static str,
    /// The exact concrete-`N` cross-checks.
    pub concrete: Vec<ConcreteCheck>,
    /// The domain on which the claim holds.
    pub domain: String,
}

const DOMAIN: &str = "every N ≥ 1, away from coincident points (each ordered sector \
x_σ(1) < … < x_σ(N) when D = 1) and away from the zeros and singularities of ψ, \
for real coordinates";

fn kinetic(opts: &ManyBodyOptions, pool: &ExprPool) -> ExprId {
    opts.kinetic.unwrap_or_else(|| pool.rational(1, 2))
}

/// Verify `Hψ = Eψ` for **every** particle number `N`, where
/// `H = −c Σ_m Δ_m + V`, `c` the kinetic coefficient (default `1/2`), `V` a
/// closed symbolic-`N` expression (one-body sums, pair sums, …) and `ψ` a
/// product form.  `energy` may depend on `N` and parameters.
///
/// The symbolic residual `Hψ/ψ − E` is decided in the body-form algebra; only
/// a proof gives `ExactlyVerified`.  Each `N` in `opts.concrete` is checked
/// exactly with [`verify_many_body_concrete`]; a proved non-zero residual
/// there refutes the claim.
///
/// # Errors
///
/// `E-MB-0xx` when `ψ`, `V` or `E` is outside the fragment.
pub fn verify_many_body(
    psi: ExprId,
    potential: ExprId,
    energy: ExprId,
    sys: &ParticleSystem,
    opts: &ManyBodyOptions,
    pool: &ExprPool,
) -> R<ManyBodyVerification> {
    let ctx = Ctx::new(*sys, pool);
    for e in [psi, potential, energy, kinetic(opts, pool)] {
        check_input(e, pool)?;
    }
    require_closed(&ctx, potential, "the potential")?;
    require_closed(&ctx, energy, "the energy")?;
    if mentions(energy, sys.x, pool) {
        return Err(PairSumError::Unsupported(
            "the energy must not depend on the coordinates".into(),
        ));
    }
    let lap = local_laplacian_form(&ctx, psi)?;
    let mut res = scale_form(
        &ctx,
        lap,
        pool.mul(vec![pool.integer(-1), kinetic(opts, pool)]),
    );
    add_terms(&mut res, to_form(&ctx, potential, SymMode::Value)?);
    res.push(Term {
        marks: vec![],
        slots: 0,
        f: pool.mul(vec![pool.integer(-1), energy]),
    });
    let (sym_status, method, _) = decide(&ctx, &res)?;
    let residual = if sym_status == ZeroStatus::ProvedZero {
        pool.integer(0)
    } else {
        to_expr(&ctx, &normalize(&ctx, &res)?)?
    };
    let mut concrete = Vec::new();
    for &n in &opts.concrete {
        concrete.push(verify_many_body_concrete(
            psi, potential, energy, sys, n, opts, pool,
        )?);
    }
    let refuted = concrete
        .iter()
        .any(|c| c.status == ZeroStatus::ProvedNonzero);
    let status = if refuted {
        VerificationStatus::Refuted
    } else if sym_status == ZeroStatus::ProvedZero {
        VerificationStatus::ExactlyVerified
    } else {
        VerificationStatus::Unverified
    };
    Ok(ManyBodyVerification {
        status,
        residual,
        method,
        concrete,
        domain: DOMAIN.to_string(),
    })
}

/// The exact check of `Hψ = Eψ` at the particle number `n`: every sum and
/// product is expanded, `Hψ/ψ − E` is formed explicitly in the `n·D`
/// coordinates (independently of the body-form algebra) and zero-tested.
/// `ProvedNonzero` is an exact refutation at this `N`; `ProvedZero` proves
/// this `N` only.
///
/// # Errors
///
/// `E-MB-009` for `n = 0` or `n > MAX_CONCRETE_N`; `E-MB-006` when `ψ` is
/// not a product form; `E-MB-003` for a coordinate of the wrong shape.
pub fn verify_many_body_concrete(
    psi: ExprId,
    potential: ExprId,
    energy: ExprId,
    sys: &ParticleSystem,
    n: u32,
    opts: &ManyBodyOptions,
    pool: &ExprPool,
) -> R<ConcreteCheck> {
    if n == 0 || n > MAX_CONCRETE_N {
        return Err(PairSumError::ConcreteN(format!(
            "N = {n} is outside 1 … {MAX_CONCRETE_N}"
        )));
    }
    let ctx = Ctx::new(*sys, pool);
    for e in [psi, potential, energy, kinetic(opts, pool)] {
        check_input(e, pool)?;
    }
    let mut nmap = HashMap::new();
    nmap.insert(sys.n, pool.integer(n));
    // The kinetic coefficient may depend on N, like the energy.
    let kin = crate::kernel::subs::subs(kinetic(opts, pool), &nmap, pool);
    let sub = |e: ExprId| -> R<ExprId> {
        let e = crate::kernel::subs::subs(e, &nmap, pool);
        expand_finite_raw(e, pool)
    };
    let (psi_n, v_n, e_n) = (sub(psi)?, sub(potential)?, sub(energy)?);
    // Coordinates → plain symbols (and back, for the reported residual).
    let mut to_sym = HashMap::new();
    let mut back = HashMap::new();
    let mut coords = Vec::new();
    for i in 1..=n {
        for c in 0..sys.dim {
            let node = sys.coordinate(pool.integer(i), c, pool);
            let y = ctx.sym(format!("__mb_x{i}_{c}"));
            let t = ctx.sym(format!("__mb_tx{i}_{c}"));
            to_sym.insert(node, y);
            back.insert(y, node);
            coords.push((y, t));
        }
    }
    let conv_sym = |e: ExprId| -> R<ExprId> {
        let s = crate::kernel::subs::subs(e, &to_sym, pool);
        if contains_binder(s, pool) || mentions(s, sys.x, pool) {
            return Err(PairSumError::Unsupported(format!(
                "{} still has sums or coordinates after expanding at N = {n}",
                pool.display(s)
            )));
        }
        Ok(s)
    };
    let v_s = conv_sym(v_n)?;
    let u = log_expr(&ctx, psi_n)?;
    let u = conv_sym(u)?;
    let mut lap = Vec::new();
    for &(y, _) in &coords {
        let d1 = crate::diff::diff(u, y, pool)
            .map_err(|e| PairSumError::Differentiation(e.to_string()))?
            .value;
        let d2 = crate::diff::diff(d1, y, pool)
            .map_err(|e| PairSumError::Differentiation(e.to_string()))?
            .value;
        lap.push(d2);
        lap.push(pool.pow(d1, pool.integer(2)));
    }
    let residual = pool.add(vec![
        pool.mul(vec![pool.integer(-1), kin, pool.add(lap)]),
        v_s,
        pool.mul(vec![pool.integer(-1), e_n]),
    ]);
    let residual = simplify(residual, pool).value;
    let residual = simplify(canon_atoms(residual, pool, &mut HashMap::new()), pool).value;
    let decide = |residual: ExprId| -> (ZeroStatus, &'static str) {
        let decided = match trig_plan(&[residual], &coords, pool) {
            Some(p) => apply_trig_plan(&p, residual, pool),
            None => residual,
        };
        let zt = zero_test(decided, pool, None);
        match zt.status {
            ZeroStatus::ProvedZero | ZeroStatus::ProvedNonzero => (zt.status, zt.method),
            // The zero test's normal form has a size cap that these residuals
            // (a common denominator ∏ (x_i − x_j)² at N ≥ 4) exceed; clear the
            // factored denominators instead.
            _ => match rational_zero(simplify(decided, pool).value, pool) {
                Some(true) => (ZeroStatus::ProvedZero, "factored_common_denominator"),
                Some(false) => (ZeroStatus::ProvedNonzero, "factored_common_denominator"),
                None => (zt.status, zt.method),
            },
        }
    };
    let (mut status, mut method) = decide(residual);
    if !matches!(status, ZeroStatus::ProvedZero | ZeroStatus::ProvedNonzero) {
        let ys: Vec<ExprId> = coords.iter().map(|p| p.0).collect();
        if let Some(st) = decide_by_parameter_values(residual, &ys, pool, &decide) {
            status = st;
            method = "parameter_interpolation";
        }
    }
    Ok(ConcreteCheck {
        n,
        status,
        method,
        residual: crate::kernel::subs::subs(residual, &back, pool),
    })
}

/// Bound on the degree of `e` as a polynomial in the symbol `p`: `None`
/// when `p` occurs other than through sums, products and non-negative
/// integer powers (inside a function, a denominator or an exponent).
fn parameter_degree(e: ExprId, p: ExprId, pool: &ExprPool) -> Option<u32> {
    if e == p {
        return Some(1);
    }
    if !mentions(e, p, pool) {
        return Some(0);
    }
    let node = pool.with(e, |d| match d {
        ExprData::Add(a) => Some((0u8, a.clone())),
        ExprData::Mul(a) => Some((1u8, a.clone())),
        ExprData::Pow { base, exp } => Some((2u8, vec![*base, *exp])),
        _ => None,
    })?;
    match node {
        (0, args) => args
            .iter()
            .try_fold(0u32, |m, &a| Some(m.max(parameter_degree(a, p, pool)?))),
        (1, args) => args
            .iter()
            .try_fold(0u32, |m, &a| m.checked_add(parameter_degree(a, p, pool)?)),
        (_, args) => {
            if mentions(args[1], p, pool) {
                return None;
            }
            let k = u32::try_from(int_literal(args[1], pool)?).ok()?;
            parameter_degree(args[0], p, pool)?.checked_mul(k)
        }
    }
}

/// Most evaluations [`decide_by_parameter_values`] spends on one residual.
const MAX_PARAMETER_EVALUATIONS: u32 = 16;

/// Decide `residual` (a function of the coordinates `ys` and of parameter
/// symbols) by evaluating it at integer parameter values.
///
/// A parameter `p` that enters the residual polynomially with degree at most
/// `d` (bounded structurally by [`parameter_degree`]) is replaced by
/// `0, 1, …, d`: a polynomial in `p` of degree ≤ `d` whose `d + 1` values
/// all vanish identically in the coordinates is zero (Vandermonde), and one
/// value that is not identically zero makes the residual non-zero. Several
/// such parameters are eliminated one after another. Every evaluation is
/// decided by `decide`; `None` when some evaluation is undecided, no
/// parameter qualifies, or more than [`MAX_PARAMETER_EVALUATIONS`] would be
/// needed.
fn decide_by_parameter_values(
    residual: ExprId,
    ys: &[ExprId],
    pool: &ExprPool,
    decide: &dyn Fn(ExprId) -> (ZeroStatus, &'static str),
) -> Option<ZeroStatus> {
    let mut params = Vec::new();
    let mut evaluations = 1u32;
    for v in super::jet::symbols_of(residual, pool) {
        if ys.contains(&v) {
            continue;
        }
        let constant = pool.with(v, |d| {
            matches!(d, ExprData::Symbol { name, .. }
                if matches!(name.as_str(), "pi" | "I" | "i" | "E" | "e"))
        });
        if constant {
            continue;
        }
        if let Some(d) = parameter_degree(residual, v, pool) {
            if d >= 1 {
                evaluations = evaluations.checked_mul(d + 1)?;
                params.push((v, d));
            }
        }
    }
    if params.is_empty() || evaluations > MAX_PARAMETER_EVALUATIONS {
        return None;
    }
    let mut points: Vec<HashMap<ExprId, ExprId>> = vec![HashMap::new()];
    for &(v, d) in &params {
        let mut next = Vec::new();
        for pt in &points {
            // Highest value first: a near miss that agrees at small values is
            // refuted without evaluating those.
            for k in (0..=d).rev() {
                let mut q = pt.clone();
                q.insert(v, pool.integer(k));
                next.push(q);
            }
        }
        points = next;
    }
    let mut all_zero = true;
    for pt in points {
        let e = simplify(crate::kernel::subs::subs(residual, &pt, pool), pool).value;
        match decide(e).0 {
            ZeroStatus::ProvedZero => {}
            ZeroStatus::ProvedNonzero => return Some(ZeroStatus::ProvedNonzero),
            _ => all_zero = false,
        }
    }
    all_zero.then_some(ZeroStatus::ProvedZero)
}

#[cfg(test)]
mod tests;
