//! Exchange symmetry of a many-particle function, decided exactly.
//!
//! # Concrete `N`
//!
//! A function `ψ(r_1, …, r_N)` (each `r_i` a list of `D` coordinate symbols)
//! is symmetric when `ψ∘σ = ψ` for every permutation `σ` of the particles and
//! antisymmetric when `ψ∘σ = sgn(σ)·ψ`. The adjacent transpositions
//! `(i, i+1)` generate `S_N` and `sgn` is a homomorphism, so it is enough to
//! decide `ψ∘τ = ±ψ` for those `N − 1` swaps — exactly:
//!
//! 1. **structurally**, factor by factor: a factor that the swap maps to
//!    itself (the pool interns `x₁ + x₂` and `x₂ + x₁` as one node), a product
//!    of factors with known signs, an integer power, `|f|` of a factor with a
//!    known sign, an odd function of an odd argument, any function of
//!    invariant arguments;
//! 2. as a **polynomial identity** over ℚ (a factor that is a polynomial in
//!    its symbols is compared with its image exactly);
//! 3. by the sound **zero test** of [`crate::matrix`] applied to `ψ∘τ ∓ ψ`.
//!
//! A claim is *refuted* only by a **witness**: a rational point at which a
//! rigorous ball enclosure of `ψ(τx) ∓ ψ(x)` excludes zero. Anything else is
//! *undecided*. Nothing here is a guess.
//!
//! Spin-resolved sectors pass `blocks` (a partition of the particle indices);
//! only swaps inside a block are then considered, so "antisymmetric" means
//! antisymmetric within every block (e.g. `(N↑, N↓)`).
//!
//! # Symbolic `N`
//!
//! [`check_exchange_symbolic`] decides recognisable forms for every `N` at
//! once, with particle `i` the vector `(Indexed(b, i))_b` over the given bases:
//!
//! * one-body sums and products `Σ_{i=1}^N f(r_i)`, `∏_{i=1}^N f(r_i)` are
//!   symmetric (reindexing);
//! * pair sums `Σ_{i<j} g(r_i, r_j)` (written `Sum(Sum(g, j, i+1, N), i, 1, N)`)
//!   are symmetric when `g(a, b) = g(b, a)` — proved by a zero test in two
//!   fresh variables;
//! * pair products `∏_{i<j} g(r_i, r_j)` are symmetric for symmetric `g` and
//!   antisymmetric for `g(a, b) = −g(b, a)` (a permutation `σ` flips exactly
//!   `inv(σ)` pairs, so the product picks up `sgn σ`) — the Vandermonde
//!   `∏_{i<j}(x_i − x_j)` is the example;
//! * `SlaterDet(φ, a, i, N) = det[φ_a(r_i)]_{a,i=1..N}` is antisymmetric
//!   (swapping two particles swaps two columns);
//! * and products, powers, `|·|` and functions of these, by the same rules as
//!   for concrete `N`.
//!
//! The side conditions (the body depends on `i` only through `r_i`, `g` is
//! (anti)symmetric) are checked exactly. A claim that is not proved this way
//! is tried at `N = 2, 3, 4`: a concrete refutation is a counterexample to
//! "for every `N`". Otherwise the answer is *undecided* — a pattern seen at a
//! few `N` is never reported as a proof.

use std::collections::{BTreeSet, HashMap, HashSet};

use rug::Rational;

use crate::ball::{ArbBall, IntervalEval};
use crate::kernel::subs::subs;
use crate::kernel::{Domain, ExprData, ExprId, ExprPool};
use crate::matrix::zero_test::{zero_status, ZeroStatus};
use crate::matrix::Matrix;
use crate::simplify::engine::simplify;

use super::error::ManyBodyError;
use super::qpoly::QPoly;

/// Head of the symbolic-`N` Slater determinant node
/// `SlaterDet(body, a, i, N) = det[body(a, r_i)]_{a, i = 1..N}`.
pub const SLATER_DET: &str = "SlaterDet";

/// Working precision of witness enclosures (bits).
const WITNESS_PREC: u32 = 128;
/// Sample points tried per witness search.
const WITNESS_ROUNDS: usize = 6;
/// Largest `N` tried when refuting a symbolic-`N` claim.
const MAX_INSTANCE_N: i64 = 4;

/// The outcome of one claim.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClaimStatus {
    /// Proved exactly.
    Proved,
    /// Refuted by a witness (an exact point where the identity fails).
    Refuted,
    /// Neither could be established.
    Undecided,
}

impl ClaimStatus {
    /// `"proved"`, `"refuted"` or `"undecided"`.
    pub fn as_str(self) -> &'static str {
        match self {
            ClaimStatus::Proved => "proved",
            ClaimStatus::Refuted => "refuted",
            ClaimStatus::Undecided => "undecided",
        }
    }
}

/// A concrete counterexample to an exchange claim.
#[derive(Clone, Debug)]
pub struct ExchangeWitness {
    /// Number of particles of the instance (the `N` itself for concrete `N`).
    pub n_particles: usize,
    /// The two particles exchanged (0-based).
    pub swap: (usize, usize),
    /// The exact rational value given to every free symbol.
    pub point: Vec<(ExprId, Rational)>,
    /// Enclosure `(mid, rad)` of `ψ(x)` at the point.
    pub psi: (f64, f64),
    /// Enclosure `(mid, rad)` of `ψ(τx)` at the point.
    pub psi_swapped: (f64, f64),
    /// Enclosure `(mid, rad)` of the defect `ψ(τx) − s·ψ(x)` (`s = +1` for
    /// the symmetric claim, `−1` for the antisymmetric one); it excludes `0`.
    pub defect: (f64, f64),
}

/// One claim (symmetric / antisymmetric) with its evidence.
#[derive(Clone, Debug)]
pub struct ClaimReport {
    /// Proved, refuted or undecided.
    pub status: ClaimStatus,
    /// The counterexample when refuted.
    pub witness: Option<ExchangeWitness>,
}

/// How one transposition acts on `ψ`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SwapSign {
    /// `ψ∘τ = ψ`, proved.
    Plus,
    /// `ψ∘τ = −ψ`, proved.
    Minus,
    /// `ψ ≡ 0`: both.
    Zero,
    /// Neither, with witnesses for both.
    Neither,
    /// Not decided.
    Unknown,
}

/// The verdict for one transposition.
#[derive(Clone, Debug)]
pub struct SwapCheck {
    /// The particles exchanged (0-based).
    pub swap: (usize, usize),
    /// How `ψ` transforms.
    pub sign: SwapSign,
    /// Which tier decided it: `"structural"`, `"polynomial"`, `"zero-test"`,
    /// `"witness"` or `"none"`.
    pub method: &'static str,
}

/// The result of an exchange-symmetry check.
#[derive(Clone, Debug)]
pub struct ExchangeReport {
    /// Is `ψ` symmetric (within every block)?
    pub symmetric: ClaimReport,
    /// Is `ψ` antisymmetric (within every block)?
    pub antisymmetric: ClaimReport,
    /// The generating transpositions checked (concrete `N`), or those of the
    /// instances tried (symbolic `N`).
    pub swaps: Vec<SwapCheck>,
    /// The structural argument for a symbolic-`N` proof (empty otherwise).
    pub lemmas: Vec<String>,
}

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

fn is_symbol(e: ExprId, pool: &ExprPool) -> bool {
    pool.with(e, |d| matches!(d, ExprData::Symbol { .. }))
}

pub(crate) fn free_symbols(e: ExprId, pool: &ExprPool) -> BTreeSet<ExprId> {
    let mut out = BTreeSet::new();
    let mut seen = HashSet::new();
    let mut stack = vec![e];
    while let Some(n) = stack.pop() {
        if !seen.insert(n) {
            continue;
        }
        match pool.get(n) {
            ExprData::Symbol { .. } => {
                out.insert(n);
            }
            ExprData::Add(a) | ExprData::Mul(a) => stack.extend(a),
            ExprData::Func { args, .. } => stack.extend(args),
            ExprData::Pow { base, exp } => {
                stack.push(base);
                stack.push(exp);
            }
            ExprData::Piecewise { branches, default } => {
                for (c, v) in branches {
                    stack.push(c);
                    stack.push(v);
                }
                stack.push(default);
            }
            ExprData::Predicate { args, .. } => stack.extend(args),
            _ => {}
        }
    }
    out
}

fn int_literal(e: ExprId, pool: &ExprPool) -> Option<rug::Integer> {
    pool.with(e, |d| match d {
        ExprData::Integer(n) => Some(n.0.clone()),
        _ => None,
    })
}

/// A unary `f` with `f(−u) = −f(u)` (the registry's parity).
fn is_odd_function(name: &str) -> bool {
    crate::primitive::builtin().parity(name) == crate::primitive::Parity::Odd
}

/// A unary `f` with `f(−u) = f(u)`.
fn is_even_function(name: &str) -> bool {
    crate::primitive::builtin().parity(name) == crate::primitive::Parity::Even
}

/// Validate particle coordinates: equal dimension, distinct symbols.
pub(crate) fn validate_particles(
    particles: &[Vec<ExprId>],
    pool: &ExprPool,
) -> Result<usize, ManyBodyError> {
    let bad = |d: String| ManyBodyError::Particles { detail: d };
    let Some(first) = particles.first() else {
        return Err(bad("no particles".into()));
    };
    let d = first.len();
    if d == 0 {
        return Err(bad("particles have no coordinates".into()));
    }
    let mut seen = HashSet::new();
    for (i, p) in particles.iter().enumerate() {
        if p.len() != d {
            return Err(bad(format!(
                "particle {i} has {} coordinates, particle 0 has {d}",
                p.len()
            )));
        }
        for &c in p {
            if !is_symbol(c, pool) {
                return Err(bad(format!(
                    "coordinate {} of particle {i} is not a symbol",
                    pool.display(c)
                )));
            }
            if !seen.insert(c) {
                return Err(bad(format!("coordinate {} appears twice", pool.display(c))));
            }
        }
    }
    Ok(d)
}

fn validate_blocks(blocks: &[Vec<usize>], n: usize) -> Result<(), ManyBodyError> {
    let mut seen = vec![false; n];
    for b in blocks {
        for &i in b {
            if i >= n || seen[i] {
                return Err(ManyBodyError::Particles {
                    detail: format!(
                        "spin blocks must partition 0..{n}; index {i} is out of range or repeated"
                    ),
                });
            }
            seen[i] = true;
        }
    }
    if seen.iter().any(|s| !s) {
        return Err(ManyBodyError::Particles {
            detail: format!("spin blocks must cover every particle 0..{n}"),
        });
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// witnesses
// ---------------------------------------------------------------------------

fn scrambled(index: usize, round: usize) -> i64 {
    let mut x = (index as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add((round as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
        .wrapping_add(0x2545_F491_4F6C_DD1D);
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    (x % 7919) as i64
}

/// A rational sample for symbol number `index` in round `round`: integers
/// for integer-domain symbols, positive values for positive ones, otherwise
/// signed values of moderate size (distinct with overwhelming likelihood).
fn sample_value(sym: ExprId, index: usize, round: usize, pool: &ExprPool) -> Option<Rational> {
    let (name, domain) = pool.with(sym, |d| match d {
        ExprData::Symbol { name, domain, .. } => Some((name.clone(), *domain)),
        _ => None,
    })?;
    if matches!(name.as_str(), "pi" | "E" | "I" | "oo" | "e") {
        return None;
    }
    let k = scrambled(index, round);
    Some(match domain {
        Domain::Integer => Rational::from(2 + k % 7),
        Domain::Positive => Rational::from((300 + k, 257)),
        _ => Rational::from((k - 3959, 1531 + 2 * round as i64)),
    })
}

fn ball_pair(b: &ArbBall) -> (f64, f64) {
    (b.mid_f64(), b.rad_f64())
}

fn excludes_zero(b: &ArbBall) -> bool {
    if !b.rad.is_finite() || !b.mid.is_finite() {
        return false;
    }
    let lo = b.lo();
    let hi = b.hi();
    !lo.is_nan() && !hi.is_nan() && (lo > 0.0 || hi < 0.0)
}

/// Search a rational point where `ψ(τx) − s·ψ(x)` provably does not vanish.
fn find_witness(
    psi: ExprId,
    psi_t: ExprId,
    s: i32,
    swap: (usize, usize),
    n_particles: usize,
    pool: &ExprPool,
) -> Option<ExchangeWitness> {
    let defect = pool.add(vec![psi_t, pool.mul(vec![pool.integer(-s), psi])]);
    let mut syms: BTreeSet<ExprId> = free_symbols(psi, pool);
    syms.extend(free_symbols(psi_t, pool));
    let syms: Vec<ExprId> = syms.into_iter().collect();
    for round in 0..WITNESS_ROUNDS {
        let mut point = Vec::with_capacity(syms.len());
        let mut ev = IntervalEval::new(WITNESS_PREC);
        let mut ok = true;
        for (idx, &sym) in syms.iter().enumerate() {
            let Some(v) = sample_value(sym, idx, round, pool) else {
                ok = false;
                break;
            };
            ev.bind(sym, ArbBall::from_rational(&v, WITNESS_PREC));
            point.push((sym, v));
        }
        if !ok {
            return None;
        }
        let Some(db) = ev.eval(defect, pool) else {
            continue;
        };
        if !excludes_zero(&db) {
            continue;
        }
        let pb = ev.eval(psi, pool)?;
        let tb = ev.eval(psi_t, pool)?;
        return Some(ExchangeWitness {
            n_particles,
            swap,
            point,
            psi: ball_pair(&pb),
            psi_swapped: ball_pair(&tb),
            defect: ball_pair(&db),
        });
    }
    None
}

// ---------------------------------------------------------------------------
// concrete N: relating a factor to its image under one transposition
// ---------------------------------------------------------------------------

/// Decides `a = s·b` (`s = ±1`) for two expressions, structurally where it
/// can: products and sums are matched factor by factor (in any order, since
/// a transposition permutes the factors of a pair product), integer powers
/// and odd functions carry signs, `|u| = |v|` when `u = ±v`, and any other
/// function agrees when its arguments do. The fallbacks are an exact
/// polynomial comparison and (in `deep` mode) the sound zero test.
pub(crate) struct Relator<'a> {
    pool: &'a ExprPool,
    memo: HashMap<(ExprId, ExprId, bool), Relation>,
}

/// `Some((±1, method))` when `a = ±b` is proved.
type Relation = Option<(i8, &'static str)>;

fn split_coeff(e: ExprId, pool: &ExprPool) -> (Rational, Vec<ExprId>) {
    let num = |x: ExprId| -> Option<Rational> {
        pool.with(x, |d| match d {
            ExprData::Integer(k) => Some(Rational::from(&k.0)),
            ExprData::Rational(q) => Some(q.0.clone()),
            _ => None,
        })
    };
    if let Some(c) = num(e) {
        return (c, Vec::new());
    }
    match pool.get(e) {
        ExprData::Mul(args) => {
            let mut c = Rational::from(1);
            let mut rest = Vec::new();
            for a in args {
                match num(a) {
                    Some(k) => c *= k,
                    None => rest.push(a),
                }
            }
            (c, rest)
        }
        _ => (Rational::from(1), vec![e]),
    }
}

impl<'a> Relator<'a> {
    pub(crate) fn new(pool: &'a ExprPool) -> Self {
        Relator {
            pool,
            memo: HashMap::new(),
        }
    }

    /// `Some((s, method))` when `a = s·b` is proved.
    pub(crate) fn rel(&mut self, a: ExprId, b: ExprId, deep: bool) -> Option<(i8, &'static str)> {
        if a == b {
            return Some((1, "structural"));
        }
        if let Some(r) = self.memo.get(&(a, b, deep)) {
            return *r;
        }
        let r = self.rel_uncached(a, b, deep);
        self.memo.insert((a, b, deep), r);
        r
    }

    /// Greedy signed matching of two factor lists; `Some(product of signs)`
    /// (or, with `all_same`, the common sign of every pair).
    fn match_lists(&mut self, xs: &[ExprId], ys: &[ExprId], all_same: bool) -> Option<i8> {
        if xs.len() != ys.len() {
            return None;
        }
        let mut used = vec![false; ys.len()];
        let mut sign = 1i8;
        let mut common: Option<i8> = None;
        for &x in xs {
            let mut found = None;
            // Cheap pass first, then the deep one.
            for deep in [false, true] {
                for (k, &y) in ys.iter().enumerate() {
                    if used[k] {
                        continue;
                    }
                    if let Some((s, _)) = self.rel(x, y, deep) {
                        found = Some((k, s));
                        break;
                    }
                }
                if found.is_some() {
                    break;
                }
            }
            let (k, s) = found?;
            used[k] = true;
            sign *= s;
            match common {
                None => common = Some(s),
                Some(c) if c == s => {}
                Some(_) if all_same => return None,
                Some(_) => {}
            }
        }
        Some(if all_same { common.unwrap_or(1) } else { sign })
    }

    fn rel_uncached(&mut self, a: ExprId, b: ExprId, deep: bool) -> Option<(i8, &'static str)> {
        let pool = self.pool;
        let (ca, fa) = split_coeff(a, pool);
        let (cb, fb) = split_coeff(b, pool);
        let plain = fa.len() == 1 && fb.len() == 1 && fa[0] == a && fb[0] == b;
        if !plain {
            let s0 = if ca == cb {
                1
            } else if ca == Rational::from(-&cb) {
                -1
            } else {
                0
            };
            if s0 != 0 {
                if let Some(s) = self.match_lists(&fa, &fb, false) {
                    return Some((s0 * s, "structural"));
                }
            }
        } else {
            match (pool.get(a), pool.get(b)) {
                (ExprData::Add(xs), ExprData::Add(ys)) => {
                    if let Some(s) = self.match_lists(&xs, &ys, true) {
                        return Some((s, "structural"));
                    }
                }
                (ExprData::Pow { base: b1, exp: e1 }, ExprData::Pow { base: b2, exp: e2 }) => {
                    if e1 == e2 {
                        if let Some(k) = int_literal(e1, pool) {
                            if let Some((s, _)) = self.rel(b1, b2, deep) {
                                return Some((if k.is_odd() { s } else { 1 }, "structural"));
                            }
                        } else if let Some((1, _)) = self.rel(b1, b2, deep) {
                            return Some((1, "structural"));
                        }
                    } else if let (Some((1, _)), Some((1, _))) =
                        (self.rel(b1, b2, deep), self.rel(e1, e2, deep))
                    {
                        return Some((1, "structural"));
                    }
                }
                (ExprData::Func { name: n1, args: a1 }, ExprData::Func { name: n2, args: a2 })
                    if n1 == n2 && a1.len() == a2.len() =>
                {
                    if a1.len() == 1 && is_even_function(&n1) {
                        if self.rel(a1[0], a2[0], deep).is_some() {
                            return Some((1, "structural"));
                        }
                    } else if a1.len() == 1 && is_odd_function(&n1) {
                        if let Some((s, _)) = self.rel(a1[0], a2[0], deep) {
                            return Some((s, "structural"));
                        }
                    } else if a1
                        .iter()
                        .zip(&a2)
                        .all(|(&x, &y)| matches!(self.rel(x, y, deep), Some((1, _))))
                    {
                        return Some((1, "structural"));
                    }
                }
                _ => {}
            }
        }
        // Exact polynomial comparison over ℚ in the symbols of both.
        let mut vars: BTreeSet<ExprId> = free_symbols(a, pool);
        vars.extend(free_symbols(b, pool));
        let vars: Vec<ExprId> = vars.into_iter().collect();
        if let (Some(p), Some(q)) = (
            QPoly::from_expr(a, &vars, pool),
            QPoly::from_expr(b, &vars, pool),
        ) {
            if p == q {
                return Some((1, "polynomial"));
            }
            if p == q.neg() {
                return Some((-1, "polynomial"));
            }
            return None;
        }
        if !deep {
            return None;
        }
        let minus = pool.add(vec![a, pool.mul(vec![pool.integer(-1), b])]);
        if zero_status(pool, minus) == ZeroStatus::ProvedZero {
            return Some((1, "zero-test"));
        }
        if zero_status(pool, pool.add(vec![a, b])) == ZeroStatus::ProvedZero {
            return Some((-1, "zero-test"));
        }
        None
    }
}

struct SwapSigner<'a> {
    map: HashMap<ExprId, ExprId>,
    pool: &'a ExprPool,
    rel: Relator<'a>,
}

impl<'a> SwapSigner<'a> {
    fn new(map: HashMap<ExprId, ExprId>, pool: &'a ExprPool) -> Self {
        SwapSigner {
            map,
            pool,
            rel: Relator::new(pool),
        }
    }

    fn image(&self, f: ExprId) -> ExprId {
        subs(f, &self.map, self.pool)
    }

    /// `Some((±1, method))` when `f∘τ = ±f` is proved.
    fn sign(&mut self, f: ExprId) -> Option<(i8, &'static str)> {
        let ft = self.image(f);
        self.rel.rel(ft, f, true)
    }
}

/// Decide one transposition and contribute to the two claims.
fn check_swap(
    psi: ExprId,
    swap: (usize, usize),
    particles: &[Vec<ExprId>],
    pool: &ExprPool,
) -> (SwapCheck, ClaimReport, ClaimReport) {
    let (i, j) = swap;
    let mut map = HashMap::new();
    for (a, b) in particles[i].iter().zip(&particles[j]) {
        map.insert(*a, *b);
        map.insert(*b, *a);
    }
    let n = particles.len();
    let mut signer = SwapSigner::new(map, pool);
    let psi_t = signer.image(psi);
    let proved = |w| ClaimReport {
        status: ClaimStatus::Proved,
        witness: w,
    };
    let try_refute = |s: i32| -> ClaimReport {
        match find_witness(psi, psi_t, s, swap, n, pool) {
            Some(w) => ClaimReport {
                status: ClaimStatus::Refuted,
                witness: Some(w),
            },
            None => ClaimReport {
                status: ClaimStatus::Undecided,
                witness: None,
            },
        }
    };
    match signer.sign(psi) {
        Some((s, method)) => {
            // The other claim holds too iff ψ ≡ 0.
            let other = try_refute(-(s as i32));
            let both = other.status == ClaimStatus::Undecided
                && zero_status(pool, psi) == ZeroStatus::ProvedZero;
            let (sym, anti, sign) = match (s, both) {
                (_, true) => (proved(None), proved(None), SwapSign::Zero),
                (1, false) => (proved(None), other, SwapSign::Plus),
                (_, false) => (other, proved(None), SwapSign::Minus),
            };
            (SwapCheck { swap, sign, method }, sym, anti)
        }
        None => {
            let sym = try_refute(1);
            let anti = try_refute(-1);
            let sign = if sym.status == ClaimStatus::Refuted && anti.status == ClaimStatus::Refuted
            {
                SwapSign::Neither
            } else {
                SwapSign::Unknown
            };
            let method = if sign == SwapSign::Neither {
                "witness"
            } else {
                "none"
            };
            (SwapCheck { swap, sign, method }, sym, anti)
        }
    }
}

fn combine(acc: &mut ClaimReport, r: ClaimReport) {
    match (acc.status, r.status) {
        (ClaimStatus::Refuted, _) => {}
        (_, ClaimStatus::Refuted) => *acc = r,
        (ClaimStatus::Proved, ClaimStatus::Undecided) => *acc = r,
        _ => {}
    }
}

/// Decide whether `psi` is symmetric and whether it is antisymmetric under
/// exchange of the particles `particles[i]` (each a list of `D` coordinate
/// symbols), exactly.
///
/// With `blocks` (a partition of `0..N`), only exchanges within a block are
/// considered — the spin-resolved sectors of a Slater–Jastrow wavefunction.
///
/// # Errors
///
/// `E-MB-100` for malformed particles or blocks.
pub fn check_exchange(
    psi: ExprId,
    particles: &[Vec<ExprId>],
    blocks: Option<&[Vec<usize>]>,
    pool: &ExprPool,
) -> Result<ExchangeReport, ManyBodyError> {
    validate_particles(particles, pool)?;
    let n = particles.len();
    let all: Vec<Vec<usize>> = vec![(0..n).collect()];
    let blocks = match blocks {
        Some(b) => {
            validate_blocks(b, n)?;
            b.to_vec()
        }
        None => all,
    };
    let mut sym = ClaimReport {
        status: ClaimStatus::Proved,
        witness: None,
    };
    let mut anti = sym.clone();
    let mut swaps = Vec::new();
    for b in &blocks {
        for w in b.windows(2) {
            let (c, s, a) = check_swap(psi, (w[0], w[1]), particles, pool);
            swaps.push(c);
            combine(&mut sym, s);
            combine(&mut anti, a);
        }
    }
    Ok(ExchangeReport {
        symmetric: sym,
        antisymmetric: anti,
        swaps,
        lemmas: Vec::new(),
    })
}

// ---------------------------------------------------------------------------
// symbolic N
// ---------------------------------------------------------------------------

fn binder_parts(e: ExprId, pool: &ExprPool) -> Option<(String, ExprId, ExprId, ExprId, ExprId)> {
    pool.with(e, |d| match d {
        ExprData::Func { name, args }
            if (name == "Sum" || name == "Product" || name == SLATER_DET) && args.len() == 4 =>
        {
            Some((name.clone(), args[0], args[1], args[2], args[3]))
        }
        _ => None,
    })
}

/// The coordinate nodes of particle `idx`: `Indexed(b, idx)` per base, or
/// `Indexed(b, idx, c)` for `c = 1..D` with the 3-argument form.
fn particle_keys(
    bases: &[ExprId],
    dim: Option<usize>,
    idx: ExprId,
    pool: &ExprPool,
) -> Vec<ExprId> {
    let mut out = Vec::new();
    for &b in bases {
        match dim {
            None => out.push(pool.func("Indexed", vec![b, idx])),
            Some(d) => {
                for c in 1..=d as i64 {
                    out.push(pool.func("Indexed", vec![b, idx, pool.integer(c)]));
                }
            }
        }
    }
    out
}

struct SymbolicSigner<'a> {
    bases: Vec<ExprId>,
    dim: Option<usize>,
    base_set: HashSet<ExprId>,
    n: ExprId,
    pool: &'a ExprPool,
    lemmas: Vec<String>,
    fresh: usize,
}

impl<'a> SymbolicSigner<'a> {
    /// Does `e` mention a particle coordinate (an `Indexed(b, ·)` node)?
    fn mentions_particles(&self, e: ExprId) -> bool {
        free_symbols(e, self.pool)
            .iter()
            .any(|s| self.base_set.contains(s))
    }

    fn fresh_vector(&mut self, tag: &str) -> Vec<ExprId> {
        self.fresh += 1;
        let k = self.fresh;
        let count = self.bases.len() * self.dim.unwrap_or(1);
        (0..count)
            .map(|c| self.pool.symbol(format!("_mb_{tag}{k}_{c}"), Domain::Real))
            .collect()
    }

    /// Replace `Indexed(b, idx)` by `vec[b]` throughout `e`.
    fn bind_index(&self, e: ExprId, idx: ExprId, vec: &[ExprId]) -> ExprId {
        let keys = particle_keys(&self.bases, self.dim, idx, self.pool);
        let map: HashMap<ExprId, ExprId> = keys.into_iter().zip(vec.iter().copied()).collect();
        subs(e, &map, self.pool)
    }

    /// A body depending on its index only through the particle vector.
    fn one_body(&mut self, body: ExprId, i: ExprId) -> Option<ExprId> {
        let a = self.fresh_vector("a");
        let g = self.bind_index(body, i, &a);
        let pool = self.pool;
        if crate::kernel::subs::mentions_var(g, i, pool) || self.mentions_particles(g) {
            return None;
        }
        Some(g)
    }

    fn is_one(&self, e: ExprId) -> bool {
        int_literal(e, self.pool).is_some_and(|k| k == 1)
    }

    fn sign(&mut self, f: ExprId) -> Option<i8> {
        let pool = self.pool;
        if !self.mentions_particles(f) {
            return Some(1);
        }
        if let Some((head, body, i, lo, hi)) = binder_parts(f, pool) {
            return self.binder_sign(f, &head, body, i, lo, hi);
        }
        match pool.get(f) {
            ExprData::Mul(args) => {
                let mut s = 1i8;
                for a in args {
                    s *= self.sign(a)?;
                }
                Some(s)
            }
            ExprData::Add(args) => {
                let mut s: Option<i8> = None;
                for a in args {
                    let t = self.sign(a)?;
                    match s {
                        None => s = Some(t),
                        Some(u) if u == t => {}
                        _ => return None,
                    }
                }
                s
            }
            ExprData::Pow { base, exp } => {
                if !self.mentions_particles(exp) {
                    if let Some(k) = int_literal(exp, pool) {
                        let s = self.sign(base)?;
                        return Some(if k.is_odd() { s } else { 1 });
                    }
                    return (self.sign(base)? == 1).then_some(1);
                }
                (self.sign(base)? == 1 && self.sign(exp)? == 1).then_some(1)
            }
            ExprData::Func { name, args } => {
                if name == "Indexed" {
                    return None;
                }
                if args.len() == 1 && is_even_function(&name) {
                    self.sign(args[0])?;
                    return Some(1);
                }
                if args.len() == 1 && is_odd_function(&name) {
                    return self.sign(args[0]);
                }
                for a in args {
                    if self.sign(a)? != 1 {
                        return None;
                    }
                }
                Some(1)
            }
            _ => None,
        }
    }

    fn binder_sign(
        &mut self,
        f: ExprId,
        head: &str,
        body: ExprId,
        i: ExprId,
        lo: ExprId,
        hi: ExprId,
    ) -> Option<i8> {
        let pool = self.pool;
        if !is_symbol(i, pool) || !self.is_one(lo) {
            return None;
        }
        let n_minus_1 = pool.add(vec![self.n, pool.integer(-1)]);
        let full = hi == self.n;
        if head == SLATER_DET {
            // SlaterDet(body, a, i, N): `i` here is the orbital index `a` and
            // `body`'s particle index is the 5th slot — see `slater_det_node`.
            return None;
        }
        // Pair form: outer over i, inner over j from i+1 to N.
        if let Some((h2, g, j, lo2, hi2)) = binder_parts(body, pool) {
            if h2 == head
                && (full || hi == n_minus_1)
                && is_symbol(j, pool)
                && lo2 == pool.add(vec![i, pool.integer(1)])
                && hi2 == self.n
            {
                let a = self.fresh_vector("a");
                let c = self.fresh_vector("c");
                let g1 = self.bind_index(self.bind_index(g, i, &a), j, &c);
                let mentions_ij = crate::kernel::subs::mentions_var(g1, i, pool)
                    || crate::kernel::subs::mentions_var(g1, j, pool);
                if mentions_ij || self.mentions_particles(g1) {
                    return None;
                }
                let mut sw = HashMap::new();
                for (x, y) in a.iter().zip(&c) {
                    sw.insert(*x, *y);
                    sw.insert(*y, *x);
                }
                let g2 = subs(g1, &sw, pool);
                let mut relator = Relator::new(pool);
                let rel = relator.rel(g2, g1, true).map(|r| r.0);
                let sym = rel == Some(1);
                let shown = pool.display(f).to_string();
                if sym {
                    self.lemmas.push(format!(
                        "{shown}: a pair {} of g(r_i, r_j) with g(a, b) = g(b, a) (checked exactly) is invariant under every permutation, which only permutes the unordered pairs",
                        if head == "Sum" { "sum" } else { "product" }
                    ));
                    return Some(1);
                }
                if head == "Product" && rel == Some(-1) {
                    self.lemmas.push(format!(
                        "{shown}: a pair product of g(r_i, r_j) with g(a, b) = -g(b, a) (checked exactly) picks up (-1)^inv(σ) = sgn(σ) under a permutation σ, so it is antisymmetric (the Vandermonde case)"
                    ));
                    return Some(-1);
                }
                return None;
            }
        }
        // One-body form over 1..N.
        if !full {
            return None;
        }
        self.one_body(body, i)?;
        self.lemmas.push(format!(
            "{}: a one-body {} over i = 1..N whose body depends on i only through r_i is invariant under reindexing by any permutation",
            pool.display(f),
            if head == "Sum" { "sum" } else { "product" }
        ));
        Some(1)
    }

    /// `SlaterDet(body, a, i, N)`: antisymmetric when `body` depends on the
    /// particle index `i` only through `r_i`.
    fn slater_sign(&mut self, f: ExprId) -> Option<i8> {
        let pool = self.pool;
        let args = pool.with(f, |d| match d {
            ExprData::Func { name, args } if name == SLATER_DET && args.len() == 4 => {
                Some(args.clone())
            }
            _ => None,
        })?;
        let (body, a, i, hi) = (args[0], args[1], args[2], args[3]);
        if hi != self.n || !is_symbol(a, pool) || !is_symbol(i, pool) || a == i {
            return None;
        }
        let v = self.fresh_vector("a");
        let g = self.bind_index(body, i, &v);
        if crate::kernel::subs::mentions_var(g, i, pool) || self.mentions_particles(g) {
            return None;
        }
        self.lemmas.push(format!(
            "{}: det[φ_a(r_i)] with φ depending on i only through r_i; exchanging two particles exchanges two columns, so the determinant changes sign",
            pool.display(f)
        ));
        Some(-1)
    }

    fn sign_top(&mut self, f: ExprId) -> Option<i8> {
        self.sign_with_det(f)
    }

    fn sign_with_det(&mut self, f: ExprId) -> Option<i8> {
        let pool = self.pool;
        if pool.with(
            f,
            |d| matches!(d, ExprData::Func { name, .. } if name == SLATER_DET),
        ) {
            return self.slater_sign(f);
        }
        match pool.get(f) {
            ExprData::Mul(args) if args.iter().any(|&a| self.contains_det(a)) => {
                let mut s = 1i8;
                for a in args {
                    s *= self.sign_with_det(a)?;
                }
                Some(s)
            }
            ExprData::Pow { base, exp } if self.contains_det(base) => {
                let k = int_literal(exp, pool)?;
                let s = self.sign_with_det(base)?;
                Some(if k.is_odd() { s } else { 1 })
            }
            _ if self.contains_det(f) => None,
            _ => self.sign(f),
        }
    }

    fn contains_det(&self, e: ExprId) -> bool {
        let pool = self.pool;
        let mut stack = vec![e];
        let mut seen = HashSet::new();
        while let Some(x) = stack.pop() {
            if !seen.insert(x) {
                continue;
            }
            match pool.get(x) {
                ExprData::Func { name, args } => {
                    if name == SLATER_DET {
                        return true;
                    }
                    stack.extend(args);
                }
                ExprData::Add(a) | ExprData::Mul(a) => stack.extend(a),
                ExprData::Pow { base, exp } => {
                    stack.push(base);
                    stack.push(exp);
                }
                _ => {}
            }
        }
        false
    }
}

/// Expand the binders of a symbolic-`N` expression at `N = k` and replace
/// `Indexed(b, c)` (`c = 1..k`) by fresh symbols; returns the expression and
/// the particle coordinates.
pub(crate) fn instantiate(
    psi: ExprId,
    bases: &[ExprId],
    dim: Option<usize>,
    n: ExprId,
    k: i64,
    pool: &ExprPool,
) -> Result<(ExprId, Vec<Vec<ExprId>>), ManyBodyError> {
    let mut map = HashMap::new();
    map.insert(n, pool.integer(k));
    let e = subs(psi, &map, pool);
    let e = expand_binders(e, pool)?;
    let mut idx_map = HashMap::new();
    let mut particles = Vec::new();
    for c in 1..=k {
        let mut coords = Vec::new();
        for (m, key) in particle_keys(bases, dim, pool.integer(c), pool)
            .into_iter()
            .enumerate()
        {
            let s = pool.symbol(format!("_mb_p{c}_{m}"), Domain::Real);
            idx_map.insert(key, s);
            coords.push(s);
        }
        particles.push(coords);
    }
    let e = subs(e, &idx_map, pool);
    Ok((simplify(e, pool).value, particles))
}

fn expand_binders(e: ExprId, pool: &ExprPool) -> Result<ExprId, ManyBodyError> {
    let bad = |d: String| ManyBodyError::SymbolicForm { detail: d };
    if let Some((head, body, i, lo, hi)) = binder_parts(e, pool) {
        if head == SLATER_DET {
            // SlaterDet(body, a, i, N): rows a = 1..N, columns i = 1..N.
            let (a, idx, nn) = (i, lo, hi);
            let k = int_literal(nn, pool)
                .and_then(|k| k.to_i64())
                .ok_or_else(|| bad("SlaterDet size is not an integer after substitution".into()))?;
            let mut rows = Vec::new();
            for r in 1..=k {
                let mut row = Vec::new();
                for c in 1..=k {
                    let mut m = HashMap::new();
                    m.insert(a, pool.integer(r));
                    m.insert(idx, pool.integer(c));
                    row.push(expand_binders(subs(body, &m, pool), pool)?);
                }
                rows.push(row);
            }
            let m = Matrix::new(rows).map_err(|e| bad(format!("{e}")))?;
            return m.det(pool).map_err(|e| bad(format!("{e}")));
        }
        if !is_symbol(i, pool) {
            return Err(bad(format!("{head} index is not a symbol")));
        }
        let lo = simplify(expand_binders(lo, pool)?, pool).value;
        let hi = simplify(expand_binders(hi, pool)?, pool).value;
        let (Some(l), Some(h)) = (
            int_literal(lo, pool).and_then(|k| k.to_i64()),
            int_literal(hi, pool).and_then(|k| k.to_i64()),
        ) else {
            return Err(bad(format!(
                "{head} bounds are not integers after substitution"
            )));
        };
        let mut terms = Vec::new();
        for v in l..=h {
            let mut m = HashMap::new();
            m.insert(i, pool.integer(v));
            terms.push(expand_binders(subs(body, &m, pool), pool)?);
        }
        return Ok(if head == "Sum" {
            if terms.is_empty() {
                pool.integer(0)
            } else {
                pool.add(terms)
            }
        } else if terms.is_empty() {
            pool.integer(1)
        } else {
            pool.mul(terms)
        });
    }
    Ok(match pool.get(e) {
        ExprData::Add(a) => pool.add(
            a.iter()
                .map(|&x| expand_binders(x, pool))
                .collect::<Result<_, _>>()?,
        ),
        ExprData::Mul(a) => pool.mul(
            a.iter()
                .map(|&x| expand_binders(x, pool))
                .collect::<Result<_, _>>()?,
        ),
        ExprData::Pow { base, exp } => {
            pool.pow(expand_binders(base, pool)?, expand_binders(exp, pool)?)
        }
        ExprData::Func { name, args } => pool.func(
            name,
            args.iter()
                .map(|&x| expand_binders(x, pool))
                .collect::<Result<_, _>>()?,
        ),
        _ => e,
    })
}

/// Decide exchange symmetry of a symbolic-`N` expression for **every** `N`.
///
/// Particle `i` is the vector `(Indexed(b, i))` over `bases` (one base per
/// spatial component), or with `dim = Some(D)` the vector
/// `(Indexed(b, i, c))_{c = 1..D}` (the three-argument form), with `i = 1..n`. Proofs are structural (see the
/// module docs); refutations are exact counterexamples at `N = 2, 3, 4`.
///
/// # Errors
///
/// `E-MB-105` when `n` or a base is not a symbol, or a binder is malformed.
pub fn check_exchange_symbolic(
    psi: ExprId,
    bases: &[ExprId],
    dim: Option<usize>,
    n: ExprId,
    pool: &ExprPool,
) -> Result<ExchangeReport, ManyBodyError> {
    let bad = |d: String| ManyBodyError::SymbolicForm { detail: d };
    if !is_symbol(n, pool) {
        return Err(bad("the particle number must be a symbol".into()));
    }
    if bases.is_empty() || bases.iter().any(|&b| !is_symbol(b, pool)) {
        return Err(bad(
            "pass at least one base symbol (Indexed(b, i) is particle i's coordinate)".into(),
        ));
    }
    let mut signer = SymbolicSigner {
        bases: bases.to_vec(),
        dim,
        base_set: bases.iter().copied().collect(),
        n,
        pool,
        lemmas: Vec::new(),
        fresh: 0,
    };
    let s = signer.sign_top(psi);
    let lemmas = std::mem::take(&mut signer.lemmas);
    let proved = ClaimReport {
        status: ClaimStatus::Proved,
        witness: None,
    };
    let undecided = ClaimReport {
        status: ClaimStatus::Undecided,
        witness: None,
    };
    let (mut sym, mut anti) = match s {
        Some(1) => (proved.clone(), undecided.clone()),
        Some(_) => (undecided.clone(), proved.clone()),
        None => (undecided.clone(), undecided.clone()),
    };
    // Refute the open claims at small N.
    let mut swaps = Vec::new();
    for k in 2..=MAX_INSTANCE_N {
        if sym.status != ClaimStatus::Undecided && anti.status != ClaimStatus::Undecided {
            break;
        }
        let (e, particles) = instantiate(psi, bases, dim, n, k, pool)?;
        let rep = check_exchange(e, &particles, None, pool)?;
        swaps.extend(rep.swaps);
        if sym.status == ClaimStatus::Undecided && rep.symmetric.status == ClaimStatus::Refuted {
            sym = rep.symmetric;
        }
        if anti.status == ClaimStatus::Undecided && rep.antisymmetric.status == ClaimStatus::Refuted
        {
            anti = rep.antisymmetric;
        }
    }
    Ok(ExchangeReport {
        symmetric: sym,
        antisymmetric: anti,
        swaps,
        lemmas: if s.is_some() { lemmas } else { Vec::new() },
    })
}

/// `SlaterDet(body, a, i, n)`: the symbolic-`N` determinant
/// `det[body]_{a, i = 1..n}`, rows indexed by the orbital index `a`, columns
/// by the particle index `i`.
///
/// # Errors
///
/// `E-MB-105` when `a` or `i` is not a symbol, they coincide, or `n`
/// mentions either.
pub fn slater_det_node(
    body: ExprId,
    a: ExprId,
    i: ExprId,
    n: ExprId,
    pool: &ExprPool,
) -> Result<ExprId, ManyBodyError> {
    if !is_symbol(a, pool) || !is_symbol(i, pool) || a == i {
        return Err(ManyBodyError::SymbolicForm {
            detail: "SlaterDet needs two distinct index symbols".into(),
        });
    }
    if crate::kernel::subs::mentions_var(n, a, pool)
        || crate::kernel::subs::mentions_var(n, i, pool)
    {
        return Err(ManyBodyError::SymbolicForm {
            detail: "the size of SlaterDet mentions its own index".into(),
        });
    }
    Ok(pool.func(SLATER_DET, vec![body, a, i, n]))
}

/// `Product(body, k, lo, hi) = ∏_{k=lo}^{hi} body`, the product binder (the
/// twin of [`crate::pde::sum::sum`]'s `Sum`).
///
/// # Errors
///
/// `E-MB-105` when `k` is not a symbol or a bound mentions `k`.
pub fn product_node(
    body: ExprId,
    k: ExprId,
    lo: ExprId,
    hi: ExprId,
    pool: &ExprPool,
) -> Result<ExprId, ManyBodyError> {
    if !is_symbol(k, pool)
        || crate::kernel::subs::mentions_var(lo, k, pool)
        || crate::kernel::subs::mentions_var(hi, k, pool)
    {
        return Err(ManyBodyError::SymbolicForm {
            detail: "Product needs a symbol index that its bounds do not mention".into(),
        });
    }
    Ok(pool.func("Product", vec![body, k, lo, hi]))
}
