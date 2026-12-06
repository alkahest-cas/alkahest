//! The reality and sign oracle: is an expression a real number, and which
//! signs can it take?
//!
//! One walk, one lattice, used by every rule that may only fire on ℝ
//! (`√(u⁴) = u²`, `log(exp(u)) = u`, `log(ab) = log a + log b`), by the
//! ambient-assumption sign algebra ([`super::assumptions::assumed_sign`]) and by
//! the real-form rewrite ([`super::real_form`]).
//!
//! # Contract
//!
//! [`sign_set`] returns `None` when the expression is **not proved real** —
//! it mentions a complex symbol, the imaginary unit, a function not known to be
//! real on real arguments, or a branch-cut function outside its real domain —
//! and otherwise the set of signs the value may take ([`SignSet`]). Every
//! answer is conservative: `None`, or a larger set, only ever declines a
//! rewrite.
//!
//! "Real" means real **wherever the expression is defined**: a pole
//! (`tan(π/2)`, `1/x` at `0`) is not a complex value.
//!
//! # Symbol domains
//!
//! `Real`, `Integer`, `Positive` and `NonNegative` symbols are real.
//! **`Domain::NonZero` says `x ≠ 0` and nothing about the imaginary part**:
//! such a symbol is not proved real here (its sign set, if some other fact
//! makes it real, excludes zero). Four of the oracles this module replaced
//! read it that way and two read it as "real and non-zero"; the conservative
//! reading is the one that cannot license a real-only identity for a complex
//! value. A stated comparison (`x > 0`, `x < 1`) about any expression makes
//! that expression real.
//!
//! Named constants (`π`, `γ`, Catalan's, Glaisher's, `φ`, the Stieltjes
//! constants) are real with the sign of their value — several Stieltjes
//! constants are negative.

use std::collections::HashSet;

use super::assumptions::Sign;
use crate::kernel::{Domain, ExprData, ExprId, ExprPool};

// ---------------------------------------------------------------------------
// Real-on-reals fact
// ---------------------------------------------------------------------------

/// Whether `name(x₁, …)` is real for every real argument tuple where it is
/// defined (isolated poles allowed).
///
/// The one per-function reality fact. Functions that leave ℝ on part of the
/// real line are absent: `log`/`sqrt` (negative argument), `asin`/`acos`/
/// `acosh`/`atanh` (outside their interval), `Ci`/`Chi`/`li`/`loggamma`,
/// `dilog` (`Li₂(2)` is complex), `lambert_w`/`lambert_wm1`, `polygamma` and
/// the orthogonal polynomials of a real degree (`P_{1/2}(−2) = −0.14 + 1.33i`,
/// `T_{1/2}(−2) = 0.71i`), Hankel functions, and every undefined or user
/// function. `sqrt` and `log` are decided from the
/// sign of their argument by [`SignQuery`] instead.
pub(crate) fn real_on_reals(name: &str) -> bool {
    matches!(
        name,
        // The registered primitives that are real on ℝ (the same set as the
        // registry's `real_on_reals` fact in #632).
        "sin"
            | "cos"
            | "tan"
            | "sinh"
            | "cosh"
            | "tanh"
            | "atan"
            | "asinh"
            | "atan2"
            | "exp"
            | "abs"
            | "sign"
            | "heaviside"
            | "floor"
            | "ceil"
            | "round"
            | "conjugate"
            | "re"
            | "im"
            | "arg"
            | "min"
            | "max"
            | "erf"
            | "erfc"
            | "erfi"
            | "gamma"
            | "digamma"
            | "trigamma"
            | "beta"
            | "bessel_j0"
            | "bessel_j1"
            | "airy_ai"
            | "airy_bi"
            | "airy_ai_prime"
            | "airy_bi_prime"
            | "zeta"
            | "zeta_prime"
            | "Ei"
            | "Si"
            | "Shi"
            | "fresnels"
            | "fresnelc"
            // Not registered primitives, but spellings the parsers and
            // printers produce for functions real on ℝ (poles allowed).
            | "cot"
            | "sec"
            | "csc"
            | "coth"
            | "sech"
            | "csch"
            | "acot"
            | "ceiling"
    )
}

// ---------------------------------------------------------------------------
// Sign sets
// ---------------------------------------------------------------------------

/// The set of signs a real quantity may take. Never empty in practice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SignSet {
    neg: bool,
    zero: bool,
    pos: bool,
}

impl SignSet {
    pub(crate) const POS: SignSet = SignSet {
        neg: false,
        zero: false,
        pos: true,
    };
    pub(crate) const NEG: SignSet = SignSet {
        neg: true,
        zero: false,
        pos: false,
    };
    pub(crate) const ZERO: SignSet = SignSet {
        neg: false,
        zero: true,
        pos: false,
    };
    pub(crate) const NONNEG: SignSet = SignSet {
        neg: false,
        zero: true,
        pos: true,
    };
    pub(crate) const NONPOS: SignSet = SignSet {
        neg: true,
        zero: true,
        pos: false,
    };
    #[cfg(test)]
    pub(crate) const NONZERO: SignSet = SignSet {
        neg: true,
        zero: false,
        pos: true,
    };
    pub(crate) const ANY: SignSet = SignSet {
        neg: true,
        zero: true,
        pos: true,
    };

    pub(crate) fn of_sign(s: Sign) -> SignSet {
        match s {
            Sign::Negative => SignSet::NEG,
            Sign::Zero => SignSet::ZERO,
            Sign::Positive => SignSet::POS,
        }
    }

    pub(crate) fn of_ordering(o: std::cmp::Ordering) -> SignSet {
        match o {
            std::cmp::Ordering::Less => SignSet::NEG,
            std::cmp::Ordering::Equal => SignSet::ZERO,
            std::cmp::Ordering::Greater => SignSet::POS,
        }
    }

    fn is_empty(self) -> bool {
        !(self.neg || self.zero || self.pos)
    }

    /// `true` when every value in the set is `≥ 0`.
    pub(crate) fn is_nonneg(self) -> bool {
        !self.neg
    }

    /// `true` when every value in the set is `≤ 0`.
    pub(crate) fn is_nonpos(self) -> bool {
        !self.pos
    }

    /// `true` when the quantity is strictly positive.
    pub(crate) fn is_pos(self) -> bool {
        self == SignSet::POS
    }

    /// `true` when the quantity is strictly negative.
    pub(crate) fn is_neg(self) -> bool {
        self == SignSet::NEG
    }

    /// `true` when zero is excluded.
    pub(crate) fn is_nonzero(self) -> bool {
        !self.zero
    }

    /// The exact sign when the set is a singleton.
    pub(crate) fn to_sign(self) -> Option<Sign> {
        match (self.neg, self.zero, self.pos) {
            (true, false, false) => Some(Sign::Negative),
            (false, true, false) => Some(Sign::Zero),
            (false, false, true) => Some(Sign::Positive),
            _ => None,
        }
    }

    pub(crate) fn negate(self) -> SignSet {
        SignSet {
            neg: self.pos,
            zero: self.zero,
            pos: self.neg,
        }
    }

    /// Intersection of two independent facts about the same quantity. An
    /// empty intersection means the facts contradict each other; the first
    /// is kept rather than inventing a sign.
    pub(crate) fn meet(self, other: SignSet) -> SignSet {
        let m = SignSet {
            neg: self.neg && other.neg,
            zero: self.zero && other.zero,
            pos: self.pos && other.pos,
        };
        if m.is_empty() {
            self
        } else {
            m
        }
    }

    /// Union: the quantity is one of two values (a `Piecewise`).
    fn join(self, other: SignSet) -> SignSet {
        SignSet {
            neg: self.neg || other.neg,
            zero: self.zero || other.zero,
            pos: self.pos || other.pos,
        }
    }

    pub(crate) fn mul(self, other: SignSet) -> SignSet {
        SignSet {
            neg: (self.neg && other.pos) || (self.pos && other.neg),
            zero: self.zero || other.zero,
            pos: (self.pos && other.pos) || (self.neg && other.neg),
        }
    }

    pub(crate) fn add(self, other: SignSet) -> SignSet {
        SignSet {
            neg: self.neg || other.neg,
            pos: self.pos || other.pos,
            zero: (self.zero && other.zero) || (self.pos && other.neg) || (self.neg && other.pos),
        }
    }

    /// Sign set of `x^n` for an integer `n` (`x ≠ 0` implied when `n < 0`).
    pub(crate) fn pow_int(self, n: i64) -> SignSet {
        if n == 0 {
            return SignSet::POS;
        }
        let zero = self.zero && n > 0;
        if n % 2 == 0 {
            SignSet {
                neg: false,
                zero,
                pos: self.pos || self.neg,
            }
        } else {
            SignSet {
                neg: self.neg,
                zero,
                pos: self.pos,
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The walk
// ---------------------------------------------------------------------------

/// How hard a query works.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Effort {
    /// Structure, domains and stated facts only, a few levels deep. For
    /// rule guards on the default `simplify` path, where the answer only ever
    /// permits a rewrite and declining early is always safe.
    Probe,
    /// Structure, domains and stated facts, to full depth.
    Structural,
    /// Deep, and a mixed-sign sum is handed to the polynomial certificate
    /// (AM–GM absorption, then factoring over ℤ) of [`super::real_form`].
    Certified,
}

/// Depth of an [`Effort::Probe`] query: enough for the `c·u^n`, `exp(c·u)`
/// shapes rule guards meet, without turning a rule application into a walk
/// of the whole expression.
const PROBE_DEPTH: u32 = 6;
/// Depth of an [`Effort::Structural`] or [`Effort::Certified`] query.
const DEEP: u32 = 32;

/// One sign/reality query: the pool, the effort, the caller's positivity
/// facts, and a memo shared by every sub-query (the expression is a DAG).
pub(crate) struct SignQuery<'a> {
    pub(crate) pool: &'a ExprPool,
    effort: Effort,
    max_depth: u32,
    /// Expressions the caller knows to be positive (an assumption context's
    /// `Positive` facts).
    positive: Option<&'a HashSet<ExprId>>,
    /// Whether ambient assumption frames exist for this pool; read once.
    ambient: bool,
    memo: crate::kernel::IdMap<Option<SignSet>>,
}

impl<'a> SignQuery<'a> {
    pub(crate) fn new(pool: &'a ExprPool, effort: Effort) -> Self {
        SignQuery {
            pool,
            effort,
            max_depth: match effort {
                Effort::Probe => PROBE_DEPTH,
                Effort::Structural | Effort::Certified => DEEP,
            },
            positive: None,
            ambient: super::assumptions::ambient_assumptions_active(pool),
            memo: Default::default(),
        }
    }

    /// Also treat every expression in `positive` as a positive real.
    pub(crate) fn with_positive(mut self, positive: &'a HashSet<ExprId>) -> Self {
        self.positive = Some(positive);
        self
    }

    /// The sign set of `e`; `None` when `e` is not proved real.
    pub(crate) fn sign(&mut self, e: ExprId) -> Option<SignSet> {
        self.sign_at(e, 0)
    }

    pub(crate) fn sign_at(&mut self, e: ExprId, depth: u32) -> Option<SignSet> {
        if depth > self.max_depth {
            return None;
        }
        if let Some(v) = self.memo.get(&e) {
            return *v;
        }
        let v = self.uncached(e, depth);
        self.memo.insert(e, v);
        v
    }

    /// Facts about `e` itself rather than its structure: the caller's
    /// positivity facts and the ambient frames' comparisons and bounds.
    fn stated(&self, e: ExprId) -> SignSet {
        let mut s = SignSet::ANY;
        if self.positive.is_some_and(|p| p.contains(&e)) {
            s = SignSet::POS;
        }
        if self.ambient {
            s = s.meet(super::assumptions::stated_sign_set(e, self.pool));
        }
        s
    }

    fn uncached(&mut self, e: ExprId, depth: u32) -> Option<SignSet> {
        let pool = self.pool;
        let next = depth + 1;
        let structural: Option<SignSet> = match pool.get(e) {
            ExprData::Integer(n) => return Some(SignSet::of_ordering(n.0.cmp0())),
            ExprData::Rational(r) => return Some(SignSet::of_ordering(r.0.cmp0())),
            ExprData::Float(f) => {
                if !f.inner.is_finite() {
                    return None;
                }
                return Some(SignSet::of_ordering(f.inner.cmp0()?));
            }
            ExprData::Symbol { domain, .. } => {
                if pool.is_imaginary_unit(e) {
                    None
                } else if let Some(v) = crate::eval::symbols::constant_value_of(e, pool) {
                    return Some(SignSet::of_ordering(v.partial_cmp(&0.0)?));
                } else {
                    match domain {
                        Domain::Positive => Some(SignSet::POS),
                        Domain::NonNegative => Some(SignSet::NONNEG),
                        Domain::Real | Domain::Integer => Some(SignSet::ANY),
                        Domain::NonZero | Domain::Complex => None,
                    }
                }
            }
            ExprData::Mul(args) => {
                let mut acc = Some(SignSet::POS);
                for &a in &args {
                    match self.sign_at(a, next) {
                        // A product with a zero factor is zero, whatever the
                        // other factors are (ℂ is an integral domain).
                        Some(SignSet::ZERO) => {
                            acc = Some(SignSet::ZERO);
                            break;
                        }
                        Some(s) => acc = acc.map(|x| x.mul(s)),
                        None => acc = None,
                    }
                }
                acc
            }
            ExprData::Add(args) => {
                let mut acc = Some(SignSet::ZERO);
                for &a in &args {
                    let s = self.sign_at(a, next);
                    acc = match (acc, s) {
                        (Some(x), Some(s)) => Some(x.add(s)),
                        _ => None,
                    };
                    if acc.is_none() {
                        break;
                    }
                }
                match acc {
                    Some(mut s) if s.neg && s.pos => {
                        if self.effort == Effort::Certified {
                            if let Some(c) = super::real_form::poly_certificate(e, self, depth) {
                                s = s.meet(c);
                            }
                        }
                        if self.ambient {
                            if let Some(o) = super::assumptions::offset_sign(&args, pool) {
                                s = s.meet(SignSet::of_sign(o));
                            }
                        }
                        Some(s)
                    }
                    other => other,
                }
            }
            ExprData::Pow { base, exp } => self.pow(base, exp, next),
            ExprData::Func { name, args } if args.len() == 1 => self.unary(&name, args[0], next),
            ExprData::Func { name, args } => {
                if real_on_reals(&name) && args.iter().all(|&a| self.sign_at(a, next).is_some()) {
                    Some(SignSet::ANY)
                } else {
                    None
                }
            }
            ExprData::Piecewise { branches, default } => {
                let mut acc = self.sign_at(default, next);
                for (_, v) in branches {
                    acc = match (acc, self.sign_at(v, next)) {
                        (Some(a), Some(b)) => Some(a.join(b)),
                        _ => None,
                    };
                }
                acc
            }
            _ => None,
        };
        let stated = self.stated(e);
        match structural {
            Some(s) => Some(s.meet(stated)),
            // A stated comparison is a claim that the quantity is real.
            None if stated != SignSet::ANY => Some(stated),
            None => None,
        }
    }

    fn pow(&mut self, base: ExprId, exp: ExprId, next: u32) -> Option<SignSet> {
        let pool = self.pool;
        let b = self.sign_at(base, next)?;
        let lit = pool.with(exp, |d| match d {
            ExprData::Integer(n) => Some(Ok(n.0.to_i64())),
            ExprData::Rational(r) => Some(Err(r.0.clone())),
            _ => None,
        });
        match lit {
            Some(Ok(n)) => {
                let s = b.pow_int(n?);
                // `0⁻ⁿ` is undefined, not a sign.
                (!s.is_empty()).then_some(s)
            }
            // A fractional power is real only on a non-negative base.
            Some(Err(r)) => {
                if !b.is_nonneg() {
                    return None;
                }
                let s = SignSet {
                    neg: false,
                    zero: b.zero && r > 0,
                    pos: b.pos,
                };
                (!s.is_empty()).then_some(s)
            }
            // `b^e` with a positive base and a real exponent is positive;
            // `2^i` is not a positive number.
            None => {
                self.sign_at(exp, next)?;
                b.is_pos().then_some(SignSet::POS)
            }
        }
    }

    fn unary(&mut self, name: &str, arg: ExprId, next: u32) -> Option<SignSet> {
        // `|z|` is a non-negative real for every complex `z`.
        if name == "abs" {
            return Some(match self.sign_at(arg, next) {
                Some(a) => SignSet {
                    neg: false,
                    zero: a.zero,
                    pos: a.pos || a.neg,
                },
                None => SignSet::NONNEG,
            });
        }
        // Everything else needs a real argument.
        let a = self.sign_at(arg, next)?;
        Some(match name {
            // Positive on the real line only: `exp(iπ) = −1`.
            "exp" | "cosh" | "erfc" => SignSet::POS,
            // Odd and increasing: the sign of the argument.
            "sinh" | "tanh" | "atan" | "asinh" | "erf" | "erfi" | "sign" => a,
            "sqrt" => {
                if !a.is_nonneg() {
                    return None;
                }
                a
            }
            "heaviside" => SignSet::NONNEG,
            // `log x` is real for `x > 0`, with the sign of `x − 1`.
            "log" | "ln" => {
                if !a.is_pos() {
                    return None;
                }
                let shifted = minus_one(arg, self.pool);
                self.sign_at(shifted, next).unwrap_or(SignSet::ANY)
            }
            other if real_on_reals(other) => SignSet::ANY,
            _ => return None,
        })
    }
}

/// `arg − 1`, with the `−1` folded into a literal summand of `arg` so the
/// sign algebra sees `p` rather than `(1 + p) − 1`.
fn minus_one(arg: ExprId, pool: &ExprPool) -> ExprId {
    let mut terms = pool.with(arg, |d| match d {
        ExprData::Add(xs) => xs.clone(),
        _ => vec![arg],
    });
    let lit = terms.iter().position(|&t| {
        pool.with(t, |d| {
            matches!(d, ExprData::Integer(_) | ExprData::Rational(_))
        })
    });
    match lit {
        Some(i) => {
            let mut c: rug::Rational = pool.with(terms[i], |d| match d {
                ExprData::Integer(n) => rug::Rational::from(n.0.clone()),
                ExprData::Rational(r) => r.0.clone(),
                _ => unreachable!(),
            });
            c -= 1;
            if c == 0 {
                terms.remove(i);
            } else {
                terms[i] = if *c.denom() == 1 {
                    pool.integer(c.numer().clone())
                } else {
                    pool.rational(c.numer().clone(), c.denom().clone())
                };
            }
        }
        None => terms.push(pool.integer(-1_i32)),
    }
    match terms.len() {
        0 => pool.integer(0_i32),
        1 => terms[0],
        _ => pool.add(terms),
    }
}

// ---------------------------------------------------------------------------
// Entry points
// ---------------------------------------------------------------------------

/// Whether a value is real.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RealKind {
    /// Proved real wherever defined.
    Real,
    /// Proved not real: a non-zero real multiple of the imaginary unit.
    NonReal,
    /// Neither established.
    Unknown,
}

/// Is `e` real? Cheap ([`Effort::Probe`]); `Unknown` only declines.
pub(crate) fn real_kind(e: ExprId, pool: &ExprPool) -> RealKind {
    if SignQuery::new(pool, Effort::Probe).sign(e).is_some() {
        return RealKind::Real;
    }
    if is_nonzero_imaginary(e, pool) {
        return RealKind::NonReal;
    }
    RealKind::Unknown
}

/// `i`, or `c·i` for a non-zero rational `c`.
fn is_nonzero_imaginary(e: ExprId, pool: &ExprPool) -> bool {
    if pool.is_imaginary_unit(e) {
        return true;
    }
    pool.with(e, |d| match d {
        ExprData::Mul(args) if args.len() == 2 => {
            let lit = |x: ExprId| {
                pool.with(x, |d| match d {
                    ExprData::Integer(n) => n.0 != 0,
                    ExprData::Rational(r) => r.0 != 0,
                    _ => false,
                })
            };
            (lit(args[0]) && pool.is_imaginary_unit(args[1]))
                || (lit(args[1]) && pool.is_imaginary_unit(args[0]))
        }
        _ => false,
    })
}

/// The sign set of `e` at the given effort; `None` when not proved real.
pub(crate) fn sign_set(e: ExprId, pool: &ExprPool, effort: Effort) -> Option<SignSet> {
    SignQuery::new(pool, effort).sign(e)
}

/// `e` is proved a real number `≥ 0` ([`Effort::Probe`]).
pub(crate) fn is_nonneg(e: ExprId, pool: &ExprPool) -> bool {
    sign_set(e, pool, Effort::Probe).is_some_and(SignSet::is_nonneg)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simplify::assumptions::assumed_sign;

    /// A float whose magnitude is past the `f64` exponent range (`±1e-400`).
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

    /// The sign of a float is read from the `rug` value, not through `to_f64`
    /// (audit A4: `-1e-400` was "non-negative" and `1e-400` not positive).
    #[test]
    fn a_float_below_f64_range_keeps_its_sign() {
        let pool = ExprPool::new();
        let (pos, neg) = (tiny_float(&pool, false), tiny_float(&pool, true));
        assert!(!is_nonneg(neg, &pool));
        assert!(is_nonneg(pos, &pool));
        assert_eq!(sign_set(pos, &pool, Effort::Probe), Some(SignSet::POS));
        assert_eq!(sign_set(neg, &pool, Effort::Probe), Some(SignSet::NEG));
    }

    /// Named constants carry the sign of their value: `γ₁ < 0`. The
    /// real-form prover called every named constant positive.
    #[test]
    fn named_constants_have_the_sign_of_their_value() {
        let pool = ExprPool::new();
        let g1 = pool.symbol("StieltjesGamma1", Domain::Real);
        let pi = crate::eval::symbols::pi_symbol(&pool);
        assert_eq!(sign_set(g1, &pool, Effort::Certified), Some(SignSet::NEG));
        assert_eq!(sign_set(pi, &pool, Effort::Probe), Some(SignSet::POS));
        // `assumed_sign(π)` was `None`.
        assert_eq!(assumed_sign(pi, &pool), Some(Sign::Positive));
    }

    /// `√(−2)` is `i√2`, not a negative number: `assumed_sign` used to pass
    /// the radicand's sign through `sqrt`.
    #[test]
    fn sqrt_of_a_negative_has_no_sign() {
        let pool = ExprPool::new();
        let e = pool.func("sqrt", vec![pool.integer(-2_i32)]);
        assert_eq!(assumed_sign(e, &pool), None);
        assert_eq!(real_kind(e, &pool), RealKind::Unknown);
    }

    /// `Domain::NonZero` is not a claim of reality; `Real` and friends are.
    #[test]
    fn nonzero_domain_is_not_real() {
        let pool = ExprPool::new();
        let w = pool.symbol("w", Domain::NonZero);
        let x = pool.symbol("x", Domain::Real);
        assert_eq!(real_kind(w, &pool), RealKind::Unknown);
        assert_eq!(real_kind(x, &pool), RealKind::Real);
        // `w²` is still not proved non-negative.
        assert!(!is_nonneg(pool.pow(w, pool.integer(2_i32)), &pool));
    }

    /// `|z|` is a non-negative real for a complex `z`; `exp(z)` is not
    /// positive; a complex-valued or unknown function is not real.
    #[test]
    fn complex_arguments() {
        let pool = ExprPool::new();
        let z = pool.symbol("z", Domain::Complex);
        let x = pool.symbol("x", Domain::Real);
        assert_eq!(
            sign_set(pool.func("abs", vec![z]), &pool, Effort::Probe),
            Some(SignSet::NONNEG)
        );
        assert_eq!(
            real_kind(pool.func("exp", vec![z]), &pool),
            RealKind::Unknown
        );
        assert_eq!(assumed_sign(pool.func("cosh", vec![z]), &pool), None);
        for f in [
            pool.func("hankel1", vec![pool.integer(0_i32), x]),
            pool.func("mystery", vec![x]),
            pool.func("dilog", vec![x]),
            pool.func("log", vec![x]),
        ] {
            assert_eq!(
                real_kind(f, &pool),
                RealKind::Unknown,
                "{}",
                pool.display(f)
            );
        }
        assert_eq!(real_kind(pool.imaginary_unit(), &pool), RealKind::NonReal);
    }

    /// The orthogonal polynomials and `polygamma` take a real *degree* and are
    /// complex for a non-integer one: `P_{1/2}(−2) = −0.143 + 1.329i`. They
    /// were listed as real, so `√(P_{1/2}(−2)⁴)` became `P_{1/2}(−2)²`.
    #[test]
    fn real_degree_special_functions_are_not_real() {
        let pool = ExprPool::new();
        let x = pool.symbol("x", Domain::Real);
        let n = pool.symbol("n", Domain::Real);
        let half = pool.rational(1, 2);
        for name in ["legendre_p", "chebyshev_t", "chebyshev_u", "polygamma"] {
            let f = pool.func(name, vec![n, x]);
            assert_eq!(real_kind(f, &pool), RealKind::Unknown, "{name}");
        }
        for name in ["gegenbauer_c", "jacobi_p"] {
            let f = pool.func(name, vec![n, half, x]);
            assert_eq!(real_kind(f, &pool), RealKind::Unknown, "{name}");
        }
        let p = pool.func("legendre_p", vec![half, pool.integer(-2_i32)]);
        let e = pool.func("sqrt", vec![pool.pow(p, pool.integer(4_i32))]);
        assert_eq!(crate::simplify::simplify(e, &pool).value, e);
        let t = pool.func("chebyshev_t", vec![n, x]);
        let le = pool.func("log", vec![pool.func("exp", vec![t])]);
        assert_ne!(crate::simplify::simplify(le, &pool).value, t);
    }

    /// Registry-real functions (the facts table of #632) still license the
    /// real-only rewrites: `√(f(x)⁴) = f(x)²` for `erfc`, `gamma`, `Si`, `J₀`,
    /// `ζ'`, and the parser's `sec` spelling; `log`, `lambert_w`, `sqrt`, `Ci`
    /// stay unrewritten.
    #[test]
    fn sqrt_of_fourth_power_uses_real_on_reals() {
        let pool = ExprPool::new();
        let x = pool.symbol("x", Domain::Real);
        for name in [
            "erf",
            "erfc",
            "gamma",
            "Si",
            "bessel_j0",
            "zeta_prime",
            "sec",
        ] {
            let u = pool.func(name, vec![x]);
            let e = pool.func("sqrt", vec![pool.pow(u, pool.integer(4_i32))]);
            assert_eq!(real_kind(u, &pool), RealKind::Real, "{name}");
            assert_eq!(
                crate::simplify::simplify(e, &pool).value,
                pool.pow(u, pool.integer(2_i32)),
                "{name}"
            );
        }
        for name in ["log", "lambert_w", "sqrt", "Ci"] {
            let u = pool.func(name, vec![x]);
            assert_eq!(real_kind(u, &pool), RealKind::Unknown, "{name}");
        }
    }

    /// The leading coefficient `w²` of `w²·x` is positive only for a real
    /// `w`: for a `NonZero` (possibly imaginary) or complex `w`, `w = i`
    /// gives `−∞`, so the limit declines instead of answering `+∞`.
    #[test]
    fn an_even_power_of_a_possibly_imaginary_coefficient_has_no_sign() {
        use crate::calculus::limits::{limit, LimitDirection};
        let pool = ExprPool::new();
        let x = pool.symbol("x", Domain::Real);
        let inf = pool.pos_infinity();
        for w in [
            pool.symbol("w", Domain::NonZero),
            pool.symbol("z", Domain::Complex),
        ] {
            let e = pool.mul(vec![pool.pow(w, pool.integer(2_i32)), x]);
            let r = limit(e, x, inf, LimitDirection::Bidirectional, &pool);
            assert!(r.map_or(true, |v| v != inf), "{}", pool.display(e));
        }
        let b = pool.symbol("b", Domain::Real);
        let e = pool.mul(vec![pool.pow(b, pool.integer(2_i32)), x]);
        let _ = limit(e, x, inf, LimitDirection::Bidirectional, &pool);
    }

    /// The per-function sign transfer: `log x` has the sign of `x − 1`,
    /// `erfc` is positive, a fractional power needs a non-negative base.
    #[test]
    fn function_signs() {
        let pool = ExprPool::new();
        let p = pool.symbol("p", Domain::Positive);
        let x = pool.symbol("x", Domain::Real);
        let log_1p = pool.func("log", vec![pool.add(vec![pool.integer(1_i32), p])]);
        assert_eq!(sign_set(log_1p, &pool, Effort::Probe), Some(SignSet::POS));
        assert_eq!(
            sign_set(pool.func("erfc", vec![x]), &pool, Effort::Probe),
            Some(SignSet::POS)
        );
        assert_eq!(
            real_kind(pool.pow(x, pool.rational(1, 2)), &pool),
            RealKind::Unknown
        );
        assert_eq!(
            sign_set(pool.pow(p, pool.rational(-1, 2)), &pool, Effort::Probe),
            Some(SignSet::POS)
        );
        // `0⁻¹` is undefined, not signed.
        assert_eq!(
            sign_set(
                pool.pow(pool.integer(0_i32), pool.integer(-1_i32)),
                &pool,
                Effort::Probe
            ),
            None
        );
    }
}
