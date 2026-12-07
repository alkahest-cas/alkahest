//! Exact closed-form values: finite `Q`-linear combinations of a few
//! transcendental basis constants, evaluated rigorously in Arb.

use crate::ball::ArbBall;
use crate::validated::pi_ball;
use rug::Rational;
use std::collections::BTreeMap;
use std::fmt::Write as _;

/// A basis constant.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Basis {
    /// `1`.
    One,
    /// `√(π / c)`.
    SqrtPiOver(Rational),
    /// `ln 2`.
    Ln2,
    /// `π²`.
    PiSq,
    /// `ln q` for a positive rational `q ≠ 1, 2` (`ln 2` is [`Basis::Ln2`]).
    Ln(Rational),
    /// The dilogarithm `Li₂(z)` for a rational `|z| < 1`, `z ≠ 0`.
    Li2(Rational),
    /// `e^κ/√det · 2√(p/π) · F_k(T)`: a Gaussian against a Coulomb `1/|u|`,
    /// with the Boys function `F_k(T) = ∫₀¹ s^{2k} e^{−T s²} ds` (the common
    /// `π^{n/2}` factored out as for [`Basis::Gauss`]).
    Boys {
        kappa: Rational,
        det: Rational,
        p: Rational,
        k: u32,
        t: Rational,
    },
    /// `e^κ / √det` — a Gaussian normalisation with the common `π^{n/2}`
    /// factored out.
    Gauss { kappa: Rational, det: Rational },
}

/// `Σ q_b · b` over basis constants `b`.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Closed(pub BTreeMap<Basis, Rational>);

impl Closed {
    pub fn zero() -> Self {
        Closed(BTreeMap::new())
    }

    pub fn add_term(&mut self, b: Basis, q: Rational) {
        if q == 0 {
            return;
        }
        let remove = {
            let e = self.0.entry(b.clone()).or_default();
            *e += q;
            *e == 0
        };
        if remove {
            self.0.remove(&b);
        }
    }

    pub fn add(&self, o: &Closed) -> Closed {
        let mut r = self.clone();
        for (b, q) in &o.0 {
            r.add_term(b.clone(), q.clone());
        }
        r
    }

    pub fn scale(&self, q: &Rational) -> Closed {
        let mut r = Closed::zero();
        for (b, c) in &self.0 {
            r.add_term(b.clone(), Rational::from(c * q));
        }
        r
    }

    /// Add `q · ln(x)` for a positive rational `x`, normalising `ln 1 = 0`
    /// and `ln 2` to [`Basis::Ln2`].
    pub fn add_ln(&mut self, x: &Rational, q: Rational) {
        debug_assert!(*x > 0);
        if *x == 1 {
            return;
        }
        if *x == 2 {
            self.add_term(Basis::Ln2, q);
        } else {
            self.add_term(Basis::Ln(x.clone()), q);
        }
    }

    /// Add `q · Li₂(z)` for a rational `|z| ≤ 1`, normalising `Li₂(0) = 0`,
    /// `Li₂(1) = π²/6` and `Li₂(−1) = −π²/12`.
    pub fn add_li2(&mut self, z: &Rational, q: Rational) {
        if *z == 0 {
            return;
        }
        if *z == 1 {
            self.add_term(Basis::PiSq, q / 6u32);
        } else if *z == -1 {
            self.add_term(Basis::PiSq, -q / 12u32);
        } else {
            debug_assert!(Rational::from(z.abs_ref()) < 1);
            self.add_term(Basis::Li2(z.clone()), q);
        }
    }

    pub fn is_zero(&self) -> bool {
        self.0.is_empty()
    }

    /// `self / o` as an exact rational when the two are proportional.
    pub fn exact_ratio(&self, o: &Closed) -> Option<Rational> {
        if o.is_zero() {
            return None;
        }
        if self.is_zero() {
            return Some(Rational::new());
        }
        if self.0.len() != o.0.len() {
            return None;
        }
        let mut ratio: Option<Rational> = None;
        for (b, q) in &self.0 {
            let d = o.0.get(b)?;
            let r = Rational::from(q / d);
            match &ratio {
                None => ratio = Some(r),
                Some(r0) if *r0 == r => {}
                Some(_) => return None,
            }
        }
        ratio
    }

    /// Rigorous enclosure at `prec` bits.
    pub fn eval(&self, prec: u32) -> Option<ArbBall> {
        let mut acc = ArbBall::from_f64(0.0, prec);
        for (b, q) in &self.0 {
            let qb = ArbBall::from_rational(q, prec);
            let bv = match b {
                Basis::One => ArbBall::from_f64(1.0, prec),
                Basis::SqrtPiOver(c) => {
                    (pi_ball(prec) / ArbBall::from_rational(c, prec))?.sqrt()?
                }
                Basis::Ln2 => ArbBall::from_f64(2.0, prec).log()?,
                Basis::PiSq => {
                    let p = pi_ball(prec);
                    p.clone() * p
                }
                Basis::Gauss { kappa, det } => {
                    (ArbBall::from_rational(kappa, prec).exp()
                        / ArbBall::from_rational(det, prec).sqrt()?)?
                }
                Basis::Ln(x) => ArbBall::from_rational(x, prec).log()?,
                Basis::Boys {
                    kappa,
                    det,
                    p,
                    k,
                    t,
                } => {
                    let g = (ArbBall::from_rational(kappa, prec).exp()
                        / ArbBall::from_rational(det, prec).sqrt()?)?;
                    let c = (ArbBall::from_rational(p, prec) / pi_ball(prec))?.sqrt()?
                        * ArbBall::from_f64(2.0, prec);
                    g * c * boys_ball(*k, t, prec)?
                }
                Basis::Li2(z) => {
                    if Rational::from(z.abs_ref()) >= 1 {
                        return None;
                    }
                    ArbBall::from_rational(z, prec).dilog()?
                }
            };
            acc = acc + qb * bv;
        }
        Some(acc)
    }

    /// Human-readable closed form.
    pub fn display(&self) -> String {
        if self.0.is_empty() {
            return "0".into();
        }
        let mut s = String::new();
        for (i, (b, q)) in self.0.iter().enumerate() {
            if i > 0 {
                s.push_str(" + ");
            }
            let _ = match b {
                Basis::One => write!(s, "{q}"),
                Basis::SqrtPiOver(c) => write!(s, "({q})·√(π/({c}))"),
                Basis::Ln2 => write!(s, "({q})·ln2"),
                Basis::PiSq => write!(s, "({q})·π²"),
                Basis::Ln(x) => write!(s, "({q})·ln({x})"),
                Basis::Li2(z) => write!(s, "({q})·Li2({z})"),
                Basis::Boys {
                    kappa,
                    det,
                    p,
                    k,
                    t,
                } => write!(s, "({q})·e^({kappa})/√({det})·2√(({p})/π)·F_{k}({t})"),
                Basis::Gauss { kappa, det } => {
                    if *kappa == 0 && *det == 1 {
                        write!(s, "{q}")
                    } else if *kappa == 0 {
                        write!(s, "({q})/√({det})")
                    } else {
                        write!(s, "({q})·e^({kappa})/√({det})")
                    }
                }
            };
        }
        s
    }
}

/// Rigorous enclosure of the Boys function
/// `F_k(T) = ∫₀¹ s^{2k} e^{−T s²} ds = γ(k + ½, T) / (2 T^{k+½})` for a
/// rational `T ≥ 0`, from the confluent series of the lower incomplete
/// gamma function
///
/// ```text
/// F_k(T) = e^{−T} Σ_{i≥0} (2T)^i / ((2k+1)(2k+3)…(2k+2i+1)),
/// ```
///
/// whose terms are positive with ratios `r_i = 2T/(2k+2i+3)` decreasing in
/// `i`: once `r_i ≤ ½` the tail after term `i` is at most
/// `term_i · r_i/(1 − r_i) ≤ term_i`, which is added as `[0, term_i]`.
/// `None` for `T < 0` or `T ≥ 10⁵`.
pub(crate) fn boys_ball(k: u32, t: &Rational, prec: u32) -> Option<ArbBall> {
    use crate::validated::{from_bounds, lb, ub};
    if *t < 0 {
        return None;
    }
    let first = Rational::from((1, 2 * k + 1));
    if *t == 0 {
        return Some(ArbBall::from_rational(&first, prec));
    }
    let tf = t.to_f64();
    if !(tf < 1.0e5) {
        return None;
    }
    // the partial sums grow like e^T: carry enough extra bits
    let work = prec + 64 + (tf * std::f64::consts::LOG2_E) as u32;
    let two_t_q = Rational::from(t * 2u32);
    let two_t = ArbBall::from_rational(&two_t_q, work);
    let mut term = ArbBall::from_rational(&first, work);
    let mut sum = term.clone();
    let mut eps_rel = rug::Float::with_val(work, 1);
    eps_rel >>= prec + 16;
    let half = Rational::from((1, 2));
    for i in 0u32..1_000_000 {
        let den = Rational::from(2 * k + 2 * i + 3);
        let ratio = Rational::from(&two_t_q / &den);
        term = (term * two_t.clone() / ArbBall::from_rational(&den, work))?;
        sum = sum + term.clone();
        if ratio <= half {
            let tail_hi = ub(&term);
            let thresh = rug::Float::with_val(work, lb(&sum).abs()) * &eps_rel;
            if tail_hi < thresh {
                let tail = from_bounds(&rug::Float::new(work), &tail_hi, work);
                let et = ArbBall::from_rational(&Rational::from(-t), work).exp();
                let v = (sum + tail) * et;
                return Some(from_bounds(&lb(&v), &ub(&v), prec));
            }
        }
    }
    None
}
