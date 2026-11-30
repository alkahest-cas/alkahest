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
