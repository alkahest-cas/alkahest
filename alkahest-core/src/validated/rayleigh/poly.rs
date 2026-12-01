//! Exact arithmetic for the closed-form tier: sparse Laurent polynomials over
//! `Q`, rational functions, and a parser from [`ExprId`] to sums of
//! `coefficient × exp(polynomial)` terms.
//!
//! Everything here is exact (`rug::Rational`); nothing is rounded.

use crate::kernel::{ExprData, ExprId, ExprPool};
use rug::Rational;
use std::collections::BTreeMap;

/// An exponent vector; negative entries make the polynomial a Laurent
/// polynomial.
pub(crate) type Mono = Vec<i32>;

/// A sparse Laurent polynomial in `n` variables with rational coefficients.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Poly {
    pub n: usize,
    pub terms: BTreeMap<Mono, Rational>,
}

impl Poly {
    pub fn zero(n: usize) -> Self {
        Poly {
            n,
            terms: BTreeMap::new(),
        }
    }

    pub fn constant(n: usize, q: Rational) -> Self {
        let mut p = Poly::zero(n);
        p.add_term(vec![0; n], q);
        p
    }

    pub fn one(n: usize) -> Self {
        Poly::constant(n, Rational::from(1))
    }

    pub fn var(n: usize, i: usize) -> Self {
        let mut m = vec![0; n];
        m[i] = 1;
        Poly::monomial(m, Rational::from(1))
    }

    pub fn monomial(m: Mono, q: Rational) -> Self {
        let mut p = Poly::zero(m.len());
        p.add_term(m, q);
        p
    }

    pub fn add_term(&mut self, m: Mono, q: Rational) {
        if q == 0 {
            return;
        }
        match self.terms.get_mut(&m) {
            Some(c) => {
                *c += q;
                if *c == 0 {
                    self.terms.remove(&m);
                }
            }
            None => {
                self.terms.insert(m, q);
            }
        }
    }

    pub fn is_zero(&self) -> bool {
        self.terms.is_empty()
    }

    /// `Some(c)` if the polynomial is the constant `c` (including `0`).
    pub fn as_constant(&self) -> Option<Rational> {
        if self.terms.is_empty() {
            return Some(Rational::new());
        }
        if self.terms.len() == 1 {
            let (m, c) = self.terms.iter().next().unwrap();
            if m.iter().all(|&e| e == 0) {
                return Some(c.clone());
            }
        }
        None
    }

    /// `Some((m, c))` if the polynomial is the single term `c·x^m`.
    pub fn as_monomial(&self) -> Option<(Mono, Rational)> {
        if self.terms.len() == 1 {
            let (m, c) = self.terms.iter().next().unwrap();
            return Some((m.clone(), c.clone()));
        }
        None
    }

    /// No negative exponent anywhere.
    pub fn is_polynomial(&self) -> bool {
        self.terms.keys().all(|m| m.iter().all(|&e| e >= 0))
    }

    /// Largest total degree (0 for the zero polynomial).
    pub fn total_degree(&self) -> i32 {
        self.terms
            .keys()
            .map(|m| m.iter().sum::<i32>())
            .max()
            .unwrap_or(0)
    }

    pub fn add(&self, o: &Poly) -> Poly {
        let mut r = self.clone();
        for (m, c) in &o.terms {
            r.add_term(m.clone(), c.clone());
        }
        r
    }

    pub fn sub(&self, o: &Poly) -> Poly {
        let mut r = self.clone();
        for (m, c) in &o.terms {
            r.add_term(m.clone(), -c.clone());
        }
        r
    }

    pub fn scale(&self, q: &Rational) -> Poly {
        if *q == 0 {
            return Poly::zero(self.n);
        }
        Poly {
            n: self.n,
            terms: self
                .terms
                .iter()
                .map(|(m, c)| (m.clone(), Rational::from(c * q)))
                .collect(),
        }
    }

    pub fn mul(&self, o: &Poly) -> Poly {
        let mut r = Poly::zero(self.n);
        for (m1, c1) in &self.terms {
            for (m2, c2) in &o.terms {
                let m: Mono = m1.iter().zip(m2).map(|(a, b)| a + b).collect();
                r.add_term(m, Rational::from(c1 * c2));
            }
        }
        r
    }

    /// Multiply by the monomial `c·x^m`.
    pub fn mul_mono(&self, m: &[i32], c: &Rational) -> Poly {
        let mut r = Poly::zero(self.n);
        for (m1, c1) in &self.terms {
            let mm: Mono = m1.iter().zip(m).map(|(a, b)| a + b).collect();
            r.add_term(mm, Rational::from(c1 * c));
        }
        r
    }

    pub fn powi(&self, k: u32) -> Poly {
        let mut r = Poly::one(self.n);
        for _ in 0..k {
            r = r.mul(self);
        }
        r
    }

    /// `∂/∂x_i` (Laurent exponents allowed).
    pub fn deriv(&self, i: usize) -> Poly {
        let mut r = Poly::zero(self.n);
        for (m, c) in &self.terms {
            if m[i] != 0 {
                let mut mm = m.clone();
                let k = mm[i];
                mm[i] -= 1;
                r.add_term(mm, Rational::from(c * k));
            }
        }
        r
    }

    /// Substitute `x_i := q` (requires no negative power of `x_i`).
    pub fn subst(&self, i: usize, q: &Rational) -> Option<Poly> {
        let mut r = Poly::zero(self.n);
        for (m, c) in &self.terms {
            if m[i] < 0 {
                return None;
            }
            let mut mm = m.clone();
            let k = mm[i];
            mm[i] = 0;
            let v = rpow(q, k as u32);
            r.add_term(mm, Rational::from(c * &v));
        }
        Some(r)
    }

    /// Exact quotient `self / d` when `d` divides `self` in `Q[x]`; `None`
    /// otherwise. Both must be genuine polynomials.
    ///
    /// Lexicographic leading-term division: if `d | self` then the leading
    /// term of `d` divides the leading term of every intermediate remainder,
    /// so the loop never stops early on a divisible input, and the leading
    /// term strictly decreases, so it terminates.
    pub fn exact_div(&self, d: &Poly) -> Option<Poly> {
        if d.is_zero() || !self.is_polynomial() || !d.is_polynomial() {
            return None;
        }
        if let Some(c) = d.as_constant() {
            return Some(self.scale(&Rational::from(c.recip_ref())));
        }
        let (lm_d, lc_d) = d
            .terms
            .iter()
            .next_back()
            .map(|(m, c)| (m.clone(), c.clone()))?;
        let mut r = self.clone();
        let mut q = Poly::zero(self.n);
        let mut guard = 0usize;
        while let Some((lm_r, lc_r)) = r
            .terms
            .iter()
            .next_back()
            .map(|(m, c)| (m.clone(), c.clone()))
        {
            guard += 1;
            if guard > 1_000_000 {
                return None;
            }
            if lm_r.iter().zip(&lm_d).any(|(a, b)| a < b) {
                return None;
            }
            let tm: Mono = lm_r.iter().zip(&lm_d).map(|(a, b)| a - b).collect();
            let tc = Rational::from(&lc_r / &lc_d);
            q.add_term(tm.clone(), tc.clone());
            r = r.sub(&d.mul_mono(&tm, &tc));
        }
        Some(q)
    }
}

/// `q^k` for a non-negative integer `k`.
pub(crate) fn rpow(q: &Rational, k: u32) -> Rational {
    let mut r = Rational::from(1);
    for _ in 0..k {
        r *= q;
    }
    r
}

/// A rational function `num / den`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct RatFn {
    pub num: Poly,
    pub den: Poly,
}

impl RatFn {
    pub fn from_poly(p: Poly) -> Self {
        let n = p.n;
        RatFn {
            num: p,
            den: Poly::one(n),
        }
    }

    pub fn add(&self, o: &RatFn) -> RatFn {
        if self.den == o.den {
            return RatFn {
                num: self.num.add(&o.num),
                den: self.den.clone(),
            };
        }
        RatFn {
            num: self.num.mul(&o.den).add(&o.num.mul(&self.den)),
            den: self.den.mul(&o.den),
        }
    }

    pub fn mul(&self, o: &RatFn) -> RatFn {
        RatFn {
            num: self.num.mul(&o.num),
            den: self.den.mul(&o.den),
        }
    }

    pub fn inv(&self) -> Option<RatFn> {
        if self.num.is_zero() {
            return None;
        }
        Some(RatFn {
            num: self.den.clone(),
            den: self.num.clone(),
        })
    }

    pub fn powi(&self, k: i64) -> Option<RatFn> {
        let base = if k < 0 { self.inv()? } else { self.clone() };
        let k = k.unsigned_abs();
        if k > 64 {
            return None;
        }
        Some(RatFn {
            num: base.num.powi(k as u32),
            den: base.den.powi(k as u32),
        })
    }

    /// The function as a Laurent polynomial, when the denominator is a
    /// monomial or divides the numerator exactly.
    pub fn to_laurent(&self) -> Option<Poly> {
        if let Some((m, c)) = self.den.as_monomial() {
            let inv: Mono = m.iter().map(|e| -e).collect();
            return Some(self.num.mul_mono(&inv, &Rational::from(c.recip_ref())));
        }
        self.num.exact_div(&self.den)
    }

    /// The function as a genuine polynomial (no negative powers), if it is
    /// one.
    pub fn to_poly(&self) -> Option<Poly> {
        let p = self.to_laurent()?;
        if p.is_polynomial() {
            Some(p)
        } else {
            None
        }
    }
}

/// `Σ_k c_k(x) · exp(L_k(x))`, keyed by the exponent polynomial `L_k`.
#[derive(Clone, Debug)]
pub(crate) struct ExpPoly {
    pub n: usize,
    pub terms: BTreeMap<Poly, RatFn>,
}

impl ExpPoly {
    fn single(l: Poly, c: RatFn) -> Self {
        let n = l.n;
        let mut terms = BTreeMap::new();
        terms.insert(l, c);
        ExpPoly { n, terms }
    }

    fn add(&self, o: &ExpPoly) -> ExpPoly {
        let mut r = self.clone();
        for (l, c) in &o.terms {
            let v = match r.terms.get(l) {
                Some(e) => e.add(c),
                None => c.clone(),
            };
            r.terms.insert(l.clone(), v);
        }
        r
    }

    fn mul(&self, o: &ExpPoly) -> ExpPoly {
        let mut r = ExpPoly {
            n: self.n,
            terms: BTreeMap::new(),
        };
        for (l1, c1) in &self.terms {
            for (l2, c2) in &o.terms {
                r = r.add(&ExpPoly::single(l1.add(l2), c1.mul(c2)));
            }
        }
        r
    }

    /// Drop terms whose coefficient is identically zero.
    pub fn prune(mut self) -> Self {
        self.terms.retain(|_, c| !c.num.is_zero());
        self
    }
}

/// Read an exact rational constant out of a numeric leaf.
pub(crate) fn leaf_rational(data: &ExprData) -> Option<Rational> {
    match data {
        ExprData::Integer(n) => Some(Rational::from(&n.0)),
        ExprData::Rational(r) => Some(r.0.clone()),
        ExprData::Float(f) => f.inner.to_rational(),
        _ => None,
    }
}

/// Parses expressions in a fixed list of variables.
pub(crate) struct Parser<'a> {
    pub pool: &'a ExprPool,
    pub vars: &'a [ExprId],
}

impl<'a> Parser<'a> {
    fn n(&self) -> usize {
        self.vars.len()
    }

    fn name(&self, e: ExprId) -> String {
        format!("{}", self.pool.display(e))
    }

    /// Parse a rational function of the variables with rational coefficients.
    pub fn ratfn(&self, e: ExprId) -> Result<RatFn, String> {
        let n = self.n();
        let data = self.pool.get(e);
        if let Some(q) = leaf_rational(&data) {
            return Ok(RatFn::from_poly(Poly::constant(n, q)));
        }
        match data {
            ExprData::Symbol { name, .. } => match self.vars.iter().position(|&v| v == e) {
                Some(i) => Ok(RatFn::from_poly(Poly::var(n, i))),
                None => Err(format!(
                    "free symbol `{name}` is not a coordinate; substitute a numeric value for it"
                )),
            },
            ExprData::Add(args) => {
                let mut acc = RatFn::from_poly(Poly::zero(n));
                for a in args {
                    acc = acc.add(&self.ratfn(a)?);
                }
                Ok(acc)
            }
            ExprData::Mul(args) => {
                let mut acc = RatFn::from_poly(Poly::one(n));
                for a in args {
                    acc = acc.mul(&self.ratfn(a)?);
                }
                Ok(acc)
            }
            ExprData::Pow { base, exp } => {
                let k = self.integer_exponent(exp)?;
                self.ratfn(base)?
                    .powi(k)
                    .ok_or_else(|| format!("cannot invert zero in `{}`", self.name(e)))
            }
            _ => Err(format!(
                "`{}` is not a rational function of the coordinates",
                self.name(e)
            )),
        }
    }

    fn integer_exponent(&self, exp: ExprId) -> Result<i64, String> {
        match leaf_rational(&self.pool.get(exp)) {
            Some(q) if q.denom() == &1 => q
                .numer()
                .to_i64()
                .filter(|k| k.abs() <= 64)
                .ok_or_else(|| "exponent too large".to_string()),
            _ => Err(format!(
                "non-integer power `{}` is outside the closed-form family",
                self.name(exp)
            )),
        }
    }

    /// Parse `Σ c_k(x) exp(L_k(x))` with rational-function `c_k` and
    /// polynomial `L_k`.
    pub fn exppoly(&self, e: ExprId) -> Result<ExpPoly, String> {
        let n = self.n();
        match self.pool.get(e) {
            ExprData::Add(args) => {
                let mut acc = ExpPoly {
                    n,
                    terms: BTreeMap::new(),
                };
                for a in args {
                    acc = acc.add(&self.exppoly(a)?);
                }
                Ok(acc.prune())
            }
            ExprData::Mul(args) => {
                let mut acc = ExpPoly::single(Poly::zero(n), RatFn::from_poly(Poly::one(n)));
                for a in args {
                    acc = acc.mul(&self.exppoly(a)?);
                }
                Ok(acc.prune())
            }
            ExprData::Pow { base, exp } => {
                let k = self.integer_exponent(exp)?;
                let b = self.exppoly(base)?;
                if k >= 0 {
                    let mut acc = ExpPoly::single(Poly::zero(n), RatFn::from_poly(Poly::one(n)));
                    for _ in 0..k {
                        acc = acc.mul(&b);
                    }
                    Ok(acc.prune())
                } else if b.terms.len() == 1 {
                    let (l, c) = b.terms.iter().next().unwrap();
                    let ci = c
                        .powi(k)
                        .ok_or_else(|| format!("cannot invert zero in `{}`", self.name(e)))?;
                    Ok(ExpPoly::single(l.scale(&Rational::from(k)), ci))
                } else {
                    Err(format!(
                        "negative power of a sum of exponential terms `{}` is outside the closed-form family",
                        self.name(base)
                    ))
                }
            }
            ExprData::Func { name, args } if name == "exp" && args.len() == 1 => {
                let l = self.ratfn(args[0])?;
                let lp = l.to_poly().ok_or_else(|| {
                    format!(
                        "exponent `{}` is not a polynomial in the coordinates",
                        self.name(args[0])
                    )
                })?;
                Ok(ExpPoly::single(lp, RatFn::from_poly(Poly::one(n))))
            }
            _ => Ok(ExpPoly::single(Poly::zero(n), self.ratfn(e)?)),
        }
    }
}
