//! A small sparse multivariate polynomial over ℚ, for the exact identities of
//! this module: Slater determinants of polynomial orbitals, the Vandermonde
//! cross-check, and `H(P·e^Q) = E·P·e^Q` reduced to a polynomial identity.
//!
//! [`crate::poly::MultiPoly`] is over ℤ; the harmonic-oscillator problems need
//! the rational coefficients (`e^{−x²/2}`) without clearing denominators by
//! hand, so the few operations needed live here. Exponent vectors have fixed
//! length `n` (the number of variables).

use std::collections::{BTreeMap, HashMap};

use rug::Rational;

use crate::kernel::{ExprData, ExprId, ExprPool};

/// Refuse to build polynomials with more terms than this (the caller then
/// reports "too large" rather than exhausting memory).
pub(crate) const MAX_TERMS: usize = 400_000;

/// Sparse polynomial in `n` variables with rational coefficients.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct QPoly {
    pub n: usize,
    pub terms: BTreeMap<Vec<u32>, Rational>,
}

impl QPoly {
    pub fn zero(n: usize) -> QPoly {
        QPoly {
            n,
            terms: BTreeMap::new(),
        }
    }

    pub fn constant(n: usize, c: Rational) -> QPoly {
        let mut p = QPoly::zero(n);
        if c != 0 {
            p.terms.insert(vec![0; n], c);
        }
        p
    }

    pub fn one(n: usize) -> QPoly {
        QPoly::constant(n, Rational::from(1))
    }

    pub fn var(n: usize, i: usize) -> QPoly {
        let mut e = vec![0; n];
        e[i] = 1;
        let mut p = QPoly::zero(n);
        p.terms.insert(e, Rational::from(1));
        p
    }

    pub fn is_zero(&self) -> bool {
        self.terms.is_empty()
    }

    pub fn len(&self) -> usize {
        self.terms.len()
    }

    pub fn add_assign(&mut self, o: &QPoly) {
        for (e, c) in &o.terms {
            add_term(&mut self.terms, e.clone(), c.clone());
        }
    }

    pub fn sub(&self, o: &QPoly) -> QPoly {
        let mut out = self.clone();
        for (e, c) in &o.terms {
            add_term(&mut out.terms, e.clone(), Rational::from(-c));
        }
        out
    }

    pub fn neg(&self) -> QPoly {
        let mut out = self.clone();
        for c in out.terms.values_mut() {
            *c = Rational::from(-&*c);
        }
        out
    }

    pub fn scale(&self, k: &Rational) -> QPoly {
        if *k == 0 {
            return QPoly::zero(self.n);
        }
        let mut out = self.clone();
        for c in out.terms.values_mut() {
            *c *= k;
        }
        out
    }

    /// Product, or `None` when it would exceed [`MAX_TERMS`].
    pub fn mul(&self, o: &QPoly) -> Option<QPoly> {
        if self.terms.len().saturating_mul(o.terms.len()) > 50 * MAX_TERMS {
            return None;
        }
        let mut acc: HashMap<Vec<u32>, Rational> = HashMap::new();
        for (e1, c1) in &self.terms {
            for (e2, c2) in &o.terms {
                let e: Vec<u32> = e1.iter().zip(e2).map(|(a, b)| a + b).collect();
                let c = Rational::from(c1 * c2);
                *acc.entry(e).or_default() += c;
            }
        }
        let terms: BTreeMap<Vec<u32>, Rational> =
            acc.into_iter().filter(|(_, c)| *c != 0).collect();
        if terms.len() > MAX_TERMS {
            return None;
        }
        Some(QPoly { n: self.n, terms })
    }

    pub fn pow(&self, k: u32) -> Option<QPoly> {
        let mut out = QPoly::one(self.n);
        for _ in 0..k {
            out = out.mul(self)?;
        }
        Some(out)
    }

    /// `∂/∂x_i`.
    pub fn diff(&self, i: usize) -> QPoly {
        let mut out = QPoly::zero(self.n);
        for (e, c) in &self.terms {
            if e[i] > 0 {
                let mut e2 = e.clone();
                let k = e2[i];
                e2[i] -= 1;
                add_term(&mut out.terms, e2, Rational::from(c * k));
            }
        }
        out
    }

    /// Exact value at a rational point.
    pub fn eval(&self, point: &[Rational]) -> Rational {
        let mut acc = Rational::new();
        for (e, c) in &self.terms {
            let mut t = c.clone();
            for (i, &k) in e.iter().enumerate() {
                if k > 0 {
                    t *= rug::ops::Pow::pow(point[i].clone(), k);
                }
            }
            acc += t;
        }
        acc
    }

    /// Total degree in the variables listed in `which` (all when empty).
    pub fn degree_in(&self, which: &[usize]) -> Option<u32> {
        self.terms
            .keys()
            .map(|e| which.iter().map(|&i| e[i]).sum::<u32>())
            .max()
    }

    /// Coefficient of the monomial `e`.
    pub fn coeff(&self, e: &[u32]) -> Rational {
        self.terms.get(e).cloned().unwrap_or_default()
    }

    /// As an expression in `vars` (which must have length `n`).
    pub fn to_expr(&self, vars: &[ExprId], pool: &ExprPool) -> ExprId {
        let mut terms = Vec::with_capacity(self.terms.len());
        for (e, c) in &self.terms {
            let mut factors = Vec::with_capacity(e.len() + 1);
            if *c != 1 {
                factors.push(rational_expr(c, pool));
            }
            for (i, &k) in e.iter().enumerate() {
                match k {
                    0 => {}
                    1 => factors.push(vars[i]),
                    _ => factors.push(pool.pow(vars[i], pool.integer(k))),
                }
            }
            terms.push(match factors.len() {
                0 => pool.integer(1),
                1 => factors[0],
                _ => pool.mul(factors),
            });
        }
        match terms.len() {
            0 => pool.integer(0),
            1 => terms[0],
            _ => pool.add(terms),
        }
    }

    /// Convert an expression that is a polynomial in `vars` with rational
    /// coefficients; `None` for anything else (a symbol outside `vars`, a
    /// function, a negative or symbolic exponent, a float) or when too large.
    pub fn from_expr(expr: ExprId, vars: &[ExprId], pool: &ExprPool) -> Option<QPoly> {
        let index: HashMap<ExprId, usize> = vars.iter().enumerate().map(|(i, &v)| (v, i)).collect();
        let mut memo = HashMap::new();
        from_expr_rec(expr, &index, vars.len(), pool, &mut memo)
    }
}

fn add_term(terms: &mut BTreeMap<Vec<u32>, Rational>, e: Vec<u32>, c: Rational) {
    if c == 0 {
        return;
    }
    match terms.get_mut(&e) {
        Some(v) => {
            *v += c;
            if *v == 0 {
                terms.remove(&e);
            }
        }
        None => {
            terms.insert(e, c);
        }
    }
}

pub(crate) fn rational_expr(c: &Rational, pool: &ExprPool) -> ExprId {
    if *c.denom() == 1 {
        pool.integer(c.numer().clone())
    } else {
        pool.rational(c.numer().clone(), c.denom().clone())
    }
}

fn from_expr_rec(
    e: ExprId,
    index: &HashMap<ExprId, usize>,
    n: usize,
    pool: &ExprPool,
    memo: &mut HashMap<ExprId, Option<QPoly>>,
) -> Option<QPoly> {
    if let Some(r) = memo.get(&e) {
        return r.clone();
    }
    let data = pool.get(e);
    let r = match data {
        ExprData::Integer(k) => Some(QPoly::constant(n, Rational::from(&k.0))),
        ExprData::Rational(q) => Some(QPoly::constant(n, q.0.clone())),
        ExprData::Symbol { .. } => index.get(&e).map(|&i| QPoly::var(n, i)),
        ExprData::Add(args) => {
            let mut acc = QPoly::zero(n);
            let mut ok = true;
            for a in args {
                match from_expr_rec(a, index, n, pool, memo) {
                    Some(p) => acc.add_assign(&p),
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
            ok.then_some(acc)
        }
        ExprData::Mul(args) => {
            let mut acc = Some(QPoly::one(n));
            for a in args {
                acc = match (acc, from_expr_rec(a, index, n, pool, memo)) {
                    (Some(x), Some(p)) => x.mul(&p),
                    _ => None,
                };
                if acc.is_none() {
                    break;
                }
            }
            acc
        }
        ExprData::Pow { base, exp } => {
            // A rational constant to any integer power is a constant (`2^-1`).
            let base_q = pool.with(base, |d| match d {
                ExprData::Integer(k) => Some(Rational::from(&k.0)),
                ExprData::Rational(q) => Some(q.0.clone()),
                _ => None,
            });
            let ki = pool.with(exp, |d| match d {
                ExprData::Integer(k) => k.0.to_i32(),
                _ => None,
            });
            if let (Some(b), Some(k)) = (base_q, ki) {
                if b != 0 && k.unsigned_abs() <= 64 {
                    let r = QPoly::constant(n, rug::ops::Pow::pow(b, k));
                    memo.insert(e, Some(r.clone()));
                    return Some(r);
                }
            }
            let k = pool.with(exp, |d| match d {
                ExprData::Integer(k) => k.0.to_u32(),
                _ => None,
            });
            match k {
                Some(k) if k <= 64 => {
                    from_expr_rec(base, index, n, pool, memo).and_then(|b| b.pow(k))
                }
                _ => None,
            }
        }
        _ => None,
    };
    memo.insert(e, r.clone());
    r
}

/// Determinant of a square matrix of polynomials, by Laplace expansion along
/// the columns with the row subsets memoised (`O(n·2ⁿ)` products). `None`
/// when an intermediate exceeds [`MAX_TERMS`] or `n > 20`.
pub(crate) fn poly_det(m: &[Vec<QPoly>], nvars: usize) -> Option<QPoly> {
    let n = m.len();
    if n == 0 {
        return Some(QPoly::one(nvars));
    }
    if n > 20 {
        return None;
    }
    let mut memo: HashMap<u32, QPoly> = HashMap::new();
    det_rec(m, (1u32 << n) - 1, 0, nvars, &mut memo)
}

fn det_rec(
    m: &[Vec<QPoly>],
    rows: u32,
    col: usize,
    nvars: usize,
    memo: &mut HashMap<u32, QPoly>,
) -> Option<QPoly> {
    let n = m.len();
    if col == n {
        return Some(QPoly::one(nvars));
    }
    if let Some(p) = memo.get(&rows) {
        return Some(p.clone());
    }
    let mut acc = QPoly::zero(nvars);
    let mut pos = 0usize;
    for r in 0..n {
        if rows & (1 << r) == 0 {
            continue;
        }
        let entry = &m[r][col];
        if !entry.is_zero() {
            let minor = det_rec(m, rows & !(1 << r), col + 1, nvars, memo)?;
            let t = entry.mul(&minor)?;
            if pos % 2 == 0 {
                acc.add_assign(&t);
            } else {
                acc = acc.sub(&t);
            }
        }
        pos += 1;
    }
    if acc.len() > MAX_TERMS {
        return None;
    }
    memo.insert(rows, acc.clone());
    Some(acc)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q(n: i64) -> Rational {
        use rug::Integer;
        Rational::from(Integer::from(n))
    }
    use crate::kernel::Domain;

    #[test]
    fn roundtrip_and_det() {
        let pool = ExprPool::new();
        let x = pool.symbol("x", Domain::Real);
        let y = pool.symbol("y", Domain::Real);
        let e = pool.add(vec![
            pool.pow(x, pool.integer(2)),
            pool.mul(vec![pool.rational(1, 2), y]),
        ]);
        let p = QPoly::from_expr(e, &[x, y], &pool).unwrap();
        assert_eq!(p.len(), 2);
        let back = QPoly::from_expr(p.to_expr(&[x, y], &pool), &[x, y], &pool).unwrap();
        assert_eq!(p, back);
        // det [[x, y], [1, 1]] = x - y
        let m = vec![
            vec![QPoly::var(2, 0), QPoly::var(2, 1)],
            vec![QPoly::one(2), QPoly::one(2)],
        ];
        let d = poly_det(&m, 2).unwrap();
        assert_eq!(d, QPoly::var(2, 0).sub(&QPoly::var(2, 1)));
        assert_eq!(p.diff(0), QPoly::var(2, 0).scale(&q(2)));
    }
}
