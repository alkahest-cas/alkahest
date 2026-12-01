//! Exact tier, Cartesian coordinates: polynomial × Gaussian trials on `Rⁿ`
//! (Isserlis moments) and polynomial trials on a Dirichlet box.

#![allow(clippy::needless_range_loop)]

use super::closed::{Basis, Closed};
use super::poly::{Parser, Poly, RatFn};
use super::{EnergyBoundError, ExactParts, Result};
use crate::kernel::{ExprId, ExprPool};
use rug::Rational;
use std::collections::HashMap;

fn nif(what: impl Into<String>) -> EnergyBoundError {
    EnergyBoundError::NotInFamily { what: what.into() }
}

/// One term `P(x) e^{L(x)}` of the trial.
pub(crate) struct Term {
    pub p: Poly,
    pub l: Poly,
}

/// Parse `ψ = Σ P_k e^{L_k}` with polynomial `P_k` and `deg L_k ≤ max_deg`.
pub(crate) fn parse_terms(
    pool: &ExprPool,
    psi: ExprId,
    vars: &[ExprId],
    max_deg: i32,
) -> Result<Vec<Term>> {
    let parser = Parser { pool, vars };
    let ep = parser.exppoly(psi).map_err(nif)?;
    let mut out = Vec::new();
    for (l, c) in ep.terms {
        let p = c.to_poly().ok_or_else(|| {
            nif("a prefactor of the trial is not a polynomial in the coordinates")
        })?;
        if l.total_degree() > max_deg {
            return Err(nif(format!(
                "an exponent of the trial has degree {} > {max_deg}",
                l.total_degree()
            )));
        }
        out.push(Term { p, l });
    }
    if out.is_empty() {
        return Err(EnergyBoundError::InvalidProblem {
            what: "the trial function is identically zero".into(),
        });
    }
    Ok(out)
}

// ── dense rational linear algebra ─────────────────────────────────────────

type Mat = Vec<Vec<Rational>>;

/// `L = −xᵀAx + bᵀx + c₀` → `(A, b, c₀)`.
fn quad_parts(l: &Poly) -> (Mat, Vec<Rational>, Rational) {
    let n = l.n;
    let mut a = vec![vec![Rational::new(); n]; n];
    let mut b = vec![Rational::new(); n];
    let mut c0 = Rational::new();
    for (m, c) in &l.terms {
        let deg: i32 = m.iter().sum();
        match deg {
            0 => c0 = c.clone(),
            1 => {
                let i = m.iter().position(|&e| e == 1).unwrap();
                b[i] = c.clone();
            }
            _ => {
                if let Some(i) = m.iter().position(|&e| e == 2) {
                    a[i][i] = -c.clone();
                } else {
                    let idx: Vec<usize> = (0..n).filter(|&i| m[i] == 1).collect();
                    let h = -c.clone() / 2u32;
                    a[idx[0]][idx[1]] = h.clone();
                    a[idx[1]][idx[0]] = h;
                }
            }
        }
    }
    (a, b, c0)
}

/// `det M` if `M` is positive definite (all pivots of elimination without
/// pivoting positive ⇔ all leading principal minors positive).
fn pd_det(m: &Mat) -> Option<Rational> {
    let n = m.len();
    let mut a = m.clone();
    let mut det = Rational::from(1);
    for k in 0..n {
        if a[k][k] <= 0 {
            return None;
        }
        det *= &a[k][k];
        for i in k + 1..n {
            let f = Rational::from(&a[i][k] / &a[k][k]);
            if f == 0 {
                continue;
            }
            for j in k..n {
                let t = Rational::from(&f * &a[k][j]);
                a[i][j] -= t;
            }
        }
    }
    Some(det)
}

fn inverse(m: &Mat) -> Mat {
    let n = m.len();
    let mut a: Mat = m.clone();
    let mut inv: Mat = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| Rational::from(if i == j { 1 } else { 0 }))
                .collect()
        })
        .collect();
    for k in 0..n {
        let piv = (k..n).find(|&i| a[i][k] != 0).expect("nonsingular");
        a.swap(k, piv);
        inv.swap(k, piv);
        let p = a[k][k].clone();
        for j in 0..n {
            a[k][j] /= &p;
            inv[k][j] /= &p;
        }
        for i in 0..n {
            if i != k && a[i][k] != 0 {
                let f = a[i][k].clone();
                for j in 0..n {
                    let t = Rational::from(&f * &a[k][j]);
                    a[i][j] -= t;
                    let t2 = Rational::from(&f * &inv[k][j]);
                    inv[i][j] -= t2;
                }
            }
        }
    }
    inv
}

/// Moments of the Gaussian `N(μ, Σ)` by Isserlis' recursion
/// `E[x_i m] = μ_i E[m] + Σ_j Σ_ij E[∂_j m]`.
struct Gauss {
    mu: Vec<Rational>,
    sigma: Mat,
    memo: HashMap<Vec<u32>, Rational>,
}

impl Gauss {
    /// For the weight `exp(−xᵀMx + cᵀx)`: `Σ = (2M)⁻¹`, `μ = Σc`.
    fn new(m: &Mat, c: &[Rational]) -> Self {
        let n = m.len();
        let two_m: Mat = m
            .iter()
            .map(|r| r.iter().map(|v| Rational::from(v * 2)).collect())
            .collect();
        let sigma = inverse(&two_m);
        let mu = (0..n)
            .map(|i| {
                let mut s = Rational::new();
                for j in 0..n {
                    s += Rational::from(&sigma[i][j] * &c[j]);
                }
                s
            })
            .collect();
        Gauss {
            mu,
            sigma,
            memo: HashMap::new(),
        }
    }

    fn moment(&mut self, a: &[u32]) -> Rational {
        if let Some(v) = self.memo.get(a) {
            return v.clone();
        }
        let i = match a.iter().position(|&e| e > 0) {
            None => return Rational::from(1),
            Some(i) => i,
        };
        let mut b = a.to_vec();
        b[i] -= 1;
        let mut v = Rational::new();
        if self.mu[i] != 0 {
            let mi = self.mu[i].clone();
            v += mi * self.moment(&b);
        }
        for j in 0..b.len() {
            if b[j] > 0 && self.sigma[i][j] != 0 {
                let s = Rational::from(&self.sigma[i][j] * b[j]);
                let mut c = b.clone();
                c[j] -= 1;
                v += s * self.moment(&c);
            }
        }
        self.memo.insert(a.to_vec(), v.clone());
        v
    }

    fn expect(&mut self, p: &Poly) -> Rational {
        let mut s = Rational::new();
        for (m, c) in &p.terms {
            let a: Vec<u32> = m.iter().map(|&e| e as u32).collect();
            s += Rational::from(c * &self.moment(&a));
        }
        s
    }
}

fn kinetic_grads(t: &Term) -> Vec<Poly> {
    (0..t.p.n)
        .map(|i| t.p.deriv(i).add(&t.p.mul(&t.l.deriv(i))))
        .collect()
}

/// Coefficient of `e^{L}` in `Hψ` for one term, as a rational function.
fn h_coeff(t: &Term, grads: &[Poly], v: &RatFn, kp: &Rational) -> RatFn {
    let mut lap = Poly::zero(t.p.n);
    for (i, g) in grads.iter().enumerate() {
        lap = lap.add(&g.deriv(i)).add(&g.mul(&t.l.deriv(i)));
    }
    let kin = lap.scale(&(-kp.clone()));
    RatFn {
        num: kin.mul(&v.den).add(&v.num.mul(&t.p)),
        den: v.den.clone(),
    }
}

/// `(h_k · h_l)` as a polynomial, or `None` if it is not one.
fn product_poly(a: &RatFn, b: &RatFn) -> Option<Poly> {
    if let (Some(pa), Some(pb)) = (a.to_poly(), b.to_poly()) {
        return Some(pa.mul(&pb));
    }
    RatFn {
        num: a.num.mul(&b.num),
        den: a.den.mul(&b.den),
    }
    .to_poly()
}

/// Exact moments for `ψ = Σ P_k e^{L_k}` on `Rⁿ`.
pub(crate) fn whole_space(
    pool: &ExprPool,
    psi: ExprId,
    vars: &[ExprId],
    potential: ExprId,
    kp: &Rational,
    want_h2: bool,
) -> Result<ExactParts> {
    let terms = parse_terms(pool, psi, vars, 2)?;
    let parser = Parser { pool, vars };
    let v = parser.ratfn(potential).map_err(nif)?;
    let grads: Vec<Vec<Poly>> = terms.iter().map(kinetic_grads).collect();
    let hcoef: Vec<RatFn> = if want_h2 {
        terms
            .iter()
            .zip(&grads)
            .map(|(t, g)| h_coeff(t, g, &v, kp))
            .collect()
    } else {
        Vec::new()
    };
    let mut norm = Closed::zero();
    let mut kin = Closed::zero();
    let mut pot = Closed::zero();
    let mut h2 = Closed::zero();
    let mut log = vec![format!(
        "parsed psi as {} term(s) P_k(x) exp(L_k(x)) with deg L_k <= 2 in {} coordinate(s)",
        terms.len(),
        vars.len()
    )];
    for k in 0..terms.len() {
        for l in k..terms.len() {
            let w = Rational::from(if k == l { 1 } else { 2 });
            let lsum = terms[k].l.add(&terms[l].l);
            let (m, c, c0) = quad_parts(&lsum);
            let det = pd_det(&m).ok_or_else(|| EnergyBoundError::Divergent {
                what: format!(
                    "the Gaussian exponent of the product of terms {k} and {l} is not negative definite, so the integrals diverge"
                ),
            })?;
            let mut g = Gauss::new(&m, &c);
            let mut kappa = c0.clone();
            for i in 0..c.len() {
                kappa += Rational::from(&c[i] * &g.mu[i]) / 2;
            }
            let basis = Basis::Gauss {
                kappa: kappa.clone(),
                det: det.clone(),
            };
            let pp = terms[k].p.mul(&terms[l].p);
            norm.add_term(basis.clone(), Rational::from(&w * &g.expect(&pp)));
            let mut tk = Rational::new();
            for i in 0..vars.len() {
                tk += g.expect(&grads[k][i].mul(&grads[l][i]));
            }
            kin.add_term(basis.clone(), Rational::from(&w * kp) * tk);
            let vpp = v.num.mul(&pp).exact_div(&v.den).ok_or_else(|| {
                nif("V psi^2 is not a polynomial times a Gaussian (a singularity of V is not cancelled by the trial)")
            })?;
            pot.add_term(basis.clone(), Rational::from(&w * &g.expect(&vpp)));
            if want_h2 {
                let prod = product_poly(&hcoef[k], &hcoef[l]).ok_or_else(|| {
                    nif("(H psi)^2 is not a polynomial times a Gaussian (a singularity of V is not cancelled by the trial)")
                })?;
                h2.add_term(basis, Rational::from(&w * &g.expect(&prod)));
            }
            log.push(format!(
                "pair ({k},{l}): weight exp(-x^T M x + c^T x + c0) with det M = {det}, kappa = {kappa}; moments by Isserlis recursion"
            ));
        }
    }
    log.push("kinetic term evaluated as (1/2m)||grad psi||^2 (integration by parts; boundary terms vanish for Gaussian decay)".into());
    let mut assumptions = vec![
        "psi in H^1(R^n) and V psi^2 integrable: every integrand is a polynomial times a decaying Gaussian (checked)".to_string(),
    ];
    if want_h2 {
        assumptions.push("psi in the operator domain: psi is smooth and H psi equals a polynomial times a Gaussian pointwise (any singularity of V is cancelled identically by psi), so H psi in L^2".into());
    }
    Ok(ExactParts {
        norm,
        kin,
        pot,
        h2: want_h2.then_some(h2),
        log,
        assumptions,
    })
}

fn f64_rational(v: f64) -> Result<Rational> {
    Rational::from_f64(v).ok_or_else(|| EnergyBoundError::InvalidProblem {
        what: "non-finite box bound".into(),
    })
}

/// `∫_box p dx` exactly.
fn box_integral(p: &Poly, b: &[(Rational, Rational)]) -> Rational {
    let mut s = Rational::new();
    for (m, c) in &p.terms {
        let mut t = c.clone();
        for (i, &e) in m.iter().enumerate() {
            let e1 = (e + 1) as u32;
            let (lo, hi) = &b[i];
            let f = (super::poly::rpow(hi, e1) - super::poly::rpow(lo, e1)) / Rational::from(e1);
            t *= f;
        }
        s += t;
    }
    s
}

/// Exact moments for a polynomial trial on a Dirichlet box.
pub(crate) fn dirichlet_box(
    pool: &ExprPool,
    psi: ExprId,
    vars: &[ExprId],
    potential: ExprId,
    kp: &Rational,
    bx: &[(f64, f64)],
    want_h2: bool,
) -> Result<ExactParts> {
    let terms = parse_terms(pool, psi, vars, 2)?;
    if terms.len() != 1 || !terms[0].l.is_zero() {
        return Err(nif(
            "on a box the exact tier needs a polynomial trial (no exponential factor)",
        ));
    }
    let p = &terms[0].p;
    let b: Vec<(Rational, Rational)> = bx
        .iter()
        .map(|(lo, hi)| Ok((f64_rational(*lo)?, f64_rational(*hi)?)))
        .collect::<Result<_>>()?;
    for (i, (lo, hi)) in b.iter().enumerate() {
        for end in [lo, hi] {
            let face = p.subst(i, end).expect("polynomial");
            if !face.is_zero() {
                return Err(EnergyBoundError::BoundaryCondition {
                    what: format!(
                        "psi does not vanish on the face {} = {end}",
                        pool.display(vars[i])
                    ),
                });
            }
        }
    }
    let parser = Parser { pool, vars };
    let v = parser.ratfn(potential).map_err(nif)?;
    let pp = p.mul(p);
    let mut norm = Closed::zero();
    norm.add_term(Basis::One, box_integral(&pp, &b));
    let mut t = Rational::new();
    for i in 0..vars.len() {
        let d = p.deriv(i);
        t += box_integral(&d.mul(&d), &b);
    }
    let mut kin = Closed::zero();
    kin.add_term(Basis::One, Rational::from(kp * &t));
    let vpp = v
        .num
        .mul(&pp)
        .exact_div(&v.den)
        .ok_or_else(|| nif("V psi^2 is not a polynomial"))?;
    let mut pot = Closed::zero();
    pot.add_term(Basis::One, box_integral(&vpp, &b));
    let h2 = if want_h2 {
        let term = Term {
            p: p.clone(),
            l: Poly::zero(vars.len()),
        };
        let g = kinetic_grads(&term);
        let hc = h_coeff(&term, &g, &v, kp);
        let prod = product_poly(&hc, &hc).ok_or_else(|| nif("(H psi)^2 is not a polynomial"))?;
        let mut h = Closed::zero();
        h.add_term(Basis::One, box_integral(&prod, &b));
        Some(h)
    } else {
        None
    };
    Ok(ExactParts {
        norm,
        kin,
        pot,
        h2,
        log: vec![
            "polynomial trial on a box; checked psi = 0 on every face exactly".into(),
            "kinetic term (1/2m)||grad psi||^2: the boundary term of the integration by parts vanishes because psi = 0 on the boundary".into(),
            "all integrals are polynomial integrals over a box with rational endpoints, exact".into(),
        ],
        assumptions: vec![
            "psi in H^1_0(box) (polynomial vanishing on the boundary); for <H^2>, psi in H^2 cap H^1_0, the Dirichlet operator domain".into(),
            "the box endpoints are the exact binary values of the given floats".into(),
        ],
    })
}
