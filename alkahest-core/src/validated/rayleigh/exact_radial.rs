//! Exact tier, radial trials `ψ(r) = Σ P_k(r) e^{−a_k r − c_k r²}` in `d`
//! dimensions with a Laurent-polynomial potential.
//!
//! Every integral reduces to `∫₀^∞ r^m e^{−a r − c r²} dr` with either
//! `c = 0` (`m!/a^{m+1}`) or `a = 0` (`Γ((m+1)/2) / (2 c^{(m+1)/2})`, which is
//! rational for odd `m` and a rational multiple of `√(π/c)` for even `m`).

use super::closed::{Basis, Closed};
use super::exact_cart::parse_terms;
use super::poly::{Parser, Poly};
use super::{EnergyBoundError, ExactParts, Result};
use crate::kernel::{ExprId, ExprPool};
use rug::{Integer, Rational};

fn nif(what: impl Into<String>) -> EnergyBoundError {
    EnergyBoundError::NotInFamily { what: what.into() }
}

fn fact(m: u32) -> Integer {
    Integer::from(Integer::factorial(m))
}

/// `(a, c)` from `L = −a r − c r²`.
fn exponents(l: &Poly) -> Result<(Rational, Rational)> {
    let mut a = Rational::new();
    let mut c = Rational::new();
    for (m, q) in &l.terms {
        match m[0] {
            1 => a = -q.clone(),
            2 => c = -q.clone(),
            0 => {
                return Err(nif(
                    "a constant inside exp() of a radial trial; fold it into the coefficient",
                ))
            }
            _ => unreachable!(),
        }
    }
    Ok((a, c))
}

/// Context-dependent refusal for a monomial that is not integrable at 0.
#[derive(Clone, Copy)]
enum Which {
    Form,
    H2,
}

/// `∫₀^∞ p(r) r^{d−1} e^{−a r − c r²} dr` into `acc`.
fn integrate(
    acc: &mut Closed,
    p: &Poly,
    dim: u32,
    a: &Rational,
    c: &Rational,
    w: &Rational,
    which: Which,
) -> Result<()> {
    if *c < 0 || (*c == 0 && *a <= 0) {
        return Err(EnergyBoundError::Divergent {
            what: "the trial does not decay at infinity".into(),
        });
    }
    if *c > 0 && *a != 0 {
        return Err(nif(
            "a product of a Slater factor exp(-a r) and a Gaussian exp(-c r^2) has no closed form here",
        ));
    }
    for (mono, q) in &p.terms {
        let m = mono[0] + dim as i32 - 1;
        if m < 0 {
            return Err(match which {
                Which::Form => EnergyBoundError::Divergent {
                    what: "an integrand is not integrable at r = 0".into(),
                },
                Which::H2 => EnergyBoundError::NotInOperatorDomain {
                    what: "(H psi)^2 r^(d-1) is not integrable at r = 0, so H psi is not square-integrable".into(),
                },
            });
        }
        let m = m as u32;
        let coef = Rational::from(q * w);
        if *c == 0 {
            // m! / a^{m+1}
            let v = Rational::from(fact(m)) / super::poly::rpow(a, m + 1);
            acc.add_term(Basis::One, coef * v);
        } else if m % 2 == 1 {
            // m = 2k−1: (k−1)!/(2 c^k)
            let k = m.div_ceil(2);
            let v = Rational::from(fact(k - 1)) / (super::poly::rpow(c, k) * 2u32);
            acc.add_term(Basis::One, coef * v);
        } else {
            // m = 2k: (2k)!/(4^k k!) · √π / (2 c^k √c)
            let k = m / 2;
            let g = Rational::from((fact(2 * k), Integer::from(Integer::u_pow_u(4, k)) * fact(k)));
            let v = g / (super::poly::rpow(c, k) * 2u32);
            acc.add_term(Basis::SqrtPiOver(c.clone()), coef * v);
        }
    }
    Ok(())
}

/// Exact moments for a radial trial.
pub(crate) fn radial(
    pool: &ExprPool,
    psi: ExprId,
    r: ExprId,
    potential: ExprId,
    kp: &Rational,
    dim: u32,
    want_h2: bool,
) -> Result<ExactParts> {
    let vars = [r];
    let terms = parse_terms(pool, psi, &vars, 2)?;
    let parser = Parser { pool, vars: &vars };
    let v = parser
        .ratfn(potential)
        .map_err(nif)?
        .to_laurent()
        .ok_or_else(|| nif("the radial potential is not a Laurent polynomial in r"))?;
    let ex: Vec<(Rational, Rational)> = terms
        .iter()
        .map(|t| exponents(&t.l))
        .collect::<Result<_>>()?;
    // ψ' = Σ G_k e^{L_k},  G = P' + P L'.
    let g: Vec<Poly> = terms
        .iter()
        .map(|t| t.p.deriv(0).add(&t.p.mul(&t.l.deriv(0))))
        .collect();
    let d1 = Rational::from(dim - 1);
    let inv_r = Poly::monomial(vec![-1], Rational::from(1));
    // Hψ coefficient: −kp (G' + G L' + (d−1) G / r) + V P.
    let h: Vec<Poly> = terms
        .iter()
        .zip(&g)
        .map(|(t, gk)| {
            let lap = gk
                .deriv(0)
                .add(&gk.mul(&t.l.deriv(0)))
                .add(&gk.mul(&inv_r).scale(&d1));
            lap.scale(&(-kp.clone())).add(&v.mul(&t.p))
        })
        .collect();
    if want_h2 && dim == 1 {
        // even extension: a kink at 0 puts a delta into the Laplacian.
        let slope: Rational = g.iter().map(constant_term).sum();
        if slope != 0 {
            return Err(EnergyBoundError::NotInOperatorDomain {
                what: format!(
                    "in 1-D radial coordinates psi'(0) = {slope} != 0: the even extension has a kink, and its Laplacian a delta function"
                ),
            });
        }
    }
    let mut norm = Closed::zero();
    let mut kin = Closed::zero();
    let mut pot = Closed::zero();
    let mut h2 = Closed::zero();
    for k in 0..terms.len() {
        for l in k..terms.len() {
            let w = Rational::from(if k == l { 1 } else { 2 });
            let a = Rational::from(&ex[k].0 + &ex[l].0);
            let c = Rational::from(&ex[k].1 + &ex[l].1);
            let pp = terms[k].p.mul(&terms[l].p);
            integrate(&mut norm, &pp, dim, &a, &c, &w, Which::Form)?;
            let wk = Rational::from(&w * kp);
            integrate(&mut kin, &g[k].mul(&g[l]), dim, &a, &c, &wk, Which::Form)?;
            integrate(&mut pot, &v.mul(&pp), dim, &a, &c, &w, Which::Form)?;
            if want_h2 {
                integrate(&mut h2, &h[k].mul(&h[l]), dim, &a, &c, &w, Which::H2)?;
            }
        }
    }
    let mut assumptions = vec![format!(
        "psi in the form domain: psi^2, psi'^2 and V psi^2 are integrable against r^{} dr (checked term by term)",
        dim - 1
    )];
    if want_h2 {
        assumptions.push(if dim >= 2 {
            "psi in the operator domain: H psi computed pointwise; for a radial function in d >= 2 a nonzero psi'(0) adds no distributional term at the origin, and (H psi)^2 r^(d-1) is integrable (checked)".to_string()
        } else {
            "psi in the operator domain: psi'(0) = 0 (checked), so the even extension is C^1 and H psi is computed pointwise".to_string()
        });
    }
    Ok(ExactParts {
        norm,
        kin,
        pot,
        h2: want_h2.then_some(h2),
        log: vec![
            format!(
                "parsed psi(r) as {} term(s) P_k(r) exp(-a_k r - c_k r^2); V as a Laurent polynomial in r",
                terms.len()
            ),
            format!(
                "kinetic term (1/2m) int psi'(r)^2 r^{} dr (quadratic form, valid for cusped trials)",
                dim - 1
            ),
            "integrals int r^m exp(-a r) = m!/a^(m+1) and int r^m exp(-c r^2) = Gamma((m+1)/2)/(2 c^((m+1)/2)); the surface factor |S^(d-1)| cancels".into(),
        ],
        assumptions,
    })
}

fn constant_term(p: &Poly) -> Rational {
    p.terms.get(&vec![0]).cloned().unwrap_or_default()
}
