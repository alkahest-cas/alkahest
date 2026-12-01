//! Lower bounds on the first excited level by the comparison principle.
//!
//! If `V ≥ W` pointwise then `H ≥ H_W` as quadratic forms, and the min–max
//! characterisation gives `λ_k(H) ≥ λ_k(H_W)` for every `k`. Each case below
//! drops terms that are provably non-negative on the domain (monomials with
//! positive coefficients in radial variables, which are positive) and uses
//! the known spectrum of the remaining harmonic or hydrogenic operator.

use super::poly::{Parser, Poly};
use super::{Coordinates, E1Bound, SpatialDomain, TrialProblem};
use crate::ball::ArbBall;
use crate::kernel::ExprPool;
use rug::{Integer, Rational};

/// `√q` exactly when `q` is a rational square.
fn rational_sqrt(q: &Rational) -> Option<Rational> {
    if *q < 0 {
        return None;
    }
    let (n, d) = (q.numer(), q.denom());
    if n.is_perfect_square() && d.is_perfect_square() {
        Some(Rational::from((
            Integer::from(n.sqrt_ref()),
            Integer::from(d.sqrt_ref()),
        )))
    } else {
        None
    }
}

/// `√q` as an enclosure plus the exact value when rational.
fn sqrt_ball(q: &Rational, prec: u32) -> Option<(ArbBall, Option<Rational>)> {
    if let Some(r) = rational_sqrt(q) {
        return Some((ArbBall::from_rational(&r, prec), Some(r)));
    }
    Some((ArbBall::from_rational(q, prec).sqrt()?, None))
}

fn coef(p: &Poly, m: &[i32]) -> Rational {
    p.terms.get(m).cloned().unwrap_or_default()
}

pub(crate) fn derive_e1(pool: &ExprPool, problem: &TrialProblem, prec: u32) -> Option<E1Bound> {
    if problem.domain != SpatialDomain::Whole {
        return None;
    }
    let parser = Parser {
        pool,
        vars: &problem.vars,
    };
    let v = parser.ratfn(problem.potential).ok()?.to_laurent()?;
    let m = &problem.mass;
    let n = problem.vars.len();
    match problem.coords {
        Coordinates::Cartesian => {
            // V = Σ k_i x_i² + c, every k_i > 0: exact spectrum
            // E = c + Σ ω_i (n_i + ½), ω_i = √(2 k_i / m).
            let mut ks = vec![Rational::new(); n];
            let mut c = Rational::new();
            for (mono, q) in &v.terms {
                let deg: i32 = mono.iter().sum();
                if deg == 0 {
                    c = q.clone();
                } else if deg == 2 && mono.contains(&2) {
                    let i = mono.iter().position(|&e| e == 2).unwrap();
                    ks[i] = q.clone();
                } else {
                    return None;
                }
            }
            if ks.iter().any(|k| *k <= 0) {
                return None;
            }
            let mut sum = ArbBall::from_rational(&c, prec);
            let mut exact = Some(c.clone());
            let mut omegas = Vec::new();
            for k in &ks {
                let q = (2 * k.clone()) / m.clone();
                let (w, we) = sqrt_ball(&q, prec)?;
                sum = sum + w.clone() * ArbBall::from_f64(0.5, prec);
                exact = match (exact, &we) {
                    (Some(e), Some(x)) => Some(e + Rational::from(x / 2u32)),
                    _ => None,
                };
                omegas.push((w, we));
            }
            // the smallest ω (by midpoint; ties are harmless since the
            // value is then the same)
            let (wmin, wmin_e) = omegas
                .iter()
                .min_by(|a, b| a.0.mid_f64().partial_cmp(&b.0.mid_f64()).unwrap())?
                .clone();
            let value = sum + wmin;
            let exact = match (exact, wmin_e) {
                (Some(e), Some(w)) => Some(e + w),
                _ => None,
            };
            Some(E1Bound {
                value,
                exact,
                source: "derived: V is exactly harmonic, so E1 = E0 + min_i omega_i (exact spectrum of the separable oscillator)".into(),
            })
        }
        Coordinates::Radial { dim } => {
            let k = coef(&v, &[2]);
            let c0 = coef(&v, &[0]);
            let z = -coef(&v, &[-1]);
            // all other terms must be non-negative on r > 0
            for (mono, q) in &v.terms {
                if ![2, 0, -1].contains(&mono[0]) && *q < 0 {
                    return None;
                }
            }
            if z > 0 && dim == 3 && k >= 0 {
                // V ≥ c0 − Z/r: hydrogenic l = 0 levels −m Z²/(2 n²); E1 = −m Z²/8.
                let e1 = c0 - (m * Rational::from(&z * &z)) / 8u32;
                return Some(E1Bound {
                    value: ArbBall::from_rational(&e1, prec),
                    exact: Some(e1),
                    source: format!(
                        "derived by comparison: V >= {} - {z}/r (non-negative terms dropped), whose second l = 0 level is -m Z^2/8",
                        coef(&v, &[0])
                    ),
                });
            }
            if k > 0 && z <= 0 {
                // V ≥ c0 + k r²: l = 0 oscillator levels c0 + ω(2 n + d/2).
                let q = (2 * k.clone()) / m.clone();
                let (w, we) = sqrt_ball(&q, prec)?;
                let f = Rational::from(2) + Rational::from((dim, 2u32));
                let value =
                    ArbBall::from_rational(&c0, prec) + w * ArbBall::from_rational(&f, prec);
                let exact = we.map(|x| c0.clone() + x * f.clone());
                return Some(E1Bound {
                    value,
                    exact,
                    source: format!(
                        "derived by comparison: V >= {c0} + {k} r^2 (non-negative terms dropped), whose second l = 0 level is c0 + (2 + d/2) omega"
                    ),
                });
            }
            None
        }
        Coordinates::Hylleraas => {
            let z1 = -coef(&v, &[-1, 0, 0]);
            let z2 = -coef(&v, &[0, -1, 0]);
            let c0 = coef(&v, &[0, 0, 0]);
            if z1 <= 0 || z2 <= 0 {
                return None;
            }
            for (mono, q) in &v.terms {
                let special = mono == &vec![-1, 0, 0] || mono == &vec![0, -1, 0];
                if !special && mono.iter().any(|&e| e != 0) && *q < 0 {
                    return None;
                }
            }
            let a1 = Rational::from(&z1 * &z1);
            let a2 = Rational::from(&z2 * &z2);
            let s1 = Rational::from(&a1 / 8u32) + Rational::from(&a2 / 2u32);
            let s2 = Rational::from(&a1 / 2u32) + Rational::from(&a2 / 8u32);
            let worst = if s1 > s2 { s1 } else { s2 };
            let e1 = c0 - Rational::from(m * &worst);
            Some(E1Bound {
                value: ArbBall::from_rational(&e1, prec),
                exact: Some(e1),
                source: format!(
                    "derived by comparison: V >= -{z1}/r1 - {z2}/r2 (non-negative terms such as +1/r12 dropped); the second min-max level of two independent hydrogenic particles is -m max(Z1^2/8 + Z2^2/2, Z1^2/2 + Z2^2/8)"
                ),
            })
        }
    }
}
