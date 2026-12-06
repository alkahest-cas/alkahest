//! Lower bounds on the first excited level by the comparison principle.
//!
//! If `V ≥ W` pointwise then `H ≥ H_W` as quadratic forms, and the min–max
//! characterisation gives `λ_k(H) ≥ λ_k(H_W)` for every `k`. Each case below
//! drops terms that are provably non-negative on the domain (monomials with
//! positive coefficients in radial variables, which are positive) and uses
//! the known spectrum of the remaining harmonic or hydrogenic operator.

use super::exact_hylleraas::{exchange_symmetric, triangle_integral};
use super::poly::{rpow, Parser, Poly};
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
            if let Some(b) = bazley_helium(pool, problem, &v, &z1, &z2, &c0, prec) {
                return Some(b);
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

// ---------------------------------------------------------------------------
// Bazley's intermediate problem for helium-like Hylleraas problems
// ---------------------------------------------------------------------------
//
// H = H₀ + B with H₀ = −(1/2m)(Δ₁ + Δ₂) − Z/r₁ − Z/r₂ + c₀ and B = c/r₁₂ (+
// terms ≥ 0, dropped: that only lowers H). For a positive operator B and
// p_i = B^{−1} u_i, the B-orthogonal projection Q onto span{p_i} gives
// B ≥ B Q (Aronszajn; Bazley's "special choice"), and
//
//   B Q f = Σ_ij u_i (G^{−1})_ij ⟨u_j, f⟩,   G_ij = ⟨u_i, B^{−1} u_j⟩ = ⟨u_i, r₁₂ u_j⟩ / c.
//
// With u_i eigenfunctions of H₀, H₀ + B Q leaves span{u_i} and its orthogonal
// complement invariant; on the span it is diag(e) + G^{−1} (orthonormal u),
// on the complement it is H₀. So, on the sector of exchange-symmetric
// L = 0 (natural-parity) functions of (r₁, r₂, r₁₂) — invariant under H, H₀
// and B Q because every u_i lies in it — min–max gives
//
//   λ₂(H) ≥ λ₂(H₀ + B Q) = second smallest of eig(diag(e) + G^{−1}) ∪ {e_{K+1}},
//
// where u_1 … u_K are the symmetrised 1s·ns products (the only eigenvalues of
// H₀ in this sector below its essential spectrum [c₀ − mZ²/2, ∞) are
// e_n = c₀ − (mZ²/2)(1 + 1/n²), each simple). The count of eigenvalues
// below t is the inertia of the congruent rational matrix
// diag((e_i − t)/N_i) + G_v^{−1} (unnormalised u_i = v_i/√N_i), decided by
// exact LDLᵀ — no floating point anywhere.
//
// Source: N. W. Bazley, "Lower bounds for eigenvalues with application to
// the helium atom", Proc. Natl. Acad. Sci. USA 45, 850 (1959) and Phys. Rev.
// 120, 144 (1960); A. Weinstein and W. Stenger, "Methods of Intermediate
// Problems for Eigenvalues" (Academic Press, 1972), ch. 4.

/// Number of 1s·ns functions kept in the intermediate problem.
const BAZLEY_K: u32 = 4;

/// The unnormalised hydrogenic radial function `R_{n0}` for `m Z`:
/// `L^{(1)}_{n−1}(2 m Z r/n) e^{−m Z r/n}` as (polynomial in r, exponent).
fn hydrogenic_s(n: u32, mz: &Rational) -> (Vec<Rational>, Rational) {
    let rho = (2 * mz.clone()) / Rational::from(n);
    let mut coefs = Vec::new();
    for k in 0..n {
        let c = Rational::from(Integer::binomial_u(n, k + 1))
            / Rational::from(Integer::from(Integer::factorial(k)))
            * rpow(&rho, k);
        coefs.push(if k % 2 == 0 { c } else { -c });
    }
    (coefs, Rational::from(mz / n))
}

/// `v_n` as terms `(P(r₁, r₂, r₁₂), a, b)` meaning `P e^{−a r₁ − b r₂}`.
fn sym_product(n: u32, mz: &Rational) -> Vec<(Poly, Rational, Rational)> {
    let (p1, a1) = hydrogenic_s(1, mz);
    let (pn, an) = hydrogenic_s(n, mz);
    let prod = |pa: &[Rational], pb: &[Rational]| -> Poly {
        let mut out = Poly::zero(3);
        for (i, x) in pa.iter().enumerate() {
            for (j, y) in pb.iter().enumerate() {
                out.add_term(vec![i as i32, j as i32, 0], Rational::from(x * y));
            }
        }
        out
    };
    if n == 1 {
        return vec![(prod(&p1, &p1), a1.clone(), a1)];
    }
    vec![
        (prod(&p1, &pn), a1.clone(), an.clone()),
        (prod(&pn, &p1), an, a1),
    ]
}

/// `⟨v, w·v'⟩` for term lists, `w` a polynomial weight.
fn pair_integral(
    v: &[(Poly, Rational, Rational)],
    w: &Poly,
    u: &[(Poly, Rational, Rational)],
) -> Option<Rational> {
    let mut acc = Rational::new();
    for (p, a, b) in v {
        for (q, c, d) in u {
            let pq = p.mul(q).mul(w);
            acc += triangle_integral(&pq, &Rational::from(a + c), &Rational::from(b + d))?;
        }
    }
    Some(acc)
}

#[allow(clippy::needless_range_loop)]
fn mat_inverse(m: &[Vec<Rational>]) -> Option<Vec<Vec<Rational>>> {
    let n = m.len();
    let mut a: Vec<Vec<Rational>> = m.to_vec();
    let mut inv: Vec<Vec<Rational>> = (0..n)
        .map(|i| (0..n).map(|j| Rational::from(u32::from(i == j))).collect())
        .collect();
    for col in 0..n {
        let piv = (col..n).find(|&r| a[r][col] != 0)?;
        a.swap(col, piv);
        inv.swap(col, piv);
        let d = a[col][col].clone();
        for j in 0..n {
            a[col][j] /= &d;
            inv[col][j] /= &d;
        }
        for r in 0..n {
            if r != col && a[r][col] != 0 {
                let f = a[r][col].clone();
                for j in 0..n {
                    let x = Rational::from(&f * &a[col][j]);
                    a[r][j] -= x;
                    let y = Rational::from(&f * &inv[col][j]);
                    inv[r][j] -= y;
                }
            }
        }
    }
    Some(inv)
}

/// Number of negative eigenvalues of a symmetric rational matrix, by exact
/// LDLᵀ without pivoting; `None` when a zero pivot appears.
#[allow(clippy::needless_range_loop)]
fn negative_inertia(m: &[Vec<Rational>]) -> Option<usize> {
    let n = m.len();
    let mut a: Vec<Vec<Rational>> = m.to_vec();
    let mut neg = 0;
    for k in 0..n {
        let d = a[k][k].clone();
        if d == 0 {
            return None;
        }
        if d < 0 {
            neg += 1;
        }
        for i in k + 1..n {
            let f = Rational::from(&a[i][k] / &d);
            for j in k + 1..n {
                let x = Rational::from(&f * &a[k][j]);
                a[i][j] -= x;
            }
        }
    }
    Some(neg)
}

fn bazley_helium(
    pool: &ExprPool,
    problem: &TrialProblem,
    v: &Poly,
    z1: &Rational,
    z2: &Rational,
    c0: &Rational,
    prec: u32,
) -> Option<E1Bound> {
    if z1 != z2 {
        return None;
    }
    let c = coef(v, &[0, 0, -1]);
    if c <= 0 {
        return None;
    }
    // ψ must lie in the exchange-symmetric sector the bound is about.
    if !exchange_symmetric(pool, problem.psi, &problem.vars)? {
        return None;
    }
    let m = &problem.mass;
    let mz = Rational::from(m * z1);
    let half_mz2 = Rational::from(&mz * z1) / 2u32;
    let level = |n: u32| -> Rational {
        c0.clone() - &half_mz2 * (Rational::from(1) + Rational::from((1, n * n)))
    };
    let k = BAZLEY_K as usize;
    let vs: Vec<_> = (1..=BAZLEY_K).map(|n| sym_product(n, &mz)).collect();
    let one = Poly::one(3);
    let r12 = Poly::var(3, 2);
    let mut norms = Vec::with_capacity(k);
    let mut g = vec![vec![Rational::new(); k]; k];
    for i in 0..k {
        norms.push(pair_integral(&vs[i], &one, &vs[i])?);
        for j in i..k {
            let x = pair_integral(&vs[i], &r12, &vs[j])? / &c;
            g[i][j] = x.clone();
            g[j][i] = x;
        }
    }
    // the v_i are eigenfunctions of H₀ with distinct eigenvalues: check
    // their orthogonality exactly as a guard against a wrong basis.
    for i in 0..k {
        for j in i + 1..k {
            if pair_integral(&vs[i], &one, &vs[j])? != 0 {
                return None;
            }
        }
    }
    let ginv = mat_inverse(&g)?;
    let energies: Vec<Rational> = (1..=BAZLEY_K).map(level).collect();
    let cap = level(BAZLEY_K + 1);
    // fewer than two eigenvalues of H₀ + BQ below t  ⇔  λ₂(H₀ + BQ) ≥ t
    let below = |t: &Rational| -> Option<usize> {
        let mut s = ginv.clone();
        for i in 0..k {
            s[i][i] += Rational::from(&energies[i] - t) / &norms[i];
        }
        let n = negative_inertia(&s)?;
        Some(n + usize::from(cap < *t))
    };
    // λ₂ ≥ e₂ always (B Q ≥ 0); bisect upward on dyadic rationals.
    let mut lo = level(2);
    if below(&lo)? > 1 {
        return None;
    }
    let mut hi = cap.clone();
    let scale = Rational::from(Integer::from(Integer::u_pow_u(2, 48)));
    for _ in 0..60 {
        let mid = Rational::from(&lo + &hi) / 2u32;
        // round down to a multiple of 2^-48 to keep the numbers small
        let mid = Rational::from((Rational::from(&mid * &scale)).floor_ref()) / &scale;
        if mid <= lo {
            break;
        }
        match below(&mid) {
            Some(n) if n <= 1 => lo = mid,
            Some(_) => hi = mid,
            // t is an eigenvalue of a leading minor: nudge
            None => hi = mid,
        }
    }
    Some(E1Bound {
        value: ArbBall::from_rational(&lo, prec),
        exact: Some(lo.clone()),
        source: format!(
            "derived by Bazley's intermediate problem (Phys. Rev. 120, 144 (1960); Weinstein & Stenger, Methods of Intermediate Problems, 1972): V >= {c0} - {z1}/r1 - {z1}/r2 + {c}/r12 (non-negative terms dropped), H >= H0 + B Q with B = {c}/r12 and Q the B-orthogonal projection onto r12 u_i for the {BAZLEY_K} lowest symmetrised 1s-ns hydrogenic products u_i; the second min-max level of H0 + B Q on exchange-symmetric L = 0 functions is >= {lo} (exact rational inertia count of a {BAZLEY_K}x{BAZLEY_K} pencil, with e_{} = {cap} as the next level of H0); psi is exchange-symmetric (checked)",
            BAZLEY_K + 1
        ),
    })
}
