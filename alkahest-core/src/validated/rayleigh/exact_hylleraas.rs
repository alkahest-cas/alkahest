//! Exact tier, Hylleraas coordinates: two particles in 3-D, `L = 0` trials
//! `ψ(r₁, r₂, r₁₂) = Σ P_k(r₁, r₂, r₁₂) e^{−a_k r₁ − b_k r₂}`.
//!
//! With the measure `dτ₁dτ₂ = 8π² r₁ r₂ r₁₂ dr₁ dr₂ dr₁₂` over the triangle
//! `|r₁ − r₂| ≤ r₁₂ ≤ r₁ + r₂`, every integral is a sum of
//!
//! ```text
//! I(p, q, s; α, β) = ∫∫ r₁^p r₂^q e^{−α r₁ − β r₂} J_s(r₁, r₂) dr₁ dr₂,
//! J_s = ∫_{|r₁−r₂|}^{r₁+r₂} r₁₂^s dr₁₂ .
//! ```
//!
//! * `p, q, s ≥ 0`, any `α, β > 0`: split at `r₁ = r₂` and integrate the
//!   incomplete gamma functions as finite sums — a rational number.
//! * `α = β`, `p, q, s ≥ −1` (the singular terms of `‖Hψ‖²`): substitute
//!   `r₁ = t x, r₂ = t(1 − x)`, so `J_s = t^{s+1} j_s(x)` and
//!   `I = (p+q+s+2)!/α^{p+q+s+3} · ∫₀¹ x^p (1−x)^q j_s(x) dx`, which lies in
//!   `Q + Q·ln 2 + Q·π²` (`j_{−1}(x) = −ln|2x − 1|`).
//! * `α ≠ β`, `p, q, s ≥ −1`: the same substitution with the rational weight
//!   `(β + (α−β)x)^{−(N+1)}`, by partial fractions; values in
//!   `Q + Σ Q·ln q + Σ Q·Li₂(z)` (see `y_unequal`).

use super::closed::{Basis, Closed};
use super::exact_cart::parse_terms;
use super::poly::{rpow, Parser, Poly};
use super::{EnergyBoundError, ExactParts, Result};
use crate::kernel::{ExprId, ExprPool};
use rug::{Integer, Rational};

fn nif(what: impl Into<String>) -> EnergyBoundError {
    EnergyBoundError::NotInFamily { what: what.into() }
}

fn fact(m: u32) -> Rational {
    Rational::from(Integer::from(Integer::factorial(m)))
}

fn binom(n: u32, k: u32) -> Rational {
    Rational::from(Integer::from(Integer::binomial_u(n, k)))
}

fn sign(e: u32) -> Rational {
    Rational::from(if e % 2 == 0 { 1 } else { -1 })
}

/// `m!/a^{m+1}`.
fn g1(m: u32, a: &Rational) -> Rational {
    fact(m) / rpow(a, m + 1)
}

/// `∫∫_{r₁>r₂} r₁^P r₂^Q e^{−α r₁ − β r₂}`.
fn k_region(pp: u32, qq: u32, a: &Rational, b: &Rational) -> Rational {
    let ab = Rational::from(a + b);
    let mut s = Rational::new();
    for k in 0..=pp {
        let t = fact(pp) / fact(k) / rpow(a, pp - k + 1) * fact(qq + k) / rpow(&ab, qq + k + 1);
        s += t;
    }
    s
}

/// `I(p, q, s; α, β)` for `p, q, s ≥ 0`.
fn i_region(p: u32, q: u32, s: u32, a: &Rational, b: &Rational) -> Rational {
    let n = s + 1;
    let mut big_a = Rational::new();
    for k in 0..=n {
        big_a += binom(n, k) * g1(p + k, a) * g1(q + n - k, b);
    }
    let mut big_b = Rational::new();
    if n % 2 == 0 {
        for k in 0..=n {
            big_b += binom(n, k) * sign(n - k) * g1(p + k, a) * g1(q + n - k, b);
        }
    } else {
        for k in 0..=n {
            big_b += binom(n, k) * sign(n - k) * k_region(p + k, q + n - k, a, b);
            big_b += binom(n, k) * sign(n - k) * k_region(q + k, p + n - k, b, a);
        }
    }
    (big_a - big_b) / Rational::from(n)
}

// ── dense univariate polynomials for the α = β reduction ─────────────────

type UPoly = Vec<Rational>;

fn upow_lin(c0: i32, c1: i32, e: u32) -> UPoly {
    // (c0 + c1 y)^e
    let mut r: UPoly = vec![Rational::from(1)];
    for _ in 0..e {
        let mut nr = vec![Rational::new(); r.len() + 1];
        for (i, v) in r.iter().enumerate() {
            nr[i] += Rational::from(v * c0);
            nr[i + 1] += Rational::from(v * c1);
        }
        r = nr;
    }
    r
}

fn ueval(p: &UPoly, y: &Rational) -> Rational {
    let mut acc = Rational::new();
    for c in p.iter().rev() {
        acc = acc * y + c;
    }
    acc
}

/// Quotient of `p` by `(y − root)` (the remainder is discarded).
fn udiv_lin(p: &UPoly, root: &Rational) -> UPoly {
    if p.len() <= 1 {
        return vec![];
    }
    let n = p.len() - 1;
    let mut q = vec![Rational::new(); n];
    q[n - 1] = p[n].clone();
    for k in (1..n).rev() {
        q[k - 1] = &p[k] + Rational::from(root * &q[k]);
    }
    q
}

fn uadd(a: &mut UPoly, b: &UPoly, f: &Rational) {
    if a.len() < b.len() {
        a.resize(b.len(), Rational::new());
    }
    for (i, v) in b.iter().enumerate() {
        a[i] += Rational::from(v * f);
    }
}

/// `(1+y)^p (1−y)^q = poly + B/(1+y) + C/(1−y)` for `p, q ≥ −1`.
fn decompose(p: i32, q: i32) -> (UPoly, Rational, Rational) {
    let one = Rational::from(1);
    let m1 = Rational::from(-1);
    match (p >= 0, q >= 0) {
        (true, true) => {
            let a = upow_lin(1, 1, p as u32);
            let b = upow_lin(1, -1, q as u32);
            let mut r = vec![Rational::new(); a.len() + b.len() - 1];
            for (i, x) in a.iter().enumerate() {
                for (j, y) in b.iter().enumerate() {
                    r[i + j] += Rational::from(x * y);
                }
            }
            (r, Rational::new(), Rational::new())
        }
        (false, true) => {
            // f/(1+y), f = (1−y)^q: f = f(−1) + (y+1) g
            let f = upow_lin(1, -1, q as u32);
            let bb = ueval(&f, &m1);
            (udiv_lin(&f, &m1), bb, Rational::new())
        }
        (true, false) => {
            // f/(1−y), f = (1+y)^p: f = f(1) + (y−1) h ⇒ f/(1−y) = f(1)/(1−y) − h
            let f = upow_lin(1, 1, p as u32);
            let cc = ueval(&f, &one);
            let h: UPoly = udiv_lin(&f, &one).into_iter().map(|v| -v).collect();
            (h, Rational::new(), cc)
        }
        (false, false) => (vec![], Rational::from((1, 2)), Rational::from((1, 2))),
    }
}

/// `Y = ∫₀¹ x^p (1−x)^q j_s(x) dx` for `p, q, s ≥ −1`, as a closed form.
fn y_integral(p: i32, q: i32, s: i32) -> Closed {
    let (mut e, mut b, mut c) = decompose(p, q);
    let (e2, b2, c2) = decompose(q, p);
    uadd(&mut e, &e2, &Rational::from(1));
    b += b2;
    c += c2;
    let mut out = Closed::zero();
    if s >= 0 {
        let n = (s + 1) as u32;
        let inv_n = Rational::from((1, n));
        for (k, ek) in e.iter().enumerate() {
            let k = k as u32;
            let v = Rational::from((1, k + 1)) - Rational::from((1, k + n + 1));
            out.add_term(Basis::One, Rational::from(ek * &inv_n) * v);
        }
        // ∫ j/(1−y) = (1/n) H_n
        let mut hn = Rational::new();
        for i in 1..=n {
            hn += Rational::from((1, i));
        }
        out.add_term(Basis::One, Rational::from(&c * &inv_n) * hn);
        // ∫ j/(1+y) = (1/n)[(1 − (−1)^n) ln2 + ∫ ((−1)^n − y^n)/(1+y)]
        let mut f = vec![Rational::new(); n as usize + 1];
        f[0] = sign(n);
        f[n as usize] = Rational::from(-1);
        let g = udiv_lin(&f, &Rational::from(-1));
        let mut gi = Rational::new();
        for (k, gk) in g.iter().enumerate() {
            gi += Rational::from(gk / (k as u32 + 1));
        }
        let ln2c = Rational::from(1) - sign(n);
        out.add_term(Basis::Ln2, Rational::from(&b * &inv_n) * ln2c);
        out.add_term(Basis::One, Rational::from(&b * &inv_n) * gi);
    } else {
        for (k, ek) in e.iter().enumerate() {
            let k1 = k as u32 + 1;
            out.add_term(Basis::One, Rational::from(ek / (k1 * k1)));
        }
        out.add_term(Basis::PiSq, Rational::from(&c / 6u32));
        out.add_term(Basis::PiSq, Rational::from(&b / 12u32));
    }
    // Y = ½ · 2^{−(p+q)} · ∫₀¹ E(y) j(y) dy
    let e2pq = p + q + 1;
    let f = if e2pq >= 0 {
        Rational::from((1, Integer::from(Integer::u_pow_u(2, e2pq as u32))))
    } else {
        Rational::from(Integer::from(Integer::u_pow_u(2, (-e2pq) as u32)))
    };
    out.scale(&f)
}

// ── unequal exponents with singular powers ───────────────────────────────
//
// For `α ≠ β` the same substitution `r₁ = t x, r₂ = t(1 − x)` gives
// `I = N! ∫₀¹ x^p (1−x)^q j_s(x) c(x)^{−(N+1)} dx` with
// `c(x) = β + (α − β) x > 0` on `[0, 1]` and `N = p + q + s + 2`. With
// `y = 2x − 1` the integrand is a rational function of `y` with poles at
// `y = ±1` (simple, from `p` or `q = −1`) and at `y₀ = −(α+β)/(α−β)`,
// `|y₀| > 1`, times `j(|y|)`. Folding `[−1, 0]` onto `[0, 1]` and expanding
// in partial fractions reduces everything to
//
// * `∫₀¹ u^k j(u) du` — rational;
// * `∫₀¹ (u − r)^{−k} j(u) du` — for `s ≥ 0` rationals and `ln|(1−r)/r|`;
//   for `s = −1` (`j = −ln u`) also `Li₂(1/r)` (`Li₂(±1)` for `r = ±1`).
//
// So the values lie in `Q + Σ Q·ln(q) + Σ Q·Li₂(z)` with rational `q > 0`,
// `|z| < 1`, each enclosed by Arb.

/// Taylor coefficients of `num(u)` at `u = r`: `num(r + h) = Σ c_i h^i`.
fn utaylor(num: &UPoly, r: &Rational) -> UPoly {
    // repeated synthetic division
    let mut rem = num.clone();
    let mut out = Vec::with_capacity(num.len());
    while !rem.is_empty() {
        out.push(ueval(&rem, r));
        rem = udiv_lin(&rem, r);
    }
    out
}

fn umul(a: &UPoly, b: &UPoly) -> UPoly {
    if a.is_empty() || b.is_empty() {
        return vec![];
    }
    let mut r = vec![Rational::new(); a.len() + b.len() - 1];
    for (i, x) in a.iter().enumerate() {
        for (j, y) in b.iter().enumerate() {
            r[i + j] += Rational::from(x * y);
        }
    }
    r
}

/// Quotient of `num` by the monic `den` (the remainder is discarded).
fn udiv_quot(num: &UPoly, den: &UPoly) -> UPoly {
    let dn = den.len() - 1;
    if num.len() <= dn {
        return vec![];
    }
    let mut rem = num.clone();
    let mut q = vec![Rational::new(); num.len() - dn];
    for k in (0..q.len()).rev() {
        let c = rem[k + dn].clone() / &den[dn];
        for (i, d) in den.iter().enumerate() {
            rem[k + i] -= Rational::from(&c * d);
        }
        q[k] = c;
    }
    q
}

/// Partial fractions of `num / Π (u − r)^m` over distinct rational roots:
/// a polynomial part and terms `(r, k, c)` meaning `c/(u − r)^k`.
fn partial_fractions(
    num: &UPoly,
    roots: &[(Rational, u32)],
) -> (UPoly, Vec<(Rational, u32, Rational)>) {
    let mut den: UPoly = vec![Rational::from(1)];
    for (r, m) in roots {
        for _ in 0..*m {
            den = umul(&den, &vec![-r.clone(), Rational::from(1)]);
        }
    }
    let poly = udiv_quot(num, &den);
    let mut parts = Vec::new();
    for (idx, (r, m)) in roots.iter().enumerate() {
        let m = *m as usize;
        // Taylor of num at r, truncated to order m − 1
        let mut g: UPoly = utaylor(num, r);
        g.truncate(m);
        g.resize(m, Rational::new());
        for (jdx, (r2, m2)) in roots.iter().enumerate() {
            if jdx == idx {
                continue;
            }
            // 1/(d + h)^{m2} = d^{−m2} Σ_i (−1)^i C(m2+i−1, i) h^i / d^i
            let d = Rational::from(r - r2);
            let mut ser = vec![Rational::new(); m];
            let dm = rpow(&d, *m2).recip();
            for (i, si) in ser.iter_mut().enumerate() {
                let c = binom(*m2 + i as u32 - 1, i as u32) * sign(i as u32);
                *si = c * &dm / rpow(&d, i as u32);
            }
            let mut prod = umul(&g, &ser);
            prod.truncate(m);
            g = prod;
        }
        for k in 1..=m {
            let c = g[m - k].clone();
            if c != 0 {
                parts.push((r.clone(), k as u32, c));
            }
        }
    }
    (poly, parts)
}

/// `∫₀¹ (u − r)^e du` for an integer `e`, `r ∉ (0, 1)`, and `r ≠ 0, 1`
/// when `e ≤ −1`.
fn prim(acc: &mut Closed, r: &Rational, e: i32, w: &Rational) {
    if e == -1 {
        // ln|(1 − r)/(−r)|
        let x = (Rational::from(1) - r) / Rational::from(-r);
        acc.add_ln(&Rational::from(x.abs_ref()), w.clone());
        return;
    }
    let one_minus = Rational::from(1) - r;
    let minus_r = Rational::from(-r);
    let f = e + 1;
    let pw = |b: &Rational| -> Rational {
        if f >= 0 {
            rpow(b, f as u32)
        } else {
            rpow(b, (-f) as u32).recip()
        }
    };
    let v = (pw(&one_minus) - pw(&minus_r)) / Rational::from(f);
    acc.add_term(Basis::One, v * w);
}

/// `∫₀¹ (u − r)^{−k} j(u) du`, times `w`, for the radial kernel `j` of
/// order `s` (`j = (1 − u^n)/n` with `n = s + 1`, or `−ln u` for `s = −1`).
fn pole_integral(acc: &mut Closed, r: &Rational, k: u32, s: i32, w: &Rational) {
    let k = k as i32;
    if s >= 0 {
        let n = (s + 1) as u32;
        let inv_n = Rational::from((1, n));
        // 1 − u^n = (1 − r^n) − Σ_{i≥1} C(n,i) r^{n−i} (u − r)^i
        let c0 = Rational::from(1) - rpow(r, n);
        if c0 != 0 {
            prim(acc, r, -k, &(c0 * &inv_n * w));
        }
        for i in 1..=n {
            let c = binom(n, i) * rpow(r, n - i) * &inv_n * w;
            prim(acc, r, i as i32 - k, &(-c));
        }
    } else if k == 1 {
        // −∫ ln u/(u − r) du = −Li₂(1/r)
        let z = r.clone().recip();
        acc.add_li2(&z, -w.clone());
    } else {
        // integrate by parts: (1/m) Σ_{i<m} (−r)^{−1−i} ∫ (u − r)^{i−m}, m = k − 1
        let m = (k - 1) as u32;
        let minus_r = Rational::from(-r);
        for i in 0..m {
            let c = rpow(&minus_r, i + 1).recip() / Rational::from(m) * w;
            prim(acc, r, i as i32 - m as i32, &c);
        }
    }
}

/// `∫₀¹ u^k j(u) du`.
fn mono_integral(k: u32, s: i32) -> Rational {
    if s >= 0 {
        let n = (s + 1) as u32;
        (Rational::from((1, k + 1)) - Rational::from((1, k + n + 1))) / Rational::from(n)
    } else {
        Rational::from((1, (k + 1) * (k + 1)))
    }
}

/// `K = ∫₀¹ (1+u)^a (1−u)^b (u − w)^{−m} j(u) du`, `a, b ≥ −1`, `|w| > 1`.
fn k_fold(a: i32, b: i32, m: u32, w: &Rational, s: i32) -> Closed {
    // (1−u)^b = (−1)^b (u − 1)^b
    let mut num = umul(
        &upow_lin(1, 1, a.max(0) as u32),
        &upow_lin(-1, 1, b.max(0) as u32),
    );
    if b.rem_euclid(2) == 1 {
        num = num.into_iter().map(|v| -v).collect();
    }
    let mut roots = vec![(w.clone(), m)];
    if a < 0 {
        roots.push((Rational::from(-1), 1));
    }
    if b < 0 {
        roots.push((Rational::from(1), 1));
    }
    let (poly, parts) = partial_fractions(&num, &roots);
    let mut out = Closed::zero();
    for (k, c) in poly.iter().enumerate() {
        out.add_term(Basis::One, Rational::from(c * &mono_integral(k as u32, s)));
    }
    for (r, k, c) in &parts {
        pole_integral(&mut out, r, *k, s, c);
    }
    out
}

/// `∫₀¹ x^p (1−x)^q j_s(x) (β + (α−β)x)^{−(N+1)} dx`, `N = p + q + s + 2`,
/// for `α ≠ β` (both positive) and `p, q, s ≥ −1`.
fn y_unequal(p: i32, q: i32, s: i32, alpha: &Rational, beta: &Rational) -> Closed {
    let m = (p + q + s + 3) as u32;
    let kappa = Rational::from(alpha - beta) / 2u32;
    let y0 = -Rational::from(alpha + beta) / Rational::from(alpha - beta);
    let first = k_fold(p, q, m, &y0, s);
    let second = k_fold(q, p, m, &Rational::from(-&y0), s);
    let total = first.add(&second.scale(&sign(m)));
    let e2 = p + q + 1;
    let f2 = if e2 >= 0 {
        Rational::from((1, Integer::from(Integer::u_pow_u(2, e2 as u32))))
    } else {
        Rational::from(Integer::from(Integer::u_pow_u(2, (-e2) as u32)))
    };
    total.scale(&(f2 / rpow(&kappa, m)))
}

#[derive(Clone, Copy)]
enum Which {
    Form,
    H2,
}

/// Add `w · ∫ p e^{−α r₁ − β r₂} r₁ r₂ r₁₂` (the measure included here).
fn integrate(
    acc: &mut Closed,
    p: &Poly,
    a: &Rational,
    b: &Rational,
    w: &Rational,
    which: Which,
) -> Result<()> {
    for (m, q) in &p.terms {
        let (pe, qe, se) = (m[0] + 1, m[1] + 1, m[2] + 1);
        let coef = Rational::from(q * w);
        if pe >= 0 && qe >= 0 && se >= 0 {
            let v = i_region(pe as u32, qe as u32, se as u32, a, b);
            acc.add_term(Basis::One, coef * v);
            continue;
        }
        let integrable = pe >= -1 && qe >= -1 && se >= -1 && pe + qe + se + 2 >= 0;
        if !integrable {
            return Err(match which {
                Which::Form => EnergyBoundError::Divergent {
                    what: "an integrand is not integrable at a coalescence point".into(),
                },
                Which::H2 => EnergyBoundError::NotInOperatorDomain {
                    what: "(H psi)^2 is not integrable at a coalescence point".into(),
                },
            });
        }
        let nn = (pe + qe + se + 2) as u32;
        if a != b {
            let y = y_unequal(pe, qe, se, a, b);
            *acc = acc.add(&y.scale(&(coef * fact(nn))));
            continue;
        }
        let scale = coef * fact(nn) / rpow(a, nn + 1);
        let y = y_integral(pe, qe, se);
        *acc = acc.add(&y.scale(&scale));
    }
    Ok(())
}

/// Exact moments for a Hylleraas-coordinate trial.
pub(crate) fn hylleraas(
    pool: &ExprPool,
    psi: ExprId,
    vars: &[ExprId],
    potential: ExprId,
    kp: &Rational,
    want_h2: bool,
) -> Result<ExactParts> {
    let terms = parse_terms(pool, psi, vars, 1)?;
    let parser = Parser { pool, vars };
    let v = parser
        .ratfn(potential)
        .map_err(nif)?
        .to_laurent()
        .ok_or_else(|| nif("the potential is not a Laurent polynomial in r1, r2, r12"))?;
    let mut ab = Vec::new();
    for t in &terms {
        let mut a = Rational::new();
        let mut b = Rational::new();
        for (m, q) in &t.l.terms {
            match (m[0], m[1], m[2]) {
                (1, 0, 0) => a = -q.clone(),
                (0, 1, 0) => b = -q.clone(),
                _ => {
                    return Err(nif(
                        "the exponent of a Hylleraas trial must be -a r1 - b r2 (no r12 and no constant term)",
                    ))
                }
            }
        }
        ab.push((a, b));
    }
    let n = 3;
    let half = Rational::from((1, 2));
    // c1 = (r1² − r2² + r12²)/(2 r1 r12),  c2 = (r2² − r1² + r12²)/(2 r2 r12)
    let mut c1 = Poly::zero(n);
    c1.add_term(vec![1, 0, -1], half.clone());
    c1.add_term(vec![-1, 2, -1], -half.clone());
    c1.add_term(vec![-1, 0, 1], half.clone());
    let mut c2 = Poly::zero(n);
    c2.add_term(vec![0, 1, -1], half.clone());
    c2.add_term(vec![2, -1, -1], -half.clone());
    c2.add_term(vec![0, -1, 1], half.clone());
    let two = Rational::from(2);
    let mono = |m: Vec<i32>, q: &Rational| Poly::monomial(m, q.clone());
    let two_over_r1 = mono(vec![-1, 0, 0], &two);
    let two_over_r2 = mono(vec![0, -1, 0], &two);
    let two_over_r12 = mono(vec![0, 0, -1], &two);

    struct D {
        d1: Poly,
        d2: Poly,
        d12: Poly,
        h: Poly,
    }
    let mut ds = Vec::new();
    for (t, (a, b)) in terms.iter().zip(&ab) {
        let p = &t.p;
        let d1 = p.deriv(0).sub(&p.scale(a));
        let d2 = p.deriv(1).sub(&p.scale(b));
        let d12 = p.deriv(2);
        let h = if want_h2 {
            let d11 = d1.deriv(0).sub(&d1.scale(a));
            let d22 = d2.deriv(1).sub(&d2.scale(b));
            let d1212 = d12.deriv(2);
            let d1_12 = d1.deriv(2);
            let d2_12 = d2.deriv(2);
            let lap1 = d11
                .add(&two_over_r1.mul(&d1))
                .add(&d1212)
                .add(&two_over_r12.mul(&d12))
                .add(&c1.mul(&d1_12).scale(&two));
            let lap2 = d22
                .add(&two_over_r2.mul(&d2))
                .add(&d1212)
                .add(&two_over_r12.mul(&d12))
                .add(&c2.mul(&d2_12).scale(&two));
            lap1.add(&lap2).scale(&(-kp.clone())).add(&v.mul(p))
        } else {
            Poly::zero(n)
        };
        ds.push(D { d1, d2, d12, h });
    }
    let mut norm = Closed::zero();
    let mut kin = Closed::zero();
    let mut pot = Closed::zero();
    let mut h2 = Closed::zero();
    for k in 0..terms.len() {
        for l in k..terms.len() {
            let w = Rational::from(if k == l { 1 } else { 2 });
            let a = Rational::from(&ab[k].0 + &ab[l].0);
            let b = Rational::from(&ab[k].1 + &ab[l].1);
            if a <= 0 || b <= 0 {
                return Err(EnergyBoundError::Divergent {
                    what: "the trial does not decay in both r1 and r2".into(),
                });
            }
            let pp = terms[k].p.mul(&terms[l].p);
            integrate(&mut norm, &pp, &a, &b, &w, Which::Form)?;
            let (x, y) = (&ds[k], &ds[l]);
            let t =
                x.d1.mul(&y.d1)
                    .add(&x.d2.mul(&y.d2))
                    .add(&x.d12.mul(&y.d12).scale(&two))
                    .add(&c1.mul(&x.d1.mul(&y.d12).add(&x.d12.mul(&y.d1))))
                    .add(&c2.mul(&x.d2.mul(&y.d12).add(&x.d12.mul(&y.d2))));
            integrate(&mut kin, &t, &a, &b, &Rational::from(&w * kp), Which::Form)?;
            integrate(&mut pot, &v.mul(&pp), &a, &b, &w, Which::Form)?;
            if want_h2 {
                integrate(&mut h2, &x.h.mul(&y.h), &a, &b, &w, Which::H2)?;
            }
        }
    }
    let mut assumptions = vec![
        "psi in the form domain: psi^2, |grad psi|^2 and V psi^2 integrable (checked monomial by monomial in triangle coordinates)".to_string(),
        "two particles of equal mass m; the bound is on the lowest L = 0 level, which for helium-like V is the unrestricted ground state (it is positive, hence L = 0 and exchange-symmetric)".to_string(),
    ];
    if want_h2 {
        assumptions.push("psi in the operator domain: H psi computed pointwise in (r1, r2, r12); the coalescence singularities of the Laplacian (2/r, 2/r12) are locally integrable in R^3 and carry no delta terms, and (H psi)^2 is integrable (checked)".into());
    }
    Ok(ExactParts {
        norm,
        kin,
        pot,
        h2: want_h2.then_some(h2),
        log: vec![
            format!(
                "parsed psi(r1, r2, r12) as {} term(s) P_k exp(-a_k r1 - b_k r2); V as a Laurent polynomial",
                terms.len()
            ),
            "kinetic term (1/2m)(|grad_1 psi|^2 + |grad_2 psi|^2) with grad_i in Hylleraas coordinates: psi_1^2 + psi_2^2 + 2 psi_12^2 + 2 c1 psi_1 psi_12 + 2 c2 psi_2 psi_12, c1 = (r1^2 - r2^2 + r12^2)/(2 r1 r12)".into(),
            "integrals over the triangle |r1 - r2| <= r12 <= r1 + r2 in closed form (finite incomplete-gamma sums; for equal exponents the t = r1 + r2, x = r1/t reduction, values in Q + Q ln2 + Q pi^2); the factor 8 pi^2 cancels".into(),
        ],
        assumptions,
    })
}

/// `∫ p e^{−α r₁ − β r₂} r₁ r₂ r₁₂ dr₁ dr₂ dr₁₂` over the triangle (the
/// `8π²` dropped) for a polynomial `p` with non-negative exponents and
/// `α, β > 0`: an exact rational.
pub(crate) fn triangle_integral(p: &Poly, a: &Rational, b: &Rational) -> Option<Rational> {
    if *a <= 0 || *b <= 0 || p.terms.keys().any(|m| m.iter().any(|&e| e < 0)) {
        return None;
    }
    let mut acc = Closed::zero();
    integrate(&mut acc, p, a, b, &Rational::from(1), Which::Form).ok()?;
    if acc.0.keys().any(|k| *k != Basis::One) {
        return None;
    }
    Some(acc.0.get(&Basis::One).cloned().unwrap_or_default())
}

/// Whether `ψ(r₁, r₂, r₁₂) = ψ(r₂, r₁, r₁₂)` identically, decided on the
/// parsed `Σ P_k e^{−a_k r₁ − b_k r₂}` form (exact: the parse is canonical).
pub(crate) fn exchange_symmetric(pool: &ExprPool, psi: ExprId, vars: &[ExprId]) -> Option<bool> {
    let terms = parse_terms(pool, psi, vars, 1).ok()?;
    let swap = |p: &Poly| -> Poly {
        let mut out = Poly::zero(p.n);
        for (m, q) in &p.terms {
            let mut m2 = m.clone();
            m2.swap(0, 1);
            out.add_term(m2, q.clone());
        }
        out
    };
    let mut a: std::collections::BTreeMap<Poly, Poly> = std::collections::BTreeMap::new();
    let mut b: std::collections::BTreeMap<Poly, Poly> = std::collections::BTreeMap::new();
    for t in &terms {
        let e = a.entry(t.l.clone()).or_insert_with(|| Poly::zero(3));
        *e = e.add(&t.p);
        let e = b.entry(swap(&t.l)).or_insert_with(|| Poly::zero(3));
        *e = e.add(&swap(&t.p));
    }
    a.retain(|_, v| !v.is_zero());
    b.retain(|_, v| !v.is_zero());
    Some(a == b)
}

#[cfg(test)]
pub(crate) fn test_i_region(p: u32, q: u32, s: u32, a: &Rational, b: &Rational) -> Rational {
    i_region(p, q, s, a, b)
}

#[cfg(test)]
pub(crate) fn test_y_unequal(p: i32, q: i32, s: i32, a: &Rational, b: &Rational) -> Closed {
    y_unequal(p, q, s, a, b)
}

#[cfg(test)]
pub(crate) fn test_y(p: i32, q: i32, s: i32) -> Closed {
    y_integral(p, q, s)
}
