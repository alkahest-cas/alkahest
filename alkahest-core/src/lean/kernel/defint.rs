//! Reflective-kernel certificates for **definite** integrals
//! (mirror of `lean/Alkahest/Kernel/DefInt.lean`).
//!
//! The certificate states `∫ x in a..b, f = F b - F a` and proves it with
//! `defint_sound (by decide +kernel)`. The checker `checkDefInt` reuses
//! `checkIntegral` for `F' = f`, requires `f` to be differentiable (hence
//! continuous) wherever the side conditions hold, and proves every side
//! condition that mentions the integration variable on **all** of `[a, b]`
//! with rational interval enclosures over a subdivision this module computes.
//!
//! Everything here mirrors the Lean checker exactly (the same enclosure
//! formulas, the same `expN`, the same Newton steps for `√`), so a subdivision
//! this module accepts is one the kernel accepts. The Lean side is the only
//! thing trusted; a mismatch can only make a certificate fail to check.

use std::fmt::Write as _;

use rug::ops::Pow;
use rug::{Integer, Rational};

use super::{
    conv_for, dconds, deriv, finish, implied, kernel_header, prove_identity,
    respell_rational_powers, Cond, IntegrationCertWithheld, KernelCheckMode, AE, R,
    WITHHELD_CONSTANT_SIGN, WITHHELD_EMPTY_DOMAIN, WITHHELD_UNSUPPORTED_NODE,
};
use crate::kernel::{ExprData, ExprId, ExprPool};

/// An endpoint is `±∞`: the interval FTC does not apply (improper integral).
pub const WITHHELD_IMPROPER: IntegrationCertWithheld = "withheld_improper_integral";
/// A side condition fails somewhere on `[a, b]` (a pole of the integrand or
/// of the antiderivative, a log/sqrt argument that changes sign, …): the
/// integrand has an interior or endpoint singularity.
pub const WITHHELD_INTERVAL_SINGULAR: IntegrationCertWithheld = "withheld_interval_singularity";
/// The interval decider could not prove a side condition on `[a, b]` within its
/// subdivision budget (or the condition involves a function it cannot enclose).
pub const WITHHELD_INTERVAL_UNDECIDED: IntegrationCertWithheld = "withheld_interval_undecided";
/// A side condition mixes the integration variable with a parameter, or an
/// endpoint is symbolic while a condition must be proved on `[a, b]`.
pub const WITHHELD_INTERVAL_PARAMETRIC: IntegrationCertWithheld = "withheld_interval_parametric";
/// No antiderivative to certify (`integrate` declined).
pub const WITHHELD_NO_ANTIDERIVATIVE: IntegrationCertWithheld = "withheld_no_antiderivative";

/// Bit budget for any rational the enclosures produce (beyond it the Rust side
/// gives up on that enclosure, so nothing too expensive reaches the kernel).
const MAX_BITS: u32 = 4096;
/// Subdivision limits.
const MAX_DEPTH: u32 = 14;
const MAX_PIECES: usize = 256;

// ===========================================================================
// Variables
// ===========================================================================

/// `AExpr.freeOf0`: `var 0` does not occur.
fn free_of0(e: &AE) -> bool {
    match e {
        AE::Var(i) => *i != 0,
        AE::Zero | AE::One | AE::Lit(_) | AE::Pi => true,
        AE::Add(a, b) | AE::Sub(a, b) | AE::Mul(a, b) | AE::Div(a, b) => free_of0(a) && free_of0(b),
        AE::Neg(a) | AE::Inv(a) | AE::Pow(a, _) | AE::App(_, a) => free_of0(a),
    }
}

/// Some `var j` with `j ≥ 1` (a parameter) occurs.
fn has_param(e: &AE) -> bool {
    match e {
        AE::Var(i) => *i != 0,
        AE::Zero | AE::One | AE::Lit(_) | AE::Pi => false,
        AE::Add(a, b) | AE::Sub(a, b) | AE::Mul(a, b) | AE::Div(a, b) => {
            has_param(a) || has_param(b)
        }
        AE::Neg(a) | AE::Inv(a) | AE::Pow(a, _) | AE::App(_, a) => has_param(a),
    }
}

fn cond_exprs(c: &Cond) -> Vec<&R> {
    match c {
        Cond::Ne(e) | Cond::Pos(e) | Cond::Nonneg(e) => vec![e],
        Cond::Lt(a, b) => vec![a, b],
    }
}

// ===========================================================================
// Rational interval enclosures (mirror of `encl`)
// ===========================================================================

type Iv = (Rational, Rational);

fn small(q: &Rational) -> bool {
    q.numer().significant_bits() <= MAX_BITS && q.denom().significant_bits() <= MAX_BITS
}

fn ok(i: Iv) -> Option<Iv> {
    (small(&i.0) && small(&i.1)).then_some(i)
}

fn rmin(a: Rational, b: Rational) -> Rational {
    // Lean's `min a b = if a ≤ b then a else b`.
    if a <= b {
        a
    } else {
        b
    }
}

fn rmax(a: Rational, b: Rational) -> Rational {
    if a <= b {
        b
    } else {
        a
    }
}

fn qpow(q: &Rational, n: u32) -> Rational {
    Rational::from((q.numer().clone().pow(n), q.denom().clone().pow(n)))
}

/// `Ival.mul`.
fn iv_mul(i: &Iv, j: &Iv) -> Iv {
    let p1 = Rational::from(&i.0 * &j.0);
    let p2 = Rational::from(&i.0 * &j.1);
    let p3 = Rational::from(&i.1 * &j.0);
    let p4 = Rational::from(&i.1 * &j.1);
    (
        rmin(rmin(p1.clone(), p2.clone()), rmin(p3.clone(), p4.clone())),
        rmax(rmax(p1, p2), rmax(p3, p4)),
    )
}

/// `Ival.inv`.
fn iv_inv(i: &Iv) -> Option<Iv> {
    if i.0 > 0 || i.1 < 0 {
        Some((i.1.clone().recip(), i.0.clone().recip()))
    } else {
        None
    }
}

/// `Ival.sq`.
fn iv_sq(i: &Iv) -> Iv {
    let a = Rational::from(&i.0 * &i.0);
    let b = Rational::from(&i.1 * &i.1);
    if i.0 >= 0 {
        (a, b)
    } else if i.1 <= 0 {
        (b, a)
    } else {
        (Rational::new(), rmax(a, b))
    }
}

/// `Ival.pow`.
fn iv_pow(i: &Iv, n: u32) -> Iv {
    if n % 2 == 0 {
        let s = iv_sq(i);
        (qpow(&s.0, n / 2), qpow(&s.1, n / 2))
    } else {
        (qpow(&i.0, n), qpow(&i.1, n))
    }
}

/// `expN t = 2 * (|num t| / den t) + 2`; `None` when it would be huge.
fn exp_n(t: &Rational) -> Option<u32> {
    let q = Integer::from(t.numer().abs_ref()) / t.denom();
    let n = q * 2u32 + 2u32;
    n.to_u32().filter(|&n| n <= 512)
}

/// `expLo`.
fn exp_lo(t: &Rational) -> Option<Rational> {
    let n = exp_n(t)?;
    let s = Rational::from(t / n);
    let one_s = Rational::from(&s + 1u32);
    Some(if one_s >= 0 {
        qpow(&one_s, n)
    } else {
        Rational::new()
    })
}

/// `expHi`.
fn exp_hi(t: &Rational) -> Option<Rational> {
    let n = exp_n(t)?;
    let s = Rational::from(t / n);
    if s < 1 {
        let d = Rational::from(1u32 - &s);
        Some(qpow(&d.recip(), n))
    } else {
        None
    }
}

fn pi_lo() -> Rational {
    Rational::from((3141592, 1000000))
}

fn pi_hi() -> Rational {
    Rational::from((3141593, 1000000))
}

/// `if c then v else d` (the Lean enclosures' guarded candidates).
fn cand(c: bool, v: impl FnOnce() -> Rational, d: i32) -> Rational {
    if c {
        v()
    } else {
        Rational::from(d)
    }
}

/// `sinEncl`.
fn sin_encl(i: &Iv) -> Iv {
    let (pl, ph) = (pi_lo(), pi_hi());
    let (l, u) = (&i.0, &i.1);
    let pl2 = Rational::from(&pl / 2u32);
    let ph2 = Rational::from(&ph / 2u32);
    let near_half = (Rational::from(l - &ph2), Rational::from(u - &pl2));
    let near_mhalf = (Rational::from(l + &pl2), Rational::from(u + &ph2));
    let lo = rmax(
        rmax(Rational::from(-1), 1u32 - iv_sq(&near_half).1 / 2u32),
        rmax(
            cand(*u <= 0, || l.clone(), -1),
            rmax(
                cand(*l >= 0 && *u <= pl2, || Rational::from(l * 2u32) / &ph, -1),
                cand(
                    *l >= ph2 && *u <= pl,
                    || 2u32 - Rational::from(u * 2u32) / &pl,
                    -1,
                ),
            ),
        ),
    );
    let hi = rmin(
        rmin(
            Rational::from(1),
            Rational::from(-1) + iv_sq(&near_mhalf).1 / 2u32,
        ),
        rmin(
            cand(*l >= 0, || u.clone(), 1),
            rmin(
                cand(
                    *l >= Rational::from(-&pl2) && *u <= 0,
                    || Rational::from(u * 2u32) / &ph,
                    1,
                ),
                cand(
                    *l >= Rational::from(-&pl) && *u <= Rational::from(-&ph2),
                    || Rational::from(-2) - Rational::from(l * 2u32) / &pl,
                    1,
                ),
            ),
        ),
    );
    (lo, hi)
}

/// `cosEncl`.
fn cos_encl(i: &Iv) -> Iv {
    let (pl, ph) = (pi_lo(), pi_hi());
    let (l, u) = (&i.0, &i.1);
    let pl2 = Rational::from(&pl / 2u32);
    let ph2 = Rational::from(&ph / 2u32);
    let sq_hi = iv_sq(i).1;
    let lo = rmax(
        Rational::from(-1),
        rmax(
            1u32 - sq_hi / 2u32,
            rmax(
                cand(
                    *l >= 0 && *u <= pl2,
                    || 1u32 - Rational::from(u * 2u32) / &pl,
                    -1,
                ),
                cand(
                    *l >= Rational::from(-&pl2) && *u <= 0,
                    || 1u32 + Rational::from(l * 2u32) / &pl,
                    -1,
                ),
            ),
        ),
    );
    let near_pi = (Rational::from(l - &ph), Rational::from(u - &pl));
    let sq_lo = iv_sq(i).0;
    let quad = cand(
        *l >= Rational::from(-&pl) && *u <= pl,
        || 1u32 - Rational::from(&sq_lo * 2u32) / Rational::from(&ph * &ph),
        1,
    );
    let hi = rmin(
        rmin(
            rmin(
                Rational::from(1),
                Rational::from(-1) + iv_sq(&near_pi).1 / 2u32,
            ),
            quad,
        ),
        rmin(
            cand(
                *l >= ph2 && *u <= pl,
                || 1u32 - Rational::from(l * 2u32) / &ph,
                1,
            ),
            cand(
                *l >= Rational::from(-&pl) && *u <= Rational::from(-&ph2),
                || 1u32 + Rational::from(u * 2u32) / &ph,
                1,
            ),
        ),
    );
    (lo, hi)
}

/// `newton t c = (t / c + c) / 2`.
fn newton(t: &Rational, c: &Rational) -> Rational {
    (Rational::from(t / c) + c) / 2u32
}

/// `sqrtUp`.
fn sqrt_up(t: &Rational) -> Rational {
    let c0 = Rational::from(t + 1u32) / 2u32;
    newton(t, &newton(t, &newton(t, &c0)))
}

/// `fnEncl`.
fn fn_encl(f: super::KFn, i: &Iv) -> Option<Iv> {
    use super::KFn;
    let q = |n: i32| Rational::from(n);
    match f {
        KFn::Exp => {
            let hi = exp_hi(&i.1)?;
            Some((exp_lo(&i.0)?, hi))
        }
        KFn::Log | KFn::Logabs => {
            if i.0 > 0 {
                Some((1u32 - i.0.clone().recip(), Rational::from(&i.1 - 1u32)))
            } else if i.1 < 0 {
                Some((1u32 + i.1.clone().recip(), Rational::from(-&i.0) - 1u32))
            } else {
                None
            }
        }
        KFn::Sqrt => {
            let lo = if i.0 > 0 {
                Rational::from(&i.0 / &sqrt_up(&i.0))
            } else {
                Rational::new()
            };
            let hi = if i.1 >= 0 {
                sqrt_up(&i.1)
            } else {
                Rational::new()
            };
            Some((lo, hi))
        }
        KFn::Sin => Some(sin_encl(i)),
        KFn::Cos => Some(cos_encl(i)),
        KFn::Tanh => Some((q(-1), q(1))),
        KFn::Atan | KFn::Asin => Some((q(-2), q(2))),
        KFn::Acos => Some((q(0), q(4))),
        KFn::Tan => {
            let c = iv_inv(&cos_encl(i))?;
            Some(iv_mul(&sin_encl(i), &c))
        }
        // Special functions: only on `[l, u] ⊆ [0, ∞)` (`fnEncl`'s integral bounds).
        KFn::Erf | KFn::Erfc | KFn::Erfi if i.0 < 0 => None,
        KFn::Erf | KFn::Erfc => {
            let (sp_lo, sp_hi) = (
                Rational::from((17724, 10000)),
                Rational::from((17725, 10000)),
            );
            let sq = Rational::from(-Rational::from(&i.0 * &i.0));
            let lo = Rational::from(&i.0 * 2u32) * exp_lo(&sq)? / sp_hi;
            let hi = Rational::from(&i.1 * 2u32) / sp_lo;
            Some(if f == KFn::Erf {
                (lo, hi)
            } else {
                (1u32 - hi, 1u32 - lo)
            })
        }
        KFn::Erfi => {
            let (sp_lo, sp_hi) = (
                Rational::from((17724, 10000)),
                Rational::from((17725, 10000)),
            );
            let h = exp_hi(&Rational::from(&i.1 * &i.1))?;
            Some((
                Rational::from(&i.0 * 2u32) / sp_hi,
                Rational::from(&i.1 * 2u32) * h / sp_lo,
            ))
        }
        KFn::Root(_) if i.0 < 0 => None,
        KFn::Root(_) => Some((
            if i.0 >= 1 { q(1) } else { i.0.clone() },
            if i.1 <= 1 { q(1) } else { i.1.clone() },
        )),
        KFn::Sinh
        | KFn::Cosh
        | KFn::Arsinh
        | KFn::Si
        | KFn::Ci
        | KFn::Shi
        | KFn::Chi
        | KFn::FresnelS
        | KFn::FresnelC
        | KFn::Ei
        | KFn::Li
        | KFn::Dilog => None,
    }
}

/// `encl lo hi e`.
fn encl(lo: &Rational, hi: &Rational, e: &AE) -> Option<Iv> {
    let out = match e {
        AE::Var(0) => (lo.clone(), hi.clone()),
        AE::Var(_) => return None,
        AE::Zero => (Rational::new(), Rational::new()),
        AE::One => (Rational::from(1), Rational::from(1)),
        AE::Lit(n) => (Rational::from(n), Rational::from(n)),
        AE::Pi => (pi_lo(), pi_hi()),
        AE::Add(a, b) => {
            let (i, j) = (encl(lo, hi, a)?, encl(lo, hi, b)?);
            (i.0 + j.0, i.1 + j.1)
        }
        AE::Sub(a, b) => {
            let (i, j) = (encl(lo, hi, a)?, encl(lo, hi, b)?);
            (i.0 - j.1, i.1 - j.0)
        }
        AE::Mul(a, b) => iv_mul(&encl(lo, hi, a)?, &encl(lo, hi, b)?),
        AE::Div(a, b) => {
            let i = encl(lo, hi, a)?;
            let j = iv_inv(&encl(lo, hi, b)?)?;
            iv_mul(&i, &j)
        }
        AE::Neg(a) => {
            let i = encl(lo, hi, a)?;
            (-i.1, -i.0)
        }
        AE::Inv(a) => iv_inv(&encl(lo, hi, a)?)?,
        AE::Pow(a, n) => iv_pow(&encl(lo, hi, a)?, *n),
        AE::App(f, a) => fn_encl(*f, &encl(lo, hi, a)?)?,
    };
    ok(out)
}

/// `condOn lo hi c`.
fn cond_on(lo: &Rational, hi: &Rational, c: &Cond) -> bool {
    match c {
        Cond::Ne(e) => encl(lo, hi, e).is_some_and(|i| i.0 > 0 || i.1 < 0),
        Cond::Pos(e) => encl(lo, hi, e).is_some_and(|i| i.0 > 0),
        Cond::Nonneg(e) => encl(lo, hi, e).is_some_and(|i| i.0 >= 0),
        Cond::Lt(a, b) => {
            let d = AE::Sub(b.clone(), a.clone());
            encl(lo, hi, &d).is_some_and(|i| i.0 > 0)
        }
    }
}

/// A simple rational strictly between `p < q`, near the midpoint: the dyadic
/// with the smallest denominator found by rounding the midpoint.
fn split_point(p: &Rational, q: &Rational) -> Rational {
    let mid = Rational::from(p + q) / 2u32;
    for k in 0..64u32 {
        let scale = Integer::from(1) << k;
        let scaled = Rational::from(&mid * &scale);
        let fl = Integer::from(scaled.floor_ref());
        let cand = Rational::from((fl, scale));
        if *p < cand && cand < *q {
            return cand;
        }
    }
    mid
}

fn subdivide(x: &[Cond], p: &Rational, q: &Rational, depth: u32, out: &mut Vec<Rational>) -> bool {
    if x.iter().all(|c| cond_on(p, q, c)) {
        out.push(q.clone());
        return true;
    }
    if depth >= MAX_DEPTH || out.len() >= MAX_PIECES || p >= q {
        return false;
    }
    let m = split_point(p, q);
    subdivide(x, p, &m, depth + 1, out) && subdivide(x, &m, q, depth + 1, out)
}

fn q_f64(q: &Rational) -> f64 {
    q.to_f64()
}

fn q_data(q: &Rational, out: &mut String) {
    let n = q.numer();
    if *n >= 0 {
        let _ = write!(out, "(Int.ofNat (nat_lit {n}), nat_lit {})", q.denom());
    } else {
        let _ = write!(
            out,
            "(Int.negSucc (nat_lit {}), nat_lit {})",
            Integer::from(-n) - 1u32,
            q.denom()
        );
    }
}

/// Emit a reflective-kernel certificate for the definite integral
/// `∫ integrand d(var)` from `lower` to `upper`.
///
/// The antiderivative is Alkahest's own (`integrate`, run only when a
/// certificate is requested). The certificate states
/// `∫ x in a..b, f = F b - F a` and proves it by
/// `defint_sound _ (by decide +kernel)` (or `by native_decide` for
/// [`KernelCheckMode::Native`]): `checkDefInt` checks `F' = f`, that `f` is
/// differentiable (so continuous) wherever the side conditions hold, and that
/// every side condition mentioning `x` holds on all of `[a, b]` (rational
/// interval enclosures over a subdivision computed here). Conditions on the
/// parameters only become hypotheses of the theorem.
///
/// Returns the `.lean` source or the reason the kernel path cannot certify it
/// (improper endpoints, an interior singularity, an undecided condition, …);
/// the caller then falls back to [`crate::emit_definite_integration_cert`].
/// Never contains `sorry`.
pub fn emit_definite_kernel_cert(
    integrand: ExprId,
    var: ExprId,
    lower: ExprId,
    upper: ExprId,
    pool: &ExprPool,
    mode: KernelCheckMode,
) -> Result<String, IntegrationCertWithheld> {
    let infinite = |b: ExprId| {
        b == pool.pos_infinity()
            || pool.with(b, |d| match d {
                ExprData::Symbol { name, .. } => name.contains('∞') || name == "oo",
                ExprData::Mul(xs) => xs.contains(&pool.pos_infinity()),
                _ => false,
            })
    };
    if infinite(lower) || infinite(upper) {
        return Err(WITHHELD_IMPROPER);
    }
    let lower = crate::simplify::engine::simplify(lower, pool).value;
    let upper = crate::simplify::engine::simplify(upper, pool).value;
    let antiderivative = crate::integrate::integrate(integrand, var, pool)
        .map_err(|_| WITHHELD_NO_ANTIDERIVATIVE)?
        .value;

    let mut cv = conv_for(var, pool)?;
    let mut memo = std::collections::HashMap::new();
    let big = respell_rational_powers(antiderivative, pool, &mut memo)?;
    let small_f = respell_rational_powers(integrand, pool, &mut memo)?;
    let f_big = cv.conv(big)?;
    let f_small = cv.conv(small_f)?;
    let a_ae = cv.conv(lower)?;
    let b_ae = cv.conv(upper)?;
    if !free_of0(&a_ae) || !free_of0(&b_ae) {
        return Err(WITHHELD_UNSUPPORTED_NODE);
    }
    let names = cv.names.clone();

    // `F' = f`, and every condition `checkDefInt` needs: the domain of `F`, the
    // relations' conditions and the domain of `f` (its continuity).
    let proof = prove_identity(&deriv(&f_big, 0), &f_small)?;
    let mut needed = Vec::new();
    dconds(&f_big, &mut needed);
    needed.extend(proof.conds());
    dconds(&f_small, &mut needed);

    // Split into parameter hypotheses `P` and interval conditions `X`.
    let mut p_hyps: Vec<Cond> = Vec::new();
    let mut x_conds: Vec<Cond> = Vec::new();
    for c in &needed {
        let all: Vec<Cond> = p_hyps.iter().chain(x_conds.iter()).cloned().collect();
        if implied(&all, c) {
            continue;
        }
        let es = cond_exprs(c);
        let mentions_x = es.iter().any(|e| !free_of0(e));
        let params = es.iter().any(|e| has_param(e));
        if mentions_x && params {
            return Err(WITHHELD_INTERVAL_PARAMETRIC);
        }
        if params {
            p_hyps.push(c.clone());
        } else if mentions_x || !c.has_var() {
            x_conds.push(c.clone());
        }
    }
    if p_hyps.iter().any(|c| !c.has_var()) {
        return Err(WITHHELD_CONSTANT_SIGN);
    }
    if !p_hyps.is_empty() {
        const XS: [f64; 8] = [0.37, 0.61, 1.37, 2.3, -0.42, 3.7, -1.7, 5.3];
        let found = (0..XS.len()).any(|i| {
            let mut env = vec![0.0];
            for j in 1..names.len() {
                env.push(XS[(i + j) % XS.len()]);
            }
            p_hyps.iter().all(|c| c.holds(&env))
        });
        if !found {
            return Err(WITHHELD_EMPTY_DOMAIN);
        }
    }

    // The interval decider: a subdivision of a rational interval containing
    // both endpoints on which every condition of `X` is decided.
    let mut pts: Vec<Rational> = Vec::new();
    if !x_conds.is_empty() {
        let zero = Rational::new();
        let (ia, ib) = match (encl(&zero, &zero, &a_ae), encl(&zero, &zero, &b_ae)) {
            (Some(ia), Some(ib)) => (ia, ib),
            _ => return Err(WITHHELD_INTERVAL_PARAMETRIC),
        };
        let lo = rmin(ia.0, ib.0);
        let hi = rmax(ia.1, ib.1);
        // A genuine singularity (a condition false at a sample point of the
        // interval) is reported as such rather than as "undecided".
        let (lf, hf) = (q_f64(&lo), q_f64(&hi));
        let ts: Vec<f64> = (0..=400)
            .map(|k| lf + (hf - lf) * (k as f64) / 400.0)
            .collect();
        let singular = ts.iter().any(|&t| x_conds.iter().any(|c| !c.holds(&[t])))
            // a nonvanishing condition whose expression changes sign has a zero
            || x_conds.iter().any(|c| match c {
                Cond::Ne(e) => ts.windows(2).any(|w| {
                    let (u, v) = (e.eval(&[w[0]]), e.eval(&[w[1]]));
                    u.is_finite() && v.is_finite() && u * v < 0.0
                }),
                _ => false,
            });
        pts.push(lo.clone());
        if !subdivide(&x_conds, &lo, &hi, 0, &mut pts) {
            return Err(if singular {
                WITHHELD_INTERVAL_SINGULAR
            } else {
                WITHHELD_INTERVAL_UNDECIDED
            });
        }
    }

    // Binders: the parameters and the hypotheses `P` (the integration variable
    // is bound by the integral itself).
    let mut binders = String::new();
    for p in &names[1..] {
        let _ = write!(binders, " ({p} : ℝ)");
    }
    for (i, h) in p_hyps.iter().enumerate() {
        let _ = write!(binders, " (h{} : {})", i + 1, h.lean(&names));
    }
    let cond_list = |cs: &[Cond]| {
        let mut s = String::from("[");
        for (i, c) in cs.iter().enumerate() {
            if i > 0 {
                s.push_str(", ");
            }
            c.data(&mut s);
        }
        s.push(']');
        s
    };
    let hproof = if p_hyps.is_empty() {
        "trivial".to_string()
    } else {
        let mut s = String::from("⟨");
        for i in 0..p_hyps.len() {
            let _ = write!(s, "h{}, ", i + 1);
        }
        s.push_str("trivial⟩");
        s
    };
    let mut pts_data = String::from("[");
    for (i, q) in pts.iter().enumerate() {
        if i > 0 {
            pts_data.push_str(", ");
        }
        q_data(q, &mut pts_data);
    }
    pts_data.push(']');
    let (decide, trust) = match mode {
        KernelCheckMode::Kernel => (
            "by decide +kernel",
            "the Lean kernel evaluates the checker (`decide +kernel`)",
        ),
        KernelCheckMode::Native => (
            "by native_decide",
            "the checker is compiled and run natively (`native_decide`: trusts the compiler)",
        ),
    };
    let x = &names[0];
    // A constant integrand does not mention the binder (`unusedVariables`).
    let binder = if free_of0(&f_small) { "_" } else { x.as_str() };
    let a_lean = a_ae.lean_string(&names);
    let b_lean = b_ae.lean_string(&names);
    // `F` at an endpoint: the endpoint's spelling in place of `x`. A spelling
    // that is one ascription `(t : ℝ)` drops it, since the renderer ascribes
    // every variable (`(t : ℝ)`, not `((t : ℝ) : ℝ)`).
    let at = |end: &str| {
        let mut nm = names.clone();
        nm[0] = end
            .strip_prefix('(')
            .and_then(|r| r.strip_suffix(" : ℝ)"))
            .filter(|t| !t.contains([' ', '(', ')']))
            .unwrap_or(end)
            .to_string();
        f_big.lean_string(&nm)
    };
    let interval_note = if x_conds.is_empty() {
        "no side condition depends on the integration variable".to_string()
    } else {
        format!(
            "the side conditions on `{x}` are proved on [a, b] by rational interval \
             enclosures over {} piece(s)",
            pts.len() - 1
        )
    };
    finish(format!(
        "{}-- ∫ {x} in {}..{}, {} = F({}) - F({}),  F = {}\n\
         -- Certified by the Alkahest reflective kernel: `defint_sound` (proved in\n\
         -- `Alkahest.Kernel.DefInt` from Mathlib's interval FTC) turns\n\
         -- `checkDefInt P X F f A B w pts = true` into the statement; {interval_note};\n\
         -- {trust}.\n\
         open Alkahest.Kernel in\n\
         theorem alkahest_definite_integral{binders} :\n    \
         ∫ {binder} in ({a_lean})..({b_lean}), {} = {} - {} :=\n  \
         defint_sound (P := {})\n    \
         (X := {})\n    \
         (F := {})\n    \
         (f := {})\n    \
         (A := {}) (B := {})\n    \
         (w := {})\n    \
         (pts := {pts_data})\n    \
         ({decide}) [{}] {hproof}\n",
        kernel_header(),
        pool.display(lower),
        pool.display(upper),
        pool.display(integrand),
        pool.display(upper),
        pool.display(lower),
        pool.display(antiderivative),
        f_small.lean_string(&names),
        at(&b_lean),
        at(&a_lean),
        cond_list(&p_hyps),
        cond_list(&x_conds),
        f_big.data_string(),
        f_small.data_string(),
        a_ae.data_string(),
        b_ae.data_string(),
        proof.data(),
        names[1..].join(", "),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::Domain;

    fn q(n: i64, d: u64) -> Rational {
        Rational::from((n, d))
    }

    #[test]
    fn enclosures_decide_simple_conditions() {
        let x = super::super::rc(AE::Var(0));
        // x ≠ 0 on [1, 2]
        assert!(cond_on(&q(1, 1), &q(2, 1), &Cond::Ne(x.clone())));
        // ... but not on [-1, 1]
        assert!(!cond_on(&q(-1, 1), &q(1, 1), &Cond::Ne(x.clone())));
        // 2 - x² > 0 on [0, 1]
        let two = super::super::rc(AE::Lit(Integer::from(2)));
        let x2 = super::super::rc(AE::Pow(x.clone(), 2));
        assert!(cond_on(
            &q(0, 1),
            &q(1, 1),
            &Cond::Pos(super::super::rc(AE::Sub(two, x2)))
        ));
        // exp(x) - 1 > 0 on [1/10, 3]
        let e = super::super::rc(AE::App(super::super::KFn::Exp, x.clone()));
        let em1 = super::super::rc(AE::Sub(e, super::super::rc(AE::One)));
        assert!(cond_on(&q(1, 10), &q(3, 1), &Cond::Pos(em1)));
    }

    #[test]
    fn special_function_enclosures_on_nonnegative_intervals() {
        use super::super::{rc, KFn};
        let x = rc(AE::Var(0));
        let erf = rc(AE::App(KFn::Erf, x.clone()));
        // erf x > 0 on [1/2, 2] (from 2/√π · l · e^{-l²}); no enclosure across 0.
        assert!(cond_on(&q(1, 2), &q(2, 1), &Cond::Pos(erf.clone())));
        assert!(!cond_on(&q(-1, 1), &q(1, 1), &Cond::Ne(erf)));
        // x^(1/3) - 1/2 > 0 on [1, 4] (`root` lies between `min t 1` and `max t 1`).
        let root = rc(AE::App(KFn::Root(3), x));
        let half = rc(AE::Div(rc(AE::One), rc(AE::Lit(Integer::from(2)))));
        assert!(cond_on(
            &q(1, 1),
            &q(4, 1),
            &Cond::Pos(rc(AE::Sub(root, half)))
        ));
    }

    #[test]
    fn subdivision_splits_until_decided() {
        // 3 - x·x > 0 on [0, 3/2]: one piece is not enough for the product
        // enclosure, two are.
        let x = super::super::rc(AE::Var(0));
        let c = Cond::Pos(super::super::rc(AE::Sub(
            super::super::rc(AE::Lit(Integer::from(3))),
            super::super::rc(AE::Mul(x.clone(), x)),
        )));
        let mut out = vec![q(0, 1)];
        assert!(subdivide(&[c], &q(0, 1), &q(3, 2), 0, &mut out));
        assert_eq!(out.first(), Some(&q(0, 1)));
        assert_eq!(out.last(), Some(&q(3, 2)));
    }

    fn emit(
        f: impl Fn(&ExprPool, ExprId) -> (ExprId, ExprId, ExprId),
    ) -> Result<String, &'static str> {
        let pool = ExprPool::new();
        let x = pool.symbol("x", Domain::Real);
        let (g, a, b) = f(&pool, x);
        emit_definite_kernel_cert(g, x, a, b, &pool, KernelCheckMode::Kernel)
    }

    #[test]
    fn polynomial_needs_no_interval() {
        let src =
            emit(|p, x| (p.pow(x, p.integer(2)), p.integer(0), p.integer(1))).expect("certificate");
        assert!(src.contains("defint_sound"), "{src}");
        assert!(src.contains("(X := [])"), "{src}");
        assert!(src.contains("(pts := [])"), "{src}");
        assert!(src.contains("by decide +kernel"), "{src}");
        assert!(!src.contains("sorry"), "{src}");
    }

    #[test]
    fn reciprocal_on_a_positive_interval() {
        let src = emit(|p, x| (p.pow(x, p.integer(-1)), p.integer(1), p.integer(2)))
            .expect("certificate");
        assert!(src.contains("(X := [(.ne (.var (nat_lit 0)))])"), "{src}");
        assert!(
            src.contains("pts := [(Int.ofNat (nat_lit 1), nat_lit 1)"),
            "{src}"
        );
    }

    #[test]
    fn interior_pole_is_refused() {
        let r = emit(|p, x| (p.pow(x, p.integer(-1)), p.integer(-1), p.integer(1)));
        assert_eq!(r.unwrap_err(), WITHHELD_INTERVAL_SINGULAR);
    }

    #[test]
    fn improper_endpoint_is_refused() {
        let r = emit(|p, x| {
            let e = p.func("exp", vec![p.mul(vec![p.integer(-1), x])]);
            (e, p.integer(0), p.pos_infinity())
        });
        assert_eq!(r.unwrap_err(), WITHHELD_IMPROPER);
    }

    #[test]
    fn symbolic_endpoint_without_conditions() {
        let src = emit(|p, x| {
            let y = p.symbol("y", Domain::Real);
            (p.func("cos", vec![x]), p.integer(0), y)
        })
        .expect("certificate");
        assert!(
            src.contains("theorem alkahest_definite_integral (y : ℝ) :"),
            "{src}"
        );
        assert!(src.contains("[y] trivial"), "{src}");
    }

    #[test]
    fn symbolic_endpoint_with_conditions_is_refused() {
        let r = emit(|p, x| {
            let y = p.symbol("y", Domain::Real);
            (p.pow(x, p.integer(-1)), p.integer(1), y)
        });
        assert_eq!(r.unwrap_err(), WITHHELD_INTERVAL_PARAMETRIC);
    }
}
