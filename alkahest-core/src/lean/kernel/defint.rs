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
    conv_for, dconds, deriv, finish, implied, kernel_header, prove_identity, rc,
    respell_rational_powers, sign_of, Cond, IntegrationCertWithheld, KFn, KernelCheckMode, AE, R,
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

/// `turns I`: whole turns `k` (from the midpoint) to shift by before `sin`/`cos`.
fn turns(i: &Iv) -> Integer {
    let q = Rational::from(&i.0 + &i.1) / (pi_lo() * 4u32) + Rational::from((1, 2));
    // `q.num / q.den` in Lean is `Int.div` (Euclidean): the floor for a positive divisor.
    q.numer().clone().div_rem_floor(q.denom().clone()).0
}

/// `Ival.shift I k`.
fn iv_shift(i: &Iv, k: &Integer) -> Iv {
    let two_k = Rational::from(k * Integer::from(2));
    if *k >= 0 {
        (
            &i.0 - Rational::from(&two_k * &pi_hi()),
            &i.1 - Rational::from(&two_k * &pi_lo()),
        )
    } else {
        (
            &i.0 - Rational::from(&two_k * &pi_lo()),
            &i.1 - Rational::from(&two_k * &pi_hi()),
        )
    }
}

/// `arsinhEncl`.
fn arsinh_encl(i: &Iv) -> Iv {
    let lo = if i.0 >= 0 {
        &i.0 / Rational::from(&i.0 + 1u32)
    } else {
        Rational::from(&i.0 * 2u32)
    };
    let hi = if i.1 <= 0 {
        &i.1 / Rational::from(1u32 - &i.1)
    } else {
        Rational::from(&i.1 * 2u32)
    };
    (lo, hi)
}

/// `coshEncl`.
fn cosh_encl(i: &Iv) -> Option<Iv> {
    let (a, b) = (exp_hi(&i.0)?, exp_hi(&Rational::from(-&i.0))?);
    let (c, d) = (exp_hi(&i.1)?, exp_hi(&Rational::from(-&i.1))?);
    let lo = if i.0 >= 0 {
        (exp_lo(&i.0)? + exp_lo(&Rational::from(-&i.0))?) / 2u32
    } else if i.1 <= 0 {
        (exp_lo(&i.1)? + exp_lo(&Rational::from(-&i.1))?) / 2u32
    } else {
        Rational::from(1)
    };
    Some((lo, rmax((a + b) / 2u32, (c + d) / 2u32)))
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
        KFn::Sin => Some(sin_encl(&iv_shift(i, &turns(i)))),
        KFn::Cos => Some(cos_encl(&iv_shift(i, &turns(i)))),
        KFn::Sinh => {
            let h = exp_hi(&i.1)?;
            let k = exp_hi(&Rational::from(-&i.0))?;
            Some((
                (exp_lo(&i.0)? - k) / 2u32,
                (h - exp_lo(&Rational::from(-&i.1))?) / 2u32,
            ))
        }
        KFn::Cosh => cosh_encl(i),
        KFn::Arsinh => Some(arsinh_encl(i)),
        KFn::Tanh => Some((q(-1), q(1))),
        KFn::Atan | KFn::Asin => Some((q(-2), q(2))),
        KFn::Acos => Some((q(0), q(4))),
        KFn::Tan => {
            let j = iv_shift(i, &turns(i));
            let c = iv_inv(&cos_encl(&j))?;
            Some(iv_mul(&sin_encl(&j), &c))
        }
        // Special functions: only on `[l, u] ⊆ [0, ∞)` (`fnEncl`'s integral bounds).
        KFn::Erf | KFn::Erfc | KFn::Erfi if i.0 < 0 => None,
        KFn::Erf | KFn::Erfc => {
            let (sp_lo, sp_hi) = (
                Rational::from((17724, 10000)),
                Rational::from((17725, 10000)),
            );
            let sq = -Rational::from(&i.0 * &i.0);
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
        KFn::Si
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

// ===========================================================================
// Negative signs and hypotheses on a piece (mirror of `nsignOf`, `impliedX`,
// `pieceHyps`, `condOnH`)
// ===========================================================================

#[derive(Clone, Copy)]
struct NSign {
    neg: bool,
    nonpos: bool,
}

fn nclose(h: &[Cond], e: &R, s: NSign) -> NSign {
    let ne = rc(AE::Neg(e.clone()));
    let n = s.neg || h.contains(&Cond::Pos(ne.clone()));
    NSign {
        neg: n,
        nonpos: n || s.nonpos || h.contains(&Cond::Nonneg(ne)),
    }
}

/// `nsignOf`.
fn nsign_of(h: &[Cond], e: &R) -> NSign {
    let mk = |neg, nonpos| NSign { neg, nonpos };
    match &**e {
        AE::Zero => mk(false, true),
        AE::Neg(a) => {
            let s = sign_of(h, a);
            nclose(h, e, mk(s.pos, s.nonneg))
        }
        AE::Add(a, b) => {
            let (na, nb) = (nsign_of(h, a), nsign_of(h, b));
            nclose(
                h,
                e,
                mk(
                    (na.neg && nb.nonpos) || (na.nonpos && nb.neg),
                    na.nonpos && nb.nonpos,
                ),
            )
        }
        AE::Sub(a, b) => {
            let l = h.contains(&Cond::Lt(a.clone(), b.clone()));
            nclose(h, e, mk(l, l))
        }
        AE::Mul(a, b) | AE::Div(a, b) => {
            let (sa, sb) = (sign_of(h, a), sign_of(h, b));
            let (na, nb) = (nsign_of(h, a), nsign_of(h, b));
            nclose(
                h,
                e,
                mk(
                    (sa.pos && nb.neg) || (na.neg && sb.pos),
                    (sa.nonneg && nb.nonpos) || (na.nonpos && sb.nonneg),
                ),
            )
        }
        AE::Inv(a) => {
            let na = nsign_of(h, a);
            nclose(h, e, na)
        }
        AE::Pow(a, n) => {
            let na = nsign_of(h, a);
            let odd = n % 2 == 1;
            nclose(h, e, mk(odd && na.neg, odd && na.nonpos))
        }
        AE::App(KFn::Log, a) => {
            let sa = sign_of(h, a);
            let l = h.contains(&Cond::Lt(a.clone(), rc(AE::One)));
            nclose(h, e, mk(sa.pos && l, sa.nonneg && l))
        }
        _ => nclose(h, e, mk(false, false)),
    }
}

/// `impliedX`.
fn implied_x(h: &[Cond], c: &Cond) -> bool {
    implied(h, c)
        || match c {
            Cond::Nonneg(e) => match &**e {
                AE::Neg(a) => nsign_of(h, a).nonpos,
                _ => false,
            },
            Cond::Pos(e) => match &**e {
                AE::Neg(a) => nsign_of(h, a).neg,
                _ => false,
            },
            Cond::Ne(e) => nsign_of(h, e).neg,
            Cond::Lt(..) => false,
        }
}

fn x0() -> R {
    rc(AE::Var(0))
}

/// `pieceHyps lo hi`.
fn piece_hyps(lo: &Rational, hi: &Rational) -> Vec<Cond> {
    let mut v = Vec::new();
    if *lo > 0 {
        v.push(Cond::Pos(x0()));
    }
    if *lo >= 0 {
        v.push(Cond::Nonneg(x0()));
    }
    if *hi < 0 {
        v.push(Cond::Pos(rc(AE::Neg(x0()))));
    }
    v
}

/// `condOnH H lo hi c`.
fn cond_on_h(h: &[Cond], lo: &Rational, hi: &Rational, c: &Cond) -> bool {
    if cond_on(lo, hi, c) {
        return true;
    }
    let mut hh = h.to_vec();
    hh.extend(piece_hyps(lo, hi));
    implied_x(&hh, c)
}

// ===========================================================================
// Continuity and limits at +∞ (mirror of `ccond`, `limTop`)
// ===========================================================================

fn cont_everywhere(f: KFn) -> bool {
    matches!(f, KFn::Sqrt | KFn::Root(_) | KFn::Asin | KFn::Acos)
}

/// `mulLog a b`.
fn mul_log(a: &R, b: &R) -> bool {
    match &**b {
        AE::App(KFn::Log, c) => a == c || matches!(&**a, AE::Pow(d, n) if d == c && *n > 0),
        _ => false,
    }
}

/// `ccond`.
fn ccond(e: &R, out: &mut Vec<Cond>) {
    match &**e {
        AE::Add(a, b) | AE::Sub(a, b) => {
            ccond(a, out);
            ccond(b, out);
        }
        AE::Mul(a, b) => {
            ccond(a, out);
            if !mul_log(a, b) {
                ccond(b, out);
            }
        }
        AE::Div(a, b) => {
            ccond(a, out);
            ccond(b, out);
            out.push(Cond::Ne(b.clone()));
        }
        AE::Neg(a) | AE::Pow(a, _) => ccond(a, out),
        AE::Inv(a) => {
            ccond(a, out);
            out.push(Cond::Ne(a.clone()));
        }
        AE::App(f, a) => {
            ccond(a, out);
            if !cont_everywhere(*f) {
                out.extend(super::fconds(*f, a));
            }
        }
        _ => {}
    }
}

/// `endOk P F I`.
fn end_ok(p: &[Cond], f_big: &R, i: &Iv) -> bool {
    let mut cs = Vec::new();
    ccond(f_big, &mut cs);
    cs.iter().all(|c| cond_on_h(p, &i.0, &i.1, c))
}

#[derive(Clone, Debug)]
enum Lim {
    Fin(R),
    Top,
    Bot,
}

fn scale_lim(h: &[Cond], u: &R, t: bool) -> Option<Lim> {
    if sign_of(h, u).pos {
        Some(if t { Lim::Top } else { Lim::Bot })
    } else if nsign_of(h, u).neg {
        Some(if t { Lim::Bot } else { Lim::Top })
    } else {
        None
    }
}

fn mul_lim(h: &[Cond], l: Lim, m: Lim) -> Option<Lim> {
    use Lim::*;
    match (l, m) {
        (Fin(u), Fin(v)) => Some(Fin(rc(AE::Mul(u, v)))),
        (Top, Top) | (Bot, Bot) => Some(Top),
        (Top, Bot) | (Bot, Top) => Some(Bot),
        (Fin(u), Top) | (Top, Fin(u)) => scale_lim(h, &u, true),
        (Fin(u), Bot) | (Bot, Fin(u)) => scale_lim(h, &u, false),
    }
}

fn inv_lim(h: &[Cond], l: Lim) -> Option<Lim> {
    match l {
        Lim::Top | Lim::Bot => Some(Lim::Fin(rc(AE::Zero))),
        Lim::Fin(v) => sign_of(h, &v).ne.then(|| Lim::Fin(rc(AE::Inv(v)))),
    }
}

fn add_lim(l: Lim, m: Lim) -> Option<Lim> {
    use Lim::*;
    match (l, m) {
        (Fin(u), Fin(v)) => Some(Fin(rc(AE::Add(u, v)))),
        (Top, Fin(_)) | (Fin(_), Top) | (Top, Top) => Some(Top),
        (Bot, Fin(_)) | (Fin(_), Bot) | (Bot, Bot) => Some(Bot),
        _ => None,
    }
}

fn neg_lim(l: Lim) -> Lim {
    match l {
        Lim::Fin(v) => Lim::Fin(rc(AE::Neg(v))),
        Lim::Top => Lim::Bot,
        Lim::Bot => Lim::Top,
    }
}

fn half_pi() -> R {
    rc(AE::Div(rc(AE::Pi), rc(AE::Lit(Integer::from(2)))))
}

fn app_lim(h: &[Cond], f: KFn, l: Lim) -> Option<Lim> {
    match l {
        Lim::Fin(v) => (cont_everywhere(f) || super::fconds(f, &v).iter().all(|c| implied(h, c)))
            .then(|| Lim::Fin(rc(AE::App(f, v)))),
        Lim::Top => match f {
            KFn::Exp | KFn::Log | KFn::Sqrt => Some(Lim::Top),
            KFn::Atan => Some(Lim::Fin(half_pi())),
            KFn::Root(q) if q > 0 => Some(Lim::Top),
            _ => None,
        },
        Lim::Bot => match f {
            KFn::Exp => Some(Lim::Fin(rc(AE::Zero))),
            KFn::Atan => Some(Lim::Fin(rc(AE::Neg(half_pi())))),
            _ => None,
        },
    }
}

/// `limTop H e`.
fn lim_top(h: &[Cond], e: &R) -> Option<Lim> {
    Some(match &**e {
        AE::Var(0) => Lim::Top,
        AE::Var(_) | AE::Zero | AE::One | AE::Lit(_) | AE::Pi => Lim::Fin(e.clone()),
        AE::Add(a, b) => return add_lim(lim_top(h, a)?, lim_top(h, b)?),
        AE::Sub(a, b) => return add_lim(lim_top(h, a)?, neg_lim(lim_top(h, b)?)),
        AE::Neg(a) => neg_lim(lim_top(h, a)?),
        AE::Mul(a, b) => return mul_lim(h, lim_top(h, a)?, lim_top(h, b)?),
        AE::Div(a, b) => {
            let l = lim_top(h, a)?;
            let m = inv_lim(h, lim_top(h, b)?)?;
            return mul_lim(h, l, m);
        }
        AE::Inv(a) => return inv_lim(h, lim_top(h, a)?),
        AE::Pow(_, 0) => Lim::Fin(rc(AE::One)),
        AE::Pow(a, n) => match lim_top(h, a)? {
            Lim::Fin(v) => Lim::Fin(rc(AE::Pow(v, *n))),
            Lim::Top => Lim::Top,
            Lim::Bot => return None,
        },
        AE::App(f, a) => return app_lim(h, *f, lim_top(h, a)?),
    })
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

fn subdivide(
    h: &[Cond],
    x: &[Cond],
    p: &Rational,
    q: &Rational,
    depth: u32,
    out: &mut Vec<Rational>,
) -> bool {
    if x.iter().all(|c| cond_on_h(h, p, q, c)) {
        out.push(q.clone());
        return true;
    }
    if depth >= MAX_DEPTH || out.len() >= MAX_PIECES || p >= q {
        return false;
    }
    let m = split_point(p, q);
    subdivide(h, x, p, &m, depth + 1, out) && subdivide(h, x, &m, q, depth + 1, out)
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
/// certificate is requested). Three checkers, tried in this order:
///
/// * `defint_sound` (`checkDefInt`): `F' = f`, `f` continuous, every side
///   condition mentioning `x` proved on all of `[a, b]` by rational interval
///   enclosures over a subdivision computed here, or from the parameter
///   hypotheses by the sign checker on each piece.
/// * `defint_open_sound` (`checkDefIntOpen`), when an endpoint is singular
///   (`∫₀¹ log x`, `∫₀⁴ √x`): `F` continuous at both endpoints, `F' = f` on the
///   *open* interval, and `f` of one sign there, which makes it integrable.
/// * `defint_top_sound` (`checkDefIntTop`) for `upper = +∞`: the same on
///   `(a, +∞)`, with `F`'s limit at `+∞` found by the kernel's limit rules.
///
/// Conditions on the parameters only become hypotheses of the theorem.
/// Returns the `.lean` source or the reason none applies; the caller then falls
/// back to [`crate::emit_definite_integration_cert`]. Never contains `sorry`.
pub fn emit_definite_kernel_cert(
    integrand: ExprId,
    var: ExprId,
    lower: ExprId,
    upper: ExprId,
    pool: &ExprPool,
    mode: KernelCheckMode,
) -> Result<String, IntegrationCertWithheld> {
    let pos_inf = |b: ExprId| {
        b == pool.pos_infinity()
            || pool.with(b, |d| match d {
                ExprData::Symbol { name, .. } => name == "∞" || name == "oo",
                _ => false,
            })
    };
    let infinite = |b: ExprId| {
        pos_inf(b)
            || pool.with(b, |d| match d {
                ExprData::Symbol { name, .. } => name.contains('∞'),
                ExprData::Mul(xs) => xs.contains(&pool.pos_infinity()),
                _ => false,
            })
    };
    if infinite(lower) || (infinite(upper) && !pos_inf(upper)) {
        return Err(WITHHELD_IMPROPER);
    }
    let improper = pos_inf(upper);
    let lower = crate::simplify::engine::simplify(lower, pool).value;
    let upper = if improper {
        upper
    } else {
        crate::simplify::engine::simplify(upper, pool).value
    };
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
    let b_ae = if improper {
        rc(AE::Zero)
    } else {
        cv.conv(upper)?
    };
    if !free_of0(&a_ae) || !free_of0(&b_ae) {
        return Err(WITHHELD_UNSUPPORTED_NODE);
    }
    let names = cv.names.clone();
    // What the parameters' declared domains say (`a` positive, …): offered to the
    // sign checker when a condition mixes `x` with a parameter, and then stated
    // as hypotheses of the theorem.
    let mut dom_hyps: Vec<Cond> = Vec::new();
    let mut params: Vec<(ExprId, u32)> = cv.params.iter().map(|(&e, &i)| (e, i)).collect();
    params.sort_by_key(|p| p.1);
    for (e, i) in params {
        let v = rc(AE::Var(i));
        match pool.with(e, |d| match d {
            ExprData::Symbol { domain, .. } => Some(*domain),
            _ => None,
        }) {
            Some(crate::kernel::Domain::Positive) => dom_hyps.push(Cond::Pos(v)),
            Some(crate::kernel::Domain::NonNegative) => dom_hyps.push(Cond::Nonneg(v)),
            Some(crate::kernel::Domain::NonZero) => dom_hyps.push(Cond::Ne(v)),
            _ => {}
        }
    }
    let proof = prove_identity(&deriv(&f_big, 0), &f_small)?;
    let disp = Display {
        lower: pool.display(lower).to_string(),
        upper: pool.display(upper).to_string(),
        integrand: pool.display(integrand).to_string(),
        antiderivative: pool.display(antiderivative).to_string(),
    };
    let fs = Forms {
        names: &names,
        f_big: &f_big,
        f_small: &f_small,
        a_ae: &a_ae,
        b_ae: &b_ae,
        mode,
    };

    if improper {
        let mut needed = Vec::new();
        dconds(&f_big, &mut needed);
        needed.extend(proof.conds());
        let (p_hyps, x_conds) = split_conds(&needed, &names)?;
        return emit_top(&fs, &disp, &proof, &p_hyps, &x_conds);
    }

    // `F' = f`, and every condition `checkDefInt` needs: the domain of `F`, the
    // relations' conditions and the domain of `f` (its continuity).
    let mut needed = Vec::new();
    dconds(&f_big, &mut needed);
    needed.extend(proof.conds());
    dconds(&f_small, &mut needed);
    let (mut p_hyps, x_conds) = split_conds(&needed, &names)?;

    // The interval decider: a subdivision of a rational interval containing
    // both endpoints on which every condition of `X` is decided.
    let mut pts: Vec<Rational> = Vec::new();
    if !x_conds.is_empty() {
        let zero = Rational::new();
        let (ia, ib) = match (encl(&zero, &zero, &a_ae), encl(&zero, &zero, &b_ae)) {
            (Some(ia), Some(ib)) => (ia, ib),
            _ => return Err(WITHHELD_INTERVAL_PARAMETRIC),
        };
        let lo = rmin(ia.0.clone(), ib.0.clone());
        let hi = rmax(ia.1.clone(), ib.1.clone());
        pts.push(lo.clone());
        let mut ok = subdivide(&p_hyps, &x_conds, &lo, &hi, 0, &mut pts);
        if !ok && !dom_hyps.is_empty() {
            let mut h = p_hyps.clone();
            h.extend(dom_hyps.iter().filter(|c| !p_hyps.contains(c)).cloned());
            pts = vec![lo.clone()];
            if subdivide(&h, &x_conds, &lo, &hi, 0, &mut pts) {
                p_hyps = h;
                ok = true;
            }
        }
        if !ok {
            // A singular endpoint may still be integrable (`checkDefIntOpen`).
            if let Some(src) = emit_open(&fs, &disp, &proof, (&ia, &ib))? {
                return Ok(src);
            }
            return Err(if singular(&x_conds, &lo, &hi) {
                WITHHELD_INTERVAL_SINGULAR
            } else {
                WITHHELD_INTERVAL_UNDECIDED
            });
        }
    }
    let interval_note = if x_conds.is_empty() {
        "no side condition depends on the integration variable".to_string()
    } else {
        format!(
            "the side conditions on `{}` are proved on [a, b] by rational interval \
             enclosures over {} piece(s)",
            names[0],
            pts.len() - 1
        )
    };
    finish(fs.render(
        &disp,
        "defint_sound",
        "`defint_sound` (proved in\n-- `Alkahest.Kernel.DefInt` from Mathlib's interval FTC) turns\n\
         -- `checkDefInt P X F f A B w pts = true` into the statement",
        &interval_note,
        &p_hyps,
        &x_conds,
        &format!("(pts := {})", pts_data(&pts)),
        &proof.data(),
    ))
}

/// A condition that fails at a sample point of `[lo, hi]` (or a nonvanishing
/// condition whose expression changes sign): a genuine singularity, reported
/// as such rather than as "undecided".
fn singular(x_conds: &[Cond], lo: &Rational, hi: &Rational) -> bool {
    let (lf, hf) = (q_f64(lo), q_f64(hi));
    let ts: Vec<f64> = (0..=400)
        .map(|k| lf + (hf - lf) * (k as f64) / 400.0)
        .collect();
    ts.iter().any(|&t| x_conds.iter().any(|c| !c.holds(&[t])))
        || x_conds.iter().any(|c| match c {
            Cond::Ne(e) => ts.windows(2).any(|w| {
                let (u, v) = (e.eval(&[w[0]]), e.eval(&[w[1]]));
                u.is_finite() && v.is_finite() && u * v < 0.0
            }),
            _ => false,
        })
}

/// Split needed conditions into parameter hypotheses `P` and conditions `X`
/// on the integration variable (possibly mixed with parameters: those are
/// decided on each piece from `P` by the sign checker).
fn split_conds(
    needed: &[Cond],
    names: &[String],
) -> Result<(Vec<Cond>, Vec<Cond>), IntegrationCertWithheld> {
    let mut p_hyps: Vec<Cond> = Vec::new();
    let mut x_conds: Vec<Cond> = Vec::new();
    for c in needed {
        let all: Vec<Cond> = p_hyps.iter().chain(x_conds.iter()).cloned().collect();
        if implied(&all, c) {
            continue;
        }
        let es = cond_exprs(c);
        let mentions_x = es.iter().any(|e| !free_of0(e));
        let params = es.iter().any(|e| has_param(e));
        if params && !mentions_x {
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
    Ok((p_hyps, x_conds))
}

/// The integrability condition `sgnCond pos f`.
fn sgn_cond(pos: bool, f: &R) -> Cond {
    if pos {
        Cond::Nonneg(f.clone())
    } else {
        Cond::Nonneg(rc(AE::Neg(f.clone())))
    }
}

/// `checkDefIntOpen`: `None` when it does not apply.
fn emit_open(
    fs: &Forms,
    disp: &Display,
    proof: &super::Proof,
    (ia, ib): (&Iv, &Iv),
) -> Result<Option<String>, IntegrationCertWithheld> {
    if ia.1 > ib.0 {
        return Ok(None);
    }
    let mut needed = Vec::new();
    dconds(fs.f_big, &mut needed);
    needed.extend(proof.conds());
    let Ok((p_hyps, x_conds)) = split_conds(&needed, fs.names) else {
        return Ok(None);
    };
    if !end_ok(&p_hyps, fs.f_big, ia) || !end_ok(&p_hyps, fs.f_big, ib) {
        return Ok(None);
    }
    let mut h = p_hyps.clone();
    h.push(Cond::Lt(fs.a_ae.clone(), x0()));
    h.push(Cond::Lt(x0(), fs.b_ae.clone()));
    if ia.0 >= 0 {
        h.push(Cond::Pos(x0()));
    }
    if ib.1 <= 0 {
        h.push(Cond::Pos(rc(AE::Neg(x0()))));
    }
    let lo = rmin(ia.0.clone(), ib.0.clone());
    let hi = rmax(ia.1.clone(), ib.1.clone());
    for pos in [true, false] {
        let mut x = vec![sgn_cond(pos, fs.f_small)];
        x.extend(x_conds.iter().cloned());
        let mut pts = vec![lo.clone()];
        if !subdivide(&h, &x, &lo, &hi, 0, &mut pts) {
            continue;
        }
        let note = format!(
            "`F' = f` on the open interval and `f {} 0` there (so `f` is integrable), \
             proved over {} piece(s); `F` is continuous at both endpoints",
            if pos { "≥" } else { "≤" },
            pts.len() - 1
        );
        return Ok(Some(finish(fs.render(
            disp,
            "defint_open_sound",
            "`defint_open_sound` (proved in\n-- `Alkahest.Kernel.DefInt` from Mathlib's FTC for an integrand of one sign) turns\n\
             -- `checkDefIntOpen P X F f A B w pts pos = true` into the statement",
            &note,
            &p_hyps,
            &x_conds,
            &format!("(pts := {}) (pos := {pos})", pts_data(&pts)),
            &proof.data(),
        ))?));
    }
    Ok(None)
}

/// `checkDefIntTop`: `∫ x in (a, +∞), f = L - F a`.
fn emit_top(
    fs: &Forms,
    disp: &Display,
    proof: &super::Proof,
    p_hyps: &[Cond],
    x_conds: &[Cond],
) -> Result<String, IntegrationCertWithheld> {
    let zero = Rational::new();
    let ia = encl(&zero, &zero, fs.a_ae).ok_or(WITHHELD_INTERVAL_PARAMETRIC)?;
    if !end_ok(p_hyps, fs.f_big, &ia) {
        return Err(WITHHELD_INTERVAL_SINGULAR);
    }
    let Some(Lim::Fin(v)) = lim_top(p_hyps, fs.f_big) else {
        return Err(WITHHELD_IMPROPER);
    };
    // The limit, in the kernel's normal form (readable), and `v = L`.
    let mut t = super::Table::default();
    let lp = t.norm(&v)?;
    let l_ae = t.poly_expr(&lp);
    if !free_of0(&l_ae) {
        return Err(WITHHELD_IMPROPER);
    }
    let wl = prove_identity(&v, &l_ae)?;
    let mut h = p_hyps.to_vec();
    h.push(Cond::Lt(fs.a_ae.clone(), x0()));
    if ia.0 >= 0 {
        h.push(Cond::Pos(x0()));
    }
    for pos in [true, false] {
        let sc = sgn_cond(pos, fs.f_small);
        if !std::iter::once(&sc)
            .chain(x_conds)
            .all(|c| implied_x(&h, c))
        {
            continue;
        }
        let note = format!(
            "`F' = f` and `f {} 0` on (a, +∞) (so `f` is integrable), `F` is continuous at `a`, \
             and `F → L` at +∞ by the kernel's limit rules",
            if pos { "≥" } else { "≤" },
        );
        let mut extra = String::from("(L := ");
        extra.push_str(&l_ae.data_string());
        extra.push_str(")\n    (wl := ");
        extra.push_str(&wl.data());
        let _ = write!(extra, ")\n    (pos := {pos})");
        return finish(fs.render_top(disp, &note, p_hyps, x_conds, &l_ae, &extra, &proof.data()));
    }
    Err(WITHHELD_INTERVAL_UNDECIDED)
}

fn pts_data(pts: &[Rational]) -> String {
    let mut s = String::from("[");
    for (i, q) in pts.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        q_data(q, &mut s);
    }
    s.push(']');
    s
}

/// How the inputs print in the certificate's header comment.
struct Display {
    lower: String,
    upper: String,
    integrand: String,
    antiderivative: String,
}

/// The pieces every definite certificate states.
struct Forms<'a> {
    names: &'a [String],
    f_big: &'a R,
    f_small: &'a R,
    a_ae: &'a R,
    b_ae: &'a R,
    mode: KernelCheckMode,
}

impl Forms<'_> {
    fn cond_list(cs: &[Cond]) -> String {
        let mut s = String::from("[");
        for (i, c) in cs.iter().enumerate() {
            if i > 0 {
                s.push_str(", ");
            }
            c.data(&mut s);
        }
        s.push(']');
        s
    }

    /// Binders (parameters, hypotheses), the `HoldsAll` proof, the tactic and trust note.
    fn frame(&self, p_hyps: &[Cond]) -> (String, String, &'static str, &'static str) {
        let mut binders = String::new();
        for p in &self.names[1..] {
            let _ = write!(binders, " ({p} : ℝ)");
        }
        for (i, h) in p_hyps.iter().enumerate() {
            let _ = write!(binders, " (h{} : {})", i + 1, h.lean(self.names));
        }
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
        let (decide, trust) = match self.mode {
            KernelCheckMode::Kernel => (
                "by decide +kernel",
                "the Lean kernel evaluates the checker (`decide +kernel`)",
            ),
            KernelCheckMode::Native => (
                "by native_decide",
                "the checker is compiled and run natively (`native_decide`: trusts the compiler)",
            ),
        };
        (binders, hproof, decide, trust)
    }

    /// `F` at an endpoint: the endpoint's spelling in place of `x`. A spelling
    /// that is one ascription `(t : ℝ)` drops it, since the renderer ascribes
    /// every variable (`(t : ℝ)`, not `((t : ℝ) : ℝ)`).
    fn at(&self, end: &str) -> String {
        let mut nm = self.names.to_vec();
        nm[0] = end
            .strip_prefix('(')
            .and_then(|r| r.strip_suffix(" : ℝ)"))
            .filter(|t| !t.contains([' ', '(', ')']))
            .unwrap_or(end)
            .to_string();
        self.f_big.lean_string(&nm)
    }

    /// The binder of the integral: `_` for a constant integrand (`unusedVariables`).
    fn binder(&self) -> &str {
        if free_of0(self.f_small) {
            "_"
        } else {
            self.names[0].as_str()
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn render(
        &self,
        d: &Display,
        thm: &str,
        how: &str,
        note: &str,
        p_hyps: &[Cond],
        x_conds: &[Cond],
        extra: &str,
        w: &str,
    ) -> String {
        let (binders, hproof, decide, trust) = self.frame(p_hyps);
        let x = &self.names[0];
        let a_lean = self.a_ae.lean_string(self.names);
        let b_lean = self.b_ae.lean_string(self.names);
        format!(
            "{}-- ∫ {x} in {}..{}, {} = F({}) - F({}),  F = {}\n\
             -- Certified by the Alkahest reflective kernel: {how}; {note};\n\
             -- {trust}.\n\
             open Alkahest.Kernel in\n\
             theorem alkahest_definite_integral{binders} :\n    \
             ∫ {} in ({a_lean})..({b_lean}), {} = {} - {} :=\n  \
             {thm} (P := {})\n    \
             (X := {})\n    \
             (F := {})\n    \
             (f := {})\n    \
             (A := {}) (B := {})\n    \
             (w := {w})\n    \
             {extra}\n    \
             ({decide}) [{}] {hproof}\n",
            kernel_header(),
            d.lower,
            d.upper,
            d.integrand,
            d.upper,
            d.lower,
            d.antiderivative,
            self.binder(),
            self.f_small.lean_string(self.names),
            self.at(&b_lean),
            self.at(&a_lean),
            Self::cond_list(p_hyps),
            Self::cond_list(x_conds),
            self.f_big.data_string(),
            self.f_small.data_string(),
            self.a_ae.data_string(),
            self.b_ae.data_string(),
            self.names[1..].join(", "),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn render_top(
        &self,
        d: &Display,
        note: &str,
        p_hyps: &[Cond],
        x_conds: &[Cond],
        l_ae: &R,
        extra: &str,
        w: &str,
    ) -> String {
        let (binders, hproof, decide, trust) = self.frame(p_hyps);
        let x = &self.names[0];
        let a_lean = self.a_ae.lean_string(self.names);
        format!(
            "{}-- ∫ {x} in {}..∞, {} = L - F({}),  F = {},  L = lim F at +∞\n\
             -- Certified by the Alkahest reflective kernel: `defint_top_sound` (proved in\n\
             -- `Alkahest.Kernel.DefInt` from Mathlib's improper FTC for an integrand of one sign) turns\n\
             -- `checkDefIntTop P X F f A L w wl pos = true` into the statement; {note};\n\
             -- {trust}.\n\
             open Alkahest.Kernel in\n\
             theorem alkahest_definite_integral{binders} :\n    \
             ∫ {} in Set.Ioi ({a_lean}), {} = {} - {} :=\n  \
             defint_top_sound (P := {})\n    \
             (X := {})\n    \
             (F := {})\n    \
             (f := {})\n    \
             (A := {})\n    \
             (w := {w})\n    \
             {extra}\n    \
             ({decide}) [{}] {hproof}\n",
            kernel_header(),
            d.lower,
            d.integrand,
            d.lower,
            d.antiderivative,
            self.binder(),
            self.f_small.lean_string(self.names),
            l_ae.lean_string(self.names),
            self.at(&a_lean),
            Self::cond_list(p_hyps),
            Self::cond_list(x_conds),
            self.f_big.data_string(),
            self.f_small.data_string(),
            self.a_ae.data_string(),
            self.names[1..].join(", "),
        )
    }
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
        assert!(subdivide(&[], &[c], &q(0, 1), &q(3, 2), 0, &mut out));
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

    fn dump(name: &str, src: &str) {
        if let Ok(dir) = std::env::var("ALKAHEST_KERNEL_TEST_DUMP") {
            let _ = std::fs::write(format!("{dir}/{name}.lean"), src);
        }
    }

    #[test]
    fn improper_integrals_with_a_limit() {
        // ∫₀^∞ e^{-x} = 1, ∫₁^∞ x⁻² = 1, ∫₀^∞ 1/(1+x²) = π/2
        let src = emit(|p, x| {
            let e = p.func("exp", vec![p.mul(vec![p.integer(-1), x])]);
            (e, p.integer(0), p.pos_infinity())
        })
        .expect("exp(-x) on (0, ∞)");
        dump("top_exp", &src);
        assert!(src.contains("defint_top_sound"), "{src}");
        assert!(src.contains("Set.Ioi"), "{src}");
        let src = emit(|p, x| (p.pow(x, p.integer(-2)), p.integer(1), p.pos_infinity()))
            .expect("x^-2 on (1, ∞)");
        dump("top_inv_sq", &src);
        assert!(src.contains("(pos := true)"), "{src}");
        let src = emit(|p, x| {
            let d = p.add(vec![p.integer(1), p.pow(x, p.integer(2))]);
            (p.pow(d, p.integer(-1)), p.integer(0), p.pos_infinity())
        })
        .expect("1/(1+x²) on (0, ∞)");
        dump("top_atan", &src);
        assert!(src.contains("Real.pi"), "{src}");
        // ∫₁^∞ 1/x diverges: `log x` has no finite limit, so nothing is certified.
        let r = emit(|p, x| (p.pow(x, p.integer(-1)), p.integer(1), p.pos_infinity()));
        assert_eq!(r.unwrap_err(), WITHHELD_IMPROPER);
        // A lower endpoint at -∞ is not supported.
        let r = emit(|p, x| {
            let e = p.func("exp", vec![x]);
            (
                e,
                p.mul(vec![p.integer(-1), p.pos_infinity()]),
                p.integer(0),
            )
        });
        assert_eq!(r.unwrap_err(), WITHHELD_IMPROPER);
    }

    #[test]
    fn integrable_endpoint_singularities() {
        // ∫₀¹ log x = -1: `log` is singular at 0, `f ≤ 0` makes it integrable.
        let src = emit(|p, x| (p.func("log", vec![x]), p.integer(0), p.integer(1)))
            .expect("log on (0, 1)");
        dump("open_log", &src);
        assert!(src.contains("defint_open_sound"), "{src}");
        assert!(src.contains("(pos := false)"), "{src}");
        // ∫₀⁴ √x = 16/3 and ∫₀¹ 1/√x = 2: `√x` is not differentiable at 0.
        let src = emit(|p, x| (p.func("sqrt", vec![x]), p.integer(0), p.integer(4)))
            .expect("sqrt on (0, 4)");
        dump("open_sqrt", &src);
        assert!(src.contains("defint_open_sound"), "{src}");
        let src = emit(|p, x| {
            let s = p.func("sqrt", vec![x]);
            (p.pow(s, p.integer(-1)), p.integer(0), p.integer(1))
        })
        .expect("1/sqrt on (0, 1)");
        dump("open_rsqrt", &src);
        assert!(src.contains("(pos := true)"), "{src}");
        // ∫₀¹ 1/x is not integrable: `log x` is not continuous at 0.
        let r = emit(|p, x| (p.pow(x, p.integer(-1)), p.integer(0), p.integer(1)));
        assert!(r.is_err(), "{r:?}");
    }

    #[test]
    fn hyperbolic_and_far_trig_intervals() {
        let src = emit(|p, x| {
            let c = p.func("cosh", vec![x]);
            (p.pow(c, p.integer(-1)), p.integer(-1), p.integer(1))
        });
        if let Ok(src) = &src {
            dump("cosh_inv", src);
        }
        let src = emit(|p, x| {
            let s = p.func("sin", vec![x]);
            (p.pow(s, p.integer(-1)), p.integer(7), p.integer(8))
        })
        .expect("1/sin on [7, 8]");
        dump("far_sin", &src);
        assert!(src.contains("defint_sound"), "{src}");
    }

    #[test]
    fn parameter_in_a_condition_uses_its_declared_sign() {
        // ∫₀¹ 1/(x + a) for a positive `a`: `x + a ≠ 0` on [0, 1] from `0 < a`.
        let src = emit(|p, x| {
            let a = p.symbol("a", Domain::Positive);
            (
                p.pow(p.add(vec![x, a]), p.integer(-1)),
                p.integer(0),
                p.integer(1),
            )
        })
        .expect("1/(x+a)");
        dump("param_pos", &src);
        assert!(src.contains("(h1 : 0 < (a : ℝ))"), "{src}");
        // … an unconstrained `a` is not.
        let r = emit(|p, x| {
            let a = p.symbol("a", Domain::Real);
            (
                p.pow(p.add(vec![x, a]), p.integer(-1)),
                p.integer(0),
                p.integer(1),
            )
        });
        assert!(r.is_err(), "{r:?}");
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
