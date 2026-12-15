//! Where on the real line a function head stops being a number.
//!
//! One table, shared by the routes that substitute a point into an expression
//! and need to know whether what they built is a value: the limit engine's
//! plain substitution ([`super::limits::has_unusable_node`]) and the Taylor
//! coefficients of [`super::series`].
//!
//! The question matters even when the singular node *cancels*. `Ei(2·log x) −
//! Ei(log x)` at `x = 1` substitutes to `Ei(0) − Ei(0)`, which `simplify` folds
//! to `0` as `a − a`; the limit is `log 2`, because `Ei(w) = γ + log|w| + A(w)`
//! near `w = 0` and the two logarithms differ by `log 2`. `ψ(2x) − ψ(x)` at
//! `0⁺` substitutes to `ψ(0) − ψ(0)` and folds to `0`; the limit is `+∞`. A
//! substitution that passes through any node listed here proves nothing, and
//! the caller must take the limit some other way or refuse.
//!
//! Only *positive evidence* counts: an argument whose value cannot be decided
//! ([`ArgValue::Unknown`]) never makes a node singular, because the callers use
//! this to gate a refusal.

use crate::kernel::{ExprData, ExprId, ExprPool};
use rug::Rational;
use std::collections::HashMap;

/// What a caller knows about one argument of a head.
#[derive(Clone, Debug)]
pub(crate) enum ArgValue {
    /// An exact rational literal.
    Exact(Rational),
    /// A closed constant the interpreter evaluated (finite).
    Approx(f64),
    /// Not a decided constant (a free symbol, or a head with no interpreter).
    Unknown,
}

/// Relative slack for [`ArgValue::Approx`]: `2·log(e) − 2` evaluates to a few
/// ulps away from `0`, and a near miss of a singular point is still one for the
/// purposes of a refusal gate.
const SLACK: f64 = 1e-12;

impl ArgValue {
    /// The argument as a literal only (exact callers: Taylor coefficients).
    pub(crate) fn literal(e: ExprId, pool: &ExprPool) -> Self {
        pool.with(e, |d| match d {
            ExprData::Integer(n) => ArgValue::Exact(Rational::from(n.0.clone())),
            ExprData::Rational(q) => ArgValue::Exact(q.0.clone()),
            _ => ArgValue::Unknown,
        })
    }

    /// The argument as a literal, or else as the value of a closed constant,
    /// or else as the literal it simplifies to.
    ///
    /// The last step is what sees through a free parameter: the substituted
    /// argument `2·w·0` (from `Ei(2·w·x)` at `x = 0`) has no numeric value —
    /// the interpreter cannot value `w` — but it *is* `0`, and `simplify`
    /// says so. Without it `Ei(2·w·0) − Ei(w·0)` passed as a value and folded
    /// to `0` (true `log 2`).
    pub(crate) fn closed(e: ExprId, pool: &ExprPool) -> Self {
        let direct = match Self::literal(e, pool) {
            ArgValue::Unknown => match crate::jit::eval_interp(e, &HashMap::new(), pool) {
                Some(v) if v.is_finite() => ArgValue::Approx(v),
                _ => ArgValue::Unknown,
            },
            known => known,
        };
        if !matches!(direct, ArgValue::Unknown) {
            return direct;
        }
        let s = crate::simplify::simplify(e, pool).value;
        // `0^w` for a `w` declared positive is `0`, but `simplify` keeps it
        // (it folds `0^w` only for a literal `w`): `Ei(0^w)`, the substitution
        // of `Ei(x^w)` at `0`, is `Ei(0)`.
        let folded = fold_positive_zero_powers(s, pool);
        let s = if folded == s {
            s
        } else {
            crate::simplify::simplify(folded, pool).value
        };
        match Self::literal(s, pool) {
            ArgValue::Unknown => match crate::jit::eval_interp(s, &HashMap::new(), pool) {
                Some(v) if v.is_finite() => ArgValue::Approx(v),
                _ => ArgValue::Unknown,
            },
            known => known,
        }
    }

    fn is(&self, t: i64) -> bool {
        match self {
            ArgValue::Exact(q) => *q == t,
            ArgValue::Approx(v) => (v - t as f64).abs() <= SLACK * (1.0 + (t as f64).abs()),
            ArgValue::Unknown => false,
        }
    }

    fn is_nonpositive_integer(&self) -> bool {
        match self {
            ArgValue::Exact(q) => *q.denom() == 1 && *q <= 0,
            ArgValue::Approx(v) => *v <= SLACK && (v - v.round()).abs() <= SLACK * (1.0 + v.abs()),
            ArgValue::Unknown => false,
        }
    }

    /// `true` when the value is `≤ t` (with slack for an approximation).
    fn at_most(&self, t: i64) -> bool {
        match self {
            ArgValue::Exact(q) => *q <= t,
            ArgValue::Approx(v) => *v <= t as f64 + SLACK * (1.0 + (t as f64).abs()),
            ArgValue::Unknown => false,
        }
    }

    fn is_negative(&self) -> bool {
        match self {
            ArgValue::Exact(q) => *q < 0,
            ArgValue::Approx(v) => *v < 0.0,
            ArgValue::Unknown => false,
        }
    }

    fn is_negative_non_integer(&self) -> bool {
        match self {
            ArgValue::Exact(q) => *q < 0 && *q.denom() != 1,
            ArgValue::Approx(v) => *v < 0.0 && (v - v.round()).abs() > SLACK * (1.0 + v.abs()),
            ArgValue::Unknown => false,
        }
    }

    /// `true` when the value is `π/2 + kπ` (`odd = true`) or `kπ`
    /// (`odd = false`) for an integer `k`, within slack.
    fn is_pi_multiple(&self, odd: bool) -> bool {
        let v = match self {
            ArgValue::Exact(q) => q.to_f64(),
            ArgValue::Approx(v) => *v,
            ArgValue::Unknown => return false,
        };
        let t = v / std::f64::consts::PI - if odd { 0.5 } else { 0.0 };
        (t - t.round()).abs() <= SLACK * (1.0 + t.abs())
    }

    /// `true` when the value is provably `> t`.
    fn greater_than(&self, t: i64) -> bool {
        match self {
            ArgValue::Exact(q) => *q > t,
            ArgValue::Approx(v) => *v > t as f64 + SLACK * (1.0 + (t as f64).abs()),
            ArgValue::Unknown => false,
        }
    }
}

/// The sign of a power's exponent, from structure, the ambient assumptions,
/// or — for a closed constant — its value; `None` when not established.
pub(crate) fn exponent_sign(e: ExprId, pool: &ExprPool) -> Option<crate::simplify::Sign> {
    use crate::simplify::Sign;
    if let Some(s) = crate::simplify::assumed_sign(e, pool) {
        return Some(s);
    }
    let v = crate::jit::eval_interp(e, &HashMap::new(), pool)?;
    if !v.is_finite() {
        None
    } else if v > 0.0 {
        Some(Sign::Positive)
    } else if v < 0.0 {
        Some(Sign::Negative)
    } else {
        Some(Sign::Zero)
    }
}

/// `0^e` replaced by `0` wherever `e > 0` is established (a literal, a
/// parameter declared positive, an assumption) — and only there: `0^e` with
/// `e` of unknown sign is `0`, `1` or a pole depending on `e`, and stays.
pub(crate) fn fold_positive_zero_powers(e: ExprId, pool: &ExprPool) -> ExprId {
    use crate::simplify::Sign;
    match pool.get(e) {
        ExprData::Pow { base, exp } => {
            let b = fold_positive_zero_powers(base, pool);
            let x = fold_positive_zero_powers(exp, pool);
            if matches!(pool.get(b), ExprData::Integer(n) if n.0 == 0)
                && exponent_sign(x, pool) == Some(Sign::Positive)
            {
                return pool.integer(0_i32);
            }
            if b == base && x == exp {
                e
            } else {
                pool.pow(b, x)
            }
        }
        ExprData::Add(xs) => {
            let n: Vec<ExprId> = xs.iter().map(|&t| fold_positive_zero_powers(t, pool)).collect();
            if n == xs {
                e
            } else {
                pool.add(n)
            }
        }
        ExprData::Mul(xs) => {
            let n: Vec<ExprId> = xs.iter().map(|&t| fold_positive_zero_powers(t, pool)).collect();
            if n == xs {
                e
            } else {
                pool.mul(n)
            }
        }
        ExprData::Func { name, args } => {
            let n: Vec<ExprId> = args
                .iter()
                .map(|&t| fold_positive_zero_powers(t, pool))
                .collect();
            if n == args {
                e
            } else {
                pool.func(name, n)
            }
        }
        _ => e,
    }
}

/// The exponent of a `0^e` in `e` whose sign is not established — a node that
/// is `0` for `e > 0`, `1` for `e = 0` and a pole for `e < 0`, so not a value.
pub(crate) fn undecided_zero_power(e: ExprId, pool: &ExprPool) -> Option<ExprId> {
    match pool.get(e) {
        ExprData::Pow { base, exp } => {
            if matches!(pool.get(base), ExprData::Integer(n) if n.0 == 0)
                && exponent_sign(exp, pool).is_none()
            {
                return Some(exp);
            }
            undecided_zero_power(base, pool).or_else(|| undecided_zero_power(exp, pool))
        }
        ExprData::Add(xs) | ExprData::Mul(xs) | ExprData::Func { args: xs, .. } => {
            xs.iter().find_map(|&t| undecided_zero_power(t, pool))
        }
        _ => None,
    }
}

/// Heads [`is_singular_point`] or [`is_off_real_domain`] can say yes for —
/// checked first, so an ordinary node costs no argument evaluation.
pub(crate) fn has_table_entry(name: &str) -> bool {
    matches!(
        name,
        "log"
            | "ln"
            | "Ei"
            | "Ci"
            | "Chi"
            | "li"
            | "atanh"
            | "acoth"
            | "gamma"
            | "digamma"
            | "trigamma"
            | "loggamma"
            | "polygamma"
            | "zeta"
            | "zeta_prime"
            | "zeta_deriv"
            | "hurwitz_zeta"
            | "polylog"
            | "bessel_y"
            | "bessel_k"
            | "hankel1"
            | "hankel2"
            | "spherical_yn"
            | "bessel_j"
            | "bessel_i"
            | "lambert_wm1"
            | "tan"
            | "sec"
            | "cot"
            | "csc"
    )
}

/// Whether a head, with arguments valued by `value`, lands on one of its
/// singular points or off the real line — the one-call form both callers use.
pub(crate) fn lands_on_singularity(
    name: &str,
    args: &[ExprId],
    value: impl Fn(ExprId) -> ArgValue,
) -> bool {
    if !has_table_entry(name) {
        return false;
    }
    let values: Vec<ArgValue> = args.iter().map(|&a| value(a)).collect();
    is_singular_point(name, &values) || is_off_real_domain(name, &values)
}

/// `true` when `name(args…)` is a pole or a logarithmic singularity of the
/// head — a point with no value and no continuous extension, so neither the
/// node nor anything it cancels against means anything.
///
/// | head | singular at |
/// |---|---|
/// | `log` | `0` |
/// | `Ei`, `Ci`, `Chi` | `0` (`γ + log|w| + …`, DLMF 6.6.1, 6.6.5–6) |
/// | `li` | `1` (`li = Ei∘log`) |
/// | `atanh`, `acoth` | `±1` |
/// | `gamma`, `digamma`, `trigamma`, `loggamma`, `polygamma(n, ·)` | `0, −1, −2, …` |
/// | `zeta`, `zeta_prime`, `zeta_deriv(n, ·)` | `1` |
/// | `hurwitz_zeta(s, a)` | `s = 1`, or `a ∈ {0, −1, …}` unless `s ≤ 0` |
/// | `lambert_wm1` | `0` |
/// | `tan`, `sec` / `cot`, `csc` | `π/2 + kπ` / `kπ` |
/// | `polylog(s, z)` | `z = 1` with `s ≤ 1` |
/// | `bessel_y`, `bessel_k`, `hankel1/2`, `spherical_yn` | `x = 0` |
/// | `bessel_j`, `bessel_i` | `x = 0` with a negative non-integer order |
pub(crate) fn is_singular_point(name: &str, args: &[ArgValue]) -> bool {
    match (name, args) {
        ("log" | "ln" | "Ei" | "Ci" | "Chi", [w]) => w.is(0),
        ("li", [w]) => w.is(1),
        ("atanh" | "acoth", [w]) => w.is(1) || w.is(-1),
        ("gamma" | "digamma" | "trigamma" | "loggamma", [x]) => x.is_nonpositive_integer(),
        ("polygamma", [_, x]) => x.is_nonpositive_integer(),
        ("zeta" | "zeta_prime", [s]) => s.is(1),
        ("zeta_deriv", [_, s]) => s.is(1),
        // ζ(s, a) = Σₙ (n + a)^(−s): at a = 0, −1, … one term is 0^(−s), a
        // pole unless s ≤ 0 (then ζ(−m, a) is a Bernoulli polynomial).
        ("hurwitz_zeta", [s, a]) => s.is(1) || (a.is_nonpositive_integer() && !s.at_most(0)),
        // W₋₁(x) → −∞ as x → 0⁻.
        ("lambert_wm1", [x]) => x.is(0),
        // Trigonometric poles.
        ("tan" | "sec", [x]) => x.is_pi_multiple(true),
        ("cot" | "csc", [x]) => x.is_pi_multiple(false),
        ("polylog", [s, z]) => z.is(1) && s.at_most(1),
        ("bessel_y" | "bessel_k" | "hankel1" | "hankel2" | "spherical_yn", [_, x]) => x.is(0),
        ("bessel_j" | "bessel_i", [nu, x]) => x.is(0) && nu.is_negative_non_integer(),
        _ => false,
    }
}

/// `true` when `name(args…)` has no *real* value: `Ci`, `Chi` and `li` are
/// complex on the negative reals (`Ci(−x) = Ci(x) + iπ`), which is why their
/// kernels refuse there, and `Li_s(z)` is complex for real `z > 1`. A substitution landing there has not found a real
/// limit, whatever the node later cancels against.
pub(crate) fn is_off_real_domain(name: &str, args: &[ArgValue]) -> bool {
    match (name, args) {
        ("Ci" | "Chi" | "li", [w]) => w.is_negative(),
        // Li_s(z) has its branch cut on z > 1.
        ("polylog", [_, z]) => z.greater_than(1),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q(n: i64) -> ArgValue {
        ArgValue::Exact(Rational::from(n))
    }

    #[test]
    fn table_entries() {
        assert!(is_singular_point("Ei", &[q(0)]));
        assert!(is_singular_point("Ei", &[ArgValue::Approx(4e-16)]));
        assert!(!is_singular_point("Ei", &[q(1)]));
        assert!(is_singular_point("li", &[q(1)]));
        assert!(!is_singular_point("li", &[q(0)]));
        assert!(is_singular_point("digamma", &[q(-3)]));
        assert!(!is_singular_point("digamma", &[ArgValue::Approx(-2.5)]));
        assert!(is_singular_point("polylog", &[q(1), q(1)]));
        assert!(!is_singular_point("polylog", &[q(2), q(1)]));
        assert!(is_singular_point("atanh", &[q(-1)]));
        assert!(!is_singular_point("Ei", &[ArgValue::Unknown]));
        assert!(is_off_real_domain("Ci", &[q(-1)]));
        assert!(!is_off_real_domain("Ei", &[q(-1)]));
        assert!(is_singular_point("hurwitz_zeta", &[q(2), q(0)]));
        assert!(!is_singular_point("hurwitz_zeta", &[q(-2), q(0)]));
        assert!(is_singular_point(
            "hurwitz_zeta",
            &[ArgValue::Unknown, q(-1)]
        ));
        assert!(is_singular_point("lambert_wm1", &[q(0)]));
        assert!(is_singular_point(
            "tan",
            &[ArgValue::Approx(std::f64::consts::FRAC_PI_2)]
        ));
        assert!(is_singular_point("cot", &[q(0)]));
        assert!(!is_singular_point("tan", &[q(0)]));
        assert!(is_off_real_domain("polylog", &[q(2), q(3)]));
        assert!(!is_off_real_domain("polylog", &[q(2), q(1)]));
        for head in [
            "Ei",
            "li",
            "polylog",
            "zeta",
            "bessel_j",
            "acoth",
            "tan",
            "lambert_wm1",
        ] {
            assert!(has_table_entry(head), "{head}");
        }
    }
}
