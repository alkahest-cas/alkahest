/// Opt-in rule bundles for algebraic and transcendental identities.
///
/// These rules are **not** included in the default simplifier; include them via
/// [`simplify_with`](super::engine::simplify_with) when the target domain is known.
///
/// # Example
///
/// ```
/// # use alkahest_cas::kernel::{Domain, ExprPool};
/// # use alkahest_cas::simplify::{simplify_with, SimplifyConfig, rulesets};
/// let pool = ExprPool::new();
/// let x = pool.symbol("x", Domain::Real);
/// let rules = rulesets::trig_rules();
/// let tan_x = pool.func("tan", vec![x]);
/// let r = simplify_with(tan_x, &pool, &rules, SimplifyConfig::default());
/// // tan(x) → sin(x) * cos(x)^(-1)
/// ```
use crate::deriv::log::{DerivationLog, RewriteStep};
use crate::kernel::{Domain, ExprData, ExprId, ExprPool};
use crate::pattern::{Pattern, Substitution};
use crate::simplify::discrimination_net::{pattern_head, DiscriminationIndex};
use crate::simplify::rules::{FlattenAdd, FlattenMul, NodeKinds, RewriteRule, SubSelf};

fn one_step(name: &'static str, before: ExprId, after: ExprId) -> DerivationLog {
    let mut log = DerivationLog::new();
    log.push(RewriteStep::simple(name, before, after));
    log
}

/// True when every free symbol in `expr` lives in a real subdomain.
///
/// Used to gate `log(exp(x)) → x`, which fails for complex `x` whenever
/// `Im(x) ∉ (−π, π]` (principal branch). `Domain::Complex` symbols (including
/// the imaginary unit) refuse the rewrite.
fn is_real_valued(expr: ExprId, pool: &ExprPool) -> bool {
    match pool.get(expr) {
        ExprData::Integer(_) | ExprData::Rational(_) | ExprData::Float(_) => true,
        ExprData::Symbol { domain, .. } => matches!(
            domain,
            Domain::Real
                | Domain::Integer
                | Domain::Positive
                | Domain::NonNegative
                | Domain::NonZero
        ),
        ExprData::Add(args) | ExprData::Mul(args) => args.iter().all(|&a| is_real_valued(a, pool)),
        ExprData::Func { name, args } => {
            match name.as_str() {
                // Branch-cut functions map some real arguments to complex
                // values, so real-typed arguments are not sufficient.
                //   √x  is real only for x ≥ 0   (√(−20) = √20·i)
                //   log is real only for x > 0    (log(−1) = iπ)
                "sqrt" => args.len() == 1 && is_nonneg_real(args[0], pool),
                "log" | "ln" => args.len() == 1 && is_positive_real(args[0], pool),
                // Inverse trig/hyperbolic functions leave ℝ outside a bounded
                // real domain (e.g. asin(2), acosh(0), atanh(2) are complex);
                // conservatively refuse rather than prove the argument's range.
                "asin" | "arcsin" | "acos" | "arccos" | "acosh" | "arccosh" | "atanh"
                | "arctanh" => false,
                // Functions known to map real arguments to real values (where
                // defined). Anything else — a complex-valued special function
                // such as `hankel1`, an unregistered or undefined `f(x)` — is
                // not assumed real: `hankel1(0, x)` is complex for real `x`,
                // and `log(exp(hankel1(0, x))) → hankel1(0, x)` was wrong.
                "exp" | "sin" | "cos" | "tan" | "cot" | "sec" | "csc" | "sinh" | "cosh"
                | "tanh" | "coth" | "sech" | "csch" | "atan" | "arctan" | "acot" | "arccot"
                | "asinh" | "arcsinh" | "atan2" | "abs" | "sign" | "floor" | "ceiling" | "ceil"
                | "erf" | "erfc" | "heaviside" | "min" | "max" => {
                    args.iter().all(|&a| is_real_valued(a, pool))
                }
                _ => false,
            }
        }
        ExprData::Pow { base, exp } => {
            if !is_real_valued(base, pool) || !is_real_valued(exp, pool) {
                return false;
            }
            // A real base raised to an integer power is real. A *non-integer*
            // power of a possibly-negative real is complex on the principal
            // branch (e.g. `(−20)^(1/2) = √20·i`), so only accept it when the
            // base is provably non-negative. Without this guard `log(exp(x))`
            // would wrongly fold for `x = √(−20)`, whose imaginary part `√20`
            // lies outside `(−π, π]`.
            is_integer_literal(exp, pool) || is_nonneg_real(base, pool)
        }
        ExprData::Piecewise { branches, default } => {
            branches
                .iter()
                .all(|&(c, v)| is_real_valued(c, pool) && is_real_valued(v, pool))
                && is_real_valued(default, pool)
        }
        ExprData::Predicate { args, .. } => args.iter().all(|&a| is_real_valued(a, pool)),
        ExprData::BigO(arg) => is_real_valued(arg, pool),
        ExprData::Forall { var, body } | ExprData::Exists { var, body } => {
            is_real_valued(var, pool) && is_real_valued(body, pool)
        }
        ExprData::RootSum { poly, var, body } => {
            is_real_valued(poly, pool) && is_real_valued(var, pool) && is_real_valued(body, pool)
        }
    }
}

/// Whether `expr` is a literal integer (an integer, or a rational with unit
/// denominator). Used to decide when `base^exp` is real for a real `base`.
fn is_integer_literal(expr: ExprId, pool: &ExprPool) -> bool {
    match pool.get(expr) {
        ExprData::Integer(_) => true,
        ExprData::Rational(r) => *r.0.denom() == 1,
        _ => false,
    }
}

/// Whether `expr` is *provably* a non-negative real: a non-negative literal, or
/// a symbol confined to a non-negative real subdomain. Deliberately
/// conservative — anything it cannot prove non-negative returns `false`.
fn is_nonneg_real(expr: ExprId, pool: &ExprPool) -> bool {
    use std::cmp::Ordering;
    match pool.get(expr) {
        ExprData::Integer(n) => n.0.cmp0() != Ordering::Less,
        ExprData::Rational(r) => r.0.cmp0() != Ordering::Less,
        ExprData::Float(f) => matches!(f.inner.cmp0(), Some(Ordering::Greater | Ordering::Equal)),
        ExprData::Symbol { domain, .. } => {
            matches!(domain, Domain::Positive | Domain::NonNegative)
        }
        _ => false,
    }
}

/// Whether `expr` is *provably* a strictly positive real: a positive literal, or
/// a `Domain::Positive` symbol. Conservative — used to admit `log(x)` as real.
fn is_positive_real(expr: ExprId, pool: &ExprPool) -> bool {
    use std::cmp::Ordering;
    match pool.get(expr) {
        ExprData::Integer(n) => n.0.cmp0() == Ordering::Greater,
        ExprData::Rational(r) => r.0.cmp0() == Ordering::Greater,
        ExprData::Float(f) => f.inner.cmp0() == Some(Ordering::Greater),
        ExprData::Symbol { domain, .. } => matches!(domain, Domain::Positive),
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// Trigonometric identity rules
// ---------------------------------------------------------------------------

/// `sin(-x) → -sin(x)` where `-x = (-1)*x`.
pub struct SinNeg;

impl RewriteRule for SinNeg {
    fn name(&self) -> &'static str {
        "sin_neg"
    }

    fn apply(&self, expr: ExprId, pool: &ExprPool) -> Option<(ExprId, DerivationLog)> {
        let arg = func_arg("sin", expr, pool)?;
        let inner = neg_inner(arg, pool)?;
        let after_inner = pool.func("sin", vec![inner]);
        let neg_one = pool.integer(-1_i32);
        let after = pool.mul(vec![neg_one, after_inner]);
        Some((after, one_step(self.name(), expr, after)))
    }
}

/// `cos(-x) → cos(x)`.
pub struct CosNeg;

impl RewriteRule for CosNeg {
    fn name(&self) -> &'static str {
        "cos_neg"
    }

    fn apply(&self, expr: ExprId, pool: &ExprPool) -> Option<(ExprId, DerivationLog)> {
        let arg = func_arg("cos", expr, pool)?;
        let inner = neg_inner(arg, pool)?;
        let after = pool.func("cos", vec![inner]);
        Some((after, one_step(self.name(), expr, after)))
    }
}

/// `tan(x) → sin(x) * cos(x)^(-1)`.
pub struct TanExpand;

impl RewriteRule for TanExpand {
    fn name(&self) -> &'static str {
        "tan_expand"
    }

    fn apply(&self, expr: ExprId, pool: &ExprPool) -> Option<(ExprId, DerivationLog)> {
        let arg = func_arg("tan", expr, pool)?;
        let sin_x = pool.func("sin", vec![arg]);
        let cos_x = pool.func("cos", vec![arg]);
        let cos_inv = pool.pow(cos_x, pool.integer(-1_i32));
        let after = pool.mul(vec![sin_x, cos_inv]);
        Some((after, one_step(self.name(), expr, after)))
    }
}

/// Coefficient-aware Pythagorean identity: `a·sin²(u) + a·cos²(u) → a`.
///
/// Matches `Add([…, c₁·sin²(u), …, c₂·cos²(u), …])` where `u` is any
/// sub-expression appearing identically in both terms and the *coefficients*
/// `c₁`, `c₂` (the remaining multiplicative factors of each term) are
/// structurally equal.  The matched pair is replaced by that common
/// coefficient `a`, so:
///
/// - `sin²(u) + cos²(u) → 1`            (the original bare case, `a = 1`),
/// - `2·sin²(u) + 2·cos²(u) → 2`,
/// - `a·sin²(u) + a·cos²(u) → a`        (symbolic `a`),
/// - `3 + 2·sin²(u) + 2·cos²(u) → 5`    (embedded in a larger sum; the
///   leftover numeric terms are folded so the result is fully reduced even
///   though `trig_rules` carries no general constant-folder).
///
/// The shared coefficient is matched on the canonically sorted factor lists,
/// so factor order is irrelevant.  Only a *single* `sin²`/`cos²` factor per
/// term is considered (terms like `sin²(u)·cos²(u)` are left untouched).
pub struct SinCosIdentity;

impl RewriteRule for SinCosIdentity {
    fn name(&self) -> &'static str {
        "sin_sq_plus_cos_sq"
    }

    fn apply(&self, expr: ExprId, pool: &ExprPool) -> Option<(ExprId, DerivationLog)> {
        let args = match pool.get(expr) {
            ExprData::Add(v) => v,
            _ => return None,
        };

        // Find a term `c₁·sin²(u)` …
        let mut sin_pos = None;
        for (i, &a) in args.iter().enumerate() {
            if let Some((u, coeff)) = split_trig_sq("sin", a, pool) {
                sin_pos = Some((i, u, coeff));
                break;
            }
        }
        let (sin_idx, u, sin_coeff) = sin_pos?;

        // … and a matching `c₂·cos²(u)` with the same `u` and the same
        // coefficient factor multiset.
        let mut cos_idx = None;
        for (i, &a) in args.iter().enumerate() {
            if i == sin_idx {
                continue;
            }
            if let Some((cu, cos_coeff)) = split_trig_sq("cos", a, pool) {
                if cu == u && cos_coeff == sin_coeff {
                    cos_idx = Some(i);
                    break;
                }
            }
        }
        let cos_idx = cos_idx?;

        // The shared coefficient `a` (product of the leftover factors; empty → 1).
        let coeff_expr = match sin_coeff.len() {
            0 => pool.integer(1_i32),
            1 => sin_coeff[0],
            _ => pool.mul(sin_coeff.clone()),
        };

        // Replace the matched pair with `a` in the term list, then fold any
        // resulting numeric literals together (e.g. `3 + 2 → 5`).
        let mut new_args: Vec<ExprId> = args
            .into_iter()
            .enumerate()
            .filter(|&(i, _)| i != sin_idx && i != cos_idx)
            .map(|(_, a)| a)
            .collect();
        new_args.push(coeff_expr);
        new_args = fold_numeric_terms(new_args, pool);

        let after = match new_args.len() {
            0 => pool.integer(0_i32),
            1 => new_args[0],
            _ => pool.add(new_args),
        };

        Some((after, one_step(self.name(), expr, after)))
    }
}

/// Hyperbolic Pythagorean identity: `a·cosh²(u) − a·sinh²(u) → a`.
///
/// Unlike [`SinCosIdentity`] (same-sign coefficients), the Python surface builds
/// subtraction as `Add([cosh², Mul([-1, sinh²])])`, so the coefficients are
/// opposite in sign: empty/`a` on the cosh term and `[-1]`/`[-1, …a…]` on the
/// sinh term.  Matched pairs collapse to the shared magnitude `a`:
///
/// - `cosh²(u) − sinh²(u) → 1`,
/// - `2·cosh²(u) − 2·sinh²(u) → 2`,
/// - `a·cosh²(u) − a·sinh²(u) → a`.
///
/// The cosh coefficient must be sign-positive (no literal `-1` factor); the
/// sinh coefficient must carry exactly one `-1` whose remainder matches the
/// cosh coefficient as a multiset.
pub struct CoshSinhIdentity;

impl RewriteRule for CoshSinhIdentity {
    fn name(&self) -> &'static str {
        "cosh_sq_minus_sinh_sq"
    }

    fn apply(&self, expr: ExprId, pool: &ExprPool) -> Option<(ExprId, DerivationLog)> {
        let args = match pool.get(expr) {
            ExprData::Add(v) => v,
            _ => return None,
        };

        // Positive term `a·cosh²(u)` (no `-1` factor in the coefficient).
        for (ci, &cosh_term) in args.iter().enumerate() {
            let Some((u, cosh_coeff)) = split_trig_sq("cosh", cosh_term, pool) else {
                continue;
            };
            if coeff_has_neg_one(&cosh_coeff, pool) {
                continue;
            }
            // Negative term `(-1)·a·sinh²(u)` with the same `u` and magnitude `a`.
            for (si, &sinh_term) in args.iter().enumerate() {
                if si == ci {
                    continue;
                }
                let Some((su, sinh_coeff)) = split_trig_sq("sinh", sinh_term, pool) else {
                    continue;
                };
                if su != u {
                    continue;
                }
                let Some(rest) = strip_one_neg_one(&sinh_coeff, pool) else {
                    continue;
                };
                if !coeff_multiset_eq(&cosh_coeff, &rest, pool) {
                    continue;
                }

                let coeff_expr = match cosh_coeff.len() {
                    0 => pool.integer(1_i32),
                    1 => cosh_coeff[0],
                    _ => pool.mul(cosh_coeff.clone()),
                };

                let mut new_args: Vec<ExprId> = args
                    .iter()
                    .enumerate()
                    .filter(|&(i, _)| i != ci && i != si)
                    .map(|(_, &a)| a)
                    .collect();
                new_args.push(coeff_expr);
                new_args = fold_numeric_terms(new_args, pool);

                let after = match new_args.len() {
                    0 => pool.integer(0_i32),
                    1 => new_args[0],
                    _ => pool.add(new_args),
                };
                return Some((after, one_step(self.name(), expr, after)));
            }
        }
        None
    }
}

/// Multi-angle Pythagorean identity: `c·sin²(u) + c·cos²(u) → c` where the
/// shared coefficient `c` may itself contain *other* trig-squared factors with
/// **different** arguments.
///
/// This generalizes [`SinCosIdentity`], whose `split_trig_sq` bails as soon as
/// a term holds more than one trig-squared factor.  When two angles interleave —
/// as in a direction-cosine matrix — entries look like
///
/// ```text
/// cos²(θ)·sin²(φ) + cos²(θ)·cos²(φ)
/// ```
///
/// Here each term carries *two* trig-squared factors (`cos²(θ)` and the
/// `sin²/cos²(φ)` pair).  Keyed on the inner angle `φ`, the matching `cos²(θ)`
/// is just part of the coefficient, so the pair collapses to `cos²(θ)`.  Fed
/// back through the same rule (now with `sin²(θ) + cos²(θ)`) the whole `RᵀR`
/// diagonal entry reaches `1`.
///
/// The coefficient match is a multiset comparison, so factor order is
/// irrelevant and a single `sin²`/`cos²(u)` factor per term is required (terms
/// with two `sin²(u)` for the *same* `u` are left untouched).
pub struct PythagoreanMultiAngle;

impl RewriteRule for PythagoreanMultiAngle {
    fn name(&self) -> &'static str {
        "pythagorean_multi_angle"
    }

    fn apply(&self, expr: ExprId, pool: &ExprPool) -> Option<(ExprId, DerivationLog)> {
        let args = match pool.get(expr) {
            ExprData::Add(v) => v,
            _ => return None,
        };
        if args.len() < 2 {
            return None;
        }

        // For each term, enumerate every angle `u` that appears as a sin²(u)
        // factor, and try to find a partner cos²(u) term with the same
        // coefficient multiset (where the partner's coefficient excludes its
        // own cos²(u) factor).
        for (sin_i, &sin_term) in args.iter().enumerate() {
            for u in trig_sq_angles("sin", sin_term, pool) {
                let Some(sin_coeff) = split_trig_sq_for_angle("sin", u, sin_term, pool) else {
                    continue;
                };
                for (cos_i, &cos_term) in args.iter().enumerate() {
                    if cos_i == sin_i {
                        continue;
                    }
                    let Some(cos_coeff) = split_trig_sq_for_angle("cos", u, cos_term, pool) else {
                        continue;
                    };
                    if !coeff_multiset_eq(&sin_coeff, &cos_coeff, pool) {
                        continue;
                    }
                    // Collapse: replace both terms with the shared coefficient.
                    let coeff_expr = match sin_coeff.len() {
                        0 => pool.integer(1_i32),
                        1 => sin_coeff[0],
                        _ => pool.mul(sin_coeff.clone()),
                    };
                    let mut new_args: Vec<ExprId> = args
                        .iter()
                        .enumerate()
                        .filter(|&(k, _)| k != sin_i && k != cos_i)
                        .map(|(_, &a)| a)
                        .collect();
                    new_args.push(coeff_expr);
                    new_args = fold_numeric_terms(new_args, pool);
                    let after = match new_args.len() {
                        0 => pool.integer(0_i32),
                        1 => new_args[0],
                        _ => pool.add(new_args),
                    };
                    if after == expr {
                        return None;
                    }
                    return Some((after, one_step(self.name(), expr, after)));
                }
            }
        }
        None
    }
}

/// Double-angle for sine: `2·sin(u)·cos(u) → sin(2u)`.
///
/// Fires on a `Mul` containing the literal factor `2`, a `sin(u)` and a
/// `cos(u)` with the *same* argument `u`.  Any further factors are preserved,
/// so `k·2·sin(u)·cos(u) → k·sin(2u)`.
pub struct SinDoubleAngle;

impl RewriteRule for SinDoubleAngle {
    fn name(&self) -> &'static str {
        "sin_double_angle"
    }

    fn apply(&self, expr: ExprId, pool: &ExprPool) -> Option<(ExprId, DerivationLog)> {
        let factors = match pool.get(expr) {
            ExprData::Mul(v) => v,
            _ => return None,
        };

        let two_pos = factors
            .iter()
            .position(|&f| pool.with(f, |d| matches!(d, ExprData::Integer(n) if n.0 == 2)))?;
        let sin_pos = factors
            .iter()
            .position(|&f| func_arg("sin", f, pool).is_some())?;
        let u = func_arg("sin", factors[sin_pos], pool).unwrap();
        let cos_pos = factors
            .iter()
            .enumerate()
            .position(|(i, &f)| i != sin_pos && func_arg("cos", f, pool) == Some(u))?;

        if two_pos == sin_pos || two_pos == cos_pos {
            return None;
        }

        let two = pool.integer(2_i32);
        let double_u = pool.mul(vec![two, u]);
        let sin_2u = pool.func("sin", vec![double_u]);

        let mut rest: Vec<ExprId> = factors
            .into_iter()
            .enumerate()
            .filter(|&(i, _)| i != two_pos && i != sin_pos && i != cos_pos)
            .map(|(_, f)| f)
            .collect();
        rest.push(sin_2u);
        let after = match rest.len() {
            1 => rest[0],
            _ => pool.mul(rest),
        };
        Some((after, one_step(self.name(), expr, after)))
    }
}

/// Double-angle for cosine: `cos²(u) − sin²(u) → cos(2u)`.
///
/// Fires on an `Add` containing `cos²(u)` and `(-1)·sin²(u)` with the same
/// argument `u`.  Remaining terms are preserved.
pub struct CosDoubleAngle;

impl RewriteRule for CosDoubleAngle {
    fn name(&self) -> &'static str {
        "cos_double_angle"
    }

    fn apply(&self, expr: ExprId, pool: &ExprPool) -> Option<(ExprId, DerivationLog)> {
        let args = match pool.get(expr) {
            ExprData::Add(v) => v,
            _ => return None,
        };

        // `cos²(u)` term (coefficient must be +1, i.e. no leftover factors).
        let mut cos_hit = None;
        for (i, &a) in args.iter().enumerate() {
            if let Some((u, coeff)) = split_trig_sq("cos", a, pool) {
                if coeff.is_empty() {
                    cos_hit = Some((i, u));
                    break;
                }
            }
        }
        let (cos_idx, u) = cos_hit?;

        // `(-1)·sin²(u)` term.
        let mut sin_idx = None;
        for (i, &a) in args.iter().enumerate() {
            if i == cos_idx {
                continue;
            }
            if let Some((su, coeff)) = split_trig_sq("sin", a, pool) {
                if su == u
                    && coeff.len() == 1
                    && pool.with(coeff[0], |d| matches!(d, ExprData::Integer(n) if n.0 == -1))
                {
                    sin_idx = Some(i);
                    break;
                }
            }
        }
        let sin_idx = sin_idx?;

        let two = pool.integer(2_i32);
        let double_u = pool.mul(vec![two, u]);
        let cos_2u = pool.func("cos", vec![double_u]);

        let mut rest: Vec<ExprId> = args
            .into_iter()
            .enumerate()
            .filter(|&(i, _)| i != cos_idx && i != sin_idx)
            .map(|(_, a)| a)
            .collect();
        rest.push(cos_2u);
        let after = match rest.len() {
            1 => rest[0],
            _ => pool.add(rest),
        };
        Some((after, one_step(self.name(), expr, after)))
    }
}

/// Angle-subtraction for sine: `c·sin(a)·cos(b) − c·cos(a)·sin(b) → c·sin(a−b)`.
///
/// Fires on an `Add` containing a positive product `c·sin(a)·cos(b)` and a
/// negative product `(-1)·c·cos(a)·sin(b)` that share the **same** coefficient
/// multiset `c` (numeric or symbolic, possibly empty — the bare
/// `sin(a)cos(b) − cos(a)sin(b)` case).  The matched pair is replaced by
/// `c·sin(a−b)`; unrelated terms are preserved.
///
/// The coefficient match is the angle-identity analogue of the coefficient-aware
/// Pythagorean rule: it lets the 2-link Jacobian determinant
/// `l1·l2·cos(θ1)·sin(θ1+θ2) − l1·l2·sin(θ1)·cos(θ1+θ2)` collapse to
/// `l1·l2·sin(θ2)` even though `l1·l2` is shared across both terms.
pub struct SinAngleSub;

impl RewriteRule for SinAngleSub {
    fn name(&self) -> &'static str {
        "sin_angle_sub"
    }

    fn apply(&self, expr: ExprId, pool: &ExprPool) -> Option<(ExprId, DerivationLog)> {
        let args = match pool.get(expr) {
            ExprData::Add(v) => v,
            _ => return None,
        };

        // Positive term `c·sin(a)·cos(b)` (coefficient must be sign-positive,
        // i.e. carry no `-1` factor).
        for (pi, &pos) in args.iter().enumerate() {
            let Some((a, b, pos_coeff)) = split_trig_pair("sin", "cos", pos, pool) else {
                continue;
            };
            if coeff_has_neg_one(&pos_coeff, pool) {
                continue;
            }
            // Negative term `(-1)·c·cos(a)·sin(b)` with the same (a, b) and the
            // same coefficient multiset `c`.
            for (ni, &neg) in args.iter().enumerate() {
                if ni == pi {
                    continue;
                }
                let Some((na, nb, neg_coeff)) = split_trig_pair("cos", "sin", neg, pool) else {
                    continue;
                };
                if (na, nb) != (a, b) {
                    continue;
                }
                let Some(rest) = strip_one_neg_one(&neg_coeff, pool) else {
                    continue;
                };
                if !coeff_multiset_eq(&pos_coeff, &rest, pool) {
                    continue;
                }
                let diff = sub(a, b, pool);
                let sin_diff = pool.func("sin", vec![diff]);
                let replacement = attach_coeff(&pos_coeff, sin_diff, pool);
                let after = rebuild_add_replacing(&args, pi, ni, replacement, pool);
                return Some((after, one_step(self.name(), expr, after)));
            }
        }
        None
    }
}

/// Angle-subtraction for cosine: `c·cos(a)·cos(b) + c·sin(a)·sin(b) → c·cos(a−b)`.
///
/// Coefficient-aware in the same way as [`SinAngleSub`]: both products must
/// share the same coefficient multiset `c` (numeric or symbolic, possibly
/// empty).
pub struct CosAngleSub;

impl RewriteRule for CosAngleSub {
    fn name(&self) -> &'static str {
        "cos_angle_sub"
    }

    fn apply(&self, expr: ExprId, pool: &ExprPool) -> Option<(ExprId, DerivationLog)> {
        let args = match pool.get(expr) {
            ExprData::Add(v) => v,
            _ => return None,
        };

        for (ci, &cc) in args.iter().enumerate() {
            let Some((a, b, cos_coeff)) = split_trig_pair("cos", "cos", cc, pool) else {
                continue;
            };
            if coeff_has_neg_one(&cos_coeff, pool) {
                continue;
            }
            for (si, &ss) in args.iter().enumerate() {
                if si == ci {
                    continue;
                }
                // `c·sin(a)·sin(b)` with the same (a, b) — order-insensitive —
                // and the same coefficient multiset.
                let Some((sa, sb, sin_coeff)) = split_trig_pair("sin", "sin", ss, pool) else {
                    continue;
                };
                if !((sa == a && sb == b) || (sa == b && sb == a)) {
                    continue;
                }
                if !coeff_multiset_eq(&cos_coeff, &sin_coeff, pool) {
                    continue;
                }
                let diff = sub(a, b, pool);
                let cos_diff = pool.func("cos", vec![diff]);
                let replacement = attach_coeff(&cos_coeff, cos_diff, pool);
                let after = rebuild_add_replacing(&args, ci, si, replacement, pool);
                return Some((after, one_step(self.name(), expr, after)));
            }
        }
        None
    }
}

/// Return all trigonometric identity rules.
///
/// The set leads with the structural normalizers [`FlattenMul`]/[`FlattenAdd`]
/// so the AC-sensitive identity rules below (Pythagorean, double-angle,
/// angle-subtraction) see fully flattened `Add`/`Mul` nodes even when the input
/// arrives as nested binary trees (as it does from the Python surface, which
/// builds `a*b*c` as `a*(b*c)`).  Both normalizers only restructure nested
/// `Add`/`Mul`; they perform no arithmetic and so cannot introduce regressions.
pub fn trig_rules() -> Vec<Box<dyn RewriteRule>> {
    vec![
        Box::new(FlattenMul),
        Box::new(FlattenAdd),
        Box::new(SinNeg),
        Box::new(CosNeg),
        Box::new(TanExpand),
        Box::new(SinCosIdentity),
        Box::new(CoshSinhIdentity),
        Box::new(SinDoubleAngle),
        Box::new(CosDoubleAngle),
        Box::new(SinAngleSub),
        Box::new(CosAngleSub),
    ]
}

/// Trigonometric **normal-form** rule set: the full algebraic core *with
/// bounded polynomial expansion* (`ExpandPow` + `ExpandMul`) plus the
/// sin/cos-polynomial trig identities — argument-sign normalization
/// ([`SinNeg`]/[`CosNeg`]) and the Pythagorean identities
/// ([`SinCosIdentity`] and its multi-angle generalization
/// [`PythagoreanMultiAngle`]).
///
/// Unlike [`trig_rules`] — which carries only the trig identities and so cannot
/// even multiply out a product of rotations — this bundle composes
/// expansion → constant folding → like-term collection → Pythagorean
/// reduction into a single fixed-point run.  It is what
/// [`simplify_trig_normal_form`](super::engine::simplify_trig_normal_form) uses
/// to collapse `Rᵀ·R − I → 0` for a direction-cosine matrix in one call.
///
/// # Why no double-angle / angle-sum rules
///
/// The reduction works by driving everything into a canonical **sin/cos
/// monomial polynomial** where like terms cancel.  Folding rules such as
/// `2·sin·cos → sin(2u)` or `sin·cos ± cos·sin → sin(u±v)`
/// ([`SinDoubleAngle`], [`CosDoubleAngle`], [`SinAngleSub`], [`CosAngleSub`])
/// are deliberately **excluded**: they pull terms *out* of that monomial basis
/// into compound-angle functions, and because they only fire when the
/// coefficient is isolable, they collapse one term of a cancelling pair but not
/// its partner — leaving a non-zero `sin(2u)·X − 2·sin·cos·X` residue that can
/// never close.  Pythagorean reduction in the pure monomial basis is both
/// complete for orthogonality probes and cheap.
///
/// # Scope
///
/// The expansion rules are bounded (`ExpandPow` caps the literal exponent it
/// unfolds and distributes straight to a flat sum, so it never oscillates with
/// the factor-collecting rule), so this set is heavier than the default
/// simplifier and is **opt-in** — it is never wired into
/// [`simplify`](super::engine::simplify).  It targets real-argument sin/cos
/// polynomials (DCM / rotation entries); it is not a complete decision
/// procedure for arbitrary trigonometric expressions and does not introduce
/// compound-angle (`sin(2u)`, `sin(u+v)`, …) forms.
pub fn trig_normal_form_rules() -> Vec<Box<dyn RewriteRule>> {
    let cfg = super::engine::SimplifyConfig {
        expand: true,
        ..Default::default()
    };
    let mut rules = super::engine::rules_for_config(&cfg);
    // Append the sin/cos-polynomial identities only.  Compound-angle folding
    // rules are intentionally omitted — see the doc comment above.
    rules.push(Box::new(SinNeg));
    rules.push(Box::new(CosNeg));
    rules.push(Box::new(SinCosIdentity));
    rules.push(Box::new(PythagoreanMultiAngle));
    rules
}

// ---------------------------------------------------------------------------
// log / exp identity rules
// ---------------------------------------------------------------------------

/// `log(exp(x)) → x` when `x` is real-valued.
///
/// Over ℂ the identity fails whenever `Im(x) ∉ (−π, π]` on the principal
/// branch. The rule therefore requires every free symbol in `x` to live in a
/// real subdomain (`Real` / `Integer` / `Positive` / …); `Domain::Complex`
/// (including `I`) refuses the rewrite.
pub struct LogOfExp;

impl RewriteRule for LogOfExp {
    fn name(&self) -> &'static str {
        "log_of_exp"
    }

    fn apply(&self, expr: ExprId, pool: &ExprPool) -> Option<(ExprId, DerivationLog)> {
        let arg = func_arg("log", expr, pool)?;
        let inner = func_arg("exp", arg, pool)?;
        if !is_real_valued(inner, pool) {
            return None;
        }
        Some((inner, one_step(self.name(), expr, inner)))
    }
}

/// `exp(log(x)) → x` (requires `x > 0`).
///
/// Not registered in [`log_exp_rules`]: the identity is branch-cut sensitive and
/// only fires via the colored e-graph when an explicit or static
/// [`crate::deriv::SideCondition::Positive`] fact is present. Prefer
/// [`crate::simplify::AssumptionContext`] or `Domain::Positive` symbols.
pub struct ExpOfLog;

impl RewriteRule for ExpOfLog {
    fn name(&self) -> &'static str {
        "exp_of_log"
    }

    fn apply(&self, expr: ExprId, pool: &ExprPool) -> Option<(ExprId, DerivationLog)> {
        // Intentionally a no-op in the ungated rule engine. Conditional firing
        // lives in `colored_egraph::rule_exp_of_log`.
        let _ = (expr, pool);
        None
    }
}

/// `log(a * b) → log(a) + log(b)` (requires positive factors).
///
/// Not registered in [`log_exp_rules`]; gated via the colored e-graph's
/// `log_of_product_positive` rule under matching positivity facts.
pub struct LogOfProduct;

impl RewriteRule for LogOfProduct {
    fn name(&self) -> &'static str {
        "log_of_product"
    }

    fn apply(&self, expr: ExprId, pool: &ExprPool) -> Option<(ExprId, DerivationLog)> {
        let _ = (expr, pool);
        None
    }
}

/// `log(a^n) → n * log(a)` (requires `a > 0`).
///
/// Not registered in [`log_exp_rules`]; gated via the colored e-graph under a
/// [`crate::deriv::SideCondition::Positive`] fact on the base.
pub struct LogOfPow;

impl RewriteRule for LogOfPow {
    fn name(&self) -> &'static str {
        "log_of_pow"
    }

    fn apply(&self, expr: ExprId, pool: &ExprPool) -> Option<(ExprId, DerivationLog)> {
        let _ = (expr, pool);
        None
    }
}

/// `log(x) + log(y) + ⋯ → log(x·y·⋯)` (requires every argument positive).
///
/// Not registered in [`log_exp_rules`]; gated via the colored e-graph. Inverse
/// of the colored `log_of_product_positive` rule (also assumption-gated).
pub struct SumOfLogs;

impl RewriteRule for SumOfLogs {
    fn name(&self) -> &'static str {
        "sum_of_logs"
    }

    fn apply(&self, expr: ExprId, pool: &ExprPool) -> Option<(ExprId, DerivationLog)> {
        let _ = (expr, pool);
        None
    }
}

/// `log(a · b⁻¹ · ⋯) → log(a) − log(b) − ⋯` (requires positive factors).
///
/// Not registered in [`log_exp_rules`]; gated via the colored e-graph. Fires
/// only when the argument is a product containing at least one negative
/// integer power (canonical quotient form).
pub struct LogOfQuotient;

impl RewriteRule for LogOfQuotient {
    fn name(&self) -> &'static str {
        "log_of_quotient"
    }

    fn apply(&self, expr: ExprId, pool: &ExprPool) -> Option<(ExprId, DerivationLog)> {
        let _ = (expr, pool);
        None
    }
}

/// `c · exp(x) · exp(y) · ⋯ → c · exp(x + y + ⋯)`.
///
/// Unconditionally valid over ℂ (unlike the log product/sum rules).
///
/// Non-`exp` factors are carried through untouched, so the rule also fires on
/// mixed products such as `−1 · exp(a) · exp(a)`.  Those arise constantly in
/// Gaussian elimination (`row − factor · pivot_row`) and are exactly the shape
/// whose merged form has to be recognised for the zero test in
/// [`crate::matrix`] to prove a row dependency (see `matrix::zero_test`).
pub struct ProductOfExps;

impl RewriteRule for ProductOfExps {
    fn node_kinds(&self) -> NodeKinds {
        NodeKinds::MUL
    }

    fn name(&self) -> &'static str {
        "product_of_exps"
    }

    fn apply(&self, expr: ExprId, pool: &ExprPool) -> Option<(ExprId, DerivationLog)> {
        let factors = match pool.get(expr) {
            ExprData::Mul(v) if v.len() >= 2 => v,
            _ => return None,
        };
        let mut args = Vec::new();
        let mut rest = Vec::new();
        for f in factors {
            match func_arg("exp", f, pool) {
                Some(a) => args.push(a),
                None => rest.push(f),
            }
        }
        // One `exp` factor is already merged; rewriting it would not terminate.
        if args.len() < 2 {
            return None;
        }
        let merged = pool.func("exp", vec![pool.add(args)]);
        let after = if rest.is_empty() {
            merged
        } else {
            rest.push(merged);
            pool.mul(rest)
        };
        Some((after, one_step(self.name(), expr, after)))
    }
}

/// `exp(x)^n → exp(n·x)` for a literal integer `n`.
///
/// Unconditionally valid over ℂ for integer exponents: `exp` is a homomorphism
/// from `(ℂ, +)` to `(ℂ*, ·)` and integer powers are iterated multiplication,
/// so no branch is chosen.  Non-integer exponents are left alone — `exp(x)^(1/2)`
/// and `exp(x/2)` differ by a branch of the square root.
///
/// Without this rule `exp(a)²` and `exp(2a)` are two normal forms for the same
/// function and their difference never collects to `0`, which is what let
/// `Matrix::rank` report a full-rank verdict for a rank-deficient matrix.
pub struct PowOfExp;

impl RewriteRule for PowOfExp {
    fn node_kinds(&self) -> NodeKinds {
        NodeKinds::POW
    }

    fn name(&self) -> &'static str {
        "pow_of_exp"
    }

    fn apply(&self, expr: ExprId, pool: &ExprPool) -> Option<(ExprId, DerivationLog)> {
        let ExprData::Pow { base, exp } = pool.get(expr) else {
            return None;
        };
        if !is_integer_literal(exp, pool) {
            return None;
        }
        let inner = func_arg("exp", base, pool)?;
        let after = pool.func("exp", vec![pool.mul(vec![exp, inner])]);
        Some((after, one_step(self.name(), expr, after)))
    }
}

/// Return the default log/exp identity rules.
///
/// Includes `log(exp(x))→x` only when `x` is real-valued (see [`LogOfExp`]),
/// `exp(x)·exp(y)→exp(x+y)` and `exp(x)^n→exp(n·x)` (both valid over ℂ).
/// Branch-cut sensitive rewrites (`exp(log(x))→x`, `log(x)+log(y)→log(xy)`,
/// `log(a^n)→n·log(a)`, `log(a/b)→log(a)−log(b)`, `log(ab)→log a+log b`) live
/// exclusively in the colored e-graph and require matching
/// [`crate::simplify::SimplifyConfig::assumptions`] /
/// [`crate::simplify::AssumptionContext`] facts (or `Domain::Positive`
/// symbols). Use [`log_exp_rules_safe`] for the empty complex-safe set.
///
/// One arithmetic rule joins them: [`SubSelf`], which *collects* the result.
/// With the log/exp rules alone, `exp(a)·exp(a) − exp(a+a)` normalises to
/// `exp(a+a) + (−1)·exp(a+a)` and then stops, because nothing in the log/exp
/// set knows that `X + (−1)·X` is `0`. Reporting that non-zero was the direct
/// cause of a wrong `Matrix::rank`.  `SubSelf` also normalises the exponents
/// themselves (`a + a → 2·a`), which is what makes the two spellings of the
/// merged `exp` the same node in the first place.
///
/// Deliberately *just* that one rule rather than all of
/// [`crate::simplify::engine::default_rules`]: the whole default set collects
/// the same expression, but every extra rule is tried against every node on
/// every pass, and this set is the hot path of `simplify_log_exp` (an 18%
/// slowdown on the depth-4 `log(exp(…))` benchmark). Callers who want general
/// arithmetic have [`crate::simplify::engine::simplify`] for it.
pub fn log_exp_rules() -> Vec<Box<dyn RewriteRule>> {
    vec![
        Box::new(LogOfExp),
        Box::new(ProductOfExps),
        Box::new(PowOfExp),
        Box::new(SubSelf),
    ]
}

/// Log/exp rules that are safe for complex numbers (no branch-cut rewrites).
///
/// Empty: even the inverse cancellations assume a real/positive domain for
/// the principal branch, so callers that need complex-safe behaviour get no
/// rewrites here.
pub fn log_exp_rules_safe() -> Vec<Box<dyn RewriteRule>> {
    vec![]
}

// ---------------------------------------------------------------------------
// R-5: Pattern-driven user rewrite rules
// ---------------------------------------------------------------------------

/// A rewrite rule specified as a (lhs pattern, rhs template) pair.
///
/// When the rule fires, all wildcards bound by matching `lhs` against the
/// current expression are substituted into `rhs`.
///
/// # Wildcard convention
///
/// Any `Symbol` whose name starts with a lower-case letter is a wildcard.
///
/// # Example
///
/// ```
/// # use alkahest_cas::kernel::{Domain, ExprPool};
/// # use alkahest_cas::simplify::{simplify_with, SimplifyConfig};
/// # use alkahest_cas::simplify::rulesets::PatternRule;
/// # use alkahest_cas::pattern::Pattern;
/// # use alkahest_cas::simplify::rules::RewriteRule;
/// let pool = ExprPool::new();
/// let a = pool.symbol("a", Domain::Real);  // wildcard
/// let b = pool.symbol("b", Domain::Real);  // wildcard
/// // Rule: a*b + a*c → a*(b+c)  (factoring)
/// // lhs pattern: a*b  (simplified, as a*b is the structure)
/// // Here we demonstrate a simpler identity: a + a → 2*a
/// let lhs = pool.add(vec![a, a]);
/// let two_a = pool.mul(vec![pool.integer(2_i32), a]);
/// let rule = PatternRule::new(Pattern::from_expr(lhs), two_a);
/// let x = pool.symbol("x", Domain::Real);
/// let expr = pool.add(vec![x, x]);
/// let r = simplify_with(expr, &pool, &[Box::new(rule)], SimplifyConfig::default());
/// // x + x → 2*x
/// ```
#[derive(Clone)]
pub struct PatternRule {
    pub lhs: Pattern,
    pub rhs: ExprId,
    name: &'static str,
    /// Noncommutative *sequence wildcards* of `lhs` (F20): each matches a
    /// contiguous, possibly empty, run of factors of a noncommutative product.
    seq_vars: Vec<ExprId>,
}

/// Pattern rules plus a discrimination-net index for O(1) head lookup.
pub struct PatternRuleSet {
    rules: Vec<PatternRule>,
    index: DiscriminationIndex,
}

impl PatternRuleSet {
    pub fn new(rules: Vec<PatternRule>, pool: &ExprPool) -> Self {
        let heads = rules.iter().map(|r| pattern_head(r.lhs.root, pool));
        let index = DiscriminationIndex::build(heads);
        PatternRuleSet { rules, index }
    }

    pub fn rules(&self) -> &[PatternRule] {
        &self.rules
    }

    pub fn index(&self) -> &DiscriminationIndex {
        &self.index
    }

    pub fn as_dyn_rules(&self) -> Vec<Box<dyn RewriteRule>> {
        self.rules
            .iter()
            .map(|r| Box::new(r.clone()) as Box<dyn RewriteRule>)
            .collect()
    }
}

impl PatternRule {
    pub fn new(lhs: Pattern, rhs: ExprId) -> Self {
        PatternRule {
            lhs,
            rhs,
            name: "pattern_rule",
            seq_vars: Vec::new(),
        }
    }

    pub fn named(lhs: Pattern, rhs: ExprId, name: &'static str) -> Self {
        PatternRule {
            lhs,
            rhs,
            name,
            seq_vars: Vec::new(),
        }
    }

    /// Declare noncommutative symbols of the left-hand side to be *sequence
    /// wildcards*: `A·X·B` with `X` a sequence wildcard matches `A`, then any
    /// contiguous run of noncommutative factors (possibly none), then `B`,
    /// inside a noncommutative product, and `X` in the right-hand side is
    /// replaced by that run. Matching is leftmost, and within it each
    /// sequence wildcard takes the **shortest** run that lets the rest match
    /// (backtracking in left-to-right order). A rule never fires on a lone
    /// factor, so it needs a product of at least two noncommutative factors.
    ///
    /// The left side must be a product of noncommutative factors in which
    /// every sequence variable is a direct factor (a variable occurring more than once must match equal runs), and at
    /// least one other factor must be present (a pattern of wildcards alone
    /// would match the empty word everywhere). The rule does not fire on a
    /// product of more than 2048 noncommutative factors, which bounds a rule
    /// that regrows its own redex.
    ///
    /// # Errors
    /// `E-NC-009` when these conditions fail.
    pub fn with_sequence_wildcards(
        mut self,
        vars: Vec<ExprId>,
        pool: &ExprPool,
    ) -> Result<Self, crate::algebra::NcError> {
        use crate::algebra::NcError;
        let bad = |reason: String| NcError::InvalidSequencePattern { reason };
        let args = pool
            .with(self.lhs.root, |d| match d {
                ExprData::Mul(v) => Some(v.clone()),
                _ => None,
            })
            .filter(|_| !pool.is_mult_commutative(self.lhs.root))
            .ok_or_else(|| {
                bad(format!(
                    "`{}` is not a product of noncommutative factors",
                    pool.display(self.lhs.root)
                ))
            })?;
        let probe = pool.symbol("__seq_probe__", crate::kernel::Domain::Real);
        for (i, &v) in vars.iter().enumerate() {
            let nc_sym = pool.with(v, |d| {
                matches!(
                    d,
                    ExprData::Symbol {
                        commutative: false,
                        ..
                    }
                )
            });
            if !nc_sym {
                return Err(bad(format!(
                    "sequence variable `{}` must be a noncommutative symbol",
                    pool.display(v)
                )));
            }
            if vars[..i].contains(&v) {
                return Err(bad(format!(
                    "sequence variable `{}` listed twice",
                    pool.display(v)
                )));
            }
            if !args.contains(&v) {
                return Err(bad(format!(
                    "sequence variable `{}` must occur as a direct factor of the left side",
                    pool.display(v)
                )));
            }
            // not hidden inside another factor (a power, a function, …)
            let m: std::collections::HashMap<ExprId, ExprId> = [(v, probe)].into_iter().collect();
            for &a in args.iter().filter(|&&a| a != v) {
                if crate::kernel::subs::subs(a, &m, pool) != a {
                    return Err(bad(format!(
                        "sequence variable `{}` occurs inside the factor `{}`",
                        pool.display(v),
                        pool.display(a)
                    )));
                }
            }
        }
        if args.iter().all(|a| vars.contains(a)) {
            return Err(bad(
                "the left side needs at least one factor that is not a sequence variable".into(),
            ));
        }
        self.seq_vars = vars;
        Ok(self)
    }

    /// The sequence wildcards declared with
    /// [`with_sequence_wildcards`](Self::with_sequence_wildcards).
    pub fn sequence_wildcards(&self) -> &[ExprId] {
        &self.seq_vars
    }
}

impl RewriteRule for PatternRule {
    fn name(&self) -> &'static str {
        self.name
    }

    fn apply(&self, expr: ExprId, pool: &ExprPool) -> Option<(ExprId, DerivationLog)> {
        // Try to match the pattern at the root (engine does bottom-up
        // traversal); failing that, inside a longer product (G10c).
        let after = if !self.seq_vars.is_empty() {
            rewrite_with_sequences(self.lhs.root, &self.seq_vars, self.rhs, expr, pool)?
        } else {
            match match_at_root(&self.lhs, expr, pool) {
                Some(subst) => subst.apply(self.rhs, pool),
                None => rewrite_inside_product(self.lhs.root, self.rhs, expr, pool)?,
            }
        };
        if after == expr {
            return None;
        }
        Some((after, one_step(self.name, expr, after)))
    }
}

/// Match `pattern` at the root of `expr` (no recursion into children).
fn match_at_root(pattern: &Pattern, expr: ExprId, pool: &ExprPool) -> Option<Substitution> {
    let empty = Substitution {
        bindings: std::collections::HashMap::new(),
    };
    match_root_node(pattern.root, expr, empty, pool)
}

fn match_root_node(
    pat: ExprId,
    expr: ExprId,
    subst: Substitution,
    pool: &ExprPool,
) -> Option<Substitution> {
    use crate::kernel::expr::ExprData as ED;

    enum PN {
        Wildcard(String),
        Symbol(String),
        Add(Vec<ExprId>),
        Mul(Vec<ExprId>),
        Pow(ExprId, ExprId),
        Func(String, Vec<ExprId>),
        Literal,
    }
    enum EN {
        Symbol(String),
        Add(Vec<ExprId>),
        Mul(Vec<ExprId>),
        Pow(ExprId, ExprId),
        Func(String, Vec<ExprId>),
        Other,
    }

    let pn = pool.with(pat, |d| match d {
        // A non-commutative symbol is an operator, never a wildcard: `a·a†`
        // means those two operators, whatever their names.
        ED::Symbol {
            name,
            commutative: true,
            ..
        } if name.starts_with(|c: char| c.is_lowercase()) => PN::Wildcard(name.clone()),
        ED::Symbol { name, .. } => PN::Symbol(name.clone()),
        ED::Add(v) => PN::Add(v.clone()),
        ED::Mul(v) => PN::Mul(v.clone()),
        ED::Pow { base, exp } => PN::Pow(*base, *exp),
        ED::Func { name, args } => PN::Func(name.clone(), args.clone()),
        // Integers (and every other literal) fall through to `Literal`, which
        // matches by node identity — exact, because the pool hash-conses
        // values.  Comparing through `to_i64()` collapsed every integer past
        // i64 to one value, so `f(2^64) → 0` rewrote `f(2^70)`.
        _ => PN::Literal,
    });

    let en = pool.with(expr, |d| match d {
        ED::Symbol { name, .. } => EN::Symbol(name.clone()),
        ED::Add(v) => EN::Add(v.clone()),
        ED::Mul(v) => EN::Mul(v.clone()),
        ED::Pow { base, exp } => EN::Pow(*base, *exp),
        ED::Func { name, args } => EN::Func(name.clone(), args.clone()),
        _ => EN::Other,
    });

    match pn {
        PN::Wildcard(name) => {
            let mut s = subst;
            match s.bindings.get(&name) {
                Some(&existing) if existing != expr => return None,
                _ => {
                    s.bindings.insert(name, expr);
                }
            }
            Some(s)
        }
        PN::Symbol(pname) => {
            if matches!(en, EN::Symbol(ref ename) if *ename == pname) {
                Some(subst)
            } else {
                None
            }
        }
        PN::Add(pargs) => {
            let EN::Add(eargs) = en else { return None };
            match_args_exact(&pargs, &eargs, subst, pool)
        }
        PN::Mul(pargs) => {
            let EN::Mul(eargs) = en else { return None };
            match_args_exact(&pargs, &eargs, subst, pool)
        }
        PN::Pow(pb, pe) => {
            let EN::Pow(eb, ee) = en else { return None };
            let s = match_root_node(pb, eb, subst, pool)?;
            match_root_node(pe, ee, s, pool)
        }
        PN::Func(pname, pargs) => {
            let EN::Func(ename, eargs) = en else {
                return None;
            };
            if pname != ename {
                return None;
            }
            match_args_exact(&pargs, &eargs, subst, pool)
        }
        PN::Literal => {
            if pat == expr {
                Some(subst)
            } else {
                None
            }
        }
    }
}

/// Rewrite one occurrence of a product pattern inside a longer product.
///
/// * Non-commutative product: the pattern's factors must match a
///   **contiguous** run of the product's factors, in order (`X·P` inside
///   `X·P·P`, but not inside `P·X·P`'s `P·X`). The run is replaced in place.
/// * Commutative product: the pattern's factors must match a **sub-multiset**
///   of the product's factors (`A·B` inside `A·B·D`); the matched factors are
///   replaced by the right-hand side and the rest are kept.
///
/// Only the first match (leftmost run / first assignment) is rewritten; the
/// engine's repeated passes reach the others.
fn rewrite_inside_product(
    pat: ExprId,
    rhs: ExprId,
    expr: ExprId,
    pool: &ExprPool,
) -> Option<ExprId> {
    let pargs = pool.with(pat, |d| match d {
        ExprData::Mul(v) => Some(v.clone()),
        _ => None,
    })?;
    let eargs = pool.with(expr, |d| match d {
        ExprData::Mul(v) => Some(v.clone()),
        _ => None,
    })?;
    let empty = || Substitution {
        bindings: std::collections::HashMap::new(),
    };
    if !pool.is_mult_commutative(expr) {
        // Read `ad·a·ad²` as the word `ad·a·ad·ad`, so `a·ad` is found
        // across the power.
        let pargs = unroll_nc_powers(&pargs, pool);
        let eargs = unroll_nc_powers(&eargs, pool);
        let k = pargs.len();
        if k == 0 || k > eargs.len() {
            return None;
        }
        for start in 0..=eargs.len() - k {
            if let Some(s) = match_args_exact(&pargs, &eargs[start..start + k], empty(), pool) {
                let mut out = Vec::with_capacity(eargs.len() - k + 1);
                out.extend_from_slice(&eargs[..start]);
                push_spliced(&mut out, s.apply(rhs, pool), pool);
                out.extend_from_slice(&eargs[start + k..]);
                return Some(pool.mul(out));
            }
        }
        return None;
    }
    if !pool.is_mult_commutative(pat) || pargs.is_empty() || pargs.len() >= eargs.len() {
        return None;
    }
    let mut used = vec![false; eargs.len()];
    let s = match_submultiset(&pargs, &eargs, &mut used, empty(), pool)?;
    let mut out = vec![s.apply(rhs, pool)];
    out.extend(
        eargs
            .iter()
            .zip(&used)
            .filter(|(_, &u)| !u)
            .map(|(&e, _)| e),
    );
    Some(pool.mul(out))
}

/// Push `e` onto a product's factor list, splicing in its factors when it is
/// itself a (noncommutative) product. Without this a replacement that
/// contains its own redex (`A·B → A·A·B`) nests one more `Mul` per pass and
/// the engine, which rewrites bottom-up at every level, doubles the work.
fn push_spliced(out: &mut Vec<ExprId>, e: ExprId, pool: &ExprPool) {
    let args = pool.with(e, |d| match d {
        ExprData::Mul(v) => Some(v.clone()),
        _ => None,
    });
    match args {
        Some(v) => {
            for a in v {
                push_spliced(out, a, pool);
            }
        }
        None => out.push(e),
    }
}

/// Matching steps one sequence-wildcard match may take before it gives up
/// (the rule then simply does not fire; the value is never wrong).
const MAX_SEQ_MATCH_STEPS: usize = 1_000_000;

/// A sequence-wildcard rule does not fire on a product of more than this many
/// noncommutative factors. A rule that regrows its own redex
/// (`A·X·B → A·A·X·B`) never reaches a fixpoint; this bounds how far it can
/// run when no budget is set (the active budget stops it earlier).
const MAX_SEQ_WORD: usize = 2048;

#[derive(Clone, Copy)]
enum PItem {
    Seq(ExprId),
    Fix(ExprId),
}

type SeqBinding = (ExprId, usize, usize);

fn match_seq(
    items: &[PItem],
    word: &[ExprId],
    pos: usize,
    subst: Substitution,
    seqb: &mut Vec<SeqBinding>,
    steps: &mut usize,
    pool: &ExprPool,
) -> Option<(usize, Substitution)> {
    *steps += 1;
    if *steps > MAX_SEQ_MATCH_STEPS {
        return None;
    }
    if *steps % 1024 == 0 && crate::budget::check().is_err() {
        *steps = MAX_SEQ_MATCH_STEPS + 1;
        return None;
    }
    let Some((&first, rest)) = items.split_first() else {
        return Some((pos, subst));
    };
    match first {
        PItem::Fix(p) => {
            if pos >= word.len() {
                return None;
            }
            let s = match_root_node(p, word[pos], subst, pool)?;
            match_seq(rest, word, pos + 1, s, seqb, steps, pool)
        }
        PItem::Seq(v) => {
            if let Some(&(_, b0, b1)) = seqb.iter().find(|(x, _, _)| *x == v) {
                let len = b1 - b0;
                if pos + len > word.len() || word[pos..pos + len] != word[b0..b1] {
                    return None;
                }
                return match_seq(rest, word, pos + len, subst, seqb, steps, pool);
            }
            for len in 0..=word.len() - pos {
                seqb.push((v, pos, pos + len));
                if let Some(r) = match_seq(rest, word, pos + len, subst.clone(), seqb, steps, pool)
                {
                    return Some(r);
                }
                seqb.pop();
                if *steps > MAX_SEQ_MATCH_STEPS {
                    return None;
                }
            }
            None
        }
    }
}

/// Rewrite the leftmost match of a pattern with sequence wildcards inside a
/// noncommutative product (see [`PatternRule::with_sequence_wildcards`]).
/// Commutative factors of the product (coefficients) are set aside and kept.
fn rewrite_with_sequences(
    pat: ExprId,
    seq_vars: &[ExprId],
    rhs: ExprId,
    expr: ExprId,
    pool: &ExprPool,
) -> Option<ExprId> {
    let pargs = pool.with(pat, |d| match d {
        ExprData::Mul(v) => Some(v.clone()),
        _ => None,
    })?;
    let eargs = pool.with(expr, |d| match d {
        ExprData::Mul(v) => Some(v.clone()),
        _ => None,
    })?;
    let (coeffs, nc): (Vec<ExprId>, Vec<ExprId>) = eargs
        .into_iter()
        .partition(|&a| pool.is_mult_commutative(a));
    if nc.len() < 2 {
        return None;
    }
    let word = unroll_nc_powers(&nc, pool);
    if word.len() > MAX_SEQ_WORD {
        return None;
    }
    let mut items: Vec<PItem> = Vec::new();
    for a in pargs {
        if seq_vars.contains(&a) {
            items.push(PItem::Seq(a));
        } else {
            for f in unroll_nc_powers(&[a], pool) {
                items.push(PItem::Fix(f));
            }
        }
    }
    let mut steps = 0usize;
    for start in 0..=word.len() {
        let mut seqb = Vec::new();
        let empty = Substitution {
            bindings: std::collections::HashMap::new(),
        };
        if let Some((end, subst)) =
            match_seq(&items, &word, start, empty, &mut seqb, &mut steps, pool)
        {
            let mut mapping = std::collections::HashMap::new();
            for &(v, b0, b1) in &seqb {
                let run = &word[b0..b1];
                let val = match run.len() {
                    0 => pool.integer(1_i32),
                    1 => run[0],
                    _ => pool.mul(run.to_vec()),
                };
                mapping.insert(v, val);
            }
            let replaced = subst.apply(rhs, pool);
            let replaced = crate::kernel::subs::subs(replaced, &mapping, pool);
            let mut out = coeffs;
            out.extend_from_slice(&word[..start]);
            push_spliced(&mut out, replaced, pool);
            out.extend_from_slice(&word[end..]);
            return Some(pool.mul(out));
        }
        if steps > MAX_SEQ_MATCH_STEPS {
            return None;
        }
    }
    None
}

/// Unroll `b^n` (a non-commutative base, small positive integer `n`) into
/// `n` copies of `b`, leaving every other factor as it is.
fn unroll_nc_powers(args: &[ExprId], pool: &ExprPool) -> Vec<ExprId> {
    const MAX_UNROLL: i64 = 64;
    let mut out = Vec::with_capacity(args.len());
    for &a in args {
        let unrolled = pool.with(a, |d| match d {
            ExprData::Pow { base, exp } if !pool.is_mult_commutative(*base) => {
                pool.with(*exp, |e| match e {
                    ExprData::Integer(n) => {
                        n.0.to_i64()
                            .filter(|&n| (1..=MAX_UNROLL).contains(&n))
                            .map(|n| (*base, n as usize))
                    }
                    _ => None,
                })
            }
            _ => None,
        });
        match unrolled {
            Some((b, n)) => out.extend(std::iter::repeat(b).take(n)),
            None => out.push(a),
        }
    }
    out
}

/// Assign each pattern factor to a distinct, still unused product factor
/// (backtracking), consistently with the bindings made so far.
fn match_submultiset(
    pargs: &[ExprId],
    eargs: &[ExprId],
    used: &mut [bool],
    subst: Substitution,
    pool: &ExprPool,
) -> Option<Substitution> {
    let Some((&p, rest)) = pargs.split_first() else {
        return Some(subst);
    };
    for i in 0..eargs.len() {
        if used[i] {
            continue;
        }
        if let Some(s) = match_root_node(p, eargs[i], subst.clone(), pool) {
            used[i] = true;
            if let Some(done) = match_submultiset(rest, eargs, used, s, pool) {
                return Some(done);
            }
            used[i] = false;
        }
    }
    None
}

fn match_args_exact(
    pat_args: &[ExprId],
    expr_args: &[ExprId],
    subst: Substitution,
    pool: &ExprPool,
) -> Option<Substitution> {
    if pat_args.len() != expr_args.len() {
        return None;
    }
    let mut s = subst;
    for (&p, &e) in pat_args.iter().zip(expr_args.iter()) {
        s = match_root_node(p, e, s, pool)?;
    }
    Some(s)
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

fn func_arg(name: &str, expr: ExprId, pool: &ExprPool) -> Option<ExprId> {
    pool.with(expr, |data| match data {
        ExprData::Func { name: n, args } if n == name && args.len() == 1 => Some(args[0]),
        _ => None,
    })
}

/// If `expr` is `(-1) * inner` or `inner * (-1)`, return `inner`.
fn neg_inner(expr: ExprId, pool: &ExprPool) -> Option<ExprId> {
    let args = match pool.get(expr) {
        ExprData::Mul(v) => v,
        _ => return None,
    };
    let neg1_pos = args
        .iter()
        .position(|&a| pool.with(a, |d| matches!(d, ExprData::Integer(n) if n.0 == -1)))?;
    let others: Vec<ExprId> = args
        .into_iter()
        .enumerate()
        .filter(|&(i, _)| i != neg1_pos)
        .map(|(_, a)| a)
        .collect();
    Some(match others.len() {
        0 => pool.integer(1_i32),
        1 => others[0],
        _ => pool.mul(others),
    })
}

/// If `expr` is `Pow(Func(`name`, [arg]), 2)`, return `arg`.
fn trig_sq_inner(name: &str, expr: ExprId, pool: &ExprPool) -> Option<ExprId> {
    match pool.get(expr) {
        ExprData::Pow { base, exp } => {
            let is_two = pool.with(exp, |d| matches!(d, ExprData::Integer(n) if n.0 == 2));
            if !is_two {
                return None;
            }
            func_arg(name, base, pool)
        }
        _ => None,
    }
}

/// View a single Add-term as a multiset of multiplicative factors.
///
/// A bare (non-`Mul`) term is treated as a one-element factor list; a `Mul`
/// returns its (already canonically sorted) factor vector.  Used to peel a
/// shared coefficient off a `c · sin²(u)` term.
fn factor_list(expr: ExprId, pool: &ExprPool) -> Vec<ExprId> {
    match pool.get(expr) {
        ExprData::Mul(v) => v,
        _ => vec![expr],
    }
}

/// If exactly one factor of `term` is `Pow(`name`(u), 2)`, return
/// `(u, remaining_factors)` where `remaining_factors` is the coefficient.
///
/// `remaining_factors` may be empty (meaning coefficient `1`).
fn split_trig_sq(name: &str, term: ExprId, pool: &ExprPool) -> Option<(ExprId, Vec<ExprId>)> {
    let factors = factor_list(term, pool);
    let mut inner = None;
    let mut rest = Vec::with_capacity(factors.len());
    let mut matched = 0usize;
    for &f in &factors {
        if let Some(u) = trig_sq_inner(name, f, pool) {
            if matched == 0 {
                inner = Some(u);
            }
            matched += 1;
            if matched > 1 {
                // Two trig-squared factors in one term — ambiguous; bail.
                return None;
            }
        } else {
            rest.push(f);
        }
    }
    inner.map(|u| (u, rest))
}

/// List the distinct angles `u` for which `term` contains a `name²(u)` factor,
/// in canonical factor order, de-duplicated.
fn trig_sq_angles(name: &str, term: ExprId, pool: &ExprPool) -> Vec<ExprId> {
    let mut angles = Vec::new();
    for &f in &factor_list(term, pool) {
        if let Some(u) = trig_sq_inner(name, f, pool) {
            if !angles.contains(&u) {
                angles.push(u);
            }
        }
    }
    angles
}

/// Like [`split_trig_sq`] but targets a **specific** angle `u`.
///
/// Returns the coefficient factor list (everything except the single
/// `name²(u)` factor) when the term contains exactly one `name²(u)` factor for
/// that *specific* `u`.  Unlike [`split_trig_sq`], other trig-squared factors
/// with *different* arguments (e.g. `cos²(θ)` inside `cos²(θ)·cos²(φ)`) are
/// tolerated — they become part of the coefficient.  This is what lets the
/// multi-angle Pythagorean rule collapse
/// `cos²(θ)·sin²(φ) + cos²(θ)·cos²(φ) → cos²(θ)` even though each term carries a
/// second trig-squared factor.
fn split_trig_sq_for_angle(
    name: &str,
    u: ExprId,
    term: ExprId,
    pool: &ExprPool,
) -> Option<Vec<ExprId>> {
    let factors = factor_list(term, pool);
    let mut rest = Vec::with_capacity(factors.len());
    let mut matched = 0usize;
    for &f in &factors {
        if trig_sq_inner(name, f, pool) == Some(u) {
            matched += 1;
            if matched > 1 {
                // Two `name²(u)` factors for the same angle — ambiguous; bail.
                return None;
            }
        } else {
            rest.push(f);
        }
    }
    if matched == 1 {
        Some(rest)
    } else {
        None
    }
}

/// Split an `Add`-term `c · f(a) · g(b)` into the trig argument pair plus the
/// surrounding (possibly empty) coefficient factor list.
///
/// Allows an arbitrary number of *extra*
/// multiplicative factors (a shared coefficient, numeric or symbolic) around
/// exactly one `f(·)` and exactly one `g(·)`:
///
/// ```text
/// l1·l2·cos(θ1)·sin(θ1+θ2)  →  (θ1, θ1+θ2, [l1, l2])   for f=cos, g=sin
/// sin(a)·cos(b)             →  (a,  b,     [])
/// ```
///
/// Returns `(a, b, coeff)` where `a` is the argument of the `f`-named factor and
/// `b` that of the `g`-named factor.  When `f_name == g_name` the two arguments
/// are returned in the canonical factor order in which they appear.  Any factor
/// that is itself an `f`/`g` application beyond the first match makes the term
/// ambiguous and yields `None`.  The coefficient list is whatever remains; it is
/// returned in the term's canonical factor order so two terms sharing the same
/// coefficient multiset compare equal.
fn split_trig_pair(
    f_name: &str,
    g_name: &str,
    term: ExprId,
    pool: &ExprPool,
) -> Option<(ExprId, ExprId, Vec<ExprId>)> {
    let factors = factor_list(term, pool);
    let mut a = None;
    let mut b = None;
    let mut coeff = Vec::with_capacity(factors.len());

    if f_name == g_name {
        // Need exactly two `f(·)` factors; everything else is coefficient.
        for &f in &factors {
            if let Some(arg) = func_arg(f_name, f, pool) {
                if a.is_none() {
                    a = Some(arg);
                } else if b.is_none() {
                    b = Some(arg);
                } else {
                    return None; // three+ matching factors — ambiguous
                }
            } else {
                coeff.push(f);
            }
        }
        return Some((a?, b?, coeff));
    }

    for &f in &factors {
        if a.is_none() {
            if let Some(arg) = func_arg(f_name, f, pool) {
                a = Some(arg);
                continue;
            }
        } else if func_arg(f_name, f, pool).is_some() {
            return None; // second `f` factor — ambiguous
        }
        if b.is_none() {
            if let Some(arg) = func_arg(g_name, f, pool) {
                b = Some(arg);
                continue;
            }
        } else if func_arg(g_name, f, pool).is_some() {
            return None; // second `g` factor — ambiguous
        }
        coeff.push(f);
    }
    Some((a?, b?, coeff))
}

/// Does the coefficient factor list contain a literal `-1`?
fn coeff_has_neg_one(coeff: &[ExprId], pool: &ExprPool) -> bool {
    coeff
        .iter()
        .any(|&f| pool.with(f, |d| matches!(d, ExprData::Integer(n) if n.0 == -1)))
}

/// Remove exactly one literal `-1` factor from `coeff`, returning the rest.
/// `None` if there is no `-1` factor (so the term is not sign-negative).
fn strip_one_neg_one(coeff: &[ExprId], pool: &ExprPool) -> Option<Vec<ExprId>> {
    let pos = coeff
        .iter()
        .position(|&f| pool.with(f, |d| matches!(d, ExprData::Integer(n) if n.0 == -1)))?;
    let rest: Vec<ExprId> = coeff
        .iter()
        .enumerate()
        .filter(|&(i, _)| i != pos)
        .map(|(_, &f)| f)
        .collect();
    Some(rest)
}

/// Compare two coefficient factor lists as multisets (order-independent).
fn coeff_multiset_eq(a: &[ExprId], b: &[ExprId], _pool: &ExprPool) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut a_sorted: Vec<ExprId> = a.to_vec();
    let mut b_sorted: Vec<ExprId> = b.to_vec();
    a_sorted.sort_unstable();
    b_sorted.sort_unstable();
    a_sorted == b_sorted
}

/// Multiply `inner` by the coefficient factors (empty → `inner` unchanged).
fn attach_coeff(coeff: &[ExprId], inner: ExprId, pool: &ExprPool) -> ExprId {
    match coeff.len() {
        0 => inner,
        _ => {
            let mut factors = coeff.to_vec();
            factors.push(inner);
            pool.mul(factors)
        }
    }
}

/// Build `a − b` as `Add([a, (-1)·b])`.
fn sub(a: ExprId, b: ExprId, pool: &ExprPool) -> ExprId {
    let neg_one = pool.integer(-1_i32);
    let neg_b = pool.mul(vec![neg_one, b]);
    pool.add(vec![a, neg_b])
}

/// Rebuild an `Add` from `args`, dropping positions `i` and `j` and appending
/// `replacement`.
fn rebuild_add_replacing(
    args: &[ExprId],
    i: usize,
    j: usize,
    replacement: ExprId,
    pool: &ExprPool,
) -> ExprId {
    let mut rest: Vec<ExprId> = args
        .iter()
        .enumerate()
        .filter(|&(k, _)| k != i && k != j)
        .map(|(_, &a)| a)
        .collect();
    rest.push(replacement);
    match rest.len() {
        1 => rest[0],
        _ => pool.add(rest),
    }
}

/// Numeric value of `expr` as an exact `rug::Rational`, if it is an integer
/// or rational literal.  `Float` is intentionally excluded (folding floats
/// would change the result's exactness).
fn as_exact_rational(expr: ExprId, pool: &ExprPool) -> Option<rug::Rational> {
    match pool.get(expr) {
        ExprData::Integer(n) => Some(rug::Rational::from(n.0)),
        ExprData::Rational(r) => Some(r.0),
        _ => None,
    }
}

/// Intern an exact rational, collapsing `n/1` to an `Integer`.
fn intern_rational(value: rug::Rational, pool: &ExprPool) -> ExprId {
    if value.denom() == &rug::Integer::from(1) {
        pool.integer(value.numer().clone())
    } else {
        let (num, den) = value.into_numer_denom();
        pool.rational(num, den)
    }
}

/// Combine any exact numeric literals appearing as top-level terms of an `Add`
/// argument list into a single literal, leaving non-numeric terms untouched.
///
/// Returns the rebuilt term list.  This lets the coefficient-aware Pythagorean
/// rule reduce `3 + 2` (produced after collapsing `2·sin²+2·cos² → 2`) to `5`
/// even though the bare `trig_rules` set has no general constant-folding rule.
fn fold_numeric_terms(terms: Vec<ExprId>, pool: &ExprPool) -> Vec<ExprId> {
    let mut acc: Option<rug::Rational> = None;
    let mut others = Vec::with_capacity(terms.len());
    for t in terms {
        if let Some(r) = as_exact_rational(t, pool) {
            acc = Some(match acc {
                Some(a) => a + r,
                None => r,
            });
        } else {
            others.push(t);
        }
    }
    if let Some(sum) = acc {
        // Drop an exact zero so it does not survive as `… + 0`.
        if sum.cmp0() != std::cmp::Ordering::Equal || others.is_empty() {
            others.push(intern_rational(sum, pool));
        }
    }
    others
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::{Domain, ExprPool};
    use crate::pattern::Pattern;
    use crate::simplify::engine::{simplify_with, simplify_with_pattern_rules, SimplifyConfig};

    fn p() -> ExprPool {
        ExprPool::new()
    }

    /// Audit A3: a rule `f(2^64) → 0` rewrote `f(2^70)` because both
    /// integers compared as `i64::MIN`.
    #[test]
    fn pattern_rule_compares_big_integers_exactly() {
        let pool = p();
        let lhs = pool.func("f", vec![pool.integer(rug::Integer::from(1) << 64u32)]);
        let rule = PatternRule::new(Pattern::from_expr(lhs), pool.integer(0_i32));
        let other = pool.func("f", vec![pool.integer(rug::Integer::from(1) << 70u32)]);
        assert!(rule.apply(other, &pool).is_none());
        let r = simplify_with(
            other,
            &pool,
            &[Box::new(rule.clone())],
            SimplifyConfig::default(),
        );
        assert_eq!(r.value, other);
        let (after, _) = rule.apply(lhs, &pool).expect("the rule's own lhs matches");
        assert_eq!(after, pool.integer(0_i32));
    }

    #[test]
    fn sin_neg_fires() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let neg_x = pool.mul(vec![pool.integer(-1_i32), x]);
        let expr = pool.func("sin", vec![neg_x]);
        let rules = trig_rules();
        let r = simplify_with(expr, &pool, &rules, SimplifyConfig::default());
        // sin(-x) → -sin(x)
        let expected = pool.mul(vec![pool.integer(-1_i32), pool.func("sin", vec![x])]);
        assert_eq!(r.value, expected);
    }

    #[test]
    fn cos_neg_fires() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let neg_x = pool.mul(vec![pool.integer(-1_i32), x]);
        let expr = pool.func("cos", vec![neg_x]);
        let rules = trig_rules();
        let r = simplify_with(expr, &pool, &rules, SimplifyConfig::default());
        assert_eq!(r.value, pool.func("cos", vec![x]));
    }

    #[test]
    fn tan_expand_fires() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let expr = pool.func("tan", vec![x]);
        let rules = trig_rules();
        let r = simplify_with(expr, &pool, &rules, SimplifyConfig::default());
        let sin_x = pool.func("sin", vec![x]);
        let cos_x = pool.func("cos", vec![x]);
        let cos_inv = pool.pow(cos_x, pool.integer(-1_i32));
        let expected = pool.mul(vec![sin_x, cos_inv]);
        assert_eq!(r.value, expected);
    }

    #[test]
    fn sin_cos_identity_fires() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let sin_x = pool.func("sin", vec![x]);
        let cos_x = pool.func("cos", vec![x]);
        let two = pool.integer(2_i32);
        let sin_sq = pool.pow(sin_x, two);
        let cos_sq = pool.pow(cos_x, two);
        let expr = pool.add(vec![sin_sq, cos_sq]);
        let rules = trig_rules();
        let r = simplify_with(expr, &pool, &rules, SimplifyConfig::default());
        assert_eq!(r.value, pool.integer(1_i32));
    }

    #[test]
    fn cosh_sinh_identity_fires() {
        // cosh²(x) − sinh²(x) → 1
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let two = pool.integer(2_i32);
        let cosh_sq = pool.pow(pool.func("cosh", vec![x]), two);
        let sinh_sq = pool.pow(pool.func("sinh", vec![x]), two);
        let neg_sinh_sq = pool.mul(vec![pool.integer(-1_i32), sinh_sq]);
        let expr = pool.add(vec![cosh_sq, neg_sinh_sq]);
        let r = simplify_with(expr, &pool, &trig_rules(), SimplifyConfig::default());
        assert_eq!(
            r.value,
            pool.integer(1_i32),
            "got {}",
            pool.display(r.value)
        );
    }

    #[test]
    fn cosh_sinh_identity_coeff() {
        // 2·cosh²(x) − 2·sinh²(x) → 2
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let two = pool.integer(2_i32);
        let cosh_sq = pool.pow(pool.func("cosh", vec![x]), pool.integer(2_i32));
        let sinh_sq = pool.pow(pool.func("sinh", vec![x]), pool.integer(2_i32));
        let pos = pool.mul(vec![two, cosh_sq]);
        let neg = pool.mul(vec![pool.integer(-1_i32), two, sinh_sq]);
        let expr = pool.add(vec![pos, neg]);
        let r = simplify_with(expr, &pool, &trig_rules(), SimplifyConfig::default());
        assert_eq!(
            r.value,
            pool.integer(2_i32),
            "got {}",
            pool.display(r.value)
        );
    }

    #[test]
    fn cosh_sinh_identity_different_angles_untouched() {
        // cosh²(x) − sinh²(y) must not fold when angles differ.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let y = pool.symbol("y", Domain::Real);
        let two = pool.integer(2_i32);
        let cosh_sq = pool.pow(pool.func("cosh", vec![x]), two);
        let sinh_sq = pool.pow(pool.func("sinh", vec![y]), two);
        let neg_sinh_sq = pool.mul(vec![pool.integer(-1_i32), sinh_sq]);
        let expr = pool.add(vec![cosh_sq, neg_sinh_sq]);
        assert!(
            CoshSinhIdentity.apply(expr, &pool).is_none(),
            "must not collapse when hyperbolic angles differ"
        );
    }

    // -------------------------------------------------------------------
    // Multi-angle Pythagorean + trig normal form (RᵀR = I for a DCM)
    // -------------------------------------------------------------------

    /// 3×3 matrix multiply over `ExprId` cells (no simplification).
    fn mat3_mul(pool: &ExprPool, a: &[[ExprId; 3]; 3], b: &[[ExprId; 3]; 3]) -> [[ExprId; 3]; 3] {
        let mut out = [[pool.integer(0_i32); 3]; 3];
        for (i, orow) in out.iter_mut().enumerate() {
            for (j, ocell) in orow.iter_mut().enumerate() {
                let terms: Vec<ExprId> = (0..3).map(|k| pool.mul(vec![a[i][k], b[k][j]])).collect();
                *ocell = pool.add(terms);
            }
        }
        out
    }

    fn mat3_transpose(pool: &ExprPool, a: &[[ExprId; 3]; 3]) -> [[ExprId; 3]; 3] {
        let mut out = [[pool.integer(0_i32); 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                out[i][j] = a[j][i];
            }
        }
        out
    }

    /// Build a 3-2-1 (yaw-pitch-roll) direction-cosine matrix
    /// `R = Rx(φ)·Ry(θ)·Rz(ψ)` with the given Euler-angle symbols.
    fn dcm_321(pool: &ExprPool, phi: ExprId, theta: ExprId, psi: ExprId) -> [[ExprId; 3]; 3] {
        let s = |a: ExprId| pool.func("sin", vec![a]);
        let c = |a: ExprId| pool.func("cos", vec![a]);
        let neg = |a: ExprId| pool.mul(vec![pool.integer(-1_i32), a]);
        let zero = pool.integer(0_i32);
        let one = pool.integer(1_i32);
        let rz = [
            [c(psi), s(psi), zero],
            [neg(s(psi)), c(psi), zero],
            [zero, zero, one],
        ];
        let ry = [
            [c(theta), zero, neg(s(theta))],
            [zero, one, zero],
            [s(theta), zero, c(theta)],
        ];
        let rx = [
            [one, zero, zero],
            [zero, c(phi), s(phi)],
            [zero, neg(s(phi)), c(phi)],
        ];
        let rxy = mat3_mul(pool, &rx, &ry);
        mat3_mul(pool, &rxy, &rz)
    }

    #[test]
    fn dcm_rtr_minus_identity_is_zero() {
        // For a 3-2-1 Euler-angle direction-cosine matrix R, every entry of
        // Rᵀ·R − I must collapse to 0 under a single `simplify_trig_normal_form`
        // call.  This is the headline orthogonality probe: it requires
        // expansion, constant folding, like-term collection, and the
        // multi-angle Pythagorean identity to all compose in one pass.
        let pool = p();
        let phi = pool.symbol("phi", Domain::Real);
        let theta = pool.symbol("theta", Domain::Real);
        let psi = pool.symbol("psi", Domain::Real);
        let r = dcm_321(&pool, phi, theta, psi);
        let rt = mat3_transpose(&pool, &r);
        let rtr = mat3_mul(&pool, &rt, &r);
        let zero = pool.integer(0_i32);
        for (i, row) in rtr.iter().enumerate() {
            for (j, &entry) in row.iter().enumerate() {
                let identity = if i == j {
                    pool.integer(1_i32)
                } else {
                    pool.integer(0_i32)
                };
                // entry − identity
                let neg_id = pool.mul(vec![pool.integer(-1_i32), identity]);
                let diff = pool.add(vec![entry, neg_id]);
                let res = crate::simplify::simplify_trig_normal_form(diff, &pool);
                assert_eq!(
                    res.value,
                    zero,
                    "RᵀR − I entry [{}][{}] did not collapse to 0: got {}",
                    i,
                    j,
                    pool.display(res.value)
                );
            }
        }
    }

    #[test]
    fn dcm_rtr_diagonal_entry_is_one() {
        // A direct check that a diagonal entry of Rᵀ·R itself reduces to 1.
        let pool = p();
        let phi = pool.symbol("phi", Domain::Real);
        let theta = pool.symbol("theta", Domain::Real);
        let psi = pool.symbol("psi", Domain::Real);
        let r = dcm_321(&pool, phi, theta, psi);
        let rt = mat3_transpose(&pool, &r);
        let rtr = mat3_mul(&pool, &rt, &r);
        let res = crate::simplify::simplify_trig_normal_form(rtr[2][2], &pool);
        assert_eq!(
            res.value,
            pool.integer(1_i32),
            "got {}",
            pool.display(res.value)
        );
    }

    #[test]
    fn non_orthogonal_product_does_not_collapse() {
        // Guard: a genuinely non-identity product must NOT be simplified to 0.
        // Take M = R·R (not Rᵀ·R) for a 3-2-1 DCM; MᵀM is still I (R·R is a
        // rotation), so instead scale one rotation to break orthogonality.
        //
        // Concretely, perturb R by replacing R with 2·R (no longer a rotation);
        // then (2R)ᵀ(2R) = 4·I, whose [0][0] entry − 1 = 3 ≠ 0, and whose
        // off-diagonal [0][1] entry is 0.  We assert the diagonal does NOT
        // collapse to 0 and in fact reduces to the correct nonzero constant 3.
        let pool = p();
        let phi = pool.symbol("phi", Domain::Real);
        let theta = pool.symbol("theta", Domain::Real);
        let psi = pool.symbol("psi", Domain::Real);
        let r = dcm_321(&pool, phi, theta, psi);
        let two = pool.integer(2_i32);
        // scale every entry of R by 2
        let mut m = [[pool.integer(0_i32); 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                m[i][j] = pool.mul(vec![two, r[i][j]]);
            }
        }
        let mt = mat3_transpose(&pool, &m);
        let mtm = mat3_mul(&pool, &mt, &m);
        // (2R)ᵀ(2R) [0][0] − 1 should reduce to 3, never 0.
        let neg_one = pool.integer(-1_i32);
        let diff = pool.add(vec![mtm[0][0], neg_one]);
        let res = crate::simplify::simplify_trig_normal_form(diff, &pool);
        let zero = pool.integer(0_i32);
        assert_ne!(
            res.value, zero,
            "non-orthogonal (2R)ᵀ(2R)−I diagonal must not collapse to 0"
        );
        assert_eq!(
            res.value,
            pool.integer(3_i32),
            "expected (2R)ᵀ(2R)[0][0]−1 = 3, got {}",
            pool.display(res.value)
        );
    }

    #[test]
    fn pythagorean_multi_angle_basic() {
        // cos²(θ)·sin²(φ) + cos²(θ)·cos²(φ) → cos²(θ)
        let pool = p();
        let theta = pool.symbol("theta", Domain::Real);
        let phi = pool.symbol("phi", Domain::Real);
        let two = pool.integer(2_i32);
        let cos_th_sq = pool.pow(pool.func("cos", vec![theta]), two);
        let sin_ph_sq = pool.pow(pool.func("sin", vec![phi]), two);
        let cos_ph_sq = pool.pow(pool.func("cos", vec![phi]), two);
        let t1 = pool.mul(vec![cos_th_sq, sin_ph_sq]);
        let t2 = pool.mul(vec![cos_th_sq, cos_ph_sq]);
        let expr = pool.add(vec![t1, t2]);
        let (after, _) = PythagoreanMultiAngle.apply(expr, &pool).unwrap();
        assert_eq!(after, cos_th_sq, "got {}", pool.display(after));
    }

    #[test]
    fn pythagorean_multi_angle_mismatched_coeff_no_fire() {
        // cos²(θ)·sin²(φ) + sin²(θ)·cos²(φ): coefficients differ
        // (cos²θ vs sin²θ), so no Pythagorean collapse on φ may fire.
        let pool = p();
        let theta = pool.symbol("theta", Domain::Real);
        let phi = pool.symbol("phi", Domain::Real);
        let two = pool.integer(2_i32);
        let cos_th_sq = pool.pow(pool.func("cos", vec![theta]), two);
        let sin_th_sq = pool.pow(pool.func("sin", vec![theta]), two);
        let sin_ph_sq = pool.pow(pool.func("sin", vec![phi]), two);
        let cos_ph_sq = pool.pow(pool.func("cos", vec![phi]), two);
        let t1 = pool.mul(vec![cos_th_sq, sin_ph_sq]);
        let t2 = pool.mul(vec![sin_th_sq, cos_ph_sq]);
        let expr = pool.add(vec![t1, t2]);
        assert!(
            PythagoreanMultiAngle.apply(expr, &pool).is_none(),
            "must not collapse when coefficient multisets differ"
        );
    }

    /// Helper: `c · sin²(u)` (or any single-arg trig) built as a Mul.
    fn coeff_trig_sq(pool: &ExprPool, coeff: ExprId, fname: &str, u: ExprId) -> ExprId {
        let f = pool.func(fname, vec![u]);
        let sq = pool.pow(f, pool.integer(2_i32));
        pool.mul(vec![coeff, sq])
    }

    #[test]
    fn coeff_pythagorean_two() {
        // 2·sin²(x) + 2·cos²(x) → 2
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let two = pool.integer(2_i32);
        let s = coeff_trig_sq(&pool, two, "sin", x);
        let c = coeff_trig_sq(&pool, two, "cos", x);
        let expr = pool.add(vec![s, c]);
        let r = simplify_with(expr, &pool, &trig_rules(), SimplifyConfig::default());
        assert_eq!(
            r.value,
            pool.integer(2_i32),
            "got {}",
            pool.display(r.value)
        );
    }

    #[test]
    fn coeff_pythagorean_symbolic_compound_arg() {
        // a·sin²(θ1+θ2) + a·cos²(θ1+θ2) → a   (symbolic a, compound u)
        let pool = p();
        let a = pool.symbol("a", Domain::Real);
        let t1 = pool.symbol("theta1", Domain::Real);
        let t2 = pool.symbol("theta2", Domain::Real);
        let u = pool.add(vec![t1, t2]);
        let s = coeff_trig_sq(&pool, a, "sin", u);
        let c = coeff_trig_sq(&pool, a, "cos", u);
        let expr = pool.add(vec![s, c]);
        let r = simplify_with(expr, &pool, &trig_rules(), SimplifyConfig::default());
        assert_eq!(r.value, a, "got {}", pool.display(r.value));
    }

    #[test]
    fn coeff_pythagorean_embedded_constant_fold() {
        // 3 + 2·sin²(x) + 2·cos²(x) → 5
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let three = pool.integer(3_i32);
        let two = pool.integer(2_i32);
        let s = coeff_trig_sq(&pool, two, "sin", x);
        let c = coeff_trig_sq(&pool, two, "cos", x);
        let expr = pool.add(vec![three, s, c]);
        let r = simplify_with(expr, &pool, &trig_rules(), SimplifyConfig::default());
        assert_eq!(
            r.value,
            pool.integer(5_i32),
            "got {}",
            pool.display(r.value)
        );
    }

    #[test]
    fn sin_double_angle_fires() {
        // 2·sin(x)·cos(x) → sin(2x)
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let two = pool.integer(2_i32);
        let sin_x = pool.func("sin", vec![x]);
        let cos_x = pool.func("cos", vec![x]);
        let expr = pool.mul(vec![two, sin_x, cos_x]);
        let r = simplify_with(expr, &pool, &trig_rules(), SimplifyConfig::default());
        let two_x = pool.mul(vec![pool.integer(2_i32), x]);
        let expected = pool.func("sin", vec![two_x]);
        assert_eq!(r.value, expected, "got {}", pool.display(r.value));
    }

    #[test]
    fn cos_double_angle_fires() {
        // cos²(x) − sin²(x) → cos(2x)
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let cos_sq = pool.pow(pool.func("cos", vec![x]), pool.integer(2_i32));
        let sin_sq = pool.pow(pool.func("sin", vec![x]), pool.integer(2_i32));
        let neg_sin_sq = pool.mul(vec![pool.integer(-1_i32), sin_sq]);
        let expr = pool.add(vec![cos_sq, neg_sin_sq]);
        let r = simplify_with(expr, &pool, &trig_rules(), SimplifyConfig::default());
        let two_x = pool.mul(vec![pool.integer(2_i32), x]);
        let expected = pool.func("cos", vec![two_x]);
        assert_eq!(r.value, expected, "got {}", pool.display(r.value));
    }

    #[test]
    fn sin_angle_sub_fires() {
        // sin(a)·cos(b) − cos(a)·sin(b) → sin(a−b)
        let pool = p();
        let a = pool.symbol("a", Domain::Real);
        let b = pool.symbol("b", Domain::Real);
        let pos = pool.mul(vec![pool.func("sin", vec![a]), pool.func("cos", vec![b])]);
        let neg = pool.mul(vec![
            pool.integer(-1_i32),
            pool.func("cos", vec![a]),
            pool.func("sin", vec![b]),
        ]);
        let expr = pool.add(vec![pos, neg]);
        let r = simplify_with(expr, &pool, &trig_rules(), SimplifyConfig::default());
        let diff = pool.add(vec![a, pool.mul(vec![pool.integer(-1_i32), b])]);
        let expected = pool.func("sin", vec![diff]);
        assert_eq!(r.value, expected, "got {}", pool.display(r.value));
    }

    #[test]
    fn cos_angle_sub_fires() {
        // cos(a)·cos(b) + sin(a)·sin(b) → cos(a−b)
        let pool = p();
        let a = pool.symbol("a", Domain::Real);
        let b = pool.symbol("b", Domain::Real);
        let cc = pool.mul(vec![pool.func("cos", vec![a]), pool.func("cos", vec![b])]);
        let ss = pool.mul(vec![pool.func("sin", vec![a]), pool.func("sin", vec![b])]);
        let expr = pool.add(vec![cc, ss]);
        let r = simplify_with(expr, &pool, &trig_rules(), SimplifyConfig::default());
        let diff = pool.add(vec![a, pool.mul(vec![pool.integer(-1_i32), b])]);
        let expected = pool.func("cos", vec![diff]);
        assert_eq!(r.value, expected, "got {}", pool.display(r.value));
    }

    #[test]
    fn sin_angle_sub_coefficient_aware_symbolic() {
        // l1·l2·sin(a)·cos(b) − l1·l2·cos(a)·sin(b) → l1·l2·sin(a−b)
        let pool = p();
        let a = pool.symbol("a", Domain::Real);
        let b = pool.symbol("b", Domain::Real);
        let l1 = pool.symbol("l1", Domain::Real);
        let l2 = pool.symbol("l2", Domain::Real);
        let pos = pool.mul(vec![
            l1,
            l2,
            pool.func("sin", vec![a]),
            pool.func("cos", vec![b]),
        ]);
        let neg = pool.mul(vec![
            pool.integer(-1_i32),
            l1,
            l2,
            pool.func("cos", vec![a]),
            pool.func("sin", vec![b]),
        ]);
        let expr = pool.add(vec![pos, neg]);
        let r = simplify_with(expr, &pool, &trig_rules(), SimplifyConfig::default());
        let diff = pool.add(vec![a, pool.mul(vec![pool.integer(-1_i32), b])]);
        let sin_diff = pool.func("sin", vec![diff]);
        let expected = pool.mul(vec![l1, l2, sin_diff]);
        assert_eq!(r.value, expected, "got {}", pool.display(r.value));
    }

    #[test]
    fn cos_angle_sub_coefficient_aware_symbolic() {
        // l1·l2·cos(a)·cos(b) + l1·l2·sin(a)·sin(b) → l1·l2·cos(a−b)
        let pool = p();
        let a = pool.symbol("a", Domain::Real);
        let b = pool.symbol("b", Domain::Real);
        let l1 = pool.symbol("l1", Domain::Real);
        let l2 = pool.symbol("l2", Domain::Real);
        let cc = pool.mul(vec![
            l1,
            l2,
            pool.func("cos", vec![a]),
            pool.func("cos", vec![b]),
        ]);
        let ss = pool.mul(vec![
            l1,
            l2,
            pool.func("sin", vec![a]),
            pool.func("sin", vec![b]),
        ]);
        let expr = pool.add(vec![cc, ss]);
        let r = simplify_with(expr, &pool, &trig_rules(), SimplifyConfig::default());
        let diff = pool.add(vec![a, pool.mul(vec![pool.integer(-1_i32), b])]);
        let cos_diff = pool.func("cos", vec![diff]);
        let expected = pool.mul(vec![l1, l2, cos_diff]);
        assert_eq!(r.value, expected, "got {}", pool.display(r.value));
    }

    #[test]
    fn sin_angle_sub_mismatched_coeff_does_not_collapse() {
        // 2·sin(a)·cos(b) − 3·cos(a)·sin(b) must NOT become sin(a−b): the
        // coefficients differ, so no angle identity applies.
        let pool = p();
        let a = pool.symbol("a", Domain::Real);
        let b = pool.symbol("b", Domain::Real);
        let pos = pool.mul(vec![
            pool.integer(2_i32),
            pool.func("sin", vec![a]),
            pool.func("cos", vec![b]),
        ]);
        let neg = pool.mul(vec![
            pool.integer(-3_i32),
            pool.func("cos", vec![a]),
            pool.func("sin", vec![b]),
        ]);
        let expr = pool.add(vec![pos, neg]);
        let r = simplify_with(expr, &pool, &trig_rules(), SimplifyConfig::default());
        let diff = pool.add(vec![a, pool.mul(vec![pool.integer(-1_i32), b])]);
        let sin_diff = pool.func("sin", vec![diff]);
        assert_ne!(
            r.value, sin_diff,
            "mismatched coefficients must not collapse to sin(a-b)"
        );
        // It must also not become c·sin(a−b) for any single coefficient.
        for c in [
            pool.integer(2_i32),
            pool.integer(3_i32),
            pool.integer(-3_i32),
        ] {
            let bogus = pool.mul(vec![c, sin_diff]);
            assert_ne!(r.value, bogus, "got {}", pool.display(r.value));
        }
    }

    #[test]
    fn sin_angle_sub_symbolic_coeff_mismatch_does_not_collapse() {
        // l1·sin(a)·cos(b) − l2·cos(a)·sin(b): different symbolic coefficients
        // (l1 vs l2) must NOT collapse.
        let pool = p();
        let a = pool.symbol("a", Domain::Real);
        let b = pool.symbol("b", Domain::Real);
        let l1 = pool.symbol("l1", Domain::Real);
        let l2 = pool.symbol("l2", Domain::Real);
        let pos = pool.mul(vec![
            l1,
            pool.func("sin", vec![a]),
            pool.func("cos", vec![b]),
        ]);
        let neg = pool.mul(vec![
            pool.integer(-1_i32),
            l2,
            pool.func("cos", vec![a]),
            pool.func("sin", vec![b]),
        ]);
        let expr = pool.add(vec![pos, neg]);
        let r = simplify_with(expr, &pool, &trig_rules(), SimplifyConfig::default());
        let diff = pool.add(vec![a, pool.mul(vec![pool.integer(-1_i32), b])]);
        let sin_diff = pool.func("sin", vec![diff]);
        for c in [l1, l2] {
            let bogus = pool.mul(vec![c, sin_diff]);
            assert_ne!(r.value, bogus, "got {}", pool.display(r.value));
        }
        assert_ne!(r.value, sin_diff, "got {}", pool.display(r.value));
    }

    #[test]
    fn two_link_jacobian_determinant_collapses() {
        // 2-link planar arm Jacobian determinant:
        //   det = l1·l2·[ cos(θ1)·sin(θ1+θ2) − sin(θ1)·cos(θ1+θ2) ]
        //       = l1·l2·sin((θ1+θ2) − θ1) = l1·l2·sin(θ2)
        // We feed the bracket (the angle-difference part) and check it collapses
        // to sin(θ1+θ2 − θ1); the l1·l2 factor is carried verbatim.
        let pool = p();
        let t1 = pool.symbol("theta1", Domain::Real);
        let t2 = pool.symbol("theta2", Domain::Real);
        let sum = pool.add(vec![t1, t2]); // θ1+θ2
                                          // cos(θ1)·sin(θ1+θ2)
        let pos = pool.mul(vec![
            pool.func("cos", vec![t1]),
            pool.func("sin", vec![sum]),
        ]);
        // −sin(θ1)·cos(θ1+θ2)
        let neg = pool.mul(vec![
            pool.integer(-1_i32),
            pool.func("sin", vec![t1]),
            pool.func("cos", vec![sum]),
        ]);
        let bracket = pool.add(vec![pos, neg]);
        let r = simplify_with(bracket, &pool, &trig_rules(), SimplifyConfig::default());
        // sin((θ1+θ2) − θ1) = sin(θ2) up to the flattened, un-cancelled Add the
        // trig ruleset produces: θ1 + θ2 + (-1)·θ1 (no like-term collection in
        // the bare trig set — that is the default simplifier's job).
        let arg = pool.add(vec![t1, t2, pool.mul(vec![pool.integer(-1_i32), t1])]);
        let expected = pool.func("sin", vec![arg]);
        assert_eq!(r.value, expected, "got {}", pool.display(r.value));
        // And under the *default* simplifier the inner sum cancels to sin(θ2).
        let collapsed = crate::simplify::simplify(r.value, &pool);
        let want = pool.func("sin", vec![t2]);
        assert_eq!(
            collapsed.value,
            want,
            "got {}",
            pool.display(collapsed.value)
        );
    }

    #[test]
    fn log_of_exp_folds() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let expr = pool.func("log", vec![pool.func("exp", vec![x])]);
        let rules = log_exp_rules();
        let r = simplify_with(expr, &pool, &rules, SimplifyConfig::default());
        assert_eq!(r.value, x, "got {}", pool.display(r.value));
    }

    #[test]
    fn log_of_exp_stays_for_complex_symbol() {
        // Principal log(exp(z)) ≠ z when Im(z) ∉ (−π, π].
        let pool = p();
        let z = pool.symbol("z", Domain::Complex);
        let expr = pool.func("log", vec![pool.func("exp", vec![z])]);
        let r = simplify_with(expr, &pool, &log_exp_rules(), SimplifyConfig::default());
        assert_eq!(r.value, expr, "got {}", pool.display(r.value));
    }

    #[test]
    fn log_of_exp_stays_when_imaginary_unit_present() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let i = pool.imaginary_unit();
        let inner = pool.add(vec![x, i]);
        let expr = pool.func("log", vec![pool.func("exp", vec![inner])]);
        let r = simplify_with(expr, &pool, &log_exp_rules(), SimplifyConfig::default());
        assert_eq!(r.value, expr, "got {}", pool.display(r.value));
    }

    #[test]
    fn log_of_exp_stays_for_sqrt_of_negative() {
        // `√(−20)` is real-*typed* structurally (a ½-power of a negative
        // integer) but complex-valued (`√20·i`), with imaginary part outside
        // `(−π, π]`. `log(exp(√(−20)))` must NOT fold to `√(−20)`.
        let pool = p();
        let base = pool.integer(-20_i32);
        let half = pool.rational(1, 2);
        let root = pool.pow(base, half);
        let expr = pool.func("log", vec![pool.func("exp", vec![root])]);
        let r = simplify_with(expr, &pool, &log_exp_rules(), SimplifyConfig::default());
        assert_eq!(r.value, expr, "got {}", pool.display(r.value));
    }

    #[test]
    fn log_of_exp_stays_for_sqrt_func_of_negative() {
        // Same unsoundness via the `sqrt` *function* node (not a `Pow`).
        let pool = p();
        let root = pool.func("sqrt", vec![pool.integer(-20_i32)]);
        let expr = pool.func("log", vec![pool.func("exp", vec![root])]);
        let r = simplify_with(expr, &pool, &log_exp_rules(), SimplifyConfig::default());
        assert_eq!(r.value, expr, "got {}", pool.display(r.value));
    }

    /// `hankel1(0, x)` is complex for real `x`, and an unregistered `f(x)` may
    /// be; `is_real_valued` used to call both real because their arguments
    /// are, and `log(exp(hankel1(0, x)))` folded to `hankel1(0, x)`.
    #[test]
    fn log_of_exp_stays_for_complex_valued_or_unknown_functions() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        for f in [
            pool.func("hankel1", vec![pool.integer(0_i32), x]),
            pool.func("hankel2", vec![pool.integer(0_i32), x]),
            pool.func("mystery", vec![x]),
        ] {
            let expr = pool.func("log", vec![pool.func("exp", vec![f])]);
            let r = simplify_with(expr, &pool, &log_exp_rules(), SimplifyConfig::default());
            assert_eq!(r.value, expr, "got {}", pool.display(r.value));
            let full = crate::simplify::simplify_full(expr, &pool);
            assert_ne!(
                full.value,
                f,
                "simplify_full folded log(exp({}))",
                pool.display(f)
            );
        }
        // A real-on-reals function still folds.
        let s = pool.func("sin", vec![x]);
        let expr = pool.func("log", vec![pool.func("exp", vec![s])]);
        let r = simplify_with(expr, &pool, &log_exp_rules(), SimplifyConfig::default());
        assert_eq!(r.value, s, "got {}", pool.display(r.value));
    }

    #[test]
    fn log_of_exp_stays_for_log_of_negative() {
        // `log(−5)` is complex (`ln5 + iπ`); `log(exp(log(−5)))` must not fold.
        let pool = p();
        let inner_log = pool.func("log", vec![pool.integer(-5_i32)]);
        let expr = pool.func("log", vec![pool.func("exp", vec![inner_log])]);
        let r = simplify_with(expr, &pool, &log_exp_rules(), SimplifyConfig::default());
        assert_eq!(r.value, expr, "got {}", pool.display(r.value));
    }

    #[test]
    fn log_of_exp_folds_for_sqrt_func_of_positive() {
        // `sqrt(5)` is genuinely real, so the fold is preserved.
        let pool = p();
        let root = pool.func("sqrt", vec![pool.integer(5_i32)]);
        let expr = pool.func("log", vec![pool.func("exp", vec![root])]);
        let r = simplify_with(expr, &pool, &log_exp_rules(), SimplifyConfig::default());
        assert_eq!(r.value, root, "got {}", pool.display(r.value));
    }

    #[test]
    fn log_of_exp_folds_for_nonneg_base_root() {
        // `√2` (½-power of a non-negative base) is genuinely real, so the fold
        // is still allowed — the guard is conservative, not blanket.
        let pool = p();
        let root = pool.pow(pool.integer(2_i32), pool.rational(1, 2));
        let expr = pool.func("log", vec![pool.func("exp", vec![root])]);
        let r = simplify_with(expr, &pool, &log_exp_rules(), SimplifyConfig::default());
        assert_eq!(r.value, root, "got {}", pool.display(r.value));
    }

    #[test]
    fn log_of_exp_folds_for_integer_power_of_real() {
        // A real symbol to an integer power stays real; the fold is preserved.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let sq = pool.pow(x, pool.integer(2_i32));
        let expr = pool.func("log", vec![pool.func("exp", vec![sq])]);
        let r = simplify_with(expr, &pool, &log_exp_rules(), SimplifyConfig::default());
        assert_eq!(r.value, sq, "got {}", pool.display(r.value));
    }

    #[test]
    fn exp_of_log_stays_without_assumptions() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let expr = pool.func("exp", vec![pool.func("log", vec![x])]);
        let rules = log_exp_rules();
        let r = simplify_with(expr, &pool, &rules, SimplifyConfig::default());
        assert_eq!(r.value, expr, "got {}", pool.display(r.value));
    }

    #[test]
    fn exp_of_log_folds_under_positive_assumptions() {
        use crate::deriv::SideCondition;
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let expr = pool.func("exp", vec![pool.func("log", vec![x])]);
        let config = SimplifyConfig {
            assumptions: vec![SideCondition::Positive(x)],
            ..SimplifyConfig::default()
        };
        let r = simplify_with(expr, &pool, &log_exp_rules(), config);
        assert_eq!(r.value, x, "got {}", pool.display(r.value));
    }

    #[test]
    fn log_exp_inverse_pair_folds_log_of_exp_only_without_assumptions() {
        // Bottom-up simplify_with rewrites log(exp(x)); exp(log(y)) stays put.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let y = pool.symbol("y", Domain::Real);
        let expr = pool.add(vec![
            pool.func("log", vec![pool.func("exp", vec![x])]),
            pool.func("exp", vec![pool.func("log", vec![y])]),
        ]);
        let rules = log_exp_rules();
        let r = simplify_with(expr, &pool, &rules, SimplifyConfig::default());
        let expected = pool.add(vec![x, pool.func("exp", vec![pool.func("log", vec![y])])]);
        assert_eq!(r.value, expected, "got {}", pool.display(r.value));
    }

    #[test]
    fn log_of_product_stays_conservative_without_context() {
        // Expand-style LogOfProduct is not registered — log(x*y) stays put
        // (SumOfLogs runs the opposite direction).
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let y = pool.symbol("y", Domain::Real);
        let expr = pool.func("log", vec![pool.mul(vec![x, y])]);
        let rules = log_exp_rules();
        let r = simplify_with(expr, &pool, &rules, SimplifyConfig::default());
        assert_eq!(r.value, expr);
    }

    #[test]
    fn log_of_product_does_not_emit_unproven_side_conditions() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let y = pool.symbol("y", Domain::Real);
        let expr = pool.func("log", vec![pool.mul(vec![x, y])]);
        let rules = log_exp_rules();
        let r = simplify_with(expr, &pool, &rules, SimplifyConfig::default());
        assert_eq!(r.value, expr);
        assert!(r.log.is_empty());
    }

    #[test]
    fn log_of_product_safe_does_not_fire() {
        // log_exp_rules_safe() excludes LogOfProduct — log(x*y) should not expand.
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let y = pool.symbol("y", Domain::Real);
        let expr = pool.func("log", vec![pool.mul(vec![x, y])]);
        let rules = log_exp_rules_safe();
        let r = simplify_with(expr, &pool, &rules, SimplifyConfig::default());
        assert_eq!(
            r.value, expr,
            "log(x*y) should NOT be split with log_exp_rules_safe"
        );
    }

    #[test]
    fn log_of_pow_stays_without_assumptions() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let n = pool.integer(3_i32);
        let expr = pool.func("log", vec![pool.pow(x, n)]);
        let rules = log_exp_rules();
        let r = simplify_with(expr, &pool, &rules, SimplifyConfig::default());
        assert_eq!(r.value, expr, "got {}", pool.display(r.value));
    }

    #[test]
    fn log_of_pow_folds_under_positive_assumptions() {
        use crate::deriv::SideCondition;
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let n = pool.integer(3_i32);
        let expr = pool.func("log", vec![pool.pow(x, n)]);
        let config = SimplifyConfig {
            assumptions: vec![SideCondition::Positive(x)],
            ..SimplifyConfig::default()
        };
        let r = simplify_with(expr, &pool, &log_exp_rules(), config);
        let expected = pool.mul(vec![n, pool.func("log", vec![x])]);
        assert_eq!(r.value, expected, "got {}", pool.display(r.value));
    }

    #[test]
    fn sum_of_logs_stays_without_assumptions() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let y = pool.symbol("y", Domain::Real);
        let expr = pool.add(vec![pool.func("log", vec![x]), pool.func("log", vec![y])]);
        let rules = log_exp_rules();
        let r = simplify_with(expr, &pool, &rules, SimplifyConfig::default());
        assert_eq!(r.value, expr, "got {}", pool.display(r.value));
    }

    #[test]
    fn sum_of_logs_folds_under_positive_assumptions() {
        use crate::deriv::SideCondition;
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let y = pool.symbol("y", Domain::Real);
        let expr = pool.add(vec![pool.func("log", vec![x]), pool.func("log", vec![y])]);
        let config = SimplifyConfig {
            assumptions: vec![SideCondition::Positive(x), SideCondition::Positive(y)],
            ..SimplifyConfig::default()
        };
        let r = simplify_with(expr, &pool, &log_exp_rules(), config);
        let expected = pool.func("log", vec![pool.mul(vec![x, y])]);
        assert_eq!(r.value, expected, "got {}", pool.display(r.value));
    }

    #[test]
    fn log_of_quotient_stays_without_assumptions() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let y = pool.symbol("y", Domain::Real);
        let quot = pool.mul(vec![x, pool.pow(y, pool.integer(-1_i32))]);
        let expr = pool.func("log", vec![quot]);
        let rules = log_exp_rules();
        let r = simplify_with(expr, &pool, &rules, SimplifyConfig::default());
        assert_eq!(r.value, expr, "got {}", pool.display(r.value));
    }

    #[test]
    fn log_of_quotient_folds_under_positive_assumptions() {
        use crate::deriv::SideCondition;
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let y = pool.symbol("y", Domain::Real);
        let quot = pool.mul(vec![x, pool.pow(y, pool.integer(-1_i32))]);
        let expr = pool.func("log", vec![quot]);
        let config = SimplifyConfig {
            assumptions: vec![SideCondition::Positive(x), SideCondition::Positive(y)],
            ..SimplifyConfig::default()
        };
        let r = simplify_with(expr, &pool, &log_exp_rules(), config);
        let expected = pool.add(vec![
            pool.func("log", vec![x]),
            pool.mul(vec![pool.integer(-1_i32), pool.func("log", vec![y])]),
        ]);
        assert_eq!(r.value, expected, "got {}", pool.display(r.value));
    }

    #[test]
    fn product_of_exps_folds() {
        let pool = p();
        let x = pool.symbol("x", Domain::Real);
        let y = pool.symbol("y", Domain::Real);
        let expr = pool.mul(vec![pool.func("exp", vec![x]), pool.func("exp", vec![y])]);
        let rules = log_exp_rules();
        let r = simplify_with(expr, &pool, &rules, SimplifyConfig::default());
        let expected = pool.func("exp", vec![pool.add(vec![x, y])]);
        assert_eq!(r.value, expected, "got {}", pool.display(r.value));
    }

    #[test]
    fn pattern_rule_simple() {
        let pool = p();
        let a = pool.symbol("a", Domain::Real);
        let lhs = pool.add(vec![a, a]);
        let rhs = pool.mul(vec![pool.integer(2_i32), a]);
        let rule = PatternRule::new(Pattern::from_expr(lhs), rhs);
        let x = pool.symbol("x", Domain::Real);
        let expr = pool.add(vec![x, x]);
        let rule_set = PatternRuleSet::new(vec![rule], &pool);
        let r = simplify_with_pattern_rules(expr, &pool, &rule_set, SimplifyConfig::default());
        let expected = pool.mul(vec![pool.integer(2_i32), x]);
        assert_eq!(r.value, expected);
    }
}

/// A float whose magnitude is past the `f64` exponent range (`±1e-400`).
#[cfg(test)]
fn tiny_float(pool: &ExprPool, negative: bool) -> ExprId {
    let mut f = rug::Float::with_val(64, rug::Float::i_exp(1, -1400));
    if negative {
        f = -f;
    }
    assert_eq!(f.to_f64(), 0.0, "the premise: f64 flushes it to zero");
    pool.intern(ExprData::Float(crate::kernel::BigFloat {
        inner: f,
        prec: 64,
    }))
}

/// Audit A4 sweep: `is_nonneg_real` / `is_positive_real` read a float's sign
/// through `to_f64`, so `-1e-400` was "non-negative" and `1e-400` not
/// positive.
#[cfg(test)]
mod float_sign_tests {
    use super::*;

    #[test]
    fn a_float_below_f64_range_keeps_its_sign() {
        let pool = ExprPool::new();
        let (pos, neg) = (tiny_float(&pool, false), tiny_float(&pool, true));
        assert!(!is_nonneg_real(neg, &pool));
        assert!(is_nonneg_real(pos, &pool));
        assert!(is_positive_real(pos, &pool));
        assert!(!is_positive_real(neg, &pool));
    }
}
