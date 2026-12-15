//! Verification of candidate PDE solutions (plan decision D9).
//!
//! A candidate is substituted into every equation and every boundary /
//! initial condition — derivatives included, at any argument, through
//! [`crate::diff::undefined::replace_function`] — and each residual goes to
//! the same decision procedure as `integrate`'s verification and `is_zero`
//! ([`crate::simplify::zero::zero_test`]):
//!
//! * `proved_zero` is exact symbolic reasoning, never sampling;
//! * numeric evidence (rigorous Arb balls at admissible points) can only
//!   produce `proved_nonzero` — a **refutation** — or `probably_zero`, which
//!   is reported but never counts as verified.
//!
//! Arbitrary functions in a general solution (`F1(x − c t)`) stay symbolic:
//! `F1(…)` and its derivatives are independent atoms of the normal form, which
//! is exactly "for every smooth `F1`".  When that is inconclusive the
//! arbitrary functions are additionally instantiated with fixed concrete test
//! functions; a nonzero residual for an instance refutes the general claim,
//! a zero one proves nothing and is not used.

use crate::diff::undefined::{replace_function, view};
use crate::kernel::{ExprId, ExprPool};
use crate::simplify::zero::{zero_test, ZeroStatus};

use super::error::PdeError;
use super::jet::{decode_unknown, push_children};
use super::problem::{ConditionKind, PdeCondition, PdeProblem};

/// Overall verdict of [`verify_pde_solution`].  The strings match
/// `integrate`'s `verification["status"]` vocabulary, plus `refuted`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum VerificationStatus {
    /// Every residual is `proved_zero`.
    ExactlyVerified,
    /// No residual was refuted and every one is `proved_zero` or
    /// `probably_zero`.  Evidence, not proof.
    NumericallyChecked,
    /// Some residual is `proved_nonzero`: the candidate is not a solution.
    Refuted,
    /// Nothing conclusive for at least one residual.
    Unverified,
    /// A truncated series (`pdsolve`'s `series` tier): every data condition
    /// is proved, and the equation's residual is proved to vanish **to the
    /// stated order** (its Taylor coefficients in the data variable up to
    /// that order are proved zero).  Not a proof that the value solves the
    /// equation: [`Self::is_verified`] is `false`.
    VerifiedToOrder,
}

impl VerificationStatus {
    /// `"exactly_verified"`, `"numerically_checked"`, `"refuted"`,
    /// `"unverified"` or `"verified_to_order"`.
    pub fn as_str(self) -> &'static str {
        match self {
            VerificationStatus::ExactlyVerified => "exactly_verified",
            VerificationStatus::NumericallyChecked => "numerically_checked",
            VerificationStatus::Refuted => "refuted",
            VerificationStatus::Unverified => "unverified",
            VerificationStatus::VerifiedToOrder => "verified_to_order",
        }
    }

    /// Whether this is a proof (only [`VerificationStatus::ExactlyVerified`]).
    pub fn is_verified(self) -> bool {
        self == VerificationStatus::ExactlyVerified
    }

    /// The verdict of a list of residual checks: refuted if any is proved
    /// nonzero, exactly verified if every one is proved zero, numerically
    /// checked if every one is proved or probably zero, else unverified.
    ///
    /// An empty list is [`VerificationStatus::Unverified`]: nothing was
    /// checked, so nothing is verified (`.all()` over no checks would say
    /// otherwise).
    pub(crate) fn from_checks(statuses: impl IntoIterator<Item = ZeroStatus>) -> Self {
        let mut any = false;
        let mut all_proved = true;
        let mut all_probable = true;
        for s in statuses {
            any = true;
            match s {
                ZeroStatus::ProvedNonzero => return VerificationStatus::Refuted,
                ZeroStatus::ProvedZero => {}
                ZeroStatus::ProbablyZero => all_proved = false,
                _ => {
                    all_proved = false;
                    all_probable = false;
                }
            }
        }
        if !any {
            VerificationStatus::Unverified
        } else if all_proved {
            VerificationStatus::ExactlyVerified
        } else if all_probable {
            VerificationStatus::NumericallyChecked
        } else {
            VerificationStatus::Unverified
        }
    }
}

/// One residual: an equation or a condition with the candidate substituted.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ResidualCheck {
    /// `"pde"`, `"bc"` or `"ic"`.
    pub kind: &'static str,
    /// Position among the equations / conditions of that kind.
    pub index: usize,
    /// The residual after substitution and simplification.
    pub residual: ExprId,
    /// The zero-test verdict.
    pub status: ZeroStatus,
    /// How it was reached (`"simplify"`, `"rational_normal_form"`,
    /// `"arb_ball"`, …, or `"instantiated_arbitrary_functions"` for a
    /// refutation found by instantiating arbitrary functions).
    pub method: &'static str,
    /// Sample points and enclosures, when numeric.
    pub evidence: Vec<String>,
}

/// Result of [`verify_pde_solution`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct PdeVerification {
    /// The overall verdict.
    pub status: VerificationStatus,
    /// One entry per equation, then per condition.
    pub checks: Vec<ResidualCheck>,
    /// Names of the arbitrary functions the candidate contains (undefined
    /// functions other than the unknowns), kept symbolic.
    pub arbitrary_functions: Vec<String>,
}

/// Verify that `solution[i]` (an expression in the independent variables)
/// solves `problem` for `problem.unknowns()[i]`: every equation, boundary and
/// initial condition.
///
/// # Errors
///
/// `E-PDE-013` when the number of solution components differs from the
/// number of unknowns.
pub fn verify_pde_solution(
    problem: &PdeProblem,
    solution: &[ExprId],
    pool: &ExprPool,
) -> Result<PdeVerification, PdeError> {
    verify_solution(
        problem.equations(),
        problem.unknowns(),
        solution,
        problem.conditions(),
        pool,
    )
}

/// [`verify_pde_solution`] on loose parts: `equations` (each `= 0`) in
/// `unknowns`, candidate `solution`, and `conditions`.
///
/// # Errors
///
/// `E-PDE-001` for a malformed unknown; `E-PDE-013` for a component-count
/// mismatch.
pub fn verify_solution(
    equations: &[ExprId],
    unknowns: &[ExprId],
    solution: &[ExprId],
    conditions: &[PdeCondition],
    pool: &ExprPool,
) -> Result<PdeVerification, PdeError> {
    if solution.len() != unknowns.len() {
        return Err(PdeError::InvalidCandidate(format!(
            "{} solution components for {} unknowns",
            solution.len(),
            unknowns.len()
        )));
    }
    let mut names = Vec::with_capacity(unknowns.len());
    for &u in unknowns {
        names.push(decode_unknown(u, pool)?.name);
    }
    let substitute = |e: ExprId| -> Result<ExprId, PdeError> {
        let mut cur = e;
        for (&u, &s) in unknowns.iter().zip(solution) {
            cur = replace_function(cur, u, s, pool).map_err(|err| {
                PdeError::InvalidCandidate(format!(
                    "cannot substitute {} for {}: {err}",
                    pool.display(s),
                    pool.display(u)
                ))
            })?;
        }
        Ok(cur)
    };
    // Arbitrary functions: undefined functions in the candidate that are not
    // unknowns (and every application of them, with its arity).
    let mut arbitrary: Vec<(String, usize)> = Vec::new();
    for &s in solution {
        collect_undefined(s, pool, &mut arbitrary);
    }
    arbitrary.retain(|(n, _)| !names.contains(n));
    arbitrary.sort();
    arbitrary.dedup();

    let mut items: Vec<(&'static str, usize, ExprId)> = Vec::new();
    for (i, &e) in equations.iter().enumerate() {
        items.push(("pde", i, e));
    }
    let (mut nb, mut ni) = (0, 0);
    for c in conditions {
        let (kind, idx) = match c.kind {
            ConditionKind::Initial => {
                ni += 1;
                ("ic", ni - 1)
            }
            _ => {
                nb += 1;
                ("bc", nb - 1)
            }
        };
        items.push((kind, idx, c.residual(pool)));
    }

    let mut checks = Vec::with_capacity(items.len());
    for (kind, index, e) in items {
        let r = substitute(e)?;
        // Alpha-equivalent sums must be one atom for the zero test, and
        // linearity / constant folding should have its chance first.
        let r = super::sum::simplify_sums(r, &[], pool);
        let r = super::sum::alpha_normalize(r, pool);
        let r = super::integral::alpha_normalize_integrals(r, pool);
        let r = contract_hyper(r, pool);
        let r = crate::simplify::engine::simplify(r, pool).value;
        let r = if super::integral::has_integral(r, pool) {
            // Distribute first so every integral is a term `c·∫…` of one sum.
            let e = crate::simplify::engine::simplify_expanded(r, pool).value;
            let c = super::integral::combine_integrals(e, pool);
            crate::simplify::engine::simplify(c, pool).value
        } else {
            r
        };
        let mut zt = guarded(zero_test(r, pool, None), r, pool);
        if zt.status != ZeroStatus::ProvedZero && zt.status != ZeroStatus::ProvedNonzero {
            // Exact identities the zero test does not apply by itself
            // (`(a^(1/q))^q = a`, trig functions of `k·atan(w)`).
            let r2 = super::nonlinear::expand_exact(r, pool);
            if r2 != r {
                let r2 = crate::simplify::engine::simplify(r2, pool).value;
                let r2 = crate::simplify::engine::simplify_expanded(r2, pool).value;
                let z2 = zero_test(r2, pool, None);
                if z2.status == ZeroStatus::ProvedZero {
                    zt = z2;
                    zt.method = "exact_identities";
                }
            }
        }
        if zt.status != ZeroStatus::ProvedZero && zt.status != ZeroStatus::ProvedNonzero {
            // Merged powers (identities only) can let the normal form close
            // symbolic-exponent residuals; only a proof is taken from it.
            let n = normalize_powers(r, pool);
            if n != r {
                let zn = zero_test(n, pool, None);
                if zn.status == ZeroStatus::ProvedZero {
                    zt = zn;
                }
            }
        }
        let mut check = ResidualCheck {
            kind,
            index,
            residual: r,
            status: zt.status,
            method: zt.method,
            evidence: zt.evidence,
        };
        if check.status != ZeroStatus::ProvedZero
            && check.status != ZeroStatus::ProvedNonzero
            && !arbitrary.is_empty()
        {
            if let Some(ev) = refute_by_instances(r, &arbitrary, pool) {
                check.status = ZeroStatus::ProvedNonzero;
                check.method = "instantiated_arbitrary_functions";
                check.evidence = ev;
            }
        }
        checks.push(check);
    }
    let status = VerificationStatus::from_checks(checks.iter().map(|c| c.status));
    Ok(PdeVerification {
        status,
        checks,
        arbitrary_functions: arbitrary.into_iter().map(|(n, _)| n).collect(),
    })
}

/// Whether `e` is real for every real value of its symbols: real symbols and
/// numbers closed under `+`, `·`, integer powers, real powers of a positive
/// base, and `exp`, `sin`, `cos`, `sinh`, `cosh`, `tanh`, `atan`.
fn surely_real(e: ExprId, pool: &ExprPool) -> bool {
    use crate::kernel::{Domain, ExprData};
    match pool.get(e) {
        ExprData::Integer(_) | ExprData::Rational(_) => true,
        ExprData::Symbol { domain, name, .. } => {
            domain != Domain::Complex && name != "I" && name != "i"
        }
        ExprData::Add(xs) | ExprData::Mul(xs) => xs.iter().all(|&x| surely_real(x, pool)),
        ExprData::Pow { base, exp } => {
            let int_exp = pool.with(exp, |d| matches!(d, ExprData::Integer(_)));
            surely_real(base, pool)
                && surely_real(exp, pool)
                && (int_exp || surely_positive(base, pool))
        }
        ExprData::Func { name, args } => {
            matches!(
                name.as_str(),
                "exp" | "sin" | "cos" | "sinh" | "cosh" | "tanh" | "atan"
            ) && args.len() == 1
                && surely_real(args[0], pool)
        }
        _ => false,
    }
}

fn surely_positive(e: ExprId, pool: &ExprPool) -> bool {
    use crate::kernel::{Domain, ExprData};
    match pool.get(e) {
        ExprData::Integer(n) => n.0 > 0,
        ExprData::Rational(r) => r.0 > 0,
        ExprData::Symbol { domain, name, .. } => domain == Domain::Positive || name == "pi",
        ExprData::Mul(xs) => xs.iter().all(|&x| surely_positive(x, pool)),
        ExprData::Pow { base, exp } => surely_positive(base, pool) && surely_real(exp, pool),
        ExprData::Func { name, args } => {
            name == "exp" && args.len() == 1 && surely_real(args[0], pool)
        }
        _ => false,
    }
}

/// Merge powers by identities the rational normal form does not apply for
/// symbolic exponents, bottom-up:
///
/// * in a product, `Bᵃ·Bᵇ → B^{a+b}` (`z^a z^b = e^{(a+b) log z}`, every
///   branch);
/// * `(B₁⋯Bₖ)ⁿ → B₁ⁿ⋯Bₖⁿ` and `(Bᵃ)ⁿ → B^{an}` for an **integer** `n`;
/// * `(eˣ)ᶜ → e^{cx}` when `x` is surely real (then `log eˣ = x`).
///
/// Every rewrite is an identity wherever both sides are defined, so a zero
/// test that succeeds on the result proves the original zero.
pub(crate) fn normalize_powers(e: ExprId, pool: &ExprPool) -> ExprId {
    let mut cur = e;
    for _ in 0..3 {
        let mut memo = std::collections::HashMap::new();
        let next =
            crate::simplify::engine::simplify(normalize_powers_rec(cur, pool, &mut memo), pool)
                .value;
        if next == cur {
            break;
        }
        cur = next;
    }
    cur
}

fn is_int(e: ExprId, pool: &ExprPool) -> Option<rug::Integer> {
    pool.with(e, |d| match d {
        crate::kernel::ExprData::Integer(n) => Some(n.0.clone()),
        _ => None,
    })
}

/// `bⁿ` for an integer `n`, distributed: over products, into powers
/// (`(bᵃ)ⁿ = b^{an}`), `√y` with `n` even, and `exp`.
fn int_pow(b: ExprId, n: ExprId, pool: &ExprPool) -> ExprId {
    use crate::kernel::ExprData;
    match pool.get(b) {
        ExprData::Mul(ys) => pool.mul(ys.iter().map(|&y| int_pow(y, n, pool)).collect()),
        ExprData::Pow { base, exp } => {
            let k = crate::simplify::engine::simplify(pool.mul(vec![exp, n]), pool).value;
            pow_canon(base, k, pool)
        }
        ExprData::Func { name, args } if name == "sqrt" && args.len() == 1 => {
            match is_int(n, pool) {
                Some(m) if m.is_even() && m.to_i64().is_some() => {
                    let half = pool.integer(m.to_i64().unwrap_or(0) / 2);
                    int_pow(args[0], half, pool)
                }
                _ => pool.pow(b, n),
            }
        }
        ExprData::Func { name, args } if name == "exp" && args.len() == 1 => {
            pool.func("exp", vec![pool.mul(vec![n, args[0]])])
        }
        _ => pool.pow(b, n),
    }
}

/// `bᵏ` in the canonical form used by [`normalize_powers`]: an integer part
/// of `k` split off and distributed by [`int_pow`]; `(eˣ)ᵏ = e^{kx}` for real
/// `x`.
fn pow_canon(b: ExprId, k: ExprId, pool: &ExprPool) -> ExprId {
    use crate::kernel::ExprData;
    if is_int(k, pool).is_some() {
        return int_pow(b, k, pool);
    }
    if !pool.with(b, |d| {
        matches!(
            d,
            ExprData::Integer(_) | ExprData::Rational(_) | ExprData::Float(_)
        )
    }) {
        if let ExprData::Add(ts) = pool.get(k) {
            let (ints, rest): (Vec<ExprId>, Vec<ExprId>) =
                ts.iter().partition(|&&t| is_int(t, pool).is_some());
            if ints.len() == 1 && !rest.is_empty() {
                let r = pool.add(rest);
                return pool.mul(vec![pow_canon(b, r, pool), int_pow(b, ints[0], pool)]);
            }
        }
    }
    match pool.get(b) {
        ExprData::Func { name, args }
            if name == "exp" && args.len() == 1 && surely_real(args[0], pool) =>
        {
            pool.func("exp", vec![pool.mul(vec![k, args[0]])])
        }
        _ => pool.pow(b, k),
    }
}

fn normalize_powers_rec(
    e: ExprId,
    pool: &ExprPool,
    memo: &mut std::collections::HashMap<ExprId, ExprId>,
) -> ExprId {
    use crate::kernel::ExprData;
    if let Some(&r) = memo.get(&e) {
        return r;
    }
    let r = match pool.get(e) {
        ExprData::Add(xs) => pool.add(
            xs.iter()
                .map(|&x| normalize_powers_rec(x, pool, memo))
                .collect(),
        ),
        ExprData::Mul(xs) => {
            let xs: Vec<ExprId> = xs
                .iter()
                .map(|&x| normalize_powers_rec(x, pool, memo))
                .collect();
            let mut flat = Vec::new();
            let mut stack = xs;
            while let Some(x) = stack.pop() {
                match pool.get(x) {
                    ExprData::Mul(ys) => stack.extend(ys),
                    _ => flat.push(x),
                }
            }
            let mut groups: Vec<(ExprId, Vec<ExprId>)> = Vec::new();
            let mut parts = Vec::new();
            // e^a·e^b = e^{a+b}, with the exponent expanded so that equal
            // exponents become one atom.
            let mut exps = Vec::new();
            for x in flat {
                if let ExprData::Func { name, args } = pool.get(x) {
                    if name == "exp" && args.len() == 1 {
                        exps.push(args[0]);
                        continue;
                    }
                }
                let (b, k) = match pool.get(x) {
                    ExprData::Integer(_) | ExprData::Rational(_) | ExprData::Float(_) => {
                        parts.push(x);
                        continue;
                    }
                    ExprData::Pow { base, exp } => (base, exp),
                    _ => (x, pool.integer(1)),
                };
                if let Some(g) = groups.iter_mut().find(|g| g.0 == b) {
                    g.1.push(k);
                } else {
                    groups.push((b, vec![k]));
                }
            }
            for (b, ks) in groups {
                if ks.len() == 1 {
                    parts.push(pool.pow(b, ks[0]));
                } else {
                    let k = crate::simplify::engine::simplify(pool.add(ks), pool).value;
                    parts.push(pow_canon(b, k, pool));
                }
            }
            if !exps.is_empty() {
                let arg = crate::simplify::engine::simplify_expanded(pool.add(exps), pool).value;
                parts.push(pool.func("exp", vec![arg]));
            }
            pool.mul(parts)
        }
        ExprData::Pow { base, exp } => {
            let b = normalize_powers_rec(base, pool, memo);
            let x = normalize_powers_rec(exp, pool, memo);
            pow_canon(b, x, pool)
        }
        ExprData::Func { name, args } if name == "exp" && args.len() == 1 => {
            let a = normalize_powers_rec(args[0], pool, memo);
            pool.func(
                "exp",
                vec![crate::simplify::engine::simplify_expanded(a, pool).value],
            )
        }
        ExprData::Func { name, args } => pool.func(
            name,
            args.iter()
                .map(|&a| normalize_powers_rec(a, pool, memo))
                .collect(),
        ),
        _ => e,
    };
    memo.insert(e, r);
    r
}

/// Rewrite every `₂F₁(2, c; c+1; z)` in `e` by the contiguous identity
///
/// ```text
/// ₂F₁(2, c; c+1; z) = c·(1/(1 − z) − ₂F₁(1, c−1; c; z)) / z
/// ```
///
/// (with `b = c − 1` and `F = ₂F₁(1, b; b+1; z)`, compare the coefficients of `zᵐ`: both are
/// `(m+1)(b+1)/(b+1+m)`).  This is the form the derivative of
/// `z^b F(1, b; b+1; z)` (an incomplete beta function, the antiderivative of
/// `tanᵏ`, `tanhᵏ`, `xᵐ/(1 + xⁿ)`) takes after `d/dz F = (b/(b+1))
/// ₂F₁(2, b+1; b+2; z)`; rewritten, the residual is rational in the one atom
/// `F` and the zero test can decide it.  An identity on the cut plane, so a
/// verification that goes through it is exact.
pub(crate) fn contract_hyper(e: ExprId, pool: &ExprPool) -> ExprId {
    use crate::kernel::ExprData;
    use crate::specfun::hyper::{parts, raw_node, HYPER};
    let mut map = std::collections::HashMap::new();
    let mut seen = std::collections::HashSet::new();
    let mut stack = vec![e];
    let two = pool.integer(2);
    let one = pool.integer(1);
    while let Some(n) = stack.pop() {
        if !seen.insert(n) {
            continue;
        }
        if let ExprData::Func { name, args } = pool.get(n) {
            if name == HYPER {
                if let Some((a, b, z)) = parts(&args, pool) {
                    if a.len() == 2 && b.len() == 1 {
                        let c = if a[0] == two {
                            Some(a[1])
                        } else if a[1] == two {
                            Some(a[0])
                        } else {
                            None
                        };
                        if let Some(c) = c {
                            let gap = pool.add(vec![
                                b[0],
                                pool.mul(vec![pool.integer(-1), c]),
                                pool.integer(-1),
                            ]);
                            if crate::simplify::engine::simplify(gap, pool).value == pool.integer(0)
                            {
                                let cm1 = crate::simplify::engine::simplify(
                                    pool.add(vec![c, pool.integer(-1)]),
                                    pool,
                                )
                                .value;
                                let f = raw_node(&[one, cm1], &[c], z, pool);
                                let one_minus_z =
                                    pool.add(vec![one, pool.mul(vec![pool.integer(-1), z])]);
                                let rep = pool.mul(vec![
                                    c,
                                    pool.pow(z, pool.integer(-1)),
                                    pool.add(vec![
                                        pool.pow(one_minus_z, pool.integer(-1)),
                                        pool.mul(vec![pool.integer(-1), f]),
                                    ]),
                                ]);
                                map.insert(n, rep);
                                continue;
                            }
                        }
                    }
                }
            }
        }
        push_children(n, pool, &mut stack);
    }
    if map.is_empty() {
        return e;
    }
    crate::kernel::subs::subs(e, &map, pool)
}

/// A `proved_nonzero` from the rational normal form is a statement about
/// *independent atoms*.  A `Sum` or `RootOfFamily` is such an atom to the
/// normal form, but two different sums can still be equal (`Σ(a+b)` and
/// `Σa + Σb`), so with one present that verdict is downgraded to `unknown`:
/// verification may fail to prove, never wrongly refute.
fn guarded(
    zt: crate::simplify::zero::ZeroTest,
    r: ExprId,
    pool: &ExprPool,
) -> crate::simplify::zero::ZeroTest {
    if zt.status == ZeroStatus::ProvedNonzero
        && zt.method == "rational_normal_form"
        && has_opaque_head(r, pool)
    {
        let mut z = zt;
        z.status = ZeroStatus::Unknown;
        z.method = "none";
        z.evidence =
            vec!["a Sum or RootOfFamily is opaque to the normal form; nonzero not proved".into()];
        return z;
    }
    zt
}

fn has_opaque_head(e: ExprId, pool: &ExprPool) -> bool {
    let mut seen = std::collections::HashSet::new();
    let mut stack = vec![e];
    while let Some(n) = stack.pop() {
        if !seen.insert(n) {
            continue;
        }
        let opaque = pool.with(n, |d| {
            matches!(d, crate::kernel::ExprData::Func { name, .. }
                if name == super::sum::SUM
                    || name == super::root_family::ROOT_OF_FAMILY
                    || name == super::integral::INTEGRAL
                    || name == crate::specfun::hyper::HYPER)
        });
        if opaque {
            return true;
        }
        push_children(n, pool, &mut stack);
    }
    false
}

fn collect_undefined(e: ExprId, pool: &ExprPool, out: &mut Vec<(String, usize)>) {
    let mut seen = std::collections::HashSet::new();
    let mut stack = vec![e];
    while let Some(n) = stack.pop() {
        if !seen.insert(n) {
            continue;
        }
        if let Some(v) = view(n, pool) {
            out.push((v.name.clone(), v.args.len()));
            stack.extend(v.args);
            continue;
        }
        push_children(n, pool, &mut stack);
    }
}

/// Instantiate the arbitrary functions with fixed, generic test functions and
/// look for a proved-nonzero residual.  Returns the evidence of the
/// refutation, or `None`.
fn refute_by_instances(
    r: ExprId,
    arbitrary: &[(String, usize)],
    pool: &ExprPool,
) -> Option<Vec<String>> {
    // Two families: a transcendental one and a polynomial one, with distinct
    // coefficients per function so no accidental cancellation between them.
    for family in 0..2 {
        let mut cur = r;
        let mut shown = Vec::new();
        for (k, (name, arity)) in arbitrary.iter().enumerate() {
            let xi: Vec<ExprId> = (0..*arity)
                .map(|j| pool.symbol(format!("__alkahest_pde_xi{j}"), crate::kernel::Domain::Real))
                .collect();
            let lin = pool.add(
                xi.iter()
                    .enumerate()
                    .map(|(j, &x)| pool.mul(vec![pool.rational(j as i64 + 2 + k as i64, 3), x]))
                    .collect(),
            );
            let body = if family == 0 {
                pool.add(vec![
                    pool.func("sin", vec![lin]),
                    pool.func(
                        "exp",
                        vec![pool.mul(vec![pool.rational(1, 5 + k as i64), lin])],
                    ),
                ])
            } else {
                pool.add(vec![
                    pool.pow(lin, pool.integer(3 + k as i64)),
                    pool.mul(vec![pool.rational(1, 7), pool.pow(lin, pool.integer(2))]),
                    lin,
                ])
            };
            let pattern = pool.func(name.clone(), xi.clone());
            cur = replace_function(cur, pattern, body, pool).ok()?;
            shown.push(format!(
                "{} := {}",
                pool.display(pattern),
                pool.display(body)
            ));
        }
        let zt = guarded(zero_test(cur, pool, None), cur, pool);
        if zt.status == ZeroStatus::ProvedNonzero {
            let mut ev = vec![format!(
                "residual is nonzero for the instance {}",
                shown.join(", ")
            )];
            ev.extend(zt.evidence);
            return Some(ev);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::Domain;

    #[test]
    fn verdict_fold_of_no_checks_is_unverified() {
        use VerificationStatus as V;
        use ZeroStatus::*;
        assert_eq!(V::from_checks([]), V::Unverified);
        assert_eq!(V::from_checks([ProvedZero, ProvedZero]), V::ExactlyVerified);
        assert_eq!(
            V::from_checks([ProvedZero, ProbablyZero]),
            V::NumericallyChecked
        );
        assert_eq!(V::from_checks([ProbablyZero, Unknown]), V::Unverified);
        assert_eq!(V::from_checks([Unknown, ProvedNonzero]), V::Refuted);
        assert_eq!(V::from_checks([ProvedZero, ProvedNonzero]), V::Refuted);
    }

    #[test]
    fn dalembert_general_solution_verifies() {
        let pool = ExprPool::new();
        let x = pool.symbol("x", Domain::Real);
        let t = pool.symbol("t", Domain::Real);
        let c = pool.symbol("c", Domain::Real);
        let u = pool.func("u", vec![x, t]);
        let d = |e, v| crate::diff::diff(e, v, &pool).unwrap().value;
        let wave = pool.add(vec![
            d(d(u, t), t),
            pool.mul(vec![
                pool.integer(-1),
                pool.pow(c, pool.integer(2)),
                d(d(u, x), x),
            ]),
        ]);
        let ct = pool.mul(vec![c, t]);
        let f1 = pool.func(
            "F1",
            vec![pool.add(vec![x, pool.mul(vec![pool.integer(-1), ct])])],
        );
        let f2 = pool.func("F2", vec![pool.add(vec![x, ct])]);
        let sol = pool.add(vec![f1, f2]);
        let p = PdeProblem::new(&[wave], &[u], &pool).unwrap();
        let v = verify_pde_solution(&p, &[sol], &pool).unwrap();
        assert_eq!(
            v.status,
            VerificationStatus::ExactlyVerified,
            "{:?}",
            v.checks
        );
        assert_eq!(v.arbitrary_functions, ["F1", "F2"]);
        // a wrong general solution is refuted
        let bad = pool.func(
            "F1",
            vec![pool.add(vec![x, pool.mul(vec![pool.integer(2), ct])])],
        );
        let v = verify_pde_solution(&p, &[bad], &pool).unwrap();
        assert_eq!(v.status, VerificationStatus::Refuted);
    }

    #[test]
    fn series_candidate_verifies_term_wise() {
        // u = Σ_{k=1}^{n} e^{−k² t} sin(k x) solves u_t = u_xx for every n.
        let pool = ExprPool::new();
        let x = pool.symbol("x", Domain::Real);
        let t = pool.symbol("t", Domain::Real);
        let k = pool.symbol("k", Domain::Integer);
        let n = pool.symbol("n", Domain::Integer);
        let u = pool.func("u", vec![x, t]);
        let d = |e, v| crate::diff::diff(e, v, &pool).unwrap().value;
        let heat = pool.add(vec![
            d(u, t),
            pool.mul(vec![pool.integer(-1), d(d(u, x), x)]),
        ]);
        let term = pool.mul(vec![
            pool.func(
                "exp",
                vec![pool.mul(vec![pool.integer(-1), pool.pow(k, pool.integer(2)), t])],
            ),
            pool.func("sin", vec![pool.mul(vec![k, x])]),
        ]);
        let sol = crate::pde::sum::sum(term, k, pool.integer(1), n, &pool).unwrap();
        let p = PdeProblem::new(&[heat], &[u], &pool).unwrap();
        let v = verify_pde_solution(&p, &[sol], &pool).unwrap();
        assert_eq!(
            v.status,
            VerificationStatus::ExactlyVerified,
            "{:?}",
            v.checks
        );
        // A wrong series is never *refuted* through the opaque Sum atom.
        let wrong = crate::pde::sum::sum(
            pool.func("sin", vec![pool.mul(vec![k, x])]),
            k,
            pool.integer(1),
            n,
            &pool,
        )
        .unwrap();
        let v = verify_pde_solution(&p, &[wrong], &pool).unwrap();
        assert_ne!(v.status, VerificationStatus::ExactlyVerified);
    }

    #[test]
    fn heat_ibvp_with_conditions() {
        let pool = ExprPool::new();
        let x = pool.symbol("x", Domain::Real);
        let t = pool.symbol("t", Domain::Real);
        let pi = pool.symbol("pi", Domain::Real);
        let u = pool.func("u", vec![x, t]);
        let d = |e, v| crate::diff::diff(e, v, &pool).unwrap().value;
        let heat = pool.add(vec![
            d(u, t),
            pool.mul(vec![pool.integer(-1), d(d(u, x), x)]),
        ]);
        let zero = pool.integer(0);
        let sinpx = pool.func("sin", vec![pool.mul(vec![pi, x])]);
        let p = PdeProblem::new(&[heat], &[u], &pool)
            .unwrap()
            .bc(pool.func("u", vec![zero, t]), zero, &pool)
            .unwrap()
            .bc(pool.func("u", vec![pool.integer(1), t]), zero, &pool)
            .unwrap()
            .ic(pool.func("u", vec![x, zero]), sinpx, &pool)
            .unwrap();
        let decay = pool.func(
            "exp",
            vec![pool.mul(vec![pool.integer(-1), pool.pow(pi, pool.integer(2)), t])],
        );
        let sol = pool.mul(vec![sinpx, decay]);
        let v = verify_pde_solution(&p, &[sol], &pool).unwrap();
        assert_eq!(
            v.status,
            VerificationStatus::ExactlyVerified,
            "{:?}",
            v.checks
        );
        assert_eq!(v.checks.len(), 4);
        // wrong decay rate: PDE refuted, conditions still fine
        let wrong = pool.mul(vec![
            sinpx,
            pool.func("exp", vec![pool.mul(vec![pool.integer(-1), t])]),
        ]);
        let v = verify_pde_solution(&p, &[wrong], &pool).unwrap();
        assert_eq!(v.status, VerificationStatus::Refuted);
        assert_eq!(v.checks[0].status, ZeroStatus::ProvedNonzero);
        assert_eq!(v.checks[1].status, ZeroStatus::ProvedZero);
    }
}
