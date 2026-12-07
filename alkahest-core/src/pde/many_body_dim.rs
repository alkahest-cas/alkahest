//! Proofs of `Hψ = Eψ` for every particle number `N` **and every dimension
//! `D`**.
//!
//! # Input
//!
//! A particle coordinate is `Indexed(x, i, c)`, and with a symbolic dimension
//! `D` the component index `c` must be the bound variable of a component sum
//! `Sum(q, c, 1, D)` whose summand `q` is a homogeneous quadratic polynomial
//! in the components `x_{a,c}` of finitely many particles `a` — so `ψ`, `V`
//! (and anything else) see the coordinates only through the Gram invariants
//! `|x_i|² = Σ_c x_{i,c}²`, `x_i·x_j` and `|x_i − x_j|²`. Any other use of a
//! coordinate, or of `D` as a bound, is refused (`E-MB-003`).
//!
//! # The argument
//!
//! 1. **The residual is a polynomial in `D` of known degree.** For a
//!    function `f` of the Gram invariants `G`, `∇_m f = Σ ∂f/∂G_ab ∇_m G_ab`
//!    and every `∇_m G_ab` is `2x_m`, `x_j` or `2(x_m − x_j)`, so
//!    `|∇_m U|²` is a function of the invariants alone, and
//!    `Δ_m U = Σ (∂²U/∂G∂G') ∇_m G·∇_m G' + Σ (∂U/∂G) Δ_m G` with
//!    `Δ_m G ∈ {2D, 0}`. Hence `Hψ/ψ − E = Φ(D, G)` with `Φ` a polynomial in
//!    `D` of degree at most `p = max(1 + deg_D c, deg_D V, deg_D E)` (`c` the
//!    kinetic coefficient; `V`, `E`, `c` may contain `D` explicitly,
//!    polynomially — checked structurally: only `+`, `·`, non-negative
//!    integer powers and particle sums may sit above an occurrence of `D`).
//! 2. **Each body group is a function of at most `k` points.** The
//!    body-form verifier proves `Hψ/ψ − E ≡ 0` by showing that every
//!    symmetrised group summand, a function of the coordinates of at most
//!    `k = max(2b_ψ − 1, b_V)` particles (`b_ψ`, `b_V` the body orders of
//!    `log ψ` and `V`), is identically zero.
//! 3. **A dimension `D_j ≥ k` sees every invariant value.** The Gram matrix
//!    of `k` vectors in `R^{D_j}` takes every positive-definite value when
//!    `D_j ≥ k`, an open set; the group summand, analytic there, is
//!    `Φ_g(D_j, G)`, so `Φ_g(D_j, ·) ≡ 0` on all of the invariant domain.
//! 4. **`p + 1` dimensions fix the polynomial.** Proofs at
//!    `D_j = k, k + 1, …, k + p` make `Φ_g(·, G)`, a polynomial of degree
//!    `≤ p`, vanish at `p + 1` points, hence for every `D` — in particular
//!    every `D ≥ 1`, where the invariants of `N` points lie in the closure of
//!    that domain.
//!
//! So `ExactlyVerified` here rests on `p + 1` exact symbolic-`N` proofs by
//! [`verify_many_body`] at concrete dimensions, each of which is itself only
//! ever a proof; a refutation at any of them (an exact concrete-`N` check) is
//! a refutation at that `D`. Nothing is sampled.

use std::collections::{BTreeSet, HashMap};

use crate::kernel::{Domain, ExprData, ExprId, ExprPool};
use crate::simplify::engine::simplify;

use super::many_body::{
    expand_finite, product_parts, verify_many_body, ManyBodyOptions, ManyBodyVerification,
    PairSumError, ParticleSystem,
};
use super::sum::{sum_parts, INDEXED};
use super::verify::VerificationStatus;

type R<T> = Result<T, PairSumError>;

/// The largest degree in `D` accepted for `V`, `E` and the kinetic
/// coefficient.
const MAX_DEGREE_IN_D: u32 = 4;

/// Result of [`verify_many_body_symbolic_dim`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct SymbolicDimVerification {
    /// `ExactlyVerified` only when every concrete-dimension proof succeeded;
    /// `Refuted` when an exact concrete check refuted the claim at one of
    /// the dimensions; otherwise `Unverified`.
    pub status: VerificationStatus,
    /// The concrete dimensions `D_j` that were proved (in order).
    pub dims: Vec<u32>,
    /// The verification at each `D_j`.
    pub per_dim: Vec<ManyBodyVerification>,
    /// `k`: the most particles one group summand of the residual involves.
    pub body_points: u32,
    /// `p`: the bound on the degree of the residual in `D`.
    pub degree_in_d: u32,
    /// The argument that turns the concrete-dimension proofs into a proof
    /// for every `D`.
    pub argument: String,
    /// The domain on which the claim holds.
    pub domain: String,
}

fn unsupported(msg: impl Into<String>) -> PairSumError {
    PairSumError::Unsupported(msg.into())
}

fn is_symbol(e: ExprId, pool: &ExprPool) -> bool {
    pool.with(e, |d| matches!(d, ExprData::Symbol { .. }))
}

fn mentions(e: ExprId, v: ExprId, pool: &ExprPool) -> bool {
    crate::kernel::subs::mentions_var(e, v, pool)
}

fn children(e: ExprId, pool: &ExprPool) -> Vec<ExprId> {
    pool.with(e, |d| match d {
        ExprData::Add(a) | ExprData::Mul(a) => a.clone(),
        ExprData::Pow { base, exp } => vec![*base, *exp],
        ExprData::Func { args, .. } => args.clone(),
        _ => vec![],
    })
}

/// `(base, particle, component)` of an `Indexed(x, i, c)` node.
fn indexed3(e: ExprId, pool: &ExprPool) -> Option<(ExprId, ExprId, ExprId)> {
    pool.with(e, |d| match d {
        ExprData::Func { name, args } if name == INDEXED && args.len() == 3 => {
            Some((args[0], args[1], args[2]))
        }
        _ => None,
    })
}

fn is_indexed(e: ExprId, pool: &ExprPool) -> bool {
    pool.with(
        e,
        |d| matches!(d, ExprData::Func { name, .. } if name == INDEXED),
    )
}

fn proved_zero(e: ExprId, pool: &ExprPool) -> bool {
    let s = simplify(e, pool).value;
    pool.with(s, |d| matches!(d, ExprData::Integer(n) if n.0 == 0))
}

fn diff(e: ExprId, v: ExprId, pool: &ExprPool) -> R<ExprId> {
    crate::diff::diff(e, v, pool)
        .map(|r| r.value)
        .map_err(|err| PairSumError::Differentiation(err.to_string()))
}

/// Whether `Sum(body, c, lo, hi)` is a component sum `Σ_{c=1}^{D}`.
fn component_sum(e: ExprId, d: ExprId, pool: &ExprPool) -> Option<(ExprId, ExprId)> {
    let (body, c, lo, hi) = sum_parts(e, pool)?;
    let one = pool.with(lo, |x| matches!(x, ExprData::Integer(n) if n.0 == 1));
    (one && hi == d).then_some((body, c))
}

/// Check one component sum's summand: replace each `Indexed(x, a, c)` by a
/// fresh symbol and require a homogeneous quadratic polynomial in them.
fn check_component_summand(
    body: ExprId,
    c: ExprId,
    x: ExprId,
    d: ExprId,
    pool: &ExprPool,
) -> R<()> {
    let mut map: HashMap<ExprId, ExprId> = HashMap::new();
    let mut ys: Vec<ExprId> = Vec::new();
    let mut stack = vec![body];
    let mut seen = BTreeSet::new();
    while let Some(e) = stack.pop() {
        if !seen.insert(e) {
            continue;
        }
        if let Some((base, _a, comp)) = indexed3(e, pool) {
            if base == x && comp == c {
                if let std::collections::hash_map::Entry::Vacant(slot) = map.entry(e) {
                    let y = pool.symbol(format!("__mbdim_y{}", ys.len()), Domain::Real);
                    slot.insert(y);
                    ys.push(y);
                }
                continue;
            }
        }
        stack.extend(children(e, pool));
    }
    let q = crate::kernel::subs::subs(body, &map, pool);
    let q = simplify(q, pool).value;
    if mentions(q, c, pool) || mentions(q, x, pool) || mentions(q, d, pool) {
        return Err(unsupported(format!(
            "the component sum over {} has a summand {} that uses the component index (or a coordinate, or D) other than through the components x[a, {}]",
            pool.display(c),
            pool.display(body),
            pool.display(c)
        )));
    }
    if ys.is_empty() {
        return Err(unsupported(format!(
            "the component sum over {} does not involve any coordinate",
            pool.display(c)
        )));
    }
    // homogeneous of degree 2: every third derivative vanishes, and the value
    // and the gradient vanish at y = 0
    let zero: HashMap<ExprId, ExprId> = ys.iter().map(|&y| (y, pool.integer(0))).collect();
    let not_quadratic = || {
        unsupported(format!(
            "the summand {} of a component sum is not a homogeneous quadratic in the components; with a symbolic dimension the coordinates may enter only through |x_i|^2, x_i.x_j and |x_i - x_j|^2",
            pool.display(body)
        ))
    };
    // first structurally a polynomial in the components (only +, ·,
    // non-negative integer powers above them), so that the derivative tests
    // below run on a polynomial, where the simplifier's zero is reliable
    let mut deg = 0;
    for &y in &ys {
        deg = deg.max(poly_degree(q, y, pool).ok_or_else(not_quadratic)?);
    }
    if deg > 2 {
        return Err(not_quadratic());
    }
    if !proved_zero(crate::kernel::subs::subs(q, &zero, pool), pool) {
        return Err(not_quadratic());
    }
    for (a, &ya) in ys.iter().enumerate() {
        let da = diff(q, ya, pool)?;
        if !proved_zero(crate::kernel::subs::subs(da, &zero, pool), pool) {
            return Err(not_quadratic());
        }
        for (b, &yb) in ys.iter().enumerate().skip(a) {
            let dab = diff(da, yb, pool)?;
            for &yc in &ys[b..] {
                if !proved_zero(diff(dab, yc, pool)?, pool) {
                    return Err(not_quadratic());
                }
            }
        }
    }
    Ok(())
}

/// Walk `e`: every coordinate must sit inside a well-formed component sum.
fn check_invariant_form(e: ExprId, x: ExprId, d: ExprId, pool: &ExprPool) -> R<()> {
    if let Some((body, c)) = component_sum(e, d, pool) {
        return check_component_summand(body, c, x, d, pool);
    }
    if let Some((_body, _k, lo, hi)) = sum_parts(e, pool).or_else(|| product_parts(e, pool)) {
        if mentions(lo, d, pool) || mentions(hi, d, pool) {
            return Err(unsupported(format!(
                "the dimension {} appears in the bounds of {}; only component sums Sum(q, c, 1, {}) may range over it",
                pool.display(d),
                pool.display(e),
                pool.display(d)
            )));
        }
    }
    if is_indexed(e, pool) {
        return Err(unsupported(format!(
            "the coordinate {} is used outside a component sum Sum(q, c, 1, {}); with a symbolic dimension the coordinates may enter only through |x_i|^2, x_i.x_j and |x_i - x_j|^2",
            pool.display(e),
            pool.display(d)
        )));
    }
    for ch in children(e, pool) {
        check_invariant_form(ch, x, d, pool)?;
    }
    Ok(())
}

/// `e` with every component sum replaced by a fresh placeholder symbol.
fn hide_component_sums(e: ExprId, d: ExprId, pool: &ExprPool, n: &mut usize) -> ExprId {
    if component_sum(e, d, pool).is_some() {
        *n += 1;
        return pool.symbol(format!("__mbdim_g{n}"), Domain::Real);
    }
    match pool.get(e) {
        ExprData::Add(a) => pool.add(
            a.iter()
                .map(|&c| hide_component_sums(c, d, pool, n))
                .collect(),
        ),
        ExprData::Mul(a) => pool.mul(
            a.iter()
                .map(|&c| hide_component_sums(c, d, pool, n))
                .collect(),
        ),
        ExprData::Pow { base, exp } => pool.pow(
            hide_component_sums(base, d, pool, n),
            hide_component_sums(exp, d, pool, n),
        ),
        ExprData::Func { name, args } => pool.func(
            name,
            args.iter()
                .map(|&c| hide_component_sums(c, d, pool, n))
                .collect(),
        ),
        _ => e,
    }
}

/// The degree of `e` in `d` (outside component sums), if `e` is provably a
/// polynomial in `d` of degree at most [`MAX_DEGREE_IN_D`].
fn degree_in(e: ExprId, d: ExprId, pool: &ExprPool) -> Option<u32> {
    let mut n = 0;
    let h = hide_component_sums(e, d, pool, &mut n);
    let p = poly_degree(h, d, pool)?;
    (p <= MAX_DEGREE_IN_D).then_some(p)
}

/// A bound on the degree of `e` in `d`, decided **structurally**: `d`
/// itself, `+`, `·`, non-negative integer powers, and particle sums
/// `Sum(body, k, lo, hi)` (linear in `body`, bounds free of `d`) over
/// `d`-free subtrees. Anything else that contains `d` (`abs`, `sqrt`,
/// negative or symbolic powers, other functions) answers `None` — a
/// simplifier returning `0` for a high derivative is not trusted here.
fn poly_degree(e: ExprId, d: ExprId, pool: &ExprPool) -> Option<u32> {
    if e == d {
        return Some(1);
    }
    if !mentions(e, d, pool) {
        return Some(0);
    }
    if let Some((body, _k, lo, hi)) = sum_parts(e, pool) {
        if mentions(lo, d, pool) || mentions(hi, d, pool) {
            return None;
        }
        return poly_degree(body, d, pool);
    }
    match pool.get(e) {
        ExprData::Add(a) => {
            let mut m = 0;
            for c in a {
                m = m.max(poly_degree(c, d, pool)?);
            }
            Some(m)
        }
        ExprData::Mul(a) => {
            let mut s = 0u32;
            for c in a {
                s = s.checked_add(poly_degree(c, d, pool)?)?;
            }
            Some(s)
        }
        ExprData::Pow { base, exp } => {
            let k = pool.with(exp, |x| match x {
                ExprData::Integer(n) => n.0.to_u32(),
                _ => None,
            })?;
            poly_degree(base, d, pool)?.checked_mul(k)
        }
        _ => None,
    }
}

/// Body order of `log ψ` (`log_form`) or of an additive expression: the
/// most particle binders one additive term carries.
fn body_order(e: ExprId, d: ExprId, log_form: bool, pool: &ExprPool) -> usize {
    if let Some((body, _c)) = component_sum(e, d, pool) {
        return body_order(body, d, false, pool);
    }
    if let Some((body, _k, _lo, _hi)) = sum_parts(e, pool).or_else(|| product_parts(e, pool)) {
        return 1 + body_order(body, d, false, pool);
    }
    match pool.get(e) {
        ExprData::Add(a) => a
            .iter()
            .map(|&c| body_order(c, d, false, pool))
            .max()
            .unwrap_or(0),
        ExprData::Mul(a) => {
            let it = a.iter().map(|&c| body_order(c, d, log_form, pool));
            if log_form {
                it.max().unwrap_or(0)
            } else {
                it.sum()
            }
        }
        ExprData::Pow { base, exp } => {
            let b = body_order(base, d, log_form, pool);
            if log_form {
                return b;
            }
            let k = pool.with(exp, |x| match x {
                ExprData::Integer(n) => n.0.to_u32(),
                _ => None,
            });
            match k {
                Some(k) if k >= 1 => b * k as usize,
                _ => b,
            }
        }
        ExprData::Func { name, args } => {
            // log|f| = log f off the zeros: the factor structure of f still
            // splits; any other head (exp included) has an additive argument
            let inner_log = log_form && name == "abs";
            args.iter()
                .map(|&c| body_order(c, d, inner_log, pool))
                .max()
                .unwrap_or(0)
        }
        _ => 0,
    }
}

/// Verify `Hψ = Eψ` for every particle number `N` and every dimension `D`
/// (`d` a symbol), `H = −c Σ_m Δ_m + V`. See the module documentation for
/// the input form and the argument.
///
/// # Errors
///
/// `E-MB-001` when `d` is not a symbol distinct from `x` and `n`; `E-MB-003`
/// when a coordinate is used other than through the Gram invariants, when
/// `D` bounds a non-component sum, or when `V`, `E` or `c` is not a
/// polynomial in `D` of degree at most 4; the errors of [`verify_many_body`]
/// at each concrete dimension.
#[allow(clippy::too_many_arguments)]
pub fn verify_many_body_symbolic_dim(
    psi: ExprId,
    potential: ExprId,
    energy: ExprId,
    x: ExprId,
    n: ExprId,
    d: ExprId,
    opts: &ManyBodyOptions,
    pool: &ExprPool,
) -> R<SymbolicDimVerification> {
    if !is_symbol(d, pool) || d == x || d == n {
        return Err(PairSumError::InvalidSystem(format!(
            "the dimension {} must be a symbol distinct from the coordinate base and the particle number",
            pool.display(d)
        )));
    }
    // validates x and n
    ParticleSystem::new(x, n, 1, pool)?;
    let kinetic = opts.kinetic.unwrap_or_else(|| pool.rational(1, 2));
    // the body-order bound k below does not account for a coordinate-
    // dependent kinetic coefficient, so none is accepted
    if mentions(kinetic, x, pool) {
        return Err(unsupported(format!(
            "the kinetic coefficient {} must not depend on the coordinates",
            pool.display(kinetic)
        )));
    }
    for (what, e) in [
        ("the wavefunction", psi),
        ("the potential", potential),
        ("the energy", energy),
        ("the kinetic coefficient", kinetic),
    ] {
        check_invariant_form(e, x, d, pool).map_err(|err| match err {
            PairSumError::Unsupported(m) => unsupported(format!("{what}: {m}")),
            other => other,
        })?;
    }
    let deg = |what: &str, e: ExprId| -> R<u32> {
        degree_in(e, d, pool).ok_or_else(|| {
            unsupported(format!(
                "{what} {} is not provably a polynomial in {} of degree at most {MAX_DEGREE_IN_D} (outside the component sums)",
                pool.display(e),
                pool.display(d)
            ))
        })
    };
    let p = (1 + deg("the kinetic coefficient", kinetic)?)
        .max(deg("the potential", potential)?)
        .max(deg("the energy", energy)?);
    if degree_in(psi, d, pool) != Some(0) {
        return Err(unsupported(format!(
            "the wavefunction must not contain {} other than as the bound of component sums",
            pool.display(d)
        )));
    }
    let b_psi = body_order(psi, d, true, pool);
    let b_v = body_order(potential, d, false, pool);
    // D_j >= 2 also keeps the coordinates in the three-argument form
    let k = (2 * b_psi).saturating_sub(1).max(b_v).max(2) as u32;
    let dims: Vec<u32> = (k..=k + p).collect();
    let mut per_dim = Vec::with_capacity(dims.len());
    let mut status = VerificationStatus::ExactlyVerified;
    for &dj in &dims {
        let mut sub = HashMap::new();
        sub.insert(d, pool.integer(dj as i64));
        let at = |e: ExprId| -> R<ExprId> {
            expand_finite(crate::kernel::subs::subs(e, &sub, pool), pool)
        };
        let sys = ParticleSystem::new(x, n, dj as usize, pool)?;
        let o = ManyBodyOptions {
            kinetic: Some(at(kinetic)?),
            concrete: opts.concrete.clone(),
        };
        let v = verify_many_body(at(psi)?, at(potential)?, at(energy)?, &sys, &o, pool)?;
        match v.status {
            VerificationStatus::Refuted => status = VerificationStatus::Refuted,
            VerificationStatus::ExactlyVerified => {}
            _ => {
                if status == VerificationStatus::ExactlyVerified {
                    status = VerificationStatus::Unverified;
                }
            }
        }
        per_dim.push(v);
    }
    let argument = format!(
        "psi, V, E and c depend on the coordinates only through Gram invariants (checked), so H psi/psi - E is a polynomial of degree <= {p} in D in every body group; each group involves at most k = {k} particles (log psi has body order {b_psi}, V {b_v}), and in D >= k their Gram matrix takes every positive-definite value; exact symbolic-N proofs at D = {dims:?} ({} dimensions, one more than the degree) therefore make every group vanish for every D",
        dims.len()
    );
    Ok(SymbolicDimVerification {
        status,
        dims,
        per_dim,
        body_points: k,
        degree_in_d: p,
        argument,
        domain: "every N >= 1 and every dimension D >= 1, away from coincident points and away from the zeros and singularities of psi, for real coordinates".into(),
    })
}
