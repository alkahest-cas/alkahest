//! The `series` tier: a truncated Cauchy–Kovalevskaya power series in the
//! data variable, for Cauchy problems no other tier solves.
//!
//! # When it applies
//!
//! The problem is `F(z, u, ∂u) = 0` of order `k` with exactly `k` data
//! conditions `∂_s^j u|_{s = s₀} = φ_j` (`j = 0, …, k − 1`) on one coordinate
//! hyperplane `s = s₀`, and nothing else.  The equation must be in
//! **Kovalevskaya form** in `s`: affine in `∂_s^k u` with a coefficient
//! `a` that does not vanish identically on the data.  Every other jet then
//! has `s`-order below `k`, because the equation has total order `k`.  So
//! the heat equation `u_t = u_xx` with data on `t = 0` (order 2, one
//! condition) is refused, while the same equation with `u, u_x` on `x = 0`
//! (order 2 in `x`) is accepted.
//!
//! # What is returned
//!
//! `u_N = Σ_{n ≤ N} c_n (s − s₀)^n / n!` with `c_j = φ_j` for `j < k` and,
//! for `n ≥ k`, `c_n = ∂_s^{n−k} G[u_{n−1}]` at `s₀`, where
//! `∂_s^k u = G = −b/a` is the solved equation and `u_{n−1}` the series so
//! far.  (`∂_s^{n−k} G` at `s₀` only reads `s`-derivatives of order `< n`,
//! which `u_{n−1}` already has exactly.)
//!
//! # How it is verified (`finalize`)
//!
//! * The truncated series is first checked as a closed form.  When the
//!   series terminates (polynomial data for a linear equation with
//!   polynomial coefficients) the residual is identically zero: the answer
//!   is `exactly_verified` and returned as a [`PdeSolutionKind::Particular`]
//!   solution, like any other tier's.
//! * Otherwise the answer is a [`PdeSolutionKind::Series`] whose status is
//!   [`VerificationStatus::VerifiedToOrder`], never `exactly_verified`: the
//!   residual `R = F[u_N]` is recomputed from the *original* equation and its
//!   Taylor coefficients `∂_s^j R |_{s₀}`, `j = 0, …, N − k`, must each be
//!   proved zero, and every data condition must hold exactly.  That is the
//!   statement `R = O((s − s₀)^{N−k+1})`, and nothing more: convergence is
//!   not claimed (Cauchy–Kovalevskaya gives it for analytic data and
//!   coefficients, but the tier does not check analyticity).
//!
//! [`PdeSolutionKind::Particular`]: super::PdeSolutionKind::Particular
//! [`PdeSolutionKind::Series`]: super::PdeSolutionKind::Series
//! [`VerificationStatus::VerifiedToOrder`]: crate::pde::verify::VerificationStatus::VerifiedToOrder

use std::collections::HashMap;

use crate::deriv::log::SideCondition;
use crate::diff::undefined::view;
use crate::kernel::{ExprId, ExprPool};
use crate::simplify::zero::{zero_test, ZeroStatus};

use super::super::verify::{PdeVerification, ResidualCheck, VerificationStatus};
use super::util::*;
use super::{Candidate, Ctx, PdeSolutionKind};

/// The truncation degree used when the caller does not ask for one.
pub(crate) const DEFAULT_ORDER: u32 = 6;
/// The largest truncation degree accepted.
pub(crate) const MAX_ORDER: u32 = 30;

/// Heads that are not analytic (or not even smooth) at some real points:
/// data or coefficients containing them are refused, since the formal
/// series would differentiate through a kink.
const NON_ANALYTIC: &[&str] = &[
    "abs",
    "Abs",
    "sign",
    "Heaviside",
    "heaviside",
    "Piecewise",
    "piecewise",
    "floor",
    "ceiling",
    "min",
    "Min",
    "max",
    "Max",
    "DiracDelta",
    "frac",
    "re",
    "im",
    "conjugate",
];

/// What the series tier hands to `finalize` (kept on [`Ctx`], since a
/// [`Candidate`] has no room for it).
#[derive(Clone, Debug)]
pub(crate) struct Plan {
    /// Index of the data variable `s` in `ctx.indep`.
    pub slot: usize,
    /// The data hyperplane `s = s₀`.
    pub s0: ExprId,
    /// The order `k` of the equation (= the number of data conditions).
    pub k: u32,
    /// The truncation degree `N`.
    pub order: u32,
}

fn non_analytic(e: ExprId, pool: &ExprPool) -> Option<&'static str> {
    NON_ANALYTIC
        .iter()
        .copied()
        .find(|h| contains_head(e, h, pool))
}

/// The data `φ_j`, `j = 0, …, k − 1`, on `s = s₀`.
struct Data {
    slot: usize,
    s0: ExprId,
    phi: Vec<ExprId>,
}

fn read_data(ctx: &Ctx, pool: &ExprPool) -> Result<Data, String> {
    let name = view(ctx.unknown, pool)
        .map(|v| v.name)
        .ok_or("the unknown is not an applied function")?;
    let n = ctx.indep.len();
    let mut slot: Option<(usize, ExprId)> = None;
    let mut phi: HashMap<u32, ExprId> = HashMap::new();
    for c in ctx.problem.conditions() {
        let v = view(c.lhs, pool).ok_or_else(|| {
            format!(
                "{} is not u or an s-derivative of u on a coordinate hyperplane",
                pool.display(c.lhs)
            )
        })?;
        if v.name != name || v.args.len() != n {
            return Err(format!("{} is not data for the unknown", pool.display(c.lhs)));
        }
        let off: Vec<usize> = (0..n).filter(|&i| v.args[i] != ctx.indep[i]).collect();
        let [i] = off.as_slice() else {
            return Err(format!(
                "{} is not data on a single coordinate hyperplane",
                pool.display(c.lhs)
            ));
        };
        let at = v.args[*i];
        if !free_of(at, &ctx.indep, pool) {
            return Err(format!(
                "{} is evaluated on a curve, not on a hyperplane s = const",
                pool.display(c.lhs)
            ));
        }
        match slot {
            Some((j, s0)) if j != *i || s0 != at => {
                return Err("the data lie on more than one hyperplane".into());
            }
            _ => slot = Some((*i, at)),
        }
        if v.orders.iter().enumerate().any(|(m, &o)| m != *i && o > 0) {
            return Err(format!(
                "{}: data on a tangential derivative are not Cauchy data",
                pool.display(c.lhs)
            ));
        }
        let j = v.orders[*i];
        if !free_of(c.rhs, &[ctx.indep[*i]], pool) {
            return Err(format!(
                "the data value {} depends on the data variable",
                pool.display(c.rhs)
            ));
        }
        if crate::pde::problem::mentions_unknown(c.rhs, std::slice::from_ref(&name), pool) {
            return Err("the data value mentions the unknown".into());
        }
        if let Some(h) = non_analytic(c.rhs, pool) {
            return Err(format!(
                "the data value {} contains {h}, which is not analytic",
                pool.display(c.rhs)
            ));
        }
        if phi.insert(j, c.rhs).is_some() {
            return Err(format!("two data conditions for the s-derivative of order {j}"));
        }
    }
    let Some((slot, s0)) = slot else {
        return Err("no Cauchy data".into());
    };
    let k = phi.len() as u32;
    let phi: Vec<ExprId> = (0..k)
        .map(|j| phi.get(&j).copied())
        .collect::<Option<_>>()
        .ok_or("the data are not u, u_s, …, ∂_s^(k−1) u")?;
    Ok(Data { slot, s0, phi })
}

/// `∂^α e` with a memo.
fn deriv_multi(
    e: ExprId,
    alpha: &[u32],
    vars: &[ExprId],
    memo: &mut HashMap<Vec<u32>, ExprId>,
    pool: &ExprPool,
) -> Option<ExprId> {
    if let Some(&r) = memo.get(alpha) {
        return Some(r);
    }
    let r = match alpha.iter().position(|&k| k > 0) {
        None => e,
        Some(i) => {
            let mut parent = alpha.to_vec();
            parent[i] -= 1;
            let p = deriv_multi(e, &parent, vars, memo, pool)?;
            d(p, vars[i], pool)?
        }
    };
    memo.insert(alpha.to_vec(), r);
    Some(r)
}

/// `e` (in jets) with every jet of the unknown replaced by the matching
/// derivative of `uexpr`.
pub(crate) fn substitute_jets(
    ctx: &Ctx,
    e: ExprId,
    uexpr: ExprId,
    pool: &ExprPool,
) -> Option<ExprId> {
    let mut memo = HashMap::new();
    let mut m = HashMap::new();
    for c in ctx.space.jets_in(e, pool).ok()? {
        let v = deriv_multi(uexpr, &c.alpha, &ctx.indep, &mut memo, pool)?;
        m.insert(c.symbol, v);
    }
    Some(simp(subs_map(e, &m, pool), pool))
}

/// `∂_s^j e` at `s = s₀`.
fn taylor_coefficient(e: ExprId, s: ExprId, s0: ExprId, j: u32, pool: &ExprPool) -> Option<ExprId> {
    let mut cur = e;
    for _ in 0..j {
        cur = d(cur, s, pool)?;
    }
    let at = subs1(cur, s, s0, pool);
    Some(crate::simplify::engine::simplify_expanded(at, pool).value)
}

fn factorial(n: u32) -> rug::Integer {
    let mut f = rug::Integer::from(1);
    for i in 2..=n {
        f *= i;
    }
    f
}

/// `c (s − s₀)^n / n!`.
fn term(c: ExprId, s: ExprId, s0: ExprId, n: u32, pool: &ExprPool) -> ExprId {
    let ds = sub(s, s0, pool);
    let ds = simp(ds, pool);
    let inv = pool.rational(1, factorial(n));
    pool.mul(vec![inv, c, pool.pow(ds, pool.integer(n as i64))])
}

/// The tier: one candidate, the truncated series (or none, with the reason
/// recorded through `ctx.fail`).
pub(crate) fn solve_series(ctx: &mut Ctx, pool: &ExprPool) -> Vec<Candidate> {
    ctx.series = None;
    match build(ctx, pool) {
        Ok((cand, plan)) => {
            ctx.series = Some(plan);
            vec![cand]
        }
        Err(why) => {
            ctx.fail(format!("series: {why}"));
            Vec::new()
        }
    }
}

fn build(ctx: &mut Ctx, pool: &ExprPool) -> Result<(Candidate, Plan), String> {
    let data = read_data(ctx, pool)?;
    let k = data.phi.len() as u32;
    if ctx.order != k {
        return Err(format!(
            "not of Kovalevskaya type in {}: the equation has order {} but the data fix \
             {k} s-derivative(s) (it is not solved for ∂^{} u / ∂{}^{})",
            pool.display(ctx.indep[data.slot]),
            ctx.order,
            ctx.order,
            pool.display(ctx.indep[data.slot]),
            ctx.order
        ));
    }
    let n = ctx.indep.len();
    let s = ctx.indep[data.slot];
    let mut alpha = vec![0u32; n];
    alpha[data.slot] = k;
    let lead = ctx.space.jet(0, &alpha, pool).map_err(|e| e.to_string())?;
    if !contains(ctx.f, lead, pool) {
        return Err(format!(
            "not of Kovalevskaya type in {}: the equation has no ∂^{k}u/∂{}^{k} term (the data \
             hyperplane is characteristic)",
            pool.display(s),
            pool.display(s)
        ));
    }
    let a = d(ctx.f, lead, pool).ok_or("the equation cannot be differentiated")?;
    if contains(a, lead, pool) {
        return Err(format!(
            "the equation is not affine in ∂^{k}u/∂{}^{k}",
            pool.display(s)
        ));
    }
    if let Some(h) = non_analytic(ctx.f, pool) {
        return Err(format!("the equation contains {h}, which is not analytic"));
    }
    let b = simp(subs1(ctx.f, lead, pool.integer(0), pool), pool);
    let order = ctx.series_order.clamp(k, MAX_ORDER);
    // u_{k−1}: the data part.
    let mut u = pool.integer(0);
    for (j, &p) in data.phi.iter().enumerate() {
        u = pool.add(vec![u, term(p, s, data.s0, j as u32, pool)]);
    }
    u = simp(u, pool);
    // The leading coefficient on the data must not vanish identically.
    let a_data = substitute_jets(ctx, a, u, pool).ok_or("the coefficient cannot be evaluated")?;
    let a_data = taylor_coefficient(a_data, s, data.s0, 0, pool).ok_or("cannot evaluate")?;
    match zero_test(a_data, pool, None).status {
        ZeroStatus::ProvedNonzero => {}
        ZeroStatus::ProvedZero => {
            return Err(format!(
                "the coefficient of ∂^{k}u/∂{}^{k} vanishes on the data (characteristic data)",
                pool.display(s)
            ))
        }
        st => {
            return Err(format!(
                "the coefficient {} of ∂^{k}u/∂{}^{k} on the data is not proved nonzero ({})",
                pool.display(a_data),
                pool.display(s),
                st.as_str()
            ))
        }
    }
    let g = simp(neg(div(b, a, pool), pool), pool);
    let mut steps = vec![format!(
        "Kovalevskaya form in {}: ∂^{k}u/∂{}^{k} = {}",
        pool.display(s),
        pool.display(s),
        pool.display(ctx.with_unknown(g, pool))
    )];
    let mut coefs: Vec<ExprId> = data.phi.clone();
    for m in k..=order {
        if crate::budget::tripped().is_some() {
            return Err("the active budget was exhausted".into());
        }
        let gu = substitute_jets(ctx, g, u, pool).ok_or("the solved equation cannot be evaluated")?;
        let c = taylor_coefficient(gu, s, data.s0, m - k, pool)
            .ok_or("a Taylor coefficient cannot be computed")?;
        if non_analytic(c, pool).is_some() {
            return Err("a Taylor coefficient is not analytic".into());
        }
        coefs.push(c);
        u = simp(pool.add(vec![u, term(c, s, data.s0, m, pool)]), pool);
    }
    steps.push(format!(
        "Taylor coefficients ∂^n u/∂{}^n at {} = {} for n ≤ {order}: {}",
        pool.display(s),
        pool.display(s),
        pool.display(data.s0),
        coefs
            .iter()
            .map(|&c| pool.display(c).to_string())
            .collect::<Vec<_>>()
            .join(", ")
    ));
    let mut side_conditions = Vec::new();
    if !is_number(a_data, pool) {
        side_conditions.push(SideCondition::NonZero(a_data));
    }
    let cand = Candidate {
        value: u,
        implicit: false,
        kind: PdeSolutionKind::Series,
        constants: Vec::new(),
        side_conditions,
        steps,
        general: None,
    };
    Ok((
        cand,
        Plan {
            slot: data.slot,
            s0: data.s0,
            k,
            order,
        },
    ))
}

/// Verification of a truncated series: every data condition exactly, and
/// the residual's Taylor coefficients `∂_s^j R |_{s₀}`, `j ≤ N − k`, each
/// proved zero.  `exact` is the closed-form verification of the same value
/// (its data checks are reused).
pub(crate) fn verify_to_order(
    ctx: &Ctx,
    plan: &Plan,
    value: ExprId,
    exact: &PdeVerification,
    pool: &ExprPool,
) -> PdeVerification {
    let s = ctx.indep[plan.slot];
    let mut checks: Vec<ResidualCheck> = Vec::new();
    let resid = substitute_jets(ctx, ctx.f, value, pool);
    for j in 0..=(plan.order - plan.k) {
        let (status, residual, method) = match resid
            .and_then(|r| taylor_coefficient(r, s, plan.s0, j, pool))
        {
            Some(c) => {
                let zt = zero_test(c, pool, None);
                (zt.status, c, "series_coefficient")
            }
            None => (ZeroStatus::Unknown, pool.integer(0), "series_coefficient"),
        };
        checks.push(ResidualCheck {
            kind: "pde",
            index: j as usize,
            residual,
            status,
            method,
            evidence: Vec::new(),
        });
    }
    // The data conditions, as checked for the closed form.
    checks.extend(exact.checks.iter().filter(|c| c.kind != "pde").cloned());
    let data_ok = checks.iter().any(|c| c.kind != "pde");
    let all_proved = checks.iter().all(|c| c.status == ZeroStatus::ProvedZero);
    let status = if all_proved && data_ok {
        VerificationStatus::VerifiedToOrder
    } else if checks.iter().any(|c| c.status == ZeroStatus::ProvedNonzero) {
        VerificationStatus::Refuted
    } else {
        VerificationStatus::Unverified
    };
    PdeVerification {
        status,
        checks,
        arbitrary_functions: exact.arbitrary_functions.clone(),
    }
}
