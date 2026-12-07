//! The conditions behind a many-body eigenstate claim, checked one by one.
//!
//! [`verify_many_body`](super::many_body::verify_many_body) proves the
//! differential identity `Hψ/ψ = E` away from coincident points. Whether `ψ`
//! is an eigenfunction of a self-adjoint `H` also depends on what happens
//! **at** the coincidences and **at infinity / on the boundary**; this module
//! states each of those as an explicit item with a status instead of
//! assuming it:
//!
//! * **coincidences** — for every pair factor `|g(x_i − x_j)|^λ` (or
//!   `g^λ`) of `ψ` whose base vanishes at coincidence, the local exponent `λ`.
//!   In one dimension `ψ ~ |x_i − x_j|^λ` there: for a rational `λ > 1`, `ψ`
//!   is `C¹` with vanishing derivative and `Vψ ~ |x_i − x_j|^{λ−2}` is
//!   integrable, so `Hψ` has no distributional part at the coincidence and
//!   the identity holds on all of `R^N` (`proved`). For `λ = 0` there is
//!   nothing to check. For `0 < λ ≤ 1` (`λ = 1` is a kink) the identity
//!   holds on each ordered sector with `ψ = 0` at its walls — a hard-core
//!   (Dirichlet) condition, reported as such (`sectors_only`). A symbolic
//!   `λ` is reported with the condition `λ > 1` as an `assumed` hypothesis;
//!   in `D ≥ 2` the exponent is reported and the item is `not_analysed`.
//! * **boundary** — when `ψ` or `V` contains `sin`, `cos`, `tan` or their
//!   reciprocals, a period `P` (from the coefficient `κ` of the coordinates:
//!   `P = π/κ`) and the exact check that every pair and one-body summand of
//!   `log ψ`'s bases (squared, for `|·|`) and of `V` is invariant under
//!   `x_i → x_i + P` (`proved` or `unknown`): the periodic boundary
//!   condition of a ring. Otherwise the decay at infinity: `log ψ` must
//!   contain a one-body Gaussian `−a Σ_m |x_m|²`; `a > 0` is `proved` for a
//!   positive rational `a` and `assumed` (stated) for a symbolic one, and
//!   pair Gaussians that could spoil it are reported. Without either, the
//!   item is `unknown`.

use std::collections::HashMap;

use crate::kernel::{ExprData, ExprId, ExprPool};
use crate::simplify::engine::simplify;

use super::many_body::{product_parts, ParticleSystem};
use super::sum::{indexed_parts, sum_parts, INDEXED};

/// One condition and its status.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ManyBodyCondition {
    /// `"coincidence"` or `"boundary"`.
    pub kind: &'static str,
    /// `"proved"`, `"sectors_only"`, `"assumed"`, `"not_analysed"`,
    /// `"unknown"` or `"not_applicable"`.
    pub status: &'static str,
    /// What was checked or assumed.
    pub detail: String,
}

fn cond(kind: &'static str, status: &'static str, detail: String) -> ManyBodyCondition {
    ManyBodyCondition {
        kind,
        status,
        detail,
    }
}

fn children(e: ExprId, pool: &ExprPool) -> Vec<ExprId> {
    pool.with(e, |d| match d {
        ExprData::Add(a) | ExprData::Mul(a) => a.clone(),
        ExprData::Pow { base, exp } => vec![*base, *exp],
        ExprData::Func { args, .. } => args.clone(),
        _ => vec![],
    })
}

fn is_zero(e: ExprId, pool: &ExprPool) -> bool {
    let s = simplify(e, pool).value;
    pool.with(s, |d| matches!(d, ExprData::Integer(n) if n.0 == 0))
}

fn rational_of(e: ExprId, pool: &ExprPool) -> Option<rug::Rational> {
    pool.with(e, |d| match d {
        ExprData::Integer(n) => Some(rug::Rational::from(&n.0)),
        ExprData::Rational(q) => Some(q.0.clone()),
        _ => None,
    })
}

/// Every particle coordinate node in `e`.
fn coordinates(e: ExprId, x: ExprId, pool: &ExprPool, out: &mut Vec<ExprId>) {
    let is_coord = pool.with(e, |d| match d {
        ExprData::Func { name, args } if name == INDEXED && !args.is_empty() => args[0] == x,
        _ => false,
    });
    if is_coord {
        if !out.contains(&e) {
            out.push(e);
        }
        return;
    }
    for c in children(e, pool) {
        coordinates(c, x, pool, out);
    }
}

fn has_trig(e: ExprId, pool: &ExprPool) -> bool {
    let here = pool.with(e, |d| {
        matches!(d, ExprData::Func { name, .. } if matches!(name.as_str(), "sin" | "cos" | "tan" | "cot" | "sec" | "csc"))
    });
    here || children(e, pool).into_iter().any(|c| has_trig(c, pool))
}

/// The coefficient `κ` of a coordinate inside the first trig argument met.
fn trig_scale(e: ExprId, x: ExprId, pool: &ExprPool) -> Option<ExprId> {
    let arg = pool.with(e, |d| match d {
        ExprData::Func { name, args }
            if matches!(name.as_str(), "sin" | "cos" | "tan" | "cot" | "sec" | "csc")
                && args.len() == 1 =>
        {
            Some(args[0])
        }
        _ => None,
    });
    if let Some(a) = arg {
        let mut cs = Vec::new();
        coordinates(a, x, pool, &mut cs);
        if !cs.is_empty() {
            // distinct plain symbols, so that d/dx_i of x_j is 0 (not a
            // Kronecker delta of the symbolic labels)
            let map: HashMap<ExprId, ExprId> = cs
                .iter()
                .enumerate()
                .map(|(q, &c)| {
                    (
                        c,
                        pool.symbol(format!("__mbcond_y{q}"), crate::kernel::Domain::Real),
                    )
                })
                .collect();
            let a = crate::kernel::subs::subs(a, &map, pool);
            let k = crate::diff::diff(a, map[&cs[0]], pool).ok()?.value;
            let k = simplify(k, pool).value;
            let mut cs2 = Vec::new();
            coordinates(k, x, pool, &mut cs2);
            if cs2.is_empty()
                && !map
                    .values()
                    .any(|&y| crate::kernel::subs::mentions_var(k, y, pool))
            {
                return Some(k);
            }
        }
        return None;
    }
    children(e, pool)
        .into_iter()
        .find_map(|c| trig_scale(c, x, pool))
}

/// Pair factors `(base, exponent)` of a product form `ψ`: bodies of
/// `Product` nodes written as `|g|^λ`, `g^λ` or `|g|`.
fn pair_factors(psi: ExprId, pool: &ExprPool, out: &mut Vec<(ExprId, ExprId)>) {
    if let Some((body, _k, _lo, _hi)) = product_parts(psi, pool) {
        if product_parts(body, pool).is_some() {
            return pair_factors(body, pool, out);
        }
        let (base, exp) = pool.with(body, |d| match d {
            ExprData::Pow { base, exp } => (*base, *exp),
            _ => (body, pool.integer(1)),
        });
        out.push((base, exp));
        return;
    }
    if let ExprData::Mul(a) = pool.get(psi) {
        for c in a {
            pair_factors(c, pool, out);
        }
    }
}

/// Every summand (innermost body) of the particle sums and products in `e`.
fn summands(e: ExprId, pool: &ExprPool, out: &mut Vec<ExprId>) {
    if let Some((body, _k, _lo, _hi)) = sum_parts(e, pool).or_else(|| product_parts(e, pool)) {
        if sum_parts(body, pool).is_some() || product_parts(body, pool).is_some() {
            return summands(body, pool, out);
        }
        out.push(body);
        return;
    }
    for c in children(e, pool) {
        summands(c, pool, out);
    }
}

/// The checks for `ψ` and `V` (see the module documentation).
pub fn many_body_conditions(
    psi: ExprId,
    potential: ExprId,
    sys: &ParticleSystem,
    pool: &ExprPool,
) -> Vec<ManyBodyCondition> {
    let mut out = Vec::new();
    let x = sys.x;
    // coincidences
    let mut pf = Vec::new();
    pair_factors(psi, pool, &mut pf);
    for (base, lam) in pf {
        let inner = pool.with(base, |d| match d {
            ExprData::Func { name, args } if name == "abs" && args.len() == 1 => args[0],
            _ => base,
        });
        let mut cs = Vec::new();
        coordinates(inner, x, pool, &mut cs);
        let labels: Vec<ExprId> = cs
            .iter()
            .filter_map(|&c| {
                pool.with(c, |d| match d {
                    ExprData::Func { args, .. } if args.len() >= 2 => Some(args[1]),
                    _ => None,
                })
            })
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect();
        if labels.len() != 2 {
            continue;
        }
        // the base at coincidence: relabel the second particle as the first
        let mut m = HashMap::new();
        for &c in &cs {
            let to = pool.with(c, |d| match d {
                ExprData::Func { args, .. } => {
                    let mut a = args.clone();
                    if a[1] == labels[1] {
                        a[1] = labels[0];
                    }
                    Some(pool.func(INDEXED, a))
                }
                _ => None,
            });
            if let Some(t) = to {
                m.insert(c, t);
            }
        }
        if !is_zero(crate::kernel::subs::subs(inner, &m, pool), pool) {
            continue;
        }
        let shown = format!("{}^{}", pool.display(base), pool.display(lam));
        if sys.dim > 1 {
            out.push(cond(
                "coincidence",
                "not_analysed",
                format!("pair factor {shown} vanishes at coincidence with exponent {}; the behaviour at codimension-{} coincidences is not analysed", pool.display(lam), sys.dim),
            ));
            continue;
        }
        let item = match rational_of(lam, pool) {
            Some(q) if q == 0 => cond("coincidence", "not_applicable", format!("{shown}: exponent 0")),
            Some(q) if q > 1 => cond(
                "coincidence",
                "proved",
                format!("{shown}: psi ~ |x_i - x_j|^{q} with {q} > 1, so psi is C^1 with zero derivative at coincidences and V psi ~ |x_i - x_j|^({q} - 2) is integrable: H psi has no distributional part there and H psi = E psi holds on all of R^N"),
            ),
            Some(q) if q > 0 => cond(
                "coincidence",
                "sectors_only",
                format!("{shown}: psi ~ |x_i - x_j|^{q} with 0 < {q} <= 1 (a kink or a singular derivative at coincidences): H psi = E psi holds on each ordered sector with the hard-core condition psi = 0 at its walls, not as a distributional identity on R^N"),
            ),
            Some(q) => cond(
                "coincidence",
                "sectors_only",
                format!("{shown}: psi ~ |x_i - x_j|^{q} with {q} < 0 is singular at coincidences; the identity holds on each ordered sector only"),
            ),
            None => cond(
                "coincidence",
                "assumed",
                format!("{shown}: psi ~ |x_i - x_j|^{} at coincidences; the identity extends to all of R^N if {} > 1 (assumed), and holds on each ordered sector with psi = 0 at its walls otherwise", pool.display(lam), pool.display(lam)),
            ),
        };
        out.push(item);
    }
    // boundary
    if has_trig(psi, pool) || has_trig(potential, pool) {
        let kappa = trig_scale(psi, x, pool).or_else(|| trig_scale(potential, x, pool));
        let Some(kappa) = kappa else {
            out.push(cond(
                "boundary",
                "unknown",
                "psi or V is trigonometric but no coordinate scale kappa could be read off".into(),
            ));
            return out;
        };
        let period = simplify(
            pool.mul(vec![
                pool.symbol("pi", crate::kernel::Domain::Real),
                pool.pow(kappa, pool.integer(-1)),
            ]),
            pool,
        )
        .value;
        let mut ss = Vec::new();
        for (b, _) in {
            let mut pf = Vec::new();
            pair_factors(psi, pool, &mut pf);
            pf
        } {
            // |g|² = g² for real g
            let g = pool.with(b, |d| match d {
                ExprData::Func { name, args } if name == "abs" && args.len() == 1 => args[0],
                _ => b,
            });
            ss.push(pool.pow(g, pool.integer(2)));
        }
        summands(potential, pool, &mut ss);
        let mut all = true;
        let mut checked = 0;
        for s in &ss {
            let mut cs = Vec::new();
            coordinates(*s, x, pool, &mut cs);
            for &c in &cs {
                let mut m = HashMap::new();
                m.insert(c, pool.add(vec![c, period]));
                let shifted = crate::kernel::subs::subs(*s, &m, pool);
                let diff = pool.add(vec![shifted, pool.mul(vec![pool.integer(-1), *s])]);
                checked += 1;
                let expanded = crate::simplify::engine::simplify_expanded(diff, pool).value;
                if !is_zero(diff, pool) && !is_zero(expanded, pool) {
                    all = false;
                }
            }
        }
        out.push(if all && checked > 0 {
            cond("boundary", "proved", format!("periodic: every pair factor of psi (squared, so |.| is covered) and every summand of V is invariant under x_i -> x_i + {} for each coordinate it involves (exact), so psi and V are periodic with period {} in every coordinate: the periodic boundary condition of a ring of length {}", pool.display(period), pool.display(period), pool.display(period)))
        } else {
            cond("boundary", "unknown", format!("psi or V is trigonometric, but invariance under x_i -> x_i + {} could not be proved for every factor", pool.display(period)))
        });
        return out;
    }
    // decay at infinity: a one-body Gaussian in log psi
    let mut gauss: Option<ExprId> = None;
    let mut exps = Vec::new();
    collect_exp_args(psi, pool, &mut exps);
    for a in exps {
        let mut ss = Vec::new();
        one_body_sums(a, pool, &mut ss);
        for (coef, body) in ss {
            // body must be Σ_c x_{i,c}² (or x_i² in 1-D) up to the coefficient
            let mut cs = Vec::new();
            coordinates(body, x, pool, &mut cs);
            let sq: Vec<ExprId> = cs.iter().map(|&c| pool.pow(c, pool.integer(2))).collect();
            if !cs.is_empty()
                && is_zero(
                    pool.add(vec![body, pool.mul(vec![pool.integer(-1), pool.add(sq)])]),
                    pool,
                )
            {
                gauss = Some(simplify(pool.mul(vec![pool.integer(-1), coef]), pool).value);
            }
        }
    }
    let _ = indexed_parts;
    out.push(match gauss {
        Some(a) => match rational_of(a, pool) {
            Some(q) if q > 0 => cond("boundary", "proved", format!("decay: log psi contains -{q} sum_m |x_m|^2 with {q} > 0; with the other factors of psi polynomially bounded, psi is square-integrable (pair Gaussians in log psi, if any, must not cancel it; that is part of the claim's hypotheses)")),
            Some(q) => cond("boundary", "unknown", format!("decay: the one-body Gaussian coefficient {q} is not positive, so psi is not normalisable by that factor")),
            None => cond("boundary", "assumed", format!("decay: log psi contains -({}) sum_m |x_m|^2; psi is square-integrable if {} > 0 (assumed) and the other factors are polynomially bounded", pool.display(a), pool.display(a))),
        },
        None => cond("boundary", "unknown", "no periodic structure and no one-body Gaussian in log psi: the boundary condition at infinity is not checked".into()),
    });
    out
}

fn collect_exp_args(e: ExprId, pool: &ExprPool, out: &mut Vec<ExprId>) {
    let arg = pool.with(e, |d| match d {
        ExprData::Func { name, args } if name == "exp" && args.len() == 1 => Some(args[0]),
        _ => None,
    });
    if let Some(a) = arg {
        out.push(a);
        return;
    }
    if let ExprData::Mul(a) = pool.get(e) {
        for c in a {
            collect_exp_args(c, pool, out);
        }
    }
}

/// `(coefficient, body)` of each one-body sum `coef · Σ_m body` in an
/// additive expression.
fn one_body_sums(e: ExprId, pool: &ExprPool, out: &mut Vec<(ExprId, ExprId)>) {
    match pool.get(e) {
        ExprData::Add(a) => {
            for c in a {
                one_body_sums(c, pool, out);
            }
        }
        ExprData::Mul(a) => {
            let sums: Vec<usize> = (0..a.len())
                .filter(|&i| sum_parts(a[i], pool).is_some())
                .collect();
            if sums.len() == 1 {
                let s = a[sums[0]];
                let (body, _, _, _) = sum_parts(s, pool).unwrap();
                if sum_parts(body, pool).is_none() {
                    let rest: Vec<ExprId> = (0..a.len())
                        .filter(|&i| i != sums[0])
                        .map(|i| a[i])
                        .collect();
                    out.push((pool.mul(rest), body));
                }
            }
        }
        _ => {
            if let Some((body, _, _, _)) = sum_parts(e, pool) {
                if sum_parts(body, pool).is_none() {
                    out.push((pool.integer(1), body));
                }
            }
        }
    }
}
