//! The conditions behind a many-body eigenstate claim, checked one by one.
//!
//! [`verify_many_body`](super::many_body::verify_many_body) proves the
//! differential identity `Hψ/ψ = E` away from coincident points. Whether `ψ`
//! is an eigenfunction of a self-adjoint `H` also depends on what happens
//! **at** the coincidences and **at infinity / on the boundary**; this module
//! states each of those as an explicit item with a status instead of
//! assuming it:
//!
//! * **coincidences** (one dimension) — for every pair factor `|g(x_i − x_j)|^λ`
//!   (or `g^λ`) of `ψ` whose base vanishes at coincidence, the order `m` to
//!   which `g` vanishes (its first derivative proved non-zero, up to the
//!   fourth) and the local exponent `mλ`. `proved` only when `mλ > 1` is a
//!   rational, this is the only pair factor and every other factor of `ψ` is
//!   the exponential of a polynomial in the coordinates: then `ψ` is `C¹`
//!   with zero derivative there and `ψ''` is integrable, so `Hψ` has no
//!   distributional part and the identity holds on all of `R^N`. `assumed`
//!   (condition stated) for a symbolic `λ` or other factors; `sectors_only`
//!   (hard-core walls) for `0 < mλ ≤ 1`, a negative exponent, or a base
//!   without `|·|` that changes sign under a non-integer power;
//!   `not_analysed` when the order is not determined, and in `D ≥ 2`.
//! * **boundary** — trigonometric `ψ` or `V`: a period `P = π/κ` from the
//!   coefficient of the coordinates, and `proved` periodicity only when no
//!   coordinate occurs outside a particle sum or product in `ψ` and `V` and
//!   every innermost summand (for `|g|^λ`: `g²`) is invariant under
//!   `x_i → x_i + P`; otherwise `unknown`. Else decay: `proved` only when
//!   `log ψ` is exactly a one-body Gaussian `−a Σ|x_m|²` (all such terms
//!   summed, `a` a positive rational) plus logarithms of Jastrow products
//!   with polynomial bases and non-negative rational exponents; with any
//!   other coordinate-dependent term (a pair Gaussian, `Σ x_i x_j`, …) or a
//!   symbolic `a` it is `assumed`, the condition (a negative-definite
//!   quadratic form for every `N`) stated; `unknown` without a Gaussian.

use std::collections::HashMap;

use crate::kernel::{ExprData, ExprId, ExprPool};
use crate::simplify::engine::simplify;

use super::many_body::{product_parts, ParticleSystem};
use super::sum::{sum_parts, INDEXED};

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

/// The factors of a product form: `ψ = Π f^e` as `(f, e)` (`e = 1` for a
/// bare factor).
fn factors(psi: ExprId, pool: &ExprPool, out: &mut Vec<(ExprId, ExprId)>) {
    match pool.get(psi) {
        ExprData::Mul(a) => {
            for c in a {
                factors(c, pool, out);
            }
        }
        ExprData::Pow { base, exp } => out.push((base, exp)),
        _ => out.push((psi, pool.integer(1))),
    }
}

fn has_coords(e: ExprId, x: ExprId, pool: &ExprPool) -> bool {
    let mut cs = Vec::new();
    coordinates(e, x, pool, &mut cs);
    !cs.is_empty()
}

/// Structurally a polynomial in the coordinates: only `+`, `·`,
/// non-negative integer powers and particle sums above a coordinate.
fn poly_in_coords(e: ExprId, x: ExprId, pool: &ExprPool) -> bool {
    if !has_coords(e, x, pool) {
        return true;
    }
    let is_coord = pool.with(e, |d| matches!(d, ExprData::Func { name, args } if name == INDEXED && args.first() == Some(&x)));
    if is_coord {
        return true;
    }
    if let Some((body, _k, lo, hi)) = sum_parts(e, pool) {
        return !has_coords(lo, x, pool)
            && !has_coords(hi, x, pool)
            && poly_in_coords(body, x, pool);
    }
    match pool.get(e) {
        ExprData::Add(a) | ExprData::Mul(a) => a.iter().all(|&c| poly_in_coords(c, x, pool)),
        ExprData::Pow { base, exp } => {
            pool.with(exp, |d| matches!(d, ExprData::Integer(n) if n.0 >= 0))
                && poly_in_coords(base, x, pool)
        }
        _ => false,
    }
}

/// Whether a coordinate occurs outside every particle `Sum` / `Product`.
fn coords_outside_binders(e: ExprId, x: ExprId, pool: &ExprPool) -> bool {
    if sum_parts(e, pool).is_some() || product_parts(e, pool).is_some() {
        return false;
    }
    let is_coord = pool.with(e, |d| matches!(d, ExprData::Func { name, args } if name == INDEXED && args.first() == Some(&x)));
    is_coord
        || children(e, pool)
            .into_iter()
            .any(|c| coords_outside_binders(c, x, pool))
}

/// `s` is invariant under `x_c → x_c + P` for each coordinate `c` it has.
fn shift_invariant(s: ExprId, x: ExprId, period: ExprId, pool: &ExprPool) -> bool {
    let mut cs = Vec::new();
    coordinates(s, x, pool, &mut cs);
    cs.iter().all(|&c| {
        let mut m = HashMap::new();
        m.insert(c, pool.add(vec![c, period]));
        let shifted = crate::kernel::subs::subs(s, &m, pool);
        let diff = pool.add(vec![shifted, pool.mul(vec![pool.integer(-1), s])]);
        is_zero(diff, pool)
            || is_zero(
                crate::simplify::engine::simplify_expanded(diff, pool).value,
                pool,
            )
    })
}

fn proved_nonzero(e: ExprId, pool: &ExprPool) -> bool {
    let s = simplify(e, pool).value;
    crate::simplify::zero::zero_test(s, pool, None).status
        == crate::simplify::zero::ZeroStatus::ProvedNonzero
}

/// The order `m ≥ 1` to which `g(t)` vanishes at `t = 0`, when the first
/// non-vanishing derivative (up to the fourth) is proved non-zero.
fn vanishing_order(g: ExprId, t: ExprId, pool: &ExprPool) -> Option<u32> {
    let mut at0 = HashMap::new();
    at0.insert(t, pool.integer(0));
    let mut cur = g;
    for m in 1..=4u32 {
        cur = simplify(crate::diff::diff(cur, t, pool).ok()?.value, pool).value;
        let v = crate::kernel::subs::subs(cur, &at0, pool);
        if is_zero(v, pool) {
            continue;
        }
        return proved_nonzero(v, pool).then_some(m);
    }
    None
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
    let mut fs = Vec::new();
    factors(psi, pool, &mut fs);
    // other factors: exponentials of polynomials in the coordinates are
    // smooth and non-zero everywhere
    let others_smooth = fs.iter().all(|&(f, e)| {
        if product_parts(f, pool).is_some() || !has_coords(f, x, pool) {
            return !has_coords(e, x, pool);
        }
        let arg = pool.with(f, |d| match d {
            ExprData::Func { name, args } if name == "exp" && args.len() == 1 => Some(args[0]),
            _ => None,
        });
        arg.is_some_and(|a| poly_in_coords(a, x, pool)) && !has_coords(e, x, pool)
    });
    // coincidences
    let mut pf = Vec::new();
    pair_factors(psi, pool, &mut pf);
    let one_pair_factor = pf.len() == 1;
    for (base, lam) in pf {
        let (inner, has_abs) = pool.with(base, |d| match d {
            ExprData::Func { name, args } if name == "abs" && args.len() == 1 => (args[0], true),
            _ => (base, false),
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
        let shown = format!("{}^{}", pool.display(base), pool.display(lam));
        if labels.len() != 2 {
            if !labels.is_empty() {
                out.push(cond(
                    "coincidence",
                    "not_analysed",
                    format!("pair factor {shown}: not of the form g(x_i - x_j) of two particle coordinates; its behaviour at coincidences is not analysed"),
                ));
            }
            continue;
        }
        if sys.dim > 1 {
            out.push(cond(
                "coincidence",
                "not_analysed",
                format!("pair factor {shown}: the behaviour at codimension-{} coincidences is not analysed", sys.dim),
            ));
            continue;
        }
        // g near coincidence: x_j = x_i + t
        let t = pool.symbol("__mbcond_t", crate::kernel::Domain::Real);
        let xi = pool.func(INDEXED, vec![x, labels[0]]);
        let xj = pool.func(INDEXED, vec![x, labels[1]]);
        let mut m = HashMap::new();
        m.insert(xj, pool.add(vec![xi, t]));
        let g = crate::kernel::subs::subs(inner, &m, pool);
        let mut at0 = HashMap::new();
        at0.insert(t, pool.integer(0));
        let g0 = crate::kernel::subs::subs(g, &at0, pool);
        if !is_zero(g0, pool) {
            // a base proved non-zero at coincidence needs no item; one that
            // is merely not proved zero is reported, not dropped
            if !proved_nonzero(g0, pool) {
                out.push(cond(
                    "coincidence",
                    "not_analysed",
                    format!("pair factor {shown}: whether its base vanishes at coincidences could not be decided; its behaviour there is not analysed"),
                ));
            }
            continue;
        }
        let Some(order) = vanishing_order(g, t, pool) else {
            out.push(cond(
                "coincidence",
                "not_analysed",
                format!("{shown}: the base vanishes at coincidences, but its order of vanishing could not be determined (no proved non-zero derivative up to the fourth)"),
            ));
            continue;
        };
        let q = rational_of(lam, pool);
        let integer_exp = q.as_ref().is_some_and(|q| q.denom() == &1);
        if !has_abs && !integer_exp {
            out.push(cond(
                "coincidence",
                "sectors_only",
                format!("{shown}: the base changes sign at coincidences and the exponent is not an integer, so psi is real on one side only; the identity holds on each ordered sector"),
            ));
            continue;
        }
        let item = match q.map(|q| q * order) {
            Some(e) if e == 0 => cond("coincidence", "not_applicable", format!("{shown}: exponent 0")),
            Some(e) if e > 1 && one_pair_factor && others_smooth => cond(
                "coincidence",
                "proved",
                format!("{shown}: the base vanishes to order {order}, so psi ~ |x_i - x_j|^{e} with {e} > 1 (the other factors of psi are exponentials of polynomials: smooth and non-zero), hence psi is C^1 with zero derivative at coincidences and psi'' is locally integrable; with H psi = E psi off coincidences, V psi = E psi + Laplacian psi / 2 is locally integrable too, so H psi = E psi holds as a distributional identity on all of R^N"),
            ),
            Some(e) if e > 1 => cond(
                "coincidence",
                "assumed",
                format!("{shown}: psi ~ |x_i - x_j|^{e} from this factor with {e} > 1; the extension across coincidences also needs the other factors of psi to be smooth and non-zero there (not checked for this form)"),
            ),
            Some(e) if e > 0 => cond(
                "coincidence",
                "sectors_only",
                format!("{shown}: psi ~ |x_i - x_j|^{e} with 0 < {e} <= 1 (a kink or a singular derivative at coincidences): H psi = E psi holds on each ordered sector with the hard-core condition psi = 0 at its walls, not as a distributional identity on R^N"),
            ),
            Some(e) => cond(
                "coincidence",
                "sectors_only",
                format!("{shown}: psi ~ |x_i - x_j|^{e} with {e} < 0 is singular at coincidences; the identity holds on each ordered sector only"),
            ),
            None => cond(
                "coincidence",
                "assumed",
                format!("{shown}: the base vanishes to order {order}, so psi ~ |x_i - x_j|^({order} {}) at coincidences; the identity extends to all of R^N if {order} {} > 1 and the other factors are smooth and non-zero (assumed), and holds on each ordered sector with psi = 0 at its walls otherwise", pool.display(lam), pool.display(lam)),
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
        // psi and V are functions of particle sums and products only (no
        // coordinate outside a binder), so they are periodic when every
        // innermost summand is; a summand |g|^lam (or |g|) is periodic when
        // g^2 is
        let mut ok =
            !coords_outside_binders(psi, x, pool) && !coords_outside_binders(potential, x, pool);
        let mut ss = Vec::new();
        summands(psi, pool, &mut ss);
        summands(potential, pool, &mut ss);
        ok &= !ss.is_empty();
        for &s0 in &ss {
            if !ok {
                break;
            }
            if shift_invariant(s0, x, period, pool) {
                continue;
            }
            let base = pool.with(s0, |d| match d {
                ExprData::Pow { base, .. } => *base,
                _ => s0,
            });
            let abs_arg = pool.with(base, |d| match d {
                ExprData::Func { name, args } if name == "abs" && args.len() == 1 => Some(args[0]),
                _ => None,
            });
            ok = abs_arg
                .is_some_and(|g| shift_invariant(pool.pow(g, pool.integer(2)), x, period, pool));
        }
        out.push(if ok {
            cond("boundary", "proved", format!("periodic: psi and V contain the coordinates only inside particle sums and products, and every innermost summand (for |g|^lam: g^2) is invariant under x_i -> x_i + {} for each coordinate it involves (exact), so psi and V are periodic with period {} in every coordinate: the periodic boundary condition of a ring of length {}", pool.display(period), pool.display(period), pool.display(period)))
        } else {
            cond("boundary", "unknown", format!("psi or V is trigonometric, but invariance of psi and V under x_i -> x_i + {} could not be proved", pool.display(period)))
        });
        return out;
    }
    // decay at infinity
    let mut gauss: Option<ExprId> = None;
    let mut only_gauss = true;
    for &(f, e) in &fs {
        if !has_coords(f, x, pool) {
            continue;
        }
        if has_coords(e, x, pool) {
            only_gauss = false;
            continue;
        }
        let arg = pool.with(f, |d| match d {
            ExprData::Func { name, args } if name == "exp" && args.len() == 1 => Some(args[0]),
            _ => None,
        });
        if let Some(a) = arg {
            let terms = match pool.get(a) {
                ExprData::Add(t) => t,
                _ => vec![a],
            };
            for term in terms {
                if !has_coords(term, x, pool) {
                    continue;
                }
                let mut ss = Vec::new();
                one_body_sums(term, pool, &mut ss);
                let mut matched = false;
                if let [(coef, body)] = ss.as_slice() {
                    let mut cs = Vec::new();
                    coordinates(*body, x, pool, &mut cs);
                    let sq: Vec<ExprId> =
                        cs.iter().map(|&c| pool.pow(c, pool.integer(2))).collect();
                    if !cs.is_empty()
                        && !has_coords(*coef, x, pool)
                        && is_zero(
                            pool.add(vec![*body, pool.mul(vec![pool.integer(-1), pool.add(sq)])]),
                            pool,
                        )
                    {
                        let c = pool.mul(vec![pool.integer(-1), *coef, e]);
                        gauss = Some(match gauss {
                            None => c,
                            Some(g) => pool.add(vec![g, c]),
                        });
                        matched = true;
                    }
                }
                only_gauss &= matched;
            }
            continue;
        }
        // a Jastrow product with a polynomially bounded base and exponent >= 0
        let bounded = product_parts(f, pool).is_some_and(|_| {
            let mut pf = Vec::new();
            pair_factors(f, pool, &mut pf);
            pf.iter().all(|&(b, l)| {
                let g = pool.with(b, |d| match d {
                    ExprData::Func { name, args } if name == "abs" && args.len() == 1 => args[0],
                    _ => b,
                });
                poly_in_coords(g, x, pool) && rational_of(l, pool).is_some_and(|q| q >= 0)
            }) && !pf.is_empty()
        });
        only_gauss &= bounded && rational_of(e, pool).is_some_and(|q| q >= 0);
    }
    out.push(match gauss.map(|g| simplify(g, pool).value) {
        Some(a) => match (rational_of(a, pool), only_gauss) {
            (Some(q), true) if q > 0 => cond("boundary", "proved", format!("decay: log psi is -{q} sum_m |x_m|^2 (with {q} > 0) plus the logarithms of Jastrow products with polynomial bases and non-negative rational exponents, so psi is bounded by a polynomial times exp(-{q} sum_m |x_m|^2) and is square-integrable")),
            (Some(q), _) if q <= 0 => cond("boundary", "unknown", format!("decay: the one-body Gaussian coefficient {q} is not positive")),
            _ => cond("boundary", "assumed", format!("decay: log psi contains the one-body Gaussian -({}) sum_m |x_m|^2; psi is square-integrable if the whole quadratic form of log psi is negative definite for every N and the other factors are polynomially bounded (assumed, not proved for this form)", pool.display(a))),
        },
        None => cond("boundary", "unknown", "no periodic structure and no one-body Gaussian in log psi: the boundary condition at infinity is not checked".into()),
    });
    out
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
