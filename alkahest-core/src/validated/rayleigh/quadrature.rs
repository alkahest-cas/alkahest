//! Validated-quadrature tier: Taylor-model integration with rigorous error
//! bounds, in one dimension (radial, or Cartesian `n = 1`) through
//! [`verified_integral`], and in two or three Cartesian dimensions through a
//! joint adaptive box subdivision.
//!
//! On the whole space the trial is replaced by `ψ·χ_L`,
//! `χ_L = Π_i (1 − (x_i/L)^{2p})²`, which vanishes together with its gradient
//! on `|x_i| = L`. Its extension by zero is a legitimate trial in the
//! operator domain, so the integrals over `[−L, L]ⁿ` *are* its whole-space
//! integrals and no tail bound is needed.

use super::{
    Coordinates, EnergyBoundError, EnergyOptions, QuadParts, Result, SpatialDomain, TrialProblem,
};
use crate::ball::{ArbBall, IntervalEval};
use crate::kernel::subs::subs;
use crate::kernel::{ExprData, ExprId, ExprPool};
use crate::simplify::engine::simplify;
use crate::validated::bounds::{verified_integral, IntegralOptions};
use crate::validated::taylor::TaylorContext;
use crate::validated::{from_bounds, ValidatedError};
use rug::{Float, Rational};
use std::collections::HashMap;

fn rat_expr(pool: &ExprPool, q: &Rational) -> ExprId {
    if q.denom() == &1 {
        pool.integer(q.numer().clone())
    } else {
        pool.rational(q.numer().clone(), q.denom().clone())
    }
}

fn d(pool: &ExprPool, e: ExprId, v: ExprId) -> Result<ExprId> {
    crate::diff::diff(e, v, pool)
        .map(|r| r.value)
        .map_err(|e| EnergyBoundError::InvalidProblem {
            what: format!("symbolic differentiation failed: {e}"),
        })
}

fn simp(pool: &ExprPool, e: ExprId) -> ExprId {
    simplify(e, pool).value
}

fn is_literal_zero(pool: &ExprPool, e: ExprId) -> bool {
    matches!(pool.get(e), ExprData::Integer(n) if n.0 == 0)
}

fn exact_f64(pool: &ExprPool, v: f64) -> Result<ExprId> {
    let q = Rational::from_f64(v).ok_or_else(|| EnergyBoundError::InvalidProblem {
        what: "non-finite number".into(),
    })?;
    Ok(rat_expr(pool, &q))
}

/// `(1 − (x/L)^{2p})²`.
fn cutoff_factor(pool: &ExprPool, x: ExprId, l: ExprId, p: u32) -> ExprId {
    let inv_l = pool.pow(l, pool.integer(-1));
    let t = pool.pow(pool.mul(vec![x, inv_l]), pool.integer(2 * p as i64));
    let one_minus = pool.add(vec![pool.integer(1), pool.mul(vec![pool.integer(-1), t])]);
    pool.pow(one_minus, pool.integer(2))
}

/// A cutoff half-width at which the trial has decayed by `1e-9` in
/// amplitude along the axes and one diagonal (a heuristic: any `L` gives a
/// rigorous bound, `L` only affects how close it is to the uncut trial's).
fn auto_cutoff(pool: &ExprPool, psi: ExprId, vars: &[ExprId]) -> f64 {
    let n = vars.len();
    let mut dirs: Vec<Vec<f64>> = (0..n)
        .map(|i| (0..n).map(|j| if i == j { 1.0 } else { 0.0 }).collect())
        .collect();
    if n > 1 {
        let s = 1.0 / (n as f64).sqrt();
        dirs.push(
            (0..n)
                .map(|j| if j % 2 == 0 { s } else { -s * 0.7 })
                .collect(),
        );
    }
    let eval_at = |t: f64, dir: &[f64]| -> f64 {
        let b: HashMap<ExprId, f64> = vars.iter().zip(dir).map(|(&v, &c)| (v, c * t)).collect();
        crate::eval::eval_f64(psi, pool, &b)
            .map(|v| v.abs())
            .unwrap_or(0.0)
    };
    let grid: Vec<f64> = (1..=200).map(|i| 0.25 * i as f64).collect();
    let mut vals = vec![0.0f64; grid.len()];
    for dir in &dirs {
        for (k, &t) in grid.iter().enumerate() {
            vals[k] = vals[k].max(eval_at(t, dir));
        }
    }
    let peak = vals.iter().cloned().fold(0.0f64, f64::max);
    if peak <= 0.0 {
        return 8.0;
    }
    let mut last_big = 0usize;
    for (k, v) in vals.iter().enumerate() {
        if *v > 1e-9 * peak {
            last_big = k;
        }
    }
    (1.25 * grid[last_big]).clamp(2.0, 75.0)
}

#[allow(clippy::too_many_arguments)]
/// Joint adaptive integration of several expressions over a box in 2-3
/// dimensions. Returns one enclosure per expression, and whether the
/// budget ran out.
fn nd_integrate(
    pool: &ExprPool,
    exprs: &[ExprId],
    vars: &[ExprId],
    bx: &[(f64, f64)],
    order: usize,
    prec: u32,
    tol: f64,
    max_cells: usize,
) -> Result<(Vec<ArbBall>, bool)> {
    let n = vars.len();
    struct Cell {
        lo: Vec<f64>,
        hi: Vec<f64>,
        vals: Option<Vec<ArbBall>>,
        depth: u32,
    }
    let eval_cell =
        |lo: &[f64], hi: &[f64], depth: u32| -> std::result::Result<Vec<ArbBall>, ValidatedError> {
            let boxes: Vec<(ExprId, Float, Float)> = vars
                .iter()
                .zip(lo.iter().zip(hi))
                .map(|(&v, (&a, &b))| (v, Float::with_val(prec, a), Float::with_val(prec, b)))
                .collect();
            // Π half-widths, rigorously.
            let mut halfvol = ArbBall::from_f64(1.0, prec);
            for (a, b) in lo.iter().zip(hi) {
                let w = ArbBall::from_f64(*b, prec) - ArbBall::from_f64(*a, prec);
                halfvol = halfvol * (w * ArbBall::from_f64(0.5, prec));
            }
            let tm_try = (|| {
                let mut ctx = TaylorContext::new(pool, &boxes, order, prec)?;
                let mut out = Vec::with_capacity(exprs.len());
                for &e in exprs {
                    let tm = ctx.eval(e)?;
                    out.push(tm.integrate_normalized()? * halfvol.clone());
                }
                Ok::<_, ValidatedError>(out)
            })();
            match tm_try {
                Ok(v) => Ok(v),
                Err(e) if depth < 30 => Err(e),
                Err(e) => {
                    // Last resort on a tiny cell: width × range by interval
                    // evaluation, which needs no derivative.
                    let mut ie = IntervalEval::new(prec);
                    for (v, (a, b)) in boxes.iter().map(|(v, a, b)| (*v, (a, b))) {
                        ie.bind(v, from_bounds(a, b, prec));
                    }
                    let vol = halfvol * ArbBall::from_f64(2f64.powi(n as i32), prec);
                    let mut out = Vec::new();
                    for &x in exprs {
                        match ie.eval(x, pool) {
                            Some(r) if crate::validated::is_finite(&r) => out.push(r * vol.clone()),
                            _ => return Err(e),
                        }
                    }
                    Ok(out)
                }
            }
        };
    // Initial grid: 4 cells per side.
    let k = 4usize;
    let mut cells: Vec<Cell> = Vec::new();
    let mut idx = vec![0usize; n];
    loop {
        let lo: Vec<f64> = (0..n)
            .map(|i| bx[i].0 + (bx[i].1 - bx[i].0) * idx[i] as f64 / k as f64)
            .collect();
        let hi: Vec<f64> = (0..n)
            .map(|i| bx[i].0 + (bx[i].1 - bx[i].0) * (idx[i] + 1) as f64 / k as f64)
            .collect();
        cells.push(Cell {
            vals: eval_cell(&lo, &hi, 0).ok(),
            lo,
            hi,
            depth: 0,
        });
        let mut j = 0;
        loop {
            if j == n {
                break;
            }
            idx[j] += 1;
            if idx[j] < k {
                break;
            }
            idx[j] = 0;
            j += 1;
        }
        if j == n {
            break;
        }
    }
    let m = exprs.len();
    let mut last_err: Option<ValidatedError> = None;
    loop {
        // Totals and scales.
        let mut totals: Vec<ArbBall> = vec![ArbBall::from_f64(0.0, prec); m];
        let mut all_ok = true;
        for c in &cells {
            match &c.vals {
                Some(v) => {
                    for j in 0..m {
                        totals[j] = totals[j].clone() + v[j].clone();
                    }
                }
                None => all_ok = false,
            }
        }
        let scales: Vec<f64> = totals
            .iter()
            .map(|t| t.mid_f64().abs().max(1e-300))
            .collect();
        let done = all_ok
            && totals
                .iter()
                .zip(&scales)
                .all(|(t, s)| 2.0 * t.rad_f64() <= tol * s);
        if done {
            return Ok((totals, false));
        }
        if cells.len() >= max_cells {
            if all_ok {
                return Ok((totals, true));
            }
            return Err(EnergyBoundError::Validated(last_err.unwrap_or(
                ValidatedError::DomainViolation {
                    what: "no Taylor model could be built on part of the box".into(),
                },
            )));
        }
        // Pick the worst cell: unevaluated first, else largest relative width.
        let mut worst = 0usize;
        let mut worst_w = -1.0f64;
        for (i, c) in cells.iter().enumerate() {
            let w = match &c.vals {
                None => f64::INFINITY,
                Some(v) => v
                    .iter()
                    .zip(&scales)
                    .map(|(b, s)| 2.0 * b.rad_f64() / s)
                    .sum(),
            };
            if w > worst_w {
                worst_w = w;
                worst = i;
            }
        }
        let c = cells.swap_remove(worst);
        let dim = (0..n)
            .max_by(|&a, &b| {
                (c.hi[a] - c.lo[a])
                    .partial_cmp(&(c.hi[b] - c.lo[b]))
                    .unwrap()
            })
            .unwrap();
        let mid = 0.5 * (c.lo[dim] + c.hi[dim]);
        let mut hi1 = c.hi.clone();
        hi1[dim] = mid;
        let mut lo2 = c.lo.clone();
        lo2[dim] = mid;
        for (lo, hi) in [(c.lo.clone(), hi1), (lo2, c.hi.clone())] {
            let vals = match eval_cell(&lo, &hi, c.depth + 1) {
                Ok(v) => Some(v),
                Err(e) => {
                    if c.depth + 1 >= 30 {
                        return Err(EnergyBoundError::Validated(e));
                    }
                    last_err = Some(e);
                    None
                }
            };
            cells.push(Cell {
                lo,
                hi,
                vals,
                depth: c.depth + 1,
            });
        }
    }
}

/// One-dimensional integral with a relative tolerance.
fn integrate_1d(
    pool: &ExprPool,
    e: ExprId,
    v: ExprId,
    a: f64,
    b: f64,
    opts: &EnergyOptions,
) -> Result<(ArbBall, bool)> {
    let prec = opts.prec.min(256);
    let coarse = IntegralOptions {
        order: opts.quad_order.max(4),
        prec,
        tol: 1e-3,
        max_subdivisions: opts.quad_max_boxes,
    };
    let r0 = verified_integral(e, pool, v, a, b, &coarse)?;
    let scale = r0.enclosure().mid_f64().abs().max(1e-300);
    let fine = IntegralOptions {
        tol: opts.quad_tol * scale,
        ..coarse
    };
    let r = verified_integral(e, pool, v, a, b, &fine)?;
    Ok((r.enclosure().clone(), r.budget_exhausted))
}

fn check_vanishes(pool: &ExprPool, psi: ExprId, x: ExprId, at: f64) -> Result<()> {
    let mut m = HashMap::new();
    m.insert(x, exact_f64(pool, at)?);
    let v = simp(pool, subs(psi, &m, pool));
    if is_literal_zero(pool, v) {
        Ok(())
    } else {
        Err(EnergyBoundError::BoundaryCondition {
            what: format!(
                "psi could not be proved to vanish at {} = {at} (got {})",
                pool.display(x),
                pool.display(v)
            ),
        })
    }
}

fn proven_zero(pool: &ExprPool, e: ExprId) -> bool {
    is_literal_zero(pool, simp(pool, e))
}

/// Whether `f` is invariant under all rotations of `R^n`, `n ≥ 2`: every
/// angular derivative `(x_i ∂_j − x_j ∂_i) f` must simplify to the literal
/// `0`. (The rotation orbits are spheres, connected for `n ≥ 2`, so a
/// function continuous off the origin with vanishing angular derivatives is
/// constant on each sphere.) Anything short of a proof answers `false`.
fn rotation_invariant(pool: &ExprPool, f: ExprId, vars: &[ExprId]) -> bool {
    for i in 0..vars.len() {
        for j in i + 1..vars.len() {
            let (Ok(dj), Ok(di)) = (d(pool, f, vars[j]), d(pool, f, vars[i])) else {
                return false;
            };
            let ang = pool.add(vec![
                pool.mul(vec![vars[i], dj]),
                pool.mul(vec![pool.integer(-1), vars[j], di]),
            ]);
            if !proven_zero(pool, ang) {
                return false;
            }
        }
    }
    true
}

/// The parity of `f` under `x → −x` (one coordinate), when it is proved:
/// `Some(true)` even, `Some(false)` odd.
fn reflection_parity(pool: &ExprPool, f: ExprId, x: ExprId) -> Option<bool> {
    let mut m = HashMap::new();
    m.insert(x, pool.mul(vec![pool.integer(-1), x]));
    let g = subs(f, &m, pool);
    let minus_f = pool.mul(vec![pool.integer(-1), f]);
    if proven_zero(pool, pool.add(vec![g, minus_f])) {
        return Some(true);
    }
    if proven_zero(pool, pool.add(vec![g, f])) {
        return Some(false);
    }
    None
}

/// A rotation-invariant Cartesian problem on `R^n` (`n = 2, 3`) rewritten as
/// the radial problem `ψ(r, 0, …, 0)` on `R^n`: the same Rayleigh quotient
/// and `⟨H²⟩` (the surface factor `|S^{n−1}|` cancels), integrated in one
/// dimension instead of `n`.
fn radial_reduction(pool: &ExprPool, problem: &TrialProblem) -> Option<TrialProblem> {
    let n = problem.vars.len();
    if !(2..=3).contains(&n) || problem.domain != SpatialDomain::Whole {
        return None;
    }
    if !rotation_invariant(pool, problem.psi, &problem.vars)
        || !rotation_invariant(pool, problem.potential, &problem.vars)
    {
        return None;
    }
    let r = pool.symbol("r_radial_reduction", crate::kernel::Domain::Positive);
    let mut m = HashMap::new();
    m.insert(problem.vars[0], r);
    for &x in &problem.vars[1..] {
        m.insert(x, pool.integer(0));
    }
    let psi = simp(pool, subs(problem.psi, &m, pool));
    let v = simp(pool, subs(problem.potential, &m, pool));
    let mut out = problem.clone();
    out.psi = psi;
    out.potential = v;
    out.vars = vec![r];
    out.coords = Coordinates::Radial { dim: n as u32 };
    Some(out)
}

pub(crate) fn quadrature(
    pool: &ExprPool,
    problem: &TrialProblem,
    opts: &EnergyOptions,
) -> Result<QuadParts> {
    if let Some(radial) = radial_reduction(pool, problem) {
        let mut parts = quadrature(pool, &radial, opts)?;
        parts.log.insert(
            0,
            format!(
                "psi and V are rotation invariant on R^{} (every angular derivative (x_i d_j - x_j d_i) simplifies to 0): reduced to the radial problem psi(r) = {} with measure r^{}",
                problem.vars.len(),
                pool.display(radial.psi),
                problem.vars.len() - 1
            ),
        );
        parts.assumptions.insert(
            0,
            "psi and V are continuous away from the origin, so vanishing angular derivatives make them functions of |x| alone; the certified (cut-off) trial is radial and is also a valid Cartesian trial".into(),
        );
        return Ok(parts);
    }
    quadrature_direct(pool, problem, opts)
}

fn quadrature_direct(
    pool: &ExprPool,
    problem: &TrialProblem,
    opts: &EnergyOptions,
) -> Result<QuadParts> {
    let kp_q = (problem.mass.clone() * 2u32).recip();
    let kp = rat_expr(pool, &kp_q);
    let neg_kp = rat_expr(pool, &(-kp_q.clone()));
    let vpot = problem.potential;
    let psi = problem.psi;
    let mut log = Vec::new();
    let mut assumptions = Vec::new();
    let p = opts.cutoff_power.max(1);
    match problem.coords {
        Coordinates::Cartesian => {
            let vars = &problem.vars;
            let n = vars.len();
            let (psi_c, bx): (ExprId, Vec<(f64, f64)>) = match &problem.domain {
                SpatialDomain::Whole => {
                    let l = opts
                        .cutoff_radius
                        .unwrap_or_else(|| auto_cutoff(pool, psi, vars));
                    let le = exact_f64(pool, l)?;
                    let mut fs = vec![psi];
                    for &x in vars {
                        fs.push(cutoff_factor(pool, x, le, p));
                    }
                    log.push(format!(
                        "whole space: certified trial is psi * prod_i (1 - (x_i/{l})^{})^2, supported in [-{l}, {l}]^{n}",
                        2 * p
                    ));
                    assumptions.push(format!(
                        "the bound is for the cut-off trial psi*chi_L (L = {l}, p = {p}), itself a valid trial in H^1 and in the operator domain (chi_L and grad chi_L vanish on the boundary of the box); it approaches the bound for psi as L grows"
                    ));
                    (pool.mul(fs), vec![(-l, l); n])
                }
                SpatialDomain::DirichletBox(b) => {
                    for (i, &x) in vars.iter().enumerate() {
                        check_vanishes(pool, psi, x, b[i].0)?;
                        check_vanishes(pool, psi, x, b[i].1)?;
                    }
                    log.push("Dirichlet box: psi = 0 on every face (proved symbolically)".into());
                    assumptions.push("psi in H^1_0(box); for <H^2>, psi in the Dirichlet operator domain (smooth on the closed box, as certified by the Taylor models, and zero on the boundary)".into());
                    (psi, b.clone())
                }
            };
            let grads: Vec<ExprId> = vars
                .iter()
                .map(|&x| d(pool, psi_c, x))
                .collect::<Result<_>>()?;
            let two = pool.integer(2);
            let norm_e = pool.pow(psi_c, two);
            let kin_e = pool.mul(vec![
                kp,
                pool.add(grads.iter().map(|&g| pool.pow(g, two)).collect()),
            ]);
            let pot_e = pool.mul(vec![vpot, norm_e]);
            let mut exprs = vec![norm_e, kin_e, pot_e];
            if opts.want_h2 {
                let mut lap = Vec::new();
                for (g, &x) in grads.iter().zip(vars) {
                    lap.push(d(pool, *g, x)?);
                }
                let hpsi = pool.add(vec![
                    pool.mul(vec![neg_kp, pool.add(lap)]),
                    pool.mul(vec![vpot, psi_c]),
                ]);
                exprs.push(pool.pow(hpsi, two));
            }
            // Reflection symmetry: where psi has a proved parity in x_i and V
            // is even in x_i, every integrand (psi^2, |grad psi|^2, V psi^2,
            // (H psi)^2) is even in x_i, so a symmetric box can be halved.
            let mut bx = bx;
            let mut folds = 0u32;
            for (i, &x) in vars.iter().enumerate() {
                if bx[i].0 != -bx[i].1 {
                    continue;
                }
                if reflection_parity(pool, psi, x).is_some()
                    && reflection_parity(pool, vpot, x) == Some(true)
                {
                    bx[i].0 = 0.0;
                    folds += 1;
                }
            }
            if folds > 0 {
                log.push(format!(
                    "reflection symmetry: psi has a proved parity and V is even in {folds} coordinate(s), so the integrals are 2^{folds} times those over the half box {bx:?}"
                ));
            }
            let prec = opts.prec.min(256);
            let (vals, exhausted) = if n == 1 {
                let mut out = Vec::new();
                let mut ex = false;
                for &e in &exprs {
                    let (v, x) = integrate_1d(pool, e, vars[0], bx[0].0, bx[0].1, opts)?;
                    out.push(v);
                    ex |= x;
                }
                (out, ex)
            } else {
                let order = match n {
                    2 => opts.quad_order.min(8),
                    _ => opts.quad_order.min(5),
                };
                nd_integrate(
                    pool,
                    &exprs,
                    vars,
                    &bx,
                    order,
                    prec.min(128),
                    opts.quad_tol.max(1e-12),
                    opts.quad_max_boxes,
                )?
            };
            log.push(format!(
                "validated Taylor-model quadrature over {:?} (kinetic term as (1/2m)||grad psi||^2)",
                bx
            ));
            if exhausted {
                log.push(
                    "work budget exhausted: enclosures are sound but wider than the tolerance"
                        .into(),
                );
            }
            let fold = ArbBall::from_f64(2f64.powi(folds as i32), prec);
            let mut it = vals.into_iter().map(|v| v * fold.clone());
            Ok(QuadParts {
                norm: it.next().unwrap(),
                kin: it.next().unwrap(),
                pot: it.next().unwrap(),
                h2: it.next(),
                log,
                assumptions,
                budget_exhausted: exhausted,
            })
        }
        Coordinates::Radial { dim } => {
            let r = problem.vars[0];
            let (psi_c, rmax) = match &problem.domain {
                SpatialDomain::Whole => {
                    let l = opts
                        .cutoff_radius
                        .unwrap_or_else(|| auto_cutoff(pool, psi, &[r]));
                    let le = exact_f64(pool, l)?;
                    log.push(format!(
                        "whole space: certified trial is psi(r) (1 - (r/{l})^{})^2, supported in r <= {l}",
                        2 * p
                    ));
                    assumptions.push(format!(
                        "the bound is for the cut-off trial psi*chi_L (L = {l}, p = {p}), itself a valid radial trial in the operator domain; it approaches the bound for psi as L grows"
                    ));
                    (pool.mul(vec![psi, cutoff_factor(pool, r, le, p)]), l)
                }
                SpatialDomain::DirichletBox(b) => {
                    check_vanishes(pool, psi, r, b[0].1)?;
                    log.push("Dirichlet ball: psi(R) = 0 (proved symbolically)".into());
                    assumptions.push(
                        "psi in H^1_0(ball) (radial); for <H^2>, in the Dirichlet operator domain"
                            .into(),
                    );
                    (psi, b[0].1)
                }
            };
            let two = pool.integer(2);
            let dpsi = d(pool, psi_c, r)?;
            let meas = |e: ExprId| -> ExprId {
                if dim == 1 {
                    simp(pool, e)
                } else {
                    simp(
                        pool,
                        pool.mul(vec![pool.pow(r, pool.integer(dim as i64 - 1)), e]),
                    )
                }
            };
            let norm_e = meas(pool.pow(psi_c, two));
            let kin_e = meas(pool.mul(vec![kp, pool.pow(dpsi, two)]));
            // r^k V distributed over the terms of V, so that a Coulomb
            // 1/r meets the measure and cancels before any Taylor model sees it.
            let rv = |k: i64| -> ExprId {
                if k == 0 {
                    return vpot;
                }
                let terms = match pool.get(vpot) {
                    ExprData::Add(a) => a,
                    _ => vec![vpot],
                };
                pool.add(
                    terms
                        .into_iter()
                        .map(|t| simp(pool, pool.mul(vec![pool.pow(r, pool.integer(k)), t])))
                        .collect(),
                )
            };
            let pot_e = pool.mul(vec![rv(dim as i64 - 1), pool.pow(psi_c, two)]);
            let mut exprs = vec![norm_e, kin_e, pot_e];
            if opts.want_h2 {
                if dim == 1 {
                    let mut m = HashMap::new();
                    m.insert(r, pool.integer(0));
                    let s = simp(pool, subs(dpsi, &m, pool));
                    if !is_literal_zero(pool, s) {
                        return Err(EnergyBoundError::NotInOperatorDomain {
                            what: "in 1-D radial coordinates psi'(0) could not be proved zero, so the even extension may have a kink (a delta in its Laplacian)".into(),
                        });
                    }
                }
                let d2 = d(pool, dpsi, r)?;
                // r^m Hψ with r^{2m} = r^{d−1} for odd d; for even d an
                // extra factor r stays outside the square.
                let m = (dim as i64 - 1) / 2;
                let rm = |k: i64| -> ExprId {
                    if k == 0 {
                        pool.integer(1)
                    } else {
                        pool.pow(r, pool.integer(k))
                    }
                };
                let mut lap_terms = vec![pool.mul(vec![rm(m), d2])];
                if dim > 1 {
                    lap_terms.push(pool.mul(vec![pool.integer(dim as i64 - 1), rm(m - 1), dpsi]));
                }
                let rh = simp(
                    pool,
                    pool.add(vec![
                        pool.mul(vec![neg_kp, pool.add(lap_terms)]),
                        pool.mul(vec![rv(m), psi_c]),
                    ]),
                );
                let sq = pool.pow(rh, two);
                let h2e = if dim % 2 == 0 {
                    simp(pool, pool.mul(vec![r, sq]))
                } else {
                    sq
                };
                exprs.push(h2e);
            }
            let mut vals = Vec::new();
            let mut ex = false;
            for &e in &exprs {
                let (v, x) = integrate_1d(pool, e, r, 0.0, rmax, opts)?;
                vals.push(v);
                ex |= x;
            }
            log.push(format!(
                "validated 1-D Taylor-model quadrature on [0, {rmax}] with measure r^{} (surface factor cancels)",
                dim - 1
            ));
            if ex {
                log.push(
                    "work budget exhausted: enclosures are sound but wider than the tolerance"
                        .into(),
                );
            }
            let mut it = vals.into_iter();
            Ok(QuadParts {
                norm: it.next().unwrap(),
                kin: it.next().unwrap(),
                pot: it.next().unwrap(),
                h2: it.next(),
                log,
                assumptions,
                budget_exhausted: ex,
            })
        }
        Coordinates::Hylleraas => Err(EnergyBoundError::InvalidProblem {
            what: "validated quadrature does not cover Hylleraas coordinates".into(),
        }),
    }
}
