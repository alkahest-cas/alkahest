//! Monte Carlo tier — **statistical, not rigorous**.
//!
//! Metropolis sampling from `|ψ|²` with Gaussian proposals; the local
//! energy `E_L = Hψ/ψ` (with `Hψ` from symbolic differentiation) is averaged,
//! and a confidence interval comes from batch means with a Student-t
//! quantile. The interval is a statement about sampling error under the
//! usual Markov-chain assumptions, never a bound.

use super::{
    Coordinates, EnergyBoundError, EnergyMoments, EnergyOptions, Result, SpatialDomain, Tier,
    TrialProblem,
};
use crate::ball::ArbBall;
use crate::kernel::{ExprId, ExprPool};
use rug::{Float, Rational};
use std::collections::HashMap;

/// xoshiro256** seeded by splitmix64.
struct Rng {
    s: [u64; 4],
    spare: Option<f64>,
}

impl Rng {
    fn new(seed: u64) -> Self {
        let mut z = seed;
        let mut next = || {
            z = z.wrapping_add(0x9e3779b97f4a7c15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
            x ^ (x >> 31)
        };
        Rng {
            s: [next(), next(), next(), next()],
            spare: None,
        }
    }

    fn next_u64(&mut self) -> u64 {
        let r = self.s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        r
    }

    fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) * (1.0 / (1u64 << 53) as f64)
    }

    fn normal(&mut self) -> f64 {
        if let Some(v) = self.spare.take() {
            return v;
        }
        let u1 = self.uniform();
        let u2 = self.uniform();
        let r = (-2.0 * u1.ln()).sqrt();
        let th = 2.0 * std::f64::consts::PI * u2;
        self.spare = Some(r * th.sin());
        r * th.cos()
    }
}

/// Standard normal quantile (Acklam's rational approximation, |error| < 1.2e-9).
fn norm_quantile(p: f64) -> f64 {
    let a = [
        -3.969683028665376e+01,
        2.209460984245205e+02,
        -2.759285104469687e+02,
        1.38357751867269e+02,
        -3.066479806614716e+01,
        2.506628277459239e+00,
    ];
    let b = [
        -5.447609879822406e+01,
        1.615858368580409e+02,
        -1.556989798598866e+02,
        6.680131188771972e+01,
        -1.328068155288572e+01,
    ];
    let c = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
        4.374664141464968e+00,
        2.938163982698783e+00,
    ];
    let d = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e+00,
        3.754408661907416e+00,
    ];
    let pl = 0.02425;
    if p < pl {
        let q = (-2.0 * p.ln()).sqrt();
        (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
            / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    } else if p <= 1.0 - pl {
        let q = p - 0.5;
        let r = q * q;
        (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
    } else {
        -norm_quantile(1.0 - p)
    }
}

/// Student-t quantile by the Cornish–Fisher expansion in `1/ν`.
fn t_quantile(p: f64, nu: f64) -> f64 {
    let z = norm_quantile(p);
    let z3 = z * z * z;
    let z5 = z3 * z * z;
    z + (z3 + z) / (4.0 * nu) + (5.0 * z5 + 16.0 * z3 + 3.0 * z) / (96.0 * nu * nu)
}

fn rat_expr(pool: &ExprPool, q: &Rational) -> ExprId {
    pool.rational(q.numer().clone(), q.denom().clone())
}

pub(crate) fn monte_carlo(
    pool: &ExprPool,
    problem: &TrialProblem,
    opts: &EnergyOptions,
) -> Result<EnergyMoments> {
    if problem.coords != Coordinates::Cartesian {
        return Err(EnergyBoundError::InvalidProblem {
            what: "the Monte Carlo tier works in Cartesian coordinates".into(),
        });
    }
    if opts.mc_samples < 1000 || opts.mc_batches < 2 || opts.mc_batches > opts.mc_samples / 10 {
        return Err(EnergyBoundError::InvalidProblem {
            what: "need mc_samples >= 1000 and 2 <= mc_batches <= mc_samples/10".into(),
        });
    }
    if !(opts.mc_confidence > 0.0 && opts.mc_confidence < 1.0) {
        return Err(EnergyBoundError::InvalidProblem {
            what: "mc_confidence must be in (0, 1)".into(),
        });
    }
    let vars = &problem.vars;
    let n = vars.len();
    let kp = (problem.mass.clone() * 2u32).recip();
    let neg_kp = rat_expr(pool, &(-kp));
    let psi = problem.psi;
    let mut lap = Vec::new();
    for &x in vars {
        let g = crate::diff::diff(psi, x, pool)
            .map_err(|e| EnergyBoundError::MonteCarlo {
                what: format!("differentiation failed: {e}"),
            })?
            .value;
        let gg = crate::diff::diff(g, x, pool)
            .map_err(|e| EnergyBoundError::MonteCarlo {
                what: format!("differentiation failed: {e}"),
            })?
            .value;
        lap.push(gg);
    }
    let hpsi = pool.add(vec![
        pool.mul(vec![neg_kp, pool.add(lap)]),
        pool.mul(vec![problem.potential, psi]),
    ]);
    let bx: Option<Vec<(f64, f64)>> = match &problem.domain {
        SpatialDomain::Whole => None,
        SpatialDomain::DirichletBox(b) => Some(b.clone()),
    };
    let inside = |x: &[f64]| -> bool {
        match &bx {
            None => true,
            Some(b) => x.iter().zip(b).all(|(v, (lo, hi))| v > lo && v < hi),
        }
    };
    let mut bind: HashMap<ExprId, f64> = HashMap::new();
    let mut eval = |e: ExprId, x: &[f64]| -> Option<f64> {
        for (v, &c) in vars.iter().zip(x) {
            bind.insert(*v, c);
        }
        crate::eval::eval_f64(e, pool, &bind).ok()
    };
    let mut rng = Rng::new(opts.mc_seed);
    // starting point
    let mut x = vec![0.0; n];
    let mut psi_x = None;
    for _ in 0..10_000 {
        for (i, xi) in x.iter_mut().enumerate() {
            *xi = match &bx {
                None => rng.normal(),
                Some(b) => b[i].0 + (b[i].1 - b[i].0) * rng.uniform(),
            };
        }
        if let Some(p) = eval(psi, &x) {
            if p != 0.0 && p.is_finite() && inside(&x) {
                psi_x = Some(p);
                break;
            }
        }
    }
    let mut psi_x = psi_x.ok_or_else(|| EnergyBoundError::MonteCarlo {
        what: "could not find a starting point where psi is finite and non-zero".into(),
    })?;
    let mut step = opts.mc_step.unwrap_or(1.0 / (n as f64).sqrt().max(1.0));
    let mut y = vec![0.0; n];
    let mut acc_win = 0usize;
    let mut tot_acc = 0usize;
    let total = opts.mc_burn_in + opts.mc_samples;
    let nb = opts.mc_batches;
    let per = opts.mc_samples / nb;
    let mut bsum = vec![0.0f64; nb];
    let mut bsum2 = vec![0.0f64; nb];
    let mut skipped = 0usize;
    let mut collected = 0usize;
    for it in 0..total {
        for i in 0..n {
            y[i] = x[i] + step * rng.normal();
        }
        if inside(&y) {
            if let Some(py) = eval(psi, &y) {
                if py.is_finite() {
                    let ratio = (py / psi_x) * (py / psi_x);
                    if rng.uniform() < ratio {
                        x.copy_from_slice(&y);
                        psi_x = py;
                        acc_win += 1;
                        if it >= opts.mc_burn_in {
                            tot_acc += 1;
                        }
                    }
                }
            }
        }
        if it < opts.mc_burn_in {
            if (it + 1) % 500 == 0 {
                let rate = acc_win as f64 / 500.0;
                step *= (2.0 * (rate - 0.5)).exp();
                step = step.clamp(1e-6, 1e6);
                acc_win = 0;
            }
            continue;
        }
        let k = it - opts.mc_burn_in;
        let b = k / per;
        if b >= nb {
            break;
        }
        match eval(hpsi, &x) {
            Some(h) => {
                let el = h / psi_x;
                if el.is_finite() {
                    bsum[b] += el;
                    bsum2[b] += el * el;
                    collected += 1;
                } else {
                    skipped += 1;
                }
            }
            None => skipped += 1,
        }
    }
    if collected < opts.mc_samples / 2 {
        return Err(EnergyBoundError::MonteCarlo {
            what: format!("the local energy could not be evaluated at {skipped} of the samples"),
        });
    }
    let means: Vec<f64> = bsum.iter().map(|s| s / per as f64).collect();
    let means2: Vec<f64> = bsum2.iter().map(|s| s / per as f64).collect();
    let stats = |v: &[f64]| -> (f64, f64) {
        let m = v.iter().sum::<f64>() / v.len() as f64;
        let var = v.iter().map(|a| (a - m) * (a - m)).sum::<f64>() / (v.len() as f64 - 1.0);
        (m, (var / v.len() as f64).sqrt())
    };
    let (h, se) = stats(&means);
    let (h2, se2) = stats(&means2);
    let tq = t_quantile(0.5 + opts.mc_confidence / 2.0, (nb - 1) as f64);
    let prec = opts.prec;
    let ball = |m: f64, s: f64| -> ArbBall {
        let lo = Float::with_val(prec, m - tq * s);
        let hi = Float::with_val(prec, m + tq * s);
        crate::validated::from_bounds(&lo, &hi, prec)
    };
    let pct = 100.0 * opts.mc_confidence;
    let log = vec![
        format!(
            "Metropolis sampling of |psi|^2 in {n} dimension(s): {} burn-in + {} samples, seed {}, final step {step:.4}, acceptance {:.3}",
            opts.mc_burn_in,
            opts.mc_samples,
            opts.mc_seed,
            tot_acc as f64 / opts.mc_samples as f64
        ),
        format!(
            "local energy E_L = H psi / psi (H psi by symbolic differentiation); {nb} batch means, Student-t quantile {tq:.4} for a {pct:.0}% interval"
        ),
        format!("<H> ~ {h:.10} +/- {:.3e} (statistical); <H^2> ~ {h2:.10} +/- {:.3e}", tq * se, tq * se2),
        "STATISTICAL ESTIMATE, NOT A RIGOROUS BOUND".into(),
    ];
    Ok(EnergyMoments {
        tier: Tier::MonteCarlo,
        norm: ArbBall::from_f64(1.0, prec),
        h_mean: ball(h, se),
        h2_mean: opts.want_h2.then(|| ball(h2, se2)),
        exact_h_mean: None,
        exact_h2_mean: None,
        closed_form: None,
        assumptions: vec![
            "NON-RIGOROUS: the interval is a statistical confidence interval, valid only if the Markov chain has equilibrated, the batch means are approximately independent and normal, and E_L has finite variance (it does not when a cusp condition is violated with Coulomb terms)".into(),
        ],
        log,
        confidence: Some(opts.mc_confidence),
        budget_exhausted: false,
        elapsed_secs: 0.0,
    })
}
