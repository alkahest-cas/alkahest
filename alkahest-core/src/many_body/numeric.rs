//! Float64 evaluation of Slater–Jastrow wavefunctions at a batch of points:
//! `ψ` (as sign and `log|ψ|`), `∇ψ/ψ` and `Δψ/ψ`, for VMC.
//!
//! ```text
//! ψ = det[φ↑_a(r_b)] · det[φ↓_a(r_b)] · exp(Σ_{i<j} u_{σ_iσ_j}(r_ij))
//! ```
//!
//! The orbitals with their gradients and Laplacians (derived symbolically,
//! exactly, once) and the pair functions `u, u′, u″` (likewise) are compiled
//! with [`crate::jit::compile_many`]. Per point and spin block: one `O(n³)` LU
//! factorisation with partial pivoting gives `sign` and `log|det|`, the
//! inverse `M⁻¹` gives the log-determinant derivatives (Jacobi's formula)
//!
//! ```text
//! ∇_b log det M = Σ_a (M⁻¹)_{ab} ∇φ_a(r_b),     Δ_b det M / det M = Σ_a (M⁻¹)_{ab} Δφ_a(r_b)
//! ```
//!
//! (`M_{ba} = φ_a(r_b)`), and the Jastrow part costs `O(N²)`:
//! `∇_i U = Σ_{j≠i} u′(r_ij) (r_i − r_j)/r_ij`,
//! `Δ_i U = Σ_{j≠i} u″(r_ij) + (D−1) u′(r_ij)/r_ij`. Then
//!
//! ```text
//! ∇_i ψ/ψ = ∇_i log D + ∇_i U
//! Δψ/ψ    = Σ_i Δ_i D/D + 2 ∇_i log D · ∇_i U + Δ_i U + |∇_i U|²
//! ```
//!
//! These are floating-point numbers: statistical inputs for VMC, never a
//! certificate. A singular determinant (a node) is reported as `sign = 0`,
//! `log|ψ| = −∞` and NaN derivatives rather than an error.

use crate::jit::{compile_many, CompiledVecFn};
use crate::kernel::{ExprData, ExprId, ExprPool};
use crate::simplify::engine::simplify;

use super::error::ManyBodyError;

/// A compiled Slater–Jastrow wavefunction.
pub struct SlaterJastrowEvaluator {
    dim: usize,
    n_up: usize,
    n_down: usize,
    orb_up: Option<CompiledVecFn>,
    orb_down: Option<CompiledVecFn>,
    pair_same: Option<CompiledVecFn>,
    pair_opp: Option<CompiledVecFn>,
}

/// The values at a batch of `B` points (`N` particles in `D` dimensions).
#[derive(Clone, Debug, Default)]
pub struct SlaterJastrowValues {
    /// `sign(ψ)` (`0` at a node), length `B`.
    pub sign: Vec<f64>,
    /// `log|ψ|`, length `B`.
    pub log_abs: Vec<f64>,
    /// `∇ψ/ψ`, row-major `B × N × D`.
    pub grad_log: Vec<f64>,
    /// `Δψ/ψ`, length `B`.
    pub lap_over_psi: Vec<f64>,
}

fn expr_err(what: &str, e: impl std::fmt::Display) -> ManyBodyError {
    ManyBodyError::Expression {
        detail: format!("{what}: {e}"),
    }
}

fn derivative(e: ExprId, v: ExprId, pool: &ExprPool) -> Result<ExprId, ManyBodyError> {
    let d = crate::diff::diff(e, v, pool).map_err(|err| expr_err("differentiation", err))?;
    Ok(simplify(d.value, pool).value)
}

fn compile_orbitals(
    orbitals: &[ExprId],
    vars: &[ExprId],
    pool: &ExprPool,
) -> Result<Option<CompiledVecFn>, ManyBodyError> {
    if orbitals.is_empty() {
        return Ok(None);
    }
    let mut outs = Vec::with_capacity(orbitals.len() * (vars.len() + 2));
    for &phi in orbitals {
        outs.push(phi);
        let mut lap = Vec::new();
        for &v in vars {
            let d1 = derivative(phi, v, pool)?;
            lap.push(derivative(d1, v, pool)?);
            outs.push(d1);
        }
        outs.push(simplify(pool.add(lap), pool).value);
    }
    compile_many(&outs, vars, pool)
        .map(Some)
        .map_err(|e| expr_err("compiling the orbitals", e))
}

fn compile_pair(
    u: Option<ExprId>,
    r: Option<ExprId>,
    pool: &ExprPool,
) -> Result<Option<CompiledVecFn>, ManyBodyError> {
    let Some(u) = u else { return Ok(None) };
    let Some(r) = r else {
        return Err(ManyBodyError::Expression {
            detail: "a pair Jastrow function needs its distance variable r".into(),
        });
    };
    let u1 = derivative(u, r, pool)?;
    let u2 = derivative(u1, r, pool)?;
    compile_many(&[u, u1, u2], &[r], pool)
        .map(Some)
        .map_err(|e| expr_err("compiling the Jastrow pair function", e))
}

/// Scratch space for one point.
struct Scratch {
    orb: Vec<f64>,
    m: Vec<f64>,
    lu: Vec<f64>,
    inv: Vec<f64>,
    piv: Vec<usize>,
    dphi: Vec<f64>,
    lphi: Vec<f64>,
    grad_u: Vec<f64>,
    lap_det: Vec<f64>,
    diff: Vec<f64>,
    col: Vec<f64>,
    pair: [f64; 3],
}

impl Scratch {
    fn new(nmax: usize, dim: usize) -> Scratch {
        Scratch {
            orb: vec![0.0; nmax * (dim + 2)],
            m: vec![0.0; nmax * nmax],
            lu: vec![0.0; nmax * nmax],
            inv: vec![0.0; nmax * nmax],
            piv: vec![0; nmax],
            dphi: vec![0.0; nmax * nmax * dim],
            lphi: vec![0.0; nmax * nmax],
            grad_u: vec![0.0; (nmax * 2 + 1) * dim],
            lap_det: vec![0.0; nmax * 2 + 1],
            diff: vec![0.0; dim],
            col: vec![0.0; nmax],
            pair: [0.0; 3],
        }
    }
}

/// In-place LU with partial pivoting of the `n × n` row-major `a`; returns
/// `(sign, log|det|)`, or `None` for an exactly singular matrix.
fn lu_factor(a: &mut [f64], piv: &mut [usize], n: usize) -> Option<(f64, f64)> {
    let mut sign = 1.0;
    let mut logdet = 0.0;
    for (i, p) in piv.iter_mut().enumerate().take(n) {
        *p = i;
    }
    for k in 0..n {
        let mut p = k;
        let mut best = a[k * n + k].abs();
        for i in k + 1..n {
            let v = a[i * n + k].abs();
            if v > best {
                best = v;
                p = i;
            }
        }
        if best == 0.0 || !best.is_finite() {
            return None;
        }
        if p != k {
            for j in 0..n {
                a.swap(k * n + j, p * n + j);
            }
            piv.swap(k, p);
            sign = -sign;
        }
        let pivot = a[k * n + k];
        if pivot < 0.0 {
            sign = -sign;
        }
        logdet += pivot.abs().ln();
        for i in k + 1..n {
            let f = a[i * n + k] / pivot;
            a[i * n + k] = f;
            if f != 0.0 {
                for j in k + 1..n {
                    a[i * n + j] -= f * a[k * n + j];
                }
            }
        }
    }
    Some((sign, logdet))
}

/// `inv = A⁻¹` from the LU factors (row-major).
fn lu_inverse(lu: &[f64], piv: &[usize], n: usize, inv: &mut [f64], col: &mut [f64]) {
    // Solve A X = I column by column: P A = L U.
    for c in 0..n {
        // y = L⁻¹ P e_c
        for i in 0..n {
            col[i] = if piv[i] == c { 1.0 } else { 0.0 };
        }
        for i in 0..n {
            let mut s = col[i];
            for j in 0..i {
                s -= lu[i * n + j] * col[j];
            }
            col[i] = s;
        }
        for i in (0..n).rev() {
            let mut s = col[i];
            for j in i + 1..n {
                s -= lu[i * n + j] * col[j];
            }
            col[i] = s / lu[i * n + i];
        }
        for i in 0..n {
            inv[i * n + c] = col[i];
        }
    }
}

impl SlaterJastrowEvaluator {
    /// Compile `ψ = det↑ · det↓ · exp(Σ_{i<j} u(r_ij))`.
    ///
    /// `orbitals_up` / `orbitals_down` are expressions in `orbital_vars`
    /// (`N↑` and `N↓` of them); `pair_same` and `pair_opp` are the Jastrow
    /// pair functions `u(r)` for equal and opposite spins (either may be
    /// absent), in the distance variable `r`.
    ///
    /// # Errors
    ///
    /// `E-MB-101` for no orbitals or mismatched variables; `E-MB-103` when an
    /// expression cannot be differentiated or compiled (a symbol other than
    /// its own variables, a function with no numeric kernel).
    pub fn new(
        orbitals_up: &[ExprId],
        orbitals_down: &[ExprId],
        orbital_vars: &[ExprId],
        pair_same: Option<ExprId>,
        pair_opp: Option<ExprId>,
        r: Option<ExprId>,
        pool: &ExprPool,
    ) -> Result<Self, ManyBodyError> {
        if orbitals_up.is_empty() && orbitals_down.is_empty() {
            return Err(ManyBodyError::Orbitals {
                detail: "no orbitals".into(),
            });
        }
        if orbital_vars.is_empty()
            || orbital_vars
                .iter()
                .any(|&v| !pool.with(v, |d| matches!(d, ExprData::Symbol { .. })))
        {
            return Err(ManyBodyError::Orbitals {
                detail: "orbital variables must be symbols".into(),
            });
        }
        Ok(SlaterJastrowEvaluator {
            dim: orbital_vars.len(),
            n_up: orbitals_up.len(),
            n_down: orbitals_down.len(),
            orb_up: compile_orbitals(orbitals_up, orbital_vars, pool)?,
            orb_down: compile_orbitals(orbitals_down, orbital_vars, pool)?,
            pair_same: compile_pair(pair_same, r, pool)?,
            pair_opp: compile_pair(pair_opp, r, pool)?,
        })
    }

    /// Total number of particles `N = N↑ + N↓`.
    pub fn n_particles(&self) -> usize {
        self.n_up + self.n_down
    }

    /// Spatial dimension `D`.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// `(N↑, N↓)`.
    pub fn spins(&self) -> (usize, usize) {
        (self.n_up, self.n_down)
    }

    /// Evaluate at `points` (row-major `B × N × D`).
    ///
    /// # Errors
    ///
    /// `E-MB-104` when `points.len()` is not a multiple of `N·D`.
    pub fn evaluate(&self, points: &[f64]) -> Result<SlaterJastrowValues, ManyBodyError> {
        let nd = self.n_particles() * self.dim;
        if points.len() % nd != 0 {
            return Err(ManyBodyError::Points {
                detail: format!(
                    "{} numbers is not a whole number of points of N·D = {nd}",
                    points.len()
                ),
            });
        }
        let b = points.len() / nd;
        let mut out = SlaterJastrowValues {
            sign: vec![0.0; b],
            log_abs: vec![0.0; b],
            grad_log: vec![0.0; b * nd],
            lap_over_psi: vec![0.0; b],
        };
        self.evaluate_into(
            points,
            &mut out.sign,
            &mut out.log_abs,
            &mut out.grad_log,
            &mut out.lap_over_psi,
        )?;
        Ok(out)
    }

    /// [`Self::evaluate`] into caller-provided buffers (parallel over points
    /// with the `parallel` feature).
    ///
    /// # Errors
    ///
    /// `E-MB-104` when a buffer has the wrong length.
    pub fn evaluate_into(
        &self,
        points: &[f64],
        sign: &mut [f64],
        log_abs: &mut [f64],
        grad_log: &mut [f64],
        lap_over_psi: &mut [f64],
    ) -> Result<(), ManyBodyError> {
        let nd = self.n_particles() * self.dim;
        let b = points.len() / nd;
        if points.len() != b * nd
            || sign.len() != b
            || log_abs.len() != b
            || grad_log.len() != b * nd
            || lap_over_psi.len() != b
        {
            return Err(ManyBodyError::Points {
                detail: format!("buffers do not match {b} points of N·D = {nd}"),
            });
        }
        let nmax = self.n_up.max(self.n_down).max(1);
        let dim = self.dim;
        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            sign.par_iter_mut()
                .zip(log_abs.par_iter_mut())
                .zip(grad_log.par_chunks_mut(nd))
                .zip(lap_over_psi.par_iter_mut())
                .zip(points.par_chunks(nd))
                .with_min_len(16)
                .for_each_init(
                    || Scratch::new(nmax, dim),
                    |sc, ((((sg, la), g), lp), x)| self.point(x, sc, sg, la, g, lp),
                );
        }
        #[cfg(not(feature = "parallel"))]
        {
            let mut sc = Scratch::new(nmax, dim);
            for s in 0..b {
                self.point(
                    &points[s * nd..(s + 1) * nd],
                    &mut sc,
                    &mut sign[s],
                    &mut log_abs[s],
                    &mut grad_log[s * nd..(s + 1) * nd],
                    &mut lap_over_psi[s],
                );
            }
        }
        Ok(())
    }

    /// One block's determinant: writes `∇ log D` into `g` (rows of the
    /// block's particles) and returns `(sign, log|D|, Σ_b Δ_b D/D)`.
    #[allow(clippy::too_many_arguments)]
    fn block(
        &self,
        f: &CompiledVecFn,
        n: usize,
        offset: usize,
        x: &[f64],
        sc: &mut Scratch,
        g: &mut [f64],
        lap_det: &mut [f64],
    ) -> Option<(f64, f64)> {
        let d = self.dim;
        let w = d + 2;
        for b in 0..n {
            let r = &x[(offset + b) * d..(offset + b + 1) * d];
            f.call(r, &mut sc.orb[..n * w]);
            for a in 0..n {
                let base = a * w;
                sc.m[b * n + a] = sc.orb[base];
                for k in 0..d {
                    sc.dphi[(b * n + a) * d + k] = sc.orb[base + 1 + k];
                }
                sc.lphi[b * n + a] = sc.orb[base + 1 + d];
            }
        }
        sc.lu[..n * n].copy_from_slice(&sc.m[..n * n]);
        let (sgn, logabs) = lu_factor(&mut sc.lu[..n * n], &mut sc.piv[..n], n)?;
        lu_inverse(
            &sc.lu[..n * n],
            &sc.piv[..n],
            n,
            &mut sc.inv[..n * n],
            &mut sc.col[..n],
        );
        for b in 0..n {
            let mut lp = 0.0;
            for k in 0..d {
                let mut s = 0.0;
                for a in 0..n {
                    s += sc.inv[a * n + b] * sc.dphi[(b * n + a) * d + k];
                }
                g[(offset + b) * d + k] = s;
            }
            for a in 0..n {
                lp += sc.inv[a * n + b] * sc.lphi[b * n + a];
            }
            lap_det[offset + b] = lp;
        }
        Some((sgn, logabs))
    }

    fn point(
        &self,
        x: &[f64],
        sc: &mut Scratch,
        sign: &mut f64,
        log_abs: &mut f64,
        g: &mut [f64],
        lap: &mut f64,
    ) {
        let n = self.n_particles();
        let d = self.dim;
        let mut lap_det = std::mem::take(&mut sc.lap_det);
        let mut sgn = 1.0;
        let mut logabs = 0.0;
        let blocks = [
            (&self.orb_up, self.n_up, 0usize),
            (&self.orb_down, self.n_down, self.n_up),
        ];
        for (f, nb, off) in blocks {
            let Some(f) = f else { continue };
            match self.block(f, nb, off, x, sc, g, &mut lap_det) {
                Some((s, l)) => {
                    sgn *= s;
                    logabs += l;
                }
                None => {
                    *sign = 0.0;
                    *log_abs = f64::NEG_INFINITY;
                    g.iter_mut().for_each(|v| *v = f64::NAN);
                    *lap = f64::NAN;
                    sc.lap_det = lap_det;
                    return;
                }
            }
        }
        // Jastrow.
        let gu = &mut sc.grad_u[..n * d];
        gu.iter_mut().for_each(|v| *v = 0.0);
        let mut u_total = 0.0;
        let mut lap_u = 0.0;
        if self.pair_same.is_some() || self.pair_opp.is_some() {
            let diff = &mut sc.diff;
            for i in 0..n {
                for j in i + 1..n {
                    let same = (i < self.n_up) == (j < self.n_up);
                    let f = if same {
                        &self.pair_same
                    } else {
                        &self.pair_opp
                    };
                    let Some(f) = f else { continue };
                    let mut r2 = 0.0;
                    for k in 0..d {
                        diff[k] = x[i * d + k] - x[j * d + k];
                        r2 += diff[k] * diff[k];
                    }
                    let r = r2.sqrt();
                    f.call(&[r], &mut sc.pair);
                    let [u, u1, u2] = sc.pair;
                    u_total += u;
                    // Both particles get u″ + (D−1)u′/r.
                    lap_u += 2.0 * (u2 + (d as f64 - 1.0) * u1 / r);
                    for k in 0..d {
                        let c = u1 * diff[k] / r;
                        gu[i * d + k] += c;
                        gu[j * d + k] -= c;
                    }
                }
            }
        }
        let mut total = lap_u;
        for i in 0..n {
            total += lap_det[i];
            for k in 0..d {
                let gd = g[i * d + k];
                let gj = gu[i * d + k];
                total += 2.0 * gd * gj + gj * gj;
                g[i * d + k] = gd + gj;
            }
        }
        *sign = sgn;
        *log_abs = logabs + u_total;
        *lap = total;
        sc.lap_det = lap_det;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lu_inverse_roundtrip() {
        let a = [4.0, 3.0, 2.0, 6.0, 3.0, 1.0, 2.0, 5.0, 7.0];
        let mut lu = a;
        let mut piv = [0usize; 3];
        let (s, l) = lu_factor(&mut lu, &mut piv, 3).unwrap();
        // det = 4(21-5) - 3(42-2) + 2(30-6) = 64 - 120 + 48 = -8
        assert_eq!(s, -1.0);
        assert!((l - 8f64.ln()).abs() < 1e-12);
        let mut inv = [0.0; 9];
        let mut col = [0.0; 3];
        lu_inverse(&lu, &piv, 3, &mut inv, &mut col);
        for i in 0..3 {
            for j in 0..3 {
                let mut s = 0.0;
                for k in 0..3 {
                    s += a[i * 3 + k] * inv[k * 3 + j];
                }
                assert!((s - if i == j { 1.0 } else { 0.0 }).abs() < 1e-12);
            }
        }
    }
}
