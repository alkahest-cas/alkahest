//! Symbolic Slater determinants `det[φ_a(r_b)]`, their exact closed forms,
//! the log-determinant derivative identities, Slater–Jastrow products, and
//! the exact eigenstate check `H(P·e^Q) = E·P·e^Q`.
//!
//! # Conventions
//!
//! `A_{ab} = φ_a(r_b)`: rows are orbitals, columns are particles. Particle `b`
//! appears in column `b` only, so (Jacobi's formula, with the determinant
//! linear in each column)
//!
//! ```text
//! ∂_{b,k} log det A = det(A with column b → ∂_k φ(r_b)) / det A
//!                   = Σ_a (A⁻¹)_{ba} ∂_k φ_a(r_b)  = tr(A⁻¹ ∂_{b,k} A)
//! Δ_b det A / det A  = Σ_a (A⁻¹)_{ba} Δφ_a(r_b)
//! Δ_b log det A      = Δ_b det A / det A − |∇_b log det A|²
//! ```
//!
//! The first form is what the symbolic expressions use (two determinants);
//! the second is what the float64 evaluator ([`super::numeric`]) uses.
//!
//! # Closed forms
//!
//! When every orbital is `φ_a = p_a(r)·g(r)` with polynomial `p_a` and one
//! common factor `g`, `det A = ∏_b g(r_b) · det[p_a(r_b)]` (pull `g(r_b)` out
//! of column `b`). In one dimension with `deg p_a` a permutation of
//! `0, …, N−1` this is the **Vandermonde** identity
//!
//! ```text
//! det[p_a(x_b)] = sgn(π) · ∏_a lc(p_a) · ∏_{i<j} (x_j − x_i)
//! ```
//!
//! (sort the rows by degree — the permutation `π` — then the matrix is a
//! triangular change of basis from the monomials). That covers the free
//! fermions in a harmonic trap (Hermite polynomials × `e^{−x²/2}`). In more
//! dimensions (the 2D oscillator closed shells) `det[p_a(r_b)]` is computed
//! exactly as a polynomial.

use std::collections::HashMap;

use rug::Rational;

use crate::kernel::subs::subs;
use crate::kernel::{ExprData, ExprId, ExprPool};
use crate::matrix::Matrix;
use crate::simplify::engine::simplify;

use super::error::ManyBodyError;
use super::qpoly::{poly_det, rational_expr, QPoly};
use super::symmetry::{
    check_exchange, free_symbols, validate_particles, ClaimStatus, ExchangeReport,
};

/// A Slater determinant `det[φ_a(r_b)]_{a,b = 1..N}` with orbitals given as
/// expressions in the orbital variables.
#[derive(Clone, Debug)]
pub struct SlaterDeterminant {
    /// `φ_1, …, φ_N`, expressions in `orbital_vars`.
    pub orbitals: Vec<ExprId>,
    /// The `D` variables the orbitals are written in.
    pub orbital_vars: Vec<ExprId>,
    /// `N` particles, each a list of `D` coordinate symbols.
    pub particles: Vec<Vec<ExprId>>,
}

/// Which exact identity produced a closed form.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClosedFormKind {
    /// `D = 1`, polynomial parts of degrees `0..N−1`:
    /// `c · ∏_{i<j}(x_j − x_i) · ∏_b g(x_b)`.
    Vandermonde,
    /// Polynomial parts times one common factor:
    /// `det[p_a(r_b)] · ∏_b g(r_b)` with the polynomial determinant expanded.
    PolynomialTimesCommonFactor,
}

/// A determinant in closed form, `value = coefficient · polynomial · prefactor`.
#[derive(Clone, Debug)]
pub struct SlaterClosedForm {
    /// The identity used.
    pub kind: ClosedFormKind,
    /// A rational constant (`sgn π · ∏ lc(p_a)` for Vandermonde, else `1`).
    pub coefficient: ExprId,
    /// `∏_{i<j}(x_j − x_i)` (Vandermonde) or the expanded `det[p_a(r_b)]`.
    pub polynomial: ExprId,
    /// `∏_b g(r_b)` (the integer `1` when there is no common factor).
    pub prefactor: ExprId,
    /// The whole determinant.
    pub value: ExprId,
}

/// The internal factorisation `φ_a = p_a · g`.
pub(crate) struct Factored {
    /// All particle coordinates, flattened `b·D + k`.
    pub vars: Vec<ExprId>,
    /// `det[p_a(r_b)]` over `vars`.
    pub det_poly: QPoly,
    /// The common factor `g` in the orbital variables.
    pub g: ExprId,
    /// The degree sort (Vandermonde case): `Some((sign, ∏ lc))`.
    pub vandermonde: Option<(i32, Rational)>,
}

impl SlaterDeterminant {
    /// Build and validate.
    ///
    /// # Errors
    ///
    /// `E-MB-100` for malformed particles; `E-MB-101` when the number of
    /// orbitals is not `N` or the orbital variables are not `D` distinct
    /// symbols.
    pub fn new(
        orbitals: Vec<ExprId>,
        orbital_vars: Vec<ExprId>,
        particles: Vec<Vec<ExprId>>,
        pool: &ExprPool,
    ) -> Result<Self, ManyBodyError> {
        let d = validate_particles(&particles, pool)?;
        let bad = |s: String| ManyBodyError::Orbitals { detail: s };
        if orbitals.len() != particles.len() {
            return Err(bad(format!(
                "{} orbitals for {} particles",
                orbitals.len(),
                particles.len()
            )));
        }
        if orbital_vars.len() != d {
            return Err(bad(format!(
                "{} orbital variables for particles in dimension {d}",
                orbital_vars.len()
            )));
        }
        let mut seen = std::collections::HashSet::new();
        for &v in &orbital_vars {
            if !pool.with(v, |e| matches!(e, ExprData::Symbol { .. })) || !seen.insert(v) {
                return Err(bad("orbital variables must be distinct symbols".into()));
            }
        }
        Ok(SlaterDeterminant {
            orbitals,
            orbital_vars,
            particles,
        })
    }

    /// Number of particles.
    pub fn n(&self) -> usize {
        self.particles.len()
    }

    /// Spatial dimension.
    pub fn dim(&self) -> usize {
        self.orbital_vars.len()
    }

    fn at_particle(&self, e: ExprId, b: usize, pool: &ExprPool) -> ExprId {
        let map: HashMap<ExprId, ExprId> = self
            .orbital_vars
            .iter()
            .copied()
            .zip(self.particles[b].iter().copied())
            .collect();
        subs(e, &map, pool)
    }

    /// `φ_a(r_b)`.
    pub fn entry(&self, a: usize, b: usize, pool: &ExprPool) -> ExprId {
        self.at_particle(self.orbitals[a], b, pool)
    }

    /// The matrix `A_{ab} = φ_a(r_b)`.
    pub fn matrix(&self, pool: &ExprPool) -> Matrix {
        let n = self.n();
        let rows: Vec<Vec<ExprId>> = (0..n)
            .map(|a| (0..n).map(|b| self.entry(a, b, pool)).collect())
            .collect();
        Matrix::new(rows).expect("square by construction")
    }

    /// Split each orbital into polynomial factors and the rest; `None` when
    /// the rest differs between orbitals or a polynomial part fails to
    /// convert.
    pub(crate) fn factored(&self, pool: &ExprPool) -> Option<Factored> {
        self.factored_with(false, pool)
            .or_else(|| self.factored_with(true, pool))
    }

    fn factored_with(&self, simplified: bool, pool: &ExprPool) -> Option<Factored> {
        let d = self.dim();
        let n = self.n();
        let mut g_common: Option<ExprId> = None;
        let mut polys = Vec::with_capacity(n);
        for &phi in &self.orbitals {
            let phi = if simplified {
                simplify(phi, pool).value
            } else {
                phi
            };
            let factors = match pool.get(phi) {
                ExprData::Mul(a) => a,
                _ => vec![phi],
            };
            let mut p = QPoly::one(d);
            let mut rest = Vec::new();
            for f in factors {
                match QPoly::from_expr(f, &self.orbital_vars, pool) {
                    Some(q) => p = p.mul(&q)?,
                    None => rest.push(f),
                }
            }
            let g = match rest.len() {
                0 => pool.integer(1),
                1 => rest[0],
                _ => pool.mul(rest),
            };
            match g_common {
                None => g_common = Some(g),
                Some(h) if h == g => {}
                Some(_) => return None,
            }
            polys.push(p);
        }
        let g = g_common?;
        let vars: Vec<ExprId> = self.particles.iter().flatten().copied().collect();
        let nv = vars.len();
        let mut m = Vec::with_capacity(n);
        for p in &polys {
            let mut row = Vec::with_capacity(n);
            for b in 0..n {
                let perm: Vec<usize> = (0..d).map(|k| b * d + k).collect();
                row.push(embed(p, &perm, nv));
            }
            m.push(row);
        }
        let vandermonde = if d == 1 {
            let degs: Vec<Option<u32>> = polys.iter().map(|p| p.degree_in(&[0])).collect();
            let mut sorted: Vec<u32> = degs.iter().flatten().copied().collect();
            sorted.sort_unstable();
            if degs.iter().all(|x| x.is_some()) && sorted == (0..n as u32).collect::<Vec<_>>() {
                // Row a has degree degs[a]; π sorts rows by degree.
                let order: Vec<usize> = degs.iter().map(|x| x.unwrap() as usize).collect();
                let sign = permutation_sign(&order);
                let mut lead = Rational::from(1);
                for (p, dg) in polys.iter().zip(&degs) {
                    lead *= p.coeff(&[dg.unwrap()]);
                }
                Some((sign, lead))
            } else {
                None
            }
        } else {
            None
        };
        let det_poly = poly_det(&m, nv)?;
        Some(Factored {
            vars,
            det_poly,
            g,
            vandermonde,
        })
    }

    /// The exact closed form, when the orbitals are polynomials times one
    /// common factor (see the module docs).
    ///
    /// # Errors
    ///
    /// `E-MB-102` when the orbitals do not have that form.
    pub fn closed_form(&self, pool: &ExprPool) -> Result<SlaterClosedForm, ManyBodyError> {
        let f = self.factored(pool).ok_or_else(|| ManyBodyError::NoClosedForm {
            detail: "the orbitals are not polynomials (with rational coefficients) times one common factor".into(),
        })?;
        let n = self.n();
        let prefactor = if pool.with(f.g, |d| matches!(d, ExprData::Integer(k) if k.0 == 1)) {
            pool.integer(1)
        } else {
            pool.mul((0..n).map(|b| self.at_particle(f.g, b, pool)).collect())
        };
        let (kind, coefficient, polynomial) = match &f.vandermonde {
            Some((sign, lead)) => {
                let xs: Vec<ExprId> = self.particles.iter().map(|p| p[0]).collect();
                let mut factors = Vec::new();
                for i in 0..n {
                    for j in i + 1..n {
                        factors
                            .push(pool.add(vec![xs[j], pool.mul(vec![pool.integer(-1), xs[i]])]));
                    }
                }
                let c = Rational::from(lead * *sign);
                let poly = match factors.len() {
                    0 => pool.integer(1),
                    1 => factors[0],
                    _ => pool.mul(factors),
                };
                (ClosedFormKind::Vandermonde, rational_expr(&c, pool), poly)
            }
            None => (
                ClosedFormKind::PolynomialTimesCommonFactor,
                pool.integer(1),
                f.det_poly.to_expr(&f.vars, pool),
            ),
        };
        let value = pool.mul(vec![coefficient, polynomial, prefactor]);
        Ok(SlaterClosedForm {
            kind,
            coefficient,
            polynomial,
            prefactor,
            value,
        })
    }

    /// The determinant as an expression: the closed form when it applies,
    /// otherwise the cofactor expansion of [`Matrix::det`].
    ///
    /// # Errors
    ///
    /// `E-MB-103` if the symbolic determinant fails.
    pub fn expand(&self, pool: &ExprPool) -> Result<ExprId, ManyBodyError> {
        if let Ok(c) = self.closed_form(pool) {
            return Ok(c.value);
        }
        self.matrix(pool)
            .det(pool)
            .map_err(|e| ManyBodyError::Expression {
                detail: format!("determinant: {e}"),
            })
    }

    fn check_index(&self, b: usize, k: Option<usize>) -> Result<(), ManyBodyError> {
        if b >= self.n() || k.is_some_and(|k| k >= self.dim()) {
            return Err(ManyBodyError::Particles {
                detail: format!(
                    "particle {b}{} out of range ({} particles in dimension {})",
                    k.map(|k| format!(", component {k}")).unwrap_or_default(),
                    self.n(),
                    self.dim()
                ),
            });
        }
        Ok(())
    }

    fn diff_var(e: ExprId, v: ExprId, pool: &ExprPool) -> Result<ExprId, ManyBodyError> {
        crate::diff::diff(e, v, pool)
            .map(|d| d.value)
            .map_err(|e| ManyBodyError::Expression {
                detail: format!("differentiation: {e}"),
            })
    }

    /// `det A` with column `b` replaced by `op(φ_a)(r_b)`.
    fn replaced_det(
        &self,
        b: usize,
        col: &[ExprId],
        pool: &ExprPool,
    ) -> Result<ExprId, ManyBodyError> {
        let mut m = self.matrix(pool);
        for (a, &e) in col.iter().enumerate() {
            m.set(a, b, self.at_particle(e, b, pool));
        }
        m.det(pool).map_err(|e| ManyBodyError::Expression {
            detail: format!("determinant: {e}"),
        })
    }

    fn ratio(num: ExprId, den: ExprId, pool: &ExprPool) -> ExprId {
        pool.mul(vec![num, pool.pow(den, pool.integer(-1))])
    }

    /// `∂ log det A / ∂ r_{b,k} = tr(A⁻¹ ∂_{b,k} A)`, exactly.
    ///
    /// For polynomial × common-factor orbitals this is
    /// `∂_{b,k} det P / det P + ∂_k g / g (r_b)`; otherwise the Cramer form
    /// `det(A with column b → ∂_k φ(r_b)) / det A`.
    ///
    /// # Errors
    ///
    /// `E-MB-100` for an index out of range, `E-MB-103` when a derivative or
    /// determinant fails.
    pub fn grad_log(&self, b: usize, k: usize, pool: &ExprPool) -> Result<ExprId, ManyBodyError> {
        self.check_index(b, Some(k))?;
        let v = self.orbital_vars[k];
        if let Some(f) = self.factored(pool) {
            let d = self.dim();
            let num = f.det_poly.diff(b * d + k).to_expr(&f.vars, pool);
            let den = f.det_poly.to_expr(&f.vars, pool);
            let dg = Self::diff_var(f.g, v, pool)?;
            let h = simplify(Self::ratio(dg, f.g, pool), pool).value;
            return Ok(pool.add(vec![
                Self::ratio(num, den, pool),
                self.at_particle(h, b, pool),
            ]));
        }
        let col = self
            .orbitals
            .iter()
            .map(|&phi| Self::diff_var(phi, v, pool))
            .collect::<Result<Vec<_>, _>>()?;
        let num = self.replaced_det(b, &col, pool)?;
        let den = self.expand(pool)?;
        Ok(Self::ratio(num, den, pool))
    }

    /// `Δ_b det A / det A = Σ_a (A⁻¹)_{ba} Δφ_a(r_b)`, exactly.
    ///
    /// # Errors
    ///
    /// As [`Self::grad_log`].
    pub fn laplacian_ratio(&self, b: usize, pool: &ExprPool) -> Result<ExprId, ManyBodyError> {
        self.check_index(b, None)?;
        if let Some(f) = self.factored(pool) {
            let d = self.dim();
            let den = f.det_poly.to_expr(&f.vars, pool);
            let mut terms = Vec::new();
            let mut lap_p = QPoly::zero(f.vars.len());
            for k in 0..d {
                let idx = b * d + k;
                let dp = f.det_poly.diff(idx);
                lap_p.add_assign(&dp.diff(idx));
                let v = self.orbital_vars[k];
                let dg = Self::diff_var(f.g, v, pool)?;
                let h = simplify(Self::ratio(dg, f.g, pool), pool).value;
                // 2 ∂P/P · ∂g/g
                terms.push(pool.mul(vec![
                    pool.integer(2),
                    Self::ratio(dp.to_expr(&f.vars, pool), den, pool),
                    self.at_particle(h, b, pool),
                ]));
            }
            terms.push(Self::ratio(lap_p.to_expr(&f.vars, pool), den, pool));
            // Δg / g
            let mut lap_g = Vec::new();
            for &v in &self.orbital_vars {
                let d1 = Self::diff_var(f.g, v, pool)?;
                lap_g.push(Self::diff_var(d1, v, pool)?);
            }
            let lg = simplify(Self::ratio(pool.add(lap_g), f.g, pool), pool).value;
            terms.push(self.at_particle(lg, b, pool));
            return Ok(pool.add(terms));
        }
        let col = self
            .orbitals
            .iter()
            .map(|&phi| {
                let mut acc = Vec::new();
                for &v in &self.orbital_vars {
                    let d1 = Self::diff_var(phi, v, pool)?;
                    acc.push(Self::diff_var(d1, v, pool)?);
                }
                Ok(pool.add(acc))
            })
            .collect::<Result<Vec<_>, ManyBodyError>>()?;
        let num = self.replaced_det(b, &col, pool)?;
        let den = self.expand(pool)?;
        Ok(Self::ratio(num, den, pool))
    }

    /// The exact eigenstate check for `H = −½ Σ_b Δ_b + V`, through the
    /// closed form `det = det P · ∏ g(r_b)` with `g = e^{q}`, `q` polynomial.
    ///
    /// # Errors
    ///
    /// `E-MB-106` when the orbitals are not polynomials times one common
    /// `exp(polynomial)`, or `V` / `E` are not polynomials.
    pub fn verify_eigenstate(
        &self,
        potential: ExprId,
        energy: ExprId,
        pool: &ExprPool,
    ) -> Result<EigenCheck, ManyBodyError> {
        let not_poly = |s: &str| ManyBodyError::NotPolynomialForm { detail: s.into() };
        let f = self
            .factored(pool)
            .ok_or_else(|| not_poly("the orbitals are not polynomials times one common factor"))?;
        let q_orb = exp_polynomial_exponent(f.g, pool)
            .ok_or_else(|| not_poly("the common factor is not exp(polynomial)"))?;
        let n = self.n();
        let q = pool.add((0..n).map(|b| self.at_particle(q_orb, b, pool)).collect());
        let p = f.det_poly.to_expr(&f.vars, pool);
        let psi = pool.mul(vec![p, pool.func("exp", vec![q])]);
        verify_eigenstate(psi, &f.vars, potential, energy, pool)
    }
}

fn embed(p: &QPoly, perm: &[usize], nv: usize) -> QPoly {
    let mut out = QPoly::zero(nv);
    for (e, c) in &p.terms {
        let mut e2 = vec![0u32; nv];
        for (i, &k) in e.iter().enumerate() {
            e2[perm[i]] = k;
        }
        out.terms.insert(e2, c.clone());
    }
    out
}

fn permutation_sign(order: &[usize]) -> i32 {
    let mut inv = 0usize;
    for i in 0..order.len() {
        for j in i + 1..order.len() {
            if order[i] > order[j] {
                inv += 1;
            }
        }
    }
    if inv % 2 == 0 {
        1
    } else {
        -1
    }
}

/// `q` when `g = exp(q)` (or `g = 1`, `q = 0`, or a product of exps).
fn exp_polynomial_exponent(g: ExprId, pool: &ExprPool) -> Option<ExprId> {
    let factors = match pool.get(g) {
        ExprData::Mul(a) => a,
        ExprData::Integer(k) if k.0 == 1 => return Some(pool.integer(0)),
        _ => vec![g],
    };
    let mut qs = Vec::new();
    for f in factors {
        match pool.get(f) {
            ExprData::Func { name, args } if name == "exp" && args.len() == 1 => qs.push(args[0]),
            _ => return None,
        }
    }
    Some(pool.add(qs))
}

// ---------------------------------------------------------------------------
// The exact eigenstate check
// ---------------------------------------------------------------------------

/// The outcome of [`verify_eigenstate`].
#[derive(Clone, Debug)]
pub struct EigenCheck {
    /// Proved (`Hψ = Eψ` as an identity), refuted (a point where it fails)
    /// — never undecided: the check is a polynomial identity.
    pub status: ClaimStatus,
    /// `(Hψ − Eψ)·e^{−Q}`, a polynomial; `0` when proved.
    pub residual: ExprId,
    /// A rational point (every free symbol) where the residual is non-zero.
    pub witness: Option<Vec<(ExprId, Rational)>>,
    /// The residual's exact value at the witness.
    pub witness_value: Option<Rational>,
}

/// Decide `−½ Σ ∂²ψ/∂c² + V ψ = E ψ` exactly for `ψ = P · exp(Q)`, with `P`
/// a product of polynomial factors, `Q` a sum of the arguments of `exp`
/// factors, and `V`, `E` polynomials — all in `coords` and any parameters
/// (which are carried as polynomial variables, so a proof holds for every
/// parameter value). Dividing by `e^Q > 0`, the claim is the polynomial
/// identity
///
/// ```text
/// −½ (ΔP + 2 ∇P·∇Q + P (ΔQ + |∇Q|²)) + (V − E) P = 0.
/// ```
///
/// # Errors
///
/// `E-MB-106` when `ψ`, `V` or `E` is not of that form.
pub fn verify_eigenstate(
    psi: ExprId,
    coords: &[ExprId],
    potential: ExprId,
    energy: ExprId,
    pool: &ExprPool,
) -> Result<EigenCheck, ManyBodyError> {
    let not_poly = |s: String| ManyBodyError::NotPolynomialForm { detail: s };
    // Variables: coords first, then every other free symbol (parameters).
    let mut vars: Vec<ExprId> = coords.to_vec();
    for e in [psi, potential, energy] {
        for s in free_symbols(e, pool) {
            if !vars.contains(&s) {
                vars.push(s);
            }
        }
    }
    let nv = vars.len();
    let mut p = QPoly::one(nv);
    let mut q = QPoly::zero(nv);
    let factors = match pool.get(psi) {
        ExprData::Mul(a) => a,
        _ => vec![psi],
    };
    let exp_arg = |f: ExprId| -> Option<(ExprId, i64)> {
        match pool.get(f) {
            ExprData::Func { name, args } if name == "exp" && args.len() == 1 => Some((args[0], 1)),
            ExprData::Pow { base, exp } => {
                let k = pool.with(exp, |d| match d {
                    ExprData::Integer(k) => k.0.to_i64(),
                    _ => None,
                })?;
                match pool.get(base) {
                    ExprData::Func { name, args } if name == "exp" && args.len() == 1 => {
                        Some((args[0], k))
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    };
    for f in factors {
        if let Some((arg, k)) = exp_arg(f) {
            let a = QPoly::from_expr(arg, &vars, pool).ok_or_else(|| {
                not_poly(format!(
                    "exponent {} is not a polynomial",
                    pool.display(arg)
                ))
            })?;
            q.add_assign(&a.scale(&Rational::from(k)));
        } else {
            let fp = QPoly::from_expr(f, &vars, pool).ok_or_else(|| {
                not_poly(format!("factor {} is not a polynomial", pool.display(f)))
            })?;
            p = p
                .mul(&fp)
                .ok_or_else(|| not_poly("the polynomial part is too large".into()))?;
        }
    }
    let v = QPoly::from_expr(potential, &vars, pool)
        .ok_or_else(|| not_poly("the potential is not a polynomial".into()))?;
    let e = QPoly::from_expr(energy, &vars, pool)
        .ok_or_else(|| not_poly("the energy is not a polynomial".into()))?;
    let too_big = || not_poly("an intermediate polynomial is too large".into());
    let mut acc = QPoly::zero(nv); // ΔP + 2∇P·∇Q + P(ΔQ + |∇Q|²)
    let mut lap_q_plus = QPoly::zero(nv);
    for i in 0..coords.len() {
        let dp = p.diff(i);
        let dq = q.diff(i);
        acc.add_assign(&dp.diff(i));
        acc.add_assign(&dp.mul(&dq).ok_or_else(too_big)?.scale(&Rational::from(2)));
        lap_q_plus.add_assign(&dq.diff(i));
        lap_q_plus.add_assign(&dq.mul(&dq).ok_or_else(too_big)?);
    }
    acc.add_assign(&p.mul(&lap_q_plus).ok_or_else(too_big)?);
    let mut residual = acc.scale(&Rational::from((-1, 2)));
    residual.add_assign(&v.sub(&e).mul(&p).ok_or_else(too_big)?);
    if residual.is_zero() {
        return Ok(EigenCheck {
            status: ClaimStatus::Proved,
            residual: pool.integer(0),
            witness: None,
            witness_value: None,
        });
    }
    // A non-zero polynomial is non-zero at all but a measure-zero set: try a
    // few rational points until the exact value is non-zero.
    for round in 0..64i64 {
        let point: Vec<Rational> = (0..nv)
            .map(|i| Rational::from((3 + 7 * i as i64 + 11 * round, 5 + round)))
            .collect();
        let val = residual.eval(&point);
        if val != 0 {
            return Ok(EigenCheck {
                status: ClaimStatus::Refuted,
                residual: residual.to_expr(&vars, pool),
                witness: Some(vars.iter().copied().zip(point).collect()),
                witness_value: Some(val),
            });
        }
    }
    // Unreachable for a non-zero polynomial in practice; report honestly.
    Ok(EigenCheck {
        status: ClaimStatus::Refuted,
        residual: residual.to_expr(&vars, pool),
        witness: None,
        witness_value: None,
    })
}

// ---------------------------------------------------------------------------
// Slater–Jastrow
// ---------------------------------------------------------------------------

/// `ψ = det↑ · det↓ · exp(U)`: spin-resolved Slater determinants times a
/// Jastrow factor `J = e^U` in all coordinates. Particles are ordered up
/// first, then down.
#[derive(Clone, Debug)]
pub struct SlaterJastrow {
    /// The spin-up determinant (`None` for `N↑ = 0`).
    pub up: Option<SlaterDeterminant>,
    /// The spin-down determinant (`None` for `N↓ = 0`).
    pub down: Option<SlaterDeterminant>,
    /// The Jastrow exponent `U` (`J = e^U`).
    pub jastrow_exponent: ExprId,
}

impl SlaterJastrow {
    /// All particles, up then down.
    pub fn particles(&self) -> Vec<Vec<ExprId>> {
        let mut out = Vec::new();
        if let Some(u) = &self.up {
            out.extend(u.particles.iter().cloned());
        }
        if let Some(d) = &self.down {
            out.extend(d.particles.iter().cloned());
        }
        out
    }

    /// The spin blocks `[0..N↑)`, `[N↑..N)`.
    pub fn blocks(&self) -> Vec<Vec<usize>> {
        let nu = self.up.as_ref().map_or(0, |s| s.n());
        let nd = self.down.as_ref().map_or(0, |s| s.n());
        let mut b = Vec::new();
        if nu > 0 {
            b.push((0..nu).collect());
        }
        if nd > 0 {
            b.push((nu..nu + nd).collect());
        }
        b
    }

    /// `det↑ · det↓ · exp(U)` (determinants in closed form when available).
    ///
    /// # Errors
    ///
    /// As [`SlaterDeterminant::expand`].
    pub fn expr(&self, pool: &ExprPool) -> Result<ExprId, ManyBodyError> {
        let mut f = Vec::new();
        for s in [&self.up, &self.down].into_iter().flatten() {
            f.push(s.expand(pool)?);
        }
        f.push(pool.func("exp", vec![self.jastrow_exponent]));
        Ok(pool.mul(f))
    }

    /// The spin-resolved exchange check: antisymmetric within each block is
    /// the fermionic requirement.
    ///
    /// # Errors
    ///
    /// As [`check_exchange`].
    pub fn check_exchange(&self, pool: &ExprPool) -> Result<ExchangeReport, ManyBodyError> {
        let psi = self.expr(pool)?;
        let blocks = self.blocks();
        check_exchange(psi, &self.particles(), Some(&blocks), pool)
    }

    /// The exact local energy `E_L = Hψ/ψ` for `H = −½ Σ_i Δ_i + V`, through
    /// the log-determinant identities:
    ///
    /// ```text
    /// Δ_i ψ/ψ = Δ_i D/D + 2 ∇_i log D · ∇_i U + Δ_i U + |∇_i U|²
    /// ```
    ///
    /// with `D` the determinant of particle `i`'s spin.
    ///
    /// # Errors
    ///
    /// As [`SlaterDeterminant::grad_log`].
    pub fn local_energy(
        &self,
        potential: ExprId,
        pool: &ExprPool,
    ) -> Result<ExprId, ManyBodyError> {
        let mut terms = vec![potential];
        let half = pool.rational(-1, 2);
        for s in [&self.up, &self.down].into_iter().flatten() {
            for b in 0..s.n() {
                let mut lap = vec![s.laplacian_ratio(b, pool)?];
                for k in 0..s.dim() {
                    let c = s.particles[b][k];
                    let du = SlaterDeterminant::diff_var(self.jastrow_exponent, c, pool)?;
                    let d2u = SlaterDeterminant::diff_var(du, c, pool)?;
                    let gl = s.grad_log(b, k, pool)?;
                    lap.push(pool.mul(vec![pool.integer(2), gl, du]));
                    lap.push(d2u);
                    lap.push(pool.pow(du, pool.integer(2)));
                }
                terms.push(pool.mul(vec![half, pool.add(lap)]));
            }
        }
        Ok(pool.add(terms))
    }
}
