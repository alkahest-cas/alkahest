//! Rigorous energy bounds for trial wavefunctions (experimental).
//!
//! For a Schrödinger operator `H = −(1/2m) Δ + V` and a trial function `ψ`,
//! the **Rayleigh–Ritz principle** gives
//!
//! ```text
//! E₀ ≤ R[ψ] = ⟨ψ, Hψ⟩ / ⟨ψ, ψ⟩ = ( (1/2m)‖∇ψ‖² + ⟨ψ, Vψ⟩ ) / ‖ψ‖²
//! ```
//!
//! for the lowest eigenvalue `E₀` of every `H`-invariant sector that contains
//! `ψ` (the whole space, the radially symmetric functions, the
//! antisymmetric functions, …). The kinetic term is evaluated in the
//! integrated-by-parts form `(1/2m)‖∇ψ‖²`, which is the quadratic form of
//! `H` and so is valid for any `ψ` in the form domain — including trials
//! with cusps such as `e^{−r}`.
//!
//! Two classical **lower bounds** use the second moment `⟨H²⟩ = ‖Hψ‖²/‖ψ‖²`
//! as well:
//!
//! * **Temple (1928):** if `⟨H⟩ < ε₁ ≤ E₁` where `E₁` is the next point of
//!   the spectrum above `E₀` (in the sector), then
//!   `E₀ ≥ ⟨H⟩ − (⟨H²⟩ − ⟨H⟩²)/(ε₁ − ⟨H⟩)`.
//! * **Weinstein (1934):** with `σ² = ⟨H²⟩ − ⟨H⟩²`, the closed interval
//!   `[⟨H⟩ − σ, ⟨H⟩ + σ]` contains **some** point of the spectrum of `H` (in
//!   the sector). It need not be `E₀`, and the point may lie in the
//!   continuous spectrum.
//!
//! # Tiers
//!
//! Every moment is computed in one of three tiers, and the tier is reported:
//!
//! | Tier | When | Rigour |
//! |---|---|---|
//! | `Exact` | the integrals have closed forms (see below) | exact rationals, or a closed form over `Q(√π, ln q, Li₂(z), π², e^κ, F_k(T))` enclosed in Arb |
//! | `ValidatedQuadrature` | Cartesian `n ≤ 3`, or radial | Taylor-model quadrature with proved error bounds |
//! | `MonteCarlo` | any Cartesian dimension, only on request | **statistical**: a confidence interval, never a bound |
//!
//! The exact families are:
//!
//! * **Cartesian, whole space:** `ψ = Σ_k P_k(x) e^{L_k(x)}` with polynomial
//!   `P_k`, quadratic `L_k` (negative-definite pair sums) and `V` a rational
//!   function such that `V ψ²` and `(Hψ)²` are polynomials times Gaussians —
//!   which covers polynomial potentials and Calogero–Moser `1/(x_i−x_j)²`
//!   terms against Jastrow factors. Moments by Isserlis' recursion.
//!   Coulomb terms `q/√Q(x)` with `Q` a squared distance in `R³` are
//!   integrated by Boys functions `F_k(T)` when the Gaussian of the distance
//!   is isotropic (`⟨H⟩` only; `⟨H²⟩` with Coulomb terms refuses).
//! * **Cartesian, Dirichlet box:** polynomial `ψ` vanishing on the boundary.
//! * **Radial** (`ψ(r)` in `d` dimensions): `ψ = Σ P_k(r) e^{−a_k r − c_k r²}`
//!   with, per product pair, either a Slater (`c = 0`) or a Gaussian
//!   (`a = 0`) exponent, and `V` a Laurent polynomial in `r` (Coulomb,
//!   harmonic, …).
//! * **Hylleraas** (two particles in 3-D, `L = 0`): `ψ(r₁, r₂, r₁₂) =
//!   Σ P_k e^{−a_k r₁ − b_k r₂}` with `V` a Laurent polynomial in
//!   `r₁, r₂, r₁₂`. `⟨H⟩` and `⟨H²⟩` are exact for any exponents (unequal
//!   exponents bring logarithms and dilogarithms of rationals).
//!
//! The validated-quadrature tier on the whole space integrates the trial
//! `ψ·χ_L` with the polynomial cutoff `χ_L(x) = Π_i (1 − (x_i/L)^{2p})²`.
//! `ψ·χ_L` is itself a legitimate trial (it lies in `H¹` and, since `χ_L` and
//! `∇χ_L` vanish on `|x_i| = L`, in the operator domain), so the bound is
//! rigorous with **no tail estimate at all**; the price is a slightly
//! different trial, which is reported.
//!
//! # Soundness
//!
//! A rigorous tier only ever returns outer enclosures, and refuses (with an
//! `E-MB-2xx` or `E-VALIDATED-*` code) when an integral cannot be closed or
//! enclosed. The Monte Carlo tier is labelled non-rigorous in every result
//! it produces, and the `Auto` tier never falls back to it.

#![allow(clippy::neg_cmp_op_on_partial_ord)]

mod closed;
mod e1;
mod exact_cart;
mod exact_hylleraas;
mod exact_radial;
mod monte_carlo;
mod poly;
mod quadrature;
#[cfg(test)]
mod tests;

use crate::ball::ArbBall;
use crate::errors::AlkahestError;
use crate::kernel::{ExprId, ExprPool};
use crate::validated::{lb, ub, ValidatedError};
use closed::Closed;
use rug::float::Round;
use rug::Rational;
use std::fmt;
use std::time::Instant;

// ---------------------------------------------------------------------------
// Problem description
// ---------------------------------------------------------------------------

/// Coordinates the trial function and the potential are written in.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Coordinates {
    /// `ψ(x₁, …, x_n)` on `Rⁿ` (or a box); `Δ = Σ ∂²/∂x_i²`.
    Cartesian,
    /// A radial function `ψ(r)` on `R^dim`, measure `r^{dim−1} dr`.
    /// The bound concerns the radially symmetric (`l = 0`) sector.
    Radial {
        /// Spatial dimension `d ≥ 1`.
        dim: u32,
    },
    /// Two particles in 3-D, `ψ(r₁, r₂, r₁₂)` (an `L = 0` state), variables
    /// given in the order `[r₁, r₂, r₁₂]`; measure `8π² r₁ r₂ r₁₂`.
    Hylleraas,
}

/// Where `H` acts.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum SpatialDomain {
    /// All of space.
    Whole,
    /// A box with Dirichlet conditions; one `(lo, hi)` per coordinate. For
    /// radial coordinates a single `(0, R)`, i.e. the ball of radius `R`.
    DirichletBox(Vec<(f64, f64)>),
}

/// A trial function and Hamiltonian `H = −(1/2m) Δ + V`.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct TrialProblem {
    /// The trial function `ψ` (real-valued).
    pub psi: ExprId,
    /// The coordinates `ψ` and `V` are written in.
    pub vars: Vec<ExprId>,
    /// The potential `V`.
    pub potential: ExprId,
    /// The mass `m` in the kinetic term `−(1/2m) Δ` (default `1`).
    pub mass: Rational,
    /// Coordinate system (default Cartesian).
    pub coords: Coordinates,
    /// Domain and boundary condition (default the whole space).
    pub domain: SpatialDomain,
}

impl TrialProblem {
    /// A Cartesian problem on the whole space with unit mass.
    pub fn new(psi: ExprId, vars: Vec<ExprId>, potential: ExprId) -> Self {
        TrialProblem {
            psi,
            vars,
            potential,
            mass: Rational::from(1),
            coords: Coordinates::Cartesian,
            domain: SpatialDomain::Whole,
        }
    }
}

/// Which tier to use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum TierRequest {
    /// Exact if possible, else validated quadrature if eligible, else refuse.
    /// Never Monte Carlo.
    Auto,
    /// Closed form only.
    Exact,
    /// Validated quadrature only.
    Quadrature,
    /// Statistical Monte Carlo (non-rigorous).
    MonteCarlo,
}

/// The tier that produced a result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Tier {
    /// Closed-form integrals.
    Exact,
    /// Taylor-model quadrature with rigorous error bounds.
    ValidatedQuadrature,
    /// Metropolis sampling; a confidence interval, not a bound.
    MonteCarlo,
}

impl Tier {
    /// `"exact"`, `"validated_quadrature"` or `"monte_carlo"`.
    pub fn name(&self) -> &'static str {
        match self {
            Tier::Exact => "exact",
            Tier::ValidatedQuadrature => "validated_quadrature",
            Tier::MonteCarlo => "monte_carlo",
        }
    }

    /// Whether results from this tier are mathematically rigorous.
    pub fn is_rigorous(&self) -> bool {
        !matches!(self, Tier::MonteCarlo)
    }
}

/// Knobs for [`energy_moments`] and the bound functions.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct EnergyOptions {
    /// Tier selection.
    pub tier: TierRequest,
    /// Arb working precision in bits.
    pub prec: u32,
    /// Compute `⟨H²⟩` as well (needed by Temple and Weinstein).
    pub want_h2: bool,
    /// Taylor order for the quadrature tier.
    pub quad_order: usize,
    /// Target relative width of each integral in the quadrature tier.
    pub quad_tol: f64,
    /// Work budget (boxes / subdivisions per integral) for quadrature.
    pub quad_max_boxes: usize,
    /// Cutoff half-width `L` for whole-space quadrature (auto when `None`).
    pub cutoff_radius: Option<f64>,
    /// Exponent `p` of the cutoff `Π (1 − (x/L)^{2p})²`.
    pub cutoff_power: u32,
    /// Monte Carlo samples after burn-in.
    pub mc_samples: usize,
    /// Monte Carlo burn-in steps (also used to tune the step size).
    pub mc_burn_in: usize,
    /// Monte Carlo RNG seed.
    pub mc_seed: u64,
    /// Initial Metropolis step (auto when `None`).
    pub mc_step: Option<f64>,
    /// Number of batches for the batch-means error estimate.
    pub mc_batches: usize,
    /// Two-sided confidence level of the Monte Carlo interval.
    pub mc_confidence: f64,
}

impl Default for EnergyOptions {
    fn default() -> Self {
        EnergyOptions {
            tier: TierRequest::Auto,
            prec: 256,
            want_h2: true,
            quad_order: 8,
            quad_tol: 1e-7,
            quad_max_boxes: 4000,
            cutoff_radius: None,
            cutoff_power: 4,
            mc_samples: 200_000,
            mc_burn_in: 20_000,
            mc_seed: 0x5eed,
            mc_step: None,
            mc_batches: 50,
            mc_confidence: 0.95,
        }
    }
}

// ---------------------------------------------------------------------------
// Results
// ---------------------------------------------------------------------------

/// `⟨H⟩` and `⟨H²⟩` for a trial, with provenance.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct EnergyMoments {
    /// The tier that produced these numbers.
    pub tier: Tier,
    /// `‖ψ‖²` (up to a positive constant common to all integrals).
    pub norm: ArbBall,
    /// Enclosure of `⟨H⟩ = R[ψ]` (a confidence interval for Monte Carlo).
    pub h_mean: ArbBall,
    /// Enclosure of `⟨H²⟩ = ‖Hψ‖²/‖ψ‖²`, when requested.
    pub h2_mean: Option<ArbBall>,
    /// `⟨H⟩` as an exact rational, when it is one.
    pub exact_h_mean: Option<Rational>,
    /// `⟨H²⟩` as an exact rational, when it is one.
    pub exact_h2_mean: Option<Rational>,
    /// The closed forms of the integrals (exact tier).
    pub closed_form: Option<String>,
    /// Hypotheses the result depends on.
    pub assumptions: Vec<String>,
    /// Derivation log.
    pub log: Vec<String>,
    /// Confidence level of the intervals (Monte Carlo only).
    pub confidence: Option<f64>,
    /// The quadrature work budget ran out (the enclosure is still sound).
    pub budget_exhausted: bool,
    /// Wall-clock seconds spent.
    pub elapsed_secs: f64,
}

impl EnergyMoments {
    /// Whether the moments are mathematically rigorous.
    pub fn rigorous(&self) -> bool {
        self.tier.is_rigorous()
    }

    /// Enclosure of `σ² = ⟨H²⟩ − ⟨H⟩²`, clamped below at `0`.
    pub fn variance(&self) -> Option<ArbBall> {
        let prec = self.h_mean.prec;
        if let (Some(h), Some(h2)) = (&self.exact_h_mean, &self.exact_h2_mean) {
            let v = h2 - Rational::from(h * h);
            return Some(ArbBall::from_rational(&v, prec));
        }
        let h2 = self.h2_mean.as_ref()?;
        let v = h2.clone() - self.h_mean.clone() * self.h_mean.clone();
        Some(clamp_nonneg(&v))
    }
}

/// A rigorous lower bound `ε₁ ≤ E₁` on the first excited level.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct E1Bound {
    /// Enclosure of the bound value; its lower endpoint is used.
    pub value: ArbBall,
    /// The value as an exact rational, when it is one.
    pub exact: Option<Rational>,
    /// Where the bound came from.
    pub source: String,
}

impl E1Bound {
    /// A user-supplied exact bound.
    pub fn supplied(q: Rational, prec: u32) -> Self {
        E1Bound {
            value: ArbBall::from_rational(&q, prec),
            exact: Some(q),
            source: "supplied by the caller (assumed: ε₁ ≤ E₁, the next spectral point above E₀ in the sector of ψ)".into(),
        }
    }
}

/// Which bound an [`EnergyBound`] states.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum BoundKind {
    /// `E₀ ≤ upper` (Rayleigh–Ritz).
    RayleighUpper,
    /// `lower ≤ E₀ ≤ upper` (Temple below, Rayleigh above).
    Temple,
    /// Some spectral point lies in `[lower, upper]` (Weinstein).
    Weinstein,
}

impl BoundKind {
    /// `"rayleigh_upper"`, `"temple"` or `"weinstein"`.
    pub fn name(&self) -> &'static str {
        match self {
            BoundKind::RayleighUpper => "rayleigh_upper",
            BoundKind::Temple => "temple",
            BoundKind::Weinstein => "weinstein",
        }
    }
}

/// A certified (or, for Monte Carlo, statistical) energy bound.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct EnergyBound {
    /// Which statement this is.
    pub kind: BoundKind,
    /// Lower end (`-inf` for a pure upper bound), rounded down.
    pub lower: f64,
    /// Upper end, rounded up.
    pub upper: f64,
    /// Exact lower end, when exact.
    pub exact_lower: Option<Rational>,
    /// Exact upper end, when exact.
    pub exact_upper: Option<Rational>,
    /// The tier of the underlying moments.
    pub tier: Tier,
    /// `false` for Monte Carlo.
    pub rigorous: bool,
    /// The statement, in words.
    pub statement: String,
    /// The excited-state bound used (Temple).
    pub e1: Option<E1Bound>,
    /// The moments the bound was computed from.
    pub moments: EnergyMoments,
    /// Hypotheses.
    pub assumptions: Vec<String>,
    /// Derivation log.
    pub log: Vec<String>,
}

impl EnergyBound {
    /// `upper − lower`.
    pub fn width(&self) -> f64 {
        self.upper - self.lower
    }
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Refusals of the energy-bound engine (`E-MB-200…249`).
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum EnergyBoundError {
    /// `E-MB-200`: the exact tier was requested but an integral has no closed
    /// form in the supported families.
    NotInFamily {
        /// What fell outside.
        what: String,
    },
    /// `E-MB-201`: malformed problem (coordinates, domain, mass, options).
    InvalidProblem {
        /// What is wrong.
        what: String,
    },
    /// `E-MB-202`: a defining integral diverges (the trial is not
    /// normalisable or not in the form domain).
    Divergent {
        /// Which integral.
        what: String,
    },
    /// `E-MB-203`: the trial violates the stated boundary condition.
    BoundaryCondition {
        /// Where.
        what: String,
    },
    /// `E-MB-204`: `ψ` is not in the operator domain, so `⟨H²⟩` (and with it
    /// Temple and Weinstein) is undefined or not computable pointwise.
    NotInOperatorDomain {
        /// Why.
        what: String,
    },
    /// `E-MB-205`: Temple's hypothesis `⟨H⟩ < ε₁` fails, or no `ε₁` is
    /// available.
    TempleNotApplicable {
        /// Why.
        what: String,
    },
    /// `E-MB-206`: Monte Carlo sampling failed.
    MonteCarlo {
        /// Why.
        what: String,
    },
    /// `E-MB-207`: `Auto` found no rigorous tier for this problem.
    NoRigorousTier {
        /// Why each tier was rejected.
        what: String,
    },
    /// A validated-numerics refusal from the quadrature tier
    /// (`E-VALIDATED-*`).
    Validated(ValidatedError),
}

impl fmt::Display for EnergyBoundError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EnergyBoundError::NotInFamily { what } => {
                write!(f, "no closed form in the exact tier: {what}")
            }
            EnergyBoundError::InvalidProblem { what } => write!(f, "invalid problem: {what}"),
            EnergyBoundError::Divergent { what } => write!(f, "divergent integral: {what}"),
            EnergyBoundError::BoundaryCondition { what } => {
                write!(f, "boundary condition violated: {what}")
            }
            EnergyBoundError::NotInOperatorDomain { what } => {
                write!(f, "trial is not in the operator domain: {what}")
            }
            EnergyBoundError::TempleNotApplicable { what } => {
                write!(f, "Temple's bound does not apply: {what}")
            }
            EnergyBoundError::MonteCarlo { what } => write!(f, "Monte Carlo failed: {what}"),
            EnergyBoundError::NoRigorousTier { what } => {
                write!(f, "no rigorous tier applies: {what}")
            }
            EnergyBoundError::Validated(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for EnergyBoundError {}

impl AlkahestError for EnergyBoundError {
    fn code(&self) -> &'static str {
        match self {
            EnergyBoundError::NotInFamily { .. } => "E-MB-200",
            EnergyBoundError::InvalidProblem { .. } => "E-MB-201",
            EnergyBoundError::Divergent { .. } => "E-MB-202",
            EnergyBoundError::BoundaryCondition { .. } => "E-MB-203",
            EnergyBoundError::NotInOperatorDomain { .. } => "E-MB-204",
            EnergyBoundError::TempleNotApplicable { .. } => "E-MB-205",
            EnergyBoundError::MonteCarlo { .. } => "E-MB-206",
            EnergyBoundError::NoRigorousTier { .. } => "E-MB-207",
            EnergyBoundError::Validated(e) => e.code(),
        }
    }

    fn remediation(&self) -> Option<&'static str> {
        match self {
            EnergyBoundError::NotInFamily { .. } => Some(
                "use tier='auto' or 'quadrature' (Cartesian n <= 3 or radial), or rewrite the trial as polynomial x exp(quadratic) (Cartesian), P(r) exp(-a r) or P(r) exp(-c r^2) (radial), P(r1, r2, r12) exp(-a r1 - b r2) (Hylleraas)",
            ),
            EnergyBoundError::InvalidProblem { .. } => Some(
                "give one variable per coordinate (radial: [r]; hylleraas: [r1, r2, r12]), a positive mass, and one (lo, hi) interval per coordinate for a Dirichlet box",
            ),
            EnergyBoundError::Divergent { .. } => Some(
                "the trial must be square-integrable with finite kinetic and potential energy; check the decay of the exponent and the strength of singular terms",
            ),
            EnergyBoundError::BoundaryCondition { .. } => Some(
                "multiply the trial by a factor that vanishes on the boundary, e.g. (x - lo)(hi - x), or use the whole-space domain",
            ),
            EnergyBoundError::NotInOperatorDomain { .. } => Some(
                "use a smoother trial (in 1-D radial coordinates psi'(0) must vanish; in 2-D the 1/r term of the Laplacian is not square-integrable), or use the Rayleigh upper bound alone",
            ),
            EnergyBoundError::TempleNotApplicable { .. } => Some(
                "supply e1_lower, a proved lower bound on the first excited level that lies strictly above the trial's <H>, or improve the trial",
            ),
            EnergyBoundError::MonteCarlo { .. } => Some(
                "start from a region where psi is non-zero and finite, or raise the number of samples",
            ),
            EnergyBoundError::NoRigorousTier { .. } => Some(
                "request tier='monte_carlo' explicitly for a statistical estimate, or reduce the dimension / use a closed-form ansatz",
            ),
            EnergyBoundError::Validated(e) => e.remediation(),
        }
    }
}

impl From<ValidatedError> for EnergyBoundError {
    fn from(e: ValidatedError) -> Self {
        EnergyBoundError::Validated(e)
    }
}

type Result<T> = std::result::Result<T, EnergyBoundError>;

// ---------------------------------------------------------------------------
// Internal plumbing shared by the tiers
// ---------------------------------------------------------------------------

/// The four defining integrals in closed form (common positive factors such
/// as `π^{n/2}` or `8π²` dropped from all of them).
pub(crate) struct ExactParts {
    pub norm: Closed,
    pub kin: Closed,
    pub pot: Closed,
    pub h2: Option<Closed>,
    pub log: Vec<String>,
    pub assumptions: Vec<String>,
}

/// The four defining integrals as enclosures.
pub(crate) struct QuadParts {
    pub norm: ArbBall,
    pub kin: ArbBall,
    pub pot: ArbBall,
    pub h2: Option<ArbBall>,
    pub log: Vec<String>,
    pub assumptions: Vec<String>,
    pub budget_exhausted: bool,
}

pub(crate) fn lo_f64(b: &ArbBall) -> f64 {
    lb(b).to_f64_round(Round::Down)
}

pub(crate) fn hi_f64(b: &ArbBall) -> f64 {
    ub(b).to_f64_round(Round::Up)
}

/// Directed rounding of an exact rational to `f64`, else the fallback.
fn exact_or(q: &Option<Rational>, round: Round, f: impl FnOnce() -> f64) -> f64 {
    match q {
        Some(q) => rug::Float::with_val_round(53, q, round)
            .0
            .to_f64_round(round),
        None => f(),
    }
}

fn clamp_nonneg(b: &ArbBall) -> ArbBall {
    let prec = b.prec;
    let lo = lb(b);
    let hi = ub(b);
    if hi < 0 {
        return ArbBall::from_f64(0.0, prec);
    }
    if lo < 0 {
        let z = rug::Float::with_val(prec, 0);
        return crate::validated::from_bounds(&z, &hi, prec);
    }
    b.clone()
}

fn kinetic_prefactor(mass: &Rational) -> Rational {
    // 1/(2m)
    (mass.clone() * 2u32).recip()
}

fn validate(problem: &TrialProblem, opts: &EnergyOptions) -> Result<()> {
    let bad = |what: &str| {
        Err(EnergyBoundError::InvalidProblem {
            what: what.to_string(),
        })
    };
    if problem.vars.is_empty() {
        return bad("at least one coordinate is required");
    }
    if problem.mass <= 0 {
        return bad("the mass must be positive");
    }
    if !(16..=4096).contains(&opts.prec) {
        return bad("prec must be in 16..=4096");
    }
    for (i, a) in problem.vars.iter().enumerate() {
        if problem.vars[..i].contains(a) {
            return bad("the coordinates must be distinct symbols");
        }
    }
    match &problem.coords {
        Coordinates::Cartesian => {}
        Coordinates::Radial { dim } => {
            if problem.vars.len() != 1 {
                return bad("radial coordinates take exactly one variable [r]");
            }
            if *dim == 0 {
                return bad("the radial dimension must be at least 1");
            }
        }
        Coordinates::Hylleraas => {
            if problem.vars.len() != 3 {
                return bad("Hylleraas coordinates take exactly three variables [r1, r2, r12]");
            }
            if problem.domain != SpatialDomain::Whole {
                return bad("Hylleraas coordinates support the whole-space domain only");
            }
        }
    }
    if let SpatialDomain::DirichletBox(b) = &problem.domain {
        if b.len() != problem.vars.len() {
            return bad("a Dirichlet box needs one (lo, hi) interval per coordinate");
        }
        for (lo, hi) in b {
            if !(lo.is_finite() && hi.is_finite() && lo < hi) {
                return bad("each box interval must be finite with lo < hi");
            }
        }
        if let Coordinates::Radial { .. } = problem.coords {
            if b[0].0 != 0.0 {
                return bad("a radial Dirichlet domain is the ball [0, R]: lo must be 0");
            }
        }
    }
    Ok(())
}

fn base_assumptions(problem: &TrialProblem, pool: &ExprPool) -> Vec<String> {
    let mut a = Vec::new();
    let coords = match &problem.coords {
        Coordinates::Cartesian => format!("Cartesian coordinates on R^{}", problem.vars.len()),
        Coordinates::Radial { dim } => format!(
            "radial trial psi(r) on R^{dim} (l = 0 sector), measure r^{} dr",
            dim - 1
        ),
        Coordinates::Hylleraas => {
            "two particles in R^3, L = 0 trial psi(r1, r2, r12), measure 8 pi^2 r1 r2 r12".into()
        }
    };
    a.push(coords);
    let dom = match &problem.domain {
        SpatialDomain::Whole => "domain: the whole space".to_string(),
        SpatialDomain::DirichletBox(b) => {
            format!("domain: the box {b:?} with Dirichlet boundary conditions")
        }
    };
    a.push(dom);
    a.push(format!(
        "H = -(1/(2*{})) Laplacian + V with V = {}; the bounds refer to the spectrum of its self-adjoint (Friedrichs) realisation",
        problem.mass,
        pool.display(problem.potential)
    ));
    a.push("E0 denotes the bottom of the spectrum of H restricted to any H-invariant symmetry sector containing psi (for these coordinates the unrestricted ground state lies in the sector of psi when V is symmetric; for an antisymmetric psi it is the fermionic ground state)".into());
    a
}

fn exact_parts(
    pool: &ExprPool,
    problem: &TrialProblem,
    opts: &EnergyOptions,
) -> Result<ExactParts> {
    let kp = kinetic_prefactor(&problem.mass);
    match (&problem.coords, &problem.domain) {
        (Coordinates::Cartesian, SpatialDomain::Whole) => exact_cart::whole_space(
            pool,
            problem.psi,
            &problem.vars,
            problem.potential,
            &kp,
            opts.want_h2,
        ),
        (Coordinates::Cartesian, SpatialDomain::DirichletBox(b)) => exact_cart::dirichlet_box(
            pool,
            problem.psi,
            &problem.vars,
            problem.potential,
            &kp,
            b,
            opts.want_h2,
        ),
        (Coordinates::Radial { dim }, SpatialDomain::Whole) => exact_radial::radial(
            pool,
            problem.psi,
            problem.vars[0],
            problem.potential,
            &kp,
            *dim,
            opts.want_h2,
        ),
        (Coordinates::Radial { .. }, SpatialDomain::DirichletBox(_)) => {
            Err(EnergyBoundError::NotInFamily {
                what: "radial trials on a ball have no exact tier; use the quadrature tier".into(),
            })
        }
        (Coordinates::Hylleraas, _) => exact_hylleraas::hylleraas(
            pool,
            problem.psi,
            &problem.vars,
            problem.potential,
            &kp,
            opts.want_h2,
        ),
    }
}

fn moments_from_exact(parts: ExactParts, prec: u32, base: Vec<String>) -> Result<EnergyMoments> {
    let ExactParts {
        norm,
        kin,
        pot,
        h2,
        mut log,
        assumptions,
    } = parts;
    let nb = norm
        .eval(prec)
        .ok_or_else(|| EnergyBoundError::InvalidProblem {
            what: "could not evaluate the norm".into(),
        })?;
    if !(lo_f64(&nb) > 0.0) {
        return Err(EnergyBoundError::InvalidProblem {
            what: "the trial function is identically zero (norm 0)".into(),
        });
    }
    let hn = kin.add(&pot);
    let mut cf = format!(
        "N = {}; T = {}; V = {}",
        norm.display(),
        kin.display(),
        pot.display()
    );
    let exact_h = hn.exact_ratio(&norm);
    let h_mean = match &exact_h {
        Some(q) => ArbBall::from_rational(q, prec),
        None => hn.eval(prec).and_then(|v| v / nb.clone()).ok_or_else(|| {
            EnergyBoundError::InvalidProblem {
                what: "could not evaluate <psi,H psi>".into(),
            }
        })?,
    };
    match &exact_h {
        Some(q) => log.push(format!("<H> = (T + V)/N = {q} exactly")),
        None => log.push(format!(
            "<H> = (T + V)/N, closed form over Q(sqrt(pi), ln 2, pi^2, e^k) enclosed in Arb at {prec} bits"
        )),
    }
    let (h2_mean, exact_h2) = match &h2 {
        Some(h2n) => {
            let _ = write_cf(&mut cf, h2n);
            let e = h2n.exact_ratio(&norm);
            let b = match &e {
                Some(q) => ArbBall::from_rational(q, prec),
                None => h2n.eval(prec).and_then(|v| v / nb.clone()).ok_or_else(|| {
                    EnergyBoundError::InvalidProblem {
                        what: "could not evaluate ||H psi||^2".into(),
                    }
                })?,
            };
            if let Some(q) = &e {
                log.push(format!("<H^2> = ||H psi||^2 / N = {q} exactly"));
            }
            (Some(b), e)
        }
        None => (None, None),
    };
    let mut all = base;
    all.extend(assumptions);
    Ok(EnergyMoments {
        tier: Tier::Exact,
        norm: nb,
        h_mean,
        h2_mean,
        exact_h_mean: exact_h,
        exact_h2_mean: exact_h2,
        closed_form: Some(cf),
        assumptions: all,
        log,
        confidence: None,
        budget_exhausted: false,
        elapsed_secs: 0.0,
    })
}

fn write_cf(cf: &mut String, h2n: &Closed) -> fmt::Result {
    use std::fmt::Write as _;
    write!(cf, "; ||H psi||^2 = {}", h2n.display())
}

fn moments_from_quad(parts: QuadParts, base: Vec<String>) -> Result<EnergyMoments> {
    let QuadParts {
        norm,
        kin,
        pot,
        h2,
        log,
        assumptions,
        budget_exhausted,
    } = parts;
    if !(lo_f64(&norm) > 0.0) {
        return Err(EnergyBoundError::InvalidProblem {
            what: "the norm enclosure is not bounded away from zero (trial identically zero, or the cutoff box misses it)".into(),
        });
    }
    let div_err = || EnergyBoundError::InvalidProblem {
        what: "division by the norm enclosure failed".into(),
    };
    let h_mean = ((kin + pot) / norm.clone()).ok_or_else(div_err)?;
    let h2_mean = match h2 {
        Some(h) => Some((h / norm.clone()).ok_or_else(div_err)?),
        None => None,
    };
    let mut all = base;
    all.extend(assumptions);
    Ok(EnergyMoments {
        tier: Tier::ValidatedQuadrature,
        norm,
        h_mean,
        h2_mean,
        exact_h_mean: None,
        exact_h2_mean: None,
        closed_form: None,
        assumptions: all,
        log,
        confidence: None,
        budget_exhausted,
        elapsed_secs: 0.0,
    })
}

fn quadrature_eligible(problem: &TrialProblem) -> std::result::Result<(), String> {
    match problem.coords {
        Coordinates::Cartesian if problem.vars.len() <= 3 => Ok(()),
        Coordinates::Cartesian => Err(format!(
            "validated quadrature is limited to n <= 3 Cartesian coordinates (got n = {})",
            problem.vars.len()
        )),
        Coordinates::Radial { .. } => Ok(()),
        Coordinates::Hylleraas => {
            Err("validated quadrature does not cover Hylleraas coordinates".into())
        }
    }
}

// ---------------------------------------------------------------------------
// Public entry points
// ---------------------------------------------------------------------------

/// `⟨H⟩` (and `⟨H²⟩` when `opts.want_h2`) for the trial, in the requested
/// tier.
pub fn energy_moments(
    pool: &ExprPool,
    problem: &TrialProblem,
    opts: &EnergyOptions,
) -> Result<EnergyMoments> {
    validate(problem, opts)?;
    let t0 = Instant::now();
    let base = base_assumptions(problem, pool);
    let mut m = match opts.tier {
        TierRequest::Exact => {
            moments_from_exact(exact_parts(pool, problem, opts)?, opts.prec, base)?
        }
        TierRequest::Quadrature => {
            quadrature_eligible(problem)
                .map_err(|what| EnergyBoundError::InvalidProblem { what })?;
            moments_from_quad(quadrature::quadrature(pool, problem, opts)?, base)?
        }
        TierRequest::MonteCarlo => {
            let mut m = monte_carlo::monte_carlo(pool, problem, opts)?;
            let mut all = base;
            all.append(&mut m.assumptions);
            m.assumptions = all;
            m
        }
        TierRequest::Auto => match exact_parts(pool, problem, opts) {
            Ok(parts) => moments_from_exact(parts, opts.prec, base)?,
            Err(EnergyBoundError::NotInFamily { what }) => match quadrature_eligible(problem) {
                Ok(()) => {
                    let mut m =
                        moments_from_quad(quadrature::quadrature(pool, problem, opts)?, base)?;
                    m.log.insert(
                        0,
                        format!("exact tier not applicable ({what}); used validated quadrature"),
                    );
                    m
                }
                Err(q) => {
                    return Err(EnergyBoundError::NoRigorousTier {
                        what: format!("exact: {what}; quadrature: {q}"),
                    })
                }
            },
            Err(e) => return Err(e),
        },
    };
    m.elapsed_secs = t0.elapsed().as_secs_f64();
    Ok(m)
}

/// The Rayleigh–Ritz upper bound `E₀ ≤ R[ψ]`.
pub fn rayleigh_bound(
    pool: &ExprPool,
    problem: &TrialProblem,
    opts: &EnergyOptions,
) -> Result<EnergyBound> {
    let mut o = opts.clone();
    o.want_h2 = false;
    let m = energy_moments(pool, problem, &o)?;
    Ok(upper_from_moments(m))
}

fn upper_from_moments(m: EnergyMoments) -> EnergyBound {
    let upper = exact_or(&m.exact_h_mean, Round::Up, || hi_f64(&m.h_mean));
    let lower_q = exact_or(&m.exact_h_mean, Round::Down, || lo_f64(&m.h_mean));
    let rigorous = m.rigorous();
    let statement = if rigorous {
        format!(
            "E0 <= {upper:.17e}: the Rayleigh quotient of the trial lies in [{lower_q:.17e}, {upper:.17e}] ({} tier)",
            m.tier.name()
        )
    } else {
        format!(
            "STATISTICAL, NOT A BOUND: Monte Carlo estimate of the Rayleigh quotient, {:.0}% confidence interval [{lower_q:.17e}, {upper:.17e}]",
            100.0 * m.confidence.unwrap_or(0.95)
        )
    };
    let mut log = m.log.clone();
    log.push(statement.clone());
    EnergyBound {
        kind: BoundKind::RayleighUpper,
        lower: f64::NEG_INFINITY,
        upper,
        exact_lower: None,
        exact_upper: m.exact_h_mean.clone(),
        tier: m.tier,
        rigorous,
        statement,
        e1: None,
        assumptions: m.assumptions.clone(),
        log,
        moments: m,
    }
}

/// Temple's lower bound, together with the Rayleigh upper bound:
/// `⟨H⟩ − σ²/(ε₁ − ⟨H⟩) ≤ E₀ ≤ ⟨H⟩`.
///
/// `e1` is a proved lower bound `ε₁ ≤ E₁`. When `None`, one is derived by
/// [`derive_e1_lower`] if possible; otherwise the call refuses with
/// `E-MB-205`.
pub fn temple_bound(
    pool: &ExprPool,
    problem: &TrialProblem,
    e1: Option<E1Bound>,
    opts: &EnergyOptions,
) -> Result<EnergyBound> {
    let e1 = match e1 {
        Some(e) => e,
        None => derive_e1_lower(pool, problem, opts.prec).ok_or_else(|| {
            EnergyBoundError::TempleNotApplicable {
                what: "no lower bound on the first excited level was supplied and none could be derived (derivations cover exactly harmonic Cartesian potentials, and radial / Hylleraas potentials that dominate a harmonic or hydrogenic comparison operator)".into(),
            }
        })?,
    };
    let mut o = opts.clone();
    o.want_h2 = true;
    let m = energy_moments(pool, problem, &o)?;
    temple_from_moments(m, e1)
}

/// Apply Temple's inequality to already-computed moments.
pub fn temple_from_moments(m: EnergyMoments, e1: E1Bound) -> Result<EnergyBound> {
    let prec = m.h_mean.prec;
    let h2 = m
        .h2_mean
        .clone()
        .ok_or_else(|| EnergyBoundError::TempleNotApplicable {
            what: "<H^2> was not computed".into(),
        })?;
    let h_hi = hi_f64(&m.h_mean);
    let e1_lo = lo_f64(&e1.value);
    if !(ub(&m.h_mean) < lb(&e1.value)) {
        return Err(EnergyBoundError::TempleNotApplicable {
            what: format!(
                "Temple needs <H> < eps1, but <H> <= {h_hi:.12e} and eps1 >= {e1_lo:.12e} are not separated"
            ),
        });
    }
    // f(h, h2, e) = (h e − h2)/(e − h): decreasing in h2, increasing in e,
    // and ∂f/∂h = (e² − h2)/(e − h)², so each argument is pinned at the
    // endpoint that minimises f; this avoids the dependency problem of
    // evaluating σ² = h2 − h² on correlated enclosures.
    let (exact_lower, lower_ball) = match (&m.exact_h_mean, &m.exact_h2_mean, &e1.exact) {
        (Some(h), Some(h2q), Some(e)) => {
            let num = Rational::from(h * e) - h2q.clone();
            let den = Rational::from(e - h);
            let q = num / den;
            (Some(q.clone()), ArbBall::from_rational(&q, prec))
        }
        _ => {
            let e = point(&lb(&e1.value), prec);
            let h2u = point(&ub(&h2), prec);
            let f = |h: &ArbBall| -> Result<ArbBall> {
                ((h.clone() * e.clone() - h2u.clone()) / (e.clone() - h.clone())).ok_or_else(|| {
                    EnergyBoundError::TempleNotApplicable {
                        what: "eps1 - <H> is not bounded away from zero".into(),
                    }
                })
            };
            let hl = point(&lb(&m.h_mean), prec);
            let hh = point(&ub(&m.h_mean), prec);
            let a = f(&hl)?;
            let b = f(&hh)?;
            let lo = if lb(&a) < lb(&b) { lb(&a) } else { lb(&b) };
            (None, point(&lo, prec))
        }
    };
    let lower = exact_or(&exact_lower, Round::Down, || lo_f64(&lower_ball));
    let upper = exact_or(&m.exact_h_mean, Round::Up, || hi_f64(&m.h_mean));
    let rigorous = m.rigorous();
    let statement = if rigorous {
        format!(
            "{lower:.17e} <= E0 <= {upper:.17e} (Temple below with eps1 = {e1_lo:.12e}, Rayleigh above; {} tier)",
            m.tier.name()
        )
    } else {
        format!(
            "STATISTICAL, NOT A BOUND: Temple formula on Monte Carlo moments gives [{lower:.17e}, {upper:.17e}]"
        )
    };
    let mut assumptions = m.assumptions.clone();
    assumptions.push(format!("eps1 = {e1_lo:.17e} <= E1: {}", e1.source));
    assumptions.push("Temple: E0 is an isolated eigenvalue and eps1 does not exceed the next point of the spectrum (in the sector of psi); psi is in the operator domain".into());
    let mut log = m.log.clone();
    log.push(statement.clone());
    Ok(EnergyBound {
        kind: BoundKind::Temple,
        lower,
        upper,
        exact_lower,
        exact_upper: m.exact_h_mean.clone(),
        tier: m.tier,
        rigorous,
        statement,
        e1: Some(e1),
        assumptions,
        log,
        moments: m,
    })
}

/// Weinstein's interval `[⟨H⟩ − σ, ⟨H⟩ + σ]`, which contains **at least one
/// point of the spectrum** of `H` restricted to the sector of `ψ` — not
/// necessarily `E₀`, and possibly a point of the continuous spectrum.
pub fn weinstein_bound(
    pool: &ExprPool,
    problem: &TrialProblem,
    opts: &EnergyOptions,
) -> Result<EnergyBound> {
    let mut o = opts.clone();
    o.want_h2 = true;
    let m = energy_moments(pool, problem, &o)?;
    weinstein_from_moments(m)
}

/// Apply Weinstein's inequality to already-computed moments.
pub fn weinstein_from_moments(m: EnergyMoments) -> Result<EnergyBound> {
    let prec = m.h_mean.prec;
    let var = m
        .variance()
        .ok_or_else(|| EnergyBoundError::NotInOperatorDomain {
            what: "<H^2> was not computed".into(),
        })?;
    let vu = point(&ub(&var), prec);
    let sigma = if lb(&vu) <= 0 {
        ArbBall::from_f64(0.0, prec)
    } else {
        vu.sqrt()
            .ok_or_else(|| EnergyBoundError::NotInOperatorDomain {
                what: "could not take the square root of the variance".into(),
            })?
    };
    let s_hi = point(&ub(&sigma), prec);
    let lo_b = m.h_mean.clone() - s_hi.clone();
    let hi_b = m.h_mean.clone() + s_hi.clone();
    let (exact_lower, exact_upper) = match (&m.exact_h_mean, &m.exact_h2_mean) {
        (Some(h), Some(h2)) if *h2 == Rational::from(h * h) => (Some(h.clone()), Some(h.clone())),
        _ => (None, None),
    };
    let lower = exact_or(&exact_lower, Round::Down, || lo_f64(&lo_b));
    let upper = exact_or(&exact_upper, Round::Up, || hi_f64(&hi_b));
    let rigorous = m.rigorous();
    let statement = if rigorous {
        format!(
            "some point of the spectrum of H (in the sector of psi) lies in [{lower:.17e}, {upper:.17e}] (Weinstein, sigma <= {:.6e}; {} tier). This does not by itself say that point is E0, nor that it is an eigenvalue",
            hi_f64(&s_hi),
            m.tier.name()
        )
    } else {
        format!(
            "STATISTICAL, NOT A BOUND: Weinstein formula on Monte Carlo moments gives [{lower:.17e}, {upper:.17e}]"
        )
    };
    let mut assumptions = m.assumptions.clone();
    assumptions.push(
        "Weinstein: H is self-adjoint and psi is in its operator domain (Hpsi computed pointwise is the distributional Hpsi)".into(),
    );
    let mut log = m.log.clone();
    log.push(statement.clone());
    Ok(EnergyBound {
        kind: BoundKind::Weinstein,
        lower,
        upper,
        exact_lower,
        exact_upper,
        tier: m.tier,
        rigorous,
        statement,
        e1: None,
        assumptions,
        log,
        moments: m,
    })
}

fn point(f: &rug::Float, prec: u32) -> ArbBall {
    crate::validated::from_float(f, prec)
}

/// Derive a rigorous lower bound on the first excited level by the
/// comparison principle (`H ≥ H_c` in the operator sense implies
/// `λ_k(H) ≥ λ_k(H_c)` for every min–max value), where it applies:
///
/// * Cartesian `V = Σ k_i x_i² + c` with every `k_i > 0` (exact spectrum);
/// * radial `V = k r² + c + (terms ≥ 0)`, `k > 0`: `ε₁ = c + (2 + d/2) ω`;
/// * radial in 3-D, `V = −Z/r + c + (terms ≥ 0)`, `Z > 0`: `ε₁ = c − m Z²/8`;
/// * Hylleraas `V = −Z₁/r₁ − Z₂/r₂ + (terms ≥ 0)`, `Z_i > 0`: the second
///   level of the two independent hydrogenic particles; for `Z₁ = Z₂`, a
///   `+c/r₁₂` term with `c > 0` and an exchange-symmetric trial, Bazley's
///   intermediate problem instead (see `e1.rs`), which is much sharper.
///
/// "Terms ≥ 0" are monomials with positive coefficients in the radial
/// variables, which are non-negative on the domain (e.g. `+1/r₁₂`).
pub fn derive_e1_lower(pool: &ExprPool, problem: &TrialProblem, prec: u32) -> Option<E1Bound> {
    e1::derive_e1(pool, problem, prec)
}
