//! PyO3 bindings for `alkahest_core::validated::rayleigh` — rigorous energy
//! bounds for trial wavefunctions (experimental; exported from
//! `alkahest.experimental`).
//!
//! Refusals arrive as `alkahest.ValidatedError` with a stable `.code`
//! (`E-MB-200…207`, or `E-VALIDATED-*` from the quadrature tier).

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyFloat};

use alkahest_core::ball::ArbBall;
use alkahest_core::validated::rayleigh::{
    derive_e1_lower as core_derive_e1, energy_moments as core_moments,
    rayleigh_bound as core_rayleigh, temple_bound as core_temple,
    weinstein_bound as core_weinstein, Coordinates, E1Bound, EnergyBound, EnergyBoundError,
    EnergyMoments, EnergyOptions, SpatialDomain, TierRequest, TrialProblem,
};
use alkahest_core::validated::{lb, ub};
use rug::float::Round;
use rug::{Integer, Rational};

use crate::{PyExpr, PyExprPool};

fn mb_err(e: EnergyBoundError) -> PyErr {
    Python::attach(|py| {
        let exc_type = py.get_type::<crate::PyValidatedError>();
        crate::make_structured_err(py, &exc_type, &e)
    })
}

fn lo(b: &ArbBall) -> f64 {
    lb(b).to_f64_round(Round::Down)
}

fn hi(b: &ArbBall) -> f64 {
    ub(b).to_f64_round(Round::Up)
}

fn pair(b: &ArbBall) -> (f64, f64) {
    (lo(b), hi(b))
}

/// Exact rational from int, fractions.Fraction, "p/q" string or float (its
/// exact binary value).
fn to_rational(ob: &Bound<'_, PyAny>, what: &str) -> PyResult<Rational> {
    if let Ok(s) = ob.extract::<String>() {
        return Rational::from_str_radix(s.trim(), 10)
            .map_err(|_| PyValueError::new_err(format!("{what}: cannot parse {s:?} as p/q")));
    }
    if ob.is_instance_of::<PyFloat>() {
        let f: f64 = ob.extract()?;
        return Rational::from_f64(f)
            .ok_or_else(|| PyValueError::new_err(format!("{what} must be finite")));
    }
    if ob.hasattr("numerator")? && ob.hasattr("denominator")? {
        let n: String = ob.getattr("numerator")?.str()?.to_string();
        let d: String = ob.getattr("denominator")?.str()?.to_string();
        if let (Ok(n), Ok(d)) = (
            Integer::from_str_radix(&n, 10),
            Integer::from_str_radix(&d, 10),
        ) {
            if d == 0 {
                return Err(PyValueError::new_err(format!("{what}: zero denominator")));
            }
            return Ok(Rational::from((n, d)));
        }
    }
    if let Ok(f) = ob.extract::<f64>() {
        return Rational::from_f64(f)
            .ok_or_else(|| PyValueError::new_err(format!("{what} must be finite")));
    }
    Err(PyTypeError::new_err(format!(
        "{what} must be an int, Fraction, 'p/q' string or float"
    )))
}

fn rational_str(q: &Option<Rational>) -> Option<String> {
    q.as_ref().map(|q| q.to_string())
}

/// ``⟨H⟩`` and ``⟨H²⟩`` of a trial wavefunction, from
/// :func:`alkahest.experimental.energy_moments`.
///
/// ``h_mean`` / ``h2_mean`` are ``(lo, hi)`` enclosures (rounded outward)
/// in the rigorous tiers, and confidence intervals in the ``monte_carlo``
/// tier, where ``rigorous`` is ``False``.
#[pyclass(name = "EnergyMoments", module = "alkahest")]
#[derive(Clone)]
pub struct PyEnergyMoments {
    inner: EnergyMoments,
}

#[pymethods]
impl PyEnergyMoments {
    /// ``"exact"``, ``"validated_quadrature"`` or ``"monte_carlo"``.
    #[getter]
    fn tier(&self) -> &'static str {
        self.inner.tier.name()
    }
    /// ``False`` only for Monte Carlo.
    #[getter]
    fn rigorous(&self) -> bool {
        self.inner.rigorous()
    }
    /// Enclosure of ``⟨H⟩`` (the Rayleigh quotient).
    #[getter]
    fn h_mean(&self) -> (f64, f64) {
        pair(&self.inner.h_mean)
    }
    /// Enclosure of ``⟨H²⟩`` or ``None``.
    #[getter]
    fn h2_mean(&self) -> Option<(f64, f64)> {
        self.inner.h2_mean.as_ref().map(pair)
    }
    /// Enclosure of ``σ² = ⟨H²⟩ − ⟨H⟩²`` or ``None``.
    #[getter]
    fn variance(&self) -> Option<(f64, f64)> {
        self.inner.variance().as_ref().map(pair)
    }
    /// ``⟨H⟩`` as an exact ``"p/q"`` string, when rational.
    #[getter]
    fn exact_h_mean(&self) -> Option<String> {
        rational_str(&self.inner.exact_h_mean)
    }
    /// ``⟨H²⟩`` as an exact ``"p/q"`` string, when rational.
    #[getter]
    fn exact_h2_mean(&self) -> Option<String> {
        rational_str(&self.inner.exact_h2_mean)
    }
    /// The closed forms of the integrals (exact tier).
    #[getter]
    fn closed_form(&self) -> Option<String> {
        self.inner.closed_form.clone()
    }
    /// Hypotheses the result depends on.
    #[getter]
    fn assumptions(&self) -> Vec<String> {
        self.inner.assumptions.clone()
    }
    /// Derivation log.
    #[getter]
    fn log(&self) -> Vec<String> {
        self.inner.log.clone()
    }
    /// Confidence level (Monte Carlo only).
    #[getter]
    fn confidence(&self) -> Option<f64> {
        self.inner.confidence
    }
    /// The quadrature budget ran out (the enclosure is still sound).
    #[getter]
    fn budget_exhausted(&self) -> bool {
        self.inner.budget_exhausted
    }
    /// Wall-clock seconds.
    #[getter]
    fn elapsed(&self) -> f64 {
        self.inner.elapsed_secs
    }
    fn __repr__(&self) -> String {
        let (a, b) = self.h_mean();
        format!(
            "EnergyMoments(tier={:?}, rigorous={}, h_mean=({a:.15e}, {b:.15e}))",
            self.tier(),
            self.rigorous()
        )
    }
}

/// A certified energy bound, from :func:`rayleigh_bound`,
/// :func:`temple_bound` or :func:`weinstein_bound`.
///
/// ``kind`` says which statement it is:
///
/// * ``"rayleigh_upper"`` — ``E0 <= upper`` (``lower`` is ``-inf``);
/// * ``"temple"`` — ``lower <= E0 <= upper``;
/// * ``"weinstein"`` — *some* point of the spectrum lies in
///   ``[lower, upper]`` (not necessarily ``E0``).
///
/// ``rigorous`` is ``False`` in the ``monte_carlo`` tier: the numbers are then
/// a statistical estimate, not a bound, and ``statement`` says so.
#[pyclass(name = "EnergyBound", module = "alkahest")]
pub struct PyEnergyBound {
    inner: EnergyBound,
}

#[pymethods]
impl PyEnergyBound {
    #[getter]
    fn kind(&self) -> &'static str {
        self.inner.kind.name()
    }
    #[getter]
    fn lower(&self) -> f64 {
        self.inner.lower
    }
    #[getter]
    fn upper(&self) -> f64 {
        self.inner.upper
    }
    /// ``(lower, upper)``.
    #[getter]
    fn interval(&self) -> (f64, f64) {
        (self.inner.lower, self.inner.upper)
    }
    /// ``upper - lower``.
    #[getter]
    fn width(&self) -> f64 {
        self.inner.width()
    }
    /// Exact lower end as ``"p/q"``, when exact.
    #[getter]
    fn exact_lower(&self) -> Option<String> {
        rational_str(&self.inner.exact_lower)
    }
    /// Exact upper end as ``"p/q"``, when exact.
    #[getter]
    fn exact_upper(&self) -> Option<String> {
        rational_str(&self.inner.exact_upper)
    }
    #[getter]
    fn tier(&self) -> &'static str {
        self.inner.tier.name()
    }
    #[getter]
    fn rigorous(&self) -> bool {
        self.inner.rigorous
    }
    /// The statement in words.
    #[getter]
    fn statement(&self) -> String {
        self.inner.statement.clone()
    }
    /// ``(lo, hi)`` of the excited-state bound used by Temple, or ``None``.
    #[getter]
    fn e1_lower(&self) -> Option<(f64, f64)> {
        self.inner.e1.as_ref().map(|e| match &e.exact {
            Some(q) => (
                rug::Float::with_val_round(53, q, Round::Down)
                    .0
                    .to_f64_round(Round::Down),
                rug::Float::with_val_round(53, q, Round::Up)
                    .0
                    .to_f64_round(Round::Up),
            ),
            None => pair(&e.value),
        })
    }
    /// Where the excited-state bound came from.
    #[getter]
    fn e1_source(&self) -> Option<String> {
        self.inner.e1.as_ref().map(|e| e.source.clone())
    }
    /// The :class:`EnergyMoments` the bound was computed from.
    #[getter]
    fn moments(&self) -> PyEnergyMoments {
        PyEnergyMoments {
            inner: self.inner.moments.clone(),
        }
    }
    #[getter]
    fn assumptions(&self) -> Vec<String> {
        self.inner.assumptions.clone()
    }
    #[getter]
    fn log(&self) -> Vec<String> {
        self.inner.log.clone()
    }
    /// Wall-clock seconds.
    #[getter]
    fn elapsed(&self) -> f64 {
        self.inner.moments.elapsed_secs
    }
    /// Everything as a plain ``dict`` (a certificate record).
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("kind", self.kind())?;
        d.set_item("lower", self.inner.lower)?;
        d.set_item("upper", self.inner.upper)?;
        d.set_item("exact_lower", self.exact_lower())?;
        d.set_item("exact_upper", self.exact_upper())?;
        d.set_item("tier", self.tier())?;
        d.set_item("rigorous", self.inner.rigorous)?;
        d.set_item("statement", self.statement())?;
        d.set_item("e1_lower", self.e1_lower())?;
        d.set_item("e1_source", self.e1_source())?;
        d.set_item("h_mean", pair(&self.inner.moments.h_mean))?;
        d.set_item("h2_mean", self.inner.moments.h2_mean.as_ref().map(pair))?;
        d.set_item("closed_form", self.inner.moments.closed_form.clone())?;
        d.set_item("assumptions", self.assumptions())?;
        d.set_item("log", self.log())?;
        d.set_item("elapsed", self.elapsed())?;
        Ok(d)
    }
    fn __repr__(&self) -> String {
        format!(
            "EnergyBound(kind={:?}, interval=({:.15e}, {:.15e}), tier={:?}, rigorous={})",
            self.kind(),
            self.inner.lower,
            self.inner.upper,
            self.tier(),
            self.inner.rigorous
        )
    }
}

struct Built {
    pool: Py<PyExprPool>,
    problem: TrialProblem,
    opts: EnergyOptions,
}

#[allow(clippy::too_many_arguments)]
fn build(
    py: Python<'_>,
    psi: &Bound<'_, PyAny>,
    vars: &[Bound<'_, PyAny>],
    potential: &Bound<'_, PyAny>,
    coords: &str,
    dim: u32,
    mass: &Bound<'_, PyAny>,
    domain: Option<Vec<(f64, f64)>>,
    tier: &str,
    prec: u32,
    order: usize,
    tol: f64,
    max_boxes: usize,
    cutoff_radius: Option<f64>,
    cutoff_power: u32,
    samples: usize,
    burn_in: usize,
    seed: u64,
    step: Option<f64>,
    batches: usize,
    confidence: f64,
) -> PyResult<Built> {
    let e: PyRef<'_, PyExpr> = psi
        .extract()
        .map_err(|_| PyTypeError::new_err("psi must be an alkahest Expr"))?;
    let pool = e.pool.clone_ref(py);
    let psi_id = e.id;
    let get = |ob: &Bound<'_, PyAny>, what: &str| -> PyResult<alkahest_core::ExprId> {
        let x: PyRef<'_, PyExpr> = ob
            .extract()
            .map_err(|_| PyTypeError::new_err(format!("{what} must be an alkahest Expr")))?;
        if !x.pool.is(&pool) {
            return Err(crate::cross_pool_err(format!(
                "[E-POOL-001] {what} belongs to a different ExprPool than psi"
            )));
        }
        Ok(x.id)
    };
    let pot = get(potential, "potential")?;
    let var_ids = vars
        .iter()
        .map(|v| get(v, "a coordinate"))
        .collect::<PyResult<Vec<_>>>()?;
    {
        let pr = pool.borrow(py);
        crate::guard_depth(&pr.inner, psi_id)?;
        crate::guard_depth(&pr.inner, pot)?;
    }
    let mut problem = TrialProblem::new(psi_id, var_ids, pot);
    problem.mass = to_rational(mass, "mass")?;
    problem.coords = match coords {
        "cartesian" => Coordinates::Cartesian,
        "radial" => Coordinates::Radial { dim },
        "hylleraas" => Coordinates::Hylleraas,
        other => {
            return Err(PyValueError::new_err(format!(
                "coords must be 'cartesian', 'radial' or 'hylleraas' (got {other:?})"
            )))
        }
    };
    problem.domain = match domain {
        None => SpatialDomain::Whole,
        Some(b) => SpatialDomain::DirichletBox(b),
    };
    let mut opts = EnergyOptions::default();
    opts.tier = match tier {
        "auto" => TierRequest::Auto,
        "exact" => TierRequest::Exact,
        "quadrature" => TierRequest::Quadrature,
        "monte_carlo" => TierRequest::MonteCarlo,
        other => {
            return Err(PyValueError::new_err(format!(
                "tier must be 'auto', 'exact', 'quadrature' or 'monte_carlo' (got {other:?})"
            )))
        }
    };
    opts.prec = crate::checked_prec(prec)?;
    opts.quad_order = order;
    opts.quad_tol = tol;
    opts.quad_max_boxes = max_boxes;
    opts.cutoff_radius = cutoff_radius;
    opts.cutoff_power = cutoff_power;
    opts.mc_samples = samples;
    opts.mc_burn_in = burn_in;
    opts.mc_seed = seed;
    opts.mc_step = step;
    opts.mc_batches = batches;
    opts.mc_confidence = confidence;
    Ok(Built {
        pool,
        problem,
        opts,
    })
}

macro_rules! energy_fn {
    ($rust:ident, $py:literal, $doc:literal, |$pyv:ident, $b:ident, $pool:ident, $extra:ident| $body:expr $(, $e1:ident)?) => {
        #[doc = $doc]
        #[allow(clippy::too_many_arguments)]
        #[pyfunction]
        #[pyo3(name = $py, signature = (psi, vars, potential, $($e1 = None,)? *, coords = "cartesian", dim = 3, mass = None, domain = None, tier = "auto", want_h2 = true, prec = 256, order = 8, tol = 1e-7, max_boxes = 4000, cutoff_radius = None, cutoff_power = 4, samples = 200000, burn_in = 20000, seed = 24301, step = None, batches = 50, confidence = 0.95))]
        fn $rust(
            $pyv: Python<'_>,
            psi: Bound<'_, PyAny>,
            vars: Vec<Bound<'_, PyAny>>,
            potential: Bound<'_, PyAny>,
            $($e1: Option<Bound<'_, PyAny>>,)?
            coords: &str,
            dim: u32,
            mass: Option<Bound<'_, PyAny>>,
            domain: Option<Vec<(f64, f64)>>,
            tier: &str,
            want_h2: bool,
            prec: u32,
            order: usize,
            tol: f64,
            max_boxes: usize,
            cutoff_radius: Option<f64>,
            cutoff_power: u32,
            samples: usize,
            burn_in: usize,
            seed: u64,
            step: Option<f64>,
            batches: usize,
            confidence: f64,
        ) -> PyResult<Py<PyAny>> {
            let one = 1i64.into_pyobject($pyv)?.into_any();
            let mass = mass.unwrap_or(one);
            let mut $b = build(
                $pyv, &psi, &vars, &potential, coords, dim, &mass, domain, tier, prec, order, tol,
                max_boxes, cutoff_radius, cutoff_power, samples, burn_in, seed, step, batches,
                confidence,
            )?;
            $b.opts.want_h2 = want_h2;
            #[allow(unused_variables)]
            let $extra: Option<E1Bound> = None;
            $(
                let $extra: Option<E1Bound> = match $e1 {
                    Some(ob) if !ob.is_none() => {
                        Some(E1Bound::supplied(to_rational(&ob, "e1_lower")?, $b.opts.prec))
                    }
                    _ => None,
                };
            )?
            let pool_py = $b.pool.clone_ref($pyv);
            let pool_ref = pool_py.borrow($pyv);
            let $pool = &pool_ref.inner;
            $body
        }
    };
}

energy_fn!(
    py_energy_moments,
    "energy_moments",
    "``⟨H⟩`` and ``⟨H²⟩`` of a trial ``psi`` for ``H = -(1/2m)Δ + V``, in the requested tier. Returns :class:`EnergyMoments`.",
    |py, b, pool, _e| {
        let r = py.detach(|| core_moments(pool, &b.problem, &b.opts)).map_err(mb_err)?;
        Ok(Py::new(py, PyEnergyMoments { inner: r })?.into_any())
    }
);

energy_fn!(
    py_rayleigh_bound,
    "rayleigh_bound",
    "Certified upper bound ``E0 <= R[psi]`` (Rayleigh–Ritz). Returns :class:`EnergyBound` with kind ``'rayleigh_upper'``.",
    |py, b, pool, _e| {
        let r = py.detach(|| core_rayleigh(pool, &b.problem, &b.opts)).map_err(mb_err)?;
        Ok(Py::new(py, PyEnergyBound { inner: r })?.into_any())
    }
);

energy_fn!(
    py_temple_bound,
    "temple_bound",
    "Temple's lower bound with the Rayleigh upper bound: ``lower <= E0 <= upper``. ``e1_lower`` is a proved lower bound on the first excited level (int, Fraction, 'p/q' or float); when omitted alkahest derives one by comparison where it can, else raises E-MB-205.",
    |py, b, pool, e1| {
        let r = py.detach(|| core_temple(pool, &b.problem, e1, &b.opts)).map_err(mb_err)?;
        Ok(Py::new(py, PyEnergyBound { inner: r })?.into_any())
    },
    e1_lower
);

energy_fn!(
    py_weinstein_bound,
    "weinstein_bound",
    "Weinstein's interval ``[<H> - sigma, <H> + sigma]``: it contains SOME point of the spectrum of H (in the symmetry sector of psi), not necessarily E0. Returns :class:`EnergyBound` with kind ``'weinstein'``.",
    |py, b, pool, _e| {
        let r = py.detach(|| core_weinstein(pool, &b.problem, &b.opts)).map_err(mb_err)?;
        Ok(Py::new(py, PyEnergyBound { inner: r })?.into_any())
    }
);

/// A rigorous lower bound on the first excited level by the comparison
/// principle, or ``None``: returns ``{"lower": float, "exact": "p/q" | None,
/// "source": str}``. Pass the trial as ``psi=`` to allow bounds that hold in
/// its symmetry sector only (Bazley's intermediate problem for an
/// exchange-symmetric helium-like trial in Hylleraas coordinates).
#[pyfunction]
#[pyo3(name = "derive_e1_lower", signature = (potential, vars, *, coords = "cartesian", dim = 3, mass = None, psi = None))]
#[allow(clippy::too_many_arguments)]
fn py_derive_e1_lower<'py>(
    py: Python<'py>,
    potential: Bound<'py, PyAny>,
    vars: Vec<Bound<'py, PyAny>>,
    coords: &str,
    dim: u32,
    mass: Option<Bound<'py, PyAny>>,
    psi: Option<Bound<'py, PyAny>>,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    let one = 1i64.into_pyobject(py)?.into_any();
    let mass = mass.unwrap_or(one);
    let psi = psi.unwrap_or_else(|| potential.clone());
    let b = build(
        py, &psi, &vars, &potential, coords, dim, &mass, None, "auto", 256, 8, 1e-7, 4000, None, 4,
        200000, 20000, 1, None, 50, 0.95,
    )?;
    let pool_ref = b.pool.borrow(py);
    match core_derive_e1(&pool_ref.inner, &b.problem, 256) {
        None => Ok(None),
        Some(e) => {
            let d = PyDict::new(py);
            let lower = match &e.exact {
                Some(q) => rug::Float::with_val_round(53, q, Round::Down)
                    .0
                    .to_f64_round(Round::Down),
                None => lo(&e.value),
            };
            d.set_item("lower", lower)?;
            d.set_item("exact", rational_str(&e.exact))?;
            d.set_item("source", e.source)?;
            Ok(Some(d))
        }
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyEnergyMoments>()?;
    m.add_class::<PyEnergyBound>()?;
    m.add_function(wrap_pyfunction!(py_energy_moments, m)?)?;
    m.add_function(wrap_pyfunction!(py_rayleigh_bound, m)?)?;
    m.add_function(wrap_pyfunction!(py_temple_bound, m)?)?;
    m.add_function(wrap_pyfunction!(py_weinstein_bound, m)?)?;
    m.add_function(wrap_pyfunction!(py_derive_e1_lower, m)?)?;
    Ok(())
}
