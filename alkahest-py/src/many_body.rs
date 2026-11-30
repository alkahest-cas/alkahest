//! PyO3 bindings for `alkahest_core::many_body` — exchange symmetry,
//! Slater determinants, the exact eigenstate check and the Slater–Jastrow
//! evaluator (experimental). Wrapped by the pure-Python
//! `alkahest.experimental._antisymmetry`.
//!
//! Refusals arrive as `alkahest.ManyBodyError` with a stable `E-MB-1NN`
//! `.code`. Point batches cross the boundary as raw little-endian float64
//! `bytes` (the Python wrapper converts to and from NumPy), and the GIL is
//! released while they are evaluated.

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};

use alkahest_core::many_body::{
    self as core, ClaimReport, EigenCheck, ExchangeReport, ManyBodyError, SlaterDeterminant,
    SlaterJastrow, SlaterJastrowEvaluator,
};
use alkahest_core::ExprId;

use crate::bigint::rational_to_py;
use crate::{PyExpr, PyExprPool};

pyo3::create_exception!(alkahest, PyManyBodyError, crate::PyAlkahestError);

fn mb_err(e: ManyBodyError) -> PyErr {
    Python::attach(|py| {
        let exc = py.get_type::<PyManyBodyError>();
        crate::make_structured_err(py, &exc, &e)
    })
}

fn same_pool(items: &[&PyRef<'_, PyExpr>], pool: &Py<PyExprPool>) -> PyResult<()> {
    for e in items {
        if e.pool.as_ptr() != pool.as_ptr() {
            return Err(PyValueError::new_err(
                "all expressions must come from the same ExprPool",
            ));
        }
    }
    Ok(())
}

fn ids(items: &[PyRef<'_, PyExpr>], pool: &Py<PyExprPool>) -> PyResult<Vec<ExprId>> {
    same_pool(&items.iter().collect::<Vec<_>>(), pool)?;
    Ok(items.iter().map(|e| e.id).collect())
}

fn nested_ids(
    items: &[Vec<PyRef<'_, PyExpr>>],
    pool: &Py<PyExprPool>,
) -> PyResult<Vec<Vec<ExprId>>> {
    items.iter().map(|row| ids(row, pool)).collect()
}

fn expr(py: Python<'_>, id: ExprId, pool: &Py<PyExprPool>) -> PyExpr {
    PyExpr {
        id,
        pool: pool.clone_ref(py),
    }
}

fn claim_dict<'py>(
    py: Python<'py>,
    c: &ClaimReport,
    pool: &Py<PyExprPool>,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("status", c.status.as_str())?;
    match &c.witness {
        None => d.set_item("witness", py.None())?,
        Some(w) => {
            let wd = PyDict::new(py);
            wd.set_item("n_particles", w.n_particles)?;
            wd.set_item("swap", (w.swap.0, w.swap.1))?;
            let pts = PyList::empty(py);
            for (s, v) in &w.point {
                pts.append((expr(py, *s, pool), rational_to_py(py, v)?))?;
            }
            wd.set_item("point", pts)?;
            wd.set_item("psi", w.psi)?;
            wd.set_item("psi_swapped", w.psi_swapped)?;
            wd.set_item("defect", w.defect)?;
            d.set_item("witness", wd)?;
        }
    }
    Ok(d)
}

fn report_dict<'py>(
    py: Python<'py>,
    r: &ExchangeReport,
    pool: &Py<PyExprPool>,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("symmetric", claim_dict(py, &r.symmetric, pool)?)?;
    d.set_item("antisymmetric", claim_dict(py, &r.antisymmetric, pool)?)?;
    let swaps = PyList::empty(py);
    for s in &r.swaps {
        let sign = match s.sign {
            core::SwapSign::Plus => "+",
            core::SwapSign::Minus => "-",
            core::SwapSign::Zero => "0",
            core::SwapSign::Neither => "neither",
            core::SwapSign::Unknown => "unknown",
        };
        swaps.append(((s.swap.0, s.swap.1), sign, s.method))?;
    }
    d.set_item("swaps", swaps)?;
    d.set_item("lemmas", r.lemmas.clone())?;
    Ok(d)
}

fn eigen_dict<'py>(
    py: Python<'py>,
    c: &EigenCheck,
    pool: &Py<PyExprPool>,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("status", c.status.as_str())?;
    d.set_item("residual", expr(py, c.residual, pool))?;
    match &c.witness {
        None => d.set_item("witness", py.None())?,
        Some(w) => {
            let pts = PyList::empty(py);
            for (s, v) in w {
                pts.append((expr(py, *s, pool), rational_to_py(py, v)?))?;
            }
            d.set_item("witness", pts)?;
        }
    }
    match &c.witness_value {
        None => d.set_item("witness_value", py.None())?,
        Some(v) => d.set_item("witness_value", rational_to_py(py, v)?)?,
    }
    Ok(d)
}

/// Exchange-symmetry check at concrete N (see ``alkahest.experimental.exchange_symmetry``).
#[pyfunction]
#[pyo3(signature = (psi, particles, blocks=None))]
fn _mb_check_exchange<'py>(
    py: Python<'py>,
    psi: PyRef<'py, PyExpr>,
    particles: Vec<Vec<PyRef<'py, PyExpr>>>,
    blocks: Option<Vec<Vec<usize>>>,
) -> PyResult<Bound<'py, PyDict>> {
    let pool = psi.pool.clone_ref(py);
    let ps = nested_ids(&particles, &pool)?;
    let rep = {
        let p = pool.borrow(py);
        core::check_exchange(psi.id, &ps, blocks.as_deref(), &p.inner).map_err(mb_err)?
    };
    report_dict(py, &rep, &pool)
}

/// Exchange-symmetry check for every N (see ``alkahest.experimental.exchange_symmetry_symbolic``).
#[pyfunction]
#[pyo3(signature = (psi, bases, n, dim=None))]
fn _mb_check_exchange_symbolic<'py>(
    py: Python<'py>,
    psi: PyRef<'py, PyExpr>,
    bases: Vec<PyRef<'py, PyExpr>>,
    n: PyRef<'py, PyExpr>,
    dim: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    let pool = psi.pool.clone_ref(py);
    let bs = ids(&bases, &pool)?;
    same_pool(&[&n], &pool)?;
    let rep = {
        let p = pool.borrow(py);
        core::check_exchange_symbolic(psi.id, &bs, dim, n.id, &p.inner).map_err(mb_err)?
    };
    report_dict(py, &rep, &pool)
}

/// ``SlaterDet(body, a, i, n)`` — the symbolic-N determinant node.
#[pyfunction]
fn _mb_slater_det_node(
    py: Python<'_>,
    body: PyRef<'_, PyExpr>,
    a: PyRef<'_, PyExpr>,
    i: PyRef<'_, PyExpr>,
    n: PyRef<'_, PyExpr>,
) -> PyResult<PyExpr> {
    let pool = body.pool.clone_ref(py);
    same_pool(&[&a, &i, &n], &pool)?;
    let id = {
        let p = pool.borrow(py);
        core::slater_det_node(body.id, a.id, i.id, n.id, &p.inner).map_err(mb_err)?
    };
    Ok(expr(py, id, &pool))
}

/// ``Product(body, k, lo, hi)`` — the product binder (the twin of ``Sum``).
#[pyfunction]
fn _mb_product(
    py: Python<'_>,
    body: PyRef<'_, PyExpr>,
    k: PyRef<'_, PyExpr>,
    lo: PyRef<'_, PyExpr>,
    hi: PyRef<'_, PyExpr>,
) -> PyResult<PyExpr> {
    let pool = body.pool.clone_ref(py);
    same_pool(&[&k, &lo, &hi], &pool)?;
    let id = {
        let p = pool.borrow(py);
        core::product_node(body.id, k.id, lo.id, hi.id, &p.inner).map_err(mb_err)?
    };
    Ok(expr(py, id, &pool))
}

/// Exact ``H(P e^Q) = E P e^Q`` check.
#[pyfunction]
fn _mb_verify_eigenstate<'py>(
    py: Python<'py>,
    psi: PyRef<'py, PyExpr>,
    coords: Vec<PyRef<'py, PyExpr>>,
    potential: PyRef<'py, PyExpr>,
    energy: PyRef<'py, PyExpr>,
) -> PyResult<Bound<'py, PyDict>> {
    let pool = psi.pool.clone_ref(py);
    let cs = ids(&coords, &pool)?;
    same_pool(&[&potential, &energy], &pool)?;
    let c = {
        let p = pool.borrow(py);
        core::verify_eigenstate(psi.id, &cs, potential.id, energy.id, &p.inner).map_err(mb_err)?
    };
    eigen_dict(py, &c, &pool)
}

/// Native Slater determinant (wrapped by ``alkahest.experimental.SlaterDeterminant``).
#[pyclass(name = "_SlaterDeterminant", module = "alkahest")]
struct PySlaterDeterminant {
    inner: SlaterDeterminant,
    pool: Py<PyExprPool>,
}

#[pymethods]
impl PySlaterDeterminant {
    #[new]
    fn new(
        py: Python<'_>,
        orbitals: Vec<PyRef<'_, PyExpr>>,
        orbital_vars: Vec<PyRef<'_, PyExpr>>,
        particles: Vec<Vec<PyRef<'_, PyExpr>>>,
    ) -> PyResult<Self> {
        let pool = orbital_vars
            .first()
            .ok_or_else(|| PyTypeError::new_err("orbital_vars must not be empty"))?
            .pool
            .clone_ref(py);
        let o = ids(&orbitals, &pool)?;
        let v = ids(&orbital_vars, &pool)?;
        let ps = nested_ids(&particles, &pool)?;
        let inner = {
            let p = pool.borrow(py);
            SlaterDeterminant::new(o, v, ps, &p.inner).map_err(mb_err)?
        };
        Ok(PySlaterDeterminant { inner, pool })
    }

    #[getter]
    fn n(&self) -> usize {
        self.inner.n()
    }

    #[getter]
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    fn particles(&self, py: Python<'_>) -> Vec<Vec<PyExpr>> {
        self.inner
            .particles
            .iter()
            .map(|p| p.iter().map(|&c| expr(py, c, &self.pool)).collect())
            .collect()
    }

    fn matrix(&self, py: Python<'_>) -> Vec<Vec<PyExpr>> {
        let m = {
            let p = self.pool.borrow(py);
            self.inner.matrix(&p.inner)
        };
        m.to_nested()
            .into_iter()
            .map(|row| row.into_iter().map(|e| expr(py, e, &self.pool)).collect())
            .collect()
    }

    fn expand(&self, py: Python<'_>) -> PyResult<PyExpr> {
        let id = {
            let p = self.pool.borrow(py);
            self.inner.expand(&p.inner).map_err(mb_err)?
        };
        Ok(expr(py, id, &self.pool))
    }

    fn closed_form<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let c = {
            let p = self.pool.borrow(py);
            self.inner.closed_form(&p.inner).map_err(mb_err)?
        };
        let d = PyDict::new(py);
        d.set_item(
            "kind",
            match c.kind {
                core::ClosedFormKind::Vandermonde => "vandermonde",
                core::ClosedFormKind::PolynomialTimesCommonFactor => {
                    "polynomial_times_common_factor"
                }
            },
        )?;
        d.set_item("coefficient", expr(py, c.coefficient, &self.pool))?;
        d.set_item("polynomial", expr(py, c.polynomial, &self.pool))?;
        d.set_item("prefactor", expr(py, c.prefactor, &self.pool))?;
        d.set_item("value", expr(py, c.value, &self.pool))?;
        Ok(d)
    }

    fn grad_log(&self, py: Python<'_>, b: usize, k: usize) -> PyResult<PyExpr> {
        let id = {
            let p = self.pool.borrow(py);
            self.inner.grad_log(b, k, &p.inner).map_err(mb_err)?
        };
        Ok(expr(py, id, &self.pool))
    }

    fn laplacian_ratio(&self, py: Python<'_>, b: usize) -> PyResult<PyExpr> {
        let id = {
            let p = self.pool.borrow(py);
            self.inner.laplacian_ratio(b, &p.inner).map_err(mb_err)?
        };
        Ok(expr(py, id, &self.pool))
    }

    fn verify_eigenstate<'py>(
        &self,
        py: Python<'py>,
        potential: PyRef<'py, PyExpr>,
        energy: PyRef<'py, PyExpr>,
    ) -> PyResult<Bound<'py, PyDict>> {
        same_pool(&[&potential, &energy], &self.pool)?;
        let c = {
            let p = self.pool.borrow(py);
            self.inner
                .verify_eigenstate(potential.id, energy.id, &p.inner)
                .map_err(mb_err)?
        };
        eigen_dict(py, &c, &self.pool)
    }
}

fn slater_jastrow(
    up: Option<PyRef<'_, PySlaterDeterminant>>,
    down: Option<PyRef<'_, PySlaterDeterminant>>,
    u: &PyRef<'_, PyExpr>,
) -> PyResult<SlaterJastrow> {
    for s in [&up, &down].into_iter().flatten() {
        if s.pool.as_ptr() != u.pool.as_ptr() {
            return Err(PyValueError::new_err(
                "all expressions must come from the same ExprPool",
            ));
        }
    }
    Ok(SlaterJastrow {
        up: up.map(|s| s.inner.clone()),
        down: down.map(|s| s.inner.clone()),
        jastrow_exponent: u.id,
    })
}

/// ``det↑ · det↓ · exp(U)``, its spin-resolved exchange report, and its exact
/// local energy for the potential ``V`` (``None`` to skip).
#[pyfunction]
#[pyo3(signature = (up, down, jastrow_exponent, potential=None))]
fn _mb_slater_jastrow<'py>(
    py: Python<'py>,
    up: Option<PyRef<'py, PySlaterDeterminant>>,
    down: Option<PyRef<'py, PySlaterDeterminant>>,
    jastrow_exponent: PyRef<'py, PyExpr>,
    potential: Option<PyRef<'py, PyExpr>>,
) -> PyResult<Bound<'py, PyDict>> {
    let pool = jastrow_exponent.pool.clone_ref(py);
    let sj = slater_jastrow(up, down, &jastrow_exponent)?;
    let (value, rep, el) = {
        let p = pool.borrow(py);
        let value = sj.expr(&p.inner).map_err(mb_err)?;
        let rep = sj.check_exchange(&p.inner).map_err(mb_err)?;
        let el = match &potential {
            Some(v) => Some(sj.local_energy(v.id, &p.inner).map_err(mb_err)?),
            None => None,
        };
        (value, rep, el)
    };
    let d = PyDict::new(py);
    d.set_item("value", expr(py, value, &pool))?;
    d.set_item("exchange", report_dict(py, &rep, &pool)?)?;
    d.set_item("blocks", sj.blocks())?;
    match el {
        Some(e) => d.set_item("local_energy", expr(py, e, &pool))?,
        None => d.set_item("local_energy", py.None())?,
    }
    Ok(d)
}

/// `sign`, `log|ψ|`, `∇ψ/ψ`, `Δψ/ψ` as raw float64 bytes.
type FourBytes<'py> = (
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
);

/// Native float64 Slater–Jastrow evaluator.
#[pyclass(name = "_SlaterJastrowEvaluator", module = "alkahest")]
struct PySlaterJastrowEvaluator {
    inner: std::sync::Arc<SlaterJastrowEvaluator>,
}

#[pymethods]
impl PySlaterJastrowEvaluator {
    #[new]
    #[pyo3(signature = (orbitals_up, orbitals_down, orbital_vars, pair_same=None, pair_opp=None, r=None))]
    fn new(
        py: Python<'_>,
        orbitals_up: Vec<PyRef<'_, PyExpr>>,
        orbitals_down: Vec<PyRef<'_, PyExpr>>,
        orbital_vars: Vec<PyRef<'_, PyExpr>>,
        pair_same: Option<PyRef<'_, PyExpr>>,
        pair_opp: Option<PyRef<'_, PyExpr>>,
        r: Option<PyRef<'_, PyExpr>>,
    ) -> PyResult<Self> {
        let pool = orbital_vars
            .first()
            .ok_or_else(|| PyTypeError::new_err("orbital_vars must not be empty"))?
            .pool
            .clone_ref(py);
        let up = ids(&orbitals_up, &pool)?;
        let down = ids(&orbitals_down, &pool)?;
        let vars = ids(&orbital_vars, &pool)?;
        for e in [&pair_same, &pair_opp, &r].into_iter().flatten() {
            same_pool(&[e], &pool)?;
        }
        let inner = {
            let p = pool.borrow(py);
            SlaterJastrowEvaluator::new(
                &up,
                &down,
                &vars,
                pair_same.as_ref().map(|e| e.id),
                pair_opp.as_ref().map(|e| e.id),
                r.as_ref().map(|e| e.id),
                &p.inner,
            )
            .map_err(mb_err)?
        };
        Ok(PySlaterJastrowEvaluator {
            inner: std::sync::Arc::new(inner),
        })
    }

    #[getter]
    fn n_particles(&self) -> usize {
        self.inner.n_particles()
    }

    #[getter]
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    #[getter]
    fn spins(&self) -> (usize, usize) {
        self.inner.spins()
    }

    /// ``points`` as little-endian float64 bytes (``B × N × D``); returns the
    /// bytes of ``sign``, ``log|ψ|``, ``∇ψ/ψ`` and ``Δψ/ψ``.
    fn evaluate<'py>(&self, py: Python<'py>, points: &[u8]) -> PyResult<FourBytes<'py>> {
        if points.len() % 8 != 0 {
            return Err(PyValueError::new_err("points must be float64 bytes"));
        }
        let xs: Vec<f64> = points
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().expect("8 bytes")))
            .collect();
        let ev = self.inner.clone();
        let out = py.detach(move || ev.evaluate(&xs)).map_err(mb_err)?;
        let to_bytes = |v: &[f64]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        Ok((
            PyBytes::new(py, &to_bytes(&out.sign)),
            PyBytes::new(py, &to_bytes(&out.log_abs)),
            PyBytes::new(py, &to_bytes(&out.grad_log)),
            PyBytes::new(py, &to_bytes(&out.lap_over_psi)),
        ))
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("ManyBodyError", m.py().get_type::<PyManyBodyError>())?;
    m.add_function(wrap_pyfunction!(_mb_check_exchange, m)?)?;
    m.add_function(wrap_pyfunction!(_mb_check_exchange_symbolic, m)?)?;
    m.add_function(wrap_pyfunction!(_mb_slater_det_node, m)?)?;
    m.add_function(wrap_pyfunction!(_mb_product, m)?)?;
    m.add_function(wrap_pyfunction!(_mb_verify_eigenstate, m)?)?;
    m.add_function(wrap_pyfunction!(_mb_slater_jastrow, m)?)?;
    m.add_class::<PySlaterDeterminant>()?;
    m.add_class::<PySlaterJastrowEvaluator>()?;
    Ok(())
}
