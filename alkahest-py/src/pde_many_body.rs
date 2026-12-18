//! Python bindings of `alkahest_core::pde::many_body`: pair sums and Jastrow
//! products over a symbolic particle number `N`, their calculus, and the
//! symbolic-`N` verification of `Hψ = Eψ`.  The private `_mb_*` functions
//! return expressions or plain dicts; the public wrappers live in
//! `alkahest.experimental._many_body`.  Errors are `PairSumError`
//! (`E-MB-001 … E-MB-049`).

use alkahest_core::kernel::{ExprId, ExprPool};
use alkahest_core::pde::many_body::{self as mb, ManyBodyOptions, PairSumError, ParticleSystem};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::pde::{expr_in, first_pool, wrap};
use crate::PyExprPool;

pyo3::create_exception!(alkahest, PyPairSumError, crate::PyAlkahestError);

fn mb_err(e: PairSumError) -> PyErr {
    Python::attach(|py| {
        let exc_type = py.get_type::<PyPairSumError>();
        crate::make_structured_err(py, &exc_type, &e)
    })
}

fn with_pool<T, F>(py: Python<'_>, pool: &Py<PyExprPool>, f: F) -> PyResult<T>
where
    T: Send,
    F: FnOnce(&ExprPool) -> Result<T, PairSumError> + Send,
{
    let p = pool.borrow(py);
    let pl = &p.inner;
    py.detach(|| f(pl)).map_err(mb_err)
}

fn system(
    x: &Bound<'_, PyAny>,
    n: &Bound<'_, PyAny>,
    dim: usize,
    pool: &Py<PyExprPool>,
    py: Python<'_>,
) -> PyResult<ParticleSystem> {
    let (xx, nn) = (
        expr_in(x, pool, "many_body")?,
        expr_in(n, pool, "many_body")?,
    );
    let p = pool.borrow(py);
    ParticleSystem::new(xx, nn, dim, &p.inner).map_err(mb_err)
}

/// Private: `Product(body, k, lo, hi)`.
#[pyfunction]
fn _mb_product(
    py: Python<'_>,
    body: &Bound<'_, PyAny>,
    k: &Bound<'_, PyAny>,
    lo: &Bound<'_, PyAny>,
    hi: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let pool = first_pool(k)?;
    let (b, kk, l, h) = (
        expr_in(body, &pool, "Product")?,
        expr_in(k, &pool, "Product")?,
        expr_in(lo, &pool, "Product")?,
        expr_in(hi, &pool, "Product")?,
    );
    let id = with_pool(py, &pool, |p| mb::product(b, kk, l, h, p))?;
    Ok(wrap(py, id, &pool))
}

/// Private: `Σ_{lo≤i<j≤hi} body` (`product=False`) or `∏` (`product=True`).
#[pyfunction]
#[pyo3(signature = (body, i, j, lo, hi, product=false))]
fn _mb_pair(
    py: Python<'_>,
    body: &Bound<'_, PyAny>,
    i: &Bound<'_, PyAny>,
    j: &Bound<'_, PyAny>,
    lo: &Bound<'_, PyAny>,
    hi: &Bound<'_, PyAny>,
    product: bool,
) -> PyResult<Py<PyAny>> {
    let pool = first_pool(i)?;
    let (b, ii, jj, l, h) = (
        expr_in(body, &pool, "pair_sum")?,
        expr_in(i, &pool, "pair_sum")?,
        expr_in(j, &pool, "pair_sum")?,
        expr_in(lo, &pool, "pair_sum")?,
        expr_in(hi, &pool, "pair_sum")?,
    );
    let id = with_pool(py, &pool, |p| {
        if product {
            mb::pair_product(b, ii, jj, l, h, p)
        } else {
            mb::pair_sum(b, ii, jj, l, h, p)
        }
    })?;
    Ok(wrap(py, id, &pool))
}

/// Private: the coordinate `Indexed(x, i)` / `Indexed(x, i, c)`.
#[pyfunction]
#[pyo3(signature = (x, i, c=None))]
fn _mb_particle(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    i: &Bound<'_, PyAny>,
    c: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    let pool = first_pool(x)?;
    let xx = expr_in(x, &pool, "particle")?;
    let ii = expr_in(i, &pool, "particle")?;
    let cc = c.map(|c| expr_in(c, &pool, "particle")).transpose()?;
    let id = with_pool(py, &pool, |p| mb::particle(xx, ii, cc, p))?;
    Ok(wrap(py, id, &pool))
}

/// Private: expand every `Sum` / `Product` with integer bounds.
#[pyfunction]
fn _mb_expand_finite(py: Python<'_>, e: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let pool = first_pool(e)?;
    let id = expr_in(e, &pool, "expand_finite")?;
    let out = with_pool(py, &pool, |p| mb::expand_finite(id, p))?;
    Ok(wrap(py, out, &pool))
}

/// Private: one-expression operations of the body-form algebra.
/// `op` is `"simplify"`, `"laplacian"`, `"local_laplacian"` or `"diff"`.
#[pyfunction]
#[pyo3(signature = (op, e, x, n, dim=1, m=None, component=0))]
#[allow(clippy::too_many_arguments)]
fn _mb_op(
    py: Python<'_>,
    op: &str,
    e: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    n: &Bound<'_, PyAny>,
    dim: usize,
    m: Option<&Bound<'_, PyAny>>,
    component: usize,
) -> PyResult<Py<PyAny>> {
    let pool = first_pool(x)?;
    let sys = system(x, n, dim, &pool, py)?;
    let id = expr_in(e, &pool, op)?;
    let mm = m.map(|m| expr_in(m, &pool, op)).transpose()?;
    let op = op.to_string();
    let out = with_pool(py, &pool, move |p| match op.as_str() {
        "simplify" => mb::many_body_simplify(id, &sys, p),
        "laplacian" => mb::many_body_laplacian(id, &sys, p),
        "local_laplacian" => mb::local_laplacian(id, &sys, p),
        "diff" => match mm {
            Some(m) => mb::many_body_diff(id, &sys, m, component, p),
            None => Err(PairSumError::InvalidSystem(
                "diff needs a particle label".into(),
            )),
        },
        other => Err(PairSumError::Unsupported(format!(
            "unknown operation {other}"
        ))),
    })?;
    Ok(wrap(py, out, &pool))
}

/// Private: `{status, method}` of the symbolic-N zero test.
#[pyfunction]
#[pyo3(signature = (e, x, n, dim=1))]
fn _mb_zero_test(
    py: Python<'_>,
    e: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    n: &Bound<'_, PyAny>,
    dim: usize,
) -> PyResult<Py<PyAny>> {
    let pool = first_pool(x)?;
    let sys = system(x, n, dim, &pool, py)?;
    let id = expr_in(e, &pool, "many_body_is_zero")?;
    let z = with_pool(py, &pool, |p| mb::many_body_zero_test(id, &sys, p))?;
    let d = PyDict::new(py);
    d.set_item("status", z.status.as_str())?;
    d.set_item("method", z.method)?;
    d.set_item("proved", z.status.as_str() == "proved_zero")?;
    Ok(d.into_any().unbind())
}

fn concrete_dict<'py>(
    py: Python<'py>,
    c: &mb::ConcreteCheck,
    pool: &Py<PyExprPool>,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("n", c.n)?;
    d.set_item("status", c.status.as_str())?;
    d.set_item("method", c.method)?;
    d.set_item("residual", wrap(py, c.residual, pool))?;
    Ok(d)
}

fn options(
    kinetic: Option<&Bound<'_, PyAny>>,
    concrete: Vec<u32>,
    pool: &Py<PyExprPool>,
) -> PyResult<ManyBodyOptions> {
    let mut o = ManyBodyOptions::new().with_concrete(concrete);
    if let Some(k) = kinetic {
        o = o.with_kinetic(expr_in(k, pool, "verify_many_body")?);
    }
    Ok(o)
}

type Parts = (ExprId, ExprId, ExprId);

fn parts(
    psi: &Bound<'_, PyAny>,
    v: &Bound<'_, PyAny>,
    e: &Bound<'_, PyAny>,
    pool: &Py<PyExprPool>,
) -> PyResult<Parts> {
    Ok((
        expr_in(psi, pool, "verify_many_body")?,
        expr_in(v, pool, "verify_many_body")?,
        expr_in(e, pool, "verify_many_body")?,
    ))
}

/// Private: symbolic-N verification of `Hψ = Eψ` with concrete cross-checks.
#[pyfunction]
#[pyo3(signature = (psi, potential, energy, x, n, dim=1, kinetic=None, concrete=vec![2, 3, 4]))]
#[allow(clippy::too_many_arguments)]
fn _mb_verify(
    py: Python<'_>,
    psi: &Bound<'_, PyAny>,
    potential: &Bound<'_, PyAny>,
    energy: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    n: &Bound<'_, PyAny>,
    dim: usize,
    kinetic: Option<&Bound<'_, PyAny>>,
    concrete: Vec<u32>,
) -> PyResult<Py<PyAny>> {
    let pool = first_pool(x)?;
    let sys = system(x, n, dim, &pool, py)?;
    let (ps, v, e) = parts(psi, potential, energy, &pool)?;
    let opts = options(kinetic, concrete, &pool)?;
    let r = with_pool(py, &pool, |p| {
        mb::verify_many_body(ps, v, e, &sys, &opts, p)
    })?;
    Ok(verification_dict(py, &r, &pool)?.into_any().unbind())
}

fn verification_dict<'py>(
    py: Python<'py>,
    r: &mb::ManyBodyVerification,
    pool: &Py<PyExprPool>,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("status", r.status.as_str())?;
    d.set_item("verified", r.status.is_verified())?;
    d.set_item("residual", wrap(py, r.residual, pool))?;
    d.set_item("method", r.method)?;
    d.set_item("domain", r.domain.clone())?;
    let l = PyList::empty(py);
    for c in &r.concrete {
        l.append(concrete_dict(py, c, pool)?)?;
    }
    d.set_item("concrete", l)?;
    Ok(d)
}

/// Private: `Hψ = Eψ` for every `N` and every dimension `D` (a symbol).
#[pyfunction]
#[pyo3(signature = (psi, potential, energy, x, n, d, kinetic=None, concrete=vec![2, 3]))]
#[allow(clippy::too_many_arguments)]
fn _mb_verify_symbolic_dim(
    py: Python<'_>,
    psi: &Bound<'_, PyAny>,
    potential: &Bound<'_, PyAny>,
    energy: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    n: &Bound<'_, PyAny>,
    d: &Bound<'_, PyAny>,
    kinetic: Option<&Bound<'_, PyAny>>,
    concrete: Vec<u32>,
) -> PyResult<Py<PyAny>> {
    let pool = first_pool(x)?;
    let (xx, nn, dd) = (
        expr_in(x, &pool, "many_body")?,
        expr_in(n, &pool, "many_body")?,
        expr_in(d, &pool, "many_body")?,
    );
    let (ps, v, e) = parts(psi, potential, energy, &pool)?;
    let opts = options(kinetic, concrete, &pool)?;
    let r = with_pool(py, &pool, |p| {
        alkahest_core::pde::many_body_dim::verify_many_body_symbolic_dim(
            ps, v, e, xx, nn, dd, &opts, p,
        )
    })?;
    let out = PyDict::new(py);
    out.set_item("status", r.status.as_str())?;
    out.set_item("verified", r.status.is_verified())?;
    out.set_item("dims", r.dims.clone())?;
    out.set_item("body_points", r.body_points)?;
    out.set_item("degree_in_d", r.degree_in_d)?;
    out.set_item("argument", r.argument.clone())?;
    out.set_item("domain", r.domain.clone())?;
    let l = PyList::empty(py);
    for v in &r.per_dim {
        l.append(verification_dict(py, v, &pool)?)?;
    }
    out.set_item("per_dim", l)?;
    Ok(out.into_any().unbind())
}

/// Private: the coincidence and boundary conditions of a many-body claim.
#[pyfunction]
#[pyo3(signature = (psi, potential, x, n, dim=1))]
fn _mb_conditions(
    py: Python<'_>,
    psi: &Bound<'_, PyAny>,
    potential: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    n: &Bound<'_, PyAny>,
    dim: usize,
) -> PyResult<Py<PyAny>> {
    let pool = first_pool(x)?;
    let sys = system(x, n, dim, &pool, py)?;
    let (ps, v) = (
        expr_in(psi, &pool, "many_body")?,
        expr_in(potential, &pool, "many_body")?,
    );
    let items = with_pool(py, &pool, |p| {
        Ok(alkahest_core::pde::many_body_conditions::many_body_conditions(ps, v, &sys, p))
    })?;
    let l = PyList::empty(py);
    for c in items {
        let d = PyDict::new(py);
        d.set_item("kind", c.kind)?;
        d.set_item("status", c.status)?;
        d.set_item("detail", c.detail)?;
        l.append(d)?;
    }
    Ok(l.into_any().unbind())
}

/// Private: the exact check of `Hψ = Eψ` at one particle number.
#[pyfunction]
#[pyo3(signature = (psi, potential, energy, x, n, n_value, dim=1, kinetic=None))]
#[allow(clippy::too_many_arguments)]
fn _mb_verify_concrete(
    py: Python<'_>,
    psi: &Bound<'_, PyAny>,
    potential: &Bound<'_, PyAny>,
    energy: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    n: &Bound<'_, PyAny>,
    n_value: u32,
    dim: usize,
    kinetic: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    let pool = first_pool(x)?;
    let sys = system(x, n, dim, &pool, py)?;
    let (ps, v, e) = parts(psi, potential, energy, &pool)?;
    let opts = options(kinetic, vec![], &pool)?;
    let c = with_pool(py, &pool, |p| {
        mb::verify_many_body_concrete(ps, v, e, &sys, n_value, &opts, p)
    })?;
    Ok(concrete_dict(py, &c, &pool)?.into_any().unbind())
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(_mb_product, m)?)?;
    m.add_function(wrap_pyfunction!(_mb_pair, m)?)?;
    m.add_function(wrap_pyfunction!(_mb_particle, m)?)?;
    m.add_function(wrap_pyfunction!(_mb_expand_finite, m)?)?;
    m.add_function(wrap_pyfunction!(_mb_op, m)?)?;
    m.add_function(wrap_pyfunction!(_mb_zero_test, m)?)?;
    m.add_function(wrap_pyfunction!(_mb_verify, m)?)?;
    m.add_function(wrap_pyfunction!(_mb_verify_concrete, m)?)?;
    m.add_function(wrap_pyfunction!(_mb_verify_symbolic_dim, m)?)?;
    m.add_function(wrap_pyfunction!(_mb_conditions, m)?)?;
    m.add("PairSumError", m.py().get_type::<PyPairSumError>())?;
    Ok(())
}
