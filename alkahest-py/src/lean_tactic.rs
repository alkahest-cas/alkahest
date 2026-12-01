//! Python binding of the kernel-witness oracle behind the Lean tactic
//! `alkahest_check` (`lean/Alkahest/Tactic.lean`). The public wrapper is
//! `alkahest.experimental.lean_witness` (`python/alkahest/lean_oracle.py`).

use pyo3::prelude::*;
use pyo3::types::PyDict;

/// `_kernel_witness(kind, hyps, lhs, rhs, names)` — a reflective-kernel
/// witness for a goal written in `Alkahest.Kernel` constructor syntax.
///
/// `kind` is ``"eq"`` (``lhs = rhs``) or ``"deriv"`` (``lhs`` is ``F`` in
/// ``var 0`` and the goal is ``F' = rhs``); ``hyps`` are ``Cond`` data. Returns a
/// dict with ``witness`` (Lean source of the ``Witness``, or ``None``),
/// ``missing`` (side conditions that do not follow from ``hyps``, in Lean
/// notation over ``names``) and ``detail`` (the reason no witness was found).
#[pyfunction]
#[pyo3(name = "_kernel_witness", signature = (kind, hyps, lhs, rhs, names))]
fn py_kernel_witness<'py>(
    py: Python<'py>,
    kind: &str,
    hyps: Vec<String>,
    lhs: &str,
    rhs: &str,
    names: Vec<String>,
) -> PyResult<Bound<'py, PyDict>> {
    let r = py.detach(|| alkahest_core::kernel_witness(kind, &hyps, lhs, rhs, &names));
    let out = PyDict::new(py);
    match r {
        Ok(w) => {
            out.set_item("witness", w.witness)?;
            out.set_item("missing", w.missing)?;
            out.set_item("detail", py.None())?;
        }
        Err(e) => {
            out.set_item("witness", py.None())?;
            out.set_item("missing", Vec::<String>::new())?;
            out.set_item("detail", e)?;
        }
    }
    Ok(out)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_kernel_witness, m)?)?;
    Ok(())
}
