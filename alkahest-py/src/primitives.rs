//! The primitive registry, read from Python.
//!
//! `_primitive_table()` lists every registered primitive with the facts the
//! Python layer keeps its own tables for (the parser's function table and
//! argument counts, the constructor list), so those tables can be derived from
//! it or checked against it instead of drifting.

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use alkahest_core::primitive::{Family, Parity, PrimitiveRegistry, UnitsRule};

fn parity_str(p: Parity) -> &'static str {
    match p {
        Parity::Odd => "odd",
        Parity::Even => "even",
        Parity::Neither => "neither",
        _ => "unknown",
    }
}

fn units_str(u: UnitsRule) -> &'static str {
    match u {
        UnitsRule::PureNumber => "pure_number",
        UnitsRule::PureValue => "pure_value",
        UnitsRule::SameUnit => "same_unit",
        UnitsRule::SquareRoot => "square_root",
        UnitsRule::CommonUnit => "common_unit",
        UnitsRule::CommonThenPure => "common_then_pure",
        UnitsRule::Unsupported => "unsupported",
        _ => "unknown",
    }
}

fn family_str(f: Family) -> &'static str {
    match f {
        Family::Elementary => "elementary",
        Family::Piecewise => "piecewise",
        Family::ComplexPart => "complex_part",
        Family::Extremum => "extremum",
        Family::OrthogonalPolynomial => "orthogonal_polynomial",
        Family::Special => "special",
        _ => "unknown",
    }
}

/// Every registered primitive, sorted by name, as a list of dicts:
/// ``name``, ``min_args``, ``max_args`` (``None`` when unbounded), ``aliases``
/// (other spellings the parsers accept), ``latex`` / ``unicode`` (operator
/// heads, ``None`` for the default), ``parity``, ``real_on_reals`` (real at
/// every all-real argument list where defined), ``units`` and ``family``.
///
/// Internal: the Python parser and the drift tests read it.
#[pyfunction]
fn _primitive_table(py: Python<'_>) -> PyResult<Py<PyList>> {
    let reg = PrimitiveRegistry::dispatch_registry();
    let aliases = reg.aliases();
    let out = PyList::empty(py);
    for name in reg.names() {
        let p = reg.get(name).expect("listed name is registered");
        let d = PyDict::new(py);
        d.set_item("name", name)?;
        let (lo, hi) = p.arity().unwrap_or((0, usize::MAX));
        d.set_item("min_args", lo)?;
        d.set_item("max_args", (hi != usize::MAX).then_some(hi))?;
        let mine: Vec<&str> = aliases
            .iter()
            .filter(|(_, n)| *n == name)
            .map(|(a, _)| *a)
            .collect();
        d.set_item("aliases", mine)?;
        d.set_item("latex", p.latex_head())?;
        d.set_item("unicode", p.unicode_head())?;
        d.set_item("parity", parity_str(p.parity()))?;
        d.set_item("real_on_reals", p.real_on_reals())?;
        d.set_item("units", units_str(p.units_rule()))?;
        d.set_item("family", p.family().map(family_str))?;
        out.append(d)?;
    }
    Ok(out.unbind())
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(_primitive_table, m)?)?;
    Ok(())
}
